from unsloth import FastLanguageModel  # keep first: before transformers / dspy
import datetime
import queue
import re
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable

import dspy
import torch
from dspy.adapters.base import Prompt
from dspy.lm15 import Message, Response as LMResponse, Usage

from retriever.base_retriever import RetrievalResult
from .base_generator import BaseGenerator, Response  # adjust to your file name
# ---- Qwen generation (same prompt and decoding as the readers notebook) ----
QWEN_MAX_SEQ_LEN = 4096
MAX_NEW_TOKENS = 32
EVAL_BATCH = 32                   # supporting-fact prompts are short, so larger batches fit
QWEN_EVAL_TOKEN_BUDGET = 12000    # max padded prompt tokens per batch (lower it if out of memory)

SYSTEM_PROMPT = (
    "You answer multi-hop questions using only the given Wikipedia paragraphs. "
    "Reply with the shortest possible answer: a name, number, date, short phrase, or yes/no. "
    "Do not explain."
)

def format_user(question, paragraphs):
    ctx = "\n\n".join(f"[{i + 1}] {title}\n{text}" for i, (title, text) in enumerate(paragraphs))
    return f"Paragraphs:\n\n{ctx}\n\nQuestion: {question}\nAnswer:"

def clean_prediction(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.replace("<think>", "").replace("</think>", "").strip()
    text = text.split("\n")[0].strip()
    text = re.sub(r"^(final answer|answer)\s*[:\-]\s*", "", text, flags=re.I)
    return text.strip()

def default_to_paragraph(result: RetrievalResult) -> tuple[str, str]:
    """ASSUMPTION: result.document.title and result.document.text. Change if yours differ."""
    return result.document.title, result.document.text

class _QwenEngine:
    """Runs the already-loaded model, grouping concurrent DSPy calls into GPU batches."""
    def __init__(self, model, tokenizer, batch_size=16):
        FastLanguageModel.for_inference(model)
        tokenizer.padding_side = "left"
        self.model, self.tok, self.batch_size = model, tokenizer, batch_size
        self.jobs = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def complete(self, request):
        messages = [{"role": "system", "content": request.system}] if request.system else []
        messages += [{"role": m.role, "content": m.text} for m in request.messages]
        prompt = self.tok.apply_chat_template(messages, tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
        future = Future()
        self.jobs.put((prompt, future))
        return Response(id=None, model=request.model, message=Message.assistant(future.result()),
                        finish_reason="stop", usage=Usage())

    def _worker(self):
        while True:
            batch = [self.jobs.get()]
            try:
                while len(batch) < self.batch_size:
                    batch.append(self.jobs.get(timeout=0.05))
            except queue.Empty:
                pass
            try:
                for (_, f), text in zip(batch, self._generate([p for p, _ in batch])):
                    f.set_result(text)
            except Exception as e:
                for _, f in batch:
                    f.set_exception(e)

    @torch.no_grad()
    def _generate(self, prompts):
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                  temperature=None, top_p=None, top_k=None,
                                  pad_token_id=self.tok.pad_token_id, use_cache=True)
        return self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

class _TrainingFormatAdapter(dspy.ChatAdapter):
    """Uses the prompt the LoRA was trained on, not DSPy's default layout."""
    def format(self, signature, demos, inputs):
        messages = []
        for d in demos:
            messages += [Message.user(format_user(d["question"], d["paragraphs"])),
                         Message.assistant(str(d["answer"]))]
        messages.append(Message.user(format_user(inputs["question"], inputs["paragraphs"])))
        return Prompt(system=signature.instructions, messages=tuple(messages))

    def parse(self, signature, completion):
        return {"answer": clean_prediction(completion)}


class QwenDSPyGenerator(BaseGenerator):
    def __init__(
        self,
        adapter_dir: str,
        batch_size: int = 16,
        max_seq_length: int = 4096,
        max_new_tokens: int = 32,
        to_paragraph: Callable[[RetrievalResult], tuple[str, str]] = default_to_paragraph,
    ):
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=adapter_dir, max_seq_length=max_seq_length, dtype=None, load_in_4bit=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        FastLanguageModel.for_inference(model)

        self.adapter_dir = adapter_dir
        self.batch_size = batch_size
        self.to_paragraph = to_paragraph
        engine = _QwenEngine(model, tokenizer, batch_size, max_new_tokens)
        self.lm = dspy.LM("local-qwen", engine=engine, cache=False, num_retries=0)
        self.adapter = _TrainingFormatAdapter(use_json_adapter_fallback=False)
        signature = dspy.Signature("paragraphs: list, question: str -> answer: str")
        self.program = dspy.Predict(signature.with_instructions(SYSTEM_PROMPT))

    def _paragraphs(self, context: list[RetrievalResult]) -> list[tuple[str, str]]:
        """One paragraph per title, keeping retrieval order."""
        grouped: dict[str, list[str]] = {}
        for result in context:
            title, text = self.to_paragraph(result)
            grouped.setdefault(title, []).append(text.strip())
        return [(title, " ".join(texts)) for title, texts in grouped.items()]

    def generate(self, query: str, context: list[RetrievalResult]) -> Response:
        body, error, metadata = None, None, {"model": self.adapter_dir, "query": query}
        try:
            paragraphs = self._paragraphs(context)
            metadata["titles"] = [title for title, _ in paragraphs]
            with dspy.context(lm=self.lm, adapter=self.adapter):
                body = self.program(paragraphs=paragraphs, question=query).answer
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        return Response(
            id=str(uuid.uuid4()),
            created_at=datetime.datetime.now(datetime.timezone.utc),
            error=error,
            body=body,
            metadata=metadata,
        )

    def batch_generate(self, queries: list[str], context: list[list[RetrievalResult]]) -> list[Response]:
        if len(queries) != len(context):
            raise ValueError(f"{len(queries)} queries but {len(context)} context lists")
        with ThreadPoolExecutor(max_workers=2 * self.batch_size) as pool:
            return list(pool.map(self.generate, queries, context))