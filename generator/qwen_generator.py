"""Generator for the fine-tuned Qwen3-8B LoRA using resolved supporting facts."""
from unsloth import FastLanguageModel  # keep first: before transformers

import datetime
import re
import uuid
from typing import Any, Callable, Sequence

import torch

from .base_generator import BaseGenerator, Response  # adjust to your file name

# A supporting fact can be (title, sent_id, text) from get_supporting_fact_texts,
# or a simpler (title, text) tuple.
SupportingFact = tuple[str, int, str] | tuple[str, str] | list[Any]

SYSTEM_PROMPT = (
    "You answer multi-hop questions using only the given Wikipedia paragraphs. "
    "Reply with the shortest possible answer: a name, number, date, short phrase, or yes/no. "
    "Do not explain."
)


def format_user(question: str, paragraphs: list[tuple[str, str]]) -> str:
    ctx = "\n\n".join(
        f"[{i + 1}] {title}\n{text}" for i, (title, text) in enumerate(paragraphs)
    )
    return f"Paragraphs:\n\n{ctx}\n\nQuestion: {question}\nAnswer:"


def clean_prediction(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.replace("<think>", "").replace("</think>", "").strip()
    text = text.split("\n")[0].strip()
    return re.sub(r"^(final answer|answer)\s*[:\-]\s*", "", text, flags=re.I).strip()


def default_to_title_text(fact: SupportingFact) -> tuple[str, str]:
    """
    Extracts (title, text) from a supporting fact item:
    - (title, sent_id, text) -> (title, text)
    - (title, text)          -> (title, text)
    """
    if len(fact) == 3:
        title, _sent_id, text = fact
    elif len(fact) == 2:
        title, text = fact
    else:
        raise ValueError(
            f"Expected supporting fact of length 2 (title, text) or 3 (title, sent_id, text), got {fact!r}"
        )
    return str(title), str(text)


class QwenGenerator(BaseGenerator):
    def __init__(
        self,
        adapter_dir: str,
        batch_size: int = 32,
        token_budget: int = 12000,
        max_seq_length: int = 4096,
        max_new_tokens: int = 32,
        to_paragraph: Callable[[SupportingFact], tuple[str, str]] = default_to_title_text,
    ):
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=adapter_dir,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        FastLanguageModel.for_inference(self.model)

        self.adapter_dir = adapter_dir
        self.batch_size = batch_size
        self.token_budget = token_budget  # max padded prompt tokens per batch
        self.max_new_tokens = max_new_tokens
        self.to_paragraph = to_paragraph

    def generate(self, query: str, supporting_facts: Sequence[SupportingFact]) -> Response:
        return self.batch_generate([query], [supporting_facts])[0]

    def batch_generate(
        self,
        queries: list[str],
        supporting_facts_batch: list[Sequence[SupportingFact]],
    ) -> list[Response]:
        if len(queries) != len(supporting_facts_batch):
            raise ValueError(
                f"{len(queries)} queries but {len(supporting_facts_batch)} supporting_facts lists"
            )

        n = len(queries)
        bodies, errors = [None] * n, [None] * n
        metadata = [{"model": self.adapter_dir, "query": q} for q in queries]
        prompts, lengths = {}, {}

        for i, (query, facts) in enumerate(zip(queries, supporting_facts_batch)):
            try:
                paragraphs = self._paragraphs(facts)
                metadata[i]["titles"] = [title for title, _ in paragraphs]
                metadata[i]["n_facts"] = len(facts)
                prompts[i] = self._build_prompt(query, paragraphs)
                lengths[i] = len(
                    self.tokenizer(prompts[i], add_special_tokens=False)["input_ids"]
                )
            except Exception as e:
                errors[i] = f"{type(e).__name__}: {e}"

        for batch in self._make_batches(lengths):
            try:
                texts = self._run([prompts[i] for i in batch])
                for i, text in zip(batch, texts):
                    bodies[i] = clean_prediction(text)
                    metadata[i]["raw"] = text
            except Exception as e:
                for i in batch:
                    errors[i] = f"{type(e).__name__}: {e}"

        return [
            Response(
                id=str(uuid.uuid4()),
                created_at=datetime.datetime.now(datetime.timezone.utc),
                error=errors[i],
                body=bodies[i],
                metadata=metadata[i],
            )
            for i in range(n)
        ]

    def _paragraphs(self, facts: Sequence[SupportingFact]) -> list[tuple[str, str]]:
        """Groups supporting fact sentences by article title, keeping order."""
        grouped: dict[str, list[str]] = {}
        for fact in facts:
            title, text = self.to_paragraph(fact)
            clean_text = text.strip()
            if clean_text:
                grouped.setdefault(title, []).append(clean_text)
        return [(title, " ".join(texts)) for title, texts in grouped.items()]

    def _build_prompt(self, question: str, paragraphs: list[tuple[str, str]]) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user(question, paragraphs)},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def _make_batches(self, lengths: dict[int, int]) -> list[list[int]]:
        """Groups prompts of similar length to limit padding."""
        batches, current = [], []
        for i in sorted(lengths, key=lengths.get):
            too_big = (len(current) + 1) * lengths[i] > self.token_budget
            if current and (len(current) == self.batch_size or too_big):
                batches.append(current)
                current = []
            current.append(i)
        if current:
            batches.append(current)
        return batches

    def _run(self, prompts: list[str]) -> list[str]:
        try:
            with torch.no_grad():
                enc = self.tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to("cuda")
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tokenizer.pad_token_id,
                    use_cache=True,
                )
            return self.tokenizer.batch_decode(
                gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
            )
        except torch.cuda.OutOfMemoryError:
            if len(prompts) == 1:
                raise
        # retry outside the except block so the failed tensors can be freed
        enc = gen = None
        torch.cuda.empty_cache()
        half = len(prompts) // 2
        return self._run(prompts[:half]) + self._run(prompts[half:])