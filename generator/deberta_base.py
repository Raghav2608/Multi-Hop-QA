from generator.base_generator import BaseGenerator, Response
from transformers import AutoModel, AutoTokenizer, AutoModelForQuestionAnswering
from pathlib import Path
import torch
import torch.nn as nn
import datetime
import json
import uuid

# the fine-tuned HotpotQA reader from notebooks/SFT_Deberta_Qwen.ipynb (LoRA on deepset/deberta-v3-base-squad2)
DEFAULT_ADAPTER = "av1s/deberta-v3-base-squad2-lora-hotpotqa"
ANSWER_TYPES = ["span", "yes", "no"]


def resolve_adapter(adapter: str) -> Path:
    """Local folder as-is, otherwise a Hugging Face repo id that is downloaded once.

    The published repos keep the files in an adapter/ subfolder, so point at the folder
    that actually holds reader_config.json.
    """
    path = Path(adapter)
    if not path.exists():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(repo_id=adapter))
    if not (path / "reader_config.json").is_file() and (path / "adapter" / "reader_config.json").is_file():
        path = path / "adapter"
    return path


class DebertaHotpotReader(nn.Module):
    """Same model as in the SFT notebook: LoRA DeBERTa encoder, a span head and a span/yes/no head."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        h = backbone.config.hidden_size
        self.qa_outputs = nn.Linear(h, 2)
        self.answer_type = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, len(ANSWER_TYPES)))

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        start, end = self.qa_outputs(hidden).float().split(1, dim=-1)
        # hidden[:, 0] is the [CLS] vector, the answer-type head reads it
        return start.squeeze(-1), end.squeeze(-1), self.answer_type(hidden[:, 0]).float()

    @classmethod
    def load(cls, path: Path) -> tuple["DebertaHotpotReader", dict]:
        """Rebuild a reader saved by the notebook's save_deberta (reader_config.json, LoRA adapter, heads.pt)."""
        from peft import PeftModel
        config = json.loads((path / "reader_config.json").read_text())
        backbone = PeftModel.from_pretrained(AutoModel.from_pretrained(config["base_model"]), str(path))
        model = cls(backbone)
        heads = torch.load(path / "heads.pt", map_location="cpu")
        model.qa_outputs.load_state_dict(heads["qa_outputs"])
        model.answer_type.load_state_dict(heads["answer_type"])
        return model, config


class DebertaBase(BaseGenerator):
    """Extractive reader that concatenates all passages into one context and
    if it does not fit into the token window (512) then it seperates it into n windows
    assigns a logit score then extracts the most likely window.

    By default it loads the fine-tuned HotpotQA reader (LoRA adapter + span and yes/no heads).
    Pass adapter=None to use the off-the-shelf `model_name` QA model instead, which can only
    answer with spans.
    """

    def __init__(self,
                 adapter: str | None = DEFAULT_ADAPTER,
                 model_name: str = "deepset/deberta-v3-base-squad2",
                 max_answer_len: int = 30,
                 max_length: int = 512,
                 stride: int = 128,
                 passage_separator: str = "\n"):
        super().__init__()
        self.adapter = adapter
        self.max_answer_len = max_answer_len
        self.passage_separator = passage_separator  # "\n" between "Title: text" blocks, as in training
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if adapter:
            path = resolve_adapter(adapter)
            self.model, config = DebertaHotpotReader.load(path)
            self.model_name = config["base_model"]
            # use the window settings the reader was trained with
            self.max_length, self.stride = config.get("max_len", max_length), config.get("stride", stride)
            self.tokenizer = AutoTokenizer.from_pretrained(str(path))
        else:
            self.model_name = model_name
            self.max_length, self.stride = max_length, stride
            # fast tokenizer needed for sequence_ids() and overflowing tokens with stride
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_name)
        self.model.to(self.device).eval()

    def _build_context(self, context):
        """Concatenate passages into one string, highest relevance first.

        Returns the context string and, for each passage, its (char_start, char_end, title)
        so an answer can be traced back to the passage it came from.
        """
        ranked = sorted(context, key=lambda r: r.score, reverse=True)
        parts, spans, cursor = [], [], 0
        for r in ranked:
            title = r.document.metadata.get("title") or str(r.document.id)
            piece = f"{title}: {r.document.text}"
            if parts:
                cursor += len(self.passage_separator)
            spans.append((cursor, cursor + len(piece), title))
            parts.append(piece)
            cursor += len(piece)
        return self.passage_separator.join(parts), spans

    def _forward(self, inputs):
        """(start logits, end logits, answer-type probabilities or None) for every window."""
        batch = {k: inputs[k].to(self.device) for k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            if self.adapter:
                start, end, type_logits = self.model(**batch)
                return start.cpu(), end.cpu(), type_logits.softmax(-1).cpu()
            outputs = self.model(**batch)
        return outputs.start_logits.cpu(), outputs.end_logits.cpu(), None

    def generate(self, query, context):
        if not context:
            return Response(
                id=str(uuid.uuid4()),
                created_at=datetime.datetime.now(),
                error="no passages given",
                body={"answer": ""},
                metadata={"score": None},
            )

        full_context, spans = self._build_context(context)

        # one tokenizer call over the whole concatenated context; sliding windows only
        # when it is longer than max_length
        inputs = self.tokenizer(
            query,
            full_context,
            max_length=self.max_length,
            truncation="only_second",
            stride=self.stride,
            return_overflowing_tokens=True,
            return_tensors="pt",
            padding=True,
            return_offsets_mapping=True
        )

        inputs.pop("overflow_to_sample_mapping", None)
        offsets = inputs.pop("offset_mapping")
        n_windows = inputs["input_ids"].size(0)

        start_logits, end_logits, type_probs = self._forward(inputs)

        best_score = float("-inf")
        best_char_span = None

        for window_idx in range(n_windows):
            # Ensure the tokens belong to the context (1) and not the question (0) / special / padding
            sequence_ids = inputs.sequence_ids(window_idx)
            in_context = torch.tensor([s == 1 for s in sequence_ids])
            start = start_logits[window_idx].masked_fill(~in_context, float("-inf"))
            end = end_logits[window_idx].masked_fill(~in_context, float("-inf"))

            # Score every (start, end) pair jointly, keeping only end >= start and
            # spans up to max_answer_len tokens, rather than two independent argmaxes
            pair_scores = start[:, None] + end[None, :]
            valid = torch.ones_like(pair_scores, dtype=torch.bool).triu().tril(self.max_answer_len - 1)
            pair_scores = pair_scores.masked_fill(~valid, float("-inf"))
            best = torch.argmax(pair_scores)
            start_idx, end_idx = divmod(best.item(), pair_scores.size(1))
            score = pair_scores[start_idx, end_idx].item()
            if score == float("-inf"):
                continue

            if score > best_score:
                best_score = score
                best_char_span = (offsets[window_idx][start_idx][0].item(),
                                  offsets[window_idx][end_idx][1].item())

        # the fine-tuned reader decides span / yes / no from the type probabilities averaged over windows
        answer_type, type_prob = "span", None
        if type_probs is not None:
            mean_probs = type_probs.mean(dim=0)
            answer_type = ANSWER_TYPES[int(mean_probs.argmax())]
            type_prob = round(float(mean_probs.max()), 4)

        best_span = None
        source_title = None
        if best_char_span is not None:
            # slice the original context so casing / punctuation are kept
            char_start, char_end = best_char_span
            best_span = full_context[char_start:char_end].strip()
            source_title = next((t for s, e, t in spans if s <= char_start < e), None)

        metadata = {"score": best_score if best_char_span else None,
                    "source_title": source_title,
                    "n_windows": n_windows,
                    "passage_order": [t for _, _, t in spans],
                    "answer_type": answer_type,
                    "type_prob": type_prob,
                    "best_span": best_span,
                    "model": self.adapter or self.model_name}

        if answer_type != "span":
            answer = answer_type
        elif best_span is None:
            return Response(
                id=str(uuid.uuid4()),
                created_at=datetime.datetime.now(),
                error="no valid span found",
                body={"answer": ""},
                metadata=metadata,
            )
        else:
            answer = best_span

        return Response(
            id=str(uuid.uuid4()),
            created_at=datetime.datetime.now(),
            error=None,
            body={"answer": answer},
            metadata=metadata,
        )
