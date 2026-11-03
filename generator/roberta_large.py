from generator.base_generator import BaseGenerator, Response
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import torch
import datetime
import uuid


class RobertaLarge(BaseGenerator):
    """Extractive reader that concatenates all passages into one context.

    Passages are joined (highest relevance first, each prefixed by its title) so the
    model can attend across passages, as in AISO, where the question and evidence
    passages are encoded together in one input (max 3 passages, 512 tokens).
    Contexts longer than 512 tokens are split into overlapping windows and the
    best-scoring span over all windows is returned.
    """

    def __init__(self,
                 model_name: str = "VMware/roberta-large-mrqa",
                 max_answer_len: int = 30,
                 max_length: int = 512,
                 stride: int = 128,
                 passage_separator: str = " "):
        super().__init__()
        self.model_name = model_name
        self.max_answer_len = max_answer_len
        self.max_length = max_length
        self.stride = stride
        self.passage_separator = passage_separator
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # fast tokenizer needed for sequence_ids() and overflowing tokens with stride
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_name).to(self.device)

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

        with torch.no_grad():
            outputs = self.model(**{k: v.to(self.device) for k, v in inputs.items()})

        start_logits = outputs.start_logits.cpu()
        end_logits = outputs.end_logits.cpu()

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

        if best_char_span is None:
            return Response(
                id=str(uuid.uuid4()),
                created_at=datetime.datetime.now(),
                error="no valid span found",
                body={"answer": ""},
                metadata={"score": None, "n_windows": n_windows},
            )

        # slice the original context so casing / punctuation are kept
        char_start, char_end = best_char_span
        answer = full_context[char_start:char_end]
        source_title = next((t for s, e, t in spans if s <= char_start < e), None)

        return Response(
            id=str(uuid.uuid4()),
            created_at=datetime.datetime.now(),
            error=None,
            body={"answer": answer},
            metadata={"score": best_score,
                      "source_title": source_title,
                      "n_windows": n_windows,
                      "passage_order": [t for _, _, t in spans]},
        )
