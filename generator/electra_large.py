from generator.base_generator import BaseGenerator, Response
from transformers import ElectraTokenizerFast, ElectraForQuestionAnswering
import torch
import datetime
import uuid


class ElectraLarge(BaseGenerator):
    def __init__(self,
                 model_name: str = "VMware/electra-large-mrqa",
                 max_answer_len: int = 30):
        super().__init__()
        self.model_name = model_name
        self.max_answer_len = max_answer_len
        # fast tokenizer needed for sequence_ids() and overflowing tokens with stride
        self.tokenizer = ElectraTokenizerFast.from_pretrained(self.model_name)
        # not pretrained on 
        # in AISO - the max passages they gave was 3 
        # Trunicated at 512 tokens 
        self.model = ElectraForQuestionAnswering.from_pretrained(self.model_name)

    def generate(self, query, context):
        # Sort the list by descending order with the document 
        # with highest relevance first
        context.sort(key=lambda x: x.score, reverse=True)
        context = [d.document.text for d in context]

        global_best_score = float("-inf")
        global_best_answer = ""

        for page in context:
            # sliding window processing inside the tokenizer for long pages
            inputs = self.tokenizer(
                query,
                page,
                max_length=512,
                truncation="only_second",
                stride=128,
                return_overflowing_tokens=True,
                return_tensors="pt",
                padding="max_length",
                return_offsets_mapping=True
            )

            inputs.pop("overflow_to_sample_mapping", None)
            offsets = inputs.pop("offset_mapping")

            with torch.no_grad():
                outputs = self.model(**inputs)

            start_logits = outputs.start_logits
            end_logits = outputs.end_logits

            for window_idx in range(len(start_logits)):

                # Ensure the tokens belong to the wiki text (1) and not the question (0) / special / padding
                sequence_ids = inputs.sequence_ids(window_idx)
                in_page = torch.tensor([s == 1 for s in sequence_ids])
                start = start_logits[window_idx].masked_fill(~in_page, float("-inf"))
                end = end_logits[window_idx].masked_fill(~in_page, float("-inf"))

                # Score every (start, end) pair jointly, keeping only end >= start and
                # spans up to max_answer_len tokens, rather than two independent argmaxes
                pair_scores = start[:, None] + end[None, :]
                valid = torch.ones_like(pair_scores, dtype=torch.bool).triu().tril(self.max_answer_len - 1)
                pair_scores = pair_scores.masked_fill(~valid, float("-inf"))
                best = torch.argmax(pair_scores)
                start_idx, end_idx = divmod(best.item(), pair_scores.size(1))
                answer_score = pair_scores[start_idx, end_idx].item()
                if answer_score == float("-inf"):
                    continue

                score = answer_score

                if score > global_best_score:
                    global_best_score = score
                    # slice the original page text so casing / punctuation are kept
                    char_start = offsets[window_idx][start_idx][0].item()
                    char_end = offsets[window_idx][end_idx][1].item()
                    global_best_answer = page[char_start:char_end]

        return Response(
            id=str(uuid.uuid4()),
            created_at=datetime.datetime.now(),
            error=None,
            body={"answer": global_best_answer},
            metadata={"score": global_best_score},
        )

