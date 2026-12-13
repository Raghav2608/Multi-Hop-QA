"""Closed-book LLM generator: the model answers from its own knowledge with no passages.

LLMGenerator returns an empty answer ("no passages given") when it gets no context, so a
k=0 run through it would score zero for the wrong reason. This subclass covers that case
and reuses LLMGenerator's model, decoding settings and answer extraction.
"""
from __future__ import annotations

import datetime
import uuid

from generator.base_generator import Response
from generator.llm import LLMGenerator
from llm_calls.llm_calls import call_llm

SYSTEM = (
    "You answer multi-hop trivia questions from your own knowledge; no passages are provided.\n"
    "Give the shortest possible answer: a name, date, number or short phrase. "
    'If the question can be answered with yes or no, answer only "yes" or "no". '
    "Always give your best guess; do not refuse.\n\n"
    "End your response with exactly one line in this format:\nAnswer: <answer>"
)


class ClosedBookLLMGenerator(LLMGenerator):
    def generate(self, query, context):
        # no passages, just the question, and the same "Answer:" line so _extract_answer still works
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Question: {query}\n\n"}]
        try:
            output = call_llm(self.model_name, self.temperature, messages, max_tokens=self.max_tokens)
        except Exception as e:
            return Response(id=str(uuid.uuid4()), created_at=datetime.datetime.now(),
                            error=f"{type(e).__name__}: {e}", body={"answer": ""}, metadata={"score": None})
        content = output.choices[0].message.content or ""
        return Response(id=str(uuid.uuid4()), created_at=datetime.datetime.now(),
                        error=None if "Answer:" in content else "no Answer: line in model output",
                        body={"answer": self._extract_answer(content)},
                        metadata={"score": None, "raw_output": content})
