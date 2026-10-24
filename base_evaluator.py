from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from retriever.base_retriever import BaseRetriever, RetrievalResult
from generator.base_generator import BaseGenerator, Response


# ---------------------------------------------------------------------------
# data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Example:
    """one dataset item for a single question"""
    id: str
    question: str
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalRecord:
    """everything we record for ONE question, saving to disk so we can
    re-score, pick case studies for report without re-calling the LLM"""
    example_id: str
    question: str
    gold: str
    prediction: str
    retrieved: list[RetrievalResult] = field(default_factory=list)
    error: str | None = None
    latency_s: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)  # filled by score() method 


# ---------------------------------------------------------------------------
# base class
# ---------------------------------------------------------------------------

class BaseEvaluator(ABC):
    """runs retriever then generator over a dataset and scores the output - still work in progress cos i need final format of response from generator but added abstract methods so we can implement the dataset specific evaluator classes later
        load_examples()- how to read the dataset file
        score()- how to score one prediction 
    """

    def __init__(self,
                 retriever: BaseRetriever,
                 generator: BaseGenerator,
                 k: int = 5,
                 out_dir: str | Path = "runs/latest"):
        self.retriever = retriever
        self.generator = generator
        self.k = k                      #k = 0 means "no retrieval" 
        self.out_dir = Path(out_dir)

    # ----abstract------------------------------------

    @abstractmethod
    def load_examples(self, path: str, limit: int | None = None) -> list[Example]:
        """opens file and returns one exampleper question."""

    @abstractmethod
    def score(self, example: Example, record: EvalRecord) -> dict[str, float]:
        """gets the gold answer and the prediction, returns a dict of scores"""

    # ------parts that use my response assumptions--------------------------

    def extract_answer(self, response: Response) -> str:
        """we will need to change this if the generator returns a different format than the one i've assumed here, but for now it just returns the 'answer' field of the response body"""
        body = response.body
        if isinstance(body, dict):
            body = body.get("answer", "")
        return str(body).strip()

    def aggregate(self, records: list[EvalRecord]) -> dict[str, float]:
        """mean of every score key over all questions - """
        n = len(records)
        keys = {key for r in records for key in r.scores}
        out = {key: sum(r.scores.get(key, 0.0) for r in records) / n for key in keys}
        out["n"] = n
        out["n_errors"] = sum(r.error is not None for r in records)
        return out

    # ----main pipeline------------------------------------------------------

    def evaluate_one(self, example: Example) -> EvalRecord:
        """retrieve then generate then score for a single question. never raises sp that one bad API call doesn't kill a big run."""
        record = EvalRecord(example.id, example.question, example.answer, prediction="")
        start = time.perf_counter()
        try:
            if self.k > 0:
                record.retrieved = self.retriever.retrieve(example.question, self.k)
            response = self.generator.generate(example.question, record.retrieved)
            if response.error is not None:
                record.error = str(response.error)
            else:
                record.prediction = self.extract_answer(response)
        except Exception as e:                      
            record.error = f"{type(e).__name__}: {e}"
        record.latency_s = time.perf_counter() - start
        record.scores = self.score(example, record)  # scores 0 on errors
        return record

    def run(self, examples: list[Example], config: dict | None = None) -> dict:
        """main - evaluate every example, save results, return aggregate metrics."""
        records = [self.evaluate_one(ex) for ex in examples]
        metrics = self.aggregate(records)
        self.save(records, metrics, config or {})
        return metrics

    # ----output------------------------------------------------------------
    # ----need to write mehtods to save the results and metrics - this will be my next step - i will also need to write a method to save the predictions in the official format for each dataset, but that will be in the subclass for each dataset
