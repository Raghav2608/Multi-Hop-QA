"""Evaluation utilities for HotpotQA-style multi-hop question answering.

The evaluator deliberately keeps inference separate from scoring: predictions and
retrieval traces are saved so metrics/case studies can be reproduced without
calling the generator again.
"""
from __future__ import annotations

import json
import re
import string
import time
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from evaluation.hotpot_official import exact_match_score, f1_score, normalize_answer as _official_normalize
from evaluation.retrieval_metrics import gold_titles, retrieval_scores
from evaluation.stats import bootstrap_ci
from generator.base_generator import BaseGenerator, Response
from retriever.base_retriever import Document, RetrievalResult


# one question from the dataset, frozen so nothing can edit the gold answer mid run
@dataclass(frozen=True)
class Example:
    id: str
    question: str
    answer: str
    # dataset specific extras (supporting_facts, context, type, level for hotpot), kept in a dict so other datasets can reuse this class
    metadata: dict[str, Any] = field(default_factory=dict)


# everything we learn about one question in a run, becomes one line of records.jsonl so it's the thing to open when a score looks weird
@dataclass
class EvalRecord:
    example_id: str
    question: str
    gold: str
    prediction: str = ""
    # the passages the generator actually saw (empty when k=0 or retrieval failed)
    retrieved: list[RetrievalResult] = field(default_factory=list)
    # both sp lists use hotpot's [[wiki_title, sentence_index], ...] format
    predicted_supporting_facts: list[list[Any]] = field(default_factory=list)
    gold_supporting_facts: list[list[Any]] = field(default_factory=list)
    example_metadata: dict[str, Any] = field(default_factory=dict)
    # stays None if everything worked, otherwise a short string saying what broke
    error: str | None = None
    latency_s: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    generator_metadata: dict[str, Any] = field(default_factory=dict)


class BaseEvaluator(ABC):
    # retriever is typed Any on purpose, it can be a raw bm25/faiss retriever, a ContentGetter (what evaluate_hotpotqa.py passes) or None when k=0
    def __init__(self, retriever: Any = None, generator: BaseGenerator | None = None, k: int = 5,
                 out_dir: str | Path = "runs/latest", oracle: bool = False, pipeline: Any = None):
        # k=0 is allowed, it's how we run the no-retrieval ablation
        if k < 0:
            raise ValueError("k must be >= 0 (use 0 to disable retrieval)")
        if pipeline is not None and (oracle or k == 0):
            raise ValueError("Pipeline mode requires retrieval and cannot be oracle")
        if pipeline is None and generator is None:
            raise ValueError("Provide a generator or pipeline")
        self.pipeline = pipeline
        self.retriever = retriever
        self.generator = generator
        self.k = k
        self.out_dir = Path(out_dir)
        # oracle=True gives the reader the gold paragraphs (upper bound, no retrieval errors)
        self.oracle = oracle

    def _oracle_passages(self, example: Example) -> list[RetrievalResult]:
        """Gold paragraphs pulled from the example's own context (needs the distractor format)."""
        gold = set(gold_titles(example.metadata.get("supporting_facts", [])))
        passages = []
        for title, sentences in example.metadata.get("context", []):
            from evaluation.retrieval_metrics import norm_title
            if norm_title(title) in gold:
                passages.append(RetrievalResult(
                    Document(str(title), text=" ".join(sentences),
                             metadata={"title": title, "sentences": sentences}), 1.0))
        return passages

    # subclasses decide how to read their dataset and what correct means, the rest of the pipeline is shared here
    @abstractmethod
    def load_examples(self, path: str | Path, limit: int | None = None) -> list[Example]:
        raise NotImplementedError

    @abstractmethod
    def score(self, example: Example, record: EvalRecord) -> dict[str, float]:
        raise NotImplementedError

    def extract_answer(self, response: Response) -> str:
        # llm generator returns {"answer": ...} but the extractive ones (deberta/electra/roberta) might return something else, so be flexible
        body = response.body
        if isinstance(body, dict):
            body = body.get("answer", "")
        if body is None:
            return ""
        return str(body).strip()

    def _retrieve(self, question: str) -> list[RetrievalResult]:
        """Support both the low-level retriever and this repo's ContentGetter.

        ContentGetter.retrieve_and_get resolves BM25 document IDs into full
        Wikipedia RetrievalResult objects, which is what the generators expect.
        """
        # no retrieval at all, generator just gets an empty list
        if self.k == 0:
            return []
        # duck typing: only ContentGetter has retrieve_and_get, the plain retrievers only give doc ids without the wiki text
        if hasattr(self.retriever, "retrieve_and_get"):
            results = self.retriever.retrieve_and_get(query=question, k=self.k)
        else:
            results = self.retriever.retrieve(question, self.k)
        # retrieve_and_get returns a lazy iterator, so list() forces it to run and lets us loop over it more than once
        return list(results or [])

    def _supporting_facts_from_response(self, response: Response) -> list[list[Any]]:
        """Read optional supporting facts from generator metadata/body.

        Accepted format: [[wiki_title, sentence_index], ...]. The current LLM
        generator does not emit these, so the default is an empty list.
        """
        # look in metadata first, then fall back to the body
        candidates: Any = response.metadata.get("supporting_facts", [])
        if not candidates and isinstance(response.body, dict):
            candidates = response.body.get("supporting_facts", [])
        clean: list[list[Any]] = []
        if isinstance(candidates, list):
            for item in candidates:
                # only keep proper [title, idx] pairs, anything else is junk
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    try:
                        # normalise types so they compare cleanly with the gold ones
                        clean.append([str(item[0]), int(item[1])])
                    except (TypeError, ValueError):
                        # sentence index wasn't a number, just skip it
                        continue
        return clean

    def evaluate_one(self, example: Example) -> EvalRecord:
        record = EvalRecord(
            example_id=example.id, question=example.question, gold=example.answer,
            gold_supporting_facts=example.metadata.get("supporting_facts", []),
            # drop "context" since it's the huge list of paragraphs hotpot ships with each question and would bloat records.jsonl
            example_metadata={k: v for k, v in example.metadata.items() if k != "context"},
        )
        started = time.perf_counter()
        response: Response | None = None
        try:
            if self.pipeline is not None:
                evidence, response = self.pipeline.strategy(query=example.question, k=self.k)
                results = list(evidence or [])
                if not all(isinstance(item, RetrievalResult) for item in results):
                    raise TypeError("Pipeline must return RetrievalResult evidence")
                record.retrieved = results
            else:
                record.retrieved = (self._oracle_passages(example) if self.oracle
                                    else self._retrieve(example.question))
                response = self.generator.generate(example.question, record.retrieved)
            # generators don't raise on failure, they return a Response with .error set (llm one does this for no passages or api errors), so leave prediction empty and let it score 0
            if response.error is not None:
                record.error = str(response.error)
            else:
                record.prediction = self.extract_answer(response)
            record.generator_metadata = dict(response.metadata or {})
            record.predicted_supporting_facts = self._supporting_facts_from_response(response)
        except Exception as exc:  # one bad question must not terminate a full evaluation
            record.error = f"{type(exc).__name__}: {exc}"
        finally:
            # runs even if something blew up, so latency is always recorded
            record.latency_s = time.perf_counter() - started
        # scoring happens outside the timer so latency is just retrieve + generate
        record.scores = self.score(example, record)
        return record

    @staticmethod
    def aggregate(records: list[EvalRecord]) -> dict[str, Any]:
        if not records:
            return {"n": 0, "n_errors": 0}
        # collect every metric name any record has, so subclasses can add their own
        keys = sorted({key for record in records for key in record.scores})
        n = len(records)
        # supporting-fact and joint metrics are optional in the coursework, so only report them
        # when the system really predicted supporting facts (otherwise they are just zeros)
        sp_predicted = sum(bool(r.predicted_supporting_facts) for r in records)
        if sp_predicted == 0:
            keys = [k for k in keys if not (k.startswith("supporting_fact") or k.startswith("joint"))]
        # plain mean over all records, errored questions count as 0 instead of being dropped so a flaky api can't flatter the numbers
        metrics: dict[str, Any] = {key: sum(r.scores.get(key, 0.0) for r in records) / n for key in keys}
        metrics["n"] = n
        metrics["n_errors"] = sum(r.error is not None for r in records)
        metrics["n_no_passages"] = sum(r.error == "no passages given" for r in records)
        metrics["n_api_errors"] = sum(r.error is not None and r.error != "no passages given"
                                      and "Answer:" not in r.error for r in records)
        metrics["n_empty_predictions"] = sum(not r.prediction.strip() for r in records)
        metrics["sp_predicted_fraction"] = sp_predicted / n
        clean = [r for r in records if r.error is None]
        metrics["n_clean"] = len(clean)
        for key in ("answer_em", "answer_f1"):
            if clean and key in keys:
                metrics[f"{key}_excl_errors"] = sum(r.scores.get(key, 0.0) for r in clean) / len(clean)
        metrics["mean_latency_s"] = sum(r.latency_s for r in records) / n
        metrics["retrieval_enabled"] = float(any(r.retrieved for r in records))
        # 95% bootstrap CI over questions (10k resamples) for the headline numbers
        ci = {}
        for key in ("answer_em", "answer_f1", "full_hit@5", "full_hit@10", "recall@10"):
            vals = [r.scores[key] for r in records if key in r.scores]
            if len(vals) == n:
                mean, lo, hi = bootstrap_ci(vals)
                ci[key] = {"mean": mean, "ci95_low": lo, "ci95_high": hi}
        metrics["ci95"] = ci
        # token usage, if the generator reported it
        usage = [r.generator_metadata.get("usage") for r in records if r.generator_metadata.get("usage")]
        if usage:
            metrics["prompt_tokens_total"] = sum(u.get("prompt_tokens", 0) for u in usage)
            metrics["completion_tokens_total"] = sum(u.get("completion_tokens", 0) for u in usage)
        metrics["wall_time_s_total"] = sum(r.latency_s for r in records)
        return metrics

    @staticmethod
    def breakdown(records: list[EvalRecord], by: tuple[str, ...] = ("type", "level")) -> dict[str, Any]:
        """Mean metrics grouped by example metadata (bridge/comparison, easy/medium/hard)."""
        out: dict[str, Any] = {}
        for field_name in by:
            groups: dict[str, list[EvalRecord]] = {}
            for r in records:
                groups.setdefault(str(r.example_metadata.get(field_name, "unknown")), []).append(r)
            out[field_name] = {}
            for label, group in sorted(groups.items()):
                keys = sorted({k for r in group for k in r.scores
                               if k in ("answer_em", "answer_f1") or k.startswith(("full_hit", "recall@"))})
                out[field_name][label] = {"n": len(group),
                                          **{k: sum(r.scores.get(k, 0.0) for r in group) / len(group)
                                             for k in keys}}
        # answer quality split by retrieval success, so retriever and reader failures can be told apart
        for cond_key in ("all_gold_found",):
            ok = [r for r in records if r.scores.get(cond_key) == 1.0]
            bad = [r for r in records if r.scores.get(cond_key) == 0.0]
            if ok or bad:
                out["conditional_on_retrieval"] = {
                    "all_gold_retrieved": {"n": len(ok), **{k: (sum(r.scores[k] for r in ok) / len(ok) if ok else None)
                                                           for k in ("answer_em", "answer_f1")}},
                    "gold_missing": {"n": len(bad), **{k: (sum(r.scores[k] for r in bad) / len(bad) if bad else None)
                                                      for k in ("answer_em", "answer_f1")}}}
        return out

    def provenance(self) -> dict[str, Any]:
        """What the brief asks to document: model, decoding settings, corpus, budget and code version."""
        import platform
        import subprocess
        import sys
        gen = self.generator
        retriever = self.retriever
        if self.pipeline is not None:
            gen = getattr(self.pipeline, "generators", {}).get("llm")
            retriever = getattr(self.pipeline, "retrievers", {}).get("bm25")
            retriever = getattr(retriever, "getter", retriever)
        info: dict[str, Any] = {
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "k": self.k, "oracle_passages": self.oracle,
            "pipeline_class": type(self.pipeline).__name__ if self.pipeline is not None else None,
            "generator_class": type(gen).__name__ if gen is not None else None,
            "retriever_class": type(retriever).__name__ if retriever is not None else None,
        }
        for attr in ("model_name", "temperature", "max_tokens", "prompt_type", "prompt_version"):
            if hasattr(gen, attr):
                info[f"generator_{attr}"] = getattr(gen, attr)
        prompt = getattr(getattr(gen, "prompt_manager", None), "current_prompt", None)
        if prompt is not None:
            info["generator_prompt_type"] = prompt.prompt_name
            info["generator_prompt_version"] = prompt.prompt_version
        if hasattr(retriever, "corpus_stats"):
            info["corpus"] = retriever.corpus_stats
        try:
            info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                text=True, timeout=5).stdout.strip() or None
        except Exception:
            info["git_commit"] = None
        return info

    def run(self, examples: list[Example], config: dict[str, Any] | None = None,
            resume: bool = False, retry_errors: bool = False) -> dict[str, Any]:
        from evaluation.checkpoint import Checkpoint
        provenance = self.provenance()
        config = {**(config or {}), "provenance": provenance}
        with Checkpoint(self.out_dir, examples, config, resume) as checkpoint:
            records = []
            for i, example in enumerate(examples, 1):
                record = checkpoint.get(example.id)
                if record is None or (retry_errors and record.error is not None):
                    record = self.evaluate_one(example)
                    checkpoint.put(record, self._record_to_json(record))
                    if record.error and any(marker in record.error.lower() for marker in
                                            ('ratelimiterror', 'rate limit exceeded', 'rate_limited', 'authenticationerror', 'permissiondeniederror')):
                        raise RuntimeError('API unavailable after retries. Progress saved; resume with --resume --retry-errors after resolving API limits.')
                records.append(record)
                if i == 1 or i % 25 == 0 or i == len(examples):
                    print(f"[evaluation] {i}/{len(examples)} questions", flush=True)
            metrics = self.aggregate(records)
            self.save(records, metrics, config)
            with (self.out_dir / "breakdown.json").open("w", encoding="utf-8") as f:
                json.dump(self.breakdown(records), f, indent=2, ensure_ascii=False)
            return metrics

    def _record_to_json(self, record: EvalRecord) -> dict[str, Any]:
        # RetrievalResult/Document aren't json friendly so flatten the bits we care about into plain dicts
        retrieved = []
        for result in record.retrieved:
            doc = result.document
            retrieved.append({
                "document_id": str(doc.id),
                # fall back to the id if the wiki record has no title
                "title": doc.metadata.get("title", str(doc.id)),
                "url": doc.metadata.get("url"),
                "score": float(result.score),
                "text": doc.text,
            })
        return {
            "id": record.example_id, "question": record.question,
            "gold": record.gold, "prediction": record.prediction,
            "predicted_supporting_facts": record.predicted_supporting_facts,
            "gold_supporting_facts": record.gold_supporting_facts,
            "example_metadata": record.example_metadata,
            "scores": record.scores, "error": record.error,
            "latency_s": record.latency_s, "retrieved": retrieved,
            "generator_metadata": record.generator_metadata,
        }

    def save(self, records: list[EvalRecord], metrics: dict[str, Any],
             config: dict[str, Any]) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # records.jsonl has one json object per line, easy to grep when digging into failures (includes raw llm output and retrieved passages)
        with (self.out_dir / "records.jsonl").open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(self._record_to_json(record), ensure_ascii=False) + "\n")
        with (self.out_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        # config is saved with the results so a run can be reproduced, default=str covers things json can't handle like Path objects
        with (self.out_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False, default=str)
        self.save_predictions(records, self.out_dir / "predictions.json")

    # predictions format depends on the dataset (hotpot wants answer + sp dicts) so each subclass writes its own
    @abstractmethod
    def save_predictions(self, records: list[EvalRecord], path: Path) -> None:
        raise NotImplementedError


# the brief wants the official answer-scoring functions, so these just wrap the vendored
# hotpot_evaluate_v1 code (including its yes/no/noanswer rule) instead of copying it
def normalize_answer(text: str) -> str:
    return _official_normalize(str(text))


def answer_exact_match(prediction: str, gold: str) -> float:
    return float(exact_match_score(str(prediction), str(gold)))


def answer_prf(prediction: str, gold: str) -> tuple[float, float, float]:
    """(f1, precision, recall) the same way the official script computes them."""
    result = f1_score(str(prediction), str(gold))
    # the official code returns the int tuple (0, 0, 0) for a zero score
    return tuple(float(x) for x in result)  # type: ignore[return-value]


def answer_f1(prediction: str, gold: str) -> float:
    return answer_prf(prediction, gold)[0]


def supporting_fact_scores(predicted: Iterable[Iterable[Any]],
                           gold: Iterable[Iterable[Any]]) -> tuple[float, float, float]:
    """(exact match, precision, recall) on (title, sentence_idx) sets, like the official update_sp."""
    pred_set = {(str(x[0]), int(x[1])) for x in predicted if len(x) == 2}
    gold_set = {(str(x[0]), int(x[1])) for x in gold if len(x) == 2}
    tp = len(pred_set & gold_set)
    fp, fn = len(pred_set) - tp, len(gold_set) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return (1.0 if fp + fn == 0 else 0.0), precision, recall


class HotpotQAEvaluator(BaseEvaluator):
    """Evaluator for HotpotQA's JSON development set."""
    def load_examples(self, path: str | Path, limit: int | None = None) -> list[Example]:
        with Path(path).open(encoding="utf-8") as f:
            data = json.load(f)
        # dev file is one big json list, not jsonl
        if not isinstance(data, list):
            raise ValueError("HotpotQA input must be a JSON list of examples")
        # limit is just for smoke tests (--limit 20), slices the first n questions
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be >= 0")
            data = data[:limit]
        examples = []
        for item in data:
            # fail early with a clear message rather than a keyerror deep in the run
            for required in ("_id", "question", "answer"):
                if required not in item:
                    raise ValueError(f"HotpotQA example is missing required field {required!r}")
            # keep the optional fields if present, "type" (bridge/comparison) and "level" are handy for breaking results down later
            metadata = {k: item[k] for k in ("supporting_facts", "context", "type", "level") if k in item}
            examples.append(Example(str(item["_id"]), str(item["question"]), str(item["answer"]), metadata))
        return examples

    def score(self, example: Example, record: EvalRecord) -> dict[str, float]:
        em = answer_exact_match(record.prediction, example.answer)
        f1, ans_prec, ans_rec = answer_prf(record.prediction, example.answer)
        gold_sp = example.metadata.get("supporting_facts", [])
        sp_em, sp_precision, sp_recall = supporting_fact_scores(
            record.predicted_supporting_facts, gold_sp
        )
        sp_f1 = (2 * sp_precision * sp_recall / (sp_precision + sp_recall)
                 if sp_precision + sp_recall else 0.0)
        # joint metrics as in the official script and the hotpotqa paper: P_joint = P_ans * P_sp, R_joint = R_ans * R_sp
        # (an earlier version multiplied by answer EM instead, which gave different joint P/R/F1)
        joint_em = em * sp_em
        joint_precision = ans_prec * sp_precision
        joint_recall = ans_rec * sp_recall
        joint_f1 = (2 * joint_precision * joint_recall / (joint_precision + joint_recall)
                    if joint_precision + joint_recall else 0.0)
        scores = {
            "answer_em": em, "answer_f1": f1,
            "answer_precision": ans_prec, "answer_recall": ans_rec,
            "supporting_fact_em": sp_em, "supporting_fact_precision": sp_precision,
            "supporting_fact_recall": sp_recall, "supporting_fact_f1": sp_f1,
            "joint_em": joint_em, "joint_f1": joint_f1,
            "joint_precision": joint_precision, "joint_recall": joint_recall,
        }
        # retrieval quality against the gold titles (skipped when k=0, nothing is retrieved on purpose)
        if self.k > 0 or self.oracle:
            titles = [r.document.metadata.get("title", str(r.document.id)) for r in record.retrieved]
            scores.update(retrieval_scores(titles, gold_titles(gold_sp),
                                           max_k=max(self.k, len(titles), 1)))
        return scores

    def save_predictions(self, records: list[EvalRecord], path: Path) -> None:
        # Matches HotpotQA's submission/evaluation structure. The current
        # generator supplies answer strings only; supporting facts are empty
        # unless a future generator returns them in its metadata/body.
        output = {
            "answer": {r.example_id: r.prediction for r in records},
            "sp": {r.example_id: r.predicted_supporting_facts for r in records},
        }
        # this file can go straight into the official eval script as a cross-check
        with path.open("w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
