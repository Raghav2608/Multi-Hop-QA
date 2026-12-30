import json
import tempfile
import unittest
from pathlib import Path

from evaluation.base_evaluator import (HotpotQAEvaluator, answer_exact_match, answer_f1,
                            normalize_answer, supporting_fact_scores)
from generator.base_generator import Response
import datetime


# fake generator that always returns the same answer, so tests never hit the mistral api or load a huggingface model
class DummyGenerator:
    def __init__(self, answer="Chief of Protocol"):
        self.answer = answer

    def generate(self, query, context):
        # same shape as the real generators: error=None means success, answer lives in body["answer"]
        return Response(id="dummy", created_at=datetime.datetime.now(), error=None,
                        body={"answer": self.answer}, metadata={})


# fake retriever that finds nothing, so no wiki dump or pyserini index is needed. it has .retrieve (not .retrieve_and_get) so it exercises the plain retriever branch in _retrieve
class DummyRetriever:
    def retrieve(self, question, k):
        return []


class EvaluatorTests(unittest.TestCase):
    def test_pipeline_strategy_preserves_evidence(self):
        from evaluation.pipeline_setup import _ReplayableContentGetter
        from retriever.base_retriever import Document, RetrievalResult
        from evaluation.base_evaluator import Example
        class LazyGetter:
            def retrieve_and_get(self, query, k):
                yield RetrievalResult(Document("1", "text", {"title": "Gold"}), 2.0)
        class Pipeline:
            def __init__(self):
                self.getter = _ReplayableContentGetter(LazyGetter())
                self.calls = 0
            def strategy(self, query, k):
                self.calls += 1
                evidence = self.getter.retrieve_and_get(query, k)
                assert len(list(evidence)) == 1
                return evidence, DummyGenerator().generate(query, evidence)
        pipeline = Pipeline()
        ev = HotpotQAEvaluator(pipeline=pipeline, k=5)
        record = ev.evaluate_one(Example("q", "Who?", "Chief of Protocol",
                                         {"supporting_facts": [["Gold", 0]]}))
        self.assertIsNone(record.error)
        self.assertEqual(pipeline.calls, 1)
        self.assertEqual(len(record.retrieved), 1)
        self.assertEqual(record.scores["answer_em"], 1.0)
        self.assertEqual(record.scores["full_hit@5"], 1.0)

    def test_checkpoint_interrupt_resume(self):
        from evaluation.base_evaluator import Example
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            ev = HotpotQAEvaluator(DummyRetriever(), DummyGenerator(), out_dir=tmp)
            examples = [Example(str(i), "Who?", "Chief of Protocol") for i in range(3)]
            original = ev.evaluate_one
            with patch.object(ev, "evaluate_one", side_effect=[original(examples[0]), KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt):
                    ev.run(examples)
            with patch.object(ev, "evaluate_one", wraps=original) as call:
                metrics = ev.run(examples, resume=True)
                self.assertEqual(call.call_count, 2)
            self.assertEqual(metrics["answer_em"], 1.0)
            with self.assertRaises(ValueError):
                ev.run(examples[:2], resume=True)
            with patch.object(ev, "evaluate_one", wraps=original) as call:
                ev.run(examples, resume=True)
                self.assertEqual(call.call_count, 0)

    def test_checkpoint_retry_errors(self):
        from evaluation.base_evaluator import Example
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            ev = HotpotQAEvaluator(DummyRetriever(), DummyGenerator(), out_dir=tmp)
            examples = [Example("q", "Who?", "Chief of Protocol")]
            failed = ev.evaluate_one(examples[0])
            failed.error = "temporary failure"
            with patch.object(ev, "evaluate_one", return_value=failed):
                ev.run(examples)
            with patch.object(ev, "evaluate_one", wraps=ev.evaluate_one) as call:
                ev.run(examples, resume=True, retry_errors=True)
                self.assertEqual(call.call_count, 1)

    def test_normalisation(self):
        # lowercase, article and punctuation stripping all in one go
        self.assertEqual(normalize_answer("The Chief of Protocol!"), "chief of protocol")

    def test_answer_metrics(self):
        # em ignores case and articles so these count as identical
        self.assertEqual(answer_exact_match("The Chief of Protocol", "chief of protocol"), 1.0)
        # 2 of 2 predicted tokens are right (precision 1.0), 2 of 3 gold tokens found (recall 0.67), so f1 = 0.8
        self.assertAlmostEqual(answer_f1("chief protocol", "chief of protocol"), 0.8)

    def test_supporting_fact_metrics(self):
        em, precision, recall = supporting_fact_scores(
            [["Shirley Temple", 0], ["Kiss and Tell", 1]],
            [["Shirley Temple", 0]],
        )
        # predicted one extra fact: not an exact match, precision halves, but recall is still perfect since the gold fact was found
        self.assertEqual(em, 0.0)
        self.assertEqual(precision, 0.5)
        self.assertEqual(recall, 1.0)

    # end to end smoke test: load a tiny dev file, run the whole loop and check the output files get written
    def test_load_and_run_saves_hotpot_format(self):
        # temp dir so nothing is left behind in runs/ after the test
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "dev.json"
            # a one question dev set in the real hotpot format
            dev.write_text(json.dumps([{
                "_id": "q1", "question": "Who?", "answer": "Chief of Protocol",
                "supporting_facts": [["Shirley Temple", 0]], "context": []
            }]), encoding="utf-8")
            evaluator = HotpotQAEvaluator(DummyRetriever(), DummyGenerator(), k=1,
                                          out_dir=Path(tmp) / "run")
            examples = evaluator.load_examples(dev)
            metrics = evaluator.run(examples)
            # dummy generator always gives the gold answer so em should be perfect
            self.assertEqual(metrics["answer_em"], 1.0)
            self.assertTrue((Path(tmp) / "run" / "records.jsonl").exists())
            # predictions.json should have the answer + sp layout the official hotpot script expects
            predictions = json.loads((Path(tmp) / "run" / "predictions.json").read_text())
            self.assertEqual(predictions["answer"]["q1"], "Chief of Protocol")
            # sp is an empty list here since the dummy predicts none, but the key still has to exist
            self.assertIn("q1", predictions["sp"])


if __name__ == "__main__":
    unittest.main()
