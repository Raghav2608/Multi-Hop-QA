"""Offline regression checks for the evaluator's API guard and checkpoint safety."""
import datetime
import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from unittest.mock import Mock, patch

from evaluation.base_evaluator import Example, HotpotQAEvaluator
from evaluation import api_retry
from generator.base_generator import Response


class RateLimitError(Exception):
    status_code = 429


class APIRetryTests(unittest.TestCase):
    def test_transient_retry(self):
        call = Mock(side_effect=[RateLimitError("rate limit"), "ok"])
        with patch.object(api_retry, "_last", None), patch.object(api_retry.time, "sleep") as sleep:
            result = api_retry.request_with_retry(call, min_interval=0, retries=1)
        self.assertEqual(result, "ok")
        self.assertEqual(call.call_count, 2)
        self.assertEqual(call.call_args.kwargs["num_retries"], 0)
        self.assertTrue(any(c.args[0] >= 15 for c in sleep.call_args_list))

    def test_permanent_rate_limit_stops_and_resumes(self):
        class Generator:
            def __init__(self):
                self.failed = True
            def generate(self, query, context):
                if self.failed:
                    return Response("x", datetime.datetime.now(), "RateLimitError: 429", {"answer": ""})
                return Response("x", datetime.datetime.now(), None, {"answer": "yes"})

        with tempfile.TemporaryDirectory() as temp:
            gen = Generator()
            ev = HotpotQAEvaluator(generator=gen, k=0, out_dir=temp)
            examples = [Example(str(i), "Question?", "yes") for i in range(2)]
            with self.assertRaisesRegex(RuntimeError, "Progress saved"):
                ev.run(examples)
            with closing(sqlite3.connect(Path(temp) / "checkpoint.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM records").fetchone()[0], 1)
            gen.failed = False
            self.assertEqual(ev.run(examples, resume=True, retry_errors=True)["answer_em"], 1.0)


if __name__ == "__main__":
    unittest.main()
