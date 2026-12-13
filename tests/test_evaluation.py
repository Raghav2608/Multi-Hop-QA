"""Tests for the evaluation package, including a comparison against the official HotpotQA script."""
import datetime
import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from base_evaluator import HotpotQAEvaluator
from evaluation import hotpot_official as official
from evaluation.cases import tag, taxonomy
from evaluation.compare_runs import compare_pair, summarise_repeats
from evaluation.pooled_corpus import PooledBM25Retriever, build_corpus
from evaluation.retrieval_metrics import gold_titles, retrieval_scores
from evaluation.splits import check_split_use, dev_run_count, log_dev_run, split_train
from evaluation.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap
from generator.base_generator import Response

ANSWERS = ["yes", "no", "Paris", "the Eiffel Tower", "1957", "Fran Drescher", "United States", "noanswer"]


def run_official(pred_path, gold_path):
    """The official script prints its metrics dict on the last line instead of returning it."""
    import ast
    buf = io.StringIO()
    with redirect_stdout(buf):
        official.eval(str(pred_path), str(gold_path))
    return ast.literal_eval(buf.getvalue().strip().splitlines()[-1])


class ScriptedGenerator:
    """Returns a pre-set (answer, supporting_facts) for each question text."""
    def __init__(self, script):
        self.script = script

    def generate(self, query, context):
        ans, sp = self.script[query]
        return Response(id="x", created_at=datetime.datetime.now(), error=None,
                        body={"answer": ans}, metadata={"supporting_facts": sp})


def make_example(i, rng):
    titles = [f"T{i}_{j}" for j in range(4)]
    context = [[t, [f"{t} sentence {s}." for s in range(3)]] for t in titles]
    sp = [[titles[0], rng.randrange(3)], [titles[1], rng.randrange(3)]]
    return {"_id": f"q{i}", "question": f"question {i} about {titles[0]} and {titles[1]}?",
            "answer": rng.choice(ANSWERS), "supporting_facts": sp, "context": context,
            "type": rng.choice(["bridge", "comparison"]), "level": rng.choice(["easy", "medium", "hard"])}


def perturb(ans, rng):
    return rng.choice([ans, ans + " extra", "the " + ans, rng.choice(ANSWERS), "", ans.upper(), f"{ans}, France"])


class OfficialEquivalence(unittest.TestCase):
    """Our per-question scores, averaged, should match hotpot_evaluate_v1 on the same predictions."""

    def test_matches_official_script(self):
        rng = random.Random(7)
        data = [make_example(i, rng) for i in range(300)]
        script, pred = {}, {"answer": {}, "sp": {}}
        for ex in data:
            ans = perturb(ex["answer"], rng)
            sp = [list(f) for f in ex["supporting_facts"]]
            roll = rng.random()
            if roll < 0.3:
                sp = sp[:1]
            elif roll < 0.5:
                sp = sp + [[ex["context"][2][0], 0]]
            elif roll < 0.6:
                sp = []
            script[ex["question"]] = (ans, sp)
            pred["answer"][ex["_id"]], pred["sp"][ex["_id"]] = ans, sp
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "gold.json").write_text(json.dumps(data)); (tmp / "pred.json").write_text(json.dumps(pred))
            off = run_official(tmp / "pred.json", tmp / "gold.json")
            ev = HotpotQAEvaluator(None, ScriptedGenerator(script), k=0, out_dir=tmp / "run")
            ours = ev.run(ev.load_examples(tmp / "gold.json"))
            # the saved predictions.json should also load in the official script
            off2 = run_official(tmp / "run" / "predictions.json", tmp / "gold.json")
        pairs = {"answer_em": "em", "answer_f1": "f1", "answer_precision": "prec", "answer_recall": "recall",
                 "supporting_fact_em": "sp_em", "supporting_fact_f1": "sp_f1",
                 "supporting_fact_precision": "sp_prec", "supporting_fact_recall": "sp_recall",
                 "joint_em": "joint_em", "joint_f1": "joint_f1",
                 "joint_precision": "joint_prec", "joint_recall": "joint_recall"}
        for mine, theirs in pairs.items():
            self.assertAlmostEqual(ours[mine], off[theirs], places=9, msg=mine)
            self.assertAlmostEqual(off2[theirs], off[theirs], places=9, msg=f"saved predictions {theirs}")

    def test_yes_no_rule_and_joint_regression(self):
        from base_evaluator import answer_f1
        self.assertEqual(answer_f1("yes it is", "yes"), 0.0)       # this used to give 0.5
        self.assertEqual(answer_f1("no", "yes"), 0.0)
        ev = HotpotQAEvaluator(None, ScriptedGenerator({"q": ("Paris, France", [["A", 0], ["B", 1]])}), k=0)
        from base_evaluator import EvalRecord, Example
        example = Example("1", "q", "Paris", {"supporting_facts": [["A", 0], ["C", 2]]})
        rec = EvalRecord("1", "q", "Paris", prediction="Paris, France", predicted_supporting_facts=[["A", 0], ["B", 1]])
        self.assertAlmostEqual(ev.score(example, rec)["joint_f1"], 1 / 3, places=6)  # value from the official script

    def test_sp_not_reported_when_not_predicted(self):
        rng = random.Random(1)
        data = [make_example(i, rng) for i in range(5)]
        script = {ex["question"]: (ex["answer"], []) for ex in data}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "g.json").write_text(json.dumps(data))
            ev = HotpotQAEvaluator(None, ScriptedGenerator(script), k=0, out_dir=Path(tmp) / "r")
            m = ev.run(ev.load_examples(Path(tmp) / "g.json"))
        self.assertNotIn("joint_f1", m); self.assertNotIn("supporting_fact_f1", m)
        self.assertEqual(m["sp_predicted_fraction"], 0.0)


class RetrievalMetricTests(unittest.TestCase):
    def test_full_hit_and_recall(self):
        gold = gold_titles([["A", 0], ["A", 3], ["B", 1]])
        self.assertEqual(gold, ["a", "b"])
        s = retrieval_scores(["x", "A", "y", "b"], gold, max_k=4)
        self.assertEqual(s["recall@1"], 0.0); self.assertEqual(s["recall@2"], 0.5)
        self.assertEqual(s["full_hit@2"], 0.0); self.assertEqual(s["full_hit@4"], 1.0)
        self.assertEqual(s["mrr_first_gold"], 0.5); self.assertEqual(s["all_gold_found"], 1.0)
        miss = retrieval_scores(["x"], gold, max_k=1)
        self.assertEqual(miss["mrr_first_gold"], 0.0); self.assertEqual(miss["all_gold_found"], 0.0)


class PooledCorpusTests(unittest.TestCase):
    def _data(self):
        def ex(i, ctx, sp):
            return {"_id": str(i), "question": "q", "answer": "a", "supporting_facts": sp, "context": ctx,
                    "type": "bridge", "level": "easy"}
        return ([ex(1, [["Cats", ["Cats purr.", "Cats nap."]], ["Dogs", ["Dogs bark loudly."]]], [["Cats", 0]]),
                 ex(2, [["Cats", ["Cats purr.", "Cats nap."]], ["Rome", ["Rome is in Italy."]]], [["Rome", 0]])],
                [ex(3, [["Rome", ["Rome is in Italy."]], ["Paris", ["Paris is in France."]]], [["Paris", 0]])])

    def test_dedup_stats_no_label_leak_and_search(self):
        train, dev = self._data()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "t.json").write_text(json.dumps(train)); (tmp / "d.json").write_text(json.dumps(dev))
            stats = build_corpus(tmp / "t.json", tmp / "d.json", tmp / "c")
            self.assertEqual(stats["n_paragraphs_raw"], 6)
            self.assertEqual(stats["n_paragraphs_dedup"], 4)          # Cats, Dogs, Rome, Paris
            raw = (tmp / "c" / "corpus.jsonl").read_text()
            for forbidden in ("supporting_facts", "answer", "question", "level"):
                self.assertNotIn(forbidden, raw)                         # labels never get into the index
            ret = PooledBM25Retriever(tmp / "c")
            top = ret.retrieve("which language barks Dogs bark", k=2)
            self.assertEqual(top[0].document.metadata["title"], "Dogs")
            self.assertEqual(ret.retrieve("zzzz unknownword", k=3), [])
            self.assertIn("pooled", ret.corpus_stats["setting"])


class SplitTests(unittest.TestCase):
    def test_split_deterministic_and_guard(self):
        data = [{"_id": str(i)} for i in range(1000)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp); (tmp / "tr.json").write_text(json.dumps(data))
            a = split_train(tmp / "tr.json", tmp / "o1", 0.1, seed=3)
            b = split_train(tmp / "tr.json", tmp / "o2", 0.1, seed=3)
            self.assertEqual(a, b)
            self.assertEqual(a["n_fit"] + a["n_heldout"], 1000)
            self.assertTrue(60 < a["n_heldout"] < 140)
            fit = {x["_id"] for x in json.loads((tmp / "o1" / "train_fit.json").read_text())}
            held = {x["_id"] for x in json.loads((tmp / "o1" / "train_heldout.json").read_text())}
            self.assertFalse(fit & held)
            check_split_use("train_heldout", final=False)
            with self.assertRaises(PermissionError):
                check_split_use("dev", final=False)
            check_split_use("dev", final=True)
            self.assertEqual(dev_run_count(tmp), 0)
            log_dev_run("runs/x", {"k": 5}, tmp)
            self.assertEqual(dev_run_count(tmp), 1)


class StatsTests(unittest.TestCase):
    def test_bootstrap_and_paired(self):
        mean, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 0, 1, 1, 1], n_boot=2000)
        self.assertTrue(lo <= mean <= hi)
        a = [0] * 100; b = [1] * 40 + [0] * 60
        r = paired_bootstrap(a, b, n_boot=2000)
        self.assertEqual((r["wins"], r["ties"], r["losses"]), (40, 60, 0))
        self.assertGreater(r["ci_low"], 0); self.assertLess(r["p_value"], 0.01)
        same = paired_bootstrap(b, b, n_boot=500)
        self.assertEqual(same["delta"], 0.0)

    def test_mcnemar_exact_known_value(self):
        # b=1, c=9 -> two-sided exact p = 2 * P(X<=1 | n=10) = 2 * 11/1024
        ca = [True] + [False] * 9 + [True] * 5
        cb = [False] + [True] * 9 + [True] * 5
        res = mcnemar_exact(ca, cb)
        self.assertEqual((res["a_only"], res["b_only"]), (1, 9))
        self.assertAlmostEqual(res["p_value"], 22 / 1024, places=9)
        self.assertEqual(mcnemar_exact([True, False], [True, False])["p_value"], 1.0)


class EndToEnd(unittest.TestCase):
    """Real retriever with scripted generators on made-up data, then compare, taxonomy and cases."""

    def test_pipeline(self):
        rng = random.Random(3)
        data = [make_example(i, rng) for i in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "d.json").write_text(json.dumps(data))
            build_corpus(None, tmp / "d.json", tmp / "corpus")
            retriever = PooledBM25Retriever(tmp / "corpus")
            good = {ex["question"]: (ex["answer"], ex["supporting_facts"]) for ex in data}
            bad = {ex["question"]: (ex["answer"] if i % 3 else "wrong", []) for i, ex in enumerate(data)}
            runs = {}
            for name, script, kw in (("good", good, {"k": 5}), ("bad", bad, {"k": 5}), ("oracle", good, {"k": 2, "oracle": True}),
                                     ("none", bad, {"k": 0})):
                ev = HotpotQAEvaluator(retriever if kw.get("k") and not kw.get("oracle") else None,
                                       ScriptedGenerator(script), out_dir=tmp / name, **kw)
                m = ev.run(ev.load_examples(tmp / "d.json"), config={"name": name})
                runs[name] = m
                for f in ("metrics.json", "records.jsonl", "predictions.json", "config.json", "breakdown.json"):
                    self.assertTrue((tmp / name / f).exists(), f"{name}/{f}")
            self.assertEqual(runs["oracle"]["full_hit@2"], 1.0)              # the oracle gets both gold pages
            self.assertGreater(runs["good"]["full_hit@5"], 0.9)              # the titles are in the text so bm25 finds them
            self.assertNotIn("full_hit@5", runs["none"])                     # no retrieval means no retrieval metrics
            self.assertIn("ci95", runs["good"])
            cfg = json.loads((tmp / "good" / "config.json").read_text())
            self.assertIn("corpus", cfg["provenance"]); self.assertEqual(cfg["provenance"]["k"], 5)
            cmp_ = compare_pair(tmp / "bad", tmp / "good", n_boot=500)
            self.assertEqual(cmp_["n_shared"], 60)
            self.assertGreater(cmp_["overall"]["answer_em"]["B_minus_A"]["delta"], 0)
            self.assertIn("mcnemar_exact", cmp_["overall"]["answer_em"])
            rep = summarise_repeats([tmp / "good", tmp / "bad"])
            self.assertEqual(rep["answer_em"]["runs"], 2)
            from evaluation.compare_runs import load_records
            recs = load_records(tmp / "bad")
            tx = taxonomy(recs)
            self.assertEqual(sum(tx["counts"].values()), 60)
            self.assertTrue(all(tag(r) for r in recs.values()))


if __name__ == "__main__":
    unittest.main()
