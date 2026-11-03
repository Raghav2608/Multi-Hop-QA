"""
Quick hardcoded smoke test for ElectraLarge on a few HotpotQA dev questions.

Uses the same cases as test_roberta_large.py (shortened gold paragraphs + one distractor),
so no retriever, wiki index or download needed.
    python generator/tests/test_electra_large.py
"""
import sys
from pathlib import Path

# generator/tests/ -> repo root, so `generator.*` / `retriever.*` imports resolve from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from generator.electra_large import ElectraLarge
from generator.tests.test_data import CASES
from generator.tests.test_roberta_large import normalize, to_context


if __name__ == "__main__":
    reader = ElectraLarge()
    passed = 0
    for question, gold, paragraphs in CASES:
        resp = reader.generate(question, to_context(paragraphs))
        pred = resp.body["answer"]
        # lenient match: prediction contains the gold answer or is a non-empty part of it
        ok = normalize(gold) in normalize(pred) or (normalize(pred) != "" and normalize(pred) in normalize(gold))
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {question}\n  pred={pred!r} gold={gold!r} "
              f"score={resp.metadata.get('score')}")

    # edge case: no passages -> empty answer, not an exception
    resp = reader.generate("Who?", [])
    ok = resp.body["answer"] == ""
    passed += ok
    print(f"[{'PASS' if ok else 'FAIL'}] empty context -> answer={resp.body['answer']!r}")

    total = len(CASES) + 1
    print(f"\n{passed}/{total} passed")
    sys.exit(0 if passed == total else 1)
