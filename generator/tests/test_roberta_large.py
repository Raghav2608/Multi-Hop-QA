"""
Quick hardcoded smoke test for RobertaLarge on a few HotpotQA dev questions.

Paragraphs are shortened excerpts of the Wikipedia paragraphs HotpotQA ships with each
question (gold paragraphs + one distractor), so no retriever, wiki index or download needed.
    python generator/tests/test_roberta_large.py
"""
import re
import string
import sys
from pathlib import Path

# generator/tests/ -> repo root, so `generator.*` / `retriever.*` imports resolve from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from retriever.base_retriever import Document, RetrievalResult
from generator.roberta_large import RobertaLarge
from generator.tests.test_data import CASES


def normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def to_context(paragraphs):
    # descending scores so the given order is the retrieval rank
    return [RetrievalResult(Document(id=title, text=text, metadata={"title": title}), score=float(len(paragraphs) - i))
            for i, (title, text) in enumerate(paragraphs)]


if __name__ == "__main__":
    reader = RobertaLarge()
    passed = 0
    for question, gold, paragraphs in CASES:
        resp = reader.generate(question, to_context(paragraphs))
        pred = resp.body["answer"]
        # lenient match: prediction contains the gold answer or is a non-empty part of it
        ok = normalize(gold) in normalize(pred) or (normalize(pred) != "" and normalize(pred) in normalize(gold))
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {question}\n  pred={pred!r} gold={gold!r} "
              f"source={resp.metadata.get('source_title')} windows={resp.metadata.get('n_windows')}")

    # edge case: no passages -> empty answer with an error, not an exception
    resp = reader.generate("Who?", [])
    ok = resp.body["answer"] == "" and resp.error is not None
    passed += ok
    print(f"[{'PASS' if ok else 'FAIL'}] empty context -> error={resp.error!r}")

    total = len(CASES) + 1
    print(f"\n{passed}/{total} passed")
    sys.exit(0 if passed == total else 1)
