"""Pooled HotpotQA retrieval corpus and a small BM25 retriever that searches it.

The corpus takes every paragraph from the `context` field of the distractor config
(train + validation), pools them and drops duplicates by (title, text). Titles and
sentence indices are kept. Only the paragraph text and metadata are indexed, never the
questions, answers, supporting facts or any relevance labels.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import sparse

from retriever.base_retriever import Document, RetrievalResult

_TOKEN_RE = re.compile(r"\w+")
_STOP = frozenset("a an the of in on at to and or is was are were by for with as from that this it its".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


def iter_paragraphs(examples: Iterable[dict[str, Any]]) -> Iterable[tuple[str, list[str]]]:
    """Yield (title, sentences) for every context paragraph. Only the context field is read."""
    for item in examples:
        for title, sentences in item["context"]:
            yield str(title), [str(s) for s in sentences]


def build_corpus(train_json: str | Path | None, dev_json: str | Path | None,
                 out_dir: str | Path) -> dict[str, Any]:
    """Pool the paragraphs, drop duplicates and write corpus.jsonl and corpus_stats.json."""
    seen: set[tuple[str, str]] = set()
    n_raw = 0
    per_source = {"train": 0, "dev": 0}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for name, path in (("train", train_json), ("dev", dev_json)):
            if not path:
                continue
            examples = json.loads(Path(path).read_text(encoding="utf-8"))
            for title, sentences in iter_paragraphs(examples):
                n_raw += 1
                key = (title, " ".join(sentences))
                if key in seen:
                    continue
                seen.add(key)
                per_source[name] += 1
                f.write(json.dumps({"id": str(len(seen) - 1), "title": title,
                                    "sentences": sentences}, ensure_ascii=False) + "\n")
    titles = {t for t, _ in seen}
    stats = {"n_paragraphs_raw": n_raw, "n_paragraphs_dedup": len(seen),
             "n_unique_titles": len(titles), "new_from_train": per_source["train"],
             "new_from_dev": per_source["dev"],
             "dedup_key": "(title, joined sentence text)",
             "setting": "pooled HotpotQA retrieval corpus (distractor-config paragraphs), not full Wikipedia"}
    (out / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


class PooledBM25Retriever:
    """Sparse Okapi BM25 over the pooled corpus, so no Java or Pyserini is needed.

    retrieve(question, k) returns a list of RetrievalResult, which is what
    BaseEvaluator._retrieve expects. Each document carries its title and sentences in the
    metadata so supporting-fact indices can still be recovered.
    """

    def __init__(self, corpus_dir: str | Path, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        corpus_dir = Path(corpus_dir)
        self.docs: list[dict[str, Any]] = []
        with (corpus_dir / "corpus.jsonl").open(encoding="utf-8") as f:
            for line in f:
                self.docs.append(json.loads(line))
        stats_path = corpus_dir / "corpus_stats.json"
        self.corpus_stats: dict[str, Any] = (json.loads(stats_path.read_text())
                                             if stats_path.exists() else {})
        self.corpus_stats.update({"retriever": "pooled_bm25", "k1": k1, "b": b})
        self._build()

    def _build(self) -> None:
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            toks = tokenize(d["title"] + " " + " ".join(d["sentences"]))
            lengths[i] = len(toks)
            counts: dict[int, int] = {}
            for t in toks:
                j = vocab.setdefault(t, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                rows.append(i); cols.append(j); vals.append(c)
        n = len(self.docs)
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(vocab)), dtype=np.float32)
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log((n - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        avg = max(lengths.mean(), 1e-9)
        # bm25 weight for every (doc, term) worked out once up front: idf * tf*(k1+1) / (tf + k1*(1-b+b*len/avg))
        tf = tf.tocoo()
        denom = tf.data + self.k1 * (1 - self.b + self.b * lengths[tf.row] / avg)
        w = self.idf[tf.col] * tf.data * (self.k1 + 1) / denom
        self.weights = sparse.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape, dtype=np.float32)
        self.vocab = vocab

    def retrieve(self, question: str, k: int = 10) -> list[RetrievalResult]:
        term_ids = [self.vocab[t] for t in set(tokenize(question)) if t in self.vocab]
        if not term_ids:
            return []
        scores = np.asarray(self.weights[:, term_ids].sum(axis=1)).ravel()
        k = min(k, scores.size)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        results = []
        for i in top:
            if scores[i] <= 0:
                break
            d = self.docs[int(i)]
            results.append(RetrievalResult(
                Document(d["id"], text=" ".join(d["sentences"]),
                         metadata={"title": d["title"], "sentences": d["sentences"]}),
                float(scores[i])))
        return results


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build the pooled HotpotQA retrieval corpus")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--train", help="HotpotQA train json (distractor format)")
    b.add_argument("--dev", help="HotpotQA dev distractor json (context text only is used)")
    b.add_argument("--out", required=True)
    args = p.parse_args(argv)
    print(json.dumps(build_corpus(args.train, args.dev, args.out), indent=2))


if __name__ == "__main__":
    main()
