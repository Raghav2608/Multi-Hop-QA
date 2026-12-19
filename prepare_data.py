"""Pulls HotpotQA (distractor config) from Hugging Face and writes it back out in the
official json layout that baselines.py and evaluate_hotpotqa.py read.

The "validation" split on Hugging Face is the official Dev set.
"""
import json
from pathlib import Path

from datasets import load_dataset


def to_official(ex):
    # hugging face keeps context and supporting_facts as parallel lists, the official format
    # wants [title, sentences] and [title, sentence_id] pairs
    return {
        "_id": ex["id"],
        "question": ex["question"],
        "answer": ex["answer"],
        "type": ex["type"],
        "level": ex["level"],
        "supporting_facts": [[t, int(i)] for t, i in zip(ex["supporting_facts"]["title"],
                                                         ex["supporting_facts"]["sent_id"])],
        "context": [[t, list(s)] for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])],
    }


def main(out_dir="."):
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", token=False)
    # hugging face calls the dev set "validation"
    for split, name in (("train", "hotpot_train_v1.1.json"), ("validation", "hotpot_dev_distractor_v1.json")):
        rows = [to_official(ex) for ex in ds[split]]
        path = Path(out_dir) / name
        path.write_text(json.dumps(rows), encoding="utf-8")
        print(f"{split}: {len(rows)} questions -> {path}")


if __name__ == "__main__":
    main()