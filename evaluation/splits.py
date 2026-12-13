"""Held-out split of train, plus a ledger of every run on the official Dev set.

The brief says to tune only on a held-out part of train, freeze the method, then evaluate
on Dev and report any earlier Dev use. This module keeps track of that.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

LEDGER_NAME = "dev_runs.jsonl"


def _bucket(example_id: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{example_id}".encode()).hexdigest()
    return int(digest[:12], 16) / 16 ** 12


def split_train(train_json: str | Path, out_dir: str | Path, dev_fraction: float = 0.05,
                seed: int = 13) -> dict[str, Any]:
    """Split train into a fit part and a held-out part by hashing each question _id.

    Hashing means the split doesn't depend on file order and stays the same if the file is
    re-saved. Writes train_fit.json and train_heldout.json and returns the counts.
    """
    data = json.loads(Path(train_json).read_text(encoding="utf-8"))
    fit, held = [], []
    for item in data:
        (held if _bucket(str(item["_id"]), seed) < dev_fraction else fit).append(item)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_fit.json").write_text(json.dumps(fit), encoding="utf-8")
    (out / "train_heldout.json").write_text(json.dumps(held), encoding="utf-8")
    info = {"seed": seed, "dev_fraction": dev_fraction, "n_fit": len(fit), "n_heldout": len(held)}
    (out / "split_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def check_split_use(split: str, final: bool) -> None:
    """Stop any run on the official Dev set unless it is flagged as a final run."""
    if split == "dev" and not final:
        raise PermissionError(
            "Refusing to run on the official Dev set without --final. Tune on the "
            "held-out train split (--split train_heldout) and only run Dev once the "
            "method is frozen; every Dev run is logged in " + LEDGER_NAME)


def log_dev_run(out_dir: str | Path, config: dict[str, Any], ledger_dir: str | Path = ".") -> None:
    """Add one line to the Dev ledger so earlier Dev use can be reported."""
    entry = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "out_dir": str(out_dir), "config": config}
    with (Path(ledger_dir) / LEDGER_NAME).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")


def dev_run_count(ledger_dir: str | Path = ".") -> int:
    path = Path(ledger_dir) / LEDGER_NAME
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for _ in f)
