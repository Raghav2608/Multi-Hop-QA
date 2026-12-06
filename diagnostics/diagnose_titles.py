"""
Check whether link targets in the HotpotQA wiki dump match article titles in WikiIndex.
No graph needed.

    python -m diagnose_titles --scan 5000

Env vars: PP_WIKIDUMP_PATH, WIKIDUMP_JSON_INDEX_PATH
"""
from __future__ import annotations

import argparse
import os
import re
from collections import Counter
from urllib.parse import unquote
from pathlib import Path
HREF_RE = re.compile(r'href="([^"]+)"')
ROOT = Path(r"D:\Datasets\hotpotQA")
DUMP_PATH = ROOT /r"hotpotqa_fullwiki_dump\enwiki-20171001-pages-meta-current-withlinks-processed"
GRAPH_DIR = ROOT / "graph_dir"
INDEX_PATH = ROOT / "wikidump_index.json"
CACHE_DIR = ROOT / "hugging_face_wiki"

def norm(t: str) -> str:
    t = unquote(t).split("#", 1)[0]
    return t.replace("_", " ").strip().casefold()


def get_links(rec) -> tuple[list[str], str]:
    """Return (links, source) trying out_links first, then text_with_links."""
    links = list(getattr(rec, "out_links", None) or [])
    if links:
        return links, "out_links"
    twl = getattr(rec, "text_with_links", None)
    if twl:
        found = []
        for para in twl:
            for sent in (para if isinstance(para, list) else [para]):
                found.extend(HREF_RE.findall(sent))
        return found, "text_with_links"
    return [], "none"


def classify_miss(link: str, normed: dict) -> str:
    if "#" in link:
        base = norm(link)
        if base in normed:
            return "fixed by stripping #fragment"
    if "%" in link and norm(link) in normed:
        return "fixed by URL-decoding"
    if "_" in link and norm(link) in normed:
        return "fixed by underscore->space"
    if norm(link) in normed:
        return "fixed by casefold"
    return "still unresolved (redirect / not in dump)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=int, default=5000, help="records to scan")
    ap.add_argument("--show", type=int, default=15, help="unresolved samples to print")
    a = ap.parse_args()

    from dotenv import load_dotenv
    from wikidump_loader.index_wikidump import WikiIndex
    load_dotenv()
    idx = WikiIndex.load(os.getenv("PP_WIKIDUMP_PATH"), INDEX_PATH)

    print("=== 1. Index types ===")
    k = next(iter(idx.ids.keys()))
    t, p = next(iter(idx.titles.items()))
    print(f"ids key type      : {type(k).__name__} e.g. {k!r}")
    print(f"titles            : {len(idx.titles):,} entries, e.g. {t!r} -> {p!r} ({type(p).__name__})")
    exact = {title: pid for title, pid in idx.titles.items()}
    normed: dict[str, object] = {}
    collisions = 0
    for title, pid in idx.titles.items():
        n = norm(title)
        if n in normed and normed[n] != pid:
            collisions += 1
        normed[n] = pid
    print(f"normalised titles : {len(normed):,} unique ({collisions} collisions from casefolding)")

    print("\n=== 2. Link resolution ===")
    seen = with_links = total = hit_exact = hit_norm = 0
    sources: Counter = Counter()
    miss_kinds: Counter = Counter()
    unresolved: list[str] = []
    exact_miss_samples: list[str] = []

    for rec in idx.iter_records():
        seen += 1
        links, src = get_links(rec)
        sources[src] += 1
        if links:
            with_links += 1
        for l in links:
            total += 1
            if l in exact:
                hit_exact += 1
                continue
            if len(exact_miss_samples) < a.show:
                exact_miss_samples.append(l)
            kind = classify_miss(l, normed)
            miss_kinds[kind] += 1
            if norm(l) in normed:
                hit_norm += 1
            elif len(unresolved) < a.show:
                unresolved.append(l)
        if seen >= a.scan:
            break

    hit_norm += hit_exact
    print(f"records scanned           : {seen}")
    print(f"link source used          : {dict(sources)}")
    print(f"records with >=1 link     : {with_links} ({with_links / max(seen, 1):.1%})")
    if total == 0:
        print("\n>>> NO LINKS FOUND on any record. Neither rec.out_links nor rec.text_with_links "
              "has data. Fix extraction in WikiIndex (parse hrefs from text_with_links).")
        return
    print(f"links total               : {total:,} ({total / seen:.1f} per article)")
    print(f"exact title match         : {hit_exact:,} ({hit_exact / total:.1%})  <- your old approach")
    print(f"after normalising         : {hit_norm:,} ({hit_norm / total:.1%})")

    print("\n=== 3. Why exact matching missed ===")
    for kind, c in miss_kinds.most_common():
        print(f"  {c:>8,}  {kind}")

    print("\n=== 4. Samples that missed exact matching ===")
    for l in exact_miss_samples:
        print(f"  {l!r} -> norm {norm(l)!r} -> {'MATCH' if norm(l) in normed else 'no match'}")

    print("\n=== 5. Samples unresolved even after normalising ===")
    for l in unresolved:
        print(f"  {l!r}")
    print("\n(These are typically redirects or pages outside the dump; "
          "a small residual is expected and safe to drop.)")


if __name__ == "__main__":
    main()