from __future__ import annotations
import bz2
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from retriever.base_retriever import RetrievalResult, Document
from typing import Iterable, Iterator
import urllib.parse
import warnings
from retriever.retriever_factory import retriever_factory
"""
JSON index for lookup by id, URL in the HotpotQA Wikipedia dump.
This file features a class for creating and loading a JSON index for finding specific
wikipedia pages in the HotpotQA WikiDump dataset via their ID.

Set up: 
- The HotpotQA Wikidump can be downloaded here: https://hotpotqa.github.io/wiki-readme.html 
- Requires the outer .tar.bz2 to be unpacked ONCE (inner files stay compressed):
    tar -xjf enwiki-20171001-pages-meta-current-withlinks-processed.tar.bz2

This is what the retrieval of one wikipedia page's data will look like:  
    Index file layout (kept compact, because ~5 million articles):
        {
        "url_template": "https://en.wikipedia.org/wiki?curid={id}",
        "files":  ["CC/wiki_25.bz2", "CC/wiki_39.bz2", ...],
        "ids":    {"7533751": [0, 3], ...},              # id -> [file index, line number]
        "titles": {"one night stand (1984 film)": 7533751, ...}
        }
 
Usage:
    idx = WikiIndex.build("enwiki-...-processed", "wiki_index.json")   # once if you don't have JSON index built
    idx = WikiIndex.load("enwiki-...-processed", "wiki_index.json")    # later 
    idx.location(7533751)
    # {'id': 7533751, 'url': 'https://en.wikipedia.org/wiki?curid=7533751',
    #  'directory': 'CC', 'file': 'wiki_25.bz2', 'line': 3}
    rec = idx.get_by_id(7533751)
    rec = idx.get_by_url("https://en.wikipedia.org/wiki?curid=7533751")
"""

#  --- Constants and Variables  ---

ROOT = Path(r"D:\Datasets\hotpotQA")
DUMP_DIR = ROOT / "enwiki-20171001-pages-meta-current-withlinks-processed"
INDEX_PATH = ROOT / "wikidump_index.json"
URL_TEMPLATE = "https://en.wikipedia.org/wiki?curid={id}"

#  Regex to find ID from id field or URL in wikidump .bz2 file records
_ID_RE = re.compile(r'(?<!\\)"id":\s*(\d+)')
_URL_ID_RE = re.compile(r'(?<!\\)"url":\s*"[^"]*curid=(\d+)')

#  --- Utility Functions ---
_HREF_RE = re.compile(r'<a\s+[^>]*?href="([^"]+)"')

def normalize_title(title: str) -> str:
    """Decode URL-encoding, replace underscores, and lowercase for reliable matching."""
    decoded = urllib.parse.unquote(title)
    return decoded.replace("_", " ").strip().lower()


def _as_paragraphs(value):
    """Wrap a single-paragraph value (abstracts archive) as a list of paragraphs."""
    if not value:
        return value
    if isinstance(value[0], str):  # text: [sentence]
        return [value]
    if (
        value[0] and value[0][0] and isinstance(value[0][0][0], int)
    ):  # charoffset: [sentence][token][start, end]
        return [value]
    return value


def extract_id(line: str) -> int:
    """Return the wiki page id from one JSON line, without parsing the large
    text/charoffset fields. Tries the "id" key, then the curid in "url",
    then falls back to a full JSON parse."""
    m = _ID_RE.search(line) or _URL_ID_RE.search(line)
    if m:
        return int(m.group(1))
    return int(json.loads(line)["id"])


#  --- Custom data type ---
@dataclass
class WikiRecord:
    """Data strcuture for one Wikipedia article (or abstract) from the HotpotQA dump."""

    id: int
    url: str
    title: str
    text: list[list[str]]  # [paragraph][sentence]
    charoffset: list = field(
        default_factory=list, repr=False
    )  # [paragraph][sentence][token] -> [start, end]
    text_with_links: Optional[list[list[str]]] = field(default=None, repr=False)
    charoffset_with_links: Optional[list] = field(default=None, repr=False)

    @classmethod
    def from_dict(cls, d: dict) -> "WikiRecord":
        return cls(
            id=int(d["id"]),
            url=d["url"],
            title=d["title"],
            text=_as_paragraphs(d.get("text", [])),
            charoffset=_as_paragraphs(d.get("charoffset", [])),
            text_with_links=_as_paragraphs(d.get("text_with_links")),
            charoffset_with_links=_as_paragraphs(d.get("charoffset_with_links")),
        )

    @classmethod
    def from_json(cls, line: str) -> "WikiRecord":
        return cls.from_dict(json.loads(line))

    @property
    def full_text(self) -> str:
        """Paragraphs joined by newlines, sentences joined by spaces."""
        return "\n".join(
            " ".join(s.strip() for s in para).strip()
            for para in self.text
            if para
        )

    def to_document(self, include_title: bool = True) -> Document:
        body = self.full_text
        return Document(
            id=str(self.id),
            text=f"{self.title}\n{body}" if include_title else body,
            metadata={
                "title": self.title,
                "url": self.url,
                "n_paragraphs": len(self.text),
            },
        )

    def to_retrieval_result(self, score: float = 0.0) -> RetrievalResult:
        return RetrievalResult(document=self.to_document(), score=score)

    @property
    def out_links(self) -> list[str]:
        """Unique normalized link targets, parsed from the inline <a href> tags in `text`."""
        source = self.text_with_links or self.text
        if not source:
            return []
        seen: set[str] = set()
        links: list[str] = []
        for para in source:
            for sentence in para:
                for raw_href in _HREF_RE.findall(sentence):
                    # raw '#' marks a section anchor; strip it before decoding
                    norm = normalize_title(raw_href.split("#", 1)[0])
                    if norm and norm not in seen:
                        seen.add(norm)
                        links.append(norm)
        return links

def records_to_results(
    records: Iterable[WikiRecord],
    scores: Iterable[float] | None = None,
) -> Iterator[RetrievalResult]:
    """Lazily convert records to results.

    If `scores` is None, every result gets score 0.0 (i.e. unranked).
    """
    if scores is None:
        for r in records:
            yield r.to_retrieval_result()
    else:
        for r, s in zip(records, scores, strict=True):
            yield r.to_retrieval_result(score=s)



#  --- Main Wikidump Indexing Class ---
class WikiIndex:
    def __init__(self, root_dir: str, data: dict, cache_files: int = 32):
        # Path to wikidump dataset (uncompressed tar)
        self.root = Path(root_dir)
        # URL template of all wiki pages
        self.url_template = data.get("url_template", URL_TEMPLATE)
        # List of all the bz2 files in wiki dataset (Ordered)
        self.files: list[str] = data["files"]
        # Maps wiki IDs to [list index of file in self.files, line index of wiki record]
        self.ids: dict[str, list[int]] = data["ids"]
        # Caching
        self.titles: dict[str, int] = data.get("titles", {})
        self.fallback_searcher = None
        self._lines = lru_cache(maxsize=cache_files)(self._read_lines)

    @classmethod
    def build(cls, root_dir: str, index_path: str, verbose: bool = True):
        root = Path(root_dir)
        bz2_paths = sorted(root.glob("*/wiki_*.bz2"))
        if not bz2_paths:
            raise FileNotFoundError(f"No */wiki_*.bz2 files under {root}.")

        files, ids, titles = [], {}, {}
        for file_idx, path in enumerate(bz2_paths):
            files.append(path.relative_to(root).as_posix())
            with bz2.open(path, "rt", encoding="utf-8") as f:
                for line_no, line in enumerate(f):
                    if not line.strip():
                        continue
                    # Parse minimal fields or use regex for title + id
                    rec = json.loads(line)
                    page_id = int(rec["id"])
                    ids[str(page_id)] = [file_idx, line_no]
                    titles[normalize_title(rec["title"])] = page_id

            if verbose and ((file_idx + 1) % 500 == 0 or file_idx + 1 == len(bz2_paths)):
                print(f"indexed {file_idx + 1:,}/{len(bz2_paths):,} files")

        data = {
            "url_template": URL_TEMPLATE,
            "files": files,
            "ids": ids,
            "titles": titles,
        }
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        return cls(root_dir, data)

    @classmethod
    def load(cls, root_dir: str, index_path: str) -> "WikiIndex":
        """
        Load the Wikidump index in via an already compiled .json file
        created from WikiIndex.build()
        """
        with open(index_path, encoding="utf-8") as f:
            return cls(root_dir, json.load(f))

    def location(self, page_id: int) -> Optional[dict]:
        """
        Given a wiki ID, return the directory, file and line number
        the wiki record is located in.
        """
        entry = self.ids.get(str(int(page_id)))
        if entry is None:
            return None
        directory, file_name = self.files[entry[0]].split("/")
        return {
            "id": int(page_id),
            "url": self.url_template.format(id=int(page_id)),
            "directory": directory,
            "file": file_name,
            "line": entry[1],
        }

    def get_by_id(self, page_id: int) -> WikiRecord | None:
        entry = self.ids.get(str(int(page_id)))
        rec = self._load(*entry) if entry else None
        if rec is not None:
            return rec

        # Fallback: reconstruct WikiRecord from Pyserini's stored Lucene document
        searcher = getattr(self, "fallback_searcher", None)
        if searcher is not None:
            lucene_doc = searcher.doc(str(int(page_id)))
            if lucene_doc is not None:
                payload = json.loads(lucene_doc.raw())
                title = payload.get("title", "")
                text_str = payload.get("text", "")
                sentences = [s.strip() for s in text_str.split(". ") if s.strip()]
                return WikiRecord(
                    id=str(int(page_id)),
                    title=title,
                    text=[sentences],
                    out_links=[],
                )
        return None

    def _load(self, file_idx: int, line_no: int) -> WikiRecord | None:
        """
        Read one record from a file in the WikiDump. Unpack it first
        if not unpacked. Return it as a WikiRecord dataclass, or None if missing.
        """
        lines = self._lines(file_idx)
        if not lines or line_no >= len(lines):
            return None
        return WikiRecord.from_json(lines[line_no])

    def _read_lines(self, file_idx: int) -> tuple[str, ...]:
        """
        Read contents of a bz2 file from the WikiDump uncompressed tar.
        Returns an empty tuple if an individual shard file is missing.
        """
        file_path = self.root / self.files[file_idx]
        if not file_path.exists():
            warnings.warn(f"Missing WikiDump shard (skipping): {file_path}")
            return ()
        try:
            with bz2.open(file_path, "rt", encoding="utf-8") as f:
                return tuple(f.readlines())
        except OSError as e:
            warnings.warn(f"Corrupt WikiDump shard {file_path} (skipping): {e}")
            return ()
    
    def iter_records(self) -> Iterator[WikiRecord]:
            """Stream all records sequentially without polluting the LRU cache."""
            for rel_path in self.files:
                with bz2.open(self.root / rel_path, "rt", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            yield WikiRecord.from_json(line)

if __name__ == "__main__":
    if INDEX_PATH.exists():
        wiki_index = WikiIndex.load(DUMP_DIR, INDEX_PATH) 
    else:
        wiki_index = WikiIndex.build(
            DUMP_DIR, INDEX_PATH
        ) #  scans the dump once, then saves so next time you can just read from the json 

    print(wiki_index.location(12))
    print(wiki_index.get_by_id(12))
