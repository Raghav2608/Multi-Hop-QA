from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
from wikidump_loader.index_wikidump import WikiIndex, WikiRecord
from retriever.base_retriever import BaseRetriever, Document, RetrievalResult


@dataclass(frozen=True)
class Action:
    func: str  # "fs" (sparse), "fd" (dense), "fl" (link), or "fo" (answer)
    arg: str


class AISOEnvironment:
    """
    Modular POMDP Environment supporting any subset of {"fs", "fd", "fl"}.
    """

    def __init__(
        self,
        retrievers: Dict[str, BaseRetriever],
        wiki_index: WikiIndex,
        top_k_cache: int = 100,
    ):
        if not retrievers:
            raise ValueError("AISOEnvironment requires at least one retriever.")
        invalid = set(retrievers.keys()) - {"fs", "fd", "fl"}
        if invalid:
            raise ValueError(f"Unsupported retriever keys: {invalid}")

        self.retrievers = retrievers
        self.active_funcs: List[str] = list(retrievers.keys())
        self.wiki_index = wiki_index
        self.top_k_cache = top_k_cache

        self.cached_lists: Dict[Tuple[str, str], List[str]] = {}
        self.reveal_pointers: Dict[Tuple[str, str], int] = {}
        self.observed_doc_ids: Set[str] = set()
        self.question: str = ""

    def reset(self, question: str, clear_cache: bool = False) -> str:
        """
        Resets episode pointers and observed IDs.
        Set clear_cache=False during training to reuse ranked lists across epochs.
        """
        self.question = question
        if clear_cache:
            self.cached_lists.clear()
        self.reveal_pointers.clear()
        self.observed_doc_ids.clear()
        return question

    def _populate_list(self, action: Action) -> List[str]:
        if action.func not in self.retrievers:
            raise ValueError(
                f"Retriever '{action.func}' is disabled. Active: {self.active_funcs}"
            )

        key = (action.func, action.arg)
        if key in self.cached_lists:
            return self.cached_lists[key]

        retriever = self.retrievers[action.func]

        if action.func in ("fs", "fd"):
            hits: List[RetrievalResult] = retriever.retrieve(
                query=action.arg, k=self.top_k_cache
            )
            doc_ids = [h.document.id for h in hits]
        elif action.func == "fl":
            seed_doc = Document(id=action.arg)
            hits = retriever.retrieve(
                documents=[seed_doc], exclude_ids=self.observed_doc_ids
            )
            doc_ids = [h.document.id for h in hits]
        else:
            raise ValueError(f"Unknown retrieval function: {action.func}")

        self.cached_lists[key] = doc_ids
        self.reveal_pointers[key] = 0
        return doc_ids

    def step(self, action: Action) -> Tuple[Optional[WikiRecord], bool, str]:
        if action.func == "fo":
            return None, True, action.arg

        ranked_ids = self._populate_list(action)
        key = (action.func, action.arg)
        ptr = self.reveal_pointers.get(key, 0)

        while ptr < len(ranked_ids):
            candidate_id = ranked_ids[ptr]
            ptr += 1
            self.reveal_pointers[key] = ptr
            if candidate_id not in self.observed_doc_ids:
                self.observed_doc_ids.add(candidate_id)
                rec = self.wiki_index.get_by_id(int(candidate_id))
                if rec is not None:
                    return rec, False, ""

        return None, False, ""