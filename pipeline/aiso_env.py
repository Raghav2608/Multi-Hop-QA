from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from wikidump_loader.index_wikidump import WikiIndex, WikiRecord, records_to_results
from retriever.base_retriever import BaseRetriever, Document, RetrievalResult


@dataclass(frozen=True)
class Action:
    func: str  # "fs" (BM25), "fd" (Dense/FAISS), "fl" (Hyperlink), or "fo" (Answer)
    arg: str   # Query text, anchor text, doc_id, or final answer string


class AISOEnvironment:
    """
    POMDP Environment (S, A, O, Omega, Z) from Section 3.1 of AISO.
    Caches retrieval lists P_{f(u)} and reveals one unrevealed passage per step.
    """

    def __init__(
        self,
        retrievers: Dict[str, BaseRetriever],
        wiki_index: WikiIndex,
        top_k_cache: int = 100,
    ):
        self.retrievers = retrievers
        self.wiki_index = wiki_index
        self.top_k_cache = top_k_cache

        # Environment state s_t:
        # Maps (func, arg) -> list of ranked Document IDs
        self.cached_lists: Dict[Tuple[str, str], List[str]] = {}
        # Maps (func, arg) -> pointer index of next unrevealed passage
        self.reveal_pointers: Dict[Tuple[str, str], int] = {}
        # Global set of doc_ids already observed in this episode
        self.observed_doc_ids: set[str] = set()
        self.question: str = ""

    def reset(self, question: str) -> str:
        """Initializes s_0 and returns o_0 = question."""
        self.question = question
        self.cached_lists.clear()
        self.reveal_pointers.clear()
        self.observed_doc_ids.clear()
        return question

    def _populate_list(self, action: Action) -> List[str]:
        """Executes retrieval function f(u) and caches ranked doc IDs."""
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
            # In AISO, link retrieval maps a seed doc/anchor to linked target passages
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
        """
        Transition Omega(s_t, a_t) & Observation Z(s_{t+1}).
        Returns: (observation_passage, done, final_answer)
        """
        if action.func == "fo":
            return None, True, action.arg

        ranked_ids = self._populate_list(action)
        key = (action.func, action.arg)
        ptr = self.reveal_pointers[key]

        # Advance pointer to the topmost unrevealed passage
        while ptr < len(ranked_ids):
            candidate_id = ranked_ids[ptr]
            ptr += 1
            self.reveal_pointers[key] = ptr
            if candidate_id not in self.observed_doc_ids:
                self.observed_doc_ids.add(candidate_id)
                rec = self.wiki_index.get_by_id(Document(id=candidate_id))
                if rec is not None:
                    return rec, False, ""

        # Exhausted retrieval list without finding a new passage
        return None, False, ""