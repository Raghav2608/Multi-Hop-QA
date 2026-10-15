from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True) # makes object immutable after instantiatio
class RetrievalResult:
    document: Document
    score: float  # higher = more relevant; document the scale per subclass


class BaseRetriever(ABC):
    """Interface every retrieval backend (BM25, dense, hybrid, ...) implements."""

    @abstractmethod
    def index(self, documents: Sequence[Document]) -> None:
        """Build or extend the index over a corpus. For DPR use this function to run autoencoder over 
           the entire corpus etc. we can make this not abstract if we are using cached representations 
        """

    @abstractmethod
    def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        exclude_ids: frozenset[str] = frozenset(),
    ) -> list[RetrievalResult]:
        """Return the top-k results for `query`, sorted by descending score.

        `exclude_ids` lets a multi-hop loop avoid re-fetching documents it
        has already collected on earlier hops.
        """

    def retrieve_batch(
        self, queries: Sequence[str], k: int = 5
    ) -> list[list[RetrievalResult]]:
        """Default: loop. Override when the backend can batch (e.g. dense encoders)."""
        return [self.retrieve(q, k) for q in queries]