from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence, ClassVar


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True) # makes object immutable after instantiatio
class RetrievalResult:
    document: Document
    score: float  # higher = more relevant; document the scale per subclass

class NoDocumentsException(Exception):
    """Exception raised when documents are not given and corpus isn't prebuilt"""
    def __str__(self):
        return f"No documents given please provide documents or use a prebuilt index"

class BaseRetriever(ABC):
    """Interface every retrieval backend (BM25, dense, hybrid, ...) implements."""
    _searcher : ClassVar = None

    def retrieve(self,
        query: str,
        k: int = 5) -> list[RetrievalResult]:
        """config checking retrieval for error handling in each retriever"""
        self._check_config()
        return self._retrieve(query=query,k=k)

    def _check_config(self):
        if self._searcher is None:
            raise ValueError(f"_searcher is None, run the index method before doing retrieve")
    
    @abstractmethod
    def index(self, documents: Sequence[Document]) -> None:
        """Build or extend the index over a corpus. For DPR use this function to run autoencoder over 
           the entire corpus etc. we can make this not abstract if we are using cached representations 
        """

    @abstractmethod
    def _retrieve(
        self,
        query: str,
        k: int = 5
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


class AnsweriniRetriever(BaseRetriever):
    def __init__(self,prebuilt:bool=True):
        super().__init__()
        self.prebuilt = prebuilt

    def index(self,documents):
        pass
    
    def _retrieve(self, query, k=5):
        hits = self._searcher.search(q=query.lower(),k=k,remove_dups=True)
        return [
            RetrievalResult(hit.docid,hit.score)
            for hit in hits
        ]
    
