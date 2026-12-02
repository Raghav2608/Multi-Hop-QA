from base_retriever import BaseRetriever
from typing import Any, Sequence
class HybridRetriever(BaseRetriever):
    def __init__(self,retrievers: Sequence[BaseRetriever]):
        super().__init__()
        self.retrievers = retrievers

    def stacked_retriever(self, query, k=5, *, exclude_ids=frozenset()):
        return 

