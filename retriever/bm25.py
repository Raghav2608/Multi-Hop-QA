from rank_bm25 import BM25Okapi
from base_retriever import BaseRetriever, RetrievalResult, Document

def load_documents(path):
    with open(path) as f:
        for line in f:
            yield Document(id=..., text=line.strip())

# never holds the whole corpus as a list and is therefore memory efficient but slower
# retriever.index(load_documents("wiki.jsonl"))
class BM25Retriever(BaseRetriever):
    def __init__(self):
        super().__init__()

    def index(self, documents):
        self._docs = list(documents)
        self._bm25 = BM25Okapi([d.text.lower().split() for d in self._docs])

    def retrieve(self, query, k=5,*, exclude_ids=frozenset()):
        scores = self._bm25.get_scores(query.lower().split())
        ranked = sorted(zip(self._docs, scores), key=lambda p: p[1], reverse=True)
        return [
            RetrievalResult(d, float(s))
            for d, s in ranked
            if d.id not in exclude_ids
        ][:k]