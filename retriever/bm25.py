from rank_bm25 import BM25Okapi
from .base_retriever import BaseRetriever, RetrievalResult, NoDocumentsException
from pyserini.search.lucene import LuceneSearcher



class BM25Retriever(BaseRetriever):
    def __init__(self,prebuilt=True):
        super().__init__()
        self.prebuilt : bool = prebuilt

    def index(self, documents):
        if self.prebuilt:
            self._searcher = LuceneSearcher.from_prebuilt_index("beir-v1.0.0-hotpotqa.multifield")
        else:
            if not documents:
                raise NoDocumentsException
            #importing here because its a very time consuming import
            from pyserini.index.lucene import LuceneIndexer
            self._searcher = LuceneIndexer.add_batch_json(list(documents))

    def _retrieve(self, query, k=5):
        hits = self._searcher.search(q=query.lower(),k=k,remove_dups=True)
        return [
            RetrievalResult(hit.docid,hit.score)
            for hit in hits
        ]