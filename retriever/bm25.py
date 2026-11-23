from rank_bm25 import BM25Okapi
from .base_retriever import AnsweriniRetriever, RetrievalResult, NoDocumentsException
from pyserini.search.lucene import LuceneSearcher
from dotenv import load_dotenv 
import os 

load_dotenv()


class BM25Retriever(AnsweriniRetriever):
    """class implements the BM25 retriever"""
    def index(self, documents):
        custom_index_path = os.getenv('BM25_INDEX_PATH')
        if self.prebuilt and not custom_index_path:
            self._searcher = LuceneSearcher.from_prebuilt_index("beir-v1.0.0-hotpotqa.multifield")
        elif custom_index_path:
            self._searcher = LuceneSearcher(custom_index_path)
        else:
            if not documents:
                raise NoDocumentsException
            #importing here because its a very time consuming import
            from pyserini.index.lucene import LuceneIndexer
            self._searcher = LuceneIndexer.add_batch_json(list(documents))