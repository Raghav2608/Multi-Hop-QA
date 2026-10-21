from pyserini.search.faiss import FaissSearcher
from .base_retriever import AnsweriniRetriever


class FaissRetriever(AnsweriniRetriever):
    def index(self, documents):
        if self.prebuilt:
            self._searcher = FaissSearcher.from_prebuilt_index(
                prebuilt_index_name="beir-v1.0.0-hotpotqa.bge-base-en-v1.5",
                query_encoder="BAAI/bge-base-en-v1.5",
                )   # query encoder; must match the index)
            #TO DO: Make this changeable so we don't have to create seperate classes for each model/prebuilt index we use
        else:
            #TO DO: implementation to create a custom encoder FaissSearcher
            pass