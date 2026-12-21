from pyserini.search.faiss import FaissSearcher
from pyserini.encode import AutoQueryEncoder
from .base_retriever import AnsweriniRetriever


class FaissRetriever(AnsweriniRetriever):
    def __init__(
        self,
        index_name_or_path: str = "beir-v1.0.0-hotpotqa.bge-base-en-v1.5",
        query_encoder: str = "BAAI/bge-base-en-v1.5",
        prebuilt: bool = True,
        device: str = "cuda",
    ):
        self.index_name_or_path = index_name_or_path
        self.query_encoder = query_encoder
        self.prebuilt = prebuilt
        self.device = device
        self._searcher = None

    def index(self, documents=None):
        if self.prebuilt:
            # self._searcher = FaissSearcher.from_prebuilt_index(
            #     prebuilt_index_name=self.index_name_or_path,
            #     query_encoder=self.query_encoder
            # )
            self._searcher = FaissSearcher(self.index_name_or_path,self.query_encoder)
        else:
            pass 
            # If documents are passed, encode and save the HNSW index to self.index_name_or_path first
            # if documents is not None:
            #     self._build_custom_hnsw_index(documents)

            # encoder = AutoQueryEncoder(
            #     encoder_dir=self.query_encoder,
            #     device=self.device,
            #     l2_norm=True, # Keep True when using METRIC_INNER_PRODUCT
            # )
            # # Load your local HNSW index directory directly
            # self._searcher = FaissSearcher(
            #     index_dir=self.index_name_or_path,
            #     query_encoder=encoder,
            # )
            pass