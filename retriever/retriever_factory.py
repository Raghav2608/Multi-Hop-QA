from .base_retriever import BaseRetriever,Document,AnsweriniRetriever
from .bm25 import BM25Retriever
from .faiss_retriever import FaissRetriever
from .hyperlink_retriever import HyperlinkRetriever


def retriever_factory(retriever_name:str="bm25",
                      documents:list[Document] | None = None,
                      prebuilt:bool = True):
    
    retriever_dict : dict[str,type[BaseRetriever]] = {
        "bm25": BM25Retriever,
        "faiss" : FaissRetriever,
        "link" : HyperlinkRetriever
        #put the other retrievers here
    }
    retriever_cls = retriever_dict[retriever_name]
    if (issubclass(retriever_cls,AnsweriniRetriever) or isinstance(HyperlinkRetriever)):
        retriever = retriever_cls(prebuilt=prebuilt)
        retriever.index(documents=documents)
    else:
        retriever = retriever_cls()
    assert retriever._searcher is not None
    return retriever