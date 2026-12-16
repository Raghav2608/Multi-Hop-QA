from .base_retriever import BaseRetriever,Document,AnsweriniRetriever
from .bm25 import BM25Retriever
from .faiss_retriever import FaissRetriever
from .hyperlink_retriever import HyperlinkRetriever
from typing import Any

# Fix in retriever_factory.py:
def retriever_factory(
    retriever_name: str = "bm25",
    documents: list[Document] | None = None,
    prebuilt: bool = True,
    graph_dir: str | None = None,
    wiki_index: Any = None,
    **kwargs
):
    retriever_dict: dict[str, type[BaseRetriever]] = {
        "bm25": BM25Retriever,
        "faiss": FaissRetriever,
        "link": HyperlinkRetriever,
    }
    retriever_cls = retriever_dict[retriever_name]
    if issubclass(retriever_cls, AnsweriniRetriever):
        retriever = retriever_cls(prebuilt=prebuilt, **kwargs)
        retriever.index(documents=documents)
    elif retriever_cls is HyperlinkRetriever:
        retriever = retriever_cls(graph_dir=graph_dir, wiki_index=wiki_index,**kwargs)
        retriever.index(documents=documents)
    else:
        retriever = retriever_cls()
    assert retriever._searcher is not None
    return retriever