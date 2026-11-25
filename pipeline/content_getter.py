import sys
from pathlib import Path

# When run directly as a script, put the repo root on sys.path so top-level
# packages (`retriever`, `wikidump_loader`, ...) resolve.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retriever.base_retriever import Document
from wikidump_loader.index_wikidump import WikiRecord, WikiIndex
from retriever.retriever_factory import retriever_factory
from wikidump_loader.index_wikidump import records_to_results


class ContentGetter():
    def __init__(self,root_dir:str,
                 index_path:str,
                 retriever_name:str="bm25",
                 documents:list[Document] =None,
                 prebuilt:bool =True):
        self.retriever = retriever_factory(retriever_name=retriever_name,
                                           documents=documents,
                                           prebuilt=prebuilt)
        assert self.retriever._searcher != None
        self.wiki_index : WikiIndex = WikiIndex.load(root_dir=root_dir,index_path=index_path)

    def retrieve_and_get(self,query:str, k:int=10) -> list[WikiRecord]:
        retrieved_docs = self.retriever.retrieve(query=query,k=k)
        indexed_docs = [self.wiki_index.get_by_id(r.document) for r in retrieved_docs]
        indexed_docs = records_to_results(indexed_docs,
                                          scores=[r.score for r in retrieved_docs])
        return indexed_docs

if __name__ == "__main__":
    from pathlib import Path
    ROOT = Path(r"D:\Datasets\hotpotQA")
    DUMP_DIR = ROOT / "enwiki-20171001-pages-meta-current-withlinks-processed"
    INDEX_PATH = ROOT / "wikidump_index.json"
    getter = ContentGetter(root_dir=DUMP_DIR,
                        index_path=INDEX_PATH,
                        retriever_name="bm25")
    
    documents = getter.retrieve_and_get("what is retrieval?",k=10)
    for i in documents:
        print(i.title,i.url)