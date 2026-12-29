import sys
from pathlib import Path

# When run directly as a script, put the repo root on sys.path so top-level
# packages (`pipeline`, `retriever`, `generator`, ...) resolve.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.content_getter import ContentGetter
from abc import ABC, abstractmethod
from retriever.base_retriever import BaseRetriever, Document,RetrievalResult
from retriever.retriever_factory import retriever_factory
from wikidump_loader.index_wikidump import WikiIndex
from generator.base_generator import BaseGenerator,Response
from generator.generator_factory import generator_factory
from typing import List,Dict,Tuple

class BasePipeline(ABC):
    def __init__(self,
                root_dir:str,
                index_path:str,
                retrievers:List[str],
                generators:List[str],
                config: Dict
            ):
        super().__init__()
        
        print("Initialising Retreivers")
        self.retrievers : Dict[str,BaseRetriever] = {}
        if "fs" in retrievers:
            print("BM25 Retreiver")
            bm25 = retriever_factory(retriever_name="bm25", prebuilt=True)
            self.retrievers["fs"] = bm25
        
        if "fl" in retrievers:
            print("Hyperlink Retreiver")
            link = retriever_factory(retriever_name="link", graph_dir=config["graph_dir"], wiki_index=config["wiki_index"])
            self.retrievers["fl"] = link

        if "fd" in retrievers:
            print("Faiss Retriever")
            faiss = retriever_factory(retriever_name="faiss", prebuilt=True,index_name_or_path=config["faiss_index"])
            self.retrievers["fd"] = faiss

        self.generators : Dict[str,BaseGenerator] = {
            generator_name : generator_factory(generator_name) # generator factory
            for generator_name in generators
        }

        self.wiki_index = WikiIndex.load(root_dir=root_dir, index_path=index_path)

    
    @abstractmethod
    def strategy(self,query:str) -> Tuple[List[Document],Response]:
        pass

class StandardBM25Pipeline(BasePipeline):
    def __init__(self, 
                 root_dir, 
                 index_path, 
                 retrievers = ["bm25"], 
                 generators = ["llm"]):
        super().__init__(root_dir, 
                         index_path, 
                         retrievers, 
                         generators)
        
    def strategy(self,query:str,k:int):
        ret : BaseRetriever = self.retrievers["bm25"]
        gen : BaseGenerator = self.generators["llm"]
        documents = ret.retrieve_and_get(query=query,k=k)
        return (documents, gen.generate(query=query,context=documents))
        
        
        

        
