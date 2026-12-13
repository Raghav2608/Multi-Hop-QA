import sys
from pathlib import Path

# When run directly as a script, put the repo root on sys.path so top-level
# packages (`pipeline`, `retriever`, `generator`, ...) resolve.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.content_getter import ContentGetter
from abc import ABC, abstractmethod
from retriever.base_retriever import BaseRetriever, Document,RetrievalResult
from generator.base_generator import BaseGenerator,Response
from generator.generator_factory import generator_factory
from typing import List,Dict,Tuple

class BasePipeline(ABC):
    def __init__(self,
                root_dir:str,
                index_path:str,
                retrievers:List[str],
                generators:List[str],
            ):
        super().__init__()
        self.retrievers : Dict[str,ContentGetter] = {
            retriever_name:ContentGetter(root_dir=root_dir,
                          index_path=index_path,
                          retriever_name=retriever_name,
                          )
            for retriever_name in retrievers
        }

        self.generators : Dict[str,BaseGenerator] = {
            generator_name : generator_factory(generator_name) # generator factory
            for generator_name in generators
        }
    
    @abstractmethod
    def strategy(self,query:str,k:int) -> Tuple[List[Document],Response]:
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
        ret : ContentGetter = self.retrievers["bm25"]
        print("retreived")
        gen : BaseGenerator = self.generators["llm"]
        documents = ret.retrieve_and_get(query=query,k=k)
        return (documents, gen.generate(query=query,context=documents))
        
        
        

        
