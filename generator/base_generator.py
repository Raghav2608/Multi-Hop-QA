from retriever.base_retriever import RetrievalResult 
from abc import ABC,abstractmethod
from typing import Any
from dataclasses import dataclass, field 
import datetime 


@dataclass(frozen=True)
class Response:
    id: str
    created_at: datetime.datetime 
    error: Any
    body: Any
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseGenerator(ABC): 
    @abstractmethod 
    def generate(self, query:str, context: list[RetrievalResult]) -> Response:
        pass 

    def batch_generate(self, queries: list[str], context: list[list[RetrievalResult]]) -> list[Response]:
        return [self.generate(queries[i], context[i]) for i in range(len(queries))]

