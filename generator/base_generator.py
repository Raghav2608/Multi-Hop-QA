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
    metadata: dict[str, Any] = field(default_factory=dict)
    body: Any


class BaseGenerator(ABC): 
    @abstractmethod 
    def generate(self, context: list[RetrievalResult]) -> Response:
        pass  

    def batch_generate(self, context: list[list[RetrievalResult]]) -> list[Response]:
        return [self.generate(c) for c in context]

