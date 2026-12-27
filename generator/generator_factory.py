from .deberta_base import DebertaBase
from .electra_large import ElectraLarge
from .roberta_large import RobertaLarge
from .llm import LLMGenerator
from .base_generator import BaseGenerator
from .qwen_generator import QwenGenerator


def generator_factory(generator_name:str,**kwargs) -> BaseGenerator:
    gen_map = {
        "deberta": DebertaBase,
        "electra": ElectraLarge,
        "roberta": RobertaLarge,
        "llm": LLMGenerator,
        "qwen": QwenGenerator
    }
    return gen_map[generator_name](**kwargs)

