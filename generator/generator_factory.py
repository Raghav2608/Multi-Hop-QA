from .deberta_base import DebertaBase
from .electra_large import ElectraLarge
from .roberta_large import RobertaLarge
from .llm import LLMGenerator
from .base_generator import BaseGenerator


def _qwen(**kwargs):
    # imported only when asked for: qwen_generator imports unsloth, which needs Linux + CUDA
    from .qwen_generator import QwenGenerator
    return QwenGenerator(**kwargs)


def generator_factory(generator_name:str,**kwargs) -> BaseGenerator:
    gen_map = {
        "deberta": DebertaBase,
        "electra": ElectraLarge,
        "roberta": RobertaLarge,
        "llm": LLMGenerator,
        "qwen": _qwen
    }
    return gen_map[generator_name](**kwargs)
