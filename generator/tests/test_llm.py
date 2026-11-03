"""
Quick dummy test: run LLMGenerator on one hardcoded HotpotQA dev case and see what it prints.
    python generator/tests/test_llm.py
"""
import sys
from pathlib import Path

# generator/tests/ -> repo root, so `generator.*` / `retriever.*` imports resolve from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from generator.llm import LLMGenerator
from generator.tests.test_data import CASES
from generator.tests.test_roberta_large import to_context


if __name__ == "__main__":
    question, gold, paragraphs = CASES[1]
    print(f"Q: {question}\nGold: {gold}\n")
    response = LLMGenerator().generate(question, to_context(paragraphs))
    print(f"Predicted: {response.body['answer']!r}\nError: {response.error}")
