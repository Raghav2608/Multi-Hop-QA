"""Builds the LLM generator for run_experiments.py, with the same API handling as evaluate_hotpotqa.py.

Nothing in generator/ is edited. The throttle and retries wrap the call_llm name the
generators use, temperature is set on the instance, and a closed-book variant is used
when no passages are given.
"""
from __future__ import annotations

import time

_STATE = {"installed": False, "last": 0.0, "errors": 0}


def install_api_guard(min_interval: float = 1.1, retries: int = 8) -> None:
    if _STATE["installed"]:
        return
    import evaluation.closed_book as closed_book
    import generator.llm as gen_llm
    try:
        import litellm
        litellm.suppress_debug_info = True
    except Exception:
        pass
    # keep the real call_llm and swap in a wrapper for both generators
    original = gen_llm.call_llm

    def guarded(model, temperature, messages, **kwargs):
        # space the calls out so we stay under the api's requests per second
        wait = min_interval - (time.monotonic() - _STATE["last"])
        if wait > 0:
            time.sleep(wait)
        kwargs.setdefault("num_retries", retries)
        try:
            return original(model, temperature, messages, **kwargs)
        except Exception as exc:
            _STATE["errors"] += 1
            print(f"[API ERROR #{_STATE['errors']}] {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            raise
        finally:
            _STATE["last"] = time.monotonic()

    gen_llm.call_llm = guarded
    closed_book.call_llm = guarded
    _STATE["installed"] = True


def build_llm_generator(k: int, oracle: bool, prompt_version: str | None = None,
                        temperature: float | None = None, min_interval: float = 1.1, retries: int = 8):
    install_api_guard(min_interval, retries)
    from generator.llm import LLMGenerator
    if k == 0 and not oracle:
        from evaluation.closed_book import ClosedBookLLMGenerator as LLMGenerator  # noqa: F811
    generator = LLMGenerator(prompt_version=prompt_version) if prompt_version else LLMGenerator()
    if temperature is not None:
        generator.temperature = temperature
    return generator
