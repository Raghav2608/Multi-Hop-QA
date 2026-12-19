"""Serial API throttling and explicit retry/backoff for evaluation calls."""
import time
import random
import threading
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

_lock = threading.Lock()
_last = None


def status(exc):
    return getattr(exc, 'status_code', None) or getattr(getattr(exc, 'response', None), 'status_code', None)


def retry_after(exc):
    headers = getattr(getattr(exc, 'response', None), 'headers', None) or getattr(exc, 'headers', None) or {}
    value = next((v for k, v in headers.items() if k.lower() == 'retry-after'), None)
    try:
        return max(0, float(value))
    except (ValueError, TypeError):
        try:
            return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0


def request_with_retry(call, *args, min_interval=10.0, retries=5, **kwargs):
    global _last
    if min_interval < 0 or retries < 0:
        raise ValueError('Rate settings must be nonnegative')
    kwargs['num_retries'] = 0  # avoid nested LiteLLM retry loops
    with _lock:
        for attempt in range(retries + 1):
            if _last is not None:
                time.sleep(max(0, min_interval - (time.monotonic() - _last)))
            try:
                return call(*args, **kwargs)
            except Exception as exc:
                code = status(exc)
                transient = code in (408, 429, 500, 502, 503, 504) or type(exc).__name__ in ('RateLimitError', 'Timeout', 'APIConnectionError', 'ServiceUnavailableError')
                if not transient or attempt == retries:
                    raise
                wait = max(retry_after(exc), min(240, 15 * 2**attempt) + random.uniform(0, 2))
                print(f'[API retry {attempt+1}/{retries}] {type(exc).__name__}; waiting {wait:.1f}s', flush=True)
                time.sleep(wait)
            finally:
                _last = time.monotonic()
