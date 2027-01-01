"""Retry/backoff wrapper for Groq calls.

Groq free-tier limits (requests or tokens per minute) return HTTP 429. The
frozen V8 pipeline calls Groq once and raises on any error, so a brief rate
limit used to fail the whole chat request. This wrapper retries only
transient failures (429, 5xx, timeouts, connection resets) and honours the
``retry-after`` header when Groq sends one.
"""

import time

import requests

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, requests.HTTPError):
        response = exc.response
        return response is not None and response.status_code in RETRYABLE_STATUS_CODES
    return isinstance(exc, (requests.ConnectionError, requests.Timeout))


def _retry_after_seconds(exc: BaseException):
    response = getattr(exc, "response", None)
    if response is None:
        return None
    try:
        return float(response.headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def call_with_retry(
    fn,
    *args,
    attempts: int = 4,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    sleep=time.sleep,
    **kwargs,
):
    """Call ``fn`` and retry transient HTTP/network failures with backoff."""

    if attempts < 1:
        raise ValueError("attempts must be at least 1")

    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - re-raised unless retryable
            if attempt >= attempts or not is_retryable(exc):
                raise
            delay = _retry_after_seconds(exc)
            if delay is None:
                delay = base_delay * (2 ** (attempt - 1))
            sleep(min(delay, max_delay))
