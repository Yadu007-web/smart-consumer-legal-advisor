import pytest
import requests

from backend.app.services.llm_retry import call_with_retry, is_retryable


class _Response:
    def __init__(self, status_code, headers=None):
        self.status_code = status_code
        self.headers = headers or {}


def _http_error(status_code, headers=None):
    return requests.HTTPError(
        f"{status_code} error", response=_Response(status_code, headers)
    )


def test_returns_result_without_retry_on_success():
    sleeps = []
    result = call_with_retry(lambda: "ok", sleep=sleeps.append)
    assert result == "ok"
    assert sleeps == []


def test_retries_429_then_succeeds_with_exponential_backoff():
    calls = {"n": 0}
    sleeps = []

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise _http_error(429)
        return "answer"

    result = call_with_retry(flaky, attempts=4, base_delay=2.0, sleep=sleeps.append)
    assert result == "answer"
    assert calls["n"] == 3
    assert sleeps == [2.0, 4.0]


def test_honours_retry_after_header():
    calls = {"n": 0}
    sleeps = []

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise _http_error(429, {"retry-after": "7"})
        return "answer"

    call_with_retry(flaky, sleep=sleeps.append)
    assert sleeps == [7.0]


def test_caps_delay_at_max_delay():
    sleeps = []

    def always_429():
        raise _http_error(429, {"retry-after": "3600"})

    with pytest.raises(requests.HTTPError):
        call_with_retry(always_429, attempts=2, max_delay=60.0, sleep=sleeps.append)
    assert sleeps == [60.0]


def test_gives_up_after_attempts_and_reraises():
    calls = {"n": 0}

    def always_503():
        calls["n"] += 1
        raise _http_error(503)

    with pytest.raises(requests.HTTPError):
        call_with_retry(always_503, attempts=3, sleep=lambda _s: None)
    assert calls["n"] == 3


def test_does_not_retry_client_errors():
    calls = {"n": 0}

    def bad_request():
        calls["n"] += 1
        raise _http_error(400)

    with pytest.raises(requests.HTTPError):
        call_with_retry(bad_request, sleep=lambda _s: None)
    assert calls["n"] == 1


def test_does_not_retry_non_network_errors():
    calls = {"n": 0}

    def broken():
        calls["n"] += 1
        raise RuntimeError("Groq returned no choices.")

    with pytest.raises(RuntimeError):
        call_with_retry(broken, sleep=lambda _s: None)
    assert calls["n"] == 1


def test_retries_timeouts_and_connection_errors():
    assert is_retryable(requests.Timeout("slow"))
    assert is_retryable(requests.ConnectionError("reset"))
    assert not is_retryable(ValueError("bad"))


def test_rejects_zero_attempts():
    with pytest.raises(ValueError):
        call_with_retry(lambda: None, attempts=0)
