"""Bounded retry with backoff of the openai_compatible_api transport.

No real model call and no real key: a fake chat-completions server on a loopback
port answers with the statuses under test, and the waits are recorded instead of slept.
"""
from __future__ import annotations

import json

import pytest
from test_assist_api_provider import (  # noqa: F401
    KEY,
    MEAN,
    _all_bytes,
    _client,
    _completion,
    _config,
    chat_server,
)

from autoeif import runtime_providers as providers

OK = _completion(json.dumps(MEAN))


@pytest.fixture
def waits(monkeypatch):
    """Record every backoff wait instead of sleeping, with a fixed jitter factor of 1."""
    recorded: list[float] = []
    monkeypatch.setattr(providers, "_sleep", recorded.append)
    monkeypatch.setattr(providers, "_jitter", lambda: 1.0)
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    return recorded


def _sequence(*answers):
    """A responder that gives the answers in order, then the last one forever."""
    state = {"n": 0}

    def respond(request):
        answer = answers[min(state["n"], len(answers) - 1)]
        state["n"] += 1
        return answer
    return respond


def test_a_429_is_retried_with_exponential_backoff_until_it_succeeds(tmp_path, chat_server, waits):  # noqa: F811
    server = chat_server(_sequence((429, {"error": {"message": "slow down"}}, 0),
                                   (503, {"error": {"message": "busy"}}, 0), (200, OK, 0)))
    reply = _client(tmp_path, _config(server.base_url, max_retries=2, max_calls=10)).request("prompt")
    assert reply.ok and len(server.requests) == 3
    assert waits == [1.0, 2.0]  # base * 2**retry, jitter fixed at 1


def test_a_retry_is_a_further_ledger_attempt_with_a_backoff_row(tmp_path, chat_server, waits):  # noqa: F811
    server = chat_server(_sequence((429, {"error": {"message": "slow down"}}, 0), (200, OK, 0)))
    client = _client(tmp_path, _config(server.base_url, max_retries=1, max_calls=10))
    reply = client.request("prompt")
    assert reply.ok
    rows = client.ledger.records()
    assert [row["kind"] for row in rows] == ["attempt", "receipt", "backoff", "attempt", "receipt"]
    assert [row["retry"] for row in rows if row["kind"] == "attempt"] == [0, 1]
    backoff = next(row for row in rows if row["kind"] == "backoff")
    assert backoff["http_status"] == 429 and backoff["wait_s"] == 1.0
    assert client.ledger.totals()["attempts"] == 2


def test_retry_after_header_parsing_and_decision():
    assert providers._retry_after_seconds("7") == 7.0
    assert providers._retry_after_seconds("0") == 0.0
    assert providers._retry_after_seconds("2.5") == 2.5
    assert providers._retry_after_seconds(None) is None
    assert providers._retry_after_seconds("soon") is None
    assert providers._retry_after_seconds("Wed, 21 Oct 2015 07:28:00 GMT") == 0.0  # a past date: no wait

    config = _config("https://api.example.com/v1", max_retries=2, wall_s=100)

    def reply(status, **diagnostics):
        return providers.ProviderReply(
            "r", "TRANSPORT_FAILED", failure_diagnostics={"http_status": status, **diagnostics})
    # Retry-After raises the wait above the exponential schedule, never below it.
    assert providers._retry_decision(config, reply(429, retry_after_s=9.0), 0, 0.0) is not None
    assert providers._retry_decision(config, reply(429, retry_after_s=9.0), 0, 0.0) >= 9.0
    assert providers._retry_decision(config, reply(429, retry_after_s=0.0), 1, 0.0) >= 1.0
    # A Retry-After beyond the bound, or a wait that would pass wall_s, ends the retries.
    assert providers._retry_decision(config, reply(429, retry_after_s=61.0), 0, 0.0) is None
    assert providers._retry_decision(config, reply(429, retry_after_s=50.0), 0, 60.0) is None
    for status in (408, 429, 500, 502, 503, 529):
        assert providers._retry_decision(config, reply(status), 0, 0.0) is not None
    for status in (400, 401, 403, 404, 413, 422):
        assert providers._retry_decision(config, reply(status), 0, 0.0) is None


def test_retry_after_from_the_server_reaches_the_wait(tmp_path, monkeypatch, waits):  # noqa: F811
    """A real header on a real response: a tiny stdlib server that sets Retry-After."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            seen["n"] += 1
            body = json.dumps(OK if seen["n"] > 1 else {"error": {"message": "wait"}}).encode()
            self.send_response(200 if seen["n"] > 1 else 429)
            if seen["n"] == 1:
                self.send_header("Retry-After", "7")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        config = _config(f"http://127.0.0.1:{httpd.server_address[1]}/v1", max_retries=1, max_calls=5, wall_s=100)
        reply = _client(tmp_path, config).request("prompt")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert reply.ok and seen["n"] == 2
    assert waits == [7.0]  # the server's value, above the 1 s schedule


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_other_4xx_are_never_retried(tmp_path, chat_server, waits, status):  # noqa: F811
    server = chat_server(lambda request: (status, {"error": {"message": "something else"}}, 0))
    reply = _client(tmp_path, _config(server.base_url, max_retries=2, max_calls=10)).request("p")
    assert len(server.requests) == 1 and waits == []
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == f"api_http_{status}"


def test_a_refused_schema_400_is_not_retried(tmp_path, chat_server, waits):  # noqa: F811
    server = chat_server(lambda request: (400, {"error": {"message": "Invalid schema for response_format",
                                                          "type": "invalid_request_error"}}, 0))
    reply = _client(tmp_path, _config(server.base_url, max_retries=2, max_calls=10)).request(
        "p", output_schema={"type": "object", "properties": {}})
    assert len(server.requests) == 1 and waits == [] and not reply.ok


def test_a_refused_temperature_is_not_retried(tmp_path, chat_server, waits):  # noqa: F811
    server = chat_server(lambda request: (400, {"error": {"message": "`temperature` is deprecated for this model."}}, 0))
    reply = _client(tmp_path, _config(server.base_url, max_retries=2, max_calls=10)).request("p")
    assert len(server.requests) == 1 and waits == []
    assert reply.failure_diagnostics["classification"] == "TEMPERATURE_UNSUPPORTED"


def test_max_retries_zero_never_retries_and_never_waits(tmp_path, chat_server, waits):  # noqa: F811
    server = chat_server(lambda request: (429, {"error": {"message": "slow down"}}, 0))
    reply = _client(tmp_path, _config(server.base_url, max_retries=0, max_calls=10)).request("p")
    assert len(server.requests) == 1 and waits == [] and reply.blocker == "api_http_429"
    assert providers.ProviderConfig("openai_compatible_api", "m", api_base_url="https://a.example/v1",
                                    api_key_env="K").max_retries == 0


def test_the_retries_stop_at_max_retries(tmp_path, chat_server, waits):  # noqa: F811
    server = chat_server(lambda request: (503, {"error": {"message": "busy"}}, 0))
    reply = _client(tmp_path, _config(server.base_url, max_retries=2, max_calls=10)).request("p")
    assert len(server.requests) == 3 and waits == [1.0, 2.0] and reply.blocker == "api_http_503"


def test_max_calls_bounds_the_retries_without_waiting_for_a_refused_one(tmp_path, chat_server, waits):  # noqa: F811
    server = chat_server(lambda request: (429, {"error": {"message": "slow down"}}, 0))
    client = _client(tmp_path, _config(server.base_url, max_retries=2, max_calls=2))
    with pytest.raises(providers.ProviderLimit) as raised:
        client.request("p")
    assert len(server.requests) == 2  # the third attempt is refused by the call cap
    assert raised.value.last_reply is not None and raised.value.last_reply.blocker == "api_http_429"
    assert waits == [1.0]  # one wait before the second attempt, none before the refused one


def test_wall_s_bounds_the_total_waiting(tmp_path, chat_server, waits):  # noqa: F811
    server = chat_server(lambda request: (429, {"error": {"message": "slow down"}}, 0))
    client = _client(tmp_path, _config(server.base_url, max_retries=2, max_calls=10, wall_s=1))
    reply = client.request("p")
    # The 1 s wait would reach wall_s: the request is not retried.
    assert len(server.requests) == 1 and waits == [] and reply.blocker == "api_http_429"


def test_the_jitter_spreads_the_wait_inside_its_bounds(monkeypatch):
    values = {providers._jitter() for _ in range(200)}
    assert all(0.5 <= value < 1.0 for value in values) and len(values) > 1
    config = _config("https://api.example.com/v1", max_retries=2, wall_s=100)
    failed = providers.ProviderReply("r", "TRANSPORT_FAILED", failure_diagnostics={"http_status": 429})
    monkeypatch.setattr(providers, "_jitter", lambda: 0.5)
    assert providers._retry_decision(config, failed, 1, 0.0) == 1.0  # 2 s * 0.5


def test_nothing_secret_is_written_by_a_retried_request(tmp_path, chat_server, waits):  # noqa: F811
    server = chat_server(_sequence((429, {"error": {"message": f"key {KEY} rejected"}}, 0), (200, OK, 0)))
    reply = _client(tmp_path, _config(server.base_url, max_retries=1, max_calls=10)).request("p")
    assert reply.ok
    assert KEY.encode() not in _all_bytes(tmp_path)
