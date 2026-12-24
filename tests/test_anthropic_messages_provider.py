"""``anthropic_messages_api``: the Messages-API provider kind and the options ``reasoning_effort`` / ``allow_large_output``.

Mocked transport only: a loopback server with a synthetic key; nothing leaves the machine. The existing
``openai_compatible_api`` behaviour is pinned byte for byte (its request body and its configuration hash).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_assist_api_provider import FakeChatServer, _all_bytes

from autoeif import runtime_providers as providers

KEY = "sk-SYNTHETIC-unit-test-key-0123456789abcdefNEVERREAL"


@pytest.fixture
def server():
    made = []

    def start(respond):
        s = FakeChatServer(respond)
        made.append(s)
        return s
    yield start
    for s in made:
        s.close()


def message(blocks, *, stop="end_turn", model="claude-served-1", usage=None):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": blocks, "stop_reason": stop,
            "usage": usage or {"input_tokens": 11, "output_tokens": 7}}


def text(t):
    return {"type": "text", "text": t}


def native(base_url, **changes):
    fields = {"api_base_url": base_url, "api_key_env": "AUTOEIF_TEST_API_KEY", "max_output_tokens": 4096}
    fields.update(changes)
    return providers.ProviderConfig("anthropic_messages_api", "claude-served-1", **fields)


def client(tmp_path, config):
    return providers.RuntimeProvider(config, providers.ProviderLedger(tmp_path / "ledger.jsonl"), providers.ProviderPaths(tmp_path))


# --- validation ------------------------------------------------------------------------------------------
def test_the_native_kind_validates_and_the_options_are_checked():
    native("https://api.example.com/v1").validate()
    native("https://api.example.com/v1", reasoning_effort="medium", allow_large_output=True, max_output_tokens=64000).validate()
    for bad in (dict(reasoning_effort="extreme"), dict(reasoning_effort=3), dict(allow_large_output="yes"),
                dict(seed=1), dict(requested_effort="low"), dict(api_key_env=None), dict(temperature=2),
                dict(local_base_url="http://127.0.0.1:1/v1")):
        with pytest.raises((providers.ProviderNotRun, providers.ProviderLimit)):
            native("https://api.example.com/v1", **bad).validate()
    with pytest.raises(providers.ProviderNotRun):
        native("http://api.example.com/v1").validate()                    # plain http only to loopback
    native("http://127.0.0.1:9/v1").validate()


def test_output_token_ceiling_is_32768_unless_the_file_declares_large_output():
    with pytest.raises(providers.ProviderLimit):
        native("https://a.example/v1", max_output_tokens=64000).validate()
    native("https://a.example/v1", max_output_tokens=32768).validate()
    native("https://a.example/v1", max_output_tokens=64000, allow_large_output=True).validate()
    with pytest.raises(providers.ProviderLimit):
        native("https://a.example/v1", max_output_tokens=64001, allow_large_output=True).validate()
    chat = dict(api_base_url="https://a.example/v1", api_key_env="K")
    with pytest.raises(providers.ProviderLimit):
        providers.ProviderConfig("openai_compatible_api", "m", max_output_tokens=64000, **chat).validate()
    providers.ProviderConfig("openai_compatible_api", "m", max_output_tokens=64000, allow_large_output=True, **chat).validate()


def test_the_options_apply_only_where_they_are_carried():
    chat = dict(api_base_url="https://a.example/v1", api_key_env="K")
    with pytest.raises(providers.ProviderNotRun, match="does not send a reasoning effort"):
        providers.ProviderConfig("openai_compatible_api", "m", reasoning_effort="low", **chat).validate()
    for kw in (dict(reasoning_effort="low"), dict(allow_large_output=True)):
        with pytest.raises(providers.ProviderNotRun, match="apply only to"):
            providers.ProviderConfig("local_llama", "Llama-x", local_base_url="http://127.0.0.1:1/v1", **kw).validate()
        with pytest.raises(providers.ProviderNotRun, match="apply only to"):
            providers.ProviderConfig("claude_subscription", "claude-sonnet-5-5", **kw).validate()


def test_an_unset_option_changes_no_configuration_hash():
    base = providers.ProviderConfig("openai_compatible_api", "served-model-1", api_base_url="https://api.example.com/v1",
                                    api_key_env="K", max_output_tokens=4096, temperature=None, omit_temperature=True,
                                    structured_output=False)
    assert base.sha256 == "a407450633b05b123e87262fdb377f5474f26a1fe10c159b32a71a940e1d4cc0"       # the hash of a file that sets none of the options (pinned)
    local = providers.ProviderConfig("local_llama", "Llama-x", local_base_url="http://127.0.0.1:8000/v1")
    assert local.sha256 == "3e2afcecd1187406810c9ec42702d143e6fa6dfb739cd5cd8521f90266bbe588"
    a = native("https://a.example/v1")
    assert a.sha256 != native("https://a.example/v1", reasoning_effort="low").sha256
    assert a.sha256 != native("https://a.example/v1", allow_large_output=True).sha256


def test_from_config_reads_the_file_form():
    cfg = providers.ProviderConfig.from_config({
        "provider": "anthropic_messages_api", "requested_model": "claude-sonnet-5-5", "api_base_url": "https://api.anthropic.com/v1",
        "api_key_file": "/some/key", "reasoning_effort": "low", "allow_large_output": True, "max_output_tokens": 64000,
        "temperature": None})
    cfg.validate()
    assert cfg.reasoning_effort == "low" and cfg.allow_large_output and cfg.omit_temperature


# --- what is sent ----------------------------------------------------------------------------------------
def ask(tmp_path, server, config_changes, prompt="the prompt", respond=None):
    s = server(respond or (lambda req: (200, message([text("OK")]), 0)))
    cfg = native(s.base_url, **config_changes)
    reply = client(tmp_path, cfg).request(prompt)
    return s, reply


def test_the_effort_is_sent_as_output_config_only_when_set(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    s, reply = ask(tmp_path, server, {})
    assert reply.ok and reply.final_text == "OK"
    req = s.requests[0]
    assert req["path"] == "/v1/messages"
    assert req["body"] == {"model": "claude-served-1", "max_tokens": 4096, "messages": [{"role": "user", "content": "the prompt"}]}
    assert req["headers"]["x-api-key"] == KEY and req["headers"]["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in req["headers"]
    s2, _ = ask(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, server, {"reasoning_effort": "low"})
    assert s2.requests[0]["body"]["output_config"] == {"effort": "low"}
    assert set(s2.requests[0]["body"]) == {"model", "max_tokens", "messages", "output_config"}


def test_temperature_is_sent_only_when_the_file_sets_it(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    s, _ = ask(tmp_path, server, {"temperature": 0.5})
    assert s.requests[0]["body"]["temperature"] == 0.5
    (tmp_path / "n").mkdir()
    s2, _ = ask(tmp_path / "n", server, {"temperature": None, "omit_temperature": True})
    assert "temperature" not in s2.requests[0]["body"]


def test_large_output_is_requested_as_such(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    s, _ = ask(tmp_path, server, {"allow_large_output": True, "max_output_tokens": 64000})
    assert s.requests[0]["body"]["max_tokens"] == 64000


def test_the_chat_provider_request_is_unchanged(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    s = server(lambda req: (200, {"model": "m", "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "x"}}],
                                  "usage": {"prompt_tokens": 1, "completion_tokens": 1}}, 0))
    cfg = providers.ProviderConfig("openai_compatible_api", "served-model-1", api_base_url=s.base_url,
                                   api_key_env="AUTOEIF_TEST_API_KEY", max_output_tokens=4096)
    client(tmp_path, cfg).request("p")
    req = s.requests[0]
    assert req["path"] == "/v1/chat/completions" and set(req["body"]) == {"model", "messages", "max_tokens", "temperature", "seed"}
    assert "x-api-key" not in req["headers"] and req["headers"]["Authorization"] == "Bearer " + KEY


# --- what comes back -------------------------------------------------------------------------------------
def test_only_text_blocks_are_kept_and_usage_is_read(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    blocks = [{"type": "thinking", "thinking": "private reasoning", "signature": "s"}, text("part one "), text("part two")]
    _, reply = ask(tmp_path, server, {}, respond=lambda req: (200, message(blocks), 0))
    assert reply.ok and reply.final_text == "part one part two" and "private" not in reply.final_text
    assert reply.usage == {"input_tokens": 11, "output_tokens": 7} and reply.resolved_model == "claude-served-1"


def test_a_reply_that_hit_the_output_limit_is_a_failed_attempt_with_its_partial_text(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    _, reply = ask(tmp_path, server, {}, respond=lambda req: (200, message([text("half")], stop="max_tokens"), 0))
    assert reply.status == "TRANSPORT_FAILED" and "reply_incomplete" in reply.blocker and reply.partial_text == "half"
    assert reply.usage == {"input_tokens": 11, "output_tokens": 7}
    (tmp_path / "e").mkdir()
    _, empty = ask(tmp_path / "e", server, {}, respond=lambda req: (200, message([{"type": "thinking", "thinking": "..."}], stop="max_tokens"), 0))
    assert empty.status == "TRANSPORT_FAILED" and "reply_incomplete" in empty.blocker and empty.final_text == ""


def test_tool_use_and_malformed_replies_are_refused(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    _, r1 = ask(tmp_path, server, {}, respond=lambda req: (200, message([{"type": "tool_use", "name": "x"}], stop="tool_use"), 0))
    assert r1.status == "TRANSPORT_FAILED" and "tool_call_refused" in r1.blocker
    (tmp_path / "m").mkdir()
    _, r2 = ask(tmp_path / "m", server, {}, respond=lambda req: (200, {"unexpected": True}, 0))
    assert r2.status == "TRANSPORT_FAILED" and "malformed" in r2.blocker


def test_http_errors_keep_their_status_and_the_key_is_never_recorded(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    err = {"type": "error", "error": {"type": "rate_limit_error", "message": f"slow down {KEY}"}}
    _, reply = ask(tmp_path, server, {}, respond=lambda req: (429, err, 0))
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "api_http_429"
    assert KEY.encode() not in _all_bytes(tmp_path)
    (tmp_path / "ok").mkdir()
    _, ok = ask(tmp_path / "ok", server, {}, respond=lambda req: (200, message([text(f"echo {KEY}")]), 0))
    assert KEY not in ok.final_text and KEY.encode() not in _all_bytes(tmp_path / "ok")


def test_the_key_is_read_from_a_file_and_the_ledger_counts_the_attempt(tmp_path, server):
    keyfile = tmp_path / "key"
    keyfile.write_text(KEY + "\n")
    s = server(lambda req: (200, message([text("OK")]), 0))
    cfg = native(s.base_url, api_key_env=None, api_key_file=str(keyfile), reasoning_effort="medium")
    reply = client(tmp_path, cfg).request("p")
    assert reply.ok and s.requests[0]["headers"]["x-api-key"] == KEY
    rows = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["attempt", "receipt"] and rows[0]["billing_route"] == "api_key"
    assert rows[0]["config"]["reasoning_effort"] == "medium" and rows[0]["api_charges_authorized"] is True
    assert KEY.encode() not in (tmp_path / "ledger.jsonl").read_bytes() and Path(keyfile).read_text().strip() == KEY


def test_the_global_call_cap_binds_the_native_provider_too(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    s = server(lambda req: (200, message([text("OK")]), 0))
    c = client(tmp_path, native(s.base_url, max_calls=1))
    assert c.request("p").ok
    with pytest.raises(providers.ProviderLimit):
        c.request("p")
    assert len(s.requests) == 1
