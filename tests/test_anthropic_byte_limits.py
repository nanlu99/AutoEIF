"""``anthropic_messages_api``: the byte limits of a reply.

The limit on the RAW response body (which carries the hidden reasoning blocks) follows ``max_output_tokens`` unless the provider
file sets it; a file's own value is kept; a reply over the limit says what was received and what to raise, and a call that was
generated but refused keeps the usage block at the end of its body, or is marked ``usage_unknown``.

Mocked transport only: a loopback server with a synthetic key; nothing leaves the machine.
"""
from __future__ import annotations

import json

import pytest
from test_anthropic_messages_provider import message, native, text
from test_assist_api_provider import FakeChatServer, _all_bytes

from autoeif import runtime_providers as providers

KEY = "sk-SYNTHETIC-unit-test-key-0123456789abcdefNEVERREAL"
THINKING = "private hidden reasoning. "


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


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)


def thinking_body(thinking_bytes, visible="VISIBLE", usage=None):
    """A Messages reply whose hidden reasoning is ``thinking_bytes`` bytes long."""
    reasoning = (THINKING * (thinking_bytes // len(THINKING) + 1))[:thinking_bytes]
    return message([{"type": "thinking", "thinking": reasoning, "signature": "s" * 400}, text(visible)],
                   usage=usage or {"input_tokens": 1200, "output_tokens": 31000})


def provider(tmp_path, config):
    return providers.RuntimeProvider(config, providers.ProviderLedger(tmp_path / "ledger.jsonl"), providers.ProviderPaths(tmp_path))


def request(tmp_path, server, respond, **changes):
    s = server(respond)
    reply = provider(tmp_path, native(s.base_url, **changes)).request("the prompt")
    return s, reply


# --- the defaults follow max_output_tokens ---------------------------------------------------------------------
def test_the_derived_limits_scale_with_the_output_tokens():
    cfg = native("https://a.example/v1", max_output_tokens=64000, allow_large_output=True).with_scaled_byte_limits()
    assert cfg.max_output_bytes == 12 * 64000 + 65536 == 833536
    assert cfg.max_total_output_bytes == min(10485760, 12 * 833536)
    small = native("https://a.example/v1", max_output_tokens=2048).with_scaled_byte_limits()
    assert small.max_output_bytes == 12 * 2048 + 65536
    assert small.max_total_output_bytes == 12 * small.max_output_bytes
    for c in (cfg, small):
        c.validate()                          # the derived limits are within the loader's maxima
    assert native("https://a.example/v1", max_output_tokens=1).with_scaled_byte_limits().max_total_output_bytes >= 262144


def test_the_derived_limits_apply_only_to_the_native_kind():
    chat = providers.ProviderConfig("openai_compatible_api", "m", api_base_url="https://a.example/v1", api_key_env="K",
                                    max_output_tokens=32768)
    assert chat.with_scaled_byte_limits() is chat and chat.max_output_bytes == 65536
    local = providers.ProviderConfig("local_llama", "Llama-x", local_base_url="http://127.0.0.1:1/v1")
    assert local.with_scaled_byte_limits() is local


def test_a_limit_the_file_sets_keeps_its_value_even_when_it_equals_the_dataclass_default():
    base = {"provider": "anthropic_messages_api", "requested_model": "claude-haiku-5-5",
            "api_base_url": "https://api.anthropic.com/v1", "api_key_file": "/k", "max_output_tokens": 30000}
    unset = providers.ProviderConfig.from_config(base).with_scaled_byte_limits()
    assert unset.max_output_bytes == 12 * 30000 + 65536
    for key, value in (("max_output_bytes", 65536), ("max_output_bytes", 4096), ("max_total_output_bytes", 262144)):
        kept = providers.ProviderConfig.from_config({**base, key: value}).with_scaled_byte_limits()
        assert getattr(kept, key) == value
    both = providers.ProviderConfig.from_config({**base, "max_output_bytes": 100000, "max_total_output_bytes": 900000})
    assert (both.with_scaled_byte_limits().max_output_bytes, both.with_scaled_byte_limits().max_total_output_bytes) == (100000, 900000)
    only_reply = providers.ProviderConfig.from_config({**base, "max_output_bytes": 100000}).with_scaled_byte_limits()
    assert only_reply.max_total_output_bytes == 12 * 100000
    with pytest.raises(providers.ProviderNotRun):
        providers.ProviderConfig.from_config({**base, "explicit_byte_limits": ["max_output_bytes"]})


def test_the_marker_of_the_limits_a_file_set_is_not_part_of_the_hash_or_the_ledger(tmp_path, server):
    base = {"provider": "anthropic_messages_api", "requested_model": "claude-haiku-5-5",
            "api_base_url": "https://api.anthropic.com/v1", "api_key_file": "/k"}
    a = providers.ProviderConfig.from_config(base)
    b = providers.ProviderConfig.from_config({**base, "max_output_bytes": 65536})
    assert a.sha256 == b.sha256
    s = server(lambda req: (200, message([text("OK")]), 0))
    provider(tmp_path, native(s.base_url)).request("p")
    row = json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[0])
    assert "explicit_byte_limits" not in row["config"] and row["config"]["max_output_bytes"] == 12 * 4096 + 65536


# --- a large raw body ------------------------------------------------------------------------------------------
def test_a_reply_with_a_large_reasoning_block_is_accepted_by_default_and_only_its_text_is_stored(tmp_path, server):
    s, reply = request(tmp_path, server, lambda req: (200, thinking_body(300_000), 0), max_output_tokens=64000,
                       allow_large_output=True)
    assert reply.ok and reply.final_text == "VISIBLE"
    assert reply.usage == {"input_tokens": 1200, "output_tokens": 31000}
    stored = _all_bytes(tmp_path)
    assert THINKING.encode() not in stored and b"hidden reasoning" not in stored and len(stored) < 20_000
    row = json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[-1])
    assert row["reply_bytes"] == len("VISIBLE")


def test_a_file_that_sets_the_dataclass_default_reply_limit_gets_exactly_that_limit(tmp_path, server):
    s = server(lambda req: (200, thinking_body(300_000), 0))
    config = providers.ProviderConfig.from_config({
        "provider": "anthropic_messages_api", "requested_model": "claude-served-1", "api_base_url": s.base_url,
        "api_key_env": "AUTOEIF_TEST_API_KEY", "max_output_tokens": 64000, "allow_large_output": True, "max_output_bytes": 65536})
    reply = provider(tmp_path, config).request("the prompt")
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "api_reply_byte_limit"
    assert reply.failure_diagnostics["limit_bytes"] == 65536


def test_several_large_replies_fit_the_derived_total(tmp_path, server):
    s = server(lambda req: (200, thinking_body(300_000), 0))
    p = provider(tmp_path, native(s.base_url, max_output_tokens=64000, allow_large_output=True, max_calls=20))
    assert all(p.request(f"p{i}").ok for i in range(12))


# --- the limit a file sets is honoured, and the failure says what to do -----------------------------------------
def test_an_explicit_limit_is_honoured_and_the_failure_reports_it(tmp_path, server):
    _, reply = request(tmp_path, server, lambda req: (200, thinking_body(300_000), 0), max_output_tokens=64000,
                       allow_large_output=True, max_output_bytes=100_000, max_total_output_bytes=2_000_000)
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "api_reply_byte_limit" and reply.final_text == ""
    diag = reply.failure_diagnostics
    assert diag["limit_bytes"] == 100_000 and diag["received_bytes_exact"] is True and diag["received_bytes"] > 300_000
    assert diag["classification"] == "REPLY_BYTE_LIMIT"
    # the end of the body held the usage block: the call keeps its tokens
    assert reply.usage == {"input_tokens": 1200, "output_tokens": 31000} and diag["usage_unknown"] is False
    assert THINKING.encode() not in _all_bytes(tmp_path)


def test_a_discarded_reply_without_a_readable_usage_block_is_marked_unknown(tmp_path, server):
    # the usage block comes first: the end of the body, which is all that is read after the limit, has none
    body = thinking_body(300_000)
    body = {"usage": body.pop("usage"), **body}
    _, reply = request(tmp_path, server, lambda req: (200, body, 0), max_output_bytes=50_000)
    assert reply.blocker == "api_reply_byte_limit" and reply.usage is None
    assert reply.failure_diagnostics["usage_unknown"] is True and reply.failure_diagnostics["received_bytes_exact"] is True


def test_the_advice_names_the_limit_the_size_and_the_keys():
    cfg = native("https://a.example/v1", max_output_tokens=64000, allow_large_output=True, max_output_bytes=65536).with_scaled_byte_limits()
    reason, hint = providers.reply_byte_limit_advice(cfg, {"limit_bytes": 65536, "received_bytes": 240_000, "received_bytes_exact": True})
    assert "240000 bytes" in reason and "65536" in reason and "max_output_bytes" in reason
    assert '"max_output_bytes": 327680' in hint and "max_total_output_bytes" in hint
    reason, hint = providers.reply_byte_limit_advice(cfg, {"limit_bytes": 65536, "received_bytes": 2_000_000, "received_bytes_exact": True})
    assert "1048576" in hint and "max_output_tokens" in hint
    reason, _ = providers.reply_byte_limit_advice(cfg, {"limit_bytes": 65536, "received_bytes": 70_000, "received_bytes_exact": False})
    assert "at least 70000 bytes" in reason


def test_a_total_cap_below_the_per_reply_limit_names_the_key(tmp_path, server):
    s = server(lambda req: (200, message([text("OK")]), 0))
    p = provider(tmp_path, native(s.base_url, max_output_bytes=100_000, max_total_output_bytes=50_000))
    with pytest.raises(providers.ProviderLimit, match="raise max_total_output_bytes"):
        p.request("a")
    assert s.requests == []


# --- calls that may have been billed ---------------------------------------------------------------------------
def test_a_failure_after_the_request_was_sent_without_usage_is_marked_unknown(tmp_path, server):
    _, reply = request(tmp_path, server, lambda req: (200, {"unexpected": True}, 0))
    assert reply.status == "TRANSPORT_FAILED" and reply.failure_diagnostics["usage_unknown"] is True


def test_an_http_error_is_not_billed_and_a_cut_reply_keeps_its_usage(tmp_path, server):
    _, rejected = request(tmp_path, server, lambda req: (429, {"error": {"message": "slow down"}}, 0))
    assert rejected.blocker == "api_http_429" and "usage_unknown" not in rejected.failure_diagnostics
    (tmp_path / "cut").mkdir()
    _, cut = request(tmp_path / "cut", server, lambda req: (200, message([text("half")], stop="max_tokens"), 0))
    assert cut.usage == {"input_tokens": 11, "output_tokens": 7} and "usage_unknown" not in (cut.failure_diagnostics or {})
