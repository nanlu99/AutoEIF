"""Zero-network checks of the Codex HTTP fallback and cap policy."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("host,path,ws,cap,offline,status,reason,count", [
    ("chatgpt.com", "/backend-api/codex/responses", True, 1, False, 426, "CODEX_HTTP_REQUIRED", 0),
    ("api.openai.com", "/v1/responses", True, 1, False, 426, "CODEX_HTTP_REQUIRED", 0),
    ("chatgpt.com", "/backend-api/codex/responses", True, 0, True, 403, "OFFLINE", 0),
    ("chatgpt.com", "/backend-api/codex/responses", False, 0, False, 429, "CALLCAP_EXHAUSTED", 0),
    ("chatgpt.com", "/backend-api/codex/responses", False, 1, False, None, None, 1),
    ("api.anthropic.com", "/v1/messages", False, 1, False, None, None, 1),
    ("unlisted.example", "/v1/responses", True, 1, False, 403, "HOST_NOT_ALLOWED", 0),
    ("chatgpt.com", "/unlisted", True, 1, False, 403, "PATH_NOT_ALLOWED", 0),
])
def test_http_fallback_preserves_reservation_and_refusals(tmp_path, monkeypatch, host, path,
                                                        ws, cap, offline, status, reason, count):
    source = Path(__file__).parents[1] / "tools/callcap/callcap_addon.py"
    spec = importlib.util.spec_from_file_location("callcap_policy_test", source)
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    ledger = tmp_path / "proxy.jsonl"
    monkeypatch.setenv("CALLCAP_LEDGER", str(ledger))
    monkeypatch.setenv("CALLCAP_MAX", str(cap))
    monkeypatch.setenv("CALLCAP_OFFLINE", "1" if offline else "0")
    monkeypatch.setenv("CALLCAP_ALLOW_HOSTS", "chatgpt.com,api.openai.com,api.anthropic.com")
    monkeypatch.setenv("CALLCAP_INFERENCE_PATHS",
                       "chatgpt.com=^/backend-api/codex/responses;api.openai.com=^/v1/responses;api.anthropic.com=^/v1/messages")
    monkeypatch.setenv("CALLCAP_OTHER_PATHS", "chatgpt.com=^/backend-api/")
    cc.http = SimpleNamespace(Response=SimpleNamespace(
        make=lambda code, body, headers: SimpleNamespace(status_code=code, body=body)))
    req = SimpleNamespace(stream=False, host=host, port=443, host_header=host, path=path,
                          headers={"upgrade": "websocket"} if ws else {}, method="GET" if ws else "POST",
                          scheme="https", http_version="HTTP/1.1", get_content=lambda **kw: b'{}')
    flow = SimpleNamespace(id="synthetic", request=req, response=None,
                           client_conn=SimpleNamespace(alpn=None, sni=host))
    addon = cc.CallCap()
    assert addon.fatal is None
    addon.request(flow)
    assert (flow.response.status_code if flow.response else None) == status
    if reason:
        assert json.loads(flow.response.body)["error"] == reason
    rows, checked = cc.read_ledger(str(ledger))
    assert checked["chain_ok"] and checked["max_idx"] == count
    assert sum(row["type"] == "RESERVE" for row in rows) == count
    assert not any(row["type"] == "WS_UPGRADE" for row in rows)


def test_cap_two_counts_every_http_inference_and_refuses_the_third(tmp_path, monkeypatch):
    """Synthetic cap two: each POST reserves a unit; this is not the live canary allowance."""
    source = Path(__file__).parents[1] / "tools/callcap/callcap_addon.py"
    spec = importlib.util.spec_from_file_location("callcap_cap_two_test", source)
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    ledger = tmp_path / "proxy.jsonl"
    monkeypatch.setenv("CALLCAP_LEDGER", str(ledger))
    monkeypatch.setenv("CALLCAP_MAX", "2")
    monkeypatch.setenv("CALLCAP_OFFLINE", "0")
    monkeypatch.setenv("CALLCAP_ALLOW_HOSTS", "chatgpt.com")
    monkeypatch.setenv("CALLCAP_INFERENCE_PATHS", "chatgpt.com=^/backend-api/codex/responses")
    monkeypatch.setenv("CALLCAP_OTHER_PATHS", "chatgpt.com=^/backend-api/")
    cc.http = SimpleNamespace(Response=SimpleNamespace(
        make=lambda code, body, headers: SimpleNamespace(status_code=code, body=body)))
    addon = cc.CallCap()
    assert addon.fatal is None
    statuses = []
    for number in range(1, 4):
        req = SimpleNamespace(stream=False, host="chatgpt.com", port=443, host_header="chatgpt.com",
                              path="/backend-api/codex/responses", headers={}, method="POST", scheme="https",
                              http_version="HTTP/2.0", get_content=lambda **kw: b'{"model":"gpt-6-astra"}')
        flow = SimpleNamespace(id=f"synthetic-{number}", request=req, response=None,
                               client_conn=SimpleNamespace(alpn=None, sni="chatgpt.com"))
        addon.request(flow)
        statuses.append(flow.response.status_code if flow.response else None)
    assert statuses == [None, None, 429]
    rows, checked = cc.read_ledger(str(ledger))
    assert checked["chain_ok"] and checked["max_idx"] == 2
    assert [row["idx"] for row in rows if row["type"] == "RESERVE"] == [1, 2]
    refused = [row for row in rows if row["type"] == "REFUSED"]
    assert len(refused) == 1 and refused[0]["reason"] == "CAP_EXHAUSTED" and refused[0]["would_be_idx"] == 3
