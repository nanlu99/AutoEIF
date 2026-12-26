"""Zero-network call-cap controls with concurrent callers and proxy writers."""
from __future__ import annotations

import importlib.util
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoeif import runtime_providers as providers

#: Upper bound, in seconds, on every wait in these controls. The waits are
#: synchronisation points, not performance checks: a freshly spawned interpreter
#: must import the whole package before it reaches them, which on a loaded
#: machine (a parallel test run, a busy NFS) takes far longer than a few
#: seconds. The bound only turns a genuine hang into a failure.
HANG_GUARD = 900


def _addon():
    source = Path(__file__).resolve().parents[2] / "tools/callcap/callcap_addon.py"
    spec = importlib.util.spec_from_file_location("callcap_concurrency_control", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reserve_worker(path, cap, start):
    cc = _addon()
    ledger = cc.Ledger(path, "synthetic-concurrent-run")
    try:
        assert start.wait(HANG_GUARD)
        ledger.reserve(cap, {"channel": "synthetic-no-network"})
    finally:
        os.close(ledger.fd)


def _children():
    """The processes this one has started and that still exist, as pid strings."""
    listed = Path(f"/proc/self/task/{os.getpid()}/children")
    if listed.exists():
        return set(listed.read_text().split())
    ps = subprocess.Popen(["ps", "-axo", "pid=,ppid="], stdout=subprocess.PIPE, text=True)   # macOS has no /proc
    rows = [line.split() for line in ps.communicate()[0].splitlines()]
    return {pid for pid, parent in rows if parent == str(os.getpid()) and pid != str(ps.pid)}


def _run_control(module, function, *args):
    """Confine spawn's persistent resource tracker to a fresh interpreter.

    Never stop or reap preexisting children of the test session. Timeout
    cleanup targets only the new, owned process group.
    """
    before = _children()
    code = ("import importlib, sys; sys.path.insert(0, sys.argv[1]); "
            "getattr(importlib.import_module(sys.argv[2]), sys.argv[3])(*sys.argv[4:])")
    process = subprocess.Popen([sys.executable, "-c", code, str(Path(__file__).parent),
                                module, function, *map(str, args)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=HANG_GUARD)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        pytest.fail(f"isolated control timed out: {stdout[-2000:]} {stderr[-2000:]}")
    assert process.returncode == 0, stdout + stderr
    assert _children() <= before, "control left a child in the pytest session"


def _proxy_cap_control(cap, directory):
    cap, tmp_path = int(cap), Path(directory)
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    ledger = str(tmp_path / "proxy.jsonl")
    workers = [ctx.Process(target=_reserve_worker, args=(ledger, cap, start)) for _ in range(8)]
    try:
        for process in workers:
            process.start()
        start.set()
        for process in workers:
            process.join(HANG_GUARD)
            assert process.exitcode == 0
    finally:
        for process in workers:
            if process.is_alive():
                process.terminate()
                process.join(60)
    cc = _addon()
    rows, checked = cc.read_ledger(ledger)
    assert checked["chain_ok"] and checked["max_idx"] == cap
    assert [row["idx"] for row in rows if row["type"] == "RESERVE"] == list(range(1, cap + 1))
    assert sum(row["type"] == "REFUSED" and row["reason"] == "CAP_EXHAUSTED" for row in rows) == 8 - cap
    # Restarting a writer cannot reset an exhausted budget.
    restarted = cc.Ledger(ledger, "synthetic-concurrent-run")
    try:
        assert restarted.reserve(cap, {})[0] is None
    finally:
        os.close(restarted.fd)


@pytest.mark.parametrize("cap", [2, 5])
def test_proxy_cap_is_durable_across_concurrent_fresh_processes(cap, tmp_path):
    _run_control("test_provenance_runtime", "_proxy_cap_control", cap, tmp_path)


@pytest.mark.parametrize("cap", [1, 3])
@pytest.mark.parametrize("outcome", ["returned", "not_run", "failed"])
def test_runtime_cap_counts_concurrent_failures_and_retries(cap, outcome, tmp_path, monkeypatch):
    calls = []
    start = threading.Barrier(8)

    def transport(config, prompt, schema):
        calls.append(prompt)
        if outcome == "not_run":
            raise providers.ProviderNotRun("synthetic pre-dispatch blocker")
        if outcome == "failed":
            raise providers.ProviderTransportError("synthetic transport failure")
        return {"final_text": "synthetic transport double"}

    monkeypatch.setattr(providers, "_local_transport", transport)
    config = providers.ProviderConfig("local_llama", "synthetic-llama", max_calls=cap, max_retries=1,
                                      local_base_url="http://127.0.0.1:1")
    ledger_path = tmp_path / "provider.jsonl"

    def request(index):
        # Separate clients/ledger objects exercise the shared file lock.
        client = providers.RuntimeProvider(config, providers.ProviderLedger(ledger_path),
                                           providers.ProviderPaths(tmp_path))
        start.wait(timeout=HANG_GUARD)
        try:
            return client.request(f"synthetic request {index}").status
        except providers.ProviderLimit:
            return "CAP_REFUSED"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(request, range(8)))
    ledger = providers.ProviderLedger(ledger_path)
    rows = ledger.records()
    assert len(calls) == ledger.totals()["attempts"] == cap
    assert [row["global_index"] for row in rows if row["kind"] == "attempt"] == list(range(1, cap + 1))
    receipts = [row for row in rows if row["kind"] == "receipt"]
    assert len(receipts) == cap
    assert {row["request_id"] for row in receipts} == {row["request_id"] for row in rows if row["kind"] == "attempt"}
    if outcome == "not_run":
        assert results.count("NOT_RUN") == cap
        assert all(row["model_request_state"] == "not_sent" for row in receipts)
        assert not any(row["retry"] for row in rows if row["kind"] == "attempt")
    elif outcome == "returned":
        assert results.count("PROPOSAL_RETURNED") == cap
    else:
        assert all(row["status"] == "TRANSPORT_FAILED" for row in receipts)
        assert not any(result == "PROPOSAL_RETURNED" for result in results)


@pytest.mark.parametrize("provider,host,path,allowed", [
    ("codex_subscription", "chatgpt.com", "/backend-api/codex/models", True),
    ("codex_subscription", "chatgpt.com", "/backend-api/codex/models?version=1", True),
    ("codex_subscription", "auth.openai.com", "/oauth/token", True),
    ("codex_subscription", "chatgpt.com", "/backend-api/conversation", False),
    ("codex_subscription", "chatgpt.com", "/backend-api/codex/models/opaque", False),
    ("codex_subscription", "chatgpt.com", "/backend-api/codex/modelsXYZ", False),
    ("claude_subscription", "api.anthropic.com", "/api/oauth/profile", True),
    ("claude_subscription", "api.anthropic.com", "/api/claude_cli/bootstrap?version=1", True),
    ("claude_subscription", "api.anthropic.com", "/api/claude_code/opaque", False),
    ("claude_subscription", "api.anthropic.com", "/api/oauth/profile/opaque", False),
])
def test_unknown_endpoints_are_refused_before_upstream_forwarding(provider, host, path, allowed,
                                                               tmp_path, monkeypatch):
    cc = _addon()
    policy = providers._CALLCAP_POLICIES[provider]
    ledger = tmp_path / "proxy.jsonl"
    for name, value in {"CALLCAP_LEDGER": str(ledger), "CALLCAP_MAX": "0", "CALLCAP_OFFLINE": "0",
                        "CALLCAP_ALLOW_HOSTS": ",".join(policy["allow_hosts"]),
                        "CALLCAP_INFERENCE_PATHS": policy["inference_paths"],
                        "CALLCAP_OTHER_PATHS": policy["other_paths"]}.items():
        monkeypatch.setenv(name, value)
    cc.http = SimpleNamespace(Response=SimpleNamespace(
        make=lambda status, body, headers: SimpleNamespace(status_code=status, body=body)))
    request = SimpleNamespace(stream=False, host=host, port=443, host_header=host, path=path,
                              headers={}, method="GET", scheme="https", http_version="HTTP/1.1",
                              get_content=lambda **kw: b"")
    flow = SimpleNamespace(id="synthetic", request=request, response=None,
                           client_conn=SimpleNamespace(alpn=None, sni=host))
    addon = cc.CallCap()
    assert addon.fatal is None
    try:
        addon.request(flow)
        rows, checked = cc.read_ledger(str(ledger))
        assert checked["chain_ok"] and checked["max_idx"] == 0
        if allowed:
            assert flow.response is None and rows[-1]["type"] == "OTHER"
        else:
            assert flow.response.status_code == 403
            assert json.loads(flow.response.body)["error"] == "PATH_NOT_ALLOWED"
            assert rows[-1]["type"] == "REFUSED"
    finally:
        os.close(addon.ledger.fd)
