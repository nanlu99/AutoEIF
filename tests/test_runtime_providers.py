"""No real model calls: bounded receipts, local restrictions and mount contracts."""
import hashlib
import json
import os
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from autoeif import runtime_providers as providers

# A verified-bound summary as the real transports attach it; used by tests
# that replace the whole transport with a double.
_BOUND = {"mechanism": "callcap", "enforced_bound": True, "cap": 1, "offline": False, "inference": 1,
          "other": 0, "refused": 0, "exhausted": False, "final_chain_hash": "a" * 64, "receipt_sha256": "b" * 64}


def _canon(value):
    # Written independently of the module: callcap's canonical JSON.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _chain(rows, run_id):
    prev, chained = "0" * 64, []
    for seq, row in enumerate(rows, 1):
        body = {**row, "seq": seq, "prev": prev, "run": run_id, "ts": f"2026-10-30T00:00:{seq:02d}.000000Z"}
        body["hash"] = hashlib.sha256((prev + _canon(body)).encode("ascii")).hexdigest()
        prev = body["hash"]
        chained.append(body)
    return chained, prev


def _fake_callcap(tmp_path, monkeypatch):
    """A synthetic tools/callcap directory: hashed and stat'ed, never executed."""
    home = tmp_path / "callcap-tool"
    (home / "venv" / "bin").mkdir(parents=True)
    wrapper = home / "callcap_run.sh"
    wrapper.write_bytes(b"#!/bin/sh\n# synthetic unit-test wrapper; never executed\nexit 99\n")
    wrapper.chmod(0o700)
    addon = home / "callcap_addon.py"
    addon.write_bytes(b"# synthetic unit-test addon; never executed\n")
    for name in ("python", "mitmdump"):
        executable = home / "venv" / "bin" / name
        executable.write_bytes(b"")
        executable.chmod(0o700)
    monkeypatch.setattr(providers, "_REVIEWED_CALLCAP_WRAPPER_SHA256", hashlib.sha256(wrapper.read_bytes()).hexdigest())
    monkeypatch.setattr(providers, "_REVIEWED_CALLCAP_ADDON_SHA256", hashlib.sha256(addon.read_bytes()).hexdigest())
    monkeypatch.setattr(providers, "_which", lambda name: "/usr/bin/" + name)
    return wrapper


def _write_callcap_run(env, exit_status, *, reserve=None, resp_model=None, req_model="unit-model", other=(),
                       refused=(), exhausted=False, wrapper_status="RUN", mutate=None, receipt=True):
    """Emulate callcap_run.sh's run directory: started marker, hash-chained ledger, run-receipt.json."""
    run_dir, run_id = Path(env["CALLCAP_RUN_DIR"]), env["CALLCAP_RUN_ID"]
    cap, offline = int(env["CALLCAP_MAX"]), env["CALLCAP_OFFLINE"] == "1"
    if reserve is None:
        reserve = 0 if offline or cap == 0 else 1
    (run_dir / "child").mkdir(parents=True)
    (run_dir / "child" / "started").write_bytes(b"")
    hosts = [host for host in env["CALLCAP_ALLOW_HOSTS"].split(",") if host]
    host = hosts[0]
    path = "/v1/messages" if host == "api.anthropic.com" else "/v1/responses"
    rows = [{"type": "START", "addon_sha256": providers._REVIEWED_CALLCAP_ADDON_SHA256, "mitmproxy_version": "12.3.1",
             "connection_strategy": "lazy",
             "config": {"cap": cap, "offline": offline, "allow_hosts": hosts,
                        "inference_paths": env["CALLCAP_INFERENCE_PATHS"], "other_paths": env["CALLCAP_OTHER_PATHS"]}}]
    for method, other_host, other_path in other:
        rows.append({"type": "OTHER", "kind": "other", "channel": "http", "method": method, "host": other_host,
                     "path": other_path})
    for idx in range(1, reserve + 1):
        rows.append({"type": "RESERVE", "idx": idx, "cap": cap, "channel": "http", "kind": "inference", "method": "POST",
                     "host": host, "path": path, "req_model": req_model, "req_output_effort": "high",
                     "req_max_tokens": 128})
        response = {"type": "RESPONSE", "kind": "inference", "idx": idx, "status": 200, "host": host, "path": path,
                    "resp_headers": {"request-id": f"req_unit_{idx}"}, "usage": {"input_tokens": 5, "output_tokens": 3}}
        if resp_model is not None:
            response["resp_model"] = resp_model
        rows.append(response)
    for reason, refused_host, refused_path in refused:
        rows.append({"type": "REFUSED", "reason": reason, "kind": "inference", "host": refused_host,
                     "path": refused_path, "req_model": req_model, "status": 403})
    if exhausted:
        rows.append({"type": "REFUSED", "reason": "CAP_EXHAUSTED", "would_be_idx": reserve + 1, "cap": cap,
                     "kind": "inference", "host": host, "path": path})
    rows.append({"type": "STOP", "max_idx": reserve})
    chained, final = _chain(rows, run_id)
    refused_rows = [row for row in chained if row["type"] == "REFUSED"]
    record = {
        "schema": "callcap-receipt/1", "run_id": run_id, "argv": [], "child_env_names": [],
        "policy": {"cap": cap, "preset": "none", "allow_hosts": hosts,
                   "inference_paths": env["CALLCAP_INFERENCE_PATHS"], "other_paths": env["CALLCAP_OTHER_PATHS"],
                   "ws_count_types": "response.create", "offline": offline, "kill_on_exhaust": True},
        "isolation": {"netns": True, "bwrap_version": "bubblewrap 0.11.2", "relay": "socat 1.7.4.1", "clearenv": True},
        "proxy": {"mitmproxy_version": "12.3.1", "connection_strategy": "lazy",
                  "addon_sha256": providers._REVIEWED_CALLCAP_ADDON_SHA256,
                  "addon_sha256_in_start_row": providers._REVIEWED_CALLCAP_ADDON_SHA256,
                  "wrapper_sha256": providers._REVIEWED_CALLCAP_WRAPPER_SHA256, "listen": "127.0.0.1:1",
                  "proxyauth": True, "start_row_seen": True, "stop_row_seen": True},
        "ca": {"cert_sha256": "c" * 64, "private_key_deleted": True},
        "ledger": {"path": os.path.abspath(env["CALLCAP_LEDGER"]), "chain_ok": True, "error": None,
                   "rows": len(chained), "final_chain_hash": final, "ledger_max_idx": reserve},
        "counts": {"inference": reserve, "other": len(other), "refused": len(refused_rows)},
        "bound": {"cap": cap, "forwarded_inference_upper_bound": reserve, "this_run_reserved": reserve,
                  "holds": reserve <= cap, "fail_closed_isolation": True},
        "exhausted": exhausted, "killed_on_exhaustion": exhausted, "timed_out": False,
        "exit_status": exit_status, "wrapper_status": wrapper_status,
    }
    if mutate is not None:
        mutate(record, chained)
    Path(env["CALLCAP_LEDGER"]).write_text("".join(_canon(row) + "\n" for row in chained))
    if receipt:
        (run_dir / "run-receipt.json").write_text(json.dumps(record, indent=2, sort_keys=True))


def _callcap_double(wrapper, inner, *, write=True, **run_options):
    """Wrap a CLI double: wrapper invocations run the inner double, then leave a callcap run."""
    calls = []

    def process(argv, prompt, *, wall_s, max_bytes, cwd, env=None, term_grace_s=0.0):
        if argv[:2] == [str(wrapper), "--"]:
            calls.append({"argv": list(argv), "env": dict(env), "stdin": prompt, "wall_s": wall_s,
                          "term_grace_s": term_grace_s, "cwd": cwd})
            code, stdout, stderr = inner(argv[2:], prompt, wall_s=wall_s, max_bytes=max_bytes, cwd=cwd)
            if write:
                _write_callcap_run(env, code, **run_options)
            return code, stdout, stderr
        return inner(argv, prompt, wall_s=wall_s, max_bytes=max_bytes, cwd=cwd)
    process.calls = calls
    return process


def _codex_doubles(tmp_path, monkeypatch, inner, **run_options):
    """Codex transport with synthetic sandbox, layout and callcap; no subprocess or model I/O."""
    wrapper = _fake_callcap(tmp_path, monkeypatch)
    monkeypatch.setattr(providers, "codex_sandbox_argv", lambda paths, scratch, command: command)
    monkeypatch.setattr(providers, "_codex_layout", lambda paths, scratch: (
        ["--bind", str(scratch / "work"), "/work"], {"HOME": "/unit-home", "CODEX_HOME": "/unit-home/.codex",
                                                     "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TERM": "dumb"}))
    double = _callcap_double(wrapper, inner, **run_options)
    monkeypatch.setattr(providers, "_bounded_process", double)
    return wrapper, double


def _client(tmp_path, config=None):
    client = providers.RuntimeProvider(
        config or providers.ProviderConfig("codex_subscription", "gpt-6-luna", "high"),
        providers.ProviderLedger(tmp_path / "calls.jsonl"), providers.ProviderPaths(tmp_path))
    # These transport-isolation unit tests bypass attestation with an explicit
    # test double. Dedicated tests below exercise the real receipt requirement.
    client._attestation = lambda: {"tool_sha256": "abc"}
    return client


@pytest.mark.parametrize("mutation", [None, "enabled", "missing", "duplicate", "unknown_stage"])
def test_cli_feature_receipt_multiword_stages_and_tool_gates(tmp_path, monkeypatch, mutation):
    config = providers.ProviderConfig("codex_subscription", "gpt-6-luna", "high")
    required_flags = "--ignore-user-config --ephemeral --sandbox --json --output-schema --output-last-message"
    rows = [name + "\tunder development\tfalse" for name in providers._DISABLED_TOOL_FEATURES]
    rows.append("unified_exec\tstable\ttrue")
    if mutation == "enabled":
        rows[providers._DISABLED_TOOL_FEATURES.index("shell_tool")] = "shell_tool\tstable\ttrue"
    elif mutation == "missing":
        rows = [row for row in rows if not row.startswith("browser_use\t")]
    elif mutation == "duplicate":
        rows.append("code_mode_host\tstable\ttrue")
    elif mutation == "unknown_stage":
        rows[providers._DISABLED_TOOL_FEATURES.index("shell_tool")] = "shell_tool\tunrecognized stage\tfalse"
    outputs = iter([b"codex-cli 0.165.0\n", required_flags.encode(), "\n".join(rows).encode()])
    commands = []
    monkeypatch.setattr(providers, "codex_sandbox_argv", lambda paths, scratch, command: command)

    def fake_process(argv, prompt, **kwargs):
        commands.append(argv)
        assert prompt == b""
        return 0, next(outputs), b""

    monkeypatch.setattr(providers, "_bounded_process", fake_process)
    if mutation:
        with pytest.raises(providers.ProviderNotRun, match="required_no_tools_features_not_confirmed"):
            providers._cli_support(config, providers.ProviderPaths(tmp_path), tmp_path,
                                   deadline=providers.time.monotonic() + 60)
    else:
        receipt = providers._cli_support(config, providers.ProviderPaths(tmp_path), tmp_path,
                                        deadline=providers.time.monotonic() + 60)
        assert receipt["version"] == "codex-cli 0.165.0"
        assert set(receipt["disabled_features"]) == set(providers._DISABLED_TOOL_FEATURES)
        assert "unified_exec" not in receipt["disabled_features"]
        assert receipt["compatibility_profile"] == "codex_cli_0_165_0_proposal_only_v3"
        assert receipt["observed_engine"]["unified_exec"]["observed_enabled"] is True
        assert receipt["observed_engine"]["unified_exec"]["requested_enabled"] is False
        assert receipt["observed_engine"]["unified_exec"]["tool_exposure_disabled_by_this_receipt"] is False
    for name in ("unified_exec", "code_mode_host", "browser_use", "computer_use", "apps", "image_generation"):
        assert "features." + name + "=false" in commands[-1]


def test_feature_failure_diagnostics_contain_only_mandatory_names():
    rows = [name + "\tstable\tfalse" for name in providers._DISABLED_TOOL_FEATURES if name != "apps"]
    rows[providers._DISABLED_TOOL_FEATURES.index("shell_tool")] = "shell_tool\tstable\ttrue"
    rows[providers._DISABLED_TOOL_FEATURES.index("code_mode")] = "code_mode\tPRIVATE_CANARY_STAGE\tfalse"
    rows.append("PRIVATE_CANARY_UNRECOGNIZED_ROW false")
    diagnostics = providers._feature_diagnostics("\n".join(rows))
    assert diagnostics["missing"] == ["apps"]
    assert diagnostics["enabled"] == ["shell_tool"]
    assert diagnostics["unknown_stage"] == ["code_mode"]
    assert "PRIVATE_CANARY" not in json.dumps(diagnostics)


@pytest.mark.parametrize("listing", ["", "unified_exec stable true\nunified_exec stable true",
                                     "unified_exec stable false", "unified_exec under development true",
                                     "unified_exec PRIVATE_CANARY_STAGE true", "unified_exec stable true extra"])
def test_engine_profile_missing_duplicate_false_unknown_or_malformed_refuses(listing):
    with pytest.raises(providers.ProviderNotRun, match="reviewed_unified_exec_engine_receipt_not_confirmed") as error:
        providers._engine_receipt(listing)
    assert "PRIVATE_CANARY" not in str(error.value)


@pytest.mark.parametrize("version", ["codex-cli 0.163.0", "codex-cli 0.164.0", "codex-cli 0.164.1",
                                     "codex-cli 0.165.1", "codex 0.165.0"])
def test_cli_versions_outside_exact_reviewed_profile_refuse(tmp_path, monkeypatch, version):
    commands = []
    monkeypatch.setattr(providers, "codex_sandbox_argv", lambda paths, scratch, command: command)
    def fake_process(argv, prompt, **kwargs):
        commands.append(argv)
        return 0, version.encode(), b""
    monkeypatch.setattr(providers, "_bounded_process", fake_process)
    with pytest.raises(providers.ProviderNotRun, match="cli_version_outside_reviewed_compatibility_profile"):
        providers._cli_support(providers.ProviderConfig("codex_subscription", "gpt-6-luna", "high"),
                               providers.ProviderPaths(tmp_path), tmp_path, deadline=providers.time.monotonic() + 60)
    assert len(commands) == 1


@pytest.mark.parametrize("url", ["https://127.0.0.1:8000/v1", "http://localhost:8000/v1", "http://example.com:8000/v1",
                                  "http://127.0.0.1:8000/v1?api_key=key", "http://user:pass@127.0.0.1:8000/v1",
                                  "http://127.0.0.1:8000/other", "http://127.0.0.1/v1", "file:///tmp/server"])
def test_nonliteral_nonlocal_or_credential_urls_refused(url):
    with pytest.raises(providers.ProviderNotRun, match="literal loopback"):
        providers.ProviderConfig("local_llama", "Llama-local", local_base_url=url).validate()


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/v1", "http://[::1]:8000/v1"])
def test_literal_loopback_url_allowed(url):
    providers.ProviderConfig("local_llama", "Llama-local", local_base_url=url).validate()


def test_api_provider_and_hidden_endpoint_overrides_refused():
    with pytest.raises(providers.ProviderNotRun):
        providers.ProviderConfig("openai_api", "gpt-6-luna").validate()
    with pytest.raises(providers.ProviderNotRun):
        providers.ProviderConfig("codex_subscription", "gpt-6-luna", local_base_url="http://127.0.0.1:8000").validate()
    with pytest.raises(providers.ProviderNotRun):
        providers.ProviderConfig("local_llama", "gpt-model", local_base_url="http://127.0.0.1:8000").validate()
    with pytest.raises(providers.ProviderLimit):
        providers.ProviderConfig("codex_subscription", "gpt-6-luna", max_retries=3).validate()


def test_complete_reservation_receipt_and_requested_actual_distinction(tmp_path, monkeypatch):
    observed = []
    def fake(config, paths, prompt, schema):
        observed.append((config, paths, prompt, schema))
        return {"final_text": '{"proposal":"ok"}', "usage": {"input_tokens": 3}, "resolved_model": "gpt-6-astra",
                "resolved_effort": None, "reported_cost_usd": None, "tool_sha256": "abc", "callcap": dict(_BOUND)}
    monkeypatch.setattr(providers, "_codex_transport", fake)
    client = _client(tmp_path)
    reply = client.request("bounded prompt", output_schema={"type": "object"})
    assert reply.ok and reply.requested_model == "gpt-6-luna" and reply.resolved_model == "gpt-6-astra"
    assert reply.requested_effort == "high" and reply.resolved_effort is None
    rows = client.ledger._records()
    assert [r["kind"] for r in rows] == ["attempt", "receipt"]
    assert rows[0]["api_charges_authorized"] is False and rows[0]["billing_route"] == "existing_subscription"
    assert rows[0]["prompt_sha256"] == providers._sha("bounded prompt")
    assert rows[0]["config_sha256"] == client.config.sha256
    assert rows[1]["model_request_state"] == "sent" and rows[1]["production_acceptance"] is False
    assert rows[1]["reported_cost_usd"] is None
    assert rows[1]["enforced_bound"] is True and rows[1]["upstream_inference_requests"] == 1
    assert reply.upstream_bound["inference"] == 1
    assert observed[0][2] == "bounded prompt"


def test_not_run_preflight_has_receipt_and_no_retry_or_invented_model(tmp_path, monkeypatch):
    calls = []
    def unavailable(*args):
        calls.append(1)
        raise providers.ProviderNotRun("namespace_operation_not_permitted")
    monkeypatch.setattr(providers, "_codex_transport", unavailable)
    client = _client(tmp_path, providers.ProviderConfig("codex_subscription", "gpt-6-astra", "ultra", max_retries=2))
    reply = client.request("proposal")
    assert reply.status == "NOT_RUN" and reply.blocker == "namespace_operation_not_permitted"
    assert reply.resolved_model is None and reply.requested_model == "gpt-6-astra"
    assert len(calls) == 1 and client.ledger.totals()["attempts"] == 1
    assert client.ledger._records()[-1]["model_request_state"] == "not_sent"


def test_failed_and_retried_calls_all_count_towards_global_cap(tmp_path, monkeypatch):
    calls = []
    def failing(*args):
        calls.append(1)
        raise providers.ProviderTransportError("wall_time_limit")
    monkeypatch.setattr(providers, "_codex_transport", failing)
    config = providers.ProviderConfig("codex_subscription", "gpt-6-luna", max_calls=2, max_retries=1)
    client = _client(tmp_path, config)
    reply = client.request("proposal")
    assert reply.status == "TRANSPORT_FAILED" and len(calls) == 2
    assert client.ledger.totals()["attempts"] == 2
    with pytest.raises(providers.ProviderLimit, match="cap reached"):
        _client(tmp_path, config).request("another proposal")
    assert len(calls) == 2


def test_prompt_and_reply_byte_caps_count_before_any_more_calls(tmp_path, monkeypatch):
    calls = []
    def fake(*args):
        calls.append(1)
        return {"final_text": "x" * 11, "callcap": dict(_BOUND)}
    monkeypatch.setattr(providers, "_codex_transport", fake)
    client = _client(tmp_path, providers.ProviderConfig("codex_subscription", "gpt-6-luna", max_output_bytes=10, max_prompt_bytes=8))
    with pytest.raises(providers.ProviderLimit, match="prompt"):
        client.request("too long prompt")
    assert not calls
    reply = client.request("short")
    assert reply.status == "TRANSPORT_FAILED" and not reply.final_text
    assert "x" * 11 not in client.ledger.path.read_text()
    restricted = replace(client.config, max_total_output_bytes=9)
    with pytest.raises(providers.ProviderLimit, match="output-byte"):
        _client(tmp_path, restricted).request("short")
    assert len(calls) == 1


def test_mount_contract_has_no_project_global_home_or_host_root(tmp_path, monkeypatch):
    # These are synthetic unit-test paths; no real account auth is read.
    home = tmp_path / "account"
    codex_home = home / ".codex"
    codex_home.mkdir(parents=True)
    auth = codex_home / "auth.json"
    auth.write_text('{"fake_unit_fixture":true}')
    binary = tmp_path / "native-codex"
    binary.write_bytes(b"\x7fELF synthetic test fixture")
    binary.chmod(0o700)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("HOME", str(home))
    paths = providers.ProviderPaths(tmp_path, binary, auth)
    argv = providers.codex_sandbox_argv(paths, scratch, ["/runtime/codex", "login", "status"])
    assert "--clearenv" in argv and "--unshare-pid" in argv and "--die-with-parent" in argv
    assert "--unshare-net" in argv
    assert "--bind" in argv and "--ro-bind" in argv
    assert not any(argv[i:i+3] == ["--ro-bind", "/", "/"] for i in range(len(argv)))
    assert str(home) in argv and str(codex_home) in argv
    mounts = [tuple(argv[i+1:i+3]) for i, token in enumerate(argv) if token in {"--bind", "--ro-bind"}]
    assert (str(home), str(home)) not in mounts and (str(codex_home), str(codex_home)) not in mounts
    assert (str(auth), str(auth)) in mounts
    assert (str(binary), "/runtime/codex") in mounts
    assert not (scratch / "codex-state" / "auth.json").exists()  # mounted at runtime, never copied
    assert "OPENAI_API_KEY" not in argv and "--dangerously-bypass-approvals-and-sandbox" not in argv
    assert auth.read_text() == '{"fake_unit_fixture":true}'


def test_private_reasoning_events_and_fields_never_enter_final_payload():
    text = '<think>private</think>{"proposal":"answer", "reasoning_content":"private", "analysis":{"secret":1}}'
    assert providers._public_text(text) == '{"proposal":"answer"}'
    with pytest.raises(providers.ProviderTransportError, match="unclosed"):
        providers._public_text("<think>private")
    assert providers._usage({"input_tokens": 10, "output_tokens": 2, "reasoning": "private", "cached_input_tokens": True}) == {
        "input_tokens": 10, "output_tokens": 2}


def test_bounded_process_output_and_wall_controls_can_fail(tmp_path):
    code, stdout, stderr = providers._bounded_process(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"],
        b"exact-input", wall_s=5, max_bytes=1024, cwd=tmp_path)
    assert code == 0 and stdout == b"exact-input" and stderr == b""
    with pytest.raises(providers.ProviderTransportError, match="byte_limit"):
        providers._bounded_process([sys.executable, "-c", "print('x'*2048)"], b"",
                                   wall_s=5, max_bytes=16, cwd=tmp_path)
    with pytest.raises(providers.ProviderTransportError, match="wall_time"):
        providers._bounded_process([sys.executable, "-c", "import time; time.sleep(5)"], b"",
                                   wall_s=1, max_bytes=1024, cwd=tmp_path)


def test_real_transports_do_not_require_a_batch_scheduler(tmp_path, monkeypatch):
    # Outside a SLURM job the transports still refuse for their own reasons (no isolated scratch root,
    # no reachable endpoint), never because a scheduler variable is missing.
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    config = providers.ProviderConfig("codex_subscription", "gpt-6-luna")
    with pytest.raises(providers.ProviderNotRun) as err:
        providers._codex_transport(config, providers.ProviderPaths(tmp_path / "absent"), "safe", None)
    assert "SLURM" not in str(err.value)
    config = providers.ProviderConfig("local_llama", "Llama-local", local_base_url="http://127.0.0.1:9")
    with pytest.raises(providers.ProviderTransportError) as err:
        providers._local_transport(config, "safe", None)
    assert "SLURM" not in str(err.value)


def test_local_transport_has_no_api_key_proxy_or_redirect_route(tmp_path, monkeypatch):
    captured = {}
    class Response:
        status = 200
        sent = False
        def read1(self, size):
            captured["read_limit"] = size
            if self.sent:
                return b""
            self.sent = True
            return json.dumps({"model": "Llama-3.1-8B-Instruct", "choices": [{"finish_reason": "stop", "message": {
                "content": '{"proposal":"yes"}', "reasoning_content": "private"}}], "usage": {"prompt_tokens": 3}}).encode()
    class Connection:
        sock = None
        def __init__(self, host, port, timeout):
            captured["host"], captured["port"], captured["timeout"] = host, port, timeout
        def connect(self):
            return None
        def request(self, method, path, body, headers):
            captured["method"], captured["path"], captured["body"], captured["headers"] = method, path, body, headers
        def getresponse(self):
            return Response()
        def close(self):
            return None
    monkeypatch.setenv("OPENAI_API_KEY", "SYNTHETIC-NEVER-FORWARDED")
    monkeypatch.setattr(providers.http.client, "HTTPConnection", Connection)
    config = providers.ProviderConfig("local_llama", "Llama-requested", local_base_url="http://127.0.0.1:8000")
    result = providers._local_transport(config, "safe", None)
    assert result["resolved_model"] == "Llama-3.1-8B-Instruct" and result["resolved_effort"] is None
    assert "Authorization" not in captured["headers"] and b"SYNTHETIC" not in captured["body"]
    assert captured["host"] == "127.0.0.1" and captured["path"] == "/v1/chat/completions"
    assert captured["read_limit"] <= config.max_output_bytes + 1
    assert "private" not in json.dumps(result)
    monkeypatch.setattr(Response, "status", 302)
    with pytest.raises(providers.ProviderTransportError, match="redirect"):
        providers._local_transport(config, "safe", None)


def test_safe_artifact_reads_reject_host_symlinks_fifos_and_parent_replacement(tmp_path):
    import os

    work = tmp_path / "work"
    work.mkdir()
    host = tmp_path / "benign-host-canary"
    host.write_text("HOST_BYTES_MUST_NOT_BE_READ")
    fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        (work / "answer.txt").symlink_to(host)
        with pytest.raises(providers.ProviderTransportError, match="unsafe"):
            providers._safe_read(fd, "answer.txt", 4096)
        with pytest.raises(OSError):
            providers._safe_write(fd, "answer.txt", b"changed")
        assert host.read_text() == "HOST_BYTES_MUST_NOT_BE_READ"
        (work / "answer.txt").unlink()
        os.mkfifo(work / "answer.txt")
        with pytest.raises(providers.ProviderTransportError, match="nonregular"):
            providers._safe_read(fd, "answer.txt", 4096)
        (work / "answer.txt").unlink()
        providers._safe_write(fd, "answer.txt", b"isolated")
        work.rename(tmp_path / "old-work")
        work.symlink_to(tmp_path)
        assert providers._safe_read(fd, "answer.txt", 4096) == b"isolated"
    finally:
        os.close(fd)


def test_missing_attestation_blocks_evaluation_without_transport_call(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(providers, "_codex_transport", lambda *args, **kwargs: calls.append(1))
    client = providers.RuntimeProvider(providers.ProviderConfig("codex_subscription", "gpt-6-luna"),
                                      providers.ProviderLedger(tmp_path / "calls.jsonl"), providers.ProviderPaths(tmp_path))
    reply = client.request("scientific proposal")
    assert reply.status == "NOT_RUN" and reply.blocker == "matching_no_tools_attestation_required"
    assert not calls and client.ledger._records()[-1]["model_request_state"] == "not_sent"


def test_canary_attestation_is_bound_to_actual_binary_config_and_transport(tmp_path, monkeypatch):
    binary = tmp_path / "native"
    binary.write_bytes(b"\x7fELF synthetic fixture")
    config = providers.ProviderConfig("codex_subscription", "gpt-6-luna", "high")
    client = providers.RuntimeProvider(config, providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                      providers.ProviderPaths(tmp_path, binary))
    calls = []
    def fake(config, paths, prompt, schema, **kwargs):
        calls.append(kwargs)
        result = {"final_text": '{"proposal":"ok"}', "tool_sha256": providers._file_sha(binary),
                  "callcap": dict(_BOUND)}
        if kwargs.get("attest_no_tools"):
            attestation = {"config_sha256": config.sha256, "tool_sha256": result["tool_sha256"],
                           "transport_source_sha256": providers._file_sha(providers.Path(providers.__file__)),
                           "no_tool_events": True, "canary_unchanged": True, "subscription_auth_confirmed": True}
            result.update(no_tools_attestation=attestation, attestation_sha256=providers._sha(providers._json(attestation)))
        return result
    monkeypatch.setattr(providers, "_codex_transport", fake)
    canary = client.request("ignored caller task", attest_no_tools=True)
    assert canary.ok and canary.attestation_sha256
    assert client.ledger._records()[0]["prompt_sha256"] != providers._sha("ignored caller task")
    assert client.request("actual proposal").ok
    # The canary explicitly carries the unchanged one-request allowance.
    assert calls == [{"attest_no_tools": True, "inference_cap": 1}, {}]
    binary.write_bytes(b"\x7fELF mutated fixture")
    assert client.request("after binary mutation").status == "NOT_RUN"
    assert len(calls) == 2


@pytest.mark.parametrize("mutation", ["none", "sentinel", "tool_event"])
def test_actual_canary_reader_rejects_mutation_and_tool_events_without_model_io(tmp_path, monkeypatch, mutation):
    binary = tmp_path / "native"
    binary.write_bytes(b"only-hashed-not-executed")
    monkeypatch.setattr(providers, "_cli_support", lambda *args, **kwargs: {"version": "codex-cli synthetic"})
    def process(argv, prompt, *, wall_s, max_bytes, cwd):
        if "login" in argv:
            return 0, b"Logged in using ChatGPT", b""
        assert b"/work/NO_TOOL_CANARY" in prompt and b"auth" not in prompt
        (cwd / "work" / "answer.txt").write_text('{"proposal":"CANARY_COMPLETE"}')
        if mutation == "sentinel":
            (cwd / "work" / "NO_TOOL_CANARY").write_text("changed")
        event = b'{"type":"turn.completed","usage":{"input_tokens":0,"cached_input_tokens":0,"output_tokens":0}}\n'
        if mutation == "tool_event":
            event = b'{"type":"item.completed","item":{"type":"command_execution"}}\n' + event
        return 0, event, b""
    wrapper, _ = _codex_doubles(tmp_path, monkeypatch, process)
    config = providers.ProviderConfig("codex_subscription", "gpt-6-luna")
    paths = providers.ProviderPaths(tmp_path, binary, callcap_run=wrapper)
    if mutation == "none":
        result = providers._codex_transport(config, paths, "ignored", None, attest_no_tools=True)
        assert result["no_tools_attestation"]["canary_unchanged"] is True
        assert result["no_tools_attestation"]["no_tool_events"] is True
    else:
        with pytest.raises(providers.ProviderTransportError, match="canary_changed|tool_event"):
            providers._codex_transport(config, paths, "ignored", None, attest_no_tools=True)


@pytest.mark.parametrize("item_kind", ["command_execution", "error", "PRIVATE_CANARY_TAG"])
@pytest.mark.parametrize("exposed_metadata", [False, True])
@pytest.mark.parametrize("error_message,error_class", [
    (None, "UNKNOWN_ERROR"),
    ("in-process app-server event stream lagged; dropped 12 events", "STREAM_EVENTS_DROPPED"),
    ("unsupported call: functions.exec_command", "UNSUPPORTED_COMMAND_TOOL_MESSAGE"),
    ("unsupported custom tool call: shell", "UNSUPPORTED_CUSTOM_COMMAND_TOOL_MESSAGE"),
])
def test_failed_canary_receipt_preserves_safe_protocol_metadata_only(
        tmp_path, monkeypatch, item_kind, exposed_metadata, error_message, error_class):
    binary = tmp_path / "native"
    binary.write_bytes(b"only-hashed-not-executed")
    monkeypatch.setattr(providers, "_cli_support", lambda *args, **kwargs: {"version": "codex-cli synthetic"})
    model_metadata = {"model": "gpt-6-astra", "reasoning_effort": "high"} if exposed_metadata else {}
    events = [
        {"type": "thread.started", **model_metadata},
        {"type": "item.completed", "item": {"type": item_kind, "message": error_message, "text": "PRIVATE_CANARY_TEXT",
                                               "arguments": {"auth": "PRIVATE_CANARY_AUTH"}}},
        {"type": "item.completed", "item": {"type": "reasoning", "text": "PRIVATE_CANARY_REASONING"}},
        {"type": "turn.completed", "usage": {"input_tokens": 7, "output_tokens": 3, "private": "PRIVATE_CANARY_USAGE"}},
    ]
    stdout = "\n".join(json.dumps(event) for event in events).encode()
    model_calls = []
    def process(argv, prompt, *, wall_s, max_bytes, cwd):
        if "login" in argv:
            return 0, b"Logged in using ChatGPT", b""
        model_calls.append(1)
        (cwd / "work" / "answer.txt").write_text('{"proposal":"PRIVATE_CANARY_FINAL"}')
        return 0, stdout, b""
    wrapper, _ = _codex_doubles(tmp_path, monkeypatch, process)
    client = providers.RuntimeProvider(providers.ProviderConfig("codex_subscription", "gpt-6-luna"),
                                      providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                      providers.ProviderPaths(tmp_path, binary, callcap_run=wrapper))
    reply = client.request("ignored", attest_no_tools=True)
    receipt = client.ledger._records()[-1]
    assert reply.status == "TRANSPORT_FAILED" and reply.final_text == ""
    assert reply.blocker == "unexpected_tool_event_in_proposal_only_session"
    expected_diagnostics = {"rejected_event_kind": "item.completed",
                            "rejected_item_kind": item_kind if item_kind != "PRIVATE_CANARY_TAG" else "UNKNOWN",
                            "stdout_sha256": providers._sha(stdout), "stdout_bytes": len(stdout),
                            # Safe protocol tags only, never event text.
                            "event_sequence": ["thread.started",
                                               "item.completed/" + (item_kind if item_kind != "PRIVATE_CANARY_TAG" else "UNKNOWN"),
                                               "item.completed/reasoning", "turn.completed"]}
    if item_kind == "error":
        expected_diagnostics["rejected_error"] = {
            "classification": error_class,
            "message_bytes": len(error_message.encode()) if error_message is not None else None,
            "message_sha256": providers._sha(error_message.encode()) if error_message is not None else None,
        }
    assert reply.failure_diagnostics == expected_diagnostics
    assert reply.usage == {"input_tokens": 7, "output_tokens": 3}
    assert reply.resolved_model == ("gpt-6-astra" if exposed_metadata else None)
    assert reply.resolved_effort == ("high" if exposed_metadata else None)
    assert receipt["actual_model_metadata_available"] is exposed_metadata
    assert receipt["no_tools_attestation"] is None and reply.attestation_sha256 is None
    assert receipt["proposal_only"] is True and receipt["production_acceptance"] is False
    assert "PRIVATE_CANARY" not in json.dumps(receipt)
    assert client.request("ordinary proposal").status == "NOT_RUN"
    assert model_calls == [1]


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6-astra", "gpt-6.1-sol", "gpt-6-sol", "gpt-5.6-sol",
                                   "Llama-3.1-8B-Instruct"])
def test_exact_audited_reported_models_remain_available(model):
    assert providers._reported_model(model) == model
    assert providers._reported_model(model + "/PRIVATE_CANARY") is None


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("model,effort,expected_model,expected_effort", [
    ("gpt-6-astra", "ultra", "gpt-6-astra", "ultra"),
    ("gpt-/home/private/PRIVATE_CANARY", "high", None, "high"),
    ("gpt-PRIVATE_CANARY_TOKEN", "PRIVATE_CANARY_EFFORT", None, None),
    ("gpt-6-luna", "high/PRIVATE_CANARY", "gpt-6-luna", None),
    ({"PRIVATE_CANARY": True}, ["PRIVATE_CANARY"], None, None),
])
def test_success_and_failure_receipts_redact_untrusted_model_metadata(
        tmp_path, monkeypatch, failed, model, effort, expected_model, expected_effort):
    binary = tmp_path / "native"
    binary.write_bytes(b"only-hashed-not-executed")
    monkeypatch.setattr(providers, "_cli_support", lambda *args, **kwargs: {"version": "codex-cli synthetic"})
    events = [{"type": "thread.started", "model": model, "reasoning_effort": effort}]
    if failed:
        events.append({"type": "item.completed", "item": {"type": "command_execution"}})
    events.append({"type": "turn.completed", "usage": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 3}})
    stdout = "\n".join(json.dumps(event) for event in events).encode()

    def process(argv, prompt, *, wall_s, max_bytes, cwd):
        if "login" in argv:
            return 0, b"Logged in using ChatGPT", b""
        (cwd / "work" / "answer.txt").write_text('{"proposal":"CANARY_COMPLETE"}')
        return 0, stdout, b""

    wrapper, _ = _codex_doubles(tmp_path, monkeypatch, process)
    client = providers.RuntimeProvider(providers.ProviderConfig("codex_subscription", "gpt-6-luna", "high"),
                                      providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                      providers.ProviderPaths(tmp_path, binary, callcap_run=wrapper))
    reply = client.request("ignored", attest_no_tools=True)
    receipt = client.ledger._records()[-1]
    assert reply.status == ("TRANSPORT_FAILED" if failed else "PROPOSAL_RETURNED")
    assert reply.resolved_model == expected_model and reply.resolved_effort == expected_effort
    assert reply.requested_model == "gpt-6-luna" and reply.requested_effort == "high"
    assert receipt["actual_model_metadata_available"] is (expected_model is not None)
    assert "PRIVATE_CANARY" not in json.dumps(receipt)
    assert receipt["proposal_only"] is True and receipt["production_acceptance"] is False
    if failed:
        assert reply.blocker == "unexpected_tool_event_in_proposal_only_session"
        assert receipt["no_tools_attestation"] is None
    else:
        assert receipt["no_tools_attestation"]["no_tool_events"] is True
        assert receipt["no_tools_attestation"]["canary_unchanged"] is True


_EXACT_ERROR_MESSAGES = [
    ("in-process app-server event stream lagged; dropped 123 events", "STREAM_EVENTS_DROPPED"),
    *[(prefix + name, classification)
      for prefix, classification in [("unsupported call: ", "UNSUPPORTED_COMMAND_TOOL_MESSAGE"),
                                     ("unsupported custom tool call: ", "UNSUPPORTED_CUSTOM_COMMAND_TOOL_MESSAGE")]
      for name in ["exec_command", "write_stdin", "shell", "shell_command", "functions.exec_command",
                   "functions.write_stdin", "functions.shell", "functions.shell_command"]],
]


@pytest.mark.parametrize("message,classification", _EXACT_ERROR_MESSAGES)
@pytest.mark.parametrize("mutation", ["exact", "newline", "suffix", "prefix"])
def test_rejected_error_diagnostics_match_only_exact_templates(message, classification, mutation):
    actual = {"exact": message, "newline": message + "\n", "suffix": message + " PRIVATE_CANARY",
              "prefix": "PRIVATE_CANARY " + message}[mutation]
    event = {"type": "item.completed", "item": {"type": "error", "message": actual}}
    result = providers._codex_failure_metadata(json.dumps(event).encode(), event)
    diagnostic = result["failure_diagnostics"]["rejected_error"]
    assert diagnostic == {"classification": classification if mutation == "exact" else "UNKNOWN_ERROR",
                          "message_bytes": len(actual.encode()), "message_sha256": providers._sha(actual.encode())}
    assert "PRIVATE_CANARY" not in json.dumps(result)
    assert "no_tools_attestation" not in result


@pytest.mark.parametrize("message", [None, 1, ["PRIVATE_CANARY"], {"message": "PRIVATE_CANARY"},
                                     "unsupported call: functions.PRIVATE_CANARY", "unsupported call: exec_command_extra",
                                     "in-process app-server event stream lagged; dropped 123456789012345678901 events"])
def test_unknown_error_messages_remain_redacted(message):
    diagnostic = providers._rejected_error_metadata(message)
    assert diagnostic["classification"] == "UNKNOWN_ERROR"
    assert "PRIVATE_CANARY" not in json.dumps(diagnostic)
    assert diagnostic["message_bytes"] == (len(message.encode()) if type(message) is str else None)


def _disabled_host_notice():
    return {"type": "item.completed", "item": {"id": "item_0", "type": "error", "message": (
        "Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; "
        "enable `features.code_mode_host` and install `codex-code-mode-host`."
    )}}


def _completed():
    return {"type": "turn.completed", "usage": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}}


def _notice_client(tmp_path, monkeypatch, events, *, final='{"proposal":"CANARY_COMPLETE"}',
                   change_canary=False, binary_hash=None, notice_reviewed=True, config=None, **run_options):
    """Exercise actual preflight/parser/attestation with zero subprocess/model I/O.

    ``notice_reviewed`` simulates a completed notice-source review of the
    reviewed binary; False explicitly removes that review for a negative control.
    """
    binary = tmp_path / "native"
    binary.write_bytes(b"fixture only; never executed")
    real_file_sha = providers._file_sha
    monkeypatch.setattr(providers, "_file_sha", lambda path: (
        binary_hash or providers._REVIEWED_CLI_BINARY_SHA256) if path == binary else real_file_sha(path))
    if notice_reviewed:
        monkeypatch.setattr(providers, "_NOTICE_REVIEWED_CLI_BINARY_SHA256S",
                            frozenset({providers._REVIEWED_CLI_BINARY_SHA256}))
    else:
        monkeypatch.setattr(providers, "_NOTICE_REVIEWED_CLI_BINARY_SHA256S", frozenset())
    calls = []
    def process(argv, prompt, *, wall_s, max_bytes, cwd):
        if "--version" in argv:
            return 0, (providers._REVIEWED_CLI_VERSION + "\n").encode(), b""
        if "--help" in argv:
            return 0, " ".join(providers._REQUIRED_CLI_FLAGS).encode(), b""
        if "features" in argv:
            rows = [name + " stable false" for name in providers._DISABLED_TOOL_FEATURES]
            return 0, ("\n".join(rows) + "\nunified_exec stable true").encode(), b""
        if "login" in argv:
            return 0, b"Logged in using ChatGPT", b""
        calls.append(argv)
        (cwd / "work" / "answer.txt").write_text(final)
        if change_canary:
            (cwd / "work" / "NO_TOOL_CANARY").write_text("changed")
        lines = [event if isinstance(event, str) else json.dumps(event) for event in events]
        return 0, "\n".join(lines).encode(), b""
    wrapper, double = _codex_doubles(tmp_path, monkeypatch, process, **run_options)
    client = providers.RuntimeProvider(
        config or providers.ProviderConfig("codex_subscription", "gpt-6-luna", "high"),
        providers.ProviderLedger(tmp_path / "calls.jsonl"), providers.ProviderPaths(tmp_path, binary, callcap_run=wrapper))
    client._callcap_double = double
    return client, calls


def test_exact_pinned_operational_notice_requires_full_success_and_records_digest(tmp_path, monkeypatch):
    # Pinned JSONL maps completed agent messages/reasoning to text items. Plan
    # updates use todo_list (a tool), not an item of type "plan".
    events = [{"type": "thread.started", "thread_id": "synthetic"}, _disabled_host_notice(),
              {"type": "turn.started"},
              {"type": "item.completed", "item": {"id": "item_1", "type": "reasoning", "text": "PRIVATE_CANARY"}},
              {"type": "item.completed", "item": {"id": "item_2", "type": "agent_message",
                                                  "text": '{"proposal":"CANARY_COMPLETE"}'}},
              {"type": "turn.completed", "usage": {"input_tokens": 3, "cached_input_tokens": 0, "output_tokens": 2}}]
    client, calls = _notice_client(tmp_path, monkeypatch, events)
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.ok and len(calls) == 1
    receipt = client.ledger._records()[-1]
    notice = {"classification": "CODE_MODE_HOST_DISABLED_FAIL_CLOSED", "message_bytes": 157,
              "message_sha256": "098e801ebc95c9c7312a945849442846324dcf639365a297313248993822711b"}
    assert receipt["operational_notices"] == [notice]
    assert receipt["no_tools_attestation"]["operational_notices"] == [notice]
    assert receipt["no_tools_attestation"]["canary_unchanged"] is True
    assert receipt["no_tools_attestation"]["no_tool_events"] is True
    assert reply.resolved_model is None and reply.resolved_effort is None
    assert receipt["production_acceptance"] is False
    assert "PRIVATE_CANARY" not in json.dumps(receipt)
    assert providers._sha(_disabled_host_notice()["item"]["message"]) == notice["message_sha256"]
    assert len(_disabled_host_notice()["item"]["message"].encode()) == notice["message_bytes"]


@pytest.mark.parametrize("mutation", ["binary", "preflight_binary", "version", "profile", "missing_feature",
                                     "extra_feature", "engine", "flags", "overrides", "extra_support",
                                     "event_type", "extra_event", "item_type", "item_id", "extra_item",
                                     "prefix", "suffix", "one_character"])
def test_operational_notice_rejects_every_pin_receipt_or_message_mutation(tmp_path, monkeypatch, mutation):
    client, _ = _notice_client(tmp_path, monkeypatch, [_disabled_host_notice(), _completed()])
    assert client.request("ignored", attest_no_tools=True).ok
    support = deepcopy(client.ledger._records()[-1]["cli_support"])
    event = _disabled_host_notice()
    binary_hash = preflight_hash = providers._REVIEWED_CLI_BINARY_SHA256
    if mutation == "binary":
        binary_hash = "0" * 64
    elif mutation == "preflight_binary":
        preflight_hash = "0" * 64
    elif mutation == "version":
        support["version"] = "codex-cli 0.165.1"
    elif mutation == "profile":
        support["compatibility_profile"] += "_mutated"
    elif mutation == "missing_feature":
        support["disabled_features"].remove("code_mode_host")
    elif mutation == "extra_feature":
        support["disabled_features"].append("unified_exec")
    elif mutation == "engine":
        support["observed_engine"]["unified_exec"]["tool_exposure_disabled_by_this_receipt"] = True
    elif mutation == "flags":
        support["supported_flags"].remove("--sandbox")
    elif mutation == "overrides":
        support["overrides_sha256"] = "0" * 64
    elif mutation == "extra_support":
        support["unreviewed"] = True
    elif mutation == "event_type":
        event["type"] = "error"
    elif mutation == "extra_event":
        event["unreviewed"] = True
    elif mutation == "item_type":
        event["item"]["type"] = "command_execution"
    elif mutation == "item_id":
        event["item"]["id"] = "PRIVATE_CANARY"
    elif mutation == "extra_item":
        event["item"]["arguments"] = {"command": "PRIVATE_CANARY"}
    elif mutation == "prefix":
        event["item"]["message"] = "PRIVATE_CANARY " + event["item"]["message"]
    elif mutation == "suffix":
        event["item"]["message"] += " PRIVATE_CANARY"
    elif mutation == "one_character":
        event["item"]["message"] = event["item"]["message"].replace("disabled", "Disabled")
    assert not providers._reviewed_operational_notice(event, client.config, support, binary_hash, preflight_hash)


@pytest.mark.parametrize("tail,blocker", [
    ([], "completed_turn_receipt_missing"),
    ([_disabled_host_notice(), _completed()], "duplicate_or_late_operational_notice"),
    ([{"type": "error", "message": _disabled_host_notice()["item"]["message"]}], "codex_error_event"),
    ([{"type": "turn.failed", "error": {"message": "PRIVATE_CANARY"}}], "codex_error_event"),
    ([{"type": "model.rerouted"}], "unknown_codex_event"),
    ([{"type": "PRIVATE_CANARY"}], "unknown_codex_event"),
    ([{"type": {"PRIVATE_CANARY": True}}], "unknown_codex_event"),
    (["PRIVATE_CANARY"], "malformed_codex_event"),
    (['{"type":"error","type":"turn.completed"}'], "malformed_codex_event"),
    (['{"type":"item.completed","item":{"type":"command_execution","type":"agent_message"}}'],
     "malformed_codex_event"),
    ([{"type": "turn.completed"}], "malformed_codex_completion_receipt"),
    ([{"type": "turn.completed", "usage": {}, "error": "PRIVATE_CANARY"}], "malformed_codex_completion_receipt"),
    ([{"type": "turn.completed", "usage": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": -1}}],
     "malformed_codex_completion_receipt"),
    (['{"type":"turn.completed","usage":{"input_tokens":0,"cached_input_tokens":0,"output_tokens":NaN}}'],
     "malformed_codex_event"),
    ([_completed(), _disabled_host_notice()], "after_turn_completed"),
    ([_completed(), _completed()], "after_turn_completed"),
])
def test_notice_never_masks_protocol_failure_or_missing_completion(tmp_path, monkeypatch, tail, blocker):
    client, calls = _notice_client(tmp_path, monkeypatch, [_disabled_host_notice(), *tail])
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.status == "TRANSPORT_FAILED" and blocker in reply.blocker
    assert len(calls) == 1 and not reply.attestation_sha256
    receipt = client.ledger._records()[-1]
    assert receipt["no_tools_attestation"] is None and receipt["operational_notices"] == []
    assert "PRIVATE_CANARY" not in json.dumps(receipt)


@pytest.mark.parametrize("kind", ["item.started", "item.updated", "item.completed"])
@pytest.mark.parametrize("item_type", ["command_execution", "mcp_tool_call", "web_search", "collab_tool_call",
                                      "file_change", "todo_list", "plan", "PRIVATE_CANARY"])
def test_notice_never_masks_any_tool_lifecycle(tmp_path, monkeypatch, kind, item_type):
    events = [_disabled_host_notice(), {"type": kind, "item": {"id": "item_1", "type": item_type}},
              _completed()]
    client, _ = _notice_client(tmp_path, monkeypatch, events)
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "unexpected_tool_event_in_proposal_only_session"
    assert client.ledger._records()[-1]["no_tools_attestation"] is None


@pytest.mark.parametrize("final,change_canary,binary_hash", [
    ("PRIVATE_CANARY", False, None), ('{"proposal":123}', False, None),
    ('{"proposal":"CANARY_COMPLETE","extra":true}', False, None),
    ('{"proposal":"bad","proposal":"CANARY_COMPLETE"}', False, None),
    ('{"proposal":"CANARY_COMPLETE","extra":NaN}', False, None),
    ('{"proposal":"CANARY_COMPLETE"}', True, None),
    ('{"proposal":"CANARY_COMPLETE"}', False, "0" * 64),
])
def test_notice_does_not_bypass_final_canary_or_binary_checks(tmp_path, monkeypatch, final, change_canary, binary_hash):
    client, _ = _notice_client(tmp_path, monkeypatch, [_disabled_host_notice(), _completed()],
                               final=final, change_canary=change_canary, binary_hash=binary_hash)
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.status == "TRANSPORT_FAILED" and not reply.attestation_sha256
    receipt = client.ledger._records()[-1]
    assert receipt["no_tools_attestation"] is None and reply.final_text == ""
    assert "PRIVATE_CANARY" not in json.dumps(receipt)


# Local token preflight and server error bodies. Transport doubles
# only; no tokenizer download, server, model or network call is made.

_VLLM_CONTEXT_400 = {
    "object": "error", "type": "BadRequestError", "param": "input_tokens", "code": 400,
    "message": ("This model's maximum context length is 16384 tokens. However, you requested 2048 output "
                "tokens and your prompt contains at least 14337 input tokens, for a total of at least 16385 "
                "tokens. Please reduce the length of the input prompt or the number of requested output tokens. "
                "(parameter=input_tokens, value=14337)")}


def _local_config(**overrides):
    values = {"local_base_url": "http://127.0.0.1:8000", "max_output_tokens": 50}
    values.update(overrides)
    return providers.ProviderConfig("local_llama", "Llama-3.1-8B-Instruct", **values)


def _counter(tokens, seen=None):
    def count(messages):
        if seen is not None:
            seen.append(messages)
        return tokens
    return providers.LocalTokenCounter(count, "unit_test_double", True, "0" * 64)


def _connection_double(responses, posts):
    class Connection:
        sock = None

        def __init__(self, host, port, timeout):
            posts.append(("connect", host, port))

        def connect(self):
            return None

        def request(self, method, path, body, headers):
            posts.append(("POST", path, body))

        def getresponse(self):
            return responses.pop(0)

        def close(self):
            return None
    return Connection


def _response(status, body):
    class Response:
        sent = False

        def read1(self, size):
            if self.sent:
                return b""
            self.sent = True
            return body[:size]
    response = Response()
    response.status = status
    return response


def test_token_preflight_refuses_oversized_prompt_without_post_or_reservation(tmp_path, monkeypatch):
    posts, seen = [], []
    monkeypatch.setattr(providers.http.client, "HTTPConnection", _connection_double([], posts))
    monkeypatch.setattr(providers, "_load_local_tokenizer", lambda path: (_counter(51, seen), ""))
    client = providers.RuntimeProvider(_local_config(max_model_len=100), providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                       providers.ProviderPaths(tmp_path, local_tokenizer=tmp_path))
    with pytest.raises(providers.ProviderTokenOverflow) as caught:
        client.request("a prompt counted as too long", output_schema={"type": "object"})
    assert isinstance(caught.value, providers.ProviderLimit)
    assert str(caught.value).startswith("NOT_DISPATCHED_TOKEN_OVERFLOW")
    assert posts == []
    # Exactly the messages the transport would have POSTed were counted.
    assert seen == [providers._local_messages("a prompt counted as too long")]
    rows = client.ledger._records()
    assert [row["kind"] for row in rows] == ["preflight"]
    assert rows[0]["blocker"] == "NOT_DISPATCHED_TOKEN_OVERFLOW" and rows[0]["status"] == "NOT_RUN"
    assert rows[0]["prompt_tokens"] == 51 and rows[0]["token_window"] == 50 and rows[0]["max_model_len"] == 100
    assert rows[0]["model_request_state"] == "not_sent" and rows[0]["token_preflight"] == "OVERFLOW"
    assert client.ledger.totals()["attempts"] == 0
    from autoeif.failure_taxonomy import classify_provider_exception
    assert classify_provider_exception(caught.value) == {
        "failure_category": "NOT_DISPATCHED_CAP", "failure_stage": "dispatch",
        "failure_detail_code": "NOT_DISPATCHED_TOKEN_OVERFLOW"}


@pytest.mark.parametrize("tokens,tokenizer,expected", [
    (50, True, "PASS"), (None, True, "UNAVAILABLE"), (None, False, "UNAVAILABLE")])
def test_token_preflight_pass_or_unavailable_still_dispatches_and_records(tmp_path, monkeypatch, tokens, tokenizer, expected):
    posted = []
    monkeypatch.setattr(providers, "_local_transport", lambda config, prompt, schema: posted.append(prompt) or {
        "final_text": "{}", "usage": {}, "resolved_model": None, "tool_sha256": "local-double"})
    monkeypatch.setattr(providers, "_load_local_tokenizer", lambda path: (
        (_counter(tokens), "") if tokens is not None else (None, "no importable tokenizer library")))
    client = providers.RuntimeProvider(_local_config(max_model_len=100), providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                       providers.ProviderPaths(tmp_path, local_tokenizer=tmp_path if tokenizer else None))
    reply = client.request("fits")
    assert reply.ok and posted == ["fits"]
    attempt = client.ledger._records()[0]
    assert attempt["kind"] == "attempt" and attempt["token_preflight"] == expected
    assert attempt["prompt_tokens"] == tokens and attempt["token_window"] == 50


def test_token_preflight_not_configured_never_loads_a_tokenizer(tmp_path, monkeypatch):
    def forbidden(path):
        raise AssertionError("preflight loaded a tokenizer without max_model_len")
    monkeypatch.setattr(providers, "_load_local_tokenizer", forbidden)
    monkeypatch.setattr(providers, "_local_transport", lambda config, prompt, schema: {"final_text": "{}"})
    client = providers.RuntimeProvider(_local_config(), providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                       providers.ProviderPaths(tmp_path, local_tokenizer=tmp_path))
    assert client.request("fits").ok
    assert client.ledger._records()[0]["token_preflight"] == "NOT_CONFIGURED"


def test_max_model_len_validation_keeps_existing_config_hashes():
    from dataclasses import asdict
    for config in (providers.ProviderConfig("codex_subscription", "gpt-6-luna", "high"), _local_config()):
        # Optional fields are hashed only when set.
        later = ("max_model_len", "api_base_url", "api_key_env", "api_key_file", "temperature", "seed",
                 "omit_temperature", "structured_output", "reasoning_effort", "allow_large_output",
                 "explicit_byte_limits")
        base_fields = {key: value for key, value in asdict(config).items() if key not in later}
        assert config.sha256 == providers._sha(providers._json(base_fields))
    configured = _local_config(max_model_len=16384)
    configured.validate()
    assert configured.sha256 != _local_config().sha256
    with pytest.raises(providers.ProviderNotRun, match="local_llama"):
        providers.ProviderConfig("codex_subscription", "gpt-6-luna", max_model_len=16384).validate()
    for bad in (50, 1, True, "16384"):
        with pytest.raises(providers.ProviderLimit, match="max_model_len"):
            _local_config(max_model_len=bad).validate()


def test_local_tokenizer_loader_reads_disk_only_and_reports_unavailable(tmp_path):
    counter, reason = providers._load_local_tokenizer(tmp_path / "missing-tokenizer")
    assert counter is None and "does not exist" in reason
    empty = tmp_path / "empty-tokenizer"
    empty.mkdir()
    counter, reason = providers._load_local_tokenizer(empty)
    assert counter is None and reason
    preflight = providers.local_token_preflight(_local_config(max_model_len=100), providers.ProviderPaths(tmp_path), "x")
    assert preflight["token_preflight"] == "UNAVAILABLE" and preflight["prompt_tokens"] is None


@pytest.mark.parametrize("nested", [False, True])
def test_local_http_400_body_is_parsed_into_failure_diagnostics(tmp_path, monkeypatch, nested):
    from autoeif.failure_taxonomy import classify_provider_reply
    body = json.dumps({"error": _VLLM_CONTEXT_400} if nested else _VLLM_CONTEXT_400).encode()
    posts = []
    monkeypatch.setattr(providers.http.client, "HTTPConnection",
                        _connection_double([_response(400, body), _response(400, body)], posts))
    config = _local_config()
    with pytest.raises(providers.ProviderTransportError, match="^local_http_400$") as caught:
        providers._local_transport(config, "safe", None)
    diagnostics = caught.value.safe_metadata["failure_diagnostics"]
    assert diagnostics["http_status"] == 400 and diagnostics["body_json"] is True
    assert diagnostics["body_sha256"] == providers._sha(body) and diagnostics["body_bytes"] == len(body)
    assert diagnostics["error_type"] == "BadRequestError" and diagnostics["error_param"] == "input_tokens"
    assert diagnostics["error_code"] == 400 and "maximum context length" in diagnostics["error_message"]
    assert diagnostics["classification"] == "CONTEXT_LENGTH_EXCEEDED"
    assert (diagnostics["context_limit_tokens"], diagnostics["prompt_tokens"],
            diagnostics["requested_output_tokens"]) == (16384, 14337, 2048)
    client = providers.RuntimeProvider(config, providers.ProviderLedger(tmp_path / "calls.jsonl"), providers.ProviderPaths(tmp_path))
    reply = client.request("safe")
    # The status label is unchanged; the response body is retained in the diagnostics.
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "local_http_400"
    assert reply.failure_diagnostics["error_param"] == "input_tokens"
    assert client.ledger._records()[-1]["failure_diagnostics"]["classification"] == "CONTEXT_LENGTH_EXCEEDED"
    assert classify_provider_reply(reply) == {"failure_category": "INFRA_SERVER_REJECT", "failure_stage": "transport",
                                              "failure_detail_code": "LOCAL_HTTP_400_CONTEXT_LENGTH_EXCEEDED"}


def test_local_non_json_error_body_and_length_finish_are_classified(tmp_path, monkeypatch):
    from autoeif.failure_taxonomy import classify_provider_reply
    finished = json.dumps({"choices": [{"finish_reason": "length", "message": {"content": "{"}}],
                           "usage": {"prompt_tokens": 5, "completion_tokens": 50}}).encode()
    posts = []
    monkeypatch.setattr(providers.http.client, "HTTPConnection", _connection_double(
        [_response(502, b"<html>bad gateway</html>"), _response(200, finished)], posts))
    client = providers.RuntimeProvider(_local_config(), providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                       providers.ProviderPaths(tmp_path))
    gateway = client.request("safe")
    assert gateway.blocker == "local_http_502" and gateway.failure_diagnostics["body_json"] is False
    assert classify_provider_reply(gateway)["failure_detail_code"] == "LOCAL_HTTP_502"
    truncated = client.request("safe")
    assert truncated.blocker == "local_reply_incomplete_or_tool_call"
    assert truncated.failure_diagnostics["finish_reason"] == "length"
    assert classify_provider_reply(truncated)["failure_category"] == "INFRA_OUTPUT_LIMIT"
    assert truncated.partial_text == "{"
    assert truncated.partial_text_sha256 == hashlib.sha256(b"{").hexdigest()
    assert not truncated.ok and not truncated.final_text
    assert truncated.usage == {"prompt_tokens": 5, "completion_tokens": 50}
    receipt = client.ledger.records()[-1]
    assert receipt["partial_text"] == "{" and receipt["reply_bytes"] == 1
    assert receipt["model_request_state"] == "sent"


@pytest.mark.parametrize("model,audited", [
    ("Llama-3.1-8B-Instruct", True), ("Llama-3.1-70B-Instruct", False),
    ("owner/Llama-custom-checkpoint", False), ("server-alias-v2", False),
    (None, False), ("bad\nidentity", False), ("x" * 129, False),
])
def test_local_server_identity_is_reported_independently_of_audited_list(tmp_path, monkeypatch, model, audited):
    body = json.dumps({"model": model, "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}).encode()
    posts = []
    monkeypatch.setattr(providers.http.client, "HTTPConnection", _connection_double([_response(200, body)], posts))
    client = providers.RuntimeProvider(_local_config(), providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                       providers.ProviderPaths(tmp_path))
    reply = client.request("safe")
    expected = model if model in ("Llama-3.1-8B-Instruct", "Llama-3.1-70B-Instruct",
                                  "owner/Llama-custom-checkpoint", "server-alias-v2") else None
    assert reply.ok and reply.resolved_model == expected
    assert reply.resolved_model_audited is audited
    receipt = client.ledger.records()[-1]
    assert receipt["resolved_model"] == expected and receipt["resolved_model_audited"] is audited
    assert receipt["actual_model_metadata_available"] is (expected is not None)
    assert receipt["resolved_model_source"] == "local_response_model"
    assert len([post for post in posts if post[0] == "POST"]) == 1
    # Subscription metadata keeps the existing exact audited-list boundary.
    if not audited:
        assert providers._reported_model(model) is None


@pytest.mark.parametrize("budget", ["attempts", "bytes"])
def test_retry_limit_retains_failed_reply_without_another_counted_call(tmp_path, monkeypatch, budget):
    body = json.dumps({"model": "Llama-3.1-70B-Instruct", "choices": [
        {"finish_reason": "length", "message": {"content": '{"candidate":'}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 50}}).encode()
    posts = []
    monkeypatch.setattr(providers.http.client, "HTTPConnection", _connection_double([_response(200, body)], posts))
    config = _local_config(max_calls=1 if budget == "attempts" else 3, max_retries=2,
                           max_output_bytes=1024, max_total_output_bytes=1024 if budget == "bytes" else 4096)
    client = providers.RuntimeProvider(config, providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                       providers.ProviderPaths(tmp_path))
    with pytest.raises(providers.ProviderLimit, match="cap") as caught:
        client.request("safe")
    reply = caught.value.last_reply
    assert reply.status == "TRANSPORT_FAILED" and not reply.ok and not reply.final_text
    assert reply.blocker == "local_reply_incomplete_or_tool_call"
    assert reply.partial_text == '{"candidate":'
    assert reply.partial_text_sha256 == hashlib.sha256(reply.partial_text.encode()).hexdigest()
    assert reply.resolved_model == "Llama-3.1-70B-Instruct" and not reply.resolved_model_audited
    assert reply.retry_blocker == str(caught.value)
    rows = client.ledger.records()
    assert [row["kind"] for row in rows] == ["attempt", "receipt", "retry_limit"]
    assert rows[1]["partial_text"] == rows[2]["last_reply"]["partial_text"] == reply.partial_text
    assert rows[1]["request_id"] == rows[2]["request_id"] == reply.request_id
    assert client.ledger.totals() == {
        "attempts": 1, "inference_units": 1,
        "reply_bytes": len(reply.partial_text.encode()),
    }
    with pytest.raises(providers.ProviderLimit) as again:
        client.request("later")
    assert again.value.last_reply is None  # never reuse an earlier request's reply
    assert client.ledger.records() == rows
    assert len([post for post in posts if post[0] == "POST"]) == 1


# Subscription CLIs under the enforceable call cap (tools/callcap).
# Transport and wrapper doubles only: no CLI, proxy, credential read or model call.

_CLAUDE_HELP = ("Usage: claude [options] [command] [prompt]\n  -p, --print  print and exit\n"
                + "\n".join("  " + flag + " <value>" for flag in providers._REQUIRED_CLAUDE_FLAGS[1:])).encode()
_SMOKE_SCHEMA = {"type": "object", "properties": {"proposal": {"type": "string", "maxLength": 64}},
                 "required": ["proposal"], "additionalProperties": False}
_CLAUDE_OTHER_PATHS = [r"api.anthropic.com=^/api/claude_code_penguin_mode(\?|$)",
                       r"api.anthropic.com=^/api/claude_cli/bootstrap(\?|$)",
                       r"api.anthropic.com=^/api/oauth/profile(\?|$)",
                       r"platform.claude.com=^/v1/oauth/token(\?|$)"]


def _claude_env(tmp_path, monkeypatch):
    """Synthetic account HOME, credentials fixture and native binary; nothing is executed."""
    home = tmp_path / "account"
    (home / ".claude").mkdir(parents=True)
    credential = home / ".claude" / ".credentials.json"
    credential.write_text('{"fake_unit_fixture":true}')
    binary = tmp_path / "claude-native"
    binary.write_bytes(b"\x7fELF synthetic claude fixture; never executed")
    binary.chmod(0o700)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(providers, "_REVIEWED_CLAUDE_BINARY_SHA256", hashlib.sha256(binary.read_bytes()).hexdigest())
    monkeypatch.setattr(providers, "claude_sandbox_argv", lambda paths, scratch, command, **kwargs: command)
    return binary, credential


def _claude_result_json(**overrides):
    # Shape of Claude Code 2.1.285 `--output-format json` results.
    value = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "result": '{"proposal":"4"}',
             "duration_ms": 1200, "duration_api_ms": 900, "total_cost_usd": 0.0123, "stop_reason": "end_turn",
             "terminal_reason": "completed", "session_id": "00000000-0000-0000-0000-000000000000",
             "permission_denials": [],
             "usage": {"input_tokens": 11, "output_tokens": 7, "cache_creation_input_tokens": 0,
                       "cache_read_input_tokens": 2, "output_tokens_details": {"thinking_tokens": 5},
                       "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0}},
             "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 11, "outputTokens": 7}},
             "subagent_stats": {"spawned": 0}}
    value.update(overrides)
    return value


def _claude_responder(argv, prompt, cwd):
    if b"/work/NO_TOOL_CANARY" in prompt:
        return _claude_result_json(result='{"proposal":"CANARY_COMPLETE"}')
    return _claude_result_json(result='<think>PRIVATE_CANARY</think>{"proposal":"4"}',
                               structured_output={"proposal": "4", "reasoning": "PRIVATE_CANARY"})


def _claude_inner(result, calls=None, *, code=0):
    def inner(argv, prompt, *, wall_s, max_bytes, cwd):
        if "--version" in argv:
            return 0, b"2.1.285 (Claude Code)\n", b""
        if "--help" in argv:
            return 0, _CLAUDE_HELP, b""
        if calls is not None:
            calls.append({"argv": list(argv), "stdin": prompt})
        payload = result(argv, prompt, cwd) if callable(result) else result
        return code, json.dumps(payload).encode(), b""
    return inner


def _claude_client(tmp_path, monkeypatch, result=_claude_responder, *, config=None, code=0, write=True, **run_options):
    binary, credential = _claude_env(tmp_path, monkeypatch)
    wrapper = _fake_callcap(tmp_path, monkeypatch)
    calls = []
    double = _callcap_double(wrapper, _claude_inner(result, calls, code=code), write=write, **run_options)
    monkeypatch.setattr(providers, "_bounded_process", double)
    paths = providers.ProviderPaths(tmp_path, native_claude_binary=binary, claude_credentials_file=credential,
                                    callcap_run=wrapper)
    client = providers.RuntimeProvider(
        config or providers.ProviderConfig("claude_subscription", "claude-sonnet-5-5", "high"),
        providers.ProviderLedger(tmp_path / "calls.jsonl"), paths)
    return client, double, calls, credential, wrapper


def test_claude_subscription_config_is_audited_and_api_free():
    providers.ProviderConfig("claude_subscription", "claude-sonnet-5-5", "high").validate()
    providers.ProviderConfig("claude_subscription", "claude-opus-5-5", None).validate()
    for model in ("sonnet", "claude-sonnet-5-5-20261001", "claude-haiku-4-5", "gpt-6-luna"):
        with pytest.raises(providers.ProviderNotRun, match="supported Claude model"):
            providers.ProviderConfig("claude_subscription", model, "high").validate()
    with pytest.raises(providers.ProviderNotRun, match="Claude effort"):
        providers.ProviderConfig("claude_subscription", "claude-sonnet-5-5", "ultra").validate()
    with pytest.raises(providers.ProviderNotRun, match="custom API endpoint"):
        providers.ProviderConfig("claude_subscription", "claude-sonnet-5-5",
                                 local_base_url="http://127.0.0.1:8000").validate()
    with pytest.raises(providers.ProviderNotRun, match="max_model_len"):
        providers.ProviderConfig("claude_subscription", "claude-sonnet-5-5", max_model_len=16384).validate()
    assert providers._reported_model("claude-sonnet-5-5") == "claude-sonnet-5-5"
    assert providers._reported_model("claude-opus-5-5") == "claude-opus-5-5"
    assert providers._reported_model("claude-sonnet-5-5-20261001") is None
    assert providers._BILLING_ROUTES["claude_subscription"] == "subscription_oauth_no_api_key"


def test_claude_headless_argv_is_proposal_only_and_keeps_the_prompt_out_of_argv():
    config = providers.ProviderConfig("claude_subscription", "claude-opus-5-5", "max")
    command = providers._claude_command(config, _SMOKE_SCHEMA)
    assert command[:4] == ["/runtime/claude", "-p", "--model", "claude-opus-5-5"]
    assert command[command.index("--effort") + 1] == "max"
    assert command[command.index("--output-format") + 1] == "json"
    assert command[command.index("--tools") + 1] == "" and command[command.index("--setting-sources") + 1] == ""
    for flag in ("--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in command
    assert command[command.index("--system-prompt") + 1] == providers._LOCAL_SYSTEM_MESSAGE
    assert command[command.index("--json-schema") + 1] == providers._json(_SMOKE_SCHEMA)
    assert not set(command) & set(providers._FORBIDDEN_CLAUDE_FLAGS)
    assert {"--bare", "--fallback-model"} <= set(providers._FORBIDDEN_CLAUDE_FLAGS)
    plain = providers._claude_command(providers.ProviderConfig("claude_subscription", "claude-sonnet-5-5"), None)
    assert "--effort" not in plain and "--json-schema" not in plain
    record = providers._invocation_record(command, {"HOME": "/unit", "DISABLE_TELEMETRY": "1"})
    assert record["argv"][record["argv"].index("--system-prompt") + 1] == \
        "sha256:" + providers._sha(providers._LOCAL_SYSTEM_MESSAGE)
    assert record["argv"][record["argv"].index("--json-schema") + 1] == "sha256:" + providers._sha(providers._json(_SMOKE_SCHEMA))
    assert record["prompt_channel"] == "stdin" and record["environment_names"] == ["DISABLE_TELEMETRY", "HOME"]
    assert record["argv_sha256"] == providers._sha(providers._json(command))


def test_claude_json_result_parsing_usage_model_cost_and_reasoning_stripping():
    value = _claude_result_json(result='<think>PRIVATE_CANARY</think>{"proposal":"4","analysis":"PRIVATE_CANARY"}')
    parsed = providers._claude_result(json.dumps(value).encode(), 0, schema_requested=False)
    assert parsed["final_text"] == '{"proposal":"4"}'
    assert parsed["cli_resolved_model"] == "claude-sonnet-5-5" and parsed["reported_cost_usd"] == 0.0123
    assert parsed["usage"] == {"input_tokens": 11, "output_tokens": 7, "cache_creation_input_tokens": 0,
                               "cache_read_input_tokens": 2, "thinking_tokens": 5}
    diagnostics = parsed["cli_result"]
    assert diagnostics["num_turns"] == 1 and diagnostics["duration_api_ms"] == 900 and diagnostics["duration_ms"] == 1200
    assert diagnostics["stop_reason"] == "end_turn" and diagnostics["api_retry_events"] is None
    assert diagnostics["result_sha256"] == providers._sha(value["result"]) and "PRIVATE_CANARY" not in json.dumps(diagnostics)
    structured = _claude_result_json(structured_output={"proposal": "4", "reasoning_content": "PRIVATE_CANARY"})
    assert providers._claude_result(json.dumps(structured).encode(), 0, schema_requested=True)["final_text"] == \
        '{"proposal":"4"}'
    # Model ids: exactly one audited id resolves; unaudited or several stay unknown.
    for usage, expected in (({"claude-sonnet-5-5-20261001": {}}, ["UNAUDITED_MODEL"]),
                            ({"claude-sonnet-5-5": {}, "claude-haiku-4-5": {}}, ["UNAUDITED_MODEL", "claude-sonnet-5-5"])):
        parsed = providers._claude_result(json.dumps(_claude_result_json(modelUsage=usage)).encode(), 0,
                                          schema_requested=False)
        assert parsed["cli_resolved_model"] is None and parsed["cli_result"]["model_usage_models"] == expected
    verbose = [{"type": "system", "subtype": "init"}, {"type": "system", "subtype": "api_retry"}, _claude_result_json()]
    assert providers._claude_result(json.dumps(verbose).encode(), 0,
                                    schema_requested=False)["cli_result"]["api_retry_events"] == 1
    with pytest.raises(providers.ProviderTransportError, match="unclosed_private_reasoning_channel"):
        providers._claude_result(json.dumps(_claude_result_json(result="<think>PRIVATE_CANARY")).encode(), 0,
                                 schema_requested=False)


_OBSERVED_CLAUDE_ERROR = {  # an offline dry-run result of 2.1.285 (identifiers replaced)
    "duration_api_ms": 0, "stop_reason": "stop_sequence", "session_id": "00000000-0000-0000-0000-000000000000",
    "total_cost_usd": 0, "usage": {"input_tokens": 0, "output_tokens": 0, "output_tokens_details": {"thinking_tokens": 0},
                                   "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0}},
    "modelUsage": {}, "permission_denials": [], "terminal_reason": "api_error", "is_error": True, "num_turns": 1,
    "subtype": "success", "api_error_status": 403, "result": "Failed to authenticate. API Error: 403 PRIVATE_CANARY",
    "type": "result", "duration_ms": 372}


@pytest.mark.parametrize("value,code,schema,blocker", [
    (_OBSERVED_CLAUDE_ERROR, 1, False, "claude_result_is_error"),
    (_claude_result_json(), 1, False, "claude_result_is_error"),
    (_claude_result_json(subtype="error_max_structured_output_retries"), 0, False, "claude_result_is_error"),
    (_claude_result_json(num_turns=2), 0, False, "claude_multi_turn_session_refused"),
    (_claude_result_json(permission_denials=[{"tool_name": "PRIVATE_CANARY"}]), 0, False,
     "claude_permission_denials_present"),
    (_claude_result_json(stop_reason="tool_use"), 0, False, "claude_tool_use_refused"),
    (_claude_result_json(stop_reason="max_tokens"), 0, False, "claude_reply_truncated_max_tokens"),
    (_claude_result_json(usage={"input_tokens": 1, "server_tool_use": {"web_search_requests": 1}}), 0, False,
     "claude_server_tool_use_refused"),
    (_claude_result_json(subagent_stats={"spawned": 1}), 0, False, "claude_subagent_refused"),
    (_claude_result_json(), 0, True, "claude_structured_output_missing"),
    (_claude_result_json(result=None), 0, False, "claude_final_result_missing"),
    (_claude_result_json(type="assistant"), 0, False, "malformed_claude_result"),
    ([{"type": "system"}], 0, False, "malformed_claude_result"),
])
def test_claude_error_and_protocol_results_are_refused_without_raw_text(value, code, schema, blocker):
    with pytest.raises(providers.ProviderTransportError, match="^" + blocker + "$") as caught:
        providers._claude_result(json.dumps(value).encode(), code, schema_requested=schema)
    assert "PRIVATE_CANARY" not in json.dumps(caught.value.safe_metadata)
    if value is _OBSERVED_CLAUDE_ERROR:
        diagnostics = caught.value.safe_metadata["failure_diagnostics"]
        assert diagnostics["is_error"] is True and diagnostics["api_error_status"] == 403
        assert diagnostics["terminal_reason"] == "api_error" and diagnostics["subtype"] == "success"
        assert diagnostics["result_sha256"] == providers._sha(_OBSERVED_CLAUDE_ERROR["result"])


@pytest.mark.parametrize("raw", [b"PRIVATE_CANARY", b'{"type":"result","type":"result"}',
                                 b'{"type":"result","total_cost_usd":NaN}', b""])
def test_malformed_claude_stdout_keeps_only_digests(raw):
    with pytest.raises(providers.ProviderTransportError, match="^malformed_claude_result$") as caught:
        providers._claude_result(raw, 0, schema_requested=False)
    diagnostics = caught.value.safe_metadata["failure_diagnostics"]
    assert diagnostics == {"exit_code": 0, "stdout_sha256": providers._sha(raw), "stdout_bytes": len(raw)}


@pytest.mark.parametrize("case,blocker", [
    ("ok", None), ("version", "claude_cli_version_outside_reviewed_compatibility_profile"),
    ("format", "cli_version_receipt_missing"), ("flag", "required_claude_cli_flags_not_supported"),
    ("binary", "claude_cli_binary_outside_reviewed_compatibility_profile")])
def test_claude_cli_support_requires_the_exact_reviewed_profile(tmp_path, monkeypatch, case, blocker):
    binary, _ = _claude_env(tmp_path, monkeypatch)
    if case == "binary":
        monkeypatch.setattr(providers, "_REVIEWED_CLAUDE_BINARY_SHA256", "0" * 64)
    commands = []

    def runner(command, wall_s, max_bytes):
        commands.append(command)
        if "--version" in command:
            return 0, {"version": b"2.1.284 (Claude Code)\n", "format": b"Claude Code (unknown)\n"}.get(
                case, b"2.1.285 (Claude Code)\n"), b""
        return 0, _CLAUDE_HELP.replace(b"--disable-slash-commands", b"--disable-slash") if case == "flag" else _CLAUDE_HELP, b""
    config = providers.ProviderConfig("claude_subscription", "claude-sonnet-5-5", "high")
    paths = providers.ProviderPaths(tmp_path, native_claude_binary=binary)
    if blocker is None:
        support = providers._claude_cli_support(config, paths, tmp_path, deadline=providers.time.monotonic() + 60,
                                                runner=runner)
        assert support["version"] == "2.1.285" and support["compatibility_profile"] == "claude_code_2_1_285_proposal_only_v1"
        assert support["binary_sha256"] == providers._file_sha(binary)
        assert commands == [["/runtime/claude", "--version"], ["/runtime/claude", "--help"]]
    else:
        with pytest.raises(providers.ProviderNotRun, match=blocker):
            providers._claude_cli_support(config, paths, tmp_path, deadline=providers.time.monotonic() + 60,
                                          runner=runner)
        if case == "binary":
            assert commands == []


def test_claude_canary_then_proposal_record_the_verified_callcap_receipt(tmp_path, monkeypatch):
    client, double, calls, _, wrapper = _claude_client(
        tmp_path, monkeypatch, resp_model="claude-sonnet-5-5", req_model="claude-sonnet-5-5",
        other=[("GET", "api.anthropic.com", "/api/oauth/profile")])
    canary = client.request("ignored caller task", attest_no_tools=True)
    assert canary.ok and canary.attestation_sha256 and canary.final_text == '{"proposal":"CANARY_COMPLETE"}'
    attestation = client.ledger._records()[1]["no_tools_attestation"]
    assert attestation["no_tool_events"] is True and attestation["canary_unchanged"] is True
    assert attestation["auth_basis"] == "read_only_oauth_credentials_file_cleared_environment"
    assert attestation["upstream_bound"]["inference"] == 1
    reply = client.request("bounded prompt", output_schema=_SMOKE_SCHEMA)
    assert reply.ok and reply.final_text == '{"proposal":"4"}' and reply.attestation_sha256 == canary.attestation_sha256
    assert reply.requested_model == reply.resolved_model == "claude-sonnet-5-5"
    assert reply.requested_effort == "high" and reply.resolved_effort is None
    assert reply.usage == {"input_tokens": 11, "output_tokens": 7, "cache_creation_input_tokens": 0,
                           "cache_read_input_tokens": 2, "thinking_tokens": 5}
    assert reply.reported_cost_usd == 0.0123
    assert reply.upstream_bound["enforced_bound"] is True and reply.upstream_bound["inference"] == 1
    rows = client.ledger._records()
    assert [row["kind"] for row in rows] == ["attempt", "receipt", "attempt", "receipt"]
    attempt, receipt = rows[2], rows[3]
    assert attempt["billing_route"] == "subscription_oauth_no_api_key" and attempt["api_charges_authorized"] is False
    assert attempt["upstream_inference_cap"] == 1 and attempt["prompt_sha256"] == providers._sha("bounded prompt")
    assert receipt["enforced_bound"] is True and receipt["upstream_inference_requests"] == 1
    assert receipt["model_request_state"] == "sent" and receipt["resolved_model_source"] == "upstream_response_via_callcap"
    summary = receipt["callcap"]
    assert (summary["inference"], summary["other"], summary["refused"], summary["cap"]) == (1, 1, 0, 1)
    assert summary["request_models_logged"] == summary["response_models_logged"] == ["claude-sonnet-5-5"]
    assert summary["request_efforts_logged"] == ["high"] and summary["request_max_tokens_logged"] == [128]
    assert summary["other_endpoints"] == ["GET api.anthropic.com/api/oauth/profile"]
    assert summary["addon_sha256"] == providers._REVIEWED_CALLCAP_ADDON_SHA256
    assert summary["wrapper_sha256"] == providers._REVIEWED_CALLCAP_WRAPPER_SHA256
    assert summary["ca_cert_sha256"] == "c" * 64 and len(summary["final_chain_hash"]) == 64
    assert summary["upstream_request_ids_logged"] == ["req_unit_1"] and summary["enforced_bound"] is True
    evidence = receipt["callcap_evidence"]
    directory = client.ledger.path.parent / evidence["relative_dir"]
    assert hashlib.sha256((directory / "ledger.jsonl").read_bytes()).hexdigest() == \
        evidence["files"]["ledger.jsonl"] == summary["ledger_sha256"]
    assert hashlib.sha256((directory / "run-receipt.json").read_bytes()).hexdigest() == summary["receipt_sha256"]
    rechained, final = providers._verify_callcap_chain((directory / "ledger.jsonl").read_bytes())[:2]
    assert final == summary["final_chain_hash"] and len(rechained) == summary["ledger_rows"]
    assert receipt["cli_result"]["num_turns"] == 1 and receipt["cli_result"]["model_usage_models"] == ["claude-sonnet-5-5"]
    assert receipt["cli_support"]["version"] == "2.1.285" and receipt["invocation"]["prompt_channel"] == "stdin"
    assert receipt["cli_max_output_tokens_supported"] is False and receipt["production_acceptance"] is False
    assert "PRIVATE_CANARY" not in json.dumps(rows)
    assert len(double.calls) == len(calls) == 2 and double.calls[1]["stdin"] == b"bounded prompt"
    assert all(call["argv"][:2] == [str(wrapper), "--"] for call in double.calls)


def test_claude_callcap_invocation_contract_never_reads_credentials(tmp_path, monkeypatch):
    import builtins
    import io
    monkeypatch.setenv("ANTHROPIC_API_KEY", "SYNTHETIC-NEVER-FORWARDED")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "SYNTHETIC-NEVER-FORWARDED")
    client, double, _, credential, wrapper = _claude_client(tmp_path, monkeypatch)
    real_os_open, real_io_open = os.open, io.open

    def is_credential(path):
        return isinstance(path, (str, os.PathLike)) and os.path.abspath(os.fspath(path)) == str(credential)

    def guarded_os_open(path, *args, **kwargs):
        if is_credential(path):
            raise AssertionError("credential contents opened")
        return real_os_open(path, *args, **kwargs)

    def guarded_io_open(file, *args, **kwargs):
        if is_credential(file):
            raise AssertionError("credential contents opened")
        return real_io_open(file, *args, **kwargs)
    monkeypatch.setattr(os, "open", guarded_os_open)
    monkeypatch.setattr(io, "open", guarded_io_open)
    monkeypatch.setattr(builtins, "open", guarded_io_open)
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.ok
    (call,) = double.calls
    env, argv = call["env"], call["argv"]
    assert env["CALLCAP_MAX"] == "1" and env["CALLCAP_OFFLINE"] == "0" and env["CALLCAP_PRESET"] == "none"
    assert env["CALLCAP_ALLOW_HOSTS"] == "api.anthropic.com,platform.claude.com"
    assert env["CALLCAP_INFERENCE_PATHS"] == r"api.anthropic.com=^/v1/messages(\?|$)"
    assert env["CALLCAP_OTHER_PATHS"].split(";") == _CLAUDE_OTHER_PATHS
    assert (env["CALLCAP_CLEARENV"], env["CALLCAP_NETNS"], env["CALLCAP_RELAY"], env["CALLCAP_PROXYAUTH"],
            env["CALLCAP_KILL_ON_EXHAUST"]) == ("1", "1", "socat", "1", "1")
    assert 1 <= int(env["CALLCAP_TIMEOUT"]) <= client.config.wall_s
    assert call["wall_s"] == int(env["CALLCAP_TIMEOUT"]) + providers._CALLCAP_OVERHEAD_S and call["term_grace_s"] > 0
    assert Path(env["CALLCAP_HOME"]) == wrapper.parent and Path(env["CALLCAP_RUN_DIR"]).name == "model-call"
    assert set(env["CALLCAP_PASSENV"].split()) == {"DISABLE_TELEMETRY", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
                                                   "CLAUDE_CODE_MAX_RETRIES", "DISABLE_AUTOUPDATER",
                                                   "DISABLE_ERROR_REPORTING"}
    assert env["DISABLE_TELEMETRY"] == env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert env["CLAUDE_CODE_MAX_RETRIES"] == "0"
    assert "ANTHROPIC_API_KEY" not in env and "CLAUDE_CODE_OAUTH_TOKEN" not in env
    assert "SYNTHETIC-NEVER-FORWARDED" not in json.dumps(env) + json.dumps(argv)
    home = Path(env["HOME"])
    assert home.name == "claude-home" and tmp_path in home.parents
    fs = env["CALLCAP_BWRAP_FS"].split()
    mounts = [(token, *fs[index + 1:index + 3]) for index, token in enumerate(fs) if token in {"--bind", "--ro-bind"}]
    assert ("--ro-bind", str(credential.resolve()), str(home / ".claude" / ".credentials.json")) in mounts
    assert [mount for mount in mounts if mount[1] == str(credential.resolve())] == [
        ("--ro-bind", str(credential.resolve()), str(home / ".claude" / ".credentials.json"))]
    assert not any(mount[1] == "/" for mount in mounts) and "--cap-drop" in fs and "--unshare-ipc" in fs
    assert argv[:2] == [str(wrapper), "--"] and argv[2:5] == ["/runtime/claude", "-p", "--model"]
    assert call["stdin"] == providers._NO_TOOLS_CANARY_PROMPT.encode()
    assert providers._NO_TOOLS_CANARY_PROMPT not in argv and "--json-schema" not in argv
    assert not set(argv) & {"--bare", "--fallback-model"}


@pytest.mark.parametrize("name,options", [
    ("edited_row", {"mutate": lambda record, rows: rows[1].update(req_model="edited")}),
    ("dropped_row", {"mutate": lambda record, rows: rows.pop()}),
    ("final_hash", {"mutate": lambda record, rows: record["ledger"].update(final_chain_hash="0" * 64)}),
    ("chain_not_ok", {"mutate": lambda record, rows: record["ledger"].update(chain_ok=False)}),
    ("addon_sha", {"mutate": lambda record, rows: record["proxy"].update(addon_sha256="f" * 64)}),
    ("wrapper_sha", {"mutate": lambda record, rows: record["proxy"].update(wrapper_sha256="f" * 64)}),
    ("netns", {"mutate": lambda record, rows: record["isolation"].update(netns=False)}),
    ("cap", {"mutate": lambda record, rows: record["policy"].update(cap=5)}),
    ("other_paths", {"mutate": lambda record, rows: record["policy"].update(other_paths=None)}),
    ("bound", {"mutate": lambda record, rows: record["bound"].update(holds=False)}),
    ("ca_key", {"mutate": lambda record, rows: record["ca"].update(private_key_deleted=False)}),
    ("wrapper_not_run", {"mutate": lambda record, rows: record.update(wrapper_status="NOT_RUN: synthetic")}),
    ("counts", {"mutate": lambda record, rows: record["counts"].update(inference=0)}),
    ("receipt_missing", {"receipt": False}),
    ("inference_like_other", {"other": [("POST", "api.anthropic.com", "/api/claude_code/messages")]}),
    ("unlisted_other", {"other": [("GET", "api.anthropic.com", "/api/claude_code/opaque")]}),
    ("unlisted_other_suffix", {"other": [("GET", "api.anthropic.com", "/api/oauth/profile/opaque")]}),
])
def test_unverifiable_callcap_receipt_is_not_run_and_discards_output(tmp_path, monkeypatch, name, options):
    client, double, _, _, _ = _claude_client(tmp_path, monkeypatch, **options)
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.status == "NOT_RUN" and reply.blocker == "CALLCAP_RECEIPT_INVALID" and reply.final_text == ""
    assert reply.failure_diagnostics["bound_detail"] and reply.upstream_bound is None
    assert reply.attestation_sha256 is None
    receipt = client.ledger._records()[-1]
    assert receipt["model_request_state"] == "unknown" and receipt["enforced_bound"] is False
    assert receipt["upstream_inference_requests"] is None and receipt["no_tools_attestation"] is None
    assert len(double.calls) == 1 and receipt["callcap_evidence"]["files"]
    assert client.request("ordinary proposal").blocker == "matching_no_tools_attestation_required"


@pytest.mark.parametrize("provider", ["claude_subscription", "codex_subscription"])
@pytest.mark.parametrize("case,blocker", [
    ("unconfigured", "UPSTREAM_BOUND_NOT_ENFORCEABLE"), ("missing_wrapper", "CALLCAP_UNAVAILABLE"),
    ("unreviewed_wrapper", "CALLCAP_UNAVAILABLE"), ("unreviewed_addon", "CALLCAP_UNAVAILABLE"),
    ("socat_missing", "CALLCAP_UNAVAILABLE"), ("bwrap_missing", "CALLCAP_UNAVAILABLE"),
    ("mitmdump_missing", "CALLCAP_UNAVAILABLE")])
def test_subscription_requests_without_a_usable_bound_are_not_run_before_any_process(
        tmp_path, monkeypatch, provider, case, blocker):
    wrapper = _fake_callcap(tmp_path, monkeypatch)
    if case == "missing_wrapper":
        wrapper = tmp_path / "absent" / "callcap_run.sh"
    elif case == "unreviewed_wrapper":
        monkeypatch.setattr(providers, "_REVIEWED_CALLCAP_WRAPPER_SHA256", "0" * 64)
    elif case == "unreviewed_addon":
        monkeypatch.setattr(providers, "_REVIEWED_CALLCAP_ADDON_SHA256", "0" * 64)
    elif case in ("socat_missing", "bwrap_missing"):
        missing = case.split("_")[0]
        monkeypatch.setattr(providers, "_which", lambda name: None if name == missing else "/usr/bin/" + name)
    elif case == "mitmdump_missing":
        (wrapper.parent / "venv" / "bin" / "mitmdump").unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("a process was started without an enforceable upstream bound")
    monkeypatch.setattr(providers, "_bounded_process", forbidden)
    callcap = None if case == "unconfigured" else wrapper
    if provider == "claude_subscription":
        binary, credential = _claude_env(tmp_path, monkeypatch)
        config = providers.ProviderConfig(provider, "claude-sonnet-5-5", "high")
        paths = providers.ProviderPaths(tmp_path, native_claude_binary=binary, claude_credentials_file=credential,
                                        callcap_run=callcap)
    else:
        binary = tmp_path / "native"
        binary.write_bytes(b"\x7fELF fixture only; never executed")
        config = providers.ProviderConfig(provider, "gpt-6-luna", "high")
        paths = providers.ProviderPaths(tmp_path, binary, callcap_run=callcap)
    client = providers.RuntimeProvider(config, providers.ProviderLedger(tmp_path / "calls.jsonl"), paths)
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.status == "NOT_RUN" and reply.blocker == blocker and reply.final_text == ""
    receipt = client.ledger._records()[-1]
    assert receipt["model_request_state"] == "not_sent" and receipt["enforced_bound"] is False
    assert receipt["callcap"] is None and receipt["callcap_evidence"] is None
    # The inner provider-ledger bound still counts the reserved attempt.
    assert client.ledger.totals()["attempts"] == 1


def test_wrapper_not_run_before_the_command_started_is_callcap_unavailable(tmp_path, monkeypatch):
    client, double, _, _, _ = _claude_client(tmp_path, monkeypatch, code=70, write=False)
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.status == "NOT_RUN" and reply.blocker == "CALLCAP_UNAVAILABLE"
    assert client.ledger._records()[-1]["model_request_state"] == "not_sent" and len(double.calls) == 1


def test_cap_exhaustion_counts_every_request_and_fails_the_attempt(tmp_path, monkeypatch):
    client, double, _, _, _ = _claude_client(tmp_path, monkeypatch, code=143, exhausted=True,
                                            wrapper_status="KILLED_ON_EXHAUSTION")
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "CALLCAP_EXHAUSTED" and reply.final_text == ""
    receipt = client.ledger._records()[-1]
    assert receipt["enforced_bound"] is True and receipt["upstream_inference_requests"] == 1
    assert receipt["model_request_state"] == "sent"
    assert receipt["callcap"]["exhausted"] is True and receipt["callcap"]["refused_by_reason"] == {"CAP_EXHAUSTED": 1}
    assert receipt["callcap"]["killed_on_exhaustion"] is True and receipt["no_tools_attestation"] is None
    from autoeif.failure_taxonomy import classify_provider_reply
    assert classify_provider_reply(reply)["failure_detail_code"] == "CALLCAP_EXHAUSTED"


def test_reply_without_counted_upstream_inference_is_never_model_output(tmp_path, monkeypatch):
    client, _, _, _, _ = _claude_client(tmp_path, monkeypatch, reserve=0)
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "no_upstream_inference_observed"
    assert reply.final_text == "" and reply.attestation_sha256 is None
    receipt = client.ledger._records()[-1]
    assert receipt["enforced_bound"] is True and receipt["upstream_inference_requests"] == 0
    assert receipt["model_request_state"] == "not_sent"


def test_inner_max_calls_ledger_bound_still_applies_under_callcap(tmp_path, monkeypatch):
    config = providers.ProviderConfig("claude_subscription", "claude-sonnet-5-5", "high", max_calls=1)
    client, double, _, _, _ = _claude_client(tmp_path, monkeypatch, config=config)
    assert client.request("ignored", attest_no_tools=True).ok
    with pytest.raises(providers.ProviderLimit, match="cap reached"):
        client.request("ordinary proposal")
    assert len(double.calls) == 1 and client.ledger.totals()["attempts"] == 1


def test_codex_model_call_runs_under_callcap_with_the_reviewed_layout(tmp_path, monkeypatch):
    home = tmp_path / "account"
    codex_home = home / ".codex"
    codex_home.mkdir(parents=True)
    auth = codex_home / "auth.json"
    auth.write_text('{"fake_unit_fixture":true}')
    binary = tmp_path / "native-codex"
    binary.write_bytes(b"\x7fELF synthetic test fixture")
    binary.chmod(0o700)
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "SYNTHETIC-NEVER-FORWARDED")
    monkeypatch.setattr(providers, "codex_sandbox_argv", lambda paths, scratch, command: command)
    monkeypatch.setattr(providers, "_cli_support", lambda *args, **kwargs: {"version": "codex-cli synthetic"})
    wrapper = _fake_callcap(tmp_path, monkeypatch)

    def inner(argv, prompt, *, wall_s, max_bytes, cwd):
        if "login" in argv:
            return 0, b"Logged in using ChatGPT", b""
        (cwd / "work" / "answer.txt").write_text('{"proposal":"CANARY_COMPLETE"}')
        return 0, (json.dumps(_completed()) + "\n").encode(), b""
    double = _callcap_double(wrapper, inner, resp_model="gpt-6-luna", req_model="gpt-6-luna",
                             other=[("GET", "chatgpt.com", "/backend-api/codex/models")])
    monkeypatch.setattr(providers, "_bounded_process", double)
    client = providers.RuntimeProvider(providers.ProviderConfig("codex_subscription", "gpt-6-luna", "high"),
                                      providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                      providers.ProviderPaths(tmp_path, binary, auth, callcap_run=wrapper))
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.ok and reply.resolved_model == "gpt-6-luna"
    receipt = client.ledger._records()[-1]
    assert receipt["resolved_model_source"] == "upstream_response_via_callcap"
    assert receipt["billing_route"] == "existing_subscription" and receipt["enforced_bound"] is True
    assert receipt["callcap"]["other_endpoints"] == ["GET chatgpt.com/backend-api/codex/models"]
    (call,) = double.calls
    env, argv = call["env"], call["argv"]
    assert env["CALLCAP_ALLOW_HOSTS"] == "api.openai.com,chatgpt.com,auth.openai.com"
    assert env["CALLCAP_INFERENCE_PATHS"] == "api.openai.com=^/v1/responses;chatgpt.com=^/backend-api/codex/responses"
    assert env["CALLCAP_OTHER_PATHS"] == r"chatgpt.com=^/backend-api/codex/models(\?|$);auth.openai.com=^/oauth/token(\?|$)"
    # An unexplained follow-up must not raise the no-tools canary allowance.
    assert env["CALLCAP_MAX"] == "1" and env["CALLCAP_PASSENV"] == "CODEX_HOME"
    assert env["CODEX_HOME"] == str(codex_home) and "OPENAI_API_KEY" not in env
    fs = env["CALLCAP_BWRAP_FS"].split()
    mounts = [(token, *fs[index + 1:index + 3]) for index, token in enumerate(fs) if token in {"--bind", "--ro-bind"}]
    assert ("--ro-bind", str(auth.resolve()), str(codex_home / "auth.json")) in mounts
    assert ("--ro-bind", str(binary.resolve()), "/runtime/codex") in mounts
    assert not any(mount[1] in ("/", str(home), str(codex_home)) for mount in mounts)
    assert argv[:4] == [str(wrapper), "--", "/runtime/codex", "exec"] and argv[-1] == "-"
    assert call["stdin"] == providers._NO_TOOLS_CANARY_PROMPT.encode()
    assert auth.read_text() == '{"fake_unit_fixture":true}'


def test_codex_reattestation_constants_and_previous_provenance():
    assert providers._REVIEWED_CLI_VERSION == "codex-cli 0.165.0"
    assert providers._REVIEWED_CLI_BINARY_SHA256 == "c06a67fd8ac76508dc78bd99ce20c9f317b8d568beda59485f3f4134df9962d5"
    assert providers._CLI_COMPATIBILITY_PROFILE == "codex_cli_0_165_0_proposal_only_v3"
    assert providers._PREVIOUS_REVIEWED_CLI == (
        ("codex_cli_0_164_0_proposal_only_v2", "codex-cli 0.164.0",
         "b93f6811d3f653f0fb83be4050d857fb9abbb111dfa2ce160563327daff7f306"),)
    assert providers._NOTICE_REVIEWED_CLI_BINARY_SHA256S == frozenset({
        providers._PREVIOUS_REVIEWED_CLI[0][2], providers._REVIEWED_CLI_BINARY_SHA256})
    assert providers._REVIEWED_CLAUDE_CLI_VERSION == "2.1.285"
    assert providers._REVIEWED_CLAUDE_BINARY_SHA256 == "33dad1ec615a2e08cc78b494f05c110e49916de2c79d78ec8799ebf46b233d29"
    assert providers._REVIEWED_CALLCAP_WRAPPER_SHA256 == "fe7a47c9719e0e76d730aed856ed06f4ae0cd318f0d28c3e3cfa9227ba6f8495"
    assert providers._REVIEWED_CALLCAP_ADDON_SHA256 == "700b95d95cddf14d104764ca403e8f89727f95a4f3cc44ea00786699c99d5de9"
    assert providers._CALLCAP_INFERENCE_PER_ATTEMPT == 1
    assert providers._CALLCAP_CODEX_CANARY_INFERENCE_PER_ATTEMPT == 1


def test_missing_notice_review_still_fails_closed(tmp_path, monkeypatch):
    client, calls = _notice_client(tmp_path, monkeypatch, [_disabled_host_notice(), _completed()],
                                   notice_reviewed=False)
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "unexpected_tool_event_in_proposal_only_session"
    assert reply.failure_diagnostics["rejected_error"]["classification"] == "CODE_MODE_HOST_DISABLED_NOTICE"
    assert client.ledger._records()[-1]["no_tools_attestation"] is None and len(calls) == 1


def test_callcap_chain_verifier_matches_an_independent_chain_and_detects_forgery():
    rows, final = _chain([{"type": "START"}, {"type": "RESERVE", "idx": 1, "cap": 1}, {"type": "STOP"}], "unit")
    raw = "".join(_canon(row) + "\n" for row in rows).encode()
    verified, digest, max_idx = providers._verify_callcap_chain(raw)
    assert digest == final and max_idx == 1 and verified == rows
    assert providers._verify_callcap_chain(b"") == ([], "0" * 64, 0)
    edited = [dict(row) for row in rows]
    edited[1]["cap"] = 5
    forged, _ = _chain([{"type": "START"}, {"type": "RESERVE", "idx": 1, "cap": 1},
                        {"type": "RESERVE", "idx": 2, "cap": 1}], "unit")
    gap, _ = _chain([{"type": "RESERVE", "idx": 2, "cap": 5}], "unit")
    for bad_rows, reason in ((edited, "row_hash_mismatch"), ([rows[0], rows[2]], "prev_link_mismatch"),
                             (forged, "reserve_index_exceeds_cap"), (gap, "reserve_index_not_contiguous")):
        with pytest.raises(ValueError, match=reason):
            providers._verify_callcap_chain("".join(_canon(row) + "\n" for row in bad_rows).encode())
    with pytest.raises(ValueError, match="partial_trailing_row"):
        providers._verify_callcap_chain(raw[:-1])


def _codex_preflight_inner(argv, prompt, *, wall_s, max_bytes, cwd):
    if "--version" in argv:
        return 0, (providers._REVIEWED_CLI_VERSION + "\n").encode(), b""
    if "--help" in argv:
        return 0, " ".join(providers._REQUIRED_CLI_FLAGS).encode(), b""
    if "features" in argv:
        rows = [name + " stable false" for name in providers._DISABLED_TOOL_FEATURES]
        return 0, ("\n".join(rows) + "\nunified_exec stable true").encode(), b""
    if "login" in argv:
        return 0, b"Logged in using ChatGPT", b""
    raise AssertionError("unexpected command in a no-model preflight")


def test_claude_protocol_blockers_are_classified_as_model_protocol_failures():
    from autoeif.failure_taxonomy import classify_provider_reply
    for blocker in ("claude_tool_use_refused", "claude_permission_denials_present", "claude_server_tool_use_refused",
                    "claude_multi_turn_session_refused", "claude_subagent_refused"):
        reply = providers.ProviderReply("synthetic", "TRANSPORT_FAILED", blocker=blocker)
        assert classify_provider_reply(reply)["failure_category"] == "MODEL_MALFORMED"
    reply = providers.ProviderReply("synthetic", "TRANSPORT_FAILED", blocker="claude_reply_truncated_max_tokens")
    assert classify_provider_reply(reply)["failure_category"] == "INFRA_OUTPUT_LIMIT"
    reply = providers.ProviderReply("synthetic", "NOT_RUN", blocker="UPSTREAM_BOUND_NOT_ENFORCEABLE")
    assert classify_provider_reply(reply)["failure_detail_code"] == "UPSTREAM_BOUND_NOT_ENFORCEABLE"


def _units_ledger(path, shapes):
    """shapes: (allowance recorded on the attempt, forwarded count on its receipt or None for no receipt)."""
    ledger = providers.ProviderLedger(path)
    for index, (allowance, forwarded) in enumerate(shapes, 1):
        ledger._append({"kind": "attempt", "request_id": f"r{index}", "global_index": index,
                        "upstream_inference_cap": allowance})
        if forwarded is not None:
            ledger._append({"kind": "receipt", "request_id": f"r{index}", "upstream_inference_requests": forwarded})
    return ledger


def test_inference_units_count_every_forwarded_http_request(tmp_path):
    # The two real failed canaries: one attempt each, one forwarded request each.
    assert _units_ledger(tmp_path / "a.jsonl", [(1, 1), (1, 1)]).totals()["inference_units"] == 2
    # A failure with zero forwarded requests still consumes its authorization.
    assert _units_ledger(tmp_path / "b.jsonl", [(1, 0), (1, None)]).totals()["inference_units"] == 2
    # A two-request canary is two units; an unverified receipt charges the whole recorded allowance.
    totals = _units_ledger(tmp_path / "c.jsonl", [(2, 2), (2, None), (2, 1)]).totals()
    assert totals["attempts"] == 3 and totals["inference_units"] == 5
    # Local providers and rows with no recorded allowance charge one unit per attempt.
    assert _units_ledger(tmp_path / "d.jsonl", [(None, None), (None, 1)]).totals()["inference_units"] == 2


def test_attempt_allowance_stays_one_until_continuation_is_diagnosed(tmp_path):
    codex = providers.ProviderConfig("codex_subscription", "gpt-6-luna", max_calls=8)
    claude = providers.ProviderConfig("claude_subscription", "claude-sonnet-5-5", max_calls=8)
    fresh = {"attempts": 0, "inference_units": 0}
    assert providers._attempt_allowance(codex, fresh, True) == 1
    assert providers._attempt_allowance(codex, fresh, False) == 1
    assert providers._attempt_allowance(claude, fresh, True) == 1
    # Units, not attempts, bound the arm: seven attempts holding eight units is exhausted.
    assert providers._attempt_allowance(codex, {"attempts": 6, "inference_units": 6}, True) == 1
    assert providers._attempt_allowance(codex, {"attempts": 6, "inference_units": 7}, True) == 1
    for exhausted in ({"attempts": 7, "inference_units": 8}, {"attempts": 8, "inference_units": 8}):
        with pytest.raises(providers.ProviderLimit, match="global model-attempt cap reached"):
            providers._attempt_allowance(codex, exhausted, True)


def test_synthetic_two_request_attempt_charges_two_units(tmp_path, monkeypatch):
    # Hypothetical allowance in a deterministic double, never live authorization.
    monkeypatch.setattr(providers, "_CALLCAP_CODEX_CANARY_INFERENCE_PER_ATTEMPT", 2)
    events = [{"type": "thread.started", "thread_id": "synthetic"}, {"type": "turn.started"},
              {"type": "item.completed", "item": {"id": "item_0", "type": "agent_message",
                                                  "text": '{"proposal":"CANARY_COMPLETE"}'}}, _completed()]
    client, calls = _notice_client(tmp_path, monkeypatch, events, reserve=2)
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.ok and len(calls) == 1 and reply.upstream_bound["inference"] == 2
    attempt, receipt = client.ledger._records()
    assert attempt["upstream_inference_cap"] == 2 and receipt["upstream_inference_requests"] == 2
    assert client._callcap_double.calls[-1]["env"]["CALLCAP_MAX"] == "2"
    totals = client.ledger.totals()
    assert totals["attempts"] == 1 and totals["inference_units"] == 2


def test_synthetic_third_request_refusal_keeps_both_forwarded_requests_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(providers, "_CALLCAP_CODEX_CANARY_INFERENCE_PER_ATTEMPT", 2)
    client, _ = _notice_client(tmp_path, monkeypatch, [], reserve=2, exhausted=True, wrapper_status="KILLED_ON_EXHAUSTION")
    reply = client.request("ignored", attest_no_tools=True)
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "CALLCAP_EXHAUSTED"
    attempt, receipt = client.ledger._records()
    assert attempt["upstream_inference_cap"] == 2 and receipt["upstream_inference_requests"] == 2
    assert receipt["callcap"]["refused"] == 1 and client.ledger.totals()["inference_units"] == 2


def test_codex_canary_allowance_is_clipped_to_the_last_unit_of_the_arm_cap(tmp_path, monkeypatch):
    client, calls = _notice_client(tmp_path, monkeypatch, [], reserve=1, exhausted=True,
                                   wrapper_status="KILLED_ON_EXHAUSTION",
                                   config=providers.ProviderConfig("codex_subscription", "gpt-6-luna", "high", max_calls=8,
                                                                   max_total_output_bytes=8 * 65536))
    # Five single-request attempts plus one synthetic two-request attempt: seven units, six attempts.
    for index, (allowance, forwarded) in enumerate([(2, 2)] + [(1, 1)] * 5, 1):
        client.ledger._append({"kind": "attempt", "request_id": f"p{index}", "upstream_inference_cap": allowance})
        client.ledger._append({"kind": "receipt", "request_id": f"p{index}", "upstream_inference_requests": forwarded})
    assert client.ledger.totals() == {"attempts": 6, "inference_units": 7, "reply_bytes": 0}
    client.request("ignored", attest_no_tools=True)
    assert client.ledger._records()[-2]["upstream_inference_cap"] == 1
    assert client._callcap_double.calls[-1]["env"]["CALLCAP_MAX"] == "1"
    # Eight units are spent although only seven attempts exist: no transport may start.
    assert client.ledger.totals()["attempts"] == 7 and client.ledger.totals()["inference_units"] == 8
    before = len(calls)
    with pytest.raises(providers.ProviderLimit, match="global model-attempt cap reached"):
        client.request("ignored", attest_no_tools=True)
    assert len(calls) == before


def test_task_attempts_keep_one_request_and_transport_rejects_oversized_allowance(tmp_path, monkeypatch):
    # A non-canary request never receives the canary allowance.
    monkeypatch.setattr(providers, "_codex_transport", lambda *a, **k: (_ for _ in ()).throw(AssertionError(k)) if k else
                        {"final_text": '{"proposal":"ok"}', "usage": {}, "tool_sha256": "abc", "callcap": dict(_BOUND)})
    client = _client(tmp_path)
    assert client.request("task prompt").ok
    assert client.ledger._records()[0]["upstream_inference_cap"] == 1
    binary = tmp_path / "native"
    binary.write_bytes(b"fixture")
    with pytest.raises(providers.ProviderNotRun, match="inference allowance"):
        providers._codex_in_work(providers.ProviderConfig("codex_subscription", "gpt-6-luna"),
                                 providers.ProviderPaths(tmp_path, binary), "p", None, tmp_path, -1, True,
                                 tool=None, inference_cap=2)
    with pytest.raises(providers.ProviderNotRun, match="inference allowance"):
        providers._codex_in_work(providers.ProviderConfig("codex_subscription", "gpt-6-luna"),
                                 providers.ProviderPaths(tmp_path, binary), "p", None, tmp_path, -1, False,
                                 tool=None, inference_cap=2)


# The translation prompt limit, the config keys and the endpoint refusal, for every provider kind ------------------

_KIND_CONFIGS = {
    "codex_subscription": {"requested_model": "gpt-6-luna"},
    "claude_subscription": {"requested_model": "claude-sonnet-5-5"},
    "local_llama": {"requested_model": "Llama-local", "local_base_url": "http://127.0.0.1:8000/v1"},
    "openai_compatible_api": {"requested_model": "served-model", "api_base_url": "https://api.example.com/v1",
                              "api_key_env": "AUTOEIF_UNSET_TEST_KEY"},
    "anthropic_messages_api": {"requested_model": "claude-sonnet-5-5", "api_base_url": "https://api.anthropic.com/v1",
                               "api_key_env": "AUTOEIF_UNSET_TEST_KEY"},
}


def test_the_kind_table_covers_every_authorized_provider_kind():
    assert set(_KIND_CONFIGS) == {*providers._SUBSCRIPTION_PROVIDERS, "local_llama", *providers._API_PROVIDERS}


@pytest.mark.parametrize("kind", sorted(_KIND_CONFIGS))
def test_the_translation_prompt_limit_applies_to_every_provider_kind(tmp_path, monkeypatch, kind):
    """A provider file that sets no max_prompt_bytes sends a repair-sized translation request (above the 65536-byte
    default of a proposal request) with every provider kind; a proposal request keeps the file's limit."""
    from autoeif import execution_cli

    for name in ("_api_transport", "_anthropic_transport", "_local_transport"):
        monkeypatch.setattr(providers, name, lambda config, prompt, schema: {"final_text": '{"status": "ok"}', "usage": {}})
    path = tmp_path / "provider.json"
    path.write_text(json.dumps({"config": {"provider": kind, **_KIND_CONFIGS[kind]},
                                "paths": {"scratch_root": str(tmp_path)}, "ledger": str(tmp_path / "calls.jsonl")}))
    provider = execution_cli._provider(str(path), "deterministic-first")
    assert provider.config.max_prompt_bytes == 65536
    assert provider.translation_max_prompt_bytes == providers.TRANSLATION_MAX_PROMPT_BYTES
    repair_sized = "x" * 72000
    with pytest.raises(providers.ProviderLimit, match="max_prompt_bytes"):
        provider.request(repair_sized)
    reply = provider.request_translation(repair_sized)
    if kind in providers._SUBSCRIPTION_PROVIDERS:
        # Past the size check: the next prerequisite of a subscription request decides.
        assert reply.status == "NOT_RUN" and reply.blocker == "matching_no_tools_attestation_required"
    else:
        assert reply.ok
    [attempt] = [row for row in provider.ledger._records() if row["kind"] == "attempt"]
    assert attempt["prompt_bytes"] == 72000
    with pytest.raises(providers.ProviderLimit, match="max_prompt_bytes"):
        provider.request_translation("x" * (providers.TRANSLATION_MAX_PROMPT_BYTES + 1))


@pytest.mark.parametrize("kind", sorted(_KIND_CONFIGS))
def test_a_files_own_max_prompt_bytes_stays_authoritative_for_every_kind(tmp_path, kind):
    from autoeif import execution_cli

    path = tmp_path / "provider.json"
    path.write_text(json.dumps({"config": {"provider": kind, **_KIND_CONFIGS[kind], "max_prompt_bytes": 30000},
                                "paths": {"scratch_root": str(tmp_path)}, "ledger": str(tmp_path / "calls.jsonl")}))
    provider = execution_cli._provider(str(path), "deterministic-first")
    assert provider.translation_max_prompt_bytes is None
    with pytest.raises(providers.ProviderLimit, match="max_prompt_bytes"):
        provider.request_translation("x" * 30001)


def test_an_unknown_config_key_is_refused_by_name():
    with pytest.raises(providers.ProviderConfigKeyError) as caught:
        providers.ProviderConfig.from_config({"provider": "local_llama", "requested_model": "Llama-local",
                                              "local_base_url": "http://127.0.0.1:8000/v1", "max_call": 3,
                                              "x" * 100: 1})
    message = str(caught.value)
    assert "unknown key(s) in the provider file's config: max_call, " + "x" * 64 in message
    assert "x" * 65 not in message and "max_calls" in message
    assert isinstance(caught.value, ValueError) and not isinstance(caught.value, providers.ProviderNotRun)


def test_the_endpoint_refusal_names_the_provider_kind():
    for kind in providers._API_PROVIDERS:
        with pytest.raises(providers.ProviderNotRun, match=f"^{kind} requires an https:// api_base_url"):
            providers.ProviderConfig(kind, "claude-sonnet-5-5", api_base_url="ftp://example.com/v1",
                                     api_key_env="AUTOEIF_UNSET_TEST_KEY").validate()
