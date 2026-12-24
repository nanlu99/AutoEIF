"""openai_compatible_api provider and ``derive-report --assist``.

No real model call and no real key: every request goes to a fake
chat-completions server on a loopback port started by the test, and the key is
a synthetic string set by the test.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from autoeif import runtime_providers as providers
from autoeif.failure_taxonomy import classify_provider_reply

KEY = "sk-SYNTHETIC-unit-test-key-0123456789abcdefNEVERREAL"
MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}


class FakeChatServer:
    """A loopback OpenAI chat-completions double; ``respond`` builds each reply."""

    def __init__(self, respond):
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server API
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                outer.requests.append({"path": self.path, "headers": dict(self.headers),
                                       "body": json.loads(body)})
                status, payload, delay = respond(outer.requests[-1])
                if delay:
                    time.sleep(delay)
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # the client gave up (timeout test)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def chat_server():
    servers = []

    def start(respond):
        server = FakeChatServer(respond)
        servers.append(server)
        return server
    yield start
    for server in servers:
        server.close()


def _completion(content, *, model="served-model-1", finish="stop"):
    return {"model": model, "choices": [{"finish_reason": finish, "message": {"role": "assistant",
                                                                          "content": content}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3}}


def _config(base_url, **changes):
    fields = {"api_base_url": base_url, "api_key_env": "AUTOEIF_TEST_API_KEY"}
    fields.update(changes)
    return providers.ProviderConfig("openai_compatible_api", "served-model-1", **fields)


def _client(tmp_path, config):
    return providers.RuntimeProvider(config, providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                     providers.ProviderPaths(tmp_path))


def _all_bytes(root: Path) -> bytes:
    return b"".join(path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file())


# Configuration -------------------------------------------------------------

def test_api_config_validation_both_ways():
    good = _config("https://api.example.com/v1")
    good.validate()
    _config("https://api.example.com", api_key_env=None, api_key_file="~/.config/key").validate()
    _config("http://127.0.0.1:8080/v1").validate()
    _config("http://[::1]:8080").validate()
    refused = [
        dict(api_base_url=None), dict(api_base_url="http://api.example.com/v1"),
        dict(api_base_url="http://localhost:8080/v1"), dict(api_base_url="ftp://api.example.com"),
        dict(api_base_url="https://user:pw@api.example.com/v1"),
        dict(api_base_url="https://api.example.com/v1?key=x"),
        dict(api_base_url="https://api.example.com/v1#x"), dict(api_base_url="https:///v1"),
        dict(api_base_url="https://api.example.com/v 1"), dict(api_base_url="https://api.example.com:99999"),
        dict(api_key_env=None), dict(api_key_file="/k"), dict(api_key_env="BAD-NAME"),
        dict(api_key_env=None, api_key_file=""), dict(local_base_url="http://127.0.0.1:8000/v1"),
        dict(max_model_len=4096), dict(requested_effort="high"),
    ]
    for changes in refused:
        with pytest.raises(providers.ProviderNotRun):
            _config("https://api.example.com/v1", **changes).validate()
    # ... and the optional fields are refused for every other provider.
    for field, value in (("api_base_url", "https://api.example.com/v1"), ("api_key_env", "K"),
                         ("api_key_file", "/k")):
        for provider, model, extra in (("local_llama", "Llama-local", {"local_base_url": "http://127.0.0.1:8000/v1"}),
                                       ("codex_subscription", "gpt-6-luna", {}),
                                       ("claude_subscription", "claude-opus-5-5", {})):
            with pytest.raises(providers.ProviderNotRun, match="apply only to openai_compatible_api"):
                providers.ProviderConfig(provider, model, **extra, **{field: value}).validate()
    assert providers._BILLING_ROUTES["openai_compatible_api"] == "api_key"


def test_existing_config_hashes_are_unchanged():
    """Configuration hashes of files that set none of the optional fields (pinned)."""
    pinned = {
        providers.ProviderConfig("local_llama", "Llama-local", local_base_url="http://127.0.0.1:8000/v1"):
            "a01ecb2e80d8c583fa3336d7f1314cdbae96b124e39e62432ea8a8352f485f1f",
        providers.ProviderConfig("codex_subscription", "gpt-6-luna", "high"):
            "6aa9ac3d900b6a0ec4f750ee7e6f8119531126c604e8d0724f756b98e109595f",
        providers.ProviderConfig("claude_subscription", "claude-opus-5-5"):
            "e95a3859d5d2a695af7af33644d66107b5121ee0605342b2b56625e9a8f71c4b",
        providers.ProviderConfig("local_llama", "Llama-local", local_base_url="http://127.0.0.1:8000/v1",
                                 max_model_len=16384):
            "1ccad42c436682dfd22dd1af33ca2a2bd8299e31870d94eec54d64f72535405b",
    }
    for config, digest in pinned.items():
        assert config.sha256 == digest
    for name in ("api_base_url", "api_key_env", "api_key_file"):
        assert name in providers._HASHED_ONLY_WHEN_SET
    # A configuration that sets the optional fields differs, and each field counts.
    base = _config("https://api.example.com/v1")
    assert len({base.sha256, _config("https://api.other.example/v1").sha256,
                _config("https://api.example.com/v1", api_key_env="OTHER").sha256}) == 3


def test_key_is_never_part_of_config_hash_or_record(monkeypatch):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    config = _config("https://api.example.com/v1")
    assert KEY not in json.dumps(asdict(config)) and KEY not in config.sha256
    assert "AUTOEIF_TEST_API_KEY" in json.dumps(asdict(config))  # the NAME only


# Transport against a loopback fake server ----------------------------------

def test_happy_path_sends_bearer_key_to_configured_endpoint_only(tmp_path, monkeypatch, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)  # not needed for an API provider
    server = chat_server(lambda request: (200, _completion('{"proposal":"ok"}'), 0))
    client = _client(tmp_path, _config(server.base_url))
    reply = client.request("bounded prompt", output_schema={"type": "object"})
    assert reply.ok and reply.final_text == '{"proposal":"ok"}'
    assert reply.resolved_model == "served-model-1" and reply.resolved_model_audited is False
    assert reply.usage == {"prompt_tokens": 7, "completion_tokens": 3}
    (request,) = server.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer " + KEY
    assert request["body"]["model"] == "served-model-1"
    assert request["body"]["messages"][-1] == {"role": "user", "content": "bounded prompt"}
    assert request["body"]["response_format"]["json_schema"]["schema"] == {"type": "object"}
    rows = client.ledger.records()
    assert [row["kind"] for row in rows] == ["attempt", "receipt"]
    assert rows[0]["billing_route"] == "api_key" and rows[0]["api_charges_authorized"] is True
    assert rows[1]["model_request_state"] == "sent" and rows[1]["production_acceptance"] is False
    assert rows[1]["resolved_model_source"] == "api_response_model"
    assert KEY.encode() not in client.ledger.path.read_bytes()


def test_key_from_credential_file_and_missing_key_is_not_run(tmp_path, monkeypatch, chat_server):
    server = chat_server(lambda request: (200, _completion("{}"), 0))
    keyfile = tmp_path / "api.key"
    keyfile.write_text(KEY + "\n")
    client = _client(tmp_path, _config(server.base_url, api_key_env=None, api_key_file=str(keyfile)))
    assert client.request("prompt").ok
    assert server.requests[-1]["headers"]["Authorization"] == "Bearer " + KEY
    monkeypatch.delenv("AUTOEIF_TEST_API_KEY", raising=False)
    unset = _client(tmp_path / "unset", _config(server.base_url)).request("prompt")
    assert unset.status == "NOT_RUN" and unset.blocker == "api_key_env_unset"
    missing = _client(tmp_path / "missing", _config(server.base_url, api_key_env=None,
                                                    api_key_file=str(tmp_path / "absent"))).request("prompt")
    assert missing.status == "NOT_RUN" and missing.blocker == "api_key_file_unreadable"
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", "two words")
    malformed = _client(tmp_path / "malformed", _config(server.base_url)).request("prompt")
    assert malformed.status == "NOT_RUN" and malformed.blocker == "api_key_malformed"
    assert len(server.requests) == 1  # nothing was sent without a usable key


def test_non_200_is_a_server_reject_and_an_echoed_key_is_redacted(tmp_path, monkeypatch, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    body = {"error": {"message": f"Incorrect API key provided: {KEY}", "type": "invalid_request_error",
                      "code": "invalid_api_key"}}
    server = chat_server(lambda request: (401, body, 0))
    client = _client(tmp_path, _config(server.base_url))
    reply = client.request("prompt")
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "api_http_401"
    assert reply.failure_diagnostics["error_message"] == "Incorrect API key provided: [REDACTED]"
    assert classify_provider_reply(reply) == {"failure_category": "INFRA_SERVER_REJECT",
                                              "failure_stage": "transport",
                                              "failure_detail_code": "API_HTTP_401"}
    assert KEY not in json.dumps(asdict(reply)) and KEY.encode() not in client.ledger.path.read_bytes()


def test_malformed_json_and_echoed_key_in_reply(tmp_path, monkeypatch, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    replies = iter([(200, b"this is not json", 0), (200, {"choices": []}, 0),
                    (200, _completion(f"the key is {KEY}"), 0)])
    server = chat_server(lambda request: next(replies))
    client = _client(tmp_path, _config(server.base_url, max_calls=3))
    assert client.request("prompt").blocker == "api_transport_JSONDecodeError"
    assert client.request("prompt").blocker == "malformed_api_reply"
    echoed = client.request("prompt")
    assert echoed.ok and echoed.final_text == "the key is [REDACTED]"
    assert KEY.encode() not in client.ledger.path.read_bytes()


def test_output_limit_and_length_finish(tmp_path, monkeypatch, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    replies = iter([(200, _completion("x" * 4096), 0), (200, _completion("{", finish="length"), 0)])
    server = chat_server(lambda request: next(replies))
    client = _client(tmp_path, _config(server.base_url, max_output_bytes=1024, max_calls=2))
    oversize = client.request("prompt")
    assert oversize.status == "TRANSPORT_FAILED" and oversize.blocker == "api_reply_byte_limit"
    assert classify_provider_reply(oversize)["failure_category"] == "INFRA_OUTPUT_LIMIT"
    truncated = client.request("prompt")
    assert truncated.blocker == "api_reply_incomplete_or_tool_call" and not truncated.final_text
    assert classify_provider_reply(truncated)["failure_detail_code"] == "API_FINISH_REASON_LENGTH"


def test_timeout_is_a_transport_failure(tmp_path, monkeypatch, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    server = chat_server(lambda request: (200, _completion("{}"), 3))
    client = _client(tmp_path, _config(server.base_url, wall_s=1))
    started = time.monotonic()
    reply = client.request("prompt")
    assert time.monotonic() - started < 2.9
    assert reply.status == "TRANSPORT_FAILED"
    assert reply.blocker in ("api_transport_TimeoutError", "api_wall_time_limit")
    assert classify_provider_reply(reply)["failure_category"] == "INFRA_TRANSPORT"


def test_budget_refusal_sends_nothing_more(tmp_path, monkeypatch, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    server = chat_server(lambda request: (200, _completion("{}"), 0))
    config = _config(server.base_url, max_calls=1)
    assert _client(tmp_path, config).request("prompt").ok
    with pytest.raises(providers.ProviderLimit, match="cap reached"):
        _client(tmp_path, config).request("prompt")
    with pytest.raises(providers.ProviderLimit, match="prompt"):
        _client(tmp_path / "other", _config(server.base_url, max_prompt_bytes=4)).request("too long")
    assert len(server.requests) == 1


def test_https_uses_default_certificate_verification_and_only_the_configured_host(monkeypatch):
    import ssl
    captured = {}

    class Response:
        status = 200
        sent = False

        def read1(self, size):
            if self.sent:
                return b""
            self.sent = True
            return json.dumps(_completion("{}")).encode()

    class Connection:
        sock = None

        def __init__(self, host, port, timeout, context):
            captured.update(host=host, port=port, context=context)

        def connect(self):
            return None

        def request(self, method, path, body, headers):
            captured.update(method=method, path=path)

        def getresponse(self):
            return Response()

        def close(self):
            return None

    def forbidden(*args, **kwargs):
        raise AssertionError("plain HTTP used for an https endpoint")
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    monkeypatch.setattr(providers.http.client, "HTTPSConnection", Connection)
    monkeypatch.setattr(providers.http.client, "HTTPConnection", forbidden)
    result = providers._api_transport(_config("https://api.example.com/compat/v1"), "prompt", None)
    assert result["final_text"] == "{}"
    assert (captured["host"], captured["port"], captured["path"]) == ("api.example.com", None,
                                                                      "/compat/v1/chat/completions")
    assert captured["context"].verify_mode == ssl.CERT_REQUIRED and captured["context"].check_hostname
    monkeypatch.setattr(Response, "status", 307)
    with pytest.raises(providers.ProviderTransportError, match="api_endpoint_redirect_refused"):
        providers._api_transport(_config("https://api.example.com/v1"), "prompt", None)


# derive-report --assist ----------------------------------------------------

def _provider_file(tmp_path, base_url, **config):
    path = tmp_path / "assist-provider.json"
    path.write_text(json.dumps({
        "config": {"provider": "openai_compatible_api", "requested_model": "served-model-1",
                   "api_base_url": base_url, "api_key_env": "AUTOEIF_TEST_API_KEY", **config},
        "paths": {"scratch_root": str(tmp_path / "scratch")}, "ledger": str(tmp_path / "ledger.jsonl")}))
    return path


def _force_lean_free(monkeypatch):
    """Every pipeline run skips Lean, so the baseline is not certified and the
    proposer is asked for exactly one candidate_ir task (as in test_execution)."""
    from autoeif import execution
    real_run = execution.run
    monkeypatch.setattr(execution, "run", lambda spec, **kwargs: real_run(spec, **{**kwargs, "skip_formal": True}))
    return execution


def _derive(tmp_path, name, *extra):
    from autoeif.cli import main
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(MEAN))
    out = tmp_path / name
    code = main(["derive-report", "--spec", str(spec), "--out-dir", str(out), "--format", "json", *extra])
    return code, out


def test_assist_with_garbage_proposal_keeps_baseline_and_exit_code(tmp_path, monkeypatch, capsys, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    reference_code, reference = _derive(tmp_path, "reference", "--no-formal")
    _force_lean_free(monkeypatch)
    server = chat_server(lambda request: (200, _completion(f"not a proposal at all {KEY}"), 0))
    code, out = _derive(tmp_path, "assisted", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url)))
    streams = capsys.readouterr()
    assert len(server.requests) == 1
    assert code == reference_code == 10
    baseline = json.loads((reference / "report.json").read_text())
    report = json.loads((out / "report.json").read_text())
    assert report["verdict"] == baseline["verdict"]
    assert report["candidate"]["sha256"] == baseline["candidate"]["sha256"]
    record = json.loads((out / "assist-execution.json").read_text())
    assert record["provider_calls"] == 1 and record["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert [row["stage"] for row in record["attempts"]][-1] == "runtime_0_candidate_ir"
    assert record["attempts"][-1]["status"] == "MALFORMED_OR_REJECTED_PROPOSAL"
    # Unassisted result: no provenance block in the report; one hashes-only row.
    assert record["assisted"] is False and "assisted" not in report
    assert "Assisted result" not in (out / "report.md").read_text()
    rows = [json.loads(line) for line in (out / "assist-records.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["schema"] == "autoeif_assist_record_v1"
    assert rows[0]["accepted"] is False
    assert "stage 'deterministic'" in streams.err and "assisted=False" in streams.err
    # The key reached the server, and nowhere else.
    assert server.requests[0]["headers"]["Authorization"] == "Bearer " + KEY
    for blob in (_all_bytes(out), _all_bytes(tmp_path / "scratch") if (tmp_path / "scratch").exists() else b"",
                 (tmp_path / "ledger.jsonl").read_bytes(), streams.out.encode(), streams.err.encode()):
        assert KEY.encode() not in blob


def test_assist_selects_a_certified_proposal_only(tmp_path, monkeypatch, capsys, chat_server):
    """Lean-free selection plumbing: the certification predicate is replaced
    for checked proposals only; the real-Lean version is the opt-in test below."""
    from autoeif import execution
    from autoeif.execution import candidate_task
    from autoeif.pipeline import run

    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    base = run(execution.ProblemSpec.from_dict(MEAN), artifact_dir=tmp_path / "base", skip_formal=True)
    task = candidate_task(base)
    # An equivalent candidate with a different identity: phi + (Y - Y).
    phi = task["candidate_ir"]["node"]
    y = {"op": "obs", "name": "Y"}
    other = {"op": "add", "args": [phi, {"op": "add", "args": [y, {"op": "mul", "args": [
        {"op": "const", "value": "-1"}, y]}]}]}
    proposal = {"task_sha256": task["task_sha256"], "candidate_ir": {"version": 1, "node": other}}
    _force_lean_free(monkeypatch)
    checked = []
    real_run, real_certified = execution.run, execution._certified

    def spy(spec, **kwargs):
        result = real_run(spec, **kwargs)
        if "candidate_override" in kwargs:
            checked.append(result)
        return result
    monkeypatch.setattr(execution, "run", spy)
    monkeypatch.setattr(execution, "_certified",
                        lambda result: any(result is item for item in checked) or real_certified(result))
    server = chat_server(lambda request: (200, _completion(json.dumps(proposal)), 0))
    code, out = _derive(tmp_path, "assisted", "--bundle", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url)))
    err = capsys.readouterr().err
    assert len(checked) == 1 and checked[0].candidate_sha != base.candidate_sha
    report = json.loads((out / "report.json").read_text())
    assert report["candidate"]["sha256"] == checked[0].candidate_sha
    # The provenance block marks the assisted result everywhere it is reported.
    assert report["assisted"] is True and report["provenance"]["candidate"] == "proposal:candidate"
    assert "**Assisted result**" in (out / "report.md").read_text()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["assisted"] is True and manifest["provenance"]["candidate"] == "proposal:candidate"
    assert "stage 'runtime_0_candidate_ir'" in err
    assert KEY.encode() not in _all_bytes(out)
    # The unchanged exit mapping applied to the selected (here numerical) result.
    assert code == 10


def test_assist_does_not_select_an_uncertified_alternative(tmp_path, monkeypatch, capsys, chat_server):
    from autoeif import execution
    from autoeif.execution import candidate_task
    from autoeif.pipeline import run

    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    base = run(execution.ProblemSpec.from_dict(MEAN), artifact_dir=tmp_path / "base", skip_formal=True)
    task = candidate_task(base)
    wrong = {"task_sha256": task["task_sha256"],
             "candidate_ir": {"version": 1, "node": {"op": "const", "value": "7"}}}
    _force_lean_free(monkeypatch)
    server = chat_server(lambda request: (200, _completion(json.dumps(wrong)), 0))
    code, out = _derive(tmp_path, "assisted", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url)))
    capsys.readouterr()
    assert code == 10
    assert json.loads((out / "report.json").read_text())["candidate"]["sha256"] == base.candidate_sha


def test_assist_usage_errors(tmp_path, capsys, chat_server):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(MEAN))
    from autoeif.cli import main
    server = chat_server(lambda request: (500, {}, 0))
    config = _provider_file(tmp_path, server.base_url)
    base = ["derive-report", "--spec", str(spec), "--out-dir", str(tmp_path / "out")]
    assert main(base + ["--assist"]) == 2
    assert main(base + ["--assist-provider-config", str(config)]) == 2
    assert main(base + ["--max-proposals", "1"]) == 2
    assert main(base + ["--assist", "--assist-provider-config", str(config), "--max-proposals", "5"]) == 2
    assert main(base + ["--assist", "--assist-provider-config", str(config), "--gaussian-point", "p.json"]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"config": {"provider": "openai_compatible_api", "requested_model": "m",
                                          "api_base_url": "http://api.example.com/v1", "api_key_env": "K"},
                               "paths": {"scratch_root": str(tmp_path)}, "ledger": str(tmp_path / "l.jsonl")}))
    assert main(base + ["--assist", "--assist-provider-config", str(bad)]) == 2
    leaky = tmp_path / "leaky.json"
    leaky.write_text(json.dumps({"config": {"provider": "openai_compatible_api", "requested_model": "m",
                                            "api_key": KEY}, "paths": {"scratch_root": str(tmp_path)},
                                 "ledger": str(tmp_path / "l.jsonl")}))
    assert main(base + ["--assist", "--assist-provider-config", str(leaky)]) == 2
    streams = capsys.readouterr()
    assert KEY not in streams.out + streams.err
    assert not server.requests and not (tmp_path / "out").exists()


def test_assist_with_no_formal_never_calls_the_provider(tmp_path, monkeypatch, capsys, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    server = chat_server(lambda request: (200, _completion("{}"), 0))
    code, out = _derive(tmp_path, "assisted", "--no-formal", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url)))
    assert code == 10 and not server.requests
    assert "--no-formal" in capsys.readouterr().err
    record = json.loads((out / "assist-execution.json").read_text())
    assert record["attempts"][-1]["failure_detail_code"] == "FORMAL_CHECKING_DISABLED"


@pytest.mark.formal_resource
def test_real_lean_assist_certifies_a_proposed_candidate(tmp_path, monkeypatch, capsys, chat_server):
    """The baseline alone skips Lean; the proposal is checked by the real kernel."""
    if os.environ.get("AUTOEIF_REQUIRE_LEAN") != "1":
        pytest.skip("opt-in: set AUTOEIF_REQUIRE_LEAN=1 (real Lean derive-report --assist run)")
    from autoeif import execution
    real_run = execution.run

    def baseline_without_lean(spec, **kwargs):
        if "candidate_override" not in kwargs and "proof_proposal" not in kwargs:
            kwargs = {**kwargs, "skip_formal": True}
        return real_run(spec, **kwargs)
    monkeypatch.setattr(execution, "run", baseline_without_lean)
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)

    def respond(request):
        task = json.loads(request["body"]["messages"][-1]["content"].split("\n", 1)[1])
        return 200, _completion(json.dumps({"task_sha256": task["task_sha256"],
                                            "candidate_ir": task["candidate_ir"]})), 0
    server = chat_server(respond)
    code, out = _derive(tmp_path, "assisted", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url)))
    err = capsys.readouterr().err
    report = json.loads((out / "report.json").read_text())
    assert report["verdict"] == "FORMALLY_VERIFIED" and code == 0
    assert report["assisted"] is True and report["provenance"]["candidate"] == "proposal:candidate"
    assert "stage 'runtime_0_candidate_ir'" in err
    assert KEY.encode() not in _all_bytes(out)


# Closed reply schema (Anthropic's OpenAI-compatible endpoint) ----------------

CANDIDATE_SCHEMA = {"type": "object", "properties": {"task_sha256": {"type": "string"},
                                                     "candidate_ir": {"type": "object"}},
                    "required": ["task_sha256", "candidate_ir"], "additionalProperties": False}


def test_closed_object_schema_closes_declared_objects_and_leaves_free_form_ones_open():
    import copy
    schema = {"type": "object", "required": ["a", "b", "c", "d"], "properties": {
        "a": {"type": "object"},
        "b": {"type": "array", "items": {"type": "object", "properties": {"x": {"type": "object"}}}},
        "c": {"anyOf": [{"type": "object", "properties": {}}, {"type": "string"}, {"$ref": "#/$defs/node"}]},
        "d": {"type": ["object", "null"], "additionalProperties": True},
        "e": {"type": "object", "additionalProperties": {"type": "object"}},
        "f": {"type": "string", "enum": ["x", "y"]},
        "g": {"type": "object", "properties": {"k": {"type": "string"}}, "additionalProperties": True}},
        "$defs": {"node": {"type": "object", "properties": {"child": {"oneOf": [{"type": "object"}]}}}}}
    original = copy.deepcopy(schema)
    closed = providers._closed_object_schema(schema)
    assert schema == original  # the caller's schema, which validates the reply, is untouched
    props = closed["properties"]
    # An object that declares properties is closed ...
    assert closed["additionalProperties"] is False
    assert props["b"]["items"]["additionalProperties"] is False
    assert props["c"]["anyOf"][0]["additionalProperties"] is False
    assert props["g"]["additionalProperties"] is False
    assert closed["$defs"]["node"]["additionalProperties"] is False
    # ... and a free-form one (no properties) is not: closed, it would admit only {}.
    assert props["a"] == {"type": "object"}
    assert props["b"]["items"]["properties"]["x"] == {"type": "object"}
    assert props["d"] == original["properties"]["d"] and props["e"] == original["properties"]["e"]
    assert closed["$defs"]["node"]["properties"]["child"]["oneOf"][0] == {"type": "object"}
    assert "additionalProperties" not in props["f"] and "additionalProperties" not in props["c"]["anyOf"][1]
    # Nothing but additionalProperties differs: `required`, types, enums and refs are kept.
    def strip(node):
        if isinstance(node, dict):
            return {key: strip(value) for key, value in node.items() if key != "additionalProperties"}
        return [strip(item) for item in node] if isinstance(node, list) else node
    assert strip(closed) == strip(original)
    assert providers._closed_object_schema(CANDIDATE_SCHEMA)["properties"]["candidate_ir"] == {"type": "object"}
    assert providers._closed_object_schema(CANDIDATE_SCHEMA)["additionalProperties"] is False
    assert providers._closed_object_schema({"type": "string"}) == {"type": "string"}


def test_https_endpoint_gets_the_closed_schema_and_loopback_gets_it_unchanged(monkeypatch):
    seen = []
    monkeypatch.setattr(providers, "_chat_completions_transport",
                        lambda config, prompt, schema, **kw: seen.append(schema) or {"final_text": "{}"})
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    import copy
    schema = copy.deepcopy(CANDIDATE_SCHEMA)
    providers._api_transport(_config("https://api.anthropic.com/v1"), "p", schema)
    providers._api_transport(_config("http://127.0.0.1:8000/v1"), "p", schema)
    providers._api_transport(_config("https://api.anthropic.com/v1"), "p", None)
    # The sent schema still lets candidate_ir be any object.
    assert seen[0]["properties"]["candidate_ir"] == {"type": "object"} and seen[0]["additionalProperties"] is False
    assert seen[1] == CANDIDATE_SCHEMA and seen[2] is None
    assert schema == CANDIDATE_SCHEMA  # the request-time copy never reaches the validator's schema


def test_structured_output_false_sends_no_response_format(tmp_path, monkeypatch, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    server = chat_server(lambda request: (200, _completion("{}"), 0))
    base = {"provider": "openai_compatible_api", "requested_model": "served-model-1",
            "api_base_url": server.base_url, "api_key_env": "AUTOEIF_TEST_API_KEY"}
    off = providers.ProviderConfig.from_config({**base, "structured_output": False})
    on = providers.ProviderConfig.from_config(base)
    for number, config in enumerate((off, on)):
        config.validate()
        assert _client(tmp_path / str(number), config).request("p", output_schema=CANDIDATE_SCHEMA).ok
    assert "response_format" not in server.requests[0]["body"]
    assert server.requests[1]["body"]["response_format"]["json_schema"]["schema"] == CANDIDATE_SCHEMA
    # Hashed only when set: the default config hashes as if the field were absent.
    assert on.structured_output is True and off.sha256 != on.sha256
    without_field = {key: value for key, value in asdict(on).items() if key != "structured_output"}
    for name in providers._HASHED_ONLY_WHEN_SET:
        if without_field[name] is None or without_field[name] is False:
            del without_field[name]
    assert on.sha256 == providers._sha(providers._json(without_field))
    with pytest.raises(providers.ProviderLimit, match="structured_output"):
        _config(server.base_url, structured_output="no").validate()
    with pytest.raises(providers.ProviderNotRun, match="applies only to openai_compatible_api"):
        providers.ProviderConfig("local_llama", "Llama-local", local_base_url="http://127.0.0.1:8000/v1",
                                 structured_output=False).validate()


def test_structured_output_false_sends_no_schema_to_an_https_endpoint(monkeypatch):
    seen = []
    monkeypatch.setattr(providers, "_chat_completions_transport",
                        lambda config, prompt, schema, **kw: seen.append(schema) or {"final_text": "{}"})
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    providers._api_transport(_config("https://api.anthropic.com/v1", structured_output=False), "p", CANDIDATE_SCHEMA)
    assert seen == [None]


def test_a_provider_file_with_structured_output_false_is_read_by_the_cli_loader(tmp_path):
    from autoeif.execution_cli import _provider
    path = tmp_path / "p.json"
    for value, expected in ((False, False), (True, True)):
        path.write_text(json.dumps({
            "config": {"provider": "openai_compatible_api", "requested_model": "served-model-1",
                       "api_base_url": "https://api.anthropic.com/v1", "api_key_env": "AUTOEIF_TEST_API_KEY",
                       "structured_output": value},
            "paths": {"scratch_root": str(tmp_path / "scratch")}, "ledger": str(tmp_path / "ledger.jsonl")}))
        assert _provider(str(path), "deterministic-first").config.structured_output is expected


def _candidate_task_server(chat_server, make_reply):
    """A chat double that answers with ``make_reply(frozen_task)`` (the task is line 2 of the prompt)."""
    def respond(request):
        prompt = request["body"]["messages"][-1]["content"]
        return 200, _completion(json.dumps(make_reply(json.loads(prompt.split("\n", 1)[1])))), 0
    return chat_server(respond)


def test_a_nonempty_candidate_ir_is_accepted_and_the_empty_object_is_refused(tmp_path, monkeypatch, chat_server):
    from autoeif.execution import execute
    from autoeif.spec import ProblemSpec
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    _force_lean_free(monkeypatch)
    outcomes = {}
    for name, make_reply in (
            ("full", lambda task: {"task_sha256": task["task_sha256"], "candidate_ir": task["candidate_ir"]}),
            ("empty", lambda task: {"task_sha256": task["task_sha256"], "candidate_ir": {}})):
        server = _candidate_task_server(chat_server, make_reply)
        provider = _client(tmp_path / name, _config(server.base_url, structured_output=False))
        answer = execute(ProblemSpec.from_dict(MEAN), mode="deterministic-first", provider=provider,
                         artifact_dir=tmp_path / name / "lean", deterministic_proof_attempts=0)
        assert len(server.requests) == 1 and "response_format" not in server.requests[0]["body"]
        outcomes[name] = answer.attempts[-1]
        assert answer.provider_calls == 1
    # A decodable candidate_ir goes through the checkers (here, without Lean: numerical agreement only).
    assert outcomes["full"].get("status") != "MALFORMED_OR_REJECTED_PROPOSAL"
    assert outcomes["full"]["failure_category"] == "UNVERIFIED_AGREEMENT"
    assert outcomes["full"]["result"]["candidate"]["sha256"]
    assert outcomes["empty"]["status"] == "MALFORMED_OR_REJECTED_PROPOSAL"
    assert "unsupported raw replay version" in outcomes["empty"]["reason"]


# temperature: null -----------------------------------------------------------

def test_temperature_null_sends_no_temperature_and_numbers_still_work(tmp_path, monkeypatch, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    server = chat_server(lambda request: (200, _completion("{}"), 0))
    base = {"provider": "openai_compatible_api", "requested_model": "served-model-1",
            "api_base_url": server.base_url, "api_key_env": "AUTOEIF_TEST_API_KEY"}
    omitted = providers.ProviderConfig.from_config({**base, "temperature": None})
    default = providers.ProviderConfig.from_config(base)
    numeric = providers.ProviderConfig.from_config({**base, "temperature": 0.6})
    for number, config in enumerate((omitted, default, numeric)):
        config.validate()
        assert _client(tmp_path / str(number), config).request("p").ok
    assert "temperature" not in server.requests[0]["body"]
    assert server.requests[1]["body"]["temperature"] == 0  # unchanged default
    assert server.requests[2]["body"]["temperature"] == 0.6
    assert omitted.omit_temperature and omitted.temperature is None and not default.omit_temperature
    assert len({omitted.sha256, default.sha256, numeric.sha256}) == 3
    with pytest.raises(providers.ProviderLimit, match="mutually exclusive"):
        providers.ProviderConfig("openai_compatible_api", "m", api_base_url=server.base_url,
                                 api_key_env="K", temperature=1, omit_temperature=True).validate()
    with pytest.raises(providers.ProviderNotRun, match="apply only to openai_compatible_api"):
        providers.ProviderConfig("local_llama", "Llama-local", local_base_url="http://127.0.0.1:8000/v1",
                                 omit_temperature=True).validate()


def test_a_provider_file_with_temperature_null_is_read_by_the_cli_loader(tmp_path):
    from autoeif.execution_cli import _provider
    path = tmp_path / "p.json"
    for value, expected in ((None, True), (0.3, False)):
        path.write_text(json.dumps({
            "config": {"provider": "openai_compatible_api", "requested_model": "served-model-1",
                       "api_base_url": "https://api.anthropic.com/v1", "api_key_env": "AUTOEIF_TEST_API_KEY",
                       "temperature": value},
            "paths": {"scratch_root": str(tmp_path / "scratch")}, "ledger": str(tmp_path / "ledger.jsonl")}))
        assert _provider(str(path), "deterministic-first").config.omit_temperature is expected


TEMPERATURE_400 = {"error": {"message": "`temperature` is deprecated for this model.",
                             "type": "invalid_request_error", "code": "invalid_request_error"}}


def test_a_refused_temperature_is_a_configuration_error_and_is_not_retried(tmp_path, monkeypatch, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    server = chat_server(lambda request: (400, TEMPERATURE_400, 0))
    client = _client(tmp_path, _config(server.base_url, max_retries=2, max_calls=10))
    reply = client.request("prompt")
    assert len(server.requests) == 1  # no silent retry
    assert reply.status == "TRANSPORT_FAILED" and reply.blocker == "api_http_400"
    assert reply.failure_diagnostics["classification"] == "TEMPERATURE_UNSUPPORTED"
    assert reply.failure_diagnostics["config_hint"] == 'set "temperature": null in the provider file'
    assert classify_provider_reply(reply)["failure_category"] == "INFRA_SERVER_REJECT"
    assert classify_provider_reply(reply)["failure_detail_code"] == "API_HTTP_400_TEMPERATURE_UNSUPPORTED"
    # No other 4xx is retried either (only 408, 429 and 5xx are), and a file that already omits the
    # temperature gets no hint.
    other = chat_server(lambda request: (400, {"error": {"message": "something else"}}, 0))
    refused = _client(tmp_path / "other", _config(other.base_url, max_retries=1, max_calls=10)).request("p")
    assert len(other.requests) == 1 and refused.failure_diagnostics["classification"] == "UNCLASSIFIED"
    omitted = _client(tmp_path / "omitted", _config(server.base_url, omit_temperature=True)).request("p")
    assert "config_hint" not in omitted.failure_diagnostics


# Rejected requests are reported ------------------------------------------------

def test_sanitise_provider_message():
    from autoeif.failure_taxonomy import sanitise_provider_message
    text = "bad\n\trequest " + "Bearer abc123SECRETtoken " + "x" * 400
    clean = sanitise_provider_message(text)
    assert len(clean) <= 200 and "\n" not in clean and "SECRET" not in clean and clean.startswith("bad request [REDACTED]")
    assert "sk-ant-abcdefghij" not in sanitise_provider_message("key sk-ant-abcdefghij1234 leaked")
    assert sanitise_provider_message("x-api-key: hunter2hunter2") == "[REDACTED]"
    assert sanitise_provider_message("a" * 300) == "a" * 200


def test_assist_reports_a_rejected_request_and_changes_nothing_else(tmp_path, monkeypatch, capsys, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    reference_code, reference = _derive(tmp_path, "reference", "--no-formal")
    _force_lean_free(monkeypatch)
    long_message = ("response_format.json_schema.schema: For 'object' type, 'additionalProperties' must be "
                    "explicitly set to false " + "padding " * 60 + f" {KEY}")
    server = chat_server(lambda request: (400, {"error": {"message": long_message,
                                                          "type": "invalid_request_error"}}, 0))
    capsys.readouterr()
    code, out = _derive(tmp_path, "assisted", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url)))
    streams = capsys.readouterr()
    assert code == reference_code == 10  # exit code and verdict are those of the run without --assist
    report = json.loads((out / "report.json").read_text())
    baseline = json.loads((reference / "report.json").read_text())
    assert report["verdict"] == baseline["verdict"] and "assisted" not in report
    [rejection] = report["assist_provider_rejections"]
    assert rejection["http_status"] == 400 and rejection["stage"] == "runtime_0_candidate_ir"
    assert rejection["failure_category"] == "INFRA_SERVER_REJECT" and rejection["failure_detail_code"] == "API_HTTP_400"
    assert rejection["message"].startswith("response_format.json_schema.schema: For 'object' type")
    assert len(rejection["message"]) <= 200
    line = "proposal request rejected by the provider (HTTP 400): response_format.json_schema.schema"
    assert line in streams.err and line in (out / "report.md").read_text()
    assert "INFRA_SERVER_REJECT" in (out / "report.md").read_text()
    assert "[assist: 1 provider call(s)" in streams.err  # the existing summary line is still printed
    for blob in (_all_bytes(out), (tmp_path / "ledger.jsonl").read_bytes(), streams.out.encode(),
                 streams.err.encode()):
        assert KEY.encode() not in blob and b"Authorization" not in blob
    assert "assist_provider_rejections" not in json.loads((reference / "report.json").read_text())


def test_assist_with_a_refused_temperature_says_how_to_fix_the_provider_file(tmp_path, monkeypatch, capsys, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    _force_lean_free(monkeypatch)
    server = chat_server(lambda request: (400, TEMPERATURE_400, 0))
    code, out = _derive(tmp_path, "assisted", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url, max_retries=2)))
    streams = capsys.readouterr()
    assert code == 10 and len(server.requests) == 1
    assert ('proposal request rejected by the provider (HTTP 400): `temperature` is deprecated for this model.; '
            'hint: set "temperature": null in the provider file') in streams.err
    [rejection] = json.loads((out / "report.json").read_text())["assist_provider_rejections"]
    assert rejection["hint"] == 'set "temperature": null in the provider file'
    assert rejection["failure_detail_code"] == "API_HTTP_400_TEMPERATURE_UNSUPPORTED"


def test_a_server_error_is_reported_the_same_way(tmp_path, monkeypatch, capsys, chat_server):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    _force_lean_free(monkeypatch)
    server = chat_server(lambda request: (503, b"upstream unavailable", 0))
    code, out = _derive(tmp_path, "assisted", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url)))
    streams = capsys.readouterr()
    assert code == 10
    assert "proposal request rejected by the provider (HTTP 503): no message in the provider reply" in streams.err
    assert json.loads((out / "report.json").read_text())["assist_provider_rejections"][0]["http_status"] == 503


def test_a_rejected_request_is_in_the_bundle_reports_too(tmp_path, monkeypatch, capsys, chat_server):
    import hashlib
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    _force_lean_free(monkeypatch)
    server = chat_server(lambda request: (400, {"error": {"message": "request refused by the provider"}}, 0))
    config = str(_provider_file(tmp_path, server.base_url))
    code, plain = _derive(tmp_path, "plain", "--assist", "--assist-provider-config", config)
    code_bundled, bundled = _derive(tmp_path, "bundled", "--assist", "--assist-provider-config", config, "--bundle")
    streams = capsys.readouterr()
    assert code == code_bundled == 10 and (bundled / "manifest.json").is_file()
    assert streams.err.count("proposal request rejected by the provider (HTTP 400): request refused") == 2
    report = json.loads((bundled / "report.json").read_text())
    [rejection] = report["assist_provider_rejections"]
    assert rejection["http_status"] == 400 and rejection["stage"] == "runtime_0_candidate_ir"
    markdown = (bundled / "report.md").read_text()
    assert "## Assisted proposals: requests the provider rejected" in markdown
    assert "request refused by the provider" in markdown and "API_HTTP_400" in markdown
    # The bundle's reports are those of the run without --bundle, and its recorded hashes cover them.
    assert report["assist_provider_rejections"] == json.loads((plain / "report.json").read_text())["assist_provider_rejections"]
    sums = dict(line.split("  ", 1)[::-1] for line in (bundled / "SHA256SUMS").read_text().splitlines() if line)
    for name in ("report.md", "report.json"):
        assert sums[name] == hashlib.sha256((bundled / name).read_bytes()).hexdigest()
    assert KEY.encode() not in _all_bytes(bundled)


# Reply form: the prompts ask for the object alone; a refused reply is stated --------

SENTENCE = "Reply with the JSON object only: no Markdown code fence and no text before or after it."


def _task_of(request):
    return json.loads(request["body"]["messages"][-1]["content"].split("\n", 1)[1])


def _text_server(chat_server, wrap):
    """A chat double that answers the candidate task with ``wrap(reply_json_text)``."""
    def respond(request):
        task = _task_of(request)
        reply = json.dumps({"task_sha256": task["task_sha256"], "candidate_ir": task["candidate_ir"]})
        return 200, _completion(wrap(reply)), 0
    return chat_server(respond)


def test_every_proposal_prompt_asks_for_the_json_object_alone(tmp_path, monkeypatch, chat_server):
    from autoeif import execution
    from autoeif.execution import REPLY_FORMAT_SENTENCE, _simplify_prompt
    from autoeif.spec import ProblemSpec
    assert REPLY_FORMAT_SENTENCE == SENTENCE
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    _force_lean_free(monkeypatch)
    # Candidate fallback and the blind candidate track, as sent to a provider.
    for mode in ("deterministic-first", execution.TRACK_MODE):
        server = chat_server(lambda request: (200, _completion("{}"), 0))
        provider = _client(tmp_path / mode, _config(server.base_url, structured_output=False))
        execution.execute(ProblemSpec.from_dict(MEAN), mode=mode, provider=provider,
                          artifact_dir=tmp_path / mode / "lean", deterministic_proof_attempts=0)
        prompt = server.requests[0]["body"]["messages"][-1]["content"]
        head, task = prompt.split("\n", 1)
        assert head.endswith(SENTENCE) and json.loads(task)["task_sha256"]
    # Simplify: the sentence is in the prose, before the frozen task on line 2.
    head, task = _simplify_prompt({"task_sha256": "0" * 64}).split("\n", 1)
    assert head.endswith(SENTENCE) and json.loads(task) == {"task_sha256": "0" * 64}


def test_the_native_proof_prompt_asks_for_the_json_object_alone(tmp_path, monkeypatch):
    from test_request_execution import _checker, _gaussian

    from autoeif import request_execution as runtime
    prompts = []

    class Provider:
        def request(self, prompt, **kwargs):
            prompts.append(prompt)
            raise providers.ProviderNotRun("synthetic: nothing to send")

    _checker(monkeypatch)
    runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=Provider())
    [prompt] = prompts
    head, task = prompt.split("\n", 1)
    assert head.endswith(SENTENCE) and json.loads(task)


def _assist_with_server(tmp_path, monkeypatch, chat_server, wrap, **config):
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    reference_code, reference = _derive(tmp_path, "reference", "--no-formal")
    _force_lean_free(monkeypatch)
    server = _text_server(chat_server, wrap)
    code, out = _derive(tmp_path, "assisted", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url, structured_output=False, **config)))
    return reference_code, reference, code, out, server


@pytest.mark.parametrize("wrap,detail,meaning", [
    (lambda reply: "```json\n" + reply + "\n```", "MARKDOWN_FENCED_JSON", "inside a Markdown code fence"),
    (lambda reply: "```\n" + reply + "\n```", "MARKDOWN_FENCED_JSON", "inside a Markdown code fence"),
    (lambda reply: "Here is the proposal:\n" + reply + "\nIt reproduces the candidate.", "JSON_EMBEDDED_IN_TEXT",
     "text before or after the JSON object"),
    (lambda reply: "I cannot reproduce the candidate_ir tree here.", "PROPOSAL_NOT_JSON",
         "the reply is not valid JSON: Expecting value: line 1 column 1 (char 0)"),
])
def test_a_reply_that_is_not_the_object_alone_is_refused_and_stated(
        tmp_path, monkeypatch, capsys, chat_server, wrap, detail, meaning):
    reference_code, reference, code, out, server = _assist_with_server(tmp_path, monkeypatch, chat_server, wrap)
    streams = capsys.readouterr()
    # The strict reading is unchanged: nothing is accepted, the verdict and the exit code stand.
    assert len(server.requests) == 1 and code == reference_code == 10
    record = json.loads((out / "assist-execution.json").read_text())
    assert record["assisted"] is False and record["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert record["attempts"][-1]["status"] == "MALFORMED_OR_REJECTED_PROPOSAL"
    assert record["attempts"][-1]["failure_detail_code"] == detail
    report = json.loads((out / "report.json").read_text())
    assert report["verdict"] == json.loads((reference / "report.json").read_text())["verdict"]
    assert "assisted" not in report
    # stderr: one line for the one attempt, with the existing code and a one-line meaning.
    lines = [line for line in streams.err.splitlines() if line.startswith("proposal not accepted:")]
    assert len(lines) == 1 and lines[0].startswith(f"proposal not accepted: {detail} (") and meaning in lines[0]
    assert "[stage runtime_0_candidate_ir]" in lines[0]
    assert "[assist: 1 provider call(s)" in streams.err
    # report.json and report.md say the same.
    [item] = report["assist_proposals_not_accepted"]
    assert item["stage"] == "runtime_0_candidate_ir" and item["failure_detail_code"] == detail
    assert item["failure_category"] in ("ADAPTER_NONSEMANTIC_REJECT", "MODEL_MALFORMED") and meaning in item["meaning"]
    markdown = (out / "report.md").read_text()
    assert "## Assisted proposals: not accepted" in markdown and f"`{detail}`" in markdown
    assert "assist_proposals_not_accepted" not in json.loads((reference / "report.json").read_text())
    assert KEY.encode() not in _all_bytes(out) + streams.err.encode()


def test_a_reply_that_is_the_object_alone_gets_no_refusal_line(tmp_path, monkeypatch, capsys, chat_server):
    _, _, code, out, server = _assist_with_server(tmp_path, monkeypatch, chat_server, lambda reply: reply)
    streams = capsys.readouterr()
    assert code == 10 and "proposal not accepted" not in streams.err
    assert "assist_proposals_not_accepted" not in json.loads((out / "report.json").read_text())
    assert "## Assisted proposals: not accepted" not in (out / "report.md").read_text()


def test_a_request_over_max_prompt_bytes_is_stated_as_not_sent(tmp_path, monkeypatch, capsys, chat_server):
    reference_code, reference, code, out, server = _assist_with_server(
        tmp_path, monkeypatch, chat_server, lambda reply: reply, max_prompt_bytes=1000)
    streams = capsys.readouterr()
    assert server.requests == [] and code == reference_code == 10
    record = json.loads((out / "assist-execution.json").read_text())
    assert record["provider_calls"] == 0
    row = record["attempts"][-1]
    assert row["status"] == "NOT_RUN" and row["failure_category"] == "NOT_DISPATCHED_CAP"
    assert row["max_prompt_bytes"] == 1000 and row["prompt_bytes"] > 1000
    sent = f"request not sent: prompt {row['prompt_bytes']} bytes exceeds max_prompt_bytes 1000"
    assert sent in streams.err and "[assist: 0 provider call(s)" in streams.err
    [item] = json.loads((out / "report.json").read_text())["assist_proposals_not_accepted"]
    assert item["meaning"] == sent and item["sent"] is False and item["stage"] == "runtime_0_candidate_ir"
    assert item["failure_detail_code"] == "PROMPT_MUST_BE_NONEMPTY_AND_WITHIN_MAX_PROMPT_BYTES"
    assert sent in (out / "report.md").read_text()


def test_proposal_refusal_rows_cover_the_parse_codes_and_the_output_limit():
    from autoeif import failure_taxonomy as taxonomy
    from autoeif.execution import _closed_json
    for text, code in (("```json\n{}\n```", "MARKDOWN_FENCED_JSON"), ("note {}", "JSON_EMBEDDED_IN_TEXT"),
                       ("nope", "PROPOSAL_NOT_JSON"), ("[1]", "PROPOSAL_NOT_OBJECT"),
                       ('{"a": 1, "a": 2}', "PROPOSAL_DUPLICATE_KEY"), ("x" * 131073, "PROPOSAL_BYTE_LIMIT")):
        try:
            _closed_json(text)
        except (ValueError, TypeError) as exc:
            row = {"stage": "s", "status": "MALFORMED_OR_REJECTED_PROPOSAL",
                   **taxonomy.classify_proposal_parse_failure(text, exc, _closed_json)}
        assert row["failure_detail_code"] == code
        [item] = taxonomy.proposal_refusals([row])
        assert taxonomy.refusal_text(item).startswith(f"proposal not accepted: {code} (")
    cut = {"stage": "s", "provider": {}, **taxonomy.failure("INFRA_OUTPUT_LIMIT", "transport", "API_FINISH_REASON_LENGTH")}
    [item] = taxonomy.proposal_refusals([cut])
    assert "max_output_tokens" in item["meaning"]
    # A receipt row that only repeats an outcome row's labels is not listed twice, and a checked
    # (well-formed) proposal that failed a check is not a form refusal.
    receipt = {"stage": "s", "provider": {}, **taxonomy.failure("MODEL_MALFORMED", "parse", "PROPOSAL_NOT_JSON")}
    checked = {"stage": "s", "status": "MALFORMED_OR_REJECTED_PROPOSAL",
               **taxonomy.failure("MODEL_BINDING_ERROR", "binding", "TASK_SHA256_MISMATCH")}
    assert taxonomy.proposal_refusals([receipt, checked]) == []


def test_a_json_object_with_a_syntax_error_states_the_parsers_message_not_a_wrong_shape(
        tmp_path, monkeypatch, capsys, chat_server):
    """``PROPOSAL_NOT_JSON`` says what the parser said; it does not claim the reply is no object."""
    reference_code, _, code, out, server = _assist_with_server(
        tmp_path, monkeypatch, chat_server, lambda reply: reply[:-1] + ",}")
    streams = capsys.readouterr()
    assert code == reference_code == 10 and len(server.requests) == 1
    [line] = [ln for ln in streams.err.splitlines() if ln.startswith("proposal not accepted:")]
    assert line.startswith("proposal not accepted: PROPOSAL_NOT_JSON (the reply is not valid JSON: ")
    assert "Expecting property name enclosed in double quotes: line 1 column" in line
    assert "is not a JSON object" not in line
    [item] = json.loads((out / "report.json").read_text())["assist_proposals_not_accepted"]
    assert item["failure_detail_code"] == "PROPOSAL_NOT_JSON" and "Expecting property name" in item["meaning"]
    assert "Expecting property name" in (out / "report.md").read_text()


def test_a_decode_refusal_is_stated_on_stderr_and_in_the_report(tmp_path, monkeypatch, capsys, chat_server):
    """``RAW_REPLAY_DECODE``: the object was read, its candidate_ir is not a raw replay record."""
    def wrap(reply):
        proposal = json.loads(reply)
        proposal["candidate_ir"] = {"version": 1, "node": {"op": "no_such_node"}, "extra": 1}
        return json.dumps(proposal)
    reference_code, _, code, out, server = _assist_with_server(tmp_path, monkeypatch, chat_server, wrap)
    streams = capsys.readouterr()
    assert code == reference_code == 10 and len(server.requests) == 1
    [line] = [ln for ln in streams.err.splitlines() if ln.startswith("proposal not accepted:")]
    assert line.startswith("proposal not accepted: RAW_REPLAY_DECODE (the JSON object was read but its "
                           "candidate_ir is not a valid raw replay record")
    assert "[stage runtime_0_candidate_ir]" in line
    [item] = json.loads((out / "report.json").read_text())["assist_proposals_not_accepted"]
    assert item["failure_detail_code"] == "RAW_REPLAY_DECODE" and item["failure_category"] == "MODEL_MALFORMED"
    assert "Assisted proposals: not accepted" in (out / "report.md").read_text()
    assert item["meaning"] in (out / "report.md").read_text()


def test_decode_and_syntax_refusal_rows_are_summarised_with_the_parsers_message():
    from autoeif import failure_taxonomy as taxonomy
    from autoeif.execution import _closed_json
    try:
        _closed_json('{"task_sha256": "x", "candidate_ir": {},}')
    except (ValueError, TypeError) as exc:
        row = {"stage": "s", "status": "MALFORMED_OR_REJECTED_PROPOSAL", "reason": str(exc),
               **taxonomy.classify_proposal_parse_failure("x", exc, _closed_json)}
    [item] = taxonomy.proposal_refusals([row])
    assert item["meaning"] == f"the reply is not valid JSON: {row['reason']}"
    decode = {"stage": "s", "status": "MALFORMED_OR_REJECTED_PROPOSAL", "reason": "missing or unexpected\nraw replay fields",
              **taxonomy.failure("MODEL_MALFORMED", "decode", "RAW_REPLAY_DECODE")}
    [item] = taxonomy.proposal_refusals([decode])
    assert item["meaning"].endswith(": missing or unexpected raw replay fields") and item["sent"] is True
    for code in ("CANDIDATE_IR_JSON_STRING", "RAW_REPLAY_VERSION_TAG", "RAW_REPLAY_ENVELOPE_MISSING"):
        adapter = {"stage": "s", "status": "MALFORMED", "reason": "",
                   **taxonomy.failure("ADAPTER_NONSEMANTIC_REJECT", "decode", code)}
        assert taxonomy.proposal_refusals([adapter])[0]["failure_detail_code"] == code
    # a fence or text around the object is described by its code alone
    fenced = {"stage": "s", "status": "MALFORMED_OR_REJECTED_PROPOSAL", "reason": "Expecting value",
              **taxonomy.failure("ADAPTER_NONSEMANTIC_REJECT", "parse", "MARKDOWN_FENCED_JSON")}
    assert "Expecting value" not in taxonomy.proposal_refusals([fenced])[0]["meaning"]
    long = {**decode, "reason": "x" * 500}
    assert len(taxonomy.proposal_refusals([long])[0]["meaning"]) < 250
