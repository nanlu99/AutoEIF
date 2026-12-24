"""``autoeif lean-assist`` through the CLI: listing, usage errors, the refusals, and a two-phase run behind the real
``openai_compatible_api`` provider (a loopback chat server with recorded replies and a synthetic key).

Lean and the pipeline are replaced by doubles (the real Lean path is in ``tests/test_lean_assist_lean.py``)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from lean_assist_support import (
    READING,
    SANITY_SOUND,
    FakeAccept,
    FakeLean,
    fixture,
    kind_of,
    lean_block,
    lemmas,
    proof_body,
    proof_reply,
    statement_part,
    system_result,
)
from test_assist_api_provider import FakeChatServer, _all_bytes, _completion

from autoeif import cli
from autoeif.cli import main
from autoeif.lean_assist import cli as lcli
from autoeif.lean_assist import records

KEY = "sk-SYNTHETIC-unit-test-key-0123456789abcdefNEVERREAL"
ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "examples" / "specs" / "nonparametric_mean.json"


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


def provider_file(tmp_path, base_url, **config):
    path = tmp_path / "provider.json"
    path.write_text(json.dumps({
        "config": {"provider": "openai_compatible_api", "requested_model": "served-model-1", "api_base_url": base_url,
                   "api_key_env": "AUTOEIF_TEST_API_KEY", "max_calls": 40, "max_prompt_bytes": 900000,
                   "max_output_bytes": 400000, "max_total_output_bytes": 4000000, "max_output_tokens": 4096, **config},
        "paths": {"scratch_root": str(tmp_path / "scratch")}, "ledger": str(tmp_path / "ledger.jsonl")}))
    return path


def replies(request):
    prompt = request["body"]["messages"][-1]["content"]
    kind = kind_of(prompt)
    text = {"statement": lean_block(statement_part()), "sanity": SANITY_SOUND, "reading": READING,
            "fidelity": fixture("fidelity.txt"), "proof": proof_reply(lemmas(), proof_body())}.get(kind, "?")
    return 200, _completion(text), 0


@pytest.fixture
def doubles(monkeypatch):
    """The pipeline, Lean and the acceptance replaced; the provider and the confirmation logic are the real ones."""
    state = {"system": system_result(), "lean": FakeLean(), "accept": FakeAccept(), "system_calls": 0}
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    monkeypatch.setattr("autoeif.formal.requirement.require_lean", lambda *a, **k: None)

    def system_runner(spec, d):
        state["system_calls"] += 1
        return state["system"]
    monkeypatch.setattr(lcli, "_system_runner", system_runner)
    monkeypatch.setattr("autoeif.lean_assist.lean_io.compile_lean", lambda src, d, **kw: state["lean"](src, d, kw.get("name", "x")))
    monkeypatch.setattr("autoeif.lean_assist.accept.accept", lambda stmt, text, wd, **kw: state["accept"](stmt, text, wd, kw["reference_dump"]))
    return state


def args(tmp_path, pf, *extra, spec=SPEC):
    return ["lean-assist", "--spec", str(spec), "--provider-config", str(pf), "--out-dir", str(tmp_path / "out"), *extra]


def test_the_command_is_listed_and_documents_its_exit_codes():
    parser = cli.build_parser()
    assert "lean-assist" in parser.format_help()
    sub = next(a for a in parser._actions if getattr(a, "choices", None) and "lean-assist" in a.choices)
    text = sub.choices["lean-assist"].format_help()
    for code in ("0   a proof was accepted", "3   not run", "10  no proof", "12  a proof was accepted, but", "15  Lean", "20  the statement was written",
                 "21  no statement"):
        assert code in text, code
    assert "LLM-assisted result of AutoEIF" in text and "not an autoeif certificate" not in text.lower() and "--confirm-statement" in text and "--yes" in text


def test_usage_errors_exit_2(tmp_path, capsys):
    pf = tmp_path / "p.json"
    pf.write_text("{}")
    with pytest.raises(SystemExit) as e:
        main(["lean-assist", "--spec", str(SPEC)])                      # no provider file
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        main(args(tmp_path, pf, "--yes", "--confirm-statement", "a" * 64))   # mutually exclusive
    assert e.value.code == 2
    assert main(args(tmp_path, pf, "--max-rounds", "0")) == 2
    assert main(args(tmp_path, pf, "--max-rounds", "101")) == 2
    assert main(args(tmp_path, pf, "--max-output-tokens", "0")) == 2
    assert main(args(tmp_path, pf, "--proof-wall-s", "5")) == 2
    assert main(args(tmp_path, pf, "--confirm-statement", "xyz")) == 2
    assert "64-hex-digit" in capsys.readouterr().err
    assert main(args(tmp_path, pf, spec=tmp_path / "missing.json")) == 2
    assert main(args(tmp_path, pf)) == 2                                    # an empty provider file is refused, not echoed
    assert "provider configuration" in capsys.readouterr().err


def test_without_lean_the_command_exits_15(tmp_path, monkeypatch, chat_server):
    from autoeif.formal.requirement import LeanNotFoundError

    def nolean(*a, **k):
        raise LeanNotFoundError("AutoEIF requires Lean ... and it was not found: x")
    monkeypatch.setattr("autoeif.formal.requirement.require_lean", nolean)
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    server = chat_server(replies)
    assert main(args(tmp_path, provider_file(tmp_path, server.base_url))) == 15
    assert server.requests == []


def test_a_restricted_model_exits_3_and_asks_nothing(tmp_path, doubles, chat_server, capsys):
    server = chat_server(replies)
    spec = ROOT / "examples" / "specs" / "restricted_score_span_mean.json"
    code = main(args(tmp_path, provider_file(tmp_path, server.base_url), spec=spec))
    assert code == 3 and server.requests == [] and doubles["system_calls"] == 0
    assert "nonparametric models only" in capsys.readouterr().out
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["llm_lean"]["status"] == "NOT_RUN" and report["llm_lean"]["reason_code"] == "MODEL_NOT_SUPPORTED"


def test_an_already_certified_spec_exits_3(tmp_path, doubles, chat_server):
    doubles["system"] = system_result("FORMALLY_VERIFIED")
    server = chat_server(replies)
    assert main(args(tmp_path, provider_file(tmp_path, server.base_url))) == 3
    assert server.requests == []
    assert json.loads((tmp_path / "out" / "report.json").read_text())["llm_lean"]["reason_code"] == "ALREADY_CERTIFIED"


def test_two_phase_run_through_the_real_provider(tmp_path, doubles, chat_server, capsys):
    server = chat_server(replies)
    pf = provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf)) == 20
    out = capsys.readouterr().out
    sha = re.search(r"statement sha256: ([0-9a-f]{64})", out).group(1)
    command = [ln for ln in out.splitlines() if ln.strip().startswith("autoeif lean-assist")][0].strip()
    assert f"--confirm-statement {sha}" in command and "--out-dir" in command and "--provider-config" in command
    kinds = [kind_of(r["body"]["messages"][-1]["content"]) for r in server.requests]
    assert kinds == ["statement", "sanity", "reading", "fidelity"]
    assert "PLAIN-ENGLISH READING OF THE SPECIFICATION" in server.requests[0]["body"]["messages"][-1]["content"]
    # the printed command is the command to run
    import shlex

    argv = shlex.split(command)[1:]
    assert main(argv) == 0
    kinds = [kind_of(r["body"]["messages"][-1]["content"]) for r in server.requests]
    assert kinds[4:] == ["proof"]
    assert "report:" in capsys.readouterr().out
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["llm_lean"]["status"] == "PROVED" and report["llm_lean"]["exit_code"] == 0
    assert report["llm_lean"]["usage"]["calls"] == 5
    # the key is in no file the command wrote
    assert KEY.encode() not in _all_bytes(tmp_path / "out") and KEY.encode() not in (tmp_path / "ledger.jsonl").read_bytes()


def test_yes_exits_12_and_a_wrong_confirmation_exits_20(tmp_path, doubles, chat_server):
    server = chat_server(replies)
    pf = provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--yes")) == 12
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["llm_lean"]["confirmation"]["confirmed_by_person"] is False
    assert "statement NOT confirmed by a person" in (tmp_path / "out" / "report.md").read_text()
    assert main(args(tmp_path, pf, "--confirm-statement", "0" * 64)) == 20


def test_not_proved_exits_10(tmp_path, doubles, chat_server):
    def respond(request):
        kind = kind_of(request["body"]["messages"][-1]["content"])
        if kind == "proof":
            return 200, _completion(proof_reply("lemma q : True := trivial", "BAD_x")), 0
        return replies(request)
    server = chat_server(respond)
    pf = provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--yes", "--max-rounds", "2")) == 10
    assert json.loads((tmp_path / "out" / "report.json").read_text())["llm_lean"]["reason_code"] == "ROUNDS_EXHAUSTED"


def test_the_provider_budget_stops_the_run_cleanly(tmp_path, doubles, chat_server):
    server = chat_server(replies)
    # max_calls 4: the statement, the counterexample check, the reading and the review use the whole budget; the first proof
    # round is refused by the provider, so the run ends NOT_PROVED with the provider's reason (no traceback)
    pf = provider_file(tmp_path, server.base_url, max_calls=4)
    assert main(args(tmp_path, pf, "--yes")) == 10
    llm = json.loads((tmp_path / "out" / "report.json").read_text())["llm_lean"]
    assert llm["reason_code"] == "PROVIDER_UNAVAILABLE" and "cap" in llm["reason"]
    # max_calls 1: only the statement is obtained; the advisory reviews are simply not obtained
    pf1 = provider_file(tmp_path / "one", server.base_url, max_calls=1) if (tmp_path / "one").mkdir() is None else None
    out2 = tmp_path / "out2"
    assert main(["lean-assist", "--spec", str(SPEC), "--provider-config", str(pf1), "--out-dir", str(out2)]) == 20
    st = json.loads((out2 / "report.json").read_text())["llm_lean"]["statement"]
    assert st["fidelity_verdict"] == "not obtained" and st["sanity"]["status"] == "UNCLEAR"


def test_max_output_tokens_is_passed_to_the_provider_and_validated(tmp_path, doubles, chat_server):
    server = chat_server(replies)
    pf = provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--max-output-tokens", "777")) == 20
    assert {r["body"]["max_tokens"] for r in server.requests} == {777}
    assert main(args(tmp_path, pf, "--max-output-tokens", "40000")) == 2


def test_the_exit_code_table_of_the_other_commands_is_untouched():
    assert cli._EXIT[cli.Verdict.NUMERICALLY_VERIFIED_ONLY] == 10 and cli._EXIT[cli.Verdict.FORMALLY_VERIFIED] == 0
    assert records.EXIT_BY_STATUS[records.NOT_RUN] == 3


# --- the Anthropic provider file: reasoning effort per stage, large output --------------------------------
def native_provider_file(tmp_path, base_url, **config):
    path = tmp_path / "anthropic.json"
    path.write_text(json.dumps({
        "config": {"provider": "anthropic_messages_api", "requested_model": "claude-served-1", "api_base_url": base_url,
                   "api_key_env": "AUTOEIF_TEST_API_KEY", "max_calls": 40, "max_prompt_bytes": 900000,
                   "max_output_bytes": 400000, "max_total_output_bytes": 4000000, "max_output_tokens": 4096,
                   "temperature": None, **config},
        "paths": {"scratch_root": str(tmp_path / "scratch")}, "ledger": str(tmp_path / "ledger.jsonl")}))
    return path


def native_replies(request):
    status, completion, delay = replies({"body": {"messages": [{"content": request["body"]["messages"][-1]["content"]}]}})
    text = completion["choices"][0]["message"]["content"]
    return 200, {"type": "message", "model": "claude-served-1", "stop_reason": "end_turn",
                 "content": [{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": text}],
                 "usage": {"input_tokens": 5, "output_tokens": 3}}, 0


def efforts_by_kind(server):
    return [(kind_of(r["body"]["messages"][-1]["content"]), r["body"].get("output_config", {}).get("effort")) for r in server.requests]


def test_the_anthropic_provider_gets_medium_for_the_statement_stage_and_low_for_the_proof(tmp_path, doubles, chat_server):
    server = chat_server(native_replies)
    pf = native_provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--yes")) == 12
    assert efforts_by_kind(server) == [("statement", "medium"), ("sanity", "medium"), ("reading", "medium"),
                                       ("fidelity", "medium"), ("proof", "low")]
    assert {r["path"] for r in server.requests} == {"/v1/messages"}
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["llm_lean"]["reasoning_effort"] == {"statement": "medium", "proof": "low"}
    assert report["llm_lean"]["usage"]["prompt_tokens"] == 25
    assert KEY.encode() not in _all_bytes(tmp_path / "out") and KEY.encode() not in (tmp_path / "ledger.jsonl").read_bytes()


def test_the_flags_override_the_defaults_and_the_file_value_is_the_next_default(tmp_path, doubles, chat_server):
    server = chat_server(native_replies)
    pf = native_provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--yes", "--statement-effort", "high", "--proof-effort", "medium")) == 12
    assert efforts_by_kind(server)[0] == ("statement", "high") and efforts_by_kind(server)[-1] == ("proof", "medium")
    server2 = chat_server(native_replies)
    (tmp_path / "f").mkdir()
    pf2 = native_provider_file(tmp_path / "f", server2.base_url, reasoning_effort="high")
    assert main(["lean-assist", "--spec", str(SPEC), "--provider-config", str(pf2), "--out-dir", str(tmp_path / "o2"), "--yes",
                 "--proof-effort", "low"]) == 12
    assert efforts_by_kind(server2)[0] == ("statement", "high") and efforts_by_kind(server2)[-1] == ("proof", "low")


def test_the_continue_command_keeps_the_effort_flags(tmp_path, doubles, chat_server, capsys):
    server = chat_server(native_replies)
    pf = native_provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--statement-effort", "high", "--proof-effort", "medium")) == 20
    out = capsys.readouterr().out
    command = [ln for ln in out.splitlines() if ln.strip().startswith("autoeif lean-assist")][0]
    assert "--statement-effort high" in command and "--proof-effort medium" in command


def test_an_effort_flag_needs_a_provider_that_carries_it(tmp_path, doubles, chat_server, capsys):
    server = chat_server(replies)
    pf = provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--proof-effort", "low")) == 2
    assert "anthropic_messages_api" in capsys.readouterr().err and server.requests == []


def test_the_chat_provider_sends_no_effort_at_all(tmp_path, doubles, chat_server):
    server = chat_server(replies)
    assert main(args(tmp_path, provider_file(tmp_path, server.base_url))) == 20
    assert all("output_config" not in r["body"] and "reasoning_effort" not in r["body"] for r in server.requests)


def test_large_output_needs_the_declaration_in_the_provider_file(tmp_path, doubles, chat_server):
    server = chat_server(native_replies)
    pf = native_provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--max-output-tokens", "64000")) == 2
    (tmp_path / "big").mkdir()
    pf2 = native_provider_file(tmp_path / "big", server.base_url, allow_large_output=True)
    assert main(args(tmp_path, pf2, "--max-output-tokens", "64000")) == 20
    assert {r["body"]["max_tokens"] for r in server.requests} == {64000}
    assert main(args(tmp_path, pf2, "--max-output-tokens", "64001")) == 2
