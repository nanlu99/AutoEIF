"""``autoeif lean-assist`` options through the CLI: validation, the price table of the provider file, the cost ceiling, proof
attempts, statement-only runs and statement candidates, behind the real ``openai_compatible_api`` provider (a loopback chat
server with recorded replies and a synthetic key). Lean and the pipeline are replaced by doubles."""
from __future__ import annotations

import json
import re
import shlex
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
from test_assist_api_provider import FakeChatServer, _completion

from autoeif import cli
from autoeif.cli import main
from autoeif.lean_assist import cli as lcli

KEY = "sk-SYNTHETIC-unit-test-key-0123456789abcdefNEVERREAL"
ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "examples" / "specs" / "nonparametric_mean.json"
PRICES = {"prompt": 3.0, "completion": 15.0}


@pytest.fixture
def server_factory():
    servers = []

    def start(respond):
        server = FakeChatServer(respond)
        servers.append(server)
        return server
    yield start
    for server in servers:
        server.close()


@pytest.fixture
def doubles(monkeypatch):
    state = {"system": system_result(), "lean": FakeLean(), "accept": FakeAccept()}
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    monkeypatch.setattr("autoeif.formal.requirement.require_lean", lambda *a, **k: None)
    monkeypatch.setattr(lcli, "_system_runner", lambda spec, d: state["system"])
    monkeypatch.setattr("autoeif.lean_assist.lean_io.compile_lean", lambda src, d, **kw: state["lean"](src, d, kw.get("name", "x")))
    monkeypatch.setattr("autoeif.lean_assist.accept.accept", lambda stmt, text, wd, **kw: state["accept"](stmt, text, wd, kw["reference_dump"]))
    return state


def provider_file(tmp_path, base_url, prices=None, **config):
    path = tmp_path / "provider.json"
    body = {"config": {"provider": "openai_compatible_api", "requested_model": "served-model-1", "api_base_url": base_url,
                       "api_key_env": "AUTOEIF_TEST_API_KEY", "max_calls": 60, "max_prompt_bytes": 900000,
                       "max_output_bytes": 400000, "max_total_output_bytes": 4000000, "max_output_tokens": 4096, **config},
            "paths": {"scratch_root": str(tmp_path / "scratch")}, "ledger": str(tmp_path / "ledger.jsonl")}
    if prices is not None:
        body["prices_usd_per_million_tokens"] = prices
    path.write_text(json.dumps(body))
    return path


def replies(request):
    prompt = request["body"]["messages"][-1]["content"]
    text = {"statement": lean_block(statement_part()), "sanity": SANITY_SOUND, "reading": READING,
            "fidelity": fixture("fidelity.txt"), "proof": proof_reply(lemmas(), proof_body())}.get(kind_of(prompt), "?")
    return 200, _completion(text), 0


def kinds(server):
    return [kind_of(r["body"]["messages"][-1]["content"]) for r in server.requests]


def args(tmp_path, pf, *extra):
    return ["lean-assist", "--spec", str(SPEC), "--provider-config", str(pf), "--out-dir", str(tmp_path / "out"), *extra]


def report(tmp_path):
    return json.loads((tmp_path / "out" / "report.json").read_text())["llm_lean"]


def printed_commands(text):
    return [ln[ln.index("autoeif lean-assist"):].strip() for ln in text.splitlines() if "autoeif lean-assist" in ln]


# ---------------------------------------------------------------------------------------------
# help and option validation
# ---------------------------------------------------------------------------------------------
def test_the_help_lists_the_new_options_and_reason_codes():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if getattr(a, "choices", None) and "lean-assist" in a.choices)
    text = sub.choices["lean-assist"].format_help()
    for token in ("--statement-only", "--statement-candidates", "--attempts", "--stall-rounds", "--deferral-rounds", "--false-rounds",
                  "--max-cost-usd", "prices_usd_per_million_tokens", "OUTPUT_LIMIT_LOOP", "DEFERRED_CORE_LEMMA",
                  "STATEMENT_CLAIMED_FALSE", "COST_LIMIT"):
        assert token in text, token
    for code in ("0   a proof was accepted", "3   not run", "10  no proof", "12  a proof was accepted, but", "15  Lean",
                 "20  the statement was written", "21  no statement"):
        assert code in text, code


@pytest.mark.parametrize("flags", [
    ("--attempts", "0"), ("--attempts", "9"), ("--statement-candidates", "0"), ("--statement-candidates", "5"),
    ("--stall-rounds", "-1"), ("--stall-rounds", "101"), ("--deferral-rounds", "-1"), ("--deferral-rounds", "101"),
    ("--false-rounds", "-1"), ("--false-rounds", "101"), ("--max-cost-usd", "0"), ("--max-cost-usd", "-1"),
    ("--max-cost-usd", "nan"), ("--max-cost-usd", "inf"), ("--statement-candidates", "2", "--yes"),
])
def test_an_out_of_range_option_is_a_usage_error(tmp_path, flags):
    pf = tmp_path / "p.json"
    pf.write_text("{}")
    assert main(args(tmp_path, pf, *flags)) == 2


@pytest.mark.parametrize("extra", [("--yes",), ("--confirm-statement", "a" * 64)])
def test_statement_only_excludes_confirmation(tmp_path, extra):
    pf = tmp_path / "p.json"
    pf.write_text("{}")
    with pytest.raises(SystemExit) as e:
        main(args(tmp_path, pf, "--statement-only", *extra))
    assert e.value.code == 2


def test_the_boundary_values_of_the_options_are_accepted(tmp_path, doubles, server_factory):
    server = server_factory(replies)
    pf = provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--attempts", "8", "--statement-candidates", "1", "--stall-rounds", "0", "--deferral-rounds", "100",
                     "--false-rounds", "0")) == 20


# ---------------------------------------------------------------------------------------------
# the price table and the ceiling
# ---------------------------------------------------------------------------------------------
def test_a_ceiling_without_a_price_table_is_refused_before_anything_is_asked(tmp_path, doubles, server_factory, capsys):
    server = server_factory(replies)
    pf = provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--max-cost-usd", "1")) == 2
    err = capsys.readouterr().err
    assert "--max-cost-usd needs a price table" in err and "prices_usd_per_million_tokens" in err and "ships no prices" in err
    assert server.requests == [] and not (tmp_path / "out").exists()


@pytest.mark.parametrize("table", [{"prompt": -1.0, "completion": 1.0}, {"prompt": 1.0}, {"prompt": "x", "completion": 1.0},
                                   {"prompt": 1.0, "completion": 2.0, "cached": 0.1}, [1, 2]])
def test_a_bad_price_table_is_a_usage_error(tmp_path, doubles, server_factory, capsys, table):
    server = server_factory(replies)
    pf = provider_file(tmp_path, server.base_url, prices=table)
    assert main(args(tmp_path, pf)) == 2
    assert "prices_usd_per_million_tokens" in capsys.readouterr().err and server.requests == []


def test_the_provider_loader_alone_does_not_accept_the_price_key(tmp_path, server_factory):
    from autoeif.execution_cli import _provider

    pf = provider_file(tmp_path, server_factory(replies).base_url, prices=PRICES)
    with pytest.raises(ValueError):
        _provider(str(pf), "deterministic-first")


def test_a_price_table_is_stripped_before_the_provider_is_loaded_and_prices_the_run(tmp_path, doubles, server_factory, capsys):
    server = server_factory(replies)
    pf = provider_file(tmp_path, server.base_url, prices=PRICES)
    assert main(args(tmp_path, pf)) == 20
    out = capsys.readouterr().out
    assert "Estimate for this run" in out and "USD" in out
    llm = report(tmp_path)
    total = llm["usage"]["run_total"]
    assert total["calls"] == 4 and total["prompt_tokens"] == 28 and total["completion_tokens"] == 12
    assert total["cost_usd"] == pytest.approx((28 * 3.0 + 12 * 15.0) / 1_000_000)
    assert llm["run_record"]["prices_usd_per_million_tokens"] == PRICES
    assert llm["cost_estimate"]["worst_case"]["usd"] > 0
    assert json.loads(pf.read_text())["prices_usd_per_million_tokens"] == PRICES      # the file itself is untouched


def test_without_a_price_table_tokens_and_calls_are_reported(tmp_path, doubles, server_factory, capsys):
    server = server_factory(replies)
    assert main(args(tmp_path, provider_file(tmp_path, server.base_url))) == 20
    assert "no price table in the provider file" in capsys.readouterr().out
    total = report(tmp_path)["usage"]["run_total"]
    assert total == {"calls": 4, "prompt_tokens": 28, "completion_tokens": 12}


def test_the_ceiling_ends_a_run_with_cost_limit_and_exit_10(tmp_path, doubles, server_factory):
    def respond(request):
        status, body, delay = replies(request)
        body["usage"] = {"prompt_tokens": 1000, "completion_tokens": 500}
        return status, body, delay
    server = server_factory(respond)
    pf = provider_file(tmp_path, server.base_url, prices=PRICES)
    one_call = (1000 * 3.0 + 500 * 15.0) / 1_000_000
    assert main(args(tmp_path, pf)) == 20
    sha = report(tmp_path)["statement"]["sha256"]
    assert kinds(server) == ["statement", "sanity", "reading", "fidelity"]
    ceiling = f"{3.9 * one_call:.6f}"                          # the statement stage has spent more than this
    assert main(args(tmp_path, pf, "--confirm-statement", sha, "--max-cost-usd", ceiling)) == 10
    llm = report(tmp_path)
    assert llm["reason_code"] == "COST_LIMIT" and "cost ceiling" in llm["reason"]
    assert kinds(server) == ["statement", "sanity", "reading", "fidelity"]      # the ceiling is checked before every call
    assert llm["status"] == "NOT_PROVED"


def test_the_statement_stage_stops_at_the_ceiling_and_the_run_ends_with_the_reason(tmp_path, doubles, server_factory):
    def respond(request):
        status, body, delay = replies(request)
        body["usage"] = {"prompt_tokens": 1000, "completion_tokens": 500}
        return status, body, delay
    server = server_factory(respond)
    pf = provider_file(tmp_path, server.base_url, prices=PRICES)
    assert main(args(tmp_path, pf, "--max-cost-usd", "0.0001")) == 21
    llm = report(tmp_path)
    assert kinds(server) == ["statement"] and llm["reason_code"] == "COST_LIMIT" and "statement" not in llm


def test_the_continue_command_keeps_the_new_flags_and_not_the_statement_only_flag(tmp_path, doubles, server_factory, capsys):
    server = server_factory(replies)
    pf = provider_file(tmp_path, server.base_url, prices=PRICES)
    flags = ("--attempts", "3", "--stall-rounds", "2", "--deferral-rounds", "5", "--false-rounds", "0", "--max-cost-usd", "5")
    assert main(args(tmp_path, pf, *flags)) == 20
    command = printed_commands(capsys.readouterr().out)[0]
    for part in ("--attempts 3", "--stall-rounds 2", "--deferral-rounds 5", "--false-rounds 0", "--max-cost-usd 5"):
        assert part in command, part
    assert "--statement-only" not in command and "--statement-candidates" not in command
    assert main(shlex.split(command)[1:]) == 0
    llm = report(tmp_path)
    assert llm["guards"] == {"stall_rounds": 2, "deferral_rounds": 5, "false_rounds": 0}
    assert llm["run_record"]["flags"]["attempts"] == 3 and len(llm["proof_attempts"]) == 1


# ---------------------------------------------------------------------------------------------
# attempts, statement-only, candidates
# ---------------------------------------------------------------------------------------------
def test_attempts_run_until_one_is_accepted(tmp_path, doubles, server_factory):
    state = {"proof": 0}

    def respond(request):
        if kind_of(request["body"]["messages"][-1]["content"]) == "proof":
            state["proof"] += 1
            if state["proof"] == 1:
                return 200, _completion(proof_reply("lemma q : True := trivial", "BAD_x")), 0
        return replies(request)
    server = server_factory(respond)
    pf = provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--yes", "--attempts", "3", "--max-rounds", "1")) == 12
    llm = report(tmp_path)
    assert [a["status"] for a in llm["proof_attempts"]] == ["NOT_PROVED", "PROVED"]
    assert (tmp_path / "out" / "attempts" / "a1" / "record.json").is_file() and not (tmp_path / "out" / "attempts" / "a3").exists()
    assert kinds(server).count("proof") == 2


def test_statement_only_prints_the_statement_and_starts_no_proof_stage(tmp_path, doubles, server_factory, capsys):
    server = server_factory(replies)
    pf = provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--statement-only")) == 20
    out = capsys.readouterr().out
    assert re.search(r"statement sha256: [0-9a-f]{64}", out) and "--statement-only" in out
    assert kinds(server) == ["statement", "sanity", "reading", "fidelity"]
    assert report(tmp_path)["reason_code"] == "STATEMENT_ONLY"


def test_statement_candidates_are_shown_and_one_is_confirmed_by_its_hash(tmp_path, doubles, server_factory, capsys):
    count = {"statement": 0}
    variant = "-- second formulation\n" + statement_part()

    def respond(request):
        if kind_of(request["body"]["messages"][-1]["content"]) == "statement":
            count["statement"] += 1
            return 200, _completion(lean_block(variant if count["statement"] == 2 else statement_part())), 0
        return replies(request)
    server = server_factory(respond)
    pf = provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--statement-candidates", "2")) == 20
    out = capsys.readouterr().out
    cands = report(tmp_path)["candidates"]
    assert len(cands) == 2 and cands[0]["sha256"] != cands[1]["sha256"]
    assert "candidate 1: sha256" in out and "candidate 2: sha256" in out
    assert "proof" not in kinds(server) and kinds(server).count("statement") == 2
    command = [c for c in printed_commands(out) if cands[1]["sha256"] in c][0]
    assert "--statement-candidates" not in command
    assert main(shlex.split(command)[1:]) == 0
    llm = report(tmp_path)
    assert llm["statement"]["sha256"] == cands[1]["sha256"] and llm["status"] == "PROVED"
    assert kinds(server).count("proof") == 1
