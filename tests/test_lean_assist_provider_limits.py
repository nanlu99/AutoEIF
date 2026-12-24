"""``lean-assist`` behind the Anthropic provider: a reply discarded at the byte limit, the accounting of calls whose usage is unknown,
the tiered price table, the one-line summary, the order of the printed estimate, the status of an attempt that never started and the
frozen definitions of the confirmation block.

Mocked transports only (a loopback server with a synthetic key, scripted doubles); Lean and the acceptance stage are doubles.
"""
from __future__ import annotations

import json

import pytest
from lean_assist_support import (
    FakeAccept,
    FakeLean,
    Router,
    good_script,
    kind_of,
    statement_part,
    system_result,
)
from test_assist_api_provider import FakeChatServer
from test_lean_assist_cli import args, native_provider_file, native_replies
from test_lean_assist_run_features import FAIL_REPLY, make

from autoeif.cli import main
from autoeif.lean_assist import cli as lcli
from autoeif.lean_assist import library, pricing, records
from autoeif.lean_assist.model import Meter, ModelCall, ProviderUnavailable
from autoeif.lean_assist.pricing import PriceError, Prices
from autoeif.lean_assist.statement import frozen_definitions, headline_text, prelude_text
from autoeif.runtime_providers import ProviderLimit

KEY = "sk-SYNTHETIC-unit-test-key-0123456789abcdefNEVERREAL"
THINKING = "private hidden reasoning. " * 12000          # about 300 KB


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


@pytest.fixture
def doubles(monkeypatch):
    """The pipeline, Lean and the acceptance replaced; the provider and the confirmation logic are the real ones."""
    state = {"system": system_result(), "lean": FakeLean(), "accept": FakeAccept()}
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    monkeypatch.setattr("autoeif.formal.requirement.require_lean", lambda *a, **k: None)
    monkeypatch.setattr(lcli, "_system_runner", lambda spec, d: state["system"])
    monkeypatch.setattr("autoeif.lean_assist.lean_io.compile_lean", lambda src, d, **kw: state["lean"](src, d, kw.get("name", "x")))
    monkeypatch.setattr("autoeif.lean_assist.accept.accept", lambda stmt, text, wd, **kw: state["accept"](stmt, text, wd, kw["reference_dump"]))
    return state


def big_body(*, usage_last=True):
    body = {"id": "m", "type": "message", "role": "assistant", "model": "claude-served-1", "stop_reason": "end_turn",
            "content": [{"type": "thinking", "thinking": THINKING}, {"type": "text", "text": "x"}],
            "usage": {"input_tokens": 1200, "output_tokens": 31000}}
    if not usage_last:
        body = {"usage": body.pop("usage"), **body}
    return body


def replies_with(big_kind, **kw):
    def respond(request):
        if kind_of(request["body"]["messages"][-1]["content"]) == big_kind:
            return 200, big_body(**kw), 0
        return native_replies(request)
    return respond


def kinds(server):
    return [kind_of(r["body"]["messages"][-1]["content"]) for r in server.requests]


def report(tmp_path):
    return json.loads((tmp_path / "out" / "report.json").read_text())["llm_lean"]


def cost_rows(tmp_path):
    path = tmp_path / "out" / "lean-assist" / "cost-ledger.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()]


# --- a reply discarded at the byte limit -----------------------------------------------------------------------
def test_a_proof_reply_over_the_byte_limit_stops_the_run_after_the_first_failure(tmp_path, doubles, chat_server, capsys):
    server = chat_server(replies_with("proof"))
    pf = native_provider_file(tmp_path, server.base_url, max_output_bytes=100_000, max_total_output_bytes=2_000_000)
    code = main(args(tmp_path, pf, "--yes", "--attempts", "3", "--max-rounds", "5"))
    captured = capsys.readouterr()
    assert code == 10 and kinds(server).count("proof") == 1
    llm = report(tmp_path)
    assert llm["reason_code"] == "PROVIDER_FAILURES" and llm["status"] == "NOT_PROVED"
    assert "api_reply_byte_limit" in llm["reason"] and "100000" in llm["reason"] and "bytes" in llm["reason"]
    for key in ("max_output_bytes", "max_total_output_bytes"):
        assert key in llm["hint"]
    assert "what to do:" in captured.out and "max_output_bytes" in captured.out
    assert not (tmp_path / "out" / "attempts" / "a2").exists() and len(llm["proof_attempts"]) == 1
    # the end of the discarded body carried the usage block: the call is priced from it
    row = cost_rows(tmp_path)[-1]
    assert row["prompt_tokens"] == 1200 and row["completion_tokens"] == 31000 and "usage_unknown" not in row
    assert "lower bound" not in captured.err


def test_a_statement_reply_over_the_byte_limit_stops_the_statement_stage(tmp_path, doubles, chat_server, capsys):
    server = chat_server(replies_with("statement"))
    pf = native_provider_file(tmp_path, server.base_url, max_output_bytes=100_000, max_total_output_bytes=2_000_000)
    assert main(args(tmp_path, pf)) == 21
    out = capsys.readouterr().out
    assert kinds(server) == ["statement"]
    llm = report(tmp_path)
    assert llm["reason_code"] == "PROVIDER_FAILURES" and "max_output_bytes" in llm["hint"] and "what to do:" in out


def test_a_reply_of_a_normal_size_with_hidden_reasoning_needs_no_extra_key(tmp_path, doubles, chat_server):
    server = chat_server(replies_with("proof"))
    path = tmp_path / "anthropic.json"
    path.write_text(json.dumps({
        "config": {"provider": "anthropic_messages_api", "requested_model": "claude-served-1", "api_base_url": server.base_url,
                   "api_key_env": "AUTOEIF_TEST_API_KEY", "max_calls": 40, "max_prompt_bytes": 900000,
                   "max_output_tokens": 64000, "allow_large_output": True, "temperature": None},
        "paths": {"scratch_root": str(tmp_path / "scratch")}, "ledger": str(tmp_path / "ledger.jsonl")}))
    assert main(args(tmp_path, path, "--yes", "--max-rounds", "2")) in (10, 12)
    assert "PROVIDER_FAILURES" not in json.dumps(report(tmp_path))
    assert "api_reply_byte_limit" not in (tmp_path / "ledger.jsonl").read_text()


# --- calls of unknown usage ------------------------------------------------------------------------------------
def test_a_discarded_call_with_no_readable_usage_is_a_lower_bound_and_counts_at_its_worst_case(tmp_path, doubles, chat_server, capsys):
    server = chat_server(replies_with("proof", usage_last=False))
    pf = native_provider_file(tmp_path, server.base_url, max_output_bytes=100_000, max_total_output_bytes=2_000_000)
    pf.write_text(json.dumps({**json.loads(pf.read_text()), "prices_usd_per_million_tokens": {"prompt": 3.0, "completion": 15.0}}))
    assert main(args(tmp_path, pf, "--yes")) == 10
    captured = capsys.readouterr()
    row = cost_rows(tmp_path)[-1]
    assert row["usage_unknown"] is True and row["prompt_tokens"] == 0 and row["worst_case_usd"] > 4096 * 15.0 / 1e6
    llm = report(tmp_path)
    total = llm["usage"]["run_total"]
    assert total["lower_bound"] is True and total["calls_with_unknown_usage"] == 1
    assert total["cost_usd_upper_bound"] > total["cost_usd"]
    assert "lower bound (1 call with unknown usage)" in captured.err
    md = (tmp_path / "out" / "report.md").read_text()
    assert "lower bound (1 call with unknown usage)" in md
    # a ceiling below that worst case stops the next invocation before any call is made
    before = len(server.requests)
    assert main(args(tmp_path, pf, "--yes", "--max-cost-usd", "0.05")) == 10
    assert len(server.requests) == before
    assert report(tmp_path)["reason_code"] == "COST_LIMIT" and "unknown usage" in report(tmp_path)["reason"]


def test_the_ceiling_counts_an_unknown_call_at_the_worst_case_of_the_price_table():
    meter = Meter(prices=Prices(3.0, 15.0), max_cost_usd=0.5)
    call = ModelCall(name="c", ok=False, usage_unknown=True, prompt_bytes=30_000, max_output_tokens=32_000, stage="proof")
    meter.book(call)
    assert call.worst_case_usd == pytest.approx((10_000 * 3.0 + 32_000 * 15.0) / 1e6)
    assert meter.spent_usd() == 0.0 and meter.committed_usd() == pytest.approx(call.worst_case_usd)
    with pytest.raises(ProviderUnavailable) as e:
        meter.check_ceiling()
    assert e.value.code == "COST_LIMIT" and "the worst case of 1 call with unknown usage" in str(e.value)
    # the committed total includes that worst case, so it is not called "spent" or a lower bound
    assert "USD committed: 0.0000 USD on calls of known usage" in str(e.value)
    assert "lower bound" not in str(e.value) and "USD spent" not in str(e.value)
    total = meter.run_total()
    assert total["lower_bound"] and total["calls_with_unknown_usage"] == 1 and total["cost_usd"] == 0.0


def test_the_unknown_calls_of_an_earlier_invocation_stay_in_the_ledger_and_the_ceiling(tmp_path):
    ledger = tmp_path / "cost-ledger.jsonl"
    first_meter = Meter(prices=Prices(3.0, 15.0), ledger=ledger)
    first_meter.book(ModelCall(name="a", ok=False, usage_unknown=True, prompt_bytes=3000, max_output_tokens=10_000))
    first_meter.book(ModelCall(name="b", ok=True, prompt_tokens=100, completion_tokens=50))
    again = Meter(prices=Prices(3.0, 15.0), max_cost_usd=0.1, ledger=ledger)
    assert again.unknown_calls() == 1 and again.spent_usd() == pytest.approx((100 * 3.0 + 50 * 15.0) / 1e6)
    assert again.committed_usd() > 0.15
    with pytest.raises(ProviderUnavailable):
        again.check_ceiling()


def test_a_known_call_is_not_marked_and_the_totals_carry_no_lower_bound(tmp_path):
    meter = Meter(prices=Prices(3.0, 15.0), ledger=tmp_path / "l.jsonl")
    call = ModelCall(name="a", ok=True, prompt_tokens=10, completion_tokens=5)
    meter.book(call)
    assert "usage_unknown" not in call.record() and "lower_bound" not in meter.run_total()
    assert "usage_unknown" not in json.loads((tmp_path / "l.jsonl").read_text())


# --- the price table's long-prompt tier ------------------------------------------------------------------------
TIER = {"prompt": 3.0, "completion": 15.0, "long_prompt": {"threshold_tokens": 100_000, "prompt": 6.0, "completion": 22.5}}


def test_the_long_prompt_tier_prices_the_whole_call():
    prices = pricing.parse_prices(TIER)
    assert prices.cost(100_000, 1000) == pytest.approx((100_000 * 3.0 + 1000 * 15.0) / 1e6)       # at the threshold: base prices
    assert prices.cost(100_001, 1000) == pytest.approx((100_001 * 6.0 + 1000 * 22.5) / 1e6)
    assert prices.record() == TIER and pricing.parse_prices({"prompt": 1, "completion": 2}).record() == {"prompt": 1.0, "completion": 2.0}
    assert Prices(3.0, 15.0).cost(10 ** 7, 0) == pytest.approx(30.0)


@pytest.mark.parametrize("bad", [
    {**TIER, "long_prompt": {"threshold_tokens": 0, "prompt": 1, "completion": 1}},
    {**TIER, "long_prompt": {"threshold_tokens": 1.5, "prompt": 1, "completion": 1}},
    {**TIER, "long_prompt": {"threshold_tokens": True, "prompt": 1, "completion": 1}},
    {**TIER, "long_prompt": {"threshold_tokens": 10, "prompt": 1}},
    {**TIER, "long_prompt": {"threshold_tokens": 10, "prompt": -1, "completion": 1}},
    {**TIER, "long_prompt": {"threshold_tokens": 10, "prompt": 1, "completion": 1, "extra": 1}},
    {**TIER, "long_prompt": 5}, {**TIER, "other": 1}, {"prompt": 1},
])
def test_a_bad_price_table_is_refused(bad):
    with pytest.raises(PriceError):
        pricing.parse_prices(bad)


def test_the_estimate_prices_each_call_with_its_own_tier():
    base = pricing.estimate_run(statement_prompt_bytes=3 * 90_000, review_prompt_bytes=3 * 10_000, proof_prompt_bytes=3 * 99_000,
                                max_rounds=3, max_output_tokens=1000, include_statement=False, prices=Prices(3.0, 15.0))
    tiered = pricing.estimate_run(statement_prompt_bytes=3 * 90_000, review_prompt_bytes=3 * 10_000, proof_prompt_bytes=3 * 99_000,
                                  max_rounds=3, max_output_tokens=1000, include_statement=False, prices=pricing.parse_prices(TIER))
    # rounds start at 99000, 101000, 103000 prompt tokens: the second and third are above the threshold
    assert tiered["worst_case"]["prompt_tokens"] == base["worst_case"]["prompt_tokens"]
    expected = sum(Prices(3.0, 15.0).cost(p, 1000) for p in (99_000,)) + sum(pricing.parse_prices(TIER).cost(p, 1000)
                                                                              for p in (101_000, 103_000))
    assert tiered["worst_case"]["usd"] == pytest.approx(round(expected, 4), abs=1e-4)
    assert tiered["worst_case"]["usd"] > base["worst_case"]["usd"]


def test_the_ledger_prices_each_call_with_its_own_tier(tmp_path):
    prices = pricing.parse_prices(TIER)
    meter = Meter(prices=prices, ledger=tmp_path / "l.jsonl")
    meter.book(ModelCall(name="short", ok=True, prompt_tokens=50_000, completion_tokens=1000))
    meter.book(ModelCall(name="long", ok=True, prompt_tokens=150_000, completion_tokens=1000))
    rows = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text().splitlines()]
    assert rows[0]["cost_usd"] == pytest.approx((50_000 * 3.0 + 1000 * 15.0) / 1e6)
    assert rows[1]["cost_usd"] == pytest.approx((150_000 * 6.0 + 1000 * 22.5) / 1e6)
    assert meter.spent_usd() == pytest.approx(rows[0]["cost_usd"] + rows[1]["cost_usd"])
    again = Meter(prices=prices, ledger=tmp_path / "l.jsonl")
    assert again.spent_usd() == pytest.approx(meter.spent_usd(), rel=1e-6)


def test_a_tiered_price_table_is_read_from_the_provider_file(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"config": {}, "prices_usd_per_million_tokens": TIER}))
    prices, text = pricing.split_provider_file(str(f))
    assert prices == pricing.parse_prices(TIER) and "prices_usd" not in text


# --- the summary line and the order of the estimate -------------------------------------------------------------
def test_the_last_line_on_stderr_summarises_the_invocation(tmp_path, doubles, chat_server, capsys):
    server = chat_server(native_replies)
    pf = native_provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--yes")) == 12
    last = capsys.readouterr().err.strip().splitlines()[-1]
    assert last == ("lean-assist: status PROVED, exit 12; this invocation: 5 calls, 25 prompt and 15 completion tokens, "
                    "cost unknown: no price table")
    server2 = chat_server(native_replies)
    (tmp_path / "p").mkdir()
    pf2 = native_provider_file(tmp_path / "p", server2.base_url)
    pf2.write_text(json.dumps({**json.loads(pf2.read_text()), "prices_usd_per_million_tokens": {"prompt": 3.0, "completion": 15.0}}))
    assert main(args(tmp_path / "p", pf2, "--yes")) == 12
    last = capsys.readouterr().err.strip().splitlines()[-1]
    assert last.startswith("lean-assist: status PROVED, exit 12; this invocation: 5 calls, 25 prompt and 15 completion tokens, ")
    assert last.endswith("USD") and "lower bound" not in last


def test_the_summary_of_a_continued_run_adds_the_run_directory(tmp_path, doubles, chat_server, capsys):
    server = chat_server(native_replies)
    pf = native_provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf, "--statement-only")) == 20
    sha = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("statement sha256:")][0].split()[2]
    assert main(args(tmp_path, pf, "--confirm-statement", sha)) == 0
    captured = capsys.readouterr()
    last = captured.err.strip().splitlines()[-1]
    assert last.startswith("lean-assist: status PROVED, exit 0; this invocation: 1 calls, ") and "run directory: 5 calls" in last
    # the estimate of the proof stage follows the confirmation and comes before anything else of the proof stage
    out = captured.out
    assert out.index("confirmed by you (--confirm-statement)") < out.index("Estimate for the proof stage")


def test_the_summary_says_when_no_model_call_was_made(tmp_path, doubles, chat_server, capsys):
    doubles["system"].verdict = "FORMALLY_VERIFIED"
    server = chat_server(native_replies)
    pf = native_provider_file(tmp_path, server.base_url)
    assert main(args(tmp_path, pf)) == 3
    assert capsys.readouterr().err.strip().splitlines()[-1] == "lean-assist: status NOT_RUN, exit 3; no model call was made"


# --- an attempt that stopped before its first round -------------------------------------------------------------
def test_an_attempt_that_never_reached_its_first_round_is_marked_not_started(tmp_path):
    provider = Router(good_script(proof=[FAIL_REPLY, ProviderLimit("max_calls reached")]))
    sp = make(tmp_path, provider, rounds=1, attempts=2)
    out = sp.run()
    sha = out.report["llm_lean"]["statement"]["sha256"]
    done = make(tmp_path, provider, rounds=1, attempts=2, confirm=sha).run()
    attempts = done.report["llm_lean"]["proof_attempts"]
    assert [a["status"] for a in attempts] == [records.NOT_PROVED, records.NOT_STARTED]
    assert attempts[1]["rounds_used"] == 0 and attempts[1]["reason_code"] == "PROVIDER_UNAVAILABLE"
    saved = json.loads((tmp_path / "out" / "attempts" / "a2" / "record.json").read_text())
    assert saved["status"] == records.NOT_STARTED
    assert "NOT_STARTED" in done.markdown


# --- the frozen definitions a statement names --------------------------------------------------------------------
def test_the_recorded_statement_names_the_frozen_path_definition():
    defs = frozen_definitions(headline_text(statement_part()), [("frozen prelude", prelude_text())])
    assert [d.name for d in defs] == ["AutoEIF.PsiDeriv.affinePath"]
    assert defs[0].source == "frozen prelude"
    assert defs[0].text.startswith("noncomputable def affinePath (P : Measure Ω) (s : Ω → ℝ) (t : ℝ) : Measure Ω :=")
    assert "withDensity" in defs[0].text and "/--" not in defs[0].text and "affine_density" not in defs[0].text


def test_the_definitions_are_found_by_identifier_namespace_and_keyword():
    block = ("namespace A.B\n\nvariable {X : Type*}\n\n/-- doc -/\nnoncomputable def foo (x : X) : X :=\n  x\n\n"
             "section S\n\nabbrev bar := 1\n\nend S\n\nnamespace C\ndef baz : Nat :=\n  (1 +\n   2)\nend C\n\n"
             "theorem lemma1 : True := trivial\n\nend A.B\n\ndef outside := 0\n")
    sources = [("frozen prelude", block), ("frozen library block `L`", "def lib_only : Nat := 3\n")]
    head = "theorem eif_certificate (h : A.B.foo = 1) (g : C.baz = bar) (k : lib_only = outside) (x y : Nat) : lemma1 = ab"
    names = [(d.name, d.source) for d in frozen_definitions(head, sources)]
    assert names == [("A.B.foo", "frozen prelude"), ("A.B.C.baz", "frozen prelude"), ("A.B.bar", "frozen prelude"),
                     ("lib_only", "frozen library block `L`"), ("outside", "frozen prelude")]
    baz = [d for d in frozen_definitions(head, sources) if d.name == "A.B.C.baz"][0]
    assert baz.text == "def baz : Nat :=\n  (1 +\n   2)"
    assert frozen_definitions("theorem t (foo : Nat) : foo = 1", sources, exclude=["foo"]) == []   # a binder named like a definition
    assert frozen_definitions("theorem t (x ab : Nat) : x = ab", sources) == []                    # short names never match
    long = "namespace N\ndef f : Nat :=\n" + "".join(f"  line{i}\n" for i in range(20)) + "end N\n"
    shown = frozen_definitions("theorem t : N.f = 1", [("p", long)])[0].text.split("\n")
    assert shown[0] == "def f : Nat :=" and shown[-1] == "  ..." and len(shown) == 9


def test_a_definition_of_the_library_block_is_listed_with_its_source():
    lib = library.load_library()
    defs = frozen_definitions("theorem eif_certificate : AffChain.expectileScore (3/4) 1 2 = 0",
                              [("frozen prelude", prelude_text()), (f"frozen library block `{lib.name}`", lib.text)])
    assert [d.name for d in defs] == ["AffChain.expectileScore"] and defs[0].source == f"frozen library block `{lib.name}`"


def test_the_confirmation_block_and_the_report_show_the_definitions(tmp_path):
    run = make(tmp_path, Router(good_script()))
    out = run.run()
    text = "\n".join(run.said)
    assert "Definitions used by the statement (frozen prelude;" in text
    assert "AutoEIF.PsiDeriv.affinePath" in text and "| noncomputable def affinePath" in text
    assert text.index("Definitions used by the statement") < text.index("The Lean text the model wrote")
    saved = out.report["llm_lean"]["statement"]["frozen_definitions"]
    assert [d["name"] for d in saved] == ["AutoEIF.PsiDeriv.affinePath"]
    assert "### Definitions used by the statement" in out.markdown and "AutoEIF.PsiDeriv.affinePath" in out.markdown


def test_a_statement_that_names_no_frozen_definition_prints_no_such_section(tmp_path):
    part = statement_part().replace("AutoEIF.PsiDeriv.affinePath", "myPath")
    run = make(tmp_path, Router(good_script()))
    shown = run._frozen_definitions(part, {"binders": []})
    assert shown == []
