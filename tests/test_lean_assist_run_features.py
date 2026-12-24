"""``lean-assist`` run features without Lean and without a network: the run record, the cost accounting, the proof attempts,
statement-only runs, several statement candidates and the path of a prover that reports the statement false.

The provider is a scripted double replying with recorded model outputs; the Lean compile and the acceptance stage are doubles.
"""
from __future__ import annotations

import json

import pytest
from lean_assist_support import (
    SANITY_DEFECT,
    SANITY_SOUND,
    FakeAccept,
    FakeLean,
    Router,
    good_script,
    lean_block,
    proof_reply,
    spec_pair,
    statement_part,
    system_result,
)

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.lean_assist import library, pricing, prompts, records
from autoeif.lean_assist.pricing import PriceError, Prices
from autoeif.lean_assist.run import LeanAssistRun, Options
from autoeif.runtime_providers import ProviderLimit

PRICES = Prices(3.0, 15.0)
# every double reply carries 100 prompt tokens and 20 completion tokens: 600 millionths of a USD at PRICES per call
CALL_USD = (100 * 3.0 + 20 * 15.0) / 1_000_000
STATEMENT_CALLS = 4          # statement, counterexample check, reading, review


def make(tmp_path, provider, *, rounds=5, confirm=None, yes=False, bundle=False, prices=None, efforts=None, accept=None,
         lean=None, library_arg=None, use_manifest=True, system=None, **opts):
    sp, raw = spec_pair("nonparametric_mean")
    said: list = []
    run = LeanAssistRun(
        sp, spec_raw=raw, out_dir=tmp_path / "out", provider=provider,
        system_runner=(lambda s, d: system or system_result()), compile_fn=lean or FakeLean(),
        accept_fn=accept or FakeAccept(),
        options=Options(max_rounds=rounds, toolchain="leanprover/lean4:v4.29.1", bundle=bundle, **opts),
        confirm_sha=confirm, yes=yes, continue_command=lambda sha: f"autoeif lean-assist --confirm-statement {sha}",
        out=said.append, log=lambda m: None, config=DEFAULT_CONFIG, prices=prices, efforts=efforts,
        library=library_arg, use_library_manifest=use_manifest)
    run.said = said
    return run


def first(tmp_path, provider, **kw):
    return make(tmp_path, provider, **kw).run()


def sha_of(outcome):
    return outcome.report["llm_lean"]["statement"]["sha256"]


def variant_part(tag="variant"):
    return f"-- {tag}\n" + statement_part()


FAIL_REPLY = proof_reply("lemma q : True := trivial", "BAD_x")


# ---------------------------------------------------------------------------------------------
# the run record and the refusal to continue a run directory with other prompts or another library
# ---------------------------------------------------------------------------------------------
def test_the_report_records_the_prompt_version_library_provider_effort_flags_and_lean_revisions(tmp_path):
    provider = Router(good_script())
    out = first(tmp_path, provider, efforts={"statement": "medium", "proof": "low"}, attempts=2, stall_rounds=2, max_cost_usd=None)
    rec = out.report["llm_lean"]["run_record"]
    lib = library.load_library()
    assert rec["prompt_version"] == prompts.PROMPT_VERSION
    assert rec["library"] == {"name": lib.name, "version": lib.version, "source": lib.source, "sha256": lib.sha256}
    assert rec["provider"] == {"kind": "openai_compatible_api", "requested_model": "fake-model", "resolved_models": ["fake-model"]}
    assert rec["reasoning_effort"] == {"statement": "medium", "proof": "low"}
    assert rec["flags"]["attempts"] == 2 and rec["flags"]["stall_rounds"] == 2 and rec["flags"]["confirmation"] == "none"
    assert rec["flags"]["max_rounds"] == 5 and rec["flags"]["statement_only"] is False
    assert rec["lean"] == {"toolchain": DEFAULT_CONFIG.toolchain, "mathlib_rev": DEFAULT_CONFIG.mathlib_rev,
                           "statlean_rev": DEFAULT_CONFIG.statlean_rev}
    saved = json.loads((tmp_path / "out" / "lean-assist" / "statement.json").read_text())
    assert saved["run_record"]["prompt_version"] == prompts.PROMPT_VERSION
    assert "run record" in out.markdown and lib.sha256 in out.markdown


def test_the_run_record_of_a_proof_run_names_the_confirmation_mode(tmp_path):
    provider = Router(good_script())
    sha = sha_of(first(tmp_path, provider))
    out = first(tmp_path, provider, confirm=sha)
    assert out.report["llm_lean"]["run_record"]["flags"]["confirmation"] == "confirm-statement"
    unattended = first(tmp_path / "u", Router(good_script()), yes=True)
    assert unattended.report["llm_lean"]["run_record"]["flags"]["confirmation"] == "yes"


def test_the_bundle_manifest_carries_the_run_record(tmp_path):
    provider = Router(good_script())
    sha = sha_of(first(tmp_path, provider, bundle=True, efforts={"statement": "medium", "proof": "low"}))
    first(tmp_path, provider, bundle=True, confirm=sha, efforts={"statement": "medium", "proof": "low"})
    m = json.loads((tmp_path / "out" / "bundle" / "manifest.json").read_text())
    lib = library.load_library()
    assert m["prompt_version"] == prompts.PROMPT_VERSION and m["provider_kind"] == "openai_compatible_api"
    assert m["provider_model"] == "fake-model" and m["resolved_models"] == ["fake-model"]
    assert m["reasoning_effort"] == {"statement": "medium", "proof": "low"}
    assert m["library_sha256"] == lib.sha256 and m["library_name"] == lib.name
    assert m["statlean_rev"] == DEFAULT_CONFIG.statlean_rev and m["lean_toolchain"] == DEFAULT_CONFIG.toolchain
    assert m["run_record"]["flags"]["confirmation"] == "confirm-statement"
    assert m["model"] != "fake-model"                                    # the statistical model keeps its own key


def _edit_statement_json(tmp_path, change):
    f = tmp_path / "out" / "lean-assist" / "statement.json"
    rec = json.loads(f.read_text())
    change(rec)
    f.write_text(json.dumps(rec))


def test_a_run_directory_made_with_another_prompt_version_is_not_continued(tmp_path):
    provider = Router(good_script())
    sha = sha_of(first(tmp_path, provider))
    _edit_statement_json(tmp_path, lambda r: r.update(prompt_version="lean_assist_v0"))
    run = make(tmp_path, provider, confirm=sha)
    out = run.run()
    assert out.exit_code == 2 and "proof" not in provider.kinds
    text = "\n".join(run.said)
    assert "lean_assist_v0" in text and prompts.PROMPT_VERSION in text and "new --out-dir" in text


def test_a_run_directory_made_with_another_library_hash_is_not_continued(tmp_path):
    provider = Router(good_script())
    sha = sha_of(first(tmp_path, provider))
    _edit_statement_json(tmp_path, lambda r: r["library"].update(sha256="0" * 64))
    run = make(tmp_path, provider, confirm=sha)
    assert run.run().exit_code == 2 and "proof" not in provider.kinds
    assert "library" in "\n".join(run.said)


def test_a_run_directory_made_with_a_library_is_not_continued_without_one(tmp_path):
    provider = Router(good_script())
    sha = sha_of(first(tmp_path, provider))
    out = make(tmp_path, provider, confirm=sha, library_arg=None, use_manifest=False).run()
    assert out.exit_code == 2 and "proof" not in provider.kinds


def test_the_same_prompt_version_and_library_continue_normally(tmp_path):
    provider = Router(good_script())
    sha = sha_of(first(tmp_path, provider))
    assert first(tmp_path, provider, confirm=sha).exit_code == 0


# ---------------------------------------------------------------------------------------------
# the price table, the estimate, the running cost, the ceiling
# ---------------------------------------------------------------------------------------------
def test_the_price_table_is_validated():
    assert pricing.parse_prices({"prompt": 3, "completion": 15.5}) == Prices(3.0, 15.5)
    for bad in ({}, {"prompt": 1}, {"prompt": 1, "completion": 2, "cached": 3}, {"prompt": -1, "completion": 2},
                {"prompt": "1", "completion": 2}, {"prompt": True, "completion": 2}, {"prompt": float("inf"), "completion": 2}, [1, 2]):
        with pytest.raises(PriceError):
            pricing.parse_prices(bad)


def test_the_price_table_is_split_off_the_provider_file(tmp_path):
    f = tmp_path / "p.json"
    base = {"config": {"provider": "x"}, "paths": {}, "ledger": "l"}
    f.write_text(json.dumps(base))
    assert pricing.split_provider_file(str(f)) == (None, None)
    f.write_text(json.dumps({**base, pricing.PRICES_KEY: {"prompt": 1, "completion": 2}}))
    prices, text = pricing.split_provider_file(str(f))
    assert prices == Prices(1.0, 2.0) and json.loads(text) == base
    f.write_text(json.dumps({**base, pricing.PRICES_KEY: {"prompt": 1}}))
    with pytest.raises(PriceError):
        pricing.split_provider_file(str(f))


def test_the_estimate_has_a_typical_and_a_worst_case_and_dollars_only_with_prices():
    kw = dict(statement_prompt_bytes=60000, review_prompt_bytes=30000, proof_prompt_bytes=100000, max_rounds=20,
              max_output_tokens=32768)
    plain = pricing.estimate_run(**kw)
    priced = pricing.estimate_run(**kw, prices=PRICES)
    assert "usd" not in plain["typical"] and "usd" not in plain["worst_case"] and plain["assumptions"]["priced"] is False
    assert priced["worst_case"]["usd"] > priced["typical"]["usd"] > 0 and priced["assumptions"]["priced"] is True
    assert plain["worst_case"]["calls"] > plain["typical"]["calls"]
    assert plain["worst_case"]["completion_tokens"] > plain["typical"]["completion_tokens"]
    more = pricing.estimate_run(**kw, attempts=3, candidates=2)
    assert more["worst_case"]["calls"] > plain["worst_case"]["calls"]
    only_statement = pricing.estimate_run(**kw, include_proof=False)
    assert only_statement["worst_case"]["calls"] == pricing.WORST_STATEMENT_CALLS
    assert "no price table" in pricing.describe(plain) and "no price table" not in pricing.describe(priced)


def test_without_a_price_table_tokens_and_calls_are_reported_and_no_cost(tmp_path):
    out = first(tmp_path, Router(good_script()))
    usage = out.report["llm_lean"]["usage"]
    assert usage["calls"] == STATEMENT_CALLS and usage["prompt_tokens"] == 400 and usage["completion_tokens"] == 80
    assert usage["run_total"] == {"calls": STATEMENT_CALLS, "prompt_tokens": 400, "completion_tokens": 80}
    assert "prices_usd_per_million_tokens" not in usage
    est = out.report["llm_lean"]["cost_estimate"]
    assert "usd" not in est["typical"] and "usd" not in est["worst_case"]
    rows = [json.loads(x) for x in (tmp_path / "out" / "lean-assist" / "cost-ledger.jsonl").read_text().splitlines()]
    assert len(rows) == STATEMENT_CALLS and all("cost_usd" not in r for r in rows)
    assert "no cost is reported" in out.markdown


def test_a_price_table_gives_the_estimate_the_running_cost_and_a_ledger(tmp_path):
    run = make(tmp_path, Router(good_script()), prices=PRICES)
    out = run.run()
    llm = out.report["llm_lean"]
    assert llm["usage"]["run_total"]["cost_usd"] == pytest.approx(STATEMENT_CALLS * CALL_USD)
    assert llm["usage"]["prices_usd_per_million_tokens"] == {"prompt": 3.0, "completion": 15.0}
    est = llm["cost_estimate"]
    assert est["worst_case"]["usd"] > est["typical"]["usd"] > 0
    rows = [json.loads(x) for x in (tmp_path / "out" / "lean-assist" / "cost-ledger.jsonl").read_text().splitlines()]
    assert [r["call"] for r in rows][0] == "statement-1" and len(rows) == STATEMENT_CALLS
    assert rows[-1]["running_total_usd"] == pytest.approx(STATEMENT_CALLS * CALL_USD)
    assert all(r["cost_usd"] == pytest.approx(CALL_USD) for r in rows)
    text = "\n".join(run.said)
    assert "Estimate for this run" in text and "worst case" in text and "USD" in text
    assert "USD (from the price table" in out.markdown
    calls = json.loads((tmp_path / "out" / "lean-assist" / "statement.json").read_text())["calls"]
    assert all(c["cost_usd"] == pytest.approx(CALL_USD) for c in calls)


def test_the_estimate_before_the_statement_stage_names_the_proof_stage_only_with_proof(tmp_path):
    run = make(tmp_path, Router(good_script()), prices=PRICES, attempts=2)
    run.run()
    text = "\n".join(run.said)
    assert "up to 2 proof attempt(s)" in text and "Estimate for the proof stage" in text


def test_the_run_total_continues_across_invocations(tmp_path):
    provider = Router(good_script())
    sha = sha_of(first(tmp_path, provider, prices=PRICES))
    out = first(tmp_path, provider, prices=PRICES, confirm=sha)
    total = out.report["llm_lean"]["usage"]["run_total"]
    assert total["calls"] == STATEMENT_CALLS + 1
    assert total["cost_usd"] == pytest.approx((STATEMENT_CALLS + 1) * CALL_USD)


def test_the_ceiling_stops_the_statement_stage_before_a_further_call(tmp_path):
    provider = Router(good_script())
    out = first(tmp_path, provider, prices=PRICES, max_cost_usd=CALL_USD / 2)
    assert provider.kinds == ["statement"]                          # the ceiling is checked before each call
    assert out.exit_code == 21 and out.report["llm_lean"]["reason_code"] == "COST_LIMIT"
    assert not (tmp_path / "out" / "lean-assist" / "statement.json").exists()       # no statement is kept without its reviews
    # The statement compiled before the ceiling stopped its reviews; the banner says so, and that it was not confirmed.
    notice = out.report["notice"]
    assert "stopped (the cost ceiling was reached)" in notice and "A statement had passed the system's checks" in notice
    assert "No statement was produced" not in notice


def test_the_ceiling_stops_the_proof_loop_with_cost_limit_and_exit_10(tmp_path):
    provider = Router(good_script(proof=[FAIL_REPLY]))
    sha = sha_of(first(tmp_path, provider, prices=PRICES))
    spent = STATEMENT_CALLS * CALL_USD
    out = first(tmp_path, provider, prices=PRICES, confirm=sha, max_cost_usd=spent + CALL_USD * 0.5, rounds=6)
    llm = out.report["llm_lean"]
    assert out.exit_code == 10 and llm["status"] == records.NOT_PROVED and llm["reason_code"] == "COST_LIMIT"
    assert "cost ceiling" in llm["reason"] and llm["proof"]["rounds_used"] == 1
    assert provider.kinds.count("proof") == 1
    assert llm["usage"]["run_total"]["cost_usd"] == pytest.approx((STATEMENT_CALLS + 1) * CALL_USD)


def test_a_reply_that_was_already_paid_for_is_reused_after_the_ceiling(tmp_path):
    provider = Router(good_script(proof=[FAIL_REPLY]))
    sha = sha_of(first(tmp_path, provider, prices=PRICES))
    ceiling = (STATEMENT_CALLS + 0.5) * CALL_USD
    first(tmp_path, provider, prices=PRICES, confirm=sha, max_cost_usd=ceiling, rounds=2)
    asked = len(provider.prompts)
    out = first(tmp_path, provider, prices=PRICES, confirm=sha, max_cost_usd=ceiling, rounds=2)
    assert len(provider.prompts) == asked                          # the stored round-1 reply is reused, nothing is asked
    assert out.report["llm_lean"]["reason_code"] == "COST_LIMIT"


def test_without_prices_no_ceiling_applies_at_run_level(tmp_path):
    provider = Router(good_script(proof=[FAIL_REPLY]))
    sha = sha_of(first(tmp_path, provider))
    out = first(tmp_path, provider, confirm=sha, max_cost_usd=0.0000001, rounds=2)
    assert out.report["llm_lean"]["reason_code"] == "ROUNDS_EXHAUSTED"


# ---------------------------------------------------------------------------------------------
# several proof attempts
# ---------------------------------------------------------------------------------------------
def confirmed(tmp_path, script, *, rounds=1, prices=None, **opts):
    provider = Router(script)
    sha = sha_of(first(tmp_path, provider, prices=prices))
    return provider, sha, lambda **kw: make(tmp_path, provider, confirm=sha, rounds=rounds, prices=prices, **{**opts, **kw})


def test_the_attempts_run_one_after_the_other_and_stop_at_the_first_accepted(tmp_path):
    provider, sha, mk = confirmed(tmp_path, good_script(proof=[FAIL_REPLY, proof_reply("lemma l : True := trivial", "trivial")]),
                                  attempts=3)
    run = mk()
    out = run.run()
    llm = out.report["llm_lean"]
    assert out.exit_code == 0 and llm["status"] == records.PROVED
    assert [a["attempt"] for a in llm["proof_attempts"]] == [1, 2]
    assert [a["status"] for a in llm["proof_attempts"]] == [records.NOT_PROVED, records.PROVED]
    assert llm["proof_attempts"][0]["reason_code"] == "ROUNDS_EXHAUSTED" and llm["proof_attempts"][1]["reason_code"] == ""
    assert provider.kinds.count("proof") == 2                       # the third attempt was not started
    base = tmp_path / "out" / "attempts"
    assert (base / "a1" / "record.json").is_file() and (base / "a2" / "record.json").is_file() and not (base / "a3").exists()
    assert (base / "a2" / "Proof.lean").is_file() and (tmp_path / "out" / "lean-assist" / "Proof.lean").is_file()
    assert (base / "a1" / "proof" / "round-01" / "round.json").is_file() and (base / "a1" / "calls" / "proof-01").is_dir()
    rec = json.loads((base / "a2" / "record.json").read_text())
    assert rec["attempt"] == 2 and rec["status"] == records.PROVED and rec["usage"]["calls"] == 1
    assert "attempt 1 of 3" in provider.prompts[STATEMENT_CALLS] and "attempt 2 of 3" in provider.prompts[STATEMENT_CALLS + 1]
    assert "## Attempts" in out.markdown and "attempt 2" in out.markdown


def test_the_attempts_share_one_ledger_and_one_cost_total(tmp_path):
    provider, sha, mk = confirmed(tmp_path, good_script(proof=[FAIL_REPLY, FAIL_REPLY, proof_reply("lemma l : True := trivial", "trivial")]),
                                  prices=PRICES, attempts=3)
    out = mk().run()
    llm = out.report["llm_lean"]
    assert llm["status"] == records.PROVED and len(llm["proof_attempts"]) == 3
    assert all(a["usage"]["cost_usd"] == pytest.approx(CALL_USD) for a in llm["proof_attempts"])
    assert llm["usage"]["run_total"]["calls"] == STATEMENT_CALLS + 3
    assert llm["usage"]["run_total"]["cost_usd"] == pytest.approx((STATEMENT_CALLS + 3) * CALL_USD)
    rows = (tmp_path / "out" / "lean-assist" / "cost-ledger.jsonl").read_text().splitlines()
    assert len(rows) == STATEMENT_CALLS + 3


def test_every_attempt_failing_is_exit_10_with_all_attempts_listed(tmp_path):
    provider, sha, mk = confirmed(tmp_path, good_script(proof=[FAIL_REPLY]), attempts=2)
    out = mk().run()
    llm = out.report["llm_lean"]
    assert out.exit_code == 10 and llm["reason_code"] == "ROUNDS_EXHAUSTED" and len(llm["proof_attempts"]) == 2
    assert provider.kinds.count("proof") == 2 and "none was accepted" in llm["reason"]


def test_a_provider_limit_ends_the_run_without_starting_the_next_attempt(tmp_path):
    provider, sha, mk = confirmed(tmp_path, good_script(proof=[ProviderLimit("max_calls reached")]), attempts=3)
    out = mk().run()
    llm = out.report["llm_lean"]
    assert out.exit_code == 10 and llm["reason_code"] == "PROVIDER_UNAVAILABLE" and len(llm["proof_attempts"]) == 1
    assert not (tmp_path / "out" / "attempts" / "a2").exists()


def test_the_cost_ceiling_ends_all_attempts(tmp_path):
    provider, sha, mk = confirmed(tmp_path, good_script(proof=[FAIL_REPLY]), prices=PRICES, attempts=4)
    out = mk(max_cost_usd=(STATEMENT_CALLS + 1.5) * CALL_USD).run()
    llm = out.report["llm_lean"]
    last = llm["proof_attempts"][-1]
    assert llm["reason_code"] == "COST_LIMIT" and len(llm["proof_attempts"]) == 2 and provider.kinds.count("proof") == 2
    assert last["rounds_used"] >= 1 and not (tmp_path / "out" / "attempts" / "a3").exists()


def test_a_single_attempt_keeps_the_plain_layout_and_is_listed(tmp_path):
    provider, sha, mk = confirmed(tmp_path, good_script(), rounds=5)
    out = mk().run()
    assert not (tmp_path / "out" / "attempts").exists() and (tmp_path / "out" / "lean-assist" / "proof" / "round-01").is_dir()
    assert [a["attempt"] for a in out.report["llm_lean"]["proof_attempts"]] == [1]
    assert "attempt 1 of" not in provider.prompts[-1]


# ---------------------------------------------------------------------------------------------
# --statement-only and several statement candidates
# ---------------------------------------------------------------------------------------------
def test_statement_only_stops_at_the_statement_even_with_a_confirmation(tmp_path):
    provider = Router(good_script())
    run = make(tmp_path, provider, statement_only=True)
    out = run.run()
    llm = out.report["llm_lean"]
    assert out.exit_code == 20 and llm["reason_code"] == "STATEMENT_ONLY" and llm["confirmation"] is None
    assert provider.kinds == ["statement", "sanity", "reading", "fidelity"]
    assert "cost_estimate" not in llm and llm["run_record"]["flags"]["statement_only"] is True
    assert "no proof stage was started" in "\n".join(run.said)
    sha = sha_of(out)
    again = make(tmp_path, provider, statement_only=True, confirm=sha).run()
    assert again.exit_code == 20 and again.report["llm_lean"]["reason_code"] == "STATEMENT_ONLY"
    assert provider.kinds == ["statement", "sanity", "reading", "fidelity"]
    proved = make(tmp_path, provider, confirm=sha).run()                # the same statement is proved without --statement-only
    assert proved.exit_code == 0


def test_candidates_are_written_independently_and_shown_side_by_side(tmp_path):
    script = good_script()
    script["statement"] = [lean_block(statement_part()), lean_block(variant_part()), lean_block(statement_part())]
    provider = Router(script)
    run = make(tmp_path, provider, statement_candidates=3)
    out = run.run()
    llm = out.report["llm_lean"]
    c = llm["candidates"]
    assert out.exit_code == 20 and llm["reason_code"] == "NOT_CONFIRMED" and "statement" not in llm
    assert [x["index"] for x in c] == [1, 2, 3] and c[0]["sha256"] != c[1]["sha256"] and c[2]["sha256"] == c[0]["sha256"]
    assert c[2]["duplicate_of"] == 1 and "duplicate_of" not in c[0]
    assert all(x["hypotheses"] and x["sanity"] == "SOUND" and x["fidelity_verdict"] == "faithful" for x in c)
    assert provider.kinds.count("statement") == 3 and "proof" not in provider.kinds
    assert "Statement candidate 1 of 3" in provider.prompts[0]
    assert any("Statement candidate 2 of 3" in p for p in provider.prompts)
    la = tmp_path / "out" / "lean-assist"
    assert (la / "candidates.json").is_file() and not (la / "statement.json").exists()
    assert (la / "candidates" / "c2" / "Statement.lean").is_file() and (la / "candidates" / "c2" / "statement.json").is_file()
    text = "\n".join(run.said)
    assert c[0]["sha256"] in text and c[1]["sha256"] in text and "the same text as candidate 1" in text
    assert f"--confirm-statement {c[1]['sha256']}" in text
    assert "## Statement candidates" in out.markdown and c[1]["sha256"] in out.markdown


def test_a_rerun_shows_the_candidates_again_and_a_wrong_hash_confirms_nothing(tmp_path):
    script = good_script()
    script["statement"] = [lean_block(statement_part()), lean_block(variant_part())]
    provider = Router(script)
    first(tmp_path, provider, statement_candidates=2)
    asked = len(provider.prompts)
    again = first(tmp_path, provider, statement_candidates=2)
    assert again.exit_code == 20 and len(provider.prompts) == asked
    wrong = first(tmp_path, provider, confirm="0" * 64)
    assert wrong.exit_code == 20 and wrong.report["llm_lean"]["reason_code"] == "CONFIRMATION_HASH_MISMATCH"
    assert len(provider.prompts) == asked


def test_confirming_one_candidate_promotes_it_and_proves_it(tmp_path):
    script = good_script()
    script["statement"] = [lean_block(statement_part()), lean_block(variant_part())]
    provider = Router(script)
    out = first(tmp_path, provider, statement_candidates=2, prices=PRICES)
    chosen = out.report["llm_lean"]["candidates"][1]["sha256"]
    done = first(tmp_path, provider, confirm=chosen, prices=PRICES)
    llm = done.report["llm_lean"]
    assert done.exit_code == 0 and llm["statement"]["sha256"] == chosen and llm["confirmation"]["statement_sha256"] == chosen
    la = tmp_path / "out" / "lean-assist"
    saved = json.loads((la / "statement.json").read_text())
    assert saved["sha256"] == chosen and saved["candidate_index"] == 2
    assert (la / "Statement.lean").read_text() == (la / "candidates" / "c2" / "Statement.lean").read_text()
    assert provider.kinds.count("proof") == 1 and provider.kinds.count("statement") == 2
    assert llm["usage"]["run_total"]["calls"] == 2 * STATEMENT_CALLS + 1
    assert llm["usage"]["run_total"]["cost_usd"] == pytest.approx((2 * STATEMENT_CALLS + 1) * CALL_USD)
    # the statement is continued like any other afterwards
    assert first(tmp_path, provider, confirm=chosen).exit_code == 0


def test_a_candidate_run_cannot_be_unattended(tmp_path):
    provider = Router(good_script())
    out = first(tmp_path, provider, statement_candidates=2, yes=True)
    assert out.exit_code == 2 and provider.kinds == []


def test_a_failed_candidate_is_listed_and_the_others_are_still_shown(tmp_path):
    script = good_script()
    script["statement"] = [lean_block("def x := 1"), lean_block("def x := 1"), lean_block(statement_part())]
    script["repair"] = [lean_block("def x := 1")]
    out = first(tmp_path, Router(script), statement_candidates=3)
    c = out.report["llm_lean"]["candidates"]
    assert out.exit_code == 20 and [bool(x["sha256"]) for x in c] == [False, False, True]
    assert c[0]["reason"] and c[1]["reason"]


# ---------------------------------------------------------------------------------------------
# a prover that reports the statement false
# ---------------------------------------------------------------------------------------------
FALSE_REPLY = (proof_reply("lemma l_ok : True := by trivial", "")
               + "```verdict\nSTATEMENT_FALSE: with Y heavy-tailed the product term is not in L2\n```\n")
GOOD_PROOF = proof_reply("lemma l_two : True := l_ok", "trivial")


def false_run(tmp_path, sanity, repair=None, **opts):
    script = good_script(proof=[FALSE_REPLY] * 3 + [GOOD_PROOF])
    script["sanity"] = sanity
    if repair is not None:
        script["repair"] = repair
    provider = Router(script)
    sha = sha_of(first(tmp_path, provider))
    run = make(tmp_path, provider, confirm=sha, **opts)
    return provider, sha, run, run.run()


def test_three_false_reports_send_the_statement_back_and_a_defect_changes_it(tmp_path):
    changed = variant_part("repaired")
    provider, old, run, out = false_run(tmp_path, [SANITY_SOUND, SANITY_DEFECT, SANITY_SOUND], [lean_block(changed)])
    llm = out.report["llm_lean"]
    new = llm["statement"]["sha256"]
    assert out.exit_code == 20 and out.status == records.STATEMENT_NOT_CONFIRMED and llm["reason_code"] == "STATEMENT_CHANGED"
    assert new != old and llm["confirmation"] is None and new in llm["hint"]
    assert llm["prover_report"]["result"] == "STATEMENT_CHANGED" and llm["prover_report"]["new_statement_sha256"] == new
    assert llm["prover_report"]["old_statement_sha256"] == old and len(llm["prover_report"]["reports"]) == 3
    # the counterexample check was asked again, with the reports, then the repair and a second check
    sanity_prompts = [p for k, p in zip(provider.kinds, provider.prompts) if k == "sanity"]
    assert len(sanity_prompts) == 3 and "Reports of a prover" in sanity_prompts[1]
    assert "the product term is not in L2" in sanity_prompts[1] and "Reports of a prover" not in sanity_prompts[0]
    assert provider.kinds.count("proof") == 3
    la = tmp_path / "out" / "lean-assist"
    assert json.loads((la / "statement.json").read_text())["sha256"] == new
    kept = la / "superseded" / old[:12]
    assert (kept / "Statement.lean").is_file() and (kept / "statement.json").is_file() and (kept / "proof" / "round-01").is_dir()
    carry = json.loads((la / "carry-over.json").read_text())
    assert carry["from_sha256"] == old and carry["to_sha256"] == new and "lemma l_ok" in carry["lemmas"]
    assert f"--confirm-statement {new}" in "\n".join(run.said)
    assert "prover reported the statement false" in out.markdown.lower()


def test_the_changed_statement_is_proved_only_after_confirmation_and_keeps_valid_lemmas(tmp_path):
    provider, old, run, out = false_run(tmp_path, [SANITY_SOUND, SANITY_DEFECT, SANITY_SOUND],
                                        [lean_block(variant_part("repaired"))])
    new = out.report["llm_lean"]["statement"]["sha256"]
    stale = make(tmp_path, provider, confirm=old).run()                 # the earlier hash no longer names the saved statement
    assert stale.exit_code == 20 and stale.report["llm_lean"]["reason_code"] == "CONFIRMATION_HASH_MISMATCH"
    assert provider.kinds.count("proof") == 3
    done = make(tmp_path, provider, confirm=new).run()
    llm = done.report["llm_lean"]
    assert done.exit_code == 0 and llm["statement"]["sha256"] == new
    assert llm["proof"]["seed"]["kept"] == ["l_ok"] and llm["proof"]["seed"]["dropped"] == []
    first_prompt = [p for k, p in zip(provider.kinds, provider.prompts) if k == "proof"][3]
    assert "lemma l_ok : True" in first_prompt and "ACCEPTED" in first_prompt


def test_carried_lemmas_that_no_longer_compile_are_dropped(tmp_path):
    class Picky(FakeLean):
        """Rejects the earlier lemma once ``strict`` is set (the statement it was proved for has changed)."""

        strict = False

        def __call__(self, source, workdir, name):
            if self.strict:
                source = source.replace("lemma l_ok : True := by trivial", "lemma l_ok : True := BAD_carry")
            return super().__call__(source, workdir, name)

    lean = Picky()
    provider, old, run, out = false_run(tmp_path, [SANITY_SOUND, SANITY_DEFECT, SANITY_SOUND],
                                        [lean_block(variant_part("repaired"))], lean=lean)
    new = out.report["llm_lean"]["statement"]["sha256"]
    lean.strict = True
    provider.script["proof"] = [proof_reply("lemma l_ok : True := by trivial", "trivial")]
    provider.kinds[:] = [k for k in provider.kinds if k != "proof"]    # the scripted proof replies start again
    done = make(tmp_path, provider, confirm=new, lean=lean).run()
    seed = done.report["llm_lean"]["proof"]["seed"]
    assert seed["offered"] == ["l_ok"] and seed["kept"] == [] and seed["dropped"] == ["l_ok"]


def test_a_check_that_finds_no_defect_leaves_the_statement_and_exits_10(tmp_path):
    provider, old, run, out = false_run(tmp_path, [SANITY_SOUND, SANITY_SOUND])
    llm = out.report["llm_lean"]
    assert out.exit_code == 10 and out.status == records.NOT_PROVED and llm["reason_code"] == "STATEMENT_CLAIMED_FALSE"
    assert llm["prover_report"]["result"] == "NO_DEFECT_FOUND" and len(llm["prover_report"]["reports"]) == 3
    assert llm["confirmation"]["confirmed_by_person"] is True and llm["hint"]
    la = tmp_path / "out" / "lean-assist"
    assert json.loads((la / "statement.json").read_text())["sha256"] == old
    assert not (la / "superseded").exists() and not (la / "carry-over.json").exists()
    assert "Reports of a prover" in [p for k, p in zip(provider.kinds, provider.prompts) if k == "sanity"][1]
    assert "prover reported the statement false" in out.markdown.lower()


def test_a_reply_without_a_verdict_block_resets_the_count(tmp_path):
    quiet = proof_reply("lemma l_ok : True := by trivial", "BAD_x")
    script = good_script(proof=[FALSE_REPLY, FALSE_REPLY, quiet, FALSE_REPLY, FALSE_REPLY, quiet])
    provider = Router(script)
    sha = sha_of(first(tmp_path, provider))
    out = make(tmp_path, provider, confirm=sha, rounds=6).run()
    assert out.report["llm_lean"]["reason_code"] == "ROUNDS_EXHAUSTED"
    assert [s for s in provider.kinds if s == "sanity"] == ["sanity"]


def test_free_text_about_a_false_statement_is_not_a_verdict(tmp_path):
    chatter = proof_reply("lemma l_ok : True := by trivial", "BAD_x") + "\nSTATEMENT_FALSE: the statement is false\n"
    provider = Router(good_script(proof=[chatter]))
    sha = sha_of(first(tmp_path, provider))
    out = make(tmp_path, provider, confirm=sha, rounds=4).run()
    assert out.report["llm_lean"]["reason_code"] == "ROUNDS_EXHAUSTED"


def test_the_false_report_guard_is_an_option(tmp_path):
    script = good_script(proof=[FALSE_REPLY])
    provider = Router(script)
    sha = sha_of(first(tmp_path, provider))
    off = make(tmp_path, provider, confirm=sha, rounds=4, false_rounds=0).run()
    assert off.report["llm_lean"]["reason_code"] == "ROUNDS_EXHAUSTED"
    two = make(tmp_path / "t", Router(good_script(proof=[FALSE_REPLY])), rounds=4, false_rounds=2)
    sha2 = sha_of(two.run())
    out = make(tmp_path / "t", two.provider, confirm=sha2, rounds=4, false_rounds=2).run()
    assert out.report["llm_lean"]["reason_code"] in ("STATEMENT_CLAIMED_FALSE", "STATEMENT_CHANGED")
    assert out.report["llm_lean"]["proof"]["rounds_used"] == 2
