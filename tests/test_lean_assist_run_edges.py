"""``lean-assist`` run edges: promotion of a candidate, a run that stopped early, the result of the second counterexample check."""
from __future__ import annotations

import json

from lean_assist_support import (
    SANITY_DEFECT,
    SANITY_SOUND,
    Router,
    good_script,
    lean_block,
    statement_part,
)
from test_lean_assist_run_features import (
    CALL_USD,
    PRICES,
    false_run,
    first,
    sha_of,
    variant_part,
)

from autoeif.lean_assist import records
from autoeif.lean_assist.proof import ACCEPTED, OPEN, Item, arrange
from autoeif.lean_assist.statement import split_declarations
from autoeif.runtime_providers import ProviderLimit


def test_an_edited_candidate_is_not_proved_under_its_hash(tmp_path):
    script = good_script()
    script["statement"] = [lean_block(statement_part()), lean_block(variant_part())]
    provider = Router(script)
    out = first(tmp_path, provider, statement_candidates=2)
    chosen = out.report["llm_lean"]["candidates"][1]["sha256"]
    f = tmp_path / "out" / "lean-assist" / "candidates" / "c2" / "Statement.lean"
    f.write_text(f.read_text(encoding="utf-8") + "\n-- edited\n", encoding="utf-8")
    again = first(tmp_path, provider, confirm=chosen)
    assert again.exit_code == 2 and "proof" not in provider.kinds
    assert not (tmp_path / "out" / "lean-assist" / "statement.json").exists()


def test_candidates_that_all_fail_stay_a_statement_failure_on_every_run(tmp_path):
    script = good_script()
    script["statement"] = [lean_block("def x := 1")]
    script["repair"] = [lean_block("def x := 1")]
    provider = Router(script)
    assert first(tmp_path, provider, statement_candidates=2).exit_code == 21
    assert not (tmp_path / "out" / "lean-assist" / "candidates.json").exists()
    assert first(tmp_path, provider, statement_candidates=2).exit_code == 21


def test_candidates_cut_short_by_a_provider_limit_are_completed_by_the_next_run(tmp_path):
    first_script = good_script()
    first_script["statement"] = [lean_block(statement_part()), ProviderLimit("budget")]
    cut = first(tmp_path, Router(first_script), statement_candidates=2)
    book = json.loads((tmp_path / "out" / "lean-assist" / "candidates.json").read_text())
    assert cut.exit_code == 20 and book["complete"] is False and [bool(c["sha256"]) for c in book["candidates"]] == [True, False]
    second_script = good_script()
    second_script["statement"] = [lean_block(statement_part()), lean_block(variant_part())]
    provider = Router(second_script)
    out = first(tmp_path, provider, statement_candidates=2)
    c = out.report["llm_lean"]["candidates"]
    assert out.exit_code == 20 and [bool(x["sha256"]) for x in c] == [True, True]
    assert provider.kinds.count("statement") == 1                      # the first candidate's replies were reused
    assert json.loads((tmp_path / "out" / "lean-assist" / "candidates.json").read_text())["complete"] is True


def test_a_statement_stage_stopped_by_the_ceiling_saves_nothing_and_is_completed_from_its_replies(tmp_path):
    provider = Router(good_script())
    stopped = first(tmp_path, provider, prices=PRICES, max_cost_usd=1.5 * CALL_USD)
    assert stopped.exit_code == 21 and stopped.report["llm_lean"]["reason_code"] == "COST_LIMIT"
    assert not (tmp_path / "out" / "lean-assist" / "statement.json").exists()
    asked = list(provider.kinds)
    out = first(tmp_path, provider, prices=PRICES, max_cost_usd=100 * CALL_USD)
    assert out.exit_code == 20 and out.report["llm_lean"]["statement"]["fidelity_verdict"] == "faithful"
    assert provider.kinds[len(asked):] == ["reading", "fidelity"]       # the statement and its check were not asked again


def test_a_defect_that_could_not_be_repaired_is_not_reported_as_no_defect(tmp_path):
    provider, old, run, out = false_run(tmp_path, [SANITY_SOUND, SANITY_DEFECT], [lean_block("def x := 1")])
    llm = out.report["llm_lean"]
    assert out.exit_code == 10 and llm["reason_code"] == "STATEMENT_CLAIMED_FALSE"
    assert llm["prover_report"]["result"] == "DEFECT_NOT_REPAIRED" and "change the statement" in llm["hint"]
    assert json.loads((tmp_path / "out" / "lean-assist" / "statement.json").read_text())["sha256"] == old


def test_a_check_that_could_not_be_made_is_reported_as_such(tmp_path):
    script = good_script(proof=[__import__("test_lean_assist_run_features").FALSE_REPLY] * 3)
    provider = Router(script)
    sha = sha_of(first(tmp_path, provider))
    provider.script["sanity"] = [SANITY_SOUND, ProviderLimit("budget")]
    out = first(tmp_path, provider, confirm=sha)
    assert out.report["llm_lean"]["prover_report"]["result"] == "CHECK_NOT_OBTAINED"
    assert "--false-rounds 0" not in out.report["llm_lean"]["hint"] and out.exit_code == 10


def test_the_no_defect_hint_names_the_way_to_continue(tmp_path):
    _, _, _, out = false_run(tmp_path, [SANITY_SOUND, SANITY_SOUND])
    assert "--false-rounds 0" in out.report["llm_lean"]["hint"]
    assert out.status == records.NOT_PROVED


def test_a_repeated_lemma_name_is_not_a_cycle():
    parts = arrange([], split_declarations("lemma foo : True := trivial\n\nlemma foo : True := trivial"), [])
    assert [p.chunk.name for p in parts] == ["foo", "foo"]


def test_an_accepted_lemma_whose_binder_shares_the_name_of_a_replacement_is_not_a_cycle():
    items = [Item(OPEN, "bound", "lemma bound : True := by sorry"),
             Item(ACCEPTED, "helper", "lemma helper (bound : Nat) : True := trivial")]
    parts = arrange(items, split_declarations("lemma bound : True := helper"), [])
    assert [p.chunk.name for p in parts] == ["helper", "bound"]


def _proved_report(confirmation):
    report = records.build_report(status=records.PROVED, system={"verdict": "NUMERICALLY_VERIFIED_ONLY"},
                                  llm_lean={"confirmation": confirmation})
    return records.render_markdown(report)


def test_the_report_says_who_confirmed_the_statement_from_the_confirmation_record():
    """`--yes` confirms nothing: the report must not say a person confirmed the statement."""
    person = {"mode": "person", "flag": "--confirm-statement", "statement_sha256": "a" * 64, "confirmed_by_person": True}
    unattended = {"mode": "unattended", "flag": "--yes", "statement_sha256": "a" * 64, "confirmed_by_person": False}
    md = _proved_report(person)
    assert "byte-identical to the one you confirmed" in md and "rests on the person who confirmed it" in md
    md = _proved_report(unattended)
    assert "the one you confirmed" not in md and "the person who confirmed it" not in md
    assert "byte-identical to the statement that `--yes` let through (nobody confirmed it)" in md
    assert "its fidelity has not been judged by anyone" in md


def test_an_unconfirmed_replacement_statement_names_the_rounds_of_the_earlier_one():
    report = records.build_report(status=records.STATEMENT_NOT_CONFIRMED, system={"verdict": "NUMERICALLY_VERIFIED_ONLY"},
                                  llm_lean={"confirmation": None, "reason_code": "STATEMENT_CHANGED",
                                            "proof_attempts": [{"attempt": 1, "status": "NOT_PROVED", "rounds_used": 2,
                                                                "usage": {}}]})
    md = records.render_markdown(report)
    assert "no proof of this statement has been attempted; the proof rounds listed below were made on the earlier" in md
    assert "- not confirmed: no proof was attempted." not in md
