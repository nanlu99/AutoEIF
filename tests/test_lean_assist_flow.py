"""``lean-assist`` without Lean and without a network: the stages, the confirmation contract, the labels, the exit codes.

The provider is a scripted double replying with recorded model outputs; the Lean compile and the acceptance stage are
doubles (``FakeLean`` / ``FakeAccept``); the system run is a stand-in result. The real Lean kernel is exercised in
``tests/test_lean_assist_lean.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from lean_assist_support import (
    CANDIDATE_SHA,
    SANITY_DEFECT,
    SANITY_SOUND,
    FakeAccept,
    FakeLean,
    Router,
    good_script,
    lean_block,
    lemmas,
    proof_body,
    proof_reply,
    spec_pair,
    statement_part,
    system_result,
)

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.lean_assist import library, prompts, records
from autoeif.lean_assist import run as R
from autoeif.lean_assist.lean_io import errors
from autoeif.lean_assist.library import frozen_prelude
from autoeif.lean_assist.model import ModelClient, ProviderUnavailable
from autoeif.lean_assist.proof import ProofLoop, ProofOptions, evaluate
from autoeif.lean_assist.run import LeanAssistRun, Options
from autoeif.lean_assist.statement import (
    assemble_proof,
    assemble_statement,
    prelude_text,
    split_declarations,
)
from autoeif.runtime_providers import ProviderLimit


def report_head(out, status, *, unattended=False):
    """The start of ``report.md`` for ``out``: the title and the banner of ``status`` with the statement hash of the run."""
    sha = (out.report["llm_lean"].get("statement") or {}).get("sha256", "")
    return "# AutoEIF lean-assist report\n\n" + records.banner(status, sha, unattended=unattended)


def make(tmp_path, provider, *, spec="nonparametric_mean", system=None, lean=None, accept=None, confirm=None, yes=False,
         rounds=5, bundle=False, out=None):
    sp, raw = spec_pair(spec)
    said = [] if out is None else out
    run = LeanAssistRun(
        sp, spec_raw=raw, out_dir=tmp_path / "out", provider=provider,
        system_runner=(lambda s, d: system or system_result()), compile_fn=lean or FakeLean(),
        accept_fn=accept or FakeAccept(), options=Options(max_rounds=rounds, toolchain="leanprover/lean4:v4.29.1", bundle=bundle),
        confirm_sha=confirm, yes=yes, continue_command=lambda sha: f"autoeif lean-assist --confirm-statement {sha}",
        out=said.append, log=lambda m: None, config=DEFAULT_CONFIG)
    run.said = said
    return run


def first_run(tmp_path, **kw):
    provider = kw.pop("provider", None) or Router(good_script())
    run = make(tmp_path, provider, **kw)
    return run.run(), run, provider


# ---------------------------------------------------------------------------------------------
# stage 1: the system first
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("verdict,code", [
    ("FORMALLY_VERIFIED", R.ALREADY_CERTIFIED),
    ("NUMERICAL_VERIFICATION_FAILED", R.CANDIDATE_REFUTED),
    ("CANDIDATE_NOT_EFFICIENT_FOR_MODEL", R.CANDIDATE_REFUTED),
    ("DERIVATION_FAILED", R.NO_CANDIDATE),
    ("REQUIRED_CHECKS_INCOMPLETE", R.NO_CANDIDATE),
    ("FORMAL_PROOF_FAILED", R.VERDICT_NOT_ELIGIBLE),
])
def test_the_command_does_not_run_when_the_system_result_rules_it_out(tmp_path, verdict, code):
    provider = Router(good_script())
    out, run, _ = first_run(tmp_path, provider=provider, system=system_result(verdict, candidate=verdict not in
                                                                              ("DERIVATION_FAILED",)))
    assert out.status == records.NOT_RUN and out.exit_code == 3
    assert out.report["llm_lean"]["reason_code"] == code
    assert provider.kinds == []                       # no model was asked
    assert out.report["system"]["verdict"] == verdict    # the system's verdict is reported as it was
    assert out.markdown.startswith(report_head(out, records.NOT_RUN))
    assert any("did not run" in m for m in run.said)


def test_a_withheld_candidate_is_no_candidate(tmp_path):
    out, _, provider = first_run(tmp_path, system=system_result(withheld=True))
    assert out.exit_code == 3 and out.report["llm_lean"]["reason_code"] == R.NO_CANDIDATE and provider.kinds == []


@pytest.mark.parametrize("spec", ["restricted_score_span_mean", "factorized_known_propensity"])
def test_a_restricted_or_declared_tangent_model_is_refused_before_the_system_runs(tmp_path, spec):
    provider = Router(good_script())
    ran = []
    sp, raw = spec_pair(spec)
    run = LeanAssistRun(sp, spec_raw=raw, out_dir=tmp_path / "o", provider=provider,
                        system_runner=lambda s, d: ran.append(1) or system_result(), compile_fn=FakeLean(),
                        accept_fn=FakeAccept(), options=Options(), out=lambda m: None, log=lambda m: None)
    out = run.run()
    assert out.exit_code == 3 and out.report["llm_lean"]["reason_code"] == R.MODEL_NOT_SUPPORTED
    assert "nonparametric models only" in out.report["llm_lean"]["reason"]
    assert ran == [] and provider.kinds == []


@pytest.mark.parametrize("verdict", ["NUMERICALLY_VERIFIED_ONLY", "FORMAL_VERIFICATION_UNSUPPORTED"])
def test_both_eligible_verdicts_proceed(tmp_path, verdict):
    out, _, provider = first_run(tmp_path, system=system_result(verdict))
    assert out.status == records.STATEMENT_NOT_CONFIRMED
    assert out.report["system"]["verdict"] == verdict
    assert provider.kinds[0] == "statement"


def test_the_system_block_is_the_systems_result_unchanged(tmp_path):
    out, _, _ = first_run(tmp_path)
    s = out.report["system"]
    assert s["verdict"] == "NUMERICALLY_VERIFIED_ONLY" and s["derive_report_exit_code"] == 10
    assert s["candidate"]["sha256"] == CANDIDATE_SHA and s["lean_certificate"] is False


# ---------------------------------------------------------------------------------------------
# stages 2 and 3: the statement, the confirmation contract
# ---------------------------------------------------------------------------------------------
def test_the_run_stops_after_the_statement_and_prints_the_hash_and_the_command(tmp_path):
    out, run, provider = first_run(tmp_path)
    assert out.status == records.STATEMENT_NOT_CONFIRMED and out.exit_code == 20
    assert "proof" not in provider.kinds                       # NO proof call without a confirmation
    assert provider.kinds == ["statement", "sanity", "reading", "fidelity"]
    sha = out.report["llm_lean"]["statement"]["sha256"]
    text = "\n".join(run.said)
    assert sha in text and f"autoeif lean-assist --confirm-statement {sha}" in text
    assert "STATEMENT WRITTEN BY A LANGUAGE MODEL" in text and "NOT confirmed" in text
    assert "Plain-language reading" in text and "advisory" in text
    # the hypotheses list is read from the theorem by the system
    assert "(hpos1 : 0 < P.real {ω | G ω = 1})" in text
    assert out.report["llm_lean"]["confirmation"] is None
    assert out.markdown.startswith(report_head(out, records.STATEMENT_NOT_CONFIRMED))
    assert "has NOT been confirmed by you" in out.markdown.split("\n")[2] and "SHA-256 " in out.markdown.split("\n")[2]


def test_the_statement_file_is_the_frozen_prelude_plus_the_models_part(tmp_path):
    out, _, _ = first_run(tmp_path)
    saved = (tmp_path / "out" / "lean-assist" / "Statement.lean").read_text(encoding="utf-8")
    prelude = frozen_prelude()
    assert saved.startswith(prelude_text()) and saved.startswith(prelude)
    assert library.load_library().text in saved                      # the shipped library block follows the prelude
    assert f"System candidate sha256: {CANDIDATE_SHA}" in saved
    assert saved == assemble_statement(statement_part(), prelude, CANDIDATE_SHA, prompts.PROMPT_VERSION)
    rec = json.loads((tmp_path / "out" / "lean-assist" / "statement.json").read_text())
    assert rec["sha256"] == out.report["llm_lean"]["statement"]["sha256"]


def test_confirming_with_the_hash_proves_without_asking_for_the_statement_again(tmp_path):
    provider = Router(good_script())
    first = make(tmp_path, provider).run()
    sha = first.report["llm_lean"]["statement"]["sha256"]
    asked = list(provider.kinds)
    accept = FakeAccept()
    second = make(tmp_path, provider, confirm=sha, accept=accept).run()
    assert second.status == records.PROVED and second.exit_code == 0
    assert provider.kinds[len(asked):] == ["proof"]            # only the proof was asked in the second run
    conf = second.report["llm_lean"]["confirmation"]
    assert conf["confirmed_by_person"] is True and conf["statement_sha256"] == sha and conf["flag"] == "--confirm-statement"
    assert second.markdown.startswith(report_head(second, records.PROVED))
    assert second.report["result_kind"] == "llm_assisted" and "is_autoeif_certificate" not in second.report


def test_a_wrong_hash_confirms_nothing(tmp_path):
    provider = Router(good_script())
    make(tmp_path, provider).run()
    out = make(tmp_path, provider, confirm="0" * 64).run()
    assert out.status == records.STATEMENT_NOT_CONFIRMED and out.exit_code == 20
    assert out.report["llm_lean"]["reason_code"] == "CONFIRMATION_HASH_MISMATCH"
    assert "proof" not in provider.kinds


def test_confirming_a_statement_that_does_not_exist_is_a_usage_error(tmp_path):
    out = make(tmp_path, Router(good_script()), confirm="a" * 64).run()
    assert out.exit_code == 2


def test_an_out_dir_of_another_candidate_is_refused(tmp_path):
    provider = Router(good_script())
    make(tmp_path, provider).run()
    other = system_result()
    other.candidate_sha = "d" * 64
    out = make(tmp_path, provider, system=other, confirm="a" * 64).run()
    assert out.exit_code == 2


def test_an_edited_statement_file_is_refused(tmp_path):
    provider = Router(good_script())
    first = make(tmp_path, provider).run()
    f = tmp_path / "out" / "lean-assist" / "Statement.lean"
    f.write_text(f.read_text(encoding="utf-8").replace("hpos2", "hpos3"), encoding="utf-8")
    out = make(tmp_path, provider, confirm=first.report["llm_lean"]["statement"]["sha256"]).run()
    assert out.exit_code == 2 and "proof" not in provider.kinds


def test_yes_runs_the_proof_and_records_that_nobody_confirmed(tmp_path):
    provider = Router(good_script())
    out = make(tmp_path, provider, yes=True).run()
    assert out.status == records.PROVED and out.exit_code == 12
    conf = out.report["llm_lean"]["confirmation"]
    assert conf["mode"] == "unattended" and conf["confirmed_by_person"] is False and conf["flag"] == "--yes"
    assert "statement NOT confirmed by a person" in out.markdown
    assert out.markdown.startswith(report_head(out, records.PROVED, unattended=True))
    assert "without a person's confirmation" in out.markdown.split("\n")[2] and "you confirmed" not in out.markdown.split("\n")[2]
    assert out.report["statement_confirmed_by"] == "yes_flag"


def test_yes_does_not_prove_a_statement_flagged_false_as_written(tmp_path):
    script = good_script()
    script["sanity"] = [SANITY_DEFECT]
    script["repair"] = [lean_block(statement_part())]
    provider = Router(script)
    out = make(tmp_path, provider, yes=True).run()
    assert out.status == records.STATEMENT_FAILED and out.exit_code == 21
    assert out.report["llm_lean"]["reason_code"] == "SANITY_DEFECT_UNRESOLVED"
    assert "proof" not in provider.kinds
    # The banner says what is true: a statement exists (with its hash), it was not let through, no proof was attempted.
    sha = out.report["llm_lean"]["statement"]["sha256"]
    notice = out.report["notice"]
    assert notice == records.banner(records.STATEMENT_FAILED, sha, reason_code="SANITY_DEFECT_UNRESOLVED")
    assert sha in notice and "still flags it as false or vacuous" in notice and "No statement was produced" not in notice
    assert out.markdown.startswith("# AutoEIF lean-assist report\n\n" + notice)


def test_a_flagged_statement_can_still_be_confirmed_by_the_user(tmp_path):
    script = good_script()
    script["sanity"] = [SANITY_DEFECT]
    script["repair"] = [lean_block(statement_part())]
    provider = Router(script)
    first = make(tmp_path, provider).run()
    assert first.report["llm_lean"]["statement"]["sanity"]["status"] == "DEFECT_UNRESOLVED"
    second = make(tmp_path, provider, confirm=first.report["llm_lean"]["statement"]["sha256"]).run()
    assert second.status == records.PROVED


def test_sanity_defect_triggers_a_repair_and_a_second_check(tmp_path):
    script = good_script()
    script["sanity"] = [SANITY_DEFECT, SANITY_SOUND]
    script["repair"] = [lean_block(statement_part())]
    provider = Router(script)
    out = make(tmp_path, provider).run()
    assert provider.kinds[:5] == ["statement", "sanity", "repair", "sanity", "reading"]
    assert out.report["llm_lean"]["statement"]["sanity"]["status"] == "SOUND"
    assert "false or vacuous" in provider.prompts[2].lower() or "FALSE or VACUOUS" in provider.prompts[2]


def test_the_statement_is_repaired_after_a_static_failure_then_a_compile_failure(tmp_path):
    bad_static = statement_part().replace("  sorry\n", "  trivial\n", 1)
    bad_compile = statement_part().replace("(hY : Measurable Y)", "(hY : Measurable BAD_Y)", 1)
    script = good_script()
    script["statement"] = [lean_block(bad_static)]
    script["repair"] = [lean_block(bad_compile), lean_block(statement_part())]
    provider = Router(script)
    lean = FakeLean()
    out = make(tmp_path, provider, lean=lean).run()
    assert provider.kinds[:3] == ["statement", "repair", "repair"]
    assert "STATIC CHECKS FAILED" in provider.prompts[1] and "exactly one `sorry`" in provider.prompts[1]
    assert "fake error" in provider.prompts[2]
    assert out.status == records.STATEMENT_NOT_CONFIRMED
    attempts = out.report["llm_lean"]["statement"]["attempts"]
    assert [a["outcome"] for a in attempts][:3] == ["STATIC_CHECKS_FAILED", "COMPILE_FAILED", "COMPILED"]


def test_no_statement_after_four_attempts_is_a_statement_failure(tmp_path):
    script = good_script()
    script["statement"] = [lean_block("def x := 1")]
    script["repair"] = [lean_block("def x := 1")]
    provider = Router(script)
    out = make(tmp_path, provider).run()
    assert out.status == records.STATEMENT_FAILED and out.exit_code == 21
    assert provider.kinds.count("statement") + provider.kinds.count("repair") == 4
    assert out.markdown.startswith(report_head(out, records.STATEMENT_FAILED))
    assert out.report["statement_confirmed_by"] is None


def test_lean_unavailable_stops_the_statement_stage(tmp_path):
    out = make(tmp_path, Router(good_script()), lean=FakeLean(status="UNAVAILABLE")).run()
    assert out.exit_code == 21 and out.report["llm_lean"]["reason_code"] == "LEAN_UNAVAILABLE"
    notice = out.report["notice"]
    assert "stopped (Lean is not available)" in notice and "No statement had passed the system's checks" in notice


def test_every_statement_failure_banner_names_its_case():
    """``STATEMENT_FAILED`` banners, keyed on the reason code: no two cases share a paragraph, and only the case in which no
    statement passed the checks says that none was produced."""
    sha = "a" * 64
    texts = {"STATEMENT_FAILED": records.banner(records.STATEMENT_FAILED, "", reason_code="STATEMENT_FAILED"),
             "SANITY_DEFECT_UNRESOLVED": records.banner(records.STATEMENT_FAILED, sha, reason_code="SANITY_DEFECT_UNRESOLVED")}
    for code in records.STATEMENT_STOPS:
        for compiled in (False, True):
            texts[f"{code}/{compiled}"] = records.banner(records.STATEMENT_FAILED, "", reason_code=code,
                                                         statement_compiled=compiled)
    assert len(set(texts.values())) == len(texts)
    assert [k for k, t in texts.items() if "No statement was produced" in t] == ["STATEMENT_FAILED"]
    for key, text in texts.items():
        assert text.startswith("This is an LLM-assisted result of AutoEIF. ") and "{" not in text, key
        assert "no proof has been attempted" in text.lower(), key
    assert sha in texts["SANITY_DEFECT_UNRESOLVED"]
    assert texts["STATEMENT_FAILED"] == records.banner(records.STATEMENT_FAILED)        # no reason code: the default case


def test_a_provider_that_refuses_stops_the_run_cleanly(tmp_path):
    script = good_script()
    script["statement"] = [ProviderLimit("max_calls reached")]
    out = make(tmp_path, Router(script)).run()
    assert out.exit_code == 21 and out.report["llm_lean"]["reason_code"] == "PROVIDER_UNAVAILABLE"


def test_the_reviews_are_advisory_and_a_failed_review_does_not_stop_the_run(tmp_path):
    script = good_script()
    script["reading"] = [ProviderLimit("budget")]
    script["fidelity"] = [ProviderLimit("budget")]
    out = make(tmp_path, Router(script)).run()
    assert out.status == records.STATEMENT_NOT_CONFIRMED
    assert out.report["llm_lean"]["statement"]["fidelity_verdict"] == "not obtained"


def test_the_fidelity_verdict_is_reported_as_model_output_only(tmp_path):
    out, _, _ = first_run(tmp_path)
    assert out.report["llm_lean"]["statement"]["fidelity_verdict"] == "faithful"
    assert "advisory; never evidence" in out.markdown


# ---------------------------------------------------------------------------------------------
# stage 4: the proof loop and its accumulation
# ---------------------------------------------------------------------------------------------
def statement_text():
    return assemble_statement(statement_part(), prelude_text(), CANDIDATE_SHA, prompts.PROMPT_VERSION)


def loop(tmp_path, provider, *, lean=None, accept=None, rounds=6):
    stmt = statement_text()
    client = ModelClient(provider, tmp_path / "calls")
    fa = accept or FakeAccept()
    pl = ProofLoop(stmt, client, lean or FakeLean(), lambda s, t, w: fa(s, t, w, ""), tmp_path / "proof",
                   options=ProofOptions(max_rounds=rounds, toolchain="t"))
    return pl, client, fa


def evaluated(items, lemma_text, plan_text="", proof="trivial"):
    from autoeif.lean_assist.proof import arrange

    parts = arrange(items, split_declarations(lemma_text), split_declarations(plan_text))
    asm = assemble_proof(statement_text(), [p.chunk for p in parts], proof)
    run = FakeLean()(asm.text, Path("."), "Check.lean")
    ev = evaluate(parts, asm.chunk_lines, errors(run.output), (asm.proof_first_line, asm.proof_last_line), True)
    return parts, ev


def test_arrange_keeps_the_order_of_introduction_and_replaces_open_placeholders():
    from autoeif.lean_assist.proof import ACCEPTED, OPEN, Item, arrange

    items = [Item(ACCEPTED, "a", "lemma a : True := trivial"), Item(OPEN, "p", "lemma p : True := by sorry"),
             Item(OPEN, "dep", "lemma dep : True := p")]
    parts = arrange(items, split_declarations("lemma p : True := trivial\n\nlemma fresh : True := a"),
                    split_declarations("lemma planned : True := by sorry"))
    assert [(x.kind, x.chunk.name) for x in parts] == [("item", "a"), ("new", "p"), ("item", "dep"), ("plan", "planned"), ("new", "fresh")]
    assert parts[1].old == "lemma p : True := by sorry"          # a failed replacement reverts to this text


def test_evaluate_accepts_clean_lemmas_keeps_placeholders_open_and_drops_failures():
    from autoeif.lean_assist.proof import ACCEPTED, OPEN

    _, ev = evaluated([], "lemma good1 : True := by trivial\n\nlemma bad_one : True := by\n  BAD_x\n\n"
                          "lemma uses_bad : True := bad_one\n\nlemma good2 : True := good1",
                      "lemma placeholder : True := by sorry\n\nlemma uses_ph : True := placeholder")
    got = [(i.status, i.name) for i in ev["items"]]
    assert got == [(OPEN, "placeholder"), (OPEN, "uses_ph"), (ACCEPTED, "good1"), (ACCEPTED, "good2")]   # plans come first
    assert len(ev["failed_texts"]) == 2 and "bad_one" in ev["failed_texts"][0] and "uses_bad" in ev["failed_texts"][1]
    assert ev["newly_accepted"] == ["good1", "good2"]


def test_a_lemma_that_uses_an_open_placeholder_stays_open_until_the_placeholder_is_proved():
    from autoeif.lean_assist.proof import ACCEPTED, OPEN

    _, ev = evaluated([], "lemma dep : True := ph", "lemma ph : True := by sorry")
    assert [(i.status, i.name) for i in ev["items"]] == [(OPEN, "ph"), (OPEN, "dep")]          # the placeholder precedes its user
    _, ev2 = evaluated(ev["items"], "lemma ph : True := trivial")
    assert [(i.status, i.name) for i in ev2["items"]] == [(ACCEPTED, "ph"), (ACCEPTED, "dep")]
    assert ev2["newly_accepted"] == ["ph", "dep"]


def test_a_failed_replacement_reverts_to_the_placeholder():
    from autoeif.lean_assist.proof import OPEN, Item

    _, ev = evaluated([Item(OPEN, "ph", "lemma ph : True := by sorry")], "lemma ph : True := by\n  BAD_x")
    assert [(i.status, i.name, i.text) for i in ev["items"]] == [(OPEN, "ph", "lemma ph : True := by sorry")]
    assert ev["failed_texts"] == ["lemma ph : True := by\n  BAD_x"]


def test_accumulation_across_rounds_with_plans_placeholders_and_signatures_only(tmp_path):
    r1 = proof_reply("lemma l_ok : True := by trivial\n\nlemma l_bad : True := by\n  BAD_a", "BAD_main",
                     plan="lemma core : True := by sorry")
    r2 = proof_reply("lemma l_bad : True := by trivial\n\nlemma l_ok : True := by trivial", "core")
    r3 = proof_reply("lemma core : True := l_ok", "exact core")
    provider = Router({"proof": [r1, r2, r3]})
    pl, client, accept = loop(tmp_path, provider)
    out = pl.run()
    assert out.proved and len(out.rounds) == 3
    assert out.rounds[0]["accepted_new"] == ["l_ok"] and out.rounds[0]["open"] == ["core"] and out.rounds[0]["failed"] == ["l_bad"]
    # round 2 repeated the accepted lemma: ignored; the repaired lemma is accepted; the main proof works but `core` is still open
    assert out.rounds[1]["dropped_repeats"] == ["l_ok"] and out.rounds[1]["accepted_new"] == ["l_bad"]
    assert out.rounds[1]["outcome"] == "OPEN_LEMMAS"
    assert out.accepted_lemmas == ["l_ok", "core", "l_bad"] and out.open_lemmas == []
    p2 = provider.prompts[1]
    acc = p2.split("### ACCEPTED lemmas")[1].split("### OPEN lemmas")[0]
    assert "lemma l_ok : True" in acc and ":= by trivial" not in acc                        # signatures, not proofs
    openpart = p2.split("### OPEN lemmas")[1].split("### Lemmas of your last round that FAILED")[0]
    assert "lemma core : True := by sorry" in openpart
    failed = p2.split("### Lemmas of your last round that FAILED")[1].split("### Your last main proof")[0]
    assert "lemma l_bad" in failed and "BAD_a" in failed
    assert "(new lemma l_bad, line 2)" in p2
    final = accept.calls[-1][1]
    block = final.split("-- BEGIN PROVER LEMMAS")[1].split("-- END PROVER LEMMAS")[0]
    assert block.count("lemma l_ok") == 1 and "sorry" not in block
    assert block.index("lemma l_ok") < block.index("lemma core") < block.index("lemma l_bad")     # `core` uses `l_ok`


def test_open_lemmas_block_acceptance_even_when_the_file_compiles(tmp_path):
    provider = Router({"proof": [proof_reply("", "trivial", plan="lemma core : True := by sorry")]})
    pl, _, accept = loop(tmp_path, provider, rounds=2)
    out = pl.run()
    assert not out.proved and accept.calls == [] and out.open_lemmas == ["core"]
    assert out.rounds[0]["outcome"] == "OPEN_LEMMAS"


def test_a_lemma_only_round_checks_the_lemmas_with_the_headline_still_open(tmp_path):
    provider = Router({"proof": [proof_reply("lemma only_lemma : True := by trivial", ""), proof_reply("", "trivial")]})
    pl, _, accept = loop(tmp_path, provider)
    out = pl.run()
    assert out.rounds[0]["outcome"] == "LEMMAS_ONLY" and out.rounds[0]["accepted_new"] == ["only_lemma"]
    assert out.proved and len(accept.calls) == 1               # acceptance ran once, for the complete file only
    assert "Your proof block was empty" in provider.prompts[1]


def test_errors_are_located_relative_to_the_named_lemma_and_the_proof(tmp_path):
    provider = Router({"proof": [proof_reply("lemma x : True := by\n  BAD_" + "z" * 10, "BAD_main")]})
    pl, _, _ = loop(tmp_path, provider, rounds=2)
    pl.run()
    p2 = provider.prompts[1]
    assert "(new lemma x, line 2)" in p2 and "(PROOF block, line 1)" in p2
    from autoeif.lean_assist.lean_io import format_errors

    assert len(format_errors("Check.lean:5:0: error: " + "x" * 10000, [])) <= 3200


def test_forbidden_constructs_are_refused_before_any_compile(tmp_path):
    lean = FakeLean()
    provider = Router({"proof": [proof_reply("lemma l : True := by sorry", "trivial"),
                                 proof_reply("namespace Foo\nlemma l : True := trivial\nend Foo", "trivial"),
                                 proof_reply("lemma l : True := trivial", "trivial")]})
    pl, _, _ = loop(tmp_path, provider, lean=lean)
    out = pl.run()
    assert [r["outcome"] for r in out.rounds][:2] == ["FORBIDDEN_CONSTRUCTS", "FORBIDDEN_CONSTRUCTS"]
    assert len(lean.calls) == 1 and out.proved
    assert "sorry" not in "".join(provider.prompts[0].split("## Reply format")[0].split("Forbidden in any block")[0:0])


def test_acceptance_failure_goes_back_to_the_model_and_a_pass_ends_the_loop(tmp_path):
    class Flaky(FakeAccept):
        def __call__(self, *a):
            ok = len(self.calls) >= 1
            self.accepted, self.reason = ok, "accepted" if ok else "the headline's elaborated type differs"
            return super().__call__(*a)

    provider = Router({"proof": [proof_reply("lemma a1 : True := trivial", "trivial")]})
    pl, _, _ = loop(tmp_path, provider, accept=Flaky())
    out = pl.run()
    assert out.proved and [r["outcome"] for r in out.rounds] == ["ACCEPTANCE_REJECTED", "PROVED"]
    assert "acceptance stage rejected it" in provider.prompts[1]


def test_the_budget_stops_are_reported_with_their_reason(tmp_path):
    provider = Router({"proof": [proof_reply("lemma q : True := trivial", "BAD_x")]})
    pl, _, _ = loop(tmp_path, provider, rounds=3)
    out = pl.run()
    assert not out.proved and out.stop == "rounds_exhausted" and len(out.rounds) == 3
    limit = Router({"proof": [ProviderLimit("max_calls reached")]})
    pl2, _, _ = loop(tmp_path / "b", limit)
    out2 = pl2.run()
    assert out2.stop == "provider_unavailable" and "max_calls" in out2.reason


def test_a_clock_budget_ends_the_loop(tmp_path):
    times = iter(range(0, 10 ** 6, 5000))
    provider = Router({"proof": [proof_reply("lemma q : True := trivial", "BAD_x")]})
    stmt = statement_text()
    client = ModelClient(provider, tmp_path / "calls")
    pl = ProofLoop(stmt, client, FakeLean(), lambda s, t, w: FakeAccept()(s, t, w, ""), tmp_path / "p",
                   options=ProofOptions(max_rounds=10, wall_s=7200, toolchain="t"), clock=lambda: float(next(times)))
    out = pl.run()
    assert out.stop == "wall_budget"


def test_a_cut_off_reply_is_reported_to_the_model(tmp_path):
    from lean_assist_support import reply

    cut = reply("", status="TRANSPORT_FAILED", blocker="api_reply_incomplete_or_tool_call")
    provider = Router({"proof": [cut, proof_reply(lemmas(), proof_body())]})
    pl, _, _ = loop(tmp_path, provider)
    out = pl.run()
    assert out.rounds[0]["outcome"] == "MODEL_CALL_FAILED" and "CUT OFF" in provider.prompts[1]
    assert out.proved


def test_not_proved_within_the_budget_is_exit_10_and_labelled(tmp_path):
    provider = Router(good_script(proof=[proof_reply("lemma q : True := trivial", "BAD_x")]))
    first = make(tmp_path, provider, rounds=2).run()
    out = make(tmp_path, provider, rounds=2, confirm=first.report["llm_lean"]["statement"]["sha256"]).run()
    assert out.status == records.NOT_PROVED and out.exit_code == 10
    assert out.report["llm_lean"]["reason_code"] == "ROUNDS_EXHAUSTED"
    assert out.markdown.startswith(report_head(out, records.NOT_PROVED))
    assert "No proof of it has been accepted by the Lean kernel." in out.markdown.split("\n")[2]
    assert "Nothing in this report is a proof" in out.markdown


def test_the_model_cannot_change_the_statement_it_only_supplies_two_regions(tmp_path):
    provider = Router({"proof": [proof_reply("lemma t : True := trivial", "trivial")]})
    pl, _, accept = loop(tmp_path, provider)
    pl.run()
    stmt, proof_text, _ = accept.calls[0]
    from autoeif.lean_assist.statement import outside_regions

    assert outside_regions(stmt)[0] == outside_regions(proof_text)[0]
    assert outside_regions(stmt)[1] == outside_regions(proof_text)[1]


# ---------------------------------------------------------------------------------------------
# the report and the bundle
# ---------------------------------------------------------------------------------------------
def test_the_report_states_who_wrote_what_in_its_first_lines(tmp_path):
    provider = Router(good_script())
    first = make(tmp_path, provider).run()
    out = make(tmp_path, provider, confirm=first.report["llm_lean"]["statement"]["sha256"]).run()
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    first_lines = md.split("\n")[:4]
    assert first_lines[0] == "# AutoEIF lean-assist report"
    sha = first.report["llm_lean"]["statement"]["sha256"]
    assert first_lines[2] == ("This is an LLM-assisted result of AutoEIF. A language model wrote the Lean theorem and its proof; "
                              "AutoEIF ran the system pipeline, checked the proof with the Lean kernel and bundled the evidence. "
                              "The statement was not produced by AutoEIF's deterministic derivation: it is the statement you "
                              f"confirmed (SHA-256 {sha}), so how faithful it is rests on your confirmation.")
    js = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert js["notice"] == first_lines[2]
    assert js["result_kind"] == "llm_assisted" and js["statement_authorship"] == "language_model"
    assert js["statement_confirmed_by"] == "person" and "is_autoeif_certificate" not in js
    assert js["system"]["verdict"] == "NUMERICALLY_VERIFIED_ONLY"                      # the system's verdict, unchanged
    llm = js["llm_lean"]
    assert llm["status"] == "PROVED" and llm["exit_code"] == 0
    assert llm["statement"]["binders"] and any(b["hypothesis"] for b in llm["statement"]["binders"])
    assert llm["confirmation"]["confirmed_by_person"] is True
    assert llm["proof"]["rounds_used"] == 1 and llm["usage"]["calls"] >= 5
    assert llm["usage"]["prompt_tokens"] > 0 and llm["acceptance"]["stages"]
    assert out.exit_code == 0
    # the vocabulary of the certificate path is not used for the model's work
    for word in ("FORMALLY_VERIFIED", "proof_scope", "certification_basis"):
        assert word not in md and word not in json.dumps(js)
    # the result is labelled as an LLM-assisted result of AutoEIF: never as foreign to AutoEIF, never as equal to a certificate
    low = md.lower()
    for phrase in ("not an autoeif certificate", "is not a certificate", "as strong as", "equivalent to a certificate"):
        assert phrase not in low
    assert "llm-assisted result" in low


def test_bundle_layout(tmp_path):
    provider = Router(good_script())
    first = make(tmp_path, provider, bundle=True).run()
    make(tmp_path, provider, bundle=True, confirm=first.report["llm_lean"]["statement"]["sha256"]).run()
    b = tmp_path / "out" / "bundle"
    names = sorted(p.name for p in b.iterdir())
    for want in ("Statement.lean", "Proof.lean", "verification.out", "fidelity.txt", "reading.txt", "ledger.jsonl", "records.jsonl",
                 "SHA256SUMS", "manifest.json", "REPRODUCE.md", "verify_bundle.sh", "report.md", "report.json", "spec.json",
                 "candidate.json", "headline-type.txt"):
        assert want in names, want
    m = json.loads((b / "manifest.json").read_text())
    assert m["bundle_kind"] == "llm_lean_assist" and "is_autoeif_certificate" not in m
    assert m["result_kind"] == "llm_assisted" and m["statement_authorship"] == "language_model" and m["statement_confirmed_by"] == "person"
    for word in ("FORMALLY_VERIFIED", "proof_scope", "certification_basis"):
        assert word not in json.dumps(m)
    assert m["llm_lean_status"] == "PROVED" and m["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    assert m["statement_confirmed_by_person"] is True and m["theorem"] == "eif_certificate"
    assert (b / "REPRODUCE.md").read_text().startswith(
        "# Re-checking this lean-assist bundle\n\n" + records.banner(records.PROVED, m["statement_sha256"]))
    sums = dict(reversed(line.split("  ", 1)) for line in (b / "SHA256SUMS").read_text().splitlines())
    import hashlib

    for name, sha in sums.items():
        assert hashlib.sha256((b / name).read_bytes()).hexdigest() == sha, name
    assert "SHA256SUMS" not in sums and "manifest.json" in sums
    rows = [json.loads(line) for line in (b / "records.jsonl").read_text().splitlines()]
    assert rows and all("prompt_sha256" in r and "text" not in r for r in rows)


def test_a_bundle_is_written_for_an_unconfirmed_statement_without_a_proof(tmp_path):
    make(tmp_path, Router(good_script()), bundle=True).run()
    b = tmp_path / "out" / "bundle"
    assert (b / "Statement.lean").is_file() and not (b / "Proof.lean").exists()
    assert json.loads((b / "manifest.json").read_text())["llm_lean_status"] == "STATEMENT_NOT_CONFIRMED"


def test_exit_codes_are_the_documented_ones():
    assert (records.EXIT_PROVED, records.EXIT_USAGE, records.EXIT_NOT_RUN, records.EXIT_NOT_PROVED,
            records.EXIT_PROVED_UNCONFIRMED, records.EXIT_STATEMENT_NOT_CONFIRMED, records.EXIT_STATEMENT_FAILED) == \
        (0, 2, 3, 10, 12, 20, 21)
    assert records.exit_code(records.PROVED, {"confirmed_by_person": True}) == 0
    assert records.exit_code(records.PROVED, {"confirmed_by_person": False}) == 12
    from autoeif.formal.requirement import EXIT_LEAN_REQUIRED

    assert EXIT_LEAN_REQUIRED == 15


def test_a_second_call_with_the_same_prompt_reuses_the_stored_reply(tmp_path):
    provider = Router(good_script())
    client = ModelClient(provider, tmp_path / "c")
    a = client.ask("x", "# Task: write the Lean 4 STATEMENT ...", stage="statement")
    b = ModelClient(provider, tmp_path / "c").ask("x", "# Task: write the Lean 4 STATEMENT ...", stage="statement")
    assert a.text == b.text and b.cached and len(provider.prompts) == 1


def test_provider_unavailable_is_raised_for_a_refusing_provider(tmp_path):
    client = ModelClient(Router({"statement": [ProviderLimit("no")]}), tmp_path / "c")
    with pytest.raises(ProviderUnavailable):
        client.ask("x", "# Task: write the Lean 4 STATEMENT ...", stage="s")


def test_the_statement_record_lists_the_hypotheses_the_system_read(tmp_path):
    out, _, _ = first_run(tmp_path)
    st = out.report["llm_lean"]["statement"]
    assert st["hypotheses"] == ["(hY : Measurable Y)", "(hG : Measurable G)", "(hYL2 : MemLp Y 2 P)",
                                "(hGbin : ∀ ω, G ω = 0 ∨ G ω = 1)", "(hpos1 : 0 < P.real {ω | G ω = 1})",
                                "(hpos2 : P.real {ω | G ω = 1} < 1)"]
    assert st["headline"] == "eif_certificate" and st["conclusion"].startswith("MemLp (phiCand P Y G) 2 P")
    assert len(st["sha256"]) == 64 and st["headline_type_sha256"]


def test_a_statement_whose_headline_has_no_elaborated_type_is_repaired(tmp_path):
    class NoDump(FakeLean):
        def __call__(self, source, workdir, name):
            run = super().__call__(source, workdir, name)
            if len(self.calls) == 1:
                run.output = run.output.replace(self.dump, "")
            return run
    provider = Router(good_script())
    provider.script["repair"] = [lean_block(statement_part())]
    out = make(tmp_path, provider, lean=NoDump()).run()
    assert out.status == records.STATEMENT_NOT_CONFIRMED
    assert [a["outcome"] for a in out.report["llm_lean"]["statement"]["attempts"]][:2] == ["NO_HEADLINE_TYPE", "COMPILED"]
