"""The "Options with LLM assistance (off by default)" section of a report and the ``next_steps`` key of ``report.json``.

Which options apply is decided by the table in ``autoeif.next_steps`` over structured facts (verdict, refusal module and reason code,
model kind, candidate, retained derivative, route), never by the wording of a message. Nothing here contacts a model.
"""
from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from autoeif import next_steps as N
from autoeif.formal.runner import LeanResult
from autoeif.numeric import NumericalResult
from autoeif.pipeline import PipelineResult, Verdict, run
from autoeif.report import to_json, to_markdown
from autoeif.spec import ProblemSpec

ROOT = Path(__file__).resolve().parent.parent
SPEC = {"estimand": {"kind": "mean", "of": "Q"}, "model": {"kind": "nonparametric", "observation": ["Q"]}}
HEADING = "## Options with LLM assistance (off by default)"


def facts(situation, **over):
    """A ``Facts`` with every optional condition off; the keyword arguments switch conditions on."""
    base = dict(verdict="", situation=situation, certified=situation == N.CERTIFIED, withheld=False, candidate_present=False,
                derivative_retained=False, route=False, refusal_module="M4", refusal_code="", model_kind="nonparametric",
                rewrite_eligible=False, lean_assist_eligible=False, from_text=False, assist_used=False, simplify_used=False,
                spec_path="")
    base.update(over)
    return N.Facts(**base)


def ids(f):
    return [o.id for o in N.applicable(f)]


# --- the table, one situation at a time --------------------------------------------------------------
def test_exit_10_without_a_proof_route_offers_rewrite_and_lean_assist_and_not_proposals():
    f = facts(N.NUMERICAL_ONLY, verdict="NUMERICALLY_VERIFIED_ONLY", refusal_code="NO_PROOF_ROUTE", candidate_present=True,
              derivative_retained=True, rewrite_eligible=True, lean_assist_eligible=True)
    assert ids(f) == ["rewrite", "lean_assist"]


def test_exit_10_by_a_missing_lean_or_no_formal_offers_nothing():
    for code in ("FORMAL_CHECKING_DISABLED", "LEAN_UNAVAILABLE"):
        f = facts(N.NUMERICAL_ONLY, verdict="NUMERICALLY_VERIFIED_ONLY", refusal_code=code, candidate_present=True,
                  derivative_retained=True, route=True)
        assert ids(f) == []
        assert "Lean" in N._none_reason(f)


def test_exit_10_with_a_route_offers_candidate_and_proof_proposals():
    f = facts(N.NUMERICAL_ONLY, verdict="NUMERICALLY_VERIFIED_ONLY", refusal_code="X", candidate_present=True,
              derivative_retained=True, route=True)
    assert ids(f) == ["candidate_or_proof_proposals"]


def test_exit_11_a_route_that_declines_this_candidate_offers_proposals_and_lean_assist():
    f = facts(N.UNSUPPORTED, verdict="FORMAL_VERIFICATION_UNSUPPORTED", refusal_code="LEAN_RENDER_UNSUPPORTED_EVENTCONDEXP",
              candidate_present=True, derivative_retained=True, route=True, rewrite_eligible=True, lean_assist_eligible=True)
    assert ids(f) == ["rewrite", "candidate_or_proof_proposals", "lean_assist"]


def test_exit_11_for_a_restricted_model_offers_no_lean_assist():
    f = facts(N.UNSUPPORTED, verdict="FORMAL_VERIFICATION_UNSUPPORTED", refusal_code="NO_PROOF_ROUTE", candidate_present=True,
              model_kind="restricted", rewrite_eligible=True, lean_assist_eligible=False)
    assert ids(f) == ["rewrite"]


def test_exit_20_offers_proposals_only():
    f = facts(N.PROOF_FAILED, verdict="FORMAL_PROOF_FAILED", refusal_code="LEAN_PROOF_FAILED", candidate_present=True,
              derivative_retained=True, route=True)
    assert ids(f) == ["candidate_or_proof_proposals"]
    assert "Lean refused the generated certificate" in next_reason(f)


def next_reason(f):
    return " ".join(o.reason(f) for o in N.applicable(f))


def test_a_run_that_already_used_assist_is_not_told_to_use_it():
    f = facts(N.PROOF_FAILED, verdict="FORMAL_PROOF_FAILED", candidate_present=True, derivative_retained=True, route=True,
              assist_used=True)
    assert ids(f) == []


def test_exit_22_offers_rewrite_only_and_never_a_candidate():
    f = facts(N.DERIVATION_FAILED, verdict="DERIVATION_FAILED", refusal_module="M1", refusal_code="FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED",
              rewrite_eligible=True)
    assert ids(f) == ["rewrite"]
    nothing = replace(f, rewrite_eligible=False)
    assert ids(nothing) == [] and "not eligible for a rewrite" in N._none_reason(nothing)


def test_exit_24_offers_no_model_option_on_a_withheld_candidate():
    f = facts(N.REQUIRED_CHECKS_INCOMPLETE, verdict="REQUIRED_CHECKS_INCOMPLETE", withheld=True, refusal_module="M5",
              refusal_code="WITHHELD_NUMERICAL_UNSUPPORTED", derivative_retained=False, rewrite_eligible=False)
    assert ids(f) == [] and "no candidate was released" in N._none_reason(f)


def test_a_certified_result_offers_simplify_once():
    f = facts(N.CERTIFIED, verdict="FORMALLY_VERIFIED", candidate_present=True, derivative_retained=True)
    assert ids(f) == ["simplify"]
    assert ids(replace(f, simplify_used=True)) == []
    assert ids(replace(f, derivative_retained=False)) == []


def test_text_input_adds_the_translation_option_to_an_uncertified_result_only():
    f = facts(N.NUMERICAL_ONLY, verdict="NUMERICALLY_VERIFIED_ONLY", refusal_code="LEAN_UNAVAILABLE", from_text=True)
    assert ids(f) == ["translation"]
    assert ids(replace(f, situation=N.CERTIFIED, certified=True)) == []


@pytest.mark.parametrize("verdict", ["NUMERICAL_VERIFICATION_FAILED", "INCONSISTENT_VERIFICATION_RESULTS", "NOT_IDENTIFIED",
                                     "WITNESS_REPLAY_FAILED", "FORMAL_VERIFICATION_NOT_COMPLETED", "CANDIDATE_NOT_EFFICIENT_FOR_MODEL"])
def test_a_verdict_outside_the_table_has_no_options_and_no_section(verdict):
    f = facts(None, verdict=verdict, candidate_present=True, derivative_retained=True, route=True, from_text=True)
    assert N.applicable(f) == []


def test_the_option_table_has_unique_ids_and_the_commands_are_runnable_spellings():
    assert len({o.id for o in N.OPTIONS}) == len(N.OPTIONS)
    f = facts(N.NUMERICAL_ONLY, spec_path="my problem.json")
    for o in N.OPTIONS:
        cmd = o.command(f)
        assert cmd.startswith("autoeif ")
        assert ("'my problem.json'" in cmd) == ("--spec" in cmd)       # quoted when the path needs it
        assert "--assist" not in cmd or "--assist-provider-config" in cmd
    assert "SPEC.json" in N.OPTIONS[0].command(facts(N.NUMERICAL_ONLY))


# --- real and synthetic results ----------------------------------------------------------------------
def synthetic(verdict, **kw):
    return PipelineResult(spec=ProblemSpec.from_dict(SPEC), verdict=verdict, **kw)


def test_a_no_formal_run_names_why_no_option_applies(tmp_path):
    spec = ProblemSpec.from_dict(json.loads((ROOT / "examples" / "specs" / "nonparametric_mean.json").read_text()))
    result = run(spec, artifact_dir=tmp_path, skip_formal=True)
    N.set_context(result, spec_path="spec.json")
    ns = json.loads(to_json(result))["next_steps"]
    assert ns["options"] == [] and ns["situation"] == "numerical_only" and "none_apply_reason" in ns
    md = to_markdown(result)
    assert HEADING in md and "No LLM-assisted option applies to this result" in md and "Nothing in this report used a language model" in md


def test_a_derivation_failure_is_offered_a_rewrite_with_the_actual_spec_path(tmp_path):
    spec = ProblemSpec.from_dict(json.loads((ROOT / "tests" / "fixtures" / "rewrite" / "full_data_mar_mean.json").read_text()))
    result = run(spec, artifact_dir=tmp_path)
    assert result.verdict == Verdict.DERIVATION_FAILED
    N.set_context(result, spec_path="tests/fixtures/rewrite/full_data_mar_mean.json")
    ns = json.loads(to_json(result))["next_steps"]
    assert [o["id"] for o in ns["options"]] == ["rewrite"] and ns["situation"] == "derivation_failed"
    assert ns["options"][0]["command"] == ("autoeif execute --spec tests/fixtures/rewrite/full_data_mar_mean.json --rewrite "
                                           "--mode deterministic-first --provider-config provider.json --out-dir out-rewrite")
    md = to_markdown(result)
    assert HEADING in md and "**Rewrite the problem** (docs/llm-assistance.md, slot 2: Rewrite)" in md and "A model can:" in md and "A model cannot:" in md
    assert "A model never decides acceptance; Lean does." in md
    assert "A `lean-assist` result is an LLM-assisted result" in md and "not an AutoEIF certificate" not in md
    assert "`SPEC.json` stands for" not in md                      # the path is known


def test_the_spec_placeholder_is_explained_when_the_path_is_unknown(tmp_path):
    spec = ProblemSpec.from_dict(json.loads((ROOT / "tests" / "fixtures" / "rewrite" / "full_data_mar_mean.json").read_text()))
    result = run(spec, artifact_dir=tmp_path)
    md = to_markdown(result)
    assert "--spec SPEC.json" in md and "`SPEC.json` stands for the file holding your typed specification." in md


def test_a_proof_failure_with_a_retained_derivative_offers_the_assist_command():
    result = synthetic(Verdict.FORMAL_PROOF_FAILED, formal=LeanResult(status="PROOF_FAILED", reason="x"), route="a_route",
                       derivative_sha="d" * 64, derivative_node=object(), candidate_sympy=__import__("sympy").Symbol("c"),
                       numerical=NumericalResult(status="PASS", paths=(), laws=(), n_directions=0))
    N.set_context(result, spec_path="p.json")
    ns = json.loads(to_json(result))["next_steps"]
    assert [o["id"] for o in ns["options"]] == ["candidate_or_proof_proposals"]
    assert ns["options"][0]["command"] == ("autoeif derive-report --spec p.json --assist --assist-provider-config provider.json "
                                           "--max-proposals 2 --out-dir out-assist")
    assert ns["facts"]["route"] is True and ns["facts"]["derivative_retained"] is True
    md = to_markdown(result)
    assert md.count(HEADING) == 1 and "only if the Lean kernel certifies it" in md


def test_a_withheld_candidate_gets_the_exit_24_situation_and_no_model_option():
    result = synthetic(Verdict.REQUIRED_CHECKS_INCOMPLETE, candidate_withheld={
        "status": "WITHHELD", "reason": "No candidate is released.", "reason_codes": ["NUMERICAL_UNSUPPORTED"]})
    ns = json.loads(to_json(result))["next_steps"]
    assert ns["situation"] == "required_checks_incomplete" and ns["options"] == [] and "no candidate was released" in ns["none_apply_reason"]
    assert "No LLM-assisted option applies to this result" in to_markdown(result)


def test_a_verdict_without_a_section_has_an_empty_options_list_and_no_heading():
    result = synthetic(Verdict.NUMERICAL_VERIFICATION_FAILED)
    ns = json.loads(to_json(result))["next_steps"]
    assert ns["situation"] is None and ns["options"] == [] and "none_apply_reason" not in ns
    assert HEADING not in to_markdown(result)


def test_a_certified_result_gets_the_section_only_when_simplify_applies(monkeypatch):
    from autoeif import execution

    monkeypatch.setattr(execution, "_certified", lambda result: True)
    plain = synthetic(Verdict.FORMALLY_VERIFIED)
    assert N.facts_of(plain).situation == N.CERTIFIED
    assert N.markdown_lines(plain) == []                           # nothing retained: nothing to offer
    full = synthetic(Verdict.FORMALLY_VERIFIED, derivative_sha="d" * 64, derivative_node=object(),
                     candidate_sympy=__import__("sympy").Symbol("c"))
    N.set_context(full, spec_path="p.json")
    lines = N.markdown_lines(full)
    assert lines[0] == HEADING and any("--simplify" in ln for ln in lines)
    N.set_context(full, spec_path="p.json", simplify=True)
    assert N.markdown_lines(full) == []


def test_no_model_is_contacted_and_the_report_text_is_deterministic():
    result = synthetic(Verdict.NUMERICALLY_VERIFIED_ONLY, route_unsupported_reason="formal verification skipped by caller")
    assert to_markdown(result) == to_markdown(result) and to_json(result) == to_json(result)


# --- the documentation table matches the code table ------------------------------------------------------
def test_the_documented_table_matches_the_code_table():
    text = (ROOT / "docs" / "llm-assistance.md").read_text(encoding="utf-8")
    section = text.split("## What you can do next", 1)[1].split("\n## ", 1)[0]
    rows = [[c.strip().strip("`") for c in ln.strip().strip("|").split("|")] for ln in section.splitlines()
            if ln.startswith("| ") and not ln.startswith("| ---") and not ln.startswith("| Situation")]
    assert rows, "the table of the documentation was not found"
    by_id = {o.id: o for o in N.OPTIONS}
    documented = set()
    base = facts(N.NUMERICAL_ONLY)
    for situation, option, command, *_ in rows:
        key = re.sub(r"[^a-z_]", "", option.split(" ")[0])
        assert key in by_id, option
        assert command == by_id[key].command(base), (key, command)
        documented.add(key)
    assert documented == set(by_id)
    # every situation of the code is named in the documentation
    for name, (exit_codes, _) in N.SITUATIONS.items():
        assert any(exit_codes in ln or name in ln for ln in section.splitlines()), name


def test_the_rewrite_reason_of_a_failed_derivation_follows_the_refusal_code():
    def reason(code, module="M2"):
        f = facts(N.DERIVATION_FAILED, verdict="DERIVATION_FAILED", refusal_module=module, refusal_code=code,
                  rewrite_eligible=True)
        return N.OPTIONS[0].reason(f)

    assert reason("DERIVATION_EXCEPTION_TargetError").startswith(
        "the system could not differentiate the problem as written")
    full = reason("FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED", "M1")
    assert "full-data model" in full and "differentiate" not in full
    assert "M1 FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED" in full
    for code in ("CANDIDATE_OUTSIDE_IR", "DERIVATIVE_OUTSIDE_IR", "DERIVATION_FAILED"):
        assert "differentiate" not in reason(code)


def test_the_language_model_sentence_is_derived_from_the_run(tmp_path):
    """`--ask` and `--assist` runs must not be told that no language model was used."""
    from types import SimpleNamespace

    spec = ProblemSpec.from_dict(json.loads((ROOT / "examples" / "specs" / "nonparametric_mean.json").read_text()))
    result = run(spec, artifact_dir=tmp_path, skip_formal=True)
    N.set_context(result, spec_path="spec.json")
    md = to_markdown(result)
    assert "Nothing in this report used a language model" in md and "person-confirmed" not in md
    assert "or, with `--yes`, by nobody" in md
    for context, flag in ((dict(from_text=True), "`--ask`"), (dict(assist=True), "`--assist`")):
        N.set_context(result, spec_path="spec.json", **context)
        md = to_markdown(result)
        assert "Nothing in this report used a language model" not in md
        assert "This run involved a language model" in md and flag in md
    loop = SimpleNamespace(target_derivative_request={"origin": "proof_task", "assist": {"provider": "p"}})
    assert N.model_uses(loop, facts(N.NUMERICAL_ONLY)) and not N.model_uses(SimpleNamespace(), facts(N.NUMERICAL_ONLY))


def test_a_rejected_translation_request_is_not_called_a_proposal_request():
    from autoeif.failure_taxonomy import rejection_text

    item = {"http_status": 400, "message": "bad"}
    assert rejection_text({**item, "stage": "translation"}).startswith("translation request rejected by the provider")
    assert rejection_text({**item, "stage": "rewrite"}).startswith("proposal request rejected by the provider")
