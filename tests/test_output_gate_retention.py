"""OUTPUT_GATE: no candidate is reported as the EIF without the evidence for it.

Retention tests: when the target evaluator runs out of work inside the
tangent-membership check, membership is ``ERROR``/``NOT_CHECKED``; the projection
is still computed (it must not fire on a witnessed ``NOT_IN_TANGENT`` only), and a
restricted model's UNPROJECTED nonparametric influence function -- the wrong EIF --
must not be returned under a neutral verdict.

Expected influence functions are computed here by direct finite sums; nothing in
``src`` supplies them. Work exhaustion is forced through the REAL evaluator with a
small ``max_steps`` rather than a stub exception, so the failure is the real
one.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest

from autoeif import pipeline, target_eval
from autoeif import tangent_verify as tv
from autoeif.ir import Const
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.project_symbolic import SymbolicProjection, project_symbolic
from autoeif.spec import ProblemSpec
from autoeif.target import TargetError, parse_program

F = Fraction
V = pipeline.Verdict

# ---------------------------------------------------------------------------
# A small restricted model with a known closed form: W ⟂ A, Ψ = E[AW]
# (EIF = W·E[A] + A·E[W] − 2Ψ; the nonparametric IF is AW − Ψ, NOT in T).
# ---------------------------------------------------------------------------
W_VALUES = (F(-1), F(0), F(2))
A_VALUES = (F(0), F(1), F(3))


def _coord(name):
    return {"op": "coord", "name": name}


def _product_spec(*, restricted=True):
    program = {"version": 1, "definitions": {},
               "body": {"op": "expectation", "law": "P", "over": ["W", "A"],
                        "body": {"op": "mul", "args": [_coord("A"), _coord("W")]}}}
    if restricted:
        model = {"kind": "factorized", "observation": ["W", "A"],
                 "conditional_independence": "declared",
                 "factors": [{"of": "W", "given": [], "status": "unrestricted"},
                             {"of": "A", "given": [], "status": "unrestricted"}]}
    else:
        model = {"kind": "nonparametric", "observation": ["W", "A"]}
    spec = ProblemSpec.from_dict({"estimand": {"kind": "expression", "program": program},
                                  "model": model})
    spec.validate()
    return spec


def _product_law(pw, pa, label):
    support = tuple(product(W_VALUES, A_VALUES))
    probs = tuple(pw[i] * pa[j] for i in range(3) for j in range(3))
    return DiscreteLaw(("W", "A"), support, probs, label)


LAWS = (
    _product_law((F(1, 6), F(1, 3), F(1, 2)), (F(2, 5), F(1, 5), F(2, 5)), "prod-0"),
    _product_law((F(1, 2), F(1, 4), F(1, 4)), (F(1, 7), F(2, 7), F(4, 7)), "prod-1"),
)


def _oracle(law):
    ew = sum((p * w for (w, _a), p in zip(law.support, law.probs)), F(0))
    ea = sum((p * a for (_w, a), p in zip(law.support, law.probs)), F(0))
    psi = sum((p * w * a for (w, a), p in zip(law.support, law.probs)), F(0))
    return psi, [w * ea + a * ew - 2 * psi for (w, a) in law.support], \
        [w * a - psi for (w, a) in law.support]


def _values(node, law, psi):
    memo: dict = {}
    return [eval_ir(node, dict(zip(law.coords, pt)), law, params={"psi_plug": psi}, cache=memo)
            for pt in law.support]


def _run(spec, tmp_path, **options):
    return pipeline.run(spec, laws=list(LAWS), artifact_dir=tmp_path,
                        skip_formal=True, skip_continuous=True, **options)


@pytest.fixture
def membership_out_of_work(monkeypatch):
    """Ψ in the MEMBERSHIP check only is evaluated by the real target evaluator
    with a tiny work limit, so it raises TargetBudgetExceeded on every law (the
    real work-exhaustion failure); the numerical verifier keeps its ordinary limit."""
    real = tv.psi_evaluator

    def starved(spec):
        if spec.estimand.kind == "expression":
            program = spec.estimand.params["program"]
            return lambda law: target_eval.evaluate_target(program, law, max_steps=5)
        return real(spec)

    monkeypatch.setattr(tv, "psi_evaluator", starved)
    return starved


def test_the_forced_budget_failure_is_the_real_evaluator_failure(membership_out_of_work):
    spec = _product_spec()
    with pytest.raises(target_eval.TargetBudgetExceeded):
        tv.psi_evaluator(spec)(LAWS[0])
    res = tv.verify_tangent(spec, None, laws=LAWS)
    assert res.membership == "NOT_APPLICABLE"  # no candidate: nothing to check


def test_unproven_membership_is_projected_to_the_exact_eif(tmp_path, membership_out_of_work):
    """Unproven membership. Membership is ERROR, yet the nonparametric IF AW − Ψ is not
    retained: the projection is computed and is EXACTLY the closed
    form at every law, but -- its own membership still unchecked here (the
    starved evaluator) -- it is withheld, with the projection recorded."""
    result = _run(_product_spec(), tmp_path)
    assert result.tangent.membership == "ERROR", result.tangent.to_dict()
    assert result.projection is not None and result.projection.ok
    assert result.contract_binding["projected"] is True
    assert "OUTPUT_GATE: projected_on_unproven_membership" in result.output_gate["events"]
    assert any(w.startswith("OUTPUT_GATE: projected_on_unproven_membership")
               for w in result.warnings)
    assert result.numerical.status == "PASS", result.numerical.to_dict()
    assert result.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    assert result.candidate_withheld["reason_codes"] == ["TANGENT_ERROR"]
    assert result.candidate_withheld["projection_applied"] is True
    node = _assert_no_payload(result)
    for law in LAWS:
        psi, eif, raw = _oracle(law)
        assert eif != raw
        assert _values(node, law, psi) == eif
    assert result.to_dict()["output_gate"]["counters"]["projected_on_unproven_membership"] == 1


def test_projection_on_unproven_membership_is_released_once_membership_checks(
        tmp_path, monkeypatch):
    """Only the PRE-projection membership check is starved: the projected
    candidate's own check completes (IN_TANGENT), so the exact EIF is released."""
    real = tv.verify_tangent
    calls = {"n": 0}

    def first_starved(spec, candidate=None, **kw):
        calls["n"] += 1
        res = real(spec, candidate, **kw)
        if calls["n"] == 1:
            res.membership, res.warnings = "ERROR", ["membership check out of work (injected)"]
        return res
    monkeypatch.setattr(pipeline, "verify_tangent", first_starved)
    result = _run(_product_spec(), tmp_path)
    assert result.tangent.membership == "IN_TANGENT"
    assert "OUTPUT_GATE: projected_on_unproven_membership" in result.output_gate["events"]
    assert result.verdict == V.NUMERICALLY_VERIFIED_ONLY and not result.candidate_withheld
    assert result.eif_established is True
    for law in LAWS:
        psi, eif, _raw = _oracle(law)
        assert _values(result.candidate_node, law, psi) == eif


def _assert_no_payload(result):
    """No answer-usable payload anywhere public; identity and records kept."""
    from autoeif.report import to_json

    assert result.candidate_node is None and result.candidate_sympy is None
    assert result.candidate_ir == result.candidate_latex == result.raw_candidate_replay == ""
    assert not result.statistical_presentation and not result.projected_from_ir
    node, _replay = result._withheld_check_payload
    text = to_json(result)
    from autoeif.ir import serialize, to_sympy
    assert serialize(node) not in text and str(to_sympy(node)) not in text
    assert result.derivative_node is None and result.derivative_ir == ""
    record = result.to_dict()
    assert record["candidate"]["sympy"] is None and record["candidate"]["canonical_ir"] == ""
    assert "replay_json" not in record["candidate"] and "raw_replay" not in record["candidate"]
    assert record["candidate_withheld"]["status"] == "WITHHELD"
    assert record["candidate_withheld"]["candidate_sha256"] == result.candidate_sha != ""
    assert record["eif_established"] is False
    return node


def test_no_projection_and_unproven_membership_is_withheld(
        tmp_path, membership_out_of_work, monkeypatch):
    """Gate: no closed form available ⇒ REQUIRED_CHECKS_INCOMPLETE and no
    answer; the (wrong) unprojected candidate survives only privately."""
    monkeypatch.setattr(pipeline, "project_symbolic",
                        lambda tangent, node: SymbolicProjection(None, "none encoded (injected)"))
    result = _run(_product_spec(), tmp_path)
    assert result.verdict == V.REQUIRED_CHECKS_INCOMPLETE, result.to_dict()["warnings"]
    assert result.candidate_withheld["reason_codes"] == ["TANGENT_ERROR"]
    node = _assert_no_payload(result)
    for law in LAWS:  # it is exactly the (wrong) nonparametric IF
        psi, _eif, raw = _oracle(law)
        assert _values(node, law, psi) == raw
    events = result.to_dict()["output_gate"]["events"]
    assert "OUTPUT_GATE: projection_unavailable_on_unproven_membership" in events
    assert "OUTPUT_GATE: candidate_withheld" in events
    assert result.numerical.status == "PASS"  # the check records are preserved


def test_caller_disabled_projection_with_unproven_membership_is_withheld(
        tmp_path, membership_out_of_work):
    result = _run(_product_spec(), tmp_path, project_onto_tangent=False)
    assert result.tangent.membership == "ERROR"
    assert result.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    _assert_no_payload(result)


def test_witnessed_non_membership_keeps_its_refutation_verdict(tmp_path):
    """A refuted candidate keeps its class and is withheld under it."""
    result = _run(_product_spec(), tmp_path, project_onto_tangent=False)
    assert result.verdict == V.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
    assert result.candidate_withheld["reason_codes"] == ["TANGENT_NOT_IN_TANGENT"]
    assert "refuted" in result.candidate_withheld["reason"]
    _assert_no_payload(result)


def test_proven_membership_path_is_unchanged(tmp_path):
    result = _run(_product_spec(), tmp_path)
    assert result.verdict == V.NUMERICALLY_VERIFIED_ONLY
    assert result.tangent.membership == "IN_TANGENT"
    assert result.eif_established is True and not result.output_gate
    assert "output_gate" not in result.to_dict() and not result.candidate_withheld


def test_projection_leaves_an_in_tangent_candidate_unchanged(tmp_path):
    """Π_T is idempotent: projecting the already-efficient candidate again
    returns the same function."""
    spec = _product_spec()
    result = _run(spec, tmp_path)
    again = project_symbolic(spec.model.tangent, result.candidate_node)
    assert again.ok, again.reason
    for law in LAWS:
        psi, eif, _raw = _oracle(law)
        assert _values(again.node, law, psi) == eif


def test_score_span_candidate_already_in_t_is_unchanged_when_membership_unproven(
        tmp_path, monkeypatch):
    """A restricted model whose derived IF is already in T (mean of Y under
    T = span{Y − E[Y]}): unproven membership projects, and the projection is
    the same function Y − E[Y] (checked on the private payload); unestablished,
    it is not released."""
    from autoeif.numeric import DiscreteLayerInapplicable, default_laws

    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "score_span", "observation": ["Y"], "generator": {"of": "Y"}}})
    spec.validate()
    control = pipeline.run(spec, artifact_dir=tmp_path / "control", skip_formal=True,
                           skip_continuous=True)
    assert control.tangent.membership == "IN_TANGENT"
    assert control.verdict == V.NUMERICALLY_VERIFIED_ONLY and control.eif_established

    def undefined(spec):
        def evaluate(law):
            raise DiscreteLayerInapplicable("injected: no finite-law value")
        return evaluate
    monkeypatch.setattr(tv, "psi_evaluator", undefined)
    r = pipeline.run(spec, artifact_dir=tmp_path / "unchecked", skip_formal=True,
                     skip_continuous=True)
    assert r.tangent.membership == "NOT_CHECKED"
    assert "OUTPUT_GATE: projected_on_unproven_membership" in r.output_gate["events"]
    assert r.verdict == V.REQUIRED_CHECKS_INCOMPLETE and not r.eif_established
    node = _assert_no_payload(r)
    for law in default_laws(spec):
        ey = sum((p * pt[0] for pt, p in zip(law.support, law.probs)), F(0))
        got = _values(node, law, ey)
        assert got == [pt[0] - ey for pt in law.support]


def test_full_model_is_unaffected_by_a_starved_membership_check(tmp_path, membership_out_of_work):
    result = _run(_product_spec(restricted=False), tmp_path)
    assert result.tangent.membership == "NOT_APPLICABLE"
    assert result.verdict == V.NUMERICALLY_VERIFIED_ONLY
    assert result.eif_established is True and not result.output_gate
    assert result.projection is None and not result.projected_from_ir
    for law in LAWS:
        psi, _eif, raw = _oracle(law)
        assert _values(result.candidate_node, law, psi) == raw


# ---------------------------------------------------------------------------
# A declared root bracket must hold exactly one simple root
# ---------------------------------------------------------------------------
def _root_program(equation, bracket=("0", "1"), body=None):
    root = {"op": "root", "parameter": "t", "equation": equation,
            "bracket": list(bracket), "law": "P"}
    return parse_program({"version": 1, "definitions": {"r": root},
                          "body": body or {"op": "ref", "name": "r"}})


_MEAN_X = {"op": "expectation", "law": "P", "over": ["X"], "body": _coord("X")}
_T = {"op": "parameter", "name": "t"}
_LINEAR = {"op": "sub", "args": [_T, _MEAN_X]}                       # t − E[X]
_TWO_ROOTS = {"op": "mul", "args": [                                 # (2t − 1)(t − E[X])
    {"op": "sub", "args": [{"op": "mul", "args": [{"op": "const", "value": "2"}, _T]},
                           {"op": "const", "value": "1"}]}, _LINEAR]}


def _bernoulli(p, label="bern"):
    return DiscreteLaw(("X",), ((F(0),), (F(1),)), (1 - p, p), label)


def test_unique_root_is_selected():
    value = target_eval.evaluate_target(_root_program(_LINEAR), _bernoulli(F(1, 3)))
    assert value == F(1, 3)


@pytest.mark.parametrize("equation, bracket, why", [
    (_TWO_ROOTS, ("0", "1"), "2 interior roots"),
    (_LINEAR, ("1/2", "1"), "0 interior roots"),      # E[X] = 1/3 lies outside
    (_LINEAR, ("1/3", "1"), "no interior root"),      # boundary root only
])
def test_non_unique_or_empty_bracket_raises_a_target_error(equation, bracket, why):
    with pytest.raises(target_eval.RootSelectionUndefined) as caught:
        target_eval.evaluate_target_result(_root_program(equation, bracket),
                                           _bernoulli(F(1, 3)))
    assert why in str(caught.value)
    # Both hierarchies: the law is UNDEFINED (every skip path) and a TargetError.
    assert isinstance(caught.value, target_eval.TargetUndefined)
    assert isinstance(caught.value, ZeroDivisionError)
    assert isinstance(caught.value, TargetError)


def test_repeated_root_is_a_method_failure_not_an_undefined_target(tmp_path):
    """One distinct (double) root: the bracket selects a value, only the
    simple-root method fails. Still skipped, never counted as Ψ
    undefined (tests/test_selector_refusal_diagnostics.py pins this distinction)."""
    with pytest.raises(target_eval.TargetUndefined) as caught:
        target_eval.evaluate_target_result(_root_program(_TWO_ROOTS), _bernoulli(F(1, 2)))
    assert not isinstance(caught.value, target_eval.RootSelectionUndefined)
    assert caught.value.selector_method_failure is True
    result = pipeline.run(_root_spec(_TWO_ROOTS), laws=[_bernoulli(F(1, 2), "b-1/2")],
                          artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "ERROR"
    assert result.numerical.undefined_at_every_law is False
    assert result.verdict == V.REQUIRED_CHECKS_INCOMPLETE  # untested, so withheld
    assert "TARGET_UNDEFINED_AT_EVERY_LAW" not in result.candidate_withheld["reason_codes"]


def _expensive_then_root():
    """Body = E[E[X·Y]] · r: the expensive factor is evaluated first, so the
    work limit is exhausted before the root is ever reached."""
    def nested(depth):
        if depth == 0:
            return {"op": "mul", "args": [_coord("X"), _coord("Y")]}
        return {"op": "expectation", "law": "P", "over": ["X", "Y"], "body": nested(depth - 1)}
    return {"op": "mul", "args": [nested(2), {"op": "ref", "name": "r"}]}


def _grid_law():
    support = tuple((F(x), F(y)) for x in (0, 1) for y in range(8))
    weights = [F(1 + (k % 5)) for k in range(len(support))]
    return DiscreteLaw(("X", "Y"), support, tuple(w / sum(weights) for w in weights), "grid")


def test_budget_probe_reports_an_undefined_root_instead_of_running_out_of_work():
    law = _grid_law()
    good = _root_program(_LINEAR, body=_expensive_then_root())
    bad = _root_program(_TWO_ROOTS, body=_expensive_then_root())
    target_eval.evaluate_target_result(good, law)  # defined and affordable by default
    # The smallest power-of-two limit the defined program fits in; a quarter of
    # it starves the full evaluation, while 10x that still covers one root.
    limit = 16
    while True:
        try:
            target_eval.evaluate_target_result(good, law, max_steps=limit)
            break
        except target_eval.TargetBudgetExceeded:
            limit *= 2
    starved = limit // 4
    with pytest.raises(target_eval.TargetBudgetExceeded):
        target_eval.evaluate_target_result(good, law, max_steps=starved)
    with pytest.raises(target_eval.TargetBudgetExceeded):
        # Probe disabled: the budget error only.
        target_eval.evaluate_target_result(bad, law, max_steps=starved, probe_roots=False)
    with pytest.raises(target_eval.RootSelectionUndefined) as caught:
        target_eval.evaluate_target_result(bad, law, max_steps=starved)
    assert "root-definedness probe" in str(caught.value)


def test_an_expensive_probe_keeps_the_budget_error():
    """If the probe itself runs out of work, nothing is concluded: still a budget error."""
    law = _grid_law()
    bad = _root_program(_TWO_ROOTS, body=_expensive_then_root())
    with pytest.raises(target_eval.TargetBudgetExceeded):
        target_eval.evaluate_target_result(bad, law, max_steps=3)


# ---------------------------------------------------------------------------
# No retained candidate when Ψ is undefined at every law
# ---------------------------------------------------------------------------
def _root_spec(equation):
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1,
            "definitions": {"r": {"op": "root", "parameter": "t", "equation": equation,
                                  "bracket": ["0", "1"], "law": "P"}},
            "body": {"op": "ref", "name": "r"}}},
        "model": {"kind": "nonparametric", "observation": ["X"]}})


BERNOULLI_LAWS = [_bernoulli(F(1, 3), "b-1/3"), _bernoulli(F(3, 4), "b-3/4")]


def test_target_undefined_at_every_law_withholds_the_candidate(tmp_path):
    spec = _root_spec(_TWO_ROOTS)
    result = pipeline.run(spec, laws=BERNOULLI_LAWS, artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "ERROR", result.numerical.to_dict()
    assert result.numerical.undefined_at_every_law is True
    assert result.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    assert "TARGET_UNDEFINED_AT_EVERY_LAW" in result.candidate_withheld["reason_codes"]
    _assert_no_payload(result)
    record = result.to_dict()
    assert record["numerical_verification"]["undefined_at_every_law"] is True
    assert record["output_gate"]["counters"]["root_bracket_not_unique"] == len(BERNOULLI_LAWS)


def test_a_defined_root_program_is_unaffected(tmp_path):
    spec = _root_spec(_LINEAR)
    result = pipeline.run(spec, laws=BERNOULLI_LAWS, artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.verdict == V.NUMERICALLY_VERIFIED_ONLY, result.to_dict()["warnings"]
    assert result.eif_established is True and not result.output_gate
    assert result.candidate_node is not None and result.raw_candidate_replay == ""
    assert "undefined_at_every_law" not in result.to_dict()["numerical_verification"]


def test_a_merely_expensive_target_is_withheld_but_not_called_undefined(tmp_path, monkeypatch):
    """A work-limit shortfall: the same problem passes at the normal budget and
    is withheld at a tiny one, as INCOMPLETE -- never as undefined or refuted."""
    spec = _root_spec(_LINEAR)
    real = target_eval._evaluate_target_result

    def starved(program, law, **kw):
        return real(program, law, max_steps=5)
    monkeypatch.setattr(target_eval, "evaluate_target_result", starved)
    result = pipeline.run(spec, laws=BERNOULLI_LAWS, artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "UNSUPPORTED", result.numerical.to_dict()
    assert result.numerical.incomplete_check == "TargetBudgetExceeded"
    assert result.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    codes = result.candidate_withheld["reason_codes"]
    assert "TARGET_CHECK_INCOMPLETE" in codes and "TARGET_UNDEFINED_AT_EVERY_LAW" not in codes
    assert "not a mathematical" in result.candidate_withheld["reason"]
    _assert_no_payload(result)


def test_starved_target_with_a_lean_certificate_is_incomplete_not_inconsistent(
        tmp_path, monkeypatch):
    """An incomplete check under a positive formal
    verdict is REQUIRED_CHECKS_INCOMPLETE, never INCONSISTENT_VERIFICATION_RESULTS."""
    from autoeif.numeric import NumericalResult

    out = pipeline.PipelineResult(spec=_root_spec(_LINEAR), verdict=V.FORMALLY_VERIFIED)
    out.candidate_node = Const(F(0))
    out.numerical = NumericalResult(status="UNSUPPORTED", incomplete_check="TargetBudgetExceeded")
    pipeline._apply_output_gates(out, out.spec)
    assert out.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    assert out.candidate_withheld["reason_codes"][0] == "TARGET_CHECK_INCOMPLETE"


def test_a_withheld_matrix_child_never_yields_an_accepted_matrix(monkeypatch, tmp_path):
    """A withheld child blocks matrix acceptance even when every child's numerical
    record and the joint check read PASS (the withholding is injected after a
    real, passing child run), and the joint check still examines the ORIGINAL
    child candidates through the private payload."""
    from test_matrix_pipeline import _laws, _spec

    from autoeif.matrix_pipeline import run_matrix

    good = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path / "good")
    assert good.status == "PASS"
    real_run = pipeline.run

    def withheld_but_concealed(*args, **kwargs):
        child = real_run(*args, **kwargs)
        node = child.candidate_node
        child.candidate_withheld = {"status": "WITHHELD", "reason_codes": ["TARGET_CHECK_INCOMPLETE"],
                                    "candidate_sha256": child.candidate_sha, "reason": "injected"}
        pipeline._withhold_candidate(child)
        assert child.candidate_node is None and child._withheld_check_payload[0] is node
        return child

    monkeypatch.setattr(pipeline, "run", withheld_but_concealed)
    result = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path / "withheld")
    assert result.joint_numerical_verification["status"] == "PASS"  # joint check ran
    assert result.status == "INCOMPLETE", result.to_dict()
    assert result.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    for entry in result.to_dict()["components"]:
        report = entry["report"]
        assert report["candidate_withheld"]["status"] == "WITHHELD"
        assert report["candidate"]["canonical_ir"] == "" and "raw_replay" not in report["candidate"]


# ---------------------------------------------------------------------------
# Interfaces
# ---------------------------------------------------------------------------
def test_interfaces_name_the_new_verdicts():
    from autoeif import cli, report
    from autoeif.failure_taxonomy import classify_pipeline_result
    from autoeif.report_pdf import _VERDICT_COLOUR
    from autoeif.webui import VERDICT_MEANING

    for verdict in (V.REQUIRED_CHECKS_INCOMPLETE,):
        assert "No answer is released" in report.VERDICT_GLOSS[verdict]
        assert verdict in VERDICT_MEANING and _VERDICT_COLOUR[verdict] == "failred"
        code = cli._EXIT_GUARDED[verdict]
        assert 20 <= code < 30 and code not in set(cli._EXIT.values())
        assert verdict not in cli._EXIT  # the pinned table is untouched
        assert classify_pipeline_result({"verdict": verdict})["failure_category"] == "VERIFIER_INCOMPLETE"
    from autoeif.execution import _VERIFIED_VERDICTS
    assert V.REQUIRED_CHECKS_INCOMPLETE not in _VERIFIED_VERDICTS


def test_markdown_never_prints_a_withheld_candidate(
        tmp_path, membership_out_of_work, monkeypatch):
    from autoeif.ir import serialize
    from autoeif.report import to_json, to_markdown

    monkeypatch.setattr(pipeline, "project_symbolic",
                        lambda tangent, node: SymbolicProjection(None, "none encoded (injected)"))
    result = _run(_product_spec(), tmp_path)
    md = to_markdown(result)
    assert "_Candidate withheld because required checks did not establish an answer._" in md
    assert serialize(result._withheld_check_payload[0]) not in md
    assert "TANGENT_ERROR" in md
    payload = to_json(result)
    assert '"eif_established": false' in payload
    assert '"artifact_path"' not in payload or '"[withheld]"' in payload


# ---------------------------------------------------------------------------
# Egress: other public paths cannot re-publish a withheld candidate
# ---------------------------------------------------------------------------
def _withheld_product_run(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "project_symbolic",
                        lambda tangent, node: SymbolicProjection(None, "none encoded (injected)"))
    return _run(_product_spec(), tmp_path)


def test_private_payload_is_not_a_dataclass_field_nor_pickled(
        tmp_path, membership_out_of_work, monkeypatch):
    import dataclasses
    import pickle

    result = _withheld_product_run(tmp_path, monkeypatch)
    names = {f.name for f in dataclasses.fields(result)}
    assert "_withheld_check_payload" not in names and "_withheld_derivative" not in names
    assert result._withheld_check_payload is not None
    assert "_withheld_check_payload" not in repr(result)
    restored = pickle.loads(pickle.dumps(result))
    assert getattr(restored, "_withheld_check_payload", None) is None
    assert getattr(restored, "_withheld_derivative", None) is None
    assert restored.candidate_withheld == result.candidate_withheld


def test_formal_record_and_open_conditions_of_a_withheld_run_are_redacted(
        tmp_path, membership_out_of_work, monkeypatch):
    from autoeif.formal.runner import LeanResult
    from autoeif.report import to_markdown

    result = _withheld_product_run(tmp_path, monkeypatch)
    result.formal = LeanResult(status="PROOF_FAILED", theorem="cert",
                               artifact_path=str(tmp_path / "Cert_abc.lean"),
                               stderr="error: ... candidate (A*W - psi) ...")
    record = result.to_dict()["formal_verification"]
    assert record["artifact_path"] == "[withheld]" and record["stderr_tail"] == "[withheld]"
    assert record["status"] == "PROOF_FAILED"
    assert str(tmp_path / "Cert_abc.lean") not in to_markdown(result)
    assert all(c.get("statement", "").startswith("[withheld")
               for c in result.open_conditions if c.get("origin") == "checked_candidate")


def test_no_proposal_task_or_provider_prompt_for_a_withheld_baseline(
        tmp_path, membership_out_of_work, monkeypatch):
    from autoeif.execution import ProposalError, candidate_task

    result = _withheld_product_run(tmp_path, monkeypatch)
    assert result.proof_task is None
    with pytest.raises(ProposalError, match="withheld"):
        candidate_task(result)


def test_withheld_matrix_child_values_are_not_published(monkeypatch, tmp_path):
    from test_matrix_pipeline import _laws, _spec

    from autoeif.matrix_pipeline import run_matrix

    real_run = pipeline.run

    def withheld(*args, **kwargs):
        child = real_run(*args, **kwargs)
        child.candidate_withheld = {"status": "WITHHELD", "reason_codes": ["TARGET_CHECK_INCOMPLETE"],
                                    "candidate_sha256": child.candidate_sha, "reason": "injected"}
        pipeline._withhold_candidate(child)
        return child

    monkeypatch.setattr(pipeline, "run", withheld)
    result = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path)
    joint = result.to_dict()["joint_numerical_verification"]
    assert joint["status"] == "PASS" and joint["candidate_values_withheld"] is True
    assert joint["laws"]
    for row in joint["laws"]:
        published = [key for key in row if key.startswith(("candidate", "covariance"))]
        assert published and all(row[key] == "[withheld]" for key in published)
        assert row["candidate_means"] == row["covariance"] == "[withheld]"
        assert row["directions"] and all(d["score_pairings"] == "[withheld]" for d in row["directions"])
    assert result.status == "INCOMPLETE" and result.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    assert [c["reason_codes"] for c in result.to_dict()["withheld_components"]] == [["TARGET_CHECK_INCOMPLETE"]] * 4


def test_a_withheld_refuted_matrix_child_still_fails_the_joint_check(tmp_path):
    """The joint check reads the ORIGINAL (withheld) child candidates: a wrong
    override is refuted independently, and the refutation stays FAIL."""
    from test_matrix_pipeline import _laws, _spec

    from autoeif.ir import Mul
    from autoeif.matrix_pipeline import run_matrix

    law = _laws()[0]
    good = run_matrix(_spec(), laws=(law,), artifact_dir=tmp_path / "good")
    wrong = Mul((Const(F(-1)), good.components[0].candidate_node))
    bad = run_matrix(_spec(), laws=(law,), artifact_dir=tmp_path / "bad",
                     candidate_overrides=(wrong, None, None, None))
    assert bad.components[0].candidate_withheld["reason_codes"] == ["NUMERICAL_FAIL"]
    assert bad.components[0].verdict == V.NUMERICAL_VERIFICATION_FAILED
    assert bad.joint_numerical_verification["status"] == "FAIL"
    assert bad.status == "FAIL"
