"""E05/E07 -- scoped continuous nonregularity.

E05's threshold obstruction needs positive affected (tail) mass, and
zero affected mass is a required regular control; E07's continuous point
evaluation differs from an interval average or a discrete dose. The statement
is about the TARGET in the DECLARED model, from an admissible bounded-score
family along which the derivative is unbounded (no L² representer), bound to
the target and the model -- never to a Dirac atom in a candidate.

Audited properties: a Dirac removed or smoothed in a wrong candidate leaves
the refusal unchanged; zero tail mass is regular and withheld; discrete and
interval-averaged positive controls; a restricted or undeclared tangent
withholds; a failed evaluation, unrecognised syntax or a missing declaration is
never nonregularity; the record's bindings are checked; positive twins are not
recognised; the production rebuild must lower alpha-equal.
"""
from __future__ import annotations

import importlib
import tempfile

import pytest
import sympy as sp

from autoeif.dsl_report import (
    NONPARAMETRIC_JOINT,
    REGRESSION_VERSION_CONTINUOUS,
    RESTRICTED,
    DSLModelDeclaration,
    DSLScalarParameter,
    DSLSupportBound,
    DSLVariable,
)
from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.symbols import reset_registry

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)
E05 = "E05_lmtp_threshold_negative"
E07 = "E07_dose_response_point_negative"
OBS = (DSLVariable("Y", True), DSLVariable("A", True), DSLVariable("L", False))


def _model(**kw):
    base = dict(observation=OBS, description="nonparametric joint model",
                tangent=NONPARAMETRIC_JOINT, regression_version=REGRESSION_VERSION_CONTINUOUS,
                scalar_parameters=(DSLScalarParameter("c", "the level"),))
    base.update(kw)
    return DSLModelDeclaration(**base)


def _bundle(cid):
    reset_registry()
    return importlib.import_module(f"benchmarks.literature_eif.specs.{cid}").CASE.build()


def _assess(cid, model=None):
    from autoeif.nonregular_target import assess

    b = _bundle(cid)
    return assess(b.estimand, model=model if model is not None else b.model)


# ---------------------------------------------------------------------------
# the statement
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cid,sha", [(E07, "e604f797"), (E05, "87d74165")])
def test_the_declaration_leaves_the_target_untouched(cid, sha):
    """The case's lowered target has its pinned alpha hash (the nonregularity declaration does not change the
    target), and the bundle's declaration is the typed transcription."""
    from autoeif._pipeline.compiler import lower
    from autoeif.exceptional_law import _alpha_sha

    b = _bundle(cid)
    assert _alpha_sha(lower(b.estimand.expr)).startswith(sha)
    m = b.model
    assert m.tangent == NONPARAMETRIC_JOINT and m.regression_version == "continuous"
    assert [q.name for q in m.scalar_parameters] == ["c"] and not m.supports
    reset_registry()


@pytest.mark.parametrize("cid,rows,psi", [
    (E07, [("1/4", "2/5"), ("1/16", "4/5")], "1/2"),
    (E05, [("1/4", "671/2800"), ("1/16", "37631/89600")], "5/16"),
])
def test_both_targets_are_established_by_two_agreeing_exact_readings(cid, rows, psi):
    ob = _assess(cid)
    assert ob is not None and ob.established and ob.claims_target_has_no_eif
    assert ob.certified is False
    got = [(r["h"], r["D_reading_moments"]) for r in ob.witness["rows"]]
    assert got == rows
    assert all(r["D_reading_moments"] == r["D_reading_lowered_target"]
               for r in ob.witness["rows"])
    assert {r["psi_W"] for r in ob.witness["rows"]} == {psi}
    assert "on (0, 1/4]" in ob.witness["lower_bound"]
    assert ob.witness["evaluated_from"] == "the law and the lowered target; no candidate"
    reset_registry()


@pytest.mark.parametrize("cid", [E05, E07])
def test_derive_declines_before_differentiating_and_never_reads_a_candidate(cid, monkeypatch):
    """With the model, derive raises the same record assess gives -- even when
    the candidate machinery is replaced by one that would return a Dirac-free
    (or smoothed) formula: the statement is about the target. Without the model
    nothing changes."""
    import autoeif
    from autoeif.nonregular_target import NonregularTargetError

    expected = _assess(cid).to_dict()
    b = _bundle(cid)
    for replacement in (lambda e: sp.Integer(0),
                        lambda e: e.replace(sp.DiracDelta,
                                            lambda x, *r: sp.exp(-x ** 2) / sp.sqrt(sp.pi))):
        monkeypatch.setattr(autoeif, "_sift", replacement)
        with pytest.raises(NonregularTargetError) as err:
            autoeif.derive(b.estimand, model=b.model)
        assert err.value.obstruction.to_dict() == expected
    monkeypatch.undo()
    res = autoeif.derive(b.estimand)                       # no model: unchanged
    assert res.raw is not None
    assert getattr(res, "nonregularity_statement", None) is None
    reset_registry()


def test_zero_tail_mass_is_regular_and_the_point_evaluation_is_not():
    """With the declared support A <= c, E05's point evaluation carries no
    mass: the target is E[Y], regular, and the statement is withheld with the
    reason, its derivative bounded along the same scores. E07 under the same
    declaration is still refused (the discriminating half)."""
    m = _model(supports=(DSLSupportBound("A", "c"),))
    ob5 = _assess(E05, m)
    assert ob5 is not None and not ob5.established
    assert ob5.withheld_reason.startswith("COEFFICIENT_VANISHES")
    rows = ob5.controls["zero_tail_W0"]["rows"]
    assert [(r["h"], r["D"]) for r in rows] == [("1/4", "111/1400"), ("1/16", "1791/44800")]
    assert sp.Rational(rows[1]["D"]) < sp.Rational(rows[0]["D"])        # -> 0
    ob7 = _assess(E07, m)
    assert ob7 is not None and ob7.established
    reset_registry()


@pytest.mark.parametrize("kw,start", [
    ({"tangent": RESTRICTED}, "UNDECIDED"),
    ({"tangent": None}, "UNDECIDED"),
    ({"regression_version": None}, "Non-identification only"),
    ({"supports": (DSLSupportBound("Y", "c"),)}, "UNSUPPORTED"),
])
def test_declaration_gaps_withhold_with_their_reason(kw, start):
    """A restricted or undeclared tangent, an undeclared regression
    version (non-identification is not nonregularity), an unsupported support
    declaration: each withholds and is never a refusal."""
    for cid in (E05, E07):
        ob = _assess(cid, _model(**kw))
        assert ob is not None and not ob.established and not ob.claims_target_has_no_eif
        assert ob.withheld_reason.startswith(start), ob.withheld_reason
    reset_registry()


def test_an_undeclared_level_gives_no_statement():
    assert _assess(E07, _model(scalar_parameters=())) is None
    reset_registry()


@pytest.mark.parametrize("exc", [TimeoutError("budget"), ValueError("unevaluable atom")])
def test_a_failed_evaluation_is_not_nonregularity(exc, monkeypatch):
    """A witness that cannot be evaluated withholds; nothing passes on a
    time limit or a missing evaluator."""
    from autoeif import nonregular_target as nt

    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(nt, "_reading_two", boom)
    ob = _assess(E07)
    assert ob is not None and not ob.established
    assert "not nonregularity" in ob.withheld_reason
    reset_registry()


def _variant(kind):
    """E07's target with an extra term or a power: not one of the two shapes."""
    from autoeif import Estimand
    from autoeif.symbols import all_rvs

    b = _bundle(E07)
    expr = b.estimand.expr
    by_name = {r.name: r for r in all_rvs()}          # the registered coordinates
    if kind == "plus_mean":
        from autoeif.symbols import JOINT_DENSITY as f
        Y, A = by_name["Y"], by_name["A"]
        extra = sp.Integral(sp.Integral(Y * f(Y, A, 0), (Y, -sp.oo, sp.oo)), (A, -sp.oo, sp.oo))
        return Estimand(expr + extra), b.model
    return Estimand(expr ** 2), b.model


@pytest.mark.parametrize("kind", ["plus_mean", "squared"])
def test_unrecognised_syntax_is_not_nonregularity(kind):
    """theta(c) + E[Y]-like and theta(c)^2: no statement (never a refusal)."""
    from autoeif.nonregular_target import assess

    est, model = _variant(kind)
    ob = assess(est, model=model)
    assert ob is None or not ob.established
    reset_registry()


@pytest.mark.parametrize("cid,model_of", [
    ("E01_lmtp_single_time", None),
    ("E06_lmtp_shift_continuous", "delta"),
    ("E08_stochastic_dose_response", None),
])
def test_positive_twins_are_not_recognised(cid, model_of):
    """The discrete exposure (E01), the shift (E06) and the smoothed dose
    (E08) are not point evaluations: no statement, whatever is declared."""
    from autoeif.nonregular_target import assess
    from autoeif.symbols import all_rvs, is_continuous

    b = _bundle(cid)
    obs = tuple(DSLVariable(r.name, bool(is_continuous(r))) for r in all_rvs())
    params = (DSLScalarParameter(model_of, "the shift"),) if model_of else ()
    m = DSLModelDeclaration(observation=obs, description="nonparametric joint model",
                            tangent=NONPARAMETRIC_JOINT,
                            regression_version=REGRESSION_VERSION_CONTINUOUS,
                            scalar_parameters=params)
    assert assess(b.estimand, model=m) is None
    reset_registry()


def test_a_perturbed_target_is_not_the_recognised_shape():
    """Twice the point evaluation is not E07's target: the production
    rebuild must lower alpha-equal, so nothing is established."""
    from autoeif import Estimand
    from autoeif.nonregular_target import assess

    b = _bundle(E07)
    ob = assess(Estimand(2 * b.estimand.expr), model=b.model)
    assert ob is None or not ob.established
    reset_registry()


# ---------------------------------------------------------------------------
# the harness
# ---------------------------------------------------------------------------
def _row(cid):
    from pathlib import Path

    from benchmarks.literature_eif.harness.paths import MANIFEST
    from benchmarks.literature_eif.harness.schema import Manifest

    return Manifest.load(Path(MANIFEST)).by_id(cid)


@pytest.mark.parametrize("cid", [E05, E07])
def test_the_harness_scores_both_rows_as_correct_refusals(cid):
    from benchmarks.literature_eif.harness.paths import REPO_ROOT
    from benchmarks.literature_eif.harness.runner import run_case

    res = run_case(_row(cid), REPO_ROOT, with_profile=False)
    assert res.severity.value == "PASS_CORRECT_REFUSAL", (res.severity, res.notes)
    t = res.adjudication["target_obstruction"]
    assert t["kind"] == "POINT_EVALUATION_NO_L2_GRADIENT"
    assert t["bound_to_run_target"] and t["bound_to_declared_model"] and not t["certified"]
    reset_registry()


@pytest.mark.parametrize("mutate", ["other_target", "other_model", "certified", "withheld",
                                    "kind", "no_claim"])
def test_a_mutated_record_never_passes(mutate):
    """Every binding is load-bearing: a record for another lowering or
    another declaration, a 'certified' or withheld record, a wrong kind or no
    claim -- none passes REFUSE_NOT_PATHWISE_DIFFERENTIABLE; and the new kind
    never passes REFUSE_OUTSIDE_MODEL_COVERAGE."""
    from benchmarks.literature_eif.harness.runner import _score_negative
    from benchmarks.literature_eif.harness.status import ExpectedBehavior

    rec = _assess(E07).to_dict()
    rec.update(bound_to_run_target=True, bound_to_declared_model=True)
    good = {"refused": True, "error": "", "target_obstruction": dict(rec)}
    row = _row(E07)
    assert _score_negative(row, good)[0].value == "PASS_CORRECT_REFUSAL"
    bad = dict(rec)
    if mutate == "other_target":
        bad["bound_to_run_target"] = False
    elif mutate == "other_model":
        bad["bound_to_declared_model"] = False
    elif mutate == "certified":
        bad["certified"] = True
    elif mutate == "withheld":
        bad["established"] = False
    elif mutate == "kind":
        bad["kind"] = "SINGULAR_TERM"
    else:
        bad["claims_target_has_no_eif"] = False
    assert _score_negative(row, {**good, "target_obstruction": bad})[0].value != \
        "PASS_CORRECT_REFUSAL"
    import dataclasses
    other = dataclasses.replace(row, expected_behavior=ExpectedBehavior.REFUSE_OUTSIDE_MODEL_COVERAGE)
    assert _score_negative(other, good)[0].value != "PASS_CORRECT_REFUSAL"
    reset_registry()


# ---------------------------------------------------------------------------
# regular controls
# ---------------------------------------------------------------------------
def _interval_target():
    """E07 with the point evaluation replaced by a FIXED Lebesgue window average
    over [c - 1/2, c + 1/2]: a smooth, regular functional."""
    from autoeif import RV, Estimand
    from autoeif.symbols import JOINT_DENSITY

    reset_registry()
    Y, A = RV("Y", continuous=True), RV("A", continuous=True)
    RV("L", continuous=False)
    Yv, Av = Y.symbol(), A.symbol()
    f, c = JOINT_DENSITY, sp.Symbol("c", real=True)
    Yp, Ap = sp.Symbol("Yprime", real=True), sp.Symbol("Aprime", real=True)

    def f_al(a, lv):
        return sp.Integral(f(Yp, a, lv), (Yp, -sp.oo, sp.oo))

    def mu(a, lv):
        return sp.Integral(Yv * f(Yv, a, lv), (Yv, -sp.oo, sp.oo)) / f_al(a, lv)
    w = sp.Heaviside(Av - c + sp.Rational(1, 2)) - sp.Heaviside(Av - c - sp.Rational(1, 2))
    expr = sum(sp.Integral(mu(Av, lv) * w, (Av, -sp.oo, sp.oo))
               * sp.Integral(f_al(Ap, lv), (Ap, -sp.oo, sp.oo)) for lv in (0, 1))
    return Estimand(expr), c


def test_the_interval_average_is_regular_and_exactly_represented():
    """The window average is not recognised, and along the SAME scores its
    derivative is the bounded 16 sqrt(h)/75 = E[phi_I s_h] with phi_I = w/g (Y - m)
    + int w m - theta_I: the exact layer evaluates the lowered target itself."""
    from autoeif._pipeline.compiler import lower
    from autoeif.nonregular_target import _reading_two, assess

    est, c = _interval_target()
    assert assess(est, model=_model()) is None
    lowered = lower(est.expr)
    t = sp.Symbol("t_witness", real=True)
    for h, want in ((sp.Rational(1, 4), sp.Rational(8, 75)), (sp.Rational(1, 16), sp.Rational(4, 75))):
        poly = _reading_two(lowered, (0, 1, 2), [0, 1], c, h, zero_tail=False)
        assert poly.degree() <= 1 and poly.coeff_monomial(t) == want
        # E[phi_I s_h] = sigma^2 int w(a) b_h(a) da = (1/5) sqrt(h) (16/15)
        assert want == sp.Rational(1, 5) * sp.sqrt(h) * sp.Rational(16, 15)
    reset_registry()


def _d10(policy):
    return {"estimand": {"kind": "modified_treatment_policy_mean", "outcome": "Y",
                         "treatment": "A", "covariate": "L", "levels": [0, 1, 2],
                         "covariate_levels": [0, 1], "policy": policy},
            "model": {"kind": "nonparametric", "observation": ["Y", "A", "L"]}}


CONSTANT = [[0, 1], [1, 1], [2, 1]]          # the discrete dose: everyone at level 1
CAPPED = [[0, 0], [1, 1], [2, 1]]            # the discrete threshold min(a, 1)


def _spec10(d):
    from autoeif.spec import ProblemSpec

    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _run10(d):
    from autoeif.pipeline import run

    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec10(d), artifact_dir=tmp, skip_formal=True)


def test_the_discrete_dose_is_not_recognised_and_passes_numerically():
    """A discrete exposure has no continuum to evaluate at: E07's builder
    with A discrete gives no statement; the constant and capped policies pass
    the exact layer through the modified-treatment-policy route's typed kind."""
    from autoeif.nonregular_target import assess

    est = _bundle(E07).estimand
    reset_registry()
    from autoeif import RV
    RV("Y", continuous=True)
    RV("A", continuous=False)
    RV("L", continuous=False)
    disc = DSLModelDeclaration(observation=(DSLVariable("Y", True), DSLVariable("A", False),
                                            DSLVariable("L", False)),
                               description="nonparametric joint model",
                               tangent=NONPARAMETRIC_JOINT,
                               regression_version=REGRESSION_VERSION_CONTINUOUS,
                               scalar_parameters=(DSLScalarParameter("c", "the level"),))
    assert assess(est, model=disc) is None
    for policy in (CONSTANT, CAPPED):
        r = _run10(_d10(policy))
        assert r.numerical.status == "PASS", r.numerical.to_dict()
    reset_registry()


def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=3000,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


@lean_available
@pytest.mark.parametrize("policy", [CONSTANT, CAPPED], ids=["constant_dose", "capped_min_a_1"])
def test_the_discrete_controls_reach_a_bound_certificate(policy, tmp_path):
    """The discrete counterparts of E07 and E05 are regular and BOUND
    through the modified-treatment-policy route's existing Lean route."""
    s = _spec10(_d10(policy))
    art = R.ModifiedTreatmentPolicyMeanRoute().generate(s, _run10(_d10(policy)).candidate_node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
def test_another_policys_candidate_fails_the_constant_dose_proof(tmp_path):
    s = _spec10(_d10(CONSTANT))
    wrong = _run10(_d10(CAPPED)).candidate_node
    res = _check(R.ModifiedTreatmentPolicyMeanRoute().generate(s, wrong), tmp_path, "w.lean")
    assert res.status == "PROOF_FAILED", res.to_dict()


@lean_available
def test_a_tampered_derivative_binding_is_refused(tmp_path):
    from autoeif.formal import mtp_codegen as mc

    s = _spec10(_d10(CONSTANT))
    art = R.ModifiedTreatmentPolicyMeanRoute().generate(s, _run10(_d10(CONSTANT)).candidate_node)
    b = list(art.candidate_binding)
    b[1] = mc.deriv_binding(s, scale="2")
    res = _check(art, tmp_path, "t.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()
