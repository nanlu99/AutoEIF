"""E06 -- the continuous shifted-policy mean.

Díaz, Williams, Hoffman & Schenck (2023), Theorem 2 case (ii) at τ = 1:
``θ = E[m(A + δ, L)] = ∫∫ m(a, l) f(a − δ, l) da dν(l)`` for a continuous treatment
translated by δ, and ``φ = r(A, L)(Y − m(A, L)) + m(A + δ, L) − θ`` with
``r = f(a − δ, l)/f(a, l)``.

Item by item:

* actual continuous laws -- the whole-line layer (logistic, Cauchy, Laplace and
  one-sided exponential exposures that depend on the covariate), never a finite
  grid: the discrete layer declares itself inapplicable;
* δ = 0 reduction -- the derivation returns ``Y − E[Y]``, the numerics pass, the
  kernel binds it through ``zero_shift_candidate_ae_eq``;
* positive and negative shifts, symbolic and rational;
* support/overlap failures -- a law that violates domination at the tested δ
  (Gaussian, bounded support, the exponential law for δ < 0) is SKIPPED with the
  reason, and θ is shown not to be identified on a bounded support;
* wrong shift direction, dropped ratio, omitted centring -- refuted numerically
  and rejected by the kernel as proofs, beside a verified control;
* the nonvacuity witness -- compiled, and checked byte for byte to instantiate
  the very ``ShiftLaw`` the certificate quantifies over.
"""
from __future__ import annotations

import dataclasses
import json
import re
import tempfile
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from autoeif.formal import routes as R
from autoeif.formal import shifted_policy_codegen as spc
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import (
    Add,
    CondExp,
    Const,
    EventCondExp,
    IRNode,
    ModifiedMeasureIntegral,
    Mul,
    Nuisance,
    Obs,
    ScalarParam,
    serialize,
)
from autoeif.numeric_shift import (
    Cauchy,
    Gaussian,
    Logistic,
    OutcomeModel,
    ShiftLaw,
    Uniform,
    default_shift_laws,
    psi_shift,
    verify_shift_continuous,
)
from autoeif.pipeline import Verdict
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]
PROOFS = REPO / "lean" / "proofs"

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _d(delta="delta", names=("Y", "A", "L"), observation=None):
    y, a, lv = names
    return {"estimand": {"kind": "shifted_policy_mean", "outcome": y, "treatment": a,
                         "covariate": lv, "delta": delta},
            "model": {"kind": "nonparametric",
                      "observation": list(observation or names)}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


@lru_cache(maxsize=None)
def _run_json(dj):
    from autoeif.pipeline import run

    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(json.loads(dj)), artifact_dir=tmp, skip_formal=True)


def _run(d):
    return _run_json(json.dumps(d, sort_keys=True))


def _remap(node, fn):
    new = fn(node)
    if new is not node:
        return new
    kw = {}
    for f in dataclasses.fields(node):
        v = getattr(node, f.name)
        if isinstance(v, IRNode):
            kw[f.name] = _remap(v, fn)
        elif isinstance(v, tuple):
            kw[f.name] = tuple(_remap(x, fn) if isinstance(x, IRNode) else x for x in v)
        else:
            kw[f.name] = v
    return type(node)(**kw)


def _mutant(node, which):
    """One named object broken: the ratio's direction, the ratio itself, or θ."""
    shifted = (lambda n: isinstance(n, Nuisance) and n.name == "f_A_L"
               and n.args[0] != Obs("A"))
    if which == "wrong_direction":
        return _remap(node, lambda n: Nuisance(
            "f_A_L", (Add((Obs("A"), ScalarParam("delta"))), Obs("L"))) if shifted(n) else n)
    if which == "dropped_ratio":
        return _remap(node, lambda n: Nuisance("f_A_L", (Obs("A"), Obs("L")))
                      if shifted(n) else n)
    if which == "omitted_centring":
        return _remap(node, lambda n: Const(Fraction(0))
                      if isinstance(n, ModifiedMeasureIntegral) else n)
    raise ValueError(which)


MUTANTS = ("wrong_direction", "dropped_ratio", "omitted_centring")


# ---------------------------------------------------------------------------
# the typed input
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d,match", [
    (_d(names=("Y", "A", "A")), "distinct"),
    (_d(delta="A"), "names a coordinate"),
    (_d(observation=("Y", "A", "L", "W")), "observes exactly"),
])
def test_the_typed_input_is_validated(d, match):
    with pytest.raises(SpecError, match=match):
        _spec(d)


@pytest.mark.parametrize("delta", ["delta", "1/2", "-1", 0])
def test_a_shift_of_either_sign_or_none_is_accepted(delta):
    s = _spec(_d(delta))
    assert s.shift_parameter() == (None if delta == 0 else "delta")
    assert any("STRENGTHENING" in a for a in s.estimand.assumptions())


#: Restricted models: A | L KNOWN, and a score span.
_RESTRICTED = {
    "factorized_known_propensity": {
        "kind": "factorized", "observation": ["Y", "A", "L"],
        "factors": [{"of": "L", "status": "unrestricted"},
                    {"of": "A", "given": ["L"], "status": "known"},
                    {"of": "Y", "given": ["A", "L"], "status": "unrestricted"}]},
    "score_span": {"kind": "score_span", "observation": ["Y", "A", "L"],
                   "generator": {"of": "A"}},
}


@pytest.mark.parametrize("model", sorted(_RESTRICTED))
def test_a_restricted_model_is_refused_with_the_reason(model):
    """The whole-line falsifier perturbs along every direction and membership
    is evaluated on no law, so a restricted model would reach
    NUMERICALLY_VERIFIED_ONLY for a non-EIF. It is refused with the reason."""
    with pytest.raises(SpecError) as exc:
        _spec(dict(_d("1/2"), model=_RESTRICTED[model]))
    text = str(exc.value)
    assert "accepts only the 'nonparametric' model" in text, text
    assert "Díaz" in text and "membership" in text and "falsifier" in text
    assert "refused rather than checked along directions that leave it" in text


@pytest.mark.parametrize("model", sorted(_RESTRICTED))
def test_membership_evaluated_on_no_law_is_not_checked(model):
    """θ is not identified on the finite laws the membership check uses (the
    shift moves mass off their support), so every law is skipped and the result
    must not read IN_TANGENT after zero checks. Built without validate(), the
    check says NOT_CHECKED with the reason, and the route declines."""
    from autoeif.tangent_verify import verify_tangent

    s = ProblemSpec.from_dict(dict(_d("1/2"), model=_RESTRICTED[model]))
    node = _run(_d("1/2")).candidate_node
    t = verify_tangent(s, node, params={"delta": Fraction(1, 2)})
    assert not t.is_full
    assert t.membership == "NOT_CHECKED", t.to_dict()
    assert sum("could not be evaluated there" in w for w in t.warnings) == len(t.laws) > 0
    assert any("not checked on any law" in w for w in t.warnings), t.warnings
    route = R.ShiftedPolicyMeanRoute()
    assert not route.applies(s, node)
    assert route.why_not(s, node) == "the model's tangent space is not the full L²₀(P)"


# ---------------------------------------------------------------------------
# the derivation, and δ = 0
# ---------------------------------------------------------------------------
def test_the_derivation_returns_the_e06_single_fraction():
    ir = _run(_d()).candidate_ir
    assert ir.count("(intQ (draw (law f_A_L (coord A Lebesgue (shift (param delta))) "
                    "(coord L counting)))") == 1
    assert "(E|event ((A (+ (obs A) (param delta)))) (L) (obs Y))" in ir
    assert "(nuisance f_A_L (+ (* (const -1/1) (param delta)) (obs A)) (obs L))" in ir


def test_at_zero_shift_the_candidate_is_y_minus_its_mean():
    """δ = 0: no shift, θ = E[Y], and the derivation's own candidate is Y − E[Y]."""
    r = _run(_d(0))
    assert r.candidate_ir == "(+ (* (E (obs Y)) (const -1/1)) (obs Y))"
    assert r.numerical_continuous.status == "PASS", r.numerical_continuous.to_dict()


# ---------------------------------------------------------------------------
# the whole-line numerical layer
# ---------------------------------------------------------------------------
def test_a_finite_law_is_declared_inapplicable_not_passed():
    num = _run(_d()).numerical
    assert num.status == "UNSUPPORTED"
    assert "moves mass off its own support" in num.reason


@pytest.mark.parametrize("delta", ["delta", "1/2", "-1"])
def test_the_typed_candidate_passes_on_whole_line_laws(delta):
    c = _run(_d(delta)).numerical_continuous
    assert c.status == "PASS", c.to_dict()
    assert c.converged and c.n_invalid_paths == 0
    assert c.max_mean_zero_error < 1e-10 and c.max_quadrature_drift < 1e-10
    assert c.n_directions >= 36


def test_a_negative_shift_skips_the_one_sided_law_with_the_reason():
    c = _run(_d("-1")).numerical_continuous
    skipped = [w for w in c.warnings if "exponential/one-sided" in w]
    assert skipped and "violates the domination hypothesis" in skipped[0]
    assert "exponential_violates_domination_of_neg" in skipped[0]


_NAMES_THE_CANDIDATE = ("the candidate reads a value outside the treatment's support at a "
                        "law satisfying the hypotheses; the EIF reads only identified "
                        "quantities there")


def test_a_read_outside_the_support_by_the_candidate_is_a_fail(monkeypatch):
    """``LawOutsideDomain`` while evaluating the CANDIDATE, at a law that has passed the
    domination check, is the candidate's defect -- the EIF reads only identified
    quantities there -- so it is a FAIL whose reason names the candidate, whether at
    one law or at every law."""
    import autoeif.numeric_shift as ns
    from autoeif.numeric_continuous import LawOutsideDomain

    # Build the candidate BEFORE patching: `_run` is cached per process, so when this
    # test is the first to need the default run in an xdist worker the pipeline's own
    # shifted-policy check would otherwise run under the injected error and withhold
    # the candidate (order dependent, not load dependent).
    node = _run(_d()).candidate_node
    real, seen = ns._evaluate, []

    def first_law_outside(candidate, law, *args, **kwargs):
        if not seen or seen[0] == law.label:
            seen.append(law.label)
            raise LawOutsideDomain("read outside the support (injected)")
        return real(candidate, law, *args, **kwargs)

    monkeypatch.setattr(ns, "_evaluate", first_law_outside)
    c = verify_shift_continuous(_spec(_d()), node)
    assert c.status == "FAIL", c.to_dict()
    # only the first law failed -- once per tested δ -- and the reason names the candidate
    assert c.failures and all(seen[0] in f and _NAMES_THE_CANDIDATE in f
                              and "(read outside the support (injected))" in f
                              for f in c.failures), c.failures
    assert not any("skipped: read outside" in w for w in c.warnings), c.warnings

    def always_outside(*args, **kwargs):
        raise LawOutsideDomain("read outside the support (injected)")

    monkeypatch.setattr(ns, "_evaluate", always_outside)
    c = verify_shift_continuous(_spec(_d()), node)
    assert c.status == "FAIL", c.to_dict()
    assert c.failures and all(_NAMES_THE_CANDIDATE in f for f in c.failures), c.failures
    assert "no law satisfied" not in c.reason


def test_a_candidate_reading_off_the_support_fails_on_the_one_sided_law():
    """At δ = 1/2 the one-sided exponential law satisfies domination (a shift
    into its tail). φ + 1/10 E[Y | A = A* − 1, L] reads the regression below that
    law's support: it must not be skipped with the run reading 'no law satisfied
    the domination hypothesis'. It is a FAIL that names the candidate; the
    correct candidate PASSes on the same law."""
    s = _spec(_d("1/2"))
    node = _run(_d("1/2")).candidate_node
    expo = [law for law in default_shift_laws(s) if law.label == "exponential/one-sided"]
    assert len(expo) == 1
    ev = EventCondExp(Obs("Y"), (("A", Add((Obs("A"), Const(Fraction(-1))))),), ("L",))
    c = verify_shift_continuous(s, Add((node, Mul((Const(Fraction(1, 10)), ev)))), laws=expo)
    assert c.status == "FAIL", c.to_dict()
    assert len(c.failures) == 1 and _NAMES_THE_CANDIDATE in c.failures[0], c.failures
    assert "no law satisfied" not in c.reason
    assert verify_shift_continuous(s, node, laws=expo).status == "PASS"


@pytest.mark.parametrize("steps", [(1e-2,), ()], ids=["one_step", "no_step"])
def test_a_step_sequence_too_short_to_classify_is_refused(steps):
    """One step cannot tell a falling truncation error from a plateau, so a
    sequence of fewer than two steps is refused rather than failing the CORRECT
    candidate."""
    with pytest.raises(ValueError, match="at least 2 step sizes are needed"):
        verify_shift_continuous(_spec(_d()), _run(_d()).candidate_node, steps=steps)


def test_a_later_unsupported_node_never_overwrites_a_refutations_reason(monkeypatch):
    """(The same pattern as numeric_dose): after a FAIL at the first law, a
    ContinuousVerifierError at the second keeps the status FAIL and must not
    overwrite the reason. The refutation keeps its account; the later error is a
    warning."""
    import autoeif.numeric_shift as ns
    from autoeif.numeric_continuous import ContinuousResult, ContinuousVerifierError

    # Build the candidate BEFORE patching: `_run` is cached per process, so when this
    # test is the first to need the delta = 1/2 run in an xdist worker the pipeline's
    # own shifted-policy check would otherwise run under the injected error and
    # withhold the candidate (order dependent, not load dependent).
    base_node = _run(_d("1/2")).candidate_node
    real, seen = ns._evaluate, []

    def second_law_unsupported(candidate, law, *args, **kwargs):
        if law.label not in seen:
            seen.append(law.label)
        if len(seen) >= 2:
            raise ContinuousVerifierError("no ground truth for nuisance 'g' (injected)")
        return real(candidate, law, *args, **kwargs)

    monkeypatch.setattr(ns, "_evaluate", second_law_unsupported)
    scaled = Mul((Const(Fraction(1001, 1000)), base_node))
    c = verify_shift_continuous(_spec(_d("1/2")), scaled)
    assert c.status == "FAIL", c.to_dict()
    assert "injected" not in c.reason
    assert any(w.startswith("(the status stays FAIL)") and "injected" in w
               for w in c.warnings), c.warnings
    # The δ = 0 binding error cannot overwrite an earlier refutation's account either.
    r = ContinuousResult(status="FAIL")
    ns._worsen(r, "NUMERICAL_ERROR", "δ = 0 has no shift parameter to bind")
    assert (r.status, r.reason) == ("FAIL", "")


@pytest.mark.parametrize("which", MUTANTS)
def test_each_mutant_is_refuted_numerically(which):
    s = _spec(_d())
    c = verify_shift_continuous(s, _mutant(_run(_d()).candidate_node, which))
    assert c.status == "FAIL", c.to_dict()


def test_the_wrong_direction_is_caught_by_the_derivative_not_the_mean():
    """Re-weighting a centred residual by ANY ratio keeps the mean at zero; only
    the pathwise derivative sees that the shift goes the wrong way."""
    s = _spec(_d())
    c = verify_shift_continuous(s, _mutant(_run(_d()).candidate_node, "wrong_direction"))
    assert c.max_mean_zero_error < 1e-10 and c.max_derivative_error > 1e-2


def _out():
    return OutcomeModel(mu=lambda a, lv: np.tanh(a) + 0.3 + 0.2 * lv,
                        sigma=lambda a, lv: 0.7 + 0.0 * a)


@pytest.mark.parametrize("family,proof", [
    (Gaussian((0.0, 0.5), (1.0, 1.0)), "gaussian_violates_domination"),
    (Uniform((0.0, 0.0), (1.0, 1.0)), "uniform_violates_domination"),
])
def test_a_law_without_domination_is_neither_evidence_nor_counterexample(family, proof):
    law = ShiftLaw("no-domination", (0.0, 1.0), (0.5, 0.5), family, _out())
    c = verify_shift_continuous(_spec(_d()), _run(_d()).candidate_node, laws=[law])
    assert c.status == "UNSUPPORTED", c.to_dict()
    assert any(proof in w for w in c.warnings), c.warnings


def test_on_a_bounded_support_theta_is_not_identified():
    """Two regressions that agree on the support of A give different θ: the shift
    reads m outside it. Under domination this cannot happen (regShift_version_free)."""
    fam = Uniform((0.0, 0.0), (1.0, 1.0))
    base = ShiftLaw("u", (0.0, 1.0), (0.5, 0.5), fam, _out())
    other = ShiftLaw("u'", (0.0, 1.0), (0.5, 0.5), fam, OutcomeModel(
        mu=lambda a, lv: np.tanh(a) + 0.3 + 0.2 * lv + np.where(a > 1.0, 5.0, 0.0),
        sigma=lambda a, lv: 0.7 + 0.0 * a))
    from autoeif.numeric_continuous import LawOutsideDomain

    with pytest.raises(LawOutsideDomain):
        psi_shift(base, 0.5)
    # Read naively from the closed forms, the two versions disagree.
    a = np.linspace(0.0, 1.0, 2001)
    naive = [float(np.mean(law.outcome.mu(a + 0.5, 0.0))) for law in (base, other)]
    assert abs(naive[0] - naive[1]) > 1.0


def test_a_wrong_domination_constant_is_caught():
    class Understated(Logistic):
        def domination(self, delta):
            return (1.0, "understated")
    law = ShiftLaw("liar", (0.0, 1.0), (0.5, 0.5), Understated((0.0, 0.5), (1.0, 1.0)),
                   _out())
    c = verify_shift_continuous(_spec(_d()), _run(_d()).candidate_node, laws=[law])
    assert c.status == "NUMERICAL_ERROR"
    assert any("stated domination constant is wrong" in f for f in c.failures)


def test_heavy_tails_and_kinks_integrate_to_one():
    for law in default_shift_laws(_spec(_d())):
        for delta in (0.5, 1.0):
            assert abs(law.mass(delta) - 1.0) < 1e-12, law.label
    law = ShiftLaw("cauchy", (0.0, 1.0), (0.5, 0.5), Cauchy((0.0, 0.0), (1.0, 2.0)), _out())
    assert abs(law.mass(-1.0) - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def _e06():
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import E06_lmtp_shift_continuous as e06

    reset_registry()
    return e06._build()


def test_e06_lifts_with_its_roles_and_its_own_delta():
    from autoeif.lift import lift_dsl_estimand

    lift = lift_dsl_estimand(_e06().estimand)
    assert lift.kind == "shifted_policy_mean"
    assert lift.spec_dict["estimand"] == {"kind": "shifted_policy_mean", "outcome": "Y",
                                          "treatment": "A", "covariate": "L",
                                          "delta": "delta"}


def _variant(arg):
    """E06's functional with the treatment slot of the shifted density replaced."""
    from autoeif import RV, Estimand
    from autoeif.symbols import JOINT_DENSITY, reset_registry

    reset_registry()
    Y, A, L = RV("Y", continuous=True), RV("A", continuous=True), RV("L", continuous=False)
    Yv, Av, Lv = Y.symbol(), A.symbol(), L.symbol()
    yp = sp.Symbol("Yprime", real=True)
    delta = sp.Symbol("delta", positive=True)

    def f_al(a):
        return sp.Integral(JOINT_DENSITY(yp, a, Lv), (yp, -sp.oo, sp.oo))

    def m(a):
        return sp.Integral(Yv * JOINT_DENSITY(Yv, a, Lv), (Yv, -sp.oo, sp.oo)) / f_al(a)
    shifted = arg(Av, Lv, delta)
    return Estimand(sp.Integral(sp.Integral(m(Av) * f_al(shifted), (Av, -sp.oo, sp.oo)),
                                (Lv, -sp.oo, sp.oo)))


@pytest.mark.parametrize("arg,why", [
    (lambda a, lv, d: 2 * a - d, "not a translation"),
    (lambda a, lv, d: a - d * lv, "not a translation"),
    (lambda a, lv, d: sp.Min(a, d), "not a translation"),
])
def test_a_policy_that_is_not_a_translation_is_not_lifted(arg, why):
    from autoeif.lift import LiftRefused, lift_dsl_estimand

    with pytest.raises(LiftRefused, match=why):
        lift_dsl_estimand(_variant(arg))


def test_the_production_builder_is_e06s_functional():
    from autoeif.lift import lift_dsl_estimand

    lift = lift_dsl_estimand(_variant(lambda a, lv, d: a - d))
    assert lift.kind == "shifted_policy_mean"


@pytest.mark.parametrize("case", ["E05_lmtp_shift_cap", "E07_dose_response_point",
                                  "E08_stochastic_dose_response"])
def test_the_neighbouring_cases_are_not_lifted_as_a_translation(case):
    import importlib

    from autoeif.lift import LiftRefused, lift_dsl_estimand
    from autoeif.symbols import reset_registry

    mods = {p.stem: p for p in (REPO / "benchmarks" / "literature_eif" / "specs").glob("E0*.py")}
    name = next(k for k in mods if k.startswith(case.split("_")[0]))
    mod = importlib.import_module(f"benchmarks.literature_eif.specs.{name}")
    reset_registry()
    bundle = mod.CASE.build()
    try:
        lift = lift_dsl_estimand(bundle.estimand)
    except LiftRefused:
        return
    assert lift.kind != "shifted_policy_mean", lift


def test_e06s_derivation_aligns_with_the_typed_candidate():
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive

    b = _e06()
    lift = lift_dsl_estimand(b.estimand)
    res = _derive(b.estimand, nuisances=None)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    align = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert align["aligned"], align


# ---------------------------------------------------------------------------
# the route and its text, without Lean
# ---------------------------------------------------------------------------
def test_the_statement_assumes_no_sign_and_names_domination_as_a_strengthening():
    s = _spec(_d())
    art = R.ShiftedPolicyMeanRoute().generate(s, _run(_d()).candidate_node)
    D = spc.names(s)["D"]                     # δ as spelled in Lean
    assert D == "obs_delta"
    assert f"0 < {D}" not in art.expected_type and f"({D} : ℝ)" in art.expected_type
    dom = [a for a in art.assumptions if a.startswith("[domination]")]
    assert dom and "STRENGTHENS" in dom[0] and "Assumption 1" in dom[0]


def test_the_representer_is_built_from_the_estimand_not_the_candidate():
    s = _spec(_d())
    node = _run(_d()).candidate_node
    good = R.ShiftedPolicyMeanRoute().generate(s, node)
    bad = R.ShiftedPolicyMeanRoute().generate(s, _mutant(node, "dropped_ratio"))
    assert good.candidate_binding[2] == bad.candidate_binding[2]       # hRepr
    assert good.candidate_binding[0] != bad.candidate_binding[0]       # candidate


def test_the_binding_coefficient_is_the_field_identity_multiple():
    s = _spec(_d())
    q = spc.binding_coefficient(s, _run(_d()).candidate_node)
    shifted = "(m ((obs_A ω) + (obs_delta)) (obs_L ω))"      # m(A + δ, L), as spelled
    assert shifted in R.ShiftedPolicyMeanRoute().generate(
        s, _run(_d()).candidate_node).candidate_binding[2]
    assert q is not None and "target" in q and shifted not in q
    for which in ("wrong_direction", "dropped_ratio"):
        assert spc.binding_coefficient(s, _mutant(_run(_d()).candidate_node, which)) is None


def test_names_that_would_share_one_lean_identifier_are_declined(monkeypatch):
    """Every user name is spelled obs_<name>, so m and obs_m are
    obs_m and obs_obs_m: distinct. Two spellings meet only through a reservation that
    itself starts with obs_ -- that genuine collision is still declined."""
    from autoeif.formal.lean_names import Reservations

    node = _run(_d()).candidate_node    # before patching: `_run` is cached per process
    s = _spec(_d(names=("Y", "A", "obs_m")))
    assert spc.name_clash(s) is None
    twin = _spec(_d(names=("m", "obs_m", "L")))
    assert spc.name_clash(twin) is None
    assert (spc.names(twin)["lean"]["y"], spc.names(twin)["lean"]["a"]) == ("obs_m",
                                                                          "obs_obs_m")
    monkeypatch.setattr(spc, "_NAMES", Reservations(
        spc._placeholder_text, spc._PLACEHOLDERS.values(), extra=spc._RESERVED | {"obs_m"}))
    assert "both render" in spc.name_clash(twin)
    assert not R.ShiftedPolicyMeanRoute().applies(twin, node)


# ---------------------------------------------------------------------------
# the nonvacuity witness
# ---------------------------------------------------------------------------
_ANCHOR = "import Mathlib.MeasureTheory.Measure.Lebesgue.Basic\n"


def test_the_witness_includes_the_prelude_byte_for_byte():
    """The witness instantiates the very ShiftLaw the certificate quantifies over:
    the prelude, verbatim, with one extra import, then the witness."""
    prelude = (PROOFS / "ShiftedPolicyMean.lean").read_text(encoding="utf-8")
    witness = (PROOFS / "ShiftedPolicyMeanWitness.lean").read_text(encoding="utf-8")
    header, body = witness.split("\n", 1)
    assert header.startswith("-- ShiftedPolicyMean.lean VERBATIM")
    expected = prelude.replace(
        _ANCHOR, _ANCHOR + "import Mathlib.Probability.Distributions.Cauchy\n", 1)
    assert body.startswith(expected)


def test_the_witness_proves_satisfiability_and_the_audit_mutations():
    tail = (PROOFS / "ShiftedPolicyMeanWitness.lean").read_text(
        encoding="utf-8").split("end AutoEIF.ShiftedPolicyMean", 1)[1]
    for name in ("witness_shiftLaw", "hypotheses_satisfiable", "mObs_strictly_intermediate",
                 "ratioW_not_ae_const", "candidateW_not_ae_zero", "wrong_direction_fails",
                 "dropped_ratio_fails", "omitted_centering_fails", "weight_pinned",
                 "gaussian_violates_domination", "uniform_violates_domination",
                 "exponential_dominated_of_nonneg", "exponential_violates_domination_of_neg"):
        assert f"theorem {name}" in tail, name
    body = tail.split("-/", 1)[1]
    for bad in ("sorry", "admit", "IsEfficientInfluenceFunction", "CandidateIF"):
        assert not re.search(rf"(?<![A-Za-z_]){bad}(?![A-Za-z_])", body), bad


# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------
def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=3000,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


@lean_available
@pytest.mark.parametrize("d", [_d(), _d("1/2"), _d("-1"), _d(0),
                               _d(names=("m", "T", "h"), observation=("h", "T", "m"))],
                         ids=["symbolic", "half", "minus_one", "zero", "renamed_reserved"])
def test_the_certificate_verifies_bound(d, tmp_path):
    s = _spec(d)
    art = R.ShiftedPolicyMeanRoute().generate(s, _run(d).candidate_node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", ("correct",) + MUTANTS)
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    s = _spec(_d())
    node = _run(_d()).candidate_node
    art = R.ShiftedPolicyMeanRoute().generate(s, node if which == "correct"
                                              else _mutant(node, which))
    res = _check(art, tmp_path, f"{which}.lean")
    if which == "correct":
        assert res.status == "VERIFIED" and res.candidate_bound and res.derivative_bound, \
            res.to_dict()
    else:
        assert res.status == "PROOF_FAILED", (which, res.to_dict())


@lean_available
@pytest.mark.parametrize("tamper", ["deriv", "hrepr"])
def test_a_tampered_binding_is_refused(tamper, tmp_path):
    s = _spec(_d())
    art = R.ShiftedPolicyMeanRoute().generate(s, _run(_d()).candidate_node)
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = b[1].replace("(_root_.innerSL ℝ", "(2 : ℝ) • (_root_.innerSL ℝ", 1)
    else:
        b[2] = b[2].replace("(m ((obs_A ω) + (obs_delta)) (obs_L ω))",
                            "(m (obs_A ω) (obs_L ω))", 1)
    assert tuple(b) != art.candidate_binding
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact, parse_axioms

    source = (PROOFS / "ShiftedPolicyMeanWitness.lean").read_text(encoding="utf-8")
    res = check_artifact(source, "AutoEIF.ShiftedPolicyMeanWitness.hypotheses_satisfiable",
                         tmp_path / "witness.lean", timeout=3000)
    assert res.status == "VERIFIED", f"{res.status} — {res.reason}\n{res.stderr}"
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in ("AutoEIF.ShiftedPolicyMeanWitness.witness_shiftLaw",
                "AutoEIF.ShiftedPolicyMeanWitness.audit_mutations_fail",
                "AutoEIF.ShiftedPolicyMeanWitness.gaussian_violates_domination"):
        axioms = parse_axioms(out, thm)
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (thm, axioms)


@lean_available
def test_e06_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import lift_dsl_estimand, run_lifted

    lift = lift_dsl_estimand(_e06().estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    assert pres.verdict == Verdict.FORMALLY_VERIFIED, (pres.verdict, pres.warnings)
    assert pres.numerical_continuous.status == "PASS"
    assert serialize(pres.candidate_node) == _run(_d()).candidate_ir


# ---------------------------------------------------------------------------
# no PASS without evidence; large shifts
# ---------------------------------------------------------------------------
def _perturbed(node, eps):
    """``φ + ε (Y − m(A, L))``: still mean zero, NOT the EIF for ε ≠ 0."""
    resid = Add((Obs("Y"), Mul((Const(Fraction(-1)), CondExp(Obs("Y"), ("A", "L"))))))
    return Add((node, Mul((Const(Fraction(eps)), resid))))


@pytest.mark.parametrize("eps", ["1/1000", "1/10000"])
def test_a_small_mean_zero_perturbation_is_refuted(eps):
    """A step-invariant derivative error far above the measured quadrature noise is
    a wrong candidate, not round-off (1e-3 and 1e-4 are refuted)."""
    c = verify_shift_continuous(_spec(_d()), _perturbed(_run(_d()).candidate_node, eps))
    assert c.status == "FAIL", c.to_dict()
    assert c.max_mean_zero_error < 1e-10


def test_no_admissible_path_is_not_a_pass():
    """Steps so large that every perturbed law is invalid test nothing."""
    c = verify_shift_continuous(_spec(_d()), _mutant(_run(_d()).candidate_node,
                                                     "wrong_direction"), steps=(2e4, 1e4))
    assert c.status == "INVALID_PATH", c.to_dict()


@pytest.mark.parametrize("delta", ["5", "20"])
def test_the_typed_candidate_passes_at_large_shifts(delta):
    """The window covers its δ-translate and the default laws stretch with |δ|
    (the correct candidate is neither UNSTABLE at δ = 5 nor FAILED at 20)."""
    c = _run(_d(delta)).numerical_continuous
    assert c.status == "PASS", c.to_dict()
    assert c.converged and c.max_mean_zero_error < 1e-10


def test_a_status_only_gets_worse():
    from autoeif.numeric_continuous import ContinuousResult
    from autoeif.numeric_shift import _worsen

    r = ContinuousResult(status="PASS")
    for s in ("UNSTABLE", "FAIL", "NUMERICAL_ERROR", "UNSUPPORTED", "PASS"):
        _worsen(r, s)
    assert r.status == "FAIL"
