"""E08 -- the stochastic dose-response surrogate.

Kennedy, Ma, McHugh & Small (2017), Theorem 1: ``ψ = ∫∫ μ(a, l) ϖ(a) p(l) da dν(l)``
for a continuous treatment redrawn from its OWN marginal density ``ϖ`` (a
functional of the law), and ``φ = W(A, L)(Y − μ(A, L)) + T_L(L) + T_A(A) − 2ψ`` with
``W = ϖ(A)p(L)/f(A, L) = ϖ(A)/π(A | L)``, ``T_L(l) = ∫ μ(a, l) ϖ(a) da`` and
``T_A(a) = ∫ μ(a, l) p(l) dν(l)``.

Item by item, under the design choices recorded for this kind (the
certificate's law hypotheses are Kennedy et al.'s own: positivity on the
treatment support and a bounded marginal treatment density; domination is
derived in Lean, never assumed):

* the typed kind -- the intervention density is the marginal; a fixed one is a
  different estimand and is refused, on the typed surface and by the lift;
* the derivation -- E08's three structured atoms written as the integrals they
  denote, encoded by the canonical IR, licensed only by the derivation's own
  density bindings;
* actual continuous laws on a compact treatment support satisfying Kennedy et
  al.'s conditions, never a grid (the discrete layer declares itself
  inapplicable); the Lean witness's own law among them;
* nonconstant ``ϖ/π``, correlated A and L, ``T_L ≠ T_A``; the freeze-ϖ mutation,
  each deleted marginal block, ``−ψ`` for ``−2ψ``, the doubled ``T_L``, and the
  dropped or wrong weight -- refuted numerically and rejected by the kernel;
* insufficient-moment and support counterexamples -- laws outside Kennedy et
  al.'s conditions are SKIPPED with the reason, never counted;
* the nonvacuity witness -- compiled, and checked byte for byte to instantiate
  the very ``DoseLaw`` the certificate quantifies over.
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
from _gate_access import checked_candidate, checked_candidate_ir

from autoeif.formal import routes as R
from autoeif.formal import stochastic_dose_codegen as sdc
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import (
    Add,
    CondExp,
    Const,
    Density,
    EventCondExp,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    serialize,
)
from autoeif.numeric_dose import (
    BumpOnFloor,
    ContinuousDoseLaw,
    EdgeVanishing,
    LinearTilt,
    MismatchedSupports,
    OutcomeModel,
    UnboundedVarpi,
    WholeLine,
    default_dose_laws,
    psi_dose,
    verify_dose_continuous,
    witness_law,
)
from autoeif.pipeline import Verdict
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]
PROOFS = REPO / "lean" / "proofs"

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _d(names=("Y", "A", "L"), observation=None, **extra):
    y, a, lv = names
    est = {"kind": "stochastic_dose_response", "outcome": y, "treatment": a, "covariate": lv}
    est.update(extra)
    return {"estimand": est,
            "model": {"kind": "nonparametric", "observation": list(observation or names)}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


@lru_cache(maxsize=None)
def _run_json(dj, skip_continuous=False):
    from autoeif.pipeline import run

    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(json.loads(dj)), artifact_dir=tmp, skip_formal=True,
                   skip_continuous=skip_continuous)


def _run(d, skip_continuous=False):
    return _run_json(json.dumps(d, sort_keys=True), skip_continuous)


def _node(d=None):
    # The continuous layer is skipped only for speed, so the output gate withholds
    # the candidate (REQUIRED_CHECKS_INCOMPLETE); derivation tests read the
    # CHECKED candidate (tests/_gate_access.py).
    return checked_candidate(_run(d or _d(), skip_continuous=True))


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


def _mutant(node, which, spec=None):
    """One named object broken, on the derivation's own candidate (``f · K'/f``):

    * ``frozen`` -- ϖ treated as fixed: the T_A block dropped and the centring at ψ;
    * ``drop_TA`` / ``drop_TL`` -- a deleted marginal block;
    * ``half_centring`` -- ``−ψ`` in place of ``−2ψ``;
    * ``swap`` -- ``T_L`` counted twice, ``T_A`` not at all;
    * ``weight_one`` / ``weight_p_over_f`` -- the weight ``ϖ p/f`` replaced by 1 or by
      ``p/f``.
    """
    n = sdc.names(spec or _spec(_d()))
    TL, TA, PSI = sdc.t_l(n), sdc.t_a(n), sdc.psi_ir(n)
    DA, DL = Density(n["a"], Obs(n["a"])), Density(n["l"], Obs(n["l"]))
    F = Nuisance(n["fhead"], tuple(Obs(c) for c in n["order"]))
    half = Mul((Const(Fraction(1, 2)), PSI))
    fns = {
        "frozen": lambda x: Const(Fraction(0)) if x == TA else (half if x == PSI else x),
        "drop_TA": lambda x: Const(Fraction(0)) if x == TA else x,
        "drop_TL": lambda x: Const(Fraction(0)) if x == TL else x,
        "half_centring": lambda x: half if x == PSI else x,
        "swap": lambda x: TL if x == TA else x,
        "weight_one": lambda x: F if x == DA else (Const(Fraction(1)) if x == DL else x),
        "weight_p_over_f": lambda x: Const(Fraction(1)) if x == DA else x,
    }
    out = _remap(node, fns[which])
    assert out != node, which
    return out


MUTANTS = ("frozen", "drop_TA", "drop_TL", "half_centring", "swap", "weight_one",
           "weight_p_over_f")
#: The mutants whose mean is still zero: only the pathwise derivative refutes them.
CENTRED_MUTANTS = ("frozen", "swap", "weight_one", "weight_p_over_f")


# ---------------------------------------------------------------------------
# the typed input
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d,match", [
    (_d(names=("Y", "A", "A")), "distinct"),
    (_d(observation=("Y", "A", "L", "W")), "observes exactly"),
    (_d(names=("Y", "Aprime", "L")), "builder's own integration variables"),
    (_d(names=("A_L", "A", "L")), "joint density head"),
    (_d(intervention_density="fixed"), "different functional"),
])
def test_the_typed_input_is_validated(d, match):
    with pytest.raises(SpecError, match=match):
        _spec(d)


def test_a_fixed_intervention_density_is_refused_with_the_reason():
    """A frozen ϖ is a different estimand: its influence function has no T_A block and
    is centred at ψ. The typed surface says so instead of certifying it as E08."""
    with pytest.raises(SpecError) as exc:
        _spec(_d(intervention_density="fixed"))
    text = str(exc.value)
    assert "T_A block" in text and "not 2ψ" in text and "own marginal" in text.replace(
        "OWN", "own")
    assert _spec(_d(intervention_density="marginal")).estimand.params[
        "intervention_density"] == "marginal"


@pytest.mark.parametrize("estimand", [
    {"kind": "mean", "of": "Y"},
    {"kind": "shifted_policy_mean", "outcome": "Y", "treatment": "A", "covariate": "L",
     "delta": "1/2"},
], ids=["mean", "shifted_policy_mean"])
@pytest.mark.parametrize("value", ["marginal", "fixed"])
def test_intervention_density_belongs_to_the_dose_response_kind_only(estimand, value):
    """Every other estimand kind refuses the field, with the reason, rather than
    accepting and ignoring it."""
    with pytest.raises(SpecError, match="belongs to the 'stochastic_dose_response' kind"):
        ProblemSpec.from_dict({"estimand": dict(estimand, intervention_density=value),
                               "model": {"kind": "nonparametric",
                                         "observation": ["Y", "A", "L"]}})


def test_the_estimand_states_kennedys_conditions():
    text = " ".join(_spec(_d()).estimand.assumptions())
    assert "Assumption 2" in text and "Theorem 2" in text and "bounded" in text
    assert "SAME law" in text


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
    """Under a restricted model the compact-support falsifier (which perturbs along
    every direction) and a membership check evaluated on no law could reach
    NUMERICALLY_VERIFIED_ONLY for a non-EIF. The typed surface refuses the model
    with the reason instead."""
    with pytest.raises(SpecError) as exc:
        _spec(dict(_d(), model=_RESTRICTED[model]))
    text = str(exc.value)
    assert "accepts only the 'nonparametric' model" in text, text
    assert "Kennedy" in text and "membership" in text and "falsifier" in text
    assert "refused rather than checked along directions that leave it" in text


@pytest.mark.parametrize("model", sorted(_RESTRICTED))
def test_membership_evaluated_on_no_law_is_not_checked(model):
    """Ψ has no value on the finite laws the membership check uses (ϖ has no
    Lebesgue density there), so every law is skipped and zero checks are made. Built
    without validate() (which refuses the model), the check says NOT_CHECKED with
    the reason, and the route declines; it never reads IN_TANGENT."""
    from autoeif.tangent_verify import verify_tangent

    s = ProblemSpec.from_dict(dict(_d(), model=_RESTRICTED[model]))
    t = verify_tangent(s, _node())
    assert not t.is_full
    assert t.membership == "NOT_CHECKED", t.to_dict()
    assert sum("could not be evaluated there" in w for w in t.warnings) == len(t.laws) > 0
    assert any("not checked on any law" in w for w in t.warnings), t.warnings
    route = R.StochasticDoseResponseRoute()
    assert not route.applies(s, _node())
    assert route.why_not(s, _node()) == "the model's tangent space is not the full L²₀(P)"


# ---------------------------------------------------------------------------
# the derivation and its integral spellings
# ---------------------------------------------------------------------------
_TL_IR = "(intQ (draw (law f_A (coord A Lebesgue))) (held L) (E| (A L) (obs Y)))"
_TA_IR = "(intQ (draw (law f_L (coord L counting))) (held A) (E| (A L) (obs Y)))"
_PSI_IR = ("(intQ (draw (law f_A (coord A Lebesgue)) (law f_L (coord L counting))) (held ) "
           "(E| (A L) (obs Y)))")


def test_the_derivation_returns_the_e08_single_fraction():
    ir = checked_candidate_ir(_run(_d(), skip_continuous=True))
    assert ir.count(_TL_IR) == 1 and ir.count(_TA_IR) == 1
    assert f"(* (const -2/1) {_PSI_IR} (nuisance f_A_L (obs A) (obs L)))" in ir
    assert "(* (density A (obs A)) (density L (obs L)) (obs Y))" in ir
    assert "(^ (nuisance f_A_L (obs A) (obs L)) -1)" in ir


def test_the_representer_and_the_candidate_differ_by_exactly_two_psi():
    """φ = K − 2ψ, polynomially in the atoms once f · f⁻¹ = 1: the coefficient the
    Lean binding uses is T_L + T_A − 2ψ."""
    q = sdc.binding_coefficient(_spec(_d()), _node())
    assert q is not None
    for part in ("(-2 : ℝ)", f"{sdc.NS}.target ν fA fL m", f"{sdc.NS}.TL fA m (obs_L ω)",
                 f"{sdc.NS}.TA ν fL m (obs_A ω)"):
        assert part in q, part


@pytest.mark.parametrize("names,observation,held", [
    (("Y", "A", "L"), ("Y", "A", "L"), "Held(L)"),
    (("Out", "Dose", "Cov"), ("Cov", "Out", "Dose"), "Held(Dose)"),
])
def test_psi_is_respelled_whichever_coordinate_the_recogniser_holds(names, observation,
                                                                    held):
    """Which coordinate the recogniser holds in ψ's spelling depends on the registry
    (measured: Held(L) for (Y, A, L), Held(Dose) for (Cov, Out, Dose)); both denote the
    integral against the product of the marginals."""
    from autoeif import RV, Estimand, derive
    from autoeif.policy_targets import (
        stochastic_dose_integral_spellings,
        stochastic_dose_target,
    )
    from autoeif.symbols import reset_registry

    y, a, lv = names
    reset_registry()
    rvs = {c: RV(c, continuous=(c != lv)) for c in observation}
    res = derive(Estimand(stochastic_dose_target(rvs[y], rvs[a], rvs[lv])))
    assert held in str(res.raw)
    out, rules = stochastic_dose_integral_spellings(res.raw, res.density_bindings, y, a, lv)
    assert "Held" not in str(out) and len(rules) == 3
    ir = checked_candidate_ir(_run(_d(names=names, observation=observation), skip_continuous=True))
    assert ir.count("(intQ ") == 3


def test_the_integral_spellings_are_licensed_only_by_e08s_bindings():
    """A frozen ϖ (an unperturbed marginal) or a derivation without E08's atoms is
    refused, never respelled into E08's shape."""
    from autoeif import RV, Estimand, derive
    from autoeif.policy_targets import (
        stochastic_dose_integral_spellings,
        stochastic_dose_target,
    )
    from autoeif.symbols import reset_registry

    reset_registry()
    rvs = {c: RV(c, continuous=(c != "L")) for c in ("Y", "A", "L")}
    res = derive(Estimand(stochastic_dose_target(rvs["Y"], rvs["A"], rvs["L"])))
    good = dict(res.density_bindings)
    stochastic_dose_integral_spellings(res.raw, good, "Y", "A", "L")
    frozen = dict(good, f_A=dataclasses.replace(good["f_A"], perturbed=False))
    with pytest.raises(ValueError, match="frozen"):
        stochastic_dose_integral_spellings(res.raw, frozen, "Y", "A", "L")
    with pytest.raises(ValueError, match="no density binding"):
        stochastic_dose_integral_spellings(res.raw, {k: v for k, v in good.items()
                                                     if k != "f_L"}, "Y", "A", "L")
    with pytest.raises(ValueError, match="structured atom"):
        stochastic_dose_integral_spellings(sp.Symbol("Y_star", real=True), good,
                                           "Y", "A", "L")


# ---------------------------------------------------------------------------
# the compact-support numerical layer
# ---------------------------------------------------------------------------
def test_a_finite_law_is_declared_inapplicable_not_passed():
    num = _run(_d(), skip_continuous=True).numerical
    assert num.status == "UNSUPPORTED"
    assert "Lebesgue marginal density" in num.reason


def test_the_typed_candidate_passes_on_compact_support_laws():
    c = _run(_d()).numerical_continuous
    assert c.status == "PASS", c.to_dict()
    assert c.converged and c.n_invalid_paths == 0
    assert c.max_mean_zero_error < 1e-10 and c.max_quadrature_drift < 1e-10
    assert c.n_directions >= 48
    assert not c.warnings, c.warnings        # every default law satisfies Kennedy's conditions


def test_the_witness_law_has_the_lean_witness_values():
    """The Lean witness's treatment law (§W of the witness file): ϖ(a) = 7/6 − a/3 on
    [0, 1], π ≥ 1/2, ϖ ≤ 3/2; with m(a, l) = 1{a > 1/2} + l, ψ = 19/24, T_L(l) =
    11/24 + l and T_A(a) = 1{a > 1/2} + 1/3 -- so T_L ≠ T_A. The candidate's own
    redraw integrals, evaluated as written, give the hand values."""
    from autoeif.numeric_dose import _Ctx, eval_dose_ir

    law = witness_law()
    a = np.linspace(0.0, 1.0, 11)
    assert np.allclose(law.varpi(a), 7.0 / 6.0 - a / 3.0, atol=1e-15)
    assert np.allclose(law.exposure.density(a, 1), 0.5 + a)
    assert np.allclose(law.exposure.density(a, 0), 1.5 - a)
    pi_min, K, _ = law.exposure.kennedy()
    assert abs(pi_min - 0.5) < 1e-15 and abs(K - 1.5) < 1e-15
    assert abs(psi_dose(law) - 19.0 / 24.0) < 1e-12
    n = sdc.names(_spec(_d()))
    ctx = _Ctx(law, {"y": "Y", "a": "A", "l": "L"}, ("f_A_L", ("A", "L")), {}, 48)
    pts = {"A": np.array([0.25, 0.75]), "L": np.array([1.0, 0.0]),
           "Y": np.array([np.nan, np.nan])}
    assert np.allclose(eval_dose_ir(sdc.t_l(n), pts, ctx), [11 / 24 + 1, 11 / 24])
    assert np.allclose(eval_dose_ir(sdc.t_a(n), pts, ctx), [1 / 3, 1 + 1 / 3])
    assert abs(float(eval_dose_ir(sdc.psi_ir(n), pts, ctx)) - 19 / 24) < 1e-12


def test_the_laws_are_non_degenerate():
    """ϖ/π is not constant, A depends on L, and T_L ≠ T_A, on every default law."""
    for law in default_dose_laws(_spec(_d())):
        a, _ = law.rule()
        ratios = [law.varpi(a) / law.exposure.density(a, j) for j in range(len(law.levels))]
        assert max(float(np.ptp(r)) for r in ratios) > 1e-2, law.label
        dens = [law.exposure.density(a, j) for j in range(len(law.levels))]
        assert max(float(np.max(np.abs(dens[0] - d))) for d in dens[1:]) > 1e-2, law.label


@pytest.mark.parametrize("which", MUTANTS)
def test_each_mutant_is_refuted_numerically(which):
    c = verify_dose_continuous(_spec(_d()), _mutant(_node(), which))
    assert c.status == "FAIL", c.to_dict()


@pytest.mark.parametrize("which", CENTRED_MUTANTS)
def test_the_centred_mutants_are_caught_by_the_derivative_not_the_mean(which):
    """The frozen ϖ IS centred (frozen_mean_zero), as are the doubled T_L and any
    re-weighted residual: only the pathwise derivative refutes them."""
    c = verify_dose_continuous(_spec(_d()), _mutant(_node(), which))
    assert c.max_mean_zero_error < 1e-10 and c.max_derivative_error > 1e-3, c.to_dict()


def _out():
    return OutcomeModel(mu=lambda a, lv: np.tanh(a) + 0.3 + 0.2 * lv,
                        sigma=lambda a, lv: 0.7 + 0.0 * np.asarray(a))


@pytest.mark.parametrize("family,why", [
    (WholeLine((0.0, 0.5), (1.0, 1.0)), "not_full_support"),
    (EdgeVanishing(0.0, 1.0), "edges of the treatment support"),
    (UnboundedVarpi(), "weak_hypotheses_insufficient"),
    (MismatchedSupports(((0.0, 1.0), (0.5, 1.5))), "supports differ"),
])
def test_a_law_outside_kennedys_conditions_is_neither_evidence_nor_counterexample(family,
                                                                                why):
    law = ContinuousDoseLaw("outside", (0.0, 1.0), (0.5, 0.5), family, _out())
    for node in (_node(), _mutant(_node(), "frozen")):
        c = verify_dose_continuous(_spec(_d()), node, laws=[law])
        assert c.status == "UNSUPPORTED", c.to_dict()
        assert c.n_directions == 0
        assert any(why in w and "Kennedy" in w for w in c.warnings), c.warnings


def test_a_wrong_kennedy_constant_is_caught():
    class Overstated(LinearTilt):
        def kennedy(self):
            return (0.9, 1.5, "overstated π_min")
    law = ContinuousDoseLaw("liar", (0.0, 1.0), (0.5, 0.5), Overstated(0.0, 1.0, (-0.5, 0.5)),
                            _out())
    c = verify_dose_continuous(_spec(_d()), _node(), laws=[law])
    assert c.status == "NUMERICAL_ERROR"
    assert any("stated Kennedy conditions are wrong" in f for f in c.failures)


def test_the_laws_integrate_to_one():
    for law in default_dose_laws(_spec(_d())):
        assert abs(law.mass() - 1.0) < 1e-12, law.label
    law = ContinuousDoseLaw("bump", (0.0, 1.0), (0.5, 0.5),
                            BumpOnFloor(0.0, 3.0, (0.9, 0.9), (0.2, 2.9), (0.05, 0.1)), _out())
    assert abs(law.mass() - 1.0) < 1e-10


def _perturbed(node, eps):
    """``φ + ε (Y − m(A, L))``: still mean zero, NOT the EIF for ε ≠ 0."""
    resid = Add((Obs("Y"), Mul((Const(Fraction(-1)), CondExp(Obs("Y"), ("A", "L"))))))
    return Add((node, Mul((Const(Fraction(eps)), resid))))


@pytest.mark.parametrize("eps", ["1/1000", "1/10000"])
def test_a_small_mean_zero_perturbation_is_refuted(eps):
    c = verify_dose_continuous(_spec(_d()), _perturbed(_node(), eps))
    assert c.status == "FAIL", c.to_dict()
    assert c.max_mean_zero_error < 1e-10


def test_no_admissible_path_is_not_a_pass():
    c = verify_dose_continuous(_spec(_d()), _node(), steps=(2e4, 1e4))
    assert c.status == "INVALID_PATH", c.to_dict()


@pytest.mark.parametrize("steps", [(1e-2,), ()], ids=["one_step", "no_step"])
def test_a_step_sequence_too_short_to_classify_is_refused(steps):
    """The error is classified by whether it falls from the largest step to the
    smallest, so one step cannot tell truncation from a plateau: a correct candidate
    would fail with steps=(1e-2,). It is refused with the reason instead of a false refutation."""
    with pytest.raises(ValueError, match="at least 2 step sizes are needed"):
        verify_dose_continuous(_spec(_d()), _node(), steps=steps)


def test_a_status_only_gets_worse():
    from autoeif.numeric_continuous import ContinuousResult
    from autoeif.numeric_dose import _worsen

    r = ContinuousResult(status="PASS")
    for s in ("UNSTABLE", "FAIL", "NUMERICAL_ERROR", "UNSUPPORTED", "PASS"):
        _worsen(r, s)
    assert r.status == "FAIL"
    # ... and so does its account : a reason is recorded only by
    # the status it decides; a later, no-worse one is kept as a warning.
    r = ContinuousResult(status="PASS")
    _worsen(r, "UNSUPPORTED", "first")
    _worsen(r, "FAIL")
    _worsen(r, "UNSUPPORTED", "second")
    _worsen(r, "FAIL", "third")
    assert (r.status, r.reason) == ("FAIL", "first")
    assert r.warnings == ["(the status stays FAIL) second", "(the status stays FAIL) third"]


def _off_support(shift):
    """φ + 1/10 E[Y | A = A* + shift, L]: reads the regression off the treatment's
    support."""
    ev = EventCondExp(Obs("Y"), (("A", Add((Obs("A"), Const(Fraction(shift))))),), ("L",))
    return Add((_node(), Mul((Const(Fraction(1, 10)), ev))))


_NAMES_THE_CANDIDATE = ("the candidate reads a value outside the treatment's support at a "
                        "law satisfying the hypotheses; the EIF reads only identified "
                        "quantities there")


@pytest.mark.parametrize("shift", ["1/2", "2"])
def test_a_candidate_reading_off_the_support_fails_and_names_the_candidate(shift):
    """Every default law satisfies Kennedy et al.'s conditions (checked first), and
    there the EIF reads only identified quantities. A candidate reading E[Y | A = a, L]
    at an a outside the treatment's support is not skipped at any law (which would read
    UNSUPPORTED, 'no law satisfied Kennedy et al.'s conditions'). It is the
    candidate's defect: FAIL, with a reason naming the candidate."""
    c = verify_dose_continuous(_spec(_d()), _off_support(shift))
    assert c.status == "FAIL", c.to_dict()
    named = [f for f in c.failures if _NAMES_THE_CANDIDATE in f]
    assert len(named) == len(default_dose_laws(_spec(_d()))), c.failures
    assert "no law satisfied" not in c.reason
    assert not any("skipped" in w for w in c.warnings), c.warnings


def test_a_later_unsupported_node_never_overwrites_a_refutations_reason(monkeypatch):
    """After a FAIL at the first law, a ContinuousVerifierError at the second keeps
    the status FAIL and does not overwrite the reason with its own. The refutation
    keeps its account; the later error is a warning."""
    import autoeif.numeric_dose as nd
    from autoeif.numeric_continuous import ContinuousVerifierError

    real, seen = nd._evaluate, []

    def second_law_unsupported(candidate, law, *args, **kwargs):
        if law.label not in seen:
            seen.append(law.label)
        if len(seen) >= 2:
            raise ContinuousVerifierError("no ground truth for nuisance 'g' (injected)")
        return real(candidate, law, *args, **kwargs)

    monkeypatch.setattr(nd, "_evaluate", second_law_unsupported)
    c = verify_dose_continuous(_spec(_d()), Mul((Const(Fraction(1001, 1000)), _node())))
    assert c.status == "FAIL", c.to_dict()
    assert "injected" not in c.reason
    assert c.failures and all(f.startswith(f"[{seen[0]}]") for f in c.failures)
    assert any(w.startswith("(the status stays FAIL)") and "injected" in w
               for w in c.warnings), c.warnings


# Refusal paths of the compact-support falsifier , each with its
# reason; a correct candidate on the Lean witness's law is the control everywhere.
def test_an_atom_without_ground_truth_is_unsupported_with_the_reason():
    odd = Add((_node(), Mul((Const(Fraction(1, 10)), Nuisance("g_unknown", (Obs("A"),))))))
    c = verify_dose_continuous(_spec(_d()), odd, laws=[witness_law()])
    assert c.status == "UNSUPPORTED", c.to_dict()
    assert c.reason == "no ground truth for nuisance 'g_unknown'"
    assert verify_dose_continuous(_spec(_d()), _node(), laws=[witness_law()]).status == "PASS"


def test_a_candidate_not_finite_at_a_node_is_a_numerical_error(monkeypatch):
    import autoeif.numeric_dose as nd

    monkeypatch.setattr(nd, "_evaluate", lambda *args, **kwargs: None)
    c = verify_dose_continuous(_spec(_d()), _node(), laws=[witness_law()])
    assert c.status == "NUMERICAL_ERROR", c.to_dict()
    assert c.failures == ["[witness/linear-tilt] φ is not finite at some quadrature point"]


def test_quadrature_drift_makes_the_run_unstable_not_a_pass(monkeypatch):
    import autoeif.numeric_dose as nd

    real = nd._evaluate

    def drifting(candidate, law, roles, joint, params, n):
        mean, weighted = real(candidate, law, roles, joint, params, n)
        return (mean + 1e-6 if n == nd._A_NODES_FINE else mean), weighted

    monkeypatch.setattr(nd, "_evaluate", drifting)
    c = verify_dose_continuous(_spec(_d()), _node(), laws=[witness_law()])
    assert c.status == "UNSTABLE", c.to_dict()
    assert any("quadrature drift" in f for f in c.failures), c.failures
    assert not c.converged


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def _e08():
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import E08_stochastic_dose_response as e08

    reset_registry()
    return e08._build()


def test_e08_lifts_with_its_roles():
    from autoeif.lift import lift_dsl_estimand

    lift = lift_dsl_estimand(_e08().estimand)
    assert lift.kind == "stochastic_dose_response"
    assert lift.spec_dict["estimand"] == {"kind": "stochastic_dose_response", "outcome": "Y",
                                          "treatment": "A", "covariate": "L"}
    assert lift.spec_dict["model"]["observation"] == ["Y", "A", "L"]


def _frozen_e08():
    """E08's functional with ϖ replaced by a FIXED, known intervention density."""
    from autoeif import RV, Estimand, Fixed
    from autoeif.symbols import JOINT_DENSITY, reset_registry

    reset_registry()
    Y, A, L = RV("Y", continuous=True), RV("A", continuous=True), RV("L", continuous=False)
    Yv, Av, Lv = Y.symbol(), A.symbol(), L.symbol()
    yp, ap = sp.Symbol("Yprime", real=True), sp.Symbol("Aprime", real=True)

    def f_al(a, lv):
        return sp.Integral(JOINT_DENSITY(yp, a, lv), (yp, -sp.oo, sp.oo))

    def mu(a, lv):
        return sp.Integral(Yv * JOINT_DENSITY(Yv, a, lv), (Yv, -sp.oo, sp.oo)) / f_al(a, lv)
    g = Fixed("g_frozen", description="a fixed, known intervention density")
    p_l = sp.Integral(f_al(ap, Lv), (ap, -sp.oo, sp.oo))
    return Estimand(sp.Integral(sp.Integral(mu(Av, Lv) * g(Av) * p_l, (Av, -sp.oo, sp.oo)),
                                (Lv, -sp.oo, sp.oo)))


def test_a_frozen_intervention_density_is_not_lifted():
    from autoeif.lift import LiftRefused, _lift_stochastic_dose

    with pytest.raises(LiftRefused, match="frozen"):
        _lift_stochastic_dose(_frozen_e08())


@pytest.mark.parametrize("case", ["E06_lmtp_shift_continuous", "E07_dose_response_point"])
def test_the_neighbouring_cases_are_not_lifted_as_e08(case):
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
    assert lift.kind != "stochastic_dose_response", lift


def test_e08s_derivation_aligns_with_the_typed_candidate():
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive

    b = _e08()
    lift = lift_dsl_estimand(b.estimand)
    res = _derive(b.estimand, nuisances=None)
    with tempfile.TemporaryDirectory() as tmp:
        # The continuous layer runs (it is the dose's derivative check), so the
        # candidate is released and its SymPy form is the derivation's own.
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    assert pres.candidate_sympy is not None, pres.candidate_withheld
    align = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert align["aligned"], align
    assert len([i for i in align["identities"] if i.startswith("integral spelling")]) == 3


def test_the_alignment_fails_closed_with_the_reason():
    """Both refusal paths of the dose-response alignment. Without the binding
    that records what f_L denotes the integral spellings do not apply; a typed
    candidate that differs is not aligned. Neither is ever reported aligned."""
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive

    b = _e08()
    lift = lift_dsl_estimand(b.estimand)
    res = _derive(b.estimand, nuisances=None)
    with tempfile.TemporaryDirectory() as tmp:
        # Continuous layer run so the candidate (and its own SymPy form) is released.
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    assert pres.candidate_sympy is not None, pres.candidate_withheld
    bindings = dict(res.density_bindings)
    missing = {k: v for k, v in bindings.items() if k != "f_L"}
    out = align_candidates(lift, res.raw, missing, pres.candidate_sympy)
    assert not out["aligned"]
    assert out["reason"].startswith("the integral spellings do not apply to the DSL "
                                    "candidate"), out
    assert "no density binding" in out["reason"]
    out = align_candidates(lift, res.raw, bindings, pres.candidate_sympy + 1)
    assert not out["aligned"]
    assert out["reason"] == "the typed and DSL candidates differ after the integral spellings"
    assert out["difference"] == "1"


def test_the_pipeline_reports_a_spelling_failure_as_a_failed_derivation(monkeypatch):
    """When the integral spellings refuse the derivation (here
    injected), the typed pipeline returns DERIVATION_FAILED with the reason -- no
    candidate, nothing checked, nothing certified."""
    import autoeif.policy_targets as pt
    from autoeif.pipeline import run

    def refuse(*args, **kwargs):
        raise ValueError("'f_A' is not the A-marginal of the perturbed joint density "
                         "(injected)")

    monkeypatch.setattr(pt, "stochastic_dose_integral_spellings", refuse)
    with tempfile.TemporaryDirectory() as tmp:
        r = run(_spec(_d()), artifact_dir=tmp, skip_formal=True, skip_continuous=True)
    assert r.verdict == Verdict.DERIVATION_FAILED, r.verdict
    assert r.error.startswith("ValueError: 'f_A' is not the A-marginal") and "injected" in r.error
    assert r.candidate_node is None and r.numerical is None and r.formal is None


# ---------------------------------------------------------------------------
# the route and its text, without Lean
# ---------------------------------------------------------------------------
def test_the_route_is_selected_only_for_its_kind_and_declines_a_name_clash(monkeypatch):
    """Every user name is spelled obs_<name>, so m and obs_m are
    obs_m and obs_obs_m: distinct. Two spellings meet only through a reservation that
    itself starts with obs_ -- that genuine collision is still declined."""
    from autoeif import nl
    from autoeif.formal.lean_names import Reservations

    s = _spec(_d())
    assert isinstance(R.select_route(s, _node()), R.StochasticDoseResponseRoute)
    other = ProblemSpec.from_dict(nl.EXAMPLE_SPECS["shifted_policy_mean"])
    assert not R.StochasticDoseResponseRoute().applies(other, _node())
    assert "not the stochastic dose-response" in R.StochasticDoseResponseRoute().why_not(
        other, _node())
    assert sdc.name_clash(_spec(_d(names=("Y", "A", "obs_m")))) is None
    twin = _spec(_d(names=("m", "obs_m", "L")))
    assert sdc.name_clash(twin) is None
    assert (sdc.names(twin)["lean"]["y"], sdc.names(twin)["lean"]["a"]) == ("obs_m",
                                                                          "obs_obs_m")
    monkeypatch.setattr(sdc, "_NAMES", Reservations(
        sdc._placeholder_text, sdc._PLACEHOLDERS.values(), extra=sdc._RESERVED | {"obs_m"}))
    assert "both render" in sdc.name_clash(twin)
    assert not R.StochasticDoseResponseRoute().applies(twin, _node())


def test_the_hypotheses_are_kennedys_and_domination_is_derived():
    """The hypotheses are positivity (Kennedy et al.'s Assumption 2) and a
    bounded ϖ (their Theorem 2 conditions); domination is a theorem, not a field."""
    prelude = (PROOFS / "StochasticDoseResponse.lean").read_text(encoding="utf-8")
    struct = prelude.split("structure DoseLaw", 1)[1].split("/-! ## §4", 1)[0]
    fields = re.findall(r"^  ([A-Za-z_]+) :", struct, re.M)
    assert "pos" in fields and "varpi_bdd" in fields and "dom" not in fields, fields
    assert "theorem dom (h : DoseLaw" in prelude
    assert "theorem propensity_ge (h : DoseLaw" in prelude
    art = R.StochasticDoseResponseRoute().generate(_spec(_d()), _node())
    tags = [a.split("]", 1)[0] + "]" for a in art.assumptions]
    assert "[positivity]" in tags and "[bounded_treatment_density]" in tags
    assert "[domination]" not in tags
    text = "\n".join(art.assumptions)
    for needle in ("Assumption 2", "Theorem 2", "`pos`", "`varpi_bdd`", "`DoseLaw.dom`",
                   "DERIVED", "an additional assumption beyond"):
        assert needle in text, needle
    from autoeif.assumptions import check_not_circular

    check_not_circular(art.assumptions)
    s = art.scope
    assert (s.candidate_representation, s.candidate_membership, s.tangent_connection,
            s.functional_derivative_lean) == ("PROVED", "PROVED", "STRUCTURAL", "NONE")


def test_the_representer_is_built_from_the_estimand_not_the_candidate():
    s = _spec(_d())
    good = R.StochasticDoseResponseRoute().generate(s, _node())
    bad = R.StochasticDoseResponseRoute().generate(s, _mutant(_node(), "frozen"))
    assert good.candidate_binding[2] == bad.candidate_binding[2]       # hRepr
    assert good.candidate_binding[1] == bad.candidate_binding[1]       # deriv
    assert good.candidate_binding[0] != bad.candidate_binding[0]       # candidate
    assert "TA ν fL m" in good.candidate_binding[2]


@pytest.mark.parametrize("which", MUTANTS)
def test_no_field_identity_multiple_exists_for_a_mutant(which):
    assert sdc.binding_coefficient(_spec(_d()), _mutant(_node(), which)) is None


def test_generated_identifiers_are_never_a_user_spelling():
    """A coordinate named like one of the certificate's own identifiers is respelled,
    never captured; the reserved set is MEASURED from the generator."""
    for taken in ("hRepr_memLp", "fA", "TL", "target", "MemLp", "Pathwise", "at"):
        assert sdc._ln(taken) != taken and sdc._NAMES.taken(taken), taken
        assert not sdc._NAMES.taken(sdc._ln(taken))
    n = sdc.names(_spec(_d(names=("hRepr_memLp", "Pathwise", "fA"),
                           observation=("fA", "Pathwise", "hRepr_memLp"))))
    assert set(n["lean"].values()) == {"obs_hRepr_memLp", "obs_Pathwise", "obs_fA"}


# ---------------------------------------------------------------------------
# the prelude and its nonvacuity witness
# ---------------------------------------------------------------------------
_ANCHOR = "import Mathlib.MeasureTheory.Measure.Lebesgue.Basic\n"
_WITNESS_IMPORTS = ("import Mathlib.Probability.Distributions.Cauchy\n"
                    "import Mathlib.Analysis.SpecialFunctions.Integrals.Basic\n"
                    "import Mathlib.Analysis.SpecialFunctions.Integrability.Basic\n")


def test_the_witness_includes_the_prelude_byte_for_byte():
    """The witness instantiates the very DoseLaw the certificate quantifies over: the
    prelude, verbatim, with three extra imports, then the witness (assembled from the
    prelude and the witness parts, as the header records)."""
    prelude = (PROOFS / "StochasticDoseResponse.lean").read_text(encoding="utf-8")
    witness = (PROOFS / "StochasticDoseResponseWitness.lean").read_text(encoding="utf-8")
    header, body = witness.split("\n", 1)
    assert header.startswith("-- StochasticDoseResponse.lean verbatim (+3 imports), "
                             "then the witness")
    assert prelude.count(_ANCHOR) == 1
    expected = prelude.replace(_ANCHOR, _ANCHOR + _WITNESS_IMPORTS, 1)
    assert body.startswith(expected)
    tail = body[len(expected):]
    assert not any(ln.startswith("import ") for ln in tail.splitlines())
    assert tail.lstrip().startswith("/-!")


def test_the_witness_proves_satisfiability_and_the_audit_mutations():
    tail = (PROOFS / "StochasticDoseResponseWitness.lean").read_text(
        encoding="utf-8").split("end AutoEIF.StochasticDoseResponse\n", 1)[1]
    for name in ("witness_doseLaw", "witness_kennedy", "hypotheses_satisfiable",
                 "AW_LW_dependent", "weightW_not_ae_const", "TLW_ne_TAW", "targetW_pos",
                 "candidateW_not_ae_zero", "mObs_strictly_intermediate", "frozen_mean_zero",
                 "frozen_fails", "dropTA_fails", "dropTL_fails", "swap_fails",
                 "weight_pinned", "dropped_weight_fails", "audit_mutations_fail",
                 "support_volume_le", "not_full_support", "cauchy_not_doseLaw",
                 "kennedy_strictly_stronger_than_dom", "weak_hypotheses_insufficient",
                 "weak_X_violates_varpi_bdd"):
        assert f"theorem {name}" in tail, name
    body = tail.split("-/", 1)[1]
    for bad in ("sorry", "admit", "axiom", "IsEfficientInfluenceFunction"):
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


_RENAMED = _d(names=("m", "T", "h"), observation=("h", "T", "m"))
_GENERATED = _d(names=("hRepr_memLp", "Pathwise", "fA"),
                observation=("fA", "Pathwise", "hRepr_memLp"))
#: A coordinate named like a Lean token (`using`) must parse as a binder; a
#: parse failure must not be blamed on the candidate.
_KEYWORD = _d(names=("Y", "A", "using"))


@lean_available
@pytest.mark.parametrize("d", [_d(), _RENAMED, _GENERATED, _KEYWORD],
                         ids=["default", "renamed_reserved", "generated_identifiers",
                              "lean_keyword_using"])
def test_the_certificate_verifies_bound(d, tmp_path):
    s = _spec(d)
    art = R.StochasticDoseResponseRoute().generate(s, _node(d))
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", ("correct",) + MUTANTS)
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    s = _spec(_d())
    node = _node()
    art = R.StochasticDoseResponseRoute().generate(s, node if which == "correct"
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
    art = R.StochasticDoseResponseRoute().generate(s, _node())
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = b[1].replace("(_root_.innerSL ℝ", "(2 : ℝ) • (_root_.innerSL ℝ", 1)
    else:
        b[2] = b[2].replace(f"({sdc.NS}.TA ν fL m (obs_A ω))", "(0 : ℝ)", 1)
    assert tuple(b) != art.candidate_binding
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact, parse_axioms

    source = (PROOFS / "StochasticDoseResponseWitness.lean").read_text(encoding="utf-8")
    res = check_artifact(source, "AutoEIF.StochasticDoseResponseWitness.hypotheses_satisfiable",
                         tmp_path / "witness.lean", timeout=3000)
    assert res.status == "VERIFIED", f"{res.status} — {res.reason}\n{res.stderr}"
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in ("witness_doseLaw", "witness_kennedy", "audit_mutations_fail",
                "kennedy_strictly_stronger_than_dom", "weak_hypotheses_insufficient"):
        axioms = parse_axioms(out, f"AutoEIF.StochasticDoseResponseWitness.{thm}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (thm, axioms)


@lean_available
def test_e08_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import lift_dsl_estimand, run_lifted

    lift = lift_dsl_estimand(_e08().estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    assert pres.verdict == Verdict.FORMALLY_VERIFIED, (pres.verdict, pres.warnings)
    assert pres.numerical_continuous.status == "PASS"
    assert serialize(pres.candidate_node) == checked_candidate_ir(_run(_d(), skip_continuous=True))
