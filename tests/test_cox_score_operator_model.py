"""C02 -- the Cox coefficient θ through the score operator, in van der Vaart's model.

C02's input is an ``EfficientScoreEstimand`` whose ``nuisance_score_operator`` is the
Cox model's ``CoxScoreOperator`` (``cox_ph_model()``); the derivation composes the
four operator equations and prints ``φ = Ĩ⁻¹(ℓ̇ − B a*)`` with two Stieltjes integrals
against the baseline hazard ``Λ``. The typed kind ``cox_ph_score_operator`` declares
van der Vaart's Cox model (``cox_proportional_hazards``), whose tangent space is
DERIVED -- every generator a QMD score of a submodel, the closed span -- in
``lean/proofs/CoxScoreOperatorFull.lean``, with the StatLean complement
(``lean/statlean_ext``) inlined into the certificate.

Covered here: the typed input and
the derived tangent space; the IR's Stieltjes node (round trip, hash, refusals); the
typed derivation and its independent continuous falsifier at laws OF the model,
including the witness's mutants (no projection, sign flip, multiplier L2 for L0) and
a candidate outside the tangent space; the lift of C02's own input and the candidate
alignment; route selection and name clashes; the complement inlined byte for byte;
the prelude embedded byte for byte in the witnesses; the Python definitions of the
registered symbols against the Lean ones; and, with Lean, both certificate forms bound
(default and renamed coordinates), wrong candidates rejected by the kernel, tampered
bindings refused, the witnesses compiled with standard axioms, and C02 through the
lift.
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from _gate_access import checked_candidate, checked_candidate_ir, checked_candidate_sympy

from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import (
    BoundVar,
    Const,
    Expectation,
    IRNode,
    Nuisance,
    Obs,
    StieltjesIntegral,
    UnsupportedConstruct,
    candidate_hash,
    from_sympy,
    serialize,
    to_sympy,
)
from autoeif.pipeline import Verdict
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]
PROOFS = REPO / "lean" / "proofs"
EXT = REPO / "lean" / "statlean_ext"

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

STANDARD = {"propext", "Classical.choice", "Quot.sound"}


def _d(names=("Y", "Delta", "Z"), parameter="theta", observation=None,
       model="cox_proportional_hazards", kind="cox_ph_score_operator"):
    t, e, x = names
    return {"estimand": {"kind": kind, "time": t, "event": e, "covariate": x,
                         "parameter": parameter},
            "model": {"kind": model, "observation": list(observation or names)}}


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


# ---------------------------------------------------------------------------
# candidates written by hand, for the mutants (the witness's own list)
# ---------------------------------------------------------------------------
def _candidate_ir(which="correct", names=("Y", "Delta", "Z"), theta="theta"):
    """``(ΔZ − Δ a(Y) + e^{Zθ}∫_{[0,Y]} (a − Z) dΛ) / Ĩ`` and its mutants, as IR."""
    T, D, X = (sp.Symbol(f"{n}_star", real=True) for n in names)
    th = sp.Symbol(theta, real=True)
    t = sp.Dummy("t", positive=True)
    L0, L1, L2, dL = (sp.Function(n) for n in ("L0", "L1", "L2", "dLambda"))
    M = L2 if which == "wrong_multiplier" else L0           # the information operator
    info = sp.Integral((L0(t, th) * L2(t, th) - L1(t, th) ** 2) * dL(t) / L0(t, th),
                       (t, 0, sp.oo))
    if which == "wrong_information":
        info = sp.Integral(L2(t, th) * dL(t), (t, 0, sp.oo))
    upper = sp.oo if which == "wrong_interval" else T
    e = sp.exp(X * th)
    if which == "no_projection":                             # ℓ̇/Ĩ
        num = D * X + sp.Integral(-X * e * dL(t), (t, 0, T))
    elif which == "sign_flip":                               # (ℓ̇ + B a*)/Ĩ
        num = D * X + D * L1(T, th) / M(T, th) \
            + sp.Integral((-X * M(t, th) - L1(t, th)) * dL(t) * e / M(t, th), (t, 0, T))
    else:                                                    # (ℓ̇ − B a*)/Ĩ, a* = L1/M
        num = D * X - D * L1(T, th) / M(T, th) \
            + sp.Integral((-X * M(t, th) + L1(t, th)) * dL(t) * e / M(t, th), (t, 0, upper))
    expr = num / info
    if which == "plus_jump":
        # + (1{Y <= 3/10} - 1/4)/20: a jump inside a quadrature piece of the witness law
        #
        expr = expr + sp.Rational(1, 20) * (sp.Heaviside(sp.Rational(3, 10) - T, 1)
                                            - sp.Rational(1, 4))
    if which == "outside_tangent":
        # + Δ Z 1{Y ≤ 1/2}: a martingale part ∫ z 1{t ≤ 1/2} dM whose integrand depends on
        # (t, z) jointly -- not θ z + a(t) -- so no model score; not even centred.
        expr = expr + D * X * sp.Heaviside(sp.Rational(1, 2) - T, 1)
    return from_sympy(expr, nuisance_names={"L0", "L1", "L2"}, param_names={theta},
                      measures=("Lambda",))


# ---------------------------------------------------------------------------
# the typed input and the derived tangent space
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d,match", [
    (_d(names=("Y", "Y", "Z")), "distinct"),
    (_d(parameter="Z"), "names a coordinate"),
    (_d(observation=("Y", "Delta", "Z", "W")), "observes exactly"),
    (_d(names=("Y", "Delta", "L0")), "score operator's own symbols"),
    (_d(parameter="s"), "score operator's own symbols"),
    (_d(model="nonparametric"), "go together"),
])
def test_the_typed_input_is_validated(d, match):
    with pytest.raises(SpecError, match=match):
        _spec(d)


def test_the_cox_model_kind_takes_no_other_estimand():
    d = {"estimand": {"kind": "mean", "of": "Y"},
         "model": {"kind": "cox_proportional_hazards", "observation": ["Y"]}}
    with pytest.raises(SpecError, match="go together"):
        _spec(d)


def test_the_tangent_space_is_derived_from_the_model():
    """The design: the model is declared, the tangent space is not."""
    from autoeif.tangent_space import CoxProportionalHazardsTangent, tangent_for

    s = _spec(_d())
    tan = s.model.tangent
    assert isinstance(tan, CoxProportionalHazardsTangent)
    assert not tan.is_full and tan.status == "TANGENT_PROVED"
    assert "derived from the model" in tan.describe()
    assert tan.formal_entry_point() == "candidate_isEIF_of_membership"
    with pytest.raises(ValueError, match="derived from the model"):
        tangent_for("cox_proportional_hazards", of="Y")
    with pytest.raises(SpecError, match="only meaningful"):
        ProblemSpec.from_dict({**_d(), "model": {"kind": "cox_proportional_hazards",
                                                 "observation": ["Y", "Delta", "Z"],
                                                 "generator": {"of": "Y"}}})
    assert s.estimand.parameter_name == "theta"


# ---------------------------------------------------------------------------
# the IR: a Stieltjes integral against a registered measure
# ---------------------------------------------------------------------------
def _stieltjes(upper, body=None, measure="Lambda", var=None):
    t = var or sp.Dummy("t", positive=True)
    Z = sp.Symbol("Z_star", real=True)
    th = sp.Symbol("theta", real=True)
    g = body(t) if body else (sp.Function("L1")(t, th) / sp.Function("L0")(t, th) - Z)
    return sp.Integral(g * sp.Function(f"d{measure}")(t), (t, 0, upper))


def _ir(expr, measures=("Lambda",)):
    return from_sympy(expr, nuisance_names={"L0", "L1", "L2"}, param_names={"theta"},
                      measures=measures)


def test_the_stieltjes_node_round_trips_and_hashes():
    Y = sp.Symbol("Y_star", real=True)
    closed = _ir(_stieltjes(Y))
    assert isinstance(closed, StieltjesIntegral) and closed.measure == "Lambda"
    assert serialize(closed).startswith("(stieltjes Lambda (icc (const 0/1) (obs Y))")
    assert "(bvar)" in serialize(closed)
    # alpha-equivalence: another integration variable, the same node and hash
    other = _ir(_stieltjes(Y, var=sp.Dummy("u", positive=True)))
    assert other == closed and candidate_hash(other) == candidate_hash(closed)
    # round trip through SymPy
    again = _ir(to_sympy(closed))
    assert serialize(again) == serialize(closed)
    # the half line is a different interval, another measure a different node
    half = _ir(_stieltjes(sp.oo))
    assert serialize(half).startswith("(stieltjes Lambda (ici (const 0/1))")
    assert candidate_hash(half) != candidate_hash(closed)
    gamma = _ir(_stieltjes(Y, measure="Gamma"), measures=("Lambda", "Gamma"))
    assert gamma.measure == "Gamma" and candidate_hash(gamma) != candidate_hash(closed)
    # the integrand is part of the content
    body2 = _ir(_stieltjes(Y, body=lambda t: sp.Function("L2")(t, sp.Symbol("theta",
                                                                           real=True))))
    assert candidate_hash(body2) != candidate_hash(closed)
    # a parameter or coordinate called t is not captured by the integration variable
    tpar = from_sympy(_stieltjes(Y, body=lambda t: sp.Symbol("t", real=True) * t),
                      param_names={"t"}, measures=("Lambda",))
    assert "(param t)" in serialize(tpar) and "(bvar)" in serialize(tpar)


_Y = sp.Symbol("Y_star", real=True)
_t = sp.Dummy("t", positive=True)
_dL = sp.Function("dLambda")


def _in_expectation():
    from autoeif.symbols import Expectation as SymE

    return _ir(SymE(_stieltjes(sp.Symbol("Y", real=True))))


@pytest.mark.parametrize("label,build,match", [
    ("unregistered measure",
     lambda: from_sympy(_stieltjes(_Y), nuisance_names={"L0", "L1"},
                        param_names={"theta"}),
     "whole domain"),
    ("two increments", lambda: _ir(_stieltjes(_Y, body=lambda t: _dL(t))),
     "exactly once"),
    ("shifted increment", lambda: _ir(sp.Integral(_dL(_t + 1), (_t, 0, _Y))),
     "not read at the integration variable"),
    ("limit mentions the variable", lambda: _ir(sp.Integral(_dL(_t), (_t, 0, _t + 1))),
     "mentions"),
    ("nested", lambda: _ir(_stieltjes(_Y, body=lambda t: _stieltjes(t))), "exactly once"),
    ("inside an expectation", _in_expectation, "expectation body"),
])
def test_malformed_stieltjes_integrals_are_refused(label, build, match):
    with pytest.raises(UnsupportedConstruct, match=match):
        build()


def test_stieltjes_limits_must_be_provably_ordered():
    """The IR (and Lean, and the numerical layer) read [a, b] as a
    set, SymPy as an oriented integral; the two agree only when the limits are ordered
    (or, for C02's [0, Y], because the registered measure lives on [0, ∞) without atoms)."""
    Z = sp.Symbol("Z_star", real=True)
    for lo, hi in ((_Y, 0), (Z, _Y), (2, 1), (_Y + 1, _Y)):
        with pytest.raises(UnsupportedConstruct, match="not provably ordered"):
            _ir(sp.Integral(_dL(_t), (_t, lo, hi)))
    for lo, hi in ((0, _Y), (0, 1), (_Y, _Y + 1)):
        assert isinstance(_ir(sp.Integral(_dL(_t), (_t, lo, hi))), StieltjesIntegral)
    assert isinstance(_ir(sp.Integral(_dL(_t), (_t, _Y, sp.oo))), StieltjesIntegral)


def test_the_node_guards_its_own_scope():
    with pytest.raises(UnsupportedConstruct, match="limit"):
        StieltjesIntegral("Lambda", Const(1), BoundVar(), Obs("Y"))
    with pytest.raises(UnsupportedConstruct, match="pointwise"):
        StieltjesIntegral("Lambda", Expectation(Obs("Y")), Const(0), Obs("Y"))
    with pytest.raises(UnsupportedConstruct, match="pointwise"):
        StieltjesIntegral("Lambda", StieltjesIntegral("Lambda", Const(1), Const(0)),
                          Const(0))
    with pytest.raises(UnsupportedConstruct, match="identifier"):
        StieltjesIntegral("d Lambda", Const(1), Const(0))
    node = StieltjesIntegral("Lambda", Nuisance("L0", (BoundVar(), Obs("Z"))), Const(0))
    assert any("integrability" in o for o in node.obligations())
    with pytest.raises(UnsupportedConstruct, match="outside"):
        to_sympy(BoundVar())


# ---------------------------------------------------------------------------
# the typed derivation, and its independent falsifier at laws OF the model
# ---------------------------------------------------------------------------
def test_the_typed_derivation_prints_the_two_stieltjes_integrals():
    res = _run(_d())
    # The Cox model has no finite law, so
    # membership in its tangent is NOT_CHECKED; without a Lean membership proof
    # the output gate withholds the candidate even though the continuous
    # model-score check passes. The derivation itself is examined below on the
    # CHECKED candidate.
    assert res.numerical_continuous.status == "PASS"
    assert res.candidate_node is None
    assert res.verdict == Verdict.REQUIRED_CHECKS_INCOMPLETE
    assert res.candidate_withheld["reason_codes"] == ["TANGENT_NOT_CHECKED"]
    ir = checked_candidate_ir(res)
    assert "(stieltjes Lambda (icc (const 0/1) (obs Y))" in ir
    assert "(stieltjes Lambda (ici (const 0/1))" in ir
    for k in ("L0", "L1", "L2"):
        assert f"(nuisance {k} (bvar) (param theta))" in ir
    assert "(nuisance L1 (obs Y) (param theta))" in ir
    assert checked_candidate(res) == _candidate_ir("correct")
    contract = res.dependency_contract
    assert contract["available"] and contract["sources"] == ["law:P"]
    assert ["dLambda", "law"] in contract["by_head"]


def test_the_exact_layer_declares_itself_inapplicable_and_the_model_layer_passes():
    res = _run(_d())
    assert res.numerical.status == "UNSUPPORTED"
    assert "atomless" in res.numerical.reason and "cox_score_root" in res.numerical.reason
    cont = res.numerical_continuous
    assert cont.status == "PASS", cont.to_dict()
    assert set(cont.laws) == {"witness", "three-level", "uneven"}
    assert cont.n_directions >= 30
    assert cont.max_derivative_error < 1e-9 and cont.max_mean_zero_error < 1e-9
    assert cont.max_relative_error < 1e-6                    # membership residual
    assert res.tangent.membership == "NOT_CHECKED"
    assert res.tangent.projection_laws == "NOT_CHECKED"


@pytest.mark.parametrize("which", ["no_projection", "sign_flip", "wrong_multiplier",
                                   "wrong_information", "wrong_interval",
                                   "outside_tangent"])
def test_the_model_layer_refutes_each_mutant(which):
    from autoeif.numeric_cox import verify_cox_continuous

    s = _spec(_d())
    assert verify_cox_continuous(s, _candidate_ir("correct")).status == "PASS"
    res = verify_cox_continuous(s, _candidate_ir(which))
    assert res.status == "FAIL", (which, res.to_dict())
    if which == "outside_tangent":
        assert any("not in the model's tangent space" in f for f in res.failures)


def test_the_model_layer_checks_its_own_law():
    """A law whose censoring density does not integrate to one is caught as the
    falsifier's own error, before any candidate is judged."""
    from autoeif.numeric_cox import ExponentialCensoring, default_cox_laws, verify_cox_continuous

    class _Broken(ExponentialCensoring):
        def density(self, y, j):
            return 1.1 * super().density(y, j)

    law = default_cox_laws()[1]
    bad = dataclasses.replace(law, censoring=_Broken(rates=law.censoring.rates))
    res = verify_cox_continuous(_spec(_d()), _candidate_ir("correct"), laws=[bad])
    assert res.status == "NUMERICAL_ERROR", res.to_dict()


def test_the_witness_law_is_the_lean_witness():
    """L0 = 3/2 − t, L1 = L2 = 1 − 3t/4 on [0, 1] (CoxScoreOperatorWitness.lean)."""
    from autoeif.numeric_cox import witness_law

    law = witness_law()
    s = np.linspace(0.0, 1.0, 11)
    th = math.log(2.0)
    assert np.allclose(law.L(0, s, th), 1.5 - s)
    assert np.allclose(law.L(1, s, th), 1.0 - 0.75 * s)
    assert np.allclose(law.L(2, s, th), 1.0 - 0.75 * s)
    assert abs(float(np.sum(law.observation_points(48)["W"])) - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# the registered symbols: the Python definitions are the Lean ones
# ---------------------------------------------------------------------------
def _registered_field(name: str) -> str:
    prelude = (PROOFS / "CoxScoreOperator.lean").read_text(encoding="utf-8")
    struct = prelude.split("structure Registered", 1)[1].split("Lam_def", 1)[0]
    m = re.search(rf"\n  {re.escape(name)} : ∀ s, L\d s θ = ∫ ω, (.*?) ∂P", struct)
    assert m, name
    return m.group(1)


def _lean_body_to_sympy(text: str) -> sp.Expr:
    t = text.replace("atRisk s (Y ω)", "Heaviside(Y - s, 1)")
    t = t.replace("Real.exp (θ * Z ω)", "exp(theta*Z)").replace("Z ω", "Z")
    t = t.replace("^", "**")
    names = {n: sp.Symbol(n) for n in ("Y", "Z", "s", "theta")}
    names["Heaviside"] = sp.Heaviside
    names["exp"] = sp.exp
    return sp.sympify(t, locals=names)


def test_the_python_definitions_are_the_lean_definitions():
    """`L_k(s, θ) = E[1{Y ≥ s} Z^k e^{θZ}]` registered for the typed kind, and the
    prelude's `Registered.L*_def`, read off its text: the same closed risk set."""
    from autoeif.survival_targets import cox_score_operator_target
    from autoeif.symbols import reset_registry

    reset_registry()
    _cm, regs = cox_score_operator_target("Y", "Delta", "Z", "theta")
    s, th = sp.Symbol("s"), sp.Symbol("theta")
    for k, nuis in enumerate(regs):
        body = nuis.expr.target
        py = body.xreplace({nuis.params[0]: s, nuis.params[1]: th})
        py = py.xreplace({v: sp.Symbol(v.name) for v in py.free_symbols})
        lean = _lean_body_to_sympy(_registered_field(f"L{k}_def"))
        assert sp.simplify(py - lean) == 0, (k, py, lean)
    # not vacuous: the open risk set 1{Y > s} is a different definition
    open0 = py.xreplace({sp.Heaviside(sp.Symbol("Y") - s, 1):
                         sp.Heaviside(sp.Symbol("Y") - s, 0)})
    assert open0 != py
    reset_registry()


def test_the_estimands_declarations_are_the_preludes():
    """`Registered.ellDot_code` / `scoreOp_code` say what the prelude's ℓ̇ and B are;
    the estimand's score and operator, rendered, are those formulas (the certificate
    proves them a.s. equal to the generators; here the texts are compared)."""
    from autoeif.formal import cox_score_operator_codegen as coc
    from autoeif.formal.lean_codegen import lean_lambda

    s = _spec(_d())
    score, apply = coc.estimand_objects(s)
    co = coc._coords(s)
    # ℓ̇ = Δ Z − Z e^{θZ} Λ(Y): the three factors of the second term and the first
    lean_score = lean_lambda(score, coords=co)
    for piece in ("((obs_Delta ω) * (obs_Z ω))", "(-1 : ℝ)", "(Lam (obs_Y ω))",
                  "(Real.exp ((obs_Z ω) * (obs_theta)))"):
        assert piece in lean_score, (piece, lean_score)
    assert serialize(score) == ("(+ (* (const -1/1) (exp (* (obs Z) (param theta))) "
                                "(nuisance Lambda (obs Y)) (obs Z)) (* (obs Delta) (obs Z)))")
    # B a = Δ a(Y) − e^{θZ} ∫_{[0,Y]} a dΛ
    assert serialize(apply) == ("(+ (* (const -1/1) (exp (* (obs Z) (param theta))) "
                                "(stieltjes Lambda (icc (const 0/1) (obs Y)) "
                                "(nuisance a (bvar)))) (* (nuisance a (obs Y)) (obs Delta)))")
    lean_apply = lean_lambda(apply, coords=co)
    assert "(∫ t in Set.Icc (0 : ℝ) (obs_Y ω), (a t) ∂Λ)" in lean_apply, lean_apply
    prelude = (PROOFS / "CoxScoreOperator.lean").read_text(encoding="utf-8")
    assert "ellDot Λ θ Y D Z ω = D ω * Z ω - Z ω * Real.exp (θ * Z ω) * Lam (Y ω)" in prelude
    assert ("scoreOp Λ θ Y D Z a ω\n      = D ω * a (Y ω) - Real.exp (θ * Z ω) * "
            "∫ t in Set.Icc 0 (Y ω), a t ∂Λ") in prelude


# ---------------------------------------------------------------------------
# the lift of C02's own input
# ---------------------------------------------------------------------------
def _c02():
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import C02_cox_beta_score_operator as c02

    reset_registry()
    return c02._build()


def test_c02_lifts_with_its_roles():
    from autoeif.lift import lift_dsl_estimand

    lift = lift_dsl_estimand(_c02().estimand)
    assert lift.kind == "cox_ph_score_operator"
    assert lift.spec_dict["estimand"] == {"kind": "cox_ph_score_operator", "time": "Y",
                                          "event": "Delta", "covariate": "Z",
                                          "parameter": "theta"}
    assert lift.spec_dict["model"]["kind"] == "cox_proportional_hazards"
    assert any("exactly one of six" in c for c in lift.checks)


def test_c02s_derivation_aligns_with_the_typed_candidate():
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive

    b = _c02()
    lift = lift_dsl_estimand(b.estimand)
    res = _derive(b.estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    align = align_candidates(lift, res.raw, dict(res.density_bindings or {}),
                             checked_candidate_sympy(pres))
    assert align["aligned"], align
    assert serialize(checked_candidate(pres)) == checked_candidate_ir(_run(_d()))


def _variant(kind):
    """C02's input with one thing changed."""
    from autoeif.dsl import EfficientScoreEstimand
    from autoeif.symbols import reset_registry
    from autoeif.tangent.operators.cox import CoxScoreOperator, cox_ph_model

    reset_registry()
    if kind == "renamed_hazard":
        return cox_ph_model(Lambda_name="H").estimand
    cm = cox_ph_model()
    est = cm.estimand
    if kind == "subclass":
        class _Twisted(CoxScoreOperator):
            def info_inv_apply(self, a):
                return a / self.L2(self.s, self.theta)
        op = _Twisted(theta=cm.theta, Y=cm.Y, Delta=cm.Delta, Z=cm.Z)
        return EfficientScoreEstimand(parameter=cm.theta, tangent_space=op.to_tangent_space(),
                                      score_expr=cm.score_expr, nuisance_score_operator=op)
    if kind == "wrong_score":
        return EfficientScoreEstimand(parameter=cm.theta, tangent_space=est.tangent_space,
                                      score_expr=-cm.score_expr,
                                      nuisance_score_operator=cm.score_operator)
    if kind == "other_parameter":
        beta = sp.Symbol("beta", real=True)
        return EfficientScoreEstimand(parameter=beta, tangent_space=est.tangent_space,
                                      score_expr=cm.score_expr,
                                      nuisance_score_operator=cm.score_operator)
    raise ValueError(kind)


@pytest.mark.parametrize("kind,match", [
    ("subclass", "not exactly the Cox model's"),
    ("renamed_hazard", "typed kind's"),
    ("wrong_score", "role assignments"),
    ("other_parameter", "scalar θ"),
])
def test_the_lift_refuses_other_shapes(kind, match):
    from autoeif.lift import LiftRefused, lift_dsl_estimand

    with pytest.raises(LiftRefused, match=match):
        lift_dsl_estimand(_variant(kind))


def test_c01_is_still_c01():
    """The new recogniser takes nothing from C01: its ImplicitEstimand is refused by it
    and lifted, as before, as the Cox score root."""
    from autoeif.lift import lift_dsl_estimand
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import C01_cox_beta_ift as c01

    reset_registry()
    assert lift_dsl_estimand(c01.build().estimand).kind == "cox_score_root"


# ---------------------------------------------------------------------------
# the route (no kernel)
# ---------------------------------------------------------------------------
def test_the_route_is_selected_only_for_its_kind_and_declines_a_name_clash(monkeypatch):
    from autoeif import nl
    from autoeif.formal import cox_score_operator_codegen as coc
    from autoeif.formal.lean_names import Reservations

    s = _spec(_d())
    node = checked_candidate(_run(_d()))
    assert isinstance(R.select_route(s, node), R.CoxScoreOperatorRoute)
    other = ProblemSpec.from_dict(nl.EXAMPLE_SPECS["mar_mean"])
    assert not R.CoxScoreOperatorRoute().applies(other, node)
    assert "score operator" in R.CoxScoreOperatorRoute().why_not(other, node)
    assert coc.name_clash(s) is None
    twin = _spec(_d(names=("h", "obs_h", "Z")))
    assert coc.name_clash(twin) is None
    assert (coc.names(twin)["lean"]["t"], coc.names(twin)["lean"]["d"]) == ("obs_h",
                                                                          "obs_obs_h")
    monkeypatch.setattr(coc, "_NAMES", Reservations(
        coc._placeholder_text, coc._PLACEHOLDERS.values(), extra=coc._RESERVED | {"obs_h"},
        patterns=(r"e\d+",)))
    assert "both render" in coc.name_clash(twin)
    assert not R.CoxScoreOperatorRoute().applies(twin, node)


def test_the_artifact_states_both_forms_and_assumes_nothing_about_the_candidate():
    from autoeif.assumptions import check_not_circular
    from autoeif.formal.runner import _scan_source

    s = _spec(_d())
    art = R.CoxScoreOperatorRoute().generate(s, checked_candidate(_run(_d())))
    text = "\n".join(art.assumptions)
    check_not_circular(art.assumptions)
    for tag in ("[model_form]", "[tangent_space]", "[derivative]", "[printed_model]",
                "[observed_data_form]", "[nuisance_identities]"):
        assert tag in text, tag
    for field in ("`density`", "`Z_bdd`", "`D_bin`", "`Λ_noAtoms`", "`info_ne`",
                  "`VdVPrintedCond.effInfo_pos`", "`cox_full_isEIF_ref`",
                  "`generator_isQMDModelScore`", "`existsUnique_thetaCoord_closed`",
                  "`exists_thetaCoord_ref`", "`thetaCoord_unique_ref`",
                  "`generator_isQMDAlong`"):
        assert field in text, field
    # Every form states that the θ-coordinate exists and is
    # unique (no form can hold vacuously), and forms (1)-(2) that θ moves as θ + t along
    # the θ-generator's submodel and stays put along the nuisance generators'
    et = art.expected_type
    assert et.count("∃! dψ") == 3, et.count("∃! dψ")
    assert et.count("IsQMDModelScoreAlong P obs_Y obs_Delta obs_Z obs_theta") == 4
    assert et.count("(fun t => obs_theta + t)") == 2
    assert et.count("(fun _ => obs_theta)") == 2
    assert "dψ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1 ∧" in et
    # the design: both forms state the bounds on Δ and Z almost surely
    model = next(a for a in art.assumptions if a.startswith("[model_form]"))
    observed = next(a for a in art.assumptions if a.startswith("[observed_data_form]"))
    assert "ALMOST SURELY" in model and "ALMOST SURELY" in observed
    assert "EVERY outcome" not in text and "every outcome" not in text
    sc = art.scope
    assert (sc.candidate_representation, sc.candidate_membership, sc.tangent_connection,
            sc.functional_derivative_lean) == ("PROVED", "PROVED", "PROVED", "NONE")
    assert len(art.candidate_binding) == 4
    assert art.candidate_binding[1].lstrip().startswith("∀ {Ω : Type*}")
    assert "thetaScore" in art.candidate_binding[1]
    assert "scoreOperator" in art.candidate_binding[2]
    # the whole certificate -- the inlined complement and the prelude included --
    # is in the restricted certificate language, and nothing assumes the candidate
    assert _scan_source(art.source) is None
    assert "sorry" not in art.source
    for form in ("VdVModel.cox_vdv_full", "VdVPrintedCond.cox_full",
                 "cox_full_isEIF_ref"):
        assert form in art.source


# ---------------------------------------------------------------------------
# the StatLean complement: one copy in the repository, inlined byte for byte
# ---------------------------------------------------------------------------
_EXT_NEEDED = (
    "StatLean.AsymptoticStatistics.ForMathlib.TopologicalClosureExtension",
    "StatLean.AsymptoticStatistics.Efficiency.TangentSpaceClosure",
    "StatLean.AsymptoticStatistics.ForMathlib.SqrtDensityCalculus",
    "StatLean.AsymptoticStatistics.DQM.DensityCurve",
    "StatLean.AsymptoticStatistics.DQM.QMDPathOfDifferenceQuotient",
    "StatLean.AsymptoticStatistics.DQM.QMDPathOfDominatedDerivative",
)


def _without_imports(text: str) -> str:
    return "".join(ln for ln in text.splitlines(keepends=True)
                   if not re.match(r"^import\s+\S+\s*$", ln.rstrip("\n")))


def test_the_complement_is_eight_modules_and_the_full_file_needs_six():
    from autoeif.formal.statlean_ext import closure, imports_of, is_ext_module

    files = sorted(p.relative_to(EXT).as_posix() for p in EXT.rglob("*.lean"))
    assert len(files) == 8, files
    full = (PROOFS / "CoxScoreOperatorFull.lean").read_text(encoding="utf-8")
    ext = [m for m in imports_of(full) if is_ext_module(m)]
    assert ext == ["StatLean.AsymptoticStatistics.DQM.QMDPathOfDominatedDerivative",
                   "StatLean.AsymptoticStatistics.Efficiency.TangentSpaceClosure"]
    order = closure(ext)
    assert set(order) == set(_EXT_NEEDED)
    pos = {m: i for i, m in enumerate(order)}
    assert pos["StatLean.AsymptoticStatistics.DQM.DensityCurve"] < \
        pos["StatLean.AsymptoticStatistics.DQM.QMDPathOfDifferenceQuotient"] < \
        pos["StatLean.AsymptoticStatistics.DQM.QMDPathOfDominatedDerivative"]
    assert pos["StatLean.AsymptoticStatistics.ForMathlib.TopologicalClosureExtension"] < \
        pos["StatLean.AsymptoticStatistics.Efficiency.TangentSpaceClosure"]


def test_the_certificate_inlines_the_complement_byte_for_byte():
    from autoeif.formal.statlean_ext import inlined_blocks, module_relpath

    art = R.CoxScoreOperatorRoute().generate(_spec(_d()), checked_candidate(_run(_d())))
    blocks = inlined_blocks(art.source)
    assert set(blocks) == {module_relpath(m) for m in _EXT_NEEDED}
    for path, body in blocks.items():
        repo = (EXT / path).read_text(encoding="utf-8")
        assert body == _without_imports(repo), path
    # no import of an ext module survives, and the pinned imports are hoisted
    imports = re.findall(r"^import\s+(\S+)$", art.source, re.M)
    assert not [m for m in imports if m.startswith("StatLean.AsymptoticStatistics.DQM")
                or m.startswith("StatLean.AsymptoticStatistics.Efficiency")
                or ".ForMathlib.TopologicalClosure" in m or ".ForMathlib.SqrtDensity" in m]
    for m in ("StatLean.AsymptoticStatistics.Core.Pathwise",
              "StatLean.AsymptoticStatistics.Core.QMDPath",
              "Mathlib.Analysis.Normed.Module.HahnBanach"):
        assert m in imports, m
    assert len(imports) == len(set(imports))
    # every import precedes everything else
    first_block = art.source.index("-- statlean_ext BEGIN")
    assert all(art.source.index(f"import {m}\n") < first_block for m in imports)


def test_the_certificate_embeds_the_full_file():
    """The Full file, minus its import lines and its own `#print axioms` lines, is in
    the certificate verbatim (the axioms are read from the kernel by the audit)."""
    full = (PROOFS / "CoxScoreOperatorFull.lean").read_text(encoding="utf-8")
    body = "\n".join(ln for ln in full.split("\n")
                     if not ln.startswith("import ") and not ln.startswith("#print axioms"))
    art = R.CoxScoreOperatorRoute().generate(_spec(_d()), checked_candidate(_run(_d())))
    assert body in art.source


_LAST_IMPORT = "import Mathlib.Analysis.Calculus.ParametricIntegral\n"
_CONTRIB = ("import StatLean.AsymptoticStatistics.DQM.QMDPathOfDominatedDerivative\n"
            "import StatLean.AsymptoticStatistics.Efficiency.TangentSpaceClosure\n")
_W_IMPORTS = ("import Mathlib.MeasureTheory.Measure.Lebesgue.Basic\n"
              "import Mathlib.MeasureTheory.Integral.Bochner.Set\n"
              "import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus\n")


def test_the_witnesses_embed_the_prelude_byte_for_byte():
    """The witness, the certificate mock and the full witness instantiate the very
    prelude the certificate inlines (with their added imports); the printed-model
    witness embeds the whole Full file verbatim."""
    pre = (PROOFS / "CoxScoreOperator.lean").read_text(encoding="utf-8")
    assert pre.count(_LAST_IMPORT) == 1
    read = {n: (PROOFS / f"{n}.lean").read_text(encoding="utf-8")
            for n in ("CoxScoreOperatorFull", "CoxScoreOperatorWitness",
                      "CoxScoreOperatorCertMock", "CoxScoreOperatorFullWitness",
                      "CoxScoreOperatorPrintedWitness")}
    assert read["CoxScoreOperatorFull"].startswith(
        pre.replace(_LAST_IMPORT, _LAST_IMPORT + _CONTRIB, 1))
    assert read["CoxScoreOperatorWitness"].startswith(
        pre.replace(_LAST_IMPORT, _LAST_IMPORT + _W_IMPORTS, 1) + "\n")
    assert read["CoxScoreOperatorCertMock"].startswith(pre + "\n")
    assert read["CoxScoreOperatorFullWitness"].startswith(
        pre.replace(_LAST_IMPORT, _LAST_IMPORT + _W_IMPORTS + _CONTRIB, 1))
    assert read["CoxScoreOperatorPrintedWitness"].startswith(read["CoxScoreOperatorFull"]
                                                             + "\n")
    for name, text in read.items():
        for bad in ("sorry", "admit"):
            assert not re.search(rf"(?<![A-Za-z_]){bad}(?![A-Za-z_])", text), (name, bad)
        assert not re.search(r"^\s*axiom\s", text, re.M), name


def test_the_witnesses_are_in_the_certificate_language():
    """What the Lean tests below hand to the runner: each witness, made
    self-contained the way the certificate is, passes the source scan."""
    from autoeif.formal.runner import _scan_source
    from autoeif.formal.statlean_ext import inlined_blocks, self_contained

    for name in ("CoxScoreOperatorWitness", "CoxScoreOperatorFullWitness",
                 "CoxScoreOperatorPrintedWitness"):
        text = (PROOFS / f"{name}.lean").read_text(encoding="utf-8")
        sc = self_contained(text)
        assert _scan_source(sc) is None, name
        blocks = inlined_blocks(sc)
        assert bool(blocks) == ("StatLean.AsymptoticStatistics.DQM" in text), name
        for path, body in blocks.items():
            assert body == _without_imports((EXT / path).read_text(encoding="utf-8")), path


def test_the_witnesses_prove_what_the_report_says():
    tails = {n: (PROOFS / f"{n}.lean").read_text(encoding="utf-8")
             for n in ("CoxScoreOperatorWitness", "CoxScoreOperatorFullWitness",
                       "CoxScoreOperatorPrintedWitness")}
    for name in ("witness_vdv", "witness_vdv_isEIF", "witness_no_projection_fails",
                 "witness_sign_flip_fails", "witness_wrong_operator_fails",
                 "witness_mutations_refuted", "witness_cens_score_ne_zero",
                 "witness_cens_score_not_mem_tangent", "witness_code_adjoint_rule_fails",
                 "witness_obsLaw", "witness_obs_isEIF", "witness_registered",
                 "witness_model_form"):
        assert f"theorem {name}" in tails["CoxScoreOperatorWitness"], name
    for name in ("witness_vdv_full", "witness_cens_score_isQMD", "witness_obsLaw",
                 "witness_obs_isEIF", "witness_registered", "witness_model_form_full"):
        assert f"theorem {name}" in tails["CoxScoreOperatorFullWitness"], name
    for name in ("witness_vdvPrintedCond", "witness_effInfo_pos", "witness_cox_full",
                 "witness_obsLaw"):
        assert f"theorem {name}" in tails["CoxScoreOperatorPrintedWitness"], name
    # the design: the observed-data law states the bounds on Δ and Z almost surely,
    # and the witnesses instantiate those fields as such
    pre = (PROOFS / "CoxScoreOperator.lean").read_text(encoding="utf-8")
    law = pre.split("structure CoxScoreLaw ", 1)[1].split("structure CoxScoreLawPW ", 1)[0]
    assert "D_bin : ∀ᵐ ω ∂P, D ω = 0 ∨ D ω = 1" in law
    assert "Z_bdd : ∀ᵐ ω ∂P, |Z ω| ≤ K" in law
    for name in ("CoxScoreOperatorWitness", "CoxScoreOperatorFullWitness"):
        obs = tails[name].split("theorem witness_obsLaw", 1)[1].split("\n\n", 1)[0]
        assert "D_bin := Filter.Eventually.of_forall Dw_bin" in obs, name
        assert "Z_bdd := Filter.Eventually.of_forall abs_Zw_le" in obs, name


# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------
def _check(art, tmp_path, name, binding=None, source=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(source or art.source, art.theorem_name, tmp_path / name, timeout=3000,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          required_modules=R.CoxScoreOperatorRoute.required_statlean_modules,
                          prelude_pins=getattr(art, "prelude_pins", ()))


_RENAMED = _d(names=("t", "h", "a"), parameter="Lam")
#: Coordinates named like the generator's own identifiers and like a Lean token and a
#: keyword: every user name is spelled obs_<name>.
_GENERATED = _d(names=("using", "candidate", "e0"), parameter="at")


@lean_available
@pytest.mark.parametrize("d", [_d(), _RENAMED, _GENERATED],
                         ids=["default", "renamed_reserved", "generated_identifiers_and_tokens"])
def test_the_certificate_verifies_bound(d, tmp_path):
    """Both forms in one headline: the model form (with the printed-model corollary)
    and the observed-data form; the candidate, the θ-score and the score operator
    pinned outside the artifact."""
    s = _spec(d)
    art = R.CoxScoreOperatorRoute().generate(s, checked_candidate(_run(d)))
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= STANDARD


@lean_available
@pytest.mark.parametrize("which", ["no_projection", "sign_flip", "wrong_multiplier"])
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    """The witness's mutants (CoxScoreOperatorWitness.lean proves each is not the
    EIF at its law): the certificate does not check for them."""
    s = _spec(_d())
    art = R.CoxScoreOperatorRoute().generate(s, _candidate_ir(which))
    res = _check(art, tmp_path, f"{which}.lean")
    assert res.status == "PROOF_FAILED", (which, res.to_dict())
    # The refusal is the generated binding of the candidate, not the prelude or the
    # inlined complement failing to compile: every error lies in the generated
    # section (on no_projection: the two `unsolved goals` of
    # `rendered_eq_printed`).
    start = art.source.splitlines().index("namespace AutoEIF.Generated") + 1
    lines = [int(m.group(1)) for m in re.finditer(
        r":(\d+):\d+: error", (res.stdout or "") + "\n" + (res.stderr or ""))]
    assert lines and min(lines) > start, (which, start, lines)


@lean_available
def test_a_comment_wrapped_prelude_copy_is_refused(tmp_path):
    """C02: the `Registered` prelude inside a block
    comment, then a live copy whose law carries an extra field with a default.
    The opener is `/- ` with a space (a docstring right after `/-` would open
    nothing), so the
    file COMPILES; only the reference check can refuse it, and it must, as
    REJECTED with the prelude-reference reason."""
    import test_prelude_pinning_lean as P

    s = _spec(_d())
    art = R.CoxScoreOperatorRoute().generate(s, checked_candidate(_run(_d())))
    (pin,) = [p for p in art.prelude_pins if p.source.endswith("/CoxScoreOperatorFull.lean")]
    raw = art.source.encode("utf-8")
    blk = raw[pin.offset:pin.offset + pin.length].decode("utf-8")
    start = blk.index("structure Registered ")
    anchor = "  origin : Λ (Set.Iio 0) = 0\n"
    at = blk.index(anchor, start)
    # A field WITH A DEFAULT: `Registered.congr_ae` builds an instance field by
    # field (`origin := r.origin`), so a field without one (`False`) stops the
    # file compiling (PROOF_FAILED). `Registered` is a
    # `Prop` structure, so the field must be a proof. The law then differs from
    # the reference's as a declaration, which the reference check must refuse.
    bad_block = blk[:at] + anchor + "  zz_extra : True := trivial\n" + blk[at + len(anchor):]
    bad = P.comment_wrap_source(art.source, pin, bad_block)
    assert bad != art.source
    assert blk.count("structure Registered ") >= 1
    # The wrap really opened a comment: the live source has the law once.
    from autoeif.formal.runner import strip_comments

    assert strip_comments(bad).count("structure Registered ") == 1
    res = _check(art, tmp_path, "c02_wrap.lean", source=bad)
    assert res.status == "REJECTED" and res.reason.startswith("prelude reference"), res.to_dict()
    assert not res.candidate_bound and not res.derivative_bound and not res.type_checked


@lean_available
@pytest.mark.parametrize("tamper", ["candidate", "thetaScore", "scoreOperator"])
def test_a_tampered_binding_is_refused(tamper, tmp_path):
    s = _spec(_d())
    art = R.CoxScoreOperatorRoute().generate(s, checked_candidate(_run(_d())))
    b = list(art.candidate_binding)
    if tamper == "candidate":
        b[0] = b[0].replace("(obs_Delta ω) * (obs_Z ω)", "(obs_Delta ω) * (obs_Delta ω)", 1)
    elif tamper == "thetaScore":
        b[1] = b[1].replace("(Lam (obs_Y ω))", "(Lam (obs_Y ω)) * (2 : ℝ)", 1)
    else:
        b[2] = b[2].replace("(a (obs_Y ω))", "(a (obs_Y ω)) * (obs_Z ω)", 1)
    assert tuple(b) != art.candidate_binding
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()


@lean_available
@pytest.mark.parametrize("name,theorems", [
    ("CoxScoreOperatorWitness", ("witness_vdv_isEIF", "witness_mutations_refuted",
                                 "witness_cens_score_not_mem_tangent", "witness_obsLaw",
                                 "witness_obs_isEIF", "witness_registered",
                                 "witness_model_form")),
    ("CoxScoreOperatorFullWitness", ("witness_vdv_full", "witness_cens_score_isQMD",
                                     "witness_obsLaw", "witness_obs_isEIF",
                                     "witness_registered", "witness_model_form_full")),
    ("CoxScoreOperatorPrintedWitness", ("witness_vdvPrintedCond", "witness_cox_full",
                                        "witness_obsLaw")),
])
def test_the_witnesses_compile_with_standard_axioms(name, theorems, tmp_path):
    """Non-vacuity: each hypothesis set is satisfied by a law, and the mutants fail
    there. The files that import the complement are made self-contained the way the
    certificate is (the complement inlined)."""
    from autoeif.formal.runner import check_artifact, parse_axioms
    from autoeif.formal.statlean_ext import self_contained

    source = self_contained((PROOFS / f"{name}.lean").read_text(encoding="utf-8"))
    ns = ("AutoEIF.CoxScoreOperator.PrintedWitness" if name.endswith("PrintedWitness")
          else "AutoEIF.CoxScoreOperator.Witness")
    head = f"{ns}.{theorems[0]}"
    res = check_artifact(source, head, tmp_path / f"{name}.lean", timeout=3000)
    assert res.status == "VERIFIED", f"{res.status} — {res.reason}\n{res.stderr[-2000:]}"
    assert set(res.axioms) <= STANDARD
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in theorems:
        axioms = parse_axioms(out, f"{ns}.{thm}")
        assert axioms is not None and set(axioms) <= STANDARD, (thm, axioms)


@lean_available
def test_c02_reaches_a_template_defined_certificate_through_the_lift():
    """C02 compiles no derivative, so it is certified relative to its estimand
    TEMPLATE (scope contract 3) and never relative to a compiled derivative."""
    from autoeif.lift import lift_dsl_estimand, run_lifted

    lift = lift_dsl_estimand(_c02().estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    assert f.candidate_bound and f.derivative_bound and f.type_checked
    assert pres.verdict == Verdict.FORMALLY_VERIFIED, (pres.verdict, pres.warnings)
    assert pres.numerical_continuous.status == "PASS"
    scope = pres.proof_scope
    assert scope.retained_derivative_binding == "ESTIMAND_TEMPLATE_BY_DESIGN"
    assert scope.certified_eif_relative_to_estimand_template
    assert not scope.certified_eif_relative_to_compiled_derivative
    assert scope.certification_basis == "ESTIMAND_TEMPLATE"
    assert pres.retained_derivative_binding["template_contract"].startswith("tamper-checked")
    assert serialize(checked_candidate(pres)) == checked_candidate_ir(_run(_d()))


def test_a_candidate_ir_helper_matches_the_derivation():
    """The hand-written candidate used for the mutants is the derivation's, so each
    mutant differs from the derived candidate in exactly its named way."""
    assert _candidate_ir("correct") == checked_candidate(_run(_d()))
    assert all(_candidate_ir(w) != _candidate_ir("correct")
               for w in ("no_projection", "sign_flip", "wrong_multiplier",
                         "wrong_information", "wrong_interval", "outside_tangent"))
    assert isinstance(_candidate_ir("correct"), IRNode)


# ---------------------------------------------------------------------------
# the report says how this route's derivative is bound
# ---------------------------------------------------------------------------
def test_the_report_does_not_call_a_template_derivative_compiled():
    from autoeif import report as report_mod
    from autoeif.formal.routes import ALL_ROUTES, derivative_binding_of
    from autoeif.formal.runner import LeanResult
    from autoeif.formal.scope import ProofScope
    from autoeif.numeric import NumericalResult
    from autoeif.pipeline import PipelineResult

    assert derivative_binding_of("cox_score_operator") == "estimand_template"
    assert {r.name for r in ALL_ROUTES if r.derivative_binding != "compiled"} == {
        "cox_score_operator"}

    def rendered(route: str) -> str:
        out = PipelineResult(spec=_spec(_d()), verdict="", route=route,
                             formal=LeanResult(status="VERIFIED", theorem="cert",
                                               returncode=0, candidate_bound=True,
                                               derivative_bound=True))
        out.proof_scope = ProofScope()
        out.numerical = NumericalResult(status="UNSUPPORTED")
        out.candidate_latex = r"\phi"
        out.candidate_ir = "(obs Y)"
        out.candidate_sha = "0" * 64
        return report_mod.to_markdown(out)

    text = rendered("cox_score_operator")
    assert "no computer-algebra representer" in text
    assert "is the one AutoEIF compiled" not in text
    # the control: a compiled-representer route keeps its sentence
    assert "is the one AutoEIF compiled" in rendered("mar_mean_library_adapter")


# ---------------------------------------------------------------------------
# the model layer's tolerance and unevaluable laws
# ---------------------------------------------------------------------------
def test_a_jump_inside_a_quadrature_piece_cannot_widen_the_tolerance():
    """The candidate's own quadrature drift does not widen the tolerance: the
    derivative identities refute the jump-perturbed candidate, not only membership."""
    from autoeif.numeric_cox import verify_cox_continuous

    r = verify_cox_continuous(_spec(_d()), _candidate_ir("plus_jump"))
    assert r.status == "FAIL", r.status
    assert any("tangent space" not in f for f in r.failures), r.failures


def test_a_failure_survives_a_later_unevaluable_law():
    from autoeif.ir import Add, Mul, Pow
    from autoeif.numeric_cox import default_cox_laws, verify_cox_continuous

    def zero_times_pole(node):          # + 0 * 1/(Z - 1): unevaluable where Z = 1
        return Add((node, Mul((Const(0), Pow(Add((Obs("Z"), Const(-1))), -1)))))

    witness, uneven = default_cox_laws()[0], default_cox_laws()[2]   # Z = 1 only in witness
    r = verify_cox_continuous(_spec(_d()), zero_times_pole(_candidate_ir("no_projection")),
                              laws=[uneven, witness])
    assert r.status == "FAIL" and r.failures, (r.status, r.reason)
    assert any(w.startswith("[witness]") and "skipped" in w for w in r.warnings), r.warnings
    # no failure anywhere: an unevaluable law makes the result UNSUPPORTED, never PASS
    r2 = verify_cox_continuous(_spec(_d()), zero_times_pole(_candidate_ir("correct")),
                               laws=[uneven, witness])
    assert r2.status == "UNSUPPORTED" and "[witness]" in r2.reason, (r2.status, r2.reason)
