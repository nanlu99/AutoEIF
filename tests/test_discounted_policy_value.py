"""F04 -- the normalised discounted policy value, derived from its input.

Kallus and Uehara, *Efficiently breaking the curse of horizon in off-policy evaluation
with double reinforcement learning*, Operations Research 70(6) (2022;
arXiv:1909.05850v6), Theorem 3: in their model M_3 (Definition 3) -- and M_3b -- the EIF
of ``ρ = (1 − γ) E_{ν0}[v]`` from i.i.d. transitions is
``φ = w(s) η(s, a) (r + γ v(s') − q(s, a))``.

The stationary driver's result depends on its input:

* the derivation goes through the Bellman fixed point (``autoeif.fixed_point``):
  implicit-function rule, adjoint rule with ν0, the ordinary engine/sifter/recogniser,
  definitional renaming only -- and is input-dependent (reward, target, γ);
* the typed kind ``discounted_policy_value`` declares M_3 / M_3b with declared parents;
* the independent exact falsifier (``autoeif.numeric_discounted``) tests a FULL tangent
  basis, stochastic rewards, overlap controls, the fixed objects at a stated family;
* the Lean route certifies both models under the clauses of Kallus and Uehara,
  Theorem 3, and the design (w ≤ C_w, η ≤ C_η), hRepr rendered from the derivation's own compiled derivative.
"""
from __future__ import annotations

import ast
import re
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest
import sympy as sp

from autoeif.formal import discounted_value_codegen as dvc
from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Add, CondExp, Const, Mul, Nuisance, Obs, Pow, serialize
from autoeif.pipeline import Verdict
from autoeif.spec import ProblemSpec, SpecError

F = Fraction
REPO = Path(__file__).resolve().parents[1]
PROOFS = REPO / "lean" / "proofs"
EXT = REPO / "lean" / "statlean_ext"

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here")

STANDARD = {"propext", "Classical.choice", "Quot.sound"}


def _star(name):
    return sp.Symbol(f"{name}_star", real=True)


# ---------------------------------------------------------------------------
# the derivation (DSL surface)
# ---------------------------------------------------------------------------
def _model(gamma=sp.Rational(1, 2), **kw):
    from autoeif.mdp.infinite_horizon import infinite_horizon_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    return infinite_horizon_dr_ope_model(gamma=gamma, **kw)


def _derive(gamma=sp.Rational(1, 2), **kw):
    from autoeif import derive

    m = _model(gamma, **kw)
    return m, derive(m.estimand)


def _theorem3(gamma):
    w, eta, v, q = (sp.Function(n) for n in ("w", "eta", "v", "q"))
    S, A, R, Sn = (_star(n) for n in ("S", "A", "R", "S_next"))
    return w(S) * eta(S, A) * (R + gamma * v(Sn) - q(S, A))


@pytest.mark.parametrize("gamma", [sp.Rational(1, 2), sp.Rational(9, 10), sp.Symbol("gamma")])
def test_the_derivation_returns_theorem_3(gamma):
    _m, res = _derive(gamma)
    assert sp.expand(res.raw - _theorem3(gamma)) == 0
    assert {s.name for s in res.raw.free_symbols} <= {"S_star", "A_star", "R_star",
                                                      "S_next_star", "gamma"}


def test_the_compiled_derivative_is_the_weighted_bellman_residual():
    """The representer before renaming: d_e/f_SA (R + γ v(S') − E[R | S,A] − γ E[v(S') |
    S,A]) -- the observed reward, the occupancy weight, no initial state."""
    from autoeif.symbols import Expectation

    _m, res = _derive(sp.Symbol("gamma"))
    der = res.compiled_derivative
    heads = {type(f).__name__ for f in der.atoms(sp.Function)}
    assert {"d_e", "f_S_A", "v", "Expectation"} <= heads
    assert not ({"w", "eta", "q", "V_pi", "Q_pi", "r"} & heads)
    assert _star("R") in der.free_symbols and "S0" not in {s.name for s in der.free_symbols}
    ex = {e.args[0] for e in der.atoms(Expectation)}
    assert ex == {sp.Symbol("R", real=True), sp.Function("v")(sp.Symbol("S_next", real=True))}
    assert res.derivative is not None and res.derivative.has(sp.Integral)


def test_gamma_zero_is_the_known_initial_law_bandit_not_the_one_stage_value():
    """γ = 0: (ν0(S)/f_S(S)) η(S, A) (R − E[R | S, A]) -- no fixed point, no v(S) − ψ."""
    from autoeif.symbols import Expectation

    _m, res = _derive(sp.Integer(0))
    S, A, R = (sp.Symbol(n, real=True) for n in ("S", "A", "R"))
    Ss, As, Rs = (_star(n) for n in ("S", "A", "R"))
    expected = (sp.Function("nu0")(Ss) / sp.Function("f_S")(Ss)
                * sp.Function("eta")(Ss, As)
                * (Rs - Expectation(R, sp.Eq(S, Ss), sp.Eq(A, As))))
    assert sp.expand(res.raw - expected) == 0
    assert sp.Symbol("psi") not in res.raw.free_symbols
    assert not res.raw.has(sp.Function("v"))
    assert set(res.fixed_point_bindings) == {"eta"}


@pytest.mark.parametrize("gamma,match", [
    (sp.Integer(1), "average-reward"), (sp.Rational(3, 2), r"\[0, 1\)"),
    (sp.Rational(-1, 2), r"\[0, 1\)")])
def test_gamma_outside_the_discounted_domain_is_refused(gamma, match):
    with pytest.raises(ValueError, match=match):
        _model(gamma)


def test_the_gamma_one_refusal_names_an_importable_builder():
    import importlib

    from autoeif.fixed_point import GAMMA_ONE_REFUSAL

    dotted = re.search(r"\((autoeif(?:\.\w+)+)\)", GAMMA_ONE_REFUSAL).group(1)
    module, _, name = dotted.rpartition(".")
    assert callable(getattr(importlib.import_module(module), name))


def test_a_symbolic_gamma_must_be_declared_in_the_unit_interval():
    from autoeif import derive
    from autoeif.fixed_point import DiscountedValueEstimand, FixedPointError

    m = _model(sp.Symbol("gamma"))
    e = m.estimand
    bare = DiscountedValueEstimand(e.state, e.action, e.next_state, e.reward, e.policy,
                                   e.initial_law, e.gamma)
    with pytest.raises(FixedPointError, match="not declared in"):
        derive(bare)
    with pytest.raises(FixedPointError, match="exact rational"):
        derive(DiscountedValueEstimand(e.state, e.action, e.next_state, e.reward, e.policy,
                                       e.initial_law, sp.Float(0.5)))


def test_the_bindings_record_what_every_name_denotes():
    m, res = _derive()
    b = res.fixed_point_bindings
    assert {n: (x.role, x.arguments) for n, x in b.items()} == {
        "q": ("value_q", ("S", "A")), "v": ("value_v", ("S",)),
        "d_e": ("occupancy_sa", ("S", "A")), "d_S": ("occupancy_state", ("S",)),
        "w": ("occupancy_ratio", ("S",)), "eta": ("action_ratio", ("S", "A"))}
    rec = dict(b["q"].record)
    assert rec["gamma"] == "1/2" and rec["policy"] == "pi_e" and rec["initial_law"] == "nu0"
    assert rec["normalisation"] == "1/2" and rec["joint_marginal"] == "f_S_A"
    c = res.dependency_contract()
    assert c["available"] and c["sources"] == ["fixed:nu0", "fixed:pi_e", "law:P"]
    texts = " ".join(res.assumptions)
    for needle in ("implicit-function rule", "Lemma 1, Eq. (11)", "defining relation",
                   "occupancy factorisation", "[definition] eta", "[fixed]"):
        assert needle in texts, needle


def test_the_derivation_runs_under_the_formal_provenance_contract():
    from autoeif import derive

    m = _model()
    res = derive(m.estimand, mode="formal")
    assert sp.expand(res.raw - _theorem3(sp.Rational(1, 2))) == 0


def test_the_reward_is_read_from_the_input():
    from autoeif import derive
    from autoeif.fixed_point import DiscountedValueEstimand
    from autoeif.symbols import Expectation

    m = _model()
    e = m.estimand
    res = derive(DiscountedValueEstimand(e.state, e.action, e.next_state,
                                         m.R.symbol() ** 2, e.policy, e.initial_law, e.gamma))
    assert res.raw.has(_star("R") ** 2)
    assert any(x.args[0] == sp.Symbol("R", real=True) ** 2
               for x in res.compiled_derivative.atoms(Expectation))


def test_the_value_head_is_never_differentiated_by_the_generic_engine():
    from autoeif import derive
    from autoeif._pipeline.engine import UnsupportedNode
    from autoeif.dsl import E, Estimand

    m = _model()
    q = m.estimand.value_head()
    with pytest.raises(UnsupportedNode, match="fixed point"):
        derive(Estimand(E(q(m.S.symbol(), m.A.symbol()))))


@pytest.mark.parametrize("which", ["nuisance_atom", "nuisance_object", "difference",
                                   "nuisance_with_args", "dsl_expectation"])
def test_a_reward_that_moves_with_P_is_refused_at_the_premises(which):
    # A zero-argument Nuisance atom ``mu_r()`` has no args, so provenance must not
    # read it as a constant: it is refused up front, by name, not later for the
    # wrong reason (the defining-relation check).
    import autoeif
    from autoeif.fixed_point import DiscountedValueEstimand, FixedPointError

    m = _model()
    e = m.estimand
    R = m.R.symbol()
    mu = autoeif.Nuisance("mu_r", autoeif.E(R))
    U = {"nuisance_atom": mu.atom(), "nuisance_object": mu, "difference": R - mu.atom(),
         "nuisance_with_args": autoeif.Nuisance("mu_s", autoeif.E(R, given=m.S)).atom(),
         "dsl_expectation": autoeif.E(R)}[which]
    est = DiscountedValueEstimand(e.state, e.action, e.next_state, U, e.policy,
                                  e.initial_law, e.gamma)
    with pytest.raises(FixedPointError, match="the reward must not move with P"):
        autoeif.derive(est)


def test_a_later_estimand_using_the_value_head_name_gets_a_reasoned_refusal():
    # The value head stays registered with the problem's registry (cleared by
    # reset_registry); a later E[q(Y)] in the same registry is refused by name, with
    # the way out, not with a bare TypeError from the rule's arity.
    from autoeif import RV, derive
    from autoeif._pipeline.engine import UnsupportedNode
    from autoeif.dsl import E, Estimand
    from autoeif.symbols import perturbed_atoms, reset_registry

    _derive()
    Y = RV("Y_q", continuous=True)
    with pytest.raises(UnsupportedNode, match="value head q\\(s, a\\).*reset_registry"):
        derive(Estimand(E(sp.Function("q")(Y.symbol()))))
    reset_registry()
    assert sp.Function("q") not in perturbed_atoms()


def test_holding_is_scoped_and_refuses_heads_that_have_a_provenance():
    from autoeif import provenance as prov
    from autoeif.dsl import Fixed

    _model()
    v = sp.Function("v_probe")
    with prov.holding({v: "probe"}):
        assert prov.provenance_of(v(sp.Symbol("x"))).sources == frozenset(
            {prov.Source("held", "v_probe")})
    assert prov.provenance_of(v(sp.Symbol("x"))).unknown_names == ("v_probe",)
    Fixed("k_probe", arity=1)
    with pytest.raises(prov.FixedObjectError):
        with prov.holding({sp.Function("k_probe"): "no"}):
            pass


# ---------------------------------------------------------------------------
# the typed kind
# ---------------------------------------------------------------------------
def _d(gamma="1/2", model="M3", **est):
    known = "known" if model == "M3b" else "unrestricted"
    e = {"kind": "discounted_policy_value", "state": "S", "action": "A", "reward": "R",
         "next_state": "S_next", "policy": "pi_e", "initial_law": "nu0", "gamma": gamma,
         "state_measure": "lebesgue"}
    e.update(est)
    obs = [e["state"], e["action"], e["reward"], e["next_state"]]
    return {"estimand": e,
            "model": {"kind": "factorized", "observation": obs,
                      "conditional_independence": "declared",
                      "factors": [{"of": obs[0], "given": [], "status": known},
                                  {"of": obs[1], "given": [obs[0]], "status": known},
                                  {"of": obs[2], "given": obs[:2], "status": "unrestricted"},
                                  {"of": obs[3], "given": obs[:2], "status": "unrestricted"}]}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


_RUNS: dict = {}


def _run(d=None):
    from autoeif.pipeline import run

    d = d or _d()
    key = repr(d)
    if key not in _RUNS:
        with tempfile.TemporaryDirectory() as tmp:
            _RUNS[key] = run(_spec(d), artifact_dir=tmp, skip_formal=True)
    return _RUNS[key]


def _bad_model(d, mutate):
    d = {"estimand": dict(d["estimand"]), "model": dict(d["model"])}
    d["model"]["factors"] = [dict(f) for f in d["model"]["factors"]]
    mutate(d["model"])
    return d


@pytest.mark.parametrize("d,match", [
    (_d(gamma="1"), "average-reward"),
    (_d(gamma="3/2"), r"outside the discounted domain"),
    (_d(gamma="-1/2"), r"outside the discounted domain"),
    (_d(normalisation="none"), "NORMALISED"),
    (_d(policy="q"), "the derivation introduces"),
    (_d(initial_law="w"), "the derivation introduces"),
    (_d(state="A", action="A"), "distinct"),
])
def test_the_kind_refuses_what_it_does_not_state(d, match):
    with pytest.raises(SpecError, match=match):
        _spec(d)


@pytest.mark.parametrize("mutate,match", [
    (lambda m: (m.update(kind="nonparametric"), m.pop("factors"),
                m.pop("conditional_independence")), "accepts Kallus and Uehara"),
    (lambda m: m.pop("conditional_independence"), "no declared conditional independence"),
    (lambda m: m["factors"][3].update(given=["S", "A", "R"]), "p(S_next | A, R, S)"),
    (lambda m: m["factors"][2].update(status="known"), "p(R | A, S) known"),
    (lambda m: m["factors"][0].update(status="known"), "p(S | ∅) known"),
    (lambda m: m.update(observation=["A", "S", "R", "S_next"]), "transition is listed"),
])
def test_the_kind_accepts_m3_and_m3b_only(mutate, match):
    d = _bad_model(_d(), mutate)
    with pytest.raises(SpecError, match=re.escape(match)):
        _spec(d)


@pytest.mark.parametrize("model", ["M3", "M3b"])
def test_the_typed_pipeline_derives_and_checks_the_candidate(model):
    r = _run(_d(model=model))
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY, (r.verdict, r.error, r.warnings)
    s = _spec(_d(model=model))
    assert r.candidate_node == dvc.candidate_ir(s)
    assert r.derivative_node is not None and "d_e" in r.derivative_ir
    assert r.numerical.status == "PASS" and r.numerical.exact_arithmetic
    assert r.tangent.membership == "IN_TANGENT"
    assert ("29 directions" if model == "M3" else "24 directions") in r.numerical.warnings[0]
    assert r.contract_binding["candidate_is_derived"]
    assert s.discounted_model() == model


def test_a_symbolic_gamma_is_tested_at_a_family_and_gamma_zero_at_itself():
    r = _run(_d(gamma="gamma"))
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert "['0', '1/3', '1/2', '9/10']" in r.numerical.warnings[0]
    r0 = _run(_d(gamma="0"))
    assert r0.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert "nu0" in r0.candidate_ir and "(density S" in r0.candidate_ir


# ---------------------------------------------------------------------------
# the independent falsifier
# ---------------------------------------------------------------------------
def _parts(spec):
    n = dvc.names(spec)
    S, A, R, Sn = Obs("S"), Obs("A"), Obs("R"), Obs("S_next")
    g = Const(F(1, 2))
    w, eta = Nuisance("w", (S,)), Nuisance("eta", (S, A))
    v, q = Nuisance("v", (Sn,)), Nuisance("q", (S, A))
    return n, S, A, R, Sn, g, w, eta, v, q


def _mutant(which):
    n, S, A, R, Sn, g, w, eta, v, q = _parts(_spec(_d()))
    minus = Const(F(-1))
    resid = Add((R, Mul((g, v)), Mul((minus, q))))
    return {
        "drop_gamma_v": Mul((w, eta, Add((R, Mul((minus, q)))))),
        "w_at_next_state": Mul((Nuisance("w", (Sn,)), eta, resid)),
        "inverted_eta": Mul((w, Pow(eta, -1), resid)),
        "unnormalised_occupancy": Mul((Const(F(2)), w, eta, resid)),
        "reward_regression": Mul((w, eta, Add((CondExp(R, ("A", "S")), Mul((g, v)),
                                               Mul((minus, q)))))),
        "no_occupancy_weight": Mul((eta, resid)),
        "one_stage_value_form": Add((Mul((eta, Add((R, Mul((minus, q)))))),
                                     Nuisance("v", (S,)))),
    }[which]


MUTANTS = ("drop_gamma_v", "w_at_next_state", "inverted_eta", "unnormalised_occupancy",
           "reward_regression", "no_occupancy_weight", "one_stage_value_form")


@pytest.mark.parametrize("which", MUTANTS)
def test_every_prepared_mutant_is_refuted(which):
    from autoeif.numeric_discounted import verify_discounted_value

    res, _m = verify_discounted_value(_spec(_d()), _mutant(which))
    assert res.status == "FAIL", (which, res.status, res.reason)


def test_the_correct_candidate_passes_and_the_derivative_agrees():
    from autoeif.numeric_discounted import verify_discounted_value

    s = _spec(_d())
    r = _run()
    res, member = verify_discounted_value(s, r.candidate_node, derivative=r.derivative_node)
    assert res.status == "PASS", res.failures[:3]
    assert member["membership"] == "IN_TANGENT" and member["basis_size"] == 29
    # a derivative that differs is caught (it must equal the candidate a.s. and pass
    # the point-mass check of the marginal-kernel extension)
    res2, _ = verify_discounted_value(s, r.candidate_node,
                                      derivative=Mul((Const(F(2)), r.derivative_node)))
    assert res2.status == "FAIL"


def test_the_full_basis_is_a_basis_and_a_four_direction_subset_is_a_blind_spot():
    """The judge's basis has the dimension of T(M_3) (29) and of T(M_3b) (24), exactly
    (independent); and there is a nonzero h in T orthogonal to the four directions the
    benchmark's restricted basis uses -- so φ + h passes those four, centring and membership,
    while the full basis refutes it (⟨h, h⟩ > 0 with h in its span)."""
    from autoeif.numeric_discounted import (
        _inner,
        _orthogonalise,
        _project,
        tangent_basis,
        transition_laws,
    )

    joint = transition_laws()[0].joint()
    for model, dim in (("M3", 29), ("M3b", 24)):
        basis = tangent_basis(_spec(_d(model=model)), joint)
        assert len(basis) == dim
        assert len(_orthogonalise(joint, basis)) == dim       # independent
    basis = tangent_basis(_spec(_d()), joint)
    ortho = _orthogonalise(joint, basis)

    def centred_cond(f, given):
        num, den = {}, {}
        for c, m in joint.items():
            key = tuple(c[i] for i in given)
            num[key] = num.get(key, F(0)) + m * f(c)
            den[key] = den.get(key, F(0)) + m
        return {c: f(c) - num[tuple(c[i] for i in given)] / den[tuple(c[i] for i in given)]
                for c in joint}

    ms = sum(m * c[0] for c, m in joint.items())
    old = [{c: c[0] - ms for c in joint},
           centred_cond(lambda c: c[1] * (1 + c[0]), (0,)),
           centred_cond(lambda c: c[2] * (1 + c[1]), (0, 1)),
           centred_cond(lambda c: c[3] * (2 + c[0]), (0, 1))]
    old_o = _orthogonalise(joint, [("", g) for g in old])
    h = None
    for _l, g in basis:
        r = dict(g)
        for u, uu in old_o:
            kk = _inner(joint, r, u) / uu
            r = {c: r[c] - kk * u[c] for c in joint}
        if _inner(joint, r, r):
            h = r
            break
    assert h is not None and all(_inner(joint, h, g) == 0 for g in old)
    proj = _project(joint, ortho, h)
    assert all(proj[c] == h[c] for c in joint) and _inner(joint, h, h) > 0


def test_overlap_failures_are_skipped_with_the_reason_and_rho_is_not_identified():
    """Overlap failures: a behaviour policy that never takes an action π_e
    takes, or a state the data never visit, leave ρ unidentified (same observed law,
    different ρ); the falsifier skips such a setting with the reason."""
    from autoeif.numeric_discounted import (
        ACTION_VALUES,
        REWARD_VALUES,
        STATE_VALUES,
        Member,
        _law,
        verify_discounted_value,
    )

    pS = [F(1, 2), F(1, 2), F(0)]
    pb = {s: [F(1, 2), F(1, 2)] for s in STATE_VALUES}
    prew = {(s, a): [F(1, 3)] * 3 for s in STATE_VALUES for a in ACTION_VALUES}
    ptr = {(s, a): [F(1, 3)] * 3 for s in STATE_VALUES for a in ACTION_VALUES}
    law = _law("state_never_visited", pS, pb, prew, ptr)
    mem = Member("m", tuple(((a, s), F(1, 2)) for s in STATE_VALUES for a in ACTION_VALUES),
                 tuple((s, F(1, 3)) for s in STATE_VALUES))
    res, _ = verify_discounted_value(_spec(_d()), _run().candidate_node, laws=[law],
                                     members=lambda _l: [mem])
    assert res.status == "ERROR" and "nothing was tested" in res.reason
    assert any("never do (p_S = 0)" in w for w in res.warnings)
    assert len(REWARD_VALUES) == 3


def test_the_falsifier_shares_no_code_with_the_derivation():
    tree = ast.parse((REPO / "src" / "autoeif" / "numeric_discounted.py").read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
    assert mods <= {"__future__", "dataclasses", "itertools", "random", "fractions",
                    "typing", "ir", "numeric", "spec", "projection"}, mods


def test_the_adjoint_rule_uses_the_initial_law_not_the_data_state_law():
    """Lemma 1, Eq. (11) (p. 32) holds with ν0; the p. 23 display (p^(0)_{π_b}) fails
    wherever ν0 differs from the data's state law -- checked exactly."""
    from autoeif.numeric_discounted import (
        ACTION_VALUES,
        STATE_VALUES,
        _val,
        kernels,
        member_family,
        occupancy,
        transition_laws,
    )

    law = transition_laws()[1]
    joint = law.joint()
    k = kernels(joint)
    mem = member_family(law)[0]
    pe, nu0 = mem.pe_table(), mem.nu0_table()
    g = F(1, 2)
    d = {s: _val(x) for s, x in occupancy(k, pe, nu0, g).items()}
    pS = {s: _val(x) for s, x in k["pS"].items()}
    P = {key: _val(x) for key, x in k["P"].items()}
    fw = {F(0): F(3), F(1): F(-1), F(2): F(2)}
    w = {s: d[s] / pS[s] for s in STATE_VALUES}
    eta = {(s, a): pe[(a, s)] / (_val(k["pSA"][(s, a)]) / pS[s])
           for s in STATE_VALUES for a in ACTION_VALUES}
    core = sum(m * (g * w[c[0]] * eta[c[:2]] * fw[c[3]] - w[c[0]] * fw[c[0]])
               for c, m in joint.items())
    assert core + (1 - g) * sum(nu0[s] * fw[s] for s in STATE_VALUES) == 0
    assert core + (1 - g) * sum(pS[s] * fw[s] for s in STATE_VALUES) != 0
    assert P


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def _f04_bundle():
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import F04_infinite_discounted as f04

    reset_registry()
    return f04.CASE.build()


def test_f04_lifts_to_the_typed_kind_in_m3():
    from autoeif.lift import lift_dsl_estimand

    lift = lift_dsl_estimand(_f04_bundle().estimand)
    assert lift.kind == "discounted_policy_value"
    assert lift.spec_dict == _d()
    assert any(c.startswith("functional:") for c in lift.checks)


@pytest.mark.parametrize("change,match", [
    (dict(normalisation=1), "normalisation"),
    (dict(reward="R2"), "not a coordinate"),
])
def test_the_lift_refuses_what_the_typed_kind_does_not_state(change, match):
    from autoeif.fixed_point import DiscountedValueEstimand
    from autoeif.lift import LiftRefused, lift_dsl_estimand

    e = _model().estimand
    reward = e.reward ** 2 if change.get("reward") else e.reward
    est = DiscountedValueEstimand(e.state, e.action, e.next_state, reward, e.policy,
                                  e.initial_law, e.gamma,
                                  normalisation=change.get("normalisation", e.normalisation))
    with pytest.raises(LiftRefused, match=match):
        lift_dsl_estimand(est)


def test_a_declared_m3b_lifts_to_m3b():
    from autoeif.lift import lift_dsl_estimand

    m = _model(model="M3b")
    lift = lift_dsl_estimand(m.estimand)
    assert lift.spec_dict == _d(model="M3b")


def test_the_lifted_candidates_align_and_a_changed_one_does_not():
    from autoeif import derive
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted

    bundle = _f04_bundle()
    res = derive(bundle.estimand)
    lift = lift_dsl_estimand(bundle.estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    out = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert out["aligned"], out
    bad = align_candidates(lift, res.raw + 1, dict(res.density_bindings),
                           pres.candidate_sympy)
    assert not bad["aligned"] and bad["difference"] == "-1"


# ---------------------------------------------------------------------------
# the route and the generated Lean (no Lean needed)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d", [_d(), _d(model="M3b"), _d(gamma="gamma")],
                         ids=["M3", "M3b", "symbolic_gamma"])
def test_the_route_applies_and_the_certificate_is_in_the_certificate_language(d):
    from autoeif.formal.runner import _scan_source
    from autoeif.formal.statlean_ext import inlined_blocks

    s, r = _spec(d), _run(d)
    route = R.select_route(s, r.candidate_node)
    assert isinstance(route, R.DiscountedPolicyValueRoute)
    art = route.generate_with_derivative(s, r.candidate_node, r.derivative_node)
    assert _scan_source(art.source) is None
    blocks = inlined_blocks(art.source)
    assert blocks and all(
        body == "".join(ln for ln in (EXT / p).read_text().splitlines(keepends=True)
                        if not re.match(r"^import\s+\S+\s*$", ln.rstrip("\n")))
        for p, body in blocks.items())
    clause = "M3bClause P" if "M3b" in s.discounted_model() else "M3Clause (γq.curve t)"
    assert clause in art.expected_type and "DiscountedOPELaw" in art.expected_type
    assert art.scope.tangent_connection == "PROVED"
    # hRepr is rendered from the derivation's derivative node, not from a template
    assert "occDens" in art.candidate_binding[2] and "P[obs_R |" in art.candidate_binding[2]


def test_the_route_reads_the_compiled_derivative_it_is_given():
    s, r = _spec(_d()), _run()
    route = R.DiscountedPolicyValueRoute()
    a = route.generate_with_derivative(s, r.candidate_node, r.derivative_node)
    b = route.generate_with_derivative(s, r.candidate_node,
                                       Mul((Const(F(2)), r.derivative_node)))
    assert a.candidate_binding[2] != b.candidate_binding[2]
    with pytest.raises(ValueError, match="compiled derivative"):
        route.generate(s, r.candidate_node)
    with pytest.raises(ValueError, match="no compiled derivative"):
        route.generate_with_derivative(s, r.candidate_node, None)


def test_the_route_declines_gamma_zero_with_the_reason():
    s, r = _spec(_d(gamma="0")), _run(_d(gamma="0"))
    route = R.DiscountedPolicyValueRoute()
    assert not route.applies(s, r.candidate_node)
    assert "γ = 0" in route.why_not(s, r.candidate_node)


def test_the_preludes_are_in_the_certificate_language():
    from autoeif.formal.runner import _scan_source
    from autoeif.formal.statlean_ext import self_contained

    for name in ("DiscountedOPE.lean", "DiscountedOPEWitness.lean"):
        text = (PROOFS / name).read_text(encoding="utf-8")
        assert "include h" not in text and "omit [" not in text, name
        assert _scan_source(self_contained(text)) is None, name
    law = (PROOFS / "DiscountedOPE.lean").read_text(encoding="utf-8")
    fields = re.search(r"structure DiscountedOPELaw.*?\n/-! ## §D", law, re.S).group(0)
    for f in ("gamma_mem", "reward_bdd", "nu0_dens", "pe_dens", "law", "pos", "w_bdd",
              "eta_bdd", "base_ac"):
        assert f"  {f} :" in fields, f
    for word in ("IsEfficientInfluenceFunction", "candidate", "tangent", "phiRaw"):
        assert word not in fields.split("where", 1)[1], word


# ---------------------------------------------------------------------------
# Lean
# ---------------------------------------------------------------------------
def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=3000,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


def _art(d=None, node=None):
    d = d or _d()
    s, r = _spec(d), _run(d)
    return R.DiscountedPolicyValueRoute().generate_with_derivative(
        s, node if node is not None else r.candidate_node, r.derivative_node)


@lean_available
@pytest.mark.parametrize("d", [_d(), _d(model="M3b"), _d(gamma="gamma")],
                         ids=["M3", "M3b", "symbolic_gamma"])
def test_the_certificate_verifies_bound(d, tmp_path):
    res = _check(_art(d), tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= STANDARD


KERNEL_MUTANTS = ("drop_gamma_v", "w_at_next_state", "unnormalised_occupancy",
                  "reward_regression")


@lean_available
@pytest.mark.parametrize("which", KERNEL_MUTANTS)
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    res = _check(_art(node=_mutant(which)), tmp_path, f"{which}.lean")
    assert res.status == "PROOF_FAILED", (which, res.to_dict())


@lean_available
@pytest.mark.parametrize("tamper", ["deriv", "hrepr"])
def test_a_tampered_binding_is_refused(tamper, tmp_path):
    art = _art()
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = b[1].replace("(_root_.innerSL ℝ", "(2 : ℝ) • (_root_.innerSL ℝ", 1)
    else:
        b[2] = b[2].replace("(obs_R ω)", "(0 : ℝ)", 1)
    assert tuple(b) != art.candidate_binding
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    # the trusted audit compares the kernel's own statement with the binding the
    # route rendered: a mismatch is a rejection, not a failed proof
    assert res.status == "REJECTED", res.to_dict()


def _wrong_derivative(spec):
    """The compiled-derivative shape with the γ E[v(S') | S, A] term dropped: a
    derivative that is NOT the derivation's, bound as hRepr against the correct
    candidate. The kernel must refuse ``hRepr_ae_eq``."""
    n = dvc.names(spec)
    x = dvc._atoms(n)
    g = dvc._gamma_node(n)
    resid = Add((x["R"], Mul((g, x["v"])), Mul((Const(F(-1)), x["ER"]))))
    return Mul((x["d_e"], Pow(x["fSA"], -1), resid))


@lean_available
def test_a_wrong_derivative_is_rejected_by_the_kernel(tmp_path):
    d = _d()
    s, r = _spec(d), _run(d)
    wrong = _wrong_derivative(s)
    art = R.DiscountedPolicyValueRoute().generate_with_derivative(s, r.candidate_node, wrong)
    res = _check(art, tmp_path, "wrong_derivative.lean")
    assert res.status == "PROOF_FAILED", res.to_dict()


#: Declarations the witness adds inside its copy of the library (the prelude's
#: certificate-language form has no ``eif_unique``: its hypothesis-form statement read
#: as circular to the scanner, so the arrow form lives in the witness only).
WITNESS_ONLY = ("eif_unique", "not_isEIF_of_not_ae_eq", "not_isEIF_M3b_of_not_ae_eq")


def test_the_witness_copy_of_the_library_is_the_prelude():
    """The witness repeats the library (§M through §G, DiscountedOPELaw
    included) so it compiles on its own. That copy is pinned to
    ``lean/proofs/DiscountedOPE.lean`` byte for byte, up to the witness-only
    declarations, so a change to the certificate's prelude cannot leave the witness
    inhabiting a different structure."""
    w = (PROOFS / "DiscountedOPEWitness.lean").read_text(encoding="utf-8")
    p = (PROOFS / "DiscountedOPE.lean").read_text(encoding="utf-8")
    start = "/-! ## §M Inlined, verbatim"
    w_lib = w[w.index(start):w.index("/-! ## §W Non-vacuity witness")]
    p_lib = p[p.index(start):p.index("\nend AutoEIF.DiscountedOPE\n\n/-! The StatLean complement")]
    blocks = w_lib.split("\n\n")
    kept = [b for b in blocks if not any(f"theorem {n} " in b for n in WITNESS_ONLY)]
    assert len(blocks) - len(kept) == len(WITNESS_ONLY)
    assert "structure DiscountedOPELaw" in p_lib and "/-! ## §G Geometry" in p_lib
    assert "\n\n".join(kept).rstrip() == p_lib.rstrip()
    for n in WITNESS_ONLY:
        assert f"theorem {n} " not in p
    imports = lambda t: {ln for ln in t.splitlines() if ln.startswith("import ")}  # noqa: E731
    assert imports(w) <= imports(p)


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact, parse_axioms
    from autoeif.formal.statlean_ext import self_contained

    source = self_contained((PROOFS / "DiscountedOPEWitness.lean").read_text(encoding="utf-8"))
    ns = "AutoEIF.DiscountedOPE.Witness"
    res = check_artifact(source, f"{ns}.witness_law", tmp_path / "witness.lean",
                         timeout=3000)
    assert res.status == "VERIFIED", f"{res.status} — {res.reason}\n{res.stderr}"
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in ("witness_law", "witness_isEIF", "witness_isEIF_M3b", "phi_ne_zero",
                "variants_not_isEIF", "p23_display_fails"):
        axioms = parse_axioms(out, f"{ns}.{thm}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (thm, axioms)


@lean_available
def test_f04_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import lift_dsl_estimand, run_lifted

    lift = lift_dsl_estimand(_f04_bundle().estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    assert pres.verdict == Verdict.FORMALLY_VERIFIED, (pres.verdict, pres.warnings)
    assert f.candidate_bound and f.derivative_bound and f.type_checked
    assert pres.proof_scope.certified_eif_relative_to_compiled_derivative
    assert serialize(pres.candidate_node) == _run().candidate_ir

