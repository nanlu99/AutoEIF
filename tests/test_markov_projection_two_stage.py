"""The two-stage policy value in Kallus and Uehara's MARKOV model M2
(JMLR 21(167) 2020, Theorem 3, Eq. (3), p. 10), reached from the shared (non-Markov)
derivative only through a tangent-space PROJECTION, never through equality rewriting.

    φ1 = λ_1 (R − q_1) + η_0 (v_1 − q_0) + v_0 − ρ        (Theorem 1, the M1 EIF)
    φ3 = μ_1 (R − q_1) + η_0 (v_1 − q_0) + v_0 − ρ        (Theorem 3, the M2 EIF)
       = Π_{T_M2} φ1,     μ_1 = E[λ_1 | s_1, a_1]  (Table 4, p. 36).

It pins:

* the Markov two-stage builder and model (``history="markov"``: M2 DECLARED on the estimand with
  the stage record its factorisation is generated from); the same lowered target and
  compiled derivative as the non-Markov two-stage case, whose output is byte for byte
  unchanged;
* the per-stage projection pass (``autoeif.mdp._projection``), a projection with
  obligations, never an identity; the Markov almost-sure identities in the Markov rule set
  only; the registry guard (any λ → μ equality rewrite refused);
* numerics on a BASIS of ``T_M2``: two genuinely different functions, equal action on
  the permitted scores, the projected variance no larger and strictly smaller at a
  nondegenerate law (the gap formula from Theorem 4's proof, not its printed
  condition), equality controls, the non-Markov counterexample, wrong marginal
  occupancy and the other mutants;
* the typed kind with model ``mdp`` (its tangent space DERIVED from M2's factorisation
  by the factorisation compiler), the per-stage IR projection, the lift and alignment.
"""
from __future__ import annotations

import hashlib
import importlib
import tempfile
from fractions import Fraction
from functools import lru_cache

import pytest
import sympy as sp

from autoeif.identities.equality import EqualityKind, RewriteRefused, may_merge_eif
from autoeif.mdp._projection import ProjectionByRewriteRefused
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ProblemSpec, SpecError

F = Fraction

#: The shared derivation (pinned by the non-Markov two-stage route): one lowered target, one compiled derivative.
LOWERED_SHA = "1050ea8f401e114442c81f3893f946ba19fd104645be6449ed9a2193d4e05203"
DERIVATIVE_SHA = "1277ab3f4fc5a7271ec3f7d44a27ef66ffbea4977f08b57effdb5f225b21686e"
#: The non-Markov two-stage output, which the two-stage Markov projection must not move.
F05_SREPR_SHA = "4661c64d277f136eff2971a852ee9650f2ef898c368922584a8f990e87bd5db2"
#: The one-stage output, likewise.
F01_REFOLDED_SREPR_SHA = "3e119d7c4ea478ada5c18cd283ffc1aa53dba372f456d384d6c9bf8abdae176c"
#: The Markov two-stage output: Theorem 3 with μ_1 named.
F02_SREPR_SHA = "577af254ccb183ef39d9410fb5c6ed33f762360118883ed8cc43ce1ce75299e8"
F02_TEXT = ("R_star*mu_1(S1_star, A1_star) - psi - Q_0(S0_star, A0_star)*rho_0(A0_star, "
            "S0_star) - Q_1(S1_star, A1_star)*mu_1(S1_star, A1_star) + U(S0_star) + "
            "V_1(S1_star)*rho_0(A0_star, S0_star)")
#: ...and the refolded expression it was projected from (Theorem 1 in Markov names).
F02_UNPROJECTED_TEXT = (
    "R_star*rho_0(A0_star, S0_star)*rho_1(A1_star, S1_star) - psi - Q_0(S0_star, "
    "A0_star)*rho_0(A0_star, S0_star) - Q_1(S1_star, A1_star)*rho_0(A0_star, S0_star)*"
    "rho_1(A1_star, S1_star) + U(S0_star) + V_1(S1_star)*rho_0(A0_star, S0_star)")
#: The typed two-stage derivation's canonical IR, shared by both models.
TYPED_IR_SHA = "2a85073aa7e19f5507d272d842aedd3d697841dcf9f9cc6ae343a13d101ffd87"


def _sha(e) -> str:
    return hashlib.sha256(sp.srepr(e).encode()).hexdigest()


def _derive_case(module: str):
    from autoeif import derive
    from autoeif.symbols import reset_registry

    reset_registry()
    mod = importlib.import_module(f"benchmarks.literature_eif.specs.{module}")
    bundle = mod.CASE.build()
    return derive(bundle.estimand, identities=bundle.identities or None), bundle


def _model(**kw):
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    return mdp_dr_ope_model(**kw)


# ===========================================================================
# The Markov builder, model and rule set; the shared derivation; M1 output untouched
# ===========================================================================
def test_f02_refolds_to_theorem_3_through_the_projection():
    res, bundle = _derive_case("F02_finite_h2_mdp")
    assert str(res.raw) == F02_TEXT
    assert _sha(res.raw) == F02_SREPR_SHA
    assert str(res.unprojected) == F02_UNPROJECTED_TEXT
    trace = res.dependency_contract()["trace"]
    assert [t["stage"] for t in trace] == [
        "lowered_input", "sifted_derivative_before_refold",
        "refolded_before_tangent_projection", "returned_expression"]
    assert [t["sha256"] for t in trace][:2] == [LOWERED_SHA, DERIVATIVE_SHA]
    assert trace[2]["sha256"] == _sha(res.unprojected) and trace[3]["sha256"] == F02_SREPR_SHA
    assert res.dependency_contract()["sources"] == ["fixed:pi_e", "law:P"]
    assert getattr(bundle.estimand, "statistical_model", None) == "M2"


def test_the_projection_record_states_what_was_replaced_and_why():
    res, _ = _derive_case("F02_finite_h2_mdp")
    rec = res.tangent_projection
    assert rec["model"] == "M2"
    stages = {s["stage"]: s for s in rec["stages"]}
    assert stages["0"]["projected_weight"] == stages["0"]["weight"] == "rho_0(A0_star, S0_star)"
    assert stages["0"]["block"] == "B(S1 | S0, A0)"
    assert stages["1"]["weight"] == "rho_0(A0_star, S0_star)*rho_1(A1_star, S1_star)"
    assert stages["1"]["projected_weight"] == "mu_1(S1_star, A1_star)"
    assert stages["1"]["block"] == "B(R | S1, A1)"
    assert rec["nuisances"] == [{
        "name": "mu_1", "arguments": "S1, A1", "definition": "E_P[ρ_0 · ρ_1 | S1, A1]",
        "cumulative_ratio": "rho_0(A0_star, S0_star)*rho_1(A1_star, S1_star)",
        "source": ("Kallus and Uehara 2020, Table 4 (p. 36): μ_t = E[λ_t | s_t, a_t]; "
                   "Eq. (5), p. 20: μ_t = ρ_t · E[λ_{t−1} | s_t]")}]
    text = "\n".join(res.assumptions)
    assert "[projection] Π_{T_M2}" in text and "not an equality" in text
    assert "definition: mu_1(S1, A1) = E_P[ρ_0 · ρ_1 | S1, A1]" in text
    assert sum(a.startswith("[projection obligation]") for a in res.assumptions) == 4
    assert "stage_resid_perp" in text


def test_f05_and_f01_are_byte_identical_and_never_projected():
    res, bundle = _derive_case("F05_finite_h2_nmdp")
    assert _sha(res.raw) == F05_SREPR_SHA
    assert res.unprojected is None and res.tangent_projection is None
    assert [t["sha256"] for t in res.dependency_contract()["trace"]] == [
        LOWERED_SHA, DERIVATIVE_SHA, F05_SREPR_SHA]
    assert bundle.estimand.statistical_model == "M1"
    text = "\n".join(res.assumptions)
    assert "Markov" not in text and "projection" not in text
    res, _ = _derive_case("F01_bandit_h1")
    assert _sha(res.raw) == F01_REFOLDED_SREPR_SHA and res.tangent_projection is None


def test_the_markov_identities_are_in_f02s_rule_set_only():
    from autoeif.mdp._identities import mdp_dr_ope_identities

    markov = _model(horizon=2)
    descs = [i.description for i in mdp_dr_ope_identities(model=markov)]
    assert any(d.startswith("M2: ρ_1(A1, S0, A0, S1) = ρ_1(A1, S1)") for d in descs)
    assert any(d.startswith("M2: Q_1(S0, A0, S1, A1) = Q_1(S1, A1)") for d in descs)
    assert any(d.startswith("M2: V_1(S0, A0, S1) = V_1(S1)") for d in descs)
    kinds = {i.equality for i in mdp_dr_ope_identities(model=markov) if i.description.startswith("M2:")}
    assert kinds == {"almost_sure"}
    full = _model(horizon=2, history="full")
    assert not any(i.description.startswith("M2:") for i in mdp_dr_ope_identities(model=full))


def test_the_markov_factorisation_is_generated_from_the_stage_record():
    m = _model(horizon=2)
    coords = m.estimand.trajectory
    assert [(f.of, f.given) for f in coords.markov_factors()] == [
        ("S0", ()), ("A0", ("S0",)), ("S1", ("S0", "A0")), ("A1", ("S1",)),
        ("R", ("S1", "A1"))]
    t = coords.compile_tangent("M2")
    assert t.independences == (("A1", ("S0", "A0"), ("S1",)),
                               ("R", ("S0", "A0"), ("S1", "A1")))
    assert coords.compile_tangent("M1").is_full
    assert set(m.nuisances) == {"pi_b_0", "pi_b_1", "rho_0", "rho_1", "Q_0", "Q_1", "U",
                                "V_1", "mu_1"}


def test_without_the_rule_set_nothing_is_projected_and_the_result_says_so():
    from autoeif import derive

    m = _model(horizon=2)
    res = derive(m.estimand)
    assert res.tangent_projection is None and res.unprojected is None
    notes = [a for a in res.assumptions if "NOT projected" in a]
    assert len(notes) == 1 and notes[0].startswith("[unverified]")
    assert "not its efficient influence function" in notes[0]


def test_to_python_reads_mu_1_as_a_nuisance():
    from autoeif.codegen import to_python

    res, _ = _derive_case("F02_finite_h2_mdp")
    src = to_python(res.raw.subs(sp.Symbol("psi"), sp.Symbol("psi_plug", real=True)))
    assert "nuisances['mu_1']" in src or 'nuisances["mu_1"]' in src, src
    assert "rho_1" not in src


# ===========================================================================
# The registry guard: λ → μ is a projection, never an equality rewrite
# ===========================================================================
def _lam_to_mu(equality: str = ""):
    from autoeif.identities import ModelIdentity

    mu1 = sp.Function("mu_1")

    def fn(e):
        def is_lam(n):
            if not isinstance(n, sp.Mul):
                return False
            heads = {type(f).__name__: f for f in n.args}
            return ("rho_0" in heads and "rho_1" in heads
                    and len(heads["rho_1"].args) == 2)

        def rw(n):
            r1 = [f for f in n.args if type(f).__name__ == "rho_1"][0]
            rest = [f for f in n.args if type(f).__name__ not in ("rho_0", "rho_1")]
            return sp.Mul(*rest) * mu1(r1.args[1], r1.args[0])
        return e.replace(is_lam, rw)
    return ModelIdentity.custom(fn=fn, description="λ_1 = μ_1", equality=equality,
                                assumptions=("ρ_0 ρ_1 = μ_1",))


def test_equality_kinds_mirror_the_experiment_contract():
    assert may_merge_eif(EqualityKind.ALMOST_SURE)
    for k in (EqualityKind.PROJECTION, EqualityKind.SAME_EXPECTATION,
              EqualityKind.UNDER_INTEGRAL):
        assert not may_merge_eif(k)


def test_a_rewrite_declared_as_a_projection_is_refused_by_the_identity_loop():
    from autoeif import derive

    m = _model(horizon=2)
    with pytest.raises(RewriteRefused, match="'projection' equality"):
        derive(m.estimand, identities=[*m.identities(), _lam_to_mu("projection")])


@pytest.mark.parametrize("equality", ["", "almost_sure", "algebraic"])
def test_an_undeclared_or_mislabelled_lambda_to_mu_rewrite_is_refused(equality):
    """A rule that replaces ρ_0 ρ_1 by μ_1 and does not say so -- or calls itself an
    almost-sure or algebraic equality -- is caught: only the projection pass may
    introduce μ_t."""
    from autoeif import derive

    m = _model(horizon=2)
    with pytest.raises(ProjectionByRewriteRefused, match="EqualityKind.PROJECTION"):
        derive(m.estimand, identities=[*m.identities(), _lam_to_mu(equality)])


def test_an_undeclared_lambda_to_mu_rewrite_is_refused_on_f05_too():
    """In the non-Markov model M1 no projection runs, so the identity loop itself
    refuses a rewrite that introduces the projection-reserved head μ_t, whatever it
    declares -- on every model-declaring estimand."""
    from autoeif import derive
    from autoeif.identities import ModelIdentity

    mu1 = sp.Function("mu_1")

    def fn(e):   # in M1, ρ_1 reads the full history: (A1, S0, A0, S1)
        def is_lam(n):
            heads = {type(f).__name__ for f in sp.Mul.make_args(n)}
            return isinstance(n, sp.Mul) and {"rho_0", "rho_1"} <= heads

        def rw(n):
            r1 = [f for f in n.args if type(f).__name__ == "rho_1"][0]
            rest = [f for f in n.args if type(f).__name__ not in ("rho_0", "rho_1")]
            return sp.Mul(*rest) * mu1(r1.args[-1], r1.args[0])
        return e.replace(is_lam, rw)

    m = _model(horizon=2, history="full")
    assert m.estimand.statistical_model == "M1"
    lam_to_mu = ModelIdentity.custom(fn=fn, description="λ_1 = μ_1")
    with pytest.raises(ProjectionByRewriteRefused, match="declares the model 'M1'"):
        derive(m.estimand, identities=[*m.identities(), lam_to_mu])


def _bogus_ratio_rewrite():
    """ρ_0(A0*, S0*)·ρ_1(A1*, S1*) → ρ_0(A1*, S1*)·ρ_1(A1*, S1*): a weight that reads
    only (s_1, a_1) but is not λ_1."""
    from autoeif.identities import ModelIdentity

    def fn(e):
        def is_lam(n):
            if not isinstance(n, sp.Mul):
                return False
            hs = [type(f).__name__ for f in n.args]
            return "rho_0" in hs and "rho_1" in hs

        def rw(n):
            r0 = [f for f in n.args if type(f).__name__ == "rho_0"][0]
            r1 = [f for f in n.args if type(f).__name__ == "rho_1"][0]
            rest = [f for f in n.args if f not in (r0, r1)]
            return sp.Mul(*rest) * type(r0)(*r1.args) * r1
        return e.replace(is_lam, rw)
    return ModelIdentity.custom(fn=fn, description="bogus ratio rewrite")


def test_a_weight_that_is_not_the_compiled_lambda_is_not_projected():
    """An undeclared rule that moves ρ_0 onto (A1*, S1*) yields a
    stage-1 weight reading only (s_1, a_1). It is not λ_1, so the pass must not treat it
    as E[λ_1 | s_1, a_1]: nothing is projected and the result says why."""
    from autoeif import derive
    from autoeif.mdp._projection import StageStructureError, project_onto_markov_tangent

    m = _model(horizon=2)
    res = derive(m.estimand, identities=[*m.identities(), _bogus_ratio_rewrite()])
    assert "rho_0(A1_star, S1_star)" in str(res.raw)
    assert res.tangent_projection is None and res.unprojected is None
    assert not any(a.startswith("[projection]") for a in res.assumptions)
    notes = [a for a in res.assumptions if "NOT projected" in a]
    assert len(notes) == 1 and notes[0].startswith("[unverified]")
    assert "not to stage 0's own coordinates" in notes[0]
    with pytest.raises(StageStructureError, match="not the compiled cumulative ratio"):
        project_onto_markov_tangent(res.raw, m.estimand.trajectory,
                                    m.estimand.trajectory.compile_tangent("M2"))


def test_the_projection_accepts_both_readings_of_each_ratio():
    """ρ_1 on the full history and on (a_1, s_1) are both stage 1's own ratio (equal a.s.
    in M2); a stage-1 ratio on (a_1, s_0) is neither."""
    from autoeif.mdp._projection import _own_ratio_arguments

    coords = _model(horizon=2).estimand.trajectory
    S0, A0, S1, A1 = (coords.state(0).star(), coords.action(0).star(),
                      coords.state(1).star(), coords.action(1).star())
    assert _own_ratio_arguments(coords, 0) == {(A0, S0)}
    own1 = _own_ratio_arguments(coords, 1)
    assert (A1, S1) in own1 and (A1, S0, A0, S1) in own1 and (A1, S0) not in own1


def test_the_markov_identities_are_refused_outside_m2():
    """The Markov readings carry model="M2"; added to the non-Markov (M1) rule
    set they are refused before anything is rewritten."""
    from autoeif import derive
    from autoeif.mdp._identities.markov import markov_bundle
    from autoeif.mdp._identities.stagewise import checked_coordinates

    mf = _model(horizon=2, history="full")
    bundle = markov_bundle(checked_coordinates(mf))
    assert {i.model for i in bundle} == {"M2"}
    with pytest.raises(RewriteRefused, match="holds in the statistical model 'M2' only"):
        derive(mf.estimand, identities=[*mf.identities(), *bundle])
    from autoeif.identities import apply_identities

    with pytest.raises(RewriteRefused, match="declares 'no model'"):
        apply_identities(sp.Symbol("x"), bundle[:1])


def test_an_unknown_equality_kind_is_refused():
    from autoeif.identities import ModelIdentity, apply_identities

    ident = ModelIdentity.custom(fn=lambda e: e, description="x", equality="roughly")
    with pytest.raises(RewriteRefused, match="unknown equality kind"):
        apply_identities(sp.Symbol("x"), [ident])


def test_the_projection_refuses_a_residual_that_still_reads_the_past():
    """Without M2's almost-sure identities the stage-1 residual R − Q_1(S0, A0, S1, A1)
    reads (S0, A0): not in the block B(R | S1, A1); the formula does not apply."""
    from autoeif.mdp._projection import StageStructureError, project_onto_markov_tangent

    res, _ = _derive_case("F05_finite_h2_nmdp")
    m = _model(horizon=2)
    with pytest.raises(StageStructureError, match="outside the block"):
        project_onto_markov_tangent(res.raw, m.estimand.trajectory,
                                    m.estimand.trajectory.compile_tangent("M2"))


# ===========================================================================
# Numerics on a basis of T_M2 (exact, the benchmark oracle; independent of the
# derivation and of the model compiler)
# ===========================================================================
def _as_discrete(law) -> DiscreteLaw:
    pos = [(o, m) for o, m in law.positive_support()]
    return DiscreteLaw(tuple(law.coords), tuple(tuple(o[c] for c in law.coords) for o, _ in pos),
                       tuple(m for _, m in pos), law.name)


def _inner(masses, a, b):
    return sum((m * x * y for m, x, y in zip(masses, a, b)), F(0))


def _basis_vectors(law):
    from benchmarks.literature_eif.specs.F00_rl_common import markov_tangent_basis

    pts = [o for o, _ in law.positive_support()]
    return [[s(o) for o in pts] for s in markov_tangent_basis(law, 2)]


def _project(masses, basis, f):
    ortho = []
    for v in basis:
        r = list(v)
        for q in ortho:
            c = _inner(masses, r, q) / _inner(masses, q, q)
            r = [x - c * y for x, y in zip(r, q)]
        if _inner(masses, r, r) != 0:
            ortho.append(r)
    out = [F(0)] * len(f)
    for q in ortho:
        c = _inner(masses, f, q) / _inner(masses, q, q)
        out = [a + c * b for a, b in zip(out, q)]
    return out


def _phis(law):
    from benchmarks.literature_eif.specs.F00_rl_common import traj

    t = traj(law, 2)
    pts = [o for o, _ in law.positive_support()]
    masses = [m for _, m in law.positive_support()]

    def common(o):
        return -t.rho + t.v_t(o, 0) + t.eta(o, 0) * (t.v_t(o, 1) - t.q_t(o, 0))
    phi1 = [common(o) + t.lam(o, 1) * (F(o["R"]) - t.q_t(o, 1)) for o in pts]
    phi3 = [common(o) + t.mu_t(o, 1) * (F(o["R"]) - t.q_t(o, 1)) for o in pts]
    return t, pts, masses, phi1, phi3


@lru_cache(maxsize=1)
def _markov_laws():
    from benchmarks.literature_eif.specs.F00_rl_common import markov_trajectory_laws

    return tuple(markov_trajectory_laws(2, n_laws=3, seed=20260918))


def test_the_basis_spans_t_m2_and_matches_the_compiler():
    """The benchmark helper's basis (17 directions at these laws) spans the compiler's T_M2: the two
    projections agree exactly."""
    from autoeif.dsl import RV
    from autoeif.mdp._coordinates import TrajectoryCoordinates
    from autoeif.symbols import reset_registry

    reset_registry()
    coords = TrajectoryCoordinates.from_lists(
        [RV("S0"), RV("S1")], [RV("A0", continuous=False), RV("A1", continuous=False)],
        RV("R"))
    tangent = coords.compile_tangent("M2")
    for law in _markov_laws():
        d = _as_discrete(law)
        basis = _basis_vectors(law)
        assert len(basis) == 13          # 1 + 2 + 4 + 2 + 4 (binary reward)
        assert tangent.in_model(d)
        _t, pts, masses, phi1, phi3 = _phis(law)
        assert tangent.project(d, phi1) == _project(masses, basis, phi1)


def test_projection_of_theorem_1_is_theorem_3_and_the_functions_differ():
    """Π_{T_M2} φ1 = φ3 exactly; φ3 ∈ T_M2, φ1 ∉ T_M2; equal action on every
    permitted score; and φ1 ≠ φ3 as functions."""
    for law in _markov_laws():
        _t, pts, masses, phi1, phi3 = _phis(law)
        basis = _basis_vectors(law)
        assert _project(masses, basis, phi1) == phi3
        assert _project(masses, basis, phi3) == phi3
        assert _project(masses, basis, phi1) != phi1
        for s in basis:
            assert _inner(masses, phi1, s) == _inner(masses, phi3, s)
        assert max(abs(a - b) for a, b in zip(phi1, phi3)) > 0


def test_projected_variance_is_smaller_by_the_gap_formula():
    """Var φ1 − Var φ3 = E[η_1² var(η_0 | s_1) var(R | s_1, a_1)] > 0 at these
    nondegenerate Markov laws (Theorem 4's PROOF, p. 46; its printed condition is
    vacuous at T = 1)."""
    for law in _markov_laws():
        t, pts, masses, phi1, phi3 = _phis(law)
        gap = _inner(masses, phi1, phi1) - _inner(masses, phi3, phi3)
        e0 = t._cond_mean(["S1"], lambda o: t.eta(o, 0))
        e0sq = t._cond_mean(["S1"], lambda o: t.eta(o, 0) ** 2)
        r1 = t._cond_mean(["S1", "A1"], lambda o: F(o["R"]))
        r2 = t._cond_mean(["S1", "A1"], lambda o: F(o["R"]) ** 2)
        formula = sum((m * t.eta(o, 1) ** 2 * (e0sq[(o["S1"],)] - e0[(o["S1"],)] ** 2)
                       * (r2[(o["S1"], o["A1"])] - r1[(o["S1"], o["A1"])] ** 2)
                       for o, m in zip(pts, masses)), F(0))
        assert gap == formula
        assert gap > 0


def _law_from_tables(p0, pb0, trans, pb1, rew, *, states=(0, 1), next_states=(0, 1),
                     rewards=(0, 1)):
    """A Markov law ``p(s0) pb0(a0|s0) p(s1|s0,a0) pb1(a1|s1) p(R|s1,a1)`` (exact)."""
    from benchmarks.literature_eif.harness.dgp import FiniteLaw

    mapping = {}
    for s0 in states:
        for a0 in (0, 1):
            for s1 in next_states:
                for a1 in (0, 1):
                    for r in rewards:
                        m = (p0[s0] * pb0[s0][a0] * trans[(s0, a0)][s1] * pb1[s1][a1]
                             * rew[(s1, a1)][r])
                        if m:
                            mapping[(s0, a0, s1, a1, r)] = m
    return FiniteLaw.from_mapping(("S0", "A0", "S1", "A1", "R"), mapping, name="control")


def _pi_e_table(states):
    from benchmarks.literature_eif.specs.F00_rl_common import PI_E

    return {s: {a: PI_E(a, s) for a in (0, 1)} for s in states}


def test_equality_controls_have_no_gap():
    """φ1 = φ3 when the projection has nothing to remove: (i) π^b_0 = π^e (η_0 ≡ 1);
    (ii) s_1 encodes (s_0, a_0), so E[η_0 | s_1] = η_0 (the counterexample to the
    manifest's paraphrase of Theorem 4)."""
    third, half = F(1, 3), F(1, 2)
    p0 = {0: half, 1: half}
    pb1 = {0: {0: third, 1: 1 - third}, 1: {0: half, 1: half},
           2: {0: half, 1: half}, 3: {0: third, 1: 1 - third}}
    rew = {(s, a): {0: F(1, 4) + F(a, 4), 1: F(3, 4) - F(a, 4)} for s in range(4)
           for a in (0, 1)}
    trans = {(s, a): {0: F(1, 3) + F(s, 6), 1: F(2, 3) - F(s, 6)} for s in (0, 1)
             for a in (0, 1)}
    law_i = _law_from_tables(p0, _pi_e_table((0, 1)), trans, pb1, rew)
    _t, _pts, _m, phi1, phi3 = _phis(law_i)
    assert phi1 == phi3
    pb0 = {0: {0: third, 1: 1 - third}, 1: {0: 1 - third, 1: third}}
    encode = {(s, a): {2 * s + a: F(1)} for s in (0, 1) for a in (0, 1)}
    encode = {k: {s1: v.get(s1, F(0)) for s1 in range(4)} for k, v in encode.items()}
    law_ii = _law_from_tables(p0, pb0, encode, pb1, rew, next_states=range(4))
    t, _pts, _m, phi1, phi3 = _phis(law_ii)
    assert phi1 == phi3
    assert len({t.eta(o, 0) for o, _ in law_ii.positive_support()}) > 1   # η_0 not constant


def test_mutants_of_the_markov_weight_are_rejected():
    """Wrong marginal occupancy and the other mutants: wherever one differs from φ3 it
    fails membership in T_M2 or the equal action on T_M2 (so it is not Π_{T_M2} φ1),
    and each differs at some law."""
    differs: dict = {}
    for law in _markov_laws():
        t, pts, masses, phi1, phi3 = _phis(law)
        basis = _basis_vectors(law)
        e0_s1 = t._cond_mean(["S1"], lambda o: t.eta(o, 0))
        lam_s1 = t._cond_mean(["S1"], lambda o: t.lam(o, 1))
        e0 = law.expect(lambda o: t.eta(o, 0))

        def common(o):
            return -t.rho + t.v_t(o, 0) + t.eta(o, 0) * (t.v_t(o, 1) - t.q_t(o, 0))
        mutants = {
            "μ_1 → η_1·E[η_0]": [common(o) + t.eta(o, 1) * e0 * (F(o["R"]) - t.q_t(o, 1))
                                 for o in pts],
            "μ_1 → E[λ_1 | s_1]": [common(o) + lam_s1[(o["S1"],)] * (F(o["R"]) - t.q_t(o, 1))
                                   for o in pts],
            "μ_1 → η_1/E[η_0 | s_1]": [common(o) + t.eta(o, 1) / e0_s1[(o["S1"],)]
                                       * (F(o["R"]) - t.q_t(o, 1)) for o in pts],
            "stage-1 residual dropped": [common(o) for o in pts],
            "stage-0 residual dropped": [-t.rho + t.v_t(o, 0) + t.mu_t(o, 1)
                                         * (F(o["R"]) - t.q_t(o, 1)) for o in pts],
            "−2Ψ": [v - t.rho for v in phi3],
        }
        for name, mut in mutants.items():
            if mut == phi3:          # the mutant coincides with φ3 at this law
                continue
            differs[name] = True
            in_t = _project(masses, basis, mut) == mut
            same_action = all(_inner(masses, mut, s) == _inner(masses, phi1, s)
                              for s in basis)
            centred = sum((m * v for m, v in zip(masses, mut)), F(0)) == 0
            assert not (in_t and same_action and centred), (law.name, name)
    assert set(differs) == {"μ_1 → η_1·E[η_0]", "μ_1 → E[λ_1 | s_1]", "μ_1 → η_1/E[η_0 | s_1]",
                            "stage-1 residual dropped", "stage-0 residual dropped", "−2Ψ"}


def test_non_markov_counterexample():
    """Outside M2 (a history-dependent law) the projection formula is not valid: the
    compiler refuses the law; and Theorem 3 with the Markov readings does NOT represent
    the derivative (whose representer there is Theorem 1, the M1 EIF) along the blockwise
    Markov directions -- the M2 clauses are load-bearing."""
    from autoeif.model_compiler import LawOutsideModelError
    from benchmarks.literature_eif.specs import F05_finite_h2_nmdp as f05
    from benchmarks.literature_eif.specs.F00_rl_common import PI_E, traj

    law = [lw for lw in f05.laws() if lw.name.startswith("history")][0]
    m = _model(horizon=2)
    tangent = m.estimand.trajectory.compile_tangent("M2")
    d = _as_discrete(law)
    assert len(tangent.law_violations(d)) == 2
    with pytest.raises(LawOutsideModelError):
        tangent.project(d, [F(0)] * len(d.support))
    t = traj(law, 2)
    pts = [o for o, _ in law.positive_support()]
    masses = [mm for _, mm in law.positive_support()]
    q1m = t._cond_mean(["S1", "A1"], lambda o: o["R"])
    pb1m = t._cond_table(["S1"], "A1")

    def eta1m(o):
        return PI_E(o["A1"], o["S1"]) / pb1m[(o["S1"],)][o["A1"]]
    mu1m = t._cond_mean(["S1", "A1"], lambda o: t.eta(o, 0) * eta1m(o))

    def v1m(s1):
        return sum(PI_E(a, s1) * q1m[(s1, a)] for a in (F(0), F(1)))
    q0m = t._cond_mean(["S0", "A0"], lambda o: v1m(o["S1"]))

    def v0m(s0):
        return sum(PI_E(a, s0) * q0m[(s0, a)] for a in (F(0), F(1)))
    phi3m = [-t.rho + v0m(o["S0"]) + t.eta(o, 0) * (v1m(o["S1"]) - q0m[(o["S0"], o["A0"])])
             + mu1m[(o["S1"], o["A1"])] * (F(o["R"]) - q1m[(o["S1"], o["A1"])]) for o in pts]
    phi1 = [-t.rho + t.v_t(o, 0) + t.eta(o, 0) * (t.v_t(o, 1) - t.q_t(o, 0))
            + t.lam(o, 1) * (F(o["R"]) - t.q_t(o, 1)) for o in pts]
    basis = _basis_vectors(law)
    failing = [s for s in basis if _inner(masses, phi3m, s) != _inner(masses, phi1, s)]
    assert failing, "Theorem 3 with Markov readings represented the derivative off M2"


# ===========================================================================
# The typed kind in model 'mdp'
# ===========================================================================
def _spec(model, **over):
    d = {"estimand": {"kind": "trajectory_policy_value",
                      "stages": [["S0", "A0", None], ["S1", "A1", "R"]], "policy": "pi_e"},
         "model": {"kind": model, "observation": ["S0", "A0", "S1", "A1", "R"]}}
    d["model"].update(over)
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def test_model_mdp_derives_t_m2_from_the_trajectory_order():
    t = _spec("mdp").model.tangent
    assert not t.is_full and t.formal_entry_point() == "candidate_isEIF_of_membership"
    assert t.independences == (("A1", ("S0", "A0"), ("S1",)),
                               ("R", ("S0", "A0"), ("S1", "A1")))
    assert _spec("nmdp").model.tangent.is_full


def test_model_mdp_is_refused_where_it_does_not_belong():
    with pytest.raises(SpecError, match="time order"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "trajectory_policy_value",
                         "stages": [["S0", "A0", None], ["S1", "A1", "R"]], "policy": "pi_e"},
            "model": {"kind": "mdp", "observation": ["A0", "S0", "S1", "A1", "R"]}}).validate()
    with pytest.raises(SpecError, match="goes with the 'trajectory_policy_value'"):
        ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                               "model": {"kind": "mdp", "observation": ["S", "A", "Y"]}}
                              ).validate()


@lru_cache(maxsize=1)
def _typed_run():
    from autoeif.pipeline import run

    with tempfile.TemporaryDirectory() as td:
        return run(_spec("mdp"), artifact_dir=td, skip_formal=True)


def test_typed_projection_numerics_and_membership():
    r = _typed_run()
    assert r.contract_binding["derived_candidate_ir_sha256"] == TYPED_IR_SHA
    assert r.contract_binding["projected"] is True
    assert r.projection.ok and r.projection.to_dict()["kind"] == "markov_stage_projection"
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    assert r.numerical.paths == ("model_scores",)
    assert r.tangent.membership == "IN_TANGENT", r.tangent.to_dict()
    assert r.tangent.projection_laws == "NOT_CHECKED"  # Complete geometry exceeds the cap.
    assert r.tangent.excluded_directions_checked > 0
    assert any("only probes checked" in w for w in r.tangent.warnings)
    assert any("THE REPORTED EIF IS A PROJECTION" in w for w in r.warnings)
    text = r.candidate_ir
    assert "(E| (A1 S1)" in text            # μ_1 = CondExp(λ_1 | S1, A1)


def test_the_unprojected_candidate_is_an_influence_function_but_not_in_t_m2():
    from autoeif.ir import from_sympy  # noqa: F401  (documentation of the IR surface)
    from autoeif.numeric_policy import markov_tangent_result, verify_markov_trajectory_value
    from autoeif.pipeline import run

    spec = _spec("mdp")
    with tempfile.TemporaryDirectory() as td:
        r = run(spec, artifact_dir=td, skip_formal=True, project_onto_tangent=False)
    # Not in T_M2, so the output gate withholds it under its refutation verdict;
    # the CHECKED candidate is examined (tests/_gate_access.py).
    assert r.verdict == "CANDIDATE_NOT_EFFICIENT_FOR_MODEL", r.verdict
    assert r.candidate_node is None and "TANGENT_NOT_IN_TANGENT" in r.candidate_withheld["reason_codes"]
    from _gate_access import checked_candidate
    node = checked_candidate(r)
    num = verify_markov_trajectory_value(spec, node)
    assert num.status == "PASS"                       # represents the derivative on T_M2
    tan = markov_tangent_result(spec, node)
    assert tan.membership == "NOT_IN_TANGENT"         # ...but it is not the efficient one


def test_laws_all_outside_m2_are_named_in_the_error():
    """When every supplied law is outside M2 the numerical ERROR says
    so and names the first violated statement, not the bounded density ratio."""
    from autoeif.numeric_policy import verify_markov_trajectory_value
    from benchmarks.literature_eif.specs import F05_finite_h2_nmdp as f05

    spec = _spec("mdp")
    bad = [_as_discrete(lw) for lw in f05.laws() if lw.name.startswith("history")]
    assert bad and all(spec.model.tangent.law_violations(d) for d in bad)
    num = verify_markov_trajectory_value(spec, _typed_run().candidate_node, laws=bad)
    assert num.status == "ERROR"
    assert "outside the declared Markov model M2" in num.reason, num.reason
    assert "bounded density ratio" not in num.reason
    assert spec.model.tangent.law_violations(bad[0])[0] in num.reason


def test_f02_lifts_to_model_mdp_and_aligns():
    from autoeif import derive
    from autoeif.lift import align_candidates, lift_dsl_estimand
    from autoeif.symbols import reset_registry

    reset_registry()
    mod = importlib.import_module("benchmarks.literature_eif.specs.F02_finite_h2_mdp")
    b = mod.CASE.build()
    res = derive(b.estimand, identities=b.identities)
    lift = lift_dsl_estimand(b.estimand)
    assert lift.spec_dict["model"]["kind"] == "mdp"
    assert any("Markov model M2" in c for c in lift.checks)
    typed = _typed_run()
    align = align_candidates(lift, res.raw, dict(res.density_bindings or {}),
                             typed.candidate_sympy)
    assert align["aligned"], align
    assert any("almost-sure identity" in i for i in align["identities"])


def test_f05_still_lifts_to_nmdp():
    from autoeif.lift import lift_dsl_estimand
    from autoeif.symbols import reset_registry

    reset_registry()
    mod = importlib.import_module("benchmarks.literature_eif.specs.F05_finite_h2_nmdp")
    assert lift_dsl_estimand(mod.CASE.build().estimand).spec_dict["model"]["kind"] == "nmdp"


# ===========================================================================
# The Lean route (Markov two-stage): MDP2Value.lean, candidate_isEIF_of_membership on T_M2
# ===========================================================================
from pathlib import Path  # noqa: E402

from autoeif.formal import routes as R  # noqa: E402
from autoeif.formal.config import DEFAULT_CONFIG  # noqa: E402

PROOFS = Path(__file__).resolve().parents[1] / "lean" / "proofs"
lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _d2(stages=(("S0", "A0", None), ("S1", "A1", "R")), **extra):
    est = {"kind": "trajectory_policy_value", "stages": [list(s) for s in stages]}
    est.update(extra)
    obs = [n for st in stages for n in st if n is not None]
    return {"estimand": est, "model": {"kind": "mdp", "observation": obs}}


@lru_cache(maxsize=None)
def _node_of(key):
    import json

    from autoeif.pipeline import run

    d = json.loads(key)
    s = ProblemSpec.from_dict(d)
    s.validate()
    with tempfile.TemporaryDirectory() as td:
        return s, run(s, artifact_dir=td, skip_formal=True).candidate_node


def _sn(d=None):
    import json

    return _node_of(json.dumps(d or _d2(), sort_keys=True))


def _mutant(which):
    from autoeif.ir import Add, CondExp, Const, Mul
    from autoeif.policy_projection import markov_projection_atoms

    s, _node = _sn()
    x = markov_projection_atoms(s)
    m = Const(F(-1))

    def build(w1, drop0=False, theta_k=1):
        parts = [Mul((w1, Add((x["R"], Mul((m, x["q1"])))))), Mul((x["f0"], x["g0"])),
                 Mul((Const(F(-theta_k)), x["theta"]))]
        if not drop0:
            parts.append(Mul((x["eta0"], Add((Mul((x["f012"], x["g1"])), Mul((m, x["q0"])))))))
        return Add(tuple(parts))
    return {"correct": build(x["mu1"]),
            "lambda_kept": build(x["lam1"]),
            "mu_given_S1_only": build(CondExp(x["lam1"], ("S1",))),
            "dropped_stage0_residual": build(x["mu1"], drop0=True),
            "double_centring": build(x["mu1"], theta_k=2)}[which]


KERNEL_MUTANTS = ("lambda_kept", "mu_given_S1_only", "dropped_stage0_residual",
                  "double_centring")


def test_the_route_selects_the_markov_prelude_and_states_its_scope():
    s, node = _sn()
    route = R.PolicyValueRoute()
    assert route.applies(s, node), route.why_not(s, node)
    assert _mutant("correct") == node
    art = route.generate(s, node)
    assert "AutoEIF.MarkovTangent.MDP2Value.MDP2DensityLaw" in art.expected_type
    assert "AutoEIF.MarkovTangent.MDP2Value.TM2" in art.expected_type
    assert "TangentAbstract.tangentSpace spec" in art.expected_type
    sc = art.scope
    assert (sc.candidate_representation, sc.tangent_connection, sc.candidate_membership) == (
        "PROVED", "PROVED", "PROVED")
    notes = " ".join(sc.notes)
    assert "NOT claimed: the maximal tangent set" in notes
    text = " ".join(art.assumptions)
    for needle in ("[markov_model_M2]", "policy_markov", "emission_markov",
                   "The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′",
                   "The reward r_t satisfies 0 ≤ r_t ≤ R_max", "DERIVED from M2's factorisation"):
        assert needle in text, needle
    hyp = " ".join(a for a in art.assumptions if a.startswith(("[bounded", "[markov")))
    for bad in ("candidate", "influence function", "efficien"):
        assert bad not in hyp, bad


def test_the_generated_source_is_in_the_restricted_language():
    from autoeif.formal.runner import restricted_language_violation

    s, node = _sn()
    art = R.PolicyValueRoute().generate(s, node)
    assert restricted_language_violation(art.source) is None
    assert "theorem autoeif_certificate" in art.source
    assert "AutoEIF.MarkovTangent.MDP2Value.mu1 P" in art.candidate_binding[0]


def test_the_nmdp_route_is_unchanged_for_f05():
    from autoeif.formal import nmdp2_value_codegen  # noqa: F401

    d = _d2()
    d["model"]["kind"] = "nmdp"
    s = ProblemSpec.from_dict(d)
    s.validate()
    assert R.PolicyValueRoute._prelude_name(s) == "NMDP2Value.lean"
    assert R.PolicyValueRoute._prelude_name(_sn()[0]) == "MDP2Value.lean"


def test_the_witness_includes_the_prelude_byte_for_byte_and_no_sorry():
    import re

    prelude = (PROOFS / "MDP2Value.lean").read_text(encoding="utf-8")
    witness = (PROOFS / "MDP2ValueWitness.lean").read_text(encoding="utf-8")
    assert witness.startswith(prelude)
    tail = witness[len(prelude):]
    assert not any(ln.startswith("import ") for ln in tail.splitlines())
    for name in ("witness_law", "witness_lambda_ne_mu", "witness_projection_nontrivial",
                 "witness_strict", "nonMarkov_counterexample"):
        assert f"theorem {name}" in tail, name
    for src in (prelude, tail):
        code = re.sub(r"/-.*?-/", " ", src, flags=re.S)
        code = re.sub(r"--[^\n]*", " ", code)
        for bad in ("sorry", "admit", "native_decide"):
            assert not re.search(rf"(?<![A-Za-z_]){bad}(?![A-Za-z_])", code), bad
        assert not re.search(r"^\s*axiom\s", code, re.M)
        assert not re.search(r"^\s*omit\s", code, re.M)


def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=3000,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


_COUNTING = _d2(stages=(("X0", "B0", None), ("X1", "B1", "Y")), policy="pe",
                state_measure="counting")


@lean_available
@pytest.mark.parametrize("d", [None, _COUNTING], ids=["default", "counting_renamed"])
def test_the_certificate_verifies_bound(d, tmp_path):
    s, node = _sn(d)
    art = R.PolicyValueRoute().generate(s, node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", KERNEL_MUTANTS)
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    s, _node = _sn()
    art = R.PolicyValueRoute().generate(s, _mutant(which))
    res = _check(art, tmp_path, f"{which}.lean")
    assert res.status == "PROOF_FAILED", (which, res.to_dict())


@lean_available
def test_a_tampered_derivative_binding_is_refused(tmp_path):
    s, node = _sn()
    art = R.PolicyValueRoute().generate(s, node)
    b = list(art.candidate_binding)
    b[1] = b[1].replace("(_root_.innerSL ℝ", "(2 : ℝ) • (_root_.innerSL ℝ", 1)
    assert tuple(b) != art.candidate_binding
    res = _check(art, tmp_path, "tamper.lean", binding=tuple(b))
    assert res.status == "REJECTED", res.to_dict()
    assert "binding does not match" in res.reason and "BINDS-ERROR" in res.reason, res.reason


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact, parse_axioms

    source = (PROOFS / "MDP2ValueWitness.lean").read_text(encoding="utf-8")
    res = check_artifact(source, "AutoEIF.MDP2ValueWitness.witness_law",
                         tmp_path / "witness.lean", timeout=3000)
    assert res.status == "VERIFIED", f"{res.status} — {res.reason}\n{res.stderr}"
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in ("AutoEIF.MDP2ValueWitness.witness_law",
                "AutoEIF.MDP2ValueWitness.witness_projection_nontrivial",
                "AutoEIF.MDP2ValueWitness.witness_strict",
                "AutoEIF.MDPWitness.nonMarkov_counterexample"):
        axioms = parse_axioms(out, thm)
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (thm, axioms)


@lean_available
def test_f02_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import lift_dsl_estimand, run_lifted
    from autoeif.pipeline import Verdict
    from autoeif.symbols import reset_registry

    reset_registry()
    mod = importlib.import_module("benchmarks.literature_eif.specs.F02_finite_h2_mdp")
    lift = lift_dsl_estimand(mod.CASE.build().estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    assert pres.verdict == Verdict.FORMALLY_VERIFIED, (pres.verdict, pres.warnings)
    assert f.candidate_bound and f.derivative_bound
    assert pres.tangent.membership == "IN_TANGENT"


# ------------------------------------------------- Markov-form (textbook) atoms

def _replace(node, old, new):
    """Replace every occurrence of the IR node ``old`` by ``new``."""
    import dataclasses

    if node == old:
        return new
    if dataclasses.is_dataclass(node):
        changes = {}
        for f in dataclasses.fields(node):
            v = getattr(node, f.name)
            if isinstance(v, tuple):
                nv = tuple(_replace(a, old, new) if hasattr(a, "serialize") else a for a in v)
            elif hasattr(v, "serialize"):
                nv = _replace(v, old, new)
            else:
                nv = v
            if nv != v:
                changes[f.name] = nv
        return dataclasses.replace(node, **changes) if changes else node
    return node


def _markov_form(which):
    """AutoEIF's own candidate with atoms in the TEXTBOOK (Markov-conditional) spelling a
    reference solution or a text round trip produces: ``μ₁ = E[g | (A1, S1)]`` with the ratio
    product ``g`` flattened (not the kernel's nested ``η₀·η₁``; either pair order), and
    ``E[R | (A1, S1)]`` for the compiled ``q1(H_a1)``. Plus two mutants that must stay
    refused: ``μ₁`` conditioned on ``S1`` only, and a ratio that is not ``λ₁``."""
    from autoeif.ir import CondExp, Mul, Pow
    from autoeif.policy_projection import markov_projection_atoms

    s, node = _sn()
    x = markov_projection_atoms(s)
    flat = Mul((Pow(x["f01"], -1), Pow(x["f0123"], -1), x["f0"], x["f012"], x["pe0"],
                x["pe1"]))
    not_lam1 = Mul((Pow(x["f01"], -1), x["f0"], x["pe0"], x["pe1"]))
    q1m = CondExp(x["R"], ("A1", "S1"))
    forms = {
        "mu_flat_AS": _replace(node, x["mu1"], CondExp(flat, ("A1", "S1"))),
        "mu_flat_SA": _replace(node, x["mu1"], CondExp(flat, ("S1", "A1"))),
        "q1_markov": _replace(node, x["q1"], q1m),
        "both": _replace(_replace(node, x["mu1"], CondExp(flat, ("A1", "S1"))), x["q1"], q1m),
        "mu_flat_given_S1_only": _replace(node, x["mu1"], CondExp(flat, ("S1",))),
        "mu_flat_wrong_ratio": _replace(node, x["mu1"], CondExp(not_lam1, ("A1", "S1"))),
    }
    out = forms[which]
    assert out != node, which
    return s, out


MARKOV_FORMS = ("mu_flat_AS", "mu_flat_SA", "q1_markov", "both")
MARKOV_FORM_MUTANTS = ("mu_flat_given_S1_only", "mu_flat_wrong_ratio")


def test_markov_form_atoms_are_read_for_the_proof_and_bound_literally():
    """The reader recognises the textbook spellings (so the proof search finds the binding)
    but the candidate is bound to Lean AS WRITTEN; the generated proof states each identity
    as a `have` the kernel checks (`mu1_of_pair_*` pointwise + `sig_pair`, `q1_markov_pair_*`
    almost surely). Nothing is rewritten before Lean sees it."""
    from autoeif.formal import mdp2_value_codegen as cg

    s, node = _markov_form("both")
    plan = cg.binding_plan(s, node)
    assert plan is not None, "the Markov-form candidate must be readable as Theorem 3"
    assert len(plan["mu_nodes"]) == 1 and len(plan["q_nodes"]) == 1
    art = R.PolicyValueRoute().generate(s, node)
    binding = art.candidate_binding[0]
    assert "MeasurableSpace.comap" in binding and ".mu1 P" not in binding
    assert "mu1_of_pair_AS" in art.source and "q1_markov_pair_AS" in art.source
    assert "rw [hμ0]" in art.source and "filter_upwards [hq0]" in art.source
    s, node = _markov_form("mu_flat_SA")
    assert "mu1_of_pair_SA" in R.PolicyValueRoute().generate(s, node).source
    # AutoEIF's own candidate is untouched: structural match, no identity to prove
    s, own = _sn()
    plan = cg.binding_plan(s, own)
    assert plan is not None and plan["mu_nodes"] == [] and plan["q_nodes"] == []
    gen = R.PolicyValueRoute().generate(s, own).source.split("namespace AutoEIF.Generated")[-1]
    assert "have hμ" not in gen and "have hq" not in gen      # (the prelude declares the lemmas)


@pytest.mark.parametrize("which", MARKOV_FORM_MUTANTS)
def test_a_markov_form_mutant_is_not_read_as_theorem_3(which):
    from autoeif.formal import mdp2_value_codegen as cg

    s, node = _markov_form(which)
    assert cg.binding_plan(s, node) is None
    gen = R.PolicyValueRoute().generate(s, node).source.split("namespace AutoEIF.Generated")[-1]
    assert "have hμ" not in gen                               # emitted anyway; Lean refuses


@lean_available
@pytest.mark.parametrize("which", MARKOV_FORMS)
def test_a_markov_form_candidate_certifies(which, tmp_path):
    s, node = _markov_form(which)
    art = R.PolicyValueRoute().generate(s, node)
    res = _check(art, tmp_path, f"{which}.lean")
    assert res.status == "VERIFIED", (which, res.to_dict())
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", MARKOV_FORM_MUTANTS)
def test_a_markov_form_mutant_is_rejected_by_the_kernel(which, tmp_path):
    s, node = _markov_form(which)
    art = R.PolicyValueRoute().generate(s, node)
    res = _check(art, tmp_path, f"{which}.lean")
    assert res.status == "PROOF_FAILED", (which, res.to_dict())
