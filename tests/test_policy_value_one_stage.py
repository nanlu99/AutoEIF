"""F01 -- the value of a fixed, known evaluation policy over one stage.

Kallus and Uehara (JMLR 2020; arXiv:1908.08526v3), Theorem 3 at one stage:
``ρ(P) = E_{π^e}[R]`` from ``O = (S0, A0, R)`` drawn under a behaviour policy, with
``φ = η_0(S0, A0)(R − q_0(S0, A0)) + v_0(S0) − ρ``, ``η_0 = π^e/π^b``,
``q_0 = E[R | S0, A0]``, ``v_0(s) = Σ_a π^e(a | s) q_0(s, a)``.

Properties pinned for this kind:

* the MDP class's rewriting rules are written once per stage and generated for
  every stage; F01 (one stage) refolds to Kallus and Uehara's notation; F02's (two
  stages) output is the Markov projection of Theorem 1's function;
* three or more stages are supported: the density registration is in trajectory
  order and the rules are generated at every stage (tests/test_policy_value_three_stage.py);
* the shared builders declare ``π^e`` Fixed: formulas unchanged, only the
  dependency record and the assumption text change;
* the general typed kind ``trajectory_policy_value`` (a list of stages, each a
  state, an action and a reward; one to three stages), with a semantic lift;
* the numerical layer tests the policy family (stochastic, deterministic,
  state-independent, fixed at the behaviour policy, a seeded random batch,
  near-boundary), exactly, on strictly positive finite laws; the eight prepared
  mutants fail; laws violating the bounded ratio are skipped with the reason;
* the certificate's hypotheses are Kallus and Uehara's Assumption 1 (bounded density
  ratio) and Assumption 2 (bounded rewards; R in L² derived), and the theorem is
  general in the state and action spaces.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import tempfile
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import pytest
import sympy as sp

from autoeif.formal import policy_value_codegen as pvc
from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import (
    Add,
    CondExp,
    Const,
    IRNode,
    Mul,
    Pow,
    serialize,
)
from autoeif.pipeline import Verdict
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]
PROOFS = REPO / "lean" / "proofs"
BASELINE = REPO / "tests/fixtures/baseline_inputs/baseline_77b980321011.json"

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

#: F02's unprojected refolded output (baseline row of the corpus baseline): its srepr hash
#: and its printed text. F02 is projected onto the Markov model's tangent space
#: (tests/test_markov_projection_two_stage.py pins the projected output); this is the
#: unprojected output, kept as the reference the projection differs from.
F02_SREPR_SHA = "6e13d78fb6fe2cbe2fb04f90e2a4f096828ce582f96f6fdeef3d5f4d87ca96b8"
#: F02's output since Kallus and Uehara's Theorem 3 (μ_1 named).
F02_PROJECTED_SREPR_SHA = "577af254ccb183ef39d9410fb5c6ed33f762360118883ed8cc43ce1ce75299e8"
F02_TEXT = ("R_star*rho_0(A0_star, S0_star)*rho_1(A1_star, S1_star) - psi - "
            "EV_S0A0(S0_star, A0_star)*rho_0(A0_star, S0_star) - Q(S1_star, A1_star)*"
            "rho_0(A0_star, S0_star)*rho_1(A1_star, S1_star) + U(S0_star) + "
            "V(S1_star)*rho_0(A0_star, S0_star)")
#: F01's raw derivation (no identities).
F01_RAW_SREPR_SHA = "f70555faa1c3d4b561792913d1fc352c958e493e54f7f6e3421ee3044367da4d"
#: F01's refolded derivation.
F01_REFOLDED_SREPR_SHA = "3e119d7c4ea478ada5c18cd283ffc1aa53dba372f456d384d6c9bf8abdae176c"
#: F03's raw output text in the baseline row (sha256 of the text).
F03_TEXT_SHA = "bcefe643292c96ae10beffa285aaa7ac2ca38b594a68cc656f261b225d370486"
#: The typed derivation's canonical IR (with π^e admitted).
TYPED_IR_SHA = "1e8dbf089fb242262e324057ad12ddf5acabd31dd2814900b06fab732cc07f06"

UNVERIFIED_PI_E = "[unverified] pi_e was not declared"


def _sha(e) -> str:
    return hashlib.sha256(sp.srepr(e).encode()).hexdigest()


# ---------------------------------------------------------------------------
# the rules generated at every stage (and F02 unchanged)
# ---------------------------------------------------------------------------
def _derive_case(module: str):
    import importlib

    from autoeif import derive
    from autoeif.symbols import reset_registry

    reset_registry()
    mod = importlib.import_module(f"benchmarks.literature_eif.specs.{module}")
    bundle = mod.CASE.build()
    return derive(bundle.estimand, identities=bundle.identities or None), bundle


def test_f02_output_is_byte_identical():
    """F02's output is the projection of Theorem 1's function onto the Markov
    model's tangent space (Theorem 3, μ_1 named), so it differs from the
    unprojected refold F02_TEXT (the baseline row). What does not change is the
    derivation: the same lowered target and compiled derivative, and the same
    dependence on P."""
    res, _bundle = _derive_case("F02_finite_h2_mdp")
    assert _sha(res.raw) == F02_PROJECTED_SREPR_SHA
    assert _sha(res.raw) != F02_SREPR_SHA
    baseline = json.loads(BASELINE.read_text())["results"]["F02_finite_h2_mdp"]
    assert baseline["raw_output"] == F02_TEXT
    assert str(res.raw) != F02_TEXT and "mu_1(S1_star, A1_star)" in str(res.raw)
    assert res.dependency_contract()["sources"] == ["fixed:pi_e", "law:P"]


def test_f05_has_its_own_builder_and_the_same_derivative():
    """The non-Markov two-stage route F05 does not run F02's bundle (its own full-history builder, model
    and rules: tests/test_policy_value_nonmarkov_two_stage.py); the two rows still share the lowered
    target and the compiled derivative (F02's output is projected onto the Markov model's tangent space)."""
    from benchmarks.literature_eif.specs import F02_finite_h2_mdp as f02
    from benchmarks.literature_eif.specs import F05_finite_h2_nmdp as f05

    assert f05.CASE.build is not f02.build_h2
    res05, _ = _derive_case("F05_finite_h2_nmdp")
    res02, _ = _derive_case("F02_finite_h2_mdp")
    assert _sha(res02.raw) == F02_PROJECTED_SREPR_SHA
    assert _sha(res05.raw) != F02_PROJECTED_SREPR_SHA
    trace = [t["sha256"] for t in res05.dependency_contract()["trace"][:2]]
    assert trace == [t["sha256"] for t in res02.dependency_contract()["trace"][:2]]


def test_f01_refolds_to_the_paper_shape():
    """F01 passes ``model.identities()`` as F02 does; the output is
    ``ρ_0 (R* − Q) + U − psi`` with nothing else in it."""
    res, bundle = _derive_case("F01_bandit_h1")
    assert bundle.identities
    s0, a0, r = (sp.Symbol(n, real=True) for n in ("S0_star", "A0_star", "R_star"))
    rho0, Q, U = sp.Function("rho_0"), sp.Function("Q"), sp.Function("U")
    expected = rho0(a0, s0) * (r - Q(s0, a0)) + U(s0) - sp.Symbol("psi")
    assert sp.expand(res.raw - expected) == 0
    assert _sha(res.raw) == F01_REFOLDED_SREPR_SHA
    assert {type(f).__name__ for f in res.raw.atoms(sp.Function)} == {"rho_0", "Q", "U"}
    assert res.dependency_contract()["sources"] == ["fixed:pi_e", "law:P"]


def test_the_stage_rules_carry_their_definitions():
    """Each name in F01's output arrives with its definition (the notation map in the
    case module quotes these): π^b_0, ρ_0, Q, U and Ψ; no [unverified] line."""
    res, _ = _derive_case("F01_bandit_h1")
    text = "\n".join(res.assumptions)
    for needle in ("π^b_0(A0 | S0) = f(S0, A0) / f(S0)",
                   "ρ_0(A0, S0) = π^e(A0 | S0) / π^b_0(A0 | S0)",
                   "Q(S0, A0) = E_P[R | S0, A0]",
                   "U(S0) = E_P[R · ρ_0 | S0] = E_{π^e}[R | S0]",
                   "Ψ(P) = E_P[ρ_0 · R]"):
        assert needle in text, needle
    assert UNVERIFIED_PI_E not in text


def test_f01_raw_derivation_is_unchanged():
    """The rules only NAME things: the raw derivation of the same estimand is byte for
    byte the pinned raw derivation."""
    from autoeif import derive
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    m = mdp_dr_ope_model(horizon=1)
    res = derive(m.estimand)
    assert _sha(res.raw) == F01_RAW_SREPR_SHA
    baseline = json.loads(BASELINE.read_text())["results"]["F01_bandit_h1"]
    assert str(res.raw) == baseline["raw_output"]


def test_renamed_coordinates_refold_identically():
    """Nothing is matched by name: renamed coordinates and a caller's Fixed policy give
    the same shape, and the record says ``fixed:pe``."""
    from autoeif import derive
    from autoeif.dsl import Fixed
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    Fixed("pe", arity=2)
    m = mdp_dr_ope_model(horizon=1, name_S="X", name_A="B", name_R="Y", pi_e=sp.Function("pe"))
    res = derive(m.estimand, identities=m.identities())
    x, b, y = (sp.Symbol(n, real=True) for n in ("X0_star", "B0_star", "Y_star"))
    rho0, Q, U = sp.Function("rho_0"), sp.Function("Q"), sp.Function("U")
    assert sp.expand(res.raw - (rho0(b, x) * (y - Q(x, b)) + U(x) - sp.Symbol("psi"))) == 0
    assert res.dependency_contract()["sources"] == ["fixed:pe", "law:P"]


def test_a_rule_leaves_a_near_miss_unchanged():
    """A stage value with the density ratio read at the wrong arguments, a squared
    ratio in the centring atom, or a regression on the wrong history are not renamed."""
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.mdp._identities.stagewise import (
        psi_centring,
        stage_value_alias,
        terminal_regression_alias,
    )
    from autoeif.symbols import Expectation, reset_registry

    reset_registry()
    m = mdp_dr_ope_model(horizon=1)
    c = m.trajectory_coordinates()
    S, A, R_ = (sp.Symbol(n, real=True) for n in ("S0", "A0", "R"))
    Ss, As = sp.Symbol("S0_star", real=True), sp.Symbol("A0_star", real=True)
    rho0 = sp.Function("rho_0")
    good_v = Expectation(R_ * rho0(A, Ss), sp.Eq(S, Ss))
    assert stage_value_alias(c, 0).apply(good_v) == sp.Function("U")(Ss)
    for near in (Expectation(R_ * rho0(As, Ss), sp.Eq(S, Ss)),           # ratio held
                 Expectation(R_ ** 2 * rho0(A, Ss), sp.Eq(S, Ss)),        # R squared
                 Expectation(R_ * rho0(A, Ss) ** 2, sp.Eq(S, Ss))):       # ratio twice
        assert stage_value_alias(c, 0).apply(near) == near
    assert psi_centring(c).apply(Expectation(R_ * rho0(A, S))) == sp.Symbol("psi")
    near_psi = Expectation(R_ * rho0(A, S) ** 2)
    assert psi_centring(c).apply(near_psi) == near_psi
    q_wrong = Expectation(R_, sp.Eq(S, Ss))
    assert terminal_regression_alias(c).apply(q_wrong) == q_wrong


def test_the_stage_value_rule_substitutes_the_pinned_history_into_its_factor():
    """Inside ``E[· | S0 = s*]`` the conditioned coordinate IS ``s*``, so a
    factor mentioning it leaves the average with ``s*`` substituted
    (``E[R·S0·ρ0 | S0 = s*] = s*·U(s*)``, never ``S0·U(s*)`` with ``S0`` free); a factor
    still mentioning a trajectory coordinate, or holding a nested average, is not
    rewritten."""
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.mdp._identities.stagewise import stage_value_alias
    from autoeif.symbols import Expectation, reset_registry

    reset_registry()
    c = mdp_dr_ope_model(horizon=1).trajectory_coordinates()
    S, A, R_ = (sp.Symbol(n, real=True) for n in ("S0", "A0", "R"))
    Ss, Rs = sp.Symbol("S0_star", real=True), sp.Symbol("R_star", real=True)
    rho0, h, U = sp.Function("rho_0"), sp.Function("h"), sp.Function("U")
    rule = stage_value_alias(c, 0)
    # the conditioned coordinate is substituted
    out = rule.apply(Expectation(R_ * S * rho0(A, Ss), sp.Eq(S, Ss)))
    assert out == Ss * U(Ss) and S not in out.free_symbols
    out = rule.apply(Expectation(R_ * h(S) * rho0(A, Ss), sp.Eq(S, Ss)))
    assert out == h(Ss) * U(Ss) and S not in out.free_symbols
    # a factor free of the trajectory (the observation's reward) still leaves
    assert rule.apply(Expectation(R_ * Rs * rho0(A, Ss), sp.Eq(S, Ss))) == Rs * U(Ss)
    # an integrated coordinate in the factor, or a nested average: not rewritten
    for keep in (Expectation(R_ * A * rho0(A, Ss), sp.Eq(S, Ss)),
                 Expectation(R_ * h(A, S) * rho0(A, Ss), sp.Eq(S, Ss)),
                 Expectation(R_ * Expectation(h(S)) * rho0(A, Ss), sp.Eq(S, Ss))):
        assert rule.apply(keep) == keep, keep


def test_a_fixed_name_cannot_become_a_nuisance_and_vice_versa():
    """One name, one object, in both registration orders -- provenance
    consults the fixed registry first, so a Nuisance under a Fixed name would
    silently be recorded as fixed."""
    from autoeif.dsl import RV, Fixed, Nuisance
    from autoeif.provenance import FixedObjectError
    from autoeif.symbols import reset_registry

    reset_registry()
    S, A = RV("S0"), RV("A0", continuous=False)
    Fixed("pi_e", arity=2)
    with pytest.raises(FixedObjectError, match="declared Fixed"):
        Nuisance("pi_e", ("conditional_expectation", (A, S)))
    reset_registry()
    S, A = RV("S0"), RV("A0", continuous=False)
    Nuisance("pi_e", ("conditional_expectation", (A, S)))
    with pytest.raises(FixedObjectError, match="registered Nuisance"):
        Fixed("pi_e", arity=2)
    reset_registry()


@pytest.mark.parametrize("builder", ["infinite_horizon", "average_reward"])
def test_pi_e_is_declared_fixed_in_the_stationary_builders(builder):
    """Every shared decision-process builder declares
    its default evaluation policy Fixed (arity two), the same SymPy head as before."""
    from autoeif import provenance as prov
    from autoeif.mdp.average_reward import average_reward_dr_ope_model
    from autoeif.mdp.infinite_horizon import infinite_horizon_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    m = (infinite_horizon_dr_ope_model(gamma=sp.Rational(9, 10))
         if builder == "infinite_horizon" else average_reward_dr_ope_model())
    assert prov.is_fixed_atom(m.pi_e) and m.pi_e == sp.Function("pi_e")
    assert prov.fixed_atoms()[m.pi_e].arity == 2


@pytest.mark.parametrize("horizon", [1, 2, 3, 4])
def test_the_raw_path_at_three_or_more_stages_states_what_it_is(horizon):
    """The public raw path at three or more stages carries a statement. The density
    registration is in trajectory order (checked). The default (Markov) model DECLARES M2 at
    every horizon from two on and `derive` projects onto its tangent space: the raw
    path (no rules) is a shape the projection cannot read, so it carries exactly one
    [unverified] statement that it is NOT projected -- an influence function of M2 but
    not its efficient one -- and nothing else. One stage and the full-history model
    carry nothing; the builder attaches no standing caveat."""
    from autoeif import derive
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    m = mdp_dr_ope_model(horizon=horizon)
    assert tuple(getattr(m.estimand, "caveats", ())) == ()
    if horizon == 1:
        assert getattr(m.estimand, "statistical_model", "") == ""
        return
    assert m.estimand.statistical_model == "M2"
    if horizon <= 3:
        notes = [a for a in derive(m.estimand).assumptions if a.startswith("[unverified]")]
        assert len(notes) == 1 and notes[0].startswith(
            "[unverified] NOT projected onto the Markov model's tangent space T_M2"), notes
        assert "UNPROJECTED" not in notes[0] and "known defect" not in notes[0]
    reset_registry()
    full = mdp_dr_ope_model(horizon=horizon, history="full").estimand
    assert getattr(full, "caveats", ()) == () and full.statistical_model == "M1"


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_pi_e_is_declared_fixed_in_the_shared_builder(horizon):
    """The design: the default policy is a Fixed object, so the record says
    ``fixed:pi_e``, the [unverified] line is gone and proof mode accepts the input;
    the derivation itself is unchanged (the head is the same SymPy function)."""
    from autoeif import derive
    from autoeif import provenance as prov
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    m = mdp_dr_ope_model(horizon=horizon)
    assert prov.is_fixed_atom(m.pi_e) and m.pi_e == sp.Function("pi_e")
    with prov.mode(prov.FORMAL):
        res = derive(m.estimand)
    assert res.dependency_contract()["sources"] == ["fixed:pi_e", "law:P"]
    assert not any(a.startswith(UNVERIFIED_PI_E) for a in res.assumptions)


def test_a_callers_undeclared_policy_stays_undeclared():
    from autoeif import derive
    from autoeif import provenance as prov
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    m = mdp_dr_ope_model(horizon=1, pi_e=sp.Function("pi_user"))
    res = derive(m.estimand)
    assert "unknown:pi_user" in res.dependency_contract()["sources"]
    with pytest.raises(prov.UndeclaredProvenance, match="pi_user"):
        with prov.mode(prov.FORMAL):
            derive(m.estimand)


@pytest.mark.parametrize("horizon", [3, 4])
def test_three_or_more_stages_are_supported(horizon):
    """The rules are generated at every stage, so three or more stages are not
    refused (tests/test_policy_value_three_stage.py)."""
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.symbols import all_rvs, reset_registry

    reset_registry()
    m = mdp_dr_ope_model(horizon=horizon)
    assert [r.name for r in all_rvs()] == list(m.trajectory_coordinates().joint_order)
    assert len(m.identities()) > 0


def test_f03_raw_output_is_the_projected_refold():
    """F03's output is the projected refold (Theorem 3, pinned in
    tests/test_markov_projection_three_stage.py), not the baseline row's text,
    which calls the evaluation policy on a state pair; it carries no
    [unverified] statement: the projection was applied, its record travels on the
    result."""
    baseline = json.loads(BASELINE.read_text())["results"]["F03_finite_h3_mdp"]
    assert hashlib.sha256(baseline["raw_output"].encode()).hexdigest() == F03_TEXT_SHA
    assert "pi_e(S1_star, S0_star)" in baseline["raw_output"]
    res, bundle = _derive_case("F03_finite_h3_mdp")
    assert bundle.identities
    assert str(res.raw) != baseline["raw_output"] and "Held" not in str(res.raw)
    assert res.dependency_contract()["sources"] == ["fixed:pi_e", "law:P"]
    assert not any(a.startswith("[unverified]") for a in res.assumptions), res.assumptions
    assert res.tangent_projection and res.tangent_projection["model"] == "M2"
    assert not any("known defect" in a or "UNPROJECTED" in a for a in res.assumptions)


def test_the_coordinate_contract_is_checked():
    from autoeif.dsl import RV
    from autoeif.mdp._coordinates import CoordinateContractError, TrajectoryCoordinates
    from autoeif.symbols import reset_registry

    reset_registry()
    S, A, Rv = RV("S0"), RV("A0", continuous=False), RV("R")
    c = TrajectoryCoordinates.from_lists([S], [A], Rv)
    assert c.joint_order == ("S0", "A0", "R")
    assert [rv.name for rv in c.state_history(0)] == ["S0"]
    assert [rv.name for rv in c.action_history(0)] == ["S0", "A0"]
    c.check_registry(["S0", "A0", "R"])
    with pytest.raises(CoordinateContractError, match=r"f\(S0, A0, R\).*\(A0, S0, R\)"):
        c.check_registry(["A0", "S0", "R"])


# ---------------------------------------------------------------------------
# the typed kind
# ---------------------------------------------------------------------------
def _d(stages=(("S0", "A0", "R"),), observation=None, **extra):
    est = {"kind": "trajectory_policy_value", "stages": [list(s) for s in stages]}
    est.update(extra)
    obs = list(observation or [n for st in stages for n in st if n is not None])
    return {"estimand": est, "model": {"kind": "nonparametric", "observation": obs}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


@pytest.mark.parametrize("d,match", [
    (_d(stages=()), "non-empty list"),
    (_d(stages=(("S0", "A0", "R0"), ("S1", "A1", "R"))), "only the LAST stage"),
    (_d(stages=(("S0", "A0", None), ("S1", "A1", "R"))), "non-Markov model M1"),
    (_d(stages=(("S0", "A0", "R0"), ("S1", "A1", "R1"), ("S2", "A2", "R2"),
                ("S3", "A3", "R"))),
     "not supported by 'trajectory_policy_value'"),
    # three stages are accepted since the three-stage Markov projection; an intermediate reward is still refused
    (_d(stages=(("S0", "A0", "R0"), ("S1", "A1", "R1"), ("S2", "A2", "R"))),
     "only the LAST stage"),
    (_d(stages=(("S0", "A0", "S0"),)), "distinct"),
    (_d(stages=(("S0", "S0prime", "R"),)), "integration variables"),
    (_d(policy="A0"), "fixed function"),
    (_d(policy="f_S0_A0"), "density head"),
    (_d(stages=(("S0", "A0", "S0_A0"),)), "joint density head"),
    (_d(state_measure="gaussian"), "state_measure"),
    (_d(observation=("S0", "A0", "R", "W")), "observes exactly"),
])
def test_the_typed_input_is_validated(d, match):
    with pytest.raises(SpecError, match=match):
        _spec(d)


def test_four_or_more_stages_are_refused_on_the_typed_surface_with_the_reason():
    """Three stages are accepted since the three-stage Markov projection (tests/test_markov_projection_three_stage.py); four
    are refused with the reason."""
    with pytest.raises(SpecError) as err:
        _spec(_d(stages=tuple((f"S{t}", f"A{t}", f"R{t}") for t in range(4))))
    msg = str(err.value)
    assert "a process with 4 stages" in msg
    # the density-registration reason does not apply
    assert "registers every state" not in msg and "four or more stages" in msg


def test_a_restricted_model_is_refused_with_the_reason():
    d = _d()
    d["model"] = {"kind": "factorized", "observation": ["S0", "A0", "R"],
                  "factors": [{"of": "S0", "status": "known"},
                              {"of": "A0", "given": ["S0"]},
                              {"of": "R", "given": ["S0", "A0"]}]}
    with pytest.raises(SpecError, match="KNOWN initial-state law is a different estimand"):
        _spec(d)


def test_the_estimand_states_kallus_ueharas_assumptions():
    s = _spec(_d())
    text = "\n".join(s.estimand.assumptions())
    assert "Assumption 1" in text and "0 ≤ η_0 ≤ C" in text
    assert "Assumption 2" in text and "0 ≤ R ≤ R_max" in text
    assert "fixed and known" in text
    assert "Kallus & Uehara 2020" in s.estimand.describe()
    assert s.estimand.params == {"stages": (("S0", "A0", "R"),), "policy": "pi_e",
                                 "state_measure": "lebesgue"}


def test_state_measure_belongs_to_this_kind_only():
    with pytest.raises(SpecError, match="belongs to the 'trajectory_policy_value' kind"):
        ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y",
                                            "state_measure": "lebesgue"},
                               "model": {"kind": "nonparametric", "observation": ["Y"]}})


# ---------------------------------------------------------------------------
# the typed derivation and the numerical layer
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _run_json(dj, skip_formal=True):
    from autoeif.pipeline import run

    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(json.loads(dj)), artifact_dir=tmp, skip_formal=skip_formal)


def _run(d=None, skip_formal=True):
    return _run_json(json.dumps(d or _d(), sort_keys=True), skip_formal)


def _node(d=None):
    return _run(d).candidate_node


def test_the_typed_derivation_returns_f01s_single_fraction():
    """The production builder is the MDP add-on's own construction, so the typed
    derivation is F01's raw derivation: the same canonical IR."""
    r = _run()
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY, (r.verdict, r.error, r.warnings)
    assert r.candidate_sha == TYPED_IR_SHA
    assert r.dependency_contract["sources"] == ["fixed:pi_e", "law:P"]
    assert r.numerical_continuous is None
    assert r.tangent.membership == "NOT_APPLICABLE"


def test_the_production_builder_is_the_mdp_builders_functional():
    from autoeif._pipeline.compiler import lower
    from autoeif.dsl import RV
    from autoeif.lift import _alpha_normal
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.policy_targets import trajectory_policy_value_target
    from autoeif.symbols import reset_registry

    reset_registry()
    m = mdp_dr_ope_model(horizon=1)
    built = trajectory_policy_value_target(((RV("S0"), RV("A0", continuous=False)),),
                                           RV("R"), m.pi_e)
    assert _alpha_normal(lower(built)) == _alpha_normal(lower(m.estimand.expr))


def test_the_typed_candidate_passes_on_the_policy_family():
    num = _run().numerical
    assert num.status == "PASS", num.to_dict()
    assert num.exact_arithmetic
    report = "\n".join(num.warnings)
    assert "tested 48 (law, evaluation policy) pairs" in report
    for name in ("stochastic_state_dependent", "deterministic", "state_independent",
                 "fixed_at_behaviour_policy", "random0", "random4", "near_boundary"):
        assert name in report, name
    assert "state reference measures ['counting', 'rescaled']" in report
    assert num.laws == ("policy_law0", "policy_law1", "policy_law2", "policy_law3")


def test_the_policy_family_is_the_stated_one():
    """the policy-family design, at one law: what each member is."""
    from autoeif.numeric_policy import (
        _marginals,
        bounded_ratio,
        policy_family,
        policy_value_laws,
    )

    roles = ("S0", "A0", "R")
    law = policy_value_laws(roles, roles, n_laws=1)[0]
    fam = dict(policy_family(law, roles))
    states = actions = (Fraction(0), Fraction(1), Fraction(2))
    ps, psa = _marginals(law, roles)
    for name, tab in fam.items():
        for s in states:
            assert sum(tab[(a, s)] for a in actions) == 1, name
            assert all(tab[(a, s)] >= 0 for a in actions), name
    sto = fam["stochastic_state_dependent"]
    assert all(v > 0 for v in sto.values())
    assert any(sto[(a, Fraction(0))] != sto[(a, Fraction(1))] for a in actions)
    det = fam["deterministic"]
    assert all(sum(1 for a in actions if det[(a, s)] == 1) == 1 for s in states)
    ind = fam["state_independent"]
    assert all(ind[(a, s)] == ind[(a, Fraction(0))] for a in actions for s in states)
    beh = fam["fixed_at_behaviour_policy"]
    assert all(beh[(a, s)] == psa[(s, a)] / ps[s] for a in actions for s in states)
    assert bounded_ratio(law, roles, beh) == 1
    assert sum(1 for k in fam if k.startswith("random")) == 5
    C = max(ps[s] / psa[(s, a)] for s in states for a in actions
            if psa[(s, a)] / ps[s] == min(psa[(s, b)] / ps[s] for b in actions))
    etas = [bounded_ratio(law, roles, fam[k]) for k in fam if k.startswith("near_boundary")]
    assert etas == sorted(etas) and etas[-1] == C       # the extreme member attains C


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


def _atoms(spec=None):
    """The typed derivation's atoms, built here from the spec's names (independently
    of the route's codegen): the policy, the joint head of (state, action), the
    state's density, the two regressions and the centring expectation."""
    from autoeif.ir import Density, Expectation, Nuisance, Obs

    spec = spec or _spec(_d())
    (s, a, r), = spec.estimand.params["stages"]
    S, A, Rr = Obs(s), Obs(a), Obs(r)
    pe = Nuisance(spec.estimand.params["policy"], (A, S))
    fSA = Nuisance(f"f_{s}_{a}", (S, A))
    fS = Density(s, S)
    g = CondExp(Mul((Pow(fSA, -1), pe, Rr)), (s,))
    return {"S": S, "A": A, "R": Rr, "pe": pe, "fSA": fSA, "fS": fS,
            "q": CondExp(Rr, tuple(sorted((a, s)))), "g": g,
            "theta": Expectation(Mul((g, fS)))}


def _split(spec=None):
    """The correct candidate in split form, and its pieces."""
    x = _atoms(spec)
    minus = Const(Fraction(-1))
    weight = Mul((x["pe"], x["fS"], Pow(x["fSA"], -1)))
    resid = Add((x["R"], Mul((minus, x["q"]))))
    v = Mul((x["fS"], x["g"]))
    return x, minus, weight, resid, v


def _mutant(which, spec=None):
    """The eight prepared mutants, on the typed atoms:

    * ``dropped_residual`` -- ``v_0 − ρ``;
    * ``ipw_only`` -- ``η_0 R − ρ``;
    * ``pi_e_alone`` -- ``π^e (R − q) + v_0 − ρ``;
    * ``inv_pi_b_alone`` -- ``(R − q)/π^b + v_0 − ρ``;
    * ``no_centring`` -- ``η_0 (R − q) + v_0``;
    * ``double_centring`` -- ``η_0 (R − q) + v_0 − 2ρ``;
    * ``known_initial_law`` -- ``η_0 (R − q)`` (F04's γ = 0 limit);
    * ``regression_on_state`` -- ``η_0 (R − E[R | S]) + v_0 − ρ``.
    """
    x, minus, weight, resid, v = _split(spec)
    theta = x["theta"]
    nodes = {
        "dropped_residual": Add((v, Mul((minus, theta)))),
        "ipw_only": Add((Mul((weight, x["R"])), Mul((minus, theta)))),
        "pi_e_alone": Add((Mul((x["pe"], resid)), v, Mul((minus, theta)))),
        "inv_pi_b_alone": Add((Mul((x["fS"], Pow(x["fSA"], -1), resid)), v,
                               Mul((minus, theta)))),
        "no_centring": Add((Mul((weight, resid)), v)),
        "double_centring": Add((Mul((weight, resid)), v,
                                Mul((Const(Fraction(-2)), theta)))),
        "known_initial_law": Mul((weight, resid)),
        "regression_on_state": Add((Mul((weight, Add((x["R"], Mul((
            minus, CondExp(x["R"], (x["S"].name,)))))))), v, Mul((minus, theta)))),
    }
    return nodes[which]


MUTANTS = ("dropped_residual", "ipw_only", "pi_e_alone", "inv_pi_b_alone", "no_centring",
           "double_centring", "known_initial_law", "regression_on_state")
#: The mutants whose mean is still zero at every law: only the pathwise derivative
#: refutes them.
CENTRED_MUTANTS = ("dropped_residual", "ipw_only", "pi_e_alone", "inv_pi_b_alone",
                   "known_initial_law")


def _verify(node, spec=None, **kw):
    from autoeif.numeric_policy import verify_policy_value

    return verify_policy_value(spec or _spec(_d()), node, **kw)


def test_the_split_form_passes_like_the_derivations_single_fraction():
    x, minus, weight, resid, v = _split()
    assert _verify(Add((Mul((weight, resid)), v, Mul((minus, x["theta"]))))).status == "PASS"


@pytest.mark.parametrize("which", MUTANTS)
def test_each_mutant_is_refuted_numerically(which):
    res = _verify(_mutant(which))
    assert res.status == "FAIL", (which, res.to_dict())


@pytest.mark.parametrize("which", CENTRED_MUTANTS)
def test_the_centred_mutants_are_caught_by_the_derivative_not_the_mean(which):
    res = _verify(_mutant(which))
    assert res.status == "FAIL"
    assert not any("E_P[φ]" in f for f in res.failures), which
    assert any("point mass" in f for f in res.failures)


def test_behaviour_equals_evaluation_policy_is_not_the_mean_of_r():
    """Audit: with π^e FIXED at the value π^b takes at the law, η_0 ≡ 1 there, the
    candidate is R − q + E[R | S] − E[R] exactly, and the naive R − E[R] -- which treats
    the policy as moving with P -- is refuted."""
    from autoeif.ir import Expectation
    from autoeif.numeric import eval_ir
    from autoeif.numeric_policy import (
        _bindings,
        _densities_as_atoms,
        policy_family,
        policy_value_laws,
    )

    spec = _spec(_d())
    roles = ("S0", "A0", "R")
    law = policy_value_laws(roles, roles, n_laws=1)[0]
    table = dict(policy_family(law, roles))["fixed_at_behaviour_policy"]
    impls = _bindings(law, roles, "pi_e", table, lambda s: Fraction(1))
    node = _densities_as_atoms(_node())
    x = _atoms(spec)
    expected = Add((x["R"], Mul((Const(Fraction(-1)), x["q"])), CondExp(x["R"], ("S0",)),
                    Mul((Const(Fraction(-1)), Expectation(x["R"])))))
    for pt in law.support:
        o = dict(zip(law.coords, pt))
        assert eval_ir(node, o, law, nuisances=impls) == eval_ir(expected, o, law)
    naive = Add((x["R"], Mul((Const(Fraction(-1)), Expectation(x["R"])))))

    def only_behaviour(lw):
        return [("fixed_at_behaviour_policy", dict(policy_family(lw, roles))[
            "fixed_at_behaviour_policy"])]

    assert _verify(naive, policies=only_behaviour).status == "FAIL"
    assert _verify(_node(), policies=only_behaviour).status == "PASS"


def _zero_cell_law():
    from autoeif.numeric import DiscreteLaw
    from autoeif.numeric_policy import policy_value_laws

    roles = ("S0", "A0", "R")
    law = policy_value_laws(roles, roles, n_laws=1)[0]
    keep = [(pt, m) for pt, m in zip(law.support, law.probs) if not (pt[0] == 0 and pt[1] == 0)]
    tot = sum(m for _pt, m in keep)
    return DiscreteLaw(law.coords, tuple(pt for pt, _ in keep),
                       tuple(m / tot for _pt, m in keep), label="zero_cell")


def test_a_law_violating_the_bounded_ratio_is_skipped_with_the_reason():
    """Kallus and Uehara's Assumption 1 fails where π^b(a | s) = 0 < π^e(a | s): such a
    (law, policy) pair is neither evidence nor a counterexample, and the report says
    why; the pairs the law admits (π^e = 0 on the empty cell) are still tested."""
    res = _verify(_node(), laws=[_zero_cell_law()])
    assert res.status == "PASS", res.to_dict()
    skipped = [w for w in res.warnings if "skipped" in w]
    assert skipped and all("Assumption 1 fails" in w and "π^b(0 | 0) = 0" in w for w in skipped)
    assert "zero_cell/deterministic" in "\n".join(res.warnings)
    assert "(supplied by the caller)" in res.warnings[0]


def test_no_testable_pair_is_an_error_not_a_pass():
    def all_positive(lw):
        third = Fraction(1, 3)
        return [("uniform", {(a, s): third for a in (Fraction(0), Fraction(1), Fraction(2))
                             for s in (Fraction(0), Fraction(1), Fraction(2))})]

    res = _verify(_node(), laws=[_zero_cell_law()], policies=all_positive)
    assert res.status == "ERROR" and "never tested" in res.reason


def test_the_estimand_is_evaluated_from_its_definition():
    """Ψ is the policy value Σ_s P(s) Σ_a π^e(a | s) E[R | s, a], not the importance-
    weighted integral the derivation differentiated; the two agree at a positive law."""
    from autoeif.numeric_policy import (
        _marginals,
        policy_family,
        policy_value_laws,
        psi_policy_value,
    )

    roles = ("S0", "A0", "R")
    law = policy_value_laws(roles, roles, n_laws=1)[0]
    masses = dict(zip(law.support, law.probs))
    ps, psa = _marginals(law, roles)
    for _name, tab in policy_family(law, roles):
        ipw = sum(m * tab[(pt[1], pt[0])] * pt[2] * ps[pt[0]] / psa[(pt[0], pt[1])]
                  for pt, m in masses.items())
        assert psi_policy_value(masses, roles, roles, tab).a == ipw


def test_a_finite_law_is_read_under_two_state_reference_measures():
    """A candidate that depends on the state's reference measure other than through
    the ratio f_S/f_{S,A} is refuted: f_S alone in place of f_S/f_{S,A}·f_{S,A}."""
    x, minus, weight, resid, v = _split()
    lebesgue_only = Add((Mul((x["pe"], x["fS"], resid)), v, Mul((minus, x["theta"]))))
    res = _verify(lebesgue_only)
    assert res.status == "FAIL"


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def _f01_bundle():
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import F01_bandit_h1 as f01

    reset_registry()
    return f01._build()


def test_f01_lifts_with_its_roles():
    from autoeif.lift import lift_dsl_estimand

    lift = lift_dsl_estimand(_f01_bundle().estimand)
    assert lift.kind == "trajectory_policy_value"
    assert lift.spec_dict == {"estimand": {"kind": "trajectory_policy_value",
                                           "stages": [["S0", "A0", "R"]], "policy": "pi_e",
                                           "state_measure": "lebesgue"},
                              "model": {"kind": "nonparametric",
                                        "observation": ["S0", "A0", "R"]}}
    assert "exactly one of six role assignments" in lift.checks[1]


def test_f01s_derivation_aligns_with_the_typed_candidate():
    from autoeif import derive
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted

    b = _f01_bundle()
    lift = lift_dsl_estimand(b.estimand)
    res = derive(b.estimand, identities=b.identities)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    align = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert align["aligned"], align
    ids = "\n".join(align["identities"])
    for needle in ("ρ_0(a, s) = pi_e(a, s)·f_S0(s)/f_S0_A0(s, a)", "Q(s, a) = E[R",
                   "U(s) = E[R·ρ_0(A0, s) | S0 = s]", "tower property"):
        assert needle in ids, needle
    assert pres.candidate_sha == TYPED_IR_SHA


def test_the_alignment_fails_closed_with_the_reason():
    from autoeif import derive
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted

    b = _f01_bundle()
    lift = lift_dsl_estimand(b.estimand)
    res = derive(b.estimand, identities=b.identities)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    bindings = dict(res.density_bindings)
    out = align_candidates(lift, res.raw, {k: v for k, v in bindings.items() if k != "f_S0"},
                           pres.candidate_sympy)
    assert not out["aligned"] and "density bindings" in out["reason"]
    out = align_candidates(lift, res.raw + 1, bindings, pres.candidate_sympy)
    assert not out["aligned"]
    assert out["reason"] == "the typed and DSL candidates differ under the definitions"
    assert out["difference"] == "-1"


def test_a_four_stage_process_is_declined_by_the_lift_with_the_reason():
    """The lift tries every kind against every case: every decision-process
    row lifts (F04 to 'discounted_policy_value'); a four-stage process (not a corpus case) is
    declined with the specific line."""
    from autoeif.lift import LiftRefused, lift_dsl_estimand
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    m = mdp_dr_ope_model(horizon=4)
    with pytest.raises(LiftRefused) as err:
        lift_dsl_estimand(m.estimand)
    assert "a process with 4 stages is not supported by 'trajectory_policy_value'" \
        in str(err.value), str(err.value)[-600:]


def _f01_with_policy(declare):
    """F01's functional with the policy declared Fixed, as a Nuisance, or not at all."""
    from autoeif.dsl import RV, Estimand, Fixed, Nuisance
    from autoeif.policy_targets import trajectory_policy_value_target
    from autoeif.symbols import reset_registry

    reset_registry()
    S, A, Rv = RV("S0"), RV("A0", continuous=False), RV("R")
    if declare == "fixed":
        Fixed("pi_e", arity=2)
        head = sp.Function("pi_e")
    elif declare == "nuisance":
        head = Nuisance("pi_e", ("conditional_expectation", (A, S)))
    else:
        head = sp.Function("pi_e")
    return Estimand(trajectory_policy_value_target(((S, A),), Rv, head))


@pytest.mark.parametrize("declare,needle", [("nuisance", "registered Nuisance"),
                                            ("undeclared", "no declared provenance")])
def test_a_policy_not_declared_fixed_is_not_lifted(declare, needle):
    from autoeif.lift import LiftRefused, _lift_policy_value

    with pytest.raises(LiftRefused, match=needle):
        _lift_policy_value(_f01_with_policy(declare))


def test_the_harness_offers_mdp_rows_to_the_lift():
    """The formal lane's derivation step records a lift attempt for an MDP row."""
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.harness import runner as harness
    from benchmarks.literature_eif.harness.case import EntrySurface
    from benchmarks.literature_eif.specs import F02_finite_h2_mdp as f02

    reset_registry()
    assert f02.CASE.surface == EntrySurface.MDP
    out = harness._derive(f02.CASE, REPO, formal=True)
    # Since the two-stage Markov projection F02 declares the Markov model M2 and lifts to model 'mdp'.
    assert out["lift"]["lifted"] is True, out["lift"].get("reason")
    assert out["lift"]["spec"]["model"]["kind"] == "mdp"
    assert out["lift"]["alignment"]["aligned"] is True


def test_f01s_ordinary_lane_checks_the_raw_derivative_too():
    """The refolded check reads each name at its definition, so on its own
    it never touches the derivative the names were folded from. The ordinary lane
    also evaluates ``EIFResult.derivative`` literally (``RawAtomEvaluator``); the row
    is PASS_REFERENCE_MATCH at level A."""
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.harness.paths import MANIFEST, REPO_ROOT
    from benchmarks.literature_eif.harness.runner import run_case
    from benchmarks.literature_eif.harness.schema import Manifest

    reset_registry()
    row = Manifest.load(MANIFEST).by_id("F01_bandit_h1")
    res = run_case(row, REPO_ROOT, with_profile=False)
    assert (res.severity.value, res.equivalence_level.value,
            res.numerical_status.value) == ("PASS_REFERENCE_MATCH", "A", "PASS")
    raw = res.numerical["raw_derivative"]
    assert raw["status"] == "PASS" and raw["max_abs_difference"] == 0.0
    assert raw["unmapped_atoms"] == [] and len(raw["laws"]) == 4
    assert "before refolding" in raw["checked"]


def test_a_wrong_raw_derivative_fails_the_row_even_when_the_refolded_formula_passes():
    """The two checks are joined: a refolded formula that passes cannot carry a raw
    derivative that does not (a refolding that changed the value), and a derivation
    that kept no raw derivative is an ERROR, not a pass."""
    from types import SimpleNamespace

    from autoeif import derive
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.harness import runner as harness
    from benchmarks.literature_eif.specs import F01_bandit_h1 as f01

    reset_registry()
    bundle = f01.CASE.build()
    res = derive(bundle.estimand, identities=bundle.identities)
    plan = f01._numeric()
    good = harness._numeric_layer(plan, res.raw)
    assert good["status"] == "PASS"
    for derivative, want in ((res.derivative, "PASS"),
                             (res.derivative + sp.Symbol("R_star", real=True), "FAIL"),
                             (None, "ERROR")):
        report = dict(good)
        harness._raw_derivative_check(plan, {"eif_result": SimpleNamespace(
            derivative=derivative)}, report)
        assert report["raw_derivative"]["status"] == want
        assert report["status"] == want


# ---------------------------------------------------------------------------
# the route and its text, without Lean (general state and action spaces)
# ---------------------------------------------------------------------------
def test_the_route_is_selected_only_for_its_kind_and_declines_a_name_clash(monkeypatch):
    from autoeif import nl
    from autoeif.formal.lean_names import Reservations

    s = _spec(_d())
    assert isinstance(R.select_route(s, _node()), R.PolicyValueRoute)
    other = ProblemSpec.from_dict(nl.EXAMPLE_SPECS["shifted_policy_mean"])
    assert not R.PolicyValueRoute().applies(other, _node())
    assert "not the value of a fixed evaluation policy" in R.PolicyValueRoute().why_not(
        other, _node())
    twin = _spec(_d(stages=(("m", "obs_m", "R"),)))
    assert pvc.name_clash(twin) is None
    assert (pvc.names(twin)["lean"]["s"], pvc.names(twin)["lean"]["a"]) == ("obs_m",
                                                                          "obs_obs_m")
    monkeypatch.setattr(pvc, "_NAMES", Reservations(
        pvc._placeholder_text, pvc._PLACEHOLDERS.values(), extra=pvc._RESERVED | {"obs_m"}))
    assert "both render" in pvc.name_clash(twin)
    assert not R.PolicyValueRoute().applies(twin, _node())


def _structure_fields(prelude: str):
    struct = prelude.split("structure PolicyValueLaw", 1)[1].split("namespace PolicyValueLaw", 1)[0]
    return re.findall(r"^  ([A-Za-z_]+) :", struct, re.M), struct


def test_the_hypotheses_are_kallus_ueharas():
    """The design and the general rule (each hypothesis is Kallus and Uehara's clause as
    printed; what the proof uses is derived): Assumption 1 is ``0 ≤ η_0 ≤ C`` (at one
    stage ``μ_0 = η_0``) and Assumption 2 is ``0 ≤ R ≤ R_max``; ``|·|``-bounds and
    ``R ∈ L²`` are theorems, not fields."""
    prelude = (PROOFS / "PolicyValue.lean").read_text(encoding="utf-8")
    fields, struct = _structure_fields(prelude)
    assert fields == ["sSA_le", "sS_le", "S_meas", "A_meas", "fSA_meas", "fS_meas",
                      "pe_meas", "q_meas", "fSA_nonneg", "marginal", "law", "dom", "R_meas",
                      "R_bdd", "nuis_q", "nuis_g"], fields
    assert "dom : ∃ C : ℝ, ∀ s a, 0 ≤ pe a s * fS s ∧ pe a s * fS s ≤ C * fSA s a" in struct
    assert "R_bdd : ∃ Rmax : ℝ, ∀ᵐ ω ∂P, 0 ≤ R ω ∧ R ω ≤ Rmax" in struct
    code = re.sub(r"/--.*?-/", " ", struct, flags=re.S)
    assert "MemLp R 2 P" not in code and "|pe a s|" not in code and "|R ω|" not in code
    assert "Assumption 1 (sequential overlap)" in struct and "Assumption 2 (bounded rewards)" in struct
    flat = re.sub(r"\s+", " ", struct)
    assert ("The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′ for all "
            "t = 0, . . . , T.") in flat
    assert "The reward r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T." in flat
    for derived in ("theorem R_abs_le (h : PolicyValueLaw",
                    "theorem R_L2 [IsFiniteMeasure P] (h : PolicyValueLaw",
                    "theorem dom_abs (h : PolicyValueLaw",
                    "theorem weight_abs_le (h : PolicyValueLaw"):
        assert derived in prelude, derived
    art = R.PolicyValueRoute().generate(_spec(_d()), _node())
    tags = [a.split("]", 1)[0] + "]" for a in art.assumptions]
    assert tags == ["[probability_law]", "[locally_nonparametric_model]", "[initial_state_law]",
                    "[density]", "[evaluation_policy]", "[bounded_density_ratio]",
                    "[bounded_rewards]", "[nuisance_identities]", "[measurability]"]
    text = "\n".join(art.assumptions)
    for needle in ("Assumption 1 (sequential overlap), as printed", "0 ≤ μ_t ≤ C′", "`dom`",
                   "`dom_abs`", "`weight_abs_le`", "Assumption 2, as printed (JMLR p. 5)",
                   "0 ≤ r_t ≤ R_max", "`R_bdd`", "`R_abs_le`", "`R_L2`", "DERIVED", "UNKNOWN",
                   "FIXED and KNOWN", "a given (known) target evaluation policy",
                   "the policies being densities w.r.t. μA", "Lebesgue measure"):
        assert needle in text, needle
    from autoeif.assumptions import check_not_circular

    check_not_circular(art.assumptions)
    sc = art.scope
    assert (sc.candidate_representation, sc.candidate_membership, sc.tangent_connection,
            sc.functional_derivative_lean) == ("PROVED", "PROVED", "STRUCTURAL", "NONE")
    # an assumption string states the law, never the candidate; what the
    # unknown initial law means for the influence function is a scope note
    for a in art.assumptions:
        assert "influence function" not in a and "candidate" not in a.lower(), a
    initial = next(a for a in art.assumptions if a.startswith("[initial_state_law]"))
    assert "v_0" not in initial and "`marginal`" in initial
    assert any("initial-value term v_0(S)" in n and "known initial-state law" in n
               for n in sc.notes)


def test_the_prelude_is_general_in_the_state_and_action_spaces():
    """The design: any measurable state space with any ν, any action space with
    any μA; nothing in the prelude fixes ℝ, Lebesgue or counting measure."""
    prelude = (PROOFS / "PolicyValue.lean").read_text(encoding="utf-8")
    _fields, struct = _structure_fields(prelude)
    head = struct.split(": Prop where", 1)[0]
    assert "{σ : Type*} [MeasurableSpace σ] (ν : Measure σ)" in head
    assert "{α : Type*} [MeasurableSpace α] (μA : Measure α)" in head
    assert "(A : Ω → α)" in head and "(pe : α → σ → ℝ)" in head
    for fixed in ("volume", "Measure.count", "Lebesgue"):
        assert fixed not in head, fixed


def test_the_prelude_never_mentions_the_conclusion_in_its_hypotheses():
    prelude = (PROOFS / "PolicyValue.lean").read_text(encoding="utf-8")
    _fields, struct = _structure_fields(prelude)
    code = re.sub(r"/--.*?-/", " ", struct, flags=re.S)
    for bad in ("IsEfficientInfluenceFunction", "candidate", "hRepr", "L2ZeroMean", "deriv"):
        assert bad not in code, bad


def test_the_representer_is_built_from_the_estimand_not_the_candidate():
    s = _spec(_d())
    good = R.PolicyValueRoute().generate(s, _node())
    bad = R.PolicyValueRoute().generate(s, _mutant("known_initial_law"))
    assert good.candidate_binding[2] == bad.candidate_binding[2]       # hRepr
    assert good.candidate_binding[1] == bad.candidate_binding[1]       # deriv
    assert good.candidate_binding[0] != bad.candidate_binding[0]       # candidate
    assert "(g (obs_S0 ω))" in good.candidate_binding[2]


def test_the_codegen_reads_the_derivations_atoms():
    """The route spells exactly the atoms the typed derivation produces."""
    s = _spec(_d())
    assert pvc._atoms(pvc.names(s)) == _atoms(s)


def test_the_binding_coefficients_exist_for_the_candidate_and_not_for_mutants():
    s = _spec(_d())
    c1, c2, uses_theta = pvc.binding_coefficients(s, _node())
    assert uses_theta and c2 == "(-1 : ℝ)"
    for which in MUTANTS:
        assert pvc.binding_coefficients(s, _mutant(which)) is None, which


def test_generated_identifiers_are_never_a_user_spelling():
    """A name the generator binds itself is reserved (MEASURED from the generator);
    every user name, reserved or not -- `using` is a Lean token outside the keyword
    list -- is spelled obs_<name>, which nothing can capture."""
    for taken in ("hRepr_memLp", "fSA", "q", "g", "target", "MemLp", "Pathwise", "at"):
        assert pvc._ln(taken) != taken and pvc._NAMES.taken(taken), taken
        assert not pvc._NAMES.taken(pvc._ln(taken))
    assert pvc._ln("using") == "obs_using" and not pvc._NAMES.taken("obs_using")
    n = pvc.names(_spec(_d(stages=(("fSA", "using", "q"),), policy="hRepr")))
    assert set(n["lean"].values()) == {"obs_fSA", "obs_using", "obs_q", "obs_hRepr"}


def test_the_generated_source_is_in_the_restricted_language():
    from autoeif.formal.runner import restricted_language_violation

    art = R.PolicyValueRoute().generate(_spec(_d()), _node())
    assert restricted_language_violation(art.source) is None
    assert TYPED_IR_SHA in art.source
    assert "theorem autoeif_certificate" in art.source
    body = art.source.split("namespace AutoEIF.Generated", 1)[1]
    for bad in ("sorry", "admit", "axiom "):
        assert bad not in body, bad


# ---------------------------------------------------------------------------
# the prelude and its nonvacuity witness
# ---------------------------------------------------------------------------
_ANCHOR = "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real\n"
_WITNESS_THEOREMS = (
    "witness_policyValueLaw", "witness_kallus_uehara", "sigma_strictly_intermediate",
    "behaviour_depends_on_state", "weightW_not_ae_const", "valueW_not_ae_const",
    "reward_stochastic", "targetW_ne_zero", "candidateW_not_ae_zero", "hypotheses_satisfiable",
    "dropped_residual_fails", "ipw_only_fails", "pi_e_alone_fails", "inv_pi_b_alone_fails",
    "no_centring_fails", "double_centring_fails", "known_initial_law_fails",
    "regression_on_state_fails", "audit_mutations_fail")


def _witness_parts():
    prelude = (PROOFS / "PolicyValue.lean").read_text(encoding="utf-8")
    witness = (PROOFS / "PolicyValueWitness.lean").read_text(encoding="utf-8")
    header, body = witness.split("\n", 1)
    return prelude, header, body


def test_the_witness_includes_the_prelude_byte_for_byte():
    """The witness instantiates the very PolicyValueLaw the certificate quantifies
    over: the prelude verbatim, with K extra imports after its last import line, then
    the witness, as the header records."""
    prelude, header, body = _witness_parts()
    m = re.fullmatch(r"-- PolicyValue\.lean verbatim \(\+(\d+) imports?\), then the witness; "
                     r"tests/test_policy_value_one_stage\.py checks the inclusion byte for byte\.",
                     header)
    assert m, header
    k = int(m.group(1))
    assert prelude.count(_ANCHOR) == 1
    lines = body.split("\n")
    i = lines.index(_ANCHOR.rstrip("\n"))
    extra = lines[i + 1:i + 1 + k]
    assert all(ln.startswith("import ") for ln in extra), extra
    expected = prelude.replace(_ANCHOR, _ANCHOR + "".join(ln + "\n" for ln in extra), 1)
    assert body.startswith(expected)
    tail = body[len(expected):]
    assert not any(ln.startswith("import ") for ln in tail.splitlines())
    assert tail.lstrip().startswith("/-!")


def test_the_witness_proves_satisfiability_and_the_audit_mutations():
    _prelude, _header, body = _witness_parts()
    tail = body.split("end AutoEIF.PolicyValue\n", 1)[1]
    for name in _WITNESS_THEOREMS:
        assert f"theorem {name}" in tail, name
    code = re.sub(r"/-.*?-/", " ", tail, flags=re.S)
    code = re.sub(r"--[^\n]*", " ", code)
    for bad in ("sorry", "admit", "axiom", "IsEfficientInfluenceFunction"):
        assert not re.search(rf"(?<![A-Za-z_]){bad}(?![A-Za-z_])", code), bad


# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------
def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=3000,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


#: Coordinates named like the generator's own identifiers, an action named like the
#: Lean token `using`, and a policy named like the certificate's `hRepr` (every user
#: name is spelled obs_<name>).
_RENAMED = _d(stages=(("fSA", "using", "q"),), policy="hRepr")
#: A discrete state (counting measure), the observation listed out of trajectory order,
#: and a renamed policy.
_COUNTING = _d(stages=(("X", "B", "Y"),), observation=("Y", "X", "B"), policy="pe",
               state_measure="counting")


@lean_available
@pytest.mark.parametrize("d", [_d(), _RENAMED, _COUNTING],
                         ids=["default", "renamed_reserved_and_keyword", "counting_state"])
def test_the_certificate_verifies_bound(d, tmp_path):
    s = _spec(d)
    art = R.PolicyValueRoute().generate(s, _node(d))
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", ("correct",) + MUTANTS)
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    s = _spec(_d())
    node = _node() if which == "correct" else _mutant(which)
    art = R.PolicyValueRoute().generate(s, node)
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
    art = R.PolicyValueRoute().generate(s, _node())
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = b[1].replace("(_root_.innerSL ℝ", "(2 : ℝ) • (_root_.innerSL ℝ", 1)
    else:
        b[2] = b[2].replace("((g (obs_S0 ω)) * (fS (obs_S0 ω)))", "(0 : ℝ)", 1)
    assert tuple(b) != art.candidate_binding
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact, parse_axioms

    source = (PROOFS / "PolicyValueWitness.lean").read_text(encoding="utf-8")
    res = check_artifact(source, "AutoEIF.PolicyValueWitness.hypotheses_satisfiable",
                         tmp_path / "witness.lean", timeout=3000)
    assert res.status == "VERIFIED", f"{res.status} — {res.reason}\n{res.stderr}"
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in ("witness_policyValueLaw", "witness_kallus_uehara", "hypotheses_satisfiable",
                "audit_mutations_fail"):
        axioms = parse_axioms(out, f"AutoEIF.PolicyValueWitness.{thm}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (thm, axioms)


@lean_available
def test_f01_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import lift_dsl_estimand, run_lifted

    lift = lift_dsl_estimand(_f01_bundle().estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    assert pres.verdict == Verdict.FORMALLY_VERIFIED, (pres.verdict, pres.warnings)
    assert f.candidate_bound and f.derivative_bound
    assert pres.numerical.status == "PASS"
    assert pres.candidate_sha == TYPED_IR_SHA
    assert serialize(pres.candidate_node) == _run().candidate_ir
