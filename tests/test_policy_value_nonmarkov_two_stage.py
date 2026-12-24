"""The value of a fixed, known evaluation policy over TWO stages in Kallus
and Uehara's NON-Markov model M1 (JMLR 21(167) 2020, Theorem 1, Eq. (1), p. 9).

``ρ(P) = E_{π^e}[R]`` from ``O = (S0, A0, S1, A1, R)`` drawn under a behaviour policy,
terminal reward only, every factor of the trajectory law free and reading the whole
history:

    φ = λ_1 (R − q_1(H_a1)) + η_0 (v_1(H_s1) − q_0(S0, A0)) + v_0(S0) − ρ,

``η_t = π^e/π^b_t``, ``λ_1 = η_0 η_1``, ``q_1 = E[R | H_a1]``, ``v_1 = E[η_1 R | H_s1]``,
``q_0 = E[v_1 | S0, A0]``, ``v_0 = E[η_0 v_1 | S0]``.

And these properties:

* the non-Markov two-stage case's OWN public builder, model and identity bundle
  (``mdp_dr_ope_model(horizon=2, history="full")``, model M1), generated from the
  coordinate record (the stage-generic full-history rules), with the two definitional per-stage rules
  (intermediate regression, sequential value); no Markov statement in its output;
  the compiled derivative unchanged (hash pinned); the Markov two-stage and one-stage
  outputs byte for byte unchanged;
* numerics: the paired Markov-law control and genuinely history-dependent laws,
  full-history readings, point-mass paths, a full basis of ``L²₀``;
* the typed kind ``trajectory_policy_value`` at two stages with model ``nmdp`` (its
  tangent space DERIVED from the M1 factorisation), the lift, the Lean route on
  ``lean/proofs/NMDP2Value.lean`` (hypotheses = Kallus and Uehara's Assumptions 1 and 2
  as printed) and its nonvacuity witness (the formal gate).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import re
import tempfile
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import pytest
import sympy as sp

from autoeif.formal import nmdp2_value_codegen as cg
from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import (
    Add,
    CondExp,
    Const,
    Density,
    Expectation,
    Mul,
    Nuisance,
    Obs,
    Pow,
    serialize,
)
from autoeif.pipeline import Verdict
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]
PROOFS = REPO / "lean" / "proofs"

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

F = Fraction

#: The two-stage target as lowered, and the compiled derivative (sifted, before any
#: refolding): one derivation shared by the Markov and non-Markov
#: two-stage builders and the typed kind.
LOWERED_SHA = "1050ea8f401e114442c81f3893f946ba19fd104645be6449ed9a2193d4e05203"
DERIVATIVE_SHA = "1277ab3f4fc5a7271ec3f7d44a27ef66ffbea4977f08b57effdb5f225b21686e"
#: The derivative after the expectation recogniser, with no identities (the typed
#: kind's candidate, and the non-Markov builder's raw output before the non-Markov two-stage route's rules).
RAW_SHA = "68872f4f7a87a015bf0b6cca0308dd094a88e05bffe755d91c3583909ec25b9a"
#: The non-Markov builder's refolded output (the non-Markov two-stage route's full-history rules).
F05_SREPR_SHA = "4661c64d277f136eff2971a852ee9650f2ef898c368922584a8f990e87bd5db2"
F05_TEXT = ("R_star*rho_0(A0_star, S0_star)*rho_1(A1_star, S0_star, A0_star, S1_star) - psi - "
            "Q_0(S0_star, A0_star)*rho_0(A0_star, S0_star) - Q_1(S0_star, A0_star, S1_star, "
            "A1_star)*rho_0(A0_star, S0_star)*rho_1(A1_star, S0_star, A0_star, S1_star) + "
            "U(S0_star) + V_1(S0_star, A0_star, S1_star)*rho_0(A0_star, S0_star)")
#: The Markov two-stage output: the projection onto the Markov model's tangent space
#: (Theorem 3); the one-stage refolded output,
#: unchanged (pinned by the one-stage policy-value route).
F02_SREPR_SHA = "577af254ccb183ef39d9410fb5c6ed33f762360118883ed8cc43ce1ce75299e8"
F01_REFOLDED_SREPR_SHA = "3e119d7c4ea478ada5c18cd283ffc1aa53dba372f456d384d6c9bf8abdae176c"
#: The typed derivation's canonical IR at two stages.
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


# ---------------------------------------------------------------------------
# The non-Markov two-stage builder, model and identity bundle
# ---------------------------------------------------------------------------
def test_f05_refolds_to_theorem_1_with_full_history_names():
    res, bundle = _derive_case("F05_finite_h2_nmdp")
    assert str(res.raw) == F05_TEXT
    assert _sha(res.raw) == F05_SREPR_SHA
    trace = [t["sha256"] for t in res.dependency_contract()["trace"]]
    assert trace == [LOWERED_SHA, DERIVATIVE_SHA, F05_SREPR_SHA]
    assert res.dependency_contract()["sources"] == ["fixed:pi_e", "law:P"]
    assert getattr(bundle.estimand, "statistical_model", None) == "M1"


def test_no_markov_statement_anywhere_in_f05s_output():
    res, _ = _derive_case("F05_finite_h2_nmdp")
    text = "\n".join(res.assumptions)
    assert "Markov" not in text and "markov" not in text
    for needle in ("Q_1(S0, A0, S1, A1) = E_P[R | S0, A0, S1, A1]",
                   "V_1(S0, A0, S1) = E_P[R · ρ_1 | S0, A0, S1]",
                   "Q_0(S0, A0) = E_P[V_1(S0, A0, S1) | S0, A0] = E_P[R · ρ_1 | S0, A0]",
                   "U(S0) = E_P[ρ_0 · V_1(S0, A0, S1) | S0]",
                   "ρ_1(A1, S0, A0, S1) = π^e(A1 | S1) / π^b_1(A1 | S0, A0, S1)",
                   "Ψ(P) = E_P[ρ_0 · ρ_1 · R]"):
        assert needle in text, needle
    assert not any(a.startswith("[unverified]") for a in res.assumptions), res.assumptions


def test_f05_stops_importing_f02():
    from benchmarks.literature_eif.specs import F02_finite_h2_mdp as f02
    from benchmarks.literature_eif.specs import F05_finite_h2_nmdp as f05

    src = Path(f05.__file__).read_text(encoding="utf-8")
    assert "F02_finite_h2_mdp" not in src.split('"""', 2)[2]
    assert f05.CASE.build is not f02.build_h2
    assert f05.NOTATION is not f02.NOTATION


def test_f02_and_f01_outputs_are_byte_identical():
    res, _ = _derive_case("F02_finite_h2_mdp")
    assert _sha(res.raw) == F02_SREPR_SHA
    trace = [t["sha256"] for t in res.dependency_contract()["trace"]]
    assert trace[:2] == [LOWERED_SHA, DERIVATIVE_SHA]
    res, _ = _derive_case("F01_bandit_h1")
    assert _sha(res.raw) == F01_REFOLDED_SREPR_SHA


def test_the_full_history_bundle_at_one_stage_is_f01s():
    from autoeif import derive

    m = _model(horizon=1, history="full")
    res = derive(m.estimand, identities=m.identities())
    assert _sha(res.raw) == F01_REFOLDED_SREPR_SHA


def test_the_model_declares_its_statistical_model():
    from autoeif.mdp._types import ModelDeclaringEstimand

    full = _model(horizon=2, history="full")
    assert full.statistical_model == "M1" and full.history == "full"
    assert isinstance(full.estimand, ModelDeclaringEstimand)
    assert full.estimand.statistical_model == "M1"
    markov = _model(horizon=2)
    assert markov.statistical_model == "M2"
    # The Markov model DECLARES itself too (with its stage record).
    assert isinstance(markov.estimand, ModelDeclaringEstimand)
    assert markov.estimand.statistical_model == "M2"
    assert full.estimand.expr == markov.estimand.expr
    with pytest.raises(ValueError, match="history must be"):
        _model(horizon=2, history="partial")


def test_the_full_history_nuisance_handles_read_the_whole_history():
    m = _model(horizon=2, history="full")
    assert set(m.nuisances) == {"pi_b_0", "pi_b_1", "rho_0", "rho_1", "Q_0", "Q_1", "U", "V_1"}
    kind, args = m.nuisances["rho_1"].expr
    assert kind == "importance_ratio" and [a.name for a in args] == ["A1", "S0", "A0", "S1"]
    kind, args = m.nuisances["Q_1"].expr
    assert [getattr(a, "name", a) for a in args][1:] == ["S0", "A0", "S1", "A1"]


def test_three_stages_in_the_full_model_get_the_stage_generic_rules():
    """The full model's rules are generated at every stage
    (tests/test_policy_value_three_stage.py)."""
    from autoeif.mdp._identities.stagewise import stagewise_bundle, stagewise_textbook_form

    m = _model(horizon=3, history="full")
    c = m.trajectory_coordinates()
    want = [r.description for r in stagewise_bundle(c, m.pi_e)
            + list(stagewise_textbook_form(c))]
    assert [r.description for r in m.identities()] == want


def test_renamed_coordinates_refold_identically():
    from autoeif import derive

    m = _model(horizon=2, history="full", name_S="X", name_A="B", name_R="Y")
    res = derive(m.estimand, identities=m.identities())
    renamed = F05_TEXT
    for a, b in (("S0", "X0"), ("S1", "X1"), ("A0", "B0"), ("A1", "B1"), ("R_star", "Y_star")):
        renamed = renamed.replace(a, b)
    assert str(res.raw) == renamed


# ---------------------------------------------------------------------------
# the two new per-stage rules (definitions), and the free-argument stage value
# ---------------------------------------------------------------------------
def _coords():
    return _model(horizon=2, history="full").trajectory_coordinates()


def test_the_intermediate_regression_rule_reads_both_spellings():
    from autoeif.mdp._identities.stagewise import intermediate_regression_alias
    from autoeif.symbols import Expectation as SymE

    c = _coords()
    S0, A0, S1, A1, R = (rv.symbol() for rv in c.all_coordinates())
    s0, a0 = c.state(0).star(), c.action(0).star()
    rule = intermediate_regression_alias(c, 0)
    v1 = sp.Function("V_1")(s0, a0, S1)
    rho1 = sp.Function("rho_1")(A1, s0, a0, S1)
    k = sp.Symbol("k")
    pinned = (sp.Eq(S0, s0), sp.Eq(A0, a0))
    Q0 = sp.Function("Q_0")(s0, a0)
    assert rule.apply(k * SymE(v1, *pinned)) == k * Q0
    assert rule.apply(SymE(R * rho1, *pinned)) == Q0
    # a near miss -- conditioned on S1 too, or on S0 alone -- is left as it is
    for miss in (SymE(v1, *pinned, sp.Eq(S1, c.state(1).star())), SymE(v1, pinned[0])):
        assert rule.apply(miss) == miss
    # a factor that mentions an integrated coordinate is not pulled out
    bad = SymE(S1 * v1, *pinned)
    assert rule.apply(bad) == bad
    assert "E_P[V_1(S0, A0, S1) | S0, A0]" in rule.assumptions[0]


def test_the_sequential_value_rule_and_the_free_argument_stage_value():
    from autoeif.mdp._identities.stagewise import sequential_value_alias, stage_value_alias
    from autoeif.symbols import Expectation as SymE

    c = _coords()
    S0, A0, S1, A1, R = (rv.symbol() for rv in c.all_coordinates())
    s0 = c.state(0).star()
    f012 = sp.Function("f_S0_A0_S1")
    rho1 = sp.Function("rho_1")
    # the stage value at FREE (A0, S1), pinned S0, with a factor of the conditioned
    # coordinates: E[R ρ_1 / f(s0, A0, S1) | A0, S1, S0 = s0] = V_1(s0, A0, S1)/f(...)
    inner = SymE(R * rho1(A1, s0, A0, S1) / f012(s0, A0, S1), A0, S1, sp.Eq(S0, s0))
    out = stage_value_alias(c, 1).apply(inner)
    assert out == sp.Function("V_1")(s0, A0, S1) / f012(s0, A0, S1)
    outer = SymE(sp.Function("rho_0")(A0, s0) * sp.Function("V_1")(s0, A0, S1), sp.Eq(S0, s0))
    assert sequential_value_alias(c, 0).apply(outer) == sp.Function("U")(s0)
    # no ρ_0, or ρ_0 at the wrong arguments: not the value
    for miss in (SymE(sp.Function("V_1")(s0, A0, S1), sp.Eq(S0, s0)),
                 SymE(sp.Function("rho_0")(A1, s0) * sp.Function("V_1")(s0, A0, S1),
                      sp.Eq(S0, s0))):
        assert sequential_value_alias(c, 0).apply(miss) == miss
    with pytest.raises(ValueError):
        sequential_value_alias(c, 1)


def test_an_event_conditioning_is_never_renamed():
    """A stage rule reads an atom's conditioning only as an exact
    star pair (pinned at the observation) or a bare coordinate (free). An EVENT at a
    fixed or shifted level -- ``E[ρ_0 V_1 | S0 = 1]`` -- is a different object (it
    carries a positivity obligation in the IR), so it is left as it is; the reversed
    star pair is still read."""
    from autoeif.mdp._identities.stagewise import (
        intermediate_regression_alias,
        sequential_value_alias,
        stage_value_alias,
    )
    from autoeif.symbols import Expectation as SymE

    c = _coords()
    S0, A0, S1, A1, R = (rv.symbol() for rv in c.all_coordinates())
    s0, a0 = c.state(0).star(), c.action(0).star()
    rho0, rho1, V1 = sp.Function("rho_0"), sp.Function("rho_1"), sp.Function("V_1")
    seq = sequential_value_alias(c, 0)
    event = SymE(rho0(A0, 1) * V1(1, A0, S1), sp.Eq(S0, 1))         # pinned at a literal, not a starred symbol
    assert seq.apply(event) == event
    shifted = SymE(rho0(A0, s0 + 1) * V1(s0 + 1, A0, S1), sp.Eq(S0, s0 + 1))
    assert seq.apply(shifted) == shifted
    reg = intermediate_regression_alias(c, 0)
    ev2 = SymE(R * rho1(A1, 1, 0, S1), sp.Eq(S0, 1), sp.Eq(A0, 0))
    assert reg.apply(ev2) == ev2
    sv = stage_value_alias(c, 1)
    ev3 = SymE(R * rho1(A1, s0, a0, 1), sp.Eq(S0, s0), sp.Eq(A0, a0), sp.Eq(S1, 1))
    assert sv.apply(ev3) == ev3
    starred_bare = SymE(rho0(A0, s0) * V1(s0, A0, S1), s0)          # a bare starred symbol
    assert seq.apply(starred_bare) == starred_bare
    reversed_pair = SymE(rho0(A0, s0) * V1(s0, A0, S1), sp.Eq(s0, S0))
    assert seq.apply(reversed_pair) == sp.Function("U")(s0)


# ---------------------------------------------------------------------------
# the corpus laws and the full-history readings (numerics)
# ---------------------------------------------------------------------------
def test_the_history_laws_are_history_dependent_and_the_controls_are_markov():
    from benchmarks.literature_eif.specs import F05_finite_h2_nmdp as f05
    from benchmarks.literature_eif.specs.F00_rl_common import (
        is_history_dependent,
        markov_trajectory_laws,
    )

    laws = f05.laws()
    assert [law.name for law in laws][:3] == [law.name for law in markov_trajectory_laws(2)]
    hist = [law for law in laws if law.name.startswith("history")]
    assert len(hist) == 3
    for law in hist:
        assert is_history_dependent(law, 2) == {"pi_b": True, "transition": True,
                                                "reward": True}, law.name
    for law in laws[:3]:
        flags = is_history_dependent(law, 2)
        assert not flags["pi_b"] and not flags["reward"], (law.name, flags)


def _phi_thm1(t, o):
    return (-t.rho + t.v_t(o, 0) + t.eta(o, 0) * (t.v_t(o, 1) - t.q_t(o, 0))
            + t.lam(o, 1) * (F(o["R"]) - t.q_t(o, 1)))


def test_f05_matches_theorem_1_pointwise_at_every_law():
    """The refolded output read at the full-history definitions equals Theorem 1 at
    every support point of the Markov controls and of the history-dependent laws."""
    from benchmarks.literature_eif.specs import F05_finite_h2_nmdp as f05
    from benchmarks.literature_eif.specs.F00_rl_common import traj

    res, _ = _derive_case("F05_finite_h2_nmdp")
    plan = f05._numeric()
    atoms = {str(a): a for a in res.raw.atoms(sp.Function) | res.raw.free_symbols}
    for law in plan.laws:
        t = traj(law, 2)
        for o, _m in law.positive_support():
            vals = plan.atom_values(law, o, None)
            subs = {atoms[k]: sp.Rational(v) for k, v in vals.items() if k in atoms}
            got = F(sp.Rational(res.raw.xreplace(subs)))
            assert got == _phi_thm1(t, o), (law.name, o)


def test_f02s_markov_readings_fail_at_the_history_laws():
    """Keep the unrestricted model M1 distinct from the Markov claim of M2: the Markov
    two-stage output read
    with the Markov readings its own assumption strings declare is NOT Theorem 1 off the
    Markov manifold, while the non-Markov output is (previous test)."""
    from benchmarks.literature_eif.specs import F05_finite_h2_nmdp as f05
    from benchmarks.literature_eif.specs.F00_rl_common import PI_E, traj

    res, _ = _derive_case("F02_finite_h2_mdp")
    law = [lw for lw in f05.laws() if lw.name.startswith("history")][0]
    t = traj(law, 2)

    def cond(given, fn):
        return t._cond_mean(given, fn)

    q1m = cond(["S1", "A1"], lambda o: o["R"])
    pb1m = t._cond_table(["S1"], "A1")

    def v1m(s1):
        return sum(PI_E(a, s1) * q1m[(s1, a)] for a in (F(0), F(1)))

    q0m = cond(["S0", "A0"], lambda o: v1m(o["S1"]))

    def v0m(s0):
        return sum(PI_E(a, s0) * q0m[(s0, a)] for a in (F(0), F(1)))

    def eta1m(o):
        return PI_E(o["A1"], o["S1"]) / pb1m[(o["S1"],)][o["A1"]]

    # The Markov two-stage output is Theorem 3 with μ_1 = E[ρ_0 ρ_1 | S1, A1], read here
    # with the Markov readings too.
    mu1m = cond(["S1", "A1"], lambda o: t.eta(o, 0) * eta1m(o))
    mismatches = 0
    for o, _m in law.positive_support():
        vals = {"R_star": F(o["R"]), "rho_0(A0_star, S0_star)": t.eta(o, 0),
                "mu_1(S1_star, A1_star)": mu1m[(o["S1"], o["A1"])],
                "Q_1(S1_star, A1_star)": q1m[(o["S1"], o["A1"])],
                "V_1(S1_star)": v1m(o["S1"]), "Q_0(S0_star, A0_star)": q0m[(o["S0"], o["A0"])],
                "U(S0_star)": v0m(o["S0"]), "psi": t.rho}
        atoms = {str(a): a for a in res.raw.atoms(sp.Function) | res.raw.free_symbols}
        got = F(sp.Rational(res.raw.xreplace({atoms[k]: sp.Rational(v)
                                              for k, v in vals.items()})))
        mismatches += got != _phi_thm1(t, o)
    assert mismatches > 0


def _rank(rows):
    """Exact rank by Gaussian elimination over the rationals."""
    rows = [list(r) for r in rows]
    rank, col, ncols = 0, 0, len(rows[0]) if rows else 0
    while rank < len(rows) and col < ncols:
        piv = next((i for i in range(rank, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            col += 1
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for i in range(len(rows)):
            if i != rank and rows[i][col] != 0:
                f = rows[i][col] / rows[rank][col]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[rank])]
        rank += 1
        col += 1
    return rank


def test_the_full_basis_spans_the_m1_tangent_space():
    from benchmarks.literature_eif.specs import F05_finite_h2_nmdp as f05
    from benchmarks.literature_eif.specs.F00_rl_common import full_tangent_basis

    law = f05.laws()[-1]
    basis = full_tangent_basis(law)
    pts = [o for o, _m in law.positive_support()]
    assert len(basis) == len(pts) - 1
    rows = [[F(s(o)) for o in pts] for s in basis]
    assert _rank(rows) == len(pts) - 1
    for s in basis:
        assert law.expect(s) == 0


# ---------------------------------------------------------------------------
# the typed kind at two stages
# ---------------------------------------------------------------------------
def _d2(stages=(("S0", "A0", None), ("S1", "A1", "R")), observation=None, model="nmdp",
        **extra):
    est = {"kind": "trajectory_policy_value", "stages": [list(s) for s in stages]}
    est.update(extra)
    obs = list(observation or [n for st in stages for n in st if n is not None])
    return {"estimand": est, "model": {"kind": model, "observation": obs}}


def _spec(d=None):
    s = ProblemSpec.from_dict(d or _d2())
    s.validate()
    return s


@pytest.mark.parametrize("d,match", [
    (_d2(stages=(("S0", "A0", "R0"), ("S1", "A1", "R"))), "only the LAST stage"),
    (_d2(stages=(("S0", "A0", None), ("S1", "A1", None))), "only the LAST stage"),
    (_d2(model="nonparametric"), "non-Markov model M1"),
    (_d2(observation=("S0", "S1", "A0", "A1", "R")), "time order"),
    (_d2(stages=(("S0", "A0", None), ("S0_A0", "A1", "R"))), "joint density head"),
    (_d2(policy="f_S0_A0_S1"), "density head"),
    (_d2(stages=(("S0", "A0", None), ("S1", "A1", "R"), ("S2", "A2", "R2"))),
     "only the LAST stage"),
    # three stages are accepted; four are not
    (_d2(stages=(("S0", "A0", None), ("S1", "A1", None), ("S2", "A2", None),
                 ("S3", "A3", "R"))),
     "not supported by 'trajectory_policy_value'"),
])
def test_the_two_stage_input_is_validated(d, match):
    with pytest.raises(SpecError, match=match):
        _spec(d)


def test_the_nmdp_model_goes_with_this_kind_only():
    with pytest.raises(SpecError, match="goes with the 'trajectory_policy_value'"):
        _spec({"estimand": {"kind": "mean", "of": "Y"},
               "model": {"kind": "nmdp", "observation": ["Y"]}})


def test_the_tangent_space_is_derived_from_the_m1_factorisation():
    """The tangent space follows from the declared model. ``nmdp`` takes
    no tangent declaration; its factorisation is generated from the trajectory order
    (every factor reading the whole history, every one free) and compiled."""
    from autoeif.spec import nmdp_factors

    s = _spec()
    t = s.model.tangent
    assert t.is_full and s.model.tangent_status == "TANGENT_PROVED"
    assert [(f.of, f.given, f.status) for f in t.factors] == [
        (f["of"], tuple(f["given"]), f["status"])
        for f in nmdp_factors(("S0", "A0", "S1", "A1", "R"))]
    assert t.factors[3].given == ("S0", "A0", "S1")
    assert t.formal_entry_point() == "candidate_isEIF_of_full_tangent"
    with pytest.raises(SpecError, match="unknown"):
        ProblemSpec.from_dict({"estimand": _d2()["estimand"],
                               "model": {"kind": "nmdp", "observation": ["S0", "A0", "S1",
                                                                         "A1", "R"],
                                         "tangent": "full"}})


def test_the_estimand_states_kallus_ueharas_assumptions_at_two_stages():
    s = _spec()
    text = "\n".join(s.estimand.assumptions())
    for needle in ("The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′",
                   "η_1 = π^e(A1 | S1)/π^b_1(A1 | S0, A0, S1)",
                   "The reward r_t satisfies 0 ≤ r_t ≤ R_max", "fixed and known",
                   "non-Markov model M1"):
        assert needle in text, needle
    assert "Theorem 1 at T = 1" in s.estimand.describe()


@lru_cache(maxsize=None)
def _run_json(dj, skip_formal=True):
    from autoeif.pipeline import run

    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(json.loads(dj)), artifact_dir=tmp, skip_formal=skip_formal)


def _run(d=None, skip_formal=True):
    return _run_json(json.dumps(d or _d2(), sort_keys=True), skip_formal)


def _node(d=None):
    return _run(d).candidate_node


def test_the_typed_derivation_is_f05s_derivative():
    """One derivation, two surfaces: the typed kind's production builder is the MDP
    add-on's two-stage construction, so the lowered target and the compiled
    derivative are those of the non-Markov (and the Markov) two-stage builder."""
    r = _run()
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY, (r.verdict, r.error, r.warnings)
    assert r.candidate_sha == TYPED_IR_SHA
    trace = [t["sha256"] for t in r.dependency_contract["trace"]]
    assert trace == [LOWERED_SHA, DERIVATIVE_SHA, RAW_SHA]
    assert r.dependency_contract["sources"] == ["fixed:pi_e", "law:P"]
    assert r.numerical.status == "PASS"
    assert r.numerical.n_directions > 0 and r.numerical.exact_arithmetic


def test_the_typed_candidate_passes_on_history_laws_and_the_markov_control():
    num = _run().numerical
    text = "\n".join(num.warnings)
    assert "tested 48 (law, evaluation policy) pairs" in text
    for law in ("history_law0", "history_law1", "history_law2", "markov_stationary_control"):
        assert law in text
    assert "span L²₀(P)" in text


def _atoms(spec=None):
    """The typed derivation's atoms, built here from the spec's names (independently of
    the route's codegen)."""
    spec = spec or _spec()
    (s0, a0, _n), (s1, a1, r) = spec.estimand.params["stages"]
    pol = spec.estimand.params["policy"]
    S0, A0, S1, A1, Rr = Obs(s0), Obs(a0), Obs(s1), Obs(a1), Obs(r)
    pe0, pe1 = Nuisance(pol, (A0, S0)), Nuisance(pol, (A1, S1))
    f0 = Density(s0, S0)
    f01 = Nuisance(f"f_{s0}_{a0}", (S0, A0))
    f012 = Nuisance(f"f_{s0}_{a0}_{s1}", (S0, A0, S1))
    f0123 = Nuisance(f"f_{s0}_{a0}_{s1}_{a1}", (S0, A0, S1, A1))
    g1 = CondExp(Mul((Pow(f0123, -1), pe1, Rr)), (s0, a0, s1))
    return {"R": Rr, "pe0": pe0, "pe1": pe1, "f0": f0, "f01": f01, "f012": f012,
            "f0123": f0123, "q1": CondExp(Rr, (s0, a0, s1, a1)), "g1": g1,
            "q0": CondExp(Mul((g1, f012)), (s0, a0)),
            "g0": CondExp(Mul((g1, Pow(f01, -1), f012, pe0)), (s0,)),
            "theta": Expectation(Mul((Pow(f01, -1), Pow(f0123, -1), f0, f012, pe0, pe1, Rr))),
            "S1": s1, "A1": a1}


MINUS = Const(F(-1))


def _pieces(spec=None):
    x = _atoms(spec)
    eta0 = Mul((x["pe0"], x["f0"], Pow(x["f01"], -1)))
    eta1 = Mul((x["pe1"], x["f012"], Pow(x["f0123"], -1)))
    lam = Mul((eta0, eta1))
    r1 = Add((x["R"], Mul((MINUS, x["q1"]))))
    r0 = Add((Mul((x["f012"], x["g1"])), Mul((MINUS, x["q0"]))))
    v0 = Mul((x["f0"], x["g0"]))
    return x, eta0, eta1, lam, r1, r0, v0


def _mutant(which, spec=None):
    """The audit's mutants, on the typed atoms:

    * ``dropped_stage1_residual`` -- ``η_0 (v1 − q0) + v0 − ρ``;
    * ``dropped_stage0_residual`` -- ``λ_1 (R − q1) + v0 − ρ``;
    * ``eta1_alone`` -- ``η_1`` for ``λ_1`` (the wrong action ratio);
    * ``markov_ratio`` -- ``μ_1 = E[λ_1 | S1, A1]`` for ``λ_1`` (Theorem 3's weight);
    * ``markov_regression`` -- ``E[R | S1, A1]`` for ``q1`` (the Markov reading);
    * ``misindexed_weight`` -- ``η_0`` at stage 1 (an index change);
    * ``no_centring``, ``double_centring``;
    * ``known_initial_law`` -- ``v0 − ρ`` dropped.
    """
    x, eta0, eta1, lam, r1, r0, v0 = _pieces(spec)
    theta = x["theta"]
    tail = (Mul((eta0, r0)), v0, Mul((MINUS, theta)))
    nodes = {
        "dropped_stage1_residual": Add(tail),
        "dropped_stage0_residual": Add((Mul((lam, r1)), v0, Mul((MINUS, theta)))),
        "eta1_alone": Add((Mul((eta1, r1)),) + tail),
        "markov_ratio": Add((Mul((CondExp(lam, (x["S1"], x["A1"])), r1)),) + tail),
        "markov_regression": Add((Mul((lam, Add((x["R"], Mul((
            MINUS, CondExp(x["R"], (x["S1"], x["A1"])))))))),) + tail),
        "misindexed_weight": Add((Mul((eta0, r1)),) + tail),
        "no_centring": Add((Mul((lam, r1)), Mul((eta0, r0)), v0)),
        "double_centring": Add((Mul((lam, r1)), Mul((eta0, r0)), v0,
                                Mul((Const(F(-2)), theta)))),
        "known_initial_law": Add((Mul((lam, r1)), Mul((eta0, r0)))),
    }
    return nodes[which]


def _split(spec=None):
    x, eta0, eta1, lam, r1, r0, v0 = _pieces(spec)
    return Add((Mul((lam, r1)), Mul((eta0, r0)), v0, Mul((MINUS, x["theta"]))))


MUTANTS = ("dropped_stage1_residual", "dropped_stage0_residual", "eta1_alone",
           "markov_ratio", "markov_regression", "misindexed_weight", "no_centring",
           "double_centring", "known_initial_law")
CENTRED_MUTANTS = ("dropped_stage1_residual", "dropped_stage0_residual", "eta1_alone",
                   "markov_ratio", "known_initial_law")
#: The mutants the kernel must reject.
KERNEL_MUTANTS = ("dropped_stage1_residual", "dropped_stage0_residual", "eta1_alone",
                  "markov_ratio", "double_centring", "known_initial_law")


def _verify(node, spec=None, **kw):
    from autoeif.numeric_policy import verify_policy_value

    return verify_policy_value(spec or _spec(), node, **kw)


@lru_cache(maxsize=None)
def _history_law():
    """The battery's first history-dependent law (the mutant checks run on it alone, at
    every member of the policy family: a quarter of the full battery's cost)."""
    from autoeif.numeric_policy import trajectory_value_laws

    spec = _spec()
    return trajectory_value_laws(tuple(spec.model.observation), [("S0", "A0"), ("S1", "A1")],
                                 "R")[0]


def test_the_split_form_passes_like_the_derivations_single_fraction():
    assert _verify(_split()).status == "PASS"


@pytest.mark.parametrize("which", MUTANTS)
def test_each_mutant_is_refuted_numerically(which):
    res = _verify(_mutant(which), laws=[_history_law()])
    assert res.status == "FAIL", (which, res.reason)


@pytest.mark.parametrize("which", CENTRED_MUTANTS)
def test_the_centred_mutants_are_caught_by_the_derivative_not_the_mean(which):
    res = _verify(_mutant(which), laws=[_history_law()])
    assert res.status == "FAIL"
    assert not any("E_P[φ]" in f for f in res.failures), which
    assert any("point mass" in f for f in res.failures)


def test_the_markov_weight_passes_only_on_the_markov_control():
    """Theorem 3's weight μ_1 = E[λ_1 | S1, A1] is NOT the influence function in M1 off
    the Markov manifold: refuted at every history-dependent law of the battery (the
    model is M1, not M2; the projection belongs to the Markov case)."""
    from autoeif.numeric_policy import trajectory_value_laws

    spec = _spec()
    laws = trajectory_value_laws(tuple(spec.model.observation), [("S0", "A0"), ("S1", "A1")],
                                 "R")
    for law in laws[:3]:
        assert _verify(_mutant("markov_ratio"), laws=[law]).status == "FAIL", law.label


def test_behaviour_equals_evaluation_policy_at_the_markov_control():
    """Audit: at the stationary Markov control with π^e held FIXED at the behaviour
    policy, every density ratio is 1 there; the candidate still passes and the naive
    R − E[R] (the policy moving with P) is refuted."""
    from autoeif.numeric_policy import trajectory_policy_family, trajectory_value_laws

    spec = _spec()
    coords = tuple(spec.model.observation)
    stages = [("S0", "A0"), ("S1", "A1")]
    law = trajectory_value_laws(coords, stages, "R")[-1]
    table = dict(trajectory_policy_family(law, coords, stages))["fixed_at_behaviour_policy"]

    def only(lw):
        return [("fixed_at_behaviour_policy", table)]

    x = _atoms(spec)
    naive = Add((x["R"], Mul((MINUS, Expectation(x["R"])))))
    assert _verify(_node(), laws=[law], policies=only).status == "PASS"
    assert _verify(naive, laws=[law], policies=only).status == "FAIL"
    res = _verify(_node(), laws=[law], policies=only)
    assert any("fixed_at_behaviour_policy 1" in w for w in res.warnings), res.warnings


def _gap_law():
    """A history law with an empty stage-1 action cell: π^b_1(0 | s0=0, a0=0, s1=0) = 0."""
    from autoeif.numeric import DiscreteLaw
    from autoeif.numeric_policy import trajectory_value_laws

    spec = _spec()
    law = trajectory_value_laws(tuple(spec.model.observation),
                                [("S0", "A0"), ("S1", "A1")], "R")[0]
    keep = [(pt, m) for pt, m in zip(law.support, law.probs)
            if not (pt[0] == 0 and pt[1] == 0 and pt[2] == 0 and pt[3] == 0)]
    tot = sum(m for _pt, m in keep)
    return DiscreteLaw(law.coords, tuple(pt for pt, _ in keep),
                       tuple(m / tot for _pt, m in keep), label="gap")


def test_a_law_violating_overlap_at_stage_one_is_skipped_with_the_reason():
    """Kallus and Uehara's Assumption 1 fails where π^b_1(a | h) = 0 < π^e(a | s1): the
    pair is neither evidence nor a counterexample; pairs the law admits are tested."""
    res = _verify(_node(), laws=[_gap_law()])
    assert res.status == "PASS", res.reason
    skipped = [w for w in res.warnings if "skipped" in w]
    assert skipped and all("Assumption 1 fails" in w and "π^b_1(0 |" in w for w in skipped)
    assert "gap/deterministic" in "\n".join(res.warnings)


def test_the_estimand_is_evaluated_from_its_definition():
    """Ψ is the full-history recursion Σ P(s0) v_0, not the IPW integral; the two agree
    at a positive law."""
    from autoeif.numeric_policy import (
        psi_trajectory_value,
        trajectory_policy_family,
        trajectory_value_laws,
    )

    spec = _spec()
    coords = tuple(spec.model.observation)
    stages = [("S0", "A0"), ("S1", "A1")]
    law = trajectory_value_laws(coords, stages, "R")[0]
    masses = dict(zip(law.support, law.probs))
    m = {}
    for pt, p in masses.items():
        for k in range(1, 5):
            m[pt[:k]] = m.get(pt[:k], F(0)) + p
    for _name, tab in trajectory_policy_family(law, coords, stages):
        ipw = sum(p * tab[(pt[1], pt[0])] * tab[(pt[3], pt[2])] * pt[4]
                  * m[pt[:1]] / m[pt[:2]] * m[pt[:3]] / m[pt[:4]] for pt, p in masses.items())
        assert psi_trajectory_value(masses, coords, stages, "R", tab).a == ipw


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def _bundle(case="F05_finite_h2_nmdp"):
    from autoeif.symbols import reset_registry

    reset_registry()
    mod = importlib.import_module(f"benchmarks.literature_eif.specs.{case}")
    return mod.CASE.build()


def test_f05_lifts_with_its_roles():
    from autoeif.lift import lift_dsl_estimand

    lift = lift_dsl_estimand(_bundle().estimand)
    assert lift.kind == "trajectory_policy_value"
    assert lift.spec_dict == {
        "estimand": {"kind": "trajectory_policy_value",
                     "stages": [["S0", "A0", None], ["S1", "A1", "R"]], "policy": "pi_e",
                     "state_measure": "lebesgue"},
        "model": {"kind": "nmdp", "observation": ["S0", "A0", "S1", "A1", "R"]}}
    assert any("declares Kallus and Uehara's non-Markov model M1" in c for c in lift.checks)


def test_f05s_derivation_aligns_with_the_typed_candidate():
    from autoeif import derive
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted

    b = _bundle()
    res = derive(b.estimand, identities=b.identities)
    lift = lift_dsl_estimand(b.estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    bindings = dict(res.density_bindings or {})
    out = align_candidates(lift, res.raw, bindings, pres.candidate_sympy)
    assert out["aligned"], out
    assert pres.candidate_sha == TYPED_IR_SHA
    # fails closed: a perturbed candidate, or bindings that do not record the heads
    bad = align_candidates(lift, res.raw + 1, bindings, pres.candidate_sympy)
    assert not bad["aligned"] and bad["difference"] == "-1"
    gone = align_candidates(lift, res.raw, {}, pres.candidate_sympy)
    assert not gone["aligned"] and "density bindings" in gone["reason"]


def test_a_two_stage_problem_that_declares_no_model_is_not_lifted():
    """The same two-stage expression with NO model declared is not lifted (the Markov
    builder declares M2 and lifts to model 'mdp'; a bare Estimand declares
    nothing)."""
    from autoeif import Estimand
    from autoeif.lift import LiftRefused, lift_dsl_estimand

    with pytest.raises(LiftRefused, match="only when its builder DECLARES"):
        lift_dsl_estimand(Estimand(_bundle("F02_finite_h2_mdp").estimand.expr))


# ---------------------------------------------------------------------------
# the route and its text, without Lean (general state and action spaces)
# ---------------------------------------------------------------------------
def test_the_route_is_selected_for_two_stages_and_declines_a_name_clash(monkeypatch):
    from autoeif.formal.lean_names import Reservations

    s = _spec()
    route = R.select_route(s, _node())
    assert isinstance(route, R.PolicyValueRoute) and route.applies(s, _node())
    twin = _spec(_d2(stages=(("m", "obs_m", None), ("S1", "A1", "R"))))
    assert cg.name_clash(twin) is None
    monkeypatch.setattr(cg, "_NAMES", Reservations(
        cg._placeholder_text, cg._PLACEHOLDERS.values(), extra=cg._RESERVED | {"obs_m"}))
    assert "both render" in cg.name_clash(twin)
    assert not R.PolicyValueRoute().applies(twin, _node())


def _structure_fields(prelude: str):
    struct = prelude.split("structure NMDP2Law", 1)[1].split("namespace NMDP2Law", 1)[0]
    return re.findall(r"^  ([A-Za-z0-9_]+) :", struct, re.M), struct


def test_the_hypotheses_are_kallus_ueharas():
    """The design and the general rule: Assumption 1's η-clause per stage, written
    without division, and Assumption 2, as printed; the μ-clause, |·|-bounds, the
    cumulative-ratio bound and every L² are theorems, not fields."""
    prelude = (PROOFS / "NMDP2Value.lean").read_text(encoding="utf-8")
    fields, struct = _structure_fields(prelude)
    assert fields == ["sS0_le", "sH0_le", "sS1_le", "sH1_le", "S0_meas", "A0_meas",
                      "S1_meas", "A1_meas", "f0_meas", "f01_meas", "f012_meas",
                      "f0123_meas", "pe0_meas", "pe1_meas", "q1_meas", "q0_meas",
                      "f01_nonneg", "f0123_nonneg", "marg0", "marg012", "law01", "law",
                      "ovl", "R_meas", "R_bdd", "nuis_q1", "nuis_v1", "nuis_q0",
                      "nuis_v0"], fields
    flat = re.sub(r"\s+", " ", struct)
    assert ("ovl : ∃ C : ℝ, (∀ s a, 0 ≤ pe0 a s * f0 s ∧ pe0 a s * f0 s ≤ C * f01 s a) ∧ "
            "(∀ s a s' a', 0 ≤ pe1 a' s a s' * f012 s a s' ∧ pe1 a' s a s' * f012 s a s' ≤ "
            "C * f0123 s a s' a')") in flat
    assert "R_bdd : ∃ Rmax : ℝ, ∀ᵐ ω ∂P, 0 ≤ R ω ∧ R ω ≤ Rmax" in flat
    assert ("The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′ for all "
            "t = 0, . . . , T.") in flat
    assert "The reward r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T." in flat
    code = re.sub(r"/--.*?-/", " ", struct, flags=re.S)
    assert "/" not in code.split("ovl :", 1)[1].split("R_meas", 1)[0]
    for bad in ("MemLp", "|pe", "|R", "IsEfficientInfluenceFunction", "candidate", "hRepr",
                "L2ZeroMean", "deriv", "μ_t"):
        assert bad not in code, bad
    for derived in ("theorem R_abs_le", "theorem R_L2", "theorem dom_abs",
                    "theorem lam_bounds", "theorem mu_clause", "theorem v0_integral"):
        assert derived in prelude, derived
    art = R.PolicyValueRoute().generate(_spec(), _node())
    tags = [a.split("]", 1)[0] + "]" for a in art.assumptions]
    assert tags == ["[probability_law]", "[nonmarkov_model_M1]", "[initial_state_law]",
                    "[density]", "[evaluation_policy]", "[bounded_density_ratio]",
                    "[bounded_rewards]", "[nuisance_identities]", "[measurability]"]
    text = "\n".join(art.assumptions)
    for needle in ("Assumption 1 (sequential overlap), as printed", "0 ≤ μ_t ≤ C′", "`ovl`",
                   "`mu_clause`", "`lam_bounds`", "Assumption 2, as printed (JMLR p. 5)",
                   "`R_bdd`", "`R_L2`", "DERIVED", "UNKNOWN", "FIXED and KNOWN",
                   "No Markov restriction is assumed", "every action space with any μA"):
        assert needle in text, needle
    from autoeif.assumptions import check_not_circular

    check_not_circular(art.assumptions)
    for a in art.assumptions:
        assert "influence function" not in a and "candidate" not in a.lower(), a
    sc = art.scope
    assert (sc.candidate_representation, sc.candidate_membership, sc.tangent_connection,
            sc.functional_derivative_lean) == ("PROVED", "PROVED", "STRUCTURAL", "NONE")
    assert any("sub-class of the theorem's laws" in n for n in sc.notes)
    assert any("NOT the Markov model's efficiency claim" in n for n in sc.notes)


def test_the_scope_cites_the_derived_tangent_space_not_the_nonparametric_gloss():
    """F05's T comes out of the factorisation compiler (model
    ``nmdp``, every factor free, TANGENT_PROVED), so its scope must say THAT, not the
    generic STRUCTURAL gloss "a locally nonparametric model HAS T". The label stays
    STRUCTURAL: the telescoping theorem is not part of the certificate."""
    from autoeif.formal.scope import ProofScope, require

    sc = R.PolicyValueRoute().generate(_spec(), _node()).scope
    assert (sc.tangent_connection, sc.tangent_derivation) == (
        "STRUCTURAL", "FACTORISATION_COMPILER")
    open_items = " ".join(sc.undischarged())
    assert "locally nonparametric" not in open_items
    for needle in ("factorisation compiler", "every factor unrestricted",
                   "TANGENT_PROVED", "block_sum_eq_centred", "not part of this certificate",
                   "STRUCTURAL, not PROVED"):
        assert needle in open_items, needle
    rows = {name: prose for name, _v, prose in sc.explain()}
    assert "factorisation compiler" in rows["tangent_connection"]
    assert any("S0 → A0 → S1 → A1 → R" in n and "TANGENT_PROVED" in n for n in sc.notes)
    # the verdict and the round trip are untouched by the refinement
    # A stamped run: kernel facts plus the recorded retained-derivative binding.
    full = ProofScope(**{**sc.__dict__, "lean_typechecked": True, "axiom_audit": "PASS",
                         "retained_derivative_binding": "BOUND"})
    assert full.certified_eif_relative_to_compiled_derivative
    assert "factorisation compiler derives from the model declaration" in full.headline()
    assert require(full.to_dict()) == full
    # read off the compiled model: a nonparametric one-stage declaration keeps the
    # definitional gloss (one stage unchanged); nmdp at one stage reads like the non-Markov two-stage case
    one = (("S", "A", "R"),)
    assert R.PolicyValueRoute._tangent_derivation(
        _spec(_d2(stages=one, model="nonparametric"))) == "DEFINITIONAL"
    assert R.PolicyValueRoute._tangent_derivation(_spec(_d2(stages=one))) == (
        "FACTORISATION_COMPILER")


def test_the_prelude_is_general():
    """The design: any state space with any ν, any action space with any μA, and a
    history-reading stage-1 evaluation policy; the instance binds AutoEIF's Markov one."""
    prelude = (PROOFS / "NMDP2Value.lean").read_text(encoding="utf-8")
    _fields, struct = _structure_fields(prelude)
    head = struct.split(": Prop where", 1)[0]
    assert "{σ : Type*} [MeasurableSpace σ] (ν : Measure σ)" in head
    assert "{α : Type*} [MeasurableSpace α] (μA : Measure α)" in head
    assert "(pe1 : α → σ → α → σ → ℝ)" in head
    for fixed in ("volume", "Measure.count", "Lebesgue"):
        assert fixed not in head, fixed
    art = R.PolicyValueRoute().generate(_spec(), _node())
    assert "(fun a₁ _ _ s₁ => obs_pi_e a₁ s₁)" in art.expected_type


def test_the_representer_is_built_from_the_estimand_not_the_candidate():
    s = _spec()
    good = R.PolicyValueRoute().generate(s, _node())
    bad = R.PolicyValueRoute().generate(s, _mutant("known_initial_law"))
    assert good.candidate_binding[2] == bad.candidate_binding[2]       # hRepr
    assert good.candidate_binding[1] == bad.candidate_binding[1]       # deriv
    assert good.candidate_binding[0] != bad.candidate_binding[0]       # candidate


def test_the_codegen_reads_the_derivations_atoms():
    s = _spec()
    ours = _atoms(s)
    theirs = cg._atoms(cg.names(s))
    for k in ("pe0", "pe1", "f0", "f01", "f012", "f0123", "q1", "g1", "q0", "g0", "theta"):
        assert theirs[k] == ours[k], k
    ir = serialize(_node())
    for k in ("q1", "g1", "q0", "g0", "theta"):
        assert serialize(theirs[k]) in ir, k


def test_the_binding_coefficients_exist_for_the_candidate_and_not_for_mutants():
    s = _spec()
    found = cg.binding_coefficients(s, _node())
    assert found is not None and found[3] and found[2] == "(-1 : ℝ)"
    assert cg.binding_coefficients(s, _split()) is not None
    for which in MUTANTS:
        assert cg.binding_coefficients(s, _mutant(which)) is None, which


def test_generated_identifiers_are_never_a_user_spelling():
    for taken in ("hRepr_memLp", "f0123", "q1", "g0", "target", "MemLp", "at"):
        assert cg._ln(taken) != taken and cg._NAMES.taken(taken), taken
    n = cg.names(_spec(_d2(stages=(("f01", "using", None), ("q1", "g0", "R")),
                           policy="hRepr")))
    assert set(n["lean"].values()) == {"obs_f01", "obs_using", "obs_q1", "obs_g0", "obs_R",
                                       "obs_hRepr"}


def test_the_generated_source_is_in_the_restricted_language():
    from autoeif.formal.runner import restricted_language_violation

    art = R.PolicyValueRoute().generate(_spec(), _node())
    assert restricted_language_violation(art.source) is None
    assert TYPED_IR_SHA in art.source
    assert "theorem autoeif_certificate" in art.source
    assert "AutoEIF.NMDP2Value.nmdp2_value_isEIF" in art.source


# ---------------------------------------------------------------------------
# the prelude and its nonvacuity witness
# ---------------------------------------------------------------------------
_ANCHOR = "import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real\n"
_WITNESS_THEOREMS = (
    "witness_nmdp2Law", "witness_kallus_uehara", "history_dependent", "lambda_ne_mu",
    "targetW_ne_zero", "candidateW_not_ae_zero", "reward_stochastic",
    "hypotheses_satisfiable", "dropped_stage1_residual_fails", "dropped_stage0_residual_fails",
    "eta1_alone_fails", "markov_ratio_fails", "no_centring_fails", "double_centring_fails",
    "known_initial_law_fails", "ipw_only_fails", "candidateW_passes", "audit_mutations_fail")


def _witness_parts():
    prelude = (PROOFS / "NMDP2Value.lean").read_text(encoding="utf-8")
    witness = (PROOFS / "NMDP2ValueWitness.lean").read_text(encoding="utf-8")
    header, body = witness.split("\n", 1)
    return prelude, header, body


def test_the_witness_includes_the_prelude_byte_for_byte():
    prelude, header, body = _witness_parts()
    assert header == ("-- NMDP2Value.lean verbatim (+0 imports), then the witness; "
                      "tests/test_policy_value_nonmarkov_two_stage.py checks the inclusion "
                      "byte for byte.")
    assert prelude.count(_ANCHOR) == 1
    assert body.startswith(prelude)
    tail = body[len(prelude):]
    assert not any(ln.startswith("import ") for ln in tail.splitlines())
    assert tail.lstrip().startswith("/-!")


def test_the_witness_proves_satisfiability_and_the_audit_mutations():
    _prelude, _header, body = _witness_parts()
    tail = body.split("end AutoEIF.NMDP2Value\n", 1)[1]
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


#: Coordinates named like the generator's own identifiers and a Lean token, a policy
#: named like the certificate's `hRepr` (every user name is spelled obs_<name>).
_RENAMED = _d2(stages=(("f01", "using", None), ("q1", "g0", "R")), policy="hRepr")
#: Discrete states (counting measure) and renamed coordinates and policy.
_COUNTING = _d2(stages=(("X0", "B0", None), ("X1", "B1", "Y")), policy="pe",
                state_measure="counting")


@lean_available
@pytest.mark.parametrize("d", [_d2(), _RENAMED, _COUNTING],
                         ids=["default", "renamed_reserved_and_keyword", "counting_state"])
def test_the_certificate_verifies_bound(d, tmp_path):
    s = _spec(d)
    art = R.PolicyValueRoute().generate(s, _node(d))
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", ("correct",) + KERNEL_MUTANTS)
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    s = _spec()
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
    s = _spec()
    art = R.PolicyValueRoute().generate(s, _node())
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = b[1].replace("(_root_.innerSL ℝ", "(2 : ℝ) • (_root_.innerSL ℝ", 1)
    else:
        b[2] = b[2].replace("((g0 (obs_S0 ω)) * (f0 (obs_S0 ω)))", "(0 : ℝ)", 1)
    assert tuple(b) != art.candidate_binding
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status == "REJECTED", res.to_dict()
    assert "binding does not match" in res.reason and "BINDS-ERROR" in res.reason, res.reason


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact, parse_axioms

    source = (PROOFS / "NMDP2ValueWitness.lean").read_text(encoding="utf-8")
    res = check_artifact(source, "AutoEIF.NMDP2ValueWitness.hypotheses_satisfiable",
                         tmp_path / "witness.lean", timeout=3000)
    assert res.status == "VERIFIED", f"{res.status} — {res.reason}\n{res.stderr}"
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in ("witness_nmdp2Law", "witness_kallus_uehara", "hypotheses_satisfiable",
                "audit_mutations_fail"):
        axioms = parse_axioms(out, f"AutoEIF.NMDP2ValueWitness.{thm}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (thm, axioms)


@lean_available
def test_f05_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import lift_dsl_estimand, run_lifted

    lift = lift_dsl_estimand(_bundle().estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    assert pres.verdict == Verdict.FORMALLY_VERIFIED, (pres.verdict, pres.warnings)
    assert f.candidate_bound and f.derivative_bound
    assert pres.numerical.status == "PASS"
    assert pres.candidate_sha == TYPED_IR_SHA
