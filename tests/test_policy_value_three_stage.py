"""The policy value over THREE stages, and the stage-generic machinery shared
with the one- and two-stage cases (Kallus and Uehara, JMLR 21(167) 2020).

Stage-indexed density/nuisance recognition and telescoping rules use metadata and
binders rather than literal symbol names; the tests pin them with an independent H = 3
reference and finite-law oracle, every stage present exactly once, renamed coordinates,
binder capture, a dropped or misindexed last stage, reductions to shorter horizons, and
a small H = 4 structural holdout (in the tests only; not a corpus case).

The stage-generic machinery provides (the Markov three-stage efficient influence function,
the Markov projection, is pinned in tests/test_markov_projection_three_stage.py):

* registration in trajectory order, with the positional contract checked loudly by the
  builder (three or more stages are accepted);
* the non-Markov (M1) three-stage path -- the non-Markov ``history="full"`` builder and its
  stage-generic full-history rules generated at ``t = 0, 1, 2`` -- refolding the raw
  derivative to Theorem 1's named form (cumulative ratios, full-history ``q_t``,
  ``v_t``); the Markov default is projected onto M2's tangent space (tests/test_markov_projection_three_stage.py);
* numerics against two independent exact oracles: the corpus's ``Traj`` (Kallus and Uehara's
  definitions) and, here, a forward-mode dual-number derivative of the IPW target
  itself (no influence-function formula at all), on four structurally distinct laws,
  along a full basis of ``L²₀`` (M1) and of the Markov tangent space (M2, the Markov
  three-stage case's registered Theorem 3 reference).
"""
from __future__ import annotations

import hashlib
import itertools
import random
from fractions import Fraction
from functools import lru_cache

import pytest
import sympy as sp

F = Fraction

#: The three-stage lowered target, compiled derivative and refolded output: one
#: derivation for both histories.
H3_LOWERED_SHA = "ff8d15c6d10b9be0b4c4de1df58fe8b83e615763154d8265e7ffe3a7f5c39fe2"
H3_DERIVATIVE_SHA = "a9045271067453e968d6043a07ce40c40f29407da06ab9068695c81ea1d9be8f"
H3_REFOLDED_SHA = "4b345402706c7fe89c04b2d40e74f4fba4fa313dff6b515a4001edbb9eb5f5a4"
#: The recogniser's output with no rules at three stages -- the coherent derivative with
#: the coordinates registered in trajectory order, as the builder gives it.
H3_RAW_SHA = "fd1298663bf7ca7d9b4f0483fceaa9086b4db178bcd91381103da47917f75181"
#: The four-stage holdout (the raw form with coordinates in trajectory order).
H4_RAW_SHA = "25181cd7779f6bf85fca76df2b07f732c686d039848e3d61df2ac11a1dfbebb5"
H4_REFOLDED_SHA = "05fa5eb4da89b3c0491119f54e1aa8bb0c504f3934a0e28a676d388eee06f3f1"
#: The one- and two-stage outputs (pinned by the one-stage policy-value route / the non-Markov two-stage route).
F01_REFOLDED_SREPR_SHA = "3e119d7c4ea478ada5c18cd283ffc1aa53dba372f456d384d6c9bf8abdae176c"
F05_SREPR_SHA = "4661c64d277f136eff2971a852ee9650f2ef898c368922584a8f990e87bd5db2"
F02_SREPR_SHA = "6e13d78fb6fe2cbe2fb04f90e2a4f096828ce582f96f6fdeef3d5f4d87ca96b8"
#: The Markov two-stage output (Kallus and Uehara's Theorem 3, μ_1 named;
#: tests/test_markov_projection_two_stage.py).
F02_PROJECTED_SREPR_SHA = "577af254ccb183ef39d9410fb5c6ed33f762360118883ed8cc43ce1ce75299e8"
H2_LOWERED_SHA = "1050ea8f401e114442c81f3893f946ba19fd104645be6449ed9a2193d4e05203"
H2_DERIVATIVE_SHA = "1277ab3f4fc5a7271ec3f7d44a27ef66ffbea4977f08b57effdb5f225b21686e"

H3_TEXT = (
    "R_star*rho_0(A0_star, S0_star)*rho_1(A1_star, S0_star, A0_star, S1_star)*rho_2(A2_star, "
    "S0_star, A0_star, S1_star, A1_star, S2_star) - psi - Q_0(S0_star, A0_star)*rho_0(A0_star, "
    "S0_star) - Q_1(S0_star, A0_star, S1_star, A1_star)*rho_0(A0_star, S0_star)*rho_1(A1_star, "
    "S0_star, A0_star, S1_star) - Q_2(S0_star, A0_star, S1_star, A1_star, S2_star, A2_star)*"
    "rho_0(A0_star, S0_star)*rho_1(A1_star, S0_star, A0_star, S1_star)*rho_2(A2_star, S0_star, "
    "A0_star, S1_star, A1_star, S2_star) + U(S0_star) + V_1(S0_star, A0_star, S1_star)*"
    "rho_0(A0_star, S0_star) + V_2(S0_star, A0_star, S1_star, A1_star, S2_star)*rho_0(A0_star, "
    "S0_star)*rho_1(A1_star, S0_star, A0_star, S1_star)")


def _sha(e) -> str:
    return hashlib.sha256(sp.srepr(e).encode()).hexdigest()


def _model(**kw):
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    return mdp_dr_ope_model(**kw)


def _derive(H, history="full", rules=True, **kw):
    from autoeif import derive

    m = _model(horizon=H, history=history, **kw)
    return derive(m.estimand, identities=m.identities() if rules else None), m


@lru_cache(maxsize=None)
def _h3(history="full", rules=True):
    res, _m = _derive(3, history, rules)
    return res


@lru_cache(maxsize=None)
def _h4():
    res, _m = _derive(4, "full", True)
    return res


@lru_cache(maxsize=None)
def _h4_raw():
    res, _m = _derive(4, "full", False)
    return res


def theorem1_named(coords) -> sp.Expr:
    """Kallus and Uehara's Eq. (1) in the names the stage rules print, built from the
    coordinate record alone: ``R·λ_T − ψ + U + Σ_t (V_t λ_{t−1} − Q_t λ_t)`` with
    ``λ_t = ρ_0⋯ρ_t`` and every object at the observed full history (``V_0 = U``;
    one stage: ``Q``)."""
    from autoeif.mdp._identities.stagewise import regression_name, value_name

    H = coords.horizon
    star = {rv.name: rv.star() for rv in coords.all_coordinates()}

    def at(rvs):
        return [star[rv.name] for rv in rvs]

    rho = [sp.Function(f"rho_{t}")(star[coords.action(t).name], *at(coords.state_history(t)))
           for t in range(H)]
    lam = [sp.Mul(*rho[: t + 1]) for t in range(H)]
    out = star[coords.reward.name] * lam[-1] - sp.Symbol("psi")
    for t in range(H):
        out += sp.Function(value_name(t))(*at(coords.state_history(t))) \
            * (lam[t - 1] if t else 1)
        out -= sp.Function(regression_name(coords, t))(*at(coords.action_history(t))) * lam[t]
    return out


# ---------------------------------------------------------------------------
# 1. the registration order and its contract
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("H", [1, 2, 3, 4])
@pytest.mark.parametrize("history", ["markov", "full"])
def test_the_builder_registers_in_trajectory_order(H, history):
    from autoeif.symbols import all_rvs

    m = _model(horizon=H, history=history)
    order = [n for t in range(H) for n in (f"S{t}", f"A{t}")] + ["R"]
    assert [r.name for r in all_rvs()] == order
    assert list(m.trajectory_coordinates().joint_order) == order


@pytest.mark.parametrize("H,history", [(3, "markov"), (3, "full"), (4, "full"), (2, "markov")])
def test_a_registry_laid_out_otherwise_is_refused_loudly(H, history):
    """The order "every state, then every action" registered before the builder
    runs -- which would silently give a wrong three-stage Markov EIF -- is refused with both orders, as is
    an unrelated coordinate registered beside the trajectory."""
    from autoeif.dsl import RV
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.mdp._coordinates import CoordinateContractError
    from autoeif.symbols import reset_registry

    reset_registry()
    for t in range(H):
        RV(f"S{t}")
    for t in range(H):
        RV(f"A{t}", continuous=False)
    with pytest.raises(CoordinateContractError) as err:
        mdp_dr_ope_model(horizon=H, history=history)
    msg = str(err.value)
    joint = ", ".join(n for t in range(H) for n in (f"S{t}", f"A{t}"))
    old = ", ".join([f"S{t}" for t in range(H)] + [f"A{t}" for t in range(H)])
    assert f"f({joint}, R)" in msg and f"({old}, R)" in msg and "POSITIONALLY" in msg
    reset_registry()
    RV("W")
    with pytest.raises(CoordinateContractError, match=r"\(W, S0, A0"):
        mdp_dr_ope_model(horizon=H, history=history)


def test_the_contract_is_load_bearing():
    """Control that could fail: the same three-stage functional differentiated with a
    state-then-action registry (bypassing the builder's check) gives a derivative that calls the
    evaluation policy on a state pair, while the checked builder's does not."""
    from autoeif import derive
    from autoeif.dsl import RV, Estimand, Fixed
    from autoeif.mdp._estimand import build_policy_value_estimand
    from autoeif.symbols import reset_registry

    reset_registry()
    S = [RV(f"S{t}") for t in range(3)]
    A = [RV(f"A{t}", continuous=False) for t in range(3)]
    R = RV("R")
    Fixed("pi_e", arity=2)
    _pib, psi = build_policy_value_estimand(S, A, R, sp.Function("pi_e"))
    bad = derive(Estimand(psi))
    calls = {str(c) for c in bad.raw.atoms(sp.Function) if type(c).__name__ == "pi_e"}
    assert "pi_e(S1_star, S0_star)" in calls or "pi_e(A0_star, S2_star)" in calls, calls
    good = _h3("full", False)
    for c in good.raw.atoms(sp.Function):
        if type(c).__name__ == "pi_e":
            a, s = (str(x).replace("_star", "") for x in c.args)
            assert a[0] == "A" and s[0] == "S" and a[1:] == s[1:], c


def test_the_raw_three_stage_path_is_coherent_and_says_what_it_is():
    """The raw three-stage derivative is coherent, with no defect statement; the default Markov model declares M2 and its raw path
    -- a shape the projection cannot read -- says it is NOT projected; the full model's
    says nothing."""
    raw = _h3("full", False)
    assert _sha(raw.raw) == H3_RAW_SHA
    assert "Held" not in str(raw.raw)
    assert not any(a.startswith("[unverified]") for a in raw.assumptions), raw.assumptions
    mk = _h3("markov", False)
    assert _sha(mk.raw) == H3_RAW_SHA
    notes = [a for a in mk.assumptions if a.startswith("[unverified]")]
    assert len(notes) == 1 and notes[0].startswith(
        "[unverified] NOT projected onto the Markov model's tangent space T_M2"), notes
    assert "efficient influence function" in notes[0] and "Remark 6" in notes[0]


# ---------------------------------------------------------------------------
# 2. the three-stage refold (M1) and the Markov default
# ---------------------------------------------------------------------------
def test_three_stages_refold_to_theorem_1_with_full_history_names():
    res = _h3("full")
    assert str(res.raw) == H3_TEXT
    assert _sha(res.raw) == H3_REFOLDED_SHA
    trace = [t["sha256"] for t in res.dependency_contract()["trace"]]
    assert trace == [H3_LOWERED_SHA, H3_DERIVATIVE_SHA, H3_REFOLDED_SHA]
    assert res.dependency_contract()["sources"] == ["fixed:pi_e", "law:P"]
    text = "\n".join(res.assumptions)
    assert "Markov" not in text and "markov" not in text
    assert not any(a.startswith("[unverified]") for a in res.assumptions)
    for needle in (
            "Q_2(S0, A0, S1, A1, S2, A2) = E_P[R | S0, A0, S1, A1, S2, A2]",
            "V_2(S0, A0, S1, A1, S2) = E_P[R · ρ_2 | S0, A0, S1, A1, S2]",
            "Q_1(S0, A0, S1, A1) = E_P[V_2(S0, A0, S1, A1, S2) | S0, A0, S1, A1]",
            "V_1(S0, A0, S1) = E_P[ρ_1 · V_2(S0, A0, S1, A1, S2) | S0, A0, S1]",
            "Q_0(S0, A0) = E_P[V_1(S0, A0, S1) | S0, A0]",
            "U(S0) = E_P[ρ_0 · V_1(S0, A0, S1) | S0]",
            "U(S0) = E_P[R · ρ_0 · ρ_1 · ρ_2 | S0]",
            "ρ_2(A2, S0, A0, S1, A1, S2) = π^e(A2 | S2) / π^b_2(A2 | S0, A0, S1, A1, S2)",
            "Ψ(P) = E_P[ρ_0 · ρ_1 · ρ_2 · R]"):
        assert needle in text, needle


def test_the_markov_default_shares_the_derivative_and_is_projected():
    """F03's builder (the Markov model M2): the same lowered target and compiled
    derivative as the full-history model, the same stage-generic rules followed by M2's
    almost-sure identities, and the projection onto M2's tangent space
    (pinned in tests/test_markov_projection_three_stage.py); the model declares M2."""
    from autoeif.mdp._identities.markov import markov_bundle
    from autoeif.mdp._identities.stagewise import stagewise_bundle, stagewise_textbook_form

    res = _h3("markov")
    trace = [t["sha256"] for t in res.dependency_contract()["trace"]]
    assert trace[:2] == [H3_LOWERED_SHA, H3_DERIVATIVE_SHA]
    assert res.tangent_projection and res.tangent_projection["model"] == "M2"
    m = _model(horizon=3)
    assert m.statistical_model == "M2" and m.history == "markov"
    assert m.estimand.statistical_model == "M2"
    c = m.trajectory_coordinates()
    assert [r.description for r in m.identities()] == [
        r.description for r in stagewise_bundle(c, m.pi_e) + markov_bundle(c)
        + list(stagewise_textbook_form(c))]
    full = _model(horizon=3, history="full")
    assert full.statistical_model == "M1"
    assert full.estimand.expr == m.estimand.expr
    assert set(full.nuisances) == {
        "pi_b_0", "pi_b_1", "pi_b_2", "rho_0", "rho_1", "rho_2", "Q_0", "Q_1", "Q_2",
        "U", "V_1", "V_2"}
    assert set(m.nuisances) == set(full.nuisances) | {"mu_1", "mu_2"}


@pytest.mark.parametrize("H", [1, 2, 3, 4])
def test_every_stage_is_present_exactly_once(H):
    """The refolded output IS the generic Theorem 1 form built from the coordinate
    record: every stage's residual exactly once, each weight the cumulative product up
    to its own stage (one and two stages are the reductions: the one-stage and the
    non-Markov two-stage outputs)."""
    from autoeif.mdp._identities.stagewise import regression_name, value_name

    res = {3: _h3, 4: _h4}.get(H, lambda: _derive(H, "full")[0])()
    m = _model(horizon=H, history="full")
    c = m.trajectory_coordinates()
    want = theorem1_named(c)
    assert sp.expand(res.raw - want) == 0
    terms = sp.Add.make_args(sp.expand(res.raw))
    assert len(terms) == 2 * H + 2       # R λ_T, −ψ, U, V_t λ_{t−1} (t ≥ 1), −Q_t λ_t
    for t in range(H):
        for name in {regression_name(c, t), value_name(t)}:
            heads = [f for f in res.raw.atoms(sp.Function) if type(f).__name__ == name]
            assert len(heads) == 1, (name, heads)


def test_the_reductions_to_one_and_two_stages_are_byte_identical():
    """The one-stage and the non-Markov two-stage (full history) cases through the same
    generators, and the Markov two-stage case (two stages, the Markov model's projection, pinned at the two-stage projection's output) --
    byte for byte what they are."""
    from autoeif import derive
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import (
        F01_bandit_h1,
        F02_finite_h2_mdp,
        F05_finite_h2_nmdp,
    )

    for mod, sha in ((F01_bandit_h1, F01_REFOLDED_SREPR_SHA), (F05_finite_h2_nmdp, F05_SREPR_SHA),
                     (F02_finite_h2_mdp, F02_PROJECTED_SREPR_SHA)):
        reset_registry()
        b = mod.CASE.build()
        res = derive(b.estimand, identities=b.identities or None)
        assert _sha(res.raw) == sha, mod.__name__
        if mod is not F01_bandit_h1:
            trace = [t["sha256"] for t in res.dependency_contract()["trace"]]
            assert trace[:2] == [H2_LOWERED_SHA, H2_DERIVATIVE_SHA]
        assert not any("UNPROJECTED" in a for a in res.assumptions)


def test_the_value_rule_in_its_flat_spelling_is_generated_two_stages_back():
    """The stage-generic rules' one additional generated rule: the stage value in its importance-weighted
    spelling for a stage with at least two later stages (the root at three stages; the
    root and stage 1 at four). Without it the three-stage refold leaves
    ``E[R ρ_0 ρ_1 ρ_2 | S0]`` behind; the two-stage bundle
    does not contain it, so the non-Markov two-stage output is unchanged."""
    from autoeif import derive
    from autoeif.mdp._identities.stagewise import stage_value_alias, stagewise_bellman_rules
    from autoeif.symbols import Expectation as SymE

    def generated(H):
        c = _model(horizon=H, history="full").trajectory_coordinates()
        descs = [r.description for r in stagewise_bellman_rules(c)]
        return [t for t in range(H) if stage_value_alias(c, t).description in descs]

    assert generated(1) == [0] and generated(2) == [1]
    assert generated(3) == [0, 2] and generated(4) == [0, 1, 3]
    m = _model(horizon=3, history="full")
    c = m.trajectory_coordinates()
    rules = [r for r in m.identities() if r.description != stage_value_alias(c, 0).description]
    left = derive(m.estimand, identities=rules).raw
    assert left.has(SymE) and not left.has(sp.Function("U"))


# ---------------------------------------------------------------------------
# 3. renamed coordinates and binder capture
# ---------------------------------------------------------------------------
def _renamed(text, mapping):
    import re

    keys = sorted(mapping, key=len, reverse=True)
    pat = re.compile("|".join(rf"\b{re.escape(k)}(?=_star\b|\b)" for k in keys))
    return pat.sub(lambda mm: mapping[mm.group(0)], text)


@pytest.mark.parametrize("names", [
    dict(name_S="X", name_A="B", name_R="Y"),
    dict(name_S="A", name_A="S"),        # the prefixes SWAPPED: states A0.., actions S0..
    dict(name_R="S3"),                   # a reward spelled like a fourth state
])
def test_renamed_coordinates_refold_identically(names):
    """No rule finds an object by a literal name: renaming -- even swapping the state
    and action prefixes -- renames the output and nothing else."""
    res, _m = _derive(3, "full", **names)
    S, A, R = names.get("name_S", "S"), names.get("name_A", "A"), names.get("name_R", "R")
    mapping = {f"S{t}": f"{S}{t}" for t in range(3)}
    mapping.update({f"A{t}": f"{A}{t}" for t in range(3)})
    mapping["R"] = R
    assert str(res.raw) == _renamed(H3_TEXT, mapping)


@pytest.mark.parametrize("rname", ["S0prime", "A2prime"])
def test_a_coordinate_spelled_like_a_builder_dummy_is_refused(rname):
    """Binder capture at the builder: each coordinate is integrated out of the
    behaviour policies' marginals under the dummy ``<name>prime``; a coordinate spelled
    like another one's dummy would be that integral's bound variable. Refused before
    anything is registered (the typed surface refuses it too); a near miss is not."""
    from autoeif.mdp._coordinates import CoordinateContractError
    from autoeif.symbols import all_rvs

    with pytest.raises(CoordinateContractError, match="reserved spelling"):
        _model(horizon=3, history="full", name_R=rname)
    assert all_rvs() == ()
    m = _model(horizon=3, history="full", name_R=rname[:-1])
    assert m.R.name == rname[:-1]


def test_the_contract_is_checked_again_when_the_derivation_runs():
    """The model built, its rules taken, the registry reset and laid
    out state-first, then derived -- refused loudly by derive itself (the estimand
    carries the coordinate record), not a corrupted derivative; the coherent order
    re-registered derives as before."""
    from autoeif import derive
    from autoeif.dsl import RV
    from autoeif.mdp._coordinates import CoordinateContractError
    from autoeif.symbols import reset_registry

    for history in ("markov", "full"):
        m = _model(horizon=3, history=history)
        ids = m.identities()
        reset_registry()
        for n in ("S0", "S1", "S2"):
            RV(n)
        for n in ("A0", "A1", "A2"):
            RV(n, continuous=False)
        RV("R")
        with pytest.raises(CoordinateContractError, match="POSITIONALLY"):
            derive(m.estimand, identities=ids)
        with pytest.raises(CoordinateContractError):
            derive(m.estimand)
    m = _model(horizon=3, history="full")
    ids = m.identities()
    reset_registry()
    for t in range(3):
        RV(f"S{t}")
        RV(f"A{t}", continuous=False)
    RV("R")
    assert _sha(derive(m.estimand, identities=ids).raw) == H3_REFOLDED_SHA


def test_a_coordinate_of_the_wrong_kind_is_refused():
    """Names alone are not the contract -- a name registered
    earlier keeps its kind, and the kind decides the point mass the derivation
    perturbs by. An action pre-registered as continuous is refused at the build and at
    the derivation."""
    from autoeif import derive
    from autoeif.dsl import RV
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.mdp._coordinates import CoordinateContractError
    from autoeif.symbols import reset_registry

    reset_registry()
    RV("S0")
    RV("A0", continuous=True)
    with pytest.raises(CoordinateContractError, match=r"A0 \(registered continuous, "
                                                      r"declared discrete\)"):
        mdp_dr_ope_model(horizon=3)
    m = _model(horizon=3, history="full")
    reset_registry()
    for t in range(3):
        RV(f"S{t}")
        RV(f"A{t}", continuous=(t == 1))
    RV("R")
    with pytest.raises(CoordinateContractError, match="kind"):
        derive(m.estimand)


@pytest.mark.parametrize("kw,needle", [
    (dict(name_R="S0_A0"), "joint density head"),
    (dict(name_R="A0_S0"), "joint density head"),
    (dict(name_R="f"), "head the derivation"),
    (dict(name_R="psi"), "head the derivation"),
    (dict(name_R="U"), "head the derivation"),
    (dict(name_R="f_S0"), "head the derivation"),
    (dict(name_R="f_S0_A0_S1"), "head the derivation"),
    (dict(name_S="Q_"), "head the derivation"),
    (dict(name_S="rho_"), "head the derivation"),
])
def test_names_the_derivation_uses_are_refused(kw, needle):
    """The MDP builder refuses the name clashes the typed surface
    refuses (spec.py, trajectory_policy_value) -- a coordinate spelled like a joint
    density head of the history, or like a head the derivation or the rules print --
    before anything is registered."""
    from autoeif.mdp._coordinates import CoordinateContractError
    from autoeif.symbols import all_rvs

    with pytest.raises(CoordinateContractError, match=needle):
        _model(horizon=3, history="full", **kw)
    assert all_rvs() == ()


@pytest.mark.parametrize("policy", ["S1", "f_S0_A0", "psi", "Q_2"])
def test_a_policy_named_like_a_coordinate_or_a_head_is_refused(policy):
    from autoeif.dsl import Fixed
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.mdp._coordinates import CoordinateContractError
    from autoeif.symbols import reset_registry

    reset_registry()
    Fixed(policy, arity=2)
    with pytest.raises(CoordinateContractError, match="evaluation policy"):
        mdp_dr_ope_model(horizon=3, pi_e=sp.Function(policy))


def test_the_dummy_refusal_is_load_bearing():
    """Control that could fail: with the builder's check
    bypassed, a reward spelled ``A2prime`` -- the dummy that integrates ``A2`` out of the
    earlier behaviour policies' marginals -- changes the derivative itself (it is not
    the default derivative renamed); a reward spelled ``Rx`` is."""
    from autoeif import derive
    from autoeif.dsl import RV, Estimand, Fixed
    from autoeif.mdp._estimand import build_policy_value_estimand
    from autoeif.symbols import reset_registry

    def raw(rname):
        reset_registry()
        S, A = [], []
        for t in range(3):
            S.append(RV(f"S{t}"))
            A.append(RV(f"A{t}", continuous=False))
        R = RV(rname)
        Fixed("pi_e", arity=2)
        _pb, psi = build_policy_value_estimand(S, A, R, sp.Function("pi_e"))
        return str(derive(Estimand(psi)).raw)

    base = str(_h3("full", False).raw)
    assert raw("Rx") == _renamed(base, {"R": "Rx"})
    assert raw("A2prime") != _renamed(base, {"R": "A2prime"})


def test_the_stage_rules_do_not_capture_bound_coordinates():
    """Binder capture in the rules, at stages the two-stage tests never reach: a factor
    that mentions a coordinate the average INTEGRATES is not pulled out of it; a factor
    of a PINNED coordinate leaves it with the pinned value substituted; an average whose
    factor holds a nested average (its own bound variables) is left alone; an event at a
    fixed level is never renamed."""
    from autoeif.mdp._identities.stagewise import (
        intermediate_regression_alias,
        sequential_value_alias,
        stage_value_alias,
    )
    from autoeif.symbols import Expectation as SymE

    c = _model(horizon=3, history="full").trajectory_coordinates()
    S0, A0, S1, A1, S2, A2, R = (rv.symbol() for rv in c.all_coordinates())
    s0, a0, s1, a1, s2 = (c.state(0).star(), c.action(0).star(), c.state(1).star(),
                          c.action(1).star(), c.state(2).star())
    rho1, rho2 = sp.Function("rho_1"), sp.Function("rho_2")
    V1, V2 = sp.Function("V_1"), sp.Function("V_2")
    pins1 = (sp.Eq(S0, s0), sp.Eq(A0, a0), sp.Eq(S1, s1))
    r12 = R * rho1(A1, s0, a0, s1) * rho2(A2, s0, a0, s1, A1, S2)
    sv1 = stage_value_alias(c, 1)
    assert sv1.apply(SymE(r12, *pins1)) == V1(s0, a0, s1)
    assert sv1.apply(SymE(S0 * r12, *pins1)) == s0 * V1(s0, a0, s1)
    for bound in (S2, A1, A2):                      # integrated by this average
        atom = SymE(bound * r12, *pins1)
        assert sv1.apply(atom) == atom, bound
    nested = SymE(SymE(S2, *pins1) * r12, *pins1)
    assert sv1.apply(nested) == nested
    event = SymE(r12.subs(s1, 1), sp.Eq(S0, s0), sp.Eq(A0, a0), sp.Eq(S1, 1))
    assert sv1.apply(event) == event
    seq1 = sequential_value_alias(c, 1)
    v2 = V2(s0, a0, s1, A1, S2)
    assert seq1.apply(SymE(rho1(A1, s0, a0, s1) * v2, *pins1)) == V1(s0, a0, s1)
    atom = SymE(A1 * rho1(A1, s0, a0, s1) * v2, *pins1)
    assert seq1.apply(atom) == atom
    reg1 = intermediate_regression_alias(c, 1)
    pins_a1 = pins1 + (sp.Eq(A1, a1),)
    assert reg1.apply(SymE(V2(s0, a0, s1, a1, S2), *pins_a1)) == sp.Function("Q_1")(
        s0, a0, s1, a1)
    atom = SymE(S2 * V2(s0, a0, s1, a1, S2), *pins_a1)
    assert reg1.apply(atom) == atom
    # wrong stage arguments are not the stage's objects
    off = SymE(R * rho1(A1, s0, a0, s1) * rho2(A2, s0, a0, s1, A1, s2), *pins1)
    assert sv1.apply(off) == off


# ---------------------------------------------------------------------------
# 4. numerics: two independent exact oracles
# ---------------------------------------------------------------------------
class D:
    """Forward-mode dual numbers over the rationals: exact first derivatives."""

    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = F(a), F(b)

    @staticmethod
    def c(x):
        return x if isinstance(x, D) else D(x)

    def __add__(self, o):
        o = D.c(o)
        return D(self.a + o.a, self.b + o.b)
    __radd__ = __add__

    def __mul__(self, o):
        o = D.c(o)
        return D(self.a * o.a, self.a * o.b + self.b * o.a)
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = D.c(o)
        return D(self.a / o.a, (self.b * o.a - self.a * o.b) / (o.a * o.a))

    def __rtruediv__(self, o):
        return D.c(o) / self


def psi_ipw(pts, w, H):
    """Ψ exactly as the builder writes it, ``E_w[R Π_t π^e(a_t | s_t)/π^b_t]`` with
    ``π^b_t = w(H_a(t))/w(H_s(t))`` -- for rational or dual weights. Independent of
    every influence-function formula."""
    from benchmarks.literature_eif.specs.F00_rl_common import PI_E

    marg: dict = {}
    for o, x in zip(pts, w):
        for k in range(1, 2 * H + 1):
            marg[o[:k]] = marg.get(o[:k], 0) + x
    tot = D(0)
    for o, x in zip(pts, w):
        wt = D(1)
        for t in range(H):
            wt = wt * PI_E(o[2 * t + 1], o[2 * t]) * marg[o[: 2 * t + 1]] / marg[o[: 2 * t + 2]]
        tot = tot + x * o[-1] * wt
    return tot


class Law:
    """A finite law as vectors over its support, in trajectory order."""

    def __init__(self, law, H):
        self.law, self.H = law, H
        sup = list(law.positive_support())
        self.obs = [o for o, _m in sup]
        self.p = [F(m) for _o, m in sup]
        order = [n for t in range(H) for n in (f"S{t}", f"A{t}")] + ["R"]
        self.pts = [tuple(F(o[c]) for c in order) for o in self.obs]
        self.n = len(self.pts)
        self._d: dict = {}

    def E(self, f):
        return sum((p * x for p, x in zip(self.p, f)), F(0))

    def cond(self, f, idx):
        num, den = {}, {}
        for o, p, x in zip(self.pts, self.p, f):
            k = tuple(o[i] for i in idx)
            num[k] = num.get(k, F(0)) + p * x
            den[k] = den.get(k, F(0)) + p
        return [num[tuple(o[i] for i in idx)] / den[tuple(o[i] for i in idx)] for o in self.pts]

    def deriv(self, s, key):
        """``d/dt Ψ(P(1 + t s))`` at 0, exactly."""
        if key not in self._d:
            self._d[key] = psi_ipw(self.pts, [D(p, p * x) for p, x in zip(self.p, s)], self.H).b
        return self._d[key]

    def full_basis(self):
        """Centred indicators of every support point but the last: a basis of L²₀."""
        out = []
        for i in range(self.n - 1):
            out.append((("pt", i), [(F(1) if j == i else F(0)) - self.p[i]
                                    for j in range(self.n)]))
        return out

    def markov_blocks(self):
        H = self.H
        bl = [(0, ())]
        for t in range(H):
            if t:
                bl.append((2 * t, (2 * t - 2, 2 * t - 1)))
            bl.append((2 * t + 1, (2 * t,)))
        bl.append((2 * H, (2 * H - 2, 2 * H - 1)))
        return bl

    def markov_basis(self):
        """A basis of T_M2, every block, every parent value (built here, independently
        of the corpus's ``markov_tangent_basis``)."""
        out = []
        for child, par in self.markov_blocks():
            groups: dict = {}
            for i, o in enumerate(self.pts):
                groups.setdefault(tuple(o[j] for j in par), {}).setdefault(o[child], []).append(i)
            for pkey, by_val in sorted(groups.items()):
                vals = sorted(by_val)
                mass = sum(self.p[i] for v in vals for i in by_val[v])
                for x in vals[:-1]:
                    px = sum(self.p[i] for i in by_val[x]) / mass
                    vec = []
                    for o in self.pts:
                        inpar = tuple(o[j] for j in par) == pkey
                        vec.append(((F(1) if o[child] == x else F(0)) - px) if inpar else F(0))
                    out.append((("blk", child, pkey, x), vec))
        return out

    def project_markov(self, f):
        out = [F(0)] * self.n
        for child, par in self.markov_blocks():
            hi = self.cond(f, sorted(par + (child,)))
            lo = self.cond(f, list(par)) if par else [self.E(f)] * self.n
            out = [a + b - c for a, b, c in zip(out, hi, lo)]
        return out

    def represents(self, phi, basis):
        """Directions along which ``E[φ s] ≠ dΨ`` (none: φ represents the derivative)."""
        return [key for key, s in basis
                if self.E([x * y for x, y in zip(phi, s)]) != self.deriv(s, key)]


def _markov_law(seed, H, rewards=(0, 1), pib_eq_pie=False):
    """A Markov law; with ``pib_eq_pie`` the behaviour policy IS the evaluation policy."""
    from benchmarks.literature_eif.harness.dgp import FiniteLaw
    from benchmarks.literature_eif.specs.F00_rl_common import PI_E, coords_for_horizon

    rng = random.Random(seed)

    def draw(k):
        w = [F(rng.randint(1, 3)) for _ in range(k)]
        return [x / sum(w) for x in w]
    p0 = draw(2)
    pb = [{s: draw(2) for s in (0, 1)} for _ in range(H)]
    tr = [{(s, a): draw(2) for s in (0, 1) for a in (0, 1)} for _ in range(H - 1)]
    rw = {(s, a): draw(len(rewards)) for s in (0, 1) for a in (0, 1)}
    mapping = {}
    for path in itertools.product(*([(0, 1), (0, 1)] * H), range(len(rewards))):
        st, ac = path[0:2 * H:2], path[1:2 * H:2]
        m = p0[st[0]]
        for t in range(H):
            m *= PI_E(F(ac[t]), F(st[t])) if pib_eq_pie else pb[t][st[t]][ac[t]]
            if t < H - 1:
                m *= tr[t][(st[t], ac[t])][st[t + 1]]
        m *= rw[(st[-1], ac[-1])][path[-1]]
        mapping[tuple(F(x) for x in path[:-1]) + (F(rewards[path[-1]]),)] = m
    name = f"markovH{H}_{'pibpie' if pib_eq_pie else seed}_{len(rewards)}r"
    return FiniteLaw.from_mapping(coords_for_horizon(H), mapping, name=name)


@lru_cache(maxsize=None)
def laws3():
    """Four structurally distinct three-stage laws: the first Markov law of the corpus
    three-stage case; a history-dependent law (π^b_t, the transitions and the reward
    read the past); a
    Markov law whose behaviour policy is the evaluation policy (η ≡ 1); a Markov law
    with three reward levels."""
    from benchmarks.literature_eif.specs.F00_rl_common import (
        history_trajectory_laws,
        is_history_dependent,
        markov_trajectory_laws,
    )

    out = [markov_trajectory_laws(3, n_laws=1, seed=20260918, rewards=(0, 1))[0],
           history_trajectory_laws(3, n_laws=1, seed=20261007)[0],
           _markov_law(5, 3, pib_eq_pie=True),
           _markov_law(11, 3, rewards=(0, 1, 2))]
    assert all(is_history_dependent(out[1], 3).values())
    assert not any(is_history_dependent(out[0], 3).values())
    return tuple(out)


def _phi(L, weights, drop=(), centre=1):
    """``−centre·ρ + v_0 + Σ_t w_t ε_t`` from the oracle's full-history objects."""
    from benchmarks.literature_eif.specs.F00_rl_common import traj

    t = traj(L.law, L.H)
    T = L.H - 1
    out = []
    for i, o in enumerate(L.obs):
        x = -centre * t.rho + t.v_t(o, 0)
        for k in range(L.H):
            if k in drop:
                continue
            eps = (t.v_t(o, k + 1) if k < T else F(o["R"])) - t.q_t(o, k)
            x += weights[k][i] * eps
        out.append(x)
    return out


def _weights(L):
    from benchmarks.literature_eif.specs.F00_rl_common import traj

    t = traj(L.law, L.H)
    lam = [[t.lam(o, k) for o in L.obs] for k in range(L.H)]
    mu = [[t.mu_t(o, k) for o in L.obs] for k in range(L.H)]
    eta = [[t.eta(o, k) for o in L.obs] for k in range(L.H)]
    return lam, mu, eta


@pytest.mark.parametrize("j", [0, 1, 2, 3])
def test_theorem_1_represents_the_derivative_on_a_full_basis(j):
    """The independent references agree: Theorem 1 at T = 2, from the oracle's
    full-history objects, represents the exact derivative of the IPW target along a
    full basis of L²₀ (127 or 191 directions), and is centred -- at every law,
    Markov or not (M1 is every law)."""
    L = Law(laws3()[j], 3)
    lam, _mu, _eta = _weights(L)
    phi1 = _phi(L, lam)
    assert L.E(phi1) == 0
    assert L.represents(phi1, L.full_basis()) == []


def _auto_values(expr, L, raw=False, obs=None):
    """AutoEIF's expression at every observation: refolded atoms at the rules' own
    definitions, or (``raw``) every atom read literally by the corpus's evaluator."""
    from benchmarks.literature_eif.harness import compare as cmp_mod
    from benchmarks.literature_eif.specs.F00_rl_common import (
        RawAtomEvaluator,
        joint_order_for_horizon,
        traj,
    )

    t = traj(L.law, L.H)
    atoms = cmp_mod.atoms_of(expr)
    out = []
    for o in (L.obs if obs is None else obs):
        if raw:
            vals = RawAtomEvaluator(L.law, o, joint_order_for_horizon(L.H)).mapping(atoms)
        else:
            vals = _refold_reading(t, o, atoms, L.H)
        assert set(vals) == {str(a) for a in atoms}, set(map(str, atoms)) - set(vals)
        out.append(F(sp.Rational(expr.xreplace({a: sp.Rational(vals[str(a)])
                                                for a in atoms}))))
    return out


def _refold_reading(t, o, atoms, H):
    """Each refolded atom at its full-history definition (the definitions the rules
    attach), checking that its arguments are the stage's full history."""
    import re

    vals = {}
    for a in atoms:
        if isinstance(a, sp.Symbol):
            vals[str(a)] = t.rho if a.name == "psi" else F(o[a.name[:-5]])
            continue
        name, args = type(a).__name__, [x.name[:-5] for x in a.args]
        k = 0 if name == "U" else int(re.fullmatch(r"[A-Za-z]+_(\d+)", name).group(1))
        hs = [c for j in range(k) for c in (f"S{j}", f"A{j}")] + [f"S{k}"]
        if name.startswith("rho_"):
            assert args == [f"A{k}"] + hs
            vals[str(a)] = t.eta(o, k)
        elif name.startswith("Q_"):
            assert args == hs + [f"A{k}"]
            vals[str(a)] = t.q_t(o, k)
        else:
            assert args == hs
            vals[str(a)] = t.v_t(o, k)
    return vals


@pytest.mark.parametrize("j", [0, 1, 2, 3])
@pytest.mark.parametrize("history", ["full"])
def test_the_refolded_and_the_raw_outputs_equal_theorem_1_pointwise(j, history):
    """AutoEIF's three-stage output in the full-history model, refolded (read at the
    rules' own definitions) and raw (the recogniser's output with no rules, read
    literally), equals Theorem 1 at every support point of every law -- and so represents
    the derivative on the full basis (previous test). (The Markov model's output is the
    projection pinned in tests/test_markov_projection_three_stage.py.)"""
    L = Law(laws3()[j], 3)
    lam, _mu, _eta = _weights(L)
    phi1 = _phi(L, lam)
    assert _auto_values(_h3(history).raw, L) == phi1
    if history == "full":
        assert _auto_values(_h3("full", False).raw, L, raw=True) == phi1


def test_the_numerical_check_rejects_wrong_refolds():
    """Controls that could fail: AutoEIF's refolded output with the last stage dropped,
    misindexed (λ_1 on the last residual) or a single ratio in place of the cumulative
    product, read the same way, is NOT Theorem 1 and does not represent the derivative."""
    rho2, Q2 = sp.Function("rho_2"), sp.Function("Q_2")
    res = _h3("full")
    raw = res.raw
    star = {s.name: s for s in raw.free_symbols}
    q2 = [f for f in raw.atoms(sp.Function) if f.func == Q2][0]
    r2 = [f for f in raw.atoms(sp.Function) if f.func == rho2][0]
    lam2 = [f for f in sp.Add.make_args(raw) if f.has(star["R_star"])][0] / star["R_star"]
    mutants = {
        "dropped last stage": raw - (star["R_star"] - q2) * lam2,
        "misindexed last stage": raw.xreplace({r2: 1}),
        "ratio, not cumulative": raw - (star["R_star"] - q2) * lam2 + (star["R_star"] - q2) * r2,
    }
    L = Law(laws3()[1], 3)
    lam, _mu, _eta = _weights(L)
    phi1 = _phi(L, lam)
    basis = L.full_basis()
    for label, expr in mutants.items():
        vals = _auto_values(expr, L)
        assert vals != phi1, label
        assert L.represents(vals, basis) or L.E(vals) != 0, label


@pytest.mark.parametrize("j", [1, 2])
def test_mutants_of_theorem_1_are_rejected_on_the_full_basis(j):
    """Theorem 1's mutants: the last stage dropped or misindexed, a
    middle stage dropped, the last weight a single ratio, the Markov action ratio at the
    last stage, the Markov reference (μ weights) at a history law, −2Ψ. Each that
    differs from the candidate at this law fails the representation or the centring."""
    from benchmarks.literature_eif.specs.F00_rl_common import PI_E

    L = Law(laws3()[j], 3)
    lam, mu, eta = _weights(L)
    phi1 = _phi(L, lam)
    pb2m = L.cond([F(1) if o[5] == 1 else F(0) for o in L.pts], [4])
    eta2m = [PI_E(o[5], o[4]) / (pb2m[i] if o[5] == 1 else 1 - pb2m[i])
             for i, o in enumerate(L.pts)]
    mutants = {
        "dropped last stage": _phi(L, lam, drop=(2,)),
        "misindexed last stage (lambda_1 at stage 2)": _phi(L, [lam[0], lam[1], lam[1]]),
        "dropped middle stage": _phi(L, lam, drop=(1,)),
        "eta_2 alone at the last stage": _phi(L, [lam[0], lam[1], eta[2]]),
        "Markov action ratio at stage 2": _phi(L, [lam[0], lam[1], [
            lam[1][i] * eta2m[i] for i in range(L.n)]]),
        "mu weights (Theorem 3 form)": _phi(L, [eta[0], mu[1], mu[2]]),
        "-2 Psi": _phi(L, lam, centre=2),
    }
    basis = L.full_basis()
    applicable = 0
    for label, phi in mutants.items():
        if phi == phi1:
            continue                       # coincides with the candidate at this law
        applicable += 1
        assert L.represents(phi, basis) or L.E(phi) != 0, label
    assert applicable >= (6 if j == 1 else 2)


def test_f03s_reference_is_theorem_3_on_the_markov_tangent_space():
    """The Markov three-stage case's registered reference, independently: at Markov laws Theorem 3 (μ weights,
    ``μ_t = E[λ_t | s_t, a_t]``) represents the derivative on a basis of T_M2 and lies in
    it; Theorem 1 represents it too but lies outside (when λ ≠ μ), and its projection
    onto T_M2 is exactly Theorem 3 -- so the mismatch measured for that case is the projection gap.
    The audit mutants -- μ_2 forgetting η_0, the last weight misindexed (μ_1), λ_T at the
    last stage only, the last stage dropped, Theorem 1 itself -- are rejected
    (representation, membership or centring) at every Markov law where they differ from
    Theorem 3, and each differs at one law at least (at the corpus case's first law μ_2 forgetting
    η_0 happens to coincide with μ_2; at the η ≡ 1 law every weight is 1)."""
    from benchmarks.literature_eif.specs.F00_rl_common import markov_tangent_basis

    applicable: dict = {}
    for j in (0, 2, 3):
        L = Law(laws3()[j], 3)
        lam, mu, eta = _weights(L)
        phi1, phi3 = _phi(L, lam), _phi(L, [eta[0], mu[1], mu[2]])
        basis = L.markov_basis()
        assert len(basis) == len(markov_tangent_basis(L.law, 3))
        assert L.represents(phi3, basis) == [] and L.E(phi3) == 0
        assert L.project_markov(phi3) == phi3
        assert L.represents(phi1, basis) == []
        assert L.project_markov(phi1) == phi3
        if j == 2:                                 # η ≡ 1: λ = μ, the two coincide
            assert phi1 == phi3
            continue
        assert phi1 != phi3
        e1 = L.cond(eta[1], [4])
        mutants = {
            "mu_2 -> eta_2 E[eta_1 | s_2] (forgets eta_0)": _phi(L, [eta[0], mu[1], [
                eta[2][i] * e1[i] for i in range(L.n)]]),
            "misindexed last weight (mu_1 at stage 2)": _phi(L, [eta[0], mu[1], mu[1]]),
            "lambda_T at the last stage only": _phi(L, [eta[0], mu[1], lam[2]]),
            "dropped last stage": _phi(L, [eta[0], mu[1], mu[2]], drop=(2,)),
            "Theorem 1 (lambda weights)": phi1,
        }
        for label, phi in mutants.items():
            applicable.setdefault(label, 0)
            if phi == phi3:
                continue                           # coincides with Theorem 3 at this law
            applicable[label] += 1
            rejected = (L.represents(phi, basis) != [] or L.project_markov(phi) != phi
                        or L.E(phi) != 0)
            assert rejected, (label, L.law.name)
    assert all(n >= 1 for n in applicable.values()), applicable


def test_f00s_markov_tangent_basis_spans_t_m2():
    """The corpus's ``markov_tangent_basis`` (the Markov three-stage row walks it) spans the same space
    as the independent block basis here: every direction centred and inside T_M2, and
    the two sets of the same rank."""
    from benchmarks.literature_eif.specs.F00_rl_common import markov_tangent_basis

    L = Law(laws3()[3], 3)
    mine = [s for _k, s in L.markov_basis()]
    theirs = [[F(s(o)) for o in L.obs] for s in markov_tangent_basis(L.law, 3)]
    for s in theirs:
        assert L.E(s) == 0 and L.project_markov(s) == s
    assert _rank(theirs) == _rank(mine) == len(mine) == _rank(mine + theirs)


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


# ---------------------------------------------------------------------------
# 5. the four-stage structural holdout (tests only)
# ---------------------------------------------------------------------------
def test_the_four_stage_holdout_refolds_with_the_same_generators():
    """H = 4 is not a corpus case: it checks that the generators are generic. The raw
    derivative is the coherent trajectory-order one, the refold is Theorem 1's named form with
    every stage once (test above), and both equal Theorem 1 on a Markov and a
    history-dependent law (refold at every point; raw literally at sampled points)."""
    from benchmarks.literature_eif.specs.F00_rl_common import (
        history_trajectory_laws,
        markov_trajectory_laws,
    )

    res, raw = _h4(), _h4_raw()
    assert _sha(raw.raw) == H4_RAW_SHA and _sha(res.raw) == H4_REFOLDED_SHA
    assert not any(a.startswith("[unverified]") for a in res.assumptions)
    for law in (markov_trajectory_laws(4, n_laws=1, seed=20260918)[0],
                history_trajectory_laws(4, n_laws=1, seed=20261007)[0]):
        L = Law(law, 4)
        lam, _mu, _eta = _weights(L)
        phi1 = _phi(L, lam)
        assert _auto_values(res.raw, L) == phi1
        sample = random.Random(4).sample(range(L.n), 4)
        assert _auto_values(raw.raw, L, raw=True, obs=[L.obs[i] for i in sample]) == [
            phi1[i] for i in sample]
