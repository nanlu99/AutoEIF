"""Tests for the discounted infinite-horizon MDP DR-OPE add-on (γ < 1)."""
import sympy as sp


def test_stationary_distribution_operator_abc_exists():
    from autoeif.tangent import StationaryDistributionOperator
    assert hasattr(StationaryDistributionOperator, "transition_operator_apply")
    assert hasattr(StationaryDistributionOperator, "resolvent_apply")
    assert hasattr(StationaryDistributionOperator, "visitation_density")
    assert hasattr(StationaryDistributionOperator, "gateaux_dpi")


def test_mdp_stationary_operator_emits_resolvent_sentinel_when_gamma_lt_1():
    from autoeif.tangent.operators import MDPStationaryOperator
    op = MDPStationaryOperator(gamma=sp.Rational(9, 10))
    g = sp.Function("g")(sp.Symbol("x"))
    out = op.resolvent_apply(g)
    assert out.func is op.resolvent_apply_marker


def test_mdp_stationary_operator_emits_deviation_sentinel_when_gamma_eq_1():
    from autoeif.tangent.operators import MDPStationaryOperator
    op = MDPStationaryOperator(gamma=sp.Integer(1))
    g = sp.Function("g")(sp.Symbol("x"))
    out = op.resolvent_apply(g)
    assert out.func is op.deviation_apply_marker


def test_mdp_stationary_operator_visitation_density_is_named_d_pi():
    from autoeif.tangent.operators import MDPStationaryOperator
    op = MDPStationaryOperator(gamma=sp.Rational(7, 10))
    d = op.visitation_density()
    assert d.func.__name__ == "d_pi"


def test_mdp_stationary_operator_transition_operator_emits_T_pi_sentinel():
    from autoeif.tangent.operators import MDPStationaryOperator
    op = MDPStationaryOperator(gamma=sp.Rational(5, 10))
    g = sp.Function("g")(sp.Symbol("x"))
    out = op.transition_operator_apply(g)
    assert out.func.__name__ == "T_pi_apply"


def test_infinite_horizon_factory_returns_well_formed_model():
    """the builder returns the fixed-point estimand (the stationary operator and
    its placeholder score are gone), with π^e and ν0 declared Fixed."""
    from autoeif import provenance as prov
    from autoeif.fixed_point import DiscountedValueEstimand
    from autoeif.mdp.infinite_horizon import (
        InfiniteHorizonModel,
        infinite_horizon_dr_ope_model,
    )
    from autoeif.symbols import reset_registry

    reset_registry()
    m = infinite_horizon_dr_ope_model(gamma=sp.Rational(9, 10))
    assert isinstance(m, InfiniteHorizonModel)
    assert m.gamma == sp.Rational(9, 10)
    assert isinstance(m.estimand, DiscountedValueEstimand)
    assert prov.is_fixed_atom(m.pi_e) and prov.is_fixed_atom(m.nu0)


def test_infinite_horizon_derive_yields_kallus_uehara_theorem_3():
    """φ = w(S) η(S, A) (R + γ v(S_next) − q(S, A)) (Kallus and Uehara, Operations
    Research 2022, Theorem 3): no initial state, the observed reward, no −ψ."""
    from autoeif import derive
    from autoeif.mdp.infinite_horizon import infinite_horizon_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    gamma = sp.Symbol("gamma")
    m = infinite_horizon_dr_ope_model(gamma=gamma)
    res = derive(m.estimand)
    st = {n: sp.Symbol(f"{n}_star", real=True) for n in ("S", "A", "R", "S_next")}
    w, eta, v, q = (sp.Function(n) for n in ("w", "eta", "v", "q"))
    expected = (w(st["S"]) * eta(st["S"], st["A"])
                * (st["R"] + gamma * v(st["S_next"]) - q(st["S"], st["A"])))
    assert sp.expand(res.raw - expected) == 0
    assert sp.Symbol("psi") not in res.raw.free_symbols


def test_the_stationary_operator_refuses_gamma_outside_its_domain():
    """γ outside [0, 1] is refused."""
    import pytest

    from autoeif.tangent.operators import MDPStationaryOperator
    for g in (sp.Integer(2), sp.Rational(-1, 2)):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            MDPStationaryOperator(gamma=g)


def test_the_stationary_driver_refuses_the_discounted_regime():
    """A discounted stationary operator is refused with a pointer to the
    fixed-point derivation."""
    import pytest

    from autoeif.dsl import EfficientScoreEstimand
    from autoeif.tangent import NonparametricConditionalTangent
    from autoeif.tangent._stationary_distribution_driver import (
        _derive_via_stationary_operator,
    )
    from autoeif.tangent.operators import MDPStationaryOperator

    op = MDPStationaryOperator(gamma=sp.Rational(1, 2))
    est = EfficientScoreEstimand(
        parameter=sp.Symbol("psi"),
        tangent_space=NonparametricConditionalTangent(conditioner=op.state_symbol),
        score_expr=sp.Symbol("anything"), nuisance_stationary_operator=op)
    with pytest.raises(ValueError, match="fixed point"):
        _derive_via_stationary_operator(est)


def test_infinite_horizon_factory_rejects_gamma_eq_1():
    from autoeif.mdp.infinite_horizon import infinite_horizon_dr_ope_model
    try:
        infinite_horizon_dr_ope_model(gamma=sp.Integer(1))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for γ=1")
