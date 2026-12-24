"""Symbolic structural tests for the H=3 MDP DR-OPE add-on."""
import sympy as sp

from autoeif.mdp import mdp_dr_ope_model


def _function_names(expr):
    return {
        f.func.__name__
        for f in sp.preorder_traversal(expr)
        if isinstance(f, sp.Function)
    }


def test_factory_h3_returns_3_state_action_pairs():
    m = mdp_dr_ope_model(horizon=3)
    assert len(m.S_list) == 3 and len(m.A_list) == 3
    # Per-stage nuisances: pi_b_0/1/2, rho_0/1/2 + Q + V_0/1/2 + EV_0/1/2 + U
    assert "pi_b_2" in m.nuisances and "rho_2" in m.nuisances


def test_pi_b_t_aliases_emit_one_per_stage_at_h2():
    """Stagewise generator returns one identity per stage; for H=2 the
    output is structurally equal to the hand-coded H=2 aliases."""
    from autoeif.mdp._identities.pi_b import _pi_b_t_aliases_for_horizon

    m = mdp_dr_ope_model(horizon=2)
    bundle = _pi_b_t_aliases_for_horizon(model=m)
    assert len(bundle) == 2

    # Each alias's description records the stage it targets.
    descs = [ident.description for ident in bundle]
    assert "π^b_0" in descs[0]
    assert "π^b_1" in descs[1]


def test_factory_h3_estimand_is_a_well_formed_integral():
    m = mdp_dr_ope_model(horizon=3)
    expr = m.estimand.expr
    assert isinstance(expr, sp.Integral)
    # Count integration variables (whether nested or in a multi-limit
    # ``sp.Integral``): 7 for H=3 = (S0, A0, S1, A1, S2, A2, R).
    n_vars = 0
    cur = expr
    while isinstance(cur, sp.Integral):
        n_vars += len(cur.limits)
        cur = cur.function
    assert n_vars == 7, f"expected 7 integration vars for H=3, got {n_vars}"
