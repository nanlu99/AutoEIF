"""Tests for the compact-summation EIF notation helpers (the names the derivation
prints, pinned against the derivation itself).

The tests compare the helpers with ``derive``'s output as well as with
hand-written expansions.
"""
import pytest
import sympy as sp

from autoeif.mdp import (
    compact_dr_ope_eif,
    cumulative_is_weight,
    mdp_dr_ope_model,
    stage_weight,
    td_residual,
)
from autoeif.symbols import reset_registry


def _m(**kw):
    reset_registry()
    return mdp_dr_ope_model(**kw)


def test_cumulative_is_weight_at_t_eq_minus_1_is_one():
    m = _m(horizon=2)
    assert cumulative_is_weight(m, -1) == sp.Integer(1)


def test_cumulative_is_weight_at_t_eq_0_is_rho_0():
    m = _m(horizon=2)
    rho_0 = sp.Function("rho_0")
    A0s, S0s = m.A_list[0].star(), m.S_list[0].star()
    assert cumulative_is_weight(m, 0) == rho_0(A0s, S0s)


def test_cumulative_is_weight_reads_the_models_ratio_arguments():
    """Markov ratios ρ_k(A_k, S_k) in the Markov model; full-history ratios
    ρ_k(A_k, S_0, A_0, …, S_k) in the full-history model."""
    m = _m(horizon=3)
    expected = sp.Integer(1)
    for k in range(3):
        expected = expected * sp.Function(f"rho_{k}")(m.A_list[k].star(), m.S_list[k].star())
    assert cumulative_is_weight(m, 2) == expected
    f = _m(horizon=3, history="full")
    S0, A0, S1, A1, S2, A2 = (v.star() for st in zip(f.S_list, f.A_list) for v in st)
    assert cumulative_is_weight(f, 2) == (sp.Function("rho_0")(A0, S0)
                                          * sp.Function("rho_1")(A1, S0, A0, S1)
                                          * sp.Function("rho_2")(A2, S0, A0, S1, A1, S2))


def test_the_markov_stage_weight_is_the_marginal_ratio():
    m = _m(horizon=3)
    S = [s.star() for s in m.S_list]
    A = [a.star() for a in m.A_list]
    assert stage_weight(m, 0) == sp.Function("rho_0")(A[0], S[0])
    assert stage_weight(m, 1) == sp.Function("mu_1")(S[1], A[1])
    assert stage_weight(m, 2) == sp.Function("mu_2")(S[2], A[2])
    f = _m(horizon=3, history="full")
    assert stage_weight(f, 2) == cumulative_is_weight(f, 2)


def test_td_residual_terminal_is_R_minus_the_last_regression():
    m = _m(horizon=2)
    S1s, A1s = m.S_list[1].star(), m.A_list[1].star()
    assert td_residual(m, 1) == m.R.star() - sp.Function("Q_1")(S1s, A1s)
    one = _m(horizon=1)
    assert td_residual(one, 0) == one.R.star() - sp.Function("Q")(
        one.S_list[0].star(), one.A_list[0].star())


def test_td_residual_interior_is_the_next_value_minus_the_regression():
    m = _m(horizon=3)
    S0s, A0s, S1s = m.S_list[0].star(), m.A_list[0].star(), m.S_list[1].star()
    assert td_residual(m, 0) == sp.Function("V_1")(S1s) - sp.Function("Q_0")(S0s, A0s)
    f = _m(horizon=3, history="full")
    S0, A0, S1, A1 = (f.S_list[0].star(), f.A_list[0].star(), f.S_list[1].star(),
                      f.A_list[1].star())
    S2 = f.S_list[2].star()
    assert td_residual(f, 1) == (sp.Function("V_2")(S0, A0, S1, A1, S2)
                                 - sp.Function("Q_1")(S0, A0, S1, A1))


@pytest.mark.parametrize("H,history", [(1, "markov"), (2, "markov"), (3, "markov"),
                                       (2, "full"), (3, "full")])
def test_the_compact_form_is_what_the_derivation_returns(H, history):
    """The compact form EQUALS the derivation's output with
    the model's own bundle (Theorem 3, Markov model, the projection; Theorem 1, full-history model)."""
    from autoeif import derive

    m = _m(horizon=H, history=history)
    res = derive(m.estimand, identities=m.identities())
    assert sp.expand(res.raw - compact_dr_ope_eif(m)) == 0, (res.raw, compact_dr_ope_eif(m))


def test_compact_dr_ope_eif_h4_has_correct_summand_count():
    """Compact form has 2H + 2 top-level terms after expansion: U, −ψ, and the two
    signed halves of every stage residual."""
    m = _m(horizon=4)
    expanded = sp.expand(compact_dr_ope_eif(m))
    assert isinstance(expanded, sp.Add)
    assert len(expanded.args) == 2 * 4 + 2


def test_compact_dr_ope_eif_symbolic_H_renders_as_summation():
    from autoeif.mdp import compact_dr_ope_eif_symbolic
    latex = sp.latex(compact_dr_ope_eif_symbolic())  # H symbolic, Markov (the default)
    assert r"\sum_{t=0}^{H - 1}" in latex, latex
    assert r"{W^{\mu}}_{t}" in latex, latex
    assert r"{\delta}_{t}" in latex, latex
    full = sp.latex(compact_dr_ope_eif_symbolic(history="full"))
    assert r"{W^{\rho}}_{t}" in full, full


def test_compact_dr_ope_eif_symbolic_concrete_H():
    from autoeif.mdp import compact_dr_ope_eif_symbolic
    latex = sp.latex(compact_dr_ope_eif_symbolic(horizon=3))
    assert r"\sum_{t=0}^{2}" in latex, latex


def test_compact_dr_ope_eif_symbolic_from_model():
    from autoeif.mdp import compact_dr_ope_eif_symbolic
    m = _m(horizon=4)
    latex = sp.latex(compact_dr_ope_eif_symbolic(model=m))
    assert r"\sum_{t=0}^{3}" in latex, latex
    assert r"W^{\mu}" in latex
    f = _m(horizon=4, history="full")
    assert r"W^{\rho}" in sp.latex(compact_dr_ope_eif_symbolic(model=f))


def test_compact_dr_ope_eif_symbolic_squared_reward_renders_R_squared_terminal():
    from autoeif.mdp import compact_dr_ope_eif_symbolic
    e = compact_dr_ope_eif_symbolic(horizon=3, expand_definitions=True,
                                    reward_transform=lambda r: r**2, name_suffix="_g")
    latex = sp.latex(e)
    assert r"\left(R^{*}\right)^{2}" in latex, latex
    assert r"\Psi_{g}" in latex
    assert r"U_{g}" in latex
    assert r"Q_{g}" in latex


def test_compact_dr_ope_eif_symbolic_with_symbolic_H_and_squared_reward():
    from autoeif.mdp import compact_dr_ope_eif_symbolic
    e = compact_dr_ope_eif_symbolic(expand_definitions=True,
                                    reward_transform=lambda r: r**2, name_suffix="_g")
    latex = sp.latex(e)
    assert r"\sum_{t=0}^{H - 1}" in latex
    assert r"t = H - 1" in latex
    assert r"\left(R^{*}\right)^{2}" in latex


def test_compact_dr_ope_eif_symbolic_expanded_definitions():
    """Full-history model: the cumulative product; Markov model: ρ_0 at stage 0
    and the marginal ratio μ_t after."""
    from autoeif.mdp import compact_dr_ope_eif_symbolic
    full = sp.latex(compact_dr_ope_eif_symbolic(horizon=3, expand_definitions=True,
                                                history="full"))
    assert r"\prod_{k=0}^{t}" in full and r"R^{*}" in full
    markov = sp.latex(compact_dr_ope_eif_symbolic(horizon=3, expand_definitions=True))
    assert r"\prod" not in markov and r"\mu" in markov and r"t = 0" in markov
