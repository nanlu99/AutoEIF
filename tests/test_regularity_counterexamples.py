"""Counterexamples for three soundness classes: (1) the singular-term screen
must not clear a Dirac delta it cannot show is sifted (powers, unknown
functions, nested binders, integration bounds); (2) the max/min screen is never
an affirmative influence-function claim and its public renderings carry the
condition; (3) that condition belongs to its own derivation and does not leak
into another.

These tests exercise mathematical behaviour rather than message wording: they
assert what gets cleared, what stays blocked, which derivation owns a condition,
and what the public claim is -- never the phrasing of a warning.
"""
from __future__ import annotations

import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Estimand
from autoeif.regularity import (
    REGULAR,
    SINGULAR_TERM_SURVIVES,
    UNRESOLVED,
    analyse,
)
from autoeif.symbols import get_star, reset_registry


@pytest.fixture(autouse=True)
def _clean():
    reset_registry()
    yield
    reset_registry()


# ------------------------------------------------------- singular-term screen

def _continuous_delta():
    X = RV("X", continuous=True)
    return sp.DiracDelta(get_star(X.symbol()))


def test_m01_plain_delta_still_detected():
    """The positive control: the check must keep working."""
    assert analyse(_continuous_delta()).status == SINGULAR_TERM_SURVIVES


def test_m01_squared_delta_is_not_cleared():
    """A power of a Dirac is not a distribution, let alone a regular one.

    The status is not REGULAR: a coefficient scan that looks for the delta as a
    direct factor does not find `Pow(delta, 2)` and must not read "not found"
    as "coefficient zero".
    """
    rep = analyse(_continuous_delta() ** 2)
    assert rep.status == SINGULAR_TERM_SURVIVES
    assert not rep.is_l2_candidate


def test_m01_delta_inside_an_unknown_function_is_unresolved():
    """`h(delta)` is undefined here, so the honest answer is "undecided".

    Not SINGULAR: for a constant `h` the value could be perfectly ordinary. The
    point is that this engine has no rule for it, which blocks the EIF claim
    without asserting an obstruction that has not been established.
    """
    rep = analyse(sp.Function("h")(_continuous_delta()))
    assert rep.status == UNRESOLVED
    assert not rep.is_l2_candidate


def test_m01_a_bound_occurrence_does_not_clear_a_free_one():
    """Occurrences, not atoms.

    `delta + Integral(delta, x)` contains the same *term* twice but only the
    second occurrence is eliminated. Deduplicating them would let the integral clear
    the free copy.
    """
    X = RV("X", continuous=True)
    xs = get_star(X.symbol())
    delta = sp.DiracDelta(xs)
    rep = analyse(delta + sp.Integral(delta, (xs, -sp.oo, sp.oo)))
    assert rep.status == SINGULAR_TERM_SURVIVES
    assert any(t.survives for t in rep.terms)


def test_m01_genuine_sifting_is_still_cleared():
    """The supported rule must keep working, with its binder condition met."""
    RV("A", continuous=True)
    a, c = sp.Symbol("A"), sp.Symbol("c")
    g = sp.Function("g")
    rep = analyse(sp.Integral(g(a) * sp.DiracDelta(a - c), (a, -sp.oo, sp.oo)))
    assert rep.status == REGULAR
    assert rep.terms[0].sifted_by_integral


def test_m01_integral_over_an_unrelated_variable_does_not_sift():
    """Being inside *an* integral is not the sifting rule.

    The binder must appear in the delta's argument; here it does not, so the
    delta is untouched by the integration and must not be cleared.
    """
    X = RV("X", continuous=True)
    xs = get_star(X.symbol())
    u = sp.Symbol("u")
    rep = analyse(sp.Integral(sp.DiracDelta(xs) * sp.Function("g")(u),
                              (u, -sp.oo, sp.oo)))
    assert rep.status == SINGULAR_TERM_SURVIVES


def test_m01_unknown_symbol_is_not_read_as_discrete():
    """An unregistered coordinate is undecidable, even beside a discrete RV.

    The modality test must not answer "discrete" merely because some *other*
    named symbol happens to be a discrete RV; that would clear a delta nobody
    had classified.
    """
    RV("L", continuous=False)
    z = sp.Symbol("Zunregistered")
    rep = analyse(sp.DiracDelta(z - 1) * sp.Symbol("k"))
    assert rep.status == UNRESOLVED
    assert rep.terms[0].continuous_coordinate is None


def test_m01_discrete_indicator_still_cleared():
    RV("L", continuous=False)
    rep = analyse(sp.DiracDelta(sp.Symbol("L_star") - 1) * sp.Symbol("Y_star"))
    assert rep.status == REGULAR


def test_m01_analyse_docstring_is_not_a_decision_procedure_claim():
    """The documentation must not describe this screen as deciding L2."""
    doc = analyse.__doc__ or ""
    assert "not a decision procedure" in doc
    assert "syntactic" in doc


# ------------------------------------------------- max/min condition screen

def _b05_result():
    from benchmarks.literature_eif.specs.B05_optimal_rule_value_exceptional import CASE
    return autoeif.derive(CASE.build().estimand)


def test_m02_screen_is_never_an_affirmative_eif_claim():
    res = _b05_result()
    assert res.is_efficient_influence_function is not True
    assert res.eif_claim == res.CONDITIONAL
    assert res.open_conditions


def test_m02_public_renderings_carry_the_condition():
    res = _b05_result()
    tex = res.to_latex()
    assert "condition:" in tex and ("unique" in tex or "ties" in tex)


def test_m03_condition_does_not_leak_to_an_unrelated_derivation():
    """B05 followed by a mean in the same process: the condition stays with B05."""
    from autoeif.symbols import all_rvs

    b05 = _b05_result()
    assert any("Max/Min" in a for a in b05.assumptions)
    Y = next(v for v in all_rvs() if v.name == "Y")
    mean = autoeif.derive(Estimand(E(Y)))
    assert not any("Max/Min" in a for a in mean.assumptions)


def test_m03_cached_rederivation_keeps_its_own_condition():
    """`gateaux_diff` is memoised; a cache hit must not drop the caveat."""
    first = _b05_result()
    second = _b05_result()
    assert any("Max/Min" in a for a in first.assumptions)
    assert any("Max/Min" in a for a in second.assumptions)


def test_m03_a_failed_derivation_does_not_arm_the_next_one():
    from autoeif.symbols import all_rvs

    _b05_result()
    with pytest.raises(Exception):
        autoeif.derive(None)
    Y = next(v for v in all_rvs() if v.name == "Y")
    mean = autoeif.derive(Estimand(E(Y)))
    assert not any("Max/Min" in a for a in mean.assumptions)


# ------------------------------------------------------- singular-term screen, nested binders
#
# The screen tracks a binder kind and an elimination scope per binder: bound
# names must not be unioned across every ancestor while the kind is a single
# value, or a kind could be borrowed from one binder and a variable from
# another. These three examples separate the two, and each fails differently.

def _nested_symbols():
    X = RV("X", continuous=True)
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    return X.symbol(), Y.symbol(), get_star(Z.symbol())


def test_m01_sum_cannot_borrow_an_integral_from_another_variable():
    """`Sum(Integral(delta(X-Z*), (Y,0,1)), (X,1,2))`.

    Only Y is integrated; X is bound by the Sum. The value is
    `delta(1-Z*) + delta(2-Z*)`, still singular; it must not report itself
    "sifted by the enclosing integral over X" -- an integral that does not bind X.
    """
    x, y, zs = _nested_symbols()
    expr = sp.Sum(sp.Integral(sp.DiracDelta(x - zs), (y, 0, 1)), (x, 1, 2))
    assert analyse(expr).status != REGULAR


def test_m01_an_irrelevant_inner_sum_does_not_block_a_real_integral():
    """`Integral(Sum(delta(X-Z*), (Y,1,2)), (X,-oo,oo))`.

    The inner finite sum multiplies by 2; the outer integral over X genuinely
    sifts. The delta is eliminated and the value is 2. Refusing here would be
    the opposite error -- inventing an obstruction from a `Sum` that binds an
    unrelated variable.
    """
    x, y, zs = _nested_symbols()
    expr = sp.Integral(sp.Sum(sp.DiracDelta(x - zs), (y, 1, 2)), (x, -sp.oo, sp.oo))
    assert analyse(expr).status == REGULAR


def test_m01_a_power_between_the_binder_and_the_delta_is_not_repaired():
    """`Integral(Integral(delta(X-Z*), (Y,0,1))**2, (X,-oo,oo))`.

    The inner integral binds Y, not X, so it does not eliminate the delta: the
    square applies to a surviving distribution, and integrating over X afterwards
    cannot justify that undefined product. Contrast
    `Integral(delta(X), X)**2`, where the square is OUTSIDE the eliminating
    binder and therefore acts on the integral's value.
    """
    x, y, zs = _nested_symbols()
    expr = sp.Integral(sp.Integral(sp.DiracDelta(x - zs), (y, 0, 1)) ** 2,
                       (x, -sp.oo, sp.oo))
    assert analyse(expr).status != REGULAR


def test_m01_binder_chain_records_each_variable_with_its_own_operator():
    """The mechanism, asserted directly rather than only through outcomes."""
    from autoeif.regularity import _walk_occurrences

    x, y, zs = _nested_symbols()
    expr = sp.Sum(sp.Integral(sp.DiracDelta(x - zs), (y, 0, 1)), (x, 1, 2))
    occ = _walk_occurrences(expr)[0]
    kinds = {b.name: b.kind for b in occ.binders}
    assert kinds["X"] == "Sum"
    assert kinds["Y"] == "Integral"


# ------------------------------------------- binder identity and limits

def test_m01_dirac_in_an_integration_bound_is_not_silently_cleared():
    """`Integral(1, (X, 0, DiracDelta(Y*)))`.

    A walker that visits only the body never looks at a Dirac in a *limit*, and
    the expression would come back NO_SINGULAR_ATOMS -- cleared by not being
    examined. An integration bound is not an ordinary real endpoint and this
    engine defines no distribution-valued limit, so the answer is
    unsupported, not regular.
    """
    X = RV("X", continuous=True)
    Y = RV("Y", continuous=True)
    expr = sp.Integral(1, (X.symbol(), 0, sp.DiracDelta(get_star(Y.symbol()))))
    rep = analyse(expr)
    assert rep.status == UNRESOLVED
    assert not rep.is_l2_candidate
    assert rep.obligations


def test_m01_a_dummy_binder_does_not_bind_a_free_symbol_of_the_same_name():
    """Binding identity is SymPy's, not the printed name.

    `Integral(delta(X - Y*), (_X, 0, 1))` with `_X = Dummy('X')` has an
    integrand constant in the dummy; integrating over the unit interval leaves
    the free delta untouched. Matching on names reported it "integrated out".
    """
    X = RV("X", continuous=True)
    Y = RV("Y", continuous=True)
    dummy = sp.Dummy("X", real=True)
    expr = sp.Integral(sp.DiracDelta(X.symbol() - get_star(Y.symbol())), (dummy, 0, 1))
    rep = analyse(expr)
    assert rep.status == SINGULAR_TERM_SURVIVES
    assert any(t.survives for t in rep.terms)


def test_m01_the_real_binder_still_sifts_its_own_symbol():
    """Control for the test above: same shape, correct symbol, still cleared."""
    X = RV("X", continuous=True)
    Y = RV("Y", continuous=True)
    x = X.symbol()
    expr = sp.Integral(sp.DiracDelta(x - get_star(Y.symbol())), (x, -sp.oo, sp.oo))
    assert analyse(expr).status == REGULAR
