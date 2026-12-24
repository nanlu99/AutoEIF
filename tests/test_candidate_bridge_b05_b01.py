"""Bind the path checks to the ACTUAL derived candidate.

The reference calculations in `test_b05_regular_and_exceptional_laws.py` and
`test_b01_continuous_score_path.py` are independent of AutoEIF by design -- that
is what makes them evidence rather than a tautology. But independence has a
cost: those modules never call `derive`, so changing
the engine's output would leave them passing.

This module closes that gap from the other side. It derives the candidate
freshly, resolves its atoms under an explicit law, and evaluates the two
quantities that matter:

    E_P[phi]            must be 0        (phi is a gradient, hence centred)
    E_P[phi * s]        must equal dPsi/dt along a stated path

and then **corrupts the derived candidate and requires the same pipeline to
fail**, so a passing result cannot come from a check that is merely satisfiable.

Scope, stated rather than implied: one law and one path per case, finite support
for B05 (X degenerate, R binary, Y on two points) and a continuous X for B01
handled analytically. Nothing here is a formal proof, and no Lean step is asked
to prove the compiler's symbolic step.
"""
from __future__ import annotations

from fractions import Fraction as F

import pytest
import sympy as sp

import autoeif
from autoeif.symbols import reset_registry


@pytest.fixture(autouse=True)
def _clean():
    reset_registry()
    yield
    reset_registry()


# ----------------------------------------------------------------- B05 bridge

#: The regular law from test_b05_regular_and_exceptional_laws.py, restated here
#: so the bridge is self-contained: X == 0, R ~ Bern(1/2),
#: Y | R=1 in {0,2}, Y | R=0 in {-1,1}. So mu_1 = 1, mu_0 = 0, pi_1 = 1/2.
B05_LAW = {(1, 0): F(1, 4), (1, 2): F(1, 4), (0, -1): F(1, 4), (0, 1): F(1, 4)}
B05_MU = {1: F(1), 0: F(0)}
B05_PI = {1: F(1, 2), 0: F(1, 2)}


def _derive_b05():
    from benchmarks.literature_eif.specs.B05_optimal_rule_value_exceptional import CASE
    return autoeif.derive(CASE.build().estimand)


def _resolve_b05(expr, r, y):
    """Evaluate a derived B05 candidate at one observation, under B05_LAW.

    Every atom reading is declared here; anything unrecognised raises rather
    than being silently treated as zero.
    """
    subs = {}
    for node in sp.preorder_traversal(expr):
        if not isinstance(node, sp.Function):
            continue
        head = type(node).__name__
        if head == "f_X":
            subs[node] = sp.Integer(1)                       # X degenerate
        elif head == "f_X_R":
            arm = int(node.args[1])
            subs[node] = sp.Rational(B05_PI[arm])            # p(x) * pi_arm
        elif head == "mu1":
            subs[node] = sp.Rational(B05_MU[1])
        elif head == "mu0":
            subs[node] = sp.Rational(B05_MU[0])
        elif head == "Expectation":
            subs[node] = sp.Integer(1)                       # V* = E[max] = 1
        elif head in ("Heaviside", "KroneckerDelta", "Max", "Min", "DiracDelta"):
            continue                                          # evaluated below
        else:
            raise AssertionError(f"unrecognised atom in candidate: {node}")
    out = expr.xreplace(subs)
    by_name = {s.name: s for s in out.free_symbols}
    point = {}
    if "Y_star" in by_name:
        point[by_name["Y_star"]] = sp.Rational(y)
    if "R_star" in by_name:
        point[by_name["R_star"]] = sp.Integer(r)
    if "X_star" in by_name:
        point[by_name["X_star"]] = sp.Integer(0)
    out = sp.simplify(out.xreplace(point))
    assert not out.free_symbols, f"unbound after resolution: {out}"
    return F(sp.Rational(out))


def _b05_mean(expr):
    return sum(_resolve_b05(expr, r, y) * m for (r, y), m in B05_LAW.items())


def _b05_pairing(expr):
    """E[phi * s] for the winning-arm score s = 1{R=1}(Y - mu_1)."""
    total = F(0)
    for (r, y), m in B05_LAW.items():
        s = (F(y) - B05_MU[1]) if r == 1 else F(0)
        total += _resolve_b05(expr, r, y) * s * m
    return total


def test_b05_derived_candidate_is_centred_under_the_law():
    assert _b05_mean(_derive_b05().raw) == 0


def test_b05_derived_candidate_reproduces_the_score_pairing():
    """dV*/dt = Var(Y|R=1) = 1 along the winning-arm path; the candidate must match."""
    assert _b05_pairing(_derive_b05().raw) == 1


def test_b05_derived_candidate_equals_the_hand_diagnostic_pointwise():
    """2R(Y-1) at every support point, from the ACTUAL derived expression."""
    raw = _derive_b05().raw
    for (r, y) in B05_LAW:
        assert _resolve_b05(raw, r, y) == 2 * r * (F(y) - 1)


@pytest.mark.parametrize("corruption", ["drop_residual", "flip_sign", "double"])
def test_corrupting_the_b05_candidate_breaks_the_same_check(corruption):
    """Non-vacuity: the bridge must be able to fail.

    Each mutation is applied to the derived expression itself, then pushed
    through exactly the pipeline the passing tests use.
    """
    raw = _derive_b05().raw
    by_name = {s.name: s for s in raw.free_symbols}
    if corruption == "drop_residual":
        broken = raw.xreplace({by_name["Y_star"]: sp.Integer(1)})   # kill Y - mu
    elif corruption == "flip_sign":
        broken = -raw
    else:
        broken = 2 * raw
    assert (_b05_mean(broken) != 0) or (_b05_pairing(broken) != 1), (
        f"{corruption} left both checks satisfied; the bridge cannot fail")


# ----------------------------------------------------------------- B01 bridge

def _derive_b01():
    from benchmarks.literature_eif.specs.B01_reference_population_mean import CASE
    return autoeif.derive(CASE.build().estimand)


#: Continuous law from test_b01_continuous_score_path.py:
#: X ~ U(0,1), e(x) = 1/2 + x/4, m(x) = x, Y = m(X) +- 1, p_0(x) = 2x.
def _b01_atoms(x):
    return {"f_X": 1.0, "f_X_R": (0.5 + x / 4.0), "p_0": 2.0 * x, "y": x}


def _resolve_b01(expr, x, r, y):
    subs = {}
    for node in sp.preorder_traversal(expr):
        if not isinstance(node, sp.Function):
            continue
        head = type(node).__name__
        table = _b01_atoms(x)
        if head in table:
            subs[node] = sp.Float(table[head])
        elif head in ("KroneckerDelta", "DiracDelta", "Heaviside"):
            continue
        else:
            raise AssertionError(f"unrecognised atom in candidate: {node}")
    out = expr.xreplace(subs)
    by_name = {s.name: s for s in out.free_symbols}
    point = {}
    for name, val in (("Y_star", y), ("R_star", r), ("X_star", x)):
        if name in by_name:
            point[by_name[name]] = sp.Float(val) if name != "R_star" else sp.Integer(r)
    out = sp.simplify(out.xreplace(point))
    assert not out.free_symbols, f"unbound after resolution: {out}"
    return float(out)


def _b01_quad(expr, weight):
    """Integrate `weight(x, r, y) * phi` over the law with Simpson in x."""
    n = 2001
    step = 1.0 / (n - 1)
    total = 0.0
    for i in range(n):
        x = i * step
        w = 1 if i in (0, n - 1) else (4 if i % 2 == 1 else 2)
        e = 0.5 + x / 4.0
        inner = 0.0
        for y in (x + 1.0, x - 1.0):                 # R = 1 arm, +-1 residual
            inner += e * 0.5 * _resolve_b01(expr, x, 1, y) * weight(x, 1, y)
        inner += (1 - e) * _resolve_b01(expr, x, 0, 0.0) * weight(x, 0, 0.0)
        total += w * inner
    return total * step / 3.0


def test_b01_derived_candidate_is_centred_under_the_continuous_law():
    assert abs(_b01_quad(_derive_b01().raw, lambda x, r, y: 1.0)) < 1e-6


def test_b01_derived_candidate_reproduces_the_score_pairing():
    """E[phi s] must be 2/3, the target derivative along the stated path."""
    got = _b01_quad(_derive_b01().raw,
                    lambda x, r, y: (y - x) * x if r == 1 else 0.0)
    assert abs(got - 2.0 / 3.0) < 1e-6


@pytest.mark.parametrize("corruption", ["drop_weight", "flip_sign"])
def test_corrupting_the_b01_candidate_breaks_the_same_check(corruption):
    raw = _derive_b01().raw
    if corruption == "flip_sign":
        broken = -raw
    else:
        # remove the p_0 change-of-measure factor from the derived expression
        p0 = next(n for n in sp.preorder_traversal(raw)
                  if isinstance(n, sp.Function) and type(n).__name__ == "p_0")
        broken = raw.xreplace({p0: sp.Integer(1)})
    got = _b01_quad(broken, lambda x, r, y: (y - x) * x if r == 1 else 0.0)
    assert abs(got - 2.0 / 3.0) > 1e-3, (
        f"{corruption} still reproduced the pairing; the bridge cannot fail")
