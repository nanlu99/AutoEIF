"""``compare_symbolic`` does each piece of algebra once, and decides exactly as without memoisation.

Within one comparison ``_zero_by_algebra`` (expand, cancel/together, simplify,
radsimp, simplify-after-powsimp) would otherwise run repeatedly on the same
expression: ``rewritten`` is ``diff`` itself when no identity fires, and the
iterated-expectation retry (layer 3c) rebuilds ``diff`` again when there is
nothing to unfold; the final residual would re-run ``simplify(rewritten)``. So
the algebra is memoised per call, layer 3c is skipped when its difference is the
one layers 3a/3b already decided, and the residual reuses the ``simplify``. The
level logic and ``SIMPLIFY_OPS_LIMIT`` do not depend on the memo.

Every case here is compared against the unmemoised behaviour
(``compare._ALGEBRA_MEMO = False``) on ``ComparisonResult.to_dict()``.
"""
from __future__ import annotations

import pytest
import sympy as sp

from benchmarks.literature_eif.harness import compare as cmp_mod

x, a, b = sp.symbols("x a b")
Y, PSI = sp.symbols("Y Psi")

_SWAP = cmp_mod.Identity(name="test_swap_a_for_b", statement="a = b",
                         apply=lambda e: e.subs(a, b), assumptions=("a equals b",))

CASES = {
    # Layers 3a-3c all fail; the residual is printed.
    "mismatch": (x**2, x, {}),
    "rational_residual": (x / (x + 1) + 1 / (x + 1), sp.Integer(2), {}),
    # Level A by algebra alone.
    "algebraic_equality": ((x + 1) ** 2, x**2 + 2 * x + 1, {}),
    # Centering (layer 2) before an exact match.
    "uncentred_reference": (Y - PSI, Y, {"reference_centered": False}),
    # Layer 3b: an identity fires, so ``rewritten`` differs from ``diff``.
    "identity_level_b": (a + 1, b + 1, {"identities": (_SWAP,)}),
    # An identity fires but the difference survives it.
    "identity_then_mismatch": (a + x, b, {"identities": (_SWAP,)}),
    # Nothing produced / nothing to compare with.
    "no_candidate": (None, x, {}),
    "no_reference": (x, None, {}),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_results_are_identical_with_and_without_the_memo(name, monkeypatch):
    auto, reference, kwargs = CASES[name]
    memoised = cmp_mod.compare_symbolic(auto, reference, **kwargs).to_dict()
    monkeypatch.setattr(cmp_mod, "_ALGEBRA_MEMO", False)
    plain = cmp_mod.compare_symbolic(auto, reference, **kwargs).to_dict()
    assert memoised == plain


def _count_algebra(monkeypatch):
    calls = []
    real = cmp_mod._zero_by_algebra

    def counting(diff, **kwargs):
        calls.append(diff)
        return real(diff, **kwargs)

    monkeypatch.setattr(cmp_mod, "_zero_by_algebra", counting)
    return calls


def test_an_identical_rewrite_is_decided_by_one_algebra_evaluation(monkeypatch):
    """No identity fires and there is nothing to unfold: ``diff``, ``rewritten``,
    ``diff_u`` and ``rewritten_u`` are one expression, evaluated once."""
    calls = _count_algebra(monkeypatch)
    memoised = cmp_mod.compare_symbolic(x**2, x).to_dict()
    with_memo = len(calls)
    calls.clear()
    monkeypatch.setattr(cmp_mod, "_ALGEBRA_MEMO", False)
    plain = cmp_mod.compare_symbolic(x**2, x).to_dict()
    without_memo = len(calls)

    assert memoised == plain
    assert memoised["level"] == "E"           # every layer really ran and failed
    assert with_memo == 1
    assert without_memo >= 2 and without_memo > with_memo


def test_the_residual_reuses_the_simplify_of_layer_3b(monkeypatch):
    seen = []
    real = sp.simplify

    def spy(expr, *args, **kwargs):
        seen.append(expr)
        return real(expr, *args, **kwargs)

    monkeypatch.setattr(sp, "simplify", spy)
    diff = x**2 - x

    def simplifies_of_diff() -> int:
        return sum(1 for e in seen if e == diff)

    cmp_mod._zero_by_algebra(diff)          # one evaluation of the algebra, for scale
    one_evaluation = simplifies_of_diff()
    seen.clear()
    memoised = cmp_mod.compare_symbolic(x**2, x).to_dict()
    with_memo = simplifies_of_diff()
    seen.clear()
    monkeypatch.setattr(cmp_mod, "_ALGEBRA_MEMO", False)
    plain = cmp_mod.compare_symbolic(x**2, x).to_dict()
    without_memo = simplifies_of_diff()

    assert memoised == plain
    assert memoised["difference"] == plain["difference"] == str(real(diff))
    assert one_evaluation >= 1
    # One evaluation of the algebra and NO separate simplify for the residual.
    assert with_memo == one_evaluation
    # Without the memo: at least layers 3a and 3b, plus the residual's own simplify.
    assert without_memo >= 2 * one_evaluation + 1


def test_an_identity_rewrite_is_still_evaluated_separately(monkeypatch):
    """The memo is keyed by the expression: a rewrite that CHANGED the
    difference is a new expression and is evaluated, not looked up."""
    calls = _count_algebra(monkeypatch)
    result = cmp_mod.compare_symbolic(a + 1, b + 1, identities=(_SWAP,))
    assert result.level.value == "B"
    assert len(calls) == 2
    assert calls[0] != calls[1]
