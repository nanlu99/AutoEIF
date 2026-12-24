"""``0 · (1/0)`` in the exact numerical layer: an inverse of a null nuisance value multiplied by an exact
zero (A/π at π = 0, A = 0) is not an undefined candidate, while a pole no factor cancels still raises."""
from __future__ import annotations

from fractions import Fraction as F

import pytest

from autoeif.ir import Add, Const, Mul, Obs, Pow
from autoeif.numeric import DiscreteLaw, eval_ir

LAW = DiscreteLaw(("A", "X"), ((F(0), F(0)), (F(1), F(1))), (F(1, 2), F(1, 2)))


def test_a_zero_factor_cancels_an_inverse_of_zero():
    node = Mul((Obs("A"), Pow(Obs("X"), -1)))                 # A / X at A = 0, X = 0
    assert eval_ir(node, {"A": F(0), "X": F(0)}, LAW) == 0
    node = Mul((Pow(Obs("X"), -1), Obs("A")))                 # the order of the factors is irrelevant
    assert eval_ir(node, {"A": F(0), "X": F(0)}, LAW) == 0


def test_an_uncancelled_pole_still_raises():
    node = Mul((Const(F(3)), Pow(Obs("X"), -1)))
    with pytest.raises(ZeroDivisionError):
        eval_ir(node, {"A": F(1), "X": F(0)}, LAW)
    node = Pow(Obs("X"), -1)
    with pytest.raises(ZeroDivisionError):
        eval_ir(node, {"A": F(0), "X": F(0)}, LAW)


def test_values_off_the_pole_are_unchanged():
    node = Add((Mul((Obs("A"), Pow(Obs("X"), -1))), Const(F(1))))
    assert eval_ir(node, {"A": F(1), "X": F(1)}, LAW) == 2
