"""``projection._solve_exact``: exact solve, singular systems refused.

A singular system has no unique solution, so the solver raises unless the
caller states that a consistent singular system is admissible (the normal
equations of a projection onto a dependent spanning list).
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product

import pytest

from autoeif.numeric import DiscreteLaw
from autoeif.projection import SingularSystemError, _solve_exact, inner, project_span


def test_nonsingular_system_is_solved_exactly():
    matrix = [[F(2), F(1)], [F(1), F(3)]]
    rhs = [F(1), F(2)]
    x = _solve_exact(matrix, rhs)
    assert [sum(a * b for a, b in zip(row, x)) for row in matrix] == rhs
    assert x == [F(1, 5), F(3, 5)]


def test_singular_system_raises_by_default():
    with pytest.raises(SingularSystemError, match="rank 1"):
        _solve_exact([[F(1), F(2)], [F(2), F(4)]], [F(1), F(2)])
    # A singular system is refused even when it happens to be consistent.
    with pytest.raises(SingularSystemError):
        _solve_exact([[F(0), F(0)], [F(0), F(0)]], [F(0), F(0)])


def test_singular_error_is_a_value_error():
    with pytest.raises(ValueError):
        _solve_exact([[F(1), F(1)], [F(1), F(1)]], [F(1), F(1)])


def test_allow_singular_solves_consistent_and_refuses_inconsistent():
    matrix = [[F(1), F(2)], [F(2), F(4)]]
    x = _solve_exact(matrix, [F(1), F(2)], allow_singular=True)
    assert [sum(a * b for a, b in zip(row, x)) for row in matrix] == [F(1), F(2)]
    with pytest.raises(SingularSystemError, match="inconsistent"):
        _solve_exact(matrix, [F(1), F(3)], allow_singular=True)


def test_non_square_system_is_refused():
    with pytest.raises(ValueError, match="square"):
        _solve_exact([[F(1), F(2)]], [F(1), F(2)])


def test_projection_onto_a_dependent_spanning_list_is_unchanged():
    support = tuple(product((F(0), F(1)), (F(0), F(1))))
    law = DiscreteLaw(("X", "Y"), support, (F(1, 8), F(3, 8), F(1, 4), F(1, 4)), "t")
    s1 = [F(1), F(-1), F(2), F(0)]
    s2 = [F(0), F(1), F(-1), F(3)]
    f = [F(3), F(1), F(-2), F(5)]
    independent = project_span(law, f, [s1, s2])
    dependent = project_span(law, f, [s1, s2, [a + 2 * b for a, b in zip(s1, s2)]])
    assert independent == dependent
    residual = [a - b for a, b in zip(f, independent)]
    assert inner(law, residual, s1) == 0 and inner(law, residual, s2) == 0
