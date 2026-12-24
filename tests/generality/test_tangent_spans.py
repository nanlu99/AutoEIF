"""Coordinate spans of varying dimension, checked on exact finite laws."""
from fractions import Fraction as F
from itertools import product

import pytest
import sympy as sp

from autoeif.ir import Add, Const, Mul, Obs, Pow
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.project_symbolic import project_symbolic
from autoeif.projection import inner, tangent_diagnostics
from autoeif.tangent_space import tangent_for


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("offset", [F(-2), F(3, 2)])
def test_span_projection_normal_equations_derivative_and_coordinate_permutation(dimension, offset):
    coords = tuple(f"feature_{j}" for j in range(dimension)) + ("endpoint",)
    support = tuple(product((offset, offset + 3), repeat=len(coords)))
    weights = [F(1 + (k * k + 3 * k) % 11) for k in range(len(support))]
    law = DiscreteLaw(coords, support, tuple(w / sum(weights) for w in weights), "correlated")
    tangent = tangent_for("score_span", of=coords[:-1])
    candidate = Add((Pow(Obs("endpoint"), 2), Mul((Obs(coords[0]), Obs("endpoint")))))
    projection = project_symbolic(tangent, candidate)
    assert projection.ok and projection.dimension == dimension
    values = [pt[-1] ** 2 + pt[0] * pt[-1] for pt in support]
    basis = []
    for j in range(dimension):
        m = sum(p * pt[j] for p, pt in zip(law.probs, support))
        basis.append([pt[j] - m for pt in support])
    gram = sp.Matrix([[inner(law, a, b) for b in basis] for a in basis])
    rhs = sp.Matrix([inner(law, a, values) for a in basis])
    coefficients = list(gram.inv() * rhs)
    expected = [sum(F(c) * b[k] for c, b in zip(coefficients, basis))
                for k in range(len(support))]
    cache = {}
    symbolic = [eval_ir(projection.node, dict(zip(coords, pt)), law, cache=cache)
                for pt in support]
    assert symbolic == expected == tangent.project(law, values)
    assert tangent.project(law, symbolic) == symbolic
    assert tangent_diagnostics(tangent, law).ok
    for score in basis:
        # E[h] is linear in the masses; this is its exact first variation.
        t = F(1, 100)
        tilted = law.tilted(score, t)
        derivative = (sum(p * h for p, h in zip(tilted.probs, values))
                      - sum(p * h for p, h in zip(law.probs, values))) / t
        assert derivative == inner(law, symbolic, score)
    assert tangent.project(law, values) != values
    # Reordering observation storage cannot change the same coordinate span.
    permuted = DiscreteLaw(coords[::-1], tuple(pt[::-1] for pt in support),
                           law.probs, "permuted-coordinates")
    assert tangent.project(permuted, values) == symbolic
    wrong = [a + b for a, b in zip(symbolic, basis[-1])]
    assert tangent.project(law, wrong) == wrong
    assert inner(law, wrong, basis[-1]) != inner(law, values, basis[-1])


@pytest.mark.parametrize("names", [("a", "a"), ("a", "b", "c", "d")])
def test_symbolic_span_refuses_dependent_or_out_of_budget_declarations(names):
    result = project_symbolic(tangent_for("score_span", of=names), Const(F(1)))
    assert not result.ok
    assert "linearly dependent" in result.reason or "limited to dimension 3" in result.reason


def test_exact_span_projection_handles_dependent_generators():
    law = DiscreteLaw(("x", "y"), ((F(0), F(2)), (F(1), F(4)), (F(2), F(6))),
                      (F(1, 6), F(1, 3), F(1, 2)), "dependent-coordinates")
    tangent = tangent_for("score_span", of=("x", "y"))
    values = [F(1), F(-2), F(4)]
    one_dimensional = tangent_for("score_span", of="x")
    assert tangent.project(law, values) == one_dimensional.project(law, values)
    assert tangent_diagnostics(tangent, law).ok


def test_exact_span_projection_handles_a_constant_generator():
    law = DiscreteLaw(("x", "fixed"), ((F(0), F(7)), (F(1), F(7)), (F(2), F(7))),
                      (F(1, 6), F(1, 3), F(1, 2)), "constant-coordinate")
    tangent = tangent_for("score_span", of=("x", "fixed"))
    values = [F(1), F(-2), F(4)]
    assert tangent.project(law, values) == tangent_for("score_span", of="x").project(law, values)
    assert tangent_diagnostics(tangent, law).ok
