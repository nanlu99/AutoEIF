"""Conditional target sums checked against explicit cells and weighted values."""

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction

import pytest

from autoeif.target import Node, TargetProgram
from autoeif.target_eval import TargetBudgetExceeded, TargetUndefined, evaluate_target


@dataclass(frozen=True)
class ToyLaw:
    coords: tuple[str, ...]
    support: tuple[tuple[Fraction, ...], ...]
    probs: tuple[Fraction, ...]


@pytest.fixture
def law():
    return ToyLaw(
        ("X", "Y"),
        ((Fraction(0), Fraction(0)), (Fraction(0), Fraction(3)),
         (Fraction(1), Fraction(0)), (Fraction(1), Fraction(3))),
        (Fraction(1, 5), Fraction(3, 10), Fraction(2, 5), Fraction(1, 10)),
    )


def coord(name):
    return Node("coord", name=name)


def expectation(body, *over):
    return Node("expectation", args=(body,), over=over)


def conditional(body, *given):
    return Node("conditional_expectation", args=(body,), given=given)


def program(body, definitions=()):
    return TargetProgram(version=1, definitions=tuple(definitions), body=body)


def conditional_square():
    body = expectation(Node("pow", args=(Node("ref", name="m"),), power=2), "X")
    return program(body, (("m", conditional(coord("Y"), "X")),))


def test_conditional_square_matches_weighted_cells_and_not_marginal_square(law):
    m_zero = (Fraction(1, 5) * 0 + Fraction(3, 10) * 3) / Fraction(1, 2)
    m_one = (Fraction(2, 5) * 0 + Fraction(1, 10) * 3) / Fraction(1, 2)
    assert m_zero == Fraction(9, 5)
    assert m_one == Fraction(3, 5)
    oracle = Fraction(1, 2) * m_zero**2 + Fraction(1, 2) * m_one**2
    assert evaluate_target(conditional_square(), law) == oracle == Fraction(9, 5)
    marginal_mean = Fraction(3, 10) * 3 + Fraction(1, 10) * 3
    assert marginal_mean**2 == Fraction(36, 25) != oracle


@pytest.mark.parametrize("x, probabilities, expected", [
    (0, (Fraction(2, 5), Fraction(3, 5)), Fraction(9, 5)),
    (1, (Fraction(4, 5), Fraction(1, 5)), Fraction(3, 5)),
])
def test_direct_conditional_values_have_cell_normalization(x, probabilities, expected):
    cell_law = ToyLaw(("X", "Y"), ((Fraction(x), Fraction(0)), (Fraction(x), Fraction(3))),
                      probabilities)
    target = program(expectation(conditional(coord("Y"), "X"), "X"))
    assert evaluate_target(target, cell_law) == expected


def test_conditionals_recompute_under_perturbation_instead_of_freezing(law):
    target = conditional_square()
    t = Fraction(1, 100)
    plus = ToyLaw(law.coords, law.support,
                  (law.probs[0] - t, law.probs[1] + t, law.probs[2], law.probs[3]))
    minus = ToyLaw(law.coords, law.support,
                   (law.probs[0] + t, law.probs[1] - t, law.probs[2], law.probs[3]))
    base_value = evaluate_target(target, law)
    plus_value = evaluate_target(target, plus)
    minus_value = evaluate_target(target, minus)
    assert base_value == Fraction(9, 5)
    assert plus_value == Fraction(9, 5) + Fraction(54, 5) * t + 18 * t**2
    assert minus_value == Fraction(9, 5) - Fraction(54, 5) * t + 18 * t**2
    assert (plus_value - minus_value) / (2 * t) == Fraction(54, 5)
    # Both perturbations keep P(X) fixed, so frozen cell means give derivative 0.
    frozen_plus = frozen_minus = Fraction(1, 2) * (Fraction(9, 5)**2 + Fraction(3, 5)**2)
    assert (frozen_plus - frozen_minus) / (2 * t) == 0
    assert evaluate_target(target, law) == base_value


def test_conditional_body_binds_complete_rows_without_outer_y(law):
    body = Node("add", args=(coord("X"), coord("Y")))
    target = program(expectation(conditional(body, "X"), "X"))
    oracle = Fraction(1, 5) * 0 + Fraction(3, 10) * 3 + Fraction(2, 5) * 1 + Fraction(1, 10) * 4
    assert evaluate_target(target, law) == oracle == Fraction(17, 10)


def test_conditional_scope_restores_enclosing_y_after_redraw(law):
    body = Node("add", args=(coord("Y"), conditional(coord("Y"), "X"), coord("Y")))
    target = program(expectation(body, "X", "Y"))
    assert evaluate_target(target, law) == 3 * Fraction(6, 5)


def test_nested_conditionals_bind_each_inner_given_from_current_row(law):
    body = conditional(conditional(coord("Y"), "X"), "Y")
    assert evaluate_target(program(expectation(body, "Y")), law) == Fraction(6, 5)


def test_joint_conditioning_respects_coordinate_names(law):
    body = Node("add", args=(coord("Y"), coord("X")))
    target = program(expectation(conditional(body, "Y", "X"), "X", "Y"))
    assert evaluate_target(target, law) == Fraction(17, 10)


def test_null_joint_cell_is_undefined_even_when_its_marginals_have_mass():
    law = ToyLaw(("X", "Y"), ((Fraction(0), Fraction(1)), (Fraction(1), Fraction(0))),
                 (Fraction(1, 2), Fraction(1, 2)))
    # Separate marginal redraws reach (0,0), absent from the joint support.
    body = expectation(expectation(conditional(coord("Y"), "X", "Y"), "Y"), "X")
    with pytest.raises(TargetUndefined, match="zero.*mass|zero.*probability"):
        evaluate_target(program(body), law)


def test_zero_mass_rows_are_skipped_before_conditional_integrand_evaluation():
    law = ToyLaw(("X", "Y"), ((Fraction(0), Fraction(0)), (Fraction(0), Fraction(3))),
                 (Fraction(0), Fraction(1)))
    inverse = Node("div", args=(Node("const", value=Fraction(1)), coord("Y")))
    target = program(expectation(conditional(inverse, "X"), "X"))
    assert evaluate_target(target, law) == Fraction(1, 3)
    with pytest.raises(TargetUndefined, match="zero denominator"):
        evaluate_target(target, ToyLaw(law.coords, law.support, (Fraction(1, 2), Fraction(1, 2))))


def test_conditional_work_exhaustion_is_explicit(law):
    with pytest.raises(TargetBudgetExceeded, match="work limit"):
        evaluate_target(conditional_square(), law, max_steps=130)
    assert evaluate_target(conditional_square(), law) == Fraction(9, 5)


def test_conditionals_do_not_mutate_their_program_or_law(law):
    target = conditional_square()
    original_law = deepcopy(law)
    original_program = deepcopy(target)
    assert evaluate_target(target, law) == Fraction(9, 5)
    assert law == original_law
    assert target == original_program
