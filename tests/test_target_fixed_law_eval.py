"""Fixed averaging measures must not freeze or replace the current law P."""

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction

import pytest

from autoeif.target import FixedLaw, Node, TargetProgram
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


@pytest.fixture
def fixed():
    return FixedLaw("Q", ("X",), ((Fraction(0),), (Fraction(1),)),
                    (Fraction(1, 4), Fraction(3, 4)))


def coord(name):
    return Node("coord", name=name)


def expectation(body, *over, law="P"):
    return Node("expectation", args=(body,), over=over, law=law)


def program(body, fixed_laws, definitions=()):
    return TargetProgram(version=1, definitions=tuple(definitions), body=body,
                         laws=tuple(fixed_laws))


def shifted(law, t):
    return ToyLaw(law.coords, law.support,
                  (law.probs[0] - t, law.probs[1] + t, law.probs[2], law.probs[3]))


def conditional_average(fixed):
    conditional = Node("conditional_expectation", args=(coord("Y"),), given=("X",))
    return program(expectation(Node("ref", name="m"), "X", law="Q"), (fixed,),
                   (("m", conditional),))


def test_fixed_mean_is_exact_and_constant_across_changes_to_p(law, fixed):
    target = program(expectation(coord("X"), "X", law="Q"), (fixed,))
    oracle = Fraction(1, 4) * 0 + Fraction(3, 4) * 1
    assert evaluate_target(target, law) == oracle == Fraction(3, 4)
    assert evaluate_target(target, shifted(law, Fraction(1, 100))) == oracle
    assert evaluate_target(target, law) == oracle


def test_declared_fixed_values_are_used_even_outside_p_support(law):
    fixed = FixedLaw("Q", ("X",), ((Fraction(4),), (Fraction(-2),)),
                     (Fraction(1, 3), Fraction(2, 3)))
    target = program(expectation(coord("X"), "X", law="Q"), (fixed,))
    assert evaluate_target(target, law) == Fraction(1, 3) * 4 + Fraction(2, 3) * -2 == 0


def test_nested_p_mean_uses_current_p_inside_fixed_average(law, fixed):
    body = Node("mul", args=(coord("X"), expectation(coord("Y"), "Y")))
    target = program(expectation(body, "X", law="Q"), (fixed,))
    oracle = Fraction(3, 4) * (Fraction(3, 10) * 3 + Fraction(1, 10) * 3)
    assert evaluate_target(target, law) == oracle == Fraction(9, 10)
    t = Fraction(1, 100)
    assert evaluate_target(target, shifted(law, t)) == oracle + Fraction(9, 4) * t


def test_current_p_conditional_is_weighted_by_q_not_p(law, fixed):
    m_zero = Fraction(3, 10) * 3 / Fraction(1, 2)
    m_one = Fraction(1, 10) * 3 / Fraction(1, 2)
    oracle = Fraction(1, 4) * m_zero + Fraction(3, 4) * m_one
    assert evaluate_target(conditional_average(fixed), law) == oracle == Fraction(9, 10)
    wrong_p_average = Fraction(1, 2) * m_zero + Fraction(1, 2) * m_one
    assert wrong_p_average == Fraction(6, 5) != oracle


def test_conditionals_under_fixed_average_recompute_when_p_changes(law, fixed):
    target = conditional_average(fixed)
    t = Fraction(1, 100)
    plus_value = evaluate_target(target, shifted(law, t))
    minus_value = evaluate_target(target, shifted(law, -t))
    assert plus_value == Fraction(9, 10) + Fraction(3, 2) * t
    assert minus_value == Fraction(9, 10) - Fraction(3, 2) * t
    assert (plus_value - minus_value) / (2 * t) == Fraction(3, 2)
    frozen_value = Fraction(1, 4) * Fraction(9, 5) + Fraction(3, 4) * Fraction(3, 5)
    assert (frozen_value - frozen_value) / (2 * t) == 0
    assert evaluate_target(target, law) == Fraction(9, 10)


def test_nested_p_redraw_restores_fixed_outer_scope(law, fixed):
    body = Node("add", args=(coord("X"), expectation(coord("X"), "X"), coord("X")))
    target = program(expectation(body, "X", law="Q"), (fixed,))
    assert evaluate_target(target, law) == 2 * Fraction(3, 4) + Fraction(1, 2) == 2
    assert evaluate_target(target, law) != 3 * Fraction(3, 4)


def test_multiple_fixed_measures_keep_distinct_redraws_and_restore_scope(law, fixed):
    second = FixedLaw("V", ("X",), ((Fraction(4),), (Fraction(8),)),
                      (Fraction(1, 2), Fraction(1, 2)))
    body = Node("add", args=(coord("X"), expectation(coord("X"), "X", law="V"), coord("X")))
    target = program(expectation(body, "X", law="Q"), (fixed, second))
    assert evaluate_target(target, law) == 2 * Fraction(3, 4) + 6 == Fraction(15, 2)


def joint_fixed():
    return FixedLaw(
        "Q", ("Y", "X"),
        ((Fraction(2), Fraction(0)), (Fraction(5), Fraction(1)), (Fraction(11), Fraction(3))),
        (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)),
    )


def test_fixed_joint_average_and_separate_marginals_have_distinct_values(law):
    body = Node("mul", args=(coord("X"), coord("Y")))
    joint = program(expectation(body, "X", "Y", law="Q"), (joint_fixed(),))
    marginals = program(expectation(expectation(body, "Y", law="Q"), "X", law="Q"),
                        (joint_fixed(),))
    joint_oracle = Fraction(1, 2) * 0 * 2 + Fraction(1, 3) * 1 * 5 + Fraction(1, 6) * 3 * 11
    marginal_oracle = (Fraction(1, 3) + Fraction(1, 6) * 3) * (
        Fraction(1, 2) * 2 + Fraction(1, 3) * 5 + Fraction(1, 6) * 11
    )
    assert evaluate_target(joint, law) == joint_oracle == Fraction(43, 6)
    assert evaluate_target(marginals, law) == marginal_oracle == Fraction(15, 4)
    assert joint_oracle != marginal_oracle


def test_fixed_marginal_redraw_holds_other_coordinates_from_p(law):
    body = Node("mul", args=(coord("X"), coord("Y")))
    target = program(expectation(expectation(body, "Y", law="Q"), "X"), (joint_fixed(),))
    assert evaluate_target(target, law) == Fraction(1, 2) * Fraction(9, 2) == Fraction(9, 4)


def test_zero_fixed_weight_skips_undefined_arithmetic(law):
    fixed = FixedLaw("Q", ("X",), ((Fraction(0),), (Fraction(2),)),
                     (Fraction(0), Fraction(1)))
    inverse = Node("div", args=(Node("const", value=Fraction(1)), coord("X")))
    target = program(expectation(inverse, "X", law="Q"), (fixed,))
    assert evaluate_target(target, law) == Fraction(1, 2)


def test_positive_q_mass_does_not_fill_a_null_p_conditioning_cell(law):
    fixed = FixedLaw("Q", ("X",), ((Fraction(2),),), (Fraction(1),))
    with pytest.raises(TargetUndefined, match="zero.*mass"):
        evaluate_target(conditional_average(fixed), law)


def test_zero_q_mass_does_not_require_a_conditional_on_missing_p_cell(law):
    fixed = FixedLaw("Q", ("X",), ((Fraction(2),), (Fraction(0),)),
                     (Fraction(0), Fraction(1)))
    assert evaluate_target(conditional_average(fixed), law) == Fraction(9, 5)


def test_fixed_law_snapshot_is_charged_to_shared_work_budget(law):
    fixed = FixedLaw("Q", ("X",), tuple((Fraction(i),) for i in range(100)),
                     (Fraction(1, 100),) * 100)
    # Even unused fixed-law input must be bounded and validated in this call.
    target = program(Node("const", value=Fraction(7)), (fixed,))
    with pytest.raises(TargetBudgetExceeded, match="work limit"):
        evaluate_target(target, law, max_steps=100)
    assert evaluate_target(target, law) == 7


def test_fixed_laws_and_program_are_not_mutated_when_p_changes(law, fixed):
    target = conditional_average(fixed)
    original_target, original_law = deepcopy(target), deepcopy(law)
    assert evaluate_target(target, shifted(law, Fraction(1, 100))) == Fraction(183, 200)
    assert target == original_target
    assert fixed == original_target.laws[0]
    assert law == original_law
