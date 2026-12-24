"""Independent target values on small, explicitly specified finite laws.

These examples are plain means and polynomial compositions, with handwritten
weighted-sum oracles; no reference catalogue or candidate formula is consulted.
"""

from __future__ import annotations

import ast
import inspect
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace

import pytest

from autoeif.target import Node, TargetError, TargetProgram, parse_program
from autoeif.target_eval import (
    TargetBudgetExceeded,
    TargetEvaluationError,
    TargetLawError,
    TargetUndefined,
    evaluate_target,
)


@dataclass(frozen=True)
class ToyLaw:
    coords: tuple[str, ...]
    support: tuple[tuple[Fraction, ...], ...]
    probs: tuple[Fraction, ...]


@pytest.fixture
def law():
    return ToyLaw(
        ("X", "Y"),
        ((Fraction(1), Fraction(2)), (Fraction(3), Fraction(5)),
         (Fraction(7), Fraction(11))),
        (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)),
    )


def const(value):
    return Node("const", value=Fraction(value))


def coord(name):
    return Node("coord", name=name)


def ref(name):
    return Node("ref", name=name)


def expectation(body, *over):
    return Node("expectation", args=(body,), over=over)


def program(body, definitions=()):
    return TargetProgram(version=1, definitions=tuple(definitions), body=body)


def test_mean_matches_handwritten_weighted_sum(law):
    target = program(expectation(coord("X"), "X"))
    oracle = Fraction(1, 2) * 1 + Fraction(1, 3) * 3 + Fraction(1, 6) * 7
    assert oracle == Fraction(8, 3)
    assert evaluate_target(target, law) == oracle


def test_polynomial_uses_all_support_weights(law):
    integrand = Node("add", args=(
        Node("pow", args=(coord("X"),), power=3),
        Node("mul", args=(const(2), coord("X"), coord("Y"))), const(-4),
    ))
    target = program(expectation(integrand, "X", "Y"))
    oracle = (
        Fraction(1, 2) * (1**3 + 2 * 1 * 2 - 4)
        + Fraction(1, 3) * (3**3 + 2 * 3 * 5 - 4)
        + Fraction(1, 6) * (7**3 + 2 * 7 * 11 - 4)
    )
    assert evaluate_target(target, law) == oracle
    # Uniformly averaging the three points is a detectable wrong control.
    wrong = Fraction((1 + 4 - 4) + (27 + 30 - 4) + (343 + 154 - 4), 3)
    assert oracle != wrong


def test_named_law_dependent_definition_is_recomputed_at_each_law(law):
    mean = expectation(coord("X"), "X")
    residual = Node("sub", args=(coord("X"), ref("mean")))
    target = program(
        Node("add", args=(
            Node("pow", args=(ref("mean"),), power=2),
            expectation(Node("pow", args=(residual,), power=2), "X"),
        )), (("mean", mean),),
    )
    changed = ToyLaw(law.coords, law.support, (Fraction(1, 6), Fraction(1, 3), Fraction(1, 2)))
    first_oracle = Fraction(1, 2) * 1 + Fraction(1, 3) * 9 + Fraction(1, 6) * 49
    second_oracle = Fraction(1, 6) * 1 + Fraction(1, 3) * 9 + Fraction(1, 2) * 49
    assert evaluate_target(target, law) == first_oracle == Fraction(35, 3)
    assert evaluate_target(target, changed) == second_oracle == Fraction(83, 3)
    assert evaluate_target(target, law) == first_oracle


def test_definition_coordinates_follow_each_current_scope(law):
    target = program(
        expectation(ref("product"), "X", "Y"),
        (("product", Node("mul", args=(coord("X"), coord("Y")))),),
    )
    assert evaluate_target(target, law) == (
        Fraction(1, 2) * 2 + Fraction(1, 3) * 15 + Fraction(1, 6) * 77
    )


def test_redrawing_only_x_holds_y_and_uses_unconditional_marginal(law):
    product = Node("mul", args=(coord("X"), coord("Y")))
    target = program(expectation(expectation(product, "X"), "X", "Y"))
    mean_x = Fraction(1, 2) * 1 + Fraction(1, 3) * 3 + Fraction(1, 6) * 7
    mean_y = Fraction(1, 2) * 2 + Fraction(1, 3) * 5 + Fraction(1, 6) * 11
    assert evaluate_target(target, law) == mean_x * mean_y == 12
    # Conditioning X on the held Y would instead recover the joint mean.
    wrong_conditional_value = Fraction(1, 2) * 2 + Fraction(1, 3) * 15 + Fraction(1, 6) * 77
    assert wrong_conditional_value != 12


def test_joint_redraw_preserves_joint_weights_and_coordinate_order(law):
    product = Node("mul", args=(coord("X"), coord("Y")))
    target = program(expectation(product, "Y", "X"))
    assert evaluate_target(target, law) == Fraction(113, 6)
    assert evaluate_target(target, law) != 12  # Product of separate marginals.


def test_nested_same_coordinate_binder_restores_outer_scope(law):
    target = program(expectation(Node("add", args=(
        coord("X"), expectation(coord("X"), "X"), coord("X"),
    )), "X"))
    assert evaluate_target(target, law) == 3 * Fraction(8, 3)


def test_wrong_denominator_is_detectable_against_exact_value(law):
    numerator = Node("add", args=(expectation(coord("X"), "X"), const(1)))
    denominator = Node("add", args=(expectation(coord("Y"), "Y"), const(2)))
    correct = program(Node("div", args=(numerator, denominator)))
    wrong_denominator = Node("add", args=(expectation(coord("X"), "X"), const(2)))
    wrong = program(Node("div", args=(numerator, wrong_denominator)))
    oracle = (Fraction(8, 3) + 1) / (Fraction(9, 2) + 2)
    assert evaluate_target(correct, law) == oracle == Fraction(22, 39)
    assert evaluate_target(wrong, law) == Fraction(11, 14) != oracle


@pytest.mark.parametrize("wrapper", ["cancel", "zero_product", "zero_power"])
def test_undefined_arithmetic_is_not_syntactically_suppressed(law, wrapper):
    undefined = Node("div", args=(const(1), const(0)))
    if wrapper == "cancel":
        body = Node("sub", args=(undefined, undefined))
    elif wrapper == "zero_product":
        body = Node("mul", args=(const(0), undefined))
    else:
        body = Node("pow", args=(undefined,), power=0)
    with pytest.raises(TargetUndefined, match="zero denominator"):
        evaluate_target(program(body), law)


def test_zero_mass_points_do_not_evaluate_undefined_integrand():
    law = ToyLaw(("X",), ((Fraction(0),), (Fraction(2),)), (Fraction(0), Fraction(1)))
    target = program(expectation(Node("div", args=(const(1), coord("X"))), "X"))
    assert evaluate_target(target, law) == Fraction(1, 2)
    positive_zero = ToyLaw(law.coords, law.support, (Fraction(1, 2), Fraction(1, 2)))
    with pytest.raises(TargetUndefined):
        evaluate_target(target, positive_zero)


def test_integer_negative_power_and_zero_base(law):
    assert evaluate_target(program(Node("pow", args=(const(3),), power=-2)), law) == Fraction(1, 9)
    with pytest.raises(TargetUndefined, match="zero base"):
        evaluate_target(program(Node("pow", args=(const(0),), power=-1)), law)


@pytest.mark.parametrize("override, message", [
    ({"coords": ("X", "X")}, "duplicate coordinate"),
    ({"support": ((1, 2), (1, 2), (7, 11))}, "duplicate support"),
    ({"support": ((1,), (3, 5), (7, 11))}, "wrong dimension"),
    ({"probs": (Fraction(-1, 2), Fraction(1), Fraction(1, 2))}, "negative"),
    ({"probs": (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2))}, "exactly 1"),
    ({"probs": (Fraction(1),)}, "different lengths"),
    ({"probs": (0.5, 0.25, 0.25)}, "exact integer or Fraction"),
    ({"support": ((True, 2), (3, 5), (7, 11))}, "exact integer or Fraction"),
])
def test_invalid_law_is_rejected_even_for_constant_target(law, override, message):
    fields = {"coords": law.coords, "support": law.support, "probs": law.probs}
    invalid = SimpleNamespace(**(fields | override))
    with pytest.raises(TargetLawError, match=message):
        evaluate_target(program(const(7)), invalid)


def test_undeclared_coordinate_and_scalar_scope_are_rejected(law):
    with pytest.raises(TargetError):
        evaluate_target(program(expectation(coord("Z"), "Z")), law)
    with pytest.raises(TargetError):
        evaluate_target(program(coord("X")), law)


def test_input_program_and_mutable_law_are_not_changed(law):
    raw = {
        "version": 1, "definitions": {},
        "body": {"op": "expectation", "over": ["X"], "law": "P",
                 "body": {"op": "coord", "name": "X"}},
    }
    original = deepcopy(raw)
    parsed = parse_program(raw)
    mutable = SimpleNamespace(
        coords=list(law.coords), support=[list(point) for point in law.support], probs=list(law.probs),
    )
    original_law = deepcopy(mutable)
    assert evaluate_target(parsed, mutable) == Fraction(8, 3)
    assert raw == original
    assert mutable == original_law
    assert parsed == parse_program(original)


def test_work_exhaustion_is_explicit_and_next_call_is_independent(law):
    target = program(expectation(coord("X"), "X"))
    with pytest.raises(TargetBudgetExceeded, match="work limit"):
        evaluate_target(target, law, max_steps=16)
    assert evaluate_target(target, law) == Fraction(8, 3)


def test_repeated_powers_are_bounded_before_large_integer_arithmetic(law):
    body = const(2)
    for _ in range(10):
        body = Node("pow", args=(body,), power=8)
    with pytest.raises(TargetBudgetExceeded, match="work limit"):
        evaluate_target(program(body), law)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_bad_work_limit_is_rejected(law, limit):
    with pytest.raises(TargetEvaluationError, match="positive integer"):
        evaluate_target(program(const(1)), law, max_steps=limit)


@pytest.mark.parametrize("op", ["conditional", "root"])
def test_unimplemented_extensions_are_refused(law, op):
    with pytest.raises(TargetError):
        evaluate_target(program(Node(op, args=(const(1),))), law)


def test_interpreter_source_has_no_candidate_or_derivation_dependency():
    import autoeif.target_eval as module

    source = ast.parse(inspect.getsource(module))
    imported = {
        node.module for node in ast.walk(source) if isinstance(node, ast.ImportFrom)
    }
    assert imported <= {"__future__", "collections.abc", "dataclasses", "fractions",
                        "typing", "target", "sympy"}
    # Polynomial isolation is an independent mathematical primitive, not a
    # candidate or compiler dependency. Imports stay explicit and auditable.
    assert all(alias.name == "sympy" for node in ast.walk(source)
               if isinstance(node, ast.Import) for alias in node.names)
    forbidden = {"eval_ir", "derive", "lower", "gateaux_diff", "refold", "sympify"}
    for node in ast.walk(source):
        if isinstance(node, ast.Call):
            called = node.func
            name = called.id if isinstance(called, ast.Name) else getattr(called, "attr", "")
            assert name not in forbidden


def test_candidate_interpreter_is_not_used(monkeypatch, law):
    import autoeif.numeric as numeric

    def forbidden(*args, **kwargs):
        raise AssertionError("candidate interpreter must not evaluate the target")

    monkeypatch.setattr(numeric, "eval_ir", forbidden)
    assert evaluate_target(program(expectation(coord("X"), "X")), law) == Fraction(8, 3)
