"""Independent selected-root values and certified outer arithmetic bounds.

Small mathematical primitives supply exact handwritten controls. Root isolation
is numerical evidence, not a proof of pathwise regularity or a Lean certificate.
"""

from dataclasses import dataclass
from fractions import Fraction

import pytest

from autoeif import target_eval as evaluator
from autoeif.target import FixedLaw, Node, TargetProgram
from autoeif.target_eval import TargetBudgetExceeded, TargetEvaluationError, TargetUndefined


@dataclass(frozen=True)
class ToyLaw:
    coords: tuple[str, ...]
    support: tuple[tuple[Fraction, ...], ...]
    probs: tuple[Fraction, ...]


@pytest.fixture
def law():
    return ToyLaw(("Y",), ((Fraction(0),), (Fraction(4),)),
                  (Fraction(1, 4), Fraction(3, 4)))


@pytest.fixture
def two():
    return ToyLaw(("Y",), ((Fraction(2),),), (Fraction(1),))


def const(value):
    return Node("const", value=Fraction(value))


def coord(name="Y"):
    return Node("coord", name=name)


def parameter(name="theta"):
    return Node("parameter", name=name)


def ref(name):
    return Node("ref", name=name)


def expectation(body, *over, law="P"):
    return Node("expectation", args=(body,), over=over or ("Y",), law=law)


def subtract(left, right):
    return Node("sub", args=(left, right))


def power(body, exponent):
    return Node("pow", args=(body,), power=exponent)


def root(equation=None, name="theta", bracket=(-10, 10)):
    if equation is None:
        equation = subtract(expectation(coord()), parameter(name))
    return Node("root", args=(equation,), name=name,
                bracket=tuple(Fraction(value) for value in bracket))


def program(body, definitions=(), laws=()):
    return TargetProgram(1, tuple(definitions), body, tuple(laws))


def square_root(bracket=(1, 2), name="theta"):
    return root(subtract(power(parameter(name), 2), expectation(coord())),
                name=name, bracket=bracket)


def root_map(result):
    assert isinstance(result.roots, tuple)
    return {item.name: item for item in result.roots}


def assert_interval(result):
    assert isinstance(result.value, Fraction)
    assert isinstance(result.interval, tuple) and len(result.interval) == 2
    lo, hi = result.interval
    assert isinstance(lo, Fraction) and isinstance(hi, Fraction)
    assert lo <= result.value <= hi
    assert type(result.exact_arithmetic) is bool


def test_arithmetic_result_is_exact_and_wrapper_is_unchanged(law):
    target = program(expectation(coord()))
    result = evaluator.evaluate_target_result(target, law)
    assert_interval(result)
    assert result.value == 3
    assert result.interval == (Fraction(3), Fraction(3))
    assert result.exact_arithmetic and result.roots == ()
    assert result.law_scalars == {}
    assert evaluator.evaluate_target(target, law) == Fraction(3)


def test_mean_root_and_scalar_map_recompute_at_each_law_not_a_wrong_cached_law(law):
    target = program(root())
    changed = ToyLaw(law.coords, law.support, (Fraction(3, 4), Fraction(1, 4)))
    first = evaluator.evaluate_target_result(target, law)
    second = evaluator.evaluate_target_result(target, changed)
    again = evaluator.evaluate_target_result(target, law)
    assert first.value == again.value == Fraction(3)
    assert second.value == Fraction(1)
    assert first.law_scalars == again.law_scalars == {"theta": Fraction(3)}
    assert second.law_scalars == {"theta": Fraction(1)}
    assert first.value != second.value  # Detects a frozen P-dependent root.
    for result in (first, second, again):
        assert_interval(result)
        selected = root_map(result)["theta"]
        assert selected.value == result.value
        assert selected.interval == result.interval == (result.value, result.value)
        assert selected.exact_arithmetic and result.exact_arithmetic


def test_scalar_maps_are_fresh_and_result_metadata_is_immutable(law):
    result = evaluator.evaluate_target_result(program(root()), law)
    supplied = result.law_scalars
    supplied["theta"] = Fraction(999)
    supplied["unrelated"] = Fraction(0)
    assert result.law_scalars == {"theta": Fraction(3)}
    with pytest.raises(AttributeError):
        result.value = Fraction(999)
    with pytest.raises(AttributeError):
        result.roots[0].interval = (Fraction(0), Fraction(1))


@pytest.mark.parametrize("bracket,oracle", [((1, 3), Fraction(2)), ((-3, -1), Fraction(-2))])
def test_nonlinear_rational_root_is_exact_not_labeled_irrational(law, bracket, oracle):
    equation = subtract(power(parameter(), 2), const(4))
    target = program(root(equation, bracket=bracket))
    result = evaluator.evaluate_target_result(target, law)
    assert result.value == oracle
    assert result.interval == (oracle, oracle)
    assert result.exact_arithmetic and root_map(result)["theta"].exact_arithmetic
    assert evaluator.evaluate_target(target, law) == oracle


def test_irrational_root_has_exact_certified_endpoints_and_explicit_inexactness(two):
    width = Fraction(1, 2**40)
    target = program(square_root())
    result = evaluator.evaluate_target_result(target, two, root_width=width)
    assert_interval(result)
    lo, hi = result.interval
    assert 1 < lo < hi < 2
    assert lo**2 < 2 < hi**2
    assert hi - lo <= width
    assert result.value == (lo + hi) / 2
    assert not result.exact_arithmetic
    selected = root_map(result)["theta"]
    assert selected.value == result.value and selected.interval == result.interval
    assert not selected.exact_arithmetic
    with pytest.raises(TargetEvaluationError, match="evaluate_target_result|inexact|irrational"):
        evaluator.evaluate_target(target, two)


def test_root_squared_carries_target_interval_not_a_false_exact_claim(two):
    target = program(power(square_root(), 2))
    result = evaluator.evaluate_target_result(target, two)
    assert_interval(result)
    selected = root_map(result)["theta"]
    lo, hi = selected.interval
    assert result.interval == (lo**2, hi**2)
    assert result.interval[0] < Fraction(2) < result.interval[1]
    assert result.value == selected.value**2
    assert result.value != 2  # A rational midpoint is not sqrt(2).
    assert not result.exact_arithmetic


def test_result_exactness_and_values_do_not_leak_from_another_law(two):
    four = ToyLaw(("Y",), ((Fraction(4),),), (Fraction(1),))
    target = program(square_root(bracket=(1, 3)))
    first = evaluator.evaluate_target_result(target, two)
    exact = evaluator.evaluate_target_result(target, four)
    again = evaluator.evaluate_target_result(target, two)
    assert not first.exact_arithmetic and not again.exact_arithmetic
    assert exact.exact_arithmetic and exact.value == Fraction(2)
    assert exact.interval == (Fraction(2), Fraction(2))
    assert first.value == again.value != exact.value


def test_large_outer_coefficient_amplifies_the_reported_root_interval(two):
    scale = Fraction(10**40)
    target = program(Node("mul", args=(const(scale), square_root())))
    result = evaluator.evaluate_target_result(target, two, root_width=Fraction(1, 1000))
    assert_interval(result)
    selected = root_map(result)["theta"]
    lo, hi = selected.interval
    assert result.interval == (scale * lo, scale * hi)
    assert result.interval[1] - result.interval[0] == scale * (hi - lo)
    assert result.interval[1] - result.interval[0] > hi - lo > 0
    assert result.value == scale * selected.value
    assert not result.exact_arithmetic


@pytest.mark.parametrize("exponent", [-2, -1, 2, 3])
def test_negative_root_outer_powers_have_certified_bounds(two, exponent):
    target = program(power(square_root(bracket=(-2, -1)), exponent))
    result = evaluator.evaluate_target_result(target, two)
    assert_interval(result)
    selected = root_map(result)["theta"]
    lo, hi = selected.interval
    endpoints = (lo**exponent, hi**exponent)
    assert result.interval == (min(endpoints), max(endpoints))
    assert result.value == selected.value**exponent
    assert not result.exact_arithmetic


def test_safe_outer_division_propagates_reciprocal_bounds(two):
    target = program(Node("div", args=(const(1), square_root())))
    result = evaluator.evaluate_target_result(target, two)
    selected = root_map(result)["theta"]
    lo, hi = selected.interval
    assert result.interval == (1 / hi, 1 / lo)
    assert result.value == 1 / selected.value
    assert not result.exact_arithmetic


def test_interval_containing_zero_is_precision_failure_not_domain_skip(two):
    selected = evaluator.evaluate_target_result(program(square_root()), two,
                                                root_width=Fraction(1, 100))
    rational_inside = selected.value
    denominator = subtract(square_root(), const(rational_inside))
    target = program(Node("div", args=(const(1), denominator)))
    with pytest.raises(evaluator.TargetPrecisionInsufficient, match="interval|precision|zero") as caught:
        evaluator.evaluate_target_result(target, two, root_width=Fraction(1, 100))
    assert isinstance(caught.value, TargetEvaluationError)
    assert not isinstance(caught.value, ZeroDivisionError)
    # The true denominator cannot be zero: its root is irrational whereas the
    # chosen offset is rational. Finer isolation separates them.
    refined = evaluator.evaluate_target_result(target, two, root_width=Fraction(1, 2**128))
    assert_interval(refined)
    assert not refined.exact_arithmetic


def test_outer_exact_zero_denominator_is_still_target_undefined(law):
    denominator = subtract(root(), const(3))
    target = program(Node("div", args=(const(1), denominator)))
    with pytest.raises(TargetUndefined, match="zero"):
        evaluator.evaluate_target_result(target, law)


def test_two_roots_compose_and_reused_definition_has_one_live_binder(law):
    second = root(subtract(expectation(power(coord(), 2)), parameter("eta")),
                  name="eta", bracket=(0, 20))
    definitions = (("location", root()), ("second", second))
    target = program(Node("add", args=(ref("location"), ref("location"), ref("second"))), definitions)
    result = evaluator.evaluate_target_result(target, law)
    assert result.value == Fraction(3 + 3 + 12)
    assert result.interval == (Fraction(18), Fraction(18))
    assert result.law_scalars == {"theta": Fraction(3), "eta": Fraction(12)}
    assert len(result.roots) == 2 and result.exact_arithmetic


def test_unused_root_is_not_forced_or_added_to_live_scalar_map(law):
    no_real_root = root(Node("add", args=(power(parameter("eta"), 2), const(1))), name="eta")
    target = program(root(), (("unused", no_real_root),))
    result = evaluator.evaluate_target_result(target, law)
    assert result.value == 3
    assert result.law_scalars == {"theta": Fraction(3)}
    assert set(root_map(result)) == {"theta"}


def test_parameter_survives_conditional_complete_row_redraw_and_ref_templates():
    law = ToyLaw(("X", "Y"), ((Fraction(0), Fraction(1)), (Fraction(0), Fraction(3)),
                               (Fraction(1), Fraction(5))),
                 (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)))
    template = Node("conditional_expectation", args=(subtract(coord(), parameter()),), given=("X",))
    equation = expectation(ref("regression"), "X")
    target = program(root(equation, bracket=(0, 8)), (("regression", template),))
    result = evaluator.evaluate_target_result(target, law)
    assert result.value == Fraction(1, 2) * 2 + Fraction(1, 2) * 5 == Fraction(7, 2)
    assert result.law_scalars == {"theta": Fraction(7, 2)}
    assert result.exact_arithmetic


def test_parameter_dependent_conditional_coefficients_are_polynomial_not_frozen():
    law = ToyLaw(("X", "Y"), ((Fraction(0), Fraction(1)), (Fraction(0), Fraction(3)),
                               (Fraction(1), Fraction(5))),
                 (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)))
    body = Node("mul", args=(coord(), power(parameter(), 2)))
    conditional = Node("conditional_expectation", args=(body,), given=("X",))
    equation = subtract(expectation(conditional, "X"), const(1))
    result = evaluator.evaluate_target_result(program(root(equation, bracket=(0, 1))), law)
    lo, hi = result.interval
    assert Fraction(7, 2) * lo**2 < 1 < Fraction(7, 2) * hi**2
    assert not result.exact_arithmetic


@pytest.mark.parametrize("coefficient", [
    Node("div", args=(const(1), expectation(coord()))),
    power(expectation(coord()), -1),
])
def test_parameter_independent_division_and_negative_power_coefficients_are_exact(law, coefficient):
    equation = subtract(Node("mul", args=(parameter(), coefficient)), const(1))
    result = evaluator.evaluate_target_result(program(root(equation)), law)
    assert result.value == Fraction(3)
    assert result.interval == (Fraction(3), Fraction(3)) and result.exact_arithmetic


def test_degree_eight_equation_expands_reference_products_independently(law):
    definitions = (("quartic", power(parameter(), 4)),)
    equation = subtract(Node("mul", args=(ref("quartic"), ref("quartic"))), const(256))
    result = evaluator.evaluate_target_result(program(root(equation, bracket=(1, 3)), definitions), law)
    assert result.value == Fraction(2)
    assert result.interval == (Fraction(2), Fraction(2)) and result.exact_arithmetic


def test_fixed_averaging_law_does_not_freeze_current_p_conditional_root_coefficient():
    law = ToyLaw(("X", "Y"), ((Fraction(0), Fraction(1)), (Fraction(0), Fraction(3)),
                               (Fraction(1), Fraction(5))),
                 (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)))
    changed = ToyLaw(law.coords, law.support, (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)))
    fixed = FixedLaw("Q", ("X",), ((Fraction(0),), (Fraction(1),)),
                     (Fraction(1, 4), Fraction(3, 4)))
    conditional = Node("conditional_expectation", args=(coord(),), given=("X",))
    coefficient = expectation(conditional, "X", law="Q")
    target = program(root(subtract(coefficient, parameter()), bracket=(0, 8)), laws=(fixed,))
    first = evaluator.evaluate_target_result(target, law)
    second = evaluator.evaluate_target_result(target, changed)
    assert first.value == Fraction(1, 4) * 2 + Fraction(3, 4) * 5 == Fraction(17, 4)
    assert second.value == Fraction(1, 4) * Fraction(5, 3) + Fraction(3, 4) * 5 == Fraction(25, 6)
    assert first.value != second.value
    assert first.value != Fraction(7, 2)  # Detects accidentally averaging under P.


@pytest.mark.parametrize("equation,bracket,diagnostic", [
    (Node("add", args=(power(parameter(), 2), const(1))), (-2, 2), "root|interior"),
    (subtract(power(parameter(), 2), const(1)), (-2, 2), "root|unique"),
    (power(parameter(), 2), (-1, 1), "repeated|simple|Jacobian|regular"),
    (subtract(parameter(), const(2)), (0, 2), "root|interior|boundary"),
])
def test_no_multiple_repeated_and_boundary_only_roots_are_domain_failures(law, equation, bracket, diagnostic):
    with pytest.raises(TargetUndefined, match=diagnostic):
        evaluator.evaluate_target_result(program(root(equation, bracket=bracket)), law)


def test_open_bracket_selects_interior_root_despite_unrelated_endpoint_root(law):
    equation = Node("mul", args=(parameter(), subtract(parameter(), const(1))))
    target = program(root(equation, bracket=(0, 2)))
    result = evaluator.evaluate_target_result(target, law)
    assert result.value == 1 and result.interval == (Fraction(1), Fraction(1))
    assert result.exact_arithmetic


@pytest.mark.parametrize("subtract_coefficient", [False, True])
def test_law_cancellation_to_constant_or_zero_equation_is_unidentified(subtract_coefficient):
    law = ToyLaw(("Y",), ((Fraction(-1),), (Fraction(1),)),
                 (Fraction(1, 2), Fraction(1, 2)))
    coefficient = expectation(coord())
    product = Node("mul", args=(coefficient, parameter()))
    equation = subtract(product, coefficient if subtract_coefficient else const(1))
    with pytest.raises(TargetUndefined, match="depend|identified|constant|zero|root"):
        evaluator.evaluate_target_result(program(root(equation)), law)


@pytest.mark.parametrize("wrapper", ["zero_product", "zero_power", "cancel"])
def test_invalid_root_is_not_suppressed_by_outer_algebra(law, wrapper):
    invalid = root(Node("add", args=(power(parameter(), 2), const(1))))
    definitions = (("invalid", invalid),)
    if wrapper == "zero_product":
        body = Node("mul", args=(const(0), ref("invalid")))
    elif wrapper == "zero_power":
        body = power(ref("invalid"), 0)
    else:
        body = subtract(ref("invalid"), ref("invalid"))
    with pytest.raises(TargetUndefined):
        evaluator.evaluate_target_result(program(body, definitions), law)


def test_independent_root_reference_does_not_use_compiler_or_candidate(monkeypatch, law):
    import autoeif.numeric as numeric
    import autoeif.target_lower as compiler

    def forbidden(*args, **kwargs):
        raise AssertionError("target root must be evaluated from its declared AST")

    monkeypatch.setattr(numeric, "eval_ir", forbidden)
    monkeypatch.setattr(numeric, "_estimating_equation_evaluator", forbidden)
    monkeypatch.setattr(compiler, "lower_target", forbidden)
    assert evaluator.evaluate_target_result(program(root()), law).value == Fraction(3)


def test_root_work_exhaustion_is_not_a_value_and_does_not_poison_later_calls(two):
    target = program(square_root())
    with pytest.raises(TargetBudgetExceeded, match="work|limit|budget"):
        evaluator.evaluate_target_result(target, two, max_steps=1)
    assert not evaluator.evaluate_target_result(target, two).exact_arithmetic


@pytest.mark.parametrize("width", [Fraction(0), Fraction(-1), True, 0.1, "1/100"])
def test_root_width_must_be_positive_exact_and_bounded(two, width):
    with pytest.raises(TargetEvaluationError, match="width|precision|exact|positive"):
        evaluator.evaluate_target_result(program(square_root()), two, root_width=width)

