"""Independent finite-law target evaluation with certified algebraic bounds.

This interpreter consumes the target syntax, never a derived candidate or its
IR. An expectation redraws only its listed coordinates from the joint marginal
of its selected P or declared fixed law; any other coordinates remain held in
the enclosing evaluation scope. A conditional expectation binds rows of P matching the
current conditioning coordinates, with exact normalization by their cell mass.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol

import sympy as sp

from .target import Node, TargetError, TargetProgram, validate_program


class FiniteLaw(Protocol):
    """Read-only interface accepted without importing the candidate evaluator."""

    @property
    def coords(self) -> Sequence[str]: ...

    @property
    def support(self) -> Sequence[Sequence[Fraction | int]]: ...

    @property
    def probs(self) -> Sequence[Fraction | int]: ...


class TargetEvaluationError(TargetError):
    """The declared target could not be evaluated, with a concrete reason."""


class TargetLawError(TargetEvaluationError):
    """The supplied object is not an exact finite probability law."""


class TargetBudgetExceeded(TargetEvaluationError):
    """Evaluation was not completed within its work limit."""


class TargetUndefined(ZeroDivisionError):
    """Target arithmetic, a conditioning cell, or root selection is undefined."""


class TargetPrecisionInsufficient(TargetEvaluationError):
    """Certified bounds do not permit an arithmetic operation at this precision."""


class RootSelectionUndefined(TargetUndefined, TargetEvaluationError):
    """A declared root bracket does not select exactly one simple interior root.

    OUTPUT_GATE (root uniqueness). At the current law the open bracket of a
    ``root t in (a, b)`` contains no root, several distinct roots (an exact
    Sturm count over QQ, ``Poly.count_roots``), only boundary roots, or the
    equation is constant in ``t``. The program then defines NO value at this
    law, and that is
    reported, never a silently chosen root. It is both a
    :class:`TargetUndefined` -- so every "Ψ is undefined at this law" path
    (a ``ZeroDivisionError`` skip of the law) treats it like any other undefined value --
    and a :class:`~autoeif.target.TargetError`, so callers that only know the
    target-error hierarchy can still recognise it.

    Not a regularity proof in the other direction: a bracket holding exactly one
    simple root defines the program's value at that law even if a user meant a
    different root outside the bracket; the bracket is part of the declared target.
    """


def _method_failure(message: str) -> TargetUndefined:
    """A :class:`TargetUndefined` for a selector-METHOD failure (a repeated root).

    The bracket holds exactly one distinct root, so the program does define a
    value; only the simple-root (nonzero Jacobian) method is inapplicable. The
    flag lets callers keep this apart from a target that is undefined at the law.
    """
    exc = TargetUndefined(message)
    exc.selector_method_failure = True  # type: ignore[attr-defined]
    return exc


#: OUTPUT_GATE (root definedness after budget exhaustion). When the full target
#: evaluation runs out of work, the declared roots it had not yet reached are
#: still checked for definedness alone -- their polynomial coefficients and the
#: exact interior-root count -- with this multiple of the evaluation's own work
#: limit. A root that is undefined there makes the target undefined at the law
#: (:class:`RootSelectionUndefined`); a probe that also runs out of work leaves
#: the original :class:`TargetBudgetExceeded` untouched, so an EXPENSIVE target
#: is never reported as an undefined one.
ROOT_PROBE_WORK_FACTOR = 10


@dataclass(frozen=True)
class RootValue:
    """A selected root under this call's current P, not a regularity proof."""

    name: str
    value: Fraction
    interval: tuple[Fraction, Fraction]
    exact_arithmetic: bool


@dataclass(frozen=True)
class TargetEvaluation:
    """Target value and a certified enclosure, with live root metadata."""

    value: Fraction
    interval: tuple[Fraction, Fraction]
    roots: tuple[RootValue, ...]
    exact_arithmetic: bool

    @property
    def law_scalars(self) -> dict[str, Fraction]:
        """Fresh midpoint/exact values for this evaluation's reachable binders."""
        return {root.name: root.value for root in self.roots}


@dataclass(frozen=True)
class MatrixTargetEvaluation:
    """A fixed-shape target value, in explicit row-major order.

    Entries and intervals are computed from the original target syntax, not
    from the symbolic compiler's component expansion or candidate functions.
    This is target evaluation, not derivative or efficiency verification.
    """

    shape: tuple[int, int]
    values: tuple[Fraction, ...]
    intervals: tuple[tuple[Fraction, Fraction], ...]
    roots: tuple[RootValue, ...]
    exact_arithmetic: bool

    @property
    def law_scalars(self) -> dict[str, Fraction]:
        return {root.name: root.value for root in self.roots}


@dataclass(frozen=True)
class _Value:
    value: Fraction
    interval: tuple[Fraction, Fraction]
    exact: bool = True


@dataclass(frozen=True)
class _MatrixValue:
    shape: tuple[int, int]
    entries: tuple[_Value, ...]


_EvaluatedValue = _Value | _MatrixValue


def _scalar(value: Fraction) -> _Value:
    return _Value(value, (value, value))


def _bits(values: Sequence[Fraction]) -> int:
    return sum(value.numerator.bit_length() + value.denominator.bit_length()
               for value in values)


def _value_bits(value: _EvaluatedValue) -> int:
    if isinstance(value, _MatrixValue):
        return sum(_value_bits(entry) for entry in value.entries)
    return _bits((value.value,) if value.exact else (value.value, *value.interval))


def _require_scalar(value: _EvaluatedValue) -> _Value:
    if isinstance(value, _MatrixValue):
        raise TargetEvaluationError("this target operation requires a scalar, not a matrix")
    return value


def _require_matrix(value: _EvaluatedValue) -> _MatrixValue:
    if not isinstance(value, _MatrixValue):
        raise TargetEvaluationError("this target operation requires an explicit matrix shape")
    return value


def _add_values(left: _EvaluatedValue, right: _EvaluatedValue) -> _EvaluatedValue:
    # Internal zero is the identity of a finite integral/sum, NOT a public
    # broadcasting rule. Target shape validation rejects scalar+matrix input.
    if isinstance(left, _Value) and isinstance(right, _MatrixValue):
        if left.exact and left.value == 0:
            return right
        raise TargetEvaluationError("cannot add a scalar to a matrix")
    if isinstance(left, _MatrixValue):
        if not isinstance(right, _MatrixValue) or left.shape != right.shape:
            raise TargetEvaluationError("matrix addition requires equal shapes")
        return _MatrixValue(left.shape, tuple(
            _add(a, b) for a, b in zip(left.entries, right.entries)))
    return _add(left, _require_scalar(right))


def _subtract_values(left: _EvaluatedValue, right: _EvaluatedValue) -> _EvaluatedValue:
    if isinstance(left, _MatrixValue):
        if not isinstance(right, _MatrixValue) or left.shape != right.shape:
            raise TargetEvaluationError("matrix subtraction requires equal shapes")
        return _MatrixValue(left.shape, tuple(
            _subtract(a, b) for a, b in zip(left.entries, right.entries)))
    return _subtract(left, _require_scalar(right))


def _weighted_value(weight: _Value, value: _EvaluatedValue) -> _EvaluatedValue:
    """Measure weighting is linear; this does not enable AST broadcasting."""
    if isinstance(value, _MatrixValue):
        return _MatrixValue(value.shape, tuple(_multiply(weight, entry) for entry in value.entries))
    return _multiply(weight, value)


def _normalised_value(value: _EvaluatedValue, mass: _Value) -> _EvaluatedValue:
    if isinstance(value, _MatrixValue):
        return _MatrixValue(value.shape, tuple(_divide(entry, mass) for entry in value.entries))
    return _divide(value, mass)


def _add(left: _Value, right: _Value) -> _Value:
    return _Value(left.value + right.value,
                  (left.interval[0] + right.interval[0], left.interval[1] + right.interval[1]),
                  left.exact and right.exact)


def _subtract(left: _Value, right: _Value) -> _Value:
    return _Value(left.value - right.value,
                  (left.interval[0] - right.interval[1], left.interval[1] - right.interval[0]),
                  left.exact and right.exact)


def _multiply(left: _Value, right: _Value) -> _Value:
    endpoints = tuple(a * b for a in left.interval for b in right.interval)
    return _Value(left.value * right.value, (min(endpoints), max(endpoints)),
                  left.exact and right.exact)


def _require_nonzero(value: _Value, description: str) -> None:
    lo, hi = value.interval
    if lo == hi == 0:
        raise TargetUndefined(f"target arithmetic has a zero {description}")
    if lo <= 0 <= hi:
        raise TargetPrecisionInsufficient(
            f"target {description} interval contains zero; increase root precision "
            "before evaluating this operation"
        )


def _divide(left: _Value, right: _Value) -> _Value:
    _require_nonzero(right, "denominator")
    lo, hi = right.interval
    return _multiply(left, _Value(1 / right.value, (1 / hi, 1 / lo), right.exact))


def _power(value: _Value, exponent: int) -> _Value:
    if exponent < 0:
        _require_nonzero(value, "base")
    lo, hi = value.interval
    endpoints = (lo ** exponent, hi ** exponent)
    lower = min(endpoints)
    if exponent > 0 and exponent % 2 == 0 and lo <= 0 <= hi:
        lower = Fraction(0)
    return _Value(value.value ** exponent, (lower, max(endpoints)), value.exact)


class _Budget:
    def __init__(self, limit: int):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise TargetEvaluationError("max_steps must be a positive integer")
        self.limit = limit
        self.used = 0

    def spend(self, amount: int = 1) -> None:
        self.used += amount
        if self.used > self.limit:
            raise TargetBudgetExceeded(
                f"target evaluation work limit exceeded ({self.limit} steps); "
                "no target value was computed"
            )


def _linear_solve(left: _MatrixValue, right: _MatrixValue, budget: _Budget) -> _MatrixValue:
    """Exact row-pivoted elimination on independently evaluated operands.

    This is numerical target evaluation, not symbolic lowering. No leading
    principal minor is assumed nonzero, and no floating tolerance decides
    singularity. Inexact operands require a separate enclosure algorithm.
    """
    rows, cols = left.shape
    right_rows, outputs = right.shape
    if rows != cols or rows != right_rows:
        raise TargetEvaluationError("linear_solve requires square A and matching RHS rows")
    if any(not entry.exact or entry.interval[0] != entry.interval[1]
           for entry in (*left.entries, *right.entries)):
        raise TargetPrecisionInsufficient("linear_solve requires exact operands; inexact enclosures are unsupported")
    width = rows + outputs
    augmented = [list(left.entries[row * rows:(row + 1) * rows])
                 + list(right.entries[row * outputs:(row + 1) * outputs])
                 for row in range(rows)]
    for col in range(rows):
        pivot_row = None
        for row in range(col, rows):
            budget.spend(_value_bits(augmented[row][col]))
            if augmented[row][col].value != 0:
                pivot_row = row
                break
        if pivot_row is None:
            raise TargetUndefined("linear_solve coefficient matrix is singular under the current law/scope")
        augmented[col], augmented[pivot_row] = augmented[pivot_row], augmented[col]
        pivot = augmented[col][col]
        for index in range(col, width):
            value = augmented[col][index]
            budget.spend(_value_bits(value) + _value_bits(pivot))
            augmented[col][index] = _divide(value, pivot)
        for row in range(rows):
            if row == col:
                continue
            factor = augmented[row][col]
            budget.spend(_value_bits(factor))
            if factor.value == 0:
                continue
            for index in range(col, width):
                value, pivot_value = augmented[row][index], augmented[col][index]
                budget.spend(_value_bits(value) + _value_bits(factor) + _value_bits(pivot_value))
                augmented[row][index] = _subtract(value, _multiply(factor, pivot_value))
    return _MatrixValue((rows, outputs), tuple(
        augmented[row][rows + col] for row in range(rows) for col in range(outputs)))


_Polynomial = tuple[Fraction, ...]  # Ascending powers, trimmed after arithmetic.


def _trim(coefficients: Sequence[Fraction]) -> _Polynomial:
    result = list(coefficients)
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    if len(result) > 9:
        raise TargetEvaluationError("root equation exceeds polynomial degree limit of 8")
    return tuple(result)


def _poly_add(left: _Polynomial, right: _Polynomial, budget: _Budget) -> _Polynomial:
    budget.spend(_bits((*left, *right)) + max(len(left), len(right)))
    return _trim(tuple((left[i] if i < len(left) else Fraction(0))
                       + (right[i] if i < len(right) else Fraction(0))
                       for i in range(max(len(left), len(right)))))


def _poly_scale(value: _Polynomial, scale: Fraction, budget: _Budget) -> _Polynomial:
    budget.spend(_bits((*value, scale)) * len(value))
    return _trim(tuple(coefficient * scale for coefficient in value))


def _poly_multiply(left: _Polynomial, right: _Polynomial, budget: _Budget) -> _Polynomial:
    budget.spend((_bits((*left, *right)) + 1) * len(left) * len(right))
    result = [Fraction(0)] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i + j] += a * b
    return _trim(result)


def _poly_power(value: _Polynomial, exponent: int, budget: _Budget) -> _Polynomial:
    budget.spend(_bits(value) * max(1, abs(exponent)))
    if len(value) == 1:
        if value[0] == 0 and exponent < 0:
            raise TargetUndefined("target negative power has a zero base")
        return (value[0] ** exponent,)
    if exponent < 0:
        raise TargetEvaluationError("parameter-dependent negative power is not polynomial")
    result: _Polynomial = (Fraction(1),)
    factor = value
    remaining = exponent
    while remaining:
        if remaining % 2:
            result = _poly_multiply(result, factor, budget)
        remaining //= 2
        if remaining:
            factor = _poly_multiply(factor, factor, budget)
    return result


def _exact(value: object, description: str, budget: _Budget) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TargetLawError(f"{description} must be an exact integer or Fraction")
    budget.spend(value.numerator.bit_length() + value.denominator.bit_length())
    return Fraction(value)


def _snapshot_law(
    law: FiniteLaw, budget: _Budget,
) -> tuple[tuple[str, ...], tuple[tuple[Fraction, ...], ...], tuple[Fraction, ...]]:
    """Validate and copy the input; never normalize or repair a malformed law."""
    try:
        raw_coords, raw_support, raw_probs = law.coords, law.support, law.probs
    except AttributeError as exc:
        raise TargetLawError("finite law requires coords, support, and probs") from exc
    if any(
        isinstance(part, (str, bytes)) or not isinstance(part, Sequence)
        for part in (raw_coords, raw_support, raw_probs)
    ):
        raise TargetLawError("finite law coords, support, and probs must be sequences")
    budget.spend(len(raw_coords) + len(raw_support) + len(raw_probs))
    coords = tuple(raw_coords)
    if any(not isinstance(name, str) or not name for name in coords):
        raise TargetLawError("law coordinates must be nonempty strings")
    if len(set(coords)) != len(coords):
        raise TargetLawError("law has duplicate coordinate names")
    if len(raw_support) != len(raw_probs):
        raise TargetLawError("law support and probabilities have different lengths")
    points = []
    for index, point in enumerate(raw_support):
        if isinstance(point, (str, bytes)) or not isinstance(point, Sequence):
            raise TargetLawError(f"law support point {index} must be a sequence")
        if len(point) != len(coords):
            raise TargetLawError(f"law support point {index} has wrong dimension")
        budget.spend(len(point))
        points.append(tuple(_exact(value, "support coordinate", budget) for value in point))
    support = tuple(points)
    if len(set(support)) != len(support):
        raise TargetLawError("law has duplicate support points")
    probs = tuple(_exact(value, "probability", budget) for value in raw_probs)
    if any(prob < 0 for prob in probs):
        raise TargetLawError("law has negative probabilities")
    if sum(probs, Fraction(0)) != 1:
        raise TargetLawError("law probabilities must sum to exactly 1")
    return coords, support, probs


def _reachable_roots(program: TargetProgram) -> tuple[Node, ...]:
    """Root nodes reached from the body through ``ref``, in first-visit order.

    Lowering and evaluation execute only the body and the definitions it reaches,
    so an unreferenced declaration never decides definedness at a law.
    """
    definitions = dict(program.definitions)
    seen: set[str] = set()
    roots: dict[str, Node] = {}
    stack = [program.body]
    while stack:
        node = stack.pop()
        if node.op == "ref":
            if node.name not in seen:
                seen.add(node.name)
                stack.append(definitions[node.name])
            continue
        if node.op == "root":
            roots.setdefault(node.name, node)
        stack.extend(reversed(node.args))
    return tuple(roots.values())


def _evaluate_target_result(
    program: TargetProgram, law: FiniteLaw, *, max_steps: int = 1_000_000,
    root_width: Fraction = Fraction(1, 2**128), probe_roots: bool = True,
) -> TargetEvaluation | MatrixTargetEvaluation:
    """Evaluate target syntax under current P with exact sums and enclosures.

    Named definitions are expressions evaluated at the current law and scope,
    rather than frozen nuisance values. No cache survives this call. Undefined
    arithmetic is evaluated even in branches algebraically multiplied by zero
    or cancelled; it raises :class:`TargetUndefined`. Zero-probability support
    points are omitted from each sum before evaluating the integrand.

    Conditional expectations evaluate their bodies in complete law-row scopes,
    selected by the current values of their explicit ``given`` coordinates.
    A conditioning cell of probability zero raises :class:`TargetUndefined`.
    A named fixed finite law selects only the marginal redraw at its expectation;
    every nested P expectation and conditional still uses the current P. Event
    conditioning and undeclared laws are unsupported. A scalar polynomial root
    must be unique, simple and strictly inside its declared open bracket.
    Rational roots are exact, including nonlinear ones; an irrational root is
    enclosed to ``root_width`` and its rational midpoint supplies ``value``.
    Bounds propagate through all outer arithmetic and expectations, so the
    target interval can be wider than any individual root interval. Exactness
    is conservative, even if later algebra could cancel an irrational root.
    Work includes law entries, node visits, redraw scans and arithmetic operand
    bit lengths (scaled by power before exponentiation). Work exhaustion raises
    :class:`TargetBudgetExceeded`, never a pass verdict.

    A root bracket that does not select exactly one simple interior root raises
    :class:`RootSelectionUndefined` (a :class:`TargetUndefined`). When work runs
    out first, ``probe_roots`` (default) checks the reachable roots not yet
    certified for definedness alone, on ``ROOT_PROBE_WORK_FACTOR`` times the
    work limit, and reports an undefined one instead of the budget error. An
    expensive target stays :class:`TargetBudgetExceeded`; only a definedness
    failure the full evaluation would itself have hit changes the outcome.
    """
    budget = _Budget(max_steps)
    if (isinstance(root_width, bool) or not isinstance(root_width, (int, Fraction))
            or root_width <= 0):
        raise TargetEvaluationError("root_width must be a positive exact integer or Fraction")
    root_width = Fraction(root_width)
    coords, support, probs = _snapshot_law(law, budget)
    validate_program(program, coords)
    definitions = dict(program.definitions)
    positions = {name: index for index, name in enumerate(coords)}
    averaging_laws = {"P": (positions, support, probs)}
    for fixed in program.laws:
        fixed_coords, fixed_support, fixed_probs = _snapshot_law(fixed, budget)
        fixed_positions = {name: index for index, name in enumerate(fixed_coords)}
        averaging_laws[fixed.name] = (fixed_positions, fixed_support, fixed_probs)

    live_roots: dict[str, RootValue] = {}

    def polynomial(node: Node, scope: dict[str, Fraction], binder: str) -> _Polynomial:
        """Independent coefficient interpreter, not symbolic differentiation.

        The lexical binder is separate from observation scopes: a conditional
        complete-row redraw cannot discard its polynomial parameter binding.
        """
        budget.spend()
        if node.op == "const":
            return (node.value,)
        if node.op == "coord":
            if node.name not in scope:
                raise TargetEvaluationError(f"coordinate {node.name!r} is undefined in this scope")
            return (scope[node.name],)
        if node.op == "parameter":
            if node.name != binder:
                raise TargetEvaluationError(f"parameter {node.name!r} has no active lexical binder")
            return (Fraction(0), Fraction(1))
        if node.op == "ref":
            return polynomial(definitions[node.name], scope, binder)
        if node.op == "expectation":
            total: _Polynomial = (Fraction(0),)
            measure_positions, measure_support, measure_probs = averaging_laws[node.law]
            indices = tuple(measure_positions[name] for name in node.over)
            for point, prob in zip(measure_support, measure_probs):
                budget.spend()
                if prob == 0:
                    continue
                child_scope = scope.copy()
                child_scope.update((name, point[index]) for name, index in zip(node.over, indices))
                value = polynomial(node.args[0], child_scope, binder)
                total = _poly_add(total, _poly_scale(value, prob, budget), budget)
            return total
        if node.op == "conditional_expectation":
            budget.spend(len(node.given))
            for name in node.given:
                if name not in scope:
                    raise TargetEvaluationError(
                        f"conditioning coordinate {name!r} is undefined in this scope"
                    )
            key = tuple(scope[name] for name in node.given)
            indices = tuple(positions[name] for name in node.given)
            total = (Fraction(0),)
            cell_mass = Fraction(0)
            for point, prob in zip(support, probs):
                budget.spend(1 + len(indices))
                if prob == 0 or any(point[index] != value for index, value in zip(indices, key)):
                    continue
                budget.spend(len(coords))
                value = polynomial(node.args[0], dict(zip(coords, point)), binder)
                total = _poly_add(total, _poly_scale(value, prob, budget), budget)
                budget.spend(_bits((cell_mass, prob)))
                cell_mass += prob
            if cell_mass == 0:
                raise TargetUndefined(
                    "target conditional expectation has zero probability mass "
                    f"for conditioning coordinates {', '.join(node.given)}"
                )
            budget.spend(_bits((cell_mass,)))
            return _poly_scale(total, 1 / cell_mass, budget)
        # Eagerly interpret every child before polynomial arithmetic. In
        # particular zero coefficients do not erase undefined syntax.
        values = [polynomial(arg, scope, binder) for arg in node.args]
        if node.op == "add":
            total = (Fraction(0),)
            for value in values:
                total = _poly_add(total, value, budget)
            return total
        if node.op == "sub":
            return _poly_add(values[0], _poly_scale(values[1], Fraction(-1), budget), budget)
        if node.op == "mul":
            product: _Polynomial = (Fraction(1),)
            for value in values:
                product = _poly_multiply(product, value, budget)
            return product
        if node.op == "div":
            denominator = values[1]
            if len(denominator) != 1:
                raise TargetEvaluationError("parameter-dependent denominator is not polynomial")
            if denominator[0] == 0:
                raise TargetUndefined("target division has a zero denominator")
            budget.spend(_bits(denominator))
            return _poly_scale(values[0], 1 / denominator[0], budget)
        if node.op == "pow":
            return _poly_power(values[0], node.power, budget)
        raise TargetEvaluationError(f"unsupported operator {node.op!r} in root equation")

    def selected_root(node: Node, scope: dict[str, Fraction]) -> _Value:
        if node.name not in live_roots:
            coefficients = polynomial(node.args[0], scope, node.name)
            if len(coefficients) < 2:
                # No root (a nonzero constant) or every value a root (zero):
                # either way the bracket does not select exactly one.
                raise RootSelectionUndefined(
                    f"root equation does not depend on {node.name!r} under this law; "
                    "constant or zero equation is not identified"
                )
            # Exact QQ primitives get only the independently summed coefficient
            # tuple. Degree, coefficient size and requested precision are charged
            # before isolation; no compiler/candidate expression is consumed.
            budget.spend(_bits((*coefficients, *node.bracket, root_width))
                         * len(coefficients) ** 2)
            variable = sp.Symbol(node.name)
            poly = sp.Poly.from_list(
                [sp.Rational(value.numerator, value.denominator)
                 for value in reversed(coefficients)], variable, domain="QQ",
            )
            lo, hi = (sp.Rational(value.numerator, value.denominator) for value in node.bracket)
            # SymPy counts roots in closed intervals. Remove every endpoint
            # factor first so the contract selects roots only in (lo, hi).
            for endpoint in (lo, hi):
                while poly.degree() > 0 and poly.eval(endpoint) == 0:
                    budget.spend(len(coefficients) + _bits(node.bracket))
                    factor = sp.Poly.from_list([sp.S.One, -endpoint], variable, domain="QQ")
                    poly = poly.exquo(factor)
            # OUTPUT_GATE (root uniqueness): certify, exactly, that the declared
            # open bracket holds ONE distinct root of this degree <= 8 QQ
            # polynomial at this law. `count_roots` on a real interval is an
            # exact Sturm-sequence count, so zero or several roots are refused
            # here (RootSelectionUndefined) instead of a root being chosen.
            if poly.degree() < 1:
                raise RootSelectionUndefined(
                    f"root {node.name!r}: bracket ({node.bracket[0]}, {node.bracket[1]}) has no "
                    "interior root under current P; boundary roots are excluded")
            count = poly.count_roots(inf=lo, sup=hi)
            if count != 1:
                raise RootSelectionUndefined(
                    f"root {node.name!r}: bracket ({node.bracket[0]}, {node.bracket[1]}) has "
                    f"{count} interior roots under current P (exact Sturm count); "
                    "a unique interior root is required"
                )
            repeated = poly.gcd(poly.diff())
            if repeated.degree() > 0 and repeated.count_roots(inf=lo, sup=hi) > 0:
                # ONE distinct root, but not simple: the bracket does select a
                # value; it is the simple-root METHOD that fails. Kept a plain
                # TargetUndefined, marked so it is never counted as the target
                # being undefined.
                raise _method_failure(
                    "selected root is repeated; a simple root with nonzero Jacobian is required")
            budget.spend(_bits(coefficients) * len(coefficients))
            # Repeated roots outside the selected bracket are irrelevant. Make
            # the isolation polynomial square-free only after the selected
            # root's simplicity has been independently checked above.
            poly = poly.sqf_part()
            rational = next((value for value in poly.ground_roots() if lo < value < hi), None)
            if rational is not None:
                value = Fraction(int(rational.p), int(rational.q))
                root = RootValue(node.name, value, (value, value), True)
            else:
                width = sp.Rational(root_width.numerator, root_width.denominator)
                intervals = poly.intervals(inf=lo, sup=hi, eps=width)
                if len(intervals) != 1:
                    raise TargetEvaluationError("exact root isolation did not produce one certified interval")
                (a, b), multiplicity = intervals[0]
                if multiplicity != 1:
                    raise _method_failure("selected root is not simple")
                while not (lo < a < b < hi and b - a <= width):
                    budget.spend(_bits(tuple(Fraction(int(endpoint.p), int(endpoint.q))
                                             for endpoint in (a, b, width))))
                    width /= 2
                    a, b = poly.refine_root(a, b, eps=width)
                interval = (Fraction(int(a.p), int(a.q)), Fraction(int(b.p), int(b.q)))
                value = (interval[0] + interval[1]) / 2
                root = RootValue(node.name, value, interval, False)
            budget.spend(_bits((root.value, *root.interval)))
            live_roots[node.name] = root
        root = live_roots[node.name]
        return _Value(root.value, root.interval, root.exact_arithmetic)

    def evaluate(node: Node, scope: dict[str, Fraction]) -> _EvaluatedValue:
        budget.spend()
        if node.op == "const":
            return _scalar(node.value)
        if node.op == "coord":
            if node.name not in scope:
                raise TargetEvaluationError(f"coordinate {node.name!r} is undefined in this scope")
            return _scalar(scope[node.name])
        if node.op == "ref":
            return evaluate(definitions[node.name], scope)
        if node.op == "root":
            return selected_root(node, scope)
        if node.op == "conditional_expectation":
            budget.spend(len(node.given))
            for name in node.given:
                if name not in scope:
                    raise TargetEvaluationError(
                        f"conditioning coordinate {name!r} is undefined in this scope"
                    )
            key = tuple(scope[name] for name in node.given)
            indices = tuple(positions[name] for name in node.given)
            total: _EvaluatedValue = _scalar(Fraction(0))
            cell_mass = Fraction(0)
            for point, prob in zip(support, probs):
                budget.spend(1 + len(indices))
                if prob == 0 or any(point[index] != value for index, value in zip(indices, key)):
                    continue
                budget.spend(len(coords))
                # Conditional bodies redraw the complete observation. This inner
                # scope also restores every enclosing binding after evaluation.
                value = evaluate(node.args[0], dict(zip(coords, point)))
                budget.spend(_value_bits(total) + _bits((cell_mass, prob)) + _value_bits(value))
                total = _add_values(total, _weighted_value(_scalar(prob), value))
                cell_mass += prob
            if cell_mass == 0:
                raise TargetUndefined(
                    "target conditional expectation has zero probability mass "
                    f"for conditioning coordinates {', '.join(node.given)}"
                )
            budget.spend(_value_bits(total) + _bits((cell_mass,)))
            return _normalised_value(total, _scalar(cell_mass))
        if node.op == "expectation":
            total = _scalar(Fraction(0))
            measure_positions, measure_support, measure_probs = averaging_laws[node.law]
            indices = tuple(measure_positions[name] for name in node.over)
            for point, prob in zip(measure_support, measure_probs):
                budget.spend()
                if prob == 0:
                    continue
                child_scope = scope.copy()
                child_scope.update((name, point[index]) for name, index in zip(node.over, indices))
                value = evaluate(node.args[0], child_scope)
                budget.spend(_value_bits(total) + _bits((prob,)) + _value_bits(value))
                total = _add_values(total, _weighted_value(_scalar(prob), value))
            return total
        # Eager operand evaluation preserves undefined target syntax: neither
        # multiplication by zero nor a zero exponent suppresses an undefined child.
        values = [evaluate(arg, scope) for arg in node.args]
        bits = sum(_value_bits(value) for value in values)
        budget.spend(bits * max(1, abs(node.power)) if node.op == "pow" else bits)
        if node.op == "stack":
            if len(node.shape) != 2:
                raise TargetEvaluationError("stack requires an explicit two-dimensional shape")
            return _MatrixValue((node.shape[0], node.shape[1]),
                                tuple(_require_scalar(value) for value in values))
        if node.op == "transpose":
            operand = _require_matrix(values[0])
            rows, cols = operand.shape
            return _MatrixValue((cols, rows), tuple(
                operand.entries[row * cols + col] for col in range(cols) for row in range(rows)))
        if node.op == "outer":
            left, right = (_require_matrix(value) for value in values)
            if left.shape[1] != 1 or right.shape[1] != 1:
                raise TargetEvaluationError("outer requires two explicit column vectors")
            return _MatrixValue((left.shape[0], right.shape[0]), tuple(
                _multiply(a, b) for a in left.entries for b in right.entries))
        if node.op == "matmul":
            left, right = (_require_matrix(value) for value in values)
            rows, inner = left.shape
            right_rows, cols = right.shape
            if inner != right_rows:
                raise TargetEvaluationError("matrix multiplication has incompatible shapes")
            entries = []
            for row in range(rows):
                for col in range(cols):
                    entry = _scalar(Fraction(0))
                    for index in range(inner):
                        a = left.entries[row * inner + index]
                        b = right.entries[index * cols + col]
                        budget.spend(_value_bits(entry) + _value_bits(a) + _value_bits(b))
                        entry = _add(entry, _multiply(a, b))
                    entries.append(entry)
            return _MatrixValue((rows, cols), tuple(entries))
        if node.op == "linear_solve":
            left, right = (_require_matrix(value) for value in values)
            return _linear_solve(left, right, budget)
        if node.op == "trace":
            operand = _require_matrix(values[0])
            rows, cols = operand.shape
            if rows != cols:
                raise TargetEvaluationError("trace requires a square matrix")
            diagonal_sum = _scalar(Fraction(0))
            for index in range(rows):
                diagonal_sum = _add(diagonal_sum, operand.entries[index * cols + index])
            return diagonal_sum
        if node.op == "add":
            total = _scalar(Fraction(0))
            for value in values:
                total = _add_values(total, value)
            return total
        if node.op == "sub":
            return _subtract_values(values[0], values[1])
        if node.op == "mul":
            product = _scalar(Fraction(1))
            for value in values:
                product = _multiply(product, _require_scalar(value))
            return product
        if node.op == "div":
            return _divide(_require_scalar(values[0]), _require_scalar(values[1]))
        if node.op == "pow":
            return _power(_require_scalar(values[0]), node.power)
        raise TargetEvaluationError(f"unsupported target operator {node.op!r}")

    try:
        result = evaluate(program.body, {})
        if isinstance(result, _MatrixValue):
            return MatrixTargetEvaluation(
                result.shape, tuple(entry.value for entry in result.entries),
                tuple(entry.interval for entry in result.entries), tuple(live_roots.values()),
                all(entry.exact for entry in result.entries))
        return TargetEvaluation(result.value, result.interval, tuple(live_roots.values()), result.exact)
    except RecursionError as exc:
        raise TargetBudgetExceeded("target evaluation recursion limit exceeded; no target value") from exc
    except TargetBudgetExceeded as exc:
        if probe_roots:
            # OUTPUT_GATE (root definedness after budget exhaustion). Roots are
            # closed law-level scalars (validate_program refuses free
            # coordinates in a root equation), so each one not yet certified is
            # checked alone, at the empty scope, on a fresh, larger work limit.
            # Only a definedness failure replaces the budget error; any other
            # outcome -- including running out of work again -- re-raises it.
            budget.limit, budget.used = max_steps * ROOT_PROBE_WORK_FACTOR, 0
            for node in _reachable_roots(program):
                if node.name in live_roots:
                    continue  # already certified unique by the full evaluation
                try:
                    selected_root(node, {})
                except RootSelectionUndefined as undefined:
                    # What the full evaluation would have raised had it reached
                    # this root: the bracket selects no unique value at this law.
                    raise RootSelectionUndefined(
                        f"{undefined} (found by the root-definedness probe after the full "
                        f"target evaluation exhausted its work limit: {exc})") from exc
                except (TargetError, ZeroDivisionError, RecursionError):
                    break
        raise


def evaluate_target_result(
    program: TargetProgram, law: FiniteLaw, *, max_steps: int = 1_000_000,
    root_width: Fraction = Fraction(1, 2**128), probe_roots: bool = True,
) -> TargetEvaluation:
    """Evaluate a scalar target, including a scalar matrix composition.

    Exact values and certified enclosures of irrational selected roots are
    returned as :class:`TargetEvaluation`. Matrix outputs use :func:`evaluate_matrix_target_result` instead of a hidden flatten.
    """
    result = _evaluate_target_result(program, law, max_steps=max_steps, root_width=root_width,
                                     probe_roots=probe_roots)
    if isinstance(result, MatrixTargetEvaluation):
        raise TargetEvaluationError("matrix output requires evaluate_matrix_target_result")
    return result


def evaluate_matrix_target_result(
    program: TargetProgram, law: FiniteLaw, *, max_steps: int = 1_000_000,
    root_width: Fraction = Fraction(1, 2**128), probe_roots: bool = True,
) -> MatrixTargetEvaluation:
    """Independently evaluate the original fixed-shape matrix target syntax."""
    result = _evaluate_target_result(program, law, max_steps=max_steps, root_width=root_width,
                                     probe_roots=probe_roots)
    if not isinstance(result, MatrixTargetEvaluation):
        raise TargetEvaluationError("scalar output requires evaluate_target_result")
    return result


def evaluate_target(
    program: TargetProgram, law: FiniteLaw, *, max_steps: int = 1_000_000,
) -> Fraction:
    """The exact target value; raises when the value is only enclosed.

    This is :func:`evaluate_target_result` restricted to exact arithmetic: an
    irrational selected root (which that function returns as a certified
    enclosure) raises here, so a rational midpoint is never returned as an exact
    target.
    """
    result = evaluate_target_result(program, law, max_steps=max_steps)
    if not result.exact_arithmetic:
        raise TargetEvaluationError(
            "target evaluation is inexact (an irrational selected root was enclosed); "
            "use evaluate_target_result to retain certified intervals"
        )
    return result.value
