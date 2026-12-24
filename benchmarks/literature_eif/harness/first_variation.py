"""Independent exact first variations of finite rational target transcriptions.

Evaluate the existing ``NumericPlan.psi`` with masses ``p + eps * dp``, in
Q[eps]/(eps**2). Product/quotient rules compute the derivative at zero without
choosing a finite step. Every divisor must have a nonzero constant coefficient.
The reference/candidate is never an input to differentiation.

This is trusted arithmetic on the benchmark's Python target transcription,
not a Lean certificate, a check of arbitrary Python semantics, or evidence
about laws outside the declared finite support. Callbacks must use the law's
read API and rational arithmetic, not inspect its implementation or suppress
unsupported-operation exceptions. Branches on observations are fine; branches,
float conversion, and noninteger powers of law-dependent values are declined.
The caller records the finite-step fallback when the exact evaluation is unsupported.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import sympy as sp

from .dgp import FiniteLaw, von_mises_affine, von_mises_point_mass


class UnsupportedArithmetic(TypeError):
    """The target cannot be evaluated by the rational arithmetic interpreter."""


def _rational(value):
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if isinstance(value, sp.Rational):
        return Fraction(int(value.p), int(value.q))
    raise UnsupportedArithmetic(f"expected an exact rational, got {type(value).__name__}")


@dataclass(frozen=True, eq=False)
class _Jet:
    """Constant and linear coefficients, with no lossy scalar conversions."""

    value: Fraction
    derivative: Fraction = Fraction(0)

    @staticmethod
    def coerce(other):
        return other if isinstance(other, _Jet) else _Jet(_rational(other))

    def __add__(self, other):
        other = self.coerce(other)
        return _Jet(self.value + other.value, self.derivative + other.derivative)

    __radd__ = __add__

    def __neg__(self):
        return _Jet(-self.value, -self.derivative)

    def __sub__(self, other):
        return self + -self.coerce(other)

    def __rsub__(self, other):
        return self.coerce(other) + -self

    def __mul__(self, other):
        other = self.coerce(other)
        return _Jet(self.value * other.value,
                    self.derivative * other.value + self.value * other.derivative)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self.coerce(other)
        if other.value == 0:
            raise ZeroDivisionError("target divisor is zero at the base law")
        return _Jet(self.value / other.value,
                    (self.derivative * other.value - self.value * other.derivative)
                    / other.value**2)

    def __rtruediv__(self, other):
        return self.coerce(other) / self

    def __pow__(self, power):
        power = _rational(power)
        if power.denominator != 1:
            raise UnsupportedArithmetic("only integer powers are supported")
        n = power.numerator
        if n == 0:
            return _Jet(Fraction(1))
        return _Jet(self.value**n, n * self.value**(n - 1) * self.derivative)

    def _unsupported(self, *args):
        raise UnsupportedArithmetic("law-dependent comparison or scalar conversion")

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _unsupported
    __bool__ = __float__ = __int__ = __abs__ = _unsupported


class _VariationLaw:
    """FiniteLaw read API with exact first-order masses on a fixed support face."""

    def __init__(self, law, direction):
        self.coords, self.atoms, self.name = law.coords, law.atoms, law.name
        self.masses = tuple(_Jet(_rational(p), _rational(d))
                            for p, d in zip(law.masses, direction))

    def obs(self, i):
        return dict(zip(self.coords, self.atoms[i]))

    def support(self):
        return ((self.obs(i), m) for i, m in enumerate(self.masses))

    def positive_support(self):
        # Directions are zero on zero-mass atoms. This face is fixed locally.
        return ((o, m) for o, m in self.support() if m.value > 0)

    def expect(self, fn):
        return sum((m * _Jet.coerce(fn(o)) for o, m in self.positive_support()),
                   _Jet(Fraction(0)))

    def prob(self, pred):
        return sum((m for o, m in self.support() if pred(o)), _Jet(Fraction(0)))

    def cond_expect(self, fn, given):
        denom = self.prob(given)
        num = sum((m * _Jet.coerce(fn(o)) for o, m in self.support() if given(o)),
                  _Jet(Fraction(0)))
        return num / denom

    def marginal_prob(self, coord_values):
        return self.prob(lambda o: all(o[k] == _rational(v)
                                       for k, v in coord_values.items()))

    def values(self, coord):
        i = self.coords.index(coord)
        return sorted({a[i] for a in self.atoms})


def first_variation(psi, law: FiniteLaw, direction):
    """Return (Psi(P), D Psi(P)[direction]), both Fractions.

    Positive masses and zero total direction ensure a two-sided affine path
    in the same support face exists near zero. Nonzero intermediate divisors
    ensure rational operations are differentiable there. No assertion is made
    about a fixed nonzero step, or about model legality (the plan supplies it).
    """
    if not isinstance(law, FiniteLaw):
        raise UnsupportedArithmetic("requires a FiniteLaw")
    direction = tuple(_rational(d) for d in direction)
    if len(direction) != len(law.masses) or sum(direction) != 0:
        raise ValueError("direction must have the law's length and sum to zero")
    if len(set(law.atoms)) != len(law.atoms):
        raise ValueError("duplicate atoms are not supported")
    if any(p == 0 and d != 0 for p, d in zip(law.masses, direction)):
        raise ValueError("direction leaves the fixed positive-support face")
    base = _rational(psi(law))
    value = _Jet.coerce(psi(_VariationLaw(law, direction)))
    if value.value != base:
        raise ValueError("target transcription changed value under the exact law adapter")
    return base, value.derivative


def _exact_report(path, checks):
    return {"path": path, "method": "exact_rational_first_variation",
            "exact": True, "passed": all(c["residual"] == "0" for c in checks),
            "scope": "declared finite law and legal supplied directions; trusted arithmetic",
            "checks": checks}


def _fallback(path, evaluate, reason):
    try:
        legacy = evaluate()
    except (ArithmeticError, TypeError, ValueError, AttributeError, NotImplementedError) as exc:
        # Even when the heuristic cannot run, preserve why exact evaluation
        # was unsupported. Failure to evaluate must not become a silent pass.
        legacy = {"path": path, "converging": False,
                  "error": f"{type(exc).__name__}: {exc}"}
    return dict(legacy, method="finite_step_fallback", exact=False,
                passed=bool(legacy["converging"]), fallback_reason=reason,
                scope="legacy finite-step convergence heuristic; not an exact derivative")


def reference_point_mass(psi, law, phi):
    """Exact check at every positive-mass atom, or a visibly labelled fallback.

    Actual nonzero residuals and zero base-law divisors never trigger fallback.
    A point-mass derivative equals phi(o) only for centered phi; the runner
    separately checks exact mean zero.
    """
    try:
        derivatives = []
        for i, mass in enumerate(law.masses):
            if mass > 0:
                direction = [Fraction(j == i) - p for j, p in enumerate(law.masses)]
                _, derivative = first_variation(psi, law, direction)
                derivatives.append((law.obs(i), derivative))
    except (TypeError, AttributeError, NotImplementedError) as exc:
        return _fallback("point_mass", lambda: von_mises_point_mass(psi, law, phi),
                         f"{type(exc).__name__}: {exc}")
    checks = []
    for obs, derivative in derivatives:
        target = _rational(phi(obs))
        checks.append({"at": {k: str(v) for k, v in obs.items()},
                       "derivative": str(derivative), "reference": str(target),
                       "residual": str(derivative - target)})
    return _exact_report("point_mass", checks)


def reference_affine(psi, law, phi, scores):
    """Check only supplied centered scores; never infer restricted efficiency."""
    directions = []
    for score in scores:
        direction = [p * _rational(score(law.obs(i))) if p else Fraction(0)
                     for i, p in enumerate(law.masses)]
        if sum(direction) != 0:
            raise ValueError("score must be centred under P")
        directions.append(direction)
    try:
        derivatives = [first_variation(psi, law, d)[1] for d in directions]
    except (TypeError, AttributeError, NotImplementedError) as exc:
        return _fallback("affine", lambda: von_mises_affine(psi, law, phi, scores),
                         f"{type(exc).__name__}: {exc}")
    checks = []
    for i, (direction, derivative) in enumerate(zip(directions, derivatives)):
        target = sum((d * _rational(phi(law.obs(j))) for j, d in enumerate(direction)
                      if law.masses[j]), Fraction(0))
        checks.append({"score_index": i, "derivative": str(derivative),
                       "reference_E_phi_s": str(target),
                       "residual": str(derivative - target)})
    return _exact_report("affine", checks)
