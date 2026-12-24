"""Independent numerical falsification of the continuous shifted-policy mean.

``θ(P) = E_P[m_P(A + δ, L)]`` -- a CONTINUOUS treatment ``A`` on the whole
real line, a discrete covariate ``L``, the translation ``d(a, l) = a + δ`` and
``m_P(a, l) = E_P[Y | A = a, L = l]``. Neither existing continuous layer can
carry it: their laws live on a bounded box, and a translation moves mass off a
bounded support, so Díaz et al.'s (2023) Assumption 1 (positivity) fails and the estimand changes
(``uniform_violates_domination`` in ``lean/proofs/ShiftedPolicyMeanWitness.lean``).
A finite grid has the same defect.

So the laws here are WHOLE-LINE and POINTWISE. ``L`` takes finitely many levels
with a pmf; given ``L = l``, ``A`` has a closed-form Lebesgue density
``g(a | l)`` on its support (the whole line, or a half-line for the one-sided
exponential family); given ``(A, L) = (a, l)``, ``Y`` is Gaussian with a
closed-form mean ``μ(a, l)`` and spread ``σ(a, l)``. Every conditional quantity
is available at ANY point -- in particular at ``a + δ``, which no quadrature grid
contains -- and a perturbation path tilts the law pointwise, so the regression
and the density move with it:

* affine ``dP_t/dP = 1 + t·s``, exponential ``dP_t/dP = e^{t·s} / E e^{t·s}``,
  with ``s`` bounded and centred;
* ``f_t(a, l) = f(a, l) E[w_t | a, l]``, ``m_t(a, l) = E[Y w_t | a, l] / E[w_t |
  a, l]`` (Gauss–Hermite in ``Y``);
* ``Ψ(P_t) = Σ_l ∫ f_t(a, l) m_t(a + δ, l) da`` -- the target's DEFINITION
  ``E[m(A + δ, L)]``, not the translated-law integral the compiler lowered.

The candidate is the IR the derivation returned, evaluated generically
(:func:`eval_shift_ir`); its plug-in θ is the translated-law integral
``∫∫ m(a, l) f(a − δ, l) da dν(l)``, evaluated AS WRITTEN on its own quadrature
rule. That the two spellings of θ agree is part of what ``E_P[φ] = 0`` tests.

Domination is checked, not assumed. Each exposure family states the domination
constant it satisfies at a given δ, or why it fails (a Gaussian location family
for every δ ≠ 0, a bounded support, the exponential law for δ < 0); the
statement is cross-checked on a grid, and a law that violates domination at the
tested δ is SKIPPED with the reason: θ is not identified there
(``regShift_version_free`` needs domination) and the certificate's hypotheses
fail, so it is neither a counterexample nor evidence. Nothing here reads the
derivation.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .ir import (
    Add,
    CondExp,
    Const,
    EventCondExp,
    Exp,
    Expectation,
    Indicator,
    IRNode,
    ModifiedMeasureIntegral,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
    Step,
    StrictStep,
)
from .numeric_continuous import (
    _STEPS,
    ContinuousResult,
    ContinuousVerifierError,
    LawOutsideDomain,
    _classify_sequence,
    _fd_sequence,
    _require_classifiable_steps,
)
from .spec import ProblemSpec

__all__ = ["ShiftLaw", "OutcomeModel", "Logistic", "Cauchy", "Laplace",
           "ShiftedExponential", "Gaussian", "Uniform", "default_shift_laws",
           "psi_shift", "eval_shift_ir", "verify_shift_continuous", "SYMBOLIC_FAMILY"]

#: The δ values a SYMBOLIC (positive) δ is tested at.
SYMBOLIC_FAMILY = (Fraction(1, 2), Fraction(1))

# One assignment per name: numpy 2.2's stubs (Python 3.10) widen the quotient's
# shape type, so re-binding _GH_W fails type checking there.
_GH_X, _GH_W_RAW = np.polynomial.hermite.hermgauss(40)
_GH_W = _GH_W_RAW / math.sqrt(math.pi)        # E[h(Z)], Z ~ N(0, 1/2)·√2 = N(0, 1)
_A_NODES = 48                                 # Gauss–Legendre nodes per piece
_A_NODES_FINE = 72                            # the rule the drift check compares to
_TAIL = 40.0                                  # light tails: window of ±40 scales


def _gl01(n: int, x_max: float = 1.0):
    """Gauss–Legendre nodes and weights on ``[0, x_max]``."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * x_max * (x + 1.0), 0.5 * x_max * w


# ---------------------------------------------------------------------------
# Exposure families: A | L = l_j
# ---------------------------------------------------------------------------
class _Exposure:
    """``A | L = l_j``: a closed-form density on a declared support.

    ``window(j)`` is the interval actually integrated: the support itself for a
    heavy-tailed family, ``±_TAIL`` scales around the centre for a light-tailed
    one (the mass left out is below ``e^{-40}``; including it would only
    underflow ``g`` to 0 at far nodes and turn the ratio into 0/0).
    """

    heavy_tailed = False

    def logdensity(self, a: np.ndarray, j: int) -> np.ndarray:
        raise NotImplementedError

    def density(self, a: np.ndarray, j: int) -> np.ndarray:
        with np.errstate(under="ignore"):
            return np.exp(self.logdensity(np.asarray(a, dtype=float), j))

    def support(self, j: int) -> Tuple[float, float]:
        return (-math.inf, math.inf)

    def center(self, j: int) -> float:
        raise NotImplementedError

    def scale(self, j: int) -> float:
        raise NotImplementedError

    def breaks(self, j: int) -> Tuple[float, ...]:
        return ()

    def window(self, j: int) -> Tuple[float, float]:
        lo, hi = self.support(j)
        if self.heavy_tailed:
            return lo, hi
        c, s = self.center(j), self.scale(j)
        return max(lo, c - _TAIL * s), min(hi, c + _TAIL * s)

    def in_support(self, a: np.ndarray, j: int) -> np.ndarray:
        lo, hi = self.support(j)
        return (a >= lo) & (a <= hi)

    def domination(self, delta: float) -> Tuple[Optional[float], str]:
        """``(M, why)`` with ``g(a − δ | l) ≤ M g(a | l)`` everywhere, or ``(None, why)``."""
        raise NotImplementedError


class Logistic(_Exposure):
    """Logistic(location c_j, scale s_j): |∂ log g| ≤ 1/s, so the ratio is ≤ e^{|δ|/s}."""

    def __init__(self, locs: Sequence[float], scales: Sequence[float]):
        self.locs, self.scales = tuple(map(float, locs)), tuple(map(float, scales))

    def logdensity(self, a, j):
        z = np.abs((np.asarray(a, dtype=float) - self.locs[j]) / self.scales[j])
        return -z - 2.0 * np.log1p(np.exp(-z)) - math.log(self.scales[j])

    def center(self, j):
        return self.locs[j]

    def scale(self, j):
        return self.scales[j]

    def domination(self, delta):
        return (max(math.exp(abs(delta) / s) for s in self.scales),
                "logistic: g(a − δ)/g(a) ≤ e^{|δ|/s}")


class Cauchy(_Exposure):
    """Cauchy(location c_j, scale s_j): 1 + u² ≤ 2(1 + d²)(1 + (u − d)²) (``cauchy_dom``)."""

    heavy_tailed = True

    def __init__(self, locs: Sequence[float], scales: Sequence[float]):
        self.locs, self.scales = tuple(map(float, locs)), tuple(map(float, scales))

    def logdensity(self, a, j):
        u = (np.asarray(a, dtype=float) - self.locs[j]) / self.scales[j]
        return -np.log1p(u * u) - math.log(math.pi * self.scales[j])

    def center(self, j):
        return self.locs[j]

    def scale(self, j):
        return self.scales[j]

    def domination(self, delta):
        return (max(2.0 * (1.0 + (delta / s) ** 2) for s in self.scales),
                "Cauchy: g(a − δ)/g(a) ≤ 2(1 + (δ/s)²)")


class Laplace(_Exposure):
    """Laplace(location c_j, scale b_j): kinked at c_j; the ratio is ≤ e^{|δ|/b}."""

    def __init__(self, locs: Sequence[float], scales: Sequence[float]):
        self.locs, self.scales = tuple(map(float, locs)), tuple(map(float, scales))

    def logdensity(self, a, j):
        return (-np.abs(np.asarray(a, dtype=float) - self.locs[j]) / self.scales[j]
                - math.log(2.0 * self.scales[j]))

    def center(self, j):
        return self.locs[j]

    def scale(self, j):
        return self.scales[j]

    def breaks(self, j):
        return (self.locs[j],)

    def domination(self, delta):
        return (max(math.exp(abs(delta) / b) for b in self.scales),
                "Laplace: g(a − δ)/g(a) ≤ e^{|δ|/b}")


class ShiftedExponential(_Exposure):
    """``s_j + Exp(λ_j)`` on ``[s_j, ∞)``: dominated for δ ≥ 0 (``M = e^{λδ}``), NOT for
    δ < 0 (``exponential_dominated_of_nonneg`` / ``exponential_violates_domination_of_neg``)."""

    def __init__(self, starts: Sequence[float], rates: Sequence[float]):
        self.starts, self.rates = tuple(map(float, starts)), tuple(map(float, rates))

    def logdensity(self, a, j):
        a = np.asarray(a, dtype=float)
        lam, s0 = self.rates[j], self.starts[j]
        with np.errstate(divide="ignore"):
            return np.where(a >= s0, math.log(lam) - lam * (a - s0), -np.inf)

    def support(self, j):
        return (self.starts[j], math.inf)

    def center(self, j):
        return self.starts[j]

    def scale(self, j):
        return 1.0 / self.rates[j]

    def domination(self, delta):
        if delta >= 0:
            return (max(math.exp(lam * delta) for lam in self.rates),
                    "one-sided exponential, shift into the tail: ratio ≤ e^{λδ}")
        return (None, "the shifted density f(a − δ, l) is positive on [s₀ + δ, s₀), "
                      "where f(a, l) = 0: the post-intervention law is not dominated "
                      "by the observed one (exponential_violates_domination_of_neg)")


class Gaussian(_Exposure):
    """Gaussian location family: dominated only at δ = 0 (``gaussian_violates_domination``)."""

    def __init__(self, locs: Sequence[float], scales: Sequence[float]):
        self.locs, self.scales = tuple(map(float, locs)), tuple(map(float, scales))

    def logdensity(self, a, j):
        u = (np.asarray(a, dtype=float) - self.locs[j]) / self.scales[j]
        return -0.5 * u * u - math.log(math.sqrt(2.0 * math.pi) * self.scales[j])

    def center(self, j):
        return self.locs[j]

    def scale(self, j):
        return self.scales[j]

    def domination(self, delta):
        if delta == 0:
            return (1.0, "no shift")
        return (None, "Gaussian exposure: g(a − δ)/g(a) = exp(aδ/s² − …) is unbounded "
                      "for every δ ≠ 0 (gaussian_violates_domination); the EIF formula "
                      "still holds there, but outside the certificate's hypotheses")


class Uniform(_Exposure):
    """Uniform on ``[lo_j, hi_j]``: dominated only at δ = 0 (``uniform_violates_domination``)."""

    def __init__(self, los: Sequence[float], his: Sequence[float]):
        self.los, self.his = tuple(map(float, los)), tuple(map(float, his))

    def logdensity(self, a, j):
        a = np.asarray(a, dtype=float)
        lo, hi = self.los[j], self.his[j]
        with np.errstate(divide="ignore"):
            return np.where((a >= lo) & (a <= hi), -math.log(hi - lo), -np.inf)

    def support(self, j):
        return (self.los[j], self.his[j])

    def center(self, j):
        return 0.5 * (self.los[j] + self.his[j])

    def scale(self, j):
        return self.his[j] - self.los[j]

    def domination(self, delta):
        if delta == 0:
            return (1.0, "no shift")
        return (None, "bounded support: the shift moves mass off [lo, hi], where the "
                      "observed density vanishes, so θ = E[m(A + δ, L)] reads the "
                      "regression where it is not identified (uniform_violates_domination)")


# ---------------------------------------------------------------------------
# The law
# ---------------------------------------------------------------------------
class OutcomeModel:
    """``Y | A = a, L = l ~ N(μ(a, l), σ(a, l)²)``, both in closed form."""

    def __init__(self, mu: Callable, sigma: Callable):
        self.mu, self.sigma = mu, sigma


class ShiftLaw:
    """A law of ``(L, A, Y)``, possibly tilted along a path (``tilt`` is ``dP_t/dP``)."""

    def __init__(self, label: str, levels: Sequence[float], pmf: Sequence[float],
                 exposure: _Exposure, outcome: OutcomeModel, *,
                 tilt: Optional[Callable] = None):
        self.label = label
        self.levels = tuple(float(v) for v in levels)
        self.pmf = tuple(float(v) for v in pmf)
        self.exposure, self.outcome, self.tilt = exposure, outcome, tilt

    def with_tilt(self, tilt: Callable, label: str) -> "ShiftLaw":
        return ShiftLaw(label, self.levels, self.pmf, self.exposure, self.outcome, tilt=tilt)

    # -- Y | A, L, at any point -------------------------------------------------
    def _y(self, a: np.ndarray, lv: np.ndarray) -> np.ndarray:
        mu, sd = self.outcome.mu(a, lv), self.outcome.sigma(a, lv)
        return mu[..., None] + math.sqrt(2.0) * sd[..., None] * _GH_X

    def cond(self, fn: Callable, a: np.ndarray, lv: np.ndarray, *,
             tilted: bool = True) -> np.ndarray:
        """``E_base[fn(Y, a, l) · w | A = a, L = l]`` (``w = dP_t/dP``, 1 at the base law)."""
        a = np.asarray(a, dtype=float)
        lv = np.broadcast_to(np.asarray(lv, dtype=float), a.shape)
        y = self._y(a, lv)
        aa, ll = np.broadcast_to(a[..., None], y.shape), np.broadcast_to(lv[..., None], y.shape)
        v = fn(y, aa, ll)
        if tilted and self.tilt is not None:
            v = v * self.tilt(y, aa, ll)
        return np.asarray(v, dtype=float) @ _GH_W

    def regression(self, a: np.ndarray, j: int) -> np.ndarray:
        """``m_t(a, l_j) = E_t[Y | A = a, L = l_j]`` -- only where it is identified."""
        a = np.asarray(a, dtype=float)
        if not np.all(self.exposure.in_support(a, j)):
            raise LawOutsideDomain(
                f"E[Y | A = a, L = {self.levels[j]:g}] is read at a point outside the "
                f"treatment's support under law {self.label!r}: not identified")
        lv = np.full(a.shape, self.levels[j])
        return (self.cond(lambda y, aa, ll: y, a, lv)
                / self.cond(lambda y, aa, ll: np.ones_like(y), a, lv))

    def joint_density(self, a: np.ndarray, j: int) -> np.ndarray:
        """``f(a, l_j) = P(L = l_j) g(a | l_j)`` at the BASE law (the candidate's atom)."""
        return self.pmf[j] * self.exposure.density(a, j)

    # -- quadrature on the a-line -------------------------------------------------
    def rule(self, j: int, delta: float, n: int = _A_NODES, *,
             shifted: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Nodes and weights for Lebesgue measure on the window of ``g(· | l_j)`` (or of
        its translate by δ, ``shifted``), split at every kink of ``g`` and of
        ``g(· − δ)`` and at the window's translates, so each piece is smooth."""
        ex = self.exposure
        lo, hi = ex.window(j)
        if shifted:
            lo, hi = lo + delta, hi + delta
            # ∫ m(a, l) f(a − δ, l) da: mass at c + δ, the regression's features at c
            centres: Tuple[float, ...] = (ex.center(j), ex.center(j) + delta)
        else:
            # Under f(a, l) the candidate carries the ratio f(a − δ, l)/f(a, l), so the
            # integrand's mass also sits at the TRANSLATE: integrate over the window
            # and its translate, inside the support (at |δ| beyond
            # the window's 40 scales the translated mass would otherwise be missed).
            s_lo, s_hi = ex.support(j)
            lo, hi = max(s_lo, min(lo, lo + delta)), min(s_hi, max(hi, hi + delta))
            # mass at c and at c + δ (the ratio's translate); a regression read at
            # a + δ varies fastest near a = c − δ, so that point is a cut too
            centres = (ex.center(j) - delta, ex.center(j), ex.center(j) + delta)
        base = list(ex.breaks(j)) + [ex.support(j)[0], ex.support(j)[1]]
        cuts = {b for b in base if math.isfinite(b)}
        cuts |= {b + delta for b in cuts} | {b - delta for b in cuts}
        cuts |= set(centres)
        inner = sorted(c for c in cuts if lo < c < hi)
        edges = [lo] + inner + [hi]
        c = ex.scale(j)
        nodes, weights = [], []

        def outward(start: float, end: float):
            # a = start ± c·x/(1 − x): nodes crowd at `start` (where the mass is)
            # and stretch towards `end`, which may be infinite.
            span = abs(end - start)
            x_max = 1.0 if not math.isfinite(span) else span / (c + span)
            x, w = _gl01(n, x_max)
            sign = 1.0 if end > start else -1.0
            nodes.append(start + sign * c * x / (1.0 - x))
            weights.append(w * c / (1.0 - x) ** 2)

        def plain(al: float, be: float):
            x, w = np.polynomial.legendre.leggauss(n)
            nodes.append(0.5 * (be - al) * x + 0.5 * (be + al))
            weights.append(0.5 * (be - al) * w)

        c_lo, c_hi = min(centres), max(centres)

        def near(x: float) -> float:
            return min(abs(x - m) for m in centres)

        for al, be in zip(edges[:-1], edges[1:]):
            width = be - al
            if math.isfinite(width) and width <= 4.0 * c:
                plain(al, be)
            elif not math.isfinite(al):
                outward(be, al)          # a left tail: outward from its finite end
            elif not math.isfinite(be):
                outward(al, be)          # a right tail: outward from its finite end
            elif c_lo <= al and be <= c_hi:
                # between the two mass centres: mass at both ends, equal plain chunks
                parts = int(math.ceil(width / (4.0 * c)))
                for i in range(parts):
                    plain(al + width * i / parts, al + width * (i + 1) / parts)
            elif near(al) <= near(be):
                outward(al, be)          # nodes crowd at the end nearer a mass centre
            else:
                outward(be, al)
        return np.concatenate(nodes), np.concatenate(weights)

    def mass(self, delta: float, n: int = _A_NODES) -> float:
        total = 0.0
        for j in range(len(self.levels)):
            a, w = self.rule(j, delta, n)
            total += float(np.dot(w, self.joint_density(a, j)))
        return total

    def expect(self, fn: Callable, delta: float, n: int = _A_NODES) -> float:
        """``E_base[fn(Y, A, L)]``."""
        total = 0.0
        for j, lv in enumerate(self.levels):
            a, w = self.rule(j, delta, n)
            total += float(np.dot(w * self.joint_density(a, j),
                                  self.cond(fn, a, np.full(a.shape, lv), tilted=False)))
        return total


def psi_shift(law: ShiftLaw, delta: float, n: int = _A_NODES) -> float:
    """``Ψ(P) = E_P[m_P(A + δ, L)] = Σ_l ∫ f(a, l) m(a + δ, l) da`` -- the definition,
    under the (possibly tilted) law. Raises :class:`LawOutsideDomain` when ``a + δ``
    leaves the support (θ not identified)."""
    total = 0.0
    for j, lv in enumerate(law.levels):
        a, w = law.rule(j, delta, n)
        ones = law.cond(lambda y, aa, ll: np.ones_like(y), a, np.full(a.shape, lv))
        f_t = law.joint_density(a, j) * ones
        total += float(np.dot(w * f_t, law.regression(a + delta, j)))
    return total


# ---------------------------------------------------------------------------
# The candidate, evaluated generically
# ---------------------------------------------------------------------------
class _Ctx:
    def __init__(self, law: ShiftLaw, roles: Dict[str, str], head: Tuple[str, Tuple[str, ...]],
                 params: Dict[str, float], delta: float, n: int):
        self.law, self.roles, self.params = law, roles, params
        # the joint density head and its coordinate order (the registry's)
        self.head, self.order = head
        self.delta, self.n = delta, n


def _level_index(law: ShiftLaw, lv: np.ndarray) -> np.ndarray:
    idx = np.full(np.shape(lv), -1, dtype=int)
    for j, v in enumerate(law.levels):
        idx[np.isclose(lv, v, rtol=0.0, atol=1e-12)] = j
    if np.any(idx < 0):
        raise ContinuousVerifierError("a covariate argument is not one of the law's levels")
    return idx


def _joint(ctx: _Ctx, a: np.ndarray, lv: np.ndarray) -> np.ndarray:
    a, lv = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(lv, dtype=float))
    idx = _level_index(ctx.law, lv)
    out = np.zeros(a.shape)
    for j in range(len(ctx.law.levels)):
        m = idx == j
        if np.any(m):
            out[m] = ctx.law.joint_density(a[m], j)
    return out


def _cond_at(ctx: _Ctx, body: IRNode, a: np.ndarray, lv: np.ndarray) -> np.ndarray:
    """``E[body | A = a, L = l]`` under the base law, ``a`` and ``l`` arrays."""
    a, lv = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(lv, dtype=float))
    idx = _level_index(ctx.law, lv)
    for j in range(len(ctx.law.levels)):
        m = idx == j
        if np.any(m) and not np.all(ctx.law.exposure.in_support(a[m], j)):
            raise LawOutsideDomain(
                "a conditional expectation is read at a treatment value outside the "
                "support: not identified")
    r = ctx.roles
    y = ctx.law._y(a, lv)
    pts = {r["y"]: y, r["a"]: np.broadcast_to(a[..., None], y.shape),
           r["l"]: np.broadcast_to(lv[..., None], y.shape)}
    return np.asarray(eval_shift_ir(body, pts, ctx), dtype=float) @ _GH_W


def _redraw_integral(ctx: _Ctx, node: ModifiedMeasureIntegral) -> float:
    """``∫∫ integrand(a, l) f(a − δ_A, l) da dν(l)``, as WRITTEN: one law, the joint
    head, Lebesgue in the treatment (optionally shifted), counting in the covariate."""
    r = ctx.roles
    if node.fixed or len(node.laws) != 1:
        raise ContinuousVerifierError("only the single translated joint law is modelled")
    (rl,) = node.laws
    if rl.head != ctx.head or set(rl.coords) != {r["a"], r["l"]}:
        raise ContinuousVerifierError(f"redraw law {rl.head}{rl.coords} is not the joint "
                                      f"density of ({r['a']}, {r['l']})")
    by = {c: (m, s) for c, m, s in zip(rl.coords, rl.measures, rl.shifts)}
    (ma, sa), (ml, sl) = by[r["a"]], by[r["l"]]
    if ma != "Lebesgue" or ml != "counting" or sl is not None:
        raise ContinuousVerifierError("the treatment must be redrawn w.r.t. Lebesgue "
                                      "measure and the covariate, unshifted, by counting")
    if sa is None:
        shift = 0.0
    elif isinstance(sa, ScalarParam) and sa.name in ctx.params:
        shift = float(ctx.params[sa.name])
    else:
        raise ContinuousVerifierError(f"unbound shift {sa!r}")
    total = 0.0
    for j, lv in enumerate(ctx.law.levels):
        a, w = ctx.law.rule(j, shift, ctx.n, shifted=True)
        pts = {r["a"]: a, r["l"]: np.full(a.shape, lv), r["y"]: np.full(a.shape, np.nan)}
        val = np.asarray(eval_shift_ir(node.integrand, pts, ctx), dtype=float)
        if not np.all(np.isfinite(val)):
            raise ContinuousVerifierError("the integrand reads a coordinate it neither "
                                          "redraws nor holds")
        total += float(np.dot(w * ctx.law.joint_density(a - shift, j), val))
    return total


def _expectation(ctx: _Ctx, body: IRNode) -> float:
    total = 0.0
    r = ctx.roles
    for j, lv in enumerate(ctx.law.levels):
        a, w = ctx.law.rule(j, ctx.delta, ctx.n)
        y = ctx.law._y(a, np.full(a.shape, lv))
        pts = {r["y"]: y, r["a"]: np.broadcast_to(a[:, None], y.shape),
               r["l"]: np.full(y.shape, lv)}
        inner = np.asarray(eval_shift_ir(body, pts, ctx), dtype=float) @ _GH_W
        total += float(np.dot(w * ctx.law.joint_density(a, j), inner))
    return total


def eval_shift_ir(node: IRNode, pts: Dict[str, np.ndarray], ctx: _Ctx):
    """The IR node at the points ``pts`` (arrays of one shape, by coordinate name).

    Atoms read from the base law: the joint density head, ``E[· | σ(A, L)]``,
    ``E[· | A = level, L]`` at any level, ``E_P[·]`` and the translated-law integral.
    Anything else is refused (:class:`ContinuousVerifierError` -> UNSUPPORTED)."""
    r = ctx.roles
    if isinstance(node, Const):
        return float(node.value)
    if isinstance(node, Obs):
        if node.name not in pts:
            raise ContinuousVerifierError(f"unknown coordinate {node.name!r}")
        return pts[node.name]
    if isinstance(node, ScalarParam):
        if node.name not in ctx.params:
            raise ContinuousVerifierError(f"unbound scalar parameter {node.name!r}")
        return float(ctx.params[node.name])
    if isinstance(node, Add):
        out = 0.0
        for arg in node.args:
            out = out + eval_shift_ir(arg, pts, ctx)
        return out
    if isinstance(node, Mul):
        out = 1.0
        for arg in node.args:
            out = out * eval_shift_ir(arg, pts, ctx)
        return out
    if isinstance(node, Pow):
        base = np.asarray(eval_shift_ir(node.base, pts, ctx), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return base ** float(node.exp)
    if isinstance(node, Exp):
        return np.exp(eval_shift_ir(node.arg, pts, ctx))
    if isinstance(node, Indicator):
        tgt = np.asarray(eval_shift_ir(node.target, pts, ctx), dtype=float)
        return np.isclose(tgt, float(node.value), rtol=0.0, atol=1e-12).astype(float)
    if isinstance(node, Step):
        return (np.asarray(eval_shift_ir(node.arg, pts, ctx)) >= 0).astype(float)
    if isinstance(node, StrictStep):
        return (np.asarray(eval_shift_ir(node.arg, pts, ctx)) > 0).astype(float)
    if isinstance(node, Nuisance):
        if node.name != ctx.head or len(node.args) != len(ctx.order):
            raise ContinuousVerifierError(f"no ground truth for nuisance {node.name!r}")
        vals = {c: eval_shift_ir(arg, pts, ctx) for c, arg in zip(ctx.order, node.args)}
        return _joint(ctx, vals[r["a"]], vals[r["l"]])
    if isinstance(node, CondExp):
        if tuple(node.given) != tuple(sorted((r["a"], r["l"]))):
            raise ContinuousVerifierError(f"E[· | σ{node.given}] is not modelled")
        return _cond_at(ctx, node.body, pts[r["a"]], pts[r["l"]])
    if isinstance(node, EventCondExp):
        ev = dict(node.events)
        if set(ev) | set(node.given) != {r["a"], r["l"]} or set(ev) & set(node.given):
            raise ContinuousVerifierError("an event regression must condition on exactly "
                                          "the treatment and the covariate")
        a_ev = eval_shift_ir(ev[r["a"]], pts, ctx) if r["a"] in ev else pts[r["a"]]
        l_ev = eval_shift_ir(ev[r["l"]], pts, ctx) if r["l"] in ev else pts[r["l"]]
        return _cond_at(ctx, node.body, np.asarray(a_ev, dtype=float),
                        np.asarray(l_ev, dtype=float))
    if isinstance(node, Expectation):
        return _expectation(ctx, node.body)
    if isinstance(node, ModifiedMeasureIntegral):
        return _redraw_integral(ctx, node)
    raise ContinuousVerifierError(f"no evaluation for {type(node).__name__} in the "
                                  f"whole-line shift layer")


# ---------------------------------------------------------------------------
# Laws, scores, paths
# ---------------------------------------------------------------------------
def _default_outcome() -> OutcomeModel:
    return OutcomeModel(
        mu=lambda a, lv: np.tanh(a) + 0.5 * lv * np.arctan(a - 1.0) + 0.3,
        sigma=lambda a, lv: 0.7 + 0.2 * np.tanh(a + lv))


def default_shift_laws(spec: ProblemSpec) -> List[ShiftLaw]:
    """Whole-line laws in which ``A`` depends on ``L``: light, heavy and kinked tails,
    and the one-sided exponential law (dominated only for shifts into its tail)."""
    levels, pmf, out = (0.0, 1.0), (0.4, 0.6), _default_outcome()
    return [
        ShiftLaw("logistic/A-depends-on-L", levels, pmf,
                 Logistic(locs=(-0.3, 0.5), scales=(0.9, 1.2)), out),
        ShiftLaw("cauchy/heavy-tails", levels, pmf,
                 Cauchy(locs=(0.0, 0.5), scales=(1.0, 1.5)), out),
        ShiftLaw("laplace/kinked", levels, pmf,
                 Laplace(locs=(-0.5, 0.5), scales=(1.1, 0.9)), out),
        ShiftLaw("exponential/one-sided", levels, pmf,
                 ShiftedExponential(starts=(-0.5, 0.5), rates=(1.2, 1.6)), out),
    ]


_SCORES: Tuple[Tuple[str, Callable], ...] = (
    ("sin(Y)", lambda y, a, lv: np.sin(y)),
    ("cos(Y)·atan(A)", lambda y, a, lv: np.cos(y) * np.arctan(a)),
    ("L·tanh(A)", lambda y, a, lv: lv * np.tanh(a)),
    ("exp(−Y²/2)·tanh(A − L)", lambda y, a, lv: np.exp(-0.5 * y * y) * np.tanh(a - lv)),
    ("1/(1 + A²)", lambda y, a, lv: 1.0 / (1.0 + a * a)),
    ("sin(Y)·L", lambda y, a, lv: np.sin(y) * lv),
)


def _check_domination(law: ShiftLaw, delta: float, M: float) -> Optional[str]:
    """Cross-check a family's stated constant on a wide grid, in log space."""
    ex = law.exposure
    for j in range(len(law.levels)):
        c, s = ex.center(j), ex.scale(j)
        grid = c + s * np.sinh(np.linspace(-12.0, 12.0, 4001))
        lo, hi = ex.window(j)
        grid = grid[(grid > lo - abs(delta)) & (grid < hi + abs(delta))]
        num, den = ex.logdensity(grid - delta, j), ex.logdensity(grid, j)
        bad = np.isfinite(num) & ~np.isfinite(den)
        if np.any(bad):
            return f"level {law.levels[j]:g}: f(a − δ) > 0 = f(a) at a = {grid[bad][0]:.4g}"
        ok = np.isfinite(den)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ratio = np.exp(np.where(ok, num - den, -np.inf))
        if np.max(ratio) > M * (1.0 + 1e-9):
            return f"level {law.levels[j]:g}: ratio {np.max(ratio):.6g} exceeds the stated {M:.6g}"
    return None


def _paths(law: ShiftLaw, s_fn: Callable, s_bound: float, delta: float):
    def affine(t: float):
        if 1.0 - abs(t) * s_bound <= 0.0:
            return None
        return law.with_tilt(lambda y, a, lv, _t=t: 1.0 + _t * s_fn(y, a, lv),
                             f"{law.label}+affine")

    def exp_tilt(t: float):
        z = law.expect(lambda y, a, lv, _t=t: np.exp(_t * s_fn(y, a, lv)), delta)
        if not math.isfinite(z) or z <= 0.0:
            return None
        return law.with_tilt(lambda y, a, lv, _t=t, _z=z: np.exp(_t * s_fn(y, a, lv)) / _z,
                             f"{law.label}+tilt")
    return (("affine", affine), ("exp_tilt", exp_tilt))


# ---------------------------------------------------------------------------
# The verifier
# ---------------------------------------------------------------------------
def verify_shift_continuous(
    spec: ProblemSpec,
    candidate: IRNode,
    *,
    laws: Optional[Sequence[ShiftLaw]] = None,
    deltas: Optional[Sequence[Fraction]] = None,
    steps: Sequence[float] = _STEPS,
    tol: float = 1e-6,
) -> ContinuousResult:
    """Try to refute ``candidate`` as the EIF of the continuous shifted-policy mean.

    Raises ``ValueError`` for a ``steps`` sequence too short to classify."""
    _require_classifiable_steps(steps)
    if spec.estimand.kind != "shifted_policy_mean":
        return ContinuousResult(status="UNSUPPORTED",
                                reason="not the continuous shifted-policy mean")
    p = spec.estimand.params
    roles = {"y": p["outcome"], "a": p["treatment"], "l": p["covariate"]}
    order = tuple(c for c in spec.model.observation if c in (roles["a"], roles["l"]))
    head = ("f_" + "_".join(order), order)
    dname = spec.shift_parameter()
    if deltas is None:
        deltas = SYMBOLIC_FAMILY if p["delta_symbolic"] else (p["delta"],)
    laws = list(laws) if laws is not None else default_shift_laws(spec)
    res = ContinuousResult(status="PASS", paths=("affine", "exp_tilt"),
                           laws=tuple(law.label for law in laws),
                           step_sizes=tuple(f"{h:g}" for h in steps),
                           quadrature_nodes=(_A_NODES, _A_NODES_FINE))
    if p["delta_symbolic"]:
        res.warnings.append(
            f"δ is symbolic; the identity was tested at δ ∈ {[str(d) for d in deltas]} "
            f"(every member must pass)")
    classes: List[str] = []
    tested = 0
    any_valid = False
    for d in deltas:
        delta = float(d)
        if dname is None and delta != 0.0:
            _worsen(res, "NUMERICAL_ERROR",
                    f"the specification's δ is 0, so there is no shift parameter to "
                    f"bind the tested δ = {d} to")
            return res
        # The laws are NOT stretched with |δ|: the outcome model has a fixed scale, and
        # stretched exposures make its features sharp against the quadrature, so the
        # drift would grow with δ. Large shifts are handled by the rule
        # instead -- the window covers its δ-translate and both mass centres are cuts.
        for law in laws:
            tag = f"{law.label} @ δ = {d}"
            M, why = law.exposure.domination(delta)
            if M is None:
                res.warnings.append(f"[{tag}] skipped: the law violates the domination "
                                    f"hypothesis -- {why}")
                continue
            bad = _check_domination(law, delta, M)
            if bad is not None:
                _worsen(res, "NUMERICAL_ERROR")
                res.failures.append(f"[{tag}] stated domination constant is wrong: {bad}")
                continue
            mass_err = abs(law.mass(delta) - 1.0)
            res.max_mass_error = max(res.max_mass_error, mass_err)
            if mass_err > 1e-10:
                _worsen(res, "NUMERICAL_ERROR")
                res.failures.append(f"[{tag}] quadrature mass {1.0 + mass_err!r}")
                continue
            try:
                psi0 = psi_shift(law, delta)
                psi_fine = psi_shift(law, delta, _A_NODES_FINE)
            except LawOutsideDomain as exc:
                # Ψ ITSELF undefined at this law (θ not identified): a skip.
                res.warnings.append(f"[{tag}] skipped: {exc}")
                continue
            params = {spec.estimand.parameter_name: psi0}
            if dname is not None:
                params[dname] = delta
            try:
                ev = _evaluate(candidate, law, roles, head, params, delta, _A_NODES)
                ev_fine = _evaluate(candidate, law, roles, head, params, delta,
                                    _A_NODES_FINE)
            except LawOutsideDomain as exc:
                # Before its parent class, which would otherwise catch it. This law has
                # passed the domination check at this δ, so the support's δ-translate
                # lies in the support, and there the EIF reads m only at identified
                # points: (A, L) and (A + δ, L) at the observation, and the translated
                # law's own draws. A read outside the support is the CANDIDATE's defect,
                # not the law's: a FAIL, not a skip.
                _worsen(res, "FAIL")
                res.failures.append(
                    f"[{tag}] the candidate reads a value outside the treatment's support "
                    f"at a law satisfying the hypotheses; the EIF reads only identified "
                    f"quantities there ({exc})")
                continue
            except ContinuousVerifierError as exc:
                # A refutation found on an earlier law is kept, together with
                # its account; the reason is not overwritten.
                _worsen(res, "UNSUPPORTED", str(exc))
                return res
            if ev is None or ev_fine is None:
                _worsen(res, "NUMERICAL_ERROR")
                res.failures.append(f"[{tag}] φ is not finite at some quadrature point")
                continue
            tested += 1
            phi_mean, weighted = ev
            drift = max(abs(psi_fine - psi0), abs(ev_fine[0] - phi_mean))
            res.max_quadrature_drift = max(res.max_quadrature_drift, drift)
            if drift > tol * 1e-2:
                _worsen(res, "UNSTABLE")
                res.failures.append(f"[{tag}] quadrature drift {drift:.3e} between "
                                    f"{_A_NODES} and {_A_NODES_FINE} nodes per piece")
            res.max_mean_zero_error = max(res.max_mean_zero_error, abs(phi_mean))
            if abs(phi_mean) > tol:
                _worsen(res, "FAIL")
                res.failures.append(f"[{tag}] E_P[φ] = {phi_mean:.3e}")
                continue
            for s_name, h in _SCORES:
                eh = law.expect(h, delta)

                def s_fn(y, a, lv, _h=h, _e=eh):
                    return _h(y, a, lv) - _e
                target = weighted(s_fn)
                s_bound = 2.0 * _score_bound(law, h, delta)
                for path_name, path in _paths(law, s_fn, s_bound, delta):
                    res.n_directions += 1
                    ests, invalid = _fd_sequence(lambda q, _d=delta: psi_shift(q, _d),
                                                 path, psi0, steps)
                    res.n_invalid_paths += invalid
                    errs = [abs(e - target) for e in ests if e is not None]
                    if not errs:
                        continue
                    any_valid = True
                    res.max_derivative_error = max(res.max_derivative_error, min(errs))
                    res.max_relative_error = max(res.max_relative_error,
                                                 min(errs) / max(1.0, abs(target)))
                    verdict = _classify_sequence(errs, tol)
                    # "roundoff" means a step-invariant error between tol and 1000·tol.
                    # Here the noise is MEASURED: the quadrature drift, amplified by
                    # the finite difference. An error that does not shrink with the
                    # step and stands far above that floor is a wrong candidate, not
                    # round-off (without the floor a 1.001-scaled candidate would pass).
                    floor = 10.0 * max(drift, 1e-15) / min(steps)
                    if verdict == "roundoff" and min(errs) > floor:
                        verdict = "plateau"
                    classes.append(verdict)
                    if verdict == "plateau":
                        _worsen(res, "FAIL")
                        res.failures.append(
                            f"[{tag}] score {s_name}, {path_name}: d/dt Ψ = {ests[-1]!r} "
                            f"vs E[φ s] = {target!r} (error {min(errs):.3e} does not shrink "
                            f"with the step; noise floor {floor:.1e})")
    if res.status == "PASS" and tested == 0:
        res.status = "UNSUPPORTED"
        res.reason = ("no law satisfied the domination hypothesis with θ identified at "
                      "the tested δ, so nothing was tested")
    # The shared layer's gates (numeric_continuous), and PASS only when every tested
    # direction CONVERGED.
    if res.status == "PASS" and not any_valid:
        res.status = "INVALID_PATH"
        res.reason = ("no admissible perturbation existed at any step size on any law; "
                      "nothing was actually tested")
    elif res.status == "PASS" and any(c != "converged" for c in classes):
        res.status = "UNSTABLE"
        res.reason = ("in some direction the finite-difference error did not reach "
                      "tolerance at the smallest step size (it was still decreasing, or "
                      "flat at the quadrature noise floor), so the limit was not "
                      "established")
    res.converged = res.status == "PASS"
    return res


_RANK = {"PASS": 0, "INVALID_PATH": 1, "UNSTABLE": 2, "UNSUPPORTED": 3,
         "NUMERICAL_ERROR": 4, "FAIL": 5}


def _worsen(res: ContinuousResult, status: str, reason: Optional[str] = None) -> None:
    """A status only ever gets worse: a refutation on one law is never overwritten by a
    later numerical error or an unsupported node -- and neither is
    its account. ``reason`` is recorded only when ``status`` is strictly worse than the
    current one; a later error that does not decide the status is kept as a warning
    instead."""
    if _RANK[status] > _RANK.get(res.status, 0):
        res.status = status
        if reason is not None:
            res.reason = reason
    elif reason is not None:
        res.warnings.append(f"(the status stays {res.status}) {reason}")


def _score_bound(law: ShiftLaw, h: Callable, delta: float) -> float:
    out = 0.0
    for j, lv in enumerate(law.levels):
        a, _ = law.rule(j, delta)
        y = law._y(a, np.full(a.shape, lv))
        out = max(out, float(np.max(np.abs(h(y, np.broadcast_to(a[:, None], y.shape),
                                              np.full(y.shape, lv))))))
    return out


def _evaluate(candidate: IRNode, law: ShiftLaw, roles: Dict[str, str],
              head: Tuple[str, Tuple[str, ...]], params: Dict[str, float], delta: float,
              n: int):
    """``(E_P[φ], s ↦ E_P[φ s])`` at the base law, or ``None`` if φ is not finite.

    φ is evaluated once on the Gauss–Hermite × Gauss–Legendre points; the rule is
    split at the kinks of ``g`` AND of ``g(· − δ)``, where the ratio is kinked."""
    ctx = _Ctx(law, roles, head, params, delta, n)
    blocks = []
    for j, lv in enumerate(law.levels):
        a, w = law.rule(j, delta, n)
        y = law._y(a, np.full(a.shape, lv))
        A = np.broadcast_to(a[:, None], y.shape)
        Lv = np.full(y.shape, lv)
        pts = {roles["y"]: y, roles["a"]: A, roles["l"]: Lv}
        phi = np.broadcast_to(np.asarray(eval_shift_ir(candidate, pts, ctx), dtype=float),
                              y.shape)
        if not np.all(np.isfinite(phi)):
            return None
        wt = (w * law.joint_density(a, j))[:, None] * _GH_W[None, :]
        blocks.append((y, A, Lv, phi, wt))
    mean = float(sum(np.sum(wt * phi) for _, _, _, phi, wt in blocks))

    def weighted(s_fn: Callable) -> float:
        return float(sum(np.sum(wt * phi * s_fn(y, A, Lv)) for y, A, Lv, phi, wt in blocks))
    return mean, weighted
