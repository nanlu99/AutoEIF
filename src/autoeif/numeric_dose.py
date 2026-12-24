"""Independent numerical falsification of the stochastic dose-response surrogate.

``ψ(P) = ∫∫ μ_P(a, l) ϖ_P(a) p_P(l) da dν(l)`` (Kennedy, Ma, McHugh & Small
2017, Theorem 1): a CONTINUOUS treatment ``A``, a discrete covariate ``L``,
``μ_P(a, l) = E_P[Y | A = a, L = l]``, ``p_P`` the pmf of ``L`` and the intervention
density ``ϖ_P``, the marginal density of ``A`` under the SAME law -- so it moves
along every path. No other layer carries it: a finite law has no Lebesgue
density for ``ϖ`` (the discrete layer declares itself inapplicable), and a grid on
``A`` would turn ``ϖ`` into a pmf.

So the laws here are CONTINUOUS and POINTWISE, on a COMPACT treatment support, the
setting of Kennedy et al.'s own conditions. ``L`` takes finitely many levels with a
pmf; given ``L = l``, ``A`` has a closed-form density ``π(a | l)`` on an interval
``[lo, hi]`` shared by every level; given ``(A, L) = (a, l)``, ``Y`` is Gaussian with
a closed-form mean and spread. A path tilts the law pointwise (affine ``1 + t·s``,
exponential ``e^{t·s} / E e^{t·s}``, ``s`` bounded and centred), so the joint density,
``ϖ``, ``p`` and ``μ`` all move with it:

* ``f_t(a, l) = f(a, l) E[w_t | a, l]``, ``μ_t(a, l) = E[Y w_t | a, l] / E[w_t | a, l]``
  (Gauss–Hermite in ``Y``);
* ``ϖ_t(a) = Σ_l f_t(a, l)``, ``p_t(l) = ∫ f_t(a, l) da``;
* ``Ψ(P_t) = Σ_l ∫ μ_t(a, l) ϖ_t(a) p_t(l) da`` -- the target's DEFINITION.

The candidate is the IR the derivation returned, evaluated generically
(:func:`eval_dose_ir`): the joint density ``f(A, L)``, the marginal densities
``ϖ(A)`` and ``p(L)``, ``E[Y | σ(A, L)]``, and the three modified-measure integrals
``T_L``, ``T_A`` and ``ψ`` evaluated AS WRITTEN -- each redrawn coordinate integrated
against the base law's own marginal, each held coordinate read at the observation.
That the candidate's ``ψ`` and the definition's agree is part of what ``E_P[φ] = 0``
tests.

Kennedy et al.'s conditions are checked, not assumed. Each exposure family states
its positivity constant ``π_min`` (``π(a | l) ≥ π_min`` on the shared compact
support) and a bound ``K ≥ ϖ``, or why it has none. The statement is cross-checked
on a grid, and a wrong one is a ``NUMERICAL_ERROR``. A law that violates either
condition -- a whole-line treatment, a density vanishing at the edge of its
support, an unbounded ``ϖ``, supports that differ across levels -- is SKIPPED with
the reason: it lies outside the certificate's hypotheses (``DoseLaw``), so it is
neither evidence nor a counterexample. Quadrature is Gauss–Legendre on the
support, split at every kink of every level's density and of the outcome model;
the drift between two node counts is measured and sets the noise floor below
which a derivative error counts as round-off. Nothing here reads the derivation.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .ir import (
    Add,
    CondExp,
    Const,
    Density,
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

__all__ = ["ContinuousDoseLaw", "OutcomeModel", "LinearTilt", "TruncatedExponential",
           "BumpOnFloor", "KinkedTent", "WholeLine", "EdgeVanishing", "UnboundedVarpi",
           "MismatchedSupports", "default_dose_laws", "witness_law", "psi_dose",
           "eval_dose_ir", "verify_dose_continuous"]

# One assignment per name: numpy 2.2's stubs (Python 3.10) widen the quotient's
# shape type, so re-binding _GH_W fails type checking there (as in numeric_shift).
_GH_X, _GH_W_RAW = np.polynomial.hermite.hermgauss(40)
_GH_W = _GH_W_RAW / math.sqrt(math.pi)        # E[h(Z)], Z ~ N(0, 1)
_A_NODES = 48                                 # Gauss–Legendre nodes per piece
_A_NODES_FINE = 72                            # the rule the drift check compares to
_MAX_PIECE = 0.5                              # widest piece the rule integrates in one go

#: The shared step sequence and two more halvings. The central difference's O(h²)
#: truncation is the binding error here, not round-off: it falls by 4x per halving,
#: while the quadrature drift (near machine precision) keeps the round-off at the
#: smallest step far below the tolerance; a wrong candidate still plateaus.
_DOSE_STEPS = _STEPS + (6.25e-4, 3.125e-4)


# ---------------------------------------------------------------------------
# Exposure families: A | L = l_j
# ---------------------------------------------------------------------------
class _Exposure:
    """``A | L = l_j``: a closed-form density, zero off its support.

    ``kennedy()`` states Kennedy et al.'s two conditions for the family:
    ``(π_min, K, why)`` with ``π(a | l_j) ≥ π_min > 0`` for every ``a`` in the shared
    compact support and every level, and ``ϖ ≤ K`` everywhere -- or ``(None, None,
    why)`` when the family violates one. The statement is cross-checked, never
    trusted.
    """

    def density(self, a: np.ndarray, j: int) -> np.ndarray:
        raise NotImplementedError

    def support(self, j: int) -> Tuple[float, float]:
        raise NotImplementedError

    def breaks(self, j: int) -> Tuple[float, ...]:
        return ()

    def kennedy(self) -> Tuple[Optional[float], Optional[float], str]:
        raise NotImplementedError

    def in_support(self, a: np.ndarray, j: int) -> np.ndarray:
        lo, hi = self.support(j)
        return (a >= lo) & (a <= hi)


def _on(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (a >= lo) & (a <= hi)


class LinearTilt(_Exposure):
    """``π(a | l_j) = (1 + s_j u)/w`` on ``[lo, hi]``, ``u = (2a − lo − hi)/w ∈ [−1, 1]``,
    ``w = hi − lo``, ``|s_j| < 1``. At ``[0, 1]`` with slopes ``∓1/2`` this is the Lean
    witness's ``3/2 − a`` and ``1/2 + a`` (``StochasticDoseResponseWitness.lean``,
    ``witness_kennedy``)."""

    def __init__(self, lo: float, hi: float, slopes: Sequence[float]):
        self.lo, self.hi, self.slopes = float(lo), float(hi), tuple(map(float, slopes))

    def density(self, a, j):
        a = np.asarray(a, dtype=float)
        w = self.hi - self.lo
        u = (2.0 * a - self.lo - self.hi) / w
        return np.where(_on(a, self.lo, self.hi), (1.0 + self.slopes[j] * u) / w, 0.0)

    def support(self, j):
        return (self.lo, self.hi)

    def kennedy(self):
        w = self.hi - self.lo
        if any(abs(s) >= 1.0 for s in self.slopes):
            return (None, None, "a slope |s| ≥ 1 makes π(· | l) vanish (or turn negative) "
                                "at an edge of the support: no π_min > 0")
        return (min(1.0 - abs(s) for s in self.slopes) / w,
                max(1.0 + abs(s) for s in self.slopes) / w,
                "linear tilt: π ∈ [(1 − |s|)/w, (1 + |s|)/w] on the support")


class TruncatedExponential(_Exposure):
    """``π(a | l_j) ∝ e^{β_j a}`` on ``[lo, hi]``: smooth, bounded above and below."""

    def __init__(self, lo: float, hi: float, rates: Sequence[float]):
        self.lo, self.hi, self.rates = float(lo), float(hi), tuple(map(float, rates))

    def _norm(self, j):
        b, w = self.rates[j], self.hi - self.lo
        return w if b == 0.0 else math.expm1(b * w) / b

    def density(self, a, j):
        a = np.asarray(a, dtype=float)
        b = self.rates[j]
        val = np.exp(b * (np.clip(a, self.lo, self.hi) - self.lo)) / self._norm(j)
        return np.where(_on(a, self.lo, self.hi), val, 0.0)

    def support(self, j):
        return (self.lo, self.hi)

    def kennedy(self):
        ends = [float(self.density(np.array([x]), j)[0])
                for j in range(len(self.rates)) for x in (self.lo, self.hi)]
        return (min(ends), max(ends), "exponential tilt: π is monotone, so its extremes "
                                      "are at the ends of the support")


def _phi(x):
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _Phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


class BumpOnFloor(_Exposure):
    """``π(a | l_j) = (1 − w_j)/W + w_j N(c_j, s_j²)``-truncated-to-``[lo, hi]``: a uniform
    floor (``W = hi − lo``) under a Gaussian bump, so ``π ≥ (1 − w_j)/W``."""

    def __init__(self, lo: float, hi: float, weights: Sequence[float],
                 centers: Sequence[float], scales: Sequence[float]):
        self.lo, self.hi = float(lo), float(hi)
        self.weights, self.centers = tuple(map(float, weights)), tuple(map(float, centers))
        self.scales = tuple(map(float, scales))

    def _z(self, j):
        c, s = self.centers[j], self.scales[j]
        return _Phi((self.hi - c) / s) - _Phi((self.lo - c) / s)

    def density(self, a, j):
        a = np.asarray(a, dtype=float)
        W = self.hi - self.lo
        w, c, s = self.weights[j], self.centers[j], self.scales[j]
        val = (1.0 - w) / W + w * _phi((a - c) / s) / (s * self._z(j))
        return np.where(_on(a, self.lo, self.hi), val, 0.0)

    def support(self, j):
        return (self.lo, self.hi)

    def kennedy(self):
        W = self.hi - self.lo
        n = len(self.weights)
        return (min((1.0 - self.weights[j]) / W for j in range(n)),
                max((1.0 - self.weights[j]) / W
                    + self.weights[j] / (self.scales[j] * math.sqrt(2.0 * math.pi) * self._z(j))
                    for j in range(n)),
                "uniform floor (1 − w)/W under a truncated Gaussian bump")


class KinkedTent(_Exposure):
    """``π(a | l_j) ∝ 1 + h_j (1 − |a − m_j|/r_j)_+`` on ``[lo, hi]``: piecewise linear,
    kinked at ``m_j − r_j``, ``m_j``, ``m_j + r_j`` (each tent inside the support)."""

    def __init__(self, lo: float, hi: float, peaks: Sequence[float], radius: float,
                 heights: Sequence[float]):
        self.lo, self.hi, self.peaks = float(lo), float(hi), tuple(map(float, peaks))
        self.r, self.heights = float(radius), tuple(map(float, heights))
        for m in self.peaks:
            if not (self.lo <= m - self.r and m + self.r <= self.hi):
                raise ValueError("each tent must lie inside the support")

    def _c(self, j):
        return 1.0 / ((self.hi - self.lo) + self.heights[j] * self.r)

    def density(self, a, j):
        a = np.asarray(a, dtype=float)
        tent = np.maximum(0.0, 1.0 - np.abs(a - self.peaks[j]) / self.r)
        return np.where(_on(a, self.lo, self.hi),
                        self._c(j) * (1.0 + self.heights[j] * tent), 0.0)

    def support(self, j):
        return (self.lo, self.hi)

    def breaks(self, j):
        m = self.peaks[j]
        return (m - self.r, m, m + self.r)

    def kennedy(self):
        n = len(self.peaks)
        return (min(self._c(j) for j in range(n)),
                max(self._c(j) * (1.0 + self.heights[j]) for j in range(n)),
                "floor c under a tent of height c·h")


class WholeLine(_Exposure):
    """Logistic location family on the WHOLE line: violates positivity
    (``not_full_support``)."""

    def __init__(self, locs: Sequence[float], scales: Sequence[float]):
        self.locs, self.scales = tuple(map(float, locs)), tuple(map(float, scales))

    def density(self, a, j):
        z = np.abs((np.asarray(a, dtype=float) - self.locs[j]) / self.scales[j])
        return np.exp(-z - 2.0 * np.log1p(np.exp(-z))) / self.scales[j]

    def support(self, j):
        return (-math.inf, math.inf)

    def kennedy(self):
        return (None, None,
                "the treatment's support is the whole line, where no π_min > 0 can bound "
                "π(· | l) below: under Kennedy et al.'s positivity the support has "
                "Lebesgue measure at most 1/π_min (support_volume_le, not_full_support). "
                "Cauchy and Gaussian treatment laws are of this kind "
                "(cauchy_not_doseLaw); the formula may still be the influence function "
                "there, but outside the certificate's hypotheses")


class EdgeVanishing(_Exposure):
    """``π(a | l_j) ∝ (a − lo)^α (hi − a)^α`` (a Beta(α + 1, α + 1) shape): vanishes at
    both edges of the support, so positivity fails there."""

    def __init__(self, lo: float, hi: float, alpha: float = 1.0):
        self.lo, self.hi, self.alpha = float(lo), float(hi), float(alpha)

    def density(self, a, j):
        a = np.asarray(a, dtype=float)
        w, al = self.hi - self.lo, self.alpha
        u = np.clip((a - self.lo) / w, 0.0, 1.0)
        norm = math.gamma(al + 1) ** 2 / math.gamma(2 * al + 2)
        return np.where(_on(a, self.lo, self.hi), (u * (1 - u)) ** al / (norm * w), 0.0)

    def support(self, j):
        return (self.lo, self.hi)

    def kennedy(self):
        return (None, None,
                "π(a | l) → 0 at the edges of the treatment support, where ϖ(a) > 0 "
                "arbitrarily close by: no π_min > 0 bounds it below, so Kennedy et "
                "al.'s Assumption 2 fails (as for a Beta(2, 2) treatment)")


class UnboundedVarpi(_Exposure):
    """The Lean counterexample's shape: ``π(a | l_0) = 1`` and ``π(a | l_1) = a^{−1/2}/2``
    on ``(0, 1)``. Positivity holds (``π ≥ 1/2``), but ``ϖ`` is unbounded near 0."""

    def density(self, a, j):
        a = np.asarray(a, dtype=float)
        inside = (a > 0.0) & (a < 1.0)
        if j == 0:
            return np.where(inside, 1.0, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(inside, 0.5 / np.sqrt(np.where(inside, a, 1.0)), 0.0)

    def support(self, j):
        return (0.0, 1.0)

    def kennedy(self):
        return (None, None,
                "ϖ is unbounded near a = 0 (a component a^(−1/2)/2), so the bounded "
                "treatment density varpi_bdd fails although positivity holds (π ≥ 1/2); "
                "positivity alone does not make the candidate square-integrable "
                "(weak_hypotheses_insufficient, weak_X_violates_varpi_bdd)")


class MismatchedSupports(_Exposure):
    """Uniform on a DIFFERENT interval at each level: at a treatment value one level
    reaches and another does not, ``π(a | l) = 0`` while ``ϖ(a) > 0``."""

    def __init__(self, intervals: Sequence[Tuple[float, float]]):
        self.intervals = tuple((float(lo), float(hi)) for lo, hi in intervals)

    def density(self, a, j):
        a = np.asarray(a, dtype=float)
        lo, hi = self.intervals[j]
        return np.where(_on(a, lo, hi), 1.0 / (hi - lo), 0.0)

    def support(self, j):
        return self.intervals[j]

    def kennedy(self):
        return (None, None,
                "the levels' treatment supports differ, so π(a | l) = 0 for some level at "
                "treatment values where ϖ(a) > 0: no π_min > 0, and ψ reads the "
                "regression where it is not identified")


# ---------------------------------------------------------------------------
# The law
# ---------------------------------------------------------------------------
class OutcomeModel:
    """``Y | A = a, L = l ~ N(μ(a, l), σ(a, l)²)``, both in closed form; ``breaks`` are
    the treatment values where ``μ`` or ``σ`` is not smooth."""

    def __init__(self, mu: Callable, sigma: Callable, breaks: Sequence[float] = ()):
        self.mu, self.sigma, self.breaks = mu, sigma, tuple(map(float, breaks))


class ContinuousDoseLaw:
    """A law of ``(L, A, Y)``, possibly tilted along a path (``tilt`` is ``dP_t/dP``)."""

    def __init__(self, label: str, levels: Sequence[float], pmf: Sequence[float],
                 exposure: _Exposure, outcome: OutcomeModel, *,
                 tilt: Optional[Callable] = None):
        self.label = label
        self.levels = tuple(float(v) for v in levels)
        self.pmf = tuple(float(v) for v in pmf)
        self.exposure, self.outcome, self.tilt = exposure, outcome, tilt

    def with_tilt(self, tilt: Callable, label: str) -> "ContinuousDoseLaw":
        return ContinuousDoseLaw(label, self.levels, self.pmf, self.exposure, self.outcome,
                                 tilt=tilt)

    # -- Y | A, L, at any point -------------------------------------------------
    def _y(self, a: np.ndarray, lv: np.ndarray) -> np.ndarray:
        mu, sd = self.outcome.mu(a, lv), self.outcome.sigma(a, lv)
        mu = np.broadcast_to(np.asarray(mu, dtype=float), np.shape(a))
        sd = np.broadcast_to(np.asarray(sd, dtype=float), np.shape(a))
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
        return np.asarray(np.broadcast_to(v, y.shape), dtype=float) @ _GH_W

    def joint_density(self, a: np.ndarray, j: int) -> np.ndarray:
        """``f(a, l_j) = P(L = l_j) π(a | l_j)`` at the BASE law."""
        return self.pmf[j] * self.exposure.density(a, j)

    def varpi(self, a: np.ndarray) -> np.ndarray:
        """``ϖ(a) = Σ_l f(a, l)``, the treatment's marginal density at the BASE law."""
        a = np.asarray(a, dtype=float)
        return sum((self.joint_density(a, j) for j in range(len(self.levels))),
                   np.zeros(a.shape))

    def support(self) -> Tuple[float, float]:
        """The union of the levels' supports (the integration range)."""
        sup = [self.exposure.support(j) for j in range(len(self.levels))]
        return min(s[0] for s in sup), max(s[1] for s in sup)

    # -- quadrature on the a-line -------------------------------------------------
    def rule(self, n: int = _A_NODES) -> Tuple[np.ndarray, np.ndarray]:
        """Gauss–Legendre nodes and weights for Lebesgue measure on the support, split at
        every kink of every level's density, of the outcome model and at the levels'
        support ends, with no piece wider than ``_MAX_PIECE``."""
        lo, hi = self.support()
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ContinuousVerifierError("the treatment support is not compact; this "
                                          "layer integrates over a compact support only")
        cuts = set(self.outcome.breaks)
        for j in range(len(self.levels)):
            cuts |= set(self.exposure.breaks(j)) | set(self.exposure.support(j))
        edges = [lo] + sorted(c for c in cuts if lo < c < hi) + [hi]
        x, w = np.polynomial.legendre.leggauss(n)
        nodes, weights = [], []
        for al, be in zip(edges[:-1], edges[1:]):
            parts = max(1, int(math.ceil((be - al) / _MAX_PIECE)))
            for i in range(parts):
                p0 = al + (be - al) * i / parts
                p1 = al + (be - al) * (i + 1) / parts
                nodes.append(0.5 * (p1 - p0) * x + 0.5 * (p1 + p0))
                weights.append(0.5 * (p1 - p0) * w)
        return np.concatenate(nodes), np.concatenate(weights)

    def mass(self, n: int = _A_NODES) -> float:
        a, w = self.rule(n)
        return float(sum(np.dot(w, self.joint_density(a, j)) for j in range(len(self.levels))))

    def expect(self, fn: Callable, n: int = _A_NODES) -> float:
        """``E_base[fn(Y, A, L)]``."""
        a, w = self.rule(n)
        total = 0.0
        for j, lv in enumerate(self.levels):
            total += float(np.dot(w * self.joint_density(a, j),
                                  self.cond(fn, a, np.full(a.shape, lv), tilted=False)))
        return total


def psi_dose(law: ContinuousDoseLaw, n: int = _A_NODES) -> float:
    """``Ψ(P) = Σ_l ∫ μ(a, l) ϖ(a) p(l) da`` -- the DEFINITION, under the (possibly
    tilted) law: ``ϖ`` and ``p`` are that law's own marginals."""
    a, w = law.rule(n)
    ones = []
    for j, lv in enumerate(law.levels):
        ones.append(law.cond(lambda y, aa, ll: np.ones_like(y), a, np.full(a.shape, lv)))
    f_t = [law.joint_density(a, j) * ones[j] for j in range(len(law.levels))]
    varpi_t = sum(f_t, np.zeros(a.shape))
    total = 0.0
    for j, lv in enumerate(law.levels):
        p_t = float(np.dot(w, f_t[j]))
        mu_t = law.cond(lambda y, aa, ll: y, a, np.full(a.shape, lv)) / ones[j]
        total += p_t * float(np.dot(w * varpi_t, mu_t))
    return total


# ---------------------------------------------------------------------------
# The candidate, evaluated generically
# ---------------------------------------------------------------------------
class _Ctx:
    def __init__(self, law: ContinuousDoseLaw, roles: Dict[str, str],
                 joint: Tuple[str, Tuple[str, ...]], params: Dict[str, float], n: int):
        self.law, self.roles, self.params, self.n = law, roles, params, n
        self.joint_head, self.order = joint
        self.marg = {f"f_{roles['a']}": roles["a"], f"f_{roles['l']}": roles["l"]}


def _level_index(law: ContinuousDoseLaw, lv: np.ndarray) -> np.ndarray:
    idx = np.full(np.shape(lv), -1, dtype=int)
    for j, v in enumerate(law.levels):
        idx[np.isclose(lv, v, rtol=0.0, atol=1e-12)] = j
    if np.any(idx < 0):
        raise ContinuousVerifierError("a covariate argument is not one of the law's levels")
    return idx


def _joint(ctx: _Ctx, a, lv) -> np.ndarray:
    a, lv = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(lv, dtype=float))
    idx = _level_index(ctx.law, lv)
    out = np.zeros(a.shape)
    for j in range(len(ctx.law.levels)):
        m = idx == j
        if np.any(m):
            out[m] = ctx.law.joint_density(a[m], j)
    return out


def _cond_at(ctx: _Ctx, body: IRNode, a, lv) -> np.ndarray:
    """``E[body | A = a, L = l]`` under the base law -- only where it is identified."""
    a, lv = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(lv, dtype=float))
    idx = _level_index(ctx.law, lv)
    for j in range(len(ctx.law.levels)):
        m = idx == j
        if np.any(m) and not np.all(ctx.law.exposure.in_support(a[m], j)):
            raise LawOutsideDomain(
                "a conditional expectation is read at a treatment value outside the "
                "support of that level: not identified")
    r = ctx.roles
    y = ctx.law._y(a, lv)
    pts = {r["y"]: y, r["a"]: np.broadcast_to(a[..., None], y.shape),
           r["l"]: np.broadcast_to(lv[..., None], y.shape)}
    val = np.broadcast_to(np.asarray(eval_dose_ir(body, pts, ctx), dtype=float), y.shape)
    return val @ _GH_W


def _draw(ctx: _Ctx, law) -> Tuple[Tuple[str, ...], List[np.ndarray], np.ndarray]:
    """One redraw law as a quadrature rule: ``(coords, [values per coord], weights)``,
    each redrawn coordinate integrated against the BASE law's own density."""
    r = ctx.roles
    if any(s is not None for s in law.shifts):
        raise ContinuousVerifierError(f"a shifted redraw {law.serialize()} is not this "
                                      f"estimand's measure")
    by = dict(zip(law.coords, law.measures))
    if law.head == f"f_{r['a']}" and law.coords == (r["a"],) and by[r["a"]] == "Lebesgue":
        a, w = ctx.law.rule(ctx.n)
        return (r["a"],), [a], w * ctx.law.varpi(a)
    if law.head == f"f_{r['l']}" and law.coords == (r["l"],) and by[r["l"]] == "counting":
        return (r["l"],), [np.array(ctx.law.levels)], np.array(ctx.law.pmf)
    if (law.head == ctx.joint_head and set(law.coords) == {r["a"], r["l"]}
            and by[r["a"]] == "Lebesgue" and by[r["l"]] == "counting"):
        a, w = ctx.law.rule(ctx.n)
        aa = np.repeat(a, len(ctx.law.levels))
        ll = np.tile(np.array(ctx.law.levels), len(a))
        ww = np.repeat(w, len(ctx.law.levels)) * _joint(ctx, aa, ll)
        return (r["a"], r["l"]), [aa, ll], ww
    raise ContinuousVerifierError(f"no ground truth for the redraw law {law.serialize()}")


def _redraw_integral(ctx: _Ctx, node: ModifiedMeasureIntegral,
                     pts: Dict[str, np.ndarray]) -> np.ndarray:
    """``∫ integrand dQ`` with ``Q`` the product of the node's laws, the held
    coordinates read at the current points. Evaluated on the DISTINCT held values,
    the redraw grid vectorised, then broadcast back."""
    coords: List[str] = []
    values: List[np.ndarray] = []
    weights = np.ones(1)
    for law in node.laws:
        cs, vs, w = _draw(ctx, law)
        G0, G1 = weights.size, w.size
        values = [np.repeat(v, G1) for v in values] + [np.tile(v, G0) for v in vs]
        coords += list(cs)
        weights = np.repeat(weights, G1) * np.tile(w, G0)
    held = tuple(node.fixed)
    missing = [c for c in held if c not in pts]
    if missing:
        raise ContinuousVerifierError(f"held coordinate(s) {', '.join(missing)} are not available here")
    if held:
        shape = np.broadcast_shapes(*[np.shape(pts[c]) for c in held])
        flat = np.stack([np.broadcast_to(np.asarray(pts[c], dtype=float), shape).reshape(-1)
                         for c in held], axis=1)
        uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    else:
        shape, uniq, inv = (), np.zeros((1, 0)), np.zeros(1, dtype=int)
    U, G = uniq.shape[0], weights.size
    mesh: Dict[str, np.ndarray] = {}
    for i, c in enumerate(held):
        mesh[c] = np.broadcast_to(uniq[:, i][:, None], (U, G))
    for c, v in zip(coords, values):
        mesh[c] = np.broadcast_to(v[None, :], (U, G))
    for c in ctx.roles.values():
        mesh.setdefault(c, np.full((U, G), np.nan))
    val = np.broadcast_to(np.asarray(eval_dose_ir(node.integrand, mesh, ctx), dtype=float),
                          (U, G))
    if not np.all(np.isfinite(val)):
        raise ContinuousVerifierError("the integrand reads a coordinate it neither redraws "
                                      "nor holds")
    out = (val @ weights)[np.asarray(inv).reshape(-1)]
    return out.reshape(shape) if held else np.asarray(out[0])


def _expectation(ctx: _Ctx, body: IRNode) -> float:
    r = ctx.roles
    a, w = ctx.law.rule(ctx.n)
    total = 0.0
    for j, lv in enumerate(ctx.law.levels):
        y = ctx.law._y(a, np.full(a.shape, lv))
        pts = {r["y"]: y, r["a"]: np.broadcast_to(a[:, None], y.shape),
               r["l"]: np.full(y.shape, lv)}
        inner = np.broadcast_to(np.asarray(eval_dose_ir(body, pts, ctx), dtype=float),
                                y.shape) @ _GH_W
        total += float(np.dot(w * ctx.law.joint_density(a, j), inner))
    return total


def eval_dose_ir(node: IRNode, pts: Dict[str, np.ndarray], ctx: _Ctx):
    """The IR node at the points ``pts`` (arrays of one shape, by coordinate name).

    Atoms read from the base law: the joint density head, the treatment's and the
    covariate's marginal densities, ``E[· | σ(A, L)]``, ``E[· | A = level, L]``,
    ``E_P[·]`` and a modified-measure integral against products of the base law's
    marginals (or its joint law). Anything else is refused
    (:class:`ContinuousVerifierError` -> UNSUPPORTED)."""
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
            out = out + eval_dose_ir(arg, pts, ctx)
        return out
    if isinstance(node, Mul):
        out = 1.0
        for arg in node.args:
            out = out * eval_dose_ir(arg, pts, ctx)
        return out
    if isinstance(node, Pow):
        base = np.asarray(eval_dose_ir(node.base, pts, ctx), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return base ** float(node.exp)
    if isinstance(node, Exp):
        return np.exp(eval_dose_ir(node.arg, pts, ctx))
    if isinstance(node, Indicator):
        tgt = np.asarray(eval_dose_ir(node.target, pts, ctx), dtype=float)
        return np.isclose(tgt, float(node.value), rtol=0.0, atol=1e-12).astype(float)
    if isinstance(node, Step):
        return (np.asarray(eval_dose_ir(node.arg, pts, ctx)) >= 0).astype(float)
    if isinstance(node, StrictStep):
        return (np.asarray(eval_dose_ir(node.arg, pts, ctx)) > 0).astype(float)
    if isinstance(node, Density):
        at = np.asarray(eval_dose_ir(node.at, pts, ctx), dtype=float)
        if node.coord == r["a"]:
            return ctx.law.varpi(at)
        if node.coord == r["l"]:
            return np.asarray(ctx.law.pmf)[_level_index(ctx.law, at)]
        raise ContinuousVerifierError(f"no ground truth for the marginal density of "
                                      f"{node.coord!r}")
    if isinstance(node, Nuisance):
        if node.name != ctx.joint_head or len(node.args) != len(ctx.order):
            raise ContinuousVerifierError(f"no ground truth for nuisance {node.name!r}")
        vals = {c: eval_dose_ir(arg, pts, ctx) for c, arg in zip(ctx.order, node.args)}
        return _joint(ctx, vals[r["a"]], vals[r["l"]])
    if isinstance(node, CondExp):
        if tuple(node.given) != tuple(sorted((r["a"], r["l"]))):
            raise ContinuousVerifierError(f"E[· | σ({', '.join(node.given)})] is not modelled")
        return _cond_at(ctx, node.body, pts[r["a"]], pts[r["l"]])
    if isinstance(node, EventCondExp):
        ev = dict(node.events)
        if set(ev) | set(node.given) != {r["a"], r["l"]} or set(ev) & set(node.given):
            raise ContinuousVerifierError("an event regression must condition on exactly "
                                          "the treatment and the covariate")
        a_ev = eval_dose_ir(ev[r["a"]], pts, ctx) if r["a"] in ev else pts[r["a"]]
        l_ev = eval_dose_ir(ev[r["l"]], pts, ctx) if r["l"] in ev else pts[r["l"]]
        return _cond_at(ctx, node.body, np.asarray(a_ev, dtype=float),
                        np.asarray(l_ev, dtype=float))
    if isinstance(node, Expectation):
        return _expectation(ctx, node.body)
    if isinstance(node, ModifiedMeasureIntegral):
        return _redraw_integral(ctx, node, pts)
    raise ContinuousVerifierError(f"no evaluation for {type(node).__name__} in the "
                                  f"compact-support dose layer")


# ---------------------------------------------------------------------------
# Laws, scores, paths
# ---------------------------------------------------------------------------
def witness_law(noise_sd: float = 1.0) -> ContinuousDoseLaw:
    """The Lean witness's treatment law (``StochasticDoseResponseWitness.lean``, §W):
    ``P(L = 1) = 1/3``, ``π(a | 1) = 1/2 + a``, ``π(a | 0) = 3/2 − a`` on ``[0, 1]``, and
    ``m(a, l) = 1{a > 1/2} + l``, with a Gaussian noise in place of the witness's sign
    (the same regression). Hand values: ``ψ = 19/24``, ``T_L(l) = 11/24 + l``,
    ``T_A(a) = 1{a > 1/2} + 1/3``."""
    return ContinuousDoseLaw(
        "witness/linear-tilt", (0.0, 1.0), (2.0 / 3.0, 1.0 / 3.0),
        LinearTilt(0.0, 1.0, (-0.5, 0.5)),
        OutcomeModel(mu=lambda a, lv: (np.asarray(a) > 0.5).astype(float) + lv,
                     sigma=lambda a, lv: noise_sd + 0.0 * np.asarray(a),
                     breaks=(0.5,)))


def default_dose_laws(spec: ProblemSpec) -> List[ContinuousDoseLaw]:
    """Compact-support laws satisfying Kennedy et al.'s conditions, in which ``A``
    depends on ``L``: the Lean witness's linear tilt, smooth exponential tilts with
    three covariate levels, a Gaussian bump on a uniform floor, and kinked tents."""
    return [
        witness_law(),
        ContinuousDoseLaw(
            "exp-tilt/three-levels", (-1.0, 0.0, 1.0), (0.3, 0.45, 0.25),
            TruncatedExponential(-1.0, 2.0, (-0.8, 0.3, 1.1)),
            OutcomeModel(mu=lambda a, lv: np.sin(1.3 * a) + 0.4 * lv * a + 0.5 + 0.2 * lv,
                         sigma=lambda a, lv: 0.6 + 0.15 * np.cos(a + lv))),
        ContinuousDoseLaw(
            "bump-on-floor", (0.0, 1.0), (0.55, 0.45),
            BumpOnFloor(0.0, 3.0, (0.6, 0.7), (0.8, 2.1), (0.35, 0.5)),
            OutcomeModel(mu=lambda a, lv: np.tanh(a - 1.0) + 0.3 * lv * a * a + 0.4,
                         sigma=lambda a, lv: 0.8 + 0.1 * np.tanh(a - lv))),
        ContinuousDoseLaw(
            "kinked-tent/three-levels", (0.0, 1.0, 2.0), (0.2, 0.5, 0.3),
            KinkedTent(-0.5, 1.5, (0.0, 0.6, 1.1), 0.3, (2.0, 1.0, 3.0)),
            OutcomeModel(mu=lambda a, lv: np.abs(a - 0.4) + 0.5 * lv + 0.1 * a * lv,
                         sigma=lambda a, lv: 0.5 + 0.0 * np.asarray(a),
                         breaks=(0.4,))),
    ]


_SCORES: Tuple[Tuple[str, Callable], ...] = (
    ("sin(Y)", lambda y, a, lv: np.sin(y)),
    ("cos(Y)·A", lambda y, a, lv: np.cos(y) * a),
    ("A", lambda y, a, lv: a + 0.0 * y),
    ("L·A²", lambda y, a, lv: lv * a * a + 0.0 * y),
    ("exp(−Y²/2)·(A − L)", lambda y, a, lv: np.exp(-0.5 * y * y) * (a - lv)),
    ("sin(Y)·L", lambda y, a, lv: np.sin(y) * lv),
)


def _check_kennedy(law: ContinuousDoseLaw, pi_min: float, K: float) -> Optional[str]:
    """Cross-check a family's stated conditions: one compact support for every level,
    ``π ≥ π_min > 0`` on it, ``ϖ ≤ K`` everywhere."""
    if not (pi_min > 0.0 and math.isfinite(K)):
        return f"stated π_min = {pi_min!r}, K = {K!r}"
    ex = law.exposure
    sup = {ex.support(j) for j in range(len(law.levels))}
    if len(sup) != 1:
        return ("the levels' supports differ: "
                + ", ".join(f"[{a:g}, {b:g}]" for a, b in sorted(sup)))
    ((lo, hi),) = sup
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "the stated support is not compact"
    grid = np.concatenate([np.linspace(lo, hi, 4001),
                           [b for j in range(len(law.levels)) for b in ex.breaks(j)]])
    outside = np.array([lo - 1.0, lo - 1e-6, hi + 1e-6, hi + 1.0])
    for j, lv in enumerate(law.levels):
        dens = ex.density(grid, j)
        if np.min(dens) < pi_min * (1.0 - 1e-9):
            return (f"level {lv:g}: π(a | l) = {np.min(dens):.6g} on the support, below the "
                    f"stated π_min = {pi_min:.6g}")
        if np.any(ex.density(outside, j) > 0.0):
            return f"level {lv:g}: positive density outside the stated support [{lo}, {hi}]"
    if np.max(law.varpi(grid)) > K * (1.0 + 1e-9):
        return f"ϖ reaches {np.max(law.varpi(grid)):.6g}, above the stated K = {K:.6g}"
    return None


def _paths(law: ContinuousDoseLaw, s_fn: Callable, s_bound: float):
    def affine(t: float):
        if 1.0 - abs(t) * s_bound <= 0.0:
            return None
        return law.with_tilt(lambda y, a, lv, _t=t: 1.0 + _t * s_fn(y, a, lv),
                             f"{law.label}+affine")

    def exp_tilt(t: float):
        z = law.expect(lambda y, a, lv, _t=t: np.exp(_t * s_fn(y, a, lv)))
        if not math.isfinite(z) or z <= 0.0:
            return None
        return law.with_tilt(lambda y, a, lv, _t=t, _z=z: np.exp(_t * s_fn(y, a, lv)) / _z,
                             f"{law.label}+tilt")
    return (("affine", affine), ("exp_tilt", exp_tilt))


def _score_bound(law: ContinuousDoseLaw, h: Callable) -> float:
    a, _ = law.rule()
    out = 0.0
    for lv in law.levels:
        y = law._y(a, np.full(a.shape, lv))
        out = max(out, float(np.max(np.abs(h(y, np.broadcast_to(a[:, None], y.shape),
                                              np.full(y.shape, lv))))))
    return out


# ---------------------------------------------------------------------------
# The verifier
# ---------------------------------------------------------------------------
_RANK = {"PASS": 0, "INVALID_PATH": 1, "UNSTABLE": 2, "UNSUPPORTED": 3,
         "NUMERICAL_ERROR": 4, "FAIL": 5}


def _worsen(res: ContinuousResult, status: str, reason: Optional[str] = None) -> None:
    """A status only ever gets worse: a refutation on one law is never overwritten by a
    later numerical error or an unsupported node -- and neither is its account.
    ``reason`` is recorded only when ``status`` is strictly worse than the current one;
    a later error that does not decide the status is kept as a warning instead
    ."""
    if _RANK[status] > _RANK.get(res.status, 0):
        res.status = status
        if reason is not None:
            res.reason = reason
    elif reason is not None:
        res.warnings.append(f"(the status stays {res.status}) {reason}")


def _evaluate(candidate: IRNode, law: ContinuousDoseLaw, roles: Dict[str, str],
              joint: Tuple[str, Tuple[str, ...]], params: Dict[str, float], n: int):
    """``(E_P[φ], s ↦ E_P[φ s])`` at the base law, or ``None`` if φ is not finite."""
    ctx = _Ctx(law, roles, joint, params, n)
    a, w = law.rule(n)
    blocks = []
    for j, lv in enumerate(law.levels):
        y = law._y(a, np.full(a.shape, lv))
        A = np.broadcast_to(a[:, None], y.shape)
        Lv = np.full(y.shape, lv)
        pts = {roles["y"]: y, roles["a"]: A, roles["l"]: Lv}
        phi = np.broadcast_to(np.asarray(eval_dose_ir(candidate, pts, ctx), dtype=float),
                              y.shape)
        if not np.all(np.isfinite(phi)):
            return None
        wt = (w * law.joint_density(a, j))[:, None] * _GH_W[None, :]
        blocks.append((y, A, Lv, phi, wt))
    mean = float(sum(np.sum(wt * phi) for _, _, _, phi, wt in blocks))

    def weighted(s_fn: Callable) -> float:
        return float(sum(np.sum(wt * phi * s_fn(y, A, Lv)) for y, A, Lv, phi, wt in blocks))
    return mean, weighted


def verify_dose_continuous(
    spec: ProblemSpec,
    candidate: IRNode,
    *,
    laws: Optional[Sequence[ContinuousDoseLaw]] = None,
    steps: Sequence[float] = _DOSE_STEPS,
    tol: float = 1e-6,
) -> ContinuousResult:
    """Try to refute ``candidate`` as the EIF of the stochastic dose-response surrogate.

    Raises ``ValueError`` for a ``steps`` sequence too short to classify."""
    _require_classifiable_steps(steps)
    if spec.estimand.kind != "stochastic_dose_response":
        return ContinuousResult(status="UNSUPPORTED",
                                reason="not the stochastic dose-response surrogate")
    p = spec.estimand.params
    roles = {"y": p["outcome"], "a": p["treatment"], "l": p["covariate"]}
    order = tuple(c for c in spec.model.observation if c in (roles["a"], roles["l"]))
    joint = ("f_" + "_".join(order), order)
    laws = list(laws) if laws is not None else default_dose_laws(spec)
    res = ContinuousResult(status="PASS", paths=("affine", "exp_tilt"),
                           laws=tuple(law.label for law in laws),
                           step_sizes=tuple(f"{h:g}" for h in steps),
                           quadrature_nodes=(_A_NODES, _A_NODES_FINE))
    classes: List[str] = []
    tested = 0
    any_valid = False
    for law in laws:
        tag = law.label
        pi_min, K, why = law.exposure.kennedy()
        if pi_min is None or K is None:
            res.warnings.append(f"[{tag}] skipped: the law violates Kennedy et al.'s "
                                f"conditions (DoseLaw.pos / DoseLaw.varpi_bdd) -- {why}")
            continue
        bad = _check_kennedy(law, pi_min, K)
        if bad is not None:
            _worsen(res, "NUMERICAL_ERROR")
            res.failures.append(f"[{tag}] stated Kennedy conditions are wrong: {bad}")
            continue
        mass_err = abs(law.mass() - 1.0)
        res.max_mass_error = max(res.max_mass_error, mass_err)
        if mass_err > 1e-10:
            _worsen(res, "NUMERICAL_ERROR")
            res.failures.append(f"[{tag}] quadrature mass {1.0 + mass_err:.12g}")
            continue
        try:
            psi0 = psi_dose(law)
            psi_fine = psi_dose(law, _A_NODES_FINE)
        except LawOutsideDomain as exc:
            # Defensive: psi_dose evaluates the DEFINITION on the law's own support,
            # so the built-in laws never raise this; a caller-supplied outcome or
            # exposure callable can. A law at which Ψ ITSELF is undefined is a skip,
            # as in numeric_shift -- unlike the candidate reading outside the
            # support, below, which is a FAIL.
            res.warnings.append(f"[{tag}] skipped: {exc}")
            continue
        params = {spec.estimand.parameter_name: psi0}
        try:
            ev = _evaluate(candidate, law, roles, joint, params, _A_NODES)
            ev_fine = _evaluate(candidate, law, roles, joint, params, _A_NODES_FINE)
        except LawOutsideDomain as exc:
            # Checked FIRST: it is a ContinuousVerifierError too. This law has passed
            # the hypothesis checks above -- one compact support shared by every level,
            # positivity on it, a bounded ϖ -- and there the EIF reads μ only at
            # identified points (the observation's own (a, l); a redrawn a or l from the
            # shared support). A read outside the support is the CANDIDATE's defect, not
            # the law's: a FAIL, never a skip that blames the law.
            _worsen(res, "FAIL")
            res.failures.append(
                f"[{tag}] the candidate reads a value outside the treatment's support at "
                f"a law satisfying the hypotheses; the EIF reads only identified "
                f"quantities there ({exc})")
            continue
        except ContinuousVerifierError as exc:
            # A refutation found on an earlier law is kept, together with its account;
            # the reason is not overwritten.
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
            eh = law.expect(h)

            def s_fn(y, a, lv, _h=h, _e=eh):
                return _h(y, a, lv) - _e
            target = weighted(s_fn)
            s_bound = 2.0 * _score_bound(law, h)
            for path_name, path in _paths(law, s_fn, s_bound):
                res.n_directions += 1
                ests, invalid = _fd_sequence(psi_dose, path, psi0, steps)
                res.n_invalid_paths += invalid
                errs = [abs(e - target) for e in ests if e is not None]
                if not errs:
                    continue
                any_valid = True
                res.max_derivative_error = max(res.max_derivative_error, min(errs))
                res.max_relative_error = max(res.max_relative_error,
                                             min(errs) / max(1.0, abs(target)))
                verdict = _classify_sequence(errs, tol)
                # "roundoff" is a step-invariant error between tol and 1000·tol. The
                # noise here is MEASURED: the quadrature drift, amplified by the finite
                # difference. An error that does not shrink with the step and stands
                # far above that floor is a wrong candidate, not round-off.
                floor = 10.0 * max(drift, 1e-15) / min(steps)
                if verdict == "roundoff" and min(errs) > floor:
                    verdict = "plateau"
                classes.append(verdict)
                if verdict == "plateau":
                    _worsen(res, "FAIL")
                    res.failures.append(
                        f"[{tag}] score {s_name}, {path_name}: d/dt Ψ = {ests[-1]:.6g} vs "
                        f"E[φ s] = {target:.6g} (error {min(errs):.3e} does not shrink "
                        f"with the step; noise floor {floor:.1e})")
    if res.status == "PASS" and tested == 0:
        res.status = "UNSUPPORTED"
        res.reason = ("no law satisfied Kennedy et al.'s conditions with Ψ defined, "
                      "so nothing was tested")
    # PASS only when every tested direction CONVERGED.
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
