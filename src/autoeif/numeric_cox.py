"""Independent numerical falsification in van der Vaart's Cox model.

``θ`` is the regression coefficient of the Cox proportional-hazards model under
right censoring (van der Vaart 1998, §25.12.1): the observation is ``O = (Y, Δ, Z)``,
``Y = min(T, C)``, ``Δ = 1{T ≤ C}``; given ``Z = z`` the event time ``T`` has hazard
``e^{θz} dΛ`` and the censoring time ``C`` is independent of ``T``. The model is
RESTRICTED -- its tangent space is the closed span of the scores of four families
of submodels -- so the efficient influence function is the unique ``φ`` in that
space with

    E_P[φ · s] = d/dt ψ(P_t)|₀        for the score s of every model path P_t,

i.e. ``E[φ ℓ̇] = 1`` along the θ-shift (``ψ(P_t) = θ + t``) and ``E[φ s] = 0`` along
every path that leaves ``θ`` alone (baseline hazard, covariate law, censoring law).

No existing layer can carry this. The baseline hazard is ATOMLESS in the model, so
no finitely supported law belongs to it: the exact layer declares itself
inapplicable (on a discrete law the formula, read with Breslow increments, is
the influence function of the partial-likelihood root and not the Cox-model
EIF), and the generic continuous layer perturbs along paths that
leave the model. So the laws here are CONTINUOUS-TIME LAWS OF THE MODEL:

* ``Z`` takes finitely many levels with a pmf (a bounded covariate);
* the baseline hazard ``λ₀`` is piecewise constant on ``[0, τ]`` and zero after
  (``Λ`` finite and atomless, ``Λ(τ) > 0``);
* given ``Z = z``, ``C`` has a density on ``[0, τ)`` and an atom at ``τ``
  (administrative censoring: ``P(C ≥ τ | z) = P(C = τ | z) > 0``, the
  conditional end-time condition), and ``P(T > τ | z) > 0``.

The observed sub-densities follow from the model, not from the derivation:
``f₁(y | z) = e^{θz} λ₀(y) e^{−e^{θz}Λ(y)} P(C ≥ y | z)`` for events,
``f₀(y | z) = f_C(y | z) e^{−e^{θz}Λ(y)}`` for censored times before ``τ``, and the
atom ``P(C = τ | z) e^{−e^{θz}Λ(τ)}`` at ``(τ, 0, z)``.

What is checked, by Gauss--Legendre quadrature split at every breakpoint:

* the LAW: total mass one; every model score below has mean zero; each score
  equals the central finite difference of the log observed density along its own
  path (the scores are derived from the density here, and this re-derives them);
* the CANDIDATE -- the IR the derivation returned, evaluated generically
  (:func:`eval_cox_ir`: the risk-set moments ``L_k(s, θ)`` and the Stieltjes
  integrals against ``Λ`` computed from the law): ``E[φ] = 0``; ``E[φ ℓ̇] = 1``;
  ``E[φ B a] = 0`` for bounded baseline directions ``a``; ``E[φ (b(Z) − E b(Z))] =
  0``; ``E[φ s_h] = 0`` for censoring tilts ``h``; and MEMBERSHIP: the relative
  residual of ``φ`` after least-squares projection onto the span of the model's
  scores (piecewise-polynomial baseline directions, refined twice) is below
  tolerance, and does not grow with the refinement.

The scores are the model's: ``ℓ̇ = Δz − z e^{θz} Λ(Y)``, ``B a = Δ a(Y) − e^{θz}
∫_{[0,Y]} a dΛ``, ``b(Z) − E b(Z)``, and the censoring tilt
``f_{C,t} = f_C (1 + t h)/(1 + t E[h(C) | Z])``. Nothing here reads the derivation,
the score operator or the reference formula. A pass is evidence, never proof; it
says nothing about laws outside the family below.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .ir import (
    Add,
    BoundVar,
    Const,
    Exp,
    Indicator,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
    Select,
    Step,
    StieltjesIntegral,
    StrictStep,
)
from .numeric_continuous import ContinuousResult, ContinuousVerifierError
from .spec import ProblemSpec

__all__ = ["CoxModelLaw", "ExponentialCensoring", "LinearRiskCensoring",
           "default_cox_laws", "witness_law", "eval_cox_ir", "verify_cox_continuous"]

_NODES = 48                 # Gauss--Legendre nodes per piece
_NODES_FINE = 72            # the rule the drift check compares to
_FD_STEP = 1e-4             # the central difference that re-derives each score
_MEMBERSHIP_DEGREES = (6, 10, 14)   # piecewise-polynomial degrees of the baseline basis


# ---------------------------------------------------------------------------
# Censoring laws C | Z = z_j on [0, τ): a density and an atom at τ
# ---------------------------------------------------------------------------
class _Censoring:
    """``P(C ≥ y | z_j)`` on ``[0, τ]`` and the density ``f_C(y | z_j)`` on ``[0, τ)``;
    the atom at ``τ`` is ``P(C ≥ τ | z_j)`` (all the remaining mass)."""

    def surv(self, y: np.ndarray, j: int) -> np.ndarray:
        raise NotImplementedError

    def density(self, y: np.ndarray, j: int) -> np.ndarray:
        raise NotImplementedError

    def kinks(self) -> Tuple[float, ...]:
        return ()


@dataclass(frozen=True)
class ExponentialCensoring(_Censoring):
    """Constant censoring hazard ``γ_j`` on ``[0, τ)``, the rest of the mass at ``τ``."""

    rates: Tuple[float, ...]

    def surv(self, y, j):
        return np.exp(-self.rates[j] * np.asarray(y, dtype=float))

    def density(self, y, j):
        return self.rates[j] * np.exp(-self.rates[j] * np.asarray(y, dtype=float))


@dataclass(frozen=True)
class LinearRiskCensoring(_Censoring):
    """The censoring law of the Lean witness (``CoxScoreOperatorWitness.lean``): with
    ``λ₀ = 1/4`` on ``[0, 1]`` and ``b_j = e^{θ z_j}/4``, ``P(C ≥ y | z_j) = (1 − α_j y)
    e^{b_j y}``, so that the observed at-risk probability is ``1 − α_j y``."""

    alphas: Tuple[float, ...]
    bs: Tuple[float, ...]

    def surv(self, y, j):
        y = np.asarray(y, dtype=float)
        return (1.0 - self.alphas[j] * y) * np.exp(self.bs[j] * y)

    def density(self, y, j):
        y = np.asarray(y, dtype=float)
        a, b = self.alphas[j], self.bs[j]
        return np.exp(b * y) * (a - b * (1.0 - a * y))


# ---------------------------------------------------------------------------
# The law
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CoxModelLaw:
    """A continuous-time law of van der Vaart's Cox model (see the module docstring)."""

    label: str
    theta: float
    levels: Tuple[float, ...]          # the covariate's support z_j
    probs: Tuple[float, ...]           # P(Z = z_j)
    tau: float
    breaks: Tuple[float, ...]          # 0 = b_0 < b_1 < ... < b_m = τ
    rates: Tuple[float, ...]           # λ₀ on [b_{i-1}, b_i)
    censoring: _Censoring

    def __post_init__(self):
        if len(self.levels) != len(self.probs) or len(self.levels) < 2:
            raise ValueError("a law needs at least two covariate levels, one probability each")
        if abs(sum(self.probs) - 1.0) > 1e-12 or min(self.probs) <= 0:
            raise ValueError("the covariate pmf must be positive and sum to one")
        if self.breaks[0] != 0.0 or abs(self.breaks[-1] - self.tau) > 1e-15 \
                or any(b <= a for a, b in zip(self.breaks, self.breaks[1:])):
            raise ValueError("breaks must increase from 0 to τ")
        if len(self.rates) != len(self.breaks) - 1 or min(self.rates) < 0 \
                or max(self.rates) <= 0:
            raise ValueError("one nonnegative rate per piece, not all zero (Λ(τ) > 0)")

    # -- the time axis ------------------------------------------------------
    def pieces(self) -> List[Tuple[float, float]]:
        """``[0, τ]`` cut at every breakpoint of λ₀, every kink of the censoring law
        and at τ/2, where the indicator directions below jump: Gauss--Legendre is
        exact-to-round-off only on pieces where everything it integrates is smooth."""
        cuts = sorted(set(self.breaks) | {self.tau / 2.0}
                      | {k for k in self.censoring.kinks() if 0.0 < k < self.tau})
        return list(zip(cuts, cuts[1:]))

    def lam(self, t: np.ndarray) -> np.ndarray:
        """The baseline hazard density λ₀(t) (zero off [0, τ])."""
        t = np.asarray(t, dtype=float)
        out = np.zeros_like(t)
        for (a, b), r in zip(zip(self.breaks, self.breaks[1:]), self.rates):
            out = np.where((t >= a) & (t < b), r, out)
        return out

    def Lam(self, y: np.ndarray) -> np.ndarray:
        """Λ(y) = ∫_{[0, y]} λ₀ (no atoms, so the endpoint is immaterial)."""
        y = np.asarray(y, dtype=float)
        out = np.zeros_like(y)
        for (a, b), r in zip(zip(self.breaks, self.breaks[1:]), self.rates):
            out = out + r * np.clip(np.minimum(y, b) - a, 0.0, None)
        return out

    def ST(self, y, j, theta: Optional[float] = None, lam_shift=None):
        """P(T ≥ y | z_j) = exp(−e^{θ z_j} Λ(y)) (T is continuous)."""
        th = self.theta if theta is None else theta
        L = self.Lam(y) if lam_shift is None else lam_shift(y)
        return np.exp(-math.exp(th * self.levels[j]) * L)

    def G(self, s: np.ndarray, j: int) -> np.ndarray:
        """The observed at-risk probability P(Y ≥ s | z_j): ST · P(C ≥ s), 0 after τ."""
        s = np.asarray(s, dtype=float)
        inside = np.clip(s, 0.0, self.tau)
        g = self.ST(inside, j) * self.censoring.surv(inside, j)
        return np.where(s > self.tau, 0.0, g)

    def L(self, k: int, s: np.ndarray, th: float) -> np.ndarray:
        """The closed risk-set moment E[1{Y ≥ s} Z^k e^{th Z}], from the law."""
        out = np.zeros_like(np.asarray(s, dtype=float))
        for j, (z, p) in enumerate(zip(self.levels, self.probs)):
            out = out + p * z ** k * math.exp(th * z) * self.G(s, j)
        return out

    # -- the observation's law ----------------------------------------------
    def observation_points(self, nodes: int) -> Dict[str, np.ndarray]:
        """Quadrature points and weights for ``E_P[g(Y, Δ, Z)]``: events and censored
        times on ``[0, τ)`` (Gauss--Legendre on every piece), and the atom at ``τ``."""
        x, w = np.polynomial.legendre.leggauss(nodes)
        Ys, Ds, Js, Ws = [], [], [], []
        for j, p in enumerate(self.probs):
            for a, b in self.pieces():
                y = a + (b - a) * (x + 1.0) / 2.0
                wy = w * (b - a) / 2.0
                ev = math.exp(self.theta * self.levels[j]) * self.lam(y) * self.ST(y, j) \
                    * self.censoring.surv(y, j)
                ce = self.censoring.density(y, j) * self.ST(y, j)
                for d, dens in ((1.0, ev), (0.0, ce)):
                    Ys.append(y)
                    Ds.append(np.full_like(y, d))
                    Js.append(np.full(y.shape, j))
                    Ws.append(p * wy * dens)
            atom = float(self.censoring.surv(np.array(self.tau), j)
                         * self.ST(np.array(self.tau), j))
            Ys.append(np.array([self.tau]))
            Ds.append(np.array([0.0]))
            Js.append(np.array([j]))
            Ws.append(np.array([p * atom]))
        Y, D, J, W = (np.concatenate(v) for v in (Ys, Ds, Js, Ws))
        return {"Y": Y, "D": D, "J": J.astype(int), "W": W,
                "Z": np.asarray(self.levels, dtype=float)[J.astype(int)]}

    def integrate_lam(self, f: Callable[[np.ndarray], np.ndarray], lo: np.ndarray,
                      hi: np.ndarray, nodes: int) -> np.ndarray:
        """``∫_{[lo_i, hi_i]} f(t) dΛ(t)`` for each i (``f`` maps an (n, m) grid of t to
        values); the integrand is evaluated piece by piece, λ₀ being constant on each."""
        x, w = np.polynomial.legendre.leggauss(nodes)
        lo = np.atleast_1d(np.asarray(lo, dtype=float))
        hi = np.atleast_1d(np.asarray(hi, dtype=float))
        total = np.zeros(np.broadcast(lo, hi).shape)
        for a, b in self.pieces():
            r = float(self.lam(np.array((a + b) / 2.0)))
            left = np.maximum(lo, a)
            right = np.minimum(hi, b)
            width = np.clip(right - left, 0.0, None)
            if r == 0.0 or not np.any(width > 0):
                continue
            t = left[..., None] + width[..., None] * (x + 1.0) / 2.0
            vals = np.broadcast_to(f(t), t.shape)
            total = total + r * np.sum(vals * w, axis=-1) * width / 2.0
        return total


def witness_law() -> CoxModelLaw:
    """The law of ``lean/proofs/CoxScoreOperatorWitness.lean``: θ = log 2, Z ∈ {0, 1}
    with probability ½ each, Λ = ¼ · Lebesgue on [0, 1], τ = 1, observed at-risk
    probability ``1 − α_z y`` with α₀ = ½, α₁ = ¾ (censoring before the end and the
    administrative atom at τ)."""
    th = math.log(2.0)
    return CoxModelLaw(
        label="witness", theta=th, levels=(0.0, 1.0), probs=(0.5, 0.5), tau=1.0,
        breaks=(0.0, 1.0), rates=(0.25,),
        censoring=LinearRiskCensoring(alphas=(0.5, 0.75),
                                      bs=(0.25, math.exp(th) * 0.25)))


def default_cox_laws() -> List[CoxModelLaw]:
    """The witness law and two more: a negative θ, a three-level covariate taking a
    negative value, a two-piece baseline hazard (a kink in Λ) and covariate-dependent
    exponential censoring; and a positive θ with unequal levels and a three-piece
    hazard."""
    return [
        witness_law(),
        CoxModelLaw(label="three-level", theta=-0.7, levels=(-1.0, 0.0, 1.0),
                    probs=(0.3, 0.5, 0.2), tau=2.0, breaks=(0.0, 0.8, 2.0),
                    rates=(0.6, 1.5),
                    censoring=ExponentialCensoring(rates=(0.3, 0.5, 0.2))),
        CoxModelLaw(label="uneven", theta=0.5, levels=(0.0, 0.5, 1.5),
                    probs=(0.25, 0.4, 0.35), tau=1.5, breaks=(0.0, 0.5, 1.0, 1.5),
                    rates=(0.4, 0.1, 0.9),
                    censoring=ExponentialCensoring(rates=(0.6, 0.15, 0.35))),
    ]


# ---------------------------------------------------------------------------
# The candidate, evaluated from the law
# ---------------------------------------------------------------------------
_RISK_SET = {"L0": 0, "L1": 1, "L2": 2}


def eval_cox_ir(node: IRNode, law: CoxModelLaw, obs: Dict[str, np.ndarray],
                params: Dict[str, float], *, nodes: int = _NODES,
                bvar: Optional[np.ndarray] = None) -> np.ndarray:
    """Evaluate a candidate at the observation arrays ``obs`` under ``law``.

    The atoms mean what the case's definitions say: ``L0``/``L1``/``L2``(s, θ) are the
    closed risk-set moments of ``law`` (:meth:`CoxModelLaw.L`), ``Lambda`` its
    cumulative baseline hazard, and a :class:`StieltjesIntegral` against ``Lambda``
    the integral of its integrand against ``λ₀ dt`` over the closed interval.
    Anything else is refused (:class:`ContinuousVerifierError`).
    """
    def ev(n: IRNode, b: Optional[np.ndarray],
           o: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        o = obs if o is None else o
        if isinstance(n, Const):
            return np.asarray(float(n.value))
        if isinstance(n, Obs):
            if n.name not in o:
                raise ContinuousVerifierError(f"coordinate {n.name!r} is not observed")
            return o[n.name]
        if isinstance(n, ScalarParam):
            if n.name not in params:
                raise ContinuousVerifierError(f"parameter {n.name!r} is not supplied")
            return np.asarray(params[n.name])
        if isinstance(n, BoundVar):
            if b is None:
                raise ContinuousVerifierError("an integration variable outside its integral")
            return b
        if isinstance(n, Nuisance):
            args = [ev(a, b, o) for a in n.args]
            if n.name in _RISK_SET and len(args) == 2:
                th = np.asarray(args[1], dtype=float)
                if th.size != 1:
                    raise ContinuousVerifierError("the risk-set moment's θ is not a scalar")
                return law.L(_RISK_SET[n.name], args[0], float(th))
            if n.name == "Lambda" and len(args) == 1:
                return law.Lam(args[0])
            raise ContinuousVerifierError(
                f"no value for the nuisance {n.name!r}/{len(args)} in the Cox model")
        if isinstance(n, Exp):
            return np.exp(ev(n.arg, b, o))
        if isinstance(n, Add):
            out = ev(n.args[0], b, o)
            for a in n.args[1:]:
                out = out + ev(a, b, o)
            return out
        if isinstance(n, Mul):
            out = ev(n.args[0], b, o)
            for a in n.args[1:]:
                out = out * ev(a, b, o)
            return out
        if isinstance(n, Pow):
            base = ev(n.base, b, o)
            if n.exp < 0 and np.any(base == 0):
                raise ContinuousVerifierError("a zero base with a negative exponent")
            return base ** n.exp
        if isinstance(n, Indicator):
            return (ev(n.target, b, o) == float(n.value)).astype(float)
        if isinstance(n, Step):
            return (ev(n.arg, b, o) >= 0).astype(float)
        if isinstance(n, StrictStep):
            return (ev(n.arg, b, o) > 0).astype(float)
        if isinstance(n, Select):
            vals = [ev(a, b, o) for a in n.args]
            return np.maximum.reduce(vals) if n.op == "max" else np.minimum.reduce(vals)
        if isinstance(n, StieltjesIntegral):
            if b is not None:
                raise ContinuousVerifierError("a Stieltjes integral nested in another")
            if n.measure != "Lambda":
                raise ContinuousVerifierError(f"no measure {n.measure!r} in the Cox model")
            lo = ev(n.lower, None, o)
            hi = np.asarray(law.tau) if n.upper is None else ev(n.upper, None, o)
            shape = np.broadcast(lo, hi, *[np.asarray(v) for v in o.values()]).shape
            lo_b = np.broadcast_to(lo, shape).astype(float)
            hi_b = np.broadcast_to(hi, shape).astype(float)
            # The integrand reads the observation at its own point i and the variable
            # on that point's grid: every observation array gets a trailing axis.
            inner = {k: (np.broadcast_to(np.asarray(v), shape)[..., None])
                     for k, v in o.items()}
            return law.integrate_lam(lambda t: ev(n.integrand, t, inner), lo_b, hi_b,
                                     nodes)
        raise ContinuousVerifierError(
            f"no value for the IR node {type(n).__name__} in the Cox model")

    return ev(node, bvar)


# ---------------------------------------------------------------------------
# The model's scores, from the law
# ---------------------------------------------------------------------------
def _baseline_directions(law: CoxModelLaw) -> List[Tuple[str, Callable]]:
    tau = law.tau
    return [
        ("a=1", lambda t: np.ones_like(t)),
        ("a=t/tau", lambda t: t / tau),
        ("a=(t/tau)^2", lambda t: (t / tau) ** 2),
        ("a=1{t<=tau/2}", lambda t: (t <= tau / 2).astype(float)),
        ("a=cos(pi t/tau)", lambda t: np.cos(math.pi * t / tau)),
    ]


def _censoring_directions(law: CoxModelLaw) -> List[Tuple[str, Callable]]:
    tau = law.tau
    return [
        ("h=1{c<=tau/2}", lambda c, z: (c <= tau / 2).astype(float) + 0.0 * z),
        ("h=c/tau", lambda c, z: c / tau + 0.0 * z),
        ("h=z c/tau", lambda c, z: z * c / tau),
    ]


def _int_a_dLam(law, a, y, nodes):
    return law.integrate_lam(lambda t: a(t), np.zeros_like(y), y, nodes)


def _theta_score(law, pts, nodes):
    z, y, d = pts["Z"], pts["Y"], pts["D"]
    return d * z - z * np.exp(law.theta * z) * law.Lam(y)


def _baseline_score(law, pts, a, nodes):
    z, y, d = pts["Z"], pts["Y"], pts["D"]
    return d * a(y) - np.exp(law.theta * z) * _int_a_dLam(law, a, y, nodes)


def _covariate_score(law, pts, b):
    eb = sum(p * b(z) for z, p in zip(law.levels, law.probs))
    return b(pts["Z"]) - eb


def _censoring_expectations(law, h, j, y, nodes):
    """``E[h(C) 1{C ≥ y} | z_j]`` on the given y (density part plus the atom at τ)."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    z = law.levels[j]
    out = np.zeros_like(np.asarray(y, dtype=float))
    for a, b in law.pieces():
        left = np.maximum(y, a)
        width = np.clip(b - left, 0.0, None)
        c = left[..., None] + width[..., None] * (x + 1.0) / 2.0
        vals = h(c, z) * law.censoring.density(c, j)
        out = out + np.sum(vals * w, axis=-1) * width / 2.0
    atom = float(law.censoring.surv(np.array(law.tau), j))
    return out + float(h(np.array(law.tau), z)) * atom


def _censoring_score(law, pts, h, nodes):
    """The observed-data score of the tilt ``f_{C,t} = f_C (1 + t h)/(1 + t E[h | z])``:
    ``Δ (E[h | C ≥ y, z] − E[h | z]) + (1 − Δ)(h(y, z) − E[h | z])`` (the atom at τ has
    Δ = 0 and y = τ)."""
    y, d, J, Z = pts["Y"], pts["D"], pts["J"], pts["Z"]
    out = np.zeros_like(y)
    for j in range(len(law.levels)):
        sel = J == j
        yj = y[sel]
        eh = float(_censoring_expectations(law, h, j, np.array([0.0]), nodes)[0])
        tail = _censoring_expectations(law, h, j, yj, nodes)
        cond = tail / law.censoring.surv(yj, j)
        out[sel] = d[sel] * (cond - eh) + (1 - d[sel]) * (h(yj, Z[sel]) - eh)
    return out


# -- the same scores re-derived as log-density derivatives along the paths ----
def _log_density(law, pts, *, theta=None, lam_factor=None, pz=None, hc=None,
                 t=0.0, nodes=_NODES):
    """``log p_t(y, δ, z)`` along one path (exactly one of the keyword families)."""
    y, d, J, Z = pts["Y"], pts["D"], pts["J"], pts["Z"]
    th = law.theta if theta is None else theta
    out = np.zeros_like(y)
    for j in range(len(law.levels)):
        sel = J == j
        yj, dj = y[sel], d[sel]
        if lam_factor is not None:
            def L_t(v, _a=lam_factor):
                return law.Lam(v) + t * _int_a_dLam(law, _a, np.asarray(v, float), nodes)
            lam_y = law.lam(yj) * (1.0 + t * lam_factor(yj))
        else:
            L_t = None
            lam_y = law.lam(yj)
        st = law.ST(yj, j, theta=th, lam_shift=L_t)
        sc = law.censoring.surv(yj, j)
        fc = law.censoring.density(yj, j)
        if hc is not None:
            norm = 1.0 + t * float(_censoring_expectations(law, hc, j, np.array([0.0]),
                                                           nodes)[0])
            sc = (sc + t * _censoring_expectations(law, hc, j, yj, nodes)) / norm
            fc = fc * (1.0 + t * hc(yj, Z[sel])) / norm
        pj = law.probs[j] if pz is None else law.probs[j] * (1.0 + t * pz[j])
        is_atom = yj >= law.tau
        event = math.exp(th * law.levels[j]) * lam_y * st * sc
        cens = np.where(is_atom, sc * st, fc * st)
        out[sel] = math.log(pj) + np.log(np.where(dj == 1.0, event, cens))
    return out


def _fd_score(law, pts, h=_FD_STEP, **path):
    return (_log_density(law, pts, t=h, **path) - _log_density(law, pts, t=-h, **path)) \
        / (2.0 * h)


@dataclass
class _Direction:
    label: str
    family: str
    target: float          # d/dt ψ(P_t) at 0: 1 on the θ-shift, 0 on every other path
    score: np.ndarray
    fd: np.ndarray


def _directions(law: CoxModelLaw, pts, nodes: int) -> List[_Direction]:
    out: List[_Direction] = []
    th = law.theta

    def theta_path_density(t):
        return _log_density(law, pts, theta=th + t, nodes=nodes)
    fd = (theta_path_density(_FD_STEP) - theta_path_density(-_FD_STEP)) / (2 * _FD_STEP)
    out.append(_Direction("theta-shift", "theta", 1.0, _theta_score(law, pts, nodes), fd))
    for label, a in _baseline_directions(law):
        out.append(_Direction(label, "baseline_hazard", 0.0,
                              _baseline_score(law, pts, a, nodes),
                              _fd_score(law, pts, lam_factor=a, nodes=nodes)))
    for j, zj in enumerate(law.levels[:-1]):
        def b(z, _zj=zj):
            return (np.asarray(z) == _zj).astype(float)
        eb = law.probs[j]
        pz = tuple((1.0 if k == j else 0.0) - eb for k in range(len(law.levels)))
        out.append(_Direction(f"b=1{{Z={zj:g}}}", "covariate_law", 0.0,
                              _covariate_score(law, pts, b),
                              _fd_score(law, pts, pz=pz, nodes=nodes)))
    for label, hfun in _censoring_directions(law):
        out.append(_Direction(label, "censoring_law", 0.0,
                              _censoring_score(law, pts, hfun, nodes),
                              _fd_score(law, pts, hc=hfun, nodes=nodes)))
    return out


def _membership_basis(law: CoxModelLaw, pts, degree: int, nodes: int):
    """The θ-score, piecewise-Legendre baseline directions up to ``degree`` on every
    piece of λ₀, the covariate scores and the censoring scores."""
    basis = [_theta_score(law, pts, nodes)]
    for a_lo, a_hi in zip(law.breaks, law.breaks[1:]):
        for k in range(degree + 1):
            coef = np.zeros(k + 1)
            coef[k] = 1.0

            def a(t, _lo=a_lo, _hi=a_hi, _c=coef):
                u = 2.0 * (np.asarray(t, float) - _lo) / (_hi - _lo) - 1.0
                inside = (np.asarray(t, float) >= _lo) & (np.asarray(t, float) < _hi)
                return np.where(inside, np.polynomial.legendre.legval(u, _c), 0.0)
            basis.append(_baseline_score(law, pts, a, nodes))
    for zj in law.levels[:-1]:
        basis.append(_covariate_score(law, pts,
                                      lambda z, _zj=zj: (np.asarray(z) == _zj).astype(float)))
    for _label, hfun in _censoring_directions(law):
        basis.append(_censoring_score(law, pts, hfun, nodes))
    return np.stack(basis, axis=1)


def _relative_residual(phi, basis, weights) -> float:
    sw = np.sqrt(weights)
    coef, *_ = np.linalg.lstsq(basis * sw[:, None], phi * sw, rcond=None)
    resid = phi - basis @ coef
    num = float(np.sum(weights * resid ** 2))
    den = float(np.sum(weights * phi ** 2))
    return math.sqrt(num / den) if den > 0 else math.sqrt(num)


# ---------------------------------------------------------------------------
# The verifier
# ---------------------------------------------------------------------------
def _roles(spec: ProblemSpec) -> Tuple[str, str, str, str]:
    p = spec.estimand.params
    return p["time"], p["event"], p["covariate"], p["parameter"]


#: The largest absolute tolerance the law's quadrature drift may widen ``tol`` to.
_TOL_CAP = 1e-6


def verify_cox_continuous(spec: ProblemSpec, candidate: IRNode, *,
                          laws: Optional[Sequence[CoxModelLaw]] = None,
                          tol: float = 1e-7, membership_tol: float = 1e-5) -> ContinuousResult:
    """Try to refute ``candidate`` as the EIF of θ in van der Vaart's Cox model.

    Every law is a law OF THE MODEL (atomless baseline hazard, administrative atom
    at τ, positive at-risk probability up to τ). See the module docstring for what
    is checked; ``tol`` is the absolute tolerance on each identity, raised to
    1000× the LAW's quadrature drift (its mass at two node counts) when that is
    larger, never beyond ``_TOL_CAP``, and ``membership_tol`` bounds the relative
    projection residual. The candidate's own drift between node counts is reported
    (``max_quadrature_drift``) but never widens the tolerance: a candidate with a jump
    inside a quadrature piece would otherwise buy itself a tolerance large enough to
    pass the derivative identities. A law on which the
    candidate cannot be evaluated is recorded and skipped; failures on other laws are
    kept, and any failure makes the result FAIL. With no failure, an unevaluable
    law makes the result UNSUPPORTED, never PASS.
    """
    if spec.estimand.kind != "cox_ph_score_operator":
        return ContinuousResult(status="UNSUPPORTED",
                                reason="this layer tests only the estimand kind 'cox_ph_score_operator'")
    time, event, cov, theta = _roles(spec)
    laws = list(laws) if laws is not None else default_cox_laws()
    res = ContinuousResult(
        status="PASS",
        paths=("theta_shift", "baseline_hazard", "covariate_law", "censoring_tilt",
               "membership_projection"),
        laws=tuple(law.label for law in laws),
        step_sizes=(str(_FD_STEP),),
        quadrature_nodes=(_NODES, _NODES_FINE),
    )
    max_mass = max_drift = max_mz = max_de = max_mem = 0.0
    unevaluable: List[str] = []
    for law in laws:
        try:
            pts = law.observation_points(_NODES)
            fine = law.observation_points(_NODES_FINE)
            params = {theta: law.theta}

            def phi_at(p, nodes):
                obs = {time: p["Y"], event: p["D"], cov: p["Z"]}
                return np.broadcast_to(
                    eval_cox_ir(candidate, law, obs, params, nodes=nodes),
                    p["Y"].shape).astype(float)
            phi = phi_at(pts, _NODES)
            phi_fine = phi_at(fine, _NODES_FINE)
        except ContinuousVerifierError as exc:
            unevaluable.append(f"[{law.label}] {exc}")
            res.warnings.append(f"[{law.label}] the candidate could not be evaluated on "
                                f"this law ({exc}); the law was skipped")
            continue
        if not np.all(np.isfinite(phi)):
            res.failures.append(f"[{law.label}] the candidate is not finite at every "
                                f"quadrature point")
            continue
        w = pts["W"]
        mass = float(np.sum(w))
        max_mass = max(max_mass, abs(mass - 1.0))
        law_drift = abs(mass - float(np.sum(fine["W"])))
        cand_drift = abs(float(np.sum(w * phi)) - float(np.sum(fine["W"] * phi_fine)))
        max_drift = max(max_drift, law_drift, cand_drift)
        tol_law = min(max(tol, 1e3 * law_drift), _TOL_CAP)
        if abs(mass - 1.0) > tol_law:
            return ContinuousResult(
                status="NUMERICAL_ERROR",
                reason=f"[{law.label}] the observation law has mass {mass!r}, not 1: the "
                       f"law's construction or its quadrature is wrong")

        # -- the law's own scores: mean zero, and the log-density derivative --
        dirs = _directions(law, pts, _NODES)
        for dr in dirs:
            if abs(float(np.sum(w * dr.score))) > tol_law:
                return ContinuousResult(
                    status="NUMERICAL_ERROR",
                    reason=f"[{law.label}] the model score {dr.label!r} has mean "
                           f"{float(np.sum(w * dr.score))!r}: the falsifier's own score "
                           f"or law is wrong, so nothing below would be evidence")
            scale = max(1.0, float(np.max(np.abs(dr.score))))
            if float(np.max(np.abs(dr.score - dr.fd))) > 1e-5 * scale:
                return ContinuousResult(
                    status="NUMERICAL_ERROR",
                    reason=f"[{law.label}] the model score {dr.label!r} is not the "
                           f"derivative of the log observed density along its path "
                           f"(max gap {float(np.max(np.abs(dr.score - dr.fd))):.3e})")

        # -- the candidate ----------------------------------------------------
        mz = abs(float(np.sum(w * phi)))
        max_mz = max(max_mz, mz)
        if mz > tol_law:
            res.failures.append(f"[{law.label}] E_P[phi] = {mz:.3e} != 0")
        for dr in dirs:
            res.n_directions += 1
            got = float(np.sum(w * phi * dr.score))
            err = abs(got - dr.target)
            max_de = max(max_de, err)
            if err > tol_law:
                res.failures.append(
                    f"[{law.label}] {dr.family} path {dr.label}: E[phi * score] = "
                    f"{got:.6e}, but d/dt psi(P_t) = {dr.target:g} along it "
                    f"(|err| = {err:.3e})")

        # -- membership in the model's tangent space ------------------------------
        residuals = [_relative_residual(phi, _membership_basis(law, pts, deg, _NODES), w)
                     for deg in _MEMBERSHIP_DEGREES]
        max_mem = max(max_mem, residuals[-1])
        if residuals[-1] > membership_tol or residuals[-1] > 2.0 * residuals[0] + 1e-12:
            res.failures.append(
                f"[{law.label}] the candidate is not in the model's tangent space: its "
                f"relative residual after projection onto the span of the model's scores "
                f"is {residuals[-1]:.3e} (piecewise degrees {_MEMBERSHIP_DEGREES}: "
                f"{', '.join(f'{r:.1e}' for r in residuals)})")

    res.max_mass_error = max_mass
    res.max_quadrature_drift = max_drift
    res.max_mean_zero_error = max_mz
    res.max_derivative_error = max_de
    res.max_relative_error = max_mem
    if res.failures:
        res.status = "FAIL"
        res.reason = res.failures[0]
    elif unevaluable:
        res.status = "UNSUPPORTED"
        res.reason = "; ".join(unevaluable)
    res.warnings.append(
        "the laws are continuous-time laws of van der Vaart's Cox model (atomless "
        "baseline hazard, administrative censoring atom at τ); a pass is evidence about "
        "these laws only, and says nothing about laws outside this family")
    return res
