"""Independent numerical verifier — an adversary, not a proof system.

Its job is to **falsify** a candidate influence function without consulting the
textbook answer and without reusing the symbolic machinery that produced the
candidate. It never proves anything, and it must never emit a verdict word
reserved for the Lean layer.

Independence
------------
The estimand is evaluated *directly from the typed* :class:`~autoeif.spec.ProblemSpec`
by :func:`psi_evaluator` — plain summation over a discrete law. It does not call
the compiler, the Gâteaux engine, the sifter, or the refolder. So a bug in any of
those shows up as disagreement rather than being reproduced on both sides.

What is checked
---------------
For a law ``P`` on a finite support and each direction, the von Mises identity

    d/dt Ψ(P_t)|_{t=0} = E_P[φ s]

(``s`` the score of the path; for a point-mass path this is ``φ(o*)``) is
tested by finite differences along valid paths, together with the
mean-zero requirement ``E_P[φ] = 0``.

Paths
-----
``point_mass``  ``P_t = (1-t)P + t·δ_{o*}`` at a positive-mass atom. Its score
``δ_{o*}/P - 1`` is then bounded on a finite discrete law. Null rows have no
such L²(P) score and are excluded: an influence function is defined only
P-almost surely. This path is used only for a full tangent space, and not for
continuous dominated models.

``model_scores``  ``dP_t/dP = 1 + t·s`` for the model's own score directions
``s`` (``E_P[s] = 0``, ``1 + t·s >= 0``), a bounded-density perturbation that
stays a probability measure. The identity tested is ``d/dt Ψ(P_t) = E_P[φ s]``.

``zero_tangent_membership``  for the tangent space ``T = {0}``: ``φ`` must
vanish at every positive-mass point.

Both are evaluated at several step sizes so that cancellation/round-off can be
distinguished from a mismatch: a correct candidate shows the error
falling with ``h`` until round-off dominates, whereas a wrong one plateaus at a
constant offset.
"""
from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import sympy as sp

from .density_binding import JOINT, PARTIAL_MARGINAL, RV_MARGINAL, DensityBinding
from .ir import (
    Add,
    BoundVar,
    CondExp,
    Const,
    Density,
    EventCondExp,
    Exp,
    Expectation,
    Indicator,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    RawBound,
    RawDensity,
    RawIntegral,
    ScalarParam,
    Select,
    Step,
    StieltjesIntegral,
    StrictStep,
)
from .spec import ProblemSpec, score_has_parameter_threshold
from .target import TargetError, TargetProgram
from .target_eval import (
    TargetBudgetExceeded,
    TargetEvaluation,
    TargetEvaluationError,
    TargetPrecisionInsufficient,
    TargetUndefined,
)

__all__ = [
    "DiscreteLaw",
    "ZeroMassCell",
    "DefinitionMismatch",
    "DiscreteLayerInapplicable",
    "EstimandUndefined",
    "NumericalResult",
    "eval_ir",
    "law_scalars",
    "psi_evaluator",
    "restricted_model_efficiency",
    "verify_candidate",
    "MAX_COMPLETE_BASIS_SUPPORT",
]

Point = Tuple[Fraction, ...]


class ZeroMassCell(Exception):
    """A conditional expectation was requested on a null conditioning cell.

    ``E[g | Z = z]`` is only identified where ``P(Z = z) > 0``. On a null cell
    every value is a version of the conditional expectation, so there is no
    right answer to return and the verifier must not invent one — a filled-in
    zero would make a candidate look correct at a point where nothing is
    determined.

    This is a *domain* failure, not an arithmetic one, so it is a distinct
    exception rather than a ``ZeroDivisionError``: the caller has to decide
    whether the point matters (it never does for an integral, since the cell
    carries no mass) instead of catching it alongside division bugs.
    """

    def __init__(self, given, key):
        self.given = tuple(given)
        self.key = tuple(key)
        super().__init__(
            f"conditioning cell {dict(zip(self.given, self.key))} has zero "
            f"probability; E[· | {', '.join(self.given)}] is not identified there"
        )


class DiscreteLayerInapplicable(Exception):
    """This layer cannot test the candidate, for a STRUCTURAL reason.

    Distinct from an error: nothing went wrong, the question does not make
    sense here. The canonical case is a functional whose derivative contains a
    marginal density — a quantile's ``f_Y(q)``. A finitely supported law has no
    Lebesgue density, and the functional is not pathwise differentiable on it,
    so there is no identity to test. Reporting ``UNSUPPORTED`` with this reason
    The layer reports ``UNSUPPORTED``: no test ran (so not ``PASS``) and
    nothing broke (so not ``ERROR``).
    """


class DefinitionMismatch(Exception):
    """Two definitions that must agree EXACTLY at this law do not: a fault in the
    layer's own implementation of the definitions. Reported as ERROR, never
    skipped like a law outside the estimand's domain."""


class EstimandUndefined(ZeroDivisionError):
    """``Ψ`` is not defined at this law: the law lies outside the estimand's
    own domain (a vanishing denominator, an estimating equation with no root
    or several roots in its bracket). A subclass of ``ZeroDivisionError`` so
    that every skip-this-law path treats it the same way."""


class LawOutsideDeclaredModel(ZeroDivisionError):
    """The law violates a DECLARED hypothesis of the model, so it is not a law
    the estimand is being asked about. Raised for ``optimal_rule_value`` with
    ``unique_argmax_almost_surely`` declared when the two arm regressions tie on
    a covariate stratum of positive mass. A ZeroDivisionError subclass so the
    verifier skips such a base law with its reason, and treats a path step
    reaching one as inadmissible -- exactly as for an undefined estimand.
    """


def _positivity_failure(event_coord, level, cov, z, out) -> EstimandUndefined:
    """A covariate stratum with mass and no observations at the event level.

    ``E[out | event = level, cov = z]`` is then not identified, and with it the
    g-formula / MAR functional. Setting that regression to 0 would return a
    number for a law at which the estimand is undefined, so the evaluators
    raise instead.
    """
    return EstimandUndefined(
        f"positivity fails at {cov} = {z}: P({event_coord} = {level}, {cov} = {z}) "
        f"= 0 while P({cov} = {z}) > 0, so E[{out} | {event_coord} = {level}, "
        f"{cov} = {z}] and the estimand are not identified at this law")


# ---------------------------------------------------------------------------
# Discrete laws
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DiscreteLaw:
    """A finitely-supported probability law over named coordinates."""

    coords: Tuple[str, ...]
    support: Tuple[Point, ...]
    probs: Tuple[Fraction, ...]
    label: str = ""

    def __post_init__(self):
        if len(self.support) != len(self.probs):
            raise ValueError("support and probs length mismatch")
        if len(set(self.coords)) != len(self.coords):
            raise ValueError("law coordinates must be distinct")
        if any(len(pt) != len(self.coords) for pt in self.support):
            raise ValueError("support point dimension must match law coordinates")
        if len(set(self.support)) != len(self.support):
            raise ValueError("support points must be distinct; combine repeated masses first")
        if any(p < 0 for p in self.probs):
            raise ValueError("probabilities must be nonnegative")
        total = sum(self.probs)
        if total != 1:
            raise ValueError(f"probabilities must sum to exactly 1, got {total}")

    def __hash__(self):
        # The law is immutable, so its hash is computed once. Every per-law
        # cache (`ipsi2_parts`, `mtp2_parts`, ...) is keyed by the law, and
        # re-hashing each Fraction of the support on every nuisance call would
        # dominate the cost of a projected two-stage candidate.
        h = self.__dict__.get("_hash")
        if h is None:
            h = hash((self.coords, self.support, self.probs, self.label))
            object.__setattr__(self, "_hash", h)
        return h

    def __getstate__(self):
        # String hashes differ between processes: never carry the cached one.
        state = dict(self.__dict__)
        state.pop("_hash", None)
        return state

    def as_dict(self) -> Dict[Point, Fraction]:
        return dict(zip(self.support, self.probs))

    def contaminated(self, idx: int, t: Fraction) -> "DiscreteLaw | None":
        """``(1-t)·P + t·δ_{support[idx]}``.

        ``t`` may be negative (needed for central differences). Returns ``None``
        when the result would leave the simplex — a signed measure is not a
        valid submodel point and must not be used as evidence.
        """
        probs = [(1 - t) * p for p in self.probs]
        probs[idx] += t
        if any(p < 0 for p in probs):
            return None
        return DiscreteLaw(self.coords, self.support, tuple(probs), self.label)

    def tilted(self, scores: Sequence[Fraction], t: Fraction) -> "DiscreteLaw | None":
        """``dP_t/dP = 1 + t·s`` for a mean-zero, bounded ``s``.

        Returns ``None`` if ``1 + t·s`` is negative anywhere, i.e. the
        perturbation is too large to stay inside the model.
        """
        if len(scores) != len(self.support):
            raise ValueError("score vector length must match the law support")
        if any(1 + t * s < 0 for s in scores):
            return None
        probs = tuple(p * (1 + t * s) for p, s in zip(self.probs, scores))
        return DiscreteLaw(self.coords, self.support, probs, self.label)


def _grid_law(coords: Sequence[str], values: Sequence[Sequence[Fraction]],
              weights: Sequence[int], label: str) -> DiscreteLaw:
    support = tuple(tuple(pt) for pt in itertools.product(*values))
    total = sum(weights)
    probs = tuple(Fraction(w, total) for w in weights)
    return DiscreteLaw(tuple(coords), support, probs, label)


def default_laws(spec: ProblemSpec, n_laws: int = 3) -> List[DiscreteLaw]:
    """A small family of exactly-rational laws, including adversarial ones.

    Seeds are fixed (the weights below) so runs are reproducible, but more than
    one law is used: a single law can accidentally satisfy a wrong identity.
    The third law is near-degenerate — small but *nonzero*
    probabilities — which is where propensity-style denominators misbehave
    while every model assumption still holds.
    """
    coords = spec.model.observation
    vals = [[Fraction(0), Fraction(1), Fraction(2)] for _ in coords]
    if spec.estimand.kind == "modified_treatment_policy_mean":
        # Both discrete coordinates live on their DECLARED supports: a law
        # putting mass outside them is outside the model.
        p = spec.estimand.params
        decl = {p["treatment"]: list(p["levels"]), p["covariate"]: list(p["covariate_levels"])}
        vals = [decl.get(c, v) for c, v in zip(coords, vals)]
    declared = spec.estimand.declared_support
    if declared:
        # The user declared a coordinate's finite support (``treatment_levels`` of the
        # potential-outcome kinds, ``indicator_levels`` of ``mar_mean``): the test laws
        # put mass on those levels only, so a formula that is right on that support (for
        # a binary treatment, P(X=0 | Z) = 1 − P(X=1 | Z) and X = 1{X=1}) is tested on
        # laws where it holds, and not refuted at a level the problem excludes.
        vals = [list(declared[c]) if c in declared else v for c, v in zip(coords, vals)]
    if spec.estimand.kind == "incremental_propensity_mean":
        # The kind's treatment is BINARY; a third level would make E[A | X] a
        # different object from P(A = 1 | X).
        trt = spec.estimand.params["treatment"]
        vals = [[Fraction(0), Fraction(1)] if c == trt else v for c, v in zip(coords, vals)]
    if spec.estimand.kind == "modified_treatment_policy_longitudinal":
        # Covariates and treatments are BINARY (the kind's support); the
        # outcome keeps three levels.
        bins = {n for st in spec.estimand.params["stages"] for n in st}
        vals = [[Fraction(0), Fraction(1)] if c in bins else v for c, v in zip(coords, vals)]
    if spec.estimand.kind == "stochastic_mediation_tilt":
        # The exposure is BINARY (the kind's support); the mediator, covariate
        # and outcome keep three levels.
        trt = spec.estimand.params["treatment"]
        vals = [[Fraction(0), Fraction(1)] if c == trt else v for c, v in zip(coords, vals)]
    if spec.estimand.kind == "transported_mediation":
        # The population and the treatment are BINARY (the kind's support); the
        # covariate, intermediate confounder, mediator and outcome keep three
        # levels, so Z and M are dependent given (A, W, S = 0) on the skewed law.
        p = spec.estimand.params
        bins = {p["population"], p["treatment"]}
        vals = [[Fraction(0), Fraction(1)] if c in bins else v for c, v in zip(coords, vals)]
    if spec.estimand.kind == "cox_score_root":
        # The event indicator is BINARY; the time and the covariate keep three
        # INTEGER levels (so w^X stays a polynomial in w), and every cell has
        # mass, so every risk set is nonempty and the score has one root.
        ev = spec.estimand.params["event"]
        vals = [[Fraction(0), Fraction(1)] if c == ev else v for c, v in zip(coords, vals)]
    if spec.estimand.kind == "incremental_propensity_longitudinal":
        # Both treatments are BINARY (as above); covariates and the outcome keep
        # three levels, so Y² ≠ Y and a Y-inside-the-product mutant is visible.
        trts = {a for _c, a in spec.estimand.params["stages"]}
        vals = [[Fraction(0), Fraction(1)] if c in trts else v for c, v in zip(coords, vals)]
    n_points = 1
    for v in vals:
        n_points *= len(v)

    if spec.model.kind == "factorized":
        tangent = spec.model.tangent
        if getattr(tangent, "declares_independence", False):
            # A model that declares conditional independence: a law off it
            # is not a law of the model, and its compiled blocks are not
            # orthogonal there. The three laws are built factor by factor, so
            # every declared independence holds by construction.
            return _factorised_model_laws(tangent, coords, vals)[:n_laws]

    laws = []
    laws.append(_grid_law(coords, vals, [1] * n_points, "uniform"))
    skew = [i + 1 for i in range(n_points)]
    laws.append(_grid_law(coords, vals, skew, "skewed"))
    near = [1] * n_points
    near[0] = 200
    laws.append(_grid_law(coords, vals, near, "near-degenerate"))
    return (laws[:n_laws] + _selector_laws(spec, coords, vals) + _ipsi_laws(spec, coords, vals)
            + _ipsi2_laws(spec, coords, vals))


def _factorised_model_laws(tangent, coords, vals) -> List[DiscreteLaw]:
    """The compiled factorisation's three standard laws
    (:meth:`autoeif.model_compiler.FactorizedTangent.standard_laws`), with the
    points laid out in the observation's coordinate order."""
    idx = [tangent.order.index(c) for c in coords]
    out: List[DiscreteLaw] = []
    for label, support, probs in tangent.standard_laws(dict(zip(coords, vals))):
        pts = tuple(tuple(pt[i] for i in idx) for pt in support)
        out.append(DiscreteLaw(tuple(coords), pts, tuple(probs), label))
    return out


def _ipsi_laws(spec: ProblemSpec, coords, vals) -> List[DiscreteLaw]:
    """For ``incremental_propensity_mean``: a law with NO positivity.

    π(x) = 0 on one covariate value and 1 on another. The parameter and its
    influence function need no positivity (the weights δ/D, 1/D are bounded
    for π ∈ [0, 1]); this law checks that claim instead of assuming it.
    """
    if spec.estimand.kind != "incremental_propensity_mean":
        return []
    p = spec.estimand.params
    weights = []
    for pt in itertools.product(*vals):
        v = dict(zip(coords, pt))
        x, a, y = int(v[p["covariate"]]), int(v[p["treatment"]]), int(v[p["outcome"]])
        if (x == 0 and a == 1) or (x == 1 and a == 0):
            weights.append(0)            # π(0) = 0, π(1) = 1
        else:
            weights.append(1 + x + 2 * a * y)
    support = tuple(tuple(pt) for pt, w in zip(itertools.product(*vals), weights) if w)
    total = sum(weights)
    probs = tuple(Fraction(w, total) for w in weights if w)
    return [DiscreteLaw(tuple(coords), support, probs, "no-positivity")]


def _ipsi2_laws(spec: ProblemSpec, coords, vals) -> List[DiscreteLaw]:
    """For ``incremental_propensity_longitudinal``: a law with NO positivity at
    EITHER stage, and stage effects that differ across histories.

    ``π₁(0) = 0`` and ``π₁(2) = 1``; ``π₂ = 0`` on the histories with ``X₂ = 0``
    and ``1`` on those with ``X₂ = 2``. The weights are bounded for every
    ``π ∈ [0, 1]``, so the candidate must still be exact here.
    """
    if spec.estimand.kind != "incremental_propensity_longitudinal":
        return []
    p = spec.estimand.params
    (c1, t1), (c2, t2) = p["stages"]
    weights = []
    for pt in itertools.product(*vals):
        v = dict(zip(coords, pt))
        x1, a1, x2, a2, y = (int(v[c1]), int(v[t1]), int(v[c2]), int(v[t2]),
                             int(v[p["outcome"]]))
        if (x1 == 0 and a1 == 1) or (x1 == 2 and a1 == 0) or \
                (x2 == 0 and a2 == 1) or (x2 == 2 and a2 == 0):
            weights.append(0)
        else:
            weights.append(1 + x1 + 2 * a1 * x2 + 3 * a2 * y + a1 * a2 * (y + 1))
    support = tuple(tuple(pt) for pt, w in zip(itertools.product(*vals), weights) if w)
    total = sum(weights)
    probs = tuple(Fraction(w, total) for w in weights if w)
    return [DiscreteLaw(tuple(coords), support, probs, "no-positivity-two-stage")]


class _FiniteMassTable:
    """Exact event masses, indexed once per conditioning-coordinate subset.

    The table belongs to one parts evaluator and its immutable law. Building a
    marginal sums the same rational masses as scanning each event separately;
    subsequent cells cost a dictionary lookup, including absent/null cells.
    No table is shared across laws, coordinate-role maps or perturbations.
    """

    def __init__(self, law, indices):
        self.law = law
        self.indices = dict(indices)
        self.tables: Dict = {}

    def mass(self, fixed) -> Fraction:
        names = tuple(sorted(fixed))
        table = self.tables.get(names)
        if table is None:
            indices = tuple(self.indices[c] for c in names)
            table = {}
            for point, probability in zip(self.law.support, self.law.probs):
                cell = tuple(point[i] for i in indices)
                table[cell] = table.get(cell, Fraction(0)) + probability
            self.tables[names] = table
        return table.get(tuple(fixed[c] for c in names), Fraction(0))


class _IPSI2Parts:
    """π₁, π₂, μ, R₂, m₁, R₁ and ψ of the two-stage intervention, by direct
    summation over one law. Roles: ``X1, A1, X2, A2, Y``. A conditional with no
    mass is 0; the formulas multiply it by a weight that is 0 there."""

    def __init__(self, law: DiscreteLaw, names: Tuple[Tuple[str, str], ...], delta):
        self.law = law
        self.i = {r: law.coords.index(n) for r, n in names}
        self._masses = _FiniteMassTable(law, self.i)
        self.d = Fraction(delta)
        self._memo: Dict = {}

    def _mass(self, fixed, weight=None) -> Fraction:
        if not weight:
            return self._masses.mass(fixed)
        total = Fraction(0)
        for pt, pr in zip(self.law.support, self.law.probs):
            if all(pt[self.i[r]] == v for r, v in fixed.items()):
                total += pr * (weight(pt) if weight else 1)
        return total

    def _cond(self, role, fixed) -> Fraction:
        key = ("c", role, tuple(sorted(fixed.items())))
        if key not in self._memo:
            m = self._mass(fixed)
            self._memo[key] = (self._mass(fixed, lambda pt: pt[self.i[role]]) / m
                               if m else Fraction(0))
        return self._memo[key]

    def pi1(self, x1) -> Fraction:
        return self._cond("A1", {"X1": x1})

    def pi2(self, x1, a1, x2) -> Fraction:
        return self._cond("A2", {"X1": x1, "A1": a1, "X2": x2})

    def mu(self, x1, a1, x2, a2) -> Fraction:
        return self._cond("Y", {"X1": x1, "A1": a1, "X2": x2, "A2": a2})

    def R2(self, x1, a1, x2) -> Fraction:
        p = self.pi2(x1, a1, x2)
        return ((self.d * p * self.mu(x1, a1, x2, Fraction(1))
                 + (1 - p) * self.mu(x1, a1, x2, Fraction(0))) / (self.d * p + 1 - p))

    def m1(self, x1, a1) -> Fraction:
        key = ("m1", x1, a1)
        if key not in self._memo:
            m = self._mass({"X1": x1, "A1": a1})
            total = Fraction(0)
            if m:
                for x2 in sorted({pt[self.i["X2"]] for pt in self.law.support}):
                    w = self._mass({"X1": x1, "A1": a1, "X2": x2})
                    if w:
                        total += w / m * self.R2(x1, a1, x2)
            self._memo[key] = total
        return self._memo[key]

    def R1(self, x1) -> Fraction:
        p = self.pi1(x1)
        return ((self.d * p * self.m1(x1, Fraction(1)) + (1 - p) * self.m1(x1, Fraction(0)))
                / (self.d * p + 1 - p))

    def psi(self) -> Fraction:
        return sum((self._mass({"X1": x1}) * self.R1(x1)
                    for x1 in sorted({pt[self.i["X1"]] for pt in self.law.support})),
                   Fraction(0))


class _MTP2Parts:
    """m₂, g^d, m₁, g₁, g₂ and θ of the two-stage modified treatment policy
    (Díaz et al. 2023, Theorem 1), by direct summation over one law. Roles
    ``L1, A1, L2, A2, Y``; ``tables`` the per-stage policy tables. A conditional
    with no mass is 0 (positivity is the kind's stated assumption)."""

    def __init__(self, law: DiscreteLaw, names, tables):
        self.law = law
        self.i = {r: law.coords.index(n) for r, n in names}
        self._masses = _FiniteMassTable(law, self.i)
        self.d = [dict(t) for t in tables]
        self._memo: Dict = {}

    def _mass(self, fixed, weight=None) -> Fraction:
        if not weight:
            return self._masses.mass(fixed)
        total = Fraction(0)
        for pt, pr in zip(self.law.support, self.law.probs):
            if all(pt[self.i[r]] == v for r, v in fixed.items()):
                total += pr * (weight(pt) if weight else 1)
        return total

    def _cond(self, num_fixed, den_fixed, weight=None) -> Fraction:
        key = (tuple(sorted(num_fixed.items())), tuple(sorted(den_fixed.items())),
               weight is None)
        if key not in self._memo:
            m = self._mass(den_fixed)
            self._memo[key] = self._mass(num_fixed, weight) / m if m else Fraction(0)
        return self._memo[key]

    def g1(self, a, l1) -> Fraction:
        return self._cond({"L1": l1, "A1": a}, {"L1": l1})

    def g2(self, a, l1, a1, l2) -> Fraction:
        return self._cond({"L1": l1, "A1": a1, "L2": l2, "A2": a}, {"L1": l1, "A1": a1, "L2": l2})

    def m2(self, a2, l1, a1, l2) -> Fraction:
        f = {"L1": l1, "A1": a1, "L2": l2, "A2": a2}
        return self._cond(f, f, lambda pt: pt[self.i["Y"]])

    def m1(self, a1, l1) -> Fraction:
        """E[m₂(d₂(A₂, L₂), H₂) | A₁ = a₁, L₁ = l₁]."""
        key = ("m1", a1, l1)
        if key not in self._memo:
            den = self._mass({"L1": l1, "A1": a1})
            total = Fraction(0)
            if den:
                for l2 in (Fraction(0), Fraction(1)):
                    for a2 in (Fraction(0), Fraction(1)):
                        w = self._mass({"L1": l1, "A1": a1, "L2": l2, "A2": a2})
                        if w:
                            img = Fraction(self.d[1][(a2, l2)])
                            total += w / den * self.m2(img, l1, a1, l2)
            self._memo[key] = total
        return self._memo[key]

    def theta(self) -> Fraction:
        """E[m₁(d₁(A₁, L₁), L₁)]."""
        total = Fraction(0)
        for l1 in (Fraction(0), Fraction(1)):
            for a1 in (Fraction(0), Fraction(1)):
                w = self._mass({"L1": l1, "A1": a1})
                if w:
                    total += w * self.m1(Fraction(self.d[0][(a1, l1)]), l1)
        return total


class _SMTParts:
    """m, g, e, phi and θ of the stochastic-mediation target on one law, by
    direct summation (Díaz & Hejazi 2020, Theorem 1 and Lemma 2's φ)."""

    def __init__(self, law: DiscreteLaw, roles):
        self.law = law
        r = dict(roles)
        self.ix = {k: law.coords.index(v) for k, v in r.items()}
        self._masses = _FiniteMassTable(law, self.ix)
        self.zs = sorted({pt[self.ix["Z"]] for pt in law.support})
        self.ws = sorted({pt[self.ix["W"]] for pt in law.support})
        self._memo: Dict = {}

    def mass(self, **c) -> Fraction:
        return self._masses.mass(c)

    def _ratio(self, num, den, cell):
        if den == 0:
            raise ZeroMassCell(tuple(k for k, _ in cell), tuple(v for _, v in cell))
        return num / den

    def m(self, a, z, w) -> Fraction:
        den = self.mass(A=a, Z=z, W=w)
        yi = self.ix["Y"]
        num = sum((pr * pt[yi] for pt, pr in zip(self.law.support, self.law.probs)
                   if pt[self.ix["A"]] == a and pt[self.ix["Z"]] == z
                   and pt[self.ix["W"]] == w), Fraction(0))
        return self._ratio(num, den, (("A", a), ("Z", z), ("W", w)))

    def g(self, a, w) -> Fraction:
        return self._ratio(self.mass(A=a, W=w), self.mass(W=w), (("W", w),))

    def e(self, a, z, w) -> Fraction:
        return self._ratio(self.mass(A=a, Z=z, W=w), self.mass(Z=z, W=w),
                           (("Z", z), ("W", w)))

    def phi(self, a, w) -> Fraction:
        return sum((self.m(a, z, w) * self.mass(Z=z, W=w) / self.mass(W=w)
                    for z in self.zs if self.mass(Z=z, W=w)), Fraction(0))

    def gd(self, a, w, eps) -> Fraction:
        g1, g0 = self.g(1, w), self.g(0, w)
        return (eps * g1 if a == 1 else g0) / (eps * g1 + g0)

    def theta(self, eps) -> Fraction:
        """An arm the tilt gives no weight (g(a | w) = 0, hence g_δ(a | w) = 0)
        contributes nothing, so its regression -- unidentified there -- is
        never asked for."""
        eps = Fraction(eps)
        total = Fraction(0)
        for z in self.zs:
            for w in self.ws:
                pzw = self.mass(Z=z, W=w)
                if not pzw:
                    continue
                for a in (0, 1):
                    weight = self.gd(a, w, eps)
                    if weight:
                        total += pzw * self.m(a, z, w) * weight
        return total


def smt_parts(law: DiscreteLaw, roles) -> _SMTParts:
    """Memoised :class:`_SMTParts` for ``law`` (the law is part of the key)."""
    key = (id(law), tuple(sorted(dict(roles).items())))
    hit = _SMT_CACHE.get(key)
    if hit is None or hit.law is not law:
        if len(_SMT_CACHE) > 256:
            _SMT_CACHE.clear()
        hit = _SMT_CACHE[key] = _SMTParts(law, roles)
    return hit


_SMT_CACHE: Dict = {}


class _TMParts:
    """Every named object of the transported mediation target on one law, by
    its DEFINITION (Rudolph, Williams & Díaz 2024): ``b`` from the SOURCE
    population ``S = 1``; ``g, q, r, e`` and the pseudo-outcomes from the TARGET
    ``S = 0``; ``c`` and ``t`` pooled. ``u`` and ``v`` HOLD one coordinate while
    averaging the other under its own law (the product measure). A conditional
    on a null cell raises :class:`ZeroMassCell` -- never a number."""

    def __init__(self, law: DiscreteLaw, roles, arms):
        self.law = law
        r = dict(roles)
        self.ix = {k: law.coords.index(v) for k, v in r.items()}
        self._masses = _FiniteMassTable(law, self.ix)
        self.a1, self.a0 = (Fraction(a) for a in arms)
        self.vals = {k: sorted({pt[i] for pt in law.support}) for k, i in self.ix.items()}
        self._memo: Dict = {}

    def mass(self, **c) -> Fraction:
        return self._masses.mass(c)

    def _ratio(self, num, den, cell):
        if den == 0:
            raise ZeroMassCell(tuple(k for k, _ in cell), tuple(v for _, v in cell))
        return num / den

    def b(self, a, z, m, w) -> Fraction:
        """E[Y | S=1, A=a, Z=z, M=m, W=w]."""
        key = ("b", a, z, m, w)
        if key not in self._memo:
            yi, ix = self.ix["Y"], self.ix
            num = sum((pr * pt[yi] for pt, pr in zip(self.law.support, self.law.probs)
                       if pt[ix["S"]] == 1 and pt[ix["A"]] == a and pt[ix["Z"]] == z
                       and pt[ix["M"]] == m and pt[ix["W"]] == w), Fraction(0))
            self._memo[key] = self._ratio(num, self.mass(S=1, A=a, Z=z, M=m, W=w),
                                          (("S", 1), ("A", a), ("Z", z), ("M", m), ("W", w)))
        return self._memo[key]

    def c(self, s, a, z, m, w) -> Fraction:
        return self._ratio(self.mass(S=s, A=a, Z=z, M=m, W=w), self.mass(A=a, Z=z, M=m, W=w),
                           (("A", a), ("Z", z), ("M", m), ("W", w)))

    def t(self, s) -> Fraction:
        return self.mass(S=s)

    def g(self, a, w) -> Fraction:
        return self._ratio(self.mass(S=0, A=a, W=w), self.mass(S=0, W=w), (("S", 0), ("W", w)))

    def q(self, z, a, w) -> Fraction:
        return self._ratio(self.mass(S=0, A=a, W=w, Z=z), self.mass(S=0, A=a, W=w),
                           (("S", 0), ("A", a), ("W", w)))

    def r(self, z, a, m, w) -> Fraction:
        return self._ratio(self.mass(S=0, A=a, M=m, W=w, Z=z), self.mass(S=0, A=a, M=m, W=w),
                           (("S", 0), ("A", a), ("M", m), ("W", w)))

    def e(self, a, m, w) -> Fraction:
        return self._ratio(self.mass(S=0, A=a, M=m, W=w), self.mass(S=0, M=m, W=w),
                           (("S", 0), ("M", m), ("W", w)))

    def _pm(self, m, a, w) -> Fraction:
        """P(M=m | A=a, W=w, S=0): inside the definitions, not in the EIF."""
        return self._ratio(self.mass(S=0, A=a, W=w, M=m), self.mass(S=0, A=a, W=w),
                           (("S", 0), ("A", a), ("W", w)))

    def u(self, z, w) -> Fraction:
        """E[b(a', z, M, w) | S=0, A=a*, W=w], z HELD."""
        return sum((self.b(self.a1, z, m, w) * self._pm(m, self.a0, w)
                    for m in self.vals["M"] if self.mass(S=0, A=self.a0, W=w, M=m)),
                   Fraction(0))

    def ubar(self, w) -> Fraction:
        return sum((self.q(z, self.a1, w) * self.u(z, w)
                    for z in self.vals["Z"] if self.mass(S=0, A=self.a1, W=w, Z=z)),
                   Fraction(0))

    def v(self, m, w) -> Fraction:
        """E[b(a', Z, m, w) | S=0, A=a', W=w], m HELD."""
        return sum((self.b(self.a1, z, m, w) * self.q(z, self.a1, w)
                    for z in self.vals["Z"] if self.mass(S=0, A=self.a1, W=w, Z=z)),
                   Fraction(0))

    def vbar(self, w) -> Fraction:
        return sum((self._pm(m, self.a0, w) * self.v(m, w)
                    for m in self.vals["M"] if self.mass(S=0, A=self.a0, W=w, M=m)),
                   Fraction(0))

    def theta(self) -> Fraction:
        """θ^T = Σ_w P(W=w | S=0) vbar(w): a covariate value with no target mass
        contributes nothing, so its regressions are never asked for.

        Fubini, checked EXACTLY at every covariate value with target mass:
        ū(w) and v̄(w) are one double sum in the two orders, so a difference is
        a fault in the definitions' implementation."""
        t0 = self.mass(S=0)
        if not t0:
            raise ZeroMassCell(("S",), (0,))
        total = Fraction(0)
        for w in self.vals["W"]:
            if not self.mass(S=0, W=w):
                continue
            ub, vb = self.ubar(w), self.vbar(w)
            if ub != vb:
                raise DefinitionMismatch(f"Fubini fails at W = {w}: ū = {ub} but v̄ = {vb}")
            total += self.mass(S=0, W=w) / t0 * vb
        return total


def tm_parts(law: DiscreteLaw, roles, arms) -> _TMParts:
    """Memoised :class:`_TMParts` for ``law`` (the law is part of the key)."""
    key = (id(law), tuple(sorted(dict(roles).items())), tuple(arms))
    hit = _TM_CACHE.get(key)
    if hit is None or hit.law is not law:
        if len(_TM_CACHE) > 256:
            _TM_CACHE.clear()
        hit = _TM_CACHE[key] = _TMParts(law, roles, arms)
    return hit


_TM_CACHE: Dict = {}

_MTP2_CACHE: Dict = {}


def mtp2_parts(law: DiscreteLaw, names: Mapping[str, str], tables) -> _MTP2Parts:
    key = (law, tuple(sorted(names.items())), tuple(tuple(t) for t in tables))
    if key not in _MTP2_CACHE:
        if len(_MTP2_CACHE) > 256:
            _MTP2_CACHE.clear()
        _MTP2_CACHE[key] = _MTP2Parts(law, tuple(sorted(names.items())), tables)
    return _MTP2_CACHE[key]


_IPSI2_CACHE: Dict = {}


def ipsi2_parts(law: DiscreteLaw, names: Mapping[str, str], delta) -> _IPSI2Parts:
    """The (cached) two-stage pieces of ``law``; ``names`` maps the roles
    ``X1, A1, X2, A2, Y`` to the law's coordinate names."""
    key = (law, tuple(sorted(names.items())), Fraction(delta))
    if key not in _IPSI2_CACHE:
        if len(_IPSI2_CACHE) > 256:
            _IPSI2_CACHE.clear()
        _IPSI2_CACHE[key] = _IPSI2Parts(law, tuple(sorted(names.items())), delta)
    return _IPSI2_CACHE[key]


def _selector_laws(spec: ProblemSpec, coords, vals) -> List[DiscreteLaw]:
    """For ``optimal_rule_value``: laws with NO tie, where the winning arm
    alternates across covariate strata, so both selector branches are tested.

    The generic grids above are symmetric, and symmetry is exactly what makes
    arm regressions tie; under a declared ``unique_argmax_almost_surely`` such a
    law is outside the model and skipped, which would leave too few laws.
    """
    if spec.estimand.kind != "optimal_rule_value":
        return []
    p = spec.estimand.params
    first, second = p["levels"]
    out = []
    for label, plan in (("arms-alternate", (first, second, first)),
                        ("arms-alternate-reversed", (second, first, second))):
        weights = []
        for pt in itertools.product(*vals):
            v = dict(zip(coords, pt))
            winner = plan[int(v[p["covariate"]]) % len(plan)]
            heavy = v[p["treatment"]] == winner and v[p["outcome"]] == vals[0][-1]
            weights.append(4 if heavy else 1)
        out.append(_grid_law(coords, vals, weights, label))
    return out


# ---------------------------------------------------------------------------
# IR evaluation
# ---------------------------------------------------------------------------
def _raw_support_bound(node: IRNode, binder: str, coordinate: str) -> bool:
    """Sufficient finite support evidence, never probability normalization."""
    if isinstance(node, Const):
        return node.value == 0
    if isinstance(node, RawDensity):
        return any(c == coordinate and a == RawBound(binder, coordinate)
                   for c, a in zip(node.binding.coordinates, node.args))
    if isinstance(node, Mul):
        return any(_raw_support_bound(a, binder, coordinate) for a in node.args)
    if isinstance(node, Add):
        return all(_raw_support_bound(a, binder, coordinate) for a in node.args)
    if isinstance(node, Pow):
        return node.exp > 0 and _raw_support_bound(node.base, binder, coordinate)
    if isinstance(node, RawIntegral):
        return node.binder != binder and _raw_support_bound(node.body, binder, coordinate)
    return False


def _raw_integration_values(node: RawIntegral, law: DiscreteLaw) -> tuple[Fraction, ...]:
    """Reference universe followed by integration cutoffs, shared by both backends.

    A declared finite universe dominates the source law. In contrast, lower/upper
    bounds select a subdomain and may exclude positive source-law mass.
    """
    if node.reference_measure != "counting":
        raise DiscreteLayerInapplicable(
            "raw Lebesgue reference integral has no exact finite-law evaluator")
    if node.coordinate not in law.coords:
        raise DiscreteLayerInapplicable(
            "raw integral coordinate is absent from the numerical law")
    index = law.coords.index(node.coordinate)
    if node.finite_domain is None:
        if not _raw_support_bound(node.body, node.binder, node.coordinate):
            raise DiscreteLayerInapplicable(
                "raw counting integral needs an explicit finite domain or a "
                "density support bound; P support alone cannot truncate it")
        # All listed points, including zero-mass points. Nested integration
        # takes the Cartesian coordinate universe, not just joint-support cells.
        values = tuple(sorted({point[index] for point in law.support}))
    else:
        values = node.finite_domain
        if any(probability > 0 and point[index] not in values
               for point, probability in zip(law.support, law.probs)):
            raise DiscreteLayerInapplicable(
                "positive source-law mass lies outside the declared finite reference domain")
    return tuple(value for value in values
                 if (node.lower is None or value >= node.lower)
                 and (node.upper is None or value <= node.upper))


def _raw_density_value(node: RawDensity, values: tuple[Fraction, ...],
                       law: DiscreteLaw) -> Fraction:
    """Evaluate the recorded current-law density, without implicit weighting."""
    if tuple(law.coords) != node.source_binding.coordinates:
        raise DiscreteLayerInapplicable(
            "raw density source coordinate order disagrees with numerical law")
    if any(modality != "discrete" for modality in node.source_binding.modality):
        raise DiscreteLayerInapplicable(
            "raw density has a continuous/Lebesgue source coordinate; "
            "a finite law does not supply that density")
    if any(probability < 0 for probability in law.probs):
        raise DiscreteLayerInapplicable("raw density evaluation requires a probability law")
    indices = tuple(law.coords.index(c) for c in node.binding.coordinates)
    return sum((probability for point, probability in zip(law.support, law.probs)
                if tuple(point[i] for i in indices) == values), Fraction(0))


def _bound_marginal_value(binding: DensityBinding, source: DensityBinding,
                          values: tuple[Fraction, ...], law: DiscreteLaw) -> Fraction:
    """Reuse raw-density validation and marginalization on the actual law."""
    if binding.role != (JOINT if len(binding.coordinates) == len(law.coords)
                        else RV_MARGINAL if len(binding.coordinates) == 1
                        else PARTIAL_MARGINAL):
        raise DiscreteLayerInapplicable("density binding has the wrong marginal role")
    try:
        node = RawDensity(binding, source, tuple(Const(value) for value in values))
    except ValueError as exc:
        raise DiscreteLayerInapplicable(str(exc)) from exc
    return _raw_density_value(node, values, law)


@dataclass(frozen=True, eq=False)
class _IdentityKey:
    """Constant-work memo key retaining its node, preventing identity reuse.

    Dataclass IR hashes recursively walk shared descendants on every lookup.
    Evaluation caches only need to recognize the very same immutable node;
    distinct equal nodes may safely be evaluated separately. Public structural
    equality, serialization and candidate/certificate hashes stay unchanged.
    """

    node: IRNode

    def __hash__(self):
        return id(self.node)

    def __eq__(self, other):
        return isinstance(other, _IdentityKey) and self.node is other.node


def _is_observed_affine(node: IRNode) -> bool:
    """``Obs``, a constant multiple of one, or a sum of such terms and constants."""
    if isinstance(node, Obs):
        return True
    if isinstance(node, Add):
        return all(isinstance(a, Const) or _is_observed_affine(a) for a in node.args)
    if isinstance(node, Mul):
        return all(isinstance(a, Const) or _is_observed_affine(a) for a in node.args)
    return False


def eval_ir(node: IRNode, obs: Mapping[str, Fraction], law: DiscreteLaw,
            params: Optional[Mapping[str, Fraction]] = None,
            nuisances: Optional[Mapping[str, Callable]] = None,
            cache: Optional[dict] = None, *,
            density_bindings: Optional[Mapping[str, DensityBinding]] = None,
            density_source: Optional[DensityBinding] = None,
            _raw_values: Optional[Mapping[str, Fraction]] = None) -> Fraction:
    """Evaluate a canonical candidate at observation ``obs`` under ``law``.

    Exact rational arithmetic throughout: the whole point of the IR refusing
    floats is that verification never silently compares approximations.

    ``cache`` (optional): a dict the CALLER keeps for one fixed (law, params,
    nuisances) triple across many observations. An ``Expectation`` is a constant and a
    ``CondExp`` a function of its conditioning coordinates only, so their values are
    memoised by node (and conditioning key); nothing else is. Exact values, the same
    ones; only the repeated sums are saved. The memo is bound to the first (law,
    params, nuisances) it serves: a later call with another law object, other
    parameters or other nuisances raises ``ValueError`` rather than return another
    law's values.
    """
    params = dict(params or {})
    nuisances = dict(nuisances or {})
    density_bindings = dict(density_bindings or {})
    if cache is not None:
        context = cache.setdefault(("__context__",),
                                   (law, params, nuisances, density_bindings, density_source))
        if (context[0] is not law or context[1] != params or context[2] != nuisances
                or context[3] != density_bindings or context[4] != density_source):
            raise ValueError("eval_ir: the memo was filled under another law, other "
                             "parameters or other nuisances; pass a fresh cache")

    # Private lexical environment for exact subtrees inside interval propagation;
    # an uncertain root does not erase the enclosing integral's bound values.
    raw_values: dict[str, Fraction] = dict(_raw_values or {})
    raw_memo = cache if cache is not None else {}

    def ev(n: IRNode, o: Mapping[str, Fraction]) -> Fraction:
        if isinstance(n, Const):
            return n.value
        if isinstance(n, RawBound):
            if n.binder not in raw_values:
                raise ValueError("raw coordinate has no active lexical binder")
            return raw_values[n.binder]
        if isinstance(n, RawDensity):
            density_values = tuple(ev(arg, o) for arg in n.args)
            density_key = ("raw-density", n.binding, n.source_binding,
                           n.source_law, density_values)
            if density_key not in raw_memo:
                raw_memo[density_key] = _raw_density_value(n, density_values, law)
            return raw_memo[density_key]
        if isinstance(n, RawIntegral):
            if n.binder in raw_values:
                raise ValueError("raw integral reuses an active lexical binder")
            integration_values = _raw_integration_values(n, law)
            integral_key = ("raw-integral", n, tuple(sorted(raw_values.items())), tuple(sorted(o.items())))
            if integral_key in raw_memo:
                return raw_memo[integral_key]
            total = Fraction(0)
            try:
                for value in integration_values:
                    raw_values[n.binder] = value
                    # A zero density does not license ignoring an undefined
                    # quotient elsewhere in the integrand.
                    total += ev(n.body, o)
            finally:
                raw_values.pop(n.binder, None)
            raw_memo[integral_key] = total
            return total
        if isinstance(n, Obs):
            if n.name not in o:
                raise KeyError(f"observation coordinate {n.name!r} not supplied")
            return o[n.name]
        if isinstance(n, ScalarParam):
            if n.name not in params:
                raise KeyError(f"scalar parameter {n.name!r} not supplied")
            return params[n.name]
        if isinstance(n, Indicator):
            return Fraction(1) if ev(n.target, o) == n.value else Fraction(0)
        if isinstance(n, Step):
            return Fraction(1) if ev(n.arg, o) >= 0 else Fraction(0)
        if isinstance(n, StrictStep):
            # 1{arg > 0}: differs from Step exactly on the tie, which carries
            # positive mass on a discrete law -- where this layer can tell them apart.
            return Fraction(1) if ev(n.arg, o) > 0 else Fraction(0)
        if isinstance(n, Select):
            vals = [ev(a, o) for a in n.args]
            return max(vals) if n.op == "max" else min(vals)
        if isinstance(n, Exp):
            # `exp` is irrational, so this layer's exactness guarantee cannot
            # hold through it. Silently switching to floats
            # would make "error is exactly zero" mean something weaker without
            # saying so.
            raise TypeError(
                "exp() has no exact rational value; the discrete verifier "
                "cannot evaluate a candidate containing it"
            )
        if isinstance(n, Nuisance):
            args = tuple(ev(a, o) for a in n.args)
            if n.name in nuisances:
                return Fraction(nuisances[n.name](*args, law=law))
            if n.name in density_bindings:
                if density_source is None:
                    raise DiscreteLayerInapplicable("current-law joint density binding is absent")
                if density_bindings[n.name].name != n.name:
                    raise DiscreteLayerInapplicable("density head disagrees with its binding")
                return _bound_marginal_value(density_bindings[n.name], density_source, args, law)
            raise KeyError(f"nuisance {n.name!r} not supplied")
        if isinstance(n, Density):
            binding = density_bindings.get(f"f_{n.coord}")
            if binding is not None:
                if density_source is None:
                    raise DiscreteLayerInapplicable("current-law joint density binding is absent")
                if binding.name != f"f_{n.coord}":
                    raise DiscreteLayerInapplicable("density head disagrees with its binding")
                return _bound_marginal_value(binding, density_source, (ev(n.at, o),), law)
            raise DiscreteLayerInapplicable(
                f"the candidate contains the marginal density f_{n.coord} at a "
                f"point; a finitely supported law has no Lebesgue density, and a "
                f"functional whose derivative involves one is not pathwise "
                f"differentiable on such a law."
            )
        if isinstance(n, Expectation):
            memo_key: tuple = ("E", _IdentityKey(n))
            if cache is not None and memo_key in cache:
                return cache[memo_key]
            total = Fraction(0)
            for pt, p in zip(law.support, law.probs):
                total += p * ev(n.body, dict(zip(law.coords, pt)))
            if cache is not None:
                cache[memo_key] = total
            return total
        if isinstance(n, CondExp):
            # E[g | Z = z] = Σ_{o : Z(o)=z} P(o) g(o) / P(Z = z), computed as a
            # weighted cell mean directly from the law. No model is fitted and
            # no floating-point matching happens: the conditioning coordinates
            # take exactly-rational values on a finite support, so the cell is
            # the set of support points whose conditioning subvector is equal
            # to the CURRENT observation's.
            #
            # The current observation is `o`, not the integration point: this
            # node is a function of ω through the conditioning coordinates,
            # while its body is integrated. Reading the cell key off the
            # integration point instead would turn the whole node into the
            # scalar E[g], which is the exact collapse the separate
            # constructor exists to prevent.
            for c in n.given:
                if c not in law.coords:
                    raise KeyError(
                        f"conditioning coordinate {c!r} is not a coordinate of "
                        f"the law ({', '.join(law.coords)})"
                    )
                if c not in o:
                    raise KeyError(
                        f"conditioning coordinate {c!r} not supplied in the "
                        f"observation"
                    )
            idx = [law.coords.index(c) for c in n.given]
            key = tuple(o[c] for c in n.given)
            memo_key = ("C", _IdentityKey(n), key)
            if cache is not None and memo_key in cache:
                return cache[memo_key]
            num = Fraction(0)
            den = Fraction(0)
            for pt, p in zip(law.support, law.probs):
                if tuple(pt[i] for i in idx) != key:
                    continue
                den += p
                if p:
                    num += p * ev(n.body, dict(zip(law.coords, pt)))
            if den == 0:
                raise ZeroMassCell(n.given, key)
            if cache is not None:
                cache[memo_key] = num / den
            return num / den
        if isinstance(n, EventCondExp):
            # E[g | V_c = level_c (c ∈ events), V_g = o_g (g ∈ given)]: the
            # levels are expressions in the CURRENT observation's scope (a
            # fixed regime is a constant, a shift is `A* + δ`), evaluated here;
            # the body is averaged over the cell, never read at `o`. A null
            # event is a positivity failure, never a value.
            fixed = [(c, ev(lvl, o)) for c, lvl in n.events]
            keyed = fixed + [(c, o[c]) for c in n.given]
            cell_idx = [(law.coords.index(c), v) for c, v in keyed]
            num = Fraction(0)
            den = Fraction(0)
            for pt, p in zip(law.support, law.probs):
                if any(pt[i] != v for i, v in cell_idx):
                    continue
                den += p
                if p:
                    num += p * ev(n.body, dict(zip(law.coords, pt)))
            if den == 0:
                raise ZeroMassCell(tuple(c for c, _ in keyed), tuple(v for _, v in keyed))
            return num / den
        if isinstance(n, Add):
            return sum((ev(a, o) for a in n.args), Fraction(0))
        if isinstance(n, Mul):
            # ``0 · (1/0)`` is read as 0 ONLY when the zero factor is
            # observed-affine (``_is_observed_affine``): an observed coordinate, or
            # a sum/product of observed coordinates and constants (the treatment
            # indicator ``A``, ``1 − A``). That is the factor that makes an AIPW
            # arm vanish by the model's own definition (``A = 0`` a.s. where
            # ``π = 0``), and it matches Lean's ``x / 0 = 0``. The test is
            # structural (it depends on the observation, not on the law). A zero
            # DENSITY, nuisance or conditional-expectation factor never cancels a
            # pole: a missing denominator at zero density stays an error. A pole
            # that no such factor cancels still raises.
            out = Fraction(1)
            pole = None
            observed_zero = False
            for a in n.args:
                try:
                    v = ev(a, o)
                except ZeroDivisionError as exc:
                    pole = exc
                    continue
                out *= v
                if v == 0 and _is_observed_affine(a):
                    observed_zero = True
            if pole is not None:
                if observed_zero:
                    return Fraction(0)
                raise pole
            return out
        if isinstance(n, Pow):
            base = ev(n.base, o)
            if n.exp < 0 and base == 0:
                raise ZeroDivisionError("zero base with negative exponent")
            return base ** n.exp
        if isinstance(n, (StieltjesIntegral, BoundVar)):
            # an integral on the time axis against a REGISTERED measure (the
            # Cox baseline hazard Λ). The measure is an object of the MODEL, not of a
            # finitely supported law, and the model it belongs to takes it atomless:
            # no law this layer carries has one, so there is nothing to evaluate.
            raise DiscreteLayerInapplicable(
                "the candidate integrates against a registered measure on the time "
                "axis (a Stieltjes integral); a finitely supported law carries no "
                "atomless measure of that kind, so this exact layer has no value for "
                "it.")
        raise TypeError(f"cannot evaluate IR node {type(n).__name__}")

    return ev(node, obs)


# ---------------------------------------------------------------------------
# Estimand evaluation — built from the SPEC, independently of the derivation
# ---------------------------------------------------------------------------
def _arm_params(spec: ProblemSpec, law: "DiscreteLaw") -> Dict[str, Fraction]:
    """Law-dependent centring scalars ``psi_<level>``, one per treatment arm.

    ``psi_plug`` alone is not enough for a contrast: the ATE's influence
    function references Ψ_treated and Ψ_control separately, and they are
    different numbers.
    """
    kind = spec.estimand.kind
    if kind not in ("potential_outcome_mean", "ate"):
        return {}
    from .pipeline import _arm_levels, _tag

    p = spec.estimand.params
    out_name, trt_name = p["outcome"], p["treatment"]
    cov_name = p["covariate"]
    zi = law.coords.index(cov_name)
    xi = law.coords.index(trt_name)
    yi = law.coords.index(out_name)

    out: Dict[str, Fraction] = {}
    for level in _arm_levels(spec):
        total = Fraction(0)
        for z in sorted({pt[zi] for pt in law.support}):
            pz = sum((pr for pt, pr in zip(law.support, law.probs)
                      if pt[zi] == z), Fraction(0))
            den = sum((pr for pt, pr in zip(law.support, law.probs)
                       if pt[zi] == z and pt[xi] == level), Fraction(0))
            if den == 0:
                if pz == 0:
                    continue
                raise _positivity_failure(trt_name, level, cov_name, z, out_name)
            num = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                       if pt[zi] == z and pt[xi] == level), Fraction(0))
            total += pz * (num / den)
        out[f"psi_{_tag(level)}"] = total
    return out


def law_scalars(spec: ProblemSpec, law: "DiscreteLaw",
                psi_value: Optional[Fraction] = None) -> Dict[str, Fraction]:
    """Every law-dependent scalar a candidate may mention, valued at ``law``.

    These are Ψ(P) under the spec's ``parameter_name`` and, for a contrast, the
    per-arm centring scalars ``psi_<level>``. Each is computed from the spec's own
    definition on this law, never taken as a fixed number and never from the
    derivation. The discrete numerical verifier and the tangent-membership check
    both take their scalars from here, so neither can lack one the other has.
    The continuous layers do not use it; they refuse the
    contrast kinds instead.

    ``psi_value`` is Ψ at this law when the caller has already computed it (or
    supplied it); the arm scalars are still computed from the law.
    """
    if spec.estimand.kind == "expression" and _has_target_roots(spec.estimand.params["program"]):
        from .target_eval import evaluate_target_result

        result = evaluate_target_result(spec.estimand.params["program"], law)
        out = result.law_scalars
        if spec.estimand.parameter_name in out:
            raise TargetEvaluationError("root parameter shadows the outer target parameter")
        out[spec.estimand.parameter_name] = result.value if psi_value is None else psi_value
        return out
    out = {spec.estimand.parameter_name:
           psi_evaluator(spec)(law) if psi_value is None else psi_value}
    out.update(_arm_params(spec, law))
    return out


def _has_target_roots(program: TargetProgram) -> bool:
    stack = [program.body, *(body for _, body in program.definitions)]
    while stack:
        node = stack.pop()
        if node.op == "root":
            return True
        stack.extend(node.args)
    return False


class _RootTargetEvaluator:
    """Independent target values with cumulative exactness and certified bounds."""

    def __init__(self, program: TargetProgram):
        self.program = program
        self.exact_arithmetic = True
        self.inexact_note = (
            "Irrational selected roots use certified rational intervals; target and "
            "candidate uncertainty is retained. This finite-law numerical support "
            "is not a pathwise-differentiability or Lean proof.")
        self.max_target_uncertainty = Fraction(0)
        self.max_difference_uncertainty = Fraction(0)

    def evaluate_result(self, law: DiscreteLaw) -> TargetEvaluation:
        # A frozen dataclass need not have deeply immutable contents: callers
        # may supply probability/support lists. Revalidate and snapshot the
        # current law rather than reusing a result by object identity.
        from .target_eval import evaluate_target_result

        result = evaluate_target_result(self.program, law)
        self.exact_arithmetic = self.exact_arithmetic and result.exact_arithmetic
        self.max_target_uncertainty = max(
            self.max_target_uncertainty, _interval_radius(result.value, result.interval))
        return result

    def __call__(self, law: DiscreteLaw) -> Fraction:
        return self.evaluate_result(law).value


def psi_evaluator(spec: ProblemSpec) -> Callable[[DiscreteLaw], Fraction]:
    """Return ``Ψ(·)`` as a plain function of a discrete law.

    Written directly against the typed spec. Sharing code with the
    symbolic pipeline here would make the verifier confirm the derivation's own
    assumptions instead of challenging them.
    """
    kind = spec.estimand.kind
    p = spec.estimand.params

    if kind == "expression":
        from .target_eval import evaluate_target

        if _has_target_roots(p["program"]):
            return _RootTargetEvaluator(p["program"])
        return lambda law: evaluate_target(p["program"], law)

    if kind == "constant":
        c = p["value"]
        return lambda law: Fraction(c)

    if kind == "mean":
        name = p["of"]

        def psi_mean(law: DiscreteLaw) -> Fraction:
            i = law.coords.index(name)
            return sum((pr * pt[i] for pt, pr in zip(law.support, law.probs)),
                       Fraction(0))

        return psi_mean

    if kind == "moment":
        name, power = p["of"], p["power"]

        def psi_moment(law: DiscreteLaw) -> Fraction:
            i = law.coords.index(name)
            return sum((pr * pt[i] ** power
                        for pt, pr in zip(law.support, law.probs)), Fraction(0))

        return psi_moment

    if kind == "covariance":
        a_name, b_name = p["of"], p["other"]

        def psi_cov(law: DiscreteLaw) -> Fraction:
            ia, ib = law.coords.index(a_name), law.coords.index(b_name)
            ma = sum((pr * pt[ia] for pt, pr in zip(law.support, law.probs)), Fraction(0))
            mb = sum((pr * pt[ib] for pt, pr in zip(law.support, law.probs)), Fraction(0))
            return sum((pr * (pt[ia] - ma) * (pt[ib] - mb)
                        for pt, pr in zip(law.support, law.probs)), Fraction(0))

        return psi_cov

    if kind == "ratio_of_means":
        n_name, d_name = p["numerator"], p["denominator"]

        def psi_ratio(law: DiscreteLaw) -> Fraction:
            i_n, i_d = law.coords.index(n_name), law.coords.index(d_name)
            num = sum((pr * pt[i_n] for pt, pr in zip(law.support, law.probs)),
                      Fraction(0))
            den = sum((pr * pt[i_d] for pt, pr in zip(law.support, law.probs)),
                      Fraction(0))
            if den == 0:
                raise ZeroDivisionError(
                    "E[denominator] = 0 under this law; the ratio functional is "
                    "undefined there and the law violates the model assumption"
                )
            return num / den

        return psi_ratio

    if kind == "variance":
        name = p["of"]

        def psi_var(law: DiscreteLaw) -> Fraction:
            i = law.coords.index(name)
            m = sum((pr * pt[i] for pt, pr in zip(law.support, law.probs)), Fraction(0))
            return sum((pr * (pt[i] - m) ** 2
                        for pt, pr in zip(law.support, law.probs)), Fraction(0))

        return psi_var

    if kind == "cox_score_root":
        root = _cox_root_evaluator(spec)
        if spec.estimand.scale == "log":
            return _log_of_root(root)
        return root

    if kind == "shifted_policy_mean":
        # a finitely supported law cannot carry a continuous treatment
        # under a translation -- d(a) = a + δ moves the top support point off
        # the support, which breaks positivity and changes the estimand. The
        # whole-line layer (autoeif.numeric_shift) carries this kind.
        raise DiscreteLayerInapplicable(
            "the treatment is continuous and translated by δ: a finitely "
            "supported law moves mass off its own support under the shift, so "
            "θ = E[m(A + δ, L)] is not identified on it; the whole-line "
            "continuous layer tests this estimand")

    if kind == "stochastic_dose_response":
        # the intervention density ϖ is the LEBESGUE density of a
        # continuous treatment, and the typed derivation's atoms say so (the
        # marginal density of A at a point, A redrawn w.r.t. Lebesgue measure).
        # On a finitely supported law ϖ is a pmf, those atoms have no value, and
        # Kennedy et al.'s positivity bound concerns the density. The
        # compact-support continuous layer (autoeif.numeric_dose) carries this
        # kind.
        raise DiscreteLayerInapplicable(
            "the treatment is continuous and the intervention density ϖ is its "
            "Lebesgue marginal density, a functional of P: a finitely supported "
            "law has no such density, so the candidate's ϖ(A) and its redraws of "
            "A from ϖ have no value there; the compact-support continuous layer "
            "tests this estimand")

    if kind == "cox_ph_score_operator":
        # θ is the coefficient of van der Vaart's Cox model, whose baseline
        # hazard Λ is ATOMLESS; the candidate integrates against Λ. A finitely
        # supported law is in no such model, and on one the Breslow-increment
        # formula is the influence function of the partial-likelihood root, not
        # the Cox-model EIF: in discrete
        # time the information operator carries a (1 - ΔΛ) correction. The
        # continuous Cox-model layer (autoeif.numeric_cox) tests this estimand.
        raise DiscreteLayerInapplicable(
            "θ is the coefficient of van der Vaart's Cox model, whose baseline hazard "
            "Λ is atomless and which the candidate integrates against: no finitely "
            "supported law is in that model (on one, the formula is the influence "
            "function of the partial-likelihood root, the cox_score_root estimand, not the "
            "Cox-model EIF); the continuous Cox-model layer tests this estimand")
    if kind == "discounted_policy_value":
        # Ψ depends on the symbolic evaluation policy, initial law (and γ when
        # symbolic); the discounted layer (autoeif.numeric_discounted) binds them at
        # every member of a stated family and carries this kind.
        raise DiscreteLayerInapplicable(
            "the evaluation policy and the initial law are symbolic, so Ψ has no value "
            "without their tables; the discounted layer (autoeif.numeric_discounted) "
            "tests this kind at a stated family of them")
    if kind == "trajectory_policy_value":
        # Ψ depends on the evaluation policy, which the spec names but does not
        # tabulate (it is symbolic: fixed, known, arbitrary). The policy-family layer
        # (autoeif.numeric_policy) binds it at every member of a stated family and
        # carries this kind; a single Ψ without a policy has no value here.
        raise DiscreteLayerInapplicable(
            "the evaluation policy is symbolic, so Ψ has no value without a policy "
            "table; the policy-family layer (autoeif.numeric_policy) tests this kind at "
            "every member of a stated family of policies")

    if kind == "fixed_reference_selected_mean":
        # Ψ(P) = Σ_x G_0(x) · E_P[Y | R = 1, X = x], computed the way it is
        # WRITTEN from the declared table and the law -- no weighting identity,
        # no code shared with the derivation.
        if p["reference_measure"] != "counting":
            raise DiscreteLayerInapplicable(
                "the reference density is with respect to Lebesgue measure, so "
                "Ψ is not defined on a finitely supported law")
        table = p.get("reference_law")
        if not table:
            raise DiscreteLayerInapplicable(
                "the fixed reference law G_0 was not declared "
                "('estimand.reference_law'), so Ψ cannot be evaluated "
                "independently; nothing is assumed in its place")
        out_f, ind_f, cov_f = p["outcome"], p["indicator"], p["covariate"]

        def psi_fixed(law: DiscreteLaw) -> Fraction:
            yi, ri, xi = (law.coords.index(out_f), law.coords.index(ind_f),
                          law.coords.index(cov_f))
            total = Fraction(0)
            for x, g in table:
                if g == 0:
                    continue
                px = sum((pr for pt, pr in zip(law.support, law.probs)
                          if pt[xi] == x), Fraction(0))
                if px == 0:
                    raise EstimandUndefined(
                        f"G_0 is not dominated by the law of {cov_f}: "
                        f"G_0({cov_f} = {x}) = {g} > 0 but P({cov_f} = {x}) = 0")
                den = sum((pr for pt, pr in zip(law.support, law.probs)
                           if pt[xi] == x and pt[ri] == 1), Fraction(0))
                if den == 0:
                    raise _positivity_failure(ind_f, 1, cov_f, x, out_f)
                num = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                           if pt[xi] == x and pt[ri] == 1), Fraction(0))
                total += g * (num / den)
            return total

        return psi_fixed

    if kind == "mar_mean":
        out_i_name, ind_name, cov_name = p["outcome"], p["indicator"], p["covariate"]

        def psi_mar(law: DiscreteLaw) -> Fraction:
            yi = law.coords.index(out_i_name)
            ri = law.coords.index(ind_name)
            zi = law.coords.index(cov_name)
            zs = sorted({pt[zi] for pt in law.support})
            total = Fraction(0)
            for z in zs:
                pz = sum((pr for pt, pr in zip(law.support, law.probs) if pt[zi] == z),
                         Fraction(0))
                denom = sum((pr for pt, pr in zip(law.support, law.probs)
                             if pt[zi] == z and pt[ri] == 1), Fraction(0))
                if denom == 0:
                    if pz == 0:
                        continue
                    raise _positivity_failure(ind_name, 1, cov_name, z, out_i_name)
                num = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                           if pt[zi] == z and pt[ri] == 1), Fraction(0))
                total += pz * (num / denom)
            return total

        return psi_mar

    if kind == "iterated_mean":
        of_name, given = p["of"], tuple(p["given"])

        def psi_iterated(law: DiscreteLaw) -> Fraction:
            # Computed the way it is *written* — stratify, average within strata,
            # then average the strata — not by silently invoking the tower
            # property. If the derivation's collapse to E[Y] were wrong, this
            # would disagree with it.
            yi = law.coords.index(of_name)
            gi = [law.coords.index(c) for c in given]
            strata = sorted({tuple(pt[i] for i in gi) for pt in law.support})
            total = Fraction(0)
            for stratum in strata:
                mass = sum(
                    (pr for pt, pr in zip(law.support, law.probs)
                     if tuple(pt[i] for i in gi) == stratum),
                    Fraction(0),
                )
                if mass == 0:
                    continue
                inner = sum(
                    (pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                     if tuple(pt[i] for i in gi) == stratum),
                    Fraction(0),
                ) / mass
                total += mass * inner
            return total

        return psi_iterated

    if kind == "expected_conditional_variance":
        of_name, given = p["of"], tuple(p["given"])

        def psi_ecv(law: DiscreteLaw) -> Fraction:
            """Ψ(P) = E_P[(Y − E_P[Y | Z])²], the expected conditional variance.

            Computed the way it is WRITTEN: form the cell mean inside each
            conditioning stratum, subtract it pointwise, square, and average
            over the joint law. In particular it does NOT use the identity
            E[(Y − m(Z))²] = E[Y²] − E[m(Z)²]; if the derivation leaned on that
            identity and got it wrong, this would disagree rather than agree.
            """
            yi = law.coords.index(of_name)
            gi = [law.coords.index(c) for c in given]
            cell_mass: Dict[tuple, Fraction] = {}
            cell_sum: Dict[tuple, Fraction] = {}
            for pt, pr in zip(law.support, law.probs):
                key = tuple(pt[i] for i in gi)
                cell_mass[key] = cell_mass.get(key, Fraction(0)) + pr
                cell_sum[key] = cell_sum.get(key, Fraction(0)) + pr * pt[yi]
            total = Fraction(0)
            for pt, pr in zip(law.support, law.probs):
                if pr == 0:
                    continue
                key = tuple(pt[i] for i in gi)
                mass = cell_mass[key]
                # `pr > 0` forces `mass ≥ pr > 0`, so the cell mean exists
                # wherever it is used. A null cell contributes nothing and is
                # never consulted -- since the
                # conditional mean is not identified there.
                m = cell_sum[key] / mass
                total += pr * (pt[yi] - m) ** 2
            return total

        return psi_ecv

    if kind in ("potential_outcome_mean", "ate"):
        out_name, trt_name = p["outcome"], p["treatment"]
        cov_name = p["covariate"]

        def _arm(law: DiscreteLaw, level: Fraction) -> Fraction:
            """Ψ_a = Σ_z P(z) · E[Y | X = a, Z = z], the g-formula directly.

            Computed the way it is written -- stratify, regress within stratum,
            average over the covariate margin -- not via any weighting identity.
            A stratum with no mass contributes nothing. A stratum WITH mass but
            no observations at this level is a positivity failure: the
            regression is not identified there, so neither is Ψ_a, and the law
            is refused rather than given an invented zero.
            """
            zi = law.coords.index(cov_name)
            xi = law.coords.index(trt_name)
            yi = law.coords.index(out_name)
            total = Fraction(0)
            for z in sorted({pt[zi] for pt in law.support}):
                pz = sum((pr for pt, pr in zip(law.support, law.probs)
                          if pt[zi] == z), Fraction(0))
                den = sum((pr for pt, pr in zip(law.support, law.probs)
                           if pt[zi] == z and pt[xi] == level), Fraction(0))
                if den == 0:
                    if pz == 0:
                        continue
                    raise _positivity_failure(trt_name, level, cov_name, z, out_name)
                num = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                           if pt[zi] == z and pt[xi] == level), Fraction(0))
                total += pz * (num / den)
            return total

        if kind == "potential_outcome_mean":
            level = p["level"]
            return lambda law: _arm(law, level)

        treated, control = p["levels"]
        return lambda law: _arm(law, treated) - _arm(law, control)

    if kind == "modified_treatment_policy_mean":
        o_name, t_name, c_name = p["outcome"], p["treatment"], p["covariate"]
        pol = dict(p["policy"])

        def psi_mtp(law: DiscreteLaw) -> Fraction:
            """Σ_{s,l} m(d(s), l) P(A=s, L=l), the g-formula on the law itself.
            A reached cell (d(s), l) with no mass, while (s, l) has mass, is a
            positivity failure: the regression there is not identified."""
            ai, li, yi = (law.coords.index(t_name), law.coords.index(c_name),
                          law.coords.index(o_name))

            def mass(a, lv):
                return sum((pr for pt, pr in zip(law.support, law.probs)
                            if pt[ai] == a and pt[li] == lv), Fraction(0))
            total = Fraction(0)
            for s in p["levels"]:
                for lv in p["covariate_levels"]:
                    w = mass(s, lv)
                    if w == 0:
                        continue
                    t = pol[s]
                    den = mass(t, lv)
                    if den == 0:
                        raise _positivity_failure(t_name, t, c_name, lv, o_name)
                    num = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                               if pt[ai] == t and pt[li] == lv), Fraction(0))
                    total += w * num / den
            return total

        return psi_mtp

    if kind == "incremental_propensity_mean":
        o_name, t_name, c_name = p["outcome"], p["treatment"], p["covariate"]
        if p["delta_symbolic"]:
            raise DiscreteLayerInapplicable(
                "δ is symbolic; the pipeline evaluates the identity at each "
                "member of a stated δ family instead")
        delta = p["delta"]

        def psi_ipsi(law: DiscreteLaw) -> Fraction:
            """Σ_x P(X=x) · (δπμ₁ + (1−π)μ₀)/(δπ + 1 − π), from the law itself.

            An arm with no mass at x carries weight zero there, so its
            (undefined) regression is never needed: no positivity.
            """
            zi = law.coords.index(c_name)
            ai = law.coords.index(t_name)
            yi = law.coords.index(o_name)
            total = Fraction(0)
            for x in sorted({pt[zi] for pt in law.support}):
                px = sum((pr for pt, pr in zip(law.support, law.probs) if pt[zi] == x),
                         Fraction(0))
                if px == 0:
                    continue
                parts = {}
                for a in (Fraction(0), Fraction(1)):
                    m = sum((pr for pt, pr in zip(law.support, law.probs)
                             if pt[zi] == x and pt[ai] == a), Fraction(0))
                    s = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                             if pt[zi] == x and pt[ai] == a), Fraction(0))
                    parts[a] = (m, s)
                pi = parts[Fraction(1)][0] / px
                den = delta * pi + 1 - pi
                val = Fraction(0)
                if parts[Fraction(1)][0]:
                    val += delta * pi * (parts[Fraction(1)][1] / parts[Fraction(1)][0])
                if parts[Fraction(0)][0]:
                    val += (1 - pi) * (parts[Fraction(0)][1] / parts[Fraction(0)][0])
                total += px * val / den
            return total

        return psi_ipsi

    if kind == "stochastic_mediation_tilt":
        if p["epsilon_symbolic"]:
            raise DiscreteLayerInapplicable(
                "ε is symbolic; the pipeline evaluates the identity at each "
                "member of a stated ε family instead")
        roles_smt = {"Y": p["outcome"], "A": p["treatment"], "Z": p["mediator"],
                     "W": p["covariate"]}
        eps_smt = p["epsilon"]

        def psi_smt(law: DiscreteLaw) -> Fraction:
            """θ(δ) = Σ_{z,w} P(z, w) Σ_a m(a, z, w) g_δ(a | w), Theorem 1."""
            return smt_parts(law, roles_smt).theta(eps_smt)

        return psi_smt

    if kind == "transported_mediation":
        roles_tm = {"S": p["population"], "W": p["covariate"], "A": p["treatment"],
                    "Z": p["intermediate"], "M": p["mediator"], "Y": p["outcome"]}
        arms_tm = (p["active"], p["control"])

        def psi_tm(law: DiscreteLaw) -> Fraction:
            """θ^T = Σ_w P(W=w | S=0) Σ_{z,m} b(a',z,m,w) q(z|a',w) p(m|a*,w)."""
            return tm_parts(law, roles_tm, arms_tm).theta()

        return psi_tm

    if kind == "modified_treatment_policy_longitudinal":
        (c1, t1), (c2, t2) = p["stages"]
        roles2 = {"L1": c1, "A1": t1, "L2": c2, "A2": t2, "Y": p["outcome"]}
        tables = p["policy"]

        def psi_mtp2(law: DiscreteLaw) -> Fraction:
            """θ = E[m₁(d₁(A₁, L₁), L₁)] with m₁ = E[m₂(d₂(A₂, L₂), H₂) | A₁, L₁],
            summed off the law itself (Theorem 1)."""
            return mtp2_parts(law, roles2, tables).theta()

        return psi_mtp2

    if kind == "incremental_propensity_longitudinal":
        if p["delta_symbolic"]:
            raise DiscreteLayerInapplicable(
                "δ is symbolic; the pipeline evaluates the identity at each "
                "member of a stated δ family instead")
        (c1, t1), (c2, t2) = p["stages"]
        roles = {"X1": c1, "A1": t1, "X2": c2, "A2": t2, "Y": p["outcome"]}
        delta2 = p["delta"]

        def psi_ipsi2(law: DiscreteLaw) -> Fraction:
            """Σ_{x₁} P(X₁=x₁) R₁(x₁), with m₁ = E[R₂ | X₁, A₁] summed off the law
            itself (Kennedy 2019, Remark 2). No positivity: an empty cell carries weight 0."""
            return ipsi2_parts(law, roles, delta2).psi()

        return psi_ipsi2

    if kind == "optimal_rule_value":
        o_name, t_name, c_name = p["outcome"], p["treatment"], p["covariate"]
        first, second = p["levels"]
        unique = "unique_argmax_almost_surely" in p["hypotheses"]

        def psi_orv(law: DiscreteLaw) -> Fraction:
            """Σ_z P(Z=z) · max{m_a(z), m_b(z)}, from the law's own masses."""
            zi = law.coords.index(c_name)
            xi = law.coords.index(t_name)
            yi = law.coords.index(o_name)
            total = Fraction(0)
            for z in sorted({pt[zi] for pt in law.support}):
                pz = sum((pr for pt, pr in zip(law.support, law.probs)
                          if pt[zi] == z), Fraction(0))
                if pz == 0:
                    continue
                means = []
                for lvl in (first, second):
                    den = sum((pr for pt, pr in zip(law.support, law.probs)
                               if pt[zi] == z and pt[xi] == lvl), Fraction(0))
                    if den == 0:
                        raise _positivity_failure(t_name, lvl, c_name, z, o_name)
                    num = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                               if pt[zi] == z and pt[xi] == lvl), Fraction(0))
                    means.append(num / den)
                if unique and means[0] == means[1]:
                    raise LawOutsideDeclaredModel(
                        f"the arm regressions tie at {c_name} = {z} (mass {pz}), "
                        f"which the declared unique_argmax_almost_surely excludes")
                total += pz * max(means)
            return total

        return psi_orv

    if kind == "cdf":
        name, at = p["of"], p["at"]

        def psi_cdf(law: DiscreteLaw) -> Fraction:
            i = law.coords.index(name)
            return sum((pr for pt, pr in zip(law.support, law.probs)
                        if pt[i] <= at), Fraction(0))

        return psi_cdf

    def _polynomial_value(terms, law: DiscreteLaw) -> Fraction:
        """``Σ_t c_t Π_j E[monomial_j]`` evaluated directly under ``law``."""
        def moment(mono) -> Fraction:
            idx = [(law.coords.index(c), e) for c, e in mono]
            acc = Fraction(0)
            for pt, pr in zip(law.support, law.probs):
                value = Fraction(1)
                for i, e in idx:
                    value *= pt[i] ** e
                acc += pr * value
            return acc

        total = Fraction(0)
        for coeff, moments in terms:
            factor = Fraction(coeff)
            for mono in moments:
                factor *= moment(mono)
            total += factor
        return total

    if kind == "polynomial_moment":
        terms = p["terms"]
        return lambda law: _polynomial_value(terms, law)

    if kind == "ratio_of_polynomials":
        num_terms, den_terms = p["numerator"], p["denominator"]

        def psi_ratio_poly(law: DiscreteLaw) -> Fraction:
            den = _polynomial_value(den_terms, law)
            if den == 0:
                raise ZeroDivisionError(
                    "the denominator polynomial is 0 under this law; the ratio "
                    "functional is undefined there and the law violates the "
                    "model assumption"
                )
            return _polynomial_value(num_terms, law) / den

        return psi_ratio_poly

    if kind == "estimating_equation":
        return _estimating_equation_evaluator(spec)

    raise NotImplementedError(f"no independent Ψ evaluator for estimand kind {kind!r}")


#: Certified half-width of the isolating interval a non-rational root is refined
#: to. Finite differences divide a difference of two such roots by ``2h`` with
#: ``h ≥ 1/8000``, so the error this contributes is below ``2⁻¹¹⁵`` — far under
#: any tolerance in use — and it is REPORTED, never rounded away.
_ROOT_EPS = sp.Rational(1, 2 ** 128)


def _moment_with_indicators(law: DiscreteLaw, mono, inds) -> Fraction:
    """``E_P[Π coord^e · Π 1{coord ⋈ b}]`` for FIXED thresholds, exactly."""
    idx = [(law.coords.index(c), e) for c, e in mono]
    ind = [(law.coords.index(c), op, b) for c, op, (_a, b) in inds]
    acc = Fraction(0)
    for pt, pr in zip(law.support, law.probs):
        if pr == 0:
            continue
        value = pr
        for i, e in idx:
            value *= pt[i] ** e
        for i, op, b in ind:
            v = pt[i]
            hit = ((op == "<=" and v <= b) or (op == "<" and v < b)
                   or (op == ">=" and v >= b) or (op == ">" and v > b))
            if not hit:
                value = Fraction(0)
                break
        acc += value
    return acc


def _cox_cells(spec: ProblemSpec, law: DiscreteLaw):
    """``[(t, δ, x, p)]`` over the law's positive-mass cells, checked for the kind."""
    p = spec.estimand.params
    it, ie, ix = (law.coords.index(c) for c in (p["time"], p["event"], p["covariate"]))
    cells = [(pt[it], pt[ie], pt[ix], pr) for pt, pr in zip(law.support, law.probs) if pr != 0]
    for _t, d, x, _pr in cells:
        if d not in (0, 1):
            raise EstimandUndefined(f"the event indicator takes the value {d}; the kind's "
                                    f"event is binary")
        if Fraction(x).denominator != 1:
            raise DiscreteLayerInapplicable(
                f"the covariate takes the non-integer level {x}, so w^X is not a "
                f"polynomial in w and the exact root isolation does not apply")
    return cells


def _cox_S(cells, k: int, t, w):
    """``S_k(t; w) = E[X^k w^X 1{T ≥ t}]`` -- the CLOSED risk set, from the law."""
    return sum((pr * x ** k * w ** int(x) for tt, _d, x, pr in cells if tt >= t),
               Fraction(0) if isinstance(w, Fraction) else sp.S.Zero)


def _cox_root_evaluator(spec: ProblemSpec) -> Callable[[DiscreteLaw], Fraction]:
    """``Ψ(P) = w(P)``, the root in ``(0, ∞)`` of the Cox score
    ``E_P[Δ (X − S1(T; w)/S0(T; w))] = 0`` -- written against the typed spec,
    never the derivation.

    On a finite law with integer covariate levels the score is a rational
    function of ``w``; clearing the (positive) risk-set denominators gives a
    polynomial with exact rational coefficients, treated as the estimating-equation routes treat their
    scores: exactly one positive root (Sturm), a repeated root refused (the
    information vanishes there, ``∂_w Ψ = 0``), a score free of ``w`` refused (a
    constant covariate: singular information), a rational root returned exactly
    and an irrational one isolated to ``_ROOT_EPS`` and marked inexact.
    """
    w = sp.Symbol("w", positive=True)

    def psi(law: DiscreteLaw) -> Fraction:
        cells = _cox_cells(spec, law)
        times = sorted({tt for tt, d, _x, _pr in cells if d == 1})
        if not times:
            raise EstimandUndefined("no event has positive mass: the Cox score is "
                                    "identically zero and w is not identified")
        S0 = {t: _cox_S(cells, 0, t, w) for t in times}
        S1 = {t: _cox_S(cells, 1, t, w) for t in times}
        a = {t: sum((pr * x for tt, d, x, pr in cells if d == 1 and tt == t), Fraction(0))
             for t in times}
        b = {t: sum((pr for tt, d, _x, pr in cells if d == 1 and tt == t), Fraction(0))
             for t in times}
        cleared = sp.S.Zero
        for t in times:
            others = sp.Mul(*[S0[u] for u in times if u != t])
            cleared += (sp.Rational(a[t].numerator, a[t].denominator) * S0[t]
                        - sp.Rational(b[t].numerator, b[t].denominator) * S1[t]) * others
        lowest = min(int(x) for _t, _d, x, _p in cells)
        poly = sp.Poly(sp.expand(cleared * w ** max(0, -lowest * len(times))), w, domain="QQ")
        if poly.is_zero or poly.degree() < 1:
            raise EstimandUndefined(
                "the Cox score does not depend on w under this law (a constant "
                "covariate, say): the information vanishes and w is not identified")
        while poly.degree() >= 1 and poly.eval(0) == 0:
            poly = sp.Poly(sp.quo(poly.as_expr(), w), w, domain="QQ")   # w = 0 is outside
        positive = [iv for iv, _m in poly.intervals(inf=0)] if poly.degree() >= 1 else []
        if len(positive) != 1:
            raise EstimandUndefined(
                f"the Cox score has {len(positive)} positive root(s) under this law; "
                f"the estimand needs exactly one")
        repeated = sp.gcd(poly, poly.diff(w))
        if repeated.degree() > 0 and repeated.intervals(inf=0):
            raise EstimandUndefined(
                "the Cox score's root is repeated: ∂_w Ψ = −I_β/w vanishes there "
                "(singular information), so the implicit-function theorem does not apply")
        rational = [r for r in sp.roots(poly.as_expr(), w, filter="Q") if r > 0]
        if rational:
            r = rational[0]
            return Fraction(int(r.p), int(r.q))
        (lo, hi), = positive
        lo, hi = poly.refine_root(lo, hi, eps=_ROOT_EPS)
        mid = (lo + hi) / 2
        psi.exact_arithmetic = False  # type: ignore[attr-defined]
        psi.inexact_note = (  # type: ignore[attr-defined]
            f"w(P) is an algebraic number (the cleared Cox score is a polynomial of "
            f"degree {poly.degree()} in w); it was isolated in exact rational "
            f"arithmetic to width {float(hi - lo):.1e} and the midpoint used")
        return Fraction(int(mid.p), int(mid.q))

    psi.exact_arithmetic = True  # type: ignore[attr-defined]
    psi.inexact_note = ""  # type: ignore[attr-defined]
    return psi


def _log_of_root(root: Callable[[DiscreteLaw], Fraction]) -> Callable[[DiscreteLaw], Fraction]:
    """``Ψ(P) = log w(P)`` from the exact root ``w(P)`` (the Cox coefficient β).

    ``log`` of a positive rational other than 1 is transcendental, so the value is
    computed to ``_LOG_DIGITS`` digits and returned as the exact rational of that binary
    float -- an approximation, so the evaluator is marked inexact, as an irrational root
    is. The ``w``-scale root stays the one the candidate's nuisances are computed at
    (:func:`cox_pieces`); only the TARGET moves to the log scale, which is what the
    finite-difference check differentiates.
    """
    def psi(law: DiscreteLaw) -> Fraction:
        w = Fraction(root(law))
        if w <= 0:
            raise EstimandUndefined(f"the hazard ratio is {w}; its logarithm is undefined")
        if w == 1:
            return Fraction(0)
        value = sp.Rational(sp.log(sp.Rational(w.numerator, w.denominator)).evalf(_LOG_DIGITS))
        return Fraction(int(value.p), int(value.q))

    psi.exact_arithmetic = False  # type: ignore[attr-defined]
    psi.inexact_note = (  # type: ignore[attr-defined]
        f"β(P) = log w(P) is transcendental; it was evaluated to {_LOG_DIGITS} digits and "
        f"returned as a rational, so the finite-difference check is exact only to that "
        f"precision")
    return psi


_LOG_DIGITS = 60

_COX_CACHE: Dict[Tuple, Dict[str, Callable]] = {}


def cox_pieces(spec: ProblemSpec, law: DiscreteLaw) -> Dict[str, Callable]:
    """The candidate's nuisances at ``w(P)``, computed from the law (exact up to
    the root's precision): ``S0``, ``S1``, ``S2`` at ``t`` and ``κ(t, x) =
    E[Δ w^x 1{T ≤ t}(S1(T)/S0(T)² − x/S0(T))]``."""
    key = (repr(spec.estimand.params), law.coords, law.support, law.probs)
    if key in _COX_CACHE:
        return _COX_CACHE[key]
    cells = _cox_cells(spec, law)
    w = _cox_root_evaluator(spec)(law)

    def S(k):
        return lambda t: _cox_S(cells, k, Fraction(t), w)

    S0, S1 = S(0), S(1)

    def kappa(t, x):
        t, x = Fraction(t), Fraction(x)
        if x.denominator != 1:
            raise DiscreteLayerInapplicable(f"kappa read at a non-integer level {x}")
        return sum((pr * w ** int(x) * (S1(tt) / S0(tt) ** 2 - x / S0(tt))
                    for tt, d, _xc, pr in cells if d == 1 and tt <= t), Fraction(0))

    out = {"S0": S0, "S1": S1, "S2": S(2), "kappa": kappa, "w": lambda: w}
    _COX_CACHE[key] = out
    return out


def _estimating_equation_evaluator(spec: ProblemSpec) -> Callable[[DiscreteLaw], Fraction]:
    """``Ψ(P) = θ(P)``, the root of ``E_P[U(O, θ)] = 0`` in the declared bracket.

    Written against the typed score, never against the derivation. Under a
    finitely supported law ``G(θ) = E_P[U(O, θ)]`` is a POLYNOMIAL in ``θ``
    with exact rational coefficients (each coefficient is a moment, possibly
    restricted to a fixed-threshold event), so everything below is exact:

    * the number of distinct real roots in the bracket is counted by a Sturm
      sequence (``Poly.count_roots``) and must be exactly one — otherwise the
      law is outside the estimand's identification region and is skipped, with
      the reason recorded;
    * a repeated root is refused: ``∂_θ E_P[U] = 0`` there, so the implicit-
      function theorem does not apply and the candidate would divide by zero;
    * a linear equation has a rational root and is returned exactly; otherwise
      the root is isolated and refined to a certified interval of half-width
      ``_ROOT_EPS`` in exact rational arithmetic, its midpoint returned, and the
      evaluator marks itself inexact so the result says so.

    A threshold that moves with ``θ`` makes ``G`` a STEP function of ``θ`` on a
    finite support: no derivative, no root in the analytic sense, and the
    influence function's density factor has no meaning. That case raises
    :class:`DiscreteLayerInapplicable` at construction, so the verifier reports
    ``UNSUPPORTED`` with the reason rather than a number.
    """
    p = spec.estimand.params
    terms = p["score"]
    lo, hi = p["bracket"]
    name = p["parameter"]
    if score_has_parameter_threshold(terms):
        raise DiscreteLayerInapplicable(
            f"the score has a threshold that moves with {name}, so under a "
            f"finitely supported law E_P[U(O, {name})] is a step function of "
            f"{name}: the root is not an analytic root, ∂_{name} E_P[U] is a "
            f"marginal density that such a law does not have, and the "
            f"functional is not pathwise differentiable there."
        )
    theta = sp.Symbol(name, real=True)
    lo_r = sp.Rational(lo.numerator, lo.denominator)
    hi_r = sp.Rational(hi.numerator, hi.denominator)

    def psi(law: DiscreteLaw) -> Fraction:
        coeffs: Dict[int, Fraction] = {}
        for coeff, power, mono, inds in terms:
            m = _moment_with_indicators(law, mono, inds)
            coeffs[power] = coeffs.get(power, Fraction(0)) + coeff * m
        expr = sum((sp.Rational(c.numerator, c.denominator) * theta ** k
                    for k, c in coeffs.items()), sp.S.Zero)
        poly = sp.Poly(expr, theta, domain="QQ")
        if poly.is_zero or poly.degree() < 1:
            raise EstimandUndefined(
                f"E_P[U(O, {name})] does not depend on {name} under this law "
                f"(it is {expr}); the root is not identified there"
            )
        n_roots = poly.count_roots(inf=lo_r, sup=hi_r)
        if n_roots != 1:
            raise EstimandUndefined(
                f"E_P[U(O, {name})] = {expr} has {n_roots} real root(s) in "
                f"[{lo}, {hi}] under this law; the estimand needs exactly one, "
                f"so the law is outside its identification region"
            )
        repeated = sp.gcd(poly, poly.diff(theta))
        if repeated.degree() > 0 and repeated.count_roots(inf=lo_r, sup=hi_r) > 0:
            raise EstimandUndefined(
                f"the root of E_P[U(O, {name})] = {expr} in [{lo}, {hi}] is "
                f"repeated, so ∂_{name} E_P[U] vanishes there and the "
                f"implicit-function theorem does not apply"
            )
        if poly.degree() == 1:
            c1, c0 = poly.all_coeffs()
            root = -c0 / c1
            return Fraction(int(root.p), int(root.q))
        (a, b), _mult = poly.intervals(inf=lo_r, sup=hi_r)[0]
        a, b = poly.refine_root(a, b, eps=_ROOT_EPS)
        mid = (a + b) / 2
        psi.exact_arithmetic = False  # type: ignore[attr-defined]
        psi.inexact_note = (  # type: ignore[attr-defined]
            f"{name}(P) is an algebraic number (E_P[U] is a polynomial of "
            f"degree {poly.degree()} in {name}); it was isolated in exact "
            f"rational arithmetic to an interval of width {float(b - a):.1e} "
            f"and the midpoint used, so the derivative errors below carry that "
            f"much, not zero"
        )
        return Fraction(int(mid.p), int(mid.q))

    psi.exact_arithmetic = True  # type: ignore[attr-defined]
    psi.inexact_note = ""  # type: ignore[attr-defined]
    return psi


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------
@dataclass
class NumericalResult:
    """Structured diagnostics. Never a proof."""

    status: str                                   # PASS | FAIL | ERROR | UNSUPPORTED
    paths: Tuple[str, ...] = ()
    laws: Tuple[str, ...] = ()
    step_sizes: Tuple[str, ...] = ()
    n_directions: int = 0
    max_mean_zero_error: float = 0.0
    max_derivative_error: float = 0.0
    max_relative_error: float = 0.0
    exact_arithmetic: bool = True
    converged: bool = True
    warnings: List[str] = field(default_factory=list)
    failures: List[str] = field(default_factory=list)
    reason: str = ""
    #: A required target check stopped (a work or precision limit, or another
    #: target-evaluation error): the exception's class name. Unlike a
    #: structurally inapplicable discrete layer, this can never be completed by
    #: another layer's PASS. Serialized only when set.
    incomplete_check: str = ""
    #: Exact rational uncertainty radii, only for the root-aware numerical path.
    #: Omitted from serialized results of the non-root path.
    root_uncertainty: Dict[str, str] = field(default_factory=dict)
    #: Evaluation refusals at base laws, without inferring target regularity.
    #: Omitted from serialized results when every base law was evaluable.
    law_skips: List[Dict[str, str]] = field(default_factory=list)
    #: Supplied laws REFUSED because they violate a conditional independence the
    #: declared model states: a law off the model is not evidence about
    #: it, so nothing was tested on it and it is not listed under ``laws``.
    #: Omitted from serialized results when no law was refused.
    model_law_refusals: List[Dict[str, str]] = field(default_factory=list)
    #: Complete-basis efficiency checks for a restricted (non-full) tangent
    #: (:func:`restricted_model_efficiency`). REPORT-ONLY: no verdict reads
    #: it. Omitted from serialized results when not computed.
    restricted_model_efficiency: Dict[str, object] = field(default_factory=dict)
    #: OUTPUT_GATE (no evidence): True exactly when Ψ was undefined at EVERY base
    #: law tried (each one skipped for a definedness failure: a zero denominator,
    #: a zero-mass cell, or a root bracket without exactly one distinct root), so
    #: no law tested the candidate at all. A repeated (non-simple) selected root
    #: is a method failure, not undefinedness, and never sets it. Never set by a work-limit refusal
    #: (TargetBudgetExceeded returns UNSUPPORTED instead). Serialized only when set.
    undefined_at_every_law: bool = False

    @property
    def ok(self) -> bool:
        return self.status == "PASS"

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "paths": list(self.paths),
            "laws": list(self.laws),
            "step_sizes": list(self.step_sizes),
            "n_directions": self.n_directions,
            "max_mean_zero_error": self.max_mean_zero_error,
            "max_derivative_error": self.max_derivative_error,
            "max_relative_error": self.max_relative_error,
            "exact_arithmetic": self.exact_arithmetic,
            "converged": self.converged,
            "warnings": self.warnings,
            "failures": self.failures[:20],
            "reason": self.reason,
            **({"incomplete_check": self.incomplete_check} if self.incomplete_check else {}),
            **({"root_uncertainty": dict(self.root_uncertainty)} if self.root_uncertainty else {}),
            **({"law_skips": [dict(item) for item in self.law_skips]} if self.law_skips else {}),
            **({"model_law_refusals": [dict(item) for item in self.model_law_refusals]}
               if self.model_law_refusals else {}),
            **({"restricted_model_efficiency": dict(self.restricted_model_efficiency)}
               if self.restricted_model_efficiency else {}),
            **({"undefined_at_every_law": True} if self.undefined_at_every_law else {}),
        }


_STEPS = (Fraction(1, 1000), Fraction(1, 2000), Fraction(1, 4000), Fraction(1, 8000))


_Interval = Tuple[Fraction, Fraction]


def _interval_radius(value: Fraction, bounds: _Interval) -> Fraction:
    return max(abs(value - bounds[0]), abs(bounds[1] - value))


def _interval_product(left: _Interval, right: _Interval) -> _Interval:
    products = tuple(a * b for a in left for b in right)
    return min(products), max(products)


def _interval_power(bounds: _Interval, exponent: int) -> _Interval:
    lo, hi = bounds
    if exponent < 0 and lo <= 0 <= hi:
        raise TargetPrecisionInsufficient(
            "candidate denominator interval contains zero; root precision is insufficient")
    endpoints = (lo**exponent, hi**exponent)
    lower = Fraction(0) if exponent > 0 and exponent % 2 == 0 and lo <= 0 <= hi else min(endpoints)
    return lower, max(endpoints)


def _candidate_interval(
    node: IRNode, obs: Mapping[str, Fraction], law: DiscreteLaw,
    params: Mapping[str, Fraction], intervals: Mapping[str, _Interval],
    nuisances: Optional[Mapping[str, Callable]] = None,
    density_bindings: Optional[Mapping[str, DensityBinding]] = None,
    density_source: Optional[DensityBinding] = None,
) -> _Interval:
    """Bound only dependence on inexact scalars, using exact finite-law sums.

    This is downstream of, and never called by, the independent target
    interpreter. An unsupported node carrying an uncertain scalar is refused;
    a subtree with no uncertain scalar retains the ordinary exact IR evaluator.
    """
    depends: dict[IRNode, bool] = {}
    raw_values: dict[str, Fraction] = {}

    def uncertain(current: IRNode) -> bool:
        if current not in depends:
            depends[current] = (isinstance(current, ScalarParam) and current.name in intervals
                                or any(uncertain(child) for child in current.children()))
        return depends[current]

    def ev(current: IRNode, observation: Mapping[str, Fraction]) -> _Interval:
        if not uncertain(current):
            value = eval_ir(current, observation, law, params, nuisances,
                            density_bindings=density_bindings, density_source=density_source,
                            _raw_values=raw_values)
            return value, value
        if isinstance(current, ScalarParam):
            return intervals[current.name]
        if isinstance(current, RawDensity):
            argument_bounds = tuple(ev(arg, observation) for arg in current.args)
            if any(lower != upper for lower, upper in argument_bounds):
                raise TargetPrecisionInsufficient(
                    "raw discrete density argument has nonzero interval uncertainty")
            density = _raw_density_value(
                current, tuple(lower for lower, _ in argument_bounds), law)
            return density, density
        if isinstance(current, RawIntegral):
            if current.binder in raw_values:
                raise TargetEvaluationError("raw interval integral reuses an active lexical binder")
            integration_values = _raw_integration_values(current, law)
            total = (Fraction(0), Fraction(0))
            try:
                for value in integration_values:
                    raw_values[current.binder] = value
                    bounds = ev(current.body, observation)
                    # Sum against reference counting measure. Density weights
                    # already appear in the body and must not be added again.
                    total = total[0] + bounds[0], total[1] + bounds[1]
            finally:
                raw_values.pop(current.binder, None)
            return total
        if isinstance(current, Add):
            terms = [ev(arg, observation) for arg in current.args]
            return (sum((value[0] for value in terms), Fraction(0)),
                    sum((value[1] for value in terms), Fraction(0)))
        if isinstance(current, Mul):
            product = (Fraction(1), Fraction(1))
            for arg in current.args:
                product = _interval_product(product, ev(arg, observation))
            return product
        if isinstance(current, Pow):
            return _interval_power(ev(current.base, observation), current.exp)
        if isinstance(current, (Expectation, CondExp, EventCondExp)):
            conditions: list[tuple[str, Fraction]] = []
            if isinstance(current, (CondExp, EventCondExp)):
                conditions.extend((name, observation[name]) for name in current.given)
            if isinstance(current, EventCondExp):
                for name, level in current.events:
                    level_bounds = ev(level, observation)
                    if level_bounds[0] != level_bounds[1]:
                        raise TargetPrecisionInsufficient(
                            "candidate event level has nonzero interval uncertainty")
                    conditions.append((name, level_bounds[0]))
            indices = [(law.coords.index(name), value) for name, value in conditions]
            total = (Fraction(0), Fraction(0))
            mass = Fraction(0)
            for point, weight in zip(law.support, law.probs):
                if not weight or any(point[index] != value for index, value in indices):
                    continue
                bounds = ev(current.body, dict(zip(law.coords, point)))
                total = total[0] + weight * bounds[0], total[1] + weight * bounds[1]
                mass += weight
            if mass == 0:
                raise ZeroMassCell(tuple(name for name, _ in conditions),
                                   tuple(value for _, value in conditions))
            return total[0] / mass, total[1] / mass
        raise TargetEvaluationError(
            f"candidate interval propagation does not support uncertain {type(current).__name__}")

    return ev(node, obs)


def _root_directional_derivative(
    psi: _RootTargetEvaluator, path, base: TargetEvaluation, steps,
    tol: Fraction,
) -> Tuple[Optional[Fraction], List[Optional[Fraction]], bool, List[Fraction]]:
    """Finite differences with target enclosures divided by the actual step."""
    estimates: List[Optional[Fraction]] = []
    radii: List[Fraction] = []
    central = True
    for h in steps:
        if h <= 0:
            raise TargetEvaluationError("root finite-difference steps must be positive")
        plus, minus = path(h), path(-h)
        if plus is None:
            estimates.append(None)
            radii.append(Fraction(0))
            continue
        try:
            upper = psi.evaluate_result(plus)
            lower = base if minus is None else psi.evaluate_result(minus)
            central = central and minus is not None
            denominator = h if minus is None else 2 * h
            value = (upper.value - lower.value) / denominator
            bounds = ((upper.interval[0] - lower.interval[1]) / denominator,
                      (upper.interval[1] - lower.interval[0]) / denominator)
            radius = _interval_radius(value, bounds)
            psi.max_difference_uncertainty = max(psi.max_difference_uncertainty, radius)
            if radius > tol / 8:
                raise TargetPrecisionInsufficient(
                    f"finite-difference interval uncertainty {radius} at step {h} "
                    f"exceeds the precision budget {tol / 8}")
            estimates.append(value)
            radii.append(radius)
        except ZeroDivisionError:
            # Only a target-domain failure can discard a path step.
            estimates.append(None)
            radii.append(Fraction(0))
    valid = [value for value in estimates if value is not None]
    return (valid[-1] if valid else None), estimates, central, radii


def _root_error_bounds(estimates: Sequence[Optional[Fraction]], radii: Sequence[Fraction],
                       value: Fraction, value_radius: Fraction, tol: Fraction):
    """Convergence must survive every value in the certified enclosures."""
    if value_radius > tol / 8:
        raise TargetPrecisionInsufficient(
            "candidate score-action interval uncertainty exceeds the precision budget")
    pairs = [(max(Fraction(0), abs(estimate - value) - radius - value_radius),
              abs(estimate - value) + radius + value_radius)
             for estimate, radius in zip(estimates, radii) if estimate is not None]
    lower, upper = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    converged = upper[-1] <= tol or upper[-1] < lower[0] / 2
    if min(upper) > tol and not converged and min(lower) <= tol:
        raise TargetPrecisionInsufficient(
            "root interval uncertainty prevents a definite derivative comparison")
    return upper, converged


def _directional_derivative(
    psi, path, psi0: Fraction, steps,
) -> Tuple[Optional[Fraction], List[Optional[Fraction]], bool]:
    """Estimate ``d/dt Ψ(P_t)|₀`` along ``path`` and report how it converged.

    ``path(t)`` returns the perturbed law, or ``None`` if ``t`` leaves the model.

    A **central** difference is used whenever both ``±h`` stay inside the model,
    because the truncation error is then ``O(h²)`` — and exactly zero for
    functionals that are quadratic in ``P``, such as the variance. A plain
    forward difference has ``O(h)`` error, which for a nonlinear functional is
    ~1e-4 at these step sizes and would swamp any sensible tolerance. Falling
    back to forward differences only where the model boundary forbids ``−h``
    keeps the estimate accurate at near-degenerate laws.

    Returns ``(best_estimate, estimates_by_step, used_central)``.
    """
    ests: List[Optional[Fraction]] = []
    used_central = True
    for h in steps:
        p_plus = path(h)
        p_minus = path(-h)
        if p_plus is None:
            ests.append(None)
            continue
        # A step that makes Ψ undefined -- a ratio functional whose denominator
        # crosses zero along the path -- has left the model just as surely as
        # one that leaves the simplex. Treat it as an inadmissible step rather
        # than an error: the remaining steps may well be admissible.
        try:
            if p_minus is None:
                used_central = False
                ests.append((psi(p_plus) - psi0) / h)
            else:
                ests.append((psi(p_plus) - psi(p_minus)) / (2 * h))
        except ZeroDivisionError:
            ests.append(None)
    valid = [e for e in ests if e is not None]
    if not valid:
        return None, ests, used_central
    return valid[-1], ests, used_central


def _converges(errs: Sequence[Fraction], tol: Fraction) -> bool:
    """Whether a sequence of finite-difference errors is heading to zero.

    A correct candidate's error shrinks with the step size; a wrong one settles
    on the constant offset between the true derivative and the candidate. So
    "already below tolerance" or "still falling steadily" both count as
    convergent, while a flat non-zero sequence does not.
    """
    errs = [e for e in errs if e is not None]
    if not errs:
        return False
    if errs[-1] <= tol:
        return True
    return errs[-1] < errs[0] / 2


def _diagnostic_number(value: Fraction, style: str) -> str:
    """Format a diagnostic without converting huge exact values to a float."""
    try:
        return format(float(value), style)
    except OverflowError:
        with localcontext() as context:
            context.prec = 8
            return format(Decimal(value.numerator) / Decimal(value.denominator), ".6e")


def _fmt_point(point) -> str:
    """An observation point as ``(0, 1/2, 1)``: exact values print as numbers, not as constructors."""
    return "(" + ", ".join(str(c) for c in point) + ")"


def _fmt_numbers(values, style: str) -> str:
    """Comma-separated diagnostic numbers (``1.51e+00, 1.50e+00``), not a Python list."""
    return ", ".join(_diagnostic_number(v, style) for v in values)


def _gate_model_laws(tangent, laws: Sequence[DiscreteLaw]
                     ) -> Tuple[Tuple[DiscreteLaw, ...], List[Dict[str, str]]]:
    """Split ``laws`` into laws of the declared model and refusals.

    Only a tangent that DECLARES conditional independence restricts which finite
    laws belong to the model; its own :meth:`law_violations` names the violated
    statement. Every other tangent keeps every law.
    """
    if not getattr(tangent, "declares_independence", False):
        return tuple(laws), []
    kept: List[DiscreteLaw] = []
    refused: List[Dict[str, str]] = []
    for law in laws:
        bad = tangent.law_violations(law)
        if bad:
            refused.append({"law": law.label, "exception": "LawOutsideModelError",
                            "reason": "law outside the declared model: " + bad[0]})
        else:
            kept.append(law)
    return tuple(kept), refused


def verify_candidate(
    spec: ProblemSpec,
    candidate: IRNode,
    *,
    laws: Sequence[DiscreteLaw] = (),
    steps: Sequence[Fraction] = _STEPS,
    tol: Fraction = Fraction(1, 10 ** 6),
    params: Optional[Mapping[str, Fraction]] = None,
    nuisances: Optional[Mapping[str, Callable]] = None,
    density_bindings: Optional[Mapping[str, DensityBinding]] = None,
    density_source: Optional[DensityBinding] = None,
) -> NumericalResult:
    """Try to falsify ``candidate`` as the EIF of ``spec``.

    For a full tangent, each positive-mass atom supplies a point-mass direction;
    for every tangent, the model's score directions supply affine directions; for
    ``T = {0}``, the candidate must vanish at every positive-mass point.
    """
    try:
        psi = psi_evaluator(spec)
    except NotImplementedError as exc:
        return NumericalResult(status="ERROR", reason=str(exc))
    except DiscreteLayerInapplicable as exc:
        # Not an error and not a pass: the question has no meaning on a
        # finitely supported law. Say so, so the adjudicator can weigh the
        # continuous layer on its own and the report names the reason.
        return NumericalResult(status="UNSUPPORTED", reason=str(exc))

    laws = tuple(laws) if laws else tuple(default_laws(spec))
    # A model that declares conditional independence: a law that violates
    # a declared independence is not a law of the model, its compiled blocks are
    # not orthogonal there, and a tilt along them leaves nothing in particular.
    # Such a law is REFUSED by name, never tested and never counted as a pass.
    laws, model_law_refusals = _gate_model_laws(spec.model.tangent, laws)
    if not laws:
        return NumericalResult(
            status="ERROR",
            reason=("every supplied law is outside the declared model (it violates a "
                    "declared conditional independence), so the candidate was not "
                    "tested: " + "; ".join(f"[{r['law']}] {r['reason']}"
                                           for r in model_law_refusals)),
            model_law_refusals=model_law_refusals)
    # T = {0} is a valid tangent space (every factor of the model is
    # known), and it is the one case where there is no perturbation to take a
    # derivative along. The identity to test there is not the von Mises one but
    # MEMBERSHIP: 0 is the only element of T, so the efficient influence
    # function is identically 0 and a nonzero candidate is refuted. Without
    # this branch the run would find no directions, test nothing, and report a
    # PASS that rests on no test.
    tangent_is_zero = bool(getattr(spec.model.tangent, "is_zero", False))
    res = NumericalResult(
        status="PASS",
        paths=(("point_mass", "model_scores") if spec.model.tangent.is_full
               else ("zero_tangent_membership",) if tangent_is_zero
               else ("model_scores",)),
        laws=tuple(law.label for law in laws),
        step_sizes=tuple(str(s) for s in steps),
        model_law_refusals=model_law_refusals,
    )
    for refusal in model_law_refusals:
        res.warnings.append(f"[{refusal['law']}] refused: {refusal['reason']}")

    tangent_is_full = spec.model.tangent.is_full
    max_mz = Fraction(0)
    max_de = Fraction(0)
    max_rel = Fraction(0)
    n_dirs = 0
    n_incomplete = 0
    root_psi = psi if isinstance(psi, _RootTargetEvaluator) else None
    max_candidate_uncertainty = Fraction(0)

    def root_diagnostics() -> None:
        if root_psi is None:
            return
        res.root_uncertainty = {
            "max_target_radius": str(root_psi.max_target_uncertainty),
            "max_candidate_radius": str(max_candidate_uncertainty),
            "max_finite_difference_radius": str(root_psi.max_difference_uncertainty),
            "precision_budget": str(tol / 8),
        }
        res.exact_arithmetic = res.exact_arithmetic and root_psi.exact_arithmetic
        if not res.exact_arithmetic and root_psi.inexact_note not in res.warnings:
            res.warnings.append(root_psi.inexact_note)

    def report_metric(value: Fraction, name: str) -> float:
        # All pass/fail comparisons use exact Fractions above this reporting
        # boundary. Keep the JSON metric finite, explicitly labelling a
        # clamped lower bound; full-scale scientific notation is in failures.
        try:
            return float(value)
        except OverflowError:
            warning = f"{name} exceeds float range; displayed metric is a clamped lower bound"
            if warning not in res.warnings:
                res.warnings.append(warning)
            return sys.float_info.max

    def target_failure(exc: TargetError, context: str) -> NumericalResult:
        # A target-evaluation limit or malformed law is unavailable evidence,
        # not a law outside the estimand's domain. Keep any real contradiction
        # already found, and never turn either outcome into a numerical pass.
        res.status = ("FAIL" if res.failures else "UNSUPPORTED"
                      if isinstance(exc, TargetBudgetExceeded) else "ERROR")
        res.reason = f"{context}: {type(exc).__name__}: {exc}"
        res.incomplete_check = type(exc).__name__
        res.n_directions = n_dirs
        res.max_mean_zero_error = report_metric(max_mz, "max_mean_zero_error")
        res.max_derivative_error = report_metric(max_de, "max_derivative_error")
        res.max_relative_error = report_metric(max_rel, "max_relative_error")
        if isinstance(exc, TargetPrecisionInsufficient):
            res.exact_arithmetic = False
        root_diagnostics()
        return res

    def ordinary_failure(status: str, reason: str) -> NumericalResult:
        failure = NumericalResult(status=status, reason=reason,
                                  law_skips=[dict(item) for item in res.law_skips])
        if root_psi is not None:
            root_diagnostics()
            failure.exact_arithmetic = res.exact_arithmetic
            failure.root_uncertainty = dict(res.root_uncertainty)
            failure.warnings = list(res.warnings)
        return failure

    tol_eff = tol
    n_laws_used = 0
    target_evaluation_refused = False
    any_method_skip = False
    for law in laws:
        # A base law the evaluator cannot use supplies no counterexample. A
        # ratio can have a zero denominator, while a root selector can refuse
        # its simple-root method even when the target is identified. Preserve
        # the concrete cause without inferring undefinedness or regularity.
        # If no law survives, report ERROR rather than an untested PASS.
        try:
            psi_base = psi(law)
            root_base = root_psi.evaluate_result(law) if root_psi is not None else None
            if root_base is not None:
                root_diagnostics()
                radius = _interval_radius(root_base.value, root_base.interval)
                if radius > tol / 8:
                    raise TargetPrecisionInsufficient(
                        f"outer target interval uncertainty {radius} exceeds the "
                        f"precision budget {tol / 8}")
        except (ZeroDivisionError, ZeroMassCell) as exc:
            target_evaluation_refused |= isinstance(exc, TargetUndefined)
            # A repeated selected root is a selector-METHOD failure, not a law
            # outside the target's domain (target_eval._method_failure).
            any_method_skip |= bool(getattr(exc, "selector_method_failure", False))
            res.law_skips.append({"law": law.label, "exception": type(exc).__name__,
                                  "reason": str(exc)})
            res.warnings.append(f"[{law.label}] skipped: {exc}")
            continue
        except DiscreteLayerInapplicable as exc:
            # A caller-supplied law this layer cannot evaluate Ψ on (a Cox
            # covariate at a non-integer level, say): structural, reported as such
            # rather than raised out of the verifier.
            return ordinary_failure("UNSUPPORTED", f"[{law.label}] {exc}")
        except DefinitionMismatch as exc:
            return ordinary_failure("ERROR", f"[{law.label}] {exc}")
        except TargetError as exc:
            return target_failure(exc, f"[{law.label}] evaluating target at base law")
        n_laws_used += 1

        # `psi_plug` denotes Ψ(P) itself, so it is law-dependent and supplied
        # here rather than by the caller. It is evaluated at the BASE law: φ is
        # the influence function *at* P, a fixed function, so its centring
        # constant must not move when the law is perturbed.
        # A contrast also carries one centring scalar per arm (`law_scalars`).
        params_law = dict(params or {})
        parameter_intervals: dict[str, _Interval] = {}
        try:
            if root_base is not None:
                scalars = root_base.law_scalars
                if spec.estimand.parameter_name in scalars:
                    raise TargetEvaluationError("root parameter shadows the outer target parameter")
                scalars[spec.estimand.parameter_name] = psi_base
                parameter_intervals = {
                    root.name: root.interval for root in root_base.roots
                    if root.interval[0] != root.interval[1]}
                if root_base.interval[0] != root_base.interval[1]:
                    parameter_intervals[spec.estimand.parameter_name] = root_base.interval
                for name, value in scalars.items():
                    if name in params_law and params_law[name] != value:
                        raise TargetEvaluationError(
                            f"supplied parameter {name!r} would override its independent law value")
                    params_law[name] = value
            else:
                for name, value in law_scalars(spec, law, psi_base).items():
                    params_law.setdefault(name, value)
        except TargetError as exc:
            return target_failure(exc, f"[{law.label}] binding law-dependent scalars")
        # One memo per (law, parameters, nuisances): an Expectation is a constant
        # and a CondExp reads only its conditioning cells, so evaluating φ at every
        # support point need not recompute them (a projected candidate nests them).
        memo: dict = {}
        radius_memo: dict[tuple[Fraction, ...], Fraction] = {}

        def candidate_radius(observation: Mapping[str, Fraction], value: Fraction) -> Fraction:
            nonlocal max_candidate_uncertainty
            if not parameter_intervals:
                return Fraction(0)
            key = tuple(observation[name] for name in law.coords)
            if key not in radius_memo:
                bounds = _candidate_interval(candidate, observation, law, params_law,
                                             parameter_intervals, nuisances, density_bindings,
                                             density_source)
                radius_memo[key] = _interval_radius(value, bounds)
            radius = radius_memo[key]
            max_candidate_uncertainty = max(max_candidate_uncertainty, radius)
            if radius > tol_eff / 8:
                raise TargetPrecisionInsufficient(
                    f"candidate interval uncertainty {radius} exceeds the precision budget {tol_eff / 8}")
            return radius

        _dir_cache: dict = {}

        def directional(path, key=None):
            if key is not None and key in _dir_cache:
                cached = _dir_cache[key]
                if root_base is not None and cached[3] and max(cached[3]) > tol_eff / 8:
                    raise TargetPrecisionInsufficient(
                        f"finite-difference interval uncertainty {max(cached[3])} exceeds "
                        f"the precision budget {tol_eff / 8}")
                return cached
            if root_psi is not None and root_base is not None:
                out = _root_directional_derivative(root_psi, path, root_base, steps, tol_eff)
            else:
                estimate, by_step, central = _directional_derivative(psi, path, psi_base, steps)
                out = (estimate, by_step, central, [Fraction(0)] * len(by_step))
            if key is not None:
                _dir_cache[key] = out
            return out

        # The tolerance is relative to the size of the target derivative on THIS law
        # (candidate independent): an absolute 1e-6 accepts the zero function as the EIF
        # of 1e-7 * E[Y]. It is never looser than ``tol``; when every
        # tested derivative is exactly zero only a tiny floor remains.
        score_dirs = list(spec.model.tangent.score_directions(law))
        derivative_scale = Fraction(0)
        _probe = []
        if tangent_is_full:
            _probe += [(("pm", i), (lambda t, i=i: law.contaminated(i, t)))
                       for i, p in enumerate(law.probs) if p != 0]
        _probe += [(("sc", j), (lambda t, sc=tuple(sc_): law.tilted(sc, t)))
                   for j, (_lbl, sc_) in enumerate(score_dirs)]
        for _key, _path in _probe:
            try:
                _num = directional(_path, _key)[0]
            except Exception:  # the main pass below meets and reports it
                continue
            if _num is not None:
                derivative_scale = max(derivative_scale, abs(_num))
        tol_eff = tol * (min(Fraction(1), derivative_scale) if derivative_scale > 0
                         else Fraction(1, 10 ** 9))

        # --- mean-zero witness: E_P[φ] = 0 -------------------------------
        # A support point of probability zero contributes nothing to the
        # integral, and it is exactly where a conditional expectation can be
        # unidentified. Skipping it is not a convenience: evaluating φ there
        # would require inventing a version of E[· | Z] on a null cell.
        try:
            mz = Fraction(0)
            mz_radius = Fraction(0)
            for pt, p in zip(law.support, law.probs):
                if p == 0:
                    continue
                observation = dict(zip(law.coords, pt))
                value = eval_ir(candidate, observation, law, params_law, nuisances,
                                cache=memo, density_bindings=density_bindings,
                                density_source=density_source)
                mz += p * value
                mz_radius += p * candidate_radius(observation, value)
            if mz_radius and abs(mz) - mz_radius <= tol_eff < abs(mz) + mz_radius:
                raise TargetPrecisionInsufficient(
                    "candidate interval uncertainty prevents a definite mean-zero comparison")
        except TargetError as exc:
            return target_failure(exc, f"[{law.label}] evaluating candidate interval")
        except ZeroMassCell as exc:
            return ordinary_failure(
                "ERROR", f"evaluating candidate at a positive-mass observation: {exc}")
        except DiscreteLayerInapplicable as exc:
            return ordinary_failure("UNSUPPORTED", str(exc))
        except (KeyError, ZeroDivisionError, TypeError) as exc:
            return ordinary_failure("ERROR", f"evaluating candidate: {exc}")
        if abs(mz) - mz_radius > tol_eff:
            res.failures.append(f"[{law.label}] E_P[phi] = {_diagnostic_number(mz, '.3e')} != 0")
        max_mz = max(max_mz, abs(mz))

        # --- T = {0}: the candidate must BE zero -------------------------
        if tangent_is_zero:
            for pt, p in zip(law.support, law.probs):
                if p == 0:
                    continue
                n_dirs += 1
                try:
                    value = eval_ir(candidate, dict(zip(law.coords, pt)), law,
                                    params_law, nuisances, cache=memo,
                                    density_bindings=density_bindings, density_source=density_source)
                except ZeroMassCell as exc:
                    res.failures.append(f"[{law.label}] at {_fmt_point(pt)}: {exc}")
                    continue
                if value != 0:
                    res.failures.append(
                        f"[{law.label}] zero tangent: phi{_fmt_point(pt)} = {_diagnostic_number(value, '.6g')} "
                        f"!= 0. Every factor of this model is declared known, "
                        f"so T = {{0}} and the efficient influence function is "
                        f"identically zero; a nonzero candidate is not it."
                    )

        # --- point-mass directions (exhaustive over the support) ---------
        # ONLY valid when the tangent space is all of L²₀(P). The path
        # P_t = (1−t)P + t·δ has score δ/P − 1, which a restricted model
        # generally does not contain; the identity dΨ/dt = φ(o*) is then a
        # statement about a path outside the model and need not hold. A
        # restricted model is tested purely through the inner-product form
        # below, along directions drawn from its own tangent space. An
        # off-model test agrees only by accident, when the restricted model's
        # EIF happens to equal the nonparametric one; a projection
        # produces a different -- and correct -- candidate that it would reject.
        for idx, pt in (enumerate(law.support) if tangent_is_full else ()):
            if law.probs[idx] == 0:
                res.warnings.append(
                    f"[{law.label}] point mass at {_fmt_point(pt)}: skipped, zero mass at "
                    "the base law; contamination there has no L2(P) score")
                continue
            obs = dict(zip(law.coords, pt))
            try:
                phi = eval_ir(candidate, obs, law, params_law, nuisances,
                              cache=memo, density_bindings=density_bindings,
                              density_source=density_source)
            except ZeroMassCell as exc:
                # φ is undefined at this observation: it reads a
                # conditional expectation on a null conditioning cell. The
                # identity references a quantity that is not identified, so the
                # direction is reported as untested rather than scored.
                res.warnings.append(
                    f"[{law.label}] point mass at {_fmt_point(pt)}: skipped, {exc}"
                )
                continue
            except (KeyError, ZeroDivisionError, TypeError) as exc:
                return ordinary_failure("ERROR", f"evaluating candidate: {exc}")
            try:
                num, ests, central, radii = directional(
                    lambda t, i=idx: law.contaminated(i, t), ("pm", idx))
            except TargetError as exc:
                return target_failure(exc, f"[{law.label}] point mass at {_fmt_point(pt)}: evaluating target")
            if num is None:
                n_incomplete += 1
                res.warnings.append(
                    f"[{law.label}] point mass at {_fmt_point(pt)}: no admissible step size"
                )
                continue
            n_dirs += 1
            errs = [abs(e - phi) for e in ests if e is not None]
            converged = _converges(errs, tol_eff)
            if root_base is not None:
                try:
                    errs, converged = _root_error_bounds(
                        ests, radii, phi, candidate_radius(obs, phi), tol_eff)
                except TargetError as exc:
                    return target_failure(exc, f"[{law.label}] point mass at {_fmt_point(pt)}: uncertainty")
            err = min(errs)
            max_de = max(max_de, err)
            denom = abs(phi) if abs(phi) > 0 else Fraction(1)
            max_rel = max(max_rel, err / denom)
            if not central:
                res.warnings.append(
                    f"[{law.label}] point mass at {_fmt_point(pt)}: forward differences only "
                    "(−h leaves the simplex); truncation error is O(h)"
                )
            if err > tol_eff and not converged:
                res.failures.append(
                    f"[{law.label}] point mass at {_fmt_point(pt)}: dPsi/dt={_diagnostic_number(num, '.6f')} "
                    f"vs phi={_diagnostic_number(phi, '.6f')} (err {_diagnostic_number(err, '.3e')}, "
                    f"error at each step size: {_fmt_numbers(errs, '.2e')})"
                )
                res.converged = False

        # --- score directions, taken from the MODEL's tangent space -------
        # Perturbing along a direction the model does not contain would test a
        # different statistical problem: restricting the tangent enlarges the
        # set of influence functions, so a candidate can be correct for the
        # restricted model yet fail along a direction outside it.
        for _j, (dir_label, scores) in enumerate(score_dirs):
            inner = Fraction(0)
            inner_radius = Fraction(0)
            for pt, p, s in zip(law.support, law.probs, scores):
                if p == 0:
                    continue
                observation = dict(zip(law.coords, pt))
                value = eval_ir(candidate, observation, law, params_law, nuisances,
                                cache=memo, density_bindings=density_bindings,
                                density_source=density_source)
                inner += p * s * value
                # Positive-mass observations were already bounded above.
                inner_radius += abs(p * s) * candidate_radius(observation, value)
            try:
                num, ests, _central, radii = directional(
                    lambda t, sc=tuple(scores): law.tilted(sc, t), ("sc", _j))
            except TargetError as exc:
                return target_failure(exc, f"[{law.label}] score dir {dir_label}: evaluating target")
            if num is None:
                n_incomplete += 1
                res.warnings.append(
                    f"[{law.label}] score dir {dir_label}: no admissible step size"
                )
                continue
            n_dirs += 1
            errs = [abs(e - inner) for e in ests if e is not None]
            converged = _converges(errs, tol_eff)
            if root_base is not None:
                try:
                    errs, converged = _root_error_bounds(ests, radii, inner, inner_radius, tol_eff)
                except TargetError as exc:
                    return target_failure(exc, f"[{law.label}] score dir {dir_label}: uncertainty")
            err = min(errs)
            max_de = max(max_de, err)
            denom = abs(inner) if abs(inner) > 0 else Fraction(1)
            max_rel = max(max_rel, err / denom)
            if err > tol_eff and not converged:
                res.failures.append(
                    f"[{law.label}] score dir {dir_label}: "
                    f"dPsi/dt={_diagnostic_number(num, '.6f')} "
                    f"vs <phi,s>={_diagnostic_number(inner, '.6f')} "
                    f"(err {_diagnostic_number(err, '.3e')}, "
                    f"error at each step size: {_fmt_numbers(errs, '.2e')})"
                )
                res.converged = False

    res.n_directions = n_dirs
    res.max_mean_zero_error = report_metric(max_mz, "max_mean_zero_error")
    res.max_derivative_error = report_metric(max_de, "max_derivative_error")
    res.max_relative_error = report_metric(max_rel, "max_relative_error")
    root_diagnostics()
    # An evaluator that had to approximate Ψ (an algebraic root) says so; the
    # exactness claim is the discrete layer's distinguishing feature and must
    # not survive an approximation silently.
    if not getattr(psi, "exact_arithmetic", True):
        res.exact_arithmetic = False
        note = getattr(psi, "inexact_note", "")
        if note and note not in res.warnings:
            res.warnings.append(note)
    if n_laws_used == 0:
        # No target value was available. The concrete evaluator reasons below
        # distinguish domain failures from unavailable selector methods.
        res.status = "ERROR"
        # Every law reaching here was skipped for a DEFINEDNESS failure (the
        # only `continue` above); a work-limit refusal returned earlier.
        res.undefined_at_every_law = bool(res.law_skips) and not any_method_skip
        summary = (
            "The target could not be evaluated at any law tried, so the candidate "
            "was never tested" if target_evaluation_refused else
            "Ψ is undefined at every law tried, so the candidate was never "
            "tested; supply `laws=` with a law in the estimand's domain"
        )
        res.reason = (
            summary + "; base-law diagnostics: "
            + "; ".join(f"[{item['law']}] {item['reason']}" for item in res.law_skips)
        )
        return res
    if res.failures:
        res.status = "FAIL"
        n_fail = len(res.failures)
        res.reason = (f"{n_fail} check{'s' if n_fail != 1 else ''} "
                      f"{'contradict' if n_fail != 1 else 'contradicts'} the candidate")
        return res
    if n_incomplete:
        res.status = "ERROR"
        res.reason = (
            f"{n_incomplete} required direction(s) had no admissible finite-difference "
            f"step; only {n_dirs} direction(s) were checked, so numerical "
            f"falsification is incomplete; supply admissible `steps=`"
        )
        return res
    if n_dirs == 0:
        # Nothing was tried. Reporting PASS would rest on no test,
        # which is worthless. A restricted tangent with no spanning
        # directions is a gap in the tangent implementation, not evidence.
        res.status = "ERROR"
        res.reason = (
            f"the model's tangent space ({spec.model.tangent.describe()}) "
            f"supplied no direction to test, so the candidate was never "
            f"challenged"
        )
        return res
    return res


# ---------------------------------------------------------------------------
# Restricted-model efficiency on a COMPLETE tangent basis (report-only)
# ---------------------------------------------------------------------------
#: Largest support on which the complete-basis efficiency checks run (the same
#: cap as :data:`autoeif.projection.MAX_GEOMETRY_SUPPORT`). Their cost grows with
#: ``dim T`` finite-difference directions and an ``n² · dim T`` exact
#: Gram--Schmidt; above the cap a law is reported NOT_CHECKED, never sampled.
MAX_COMPLETE_BASIS_SUPPORT = 32


def _complete_tangent_basis(tangent, law: DiscreteLaw
                            ) -> Tuple[Optional[List[Tuple[str, List[Fraction]]]], str]:
    """A basis of the declared tangent space at ``law`` that is COMPLETE (spans
    T), with a sentence saying where it comes from; ``(None, reason)`` when the
    tangent kind encodes none."""
    basis_of = getattr(tangent, "tangent_basis", None)
    if callable(basis_of):
        return (list(basis_of(law)),
                "tangent_basis: the projection of every support indicator onto each "
                "block, kept when independent (exact Gram-Schmidt)")
    from .tangent_space import SpannedTangent

    if isinstance(tangent, SpannedTangent):
        return (list(tangent.score_directions(law)),
                "the declared span's centred generators, which span T by definition")
    return None, (f"no complete finite-law basis is encoded for tangent kind "
                  f"{getattr(tangent, 'kind', '?')!r}")


def restricted_model_efficiency(
    spec: ProblemSpec,
    candidate: IRNode,
    reference: Optional[IRNode],
    *,
    laws: Sequence[DiscreteLaw] = (),
    steps: Sequence[Fraction] = _STEPS,
    tol: Fraction = Fraction(1, 10 ** 6),
    params: Optional[Mapping[str, Fraction]] = None,
    nuisances: Optional[Mapping[str, Callable]] = None,
    density_bindings: Optional[Mapping[str, DensityBinding]] = None,
    density_source: Optional[DensityBinding] = None,
    reference_label: str = "",
) -> Dict[str, object]:
    """Is ``candidate`` EFFICIENT for the declared restricted model, not merely an
    influence function under a larger one? Checked on a complete basis of ``T``.

    On every law of the model used (laws violating a declared independence are
    refused by name):

    (i)   membership ``φ ∈ T``, checked by
          :func:`autoeif.tangent_verify.verify_tangent`.
    (ii)  ``⟪φ − IF_np, b⟫ = 0`` exactly for every ``b`` in a complete basis of
          ``T``, where ``IF_np`` is ``reference`` -- the derivation's own candidate
          captured before any override or projection. Together with (i) this
          says ``φ = Π_T IF_np``. It rests on the compiled derivation of ``IF_np``.
    (iii) ``d/dt Ψ(P_t)|₀ = ⟪φ, b⟫`` by finite differences of the independent
          evaluator along EVERY ``b`` of that basis (also used by the ordinary
          factorized-model falsifier). Independent of ``IF_np``.
    geometry  :meth:`verify_orthogonality` of the compiled tangent, when it has
          one (idempotence, self-adjointness, residual ⟂ range, block
          orthogonality, ``range(Π) = T`` by exact ranks, on the complete basis).

    REPORT-ONLY: the returned record is attached to the numerical
    result and no verdict reads it. It is evidence on finite laws, never a proof.
    """
    from .ir import candidate_hash

    tangent = spec.model.tangent
    per_law: List[Dict[str, object]] = []
    failures: List[str] = []
    record: Dict[str, object] = {
        "status": "NOT_CHECKED",
        "verdict_input": False,
        "phase": "report-only; no verdict reads this record",
        "tangent": tangent.describe(),
        "tangent_status": getattr(tangent, "status", ""),
        "reference_influence_function": reference_label or (
            "the derivation's candidate before any override or projection"),
        "checks": {
            "ii_difference_orthogonal_to_tangent": (
                "<phi - IF_np, b> = 0 exactly for every b in a complete basis of T"),
            "iii_derivative_identity_complete_basis": (
                "dPsi(P_t)/dt = <phi, b> by finite differences along every b in a "
                "complete basis of T"),
            "projection_geometry": (
                "verify_orthogonality on the complete basis of support indicators"),
        },
        "laws": [],
        "per_law": per_law,
        "law_refusals": [],
        "failures": failures,
    }
    if reference is not None:
        record["reference_is_candidate"] = candidate_hash(reference) == candidate_hash(candidate)

    def not_checked(reason: str) -> Dict[str, object]:
        record["reason"] = reason
        return record

    if tangent.is_full:
        return not_checked("T = L²₀(P): every influence function is efficient; nothing "
                           "beyond the ordinary falsifier to check")
    unavailable = getattr(tangent, "finite_law_unavailable", "")
    if unavailable:
        return not_checked(unavailable)
    if reference is None:
        return not_checked("no derivation candidate was retained to serve as IF_np")
    try:
        psi = psi_evaluator(spec)
    except (NotImplementedError, DiscreteLayerInapplicable) as exc:
        return not_checked(f"no finite-law evaluator for Ψ: {exc}")
    if isinstance(psi, _RootTargetEvaluator):
        return not_checked("root targets carry certified intervals; the complete-basis "
                           "checks are exact-arithmetic only")

    laws, refusals = _gate_model_laws(tangent, tuple(laws) if laws else tuple(default_laws(spec)))
    record["law_refusals"] = refusals
    ii_all = iii_all = geometry_all = True
    geometry_seen = False
    checked_laws: List[str] = []
    errored = False
    for law in laws:
        entry: Dict[str, object] = {"law": law.label, "support_size": len(law.support)}
        per_law.append(entry)
        if len(law.support) > MAX_COMPLETE_BASIS_SUPPORT:
            entry.update(checked=False, reason=(
                f"support of {len(law.support)} points exceeds the complete-basis limit "
                f"{MAX_COMPLETE_BASIS_SUPPORT}; not checked rather than sampled"))
            continue
        basis, basis_text = _complete_tangent_basis(tangent, law)
        if basis is None:
            return not_checked(basis_text)
        try:
            psi_base = psi(law)
            params_law = dict(params or {})
            for name, value in law_scalars(spec, law, psi_base).items():
                params_law.setdefault(name, value)
        except (ZeroDivisionError, ZeroMassCell, DiscreteLayerInapplicable, TargetError) as exc:
            entry.update(checked=False, reason=(
                f"Ψ or a law-dependent scalar is undefined at this law "
                f"({type(exc).__name__}: {exc})"))
            continue

        def values_of(node: IRNode) -> List[Fraction]:
            memo: dict = {}
            return [eval_ir(node, dict(zip(law.coords, pt)), law, params_law, nuisances,
                            cache=memo, density_bindings=density_bindings,
                            density_source=density_source) if p > 0 else Fraction(0)
                    for pt, p in zip(law.support, law.probs)]

        try:
            phi = values_of(candidate)
            ref = values_of(reference)
        except Exception as exc:  # noqa: BLE001 -- recorded, never a pass
            errored = True
            entry.update(checked=False, reason=(
                f"could not evaluate the candidate or IF_np: {type(exc).__name__}: {exc}"))
            continue
        checked_laws.append(law.label)
        entry.update(checked=True, basis_dimension=len(basis), basis=basis_text)

        # (ii) exact: <phi - IF_np, b> = 0 on the complete basis.
        diff = [a - b for a, b in zip(phi, ref)]
        worst_ii = Fraction(0)
        bad_ii: List[str] = []
        for label, b in basis:
            value = sum((p * d * s for p, d, s in zip(law.probs, diff, b)), Fraction(0))
            if value != 0:
                bad_ii.append(label)
                worst_ii = max(worst_ii, abs(value))
        entry["ii_difference_orthogonal_to_tangent"] = not bad_ii
        entry["ii_max_abs_inner_product"] = str(worst_ii)
        if bad_ii:
            ii_all = False
            failures.append(
                f"[{law.label}] (ii) <phi - IF_np, b> != 0 for {len(bad_ii)} of {len(basis)} "
                f"basis directions (first {bad_ii[0]!r}, max |.| = "
                f"{_diagnostic_number(worst_ii, '.3e')}): phi and IF_np do not represent the "
                f"same derivative on T, so phi is not Pi_T IF_np")

        # (iii) the derivative identity along EVERY basis direction.
        worst_iii = Fraction(0)
        bad_iii: List[str] = []
        incomplete: List[str] = []
        for label, b in basis:
            target = sum((p * s * v for p, s, v in zip(law.probs, b, phi)), Fraction(0))
            estimate, ests, _central = _directional_derivative(
                psi, lambda t, sc=tuple(b): law.tilted(sc, t), psi_base, steps)
            if estimate is None:
                incomplete.append(label)
                continue
            errs = [abs(e - target) for e in ests if e is not None]
            err = min(errs)
            worst_iii = max(worst_iii, err)
            if err > tol and not _converges(errs, tol):
                bad_iii.append(label)
        entry["iii_derivative_identity_complete_basis"] = not bad_iii and not incomplete
        entry["iii_directions"] = len(basis)
        entry["iii_max_error"] = _diagnostic_number(worst_iii, ".3e")
        if incomplete:
            entry["iii_no_admissible_step"] = incomplete[:10]
        if bad_iii or incomplete:
            iii_all = False
            if bad_iii:
                failures.append(
                    f"[{law.label}] (iii) the derivative identity fails along {len(bad_iii)} "
                    f"of {len(basis)} complete-basis directions (first {bad_iii[0]!r}, max "
                    f"error {_diagnostic_number(worst_iii, '.3e')})")
            if incomplete:
                failures.append(
                    f"[{law.label}] (iii) {len(incomplete)} basis direction(s) had no "
                    f"admissible finite-difference step; the complete-basis check is "
                    f"incomplete")

        verify = getattr(tangent, "verify_orthogonality", None)
        if callable(verify):
            geometry_seen = True
            geometry = verify(law)
            entry["projection_geometry"] = geometry.to_dict()
            if not geometry.ok:
                geometry_all = False
                failures.append(f"[{law.label}] projection geometry: "
                                + ("; ".join(geometry.failures[:2]) or geometry.reason))
        else:
            entry["projection_geometry"] = {
                "checked": False,
                "reason": f"no verify_orthogonality for tangent kind "
                          f"{getattr(tangent, 'kind', '?')!r}"}

    record["laws"] = checked_laws
    if not checked_laws:
        record["status"] = "ERROR" if errored else "NOT_CHECKED"
        return not_checked("no law of the declared model could be checked"
                           + ("; see per_law" if per_law or refusals else ""))
    record["ii_difference_orthogonal_to_tangent"] = ii_all
    record["iii_derivative_identity_complete_basis"] = iii_all
    # None: no compiled geometry check exists for this tangent kind (not a pass).
    record["projection_geometry_ok"] = geometry_all if geometry_seen else None
    record["status"] = "PASS" if (ii_all and iii_all and geometry_all and not errored) else (
        "FAIL" if failures else "ERROR")
    return record
