"""Independent numerical falsification on **continuous** models.

Why this is a different module, not a flag
------------------------------------------
The discrete verifier's workhorse is the point-mass path
``P_t = (1−t)P + t·δ_{o*}``. On a finite discrete model every such mixture is
still in the model, so the path is a submodel and
``d/dt Ψ(P_t)|₀ = φ(o*)`` is exactly the identity to test.

On a model dominated by Lebesgue measure that path leaves the model: ``δ_{o*}``
is not absolutely continuous with respect to ``P``, so ``P_t`` has no density
and ``Ψ(P_t)`` is not even defined by the same formula. Bolting quadrature onto
point-mass contamination would produce numbers, and they would not be evidence
about a continuous model.

What is tested instead
----------------------
Model-valid paths through ``P`` with a declared score ``s ∈ T``, ``E_P[s] = 0``:

``affine``      ``dP_t/dP = 1 + t·s``     (a probability density while ``t·s > −1``)
``exp_tilt``    ``dP_t/dP = e^{t s} / E_P[e^{t s}]``

Both have score ``s`` at ``t = 0``, so pathwise differentiability says

    d/dt Ψ(P_t)|₀  =  ⟪φ, s⟫  =  ∫ φ·s dP.

That inner-product identity — together with ``∫ φ dP = 0`` — is what this
module tries to refute, at several step sizes and on several laws.

Floating-point arithmetic
-------------------------
The discrete verifier uses exact rationals and can say "error is exactly zero".
Nothing here can. Every quantity is a float produced by quadrature, so this
module reports a *status with diagnostics*, distinguishes quadrature error from
model error, and refuses to say PASS when it cannot establish that the
integration itself converged:

``PASS``              identity held, quadrature converged, paths valid
``FAIL``              a mismatch that persists as the step size shrinks
``UNSTABLE``          quadrature or the finite-difference limit did not settle
``INVALID_PATH``      no admissible perturbation existed to test with
``NUMERICAL_ERROR``   overflow / NaN / non-finite intermediate, a quadrature
                      rule that could not be built, or Ψ undefined at every
                      reference law
``UNSUPPORTED``       no continuous Ψ evaluator for this estimand kind, or a
                      candidate node or tangent this layer cannot evaluate

It shares no code with the symbolic derivation, and — like the discrete
verifier — it can only refute, never prove.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .ir import (
    Add,
    CondExp,
    Const,
    Density,
    Exp,
    Expectation,
    Indicator,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
    Select,
    Step,
    StrictStep,
)
from .spec import ProblemSpec

__all__ = [
    "ContinuousLaw",
    "ContinuousResult",
    "default_continuous_laws",
    "reference_box",
    "reference_breaks",
    "psi_evaluator_continuous",
    "verify_candidate_continuous",
    "parameter_breaks",
    "LawOutsideDomain",
    "CONTINUOUS_SUPPORTED_KINDS",
]

#: Estimand kinds with an independent continuous Ψ evaluator. Anything outside
#: this set returns ``UNSUPPORTED`` with a reason rather than a number.
CONTINUOUS_SUPPORTED_KINDS = frozenset({
    "constant", "mean", "moment", "variance", "covariance",
    "ratio_of_means", "polynomial_moment", "iterated_mean", "cdf",
    "expected_conditional_variance", "estimating_equation",
    # NOT here: mar_mean, potential_outcome_mean, ate. Their treatment /
    # indicator coordinate is discrete, so the law is mixed
    # discrete--continuous and the tensor-product quadrature rule this layer
    # uses does not represent it. Reported UNSUPPORTED with that reason rather
    # than approximated.
})


class ContinuousVerifierError(Exception):
    """The continuous verifier cannot run on this problem."""


class LawOutsideDomain(ContinuousVerifierError):
    """``Ψ`` is undefined at this reference law — the law is outside the
    estimand's own domain (a vanishing denominator, an estimating equation
    with no root or several roots in its bracket). Such a law is skipped with
    the reason recorded; it is not a counterexample and not a verifier
    fault."""


# ---------------------------------------------------------------------------
# Laws as quadrature rules
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ContinuousLaw:
    """A law on a box, carried as a quadrature rule.

    ``weights[i]`` already folds in the density, so ``E_P[g] = Σ wᵢ g(xᵢ)`` and
    the total mass ``Σ wᵢ`` should be 1. Mass is *checked*, never imposed on the
    base law: a normalisation that silently divides would hide a bad density.

    Perturbations are just reweightings, which is what makes paths cheap — the
    nodes never move.
    """

    coords: Tuple[str, ...]
    points: np.ndarray          # (N, d)
    weights: np.ndarray         # (N,)
    label: str = ""
    nodes: int = 0
    #: The (normalised) joint density as a FUNCTION of a points array, kept
    #: alongside the rule so the rule can be rebuilt. Most estimands never need
    #: it; an estimating equation with a threshold that moves with its
    #: parameter does, because the panel split that keeps Gauss–Legendre exact
    #: must sit at the root, and the root is not known until it is found.
    density: Optional[Callable[[np.ndarray], np.ndarray]] = None
    box: Tuple[Tuple[float, float], ...] = ()
    breaks: Tuple[Tuple[float, ...], ...] = ()

    @property
    def mass(self) -> float:
        return float(self.weights.sum())

    def expect(self, values: np.ndarray) -> float:
        return float(np.dot(self.weights, values))

    def col(self, name: str) -> np.ndarray:
        return self.points[:, self.coords.index(name)]

    def reweighted(self, weights: np.ndarray, label: str = "",
                   factor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                   ) -> "ContinuousLaw":
        """The same nodes with new weights.

        ``factor`` is the reweighting as a FUNCTION of points (``1 + t·s``,
        ``e^{t s}/Z``). When both it and this law's density are known the new
        law keeps a density too, so it can still be re-quadratured; otherwise
        the density is dropped rather than guessed.
        """
        density = None
        if factor is not None and self.density is not None:
            base = self.density

            def density(pts: np.ndarray, _b=base, _f=factor) -> np.ndarray:
                return _b(pts) * _f(pts)

        return ContinuousLaw(coords=self.coords, points=self.points,
                             weights=weights, label=label or self.label,
                             nodes=self.nodes, density=density, box=self.box,
                             breaks=self.breaks)

    def requadrature(self, extra_breaks: "Mapping[str, Sequence[float]] | None" = None,
                     nodes: Optional[int] = None) -> "ContinuousLaw":
        """Rebuild the rule from the density with additional panel breaks.

        Refuses, rather than interpolating, when the law carries no density:
        a rule with nodes in the wrong places cannot be repaired from its
        weights.
        """
        if self.density is None or not self.box:
            raise ContinuousVerifierError(
                f"law {self.label!r} carries no density function, so its "
                f"quadrature rule cannot be rebuilt with a panel break at a "
                f"parameter-dependent threshold"
            )
        breaks = [list(b) for b in self.breaks] or [[] for _ in self.coords]
        for name, values in (extra_breaks or {}).items():
            if name not in self.coords:
                raise ContinuousVerifierError(
                    f"threshold coordinate {name!r} is not a coordinate of the law"
                )
            breaks[self.coords.index(name)].extend(float(v) for v in values)
        n = nodes or self.nodes
        points, quad_w = _tensor_gauss_legendre(self.box, n, breaks)
        return ContinuousLaw(coords=self.coords, points=points,
                             weights=quad_w * self.density(points),
                             label=self.label, nodes=n, density=self.density,
                             box=self.box,
                             breaks=tuple(tuple(sorted(set(b))) for b in breaks))

    def marginal_density(self, coord: str, at: np.ndarray) -> np.ndarray:
        """``f_{P,coord}(a)`` for each ``a`` in ``at``, from the joint density.

        Integrates the joint density over the OTHER coordinates with a rule of
        this law's node count and breaks. This is the measure-dependent object
        the :class:`ir.Density` node denotes, computed from the law rather than
        read from any nuisance — which is what makes it an independent check.
        """
        if self.density is None or not self.box:
            raise ContinuousVerifierError(
                f"law {self.label!r} carries no density function, so a "
                f"marginal density at a point cannot be evaluated from it"
            )
        if coord not in self.coords:
            raise ContinuousVerifierError(
                f"density coordinate {coord!r} is not a coordinate of the law"
            )
        i = self.coords.index(coord)
        at = np.atleast_1d(np.asarray(at, dtype=float))
        uniq, inverse = np.unique(at, return_inverse=True)
        d = len(self.coords)
        if d == 1:
            vals = np.asarray(self.density(uniq[:, None]), dtype=float)
            return vals[inverse]
        others = [k for k in range(d) if k != i]
        box_o = [self.box[k] for k in others]
        breaks = self.breaks or tuple(() for _ in self.coords)
        brk_o = [list(breaks[k]) for k in others]
        pts_o, w_o = _tensor_gauss_legendre(box_o, self.nodes, brk_o)
        out = np.empty(uniq.shape[0])
        for j, a in enumerate(uniq):
            full = np.empty((pts_o.shape[0], d))
            full[:, others] = pts_o
            full[:, i] = a
            out[j] = float(np.dot(w_o, self.density(full)))
        return out[inverse]


@functools.lru_cache(maxsize=None)
def _leggauss(nodes: int):
    """Reference Gauss–Legendre nodes and weights on ``[-1, 1]``, cached.

    A root search that re-quadratures the law at every trial value would
    otherwise recompute the same eigenvalue problem thousands of times.
    """
    xs, ws = np.polynomial.legendre.leggauss(nodes)
    xs.setflags(write=False)
    ws.setflags(write=False)
    return xs, ws


def _axis_rule(lo: float, hi: float, nodes: int, breaks: Sequence[float]):
    """A Gauss–Legendre rule on ``[lo, hi]``, split into panels at ``breaks``.

    Gauss–Legendre converges spectrally on a *smooth* integrand and barely at
    all across a jump. A CDF's integrand is an indicator, so a single rule over
    the whole axis leaves the quadrature unconverged and the verifier
    reports UNSTABLE rather than PASS.

    The remedy is to integrate exactly, not to relax the tolerance: the location of
    the discontinuity is *known* — it is the threshold the estimand names — so
    the axis is subdivided there and each panel carries a smooth integrand
    again. Breaks come from the estimand, never from the candidate.
    """
    edges = [lo] + sorted(b for b in breaks if lo < b < hi) + [hi]
    xs, ws = _leggauss(nodes)
    pts, wts = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        half = (b - a) / 2.0
        pts.append((xs + 1.0) * half + a)
        wts.append(ws * half)
    return np.concatenate(pts), np.concatenate(wts)


def _tensor_gauss_legendre(box: Sequence[Tuple[float, float]], nodes: int,
                           breaks: Sequence[Sequence[float]] = ()):
    """Tensor-product Gauss–Legendre nodes and weights on a box."""
    breaks = list(breaks) or [()] * len(box)
    per_dim = []
    for (lo, hi), brk in zip(box, breaks):
        per_dim.append(_axis_rule(lo, hi, nodes, brk))
    grids = np.meshgrid(*[p for p, _ in per_dim], indexing="ij")
    wgrids = np.meshgrid(*[w for _, w in per_dim], indexing="ij")
    points = np.stack([g.ravel() for g in grids], axis=1)
    weights = np.ones(points.shape[0])
    for w in wgrids:
        weights = weights * w.ravel()
    return points, weights


def build_law(
    coords: Sequence[str],
    box: Sequence[Tuple[float, float]],
    density: Callable[[np.ndarray], np.ndarray],
    *,
    nodes: int = 24,
    label: str = "",
    breaks: Sequence[Sequence[float]] = (),
) -> ContinuousLaw:
    """Discretise ``density`` on ``box`` with an ``nodes``-point rule per axis.

    ``breaks`` gives per-axis interior points at which to split the rule into
    panels; see :func:`_axis_rule`.
    """
    points, quad_w = _tensor_gauss_legendre(box, nodes, breaks)
    dens = np.asarray(density(points), dtype=float)
    if dens.shape != (points.shape[0],):
        raise ContinuousVerifierError("density must return one value per point")
    if not np.all(np.isfinite(dens)) or np.any(dens < 0):
        raise ContinuousVerifierError("density is negative or non-finite on the box")
    brk = tuple(tuple(sorted(float(b) for b in bs)) for bs in (breaks or ()))
    if not brk:
        brk = tuple(() for _ in coords)
    return ContinuousLaw(coords=tuple(coords), points=points,
                         weights=quad_w * dens, label=label, nodes=nodes,
                         density=density,
                         box=tuple((float(lo), float(hi)) for lo, hi in box),
                         breaks=brk)


# ---------------------------------------------------------------------------
# A small library of reference laws
# ---------------------------------------------------------------------------
def _truncated_normal_density(mu, sigma):
    """A Gaussian bump restricted to the box; ``mu``/``sigma`` are per-axis."""
    mu = np.atleast_1d(np.asarray(mu, dtype=float))
    sigma = np.atleast_1d(np.asarray(sigma, dtype=float))

    def f(points: np.ndarray) -> np.ndarray:
        z = (points - mu) / sigma
        return np.exp(-0.5 * np.sum(z * z, axis=1))

    return f


def reference_box(spec: ProblemSpec) -> List[Tuple[float, float]]:
    """Where to put the reference laws, given what the MODEL assumes.

    The default box is symmetric about the origin, which is the least special
    choice. One estimand needs more: `ratio_of_means` carries the model
    assumption ``E[denominator] ≠ 0``, and on a symmetric box every reference
    law has ``E[Z] = 0`` exactly. Testing there would not be a hard case — it
    would be a law the model *excludes*, and the verifier refuses to evaluate
    Ψ there.

    So the denominator coordinate is placed on a strictly positive interval.
    The choice never depends on the candidate.
    """
    box = [(-1.0, 1.0)] * len(spec.model.observation)
    if spec.estimand.kind == "ratio_of_means":
        i = spec.model.observation.index(spec.estimand.params["denominator"])
        box[i] = (0.5, 1.5)
    return box


def reference_breaks(spec: ProblemSpec) -> List[List[float]]:
    """Per-axis points where the integrand is known to be discontinuous.

    Derived from the ESTIMAND, which is where the threshold is declared. A
    `cdf` at `q` makes the integrand jump at `q`; splitting the quadrature
    there restores the smoothness Gauss–Legendre needs, rather than leaving the
    rule unconverged and the verdict UNSTABLE.
    """
    breaks: List[List[float]] = [[] for _ in spec.model.observation]
    if spec.estimand.kind == "cdf":
        i = spec.model.observation.index(spec.estimand.params["of"])
        breaks[i].append(float(spec.estimand.params["at"]))
    if spec.estimand.kind == "estimating_equation":
        # Fixed thresholds only. A threshold that moves with the parameter is
        # placed by `parameter_breaks` once the parameter's value is known.
        for _c, _p, _m, inds in spec.estimand.params["score"]:
            for coord, _op, (a, b) in inds:
                if a == 0:
                    breaks[spec.model.observation.index(coord)].append(float(b))
    return [sorted(set(b)) for b in breaks]


def parameter_breaks(spec: ProblemSpec, value: float) -> Dict[str, List[float]]:
    """Per-coordinate discontinuities that depend on the parameter's VALUE.

    An estimating equation with a threshold ``a·θ + b`` has an integrand that
    jumps at a point that moves with ``θ``. Given a value of ``θ`` — the root
    under the law being evaluated, or a trial value inside the root search —
    this returns where the panel must be split. The location comes from the
    estimand's declared score; nothing about the candidate enters.
    """
    out: Dict[str, List[float]] = {}
    if spec.estimand.kind != "estimating_equation":
        return out
    for _c, _p, _m, inds in spec.estimand.params["score"]:
        for coord, _op, (a, b) in inds:
            if a != 0:
                out.setdefault(coord, []).append(float(a) * float(value) + float(b))
    return out


def default_continuous_laws(spec: ProblemSpec, nodes: int = 24) -> List[ContinuousLaw]:
    """Reference laws on the declared coordinates.

    Heterogeneous: a flat law, a smooth unimodal one, and a
    correlated one. A candidate that is wrong only for dependent coordinates —
    the covariance failure mode — would slip past a product-form law alone.

    Densities are normalised by their own quadrature mass here (these are
    *constructed* reference laws, not user input); the verifier still checks
    the mass.
    """
    d = len(spec.model.observation)
    coords = spec.model.observation
    box = reference_box(spec)
    breaks = reference_breaks(spec)
    out: List[ContinuousLaw] = []

    centre = np.array([(lo + hi) / 2.0 + 0.15 * (hi - lo) / 2.0 for lo, hi in box])
    width = np.array([0.7 * (hi - lo) / 2.0 for lo, hi in box])
    specs: List[Tuple[str, Callable]] = [
        ("uniform", lambda pts: np.ones(pts.shape[0])),
        ("smooth-unimodal", _truncated_normal_density(centre, width)),
    ]
    # The dependent/tilted densities are written in *box coordinates* — each
    # axis rescaled to [−1, 1] — so they stay strictly positive whatever box
    # `reference_box` chose. Writing them in raw coordinates would give a
    # negative density as soon as one axis moves off the symmetric interval.
    def _unit(pts: np.ndarray, axis: int) -> np.ndarray:
        lo, hi = box[axis]
        return (2.0 * pts[:, axis] - (lo + hi)) / (hi - lo)

    if d >= 2:
        specs.append((
            "correlated",
            lambda pts: 1.0 + 0.75 * _unit(pts, 0) * _unit(pts, 1),
        ))
    else:
        specs.append(("tilted", lambda pts: 1.0 + 0.6 * _unit(pts, 0)))

    for label, dens in specs:
        law = build_law(coords, box, dens, nodes=nodes, label=label,
                        breaks=breaks)
        m = law.mass

        def normalised(pts: np.ndarray, _d=dens, _m=m) -> np.ndarray:
            return np.asarray(_d(pts), dtype=float) / _m

        out.append(ContinuousLaw(coords=law.coords, points=law.points,
                                 weights=law.weights / m, label=label,
                                 nodes=nodes, density=normalised, box=law.box,
                                 breaks=law.breaks))
    return out


# ---------------------------------------------------------------------------
# Conditioning on a tensor-product quadrature rule
# ---------------------------------------------------------------------------
def _conditioning_cells(law: ContinuousLaw, given: Sequence[str]):
    """Group the quadrature nodes by the value of the conditioning coordinates.

    This is nested quadrature, not empirical matching. The rule is a tensor
    product, so the nodes sharing a conditioning subvector form a COMPLETE
    fibre of the remaining axes, and the conditioning values repeat as the very
    same floats -- they come from one per-axis rule via ``meshgrid``. Grouping
    by exact equality is therefore a structural operation on the grid, and the
    guard below refuses any law where that structure does not hold rather than
    silently averaging over ragged groups.

    Returns ``(inverse, n_cells)`` where ``inverse[i]`` is node ``i``'s cell.
    """
    missing = [c for c in given if c not in law.coords]
    if missing:
        raise ContinuousVerifierError(
            f"conditioning coordinate(s) {', '.join(map(str, missing))} are not coordinates of the law"
        )
    gi = [law.coords.index(c) for c in given]
    uniq, inverse = np.unique(law.points[:, gi], axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    counts = np.bincount(inverse, minlength=uniq.shape[0])
    if counts.size == 0 or not np.all(counts == counts[0]):
        raise ContinuousVerifierError(
            "the quadrature rule is not a tensor product in the conditioning "
            "coordinates, so its nodes do not decompose into equal fibres; "
            "conditional integration is refused rather than approximated"
        )
    return inverse, int(uniq.shape[0])


def _cell_ratio(law: ContinuousLaw, values: np.ndarray,
                inverse: np.ndarray, n_cells: int, given) -> np.ndarray:
    """``E[values | given]`` at every node, by fibre-wise nested quadrature.

    Numerator and denominator both carry the conditioning axes' quadrature
    weight, so it cancels and what is left is
    ``int g(y, z) f(y, z) dy / int f(y, z) dy`` -- the conditional expectation,
    integrated with the law's own rule rather than with a fitted model.
    """
    num = np.bincount(inverse, weights=law.weights * values, minlength=n_cells)
    den = np.bincount(inverse, weights=law.weights, minlength=n_cells)
    if np.any(den <= 0.0) or not np.all(np.isfinite(den)):
        raise ContinuousVerifierError(
            f"a conditioning cell of ({', '.join(given)}) carries no mass under "
            f"this law; E[. | {', '.join(given)}] is not identified there"
        )
    return (num / den)[inverse]


# ---------------------------------------------------------------------------
# Evaluating the candidate under a continuous law
# ---------------------------------------------------------------------------
def eval_ir_continuous(
    node: IRNode,
    law: ContinuousLaw,
    *,
    params: Optional[Dict[str, float]] = None,
    nuisances: Optional[Dict[str, Callable]] = None,
) -> np.ndarray:
    """Evaluate a candidate IR node at every quadrature node.

    ``Expectation`` is evaluated by the law's own quadrature rule, so a nested
    expectation costs nothing extra — the nodes are shared.
    """
    params = params or {}
    nuisances = nuisances or {}

    def ev(n: IRNode) -> np.ndarray:
        ones = np.ones(law.points.shape[0])
        if isinstance(n, Const):
            return ones * float(n.value)
        if isinstance(n, Obs):
            return law.col(n.name)
        if isinstance(n, ScalarParam):
            if n.name not in params:
                raise ContinuousVerifierError(
                    f"scalar parameter {n.name!r} was not supplied"
                )
            return ones * float(params[n.name])
        if isinstance(n, Nuisance):
            if n.name not in nuisances:
                raise ContinuousVerifierError(
                    f"nuisance {n.name!r} was not supplied"
                )
            return np.asarray(nuisances[n.name](law, [ev(a) for a in n.args]),
                              dtype=float)
        if isinstance(n, Density):
            # Measure-dependent: computed from the law's own density by
            # integrating out the other coordinates, never read from a
            # nuisance. Constant across nodes when `at` is.
            return law.marginal_density(n.coord, ev(n.at))
        if isinstance(n, Indicator):
            return (np.abs(ev(n.target) - float(n.value)) < 1e-12).astype(float)
        if isinstance(n, Step):
            return (ev(n.arg) >= 0.0).astype(float)
        if isinstance(n, StrictStep):
            return (ev(n.arg) > 0.0).astype(float)
        if isinstance(n, Select):
            vals = [ev(a) for a in n.args]
            out_v = vals[0]
            for v in vals[1:]:
                out_v = np.maximum(out_v, v) if n.op == "max" else np.minimum(out_v, v)
            return out_v
        if isinstance(n, Exp):
            return np.exp(ev(n.arg))
        if isinstance(n, Expectation):
            return ones * law.expect(ev(n.body))
        if isinstance(n, CondExp):
            # A FUNCTION of the node, not a scalar: one value per quadrature
            # node, constant along each conditioning fibre. Broadcasting a
            # single number here would be the silent collapse the separate IR
            # constructor exists to prevent.
            inverse, n_cells = _conditioning_cells(law, n.given)
            return _cell_ratio(law, ev(n.body), inverse, n_cells, n.given)
        if isinstance(n, Add):
            acc = np.zeros(law.points.shape[0])
            for a in n.args:
                acc = acc + ev(a)
            return acc
        if isinstance(n, Mul):
            acc = ones
            for a in n.args:
                acc = acc * ev(a)
            return acc
        if isinstance(n, Pow):
            return ev(n.base) ** n.exp
        raise ContinuousVerifierError(
            f"no continuous evaluation for IR node {type(n).__name__}"
        )

    return ev(node)


# ---------------------------------------------------------------------------
# Ψ, built from the SPEC alone
# ---------------------------------------------------------------------------
def psi_evaluator_continuous(spec: ProblemSpec) -> Callable[[ContinuousLaw], float]:
    """``Ψ(·)`` as a plain function of a continuous law.

    Written against the typed spec, exactly as the discrete evaluator is, so a
    bug in the symbolic pipeline shows up as disagreement rather than being
    reproduced on both sides.
    """
    kind = spec.estimand.kind
    p = spec.estimand.params
    if kind not in CONTINUOUS_SUPPORTED_KINDS:
        raise ContinuousVerifierError(
            f"no continuous Ψ evaluator for estimand kind {kind!r}; "
            f"the continuous layer covers these estimand kinds: {', '.join(sorted(CONTINUOUS_SUPPORTED_KINDS))}"
        )

    if kind == "constant":
        c = float(p["value"])
        return lambda law: c

    if kind == "mean":
        name = p["of"]
        return lambda law: law.expect(law.col(name))

    if kind == "moment":
        name, power = p["of"], p["power"]
        return lambda law: law.expect(law.col(name) ** power)

    if kind == "variance":
        name = p["of"]

        def psi_var(law: ContinuousLaw) -> float:
            y = law.col(name)
            m = law.expect(y)
            return law.expect((y - m) ** 2)

        return psi_var

    if kind == "covariance":
        a_name, b_name = p["of"], p["other"]

        def psi_cov(law: ContinuousLaw) -> float:
            a, b = law.col(a_name), law.col(b_name)
            return law.expect((a - law.expect(a)) * (b - law.expect(b)))

        return psi_cov

    if kind == "ratio_of_means":
        n_name, d_name = p["numerator"], p["denominator"]

        def psi_ratio(law: ContinuousLaw) -> float:
            den = law.expect(law.col(d_name))
            if abs(den) < 1e-12:
                raise ContinuousVerifierError(
                    "E[denominator] is numerically zero under this law; the "
                    "ratio functional is undefined there"
                )
            return law.expect(law.col(n_name)) / den

        return psi_ratio

    if kind == "cdf":
        name, at = p["of"], float(p["at"])

        def psi_cdf(law: ContinuousLaw) -> float:
            return law.expect((law.col(name) <= at).astype(float))

        return psi_cdf

    if kind == "polynomial_moment":
        terms = p["terms"]

        def psi_poly(law: ContinuousLaw) -> float:
            total = 0.0
            for coeff, moments in terms:
                factor = float(coeff)
                for mono in moments:
                    g = np.ones(law.points.shape[0])
                    for coord, exponent in mono:
                        g = g * law.col(coord) ** exponent
                    factor *= law.expect(g)
                total += factor
            return total

        return psi_poly

    if kind == "iterated_mean":
        of_name, given = p["of"], tuple(p["given"])

        def psi_iterated(law: ContinuousLaw) -> float:
            # Computed as written: an inner conditional expectation over the
            # non-conditioning coordinates, then an outer average. Agreement
            # with E[Y] is a *result*, not an assumption.
            gi = [law.coords.index(c) for c in given]
            yi = law.coords.index(of_name)
            keys = law.points[:, gi]
            # Quadrature nodes are a tensor grid, so the distinct values of the
            # conditioning coordinates are exactly the grid slices.
            uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
            total = 0.0
            for k in range(uniq.shape[0]):
                sel = inverse == k
                mass = float(law.weights[sel].sum())
                if abs(mass) < 1e-15:
                    continue
                inner = float(np.dot(law.weights[sel], law.points[sel, yi])) / mass
                total += mass * inner
            return total

        return psi_iterated

    if kind == "expected_conditional_variance":
        of_name, given = p["of"], tuple(p["given"])

        def psi_ecv(law: ContinuousLaw) -> float:
            """Psi(P) = E_P[(Y - E_P[Y | Z])^2].

            Written with its own fibre loop rather than through
            `_cell_ratio`, which the CANDIDATE evaluator uses. If both sides
            shared one conditional-expectation implementation, a bug in it
            would cancel out of the comparison and the check would confirm
            itself.
            """
            gi = [law.coords.index(c) for c in given]
            yi = law.coords.index(of_name)
            uniq, inverse = np.unique(law.points[:, gi], axis=0,
                                      return_inverse=True)
            inverse = np.asarray(inverse).ravel()
            total = 0.0
            for k in range(uniq.shape[0]):
                sel = inverse == k
                mass = float(law.weights[sel].sum())
                if abs(mass) < 1e-15:
                    continue
                ys = law.points[sel, yi]
                ws = law.weights[sel]
                m = float(np.dot(ws, ys)) / mass
                total += float(np.dot(ws, (ys - m) ** 2))
            return total

        return psi_ecv

    if kind == "estimating_equation":
        return _estimating_equation_evaluator_continuous(spec)

    raise ContinuousVerifierError(f"unreachable: kind {kind!r}")


#: Sub-intervals of the bracket scanned for sign changes before a root is
#: refined. The scan is how the identification assumption — exactly one root
#: in the bracket — is CHECKED on each law instead of taken on trust; it is a
#: grid check, so two roots inside one scan interval would go unseen.
_ROOT_SCAN = 32


def _brent(f: Callable[[float], float], a: float, b: float, fa: float, fb: float,
           xtol: float, maxiter: int = 200) -> float:
    """Brent's root finder on a bracketing interval (``fa·fb < 0``)."""
    eps = np.finfo(float).eps
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    c, fc = a, fa
    d = e = b - a
    for _ in range(maxiter):
        if fb * fc > 0.0:
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2.0 * eps * abs(b) + 0.5 * xtol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0.0:
            return b
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s_ = fb / fa
            if a == c:
                p = 2.0 * xm * s_
                q = 1.0 - s_
            else:
                q = fa / fc
                r = fb / fc
                p = s_ * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s_ - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a, fa = b, fb
        b = b + (d if abs(d) > tol1 else (tol1 if xm > 0.0 else -tol1))
        fb = f(b)
    raise ContinuousVerifierError("root refinement did not converge")


#: Below this, a central-difference slope of E_P[U(O, t)] at the root is
#: treated as zero (regularity screen). Regular reference laws have slopes
#: of order 1e-2 to 1; a density vanishing quadratically at the quantile gives
#: about 1e-8 at the screen's step.
_SLOPE_FLOOR = 1e-6


def _estimating_equation_evaluator_continuous(spec: ProblemSpec):
    """``Ψ(P) = θ(P)``, the root of ``G(θ) = E_P[U(O, θ)]`` in the bracket.

    ``G`` is evaluated by quadrature. A term whose thresholds are all fixed
    contributes a coefficient computed ONCE on the law's own rule (its fixed
    breaks are already in place); a term with a threshold that moves with
    ``θ`` is integrated on a rule rebuilt with a panel break at that threshold
    for every trial value, so the integrand is smooth on every panel and
    Gauss–Legendre stays exact. The identification assumption — exactly one
    root in the bracket — is checked by a sign scan on ``_ROOT_SCAN``
    sub-intervals; a law failing it is outside the estimand's domain and is
    skipped with the reason recorded. Brent's method then refines the root to
    machine precision, so the finite differences downstream see the root and
    not the solver.
    """
    p = spec.estimand.params
    terms = p["score"]
    lo, hi = float(p["bracket"][0]), float(p["bracket"][1])
    name = p["parameter"]
    fixed = [t for t in terms if all(a == 0 for _, _, (a, _) in t[3])]
    moving = [t for t in terms if any(a != 0 for _, _, (a, _) in t[3])]

    def _term_values(rule: ContinuousLaw, mono, inds, theta: float) -> np.ndarray:
        g = np.ones(rule.points.shape[0])
        for coord, e in mono:
            g = g * rule.col(coord) ** e
        for coord, op, (a, b) in inds:
            y = rule.col(coord)
            thr = float(a) * theta + float(b)
            if op == "<=":
                g = g * (y <= thr)
            elif op == "<":
                g = g * (y < thr)
            elif op == ">=":
                g = g * (y >= thr)
            else:
                g = g * (y > thr)
        return g

    def psi(law: ContinuousLaw) -> float:
        fixed_coeffs: Dict[int, float] = {}
        for coeff, power, mono, inds in fixed:
            m = law.expect(_term_values(law, mono, inds, 0.0))
            fixed_coeffs[power] = fixed_coeffs.get(power, 0.0) + float(coeff) * m

        def G(theta: float) -> float:
            val = sum(c * theta ** k for k, c in fixed_coeffs.items())
            if moving:
                rule = law.requadrature(parameter_breaks(spec, theta))
                for coeff, power, mono, inds in moving:
                    val += (float(coeff) * theta ** power
                            * rule.expect(_term_values(rule, mono, inds, theta)))
            return float(val)

        grid = np.linspace(lo, hi, _ROOT_SCAN + 1)
        vals = np.array([G(x) for x in grid])
        if not np.all(np.isfinite(vals)):
            raise ContinuousVerifierError(
                f"E_P[U(O, {name})] is not finite on the bracket under law "
                f"{law.label!r}"
            )
        zeros = np.flatnonzero(vals == 0.0)
        changes = np.flatnonzero(vals[:-1] * vals[1:] < 0.0)
        n_roots = len(zeros) + len(changes)
        if n_roots != 1:
            raise LawOutsideDomain(
                f"E_P[U(O, {name})] changes sign {n_roots} time(s) on a "
                f"{_ROOT_SCAN}-point scan of [{lo:g}, {hi:g}] under law "
                f"{law.label!r}; the estimand needs exactly one root there, so "
                f"this law is outside its identification region"
            )
        if len(zeros) == 1:
            root = float(grid[zeros[0]])
        else:
            i = int(changes[0])
            a, b = float(grid[i]), float(grid[i + 1])
            root = _brent(G, a, b, float(vals[i]), float(vals[i + 1]),
                          xtol=1e-14 * max(1.0, abs(a), abs(b)))
        # REGULARITY. A unique sign change is not enough: where the
        # slope ∂θ E_P[U] vanishes at the root -- a density that is zero at the
        # quantile, or a CDF that is flat across a gap (floating-point noise on
        # the flat stretch can masquerade as one sign change) -- the root is
        # not a regular parameter and the influence function divides by zero.
        # Screened by a central difference; |slope| below _SLOPE_FLOOR is zero.
        # The root must also be INTERIOR with a strict sign change across it:
        # an exact zero on the bracket's edge -- the 0- or 1-quantile, where
        # E_P[U] touches zero without crossing it -- is not identified as a
        # regular root, however the scan happened to land on it.
        h = 1e-4 * (hi - lo)
        if not (lo < root - h and root + h < hi):
            raise LawOutsideDomain(
                f"the root {root:.6g} of E_P[U(O, {name})] lies on the edge of the "
                f"bracket [{lo:g}, {hi:g}] under law {law.label!r}; it is not an "
                f"interior regular root, so the law is outside the estimand's domain")
        g_lo, g_hi = G(root - h), G(root + h)
        if not (g_lo * g_hi < 0.0):
            raise LawOutsideDomain(
                f"E_P[U(O, {name})] does not change sign across the root "
                f"{root:.6g} under law {law.label!r}; the root is not a regular "
                f"parameter there, so the law is outside the estimand's domain")
        slope = (g_hi - g_lo) / (2.0 * h)
        if not math.isfinite(slope) or abs(slope) < _SLOPE_FLOOR:
            raise LawOutsideDomain(
                f"∂{name} E_P[U(O, {name})] is numerically zero at the root "
                f"{root:.6g} under law {law.label!r} (|slope| = {abs(slope):.2e}); "
                f"the root is not a regular parameter there, so the law is outside "
                f"the estimand's domain")
        return root

    return psi


# ---------------------------------------------------------------------------
# Model-valid score directions
# ---------------------------------------------------------------------------
def _centre(law: ContinuousLaw, s: np.ndarray) -> np.ndarray:
    return s - law.expect(s)


def _column(k: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda pts: pts[:, k]


def _column_power(k: int, e: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda pts: pts[:, k] ** e


def _column_sin_pi(k: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda pts: np.sin(np.pi * pts[:, k])


def _column_positive(k: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda pts: (pts[:, k] > 0).astype(float)


def _column_product(ka: int, kb: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda pts: pts[:, ka] * pts[:, kb]


def _column_cos_pi_sum(ka: int, kb: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda pts: np.cos(np.pi * (pts[:, ka] + pts[:, kb]))


def _score_functions(spec: ProblemSpec, coords: Sequence[str]
                     ) -> List[Tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """Uncentred score directions as FUNCTIONS of a points array.

    Functions rather than arrays so that a path law can carry its density
    ``f·(1 + t·s)`` as a function too, which is what lets Ψ be evaluated on a
    rule rebuilt at the path law's own root. Centring is done per law by the
    caller.
    """
    tangent = spec.model.tangent
    out: List[Tuple[str, Callable[[np.ndarray], np.ndarray]]] = []
    coords = tuple(coords)

    if tangent.is_full:
        # A bounded, smooth spanning family for L²₀ on a box: low-degree
        # polynomials, a couple of trigonometric directions, and one
        # discontinuous direction (a half-space indicator) so the test is not
        # confined to analytic scores.
        for name in spec.model.observation:
            k = coords.index(name)
            out.append((f"{name}", _column(k)))
            out.append((f"{name}^2", _column_power(k, 2)))
            out.append((f"sin(pi*{name})", _column_sin_pi(k)))
            out.append((f"1[{name}>0]", _column_positive(k)))
        if len(spec.model.observation) >= 2:
            ka = coords.index(spec.model.observation[0])
            kb = coords.index(spec.model.observation[1])
            out.append(("x0*x1", _column_product(ka, kb)))
            out.append(("cos(pi*(x0+x1))", _column_cos_pi_sum(ka, kb)))
        return out

    generators = getattr(tangent, "generators", None)
    if generators is None:
        # A restricted tangent with no declared generator functions -- a
        # compiled factorisation, say -- has its directions defined by a
        # projection this layer does not implement. Returning an empty list
        # would look like "nothing to test" and let a PASS through on no
        # evidence at all, so it raises and the caller reports UNSUPPORTED.
        raise ContinuousVerifierError(
            f"the continuous layer has no score directions for tangent kind "
            f"{getattr(tangent, 'kind', '?')!r}: its directions are defined by "
            f"an L²(P) projection that is implemented only for "
            f"finitely supported laws. The discrete layer covers this model."
        )

    # Restricted model: exactly the declared generators.
    for name, g in generators:
        def fn(pts: np.ndarray, _g=g) -> np.ndarray:
            return np.array([float(_g(dict(zip(coords, pts[i]))))
                             for i in range(pts.shape[0])])
        out.append((name, fn))
    return out


def continuous_score_directions(
    spec: ProblemSpec, law: ContinuousLaw
) -> List[Tuple[str, np.ndarray]]:
    """Legal perturbation directions for this MODEL, centred under ``law``.

    Taken from the declared tangent space, never invented here. Perturbing a
    restricted model along a direction it excludes tests a different statistical
    problem and is not evidence about this one.
    """
    return [(name, _centre(law, fn(law.points)))
            for name, fn in _score_functions(spec, law.coords)]


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def affine_path(law: ContinuousLaw, s: np.ndarray, t: float,
                s_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                ) -> Optional[ContinuousLaw]:
    """``dP_t/dP = 1 + t·s``. ``None`` when that is not a density.

    ``s_fn`` is the centred score as a function of points; when given, the path
    law also carries its density as a function so it can be re-quadratured.
    """
    factor = 1.0 + t * s
    if np.any(factor <= 0.0) or not np.all(np.isfinite(factor)):
        return None
    fn = None
    if s_fn is not None:
        def fn(pts: np.ndarray, _s=s_fn, _t=t) -> np.ndarray:
            return 1.0 + _t * _s(pts)
    return law.reweighted(law.weights * factor, f"{law.label}+affine", factor=fn)


def exp_tilt_path(law: ContinuousLaw, s: np.ndarray, t: float,
                  s_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                  ) -> Optional[ContinuousLaw]:
    """``dP_t/dP = e^{t·s} / E_P[e^{t·s}]``. ``None`` on overflow."""
    with np.errstate(over="ignore"):
        factor = np.exp(t * s)
    if not np.all(np.isfinite(factor)):
        return None
    w = law.weights * factor
    z = float(w.sum())
    if not math.isfinite(z) or z <= 0.0:
        return None
    fn = None
    if s_fn is not None:
        def fn(pts: np.ndarray, _s=s_fn, _t=t, _z=z) -> np.ndarray:
            return np.exp(_t * _s(pts)) / _z
    return law.reweighted(w / z, f"{law.label}+tilt", factor=fn)


PATHS: Dict[str, Callable] = {"affine": affine_path, "exp_tilt": exp_tilt_path}


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------
@dataclass
class ContinuousResult:
    """Structured diagnostics from the continuous verifier. Never a proof."""

    status: str
    paths: Tuple[str, ...] = ()
    laws: Tuple[str, ...] = ()
    step_sizes: Tuple[str, ...] = ()
    n_directions: int = 0
    quadrature_nodes: Tuple[int, ...] = ()
    max_mass_error: float = 0.0
    max_quadrature_drift: float = 0.0
    max_mean_zero_error: float = 0.0
    max_derivative_error: float = 0.0
    max_relative_error: float = 0.0
    exact_arithmetic: bool = False
    converged: bool = True
    roundoff_limited: bool = False
    n_invalid_paths: int = 0
    warnings: List[str] = field(default_factory=list)
    failures: List[str] = field(default_factory=list)
    reason: str = ""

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
            "quadrature_nodes": list(self.quadrature_nodes),
            "max_mass_error": self.max_mass_error,
            "max_quadrature_drift": self.max_quadrature_drift,
            "max_mean_zero_error": self.max_mean_zero_error,
            "max_derivative_error": self.max_derivative_error,
            "max_relative_error": self.max_relative_error,
            "exact_arithmetic": self.exact_arithmetic,
            "converged": self.converged,
            "roundoff_limited": self.roundoff_limited,
            "n_invalid_paths": self.n_invalid_paths,
            "warnings": self.warnings,
            "failures": self.failures[:20],
            "reason": self.reason,
        }


_STEPS = (1e-2, 5e-3, 2.5e-3, 1.25e-3)


def _fd_sequence(psi, path_at, psi0: float, steps) -> Tuple[List[Optional[float]], int]:
    """Central finite differences at each step size; count inadmissible ones."""
    ests: List[Optional[float]] = []
    invalid = 0
    for h in steps:
        p_plus, p_minus = path_at(h), path_at(-h)
        if p_plus is None or p_minus is None:
            ests.append(None)
            invalid += 1
            continue
        try:
            est = (psi(p_plus) - psi(p_minus)) / (2.0 * h)
        except LawOutsideDomain:
            # The perturbed law left the estimand's domain: like a path that
            # leaves the model, this step is inadmissible, not a counterexample.
            ests.append(None)
            invalid += 1
            continue
        ests.append(est if math.isfinite(est) else None)
    return ests, invalid


def _classify_sequence(errs: Sequence[float], tol: float) -> str:
    """How a sequence of |FD − target| errors behaves as h shrinks.

    ``converged``  already at or below tolerance
    ``falling``    still decreasing meaningfully — consistent with truncation
    ``roundoff``   small and wobbling, i.e. the float noise floor was reached
    ``plateau``    stuck well above tolerance: the signature of a wrong candidate
    """
    errs = [e for e in errs if e is not None]
    if not errs:
        return "none"
    if min(errs) <= tol:
        return "converged"
    if errs[-1] < errs[0] / 2.0:
        return "falling"
    if max(errs) < tol * 1000.0:
        return "roundoff"
    return "plateau"


def _floor_verdict(errs: Sequence[float], noise_floor: float, tol: float) -> str:
    """Re-judge a ``roundoff``/``plateau`` sequence against what the quadrature explains.

    ``plateau``     a flat error above the noise floor: the signature of a wrong candidate
    ``roundoff``    at the noise floor and within tolerance
    ``unresolved``  explained only by a noise floor ABOVE the tolerance: this law cannot
                    separate the candidate from one wrong by that much, so it is no pass
    """
    worst = max(e for e in errs if e is not None)
    if worst > noise_floor:
        return "plateau"
    if worst <= tol:
        return "roundoff"
    return "unresolved"


#: :func:`_classify_sequence` tells a FALLING error from a plateau by comparing the
#: error at the first (largest) step with the error at the last: it needs two steps.
MIN_CLASSIFIABLE_STEPS = 2


def _require_classifiable_steps(steps: Sequence[float]) -> None:
    """Refuse a step sequence too short for :func:`_classify_sequence`. With one step a correct candidate's O(h²) truncation error cannot fall, so it
    reads as a plateau: a false refutation."""
    if len(tuple(steps)) < MIN_CLASSIFIABLE_STEPS:
        raise ValueError(
            f"steps={tuple(steps)!r}: at least {MIN_CLASSIFIABLE_STEPS} step sizes are "
            f"needed. The finite-difference error is classified by whether it falls from "
            f"the largest step to the smallest; with fewer, a correct candidate's "
            f"truncation error reads as a plateau and refutes it falsely")


def verify_candidate_continuous(
    spec: ProblemSpec,
    candidate: IRNode,
    *,
    laws: Sequence[ContinuousLaw] = (),
    steps: Sequence[float] = _STEPS,
    tol: float = 1e-6,
    quad_tol: float = 1e-8,
    nodes: int = 24,
    refine_nodes: int = 40,
    params: Optional[Dict[str, float]] = None,
    nuisances: Optional[Dict[str, Callable]] = None,
) -> ContinuousResult:
    """Try to refute ``candidate`` as the EIF of ``spec`` on a continuous model.

    The identity under test is the inner-product form

        d/dt Ψ(P_t)|₀ = ∫ φ·s dP   for every model-valid score s,

    together with ``∫ φ dP = 0``. Both sides are computed by the same quadrature
    rule, and the rule itself is validated first: the base law's mass must be 1
    and Ψ must agree between two node counts. If the integration cannot be shown
    to have converged, the result is ``UNSTABLE`` — never ``PASS``.
    """
    try:
        psi = psi_evaluator_continuous(spec)
    except ContinuousVerifierError as exc:
        return ContinuousResult(status="UNSUPPORTED", reason=str(exc))

    laws = list(laws) or default_continuous_laws(spec, nodes=nodes)
    result = ContinuousResult(
        status="PASS",
        paths=tuple(PATHS),
        laws=tuple(law.label for law in laws),
        step_sizes=tuple(f"{h:g}" for h in steps),
        quadrature_nodes=(nodes, refine_nodes),
    )

    total_directions = 0
    any_valid = False
    n_laws_used = 0
    classifications: List[str] = []

    for law in laws:
        # --- 1. Is the quadrature rule itself trustworthy here? -------------
        mass_err = abs(law.mass - 1.0)
        result.max_mass_error = max(result.max_mass_error, mass_err)
        if mass_err > quad_tol * 1e3:
            result.status = "UNSTABLE"
            result.failures.append(
                f"law {law.label!r}: quadrature mass {law.mass!r} differs from 1 "
                f"by {mass_err:.3e}; the rule does not resolve this density"
            )
            continue

        try:
            psi0 = psi(law)
            refined = _refine(spec, law, refine_nodes)
            drift = abs(psi(refined) - psi0) / max(1.0, abs(psi0))
        except LawOutsideDomain as exc:
            # Not a counterexample and not a verifier fault: Ψ is undefined
            # here, so the law is skipped and the run says so. If every law
            # is skipped, the run ends as NUMERICAL_ERROR rather than a PASS that
            # tested nothing.
            result.warnings.append(f"law {law.label!r} skipped: {exc}")
            continue
        except ContinuousVerifierError as exc:
            result.status = "NUMERICAL_ERROR"
            result.failures.append(f"law {law.label!r}: {exc}")
            continue
        except (FloatingPointError, OverflowError, ValueError) as exc:
            result.status = "NUMERICAL_ERROR"
            result.failures.append(f"law {law.label!r}: {type(exc).__name__}: {exc}")
            continue
        n_laws_used += 1

        # Where the estimand's integrand jumps at a point that depends on Ψ(P)
        # itself, the rule everything below is evaluated on is rebuilt with a
        # panel break there. The break location comes from the estimand and
        # the independently computed Ψ(P), never from the candidate.
        pbreaks = parameter_breaks(spec, psi0)
        if pbreaks:
            try:
                law = law.requadrature(pbreaks)
            except ContinuousVerifierError as exc:
                result.status = "NUMERICAL_ERROR"
                result.failures.append(f"law {law.label!r}: {exc}")
                continue

        # The scalar denoting Ψ(P) inside the candidate is law-dependent and
        # is resolved at the BASE law: φ is the influence function at P.
        params_law = dict(params or {})
        params_law.setdefault(spec.estimand.parameter_name, psi0)

        result.max_quadrature_drift = max(result.max_quadrature_drift, drift)
        if drift > quad_tol * 1e4:
            result.status = "UNSTABLE"
            result.failures.append(
                f"law {law.label!r}: Ψ moved by {drift:.3e} between {nodes} and "
                f"{refine_nodes} nodes; quadrature has not converged, so no "
                f"comparison at tolerance {tol:g} would be meaningful"
            )
            continue

        # --- 2. The candidate must be mean-zero ----------------------------
        try:
            phi = eval_ir_continuous(candidate, law, params=params_law,
                                     nuisances=nuisances)
        except ContinuousVerifierError as exc:
            return ContinuousResult(status="UNSUPPORTED", reason=str(exc))
        if not np.all(np.isfinite(phi)):
            result.status = "NUMERICAL_ERROR"
            result.failures.append(f"law {law.label!r}: φ is not finite at every node")
            continue

        mz = abs(law.expect(phi))
        result.max_mean_zero_error = max(result.max_mean_zero_error, mz)
        records: List[tuple] = []  # (name, path_name, ests, target), judged below

        # --- 3. The von Mises identity, in inner-product form --------------
        try:
            score_fns = _score_functions(spec, law.coords)
        except ContinuousVerifierError as exc:
            return ContinuousResult(status="UNSUPPORTED", reason=str(exc))
        for name, fn in score_fns:
            raw_s = fn(law.points)
            mean_s = law.expect(raw_s)
            s = raw_s - mean_s

            def s_fn(pts: np.ndarray, _f=fn, _m=mean_s) -> np.ndarray:
                return _f(pts) - _m

            target = law.expect(phi * s)
            for path_name, path in PATHS.items():
                total_directions += 1
                ests, invalid = _fd_sequence(
                    psi,
                    lambda h, _p=path, _s=s, _l=law, _sf=s_fn: _p(_l, _s, h, s_fn=_sf),
                    psi0, steps,
                )
                result.n_invalid_paths += invalid
                records.append((name, path_name, ests, target))

        # The tolerance is relative to the size of the target derivative on this law
        # (taken from the finite differences of Ψ, never from the candidate): an
        # absolute tolerance accepts a candidate that is wrong by less than it, e.g. the
        # zero function for a target stated in small units. It is never
        # looser than ``tol``.
        scale = max((abs(e) for _n, _p, ests, _t in records for e in ests
                     if e is not None), default=0.0)
        tol_law = tol * (min(1.0, scale) if scale > 0 else 1e-9)
        # What the quadrature itself can explain: its measured drift between the two
        # rules, amplified by the finite difference, plus the float noise floor. A flat
        # error above it is a plateau, i.e. a wrong candidate, not round-off (the
        # shift and dose layers' rule).
        noise_floor = 10.0 * max(drift * max(1.0, abs(psi0)), 1e-13 * max(1.0, abs(psi0))
                                 ) / min(steps)
        if mz > max(tol_law, 1e-12):
            result.status = "FAIL"
            result.failures.append(
                f"law {law.label!r}: E_P[φ] = {mz:.3e} ≠ 0"
            )
        for name, path_name, ests, target in records:
            errs = [abs(e - target) for e in ests if e is not None]
            if not errs:
                continue
            any_valid = True
            rel = min(errs) / max(1.0, abs(target))
            result.max_derivative_error = max(result.max_derivative_error, min(errs))
            result.max_relative_error = max(result.max_relative_error, rel)
            verdict = _classify_sequence(errs, tol_law)
            if verdict in ("roundoff", "plateau"):
                verdict = _floor_verdict(errs, noise_floor, tol_law)
            classifications.append(verdict)
            if verdict == "plateau":
                result.status = "FAIL"
                result.failures.append(
                    f"law {law.label!r}, score {name!r}, path {path_name!r}: "
                    f"dΨ/dt = {ests[-1]:.8g} but ∫φ·s dP = {target:.8g}; "
                    f"error {errs[-1]:.3e} does not shrink with the step size"
                )
            elif verdict == "roundoff":
                result.roundoff_limited = True

    result.n_directions = total_directions

    if result.status == "PASS" and n_laws_used == 0:
        result.status = "NUMERICAL_ERROR"
        result.reason = (
            "Ψ is undefined at every reference law tried, so the candidate was "
            "never tested; the laws lie outside the estimand's domain"
        )
    if result.status == "PASS":
        if not any_valid:
            result.status = "INVALID_PATH"
            result.reason = (
                "no admissible perturbation existed at any step size on any "
                "reference law; nothing was actually tested"
            )
        elif "falling" in classifications and "converged" not in classifications:
            result.status = "UNSTABLE"
            result.reason = (
                "finite-difference errors were still decreasing at the smallest "
                "step size and never reached tolerance, so the limit was not "
                "established"
            )
        elif "unresolved" in classifications:
            result.status = "UNSTABLE"
            result.reason = (
                "on at least one law the quadrature's own noise exceeds the "
                "tolerance, so the check cannot separate this candidate from a "
                "wrong one; it is not counted as a pass"
            )
        elif result.roundoff_limited:
            result.warnings.append(
                "some directions were limited by floating-point round-off "
                "rather than by the candidate; their errors are at the noise "
                "floor, not exactly zero"
            )

    result.converged = result.status == "PASS"
    return result


def _refine(spec: ProblemSpec, law: ContinuousLaw, nodes: int) -> ContinuousLaw:
    """The same law on a finer rule, for the quadrature-convergence check.

    Rebuilt from the law's OWN density on its own box and breaks rather than
    interpolated, so the finer rule is independent of the coarse
    one. Only a law that carries no density falls back to the reference
    library, matched by label.
    """
    if law.density is not None and law.box:
        return build_law(law.coords, law.box, law.density, nodes=nodes,
                         label=law.label, breaks=law.breaks)
    for candidate in default_continuous_laws(spec, nodes=nodes):
        if candidate.label == law.label:
            return candidate
    raise ContinuousVerifierError(
        f"cannot refine law {law.label!r}: it is not one of the reference laws, "
        f"so quadrature convergence cannot be established"
    )
