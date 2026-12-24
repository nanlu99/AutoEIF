"""Independent numerical falsification of the fixed-reference selected mean.

``Ψ(P) = ∫ E_P[Y | R = 1, X = x] p_0(x) dμ(x)`` with ``G_0`` FIXED and KNOWN. For a
Lebesgue reference measure the covariate is continuous and the indicator
binary, which neither existing layer can carry: the discrete layer has no
Lebesgue density, and the continuous layer's laws are continuous in every
coordinate. This module builds MIXED laws -- Gauss–Legendre nodes in ``X`` and
``Y``, the exact values ``R ∈ {0, 1}`` -- and evaluates everything from the
quadrature weights, so a perturbation path is still a reweighting and the
nuisances move with it:

* ``y(x_i) = Σ_{cell(x_i), R=1} w·Y / Σ_{cell(x_i), R=1} w``;
* ``f_{X,R}(x_i, 1) = Σ_{cell(x_i), R=1} w / ω_i`` with ``ω_i`` the Gauss weight
  of node ``x_i`` -- a density in ``x``, the selected mass left
  unrenormalised, as the certificate states;
* ``Ψ = Σ_i ω_i p_0(x_i) y(x_i)``.

Nothing here reads the derivation. The candidate is the IR the derivation
returned, evaluated generically.

WHICH ``G_0``. When the specification declares none -- the specification states
that ``G_0`` is fixed and known but not what it is -- the candidate claims to be the
influence function for EVERY fixed, dominated ``G_0``, so the identity is
tested for each member of a stated family of reference densities, exactly as
it is tested for several laws ``P``. The family is reported; no member is
presented as the specification's ``G_0``. Each member depends on the covariate's box
only, never on ``P``, so it does not move along a path.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .ir import IRNode
from .numeric_continuous import (
    _STEPS,
    ContinuousLaw,
    ContinuousResult,
    ContinuousVerifierError,
    LawOutsideDomain,
    _classify_sequence,
    _fd_sequence,
    _leggauss,
    affine_path,
    eval_ir_continuous,
    exp_tilt_path,
)
from .spec import ProblemSpec

BOX = (-1.0, 1.0)

#: Reference densities on BOX used when G_0 is not declared: (label, density).
REFERENCE_FAMILY: Tuple[Tuple[str, Callable[[np.ndarray], np.ndarray]], ...] = (
    ("uniform", lambda x: np.full(np.shape(x), 0.5)),
    ("tilted", lambda x: 0.5 * (1.0 - 0.4 * np.asarray(x))),
)


def _gl(nodes: int, lo: float, hi: float):
    x, w = _leggauss(nodes)
    return 0.5 * (hi - lo) * x + 0.5 * (hi + lo), 0.5 * (hi - lo) * w


class MixedLaw:
    """A law on (X, R, Y), X and Y continuous on BOX, R ∈ {0, 1}, as a rule."""

    def __init__(self, coords: Tuple[str, str, str], p_x, e_x, a_xr, *,
                 nodes: int = 32, label: str = ""):
        cov, ind, out = coords
        xs, wx = _gl(nodes, *BOX)
        ys, wy = _gl(nodes, *BOX)
        pts, ws, cells = [], [], []
        for i, (x, wxi) in enumerate(zip(xs, wx)):
            for r in (0, 1):
                pr = e_x(x) if r == 1 else 1.0 - e_x(x)
                a = a_xr(x, r)
                for y, wyj in zip(ys, wy):
                    pts.append((x, float(r), y))
                    # q(y | x, r) = (1 + a·y)/2 on [-1, 1]: a density for |a| < 1.
                    ws.append(wxi * wyj * p_x(x) * pr * 0.5 * (1.0 + a * y))
                    cells.append(i)
        self.cov, self.ind, self.out = cov, ind, out
        self.x_nodes, self.x_weights = xs, wx
        self.cells = np.asarray(cells)
        self.law = ContinuousLaw(coords=(cov, ind, out), points=np.asarray(pts),
                                 weights=np.asarray(ws), label=label, nodes=nodes)

    def selected(self, law: ContinuousLaw):
        """``(m1, num)`` per x-node: selected mass and Σ w·Y over that cell."""
        r = law.col(self.ind)
        y = law.col(self.out)
        sel = (np.abs(r - 1.0) < 1e-12)
        m1 = np.bincount(self.cells, weights=law.weights * sel, minlength=len(self.x_nodes))
        num = np.bincount(self.cells, weights=law.weights * sel * y,
                          minlength=len(self.x_nodes))
        return m1, num

    def mass(self, law: ContinuousLaw, rval: float):
        r = law.col(self.ind)
        m = (np.abs(r - rval) < 1e-12)
        return np.bincount(self.cells, weights=law.weights * m, minlength=len(self.x_nodes))

    def regression(self, law: ContinuousLaw) -> np.ndarray:
        m1, num = self.selected(law)
        if np.any(m1 <= 0):
            raise LawOutsideDomain(
                f"a covariate node has no selected mass under law {law.label!r}; "
                f"E[Y | R = 1, X] is not identified there")
        return num / m1

    def psi(self, law: ContinuousLaw, g0) -> float:
        return float(np.dot(self.x_weights, g0(self.x_nodes) * self.regression(law)))


def default_mixed_laws(spec: ProblemSpec, nodes: int = 32) -> List[MixedLaw]:
    p = spec.estimand.params
    coords = (p["covariate"], p["indicator"], p["outcome"])
    return [
        MixedLaw(coords, lambda x: 0.5 * (1.0 + 0.5 * x),
                 lambda x: 0.3 + 0.2 * (1.0 + x),
                 lambda x, r: 0.6 * np.tanh(x) + 0.2 * r - 0.1,
                 nodes=nodes, label="tilted-x/linear-propensity"),
        MixedLaw(coords, lambda x: (1.0 - 0.6 * x * x) / 1.6,
                 lambda x: 0.5 + 0.3 * np.sin(2.0 * x) / 1.0,
                 lambda x, r: 0.5 * x * x - 0.3 * r * x,
                 nodes=nodes, label="curved-x/oscillating-propensity"),
    ]


def _scores(m: MixedLaw):
    c, r_, o = m.cov, m.ind, m.out

    def col(law, name):
        return law.col(name)
    return (
        ("Y", lambda law: col(law, o)),
        ("X", lambda law: col(law, c)),
        ("R·Y", lambda law: col(law, r_) * col(law, o)),
        ("X²(1−R)", lambda law: col(law, c) ** 2 * (1.0 - col(law, r_))),
        ("sin(πX)·Y", lambda law: np.sin(np.pi * col(law, c)) * col(law, o)),
    )


def verify_fixed_reference_continuous(
    spec: ProblemSpec,
    candidate: IRNode,
    *,
    laws: Optional[Sequence[MixedLaw]] = None,
    references: Optional[Sequence[Tuple[str, Callable]]] = None,
    steps: Sequence[float] = _STEPS,
    tol: float = 1e-6,
) -> ContinuousResult:
    """Try to refute ``candidate`` for the fixed-reference mean on mixed laws."""
    p = spec.estimand.params
    if spec.estimand.kind != "fixed_reference_selected_mean":
        return ContinuousResult(status="UNSUPPORTED", reason="not the fixed-reference mean")
    if p["reference_measure"] != "lebesgue":
        return ContinuousResult(
            status="UNSUPPORTED",
            reason="the reference measure is counting; the exact discrete layer applies")
    laws = list(laws or default_mixed_laws(spec))
    refs = list(references or REFERENCE_FAMILY)
    res = ContinuousResult(status="PASS", paths=("affine", "exp_tilt"),
                           laws=tuple(m.law.label for m in laws),
                           step_sizes=tuple(f"{h:g}" for h in steps),
                           quadrature_nodes=tuple(len(m.x_nodes) for m in laws))
    res.warnings.append(
        "G_0 is not declared, so the identity was tested for each reference "
        "density in the stated family " + str([name for name, _ in refs])
        + " -- the candidate claims to be the influence function for every "
        "fixed, dominated G_0; no member is presented as the specification's G_0")
    classes = []
    for m in laws:
        base = m.law
        mass_err = abs(base.mass - 1.0)
        res.max_mass_error = max(res.max_mass_error, mass_err)
        if mass_err > 1e-10:
            res.status = "NUMERICAL_ERROR"
            res.failures.append(f"law {base.label!r}: mass {base.mass!r}")
            continue
        try:
            y_base = m.regression(base)
        except LawOutsideDomain as exc:
            res.warnings.append(f"law {base.label!r} skipped: {exc}")
            continue
        f1_base = m.mass(base, 1.0) / m.x_weights
        f0_base = m.mass(base, 0.0) / m.x_weights
        node_of = {float(x): i for i, x in enumerate(m.x_nodes)}

        def _idx(xarr, _n=node_of):
            return np.array([_n[float(x)] for x in xarr])

        def _selected(law: object, a: Sequence[np.ndarray],
                      _f1: np.ndarray = f1_base, _f0: np.ndarray = f0_base) -> np.ndarray:
            return np.where(np.abs(a[1] - 1.0) < 1e-12, _f1[_idx(a[0])], _f0[_idx(a[0])])

        for ref_name, g0 in refs:
            nuis: Dict[str, Callable] = {
                p["reference_density"]: lambda law, a, _g=g0: _g(a[0]),
                p["regression"]: lambda law, a, _y=y_base: _y[_idx(a[0])],
                p["selected_density"]: _selected,
            }
            try:
                phi = eval_ir_continuous(candidate, base, nuisances=nuis)
            except ContinuousVerifierError as exc:
                return ContinuousResult(status="UNSUPPORTED", reason=str(exc))
            if not np.all(np.isfinite(phi)):
                res.status = "NUMERICAL_ERROR"
                res.failures.append(f"{base.label}/{ref_name}: φ not finite")
                continue
            mz = abs(base.expect(phi))
            res.max_mean_zero_error = max(res.max_mean_zero_error, mz)
            psi0 = m.psi(base, g0)

            def psi_of(law, _m=m, _g=g0):
                return _m.psi(law, _g)

            records = []
            for s_name, s_fn in _scores(m):
                raw = s_fn(base)
                s = raw - base.expect(raw)
                target = base.expect(phi * s)
                for path_name, path in (("affine", affine_path), ("exp_tilt", exp_tilt_path)):
                    res.n_directions += 1
                    ests, invalid = _fd_sequence(
                        psi_of, lambda h, _p=path, _s=s, _l=base: _p(_l, _s, h), psi0, steps)
                    res.n_invalid_paths += invalid
                    records.append((s_name, path_name, ests, target))
            # Scale-aware tolerance (candidate independent: from the finite differences
            # of Ψ), never looser than ``tol``; and a flat error is round-off only when
            # it is below the float noise floor of the finite difference (a flat error
            # under 1000*tol is not treated as round-off: a 1.001-scaled candidate
            # must fail).
            scale = max((abs(e) for _a, _b, ests, _t in records for e in ests
                         if e is not None), default=0.0)
            tol_dir = tol * (min(1.0, scale) if scale > 0 else 1e-9)
            noise_floor = 10.0 * 1e-13 * max(1.0, abs(psi0)) / min(steps)
            if mz > max(tol_dir, 1e-12):
                res.status = "FAIL"
                res.failures.append(f"{base.label}/{ref_name}: E_P[phi] = {mz:.3e}")
                continue
            for s_name, path_name, ests, target in records:
                errs = [abs(e - target) for e in ests if e is not None]
                if not errs:
                    continue
                res.max_derivative_error = max(res.max_derivative_error, min(errs))
                res.max_relative_error = max(res.max_relative_error,
                                             min(errs) / max(1.0, abs(target)))
                verdict = _classify_sequence(errs, tol_dir)
                if verdict in ("roundoff", "plateau"):
                    verdict = "roundoff" if max(errs) <= noise_floor else "plateau"
                classes.append(verdict)
                if verdict == "plateau":
                    res.status = "FAIL"
                    res.failures.append(
                        f"{base.label}/{ref_name}, score {s_name}, {path_name}: "
                        f"d/dt Ψ = {ests[-1]!r} vs E[φ s] = {target!r}")
    if res.status == "PASS" and res.n_directions == 0:
        res.status = "NUMERICAL_ERROR"
        res.reason = "no law and no direction was tested"
    # PASS only when every tested direction CONVERGED: a direction still falling (or
    # stuck at round-off) at the smallest step has not established the limit.
    if res.status == "PASS" and any(c != "converged" for c in classes):
        res.status = "UNSTABLE"
        res.reason = ("finite-difference errors had not reached tolerance in some "
                      "direction at the smallest step, so the limit was not established")
    res.converged = all(c == "converged" for c in classes) if classes else False
    return res
