"""Finite-support laws and an independent numeric EIF oracle.

This module is the *independent* numeric oracle of the reference solutions. It never
imports ``autoeif`` and never reads a generated answer. For a law ``P`` with
finite support it computes the efficient influence function of a functional
``Psi`` from the functional's own definition:

1. ``gateaux_if``: the point-mass (Gateaux) derivative
   ``phi_NP(o) = d/de Psi((1-e)P + e delta_o)`` at ``e = 0`` by a central
   difference. On a finite support every contamination path stays inside the
   nonparametric model, so ``phi_NP`` is the nonparametric EIF of ``Psi`` (or of
   whatever smooth extension of ``Psi`` the case module supplies).
2. ``project_*``: for a restricted model (known mechanism, conditional
   independence, score span) the EIF is the L2(P) projection of any gradient
   onto the model's tangent space. The helpers implement the projections the
   corpus needs, each documented with the tangent space it projects onto.

Floats are used throughout (central difference with step 1e-6 on smooth
rational functionals; the agreement tolerance used by callers is 1e-6, several
orders above the discretisation and rounding error).

A finite law is a member of a case's statistical model only when the model
admits finite-support laws (and the law satisfies the model's restrictions,
which the case's law generator enforces). Each case module states this
explicitly (``NumericOracle.in_model``); continuous models never treat a finite
law as in-model.
"""
from __future__ import annotations

import itertools
import random
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

Point = Tuple  # a support point, ordered as FiniteLaw.coords

__all__ = ["FiniteLaw", "random_law", "gateaux_if", "project_factors",
           "project_span", "conditional_mean_fn"]


class FiniteLaw:
    """A probability mass function on a finite set of points.

    ``coords`` names the coordinates; ``pmf`` maps tuples (ordered as
    ``coords``) to probabilities summing to one.
    """

    def __init__(self, coords: Sequence[str], pmf: Mapping[Point, float]):
        self.coords = tuple(coords)
        self.pmf = {tuple(k): float(v) for k, v in pmf.items() if v != 0}
        self._idx = {c: i for i, c in enumerate(self.coords)}
        tot = sum(self.pmf.values())
        if abs(tot - 1.0) > 1e-9:
            raise ValueError(f"pmf sums to {tot}")

    # ----------------------------------------------------------- basics
    def support(self) -> List[Point]:
        return list(self.pmf)

    def as_dict(self, pt: Point) -> Dict[str, object]:
        return dict(zip(self.coords, pt))

    def values(self, coord: str) -> List:
        i = self._idx[coord]
        return sorted({pt[i] for pt in self.pmf})

    def prob(self, **fixed) -> float:
        idx = [(self._idx[k], v) for k, v in fixed.items()]
        return sum(p for pt, p in self.pmf.items() if all(pt[i] == v for i, v in idx))

    def E(self, f: Callable[[Dict], float]) -> float:
        return sum(p * f(self.as_dict(pt)) for pt, p in self.pmf.items())

    def cond_E(self, f: Callable[[Dict], float], **given) -> float:
        """E[f(O) | coords == given]; raises ZeroDivisionError on a null event."""
        idx = [(self._idx[k], v) for k, v in given.items()]
        num = den = 0.0
        for pt, p in self.pmf.items():
            if all(pt[i] == v for i, v in idx):
                num += p * f(self.as_dict(pt))
                den += p
        if den == 0:
            raise ZeroDivisionError(f"null conditioning event {given}")
        return num / den

    def contaminate(self, eps: float, pt: Point) -> "FiniteLaw":
        new = {k: (1 - eps) * v for k, v in self.pmf.items()}
        new[tuple(pt)] = new.get(tuple(pt), 0.0) + eps
        return FiniteLaw(self.coords, new)

    def tilt(self, eps: float, score: Mapping[Point, float]) -> "FiniteLaw":
        """The path p_e = p (1 + e s) for a bounded mean-zero score s."""
        return FiniteLaw(self.coords,
                         {k: v * (1 + eps * score.get(k, 0.0)) for k, v in self.pmf.items()})


def random_law(coords: Sequence[str], supports: Mapping[str, Sequence],
               seed: int, *, factor: Optional[Callable[[Dict], float]] = None,
               exclude: Optional[Callable[[Dict], bool]] = None) -> FiniteLaw:
    """A random strictly positive law on the product of ``supports``.

    ``factor(o)`` (optional) returns an unnormalised weight for point ``o``
    (used to build laws with a prescribed factorisation); otherwise weights are
    i.i.d. uniform on [1, 3]. ``exclude(o)`` drops points (e.g. ``Y != 0`` when
    ``R = 0`` for a missing-outcome coordinate).
    """
    rng = random.Random(seed)
    pts = list(itertools.product(*(supports[c] for c in coords)))
    w = {}
    for pt in pts:
        o = dict(zip(coords, pt))
        if exclude is not None and exclude(o):
            continue
        w[pt] = factor(o) if factor is not None else rng.uniform(1.0, 3.0)
    tot = sum(w.values())
    return FiniteLaw(coords, {k: v / tot for k, v in w.items()})


def gateaux_if(psi: Callable[[FiniteLaw], float], law: FiniteLaw,
               h: float = 1e-6) -> Dict[Point, float]:
    """phi(o) = d/de psi((1-e)P + e delta_o) at e=0, for every support point."""
    out = {}
    for pt in law.support():
        up = psi(law.contaminate(h, pt))
        dn = psi(law.contaminate(-h, pt))
        out[pt] = (up - dn) / (2 * h)
    return out


def conditional_mean_fn(law: FiniteLaw, g: Mapping[Point, float],
                        given: Sequence[str]) -> Dict[Point, float]:
    """The function o -> E[g(O) | O_given = o_given], tabulated on the support."""
    idx = [law.coords.index(c) for c in given]
    num: Dict[Tuple, float] = {}
    den: Dict[Tuple, float] = {}
    for pt, p in law.pmf.items():
        key = tuple(pt[i] for i in idx)
        num[key] = num.get(key, 0.0) + p * g[pt]
        den[key] = den.get(key, 0.0) + p
    return {pt: num[tuple(pt[i] for i in idx)] / den[tuple(pt[i] for i in idx)]
            for pt in law.pmf}


def project_factors(law: FiniteLaw, g: Mapping[Point, float],
                    factors: Iterable[Tuple[Sequence[str], Sequence[str]]]) -> Dict[Point, float]:
    """Projection of g onto the sum of factor tangent spaces.

    Each factor ``(child, parents)`` contributes the tangent space
    ``{f(child, parents) : E[f | parents] = 0}``; the projection of ``g`` onto it
    is ``E[g | child, parents] - E[g | parents]``. When the law satisfies the
    factorisation's conditional independences these subspaces are mutually
    orthogonal and the sum of the component projections is the projection onto
    their direct sum (the tangent space of a model whose listed factors are
    free and whose omitted factors are known).
    """
    out = {pt: 0.0 for pt in law.pmf}
    for child, parents in factors:
        a = conditional_mean_fn(law, g, list(child) + list(parents))
        b = conditional_mean_fn(law, g, list(parents)) if parents else None
        mean = sum(law.pmf[pt] * g[pt] for pt in law.pmf)
        for pt in law.pmf:
            out[pt] += a[pt] - (b[pt] if b is not None else mean)
    return out


def project_span(law: FiniteLaw, g: Mapping[Point, float],
                 basis: Sequence[Mapping[Point, float]]) -> Dict[Point, float]:
    """L2(P) projection of g onto span(basis) (basis of mean-zero functions).

    Solves the normal equations by Gaussian elimination (small dimension)."""
    k = len(basis)
    G = [[sum(law.pmf[pt] * basis[i][pt] * basis[j][pt] for pt in law.pmf)
          for j in range(k)] for i in range(k)]
    b = [sum(law.pmf[pt] * basis[i][pt] * g[pt] for pt in law.pmf) for i in range(k)]
    # Gaussian elimination
    M = [row[:] + [b[i]] for i, row in enumerate(G)]
    for c in range(k):
        piv = max(range(c, k), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        for r in range(k):
            if r != c and M[c][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    coef = [M[i][k] / M[i][i] for i in range(k)]
    return {pt: sum(coef[i] * basis[i][pt] for i in range(k)) for pt in law.pmf}
