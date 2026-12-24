"""A09 — the τ-quantile, on the TYPED surface.

Input handed to AutoEIF: ``examples/specs/quantile_estimating_equation.json``,
unmodified — the 1/3-quantile as the root of ``E_P[1{Y ≤ q} − 1/3] = 0``. The
typed layer has a quantile (``estimating_equation``), the IR a density node
(``Density``) and the implicit derivation an implicit-parameter construct.

The numerical layer uses CONTINUOUS laws. A finitely supported law has no
density, and the influence function divides by one: discretising the law would
test a different functional, one that is not pathwise differentiable at all.
The laws below have closed-form quantile and density, and the comparison is in
floating point against the tolerance the row states.
"""
from __future__ import annotations

import math

import sympy as sp

from ..harness.case import ContinuousNumericPlan, SymbolicPlan, case
from ..references import A_classical as ref

TAU = sp.Rational(1, 3)
TAU_F = float(TAU)


class _Law:
    """A scipy frozen distribution with a label (the harness reports it)."""

    def __init__(self, dist, label):
        self.dist, self.label = dist, label

    def pdf(self, y):
        return float(self.dist.pdf(y))

    def cdf(self, y):
        return float(self.dist.cdf(y))

    def ppf(self, u):
        return float(self.dist.ppf(u))

    def support(self):
        return tuple(float(v) for v in self.dist.support())


def _laws():
    from scipy import stats

    return [
        _Law(stats.uniform(loc=-1.0, scale=2.0), "uniform(-1,1)"),
        _Law(stats.norm(loc=0.0, scale=1.0), "normal(0,1)"),
        _Law(stats.logistic(loc=0.5, scale=0.7), "logistic(0.5,0.7)"),
        _Law(stats.gamma(a=3.0), "gamma(3)"),
    ]


def _q(law):
    return law.ppf(TAU_F)


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.QUANTILE.subs(ref.tau, TAU),
        notation_map={
            "Heaviside(-Y_star + q, 1)": ref.IND_Yle,   # 1{Y ≤ q}, closed
            "f_Y(q)": ref.f_at_q,                       # density at the quantile
        },
        alphabet=[ref.IND_Yle, ref.f_at_q],
    )


def _numeric() -> ContinuousNumericPlan:
    def psi(law):
        return _q(law)

    def phi_ref(law, y):
        """The published formula, -(1{Y ≤ q} - τ)/f(q), at this law."""
        q = _q(law)
        return -((1.0 if y <= q else 0.0) - TAU_F) / law.pdf(q)

    def atom_values(law, y):
        q = _q(law)
        return {"Y_star": y, "q": q, "f_Y(q)": law.pdf(q),
                "Heaviside(-Y_star + q, 1)": 1.0 if y <= q else 0.0}

    return ContinuousNumericPlan(laws=_laws(), psi=psi, phi_ref=phi_ref,
                                 atom_values=atom_values, tilt=math.tanh)


CASE = case(
    benchmark_id="A09_quantile",
    surface="typed_spec",
    spec_path="examples/specs/quantile_estimating_equation.json",
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
