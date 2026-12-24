"""Differentiate integral functionals of a density along dominated paths.

For a continuous coordinate ``V`` in the model of absolutely continuous laws,
the admissible one-dimensional submodels are dominated perturbations of the
density, for example

    f_t(v) = f(v) · (1 + t·s(v)),   s bounded,   E_F[s(V)] = 0,

which stay nonnegative for ``|t| < 1/sup|s|``, integrate to one, and remain
absolutely continuous. For a target ``ψ(F) = ∫ G(f(v), v) dv`` -- the
Bickel–Ritov class of integral functionals of a density, e.g. ``∫ f²`` --

    d/dt ψ(F_t)|_{t=0} = ∫ ∂_p G(f(v), v) · f(v) s(v) dv = E_F[ h(V) s(V) ],
    h(v) = ∂_p G(f(v), v),

and, because the tangent space of this model is all of ``L²_0(F)``, the
efficient influence function is the centred representer

    φ(v) = h(v) − E_F[h(V)].

For ``G = p²`` this is ``φ = 2[f(v) − ψ(F)]`` (Luedtke, Carone and van der Laan
2015, p. 876).

The route is narrow: one Lebesgue integral over one continuous
coordinate whose only dependence on ``F`` is through that coordinate's density
evaluated at the integration point. Anything else is refused by name rather
than approximated. Its analytic premises are returned as OPEN typed
conditions, including ``E_F[h(V)²] < ∞``, which is what makes ``φ`` an element
of ``L²(F)``; square-integrability of the density alone does not imply it.
"""
from __future__ import annotations

from typing import List, Tuple

import sympy as sp

ORIGIN = "dominated_path_route"


class DominatedPathUnsupported(ValueError):
    """The target is outside the class this route differentiates."""


def _density_calls_at(expr: sp.Expr, v: sp.Symbol, heads: set) -> List[sp.Expr]:
    return [c for c in expr.atoms(sp.Function) if c.func in heads and c.args == (v,)]


def _class_of(lowered: sp.Expr) -> Tuple[sp.Symbol, sp.Expr, List[sp.Expr]]:
    """``(v, integrand, density calls at v)`` for ``∫ G(f(v), v) dv``, else refuse."""
    from .path_admissibility import _density_heads, _is_continuous_coordinate
    from .symbols import perturbed_atoms

    if not (isinstance(lowered, sp.Integral) and len(lowered.limits) == 1):
        raise DominatedPathUnsupported(
            "the dominated-path route handles a single Lebesgue integral "
            "psi = Integral(G(f(v), v), v); this target is not of that form")
    v, lo, hi = lowered.limits[0]
    if not (lo == -sp.oo and hi == sp.oo) or not _is_continuous_coordinate(v):
        raise DominatedPathUnsupported(
            f"the integration variable {v} is not a continuous coordinate "
            "integrated over the real line")
    heads = _density_heads()
    integrand = lowered.function
    calls = _density_calls_at(integrand, v, heads)
    if not calls:
        raise DominatedPathUnsupported("the integrand contains no density of the coordinate")
    p = sp.Dummy("p")
    rest = integrand.xreplace({c: p for c in calls})
    law_dependent = set(heads) | set(perturbed_atoms())
    leftovers = [c for c in rest.atoms(sp.Function) if c.func in law_dependent]
    if leftovers or rest.atoms(sp.Integral):
        raise DominatedPathUnsupported(
            "the integrand depends on the law through something other than the "
            f"density of {v} at the integration point: {leftovers or 'a nested integral'}")
    return v, integrand, calls


def derive_dominated(estimand):
    """EIF of ``ψ = ∫ G(f(v), v) dv`` along dominated paths ``f(1 + t s)``."""
    from . import provenance as _provenance
    from . import regularity as _regularity
    from ._pipeline.compiler import lower
    from ._pipeline.engine import OPEN_CONDITION, DerivationCondition
    from .density_binding import raw_binding_scope, raw_context
    from .result import EIFResult
    from .symbols import MARGINAL_DENSITY, Expectation, get_star

    expr = getattr(estimand, "expr", None)
    if expr is None:
        raise DominatedPathUnsupported("only explicit Estimand targets are supported")
    with raw_binding_scope():
        lowered = lower(expr)
        source_context = raw_context()
    v, integrand, calls = _class_of(lowered)
    f = MARGINAL_DENSITY[v]
    p = sp.Dummy("p", positive=True)
    G = integrand.xreplace({c: p for c in calls})
    h_of_p = sp.diff(G, p)
    h = h_of_p.xreplace({p: f(v)})
    star = get_star(v)
    coeff, core = h.as_coeff_Mul()
    phi = sp.expand(h.xreplace({v: star})) - coeff * Expectation(core)
    second_moment = sp.Integral(sp.expand(h ** 2) * f(v), (v, -sp.oo, sp.oo))
    conditions = (
        DerivationCondition(
            origin=ORIGIN, kind=OPEN_CONDITION,
            statement=("paths f_t = f(1 + t s) with s bounded and E_F[s] = 0; they "
                       "stay nonnegative for |t| < 1/sup|s|, integrate to one and "
                       "remain absolutely continuous, so they lie in the model"),
            target="dominated path"),
        DerivationCondition(
            origin=ORIGIN, kind=OPEN_CONDITION,
            statement=("psi is finite and differentiable under the integral sign "
                       "along these paths (for example, G(., v) is C^1 and "
                       "sup_{|t|<=t0} |dG/dp(f_t(v), v)| f(v)|s(v)| is integrable)"),
            target="differentiation under the integral", target_expression=lowered),
        DerivationCondition(
            origin=ORIGIN, kind=OPEN_CONDITION,
            statement=(f"phi is in L2(F): E_F[h(V)^2] = {second_moment} < oo; "
                       "square-integrability of the density alone does not imply it"),
            target="finite second moment of the influence function",
            target_expression=second_moment),
    )
    result = EIFResult(raw=phi, estimand=estimand, nuisances=[],
                       assumptions=tuple(c.tagged() for c in conditions),
                       regularity=_regularity.analyse(phi), lowered=lowered)
    result.conditions = conditions
    result.provenance = _provenance.analyse(lowered)
    # Retain K before centering: this is independently compiled from G, never
    # reconstructed from an override or from the displayed candidate.
    result.compiled_derivative = h.xreplace({v: star})
    result.density_bindings = {binding.name: binding
                               for _, binding in source_context.densities}
    from .density_functional import DensityFunctional, source_integrand
    from .ir import RawIntegral, UnsupportedConstruct, from_sympy

    try:
        source = from_sympy(lowered, raw_context=source_context)
        if not isinstance(source, RawIntegral):
            raise ValueError("the dominated source is not a typed integral")
        density_names = {head.__name__: v.name for head, binding in source_context.densities
                         if binding.coordinates == (v.name,)}
        result.density_functional = DensityFunctional(
            v.name, source, source_integrand(source, v.name),
            from_sympy(result.compiled_derivative, density_names=density_names),
            from_sympy(phi, density_names=density_names), sp.srepr(expr),
            tuple(sorted(result.density_bindings.values(), key=lambda b: b.name)))
    except (UnsupportedConstruct, ValueError) as exc:
        # Keep the symbolic scope (e.g. log-density functionals) that the bridge does not cover.
        # The bounded formal bridge refuses unsupported syntax explicitly.
        result.density_functional_reason = str(exc)
    result.path = "dominated"
    return result
