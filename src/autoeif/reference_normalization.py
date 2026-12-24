"""Semantic change of measure for a fixed reference density.

Recognise E_P[(p0(X)/p_P(X)) h_P(X)] independently of the shape of ``h``.
The symbolic cancellation is a CAS step, not checked by Lean; its
measure-theoretic premises remain explicit. This layer never manufactures a derivative or an EIF candidate.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable

import sympy as sp

from .density_binding import DensityBinding
from .dsl import RV, Expectation


class ReferenceNormalizationRefused(ValueError):
    """The expectation is not a bound fixed-reference change of measure."""


@dataclass(frozen=True)
class ReferenceNormalization:
    coordinate: str
    reference_head: str
    current_marginal_head: str
    reference_measure: str
    integrand: sp.Expr
    source_sha256: str
    density_binding_sha256: str
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "identity": "E_P[(p0(X)/p_P(X))*h_P(X)] = integral h_P dG0",
            "coordinate": self.coordinate,
            "reference_head": self.reference_head,
            "current_marginal_head": self.current_marginal_head,
            "reference_measure": self.reference_measure,
            "integrand_srepr": sp.srepr(self.integrand),
            "source_sha256": self.source_sha256,
            "density_binding_sha256": self.density_binding_sha256,
            "assumptions": list(self.assumptions),
            "status": "TRUSTED_SEMANTIC_NORMALIZATION_WITH_OPEN_ASSUMPTIONS",
        }


def normalize_fixed_reference_expectation(
    outer: Expectation, *, fixed_heads: Iterable[type],
    marginal_head: type | None, binding: DensityBinding | None = None,
) -> ReferenceNormalization:
    """Match by declared heads, coordinate, law role and denominator direction.

    ``fixed_heads`` must be the derivation's registered ``Fixed`` heads, never
    arbitrary functions with plausible names. ``marginal_head`` is the actual
    current-law marginal-density registry head. A captured binding, when
    available, is checked against the registered joint-density definition.
    """
    if (not isinstance(outer, Expectation) or outer.given or len(outer.over) != 1
            or not isinstance(outer.over[0], RV)):
        raise ReferenceNormalizationRefused("requires one unconditional current-law covariate expectation")
    x = outer.over[0].symbol()
    fixed = set(fixed_heads)
    if marginal_head is None or marginal_head in fixed:
        raise ReferenceNormalizationRefused("current marginal must move with P and differ from fixed G0")
    if not isinstance(outer.target, sp.Basic):
        raise ReferenceNormalizationRefused("expectation integrand is not symbolic")
    factors = sp.Mul.make_args(outer.target)
    refs = [f for f in factors if isinstance(f, sp.Function) and f.func in fixed]
    inverse = [f for f in factors if isinstance(f, sp.Pow) and f.exp == -1
               and isinstance(f.base, sp.Function) and f.base.func == marginal_head]
    if len(refs) != 1 or len(inverse) != 1:
        raise ReferenceNormalizationRefused("requires exactly one fixed density numerator and current marginal inverse")
    p0, pinv = refs[0], inverse[0]
    if p0.args != (x,) or pinv.base.args != (x,):
        raise ReferenceNormalizationRefused("reference and marginal densities must use the expectation coordinate")
    other = [f for f in factors if f is not p0 and f is not pinv]
    h = sp.Mul(*other)
    if h.has(p0.func, marginal_head) or h.free_symbols - {x}:
        raise ReferenceNormalizationRefused("integrand has another density factor or an unbound coordinate")
    measure = "Lebesgue" if outer.over[0].continuous else "counting"
    binding_sha = ""
    if binding is not None:
        from .symbols import JOINT_DENSITY, all_rvs

        registered = tuple(all_rvs())
        integrated = tuple(rv for rv in registered if rv != x)
        expected_definition = (sp.Integral(
            JOINT_DENSITY(*registered),
            *((rv, -sp.oo, sp.oo) for rv in integrated),
        ) if integrated else JOINT_DENSITY(*registered))
        if (binding.name != marginal_head.__name__ or binding.coordinates != (x.name,)
                or binding.reference_measure() != (measure,) or not binding.perturbed
                or binding.role != "rv_marginal_of_joint"
                or binding.base != JOINT_DENSITY.__name__
                or binding.integrated_out != tuple(rv.name for rv in integrated)
                or binding.definition_srepr != sp.srepr(expected_definition)):
            raise ReferenceNormalizationRefused("captured density is not the current-law marginal of this coordinate")
        binding_sha = binding.digest()
    assumptions = (
        f"G0 is fixed and has density {p0.func.__name__} with respect to {measure} on {x.name}",
        f"P_{x.name} has current-law density {marginal_head.__name__} with respect to the same {measure}",
        f"G0 is absolutely continuous with respect to P_{x.name}",
        f"{sp.sstr(h)} is integrable with respect to G0 and its weighted P-expectation is integrable",
    )
    source = {"target_srepr": sp.srepr(outer.target), "over": [x.name],
              "modality": ["continuous" if outer.over[0].continuous else "discrete"],
              "given": []}
    return ReferenceNormalization(
        coordinate=x.name, reference_head=p0.func.__name__,
        current_marginal_head=marginal_head.__name__, reference_measure=measure,
        integrand=h, source_sha256=hashlib.sha256(
            json.dumps(source, sort_keys=True).encode()).hexdigest(),
        density_binding_sha256=binding_sha, assumptions=assumptions,
    )
