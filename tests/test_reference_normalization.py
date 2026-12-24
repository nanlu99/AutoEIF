"""General fixed-reference change of measure and fail-closed shape controls."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest
import sympy as sp

from autoeif import RV, Density, E, Fixed, derive
from autoeif.dsl_report import _fresh_registry
from autoeif.provenance import fixed_atoms
from autoeif.reference_normalization import (
    ReferenceNormalizationRefused,
    normalize_fixed_reference_expectation,
)
from autoeif.symbols import MARGINAL_DENSITY


@pytest.mark.parametrize("case", ["B01_reference_population_mean",
                                     "B07_reference_population_mean_discrete"])
def test_actual_case_uses_bound_current_marginal(case):
    from importlib import import_module

    with _fresh_registry():
        bundle = import_module(f"benchmarks.literature_eif.specs.{case}").CASE.build()
        result = derive(bundle.estimand)
        outer = bundle.estimand.expr
        x = outer.over[0].symbol()
        marginal = MARGINAL_DENSITY[x]
        norm = normalize_fixed_reference_expectation(
            outer, fixed_heads=fixed_atoms(), marginal_head=marginal,
            binding=result.density_bindings[marginal.__name__])
        assert norm.coordinate == "X" and norm.reference_head == "p_0"
        assert norm.current_marginal_head == "f_X"
        assert norm.density_binding_sha256
        assert norm.reference_measure == ("Lebesgue" if case.startswith("B01") else "counting")
        assert len(norm.assumptions) == 4 and "absolutely continuous" in norm.assumptions[2]
        with pytest.raises(ReferenceNormalizationRefused):
            normalize_fixed_reference_expectation(
                outer, fixed_heads=fixed_atoms(), marginal_head=marginal,
                binding=replace(result.density_bindings[marginal.__name__],
                                definition_srepr="Integer(1)"))


@pytest.mark.parametrize("h,hx", [
    (lambda x: x ** 2 + 3, lambda z: z ** 2 + 3),
    (lambda x: sp.Function("a")(x) * (x + 1), lambda z: (2 + z) * (z + 1)),
])
def test_distinct_integrands_match_without_case_specific_rules(h, hx):
    with _fresh_registry():
        xrv = RV("W", continuous=False)
        x = xrv.symbol()
        p0 = Fixed("q0")
        marginal = MARGINAL_DENSITY[x]
        outer = E(p0(x) * h(x) / Density(xrv).at(x), over=(xrv,))
        norm = normalize_fixed_reference_expectation(
            outer, fixed_heads=fixed_atoms(), marginal_head=marginal)
        assert sp.expand(norm.integrand - h(x)) == 0
        assert norm.coordinate == "W" and norm.reference_measure == "counting"
        # Exact finite-law check of the generic identity for both integrands.
        px = {Fraction(0): Fraction(1, 4), Fraction(1): Fraction(3, 4)}
        g0 = {Fraction(0): Fraction(2, 3), Fraction(1): Fraction(1, 3)}
        lhs = sum((px[z] * g0[z] / px[z] * hx(z) for z in px), Fraction())
        rhs = sum((g0[z] * hx(z) for z in px), Fraction())
        assert lhs == rhs


@pytest.mark.parametrize("mutation", ["inverse", "wrong_coordinate", "moving_reference",
                                       "wrong_binding"])
def test_wrong_direction_coordinate_or_law_is_refused(mutation):
    from autoeif.density_binding import DensityBinding

    with _fresh_registry():
        xrv, zrv = RV("X", continuous=True), RV("Z", continuous=True)
        x, z = xrv.symbol(), zrv.symbol()
        p0 = Fixed("g0")
        px = MARGINAL_DENSITY[x]
        target = p0(x) * (x + 1) / Density(xrv).at(x)
        fixed = fixed_atoms()
        binding = None
        if mutation == "inverse":
            target = px(x) * (x + 1) / p0(x)
        elif mutation == "wrong_coordinate":
            target = p0(z) * (x + 1) / px(x)
        elif mutation == "moving_reference":
            fixed = {}
        else:
            binding = DensityBinding("f_X", ("Z",), ("continuous",), ("X",),
                                     "rv_marginal_of_joint", "f", True, "", "")
        with pytest.raises(ReferenceNormalizationRefused):
            normalize_fixed_reference_expectation(
                E(target, over=(xrv,)), fixed_heads=fixed,
                marginal_head=px, binding=binding)
