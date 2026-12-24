"""A02 — Ψ(P) = E_P[Y] on the typed surface. The corpus's reference exemplar.

This module is the pattern every other case module follows, so it is commented
more heavily than it needs to be for its own sake.

A case module supplies two independent things:

1. how to ask AutoEIF, **through a public entry surface only** — here the typed
   ``ProblemSpec`` path, which is the only surface that also reaches AutoEIF's
   own numerical falsifier and the Lean layer;
2. how to check the answer **without AutoEIF** — a finite law, Ψ recomputed by
   direct summation, and the published influence function transcribed by hand.

The second half never imports ``autoeif``. That is what makes a disagreement
informative rather than circular.
"""
from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ..harness.case import NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred, random_laws
from ..references import A02_mean as ref

# --------------------------------------------------------------- layer 1 map
# AutoEIF prints its point-mass observation as ``Y_star`` and its expectation
# atoms as ``Expectation(Y)``. Neither is wrong; they are simply AutoEIF's
# names. The map is written out explicitly because the rule is that
# nuisances are never silently renamed — a reader must be able to see, and
# disagree with, every identification made here.
def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.REFERENCE,
        notation_map={
            "Y_star": ref.Y,            # the point-mass observation
            "Expectation(Y)": ref.E_Y,  # E_P[Y], which here is Ψ(P) itself
        },
        alphabet=[ref.Y, ref.E_Y],
        reference_centered=ref.CENTERED,
    )


# ------------------------------------------------------------- layers 4 and 5
# Several laws, not one: a single hand-picked law can agree with a wrong
# formula by accident, and the default {0,1,2}^n product grid AutoEIF's own
# falsifier uses happens to zero every covariance, which would hide a whole
# class of error on other cases.
def _numeric() -> NumericPlan:
    laws = random_laws(["Y"], {"Y": [0, 1, 2, 3]}, n_laws=4, seed=20260918)

    def psi(law):
        """Ψ(P) = E_P[Y], summed straight off the law. No AutoEIF involved."""
        return law.expect(lambda o: o["Y"])

    def phi_ref(law, o):
        """The published influence function, evaluated at this observation."""
        return Fraction(o["Y"]) - psi(law)

    def atom_values(law, o):
        """Layer-4 bridge: the printed form of every AutoEIF atom -> its value."""
        return {
            "Y_star": Fraction(o["Y"]),
            "Expectation(Y)": psi(law),
        }

    def tangent_scores(law):
        # The model is locally nonparametric, so any bounded function with mean
        # zero is a legal direction. Two are enough to be informative without
        # pretending to span L²₀(P). ``centred`` does the centring, because a
        # direction that is not exactly mean-zero is not a score at all.
        return [
            centred(law, lambda o: Fraction(o["Y"])),
            centred(law, lambda o: Fraction(o["Y"]) ** 2),
        ]

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        tangent_scores=tangent_scores, point_mass_path_legal=True,
    )


CASE = case(
    benchmark_id="A02_mean",
    surface="typed_spec",
    spec_path="examples/specs/nonparametric_mean.json",
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
