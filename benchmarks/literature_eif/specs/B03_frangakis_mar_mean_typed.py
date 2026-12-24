"""B03 — Frangakis et al.'s eq. (3) again, on the TYPED surface.

Same estimand and same published reference as B02; a second row because the
three entry surfaces buy different guarantees and the corpus records which one
was used. The typed ``ProblemSpec`` route is the only one that also reaches
AutoEIF's own numerical falsifier, its tangent-space check and (when not
skipped) the Lean layer, so it is the surface on which AutoEIF's *own* verdict
word is meaningful. Recording it here makes the B01 finding sharper: if the
typed surface can state the control but not B01, that is a statement about
where AutoEIF's model vocabulary stops, not about the mathematics.

Input handed to AutoEIF: ``examples/specs/mar_mean_aipw.json``, unmodified —
estimand kind ``mar_mean`` with outcome ``Y``, indicator ``R``, covariate
``Z``, in a ``nonparametric`` model. Nothing in it was tuned for this
benchmark.
"""
from __future__ import annotations

from fractions import Fraction

from ..harness.case import NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred, random_laws
from ..references import B03_frangakis_mar_mean_typed as ref


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.REFERENCE,
        notation_map={
            "Y_star": ref.Y,                         # the outcome at the point mass
            "KroneckerDelta(1, R_star)": ref.I_R1,   # 1{R* = 1}
            "mu1(Z_star)": ref.mu1_Z,                # E(Y | R = 1, Z = z*)
            "pi(Z_star)": ref.pi_Z,                  # P(R = 1 | Z = z*)
            "psi_plug": ref.Psi,                     # the plug-in value of τ(F)
        },
        alphabet=[ref.Y, ref.I_R1, ref.mu1_Z, ref.pi_Z, ref.Psi],
        reference_centered=ref.CENTERED,
    )


def _numeric() -> NumericPlan:
    laws = random_laws(["Z", "R", "Y"],
                       {"Z": [0, 1], "R": [0, 1], "Y": [0, 1, 2]},
                       n_laws=4, seed=20260918)

    def _pi(law, z):
        return (law.marginal_prob({"Z": z, "R": 1})
                / law.marginal_prob({"Z": z}))

    def _mu1(law, z):
        return law.cond_expect(lambda s: s["Y"],
                               lambda s: s["Z"] == z and s["R"] == 1)

    def psi(law):
        """τ(F) = Σ_z p(z) E(Y | R = 1, Z = z), by direct summation."""
        return sum((law.marginal_prob({"Z": z}) * _mu1(law, z)
                    for z in law.values("Z")), Fraction(0))

    def phi_ref(law, o):
        r = Fraction(1) if o["R"] == 1 else Fraction(0)
        m = _mu1(law, o["Z"])
        return r * (Fraction(o["Y"]) - m) / _pi(law, o["Z"]) + m - psi(law)

    def atom_values(law, o):
        return {
            "Y_star": Fraction(o["Y"]),
            "KroneckerDelta(1, R_star)": Fraction(1 if o["R"] == 1 else 0),
            "mu1(Z_star)": _mu1(law, o["Z"]),
            "pi(Z_star)": _pi(law, o["Z"]),
            "psi_plug": psi(law),
        }

    def tangent_scores(law):
        return [
            centred(law, lambda o: Fraction(o["Y"]) * (1 if o["R"] == 1 else 0)),
            centred(law, lambda o: Fraction(o["Z"]) * Fraction(o["R"])),
            centred(law, lambda o: Fraction(o["Y"]) ** 2),
        ]

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        tangent_scores=tangent_scores, point_mass_path_legal=True,
    )


CASE = case(
    benchmark_id="B03_frangakis_mar_mean_typed",
    surface="typed_spec",
    spec_path="examples/specs/mar_mean_aipw.json",
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
