"""Case construction for the classical calibration family.

One module rather than fourteen near-identical ones: these cases differ only in
their estimand, their reference formula and their law, so the shared machinery
lives here and each ``A0*.py`` is a two-line selector. The manifest still names
one ``case_module`` per benchmark, so nothing about the contract changes.

Every ``psi`` and ``phi_ref`` below is computed by direct summation over the
law, from the estimand's own definition. Nothing in this file imports
``autoeif``.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Dict, Optional

from ..harness.case import NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred, random_laws
from ..references import A_classical as ref
from ._atoms import AtomEvaluator

__all__ = ["build_case", "CASES"]

F = Fraction


def _uni_laws(values=(0, 1, 2, 3), n=4, seed=20260918):
    return random_laws(["Y"], {"Y": list(values)}, n_laws=n, seed=seed)


def _joint_laws(coords, values, n=4, seed=20260918):
    return random_laws(list(coords), values, n_laws=n, seed=seed)


def _plan(laws, psi, phi_ref, nuisances=None, scalars=None,
          tangent=True, point_mass=True, note="") -> NumericPlan:
    """Assemble a numeric plan whose layer-4 bridge reads AutoEIF's own atoms."""

    def atom_values(law, obs, atoms):
        ev = AtomEvaluator(
            law, obs,
            nuisances={k: v for k, v in (nuisances or {}).items()},
            scalars=(scalars(law) if scalars else {}),
        )
        return ev.mapping(atoms)

    def tangent_scores(law):
        # Bounded, centred directions. Two suffice to be informative without
        # pretending to span the tangent space.
        first = law.coords[0]
        return [centred(law, lambda o, c=first: F(o[c])),
                centred(law, lambda o, c=first: F(o[c]) ** 2)]

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        tangent_scores=tangent_scores if tangent else None,
        point_mass_path_legal=point_mass, approximation_note=note,
    )


# ------------------------------------------------------------- univariate Y


def _mean(law):
    return law.expect(lambda o: o["Y"])


def _moment(law, k):
    return law.expect(lambda o: F(o["Y"]) ** k)


def _c_constant():
    laws = _uni_laws()
    return (
        SymbolicPlan(reference=ref.CONSTANT, notation_map={}, alphabet=[],
                     reference_centered=True),
        _plan(laws, lambda L: F(1), lambda L, o: F(0)),
    )


def _c_second_moment():
    laws = _uni_laws()
    return (
        SymbolicPlan(
            reference=ref.SECOND_MOMENT,
            notation_map={"Y_star": ref.Y, "Expectation(Y**2)": ref.E_Y2},
            alphabet=[ref.Y, ref.E_Y2],
        ),
        _plan(laws, lambda L: _moment(L, 2),
              lambda L, o: F(o["Y"]) ** 2 - _moment(L, 2)),
    )


def _c_third_moment():
    laws = _uni_laws()
    return (
        SymbolicPlan(
            reference=ref.THIRD_MOMENT,
            notation_map={"Y_star": ref.Y, "Expectation(Y**3)": ref.E_Y3},
            alphabet=[ref.Y, ref.E_Y3],
        ),
        _plan(laws, lambda L: _moment(L, 3),
              lambda L, o: F(o["Y"]) ** 3 - _moment(L, 3)),
    )


def _c_variance():
    laws = _uni_laws()

    def psi(L):
        return _moment(L, 2) - _mean(L) ** 2

    # AutoEIF returns the UNFOLDED form, including a nested expectation atom
    # ``Expectation(Y**2 - 2*Y*Expectation(Y) + Expectation(Y)**2)``. That atom
    # is E_P[(Y − E[Y])²] = Var(Y); the notation map says so explicitly rather
    # than letting the comparison stumble over it.
    return (
        SymbolicPlan(
            reference=ref.VARIANCE,
            notation_map={
                "Y_star": ref.Y,
                "Expectation(Y)": ref.E_Y,
                "Expectation(Y**2)": ref.E_Y2,
                "Expectation(Y**2 - 2*Y*Expectation(Y) + Expectation(Y)**2)":
                    ref.E_Y2 - ref.E_Y**2,
            },
            alphabet=[ref.Y, ref.E_Y, ref.E_Y2],
        ),
        _plan(laws, psi, lambda L, o: (F(o["Y"]) - _mean(L)) ** 2 - psi(L)),
    )


def _c_cdf():
    laws = _uni_laws()
    y0 = F(1, 2)

    def psi(L):
        return L.prob(lambda o: F(o["Y"]) <= y0)

    return (
        SymbolicPlan(
            reference=ref.CDF_AT,
            notation_map={
                "Heaviside(1/2 - Y_star, 1)": ref.IND_Yle,
                "Expectation(Heaviside(1/2 - Y, 1))": ref.F_at,
            },
            alphabet=[ref.IND_Yle, ref.F_at],
        ),
        _plan(laws, psi,
              lambda L, o: (F(1) if F(o["Y"]) <= y0 else F(0)) - psi(L)),
    )


# -------------------------------------------------------------- bivariate


def _c_covariance():
    # A general joint law, deliberately: AutoEIF's own default falsifier grid is
    # a product grid, which zeroes every covariance and would make this case
    # pass against a formula that got the cross term wrong.
    laws = _joint_laws(["Y", "Z"], {"Y": [0, 1, 2], "Z": [0, 1, 2]})

    def psi(L):
        return (L.expect(lambda o: F(o["Y"]) * F(o["Z"]))
                - L.expect(lambda o: o["Y"]) * L.expect(lambda o: o["Z"]))

    def phi(L, o):
        ey, ez = L.expect(lambda q: q["Y"]), L.expect(lambda q: q["Z"])
        return (F(o["Y"]) - ey) * (F(o["Z"]) - ez) - psi(L)

    return (
        SymbolicPlan(
            reference=ref.COVARIANCE,
            notation_map={"Y_star": ref.Y, "Z_star": ref.Z,
                          "Expectation(Y)": ref.E_Y, "Expectation(Z)": ref.E_Z,
                          "Expectation(Y*Z)": ref.E_YZ},
            alphabet=[ref.Y, ref.Z, ref.E_Y, ref.E_Z, ref.E_YZ],
        ),
        _plan(laws, psi, phi),
    )


def _c_ratio():
    # Z is kept away from zero: E[Z] = 0 would make the estimand undefined, and
    # that failure belongs in its own deliberate negative case, not sampled here
    # by accident.
    laws = _joint_laws(["Y", "Z"], {"Y": [0, 1, 2], "Z": [1, 2]})

    def psi(L):
        return L.expect(lambda o: o["Y"]) / L.expect(lambda o: o["Z"])

    def phi(L, o):
        ez = L.expect(lambda q: q["Z"])
        return (F(o["Y"]) - psi(L) * F(o["Z"])) / ez

    return (
        SymbolicPlan(
            reference=ref.RATIO_OF_MEANS,
            notation_map={"Y_star": ref.Y, "Z_star": ref.Z,
                          "Expectation(Y)": ref.E_Y, "Expectation(Z)": ref.E_Z},
            alphabet=[ref.Y, ref.Z, ref.E_Y, ref.E_Z],
        ),
        _plan(laws, psi, phi),
    )


def _c_iterated_mean():
    laws = _joint_laws(["Y", "Z"], {"Y": [0, 1, 2], "Z": [0, 1]})
    return (
        SymbolicPlan(
            reference=ref.MEAN,
            notation_map={"Y_star": ref.Y, "Expectation(Y)": ref.E_Y},
            alphabet=[ref.Y, ref.E_Y],
        ),
        _plan(laws, _mean, lambda L, o: F(o["Y"]) - _mean(L)),
    )


def _c_score_span_mean():
    """Ψ = E[Y] in a RESTRICTED model: T = span{Y − E[Y]} ⊊ L²₀(P).

    The point-mass path leaves this model, so it is refused here and the
    perturbation is the in-model affine path along the declared generator. A
    numerical pass then supports "a gradient in this model", and the harness
    records that it does not by itself certify efficiency.
    """
    laws = _uni_laws()
    return (
        SymbolicPlan(
            reference=ref.MEAN,
            notation_map={"Y_star": ref.Y, "Expectation(Y)": ref.E_Y},
            alphabet=[ref.Y, ref.E_Y],
        ),
        _plan(laws, _mean, lambda L, o: F(o["Y"]) - _mean(L),
              point_mass=False,
              note="restricted score-span model: efficiency is established by "
                   "membership in the declared span, not by the point-mass path"),
    )


# ------------------------------------------------- missing data / causal


def _mar_pieces(law, o):
    z = o["Z"]
    pi = law.prob(lambda q: q["Z"] == z and q["R"] == 1) / \
        law.prob(lambda q: q["Z"] == z)
    mu = law.cond_expect(lambda q: q["Y"],
                         lambda q: q["Z"] == z and q["R"] == 1)
    return pi, mu


def _c_mar_mean():
    laws = _joint_laws(["Y", "R", "Z"], {"Y": [0, 1, 2], "R": [0, 1], "Z": [0, 1]})

    def psi(L):
        return L.expect(lambda o: L.cond_expect(
            lambda q: q["Y"], lambda q, z=o["Z"]: q["Z"] == z and q["R"] == 1))

    def phi(L, o):
        pi, mu = _mar_pieces(L, o)
        ind = F(1) if o["R"] == 1 else F(0)
        return ind / pi * (F(o["Y"]) - mu) + mu - psi(L)

    nuis = {"pi": lambda L, o: _mar_pieces(L, o)[0],
            "mu1": lambda L, o: _mar_pieces(L, o)[1]}
    return (
        SymbolicPlan(
            reference=ref.MAR_MEAN,
            notation_map={"Y_star": ref.Y, "pi(Z_star)": ref.pi_,
                          "mu1(Z_star)": ref.mu1,
                          "KroneckerDelta(1, R_star)": ref.IND_R1,
                          "psi_plug": ref.psi_plug},
            alphabet=[ref.Y, ref.pi_, ref.mu1, ref.IND_R1, ref.psi_plug],
        ),
        _plan(laws, psi, phi, nuisances=nuis,
              scalars=lambda L: {"psi_plug": psi(L)}),
    )


def _arm_pieces(law, o, level):
    z = o["Z"]
    pi = law.prob(lambda q: q["Z"] == z and q["X"] == level) / \
        law.prob(lambda q: q["Z"] == z)
    m = law.cond_expect(lambda q: q["Y"],
                        lambda q: q["Z"] == z and q["X"] == level)
    return pi, m


def _arm_psi(law, level):
    return law.expect(lambda o: law.cond_expect(
        lambda q: q["Y"], lambda q, z=o["Z"]: q["Z"] == z and q["X"] == level))


def _c_potential_outcome_mean():
    laws = _joint_laws(["Y", "X", "Z"], {"Y": [0, 1, 2], "X": [0, 1], "Z": [0, 1]})

    def psi(L):
        return _arm_psi(L, 1)

    def phi(L, o):
        pi, m = _arm_pieces(L, o, 1)
        ind = F(1) if o["X"] == 1 else F(0)
        return ind / pi * (F(o["Y"]) - m) + m - psi(L)

    nuis = {"pi1": lambda L, o: _arm_pieces(L, o, 1)[0],
            "m1": lambda L, o: _arm_pieces(L, o, 1)[1]}
    return (
        SymbolicPlan(
            reference=ref.POTENTIAL_OUTCOME_MEAN,
            notation_map={"Y_star": ref.Y, "pi1(Z_star)": ref.pi1,
                          "m1(Z_star)": ref.m1,
                          "KroneckerDelta(1, X_star)": ref.IND_X1,
                          "psi_1": ref.psi_1},
            alphabet=[ref.Y, ref.pi1, ref.m1, ref.IND_X1, ref.psi_1],
        ),
        _plan(laws, psi, phi, nuisances=nuis,
              scalars=lambda L: {"psi_1": _arm_psi(L, 1)}),
    )


def _c_ate():
    laws = _joint_laws(["Y", "X", "Z"], {"Y": [0, 1, 2], "X": [0, 1], "Z": [0, 1]})

    def psi(L):
        return _arm_psi(L, 1) - _arm_psi(L, 0)

    def phi(L, o):
        out = F(0)
        for level, sign in ((1, 1), (0, -1)):
            pi, m = _arm_pieces(L, o, level)
            ind = F(1) if o["X"] == level else F(0)
            out += sign * (ind / pi * (F(o["Y"]) - m) + m - _arm_psi(L, level))
        return out

    nuis = {
        "pi1": lambda L, o: _arm_pieces(L, o, 1)[0],
        "pi0": lambda L, o: _arm_pieces(L, o, 0)[0],
        "m1": lambda L, o: _arm_pieces(L, o, 1)[1],
        "m0": lambda L, o: _arm_pieces(L, o, 0)[1],
    }
    return (
        SymbolicPlan(
            reference=ref.ATE,
            notation_map={"Y_star": ref.Y,
                          "pi1(Z_star)": ref.pi1, "pi0(Z_star)": ref.pi0,
                          "m1(Z_star)": ref.m1, "m0(Z_star)": ref.m0,
                          "KroneckerDelta(1, X_star)": ref.IND_X1,
                          "KroneckerDelta(0, X_star)": ref.IND_X0,
                          "psi_1": ref.psi_1, "psi_0": ref.psi_0},
            alphabet=[ref.Y, ref.pi1, ref.pi0, ref.m1, ref.m0,
                      ref.IND_X1, ref.IND_X0, ref.psi_1, ref.psi_0],
        ),
        _plan(laws, psi, phi, nuisances=nuis,
              scalars=lambda L: {"psi_1": _arm_psi(L, 1),
                                 "psi_0": _arm_psi(L, 0)}),
    )


# ------------------------------------------------------------- the registry

_BUILDERS: Dict[str, Callable] = {
    "A01_constant": _c_constant,
    "A03_second_moment": _c_second_moment,
    "A04_third_moment": _c_third_moment,
    "A05_variance": _c_variance,
    "A06_covariance": _c_covariance,
    "A07_ratio_of_means": _c_ratio,
    "A08_cdf_at_point": _c_cdf,
    "A10_mar_mean": _c_mar_mean,
    "A11_potential_outcome_mean": _c_potential_outcome_mean,
    "A12_ate": _c_ate,
    "A13_iterated_mean": _c_iterated_mean,
    "A15_score_span_mean": _c_score_span_mean,
}

_SPECS = {
    "A01_constant": "examples/specs/constant_functional.json",
    "A03_second_moment": "examples/specs/second_moment.json",
    "A04_third_moment": "benchmarks/literature_eif/specs/json/third_moment.json",
    "A05_variance": "examples/specs/variance.json",
    "A06_covariance": "examples/specs/covariance.json",
    "A07_ratio_of_means": "examples/specs/ratio_of_means.json",
    "A08_cdf_at_point": "examples/specs/cdf_at_point.json",
    "A10_mar_mean": "examples/specs/mar_mean_aipw.json",
    "A11_potential_outcome_mean": "examples/specs/potential_outcome_mean.json",
    "A12_ate": "examples/specs/ate_aipw.json",
    "A13_iterated_mean": "examples/specs/iterated_mean.json",
    "A15_score_span_mean": "examples/specs/restricted_score_span_mean.json",
}

CASES = sorted(_BUILDERS)


def build_case(benchmark_id: str):
    builder = _BUILDERS[benchmark_id]
    return case(
        benchmark_id=benchmark_id,
        surface="typed_spec",
        spec_path=_SPECS[benchmark_id],
        symbolic_factory=lambda b=builder: b()[0],
        numeric_factory=lambda b=builder: b()[1],
    )
