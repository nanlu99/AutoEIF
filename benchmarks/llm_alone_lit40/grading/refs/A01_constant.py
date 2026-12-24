"""A01_constant: Psi(P) = c, a fixed known constant. EIF = 0.

Audit: benchmarks/literature_eif/references/A_classical.py CONSTANT = 0 (agrees).
A constant does not vary with P, so every pathwise derivative is zero and the
EIF is identically 0 (van der Vaart 1998, Ch. 25).
"""
import sympy as sp

from ._base import CENTERING_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, known, no_eif, nui, obs
from ._univariate import moment, uni_laws

Y, c, mu = S("Y", "c", "mu")

CASE = CaseRef(
    original_id="A01_constant", family="A_classical", category="EIF_POSITIVE",
    title="Constant functional",
    atoms=[obs("Y", "the observed real-valued outcome"),
           known("c", "the fixed known constant value of the functional, Psi(P) = c", "c",
                 forms=[r"\Psi(P)", r"\psi"]),
           nui("mu", "E_P[Y], the mean of Y (appears only in wrong answers)", r"\mu", r"E[Y]")],
    reference=sp.Integer(0), reference_latex=r"0", centered=True, target=["c"],
    controls=[
        ctrl("nonzero_mean_gradient_Y_minus_EY", WRONG_MODEL, "Y - E[Y] (the mean's EIF)", Y - mu),
        ctrl("uncentered_constant_c", CENTERING_ERROR, "returns the constant c", c),
        no_eif("claims_no_eif", "claims no EIF exists because the functional is constant"),
    ],
    oracle=NumericOracle(True, "nonparametric; finite-support laws are in the model",
                         uni_laws, lambda L: 1.0,
                         lambda L, o: {"Y": o["Y"], "c": 1.0, "mu": moment(L, 1)}),
    audit="Reference 0 agrees with literature_eif A_classical.CONSTANT and the case record.",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:CONSTANT",
)
