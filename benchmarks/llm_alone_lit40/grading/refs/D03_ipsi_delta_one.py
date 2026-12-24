"""D03_ipsi_delta_one: the D01 target at delta = 1, psi(1) = E[Y]. EIF = Y - E[Y].

Corollary 2 at delta = 1: the weighted-average term equals Y - (A - pi)(mu1 - mu0)
and the pi-derivative term adds back (A - pi)(mu1 - mu0).
Audit: literature_eif D_kennedy.COROLLARY_2_AT_DELTA_1 (agrees).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, nui, obs, tgt
from ._ipsi import single_laws, single_parts, single_psi

Y, A, pi, mu1, mu0, psi = S("Y", "A", "pi_X", "mu1_X", "mu0_X", "psi")


def _atoms(L, o):
    p, m1, m0 = single_parts(L, o["X"])
    return {"Y": o["Y"], "A": o["A"], "pi_X": p, "mu1_X": m1, "mu0_X": m0, "psi": single_psi(L, 1.0)}


CASE = CaseRef(
    original_id="D03_ipsi_delta_one", family="D_kennedy", category="EIF_POSITIVE",
    title="Incremental intervention at delta = 1",
    atoms=[obs("Y", "the outcome"), obs("A", "binary treatment", support=[0, 1]),
           nui("pi_X", "pi(X) = P(A = 1 | X)", r"\pi(X)", r"P(A=1 \mid X)"),
           nui("mu1_X", "mu(X, 1) = E[Y | X, A = 1]", r"\mu(X,1)", r"E[Y \mid X, A=1]"),
           nui("mu0_X", "mu(X, 0) = E[Y | X, A = 0]", r"\mu(X,0)", r"E[Y \mid X, A=0]"),
           tgt("psi", "psi(P) at delta = 1 (= E_P[Y])", r"\psi", def_latex=r"E[Y]")],
    reference=Y - psi, reference_latex=r"Y - E_P[Y]", centered=True, target=["psi"],
    controls=[
        ctrl("D03_known_propensity", WRONG_MODEL, "drops the pi-derivative term at delta = 1",
             Y - psi - (mu1 - mu0) * (A - pi)),
        ctrl("D03_plugin_only", MISSING_TERM, "pi mu1 + (1-pi) mu0 - psi", pi * mu1 + (1 - pi) * mu0 - psi),
        ctrl("D03_uncentered", CENTERING_ERROR, "Y alone", Y),
    ],
    oracle=NumericOracle(True, "finite X in the model", single_laws, lambda L: single_psi(L, 1.0), _atoms),
    audit="Agrees with literature_eif D_kennedy.COROLLARY_2_AT_DELTA_1.",
    literature_reference="benchmarks/literature_eif/references/D_kennedy.py:COROLLARY_2_AT_DELTA_1",
)
