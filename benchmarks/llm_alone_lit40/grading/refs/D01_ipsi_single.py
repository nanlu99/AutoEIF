"""D01_ipsi_single: O = (X, A, Y), A binary, propensity UNKNOWN, no positivity;
psi = E[(delta pi mu1 + (1-pi) mu0)/(delta pi + 1 - pi)] (incremental intervention).

EIF (Kennedy 2019, Corollary 2, centred):
    [delta pi phi_1 + (1-pi) phi_0]/D + delta (mu1 - mu0)(A - pi)/D^2 - psi,
    D = delta pi + 1 - pi,  phi_a = 1{A=a}/pi(a|X) (Y - mu(X,a)) + mu(X,a).
Audit: literature_eif D_kennedy.COROLLARY_2 (agrees; there psi is split into three
expectation atoms by linearity, here it is the single target atom psi).
Oracle: finite laws (in model: X arbitrary type), delta = 2.
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, SIGN_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, known, nui, obs, tgt
from ._ipsi import DELTA, single_laws, single_parts, single_psi, single_symbolic

Y, A, pi, mu1, mu0, delta, psi = S("Y", "A", "pi_X", "mu1_X", "mu0_X", "delta", "psi")
WEIGHTED, PI_TERM, REF, D = single_symbolic(Y, A, pi, mu1, mu0, delta, psi)


def _atoms(L, o):
    p, m1, m0 = single_parts(L, o["X"])
    return {"Y": o["Y"], "A": o["A"], "pi_X": p, "mu1_X": m1, "mu0_X": m0, "delta": DELTA,
            "psi": single_psi(L, DELTA)}


CASE = CaseRef(
    original_id="D01_ipsi_single", family="D_kennedy", category="EIF_POSITIVE",
    title="Incremental propensity score intervention (single time)",
    atoms=[obs("Y", "the outcome"), obs("A", "binary treatment", support=[0, 1]),
           nui("pi_X", "pi(X) = P(A = 1 | X) at the observed X", r"\pi(X)", r"P(A=1 \mid X)"),
           nui("mu1_X", "mu(X, 1) = E[Y | X, A = 1]", r"\mu(X,1)", r"E[Y \mid X, A=1]", alt=r"\mu_1(X)"),
           nui("mu0_X", "mu(X, 0) = E[Y | X, A = 0]", r"\mu(X,0)", r"E[Y \mid X, A=0]", alt=r"\mu_0(X)"),
           known("delta", "the fixed increment delta in (0, inf) (a constant of the target)", r"\delta"),
           tgt("psi", "psi(P), the incremental-intervention mean", r"\psi",
               def_latex=r"E\left[\frac{\delta\pi(X)\mu(X,1) + (1-\pi(X))\mu(X,0)}{\delta\pi(X)+1-\pi(X)}\right]",
               forms=[r"\psi(\delta)"])],
    reference=REF,
    reference_latex=(r"\frac{\delta\pi(X)\phi_1(O) + \{1-\pi(X)\}\phi_0(O)}{\delta\pi(X) + 1 - \pi(X)} + "
                     r"\frac{\delta\{\mu(X,1)-\mu(X,0)\}\{A - \pi(X)\}}{\{\delta\pi(X) + 1 - \pi(X)\}^2} - \psi(P)"),
    centered=True, target=["psi"],
    controls=[
        ctrl("D01_known_propensity", WRONG_MODEL, "omits the pi-derivative term (q treated as known)",
             WEIGHTED - psi),
        ctrl("D01_pi_term_power_one", OTHER_ERROR, "pi-derivative term over D instead of D^2",
             WEIGHTED + PI_TERM * D - psi),
        ctrl("D01_pi_term_sign", SIGN_ERROR, "pi-derivative term with (pi - A)", WEIGHTED - PI_TERM - psi),
        ctrl("D01_fixed_mixture_aipw", OTHER_ERROR,
             "IPW residuals not multiplied by q and 1 - q",
             A / pi * (Y - mu1) + (1 - A) / (1 - pi) * (Y - mu0)
             + (delta * pi * mu1 + (1 - pi) * mu0) / D + PI_TERM - psi),
        ctrl("D01_uncentered", CENTERING_ERROR, "omits -psi", REF + psi),
    ],
    oracle=NumericOracle(True, "finite X is in the model (X of any type); delta = 2", single_laws,
                         lambda L: single_psi(L, DELTA), _atoms),
    audit="Agrees with literature_eif D_kennedy.COROLLARY_2 and the case record.",
    literature_reference="benchmarks/literature_eif/references/D_kennedy.py:COROLLARY_2",
)
