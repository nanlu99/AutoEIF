"""D02_ipsi_longitudinal: O = (X1, A1, X2, A2, Y), A_t binary, propensities unknown;
psi = E[Y^{Q(delta)}] under the sequential incremental intervention (T = 2).

EIF (Kennedy 2019, Theorem 2 at T = 2, centred; Y multiplied once; the
(1-delta)/delta factor in multiplicative form):
    sum_t V_t R_t prod_{s<=t} W_s + W_1 W_2 Y - psi,
    W_t = (delta A_t + 1 - A_t)/D_t,  D_t = delta pi_t + 1 - pi_t,
    V_t = {A_t (1 - pi_t) - (1 - A_t) delta pi_t} (1 - delta)/delta,
    R_t = {delta pi_t m_t(H_t,1) + (1 - pi_t) m_t(H_t,0)}/D_t,
    m_2 = mu = E[Y|H_2,A_2],  m_1(h_1,a_1) = E[R_2 | H_1 = h_1, A_1 = a_1].
All nuisances are atoms evaluated at the observed history (pi1 = pi_1(H_1),
pi2 = pi_2(H_2), mu2_a = mu(H_2, a), m1_a = m_1(H_1, a)).
Audit: literature_eif D_kennedy.THEOREM_2_T2 (agrees; checked numerically here).
"""
import sympy as sp

from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, known, law_family, nui, obs, tgt
from ._ipsi import DELTA, q1

Y, A1, A2, pi1, pi2, mu21, mu20, m11, m10, m1u1, m1u0, delta, psi = S(
    "Y", "A1", "A2", "pi1", "pi2", "mu2_1", "mu2_0", "m1_1", "m1_0", "m1u_1", "m1u_0", "delta", "psi")


def _parts(d=delta, m1a=(m11, m10), y=Y, flip=False):
    def stage(A, p, f1, f0):
        D = d * p + 1 - p
        W = (d * A + 1 - A) / D
        fac = d / (1 - d) if flip else (1 - d) / d
        V = (A * (1 - p) - (1 - A) * d * p) * fac
        R = (d * p * f1 + (1 - p) * f0) / D
        return W, V, R, D
    W1, V1, R1, D1 = stage(A1, pi1, m1a[0], m1a[1])
    W2, V2, R2, D2 = stage(A2, pi2, mu21, mu20)
    return W1, V1, R1, D1, W2, V2, R2, D2


W1, V1, R1, D1, W2, V2, R2, D2 = _parts()
REF = W1 * V1 * R1 + W1 * W2 * V2 * R2 + W1 * W2 * Y - psi
# the q-known ("known propensity") influence function and the two pi-derivative terms
_mu_obs = A2 * mu21 + (1 - A2) * mu20
_m1_obs = A1 * m11 + (1 - A1) * m10
KNOWN_Q = W1 * W2 * (Y - _mu_obs) + W1 * (R2 - _m1_obs) + R1 - psi
PI_T1 = delta * (m11 - m10) * (A1 - pi1) / D1**2
PI_T2 = W1 * delta * (mu21 - mu20) * (A2 - pi2) / D2**2


def _laws():
    return law_family(["X1", "A1", "X2", "A2", "Y"],
                      {"X1": [0, 1], "A1": [0, 1], "X2": [0, 1], "A2": [0, 1], "Y": [0, 1, 2]},
                      [711, 712, 713])


def _mu(L, x1, a1, x2, a2):
    return L.cond_E(lambda o: o["Y"], X1=x1, A1=a1, X2=x2, A2=a2)


def _pi2(L, x1, a1, x2):
    return L.cond_E(lambda o: o["A2"], X1=x1, A1=a1, X2=x2)


def _R2(L, x1, a1, x2, d=DELTA):
    p = _pi2(L, x1, a1, x2)
    q = q1(p, d)
    return q * _mu(L, x1, a1, x2, 1) + (1 - q) * _mu(L, x1, a1, x2, 0)


def _m1(L, x1, a1, d=DELTA):
    return L.cond_E(lambda o: _R2(L, o["X1"], o["A1"], o["X2"], d), X1=x1, A1=a1)


def _psi(L, d=DELTA):
    tot = 0.0
    for x1 in L.values("X1"):
        p1 = L.cond_E(lambda o: o["A1"], X1=x1)
        q = q1(p1, d)
        tot += L.prob(X1=x1) * (q * _m1(L, x1, 1, d) + (1 - q) * _m1(L, x1, 0, d))
    return tot


def _atoms(L, o):
    x1, a1, x2 = o["X1"], o["A1"], o["X2"]
    return {"Y": o["Y"], "A1": a1, "A2": o["A2"], "pi1": L.cond_E(lambda q: q["A1"], X1=x1),
            "pi2": _pi2(L, x1, a1, x2), "mu2_1": _mu(L, x1, a1, x2, 1), "mu2_0": _mu(L, x1, a1, x2, 0),
            "m1_1": _m1(L, x1, 1), "m1_0": _m1(L, x1, 0),
            "m1u_1": L.cond_E(lambda q: q["Y"], X1=x1, A1=1), "m1u_0": L.cond_E(lambda q: q["Y"], X1=x1, A1=0),
            "delta": DELTA, "psi": _psi(L)}


_W1n, _V1n, _R1n, _D1n, _W2n, _V2n, _R2n, _D2n = _parts(flip=True)

CASE = CaseRef(
    original_id="D02_ipsi_longitudinal", family="D_kennedy", category="EIF_POSITIVE",
    title="Incremental propensity score intervention (two time points)",
    atoms=[obs("Y", "final outcome"), obs("A1", "treatment at time 1", "A_1", support=[0, 1]),
           obs("A2", "treatment at time 2", "A_2", support=[0, 1]),
           nui("pi1", "pi_1(H_1) = P(A_1 = 1 | X_1)", r"\pi_1(H_1)", r"P(A_1=1 \mid X_1)"),
           nui("pi2", "pi_2(H_2) = P(A_2 = 1 | X_1, A_1, X_2)", r"\pi_2(H_2)", r"P(A_2=1 \mid X_1, A_1, X_2)"),
           nui("mu2_1", "mu(H_2, 1) = E[Y | H_2, A_2 = 1]", r"\mu(H_2,1)", r"E[Y \mid H_2, A_2=1]"),
           nui("mu2_0", "mu(H_2, 0) = E[Y | H_2, A_2 = 0]", r"\mu(H_2,0)", r"E[Y \mid H_2, A_2=0]"),
           nui("m1_1", "m_1(H_1, 1): q_2-weighted pseudo-regression at A_1 = 1", r"m_1(H_1,1)",
               r"E\left[\frac{\delta\pi_2(H_2)\mu(H_2,1) + (1-\pi_2(H_2))\mu(H_2,0)}{\delta\pi_2(H_2)+1-\pi_2(H_2)} \mid H_1, A_1=1\right]"),
           nui("m1_0", "m_1(H_1, 0): q_2-weighted pseudo-regression at A_1 = 0", r"m_1(H_1,0)",
               r"E\left[\frac{\delta\pi_2(H_2)\mu(H_2,1) + (1-\pi_2(H_2))\mu(H_2,0)}{\delta\pi_2(H_2)+1-\pi_2(H_2)} \mid H_1, A_1=0\right]"),
           nui("m1u_1", "E[mu(H_2,A_2) | H_1, A_1 = 1] (unweighted; wrong answers only)", r"\bar m_1(H_1,1)",
               r"E[Y \mid H_1, A_1=1]"),
           nui("m1u_0", "E[mu(H_2,A_2) | H_1, A_1 = 0] (unweighted; wrong answers only)", r"\bar m_1(H_1,0)",
               r"E[Y \mid H_1, A_1=0]"),
           known("delta", "the fixed increment delta", r"\delta"),
           tgt("psi", "psi(P), the sequential incremental-intervention mean", r"\psi",
               forms=[r"\psi(\delta)"])],
    reference=REF,
    reference_latex=(r"\sum_{t=1}^{2}\Big[\{A_t(1-\pi_t) - (1-A_t)\delta\pi_t\}\frac{1-\delta}{\delta}\Big]"
                     r"\frac{\delta\pi_t m_t(H_t,1) + (1-\pi_t) m_t(H_t,0)}{\delta\pi_t + 1 - \pi_t}"
                     r"\prod_{s=1}^{t}\frac{\delta A_s + 1 - A_s}{\delta\pi_s + 1 - \pi_s} + "
                     r"\Big\{\prod_{t=1}^{2}\frac{\delta A_t + 1 - A_t}{\delta\pi_t + 1 - \pi_t}\Big\}Y - \psi(P)"),
    centered=True, target=["psi"],
    controls=[
        ctrl("D02_known_propensity", WRONG_MODEL, "omits both pi-derivative terms", KNOWN_Q),
        ctrl("D02_pi_term_t2_only", MISSING_TERM, "pi-derivative term at t = 2 only", KNOWN_Q + PI_T2),
        ctrl("D02_unweighted_m1", OTHER_ERROR, "m_1 replaced by the ordinary regression E[Y | H_1, A_1]",
             REF.xreplace({m11: m1u1, m10: m1u0})),
        ctrl("D02_Y_squared", OTHER_ERROR, "outcome term with Y^2", REF - W1 * W2 * Y + W1 * W2 * Y**2),
        ctrl("D02_noncumulative_weights", OTHER_ERROR, "W_2 in place of W_1 W_2",
             W1 * V1 * R1 + W2 * V2 * R2 + W2 * Y - psi),
        ctrl("D02_delta_ratio_flipped", OTHER_ERROR, "(1-delta)/delta 'corrected' to delta/(1-delta)",
             _W1n * _V1n * _R1n + _W1n * _W2n * _V2n * _R2n + _W1n * _W2n * Y - psi),
        ctrl("D02_uncentered", CENTERING_ERROR, "omits -psi", REF + psi),
    ],
    oracle=NumericOracle(True, "binary X_t: finite laws in the model; delta = 2", _laws, _psi, _atoms),
    audit=("Agrees with literature_eif D_kennedy.THEOREM_2_T2 (Y once, multiplicative (1-delta)/delta). "
           "Identity REF = KNOWN_Q + PI_T1 + PI_T2 checked in tests (decomposition used by the controls)."),
    literature_reference="benchmarks/literature_eif/references/D_kennedy.py:THEOREM_2_T2",
)
