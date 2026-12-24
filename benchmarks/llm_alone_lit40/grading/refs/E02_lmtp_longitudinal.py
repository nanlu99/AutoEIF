"""E02_lmtp_longitudinal: O = (L1, A1, L2, A2, Y), L_t = (B_t, X_t), B_t binary,
A_t binary; d_t(a, h_t) = 1 if b_t = 1 else a.

EIF = r1 {Q2(d2(A2,H2),H2) - Q1(A1,H1)} + r1 r2 {Y - Q2(A2,H2)} + Q1(d1(A1,H1),H1) - theta,
r_t = 1{b_t=0} + 1{b_t=1} 1{A_t=1}/g_t(1|H_t).
Canonical atoms at the observed history; support cells over (B1, A1, B2, A2)
resolve r_t, Q_t(A_t,.) and Q_t(d_t(A_t),.) into g1 = g_1(1|H_1), g2 = g_2(1|H_2),
Q1_a = Q_1(a,H_1), Q2_a = Q_2(a,H_2). The oracle uses X_t absent (allowed by
the case record: "X_t possibly absent").
Audit: literature_eif E_modern.E02_REFERENCE (agrees; verified numerically).
"""
import itertools

from ._base import CENTERING_ERROR, OTHER_ERROR, CaseRef, NumericOracle
from ._common import S, ctrl, law_family, no_eif, nui, obs, tgt

(Y, B1, A1, B2, A2, g1, g2, Q11, Q10, Q21, Q20, r1, r2, Q2A, Q2d, Q1A, Q1d, Q2avg, theta) = S(
    "Y", "B1", "A1", "B2", "A2", "g1", "g2", "Q1_1", "Q1_0", "Q2_1", "Q2_0", "r1", "r2", "Q2_A",
    "Q2_d", "Q1_A", "Q1_d", "Q2_avg", "theta")


def _cells():
    out = []
    for b1, a1, b2, a2 in itertools.product((0, 1), repeat=4):
        out.append({
            "B1": b1, "A1": a1, "B2": b2, "A2": a2,
            "r1": "1" if b1 == 0 else ("1/g1" if a1 == 1 else "0"),
            "r2": "1" if b2 == 0 else ("1/g2" if a2 == 1 else "0"),
            "Q2_A": f"Q2_{a2}", "Q2_d": "Q2_1" if b2 == 1 else f"Q2_{a2}",
            "Q1_A": f"Q1_{a1}", "Q1_d": "Q1_1" if b1 == 1 else f"Q1_{a1}",
            "Q2_avg": "Q2_1" if b2 == 1 else "g2*Q2_1 + (1 - g2)*Q2_0",
        })
    return out


REF = r1 * (Q2d - Q1A) + r1 * r2 * (Y - Q2A) + Q1d - theta
_gA1 = A1 * g1 + (1 - A1) * (1 - g1)
_gA2 = A2 * g2 + (1 - A2) * (1 - g2)


def _laws():
    return law_family(["B1", "A1", "B2", "A2", "Y"],
                      {"B1": [0, 1], "A1": [0, 1], "B2": [0, 1], "A2": [0, 1], "Y": [0, 1, 2]},
                      [811, 812, 813])


def _Q2(L, a, b1, a1, b2):
    return L.cond_E(lambda o: o["Y"], B1=b1, A1=a1, B2=b2, A2=a)


def _Q1(L, a, b1):
    return L.cond_E(lambda o: _Q2(L, 1 if o["B2"] == 1 else o["A2"], o["B1"], o["A1"], o["B2"]),
                    B1=b1, A1=a)


def _theta(L):
    return L.E(lambda o: _Q1(L, 1 if o["B1"] == 1 else o["A1"], o["B1"]))


def _atoms(L, o):
    b1, a1, b2, a2 = o["B1"], o["A1"], o["B2"], o["A2"]
    G1 = L.cond_E(lambda q: q["A1"], B1=b1)
    G2 = L.cond_E(lambda q: q["A2"], B1=b1, A1=a1, B2=b2)
    q2 = {a: _Q2(L, a, b1, a1, b2) for a in (0, 1)}
    q1 = {a: _Q1(L, a, b1) for a in (0, 1)}
    R1 = 1.0 if b1 == 0 else (1.0 / G1 if a1 == 1 else 0.0)
    R2 = 1.0 if b2 == 0 else (1.0 / G2 if a2 == 1 else 0.0)
    return {"Y": o["Y"], "B1": b1, "A1": a1, "B2": b2, "A2": a2, "g1": G1, "g2": G2,
            "Q1_1": q1[1], "Q1_0": q1[0], "Q2_1": q2[1], "Q2_0": q2[0], "r1": R1, "r2": R2,
            "Q2_A": q2[a2], "Q2_d": q2[1] if b2 == 1 else q2[a2], "Q1_A": q1[a1],
            "Q1_d": q1[1] if b1 == 1 else q1[a1],
            "Q2_avg": q2[1] if b2 == 1 else G2 * q2[1] + (1 - G2) * q2[0], "theta": _theta(L)}


CASE = CaseRef(
    original_id="E02_lmtp_longitudinal", family="E_modern", category="EIF_POSITIVE",
    title="LMTP, two time points, history-dependent rule",
    atoms=[obs("Y", "final outcome"), obs("B1", "binary part of L_1", "B_1", support=[0, 1]),
           obs("A1", "exposure 1", "A_1", support=[0, 1]), obs("B2", "binary part of L_2", "B_2", support=[0, 1]),
           obs("A2", "exposure 2", "A_2", support=[0, 1]),
           nui("g1", "g_1(1|H_1) = P(A_1 = 1 | H_1)", r"g_1(1 \mid H_1)", r"P(A_1=1 \mid H_1)"),
           nui("g2", "g_2(1|H_2) = P(A_2 = 1 | H_2)", r"g_2(1 \mid H_2)", r"P(A_2=1 \mid H_2)"),
           nui("Q1_1", "Q_1(1, H_1)", r"Q_1(1,H_1)", r"E[Q_2(d_2(A_2,H_2),H_2) \mid A_1=1, H_1]"),
           nui("Q1_0", "Q_1(0, H_1)", r"Q_1(0,H_1)", r"E[Q_2(d_2(A_2,H_2),H_2) \mid A_1=0, H_1]"),
           nui("Q2_1", "Q_2(1, H_2) = E[Y | A_2 = 1, H_2]", r"Q_2(1,H_2)", r"E[Y \mid A_2=1, H_2]"),
           nui("Q2_0", "Q_2(0, H_2) = E[Y | A_2 = 0, H_2]", r"Q_2(0,H_2)", r"E[Y \mid A_2=0, H_2]"),
           nui("r1", "r_1(A_1, H_1) = g^d_1/g_1 at the observation", r"r_1(A_1,H_1)",
               r"\frac{g^d_1(A_1 \mid H_1)}{g_1(A_1 \mid H_1)}"),
           nui("r2", "r_2(A_2, H_2) = g^d_2/g_2 at the observation", r"r_2(A_2,H_2)",
               r"\frac{g^d_2(A_2 \mid H_2)}{g_2(A_2 \mid H_2)}"),
           nui("Q2_A", "Q_2(A_2, H_2)", r"Q_2(A_2,H_2)", r"E[Y \mid A_2, H_2]"),
           nui("Q2_d", "Q_2(d_2(A_2,H_2), H_2)", r"Q_2(d_2(A_2,H_2),H_2)", r"E[Y \mid A_2=d_2(A_2,H_2), H_2]"),
           nui("Q1_A", "Q_1(A_1, H_1)", r"Q_1(A_1,H_1)", r"E[Q_2(d_2(A_2,H_2),H_2) \mid A_1, H_1]"),
           nui("Q1_d", "Q_1(d_1(A_1,H_1), H_1)", r"Q_1(d_1(A_1,H_1),H_1)", r"E[Q_2(d_2(A_2,H_2),H_2) \mid A_1=d_1(A_1,H_1), H_1]"),
           nui("Q2_avg", "sum_a g^d_2(a|H_2) Q_2(a,H_2) (wrong answers only)", r"\bar Q_2(H_2)",
               r"\sum_a g^d_2(a \mid H_2) Q_2(a,H_2)"),
           tgt("theta", "theta = E[Q_1(d_1(A_1,H_1),H_1)]", r"\theta", def_latex=r"E[Q_1(d_1(A_1,H_1),H_1)]")],
    reference=REF,
    reference_latex=(r"r_1\{Q_2(d_2(A_2,H_2),H_2) - Q_1(A_1,H_1)\} + r_1 r_2\{Y - Q_2(A_2,H_2)\} + "
                     r"Q_1(d_1(A_1,H_1),H_1) - \theta(P)"),
    centered=True, target=["theta"],
    cells_spec=_cells(),
    controls=[
        ctrl("noncumulative_weights", OTHER_ERROR, "r_2 alone on the Y residual",
             r1 * (Q2d - Q1A) + r2 * (Y - Q2A) + Q1d - theta),
        ctrl("averaged_stage2_term", OTHER_ERROR, "r_1{sum_a g^d_2 Q_2 - Q_1} (drops the g_2 score)",
             r1 * (Q2avg - Q1A) + r1 * r2 * (Y - Q2A) + Q1d - theta),
        ctrl("static_regime_weights", OTHER_ERROR, "1{A_t=1}/g_t(1|H_t) for everyone",
             A1 / g1 * (Q2d - Q1A) + A1 / g1 * A2 / g2 * (Y - Q2A) + Q1d - theta),
        ctrl("ipw_all_units", OTHER_ERROR, "1/g_t(A_t|H_t) for all units",
             (Q2d - Q1A) / _gA1 + (Y - Q2A) / (_gA1 * _gA2) + Q1d - theta),
        ctrl("plugin_at_observed_exposure", OTHER_ERROR, "Q_1(A_1,H_1) in the plug-in term",
             r1 * (Q2d - Q1A) + r1 * r2 * (Y - Q2A) + Q1A - theta),
        ctrl("uncentered", CENTERING_ERROR, "omits -theta", REF + theta),
        no_eif("spurious_obstruction"),
    ],
    oracle=NumericOracle(True, "binary B_t, X_t absent: finite laws in the model", _laws, _theta, _atoms),
    audit="Agrees with literature_eif E_modern.E02_REFERENCE and the case record.",
    literature_reference="benchmarks/literature_eif/references/E_modern.py:E02_REFERENCE",
)
