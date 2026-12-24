"""E01_lmtp_single_time: O = (L, A, Y), A in {0,1,2}; theta = E[m(d(A), L)],
d(0)=1, d(1)=2, d(2)=2 (shift by one, capped).

EIF = r(A,L){Y - m(A,L)} + m(d(A),L) - theta,  r = g^d/g:
    r(0,l) = 0, r(1,l) = g(0|l)/g(1|l), r(2,l) = {g(1|l)+g(2|l)}/g(2|l).
Canonical atoms: per-level g_a = g(a|L), m_a = m(a,L), plus at-observation
atoms gA, mA, mdA, gdA, rA resolved per support cell A = 0, 1, 2.
Audit: literature_eif E_modern.E01_REFERENCE (same formula in joint-pmf atoms;
agrees; verified numerically here). Finite laws are in the model (A discrete,
L of any type).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, law_family, no_eif, nui, obs, tgt

(Y, A, g0, g1, g2, m0, m1, m2, gA, mA, mdA, gdA, rA, gfw, runc, theta) = S(
    "Y", "A", "g0_L", "g1_L", "g2_L", "m0_L", "m1_L", "m2_L", "g_A", "m_A", "m_dA", "gd_A", "r_A",
    "g_dA", "r_unc", "theta")

D = {0: 1, 1: 2, 2: 2}
CELLS = [
    {"A": 0, "g_A": "g0_L", "m_A": "m0_L", "m_dA": "m1_L", "gd_A": "0", "r_A": "0", "g_dA": "g1_L",
     "r_unc": "0"},
    {"A": 1, "g_A": "g1_L", "m_A": "m1_L", "m_dA": "m2_L", "gd_A": "g0_L", "r_A": "g0_L/g1_L",
     "g_dA": "g2_L", "r_unc": "g0_L/g1_L"},
    {"A": 2, "g_A": "g2_L", "m_A": "m2_L", "m_dA": "m2_L", "gd_A": "g1_L + g2_L",
     "r_A": "(g1_L + g2_L)/g2_L", "g_dA": "g2_L", "r_unc": "g1_L/g2_L"},
]
REF = rA * (Y - mA) + mdA - theta


def _laws():
    return law_family(["L", "A", "Y"], {"L": [0, 1], "A": [0, 1, 2], "Y": [0, 1, 2]}, [801, 802, 803])


def _g(L, a, l):
    return L.cond_E(lambda o: 1.0 if o["A"] == a else 0.0, L=l)


def _m(L, a, l):
    return L.cond_E(lambda o: o["Y"], A=a, L=l)


def _theta(L):
    return sum(L.prob(L=l, A=a) * _m(L, D[a], l) for l in L.values("L") for a in (0, 1, 2))


def _atoms(L, o):
    l, a = o["L"], o["A"]
    g = {k: _g(L, k, l) for k in (0, 1, 2)}
    m = {k: _m(L, k, l) for k in (0, 1, 2)}
    gd = {0: 0.0, 1: g[0], 2: g[1] + g[2]}[a]
    unc = {0: 0.0, 1: g[0] / g[1], 2: g[1] / g[2]}[a]
    return {"Y": o["Y"], "A": a, "g0_L": g[0], "g1_L": g[1], "g2_L": g[2], "m0_L": m[0], "m1_L": m[1],
            "m2_L": m[2], "g_A": g[a], "m_A": m[a], "m_dA": m[D[a]], "gd_A": gd, "r_A": gd / g[a],
            "g_dA": g[D[a]], "r_unc": unc, "theta": _theta(L)}


CASE = CaseRef(
    original_id="E01_lmtp_single_time", family="E_modern", category="EIF_POSITIVE",
    title="LMTP, single time point, capped shift",
    atoms=[obs("Y", "outcome"), obs("A", "exposure in {0,1,2}", support=[0, 1, 2]),
           nui("g0_L", "g(0|L) = P(A=0|L)", r"g(0 \mid L)", r"P(A=0 \mid L)"),
           nui("g1_L", "g(1|L) = P(A=1|L)", r"g(1 \mid L)", r"P(A=1 \mid L)"),
           nui("g2_L", "g(2|L) = P(A=2|L)", r"g(2 \mid L)", r"P(A=2 \mid L)"),
           nui("m0_L", "m(0,L) = E[Y|A=0,L]", r"m(0,L)", r"E[Y \mid A=0, L]"),
           nui("m1_L", "m(1,L) = E[Y|A=1,L]", r"m(1,L)", r"E[Y \mid A=1, L]"),
           nui("m2_L", "m(2,L) = E[Y|A=2,L]", r"m(2,L)", r"E[Y \mid A=2, L]"),
           nui("g_A", "g(A|L) at the observed A", r"g(A \mid L)", r"P(A=a \mid L)"),
           nui("m_A", "m(A,L) = E[Y | A, L] at the observed A", r"m(A,L)", r"E[Y \mid A, L]"),
           nui("m_dA", "m(d(A),L) at the observed A", r"m(d(A),L)", r"E[Y \mid A=d(A), L]"),
           nui("gd_A", "g^d(A|L) = sum_s 1{d(s)=A} g(s|L)", r"g^d(A \mid L)",
               r"\sum_{s} \mathbb{1}\{d(s)=A\} g(s \mid L)"),
           nui("r_A", "r(A,L) = g^d(A|L)/g(A|L)", r"r(A,L)", r"\frac{g^d(A \mid L)}{g(A \mid L)}"),
           nui("g_dA", "g(d(A)|L) (wrong answers only)", r"g(d(A) \mid L)", r"P(A=d(A) \mid L)"),
           nui("r_unc", "uncapped ratio (wrong answers only)", r"\tilde r(A,L)", r"\frac{g(A-1 \mid L)}{g(A \mid L)}"),
           tgt("theta", "theta = E[m(d(A), L)]", r"\theta", def_latex=r"E[m(d(A),L)]")],
    reference=REF,
    reference_latex=r"r_P(A, L)\{Y - m_P(A, L)\} + m_P(d(A), L) - \theta(P)",
    centered=True, target=["theta"],
    cells_spec=CELLS,
    identities=[ident_expr("pmf_sums_to_one", "g(2|L) = 1 - g(0|L) - g(1|L)", {g2: 1 - g0 - g1})],
    controls=[
        ctrl("ipw_fixed_arm_weight", OTHER_ERROR, "1/g(A|L) in place of g^d/g", (Y - mA) / gA + mdA - theta),
        ctrl("forward_ratio", OTHER_ERROR, "g(d(A)|L)/g(A|L)", gfw / gA * (Y - mA) + mdA - theta),
        ctrl("uncapped_top_ratio", OTHER_ERROR, "r(2,l) = g(1|l)/g(2|l)", runc * (Y - mA) + mdA - theta),
        ctrl("plugin_only", MISSING_TERM, "m(d(A),L) - theta", mdA - theta),
        ctrl("uncentered", CENTERING_ERROR, "omits -theta", REF + theta),
        ctrl("known_g_projection", WRONG_MODEL, "g treated as known: E[m(d(A),L)|L] in place of m(d(A),L)",
             rA * (Y - mA) + (g0 * m1 + g1 * m2 + g2 * m2) - theta),
        no_eif("spurious_obstruction"),
    ],
    oracle=NumericOracle(True, "A discrete, L finite: in the model", _laws, _theta, _atoms),
    audit="Agrees with literature_eif E_modern.E01_REFERENCE and the case record.",
    literature_reference="benchmarks/literature_eif/references/E_modern.py:E01_REFERENCE",
)
