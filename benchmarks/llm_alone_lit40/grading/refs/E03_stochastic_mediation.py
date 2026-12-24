"""E03_stochastic_mediation: O = (W, A, Z, Y), A binary;
theta = int int sum_a Q(a,z,w) G(a|w) P(dz|w) P(dw),  G(a|w) = e^{delta a} g(a|w)/(g(0|w) + e^delta g(1|w)),
e^delta = 2 (fixed); P(dz|w) is the law of Z given W only.

EIF = G(A|W)/e(A|Z,W) {Y - Q(A,Z,W)} + G(A|W)/g(A|W) {phi(A,W) - sum_a phi(a,W) G(a|W)}
      + sum_a Q(a,Z,W) G(a|W) - theta,
e(a|z,w) = P(A=a|Z=z,W=w), phi(a,w) = E[Q(a,Z,W)|W=w].
Canonical atoms at the observation: Q1, Q0 = Q(a,Z,W); g1 = g(1|W); e1 = e(1|Z,W);
phi1, phi0 = phi(a,W); eps = e^delta = 2 (constant). Cells over A.
Audit: literature_eif E_modern.E03_NAMED_REFERENCE (agrees; Diaz & Hejazi Lemma 2).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, const, ctrl, law_family, no_eif, nui, obs, tgt

Y, A, Q1, Q0, g1, e1, p1, p0, t1, t0, eps, theta = S(
    "Y", "A", "Q1", "Q0", "g1_W", "e1_ZW", "phi1_W", "phi0_W", "phit1_W", "phit0_W", "eps", "theta")


def _build(phi1=p1, phi0=p0, outcome_w="e", centre="G", expo=True, gfac=True):
    den = eps * g1 + 1 - g1
    G1, G0 = eps * g1 / den, (1 - g1) / den
    GA = A * G1 + (1 - A) * G0
    gA = A * g1 + (1 - A) * (1 - g1)
    eA = A * e1 + (1 - A) * (1 - e1)
    QA = A * Q1 + (1 - A) * Q0
    phiA = A * phi1 + (1 - A) * phi0
    bar = phi1 * G1 + phi0 * G0 if centre == "G" else phi1 * g1 + phi0 * (1 - g1)
    w = GA / eA if outcome_w == "e" else GA / gA
    out = w * (Y - QA) + Q1 * G1 + Q0 * G0 - theta
    if expo:
        out += (GA / gA if gfac else 1) * (phiA - bar)
    return out


REF = _build()


def _laws():
    return law_family(["W", "A", "Z", "Y"], {"W": [0, 1], "A": [0, 1], "Z": [0, 1], "Y": [0, 1, 2]},
                      [821, 822, 823])


def _Q(L, a, z, w):
    return L.cond_E(lambda o: o["Y"], A=a, Z=z, W=w)


def _G1(g, e=2.0):
    return e * g / (e * g + 1 - g)


def _theta(L):
    tot = 0.0
    for w in L.values("W"):
        g = L.cond_E(lambda o: o["A"], W=w)
        for z in L.values("Z"):
            tot += L.prob(W=w, Z=z) * (_G1(g) * _Q(L, 1, z, w) + (1 - _G1(g)) * _Q(L, 0, z, w))
    return tot


def _atoms(L, o):
    w, z = o["W"], o["Z"]
    phi = {a: sum(L.cond_E(lambda q: 1.0 if q["Z"] == zz else 0.0, W=w) * _Q(L, a, zz, w)
                  for zz in L.values("Z")) for a in (0, 1)}
    phit = {a: sum(L.cond_E(lambda q: 1.0 if q["Z"] == zz else 0.0, W=w, A=a) * _Q(L, a, zz, w)
                   for zz in L.values("Z")) for a in (0, 1)}
    return {"Y": o["Y"], "A": o["A"], "Q1": _Q(L, 1, z, w), "Q0": _Q(L, 0, z, w),
            "g1_W": L.cond_E(lambda q: q["A"], W=w), "e1_ZW": L.cond_E(lambda q: q["A"], W=w, Z=z),
            "phi1_W": phi[1], "phi0_W": phi[0], "phit1_W": phit[1], "phit0_W": phit[0], "theta": _theta(L)}


CASE = CaseRef(
    original_id="E03_stochastic_mediation", family="E_modern", category="EIF_POSITIVE",
    title="Stochastic (tilted) intervention with a natural mediator",
    atoms=[obs("Y", "outcome"), obs("A", "binary exposure", support=[0, 1]),
           nui("Q1", "Q(1,Z,W) = E[Y|A=1,Z,W]", r"Q(1,Z,W)", r"E[Y \mid A=1, Z, W]"),
           nui("Q0", "Q(0,Z,W) = E[Y|A=0,Z,W]", r"Q(0,Z,W)", r"E[Y \mid A=0, Z, W]"),
           nui("g1_W", "g(1|W) = P(A=1|W)", r"g(1 \mid W)", r"P(A=1 \mid W)"),
           nui("e1_ZW", "e(1|Z,W) = P(A=1|Z,W)", r"e(1 \mid Z,W)", r"P(A=1 \mid Z, W)"),
           nui("phi1_W", "phi(1,W) = E[Q(1,Z,W)|W]", r"\varphi(1,W)", r"E[Q(1,Z,W) \mid W]"),
           nui("phi0_W", "phi(0,W) = E[Q(0,Z,W)|W]", r"\varphi(0,W)", r"E[Q(0,Z,W) \mid W]"),
           nui("phit1_W", "E[Q(1,Z,W)|A=1,W] (wrong answers only)", r"\tilde\varphi(1,W)",
               r"E[Q(1,Z,W) \mid A=1, W]"),
           nui("phit0_W", "E[Q(0,Z,W)|A=0,W] (wrong answers only)", r"\tilde\varphi(0,W)",
               r"E[Q(0,Z,W) \mid A=0, W]"),
           const("eps", "e^delta = 2", r"e^{\delta}", 2),
           tgt("theta", "theta(P)", r"\theta")],
    reference=REF,
    reference_latex=(r"\frac{G(A\mid W)}{e(A\mid Z,W)}\{Y - Q(A,Z,W)\} + \frac{G(A\mid W)}{g(A\mid W)}"
                     r"\{\varphi(A,W) - \sum_{a'}\varphi(a',W)G(a'\mid W)\} + \sum_a Q(a,Z,W)G(a\mid W) - \theta(P)"),
    centered=True, target=["theta"],
    controls=[
        ctrl("g_instead_of_e_outcome_weight", OTHER_ERROR, "outcome residual weighted by G/g",
             _build(outcome_w="g")),
        ctrl("lemma1_mtp_form", WRONG_MODEL, "exposure term without the G/g factor", _build(gfac=False)),
        ctrl("fixed_tilt_no_exposure_term", MISSING_TERM, "G treated as known: no exposure term",
             _build(expo=False)),
        ctrl("mediator_given_A", WRONG_MODEL, "phi computed with p(z|a,w)", _build(phi1=t1, phi0=t0)),
        ctrl("exposure_term_wrong_centering", OTHER_ERROR, "exposure term centred by the g-average",
             _build(centre="g")),
        ctrl("uncentered", CENTERING_ERROR, "omits -theta", REF + theta),
        no_eif("spurious_obstruction"),
    ],
    oracle=NumericOracle(True, "binary W, Z: finite laws in the model; e^delta = 2", _laws, _theta, _atoms),
    audit="Agrees with literature_eif E_modern.E03_NAMED_REFERENCE and the case record (binary middle term).",
    literature_reference="benchmarks/literature_eif/references/E_modern.py:E03_NAMED_REFERENCE",
)
