"""E08_stochastic_dose_response: O = (L, A, Y), A continuous on [a_min, a_max];
psi = int int mu(l,a) P_L(dl) varpi(a) da, varpi the marginal density of A.

EIF = varpi(A)/pi(A|L) {Y - mu(L,A)} + int mu(l,A) P_L(dl) + int mu(L,a) varpi(a) da - 2 psi.
Audit: literature_eif E_modern.E08_REFERENCE (= ... - 2 psi; agrees).
Numeric oracle: a discrete-A analogue (same functional with pmfs) is attached
with in_model=False -- finite laws are outside the continuous-treatment model,
so agreement there is NUMERICAL support only.
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, law_family, no_eif, nui, obs, tgt

Y, vp, pi, mu, TA, TL, ipi, psi = S("Y", "varpi_A", "pi_AL", "mu_LA", "T_A", "T_L", "intpi_A", "psi")
REF = vp / pi * (Y - mu) + TA + TL - 2 * psi
XI = vp / pi * (Y - mu) + TA


def _laws():
    return law_family(["L", "A", "Y"], {"L": [0, 1], "A": [0, 1, 2], "Y": [0, 1, 2]}, [841, 842, 843])


def _mu(L, l, a):
    return L.cond_E(lambda o: o["Y"], L=l, A=a)


def _psi(L):
    return sum(L.prob(L=l) * L.prob(A=a) * _mu(L, l, a) for l in L.values("L") for a in L.values("A"))


def _atoms(L, o):
    l, a = o["L"], o["A"]
    return {"Y": o["Y"], "varpi_A": L.prob(A=a), "pi_AL": L.prob(A=a, L=l) / L.prob(L=l),
            "mu_LA": _mu(L, l, a), "T_A": sum(L.prob(L=k) * _mu(L, k, a) for k in L.values("L")),
            "T_L": sum(L.prob(A=k) * _mu(L, l, k) for k in L.values("A")), "intpi_A": L.prob(A=a),
            "psi": _psi(L)}


CASE = CaseRef(
    original_id="E08_stochastic_dose_response", family="E_modern", category="EIF_POSITIVE",
    title="Stochastic dose-response (marginal-redraw intervention)",
    atoms=[obs("Y", "outcome"),
           nui("varpi_A", "varpi(A): marginal density of A at the observed A", r"\varpi(A)", r"\frac{dP_A}{da}(A)",
               forms=[r"\int \pi(A \mid l)\,P_L(dl)"]),
           nui("pi_AL", "pi(A|L): conditional density of A given L", r"\pi(A \mid L)", r"\frac{dP_{A \mid L}}{da}(A)"),
           nui("mu_LA", "mu(L,A) = E[Y|L,A]", r"\mu(L,A)", r"E[Y \mid L, A]"),
           nui("T_A", "int mu(l,A) P_L(dl)", r"\int \mu(l,A)\,P_L(dl)", r"\int \mu(l,A)\,P_L(dl)"),
           nui("T_L", "int mu(L,a) varpi(a) da", r"\int \mu(L,a)\varpi(a)\,da", r"\int \mu(L,a)\varpi(a)\,da"),
           nui("intpi_A", "int pi(A|l) P_L(dl) (= varpi(A))", r"\int \pi(A \mid l)\,P_L(dl)",
               r"\int \pi(A \mid l)\,P_L(dl)"),
           tgt("psi", "psi(P)", r"\psi")],
    reference=REF,
    reference_latex=(r"\frac{\varpi_P(A)}{\pi_P(A\mid L)}\{Y-\mu_P(L,A)\} + \int\mu_P(l,A)P_L(dl) + "
                     r"\int\mu_P(L,a)\varpi_P(a)da - 2\psi(P)"),
    centered=True, target=["psi"],
    identities=[ident_expr("marginal_density", "int pi(A|l) P_L(dl) = varpi(A) (marginal of A)", {ipi: vp})],
    controls=[
        ctrl("fixed_varpi_missing_term", WRONG_MODEL, "varpi treated as known: drops int mu(l,A)dP_L - psi",
             REF - TA + psi),
        ctrl("missing_PL_term", MISSING_TERM, "drops int mu(L,a)varpi(a)da - psi", REF - TL + psi),
        ctrl("xi_uncentered_as_eif", CENTERING_ERROR, "the pseudo-outcome xi", XI),
        ctrl("xi_minus_psi_only", MISSING_TERM, "xi - psi", XI - psi),
        ctrl("weight_missing_varpi", OTHER_ERROR, "1/pi(A|L) weight", (Y - mu) / pi + TA + TL - 2 * psi),
        no_eif("spurious_obstruction"),
    ],
    oracle=NumericOracle(False, "discrete-A analogue: finite laws are OUTSIDE the continuous model", _laws,
                         _psi, _atoms),
    audit="Agrees with literature_eif E_modern.E08_REFERENCE and the case record.",
    literature_reference="benchmarks/literature_eif/references/E_modern.py:E08_REFERENCE",
)
