"""A13_iterated_mean: O = (Y, Z), Psi = E[E[Y | Z]] = E[Y]. EIF = Y - Psi.

Audit: literature_eif A_classical (MEAN reused for A13; agrees). An answer that
writes (Y - E[Y|Z]) + (E[Y|Z] - Psi) is algebraically identical.
"""
from ._base import CENTERING_ERROR, MISSING_TERM, CaseRef, NumericOracle
from ._common import S, ctrl, law_family, no_eif, nui, obs, tgt

Y, mu, psi = S("Y", "mu_Z", "psi")


def _laws():
    return law_family(["Z", "Y"], {"Z": [0, 1, 2], "Y": [0, 1, 2]}, [501, 502, 503])


def _psi(L):
    return sum(L.prob(Z=z) * L.cond_E(lambda o: o["Y"], Z=z) for z in L.values("Z"))


CASE = CaseRef(
    original_id="A13_iterated_mean", family="A_classical", category="EIF_POSITIVE", title="Iterated mean",
    atoms=[obs("Y", "the outcome"),
           nui("mu_Z", "E[Y | Z] at the observed Z", r"\mu(Z)", r"E[Y \mid Z]", alt=r"m(Z)"),
           tgt("psi", "Psi(P) = E[E[Y|Z]] (= E[Y])", r"\psi", def_latex=r"E[E[Y \mid Z]]",
               forms=[r"E[Y]"])],
    reference=Y - psi, reference_latex=r"Y - E_P[Y]", centered=True, target=["psi"],
    controls=[
        ctrl("regression_only", MISSING_TERM, "E[Y|Z] - Psi", mu - psi),
        ctrl("residual_only", MISSING_TERM, "Y - E[Y|Z]", Y - mu),
        ctrl("uncentered_Y", CENTERING_ERROR, "Y without centring", Y),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric; finite laws in the model", _laws, _psi,
                         lambda L, o: {"Y": o["Y"], "mu_Z": L.cond_E(lambda q: q["Y"], Z=o["Z"]),
                                       "psi": _psi(L)}),
    audit="Agrees with literature_eif (A13 uses the MEAN reference).",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:MEAN",
)
