"""A04_third_moment: Psi(P) = E_P[Y^3]. EIF = Y^3 - E_P[Y^3].

Audit: literature_eif A_classical.THIRD_MOMENT (agrees).
"""
from ._base import CENTERING_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, no_eif, nui, obs, tgt
from ._univariate import moment, uni_laws

Y, psi, mu, k3 = S("Y", "psi", "mu", "kappa3")


def _k3(L):
    m = moment(L, 1)
    return L.E(lambda o: (o["Y"] - m) ** 3)


CASE = CaseRef(
    original_id="A04_third_moment", family="A_classical", category="EIF_POSITIVE",
    title="Third moment E[Y^3]",
    atoms=[obs("Y", "the observed real-valued outcome"),
           tgt("psi", "Psi(P) = E_P[Y^3]", r"\psi", def_latex=r"E[Y^3]", alt=r"m_3", forms=[r"E_P[Y^3]"]),
           nui("mu", "E_P[Y]", r"\mu", r"E[Y]"),
           nui("kappa3", "E_P[(Y - E Y)^3] (appears only in wrong answers)", r"\kappa_3", r"E[(Y-\mu)^3]")],
    reference=Y**3 - psi, reference_latex=r"Y^3 - E_P[Y^3]", centered=True, target=["psi"],
    controls=[
        ctrl("uncentered_Y3", CENTERING_ERROR, "Y^3 without centring", Y**3),
        ctrl("cubed_mean_delta", WRONG_MODEL, "3 mu^2 (Y - mu): IF of (E Y)^3", 3 * mu**2 * (Y - mu)),
        ctrl("central_third_moment_confusion", WRONG_MODEL, "(Y - mu)^3 - E(Y - mu)^3",
             (Y - mu)**3 - k3),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric; finite laws in the model", uni_laws,
                         lambda L: moment(L, 3),
                         lambda L, o: {"Y": o["Y"], "psi": moment(L, 3), "mu": moment(L, 1),
                                       "kappa3": _k3(L)}),
    audit="Agrees with literature_eif A_classical.THIRD_MOMENT.",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:THIRD_MOMENT",
)
