"""A03_second_moment: Psi(P) = E_P[Y^2]. EIF = Y^2 - E_P[Y^2].

Audit: literature_eif A_classical.SECOND_MOMENT = Y**2 - E_Y2 (agrees).
"""
from ._base import CENTERING_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, no_eif, nui, obs, tgt
from ._univariate import moment, uni_laws

Y, psi, mu, sigma2 = S("Y", "psi", "mu", "sigma2")

CASE = CaseRef(
    original_id="A03_second_moment", family="A_classical", category="EIF_POSITIVE",
    title="Second moment E[Y^2]",
    atoms=[obs("Y", "the observed real-valued outcome"),
           tgt("psi", "Psi(P) = E_P[Y^2]", r"\psi", def_latex=r"E[Y^2]", alt=r"m_2", forms=[r"E_P[Y^2]"]),
           nui("mu", "E_P[Y]", r"\mu", r"E[Y]"),
           nui("sigma2", "Var_P(Y) (appears only in wrong answers)", r"\sigma^2", r"\mathrm{Var}(Y)")],
    reference=Y**2 - psi, reference_latex=r"Y^2 - E_P[Y^2]", centered=True, target=["psi"],
    identities=[ident_expr("variance_raw_moments", "Var(Y) = E[Y^2] - (E Y)^2", {sigma2: psi - mu**2})],
    controls=[
        ctrl("uncentered_Y2", CENTERING_ERROR, "Y^2 without centring", Y**2),
        ctrl("squared_mean_delta_2mu_Y_minus_mu", WRONG_MODEL, "2 mu (Y - mu): IF of (E Y)^2",
             2 * mu * (Y - mu)),
        ctrl("variance_eif", WRONG_MODEL, "(Y - mu)^2 - Var(Y): the variance's EIF",
             (Y - mu)**2 - sigma2),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric; finite laws in the model", uni_laws,
                         lambda L: moment(L, 2),
                         lambda L, o: {"Y": o["Y"], "psi": moment(L, 2), "mu": moment(L, 1),
                                       "sigma2": moment(L, 2) - moment(L, 1) ** 2}),
    audit="Agrees with literature_eif A_classical.SECOND_MOMENT.",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:SECOND_MOMENT",
)
