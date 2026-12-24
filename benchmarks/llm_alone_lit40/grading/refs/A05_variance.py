"""A05_variance: Psi(P) = Var_P(Y). EIF = (Y - mu)^2 - Var_P(Y).

Audit: literature_eif A_classical.VARIANCE = (Y-E_Y)^2 - (E_Y2 - E_Y^2) (agrees;
written there in raw moments, here with sigma2 and the identity sigma2 = m2 - mu^2).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, SIGN_ERROR, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, no_eif, nui, obs, tgt
from ._univariate import moment, uni_laws

Y, sigma2, mu, m2 = S("Y", "sigma2", "mu", "m2")

CASE = CaseRef(
    original_id="A05_variance", family="A_classical", category="EIF_POSITIVE", title="Variance",
    atoms=[obs("Y", "the observed real-valued outcome"),
           tgt("sigma2", "Psi(P) = Var_P(Y)", r"\sigma^2", def_latex=r"\mathrm{Var}(Y)",
               alt=r"\psi", forms=[r"\mathrm{Var}_P(Y)", r"Var(Y)", r"E[(Y-\mu)^2]"]),
           nui("mu", "E_P[Y]", r"\mu", r"E[Y]"),
           nui("m2", "E_P[Y^2]", r"m_2", r"E[Y^2]")],
    reference=(Y - mu)**2 - sigma2, reference_latex=r"(Y-\mu)^2 - \sigma^2", centered=True,
    target=["sigma2"],
    identities=[ident_expr("variance_raw_moments", "Var_P(Y) = E_P[Y^2] - (E_P[Y])^2 (definition)",
                           {sigma2: m2 - mu**2})],
    controls=[
        ctrl("uncentered_square", CENTERING_ERROR, "(Y - mu)^2 without -Var", (Y - mu)**2),
        ctrl("missing_mean_term_Y2_minus_EY2", MISSING_TERM,
             "Y^2 - E Y^2: drops the -2 mu (Y - mu) term from differentiating (E Y)^2", Y**2 - m2),
        ctrl("sign_flipped_mean_term", SIGN_ERROR, "Y^2 - E Y^2 + 2 mu (Y - mu)",
             Y**2 - m2 + 2 * mu * (Y - mu)),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric; finite laws in the model", uni_laws,
                         lambda L: moment(L, 2) - moment(L, 1)**2,
                         lambda L, o: {"Y": o["Y"], "mu": moment(L, 1), "m2": moment(L, 2),
                                       "sigma2": moment(L, 2) - moment(L, 1)**2}),
    audit="Agrees with literature_eif A_classical.VARIANCE.",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:VARIANCE",
)
