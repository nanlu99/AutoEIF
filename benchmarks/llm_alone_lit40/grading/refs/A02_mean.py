"""A02_mean: Psi(P) = E_P[Y] on the nonparametric model. EIF = Y - E_P[Y].

Audit: literature_eif/references/A02_mean.py REFERENCE = Y - E_Y (agrees).
"""
from ._base import CENTERING_ERROR, OTHER_ERROR, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, no_eif, nui, obs, tgt
from ._univariate import moment, uni_laws

Y, psi, sigma2, m2 = S("Y", "psi", "sigma2", "m2")

CASE = CaseRef(
    original_id="A02_mean", family="A_classical", category="EIF_POSITIVE", title="Mean E[Y]",
    atoms=[obs("Y", "the observed real-valued outcome"),
           tgt("psi", "Psi(P) = E_P[Y], the target (the mean of Y)", r"\psi", def_latex=r"E[Y]",
               alt=r"\mu", forms=[r"E_P[Y]", r"\mu_P"]),
           nui("sigma2", "Var_P(Y) (appears only in wrong answers)", r"\sigma^2", r"\mathrm{Var}(Y)"),
           nui("m2", "E_P[Y^2]", r"m_2", r"E[Y^2]")],
    reference=Y - psi, reference_latex=r"Y - E_P[Y]", centered=True, target=["psi"],
    identities=[ident_expr("variance_raw_moments", "Var(Y) = E[Y^2] - (E Y)^2", {sigma2: m2 - psi**2})],
    controls=[
        ctrl("uncentered_Y", CENTERING_ERROR, "Y without the -E[Y] centring", Y),
        ctrl("variance_scaled_Y_minus_EY", OTHER_ERROR, "(Y - E Y)/Var(Y)", (Y - psi) / sigma2),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric; finite laws with E Y^2 < inf are in the model",
                         uni_laws, lambda L: moment(L, 1),
                         lambda L, o: {"Y": o["Y"], "psi": moment(L, 1), "m2": moment(L, 2),
                                       "sigma2": moment(L, 2) - moment(L, 1) ** 2}),
    audit="Agrees with literature_eif A02_mean.REFERENCE and the case record.",
    literature_reference="benchmarks/literature_eif/references/A02_mean.py:REFERENCE",
)
