"""A10_mar_mean: O = (Z, R, RY), Psi = E_Z[E(Y | R=1, Z)].

EIF = R/pi(Z) (Y - mu(Z)) + mu(Z) - Psi,  pi(Z) = P(R=1|Z), mu(Z) = E[Y|R=1,Z].
Audit: literature_eif A_classical.MAR_MEAN (agrees). Case record: Z of any type,
so finite-support laws are in the model.
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, no_eif, nui, obs, tgt
from ._mar import e_prop, mar_laws, mar_mean, y_reg

Y, R, pi, mu, psi = S("Y", "R", "pi_Z", "mu_Z", "psi")

CASE = CaseRef(
    original_id="A10_mar_mean", family="A_classical", category="EIF_POSITIVE",
    title="Mean outcome under MAR",
    atoms=[obs("Y", "the outcome (observed when R = 1)"),
           obs("R", "the observation indicator R in {0,1}", support=[0, 1], alt=r"\mathbb{1}\{R=1\}"),
           nui("pi_Z", "pi(Z) = P(R = 1 | Z) at the observed Z", r"\pi(Z)", r"P(R=1 \mid Z)", alt=r"e(Z)"),
           nui("mu_Z", "mu(Z) = E[Y | R = 1, Z] at the observed Z", r"\mu(Z)", r"E[Y \mid R=1, Z]",
               alt=r"m(Z)"),
           tgt("psi", "Psi(P) = E_Z[E(Y | R=1, Z)]", r"\psi", def_latex=r"E[\mu(Z)]")],
    reference=R / pi * (Y - mu) + mu - psi,
    reference_latex=r"\frac{R}{P(R=1 \mid Z)}\{Y - \mu(Z)\} + \mu(Z) - \Psi(P)",
    centered=True, target=["psi"],
    controls=[
        ctrl("ipw_only", MISSING_TERM, "RY/pi(Z) - Psi", R * Y / pi - psi),
        ctrl("outcome_regression_only", MISSING_TERM, "mu(Z) - Psi", mu - psi),
        ctrl("uncentered_aipw", CENTERING_ERROR, "AIPW without -Psi", R / pi * (Y - mu) + mu),
        ctrl("inverted_weight", OTHER_ERROR, "R pi(Z)(Y - mu) + mu - Psi", R * pi * (Y - mu) + mu - psi),
        ctrl("full_data_Y_minus_EY", WRONG_MODEL, "Y - Psi (uses unobserved Y)", Y - psi),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric; Z of any type, so finite-support Z is in the model",
                         lambda: mar_laws("Z"), lambda L: mar_mean(L, "Z"),
                         lambda L, o: {"Y": o["Y"], "R": o["R"], "pi_Z": e_prop(L, o["Z"], "Z"),
                                       "mu_Z": y_reg(L, o["Z"], "Z"), "psi": mar_mean(L, "Z")}),
    audit="Agrees with literature_eif A_classical.MAR_MEAN and the case record.",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:MAR_MEAN",
)
