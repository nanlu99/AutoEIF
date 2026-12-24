"""B03_frangakis_mar_mean_typed: O = (Z, R, RY); Psi = E_Z[E(Y | R=1, Z)].

EIF = R (Y - mu1(Z)) / pi(Z) + mu1(Z) - Psi (same parameter as B02, Z notation).
Audit: literature_eif B03 REFERENCE (agrees). Oracle in_model as for B02.
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, no_eif, nui, obs, tgt
from ._mar import e_prop, mar_laws, mar_mean, y_reg

Y, R, mu, pi, psi = S("Y", "R", "mu1_Z", "pi_Z", "psi")

REF = R * (Y - mu) / pi + mu - psi

CASE = CaseRef(
    original_id="B03_frangakis_mar_mean_typed", family="B_luedtke", category="EIF_POSITIVE",
    title="MAR mean (typed restatement)",
    atoms=[obs("Y", "the outcome (observed when R = 1)"),
           obs("R", "observation indicator R in {0,1}", support=[0, 1]),
           nui("mu1_Z", "mu1(Z) = E(Y | R = 1, Z)", r"\mu_1(Z)", r"E[Y \mid R=1, Z]", alt=r"m(Z)"),
           nui("pi_Z", "pi(Z) = P(R = 1 | Z)", r"\pi(Z)", r"P(R=1 \mid Z)", alt=r"e(Z)"),
           tgt("psi", "Psi(P) = E_Z[E(Y | R=1, Z)]", r"\psi", def_latex=r"E[\mu_1(Z)]")],
    reference=REF, reference_latex=r"\frac{R\{Y - \mu_1(Z)\}}{\pi(Z)} + \mu_1(Z) - \Psi(P)",
    centered=True, target=["psi"],
    controls=[
        ctrl("ipw_only", MISSING_TERM, "RY/pi - Psi", R * Y / pi - psi),
        ctrl("outcome_regression_only", MISSING_TERM, "mu1(Z) - Psi", mu - psi),
        ctrl("uncentered_aipw", CENTERING_ERROR, "without -Psi", REF + psi),
        ctrl("inverted_weight", OTHER_ERROR, "R pi (Y - mu1) + mu1 - Psi", R * pi * (Y - mu) + mu - psi),
        ctrl("full_data_Y_minus_EY", WRONG_MODEL, "Y - Psi (uses unobserved Y)", Y - psi),
        no_eif(),
    ],
    oracle=NumericOracle(True, "case record: Z of any type, so finite-support Z is in the model",
                         lambda: mar_laws("Z"), lambda L: mar_mean(L, "Z"),
                         lambda L, o: {"Y": o["Y"], "R": o["R"], "mu1_Z": y_reg(L, o["Z"], "Z"),
                                       "pi_Z": e_prop(L, o["Z"], "Z"), "psi": mar_mean(L, "Z")}),
    audit="Agrees with literature_eif B03 REFERENCE.",
    literature_reference="benchmarks/literature_eif/references/B03_frangakis_mar_mean_typed.py:REFERENCE",
)
