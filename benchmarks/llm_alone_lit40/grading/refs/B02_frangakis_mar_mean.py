"""B02_frangakis_mar_mean: D = (X, R, RY); tau(F) = int y(x) p(x) dx with p the
X-marginal of F itself.

EIF = R (Y - y(X)) / e(X) + y(X) - tau.
Audit: literature_eif B02 REFERENCE (agrees).
Oracle in_model: False (the case record states X continuous, so finite laws are
outside the model; the EIF formula itself holds for any X-marginal).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, no_eif, nui, obs, tgt
from ._mar import e_prop, mar_laws, mar_mean, y_reg

Y, R, y, e, tau = S("Y", "R", "y_X", "e_X", "tau")

REF = R * (Y - y) / e + y - tau

CASE = CaseRef(
    original_id="B02_frangakis_mar_mean", family="B_luedtke", category="EIF_POSITIVE",
    title="MAR mean (Frangakis et al.)",
    atoms=[obs("Y", "the outcome (observed when R = 1)"),
           obs("R", "selection indicator R in {0,1}", support=[0, 1]),
           nui("y_X", "y(X) = E(Y | R = 1, X)", r"y(X)", r"E[Y \mid R=1, X]", alt=r"\mu(X)"),
           nui("e_X", "e(X) = pr(R = 1 | X)", r"e(X)", r"P(R=1 \mid X)", alt=r"\pi(X)"),
           tgt("tau", "tau(F) = int y(x) p(x) dx", r"\tau", def_latex=r"\int y(x) p(x)\,dx")],
    reference=REF, reference_latex=r"\frac{R\{Y - y(X)\}}{e(X)} + y(X) - \tau", centered=True,
    target=["tau"],
    controls=[
        ctrl("ipw_only", MISSING_TERM, "RY/e - tau", R * Y / e - tau),
        ctrl("outcome_regression_only", MISSING_TERM, "y(X) - tau", y - tau),
        ctrl("uncentered_aipw", CENTERING_ERROR, "R(Y-y)/e + y without -tau", REF + tau),
        ctrl("missing_covariate_term_b01_style", WRONG_MODEL,
             "R(Y-y)/e: the B01 (fixed reference law) answer", R * (Y - y) / e),
        no_eif(),
    ],
    oracle=NumericOracle(False, "case record: X-marginal Lebesgue-a.c., so finite laws are OUTSIDE "
                         "the model (numerical evidence only)", mar_laws, mar_mean,
                         lambda L, o: {"Y": o["Y"], "R": o["R"], "y_X": y_reg(L, o["X"]),
                                       "e_X": e_prop(L, o["X"]), "tau": mar_mean(L)}),
    audit="Agrees with literature_eif B02 REFERENCE.",
    literature_reference="benchmarks/literature_eif/references/B02_frangakis_mar_mean.py:REFERENCE",
)
