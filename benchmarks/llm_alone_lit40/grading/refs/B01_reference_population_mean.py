"""B01_reference_population_mean: Z = (X, R, RY), X continuous; tau(F) = int y(x) dG0(x)
with G0 a FIXED KNOWN reference law with density p0.

EIF (Luedtke, Carone & van der Laan 2015, p. 876):
    R (Y - y(X)) / e(X) * p0(X) / p(X)
No y(X) - tau term (tau does not depend on the X-marginal of F) and no -tau
(already mean zero).

Audit: literature_eif B01 REFERENCE = I_R1 (Y - y_X)/e_X * p0_X/p_X (agrees).
Numeric oracle: the model requires X to have a Lebesgue density, so finite laws
are OUTSIDE the model. A discrete analogue (the B07 functional) is attached
with in_model=False: agreement there is NUMERICAL support only and a
refutation there routes to review.
"""
from ._base import CENTERING_ERROR, MISSING_TERM, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, known, no_eif, nui, obs, tgt
from ._mar import X_SUPPORT, e_prop, mar_laws, p_x, y_reg

Y, R, y, e, p, p0, w, tau = S("Y", "R", "y_X", "e_X", "p_X", "p0_X", "w_X", "tau")
G0 = {0: 0.5, 1: 0.3, 2: 0.2}


def _psi(L):
    return sum(G0[x] * y_reg(L, x) for x in X_SUPPORT)


def _atoms(L, o):
    x = o["X"]
    return {"Y": o["Y"], "R": o["R"], "y_X": y_reg(L, x), "e_X": e_prop(L, x), "p_X": p_x(L, x),
            "p0_X": G0[x], "w_X": G0[x] / p_x(L, x), "tau": _psi(L)}


REF = R * (Y - y) / e * (p0 / p)

CASE = CaseRef(
    original_id="B01_reference_population_mean", family="B_luedtke", category="EIF_POSITIVE",
    title="Reference-population mean (continuous X)",
    atoms=[obs("Y", "the outcome (observed when R = 1)"),
           obs("R", "second-phase selection indicator R in {0,1}", support=[0, 1]),
           nui("y_X", "y(X) = E_F(Y | R = 1, X) at the observed X", r"y(X)", r"E[Y \mid R=1, X]",
               alt=r"\mu(X)"),
           nui("e_X", "e(X) = pr_F(R = 1 | X) at the observed X", r"e(X)", r"P(R=1 \mid X)",
               alt=r"\pi(X)"),
           nui("p_X", "p(X): density of the X-marginal of F at the observed X", r"p(X)", r"\frac{dP_X}{dx}(X)",
               forms=[r"\frac{dP_X}{d\mu}(X)"]),
           known("p0_X", "p0(X): density of the FIXED KNOWN reference law G0 at the observed X",
                 r"p_0(X)", def_latex=r"\frac{dG_0}{d\mu}(X)", forms=[r"g_0(X)"]),
           nui("w_X", "w(X) = p0(X)/p(X), the density ratio", r"w(X)", r"\frac{p_0(X)}{p(X)}"),
           tgt("tau", "tau(F) = int y(x) dG0(x)", r"\tau(F)", def_latex=r"\int y(x)\,dG_0(x)")],
    reference=REF,
    reference_latex=r"\frac{r\{y - y(x)\}}{e(x)}\cdot\frac{p_0(x)}{p(x)}",
    centered=True, target=["tau"],
    identities=[ident_expr("density_ratio", "w(X) = p0(X)/p(X) (definition)", {w: p0 / p})],
    controls=[
        ctrl("zero_point_mass_gateaux", WRONG_MODEL,
             "0: the literal point-mass Gateaux derivative under Lebesgue X", 0 * Y),
        ctrl("frozen_weight_extra_term", WRONG_MODEL,
             "adds (p0/p) y(X) - tau: differentiates E[w(X) y(X)] with the weight w frozen",
             REF + p0 / p * y - tau),
        ctrl("frangakis_population_form", WRONG_MODEL,
             "R(Y - y)/e + y - tau: the EIF when G0 is F's own X-marginal (B02's answer)",
             R * (Y - y) / e + y - tau),
        ctrl("missing_density_ratio", MISSING_TERM, "R(Y - y)/e without p0/p", R * (Y - y) / e),
        ctrl("spurious_centering", CENTERING_ERROR, "subtracts tau from a mean-zero function", REF - tau),
        no_eif(),
    ],
    oracle=NumericOracle(False, "finite X is OUTSIDE the model (X must have a Lebesgue density); "
                         "discrete analogue with G0 pmf (0.5, 0.3, 0.2)", mar_laws, _psi, _atoms),
    audit="Agrees with literature_eif B01 REFERENCE and with the case record.",
    literature_reference="benchmarks/literature_eif/references/B01_reference_population_mean.py:REFERENCE",
)
