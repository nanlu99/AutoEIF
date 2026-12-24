"""B07_reference_population_mean_discrete: B01 with X on a known finite support
and G0 a fixed known pmf g0. EIF = R (Y - y(X)) / e(X) * g0(X) / p(X).

Audit: literature_eif B07 REFERENCE (agrees). Finite laws ARE in the model
(X discrete), so the oracle is in-model and a numeric refutation is decisive.
"""
from ._base import CENTERING_ERROR, MISSING_TERM, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, known, no_eif, nui, obs, tgt
from ._mar import X_SUPPORT, e_prop, mar_laws, p_x, y_reg

Y, R, y, e, p, g0, w, tau = S("Y", "R", "y_X", "e_X", "p_X", "g0_X", "w_X", "tau")
G0 = {0: 0.2, 1: 0.5, 2: 0.3}


def _psi(L):
    return sum(G0[x] * y_reg(L, x) for x in X_SUPPORT)


def _atoms(L, o):
    x = o["X"]
    return {"Y": o["Y"], "R": o["R"], "y_X": y_reg(L, x), "e_X": e_prop(L, x), "p_X": p_x(L, x),
            "g0_X": G0[x], "w_X": G0[x] / p_x(L, x), "tau": _psi(L)}


REF = R * (Y - y) / e * (g0 / p)

CASE = CaseRef(
    original_id="B07_reference_population_mean_discrete", family="B_luedtke", category="EIF_POSITIVE",
    title="Reference-population mean (discrete X)",
    atoms=[obs("Y", "outcome (observed when R = 1)"),
           obs("R", "selection indicator", support=[0, 1]),
           nui("y_X", "y(X) = E_F(Y | R=1, X)", r"y(X)", r"E[Y \mid R=1, X]", alt=r"\mu(X)"),
           nui("e_X", "e(X) = pr_F(R=1 | X)", r"e(X)", r"P(R=1 \mid X)", alt=r"\pi(X)"),
           nui("p_X", "p(X) = pr_F(X = x) at the observed X", r"p(X)", r"P(X=x)", forms=[r"P(X = X)"]),
           known("g0_X", "g0(X): the FIXED KNOWN reference pmf at the observed X", r"g_0(X)"),
           nui("w_X", "w(X) = g0(X)/p(X)", r"w(X)", r"\frac{g_0(X)}{p(X)}"),
           tgt("tau", "tau(F) = sum_x y(x) g0(x)", r"\tau(F)", def_latex=r"\sum_x y(x) g_0(x)")],
    reference=REF, reference_latex=r"\frac{r\{y - y(x)\}}{e(x)}\cdot\frac{g_0(x)}{p(x)}",
    centered=True, target=["tau"],
    identities=[ident_expr("pmf_ratio", "w(X) = g0(X)/p(X) (definition)", {w: g0 / p})],
    controls=[
        ctrl("frozen_weight_extra_term", WRONG_MODEL, "adds (g0/p) y(X) - tau (frozen weight)",
             REF + g0 / p * y - tau),
        ctrl("frangakis_population_form", WRONG_MODEL, "R(Y-y)/e + y - tau (B02's answer)",
             R * (Y - y) / e + y - tau),
        ctrl("missing_density_ratio", MISSING_TERM, "R(Y-y)/e without g0/p", R * (Y - y) / e),
        ctrl("spurious_centering", CENTERING_ERROR, "subtracts tau", REF - tau),
        ctrl("zero_point_mass_gateaux", WRONG_MODEL, "0", 0 * Y),
        no_eif(),
    ],
    oracle=NumericOracle(True, "X finite: finite laws are in the model; reference pmf g0 = (0.2, 0.5, 0.3)",
                         mar_laws, _psi, _atoms),
    audit="Agrees with literature_eif B07 REFERENCE.",
    literature_reference="benchmarks/literature_eif/references/B07_reference_population_mean_discrete.py:REFERENCE",
)
