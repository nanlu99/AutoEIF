"""A08_cdf_at_point: Psi(P) = F(y0) = P(Y <= y0), y0 = 1/2. EIF = 1{Y <= y0} - F(y0).

Audit: literature_eif A_classical.CDF_AT = IND_Yle - F_at (agrees).
The indicators 1{Y <= y0} and 1{Y < y0} are {0,1}-valued functions of the
observation, treated as binary observed atoms (support cells).
"""
from ._base import CENTERING_ERROR, OTHER_ERROR, CaseRef, NumericOracle
from ._common import S, ctrl, law_family, no_eif, nui, obs, tgt

I, Ilt, F, f0 = S("I_le", "I_lt", "F", "f_y0")
Y0 = 0.5


def _laws():
    # atoms at y0 are allowed by the model; the oracle uses the integer support {0,1,2,3}
    return law_family(["Y"], {"Y": [0, 1, 2, 3]}, [221, 222, 223])


def _F(L):
    return L.E(lambda o: 1.0 if o["Y"] <= Y0 else 0.0)


CASE = CaseRef(
    original_id="A08_cdf_at_point", family="A_classical", category="EIF_POSITIVE",
    title="CDF at a point",
    atoms=[obs("I_le", "the indicator 1{Y <= y0} at the observation", r"\mathbb{1}\{Y \le y_0\}",
               support=[0, 1], alt=r"I(Y \leq y_0)"),
           obs("I_lt", "the indicator 1{Y < y0} (appears only in wrong answers)", r"\mathbb{1}\{Y < y_0\}",
               support=[0, 1]),
           tgt("F", "Psi(P) = F(y0) = P(Y <= y0)", r"F(y_0)", def_latex=r"P(Y \le y_0)",
               forms=[r"F_P(y_0)", r"P(Y\leq y_0)"]),
           nui("f_y0", "a density of Y at y0 (appears only in wrong answers)", r"f(y_0)", r"\frac{dF}{dy}(y_0)")],
    reference=I - F, reference_latex=r"\mathbb{1}\{Y \le y_0\} - P(Y \le y_0)", centered=True,
    target=["F"],
    controls=[
        ctrl("uncentered_indicator", CENTERING_ERROR, "1{Y<=y0} without centring", I),
        ctrl("strict_inequality", OTHER_ERROR, "1{Y < y0} - F(y0)", Ilt - F),
        ctrl("quantile_confusion_density_weight", OTHER_ERROR, "(1{Y<=y0} - F(y0))/f(y0)", (I - F) / f0),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric; finite laws in the model (y0 = 1/2)",
                         _laws, _F,
                         lambda L, o: {"I_le": 1.0 if o["Y"] <= Y0 else 0.0,
                                       "I_lt": 1.0 if o["Y"] < Y0 else 0.0, "F": _F(L),
                                       "f_y0": 2.0}),  # arbitrary: no density exists on a finite law
    audit=("Agrees with literature_eif A_classical.CDF_AT. Note: on the oracle's integer support "
           "1{Y<y0} = 1{Y<=y0} (no atom at 1/2), so strict_inequality is refuted symbolically "
           "(distinct atoms), not numerically."),
    literature_reference="benchmarks/literature_eif/references/A_classical.py:CDF_AT",
)

# v5: the packet fixes y_0 = 1/2 (a constant that does not depend on P), so the answer's spelling
# with the number is the same indicator / the same target (checked mechanically by definition_key).
_A = {a.name: a for a in CASE.atoms}
_A["I_le"].def_forms += [r"\mathbb{1}\{Y \le 1/2\}"]
_A["I_lt"].def_forms += [r"\mathbb{1}\{Y < 1/2\}"]
_A["F"].def_forms += [r"F(1/2)", r"P(Y \le 1/2)", r"E[\mathbb{1}\{Y \le 1/2\}]"]
