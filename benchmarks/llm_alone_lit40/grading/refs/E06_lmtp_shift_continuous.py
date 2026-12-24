"""E06_lmtp_shift_continuous: O = (L, A, Y), A with a conditional Lebesgue density;
theta = E[m(A + delta, L)].

EIF = g(A-delta|L)/g(A|L) {Y - m(A,L)} + m(A+delta,L) - theta.
Audit: literature_eif E_modern.E06_REFERENCE (agrees).
Numeric oracle: none (the model requires a continuous exposure; a finite law is
outside the model and a lattice shift breaks the support condition). Symbolic only.
"""
from ._base import CENTERING_ERROR, OTHER_ERROR, WRONG_MODEL, CaseRef
from ._common import S, ctrl, ident_expr, no_eif, nui, obs, tgt

Y, gA, gAm, gAp, mA, mAd, r, mbar, theta = S("Y", "g_A", "g_Amd", "g_Apd", "m_A", "m_Apd", "r_AL",
                                             "mbar_L", "theta")
REF = gAm / gA * (Y - mA) + mAd - theta

CASE = CaseRef(
    original_id="E06_lmtp_shift_continuous", family="E_modern", category="EIF_POSITIVE",
    title="Additive shift of a continuous exposure",
    atoms=[obs("Y", "outcome"),
           nui("g_A", "g(A|L): conditional density of A at the observed (A, L)", r"g(A \mid L)", r"\frac{dP_{A \mid L}}{da}(A)"),
           nui("g_Amd", "g(A - delta|L)", r"g(A-\delta \mid L)", r"\frac{dP_{A \mid L}}{da}(A-\delta)"),
           nui("g_Apd", "g(A + delta|L) (wrong answers only)", r"g(A+\delta \mid L)", r"\frac{dP_{A \mid L}}{da}(A+\delta)"),
           nui("m_A", "m(A,L) = E[Y|A,L]", r"m(A,L)", r"E[Y \mid A, L]"),
           nui("m_Apd", "m(A+delta, L)", r"m(A+\delta,L)", r"E[Y \mid A=A+\delta, L]"),
           nui("r_AL", "r(A,L) = g(A-delta|L)/g(A|L)", r"r(A,L)", r"\frac{g(A-\delta \mid L)}{g(A \mid L)}"),
           nui("mbar_L", "E[m(A+delta,L)|L] (wrong answers only)", r"\bar m(L)", r"E[m(A+\delta,L) \mid L]"),
           tgt("theta", "theta = E[m(A+delta, L)]", r"\theta", def_latex=r"E[m(A+\delta,L)]")],
    reference=REF,
    reference_latex=r"\frac{g_P(A-\delta\mid L)}{g_P(A\mid L)}\{Y - m_P(A,L)\} + m_P(A+\delta,L) - \theta(P)",
    centered=True, target=["theta"],
    identities=[ident_expr("density_ratio", "r(A,L) = g(A-delta|L)/g(A|L) (definition)", {r: gAm / gA})],
    controls=[
        ctrl("inverse_density_weight", OTHER_ERROR, "1/g(A|L)", (Y - mA) / gA + mAd - theta),
        ctrl("wrong_direction_ratio", OTHER_ERROR, "g(A+delta|L)/g(A|L)", gAp / gA * (Y - mA) + mAd - theta),
        ctrl("plugin_at_observed_exposure", OTHER_ERROR, "m(A,L) in the plug-in term",
             gAm / gA * (Y - mA) + mA - theta),
        ctrl("known_g_projection", WRONG_MODEL, "g treated as known", gAm / gA * (Y - mA) + mbar - theta),
        ctrl("uncentered", CENTERING_ERROR, "omits -theta", REF + theta),
        no_eif("spurious_obstruction"),
    ],
    oracle=None,
    audit="Agrees with literature_eif E_modern.E06_REFERENCE and the case record.",
    literature_reference="benchmarks/literature_eif/references/E_modern.py:E06_REFERENCE",
)
