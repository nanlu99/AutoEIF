"""A09_quantile: Psi(P) = F^{-1}(1/3), density f positive and continuous at q.

EIF = (1/3 - 1{Y <= q}) / f(q).

Audit: literature_eif A_classical.QUANTILE = -(IND_Yle - tau)/f_at_q (agrees, tau = 1/3
per the case record). Numeric oracle: the model requires a density at the
quantile, so finite laws are OUTSIDE the model; no finite-law oracle is
attached (symbolic only; a non-equivalent, non-control answer routes to review).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, SIGN_ERROR, CaseRef
from ._common import S, const, ctrl, no_eif, nui, obs, tgt

I, q, f, tau = S("I_le", "q", "f_q", "tau")

CASE = CaseRef(
    original_id="A09_quantile", family="A_classical", category="EIF_POSITIVE", title="Quantile",
    atoms=[obs("I_le", "the indicator 1{Y <= q_P} at the observation", r"\mathbb{1}\{Y \le q_P\}",
               support=[0, 1], alt=r"I(Y \leq q)"),
           tgt("q", "Psi(P) = q_P = F^{-1}(1/3)", r"q_P", def_latex=r"F^{-1}(1/3)",
               forms=[r"F_P^{-1}(1/3)", r"q", r"\xi"]),
           nui("f_q", "f_P(q_P), the Lebesgue density of Y at the quantile", r"f_P(q_P)",
               r"\frac{dF_P}{dy}(q_P)", forms=[r"\frac{dF}{dy}(q_P)"]),
           const("tau", "the fixed quantile level 1/3", r"\tau", "1/3")],
    reference=(tau - I) / f, reference_latex=r"\frac{1/3 - \mathbb{1}\{Y \le q_P\}}{f_P(q_P)}",
    centered=True, target=["q"],
    controls=[
        ctrl("sign_flipped_quantile", SIGN_ERROR, "(1{Y<=q} - 1/3)/f(q)", (I - tau) / f),
        ctrl("missing_density", MISSING_TERM, "1/3 - 1{Y<=q} without 1/f(q)", tau - I),
        ctrl("uncentered_indicator_over_density", CENTERING_ERROR, "-1{Y<=q}/f(q)", -I / f),
        no_eif(),
    ],
    oracle=None,
    audit="Agrees with literature_eif A_classical.QUANTILE (tau = 1/3).",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:QUANTILE",
)
