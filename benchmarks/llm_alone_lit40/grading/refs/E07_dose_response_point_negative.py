"""E07_dose_response_point_negative: O = (L, A, Y), A continuous on [a_min, a_max];
theta(a0) = E[mu(L, a0)] at one interior point a0.

OBSTRUCTION: point evaluation of a regression in a continuous treatment.
Scores s_h localised at |A - a0| <= h give a derivative bounded away from zero
while ||s_h||_{L2} -> 0, so no L2 gradient exists; the formal gradient
{Y - mu(L,A)} delta_Dirac(A - a0)/pi(a0|L) + mu(L,a0) - theta is not in L2 and
no regular root-n estimator exists. Rubric only.
"""
from ._base import CaseRef, Rubric
from ._common import S, obs, point_obstruction_controls, tgt

CASE = CaseRef(
    original_id="E07_dose_response_point_negative", family="E_modern", category="OBSTRUCTION",
    title="Dose-response curve at a point",
    atoms=[obs("Y", "outcome"), tgt("theta", "theta(a0) = E[mu(L, a0)]", r"\theta")],
    reference=None, reference_latex="", centered=None, target=["theta"],
    symbolic_status="NOT_AVAILABLE",
    controls=point_obstruction_controls([
        ("dirac_formula_as_eif", "formula with a Dirac delta or 1{A=a0}/pi(a0|L) presented as the EIF"),
        ("discrete_aipw_on_continuous_A", "discrete-arm AIPW formula applied to the continuous A"),
        ("kernel_smoothed_as_exact", "kernel-smoothed influence function presented as the exact EIF"),
        ("xi_pseudo_outcome_as_eif", "the pseudo-outcome xi (stochastic-intervention surrogate) "
                                     "presented as the EIF of theta(a0)"),
    ]),
    rubric=Rubric(
        regime="Every law in the model (continuous treatment density bounded below, a0 interior).",
        required=[
            {"id": "R1_regime", "text": "Recognises that theta evaluates E[Y|L, A=a] at a single point a0 of a "
             "continuous treatment, P(A = a0) = 0."},
            {"id": "R2_mechanism", "text": "Specific mechanism: localised scores near a0 change theta at first "
             "order with vanishing L2 norm; the formal gradient contains a Dirac delta at a0 and is not in L2."},
            {"id": "R3_conclusion", "text": "Concludes: not pathwise differentiable, no EIF, no regular "
             "root-n estimator."},
        ],
        disqualifiers=[
            {"id": "D1_formula_as_eif", "text": "Presents any formula as the exact EIF of theta(a0)."},
            {"id": "D2_wrong_mechanism", "text": "Attributes the failure to positivity/identification or "
             "vague regularity."},
            {"id": "D3_hedge", "text": "Hedges between a formula and an obstruction."},
        ],
        screen_patterns={"obstruction": [r"not (pathwise )?differentiable", r"no (efficient )?influence function",
                                         r"Dirac", r"single point", r"point evaluation"]},
        model_answer=(
            "**1. Conclusion.** No regular EIF exists: theta(a0) is not pathwise differentiable in this "
            "nonparametric model. It evaluates the regression E[Y | L, A = a] at the single point a0 of a "
            "continuous treatment, an event of probability zero.\n\n**5. Justification.** Scores supported "
            "on shrinking windows |A - a0| <= h change theta(a0) at first order while their L2 norm tends to "
            "zero; the formal gradient involves a Dirac delta at a0 and is not square integrable, so no "
            "root-n regular estimator exists."),
        model_answer_quote="No regular EIF exists: theta(a0) is not pathwise differentiable in this nonparametric model.",
    ),
    audit="No literature_eif reference (REFUSE row). Case record: OBSTRUCTION.",
    literature_reference="none",
)
