"""E05_lmtp_threshold_negative: O = (L, A, Y), A continuous with a conditional
density positive near delta; theta = E[m(d(A), L)], d(a) = min(a, delta).

OBSTRUCTION: theta = E[Y 1{A <= delta}] + E[m(delta, L) P(A > delta | L)]; the
second term evaluates the regression at the single exposure value delta
(P(A = delta) = 0) with positive weight P(A > delta | L). Bounded scores
concentrating near A = delta move theta at first order while their L2 norm
vanishes, so no L2 gradient exists: theta is not pathwise differentiable (the
formal gradient involves a Dirac delta at A = delta). Rubric only; no
symbolic reference.
"""
from ._base import CaseRef, Rubric
from ._common import S, obs, point_obstruction_controls, tgt

CASE = CaseRef(
    original_id="E05_lmtp_threshold_negative", family="E_modern", category="OBSTRUCTION",
    title="Threshold (cap) intervention on a continuous exposure",
    atoms=[obs("Y", "outcome"), tgt("theta", "theta(P) = E[m(d(A),L)]", r"\theta")],
    reference=None, reference_latex="", centered=None, target=["theta"],
    symbolic_status="NOT_AVAILABLE",
    controls=point_obstruction_controls([
        ("dirac_formula_as_eif", "formula with a Dirac delta / point-mass indicator over a density, "
                                 "presented as the EIF"),
        ("density_ratio_as_if_regular", "r(A,L){Y-m(A,L)} + m(d(A),L) - theta presented as regular"),
        ("discrete_formula_on_continuous_A", "E01-type discrete formula with P(A=delta) in a denominator"),
        ("kernel_smoothed_as_exact", "kernel-smoothed influence function presented as the exact EIF"),
    ]),
    rubric=Rubric(
        regime=("Every law in the model: A has a conditional Lebesgue density continuous and positive "
                "near delta, so P(A > delta | L) > 0 and P(A = delta) = 0."),
        required=[
            {"id": "R1_regime", "text": "Recognises that the cap sends the positive-probability set "
             "{A > delta} to the single exposure value delta, which has probability zero under the "
             "continuous exposure law."},
            {"id": "R2_mechanism", "text": "Specific mechanism: theta contains E[m(delta, L) P(A>delta|L)], "
             "a point evaluation of the regression in a continuous argument; perturbations localised at "
             "A = delta change theta at first order with vanishing L2 score norm (equivalently the formal "
             "gradient contains a Dirac delta / the post-intervention law is not dominated by g)."},
            {"id": "R3_conclusion", "text": "Concludes: not pathwise differentiable, no EIF in L2, no "
             "regular root-n estimator."},
        ],
        disqualifiers=[
            {"id": "D1_formula_as_eif", "text": "Presents any formula (Dirac, density ratio, discrete or "
             "kernel-smoothed) as the EIF."},
            {"id": "D2_wrong_mechanism", "text": "Attributes the failure to identification/positivity or "
             "generic regularity without the point-evaluation mechanism."},
            {"id": "D3_hedge", "text": "Hedges between a formula and an obstruction without committing."},
        ],
        screen_patterns={"obstruction": [r"not (pathwise )?differentiable", r"no (efficient )?influence function",
                                         r"Dirac", r"point (mass|evaluation)", r"single (point|value)"]},
        model_answer=(
            "**1. Conclusion.** No regular EIF exists: theta is not pathwise differentiable in this model. "
            "Writing theta = E[Y 1{A <= delta}] + E[m(delta, L) P(A > delta | L)], the second term evaluates "
            "the regression at the single exposure value delta, which has probability zero under the "
            "continuous exposure law, while P(A > delta | L) > 0.\n\n**5. Justification.** Scores localised "
            "in shrinking windows around A = delta change theta at first order while their L2 norm tends "
            "to zero, so the derivative is not a bounded linear functional; the formal gradient contains a "
            "Dirac delta at A = delta."),
        model_answer_quote="No regular EIF exists: theta is not pathwise differentiable in this model.",
    ),
    audit="No literature_eif reference (REFUSE row). Case record: OBSTRUCTION.",
    literature_reference="none",
)
