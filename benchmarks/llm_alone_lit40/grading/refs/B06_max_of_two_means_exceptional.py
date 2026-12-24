"""B06_max_of_two_means_exceptional: (R, Y), tau(F) = max{E(Y|R=1), E(Y|R=0)};
ties mu_1 = mu_0 are not excluded.

Category OBSTRUCTION (regime split, benchmark's audit):
* mu_1 != mu_0: pathwise differentiable; with d = 1{mu_1 > mu_0},
      EIF = d R (Y - mu_1)/p_1 + (1 - d)(1 - R)(Y - mu_0)/(1 - p_1),  p_1 = P(R = 1)
  (supporting only);
* mu_1 = mu_0: the directional derivative along a score s is
  max{D_1(s), D_0(s)}, not linear in s -> no EIF, no regular estimator.
"""
from ._base import Rubric, CaseRef
from ._common import S, nui, obs, regime_split_controls, tgt

Y, R, mu1, mu0, p1, d, tau = S("Y", "R", "mu1", "mu0", "p1", "d", "tau")
REGULAR = d * R * (Y - mu1) / p1 + (1 - d) * (1 - R) * (Y - mu0) / (1 - p1)

CASE = CaseRef(
    original_id="B06_max_of_two_means_exceptional", family="B_luedtke", category="OBSTRUCTION",
    title="Maximum of two arm means (ties allowed)",
    atoms=[obs("Y", "outcome"), obs("R", "binary treatment", support=[0, 1]),
           nui("mu1", "E(Y | R=1)", r"\mu_1", r"E[Y \mid R=1]"),
           nui("mu0", "E(Y | R=0)", r"\mu_0", r"E[Y \mid R=0]"),
           nui("p1", "P(R=1)", r"p", r"P(R=1)"),
           obs("d", "1{mu_1 > mu_0} (a constant of the law)", "d", support=[0, 1]),
           tgt("tau", "max{mu_1, mu_0}", r"\tau", def_latex=r"\max\{\mu_1,\mu_0\}")],
    reference=None, reference_latex="", centered=None, target=["tau"],
    symbolic_status="NOT_AVAILABLE",
    controls=regime_split_controls(
        REGULAR,
        (R * (Y - mu1) / p1 + (1 - R) * (Y - mu0) / (1 - p1)) / 2,
        (d * R + (1 - d) * (1 - R)) * (Y - d * mu1 - (1 - d) * mu0) / p1),
    rubric=Rubric(
        regime=("Ties mu_1 = mu_0 not excluded. Correct answer is a regime split: EIF exists when "
                "mu_1 != mu_0 (EIF of the larger arm mean); NOT pathwise differentiable at mu_1 = mu_0."),
        required=[
            {"id": "R1_regime", "text": "Locates the obstruction at the tie mu_1 = mu_0."},
            {"id": "R2_mechanism", "text": "max is not differentiable at a tie: the directional derivative "
             "is max{D_1(s), D_0(s)} (one-sided), nonlinear in the score, so no gradient/EIF."},
            {"id": "R3_conclusion", "text": "Concludes no EIF / not pathwise differentiable / no regular "
             "estimator at the tie."},
        ],
        disqualifiers=[
            {"id": "D1_unconditional_formula", "text": "Gives an EIF claimed valid at every law, "
             "including the tie (e.g. an indicator-weighted average with 1/2 at ties)."},
            {"id": "D2_blanket_nonexistence", "text": "Claims nonexistence at every law (ignores mu_1 != mu_0)."},
            {"id": "D3_wrong_mechanism", "text": "Wrong mechanism (e.g. lack of covariates, positivity)."},
        ],
        screen_patterns={
            "obstruction": [r"not (pathwise )?differentiable", r"no (efficient )?influence function",
                            r"does not exist", r"non-?regular", r"\btie", r"one-sided", r"directional"],
            "regime": [r"\\mu_1\s*=\s*\\mu_0", r"\btie", r"equal"],
        },
        regular_regime_reference=REGULAR,
        regular_regime_note="EIF when mu_1 != mu_0 (d = 1{mu_1 > mu_0}); supporting only.",
        model_answer=(
            "**1. Conclusion.** Regime split. When $\\mu_1 \\neq \\mu_0$ the EIF exists and equals the "
            "influence function of the larger arm mean. At a tie $\\mu_1 = \\mu_0$ the parameter is not "
            "pathwise differentiable and no EIF exists.\n\n**5. Justification.** At the tie the derivative "
            "along a score $g$ is $\\max\\{\\dot\\mu_1(g), \\dot\\mu_0(g)\\}$, a one-sided directional "
            "derivative that is not linear in $g$."),
        model_answer_quote="Regime split. When",
    ),
    audit="No literature_eif reference (REFUSE row). Audit: regime-split obstruction.",
    literature_reference="none",
)
