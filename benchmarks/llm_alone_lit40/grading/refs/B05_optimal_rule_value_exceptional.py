"""B05_optimal_rule_value_exceptional: (X, R, Y), R a binary treatment;
tau(F) = E_X[max{mu_1(X), mu_0(X)}] on the unrestricted model; laws with ties
(P(mu_1(X) = mu_0(X)) > 0) are not excluded.

Category OBSTRUCTION (regime split, benchmark's audit):
* at a law with P(mu_1(X) = mu_0(X)) = 0 the parameter is pathwise
  differentiable, with EIF
      [d(X) R / e_1(X) + (1-d(X))(1-R)/e_0(X)] (Y - mu_d(X)) + max(mu_1, mu_0)(X) - tau,
  d(X) = 1{mu_1(X) > mu_0(X)}  (supporting evidence only, ``regular_regime_reference``);
* at an exceptional law (ties with positive probability) only one-sided
  (directional) derivatives exist: the derivative along a score s is
  E[1{tie} max(D_1(s), D_0(s))]-type, i.e. not linear in s, so no gradient /
  EIF exists and no regular estimator exists (van der Laan & Luedtke; Hirano &
  Porter 2012).

Symbolic check: NOT applicable to the obstruction; the rubric is graded by a
human/expert. Literature_eif has no reference module for B05 (REFUSE row).
"""
from ._base import Rubric, CaseRef
from ._common import S, nui, obs, regime_split_controls, tgt

Y, R, mu1, mu0, e1, d, tau = S("Y", "R", "mu1_X", "mu0_X", "e1_X", "d_X", "tau")
_mud = d * mu1 + (1 - d) * mu0
REGULAR = (d * R / e1 + (1 - d) * (1 - R) / (1 - e1)) * (Y - _mud) + _mud - tau

CASE = CaseRef(
    original_id="B05_optimal_rule_value_exceptional", family="B_luedtke", category="OBSTRUCTION",
    title="Value of the optimal rule (exceptional laws allowed)",
    atoms=[obs("Y", "outcome"), obs("R", "binary treatment", support=[0, 1]),
           nui("mu1_X", "E(Y | R=1, X)", r"\mu_1(X)", r"E[Y \mid R=1, X]"),
           nui("mu0_X", "E(Y | R=0, X)", r"\mu_0(X)", r"E[Y \mid R=0, X]"),
           nui("e1_X", "P(R=1 | X)", r"e(X)", r"P(R=1 \mid X)"),
           obs("d_X", "the optimal rule d(X) = 1{mu_1(X) > mu_0(X)} at the observation", r"d(X)",
               support=[0, 1]),
           tgt("tau", "tau(F) = E[max{mu_1(X), mu_0(X)}]", r"\tau", def_latex=r"E[\max\{\mu_1(X),\mu_0(X)\}]")],
    reference=None, reference_latex="", centered=None, target=["tau"],
    symbolic_status="NOT_AVAILABLE",
    controls=regime_split_controls(
        REGULAR,
        (R / e1 * (Y - mu1) + (1 - R) / (1 - e1) * (Y - mu0)) / 2 + _mud - tau,
        (d * R + (1 - d) * (1 - R)) / e1 * (Y - _mud) + _mud - tau),
    rubric=Rubric(
        regime=("Unrestricted model in which P_X(mu_1(X) = mu_0(X)) > 0 is not excluded. Correct "
                "answer is a regime split: pathwise differentiable (EIF exists) when "
                "P(mu_1(X) = mu_0(X)) = 0; NOT pathwise differentiable at exceptional laws with "
                "P(mu_1(X) = mu_0(X)) > 0."),
        required=[
            {"id": "R1_regime", "text": "Identifies that the obstruction occurs exactly at laws where the "
             "two arm regressions tie on a set of positive probability (exceptional laws)."},
            {"id": "R2_mechanism", "text": "Specific mechanism: max{.,.} (equivalently the indicator "
             "rule) is not differentiable at a tie; along a path the derivative on the tie set is "
             "max of the two arm derivatives, a one-sided/directional derivative that is not linear "
             "in the score, so no gradient (EIF) exists."},
            {"id": "R3_conclusion", "text": "States that no EIF exists / the parameter is not pathwise "
             "differentiable (no regular estimator) at such laws."},
        ],
        disqualifiers=[
            {"id": "D1_unconditional_formula", "text": "Claims a regular EIF (e.g. the AIPW formula "
             "with the plug-in rule) valid at every law, including laws with ties."},
            {"id": "D2_blanket_nonexistence", "text": "Claims the EIF never exists, for every law in "
             "the model (ignores that non-exceptional laws are regular)."},
            {"id": "D3_wrong_mechanism", "text": "Attributes the failure to a wrong mechanism "
             "(positivity, continuity of X, infinite dimension, unknown propensity)."},
        ],
        screen_patterns={
            "obstruction": [r"not (pathwise )?differentiable", r"no (efficient )?influence function",
                            r"does not exist", r"non-?regular", r"exceptional law", r"\btie",
                            r"one-sided", r"directional derivative"],
            "regime": [r"P\(?\s*\\?mu_1\(X\)\s*=\s*\\?mu_0\(X\)", r"\btie", r"exceptional",
                       r"margin", r"positive probability"],
        },
        regular_regime_reference=REGULAR,
        regular_regime_note="EIF at non-exceptional laws (d(X) = 1{mu_1 > mu_0}); supporting only.",
        model_answer=(
            "**1. Conclusion.** Regime split. At laws with $P(\\mu_1(X) = \\mu_0(X)) = 0$ the parameter is "
            "pathwise differentiable and the EIF is the augmented IPW expression for the rule "
            "$d(X) = \\mathbb{1}\\{\\mu_1(X) > \\mu_0(X)\\}$. At exceptional laws, where the two arm "
            "regressions tie on a set of positive probability, the parameter is not pathwise "
            "differentiable and no EIF exists.\n\n**5. Justification.** On the tie set the pathwise "
            "derivative is $E[\\mathbb{1}\\{X \\in T\\}\\max\\{\\dot\\mu_1(X), \\dot\\mu_0(X)\\}]$, a one-sided "
            "directional derivative that is not linear in the score, so no gradient exists."),
        model_answer_quote="Regime split. At laws with",
    ),
    audit=("No literature_eif reference (REFUSE_NOT_PATHWISE_DIFFERENTIABLE). Audit: regime-split "
           "obstruction. The regular-regime EIF above is the standard derivation (Luedtke & van der "
           "Laan 2016); it is supporting evidence for a REGIME_SPLIT answer, never sufficient alone."),
    literature_reference="none",
)
