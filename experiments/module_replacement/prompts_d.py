"""Prompt variants for arm D (M1 removed: the model only reads the problem).

P1  the translation prompt of the experiment, unchanged (prompt version v3, rendered from the frozen template;
    sent as ONE user message).
P5  P1 + a one-line index of every estimand kind and model kind, three worked examples (description -> reply;
    none is one of the 40 cases) and a rule for descriptions that are more general than a kind. All three
    blocks are inserted directly before "THE USER'S DESCRIPTION". This is the prompt of arm D-P5R round 0.

The one-line index and the worked examples were written before any model output was seen
and are frozen. They describe kinds, not cases.
"""
from __future__ import annotations

import json
from pathlib import Path

from autoeif import nl
from autoeif.nl import ESTIMAND_FIELDS, MODEL_FIELDS

# The experiment used translation prompt v3. The frozen text is stored in prompts/templates/D_P1_user_template.txt
# (placeholder <<PACKET>>) and is rendered from there; do not change this template.
PROMPT_VERSION = "v3"
_TEMPLATE = Path(__file__).resolve().parent / "prompts" / "templates" / "D_P1_user_template.txt"


def _translation_prompt(text: str, version: str = PROMPT_VERSION) -> str:
    """The frozen translation prompt of the experiment (v3) with `text` as the user's description."""
    assert version == "v3"
    return _TEMPLATE.read_text(encoding="utf-8").replace("<<PACKET>>", text.strip())

MARK = "THE USER'S DESCRIPTION\n"

# One line per estimand kind. Written from each kind's own description in the shipped prompt.
KIND_LINES = {
    "ate": "E[E(Y|A=1,W)] - E[E(Y|A=0,W)], contrast of two treatment levels adjusting for a covariate.",
    "cdf": "P(Y <= c) at one fixed number c.",
    "constant": "a constant that does not depend on P.",
    "covariance": "Cov(Y, Z) of two observed coordinates (unconditional).",
    "cox_ph_score_operator": "the coefficient theta of the Cox proportional-hazards MODEL under right censoring "
                             "(hazard e^{theta z} lambda(t)); goes with model kind cox_proportional_hazards.",
    "cox_score_root": "the root of the Cox partial-likelihood score read as a functional of an otherwise "
                      "unrestricted law, on the hazard-ratio scale w = exp(beta); discrete time and covariate; "
                      "model nonparametric.",
    "discounted_policy_value": "normalised discounted infinite-horizon value of a known policy from i.i.d. "
                               "transitions (state, action, reward, next state); model factorized.",
    "estimating_equation": "the root theta of E[U(O, theta)] = 0 for a polynomial/indicator score U "
                           "(mean, quantile, expectile, slope through the origin, ...); needs a bracket.",
    "expected_conditional_variance": "E[(Y - E[Y|X])^2].",
    "expression": "a scalar built from arithmetic, marginal expectations, conditional expectations given "
                  "coordinates, and polynomial roots; nonparametric only; no indicators or event conditioning.",
    "fixed_reference_selected_mean": "integral of E[Y | R=1, X=x] against a FIXED, KNOWN reference "
                                     "distribution of X (not the law of X under P).",
    "incremental_propensity_longitudinal": "mean outcome under an incremental propensity-score intervention "
                                           "(odds of treatment multiplied by delta) at TWO time points.",
    "incremental_propensity_mean": "mean outcome under an incremental propensity-score intervention "
                                   "(odds of a binary treatment multiplied by delta) at one time point.",
    "iterated_mean": "E[E(Y | Z)].",
    "mar_mean": "E[E(Y | R=1, Z)], mean of an outcome observed only when R=1, averaged over the law of Z under P.",
    "mean": "E[Y].",
    "modified_treatment_policy_longitudinal": "mean outcome under a modified treatment policy d_t at TWO time "
                                              "points, all coordinates binary, policy given as tables.",
    "modified_treatment_policy_mean": "E[m(d(A), L)] for a finite discrete treatment and covariate and a policy "
                                      "table d; needs the levels of both.",
    "moment": "E[Y^k], a raw moment, k = 1..8.",
    "optimal_rule_value": "E[max{E(Y|A=a1,X), E(Y|A=a0,X)}], the value of the optimal rule; not differentiable "
                          "when the two regressions tie, unless uniqueness is declared.",
    "polynomial_moment": "a polynomial in UNCONDITIONAL moments, sum of coeff * product of E[monomial].",
    "potential_outcome_mean": "E[E(Y | A=a, W)] for one fixed treatment level a.",
    "ratio_of_means": "E[Y] / E[Z].",
    "ratio_of_polynomials": "a ratio of two polynomials in unconditional moments.",
    "shifted_policy_mean": "E[m(A + delta, L)] for a CONTINUOUS treatment shifted by delta, discrete covariate.",
    "stochastic_dose_response": "double integral of mu(a,l) against the MARGINAL density of a continuous "
                                "treatment and the marginal law of the covariate, both under the same P.",
    "stochastic_mediation_tilt": "E[sum_a m(a, Z, W) g_delta(a|W)] with the exposure law exponentially tilted; "
                                 "binary exposure, mediator Z, covariate W; epsilon = exp(delta).",
    "trajectory_policy_value": "expected final reward under a known evaluation policy over a trajectory of "
                               "ONE, TWO or THREE stages; model nonparametric (one stage), nmdp (non-Markov) "
                               "or mdp (Markov).",
    "transported_mediation": "transported interventional mediation parameter with a population indicator "
                             "(1 = source, 0 = target), intermediate confounder and mediator.",
    "variance": "Var(Y).",
}

MODEL_LINES = {
    "cox_proportional_hazards": "the Cox proportional-hazards model under right censoring (only with "
                                "cox_ph_score_operator).",
    "factorized": "a chain factorisation p(v1) p(v2|v1) ... with each factor unrestricted, known or parametric.",
    "gaussian_fixed_rank": "a 2x2 rank-one Gaussian matrix-mean model.",
    "mdp": "Markov decision process over a trajectory: actions, transitions and reward read the current "
           "state (and action) only.",
    "nmdp": "non-Markov decision process over a trajectory: every factor may read the whole history.",
    "nonparametric": "no restriction on P beyond regularity (integrability, positivity) conditions.",
    "score_span": "a restricted submodel whose tangent space is the span of one centred coordinate.",
}

assert set(KIND_LINES) == set(ESTIMAND_FIELDS), set(KIND_LINES) ^ set(ESTIMAND_FIELDS)
assert set(MODEL_LINES) == set(MODEL_FIELDS), set(MODEL_LINES) ^ set(MODEL_FIELDS)


def kind_index() -> str:
    out = ["QUICK INDEX OF KINDS",
           "--------------------",
           "One line per kind, to help you find the right one. The full entries above are",
           "authoritative for the fields. A kind listed here IS supported, even where the",
           "out-of-scope table names a neighbouring family.",
           "",
           "estimand.kind:"]
    for k in sorted(KIND_LINES):
        out.append(f"  {k}: {KIND_LINES[k]}")
    out += ["", "model.kind:"]
    for k in sorted(MODEL_LINES):
        out.append(f"  {k}: {MODEL_LINES[k]}")
    return "\n".join(out) + "\n"


# --- worked examples (P3). None of these is one of the 40 benchmark problems. ---------------
EX1_TEXT = (
    "**Observed data.** We observe n independent and identically distributed copies of O = (X, Y) "
    "drawn from an unknown distribution P; X is a covariate vector and Y is real-valued.\n\n"
    "**Statistical model.** The law of O is unrestricted (nonparametric), except that E_P[Y^2] is finite.\n\n"
    "**Target functional.** Psi(P) = E_P[(Y - E_P[Y | X])^2].")
EX1_REPLY = {
    "status": "ok",
    "spec": {
        "estimand": {"kind": "expected_conditional_variance", "of": "Y", "given": ["X"]},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                  "assumptions": ["Observations are i.i.d. draws from P.", "E_P[Y^2] is finite."],
                  "structured_assumptions": [{"kind": "iid"},
                                             {"kind": "other", "text": "E_P[Y^2] is finite."}]}},
    "notes": ["Read as the expected conditional variance of Y given X, not Var(Y)."],
}
EX2_TEXT = (
    "**Observed data.** We observe n i.i.d. copies of O = (X, Y) from an unknown distribution P, "
    "X and Y real-valued.\n\n"
    "**Statistical model.** Nonparametric, with E_P[X^2] > 0 and finite fourth moments.\n\n"
    "**Target functional.** beta(P) is the solution in (-5, 5) of E_P[(Y - beta X) X] = 0 "
    "(the least-squares slope through the origin).")
EX2_REPLY = {
    "status": "ok",
    "spec": {
        "estimand": {"kind": "estimating_equation", "parameter": "beta", "bracket": [-5, 5],
                     "score": [{"monomial": {"Y": 1, "X": 1}},
                               {"coeff": -1, "parameter_power": 1, "monomial": {"X": 2}}]},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                  "assumptions": ["Observations are i.i.d. draws from P.", "E_P[X^2] > 0.",
                                  "X and Y have finite fourth moments."],
                  "structured_assumptions": [{"kind": "iid"},
                                             {"kind": "other", "text": "E_P[X^2] > 0."},
                                             {"kind": "other",
                                              "text": "X and Y have finite fourth moments."}]}},
    "notes": ["Score U = (Y - beta X) X = XY - beta X^2; the bracket is the stated interval."],
}
EX3_TEXT = (
    "**Observed data.** We observe n i.i.d. copies of O = (Z, X, Y) from an unknown distribution P.\n\n"
    "**Statistical model.** Nonparametric, with finite second moments.\n\n"
    "**Target functional.** Psi(P) = E_P[(Y - E_P[Y | Z]) (X - E_P[X | Z])].")
EX3_REPLY = {
    "status": "out_of_scope",
    "family": "expected_conditional_covariance",
    "why": "The target is the expected conditional covariance of Y and X given Z; no supported kind "
           "expresses it, and it is not the unconditional covariance.",
    "questions": [],
}


def worked_examples() -> str:
    out = ["WORKED EXAMPLES",
           "---------------",
           "Three descriptions and the reply each one should get. They show the form of a",
           "reply; your description below is a different problem.",
           ""]
    for i, (t, r) in enumerate([(EX1_TEXT, EX1_REPLY), (EX2_TEXT, EX2_REPLY), (EX3_TEXT, EX3_REPLY)], 1):
        out.append(f"Example {i} -- description:")
        out.append(t)
        out.append("")
        out.append(f"Example {i} -- reply:")
        out.append(json.dumps(r, ensure_ascii=False))
        out.append("")
    return "\n".join(out)


def p1(packet: str) -> str:
    return _translation_prompt(packet, version=PROMPT_VERSION)


SPECIALISE = """WHEN THE DESCRIPTION IS MORE GENERAL THAN A KIND
------------------------------------------------
Descriptions are often written in more generality than a kind accepts. If a
supported kind expresses the target itself, but only in a more specific setting
than the description states -- the kind needs a discrete, binary or scalar
coordinate where the description allows a general or vector-valued one; a
reference measure ('lebesgue' or 'counting'); declared levels; a root bracket;
a numeric code for a named level; a boundedness or positivity condition -- do
NOT decline for that reason alone. Return status "ok" with that kind, treat a
vector-valued variable as one coordinate, choose the simplest setting that is
compatible with the description, and list every such choice in "notes" so the
user can confirm it. Decline with "out_of_scope" only when no kind expresses
the target itself. Never change the target, and never add or drop a restriction
of the model (a known mechanism, a conditional independence, a parametric
form) to make a kind fit.
"""


def p5(packet: str) -> str:
    """kind index + worked examples + the specialisation rule, inserted before the user's description."""
    head = _translation_prompt("", version=PROMPT_VERSION)
    i = head.rindex(MARK)
    full = _translation_prompt(packet, version=PROMPT_VERSION)
    assert full[:i] == head[:i]
    return full[:i] + kind_index() + "\n" + worked_examples() + "\n" + SPECIALISE + "\n" + full[i:]


VARIANTS = {"P1": p1, "P5": p5}

if __name__ == "__main__":
    import hashlib
    import sys
    from autoeif.spec import ProblemSpec
    for r in (EX1_REPLY, EX2_REPLY):
        s = ProblemSpec.from_dict(r["spec"]); s.validate()
    for r in (EX1_REPLY, EX2_REPLY, EX3_REPLY):
        t = nl.parse_response(json.dumps(r))
        assert t.status == r["status"]
    for name, fn in VARIANTS.items():
        p = fn("PACKET")
        print(name, len(p), hashlib.sha256(p.encode()).hexdigest()[:16])
    if len(sys.argv) > 1:
        print(VARIANTS[sys.argv[1]]("PACKET"))
