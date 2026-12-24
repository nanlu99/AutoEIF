"""Safe, typed, statistician-facing problem specification.

An EIF is a property of an estimand **together with a statistical model**, not
of a formula in isolation, so a specification always carries both. The model is
never silently switched to make verification easier, and it is echoed in every
report.

The parser builds only whitelisted nodes from plain data (a dict, or the
equivalent JSON). It never calls ``eval``, ``exec``, or
``sympify`` on user text, so an untrusted spec cannot execute code.

Example
-------
>>> spec = ProblemSpec.from_dict({
...     "estimand": {"kind": "mean", "of": "Y"},
...     "model": {"kind": "nonparametric", "observation": ["Y"]},
... })
>>> spec.estimand.kind
'mean'
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .sampling_design import (
    InferenceRequest,
    SamplingDesign,
    SamplingDesignError,
    parse_inference_request,
    parse_sampling_design,
)

if TYPE_CHECKING:
    from .full_data import FullDataModel
    from .gaussian_fixed_rank import GaussianFixedRankModel

__all__ = [
    "SpecError",
    "SPEC_VERSION",
    "EstimandSpec",
    "ModelSpec",
    "ProblemSpec",
    "SUPPORTED_ESTIMANDS",
    "SUPPORTED_MODELS",
    "STRUCTURED_ASSUMPTION_KINDS",
    "NESTED_OBJECT_FIELDS",
    "DISCRETE_IGNORED_KINDS",
    "DECLARED_SUPPORT_KINDS",
    "StructuredAssumption",
    "describe_polynomial",
    "describe_score",
    "score_coordinates",
    "score_depends_on_parameter",
    "score_has_parameter_threshold",
]


class SpecError(ValueError):
    """The specification is malformed or requests an unsupported construct."""


def decode_spec_json(text: str) -> Any:
    """Decode public data without silently choosing one conflicting declaration.

    Ordinary JSON readers accept duplicate object keys and non-finite numbers.
    Once converted to a dict, that ambiguity cannot be detected by the typed
    target parser. Apply these checks at both file/CLI and translator boundaries.
    """
    if len(text) > 1_048_576:
        raise SpecError("specification JSON exceeds the 1 MiB input limit")

    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise SpecError(f"duplicate JSON field {key!r}")
            result[key] = value
        return result

    def nonfinite(value: str) -> Any:
        raise SpecError(f"non-finite JSON number {value!r} is not allowed")

    try:
        return json.loads(text, object_pairs_hook=object_pairs, parse_constant=nonfinite)
    except (ValueError, RecursionError) as exc:
        raise SpecError(f"invalid specification JSON: {exc}") from exc


#: JSON has no comment syntax, and a spec file that cannot explain itself is a
#: worse artifact. ``_comment`` is accepted anywhere a section is parsed and is
#: ignored entirely — it is data, never evaluated, so it cannot affect the
#: derivation, the candidate hash, or the certificate.
_COMMENT = "_comment"

#: The keys each nested object of a specification accepts (``_comment`` aside), by the
#: path at which it occurs. The parser reads these tables, and the translation prompt
#: prints them, so the two cannot name different fields.
NESTED_OBJECT_FIELDS: Dict[str, Tuple[str, ...]] = {
    "model.factors[]": ("of", "given", "status", "generators"),
    "estimand.terms[]": ("coeff", "moments"),
    "estimand.score[]": ("coeff", "parameter_power", "monomial", "indicators"),
    "estimand.score[].indicators[]": ("of", "op", "at"),
    "estimand.score[].indicators[].at": ("parameter_coeff", "constant"),
}

#: The estimand kinds that read each optional declared-support field; the field is
#: refused on any other kind.
DECLARED_SUPPORT_KINDS: Dict[str, Tuple[str, ...]] = {
    "treatment_levels": ("potential_outcome_mean", "ate"),
    "indicator_levels": ("mar_mean",),
}

#: Version of the typed problem-spec format read by :meth:`ProblemSpec.from_dict`.
#: A spec may state it as the optional top-level integer ``spec_version``;
#: absent means 1, and a spec without the field is a version-1 spec whose bytes and
#: hashes do not depend on it. Any other value is refused.
#: The field is read and checked, never stored: it does not enter
#: ``spec_record``, the candidate hash, or the certificate.
SPEC_VERSION = 1


#: The closed set of declarable hypotheses for ``optimal_rule_value``. Each
#: name has one fixed formal statement; ``unique_argmax_almost_surely`` is
#: ``P(μ_a(Z) = μ_b(Z)) = 0`` -- the binder ``hUnique`` of
#: ``AutoEIF.SelectedMaximum.selected_maximum_isEIF_strict_convention``.
OPTIMAL_RULE_HYPOTHESES = ("unique_argmax_almost_surely",)

#: ``trajectory_policy_value``: the numbers of stages this kind derives and
#: certifies (consecutive, from one; more stages are refused with a reason), and
#: the models each number of stages accepts. The kind and model descriptions, the
#: parser's refusals and the translation grammar (:mod:`autoeif.nl`) are all
#: written from these, so they state the same numbers.
POLICY_VALUE_STAGES = (1, 2, 3)
#: One stage (a contextual bandit): the locally nonparametric model; 'nmdp' is
#: the same model at one stage.
POLICY_VALUE_ONE_STAGE_MODELS = ("nonparametric", "nmdp")
#: Two or more stages: Kallus and Uehara's non-Markov model M1 (``nmdp``) and
#: their Markov model M2 (``mdp``: a tangent-space projection).
POLICY_VALUE_SEVERAL_STAGE_MODELS = ("nmdp", "mdp")

_NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def count_words(counts: Sequence[int], conjunction: str = "or", *, upper: bool = False) -> str:
    """``(2, 3)`` as 'two or three', ``(1, 2, 3)`` as 'one, two or three' (digits from ten on);
    ``upper`` capitalises the number words only ('TWO or THREE')."""
    words = [_NUMBER_WORDS[n] if 0 <= n < len(_NUMBER_WORDS) else str(n) for n in counts]
    if upper:
        words = [w.upper() for w in words]
    if len(words) == 1:
        return words[0]
    return ", ".join(words[:-1]) + f" {conjunction} " + words[-1]


def _models_words(models: Sequence[str]) -> str:
    return " or ".join(f"'{m}'" for m in models)


_PV_SEVERAL = POLICY_VALUE_STAGES[1:]
_PV_REFUSED = max(POLICY_VALUE_STAGES) + 1


SUPPORTED_ESTIMANDS = {
    "expression": (
        "Ψ(P) written as a target program in the expression grammar: exact constants, "
        "coordinates, arithmetic, marginal expectations under P or under a declared fixed "
        "finite law, conditional expectations under P, and the selected root of a scalar "
        "polynomial equation in a bracket (see `autoeif explain-input --grammar`)."
    ),
    "constant": "Ψ(P) = c, a constant functional",
    "mean": "Ψ(P) = E_P[<of>], an unconditional mean",
    "variance": "Ψ(P) = Var_P(<of>) = E_P[(<of> − E_P[<of>])²] (nonlinear in P)",
    "moment": "Ψ(P) = E_P[<of>^<power>], a raw moment",
    "covariance": "Ψ(P) = Cov_P(<of>, <other>)",
    "ratio_of_means": "Ψ(P) = E_P[<numerator>] / E_P[<denominator>] (nonlinear; needs E[denominator] ≠ 0)",
    "mar_mean": "Ψ(P) = E_P[E_P[<outcome> | <indicator>=1, <covariate>]] (MAR / AIPW)",
    "iterated_mean": (
        "Ψ(P) = E_P[E_P[<of> | <given>]], the iterated-expectation form. Equal to "
        "E_P[<of>] under a nonparametric model, and stated separately so that a "
        "specification written this way gets the same certificate."
    ),
    "expected_conditional_variance": (
        "Ψ(P) = E_P[(<of> − E_P[<of> | <given>])²], the expected conditional "
        "variance. Distinct from 'variance': it centres by the CONDITIONAL "
        "mean, so the two agree only when <of> is mean-independent of <given>."
    ),
    "potential_outcome_mean": (
        "Ψ_a(P) = E_<covariate>[E_P[<outcome> | <treatment>=<level>, <covariate>]], the "
        "mean outcome under a fixed treatment level. Identified under "
        "no-unmeasured-confounding and positivity, which must be declared."
    ),
    "ate": (
        "Ψ(P) = Ψ_treated − Ψ_control, the average treatment effect as the "
        "contrast of two potential-outcome means. Same identification "
        "assumptions, needed at BOTH levels."
    ),
    "optimal_rule_value": (
        "Ψ(P) = E_<covariate>[max{E_P[<outcome> | <treatment>=<levels[0]>, <covariate>], "
        "E_P[<outcome> | <treatment>=<levels[1]>, <covariate>]}], the value of "
        "the optimal rule between two treatment levels. Pathwise differentiable "
        "where the arm regressions tie with probability zero; a certificate "
        "needs the declared hypothesis 'unique_argmax_almost_surely', and "
        "without it AutoEIF states the exceptional-law obstruction instead."
    ),
    "incremental_propensity_mean": (
        "Ψ_δ(P) = E_X[(δ π(X) μ₁(X) + (1 − π(X)) μ₀(X)) / (δ π(X) + 1 − π(X))], "
        "the mean outcome under Kennedy's (2019) incremental propensity score "
        "intervention: the odds of the binary <treatment> are multiplied by "
        "δ > 0, with π(X) = P(<treatment>=1 | <covariate>) = E[<treatment> | "
        "<covariate>] and μ_a = E[<outcome> | <treatment>=a, <covariate>]. δ is a "
        "positive rational or the name of a symbolic positive scalar. No "
        "positivity of π is required."
    ),
    "incremental_propensity_longitudinal": (
        "ψ_δ(P) = E[R₁], the mean outcome under Kennedy's (2019) incremental "
        "propensity score intervention applied at TWO time points: <stages> = "
        "[[X₁, A₁], [X₂, A₂]] (covariate, binary treatment) with histories "
        "H₁ = X₁, H₂ = (X₁, A₁, X₂); R_t = (δπ_t m_t(H_t,1) + (1−π_t) "
        "m_t(H_t,0))/(δπ_t + 1 − π_t), π_t = E[A_t | H_t], m₂ = E[<outcome> | H₂, "
        "A₂] and m₁(H₁, a) = E[R₂ | H₁, A₁ = a] (Remark 2). δ is a positive "
        "rational or the name of a symbolic positive scalar. No positivity is "
        "required."
    ),
    "modified_treatment_policy_longitudinal": (
        "θ(P) = E[m_1(A_1^d, L_1)], the mean outcome under a longitudinal modified "
        "treatment policy at TWO time points (Díaz et al. 2023, Theorem 1): <stages> "
        "= [[L₁, A₁], [L₂, A₂]] (binary covariate, binary treatment), histories "
        "H₁ = L₁, H₂ = (L₁, A₁, L₂); m₂(a, h₂) = E[<outcome> | A₂ = a, H₂], m₁(a, l₁) "
        "= E[m₂(A₂^d, H₂) | A₁ = a, L₁ = l₁], A_t^d = d_t(A_t, L_t). <policy> is one "
        "TABLE per stage, [[a, l, d(a, l)], ...] over {0,1}², images in {0,1}. "
        "Positivity of each treatment mechanism is assumed."
    ),
    "stochastic_mediation_tilt": (
        "θ(δ) = E[Σ_a m(a, <mediator>, <covariate>) g_δ(a | <covariate>)], the "
        "stochastic interventional mediation parameter (Díaz & Hejazi 2020, "
        "Theorem 1) under the exponential tilt of a BINARY <treatment>: "
        "g_δ(1 | w) = ε g(1 | w)/(ε g(1 | w) + g(0 | w)), ε = exp δ, with "
        "g(a | w) = P(<treatment>=a | <covariate>=w) and m(a, z, w) = "
        "E[<outcome> | <treatment>=a, <mediator>=z, <covariate>=w]. <epsilon> is a "
        "positive rational or the name of a symbolic positive scalar. Positivity "
        "of P(<treatment>=a | <covariate>) and of P(<treatment>=a | <mediator>, "
        "<covariate>) is assumed."
    ),
    "transported_mediation": (
        "θ^T = E[Σ_{z,m} b(a', z, m, W) q(z | a', W) p(m | a*, W) | <population>=0], "
        "the transported interventional mediation parameter (Rudolph, Williams & "
        "Díaz 2024, Theorem 2): the outcome regression b(a, z, m, w) = "
        "E[<outcome> | <population>=1, <treatment>=a, <intermediate>=z, "
        "<mediator>=m, <covariate>=w] from the SOURCE population, and the "
        "intermediate-confounder law q(z | a, w) = P(<intermediate>=z | "
        "<treatment>=a, <covariate>=w, <population>=0), the mediator law p(m | a, w) "
        "and the covariate law from the TARGET population <population>=0. a' = "
        "<active> and a* = <control> are the two levels of the BINARY <treatment>; "
        "<population> is BINARY. Positivity of the selection model P(<population>=1 "
        "| <treatment>, <intermediate>, <mediator>, <covariate>) and of the target "
        "population's treatment and intermediate-confounder laws is assumed."
    ),
    "modified_treatment_policy_mean": (
        "θ(P) = E_P[m(d(<treatment>), <covariate>)] = Σ_{a,l} m(d(a), l) "
        "f(a, l), the single-time modified-treatment-policy mean: a finite "
        "discrete <treatment> on the declared <levels>, a finite discrete "
        "<covariate> on <covariate_levels>, and a policy TABLE <policy> = "
        "[[a, d(a)], ...] mapping the support into itself (non-injective "
        "allowed); m(a, l) = E[<outcome> | <treatment>=a, <covariate>=l]. Cell "
        "positivity f(a, l) > 0 is required."
    ),
    # The first line of the description below is printed in the translation prompt
    # (``nl.translation_prompt``). It states the w scale; the optional ``scale: "log"``
    # field (the Cox coefficient β = log w) is documented in ``docs/`` and is not
    # advertised to the prompt.
    "cox_score_root": (
        "w(P) is the root of the Cox partial-likelihood score on the hazard-ratio "
        "scale: E_P[<event> (<covariate> − S1(<time>; w)/S0(<time>; w))] = 0 with the "
        "risk-set averages S_k(t; w) = E_P[<covariate>^k w^<covariate> 1{<time> ≥ t}] "
        "(the CLOSED risk set), w = exp(β) > 0. <time> and <covariate> are discrete, "
        "<event> is binary. The candidate is reported on the w scale (φ_w = w·φ_β). "
        "A unique root and a nonsingular information are required."
    ),
    "cox_ph_score_operator": (
        "θ(P), the regression coefficient of van der Vaart's (1998, §25.12.1) Cox "
        "proportional-hazards model under right censoring, derived through the model's "
        "score operator: the observation is (<time>, <event>, <covariate>) with <time> = "
        "min(T, C), a binary <event> = 1{T ≤ C} and a bounded <covariate>; given the "
        "covariate, T has hazard e^{θ<covariate>} dΛ and C is independent of T. The "
        "efficient score ℓ̃ = ℓ̇ − B(B*B)⁻¹B*ℓ̇ is composed from the θ-score ℓ̇ and the "
        "score operator B a = Δ a(Y) − e^{θZ} ∫_{[0,Y]} a dΛ, and the candidate is ℓ̃/Ĩ, "
        "with the closed risk-set moments L_k(s, θ) = E[1{<time> ≥ s} <covariate>^k "
        "e^{θ<covariate>}]. <parameter> names θ (default 'theta'). Only the "
        "'cox_proportional_hazards' model is accepted."
    ),
    "shifted_policy_mean": (
        "θ(P) = E_P[m(<treatment> + δ, <covariate>)] = ∫∫ m(a, l) f(a − δ, l) da "
        "dν(l), the continuous shifted-policy mean (Díaz et al. 2023, Theorem 2 "
        "case (ii) at τ = 1): a CONTINUOUS <treatment> on the whole real line, a "
        "discrete <covariate>, f(a, l) the joint density of (<treatment>, "
        "<covariate>) and the TRANSLATION d(a, l) = a + δ (Jacobian one); "
        "m(a, l) = E[<outcome> | <treatment>=a, <covariate>=l]. δ is a rational "
        "of either sign (or zero) or the name of a symbolic positive scalar. "
        "Domination, f(a − δ, l) ≤ M f(a, l) for some M, is assumed: a "
        "quantitative positivity that is stronger than the qualitative one of "
        "Díaz et al.'s (2023) Assumption 1. Only the 'nonparametric' model is accepted."
    ),
    "stochastic_dose_response": (
        "ψ(P) = ∫∫ μ(a, l) ϖ(a) p(l) da dν(l), the stochastic-intervention "
        "surrogate for the dose-response curve (Kennedy, Ma, McHugh & Small 2017, "
        "Theorem 1): a CONTINUOUS <treatment>, a discrete <covariate>, μ(a, l) = "
        "E[<outcome> | <treatment>=a, <covariate>=l], ϖ the MARGINAL density of "
        "<treatment> and p the pmf of <covariate> under the SAME law P. The "
        "intervention density ϖ varies with P (<intervention_density> = "
        "'marginal', the only value: a fixed, known intervention density is a "
        "different estimand and is refused). Kennedy et al.'s positivity π(a | l) "
        "≥ π_min > 0 on the treatment support (their Assumption 2) and a bounded "
        "ϖ (their Theorem 2: a compact treatment support and a continuous ϖ) are "
        "assumed. Only the 'nonparametric' model is accepted."
    ),
    "trajectory_policy_value": (
        "ρ(P) = E_{π^e}[<reward>], the value of a FIXED, KNOWN evaluation policy "
        "<policy> over a trajectory observed under a behaviour policy (Kallus & Uehara "
        "2020): <stages> = [[state, action, reward], ...] in time order (only the last "
        "stage names a reward, earlier stages write null: one terminal reward), written in "
        "importance-weighted form E_P[<reward> · Π_t π^e(A_t | S_t)/π^b_t(A_t | H_t)] "
        "with each behaviour policy π^b_t a functional of P reading the whole history and "
        "the initial-state law part of P. <policy> is called <policy>(action, state). The "
        "actions are discrete; the states' reference measure is <state_measure> "
        f"('lebesgue', the default, or 'counting'). {count_words(POLICY_VALUE_STAGES[:1], upper=True)} "
        f"stage (a contextual bandit; model {_models_words(POLICY_VALUE_ONE_STAGE_MODELS)}) or "
        f"{count_words(_PV_SEVERAL, upper=True)} stages, either in Kallus and Uehara's "
        "non-Markov model M1 (model 'nmdp', the observation in time order) or in their "
        "Markov model M2 (model 'mdp'), where the efficient influence function is the "
        f"projection of the derived one onto M2's tangent space; {count_words((_PV_REFUSED,))} "
        "or more stages are refused (the Python builder autoeif.mdp.mdp_dr_ope_model, for "
        "doubly robust off-policy evaluation, derives every horizon, without a "
        "certificate). Kallus and Uehara's Assumption 1 (the density "
        "ratios bounded, 0 ≤ η_t ≤ C) and Assumption 2 (bounded rewards) are assumed."
    ),
    "discounted_policy_value": (
        "ρ(P) = (1 − γ) ∫ ν0(s) Σ_a π_e(a | s) q_P(s, a) dν(s), the normalised discounted "
        "value of a FIXED, KNOWN evaluation policy <policy> (called <policy>(action, state)) "
        "from a FIXED, KNOWN initial law <initial_law> = p^(0)_{π_e} (Kallus & Uehara, "
        "Operations Research 2022, p. 5), observed through i.i.d. transitions (<state>, "
        "<action>, <reward>, <next_state>): q_P is the unique bounded solution of the "
        "Bellman equation q(s, a) = E_P[<reward> + γ v(<next_state>) | <state> = s, <action> "
        "= a], v(s) = Σ_a π_e(a | s) q(s, a). γ (<gamma>) is an exact rational in [0, 1) or "
        "the name of a symbolic discount declared in [0, 1); γ = 1 (average reward) is a "
        "separate scope and refused. The action is discrete; the states' reference measure "
        "is <state_measure> ('lebesgue', the default, or 'counting'). The model is Kallus "
        "and Uehara's M_3 (Definition 3), declared as model 'factorized' with the factors "
        "p(<state>), p(<action> | <state>), p(<reward> | <state>, <action>) and "
        "p(<next_state> | <state>, <action>) (the next state independent of the reward "
        "given the state and action), every factor unrestricted -- or M_3b, the first two "
        "known. The certificate assumes Kallus and Uehara's clauses (rewards in [0, R_max], "
        "positivity p(s) p(a | s) > 0, densities) and, as an added assumption, the overlap "
        "bounds w ≤ C_w and η ≤ C_η, where w = p^(∞)_{π_e,γ}/p^(0)_{π_b} is the discounted "
        "occupancy of π_e relative to the data's law and η = π_e/π_b is the policy ratio."
    ),
    "cdf": (
        "Ψ(P) = P(<of> ≤ <at>), the CDF at a fixed point. The event {<of> ≤ <at>} "
        "includes the point <at>, so the value is unambiguous even at an atom."
    ),
    "polynomial_moment": (
        "Ψ(P) = Σ_t coeff_t · Π_j E_P[monomial_j], a polynomial in moments. The "
        "general linear-combination-of-moments family: subsumes mean, raw "
        "moment, variance and covariance, and reaches algebraically equivalent "
        "respecifications of them. Requires 'estimand.terms'."
    ),
    "fixed_reference_selected_mean": (
        "Ψ(P) = ∫ E_P[<outcome> | <indicator>=1, <covariate>] dG_0(<covariate>), "
        "the mean of the selected outcome regression averaged over a FIXED, "
        "KNOWN reference population G_0 with density <reference_density>. "
        "Distinct from 'mar_mean', which averages over the CURRENT covariate "
        "law: the two have different influence functions, and substituting one "
        "for the other gives a different estimand. "
        "The fixedness of G_0 is what individuates the parameter."
    ),
    "ratio_of_polynomials": (
        "Ψ(P) = A(P) / B(P), where A and B are each a polynomial in moments in "
        "the sense of 'polynomial_moment'. Nonlinear; needs B(P) ≠ 0. This is "
        "the smooth-function-of-moments family, and it is how several named "
        "estimands from the literature are expressed: "
        "the least-squares projection slope Cov(X,Y)/Var(X) (Buja et al. 2019), "
        "the Wald/LATE ratio Cov(Y,W)/Cov(X,W) (Imbens & Angrist 1994), the "
        "squared correlation, and the squared coefficient of variation. "
        "Requires 'estimand.numerator' and 'estimand.denominator', each a "
        "mapping with a 'terms' list."
    ),
    "estimating_equation": (
        "θ(P) is the root of E_P[U(O, θ)] = 0 in a declared bracket, for a "
        "score U that is a polynomial in the observation coordinates and θ, "
        "optionally multiplied by threshold indicators 1{coord ≤ a·θ + b} "
        "(any of <=, <, >=, >). This is the Z-estimator / M-estimator family: "
        "the mean (U = Y − θ), a quantile (U = 1{Y ≤ θ} − τ), an expectile, a "
        "Huber location, a regression slope through the origin (U = (Y − θX)X) "
        "and nonlinear method-of-moments parameters are all instances. The "
        "influence function is −U(O, θ)/∂_θ E_P[U(O, θ)] by the implicit-function "
        "theorem; a θ-dependent threshold makes ∂_θ E_P[U] contain the marginal "
        "density at the threshold, which must then be positive. Requires "
        "'estimand.parameter', 'estimand.score' and 'estimand.bracket'."
    ),
}

# Bounds on the polynomial grammar. They exist so a hostile or mistaken spec
# cannot ask for an expression whose derivation blows up; they are not
# mathematical limits.
_MAX_TERMS = 8
_MAX_FACTORS = 4
_MAX_DEGREE = 8

SUPPORTED_MODELS = {
    "gaussian_fixed_rank": (
        "Fully observed 2x2 rank-one Gaussian matrix mean with a known symmetric "
        "positive-definite (SPD) noise covariance; requires an explicit entry layout and "
        "a separate evaluation point for the unknown mean. Exact Gaussian moment checks "
        "only: no Lean certificate, no quadratic-mean-differentiability (QMD) claim and "
        "no confidence interval."
    ),
    "nonparametric": "Locally nonparametric model; tangent space is all of L²₀(P).",
    "factorized": (
        "Factorisation p(v₁…v_n) = ∏_j p(v_j | pa(v_j)) in a topological order (a chain, "
        "or a DAG when 'model.conditional_independence' is 'declared'), with each "
        "factor marked 'unrestricted', 'known' or 'parametric'. The tangent "
        "space is DERIVED from the factorisation and those statuses rather than declared: "
        "a known factor drops its score block, shrinking T. Requires 'model.factors'."
    ),
    "nmdp": (
        "Kallus and Uehara's (2020) non-Markov decision-process model M1 over a "
        "trajectory listed in time order in 'model.observation' (s_0, a_0, s_1, a_1, "
        "..., reward): the chain p(s_0) π^b_0(a_0 | s_0) p(s_1 | s_0, a_0) π^b_1(a_1 | "
        "H_s1) ... p(reward | H_a(T)), every factor unknown and free, each reading the "
        "whole history (the behaviour policy unknown). The tangent space is DERIVED "
        "from that factorisation (all of L²₀(P), the telescoping chain blocks), not "
        "declared. Goes with the 'trajectory_policy_value' estimand."
    ),
    "mdp": (
        "Kallus and Uehara's (2020) Markov decision-process model M2 over a trajectory "
        "listed in time order in 'model.observation' (s_0, a_0, s_1, a_1, ..., reward): "
        "the factorisation p(s_0) Π_t π^b_t(a_t | s_t) Π_t p(s_(t+1) | s_t, a_t) · "
        "p(reward | s_T, a_T) -- transitions, the emission and the behaviour policy read "
        "the current state (and action) only (JMLR p. 3), every factor otherwise "
        "unknown and free. The tangent space is DERIVED from that factorisation by the "
        "factorisation compiler (the blocks B(v | pa(v)) of its declared conditional "
        "independences, a proper subspace of L²₀(P)), not declared; the efficient "
        "influence function is the projection of the derived one onto it. "
        f"{count_words(_PV_SEVERAL).capitalize()} stages; goes with the "
        "'trajectory_policy_value' estimand."
    ),
    "score_span": (
        "Restricted submodel whose tangent space is the closed span of declared "
        "centred coordinates: T = span{<generator> − E[<generator>]} ⊊ L²₀(P). "
        "Requires 'model.generator'."
    ),
    "cox_proportional_hazards": (
        "Van der Vaart's (1998, §25.12.1) Cox proportional-hazards model under right "
        "censoring, for the 'cox_ph_score_operator' estimand: θ, the baseline hazard Λ, "
        "the censoring law given the covariate and the covariate law are all "
        "unrestricted. The tangent space is DERIVED from the model, not declared: the "
        "closed linear span of the scores of its four one-dimensional submodel families "
        "(the θ-shift, dΛ_t = (1 + t a) dΛ, the covariate law, the censoring law), each "
        "proved in Lean to be the score of a submodel differentiable in quadratic mean. "
        "'model.observation' lists exactly the estimand's time, event and covariate."
    ),
}

#: Symbols :mod:`autoeif.survival_targets` binds itself (``cox_score_root``).
COX_BUILDER_NAMES = frozenset({"t", "t_lvl", "x_lvl"})

#: Symbols the Cox score operator (:class:`autoeif.tangent.operators.cox.CoxScoreOperator`)
#: binds itself (``cox_ph_score_operator``): its parameterising variable ``s`` and
#: the heads of the cumulative hazard, its increment and the risk-set moments.
COX_OPERATOR_BUILDER_NAMES = frozenset({"s", "Lambda", "dLambda", "L0", "L1", "L2"})

#: The integration variables :func:`autoeif.policy_targets.stochastic_dose_target`
#: binds itself (``stochastic_dose_response``).
DOSE_BUILDER_NAMES = frozenset({"Yprime", "Aprime", "Lprime"})

#: ``trajectory_policy_value`` (stage numbers and models: :data:`POLICY_VALUE_STAGES`):
#: the reasoned refusals. Two stages in a model other than Kallus and Uehara's
#: NON-Markov model M1 (model ``nmdp``) or their Markov model M2 (model ``mdp``: a
#: tangent-space projection).
POLICY_VALUE_TWO_STAGES_MODEL_REFUSAL = (
    "two stages are supported by 'trajectory_policy_value' in Kallus and Uehara's "
    "non-Markov model M1 (model 'nmdp': every factor of the "
    "trajectory free) and in their Markov model M2 (model 'mdp': "
    "the efficient influence function is the projection onto M2's tangent space); no "
    "other model is certified as this kind")
#: Intermediate rewards: AutoEIF's trajectory functional carries ONE terminal reward.
POLICY_VALUE_INTERMEDIATE_REWARD_REFUSAL = (
    "only the LAST stage may name a reward: the trajectory functional carries one "
    "terminal reward (Kallus and Uehara's r_0 = ... = r_(T-1) = 0, a member of every one "
    "of their models); write null for the reward of every earlier stage")
POLICY_VALUE_MANY_STAGES_REFUSAL = (
    "a process with {n} stages is not supported by 'trajectory_policy_value': the "
    f"typed kind derives {count_words(POLICY_VALUE_STAGES, 'and')} stages "
    f"({count_words(_PV_SEVERAL, 'and')} in Kallus and Uehara's "
    "non-Markov model M1, model 'nmdp', and in their Markov model M2, model 'mdp', where "
    "the efficient influence function is the per-stage tangent-space projection). The "
    "Python builder autoeif.mdp.mdp_dr_ope_model (doubly robust off-policy evaluation) "
    "derives, refolds and projects any horizon, but no typed derivation, projection or "
    f"certificate exists for {count_words((_PV_REFUSED,))} or more stages")
#: Several stages in a model other than Kallus and Uehara's M1 or M2.
POLICY_VALUE_SEVERAL_STAGES_MODEL_REFUSAL = (
    "{n} stages are supported by 'trajectory_policy_value' in Kallus and Uehara's "
    "non-Markov model M1 (model 'nmdp') and in their Markov model M2 (model 'mdp', where "
    "the efficient influence function is the projection onto M2's tangent space); no "
    "other model is accepted for this kind")

#: ``discounted_policy_value``: the names the fixed-point derivation
#: introduces (Kallus and Uehara's letters, p. 6), which no coordinate, policy,
#: initial law or discount may spell.
DISCOUNTED_HEAD_NAMES = ("q", "v", "d_e", "d_S", "w", "eta")
DISCOUNTED_GAMMA_ONE_REFUSAL = (
    "γ = 1 is the average-reward problem (the Poisson equation and the stationary law), "
    "a separate scope: this kind is the discounted value, γ in [0, 1) (Kallus and Uehara "
    "p. 5)")
#: The model the kind accepts: Kallus and Uehara's M_3 (Definition 3) with each factor
#: naming its parents, every factor unrestricted; M_3b fixes the first two.
DISCOUNTED_MODEL_REFUSAL = (
    "'discounted_policy_value' accepts Kallus and Uehara's model M_3 (Definition 3) only, "
    "declared as model 'factorized' over the transition in order [{s}, {a}, {r}, {sn}] "
    "with conditional_independence 'declared' and exactly the factors p({s}), p({a} | "
    "{s}), p({r} | {s}, {a}) and p({sn} | {s}, {a}) (the next state independent of the "
    "reward given the state and action), the "
    "last two 'unrestricted' and the first two both 'unrestricted' (M_3) or both "
    "'known' (M_3b, the data's state law and behaviour policy fixed). Got: {got}. A "
    "different model -- the conditional independence dropped, another factor known -- "
    "is a different statistical model and is not derived or certified as this kind")


#: Kinds whose numerical layers support ONLY the nonparametric model, with the
#: reference whose own model that is. Their continuous falsifiers perturb the law
#: along every direction (they never read the model), and the tangent-membership
#: check cannot evaluate Ψ on the finitely supported laws it uses, so under a
#: restricted model nothing would check the candidate against that model's tangent
#: space.
NONPARAMETRIC_ONLY_KINDS = {
    "shifted_policy_mean": "Díaz et al. (2023)",
    "stochastic_dose_response": "Kennedy, Ma, McHugh & Small (2017)",
    "trajectory_policy_value": "Kallus and Uehara (2020)",
}

_IDENT_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def _ident(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise SpecError(f"{field_name!r} must be a non-empty string")
    if not set(value) <= _IDENT_OK or value[0].isdigit():
        raise SpecError(
            f"{field_name!r} must be a plain identifier (letters, digits, underscore); got {value!r}"
        )
    return value


def _rational(value: Any, field_name: str) -> Fraction:
    if isinstance(value, bool):
        raise SpecError(f"{field_name!r} must be a number")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise SpecError(f"{field_name!r} is not an exact rational: {value!r}") from exc
    if isinstance(value, float):
        raise SpecError(
            f"{field_name!r} must be an exact rational (int or 'p/q' string), not a float; "
            "certification uses exact arithmetic"
        )
    raise SpecError(f"{field_name!r} must be a number, got {type(value).__name__}")


#: The optional estimand fields that declare a coordinate's finite support, with the role
#: of the coordinate each one narrows (see :func:`_declared_support`).
_DECLARED_SUPPORT_FIELDS = (("treatment_levels", "treatment"), ("indicator_levels", "indicator"))


def _declared_support(d: Mapping, field: str, role: str, required: Tuple[Fraction, ...]):
    """Optional ``estimand.<field>``: the declared finite support of the ``role`` coordinate.

    ``None`` when absent (no restriction: the numerical test laws then give the
    coordinate three levels). Otherwise a tuple of distinct exact
    levels that includes every level the estimand itself uses, so the declaration
    can narrow the coordinate's support but never remove an arm.
    """
    if field not in d:
        return None
    raw = d[field]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise SpecError(f"'estimand.{field}' must be a non-empty list of exact levels, "
                        f"the declared support of the {role} coordinate")
    levels = tuple(_rational(v, f"estimand.{field}[]") for v in raw)
    if len(set(levels)) != len(levels):
        raise SpecError(f"'estimand.{field}' repeats a level")
    missing = [str(v) for v in required if v not in levels]
    if missing:
        raise SpecError(f"'estimand.{field}' is the support of the {role} coordinate and must "
                        f"contain every level the estimand uses; missing {missing}")
    return levels


def _monomial(value, where: str):
    """Parse ``{"Y": 2, "Z": 1}`` into a canonical, hashable monomial."""
    if not isinstance(value, Mapping) or not value:
        raise SpecError(
            f"{where} must be a non-empty mapping of coordinate to positive "
            f"integer exponent, e.g. {{'Y': 2}}"
        )
    out = []
    total = 0
    for coord, exponent in value.items():
        name = _ident(coord, f"{where} key")
        if not isinstance(exponent, int) or isinstance(exponent, bool) or exponent < 1:
            raise SpecError(f"{where}[{name!r}] must be a positive integer exponent")
        total += exponent
        out.append((name, exponent))
    if total > _MAX_DEGREE:
        raise SpecError(
            f"{where} has total degree {total}; the grammar caps it at {_MAX_DEGREE}"
        )
    return tuple(sorted(out))


def _polynomial_terms(value):
    """Parse the ``terms`` list of a ``polynomial_moment`` estimand."""
    if not isinstance(value, (list, tuple)) or not value:
        raise SpecError(
            "'estimand.terms' must be a non-empty list of "
            "{'coeff': <rational>, 'moments': [<monomial>, ...]}"
        )
    if len(value) > _MAX_TERMS:
        raise SpecError(f"'estimand.terms' has more than {_MAX_TERMS} terms")
    terms = []
    for i, term in enumerate(value):
        where = f"estimand.terms[{i}]"
        if not isinstance(term, Mapping):
            raise SpecError(f"{where} must be a mapping")
        unknown = set(term) - set(NESTED_OBJECT_FIELDS["estimand.terms[]"])
        if unknown:
            raise SpecError(f"unknown fields in {where}: {sorted(unknown)}")
        coeff = _rational(term.get("coeff", 1), f"{where}.coeff")
        moments = term.get("moments", ())
        if not isinstance(moments, (list, tuple)):
            raise SpecError(f"{where}.moments must be a list of monomials")
        if len(moments) > _MAX_FACTORS:
            raise SpecError(
                f"{where}.moments has more than {_MAX_FACTORS} expectation factors"
            )
        parsed = tuple(
            _monomial(m, f"{where}.moments[{j}]") for j, m in enumerate(moments)
        )
        terms.append((coeff, parsed))
    return tuple(terms)


def _monomial_text(mono) -> str:
    return " ".join(c if e == 1 else f"{c}^{e}" for c, e in mono)


_THRESHOLD_OPS = ("<=", "<", ">=", ">")


def _threshold(value, where: str):
    """Parse a threshold into ``(a, b)`` meaning ``a·θ + b``.

    Accepted spellings: an exact rational (a fixed threshold, ``a = 0``); the
    string ``"parameter"`` (the threshold IS the parameter); or a mapping
    ``{"parameter_coeff": a, "constant": b}``. Structure, never expression text.
    """
    if value == "parameter":
        return (Fraction(1), Fraction(0))
    if isinstance(value, Mapping):
        unknown = set(value) - set(NESTED_OBJECT_FIELDS["estimand.score[].indicators[].at"])
        if unknown:
            raise SpecError(f"unknown fields in {where}: {sorted(unknown)}")
        if "parameter_coeff" not in value:
            # No default on purpose: a mapping is the spelling for a threshold
            # that MOVES with the parameter, and a fixed threshold is a bare
            # rational. Defaulting the coefficient would let {'constant': c}
            # silently mean θ + c to one reader and c to another.
            raise SpecError(
                f"{where} must give 'parameter_coeff' (the threshold is "
                f"parameter_coeff·θ + constant); write a fixed threshold as a "
                f"bare rational instead"
            )
        a = _rational(value["parameter_coeff"], f"{where}.parameter_coeff")
        b = _rational(value.get("constant", 0), f"{where}.constant")
        return (a, b)
    return (Fraction(0), _rational(value, where))


def _indicators(value, where: str):
    if not isinstance(value, (list, tuple)):
        raise SpecError(f"{where} must be a list of "
                        "{'of': <coord>, 'op': '<='|'<'|'>='|'>', 'at': <threshold>}")
    out = []
    for j, ind in enumerate(value):
        w = f"{where}[{j}]"
        if not isinstance(ind, Mapping):
            raise SpecError(f"{w} must be a mapping")
        unknown = set(ind) - set(NESTED_OBJECT_FIELDS["estimand.score[].indicators[]"])
        if unknown:
            raise SpecError(f"unknown fields in {w}: {sorted(unknown)}")
        of = _ident(ind.get("of"), f"{w}.of")
        op = ind.get("op", "<=")
        if op not in _THRESHOLD_OPS:
            raise SpecError(f"{w}.op must be one of {list(_THRESHOLD_OPS)}; got {op!r}")
        if "at" not in ind:
            raise SpecError(f"{w} needs 'at': the threshold, an exact rational, "
                            f"the string 'parameter', or "
                            f"{{'parameter_coeff': a, 'constant': b}}")
        out.append((of, op, _threshold(ind["at"], f"{w}.at")))
    return tuple(out)


def _score_terms(value):
    """Parse the ``score`` list of an ``estimating_equation`` estimand.

    ``U(O, θ) = Σ_k coeff_k · θ^{p_k} · Π monomial_k(O) · Π 1{coord ⋈ a·θ + b}``.

    Each term is canonicalised to
    ``(coeff, parameter_power, monomial, indicators)`` with ``monomial`` a
    sorted tuple of ``(coord, exponent)`` and ``indicators`` a tuple of
    ``(coord, op, (a, b))``.
    """
    if not isinstance(value, (list, tuple)) or not value:
        raise SpecError(
            "'estimand.score' must be a non-empty list of "
            "{'coeff': <rational>, 'parameter_power': <int>, "
            "'monomial': {<coord>: <int>}, 'indicators': [...]}"
        )
    if len(value) > _MAX_TERMS:
        raise SpecError(f"'estimand.score' has more than {_MAX_TERMS} terms")
    terms = []
    for i, term in enumerate(value):
        where = f"estimand.score[{i}]"
        if not isinstance(term, Mapping):
            raise SpecError(f"{where} must be a mapping")
        unknown = set(term) - {*NESTED_OBJECT_FIELDS["estimand.score[]"], _COMMENT}
        if unknown:
            raise SpecError(f"unknown fields in {where}: {sorted(unknown)}")
        coeff = _rational(term.get("coeff", 1), f"{where}.coeff")
        power = term.get("parameter_power", 0)
        if (not isinstance(power, int) or isinstance(power, bool)
                or power < 0 or power > _MAX_DEGREE):
            raise SpecError(
                f"{where}.parameter_power must be an integer in 0..{_MAX_DEGREE}"
            )
        mono_raw = term.get("monomial", {})
        if not isinstance(mono_raw, Mapping):
            raise SpecError(f"{where}.monomial must be a mapping of coordinate "
                            f"to positive integer exponent")
        mono = _monomial(mono_raw, f"{where}.monomial") if mono_raw else ()
        inds = _indicators(term.get("indicators", ()), f"{where}.indicators")
        if len(inds) > _MAX_FACTORS:
            raise SpecError(f"{where}.indicators has more than {_MAX_FACTORS} "
                            f"threshold factors")
        terms.append((coeff, power, mono, inds))
    return tuple(terms)


def score_depends_on_parameter(terms) -> bool:
    """Whether any term of a score involves ``θ`` — through a power or a threshold."""
    return any(power >= 1 or any(a != 0 for _, _, (a, _) in inds)
               for _, power, _, inds in terms)


def score_has_parameter_threshold(terms) -> bool:
    """Whether a threshold location moves with ``θ``.

    This is the structural signal that ``∂_θ E_P[U]`` contains a marginal
    DENSITY at that threshold — and therefore that the functional is not
    pathwise differentiable on a finitely supported law.
    """
    return any(a != 0 for _, _, _, inds in terms for _, _, (a, _) in inds)


def score_coordinates(terms):
    """Every observation coordinate a score mentions, sorted."""
    names = set()
    for _, _, mono, inds in terms:
        names.update(c for c, _ in mono)
        names.update(c for c, _, _ in inds)
    return tuple(sorted(names))


def _threshold_text(a: Fraction, b: Fraction, param: str) -> str:
    if a == 0:
        return str(b)
    lead = param if a == 1 else (f"−{param}" if a == -1 else f"{a}·{param}")
    if b == 0:
        return lead
    return f"{lead} + {b}" if b > 0 else f"{lead} − {-b}"


def describe_score(terms, param: str) -> str:
    """Human-readable ``U(O, θ)`` for an estimating equation."""
    parts = []
    for coeff, power, mono, inds in terms:
        factors = []
        if power == 1:
            factors.append(param)
        elif power > 1:
            factors.append(f"{param}^{power}")
        if mono:
            factors.append(_monomial_text(mono))
        for coord, op, (a, b) in inds:
            factors.append(f"1{{{coord} {op} {_threshold_text(a, b, param)}}}")
        body = "·".join(factors) or "1"
        mag = abs(coeff)
        if not factors:
            text = f"{mag}"
        elif mag == 1:
            text = body
        else:
            text = f"{mag}·{body}"
        parts.append(f"−{text}" if coeff < 0 else text)
    joined = parts[0]
    for part in parts[1:]:
        joined += f" − {part[1:]}" if part.startswith("−") else f" + {part}"
    return joined


def describe_polynomial(terms) -> str:
    """Human-readable ``Σ coeff · Π E[monomial]``."""
    parts = []
    for coeff, moments in terms:
        factors = "".join(f"E_P[{_monomial_text(m)}]" for m in moments) or "1"
        if coeff == 1 and moments:
            parts.append(factors)
        elif coeff == -1 and moments:
            parts.append(f"−{factors}")
        else:
            parts.append(f"{coeff}·{factors}")
    joined = parts[0]
    for part in parts[1:]:
        joined += f" − {part[1:]}" if part.startswith("−") else f" + {part}"
    return joined


@dataclass(frozen=True)
class EstimandSpec:
    kind: str
    params: Mapping[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(d: Any) -> "EstimandSpec":
        if not isinstance(d, Mapping):
            raise SpecError("'estimand' must be a mapping")
        kind = d.get("kind")
        if kind not in SUPPORTED_ESTIMANDS:
            raise SpecError(
                f"unsupported estimand kind {kind!r}; supported: {sorted(SUPPORTED_ESTIMANDS)}"
            )
        params: Dict[str, Any] = {}
        if kind == "expression":
            from .target import TargetError, parse_program

            unknown = set(d) - {"kind", "program", _COMMENT}
            if unknown:
                raise SpecError(f"unknown expression estimand fields: {sorted(unknown)}")
            try:
                return EstimandSpec(kind, {"program": parse_program(d.get("program"))})
            except TargetError as exc:
                raise SpecError(f"estimand.program: {exc}") from exc
        if kind == "constant":
            params["value"] = _rational(d.get("value", 1), "estimand.value")
        elif kind in ("mean", "variance"):
            params["of"] = _ident(d.get("of"), "estimand.of")
        elif kind == "moment":
            params["of"] = _ident(d.get("of"), "estimand.of")
            k = d.get("power", 2)
            if not isinstance(k, int) or isinstance(k, bool) or k < 1 or k > 8:
                raise SpecError("'estimand.power' must be an integer in 1..8")
            params["power"] = k
        elif kind == "covariance":
            params["of"] = _ident(d.get("of"), "estimand.of")
            params["other"] = _ident(d.get("other"), "estimand.other")
            if params["of"] == params["other"]:
                raise SpecError(
                    "'estimand.of' and 'estimand.other' must differ; for "
                    "Cov(Y,Y) use estimand kind 'variance'"
                )
        elif kind == "ratio_of_means":
            params["numerator"] = _ident(d.get("numerator"), "estimand.numerator")
            params["denominator"] = _ident(d.get("denominator"),
                                           "estimand.denominator")
        elif kind == "mar_mean":
            params["outcome"] = _ident(d.get("outcome"), "estimand.outcome")
            params["indicator"] = _ident(d.get("indicator"), "estimand.indicator")
            params["covariate"] = _ident(d.get("covariate"), "estimand.covariate")
            support = _declared_support(d, "indicator_levels", "indicator", (Fraction(1),))
            if support is not None:
                params["indicator_levels"] = support
        elif kind == "iterated_mean":
            params["of"] = _ident(d.get("of"), "estimand.of")
            given = d.get("given")
            if isinstance(given, str):
                given = [given]
            if not isinstance(given, (list, tuple)) or not given:
                raise SpecError(
                    "'estimand.given' must name the conditioning coordinate(s), "
                    "e.g. 'given': 'Z' or ['Z', 'W']"
                )
            cond = tuple(_ident(c, "estimand.given[]") for c in given)
            if len(set(cond)) != len(cond):
                raise SpecError("'estimand.given' contains duplicates")
            if params["of"] in cond:
                raise SpecError(
                    "'estimand.of' may not also appear in 'estimand.given'; "
                    "E[Y | Y] is not a statistical functional"
                )
            params["given"] = cond
        elif kind == "expected_conditional_variance":
            params["of"] = _ident(d.get("of"), "estimand.of")
            given = d.get("given")
            if isinstance(given, str):
                given = [given]
            if not isinstance(given, (list, tuple)) or not given:
                raise SpecError(
                    "'estimand.given' must name the conditioning coordinate(s), "
                    "e.g. 'given': 'Z' or ['Z', 'W']"
                )
            cond = tuple(_ident(c, "estimand.given[]") for c in given)
            if len(set(cond)) != len(cond):
                raise SpecError("'estimand.given' contains duplicates")
            if params["of"] in cond:
                raise SpecError(
                    "'estimand.of' may not also appear in 'estimand.given'; "
                    "E[(Y − E[Y | Y])²] is identically zero"
                )
            params["given"] = cond
        elif kind == "potential_outcome_mean":
            params["outcome"] = _ident(d.get("outcome"), "estimand.outcome")
            params["treatment"] = _ident(d.get("treatment"), "estimand.treatment")
            params["covariate"] = _ident(d.get("covariate"), "estimand.covariate")
            params["level"] = _rational(d.get("level", 1), "estimand.level")
            support = _declared_support(d, "treatment_levels", "treatment", (params["level"],))
            if support is not None:
                params["treatment_levels"] = support
        elif kind == "ate":
            params["outcome"] = _ident(d.get("outcome"), "estimand.outcome")
            params["treatment"] = _ident(d.get("treatment"), "estimand.treatment")
            params["covariate"] = _ident(d.get("covariate"), "estimand.covariate")
            levels = d.get("levels", [1, 0])
            if not isinstance(levels, (list, tuple)) or len(levels) != 2:
                raise SpecError(
                    "'estimand.levels' must be a two-element list "
                    "[treated, control]; the ATE is a contrast of exactly two "
                    "potential-outcome means"
                )
            treated = _rational(levels[0], "estimand.levels[0]")
            control = _rational(levels[1], "estimand.levels[1]")
            if treated == control:
                raise SpecError(
                    "'estimand.levels' are identical, so the contrast is "
                    "identically zero; that is not an average treatment effect"
                )
            params["levels"] = (treated, control)
            support = _declared_support(d, "treatment_levels", "treatment", (treated, control))
            if support is not None:
                params["treatment_levels"] = support
        elif kind == "optimal_rule_value":
            params["outcome"] = _ident(d.get("outcome"), "estimand.outcome")
            params["treatment"] = _ident(d.get("treatment"), "estimand.treatment")
            params["covariate"] = _ident(d.get("covariate"), "estimand.covariate")
            levels = d.get("levels", [1, 0])
            if not isinstance(levels, (list, tuple)) or len(levels) != 2:
                raise SpecError(
                    "'estimand.levels' must be a two-element list; the optimal "
                    "rule chooses between exactly two treatment levels")
            first = _rational(levels[0], "estimand.levels[0]")
            second = _rational(levels[1], "estimand.levels[1]")
            if first == second:
                raise SpecError(
                    "'estimand.levels' are identical; the maximum of an arm "
                    "with itself is that arm's mean, not a rule's value")
            params["levels"] = (first, second)
            hyps = d.get("hypotheses", [])
            if not isinstance(hyps, (list, tuple)) or not all(isinstance(h, str) for h in hyps):
                raise SpecError("'estimand.hypotheses' must be a list of names")
            unknown_h = sorted(set(hyps) - set(OPTIMAL_RULE_HYPOTHESES))
            if unknown_h:
                raise SpecError(
                    f"unknown 'estimand.hypotheses' {unknown_h}; the closed set is "
                    f"{list(OPTIMAL_RULE_HYPOTHESES)}. A hypothesis is a declared "
                    f"name with a fixed formal statement, never free text")
            params["hypotheses"] = tuple(sorted(set(hyps)))
        elif kind == "incremental_propensity_mean":
            params["outcome"] = _ident(d.get("outcome"), "estimand.outcome")
            params["treatment"] = _ident(d.get("treatment"), "estimand.treatment")
            params["covariate"] = _ident(d.get("covariate"), "estimand.covariate")
            raw_delta = d.get("delta")
            if isinstance(raw_delta, str) and raw_delta.isidentifier():
                params["delta"] = raw_delta
                params["delta_symbolic"] = True
            else:
                delta = _rational(raw_delta, "estimand.delta")
                if delta <= 0:
                    raise SpecError(
                        "'estimand.delta' must be positive: it multiplies the odds "
                        "of treatment, and δ ≤ 0 is not an odds ratio")
                params["delta"] = delta
                params["delta_symbolic"] = False
        elif kind == "incremental_propensity_longitudinal":
            params["outcome"] = _ident(d.get("outcome"), "estimand.outcome")
            raw_stages = d.get("stages")
            if not isinstance(raw_stages, (list, tuple)) or not all(
                    isinstance(st, (list, tuple)) and len(st) == 2 for st in raw_stages):
                raise SpecError("'estimand.stages' must be a list of [covariate, treatment] "
                                "pairs, in time order")
            if len(raw_stages) != 2:
                raise SpecError(
                    f"'estimand.stages' has {len(raw_stages)} stage(s); this kind is the "
                    f"TWO-stage intervention (one stage is 'incremental_propensity_mean')")
            stages = tuple((_ident(c, "estimand.stages[][0]"), _ident(a, "estimand.stages[][1]"))
                           for c, a in raw_stages)
            stage_names = [params["outcome"]] + [n for st in stages for n in st]
            if len(set(stage_names)) != len(stage_names):
                raise SpecError("'estimand.stages' and 'estimand.outcome' must name distinct "
                                "coordinates")
            params["stages"] = stages
            raw_delta = d.get("delta")
            if isinstance(raw_delta, str) and raw_delta.isidentifier():
                params["delta"] = raw_delta
                params["delta_symbolic"] = True
            else:
                delta = _rational(raw_delta, "estimand.delta")
                if delta <= 0:
                    raise SpecError(
                        "'estimand.delta' must be positive: it multiplies the odds "
                        "of treatment, and δ ≤ 0 is not an odds ratio")
                params["delta"] = delta
                params["delta_symbolic"] = False
        elif kind == "modified_treatment_policy_longitudinal":
            params["outcome"] = _ident(d.get("outcome"), "estimand.outcome")
            raw_stages = d.get("stages")
            if not isinstance(raw_stages, (list, tuple)) or not all(
                    isinstance(st, (list, tuple)) and len(st) == 2 for st in raw_stages):
                raise SpecError("'estimand.stages' must be a list of [covariate, treatment] "
                                "pairs, in time order")
            if len(raw_stages) != 2:
                raise SpecError(
                    f"'estimand.stages' has {len(raw_stages)} stage(s); this kind is the "
                    f"TWO-stage policy (one stage is 'modified_treatment_policy_mean')")
            stages = tuple((_ident(c, "estimand.stages[][0]"), _ident(a, "estimand.stages[][1]"))
                           for c, a in raw_stages)
            stage_names = [params["outcome"]] + [n for st in stages for n in st]
            if len(set(stage_names)) != len(stage_names):
                raise SpecError("'estimand.stages' and 'estimand.outcome' must name distinct "
                                "coordinates")
            raw_pol = d.get("policy")
            if not isinstance(raw_pol, (list, tuple)) or len(raw_pol) != 2:
                raise SpecError("'estimand.policy' must be two tables, one per stage")
            tables = []
            for t, tab in enumerate(raw_pol, start=1):
                if not isinstance(tab, (list, tuple)) or not all(
                        isinstance(r, (list, tuple)) and len(r) == 3 for r in tab):
                    raise SpecError(f"'estimand.policy[{t - 1}]' must be [[a, l, image], ...]")
                cells = {}
                for a, lv, img in tab:
                    key = (_rational(a, "estimand.policy[][][0]"),
                           _rational(lv, "estimand.policy[][][1]"))
                    if key in cells:
                        raise SpecError(f"stage {t}'s policy maps the cell {key} twice")
                    cells[key] = _rational(img, "estimand.policy[][][2]")
                if set(cells) != {(a, lv) for a in (0, 1) for lv in (0, 1)}:
                    raise SpecError(f"stage {t}'s policy must map every cell of {{0,1}}² "
                                    f"exactly once")
                if any(v not in (0, 1) for v in cells.values()):
                    raise SpecError(f"stage {t}'s policy maps outside the binary support")
                tables.append(tuple(sorted(cells.items())))
            params["stages"] = stages
            params["policy"] = tuple(tables)
        elif kind == "stochastic_mediation_tilt":
            for role in ("outcome", "treatment", "mediator", "covariate"):
                params[role] = _ident(d.get(role), f"estimand.{role}")
            roles = [params[k] for k in ("outcome", "treatment", "mediator", "covariate")]
            if len(set(roles)) != 4:
                raise SpecError("'estimand.outcome', 'treatment', 'mediator' and "
                                "'covariate' must name four distinct coordinates")
            raw_eps = d.get("epsilon")
            if isinstance(raw_eps, str) and raw_eps.isidentifier():
                params["epsilon"] = raw_eps
                params["epsilon_symbolic"] = True
            else:
                eps = _rational(raw_eps, "estimand.epsilon")
                if eps <= 0:
                    raise SpecError("'estimand.epsilon' must be positive: it is exp(δ), "
                                    "the tilt's odds multiplier")
                params["epsilon"] = eps
                params["epsilon_symbolic"] = False
        elif kind == "transported_mediation":
            tm_roles = ("population", "covariate", "treatment", "intermediate", "mediator",
                        "outcome")
            for role in tm_roles:
                params[role] = _ident(d.get(role), f"estimand.{role}")
            if len({params[r] for r in tm_roles}) != len(tm_roles):
                raise SpecError("'estimand.population', 'covariate', 'treatment', "
                                "'intermediate', 'mediator' and 'outcome' must name six "
                                "distinct coordinates")
            arms = []
            for arm_key in ("active", "control"):
                lv = _rational(d.get(arm_key), f"estimand.{arm_key}")
                if lv not in (0, 1):
                    raise SpecError(f"'estimand.{arm_key}' must be 0 or 1: the treatment "
                                    f"is binary")
                arms.append(int(lv))
            if arms[0] == arms[1]:
                raise SpecError("'estimand.active' (a') and 'estimand.control' (a*) must "
                                "be the two different levels")
            params["active"], params["control"] = arms
        elif kind == "modified_treatment_policy_mean":
            params["outcome"] = _ident(d.get("outcome"), "estimand.outcome")
            params["treatment"] = _ident(d.get("treatment"), "estimand.treatment")
            params["covariate"] = _ident(d.get("covariate"), "estimand.covariate")

            def _levels(raw, field):
                if not isinstance(raw, (list, tuple)) or not raw:
                    raise SpecError(f"'estimand.{field}' must be a non-empty list of levels")
                out = tuple(_rational(v, f"estimand.{field}[]") for v in raw)
                if len(set(out)) != len(out):
                    raise SpecError(f"'estimand.{field}' repeats a level")
                return out
            levels = _levels(d.get("levels"), "levels")
            cov_levels = _levels(d.get("covariate_levels"), "covariate_levels")
            raw_pol = d.get("policy")
            if not isinstance(raw_pol, (list, tuple)) or not all(
                    isinstance(pr, (list, tuple)) and len(pr) == 2 for pr in raw_pol):
                raise SpecError("'estimand.policy' must be a list of [level, image] pairs")
            pol = {}
            for a, b in raw_pol:
                a_, b_ = _rational(a, "estimand.policy[][0]"), _rational(b, "estimand.policy[][1]")
                if a_ in pol:
                    raise SpecError(f"'estimand.policy' maps level {a_} twice")
                pol[a_] = b_
            if set(pol) != set(levels):
                raise SpecError("'estimand.policy' must map every declared level exactly once")
            if any(b not in levels for b in pol.values()):
                raise SpecError("'estimand.policy' maps a level outside the declared support; "
                                "the policy must map the support into itself")
            params["levels"] = levels
            params["covariate_levels"] = cov_levels
            params["policy"] = tuple(sorted(pol.items()))
        elif kind == "cox_score_root":
            for role in ("time", "event", "covariate"):
                params[role] = _ident(d.get(role), f"estimand.{role}")
            cox_roles = {params["time"], params["event"], params["covariate"]}
            if len(cox_roles) != 3:
                raise SpecError("'estimand.time', 'estimand.event' and 'estimand.covariate' "
                                "must name three distinct coordinates")
            params["parameter"] = _ident(d.get("parameter", "w"), "estimand.parameter")
            if params["parameter"] in cox_roles:
                raise SpecError("'estimand.parameter' names a coordinate; the hazard "
                                "ratio w is a scalar, not an observed variable")
            # The scale of the REPORTED target. Absent means the hazard ratio w; only
            # the non-default value is stored, so a spec without the field serialises
            # and hashes without it.
            scale = d.get("scale", "hazard_ratio")
            if scale not in ("hazard_ratio", "log"):
                raise SpecError(f"'estimand.scale' must be 'hazard_ratio' (the target is the "
                                f"hazard ratio w = exp(β)) or 'log' (the target is the Cox "
                                f"coefficient β = log w); got {scale!r}")
            if scale == "log":
                params["scale"] = "log"
            # The production builder's own symbols: the risk-set level t and the
            # closure's held levels (a role with one of these
            # names would make the derivation fail without a reason).
            taken = sorted((cox_roles | {params["parameter"]}) & COX_BUILDER_NAMES)
            if taken:
                raise SpecError(f"{taken} are the Cox builder's own symbols (the risk-set "
                                f"level and the closure's held levels); rename them")
        elif kind == "cox_ph_score_operator":
            for role in ("time", "event", "covariate"):
                params[role] = _ident(d.get(role), f"estimand.{role}")
            ph_roles = {params["time"], params["event"], params["covariate"]}
            if len(ph_roles) != 3:
                raise SpecError("'estimand.time', 'estimand.event' and 'estimand.covariate' "
                                "must name three distinct coordinates")
            params["parameter"] = _ident(d.get("parameter", "theta"), "estimand.parameter")
            if params["parameter"] in ph_roles:
                raise SpecError("'estimand.parameter' names a coordinate; the regression "
                                "coefficient θ is a scalar, not an observed variable")
            taken = sorted((ph_roles | {params["parameter"]}) & COX_OPERATOR_BUILDER_NAMES)
            if taken:
                raise SpecError(f"{taken} are the Cox score operator's own symbols (its "
                                f"variable s, the cumulative hazard and its increment, the "
                                f"risk-set moments); rename them")
        elif kind == "shifted_policy_mean":
            for role in ("outcome", "treatment", "covariate"):
                params[role] = _ident(d.get(role), f"estimand.{role}")
            spm_roles = {params["outcome"], params["treatment"], params["covariate"]}
            if len(spm_roles) != 3:
                raise SpecError("'estimand.outcome', 'estimand.treatment' and "
                                "'estimand.covariate' must name three distinct coordinates")
            raw_delta = d.get("delta")
            if isinstance(raw_delta, str) and raw_delta.isidentifier():
                if raw_delta in spm_roles:
                    raise SpecError("'estimand.delta' names a coordinate; the shift is "
                                    "a scalar, not an observed variable")
                params["delta"] = raw_delta
                params["delta_symbolic"] = True
            else:
                # Either sign, and zero: the translation is defined for every real
                # δ, and δ = 0 is the plain mean E[Y] (the reduction the shifted-policy tests check).
                params["delta"] = _rational(raw_delta, "estimand.delta")
                params["delta_symbolic"] = False
        elif kind == "stochastic_dose_response":
            for role in ("outcome", "treatment", "covariate"):
                params[role] = _ident(d.get(role), f"estimand.{role}")
            sdr_roles = (params["outcome"], params["treatment"], params["covariate"])
            if len(set(sdr_roles)) != 3:
                raise SpecError("'estimand.outcome', 'estimand.treatment' and "
                                "'estimand.covariate' must name three distinct coordinates")
            taken = sorted(set(sdr_roles) & DOSE_BUILDER_NAMES)
            if taken:
                raise SpecError(f"{taken} are the dose-response builder's own integration "
                                f"variables; rename them")
            # The derivation names the joint density head f_<A>_<L> (registry order)
            # and each marginal head f_<coordinate>: a coordinate spelled like the
            # joint head would make two different densities one symbol.
            sdr_a, sdr_l = params["treatment"], params["covariate"]
            clash = sorted(set(sdr_roles) & {f"{sdr_a}_{sdr_l}", f"{sdr_l}_{sdr_a}"})
            if clash:
                raise SpecError(f"the coordinate name(s) {clash} spell the joint density "
                                f"head of ({sdr_a}, {sdr_l}): its marginal density f_<name> "
                                f"would be the same symbol as the joint density; rename it")
            intervention = d.get("intervention_density", "marginal")
            if intervention != "marginal":
                raise SpecError(
                    f"'estimand.intervention_density' = {intervention!r} is not this "
                    f"estimand: Kennedy et al.'s ψ redraws the treatment from its OWN "
                    f"marginal density ϖ under the same law P ('marginal' is the only "
                    f"value). A fixed, known intervention density is a different "
                    f"functional -- its influence function W(Y − μ) + T_L − ψ has no "
                    f"T_A block and is centred at ψ, not 2ψ -- and it is not certified "
                    f"as this kind")
            params["intervention_density"] = "marginal"
        elif kind == "trajectory_policy_value":
            raw_stages = d.get("stages")
            if not isinstance(raw_stages, (list, tuple)) or not raw_stages:
                raise SpecError("'estimand.stages' must be a non-empty list of [state, "
                                "action, reward] triples, in time order")
            if len(raw_stages) > max(POLICY_VALUE_STAGES):
                raise SpecError("'estimand.stages': " + POLICY_VALUE_MANY_STAGES_REFUSAL
                                .format(n=len(raw_stages)))
            if not all(isinstance(st, (list, tuple)) and len(st) == 3 for st in raw_stages):
                raise SpecError("'estimand.stages' must be a list of [state, action, "
                                "reward] triples, in time order")
            if any(st[2] is not None for st in raw_stages[:-1]) or raw_stages[-1][2] is None:
                raise SpecError("'estimand.stages': " + POLICY_VALUE_INTERMEDIATE_REWARD_REFUSAL)
            pv_stages = tuple((_ident(st[0], "estimand.stages[][0]"),
                               _ident(st[1], "estimand.stages[][1]"),
                               None if st[2] is None else _ident(st[2], "estimand.stages[][2]"))
                              for st in raw_stages)
            pv_names = [n for st in pv_stages for n in st if n is not None]
            if len(set(pv_names)) != len(pv_names):
                raise SpecError("'estimand.stages' must name distinct coordinates (a "
                                "state, an action and a reward per stage)")
            # The builder integrates each coordinate out under the dummy <name>prime
            # (`mdp._estimand._prime_for`): a coordinate spelled like another one's
            # dummy would be captured by that integral.
            primed = sorted(n for n in pv_names if any(n == f"{m}prime" for m in pv_names))
            if primed:
                raise SpecError(f"{primed} spell the policy-value builder's own integration "
                                f"variables (<coordinate>prime); rename them")
            pv_policy = _ident(d.get("policy", "pi_e"), "estimand.policy")
            # The derivation names the marginal density of every history prefix
            # f_<c_1>_..._<c_k> (S0, S0 A0, S0 A0 S1, ...) and each coordinate's own
            # marginal f_<c>; the joint is f.
            pv_traj = [n for st in pv_stages for n in st[:2]]
            prefixes = ["_".join(pv_traj[:k]) for k in range(1, len(pv_traj) + 1)]
            heads = {"f"} | {f"f_{h}" for h in prefixes} | {f"f_{n}" for n in pv_names}
            if pv_policy in pv_names or pv_policy in heads:
                raise SpecError(f"'estimand.policy' = {pv_policy!r} names a coordinate or a "
                                f"density head of the derivation; the evaluation policy is "
                                f"a fixed function of (action, state)")
            # A coordinate spelled like a joint head's suffix (``S0_A0``) would make
            # its own marginal f_<name> the same symbol as that joint density.
            # A one-coordinate prefix is only that coordinate, even when its
            # name contains underscores; joint prefixes have at least two.
            clash = sorted(set(pv_names) & (set(prefixes[1:])
                                            | {f"{pv_traj[1]}_{pv_traj[0]}"}))
            if clash:
                raise SpecError(f"the coordinate name(s) {clash} spell a joint density "
                                f"head of the history: its marginal density f_<name> "
                                f"would be the same symbol; rename it")
            state_measure = d.get("state_measure", "lebesgue")
            if state_measure not in ("lebesgue", "counting"):
                raise SpecError(f"'estimand.state_measure' must be 'lebesgue' (a "
                                f"continuous state) or 'counting' (a discrete state), not "
                                f"{state_measure!r}")
            params["stages"] = pv_stages
            params["policy"] = pv_policy
            params["state_measure"] = state_measure
        elif kind == "discounted_policy_value":
            dp_roles: Dict[str, str] = {}
            for dp_key, default in (("state", "S"), ("action", "A"), ("reward", "R"),
                                    ("next_state", "S_next")):
                dp_roles[dp_key] = _ident(d.get(dp_key, default), f"estimand.{dp_key}")
            if len(set(dp_roles.values())) != 4:
                raise SpecError("'discounted_policy_value' names four distinct coordinates: "
                                "the state, the action, the reward and the next state")
            dp_policy = _ident(d.get("policy", "pi_e"), "estimand.policy")
            dp_initial = _ident(d.get("initial_law", "nu0"), "estimand.initial_law")
            raw_gamma = d.get("gamma")
            if raw_gamma is None:
                raise SpecError("'discounted_policy_value' requires 'estimand.gamma': an exact "
                                "rational in [0, 1) or the name of a symbolic discount")
            gamma_name = None
            if isinstance(raw_gamma, str) and raw_gamma and (raw_gamma[0].isalpha()
                                                             or raw_gamma[0] == "_"):
                gamma_name = _ident(raw_gamma, "estimand.gamma")
                gamma_val = None
            else:
                gamma_val = _rational(raw_gamma, "estimand.gamma")
                if gamma_val == 1:
                    raise SpecError("'estimand.gamma' = 1: " + DISCOUNTED_GAMMA_ONE_REFUSAL)
                if not (0 <= gamma_val < 1):
                    raise SpecError(f"'estimand.gamma' = {gamma_val} is outside the "
                                    f"discounted domain [0, 1) (Kallus and Uehara p. 5)")
            normalisation = d.get("normalisation", "one_minus_gamma")
            if normalisation != "one_minus_gamma":
                raise SpecError(
                    f"'estimand.normalisation' = {normalisation!r}: this kind is Kallus and "
                    f"Uehara's NORMALISED value (p. 5, c_T(γ) = (Σ_t γ^t)^(-1) → 1 − γ); "
                    f"another normalisation is a different target, not certified as this "
                    f"kind (the DSL derives any fixed normalisation)")
            state_measure = d.get("state_measure", "lebesgue")
            if state_measure not in ("lebesgue", "counting"):
                raise SpecError(f"'estimand.state_measure' must be 'lebesgue' (a "
                                f"continuous state) or 'counting' (a discrete state), not "
                                f"{state_measure!r}")
            dp_s, dp_a = dp_roles["state"], dp_roles["action"]
            reserved = (set(DISCOUNTED_HEAD_NAMES) | {"f", f"f_{dp_s}_{dp_a}"}
                        | {f"f_{c}" for c in dp_roles.values()})
            named = [*dp_roles.values(), dp_policy, dp_initial] + ([gamma_name]
                                                                 if gamma_name else [])
            clash = sorted(set(named) & reserved)
            if clash or len(set(named)) != len(named):
                raise SpecError(
                    f"'discounted_policy_value': {clash or 'repeated names'} -- the "
                    f"coordinates, the policy, the initial law and the discount need distinct "
                    f"names, none of them a name the derivation introduces "
                    f"({', '.join(sorted(reserved))})")
            params.update(dp_roles)
            params["policy"] = dp_policy
            params["initial_law"] = dp_initial
            params["gamma"] = gamma_val
            params["gamma_name"] = gamma_name
            params["gamma_symbolic"] = gamma_name is not None
            params["normalisation"] = "one_minus_gamma"
            params["state_measure"] = state_measure
        elif kind == "cdf":
            params["of"] = _ident(d.get("of"), "estimand.of")
            params["at"] = _rational(d.get("at", 0), "estimand.at")
        elif kind == "polynomial_moment":
            params["terms"] = _polynomial_terms(d.get("terms"))
        elif kind == "ratio_of_polynomials":
            for side in ("numerator", "denominator"):
                block = d.get(side)
                if not isinstance(block, Mapping):
                    raise SpecError(
                        f"'estimand.{side}' must be a mapping with a 'terms' "
                        f"list, in the form of a 'polynomial_moment' estimand"
                    )
                extra = set(block) - {"terms", _COMMENT}
                if extra:
                    raise SpecError(
                        f"unknown fields in estimand.{side}: {sorted(extra)}"
                    )
                params[side] = _polynomial_terms(block.get("terms"))
            # Belt and braces: `_polynomial_terms` already refuses an empty
            # list, but a denominator with no terms is identically zero, which
            # makes Ψ undefined at *every* P rather than merely at some. That is
            # worth refusing here too so it cannot become reachable by a later
            # loosening of the polynomial grammar.
            if not params["denominator"]:
                raise SpecError(
                    "'estimand.denominator' has no terms, so Ψ is undefined"
                )
        elif kind == "estimating_equation":
            params["parameter"] = _ident(d.get("parameter"), "estimand.parameter")
            params["score"] = _score_terms(d.get("score"))
            if not score_depends_on_parameter(params["score"]):
                raise SpecError(
                    "'estimand.score' does not involve the parameter at all, so "
                    "E_P[U(O, θ)] = 0 does not define θ; give some term a "
                    "'parameter_power' >= 1 or a threshold that moves with it"
                )
            bracket = d.get("bracket")
            if not isinstance(bracket, (list, tuple)) or len(bracket) != 2:
                raise SpecError(
                    "'estimand.bracket' must be [lo, hi]: the interval in which "
                    "the root of E_P[U(O, θ)] = 0 is sought. A Z-estimand is only "
                    "defined together with such an identification region, so it "
                    "is declared rather than guessed"
                )
            lo = _rational(bracket[0], "estimand.bracket[0]")
            hi = _rational(bracket[1], "estimand.bracket[1]")
            if not lo < hi:
                raise SpecError("'estimand.bracket' must satisfy lo < hi")
            params["bracket"] = (lo, hi)
        elif kind == "fixed_reference_selected_mean":
            params["outcome"] = _ident(d.get("outcome"), "estimand.outcome")
            params["indicator"] = _ident(d.get("indicator"), "estimand.indicator")
            params["covariate"] = _ident(d.get("covariate"), "estimand.covariate")
            # The SYMBOL NAMES the derivation registered, not new mathematics.
            # They are parameters rather than literals because the certificate
            # renders Lean binders from them and the IR the report displays uses
            # exactly these heads; a hard-coded `p_0` would silently certify a
            # formula whose density head is called something else.
            params["reference_density"] = _ident(
                d.get("reference_density", "p_0"), "estimand.reference_density")
            params["selected_density"] = _ident(
                d.get("selected_density", "f_X_R"), "estimand.selected_density")
            params["regression"] = _ident(
                d.get("regression", "y"), "estimand.regression")
            names = (params["reference_density"], params["selected_density"],
                     params["regression"])
            if len(set(names)) != len(names):
                raise SpecError(
                    "'estimand.reference_density', 'estimand.selected_density' "
                    "and 'estimand.regression' must be three distinct symbols; "
                    f"got {list(names)}")
            clash = sorted(set(names) & {params["outcome"], params["indicator"],
                                         params["covariate"]})
            if clash:
                raise SpecError(
                    f"{clash} name(s) are used both as an observation "
                    f"coordinate and as a function symbol")
            # WHICH DOMINATING MEASURE p_0 is a density with respect to. This is
            # the ONLY difference between the continuous-covariate case
            # and the discrete-covariate case: same candidate, same
            # candidate hash, different declared measure. It is recorded here so
            # a certificate can be bound to one of them rather than being
            # ambiguous between the two.
            rm = d.get("reference_measure", "lebesgue")
            if rm not in ("lebesgue", "counting"):
                raise SpecError(
                    "'estimand.reference_measure' must be 'lebesgue' (continuous "
                    f"covariate) or 'counting' (discrete covariate); got {rm!r}")
            params["reference_measure"] = rm
            # The sealed density-binding table's SHA-256, when the caller has
            # one. Optional, and never load-bearing for the mathematics: it is
            # provenance, bound into the certificate so that two runs sharing a
            # candidate hash cannot be confused for one another.
            tbl = d.get("density_table_sha256")
            if tbl is not None:
                if (not isinstance(tbl, str) or len(tbl) != 64
                        or any(c not in "0123456789abcdef" for c in tbl)):
                    raise SpecError(
                        "'estimand.density_table_sha256' must be a 64-character "
                        "lowercase hex SHA-256 digest")
                params["density_table_sha256"] = tbl
            # The fixed, known reference law G_0 itself, when the caller
            # declares it -- which the independent numerical layer needs to
            # EVALUATE Ψ. A pmf on the covariate's support, so it requires the
            # counting measure; nothing in it is estimated or sampled. Optional:
            # without it the numerical layer says it cannot evaluate Ψ rather
            # than inventing a G_0. This is not a second sample: G_0 does not
            # move with P and the observation model is unchanged.
            rl = d.get("reference_law")
            if rl is not None:
                if rm != "counting":
                    raise SpecError(
                        "'estimand.reference_law' is a probability table, so it "
                        "needs 'reference_measure': 'counting'; a Lebesgue "
                        "reference density cannot be declared as a table")
                if (not isinstance(rl, Mapping) or set(rl) - {"points", "weights", _COMMENT}
                        or not isinstance(rl.get("points"), list)
                        or not isinstance(rl.get("weights"), list)
                        or len(rl["points"]) != len(rl["weights"]) or not rl["points"]):
                    raise SpecError(
                        "'estimand.reference_law' must be {'points': [...], "
                        "'weights': [...]} with one weight per point")
                pts = [_rational(v, "estimand.reference_law.points")
                       for v in rl["points"]]
                ws = [_rational(v, "estimand.reference_law.weights")
                      for v in rl["weights"]]
                if len(set(pts)) != len(pts):
                    raise SpecError("'estimand.reference_law.points' must be distinct")
                if any(w < 0 for w in ws) or sum(ws) != 1:
                    raise SpecError(
                        "'estimand.reference_law.weights' must be non-negative "
                        f"and sum to exactly 1; they sum to {sum(ws)}")
                params["reference_law"] = tuple(zip(pts, ws))
        unknown = set(d) - {"kind", "value", "of", "power", "other", "numerator",
                            "denominator", "outcome", "indicator", "covariate",
                            "given", "terms", "at", "treatment", "level",
                            "levels", "parameter", "score", "bracket",
                            "reference_density", "selected_density",
                            "regression", "reference_measure",
                            "density_table_sha256", "reference_law",
                            "hypotheses", "delta", "covariate_levels",
                            "policy", "stages", "mediator", "epsilon", "population",
                            "intermediate", "active", "control", "time", "event",
                            "intervention_density", "state_measure", "state", "action",
                            "reward", "next_state", "initial_law", "gamma",
                            "normalisation", "treatment_levels", "indicator_levels",
                            "scale", _COMMENT}
        if unknown:
            raise SpecError(f"unknown estimand fields: {sorted(unknown)}")
        if "scale" in d and kind != "cox_score_root":
            raise SpecError(
                f"'estimand.scale' belongs to the 'cox_score_root' kind only; {kind!r} does "
                f"not read it, so it would be silently ignored")
        # In the shared allow-list above, but read by one kind only: anywhere else it
        # would be silently ignored.
        if "treatment_levels" in d and kind not in DECLARED_SUPPORT_KINDS["treatment_levels"]:
            raise SpecError(
                f"'estimand.treatment_levels' belongs to the 'potential_outcome_mean' and "
                f"'ate' kinds only; {kind!r} does not read it, so it would be silently "
                f"ignored")
        if "indicator_levels" in d and kind not in DECLARED_SUPPORT_KINDS["indicator_levels"]:
            raise SpecError(
                f"'estimand.indicator_levels' belongs to the 'mar_mean' kind only; "
                f"{kind!r} does not read it, so it would be silently ignored")
        if "intervention_density" in d and kind != "stochastic_dose_response":
            raise SpecError(
                f"'estimand.intervention_density' belongs to the "
                f"'stochastic_dose_response' kind only; {kind!r} does not read it, so "
                f"it would be silently ignored")
        if "state_measure" in d and kind not in ("trajectory_policy_value",
                                                   "discounted_policy_value"):
            raise SpecError(
                f"'estimand.state_measure' belongs to the 'trajectory_policy_value' kind "
                f"(and the 'discounted_policy_value' kind) only; {kind!r} does not read it, "
                f"so it would be silently ignored")
        for only in ("state", "action", "reward", "next_state", "initial_law", "gamma",
                     "normalisation"):
            if only in d and kind != "discounted_policy_value":
                raise SpecError(
                    f"'estimand.{only}' belongs to the 'discounted_policy_value' kind only; "
                    f"{kind!r} does not read it, so it would be silently ignored")
        return EstimandSpec(kind=kind, params=params)

    def describe(self) -> str:
        if self.kind == "expression":
            return f"Ψ(P) = {self.params['program'].describe()}"
        if self.kind == "constant":
            return f"Ψ(P) = E_P[{self.params['value']}]  (constant functional)"
        if self.kind == "mean":
            return f"Ψ(P) = E_P[{self.params['of']}]"
        if self.kind == "variance":
            c = self.params["of"]
            return f"Ψ(P) = Var_P({c}) = E_P[({c} − E_P[{c}])²]"
        if self.kind == "moment":
            return f"Ψ(P) = E_P[{self.params['of']}^{self.params['power']}]"
        if self.kind == "covariance":
            return f"Ψ(P) = Cov_P({self.params['of']}, {self.params['other']})"
        if self.kind == "ratio_of_means":
            p = self.params
            return f"Ψ(P) = E_P[{p['numerator']}] / E_P[{p['denominator']}]"
        if self.kind == "mar_mean":
            p = self.params
            return (
                f"Ψ(P) = E_P[ E_P[{p['outcome']} | {p['indicator']}=1, {p['covariate']}] ]"
                "  (MAR / AIPW)"
            )
        if self.kind == "fixed_reference_selected_mean":
            p = self.params
            return (f"Ψ(P) = ∫ E_P[{p['outcome']} | {p['indicator']}=1, "
                    f"{p['covariate']}] {p['reference_density']}"
                    f"({p['covariate']}) d{p['reference_measure']}"
                    f"({p['covariate']})  (fixed reference population G_0)")
        if self.kind == "iterated_mean":
            p = self.params
            return f"Ψ(P) = E_P[ E_P[{p['of']} | {', '.join(p['given'])}] ]"
        if self.kind == "expected_conditional_variance":
            p = self.params
            return (f"Ψ(P) = E_P[ ({p['of']} − E_P[{p['of']} | "
                    f"{', '.join(p['given'])}])² ]")
        if self.kind == "potential_outcome_mean":
            p = self.params
            return (f"Ψ_{p['level']}(P) = E_{p['covariate']}[ E_P[{p['outcome']} | "
                    f"{p['treatment']}={p['level']}, {p['covariate']}] ]")
        if self.kind == "ate":
            p = self.params
            t, c = p["levels"]
            return (f"Ψ(P) = E_{p['covariate']}[E_P[{p['outcome']} | {p['treatment']}={t}, "
                    f"{p['covariate']}]] − E_{p['covariate']}[E_P[{p['outcome']} | "
                    f"{p['treatment']}={c}, {p['covariate']}]]  (ATE)")
        if self.kind == "optimal_rule_value":
            p = self.params
            a, b = p["levels"]
            arm = lambda lv: (f"E_P[{p['outcome']} | {p['treatment']}={lv}, "  # noqa: E731
                              f"{p['covariate']}]")
            declared = (f"; declared: {', '.join(p['hypotheses'])}"
                        if p["hypotheses"] else "; no tie-excluding hypothesis declared")
            return (f"Ψ(P) = E_{p['covariate']}[ max{{{arm(a)}, {arm(b)}}} ]  "
                    f"(optimal-rule value{declared})")
        if self.kind == "incremental_propensity_mean":
            p = self.params
            d = p["delta"]
            pi = f"π({p['covariate']})"
            return (f"Ψ_δ(P) = E_{p['covariate']}[(δ{pi}μ₁ + (1−{pi})μ₀)/(δ{pi} + 1 − {pi})], "
                    f"π = E[{p['treatment']} | {p['covariate']}], μ_a = "
                    f"E[{p['outcome']} | {p['treatment']}=a, {p['covariate']}], "
                    f"δ = {d}{' (symbolic, > 0)' if p['delta_symbolic'] else ''}  "
                    f"(incremental propensity score intervention)")
        if self.kind == "incremental_propensity_longitudinal":
            p = self.params
            (x1, a1), (x2, a2) = p["stages"]
            return (f"ψ_δ(P) = E[R₁], R_t = (δπ_t m_t(H_t,1) + (1−π_t) m_t(H_t,0))/D_t, "
                    f"H₁ = {x1}, H₂ = ({x1}, {a1}, {x2}), π₁ = E[{a1} | H₁], π₂ = "
                    f"E[{a2} | H₂], m₂ = E[{p['outcome']} | H₂, {a2}], m₁(H₁, a) = "
                    f"E[R₂ | H₁, {a1} = a], δ = {p['delta']}"
                    f"{' (symbolic, > 0)' if p['delta_symbolic'] else ''}  "
                    f"(two-stage incremental propensity score intervention)")
        if self.kind == "modified_treatment_policy_longitudinal":
            p = self.params
            (l1, a1), (l2, a2) = p["stages"]
            pol = "; ".join(
                f"d_{t}: " + ", ".join(f"({a},{lv})↦{img}" for (a, lv), img in tab)
                for t, tab in enumerate(p["policy"], start=1))
            return (f"θ(P) = E[m_1(d_1({a1}, {l1}), {l1})], m_2(a, h₂) = E[{p['outcome']} | "
                    f"{a2} = a, {l1}, {a1}, {l2}], m_1(a, l) = E[m_2(d_2({a2}, {l2}), H₂) | "
                    f"{a1} = a, {l1} = l], {pol}  (two-stage modified treatment policy)")
        if self.kind == "stochastic_mediation_tilt":
            p = self.params
            a, z, w = p["treatment"], p["mediator"], p["covariate"]
            return (f"θ(δ) = E[Σ_a m(a, {z}, {w}) g_δ(a | {w})], m(a, z, w) = "
                    f"E[{p['outcome']} | {a}=a, {z}=z, {w}=w], g_δ(1 | w) = ε g(1 | w)/"
                    f"(ε g(1 | w) + g(0 | w)), g(a | w) = P({a}=a | {w}=w), ε = "
                    f"{p['epsilon']}{' (symbolic, > 0)' if p['epsilon_symbolic'] else ''}  "
                    f"(stochastic interventional mediation, exponential tilt)")
        if self.kind == "transported_mediation":
            p = self.params
            s, w, a, z, m = (p[k] for k in ("population", "covariate", "treatment",
                                            "intermediate", "mediator"))
            a1, a0 = p["active"], p["control"]
            return (f"θ^T = E[Σ_{{z,m}} b({a1}, z, m, {w}) q(z | {a1}, {w}) p(m | {a0}, {w}) "
                    f"| {s}=0], b(a, z, m, w) = E[{p['outcome']} | {s}=1, {a}=a, {z}=z, "
                    f"{m}=m, {w}=w], q(z | a, w) = P({z}=z | {a}=a, {w}=w, {s}=0), "
                    f"p(m | a, w) = P({m}=m | {a}=a, {w}=w, {s}=0)  (transported "
                    f"interventional mediation: source {s}=1, target {s}=0)")
        if self.kind == "modified_treatment_policy_mean":
            p = self.params
            d = ", ".join(f"{a}↦{b}" for a, b in p["policy"])
            return (f"θ(P) = E_P[m(d({p['treatment']}), {p['covariate']})], "
                    f"m(a, l) = E[{p['outcome']} | {p['treatment']}=a, {p['covariate']}=l], "
                    f"{p['treatment']} ∈ {list(map(str, p['levels']))}, {p['covariate']} ∈ "
                    f"{list(map(str, p['covariate_levels']))}, d = {{{d}}}  "
                    f"(single-time modified treatment policy)")
        if self.kind == "cox_score_root":
            p = self.params
            T, D, X, w = p["time"], p["event"], p["covariate"], p["parameter"]
            if p.get("scale") == "log":
                return (f"β(P) = log {w}(P), where {w}(P) solves E_P[{D} ({X} − S1({T}; {w})/"
                        f"S0({T}; {w}))] = 0, S_k(t; {w}) = E_P[{X}^k {w}^{X} 1{{{T} ≥ t}}]  "
                        f"(Cox partial-likelihood score root, {w} = exp(β); reported on the "
                        f"LOG scale, the Cox coefficient β)")
            return (f"{w}(P) solves E_P[{D} ({X} − S1({T}; {w})/S0({T}; {w}))] = 0, "
                    f"S_k(t; {w}) = E_P[{X}^k {w}^{X} 1{{{T} ≥ t}}]  (Cox partial-likelihood "
                    f"score root, {w} = exp(β); reported on the {w} scale, the hazard ratio, "
                    f"NOT on the scale of β)")
        if self.kind == "cox_ph_score_operator":
            p = self.params
            T, D, Z, th = p["time"], p["event"], p["covariate"], p["parameter"]
            return (f"{th}(P), the regression coefficient of van der Vaart's Cox model on "
                    f"({T}, {D}, {Z}): hazard e^({th}·{Z}) dΛ given {Z}, censoring "
                    f"independent of the event time given {Z}; φ = ℓ̃/Ĩ with ℓ̃ = ℓ̇ − B a*, "
                    f"a* = L1/L0, L_k(s, {th}) = E_P[1{{{T} ≥ s}} {Z}^k e^({th}·{Z})]  "
                    f"(score-operator route)")
        if self.kind == "shifted_policy_mean":
            p = self.params
            a, lv = p["treatment"], p["covariate"]
            return (f"θ(P) = E_P[m({a} + {p['delta']}, {lv})] = ∫∫ m(a, l) "
                    f"f_{a},{lv}(a − {p['delta']}, l) da dν(l), m(a, l) = "
                    f"E[{p['outcome']} | {a}=a, {lv}=l], {a} continuous on ℝ, {lv} "
                    f"discrete  (continuous shifted policy d(a, l) = a + {p['delta']})")
        if self.kind == "trajectory_policy_value" and len(self.params["stages"]) == 1:
            p = self.params
            (sv, av, rv), = p["stages"]
            pol = p["policy"]
            return (f"ρ(P) = E_P[{rv} · {pol}({av}, {sv}) · f_{sv}({sv}) / f_{sv},{av}({sv}, "
                    f"{av})] = E_{{π^e}}[{rv}], π^e = {pol} FIXED and known, the behaviour "
                    f"policy π^b({av} | {sv}) = f_{sv},{av}/f_{sv} a functional of P, the "
                    f"initial-state law part of P; {sv} with {p['state_measure']} reference "
                    f"measure, {av} discrete  (one-stage policy value; Kallus & Uehara 2020, "
                    f"Theorem 3 at T = 0)")
        if self.kind == "trajectory_policy_value" and len(self.params["stages"]) == 3:
            p = self.params
            (s0, a0, _n0), (s1, a1, _n1), (s2, a2, rv) = p["stages"]
            pol = p["policy"]
            return (f"ρ(P) = E_P[{rv} · η_0 · η_1 · η_2] = E_{{π^e}}[{rv}], η_t = "
                    f"{pol}(a_t, s_t) f_(H_s(t))/f_(H_a(t)) over the trajectory ({s0}, {a0}, "
                    f"{s1}, {a1}, {s2}, {a2}, {rv}) (the behaviour policies π^b_t(a_t | "
                    f"H_s(t)) ratios of marginals of the joint density, functionals of P "
                    f"reading the WHOLE history), π^e = {pol} FIXED and known, the "
                    f"initial-state law part of P; {s0}, {s1}, {s2} with "
                    f"{p['state_measure']} reference measure, {a0}, {a1}, {a2} discrete, "
                    f"terminal reward {rv} only  (three-stage policy value; Kallus & Uehara "
                    f"2020, Theorem 1 at T = 2 in their model M1, Theorem 3 in M2)")
        if self.kind == "trajectory_policy_value":
            p = self.params
            (s0, a0, _n), (s1, a1, rv) = p["stages"]
            pol = p["policy"]
            return (f"ρ(P) = E_P[{rv} · η_0 · η_1] = E_{{π^e}}[{rv}], η_0 = {pol}({a0}, {s0}) "
                    f"f_{s0}({s0})/f_{s0},{a0}({s0}, {a0}), η_1 = {pol}({a1}, {s1}) "
                    f"f_{s0},{a0},{s1}/f_{s0},{a0},{s1},{a1} (the behaviour policies "
                    f"π^b_0({a0} | {s0}) and π^b_1({a1} | {s0}, {a0}, {s1}) ratios of marginals "
                    f"of the joint density, functionals of P reading the WHOLE history), "
                    f"π^e = {pol} FIXED and known, the initial-state law part of P; "
                    f"{s0}, {s1} with {p['state_measure']} reference measure, {a0}, {a1} "
                    f"discrete, terminal reward {rv} only  (two-stage policy value in the "
                    f"non-Markov model M1; Kallus & Uehara 2020, Theorem 1 at T = 1)")
        if self.kind == "discounted_policy_value":
            p = self.params
            sv, av, rv, nv = p["state"], p["action"], p["reward"], p["next_state"]
            g = p["gamma_name"] if p["gamma_symbolic"] else str(p["gamma"])
            return (f"ρ(P) = (1 − γ) ∫ {p['initial_law']}(s) Σ_a {p['policy']}(a, s) q_P(s, a) "
                    f"dν(s), q_P the unique bounded solution of q(s, a) = E_P[{rv} + γ "
                    f"v({nv}) | {sv} = s, {av} = a], v(s) = Σ_a {p['policy']}(a, s) q(s, a); "
                    f"γ = {g} in [0, 1); π_e = {p['policy']} and ν0 = {p['initial_law']} FIXED "
                    f"and known; one transition ({sv}, {av}, {rv}, {nv}) observed, {sv} and "
                    f"{nv} with {p['state_measure']} reference measure, {av} discrete  "
                    f"(normalised discounted policy value; Kallus & Uehara, Operations "
                    f"Research 2022, Theorem 3)")
        if self.kind == "stochastic_dose_response":
            p = self.params
            y, a, lv = p["outcome"], p["treatment"], p["covariate"]
            return (f"ψ(P) = ∫∫ μ(a, l) ϖ(a) p(l) da dν(l), μ(a, l) = E[{y} | {a}=a, "
                    f"{lv}=l], ϖ = f_{a} the marginal density of {a} and p = f_{lv} the "
                    f"pmf of {lv} under the same P, {a} continuous, {lv} discrete  "
                    f"(stochastic dose-response surrogate; ϖ is P-dependent)")
        if self.kind == "cdf":
            p = self.params
            return f"Ψ(P) = P({p['of']} ≤ {p['at']}) = F_{p['of']}({p['at']})"
        if self.kind == "polynomial_moment":
            return f"Ψ(P) = {describe_polynomial(self.params['terms'])}"
        if self.kind == "ratio_of_polynomials":
            p = self.params
            return (f"Ψ(P) = [{describe_polynomial(p['numerator'])}] / "
                    f"[{describe_polynomial(p['denominator'])}]")
        if self.kind == "estimating_equation":
            p = self.params
            th = p["parameter"]
            lo, hi = p["bracket"]
            return (f"Ψ(P) = {th}(P), the root in [{lo}, {hi}] of "
                    f"E_P[U(O, {th})] = 0 with U(O, {th}) = "
                    f"{describe_score(p['score'], th)}")
        return self.kind

    @property
    def parameter_name(self) -> str:
        """The scalar-parameter name that denotes ``Ψ(P)`` inside a candidate.

        Every verifier evaluates the candidate at the base law with this
        parameter set to the independently computed ``Ψ(P)``: φ is the
        influence function *at* ``P``, so its centring / parameter value must
        not move when the law is perturbed. For an estimating equation the name
        is the user's own (``θ``); every other kind uses ``psi_plug``.
        """
        if self.kind == "cox_score_root" and self.params.get("scale") == "log":
            # Ψ = log w is not the hazard ratio the parameter names: binding Ψ to that
            # name would silently hand a log-scale value to a w-scale formula.
            return "psi_plug"
        if self.kind in ("estimating_equation", "cox_score_root", "cox_ph_score_operator"):
            return self.params["parameter"]
        return "psi_plug"

    @property
    def scale(self) -> Optional[str]:
        """The scale the Cox score root reports (``"hazard_ratio"`` or ``"log"``);
        ``None`` for every other kind."""
        if self.kind != "cox_score_root":
            return None
        return self.params.get("scale", "hazard_ratio")

    @property
    def declared_support(self) -> Dict[str, Tuple[Fraction, ...]]:
        """Coordinate -> declared finite support, from ``treatment_levels`` /
        ``indicator_levels``. Empty when none is declared. The discrete numerical
        layer builds its test laws on exactly these levels
        (:func:`autoeif.numeric.default_laws`); a declaration that layer did not
        read would be a silent ignore, which the parser refuses by kind."""
        out: Dict[str, Tuple[Fraction, ...]] = {}
        for key, role in _DECLARED_SUPPORT_FIELDS:
            if key in self.params:
                out[self.params[role]] = self.params[key]
        return out

    def _binary_support_note(self) -> str:
        """What the Lean certificate does with a declared two-level support, in words.

        Empty unless exactly two levels are declared AND the proof route for this kind
        uses them: the contrast (``ate``) states them as hypotheses of the theorem; the
        MAR adapter (``mar_mean``, and ``potential_outcome_mean`` at level 1) derives
        the {0, 1} support from the ``Bool``-valued response, so there it is a theorem.
        Every other kind or level carries no such statement, so none is claimed.
        """
        p = self.params
        if self.kind == "ate":
            support, coordinate = p.get("treatment_levels"), p["treatment"]
            if support is None or len(support) != 2:
                return ""
            treated, control = p["levels"]
            return (f" Binary support in the certificate: the Lean theorem takes two explicit "
                    f"hypotheses, P-almost surely {coordinate} ∈ {{{support[0]}, {support[1]}}} "
                    f"and P-almost surely the registered propensities are complementary, "
                    f"π_{control}(Z) = 1 − π_{treated}(Z) ({control} = control, {treated} = treated); they are what "
                    f"certifies a candidate written "
                    f"with 1 − π or 1 − 1{{{coordinate}=·}}. Hypotheses, not facts the proof "
                    f"establishes.")
        if self.kind == "mar_mean" or (self.kind == "potential_outcome_mean" and p["level"] == 1):
            role = "indicator" if self.kind == "mar_mean" else "treatment"
            support = p.get(f"{role}_levels")
            if support is None or set(support) != {Fraction(0), Fraction(1)}:
                return ""
            return (f" Binary support in the certificate: {p[role]} ∈ {{0, 1}} holds by "
                    f"construction (the response indicator is Bool-valued), so the Lean "
                    f"certificate proves it as a theorem and certifies a candidate written "
                    f"with 1{{{p[role]}=0}} or 1 − 1{{{p[role]}=1}}.")
        return ""

    def assumptions(self) -> Tuple[str, ...]:
        """Conditions the ESTIMAND itself carries, stated so a report shows them.

        These are not model assumptions the user asserts and not hypotheses a
        proof discharges; they are what the functional needs in order to be
        pathwise differentiable at all. Burying them would misrepresent the
        result — a quantile with ``f(q) = 0`` has no influence function.
        """
        if self.kind == "modified_treatment_policy_longitudinal":
            p = self.params
            (l1, a1), (l2, a2) = p["stages"]
            return (f"Binary coordinates: {l1}, {a1}, {l2}, {a2} ∈ {{0, 1}}. Positivity: "
                    f"0 < P({a1} = 1 | {l1}) < 1 and 0 < P({a2} = 1 | {l1}, {a1}, {l2}) < 1, "
                    f"so every density ratio r_t = g_t^d/g_t is finite and bounded.",)
        if self.kind == "modified_treatment_policy_mean":
            p = self.params
            return (f"Cell positivity: P({p['treatment']}=a, {p['covariate']}=l) > 0 for "
                    f"every declared (a, l), so every regression the policy reaches "
                    f"is identified and the pushforward ratio is finite.",)
        if self.kind == "cox_score_root":
            p = self.params
            T, D, X, w = p["time"], p["event"], p["covariate"], p["parameter"]
            scale_note = (
                (f"Scale: the target is β = log {w}(P) (scale 'log'); its influence function "
                 f"is φ_{w} / {w}, the delta method.",)
                if p.get("scale") == "log" else
                (f"Scale: the target is the hazard ratio {w} = exp(β) (scale "
                 f"'hazard_ratio'), NOT the Cox coefficient β: the candidate is φ_{w} = "
                 f"{w}·φ_β. Use scale 'log' for β.",))
            return (*scale_note,
                    f"Unique root: E_P[{D}({X} − S1/S0)({T}; {w})] = 0 has exactly one "
                    f"solution {w}(P) > 0.",
                    f"Nonsingular information: I_β = E_P[{D} (S2/S0 − (S1/S0)²)({T})] > 0 "
                    f"at {w}(P), so ∂_{w} Ψ = −I_β/{w} ≠ 0 and the implicit-function "
                    f"theorem applies.",
                    f"Risk sets bounded away from 0: S0(t) > 0 at every event time; "
                    f"{D} ∈ {{0, 1}}; the risk set is closed ({T} ≥ t).",)
        if self.kind == "cox_ph_score_operator":
            p = self.params
            T, D, Z = p["time"], p["event"], p["covariate"]
            return (f"Van der Vaart's Cox model: given {Z}, the event time has hazard "
                    f"e^(θ{Z}) dΛ with Λ finite and atomless, censoring is independent of "
                    f"the event time, {D} ∈ {{0, 1}} and |{Z}| ≤ K almost surely; {T} = "
                    f"min(event time, censoring time).",
                    "Nonsingular efficient information: Ĩ = ∫ (L0 L2 − L1²)/L0 dΛ ≠ 0, "
                    "since the candidate divides by it (proved positive in Lean, "
                    "VdVPrintedCond.effInfo_pos, at every law of van der Vaart's §25.12.1 "
                    "model with its end-time condition read conditionally on the covariate "
                    "and Λ(τ) > 0).",)
        if self.kind == "shifted_policy_mean":
            p = self.params
            a, lv, dl = p["treatment"], p["covariate"], p["delta"]
            return (f"({a}, {lv}) has a joint density f(a, l) with respect to Lebesgue "
                    f"measure on the WHOLE line in {a} times a dominating measure ν "
                    f"(counting measure for the discrete {lv}).",
                    f"Domination: f(a − {dl}, l) ≤ M f(a, l) for some M and every "
                    f"(a, l), so the post-intervention law is dominated by the observed "
                    f"one and the ratio r = f(a − {dl}, l)/f(a, l) is bounded. This is a "
                    f"STRENGTHENING of Díaz et al.'s Assumption 1 (qualitative "
                    f"positivity): it excludes, e.g., Gaussian exposures, for which the "
                    f"EIF formula still holds.",)
        if self.kind == "trajectory_policy_value" and len(self.params["stages"]) == 1:
            p = self.params
            (sv, av, rv), = p["stages"]
            pol = p["policy"]
            return (f"Kallus and Uehara's Assumption 1 (sequential overlap): \"The density "
                    f"ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′ for all t = 0, . . . , "
                    f"T.\" At one stage μ_0 = η_0 = π^e({av} | {sv})/π^b({av} | {sv}), so it is "
                    f"0 ≤ η_0 ≤ C (in particular π^b > 0 wherever π^e > 0).",
                    f"Kallus and Uehara's Assumption 2 (JMLR p. 5): \"The reward r_t satisfies "
                    f"0 ≤ r_t ≤ R_max for all t = 0, . . . , T.\" Here 0 ≤ {rv} ≤ R_max.",
                    f"The evaluation policy {pol} is fixed and known (JMLR p. 4: \"a given "
                    f"(known) target evaluation policy\"; it does not move with P); the "
                    f"initial-state law and the behaviour policy are unknown, part of P.")
        if self.kind == "trajectory_policy_value" and len(self.params["stages"]) == 3:
            p = self.params
            (s0, a0, _n0), (s1, a1, _n1), (s2, a2, rv) = p["stages"]
            pol = p["policy"]
            return (f"Kallus and Uehara's Assumption 1 (sequential overlap), as printed "
                    f"(JMLR p. 5): \"The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t "
                    f"≤ C′ for all t = 0, . . . , T.\" Here η_t = π^e(a_t | s_t)/π^b_t(a_t | "
                    f"H_s(t)) at t = 0, 1, 2 over ({s0}, {a0}, {s1}, {a1}, {s2}, {a2}); the "
                    f"μ-clause follows from the η-clause (μ_t = E[λ_t | s_t, a_t] ≤ C^(t+1)).",
                    f"Kallus and Uehara's Assumption 2 (JMLR p. 5): \"The reward r_t satisfies "
                    f"0 ≤ r_t ≤ R_max for all t = 0, . . . , T.\" Here the terminal reward, "
                    f"0 ≤ {rv} ≤ R_max (r_0 = r_1 ≡ 0).",
                    f"The evaluation policy {pol} is fixed and known (JMLR p. 4: \"a given "
                    f"(known) target evaluation policy\"; it does not move with P); the "
                    f"initial-state law, the transitions, the reward law and the behaviour "
                    f"policies are unknown, part of P (free in the non-Markov model M1, "
                    f"Markov in M2, pp. 3-4; the model is declared separately).")
        if self.kind == "trajectory_policy_value":
            p = self.params
            (s0, a0, _n), (s1, a1, rv) = p["stages"]
            pol = p["policy"]
            return (f"Kallus and Uehara's Assumption 1 (sequential overlap), as printed "
                    f"(JMLR p. 5): \"The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t "
                    f"≤ C′ for all t = 0, . . . , T.\" Here η_0 = π^e({a0} | {s0})/π^b_0({a0} | "
                    f"{s0}) and η_1 = π^e({a1} | {s1})/π^b_1({a1} | {s0}, {a0}, {s1}); the μ-clause "
                    f"follows from the η-clause (μ_t = E[λ_t | s_t, a_t] ≤ C^(t+1)).",
                    f"Kallus and Uehara's Assumption 2 (JMLR p. 5): \"The reward r_t satisfies "
                    f"0 ≤ r_t ≤ R_max for all t = 0, . . . , T.\" Here the terminal reward, "
                    f"0 ≤ {rv} ≤ R_max (r_0 ≡ 0).",
                    f"The evaluation policy {pol} is fixed and known (JMLR p. 4: \"a given "
                    f"(known) target evaluation policy\"; it does not move with P); the "
                    f"initial-state law, the transition, the reward law and both behaviour "
                    f"policies are unknown and free (the non-Markov model M1, p. 4), part of "
                    f"P.")
        if self.kind == "discounted_policy_value":
            p = self.params
            sv, rv = p["state"], p["reward"]
            return (
                f"Kallus and Uehara (Operations Research 2022, p. 4): \"reward space R ⊂ "
                f"[0, R_max]\" -- here 0 ≤ {rv} ≤ R_max almost surely.",
                f"Kallus and Uehara p. 5: \"we assume an evaluation policy π_e and the initial "
                f"distribution p^(0)_{{π_e}}(s_0) we want to evaluate are known\" -- "
                f"{p['policy']} and {p['initial_law']} are fixed and known (they do not move "
                f"with P).",
                f"Kallus and Uehara p. 53: M_3 = {{p(s) p(a | s) p(r | s, a) p(s' | s, a) : "
                f"p(s) p(a | s) > 0}} -- positivity of the state law and of the behaviour "
                f"policy; the conditional laws have densities w.r.t. their base measures and "
                f"the base measure of {sv} is absolutely continuous w.r.t. its law "
                f"(Definition 3).",
                "the overlap bounds: w ≤ C_w (Kallus and Uehara 2022, Theorems 6 and 10), "
                "the occupancy p^(∞)_{π_e,γ} ≤ C_w · p^(0)_{π_b} as measures, and η ≤ "
                "C_η (Kallus and Uehara 2020, Assumption 1), π_e ≤ C_η π_b -- both "
                "without division; Theorem 6's next-state density bound is not assumed.",
            )
        if self.kind == "stochastic_dose_response":
            p = self.params
            a, lv = p["treatment"], p["covariate"]
            return (f"({a}, {lv}) has a joint density f(a, l) = π(a | l) p(l) with respect "
                    f"to Lebesgue measure in {a} times a dominating measure ν (counting "
                    f"measure for the discrete {lv}); the intervention density ϖ = f_{a} "
                    f"and p = f_{lv} are the marginal densities of the SAME law, so ϖ "
                    f"varies with P.",
                    "Kennedy et al.'s conditions: positivity π(a | l) ≥ π_min > 0 for "
                    "every a in the treatment support and every l (their Assumption 2), "
                    "and a bounded marginal treatment density ϖ ≤ K (from their Theorem "
                    "2: a compact treatment support and a continuous ϖ; an assumption "
                    "added to Kennedy et al.'s stated ones). "
                    "Together they bound the weight ϖ/π; positivity alone "
                    "does not make the candidate square-integrable.",)
        if self.kind == "transported_mediation":
            p = self.params
            s, w, a, z, m = (p[k] for k in ("population", "covariate", "treatment",
                                            "intermediate", "mediator"))
            return (f"Binary population and treatment: {s}, {a} ∈ {{0, 1}}. Positivity: "
                    f"0 < P({s}=1 | {a}, {z}, {m}, {w}) < 1, 0 < P({a}=1 | {w}, {s}=0) "
                    f"< 1, 0 < P({a}=1 | {m}, {w}, {s}=0) < 1, P({z}=z | {a}=a', {m}, "
                    f"{w}, {s}=0) > 0 and 0 < P({s}=0) < 1, so every weight is finite "
                    f"and bounded.",
                    f"Identification (Rudolph, Williams & Díaz 2024): the outcome "
                    f"regression is transportable from {s}=1 to {s}=0 given ({a}, {z}, "
                    f"{m}, {w}); sequential exchangeability and positivity for the "
                    f"interventional effects. Recorded, not checked.")
        if self.kind == "stochastic_mediation_tilt":
            p = self.params
            a, z, w = p["treatment"], p["mediator"], p["covariate"]
            return (f"Binary exposure: {a} ∈ {{0, 1}}. ε > 0. Positivity: 0 < P({a}=1 | "
                    f"{w}) < 1 and 0 < P({a}=1 | {z}, {w}) < 1, so the weights "
                    f"g_δ/g and g_δ/e are bounded (g = P({a} | {w}), e = P({a} | {z}, "
                    f"{w})).",
                    f"Identification (Díaz & Hejazi 2020): common support of g_δ(· | {w}) "
                    f"and g(· | {w}); no outcome-mediator confounder affected by the "
                    f"exposure; conditional exchangeability given ({z}, {w}). Recorded, "
                    f"not checked.")
        if self.kind == "incremental_propensity_longitudinal":
            p = self.params
            (_x1, a1), (_x2, a2) = p["stages"]
            return (f"Binary treatments: {a1}, {a2} ∈ {{0, 1}}, so E[A_t | H_t] = "
                    f"P(A_t = 1 | H_t). δ > 0. No positivity of either propensity is "
                    f"needed: every stage weight (δA + 1 − A)/D, D = δπ + 1 − π, is "
                    f"bounded for every π ∈ [0, 1].",)
        if self.kind == "incremental_propensity_mean":
            p = self.params
            return (f"Binary treatment: {p['treatment']} ∈ {{0, 1}}, so "
                    f"E[{p['treatment']} | {p['covariate']}] = P({p['treatment']}=1 | "
                    f"{p['covariate']}). δ > 0. No positivity of the propensity is "
                    f"needed: the weights δ/D and 1/D, D = δπ + 1 − π, are bounded "
                    f"for every π ∈ [0, 1].",)
        if self.kind == "optimal_rule_value":
            p = self.params
            a, b = p["levels"]
            tie = (f"P(E[{p['outcome']} | {p['treatment']}={a}, {p['covariate']}] = "
                   f"E[{p['outcome']} | {p['treatment']}={b}, {p['covariate']}]) = 0")
            if "unique_argmax_almost_surely" in p["hypotheses"]:
                return (f"Declared hypothesis unique_argmax_almost_surely: {tie}. "
                        f"Carried into the certificate as the explicit binder "
                        f"hUnique; AutoEIF does not check it at the true law.",)
            return (f"No tie-excluding hypothesis is declared. At a law with "
                    f"{tie.replace('= 0', '> 0')} and a nondegenerate outcome the "
                    f"target has no gradient (see the exceptional-law statement).",)
        for key, role in _DECLARED_SUPPORT_FIELDS:
            if key in self.params:
                p = self.params
                levels = ", ".join(str(v) for v in p[key])
                return (f"Declared support: {p[role]} ∈ {{{levels}}} (estimand.{key}). The "
                        f"numerical test laws put mass only on these levels, so an identity "
                        f"that depends on the support (for {{0, 1}}: P({p[role]}=0 | ·) = "
                        f"1 − P({p[role]}=1 | ·)) is tested where it holds. A declaration "
                        f"about the model; AutoEIF does not check it."
                        + self._binary_support_note(),)
        if self.kind != "estimating_equation":
            return ()
        p = self.params
        th = p["parameter"]
        lo, hi = p["bracket"]
        out = [
            f"Identification: E_P[U(O, {th})] = 0 has exactly one root {th}(P) in "
            f"the bracket [{lo}, {hi}] (checked on each reference law by the "
            f"numerical layers, not proved in general).",
            f"Implicit-function condition: ∂_{th} E_P[U(O, {th})] ≠ 0 at {th}(P); "
            f"the influence function divides by it.",
        ]
        if score_has_parameter_threshold(p["score"]):
            coords = sorted({c for _, _, _, inds in p["score"]
                             for c, _, (a, _) in inds if a != 0})
            out.append(
                f"Density condition: the marginal density of "
                f"{', '.join(coords)} is continuous and strictly positive at "
                f"the threshold(s) evaluated at {th}(P). Without it the "
                f"functional is not pathwise differentiable; on a finitely "
                f"supported law it never is, so the discrete verifier declares "
                f"itself inapplicable rather than reporting a number."
            )
        return tuple(out)


#: What a declared factor contributes to the tangent space. Mirrors
#: `autoeif.model_compiler.FACTOR_STATUSES`; kept as data here so the parser
#: never imports the compiler.
_FACTOR_STATUSES = ("unrestricted", "known", "parametric")


def _factors(value, coords: Tuple[str, ...]) -> Tuple:
    """Parse ``model.factors`` into a hashable tuple of factor records."""
    if not isinstance(value, (list, tuple)) or not value:
        raise SpecError(
            "model kind 'factorized' requires 'model.factors', a non-empty "
            "ordered list of {'of': <coord>, 'given': [<coord>, ...], "
            "'status': 'unrestricted'|'known'|'parametric'}"
        )
    out = []
    for i, f in enumerate(value):
        where = f"model.factors[{i}]"
        if not isinstance(f, Mapping):
            raise SpecError(f"{where} must be a mapping")
        unknown = set(f) - {*NESTED_OBJECT_FIELDS["model.factors[]"], _COMMENT}
        if unknown:
            raise SpecError(f"unknown fields in {where}: {sorted(unknown)}")
        of = _ident(f.get("of"), f"{where}.of")
        if of not in coords:
            raise SpecError(
                f"{where}.of={of!r} is not among model.observation "
                f"{sorted(coords)}"
            )
        given = f.get("given", ())
        if isinstance(given, str):
            given = [given]
        if not isinstance(given, (list, tuple)):
            raise SpecError(f"{where}.given must be a list of coordinate names")
        given_t = tuple(_ident(c, f"{where}.given[]") for c in given)
        if len(set(given_t)) != len(given_t):
            raise SpecError(f"{where}.given contains duplicates")
        if of in given_t:
            raise SpecError(f"{where} conditions p({of} | …) on {of} itself")
        status = f.get("status", "unrestricted")
        if status not in _FACTOR_STATUSES:
            raise SpecError(
                f"{where}.status must be one of {list(_FACTOR_STATUSES)}; "
                f"got {status!r}"
            )
        gens = f.get("generators", ())
        if not isinstance(gens, (list, tuple)):
            raise SpecError(f"{where}.generators must be a list")
        parsed_gens = []
        for j, g in enumerate(gens):
            gw = f"{where}.generators[{j}]"
            if not isinstance(g, Mapping):
                raise SpecError(f"{gw} must be a mapping with 'name' and 'monomial'")
            gname = _ident(g.get("name"), f"{gw}.name")
            parsed_gens.append((gname, _monomial(g.get("monomial"),
                                                 f"{gw}.monomial")))
        out.append((("of", of), ("given", given_t), ("status", status),
                    ("generators", tuple(parsed_gens))))
    return tuple(out)


def mdp_factors(trajectory: Sequence[str]) -> List[Dict[str, Any]]:
    """Kallus and Uehara's Markov model M2 (JMLR p. 3) over a trajectory listed in time
    order ``(s_0, a_0, s_1, a_1, …, s_T, a_T, reward)``: ``p(s_0)``, then for each stage
    ``π^b_t(a_t | s_t)`` and ``p(s_(t+1) | s_t, a_t)`` (the reward ``p(reward | s_T,
    a_T)`` at the last stage), every factor unrestricted. GENERATED from the order, never
    declared by the user; every factor after ``p(a_0 | s_0)`` and ``p(s_1 | s_0, a_0)``
    names a strict subset of the coordinates before it, which declares the model's
    conditional independences (compiled with ``declared_independence=True``)."""
    traj = list(trajectory)
    if len(traj) < 3 or len(traj) % 2 == 0:
        raise SpecError(f"model 'mdp' lists a trajectory (s_0, a_0, ..., s_T, a_T, reward); "
                        f"got {traj}")
    out: List[Dict[str, Any]] = [{"of": traj[0], "given": (), "status": "unrestricted"}]
    n_stages = (len(traj) - 1) // 2
    for t in range(n_stages):
        s, a = traj[2 * t], traj[2 * t + 1]
        out.append({"of": a, "given": (s,), "status": "unrestricted"})
        out.append({"of": traj[2 * t + 2], "given": (s, a), "status": "unrestricted"})
    return out


def nmdp_factors(trajectory: Sequence[str]) -> List[Dict[str, Any]]:
    """Kallus and Uehara's M1 factorisation of a trajectory listed in time order
    (JMLR p. 4: "We let M1 denote the nonparametric model where each distribution is
    unknown and free"): one factor per coordinate, each conditioning on the WHOLE
    history before it, every one unrestricted."""
    return [{"of": c, "given": tuple(trajectory[:j]), "status": "unrestricted"}
            for j, c in enumerate(trajectory)]


# ---------------------------------------------------------------------------
# Structured assumptions (optional)
# ---------------------------------------------------------------------------
#: The closed vocabulary of ``model.structured_assumptions``. Each kind maps its
#: fields to ``(type, required)``: ``coord`` one declared coordinate, ``coords``
#: a list of them, ``levels`` a list of exact numbers, ``text`` a string. The
#: section is OPTIONAL: a spec without it serialises and hashes without it, and
#: the free-text ``model.assumptions`` list is kept as written. Free text that fits no kind goes in ``{"kind": "other"}``.
STRUCTURED_ASSUMPTION_KINDS: Dict[str, Dict[str, Tuple[str, bool]]] = {
    "iid": {},
    "discrete": {"of": ("coord", True)},
    "positivity": {"treatment": ("coord", True), "given": ("coords", False),
                   "levels": ("levels", False)},
    "unconfoundedness": {"treatment": ("coord", True), "outcome": ("coord", True),
                         "given": ("coords", False)},
    "consistency": {"treatment": ("coord", True), "outcome": ("coord", True)},
    "known_component": {"of": ("coord", True), "given": ("coords", False)},
    "conditional_independence": {"left": ("coords", True), "right": ("coords", True),
                                 "given": ("coords", False)},
    "missing_at_random": {"indicator": ("coord", True), "outcome": ("coord", True),
                          "given": ("coords", False)},
    "other": {"text": ("text", True)},
}


@dataclass(frozen=True)
class StructuredAssumption:
    """One parsed entry of ``model.structured_assumptions``: a kind from
    :data:`STRUCTURED_ASSUMPTION_KINDS` and its typed fields, hashable."""

    kind: str
    fields: Tuple = ()

    def get(self, name: str, default: Any = None) -> Any:
        return dict(self.fields).get(name, default)

    @property
    def discharge(self) -> str:
        """How the report files it (`autoeif.assumptions` kinds). Unconfoundedness,
        consistency, positivity and MAR identify the target from the observed law:
        they are IDENTIFICATION, never analytic regularity."""
        from . import assumptions as _a

        if self.kind in ("unconfoundedness", "consistency", "positivity",
                         "missing_at_random"):
            return _a.IDENTIFICATION
        if self.kind == "other":
            return _a.normalise([self.get("text")])[0].kind
        return _a.MODEL

    def describe(self) -> str:
        g = self.get("given", ())
        cond = f" | {', '.join(g)}" if g else ""
        if self.kind == "iid":
            return "The observations are i.i.d. copies of O drawn from P."
        if self.kind == "discrete":
            return (f"{self.get('of')} is discrete; integration uses counting "
                    "measure.")
        if self.kind == "positivity":
            t = self.get("treatment")
            lv = self.get("levels", ())
            over = (f"x ∈ {{{', '.join(str(v) for v in lv)}}}" if lv
                    else "every level x")
            return f"Positivity: P({t} = x{cond}) > 0 for {over}."
        if self.kind == "unconfoundedness":
            t, y = self.get("treatment"), self.get("outcome")
            return (f"No unmeasured confounding: {y}(x) ⊥ {t}{cond} for every "
                    f"level x.")
        if self.kind == "consistency":
            t, y = self.get("treatment"), self.get("outcome")
            return f"Consistency: {y} = {y}({t})."
        if self.kind == "known_component":
            return f"The factor p({self.get('of')}{cond}) is known by design."
        if self.kind == "conditional_independence":
            return (f"Conditional independence: {', '.join(self.get('left'))} ⊥ "
                    f"{', '.join(self.get('right'))}{cond}.")
        if self.kind == "missing_at_random":
            return (f"Missing at random: {self.get('indicator')} ⊥ "
                    f"{self.get('outcome')}{cond}.")
        return str(self.get("text"))

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"kind": self.kind}
        for k, v in self.fields:
            if k == "levels":
                v = [int(x) if x.denominator == 1 else str(x) for x in v]
            out[k] = list(v) if isinstance(v, tuple) else v
        return out


def _structured_assumptions(value, coords: Tuple[str, ...], model_kind: str,
                            factors: Tuple, *, declared_independence: bool = False,
                            ) -> Tuple[StructuredAssumption, ...]:
    """Parse ``model.structured_assumptions``. Refuses (never repairs) an unknown
    kind or field, an undeclared coordinate, a role clash, a duplicate, and an
    entry that contradicts the declared model -- including a conditional
    independence the declared model does not imply."""
    if not isinstance(value, (list, tuple)):
        raise SpecError("'model.structured_assumptions' must be a list of "
                        "{'kind': ..., <fields>} mappings")
    out: List[StructuredAssumption] = []
    for i, entry in enumerate(value):
        where = f"model.structured_assumptions[{i}]"
        if not isinstance(entry, Mapping):
            raise SpecError(f"{where} must be a mapping")
        kind = entry.get("kind")
        if kind not in STRUCTURED_ASSUMPTION_KINDS:
            raise SpecError(f"{where}.kind must be one of "
                            f"{sorted(STRUCTURED_ASSUMPTION_KINDS)}; got {kind!r}")
        table = STRUCTURED_ASSUMPTION_KINDS[kind]
        unknown = set(entry) - set(table) - {"kind", _COMMENT}
        if unknown:
            raise SpecError(f"unknown fields in {where} ({kind}): {sorted(unknown)}")
        fields = []
        for name, (ftype, required) in table.items():
            fw = f"{where}.{name}"
            if name not in entry:
                if required:
                    raise SpecError(f"{where} ({kind}) requires '{name}'")
                continue
            raw = entry[name]
            parsed: Any
            if ftype == "coord":
                parsed = _ident(raw, fw)
                if parsed not in coords:
                    raise SpecError(f"{fw}={parsed!r} is not among model.observation "
                                    f"{sorted(coords)}")
            elif ftype == "coords":
                raw = [raw] if isinstance(raw, str) else raw
                if not isinstance(raw, (list, tuple)):
                    raise SpecError(f"{fw} must be a list of coordinate names")
                parsed = tuple(_ident(c, f"{fw}[]") for c in raw)
                if len(set(parsed)) != len(parsed):
                    raise SpecError(f"{fw} contains duplicates")
                if required and not parsed:
                    raise SpecError(f"{fw} must name at least one coordinate")
                missing = [c for c in parsed if c not in coords]
                if missing:
                    raise SpecError(f"{fw} names {missing}, not among "
                                    f"model.observation {sorted(coords)}")
            elif ftype == "levels":
                if not isinstance(raw, (list, tuple)) or not raw:
                    raise SpecError(f"{fw} must be a non-empty list of exact numbers")
                parsed = tuple(_rational(v, f"{fw}[]") for v in raw)
                if len(set(parsed)) != len(parsed):
                    raise SpecError(f"{fw} contains duplicates")
            else:
                if not isinstance(raw, str) or not raw.strip():
                    raise SpecError(f"{fw} must be a non-empty string")
                parsed = raw.strip()
            fields.append((name, parsed))
        sa = StructuredAssumption(kind=kind, fields=tuple(fields))
        _check_roles(sa, where)
        _check_against_model(sa, where, model_kind, factors,
                             declared_independence=declared_independence,
                             observation=coords)
        if sa in out:
            raise SpecError(f"{where} repeats an earlier structured assumption")
        out.append(sa)
    return tuple(out)


def _check_roles(sa: StructuredAssumption, where: str) -> None:
    """Coordinates playing two roles in one entry make it meaningless."""
    groups = [(r, (sa.get(r),) if isinstance(sa.get(r), str) else sa.get(r, ()))
              for r in ("treatment", "outcome", "indicator", "of", "left", "right",
                        "given")]
    seen: Dict[str, str] = {}
    for role, names in groups:
        for n in names:
            if n in seen:
                raise SpecError(f"{where} ({sa.kind}) uses {n!r} both as "
                                f"'{seen[n]}' and as '{role}'")
            seen[n] = role
    if sa.kind == "other":
        from .assumptions import CircularAssumption, check_not_circular

        try:
            check_not_circular([sa.get("text")])
        except CircularAssumption as exc:
            raise SpecError(f"{where}: {exc}") from exc


def _declared_parent_sets(model_kind: str, factors: Tuple,
                          observation: Tuple[str, ...]) -> Optional[List[Tuple[str, Tuple[str, ...]]]]:
    """``[(v, parents of v)]`` of the factorisation a model kind declares, in its
    order, or ``None`` when the kind declares none (its tangent space is not
    compiled from parent sets). Read from the DECLARATION, as data; the parser
    never imports the model compiler."""
    if model_kind == "factorized":
        return [(dict(f)["of"], tuple(dict(f)["given"])) for f in factors]
    if model_kind == "mdp":
        return [(f["of"], tuple(f["given"])) for f in mdp_factors(observation)]
    if model_kind == "nmdp":
        return [(f["of"], tuple(f["given"])) for f in nmdp_factors(observation)]
    return None


def _d_separated(parents: Mapping[str, Tuple[str, ...]], left: Sequence[str],
                 right: Sequence[str], given: Sequence[str]) -> bool:
    """Is ``left ⟂ right | given`` implied by every law that factorises over the
    DAG with these parent sets (d-separation)?

    Lauritzen's criterion: ``left`` and ``right`` are d-separated by ``given``
    exactly when ``given`` separates them in the moral graph of the smallest
    ancestral set containing all three. Sound (every law of the factorisation
    satisfies the independence) and, for the unrestricted factorisation, complete;
    an independence that holds only because of the particular value of a KNOWN
    factor is therefore not counted as implied (conservative refusal).
    """
    ancestral: set = set()
    stack = [*left, *right, *given]
    while stack:
        v = stack.pop()
        if v in ancestral:
            continue
        ancestral.add(v)
        stack.extend(parents.get(v, ()))
    adjacent: Dict[str, set] = {v: set() for v in ancestral}
    for v in ancestral:
        pa = [u for u in parents.get(v, ()) if u in ancestral]
        for u in pa:
            adjacent[v].add(u)
            adjacent[u].add(v)
        for i, a in enumerate(pa):          # marry the parents
            for b in pa[i + 1:]:
                adjacent[a].add(b)
                adjacent[b].add(a)
    blocked, targets = set(given), set(right)
    seen = set(left)
    frontier = list(left)
    while frontier:
        v = frontier.pop()
        for w in adjacent.get(v, ()):
            if w in blocked or w in seen:
                continue
            if w in targets:
                return False
            seen.add(w)
            frontier.append(w)
    return True


def _check_conditional_independence(sa: StructuredAssumption, where: str, model_kind: str,
                                    factors: Tuple, declared_independence: bool,
                                    observation: Tuple[str, ...]) -> None:
    """A structured conditional independence must be IMPLIED by the compiled
    tangent space, i.e. by the declared factor parent sets, or it is refused: it
    is part of the model, and a model entry that the tangent space ignores would
    be accepted and silently dropped."""
    left, right = tuple(sa.get("left")), tuple(sa.get("right"))
    given = tuple(sa.get("given", ()))
    text = (f"{', '.join(left)} ⟂ {', '.join(right)}"
            + (f" | {', '.join(given)}" if given else ""))
    parent_sets = _declared_parent_sets(model_kind, factors, observation)
    if parent_sets is None:
        raise SpecError(
            f"{where} declares the conditional independence {text}, but model kind "
            f"{model_kind!r} compiles its tangent space from no factor parent sets, so the "
            f"independence would be recorded and then ignored by the tangent space. "
            f"Declare a 'factorized' model with conditional_independence 'declared' whose "
            f"factor parent sets imply it")
    parents = dict(parent_sets)
    if not _d_separated(parents, left, right, given):
        listing = "; ".join(f"p({v} | {', '.join(pa) or '∅'})" for v, pa in parent_sets)
        raise SpecError(
            f"{where} declares the conditional independence {text}, which the declared "
            f"factorisation does not imply: its factor parent sets ({listing}) do not "
            f"d-separate {', '.join(left)} from {', '.join(right)} given "
            f"{', '.join(given) or '∅'}. A structured assumption is part of the model and is "
            f"never accepted while the compiled tangent space ignores it; declare the "
            f"factorisation that implies it (each factor conditioning only on its parents, "
            f"with model.conditional_independence 'declared'), or remove the entry")
    if model_kind == "factorized" and not declared_independence:
        raise SpecError(
            f"{where} declares the conditional independence {text}, which the factor parent "
            f"sets imply only through factors that condition on a strict subset of the "
            f"coordinates before them; that is itself a conditional-independence "
            f"declaration and requires model.conditional_independence: \"declared\"")


def _check_against_model(sa: StructuredAssumption, where: str, model_kind: str,
                         factors: Tuple, *, declared_independence: bool = False,
                         observation: Tuple[str, ...] = ()) -> None:
    """An assumption is part of the model; one the declared model contradicts is
    refused, never silently reconciled."""
    if sa.kind == "known_component":
        of, given = sa.get("of"), frozenset(sa.get("given", ()))
        if model_kind != "factorized":
            raise SpecError(
                f"{where} declares p({of} | …) known, but model kind {model_kind!r} "
                f"leaves it unrestricted; declare model kind 'factorized' with that "
                f"factor's status 'known'")
        match = [dict(f) for f in factors if dict(f)["of"] == of]
        if not match or frozenset(match[0]["given"]) != given:
            raise SpecError(f"{where} declares a factor p({of} | "
                            f"{', '.join(sorted(given)) or '∅'}) that model.factors "
                            f"does not contain")
        if match[0]["status"] != "known":
            raise SpecError(f"{where} declares p({of} | …) known, but model.factors "
                            f"declares it {match[0]['status']!r}")
    if sa.kind == "conditional_independence" and model_kind == "nonparametric":
        raise SpecError(
            f"{where} restricts the observed-data law by a conditional "
            f"independence, which the locally nonparametric model does not "
            f"contain; declare a 'factorized' model with "
            f"conditional_independence 'declared'")
    if sa.kind == "conditional_independence":
        _check_conditional_independence(sa, where, model_kind, factors,
                                        declared_independence, observation)


@dataclass(frozen=True)
class ModelSpec:
    kind: str
    observation: Tuple[str, ...]
    assumptions: Tuple[str, ...] = ()
    # Declared tangent generators, as a hashable tuple of (key, value) pairs.
    generator: Tuple = ()
    # Declared chain factorisation, as a hashable tuple of factor records.
    factors: Tuple = ()
    # ``"declared"`` when a 'factorized' model's factors may condition on a strict
    # subset of the coordinates before them -- an explicit conditional-independence
    # declaration; empty otherwise, and then such a factor is refused.
    conditional_independence: str = ""
    # Optional typed assumptions; empty unless 'model.structured_assumptions'
    # is given.
    structured_assumptions: Tuple = ()
    # Known experiment only. Its unknown mean is a separate evaluation input.
    gaussian_fixed_rank: GaussianFixedRankModel | None = None
    # Optional declared full-data model observed through a declared mechanism
    # (see `autoeif.full_data`). ``None`` unless 'model.full_data' is
    # given.
    full_data: FullDataModel | None = None

    @property
    def discrete_coordinates(self) -> Tuple[str, ...]:
        """Coordinates explicitly declared to use counting measure.

        No modality is inferred from a target or a finite numerical test law.
        """
        return tuple(a.get("of") for a in self.structured_assumptions
                     if a.kind == "discrete")

    @staticmethod
    def from_dict(d: Any) -> "ModelSpec":
        if not isinstance(d, Mapping):
            raise SpecError("'model' must be a mapping")
        kind = d.get("kind", "nonparametric")
        if kind not in SUPPORTED_MODELS:
            raise SpecError(
                f"unsupported model kind {kind!r}; supported: {sorted(SUPPORTED_MODELS)}"
            )
        obs = d.get("observation")
        if not isinstance(obs, (list, tuple)) or not obs:
            raise SpecError("'model.observation' must be a non-empty list of coordinate names")
        coords = tuple(_ident(c, "model.observation[]") for c in obs)
        if len(set(coords)) != len(coords):
            raise SpecError("'model.observation' contains duplicate coordinate names")
        factors = d.get("factors")
        if kind == "factorized":
            factors = _factors(factors, coords)
        elif factors is not None:
            raise SpecError(
                f"'model.factors' is only meaningful for kind 'factorized', "
                f"not {kind!r}"
            )
        ci = d.get("conditional_independence")
        if ci is not None:
            if kind != "factorized":
                raise SpecError(
                    f"'model.conditional_independence' is only meaningful for kind "
                    f"'factorized', not {kind!r}")
            if ci != "declared":
                raise SpecError(
                    "'model.conditional_independence' must be \"declared\": it states "
                    "that a factor conditioning on a strict subset of the coordinates "
                    "before it is a conditional independence of the model, not a typo")
        generator = d.get("generator")
        if kind == "score_span":
            if not isinstance(generator, Mapping) or "of" not in generator:
                raise SpecError(
                    "model kind 'score_span' requires "
                    "'model.generator' = {'of': <coordinate>} or "
                    "{'of': [<coordinate>, ...]} naming the coordinates whose "
                    "centred versions span the tangent space"
                )
            raw = generator["of"]
            names = [raw] if isinstance(raw, str) else raw
            if not isinstance(names, (list, tuple)) or not names:
                raise SpecError("'model.generator.of' must be a coordinate "
                                "name or a non-empty list of them")
            gens = tuple(_ident(c, "model.generator.of[]") for c in names)
            if len(set(gens)) != len(gens):
                # A repeated generator makes `det G`
                # identically zero, so the Lean hypothesis `det G ≠ 0` would be
                # UNSATISFIABLE and the certificate would compile vacuously.
                raise SpecError(
                    "'model.generator.of' repeats a coordinate; a repeated "
                    "generator makes the Gram matrix singular, so the "
                    "projection has no unique solution"
                )
            missing = [c for c in gens if c not in coords]
            if missing:
                raise SpecError(
                    f"model.generator.of={missing!r} is not among "
                    f"model.observation {sorted(coords)}"
                )
            generator = {"of": gens[0] if len(gens) == 1 else gens}
        elif generator is not None:
            raise SpecError(
                f"'model.generator' is only meaningful for kind 'score_span', "
                f"not {kind!r}"
            )
        assumptions = d.get("assumptions", ())
        if not isinstance(assumptions, (list, tuple)):
            raise SpecError("'model.assumptions' must be a list of strings")
        for a in assumptions:
            if not isinstance(a, str):
                raise SpecError("'model.assumptions' entries must be strings")
        gaussian_keys = {"version", "shape", "rank", "entry_layout", "known_covariance",
                         "row_permutation", "column_permutation"}
        unknown = set(d) - {"kind", "observation", "assumptions", "generator",
                            "factors", "conditional_independence",
                            "structured_assumptions", "full_data", _COMMENT}
        gaussian = None
        if kind == "gaussian_fixed_rank":
            from .gaussian_fixed_rank import GaussianFixedRankModel

            unknown -= gaussian_keys
            if type(d.get("version")) is not int or d["version"] != 1:
                raise SpecError("Gaussian model requires integer version 1")
            try:
                gaussian = GaussianFixedRankModel(
                    shape=d["shape"], rank=d["rank"], entry_layout=d["entry_layout"],
                    known_covariance=d["known_covariance"],
                    row_permutation=d.get("row_permutation", (0, 1)),
                    column_permutation=d.get("column_permutation", (0, 1)))
            except (KeyError, ValueError, TypeError) as exc:
                raise SpecError(f"Gaussian model declaration: {exc}") from exc
            if tuple(name for name, _ in gaussian.entry_layout) != coords:
                raise SpecError("Gaussian observation order must equal its row-major entry layout")
        if unknown:
            raise SpecError(f"unknown model fields: {sorted(unknown)}")
        structured: Tuple = ()
        if "structured_assumptions" in d:
            structured = _structured_assumptions(
                d["structured_assumptions"], coords, kind,
                (factors or ()) if kind == "factorized" else (),
                declared_independence=(ci == "declared"))
        full_data = None
        if "full_data" in d:
            if kind != "nonparametric":
                raise SpecError(
                    "'model.full_data' requires model kind 'nonparametric': the "
                    "full-data restrictions are the model, and the observed-data model is "
                    f"their image under the observation mechanism (got {kind!r})")
            from .full_data import parse_full_data

            full_data = parse_full_data(d["full_data"], coords)
        return ModelSpec(kind=kind, observation=coords,
                         assumptions=tuple(assumptions),
                         generator=(tuple(sorted(generator.items()))
                                    if generator else ()),
                         factors=(factors or ()) if kind == "factorized"
                                 else (),
                         conditional_independence=ci or "",
                         structured_assumptions=structured,
                         gaussian_fixed_rank=gaussian,
                         full_data=full_data)

    @property
    def tangent(self):
        """The model's tangent space as a first-class object.

        Every layer consults this rather than a boolean: the numerical verifier
        for model-valid score directions, the formal layer for the applicable
        StatLean entry point, the report for a description and obligations.
        """
        from .tangent_space import tangent_for

        if self.kind == "gaussian_fixed_rank":
            raise SpecError("Gaussian tangent geometry requires a separate mean point; "
                            "use run_matrix(spec, gaussian_point=...)")
        if self.kind == "factorized":
            return tangent_for(self.kind, observation=self.observation,
                               factors=[dict(f) for f in self.factors],
                               declared_independence=(
                                   self.conditional_independence == "declared"))
        if self.kind == "nmdp":
            # Kallus and Uehara's M1: the trajectory chain in time order, every
            # factor unknown and free. The tangent space is DERIVED from it by the
            # factorisation compiler (all of L²₀(P): the telescoping chain blocks,
            # `FactorizedTangent.block_sum_eq_centred`), never declared.
            return tangent_for("factorized", observation=self.observation,
                               factors=nmdp_factors(self.observation))
        if self.kind == "mdp":
            # Kallus and Uehara's M2: the Markov factorisation GENERATED from the
            # trajectory order; its conditional independences are part of the model, so
            # the compiler derives T = ⊕ B(v | pa(v)) ⊊ L²₀(P), never declared.
            return tangent_for("factorized", observation=self.observation,
                               factors=mdp_factors(self.observation),
                               declared_independence=True)
        return tangent_for(self.kind, **dict(self.generator))

    @property
    def tangent_is_full(self) -> bool:
        """Whether the tangent space is all of L²₀(P)."""
        return self.tangent.is_full

    def describe(self) -> str:
        if self.kind == "gaussian_fixed_rank":
            return ("2x2 rank-one Gaussian matrix mean with known SPD noise; "
                    "point-dependent information geometry evaluated separately; "
                    "no general tangent or formal claim")
        description = (f"{self.kind} model on observation "
                       f"({', '.join(self.observation)}); {self.tangent.describe()}")
        if self.discrete_coordinates:
            description += ("; explicitly discrete coordinates "
                            f"({', '.join(self.discrete_coordinates)}) use counting measure")
        if self.full_data is not None:
            fd = self.full_data
            description += (f"; declared full-data model on ({', '.join(fd.coordinates)}) with "
                            f"{len(fd.restrictions)} restriction(s), observed through a "
                            f"{fd.observation.kind}")
        return description

    @property
    def tangent_status(self) -> str:
        """How much has actually been established about the tangent space."""
        if self.kind == "gaussian_fixed_rank":
            return "TANGENT_POINT_REQUIRED"
        return getattr(self.tangent, "status", "TANGENT_STRUCTURAL")


#: Named estimand kinds for which a ``discrete`` coordinate declaration is
#: redundant: dropping it leaves the typed problem equal to the declaration-free
#: one. For these a ``discrete`` structured assumption is dropped with a warning
#: instead of refused (except a discrete time coordinate of cox_ph_score_operator). Kinds where
#: discreteness is load-bearing (fixed_reference_selected_mean, optimal_rule_value,
#: modified_treatment_policy_mean, discounted_policy_value, ...) are absent.
DISCRETE_IGNORED_KINDS = frozenset({
    "mar_mean", "ate", "potential_outcome_mean", "incremental_propensity_mean",
    "incremental_propensity_longitudinal", "modified_treatment_policy_longitudinal",
    "cox_ph_score_operator", "stochastic_mediation_tilt", "transported_mediation",
})

#: The parser's refusal of a ``discrete`` declaration on any other named kind; the
#: translation prompt quotes it (:func:`autoeif.nl._declarations_reference`).
DISCRETE_DECLARATION_REFUSAL = (
    "explicit discrete coordinate declarations are consumed only by an expression "
    "estimand; this named estimand kind refuses them")


@dataclass(frozen=True)
class ProblemSpec:
    estimand: EstimandSpec
    model: ModelSpec
    sampling_design: Optional[SamplingDesign] = None
    inference_request: Optional[InferenceRequest] = None
    #: Warnings about declarations accepted but dropped at parse time (see
    #: ``DISCRETE_IGNORED_KINDS``). Not part of identity, equality or any hash.
    ignored_declarations: Tuple[str, ...] = field(default=(), compare=False)

    @staticmethod
    def from_dict(d: Any) -> "ProblemSpec":
        if not isinstance(d, Mapping):
            raise SpecError("specification must be a mapping")
        unknown = set(d) - {"spec_version", "estimand", "model", "sampling_design",
                            "inference_request", _COMMENT}
        if unknown:
            raise SpecError(f"unknown top-level fields: {sorted(unknown)}")
        if "spec_version" in d:
            version = d["spec_version"]
            if type(version) is not int or version != SPEC_VERSION:
                raise SpecError(
                    f"unsupported spec_version {version!r}: this AutoEIF reads spec_version "
                    f"{SPEC_VERSION} (an integer; omitting the field means {SPEC_VERSION})")
        if "estimand" not in d:
            raise SpecError("specification requires an 'estimand' section")
        if "model" not in d:
            raise SpecError(
                "specification requires a 'model' section — an EIF is a property of an "
                "estimand together with a model, never of an estimand alone"
            )
        try:
            for name in ("sampling_design", "inference_request"):
                if name in d and not isinstance(d[name], Mapping):
                    raise SpecError(f"{name}: expected a declaration object, not null or text")
            design = parse_sampling_design(d["sampling_design"]) if "sampling_design" in d else None
            request = parse_inference_request(d["inference_request"]) if "inference_request" in d else None
        except SamplingDesignError as exc:
            raise SpecError(str(exc)) from exc
        estimand = EstimandSpec.from_dict(d["estimand"])
        model = ModelSpec.from_dict(d["model"])
        ignored: Tuple[str, ...] = ()
        if (model.discrete_coordinates and estimand.kind in DISCRETE_IGNORED_KINDS
                and not (estimand.kind == "cox_ph_score_operator"
                         and estimand.params["time"] in model.discrete_coordinates)):
            # The dropped declaration has no effect on the typed problem: the
            # result equals that of the spec without it (the drop happens here,
            # before any reader such as the auto path's _auto_model sees the
            # flag). The typed problem, its canonical record and every hash are
            # those of the declaration-free spec; say so in a warning. Every
            # other kind keeps the strict check in ``validate``. A discrete
            # TIME coordinate of the Cox operator would describe a different
            # (discrete-time) model than the continuous-time one certified, so
            # it is not dropped and is refused.
            ignored = tuple(
                f"structured assumption discrete({a.get('of')}) has no effect for "
                f"estimand kind {estimand.kind} and was ignored"
                for a in model.structured_assumptions if a.kind == "discrete")
            model = replace(model, structured_assumptions=tuple(
                a for a in model.structured_assumptions if a.kind != "discrete"))
        return ProblemSpec(
            estimand=estimand,
            model=model,
            sampling_design=design,
            inference_request=request,
            ignored_declarations=ignored,
        )

    def sampling_record(self) -> Dict[str, Any]:
        """Only explicitly supplied declarations; absence does not declare iid."""
        record: Dict[str, Any] = {}
        if self.sampling_design is not None:
            record["sampling_design"] = self.sampling_design.to_dict()
        if self.inference_request is not None:
            record["inference_request"] = self.inference_request.to_dict()
        return record

    def shift_parameter(self) -> Optional[str]:
        """``shifted_policy_mean`` only: the name δ carries in the derivation and
        the canonical IR, or ``None`` for δ = 0 (no shift).

        The IR lets only a DECLARED scalar parameter shift a law, so δ is always a
        symbol there: the specification's own name for δ when it is symbolic, else ``delta`` (made
        distinct from every coordinate) bound to the declared rational. One rule,
        read by the pipeline that derives and the numerical layer that binds it.
        """
        p = self.estimand.params
        if p["delta_symbolic"]:
            return str(p["delta"])
        if p["delta"] == 0:
            return None
        name = "delta"
        while name in self.model.observation:
            name += "_"
        return name

    def discounted_heads(self) -> Dict[str, str]:
        """``discounted_policy_value`` only: the names the derivation prints, by role --
        the fixed-point value ``q``, its policy average ``v``, the state-action and state
        occupancy densities ``d_e``, ``d_S``, the ratios ``w`` and ``eta``, and the
        generated (state, action) marginal head ``f_sa``. One rule, read by the
        pipeline (which checks each name's recorded binding), the falsifier and the
        Lean route."""
        p = self.estimand.params
        out = {k: k for k in DISCOUNTED_HEAD_NAMES}
        out["f_sa"] = f"f_{p['state']}_{p['action']}"
        return out

    def discounted_model(self) -> str:
        """``discounted_policy_value`` only: ``"M3"`` or ``"M3b"`` (validated)."""
        statuses = {dict(f)["of"]: dict(f)["status"] for f in self.model.factors}
        return "M3b" if statuses.get(self.estimand.params["state"]) == "known" else "M3"

    def _validate_discounted_model(self) -> None:
        p = self.estimand.params
        s, a, r, sn = p["state"], p["action"], p["reward"], p["next_state"]
        fmt = dict(s=s, a=a, r=r, sn=sn)
        if self.model.kind != "factorized":
            raise SpecError(DISCOUNTED_MODEL_REFUSAL.format(
                got=f"model kind {self.model.kind!r}", **fmt))
        if getattr(self.model, "conditional_independence", "") != "declared":
            raise SpecError(DISCOUNTED_MODEL_REFUSAL.format(
                got="no declared conditional independence (model.conditional_independence "
                    "absent): the factor p(next state | state, action) omits the reward, "
                    "which must be declared, not read as a typo", **fmt))
        if tuple(self.model.observation) != (s, a, r, sn):
            raise SpecError(DISCOUNTED_MODEL_REFUSAL.format(
                got=f"observation {list(self.model.observation)} (the transition is listed "
                    f"in order: state, action, reward, next state -- the joint density's "
                    f"argument order)", **fmt))
        got = {dict(f)["of"]: (frozenset(dict(f)["given"]), dict(f)["status"],
                               dict(f)["generators"]) for f in self.model.factors}
        want_parents = {s: frozenset(), a: frozenset({s}), r: frozenset({s, a}),
                        sn: frozenset({s, a})}
        ok = (set(got) == set(want_parents) and len(self.model.factors) == 4
              and all(got[c][0] == want_parents[c] and not got[c][2] for c in got)
              and got[r][1] == "unrestricted" and got[sn][1] == "unrestricted"
              and got[s][1] == got[a][1] and got[s][1] in ("unrestricted", "known"))
        if not ok:
            desc = "; ".join(f"p({c} | {', '.join(sorted(v[0])) or '∅'}) {v[1]}"
                             for c, v in got.items())
            raise SpecError(DISCOUNTED_MODEL_REFUSAL.format(got=desc, **fmt))

    def _validate_full_data(self) -> None:
        """A declared full-data model (see :mod:`autoeif.full_data`) carries the target.

        The target is a functional of the FULL-DATA law, so its program is
        checked against the full-data coordinates. Only a scalar
        expression target is accepted; a declared model that contains no
        probability law at all is refused (an exact LP feasibility check)."""
        from .target import TargetError, target_shape, validate_program

        full = self.model.full_data
        if full is None:
            return
        if self.estimand.kind != "expression":
            raise SpecError(
                "'model.full_data' requires an 'expression' estimand whose program "
                f"is written over the full-data coordinates; got {self.estimand.kind!r}")
        program = self.estimand.params["program"]
        try:
            validate_program(program, full.coordinates)
            shape = target_shape(program)
        except TargetError as exc:
            raise SpecError(f"estimand.program (over the full-data coordinates): {exc}") from exc
        if shape:
            raise SpecError("'model.full_data' requires a scalar target")
        from .full_data import model_is_empty

        if model_is_empty(full):
            raise SpecError("model.full_data.restrictions admit no probability law on the "
                            "declared full-data support (the declared model is empty)")

    def validate(self) -> None:
        """Cross-field checks between estimand and model."""
        if self.model.kind == "gaussian_fixed_rank":
            from .gaussian_fixed_rank import GaussianFixedRankModel
            from .target import target_shape

            model = self.model.gaussian_fixed_rank
            if (not isinstance(model, GaussianFixedRankModel)
                    or tuple(name for name, _ in model.entry_layout) != self.model.observation):
                raise SpecError("Gaussian model requires its typed layout/noise declaration")
            if (self.estimand.kind != "expression"
                    or target_shape(self.estimand.params["program"]) != (2, 2)):
                raise SpecError("a Gaussian model requires a 2x2 expression matrix target")
            if self.model.discrete_coordinates:
                raise SpecError("Gaussian observation coordinates cannot use counting measure")
        elif self.model.gaussian_fixed_rank is not None:
            raise SpecError("Gaussian declaration cannot be attached to a different model")
        if self.sampling_design is not None:
            if not isinstance(self.sampling_design, SamplingDesign):
                raise SpecError("sampling_design must be a typed SamplingDesign declaration")
            try:
                parsed_design = parse_sampling_design(self.sampling_design.to_dict())
            except (AttributeError, TypeError, ValueError) as exc:
                raise SpecError(f"sampling_design: malformed typed declaration: {exc}") from exc
            if parsed_design != self.sampling_design:
                raise SpecError("sampling_design is not a canonical immutable declaration")
        if self.inference_request is not None:
            if not isinstance(self.inference_request, InferenceRequest):
                raise SpecError("inference_request must be a typed InferenceRequest declaration")
            try:
                parsed_request = parse_inference_request(self.inference_request.to_dict())
            except (AttributeError, TypeError, ValueError) as exc:
                raise SpecError(f"inference_request: malformed typed declaration: {exc}") from exc
            if parsed_request != self.inference_request:
                raise SpecError("inference_request is not a canonical immutable declaration")
        if self.model.discrete_coordinates and self.estimand.kind != "expression":
            raise SpecError(DISCRETE_DECLARATION_REFUSAL)
        if self.model.full_data is not None:
            self._validate_full_data()
        elif self.estimand.kind == "expression":
            from .target import TargetError, validate_program

            try:
                validate_program(self.estimand.params["program"], self.model.observation)
            except TargetError as exc:
                raise SpecError(f"estimand.program: {exc}") from exc
            if self.model.kind == "factorized":
                from .model_compiler import ModelCompileError

                # Reuse the model compiler's order, coverage and read-domain
                # checks; admission must not silently repair a factorisation.
                try:
                    tangent = self.model.tangent
                except ModelCompileError as exc:
                    raise SpecError(f"expression model: {exc}") from exc
                # a factorisation whose factors condition on strict subsets
                # under model.conditional_independence "declared" (a DAG) is
                # admitted. Its tangent is the compiler's T = ⊕ B(v | pa(v)),
                # projected by `project_factorized`, falsified only at laws of the
                # model, and reported as the DECLARED DAG tangent (never a
                # full-model claim); the DAG-block route
                # (`formal.dag_projection_codegen.DAGBlockProjection`) certifies
                # the blockwise projection conditionally (tangent DECLARED).
                if any(f.status not in ("known", "unrestricted") for f in tangent.factors):
                    raise SpecError(
                        "an expression estimand on a factorized model accepts only "
                        "'known' and 'unrestricted' factors; a 'parametric' factor is not "
                        "supported for expression input")
                program = self.estimand.params["program"]
                pending = [program.body, *(node for _, node in program.definitions)]
                while pending:
                    node = pending.pop()
                    if node.op == "root":
                        raise SpecError(
                            "an expression root requires a nonparametric model; a root "
                            "on a factorized model is not supported")
                    pending.extend(node.args)
                # This is source/model admission, not a path or representation
                # guarantee. The pipeline still checks explicit point-mass
                # derivation, projection and the raw/compact replay boundary.
            elif self.model.kind not in ("nonparametric", "gaussian_fixed_rank"):
                raise SpecError(
                    "an expression estimand accepts a nonparametric model or a "
                    "factorized model with 'known' and 'unrestricted' factors (a full chain, "
                    "or a DAG with model.conditional_independence \"declared\"); other "
                    "restricted models are not supported for expression input")
        obs = set(self.model.observation)
        p = self.estimand.params
        needed: Tuple[str, ...] = ()
        if self.estimand.kind in ("mean", "variance", "moment", "cdf"):
            needed = (p["of"],)
        elif self.estimand.kind == "covariance":
            needed = (p["of"], p["other"])
        elif self.estimand.kind == "ratio_of_means":
            needed = (p["numerator"], p["denominator"])
        elif self.estimand.kind in ("mar_mean", "fixed_reference_selected_mean"):
            needed = (p["outcome"], p["indicator"], p["covariate"])
        elif self.estimand.kind in ("potential_outcome_mean", "ate",
                                    "optimal_rule_value",
                                    "incremental_propensity_mean",
                                    "modified_treatment_policy_mean",
                                    "shifted_policy_mean",
                                    "stochastic_dose_response"):
            needed = (p["outcome"], p["treatment"], p["covariate"])
        elif self.estimand.kind in ("incremental_propensity_longitudinal",
                                    "modified_treatment_policy_longitudinal"):
            needed = (p["outcome"],) + tuple(n for st in p["stages"] for n in st)
        elif self.estimand.kind == "stochastic_mediation_tilt":
            needed = (p["outcome"], p["treatment"], p["mediator"], p["covariate"])
        elif self.estimand.kind == "trajectory_policy_value":
            needed = tuple(n for st in p["stages"] for n in st if n is not None)
        elif self.estimand.kind == "discounted_policy_value":
            needed = (p["state"], p["action"], p["reward"], p["next_state"])
        elif self.estimand.kind in ("cox_score_root", "cox_ph_score_operator"):
            needed = (p["time"], p["event"], p["covariate"])
        elif self.estimand.kind == "transported_mediation":
            needed = tuple(p[k] for k in ("population", "covariate", "treatment",
                                          "intermediate", "mediator", "outcome"))
        elif self.estimand.kind in ("iterated_mean",
                                    "expected_conditional_variance"):
            needed = (p["of"],) + tuple(p["given"])
        elif self.estimand.kind == "polynomial_moment":
            needed = tuple(sorted(
                {coord for _, moments in p["terms"]
                 for mono in moments for coord, _ in mono}
            ))
        elif self.estimand.kind == "ratio_of_polynomials":
            needed = tuple(sorted(
                {coord for side in ("numerator", "denominator")
                 for _, moments in p[side]
                 for mono in moments for coord, _ in mono}
            ))
        elif self.estimand.kind == "estimating_equation":
            needed = score_coordinates(p["score"])
            if p["parameter"] in obs:
                raise SpecError(
                    f"estimand.parameter {p['parameter']!r} is also an "
                    f"observation coordinate; the parameter is a scalar of the "
                    f"law, not a coordinate of the observation"
                )
            if not needed:
                raise SpecError(
                    "'estimand.score' mentions no observation coordinate, so "
                    "E_P[U(O, θ)] does not depend on P and θ(P) is not a "
                    "statistical functional"
                )
        missing = [c for c in needed if c not in obs]
        if missing:
            raise SpecError(
                f"estimand references coordinate(s) {missing} absent from "
                f"model.observation {sorted(obs)}"
            )
        if self.estimand.kind in ("shifted_policy_mean", "cox_score_root",
                                  "stochastic_dose_response", "cox_ph_score_operator",
                                  "trajectory_policy_value", "discounted_policy_value") \
                and obs != set(needed):
            raise SpecError(
                f"'{self.estimand.kind}' observes exactly its role coordinates "
                f"{sorted(needed)}; model.observation also has "
                f"{sorted(obs - set(needed))}, whose law the estimand's definitions "
                f"would have to carry")
        if self.estimand.kind == "trajectory_policy_value":
            n_stages = len(p["stages"])
            allowed = (POLICY_VALUE_ONE_STAGE_MODELS if n_stages == 1
                       else POLICY_VALUE_SEVERAL_STAGE_MODELS)
            if self.model.kind not in allowed:
                if n_stages == 2:
                    raise SpecError(f"model {self.model.kind!r}: "
                                    + POLICY_VALUE_TWO_STAGES_MODEL_REFUSAL)
                if n_stages >= 3:
                    raise SpecError(f"model {self.model.kind!r}: "
                                    + POLICY_VALUE_SEVERAL_STAGES_MODEL_REFUSAL
                                    .format(n=n_stages))
                raise SpecError(
                    f"'trajectory_policy_value' accepts only the 'nonparametric' model (or "
                    f"'nmdp', the same model at one stage), not "
                    f"{self.model.kind!r}: Kallus and Uehara's model leaves the initial-state "
                    f"law and the behaviour policy unrestricted (at one stage it is locally "
                    f"nonparametric). A KNOWN initial-state law is a different estimand -- its "
                    f"influence function has no v_0 − Ψ term (the discounted_policy_value kind's γ = 0 limit) -- and a "
                    f"restricted model is not certified as this kind")
            traj = tuple(n for st in p["stages"] for n in st if n is not None)
            if self.model.kind in ("nmdp", "mdp") and tuple(self.model.observation) != traj:
                raise SpecError(
                    f"model {self.model.kind!r} lists the trajectory in time order "
                    f"{list(traj)}, not {list(self.model.observation)}: the model's "
                    f"factorisation (and so its tangent space) is DERIVED from that order")
        if self.estimand.kind == "discounted_policy_value":
            self._validate_discounted_model()
        if self.model.kind in ("nmdp", "mdp") \
                and self.estimand.kind != "trajectory_policy_value":
            raise SpecError(
                f"model {self.model.kind!r} is Kallus and Uehara's decision-process model "
                f"over a trajectory; it goes with the 'trajectory_policy_value' estimand, "
                f"not {self.estimand.kind!r}")
        reference = NONPARAMETRIC_ONLY_KINDS.get(self.estimand.kind)
        if reference is not None and self.model.kind != "nonparametric" \
                and not (self.estimand.kind == "trajectory_policy_value"
                         and self.model.kind in ("nmdp", "mdp")):
            raise SpecError(
                f"'{self.estimand.kind}' accepts only the 'nonparametric' model, not "
                f"{self.model.kind!r}: its continuous falsifier and its tangent-"
                f"membership check support only the nonparametric model, the "
                f"model of {reference}. The falsifier perturbs "
                f"the law along every direction and membership cannot be evaluated "
                f"on a finitely supported law, where this Ψ is undefined, so a "
                f"restricted model is refused rather than checked along directions "
                f"that leave it")
        if (self.estimand.kind == "cox_ph_score_operator") \
                != (self.model.kind == "cox_proportional_hazards"):
            raise SpecError(
                "the 'cox_ph_score_operator' estimand and the 'cox_proportional_hazards' "
                f"model go together (got estimand {self.estimand.kind!r} with model "
                f"{self.model.kind!r}): θ is the coefficient OF van der Vaart's Cox model, "
                "which is not defined on another model, and that model's tangent space is "
                "derived from the score operator this estimand declares, so no other "
                "estimand is encoded for it")
        if self.model.kind == "factorized" and self.estimand.kind != "expression":
            from .model_compiler import ModelCompileError

            # The last cross-field check, so a refusal specific to the estimand kind
            # above keeps its own message. Every estimand kind but `expression` (whose
            # branch above compiles the factorisation itself) compiles the declared
            # factorisation into its tangent space in a later layer (numerical layer,
            # formal layer, report). A factorisation the compiler refuses -- a factor
            # that repeats or omits a coordinate, conditions on a coordinate that does
            # not precede it, a strict-subset conditioning without
            # model.conditional_independence "declared", or a parametric factor
            # without generators -- is an invalid specification, so it is refused here
            # with the compiler's own reason rather than as a raw ModelCompileError
            # from a later layer. Only ModelCompileError is caught, and only around
            # the compilation.
            try:
                self.model.tangent
            except ModelCompileError as exc:
                raise SpecError(f"model.factors: {exc}") from exc
