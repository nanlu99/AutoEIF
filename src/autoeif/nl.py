"""Natural-language front end: English in, a typed specification out.

WHERE THIS SITS. Outside the trust boundary::

    English  ──LLM──▶  candidate JSON  ──spec.py──▶  ProblemSpec  ──▶  pipeline
             ^^^^^^^                    ^^^^^^^^^
             untrusted                  the boundary

The LLM's only job is to guess *what question you are asking*. It never touches
derivation, numerical falsification, Lean generation, kernel checking, or
reporting — those remain deterministic, and the rule that no LLM is in
the acceptance path (``docs/trust-model.md``) is unchanged by this module.

Three properties enforce that boundary.

1. **The output is parsed, never trusted.** A translation is fed to
   ``ProblemSpec.from_dict`` and ``validate()`` — the same safe parser a
   hand-written file goes through, with no ``eval``, ``exec`` or ``sympify``.
   If it does not parse, it is REFUSED. Nothing here patches a malformed
   translation, because a patched guess is a guess. A refusal may be answered
   by asking again, a bounded number of times (:func:`translate`); the new
   reply goes through the same parser.

2. **You see the question before it is answered.** The translation is echoed
   back as ``estimand.describe()`` and ``model.describe()`` — prose derived from
   the parsed spec, not from the LLM's text — and the caller must confirm.
   A mis-transcription of "variance" as "second moment" produces a perfectly
   valid spec for the wrong estimand, and the echo is the only thing that
   catches it.

3. **It asks instead of guessing.** The prompt enumerates what may never be
   inferred (see :data:`NEVER_GUESS`) and requires the model to return
   ``needs_clarification`` with questions rather than pick a plausible reading.
   An estimand quietly changed is worse than a question asked.

The grammar the prompt advertises is generated from :data:`ESTIMAND_FIELDS`
below, and `tests/test_nl.py` checks that table against the real parser field by
field — so the prompt cannot come to describe a grammar the parser does not
accept.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .spec import (
    DECLARED_SUPPORT_KINDS,
    DISCRETE_DECLARATION_REFUSAL,
    DISCRETE_IGNORED_KINDS,
    NESTED_OBJECT_FIELDS,
    POLICY_VALUE_ONE_STAGE_MODELS,
    POLICY_VALUE_STAGES,
    STRUCTURED_ASSUMPTION_KINDS,
    SUPPORTED_ESTIMANDS,
    SUPPORTED_MODELS,
    ProblemSpec,
    SpecError,
    count_words,
    decode_spec_json,
)

__all__ = [
    "ESTIMAND_FIELDS",
    "MODEL_FIELDS",
    "EXAMPLE_SPECS",
    "NEVER_GUESS",
    "BLOCKED_FAMILIES",
    "EXPRESSION_RECIPES",
    "blocked_reference",
    "Translation",
    "TranslationError",
    "checklist",
    "grammar_reference",
    "structured_assumptions_reference",
    "PROMPT_VERSIONS",
    "RECORDED_PROMPT_VERSIONS",
    "DEFAULT_PROMPT_VERSION",
    "translation_prompt",
    "prompt_sha256",
    "DEFAULT_MAX_REPAIRS",
    "MAX_REPAIRS_LIMIT",
    "REPAIR_PROMPT_VERSION",
    "repair_prompt",
    "translate",
    "parse_response",
    "spec_from_translation",
    "with_provenance",
    "PROVIDERS",
    "make_translator",
    "EGRESS_NOTICE",
]


class TranslationError(ValueError):
    """The natural-language input could not be turned into a valid spec.

    ``refusal`` is set when the PARSER refused a translator's reply (malformed JSON, an
    unknown field, an invalid specification): the parser's own short message, which is what
    a repair round sends back to the translator. It is ``None`` for every other failure
    (an endpoint error, a missing key, a clarification request).
    """

    refusal: Optional[str] = None
    #: Repair rounds spent before this error was final (see :func:`translate`).
    repair_rounds: int = 0

    def __init__(self, message: str, *, refusal: Optional[str] = None):
        super().__init__(message)
        self.refusal = refusal


class _NoDefault:
    """The type of :data:`NO_DEFAULT`."""

    def __repr__(self) -> str:
        return "NO_DEFAULT"


#: ``FieldSpec.default`` of a field the parser leaves absent when it is omitted.
NO_DEFAULT: Any = _NoDefault()


@dataclass(frozen=True)
class FieldSpec:
    """One field of one estimand kind, as the parser actually requires it."""

    name: str
    description: str
    example: Any
    required: bool = True
    #: The field inventory that lists this field: the translation prompt lists every
    #: field; the grammar that ``runtime_rewrite_v1`` (:mod:`autoeif.rewrite`) embeds
    #: lists those with ``since`` at most 4. The parser accepts the field either way.
    since: int = 1
    #: The value the parser fills in when this optional field is omitted, printed after
    #: the description; :data:`NO_DEFAULT` when it fills in nothing (or an empty
    #: declaration). ``tests/test_nl_field_defaults.py`` checks it against the parser.
    default: Any = NO_DEFAULT


def _f(name, description, example, required=True, since=1, default=NO_DEFAULT) -> FieldSpec:
    return FieldSpec(name, description, example, required, since, default)


def _listed(fields: Tuple[FieldSpec, ...], fields_version: int) -> Tuple[FieldSpec, ...]:
    """The fields an inventory of version ``fields_version`` lists (``FieldSpec.since``)."""
    return tuple(f for f in fields if f.since <= fields_version)


def _name_in_grammar(f: FieldSpec) -> str:
    """A field's name in the one-line grammar summary: an optional field is marked with '?'."""
    return f.name if f.required else f"{f.name}?"


#: What each estimand kind needs. Kept declarative so the prompt, the checklist
#: and the tests all read the same source; `tests/test_nl.py` asserts it agrees
#: with `spec.py` by constructing each example and by dropping each required
#: field and demanding a `SpecError`.
ESTIMAND_FIELDS: Dict[str, Tuple[FieldSpec, ...]] = {
    "expression": (
        _f("program", "a version 1 target object with definitions, body and optional laws; "
           "exact arithmetic, current-law conditional functions, explicit marginal "
           "averaging under P or a declared fixed finite law, and selected scalar "
           "polynomial roots with lexical parameters; all coordinates bound in the scalar target",
           {"version": 1, "definitions": {}, "body": {
               "op": "expectation", "body": {"op": "coord", "name": "Y"},
               "over": ["Y"], "law": "P"}}),
    ),
    "constant": (
        _f("value", "the constant, as an integer or an exact fraction string",
           1, required=False, default=1),
    ),
    "mean": (
        _f("of", "the coordinate whose mean this is", "Y"),
    ),
    "variance": (
        _f("of", "the coordinate whose variance this is", "Y"),
    ),
    "moment": (
        _f("of", "the coordinate", "Y"),
        _f("power", "the integer power, 1..8", 2, required=False, default=2),
    ),
    "covariance": (
        _f("of", "the first coordinate", "Y"),
        _f("other", "the second coordinate; must differ from 'of'", "Z"),
    ),
    "cdf": (
        _f("of", "the coordinate", "Y"),
        _f("at", "the threshold, exact: an integer or a fraction string "
                 "like '1/2'. The event is {of <= at}, which includes the point at. "
                 "Give the threshold the description names; if it names none, ask",
           "1/2", required=False, default=0),
    ),
    "iterated_mean": (
        _f("of", "the inner coordinate", "Y"),
        _f("given", "the conditioning coordinate(s); a name or a list", "Z"),
    ),
    "expected_conditional_variance": (
        _f("of", "the coordinate whose conditional variance is averaged", "Y"),
        _f("given", "the conditioning coordinate(s); a name or a list. The "
                    "centring is by the CONDITIONAL mean E[of | given], so "
                    "this is not Var(of) unless 'of' is mean-independent of "
                    "'given'", "Z"),
    ),
    "ratio_of_means": (
        _f("numerator", "coordinate whose mean is the numerator", "Y"),
        _f("denominator", "coordinate whose mean is the denominator; its "
                          "mean must be non-zero at P", "Z"),
    ),
    "polynomial_moment": (
        _f("terms", "list of {'coeff': <rational>, 'moments': [<monomial>, ...]}; "
                    "a monomial maps coordinate -> integer exponent, and the "
                    "term is coeff times the product of E[monomial] over the "
                    "list",
           [{"coeff": 1, "moments": [{"Y": 2}]},
            {"coeff": -1, "moments": [{"Y": 1}, {"Y": 1}]}]),
    ),
    "ratio_of_polynomials": (
        _f("numerator", "{'terms': [...]} in the form of 'polynomial_moment'",
           {"terms": [{"coeff": 1, "moments": [{"X": 1, "Y": 1}]},
                      {"coeff": -1, "moments": [{"X": 1}, {"Y": 1}]}]}),
        _f("denominator", "{'terms': [...]}; must be non-zero at P",
           {"terms": [{"coeff": 1, "moments": [{"X": 2}]},
                      {"coeff": -1, "moments": [{"X": 1}, {"X": 1}]}]}),
    ),
    "mar_mean": (
        _f("outcome", "the outcome coordinate, observed only when the "
                      "indicator is 1", "Y"),
        _f("indicator", "the observation/response indicator coordinate", "R"),
        _f("covariate", "the coordinate the missingness depends on", "Z"),
        _f("indicator_levels", "the indicator's declared support, [0, 1] for a binary "
           "response indicator; must contain 1. Give it only when the description says "
           "the indicator is binary", [0, 1], required=False, since=5),
    ),
    "fixed_reference_selected_mean": (
        _f("outcome", "the selected outcome coordinate", "Y"),
        _f("indicator", "the selection indicator; the selected level is 1", "R"),
        _f("covariate", "the reference-population coordinate", "X"),
        _f("reference_density", "the name of the FIXED, known reference "
           "density, independent of P", "p_0", required=False, default="p_0"),
        _f("selected_density", "the registered joint density of (covariate, "
           "indicator), in that order, without renormalising the selection "
           "mass", "f_X_R", required=False, default="f_X_R"),
        _f("regression", "the selected outcome-regression name",
           "y", required=False, default="y"),
        _f("reference_measure", "'lebesgue' for a continuous covariate or "
           "'counting' for a discrete one", "lebesgue",
           required=False, default="lebesgue"),
        _f("density_table_sha256", "optional SHA-256 of the density table the "
           "reference density was taken from; left out unless the digest is given",
           "9752cf99b02f6ac98ff62545a667be20e1ec574bd2bb1dae98a39850872bc623",
           required=False),
        _f("reference_law", "the fixed, known reference law G_0 as a table "
           "{'points': [...], 'weights': [...]}: one exact weight per distinct covariate "
           "value, summing to 1; needs reference_measure 'counting'. Without it a "
           "discrete problem is not certified (REQUIRED_CHECKS_INCOMPLETE); the numbers "
           "must be given, they are never guessed",
           {"points": [0, 1, 2], "weights": ["1/2", "1/4", "1/4"]},
           required=False, since=5),
    ),
    "potential_outcome_mean": (
        _f("outcome", "the outcome coordinate", "Y"),
        _f("treatment", "the treatment coordinate", "X"),
        _f("covariate", "the adjustment coordinate", "Z"),
        _f("level", "the treatment level this arm fixes", 1, required=False, default=1),
        _f("treatment_levels", "the treatment's declared support, [0, 1] for a binary "
           "treatment; must contain the level. Give it only when the description says "
           "the treatment is binary or takes finitely many values", [0, 1],
           required=False, since=5),
    ),
    "ate": (
        _f("outcome", "the outcome coordinate", "Y"),
        _f("treatment", "the treatment coordinate", "X"),
        _f("covariate", "the adjustment coordinate", "Z"),
        _f("levels", "two-element list [treated, control]", [1, 0],
           required=False, default=[1, 0]),
        _f("treatment_levels", "the treatment's declared support, [0, 1] for a binary "
           "treatment; must contain both levels. Give it only when the description says "
           "the treatment is binary or takes finitely many values", [0, 1],
           required=False, since=5),
    ),
    "optimal_rule_value": (
        _f("outcome", "the outcome coordinate", "Y"),
        _f("treatment", "the treatment coordinate", "R"),
        _f("covariate", "the covariate both arm regressions condition on", "X"),
        _f("levels", "two-element list of the treatment levels the rule "
           "chooses between", [1, 0], required=False, default=[1, 0]),
        _f("hypotheses", "declared hypotheses from a CLOSED set; the only name "
           "is unique_argmax_almost_surely (P(arm regressions tie) = 0). Declared "
           "only when the description states it: without it the target has no "
           "gradient at tied laws and no certificate is issued",
           ["unique_argmax_almost_surely"], required=False),
    ),
    "incremental_propensity_mean": (
        _f("outcome", "the outcome coordinate", "Y"),
        _f("treatment", "the BINARY treatment coordinate", "A"),
        _f("covariate", "the coordinate the propensity is conditional on", "X"),
        _f("delta", "the odds-ratio shift δ > 0: a positive rational, or the "
           "name of a symbolic positive scalar", "delta"),
    ),
    "incremental_propensity_longitudinal": (
        _f("outcome", "the outcome coordinate", "Y"),
        _f("stages", "exactly two [covariate, BINARY treatment] pairs in time "
           "order; the histories are H1 = X1 and H2 = (X1, A1, X2)",
           [["X1", "A1"], ["X2", "A2"]]),
        _f("delta", "the odds-ratio shift δ > 0 applied at BOTH stages: a "
           "positive rational, or the name of a symbolic positive scalar", "delta"),
    ),
    "modified_treatment_policy_longitudinal": (
        _f("outcome", "the outcome coordinate", "Y"),
        _f("stages", "exactly two [covariate, treatment] pairs in time order, "
           "every coordinate BINARY; the histories are H1 = L1 and "
           "H2 = (L1, A1, L2)", [["L1", "A1"], ["L2", "A2"]]),
        _f("policy", "two policy TABLES, one per stage, each [[a, l, image], ...] "
           "over every cell of {0,1}²: d_t(a, l) = image (non-injective allowed)",
           [[[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
            [[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]]]),
    ),
    "stochastic_mediation_tilt": (
        _f("outcome", "the outcome coordinate", "Y"),
        _f("treatment", "the BINARY exposure coordinate", "A"),
        _f("mediator", "the discrete mediator coordinate", "Z"),
        _f("covariate", "the discrete covariate coordinate", "W"),
        _f("epsilon", "the tilt's odds multiplier ε = exp(δ) > 0: a positive "
           "rational, or the name of a symbolic positive scalar", "epsilon"),
    ),
    "transported_mediation": (
        _f("population", "the BINARY population indicator: 1 = source (where the "
           "outcome is modelled), 0 = target", "S"),
        _f("covariate", "the discrete baseline covariate coordinate", "W"),
        _f("treatment", "the BINARY treatment coordinate", "A"),
        _f("intermediate", "the discrete intermediate confounder (affected by the "
           "treatment, confounding mediator and outcome)", "Z"),
        _f("mediator", "the discrete mediator coordinate", "M"),
        _f("outcome", "the outcome coordinate", "Y"),
        _f("active", "a', the treatment level of the outcome regression and the "
           "intermediate-confounder law: 0 or 1", 1),
        _f("control", "a*, the treatment level of the mediator law: the other level",
           0),
    ),
    "modified_treatment_policy_mean": (
        _f("outcome", "the outcome coordinate", "Y"),
        _f("treatment", "the finite discrete treatment coordinate", "A"),
        _f("covariate", "the finite discrete covariate coordinate", "L"),
        _f("levels", "the treatment's declared support", [0, 1, 2]),
        _f("covariate_levels", "the covariate's declared support", [0, 1]),
        _f("policy", "the policy TABLE as [level, image] pairs, one per level; "
           "images inside the support (non-injective allowed)",
           [[0, 1], [1, 2], [2, 2]]),
    ),
    "cox_score_root": (
        _f("time", "the discrete observed time coordinate T = min(T*, C)", "T"),
        _f("event", "the binary event indicator Δ = 1{T* ≤ C}", "Delta"),
        _f("covariate", "the discrete covariate coordinate (integer levels)", "X"),
        _f("parameter", "the name of the hazard ratio w = exp(β) > 0, the root of the "
           "Cox partial-likelihood score", "w", required=False, default="w"),
    ),
    "cox_ph_score_operator": (
        _f("time", "the observed time coordinate Y = min(T, C) (continuous)", "Y"),
        _f("event", "the binary event indicator Δ = 1{T ≤ C}", "Delta"),
        _f("covariate", "the bounded covariate coordinate", "Z"),
        _f("parameter", "the name of the Cox regression coefficient θ (the log hazard "
           "ratio) of van der Vaart's model", "theta", required=False, default="theta"),
    ),
    "shifted_policy_mean": (
        _f("outcome", "the outcome coordinate", "Y"),
        _f("treatment", "the CONTINUOUS treatment coordinate (whole real line)", "A"),
        _f("covariate", "the discrete covariate coordinate", "L"),
        _f("delta", "the shift δ of the translation d(a, l) = a + δ: a rational of "
           "either sign (or zero), or the name of a symbolic positive scalar",
           "delta"),
    ),
    "trajectory_policy_value": (
        _f("stages", "the trajectory as [state, action, reward] triples in time order; "
           f"{count_words(POLICY_VALUE_STAGES[:1], upper=True)} stage (a contextual bandit, model "
           f"{' or '.join(repr(m) for m in POLICY_VALUE_ONE_STAGE_MODELS)}) or "
           f"{count_words(POLICY_VALUE_STAGES[1:], upper=True)} stages (model "
           "'nmdp', Kallus and Uehara's non-Markov model, or model 'mdp', their Markov "
           "model; the observation listed in time order); only the last stage names a "
           "reward, earlier stages write null; the actions are discrete",
           [["S0", "A0", "R"]]),
        _f("policy", "the name of the FIXED, KNOWN evaluation policy, called "
           "policy(action, state)", "pi_e", required=False, default="pi_e"),
        _f("state_measure", "the states' reference measure: 'lebesgue' (continuous "
           "states) or 'counting' (discrete states)", "lebesgue",
           required=False, default="lebesgue"),
    ),
    "discounted_policy_value": (
        _f("gamma", "the discount factor: an exact rational in [0, 1) or the name of a "
           "symbolic discount declared in [0, 1); 1 (average reward) is refused",
           "1/2"),
        _f("state", "the transition's current-state coordinate", "S", required=False,
           default="S"),
        _f("action", "the discrete action coordinate", "A", required=False, default="A"),
        _f("reward", "the observed reward coordinate (in [0, R_max])", "R",
           required=False, default="R"),
        _f("next_state", "the next-state coordinate (same state space)", "S_next",
           required=False, default="S_next"),
        _f("policy", "the name of the FIXED, KNOWN evaluation policy, called "
           "policy(action, state)", "pi_e", required=False, default="pi_e"),
        _f("initial_law", "the name of the FIXED, KNOWN initial-state law of the "
           "evaluation policy (a density of the state)", "nu0", required=False,
           default="nu0"),
        _f("state_measure", "the states' reference measure: 'lebesgue' "
           "or 'counting'", "lebesgue", required=False, default="lebesgue"),
    ),
    "stochastic_dose_response": (
        _f("outcome", "the outcome coordinate", "Y"),
        _f("treatment", "the CONTINUOUS treatment coordinate (compact support)", "A"),
        _f("covariate", "the discrete covariate coordinate", "L"),
        _f("intervention_density", "'marginal' (the only value): the treatment is "
           "redrawn from its own marginal density under the same law; a fixed, known "
           "intervention density is a different estimand and is refused",
           "marginal", required=False, default="marginal"),
    ),
    "estimating_equation": (
        _f("parameter", "the name of the scalar parameter θ that solves the "
                        "estimating equation E_P[U(O, θ)] = 0; must not be a "
                        "coordinate name", "theta"),
        _f("score", "U(O, θ) as a list of terms, each "
                    "{'coeff': <rational>, 'parameter_power': <int>, "
                    "'monomial': {<coord>: <exp>}, 'indicators': [{'of': "
                    "<coord>, 'op': '<='|'<'|'>='|'>', 'at': <threshold>}]}. "
                    "A threshold is an exact rational (fixed), the string "
                    "'parameter' (θ itself), or {'parameter_coeff': a, "
                    "'constant': b} for a·θ + b. The mean is "
                    "[{'monomial': {'Y': 1}}, {'coeff': -1, 'parameter_power': "
                    "1}]; the τ-quantile is [{'indicators': [{'of': 'Y', "
                    "'op': '<=', 'at': 'parameter'}]}, {'coeff': '-τ'}]",
           [{"indicators": [{"of": "Y", "op": "<=", "at": "parameter"}]},
            {"coeff": "-1/2"}]),
        _f("bracket", "[lo, hi], exact rationals: the interval in which the "
                      "root is sought. A Z-estimand is defined together with "
                      "its identification region, so this is required",
           [-2, 2]),
    ),
}

#: What each model kind needs, beyond `observation`.
MODEL_FIELDS: Dict[str, Tuple[FieldSpec, ...]] = {
    "gaussian_fixed_rank": (
        _f("version", "integer schema version, exactly 1", 1),
        _f("shape", "the matrix shape, exactly [2, 2]", [2, 2]),
        _f("rank", "declared exact rank; only rank one is accepted", 1),
        _f("entry_layout", "explicit row-major coordinate/index pairs; observation order "
           "must agree; only an expression matrix mean is supported",
           [["Y00", [0, 0]], ["Y01", [0, 1]], ["Y10", [1, 0]], ["Y11", [1, 1]]]),
        _f("known_covariance", "the known covariance of the Gaussian noise, symmetric "
           "positive-definite (SPD), in row-major order, exactly as given; never assume "
           "identity noise, and never put the unknown mean here",
           [[int(i == j) for j in range(4)] for i in range(4)]),
        _f("row_permutation", "the order of the two rows in the rank-one chart; the first "
           "is the pivot row", [0, 1], required=False, default=[0, 1]),
        _f("column_permutation", "the order of the two columns in the rank-one chart; the "
           "first is the pivot column (the pivot entry of the mean must be non-zero)", [0, 1],
           required=False, default=[0, 1]),
    ),
    "nonparametric": (),
    # Van der Vaart's Cox model: no tangent declaration -- it is derived from the model.
    "cox_proportional_hazards": (),
    # Kallus and Uehara's non-Markov decision process M1: no tangent declaration --
    # it is derived from the trajectory chain listed in time order in 'observation'.
    "nmdp": (),
    # Kallus and Uehara's Markov decision process M2: no tangent declaration -- the
    # Markov factorisation is generated from the trajectory order and compiled.
    "mdp": (),
    "score_span": (
        _f("generator", "{'of': <coordinate>}; the tangent space is the closed "
                        "span of that coordinate centred", {"of": "Y"}),
    ),
    "factorized": (
        _f("factors", "the factorisation, one factor per coordinate in a topological "
                      "order; each factor names its coordinate, the coordinates it "
                      "conditions on and a status of 'unrestricted', 'known' or "
                      "'parametric'",
           [{"of": "Z", "status": "unrestricted"},
            {"of": "X", "given": ["Z"], "status": "known"},
            {"of": "Y", "given": ["X", "Z"], "status": "unrestricted"}]),
        _f("conditional_independence", "the string \"declared\" (the only value): "
           "states that a factor conditions on a strict subset of the coordinates "
           "before it, a conditional independence of the model (a DAG or a Markov "
           "chain); without it such a factor is refused", "declared",
           required=False, since=5),
    ),
}

#: Things a translator may NOT decide on the user's behalf. Each one, guessed
#: wrong, yields a valid specification of a DIFFERENT problem — which the
#: pipeline would then verify perfectly, and the user would believe.
NEVER_GUESS: Tuple[str, ...] = (
    "Which random variables are observed, and what they are called. A coordinate "
    "the description does not name does not exist.",
    "Which coordinate plays which role — outcome, treatment, covariate, "
    "instrument, missingness indicator. 'The effect of X on Y' is explicit; "
    "'the treatment effect' alone is not.",
    "The treatment level or levels. An average treatment effect contrasts two "
    "specific levels, and the description must say which.",
    "Whether the model is locally nonparametric or restricted. The efficient "
    "influence function is a property of the estimand AND the model; "
    "restricting the tangent space changes the answer, so an undeclared model "
    "is an unanswered question, not a default.",
    "Any numeric threshold, such as the point at which a CDF is evaluated.",
    "Whether the reference population is fixed independently of P or is the "
    "current covariate population, and whether its covariate uses Lebesgue "
    "or counting measure. These are different targets or model declarations.",
    "Whether a stated quantity is the observed-data functional or a causal "
    "effect. AutoEIF derives the influence function of the functional and "
    "establishes NO identification. Causal readings need assumptions, which "
    "belong in model.assumptions and must come from the description.",
    "Which 'regression coefficient' is meant. The least-squares projection "
    "slope Cov(X,Y)/Var(X) is a functional of P that is well defined with no "
    "linear model; a coefficient that presumes a correctly specified model is "
    "a different object with a different influence function.",
)

@dataclass(frozen=True)
class BlockedFamily:
    """An estimand AutoEIF knows about and cannot certify, with the reason."""

    name: str
    what: str
    blocker: str
    #: Whether `autoeif.derive` (the Python DSL) still produces a candidate.
    #: A candidate is not a verdict: no canonical IR, no provenance hash, no
    #: independent numerical falsification, no proof route.
    dsl: bool
    reference: str = ""
    test: str = ""


#: Estimands that are recognisable, wanted, and out of reach — each with the
#: blocker that keeps it out of reach and the facts of `docs/estimand-corpus.md`
#: (section 3 is the list of what is blocked; sections 1 and 2 are what is not). This
#: exists so that "no" is a useful answer rather than a shrug: a user who asks for a
#: quantile should be told it needs an implicit scalar parameter and a density-positivity
#: condition, not handed the list of every supported kind.
#:
#: The expected conditional covariance, the partially linear coefficient, the ATT and the
#: causal risk ratio are NOT here: the expression grammar reaches them
#: (:data:`EXPRESSION_RECIPES`). The Cox coefficient has typed kinds and routes (corpus
#: 1.5), so it is not here either.
#:
#: `dsl=True` rows are checked by a test in `tests/cases/`; `tests/test_nl.py`
#: asserts the named file exists, so this table cannot come to promise a DSL
#: derivation that was deleted.
BLOCKED_FAMILIES: Tuple[BlockedFamily, ...] = (
    BlockedFamily(
        "partially_linear_model",
        "θ when the user assumes E[Y|X,Z] = θX + g(Z). On a nonparametric model it IS "
        "supported -- see partially_linear_coefficient",
        "no model kind imposes this; under it the EIF has weights 1/Var(Y|X,Z)",
        dsl=False, reference="Chamberlain (1992)"),
    BlockedFamily(
        "average_derivative",
        "E[w(X,Z)·∂ₓE[Y|X,Z]], the weighted average derivative",
        "needs the density as a nuisance and integration by parts at the IR level",
        dsl=True, reference="Powell, Stock & Stoker (1989)",
        test="tests/cases/test_case_avg_deriv.py"),
    BlockedFamily(
        "quantile_treatment_effect",
        "quantile treatment effects and covariate-adjusted quantiles. The "
        "unconditional τ-quantile F⁻¹(τ) IS supported — see "
        "estimating_equation with score 1{Y <= parameter} − τ",
        "the counterfactual distribution function is an AIPW functional of a "
        "conditional mean, and the quantile of it needs that nuisance inside the "
        "estimating equation, which the typed score grammar does not carry",
        dsl=True, reference="Firpo (2007)",
        test="tests/cases/textbook/test_eif_ex_catalog.py"),
    BlockedFamily(
        "density_functionals",
        "the density at a point, ∫f², entropy and similar",
        "needs the density as a first-class nuisance with its own regularity "
        "conditions",
        dsl=True, reference="Bickel & Ritov (1988)",
        test="tests/cases/textbook/test_ex3_average_density.py"),
    BlockedFamily(
        "mediation",
        "interventional direct and indirect effects other than the two typed kinds "
        "stochastic_mediation_tilt and transported_mediation, which ARE supported",
        "no typed kind expresses the other effects",
        dsl=True, reference="VanderWeele, Vansteelandt & Robins (2014)",
        test="tests/cases/test_case_mediation.py"),
    BlockedFamily(
        "covariate_adjusted_late",
        "the local average treatment effect with covariates",
        "a ratio of CONDITIONAL moments, which is not supported. The unconditional "
        "Wald ratio Cov(Y,W)/Cov(X,W) IS supported — see ratio_of_polynomials",
        dsl=False, reference="Imbens & Angrist (1994)"),
    BlockedFamily(
        "survival",
        "survival probabilities under censoring, and restricted mean survival",
        "needs a fixed at-risk convention (time ≥ t or time > t), which the typed input "
        "does not offer, and has no typed kind",
        dsl=True, test="tests/cases/test_case_random_censoring.py"),
    BlockedFamily(
        "mdp_off_policy_value",
        "off-policy value of a finite-horizon decision process with "
        f"{count_words((max(POLICY_VALUE_STAGES) + 1,), upper=True)} or more stages. "
        f"{count_words(POLICY_VALUE_STAGES[:1]).capitalize()} stage (a contextual bandit) "
        f"and {count_words(POLICY_VALUE_STAGES[1:])} stages, in the "
        "non-Markov model (model 'nmdp') and in the Markov model (model 'mdp', the "
        "projection onto its tangent space), ARE supported -- see "
        "trajectory_policy_value -- and so is the infinite-horizon discounted value "
        "from i.i.d. transitions -- see discounted_policy_value",
        "the typed kind trajectory_policy_value derives and certifies "
        f"{count_words(POLICY_VALUE_STAGES, 'and')} stages. The Python builder autoeif.mdp.mdp_dr_ope_model (doubly robust "
        "off-policy evaluation) derives every "
        "horizon symbolically in both models, the Markov model's tangent-space "
        "projection included",
        dsl=True, test="tests/cases/test_case_mdp_dr_ope.py"),
)


def blocked_reference(families: Optional[Tuple[BlockedFamily, ...]] = None) -> str:
    """The out-of-scope table, for the prompt (:data:`BLOCKED_FAMILIES` unless ``families`` is given)."""
    families = BLOCKED_FAMILIES if families is None else families
    out = ["KNOWN BUT OUT OF SCOPE", "-" * 22,
           "These are recognisable estimands that AutoEIF cannot specify.",
           "If the user is asking for one of them, say so by name —",
           "do not force it into a supported kind, and do not invent a kind.",
           ""]
    for b in families:
        out.append(f"  {b.name}")
        out.append(f"      {b.what}")
        out.append(f"      blocked: {b.blocker}")
        if b.reference:
            out.append(f"      reference: {b.reference}")
        out.append(f"      symbolic derivation available: "
                   f"{'yes, without a certificate' if b.dsl else 'no'}")
    return "\n".join(out)


#: One minimal, valid spec per estimand kind. Used as few-shot examples in the
#: prompt and checked against the real parser by the tests, so an example that
#: stopped parsing would fail the suite rather than mislead a model.
EXAMPLE_SPECS: Dict[str, Dict[str, Any]] = {
    "constant": {
        "estimand": {"kind": "constant", "value": 1},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    },
    "moment": {
        "estimand": {"kind": "moment", "of": "Y", "power": 3},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    },
    "covariance": {
        "estimand": {"kind": "covariance", "of": "Y", "other": "Z"},
        "model": {"kind": "nonparametric", "observation": ["Y", "Z"]},
    },
    "cdf": {
        "estimand": {"kind": "cdf", "of": "Y", "at": "1/2"},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    },
    "iterated_mean": {
        "estimand": {"kind": "iterated_mean", "of": "Y", "given": "Z"},
        "model": {"kind": "nonparametric", "observation": ["Y", "Z"]},
    },
    "expected_conditional_variance": {
        "estimand": {"kind": "expected_conditional_variance", "of": "Y",
                     "given": "Z"},
        "model": {"kind": "nonparametric", "observation": ["Y", "Z"]},
    },
    "ratio_of_means": {
        "estimand": {"kind": "ratio_of_means", "numerator": "Y",
                     "denominator": "Z"},
        "model": {"kind": "nonparametric", "observation": ["Y", "Z"],
                  "assumptions": ["E_P[Z] != 0."]},
    },
    "polynomial_moment": {
        "estimand": {"kind": "polynomial_moment", "terms": [
            {"coeff": 1, "moments": [{"Y": 2}]},
            {"coeff": -1, "moments": [{"Y": 1}, {"Y": 1}]}]},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    },
    "potential_outcome_mean": {
        "estimand": {"kind": "potential_outcome_mean", "outcome": "Y",
                     "treatment": "A", "covariate": "W", "level": 1},
        "model": {"kind": "nonparametric", "observation": ["Y", "A", "W"],
                  "assumptions": [
                      "No unmeasured confounding given W.",
                      "Positivity: 0 < P(A = 1 | W)."]},
    },
    "expression": {
        "estimand": {"kind": "expression",
                     "program": ESTIMAND_FIELDS["expression"][0].example},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    },
    "mean": {
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    },
    "variance": {
        "estimand": {"kind": "variance", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    },
    "ate": {
        "estimand": {"kind": "ate", "outcome": "Y", "treatment": "A",
                     "covariate": "W", "levels": [1, 0]},
        "model": {"kind": "nonparametric", "observation": ["Y", "A", "W"],
                  "assumptions": [
                      "No unmeasured confounding given W.",
                      "Positivity: 0 < P(A = a | W) for both levels."]},
    },
    "ratio_of_polynomials": {
        "estimand": {
            "kind": "ratio_of_polynomials",
            "numerator": {"terms": [
                {"coeff": 1, "moments": [{"X": 1, "Y": 1}]},
                {"coeff": -1, "moments": [{"X": 1}, {"Y": 1}]}]},
            "denominator": {"terms": [
                {"coeff": 1, "moments": [{"X": 2}]},
                {"coeff": -1, "moments": [{"X": 1}, {"X": 1}]}]}},
        "model": {"kind": "nonparametric", "observation": ["Y", "X"],
                  "assumptions": ["Var_P(X) != 0."]},
    },
    "optimal_rule_value": {
        "estimand": {"kind": "optimal_rule_value", "outcome": "Y",
                     "treatment": "R", "covariate": "X", "levels": [1, 0],
                     "hypotheses": ["unique_argmax_almost_surely"]},
        "model": {"kind": "nonparametric", "observation": ["X", "R", "Y"]},
    },
    "incremental_propensity_mean": {
        "estimand": {"kind": "incremental_propensity_mean", "outcome": "Y",
                     "treatment": "A", "covariate": "X", "delta": "delta"},
        "model": {"kind": "nonparametric", "observation": ["Y", "A", "X"]},
    },
    "incremental_propensity_longitudinal": {
        "estimand": {"kind": "incremental_propensity_longitudinal", "outcome": "Y",
                     "stages": [["X1", "A1"], ["X2", "A2"]], "delta": "delta"},
        "model": {"kind": "nonparametric", "observation": ["X1", "A1", "X2", "A2", "Y"]},
    },
    "modified_treatment_policy_longitudinal": {
        "estimand": {"kind": "modified_treatment_policy_longitudinal", "outcome": "Y",
                     "stages": [["L1", "A1"], ["L2", "A2"]],
                     "policy": [[[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
                                [[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]]]},
        "model": {"kind": "nonparametric", "observation": ["L1", "A1", "L2", "A2", "Y"]},
    },
    "stochastic_mediation_tilt": {
        "estimand": {"kind": "stochastic_mediation_tilt", "outcome": "Y", "treatment": "A",
                     "mediator": "Z", "covariate": "W", "epsilon": "epsilon"},
        "model": {"kind": "nonparametric", "observation": ["Y", "A", "Z", "W"]},
    },
    "transported_mediation": {
        "estimand": {"kind": "transported_mediation", "population": "S", "covariate": "W",
                     "treatment": "A", "intermediate": "Z", "mediator": "M", "outcome": "Y",
                     "active": 1, "control": 0},
        "model": {"kind": "nonparametric", "observation": ["S", "W", "A", "Z", "M", "Y"]},
    },
    "modified_treatment_policy_mean": {
        "estimand": {"kind": "modified_treatment_policy_mean", "outcome": "Y",
                     "treatment": "A", "covariate": "L", "levels": [0, 1, 2],
                     "covariate_levels": [0, 1], "policy": [[0, 1], [1, 2], [2, 2]]},
        "model": {"kind": "nonparametric", "observation": ["Y", "A", "L"]},
    },
    "cox_score_root": {
        "estimand": {"kind": "cox_score_root", "time": "T", "event": "Delta",
                     "covariate": "X", "parameter": "w"},
        "model": {"kind": "nonparametric", "observation": ["T", "Delta", "X"]},
    },
    "cox_ph_score_operator": {
        "estimand": {"kind": "cox_ph_score_operator", "time": "Y", "event": "Delta",
                     "covariate": "Z", "parameter": "theta"},
        "model": {"kind": "cox_proportional_hazards", "observation": ["Y", "Delta", "Z"]},
    },
    "shifted_policy_mean": {
        "estimand": {"kind": "shifted_policy_mean", "outcome": "Y", "treatment": "A",
                     "covariate": "L", "delta": "delta"},
        "model": {"kind": "nonparametric", "observation": ["Y", "A", "L"]},
    },
    "trajectory_policy_value": {
        "estimand": {"kind": "trajectory_policy_value", "stages": [["S0", "A0", "R"]],
                     "policy": "pi_e"},
        "model": {"kind": "nonparametric", "observation": ["S0", "A0", "R"]},
    },
    "discounted_policy_value": {
        "estimand": {"kind": "discounted_policy_value", "gamma": "1/2"},
        "model": {"kind": "factorized", "observation": ["S", "A", "R", "S_next"],
                  "conditional_independence": "declared",
                  "factors": [{"of": "S", "given": [], "status": "unrestricted"},
                              {"of": "A", "given": ["S"], "status": "unrestricted"},
                              {"of": "R", "given": ["S", "A"], "status": "unrestricted"},
                              {"of": "S_next", "given": ["S", "A"],
                               "status": "unrestricted"}]},
    },
    "stochastic_dose_response": {
        "estimand": {"kind": "stochastic_dose_response", "outcome": "Y",
                     "treatment": "A", "covariate": "L"},
        "model": {"kind": "nonparametric", "observation": ["Y", "A", "L"]},
    },
    "mar_mean": {
        "estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R",
                     "covariate": "Z"},
        "model": {"kind": "nonparametric", "observation": ["Y", "R", "Z"]},
    },
    "fixed_reference_selected_mean": {
        "estimand": {"kind": "fixed_reference_selected_mean", "outcome": "Y",
                     "indicator": "R", "covariate": "X",
                     "reference_density": "p_0", "selected_density": "f_X_R",
                     "regression": "y", "reference_measure": "lebesgue"},
        "model": {"kind": "nonparametric", "observation": ["X", "R", "Y"]},
    },
    "estimating_equation": {
        "estimand": {"kind": "estimating_equation", "parameter": "q",
                     "bracket": [-2, 2],
                     "score": [{"indicators": [{"of": "Y", "op": "<=",
                                                "at": "parameter"}]},
                               {"coeff": "-1/2"}]},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "assumptions": ["The density of Y is continuous and "
                                  "positive at its median."]},
    },
}


# ---------------------------------------------------------------------------
# The checklist — what a user has to say
# ---------------------------------------------------------------------------
def _default_text(value: Any) -> str:
    """A parser default as the checklist prints it: a name or number as is, a list as JSON."""
    return value if isinstance(value, str) else json.dumps(value)


def _field_line(f: FieldSpec) -> str:
    default = "" if f.default is NO_DEFAULT else f"; default {_default_text(f.default)}"
    mark = "" if f.required else "  (optional)"
    return f"      - {f.name}: {f.description}{default}{mark}"


def checklist(kind: Optional[str] = None) -> str:
    """Human-readable: what must be stated before a question is answerable.

    This is the text a user should read before writing anything, and it is the
    same text the translator is given. Generated from the field tables so it
    cannot drift from what the parser accepts.
    """
    return _checklist(kind, include_expression=True, fields_version=_CURRENT_FIELDS_VERSION)


def _checklist(kind: Optional[str], *, include_expression: bool,
               fields_version: int = 4) -> str:
    """The checklist, for every kind or for ``kind`` alone.

    ``fields_version`` selects the field inventory: a field with ``since`` above it
    is left out (:func:`_listed`)."""
    out: List[str] = []
    out.append("WHAT AUTOEIF NEEDS TO KNOW")
    out.append("=" * 26)
    out.append("")
    out.append("An efficient influence function is a property of an ESTIMAND")
    out.append("together with a MODEL. Neither alone determines it, so both")
    out.append("must be stated. Three things, in order:")
    out.append("")
    out.append("1. THE OBSERVED DATA")
    out.append("   Name every coordinate of one observation, e.g. Y, A, W.")
    out.append("   Say which is the outcome, which the treatment or exposure,")
    out.append("   which are covariates, and which (if any) is a missingness")
    out.append("   indicator or an instrument.")
    out.append("")
    out.append("2. THE ESTIMAND — what number you want")
    out.append("   In words is fine ('the average treatment effect of A on Y")
    out.append("   adjusting for W'), but it must pin down one of the")
    out.append("   supported families below, with its parameters.")
    out.append("")
    out.append("3. THE MODEL — what you are willing to assume about P")
    out.append("   'Nonparametric' (no restriction) is the common answer and")
    out.append("   must still be said, because restricting the model CHANGES")
    out.append("   the efficient influence function. If a nuisance is known")
    out.append("   by design — a randomised propensity, say — that is a")
    out.append("   restriction and belongs here.")
    out.append("")
    out.append("   Identification assumptions (no unmeasured confounding,")
    out.append("   positivity, exclusion, monotonicity) go in")
    out.append("   model.assumptions. AutoEIF reproduces them in the report and")
    out.append("   ESTABLISHES NONE OF THEM. It derives the influence function")
    out.append("   of the observed-data functional; whether that functional is")
    out.append("   the causal effect you mean is your claim, not its.")
    out.append("")
    out.append("SUPPORTED ESTIMANDS")
    out.append("-" * 19)
    kinds = [kind] if kind else sorted(
        k for k in ESTIMAND_FIELDS if include_expression or k != "expression")
    for k in kinds:
        if k not in ESTIMAND_FIELDS:
            raise TranslationError(
                f"unknown estimand kind {k!r}; known: {sorted(ESTIMAND_FIELDS)}"
            )
        out.append(f"  {k}")
        out.append(f"      {SUPPORTED_ESTIMANDS[k].splitlines()[0]}")
        for f in _listed(ESTIMAND_FIELDS[k], fields_version):
            out.append(_field_line(f))
    out.append("")
    out.append("SUPPORTED MODELS")
    out.append("-" * 16)
    for k in sorted(MODEL_FIELDS):
        if k == "gaussian_fixed_rank" and not include_expression:
            continue
        out.append(f"  {k}")
        out.append(f"      {SUPPORTED_MODELS[k].splitlines()[0]}")
        out.append("      - observation: list of every observed coordinate")
        for f in _listed(MODEL_FIELDS[k], fields_version):
            out.append(_field_line(f))
        out.append("      - assumptions: list of strings, reproduced verbatim "
                   "in the report  (optional)")
    out.append("")
    out.append("WHAT WILL BE ASKED RATHER THAN ASSUMED")
    out.append("-" * 38)
    out.append("If your description leaves any of these open, you will get a")
    out.append("question instead of an answer. Each one, guessed wrong, gives a")
    out.append("perfectly valid specification of a DIFFERENT problem — which")
    out.append("would then be verified and believed.")
    out.append("A '; default' above is the value the parser fills in when a")
    out.append("field is omitted. It does not settle any item below: a level or")
    out.append("threshold the description does not state is asked for, not")
    out.append("left to the default.")
    out.append("")
    for item in NEVER_GUESS:
        out.append(f"  * {item}")
    return "\n".join(out)


def grammar_reference() -> str:
    """The machine-facing half: exact JSON shapes, generated from the tables.

    Printed by ``autoeif explain-input --grammar``, with a lead line: the same text is
    part of the translation prompt, so its instructions address the translating model."""
    return "\n".join([
        "The grammar below and the structured-assumptions section after it are also part "
        "of the translation prompt; an instruction such as 'return out_of_scope' or 'ask a "
        "question' is addressed to the translating model.",
        "",
        _grammar_reference(include_expression=True, fields_version=_CURRENT_FIELDS_VERSION)])


def _grammar_reference(*, include_expression: bool, fields_version: int = 4) -> str:
    """The grammar, with the field inventory ``fields_version`` (as in :func:`_checklist`)."""
    out = ["THE TARGET FORMAT", "-" * 17,
           "A single JSON object with exactly two keys, 'estimand' and 'model'.",
           "An optional '_comment' (string or list of strings) is accepted",
           "anywhere and ignored by the parser. Any other key is REJECTED, so a",
           "typo fails loudly instead of being silently dropped.",
           "",
           "Numbers must be exact: integers, or fraction strings like '1/2'.",
           "Floating-point literals are refused.",
           "",
           "estimand.kind is one of:"]
    for k in sorted(ESTIMAND_FIELDS):
        if k == "expression" and not include_expression:
            continue
        fields = ", ".join(
            _name_in_grammar(f) for f in _listed(ESTIMAND_FIELDS[k], fields_version)
        ) or "(no further fields)"
        out.append(f"  {k:24} fields: {fields}")
    out.append("")
    out.append("model.kind is one of:")
    for k in sorted(MODEL_FIELDS):
        if k == "gaussian_fixed_rank" and not include_expression:
            continue
        fields = ", ".join(_name_in_grammar(f)
                           for f in _listed(MODEL_FIELDS[k], fields_version)) or "(none)"
        out.append(f"  {k:24} extra fields: {fields}")
    out.append("")
    out.append("model.observation must list every coordinate the estimand names.")
    out.append("")
    out.append("EXAMPLES")
    out.append("-" * 8)
    # A subset: enough to show the shape of a simple kind, a causal one, a
    # coarsened one and a schema-valued one, without turning the prompt into a
    # catalogue. `EXAMPLE_SPECS` holds one for EVERY kind, and the tests check
    # all of them against the parser.
    examples: Tuple[str, ...] = (
        "mean", "variance", "ate", "mar_mean", "ratio_of_polynomials")
    if include_expression:
        examples += ("expression",)
    for name in examples:
        out.append(f"  # {name}")
        example = EXAMPLE_SPECS[name]
        for line in json.dumps(example, indent=2).splitlines():
            out.append(f"  {line}")
        out.append("")
    if include_expression:
        out.append(_expression_reference())
    return "\n".join(out)


def _expression_reference() -> str:
    """Closed syntax and capability limits of the expression route."""
    version_contract = "'version' (integer 1)"
    return """\
EXPRESSION TARGET PROGRAM
-------------------------
Use estimand.kind = 'expression' for compositions of the nodes below.
estimand.program requires """ + version_contract + """, 'definitions' (an object
mapping names to nodes), and 'body' (one node), with optional 'laws' (an object
declaring fixed finite averaging laws). No other program fields are accepted.
A node is one of:

  {"op": "const", "value": "1/2"}
  {"op": "coord", "name": "Y"}
  {"op": "ref", "name": "moment"}
  {"op": "add", "args": [<node>, <node>, ...]}
  {"op": "sub", "args": [<node>, <node>]}
  {"op": "mul", "args": [<node>, <node>, ...]}
  {"op": "div", "args": [<node>, <node>]}
  {"op": "pow", "base": <node>, "power": <integer from -8 through 8>}
  {"op": "expectation", "body": <node>, "over": ["Y"], "law": "P"}
  {"op": "expectation", "body": <node>, "over": ["X"], "law": "Q"}
  {"op": "conditional_expectation", "body": <node>, "given": ["X"], "law": "P"}
  {"op": "parameter", "name": "theta"}
  {"op": "root", "parameter": "theta", "equation": <node>, "bracket": ["0", "2"], "law": "P"}

Each node has exactly the fields shown. add/mul take at least two children;
sub/div take exactly two. Constants are integers or exact rational strings.
Names match [A-Za-z][A-Za-z0-9_]*, with at most 64 characters. Coordinate names
come from model.observation; definition names are distinct from coordinates.
References name definitions, which may refer to other definitions without
cycles. Definitions are reusable syntax: recompute their current-P quantities
whenever P changes, even when referenced inside fixed-law averaging. A reference
does not freeze a conditional function, moment or selected root at an old law.

For example, program.laws can declare Q with this exact shape:
  {"Q": {"kind": "fixed_finite", "coordinates": ["X"], "support": [[0], [1]], "weights": ["1/4", "3/4"]}}
Law names follow the same identifier rules, are distinct from coordinates and
definitions, and cannot redeclare P. Fixed-law coordinates are distinct names
from model.observation. Each distinct support row has one exact value per
declared coordinate; weights match the row count, are nonnegative exact numbers,
and sum to exactly 1. Q's support and weights are held fixed whenever P changes.
Every expectation law must be P or a declared fixed law; its 'over' coordinates
must belong to that law. Conditional expectations and roots use current P only.

Expectation is MARGINAL integration over its explicit, nonempty 'over' list
under the named law, holding other coordinates fixed. It is not conditioning.
An inner expectation binds its own coordinates afresh, including when the outer
expectation uses Q. Fixed averaging adds no P dependence of its own but retains
all current-P dependence of its body. Every
coordinate in the final body must be bound, so the target is a scalar.
Nested expectations and law-dependent denominators keep these same semantics.
Conditional expectations instead average the complete body observation under P
at the current values of their explicit nonempty 'given' coordinates. They are
functions of those coordinates AND P: recompute them whenever P changes.
Do not combine 'given' and 'over' on one node. A named conditional definition
can be referenced inside an outer expectation; every conditioning coordinate
must be bound there. Zero-probability conditioning cells are undefined, not zero.
When fixed-law atoms set conditioning coordinates, each such coordinate must be
declared discrete, for example the model entry
{"kind": "discrete", "of": "X"} in model.structured_assumptions. This declares
counting measure; a finite test law does not establish the coordinate's modality.
Every conditioning cell visited with positive fixed-law weight needs positive P probability.
Unconditional fixed-law averaging does not itself require overlap with P.
Record the user's integrability and nonzero-denominator assumptions; the
parser's acceptance is not a proof of these analytic conditions.

The root node binds a lexical parameter in its equation; use a 'parameter' leaf,
not a coordinate or a free definition name, for that unknown. Its binder name
is distinct from coordinates, definitions, laws and other root declarations.
Referenced equation templates may use that parameter only under its matching
root binder. Equations must be scalar polynomials in the parameter of degree at most 8,
with all observation coordinates bound. Parameter-independent denominators and
negative powers may occur in coefficients; parameter-dependent denominators
and negative powers are unsupported, as are nested roots inside root equations.
The bracket contains two exact rational endpoints lo < hi and selects an open interval.
At each current law the equation must have exactly one simple interior root,
with a nonzero Jacobian (derivative with respect to the parameter). No root,
multiple roots, endpoint roots or repeated roots cannot supply a regular selected
target. Syntax acceptance checks neither root existence nor these regularity
obligations. The selection interval and the assumptions come from the description;
if either is missing, it is asked for.
Selected roots may be composed with outer arithmetic; do not silently choose
another branch or freeze the root when P changes.

The expression route accepts model.kind 'nonparametric'; 'factorized' with only
'known' and 'unrestricted' factors (a chain, or a DAG with
model.conditional_independence "declared"); and 'gaussian_fixed_rank' only for
the 2x2 matrix mean of its entry layout, a matrix target outside this version 1
grammar. A root node requires 'nonparametric'.
Its grammar does not express event-conditioned expectations, indicators,
density nodes, arbitrary external distributions, vector/operator roots or
restricted-model geometry.
Do not translate one of those into a marginal expectation or a named case
that changes its meaning. If no kind faithfully expresses the
question, return out_of_scope; if its meaning is ambiguous, ask a question.

Syntax support, numerical checks and formal availability are separate.
Supported arithmetic compositions have a formal route that certifies the
candidate relative to the compiled derivative and the declared tangent
specification; roots have no formal route. A construction without an applicable
route reports FORMAL_VERIFICATION_UNSUPPORTED with its reason. Neither parsing
nor numerical agreement supplies a certificate. That route does not prove that
the compiled derivative is the derivative of the target; the target-derivative
theorem, where it applies, proves that step along bounded-score affine paths.
Program limits: 256 syntax nodes, depth 32, 4096 nodes after definition
expansion, and 128 decimal digits per rational numerator or denominator.
Fixed-law declarations have at most 256 laws, 256 coordinates per law and
256 rows in total across all laws.
"""


# ---------------------------------------------------------------------------
# The prompt
# ---------------------------------------------------------------------------
_RESPONSE_CONTRACT = """\
YOUR OUTPUT
-----------
Reply with ONE JSON object and nothing else — no prose, no markdown fence.
Exactly one of three shapes.

If, and only if, the description determines the problem completely:

  {"status": "ok",
   "spec": { ... the specification ... },
   "notes": ["anything the user should check about your reading"]}

If ANYTHING in the list above was left open:

  {"status": "needs_clarification",
   "questions": ["one short question per open point"],
   "partial": { ... as much of the spec as is actually determined ... }}

If the question is clear but AutoEIF has no kind that can express it:

  {"status": "out_of_scope",
   "family": "<a name from the out-of-scope table, or null if none fits>",
   "why": "one sentence: what the user asked for, and why no kind expresses it",
   "questions": ["anything that would change this answer, if applicable"]}

Prefer "needs_clarification" over guessing, and "out_of_scope" over forcing.
You are not being scored on how often you can produce a spec. A wrong spec is
not a partial success: it is a different question, which will then be answered
and believed. A question costs the user ten seconds.

Two traps specifically. Do NOT map a conditional quantity onto an
unconditional kind — E[(Y-E[Y|Z])(X-E[X|Z])] is not a covariance. And do NOT
map an estimand onto `polynomial_moment` or `ratio_of_polynomials` unless it
really is a polynomial, or ratio of polynomials, in UNCONDITIONAL moments;
those two kinds are general enough to tempt a forced fit.
"""


#: Example for the structured-assumptions section of the prompt: the `ate`
#: example's model with its stated assumptions typed. Checked against the parser
#: in `tests/test_nl_prompt_versions.py`.
STRUCTURED_EXAMPLE: Dict[str, Any] = {
    "kind": "nonparametric",
    "observation": ["Y", "A", "W"],
    "assumptions": [
        "No unmeasured confounding given W.",
        "Positivity: 0 < P(A = a | W) for both levels."],
    "structured_assumptions": [
        {"kind": "unconfoundedness", "treatment": "A", "outcome": "Y",
         "given": ["W"]},
        {"kind": "positivity", "treatment": "A", "given": ["W"],
         "levels": [1, 0]}],
}

_FIELD_SHAPE = {
    "coord": '"<coordinate>"',
    "coords": '["<coordinate>", ...]',
    "levels": "[<exact number>, ...]",
    "text": '"<sentence>"',
}


def structured_assumptions_reference(include_discrete: bool = False) -> str:
    """The prompt section asking for ``model.structured_assumptions``.

    Generated from :data:`autoeif.spec.STRUCTURED_ASSUMPTION_KINDS`, so it can
    only advertise kinds and fields the parser accepts. ``include_discrete`` also
    advertises the explicit discrete-coordinate declarations of expression inputs,
    as the translation prompt does.
    """
    out = ["STRUCTURED ASSUMPTIONS", "-" * 22,
           "Besides the free-text model.assumptions list, record every assumption",
           "the description STATES as a typed entry in the list",
           "model.structured_assumptions. Each entry is an object with a 'kind'",
           "from the closed list below and exactly that kind's fields; a field",
           "marked '?' is optional. A <coordinate> is a name from",
           "model.observation, and one coordinate may play only one role in one",
           "entry.",
           ""]
    for k, table in STRUCTURED_ASSUMPTION_KINDS.items():
        if k == "discrete" and not include_discrete:
            continue
        parts = [f'"kind": "{k}"'] + [
            f'"{name}"{"" if required else "?"}: {_FIELD_SHAPE[ftype]}'
            for name, (ftype, required) in table.items()]
        out.append(f"  {k:24} {{{', '.join(parts)}}}")
    out += ["",
            "Rules:",
            "  * Record only assumptions the description states. Never add one it",
            "    does not state: a typed entry is part of the user's model.",
            "  * If the description says the observations are i.i.d. (independent",
            "    and identically distributed draws from P), include",
            "    {\"kind\": \"iid\"}.",
            "  * Keep model.assumptions too, one sentence per stated assumption;",
            "    the typed list does not replace it.",
            "  * A stated assumption that fits no kind, or that you are unsure how",
            "    to type, goes in {\"kind\": \"other\", \"text\": \"...\"}. Never",
            "    guess a field.",
            "  * 'known_component' requires model kind 'factorized' whose",
            "    model.factors lists that factor with status 'known'.",
            "    'conditional_independence' is not allowed with model kind",
            "    'nonparametric'. The parser refuses both.",
            "",
            "  # the ate example's model, with its stated assumptions typed"]
    for line in json.dumps({"model": STRUCTURED_EXAMPLE}, indent=2).splitlines():
        out.append(f"  {line}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Prompt sections generated from the parser's own tables
# ---------------------------------------------------------------------------
def _coord(name: str) -> Dict[str, Any]:
    return {"op": "coord", "name": name}


def _cond_mean(outcome: str, covariate: str) -> Dict[str, Any]:
    """E[outcome | covariate]."""
    return {"op": "conditional_expectation", "body": _coord(outcome), "given": [covariate],
            "law": "P"}


def _cond_mean_at_level(outcome: str, treatment: str, covariate: str, law: str) -> Dict[str, Any]:
    """E_{treatment ~ law}[ E[outcome | treatment, covariate] ]: the regression at a fixed level."""
    return {"op": "expectation", "over": [treatment], "law": law,
            "body": {"op": "conditional_expectation", "body": _coord(outcome),
                     "given": [treatment, covariate], "law": "P"}}


def _point_mass(coordinate: str, level: str) -> Dict[str, Any]:
    return {"kind": "fixed_finite", "coordinates": [coordinate], "support": [[level]],
            "weights": ["1"]}


def _expect(body: Dict[str, Any], over: List[str]) -> Dict[str, Any]:
    return {"op": "expectation", "body": body, "over": over, "law": "P"}


#: Estimands the expression grammar reaches although no typed kind is named after them
#: (``docs/estimand-corpus.md`` section 2; runnable specs in ``docs/causal-examples.md``).
#: Each recipe is a complete specification over the coordinates it names; the tests parse
#: and validate every one, so the prompt cannot advertise a program the parser refuses.
EXPRESSION_RECIPES: Dict[str, Dict[str, Any]] = {
    "att": {
        "what": "the average treatment effect on the treated, E[Y(1) - Y(0) | A = 1] "
                "= E[A (Y - m0(Z))] / P(A = 1), with m0(z) = E[Y | A = 0, Z = z]",
        "coordinates": "outcome Y, treatment A, covariate Z",
        "discrete": ("Y", "A", "Z"),
        "spec": {
            "estimand": {"kind": "expression", "program": {
                "version": 1,
                "definitions": {"m0": _cond_mean_at_level("Y", "A", "Z", "Qcontrol")},
                "body": {"op": "div", "args": [
                    _expect({"op": "mul", "args": [
                        _coord("A"),
                        {"op": "sub", "args": [_coord("Y"), {"op": "ref", "name": "m0"}]}]},
                        ["Y", "A", "Z"]),
                    _expect(_coord("A"), ["A"])]},
                "laws": {"Qcontrol": _point_mass("A", "0")}}},
            "model": {"kind": "nonparametric", "observation": ["Y", "A", "Z"],
                      "assumptions": ["No unmeasured confounding of A and Y(0) given Z.",
                                      "Positivity: P(A=0 | Z) > 0 where A=1."],
                      "structured_assumptions": [{"kind": "discrete", "of": "Y"},
                                                 {"kind": "discrete", "of": "A"},
                                                 {"kind": "discrete", "of": "Z"}]}},
    },
    "risk_ratio": {
        "what": "the causal risk ratio E[Y(1)] / E[Y(0)], the ratio of two g-formula means",
        "coordinates": "outcome Y, treatment A, covariate Z",
        "discrete": ("Y", "A", "Z"),
        "spec": {
            "estimand": {"kind": "expression", "program": {
                "version": 1,
                "definitions": {"m1": _cond_mean_at_level("Y", "A", "Z", "Qtreated"),
                                "m0": _cond_mean_at_level("Y", "A", "Z", "Qcontrol")},
                "body": {"op": "div", "args": [
                    _expect({"op": "ref", "name": "m1"}, ["Z"]),
                    _expect({"op": "ref", "name": "m0"}, ["Z"])]},
                "laws": {"Qtreated": _point_mass("A", "1"), "Qcontrol": _point_mass("A", "0")}}},
            "model": {"kind": "nonparametric", "observation": ["Y", "A", "Z"],
                      "assumptions": ["No unmeasured confounding given Z.", "Positivity.",
                                      "E[Y(0)] != 0."],
                      "structured_assumptions": [{"kind": "discrete", "of": "Y"},
                                                 {"kind": "discrete", "of": "A"},
                                                 {"kind": "discrete", "of": "Z"}]}},
    },
    "expected_conditional_covariance": {
        "what": "the expected conditional covariance E[(Y - E[Y|Z])(X - E[X|Z])] "
                "= E[XY] - E[E[X|Z] E[Y|Z]]",
        "coordinates": "Y, X, conditioning coordinate Z",
        "discrete": (),
        "spec": {
            "estimand": {"kind": "expression", "program": {
                "version": 1,
                "definitions": {
                    "mY": {"op": "conditional_expectation", "body": _coord("Y"),
                           "given": ["Z"], "law": "P"},
                    "mX": {"op": "conditional_expectation", "body": _coord("X"),
                           "given": ["Z"], "law": "P"}},
                "body": {"op": "sub", "args": [
                    _expect({"op": "mul", "args": [_coord("X"), _coord("Y")]}, ["X", "Y"]),
                    _expect({"op": "mul", "args": [{"op": "ref", "name": "mX"},
                                                   {"op": "ref", "name": "mY"}]}, ["Z"])]}}},
            "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}},
    },
    # E[X (Y - E[Y|Z])] / E[X (X - E[X|Z])]: in this spelling the exact finite-law check
    # finishes; with the product of the two residuals it exceeds its work limit (exit 24).
    "partially_linear_coefficient": {
        "what": "E[Cov(X,Y|Z)] / E[Var(X|Z)], the slope of Y on X given Z. ALWAYS as below, "
                "also if the user writes residual products",
        "coordinates": "outcome Y, exposure X, covariate Z",
        "discrete": (),
        "spec": {
            "estimand": {"kind": "expression", "program": {
                "version": 1,
                "definitions": {},
                "body": {"op": "div", "args": [
                    _expect({"op": "mul", "args": [
                        _coord("X"),
                        {"op": "sub", "args": [_coord("Y"), _cond_mean("Y", "Z")]}]},
                        ["Y", "X", "Z"]),
                    _expect({"op": "mul", "args": [
                        _coord("X"),
                        {"op": "sub", "args": [_coord("X"), _cond_mean("X", "Z")]}]},
                        ["X", "Z"])]}}},
            "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"],
                      "assumptions": ["E[Var(X | Z)] > 0."]}},
    },
}


#: The kinds to prefer, most specific first: (kinds, when). Every kind named here is a key
#: of :data:`ESTIMAND_FIELDS` (checked by the tests).
_KIND_CHOICE: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("mean", "variance", "covariance", "cdf", "moment", "iterated_mean", "ate",
      "potential_outcome_mean", "mar_mean"),
     "the description IS that target: use the named kind, not a longer spelling of it"),
    (("polynomial_moment",),
     "the target is a polynomial in UNCONDITIONAL moments E[g(coordinates)] (a central "
     "moment, a product of means, a variance of a difference)"),
    (("ratio_of_polynomials", "ratio_of_means"),
     "the target is a ratio of two such polynomials (a correlation, a projection slope, a "
     "coefficient of variation, a Wald ratio of covariances); ratio_of_means for a plain "
     "ratio of two means"),
    (("estimating_equation",),
     "the target is the root theta of E_P[U(O, theta)] = 0 with a polynomial or "
     "threshold score (a quantile, an expectile, a method-of-moments estimate)"),
    (("expression",),
     "the target composes conditional expectations, fixed-level averages, fixed finite "
     "laws or selected roots and no typed kind above expresses it"),
)


def _kind_guidance() -> str:
    title = "WHICH ESTIMAND KIND TO CHOOSE"
    out = [title, "-" * len(title),
           "The same question can be spelled in more than one kind, and the spellings do "
           "not all receive the",
           "same verdict: a typed kind carries the strongest certificate, an 'expression' "
           "program is checked by",
           "weaker routes. Choose the FIRST row that expresses the target exactly:", ""]
    for number, (kinds, when) in enumerate(_KIND_CHOICE, 1):
        out.append(f"  {number}. {', '.join(kinds)}")
        out.append(f"     {when}")
    out += ["",
            "Never use 'expression' for a target that rows 1 to 4 express, and never change "
            "the target to fit",
            "a row. Name every coordinate with the field the kind lists ('of', "
            "'outcome', 'treatment', ...)."]
    return "\n".join(out)


def _field_names_reference() -> str:
    out = ["EXACT FIELD NAMES", "-" * 17,
           "The parser accepts the names below and refuses any other key; it does not "
           "correct a spelling.",
           "A coordinate is named by the field the kind lists for it (never 'coordinate', "
           "'variable' or",
           "'name' except inside an expression node). Keys of the nested objects:", ""]
    for path, names in NESTED_OBJECT_FIELDS.items():
        out.append(f"  {path:34} {', '.join(names)}")
    out.append(f"  {'top level':34} estimand, model (and _comment, which is ignored)")
    return "\n".join(out)


def _declarations_reference() -> str:
    """Where ``discrete`` and the declared-support fields are accepted and refused."""
    own_support = sorted(
        (k, [f.name for f in fields if f.name.endswith("levels")
             or f.name in ("reference_measure", "state_measure")])
        for k, fields in ESTIMAND_FIELDS.items()
        if k != "expression" and k not in DISCRETE_IGNORED_KINDS)
    own_support = [(k, names) for k, names in own_support if names]
    title = "DECLARATIONS OF DISCRETE AND FINITE SUPPORT"
    out = [title, "-" * len(title),
           'A model.structured_assumptions entry {"kind": "discrete", "of": <coordinate>} '
           "declares counting measure.",
           "The parser treats it by estimand kind:",
           "  * kind 'expression': consumed. Declare every coordinate the user calls "
           "discrete.",
           "  * kinds " + ", ".join(sorted(DISCRETE_IGNORED_KINDS)) + ":",
           "    accepted and without effect (the parser drops it with a warning), except a "
           "discrete time coordinate of",
           "    cox_ph_score_operator, which is refused. Leave it out.",
           f"  * every other kind: REFUSED (\"{DISCRETE_DECLARATION_REFUSAL.split(';')[0]}\").",
           "    Do NOT write it. Say that a coordinate is discrete in model.assumptions and "
           "notes,",
           "    and use the kind's own support fields where it has them:"]
    for k, names in own_support:
        out.append(f"      {k}: {', '.join(names)}")
    out += ["  * If the user's target needs a discrete coordinate that only 'expression' "
            "consumes, use 'expression'.",
            "",
            "Declared supports of a coordinate, as estimand fields:"]
    for fname, kinds in DECLARED_SUPPORT_KINDS.items():
        out.append(f"  {fname}: allowed only with kind {' or '.join(kinds)}; refused with "
                   "any other kind.")
    return "\n".join(out)


def _recipes_reference() -> str:
    out = ["SUPPORTED THROUGH EXPRESSION", "-" * 28,
           "These estimands have no kind of their own and ARE supported: write them as an "
           "'expression' program",
           "and never answer out_of_scope for them. Each program below is a complete valid "
           "specification; rename",
           "the coordinates to the user's, keep the structure, and keep the user's "
           "assumptions.", ""]
    for name, recipe in EXPRESSION_RECIPES.items():
        out.append(f"  {name}: {recipe['what']}")
        out.append(f"      coordinates: {recipe['coordinates']}")
        if recipe["discrete"]:
            out.append("      every coordinate, the outcome included, is declared discrete in "
                       "model.structured_assumptions;")
            out.append("      the numerical check needs it")
        else:
            out.append("      no discrete declaration is needed")
        out.append("      " + json.dumps(recipe["spec"], separators=(",", ":")))
        out.append("")
    return "\n".join(out).rstrip("\n")


def _generated_sections() -> List[str]:
    """The sections the prompt carries after the structured-assumptions section."""
    return [_kind_guidance(), "", _field_names_reference(), "", _declarations_reference(),
            "", _recipes_reference(), ""]


#: Prompt versions. ``v8``, the default, is generated from the tables of this module and
#: of :mod:`autoeif.spec`: the checklist, the grammar with the expression programs, the
#: structured-assumptions section, the sections of :func:`_generated_sections` (which
#: kind to choose, the exact field names, where the ``discrete`` and declared-support
#: declarations are accepted and refused, the estimands the expression grammar reaches)
#: and the out-of-scope table (:data:`BLOCKED_FAMILIES`).
#: ``v1``, ``v2``, ``v6`` and ``v7`` are recorded prompts (:data:`RECORDED_PROMPT_VERSIONS`):
#: ``v1`` has no structured-assumptions section and no expression programs, ``v2`` adds
#: the structured-assumptions section, ``v6`` has the sections of ``v7`` in the wording of
#: its own record, and ``v7`` is ``v8`` with the partially linear coefficient in the
#: out-of-scope table. The text each sends
#: for an empty description is stored verbatim in the package data file
#: ``autoeif/translation_prompts/translation_prompt_<version>.txt``, with its SHA-256 in
#: ``autoeif/translation_prompts/translation_prompt_hashes.json``; :func:`translation_prompt` sends
#: that text after checking it against the hash, so a recorded version never changes.
PROMPT_VERSIONS: Tuple[str, ...] = ("v1", "v2", "v6", "v7", "v8")
RECORDED_PROMPT_VERSIONS: Tuple[str, ...] = ("v1", "v2", "v6", "v7")
DEFAULT_PROMPT_VERSION = "v8"
_CURRENT_FIELDS_VERSION = int(DEFAULT_PROMPT_VERSION[1:])

#: Where the recorded prompts are read: the package data directory ``translation_prompts``
#: (the same path in a checkout and in an installed wheel).
_RECORDED_PROMPT_DIRS = (Path(__file__).resolve().parent / "translation_prompts",)
_PROMPT_HASHES = "translation_prompt_hashes.json"
_ESTIMANDS_HEADING = "SUPPORTED ESTIMANDS\n" + "-" * 19 + "\n"
_MODELS_HEADING = "\n\nSUPPORTED MODELS\n"


@lru_cache(maxsize=None)
def _recorded_template(version: str) -> str:
    """The recorded prompt ``version`` for an empty description, checked against its hash."""
    root = next((d for d in _RECORDED_PROMPT_DIRS if (d / _PROMPT_HASHES).is_file()), None)
    if root is None:
        raise TranslationError(
            f"prompt version {version} is a recorded prompt, and its text "
            f"(autoeif/translation_prompts/translation_prompt_{version}.txt) is not available in this "
            f"installation; use prompt version {DEFAULT_PROMPT_VERSION}")
    record = json.loads((root / _PROMPT_HASHES).read_bytes().decode("utf-8"))["versions"][version]
    raw = (root / Path(record["template_file"]).name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["template_sha256"]:
        raise TranslationError(
            f"the recorded text of prompt version {version} does not match its SHA-256 "
            f"in {_PROMPT_HASHES}")
    return raw.decode("utf-8")


def _recorded_for_kind(template: str, kind: str, version: str) -> str:
    """A recorded prompt with its SUPPORTED ESTIMANDS list cut to ``kind``.

    The prompt for one kind differs from the prompt for every kind only in that list,
    which holds one block per kind (a two-space-indented name, then its deeper lines)."""
    if kind not in ESTIMAND_FIELDS:
        raise TranslationError(f"unknown estimand kind {kind!r}; known: {sorted(ESTIMAND_FIELDS)}")
    head, heading, rest = template.partition(_ESTIMANDS_HEADING)
    entries, models, tail = rest.partition(_MODELS_HEADING)
    blocks: List[List[str]] = []
    for line in entries.split("\n"):
        if line.startswith("  ") and not line.startswith("   "):
            blocks.append([line])
        elif blocks:
            blocks[-1].append(line)
    chosen = [b for b in blocks if b[0] == "  " + kind]
    if not (heading and models and chosen):
        raise TranslationError(
            f"estimand kind {kind!r} is not in prompt version {version}; use prompt version "
            f"{DEFAULT_PROMPT_VERSION}")
    return head + heading + "\n".join(chosen[0]) + models + tail


def translation_prompt(text: str, *, kind: Optional[str] = None,
                       version: str = DEFAULT_PROMPT_VERSION) -> str:
    """The full prompt for translating ``text`` into a specification.

    Self-contained: it carries the checklist, the grammar and the
    response contract, so the same prompt works with any model and can be pasted
    into a chat window by a user with no API access. Nothing downstream depends
    on which model produced the answer.

    ``version`` selects a prompt (:data:`PROMPT_VERSIONS`): the default is generated
    from the tables; a recorded version (:data:`RECORDED_PROMPT_VERSIONS`) is its
    recorded text followed by ``text``. ``kind`` lists that estimand kind alone.
    """
    if version not in PROMPT_VERSIONS:
        raise TranslationError(
            f"unknown prompt version {version!r}; known: {list(PROMPT_VERSIONS)}")
    if version in RECORDED_PROMPT_VERSIONS:
        template = _recorded_template(version)
        if kind:
            template = _recorded_for_kind(template, kind, version)
        return template + text.strip()
    return "\n".join([
        "You are translating a statistician's description of an estimation "
        "problem into a strict JSON specification for AutoEIF, a tool that "
        "derives and formally verifies efficient influence functions.",
        "",
        "You are NOT deriving anything. You are not checking any mathematics. "
        "Your only job is to record, faithfully, which question is being "
        "asked. A downstream parser will reject anything malformed, and a "
        "human will be shown your reading before it is used.",
        "",
        _checklist(kind, include_expression=True, fields_version=_CURRENT_FIELDS_VERSION),
        "",
        _grammar_reference(include_expression=True, fields_version=_CURRENT_FIELDS_VERSION),
        "",
        structured_assumptions_reference(include_discrete=True),
        "",
        *_generated_sections(),
        blocked_reference(),
        "",
        _RESPONSE_CONTRACT,
        "",
        "THE USER'S DESCRIPTION",
        "-" * 22,
        text.strip(),
    ])


def prompt_sha256(text: str, *, kind: Optional[str] = None,
                  version: str = DEFAULT_PROMPT_VERSION) -> str:
    """SHA-256 (hex) of the exact UTF-8 prompt :func:`translation_prompt` sends."""
    return hashlib.sha256(
        translation_prompt(text, kind=kind, version=version).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# The response
# ---------------------------------------------------------------------------
@dataclass
class Translation:
    """A translator's answer, before it has been trusted with anything."""

    status: str                                  # ok | needs_clarification | out_of_scope
    spec_dict: Optional[Dict[str, Any]] = None
    questions: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    raw: str = ""
    source_text: str = ""
    translator: str = ""
    #: Set only for `out_of_scope`: the BLOCKED_FAMILIES name, if one fits.
    family: Optional[str] = None
    why: str = ""
    #: Repair rounds spent to obtain this reply, and what the parser refused in each
    #: (:func:`translate`); 0 and empty when the first reply was accepted.
    repair_rounds: int = 0
    repair_attempts: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.spec_dict is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "spec": self.spec_dict,
            "questions": list(self.questions),
            "notes": list(self.notes),
            "translator": self.translator,
            "family": self.family,
            "why": self.why,
        }


_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def _refused(message: str) -> TranslationError:
    """A refusal by the parser: the message doubles as the text a repair round sends back."""
    return TranslationError(message, refusal=message)


def parse_response(raw: str, *, source_text: str = "",
                   translator: str = "") -> Translation:
    """Parse a translator's reply. Strict: a malformed reply is an error.

    One accommodation is made — a ```json fence is stripped, because models
    add it reflexively and the content inside is unambiguous. Nothing else is
    repaired. In particular no attempt is made to extract JSON from
    surrounding prose: a reply that did not follow the contract has not
    demonstrated that it followed the rest of it either.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise _refused("the translator returned nothing")
    text = raw.strip()
    m = _FENCE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        data = decode_spec_json(text)
    except SpecError as exc:
        raise _refused(
            f"the translator's reply is not JSON ({exc}); the contract asks for "
            f"one JSON object and nothing else. Reply began: {text[:120]!r}"
        ) from exc
    if not isinstance(data, Mapping):
        raise _refused("the translator's reply is not a JSON object")

    status = data.get("status")
    if status not in ("ok", "needs_clarification", "out_of_scope"):
        raise _refused(
            f"unknown status {status!r}; expected 'ok', 'needs_clarification' "
            f"or 'out_of_scope'"
        )

    def _strings(key) -> List[str]:
        v = data.get(key, [])
        if v is None:
            return []
        if isinstance(v, str):
            return [v]
        if not isinstance(v, (list, tuple)) or not all(isinstance(x, str) for x in v):
            raise _refused(f"{key!r} must be a list of strings")
        return list(v)

    if status == "ok":
        spec = data.get("spec")
        if not isinstance(spec, Mapping):
            raise _refused("status 'ok' requires a 'spec' object")
        return Translation(status="ok", spec_dict=dict(spec),
                           notes=_strings("notes"), raw=raw,
                           source_text=source_text, translator=translator)

    questions = _strings("questions")

    if status == "out_of_scope":
        why = data.get("why")
        if not isinstance(why, str) or not why.strip():
            raise _refused(
                "status 'out_of_scope' requires a 'why' explaining what was "
                "asked and why no kind expresses it"
            )
        family = data.get("family")
        return Translation(
            status="out_of_scope", questions=questions,
            notes=_strings("notes"), raw=raw, source_text=source_text,
            translator=translator,
            family=family if isinstance(family, str) else None,
            why=why.strip(),
        )

    if not questions:
        raise _refused(
            "status 'needs_clarification' requires at least one question"
        )
    partial = data.get("partial")
    return Translation(
        status="needs_clarification",
        spec_dict=dict(partial) if isinstance(partial, Mapping) else None,
        questions=questions, notes=_strings("notes"), raw=raw,
        source_text=source_text, translator=translator,
    )


def spec_from_translation(t: Translation) -> ProblemSpec:
    """Parse and validate a translation. Refuses; never repairs.

    This is the boundary. Everything before it is a guess about what was meant;
    everything after it is the same typed object a hand-written file produces,
    with no provenance-dependent behaviour anywhere downstream.
    """
    if t.status == "out_of_scope":
        # Distinct from a clarification request: there are no questions to ask,
        # so the clarification wording below would print an empty bullet and
        # misdescribe what happened. Say what the translator actually reported.
        fam = f" ({t.family})" if getattr(t, "family", None) else ""
        why = getattr(t, "why", "") or "no reason given"
        raise TranslationError(
            f"the translator reported the request as out of scope{fam} rather "
            f"than producing a specification: {why}"
        )
    if t.status != "ok":
        raise TranslationError(
            "the translator asked for clarification rather than producing a "
            "specification:\n  - " + "\n  - ".join(t.questions)
        )
    if t.spec_dict is None:
        raise TranslationError("no specification in the translation")
    try:
        spec = ProblemSpec.from_dict(t.spec_dict)
        spec.validate()
    except SpecError as exc:
        raise TranslationError(
            f"the translated specification is not valid: {exc}\n"
            f"A malformed translation is never patched: translate again, or allow "
            f"repair rounds (--max-repairs).",
            refusal=f"the translated specification is not valid: {exc}",
        ) from exc
    return spec


def echo(spec: ProblemSpec, source_text: Optional[str] = None, *,
         semantic_audit=None) -> str:
    """What the specification says, in prose derived from the PARSED object.

    It is not the translator's own summary. The point of the echo is to
    show what the system will actually do, which is a function of the parsed
    spec and of nothing else. The deterministic consistency flags
    (`autoeif.assumption_checks`, against ``source_text`` when given) are shown
    here, before confirmation; nothing is corrected on the user's behalf.
    """
    from .assumption_checks import consistency_flags

    lines = [
        "This is the question AutoEIF will answer:",
        "",
        f"  Estimand   {spec.estimand.describe()}",
        f"  Model      {spec.model.describe()}",
        f"  Observed   {', '.join(spec.model.observation)}",
    ]
    if spec.model.assumptions:
        lines.append("  Assumptions (reproduced in the report, established by "
                     "nothing):")
        for a in spec.model.assumptions:
            lines.append(f"    - {a}")
    elif not spec.model.structured_assumptions:
        lines.append("  Assumptions  none declared")
    if spec.model.structured_assumptions:
        lines.append("  Structured assumptions (typed; enter the specification "
                     "hash; established by nothing):")
        for sa in spec.model.structured_assumptions:
            lines.append(f"    - [{sa.discharge}] {sa.describe()}")
    flags = consistency_flags(spec, source_text)
    if flags:
        lines.append("")
        lines.append("  CHECK BEFORE CONFIRMING (deterministic consistency flags; "
                     "nothing was changed):")
        for f in flags:
            lines.append(f"    ! {f.render()}")
    if source_text:
        from .semantic_audit import audit_source

        audit = semantic_audit or audit_source(source_text, spec)
        lines.extend(["", f"  Source-to-Spec semantic audit: {audit.status}",
                      "  Separate from mathematical verification; no input was corrected."])
        if audit.reason:
            lines.append(f"    {audit.reason}")
        for finding in audit.findings:
            lines.append(f"    ! {finding['message']} [source "
                         f"{finding['source_start']}:{finding['source_end']}; "
                         f"{finding['field_path']} = {finding['spec_value']!r}]")
    return "\n".join(lines)


def with_provenance(spec_dict: Mapping[str, Any], *, source_text: str,
                    translator: str, repair_rounds: int = 0) -> Dict[str, Any]:
    """Record, in the spec file itself, that a machine wrote it.

    Goes in ``_comment``, which the parser accepts anywhere and ignores
    entirely — it is data, never evaluated, and cannot affect the derivation,
    the candidate hash or the certificate. The file is the durable record that
    this question was transcribed rather than written, and by what.
    """
    out = {k: v for k, v in spec_dict.items() if k != "_comment"}
    existing = spec_dict.get("_comment")
    note = [
        "TRANSCRIBED FROM NATURAL LANGUAGE -- check it before relying on it.",
        f"Translator: {translator}",
        *([f"Repair rounds used: {repair_rounds} (the parser refused an earlier reply)"]
          if repair_rounds else []),
        "The translator is outside AutoEIF's trust boundary. It proposed this",
        "specification; the typed parser validated it. Semantic audit and user",
        "acceptance are recorded separately; this comment authorizes nothing.",
        "The translator took no part in the derivation, the numerical",
        "falsification, the Lean proof, or the report.",
        "",
        "Original description:",
    ]
    note.extend(f"  {line}" for line in source_text.strip().splitlines())
    if isinstance(existing, str):
        note.extend(["", existing])
    elif isinstance(existing, (list, tuple)):
        note.append("")
        note.extend(str(x) for x in existing)
    return {"_comment": note, **out}


# ---------------------------------------------------------------------------
# Translators
# ---------------------------------------------------------------------------
#: A translator is any callable taking the prompt and returning the raw reply.
Translator = Callable[[str], str]


@dataclass(frozen=True)
class Provider:
    """One way to reach a language model, with the key supplied by the user."""

    name: str
    env_var: str
    package: str
    default_model: str
    #: An OpenAI-compatible endpoint needs a base URL; for the vendors' own APIs a base URL is
    #: optional and replaces the vendor's API URL.
    needs_base_url: bool = False
    note: str = ""


#: Bring your own key. AutoEIF ships no key, stores none, and proxies nothing
#: through any AutoEIF service — the call goes from the user's machine to the
#: endpoint they chose, with the credential they supplied.
#:
#: The list is short and the ``model`` string is free form:
#: maintaining an allow-list of model names would go stale, and a stale entry
#: would block a model that works. The endpoint is the authority on what it
#: serves.
PROVIDERS: Dict[str, Provider] = {
    "anthropic": Provider(
        "anthropic", "ANTHROPIC_API_KEY", "anthropic", "claude-sonnet-5-5"),
    "openai": Provider(
        "openai", "OPENAI_API_KEY", "openai", "gpt-4o"),
    "openai-compatible": Provider(
        "openai-compatible", "OPENAI_API_KEY", "openai", "",
        needs_base_url=True,
        note="Anything speaking the OpenAI chat API — OpenRouter, Together, "
             "Groq, or a local vLLM/Ollama server. Point --base-url at it; a "
             "local server keeps the description on your own machine."),
}

#: Printed before the first outbound call. A description is a research
#: question, sometimes an unpublished one, and sending it to a third party is a
#: real disclosure rather than a detail to leave implicit.
EGRESS_NOTICE = (
    "Your description will be sent to {endpoint} as the prompt for {model}. "
    "Nothing else is sent: not your data, not results, not any file. If that "
    "is not acceptable, use --print-prompt and translate it yourself, or point "
    "--base-url at a model running locally."
)


def _resolve_key(provider: "Provider", api_key: Optional[str],
                 api_key_file: Optional[str] = None) -> str:
    """The user's key, from the argument, a key file or their environment. Never stored.

    A key file is read here, inside the running program, at call time: its content is
    never printed, logged or written anywhere, and the error for an unreadable file names
    the cause without quoting it.
    """
    import os  # noqa: PLC0415

    if api_key and api_key_file:
        raise TranslationError("pass at most one of --api-key and --api-key-file")
    if api_key_file:
        from .runtime_providers import ProviderNotRun, read_api_key_file  # noqa: PLC0415

        try:
            return read_api_key_file(api_key_file)
        except ProviderNotRun as exc:
            raise TranslationError(
                f"the API key file {api_key_file!r} could not be used ({exc}); it must be "
                f"one regular file of at most 8 KiB holding the key as ASCII") from None
    key = api_key or os.environ.get(provider.env_var)
    if not key:
        raise TranslationError(
            f"no API key for provider {provider.name!r}. Set {provider.env_var}, "
            f"pass --api-key-file PATH (a file holding the key) or --api-key. AutoEIF "
            f"ships no key of its own and stores nothing; the credential is used for "
            f"this one request. To avoid "
            f"the network entirely, run `autoeif translate --print-prompt`, "
            f"paste the prompt into any assistant, and feed the reply back "
            f"with --response-file."
        )
    return key


def make_translator(provider: str = "anthropic", *, model: Optional[str] = None,
                    api_key: Optional[str] = None,
                    base_url: Optional[str] = None,
                    api_key_file: Optional[str] = None,
                    max_tokens: int = 4096,
                    on_egress: Optional[Callable[[str], None]] = None
                    ) -> Translator:
    """A translator for a user-supplied endpoint, model and key.

    The vendor SDK is imported lazily and the key is read at call time, so
    AutoEIF has no hard dependency on any client library and no code path that
    touches a credential unless a translation is actually requested.
    """
    if provider not in PROVIDERS:
        raise TranslationError(
            f"unknown provider {provider!r}; known: {sorted(PROVIDERS)}"
        )
    p = PROVIDERS[provider]
    model = model or p.default_model
    if not model:
        raise TranslationError(
            f"provider {provider!r} has no default model; pass --model"
        )
    if p.needs_base_url and not base_url:
        raise TranslationError(
            f"provider {provider!r} needs --base-url (the endpoint you are "
            f"bringing)"
        )

    def _call(prompt: str) -> str:
        key = _resolve_key(p, api_key, api_key_file)
        if on_egress is not None:
            on_egress(EGRESS_NOTICE.format(
                endpoint=base_url or f"the {p.name} API", model=model))
        try:
            if p.name == "anthropic":
                import anthropic  # noqa: PLC0415

                # The endpoint the egress notice names: --base-url when given, else the vendor's API.
                client = anthropic.Anthropic(api_key=key, **({"base_url": base_url} if base_url else {}))
                msg = client.messages.create(
                    model=model, max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                return "".join(b.text for b in msg.content
                               if getattr(b, "type", "") == "text")

            import openai  # noqa: PLC0415

            client = openai.OpenAI(api_key=key, base_url=base_url or None)
            resp = client.chat.completions.create(
                model=model, max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.choices[0].message.content or ""
        except ImportError as exc:
            raise TranslationError(
                f"the {p.package!r} package is not installed. Either "
                f"`pip install {p.package}`, or run `autoeif translate "
                f"--print-prompt`, paste the prompt into any assistant, and "
                f"feed the reply back with --response-file — that route needs "
                f"no package, no key and no network."
            ) from exc
        except TranslationError:
            raise
        except Exception as exc:  # noqa: BLE001 - vendor SDKs raise their own
            # The vendor exception is not chained: some of them
            # include the request body in the message, and the request body is
            # the user's description.
            raise TranslationError(
                f"the {p.name} endpoint returned an error: "
                f"{type(exc).__name__}: {exc}"
            ) from None

    _call.__name__ = f"{provider}:{model}" + (f" @ {base_url}" if base_url else "")
    return _call


#: Repair rounds of a translation by default, and the most a caller may ask for.
DEFAULT_MAX_REPAIRS = 1
MAX_REPAIRS_LIMIT = 3
#: The version of the follow-up request's wording (:func:`repair_prompt`).
REPAIR_PROMPT_VERSION = "translation_repair_v1"
#: A refused reply longer than this is cut in the follow-up request (the cut is marked).
_REPAIR_REPLY_CHARS = 8192
_REPAIR_REFUSAL_CHARS = 2000


def repair_prompt(request: str, reply: str, refusal: str) -> str:
    """The follow-up request of one repair round.

    It carries the original request, the reply the parser refused and the parser's exact
    refusal message, and asks for a corrected reply under the same contract. Nothing in it
    changes what the parser accepts: the corrected reply is parsed by the same parser.
    The original request appears once and the refused reply is cut at ``_REPAIR_REPLY_CHARS``
    characters (with a marker), so a repair request is the original request plus a bounded
    amount.
    """
    refusal = refusal[:_REPAIR_REFUSAL_CHARS]
    if len(reply) > _REPAIR_REPLY_CHARS:
        reply = (reply[:_REPAIR_REPLY_CHARS]
                 + f"\n[... truncated: {len(reply) - _REPAIR_REPLY_CHARS} more characters of the refused reply omitted]")
    return "\n".join([
        "Your previous reply to the request below was refused by the strict parser that reads "
        "it. Reply again, correcting exactly what the parser names, under the same contract: ONE "
        "JSON object and nothing else, no prose, no markdown fence. Keep the reading of the "
        "description; change only what the refusal requires. If the refusal shows that the "
        "description cannot be expressed as asked, answer with status needs_clarification or "
        "out_of_scope instead.",
        "",
        "THE ORIGINAL REQUEST",
        "=" * 20,
        request,
        "",
        "YOUR REFUSED REPLY",
        "=" * 18,
        reply,
        "",
        "THE PARSER'S REFUSAL (exact message)",
        "=" * 36,
        refusal,
    ])


def _accepted_by_the_parser(raw: str, *, text: str, translator: str,
                            check_spec: bool = True) -> Translation:
    """``parse_response`` plus, for an ``ok`` reply, the typed parser; raises what it refuses."""
    t = parse_response(raw, source_text=text, translator=translator)
    if check_spec and t.status == "ok":
        spec_from_translation(t)
    return t


def translate(text: str, translator: Translator, *,
              kind: Optional[str] = None,
              name: Optional[str] = None,
              version: str = DEFAULT_PROMPT_VERSION,
              max_repairs: int = 0) -> Translation:
    """Run one translation. Every reply is parsed here; the final reply's specification is
    validated by :func:`spec_from_translation`, and an earlier one here, so that a repair
    round can be asked for.

    ``max_repairs`` (0 to :data:`MAX_REPAIRS_LIMIT`) bounds the repair rounds. When the
    parser refuses the reply (malformed JSON, an unknown field, an invalid specification),
    one follow-up request (:func:`repair_prompt`) carries the original request, the refused
    reply and the parser's exact message, and the new reply goes through the same parser.
    A clarification request or an out-of-scope answer is a valid reply and is not repaired.
    The result's ``repair_rounds`` and ``repair_attempts`` record what was asked; a final
    refusal is raised with ``repair_rounds`` set.
    """
    if type(max_repairs) is not int or not 0 <= max_repairs <= MAX_REPAIRS_LIMIT:
        raise TranslationError(f"max_repairs must be an integer in 0..{MAX_REPAIRS_LIMIT}")
    prompt = translation_prompt(text, kind=kind, version=version)
    label = str(name or getattr(translator, "__name__", "unknown"))
    request, attempts = prompt, []
    raw = translator(prompt)
    for round_ in range(max_repairs + 1):
        try:
            # The last reply's specification is checked by the caller (`spec_from_translation`),
            # which reports a refusal in its own words; an earlier one is checked here so
            # that a repair round can be asked for.
            t = _accepted_by_the_parser(raw, text=text, translator=label,
                                        check_spec=round_ < max_repairs)
        except TranslationError as exc:
            if exc.refusal is None:
                raise
            attempts.append({"round": round_, "reply_sha256": _sha256(raw),
                             "refusal": exc.refusal[:400]})
            if round_ == max_repairs:
                exc.repair_rounds = round_
                raise
            request = repair_prompt(prompt, raw, exc.refusal)
            raw = translator(request)
            continue
        t.repair_rounds = round_
        t.repair_attempts = attempts
        return t
    raise AssertionError("bounded repair loop has no terminal result")  # pragma: no cover


def _sha256(value: str) -> str:
    import hashlib  # noqa: PLC0415

    return hashlib.sha256(value.encode("utf-8")).hexdigest()
