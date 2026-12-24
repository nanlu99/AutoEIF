"""Free-text identification assumptions are grouped as IDENTIFICATION.

Design: free-text unconfoundedness, consistency, positivity
and MAR are filed under IDENTIFICATION by deterministic keyword rules
(`autoeif.assumptions.IDENTIFICATION_RULES`). Report grouping only: the kind of
an assumption enters no spec hash, candidate or certificate.

Positive controls are sentences actually used in the corpus, the examples and
the walkthrough replies; negative controls are the statistical senses of the
same words, which must not misfire.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from autoeif.assumptions import (
    IDENTIFICATION,
    MODEL,
    REGULARITY,
    STRUCTURAL,
    UNVERIFIED,
    _infer_kind,
    group_by_kind,
    identification_rule,
)
from autoeif.bundle import spec_record
from autoeif.spec import ProblemSpec

REPO = Path(__file__).resolve().parents[1]

POSITIVE = [
    # unconfoundedness
    ("No unmeasured confounding given W.", "unconfoundedness"),
    ("No unmeasured confounding: Y(x) ⊥ X | Z for every level x.", "unconfoundedness"),
    ("Unconfoundedness: Y(a) independent of A given W.", "unconfoundedness"),
    ("Treatment assignment is strongly ignorable given Z.", "unconfoundedness"),
    ("Conditional exchangeability holds given L.", "unconfoundedness"),
    ("Exchangeability: Y(1), Y(0) ⊥ A | W.", "unconfoundedness"),
    ("Selection on observables.", "unconfoundedness"),
    # consistency
    ("Consistency: Y = Y(X).", "consistency"),
    ("Consistency (Y = Y(A) when A is received).", "consistency"),
    ("SUTVA holds.", "consistency"),
    ("Stable unit treatment value assumption.", "consistency"),
    # positivity
    ("Positivity: 0 < P(A = a | W) for both levels.", "positivity"),
    ("Positivity: π(X) ≠ 0 everywhere (no covariate value has zero probability "
     "of being observed).", "positivity"),
    ("Strict overlap: the propensity is bounded away from 0 and 1.", "positivity"),
    # missing at random
    ("Missing at random: Y ⟂ R | Z.", "missing_at_random"),
    ("Missing at random: Y independent of R given Z.", "missing_at_random"),
    ("Y is MAR given X.", "missing_at_random"),
    ("Outcomes are missing completely at random (MCAR).", "missing_at_random"),
]

NEGATIVE = [
    # the estimator sense of "consistency"
    "Consistency of the estimator requires the nuisances to converge.",
    "consistency of the AIPW estimator under either model",
    "Asymptotic consistency of the variance estimator.",
    "Uniform consistency of the nuisance estimates at rate n^{-1/4}.",
    "L2 consistency of the outcome regression.",
    "The consistency rate is n^{-1/2}.",
    # other senses of "positivity"/"overlap"
    "Positivity of the Fisher information.",
    "Positivity of the variance: Var(X) > 0.",
    "The confidence intervals overlap.",
    # i.i.d.-type exchangeability and lookalikes
    "The observations are exchangeable.",
    "Observations are i.i.d. draws from P.",
    "Y is square-integrable under P (MemLp Y 2 P).",
    "The response model is correctly specified.",
    "The marginal density is bounded.",
    "mar is not a keyword in lower case: the summary does not mar the result.",
    "Var_P(X) != 0.",
]


@pytest.mark.parametrize("text, rule", POSITIVE)
def test_free_text_identification_is_recognised(text, rule):
    assert identification_rule(text) == rule
    assert _infer_kind(text) == IDENTIFICATION


@pytest.mark.parametrize("text", NEGATIVE)
def test_other_senses_of_the_words_do_not_misfire(text):
    assert identification_rule(text) is None
    assert _infer_kind(text) != IDENTIFICATION


@pytest.mark.parametrize("text, kind", [
    ("Y is square-integrable under P (MemLp Y 2 P).", REGULARITY),
    ("Observations are i.i.d. draws from P.", MODEL),
    ("The model is locally nonparametric: the tangent space is all of L2_0(P).",
     STRUCTURAL),
    # A claim of proof stays UNVERIFIED even when it names an identification
    # assumption: wording never upgrades, and the proof check runs first.
    ("Positivity was established in Lean.", UNVERIFIED),
    ("Consistency: Y = Y(X), proved by hand.", UNVERIFIED),
])
def test_the_other_kinds_are_unchanged(text, kind):
    assert _infer_kind(text) == kind


def test_report_grouping_of_the_mar_example():
    spec = json.loads((REPO / "examples/specs/mar_mean_aipw.json").read_text())
    texts = spec["model"]["assumptions"]
    groups = {k: ts for k, _, ts in group_by_kind(texts)}
    ident = [t for t in texts if identification_rule(t)]
    assert ident and groups[IDENTIFICATION] == ident


def test_grouping_does_not_touch_the_spec_record():
    """The kind is computed at report time only; the spec record (and so the
    spec hash and everything bound to it) carries the text, not the kind."""
    d = json.loads((REPO / "examples/specs/ate_aipw.json").read_text())
    rec = json.dumps(spec_record(ProblemSpec.from_dict(d)), sort_keys=True)
    assert IDENTIFICATION not in rec and "regularity" not in rec
