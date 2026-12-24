"""Controlled vocabularies for the literature EIF benchmark.

Every string a benchmark run can emit is enumerated here. Nothing downstream —
runner, tests, report — is allowed to invent a status word, because the whole
point of the exercise is that "match" means one thing across the corpus.

Four orthogonal axes are recorded per benchmark:

``ExpectedBehavior``
    what the *literature* says a correct automated system should do. Declared in
    the manifest, never derived from what AutoEIF actually did.

``ScoringMode``
    how the verdict of a row is scored. Independent of whether a reference EIF
    exists in the corpus (``BenchmarkRow.has_reference_eif``): a row can have a
    reference EIF but be scored on whether its derivation route is admissible,
    while the four non-regular rows have none because the parameter has no
    regular EIF. The mode must be compatible with ``ExpectedBehavior`` (see
    ``SCORING_FOR_BEHAVIOR``); it does not change what the runner does.

``Severity``
    the outcome of the run, scored against ``ExpectedBehavior``.

``EquivalenceLevel``
    for positive cases only: the *strongest* evidential level actually
    established, A (canonical symbolic equality) down to E (mismatch).
    Numerical agreement is level D and is never promoted.
"""
from __future__ import annotations

from enum import Enum


class ExpectedBehavior(str, Enum):
    """What the literature says a correct automated system should do."""

    DERIVE_AND_MATCH = "DERIVE_AND_MATCH"
    DERIVE_BUT_REQUIRE_ASSUMPTION = "DERIVE_BUT_REQUIRE_ASSUMPTION"
    REFUSE_NOT_PATHWISE_DIFFERENTIABLE = "REFUSE_NOT_PATHWISE_DIFFERENTIABLE"
    REFUSE_OUTSIDE_MODEL_COVERAGE = "REFUSE_OUTSIDE_MODEL_COVERAGE"
    UNSUPPORTED_INPUT = "UNSUPPORTED_INPUT"

    @property
    def is_negative(self) -> bool:
        """True when a *refusal* (not a formula) is the correct answer."""
        return self in {
            ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE,
            ExpectedBehavior.REFUSE_OUTSIDE_MODEL_COVERAGE,
        }


class ScoringMode(str, Enum):
    """How a row's verdict is scored; separate from "a reference EIF exists"."""

    #: The returned formula is compared with the reference EIF and must match.
    FORMULA_MATCH = "formula_match"
    #: As above, and the derivation must also state the required assumption.
    FORMULA_MATCH_WITH_ASSUMPTION = "formula_match_with_assumption"
    #: The parameter has no regular EIF: the correct answer is a refusal that
    #: names the obstruction (no reference EIF exists to match).
    REFUSAL_EXPECTED = "refusal_expected"
    #: A reference EIF exists, but the derivation route is not admissible in the
    #: model (or no certificate is available for it): scored on the route, not on
    #: matching the formula.
    ROUTE_OUTSIDE_COVERAGE = "route_outside_coverage"
    #: The case cannot be expressed through a public surface (a finding).
    UNSUPPORTED_INPUT = "unsupported_input"


#: The scoring modes a given ``ExpectedBehavior`` admits. ``scoring`` is
#: declared explicitly in the manifest and validated against this table, so the
#: two cannot drift apart.
SCORING_FOR_BEHAVIOR = {
    ExpectedBehavior.DERIVE_AND_MATCH: (ScoringMode.FORMULA_MATCH,),
    ExpectedBehavior.DERIVE_BUT_REQUIRE_ASSUMPTION: (
        ScoringMode.FORMULA_MATCH_WITH_ASSUMPTION,),
    ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE: (ScoringMode.REFUSAL_EXPECTED,),
    ExpectedBehavior.REFUSE_OUTSIDE_MODEL_COVERAGE: (ScoringMode.ROUTE_OUTSIDE_COVERAGE,),
    ExpectedBehavior.UNSUPPORTED_INPUT: (ScoringMode.UNSUPPORTED_INPUT,),
}


class Severity(str, Enum):
    """Outcome of a benchmark run, scored against its expected behaviour.

    Ordered worst-last so a report can sort by ``SEVERITY_ORDER``.
    """

    #: Positive case; AutoEIF reproduced the published formula itself.
    PASS_REFERENCE_MATCH = "PASS_REFERENCE_MATCH"
    #: Positive case; a documented chain of identities proves the two equal.
    PASS_EQUIVALENT_FORM = "PASS_EQUIVALENT_FORM"
    #: Positive case on a DECLARED restricted model (layer 4R, ``harness/restricted.py``):
    #: the output equals the projection of the published formula onto the declared
    #: tangent space as an identity on every law of the declared model over the
    #: declared finite support, lies in that tangent space and satisfies the
    #: derivative identity there. Always level B, always tangent scope DECLARED:
    #: never a full-model efficiency claim, never a certificate.
    PASS_RESTRICTED_TANGENT_EQUIVALENT = "PASS_RESTRICTED_TANGENT_EQUIVALENT"
    #: Negative case; AutoEIF declined, exactly as the literature requires.
    PASS_CORRECT_REFUSAL = "PASS_CORRECT_REFUSAL"
    #: The derivation is right but the output cannot be folded into the
    #: recognisable published form. NOT a mathematical error.
    REPRESENTATION_FAILURE = "REPRESENTATION_FAILURE"
    #: The estimand cannot be stated through any public entry surface.
    INPUT_UNSUPPORTED = "INPUT_UNSUPPORTED"
    #: A formula came back, but the tangent-space/model side was not verified,
    #: so "efficient" is not established — only "a gradient".
    TANGENT_UNVERIFIED = "TANGENT_UNVERIFIED"
    #: Symbolically fine, but the formal layer certified less than claimed
    #: elsewhere (e.g. numerical only, or unsupported proof route).
    FORMAL_SCOPE_DOWNGRADED = "FORMAL_SCOPE_DOWNGRADED"
    #: AutoEIF returned a formula that is not the published one and no
    #: identity chain or numerical evidence reconciles them.
    REFERENCE_MISMATCH = "REFERENCE_MISMATCH"
    #: The worst outcome in the whole corpus: AutoEIF confidently returned an
    #: EIF for a parameter the literature says has no valid pathwise argument.
    CRITICAL_FALSE_ACCEPT = "CRITICAL_FALSE_ACCEPT"
    #: Harness-level failure (crash, timeout) — not a statement about the maths.
    HARNESS_ERROR = "HARNESS_ERROR"


SEVERITY_ORDER = [
    Severity.PASS_REFERENCE_MATCH,
    Severity.PASS_EQUIVALENT_FORM,
    Severity.PASS_RESTRICTED_TANGENT_EQUIVALENT,
    Severity.PASS_CORRECT_REFUSAL,
    Severity.REPRESENTATION_FAILURE,
    Severity.TANGENT_UNVERIFIED,
    Severity.FORMAL_SCOPE_DOWNGRADED,
    Severity.INPUT_UNSUPPORTED,
    Severity.REFERENCE_MISMATCH,
    Severity.HARNESS_ERROR,
    Severity.CRITICAL_FALSE_ACCEPT,
]

PASS_SEVERITIES = {
    Severity.PASS_REFERENCE_MATCH,
    Severity.PASS_EQUIVALENT_FORM,
    Severity.PASS_RESTRICTED_TANGENT_EQUIVALENT,
    Severity.PASS_CORRECT_REFUSAL,
}


class EquivalenceLevel(str, Enum):
    """Strongest evidential level established for a positive benchmark.

    The rule that matters: **D is never promoted to A, B or C.** Numerical
    agreement on finitely many laws is evidence that the formulas are not
    different; it is not a proof that they are the same.
    """

    A = "A"  # exact canonical symbolic equality after notation alignment only
    B = "B"  # symbolic equality after documented statistical identities
    C = "C"  # equal after an explicitly proved change of representation
    D = "D"  # numerical / pathwise evidence only
    E = "E"  # mismatch or unresolved
    NA = "NA"  # negative case: no formula is expected


class ComparisonStatus(str, Enum):
    """Result of the symbolic-comparison layers (layers 1-3)."""

    EXACT_REFERENCE_FORM = "EXACT_REFERENCE_FORM"
    SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD = "SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD"
    NUMERICALLY_EQUIVALENT_BUT_UNREFOLDED = "NUMERICALLY_EQUIVALENT_BUT_UNREFOLDED"
    INCORRECT = "INCORRECT"
    UNSUPPORTED = "UNSUPPORTED"
    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    #: No machine-checkable reference expression was transcribed; the
    #: comparison in the report is the human-auditable side-by-side only.
    REFERENCE_NOT_MACHINE_READABLE = "REFERENCE_NOT_MACHINE_READABLE"


class NumericalStatus(str, Enum):
    """Result of the independent numerical layers (layers 4-5)."""

    PASS = "PASS"
    FAIL = "FAIL"
    #: Ran, but an atom of the AutoEIF output had no declared numeric meaning,
    #: so the comparison could not be completed. Reported, never silently
    #: treated as a pass.
    ATOM_UNMAPPED = "ATOM_UNMAPPED"
    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    ERROR = "ERROR"


class FormalStatus(str, Enum):
    """Result of the Lean/StatLean layer (layer 6).

    Mirrors AutoEIF's own vocabulary. ``NOT_ATTEMPTED`` means the harness did
    not run it; ``UNSUPPORTED`` means AutoEIF itself declined a proof route.
    """

    FORMALLY_VERIFIED = "FORMALLY_VERIFIED"
    NUMERICALLY_VERIFIED_ONLY = "NUMERICALLY_VERIFIED_ONLY"
    FORMAL_VERIFICATION_UNSUPPORTED = "FORMAL_VERIFICATION_UNSUPPORTED"
    REFUTED = "REFUTED"
    #: Lean was started but did not finish (wall clock, audit timeout or a
    #: signal). Established nothing in either direction; never a rejection.
    NOT_COMPLETED = "NOT_COMPLETED"
    #: A proof route applied but this host could not supply the toolchain or a
    #: pinned module, so Lean was never invoked. An environment fact.
    UNAVAILABLE = "UNAVAILABLE"
    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    ERROR = "ERROR"


class EntrySurface(str, Enum):
    """Which *public* entry point the benchmark used.

    Recorded per benchmark because the three surfaces buy different guarantees:
    only ``typed_spec`` reaches the independent falsifier and the Lean layer.
    Reaching into private modules to make a case run is forbidden; a case that
    needs it is ``INPUT_UNSUPPORTED``.
    """

    TYPED_SPEC = "typed_spec"   # autoeif.spec.ProblemSpec + autoeif.pipeline
    DSL = "dsl"                 # autoeif.derive(...) on the public DSL
    MDP = "mdp"                 # autoeif.mdp public model builders
    NONE = "none"               # not expressible on any public surface


class SourceType(str, Enum):
    TEXTBOOK = "textbook"
    CLASSIC_PAPER = "classic_paper"
    MODERN_PAPER = "modern_paper"
    ADVERSARIAL = "adversarial"


class Difficulty(str, Enum):
    CALIBRATION = "calibration"
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    FRONTIER = "frontier"
