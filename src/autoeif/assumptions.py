"""Typed assumption management.

A formal theorem is worth exactly as much as its hypotheses, so assumptions must
not be an undifferentiated list of sentences. Each one is classified by *how it
is discharged*:

``PROVED``       established inside the generated certificate (e.g. a constant
                 functional's derivative is zero — proved, not assumed). Only a
                 route may assign it, explicitly in code; it is never inferred
                 from the wording of an assumption.
``STRUCTURAL``   enforced by the pipeline itself (the model's tangent space is
                 what the spec declares; the candidate is the derived one).
``MODEL``        a substantive statistical assumption the user is asserting
                 (a response model, a propensity or regression model).
``IDENTIFICATION`` an assumption linking the target to the observed-data law
                 (unconfoundedness, consistency, positivity, MAR). Assigned to
                 typed ``model.structured_assumptions`` entries by their kind,
                 and to free text by the deterministic keyword rules
                 :data:`IDENTIFICATION_RULES` . This
                 changes report grouping only: no hash, candidate or
                 certificate reads an assumption's kind.
``REGULARITY``   analytic side conditions (integrability, MemLp, boundedness,
                 QMD) that the theorem takes as hypotheses.
``UNVERIFIED``   acknowledged but neither proved nor enforced — must be visible.

The hard rule is :func:`check_not_circular`. An assumption that asserts the
candidate *is* an influence function, or that the derivative identity already
holds, would make the theorem vacuous. Such an assumption is not a weaker
result — it is no result. The check runs over every assumption attached to a
certificate and raises rather than letting one through.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "Assumption",
    "PROVED",
    "STRUCTURAL",
    "MODEL",
    "IDENTIFICATION",
    "REGULARITY",
    "UNVERIFIED",
    "CircularAssumption",
    "check_not_circular",
    "identification_rule",
    "IDENTIFICATION_RULES",
    "normalise",
    "group_by_kind",
]

PROVED = "proved"
STRUCTURAL = "structural"
MODEL = "model"
IDENTIFICATION = "identification"
REGULARITY = "regularity"
UNVERIFIED = "unverified"

_KINDS = (PROVED, STRUCTURAL, MODEL, IDENTIFICATION, REGULARITY, UNVERIFIED)

_KIND_GLOSS = {
    PROVED: "Proved inside the certificate",
    STRUCTURAL: "Enforced by the pipeline",
    MODEL: "Statistical assumption you are asserting",
    IDENTIFICATION: "Identification assumption you are asserting (not checked)",
    REGULARITY: "Analytic side condition taken as a hypothesis",
    UNVERIFIED: "Acknowledged but NOT checked",
}


class CircularAssumption(RuntimeError):
    """An assumption asserts the very thing the certificate claims to prove."""


@dataclass(frozen=True)
class Assumption:
    text: str
    kind: str = REGULARITY

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise ValueError(f"unknown assumption kind {self.kind!r}; expected one of {_KINDS}")

    def render(self) -> str:
        return f"[{self.kind}] {self.text}"


# Patterns that would smuggle the conclusion into the hypotheses. These are
# about the CANDIDATE: "P is a probability measure" or "Y is
# square-integrable" are legitimate and must not trip this.
_CIRCULAR_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bIsEfficientInfluenceFunction\b"),
     "asserts the candidate is the efficient influence function"),
    (re.compile(r"\bIsInfluenceFunction\b"),
     "asserts the candidate is an influence function"),
    (re.compile(r"candidate\s+is\s+(an?|the)?\s*(efficient\s+)?influence\s+function", re.I),
     "asserts the candidate is an influence function"),
    (re.compile(r"the\s+(pathwise[- ])?derivative\s+identity\s+(already\s+)?holds", re.I),
     "assumes the pathwise-derivative identity, which is the conclusion"),
    (re.compile(r"\bphi\b.*\brepresents\b.*\bderivative\b", re.I),
     "assumes the candidate represents the derivative"),
    (re.compile(r"candidate\s+is\s+correct", re.I),
     "assumes the candidate is correct"),
)


#: Free text that states unconfoundedness, consistency, positivity or
#: missing-at-random is filed as IDENTIFICATION. Each rule is ``(name, match,
#: veto)``; a text is IDENTIFICATION when some rule's ``match`` fires and its
#: ``veto`` (if any) does not. The vetoes keep the statistical senses of the
#: same words out: "consistency of the estimator", "asymptotic consistency",
#: "positivity of the Fisher information", "exchangeable observations".
#: Plain regular expressions over the text, case-insensitive except ``MAR``;
#: no LLM. A claim of proof ("proved", "established") is checked first and
#: stays UNVERIFIED whatever else the sentence says.
_ESTIMATOR_SENSE = (
    r"(?:estimat|test\b|variance|nuisance|fit|regression|learner|model\b"
    r"|bootstrap|sandwich|plug-?in|algorithm|procedure|method)")
IDENTIFICATION_RULES: Tuple[Tuple[str, "re.Pattern[str]",
                                  "Optional[re.Pattern[str]]"], ...] = (
    ("unconfoundedness",
     re.compile(r"unconfound|no\s+(?:unmeasured|unobserved|hidden|residual)\s+"
                r"confound|unmeasured\s+confound|ignorab"
                r"|conditional(?:ly)?\s+exchangeab|\bexchangeability\b"
                r"|selection\s+on\s+observables", re.I),
     None),
    ("consistency",
     re.compile(r"\bconsistency\b|\bSUTVA\b|stable\s+unit\s+treatment", re.I),
     re.compile(r"consistency\s+of\s+(?:the\s+|an?\s+|its\s+|our\s+)?"
                r"(?:[\w-]+\s+){0,3}?" + _ESTIMATOR_SENSE
                + r"|(?:asymptotic|uniform|weak|strong|statistical|root-?n|"
                r"l_?2|rate)[\s-]+consistency"
                r"|consistency\s+(?:rate|result|theorem|proof)", re.I)),
    ("positivity",
     re.compile(r"\bpositivity\b|\boverlap\b", re.I),
     re.compile(r"positivity\s+of\s+(?:the\s+)?(?:fisher\s+)?(?:information|"
                r"variance|hessian|eigenvalue|determinant|matrix|kernel)"
                r"|intervals?\s+(?:do\s+not\s+|don't\s+)?overlap", re.I)),
    ("missing_at_random",
     re.compile(r"(?i:missing\s+(?:completely\s+)?at\s+random)|\bMC?AR\b"),
     None),
)


def identification_rule(text: str) -> Optional[str]:
    """The name of the :data:`IDENTIFICATION_RULES` rule ``text`` satisfies, or
    ``None``. Exposed so the rule can be documented and tested on its own."""
    for name, match, veto in IDENTIFICATION_RULES:
        if match.search(text) and not (veto is not None and veto.search(text)):
            return name
    return None


def normalise(items: Iterable) -> List[Assumption]:
    """Accept plain strings alongside typed assumptions."""
    out: List[Assumption] = []
    for it in items or ():
        if isinstance(it, Assumption):
            out.append(it)
        else:
            out.append(Assumption(str(it), _infer_kind(str(it))))
    return out


def _infer_kind(text: str) -> str:
    """Best-effort classification for assumptions supplied as bare strings.

    **This function can never return ``PROVED``.** ``PROVED`` means *established
    inside the generated certificate*, which is a fact about a Lean proof, not a
    property of an English sentence. Inferring it from prose is how a free-text
    assumption would acquire proof status by containing the right word, so a
    sentence such as "the identity was proved by hand" is never classified as
    ``PROVED``.

    The text is written by the derivation layer or by a user-supplied identity —
    the same side of the trust boundary as the candidate. A route that
    discharges an assumption inside its certificate says so by constructing
    ``Assumption(text, PROVED)`` explicitly, in code. Everything inferred from a
    bare string is, at best, unverified.

    Free-text assumptions may explain the model but must not acquire ``PROVED``
    status from words such as "proved" or "established".
    """
    t = text.lower()
    if "proved" in t or "established" in t:
        # Not `PROVED`. A sentence claiming something was proved is
        # a claim, and an unverified claim is exactly what `UNVERIFIED` is for:
        # acknowledged, and visible in every report.
        return UNVERIFIED
    if identification_rule(text) is not None:
        return IDENTIFICATION
    if any(k in t for k in ("memlp", "integrab", "square-integrable", "bounded",
                            "qmd", "dominat", "moment")):
        return REGULARITY
    if any(k in t for k in ("tangent space", "locally nonparametric",
                            "probability measure")):
        return STRUCTURAL
    if any(k in t for k in ("missing at random", "mar ", "positivity",
                            "propensity", "regression", "i.i.d", "response model",
                            "coarsening", "declared support")):
        return MODEL
    return REGULARITY


def check_not_circular(assumptions: Sequence) -> None:
    """Raise if any assumption asserts the certificate's own conclusion.

    Defence in depth: the routes are written never to emit such a hypothesis,
    the Lean runner scans the generated source for them, and this catches the
    report/metadata path as well.
    """
    for a in normalise(assumptions):
        for pattern, why in _CIRCULAR_PATTERNS:
            if pattern.search(a.text):
                raise CircularAssumption(
                    f"assumption {a.text!r} {why}; a certificate that assumes "
                    "its own conclusion establishes nothing"
                )


def group_by_kind(assumptions: Sequence) -> List[Tuple[str, str, List[str]]]:
    """``[(kind, gloss, [texts])]`` in a fixed, report-friendly order."""
    items = normalise(assumptions)
    out = []
    for kind in _KINDS:
        texts = [a.text for a in items if a.kind == kind]
        if texts:
            out.append((kind, _KIND_GLOSS[kind], texts))
    return out
