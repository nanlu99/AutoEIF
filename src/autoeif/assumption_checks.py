"""Deterministic consistency flags for a (possibly machine-translated) spec.

A translation that parses is not thereby faithful: a reply
can drop the stated i.i.d. sampling, and the parser accepts an
``ate`` whose ``levels`` are swapped. These checks compare the PARSED spec with
itself and, when given, with the user's source text. They are plain string and
set logic -- no LLM, no network -- and they only FLAG: nothing is corrected, the
flags are shown in :func:`autoeif.nl.echo` before the user confirms, and the
user decides. These warning heuristics do not establish semantic
fidelity: :mod:`autoeif.semantic_audit` contextualizes their evidence and
enforces the source-to-Spec gate separately from mathematical verification.

Contradictions that make a spec meaningless (an undeclared coordinate, a factor
declared ``known`` in the assumptions but ``unrestricted`` in ``model.factors``)
are not flags: ``ModelSpec.from_dict`` refuses them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Set, Tuple

from .spec import ProblemSpec

__all__ = ["Flag", "consistency_flags"]


@dataclass(frozen=True)
class Flag:
    code: str
    message: str

    def render(self) -> str:
        return f"[{self.code}] {self.message}"


_IID = re.compile(r"\bi\.?\s?i\.?\s?d\b|independent(ly)?\s*(and|,)?\s*identically\s+"
                  r"distributed", re.I)

#: Assumption kinds whose mention in the source text must be recorded somewhere
#: in the spec (structured, or as free text matching the same words).
_MENTIONS = {
    "unconfoundedness": re.compile(r"unmeasured\s+confound|unconfound|exchangeab"
                                   r"|ignorab", re.I),
    "positivity": re.compile(r"positivity|\boverlap\b", re.I),
    "consistency": re.compile(r"\bconsistency\b", re.I),
    "missing_at_random": re.compile(r"missing\s+at\s+random|\bMAR\b"),
}

_TREATED = r"(?:treated|treatment|active|exposed)"
_CONTROL = r"(?:control|untreated|placebo|unexposed|reference)"
_NUM = r"(-?\d+(?:/\d+)?)"
_VS = r"(?:versus|vs\.?|compared\s+(?:with|to)|against|relative\s+to)"


def _declares(spec: ProblemSpec, kind: str, pattern: "re.Pattern[str]") -> bool:
    if any(a.kind == kind for a in spec.model.structured_assumptions):
        return True
    texts = list(spec.model.assumptions) + [
        str(a.get("text")) for a in spec.model.structured_assumptions
        if a.kind == "other"]
    return any(pattern.search(t) for t in texts)


def _level_evidence(text: str, treatment: str,
                    outcome: str) -> Tuple[Set[Fraction], Set[Fraction], List[str]]:
    """Levels the text names as treated/active and as control, with quotes."""
    treated: Set[Fraction] = set()
    control: Set[Fraction] = set()
    quotes: List[str] = []
    t, y = re.escape(treatment), re.escape(outcome)

    def add(bucket, value, m):
        bucket.add(Fraction(value))
        quotes.append(m.group(0).strip())

    for m in re.finditer(_NUM + r"\s*=\s*" + _TREATED + r"\b", text, re.I):
        add(treated, m.group(1), m)
    for m in re.finditer(_NUM + r"\s*=\s*" + _CONTROL + r"\b", text, re.I):
        add(control, m.group(1), m)
    for m in re.finditer(_TREATED + r"\s*\(\s*" + t + r"\s*=\s*" + _NUM + r"\s*\)",
                         text, re.I):
        add(treated, m.group(1), m)
    for m in re.finditer(_CONTROL + r"\s*\(\s*" + t + r"\s*=\s*" + _NUM + r"\s*\)",
                         text, re.I):
        add(control, m.group(1), m)
    # "X = 1 versus X = 0": the first-named level is the active one.
    for m in re.finditer(r"\b" + t + r"\s*=\s*" + _NUM + r"\s*" + _VS + r"\s*" + t
                         + r"\s*=\s*" + _NUM, text, re.I):
        treated.add(Fraction(m.group(1)))
        control.add(Fraction(m.group(2)))
        quotes.append(m.group(0).strip())
    # "E[Y(1)] - E[Y(0)]" / "E[Y(1) - Y(0)]": the contrast is first minus second.
    for m in re.finditer(r"\b" + y + r"\(\s*" + _NUM + r"\s*\)\s*\]?\s*[-−–]\s*"
                         r"(?:E\s*\[\s*)?" + y + r"\(\s*" + _NUM + r"\s*\)", text):
        treated.add(Fraction(m.group(1)))
        control.add(Fraction(m.group(2)))
        quotes.append(m.group(0).strip())
    return treated, control, quotes


def consistency_flags(spec: ProblemSpec,
                      source_text: Optional[str] = None) -> List[Flag]:
    """Every deterministic consistency flag for ``spec`` (and its source text)."""
    text = source_text or ""
    flags: List[Flag] = []

    if not _declares(spec, "iid", _IID):
        if _IID.search(text):
            flags.append(Flag("missing_iid", (
                "the description states i.i.d. sampling, but the specification "
                "records no i.i.d. assumption; add {\"kind\": \"iid\"} to "
                "model.structured_assumptions if that is what you meant")))
        else:
            flags.append(Flag("missing_iid", (
                "the specification records no i.i.d. sampling assumption; the "
                "efficient influence function presumes i.i.d. observations")))

    for kind, pattern in _MENTIONS.items():
        if pattern.search(text) and not _declares(spec, kind, pattern):
            flags.append(Flag(f"missing_{kind}", (
                f"the description mentions {kind.replace('_', ' ')}, but the "
                f"specification records no such assumption")))

    p = spec.estimand.params
    if spec.estimand.kind == "ate" and text:
        want_t, want_c = p["levels"]
        treated, control, quotes = _level_evidence(text, p["treatment"], p["outcome"])
        if want_t in control or want_c in treated:
            flags.append(Flag("swapped_levels", (
                f"estimand.levels = [{want_t}, {want_c}] contrasts {want_t} "
                f"(treated) against {want_c} (control), but the description says "
                f"{'; '.join(quotes)}")))

    treatment = p.get("treatment") if isinstance(p, dict) else None
    if treatment is not None:
        for a in spec.model.structured_assumptions:
            if a.get("treatment") not in (None, treatment):
                flags.append(Flag("role_mismatch", (
                    f"the {a.kind} assumption names treatment "
                    f"{a.get('treatment')!r}, but the estimand's treatment is "
                    f"{treatment!r}")))
    return flags
