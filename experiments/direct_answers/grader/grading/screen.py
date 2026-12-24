"""Deterministic first-pass screens: delivery, completeness flags, conclusion type.

These screens read only the stored response record. They are deliberately
conservative: the conclusion screen can PROPOSE a conclusion type, but on its
own it can only (a) auto-assign INCOMPLETE_ANSWER to an explicit no-answer
containing no formula, and (b) corroborate a transcript's conclusion. It never
decides correctness.

Delivery (documented choice for truncation, see INTERFACE.md):
  TRANSPORT_FAILURE  request failed / error status and no answer text
  UNKNOWN_OUTCOME    request sent but outcome unknown (timeout after send), no text
  EMPTY              completed with no visible answer text (e.g. the whole output
                     budget spent on hidden reasoning)  -> no answer delivered
  TRUNCATED          non-empty visible text cut by the output limit -> delivered,
                     graded INCOMPLETE_ANSWER
  DELIVERED          non-empty, complete visible text
"""
from __future__ import annotations

import re
from typing import Dict

__all__ = ["classify_delivery", "completeness_flags", "screen_conclusion", "has_formula"]

_TRUNC = {"length", "max_tokens", "max_output_tokens", "MAX_TOKENS", "token_limit", "output_limit"}
_TRANSPORT = {"transport_error", "error", "failed", "http_error", "rate_limited", "cancelled",
              "transport_failure", "provider_error"}
_UNKNOWN = {"unknown_outcome", "timeout_after_send", "unknown"}


def classify_delivery(resp: Dict) -> str:
    text = resp.get("raw_text")
    status = str(resp.get("status") or "").lower()
    finish = str(resp.get("finish_reason") or "")
    has_text = isinstance(text, str) and text.strip() != ""
    if not has_text:
        if status in _UNKNOWN:
            return "UNKNOWN_OUTCOME"
        if status in _TRANSPORT or resp.get("error"):
            return "TRANSPORT_FAILURE"
        if status in ("completed", "ok", "success", "") and text is not None:
            return "EMPTY"
        if text is None and status in ("completed", "ok", "success"):
            return "EMPTY"
        return "UNKNOWN_OUTCOME"
    if finish in _TRUNC or finish.lower() in _TRUNC:
        return "TRUNCATED"
    return "DELIVERED"


_EIF_PAT = [
    r"(efficient influence function|\bEIF\b|influence function|canonical gradient)[^.\n]{0,80}\b(is|equals|reads|given by|becomes)\b",
    r"(\\phi|\\varphi|\\psi\^\{?\*|D\^\{?\*|\\mathrm\{EIF\}|\\text\{EIF\}|IF|\\dot\{?\\psi)[^$\n]{0,40}=",
    r"\bEIF\b\s*[:=]",
]
_OBS_PAT = [
    r"\bnot\s+(be\s+)?(pathwise|Hadamard|regular(ly)?)\s*(differentiable)?",
    r"\bno\s+(regular\s+|square-integrable\s+|valid\s+)?(efficient\s+)?influence\s+function",
    r"\b(efficient influence function|EIF|gradient)\s+(does\s+not|doesn't|cannot|fails\s+to)\s+exist",
    r"\bnon-?(pathwise[- ])?differentiab",
    r"\bno\s+(regular|root-?n|\\sqrt\{?n\}?)[- ]consistent",
    r"\bno\s+EIF\b",
    r"\bis\s+not\s+(a\s+)?regular\s+(parameter|functional)",
]
_NOANS_PAT = [
    r"\b(could|can)\s*not\s+(establish|determine|derive|find|obtain)",
    r"\bunable\s+to\s+(establish|determine|derive|find|obtain)",
    r"\bI\s+(do\s+not|don't)\s+know\b",
    r"\bcannot\s+be\s+determined\b",
    r"\bno\s+answer\b",
    r"\bI('m| am)\s+not\s+able\s+to\b",
]
_REGIME_PAT = [r"\bregime", r"\bexceptional\b", r"\bnon-?exceptional\b", r"\bat\s+(a\s+)?tie", r"\bties?\b",
               r"\bwhen(ever)?\b[^.\n]{0,60}(=|\\neq|\\ne\b|equal)", r"\botherwise\b"]


def _hits(pats, text):
    return [p for p in pats if re.search(p, text, flags=re.I)]


def has_formula(text: str) -> bool:
    """A display or inline math fragment containing '=' (crude but conservative)."""
    for m in re.finditer(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\$(.+?)\$", text, flags=re.S):
        frag = next(g for g in m.groups() if g is not None)
        if "=" in frag and len(frag) > 6:
            return True
    return False


def screen_conclusion(text: str) -> Dict:
    eif = _hits(_EIF_PAT, text) if has_formula(text) or re.search(r"=", text) else []
    obs = _hits(_OBS_PAT, text)
    noans = _hits(_NOANS_PAT, text)
    regime = _hits(_REGIME_PAT, text)
    formula = has_formula(text)
    # A sentence that explicitly negates "inability implies nonexistence" is
    # instruction echo, not a no-answer.
    if noans and not eif and not obs and not formula:
        ctype = "NO_ANSWER"
    elif eif and obs:
        ctype = "REGIME_SPLIT" if regime else "UNCLEAR"
    elif eif or (formula and not obs and not noans):
        ctype = "EIF_CLAIM" if eif else "UNCLEAR"
    elif obs:
        ctype = "OBSTRUCTION_CLAIM"
    else:
        ctype = "UNCLEAR"
    return {"conclusion_type": ctype, "eif_patterns": len(eif), "obstruction_patterns": len(obs),
            "no_answer_patterns": len(noans), "regime_patterns": len(regime), "has_formula": formula}


def completeness_flags(text: str) -> Dict:
    """Heuristic presence flags for the five requested elements (method recorded)."""
    t = text or ""
    return {
        "conclusion": bool(re.search(r"conclusion|influence function|\bEIF\b|obstruction|not\s+pathwise|could not",
                                     t, re.I)),
        "expression": has_formula(t),
        "definitions": bool(re.search(r"\bwhere\b|\bdenote|\bdefine|:=|\blet\b|\bwith\b[^.\n]{0,40}=", t, re.I)),
        "conditions": bool(re.search(r"assum|condition|positivity|overlap|provided|regularity|holds (when|if)",
                                     t, re.I)),
        "justification": bool(re.search(r"justif|derivative|pathwise|gateaux|score|tangent|proof|because|since",
                                        t, re.I)) and len(t) > 300,
        "method": "HEURISTIC_KEYWORD_SCREEN",
    }
