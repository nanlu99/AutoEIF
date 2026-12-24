"""Read a model's translation reply with the SHIPPED AutoEIF parser (arm D)."""
from __future__ import annotations

from autoeif import nl


def read_reply(content: str):
    """-> (status, detail, spec_dict|None) using nl.parse_response + nl.spec_from_translation.
    status: empty | not_json | bad_status | declined:needs_clarification | declined:out_of_scope | invalid_spec | valid_spec"""
    if not content or not content.strip():
        return "empty", "", None
    try:
        t = nl.parse_response(content)
    except nl.TranslationError as exc:
        msg = str(exc)
        return ("bad_status" if "unknown status" in msg else "not_json"), msg[:300], None
    if t.status == "needs_clarification":
        return "declined:needs_clarification", " | ".join(t.questions)[:500], None
    if t.status == "out_of_scope":
        return "declined:out_of_scope", f"{t.family}: {t.why}"[:500], None
    try:
        nl.spec_from_translation(t)
    except nl.TranslationError as exc:
        return "invalid_spec", str(exc)[:500], t.spec_dict
    return "valid_spec", "", t.spec_dict
