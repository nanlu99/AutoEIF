"""What a WITHHELD run may publish (output gate).

A run whose ``candidate_withheld`` record is set released no answer-usable
candidate: the pipeline has already removed the candidate's node, SymPy, LaTeX,
canonical IR and replay from the result object. What it cannot remove is the
Lean certificate that was generated BEFORE adjudication and is still on disk
(``formal.artifact_path``): that file defines ``candidate`` and states the
theorem about it, so shipping, printing or linking it is publishing the
candidate. The same holds for the Lean process output, which echoes terms of
the file.

:func:`published_view` is the single place that decides what a publishing
surface (bundle, PDF, theorem document) may read. For a withheld result it is a
shallow copy whose formal record has its artifact path replaced by ``[withheld]`` and no Lean stdout/stderr;
everything else (verdict, check records, reason codes, candidate hash) is kept.
For any other result it is the same object, so its output is the full result.

The pipeline generates certificates in a private directory and deletes a
withheld run's certificate, so normally there is no file to protect here;
this view is the second line of defence for any surface that renders a result.
"""
from __future__ import annotations

import copy
from typing import Any, Dict


def is_withheld(result: Any) -> bool:
    """Does ``result`` carry a candidate-withheld record?"""
    return bool(getattr(result, "candidate_withheld", None))


def withheld_note(result: Any) -> str:
    """One plain-text sentence for a surface that would have shown the candidate."""
    record: Dict[str, Any] = getattr(result, "candidate_withheld", None) or {}
    codes = ", ".join(str(c) for c in record.get("reason_codes", ()) or ()) or "(none recorded)"
    return ("Candidate withheld: no answer-usable candidate and no Lean source "
            "for it is released. See the reason codes: " + codes + ".")


def published_view(result: Any) -> Any:
    """``result`` itself, or for a withheld run a copy safe to hand to a renderer."""
    if not is_withheld(result):
        return result
    view = copy.copy(result)
    formal = getattr(result, "formal", None)
    if formal is not None:
        redacted = copy.copy(formal)
        # The generated source lives at artifact_path; its text is what the
        # runner's stdout/stderr (and `stderr_tail`) quote.
        # Same marker as `PipelineResult.to_dict` uses for the path.
        if getattr(redacted, "artifact_path", ""):
            redacted.artifact_path = "[withheld]"
        for name in ("stdout", "stderr"):
            if hasattr(redacted, name):
                setattr(redacted, name, "")
        view.formal = redacted
    # The private withheld payloads (node, derivative, SymPy form, projection)
    # live in a registry keyed by the ORIGINAL object (pipeline._PRIVATE), so this
    # copy carries none of them.
    return view
