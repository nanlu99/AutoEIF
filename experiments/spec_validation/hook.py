"""Experiment-only switch that removes M1's separable checks. Not reachable from the CLI or the public API.

    with m1_off() as rec:
        spec = ProblemSpec.from_dict(d)      # structural parse only; legality checks record instead of raising
        res = pipeline.run(spec, ...)        # validate() and the adjudication stop record instead of refusing
    rec.skipped                              # [(where, message)] -- what M1 would have refused

``where`` is "from_dict" (legality sites in spec.py written as ``_legality(...)``), "validate" (ProblemSpec.validate,
the cross-field checks) or "adjudication" (pipeline.run's identification/route stop).
"""
from __future__ import annotations

from contextlib import contextmanager

from autoeif import spec as _spec

_ORIGINAL_VALIDATE = _spec.ProblemSpec.validate


def _validate_recording(self):
    """ProblemSpec.validate with its refusal recorded and swallowed (installed only inside m1_off)."""
    try:
        _ORIGINAL_VALIDATE(self)
    except Exception as exc:  # noqa: BLE001
        _spec._M1_ABLATION.skipped.append(("validate", f"{type(exc).__name__}: {exc}"))


class Recorder:
    def __init__(self):
        self.skipped: list[tuple[str, str]] = []


@contextmanager
def m1_off():
    if _spec._M1_ABLATION is not None:
        raise RuntimeError("M1 hook already installed")
    rec = Recorder()
    _spec._M1_ABLATION = rec
    _spec.ProblemSpec.validate = _validate_recording
    try:
        yield rec
    finally:
        _spec.ProblemSpec.validate = _ORIGINAL_VALIDATE
        _spec._M1_ABLATION = None
