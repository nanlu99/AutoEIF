"""Per-pass instrumentation of the symbolic pipeline.

Some failures are failures of *representation*, not of differentiation: the
derivative is right and the final expression cannot be folded back into a shape
a statistician recognises. That is a different defect from a wrong formula, and
it is invisible if only the final string is recorded.

So this module re-runs the six compiler passes one at a time and measures the
expression after each, giving a size profile:

    lower → gateaux_diff → sift → refold → expectation-recognition → identities

Notes.

**This reads private modules on purpose, and only to measure.** The benchmark
itself always calls the public surface; this profile is a *side* measurement
taken afterwards, and nothing it computes can turn a failing case into a
passing one. It is reported as diagnostics, never as a result.

**A profile can be unavailable.** The implicit-function, efficient-score and
MDP routes do not go through the plain six-pass sequence, so for those the
profile is recorded as unavailable with the reason, rather than fabricated from
whatever passes happen to accept the input.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import sympy as sp

__all__ = ["PassMeasurement", "PipelineProfile", "expression_size", "profile_dsl_estimand"]


def expression_size(expr: Any) -> Dict[str, int]:
    """Three complementary size measures — they disagree in informative ways.

    ``ops`` is SymPy's operation count; ``nodes`` counts every AST node
    including leaves; ``chars`` is the printed length. A refolding pass that
    replaces a large fraction with one nuisance symbol collapses all three; a
    formatter that re-expands a folded form at print time collapses ``ops`` and
    ``nodes`` but not ``chars``, which is exactly the "reference-identical
    structure exists internally but the printer expands it again" case,
    which is classified separately.
    """
    try:
        e = sp.sympify(expr)
    except (TypeError, ValueError, AttributeError, sp.SympifyError):
        text = str(expr)
        return {"ops": -1, "nodes": -1, "chars": len(text)}
    try:
        ops = int(sp.count_ops(e))
    except (TypeError, ValueError, RecursionError):
        ops = -1
    try:
        nodes = sum(1 for _ in sp.preorder_traversal(e))
    except (RecursionError, TypeError):
        nodes = -1
    # Printer fast path only (see ``autoeif._printing_guard``): the printed text,
    # and so ``chars``, is unchanged; a closed factor holding an undefined
    # function does not cost a failed numerical evaluation per print.
    # Imported here, like every other autoeif import in this module, so the
    # harness stays importable (and this measure usable) without AutoEIF.
    try:
        from autoeif._printing_guard import (
            undefined_function_numbers_are_not_complex as printer_fast_path,
        )
    except ImportError:  # pragma: no cover - AutoEIF absent: plain printing
        printer_fast_path = contextlib.nullcontext
    with printer_fast_path():
        chars = len(str(e))
    return {"ops": ops, "nodes": nodes, "chars": chars}


@dataclass
class PassMeasurement:
    name: str
    seconds: float
    size: Dict[str, int]
    ok: bool = True
    error: str = ""
    #: Reduction in ``ops`` relative to the previous pass. Negative means the
    #: pass *grew* the expression, which is normal for differentiation and a
    #: warning sign anywhere else.
    ops_delta: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pass": self.name, "seconds": round(self.seconds, 4),
            "ok": self.ok, "error": self.error,
            "ops_delta": self.ops_delta, **self.size,
        }


@dataclass
class PipelineProfile:
    available: bool
    reason: str = ""
    passes: List[PassMeasurement] = field(default_factory=list)
    total_seconds: float = 0.0

    @property
    def biggest_reduction(self) -> Optional[str]:
        """Which pass shrank the expression most."""
        best, best_name = 0, None
        for p in self.passes:
            if p.ops_delta and p.ops_delta > best:
                best, best_name = p.ops_delta, p.name
        return best_name

    @property
    def peak_ops(self) -> int:
        vals = [p.size.get("ops", -1) for p in self.passes if p.ok]
        return max(vals) if vals else -1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "reason": self.reason,
            "total_seconds": round(self.total_seconds, 4),
            "peak_ops": self.peak_ops,
            "biggest_reduction_pass": self.biggest_reduction,
            "passes": [p.to_dict() for p in self.passes],
        }


def profile_dsl_estimand(estimand: Any, nuisances=None, identities=None) -> PipelineProfile:
    """Size profile for an explicit DSL ``Estimand`` run through the six passes.

    Returns an *unavailable* profile — with the reason — for estimand kinds that
    take a different route (implicit / efficient-score / MDP), rather than
    forcing them through passes that were never meant to see them.
    """
    from autoeif import EfficientScoreEstimand, ImplicitEstimand
    from autoeif._pipeline.compiler import lower
    from autoeif._pipeline.engine import gateaux_diff
    from autoeif._pipeline.refolder import refold
    from autoeif._pipeline.sifter import sift
    from autoeif.identities import ModelIdentity, apply_identities
    from autoeif.identities.expectation_recognition import recognise_expectations

    if isinstance(estimand, (ImplicitEstimand, EfficientScoreEstimand)):
        kind = type(estimand).__name__
        return PipelineProfile(
            available=False,
            reason=f"{kind} does not take the six-pass route (it detours through "
                   f"the implicit-function / tangent-projection driver), so a "
                   f"per-pass profile would not describe what actually ran",
        )

    expr = getattr(estimand, "expr", None)
    if expr is None:
        return PipelineProfile(available=False,
                               reason="estimand exposes no .expr to profile")

    nuis = list(nuisances or [])
    idents = list(identities or [])
    profile = PipelineProfile(available=True)
    t_total = time.perf_counter()
    current: Any = expr
    prev_ops: Optional[int] = None

    def step(name: str, fn) -> bool:
        nonlocal current, prev_ops
        t0 = time.perf_counter()
        try:
            current = fn(current)
            ok, err = True, ""
        except Exception as exc:  # measurement must never mask a real run
            ok, err = False, f"{type(exc).__name__}: {exc}"
        dt = time.perf_counter() - t0
        size = expression_size(current)
        delta = None if prev_ops is None or size["ops"] < 0 else prev_ops - size["ops"]
        profile.passes.append(PassMeasurement(name, dt, size, ok, err, delta))
        if size["ops"] >= 0:
            prev_ops = size["ops"]
        return ok

    profile.passes.append(
        PassMeasurement("input", 0.0, expression_size(expr), True, "", None)
    )
    prev_ops = profile.passes[-1].size["ops"]

    for name, fn in (
        ("lower", lower),
        ("gateaux_diff", gateaux_diff),
        ("sift", sift),
        ("refold", lambda e: refold(e, nuis)),
        ("expectation_recognition", recognise_expectations),
    ):
        if not step(name, fn):
            break
    else:
        auto = ModelIdentity.custom(
            fn=recognise_expectations,
            description="auto-recognise ∫g·f as Expectation atoms",
        )
        step("identity_fixed_point", lambda e: apply_identities(e, idents + [auto]))

    profile.total_seconds = time.perf_counter() - t_total
    return profile
