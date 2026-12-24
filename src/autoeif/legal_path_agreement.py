"""Legal-path agreement for a derivative obtained on a point-mass path.

The engine differentiates by point-mass contamination. For a target that
integrates against a FIXED measure over a CONTINUOUS coordinate (a reference
population's density p_0(x) dx, say), a point mass at a continuous point is not
a legal path in the model of absolutely continuous laws; `derive` records this
as a `fixed_measure_provenance` JUSTIFICATION_GAP, and `path_semantics` refuses
to transfer the point-mass derivative on its own.

This module closes that gap without a Lean proof and without trusting the point
mass: it recomputes the derivative of the SAME lowered source along legal
affine density paths f_t = f(1 + t s) (bounded, mean-zero s), with the
compositional engine (`compositional_path.legal_path_representer`: affine jet
of every density slot, no point-mass sifting, no refolding), and checks that
the two representers agree:

    simplify(expand(legal - point_mass)) is zero, or free of observation
    coordinates (a P-constant, invisible on mean-zero directions).

That check is a symbolic (SymPy) step, not checked by Lean (see
``docs/trust-model.md``, "Symbolic layer"): it is recorded, never reported as Lean-proved, and fails closed --
an unsupported source or a non-constant difference leaves the gap open, and the
retained-derivative binding is then refused.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Tuple

import sympy as sp

__all__ = ["LegalPathAgreement", "check", "requires_legal_path"]

METHOD = ("compositional_path.legal_path_representer on the lowered source (affine density "
          "jets, no point-mass sifting) vs derive(refold=False); simplify(expand(legal - "
          "point_mass)) zero or free of observation coordinates")


@dataclass(frozen=True)
class LegalPathAgreement:
    """Whether the point-mass derivative equals the legal-path derivative."""

    status: str  # AGREES | NOT_SHOWN | UNSUPPORTED
    reason: str = ""
    difference: str = ""
    method: str = METHOD
    conditions: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def agrees(self) -> bool:
        return self.status == "AGREES"

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "agrees": self.agrees, "reason": self.reason,
                "difference": self.difference, "method": self.method,
                "trusted_symbolic_step": True, "lean_proved": False,
                "conditions": list(self.conditions)}


def requires_legal_path(conditions: Iterable[Any]) -> bool:
    """True iff the derivation recorded a fixed-measure justification gap."""
    from ._pipeline.engine import JUSTIFICATION_GAP

    return any(getattr(c, "origin", "") == "fixed_measure_provenance"
               and getattr(c, "kind", "") == JUSTIFICATION_GAP for c in conditions or ())


def check(estimand: Any, nuisances: Optional[Iterable[Any]] = None, *,
          model_kind: str = "nonparametric", max_ops: int = 20000) -> LegalPathAgreement:
    """Recompute ``estimand``'s derivative on legal paths and compare. Fails closed."""
    if model_kind != "nonparametric":
        return LegalPathAgreement(
            "UNSUPPORTED", f"legal-path agreement uses ambient dominated paths; the declared "
            f"model {model_kind!r} restricts the tangent set, which this check does not cover")
    expr = getattr(estimand, "expr", None)
    if expr is None:
        return LegalPathAgreement("UNSUPPORTED", "only explicit Estimand targets are supported")
    try:
        return _check(estimand, expr, nuisances, max_ops)
    except Exception as exc:  # never crash the run: an unchecked gap stays open
        return LegalPathAgreement("UNSUPPORTED", f"legal-path check failed: {type(exc).__name__}: {exc}"[:600])


def _check(estimand: Any, expr: Any, nuisances: Optional[Iterable[Any]], max_ops: int) -> LegalPathAgreement:
    import autoeif

    from ._pipeline.compiler import lower
    from .compositional_path import CompositionalPathUnsupported, legal_path_action
    from .density_binding import raw_binding_scope, raw_context
    from .symbols import all_rvs

    try:
        with raw_binding_scope():
            lowered = lower(expr)
            legal, obligations = legal_path_action(lowered, context=raw_context())
    except CompositionalPathUnsupported as exc:
        return LegalPathAgreement("UNSUPPORTED", f"legal-path derivative unavailable: {exc}")
    point = autoeif.derive(estimand, nuisances=list(nuisances or ()) or None, refold=False).raw
    expanded = sp.expand(legal - point)
    if sp.count_ops(expanded) > max_ops:
        return LegalPathAgreement("UNSUPPORTED", "difference too large to simplify within bounds")
    difference = expanded if expanded == 0 else sp.simplify(expanded)
    coordinate_names = {v.name for v in all_rvs()}
    observed = sorted(s.name for s in difference.free_symbols
                      if getattr(s, "name", "").endswith("_star")
                      or getattr(s, "name", "") in coordinate_names)
    conditions = (
        "legal paths: f_t = f*(1+t*s), E_P[s]=0, |s|<=M, |t|<1/(2M) in the nonparametric "
        "model of dominated laws (ambient paths; not a restricted-model or all-QMD claim)",
        "the fixed averaging law is absolutely continuous w.r.t. the current conditioning "
        "marginal, with a specified conditional version",
        "differentiation under the integrals and the Fubini steps are valid with integrable "
        "local envelopes; denominators are positive on the averaging domain; the "
        "representer has a finite second moment under P",
        "the retained derivative is the refolded form (nuisance/definitional "
        "substitution, a symbolic step not checked by Lean) of the point-mass "
        "derivative compared here",
        *(f"engine obligation: {o}" for o in obligations),
    )
    if observed:
        return LegalPathAgreement(
            "NOT_SHOWN", "the legal-path and point-mass representers differ by a term that "
            f"depends on {observed}", difference=str(difference)[:2000], conditions=conditions)
    return LegalPathAgreement(
        "AGREES", "the point-mass derivative equals the derivative along legal affine "
        "density paths" + ("" if difference == 0 else " up to a P-constant"),
        difference=str(difference)[:2000], conditions=conditions)
