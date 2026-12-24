"""Symbolic equivalence in a case's canonical alphabet, with an identity log.

``equivalent(candidate, reference, case)`` decides whether two canonical
expressions agree as functions on the model's support:

1. Both sides are rewritten to normal form by the case's *allowed identities*
   (each a documented rewrite valid under the stated model, e.g.
   ``pi0_X -> 1 - pi1_X`` or ``sigma2 -> m2 - mu**2``). Every identity that
   changed the candidate is logged.
2. If the case declares *support cells* (discrete observed coordinates such as
   a binary treatment), the difference is checked in every cell separately: a
   function of a {0,1}-valued A is zero iff it is zero at A = 0 and at A = 1.
   This is exact and needs no polynomial-reduction trick.
3. In each cell, ``d = cand - ref`` is first evaluated at random rational
   points (a nonzero value is a rigorous proof of non-identity); if it
   vanishes at all probes, ``sympy.simplify(d) == 0`` is required as proof of
   identity. Numerical probing alone never establishes equivalence.

``match_controls`` reports whether a non-equivalent candidate equals a named
wrong-answer control (or differs from the reference by exactly +-psi, the
generic centring error).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

__all__ = ["EquivalenceResult", "normal_form", "equivalent", "match_controls", "is_zero"]


@dataclass
class EquivalenceResult:
    equivalent: bool
    identity_log: List[str] = field(default_factory=list)
    detail: str = ""
    method: str = ""


def normal_form(expr: sp.Expr, identities, log: Optional[List[str]] = None, max_rounds: int = 6) -> sp.Expr:
    """Apply the identities' rewrites to a fixpoint (bounded); log those that fire."""
    e = sp.sympify(expr)
    for _ in range(max_rounds):
        changed = False
        for ident in identities:
            new = e.xreplace(ident.rewrite) if ident.rewrite else e
            if ident.function is not None:
                new = ident.function(new)
            if new != e:
                if log is not None and ident.name not in log:
                    log.append(ident.name)
                e = new
                changed = True
        if not changed:
            break
    return e


def _probe_values(syms, rng):
    return {s: sp.Rational(rng.randint(2, 37), rng.randint(41, 97)) for s in syms}


def is_zero(d: sp.Expr, n_probe: int = 4, seed: int = 7) -> Tuple[bool, str]:
    """Exact zero test: random rational probes refute; simplify confirms."""
    d = sp.sympify(d)
    if d == 0:
        return True, "trivial"
    syms = sorted(d.free_symbols, key=lambda s: s.name)
    rng = random.Random(seed)
    for _ in range(n_probe):
        vals = _probe_values(syms, rng)
        try:
            v = d.xreplace(vals)
            if v.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
                continue
            if v.is_Rational:
                if v != 0:
                    return False, "refuted at rational probe (exact)"
                continue
            vf = sp.N(v, 50)
            if vf.is_number and vf.is_finite and abs(vf) > sp.Float("1e-30", 50):
                return False, "refuted at rational probe (50-digit evaluation)"
        except Exception:  # noqa: BLE001
            continue
    for attempt in (sp.cancel, sp.together, sp.simplify):
        try:
            if attempt(sp.expand(d)) == 0:
                return True, f"proved by {attempt.__name__}"
        except Exception:  # noqa: BLE001
            pass
    return False, "probes vanish but simplify could not prove zero (UNDECIDED)"


def _cells(case) -> List[Dict[sp.Symbol, sp.Expr]]:
    return case.cells() if hasattr(case, "cells") else [{}]


def equivalent(cand: sp.Expr, ref: sp.Expr, case) -> EquivalenceResult:
    log: List[str] = []
    c = normal_form(cand, case.identities, log)
    r = normal_form(ref, case.identities)
    cells = _cells(case)
    details = []
    undecided = False
    for cell in cells:
        dc = sp.sympify(c).xreplace(cell)
        dr = sp.sympify(r).xreplace(cell)
        # identities may need a second pass after the cell substitution
        dc = normal_form(dc, case.identities, log)
        dr = normal_form(dr, case.identities)
        ok, how = is_zero(dc - dr)
        if not ok:
            if "UNDECIDED" in how:
                undecided = True
                details.append(f"cell {cell}: {how}")
                continue
            return EquivalenceResult(False, log, f"cell {cell}: {how}", "probe")
        details.append(f"cell {cell}: {how}")
    if undecided:
        return EquivalenceResult(False, log, "; ".join(details), "undecided")
    if len(cells) > 1:
        log.append(f"support_cells({len(cells)})")
    return EquivalenceResult(True, log, "; ".join(details), "simplify")


def match_controls(cand: sp.Expr, case) -> List[Tuple[str, str, str]]:
    """Named controls the candidate equals: [(name, kind, description)]."""
    hits = []
    for ctrl in case.controls:
        if ctrl.expr is None:
            continue
        if equivalent(cand, ctrl.expr, case).equivalent:
            hits.append((ctrl.name, ctrl.kind, ctrl.description))
    if case.reference is not None:
        for psi in case.target_symbols:
            for sign, label in ((1, "+psi"), (-1, "-psi")):
                if any(h[1] == "CENTERING_ERROR" for h in hits):
                    break
                if equivalent(cand, case.reference + sign * psi, case).equivalent:
                    hits.append((f"centering_error({label})", "CENTERING_ERROR",
                                 f"candidate = reference {label}: wrong centring"))
    return hits
