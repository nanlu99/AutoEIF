"""Numeric check of a candidate against the independent finite-law oracle of a reference (no kernel, no model)."""
from __future__ import annotations

import math
from typing import Dict, Optional

import sympy as sp

from .refs._base import CaseRef

__all__ = ["numeric_check"]


def numeric_check(expr: sp.Expr, case: CaseRef, max_laws: int = 3) -> Optional[Dict]:
    """Evaluate a canonical candidate against the independent numeric EIF."""
    oracle = case.oracle
    if oracle is None:
        return None
    worst = 0.0
    refutation = None
    fn = sp.lambdify(sorted(expr.free_symbols, key=lambda s: s.name), expr, "math")
    syms = sorted(expr.free_symbols, key=lambda s: s.name)
    laws = oracle.make_laws()[:max_laws]
    for li, law in enumerate(laws):
        eif = oracle.eif(law)
        for pt, val in eif.items():
            o = law.as_dict(pt)
            atoms = oracle.atoms(law, o)
            consts = {k.name: float(v) for k, v in case.constants().items()}
            vals = []
            for s in syms:
                if s.name in atoms:
                    vals.append(float(atoms[s.name]))
                elif s.name in consts:
                    vals.append(consts[s.name])
                else:
                    return {"type": "NUMERIC_NOT_EVALUABLE", "missing_atom": s.name}
            try:
                cv = float(fn(*vals))
            except (ZeroDivisionError, ValueError, OverflowError):
                return {"type": "NUMERIC_NOT_EVALUABLE", "detail": "candidate undefined on oracle law"}
            err = abs(cv - val)
            if not math.isfinite(cv):
                err = math.inf
            if err > worst:
                worst = err
            if err > max(oracle.tol, 1e-6 * (1 + abs(val))) and refutation is None:
                refutation = {"law_index": li, "law": {"coords": list(law.coords),
                                                       "pmf": {str(k): v for k, v in law.pmf.items()}},
                              "point": {k: v for k, v in o.items()}, "candidate": cv, "eif": val}
    if refutation is not None:
        return {"type": "NUMERIC_REFUTATION_IN_MODEL" if oracle.in_model else "NUMERIC_DISAGREEMENT_OUT_OF_MODEL",
                "in_model": oracle.in_model, "oracle_note": oracle.note, "max_abs_error": worst,
                "witness": refutation}
    return {"type": "NUMERIC_AGREEMENT", "in_model": oracle.in_model, "oracle_note": oracle.note,
            "laws": len(laws), "max_abs_error": worst}
