"""Exact rational linear programming for the identification adjudicator.

A small dense two-phase primal simplex over :class:`fractions.Fraction` with
Bland's anti-cycling rule. It exists so that an identification decision and a
witness vertex are computed in exact arithmetic: no float, no tolerance, no
external solver. The problems it serves are tiny (two laws over a declared
finite full-data support), so clarity is preferred over speed; a pivot budget
turns an unexpectedly large problem into :class:`LPResourceLimit`, which the
adjudicator reports as "not decided", never as a verdict.

Every returned optimum is a basic feasible solution, i.e. a rational vertex of
the feasible polyhedron.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

__all__ = ["OPTIMAL", "INFEASIBLE", "UNBOUNDED", "LPResult", "LPResourceLimit", "maximize"]

OPTIMAL = "OPTIMAL"
INFEASIBLE = "INFEASIBLE"
UNBOUNDED = "UNBOUNDED"

Row = Tuple[Sequence[Fraction], Fraction]


class LPResourceLimit(ValueError):
    """The pivot budget was exhausted; nothing was decided."""


@dataclass(frozen=True)
class LPResult:
    status: str
    x: Tuple[Fraction, ...] = ()
    value: Optional[Fraction] = None


def _pivot(tableau: List[List[Fraction]], row: int, col: int) -> None:
    pivot_row = tableau[row]
    p = pivot_row[col]
    if p != 1:
        tableau[row] = pivot_row = [v / p for v in pivot_row]
    for k, other in enumerate(tableau):
        if k == row:
            continue
        factor = other[col]
        if factor:
            tableau[k] = [a - factor * b if b else a for a, b in zip(other, pivot_row)]


def _simplex(tableau: List[List[Fraction]], basis: List[int], cost: Sequence[Fraction],
             columns: int, budget: List[int]) -> str:
    """Maximise ``cost . x`` from the current basis; Bland's rule throughout."""
    while True:
        in_basis = set(basis)
        entering = -1
        for j in range(columns):
            if j in in_basis:
                continue
            reduced = cost[j] - sum((cost[b] * tableau[i][j] for i, b in enumerate(basis)
                                     if cost[b] and tableau[i][j]), Fraction(0))
            if reduced > 0:
                entering = j
                break
        if entering < 0:
            return OPTIMAL
        leaving = -1
        best: Optional[Fraction] = None
        for i, row in enumerate(tableau):
            a = row[entering]
            if a > 0:
                ratio = row[-1] / a
                if (best is None or ratio < best
                        or (ratio == best and basis[i] < basis[leaving])):
                    best, leaving = ratio, i
        if leaving < 0:
            return UNBOUNDED
        budget[0] -= 1
        if budget[0] < 0:
            raise LPResourceLimit("exact simplex pivot budget exhausted")
        _pivot(tableau, leaving, entering)
        basis[leaving] = entering


def maximize(objective: Sequence[Fraction], *, eq: Sequence[Row] = (),
             le: Sequence[Row] = (), max_pivots: int = 20_000) -> LPResult:
    """Maximise ``objective . x`` subject to ``a . x == b`` for ``(a, b)`` in
    ``eq``, ``a . x <= b`` for ``(a, b)`` in ``le`` and ``x >= 0``.

    Exact. Returns status ``OPTIMAL`` with a vertex ``x`` and its value,
    ``INFEASIBLE`` or ``UNBOUNDED``.
    """
    n = len(objective)
    for a, _ in (*eq, *le):
        if len(a) != n:
            raise ValueError("constraint row length differs from the objective length")
    n_slack = len(le)
    structural = n + n_slack
    rows: List[Tuple[List[Fraction], Fraction]] = []
    for i, (a, b) in enumerate(le):
        coeffs = [Fraction(v) for v in a] + [Fraction(0)] * n_slack
        coeffs[n + i] = Fraction(1)
        rows.append((coeffs, Fraction(b)))
    for a, b in eq:
        rows.append(([Fraction(v) for v in a] + [Fraction(0)] * n_slack, Fraction(b)))
    for k, (coeffs, b) in enumerate(rows):
        if b < 0:
            rows[k] = ([-v for v in coeffs], -b)
    m = len(rows)
    tableau = [coeffs + [Fraction(1) if r == i else Fraction(0) for r in range(m)] + [b]
               for i, (coeffs, b) in enumerate(rows)]
    basis = [structural + i for i in range(m)]
    budget = [max_pivots]
    phase_one = [Fraction(0)] * structural + [Fraction(-1)] * m
    _simplex(tableau, basis, phase_one, structural + m, budget)
    infeasibility = sum((tableau[i][-1] for i, b in enumerate(basis) if b >= structural),
                        Fraction(0))
    if infeasibility > 0:
        return LPResult(INFEASIBLE)
    # Drive the remaining (zero-level) artificial variables out of the basis;
    # a row with no structural entry is redundant and is dropped.
    keep: List[int] = []
    for i in range(len(tableau)):
        if basis[i] < structural:
            keep.append(i)
            continue
        col = next((j for j in range(structural) if tableau[i][j] != 0), -1)
        if col >= 0:
            _pivot(tableau, i, col)
            basis[i] = col
            keep.append(i)
    tableau = [tableau[i][:structural] + [tableau[i][-1]] for i in keep]
    basis = [basis[i] for i in keep]
    phase_two = [Fraction(v) for v in objective] + [Fraction(0)] * n_slack
    status = _simplex(tableau, basis, phase_two, structural, budget)
    if status != OPTIMAL:
        return LPResult(status)
    values = [Fraction(0)] * structural
    for i, column in enumerate(basis):
        values[column] = tableau[i][-1]
    x = tuple(values[:n])
    value = sum((Fraction(c) * v for c, v in zip(objective, x)), Fraction(0))
    return LPResult(OPTIMAL, x, value)
