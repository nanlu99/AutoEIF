"""Normalisation that teaches the symbolic layer that ``E`` is linear.

`Expectation` is an opaque SymPy ``Function``, so `simplify` cannot see that

    E[Y² − 2·E[Y]·Y + E[Y]²]   and   E[Y²] − 2·E[Y]² + E[Y]²

are the same number. That bites in two places, and they are the same problem:

* **comparing candidates** — two algebraically identical estimands
  (`Var(Y) = E[(Y−E[Y])²]` versus `E[Y²] − E[Y]²`) produce candidates SymPy
  cannot prove equal;
* **certifying covariance** — the derivation distributes the centring term over
  several expectation atoms, and relating that to `∫h` needs the same linearity.

This module supplies the Python half: a normal form in which every expectation
has been pushed through sums and scalar factors. The Lean half is
`autoeif.formal.integral_linearity`, which emits the same distribution as a
*generated and kernel-checked* theorem carrying explicit per-summand
integrability hypotheses. The two halves are separate: this one is
a heuristic comparison aid, that one is a proof.

Use this for *comparison and diagnosis only*. It must never be used to rewrite
a candidate that is about to be certified: the certificate must quote what
AutoEIF actually derived.
"""
from __future__ import annotations

import sympy as sp

from .symbols import all_rvs

__all__ = ["linearize_expectations", "equivalent_candidates"]


def _expectation_cls():
    """The name of the `Expectation` Function class used by the refolder."""
    return "Expectation"


def _is_scalar_wrt_rvs(expr: sp.Expr) -> bool:
    """True when ``expr`` contains no *free* model random variable.

    A subtlety that matters: ``E[Y]`` is a NUMBER, but SymPy reports ``Y`` among
    its free symbols because ``Expectation`` is an ordinary Function
    application. Treating that as "contains an RV" would block every nested
    expectation from being pulled out of an outer one — which is exactly the
    case that arises for `Var`. So expectation atoms are masked first: inside
    ``E[·]`` the RV is bound, not free.
    """
    name = _expectation_cls()
    masked = expr
    subs = {}
    for node in expr.atoms(sp.Function):
        if type(node).__name__ == name:
            subs[node] = sp.Dummy("Eatom")
    if subs:
        masked = expr.xreplace(subs)
    return not (masked.free_symbols & set(all_rvs()))


def linearize_expectations(expr: sp.Expr, max_passes: int = 8) -> sp.Expr:
    """Push every ``Expectation`` through sums and scalar factors.

    Applies, to a fixed point:

        E[a + b]  → E[a] + E[b]
        E[c · a]  → c · E[a]        when c contains no model RV
        E[c]      → c               when c contains no model RV
    """
    name = _expectation_cls()

    def rewrite(e: sp.Expr) -> sp.Expr:
        if not isinstance(e, sp.Basic) or not e.args:
            return e
        e = e.func(*[rewrite(a) for a in e.args])
        if isinstance(e, sp.Function) and type(e).__name__ == name and len(e.args) == 1:
            body = sp.expand(e.args[0])
            cls = type(e)
            if _is_scalar_wrt_rvs(body):
                return body
            if isinstance(body, sp.Add):
                return sp.Add(*[rewrite(cls(t)) for t in body.args])
            if isinstance(body, sp.Mul):
                scal = [f for f in body.args if _is_scalar_wrt_rvs(f)]
                rest = [f for f in body.args if not _is_scalar_wrt_rvs(f)]
                if scal and rest:
                    return sp.Mul(*scal) * rewrite(cls(sp.Mul(*rest)))
        return e

    prev = None
    cur = expr
    for _ in range(max_passes):
        if cur == prev:
            break
        prev, cur = cur, sp.expand(rewrite(cur))
    return cur


def equivalent_candidates(a: sp.Expr, b: sp.Expr) -> bool:
    """Whether two candidates are equal as functionals of ``P``.

    Both sides are linearised first so that expectation atoms line up, then
    compared symbolically. Returns ``False`` when SymPy cannot decide — this is
    a comparison aid, never evidence of correctness.
    """
    diff = sp.expand(linearize_expectations(a) - linearize_expectations(b))
    return sp.simplify(diff) == 0
