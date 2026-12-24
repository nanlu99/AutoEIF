"""Lean generation for the SMOOTH scalar estimating-equation subclass.

``U(t, O) = Σ_k c_k · t^{p_k} · m_k(O)`` where every ``m_k`` is a monomial in
the observation times FIXED threshold indicators (no threshold moves with
``t``). Then ``t ↦ E_P[U(t, O)] = Σ_k c_k t^{p_k} E_P[m_k]`` is a polynomial
whose slope at ``θ`` is ``E_P[∂_t U(θ, O)]``.

What the generated Lean proves, from the declared score and the integrability
of each ``m_k`` (stated hypotheses):

* ``∫ U(t) = Σ c_k t^{p_k} ∫ m_k`` and ``∫ ∂_tU(t) = Σ c_k p_k t^{p_k−1} ∫ m_k``
  (linearity: `integral_add`, `integral_const_mul`, `integral_const`);
* that polynomial has derivative ``∫ ∂_tU(θ)`` at ``θ`` (`hasDerivAt_pow`), so
  the hypothesis ``hA`` -- the slope is ``A`` -- forces ``A = ∫ ∂_tU(θ)`` by
  uniqueness of derivatives;
* every expectation in the candidate is a constant multiple ``κ`` of
  ``∫ ∂_tU(θ)`` (pointwise identity under the integral; ``κ`` is proposed by
  SymPy and checked by Lean);
* hence the candidate IS ``−U(θ,·)/A``.

Nothing equates the candidate's denominator with ``A`` by hypothesis, so a
wrong denominator does not compile. The implicit-function step itself is not
proved.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional

import sympy as sp

from ..bounded_symbolic import ops, run_bounded
from ..ir import Add, Const, Expectation, IRNode, Mul, Obs, Pow, Step, StrictStep, to_sympy
from ..spec import ProblemSpec
from .lean_codegen import _rat, lean_expr


@dataclass(frozen=True)
class SmoothTerm:
    coeff: Fraction
    power: int
    kernel: Optional[IRNode]          # None: the constant function 1


def _indicator_ir(coord: str, op: str, b: Fraction) -> IRNode:
    if op in ("<=", "<"):
        arg: IRNode = Add((Mul((Const(Fraction(-1)), Obs(coord))), Const(b)))
    else:
        arg = Add((Obs(coord), Const(-b)))
    return Step(arg) if op in ("<=", ">=") else StrictStep(arg)


def smooth_terms(spec: ProblemSpec) -> Optional[List[SmoothTerm]]:
    """The score as ``Σ c_k t^{p_k} m_k`` if no threshold moves with ``t``."""
    if spec.estimand.kind != "estimating_equation" or not spec.model.tangent_is_full:
        return None
    out = []
    for coeff, power, mono, inds in spec.estimand.params["score"]:
        factors: List[IRNode] = []
        for coord, e in mono:
            factors.append(Obs(coord) if e == 1 else Pow(Obs(coord), e))
        for coord, op, (a, b) in inds:
            if a != 0:
                return None
            factors.append(_indicator_ir(coord, op, b))
        kernel = (None if not factors else factors[0] if len(factors) == 1
                  else Mul(tuple(factors)))
        out.append(SmoothTerm(Fraction(coeff), int(power), kernel))
    if not any(t.power >= 1 for t in out):
        return None
    return out


def dterms(terms: List[SmoothTerm]) -> List[SmoothTerm]:
    """``∂_t U`` as terms: ``c·p · t^{p−1} · m``."""
    return [SmoothTerm(t.coeff * t.power, t.power - 1, t.kernel)
            for t in terms if t.power >= 1]


def coordinates(terms: List[SmoothTerm], candidate: IRNode) -> List[str]:
    names = set()

    def walk(n):
        if isinstance(n, Obs):
            names.add(n.name)
        for c in n.children():
            walk(c)

    for t in terms:
        if t.kernel is not None:
            walk(t.kernel)
    walk(candidate)
    return sorted(names)


def kernels(terms: List[SmoothTerm]) -> List[IRNode]:
    seen, out = set(), []
    for t in terms:
        if t.kernel is not None and t.kernel.serialize() not in seen:
            seen.add(t.kernel.serialize())
            out.append(t.kernel)
    return out


def _tpow(tvar: str, p: int) -> List[str]:
    return [] if p == 0 else [tvar] if p == 1 else [f"{tvar} ^ {p}"]


def term(t: SmoothTerm, tvar: str, *, integrated: bool, omega: str = "ω") -> str:
    """One summand: ``c * t^p * m(ω)`` (pointwise) or ``c * t^p * ∫ m`` (integrated).

    Minimal form on purpose -- no ``t ^ 0``, no ``* 1`` -- so the same text
    appears in every lemma and every goal, and the non-zero hypothesis on the
    slope matches the goal's denominator syntactically.
    """
    fs = [_rat(t.coeff)] + _tpow(tvar, t.power)
    if t.kernel is not None:
        k = lean_expr(t.kernel, omega=omega)
        fs.append(f"(∫ {omega}, {k} ∂P)" if integrated else k)
    return "(" + " * ".join(fs) + ")"


def body(terms: List[SmoothTerm], tvar: str) -> str:
    return " + ".join(term(t, tvar, integrated=False) for t in terms)


def poly(terms: List[SmoothTerm], tvar: str) -> str:
    return " + ".join(term(t, tvar, integrated=True) for t in terms)


def hyp_binders(terms: List[SmoothTerm]) -> str:
    return "".join(f" (hk{i} : Integrable (fun ω => {lean_expr(k)}) P)"
                   for i, k in enumerate(kernels(terms)))


def kernel_index(terms: List[SmoothTerm]) -> dict:
    return {k.serialize(): i for i, k in enumerate(kernels(terms))}


def hyp_args(terms: List[SmoothTerm]) -> str:
    return "".join(f" hk{i}" for i in range(len(kernels(terms))))


def linearity_proof(terms: List[SmoothTerm], tvar: str, def_name: str,
                    idx: dict) -> str:
    """Tactic proof of ``∫ (T₁ + … + Tₙ) = Σ`` for the summands of ``terms``.

    ``idx`` maps each kernel to its hypothesis number in the FULL score's
    numbering (`hk0`, `hk1`, …), which `dscoreU`'s subset must share.
    """
    lines = [f"  simp only [{def_name}]"]
    strs = [term(t, tvar, integrated=False) for t in terms]
    for j, t in enumerate(terms):
        just = ("integrable_const _" if t.kernel is None
                else f"hk{idx[t.kernel.serialize()]}.const_mul _")
        lines.append(f"  have hs{j} : Integrable (fun ω => {strs[j]}) P := {just}")
    for j in range(1, len(terms) - 1):
        prev = "hs0" if j == 1 else f"hp{j - 1}"
        lines.append(f"  have hp{j} : Integrable (fun ω => {' + '.join(strs[: j + 1])}) P"
                     f" := {prev}.add hs{j}")
    rw = []
    for j in range(len(terms) - 1, 0, -1):
        left = "hs0" if j == 1 else f"hp{j - 1}"
        rw.append(f"integral_add {left} hs{j}")
    if rw:
        lines.append("  rw [" + ", ".join(rw) + "]")
    lines.append("  try simp only [integral_const_mul]")
    lines.append("  try simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]")
    lines.append("  try ring")
    return "\n".join(lines)


def derivative_chain(terms: List[SmoothTerm], th: str) -> str:
    """A `HasDerivAt` term for ``t ↦ Σ c t^p ∫m`` at ``θ``, built term by term."""
    parts = []
    for t in terms:
        moment = None if t.kernel is None else term(
            SmoothTerm(Fraction(1), 0, t.kernel), th, integrated=True)
        if t.power == 0:
            parts.append(f"(hasDerivAt_const {th} {term(t, th, integrated=True)})")
            continue
        base = f"((hasDerivAt_pow {t.power} {th}).const_mul {_rat(t.coeff)})"
        parts.append(base if moment is None else f"({base}.mul_const {moment})")
    out = parts[0]
    for p in parts[1:]:
        out = f"({out}.add {p})"
    return out


def dscore_ir(terms: List[SmoothTerm], theta: IRNode) -> IRNode:
    parts = []
    for t in dterms(terms):
        fs: List[IRNode] = [Const(t.coeff)]
        if t.power >= 1:
            fs.append(theta if t.power == 1 else Pow(theta, t.power))
        if t.kernel is not None:
            fs.append(t.kernel)
        parts.append(fs[0] if len(fs) == 1 else Mul(tuple(fs)))
    return parts[0] if len(parts) == 1 else Add(tuple(parts))


def expectation_nodes(candidate: IRNode) -> List[Expectation]:
    seen, out = set(), []

    def walk(n):
        if isinstance(n, Expectation) and n.serialize() not in seen:
            seen.add(n.serialize())
            out.append(n)
        for c in n.children():
            walk(c)

    walk(candidate)
    return out


def kappa(node: Expectation, terms: List[SmoothTerm], theta: IRNode) -> Optional[Fraction]:
    """``κ`` with ``body = κ · ∂_tU(θ)`` pointwise, or None. Lean re-checks it."""
    try:
        body, dscore = to_sympy(node.body), to_sympy(dscore_ir(terms, theta))
        # `simplify` has no time limit: the quotient is taken under the
        # bounded-symbolic time/size limit (`bounded_symbolic.run_bounded`); a candidate that exhausts it gets no kappa, so the route
        # does not apply (the ordinary "no proof route" refusal; `applies` must not raise).
        found = run_bounded(
            lambda: _rational_quotient(body, dscore), size=ops((body, dscore)),
            what="estimating-equation kappa", timeout_code="EE_KAPPA_COMPARISON_TIMEOUT",
            size_code="EE_KAPPA_COMPARISON_TOO_LARGE")
    except Exception:  # includes SymbolicBoundExceeded
        return None
    return Fraction(found[0], found[1]) if found is not None else None


def _rational_quotient(body: sp.Expr, dscore: sp.Expr) -> Optional[tuple]:
    r = sp.simplify(sp.together(body / dscore))
    if r.is_Rational and r != 0:
        return (int(r.p), int(r.q))
    return None


def split_close(final: str) -> str:
    """Close a pointwise goal that may contain fixed-threshold branches."""
    return ("  first\n"
            f"    | (split_ifs <;> first | (exfalso; linarith) | {final})\n"
            f"    | {final}")


def conversion_close() -> str:
    # `HasDerivAt.add` states its function as a SUM of functions (`f + g`), so
    # the function goal needs `Pi.add_apply` before `ring1` can see the terms.
    return ("first | rfl | (funext t; simp only [Pi.add_apply]; ring1)"
            " | (funext t; ring1) | ring1 | (norm_num <;> ring1)"
            " | (simp <;> ring1) | (push_cast <;> ring1)")


__all__ = [
    "SmoothTerm", "smooth_terms", "dterms", "coordinates", "kernels", "term",
    "body", "poly", "hyp_binders", "hyp_args", "kernel_index", "linearity_proof",
    "derivative_chain", "dscore_ir", "expectation_nodes", "kappa",
    "split_close", "conversion_close",
]
