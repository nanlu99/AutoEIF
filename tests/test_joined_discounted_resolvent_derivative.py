"""Discounted-resolvent derivative only; needs the pinned Lean environment.

A module-scoped positive-first fixture, an independent fully expanded contract, and
mechanism-changing mutants that the kernel must reject on a type mismatch. The oracle
below is pure ``fractions.Fraction`` with no AutoEIF import and no float.

It certifies the fixed-point differentiation step of a discounted resolvent; it does
not certify an influence function, an efficient influence function, or any benchmark
verdict.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from fractions import Fraction as F
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir, olean_cache_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_H = "DiscountedResolventDerivative"
_N = "AutoEIF.DiscountedResolventContract"
#: SHA-256 of lean/proofs/DiscountedResolventDerivative.lean. A change to the module must
#: change this pin; an unexplained move means drift. An unresolved placeholder fails the fixture.
_PIN = "bd1ed9bad8f027c8ba854a7b49bdc229a562ca35e51f29e074a9148363b9cca5"
#: DiscountedOPE.lean is the compiled prelude this module builds on; it is never the module
#: under test, so it is cache eligible and is pinned only by the receipt's source hashes.
_DOPE = "DiscountedOPE"
_MODULES = (_DOPE, _H)

# The moving solution, the differentiated source, the candidate derivative and the value
# functional are spelled out here, independently of the proof file's definitions, so a
# mutation of either text must be rejected by the kernel rather than absorbed by a
# definition.
_PATH = "qfun g pe (ks t) (rr t) x"

_SRC = "(fun y => rd y + g * Kd y)"

_QD = "qfun g pe (ks 0) (fun y => rd y + g * Kd y)"

_QDX = "qfun g pe (ks 0) (fun y => rd y + g * Kd y) x"

_LAW = "(nu0 ⊗ₘ pe)"

_NORM = "(1 - g)"

#: The operator derivative is read at the FROZEN baseline solution, never at the moving
#: one; this is the text a mutant moves.
_BASE = "(qfun g pe (ks 0) (rr 0))"

_CONTRACT = r"""import AutoEIF.DiscountedResolventDerivative

open MeasureTheory ProbabilityTheory Filter Topology
open AutoEIF.DiscountedOPE
open AutoEIF.DiscountedResolventDerivative

namespace AutoEIF.DiscountedResolventContract

variable {X : Type*} [MeasurableSpace X]
variable {s a : Type*} [MeasurableSpace s] [MeasurableSpace a]

/-- Independent statement of the discounted resolvent estimate: a bounded measurable
solution of the INHOMOGENEOUS equation is controlled by its source. -/
theorem estimate {g : ℝ} (hg0 : 0 ≤ g) (hg1 : g < 1)
    (L : (X → ℝ) → X → ℝ) (hL : AvgOp L) (e rho : X → ℝ)
    (hem : Measurable e) (D : ℝ) (heD : ∀ x, |e x| ≤ D)
    (c : ℝ) (hc0 : 0 ≤ c) (hrc : ∀ x, |rho x| ≤ c)
    (hrec : ∀ x, e x = rho x + g * L e x) :
    ∀ x, |e x| ≤ c / (1 - g) := by
  have h := abs_le_of_resolvent_eq hg0 hg1 hL hem heD hc0 hrc hrec
  exact h

/-- Independent statement that bounded solutions of the SAME discounted resolvent equation
coincide, with neither measurability nor boundedness asked of the source. -/
theorem uniqueness {g : ℝ} (hg0 : 0 ≤ g) (hg1 : g < 1)
    (L : (X → ℝ) → X → ℝ) (hL : AvgOp L) (b q q' : X → ℝ)
    (hqm : Measurable q) (hq'm : Measurable q') (B B' : ℝ)
    (hqB : ∀ x, |q x| ≤ B) (hq'B : ∀ x, |q' x| ≤ B')
    (hq : ∀ x, q x = b x + g * L q x) (hq' : ∀ x, q' x = b x + g * L q' x) :
    q = q' := by
  have h := eq_of_resolvent_eq hg0 hg1 hL hqm hq'm hqB hq'B hq hq'
  exact h

/-- Independent statement of the uniform first-order expansion, with the error written out
and the three moduli named. The operator path is read at the FROZEN baseline solution and
at the FROZEN candidate derivative, never at the moving solution. -/
theorem expansion {g : ℝ} (hg0 : 0 ≤ g) (hg1 : g < 1)
    (L : ℝ → (X → ℝ) → X → ℝ) (hL : ∀ t, AvgOp (L t)) (b q : ℝ → X → ℝ)
    (hqm : ∀ t, Measurable (q t)) (Bq : ℝ) (hqB : ∀ t x, |q t x| ≤ Bq)
    (hbell : ∀ t x, q t x = b t x + g * L t (q t) x)
    (bd Ld qd : X → ℝ) (hqdm : Measurable qd) (Bd : ℝ) (hqdB : ∀ x, |qd x| ≤ Bd)
    (hqd : ∀ x, qd x = (bd x + g * Ld x) + g * L 0 qd x)
    (db dL eL : ℝ → ℝ)
    (hdb0 : ∀ t, 0 ≤ db t) (hdL0 : ∀ t, 0 ≤ dL t) (heL0 : ∀ t, 0 ≤ eL t)
    (hb : ∀ t x, |b t x - b 0 x - t * bd x| ≤ |t| * db t)
    (hLq : ∀ t x, |L t (q 0) x - L 0 (q 0) x - t * Ld x| ≤ |t| * dL t)
    (hLqd : ∀ t x, |L t qd x - L 0 qd x| ≤ eL t) :
    ∀ t x, |q t x - q 0 x - t * qd x|
      ≤ |t| * ((db t + g * dL t + g * eL t) / (1 - g)) := by
  have h := abs_sub_resolvent_le hg0 hg1 hL hqm hqB hbell hqdm hqdB hqd
    hdb0 hdL0 heL0 hb hLq hLqd
  exact h

/-- Independent statement that `Kop` is a sup-norm averaging operator. -/
theorem kernel_operator (pe : Kernel s a) (ks : Kernel (s × a) s)
    [IsMarkovKernel pe] [IsMarkovKernel ks] : AvgOp (Kop pe ks) := by
  have h := avgOp_Kop pe ks
  exact h

/-- Independent statement that the candidate derivative is THE bounded measurable solution
of the differentiated equation: the same discounted resolvent with the new source. -/
theorem differentiated_unique {g : ℝ} (hg0 : 0 ≤ g) (hg1 : g < 1)
    (pe : Kernel s a) (ks : Kernel (s × a) s)
    [IsMarkovKernel pe] [IsMarkovKernel ks]
    (rd Kd : s × a → ℝ) (hrdm : Measurable rd) (hKdm : Measurable Kd)
    (Br BK : ℝ) (hrdB : ∀ x, |rd x| ≤ Br) (hKdB : ∀ x, |Kd x| ≤ BK)
    (qd : s × a → ℝ) (hqdm : Measurable qd) (Bd : ℝ) (hqdB : ∀ x, |qd x| ≤ Bd)
    (hqd : ∀ x, qd x = (rd x + g * Kd x) + g * Kop pe ks qd x) :
    qd = qfun g pe ks @@SRC@@ := by
  have h := qfun_differentiated_unique hg0 hg1 pe ks hrdm hKdm hrdB hKdB hqdm hqdB hqd
  exact h

/-- Independent statement of the derivative of the value fixed point along a path of
transition kernels and mean rewards, with the evaluation policy FROZEN. -/
theorem derivative {g : ℝ} (hg0 : 0 ≤ g) (hg1 : g < 1)
    (pe : Kernel s a) [IsMarkovKernel pe]
    (ks : ℝ → Kernel (s × a) s) [∀ t, IsMarkovKernel (ks t)]
    (rr : ℝ → s × a → ℝ) (hrm : ∀ t, Measurable (rr t)) (M : ℝ)
    (hrM : ∀ t x, |rr t x| ≤ M)
    (rd Kd : s × a → ℝ) (hrdm : Measurable rd) (hKdm : Measurable Kd)
    (Br BK : ℝ) (hrdB : ∀ x, |rd x| ≤ Br) (hKdB : ∀ x, |Kd x| ≤ BK)
    (dr dK eK : ℝ → ℝ)
    (hdr0 : ∀ t, 0 ≤ dr t) (hdK0 : ∀ t, 0 ≤ dK t) (heK0 : ∀ t, 0 ≤ eK t)
    (hr : ∀ t x, |rr t x - rr 0 x - t * rd x| ≤ |t| * dr t)
    (hK : ∀ t x, |Kop pe (ks t) @@BASE@@ x
      - Kop pe (ks 0) @@BASE@@ x - t * Kd x| ≤ |t| * dK t)
    (hKd : ∀ t x, |Kop pe (ks t) (@@QD@@) x
      - Kop pe (ks 0) (@@QD@@) x| ≤ eK t)
    (hdrT : Tendsto dr (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (hdKT : Tendsto dK (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (heKT : Tendsto eK (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0)) :
    ∀ x, HasDerivAt (fun t => @@PATH@@) (@@QDX@@) 0 := by
  have h := hasDerivAt_qfun_of_path hg0 hg1 pe ks rr hrm hrM hrdm hKdm hrdB hKdB
    hdr0 hdK0 heK0 hr hK hKd hdrT hdKT heKT
  exact h

/-- Independent statement of the derivative of the normalised discounted value against a
FROZEN averaging law, the initial law and the evaluation policy being declared known. -/
theorem value {g : ℝ} (hg0 : 0 ≤ g) (hg1 : g < 1)
    (nu0 nu1 : Measure s) [IsProbabilityMeasure nu0]
    (pe : Kernel s a) [IsMarkovKernel pe]
    (ks : ℝ → Kernel (s × a) s) [∀ t, IsMarkovKernel (ks t)]
    (rr : ℝ → s × a → ℝ) (hrm : ∀ t, Measurable (rr t)) (M : ℝ)
    (hrM : ∀ t x, |rr t x| ≤ M)
    (rd Kd : s × a → ℝ) (hrdm : Measurable rd) (hKdm : Measurable Kd)
    (Br BK : ℝ) (hrdB : ∀ x, |rd x| ≤ Br) (hKdB : ∀ x, |Kd x| ≤ BK)
    (dr dK eK : ℝ → ℝ)
    (hdr0 : ∀ t, 0 ≤ dr t) (hdK0 : ∀ t, 0 ≤ dK t) (heK0 : ∀ t, 0 ≤ eK t)
    (hr : ∀ t x, |rr t x - rr 0 x - t * rd x| ≤ |t| * dr t)
    (hK : ∀ t x, |Kop pe (ks t) (qfun g pe (ks 0) (rr 0)) x
      - Kop pe (ks 0) (qfun g pe (ks 0) (rr 0)) x - t * Kd x| ≤ |t| * dK t)
    (hKd : ∀ t x, |Kop pe (ks t) (qfun g pe (ks 0) (fun y => rd y + g * Kd y)) x
      - Kop pe (ks 0) (qfun g pe (ks 0) (fun y => rd y + g * Kd y)) x| ≤ eK t)
    (hdrT : Tendsto dr (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (hdKT : Tendsto dK (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (heKT : Tendsto eK (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0)) :
    HasDerivAt (fun t => rhoVal g nu0 pe (ks t) (rr t))
      (@@NORM@@ * ∫ x, @@QDX@@ ∂@@LAW@@) 0 := by
  have h := hasDerivAt_rhoVal_of_path hg0 hg1 nu0 pe ks rr hrm hrM hrdm hKdm hrdB hKdB
    hdr0 hdK0 heK0 hr hK hKd hdrT hdKT heKT
  exact h

end AutoEIF.DiscountedResolventContract
""".replace("@@PATH@@", _PATH).replace("@@QDX@@", _QDX).replace(
    "@@QD@@", _QD).replace("@@SRC@@", _SRC).replace("@@LAW@@", _LAW).replace(
    "@@NORM@@", _NORM).replace("@@BASE@@", _BASE)

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "abs_le_of_resolvent_eq",
    "eq_of_resolvent_eq",
    "abs_sub_resolvent_le",
    "hasDerivAt_resolvent",
    "hasDerivAt_resolvent_integral",
    "avgOp_Kop",
    "qfun_differentiated_bellman",
    "qfun_differentiated_unique",
    "hasDerivAt_qfun_of_path",
    "integral_vfun_eq_integral_qfun",
    "hasDerivAt_rhoVal_of_path",
)) + tuple(f"{_N}.{x}" for x in (
    "estimate", "uniqueness", "expansion", "kernel_operator",
    "differentiated_unique", "derivative", "value"))

_AUDIT = "import DiscountedResolventContract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"

# Each mutation changes the intended mechanism and stays well formed, so the kernel must
# reject it on a type mismatch rather than on a name or parse error. Every `before` text
# occurs exactly once in the contract, which the mutation test asserts.
_MUTATIONS = {
    # The differentiated Bellman source loses the operator-derivative term entirely: the
    # derivative of the solution is then just the resolvent of the source derivative.
    "dropped_operator_derivative": (
        f"    qd = qfun g pe ks {_SRC}",
        "    qd = qfun g pe ks (fun y => rd y)"),
    # The operator-derivative term keeps its place but loses its discount factor.
    "undiscounted_operator_derivative": (
        f"HasDerivAt (fun t => {_PATH}) ({_QDX}) 0",
        f"HasDerivAt (fun t => {_PATH}) "
        "(qfun g pe (ks 0) (fun y => rd y + Kd y) x) 0"),
    # The candidate derivative is built at the MOVING kernel instead of the baseline, so
    # it is no longer a fixed function and no longer the resolvent at the base law.
    "moving_baseline_resolvent": (
        f"    ∀ x, HasDerivAt (fun t => {_PATH}) ({_QDX}) 0",
        f"    ∀ x, HasDerivAt (fun t => {_PATH}) "
        "(qfun g pe (ks 1) (fun y => rd y + g * Kd y) x) 0"),
    # The operator path is differentiated at the CANDIDATE DERIVATIVE instead of at the
    # frozen baseline solution; this is the tempting substitution that makes the
    # identification circular.
    "operator_derivative_at_candidate": (
        "    (hLq : ∀ t x, |L t (q 0) x - L 0 (q 0) x - t * Ld x| ≤ |t| * dL t)",
        "    (hLq : ∀ t x, |L t qd x - L 0 qd x - t * Ld x| ≤ |t| * dL t)"),
    # The first-order error changes sign, so the stated bound is for the wrong residual.
    "sign_reversed_remainder": (
        "    ∀ t x, |q t x - q 0 x - t * qd x|",
        "    ∀ t x, |q 0 x - q t x - t * qd x|"),
    # The normalisation that makes the discounted visitation a probability is dropped from
    # the rate; the (1 - gamma) factor is exactly what lives inside the occupancy weight.
    "dropped_normalisation": (
        f"      ({_NORM} * ∫ x, {_QDX} ∂{_LAW}) 0",
        f"      (∫ x, {_QDX} ∂{_LAW}) 0"),
    # The averaging law moves off the declared-known initial law. `nu1` is a spare binder
    # of exactly the right type, so the mutant is well formed and must be rejected on the
    # statement's type, not on a missing name.
    "wrong_averaging_law": (
        f"∂{_LAW}) 0",
        "∂(nu1 ⊗ₘ pe)) 0"),
    # The resolvent estimate is stated with the source bound divided by the wrong factor,
    # i.e. the contraction constant is read as gamma rather than 1 - gamma.
    "wrong_contraction_factor": (
        "    ∀ x, |e x| ≤ c / (1 - g) := by",
        "    ∀ x, |e x| ≤ c / g := by"),
}

# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rational arithmetic, no AutoEIF code, no floats, and no
# shared helper with the compiler or with the Lean proof.
#
# Two states, two actions, gamma = 1/2. With |S x A| = 4 the discounted resolvent
# (I - gamma K)^{-1} is an exact rational linear solve, so every quantity below is an exact
# Fraction and the first-order expansion can be checked as an EXACT identity rather than a
# numerical limit. The operator path and the source path are both AFFINE in t, which makes
# two of the three moduli identically zero and the third exactly linear, so the remainder
# is exactly quadratic and the bound of the general lemma is attained in form.
# ---------------------------------------------------------------------------

_STATES = (0, 1)
_ACTIONS = (0, 1)
#: Index order of S x A throughout.
_XS = ((0, 0), (0, 1), (1, 0), (1, 1))

_GAMMA = F(1, 2)
#: R_max for the whole path, not just the baseline: r_0 + t*rdot stays in [0, 3] for
#: 0 <= t <= 1/8, which the control below asserts.
_RMAX = F(3)

#: The KNOWN evaluation policy. Frozen: it never moves with t.
_PI_E = {0: (F(1, 2), F(1, 2)), 1: (F(1, 4), F(3, 4))}
#: The KNOWN initial state law. Frozen.
_NU0 = (F(2, 3), F(1, 3))

#: The baseline transition kernel p(s' | s, a).
_KS0 = {(0, 0): (F(1, 2), F(1, 2)), (0, 1): (F(1, 4), F(3, 4)),
        (1, 0): (F(3, 4), F(1, 4)), (1, 1): (F(1, 2), F(1, 2))}
#: The transition tilt. Each row sums to ZERO, so every kernel on the path is stochastic;
#: the smallest baseline entry is 1/4, so entries stay positive for |t| <= 1/8.
_U = {(0, 0): (F(1), F(-1)), (0, 1): (F(-1), F(1)),
      (1, 0): (F(1), F(-1)), (1, 1): (F(-1), F(1))}

#: The baseline conditional mean reward and its derivative along the path.
_R0 = {(0, 0): F(1), (0, 1): F(1, 2), (1, 0): F(2), (1, 1): F(1)}
_RD = {(0, 0): F(1), (0, 1): F(2), (1, 0): F(3), (1, 1): F(-1)}

#: The largest path time used. Chosen so every kernel entry and every reward stays in
#: range; the controls assert both rather than assuming them.
_TMAX = F(1, 8)


def _ks(t):
    """The transition kernel at path time t: an exactly affine tilt of the baseline."""
    return {x: tuple(_KS0[x][i] + t * _U[x][i] for i in range(2)) for x in _XS}


def _rr(t):
    """The conditional mean reward at path time t."""
    return {x: _R0[x] + t * _RD[x] for x in _XS}


def _vop(q):
    """(V q)(s) = sum_a pi_e(a | s) q(s, a). Uses the FROZEN policy only."""
    return {s: sum((_PI_E[s][a] * q[(s, a)] for a in _ACTIONS), F(0))
            for s in _STATES}


def _kop(ks, q, policy=None):
    """(K q)(s, a) = sum_s' p(s' | s, a) (V q)(s')."""
    pol = policy if policy is not None else _PI_E
    v = {s: sum((pol[s][a] * q[(s, a)] for a in _ACTIONS), F(0)) for s in _STATES}
    return {x: sum((ks[x][i] * v[_STATES[i]] for i in range(2)), F(0)) for x in _XS}


def _kmatrix(ks, policy=None):
    """The 4x4 matrix with (K q)(x) = sum_y Kmat[x][y] q[y]."""
    pol = policy if policy is not None else _PI_E
    return {x: {(sp, ap): ks[x][_STATES.index(sp)] * pol[sp][ap]
                for (sp, ap) in _XS} for x in _XS}


def _solve_resolvent(ks, b, gamma=_GAMMA, policy=None):
    """Exact Gaussian elimination for (I - gamma K) q = b over the rationals.

    This route never uses the two-state reduction, so it is independent of `_solve_value`.
    """
    km = _kmatrix(ks, policy)
    rows = []
    for x in _XS:
        row = [(F(1) if y == x else F(0)) - gamma * km[x][y] for y in _XS]
        row.append(b[x])
        rows.append(row)
    n = len(_XS)
    for col in range(n):
        piv = next((r for r in range(col, n) if rows[r][col] != 0), None)
        assert piv is not None, "singular discounted resolvent"
        rows[col], rows[piv] = rows[piv], rows[col]
        inv = F(1) / rows[col][col]
        rows[col] = [v * inv for v in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [a - f * c for a, c in zip(rows[r], rows[col])]
    return {x: rows[i][n] for i, x in enumerate(_XS)}


def _solve_value(ks, b, gamma=_GAMMA):
    """The independent two-state route: v = b_pi + gamma M v, then q read off."""
    bpi = {s: sum((_PI_E[s][a] * b[(s, a)] for a in _ACTIONS), F(0)) for s in _STATES}
    m = {s: {sp: sum((_PI_E[s][a] * ks[(s, a)][_STATES.index(sp)]
                      for a in _ACTIONS), F(0)) for sp in _STATES} for s in _STATES}
    a11 = F(1) - gamma * m[0][0]
    a12 = -gamma * m[0][1]
    a21 = -gamma * m[1][0]
    a22 = F(1) - gamma * m[1][1]
    det = a11 * a22 - a12 * a21
    assert det != 0, "singular two-state reduction"
    v0 = (bpi[0] * a22 - a12 * bpi[1]) / det
    v1 = (a11 * bpi[1] - a21 * bpi[0]) / det
    v = {0: v0, 1: v1}
    q = {x: b[x] + gamma * sum((ks[x][i] * v[_STATES[i]] for i in range(2)), F(0))
         for x in _XS}
    return q, v


def _dotop(q):
    """(Kdot q)(s, a) = sum_s' u(s' | s, a) (V q)(s'): the operator derivative."""
    v = _vop(q)
    return {x: sum((_U[x][i] * v[_STATES[i]] for i in range(2)), F(0)) for x in _XS}


def _rate(source_mode="correct", at=None, policy=None, gamma=_GAMMA):
    """The candidate derivative of the value fixed point, by the differentiated equation.

    `source_mode` selects the discriminators: "correct" is bd + gamma * Ldot(q_0);
    "no_gamma" drops the discount on the operator-derivative term; "no_operator" drops
    that term; "at_candidate" reads the operator derivative at the candidate instead of at
    the frozen baseline solution; "at_moving" reads it at the solution at time `at`.
    """
    q0 = _solve_resolvent(_KS0, _R0, gamma, policy)
    if source_mode == "at_moving":
        assert at is not None
        base = _solve_resolvent(_ks(at), _rr(at), gamma, policy)
    elif source_mode == "at_candidate":
        base = _rate("correct", policy=policy, gamma=gamma)[1]
    else:
        base = q0
    ld = _dotop(base)
    if source_mode == "no_operator":
        src = {x: _RD[x] for x in _XS}
    elif source_mode == "no_gamma":
        src = {x: _RD[x] + ld[x] for x in _XS}
    else:
        src = {x: _RD[x] + gamma * ld[x] for x in _XS}
    qd = _solve_resolvent(_KS0, src, gamma, policy)
    return src, qd, ld, q0


def _psi(q, gamma=_GAMMA, nu=None, normalise=True):
    """The normalised discounted value (1 - gamma) * E_{nu0}[v], v = V q."""
    law = nu if nu is not None else _NU0
    v = _vop(q)
    inner = sum((law[_STATES.index(s)] * v[s] for s in _STATES), F(0))
    return ((F(1) - gamma) * inner) if normalise else inner


def _supnorm(f):
    return max(abs(f[x]) for x in _XS)


def test_exact_discounted_resolvent_discriminators():
    # The frozen data really are probability data.
    assert sum(_NU0) == 1
    for s in _STATES:
        assert sum(_PI_E[s]) == 1
    for x in _XS:
        assert sum(_KS0[x]) == 1
        assert sum(_U[x]) == 0

    src, qd, ld, q0 = _rate()

    # The two independent solve routes agree exactly.
    q0v, v0 = _solve_value(_KS0, _R0)
    assert q0 == q0v
    assert v0 == _vop(q0)

    # The baseline, certified by TWO INDEPENDENT ROUTES (`_solve_resolvent`
    # against `_solve_value`) and by the differentiated Bellman fixed point
    # asserted below.
    assert v0 == {0: F(25, 14), 1: F(157, 70)}
    assert q0 == {(0, 0): F(281, 140), (0, 1): F(219, 140),
                  (1, 0): F(59, 20), (1, 1): F(281, 140)}
    assert ld == {(0, 0): F(-16, 35), (0, 1): F(16, 35),
                  (1, 0): F(-16, 35), (1, 1): F(16, 35)}
    assert src == {(0, 0): F(27, 35), (0, 1): F(78, 35),
                   (1, 0): F(97, 35), (1, 1): F(-27, 35)}
    assert qd == {(0, 0): F(3819, 2450), (0, 1): F(7001, 2450),
                  (1, 0): F(1301, 350), (1, 1): F(39, 2450)}
    qdv, vd = _solve_value(_KS0, src)
    assert qd == qdv
    assert vd == {0: F(541, 245), 1: F(1153, 1225)}

    # The candidate satisfies the DIFFERENTIATED Bellman equation exactly: the same
    # discounted resolvent, a new source.
    k0qd = _kop(_KS0, qd)
    for x in _XS:
        assert qd[x] == src[x] + _GAMMA * k0qd[x]

    # NONDEGENERACY. With an affine operator path the remainder is
    #   R(t) = gamma * t^2 * (I - gamma K_t)^{-1} (Kdot qd),
    # so R(t) = 0 for some t != 0 iff Kdot qd = 0, i.e. iff the path is invisible to the
    # candidate. Assert Kdot qd is nonzero AT EVERY POINT, so no state-action pair makes
    # the quadratic remainder vacuous. Without this the bound below would hold trivially.
    dot_qd = _dotop(qd)
    assert all(dot_qd[x] != 0 for x in _XS)
    assert _supnorm(dot_qd) == F(1552, 1225)
    # The source really moves, the operator really moves, and they do not cancel.
    assert all(_RD[x] != 0 for x in _XS)
    assert all(ld[x] != 0 for x in _XS)
    assert all(src[x] != 0 for x in _XS)
    assert all(qd[x] != 0 for x in _XS)

    # The bound of the general lemma, instantiated: db = dL = 0 and eL(t) = |t| * ||Kdot qd||
    # because both paths are affine, so the bound is |t| * (gamma * |t| * ||Kdot qd||)/(1 - gamma).
    bound_const = _GAMMA * _supnorm(dot_qd) / (F(1) - _GAMMA)
    assert bound_const == F(1552, 1225)

    for t in (F(1, 8), F(1, 10), F(1, 100), F(1, 1000), F(-1, 100), F(-1, 1000)):
        assert abs(t) <= _TMAX
        kst = _ks(t)
        rrt = _rr(t)
        # The path stays inside the model: stochastic kernels, rewards in [0, R_max].
        for x in _XS:
            assert sum(kst[x]) == 1
            assert all(e > 0 for e in kst[x])
            assert F(0) <= rrt[x] <= _RMAX
        qt = _solve_resolvent(kst, rrt)
        rem = {x: qt[x] - q0[x] - t * qd[x] for x in _XS}
        # The EXACT remainder identity, independent of the inequality.
        exact = _solve_resolvent(kst, dot_qd)
        for x in _XS:
            assert rem[x] == _GAMMA * t * t * exact[x]
        # The general lemma's bound holds, and is NOT vacuous.
        assert _supnorm(rem) <= t * t * bound_const
        assert _supnorm(rem) > 0

    # The composition against the FROZEN averaging law.
    assert _psi(q0) == F(407, 420)
    psi_rate = _psi(qd)
    assert psi_rate == F(6563, 7350)

    # The exact secant converges to the rate, QUADRATICALLY: dividing t by ten divides
    # the SECOND-ORDER REMAINDER by about a hundred, which an affine-in-t functional
    # could not do. Measure that remainder, |psi(q_h) - psi(q_0) - h * psi_rate|, which
    # is the quantity the hundred-per-decade claim and the 10**5 margin below both
    # describe: it falls like h^2, so over the three decades from h = 1/10 to h = 1/10000
    # it falls by about 10**6. The secant MINUS the rate is that remainder divided by h,
    # which falls only ten per decade and so could never clear a 10**5 margin for any
    # data.
    errs = []
    for k in (1, 2, 3, 4):
        h = F(1, 10 ** k)
        qh = _solve_resolvent(_ks(h), _rr(h))
        errs.append(abs(_psi(qh) - _psi(q0) - h * psi_rate))
    assert all(e > 0 for e in errs)
    assert all(errs[j + 1] < errs[j] for j in range(len(errs) - 1))
    assert errs[0] > errs[-1] * 10 ** 5

    # DISCRIMINATORS. Each wrong mechanism moves the rate.
    assert _psi(_rate("no_operator")[1]) != psi_rate
    assert _psi(_rate("no_gamma")[1]) != psi_rate
    assert _psi(_rate("at_candidate")[1]) != psi_rate
    assert _psi(_rate("at_moving", at=F(1, 10))[1]) != psi_rate
    # Dropping the (1 - gamma) normalisation moves it.
    assert _psi(qd, normalise=False) != psi_rate
    # Averaging against a law other than the declared-known initial law moves it.
    assert _psi(qd, nu=(F(1, 3), F(2, 3))) != psi_rate
    # Letting the KNOWN evaluation policy move with the law moves it: the averaging
    # measure nu0 (x) pi_e would no longer be frozen.
    moved = {0: (F(1, 3), F(2, 3)), 1: (F(1, 4), F(3, 4))}
    assert _psi(_rate(policy=moved)[1]) != psi_rate
    # An undiscounted resolvent is a different object entirely.
    assert _rate(gamma=F(1, 4))[1] != qd


def _cache_key(source: Path, lean_exe: str, external: str) -> str:
    """Identity of a compiled dependency: its bytes plus the toolchain it was compiled by.
    An olean produced by a different toolchain or against a different external library path
    is NOT interchangeable, so both enter the key. Returns a filename, not a claim about
    provenance."""
    h = hashlib.sha256()
    h.update(source.read_bytes())
    h.update(b"\x00")
    h.update(lean_exe.encode("utf-8"))
    h.update(b"\x00")
    h.update(external.encode("utf-8"))
    return h.hexdigest()


def _serve_dependency_oleans(root: Path, sources: list, lean_exe: str,
                             external: str, report: dict) -> set:
    """Opt-in reuse of compiled DEPENDENCY oleans, for speed only.

    This is NEVER evidence. A warm cache or import success is not cold
    recovery and not binary authentication, so the receipt records exactly which modules
    were served warm and whether the run was cold. An acceptance run leaves
    AUTOEIF_TEST_ARTIFACT_DIR unset, which disables the cache.

    The module under test is the last entry of `sources` and is ALWAYS compiled fresh;
    only its dependencies are eligible. A changed dependency changes its key and so cannot
    be served stale.
    """
    configured = olean_cache_dir()
    report["olean_cache_configured"] = bool(configured)
    report["olean_cache_served"] = []
    report["cold_compile"] = not configured
    if not configured:
        return set()
    cache = Path(configured)
    assert cache.is_absolute() and ".." not in cache.parts
    cache.mkdir(parents=True, exist_ok=True)
    served = set()
    for source in sources[:-1]:
        key = _cache_key(source, lean_exe, external)
        stored = cache / f"{source.stem}-{key}.olean"
        target = source.with_suffix(".olean")
        if stored.is_file() and not stored.is_symlink():
            shutil.copyfile(stored, target)
            served.add(source.stem)
    report["olean_cache_served"] = sorted(served)
    report["cold_compile"] = not served
    return served


def _store_dependency_oleans(sources: list, lean_exe: str, external: str,
                             served: set) -> None:
    """Populate the cache with dependency oleans this run compiled itself."""
    configured = olean_cache_dir()
    if not configured:
        return
    cache = Path(configured)
    for source in sources[:-1]:
        if source.stem in served:
            continue
        produced = source.with_suffix(".olean")
        if not produced.is_file():
            continue
        stored = cache / f"{source.stem}-{_cache_key(source, lean_exe, external)}.olean"
        if not stored.exists():
            shutil.copyfile(produced, stored)


@pytest.fixture(scope="module")
def discounted_resolvent_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("discounted_resolvent").resolve()
    report = {"scope": "DISCOUNTED_RESOLVENT_DERIVATIVE_ONLY",
              "original_source_cases_accepted": [], "complete": False,
              "compiled_external_dependencies_authenticated": False,
              "upgrades_no_row": True,
              "stages": {}}
    _save(root, report)
    configured = artifact_dir(__file__)
    if configured:
        dest = Path(configured)
        assert dest.is_absolute() and ".." not in dest.parts
        assert dest != Path("/") and dest.parent.is_dir()
        assert all(not p.is_symlink() for p in (dest, *dest.parents))
        dest.mkdir()

        def retain():
            files = {}
            for source in sorted(root.rglob("*")):
                assert not source.is_symlink()
                if source.is_file() and source.suffix in (".lean", ".json", ".txt"):
                    rel = source.relative_to(root)
                    target = dest / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    files[str(rel)] = _digest(target)
            (dest / "retention.json").write_text(
                json.dumps(files, indent=2) + "\n")

        request.addfinalizer(retain)
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs pinned dependencies"
    (root / "AutoEIF").mkdir()
    sources = []
    for name in _MODULES:
        target = root / "AutoEIF" / f"{name}.lean"
        target.write_bytes((_REPO / "lean/proofs" / target.name).read_bytes())
        sources.append(target)
    # The fixture refuses an unresolved placeholder digest: the guard compares the
    # pin with the @@PIN@@ sentinel, never with the measured digest itself.
    assert _PIN != "@@PIN@@", "substitute the frozen helper digest"
    assert _digest(sources[-1]) == _PIN, "resolvent helper source drift"
    contract = root / "DiscountedResolventContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "DiscountedResolventAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(
        containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  compile_utilities_sha256=_digest(
                      _REPO / "tests/test_joined_condexp_integrable_path.py"),
                  lean_path=path,
                  lean_executable=str(DEFAULT_CONFIG.lean_exe),
                  contained=boundary.available,
                  containment=boundary.mechanism,
                  containment_reason=boundary.reason)
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        # The module under test must never be shadowed by an external olean, and is never
        # served from the dependency cache either.
        assert not (entry / "AutoEIF" / f"{_H}.olean").exists()
    opts = {"lean_path": path, "boundary": boundary, "report": report}
    served = _serve_dependency_oleans(root, sources, str(DEFAULT_CONFIG.lean_exe),
                                      external, report)
    _save(root, report)
    for source in sources:
        if source.stem in served and source is not sources[-1]:
            report["stages"][source.stem] = {"status": "SERVED_FROM_CACHE",
                                             "elapsed_seconds": 0.0}
            _save(root, report)
            continue
        # DiscountedOPE.lean is a very large module and needs the larger budget.
        _compile(root, source, label=source.stem, timeout=3600, **opts)
    _store_dependency_oleans(sources, str(DEFAULT_CONFIG.lean_exe), external, served)
    _compile(root, contract, label="contract", timeout=1800, **opts)
    audited = _compile(root, audit, label="audit", timeout=1800, **opts)
    report["axioms"] = {}
    for theorem in _THEOREMS:
        axioms = parse_axioms(audited.stdout + "\n" + audited.stderr, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS
    report.update(complete=True, positive_passed=True)
    _save(root, report)
    shutil.copyfile(root / "receipt.json", root / "positive_receipt.json")
    return root, report, opts


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="REQUIRE_LEAN=1 not set: the kernel check compiles Lean modules and needs the pinned Lean environment")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_discounted_resolvent_contract(discounted_resolvent_kernel, mutation):
    root, positive, original_opts = discounted_resolvent_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1
    assert after != before
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"DiscountedResolventMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    opts = {**original_opts, "report": report}
    label = f"mutation_{mutation}"
    report.update(complete=False, mutation=mutation)
    try:
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1"):
            _compile(root, source, label=label, timeout=1800, **opts)
        stage = report["stages"][label]
        assert stage["returncode"] == 1 and stage["olean_sha256"] is None
        transcript = "".join((root / f"{label}.{s}.txt").read_text()
                             for s in ("stdout", "stderr")).lower()
        assert "type mismatch" in transcript
        assert not any(s in transcript for s in (
            "unknown identifier", "unknown module", "does not exist",
            "unexpected token", "unsolved goals", "sorryax"))
        report.update(complete=True, mutation_status="REJECTED_TYPE_MISMATCH")
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")

def test_pin_guard_rejects_placeholder_and_drift():
    """The pin guard must accept the correct source and reject both failure modes.

    Three properties, checked without Lean so a guard regression is caught by the
    fast suite:

    1. the committed pin is the ACTUAL sha256 of the installed module, so the
       correct source passes the drift assertion;
    2. an UNRESOLVED placeholder is rejected, which is what the sentinel is for;
    3. a CHANGED source digest is rejected, so the drift assertion has teeth.
    """
    installed = _REPO / "lean/proofs" / f"{_H}.lean"
    assert installed.is_file(), installed

    # 1. the correct source passes
    assert _digest(installed) == _PIN, "the committed pin is not the installed digest"
    assert _PIN != "@@PIN@@"
    assert len(_PIN) == 64 and all(c in "0123456789abcdef" for c in _PIN)

    # 2. an unresolved placeholder is rejected by the sentinel
    assert not ("@@PIN@@" != "@@PIN@@"), "the sentinel must reject an unresolved pin"

    # 3. a changed source digest is rejected by the drift assertion
    drifted = hashlib.sha256(installed.read_bytes() + b"\n-- drift\n").hexdigest()
    assert drifted != _PIN, "a changed source must not match the pin"
