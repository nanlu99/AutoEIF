"""Rational-weight (product/quotient) source derivative only; needs the pinned Lean environment.

The explicit propositions keep the moving argument law in every numerator and
denominator factor, the fixed coefficient table, the fixed cell families, the
product-rule cofactors (deletion, never division), and the exact baseline mean
of the raw representer. No candidate, no efficiency and no row claim.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
from fractions import Fraction as F
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save
from test_joined_fixed_selected_coordinate import _DEPENDENCIES

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_H = "RationalWeightSource"
_N = "AutoEIF.RationalWeightContract"
#: sha256 of lean/proofs/RationalWeightSource.lean.
_PIN = "b8b1e5bb7a58e0a5e538b276de517bd33a9380b9357707ef2d4c5bbe47c7e100"
#: sha256 of the reused SelectedReferenceGradient and LiteralFixedReferenceSource
#: helper modules.
_SELECTED = "e3706723e2ae69801382bd75c352c24aa9e036da89d4304278376104ed2af916"
_LITERAL = "c4dbc5f9aa508edee25b32b32fa3018c5c9276ec478d3ac19ce510830700b187"
_MODULES = (*_DEPENDENCIES, "FixedSelectedCoordinatePath",
            "LiteralFixedReferenceSource", "SelectedReferenceGradient", _H)

# ---------------------------------------------------------------------------
# Fully expanded, independent spellings of the functional and the representer.
# Each contract theorem uses its own binder names so that every mutation target
# below is a UNIQUE substring of the contract text and cannot silently hit a
# different theorem.
# ---------------------------------------------------------------------------


def _src(i: str, j: str, k: str, law: str) -> str:
    return (f"∑ {i}, q {i} *\n"
            f"        ((∏ {j}, ∫ ω in U {i} {j}, h {i} {j} ω ∂({law})) /\n"
            f"          (∏ {k}, ∫ ω in V {i} {k}, e {i} {k} ω ∂({law})))")


def _pieces(i: str, j: str, k: str, jp: str, kp: str, z: str, pt: str) -> dict:
    num_cof = (f"(∏ {jp} ∈ Finset.univ.erase {j}, "
               f"∫ {z} in U {i} {jp}, h {i} {jp} {z} ∂P)")
    den_cof = (f"(∏ {kp} ∈ Finset.univ.erase {k}, "
               f"∫ {z} in V {i} {kp}, e {i} {kp} {z} ∂P)")
    num_prod = f"(∏ {j}, ∫ {z} in U {i} {j}, h {i} {j} {z} ∂P)"
    den_prod = f"(∏ {k}, ∫ {z} in V {i} {k}, e {i} {k} {z} ∂P)"
    value = f"({num_prod} /\n            {den_prod})"
    num_block = (f"(∑ {j}, {num_cof} *\n"
                 f"            (U {i} {j}).indicator (h {i} {j}) {pt})")
    den_block = (f"(∑ {k}, {den_cof} *\n"
                 f"            (V {i} {k}).indicator (e {i} {k}) {pt})")
    rep = (f"∑ {i}, (q {i} / {den_prod}) *\n"
           f"          ({num_block} -\n"
           f"            {value} *\n"
           f"            {den_block})")
    return {
        "rep": rep,
        "num_cof": num_cof,
        "den_cof": den_cof,
        "num_prod": num_prod,
        "den_prod": den_prod,
        "value": value,
        "num_block": num_block,
        "den_block": den_block,
        "minus": f"({num_block} -\n            {value}",
        "influence": f"({num_block} -\n            {value} *\n            {den_block})",
    }


def _base(i: str, j: str, k: str, z: str) -> str:
    return (f"∑ {i}, q {i} *\n"
            f"        ((∏ {j}, ∫ {z} in U {i} {j}, h {i} {j} {z} ∂P) /\n"
            f"          (∏ {k}, ∫ {z} in V {i} {k}, e {i} {k} {z} ∂P))")


_SRC1 = _src("i", "j", "k", "affinePath P s t")
_SRC2 = _src("c", "m", "l", "affinePath P s t")
_P1 = _pieces("i", "j", "k", "j'", "k'", "ζ", "ω")
_P2 = _pieces("c", "m", "l", "m'", "l'", "ξ", "a")
_P3 = _pieces("d", "u", "v", "u'", "v'", "η", "b")
_P4 = _pieces("w", "y", "x", "y'", "x'", "θ", "z")
_BASE2 = _base("c", "m", "l", "ξ")
_BASE3 = _base("d", "u", "v", "η")
_BASE4 = _base("w", "y", "x", "θ")
_CENTER3 = f"(((p : ℝ) - (r : ℝ)) * ({_BASE3}))"
_CENTER4 = f"(((p : ℝ) - (r : ℝ)) * ({_BASE4}))"

_SCALARFUN = """∑ i, q i *
        ((∏ j, (a i j + t * b i j)) / (∏ k, (c i k + t * d i k)))"""

_SCALARRATE = """∑ i, q i *
        (((∑ j, (∏ j' ∈ Finset.univ.erase j, a i j') * b i j) * (∏ k, c i k) -
            (∏ j, a i j) *
              (∑ k, (∏ k' ∈ Finset.univ.erase k, c i k') * d i k)) /
          (∏ k, c i k) ^ 2)"""

_ACCEPTED = """∑ i, (q i / (∫ ζ in S i, I ζ ∂P)) *
        (S i).indicator (fun z => I z * (g z -
          (∫ ζ in S i, I ζ * g ζ ∂P) / (∫ ζ in S i, I ζ ∂P))) x"""

_COLLAPSED = """∑ i, (q i / (∫ ζ in S i, I ζ ∂P)) *
        ((S i).indicator (fun z => I z * g z) x -
          ((∫ ζ in S i, I ζ * g ζ ∂P) / (∫ ζ in S i, I ζ ∂P)) *
            (S i).indicator I x)"""

_CONTRACT = r"""import AutoEIF.RationalWeightSource

open MeasureTheory
open scoped ENNReal BigOperators
open AutoEIF.CondExpPath
open AutoEIF.SelectedReferenceGradient
open AutoEIF.RationalWeightSource

namespace AutoEIF.RationalWeightContract

variable {Ω : Type*} [MeasurableSpace Ω] {n p r : ℕ}

/-- Independent statement of the pure scalar product-quotient derivative.
Nonvanishing is asked of the denominator PRODUCT only, and only where the
coefficient is strictly positive; no numerator factor is constrained. -/
theorem scalar (q : Fin n → ℝ) (a b : Fin n → Fin p → ℝ)
    (c d : Fin n → Fin r → ℝ) (hq : ∀ i, 0 ≤ q i)
    (hd : ∀ i, 0 < q i → (∏ k, c i k) ≠ 0) :
    HasDerivAt
      (fun t : ℝ => @@SCALARFUN@@)
      (@@SCALARRATE@@) 0 := by
  have hx := hasDerivAt_sum_affine_prod_ratio q a b c d hq hd
  exact hx

/-- Independent statement of the source derivative with the raw representer.
Every numerator and denominator factor carries the MOVING argument law; the
fixed external law and the permutation are independent wrong objects. -/
theorem derivative (P ν : Measure Ω) (perm : Equiv.Perm (Fin n))
    (q : Fin n → ℝ) (U : Fin n → Fin p → Set Ω) (V : Fin n → Fin r → Set Ω)
    (h : Fin n → Fin p → Ω → ℝ) (e : Fin n → Fin r → Ω → ℝ) (s : Ω → ℝ)
    (M : ℝ) (hq : ∀ i, 0 ≤ q i)
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    (hh : ∀ i j, Integrable (h i j) P) (he : ∀ i k, Integrable (e i k) P)
    (hpos : ∀ i, 0 < q i → (∏ k, ∫ ω in V i k, e i k ω ∂P) ≠ 0)
    (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M) :
    HasDerivAt
      (fun t => @@SRC1@@)
      (∫ ω, (@@REP1@@) * s ω ∂P) 0 := by
  have hx := hasDerivAt_rationalWeightSource P hq hU hV hh he
    (fun i hi => by simpa only [denProd] using hpos i hi) hM hs hsb
  simp only [rationalWeightSource, rationalWeightGradient, numProd, denProd,
    numCofactor, denCofactor] at hx
  exact hx

/-- Independent statement of the EXACT baseline mean of the raw representer.
It is `p - r` times the functional, not zero; the single-factor kernel is the
special case where that constant vanishes. -/
theorem mean (P ν : Measure Ω) (perm : Equiv.Perm (Fin n))
    (q : Fin n → ℝ) (U : Fin n → Fin p → Set Ω) (V : Fin n → Fin r → Set Ω)
    (h : Fin n → Fin p → Ω → ℝ) (e : Fin n → Fin r → Ω → ℝ)
    (hq : ∀ i, 0 ≤ q i)
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    (hh : ∀ i j, Integrable (h i j) P) (he : ∀ i k, Integrable (e i k) P)
    (hpos : ∀ i, 0 < q i → (∏ k, ∫ ω in V i k, e i k ω ∂P) ≠ 0) :
    (∫ a, (@@REP2@@) ∂P) =
      ((p : ℝ) - (r : ℝ)) * (@@BASE2@@) := by
  have hx := integral_rationalWeightGradient P hq hU hV hh he
    (fun i hi => by simpa only [denProd] using hpos i hi)
  simp only [rationalWeightSource, rationalWeightGradient, numProd, denProd,
    numCofactor, denCofactor] at hx
  exact hx

/-- Independent statement of the same derivative with the RECENTRED
representer, under a mean-zero score. -/
theorem centered_derivative (P ν : Measure Ω) [IsProbabilityMeasure P]
    (perm : Equiv.Perm (Fin n))
    (q : Fin n → ℝ) (U : Fin n → Fin p → Set Ω) (V : Fin n → Fin r → Set Ω)
    (h : Fin n → Fin p → Ω → ℝ) (e : Fin n → Fin r → Ω → ℝ) (s : Ω → ℝ)
    (M : ℝ) (hq : ∀ i, 0 ≤ q i)
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    (hh : ∀ i j, Integrable (h i j) P) (he : ∀ i k, Integrable (e i k) P)
    (hpos : ∀ i, 0 < q i → (∏ k, ∫ ω in V i k, e i k ω ∂P) ≠ 0)
    (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    HasDerivAt
      (fun t => @@SRC2@@)
      (∫ b, ((@@REP3@@) - @@CENTER3@@) * s b ∂P) 0 := by
  have hx := hasDerivAt_rationalWeightSource_centered P hq hU hV hh he
    (fun i hi => by simpa only [denProd] using hpos i hi) hM hs hsb hsmean
  simp only [rationalWeightSource, rationalWeightGradient,
    rationalWeightGradientCentered, numProd, denProd, numCofactor,
    denCofactor] at hx
  exact hx

/-- Independent statement that the recentred representer is centered. -/
theorem centered_mean (P ν : Measure Ω) [IsProbabilityMeasure P]
    (perm : Equiv.Perm (Fin n))
    (q : Fin n → ℝ) (U : Fin n → Fin p → Set Ω) (V : Fin n → Fin r → Set Ω)
    (h : Fin n → Fin p → Ω → ℝ) (e : Fin n → Fin r → Ω → ℝ)
    (hq : ∀ i, 0 ≤ q i)
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    (hh : ∀ i j, Integrable (h i j) P) (he : ∀ i k, Integrable (e i k) P)
    (hpos : ∀ i, 0 < q i → (∏ k, ∫ ω in V i k, e i k ω ∂P) ≠ 0) :
    (∫ z, ((@@REP4@@) - @@CENTER4@@) ∂P) = 0 := by
  have hx := integral_rationalWeightGradientCentered_eq_zero P hq hU hV hh he
    (fun i hi => by simpa only [denProd] using hpos i hi)
  simp only [rationalWeightGradient, rationalWeightGradientCentered,
    rationalWeightSource, numProd, denProd, numCofactor, denCofactor] at hx
  exact hx

/-- Independent statement that at ONE numerator factor and ONE denominator
factor the general representer collapses to the accepted printed selected
residual integrand. Both sides are written out; neither uses a definition of
the file under test on the right. -/
theorem single_factor (P : Measure Ω) (q : Fin n → ℝ) (S : Fin n → Set Ω)
    (I g : Ω → ℝ) (x : Ω) :
    (@@COLLAPSED@@) =
      @@ACCEPTED@@ := by
  have herase : (Finset.univ.erase (0 : Fin 1)) = (∅ : Finset (Fin 1)) :=
    Finset.eq_empty_of_forall_notMem fun u hu =>
      (Finset.mem_erase.mp hu).1 (Fin.fin_one_eq_zero u)
  have hx := rationalWeightGradient_eq_selectedSetGradient P q S I g x
  simp only [rationalWeightGradient, selectedSetGradient, selectedSetMean,
    numProd, denProd, numCofactor, denCofactor, Fin.prod_univ_one,
    Fin.sum_univ_one, herase, Finset.prod_empty, one_mul] at hx
  exact hx

end AutoEIF.RationalWeightContract
""".replace("@@SCALARFUN@@", _SCALARFUN).replace("@@SCALARRATE@@", _SCALARRATE) \
   .replace("@@SRC1@@", _SRC1).replace("@@SRC2@@", _SRC2) \
   .replace("@@REP1@@", _P1["rep"]).replace("@@REP2@@", _P2["rep"]) \
   .replace("@@REP3@@", _P3["rep"]).replace("@@REP4@@", _P4["rep"]) \
   .replace("@@BASE2@@", _BASE2) \
   .replace("@@CENTER3@@", _CENTER3).replace("@@CENTER4@@", _CENTER4) \
   .replace("@@COLLAPSED@@", _COLLAPSED).replace("@@ACCEPTED@@", _ACCEPTED)

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "hasDerivAt_sum_affine_prod_ratio",
    "hasDerivAt_sum_affine_ratio_of_prod",
    "integral_indicatorCombination_mul",
    "integrable_indicatorCombination_mul",
    "integrable_rationalWeightGradient_mul",
    "integral_rationalWeightGradient_mul",
    "integral_rationalWeightGradient",
    "integral_rationalWeightGradientCentered_eq_zero",
    "hasDerivAt_rationalWeightSource",
    "hasDerivAt_rationalWeightSource_centered",
    "rationalWeightSource_legal_bridge",
    "rationalWeightGradient_memLp",
    "rationalWeightSource_eq_weightedSelectedSetMean",
    "rationalWeightGradient_eq_selectedSetGradient",
    "denProd_ne_zero",
)) + tuple(f"{_N}.{x}" for x in (
    "scalar", "derivative", "mean", "centered_derivative", "centered_mean",
    "single_factor"))

_AUDIT = "import RationalWeightContract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"

# Each mutation changes the intended MECHANISM and stays well formed, so the
# kernel must reject it on a type mismatch rather than on a name or parse error.
_MUTATIONS = {
    # The weight's denominator product must track the argument law.
    "frozen_denominator_product": (
        "(∏ k, ∫ ω in V i k, e i k ω ∂(affinePath P s t))",
        "(∏ k, ∫ ω in V i k, e i k ω ∂P)"),
    # So must its numerator product.
    "frozen_numerator_product": (
        "(∏ j, ∫ ω in U i j, h i j ω ∂(affinePath P s t))",
        "(∏ j, ∫ ω in U i j, h i j ω ∂P)"),
    # The path must be built from the argument law, not an external one.
    "wrong_argument_law": (
        "h i j ω ∂(affinePath P s t))",
        "h i j ω ∂(affinePath ν s t))"),
    # The product rule DELETES one factor; it does not keep all of them.
    "numerator_cofactor_to_full_product": (
        _P1["num_cof"],
        "(∏ j', ∫ ζ in U i j', h i j' ζ ∂P)"),
    # Nor may it divide by the deleted factor: that needs a nonvanishing
    # numerator hypothesis which this kernel deliberately does not assume.
    "numerator_cofactor_to_quotient": (
        _P1["num_cof"],
        "((∏ j', ∫ ζ in U i j', h i j' ζ ∂P) / (∫ ζ in U i j, h i j ζ ∂P))"),
    "denominator_cofactor_to_full_product": (
        _P1["den_cof"],
        "(∏ k', ∫ ζ in V i k', e i k' ζ ∂P)"),
    # The denominator-side influence enters with a MINUS sign.
    "sign_reversed_denominator_influence": (
        _P1["minus"], _P1["minus"].replace(") -\n", ") +\n")),
    # It cannot be dropped: that is the frozen-weight-denominator error.
    "deleted_denominator_influence": (
        _P1["influence"], f"({_P1['num_block']})"),
    # The coefficient must stay attached to its own cell.
    "wrong_coefficient_association": (
        f"(q i / {_P1['den_prod']})",
        f"(q (perm i) / {_P1['den_prod']})"),
    # So must the denominator cell family.
    "wrong_cell_family_association": (
        "(V i k).indicator (e i k) ω",
        "(V (perm i) k).indicator (e i k) ω"),
    # The centering constant is `p - r`, not `r - p`.
    "centering_constant_sign": (
        f"((p : ℝ) - (r : ℝ)) * ({_BASE4})",
        f"((r : ℝ) - (p : ℝ)) * ({_BASE4})"),
}

# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rational arithmetic, no AutoEIF code, no
# floats, and no shared helper with the compiler or with the Lean proof.
#
# Six atoms. The main specification has TWO moving numerator factors and ONE
# moving denominator factor per cell, so `p - r = 1` and the raw representer is
# genuinely NOT centered; the secondary specification has one of each and
# reproduces the accepted single-factor representer exactly.
# ---------------------------------------------------------------------------

_ATOMS = 6
#: Mean zero under the uniform law; NOT mean zero under the second law.
_SCORE = (F(1), F(2), F(-3), F(-2), F(1), F(1))

#: Cell 0's FIRST numerator factor integrates to exactly ZERO at the baseline.
#: That is what makes "divide by the deleted factor" an observably different
#: mechanism from "delete the factor", and it is why the kernel states no
#: numerator nonvanishing hypothesis.
_Q = (F(2, 3), F(1, 3))
_U = (
    (((0, 1), (F(2), F(-2), F(0), F(0), F(0), F(0))),
     ((0, 1, 2), (F(1),) * 6)),
    (((3, 4), (F(0), F(0), F(0), F(1), F(3), F(0))),
     ((2, 3, 4, 5), (F(1),) * 6)),
)
_V = (
    (((0, 1), (F(1),) * 6),),
    (((3, 4), (F(1),) * 6),),
)
_SPEC = (_Q, _U, _V)

_I = (F(1), F(1), F(0), F(1), F(1), F(0))
_Y = (F(2), F(-2), F(9), F(1), F(3), F(7))
_IG = tuple(a * b for a, b in zip(_I, _Y))
_SPEC1 = (
    (F(2, 3), F(1, 3)),
    ((((0, 1, 2), _IG),), (((3, 4, 5), _IG),)),
    ((((0, 1, 2), _I),), (((3, 4, 5), _I),)),
)


def _div(x, y):
    """Totalized division, matching Lean's convention."""
    return x / y if y else F(0)


def _prod(xs):
    out = F(1)
    for x in xs:
        out *= x
    return out


def _cell(law, cell, t=F(0)):
    """A cell integral against the tilted law (1 + t*score)*law."""
    index, f = cell
    return sum((law[a] * (1 + t * _SCORE[a]) * f[a] for a in index), F(0))


def _cell_score(law, cell):
    index, f = cell
    return sum((law[a] * f[a] * _SCORE[a] for a in index), F(0))


def _cof(values, deleted):
    return _prod([v for m, v in enumerate(values) if m != deleted])


def _tau(law, spec, t=F(0)):
    q, u, v = spec
    total = F(0)
    for i, weight in enumerate(q):
        total += weight * _div(_prod([_cell(law, c, t) for c in u[i]]),
                               _prod([_cell(law, c, t) for c in v[i]]))
    return total


def _rate(law, spec):
    """The rate by the per-cell product-and-quotient rule."""
    q, u, v = spec
    total = F(0)
    for i, weight in enumerate(q):
        a = [_cell(law, c) for c in u[i]]
        ad = [_cell_score(law, c) for c in u[i]]
        c = [_cell(law, c) for c in v[i]]
        cd = [_cell_score(law, c) for c in v[i]]
        num, den = _prod(a), _prod(c)
        numd = sum((_cof(a, j) * ad[j] for j in range(len(a))), F(0))
        dend = sum((_cof(c, k) * cd[k] for k in range(len(c))), F(0))
        total += weight * _div(numd * den - num * dend, den * den)
    return total


def _rep(law, spec, *, cofactor="delete", sign=-1, weights=None,
         denominator=True):
    """Per-atom representer value; the keywords are the wrong mechanisms."""
    q, u, v = spec
    table = weights if weights is not None else q
    out = [F(0)] * _ATOMS
    for i in range(len(q)):
        a = [_cell(law, cc) for cc in u[i]]
        c = [_cell(law, cc) for cc in v[i]]
        num, den = _prod(a), _prod(c)
        for atom in range(_ATOMS):
            upper = F(0)
            for j, (index, f) in enumerate(u[i]):
                if cofactor == "delete":
                    factor = _cof(a, j)
                elif cofactor == "full":
                    factor = num
                else:
                    factor = _div(num, a[j])
                if atom in index:
                    upper += factor * f[atom]
            lower = F(0)
            for k, (index, f) in enumerate(v[i]):
                if atom in index:
                    lower += _cof(c, k) * f[atom]
            term = upper
            if denominator:
                term += sign * _div(num, den) * lower
            out[atom] += _div(table[i], den) * term
    return out


def _centered(law, spec, phi):
    q, u, v = spec
    degree = F(len(u[0]) - len(v[0]))
    constant = degree * _tau(law, spec)
    return [value - constant for value in phi]


def _pair(law, phi):
    return sum((law[a] * phi[a] * _SCORE[a] for a in range(_ATOMS)), F(0))


def _mean(law, phi):
    return sum((law[a] * phi[a] for a in range(_ATOMS)), F(0))


def _accepted_single_factor(law):
    """The accepted selected-residual representer, written independently."""
    q, u, v = _SPEC1
    out = [F(0)] * _ATOMS
    for i in range(len(q)):
        index, _f = v[i][0]
        mass = _cell(law, v[i][0])
        mid = _div(_cell(law, u[i][0]), mass)
        for atom in index:
            out[atom] += _div(q[i], mass) * _I[atom] * (_Y[atom] - mid)
    return out


def test_exact_rational_weight_discriminators():
    uniform = (F(1, 6),) * 6
    nu = tuple(F(a, 12) for a in (2, 3, 1, 2, 3, 1))
    assert sum(uniform) == sum(nu) == 1
    assert sum(_Q) == 1 and sum(_SPEC1[0]) == 1
    # Mean zero under `uniform` only. Mean zero is needed for probability-path
    # legality and for recentring, NOT for the raw derivative identity, so the
    # raw identity must hold under both laws.
    assert sum(a * b for a, b in zip(uniform, _SCORE)) == 0
    assert sum(a * b for a, b in zip(nu, _SCORE)) != 0

    # ---- Structural nondegeneracy of the SPECIFICATION itself. -------------
    # Two moving numerator factors and one moving denominator factor, so the
    # product rule is genuinely exercised and the homogeneity degree is not 0.
    assert len(_U[0]) == len(_U[1]) == 2 and len(_V[0]) == len(_V[1]) == 1
    degree = F(len(_U[0]) - len(_V[0]))
    assert degree == 1 and degree != 0
    # Both numerator factors of cell 1 genuinely move, and both denominators
    # genuinely move, so no influence term is vacuously zero.
    assert _cell_score(uniform, _U[1][0]) != 0
    assert _cell_score(uniform, _U[1][1]) != 0
    assert _cell_score(uniform, _V[0][0]) != 0
    assert _cell_score(uniform, _V[1][0]) != 0
    # Cell 0's first numerator factor is 2 p_0 - 2 p_1. It vanishes
    # under the uniform law; the second law has p_0=2/12, p_1=3/12,
    # so its independently calculated value is 4/12 - 6/12 = -1/6.
    assert F(2) * uniform[0] - F(2) * uniform[1] == 0
    assert F(2) * nu[0] - F(2) * nu[1] == F(-1, 6)
    assert _cell(uniform, _U[0][0]) == 0
    assert _cell(nu, _U[0][0]) == F(-1, 6)

    for law in (uniform, nu):
        phi = _rep(law, _SPEC)
        rate = _rate(law, _SPEC)

        # ---- NONDEGENERACY: the functional is NOT affine in the path time.
        # The functional must not be exactly affine in t, otherwise the secant
        # is exact and the convergence assertion below is vacuous. This second
        # difference asserts it is not.
        step = F(1, 10)
        second = (_tau(law, _SPEC, 2 * step) - 2 * _tau(law, _SPEC, step)
                  + _tau(law, _SPEC))
        assert second != 0

        # ---- Two independent routes to the rate agree exactly.
        assert _pair(law, phi) == rate

        # ---- The EXACT baseline mean of the raw representer, and the fact
        # that it is NOT zero here.
        assert _mean(law, phi) == degree * _tau(law, _SPEC)
        assert _mean(law, phi) != 0

        # ---- The recentred representer is centered under both laws, and
        # reproduces the rate exactly when the score is mean zero.
        centered = _centered(law, _SPEC, phi)
        assert _mean(law, centered) == 0
        if sum(a * b for a, b in zip(law, _SCORE)) == 0:
            assert _pair(law, centered) == rate
        else:
            assert _pair(law, centered) != rate

        # ---- The exact secant converges to the rate at first order.
        errs = []
        for k in (1, 2, 3, 4, 5):
            step = F(1, 10 ** k)
            errs.append(abs(_div(_tau(law, _SPEC, step) - _tau(law, _SPEC),
                                 step) - rate))
        assert errs[0] != 0
        assert all(errs[j + 1] < errs[j] for j in range(len(errs) - 1))
        assert errs[-1] * 10 ** 3 < errs[0]

        # ---- Mechanism discriminators, each a wrong cofactor, a wrong sign,
        # a deleted influence or a permuted table.
        assert _pair(law, _rep(law, _SPEC, cofactor="full")) != rate
        quotient_pair = _pair(law, _rep(law, _SPEC, cofactor="quotient"))
        if law == uniform:
            assert quotient_pair != rate
        else:
            # The quotient and deleted cofactors agree when this numerator
            # factor is nonzero; nu is a wrong-law control, not that mutant's
            # zero-factor witness.
            assert quotient_pair == rate
        assert _pair(law, _rep(law, _SPEC, sign=1)) != rate
        assert _pair(law, _rep(law, _SPEC, denominator=False)) != rate
        assert _pair(law, _rep(law, _SPEC,
                               weights=(F(1, 3), F(2, 3)))) != rate
        # The quotient mutant is distinguished only on the uniform zero cell.
        if law == uniform:
            assert _rep(law, _SPEC, cofactor="quotient") != _rep(law, _SPEC)
        else:
            assert _rep(law, _SPEC, cofactor="quotient") == _rep(law, _SPEC)

    # ---- The two laws give genuinely different values and rates, so a
    # wrong-law mutation is discriminated rather than silently accepted.
    assert _tau(uniform, _SPEC) == F(4, 9)
    assert _rate(uniform, _SPEC) == F(-1, 3)
    assert _mean(uniform, _rep(uniform, _SPEC)) == F(4, 9)
    assert _tau(nu, _SPEC) != _tau(uniform, _SPEC)
    assert _rate(nu, _SPEC) != _rate(uniform, _SPEC)

    # ---- The single-factor specialization: `p - r = 0`, the raw representer
    # is already centered, and it equals the accepted selected residual.
    one = _SPEC1
    assert len(one[1][0]) == len(one[2][0]) == 1
    phi1 = _rep(uniform, one)
    assert phi1 == _accepted_single_factor(uniform)
    assert _mean(uniform, phi1) == 0
    assert _mean(uniform, phi1) == F(len(one[1][0]) - len(one[2][0])) * _tau(
        uniform, one)
    assert _pair(uniform, phi1) == _rate(uniform, one)
    # It is not the zero functional, so the agreement is not vacuous.
    assert _tau(uniform, one) == F(2, 3)
    assert any(value != 0 for value in phi1)


@pytest.fixture(scope="module")
def rational_weight_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("rational_weight").resolve()
    report = {"scope": "RATIONAL_WEIGHT_SOURCE_DERIVATIVE_ONLY",
              "original_source_cases_accepted": [], "complete": False,
              "compiled_external_dependencies_authenticated": False,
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
    assert _digest(sources[-1]) == _PIN, "rational weight helper source drift"
    assert _digest(sources[-2]) == _SELECTED, "reused selected helper drift"
    assert _digest(sources[-3]) == _LITERAL, "reused literal helper drift"
    contract = root / "RationalWeightContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "RationalWeightAudit.lean"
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
        assert not (entry / "AutoEIF" / f"{_H}.olean").exists()
    opts = {"lean_path": path, "boundary": boundary, "report": report}
    for source in sources:
        _compile(root, source, label=source.stem, timeout=1800, **opts)
    _compile(root, contract, label="contract", timeout=900, **opts)
    audited = _compile(root, audit, label="audit", timeout=900, **opts)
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
def test_real_lean_rational_weight_contract(rational_weight_kernel, mutation):
    root, positive, original_opts = rational_weight_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1, mutation
    assert after != before
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"RationalWeightMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    opts = {**original_opts, "report": report}
    label = f"mutation_{mutation}"
    report.update(complete=False, mutation=mutation)
    try:
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1"):
            _compile(root, source, label=label, timeout=900, **opts)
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
