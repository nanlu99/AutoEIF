"""Finite-depth nested selected source derivative only; needs the pinned Lean environment."""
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
_H = "NestedSelectedChild"
_N = "AutoEIF.NestedSelectedChildContract"
#: SHA-256 of lean/proofs/NestedSelectedChild.lean. A change to the module must change
#: this pin; an unexplained move means drift. A placeholder must never pass.
_PIN = "10516978b5a94c53b46217f18f4076d7958d9453048af2133f358bb09d61466b"
#: sha256 of the accepted kernel this file imports, pinned so a silent edit of
#: the accepted kernel cannot be absorbed by the nested layer.
_KERNEL = "e3706723e2ae69801382bd75c352c24aa9e036da89d4304278376104ed2af916"
_LITERAL = "c4dbc5f9aa508edee25b32b32fa3018c5c9276ec478d3ac19ce510830700b187"
_MODULES = (*_DEPENDENCIES, "FixedSelectedCoordinatePath",
            "LiteralFixedReferenceSource", "SelectedReferenceGradient", _H)

# ---------------------------------------------------------------------------
# The functional and the representer, spelled out at depth two INDEPENDENTLY of
# the proof file's definitions, so a mutation of either text must be rejected by
# the kernel on a type mismatch rather than absorbed by a definition. Every
# bound variable is distinct so that each mutation target occurs exactly once.
# ---------------------------------------------------------------------------

#: The functional along the path. The INNER mean is evaluated at the PATH
#: measure, which is the whole point: it moves.
_FUN = """∑ i, q i *
        ((∫ ω in S 1 i, I 1 ω *
            (∑ j, (S 0 j).indicator (fun _ =>
                (∫ ζ in S 0 j, I 0 ζ * g ζ ∂(affinePath P s t)) /
                  (∫ ζ in S 0 j, I 0 ζ ∂(affinePath P s t))) ω)
            ∂(affinePath P s t)) /
          (∫ ω in S 1 i, I 1 ω ∂(affinePath P s t)))"""

#: The inner mean at the BASELINE law, as a function of the point `x`.
_M1 = """(∑ b, (S 0 b).indicator (fun _ =>
                (∫ η in S 0 b, I 0 η * g η ∂P) / (∫ η in S 0 b, I 0 η ∂P)) x)"""

#: The outermost cell's selected mean of that inner mean, at the baseline law.
_R1 = """((∫ ζ in S 1 i, I 1 ζ *
                (∑ c, (S 0 c).indicator (fun _ =>
                  (∫ θ in S 0 c, I 0 θ * g θ ∂P) / (∫ θ in S 0 c, I 0 θ ∂P)) ζ) ∂P) /
              (∫ ζ in S 1 i, I 1 ζ ∂P))"""

#: The selected overlap mass that carries the inner level's rate outward. This
#: factor is the new content of the nested step: without it the representer is the fixed-outcome
#: kernel's, which is wrong as soon as the inner mean moves.
_OVER = """(∫ ξ in S 1 i ∩ S 0 j, I 1 ξ ∂P)"""

#: The inner level's own representer.
_PHI0 = """((1 / (∫ ρ in S 0 j, I 0 ρ ∂P)) *
                (S 0 j).indicator (fun y => I 0 y *
                  (g y - (∫ κ in S 0 j, I 0 κ * g κ ∂P) /
                    (∫ κ in S 0 j, I 0 κ ∂P))) ω)"""

#: The inner residual, isolated so it can be deleted or sign reversed.
_RESID0 = """(g y - (∫ κ in S 0 j, I 0 κ * g κ ∂P) /
                    (∫ κ in S 0 j, I 0 κ ∂P))"""

#: The telescoping representer: outer selected residual, plus the inner level's
#: representer carried out by the selected overlap mass.
_REP = ("""∑ i, q i * ((1 / (∫ ζ in S 1 i, I 1 ζ ∂P)) *
          ((S 1 i).indicator (fun x => I 1 x *
              (""" + _M1 + """ -
                """ + _R1 + """)) ω
            + ∑ j, """ + _OVER + """ *
                """ + _PHI0 + """))""")

_CONTRACT = r"""import AutoEIF.NestedSelectedChild

open MeasureTheory
open AutoEIF.CondExpPath
open AutoEIF.SelectedReferenceGradient
open AutoEIF.NestedSelectedChild

namespace AutoEIF.NestedSelectedChildContract

variable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}

/-- Independent statement of the depth-two nested source derivative. The inner
selected mean is a function of the ARGUMENT measure at every path time. -/
theorem derivative (P ν : Measure Ω) [IsProbabilityMeasure P]
    (e : Equiv.Perm (Fin n)) (q : Fin n → ℝ) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g s : Ω → ℝ) (M : ℝ)
    (hq : ∀ i, 0 ≤ q i) (hS : ∀ k i, MeasurableSet (S k i))
    (hI : ∀ k, Measurable (I k)) (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1)
    (hg : Measurable g) (hIg : Integrable (fun ω => I 0 ω * g ω) P)
    (hinner : ∀ j, (∫ ω in S 0 j, I 0 ω ∂P) ≠ 0)
    (htop : ∀ i, 0 < q i → (∫ ω in S 1 i, I 1 ω ∂P) ≠ 0)
    (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M) :
    HasDerivAt
      (fun t => @@FUN@@)
      (∫ ω, (@@REP@@) * s ω ∂P) 0 := by
  have h := hasDerivAt_nestedSelectedMean P hq hS hI hIb hg hIg hM hs hsb (0 + 1)
    (fun k hk i => Or.inl (by
      have hk0 : k = 0 := Nat.lt_one_iff.mp (by simpa using hk)
      subst hk0
      exact hinner i))
    (fun i hqi => htop i hqi)
  exact h

/-- Independent statement of representer centering at depth two. -/
theorem centering (P ν : Measure Ω) [IsProbabilityMeasure P]
    (e : Equiv.Perm (Fin n)) (q : Fin n → ℝ) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ)
    (hS : ∀ k i, MeasurableSet (S k i)) (hI : ∀ k, Measurable (I k))
    (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1) (hg : Measurable g)
    (hIg : Integrable (fun ω => I 0 ω * g ω) P) :
    (∫ a, (∑ u, q u * ((1 / (∫ v in S 1 u, I 1 v ∂P)) *
      ((S 1 u).indicator (fun z => I 1 z *
          ((∑ d, (S 0 d).indicator (fun _ =>
              (∫ r in S 0 d, I 0 r * g r ∂P) / (∫ r in S 0 d, I 0 r ∂P)) z) -
            ((∫ v in S 1 u, I 1 v *
                (∑ f, (S 0 f).indicator (fun _ =>
                  (∫ x in S 0 f, I 0 x * g x ∂P) / (∫ x in S 0 f, I 0 x ∂P)) v) ∂P) /
              (∫ v in S 1 u, I 1 v ∂P)))) a
        + ∑ m, (∫ p in S 1 u ∩ S 0 m, I 1 p ∂P) *
            ((1 / (∫ o in S 0 m, I 0 o ∂P)) *
              (S 0 m).indicator (fun w => I 0 w *
                (g w - (∫ l in S 0 m, I 0 l * g l ∂P) /
                  (∫ l in S 0 m, I 0 l ∂P))) a)))) ∂P) = 0 := by
  have h := integral_nestedSelectedGradient_eq_zero P q hS hI hIb hg hIg (0 + 1)
  exact h

/-- Independent statement that on a level whose cells are pairwise disjoint the
recursion's pointwise value is the containing cell's selected mean. This is
what makes the per-level residual in the representer the published difference
of consecutive sequential means. -/
theorem inner_cell_value (μ ν : Measure Ω) (e : Equiv.Perm (Fin n))
    (S : ℕ → Fin n → Set Ω) (I : ℕ → Ω → ℝ) (g : Ω → ℝ) (k : ℕ) (i : Fin n)
    (hdisj : ∀ j, j ≠ i → Disjoint (S k i) (S k j)) (ω : Ω) (hω : ω ∈ S k i) :
    (∑ j, (S k j).indicator (fun _ =>
        (∫ ζ in S k j, I k ζ * nestedMean μ S I g k ζ ∂μ) /
          (∫ ζ in S k j, I k ζ ∂μ)) ω)
      = (∫ ζ in S k i, I k ζ * nestedMean μ S I g k ζ ∂μ) /
          (∫ ζ in S k i, I k ζ ∂μ) := by
  have h := nestedMean_succ_on_cell μ S I g k hdisj hω
  exact h

end AutoEIF.NestedSelectedChildContract
""".replace("@@FUN@@", _FUN).replace("@@REP@@", _REP)

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "setIntegral_mul_indicator_sum",
    "indicator_mul_eq",
    "abs_sub_le_add",
    "affinePath_zero",
    "measurable_nestedMean",
    "abs_nestedMean_succ_le",
    "integrable_selector_mul_nestedMean",
    "nestedMean_succ_on_cell",
    "integrable_nestedGradientTerm_mul",
    "integral_nestedGradientTerm_mul",
    "cellRate_one",
    "integral_nestedSelectedGradient_mul",
    "integral_nestedSelectedGradient_eq_zero",
    "hasDerivAt_setIntegral_nestedMean",
    "hasDerivAt_nestedSelectedMean",
    "nestedSelectedMean_legal_bridge",
    "nestedSelectedGradient_memLp",
)) + tuple(f"{_N}.{x}" for x in ("derivative", "centering", "inner_cell_value"))

_AUDIT = "import NestedSelectedChildContract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"

# Each mutation changes the intended mechanism and stays well formed, so the
# kernel must reject it on a type mismatch rather than on a name or parse error.
_MUTATIONS = {
    # The new content: delete the carried inner rate and the representer
    # degenerates to the accepted fixed-outcome kernel's.
    "zeroed_nested_cross_term": (
        _REP, _REP.replace(_OVER, "((0 : ℝ))")),
    # Freeze the inner sequential mean at the baseline law: exactly the error
    # the nested primitive exists to rule out.
    "frozen_inner_mean": (
        _FUN, _FUN.replace(
            """(∫ ζ in S 0 j, I 0 ζ * g ζ ∂(affinePath P s t)) /
                  (∫ ζ in S 0 j, I 0 ζ ∂(affinePath P s t))""",
            """(∫ ζ in S 0 j, I 0 ζ * g ζ ∂P) /
                  (∫ ζ in S 0 j, I 0 ζ ∂P)""")),
    # Measure the overlap with the wrong level's selector.
    "wrong_level_selector_in_overlap": (
        _REP, _REP.replace(_OVER, """(∫ ξ in S 1 i ∩ S 0 j, I 0 ξ ∂P)""")),
    # Drop the outer cell from the overlap: the accumulated weight is then the
    # inner cell mass instead of the overlap mass.
    "dropped_outer_cell_in_overlap": (
        _REP, _REP.replace(_OVER, """(∫ ξ in S 0 j, I 1 ξ ∂P)""")),
    # Permute which inner cell is carried into which outer cell.
    "permuted_inner_index_in_overlap": (
        _REP, _REP.replace(_OVER, """(∫ ξ in S 1 i ∩ S 0 (e j), I 1 ξ ∂P)""")),
    # Delete the inner selected residual.
    "deleted_inner_residual": (
        _REP, _REP.replace(_RESID0, "(g y)")),
    # Reverse the sign of the outer selected residual.
    "sign_reversed_outer_residual": (
        _REP, _REP.replace(_M1 + """ -
                """ + _R1, _R1 + """ -
                """ + _M1)),
    # Centre the inner residual on the UNSELECTED cell mean.
    "unselected_inner_mean": (
        _REP, _REP.replace("I 0 κ * g κ ∂P", "g κ ∂P")),
    # Differentiate along a path built from a different baseline law.
    "wrong_argument_law": (
        _FUN, _FUN.replace("(∫ ω in S 1 i, I 1 ω ∂(affinePath P s t))",
                           "(∫ ω in S 1 i, I 1 ω ∂(affinePath ν s t))")),
}

# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rational arithmetic, no AutoEIF code, no
# floats, and no shared helper with the compiler or with the Lean proof. The
# recursion is re-implemented here from the written definition, including the
# INDICATOR-SUM convention and Lean's totalized division.
# ---------------------------------------------------------------------------

#: Nine atoms. Innermost cell index, middle cell index, inner selector, middle
#: selector, outcome.
_C0 = (0, 0, 1, 1, 2, 2, 3, 3, 0)
_C1 = (0, 0, 0, 0, 1, 1, 1, 1, 0)
_I0 = (1, 1, 1, 1, 1, 1, 1, 1, 0)
_I1 = (1, 0, 1, 1, 1, 1, 1, 0, 1)
_Y = (F(2), F(6), F(1), F(5), F(3), F(9), F(4), F(10), F(50))
#: Mean zero under the uniform law, and chosen so that NO level's ratio is
#: constant in the path time: see `test_exact_nested_derivative`.
_SCORE = (F(1), F(-3), F(2), F(-1), F(1), F(-2), F(3), F(-2), F(1))
_M = len(_Y)

#: Four innermost cells, each carrying two selected atoms with distinct
#: outcomes so that its mean genuinely MOVES with the law. Atom 8 is listed,
#: unselected at the inner level and selected at the middle one.
_CELLS0 = tuple(frozenset(a for a in range(_M) if _C0[a] == c) for c in range(4))
#: Two nonempty middle cells, each containing two innermost cells so that the
#: middle residual is not identically zero, plus two EMPTY listed cells.
_CELLS1 = (frozenset(a for a in range(_M) if _C1[a] == 0),
           frozenset(a for a in range(_M) if _C1[a] == 1),
           frozenset(), frozenset())
#: One outermost cell equal to the whole space with the constant selector:
#: this is the instance in which the outer expectation itself moves.
_CELLS2 = (frozenset(range(_M)), frozenset(), frozenset(), frozenset())
_I2 = (1,) * _M

_LEVEL0 = (_CELLS0, _I0)
_LEVEL1 = (_CELLS1, _I1)
_LEVEL2 = (_CELLS2, _I2)

#: Fixed tables. Depth two weights the two nonempty middle cells; depth three
#: weights the single outermost cell.
_Q1 = (F(2, 3), F(1, 3), F(0), F(0))
_Q2 = (F(1), F(0), F(0), F(0))


def _div(a, b):
    """Lean's totalized real division: x / 0 = 0."""
    return a / b if b else F(0)


def _tilt(law, t):
    return tuple(p * (1 + t * sc) for p, sc in zip(law, _SCORE))


def _mass(law, cell, sel):
    return sum((law[a] * sel[a] for a in cell), F(0))


def _weighted(law, cell, sel, val):
    return sum((law[a] * sel[a] * val[a] for a in cell), F(0))


def _lift(cells, ratios):
    """The indicator SUM, exactly as the recursion is written."""
    out = [F(0)] * _M
    for cell, r in zip(cells, ratios):
        for a in cell:
            out[a] += r
    return out


def _nested(law, levels):
    """Per-atom value of the nested object after applying `levels`."""
    val = list(_Y)
    for cells, sel in levels:
        ratios = [_div(_weighted(law, c, sel, val), _mass(law, c, sel)) for c in cells]
        val = _lift(cells, ratios)
    return val


def _target(law, levels, top, q):
    """The functional, written exactly as it reads, at the given law."""
    val = _nested(law, levels)
    cells, sel = top
    return sum((q[i] * _div(_weighted(law, cells[i], sel, val),
                            _mass(law, cells[i], sel))
                for i in range(len(cells))), F(0))


def _target_frozen(law, levels, top, q, base):
    """The same functional with every inner level FROZEN at `base`. This is the
    object the accepted fixed-outcome kernel differentiates; it is a different
    functional and must have a different derivative."""
    val = _nested(base, levels)
    cells, sel = top
    return sum((q[i] * _div(_weighted(law, cells[i], sel, val),
                            _mass(law, cells[i], sel))
                for i in range(len(cells))), F(0))


def _rate(law, levels, top, q, carry=True):
    """The rate by the per-level quotient rule, propagated outward.
    `carry=False` drops the inherited inner rates, i.e. pretends the inner
    means are frozen."""
    val = list(_Y)
    prev_rates = prev_cells = None
    for cells, sel in levels + [top]:
        masses = [_mass(law, c, sel) for c in cells]
        nums = [_weighted(law, c, sel, val) for c in cells]
        dmass = [sum((law[a] * sel[a] * _SCORE[a] for a in c), F(0)) for c in cells]
        dnum = []
        for i, cell in enumerate(cells):
            d = sum((law[a] * sel[a] * val[a] * _SCORE[a] for a in cell), F(0))
            if carry and prev_rates is not None:
                for j, inner in enumerate(prev_cells):
                    d += _mass(law, cell & inner, sel) * prev_rates[j]
            dnum.append(d)
        rates = [_div(dnum[i] * masses[i] - nums[i] * dmass[i], masses[i] ** 2)
                 for i in range(len(cells))]
        val = _lift(cells, [_div(nums[i], masses[i]) for i in range(len(cells))])
        prev_rates, prev_cells = rates, cells
    return sum((q[i] * prev_rates[i] for i in range(len(q))), F(0))


def _representer(law, levels, top, q, carry=True, selected=True):
    """Per-atom telescoping representer, built by the same recursion as the
    Lean definition. `carry=False` deletes the inherited inner terms;
    `selected=False` centres the inner residual on the UNSELECTED cell mean."""
    val = list(_Y)
    prev_phi = prev_cells = None
    for cells, sel in levels + [top]:
        masses = [_mass(law, c, sel) for c in cells]
        nums = [_weighted(law, c, sel, val) for c in cells]
        if selected:
            centres = [_div(nums[i], masses[i]) for i in range(len(cells))]
        else:
            centres = [_div(_weighted(law, c, (1,) * _M, val),
                            _mass(law, c, (1,) * _M)) for c in cells]
        phi = []
        for i, cell in enumerate(cells):
            term = [F(0)] * _M
            for a in cell:
                term[a] += sel[a] * (val[a] - centres[i])
            if carry and prev_phi is not None:
                for j, inner in enumerate(prev_cells):
                    overlap = _mass(law, cell & inner, sel)
                    if overlap:
                        for a in range(_M):
                            term[a] += overlap * prev_phi[j][a]
            inv = _div(F(1), masses[i])
            phi.append([inv * x for x in term])
        val = _lift(cells, [_div(nums[i], masses[i]) for i in range(len(cells))])
        prev_phi, prev_cells = phi, cells
    return [sum((q[i] * prev_phi[i][a] for i in range(len(q))), F(0))
            for a in range(_M)]


def _pairing(law, phi):
    return sum((p * f * sc for p, f, sc in zip(law, phi, _SCORE)), F(0))


def _mean(law, phi):
    return sum((p * f for p, f in zip(law, phi)), F(0))


def _secant(law, levels, top, q, h):
    return _div(_target(_tilt(law, h), levels, top, q)
                - _target(law, levels, top, q), h)


def test_exact_nested_derivative():
    """Two independent routes to the rate at depth two and depth three, with an
    explicit NONDEGENERACY assertion. The data must not make the functional exactly
    affine in the path time: the secant would then be exact and the convergence check
    would assert nothing. The secant error is asserted to be STRICTLY POSITIVE at
    every step size."""
    p = (F(1, 9),) * _M
    nu = tuple(F(a, 12) for a in (2, 1, 2, 1, 1, 2, 1, 1, 1))
    assert sum(p) == sum(nu) == 1
    assert sum(_Q1) == sum(_Q2) == 1
    # Mean zero under p, NOT under nu. Mean zero is needed for probability-path
    # legality, not for the derivative identity, so the identity holds for both.
    assert sum(a * b for a, b in zip(p, _SCORE)) == 0
    assert sum(a * b for a, b in zip(nu, _SCORE)) != 0
    # Listed-but-empty middle and outermost cells carry zero weight and zero
    # selected mass at once, exercising the totalized-division branch.
    assert _CELLS1[2] == frozenset() and _Q1[2] == 0
    assert _CELLS2[1] == frozenset() and _Q2[1] == 0
    assert _div(F(1), F(0)) == 0

    cases = (("depth2", [_LEVEL0], _LEVEL1, _Q1, F(40, 9), F(-413, 108)),
             ("depth3", [_LEVEL0, _LEVEL1], _LEVEL2, _Q2, F(257, 54),
              F(-2575, 648)))

    for name, levels, top, q, value, rate in cases:
        # Hand-computed anchors.
        assert _target(p, levels, top, q) == value, name
        assert _rate(p, levels, top, q) == rate, name
        for law in (p, nu):
            phi = _representer(law, levels, top, q)
            exact = _rate(law, levels, top, q)
            # The two independent routes agree exactly.
            assert _pairing(law, phi) == exact, name
            # The representer is centred under its own law.
            assert _mean(law, phi) == 0, name
            # It vanishes where no listed cell with weight reaches, and on the
            # atoms every level's selector rejects.
            for a in range(_M):
                if top[1][a] == 0 and all(lv[1][a] == 0 for lv in levels):
                    assert phi[a] == 0, name
            # NONDEGENERACY. The functional is not affine in t, so the exact
            # secant is never equal to the rate, and the error must shrink at
            # first order rather than be identically zero.
            errs = []
            for k in (1, 2, 3, 4, 5):
                h = F(1, 10 ** k)
                err = abs(_secant(law, levels, top, q, h) - exact)
                assert err > 0, name
                errs.append(err)
            assert all(errs[j + 1] < errs[j] for j in range(len(errs) - 1)), name
            assert errs[-1] * 10 ** 3 < errs[0], name
            # The moving inner mean is load bearing: freezing it gives a
            # different functional with a different, independently computed
            # derivative, and the carried term is exactly the difference.
            frozen = _rate(law, levels, top, q, carry=False)
            assert frozen != exact, name
            fsec = _div(_target_frozen(_tilt(law, F(1, 10 ** 6)), levels, top, q, law)
                        - _target_frozen(law, levels, top, q, law), F(1, 10 ** 6))
            assert abs(fsec - frozen) < abs(fsec - exact), name
            # Discriminators: dropping the carried inner representer, and
            # centring the inner residual on the unselected mean, both move it.
            assert _pairing(law, _representer(law, levels, top, q,
                                              carry=False)) != exact, name
            assert _pairing(law, _representer(law, levels, top, q,
                                             selected=False)) != exact, name
        # The two laws give genuinely different values, so a wrong-law mutation
        # is discriminated rather than silently accepted.
        assert _target(nu, levels, top, q) != _target(p, levels, top, q), name
        assert _rate(nu, levels, top, q) != _rate(p, levels, top, q), name

    # Depth two with a permuted fixed table moves the rate: the weight-to-cell
    # association is not symmetric in the data.
    swapped = (F(1, 3), F(2, 3), F(0), F(0))
    assert _rate(p, [_LEVEL0], _LEVEL1, swapped) != _rate(p, [_LEVEL0], _LEVEL1, _Q1)


@pytest.fixture(scope="module")
def nested_selected_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("nested_selected").resolve()
    report = {"scope": "FINITE_DEPTH_NESTED_SELECTED_SOURCE_DERIVATIVE_ONLY",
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
    assert len(_PIN) == 64 and set(_PIN) <= set("0123456789abcdef"), \
        "the nested helper digest placeholder must be filled before running"
    (root / "AutoEIF").mkdir()
    sources = []
    for name in _MODULES:
        target = root / "AutoEIF" / f"{name}.lean"
        target.write_bytes((_REPO / "lean/proofs" / target.name).read_bytes())
        sources.append(target)
    assert _digest(sources[-1]) == _PIN, "nested selected helper source drift"
    assert _digest(sources[-2]) == _KERNEL, "accepted kernel source drift"
    assert _digest(sources[-3]) == _LITERAL, "reused literal helper source drift"
    contract = root / "NestedSelectedChildContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "NestedSelectedChildAudit.lean"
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
def test_real_lean_nested_selected_contract(nested_selected_kernel, mutation):
    root, positive, original_opts = nested_selected_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1
    assert after != before
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"NestedSelectedMutation_{mutation}.lean"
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
