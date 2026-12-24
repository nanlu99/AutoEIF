import AutoEIF.SelectedReferenceGradient

/-!
# Finite-depth nested selected conditional means, and their source derivative

## What this file adds to the fixed-weight kernel of `AutoEIF.SelectedReferenceGradient`

`AutoEIF.SelectedReferenceGradient` differentiates

  tau(mu) = sum_i q i * (int over S i of I * g dmu) / (int over S i of I dmu)

for a FIXED outcome function `g`. The present file removes exactly that
restriction: the inner object is itself allowed to be a selected
set-conditional mean, recursively, to any FINITE depth. Concretely, on a
finite family of measurable cells per level,

  m_0        = g                                   (the fixed outcome)
  m_{k+1}(w) = sum_i 1[w in S k i] *
                 (int over S k i of I k * m_k dmu) / (int over S k i of I k dmu)

and the functional differentiated is

  tau_K(mu) = sum_i q i * (int over S K i of I K * m_K dmu)
                        / (int over S K i of I K dmu).

Depth `K` is a natural number, the cell families are finite, and the index
`k` counts distance from the fixed outcome: `S 0` is the innermost family and
`S K` the outermost one carrying the fixed weights. Nothing below mentions a
compiler candidate, an IR input or a candidate-correctness assumption.

## Why the composition is NOT a weighted sum of affine ratios

Expanding `m_{k+1}` inside a level-`(k+1)` numerator on a finite law gives

  int over C of I_{k+1} * m_{k+1} dmu_t
      = sum_i r_{k,i}(t) * (int over (C cap S k i) of I_{k+1} dmu_t),

where `r_{k,i}(t)` is itself a ratio of two affine functions of `t`. The
product of an affine function with a ratio of affine functions is NOT affine,
and the sum over `i` has a common denominator equal to the PRODUCT of the
level-`k` cell denominators. So the level-`(k+1)` numerator is a rational
function of `t` of degree growing with the number of cells, and the fixed-weight
kernel's scalar primitive `hasDerivAt_sum_affine_ratio` does not apply: its
hypothesis `numerator and denominator affine in t` is false here from depth
two onwards. This file therefore does NOT reduce the nested case to the
affine-ratio case.

What IS true, and is the whole mathematical content of the induction below, is
that the moving object is a FINITE system of scalar functions of `t` closed
under the operations whose derivatives are elementary: an affine function, a
quotient with nonvanishing denominator, a product, and a finite sum. The
derivative therefore propagates by the chain/quotient/product rules on a
finite-dimensional system, level by level, with NO differentiation under an
integral sign, no conditional-expectation version, no lifted law, no common
null set across path times and no dominated convergence argument. The ONE
measure-theoretic input is that a set integral along a bounded affine path is
affine in the path time, which is `setIntegral_affinePath_eq_add` from the
fixed-weight kernel and is reused rather than reproved, together with the
elementary expansion of a set integral of a finite indicator combination
(`setIntegral_mul_indicator_sum` below, the one general primitive added here).

## The representer

The derivative is identified with the `P`-pairing of an explicit representer
which is a TELESCOPING sum of per-level selected residuals:

  phi(w) = sum over levels k of
             (accumulated level-k weight at w) * I k w * (m_k w - m_{k+1} w),

where the accumulated weight at level `k` is a product of selected
overlap-mass over cell-mass factors inherited from the levels above, and is
constant on each level-`k` cell. The recursion `nestedGradientTerm` below is
this telescoping sum written so that it is defined by a single structural
recursion; `nestedGradientTerm_succ` exhibits one unrolling step, and
`nestedMean_succ_on_cell` is what turns the stored cell value
`cellRatio ... k i` into the pointwise value `m_{k+1} w` when a level's cells
are pairwise disjoint.

## Scope, and what is NOT claimed

* The weights `q` at the OUTERMOST level are FIXED. The marginal law of the
  outermost conditioning variable is therefore held frozen, exactly as in the
  fixed-weight kernel. In particular the derivative produced here carries NO
  outer-marginal residual term: if a target's outer expectation is taken under
  the moving law itself, that term is missing and must be supplied separately.
  The one-cell instance (`S K` a single cell equal to the whole space,
  `I K = 1`, `q = 1`) is how a moving outer expectation is recovered, and it
  is an instance of the theorem rather than an extra claim.
* No level is required to be a partition, to cover the space, to refine the
  level above it, or to come from a coordinate. Without pairwise disjointness
  `nestedMean` is the indicator SUM, which is the conditional mean only under
  disjointness and covering; identification of `nestedMean` with an iterated
  conditional expectation is therefore a separate statement and is provided
  only in the disjoint pointwise form `nestedMean_succ_on_cell`.
* Positivity of inner selected cell masses is a genuine hypothesis
  (`hinner`), weakened only by allowing an empty cell, which is how families
  of different sizes are listed in a single index type. It is ordinary
  statistical positivity for the listed cells, NOT a uniform lower bound on a
  selected overlap. Positivity at the outermost level is required only at
  indices of positive weight, as in the fixed-weight kernel.
* Selected denominators use Lean's totalized real division, so every statement
  below remains true where a cell mass vanishes, without thereby making an
  undefined conditional mean statistically legitimate there. Where that
  convention is load bearing it is flagged in the docstring of the statement.
* Nothing here is a statement about efficiency, tangent-space completeness,
  all-QMD transfer, causal identification, continuous coordinates, policy
  identification, change of measure between a density and point masses, or the
  correctness of any generated certificate; no downstream certificate
  is transferred by this file. A bounded mean-zero affine score, measurable
  bounded per-level selectors and an L1 innermost selected outcome are
  explicit hypotheses, not conveniences.

## STATUS

The file is compiled, and its contract checked by the Lean kernel, by
`tests/test_joined_nested_selected_child.py` (run with `REQUIRE_LEAN=1`).
-/

open MeasureTheory
open scoped ENNReal BigOperators

namespace AutoEIF.NestedSelectedChild

open AutoEIF.CondExpPath
open AutoEIF.SelectedReferenceGradient

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {n : ℕ}

/-! ### The nested object -/

/-- The backward recursion. `nestedMean mu S I g k` is the depth-`k` object:
depth `0` is the fixed outcome, and depth `k+1` wraps the depth-`k` object in
the level-`k` selected set-conditional mean. The cell families are indexed by
a single finite type; a level that lists fewer cells uses empty cells, which
contribute nothing because their indicator vanishes. -/
noncomputable def nestedMean (μ : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ) : ℕ → Ω → ℝ
  | 0 => g
  | (k + 1) => fun ω => ∑ i, (S k i).indicator
      (fun _ => (∫ ξ in S k i, I k ξ * nestedMean μ S I g k ξ ∂μ) /
        (∫ ξ in S k i, I k ξ ∂μ)) ω

/-- Selected mass of one cell. For an event indicator this is that cell's
selected probability. -/
noncomputable def cellMass (μ : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (k : ℕ) (i : Fin n) : ℝ :=
  ∫ ω in S k i, I k ω ∂μ

/-- Selected numerator of one cell at its own depth. -/
noncomputable def cellNum (μ : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ) (k : ℕ) (i : Fin n) : ℝ :=
  ∫ ω in S k i, I k ω * nestedMean μ S I g k ω ∂μ

/-- The value the recursion stores on one cell: the level-`k` selected mean of
the depth-`k` object. Uses Lean's zero-division convention (`x / 0 = 0`). -/
noncomputable def cellRatio (μ : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ) (k : ℕ) (i : Fin n) : ℝ :=
  cellNum μ S I g k i / cellMass μ S I k i

theorem nestedMean_zero (μ : Measure Ω) (S : ℕ → Fin n → Set Ω) (I : ℕ → Ω → ℝ)
    (g : Ω → ℝ) : nestedMean μ S I g 0 = g := rfl

theorem nestedMean_succ (μ : Measure Ω) (S : ℕ → Fin n → Set Ω) (I : ℕ → Ω → ℝ)
    (g : Ω → ℝ) (k : ℕ) (ω : Ω) :
    nestedMean μ S I g (k + 1) ω =
      ∑ i, (S k i).indicator (fun _ => cellRatio μ S I g k i) ω := rfl

/-- The functional: a FIXED-weight combination of the outermost selected means
of the depth-`K` nested object. The weights and every cell family are held
fixed; only the argument measure moves. -/
noncomputable def nestedSelectedMean (q : Fin n → ℝ) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ) (K : ℕ) (μ : Measure Ω) : ℝ :=
  ∑ i, q i * cellRatio μ S I g K i

/-- The functional is literally the fixed-weight kernel's functional
applied to the depth-`K` object at the outermost family. That kernel's
DERIVATIVE theorem does not apply, because `nestedMean μ ...` moves with `μ`;
only the value coincides. -/
theorem nestedSelectedMean_eq_weighted (q : Fin n → ℝ) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ) (K : ℕ) (μ : Measure Ω) :
    nestedSelectedMean q S I g K μ =
      weightedSelectedSetMean q (S K) (I K) (nestedMean μ S I g K) μ := rfl

/-! ### The rate system and the representer -/

/-- The derivative of a level-`k` selected numerator over an arbitrary
measurable cell, paired with an arbitrary bounded weight `w`. This is the
finite system the induction propagates: at depth `0` only the score term is
present, and at depth `k+1` the stored level-`k` cell values contribute their
own rates through the selected overlap masses. -/
noncomputable def nestedSetDrift (P : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g w : Ω → ℝ) : ℕ → Set Ω → ℝ
  | 0, C => ∫ ω in C, I 0 ω * g ω * w ω ∂P
  | (k + 1), C =>
      (∫ ω in C, I (k + 1) ω * nestedMean P S I g (k + 1) ω * w ω ∂P)
        + ∑ j, (∫ ω in C ∩ S k j, I (k + 1) ω ∂P) *
            ((nestedSetDrift P S I g w k (S k j) * (∫ ω in S k j, I k ω ∂P)
                - (∫ ω in S k j, I k ω * nestedMean P S I g k ω ∂P) *
                    (∫ ω in S k j, I k ω * w ω ∂P)) /
              (∫ ω in S k j, I k ω ∂P) ^ 2)

/-- The quotient-rule rate of one cell's stored value, paired with `w`. -/
noncomputable def cellRate (P : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g w : Ω → ℝ) (k : ℕ) (i : Fin n) : ℝ :=
  (nestedSetDrift P S I g w k (S k i) * cellMass P S I k i
      - cellNum P S I g k i * (∫ ω in S k i, I k ω * w ω ∂P)) /
    cellMass P S I k i ^ 2

theorem nestedSetDrift_zero (P : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g w : Ω → ℝ) (C : Set Ω) :
    nestedSetDrift P S I g w 0 C = ∫ ω in C, I 0 ω * g ω * w ω ∂P := rfl

/-- One unrolling step of the rate system, written through `cellRate`. -/
theorem nestedSetDrift_succ (P : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g w : Ω → ℝ) (k : ℕ) (C : Set Ω) :
    nestedSetDrift P S I g w (k + 1) C =
      (∫ ω in C, I (k + 1) ω * nestedMean P S I g (k + 1) ω * w ω ∂P)
        + ∑ j, (∫ ω in C ∩ S k j, I (k + 1) ω ∂P) * cellRate P S I g w k j := rfl

/-- The representer attached to one cell: its own selected residual plus, when
the cell is not innermost, the inherited representers of the level below,
weighted by the selected overlap masses. Unrolled, this is a telescoping sum
of per-level selected residuals with accumulated cell-mass weights. Each term
is divided by its own cell's selected mass under the totalized convention, so
a massless cell contributes zero. -/
noncomputable def nestedGradientTerm (P : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ) : (k : ℕ) → Fin n → Ω → ℝ
  | 0, i => fun ω => (1 / cellMass P S I 0 i) *
      (S 0 i).indicator (fun x => I 0 x * (g x - cellRatio P S I g 0 i)) ω
  | (k + 1), i => fun ω => (1 / cellMass P S I (k + 1) i) *
      ((S (k + 1) i).indicator
          (fun x => I (k + 1) x *
            (nestedMean P S I g (k + 1) x - cellRatio P S I g (k + 1) i)) ω
        + ∑ j, (∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P) *
            nestedGradientTerm P S I g k j ω)

theorem nestedGradientTerm_zero (P : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ) (i : Fin n) (ω : Ω) :
    nestedGradientTerm P S I g 0 i ω = (1 / cellMass P S I 0 i) *
      (S 0 i).indicator (fun x => I 0 x * (g x - cellRatio P S I g 0 i)) ω := rfl

/-- The telescoping step made explicit. -/
theorem nestedGradientTerm_succ (P : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ) (k : ℕ) (i : Fin n) (ω : Ω) :
    nestedGradientTerm P S I g (k + 1) i ω = (1 / cellMass P S I (k + 1) i) *
      ((S (k + 1) i).indicator
          (fun x => I (k + 1) x *
            (nestedMean P S I g (k + 1) x - cellRatio P S I g (k + 1) i)) ω
        + ∑ j, (∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P) *
            nestedGradientTerm P S I g k j ω) := rfl

/-- The full representer at the outermost level, carrying the fixed weights. -/
noncomputable def nestedSelectedGradient (P : Measure Ω) (q : Fin n → ℝ)
    (S : ℕ → Fin n → Set Ω) (I : ℕ → Ω → ℝ) (g : Ω → ℝ) (K : ℕ) (ω : Ω) : ℝ :=
  ∑ i, q i * nestedGradientTerm P S I g K i ω

/-! ### Two general reusable primitives

Neither mentions a reference table, a level, a selector or a coordinate. -/

/-- A set integral of a bounded weight against a finite indicator combination
splits into the combination's coefficients times the selected overlap masses.
Stated for an arbitrary finite family and an arbitrary integrable weight, so
both the moving-measure expansion of a nested numerator and its baseline
counterpart are instances. No disjointness, covering or measurability of the
coefficients is used. -/
theorem setIntegral_mul_indicator_sum {μ : Measure Ω} {T : Fin n → Set Ω}
    (hT : ∀ j, MeasurableSet (T j)) {C : Set Ω} (hC : MeasurableSet C)
    {w : Ω → ℝ} (hw : Integrable w μ) (c : Fin n → ℝ) :
    (∫ ω in C, w ω * (∑ j, (T j).indicator (fun _ => c j) ω) ∂μ)
      = ∑ j, c j * ∫ ω in C ∩ T j, w ω ∂μ := by
  classical
  have hpt : (fun ω => w ω * (∑ j, (T j).indicator (fun _ => c j) ω))
      = fun ω => ∑ j, (T j).indicator (fun x => c j * w x) ω := by
    funext ω
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hm : ω ∈ T j
    · rw [Set.indicator_of_mem hm, Set.indicator_of_mem hm]; ring
    · rw [Set.indicator_of_notMem hm, Set.indicator_of_notMem hm]; ring
  rw [hpt, integral_finset_sum Finset.univ
    (fun j _ => ((hw.const_mul (c j)).indicator (hT j)).integrableOn)]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [setIntegral_indicator (hT j), integral_const_mul]

/-- An indicator factors through a product. Elementary, used wherever an
integrability claim has to pass an indicator across a weight. -/
theorem indicator_mul_eq {A : Set Ω} (f h : Ω → ℝ) :
    (fun ω => A.indicator f ω * h ω) = A.indicator (fun ω => f ω * h ω) := by
  funext ω
  by_cases hm : ω ∈ A
  · rw [Set.indicator_of_mem hm, Set.indicator_of_mem hm]
  · rw [Set.indicator_of_notMem hm, Set.indicator_of_notMem hm, zero_mul]

/-- Triangle inequality in the one form used below. Stated once so that no
proof re-derives it. -/
theorem abs_sub_le_add (a b : ℝ) : |a - b| ≤ |a| + |b| := by
  have h := abs_add_le a (-b)
  rwa [← sub_eq_add_neg, abs_neg] at h

/-- The affine path at time zero is the baseline law. Needed because the
quotient rule evaluates the moving numerator AT the base point, and that value
has to be recognised as a baseline integral. -/
theorem affinePath_zero (P : Measure Ω) (s : Ω → ℝ) : affinePath P s 0 = P := by
  have h : (fun ω => ENNReal.ofReal (1 + (0 : ℝ) * s ω)) = (1 : Ω → ℝ≥0∞) := by
    funext ω; simp
  rw [affinePath, h]
  exact withDensity_one

/-! ### Regularity of the nested object -/

theorem integrable_selector (μ : Measure Ω) [IsFiniteMeasure μ] {I : ℕ → Ω → ℝ}
    (hI : ∀ k, Measurable (I k)) (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1) (k : ℕ) :
    Integrable (I k) μ := by
  refine integrable_of_bounded (μ := μ)
    (hI k).stronglyMeasurable.aestronglyMeasurable (K := 1) ?_
  exact Filter.Eventually.of_forall fun ω => by
    rw [abs_of_nonneg (hIb k ω).1]; exact (hIb k ω).2

theorem measurable_nestedMean (μ : Measure Ω) {S : ℕ → Fin n → Set Ω}
    (hS : ∀ k i, MeasurableSet (S k i)) (I : ℕ → Ω → ℝ) {g : Ω → ℝ}
    (hg : Measurable g) : ∀ k, Measurable (nestedMean μ S I g k) := by
  intro k
  induction k with
  | zero => exact hg
  | succ k _ =>
    simp only [nestedMean]
    exact Finset.measurable_sum _ fun i _ => measurable_const.indicator (hS k i)

/-- From depth one on, the nested object is bounded by the sum of the absolute
stored cell values: there are finitely many cells and each contributes at most
its own value. The innermost outcome is NOT assumed bounded. -/
theorem abs_nestedMean_succ_le (μ : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ) (k : ℕ) (ω : Ω) :
    |nestedMean μ S I g (k + 1) ω| ≤ ∑ i, |cellRatio μ S I g k i| := by
  classical
  simp only [nestedMean_succ]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  by_cases hm : ω ∈ S k i
  · rw [Set.indicator_of_mem hm]
  · rw [Set.indicator_of_notMem hm, abs_zero]
    exact abs_nonneg _

theorem integrable_selector_mul_nestedMean (P : Measure Ω) [IsFiniteMeasure P]
    {S : ℕ → Fin n → Set Ω} (hS : ∀ k i, MeasurableSet (S k i)) {I : ℕ → Ω → ℝ}
    (hI : ∀ k, Measurable (I k)) (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1)
    {g : Ω → ℝ} (hg : Measurable g) (hIg : Integrable (fun ω => I 0 ω * g ω) P) :
    ∀ k, Integrable (fun ω => I k ω * nestedMean P S I g k ω) P := by
  intro k
  cases k with
  | zero => exact hIg
  | succ k =>
    refine integrable_of_bounded (μ := P)
      (((hI (k + 1)).mul
          (measurable_nestedMean P hS I hg (k + 1))).stronglyMeasurable.aestronglyMeasurable)
      (K := ∑ i, |cellRatio P S I g k i|) ?_
    refine Filter.Eventually.of_forall fun ω => ?_
    rw [abs_mul]
    have h1 : |I (k + 1) ω| ≤ 1 := by
      rw [abs_of_nonneg (hIb (k + 1) ω).1]; exact (hIb (k + 1) ω).2
    calc |I (k + 1) ω| * |nestedMean P S I g (k + 1) ω|
        ≤ 1 * |nestedMean P S I g (k + 1) ω| :=
          mul_le_mul_of_nonneg_right h1 (abs_nonneg _)
      _ = |nestedMean P S I g (k + 1) ω| := one_mul _
      _ ≤ ∑ i, |cellRatio P S I g k i| := abs_nestedMean_succ_le P S I g k ω

/-- On a level whose cells are pairwise disjoint, the recursion's value at a
point is the stored value of the cell containing it. This is the ONLY place
disjointness is used, and it is what licenses reading `nestedMean` as an
iterated conditional mean rather than as an indicator sum. -/
theorem nestedMean_succ_on_cell (μ : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (g : Ω → ℝ) (k : ℕ) {i : Fin n}
    (hdisj : ∀ j, j ≠ i → Disjoint (S k i) (S k j)) {ω : Ω} (hω : ω ∈ S k i) :
    nestedMean μ S I g (k + 1) ω = cellRatio μ S I g k i := by
  classical
  rw [nestedMean_succ, Finset.sum_eq_single i]
  · exact Set.indicator_of_mem hω _
  · intro j _ hji
    exact Set.indicator_of_notMem (Set.disjoint_left.mp (hdisj j hji) hω) _
  · intro hnot
    exact (hnot (Finset.mem_univ i)).elim

/-! ### The one computational lemma: the representer's pairing

Stated for an arbitrary bounded weight, so the path rate (weight `s`) and
centering (weight `1`) are both instances and neither is proved separately.
No positivity hypothesis is needed: at a massless cell both sides vanish under
the totalized convention, which is recorded here rather than hidden. -/

theorem integrable_nestedGradientTerm_mul (P : Measure Ω) [IsFiniteMeasure P]
    {S : ℕ → Fin n → Set Ω} (hS : ∀ k i, MeasurableSet (S k i)) {I : ℕ → Ω → ℝ}
    (hI : ∀ k, Measurable (I k)) (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1)
    {g : Ω → ℝ} (hg : Measurable g) (hIg : Integrable (fun ω => I 0 ω * g ω) P)
    {w : Ω → ℝ} {Mw : ℝ} (hw : Measurable w) (hwb : ∀ ω, |w ω| ≤ Mw) :
    ∀ (k : ℕ) (i : Fin n),
      Integrable (fun ω => nestedGradientTerm P S I g k i ω * w ω) P := by
  classical
  have hwnorm : ∀ᵐ ω ∂P, ‖w ω‖ ≤ Mw := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hwb
  have hwm : AEStronglyMeasurable w P := hw.stronglyMeasurable.aestronglyMeasurable
  intro k
  induction k with
  | zero =>
    intro i
    have hIgw : Integrable (fun ω => I 0 ω * g ω * w ω) P := hIg.mul_bdd hwm hwnorm
    have hIw : Integrable (fun ω => I 0 ω * w ω) P :=
      (integrable_selector P hI hIb 0).mul_bdd hwm hwnorm
    have he : (fun ω => nestedGradientTerm P S I g 0 i ω * w ω)
        = fun ω => (1 / cellMass P S I 0 i) *
            (S 0 i).indicator (fun x => I 0 x * g x * w x
              - cellRatio P S I g 0 i * (I 0 x * w x)) ω := by
      funext ω
      rw [nestedGradientTerm_zero]
      by_cases hm : ω ∈ S 0 i
      · rw [Set.indicator_of_mem hm, Set.indicator_of_mem hm]; ring
      · rw [Set.indicator_of_notMem hm, Set.indicator_of_notMem hm]; ring
    rw [he]
    exact ((hIgw.sub (hIw.const_mul _)).indicator (hS 0 i)).const_mul _
  | succ k ih =>
    intro i
    have hIw : Integrable (fun ω => I (k + 1) ω * w ω) P :=
      (integrable_selector P hI hIb (k + 1)).mul_bdd hwm hwnorm
    have hres : Integrable (fun ω => (I (k + 1) ω * nestedMean P S I g (k + 1) ω
        - cellRatio P S I g (k + 1) i * I (k + 1) ω) * w ω) P := by
      refine Integrable.mul_bdd ?_ hwm hwnorm
      exact (integrable_selector_mul_nestedMean P hS hI hIb hg hIg (k + 1)).sub
        ((integrable_selector P hI hIb (k + 1)).const_mul _)
    have h1 : Integrable (fun ω => (S (k + 1) i).indicator
        (fun x => I (k + 1) x *
          (nestedMean P S I g (k + 1) x - cellRatio P S I g (k + 1) i)) ω * w ω) P := by
      rw [indicator_mul_eq]
      refine Integrable.indicator ?_ (hS (k + 1) i)
      have he : (fun ω => I (k + 1) ω *
          (nestedMean P S I g (k + 1) ω - cellRatio P S I g (k + 1) i) * w ω)
          = fun ω => (I (k + 1) ω * nestedMean P S I g (k + 1) ω
            - cellRatio P S I g (k + 1) i * I (k + 1) ω) * w ω := by
        funext ω; ring
      rw [he]; exact hres
    have h2 : Integrable (fun ω => (∑ j, (∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P) *
        nestedGradientTerm P S I g k j ω) * w ω) P := by
      have he : (fun ω => (∑ j, (∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P) *
            nestedGradientTerm P S I g k j ω) * w ω)
          = fun ω => ∑ j, (∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P) *
              (nestedGradientTerm P S I g k j ω * w ω) := by
        funext ω
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [he]
      exact integrable_finset_sum Finset.univ fun j _ => (ih j).const_mul _
    have he : (fun ω => nestedGradientTerm P S I g (k + 1) i ω * w ω)
        = fun ω => (1 / cellMass P S I (k + 1) i) *
            ((S (k + 1) i).indicator
                (fun x => I (k + 1) x *
                  (nestedMean P S I g (k + 1) x - cellRatio P S I g (k + 1) i)) ω * w ω
              + (∑ j, (∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P) *
                  nestedGradientTerm P S I g k j ω) * w ω) := by
      funext ω
      rw [nestedGradientTerm_succ]; ring
    rw [he]
    exact (h1.add h2).const_mul _

/-- The representer's pairing with an arbitrary bounded weight, level by
level. This is the one computational lemma of the file. -/
theorem integral_nestedGradientTerm_mul (P : Measure Ω) [IsFiniteMeasure P]
    {S : ℕ → Fin n → Set Ω} (hS : ∀ k i, MeasurableSet (S k i)) {I : ℕ → Ω → ℝ}
    (hI : ∀ k, Measurable (I k)) (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1)
    {g : Ω → ℝ} (hg : Measurable g) (hIg : Integrable (fun ω => I 0 ω * g ω) P)
    {w : Ω → ℝ} {Mw : ℝ} (hw : Measurable w) (hwb : ∀ ω, |w ω| ≤ Mw) :
    ∀ (k : ℕ) (i : Fin n), (∫ ω, nestedGradientTerm P S I g k i ω * w ω ∂P)
      = cellRate P S I g w k i := by
  classical
  have hwnorm : ∀ᵐ ω ∂P, ‖w ω‖ ≤ Mw := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hwb
  have hwm : AEStronglyMeasurable w P := hw.stronglyMeasurable.aestronglyMeasurable
  intro k
  induction k with
  | zero =>
    intro i
    by_cases hD : cellMass P S I 0 i = 0
    · have hz : (fun ω => nestedGradientTerm P S I g 0 i ω * w ω) = fun _ => (0 : ℝ) := by
        funext ω
        rw [nestedGradientTerm_zero, hD]
        simp
      rw [hz, integral_zero]
      simp only [cellRate, hD]
      simp
    · have hIgw : Integrable (fun ω => I 0 ω * g ω * w ω) P := hIg.mul_bdd hwm hwnorm
      have hIw : Integrable (fun ω => I 0 ω * w ω) P :=
        (integrable_selector P hI hIb 0).mul_bdd hwm hwnorm
      have he : (fun ω => nestedGradientTerm P S I g 0 i ω * w ω)
          = fun ω => (1 / cellMass P S I 0 i) *
              (S 0 i).indicator (fun x => I 0 x * g x * w x
                - cellRatio P S I g 0 i * (I 0 x * w x)) ω := by
        funext ω
        rw [nestedGradientTerm_zero]
        by_cases hm : ω ∈ S 0 i
        · rw [Set.indicator_of_mem hm, Set.indicator_of_mem hm]; ring
        · rw [Set.indicator_of_notMem hm, Set.indicator_of_notMem hm]; ring
      rw [he, integral_const_mul, integral_indicator (hS 0 i),
        integral_sub hIgw.integrableOn ((hIw.const_mul _).integrableOn),
        integral_const_mul]
      simp only [cellRate, cellRatio, cellNum, cellMass, nestedSetDrift_zero,
        nestedMean_zero] at hD ⊢
      field_simp
  | succ k ih =>
    intro i
    by_cases hD : cellMass P S I (k + 1) i = 0
    · have hz : (fun ω => nestedGradientTerm P S I g (k + 1) i ω * w ω)
          = fun _ => (0 : ℝ) := by
        funext ω
        rw [nestedGradientTerm_succ, hD]
        simp
      rw [hz, integral_zero]
      simp only [cellRate, hD]
      simp
    · have hIw : Integrable (fun ω => I (k + 1) ω * w ω) P :=
        (integrable_selector P hI hIb (k + 1)).mul_bdd hwm hwnorm
      have hMw : Integrable (fun ω => I (k + 1) ω * nestedMean P S I g (k + 1) ω * w ω) P :=
        (integrable_selector_mul_nestedMean P hS hI hIb hg hIg (k + 1)).mul_bdd hwm hwnorm
      have hA : Integrable (fun ω => (S (k + 1) i).indicator
          (fun x => I (k + 1) x * nestedMean P S I g (k + 1) x * w x
            - cellRatio P S I g (k + 1) i * (I (k + 1) x * w x)) ω) P :=
        (hMw.sub (hIw.const_mul _)).indicator (hS (k + 1) i)
      have hB : Integrable (fun ω => ∑ j,
          (∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P) *
            (nestedGradientTerm P S I g k j ω * w ω)) P :=
        integrable_finset_sum Finset.univ fun j _ =>
          (integrable_nestedGradientTerm_mul P hS hI hIb hg hIg hw hwb k j).const_mul _
      have hindic : ∀ ω, (S (k + 1) i).indicator
            (fun x => I (k + 1) x *
              (nestedMean P S I g (k + 1) x - cellRatio P S I g (k + 1) i)) ω * w ω
          = (S (k + 1) i).indicator
              (fun x => I (k + 1) x * nestedMean P S I g (k + 1) x * w x
                - cellRatio P S I g (k + 1) i * (I (k + 1) x * w x)) ω := by
        intro ω
        by_cases hm : ω ∈ S (k + 1) i
        · rw [Set.indicator_of_mem hm, Set.indicator_of_mem hm]; ring
        · rw [Set.indicator_of_notMem hm, Set.indicator_of_notMem hm]; ring
      have he : (fun ω => nestedGradientTerm P S I g (k + 1) i ω * w ω)
          = fun ω => (1 / cellMass P S I (k + 1) i) *
              ((S (k + 1) i).indicator
                  (fun x => I (k + 1) x * nestedMean P S I g (k + 1) x * w x
                    - cellRatio P S I g (k + 1) i * (I (k + 1) x * w x)) ω
                + ∑ j, (∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P) *
                    (nestedGradientTerm P S I g k j ω * w ω)) := by
        funext ω
        have h1 : ∑ j, (∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P) *
              (nestedGradientTerm P S I g k j ω * w ω)
            = (∑ j, (∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P) *
                nestedGradientTerm P S I g k j ω) * w ω := by
          rw [Finset.sum_mul]
          exact Finset.sum_congr rfl fun j _ => by ring
        rw [nestedGradientTerm_succ, h1, ← hindic ω]
        ring
      rw [he, integral_const_mul, integral_add hA hB,
        integral_indicator (hS (k + 1) i),
        integral_sub hMw.integrableOn ((hIw.const_mul _).integrableOn),
        integral_const_mul,
        integral_finset_sum Finset.univ (fun j _ =>
          (integrable_nestedGradientTerm_mul P hS hI hIb hg hIg hw hwb k j).const_mul _)]
      simp only [integral_const_mul]
      have hsum : ∑ j, (∫ ω in S (k + 1) i ∩ S k j, I (k + 1) ω ∂P) *
            ∫ ω, nestedGradientTerm P S I g k j ω * w ω ∂P
          = ∑ j, (∫ ω in S (k + 1) i ∩ S k j, I (k + 1) ω ∂P) *
              cellRate P S I g w k j :=
        Finset.sum_congr rfl fun j _ => by rw [ih j]
      rw [hsum, cellRate, nestedSetDrift_succ]
      -- The inherited sum is held opaque: its own summands divide by level-`k`
      -- cell masses, whose nonvanishing is NOT available here, so it must not
      -- be fed to `field_simp`.
      set Sg := ∑ j, (∫ ω in S (k + 1) i ∩ S k j, I (k + 1) ω ∂P) *
        cellRate P S I g w k j with hSg
      simp only [cellRatio, cellNum, cellMass] at hD ⊢
      field_simp
      ring

/-! ### Centering -/

/-- At the constant weight one every level's rate vanishes: a selected
residual integrates to zero on its own cell, and the inherited terms vanish by
induction. -/
theorem cellRate_one (P : Measure Ω) (S : ℕ → Fin n → Set Ω) (I : ℕ → Ω → ℝ)
    (g : Ω → ℝ) : ∀ (k : ℕ) (i : Fin n), cellRate P S I g (fun _ => 1) k i = 0 := by
  classical
  intro k
  induction k with
  | zero =>
    intro i
    simp only [cellRate, nestedSetDrift_zero, cellNum, cellMass, nestedMean_zero,
      mul_one]
    simp
  | succ k ih =>
    intro i
    have h0 : ∑ j, (∫ ω in S (k + 1) i ∩ S k j, I (k + 1) ω ∂P) *
        cellRate P S I g (fun _ => 1) k j = 0 :=
      Finset.sum_eq_zero fun j _ => by rw [ih j, mul_zero]
    simp only [cellRate]
    rw [nestedSetDrift_succ, h0, add_zero]
    simp only [cellNum, cellMass, mul_one]
    simp

theorem integral_nestedSelectedGradient_mul (P : Measure Ω) [IsFiniteMeasure P]
    (q : Fin n → ℝ) {S : ℕ → Fin n → Set Ω} (hS : ∀ k i, MeasurableSet (S k i))
    {I : ℕ → Ω → ℝ} (hI : ∀ k, Measurable (I k))
    (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1) {g : Ω → ℝ} (hg : Measurable g)
    (hIg : Integrable (fun ω => I 0 ω * g ω) P) {w : Ω → ℝ} {Mw : ℝ}
    (hw : Measurable w) (hwb : ∀ ω, |w ω| ≤ Mw) (K : ℕ) :
    (∫ ω, nestedSelectedGradient P q S I g K ω * w ω ∂P)
      = ∑ i, q i * cellRate P S I g w K i := by
  classical
  have he : (fun ω => nestedSelectedGradient P q S I g K ω * w ω)
      = fun ω => ∑ i, q i * (nestedGradientTerm P S I g K i ω * w ω) := by
    funext ω
    simp only [nestedSelectedGradient]
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [he, integral_finset_sum Finset.univ (fun i _ =>
    (integrable_nestedGradientTerm_mul P hS hI hIb hg hIg hw hwb K i).const_mul _)]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_const_mul,
    integral_nestedGradientTerm_mul P hS hI hIb hg hIg hw hwb K i]

/-- The representer is centered under the baseline law. An instance of the
pairing lemma at the constant weight one; no score and no path appear. -/
theorem integral_nestedSelectedGradient_eq_zero (P : Measure Ω)
    [IsProbabilityMeasure P] (q : Fin n → ℝ) {S : ℕ → Fin n → Set Ω}
    (hS : ∀ k i, MeasurableSet (S k i)) {I : ℕ → Ω → ℝ}
    (hI : ∀ k, Measurable (I k)) (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1)
    {g : Ω → ℝ} (hg : Measurable g) (hIg : Integrable (fun ω => I 0 ω * g ω) P)
    (K : ℕ) : (∫ ω, nestedSelectedGradient P q S I g K ω ∂P) = 0 := by
  classical
  have hmain := integral_nestedSelectedGradient_mul P q hS hI hIb hg hIg
    (w := fun _ => (1 : ℝ)) (Mw := 1) measurable_const (fun ω => by simp) K
  simp only [mul_one] at hmain
  rw [hmain]
  exact Finset.sum_eq_zero fun i _ => by rw [cellRate_one P S I g K i, mul_zero]

/-! ### The derivative

The induction is on DEPTH. Each step differentiates a finite system of scalar
functions of the path time by the quotient, product and sum rules; the only
measure-theoretic inputs are the reused affine expansion of a set integral
along the path and the indicator-sum expansion above. -/

/-- Derivative of a level-`k` selected numerator over an arbitrary measurable
cell, along a bounded affine path, by induction on depth. The inner cell
masses must be nonzero where the cells are nonempty: that is the hypothesis
that makes the inner moving means differentiable at all, and it is NOT
implied by anything else below. -/
theorem hasDerivAt_setIntegral_nestedMean (P : Measure Ω) [IsProbabilityMeasure P]
    {S : ℕ → Fin n → Set Ω} (hS : ∀ k i, MeasurableSet (S k i)) {I : ℕ → Ω → ℝ}
    (hI : ∀ k, Measurable (I k)) (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1)
    {g : Ω → ℝ} (hg : Measurable g) (hIg : Integrable (fun ω => I 0 ω * g ω) P)
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (K : ℕ) (hinner : ∀ k, k < K → ∀ i, cellMass P S I k i ≠ 0 ∨ S k i = ∅) :
    ∀ k, k ≤ K → ∀ C : Set Ω, MeasurableSet C →
      HasDerivAt (fun t => ∫ ω in C, I k ω * nestedMean (affinePath P s t) S I g k ω
          ∂(affinePath P s t)) (nestedSetDrift P S I g s k C) 0 := by
  classical
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb
  have hsm : AEStronglyMeasurable s P := hs.stronglyMeasurable.aestronglyMeasurable
  have hball : (0 : ℝ) < 1 / M := by positivity
  have hIs : ∀ k, Integrable (fun ω => I k ω * s ω) P := fun k =>
    (integrable_selector P hI hIb k).mul_bdd hsm hsnorm
  intro k
  induction k with
  | zero =>
    intro _ C hC
    have hIgs : Integrable (fun ω => I 0 ω * g ω * s ω) P := hIg.mul_bdd hsm hsnorm
    have haff : HasDerivAt
        (fun t : ℝ => (∫ ω in C, I 0 ω * g ω ∂P)
          + t * ∫ ω in C, I 0 ω * g ω * s ω ∂P)
        (∫ ω in C, I 0 ω * g ω * s ω ∂P) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
        (∫ ω in C, I 0 ω * g ω * s ω ∂P)).const_add (∫ ω in C, I 0 ω * g ω ∂P)
    rw [nestedSetDrift_zero]
    refine haff.congr_of_eventuallyEq ?_
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hball] with t ht
    have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
    show (∫ ω in C, I 0 ω * nestedMean (affinePath P s t) S I g 0 ω ∂(affinePath P s t))
        = _
    rw [nestedMean_zero]
    exact setIntegral_affinePath_eq_add P hM hs hsb ht' hC hIg hIgs
  | succ k ih =>
    intro hk C hC
    have hkK : k < K := Nat.lt_of_lt_of_le (Nat.lt_succ_self k) hk
    have ihk := ih (le_of_lt hkK)
    -- Step one: on a neighbourhood of zero the moving numerator is a finite
    -- sum of products of a moving ratio with an affine selected overlap mass.
    have hvalue : ∀ t : ℝ, |t| < 1 / M →
        (∫ ω in C, I (k + 1) ω * nestedMean (affinePath P s t) S I g (k + 1) ω
            ∂(affinePath P s t))
          = ∑ j, ((∫ ω in S k j, I k ω * nestedMean (affinePath P s t) S I g k ω
                    ∂(affinePath P s t)) /
                  ((∫ ω in S k j, I k ω ∂P) + t * ∫ ω in S k j, I k ω * s ω ∂P)) *
                 ((∫ ω in C ∩ S k j, I (k + 1) ω ∂P) +
                   t * ∫ ω in C ∩ S k j, I (k + 1) ω * s ω ∂P) := by
      intro t ht
      haveI : IsFiniteMeasure (affinePath P s t) := isFiniteMeasure_affinePath P s hsb t
      have hexp := setIntegral_mul_indicator_sum (μ := affinePath P s t)
        (T := S k) (fun j => hS k j) hC
        (integrable_selector (affinePath P s t) hI hIb (k + 1))
        (fun j => cellRatio (affinePath P s t) S I g k j)
      calc (∫ ω in C, I (k + 1) ω * nestedMean (affinePath P s t) S I g (k + 1) ω
              ∂(affinePath P s t))
          = ∫ ω in C, I (k + 1) ω *
              (∑ j, (S k j).indicator
                (fun _ => cellRatio (affinePath P s t) S I g k j) ω)
              ∂(affinePath P s t) := by
            refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
            show I (k + 1) ω * nestedMean (affinePath P s t) S I g (k + 1) ω
                = I (k + 1) ω *
                    (∑ j, (S k j).indicator
                      (fun _ => cellRatio (affinePath P s t) S I g k j) ω)
            rw [nestedMean_succ]
        _ = ∑ j, cellRatio (affinePath P s t) S I g k j *
              ∫ ω in C ∩ S k j, I (k + 1) ω ∂(affinePath P s t) := hexp
        _ = _ := by
            refine Finset.sum_congr rfl fun j _ => ?_
            simp only [cellRatio, cellNum, cellMass]
            rw [setIntegral_affinePath_eq_add P hM hs hsb ht (hS k j)
                  (integrable_selector P hI hIb k) (hIs k),
              setIntegral_affinePath_eq_add P hM hs hsb ht (hC.inter (hS k j))
                  (integrable_selector P hI hIb (k + 1)) (hIs (k + 1))]
    -- Step two: differentiate that finite system term by term.
    have hterm : ∀ j ∈ Finset.univ, HasDerivAt
        (fun t : ℝ => ((∫ ω in S k j, I k ω * nestedMean (affinePath P s t) S I g k ω
                  ∂(affinePath P s t)) /
                ((∫ ω in S k j, I k ω ∂P) + t * ∫ ω in S k j, I k ω * s ω ∂P)) *
               ((∫ ω in C ∩ S k j, I (k + 1) ω ∂P) +
                 t * ∫ ω in C ∩ S k j, I (k + 1) ω * s ω ∂P))
        (cellRate P S I g s k j * (∫ ω in C ∩ S k j, I (k + 1) ω ∂P)
          + cellRatio P S I g k j * (∫ ω in C ∩ S k j, I (k + 1) ω * s ω ∂P)) 0 := by
      intro j _
      rcases hinner k hkK j with hD | hempty
      · have hnum := ihk (S k j) (hS k j)
        have hden : HasDerivAt
            (fun t : ℝ => (∫ ω in S k j, I k ω ∂P)
              + t * ∫ ω in S k j, I k ω * s ω ∂P)
            (∫ ω in S k j, I k ω * s ω ∂P) 0 := by
          simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
            (∫ ω in S k j, I k ω * s ω ∂P)).const_add (∫ ω in S k j, I k ω ∂P)
        have hmul : HasDerivAt
            (fun t : ℝ => (∫ ω in C ∩ S k j, I (k + 1) ω ∂P)
              + t * ∫ ω in C ∩ S k j, I (k + 1) ω * s ω ∂P)
            (∫ ω in C ∩ S k j, I (k + 1) ω * s ω ∂P) 0 := by
          simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
            (∫ ω in C ∩ S k j, I (k + 1) ω * s ω ∂P)).const_add
            (∫ ω in C ∩ S k j, I (k + 1) ω ∂P)
        have hne : ((∫ ω in S k j, I k ω ∂P)
            + (0 : ℝ) * ∫ ω in S k j, I k ω * s ω ∂P) ≠ 0 := by
          simpa only [zero_mul, add_zero, cellMass] using hD
        have hres := (hnum.fun_div hden hne).fun_mul hmul
        simp only [affinePath_zero, zero_mul, add_zero] at hres
        simpa only [cellRate, cellRatio, cellNum, cellMass] using hres
      · have hE : (∫ ω in C ∩ S k j, I (k + 1) ω ∂P) = 0 := by
          rw [hempty, Set.inter_empty]; simp
        have hF : (∫ ω in C ∩ S k j, I (k + 1) ω * s ω ∂P) = 0 := by
          rw [hempty, Set.inter_empty]; simp
        have hfun : (fun t : ℝ =>
            ((∫ ω in S k j, I k ω * nestedMean (affinePath P s t) S I g k ω
                  ∂(affinePath P s t)) /
                ((∫ ω in S k j, I k ω ∂P) + t * ∫ ω in S k j, I k ω * s ω ∂P)) *
               ((∫ ω in C ∩ S k j, I (k + 1) ω ∂P) +
                 t * ∫ ω in C ∩ S k j, I (k + 1) ω * s ω ∂P))
            = fun _ => (0 : ℝ) := by
          funext t; rw [hE, hF]; ring
        rw [hfun, hE, hF]
        simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ)
    have hsum := HasDerivAt.fun_sum hterm
    rw [nestedSetDrift_succ]
    -- The claimed rate is the same finite sum, reassembled.
    have hrate : ∑ j, (cellRate P S I g s k j * (∫ ω in C ∩ S k j, I (k + 1) ω ∂P)
          + cellRatio P S I g k j * (∫ ω in C ∩ S k j, I (k + 1) ω * s ω ∂P))
        = (∫ ω in C, I (k + 1) ω * nestedMean P S I g (k + 1) ω * s ω ∂P)
          + ∑ j, (∫ ω in C ∩ S k j, I (k + 1) ω ∂P) * cellRate P S I g s k j := by
      have hsplit := setIntegral_mul_indicator_sum (μ := P) (T := S k)
        (fun j => hS k j) hC (hIs (k + 1)) (fun j => cellRatio P S I g k j)
      have hre : (∫ ω in C, I (k + 1) ω * nestedMean P S I g (k + 1) ω * s ω ∂P)
          = ∫ ω in C, (I (k + 1) ω * s ω) *
              (∑ j, (S k j).indicator (fun _ => cellRatio P S I g k j) ω) ∂P := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
        show I (k + 1) ω * nestedMean P S I g (k + 1) ω * s ω
            = (I (k + 1) ω * s ω) *
                (∑ j, (S k j).indicator (fun _ => cellRatio P S I g k j) ω)
        rw [nestedMean_succ]; ring
      rw [hre, hsplit, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [← hrate]
    refine hsum.congr_of_eventuallyEq ?_
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hball] with t ht
    exact hvalue t (by simpa [Real.dist_eq] using ht)

/-- The complete derivative of the finite-depth nested selected functional
along a bounded affine path, with rate given by the telescoping representer
paired with the score. The fixed weights and every cell family stay fixed;
only the argument measure moves, at every level at once. -/
theorem hasDerivAt_nestedSelectedMean (P : Measure Ω) [IsProbabilityMeasure P]
    {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i) {S : ℕ → Fin n → Set Ω}
    (hS : ∀ k i, MeasurableSet (S k i)) {I : ℕ → Ω → ℝ}
    (hI : ∀ k, Measurable (I k)) (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1)
    {g : Ω → ℝ} (hg : Measurable g) (hIg : Integrable (fun ω => I 0 ω * g ω) P)
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (K : ℕ) (hinner : ∀ k, k < K → ∀ i, cellMass P S I k i ≠ 0 ∨ S k i = ∅)
    (htop : ∀ i, 0 < q i → cellMass P S I K i ≠ 0) :
    HasDerivAt (fun t => nestedSelectedMean q S I g K (affinePath P s t))
      (∫ ω, nestedSelectedGradient P q S I g K ω * s ω ∂P) 0 := by
  classical
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb
  have hsm : AEStronglyMeasurable s P := hs.stronglyMeasurable.aestronglyMeasurable
  have hball : (0 : ℝ) < 1 / M := by positivity
  have hIs : ∀ k, Integrable (fun ω => I k ω * s ω) P := fun k =>
    (integrable_selector P hI hIb k).mul_bdd hsm hsnorm
  -- Rewrite the claimed rate through the single pairing lemma.
  rw [integral_nestedSelectedGradient_mul P q hS hI hIb hg hIg hs hsb K]
  have hnum := hasDerivAt_setIntegral_nestedMean P hS hI hIb hg hIg hM hs hsb K
    hinner K le_rfl
  have hterm : ∀ i ∈ Finset.univ, HasDerivAt
      (fun t : ℝ => q i *
        ((∫ ω in S K i, I K ω * nestedMean (affinePath P s t) S I g K ω
            ∂(affinePath P s t)) /
          ((∫ ω in S K i, I K ω ∂P) + t * ∫ ω in S K i, I K ω * s ω ∂P)))
      (q i * cellRate P S I g s K i) 0 := by
    intro i _
    by_cases hqi : q i = 0
    · have hz : (fun t : ℝ => q i *
          ((∫ ω in S K i, I K ω * nestedMean (affinePath P s t) S I g K ω
              ∂(affinePath P s t)) /
            ((∫ ω in S K i, I K ω ∂P) + t * ∫ ω in S K i, I K ω * s ω ∂P)))
          = fun _ => (0 : ℝ) := by
        funext t; rw [hqi]; ring
      rw [hz, hqi, zero_mul]
      exact hasDerivAt_const (0 : ℝ) (0 : ℝ)
    · have hqpos : 0 < q i := lt_of_le_of_ne (hq i) (Ne.symm hqi)
      have hD : cellMass P S I K i ≠ 0 := htop i hqpos
      have hden : HasDerivAt
          (fun t : ℝ => (∫ ω in S K i, I K ω ∂P)
            + t * ∫ ω in S K i, I K ω * s ω ∂P)
          (∫ ω in S K i, I K ω * s ω ∂P) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
          (∫ ω in S K i, I K ω * s ω ∂P)).const_add (∫ ω in S K i, I K ω ∂P)
      have hne : ((∫ ω in S K i, I K ω ∂P)
          + (0 : ℝ) * ∫ ω in S K i, I K ω * s ω ∂P) ≠ 0 := by
        simpa only [zero_mul, add_zero, cellMass] using hD
      have hres := ((hnum (S K i) (hS K i)).fun_div hden hne).const_mul (q i)
      simp only [affinePath_zero, zero_mul, add_zero] at hres
      simpa only [cellRate, cellNum, cellMass] using hres
  have hsum := HasDerivAt.fun_sum hterm
  refine hsum.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hball] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  show nestedSelectedMean q S I g K (affinePath P s t) = _
  simp only [nestedSelectedMean, cellRatio, cellNum, cellMass]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [setIntegral_affinePath_eq_add P hM hs hsb ht' (hS K i)
    (integrable_selector P hI hIb K) (hIs K)]

/-- Probability-path legality is a separate consequence of score mean zero,
reusing the fixed-weight path construction. Nothing about the nesting
enters it. -/
theorem nestedSelectedMean_legal_bridge (P : Measure Ω) [IsProbabilityMeasure P]
    {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i) {S : ℕ → Fin n → Set Ω}
    (hS : ∀ k i, MeasurableSet (S k i)) {I : ℕ → Ω → ℝ}
    (hI : ∀ k, Measurable (I k)) (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1)
    {g : Ω → ℝ} (hg : Measurable g) (hIg : Integrable (fun ω => I 0 ω * g ω) P)
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) (K : ℕ)
    (hinner : ∀ k, k < K → ∀ i, cellMass P S I k i ≠ 0 ∨ S k i = ∅)
    (htop : ∀ i, 0 < q i → cellMass P S I K i ≠ 0) :
    HasDerivAt (fun t => nestedSelectedMean q S I g K (affinePath P s t))
        (∫ ω, nestedSelectedGradient P q S I g K ω * s ω ∂P) 0 ∧
      ∀ t, |t| < 1 / M → IsProbabilityMeasure (affinePath P s t) := by
  refine ⟨hasDerivAt_nestedSelectedMean P hq hS hI hIb hg hIg hM hs hsb K hinner htop,
    ?_⟩
  intro t ht
  exact AutoEIF.CondExpFixedWeight.fixed_weight_probability_path P hM hs hsb hsmean ht

/-! ### L2 regularity

A bounded innermost outcome is a genuine restriction and is stated, not
assumed away. The bound is existential because the explicit constant is a
nested sum of cell-mass reciprocals and carries no information. -/

theorem measurable_nestedGradientTerm (P : Measure Ω) {S : ℕ → Fin n → Set Ω}
    (hS : ∀ k i, MeasurableSet (S k i)) {I : ℕ → Ω → ℝ}
    (hI : ∀ k, Measurable (I k)) {g : Ω → ℝ} (hg : Measurable g) :
    ∀ (k : ℕ) (i : Fin n), Measurable (nestedGradientTerm P S I g k i) := by
  classical
  intro k
  induction k with
  | zero =>
    intro i
    simp only [nestedGradientTerm]
    exact (((hI 0).mul (hg.sub measurable_const)).indicator (hS 0 i)).const_mul _
  | succ k ih =>
    intro i
    simp only [nestedGradientTerm]
    exact Measurable.const_mul
      ((((hI (k + 1)).mul
          ((measurable_nestedMean P hS I hg (k + 1)).sub measurable_const)).indicator
          (hS (k + 1) i)).add
        (Finset.measurable_sum _ fun j _ => (ih j).const_mul _)) _

theorem exists_bound_nestedGradientTerm (P : Measure Ω) (S : ℕ → Fin n → Set Ω)
    (I : ℕ → Ω → ℝ) (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1) {g : Ω → ℝ} {Kg : ℝ}
    (hgb : ∀ ω, |g ω| ≤ Kg) :
    ∀ (k : ℕ) (i : Fin n), ∃ B : ℝ, ∀ ω, |nestedGradientTerm P S I g k i ω| ≤ B := by
  classical
  intro k
  induction k with
  | zero =>
    intro i
    refine ⟨|1 / cellMass P S I 0 i| * (Kg + |cellRatio P S I g 0 i|), fun ω => ?_⟩
    rw [nestedGradientTerm_zero, abs_mul]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    by_cases hm : ω ∈ S 0 i
    · rw [Set.indicator_of_mem hm, abs_mul]
      have hIa : |I 0 ω| ≤ 1 := by
        rw [abs_of_nonneg (hIb 0 ω).1]; exact (hIb 0 ω).2
      have hsub : |g ω - cellRatio P S I g 0 i| ≤ Kg + |cellRatio P S I g 0 i| := by
        calc |g ω - cellRatio P S I g 0 i|
            ≤ |g ω| + |cellRatio P S I g 0 i| := abs_sub_le_add _ _
          _ ≤ Kg + |cellRatio P S I g 0 i| := by linarith [hgb ω]
      calc |I 0 ω| * |g ω - cellRatio P S I g 0 i|
          ≤ 1 * |g ω - cellRatio P S I g 0 i| :=
            mul_le_mul_of_nonneg_right hIa (abs_nonneg _)
        _ = |g ω - cellRatio P S I g 0 i| := one_mul _
        _ ≤ Kg + |cellRatio P S I g 0 i| := hsub
    · rw [Set.indicator_of_notMem hm, abs_zero]
      have : (0 : ℝ) ≤ Kg := le_trans (abs_nonneg (g ω)) (hgb ω)
      positivity
  | succ k ih =>
    intro i
    choose B hB using ih
    refine ⟨|1 / cellMass P S I (k + 1) i| *
      (((∑ j, |cellRatio P S I g k j|) + |cellRatio P S I g (k + 1) i|)
        + ∑ j, |∫ ζ in S (k + 1) i ∩ S k j, I (k + 1) ζ ∂P| * B j), fun ω => ?_⟩
    rw [nestedGradientTerm_succ, abs_mul]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · by_cases hm : ω ∈ S (k + 1) i
      · rw [Set.indicator_of_mem hm, abs_mul]
        have hIa : |I (k + 1) ω| ≤ 1 := by
          rw [abs_of_nonneg (hIb (k + 1) ω).1]; exact (hIb (k + 1) ω).2
        calc |I (k + 1) ω| *
              |nestedMean P S I g (k + 1) ω - cellRatio P S I g (k + 1) i|
            ≤ 1 * |nestedMean P S I g (k + 1) ω - cellRatio P S I g (k + 1) i| :=
              mul_le_mul_of_nonneg_right hIa (abs_nonneg _)
          _ = |nestedMean P S I g (k + 1) ω - cellRatio P S I g (k + 1) i| := one_mul _
          _ ≤ |nestedMean P S I g (k + 1) ω| + |cellRatio P S I g (k + 1) i| :=
              abs_sub_le_add _ _
          _ ≤ (∑ j, |cellRatio P S I g k j|) + |cellRatio P S I g (k + 1) i| := by
              linarith [abs_nestedMean_succ_le P S I g k ω]
      · rw [Set.indicator_of_notMem hm, abs_zero]
        have h1 : (0 : ℝ) ≤ ∑ j, |cellRatio P S I g k j| :=
          Finset.sum_nonneg fun j _ => abs_nonneg _
        positivity
    · refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hB j ω) (abs_nonneg _)

theorem nestedSelectedGradient_memLp (P : Measure Ω) [IsProbabilityMeasure P]
    (q : Fin n → ℝ) {S : ℕ → Fin n → Set Ω} (hS : ∀ k i, MeasurableSet (S k i))
    {I : ℕ → Ω → ℝ} (hI : ∀ k, Measurable (I k))
    (hIb : ∀ k ω, 0 ≤ I k ω ∧ I k ω ≤ 1) {g : Ω → ℝ} (hg : Measurable g)
    {Kg : ℝ} (hgb : ∀ ω, |g ω| ≤ Kg) (K : ℕ) :
    MemLp (nestedSelectedGradient P q S I g K) 2 P := by
  classical
  choose B hB using exists_bound_nestedGradientTerm P S I hIb hgb K
  have hmeas : Measurable (nestedSelectedGradient P q S I g K) := by
    show Measurable fun ω => ∑ i, q i * nestedGradientTerm P S I g K i ω
    exact Finset.measurable_sum _ fun i _ =>
      (measurable_nestedGradientTerm P hS hI hg K i).const_mul _
  refine MemLp.of_bound hmeas.stronglyMeasurable.aestronglyMeasurable
    (∑ i, |q i| * B i) ?_
  refine Filter.Eventually.of_forall fun ω => ?_
  rw [Real.norm_eq_abs]
  simp only [nestedSelectedGradient]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (hB i ω) (abs_nonneg _)

#print axioms setIntegral_mul_indicator_sum
#print axioms indicator_mul_eq
#print axioms abs_sub_le_add
#print axioms affinePath_zero
#print axioms measurable_nestedMean
#print axioms abs_nestedMean_succ_le
#print axioms integrable_selector_mul_nestedMean
#print axioms nestedMean_succ_on_cell
#print axioms integrable_nestedGradientTerm_mul
#print axioms integral_nestedGradientTerm_mul
#print axioms cellRate_one
#print axioms integral_nestedSelectedGradient_mul
#print axioms integral_nestedSelectedGradient_eq_zero
#print axioms hasDerivAt_setIntegral_nestedMean
#print axioms hasDerivAt_nestedSelectedMean
#print axioms nestedSelectedMean_legal_bridge
#print axioms nestedSelectedGradient_memLp

end AutoEIF.NestedSelectedChild
