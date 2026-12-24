/-
Literal finite-reference cells without a finite-range assumption on X.

Each distinct source level has its own cell. All remaining coordinate values
are collected in OTHER, which receives zero reference mass. The reference law
depends only on the supplied weights, never on a candidate or on P. The source
sum keeps the original observation kernel g and its original event fibers.

This is a denotation bridge, not public TargetProgram/IR translation or an EIF
certificate. No equality of sigma(X) and sigma(classifier) is asserted. The
source identity needs no overlap; overlap is exposed separately for applying
the fixed-law derivative theorem. Zero-weight rows are retained.
-/
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.ENNReal.BigOperators
import Mathlib.MeasureTheory.MeasurableSpace.Constructions
import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure
import AutoEIF.FiniteConditionalFixedLaw

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.FiniteReferenceCells

open AutoEIF.FiniteConditionalFixedLaw AutoEIF.FiniteFixedLawLift

/-- `none` is OTHER; `some i` names the i-th source level. -/
abbrev Cell (n : ℕ) := Option (Fin n)

instance cellMeasurableSpace (n : ℕ) : MeasurableSpace (Cell n) := ⊤

instance cellMeasurableSingletonClass (n : ℕ) : MeasurableSingletonClass (Cell n) :=
  ⟨fun _ => trivial⟩

variable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}

/-- The classifier does not require X to take values in the source support. -/
noncomputable def classifier (level : Fin n → ℝ) (X : Ω → ℝ) (ω : Ω) : Cell n := by
  classical
  exact if h : ∃ i, X ω = level i then some h.choose else none

theorem classifier_eq_some_iff {level : Fin n → ℝ}
    (hlevel : Function.Injective level) (X : Ω → ℝ) (ω : Ω) (i : Fin n) :
    classifier level X ω = some i ↔ X ω = level i := by
  classical
  unfold classifier
  split_ifs with h
  · simp only [Option.some.injEq]
    constructor
    · intro he
      simpa only [he] using h.choose_spec
    · intro hi
      exact hlevel (h.choose_spec.symm.trans hi)
  · constructor
    · intro he
      cases he
    · intro hi
      exact (h ⟨i, hi⟩).elim

theorem classifier_eq_none_iff (level : Fin n → ℝ) (X : Ω → ℝ) (ω : Ω) :
    classifier level X ω = none ↔ ∀ i, X ω ≠ level i := by
  classical
  simp [classifier]

theorem classifier_fiber_some {level : Fin n → ℝ}
    (hlevel : Function.Injective level) (X : Ω → ℝ) (i : Fin n) :
    classifier level X ⁻¹' {some i} = X ⁻¹' {level i} := by
  ext ω
  exact classifier_eq_some_iff hlevel X ω i

theorem classifier_fiber_none (level : Fin n → ℝ) (X : Ω → ℝ) :
    classifier level X ⁻¹' {none} = (⋃ i, X ⁻¹' {level i})ᶜ := by
  ext ω
  simp only [Set.mem_preimage, Set.mem_singleton_iff, classifier_eq_none_iff,
    Set.mem_compl_iff, Set.mem_iUnion, not_exists]

theorem classifier_measurable {level : Fin n → ℝ}
    (hlevel : Function.Injective level) {X : Ω → ℝ} (hX : Measurable X) :
    Measurable (classifier level X) := by
  apply measurable_to_countable'
  intro c
  cases c with
  | none =>
    rw [classifier_fiber_none]
    exact (MeasurableSet.iUnion fun i => hX (measurableSet_singleton (level i))).compl
  | some i =>
    rw [classifier_fiber_some hlevel]
    exact hX (measurableSet_singleton (level i))

/-- Literal real weights on the finite partition; OTHER always has weight zero. -/
def cellWeight (q : Fin n → ℝ) : Cell n → ℝ
  | none => 0
  | some i => q i

/-- Independent finite reference law, specified solely by the source weights. -/
noncomputable def literalLaw (q : Fin n → ℝ) : Measure (Cell n) :=
  Measure.sum fun c => ENNReal.ofReal (cellWeight q c) • Measure.dirac c

theorem literalLaw_mass (q : Fin n → ℝ) (c : Cell n) :
    literalLaw q {c} = ENNReal.ofReal (cellWeight q c) :=
  Measure.sum_smul_dirac_singleton

theorem literalLaw_mass_none (q : Fin n → ℝ) : literalLaw q {none} = 0 := by
  rw [literalLaw_mass]
  simp [cellWeight]

theorem literalLaw_mass_some (q : Fin n → ℝ) (i : Fin n) :
    literalLaw q {some i} = ENNReal.ofReal (q i) :=
  literalLaw_mass q (some i)

theorem literalLaw_probability {q : Fin n → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hsum : ∑ i, q i = 1) :
    IsProbabilityMeasure (literalLaw q) := by
  constructor
  unfold literalLaw
  rw [Measure.sum_apply _ MeasurableSet.univ]
  simp only [Measure.smul_apply, smul_eq_mul, measure_univ, mul_one, tsum_fintype]
  rw [Fintype.sum_option]
  simp only [cellWeight, ENNReal.ofReal_zero, zero_add]
  rw [← ENNReal.ofReal_sum_of_nonneg (fun i _ => hq i), hsum]
  simp

/-- Atomic integration under the independently specified reference law. -/
theorem integral_literalLaw {q : Fin n → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hsum : ∑ i, q i = 1) (f : Cell n → ℝ) :
    (∫ c, f c ∂literalLaw q) = ∑ i, q i * f (some i) := by
  classical
  letI := literalLaw_probability hq hsum
  have hfi : Integrable f (literalLaw q) := by
    apply AutoEIF.CondExpPath.integrable_of_bounded
      (Measurable.of_discrete (f := f)).stronglyMeasurable.aestronglyMeasurable
      (K := ∑ c : Cell n, |f c|)
    exact Filter.Eventually.of_forall fun c =>
      Finset.single_le_sum (fun d _ => abs_nonneg (f d)) (Finset.mem_univ c)
  rw [integral_fintype hfi]
  simp only [measureReal_def, literalLaw_mass, smul_eq_mul]
  rw [Fintype.sum_option]
  simp only [cellWeight, ENNReal.toReal_zero, ENNReal.ofReal_zero, zero_mul, zero_add]
  apply Finset.sum_congr rfl
  intro i _
  rw [ENNReal.toReal_ofReal (hq i)]

/-- The actual finite source sum uses the ORIGINAL coordinate and kernel. -/
noncomputable def sourceSquare (q : Fin n → ℝ) (level : Fin n → ℝ)
    (X g : Ω → ℝ) (μ : Measure Ω) : ℝ :=
  ∑ i, q i * ((∫ ω in X ⁻¹' {level i}, g ω ∂μ) /
    (μ (X ⁻¹' {level i})).toReal) ^ 2

/-- This identity is purely about fibers, including the zero-division convention. -/
theorem cellMean_classifier_some (μ : Measure Ω) {level : Fin n → ℝ}
    (hlevel : Function.Injective level) (X g : Ω → ℝ) (i : Fin n) :
    cellMean μ (classifier level X) g (some i) =
      (∫ ω in X ⁻¹' {level i}, g ω ∂μ) / (μ (X ⁻¹' {level i})).toReal := by
  unfold cellMean
  rw [classifier_fiber_some hlevel]

/-- Source denotation for finite μ and integrable g. No overlap or finite-range
assumption on X is required. Integrability states the intended expectation
contract; the equality itself is atomic integration and the fiber identity. -/
theorem coordinateSquare_eq_sourceSquare (μ : Measure Ω) [IsFiniteMeasure μ]
    {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i) (hsum : ∑ i, q i = 1)
    {level : Fin n → ℝ} (hlevel : Function.Injective level)
    (X g : Ω → ℝ) (_hg : Integrable g μ) :
    coordinateSquare (literalLaw q) (classifier level X) g μ =
      sourceSquare q level X g μ := by
  unfold coordinateSquare sourceSquare
  rw [integral_literalLaw hq hsum]
  apply Finset.sum_congr rfl
  intro i _
  rw [cellMean_classifier_some μ hlevel]

/-- The library's overlap condition is exactly positivity on positive-weight
source atoms. OTHER and zero-weight source rows impose no extra condition. -/
theorem overlap_iff (P : Measure Ω) {level : Fin n → ℝ}
    (hlevel : Function.Injective level) {X : Ω → ℝ} (hX : Measurable X)
    (q : Fin n → ℝ) :
    (∀ c, 0 < literalLaw q {c} → 0 < (P.map (classifier level X)) {c}) ↔
      ∀ i, 0 < q i → 0 < P (X ⁻¹' {level i}) := by
  have hclass := classifier_measurable hlevel hX
  constructor
  · intro h i hi
    have hp := h (some i) (by
      rw [literalLaw_mass_some]
      exact ENNReal.ofReal_pos.mpr hi)
    rwa [Measure.map_apply hclass (measurableSet_singleton _),
      classifier_fiber_some hlevel] at hp
  · intro h c hc
    cases c with
    | none =>
      rw [literalLaw_mass_none] at hc
      exact (lt_irrefl 0 hc).elim
    | some i =>
      rw [literalLaw_mass_some] at hc
      rw [Measure.map_apply hclass (measurableSet_singleton _),
        classifier_fiber_some hlevel]
      exact h i (ENNReal.ofReal_pos.mp hc)

/-- The fixed baseline weight is exactly zero outside the listed source levels,
whether or not the OTHER cell has positive baseline mass. -/
theorem observationWeight_other (P : Measure Ω) (q : Fin n → ℝ)
    (level : Fin n → ℝ) (X : Ω → ℝ) (ω : Ω)
    (hother : ∀ i, X ω ≠ level i) :
    observationWeight P (literalLaw q) (classifier level X) ω = 0 := by
  unfold observationWeight coordinateWeight
  rw [(classifier_eq_none_iff level X ω).mpr hother, literalLaw_mass_none]
  simp

#print axioms classifier_fiber_some
#print axioms classifier_fiber_none
#print axioms classifier_measurable
#print axioms literalLaw_probability
#print axioms integral_literalLaw
#print axioms coordinateSquare_eq_sourceSquare
#print axioms overlap_iff
#print axioms observationWeight_other

end AutoEIF.FiniteReferenceCells
