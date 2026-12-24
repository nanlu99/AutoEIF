/-
Original-event representer for a literal finite-reference conditional square.

The event means below use the original fibers {X = level i} and original g.
Their finite sum is identified a.e. with the partition fixed-weight
gradient. OTHER contributes zero; sigma(X) is never replaced by the partition
sigma-algebra in a global conditional-expectation identity.

The sourceSquare derivative, L2 regularity and zero mean are transferred from
the finite-coordinate/fixed-weight theorems. Normalization and overlap
are explicit for the source derivative, with overlap only on positive-weight
atoms. Mean zero of the score is used separately for probability-path legality.
There is no compiler/candidate input or candidate-correctness assumption here.
Public source/IR bindings and all-QMD scope remain separate obligations.
-/
import AutoEIF.FiniteReferenceCells

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.FiniteReferenceGradient

open AutoEIF.CondExpPath AutoEIF.CondExpFixedWeight
open AutoEIF.FiniteFixedLawLift AutoEIF.FiniteConditionalFixedLaw
open AutoEIF.FiniteReferenceCells

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {n : ℕ}

/-- Original-event conditional mean, with Lean's zero-division convention (`x / 0 = 0`). -/
noncomputable def eventMean (P : Measure Ω) (level : Fin n → ℝ)
    (X g : Ω → ℝ) (i : Fin n) : ℝ :=
  (∫ ω in X ⁻¹' {level i}, g ω ∂P) / (P (X ⁻¹' {level i})).toReal

/-- Explicit event-indicator sum; every object is source-defined. -/
noncomputable def eventGradient (P : Measure Ω) (q level : Fin n → ℝ)
    (X g : Ω → ℝ) (ω : Ω) : ℝ := by
  classical
  exact ∑ i, (2 * q i * eventMean P level X g i / (P (X ⁻¹' {level i})).toReal) *
    (if X ω = level i then (1 : ℝ) else 0) * (g ω - eventMean P level X g i)

theorem eventGradient_on_level (P : Measure Ω) (q : Fin n → ℝ)
    {level : Fin n → ℝ} (hlevel : Function.Injective level) (X g : Ω → ℝ)
    (ω : Ω) (i : Fin n) (hi : X ω = level i) :
    eventGradient P q level X g ω =
      (2 * q i * eventMean P level X g i / (P (X ⁻¹' {level i})).toReal) *
        (g ω - eventMean P level X g i) := by
  classical
  unfold eventGradient
  rw [Finset.sum_eq_single i]
  · simp only [if_pos hi, mul_one]
  · intro j _ hji
    have hj : X ω ≠ level j := fun he => hji (hlevel (he.symm.trans hi))
    simp only [if_neg hj, mul_zero, zero_mul]
  · intro hnot
    exact (hnot (Finset.mem_univ i)).elim

theorem eventGradient_on_other (P : Measure Ω) (q level : Fin n → ℝ)
    (X g : Ω → ℝ) (ω : Ω) (hother : ∀ i, X ω ≠ level i) :
    eventGradient P q level X g ω = 0 := by
  classical
  unfold eventGradient
  apply Finset.sum_eq_zero
  intro i _
  simp only [if_neg (hother i), mul_zero, zero_mul]

/-- On a listed event, the baseline lift ratio is its literal q-to-P mass ratio. -/
theorem observationWeight_on_level (P : Measure Ω) {q level : Fin n → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hlevel : Function.Injective level)
    {X : Ω → ℝ} (hX : Measurable X) (ω : Ω) (i : Fin n) (hi : X ω = level i) :
    observationWeight P (literalLaw q) (classifier level X) ω =
      q i / (P (X ⁻¹' {level i})).toReal := by
  unfold observationWeight coordinateWeight
  rw [(classifier_eq_some_iff hlevel X ω i).mpr hi, literalLaw_mass_some,
    Measure.map_apply (classifier_measurable hlevel hX) (measurableSet_singleton _),
    classifier_fiber_some hlevel, ENNReal.toReal_ofReal (hq i)]

/-- A.e. equality needs no overlap: null original fibers are already excluded
by the cell-mean representative theorem. No global sigma equality is used. -/
theorem partitionGradient_ae_eventGradient (P : Measure Ω) [IsProbabilityMeasure P]
    {q level : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    (hlevel : Function.Injective level) {X g : Ω → ℝ}
    (hX : Measurable X) (hg : Integrable g P) :
    fixedWeightGradient P (MeasurableSpace.comap (classifier level X) inferInstance)
      (observationWeight P (literalLaw q) (classifier level X)) g =ᵐ[P]
        eventGradient P q level X g := by
  have hclass := classifier_measurable hlevel hX
  have hrep := cellMean_comp_eq_condExp P hclass hg
  filter_upwards [hrep] with ω hω
  by_cases hex : ∃ i, X ω = level i
  · obtain ⟨i, hi⟩ := hex
    have hc := (classifier_eq_some_iff hlevel X ω i).mpr hi
    have hA : (P[g | MeasurableSpace.comap (classifier level X) inferInstance]) ω =
        eventMean P level X g i := by
      change cellMean P (classifier level X) g (classifier level X ω) =
        (P[g | MeasurableSpace.comap (classifier level X) inferInstance]) ω at hω
      rw [hc, cellMean_classifier_some P hlevel] at hω
      exact hω.symm
    rw [eventGradient_on_level P q hlevel X g ω i hi]
    unfold fixedWeightGradient
    rw [observationWeight_on_level P hq hlevel hX ω i hi, hA]
    simp only [div_eq_mul_inv]
    ring
  · have hother : ∀ i, X ω ≠ level i := not_exists.mp hex
    rw [eventGradient_on_other P q level X g ω hother]
    unfold fixedWeightGradient
    rw [observationWeight_other P q level X ω hother]
    ring

/-- Bounded g gives L2 regularity and proper centering of the ORIGINAL-event
representer, transferred from the established fixed-weight theorem. -/
theorem eventGradient_memLp_zero (P : Measure Ω) [IsProbabilityMeasure P]
    {q level : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    (hlevel : Function.Injective level) {X g : Ω → ℝ} (hX : Measurable X)
    {K : ℝ} (hK : 0 ≤ K) (hg : StronglyMeasurable g) (hgb : ∀ ω, |g ω| ≤ K) :
    MemLp (eventGradient P q level X g) 2 P ∧
      (∫ ω, eventGradient P q level X g ω ∂P) = 0 := by
  have hclass := classifier_measurable hlevel hX
  have hgi : Integrable g P :=
    integrable_of_bounded hg.aestronglyMeasurable (Filter.Eventually.of_forall hgb)
  have he := partitionGradient_ae_eventGradient P hq hlevel hX hgi
  have hr := fixedWeightGradient_memLp_zero hclass.comap_le P
    (weightBound_nonneg P (literalLaw q) (classifier level X)) hK
    (observationWeight_stronglyMeasurable_comap P (literalLaw q) (classifier level X))
    (observationWeight_bound P (literalLaw q) (classifier level X)) hg hgb
  refine ⟨(memLp_congr_ae he).mp hr.1, ?_⟩
  exact (integral_congr_ae he).symm.trans hr.2

/-- Complete derivative of the ORIGINAL finite source sum. Only the argument
measure inside each event mean varies; literal q and baseline lift stay fixed. -/
theorem hasDerivAt_sourceSquare (P : Measure Ω) [IsProbabilityMeasure P]
    {q level : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i) (hsum : ∑ i, q i = 1)
    (hlevel : Function.Injective level) {X g s : Ω → ℝ} (hX : Measurable X)
    (hoverlap : ∀ i, 0 < q i → 0 < P (X ⁻¹' {level i}))
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => sourceSquare q level X g (affinePath P s t))
      (∫ ω, eventGradient P q level X g ω * s ω ∂P) 0 := by
  letI := literalLaw_probability hq hsum
  have hclass := classifier_measurable hlevel hX
  have ho := (overlap_iff P hlevel hX q).mpr hoverlap
  have hd := hasDerivAt_coordinateSquare P (literalLaw q) hclass ho
    hK hM hs hsb hg hgb
  have hgi : Integrable g P :=
    integrable_of_bounded hg.aestronglyMeasurable (Filter.Eventually.of_forall hgb)
  have he := partitionGradient_ae_eventGradient P hq hlevel hX hgi
  have hrate :
      (∫ ω, fixedWeightGradient P
        (MeasurableSpace.comap (classifier level X) inferInstance)
        (observationWeight P (literalLaw q) (classifier level X)) g ω * s ω ∂P) =
      ∫ ω, eventGradient P q level X g ω * s ω ∂P := by
    apply integral_congr_ae
    filter_upwards [he] with ω hω
    rw [hω]
  rw [hrate] at hd
  refine hd.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)
  letI : IsFiniteMeasure (affinePath P s t) := isFiniteMeasure_affinePath P s hsb t
  have hgit : Integrable g (affinePath P s t) :=
    integrable_of_bounded hg.aestronglyMeasurable (Filter.Eventually.of_forall hgb)
  exact (coordinateSquare_eq_sourceSquare (affinePath P s t) hq hsum hlevel X g hgit).symm

/-- Probability-path legality is a separate consequence of score mean zero. -/
theorem sourceSquare_legal_bridge (P : Measure Ω) [IsProbabilityMeasure P]
    {q level : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i) (hsum : ∑ i, q i = 1)
    (hlevel : Function.Injective level) {X g s : Ω → ℝ} (hX : Measurable X)
    (hoverlap : ∀ i, 0 < q i → 0 < P (X ⁻¹' {level i}))
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M) (hmean : ∫ ω, s ω ∂P = 0)
    (hg : StronglyMeasurable g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => sourceSquare q level X g (affinePath P s t))
      (∫ ω, eventGradient P q level X g ω * s ω ∂P) 0 ∧
      ∀ t, |t| < 1 / M → IsProbabilityMeasure (affinePath P s t) := by
  refine ⟨hasDerivAt_sourceSquare P hq hsum hlevel hX hoverlap hK hM hs hsb hg hgb, ?_⟩
  intro t ht
  exact fixed_weight_probability_path P hM hs hsb hmean ht

#print axioms eventGradient_on_level
#print axioms eventGradient_on_other
#print axioms observationWeight_on_level
#print axioms partitionGradient_ae_eventGradient
#print axioms eventGradient_memLp_zero
#print axioms hasDerivAt_sourceSquare
#print axioms sourceSquare_legal_bridge

end AutoEIF.FiniteReferenceGradient
