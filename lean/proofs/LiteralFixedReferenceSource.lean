import AutoEIF.FixedSelectedCoordinatePath

/-!
# Literal finite-reference density-ratio source

The reference density below is the ordered, nested-if lookup of an arbitrary
finite table. Unfolding it at literal vectors gives the adapter's
original reference expression, not a candidate or a derived finite-sum target.

This block identifies its full density-ratio integral with the finite-classifier
source. Listed coordinate fibers agree exactly. Outside the listed support,
both reference weights are zero, even though the classifier pools all such
values in OTHER. No global equality of conditioning sigma-algebras is asserted.

All marginal and selected-cell integrals use the argument measure mu. This
static identity uses totalized real division and Bochner integration: it needs
neither overlap nor integrability and does not legitimize undefined statistical
conditional means. Probability normalization, source-domain conditions,
selected overlap, envelopes, derivatives and all four certificate bindings
remain separate. This is a discrete/counting-table denotation, not an identity
between a continuous density and point masses.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.FiniteReferenceCells
open AutoEIF.FiniteFixedLawLift
open AutoEIF.FixedSelectedCoordinatePath

namespace AutoEIF.LiteralFixedReferenceSource

/-- The original ordered reference table, zero outside its listed levels.
This is independent of the classifier, the observation law and the outcome. -/
noncomputable def referenceDensity :
    (n : ℕ) → (Fin n → ℝ) → (Fin n → ℝ) → ℝ → ℝ
  | 0, _, _, _ => 0
  | n + 1, q, level, x => by
      classical
      exact if x = level 0 then q 0
        else referenceDensity n (fun i => q i.succ) (fun i => level i.succ) x

theorem referenceDensity_at_level :
    ∀ (n : ℕ) (q level : Fin n → ℝ) (hlevel : Function.Injective level)
      (i : Fin n), referenceDensity n q level (level i) = q i := by
  intro n
  induction n with
  | zero =>
      intro q level hlevel i
      exact Fin.elim0 i
  | succ n ih =>
      intro q level hlevel i
      refine Fin.cases ?_ (fun j => ?_) i
      · simp [referenceDensity]
      · have hne : level j.succ ≠ level 0 := by
          intro he
          exact Fin.succ_ne_zero j (hlevel he)
        simpa only [referenceDensity, if_neg hne] using
          ih (fun j => q j.succ) (fun j => level j.succ)
            (hlevel.comp (Fin.succ_injective n)) j

theorem referenceDensity_off_levels :
    ∀ (n : ℕ) (q level : Fin n → ℝ) (x : ℝ),
      (∀ i, x ≠ level i) → referenceDensity n q level x = 0 := by
  intro n
  induction n with
  | zero =>
      intro q level x hx
      rfl
  | succ n ih =>
      intro q level x hx
      simpa only [referenceDensity, if_neg (hx 0)] using
        ih (fun j => q j.succ) (fun j => level j.succ) x (fun j => hx j.succ)

variable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}

/-- The literal original density-ratio source, with the marginal denominator,
selected numerator, selected denominator and outer integral all under mu. -/
noncomputable def literalDensityRatioSource (q level : Fin n → ℝ)
    (X I g : Ω → ℝ) (μ : Measure Ω) : ℝ :=
  ∫ ω, (referenceDensity n q level (X ω) /
      (μ (X ⁻¹' {X ω})).toReal) *
    ((∫ ξ in X ⁻¹' {X ω}, I ξ * g ξ ∂μ) /
      (∫ ξ in X ⁻¹' {X ω}, I ξ ∂μ)) ∂μ

/-- Pointwise identity of the literal and classifier integrands. OTHER needs
no agreement of selected means: its zero reference factor kills both terms. -/
theorem literal_integrand_eq (μ : Measure Ω)
    {q level : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    (hlevel : Function.Injective level) {X : Ω → ℝ} (hX : Measurable X)
    (I g : Ω → ℝ) (ω : Ω) :
    (referenceDensity n q level (X ω) / (μ (X ⁻¹' {X ω})).toReal) *
        ((∫ ξ in X ⁻¹' {X ω}, I ξ * g ξ ∂μ) /
          (∫ ξ in X ⁻¹' {X ω}, I ξ ∂μ)) =
      observationWeight μ (literalLaw q) (classifier level X) ω *
        selectedCellMean μ (classifier level X) I g (classifier level X ω) := by
  classical
  have hclass : Measurable (classifier level X) := classifier_measurable hlevel hX
  by_cases hlisted : ∃ i, X ω = level i
  · obtain ⟨i, hi⟩ := hlisted
    have hc : classifier level X ω = some i :=
      (classifier_eq_some_iff hlevel X ω i).2 hi
    simp only [observationWeight, coordinateWeight, selectedCellMean, hc,
      literalLaw_mass_some, ENNReal.toReal_ofReal (hq i),
      Measure.map_apply hclass (measurableSet_singleton (some i)),
      classifier_fiber_some hlevel, hi, referenceDensity_at_level n q level hlevel i]
  · have hoff : ∀ i, X ω ≠ level i := by
      intro i hi
      exact hlisted ⟨i, hi⟩
    have hc : classifier level X ω = none :=
      (classifier_eq_none_iff level X ω).2 hoff
    simp only [referenceDensity_off_levels n q level (X ω) hoff,
      observationWeight, coordinateWeight, hc, literalLaw_mass_none,
      ENNReal.toReal_zero, zero_div, zero_mul]

/-- The full literal density-ratio source equals the finite-classifier
source, for each argument measure separately. No source equality is a premise.

The table need not sum to one for this static equality. Applications to a fixed
probability reference must additionally prove normalization and the separate
hypotheses of the selected-source derivative theorem. -/
theorem literalDensityRatioSource_eq_classifier (μ : Measure Ω)
    {q level : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    (hlevel : Function.Injective level) {X : Ω → ℝ} (hX : Measurable X)
    (I g : Ω → ℝ) :
    literalDensityRatioSource q level X I g μ =
      densityRatioSelectedMean (literalLaw q) (classifier level X) I g μ := by
  unfold literalDensityRatioSource densityRatioSelectedMean
  apply integral_congr_ae
  exact Filter.Eventually.of_forall (literal_integrand_eq μ hq hlevel hX I g)

end AutoEIF.LiteralFixedReferenceSource
