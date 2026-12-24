import AutoEIF.FiniteReferenceCells

/-!
# Fixed finite-coordinate selected means and their observation-space source

The reference coordinate law Q is fixed. The density ratio in the source uses
the argument law μ, whereas the observation-space lift always uses baseline P.
Both equalities below are proved from cell integrals and the lift facts;
neither a source identity nor a candidate formula is a premise.

The ratios use Lean's totalized real division. The static identities therefore
remain true at zero selected-cell integrals, but do not make an undefined
statistical conditional mean legitimate there. An application of the selected
source derivative helper must separately establish its positive selected
overlap and integrable conditional envelope. No such derivative, L2, candidate
binding, efficiency, continuous-coordinate or all-QMD assertion is made here.

For every fixed admissible path time, the conditional versions are identified
under P_t, then transported through P to the fixed baseline lift. No common
null set over path times and no global equality between the original coordinate
sigma algebra and a finite classifier's sigma algebra is asserted.
-/

open MeasureTheory
open scoped ENNReal BigOperators
open AutoEIF.CondExpPath
open AutoEIF.CondExpFixedWeight
open AutoEIF.FiniteFixedLawLift
open AutoEIF.FiniteConditionalFixedLaw

namespace AutoEIF.FixedSelectedCoordinatePath

variable {Ω C : Type*} [mΩ : MeasurableSpace Ω] [MeasurableSpace C]
  [Fintype C] [MeasurableSingletonClass C]

/-- Actual selected cell integrals under the argument law, with zero division
totalized. For an event indicator I, the denominator is selected cell mass. -/
noncomputable def selectedCellMean (μ : Measure Ω) (X : Ω → C)
    (I g : Ω → ℝ) (c : C) : ℝ :=
  (∫ ω in X ⁻¹' {c}, I ω * g ω ∂μ) / (∫ ω in X ⁻¹' {c}, I ω ∂μ)

/-- The external coordinate law is fixed; only the selected cell mean varies. -/
noncomputable def coordinateSelectedMean (Q : Measure C) (X : Ω → C)
    (I g : Ω → ℝ) (μ : Measure Ω) : ℝ :=
  ∫ c, selectedCellMean μ X I g c ∂Q

/-- The original density-ratio source form. Its denominator and outer measure
both use μ; Q is held fixed. The definition does not use a candidate. -/
noncomputable def densityRatioSelectedMean (Q : Measure C) (X : Ω → C)
    (I g : Ω → ℝ) (μ : Measure Ω) : ℝ :=
  ∫ ω, observationWeight μ Q X ω * selectedCellMean μ X I g (X ω) ∂μ

/-- Reverse absolute continuity transports coordinate overlap to the argument
law, so the density-ratio source does not assume overlap separately at each t. -/
theorem overlap_of_reverse_ac (P μ : Measure Ω) (Q : Measure C)
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c}) (hPμ : P ≪ μ) :
    ∀ c, 0 < Q {c} → 0 < (μ.map X) {c} := by
  intro c hc
  have hp : 0 < P (X ⁻¹' {c}) := by
    simpa only [Measure.map_apply hX (measurableSet_singleton c)] using hoverlap c hc
  have hnonzero : μ (X ⁻¹' {c}) ≠ 0 := by
    intro hz
    exact (ne_of_gt hp) (hPμ hz)
  rw [Measure.map_apply hX (measurableSet_singleton c)]
  exact bot_lt_iff_ne_bot.mpr hnonzero

/-- The direct selected-cell ratio is a representative of the conditional
moment ratio. Only the ordinary cell mass is cancelled, on μ-positive fibers. -/
theorem selectedCellMean_comp_eq_condExp (μ : Measure Ω) [IsFiniteMeasure μ]
    {X : Ω → C} (hX : Measurable X) {I g : Ω → ℝ}
    (hI : Integrable I μ) (hIg : Integrable (fun ω => I ω * g ω) μ) :
    (fun ω => selectedCellMean μ X I g (X ω)) =ᵐ[μ]
      fun ω => (μ[fun x => I x * g x | MeasurableSpace.comap X inferInstance]) ω /
        (μ[I | MeasurableSpace.comap X inferInstance]) ω := by
  have hnum := cellMean_comp_eq_condExp μ hX hIg
  have hden := cellMean_comp_eq_condExp μ hX hI
  filter_upwards [hnum, hden, ae_fiber_mass_ne_zero μ X] with ω hn hd hc
  have hmass : (μ (X ⁻¹' {X ω})).toReal ≠ 0 :=
    ne_of_gt (ENNReal.toReal_pos hc (measure_ne_top _ _))
  rw [← hn, ← hd]
  unfold selectedCellMean cellMean
  exact (div_div_div_cancel_right₀ hmass _ _).symm

/-- Cancellation of the moving marginal density is a proved change of measure,
not a source-equality assumption. No selected-mean derivative is used. -/
theorem densityRatioSelectedMean_eq_coordinate (μ : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure μ] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (μ.map X) {c}) (I g : Ω → ℝ) :
    densityRatioSelectedMean Q X I g μ = coordinateSelectedMean Q X I g μ := by
  unfold densityRatioSelectedMean coordinateSelectedMean
  exact (integral_coordinate_weighted μ Q hX hoverlap (selectedCellMean μ X I g)).symm

/-- Both forms of the source, and the actual moving conditional moments under
the FIXED baseline lift. The reverse AC hypothesis transports versions; it is
not a conditional-mean or source identity. -/
theorem selected_source_equalities (P μ : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure μ] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c}) (hPμ : P ≪ μ)
    {I g : Ω → ℝ} (hI : Integrable I μ)
    (hIg : Integrable (fun ω => I ω * g ω) μ) :
    densityRatioSelectedMean Q X I g μ = coordinateSelectedMean Q X I g μ ∧
      coordinateSelectedMean Q X I g μ =
        ∫ ω, (μ[fun x => I x * g x | MeasurableSpace.comap X inferInstance]) ω /
          (μ[I | MeasurableSpace.comap X inferInstance]) ω ∂(liftedLaw P Q X) := by
  refine ⟨densityRatioSelectedMean_eq_coordinate μ Q hX
    (overlap_of_reverse_ac P μ Q hX hoverlap hPμ) I g, ?_⟩
  have hversion := selectedCellMean_comp_eq_condExp μ hX hI hIg
  have hLP : liftedLaw P Q X ≪ P := withDensity_absolutelyContinuous P _
  unfold coordinateSelectedMean
  rw [integral_coordinate_lift P Q hX hoverlap]
  exact integral_congr_ae (hLP.ae_le (hPμ.ae_le hversion))

/-- Bounded affine densities preserve L1. This concerns actual integrability
under the path law, not differentiation of a conditional version. -/
private theorem integrable_affinePath_of_integrable (P : Measure Ω)
    {f s : Ω → ℝ} (hf : Integrable f P) {M : ℝ} (hM : 0 < M)
    (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) : Integrable f (affinePath P s t) := by
  have hdm : Measurable (fun ω => 1 + t * s ω) :=
    measurable_const.add (measurable_const.mul hs)
  have hdb : ∀ᵐ ω ∂P, ‖1 + t * s ω‖ ≤ 1 + |t| * M := by
    filter_upwards [] with ω
    rw [Real.norm_eq_abs]
    calc |1 + t * s ω| ≤ |(1 : ℝ)| + |t * s ω| := abs_add_le _ _
      _ ≤ 1 + |t| * M := by
        rw [abs_one, abs_mul]
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg t))
  have hprod : Integrable (fun ω => (1 + t * s ω) * f ω) P :=
    hf.bdd_mul hdm.stronglyMeasurable.aestronglyMeasurable hdb
  change Integrable f (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω)))
  refine (integrable_withDensity_iff_integrable_smul' hdm.ennreal_ofReal
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)).2 ?_
  refine hprod.congr ?_
  exact Filter.Eventually.of_forall fun ω => by
    simp only [smul_eq_mul, ENNReal.toReal_ofReal (affine_density_pos hM hsb ht ω).le]

/-- For each legal path time, recompute the source cell integrals and marginal
density under P_t, but retain the same baseline lift L throughout the curve. -/
theorem selected_source_equalities_affine (P : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c})
    (I g s : Ω → ℝ) (hI : Measurable I)
    (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) {t : ℝ} (ht : |t| < 1 / M) :
    densityRatioSelectedMean Q X I g (affinePath P s t) =
        coordinateSelectedMean Q X I g (affinePath P s t) ∧
      coordinateSelectedMean Q X I g (affinePath P s t) =
        ∫ ω, ((affinePath P s t)[fun x => I x * g x |
            MeasurableSpace.comap X inferInstance]) ω /
          ((affinePath P s t)[I | MeasurableSpace.comap X inferInstance]) ω
          ∂(liftedLaw P Q X) := by
  letI : IsProbabilityMeasure (affinePath P s t) :=
    fixed_weight_probability_path P hM hs hsb hsmean ht
  have hIi : Integrable I P := by
    apply integrable_of_bounded (μ := P) hI.stronglyMeasurable.aestronglyMeasurable
      (K := 1)
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_of_nonneg (hIb ω).1]
      exact (hIb ω).2
  exact selected_source_equalities P (affinePath P s t) Q hX hoverlap
    (affinePath_reverse_ac P hs hM hsb ht)
    (integrable_affinePath_of_integrable P hIi hM hs hsb ht)
    (integrable_affinePath_of_integrable P hIg hM hs hsb ht)

/-- A literal reference table keeps the original coordinate fibers. OTHER has
zero reference mass; X need not take values only in the listed support.
This is a finite-source denotation, not an equality of two sigma algebras. -/
theorem coordinateSelectedMean_literal_source (μ : Measure Ω) {n : ℕ}
    {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i) (hsum : ∑ i, q i = 1)
    {level : Fin n → ℝ} (hlevel : Function.Injective level) (X I g : Ω → ℝ) :
    coordinateSelectedMean (AutoEIF.FiniteReferenceCells.literalLaw q)
        (AutoEIF.FiniteReferenceCells.classifier level X) I g μ =
      ∑ i, q i * ((∫ ω in X ⁻¹' {level i}, I ω * g ω ∂μ) /
        (∫ ω in X ⁻¹' {level i}, I ω ∂μ)) := by
  unfold coordinateSelectedMean
  rw [AutoEIF.FiniteReferenceCells.integral_literalLaw hq hsum]
  apply Finset.sum_congr rfl
  intro i _
  unfold selectedCellMean
  rw [AutoEIF.FiniteReferenceCells.classifier_fiber_some hlevel]

end AutoEIF.FixedSelectedCoordinatePath
