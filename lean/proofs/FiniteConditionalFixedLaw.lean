/-
Actual finite-coordinate conditional means and a fixed-coordinate-law target.

The coordinate mean is defined by the cell integral divided by the cell mass
under the argument measure. Its pullback is identified with Mathlib condExp
using the factorsThrough and setIntegral_condExp theorems. Zero-mass
fibers are excluded a.e.; no arbitrary version is asserted pointwise there.

For each fixed admissible t, reverse absolute continuity transports that
representative identity from P_t to P, then to the FIXED baseline lift of Q.
The scalar integral equality is obtained separately for each t. No common
null set for all real t, or pointwise differentiation of a moving condExp
version, is used. The fixed-weight scalar derivative then applies.

Scope: arbitrary observation space, finite coordinate type with measurable
singletons, bounded fixed g and bounded affine scores, fixed coordinate Q
overlapping the baseline pushforward. This is not public TargetProgram/IR
translation, candidate binding, an EIF result, or an all-QMD theorem.
-/
import Mathlib.MeasureTheory.Function.FactorsThrough
import AutoEIF.CondExpFixedWeight
import AutoEIF.FiniteFixedLawLift

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.FiniteConditionalFixedLaw

open AutoEIF.CondExpPath AutoEIF.CondExpFixedWeight AutoEIF.FiniteFixedLawLift

variable {Ω C : Type*} [mΩ : MeasurableSpace Ω] [mC : MeasurableSpace C]
  [Fintype C] [MeasurableSingletonClass C]

/-- Conditional mean on a coordinate cell, defined directly from its measure.
The value is zero on a zero-mass cell, by real division's zero convention. -/
noncomputable def cellMean (μ : Measure Ω) (X : Ω → C) (g : Ω → ℝ) (c : C) : ℝ :=
  (∫ ω in X ⁻¹' {c}, g ω ∂μ) / (μ (X ⁻¹' {c})).toReal

/-- The fixed coordinate-law scalar functional; only μ varies. -/
noncomputable def coordinateSquare (Q : Measure C) (X : Ω → C)
    (g : Ω → ℝ) (μ : Measure Ω) : ℝ :=
  ∫ c, cellMean μ X g c ^ 2 ∂Q

/-- A finite coordinate map lands in positive-mass fibers almost everywhere.
This uses only countable intersections, not an intersection over path times. -/
theorem ae_fiber_mass_ne_zero (μ : Measure Ω) (X : Ω → C) :
    ∀ᵐ ω ∂μ, μ (X ⁻¹' {X ω}) ≠ 0 := by
  have hc (c : C) : ∀ᵐ ω ∂μ, μ (X ⁻¹' {c}) = 0 → X ω ≠ c := by
    by_cases hz : μ (X ⁻¹' {c}) = 0
    · filter_upwards [measure_eq_zero_iff_ae_notMem.mp hz] with ω hω _ he
      exact hω (by simpa only [Set.mem_preimage, Set.mem_singleton_iff] using he)
    · exact Filter.Eventually.of_forall fun _ hzero => False.elim (hz hzero)
  filter_upwards [ae_all_iff.mpr hc] with ω hω
  exact fun hz => hω (X ω) hz rfl

/-- On each positive finite fiber, the conditional expectation's chosen
strongly measurable version equals the actual cell mean. -/
theorem cellMean_eq_condExp_on_nonzero_fiber (μ : Measure Ω) [IsFiniteMeasure μ]
    {X : Ω → C} (hX : Measurable X) {g : Ω → ℝ} (hg : Integrable g μ)
    (ω : Ω) (hcell : μ (X ⁻¹' {X ω}) ≠ 0) :
    cellMean μ X g (X ω) = (μ[g | MeasurableSpace.comap X inferInstance]) ω := by
  let m : MeasurableSpace Ω := MeasurableSpace.comap X inferInstance
  have hm : m ≤ mΩ := hX.comap_le
  have hf : StronglyMeasurable[m] (μ[g | m]) := stronglyMeasurable_condExp
  have hfactor : Function.FactorsThrough (μ[g | m]) X := hf.factorsThrough
  have hs : MeasurableSet[m] (X ⁻¹' {X ω}) :=
    ⟨{X ω}, measurableSet_singleton _, rfl⟩
  have hconst : (∫ z in X ⁻¹' {X ω}, (μ[g | m]) z ∂μ) =
      (μ (X ⁻¹' {X ω})).toReal * (μ[g | m]) ω := by
    calc
      _ = ∫ _ in X ⁻¹' {X ω}, (μ[g | m]) ω ∂μ :=
        setIntegral_congr_fun (hX (measurableSet_singleton _)) (by
          intro z hz
          exact hfactor (by
            simpa only [Set.mem_preimage, Set.mem_singleton_iff] using hz))
      _ = _ := by rw [setIntegral_const, smul_eq_mul]; rfl
  have hi : (∫ z in X ⁻¹' {X ω}, g z ∂μ) =
      (μ (X ⁻¹' {X ω})).toReal * (μ[g | m]) ω :=
    (setIntegral_condExp (μ := μ) (f := g) (m := m) (m₀ := mΩ) hm hg hs).symm.trans hconst
  have hden : (μ (X ⁻¹' {X ω})).toReal ≠ 0 :=
    ne_of_gt (ENNReal.toReal_pos hcell (measure_ne_top _ _))
  change (∫ z in X ⁻¹' {X ω}, g z ∂μ) / (μ (X ⁻¹' {X ω})).toReal = (μ[g | m]) ω
  apply (div_eq_iff hden).2
  rw [hi]
  ring

/-- The actual coordinate-cell formula is an a.e. representative of condExp.
This generic component needs integrability, not boundedness or overlap. -/
theorem cellMean_comp_eq_condExp (μ : Measure Ω) [IsFiniteMeasure μ]
    {X : Ω → C} (hX : Measurable X) {g : Ω → ℝ} (hg : Integrable g μ) :
    (fun ω => cellMean μ X g (X ω)) =ᵐ[μ]
      μ[g | MeasurableSpace.comap X inferInstance] := by
  filter_upwards [ae_fiber_mass_ne_zero μ X] with ω hω
  exact cellMean_eq_condExp_on_nonzero_fiber μ hX hg ω hω

/-- At each fixed admissible t, the true coordinate-domain target equals the
same-space target integrated under the baseline lift. Q and the lift stay fixed. -/
theorem coordinateSquare_affine_eq_lift (P : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c})
    {g s : Ω → ℝ} {K M : ℝ} (hM : 0 < M)
    (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable g) (hgb : ∀ ω, |g ω| ≤ K)
    {t : ℝ} (ht : |t| < 1 / M) :
    coordinateSquare Q X g (affinePath P s t) =
      ∫ ω, ((affinePath P s t)[g | MeasurableSpace.comap X inferInstance] ω) ^ 2
        ∂(liftedLaw P Q X) := by
  letI : IsFiniteMeasure (affinePath P s t) := isFiniteMeasure_affinePath P s hsb t
  have hgi : Integrable g (affinePath P s t) :=
    integrable_of_bounded hg.aestronglyMeasurable (Filter.Eventually.of_forall hgb)
  have hPt := cellMean_comp_eq_condExp (affinePath P s t) hX hgi
  have hP := (affinePath_reverse_ac P hs hM hsb ht).ae_le hPt
  have hQP : liftedLaw P Q X ≪ P := withDensity_absolutelyContinuous P _
  have hQ := hQP.ae_le hP
  unfold coordinateSquare
  rw [integral_coordinate_lift P Q hX hoverlap]
  apply integral_congr_ae
  filter_upwards [hQ] with ω hω
  rw [hω]

/-- Complete derivative of the actual finite-coordinate functional, with its
cell integrals and cell masses recomputed under P_t and Q held fixed. -/
theorem hasDerivAt_coordinateSquare (P : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c})
    {g s : Ω → ℝ} {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => coordinateSquare Q X g (affinePath P s t))
      (∫ ω, fixedWeightGradient P (MeasurableSpace.comap X inferInstance)
        (observationWeight P Q X) g ω * s ω ∂P) 0 := by
  have hd := hasDerivAt_condExp_square_fixed_weight hX.comap_le P
    (weightBound_nonneg P Q X) hK hM
    (observationWeight_stronglyMeasurable_comap P Q X)
    (observationWeight_nonneg P Q X) (observationWeight_bound P Q X) hs hsb hg hgb
  refine hd.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  exact coordinateSquare_affine_eq_lift P Q hX hoverlap hM hs hsb hg hgb ht'

/-- Mean-zero bounded scores additionally provide the statistical probability
path, alongside the same actual coordinate-target derivative. -/
theorem coordinateSquare_legal_bridge (P : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c})
    {g s : Ω → ℝ} {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M) (hmean : ∫ ω, s ω ∂P = 0)
    (hg : StronglyMeasurable g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => coordinateSquare Q X g (affinePath P s t))
      (∫ ω, fixedWeightGradient P (MeasurableSpace.comap X inferInstance)
        (observationWeight P Q X) g ω * s ω ∂P) 0 ∧
      ∀ t, |t| < 1 / M → IsProbabilityMeasure (affinePath P s t) := by
  refine ⟨hasDerivAt_coordinateSquare P Q hX hoverlap hK hM hs hsb hg hgb, ?_⟩
  intro t ht
  exact fixed_weight_probability_path P hM hs hsb hmean ht

#print axioms cellMean_eq_condExp_on_nonzero_fiber
#print axioms cellMean_comp_eq_condExp
#print axioms coordinateSquare_affine_eq_lift
#print axioms hasDerivAt_coordinateSquare
#print axioms coordinateSquare_legal_bridge

end AutoEIF.FiniteConditionalFixedLaw
