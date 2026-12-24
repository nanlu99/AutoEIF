/-
Finite-coordinate lift of a fixed law, with an explicit overlap condition.

The observation space may be arbitrary. The coordinate space C is finite with
measurable singletons, hence discrete as a measurable space. Given a baseline
probability P, measurable X, and fixed coordinate probability Q, set

  r(c) = (Q {c}).toReal / ((P.map X) {c}).toReal,
  w(omega) = r(X omega),    Qlift = P.withDensity (ofReal composed with w).

On a zero baseline cell Lean's real division defines r=0. The explicit overlap
condition ensures that Q also assigns zero mass to such a cell. The map identity
below is proved from singleton masses, not assumed. A finite bound is the sum of
the nonnegative r(c); it is derived, not a new overlap-strength assumption.

All P, Q, X and w in these statements are baseline objects. In particular, a
later use with a varying conditional integrand must keep this lift fixed.
This module proves no conditional representative identity, source translation,
candidate binding, derivative, EIF, or all-QMD claim. Continuous coordinate
spaces and general data-fusion targets are outside its scope.
-/
import Mathlib.MeasureTheory.Measure.Dirac
import Mathlib.MeasureTheory.Measure.WithDensity
import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap

open MeasureTheory
open scoped ENNReal BigOperators

namespace AutoEIF.FiniteFixedLawLift

variable {Ω C : Type*} [MeasurableSpace Ω] [MeasurableSpace C]
  [Fintype C] [MeasurableSingletonClass C]

/-- Baseline coordinate density ratio; division by a zero cell is zero. -/
noncomputable def coordinateWeight (P : Measure Ω) (Q : Measure C)
    (X : Ω → C) (c : C) : ℝ :=
  (Q {c}).toReal / ((P.map X) {c}).toReal

/-- Pullback of the fixed baseline coordinate ratio to the observation space. -/
noncomputable def observationWeight (P : Measure Ω) (Q : Measure C)
    (X : Ω → C) (ω : Ω) : ℝ := coordinateWeight P Q X (X ω)

/-- An explicit finite bound, obtained by summing all coordinate ratios. -/
noncomputable def weightBound (P : Measure Ω) (Q : Measure C) (X : Ω → C) : ℝ :=
  ∑ c : C, coordinateWeight P Q X c

/-- Fixed same-observation-space lift of Q, based on P and X. -/
noncomputable def liftedLaw (P : Measure Ω) (Q : Measure C) (X : Ω → C) : Measure Ω :=
  P.withDensity (fun ω => ENNReal.ofReal (observationWeight P Q X ω))

theorem coordinateWeight_nonneg (P : Measure Ω) (Q : Measure C) (X : Ω → C) (c : C) :
    0 ≤ coordinateWeight P Q X c := by
  exact div_nonneg ENNReal.toReal_nonneg ENNReal.toReal_nonneg

theorem coordinateWeight_zero_of_baseline_zero (P : Measure Ω) (Q : Measure C)
    (X : Ω → C) {c : C} (hc : (P.map X) {c} = 0) :
    coordinateWeight P Q X c = 0 := by
  simp [coordinateWeight, hc]

theorem observationWeight_nonneg (P : Measure Ω) (Q : Measure C) (X : Ω → C) (ω : Ω) :
    0 ≤ observationWeight P Q X ω := coordinateWeight_nonneg P Q X (X ω)

theorem weightBound_nonneg (P : Measure Ω) (Q : Measure C) (X : Ω → C) :
    0 ≤ weightBound P Q X := by
  exact Finset.sum_nonneg fun c _ => coordinateWeight_nonneg P Q X c

theorem observationWeight_bound (P : Measure Ω) (Q : Measure C) (X : Ω → C) :
    ∀ ω, |observationWeight P Q X ω| ≤ weightBound P Q X := by
  intro ω
  rw [abs_of_nonneg (observationWeight_nonneg P Q X ω)]
  exact Finset.single_le_sum (fun c _ => coordinateWeight_nonneg P Q X c)
    (Finset.mem_univ (X ω))

theorem observationWeight_measurable (P : Measure Ω) (Q : Measure C)
    {X : Ω → C} (hX : Measurable X) : Measurable (observationWeight P Q X) := by
  exact (Measurable.of_discrete (f := coordinateWeight P Q X)).comp hX

/-- The weight is measurable with respect to exactly the coordinate sigma
algebra, which is the useful stronger fact for conditional pull-out. -/
theorem observationWeight_stronglyMeasurable_comap (P : Measure Ω) (Q : Measure C)
    (X : Ω → C) :
    StronglyMeasurable[MeasurableSpace.comap X inferInstance] (observationWeight P Q X) := by
  have hX : Measurable[MeasurableSpace.comap X inferInstance] X :=
    measurable_iff_comap_le.mpr le_rfl
  exact ((Measurable.of_discrete (f := coordinateWeight P Q X)).comp hX).stronglyMeasurable

/-- Positivity of baseline mass on every positive Q cell implies the explicit
zero-cell compatibility required by density reweighting. -/
theorem fixed_zero_of_baseline_zero (P : Measure Ω) (Q : Measure C) (X : Ω → C)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c})
    {c : C} (hc : (P.map X) {c} = 0) : Q {c} = 0 := by
  by_contra hq
  have hp := hoverlap c (bot_lt_iff_ne_bot.mpr hq)
  simpa [hc] using hp

/-- The reweighted mass of each coordinate atom is the requested fixed mass. -/
theorem coordinateWeight_mass (P : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c}) (c : C) :
    ENNReal.ofReal (coordinateWeight P Q X c) * (P.map X) {c} = Q {c} := by
  letI : IsProbabilityMeasure (P.map X) := Measure.isProbabilityMeasure_map hX.aemeasurable
  by_cases hc : (P.map X) {c} = 0
  · have hq := fixed_zero_of_baseline_zero P Q X hoverlap hc
    simp [hc, hq]
  · unfold coordinateWeight
    rw [ENNReal.ofReal_div_of_pos (ENNReal.toReal_pos hc (measure_ne_top _ _)),
      ENNReal.ofReal_toReal (measure_ne_top Q _),
      ENNReal.ofReal_toReal (measure_ne_top (P.map X) _),
      ENNReal.div_mul_cancel hc (measure_ne_top _ _)]

/-- Exact finite-coordinate lift, proved for arbitrary observation spaces. -/
theorem map_liftedLaw (P : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c}) :
    (liftedLaw P Q X).map X = Q := by
  apply Measure.ext_of_singleton
  intro c
  rw [Measure.map_apply hX (measurableSet_singleton c), liftedLaw,
    withDensity_apply _ (hX (measurableSet_singleton c))]
  calc
    _ = ∫⁻ _ in X ⁻¹' {c}, ENNReal.ofReal (coordinateWeight P Q X c) ∂P := by
      apply setLIntegral_congr_fun (hX (measurableSet_singleton c))
      intro ω hω
      have he : X ω = c := by
        simpa only [Set.mem_preimage, Set.mem_singleton_iff] using hω
      simp only [observationWeight, he]
    _ = ENNReal.ofReal (coordinateWeight P Q X c) * P (X ⁻¹' {c}) :=
      setLIntegral_const _ _
    _ = ENNReal.ofReal (coordinateWeight P Q X c) * (P.map X) {c} := by
      rw [Measure.map_apply hX (measurableSet_singleton c)]
    _ = Q {c} := coordinateWeight_mass P Q hX hoverlap c

/-- In contrast to an arbitrary bounded weight, this normalized fixed-law
lift is a probability measure, as a consequence of its proved pushforward. -/
theorem liftedLaw_probability (P : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c}) :
    IsProbabilityMeasure (liftedLaw P Q X) := by
  letI : IsProbabilityMeasure ((liftedLaw P Q X).map X) := by
    rw [map_liftedLaw P Q hX hoverlap]
    infer_instance
  exact Measure.isProbabilityMeasure_of_map X

/-- Every real-valued coordinate test function has the same integral under
Q as its pullback under the lifted observation-space measure. -/
theorem integral_coordinate_lift (P : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c}) (f : C → ℝ) :
    (∫ c, f c ∂Q) = ∫ ω, f (X ω) ∂(liftedLaw P Q X) := by
  calc
    _ = ∫ c, f c ∂((liftedLaw P Q X).map X) := by
      rw [map_liftedLaw P Q hX hoverlap]
    _ = _ := integral_map_of_stronglyMeasurable hX
      (Measurable.of_discrete (f := f)).stronglyMeasurable

/-- The same exact coordinate integral as a weighted baseline integral. -/
theorem integral_coordinate_weighted (P : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c}) (f : C → ℝ) :
    (∫ c, f c ∂Q) = ∫ ω, observationWeight P Q X ω * f (X ω) ∂P := by
  rw [integral_coordinate_lift P Q hX hoverlap, liftedLaw,
    integral_withDensity_eq_integral_toReal_smul
      (observationWeight_measurable P Q hX).ennreal_ofReal
      (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  apply integral_congr_ae
  exact Filter.Eventually.of_forall fun ω => by
    change (ENNReal.ofReal (observationWeight P Q X ω)).toReal • f (X ω) =
      observationWeight P Q X ω * f (X ω)
    rw [smul_eq_mul, ENNReal.toReal_ofReal (observationWeight_nonneg P Q X ω)]

#print axioms observationWeight_bound
#print axioms observationWeight_stronglyMeasurable_comap
#print axioms coordinateWeight_mass
#print axioms map_liftedLaw
#print axioms liftedLaw_probability
#print axioms integral_coordinate_lift
#print axioms integral_coordinate_weighted

end AutoEIF.FiniteFixedLawLift
