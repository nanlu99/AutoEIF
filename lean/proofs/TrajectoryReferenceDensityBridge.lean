import AutoEIF.TrajectoryCoordinateSource

/-!
# Reference-relative and baseline-relative coordinate densities

An engine renders each history density against the prefix's OWN REFERENCE
measure, `((Q.map X).rnDeriv ref (X ω)).toReal`. `TrajectoryCoordinateSource`
works with the BASELINE-relative density,
`((Q.map X).rnDeriv (P.map X) (X ω)).toReal`. **These are different functions**,
so a source identity stated in one does not transfer to the other for free.

This module supplies the chain rule that relates them,

    referenceDensity X ref Q  =ᵐ[P]  coordinateDensity X P Q * referenceDensity X ref P

and then the consequence that matters for a trajectory source: in the
BEFORE-OVER-AFTER RATIO the two baseline factors separate out, so the engine's
reference-relative ratio at a moving argument law equals the baseline's own
reference-relative ratio times the baseline-relative ratio. The first factor is
the fixed weight a caller must identify with the evaluation policy over the
behaviour policy; the second is exactly what `updatedWeight` multiplies by.

This is the reconciliation of reference densities that `FinitePolicySourcePath`'s
docstring leaves to a caller. It needs the baseline history densities to be nonzero, which the route
theorems prove for their own printed denominators
(`PolicyValue.ae_fSA_pos`, and `NMDP2Value.ae_f01_pos` / `ae_f0123_pos`).

## Scope

The coordinates, the reference measures and the laws are arbitrary. This asserts
no engine
equality: it does not claim that any rendered source text equals
`oneStepSource`, only that the two density presentations are related as stated.
-/

open MeasureTheory

namespace AutoEIF.TrajectoryReferenceDensityBridge

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- The density an ENGINE renders: the argument law's pushforward density against
the coordinate's own reference measure, read at the coordinate's value. -/
noncomputable def referenceDensity {C : Type*} [MeasurableSpace C]
    (X : Ω → C) (ref : Measure C) (Q : Measure[m₀] Ω) : Ω → ℝ :=
  fun ω => (((Q.map X).rnDeriv ref) (X ω)).toReal

/-- **The chain rule, transported to the baseline law.** A reference-relative
coordinate density factors as the baseline-relative density times the baseline's
own reference-relative density. -/
theorem referenceDensity_eq_coordinateDensity_mul {C : Type*} [MeasurableSpace C]
    {X : Ω → C} (hX : Measurable[m₀] X) (ref : Measure C)
    (P Q : Measure[m₀] Ω) [SigmaFinite (Q.map X)] [SigmaFinite (P.map X)]
    [SigmaFinite ref] (hPref : P.map X ≪ ref) :
    referenceDensity X ref Q
      =ᵐ[P] fun ω =>
        AutoEIF.TrajectoryCoordinateSource.coordinateDensity X P Q ω
          * referenceDensity X ref P ω := by
  have h := Measure.rnDeriv_mul_rnDeriv' (μ := Q.map X) (ν := P.map X)
    (κ := ref) hPref
  filter_upwards [ae_of_ae_map hX.aemeasurable h] with ω hω
  simp only [referenceDensity, AutoEIF.TrajectoryCoordinateSource.coordinateDensity]
  rw [← hω, Pi.mul_apply, ENNReal.toReal_mul]

/-- **The ratio form.** In the before-over-after ratio the baseline factors
separate: the engine's reference-relative ratio is the baseline's own
reference-relative ratio times the baseline-relative ratio. The baseline
densities must be nonzero, which the engines already supply for their printed
denominators. -/
theorem referenceRatio_eq_baselineRatio_mul {CB CA : Type*}
    [MeasurableSpace CB] [MeasurableSpace CA] {XB : Ω → CB} {XA : Ω → CA}
    (hXB : Measurable[m₀] XB) (hXA : Measurable[m₀] XA)
    (refB : Measure CB) (refA : Measure CA) (P Q : Measure[m₀] Ω)
    [SigmaFinite (Q.map XB)] [SigmaFinite (P.map XB)] [SigmaFinite refB]
    [SigmaFinite (Q.map XA)] [SigmaFinite (P.map XA)] [SigmaFinite refA]
    (hPrefB : P.map XB ≪ refB) (hPrefA : P.map XA ≪ refA)
    (hposA : ∀ᵐ ω ∂P, referenceDensity XA refA P ω ≠ 0)
    (hposQA : ∀ᵐ ω ∂P,
      AutoEIF.TrajectoryCoordinateSource.coordinateDensity XA P Q ω ≠ 0) :
    (fun ω => referenceDensity XB refB Q ω / referenceDensity XA refA Q ω)
      =ᵐ[P] fun ω =>
        (referenceDensity XB refB P ω / referenceDensity XA refA P ω)
          * (AutoEIF.TrajectoryCoordinateSource.coordinateDensity XB P Q ω
            / AutoEIF.TrajectoryCoordinateSource.coordinateDensity XA P Q ω) := by
  filter_upwards [referenceDensity_eq_coordinateDensity_mul hXB refB P Q hPrefB,
    referenceDensity_eq_coordinateDensity_mul hXA refA P Q hPrefA,
    hposA, hposQA] with ω hb ha hA hQA
  rw [hb, ha]
  field_simp

#print axioms referenceDensity_eq_coordinateDensity_mul
#print axioms referenceRatio_eq_baselineRatio_mul

end AutoEIF.TrajectoryReferenceDensityBridge
