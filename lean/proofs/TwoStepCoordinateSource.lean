import AutoEIF.TrajectoryReferenceDensityBridge

open MeasureTheory

namespace AutoEIF.TwoStepCoordinateSource

open AutoEIF.FinitePolicySourcePath
open AutoEIF.CoordinateDensityBridge
open AutoEIF.TrajectoryCoordinateSource
open AutoEIF.TrajectoryReferenceDensityBridge

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}
  {CB₀ CA₀ CB₁ CA₁ : Type*}
  [MeasurableSpace CB₀] [MeasurableSpace CA₀]
  [MeasurableSpace CB₁] [MeasurableSpace CA₁]
  {XB₀ : Ω → CB₀} {XA₀ : Ω → CA₀} {XB₁ : Ω → CB₁} {XA₁ : Ω → CA₁}

/-- The two-stage source uses both actual argument-law coordinate ratios and
is integrated against that same argument law. The four history coordinates
have independent codomains; this theorem asserts no filtration or model. -/
theorem twoStepSource_eq_coordinateSource
    (hXB₀ : Measurable[m₀] XB₀) (hXA₀ : Measurable[m₀] XA₀)
    (hXB₁ : Measurable[m₀] XB₁) (hXA₁ : Measurable[m₀] XA₁)
    (P Q : Measure[m₀] Ω) (W₀ W₁ R : Ω → ℝ)
    [SFinite (Q.map XB₀)] [SigmaFinite (P.map XB₀)]
    [SigmaFinite (P.trim (comap_le hXB₀))]
    [SFinite (Q.map XA₀)] [SigmaFinite (P.map XA₀)]
    [SigmaFinite (P.trim (comap_le hXA₀))]
    [SFinite (Q.map XB₁)] [SigmaFinite (P.map XB₁)]
    [SigmaFinite (P.trim (comap_le hXB₁))]
    [SFinite (Q.map XA₁)] [SigmaFinite (P.map XA₁)]
    [SigmaFinite (P.trim (comap_le hXA₁))]
    (hQP : Q ≪ P) :
    twoStepSource (comap_le hXB₀) (comap_le hXA₀)
        (comap_le hXB₁) (comap_le hXA₁) P W₀ W₁ R Q
      = ∫ ω, R ω
          * (W₀ ω * coordinateDensity XB₀ P Q ω / coordinateDensity XA₀ P Q ω)
          * (W₁ ω * coordinateDensity XB₁ P Q ω / coordinateDensity XA₁ P Q ω) ∂Q := by
  unfold twoStepSource
  refine integral_congr_ae ?_
  filter_upwards [hQP.ae_le
      (updatedWeight_eq_coordinateRatio hXB₀ hXA₀ P Q W₀ hQP),
    hQP.ae_le (updatedWeight_eq_coordinateRatio hXB₁ hXA₁ P Q W₁ hQP)]
    with ω h₀ h₁
  rw [h₀, h₁]

/-- A reference-relative two-stage source equals `twoStepSource` when its two
fixed baseline weights have been identified. The weight identities are explicit
generic premises to be discharged by actual baseline density lemmas in an
application. Nonzero conditions distinguish baseline after-densities from the
coordinate densities of this particular argument law `Q`. Nothing quantifies
over every argument law or over all path times. -/
theorem referenceSource_eq_twoStepSource
    (hXB₀ : Measurable[m₀] XB₀) (hXA₀ : Measurable[m₀] XA₀)
    (hXB₁ : Measurable[m₀] XB₁) (hXA₁ : Measurable[m₀] XA₁)
    (refB₀ : Measure CB₀) (refA₀ : Measure CA₀)
    (refB₁ : Measure CB₁) (refA₁ : Measure CA₁)
    (P Q : Measure[m₀] Ω) (W₀ W₁ R π₀ π₁ : Ω → ℝ)
    [SigmaFinite refB₀] [SigmaFinite refA₀]
    [SigmaFinite refB₁] [SigmaFinite refA₁]
    [SigmaFinite (Q.map XB₀)] [SigmaFinite (P.map XB₀)]
    [SigmaFinite (P.trim (comap_le hXB₀))]
    [SigmaFinite (Q.map XA₀)] [SigmaFinite (P.map XA₀)]
    [SigmaFinite (P.trim (comap_le hXA₀))]
    [SigmaFinite (Q.map XB₁)] [SigmaFinite (P.map XB₁)]
    [SigmaFinite (P.trim (comap_le hXB₁))]
    [SigmaFinite (Q.map XA₁)] [SigmaFinite (P.map XA₁)]
    [SigmaFinite (P.trim (comap_le hXA₁))]
    (hQP : Q ≪ P)
    (hPrefB₀ : P.map XB₀ ≪ refB₀) (hPrefA₀ : P.map XA₀ ≪ refA₀)
    (hPrefB₁ : P.map XB₁ ≪ refB₁) (hPrefA₁ : P.map XA₁ ≪ refA₁)
    (hposA₀ : ∀ᵐ ω ∂P, referenceDensity XA₀ refA₀ P ω ≠ 0)
    (hposA₁ : ∀ᵐ ω ∂P, referenceDensity XA₁ refA₁ P ω ≠ 0)
    (hposQA₀ : ∀ᵐ ω ∂P, coordinateDensity XA₀ P Q ω ≠ 0)
    (hposQA₁ : ∀ᵐ ω ∂P, coordinateDensity XA₁ P Q ω ≠ 0)
    (hW₀ : W₀ =ᵐ[P] fun ω =>
      π₀ ω * referenceDensity XB₀ refB₀ P ω / referenceDensity XA₀ refA₀ P ω)
    (hW₁ : W₁ =ᵐ[P] fun ω =>
      π₁ ω * referenceDensity XB₁ refB₁ P ω / referenceDensity XA₁ refA₁ P ω) :
    (∫ ω, R ω
      * (π₀ ω * referenceDensity XB₀ refB₀ Q ω / referenceDensity XA₀ refA₀ Q ω)
      * (π₁ ω * referenceDensity XB₁ refB₁ Q ω / referenceDensity XA₁ refA₁ Q ω) ∂Q)
      = twoStepSource (comap_le hXB₀) (comap_le hXA₀)
          (comap_le hXB₁) (comap_le hXA₁) P W₀ W₁ R Q := by
  rw [twoStepSource_eq_coordinateSource hXB₀ hXA₀ hXB₁ hXA₁ P Q W₀ W₁ R hQP]
  have hsplit₀ := referenceRatio_eq_baselineRatio_mul hXB₀ hXA₀ refB₀ refA₀ P Q
    hPrefB₀ hPrefA₀ hposA₀ hposQA₀
  have hsplit₁ := referenceRatio_eq_baselineRatio_mul hXB₁ hXA₁ refB₁ refA₁ P Q
    hPrefB₁ hPrefA₁ hposA₁ hposQA₁
  refine integral_congr_ae ?_
  filter_upwards [hQP.ae_le hsplit₀, hQP.ae_le hsplit₁,
    hQP.ae_le hW₀, hQP.ae_le hW₁] with ω hs₀ hs₁ hw₀ hw₁
  have hf₀ : π₀ ω * referenceDensity XB₀ refB₀ Q ω / referenceDensity XA₀ refA₀ Q ω
      = W₀ ω * coordinateDensity XB₀ P Q ω / coordinateDensity XA₀ P Q ω := by
    rw [mul_div_assoc, hs₀, hw₀]
    ring
  have hf₁ : π₁ ω * referenceDensity XB₁ refB₁ Q ω / referenceDensity XA₁ refA₁ Q ω
      = W₁ ω * coordinateDensity XB₁ P Q ω / coordinateDensity XA₁ P Q ω := by
    rw [mul_div_assoc, hs₁, hw₁]
    ring
  rw [hf₀, hf₁]

#print axioms twoStepSource_eq_coordinateSource
#print axioms referenceSource_eq_twoStepSource

end AutoEIF.TwoStepCoordinateSource
