import AutoEIF.NMDP2Stage0DensityReads
import AutoEIF.TwoStepCoordinateSource

open MeasureTheory

namespace AutoEIF.NMDP2RenderedSource

open AutoEIF.NMDP2Value
open AutoEIF.NMDP2BaselineDensityMatch
open AutoEIF.NMDP2Stage0DensityReads
open AutoEIF.FinitePolicySourcePath
open AutoEIF.CoordinateDensityBridge
open AutoEIF.TrajectoryCoordinateSource
open AutoEIF.TrajectoryReferenceDensityBridge

/-- The two-stage source in coordinate-reference densities at its argument law.
The history-reading second policy matches `NMDP2Law`; the renderer's Markov
policy is the instance `fun a1 _ _ s1 => pe a1 s1`. The history coordinates and
their reference measures are left-nested together. -/
noncomputable def renderedSource
    {Ω σ α : Type*} {m₀ : MeasurableSpace Ω}
    [MeasurableSpace σ] [MeasurableSpace α]
    (Q : Measure[m₀] Ω) (ν : Measure σ) (μA : Measure α)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (R : Ω → ℝ)
    (pe0 : α → σ → ℝ) (pe1 : α → σ → α → σ → ℝ) : ℝ :=
  ∫ ω, R ω
    * (pe0 (A0 ω) (S0 ω) * referenceDensity S0 ν Q ω
      / referenceDensity (fun ω' => (S0 ω', A0 ω')) (ν.prod μA) Q ω)
    * (pe1 (A1 ω) (S0 ω) (A0 ω) (S1 ω)
      * referenceDensity (hist012 S0 A0 S1) ((ν.prod μA).prod ν) Q ω
      / referenceDensity (hist4 S0 A0 S1 A1) (((ν.prod μA).prod ν).prod μA) Q ω) ∂Q

-- The ambient measurable space stays last, matching the imported modules.
variable {Ω : Type*} {sS0 sH0 sS1 sH1 m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} {σ' α' : Type*} [MeasurableSpace σ'] [MeasurableSpace α']
  {ν : Measure σ'} {μA : Measure α'}
  {S0 : Ω → σ'} {A0 : Ω → α'} {S1 : Ω → σ'} {A1 : Ω → α'} {R : Ω → ℝ}
  {f0 : σ' → ℝ} {f01 : σ' → α' → ℝ} {f012 : σ' → α' → σ' → ℝ}
  {f0123 : σ' → α' → σ' → α' → ℝ}
  {pe0 : α' → σ' → ℝ} {pe1 : α' → σ' → α' → σ' → ℝ}
  {q1 : σ' → α' → σ' → α' → ℝ} {g1 : σ' → α' → σ' → ℝ}
  {q0 : σ' → α' → ℝ} {g0 : σ' → ℝ}

/-- The coordinate-reference source equals the two-stage library
source with the actual NMDP2 weights. Baseline weight identifications and
reference absolute continuity are proved from the law, not assumed. The four
comap scopes are coordinate scopes; no equality with the law's abstract
filtration is asserted. This is an identity at this `Q`, not a derivative or
path-admissibility theorem. -/
theorem renderedSource_eq_twoStepSource
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    (hS0 : Measurable[m₀] S0)
    (hH0 : Measurable[m₀] (fun ω => (S0 ω, A0 ω)))
    (hB1 : Measurable[m₀] (hist012 S0 A0 S1))
    (hA1 : Measurable[m₀] (hist4 S0 A0 S1 A1))
    (Q : Measure[m₀] Ω) [SigmaFinite ν] [SigmaFinite μA]
    [SigmaFinite (Q.map S0)] [SigmaFinite (P.map S0)]
    [SigmaFinite (P.trim (comap_le hS0))]
    [SigmaFinite (Q.map (fun ω => (S0 ω, A0 ω)))]
    [SigmaFinite (P.map (fun ω => (S0 ω, A0 ω)))]
    [SigmaFinite (P.trim (comap_le hH0))]
    [SigmaFinite (Q.map (hist012 S0 A0 S1))]
    [SigmaFinite (P.map (hist012 S0 A0 S1))]
    [SigmaFinite (P.trim (comap_le hB1))]
    [SigmaFinite (Q.map (hist4 S0 A0 S1 A1))]
    [SigmaFinite (P.map (hist4 S0 A0 S1 A1))]
    [SigmaFinite (P.trim (comap_le hA1))]
    (hint0 : ∀ s, Integrable (fun a => f01 s a) μA)
    (hint1 : ∀ s a s', Integrable (fun a' => f0123 s a s' a') μA)
    (hQP : Q ≪ P)
    (hposA0 : ∀ᵐ ω ∂P,
      referenceDensity (fun ω' => (S0 ω', A0 ω')) (ν.prod μA) P ω ≠ 0)
    (hposA1 : ∀ᵐ ω ∂P,
      referenceDensity (hist4 S0 A0 S1 A1) (((ν.prod μA).prod ν).prod μA) P ω ≠ 0)
    (hposQA0 : ∀ᵐ ω ∂P, coordinateDensity (fun ω' => (S0 ω', A0 ω')) P Q ω ≠ 0)
    (hposQA1 : ∀ᵐ ω ∂P, coordinateDensity (hist4 S0 A0 S1 A1) P Q ω ≠ 0) :
    renderedSource Q ν μA S0 A0 S1 A1 R pe0 pe1
      = twoStepSource (comap_le hS0) (comap_le hH0)
          (comap_le hB1) (comap_le hA1) P
          (W0 pe0 f0 f01 S0 A0) (W1 pe1 f012 f0123 S0 A0 S1 A1) R Q := by
  have hPrefB0 : P.map S0 ≪ ν := by
    rw [map_S0_law_of_integrable h hint0]
    exact withDensity_absolutelyContinuous _ _
  have hPrefA0 : P.map (fun ω => (S0 ω, A0 ω)) ≪ ν.prod μA := by
    rw [h.law01]
    exact withDensity_absolutelyContinuous _ _
  have hPrefB1 : P.map (hist012 S0 A0 S1) ≪ (ν.prod μA).prod ν := by
    rw [map_h012_law_of_integrable h hint1]
    exact withDensity_absolutelyContinuous _ _
  have hPrefA1 : P.map (hist4 S0 A0 S1 A1) ≪ ((ν.prod μA).prod ν).prod μA := by
    rw [law_nested h]
    exact withDensity_absolutelyContinuous _ _
  unfold renderedSource
  exact AutoEIF.TwoStepCoordinateSource.referenceSource_eq_twoStepSource
    hS0 hH0 hB1 hA1 ν (ν.prod μA) ((ν.prod μA).prod ν) (((ν.prod μA).prod ν).prod μA)
    P Q (W0 pe0 f0 f01 S0 A0) (W1 pe1 f012 f0123 S0 A0 S1 A1) R
    (fun ω => pe0 (A0 ω) (S0 ω))
    (fun ω => pe1 (A1 ω) (S0 ω) (A0 ω) (S1 ω))
    hQP hPrefB0 hPrefA0 hPrefB1 hPrefA1 hposA0 hposA1 hposQA0 hposQA1
    (W0_eq_policy_times_referenceRatio h hint0)
    (W1_eq_policy_times_referenceRatio h hint1)

#print axioms renderedSource_eq_twoStepSource

end AutoEIF.NMDP2RenderedSource
