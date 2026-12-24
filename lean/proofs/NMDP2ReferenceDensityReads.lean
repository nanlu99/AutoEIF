import AutoEIF.NMDP2BaselineDensityMatch
import AutoEIF.TrajectoryReferenceDensityBridge

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.NMDP2BaselineDensityMatch

open AutoEIF.NMDP2Value
open AutoEIF.TrajectoryReferenceDensityBridge

/-- A coordinate's reference-relative density, read at that coordinate, is the
nonnegative measurable density specified by its pushforward law. This uses only
the stated law and measurability; no policy-law bundle or positivity is needed. -/
theorem referenceDensity_eq_of_map_withDensity
    {Ω C : Type*} {m₀ : MeasurableSpace Ω} [MeasurableSpace C]
    {P : Measure[m₀] Ω} {X : Ω → C} {f : C → ℝ}
    (hX : Measurable[m₀] X) (ref : Measure C) [SigmaFinite ref]
    (hf : Measurable f) (hnonneg : ∀ c, 0 ≤ f c)
    (hlaw : P.map X = ref.withDensity (fun c => ENNReal.ofReal (f c))) :
    referenceDensity X ref P =ᵐ[P] fun ω => f (X ω) := by
  have hrn : (P.map X).rnDeriv ref
      =ᵐ[ref] fun c => ENNReal.ofReal (f c) := by
    rw [hlaw]
    exact Measure.rnDeriv_withDensity ref hf.ennreal_ofReal
  have hac : P.map X ≪ ref := by
    rw [hlaw]
    exact withDensity_absolutelyContinuous _ _
  have hmap : ∀ᵐ ω ∂P,
      ((P.map X).rnDeriv ref) (X ω) = ENNReal.ofReal (f (X ω)) :=
    ae_of_ae_map hX.aemeasurable (hac hrn)
  filter_upwards [hmap] with ω hω
  simp only [referenceDensity]
  rw [hω, ENNReal.toReal_ofReal (hnonneg (X ω))]

-- Keep the ambient measurable space last, as in the imported baseline module.
variable {Ω : Type*} {sS0 sH0 sS1 sH1 m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} {σ' α' : Type*} [MeasurableSpace σ'] [MeasurableSpace α']
  {ν : Measure σ'} {μA : Measure α'}
  {S0 : Ω → σ'} {A0 : Ω → α'} {S1 : Ω → σ'} {A1 : Ω → α'} {R : Ω → ℝ}
  {f0 : σ' → ℝ} {f01 : σ' → α' → ℝ} {f012 : σ' → α' → σ' → ℝ}
  {f0123 : σ' → α' → σ' → α' → ℝ}
  {pe0 : α' → σ' → ℝ} {pe1 : α' → σ' → α' → σ' → ℝ}
  {q1 : σ' → α' → σ' → α' → ℝ} {g1 : σ' → α' → σ' → ℝ}
  {q0 : σ' → α' → ℝ} {g0 : σ' → ℝ}

/-- The baseline joint reference density in the renderer's left-nested history
encoding, read at the observed joint history, is `f0123` almost surely. -/
theorem referenceDensity_hist4_eq
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    [SigmaFinite ν] [SigmaFinite μA] :
    referenceDensity (hist4 S0 A0 S1 A1) (((ν.prod μA).prod ν).prod μA) P
      =ᵐ[P] fun ω => f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω) := by
  have hhist : Measurable[m₀] (hist4 S0 A0 S1 A1) :=
    ((h.S0_meas₀.prodMk h.A0_meas₀).prodMk h.S1_meas₀).prodMk h.A1_meas₀
  have hf : Measurable (fun p : ((σ' × α') × σ') × α' =>
      f0123 p.1.1.1 p.1.1.2 p.1.2 p.2) :=
    h.f0123_meas.comp
      (MeasurableEquiv.prodAssoc (α := σ' × α') (β := σ') (γ := α')).measurable
  exact referenceDensity_eq_of_map_withDensity hhist (((ν.prod μA).prod ν).prod μA)
    hf (fun p => h.f0123_nonneg p.1.1.1 p.1.1.2 p.1.2 p.2) (law_nested h)

/-- The baseline stage-1 before-prefix reference density, read at that prefix,
is `f012` almost surely, with the marginal theorem's integrability
requirement. Nonnegativity is derived from `marg012` by `h.f012_nonneg`. -/
theorem referenceDensity_hist012_eq
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    [SigmaFinite ν] [SigmaFinite μA]
    (hint : ∀ s a s', Integrable (fun a' => f0123 s a s' a') μA) :
    referenceDensity (hist012 S0 A0 S1) ((ν.prod μA).prod ν) P
      =ᵐ[P] fun ω => f012 (S0 ω) (A0 ω) (S1 ω) := by
  have hhist : Measurable[m₀] (hist012 S0 A0 S1) :=
    (h.S0_meas₀.prodMk h.A0_meas₀).prodMk h.S1_meas₀
  exact referenceDensity_eq_of_map_withDensity hhist ((ν.prod μA).prod ν)
    h.f012_meas (fun p => h.f012_nonneg p.1.1 p.1.2 p.2)
    (map_h012_law_of_integrable h hint)

/-- The baseline stage-1 weight equals its evaluation-policy factor times the
before-over-after reference-density ratio. This is an equality of baseline
functions almost surely, not a moving-law source equivalence. -/
theorem W1_eq_policy_times_referenceRatio
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    [SigmaFinite ν] [SigmaFinite μA]
    (hint : ∀ s a s', Integrable (fun a' => f0123 s a s' a') μA) :
    W1 pe1 f012 f0123 S0 A0 S1 A1
      =ᵐ[P] fun ω => pe1 (A1 ω) (S0 ω) (A0 ω) (S1 ω)
        * referenceDensity (hist012 S0 A0 S1) ((ν.prod μA).prod ν) P ω
        / referenceDensity (hist4 S0 A0 S1 A1) (((ν.prod μA).prod ν).prod μA) P ω := by
  filter_upwards [referenceDensity_hist012_eq h hint, referenceDensity_hist4_eq h]
    with ω hb ha
  simp only [W1, hb, ha]

#print axioms referenceDensity_eq_of_map_withDensity
#print axioms referenceDensity_hist4_eq
#print axioms referenceDensity_hist012_eq
#print axioms W1_eq_policy_times_referenceRatio

end AutoEIF.NMDP2BaselineDensityMatch
