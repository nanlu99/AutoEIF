import AutoEIF.NMDP2ReferenceDensityReads

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.NMDP2Stage0DensityReads

open AutoEIF.NMDP2Value
open AutoEIF.NMDP2BaselineDensityMatch
open AutoEIF.TrajectoryReferenceDensityBridge

/-- Law-only extraction of the argument in
`PolicyBaselineDensityMatch.map_fst_law_of_integrable`. The joint density's
section integrability remains explicit: the real-valued marginal is specified
by a Bochner integral and must be related to the pushforward's lower integral.
No policy-law bundle, positivity assumption or candidate appears. -/
theorem map_first_of_joint_density
    {Ω σ α : Type*} {m₀ : MeasurableSpace Ω}
    [MeasurableSpace σ] [MeasurableSpace α]
    {P : Measure[m₀] Ω} {ν : Measure σ} {μA : Measure α}
    {S : Ω → σ} {A : Ω → α} {fSA : σ → α → ℝ} {fS : σ → ℝ}
    [SigmaFinite ν] [SigmaFinite μA]
    (hpair : Measurable[m₀] (fun ω => (S ω, A ω)))
    (hf : Measurable (fun p : σ × α => fSA p.1 p.2))
    (hnonneg : ∀ s a, 0 ≤ fSA s a)
    (hlaw : P.map (fun ω => (S ω, A ω))
      = (ν.prod μA).withDensity (fun p => ENNReal.ofReal (fSA p.1 p.2)))
    (hmarg : ∀ s, fS s = ∫ a, fSA s a ∂μA)
    (hint : ∀ s, Integrable (fun a => fSA s a) μA) :
    P.map S = ν.withDensity (fun s => ENNReal.ofReal (fS s)) := by
  have hfst : P.map S = (P.map (fun ω => (S ω, A ω))).map Prod.fst := by
    rw [Measure.map_map measurable_fst hpair]
    rfl
  rw [hfst, hlaw]
  refine Measure.ext fun B hB => ?_
  have hset : (Prod.fst ⁻¹' B : Set (σ × α)) = B ×ˢ (Set.univ : Set α) := by
    ext p
    simp
  rw [Measure.map_apply measurable_fst hB,
    withDensity_apply _ (measurable_fst hB), withDensity_apply _ hB, hset]
  have hAE : AEMeasurable (fun p : σ × α => ENNReal.ofReal (fSA p.1 p.2))
      ((ν.prod μA).restrict (B ×ˢ (Set.univ : Set α))) :=
    hf.ennreal_ofReal.aemeasurable
  rw [setLIntegral_prod _ hAE]
  simp only [Measure.restrict_univ]
  refine setLIntegral_congr_fun hB fun s _ => ?_
  rw [← ofReal_integral_eq_lintegral_ofReal (hint s)
    (Filter.Eventually.of_forall fun a => hnonneg s a), hmarg s]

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

/-- The initial-state pushforward law, using `law01`, `marg0` and the explicit
action-section integrability needed by the Bochner marginal. -/
theorem map_S0_law_of_integrable
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    [SigmaFinite ν] [SigmaFinite μA]
    (hint0 : ∀ s, Integrable (fun a => f01 s a) μA) :
    P.map S0 = ν.withDensity (fun s => ENNReal.ofReal (f0 s)) := by
  exact map_first_of_joint_density (h.S0_meas₀.prodMk h.A0_meas₀)
    h.f01_meas h.f01_nonneg h.law01 h.marg0 hint0

/-- The baseline initial-state reference density, read at `S0`, is `f0`
almost surely. Nonnegativity is derived from `h.f0_nonneg`. -/
theorem referenceDensity_S0_eq
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    [SigmaFinite ν] [SigmaFinite μA]
    (hint0 : ∀ s, Integrable (fun a => f01 s a) μA) :
    referenceDensity S0 ν P =ᵐ[P] fun ω => f0 (S0 ω) := by
  exact referenceDensity_eq_of_map_withDensity h.S0_meas₀ ν h.f0_meas
    h.f0_nonneg (map_S0_law_of_integrable h hint0)

/-- The baseline stage-0 after-action reference density, read at `(S0,A0)`,
is `f01` almost surely, directly from `law01`. No section integrability is
needed for this after-action read. -/
theorem referenceDensity_pair01_eq
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    [SigmaFinite ν] [SigmaFinite μA] :
    referenceDensity (fun ω => (S0 ω, A0 ω)) (ν.prod μA) P
      =ᵐ[P] fun ω => f01 (S0 ω) (A0 ω) := by
  exact referenceDensity_eq_of_map_withDensity (h.S0_meas₀.prodMk h.A0_meas₀)
    (ν.prod μA) h.f01_meas (fun p => h.f01_nonneg p.1 p.2) h.law01

/-- The baseline stage-0 weight is the fixed evaluation-policy factor times
the baseline before-over-after reference-density ratio. This statement reads
both densities at `P`; it does not assert an identity at a moving law. -/
theorem W0_eq_policy_times_referenceRatio
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    [SigmaFinite ν] [SigmaFinite μA]
    (hint0 : ∀ s, Integrable (fun a => f01 s a) μA) :
    W0 pe0 f0 f01 S0 A0
      =ᵐ[P] fun ω => pe0 (A0 ω) (S0 ω)
        * referenceDensity S0 ν P ω
        / referenceDensity (fun ω' => (S0 ω', A0 ω')) (ν.prod μA) P ω := by
  filter_upwards [referenceDensity_S0_eq h hint0, referenceDensity_pair01_eq h]
    with ω hb ha
  simp only [W0, hb, ha]

#print axioms map_first_of_joint_density
#print axioms map_S0_law_of_integrable
#print axioms referenceDensity_S0_eq
#print axioms referenceDensity_pair01_eq
#print axioms W0_eq_policy_times_referenceRatio

end AutoEIF.NMDP2Stage0DensityReads
