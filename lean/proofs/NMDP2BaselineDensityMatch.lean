/-
# Two-stage baseline densities: the renderer's encoding, and the `f012` marginal

Two facts about `NMDP2Law`'s density fields, neither about differentiation, connect the
horizon-two source chain to a source binding of the two-stage non-Markov value.

**1. The encodings differ.** `trajectory_source_codegen` folds a history prefix
LEFT-NESTED, because the folding is horizon-general: the stage-1 after-history
coordinate is `(((S0, A0), S1), A1)` against `((ν ⊗ μA) ⊗ ν) ⊗ μA`. But
`NMDP2Law.law` states the pushforward STAGE-PAIRWISE, `((S0, A0), (S1, A1))`
against `(ν ⊗ μA) ⊗ (ν ⊗ μA)`. Those are different measurable encodings of the
same 4-tuple, so a bridge is needed.

The bridge is assembled from existing lemmas:

* `MeasurableEquiv.prodAssoc : (α × β) × γ ≃ᵐ α × β × γ` — Mathlib
  `MeasureTheory/MeasurableSpace/Embedding.lean`. At `α := σ × α'`, `β := σ`,
  `γ := α'` this IS the reshuffle `(((s,a),s'),a') ↦ ((s,a),(s',a'))`.
* `Measure.prodAssoc_prod` — Mathlib `MeasureTheory/Measure/Prod.lean`. At
  `μ := ν ⊗ μA`, `ν := ν`, `τ := μA` it carries `((ν ⊗ μA) ⊗ ν) ⊗ μA` to
  `(ν ⊗ μA) ⊗ (ν ⊗ μA)`, which is `law`'s reference measure as the same term.
* the density transport `(μ.map φ).withDensity h = (μ.withDensity (h ∘ φ)).map φ`
  is StatLean's `Measure.withDensity_map_eq_map_withDensity`
  (`ForMathlib/Contiguity.lean`, inside `namespace AsymptoticStatistics`),
  reproduced below with attribution.
* `Measure.map_measurableEquiv_injective` — Mathlib
  `MeasureTheory/Measure/Map.lean`.

**2. `marg012` is a BOCHNER integral.** `NMDP2Law.marg012` says
`f012 s a s' = ∫ a', f0123 s a s' a' ∂μA`. In Lean a Bochner integral of a
non-integrable function is `0` by convention, so that field does NOT determine
`∫⁻ a', ENNReal.ofReal (f0123 s a s' a') ∂μA`, which is what the pushforward
density is computed from: the Bochner side can be `0` while the lower Lebesgue
side is `∞`. The one-stage analogue is
`AutoEIF.PolicyBaselineDensityMatch.map_fst_law_of_integrable`, under μA-integrability
of the conditional density. The two-stage statement below takes the corresponding
hypothesis and follows the same route:
marginalise the last action with `Prod.fst`, then Tonelli over `B ×ˢ univ`.

The integrability hypothesis is the precondition that makes `marg012` mean what
its name says; a caller or a strengthened `NMDP2Law` supplies it.

Nothing here is stated about a candidate, a compiled derivative or a source
functional, and nothing here is a differentiation result.
-/
import AutoEIF.NMDP2Value

open MeasureTheory
-- `ℝ≥0∞` is scoped ENNReal notation; without this the local transport
-- lemma's density type does not parse .
open scoped ENNReal

namespace AutoEIF.NMDP2BaselineDensityMatch

open AutoEIF.NMDP2Value

-- The ambient σ-algebra is declared LAST on purpose: a sub-σ-algebra declared
-- after it would win instance search for `P.map` and `P.trim`.
variable {Ω : Type*} {sS0 sH0 sS1 sH1 m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} {σ' α' : Type*} [MeasurableSpace σ'] [MeasurableSpace α']
  {ν : Measure σ'} {μA : Measure α'}
  {S0 : Ω → σ'} {A0 : Ω → α'} {S1 : Ω → σ'} {A1 : Ω → α'} {R : Ω → ℝ}
  {f0 : σ' → ℝ} {f01 : σ' → α' → ℝ} {f012 : σ' → α' → σ' → ℝ}
  {f0123 : σ' → α' → σ' → α' → ℝ}
  {pe0 : α' → σ' → ℝ} {pe1 : α' → σ' → α' → σ' → ℝ}
  {q1 : σ' → α' → σ' → α' → ℝ} {g1 : σ' → α' → σ' → ℝ}
  {q0 : σ' → α' → ℝ} {g0 : σ' → ℝ}

/-- **Commuting `withDensity` past `Measure.map`**:
`(μ.map φ).withDensity h = (μ.withDensity (h ∘ φ)).map φ`.

This statement and proof are StatLean's `Measure.withDensity_map_eq_map_withDensity`
(`StatLean/AsymptoticStatistics/ForMathlib/Contiguity.lean`), reproduced here so that
the certificate does not import that module. -/
theorem withDensity_map_eq_map_withDensity {X Y : Type*} [MeasurableSpace X]
    [MeasurableSpace Y] (μ : Measure X) (φ : X → Y) (hφ : Measurable φ)
    (h : Y → ℝ≥0∞) (hh : Measurable h) :
    (μ.map φ).withDensity h = (μ.withDensity (h ∘ φ)).map φ := by
  refine Measure.ext (fun A hA => ?_)
  rw [withDensity_apply _ hA, Measure.map_apply hφ hA,
    withDensity_apply _ (hφ hA), setLIntegral_map hA hh hφ]
  rfl

/-- The 4-tuple coordinate in the RENDERER's left-nested encoding. -/
noncomputable def hist4 (S0 : Ω → σ') (A0 : Ω → α') (S1 : Ω → σ') (A1 : Ω → α') :
    Ω → ((σ' × α') × σ') × α' :=
  fun ω => (((S0 ω, A0 ω), S1 ω), A1 ω)

/-- The stage-1 BEFORE-history coordinate, in the renderer's encoding. -/
noncomputable def hist012 (S0 : Ω → σ') (A0 : Ω → α') (S1 : Ω → σ') :
    Ω → (σ' × α') × σ' :=
  fun ω => ((S0 ω, A0 ω), S1 ω)

/-- `prodAssoc` takes the renderer's nesting to the law's pairwise grouping. It
is a definitional identity, so it is `rfl` and the kernel checks it. -/
theorem prodAssoc_hist4 (S0 : Ω → σ') (A0 : Ω → α') (S1 : Ω → σ') (A1 : Ω → α') :
    (MeasurableEquiv.prodAssoc (α := σ' × α') (β := σ') (γ := α'))
        ∘ hist4 S0 A0 S1 A1
      = fun ω => ((S0 ω, A0 ω), (S1 ω, A1 ω)) := rfl

/-- **The law in the renderer's encoding.** Pure transport of `NMDP2Law.law`
through `prodAssoc`; no new density claim is made. -/
theorem law_nested
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    [SFinite ν] [SFinite μA] :
    P.map (hist4 S0 A0 S1 A1)
      = (((ν.prod μA).prod ν).prod μA).withDensity
          (fun p => ENNReal.ofReal (f0123 p.1.1.1 p.1.1.2 p.1.2 p.2)) := by
  have hnest : Measurable[m₀] (hist4 S0 A0 S1 A1) :=
    ((h.S0_meas₀.prodMk h.A0_meas₀).prodMk h.S1_meas₀).prodMk h.A1_meas₀
  have hg : Measurable (fun p : (σ' × α') × (σ' × α') =>
      ENNReal.ofReal (f0123 p.1.1 p.1.2 p.2.1 p.2.2)) := h.f0123_meas.ennreal_ofReal
  -- `map_measurableEquiv_injective` lives in `namespace MeasurableEquiv`, not
  -- in `MeasureTheory.Measure`: Map.lean closes `end Measure`/`end MeasureTheory`
  -- before opening it. Spelling it `Measure.…` is an unknown constant.
  refine MeasurableEquiv.map_measurableEquiv_injective
    (MeasurableEquiv.prodAssoc (α := σ' × α') (β := σ') (γ := α')) ?_
  rw [Measure.map_map (MeasurableEquiv.prodAssoc).measurable hnest,
    prodAssoc_hist4, h.law]
  -- The remaining goal is
  --   ((ν ⊗ μA) ⊗ (ν ⊗ μA)).withDensity g
  --     = map prodAssoc ((((ν ⊗ μA) ⊗ ν) ⊗ μA).withDensity (g ∘ prodAssoc))
  -- which is EXACTLY StatLean's transport lemma once the left reference measure
  -- is written as a pushforward. So `prodAssoc_prod` must be used RIGHT TO LEFT
  -- first; used left to right, it leaves the goal untouched.
  -- Supplied as a TERM, not through `rw`. The lemma's right-hand side writes
  -- the density as a composition `h ∘ φ` while this goal carries the explicit
  -- lambda `fun p => … p.1.1.1 …`; those are definitionally equal but not
  -- syntactically, so `rw` finds no instance of the pattern and silently leaves
  -- the goal .withDensity` form). `exact` closes it up to defeq.
  rw [← Measure.prodAssoc_prod]
  exact withDensity_map_eq_map_withDensity
    (((ν.prod μA).prod ν).prod μA)
    (MeasurableEquiv.prodAssoc (α := σ' × α') (β := σ') (γ := α'))
    (MeasurableEquiv.prodAssoc).measurable
    (fun p : (σ' × α') × (σ' × α') =>
      ENNReal.ofReal (f0123 p.1.1 p.1.2 p.2.1 p.2.2)) hg

/-- **The stage-1 before-history density is `f012`**, in the renderer's
encoding, under μA-integrability of the last action's conditional density.

The integrability hypothesis is what makes `NMDP2Law.marg012` -- a BOCHNER
integral -- determine the lower Lebesgue integral the pushforward density is
computed from. Without it the two can disagree: the Bochner side is `0` by
convention for a non-integrable integrand while the lintegral side is `∞`. The
one-stage statement `AutoEIF.PolicyBaselineDensityMatch.map_fst_law_of_integrable`
carries the same hypothesis for the same reason. -/
theorem map_h012_law_of_integrable
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    [SigmaFinite ν] [SigmaFinite μA]
    (hint : ∀ s a s', Integrable (fun a' => f0123 s a s' a') μA) :
    P.map (hist012 S0 A0 S1)
      = ((ν.prod μA).prod ν).withDensity
          (fun p => ENNReal.ofReal (f012 p.1.1 p.1.2 p.2)) := by
  have hnest : Measurable[m₀] (hist4 S0 A0 S1 A1) :=
    ((h.S0_meas₀.prodMk h.A0_meas₀).prodMk h.S1_meas₀).prodMk h.A1_meas₀
  have hfst : P.map (hist012 S0 A0 S1)
      = (P.map (hist4 S0 A0 S1 A1)).map Prod.fst := by
    rw [Measure.map_map measurable_fst hnest]
    rfl
  rw [hfst, law_nested h]
  refine Measure.ext fun B hB => ?_
  have hset : (Prod.fst ⁻¹' B : Set (((σ' × α') × σ') × α'))
      = B ×ˢ (Set.univ : Set α') := by
    ext p
    simp
  rw [Measure.map_apply measurable_fst hB,
    withDensity_apply _ (measurable_fst hB), withDensity_apply _ hB, hset]
  have hAE : AEMeasurable (fun p : ((σ' × α') × σ') × α' =>
      ENNReal.ofReal (f0123 p.1.1.1 p.1.1.2 p.1.2 p.2))
      ((((ν.prod μA).prod ν).prod μA).restrict (B ×ˢ (Set.univ : Set α'))) :=
    ((h.f0123_meas.comp
      (MeasurableEquiv.prodAssoc (α := σ' × α') (β := σ')
        (γ := α')).measurable).ennreal_ofReal).aemeasurable
  rw [setLIntegral_prod _ hAE]
  simp only [Measure.restrict_univ]
  refine setLIntegral_congr_fun hB fun p _ => ?_
  rw [← ofReal_integral_eq_lintegral_ofReal (hint p.1.1 p.1.2 p.2)
    (Filter.Eventually.of_forall fun a' => h.f0123_nonneg p.1.1 p.1.2 p.2 a'),
    h.marg012 p.1.1 p.1.2 p.2]

/-- The stage-1 before-history density is positive at the observed history
almost surely. The marginal-law and integrability hypotheses are exactly those
of `map_h012_law_of_integrable`; no pointwise positivity is asserted. -/
theorem ae_f012_pos
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0)
    [SigmaFinite ν] [SigmaFinite μA]
    (hint : ∀ s a s', Integrable (fun a' => f0123 s a s' a') μA) :
    ∀ᵐ ω ∂P, 0 < f012 (S0 ω) (A0 ω) (S1 ω) := by
  have hS : MeasurableSet {p : (σ' × α') × σ' | f012 p.1.1 p.1.2 p.2 ≤ 0} :=
    measurableSet_le h.f012_meas measurable_const
  have h0 : P.map (hist012 S0 A0 S1)
      {p : (σ' × α') × σ' | f012 p.1.1 p.1.2 p.2 ≤ 0} = 0 := by
    rw [map_h012_law_of_integrable h hint, withDensity_apply _ hS]
    have hz : Set.EqOn
        (fun p : (σ' × α') × σ' => ENNReal.ofReal (f012 p.1.1 p.1.2 p.2))
        (fun _ => 0) {p : (σ' × α') × σ' | f012 p.1.1 p.1.2 p.2 ≤ 0} :=
      fun p hp => ENNReal.ofReal_eq_zero.2 hp
    rw [setLIntegral_congr_fun hS hz]
    simp
  have hhist : Measurable[m₀] (hist012 S0 A0 S1) :=
    (h.S0_meas₀.prodMk h.A0_meas₀).prodMk h.S1_meas₀
  rw [Measure.map_apply hhist hS] at h0
  rw [ae_iff]
  refine measure_mono_null (fun ω hω => ?_) h0
  simp only [Set.mem_setOf_eq, not_lt] at hω
  exact hω

#print axioms ae_f012_pos

#print axioms prodAssoc_hist4
#print axioms law_nested
#print axioms map_h012_law_of_integrable

end AutoEIF.NMDP2BaselineDensityMatch
