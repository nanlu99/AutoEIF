import AutoEIF.PolicyValue
import AutoEIF.TrajectoryReferenceDensityBridge

/-!
# The baseline's reference-relative coordinate densities are the engine's densities

`TrajectoryReferenceDensityBridge` reduces the engine's reference-relative source
to a FIXED factor, the baseline's own before-over-after reference ratio, times
the baseline-relative ratio that `updatedWeight` multiplies by. This module
identifies that fixed factor with the densities `AutoEIF.PolicyValue` actually
names, which is the remaining half of the `W = pi_e * f_before / f_after`
obligation.

## What is unconditional

The AFTER-action identification needs nothing beyond the engine's own `law`
field: the pair's pushforward is by definition `(ν ⊗ μA)` weighted by `fSA`, so
its Radon--Nikodym derivative against that reference IS `fSA`.

## What is NOT implied by the engine's hypotheses

The BEFORE-action identification is *not* available from `PolicyValueLaw` as it
stands; this is a property of the engine's hypotheses.

`PolicyValueLaw.marginal` states `fS s = ∫ a, fSA s a ∂μA` as a BOCHNER
integral. In Lean a Bochner integral of a non-integrable function is `0` by
convention, so that field does NOT determine
`∫⁻ a, ENNReal.ofReal (fSA s a) ∂μA`, which is what the marginal pushforward
density is computed from. Without μA-integrability of `fSA s ·` the two can
disagree: the Bochner side can be `0` while the lower Lebesgue side is `∞`.

The before-action identification is therefore proved only under that
integrability, as `map_fst_law_of_integrable` below. The statement is

    (hint : ∀ s, Integrable (fun a => fSA s a) μA) →
      P.map S = ν.withDensity (fun s => ENNReal.ofReal (fS s))

and the route is `Measure.map_map` to the pair's law, then the engine's `law`
field, then Tonelli over `B ×ˢ univ` for the lower Lebesgue integral. The
integrability hypothesis is the precondition that makes the engine's own
`marginal` field mean what its name says; a caller or a strengthened
`PolicyValueLaw` supplies it.

## Scope

This binds no candidate, no compiled derivative and no original case.
-/

open MeasureTheory
open AutoEIF.PolicyValue
open AutoEIF.TrajectoryReferenceDensityBridge

namespace AutoEIF.PolicyBaselineDensityMatch

variable {Ω σ α : Type*} {sSA sS m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  [MeasurableSpace σ] {ν : Measure σ} [MeasurableSpace α] {μA : Measure α}
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {fSA : σ → α → ℝ} {fS : σ → ℝ}
  {pe : α → σ → ℝ} {q : σ → α → ℝ} {g : σ → ℝ}

/-- **The after-action density, unconditionally.** The pair's pushforward density
against the product reference measure is the engine's `fSA`. This is the engine's
`law` field plus uniqueness of a Radon--Nikodym derivative. -/
theorem rnDeriv_pair_eq_fSA
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [SigmaFinite ν] [SigmaFinite μA] :
    (P.map (fun ω => (S ω, A ω))).rnDeriv (ν.prod μA)
      =ᵐ[ν.prod μA] fun p => ENNReal.ofReal (fSA p.1 p.2) := by
  rw [h.law]
  exact Measure.rnDeriv_withDensity (ν.prod μA)
    (h.fSA_meas.ennreal_ofReal)

/-- **The after-action reference density is `fSA` read at the coordinate.** -/
theorem referenceDensity_pair_eq
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [SigmaFinite ν] [SigmaFinite μA] :
    referenceDensity (fun ω => (S ω, A ω)) (ν.prod μA) P
      =ᵐ[P] fun ω => fSA (S ω) (A ω) := by
  have hmap : ∀ᵐ ω ∂P,
      ((P.map (fun ω' => (S ω', A ω'))).rnDeriv (ν.prod μA)) (S ω, A ω)
        = ENNReal.ofReal (fSA (S ω) (A ω)) := by
    have hac : P.map (fun ω => (S ω, A ω)) ≪ ν.prod μA := by
      rw [h.law]; exact withDensity_absolutelyContinuous _ _
    exact ae_of_ae_map h.pair_meas.aemeasurable
      (hac (rnDeriv_pair_eq_fSA h))
  filter_upwards [hmap] with ω hω
  simp only [referenceDensity]
  rw [hω, ENNReal.toReal_ofReal (h.fSA_nonneg _ _)]

/-- **The before-action marginal law, given the integrability the engine's
`marginal` field needs to mean what it says.** See the module note: a Bochner
integral of a non-integrable function is zero by convention, so `marginal` alone
does not determine the lower Lebesgue integral the marginal pushforward density
is computed from. The integrability is what makes that field mean what its name
says. -/
theorem map_fst_law_of_integrable
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [SigmaFinite ν] [SigmaFinite μA]
    (hint : ∀ s, Integrable (fun a => fSA s a) μA) :
    P.map S = ν.withDensity (fun s => ENNReal.ofReal (fS s)) := by
  have hfst : P.map S = (P.map (fun ω => (S ω, A ω))).map Prod.fst := by
    rw [Measure.map_map measurable_fst h.pair_meas]
    rfl
  rw [hfst, h.law]
  refine Measure.ext fun B hB => ?_
  have hset : (Prod.fst ⁻¹' B : Set (σ × α)) = B ×ˢ (Set.univ : Set α) := by
    ext p
    simp
  rw [Measure.map_apply measurable_fst hB,
    withDensity_apply _ (measurable_fst hB), withDensity_apply _ hB, hset]
  have hAE : AEMeasurable (fun p : σ × α => ENNReal.ofReal (fSA p.1 p.2))
      ((ν.prod μA).restrict (B ×ˢ (Set.univ : Set α))) :=
    (h.fSA_meas.ennreal_ofReal).aemeasurable
  rw [setLIntegral_prod _ hAE]
  simp only [Measure.restrict_univ]
  refine setLIntegral_congr_fun hB fun s _ => ?_
  rw [← ofReal_integral_eq_lintegral_ofReal (hint s)
    (Filter.Eventually.of_forall fun a => h.fSA_nonneg s a), h.marginal s]

/-- **The before-action reference density is `fS` read at the coordinate.** -/
theorem referenceDensity_fst_eq
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [SigmaFinite ν] [SigmaFinite μA]
    (hint : ∀ s, Integrable (fun a => fSA s a) μA) :
    referenceDensity S ν P =ᵐ[P] fun ω => fS (S ω) := by
  have hlaw := map_fst_law_of_integrable h hint
  have hrn : (P.map S).rnDeriv ν =ᵐ[ν] fun s => ENNReal.ofReal (fS s) := by
    rw [hlaw]
    exact Measure.rnDeriv_withDensity ν (h.fS_meas.ennreal_ofReal)
  have hac : P.map S ≪ ν := by
    rw [hlaw]; exact withDensity_absolutelyContinuous _ _
  have hmap : ∀ᵐ ω ∂P, ((P.map S).rnDeriv ν) (S ω) = ENNReal.ofReal (fS (S ω)) :=
    ae_of_ae_map h.S_meas₀.aemeasurable (hac hrn)
  filter_upwards [hmap] with ω hω
  simp only [referenceDensity]
  rw [hω, ENNReal.toReal_ofReal (h.fS_nonneg _)]

/-- **The evaluation-policy factor identity.** The FIXED weight that the
chain-rule bridge isolates — the evaluation policy times the baseline's own
before-over-after reference ratio — IS the engine's `weight`. With the bridge,
this completes the `W = pi_e * f_before / f_after` identification: nothing is
assumed about the rendered weight, it is computed from the engine's own law. -/
theorem weight_eq_policy_times_referenceRatio
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [SigmaFinite ν] [SigmaFinite μA]
    (hint : ∀ s, Integrable (fun a => fSA s a) μA) :
    weight pe fS fSA S A
      =ᵐ[P] fun ω => pe (A ω) (S ω)
        * referenceDensity S ν P ω
        / referenceDensity (fun ω' => (S ω', A ω')) (ν.prod μA) P ω := by
  filter_upwards [referenceDensity_fst_eq h hint, referenceDensity_pair_eq h]
    with ω hb ha
  simp only [weight, hb, ha]

#print axioms rnDeriv_pair_eq_fSA
#print axioms referenceDensity_pair_eq
#print axioms map_fst_law_of_integrable
#print axioms referenceDensity_fst_eq
#print axioms weight_eq_policy_times_referenceRatio

end AutoEIF.PolicyBaselineDensityMatch
