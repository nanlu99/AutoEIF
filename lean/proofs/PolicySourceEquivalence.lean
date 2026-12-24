import AutoEIF.PolicyBaselineDensityMatch

/-!
# The rendered one-stage trajectory source IS the library's `oneStepSource`

An engine renders the one-stage policy-value source, at an argument law `Q`, as

    ∫ ω, R ω * (pe (A ω) (S ω) * refDens_before Q ω / refDens_after Q ω) ∂Q

with each density the argument law's pushforward density against the coordinate's
OWN reference measure. `AutoEIF.FinitePolicySourcePath.oneStepSource` instead
multiplies a FIXED baseline weight by the ratio of BASELINE-relative restricted
marginal densities.

This module proves the two are the same number. It is the source-representation
equivalence a fourth binding needs, and it is composed entirely out of results
already proved rather than re-derived:

* `TrajectoryReferenceDensityBridge.referenceRatio_eq_baselineRatio_mul` splits
  the argument law's reference ratio into the BASELINE's reference ratio times
  the baseline-relative ratio;
* `PolicyBaselineDensityMatch.weight_eq_policy_times_referenceRatio` identifies
  the evaluation policy times that baseline reference ratio with the engine's own
  `weight`;
* `TrajectoryCoordinateSource.updatedWeight_eq_coordinateRatio` recognises the
  remaining baseline-relative ratio as exactly what `updatedWeight` multiplies
  by.

So the rendered source equals `oneStepSource` taken at the engine's `weight`.
Nothing is assumed about the rendered text: the weight is computed from the
engine's own law.

## Scope

The identity is stated a.e. under the BASELINE and transported to the argument
law by absolute continuity, which is what an affine tilt supplies. It needs the
baseline history densities to be nonzero and the argument-law after-action
density to be nonzero, which are hypotheses a caller discharges from the
engine's own positivity lemmas.

This does NOT assert that any particular rendered TEXT is this expression — that
is a codegen obligation, checked by the runner, not a theorem. It binds no
candidate and no compiled derivative.
-/

open MeasureTheory
open AutoEIF.PolicyValue
open AutoEIF.FinitePolicySourcePath
open AutoEIF.CoordinateDensityBridge
open AutoEIF.TrajectoryCoordinateSource
open AutoEIF.TrajectoryReferenceDensityBridge
open AutoEIF.PolicyBaselineDensityMatch

namespace AutoEIF.PolicySourceEquivalence

variable {Ω σ α : Type*} {sSA sS m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  [MeasurableSpace σ] {ν : Measure σ} [MeasurableSpace α] {μA : Measure α}
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {fSA : σ → α → ℝ} {fS : σ → ℝ}
  {pe : α → σ → ℝ} {q : σ → α → ℝ} {g : σ → ℝ}

/-- The source an engine renders at an argument law, in coordinate reference
densities. No baseline law appears, so nothing here freezes the behaviour
policy.

The argument ORDER is the renderer's own — the argument law first, then the two
reference measures, the coordinates, the reward and the policy — so a generated
prelude definition can be proved equal to this by `rfl` instead of needing a
permutation bridge. -/
noncomputable def renderedSource (Q : Measure[m₀] Ω) (ν : Measure σ)
    (μA : Measure α) (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ)
    (pe : α → σ → ℝ) : ℝ :=
  ∫ ω, R ω * (pe (A ω) (S ω) * referenceDensity S ν Q ω
    / referenceDensity (fun ω' => (S ω', A ω')) (ν.prod μA) Q ω) ∂Q

/-- **The source-representation equivalence.** The rendered source at `Q` equals
the library's `oneStepSource` at the engine's own `weight`. -/
theorem renderedSource_eq_oneStepSource
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    (hS : Measurable[m₀] S) (hSA : Measurable[m₀] (fun ω => (S ω, A ω)))
    (Q : Measure[m₀] Ω) [SigmaFinite ν] [SigmaFinite μA]
    [SigmaFinite (Q.map S)] [SigmaFinite (P.map S)]
    [SigmaFinite (P.trim (comap_le hS))]
    [SigmaFinite (Q.map (fun ω => (S ω, A ω)))]
    [SigmaFinite (P.map (fun ω => (S ω, A ω)))]
    [SigmaFinite (P.trim (comap_le hSA))]
    [SFinite (Q.map S)] [SFinite (Q.map (fun ω => (S ω, A ω)))]
    (hint : ∀ s, Integrable (fun a => fSA s a) μA)
    (hQP : Q ≪ P)
    (hPrefB : P.map S ≪ ν)
    (hPrefA : P.map (fun ω => (S ω, A ω)) ≪ ν.prod μA)
    (hposA : ∀ᵐ ω ∂P,
      referenceDensity (fun ω' => (S ω', A ω')) (ν.prod μA) P ω ≠ 0)
    (hposQA : ∀ᵐ ω ∂P,
      coordinateDensity (fun ω' => (S ω', A ω')) P Q ω ≠ 0) :
    renderedSource Q ν μA S A R pe
      = oneStepSource (comap_le hS) (comap_le hSA) P
          (weight pe fS fSA S A) R Q := by
  unfold renderedSource oneStepSource
  refine integral_congr_ae ?_
  have hsplit := referenceRatio_eq_baselineRatio_mul hS hSA ν (ν.prod μA) P Q
    hPrefB hPrefA hposA hposQA
  have hw := weight_eq_policy_times_referenceRatio h hint
  have hupd := updatedWeight_eq_coordinateRatio hS hSA P Q
    (weight pe fS fSA S A) hQP
  -- the integral is against Q, so every baseline-a.e. fact needs transporting
  filter_upwards [hQP.ae_le hsplit, hQP.ae_le hw, hQP.ae_le hupd]
    with ω hs hwω hu
  -- `pe * refB / refA` parses as `(pe * refB) / refA`, so regroup before the
  -- split can fire on the bare ratio.
  rw [hu, mul_div_assoc, hs, hwω]
  ring

#print axioms renderedSource_eq_oneStepSource

end AutoEIF.PolicySourceEquivalence
