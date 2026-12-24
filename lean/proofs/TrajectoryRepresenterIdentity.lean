import AutoEIF.PolicyValue
import AutoEIF.TrajectorySourceDerivative

/-!
# The engine's compiled representer IS the stage representer

`AutoEIF.TrajectorySourceDerivative` proves that the trajectory source's
pathwise derivative pairs the source integrand `J` with the tilt score, and that
the rate equals a pairing against the explicit function
`J + stageRepresenter mB mA P J`.

`AutoEIF.PolicyValue` separately defines the COMPILED representer the engine
renders,

    hRepr ω = weight ω * (R ω - q (S ω) (A ω)) + fS (S ω) * g (S ω)

with `weight = pe * fS / fSA`, i.e. the evaluation policy times the before-action
state marginal over the after-action joint density.

This module proves those are the same function, almost everywhere. Nothing is
assumed about the representer: the identity is DERIVED from the two nuisance
identities the engine's own `PolicyValueLaw` already carries, plus the pull-out
property of conditional expectation.

    nuis_q : P[R | sSA]            =ᵐ[P] fun ω => q (S ω) (A ω)
    nuis_g : P[weight * R | sS]    =ᵐ[P] fun ω => fS (S ω) * g (S ω)

Taking the before-action history to be `sS` = σ(S) and the after-action history
to be `sSA` = σ(S, A), and the source integrand to be `J = weight * R`:

* `weight` is `sSA`-strongly-measurable (`PolicyValueLaw.weight_sm`), so the
  pull-out property gives `P[J | sSA] =ᵐ weight * P[R | sSA] =ᵐ weight * q`;
* `nuis_g` gives `P[J | sS] =ᵐ fS * g` directly — note the engine normalises `g`
  so that `fS * g` is the conditional mean, which is why no stray factor appears;

hence

    J + stageRepresenter sS sSA P J
      =ᵐ weight * R + fS * g - weight * q
      =  weight * (R - q) + fS * g
      =  hRepr.

## What this does and does not give

This closes the representer step for the one-stage policy value: the rate proved
in `TrajectorySourceDerivative` is a pairing against the engine's ACTUAL compiled
representer, not against a reinvented one. It does NOT by itself bind an original
case: the source renderer and the engine-to-library source identity are separate
obligations.
-/

open MeasureTheory
open AutoEIF.PolicyValue
open AutoEIF.TrajectorySourceDerivative

namespace AutoEIF.TrajectoryRepresenterIdentity

variable {Ω : Type*} {sSA sS m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  {σ : Type*} [MeasurableSpace σ] {ν : Measure σ}
  {α : Type*} [MeasurableSpace α] {μA : Measure α}
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {fSA : σ → α → ℝ} {fS : σ → ℝ}
  {pe : α → σ → ℝ} {q : σ → α → ℝ} {g : σ → ℝ}

/-- The source integrand of the one-stage policy value: the importance weight
times the reward. This is the `J` of `TrajectorySourceDerivative`. -/
noncomputable def sourceIntegrand (pe : α → σ → ℝ) (fS : σ → ℝ)
    (fSA : σ → α → ℝ) (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) : Ω → ℝ :=
  fun ω => weight pe fS fSA S A ω * R ω

/-- **The after-action conditional mean of the source integrand is the weighted
reward regression.** Pull-out, with the weight's `sSA`-measurability taken from
the engine's own lemma and the regression identity from its own hypothesis. -/
theorem condExp_sourceIntegrand_sSA [IsProbabilityMeasure P]
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    P[sourceIntegrand pe fS fSA S A R | sSA]
      =ᵐ[P] fun ω => weight pe fS fSA S A ω * q (S ω) (A ω) := by
  have hR : Integrable R P := h.R_L2.integrable (by norm_num)
  have hWR : Integrable (sourceIntegrand pe fS fSA S A R) P :=
    h.WR_memLp.integrable (by norm_num)
  have hmul : Integrable (weight pe fS fSA S A * R) P := hWR
  have hpull := condExp_mul_of_stronglyMeasurable_left (m := sSA)
    h.weight_sm hmul hR
  have hstep : P[sourceIntegrand pe fS fSA S A R | sSA]
      =ᵐ[P] weight pe fS fSA S A * P[R | sSA] := hpull
  filter_upwards [hstep, h.nuis_q] with ω hx hq
  rw [hx]
  simpa using congrArg (fun y => weight pe fS fSA S A ω * y) hq

/-- **The before-action conditional mean is the engine's value term.** This is
the engine's own `nuis_g`, restated at `sourceIntegrand`. -/
theorem condExp_sourceIntegrand_sS
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    P[sourceIntegrand pe fS fSA S A R | sS]
      =ᵐ[P] fun ω => fS (S ω) * g (S ω) :=
  h.nuis_g

/-- **The compiled representer is the stage representer.** The engine's rendered
`hRepr` equals the source integrand plus its one-stage `stageRepresenter`, with
the before-action history `sS` and the after-action history `sSA`. Derived, not
assumed: the only inputs are the engine's two nuisance identities and the
pull-out property. -/
theorem hRepr_eq_sourceIntegrand_add_stageRepresenter [IsProbabilityMeasure P]
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    hRepr pe fS fSA q g S A R
      =ᵐ[P] fun ω => sourceIntegrand pe fS fSA S A R ω
        + stageRepresenter sS sSA P (sourceIntegrand pe fS fSA S A R) ω := by
  filter_upwards [condExp_sourceIntegrand_sS h, condExp_sourceIntegrand_sSA h]
    with ω hb ha
  simp only [hRepr, sourceIntegrand, stageRepresenter, hb, ha]
  ring

/-- The same identity with the stage contribution written out, which is the form
a binding check reads: the compiled representer is the weighted residual plus the
value term exactly because the two conditional means are the regression and the
value function. -/
theorem hRepr_eq_explicit [IsProbabilityMeasure P]
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    hRepr pe fS fSA q g S A R
      =ᵐ[P] fun ω => weight pe fS fSA S A ω * R ω
        + ((P[sourceIntegrand pe fS fSA S A R | sS]) ω
          - (P[sourceIntegrand pe fS fSA S A R | sSA]) ω) := by
  have := hRepr_eq_sourceIntegrand_add_stageRepresenter h
  filter_upwards [this] with ω hω
  simpa only [sourceIntegrand, stageRepresenter] using hω

#print axioms condExp_sourceIntegrand_sSA
#print axioms condExp_sourceIntegrand_sS
#print axioms hRepr_eq_sourceIntegrand_add_stageRepresenter
#print axioms hRepr_eq_explicit

end AutoEIF.TrajectoryRepresenterIdentity
