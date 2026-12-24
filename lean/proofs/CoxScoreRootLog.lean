/-
# The Cox partial-likelihood root on the LOG scale: the Cox coefficient `β = log w`

`CoxScoreRoot.lean` certifies the HAZARD-RATIO scale: its target is `w = e^β`, the root of the
population partial-likelihood score, and its representer is `φ_w = w · φ_β`. That is NOT the
influence function of the Cox coefficient `β`. This file adds the `β` scale, by the delta
method, and composes with the `w`-scale certificate rather than re-proving it.

ADD-ON, NOT A STANDALONE FILE. It is inlined by `autoeif.formal.routes.CoxScoreRootRoute`
(scale `"log"`) AFTER `CoxScoreRoot.lean` and `Contrast.lean`, and uses their declarations
(`AutoEIF.CoxScoreRoot.*`, `AutoEIF.Contrast.isEfficientInfluenceFunction_smul`). Its only
imports are the two Mathlib derivative modules it adds.

## What is defined and proved

With `Ψ(w) = E[Δ (X − S₁(T; w)/S₀(T; w))]` the `w`-scale score functional (`scoreFun`):

* `scoreFunLog β = Ψ(e^β)`: the SAME score functional parameterised by `β` (the score has `w^X
  = e^{βX}`); `jacobianLog = E[−Δ S₂(T)/S₀(T) + Δ S₁(T)²/S₀(T)²] = −I_β`, the information,
  with no `w`;
* `hReprLog = −ρ / deriv scoreFunLog (log w₀)`: the compiled representer of `β(P) = log w(P)`.
  Its denominator is Mathlib's `deriv` of the log-scale score functional, as `hRepr`'s is of
  the `w`-scale one: no CAS-supplied Jacobian.
* `hasDerivAt_scoreFunLog` -- THE CHAIN RULE through `exp`: `∂_β Ψ(e^β) = w₀ · Ψ'(w₀)` at
  `β = log w₀` (Mathlib's `Real.hasDerivAt_exp`, composed with the proved `hasDerivAt_scoreFun`);
  `deriv_scoreFunLog`, `jacobianLog_eq_mul` (`= w₀ · jacobian = −I_β`).
* `hReprLog_eq_deriv_log_mul` -- THE DELTA METHOD: `hReprLog = (log)'(w₀) · hRepr = hRepr / w₀`
  (Mathlib's `Real.deriv_log`), i.e. `φ_β = φ_w / w`.
* `representer_ift_binding_log` -- both partial derivatives of the implicit-function formula on
  the log scale: `⟪hReprLog, s⟫ = −∂_τ Ψ(P_τ; w₀)|₀ / ∂_β Ψ(e^β; P)|_{β = log w₀}`.
* `cox_log_score_root_isEIF` -- the candidate `hReprLog` is the efficient influence function of
  `⟪hReprLog, ·⟫` on the full tangent space, OBTAINED BY COMPOSITION: scaling both the
  derivative and the influence function of `cox_score_root_isEIF` by the constant
  `(log)'(w₀)` (`Contrast.isEfficientInfluenceFunction_smul`: linearity of the derivative and
  of the inner product, and closure of a submodule). Nothing about the `w`-scale proof is
  repeated.

## What is NOT proved (as in `CoxScoreRoot.lean`)

The implicit-function step: that `−∂_τΨ/∂_βΨ` is the pathwise derivative of the root
`τ ↦ β(P_τ) = log w(P_τ)`. Lean verification starts at the compiled derivative `⟪hReprLog, ·⟫`
(`docs/trust-model.md`); the delta method `d log w = dw / w` for the ROOT FUNCTIONAL is the
Python layer's (`autoeif.survival_targets.log_scale_candidate`), and what Lean checks is that the
log-scale representer is the `w`-scale one times `(log)'(w₀)` and that its Jacobian is the
chain-rule derivative of the score functional.
-/
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

namespace AutoEIF.CoxScoreRoot

section LogObjects

variable {Ω : Type*} [MeasurableSpace Ω]

/-- **The estimand's score functional on the log scale**, `β ↦ Ψ(e^β)`: the same score
functional, written in the Cox coefficient (`w^X = e^{βX}`). -/
noncomputable def scoreFunLog (P : Measure Ω) (T Delta X : Ω → ℝ) (β : ℝ) : ℝ :=
  scoreFun P T Delta X (Real.exp β)

/-- The Jacobian on the log scale, as the derivation prints it (`Expectation(-Delta*S2(T)/S0(T)
+ Delta*S1(T)**2/S0(T)**2)`): `−I_β`. No `w`. -/
noncomputable def jacobianLog (P : Measure Ω) (T Delta : Ω → ℝ) (S0 S1 S2 : ℝ → ℝ) : ℝ :=
  ∫ ω, (-(Delta ω * S2 (T ω) / S0 (T ω)) + Delta ω * S1 (T ω) ^ 2 / S0 (T ω) ^ 2) ∂P

/-- **The compiled derivative's representer for `β = log w`**, `−ρ / ∂_β Ψ(e^β)|_{log w₀}`.
The denominator is Mathlib's `deriv` of the log-scale score functional. -/
noncomputable def hReprLog (P : Measure Ω) (T Delta X : Ω → ℝ) (S0 S1 : ℝ → ℝ)
    (κ : ℝ → ℝ → ℝ) (w0 : ℝ) : Ω → ℝ :=
  fun ω => -(rho S0 S1 κ T Delta X ω) / deriv (scoreFunLog P T Delta X) (Real.log w0)

/-- `∂_β Ψ(e^β) = w · Ψ'(w)` read off the printed forms: `jacobianLog = w · jacobian`. -/
theorem jacobianLog_eq_mul (P : Measure Ω) (T Delta : Ω → ℝ) (S0 S1 S2 : ℝ → ℝ) {w : ℝ}
    (hw : w ≠ 0) :
    jacobianLog P T Delta S0 S1 S2 = w * jacobian P T Delta S0 S1 S2 w := by
  unfold jacobianLog jacobian
  rw [← integral_const_mul]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  dsimp only
  by_cases hS : S0 (T ω) = 0
  · simp [hS]
  · field_simp

end LogObjects

section LogLaw

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
  {T Delta X : Ω → ℝ} {w0 : ℝ} {S0 S1 S2 : ℝ → ℝ} {κ : ℝ → ℝ → ℝ}

namespace CoxLaw

/-- **The chain rule through `exp`.** `β ↦ Ψ(e^β)` has derivative `w₀ · Ψ'(w₀)` at `β = log w₀`
(`Ψ'(w₀)` is the PROVED `hasDerivAt_scoreFun`; `d e^β = e^β dβ`, and `e^{log w₀} = w₀`). -/
theorem hasDerivAt_scoreFunLog (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    HasDerivAt (scoreFunLog P T Delta X) (w0 * jacobian P T Delta S0 S1 S2 w0)
      (Real.log w0) := by
  have hw : 0 < w0 := h.w0_pos
  have h1 : HasDerivAt (scoreFun P T Delta X) (jacobian P T Delta S0 S1 S2 w0)
      (Real.exp (Real.log w0)) := by
    rw [Real.exp_log hw]
    exact h.hasDerivAt_scoreFun
  have h2 := h1.comp (Real.log w0) (Real.hasDerivAt_exp (Real.log w0))
  have hc : jacobian P T Delta S0 S1 S2 w0 * Real.exp (Real.log w0)
      = w0 * jacobian P T Delta S0 S1 S2 w0 := by
    rw [Real.exp_log hw, mul_comm]
  rw [hc] at h2
  exact h2

/-- The log-scale Jacobian is Mathlib's derivative of the log-scale score functional: it is
the printed information expression `jacobianLog = −I_β`. -/
theorem deriv_scoreFunLog (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    deriv (scoreFunLog P T Delta X) (Real.log w0) = jacobianLog P T Delta S0 S1 S2 := by
  rw [h.hasDerivAt_scoreFunLog.deriv,
    jacobianLog_eq_mul P T Delta S0 S1 S2 h.w0_pos.ne']

theorem jacobianLog_ne_zero (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    jacobianLog P T Delta S0 S1 S2 ≠ 0 := by
  rw [jacobianLog_eq_mul P T Delta S0 S1 S2 h.w0_pos.ne']
  exact mul_ne_zero h.w0_pos.ne' h.jacobian_ne_zero

theorem hReprLog_eq (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] (ω : Ω) :
    hReprLog P T Delta X S0 S1 κ w0 ω
      = -(rho S0 S1 κ T Delta X ω) / jacobianLog P T Delta S0 S1 S2 := by
  simp only [hReprLog]
  rw [h.deriv_scoreFunLog]

/-- **The delta method.** `φ_β = (log)'(w₀) · φ_w = φ_w / w₀`. -/
theorem hReprLog_eq_deriv_log_mul (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] (ω : Ω) :
    hReprLog P T Delta X S0 S1 κ w0 ω
      = deriv Real.log w0 * hRepr P T Delta X S0 S1 κ w0 ω := by
  rw [Real.deriv_log, h.hReprLog_eq, h.hRepr_eq,
    jacobianLog_eq_mul P T Delta S0 S1 S2 h.w0_pos.ne']
  ring

theorem hReprLog_memLp (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    MemLp (hReprLog P T Delta X S0 S1 κ w0) 2 P := by
  have e : hReprLog P T Delta X S0 S1 κ w0
      = fun ω => deriv Real.log w0 * hRepr P T Delta X S0 S1 κ w0 ω :=
    funext h.hReprLog_eq_deriv_log_mul
  rw [e]
  exact h.hRepr_memLp.const_mul _

theorem hReprLog_integral (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    ∫ ω, hReprLog P T Delta X S0 S1 κ w0 ω ∂P = 0 := by
  have e : hReprLog P T Delta X S0 S1 κ w0
      = fun ω => deriv Real.log w0 * hRepr P T Delta X S0 S1 κ w0 ω :=
    funext h.hReprLog_eq_deriv_log_mul
  rw [e, integral_const_mul, h.hRepr_integral, mul_zero]

/-- **The printed single fraction, on the log scale.** The derivation's candidate
`(−Δ X S₀(T) + Δ S₁(T) − κ(T, X) S₀(T)) / (jacobianLog · S₀(T))` equals `hReprLog` almost
surely (and only almost surely: on `{S₀(T) = 0}` Lean's `x/0 = 0` differs). -/
theorem printed_fraction_log_ae_eq (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] :
    ∀ᵐ ω ∂P, (-(Delta ω * X ω * S0 (T ω)) + Delta ω * S1 (T ω) - κ (T ω) (X ω) * S0 (T ω))
        / (jacobianLog P T Delta S0 S1 S2 * S0 (T ω))
      = hReprLog P T Delta X S0 S1 κ w0 ω := by
  obtain ⟨c, hc, hlb⟩ := h.risk_lb
  filter_upwards [hlb] with ω hω
  have hne : S0 (T ω) ≠ 0 := (lt_of_lt_of_le hc hω).ne'
  have hJ := h.jacobianLog_ne_zero
  rw [h.hReprLog_eq]
  simp only [rho, scoreU]
  field_simp
  ring

/-- **Both partial derivatives, on the log scale.** For every bounded measurable direction `s`,
`⟪hReprLog, s⟫ = −∂_τ Ψ(P_τ; w₀)|₀ / ∂_β Ψ(e^β; P)|_{β = log w₀}`: the numerator is the proved
distribution derivative of `CoxScoreRoot.lean`, the denominator the chain-rule derivative
through `exp`. Only the implicit-function step is not proved. -/
theorem representer_ift_binding_log (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] {s : Ω → ℝ} (hs : Measurable s)
    (hsb : ∃ M, ∀ᵐ ω ∂P, |s ω| ≤ M) :
    ∫ ω, hReprLog P T Delta X S0 S1 κ w0 ω * s ω ∂P
      = -(deriv (tiltScoreFun P T Delta X s w0) 0)
          / deriv (scoreFunLog P T Delta X) (Real.log w0) := by
  have e1 := h.representer_ift_binding hs hsb
  have hd : deriv (scoreFunLog P T Delta X) (Real.log w0)
      = w0 * deriv (scoreFun P T Delta X) w0 := by
    rw [h.hasDerivAt_scoreFunLog.deriv, h.deriv_scoreFun]
  have e : (fun ω => hReprLog P T Delta X S0 S1 κ w0 ω * s ω)
      = fun ω => w0⁻¹ * (hRepr P T Delta X S0 S1 κ w0 ω * s ω) := by
    funext ω
    rw [h.hReprLog_eq_deriv_log_mul, Real.deriv_log]
    ring
  rw [e, integral_const_mul, e1, hd]
  ring

end CoxLaw

end LogLaw

section LogCertificate

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {T Delta X : Ω → ℝ} {w0 : ℝ} {S0 S1 S2 : ℝ → ℝ} {κ : ℝ → ℝ → ℝ}

/-- The log-scale candidate as a StatLean `CandidateIF` (no centring constant). -/
noncomputable def candidateLog (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) : CandidateIF P where
  raw := hReprLog P T Delta X S0 S1 κ w0
  memLp2 := h.hReprLog_memLp
  mean_zero := h.hReprLog_integral

/-- **The pathwise derivative of `β = log w`**, `dβ(g) = ⟪hReprLog, g⟫`, from the compiled
log-scale representer. -/
noncomputable def derivCLMLog (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    (Tg : Submodule ℝ ↥(L2ZeroMean P)) : ↥Tg →L[ℝ] ℝ :=
  (innerSL ℝ (h.hReprLog_memLp.toLp (hReprLog P T Delta X S0 S1 κ w0))).comp
    ((L2ZeroMean P).subtypeL.comp Tg.subtypeL)

/-- In `L²`, `hReprLog = (log)'(w₀) • hRepr`. -/
theorem toLp_hReprLog (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    h.hReprLog_memLp.toLp (hReprLog P T Delta X S0 S1 κ w0)
      = deriv Real.log w0 • h.hRepr_memLp.toLp (hRepr P T Delta X S0 S1 κ w0) := by
  apply Lp.ext
  have h1 := h.hReprLog_memLp.coeFn_toLp
  have h2 := h.hRepr_memLp.coeFn_toLp
  have h3 := Lp.coeFn_smul (deriv Real.log w0)
    (h.hRepr_memLp.toLp (hRepr P T Delta X S0 S1 κ w0))
  filter_upwards [h1, h2, h3] with ω e1 e2 e3
  rw [e1, e3, Pi.smul_apply, e2, smul_eq_mul]
  exact h.hReprLog_eq_deriv_log_mul ω

theorem derivCLMLog_eq (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    (Tg : Submodule ℝ ↥(L2ZeroMean P)) :
    derivCLMLog h Tg = deriv Real.log w0 • derivCLM h Tg := by
  ext g
  simp only [derivCLMLog, derivCLM, toLp_hReprLog h, ContinuousLinearMap.coe_comp',
    Function.comp_apply, Submodule.coe_subtypeL', Submodule.coe_subtype,
    ContinuousLinearMap.smul_apply, innerSL_apply_apply, real_inner_smul_left, smul_eq_mul]

theorem candidateLog_toL2 (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    (candidateLog h).toL2ZeroMean = deriv Real.log w0 • (candidate h).toL2ZeroMean := by
  apply Subtype.ext
  have hl : ((candidateLog h).toL2ZeroMean : Lp ℝ 2 P)
      = h.hReprLog_memLp.toLp (hReprLog P T Delta X S0 S1 κ w0) := rfl
  have hr : ((deriv Real.log w0 • (candidate h).toL2ZeroMean : ↥(L2ZeroMean P)) : Lp ℝ 2 P)
      = deriv Real.log w0 • h.hRepr_memLp.toLp (hRepr P T Delta X S0 S1 κ w0) := rfl
  rw [hl, hr]
  exact toLp_hReprLog h

/-- **Headline, log scale -- by composition.** The candidate `hReprLog` is the efficient
influence function of `⟪hReprLog, ·⟫` (the derivative of `β = log w`) on the full tangent
space. Obtained from `cox_score_root_isEIF` (the `w` scale) by scaling both the derivative and
the influence function by the constant `(log)'(w₀)`:
`Contrast.isEfficientInfluenceFunction_smul`. -/
theorem cox_log_score_root_isEIF (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLMLog h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidateLog h).toL2ZeroMean := by
  have H := AutoEIF.Contrast.isEfficientInfluenceFunction_smul (deriv Real.log w0)
    (cox_score_root_isEIF h)
  rw [derivCLMLog_eq, candidateLog_toL2]
  exact H

end LogCertificate

#print axioms jacobianLog_eq_mul
#print axioms CoxLaw.hasDerivAt_scoreFunLog
#print axioms CoxLaw.deriv_scoreFunLog
#print axioms CoxLaw.hReprLog_eq
#print axioms CoxLaw.hReprLog_eq_deriv_log_mul
#print axioms CoxLaw.hReprLog_memLp
#print axioms CoxLaw.hReprLog_integral
#print axioms CoxLaw.printed_fraction_log_ae_eq
#print axioms CoxLaw.representer_ift_binding_log
#print axioms toLp_hReprLog
#print axioms derivCLMLog_eq
#print axioms candidateLog_toL2
#print axioms cox_log_score_root_isEIF

end AutoEIF.CoxScoreRoot
