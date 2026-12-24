/-
# The analytic core of the fixed-reference selected-mean route

This file proves, once and reusably, the four measure-theoretic facts the
`fixed_reference_selected_mean` proof route needs:

* `weight_abs_le` — the reference-to-selected weight `p₀/f_{X,R}(·,1)` is
  bounded by `M/ε` when the propensity is bounded below by `ε` and the
  reference-to-covariate density ratio is bounded above by `M`;
* `memLp2_mul_of_bounded` — a bounded factor times an `L²` factor is `L²`;
* `resid_condExp_eq_zero` — the selected outcome residual is centred given the
  conditioning σ-algebra, *given the nuisance identity*;
* `integral_mul_eq_zero_of_condExp_eq_zero` — a σ-measurable factor times a
  conditionally centred factor integrates to zero.

They are assembled in `weighted_residual_memLp_and_mean_zero`.

## Scope

Nothing in this file mentions an influence function, a candidate, a tangent
space, or an efficient influence function. Every statement is about a measure,
a sub-σ-algebra and two real-valued functions. The efficiency step is taken in
the *generated* certificate, by StatLean's
`EIF.candidate_isEIF_of_full_tangent`, from the two conclusions proved here.
If this file mentioned the conclusion, inlining it into a certificate would
assume what the certificate claims.

The route is `fixed_reference_selected_mean` (`docs/formal-verification.md`). The
proof has three steps: square integrability (`weight_abs_le` +
`memLp2_mul_of_bounded`), mean zero (`resid_condExp_eq_zero` +
`integral_mul_eq_zero_of_condExp_eq_zero`), and integrability of the ingredients
(`MemLp.condExp` below: conditional Jensen, taken from Mathlib rather than re-proved).

`integral_mul_eq_zero_of_condExp_eq_zero` is `AutoEIF.FactorizedTangent`'s
`inner_eq_zero_of_condExp_eq_zero` with the hypotheses renamed; it is restated
here rather than imported because generated certificates *inline* their
prelude's text, and inlining the
whole of `FactorizedTangent.lean` would carry eight unrelated block lemmas
through every elaboration.
-/
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.FixedReferenceMean

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-! ## The weight bound -/

/-- **Hypothesis ⟨ref⟩ + ⟨pos⟩ + ⟨ratio⟩ ⟹ a bounded weight.**

`W = p₀(X)/f_{X,R}(X,1)`, and `f_{X,R}(x,1) = p(x)e(x)` is the *selected*
measure — the law of `X` restricted to `{R = 1}`, mass not renormalised. With
`p₀ ≤ M·p` and `e ≥ ε > 0` the weight is between `0` and `M/ε`.

Nothing here is a conclusion of the route: `W` is an arbitrary function
constrained to be that ratio, and the bound is derived, not assumed. -/
theorem weight_abs_le {P : Measure[m₀] Ω}
    (W p0X fXR1 pX eX : Ω → ℝ) (ε M : ℝ)
    (hW : ∀ ω, W ω = p0X ω * (fXR1 ω)⁻¹)
    (hfact : ∀ᵐ ω ∂P, fXR1 ω = pX ω * eX ω)
    (hRef : ∀ᵐ ω ∂P, 0 ≤ p0X ω ∧ 0 < pX ω)
    (hε : 0 < ε) (hpos : ∀ᵐ ω ∂P, ε ≤ eX ω)
    (hratio : ∀ᵐ ω ∂P, p0X ω ≤ M * pX ω) :
    ∀ᵐ ω ∂P, |W ω| ≤ M / ε := by
  filter_upwards [hfact, hRef, hpos, hratio] with ω h1 h2 h3 h4
  obtain ⟨hp0, hp⟩ := h2
  have he : (0 : ℝ) < eX ω := lt_of_lt_of_le hε h3
  have hf : (0 : ℝ) < fXR1 ω := by rw [h1]; exact mul_pos hp he
  have hMpX : (0 : ℝ) ≤ M * pX ω := le_trans hp0 h4
  have hM : (0 : ℝ) ≤ M := by
    by_contra hc
    rw [not_le] at hc
    nlinarith [mul_pos (neg_pos.mpr hc) hp]
  have key : p0X ω * ε ≤ M * fXR1 ω := by
    rw [h1]
    nlinarith [mul_nonneg (mul_nonneg hM hp.le) (sub_nonneg.mpr h3),
               mul_nonneg (sub_nonneg.mpr h4) hε.le]
  have hfne : fXR1 ω ≠ 0 := ne_of_gt hf
  have hεne : ε ≠ 0 := ne_of_gt hε
  have hnn : 0 ≤ W ω := by
    rw [hW ω]; exact mul_nonneg hp0 (le_of_lt (inv_pos.mpr hf))
  rw [abs_of_nonneg hnn, hW ω, ← sub_nonneg]
  have expand : M / ε - p0X ω * (fXR1 ω)⁻¹
      = (M * fXR1 ω - p0X ω * ε) * ((fXR1 ω)⁻¹ * ε⁻¹) := by
    first
      | (field_simp; ring)
      | field_simp
  rw [expand]
  exact mul_nonneg (by linarith)
    (le_of_lt (mul_pos (inv_pos.mpr hf) (inv_pos.mpr hε)))

/-! ## `L²` of a bounded multiple -/

/-- A bounded factor times an `L²` factor is `L²`.

No sign condition on `C` is needed: `‖W ω‖ ≤ C ≤ |C|`. -/
theorem memLp2_mul_of_bounded {P : Measure[m₀] Ω} {W U : Ω → ℝ} {C : ℝ}
    (hWm : AEStronglyMeasurable W P) (hb : ∀ᵐ ω ∂P, |W ω| ≤ C)
    (hU : MemLp U 2 P) : MemLp (fun ω => W ω * U ω) 2 P := by
  refine MemLp.mono (hU.const_mul C) (hWm.mul hU.aestronglyMeasurable) ?_
  filter_upwards [hb] with ω hω
  have h1 : ‖W ω * U ω‖ = |W ω| * |U ω| := by
    simp [Real.norm_eq_abs]
  have h2 : ‖C * U ω‖ = |C| * |U ω| := by
    simp [Real.norm_eq_abs]
  rw [h1, h2]
  exact mul_le_mul_of_nonneg_right (le_trans hω (le_abs_self C)) (abs_nonneg _)

/-! ## Conditional centring of the selected residual -/

/-- **Hypothesis ⟨nuis⟩ ⟹ the residual is conditionally centred.**

`hnuis` says the registered nuisance is the true conditional mean: for the
selected-mean parameter, `RY = 1{R=1}·Y` and `Ry = 1{R=1}·y(X)`, and
`E[RY | σ(X,R)] = Ry`. That is a statement about the law and the nuisance
symbol; it mentions no candidate. -/
theorem resid_condExp_eq_zero {P : Measure[m₀] Ω} [IsProbabilityMeasure P]
    {m : MeasurableSpace Ω} (hm : m ≤ m₀) {RY Ry : Ω → ℝ}
    (hRYint : Integrable RY P) (hRyint : Integrable Ry P)
    (hRySM : StronglyMeasurable[m] Ry)
    (hnuis : P[RY | m] =ᵐ[P] Ry) :
    P[fun ω => RY ω - Ry ω | m] =ᵐ[P] 0 := by
  have hsub : P[fun ω => RY ω - Ry ω | m] =ᵐ[P] P[RY | m] - P[Ry | m] :=
    condExp_sub hRYint hRyint m
  have hself : P[Ry | m] = Ry := condExp_of_stronglyMeasurable hm hRySM hRyint
  filter_upwards [hsub, hnuis] with ω e1 e2
  rw [e1]
  simp only [Pi.sub_apply, hself, e2]
  simp

/-! ## Orthogonality by conditioning -/

/-- A `m`-measurable factor times a conditionally centred factor integrates to
zero. (`AutoEIF.FactorizedTangent.inner_eq_zero_of_condExp_eq_zero`, restated.) -/
theorem integral_mul_eq_zero_of_condExp_eq_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] {m : MeasurableSpace Ω} (hm : m ≤ m₀) {W U : Ω → ℝ}
    (hWm : StronglyMeasurable[m] W) (hU : Integrable U P)
    (hWU : Integrable (fun ω => W ω * U ω) P)
    (hUc : P[U | m] =ᵐ[P] 0) :
    ∫ ω, W ω * U ω ∂P = 0 := by
  have h1 : ∫ ω, (P[fun ω => W ω * U ω | m]) ω ∂P = ∫ ω, W ω * U ω ∂P :=
    integral_condExp hm
  have h2 : P[fun ω => W ω * U ω | m] =ᵐ[P] fun ω => W ω * (P[U | m]) ω :=
    condExp_mul_of_stronglyMeasurable_left hWm hWU hU
  rw [← h1, integral_congr_ae h2]
  have h3 : (fun ω => W ω * (P[U | m]) ω) =ᵐ[P] fun _ => (0 : ℝ) := by
    filter_upwards [hUc] with ω hω
    simp only [Pi.zero_apply] at hω
    simp [hω]
  rw [integral_congr_ae h3]
  simp

/-! ## The assembled core -/

/-- **The two conclusions the route needs, from premises about the law alone.**

`W` bounded and `m`-measurable, `RY ∈ L²`, and the nuisance identity
`E[RY | m] = Ry` give: `W·(RY − Ry) ∈ L²`, and it has mean zero.

Note what is NOT assumed: `Ry ∈ L²` is *derived*, from `MemLp.condExp`
(conditional Jensen) plus the nuisance identity. -/
theorem weighted_residual_memLp_and_mean_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    {W RY Ry : Ω → ℝ} {C : ℝ}
    (hWm : StronglyMeasurable[m] W) (hb : ∀ᵐ ω ∂P, |W ω| ≤ C)
    (hRySM : StronglyMeasurable[m] Ry)
    (hRY2 : MemLp RY 2 P)
    (hnuis : P[RY | m] =ᵐ[P] Ry) :
    MemLp (fun ω => W ω * (RY ω - Ry ω)) 2 P
      ∧ ∫ ω, W ω * (RY ω - Ry ω) ∂P = 0 := by
  have hRy2 : MemLp Ry 2 P := MemLp.ae_eq hnuis (hRY2.condExp (m := m))
  have hU2 : MemLp (fun ω => RY ω - Ry ω) 2 P := hRY2.sub hRy2
  have hWU2 : MemLp (fun ω => W ω * (RY ω - Ry ω)) 2 P :=
    memLp2_mul_of_bounded ((hWm.mono hm).aestronglyMeasurable) hb hU2
  refine ⟨hWU2, ?_⟩
  have hUint : Integrable (fun ω => RY ω - Ry ω) P := hU2.integrable (by norm_num)
  have hWUint : Integrable (fun ω => W ω * (RY ω - Ry ω)) P :=
    hWU2.integrable (by norm_num)
  have hUc : P[fun ω => RY ω - Ry ω | m] =ᵐ[P] 0 :=
    resid_condExp_eq_zero hm (hRY2.integrable (by norm_num))
      (hRy2.integrable (by norm_num)) hRySM hnuis
  exact integral_mul_eq_zero_of_condExp_eq_zero hm hWm hUint hWUint hUc

end AutoEIF.FixedReferenceMean
