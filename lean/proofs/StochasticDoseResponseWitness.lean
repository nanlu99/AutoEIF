-- StochasticDoseResponse.lean verbatim (+3 imports), then the witness; tests/test_stochastic_dose_response.py checks the inclusion byte for byte.
/-
# The analytic core of the stochastic dose-response surrogate

Kennedy, Ma, McHugh & Small (2017), Theorem 1. With `O = (L, A, Y)`, a REAL
treatment `A`, a covariate `L` with dominating measure `ν` (counting measure for a
discrete `L`), `λ` Lebesgue measure on the whole line, and the symbols the
derivation registered:

    f_A_L(a, l)  the joint density of (L, A) w.r.t. ν ⊗ λ            (`fAL`)
    f_A(a)  = ϖ(a)   the MARGINAL density of A -- a functional of P   (`fA`)
    f_L(l)  = p(l)   the marginal density of L w.r.t. ν               (`fL`)
    π(a | l) = f_A_L(a, l)/p(l)                                       (propensity)
    m(a, l)  = E[Y | A = a, L = l]                                    (`m`)

    ψ      = ∫_L ∫_A m(a, l) ϖ(a) p(l) da dν(l)
    T_L(l) = ∫ ϖ(a) m(a, l) da        (A redrawn from its marginal, L held)
    T_A(a) = ∫ p(l) m(a, l) dν(l)     (L redrawn from its marginal, A held)
    W(a, l) = ϖ(a) p(l) / f_A_L(a, l) = ϖ(a)/π(a | l)
    φ      = W(A, L)(Y − m(A, L)) + T_L(L) + T_A(A) − 2ψ.

`ψ` is the integral of `m` against the PRODUCT OF THE MARGINALS
`Q = law(L) ⊗ law(A)`, and `W` is the density of `Q` with respect to `law(L, A)`
(`DoseLaw.integral_weightAt_mul`). The intervention density `ϖ` is the marginal
of the SAME law, which is why the compiled derivative carries two marginal blocks
and the centring constant is `2ψ`.

## The hypotheses (`DoseLaw`, §3), all about the law

`mSub ≤ m₀` with `A`, `L` `mSub`-measurable (`σ(A, L)` intended); `fA`, `fL`,
`fAL`, `m` measurable, the densities nonnegative; **the law of `(L, A)` is
`(ν ⊗ λ).withDensity fAL`, the law of `A` is `λ.withDensity fA`, the law of `L`
is `ν.withDensity fL`** (so `ϖ` is the marginal of `P` itself, not a fixed
intervention density); **Kennedy et al.'s own conditions**: their Assumption 2,
positivity `π(a | l) ≥ π_min > 0` on the treatment support (`pos`, stated as
`π_min p(l) ≤ f_A_L(a, l)` wherever `ϖ(a) > 0`), and a **bounded marginal
treatment density** `ϖ ≤ K` (`varpi_bdd`; their estimation theorems obtain it
from a compact treatment support and a continuous `ϖ`); `Y ∈ L²`; and
`E[Y | mSub] = m(A, L)`. `[IsProbabilityMeasure P]`, `[SFinite ν]` are instance
arguments. No hypothesis mentions a candidate, an influence function, a tangent
space or efficiency, and none is a moment of a component of `φ`. **Domination**
of the product of the marginals by the joint law, `ϖ(a) p(l) ≤ M f_A_L(a, l)`
(`Q ≤ M · law(L, A)`), is DERIVED (`DoseLaw.dom`, with `M = K/π_min`), and so is
the square integrability of `T_L(L)`, `T_A(A)` and of the residual block (from
domination, `Y ∈ L²` and Jensen).

## What is proved here, from those hypotheses alone

* `DoseLaw.dom` -- **domination, derived** from `pos` and `varpi_bdd` through
  `dom_of_propensity_lower_bound` (off the treatment support, `ϖ(a) = 0`, it is
  trivial: positivity is only used where `ϖ(a) > 0`);
  `propensity_lower_bound_iff`, `DoseLaw.propensity_ge` -- the field `pos` IS
  Kennedy et al.'s "`π(a | l) ≥ π_min` for all `l`" (`π = f_A_L/p`, `p(l) > 0`);
* `weight_mul_density`, `DoseLaw.exists_weight_bound` -- `W` is well defined
  (`W·f_A_L = ϖ·p` EVERYWHERE) and bounded by `max M 0`; `weight_eq_div_propensity`
  -- `W = ϖ/π`;
* `DoseLaw.prodMarg_le` -- domination at the level of laws:
  `law(L) ⊗ law(A) ≤ M · law(L, A)`;
* `DoseLaw.TL_integral`, `DoseLaw.TA_integral` -- **both marginal blocks have mean
  `ψ`**: `E[T_L(L)] = ψ` (the law of `L` has density `p`) and `E[T_A(A)] = ψ` (the
  law of `A` has density `ϖ`; Fubini on `Q`, licensed by derived integrability);
* `DoseLaw.TL_memLp`, `DoseLaw.TA_memLp` -- **`T_L(L), T_A(A) ∈ L²`, derived**:
  `E[T_L(L)²] ≤ ∫ m² dQ ≤ M·E[m(A, L)²] ≤ M·E[Y²]` (Jensen in the redrawn
  coordinate, `memLp_integral_right`; then domination; then conditional Jensen);
* `DoseLaw.weighted_residual` -- `W(A, L)(Y − m(A, L))` is `L²` with mean zero;
* `DoseLaw.hRepr_integral` -- `E[K] = 2ψ`; `DoseLaw.centring_constant_unique` --
  `E[φ_c] = 0 ↔ c = 2ψ`;
* `DoseLaw.representation` -- `∫ φ_c s = ∫ K s` for every `s ∈ L²` with mean zero;
* `DoseLaw.integral_weightAt_mul`, `DoseLaw.integral_weightAt_eq_one`,
  `DoseLaw.target_eq_weighted`, `DoseLaw.target_eq_ipw` -- re-weighting by `W` IS
  redrawing `(L, A)` from the product of the marginals;
* `DoseLaw.target_version_free`, `DoseLaw.TL_version_free`,
  `DoseLaw.TA_version_free` -- `ψ`, `T_L(L)`, `T_A(A)` do not depend on the version
  of the regression (domination keeps the redrawn evaluations on the support);
* `DoseLaw.ae_density_pos`, `DoseLaw.candidateRaw_ae_eq_single_fraction` -- the
  single fraction the derivation prints equals the split form ALMOST SURELY;
* `dom_of_propensity_lower_bound` -- Kennedy et al.'s Assumption 2 TOGETHER WITH
  a bounded marginal density implies domination (the bridge `DoseLaw.dom` uses;
  the witness file shows that positivity alone does not suffice, and that
  domination admits laws these hypotheses exclude);
* §6, `stochastic_dose_isEIF` -- the StatLean adapter.

## Scope -- `docs/trust-model.md`

`hRepr` is the compiled derivative's representer (route `stochastic_dose_response`,
`docs/formal-verification.md`):
`K = W(A, L)(Y − m(A, L)) + T_L(L) + T_A(A)`. Lean verification begins there;
nothing here re-proves that `K` is the Gâteaux derivative of `ψ`.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
import Mathlib.MeasureTheory.Measure.WithDensity
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.Probability.Distributions.Cauchy
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecialFunctions.Integrability.Basic

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal NNReal InnerProductSpace

namespace AutoEIF.StochasticDoseResponse

noncomputable section

/-! ## §1 Generic analytic lemmas

The first four are restated from `TransportedMediation.lean` /
`ShiftedPolicyMean.lean` (a certificate inlines this file's text, so it has
to stand alone). The last two are proved here: Jensen for the square in `ℝ≥0∞` form, and its consequence that integrating
out one coordinate of an `L²(μ ⊗ ρ)` function against a probability `ρ` stays in
`L²(μ)`. None of them knows what a treatment is. -/

section Generic

-- Sub-σ-algebra declared BEFORE the ambient `m₀`.
variable {Ω : Type*} {mS m₀ : MeasurableSpace Ω}

/-- A bounded factor times an `L²` factor is `L²`. -/
theorem memLp2_mul_of_bounded {P : Measure[m₀] Ω} {W U : Ω → ℝ} {C : ℝ}
    (hWm : AEStronglyMeasurable W P) (hb : ∀ᵐ ω ∂P, |W ω| ≤ C)
    (hU : MemLp U 2 P) : MemLp (fun ω => W ω * U ω) 2 P := by
  refine MemLp.mono (hU.const_mul C) (hWm.mul hU.aestronglyMeasurable) ?_
  filter_upwards [hb] with ω hω
  have h1 : ‖W ω * U ω‖ = |W ω| * |U ω| := by simp [Real.norm_eq_abs]
  have h2 : ‖C * U ω‖ = |C| * |U ω| := by simp [Real.norm_eq_abs]
  rw [h1, h2]
  exact mul_le_mul_of_nonneg_right (le_trans hω (le_abs_self C)) (abs_nonneg _)

theorem resid_condExp_eq_zero {P : Measure[m₀] Ω} [IsProbabilityMeasure P]
    (hm : mS ≤ m₀) {RY Ry : Ω → ℝ}
    (hRYint : Integrable RY P) (hRyint : Integrable Ry P)
    (hRySM : StronglyMeasurable[mS] Ry)
    (hnuis : P[RY | mS] =ᵐ[P] Ry) :
    P[fun ω => RY ω - Ry ω | mS] =ᵐ[P] 0 := by
  have hsub : P[fun ω => RY ω - Ry ω | mS] =ᵐ[P] P[RY | mS] - P[Ry | mS] :=
    condExp_sub hRYint hRyint mS
  have hself : P[Ry | mS] = Ry := condExp_of_stronglyMeasurable hm hRySM hRyint
  filter_upwards [hsub, hnuis] with ω e1 e2
  rw [e1]
  simp only [Pi.sub_apply, hself, e2]
  simp

theorem integral_mul_eq_zero_of_condExp_eq_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] (hm : mS ≤ m₀) {W U : Ω → ℝ}
    (hWm : StronglyMeasurable[mS] W) (hU : Integrable U P)
    (hWU : Integrable (fun ω => W ω * U ω) P)
    (hUc : P[U | mS] =ᵐ[P] 0) :
    ∫ ω, W ω * U ω ∂P = 0 := by
  have h1 : ∫ ω, (P[fun ω => W ω * U ω | mS]) ω ∂P = ∫ ω, W ω * U ω ∂P :=
    integral_condExp hm
  have h2 : P[fun ω => W ω * U ω | mS] =ᵐ[P] fun ω => W ω * (P[U | mS]) ω :=
    condExp_mul_of_stronglyMeasurable_left hWm hWU hU
  rw [← h1, integral_congr_ae h2]
  have h3 : (fun ω => W ω * (P[U | mS]) ω) =ᵐ[P] fun _ => (0 : ℝ) := by
    filter_upwards [hUc] with ω hω
    simp only [Pi.zero_apply] at hω
    simp [hω]
  rw [integral_congr_ae h3]
  simp

/-- A bounded `mS`-measurable weight times a residual centred given `mS` is
`L²` and has mean zero. -/
theorem weighted_residual_memLp_and_mean_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] (hm : mS ≤ m₀)
    {W RY Ry : Ω → ℝ} {C : ℝ}
    (hWm : StronglyMeasurable[mS] W) (hb : ∀ᵐ ω ∂P, |W ω| ≤ C)
    (hRySM : StronglyMeasurable[mS] Ry)
    (hRY2 : MemLp RY 2 P)
    (hnuis : P[RY | mS] =ᵐ[P] Ry) :
    MemLp (fun ω => W ω * (RY ω - Ry ω)) 2 P
      ∧ ∫ ω, W ω * (RY ω - Ry ω) ∂P = 0 := by
  have hRy2 : MemLp Ry 2 P := MemLp.ae_eq hnuis (hRY2.condExp (m := mS))
  have hU2 : MemLp (fun ω => RY ω - Ry ω) 2 P := hRY2.sub hRy2
  have hWU2 : MemLp (fun ω => W ω * (RY ω - Ry ω)) 2 P :=
    memLp2_mul_of_bounded ((hWm.mono hm).aestronglyMeasurable) hb hU2
  refine ⟨hWU2, ?_⟩
  have hUint : Integrable (fun ω => RY ω - Ry ω) P := hU2.integrable (by norm_num)
  have hWUint : Integrable (fun ω => W ω * (RY ω - Ry ω)) P :=
    hWU2.integrable (by norm_num)
  have hUc : P[fun ω => RY ω - Ry ω | mS] =ᵐ[P] 0 :=
    resid_condExp_eq_zero hm (hRY2.integrable (by norm_num))
      (hRy2.integrable (by norm_num)) hRySM hnuis
  exact integral_mul_eq_zero_of_condExp_eq_zero hm hWm hUint hWUint hUc

end Generic

section GenericProd

/-- **Jensen for the square, in `ℝ≥0∞` form**, for a probability measure `ρ`:
`‖∫ g dρ‖ₑ² ≤ ∫⁻ ‖g‖ₑ² dρ`. It holds for EVERY a.e.-strongly-measurable `g`: if
`g ∉ L¹(ρ)` the Bochner integral is `0` and the bound is trivial. -/
theorem enorm_integral_rpow_two_le {α : Type*} [MeasurableSpace α] (ρ : Measure α)
    [IsProbabilityMeasure ρ] {g : α → ℝ} (hg : AEStronglyMeasurable g ρ) :
    ‖∫ x, g x ∂ρ‖ₑ ^ (2 : ℝ) ≤ ∫⁻ x, ‖g x‖ₑ ^ (2 : ℝ) ∂ρ := by
  have h1 : ‖∫ x, g x ∂ρ‖ₑ ≤ eLpNorm g 1 ρ := by
    rw [eLpNorm_one_eq_lintegral_enorm]
    exact enorm_integral_le_lintegral_enorm g
  have h2 : eLpNorm g 1 ρ ≤ eLpNorm g 2 ρ :=
    eLpNorm_le_eLpNorm_of_exponent_le (by norm_num) hg
  have h3 : eLpNorm g 2 ρ ^ (2 : ℝ) = ∫⁻ x, ‖g x‖ₑ ^ (2 : ℝ) ∂ρ := by
    have e := eLpNorm_nnreal_pow_eq_lintegral (μ := ρ) (f := g) (p := (2 : ℝ≥0))
      two_ne_zero
    simpa using e
  calc ‖∫ x, g x ∂ρ‖ₑ ^ (2 : ℝ) ≤ eLpNorm g 2 ρ ^ (2 : ℝ) :=
        ENNReal.rpow_le_rpow (h1.trans h2) (by norm_num)
    _ = ∫⁻ x, ‖g x‖ₑ ^ (2 : ℝ) ∂ρ := h3

/-- **Integrating out a redrawn coordinate preserves `L²`.** If `F ∈ L²(μ ⊗ ρ)`
with `ρ` a probability measure, then `x ↦ ∫ F(x, y) dρ(y)` is in `L²(μ)`:
`∫ (∫ F(x, ·) dρ)² dμ ≤ ∫ F² d(μ ⊗ ρ)` (Jensen in `y`, then Tonelli). -/
theorem memLp_integral_right {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {μ : Measure α} {ρ : Measure β} [SFinite μ] [IsProbabilityMeasure ρ]
    {F : α × β → ℝ} (hFm : StronglyMeasurable F) (hF : MemLp F 2 (μ.prod ρ)) :
    MemLp (fun x => ∫ y, F (x, y) ∂ρ) 2 μ := by
  refine ⟨hFm.integral_prod_right'.aestronglyMeasurable, ?_⟩
  have hF2 := hF.2
  rw [eLpNorm_lt_top_iff_lintegral_rpow_enorm_lt_top two_ne_zero ENNReal.ofNat_ne_top]
    at hF2 ⊢
  rw [ENNReal.toReal_ofNat] at hF2 ⊢
  have hmeas : Measurable (fun z : α × β => ‖F z‖ₑ ^ (2 : ℝ)) :=
    hFm.measurable.enorm.pow_const _
  calc ∫⁻ x, ‖∫ y, F (x, y) ∂ρ‖ₑ ^ (2 : ℝ) ∂μ
      ≤ ∫⁻ x, ∫⁻ y, ‖F (x, y)‖ₑ ^ (2 : ℝ) ∂ρ ∂μ :=
        lintegral_mono fun x => enorm_integral_rpow_two_le ρ (g := fun y => F (x, y))
          (hFm.comp_measurable measurable_prodMk_left).aestronglyMeasurable
    _ = ∫⁻ z, ‖F z‖ₑ ^ (2 : ℝ) ∂(μ.prod ρ) := (lintegral_prod _ hmeas.aemeasurable).symm
    _ < ∞ := hF2

end GenericProd

/-! ## §2 The intervention weight

Real algebra only. Domination, `ϖ(a) p(l) ≤ M f_A_L(a, l)`, says the product of
the marginals -- the law the intervention redraws `(L, A)` from -- is dominated by
the observed joint law. In particular `f_A_L(a, l) = 0` forces `ϖ(a) p(l) = 0`:
the redraw never lands off the support. Everything about the weight is DERIVED
from domination, and domination itself is DERIVED (`DoseLaw.dom`, §5) from
Kennedy et al.'s positivity and a bounded `ϖ`, by `dom_of_propensity_lower_bound`
below. -/

section Weight

variable {ι : Type*}

/-- The intervention weight `W(a, l) = ϖ(a) p(l) / f_A_L(a, l)`; with
`π(a | l) = f_A_L(a, l)/p(l)` this is `ϖ(a)/π(a | l)` (`weight_eq_div_propensity`). -/
noncomputable def weight (fA : ℝ → ℝ) (fL : ι → ℝ) (fAL : ℝ → ι → ℝ) (a : ℝ) (l : ι) : ℝ :=
  fA a * fL l / fAL a l

/-- Kennedy et al.'s propensity `π(a | l) = f_A_L(a, l)/p(l)`, the conditional
density of `A` given `L = l` (meaningful where `p(l) > 0`). -/
noncomputable def propensity (fL : ι → ℝ) (fAL : ℝ → ι → ℝ) (a : ℝ) (l : ι) : ℝ :=
  fAL a l / fL l

/-- `W = ϖ/π`: a field identity, valid at EVERY point (under Lean's `x / 0 = 0`
both sides vanish where `f_A_L(a, l) = 0`). -/
theorem weight_eq_div_propensity (fA : ℝ → ℝ) (fL : ι → ℝ) (fAL : ℝ → ι → ℝ) (a : ℝ)
    (l : ι) : weight fA fL fAL a l = fA a / propensity fL fAL a l := by
  rw [weight, propensity, div_div_eq_mul_div]

/-- **Kennedy et al.'s Assumption 2, two equivalent spellings.** With nonnegative
`p` and `f_A_L`, the joint-density form `π_min p(l) ≤ f_A_L(a, l)` for every `l`
(what `DoseLaw.pos` states, for `a` in the treatment support `ϖ(a) > 0`) holds
**iff** `π(a | l) ≥ π_min` for every `l` with `p(l) > 0` -- Kennedy et al.'s
"`π(a | l) ≥ π_min > 0` for all `l ∈ 𝓛`", `𝓛` the covariate support. At `p(l) = 0`
the joint-density form is automatic (`0 ≤ f_A_L`). -/
theorem propensity_lower_bound_iff {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL : ℝ → ι → ℝ} {c : ℝ}
    (hfL : ∀ l, 0 ≤ fL l) (hfAL : ∀ a l, 0 ≤ fAL a l) :
    (∀ a l, 0 < fA a → c * fL l ≤ fAL a l)
      ↔ ∀ a l, 0 < fA a → 0 < fL l → c ≤ propensity fL fAL a l := by
  constructor
  · intro h a l ha hl
    rw [propensity, le_div_iff₀ hl]
    exact h a l ha
  · intro h a l ha
    rcases (hfL l).lt_or_eq with hl | hl
    · have h1 := h a l ha hl
      rwa [propensity, le_div_iff₀ hl] at h1
    · rw [← hl, mul_zero]
      exact hfAL a l

/-- Domination forces the product of the marginals to vanish wherever the joint
density does. -/
theorem marg_eq_zero_of_eq_zero {M : ℝ} {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL : ℝ → ι → ℝ}
    (hfA : ∀ a, 0 ≤ fA a) (hfL : ∀ l, 0 ≤ fL l)
    (hdom : ∀ a l, fA a * fL l ≤ M * fAL a l) {a : ℝ} {l : ι} (h : fAL a l = 0) :
    fA a * fL l = 0 := by
  have h1 := hdom a l
  rw [h, mul_zero] at h1
  exact le_antisymm h1 (mul_nonneg (hfA a) (hfL l))

/-- **The weight is well defined**: `W(a, l)·f_A_L(a, l) = ϖ(a) p(l)` at EVERY
point, including where `f_A_L(a, l) = 0` (both sides vanish, by domination). -/
theorem weight_mul_density {M : ℝ} {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL : ℝ → ι → ℝ}
    (hfA : ∀ a, 0 ≤ fA a) (hfL : ∀ l, 0 ≤ fL l)
    (hdom : ∀ a l, fA a * fL l ≤ M * fAL a l) (a : ℝ) (l : ι) :
    weight fA fL fAL a l * fAL a l = fA a * fL l := by
  by_cases h : fAL a l = 0
  · rw [h, mul_zero, marg_eq_zero_of_eq_zero hfA hfL hdom h]
  · rw [weight, div_mul_cancel₀ _ h]

theorem weight_nonneg {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL : ℝ → ι → ℝ}
    (hfA : ∀ a, 0 ≤ fA a) (hfL : ∀ l, 0 ≤ fL l) (hfAL : ∀ a l, 0 ≤ fAL a l)
    (a : ℝ) (l : ι) : 0 ≤ weight fA fL fAL a l :=
  div_nonneg (mul_nonneg (hfA a) (hfL l)) (hfAL a l)

/-- **Domination ⟹ a bounded weight**, `W ≤ max M 0`, everywhere. -/
theorem weight_le {M : ℝ} {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL : ℝ → ι → ℝ}
    (hfAL : ∀ a l, 0 ≤ fAL a l) (hdom : ∀ a l, fA a * fL l ≤ M * fAL a l)
    (a : ℝ) (l : ι) : weight fA fL fAL a l ≤ max M 0 := by
  rcases (hfAL a l).lt_or_eq with hpos | hzero
  · rw [weight, div_le_iff₀ hpos]
    calc fA a * fL l ≤ M * fAL a l := hdom a l
      _ ≤ max M 0 * fAL a l := mul_le_mul_of_nonneg_right (le_max_left _ _) hpos.le
  · rw [weight, ← hzero, div_zero]
    exact le_max_right _ _

theorem abs_weight_le {M : ℝ} {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL : ℝ → ι → ℝ}
    (hfA : ∀ a, 0 ≤ fA a) (hfL : ∀ l, 0 ≤ fL l) (hfAL : ∀ a l, 0 ≤ fAL a l)
    (hdom : ∀ a l, fA a * fL l ≤ M * fAL a l) (a : ℝ) (l : ι) :
    |weight fA fL fAL a l| ≤ max M 0 := by
  rw [abs_of_nonneg (weight_nonneg hfA hfL hfAL a l)]
  exact weight_le hfAL hdom a l

theorem measurable_weight [MeasurableSpace ι] {fA : ℝ → ℝ} {fL : ι → ℝ}
    {fAL : ℝ → ι → ℝ} (hfA : Measurable fA) (hfL : Measurable fL)
    (hfAL : Measurable (Function.uncurry fAL)) :
    Measurable (Function.uncurry (weight fA fL fAL)) := by
  have h1 : Measurable (fun p : ℝ × ι => fA p.1 * fL p.2) :=
    (hfA.comp measurable_fst).mul (hfL.comp measurable_snd)
  exact h1.div hfAL

/-- **The bridge from Kennedy et al.'s conditions to domination** (used by
`DoseLaw.dom`). A propensity bounded below on the support of the marginal
(`π(a | l) ≥ c` wherever `ϖ(a) > 0`, written `c·p(l) ≤ f_A_L(a, l)`) TOGETHER WITH
a bounded marginal density `ϖ ≤ B` implies domination, with `M = B/c`, at EVERY
`(a, l)`. Off the treatment support (`ϖ(a) = 0`) no positivity is needed: the left
side is `0` and the right side is `≥ 0` (`B ≥ ϖ ≥ 0`, `c > 0`, `f_A_L ≥ 0`).
The propensity bound alone does not suffice: without a bounded `ϖ` it admits laws
violating domination, with `φ ∉ L²` (`weak_hypotheses_insufficient`, witness
file). Domination alone does not give the propensity bound: it admits laws with
full-line treatment support, where none can hold (witness file). -/
theorem dom_of_propensity_lower_bound {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL : ℝ → ι → ℝ}
    {c B : ℝ} (hc : 0 < c) (hfA : ∀ a, 0 ≤ fA a) (hfL : ∀ l, 0 ≤ fL l)
    (hfAL : ∀ a l, 0 ≤ fAL a l)
    (hpos : ∀ a l, 0 < fA a → c * fL l ≤ fAL a l) (hB : ∀ a, fA a ≤ B) :
    ∀ a l, fA a * fL l ≤ (B / c) * fAL a l := by
  intro a l
  have hB0 : 0 ≤ B / c := div_nonneg ((hfA a).trans (hB a)) hc.le
  rcases (hfA a).lt_or_eq with h | h
  · calc fA a * fL l ≤ B * fL l := mul_le_mul_of_nonneg_right (hB a) (hfL l)
      _ = (B / c) * (c * fL l) := by rw [← mul_assoc, div_mul_cancel₀ B hc.ne']
      _ ≤ (B / c) * fAL a l := mul_le_mul_of_nonneg_left (hpos a l h) hB0
  · rw [← h, zero_mul]
    exact mul_nonneg hB0 (hfAL a l)

end Weight

/-! ## §3 The hypotheses -/

/-- **The hypotheses**, all about the law of `O = (L, A, Y)` under `P` and the
symbols `fA`, `fL`, `fAL`, `m` the derivation registered (`f_A`, `f_L`, `f_A_L`
and the regression); none mentions a candidate, an influence function, a tangent
space or efficiency.

* `mSub` is the conditioning σ-algebra; `σ(A, L)` is the intended instance, and
  quantifying over it only strengthens the statement.
* `law`: the law of `(L, A)` has density `fAL(a, l)` with respect to `ν ⊗ λ`, `λ`
  Lebesgue measure on the WHOLE line.
* `lawA`, `lawL`: the laws of `A` and of `L` have densities `fA` (w.r.t. `λ`) and
  `fL` (w.r.t. `ν`). This is what makes `ϖ = fA` the marginal treatment density
  OF `P` -- the intervention density is a functional of the law, not a fixed
  known density.
* `pos`: **Kennedy et al.'s Assumption 2 (positivity)**, some `π_min > 0` with
  `π_min p(l) ≤ f_A_L(a, l)` for every `l` and every treatment value `a` in the
  support of `ϖ` (`ϖ(a) > 0`): `π(a | l) ≥ π_min` for all `l` in the covariate
  support (`propensity_lower_bound_iff`, `DoseLaw.propensity_ge`), at every `a`
  the intervention can draw. Nothing is required where `ϖ(a) = 0`.
* `varpi_bdd`: **the marginal treatment density is bounded**, some `K` with
  `ϖ(a) ≤ K` for every `a`. Kennedy et al.'s estimation theorems obtain it from a
  compact treatment support and a continuous `ϖ`; without it positivity does not
  suffice (`weak_hypotheses_insufficient`, witness file).
* `pos` and `varpi_bdd` are stated for the chosen versions EVERYWHERE (the
  convention of all fields). This loses nothing: if `ϖ ≤ K` holds `λ`-a.e., then
  `min ϖ K` is another version (`K > 0`, so it has the same support); if then
  `π_min p ≤ f_A_L` holds `ν ⊗ λ`-a.e. on `{ϖ > 0}`, then
  `max f_A_L (π_min p 1{ϖ > 0})` is another version of `f_A_L`; both changes are on
  null sets, so `law`, `lawA` and every integral are unchanged. **Domination**
  (`ϖ p ≤ M f_A_L`, i.e. a bounded weight `ϖ/π`) is DERIVED from the two:
  `DoseLaw.dom`, with `M = K/π_min`.
* `Y_L2`: `E[Y²] < ∞`.
* `nuis`: `E[Y | mSub] = m(A, L)`, `m` a fixed jointly measurable version of the
  regression. -/
structure DoseLaw {Ω : Type*} (mSub : MeasurableSpace Ω) {m₀ : MeasurableSpace Ω}
    (P : Measure[m₀] Ω) {ι : Type*} [MeasurableSpace ι] (ν : Measure ι)
    (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) (fA : ℝ → ℝ) (fL : ι → ℝ)
    (fAL m : ℝ → ι → ℝ) : Prop where
  le : mSub ≤ m₀
  A_meas : Measurable[mSub] A
  L_meas : Measurable[mSub] L
  fA_meas : Measurable fA
  fL_meas : Measurable fL
  fAL_meas : Measurable (Function.uncurry fAL)
  m_meas : Measurable (Function.uncurry m)
  fA_nonneg : ∀ a, 0 ≤ fA a
  fL_nonneg : ∀ l, 0 ≤ fL l
  fAL_nonneg : ∀ a l, 0 ≤ fAL a l
  law : P.map (fun ω => (L ω, A ω))
    = (ν.prod volume).withDensity (fun p => ENNReal.ofReal (fAL p.2 p.1))
  lawA : P.map A = volume.withDensity (fun a => ENNReal.ofReal (fA a))
  lawL : P.map L = ν.withDensity (fun l => ENNReal.ofReal (fL l))
  pos : ∃ πmin : ℝ, 0 < πmin ∧ ∀ a l, 0 < fA a → πmin * fL l ≤ fAL a l
  varpi_bdd : ∃ K : ℝ, ∀ a, fA a ≤ K
  Y_L2 : MemLp Y 2 P
  nuis : P[Y | mSub] =ᵐ[P] fun ω => m (A ω) (L ω)

/-! ## §4 The objects: estimand, marginal blocks, representer, candidate -/

section Objects

variable {Ω : Type*} {ι : Type*}

/-- `W(A, L)`. -/
noncomputable def weightAt (fA : ℝ → ℝ) (fL : ι → ℝ) (fAL : ℝ → ι → ℝ) (A : Ω → ℝ)
    (L : Ω → ι) : Ω → ℝ :=
  fun ω => weight fA fL fAL (A ω) (L ω)

/-- `m(A, L)`. -/
def regAt (m : ℝ → ι → ℝ) (A : Ω → ℝ) (L : Ω → ι) : Ω → ℝ :=
  fun ω => m (A ω) (L ω)

/-- **`T_L(l) = ∫ ϖ(a) m(a, l) da`** -- `A` redrawn from its marginal, `L` held.
The compiler's `∫ f_A(A) E[Y | A, L = L*] dA`. -/
noncomputable def TL (fA : ℝ → ℝ) (m : ℝ → ι → ℝ) (l : ι) : ℝ :=
  ∫ a, fA a * m a l

/-- **`T_A(a) = ∫ p(l) m(a, l) dν(l)`** -- `L` redrawn from its marginal, `A` held.
The compiler's `∫ f_L(L) E[Y | A = A*, L] dL`. -/
noncomputable def TA [MeasurableSpace ι] (ν : Measure ι) (fL : ι → ℝ) (m : ℝ → ι → ℝ)
    (a : ℝ) : ℝ :=
  ∫ l, fL l * m a l ∂ν

/-- **The estimand, in the form the DSL states and the compiler lowered**:
`ψ = ∫_L ∫_A m(a, l) ϖ(a) p(l) da dν(l)` (inner integral over the treatment,
outer over the covariate) -- the compiler's
`∫ E[Y | A, L] f_A(A) f_L(L) dA dL`. -/
noncomputable def target [MeasurableSpace ι] (ν : Measure ι) (fA : ℝ → ℝ) (fL : ι → ℝ)
    (m : ℝ → ι → ℝ) : ℝ :=
  ∫ l, ∫ a, m a l * fA a * fL l ∂volume ∂ν

/-- **The compiled derivative's representer**:
`K = W(A, L)(Y − m(A, L)) + T_L(L) + T_A(A)`. Taken as given: the
compiled derivative is the starting point (`docs/trust-model.md`). -/
noncomputable def hRepr [MeasurableSpace ι] (ν : Measure ι) (fA : ℝ → ℝ) (fL : ι → ℝ)
    (fAL m : ℝ → ι → ℝ) (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + TL fA m (L ω)
    + TA ν fL m (A ω)

/-- **The candidate**, with a free centring constant `c`. -/
noncomputable def candidateRaw [MeasurableSpace ι] (ν : Measure ι) (fA : ℝ → ℝ)
    (fL : ι → ℝ) (fAL m : ℝ → ι → ℝ) (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) (c : ℝ) :
    Ω → ℝ :=
  fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + TL fA m (L ω)
    + TA ν fL m (A ω) - c

/-- `K − φ = c`, a constant. -/
theorem hRepr_sub_candidateRaw [MeasurableSpace ι] (ν : Measure ι) (fA : ℝ → ℝ)
    (fL : ι → ℝ) (fAL m : ℝ → ι → ℝ) (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) (c : ℝ)
    (ω : Ω) : hRepr ν fA fL fAL m A L Y ω - candidateRaw ν fA fL fAL m A L Y c ω = c := by
  simp [hRepr, candidateRaw]

theorem measurable_TL [MeasurableSpace ι] {fA : ℝ → ℝ} {m : ℝ → ι → ℝ}
    (hfA : Measurable fA) (hm : Measurable (Function.uncurry m)) :
    Measurable (TL fA m) := by
  have hF : StronglyMeasurable (fun p : ι × ℝ => fA p.2 * m p.2 p.1) :=
    ((hfA.comp measurable_snd).mul (hm.comp measurable_swap)).stronglyMeasurable
  exact hF.integral_prod_right'.measurable

theorem measurable_TA [MeasurableSpace ι] {ν : Measure ι} [SFinite ν] {fL : ι → ℝ}
    {m : ℝ → ι → ℝ} (hfL : Measurable fL) (hm : Measurable (Function.uncurry m)) :
    Measurable (TA ν fL m) := by
  have hF : StronglyMeasurable (fun p : ℝ × ι => fL p.2 * m p.1 p.2) :=
    ((hfL.comp measurable_snd).mul hm).stronglyMeasurable
  exact hF.integral_prod_right'.measurable

end Objects

/-! ## §5 What the hypotheses imply

The sub-σ-algebra is declared BEFORE the ambient `m₀`, so instance search for
the sample space's σ-algebra (in `P.map`, `CandidateIF P`, …) finds `m₀`. -/

section Law

variable {Ω : Type*} {mSub m₀ : MeasurableSpace Ω} {ι : Type*} [MeasurableSpace ι]
  {P : Measure[m₀] Ω} {ν : Measure ι} {A : Ω → ℝ} {L : Ω → ι} {Y : Ω → ℝ}
  {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL m : ℝ → ι → ℝ}

namespace DoseLaw

/-- **Domination, DERIVED from Kennedy et al.'s conditions** -- not a hypothesis.
Positivity on the treatment support (`pos`, constant `π_min`) and a bounded
marginal treatment density (`varpi_bdd`, constant `K`) give
`ϖ(a) p(l) ≤ (K/π_min) f_A_L(a, l)` at EVERY `(a, l)`, by
`dom_of_propensity_lower_bound`. Off the treatment support the bound needs no
positivity: where `ϖ(a) = 0` the left side is `0` and the right side is `≥ 0`
(`K ≥ ϖ ≥ 0`, `π_min > 0`, `f_A_L ≥ 0`). -/
theorem dom (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∃ M : ℝ, ∀ a l, fA a * fL l ≤ M * fAL a l := by
  obtain ⟨πmin, hπ, hpos⟩ := h.pos
  obtain ⟨K, hK⟩ := h.varpi_bdd
  exact ⟨K / πmin, dom_of_propensity_lower_bound hπ h.fA_nonneg h.fL_nonneg h.fAL_nonneg
    hpos hK⟩

/-- **The field `pos` read in Kennedy et al.'s own words**: some `π_min > 0` with
`π(a | l) ≥ π_min` for every treatment value in the support of `ϖ` and every
covariate value in the support of `p`. -/
theorem propensity_ge (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∃ πmin : ℝ, 0 < πmin ∧
      ∀ a l, 0 < fA a → 0 < fL l → πmin ≤ propensity fL fAL a l := by
  obtain ⟨πmin, hπ, hpos⟩ := h.pos
  exact ⟨πmin, hπ, (propensity_lower_bound_iff h.fL_nonneg h.fAL_nonneg).1 hpos⟩

theorem A_meas₀ (h : DoseLaw mSub P ν A L Y fA fL fAL m) : Measurable A :=
  h.A_meas.mono h.le le_rfl

theorem L_meas₀ (h : DoseLaw mSub P ν A L Y fA fL fAL m) : Measurable L :=
  h.L_meas.mono h.le le_rfl

theorem pair_meas (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    Measurable (fun ω => (L ω, A ω)) :=
  h.L_meas₀.prodMk h.A_meas₀

theorem fA_dens_meas (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    Measurable (fun a => ENNReal.ofReal (fA a)) :=
  ENNReal.measurable_ofReal.comp h.fA_meas

theorem fL_dens_meas (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    Measurable (fun l => ENNReal.ofReal (fL l)) :=
  ENNReal.measurable_ofReal.comp h.fL_meas

theorem fAL_dens_meas (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    Measurable (fun p : ι × ℝ => ENNReal.ofReal (fAL p.2 p.1)) :=
  ENNReal.measurable_ofReal.comp (h.fAL_meas.comp measurable_swap)

theorem weightAt_sm (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    StronglyMeasurable[mSub] (weightAt fA fL fAL A L) :=
  ((measurable_weight h.fA_meas h.fL_meas h.fAL_meas).comp
    (h.A_meas.prodMk h.L_meas)).stronglyMeasurable

theorem regAt_sm (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    StronglyMeasurable[mSub] (regAt m A L) :=
  (h.m_meas.comp (h.A_meas.prodMk h.L_meas)).stronglyMeasurable

/-- **The weight is well defined**, at every point: `W·f_A_L = ϖ·p`. -/
theorem weight_mul_density' (h : DoseLaw mSub P ν A L Y fA fL fAL m) (a : ℝ) (l : ι) :
    weight fA fL fAL a l * fAL a l = fA a * fL l := by
  obtain ⟨M, hM⟩ := h.dom
  exact weight_mul_density h.fA_nonneg h.fL_nonneg hM a l

/-- **Domination ⟹ a bounded weight.** Both are derived: domination from
`pos` and `varpi_bdd` (`DoseLaw.dom`), the bound `max M 0` from domination. -/
theorem exists_weight_bound (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ a l, |weight fA fL fAL a l| ≤ C := by
  obtain ⟨M, hM⟩ := h.dom
  exact ⟨max M 0, le_max_right _ _,
    fun a l => abs_weight_le h.fA_nonneg h.fL_nonneg h.fAL_nonneg hM a l⟩

theorem exists_weightAt_bound (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ ω, |weightAt fA fL fAL A L ω| ≤ C := by
  obtain ⟨C, hC0, hC⟩ := h.exists_weight_bound
  exact ⟨C, hC0, fun ω => hC _ _⟩

/-- `W(A, L) ∈ L²` (indeed `L^∞`). -/
theorem weightAt_memLp (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P] :
    MemLp (weightAt fA fL fAL A L) 2 P := by
  obtain ⟨C, -, hC⟩ := h.exists_weightAt_bound
  exact MemLp.of_bound (h.weightAt_sm.mono h.le).aestronglyMeasurable C
    (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hC ω)

/-- **Almost surely the joint density at the observation is positive.** Derived
from the law. A certificate uses it to move between the single fraction
`(…)/f_A_L(A, L)` the derivation prints and the split form used here. -/
theorem ae_density_pos (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∀ᵐ ω ∂P, 0 < fAL (A ω) (L ω) := by
  have hS : MeasurableSet {p : ι × ℝ | fAL p.2 p.1 ≤ 0} :=
    measurableSet_le (h.fAL_meas.comp measurable_swap) measurable_const
  have h0 : P.map (fun ω => (L ω, A ω)) {p : ι × ℝ | fAL p.2 p.1 ≤ 0} = 0 := by
    rw [h.law, withDensity_apply _ hS]
    have hz : Set.EqOn (fun p : ι × ℝ => ENNReal.ofReal (fAL p.2 p.1)) (fun _ => 0)
        {p : ι × ℝ | fAL p.2 p.1 ≤ 0} := fun p hp => ENNReal.ofReal_eq_zero.2 hp
    rw [setLIntegral_congr_fun hS hz]
    simp
  rw [Measure.map_apply h.pair_meas hS] at h0
  rw [ae_iff]
  refine measure_mono_null (fun ω hω => ?_) h0
  simp only [Set.mem_setOf_eq, not_lt] at hω
  exact hω

/-- `m(A, L) ∈ L²`, from conditional Jensen and the regression identity. -/
theorem regAt_memLp (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P] :
    MemLp (regAt m A L) 2 P :=
  MemLp.ae_eq h.nuis (h.Y_L2.condExp (m := mSub))

/-- Integrals of functions of `(L, A)` against the law. -/
theorem integral_pair (h : DoseLaw mSub P ν A L Y fA fL fAL m) (g : ι × ℝ → ℝ)
    (hg : Measurable g) :
    ∫ ω, g (L ω, A ω) ∂P = ∫ p, fAL p.2 p.1 * g p ∂(ν.prod volume) := by
  have e1 : ∫ ω, g (L ω, A ω) ∂P = ∫ p, g p ∂(P.map (fun ω => (L ω, A ω))) :=
    (integral_map h.pair_meas.aemeasurable hg.aestronglyMeasurable).symm
  rw [e1, h.law, integral_withDensity_eq_integral_toReal_smul h.fAL_dens_meas
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
  simp only [smul_eq_mul]
  rw [ENNReal.toReal_ofReal (h.fAL_nonneg _ _)]

/-- Integrals of functions of `A`: the law of `A` has density `ϖ`. -/
theorem integral_A (h : DoseLaw mSub P ν A L Y fA fL fAL m) (g : ℝ → ℝ)
    (hg : Measurable g) : ∫ ω, g (A ω) ∂P = ∫ a, fA a * g a := by
  have e1 : ∫ ω, g (A ω) ∂P = ∫ a, g a ∂(P.map A) :=
    (integral_map h.A_meas₀.aemeasurable hg.aestronglyMeasurable).symm
  rw [e1, h.lawA, integral_withDensity_eq_integral_toReal_smul h.fA_dens_meas
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun a => ?_)
  simp only [smul_eq_mul]
  rw [ENNReal.toReal_ofReal (h.fA_nonneg _)]

/-- Integrals of functions of `L`: the law of `L` has density `p` w.r.t. `ν`. -/
theorem integral_L (h : DoseLaw mSub P ν A L Y fA fL fAL m) (g : ι → ℝ)
    (hg : Measurable g) : ∫ ω, g (L ω) ∂P = ∫ l, fL l * g l ∂ν := by
  have e1 : ∫ ω, g (L ω) ∂P = ∫ l, g l ∂(P.map L) :=
    (integral_map h.L_meas₀.aemeasurable hg.aestronglyMeasurable).symm
  rw [e1, h.lawL, integral_withDensity_eq_integral_toReal_smul h.fL_dens_meas
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun l => ?_)
  simp only [smul_eq_mul]
  rw [ENNReal.toReal_ofReal (h.fL_nonneg _)]

/-- **The product of the marginals** `law(L) ⊗ law(A)` has density
`p(l) ϖ(a)` with respect to `ν ⊗ λ`. -/
theorem prodMarg_eq (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    (P.map L).prod (P.map A)
      = (ν.prod volume).withDensity
          (fun p => ENNReal.ofReal (fL p.1) * ENNReal.ofReal (fA p.2)) := by
  rw [h.lawL, h.lawA]
  exact prod_withDensity h.fL_dens_meas h.fA_dens_meas

/-- **Domination of laws**: `law(L) ⊗ law(A) ≤ M · law(L, A)` for a finite `M`
(DERIVED, from the pointwise domination `DoseLaw.dom`). -/
theorem prodMarg_le (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∃ c : ℝ≥0∞, c ≠ ∞ ∧
      (P.map L).prod (P.map A) ≤ c • P.map (fun ω => (L ω, A ω)) := by
  obtain ⟨M, hM⟩ := h.dom
  refine ⟨ENNReal.ofReal (max M 0), ENNReal.ofReal_ne_top, ?_⟩
  rw [h.prodMarg_eq, h.law, ← withDensity_smul _ h.fAL_dens_meas]
  refine withDensity_mono (Filter.Eventually.of_forall fun p => ?_)
  simp only [Pi.smul_apply, smul_eq_mul]
  rw [← ENNReal.ofReal_mul (h.fL_nonneg _), ← ENNReal.ofReal_mul (le_max_right M 0)]
  apply ENNReal.ofReal_le_ofReal
  calc fL p.1 * fA p.2 = fA p.2 * fL p.1 := mul_comm _ _
    _ ≤ M * fAL p.2 p.1 := hM p.2 p.1
    _ ≤ max M 0 * fAL p.2 p.1 :=
        mul_le_mul_of_nonneg_right (le_max_left _ _) (h.fAL_nonneg _ _)

theorem prodMarg_isProb (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P] :
    IsProbabilityMeasure ((P.map L).prod (P.map A)) := by
  haveI := Measure.isProbabilityMeasure_map (μ := P) h.L_meas₀.aemeasurable
  haveI := Measure.isProbabilityMeasure_map (μ := P) h.A_meas₀.aemeasurable
  infer_instance

/-- The regression, as a function on `ι × ℝ`, is `L²` under the law of `(L, A)`. -/
theorem reg_memLp_law (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P] :
    MemLp (fun p : ι × ℝ => m p.2 p.1) 2 (P.map (fun ω => (L ω, A ω))) := by
  have hg : Measurable (fun p : ι × ℝ => m p.2 p.1) := h.m_meas.comp measurable_swap
  exact (memLp_map_measure_iff hg.aestronglyMeasurable h.pair_meas.aemeasurable).2
    h.regAt_memLp

/-- **The regression is `L²` under the product of the marginals** -- DERIVED:
`∫ m² dQ ≤ M · E[m(A, L)²] ≤ M · E[Y²]`. -/
theorem reg_memLp_prodMarg (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    [IsProbabilityMeasure P] :
    MemLp (fun p : ι × ℝ => m p.2 p.1) 2 ((P.map L).prod (P.map A)) := by
  obtain ⟨c, hc, hle⟩ := h.prodMarg_le
  exact h.reg_memLp_law.of_measure_le_smul hc hle

theorem reg_integrable_prodMarg (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    [IsProbabilityMeasure P] :
    Integrable (fun p : ι × ℝ => m p.2 p.1) ((P.map L).prod (P.map A)) := by
  haveI := h.prodMarg_isProb
  exact h.reg_memLp_prodMarg.integrable (by norm_num)

/-- `T_L(l)` is the regression integrated against the LAW of `A`. -/
theorem TL_eq (h : DoseLaw mSub P ν A L Y fA fL fAL m) (l : ι) :
    TL fA m l = ∫ a, m a l ∂(P.map A) := by
  rw [h.lawA, integral_withDensity_eq_integral_toReal_smul h.fA_dens_meas
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top), TL]
  refine integral_congr_ae (Filter.Eventually.of_forall fun a => ?_)
  show fA a * m a l = (ENNReal.ofReal (fA a)).toReal • m a l
  rw [smul_eq_mul, ENNReal.toReal_ofReal (h.fA_nonneg a)]

/-- `T_A(a)` is the regression integrated against the LAW of `L`. -/
theorem TA_eq (h : DoseLaw mSub P ν A L Y fA fL fAL m) (a : ℝ) :
    TA ν fL m a = ∫ l, m a l ∂(P.map L) := by
  rw [h.lawL, integral_withDensity_eq_integral_toReal_smul h.fL_dens_meas
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top), TA]
  refine integral_congr_ae (Filter.Eventually.of_forall fun l => ?_)
  show fL l * m a l = (ENNReal.ofReal (fL l)).toReal • m a l
  rw [smul_eq_mul, ENNReal.toReal_ofReal (h.fL_nonneg l)]

/-- **The `L`-block has mean `ψ`**: `E[T_L(L)] = ∫_L p(l) ∫_A ϖ(a) m(a, l) = ψ`.
Only the law of `L` and the definition are used (no Fubini). -/
theorem TL_integral (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∫ ω, TL fA m (L ω) ∂P = target ν fA fL m := by
  rw [h.integral_L (TL fA m) (measurable_TL h.fA_meas h.m_meas), target]
  refine integral_congr_ae (Filter.Eventually.of_forall fun l => ?_)
  show fL l * TL fA m l = ∫ a, m a l * fA a * fL l
  rw [TL, ← integral_const_mul]
  refine integral_congr_ae (Filter.Eventually.of_forall fun a => ?_)
  show fL l * (fA a * m a l) = m a l * fA a * fL l
  ring

/-- `ψ` is the integral of the regression against the product of the marginals. -/
theorem prodMarg_integral (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P]
    [SFinite ν] :
    ∫ p, m p.2 p.1 ∂((P.map L).prod (P.map A)) = target ν fA fL m := by
  have hTL : Measurable (TL fA m) := measurable_TL h.fA_meas h.m_meas
  have e1 : ∫ p, m p.2 p.1 ∂((P.map L).prod (P.map A))
      = ∫ l, ∫ a, m a l ∂(P.map A) ∂(P.map L) :=
    integral_prod (fun p : ι × ℝ => m p.2 p.1) h.reg_integrable_prodMarg
  have e2 : ∫ l, ∫ a, m a l ∂(P.map A) ∂(P.map L) = ∫ l, TL fA m l ∂(P.map L) :=
    integral_congr_ae (Filter.Eventually.of_forall fun l => (h.TL_eq l).symm)
  have e3 : ∫ l, TL fA m l ∂(P.map L) = ∫ ω, TL fA m (L ω) ∂P :=
    integral_map h.L_meas₀.aemeasurable hTL.aestronglyMeasurable
  rw [e1, e2, e3, h.TL_integral]

/-- **The `A`-block has mean `ψ`**: `E[T_A(A)] = ∫_A ϖ(a) ∫_L p(l) m(a, l) = ψ`.
The order of integration is exchanged by Fubini on the product of the marginals,
licensed by the DERIVED integrability `reg_integrable_prodMarg`. -/
theorem TA_integral (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P]
    [SFinite ν] :
    ∫ ω, TA ν fL m (A ω) ∂P = target ν fA fL m := by
  have hTA : Measurable (TA ν fL m) := measurable_TA h.fL_meas h.m_meas
  have e1 : ∫ ω, TA ν fL m (A ω) ∂P = ∫ a, TA ν fL m a ∂(P.map A) :=
    (integral_map h.A_meas₀.aemeasurable hTA.aestronglyMeasurable).symm
  have e2 : ∫ a, TA ν fL m a ∂(P.map A) = ∫ a, ∫ l, m a l ∂(P.map L) ∂(P.map A) :=
    integral_congr_ae (Filter.Eventually.of_forall fun a => h.TA_eq a)
  have e3 : ∫ a, ∫ l, m a l ∂(P.map L) ∂(P.map A)
      = ∫ p, m p.2 p.1 ∂((P.map L).prod (P.map A)) :=
    (integral_prod_symm (fun p : ι × ℝ => m p.2 p.1) h.reg_integrable_prodMarg).symm
  rw [e1, e2, e3, h.prodMarg_integral]

/-- **`T_L(L) ∈ L²`** -- DERIVED (Jensen in `a` against the law of `A`, then the
product-of-marginals bound `reg_memLp_prodMarg`), never assumed. -/
theorem TL_memLp (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P]
    [SFinite ν] : MemLp (fun ω => TL fA m (L ω)) 2 P := by
  haveI := Measure.isProbabilityMeasure_map (μ := P) h.A_meas₀.aemeasurable
  have hTL : Measurable (TL fA m) := measurable_TL h.fA_meas h.m_meas
  have hF : StronglyMeasurable (fun p : ι × ℝ => m p.2 p.1) :=
    (h.m_meas.comp measurable_swap).stronglyMeasurable
  have h1 : MemLp (fun l => ∫ a, m a l ∂(P.map A)) 2 (P.map L) :=
    memLp_integral_right hF h.reg_memLp_prodMarg
  have hfun : TL fA m = fun l => ∫ a, m a l ∂(P.map A) := funext h.TL_eq
  have h2 : MemLp (TL fA m) 2 (P.map L) := by rw [hfun]; exact h1
  exact (memLp_map_measure_iff hTL.aestronglyMeasurable h.L_meas₀.aemeasurable).1 h2

/-- **`T_A(A) ∈ L²`** -- DERIVED, symmetrically. -/
theorem TA_memLp (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P]
    [SFinite ν] : MemLp (fun ω => TA ν fL m (A ω)) 2 P := by
  haveI := Measure.isProbabilityMeasure_map (μ := P) h.L_meas₀.aemeasurable
  have hTA : Measurable (TA ν fL m) := measurable_TA h.fL_meas h.m_meas
  have hF : StronglyMeasurable (fun p : ℝ × ι => m p.1 p.2) := h.m_meas.stronglyMeasurable
  have hsw : MemLp (fun p : ℝ × ι => m p.1 p.2) 2 ((P.map A).prod (P.map L)) :=
    h.reg_memLp_prodMarg.comp_measurePreserving Measure.measurePreserving_swap
  have h1 : MemLp (fun a => ∫ l, m a l ∂(P.map L)) 2 (P.map A) :=
    memLp_integral_right hF hsw
  have hfun : TA ν fL m = fun a => ∫ l, m a l ∂(P.map L) := funext h.TA_eq
  have h2 : MemLp (TA ν fL m) 2 (P.map A) := by rw [hfun]; exact h1
  exact (memLp_map_measure_iff hTA.aestronglyMeasurable h.A_meas₀.aemeasurable).1 h2

/-- **The weighted residual** `W(A, L)(Y − m(A, L))` is `L²` with mean zero:
`W` is bounded and `mSub`-measurable, and `E[Y | mSub] = m(A, L)`. -/
theorem weighted_residual (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P] :
    MemLp (fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω)) 2 P
      ∧ ∫ ω, weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) ∂P = 0 := by
  obtain ⟨C, -, hC⟩ := h.exists_weightAt_bound
  exact weighted_residual_memLp_and_mean_zero (mS := mSub) h.le h.weightAt_sm
    (Filter.Eventually.of_forall hC) h.regAt_sm h.Y_L2 h.nuis

/-- **Re-weighting by `W` IS redrawing `(L, A)` from the product of the
marginals.** For every measurable `g`, `E[W(A, L) g(L, A)] = ∫ g d(law L ⊗ law A)`.
No integrability is needed: both sides are the same integral against `ν ⊗ λ`. -/
theorem integral_weightAt_mul (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (g : ι × ℝ → ℝ) (hg : Measurable g) :
    ∫ ω, weightAt fA fL fAL A L ω * g (L ω, A ω) ∂P
      = ∫ p, g p ∂((P.map L).prod (P.map A)) := by
  have hw : Measurable (fun p : ι × ℝ => weight fA fL fAL p.2 p.1 * g p) :=
    ((measurable_weight h.fA_meas h.fL_meas h.fAL_meas).comp measurable_swap).mul hg
  have e1 := h.integral_pair (fun p : ι × ℝ => weight fA fL fAL p.2 p.1 * g p) hw
  have hd : Measurable (fun p : ι × ℝ => ENNReal.ofReal (fL p.1) * ENNReal.ofReal (fA p.2)) :=
    (h.fL_dens_meas.comp measurable_fst).mul (h.fA_dens_meas.comp measurable_snd)
  rw [h.prodMarg_eq, integral_withDensity_eq_integral_toReal_smul hd
    (Filter.Eventually.of_forall fun _ =>
      ENNReal.mul_lt_top ENNReal.ofReal_lt_top ENNReal.ofReal_lt_top)]
  calc ∫ ω, weightAt fA fL fAL A L ω * g (L ω, A ω) ∂P
      = ∫ p, fAL p.2 p.1 * (weight fA fL fAL p.2 p.1 * g p) ∂(ν.prod volume) := e1
    _ = ∫ p, (ENNReal.ofReal (fL p.1) * ENNReal.ofReal (fA p.2)).toReal • g p
          ∂(ν.prod volume) := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
        show fAL p.2 p.1 * (weight fA fL fAL p.2 p.1 * g p)
          = (ENNReal.ofReal (fL p.1) * ENNReal.ofReal (fA p.2)).toReal • g p
        rw [smul_eq_mul, ENNReal.toReal_mul, ENNReal.toReal_ofReal (h.fL_nonneg _),
          ENNReal.toReal_ofReal (h.fA_nonneg _), ← mul_assoc, mul_comm (fAL p.2 p.1),
          h.weight_mul_density']
        ring

/-- The weight has mean one: the product of the marginals is a probability law. -/
theorem integral_weightAt_eq_one (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    [IsProbabilityMeasure P] :
    ∫ ω, weightAt fA fL fAL A L ω ∂P = 1 := by
  have e := h.integral_weightAt_mul (fun _ => (1 : ℝ)) measurable_const
  simp only [mul_one] at e
  rw [e]
  haveI := h.prodMarg_isProb
  simp

/-- The density-ratio form of the estimand: `ψ = E[W(A, L) m(A, L)]`. -/
theorem target_eq_weighted (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    [IsProbabilityMeasure P] [SFinite ν] :
    target ν fA fL m = ∫ ω, weightAt fA fL fAL A L ω * regAt m A L ω ∂P := by
  rw [← h.prodMarg_integral]
  exact (h.integral_weightAt_mul (fun p : ι × ℝ => m p.2 p.1)
    (h.m_meas.comp measurable_swap)).symm

/-- **The inverse-weighting identity** `ψ = E[W(A, L) Y]`. A dropped or wrong
weight would break it. -/
theorem target_eq_ipw (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    [IsProbabilityMeasure P] [SFinite ν] :
    target ν fA fL m = ∫ ω, weightAt fA fL fAL A L ω * Y ω ∂P := by
  obtain ⟨-, hres0⟩ := h.weighted_residual
  have hr2 : MemLp (weightAt fA fL fAL A L) 2 P := h.weightAt_memLp
  have hrY : Integrable (fun ω => weightAt fA fL fAL A L ω * Y ω) P :=
    hr2.integrable_mul h.Y_L2
  have hrM : Integrable (fun ω => weightAt fA fL fAL A L ω * regAt m A L ω) P :=
    hr2.integrable_mul h.regAt_memLp
  have hsplit :
      ∫ ω, weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) ∂P
        = (∫ ω, weightAt fA fL fAL A L ω * Y ω ∂P)
          - ∫ ω, weightAt fA fL fAL A L ω * regAt m A L ω ∂P := by
    rw [← integral_sub hrY hrM]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω)
      = weightAt fA fL fAL A L ω * Y ω - weightAt fA fL fAL A L ω * regAt m A L ω
    ring
  rw [hsplit] at hres0
  rw [h.target_eq_weighted]
  linarith

/-! ### Square integrability, centring, representation -/

/-- The compiled representer is `L²`. -/
theorem hRepr_memLp (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P]
    [SFinite ν] : MemLp (hRepr ν fA fL fAL m A L Y) 2 P :=
  (h.weighted_residual.1.add h.TL_memLp).add h.TA_memLp

/-- **`E_P[K] = 2ψ`**: the residual block drops by conditional centring, and EACH
marginal block integrates to `ψ` -- one copy from the law of `L`
(`TL_integral`), one from the law of `A` (`TA_integral`). -/
theorem hRepr_integral (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P]
    [SFinite ν] : ∫ ω, hRepr ν fA fL fAL m A L Y ω ∂P = 2 * target ν fA fL m := by
  have i1 := h.weighted_residual.1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := h.TL_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i3 := h.TA_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i12 : Integrable (fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω)
      + TL fA m (L ω)) P := i1.add i2
  show ∫ ω, (weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + TL fA m (L ω)
    + TA ν fL m (A ω)) ∂P = 2 * target ν fA fL m
  rw [integral_add i12 i3, integral_add i1 i2, h.weighted_residual.2, h.TL_integral,
    h.TA_integral]
  ring

/-- **`φ_c ∈ L²`** for every constant `c`. -/
theorem candidateRaw_memLp (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P]
    [SFinite ν] (c : ℝ) : MemLp (candidateRaw ν fA fL fAL m A L Y c) 2 P :=
  h.hRepr_memLp.sub (memLp_const c)

/-- The integral of the candidate is `2ψ − c`. -/
theorem candidateRaw_integral (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    [IsProbabilityMeasure P] [SFinite ν] (c : ℝ) :
    ∫ ω, candidateRaw ν fA fL fAL m A L Y c ω ∂P = 2 * target ν fA fL m - c := by
  have hK := h.hRepr_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  show ∫ ω, (hRepr ν fA fL fAL m A L Y ω - c) ∂P = 2 * target ν fA fL m - c
  rw [integral_sub hK (integrable_const c), h.hRepr_integral]
  simp

/-- **Centring**: with the constant `2ψ`, `E_P[φ] = 0`. -/
theorem candidateRaw_integral_target (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    [IsProbabilityMeasure P] [SFinite ν] :
    ∫ ω, candidateRaw ν fA fL fAL m A L Y (2 * target ν fA fL m) ω ∂P = 0 := by
  rw [h.candidateRaw_integral]
  ring

/-- **The centring constant, pinned.** For a real `c`, `E_P[φ_c] = 0` **iff**
`c = 2ψ`, `ψ` the compiled iterated integral. Two copies of the estimand, both
derived: the intervention density is the marginal of the same law. -/
theorem centring_constant_unique (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    [IsProbabilityMeasure P] [SFinite ν] (c : ℝ) :
    ∫ ω, candidateRaw ν fA fL fAL m A L Y c ω ∂P = 0 ↔ c = 2 * target ν fA fL m := by
  rw [h.candidateRaw_integral]
  constructor
  · intro e; linarith
  · intro e; rw [e]; ring

/-- **Representation against the compiled derivative.** For every mean-zero
`s ∈ L²`, `⟪φ_c, s⟫ = ∫ K·s dP = DΨ[s]`, whatever the constant. -/
theorem representation (h : DoseLaw mSub P ν A L Y fA fL fAL m) [IsProbabilityMeasure P]
    [SFinite ν] (c : ℝ) (s : Ω → ℝ) (hs2 : MemLp s 2 P) (hs0 : ∫ ω, s ω ∂P = 0) :
    ∫ ω, candidateRaw ν fA fL fAL m A L Y c ω * s ω ∂P
      = ∫ ω, hRepr ν fA fL fAL m A L Y ω * s ω ∂P := by
  have hKs : Integrable (fun ω => hRepr ν fA fL fAL m A L Y ω * s ω) P :=
    h.hRepr_memLp.integrable_mul hs2
  have hcs : Integrable (fun ω => c * s ω) P := (hs2.integrable (by norm_num)).const_mul c
  have hrw : (fun ω => candidateRaw ν fA fL fAL m A L Y c ω * s ω)
      = fun ω => hRepr ν fA fL fAL m A L Y ω * s ω - c * s ω := by
    funext ω; simp only [hRepr, candidateRaw]; ring
  rw [hrw, integral_sub hKs hcs, integral_const_mul, hs0]
  ring

/-- **The candidate lies in `L²₀(P)`.** -/
theorem candidate_memLp_and_mean_zero (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    [IsProbabilityMeasure P] [SFinite ν] :
    MemLp (candidateRaw ν fA fL fAL m A L Y (2 * target ν fA fL m)) 2 P
      ∧ ∫ ω, candidateRaw ν fA fL fAL m A L Y (2 * target ν fA fL m) ω ∂P = 0 :=
  ⟨h.candidateRaw_memLp _, h.candidateRaw_integral_target⟩

/-! ### Identification: the redrawn evaluations do not depend on versions -/

/-- Two regressions satisfying the hypotheses agree at the observation. -/
theorem reg_ae_eq {m' : ℝ → ι → ℝ} (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (h' : DoseLaw mSub P ν A L Y fA fL fAL m') :
    ∀ᵐ ω ∂P, m (A ω) (L ω) = m' (A ω) (L ω) := by
  filter_upwards [h.nuis, h'.nuis] with ω e1 e2
  rw [← e1, ← e2]

/-- …and therefore under the product of the marginals, by domination of laws:
the redraw never evaluates the regression off the support of `(A, L)`. -/
theorem reg_ae_eq_prodMarg {m' : ℝ → ι → ℝ} (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (h' : DoseLaw mSub P ν A L Y fA fL fAL m') :
    ∀ᵐ p ∂((P.map L).prod (P.map A)), m p.2 p.1 = m' p.2 p.1 := by
  have hS : MeasurableSet {p : ι × ℝ | m p.2 p.1 = m' p.2 p.1} :=
    _root_.measurableSet_eq_fun (h.m_meas.comp measurable_swap)
      (h'.m_meas.comp measurable_swap)
  have h1 : ∀ᵐ p ∂(P.map (fun ω => (L ω, A ω))), m p.2 p.1 = m' p.2 p.1 :=
    (ae_map_iff h.pair_meas.aemeasurable hS).2 (reg_ae_eq h h')
  obtain ⟨c, -, hle⟩ := h.prodMarg_le
  exact (Measure.absolutelyContinuous_of_le_smul hle).ae_le h1

/-- **`ψ` does not depend on the version of the regression.** -/
theorem target_version_free {m' : ℝ → ι → ℝ} (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (h' : DoseLaw mSub P ν A L Y fA fL fAL m') [IsProbabilityMeasure P] [SFinite ν] :
    target ν fA fL m = target ν fA fL m' := by
  rw [h.target_eq_weighted, h'.target_eq_weighted]
  refine integral_congr_ae ?_
  filter_upwards [reg_ae_eq h h'] with ω hω
  simp only [regAt, hω]

/-- **`T_L(L)` does not depend on the version of the regression** (a.s.). -/
theorem TL_version_free {m' : ℝ → ι → ℝ} (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (h' : DoseLaw mSub P ν A L Y fA fL fAL m') [IsProbabilityMeasure P] :
    (fun ω => TL fA m (L ω)) =ᵐ[P] fun ω => TL fA m' (L ω) := by
  have h1 := Measure.ae_ae_of_ae_prod (reg_ae_eq_prodMarg h h')
  have h2 : ∀ᵐ l ∂(P.map L), TL fA m l = TL fA m' l := by
    filter_upwards [h1] with l hl
    rw [h.TL_eq l, h'.TL_eq l]
    exact integral_congr_ae hl
  exact ae_of_ae_map h.L_meas₀.aemeasurable h2

/-- **`T_A(A)` does not depend on the version of the regression** (a.s.). -/
theorem TA_version_free {m' : ℝ → ι → ℝ} (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (h' : DoseLaw mSub P ν A L Y fA fL fAL m') [IsProbabilityMeasure P] [SFinite ν] :
    (fun ω => TA ν fL m (A ω)) =ᵐ[P] fun ω => TA ν fL m' (A ω) := by
  haveI := Measure.isProbabilityMeasure_map (μ := P) h.L_meas₀.aemeasurable
  haveI := Measure.isProbabilityMeasure_map (μ := P) h.A_meas₀.aemeasurable
  have hS : MeasurableSet {p : ℝ × ι | m p.1 p.2 = m' p.1 p.2} :=
    _root_.measurableSet_eq_fun h.m_meas h'.m_meas
  have h0 : ∀ᵐ p ∂((P.map A).prod (P.map L)), m p.1 p.2 = m' p.1 p.2 := by
    rw [← Measure.prod_swap]
    exact (ae_map_iff measurable_swap.aemeasurable hS).2 (reg_ae_eq_prodMarg h h')
  have h1 := Measure.ae_ae_of_ae_prod h0
  have h2 : ∀ᵐ a ∂(P.map A), TA ν fL m a = TA ν fL m' a := by
    filter_upwards [h1] with a ha
    rw [h.TA_eq a, h'.TA_eq a]
    exact integral_congr_ae ha
  exact ae_of_ae_map h.A_meas₀.aemeasurable h2

/-! ### The printed form -/

/-- **The printed form and the split form agree almost surely.** The derivation
prints the candidate as one fraction over `f_A_L(A, L)`:
`(Y ϖ(A) p(L) − c f_A_L(A, L) − ϖ(A) p(L) m(A, L) + f_A_L(A, L) T_L(L)
+ f_A_L(A, L) T_A(A)) / f_A_L(A, L)`. They agree wherever `f_A_L(A, L) ≠ 0`, which
is `P`-a.s. (`ae_density_pos`) -- and ONLY almost surely. -/
theorem candidateRaw_ae_eq_single_fraction (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (c : ℝ) :
    candidateRaw ν fA fL fAL m A L Y c =ᵐ[P] fun ω =>
      (Y ω * fA (A ω) * fL (L ω) - c * fAL (A ω) (L ω)
        - fA (A ω) * fL (L ω) * m (A ω) (L ω)
        + fAL (A ω) (L ω) * TL fA m (L ω) + fAL (A ω) (L ω) * TA ν fL m (A ω))
        / fAL (A ω) (L ω) := by
  filter_upwards [h.ae_density_pos] with ω hω
  have hne : fAL (A ω) (L ω) ≠ 0 := hω.ne'
  have key : fA (A ω) * fL (L ω) / fAL (A ω) (L ω) * fAL (A ω) (L ω)
      = fA (A ω) * fL (L ω) := div_mul_cancel₀ _ hne
  simp only [candidateRaw, weightAt, weight, regAt]
  rw [eq_div_iff hne]
  linear_combination (Y ω - m (A ω) (L ω)) * key

end DoseLaw

end Law

/-! ## §6 The StatLean adapter (as in `TransportedMediation.lean`) -/

section Certificate

variable {Ω : Type*} {mSub m₀ : MeasurableSpace Ω} {ι : Type*} [MeasurableSpace ι]
  {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {ν : Measure ι} [SFinite ν]
  {A : Ω → ℝ} {L : Ω → ι} {Y : Ω → ℝ} {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL m : ℝ → ι → ℝ}

/-- The candidate as a StatLean `CandidateIF`; obligations from §5. -/
noncomputable def candidate (h : DoseLaw mSub P ν A L Y fA fL fAL m) : CandidateIF P where
  raw := candidateRaw ν fA fL fAL m A L Y (2 * target ν fA fL m)
  memLp2 := h.candidate_memLp_and_mean_zero.1
  mean_zero := h.candidate_memLp_and_mean_zero.2

/-- **The pathwise derivative** `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def derivCLM (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (h.hRepr_memLp.toLp (hRepr ν fA fL fAL m A L Y))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = h.hRepr_memLp.toLp (hRepr ν fA fL fAL m A L Y)
        - (∫ ω, hRepr ν fA fL fAL m A L Y ω ∂P) • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := h.hRepr_memLp.coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub (h.hRepr_memLp.toLp (hRepr ν fA fL fAL m A L Y))
    ((∫ ω, hRepr ν fA fL fAL m A L Y ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, hRepr ν fA fL fAL m A L Y ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3, h.hRepr_integral]
  simp only [candidate, candidateRaw, hRepr]
  ring

theorem eif_clause (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hg : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
    have hmem := (g : ↥(L2ZeroMean P)).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hcoe := candidate_coe h
  show inner ℝ ((candidate h).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate h).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate h).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe, inner_sub_left, real_inner_smul_left]
  simp only [derivCLM, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  rw [show (inner ℝ (oneL2 P) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
        = integralL2 P (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hg]
  ring

/-- **Headline.** For a real treatment with a law of `(L, A)` that has a density
with respect to `ν ⊗ λ`, marginal densities `ϖ` and `p` OF THE SAME LAW,
Kennedy et al.'s positivity `π(a | l) ≥ π_min > 0` on the treatment support, a
bounded marginal treatment density `ϖ`, an `L²` outcome and its regression, the
stochastic dose-response candidate (centring constant `2ψ`) is the efficient
influence function of `dψ = ⟪hRepr, ·⟫` on the full nonparametric tangent space.
(Domination of the product of the marginals by the joint law is derived,
`DoseLaw.dom`.) -/
theorem stochastic_dose_isEIF (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

#print axioms enorm_integral_rpow_two_le
#print axioms memLp_integral_right
#print axioms weight_mul_density
#print axioms weight_eq_div_propensity
#print axioms propensity_lower_bound_iff
#print axioms dom_of_propensity_lower_bound
#print axioms DoseLaw.dom
#print axioms DoseLaw.propensity_ge
#print axioms DoseLaw.ae_density_pos
#print axioms DoseLaw.prodMarg_le
#print axioms DoseLaw.reg_memLp_prodMarg
#print axioms DoseLaw.TL_integral
#print axioms DoseLaw.TA_integral
#print axioms DoseLaw.prodMarg_integral
#print axioms DoseLaw.TL_memLp
#print axioms DoseLaw.TA_memLp
#print axioms DoseLaw.weighted_residual
#print axioms DoseLaw.integral_weightAt_mul
#print axioms DoseLaw.integral_weightAt_eq_one
#print axioms DoseLaw.target_eq_weighted
#print axioms DoseLaw.target_eq_ipw
#print axioms DoseLaw.hRepr_integral
#print axioms DoseLaw.centring_constant_unique
#print axioms DoseLaw.representation
#print axioms DoseLaw.candidate_memLp_and_mean_zero
#print axioms DoseLaw.target_version_free
#print axioms DoseLaw.TL_version_free
#print axioms DoseLaw.TA_version_free
#print axioms DoseLaw.candidateRaw_ae_eq_single_fraction
#print axioms candidate_coe
#print axioms stochastic_dose_isEIF

end

end AutoEIF.StochasticDoseResponse

/-!
# Witness, audit mutations, and counterexamples for the Kennedy-aligned `DoseLaw`

WHY THIS SECTION EXISTS. A theorem whose hypotheses nothing satisfies compiles,
prints a clean axiom list, and says nothing. `DoseLaw` is an interacting premise
set -- a joint density of `(L, A)`, the two marginal densities OF THE SAME LAW,
Kennedy et al.'s positivity on the treatment support, a bounded marginal treatment
density, an `L²` outcome and a regression identity -- and that they can hold at
once, non-degenerately, is a claim. This section proves it for the very `DoseLaw`
the headline theorem quantifies over (the prelude above is included verbatim, not
restated).

## The witness law (`§W`)

`O = ((L, A), V)`: `L ∈ Bool` with `P(L = true) = 1/3`; given `L = l`, `A` has
density `π(a | l) = 1 + s_l (a − 1/2)` on the COMPACT support `[0, 1]` (zero
elsewhere), slopes `s_true = 1`, `s_false = −1`:

    π(a | true) = 1/2 + a,   π(a | false) = 3/2 − a   (both in [1/2, 3/2] on [0, 1]),
    ϖ(a) = 7/6 − a/3 on [0, 1]   (continuous there, nonconstant, in [5/6, 7/6]).

So Kennedy et al.'s Assumption 2 holds with `π_min = 1/2` and `ϖ ≤ K = 3/2`
(`witness_kennedy`). `V` is an independent fair sign; `Y = m(A, L) + sgn V` with
`m(a, l) = 1{a > 1/2} + 1{l}`. The dominating measure of `L` is COUNTING measure
(the derivation's `counting` modality), so `p(true) = 1/3`, `p(false) = 2/3`.
Non-degeneracy, all kernel-checked: `A` and `L` are dependent (`AW_LW_dependent`),
`ϖ/π` is not a.s. constant (`weightW_not_ae_const`), `T_L(L)` and `T_A(A)` are each
non-degenerate and `T_L(L) ≠ T_A(A)` with positive probability (`TLW_not_ae_const`,
`TAW_not_ae_const`, `TLW_ne_TAW`), `ψ > 0` (`targetW_pos`), the conditioning
σ-algebra is strictly intermediate (`mObs_strictly_intermediate`) and the
candidate is not a.s. zero (`candidateW_not_ae_zero`).

## The audit mutations (`§M`, generic; `§MW`, at the witness)

Each mutant is characterised at an ARBITRARY law satisfying `DoseLaw`, and is
then shown wrong at the witness: the frozen-`ϖ` mutant (drops `T_A`, constant
`ψ`; it IS centred, so only representation catches it), the two deleted-block
mutants (constant `2ψ`; mean `−ψ`), the `−ψ` mutant (mean `ψ`), the doubled-`T_L`
mutant (`2 T_L` in place of `T_L + T_A`; centred, caught by `T_L ≠ T_A`), and every
wrong bounded weight (`weight_pinned`, `dropped_weight_fails`).

## What the premise set admits and excludes (`§S`, `§D`, `§X`)

* `support_volume_le`, `not_full_support` (generic): positivity confines the
  treatment to a set of Lebesgue measure `≤ 1/π_min`; no law whose treatment has
  full-line support satisfies `DoseLaw`.
* `toDomDoseLaw`, `cauchy_domDoseLaw`, `cauchy_not_doseLaw`: every law satisfying
  `DoseLaw` satisfies the domination premise set `DomDoseLaw`, and a
  Cauchy location mixture satisfies `DomDoseLaw` but not `DoseLaw` -- the
  Kennedy-aligned premise set is STRICTLY stronger
  (`kennedy_strictly_stronger_than_dom`).
* `WeakDoseLaw` is `DoseLaw` WITHOUT `varpi_bdd` (Kennedy et al.'s positivity
  kept), plus everywhere-finite cross sections and `T_L(L), T_A(A) ∈ L²`;
  `weak_hypotheses_insufficient` exhibits a law satisfying all of it at which the
  candidate is NOT in `L²`, and `weak_X_violates_varpi_bdd` records that its `ϖ`
  is unbounded: positivity alone is insufficient, which is why `varpi_bdd` is a
  field.
-/

namespace AutoEIF.StochasticDoseResponseWitness

open MeasureTheory ProbabilityTheory
open AutoEIF.StochasticDoseResponse
open scoped ENNReal

noncomputable section

/-! ## §M Generic: the audit mutations, characterised at an arbitrary law -/

section GenericMutation

/-- **A generic refutation.** If a mutant `φ'` differs from the representer `K`
by `g + k` with `g ∈ L²`, `E[g] = c` and `g` NOT a.s. equal to `c`, then `φ'` does
not represent `K` on mean-zero scores: the score `s = g − c` gives
`∫ (K − φ') s = ∫ (g − c)² > 0`. -/
theorem mutant_fails {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {φ K g : Ω → ℝ} {c k : ℝ} (hφ : MemLp φ 2 P) (hK : MemLp K 2 P) (hg : MemLp g 2 P)
    (hgc : ∫ ω, g ω ∂P = c) (hdiff : ∀ ω, K ω - φ ω = g ω + k)
    (hne : ¬ g =ᵐ[P] fun _ => c) :
    ¬ ∀ s : Ω → ℝ, MemLp s 2 P → ∫ ω, s ω ∂P = 0 →
      ∫ ω, φ ω * s ω ∂P = ∫ ω, K ω * s ω ∂P := by
  intro hrep
  have hs2 : MemLp (fun ω => g ω - c) 2 P := hg.sub (memLp_const c)
  have hs0 : ∫ ω, (g ω - c) ∂P = 0 := by
    rw [integral_sub (hg.integrable (by norm_num)) (integrable_const c), hgc]
    simp
  have i1 : Integrable (fun ω => φ ω * (g ω - c)) P := hφ.integrable_mul hs2
  have i2 : Integrable (fun ω => K ω * (g ω - c)) P := hK.integrable_mul hs2
  have isq : Integrable (fun ω => (g ω - c) ^ 2) P := hs2.integrable_sq
  have is : Integrable (fun ω => g ω - c) P := hs2.integrable (by norm_num)
  have hpt : ∀ ω, K ω * (g ω - c) - φ ω * (g ω - c)
      = (g ω - c) ^ 2 + (c + k) * (g ω - c) := by
    intro ω
    rw [← sub_mul, hdiff ω]
    ring
  have e : ∫ ω, (K ω * (g ω - c) - φ ω * (g ω - c)) ∂P
      = ∫ ω, ((g ω - c) ^ 2 + (c + k) * (g ω - c)) ∂P :=
    integral_congr_ae (Filter.Eventually.of_forall hpt)
  rw [integral_sub i2 i1, integral_add isq (is.const_mul (c + k)), integral_const_mul, hs0,
    mul_zero, add_zero, hrep _ hs2 hs0, sub_self] at e
  have hz := (integral_eq_zero_iff_of_nonneg (fun ω => sq_nonneg (g ω - c)) isq).1 e.symm
  apply hne
  filter_upwards [hz] with ω hω
  have h0 : g ω - c = 0 := pow_eq_zero_iff two_ne_zero |>.1 hω
  linarith

end GenericMutation

section MutantDefs

variable {Ω : Type*} {ι : Type*} [MeasurableSpace ι]

/-- **Frozen-`ϖ` mutant**: what a derivation that treats the intervention density
as FIXED and known returns (with `ϖ` evaluated at the true marginal): one
marginal block (`T_L`, from the perturbation of `p`) and the constant `ψ`. -/
noncomputable def frozenRaw (ν : Measure ι) (fA : ℝ → ℝ) (fL : ι → ℝ) (fAL m : ℝ → ι → ℝ)
    (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + TL fA m (L ω)
    - target ν fA fL m

/-- **Deleted-`T_A`-block mutant** (constant `2ψ` kept). -/
noncomputable def dropTARaw (ν : Measure ι) (fA : ℝ → ℝ) (fL : ι → ℝ) (fAL m : ℝ → ι → ℝ)
    (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + TL fA m (L ω)
    - 2 * target ν fA fL m

/-- **Deleted-`T_L`-block mutant** (constant `2ψ` kept). -/
noncomputable def dropTLRaw (ν : Measure ι) (fA : ℝ → ℝ) (fL : ι → ℝ) (fAL m : ℝ → ι → ℝ)
    (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + TA ν fL m (A ω)
    - 2 * target ν fA fL m

/-- **Doubled-`T_L` (swapped-block) mutant**: `T_L` counted twice in place of
`T_L + T_A`. -/
noncomputable def swapRaw (ν : Measure ι) (fA : ℝ → ℝ) (fL : ι → ℝ) (fAL m : ℝ → ι → ℝ)
    (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + 2 * TL fA m (L ω)
    - 2 * target ν fA fL m

end MutantDefs

section MutantFacts

variable {Ω : Type*} {mSub m₀ : MeasurableSpace Ω} {ι : Type*} [MeasurableSpace ι]
  {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {ν : Measure ι} [SFinite ν]
  {A : Ω → ℝ} {L : Ω → ι} {Y : Ω → ℝ} {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL m : ℝ → ι → ℝ}

/-- The frozen-`ϖ` mutant IS centred: centring alone cannot catch it. -/
theorem frozen_mean_zero (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∫ ω, frozenRaw ν fA fL fAL m A L Y ω ∂P = 0 := by
  have i1 := h.weighted_residual.1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := h.TL_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i12 : Integrable (fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω)
      + TL fA m (L ω)) P := i1.add i2
  show ∫ ω, (weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + TL fA m (L ω)
    - target ν fA fL m) ∂P = 0
  rw [integral_sub i12 (integrable_const _), integral_add i1 i2, h.weighted_residual.2,
    h.TL_integral, integral_const, probReal_univ, smul_eq_mul, one_mul]
  ring

/-- **The frozen-`ϖ` mutant fails representation** wherever `T_A(A)` is not a.s.
constant: `K − φ_frozen = T_A(A) + ψ`. -/
theorem frozen_fails (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (hTA : ¬ (fun ω => TA ν fL m (A ω)) =ᵐ[P] fun _ => target ν fA fL m) :
    ¬ ∀ s : Ω → ℝ, MemLp s 2 P → ∫ ω, s ω ∂P = 0 →
      ∫ ω, frozenRaw ν fA fL fAL m A L Y ω * s ω ∂P
        = ∫ ω, hRepr ν fA fL fAL m A L Y ω * s ω ∂P := by
  have hφ : MemLp (frozenRaw ν fA fL fAL m A L Y) 2 P :=
    (h.weighted_residual.1.add h.TL_memLp).sub (memLp_const _)
  exact mutant_fails (k := target ν fA fL m) hφ h.hRepr_memLp h.TA_memLp h.TA_integral
    (fun ω => by simp only [hRepr, frozenRaw]; ring) hTA

/-- The deleted-`T_A` mutant has mean `−ψ`. -/
theorem dropTA_integral (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∫ ω, dropTARaw ν fA fL fAL m A L Y ω ∂P = - target ν fA fL m := by
  have i1 := h.weighted_residual.1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := h.TL_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i12 : Integrable (fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω)
      + TL fA m (L ω)) P := i1.add i2
  show ∫ ω, (weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + TL fA m (L ω)
    - 2 * target ν fA fL m) ∂P = _
  rw [integral_sub i12 (integrable_const _), integral_add i1 i2, h.weighted_residual.2,
    h.TL_integral, integral_const, probReal_univ, smul_eq_mul, one_mul]
  ring

/-- The deleted-`T_A` mutant fails representation wherever `T_A(A)` is not a.s.
constant. -/
theorem dropTA_fails (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (hTA : ¬ (fun ω => TA ν fL m (A ω)) =ᵐ[P] fun _ => target ν fA fL m) :
    ¬ ∀ s : Ω → ℝ, MemLp s 2 P → ∫ ω, s ω ∂P = 0 →
      ∫ ω, dropTARaw ν fA fL fAL m A L Y ω * s ω ∂P
        = ∫ ω, hRepr ν fA fL fAL m A L Y ω * s ω ∂P := by
  have hφ : MemLp (dropTARaw ν fA fL fAL m A L Y) 2 P :=
    (h.weighted_residual.1.add h.TL_memLp).sub (memLp_const _)
  exact mutant_fails (k := 2 * target ν fA fL m) hφ h.hRepr_memLp h.TA_memLp h.TA_integral
    (fun ω => by simp only [hRepr, dropTARaw]; ring) hTA

/-- The deleted-`T_L` mutant has mean `−ψ`. -/
theorem dropTL_integral (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∫ ω, dropTLRaw ν fA fL fAL m A L Y ω ∂P = - target ν fA fL m := by
  have i1 := h.weighted_residual.1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i3 := h.TA_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i13 : Integrable (fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω)
      + TA ν fL m (A ω)) P := i1.add i3
  show ∫ ω, (weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + TA ν fL m (A ω)
    - 2 * target ν fA fL m) ∂P = _
  rw [integral_sub i13 (integrable_const _), integral_add i1 i3, h.weighted_residual.2,
    h.TA_integral, integral_const, probReal_univ, smul_eq_mul, one_mul]
  ring

/-- The deleted-`T_L` mutant fails representation wherever `T_L(L)` is not a.s.
constant. -/
theorem dropTL_fails (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (hTL : ¬ (fun ω => TL fA m (L ω)) =ᵐ[P] fun _ => target ν fA fL m) :
    ¬ ∀ s : Ω → ℝ, MemLp s 2 P → ∫ ω, s ω ∂P = 0 →
      ∫ ω, dropTLRaw ν fA fL fAL m A L Y ω * s ω ∂P
        = ∫ ω, hRepr ν fA fL fAL m A L Y ω * s ω ∂P := by
  have hφ : MemLp (dropTLRaw ν fA fL fAL m A L Y) 2 P :=
    (h.weighted_residual.1.add h.TA_memLp).sub (memLp_const _)
  exact mutant_fails (k := 2 * target ν fA fL m) hφ h.hRepr_memLp h.TL_memLp h.TL_integral
    (fun ω => by simp only [hRepr, dropTLRaw]; ring) hTL

/-- The doubled-`T_L` mutant IS centred. -/
theorem swap_mean_zero (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∫ ω, swapRaw ν fA fL fAL m A L Y ω ∂P = 0 := by
  have i1 := h.weighted_residual.1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := (h.TL_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)).const_mul 2
  have i12 : Integrable (fun ω => weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω)
      + 2 * TL fA m (L ω)) P := i1.add i2
  show ∫ ω, (weightAt fA fL fAL A L ω * (Y ω - regAt m A L ω) + 2 * TL fA m (L ω)
    - 2 * target ν fA fL m) ∂P = 0
  rw [integral_sub i12 (integrable_const _), integral_add i1 i2, h.weighted_residual.2,
    integral_const_mul (2 : ℝ) (fun ω => TL fA m (L ω)), h.TL_integral, integral_const,
    probReal_univ, smul_eq_mul, one_mul]
  ring

/-- **The doubled-`T_L` mutant fails representation** wherever `T_L(L)` and
`T_A(A)` are not a.s. equal: `K − φ_swap = (T_A(A) − T_L(L)) + 2ψ`. A witness with
`T_L = T_A` would let this wrong two-term structure pass. -/
theorem swap_fails (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (hne : ¬ (fun ω => TL fA m (L ω)) =ᵐ[P] fun ω => TA ν fL m (A ω)) :
    ¬ ∀ s : Ω → ℝ, MemLp s 2 P → ∫ ω, s ω ∂P = 0 →
      ∫ ω, swapRaw ν fA fL fAL m A L Y ω * s ω ∂P
        = ∫ ω, hRepr ν fA fL fAL m A L Y ω * s ω ∂P := by
  have hφ : MemLp (swapRaw ν fA fL fAL m A L Y) 2 P :=
    (h.weighted_residual.1.add (h.TL_memLp.const_mul 2)).sub (memLp_const _)
  have hg : MemLp (fun ω => TA ν fL m (A ω) - TL fA m (L ω)) 2 P := h.TA_memLp.sub h.TL_memLp
  have hgc : ∫ ω, (TA ν fL m (A ω) - TL fA m (L ω)) ∂P = 0 := by
    rw [integral_sub (h.TA_memLp.integrable (by norm_num)) (h.TL_memLp.integrable (by norm_num)),
      h.TA_integral, h.TL_integral, sub_self]
  refine mutant_fails (k := 2 * target ν fA fL m) hφ h.hRepr_memLp hg hgc
    (fun ω => by simp only [hRepr, swapRaw]; ring) ?_
  intro hz
  apply hne
  filter_upwards [hz] with ω hω
  linarith

/-- The `−ψ` mutant (centring constant `ψ` instead of `2ψ`) has mean `ψ`. -/
theorem halfConst_integral (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∫ ω, candidateRaw ν fA fL fAL m A L Y (target ν fA fL m) ω ∂P = target ν fA fL m := by
  rw [h.candidateRaw_integral]
  ring

end MutantFacts

section IndepFacts

variable {Ω : Type*} {mSub m₀ : MeasurableSpace Ω} {ι : Type*} [MeasurableSpace ι]
  {P : Measure[m₀] Ω} {ν : Measure ι}
  {A : Ω → ℝ} {L : Ω → ι} {Y : Ω → ℝ} {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL m : ℝ → ι → ℝ}

/-- **If the joint law of `(L, A)` were the product of its marginals**, re-weighting
by `W` would change no expectation (`integral_weightAt_mul`); with the test
function `W` itself this gives `E[W²] = E[W]`. Proved at an ARBITRARY law (the
measure stays abstract, so no concrete measure is ever unfolded). -/
theorem weight_sq_of_indep (h : DoseLaw mSub P ν A L Y fA fL fAL m)
    (hind : P.map (fun ω => (L ω, A ω)) = (P.map L).prod (P.map A)) :
    ∫ ω, weightAt fA fL fAL A L ω * weightAt fA fL fAL A L ω ∂P
      = ∫ ω, weightAt fA fL fAL A L ω ∂P := by
  have hg : Measurable (fun p : ι × ℝ => weight fA fL fAL p.2 p.1) :=
    (measurable_weight h.fA_meas h.fL_meas h.fAL_meas).comp measurable_swap
  have e1 := h.integral_weightAt_mul (fun p : ι × ℝ => weight fA fL fAL p.2 p.1) hg
  have e2 : ∫ p, weight fA fL fAL p.2 p.1 ∂((P.map L).prod (P.map A))
      = ∫ ω, weightAt fA fL fAL A L ω ∂P := by
    rw [← hind]
    exact integral_map h.pair_meas.aemeasurable hg.aestronglyMeasurable
  exact e1.trans e2

end IndepFacts

/-! ## §S Generic: what positivity forces on the treatment support -/

section SupportFacts

variable {Ω : Type*} {mSub m₀ : MeasurableSpace Ω} {ι : Type*} [MeasurableSpace ι]
  {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {ν : Measure ι}
  {A : Ω → ℝ} {L : Ω → ι} {Y : Ω → ℝ} {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL m : ℝ → ι → ℝ}

/-- **Kennedy et al.'s positivity confines the treatment to a set of finite
Lebesgue measure**: at every law satisfying `DoseLaw`, `π_min · λ{ϖ > 0} ≤ 1`.
Integrating `π_min p(l) 1{ϖ(a) > 0} ≤ f_A_L(a, l)` against `ν ⊗ λ` gives
`π_min · (∫ p dν) · λ{ϖ > 0} ≤ P(ι × ℝ) = 1`. -/
theorem support_volume_le (h : DoseLaw mSub P ν A L Y fA fL fAL m) :
    ∃ πmin : ℝ, 0 < πmin ∧ ENNReal.ofReal πmin * volume {a : ℝ | 0 < fA a} ≤ 1 := by
  obtain ⟨c, hc, hpos⟩ := h.pos
  refine ⟨c, hc, ?_⟩
  have hS : MeasurableSet {a : ℝ | 0 < fA a} := measurableSet_lt measurable_const h.fA_meas
  have hL1 : ∫⁻ l, ENNReal.ofReal (fL l) ∂ν = 1 := by
    have e1 : (P.map L) Set.univ = 1 := by
      haveI := Measure.isProbabilityMeasure_map (μ := P) h.L_meas₀.aemeasurable
      exact measure_univ
    rw [h.lawL, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at e1
    exact e1
  have hLA1 : ∫⁻ p, ENNReal.ofReal (fAL p.2 p.1) ∂(ν.prod volume) = 1 := by
    have e1 : (P.map (fun ω => (L ω, A ω))) Set.univ = 1 := by
      haveI := Measure.isProbabilityMeasure_map (μ := P) h.pair_meas.aemeasurable
      exact measure_univ
    rw [h.law, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at e1
    exact e1
  have hfirst : ∫⁻ l, ENNReal.ofReal (c * fL l) ∂ν = ENNReal.ofReal c := by
    have e : ∀ l, ENNReal.ofReal (c * fL l) = ENNReal.ofReal c * ENNReal.ofReal (fL l) :=
      fun l => ENNReal.ofReal_mul hc.le
    rw [lintegral_congr e, lintegral_const_mul _ h.fL_dens_meas, hL1, mul_one]
  have hsecond : ∫⁻ a, {a : ℝ | 0 < fA a}.indicator (fun _ => (1 : ℝ≥0∞)) a
      = volume {a : ℝ | 0 < fA a} := by
    rw [lintegral_indicator_const hS, one_mul]
  have hfm : Measurable (fun l => ENNReal.ofReal (c * fL l)) :=
    ENNReal.measurable_ofReal.comp (measurable_const.mul h.fL_meas)
  have hgm : Measurable ({a : ℝ | 0 < fA a}.indicator (fun _ => (1 : ℝ≥0∞))) :=
    measurable_const.indicator hS
  have hpt : ∀ p : ι × ℝ, ENNReal.ofReal (c * fL p.1)
      * {a : ℝ | 0 < fA a}.indicator (fun _ => (1 : ℝ≥0∞)) p.2
      ≤ ENNReal.ofReal (fAL p.2 p.1) := by
    intro p
    by_cases hp : p.2 ∈ {a : ℝ | 0 < fA a}
    · rw [Set.indicator_of_mem hp, mul_one]
      exact ENNReal.ofReal_le_ofReal (hpos p.2 p.1 hp)
    · rw [Set.indicator_of_notMem hp, mul_zero]
      exact zero_le _
  calc ENNReal.ofReal c * volume {a : ℝ | 0 < fA a}
      = (∫⁻ l, ENNReal.ofReal (c * fL l) ∂ν)
          * ∫⁻ a, {a : ℝ | 0 < fA a}.indicator (fun _ => (1 : ℝ≥0∞)) a := by
        rw [hfirst, hsecond]
    _ = ∫⁻ p, ENNReal.ofReal (c * fL p.1)
          * {a : ℝ | 0 < fA a}.indicator (fun _ => (1 : ℝ≥0∞)) p.2 ∂(ν.prod volume) :=
        (lintegral_prod_mul hfm.aemeasurable hgm.aemeasurable).symm
    _ ≤ ∫⁻ p, ENNReal.ofReal (fAL p.2 p.1) ∂(ν.prod volume) := lintegral_mono hpt
    _ = 1 := hLA1

/-- **No law whose treatment has full-line support satisfies `DoseLaw`**: on a
set of infinite Lebesgue measure, positivity and `∫ π(· | l) = 1` are
incompatible. Cauchy, Student and Gaussian location mixtures are all excluded. -/
theorem not_full_support (h : DoseLaw mSub P ν A L Y fA fL fAL m) : ¬ ∀ a, 0 < fA a := by
  intro hall
  obtain ⟨c, hc, hle⟩ := support_volume_le h
  have hS : {a : ℝ | 0 < fA a} = Set.univ := Set.eq_univ_of_forall hall
  rw [hS, Real.volume_univ, ENNReal.mul_top (ENNReal.ofReal_pos.2 hc).ne'] at hle
  exact absurd hle (by simp)

end SupportFacts

/-! ## §W The witness law -/

/-! ### The noise -/

/-- The uniform law on `Bool`: the law of the noise sign `V`. -/
def unif2 : Measure Bool := (2 : ℝ≥0∞)⁻¹ • Measure.count

instance unif2_isProb : IsProbabilityMeasure unif2 := by
  constructor
  have h : Measure.count (Set.univ : Set Bool) = 2 := by
    rw [Measure.count_univ]; simp
  rw [unif2, Measure.smul_apply, smul_eq_mul, h]
  rw [ENNReal.inv_mul_cancel] <;> norm_num

theorem unif2_real_singleton (b : Bool) : unif2.real {b} = 1 / 2 := by
  rw [measureReal_def, unif2, Measure.smul_apply, smul_eq_mul,
    Measure.count_singleton, mul_one]
  norm_num

/-- `±1` from a Boolean coordinate. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

theorem abs_sgn (b : Bool) : |sgn b| = 1 := by
  cases b <;> norm_num [sgn]

theorem sgn_mul_self (b : Bool) : sgn b * sgn b = 1 := by
  cases b <;> norm_num [sgn]

theorem measurable_sgn : Measurable sgn := Measurable.of_discrete

theorem integral_sgn : ∫ b, sgn b ∂unif2 = 0 := by
  rw [integral_fintype Integrable.of_finite]
  simp [unif2_real_singleton, sgn]

/-! ### Laws on `Bool × ℝ` with a density with respect to `count ⊗ λ` -/

/-- The law with density `F(a, l)` with respect to `count ⊗ λ`. -/
def jointLaw (F : ℝ → Bool → ℝ) : Measure (Bool × ℝ) :=
  (Measure.count.prod volume).withDensity (fun p => ENNReal.ofReal (F p.2 p.1))

/-- Its treatment marginal has density `F(a, true) + F(a, false)`. -/
theorem jointLaw_map_snd (F : ℝ → Bool → ℝ) (hF : Measurable (Function.uncurry F))
    (hF0 : ∀ a l, 0 ≤ F a l) :
    (jointLaw F).map Prod.snd
      = volume.withDensity (fun a => ENNReal.ofReal (F a true + F a false)) := by
  have hd : Measurable (fun p : Bool × ℝ => ENNReal.ofReal (F p.2 p.1)) :=
    ENNReal.measurable_ofReal.comp (hF.comp measurable_swap)
  have hm1 : Measurable (fun a => ENNReal.ofReal (F a true)) :=
    ENNReal.measurable_ofReal.comp (hF.comp (measurable_id.prodMk measurable_const))
  ext B hB
  rw [Measure.map_apply measurable_snd hB, jointLaw, withDensity_apply _ (measurable_snd hB),
    withDensity_apply _ hB]
  have e : (Prod.snd ⁻¹' B : Set (Bool × ℝ)) = (Set.univ : Set Bool) ×ˢ B := by
    ext p; simp
  rw [e, setLIntegral_prod _ hd.aemeasurable, Measure.restrict_univ, lintegral_count,
    tsum_fintype, Fintype.sum_bool]
  dsimp only
  rw [← lintegral_add_left hm1]
  refine lintegral_congr (fun a => ?_)
  rw [ENNReal.ofReal_add (hF0 a true) (hF0 a false)]

/-- Its covariate marginal has density `p(l)` w.r.t. counting measure, when
`∫ F(a, l) da = p(l)`. -/
theorem jointLaw_map_fst (F : ℝ → Bool → ℝ) (hF : Measurable (Function.uncurry F))
    (p : Bool → ℝ) (hint : ∀ l, ∫⁻ a, ENNReal.ofReal (F a l) = ENNReal.ofReal (p l)) :
    (jointLaw F).map Prod.fst = Measure.count.withDensity (fun l => ENNReal.ofReal (p l)) := by
  have hd : Measurable (fun q : Bool × ℝ => ENNReal.ofReal (F q.2 q.1)) :=
    ENNReal.measurable_ofReal.comp (hF.comp measurable_swap)
  ext S hS
  rw [Measure.map_apply measurable_fst hS, jointLaw, withDensity_apply _ (measurable_fst hS),
    withDensity_apply _ hS]
  have e : (Prod.fst ⁻¹' S : Set (Bool × ℝ)) = S ×ˢ (Set.univ : Set ℝ) := by
    ext q; simp
  rw [e, setLIntegral_prod _ hd.aemeasurable, Measure.restrict_univ]
  dsimp only
  exact lintegral_congr (fun l => hint l)

/-! ### The densities: a compact treatment support `[0, 1]` -/

/-- `P(L = l)`: the covariate density with respect to counting measure. -/
def pL (l : Bool) : ℝ := if l then 1 / 3 else 2 / 3

theorem pL_true : pL true = 1 / 3 := rfl

theorem pL_false : pL false = 2 / 3 := rfl

theorem pL_pos (l : Bool) : 0 < pL l := by
  cases l <;> norm_num [pL]

/-- The indicator of the treatment support `[0, 1]`. -/
def suppW (a : ℝ) : ℝ := (Set.Icc (0 : ℝ) 1).indicator (fun _ => (1 : ℝ)) a

theorem suppW_of_mem {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1) : suppW a = 1 :=
  Set.indicator_of_mem ha _

theorem suppW_of_notMem {a : ℝ} (ha : a ∉ Set.Icc (0 : ℝ) 1) : suppW a = 0 :=
  Set.indicator_of_notMem ha _

theorem measurable_suppW : Measurable suppW :=
  measurable_const.indicator measurableSet_Icc

/-- The slope of `π(· | l)` on the support: `+1` given `L = true`, `−1` given
`L = false`. -/
def slopeW (l : Bool) : ℝ := if l then 1 else -1

theorem slopeW_true : slopeW true = 1 := rfl

theorem slopeW_false : slopeW false = -1 := rfl

/-- **The conditional treatment density** `π(a | l) = 1 + s_l (a − 1/2)` on the
compact support `[0, 1]`, zero elsewhere: `1/2 + a` given `L = true`, `3/2 − a`
given `L = false`. -/
def piW (a : ℝ) (l : Bool) : ℝ := suppW a * (1 + slopeW l * (a - 1 / 2))

theorem piW_of_mem {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1) (l : Bool) :
    piW a l = 1 + slopeW l * (a - 1 / 2) := by
  rw [piW, suppW_of_mem ha, one_mul]

theorem piW_of_notMem {a : ℝ} (ha : a ∉ Set.Icc (0 : ℝ) 1) (l : Bool) : piW a l = 0 := by
  rw [piW, suppW_of_notMem ha, zero_mul]

/-- On the support, `π(a | l) ≥ 1/2`: Kennedy et al.'s `π_min`. -/
theorem piW_ge {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1) (l : Bool) : 1 / 2 ≤ piW a l := by
  rw [piW_of_mem ha l]
  obtain ⟨h0, h1⟩ := ha
  cases l
  · rw [slopeW_false]; linarith
  · rw [slopeW_true]; linarith

/-- Everywhere, `π(a | l) ≤ 3/2`. -/
theorem piW_le (a : ℝ) (l : Bool) : piW a l ≤ 3 / 2 := by
  by_cases ha : a ∈ Set.Icc (0 : ℝ) 1
  · rw [piW_of_mem ha l]
    obtain ⟨h0, h1⟩ := ha
    cases l
    · rw [slopeW_false]; linarith
    · rw [slopeW_true]; linarith
  · rw [piW_of_notMem ha l]; norm_num

theorem piW_nonneg (a : ℝ) (l : Bool) : 0 ≤ piW a l := by
  by_cases ha : a ∈ Set.Icc (0 : ℝ) 1
  · linarith [piW_ge ha l]
  · rw [piW_of_notMem ha l]

theorem piW_meas : Measurable (Function.uncurry piW) :=
  (measurable_suppW.comp measurable_fst).mul (measurable_const.add
    (((Measurable.of_discrete : Measurable slopeW).comp measurable_snd).mul
      (measurable_fst.sub measurable_const)))

/-- The joint density `f_A_L(a, l) = p(l) π(a | l)` w.r.t. `count ⊗ λ`. -/
def fALW (a : ℝ) (l : Bool) : ℝ := pL l * piW a l

/-- The marginal treatment density `ϖ(a) = Σ_l f_A_L(a, l)`. -/
def fAW (a : ℝ) : ℝ := fALW a true + fALW a false

/-- On the support, `ϖ(a) = 7/6 − a/3`: continuous there, and nonconstant. -/
theorem fAW_of_mem {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1) : fAW a = 7 / 6 - a / 3 := by
  simp only [fAW, fALW, piW_of_mem ha, pL_true, pL_false, slopeW_true, slopeW_false]
  ring

theorem fAW_of_notMem {a : ℝ} (ha : a ∉ Set.Icc (0 : ℝ) 1) : fAW a = 0 := by
  simp only [fAW, fALW, piW_of_notMem ha, mul_zero, add_zero]

theorem fALW_nonneg (a : ℝ) (l : Bool) : 0 ≤ fALW a l :=
  mul_nonneg (pL_pos l).le (piW_nonneg a l)

theorem fAW_nonneg (a : ℝ) : 0 ≤ fAW a :=
  add_nonneg (fALW_nonneg a true) (fALW_nonneg a false)

theorem fALW_meas : Measurable (Function.uncurry fALW) :=
  ((Measurable.of_discrete : Measurable pL).comp measurable_snd).mul piW_meas

theorem fAW_meas : Measurable fAW :=
  (fALW_meas.comp (measurable_id.prodMk measurable_const)).add
    (fALW_meas.comp (measurable_id.prodMk measurable_const))

/-- **The treatment support is exactly the compact `[0, 1]`.** -/
theorem fAW_pos_iff (a : ℝ) : 0 < fAW a ↔ a ∈ Set.Icc (0 : ℝ) 1 := by
  constructor
  · intro h
    by_contra hn
    rw [fAW_of_notMem hn] at h
    exact lt_irrefl 0 h
  · intro ha
    rw [fAW_of_mem ha]
    obtain ⟨-, h1⟩ := ha
    linarith

/-- **Kennedy et al.'s Assumption 2 at the witness**, `π_min = 1/2`, in the
joint-density form of `DoseLaw.pos`. -/
theorem posW : ∀ a l, 0 < fAW a → 1 / 2 * pL l ≤ fALW a l := by
  intro a l ha
  have hm := (fAW_pos_iff a).1 ha
  calc 1 / 2 * pL l = pL l * (1 / 2) := by ring
    _ ≤ pL l * piW a l := mul_le_mul_of_nonneg_left (piW_ge hm l) (pL_pos l).le

/-- **The marginal treatment density is bounded**, `ϖ ≤ K = 3/2`. -/
theorem fAW_le (a : ℝ) : fAW a ≤ 3 / 2 := by
  have h1 := piW_le a true
  have h2 := piW_le a false
  simp only [fAW, fALW, pL_true, pL_false]
  linarith

/-- `∫₀¹ (1 + s (x − 1/2)) dx = 1` for every slope `s`. -/
theorem integral_lin (s : ℝ) : ∫ x in (0 : ℝ)..1, (1 + s * (x - 1 / 2)) = 1 := by
  have e : (fun x : ℝ => 1 + s * (x - 1 / 2)) = fun x => (1 - s / 2) + s * x := by
    funext x; ring
  have c1 : Continuous (fun _ : ℝ => (1 - s / 2 : ℝ)) := continuous_const
  have c2 : Continuous (fun x : ℝ => s * x) := continuous_const.mul continuous_id
  rw [e, intervalIntegral.integral_add (c1.intervalIntegrable 0 1) (c2.intervalIntegrable 0 1),
    intervalIntegral.integral_const_mul, integral_id, intervalIntegral.integral_const,
    smul_eq_mul]
  ring

/-- `π(· | l)` is a probability density: `∫⁻ π(a | l) da = 1`. -/
theorem lintegral_piW (l : Bool) : ∫⁻ a, ENNReal.ofReal (piW a l) = 1 := by
  have hpt : ∀ a, ENNReal.ofReal (piW a l) = (Set.Icc (0 : ℝ) 1).indicator
      (fun x => ENNReal.ofReal (1 + slopeW l * (x - 1 / 2))) a := by
    intro a
    by_cases ha : a ∈ Set.Icc (0 : ℝ) 1
    · rw [Set.indicator_of_mem ha, piW_of_mem ha]
    · rw [Set.indicator_of_notMem ha, piW_of_notMem ha, ENNReal.ofReal_zero]
  have hcont : Continuous (fun x : ℝ => 1 + slopeW l * (x - 1 / 2)) :=
    continuous_const.add (continuous_const.mul (continuous_id.sub continuous_const))
  have hint : IntegrableOn (fun x : ℝ => 1 + slopeW l * (x - 1 / 2)) (Set.Icc (0 : ℝ) 1) :=
    hcont.integrableOn_Icc
  have hnn : 0 ≤ᵐ[volume.restrict (Set.Icc (0 : ℝ) 1)]
      fun x : ℝ => 1 + slopeW l * (x - 1 / 2) :=
    (ae_restrict_iff' measurableSet_Icc).2 (Filter.Eventually.of_forall fun x hx => by
      have h1 := piW_ge hx l
      rw [piW_of_mem hx] at h1
      show (0 : ℝ) ≤ 1 + slopeW l * (x - 1 / 2)
      linarith)
  rw [lintegral_congr hpt, lintegral_indicator measurableSet_Icc,
    ← ofReal_integral_eq_lintegral_ofReal hint hnn, integral_Icc_eq_integral_Ioc,
    ← intervalIntegral.integral_of_le zero_le_one, integral_lin, ENNReal.ofReal_one]

theorem lintegral_fALW (l : Bool) :
    ∫⁻ a, ENNReal.ofReal (fALW a l) = ENNReal.ofReal (pL l) := by
  have hc : Measurable (fun a => ENNReal.ofReal (piW a l)) :=
    ENNReal.measurable_ofReal.comp (piW_meas.comp (measurable_id.prodMk measurable_const))
  have e : ∀ a, ENNReal.ofReal (fALW a l) = ENNReal.ofReal (pL l) * ENNReal.ofReal (piW a l) :=
    fun a => ENNReal.ofReal_mul (pL_pos l).le
  rw [lintegral_congr e, lintegral_const_mul _ hc, lintegral_piW, mul_one]

/-! ### The joint law, the sample space, and the outcome -/

/-- The law of `(L, A)`: density `fALW(a, l)` with respect to `count ⊗ λ`. -/
def QW : Measure (Bool × ℝ) := jointLaw fALW

theorem QW_map_fst :
    QW.map Prod.fst = Measure.count.withDensity (fun l => ENNReal.ofReal (pL l)) :=
  jointLaw_map_fst fALW fALW_meas pL lintegral_fALW

theorem QW_map_snd : QW.map Prod.snd = volume.withDensity (fun a => ENNReal.ofReal (fAW a)) :=
  jointLaw_map_snd fALW fALW_meas fALW_nonneg

instance QW_isProb : IsProbabilityMeasure QW := by
  constructor
  have h1 : QW Set.univ = (QW.map Prod.fst) Set.univ := by
    rw [Measure.map_apply measurable_fst MeasurableSet.univ, Set.preimage_univ]
  rw [h1, QW_map_fst, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    lintegral_count, tsum_fintype, Fintype.sum_bool, pL_true, pL_false,
    ← ENNReal.ofReal_add (by norm_num : (0 : ℝ) ≤ 1 / 3) (by norm_num : (0 : ℝ) ≤ 2 / 3)]
  norm_num

/-- The sample space `((L, A), V)`. -/
abbrev ΩW := (Bool × ℝ) × Bool

/-- `(L, A) ~ QW`, independent of the fair sign `V ~ unif2`. -/
def PW : Measure ΩW := QW.prod unif2

instance PW_isProb : IsProbabilityMeasure PW := by
  unfold PW
  infer_instance

def LW (ω : ΩW) : Bool := ω.1.1

def AW (ω : ΩW) : ℝ := ω.1.2

/-- The ambient σ-algebra, named. -/
abbrev mFull : MeasurableSpace ΩW := inferInstance

/-- `σ(L, A)`. -/
abbrev mObs : MeasurableSpace ΩW :=
  MeasurableSpace.comap Prod.fst (inferInstance : MeasurableSpace (Bool × ℝ))

theorem mObs_le : mObs ≤ mFull := measurable_fst.comap_le

theorem measurable_fst_mObs : Measurable[mObs] (Prod.fst : ΩW → Bool × ℝ) :=
  measurable_iff_comap_le.mpr le_rfl

theorem AW_meas : Measurable[mObs] AW := measurable_snd.comp measurable_fst_mObs

theorem LW_meas : Measurable[mObs] LW := measurable_fst.comp measurable_fst_mObs

theorem AW_meas₀ : Measurable AW := measurable_snd.comp measurable_fst

theorem LW_meas₀ : Measurable LW := measurable_fst.comp measurable_fst

theorem PW_map_fst : PW.map Prod.fst = QW := by
  rw [PW, Measure.map_fst_prod, measure_univ, one_smul]

theorem PW_map_pair : PW.map (fun ω => (LW ω, AW ω)) = QW := by
  have hfun : (fun ω : ΩW => (LW ω, AW ω)) = Prod.fst := rfl
  rw [hfun, PW_map_fst]

theorem PW_map_L : PW.map LW = Measure.count.withDensity (fun l => ENNReal.ofReal (pL l)) := by
  have hfun : LW = Prod.fst ∘ (Prod.fst : ΩW → Bool × ℝ) := rfl
  rw [hfun, ← Measure.map_map measurable_fst measurable_fst, PW_map_fst, QW_map_fst]

theorem PW_map_A : PW.map AW = volume.withDensity (fun a => ENNReal.ofReal (fAW a)) := by
  have hfun : AW = Prod.snd ∘ (Prod.fst : ΩW → Bool × ℝ) := rfl
  rw [hfun, ← Measure.map_map measurable_snd measurable_fst, PW_map_fst, QW_map_snd]

/-- **The conditioning σ-algebra is strictly intermediate**: it sees the
treatment, not the sign. -/
theorem mObs_strictly_intermediate :
    MeasurableSet[mObs] {ω : ΩW | ω.1.2 ≤ 0}
      ∧ ¬ MeasurableSet[mObs] {ω : ΩW | ω.2 = true} := by
  constructor
  · exact ⟨{p : Bool × ℝ | p.2 ≤ 0}, measurableSet_le measurable_snd measurable_const, rfl⟩
  · rintro ⟨u, -, hu⟩
    have h1 : (((false, (0 : ℝ)), true) : ΩW) ∈ Prod.fst ⁻¹' u := by
      rw [hu]; simp
    have h2 : (((false, (0 : ℝ)), false) : ΩW) ∉ Prod.fst ⁻¹' u := by
      rw [hu]; simp
    exact h2 h1

/-- **The regression identity, generically**: under `Q ⊗ unif2`,
`E[G(L, A) + sgn V | σ(L, A)] = G(L, A)` for bounded measurable `G`. -/
theorem nuis_generic (Q : Measure (Bool × ℝ)) [IsProbabilityMeasure Q] (G : Bool × ℝ → ℝ)
    (hG : Measurable G) (C : ℝ) (hGb : ∀ p, |G p| ≤ C) :
    (Q.prod unif2)[fun ω : ΩW => G ω.1 + sgn ω.2 | mObs]
      =ᵐ[Q.prod unif2] fun ω => G ω.1 := by
  have hGm : Measurable[mObs] (fun ω : ΩW => G ω.1) := hG.comp measurable_fst_mObs
  have hint_G : Integrable (fun ω : ΩW => G ω.1) (Q.prod unif2) :=
    (MemLp.of_bound ((hG.comp measurable_fst).aestronglyMeasurable) C
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs]; exact hGb _)).integrable le_rfl
  have hint_s : Integrable (fun ω : ΩW => sgn ω.2) (Q.prod unif2) :=
    (MemLp.of_bound ((measurable_sgn.comp measurable_snd).aestronglyMeasurable) 1
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs]; exact (abs_sgn ω.2).le)).integrable le_rfl
  have hYint : Integrable (fun ω : ΩW => G ω.1 + sgn ω.2) (Q.prod unif2) := hint_G.add hint_s
  refine (ae_eq_condExp_of_forall_setIntegral_eq mObs_le hYint
    (fun s _ _ => hint_G.integrableOn) (fun s hs _ => ?_) hGm.aestronglyMeasurable).symm
  obtain ⟨B, hB, rfl⟩ := hs
  have hzero : ∫ x in Prod.fst ⁻¹' B, sgn x.2 ∂(Q.prod unif2) = 0 := by
    rw [← integral_indicator (measurable_fst hB)]
    have hind : (Prod.fst ⁻¹' B).indicator (fun x : ΩW => sgn x.2)
        = fun x : ΩW => B.indicator (fun _ => (1 : ℝ)) x.1 * sgn x.2 := by
      funext x
      by_cases hx : x.1 ∈ B
      · rw [Set.indicator_of_mem (show x ∈ Prod.fst ⁻¹' B from hx),
          Set.indicator_of_mem hx, one_mul]
      · rw [Set.indicator_of_notMem (show x ∉ Prod.fst ⁻¹' B from hx),
          Set.indicator_of_notMem hx, zero_mul]
    rw [hind]
    have e := integral_prod_mul (μ := Q) (ν := unif2) (B.indicator (fun _ => (1 : ℝ))) sgn
    rw [integral_sgn, mul_zero] at e
    exact e
  have hsplit : ∫ x in Prod.fst ⁻¹' B, (G x.1 + sgn x.2) ∂(Q.prod unif2)
      = ∫ x in Prod.fst ⁻¹' B, G x.1 ∂(Q.prod unif2)
        + ∫ x in Prod.fst ⁻¹' B, sgn x.2 ∂(Q.prod unif2) :=
    integral_add hint_G.integrableOn hint_s.integrableOn
  rw [hsplit, hzero, add_zero]

/-! ### The regression and the outcome -/

/-- `1{a > 1/2}`: splits the support `[0, 1]` into two halves of positive mass. -/
def sW (a : ℝ) : ℝ := if 1 / 2 < a then 1 else 0

def tW (l : Bool) : ℝ := if l then 1 else 0

theorem tW_true : tW true = 1 := rfl

theorem tW_false : tW false = 0 := rfl

/-- The regression `m(a, l) = 1{a > 1/2} + 1{l}`: it depends on BOTH coordinates. -/
def mW (a : ℝ) (l : Bool) : ℝ := sW a + tW l

theorem measurable_sW : Measurable sW :=
  Measurable.ite (measurableSet_lt measurable_const measurable_id) measurable_const
    measurable_const

theorem sW_nonneg (a : ℝ) : 0 ≤ sW a := by
  unfold sW; split_ifs <;> norm_num

theorem abs_sW_le (a : ℝ) : |sW a| ≤ 1 := by
  unfold sW; split_ifs <;> norm_num

theorem mW_meas : Measurable (Function.uncurry mW) :=
  (measurable_sW.comp measurable_fst).add
    ((Measurable.of_discrete : Measurable tW).comp measurable_snd)

theorem abs_mW_le (a : ℝ) (l : Bool) : |mW a l| ≤ 2 := by
  unfold mW sW tW
  cases l <;> split_ifs <;> norm_num

/-- The outcome `Y = m(A, L) + sgn V`: bounded, and NOT a function of `(L, A)`. -/
def YW (ω : ΩW) : ℝ := mW (AW ω) (LW ω) + sgn ω.2

theorem YW_meas : Measurable YW :=
  (mW_meas.comp (AW_meas₀.prodMk LW_meas₀)).add (measurable_sgn.comp measurable_snd)

theorem Y_L2_W : MemLp YW 2 PW :=
  MemLp.of_bound YW_meas.aestronglyMeasurable 3
    (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]
      have h1 := abs_mW_le (AW ω) (LW ω)
      have h2 := abs_sgn ω.2
      calc |YW ω| ≤ |mW (AW ω) (LW ω)| + |sgn ω.2| := abs_add_le _ _
        _ ≤ 3 := by rw [h2]; linarith)

theorem nuis_W : PW[YW | mObs] =ᵐ[PW] fun ω => mW (AW ω) (LW ω) :=
  nuis_generic QW (fun p => mW p.2 p.1) (mW_meas.comp measurable_swap) 2
    (fun p => abs_mW_le p.2 p.1)

/-! ### Every hypothesis -/

/-- **The premise set of the prelude is inhabited**: Kennedy et al.'s positivity
with `π_min = 1/2`, a marginal treatment density bounded by `K = 3/2`, counting
measure on the covariate, and a COMPACT treatment support `[0, 1]`. -/
theorem witness_doseLaw : DoseLaw mObs PW Measure.count AW LW YW fAW pL fALW mW where
  le := mObs_le
  A_meas := AW_meas
  L_meas := LW_meas
  fA_meas := fAW_meas
  fL_meas := Measurable.of_discrete
  fAL_meas := fALW_meas
  m_meas := mW_meas
  fA_nonneg := fAW_nonneg
  fL_nonneg := fun l => (pL_pos l).le
  fAL_nonneg := fALW_nonneg
  law := PW_map_pair
  lawA := PW_map_A
  lawL := PW_map_L
  pos := ⟨1 / 2, by norm_num, posW⟩
  varpi_bdd := ⟨3 / 2, fAW_le⟩
  Y_L2 := Y_L2_W
  nuis := nuis_W

/-- **Kennedy et al.'s conditions at the witness, explicitly.** The treatment
support `{ϖ > 0}` is the compact `[0, 1]`; positivity holds with `π_min = 1/2`;
`ϖ ≤ K = 3/2`; on the support `ϖ(a) = 7/6 − a/3` (continuous, nonconstant) and
`π(a | true) = 1/2 + a`, `π(a | false) = 3/2 − a` (two different conditional
laws: `A` depends on `L`). -/
theorem witness_kennedy :
    (∀ a, 0 < fAW a ↔ a ∈ Set.Icc (0 : ℝ) 1)
      ∧ (∀ a l, 0 < fAW a → 1 / 2 * pL l ≤ fALW a l)
      ∧ (∀ a, fAW a ≤ 3 / 2)
      ∧ (∀ a ∈ Set.Icc (0 : ℝ) 1, fAW a = 7 / 6 - a / 3)
      ∧ (∀ a ∈ Set.Icc (0 : ℝ) 1, piW a true = 1 / 2 + a ∧ piW a false = 3 / 2 - a) :=
  ⟨fAW_pos_iff, posW, fAW_le, fun _ ha => fAW_of_mem ha, fun a ha => by
    rw [piW_of_mem ha, piW_of_mem ha, slopeW_true, slopeW_false]
    constructor <;> ring⟩

/-! ### Non-degeneracy -/

/-- **The weight equals one only at `a = 1/2`.** On the support `W = 1` means
`ϖ(a) = π(a | l)`, i.e. `(s_l + 1/3)(a − 1/2) = 0`; off the support `W = 0`. -/
theorem weightW_eq_one (a : ℝ) (l : Bool) (h : weight fAW pL fALW a l = 1) : a = 1 / 2 := by
  by_cases ha : a ∈ Set.Icc (0 : ℝ) 1
  · have hpos : 0 < fALW a l :=
      mul_pos (pL_pos l) (lt_of_lt_of_le (by norm_num) (piW_ge ha l))
    rw [weight, div_eq_one_iff_eq hpos.ne', fAW_of_mem ha, fALW, piW_of_mem ha] at h
    cases l
    · rw [pL_false, slopeW_false] at h
      linarith
    · rw [pL_true, slopeW_true] at h
      linarith
  · rw [weight, fALW, piW_of_notMem ha, mul_zero, div_zero] at h
    exact absurd h zero_ne_one

/-- The graph `{A = c(L)}` is `PW`-null: `A` has a density given `L`. -/
theorem graph_null (c : Bool → ℝ) : PW {ω : ΩW | AW ω = c (LW ω)} = 0 := by
  have hc : Measurable c := Measurable.of_discrete
  have hS : MeasurableSet {p : Bool × ℝ | p.2 = c p.1} :=
    _root_.measurableSet_eq_fun measurable_snd (hc.comp measurable_fst)
  have h0 : (Measure.count.prod volume) {p : Bool × ℝ | p.2 = c p.1} = 0 := by
    rw [Measure.prod_apply hS]
    have hl : ∀ l : Bool, volume (Prod.mk l ⁻¹' {p : Bool × ℝ | p.2 = c p.1}) = 0 := by
      intro l
      have e : Prod.mk l ⁻¹' {p : Bool × ℝ | p.2 = c p.1} = {c l} := by
        ext a; simp
      rw [e, measure_singleton]
    rw [lintegral_congr fun l => hl l, lintegral_zero]
  have hQ : QW {p : Bool × ℝ | p.2 = c p.1} = 0 :=
    withDensity_absolutelyContinuous _ _ h0
  have e2 : {ω : ΩW | AW ω = c (LW ω)}
      = {p : Bool × ℝ | p.2 = c p.1} ×ˢ (Set.univ : Set Bool) := by
    ext ω; simp [AW, LW]
  rw [e2, PW, Measure.prod_prod, hQ, zero_mul]

/-- A null set cannot carry the whole law. -/
theorem not_ae_mem_of_null {G : Set ΩW} (hG : PW G = 0) : ¬ ∀ᵐ ω ∂PW, ω ∈ G := by
  intro hsub
  have hA : PW {ω | ¬ ω ∈ G} = 0 := ae_iff.1 hsub
  have hU : PW Set.univ ≤ PW G + PW {ω | ¬ ω ∈ G} := by
    calc PW Set.univ = PW (G ∪ {ω | ¬ ω ∈ G}) := by
          congr 1
          ext ω
          simp only [Set.mem_univ, Set.mem_union, Set.mem_setOf_eq, true_iff]
          exact em _
      _ ≤ PW G + PW {ω | ¬ ω ∈ G} := measure_union_le _ _
  rw [hG, hA, add_zero, measure_univ] at hU
  exact absurd hU (by norm_num)

/-- **The weight `ϖ/π` is not almost surely constant.** If it were, its mean (one)
would force it to be one a.s.; but it is one only on a null graph. -/
theorem weightW_not_ae_const : ¬ ∃ k : ℝ, weightAt fAW pL fALW AW LW =ᵐ[PW] fun _ => k := by
  rintro ⟨k, hk⟩
  have h1 : ∫ ω, weightAt fAW pL fALW AW LW ω ∂PW = 1 :=
    witness_doseLaw.integral_weightAt_eq_one
  have h2 : ∫ ω, weightAt fAW pL fALW AW LW ω ∂PW = k := by
    rw [integral_congr_ae hk]
    simp
  have hk1 : k = 1 := h2.symm.trans h1
  have hsub : ∀ᵐ ω ∂PW, ω ∈ {ω : ΩW | AW ω = (fun _ : Bool => (1 : ℝ) / 2) (LW ω)} := by
    filter_upwards [hk] with ω hω
    exact weightW_eq_one (AW ω) (LW ω) (hω.trans hk1)
  exact not_ae_mem_of_null (graph_null (fun _ => 1 / 2)) hsub

/-- **`A` and `L` are dependent**: the law of `(L, A)` is not the product of its
marginals. (If it were, `E[W²] = E[W] = 1` (`weight_sq_of_indep`), forcing `W = 1`
a.s., which `weightW_not_ae_const` excludes.) -/
theorem AW_LW_dependent :
    PW.map (fun ω => (LW ω, AW ω)) ≠ (PW.map LW).prod (PW.map AW) := by
  intro hind
  have hS := witness_doseLaw
  have e2 := weight_sq_of_indep hS hind
  have hW1 := hS.integral_weightAt_eq_one
  have hW2 := hS.weightAt_memLp
  have iW : Integrable (fun ω => weightAt fAW pL fALW AW LW ω) PW := hW2.integrable (by norm_num)
  have iWW : Integrable
      (fun ω => weightAt fAW pL fALW AW LW ω * weightAt fAW pL fALW AW LW ω) PW :=
    hW2.integrable_mul hW2
  have isq : Integrable (fun ω => (weightAt fAW pL fALW AW LW ω - 1) ^ 2) PW :=
    (hW2.sub (memLp_const 1)).integrable_sq
  have i2W : Integrable (fun ω => 2 * weightAt fAW pL fALW AW LW ω) PW := iW.const_mul 2
  have ia : Integrable (fun ω => weightAt fAW pL fALW AW LW ω * weightAt fAW pL fALW AW LW ω
      - 2 * weightAt fAW pL fALW AW LW ω) PW := iWW.sub i2W
  have hpt : ∀ ω, (weightAt fAW pL fALW AW LW ω - 1) ^ 2
      = (weightAt fAW pL fALW AW LW ω * weightAt fAW pL fALW AW LW ω
        - 2 * weightAt fAW pL fALW AW LW ω) + 1 := fun ω => by ring
  have e3 : ∫ ω, (weightAt fAW pL fALW AW LW ω - 1) ^ 2 ∂PW
      = (∫ ω, weightAt fAW pL fALW AW LW ω * weightAt fAW pL fALW AW LW ω ∂PW
        - 2 * ∫ ω, weightAt fAW pL fALW AW LW ω ∂PW) + 1 := by
    rw [integral_congr_ae (Filter.Eventually.of_forall hpt), integral_add ia (integrable_const 1),
      integral_sub iWW i2W,
      integral_const_mul (2 : ℝ) (fun ω => weightAt fAW pL fALW AW LW ω), integral_const,
      probReal_univ, smul_eq_mul, mul_one]
  have hsq : ∫ ω, (weightAt fAW pL fALW AW LW ω - 1) ^ 2 ∂PW = 0 := by
    rw [e3]
    linarith
  have hz := (integral_eq_zero_iff_of_nonneg
    (fun ω => sq_nonneg (weightAt fAW pL fALW AW LW ω - 1)) isq).1 hsq
  apply weightW_not_ae_const
  refine ⟨1, ?_⟩
  filter_upwards [hz] with ω hω
  have h0 : weightAt fAW pL fALW AW LW ω - 1 = 0 := pow_eq_zero_iff two_ne_zero |>.1 hω
  linarith

/-! ### The two marginal blocks at the witness -/

/-- `T_A(a) = 1{a > 1/2} + 1/3`. -/
theorem TAW_eq (a : ℝ) : TA Measure.count pL mW a = sW a + 1 / 3 := by
  simp only [TA, integral_count, Fintype.sum_bool, mW, tW_true, tW_false, pL_true, pL_false]
  ring

/-- `q = E[1{A > 1/2}]`. -/
def qW : ℝ := ∫ a, sW a ∂(PW.map AW)

theorem qW_nonneg : 0 ≤ qW := integral_nonneg sW_nonneg

/-- `T_L(l) = q + 1{l}`. -/
theorem TLW_eq (l : Bool) : TL fAW mW l = qW + tW l := by
  rw [witness_doseLaw.TL_eq l]
  haveI := Measure.isProbabilityMeasure_map (μ := PW) AW_meas₀.aemeasurable
  have hs : Integrable sW (PW.map AW) :=
    (MemLp.of_bound measurable_sW.aestronglyMeasurable 1
      (Filter.Eventually.of_forall fun a => by
        rw [Real.norm_eq_abs]; exact abs_sW_le a)).integrable le_rfl
  simp only [mW]
  rw [integral_add hs (integrable_const _), integral_const]
  simp [qW]

/-- Boxes `S × B × univ`, `S` nonempty and `B` a non-null subset of the treatment
support `[0, 1]`, have positive probability. -/
theorem PW_box_ne_zero {S : Set Bool} {B : Set ℝ} (hS : S.Nonempty)
    (hB : B ⊆ Set.Icc (0 : ℝ) 1) (hB0 : volume B ≠ 0) :
    PW ((S ×ˢ B) ×ˢ (Set.univ : Set Bool)) ≠ 0 := by
  have hd : Measurable (fun p : Bool × ℝ => ENNReal.ofReal (fALW p.2 p.1)) :=
    ENNReal.measurable_ofReal.comp (fALW_meas.comp measurable_swap)
  rw [PW, Measure.prod_prod, measure_univ, mul_one]
  intro h0
  rw [QW, jointLaw, withDensity_apply_eq_zero hd] at h0
  have hsub : S ×ˢ B ⊆ {x : Bool × ℝ | ENNReal.ofReal (fALW x.2 x.1) ≠ 0} := by
    intro x hx
    have hx2 : x.2 ∈ Set.Icc (0 : ℝ) 1 := hB hx.2
    have hpos : 0 < fALW x.2 x.1 :=
      mul_pos (pL_pos x.1) (lt_of_lt_of_le (by norm_num) (piW_ge hx2 x.1))
    simp only [Set.mem_setOf_eq, ne_eq, ENNReal.ofReal_eq_zero, not_le]
    exact hpos
  rw [Set.inter_eq_right.2 hsub, Measure.prod_prod] at h0
  rcases mul_eq_zero.1 h0 with h1 | h1
  · exact (Measure.count_eq_zero_iff.not.2 hS.ne_empty) h1
  · exact hB0 h1

/-- An almost-sure property holds somewhere in a set of positive probability. -/
theorem exists_of_ae {G : Set ΩW} (hG : PW G ≠ 0) {p : ΩW → Prop} (hp : ∀ᵐ ω ∂PW, p ω) :
    ∃ ω, ω ∈ G ∧ p ω :=
  Measure.exists_mem_of_measure_ne_zero_of_ae hG (ae_restrict_of_ae hp)

theorem upper_sub : Set.Ioc (1 / 2 : ℝ) 1 ⊆ Set.Icc 0 1 :=
  fun _ hx => ⟨by linarith [hx.1], hx.2⟩

theorem lower_sub : Set.Icc (0 : ℝ) (1 / 2) ⊆ Set.Icc 0 1 :=
  fun _ hx => ⟨hx.1, by linarith [hx.2]⟩

theorem vol_upper_ne : volume (Set.Ioc (1 / 2 : ℝ) 1) ≠ 0 := by
  rw [Real.volume_Ioc, ne_eq, ENNReal.ofReal_eq_zero, not_le]
  norm_num

theorem vol_lower_ne : volume (Set.Icc (0 : ℝ) (1 / 2)) ≠ 0 := by
  rw [Real.volume_Icc, ne_eq, ENNReal.ofReal_eq_zero, not_le]
  norm_num

theorem vol_supp_ne : volume (Set.Icc (0 : ℝ) 1) ≠ 0 := by
  rw [Real.volume_Icc, ne_eq, ENNReal.ofReal_eq_zero, not_le]
  norm_num

/-- **`T_A(A)` is not almost surely constant.** -/
theorem TAW_not_ae_const (k : ℝ) :
    ¬ (fun ω => TA Measure.count pL mW (AW ω)) =ᵐ[PW] fun _ => k := by
  intro hk
  obtain ⟨ω1, hω1, e1⟩ := exists_of_ae
    (PW_box_ne_zero (S := Set.univ) Set.univ_nonempty upper_sub vol_upper_ne) hk
  obtain ⟨ω2, hω2, e2⟩ := exists_of_ae
    (PW_box_ne_zero (S := Set.univ) Set.univ_nonempty lower_sub vol_lower_ne) hk
  simp only [Set.mem_prod, Set.mem_univ, Set.mem_Ioc, Set.mem_Icc, true_and,
    and_true] at hω1 hω2
  have s1 : sW (AW ω1) = 1 := if_pos hω1.1
  have s2 : sW (AW ω2) = 0 := if_neg (not_lt.2 hω2.2)
  dsimp only at e1 e2
  rw [TAW_eq, s1] at e1
  rw [TAW_eq, s2] at e2
  linarith

/-- **`T_L(L)` is not almost surely constant.** -/
theorem TLW_not_ae_const (k : ℝ) :
    ¬ (fun ω => TL fAW mW (LW ω)) =ᵐ[PW] fun _ => k := by
  intro hk
  obtain ⟨ω1, hω1, e1⟩ := exists_of_ae
    (PW_box_ne_zero (S := {true}) (Set.singleton_nonempty true) subset_rfl vol_supp_ne) hk
  obtain ⟨ω2, hω2, e2⟩ := exists_of_ae
    (PW_box_ne_zero (S := {false}) (Set.singleton_nonempty false) subset_rfl vol_supp_ne) hk
  simp only [Set.mem_prod, Set.mem_univ, Set.mem_singleton_iff, and_true] at hω1 hω2
  dsimp only at e1 e2
  have l1 : LW ω1 = true := hω1.1
  have l2 : LW ω2 = false := hω2.1
  rw [TLW_eq, l1, tW_true] at e1
  rw [TLW_eq, l2, tW_false] at e2
  linarith

/-- **`T_L(L) ≠ T_A(A)` with positive probability**: on `{L = true, A ≤ 1/2}`,
`T_L = q + 1 ≥ 1` while `T_A = 1/3`. -/
theorem TLW_ne_TAW :
    ¬ (fun ω => TL fAW mW (LW ω)) =ᵐ[PW] fun ω => TA Measure.count pL mW (AW ω) := by
  intro hk
  obtain ⟨ω, hω, e⟩ := exists_of_ae
    (PW_box_ne_zero (S := {true}) (Set.singleton_nonempty true) lower_sub vol_lower_ne) hk
  simp only [Set.mem_prod, Set.mem_univ, Set.mem_singleton_iff, Set.mem_Icc,
    and_true] at hω
  obtain ⟨hl, -, ha⟩ := hω
  dsimp only at e
  have l1 : LW ω = true := hl
  have s2 : sW (AW ω) = 0 := if_neg (not_lt.2 ha)
  rw [TLW_eq, l1, tW_true, TAW_eq, s2] at e
  linarith [qW_nonneg]

/-- **The estimand is positive**: `ψ = E[T_A(A)] ≥ 1/3`. -/
theorem targetW_pos : 0 < target Measure.count fAW pL mW := by
  rw [← witness_doseLaw.TA_integral]
  have h1 : ∀ ω : ΩW, (1 : ℝ) / 3 ≤ TA Measure.count pL mW (AW ω) := fun ω => by
    rw [TAW_eq]; linarith [sW_nonneg (AW ω)]
  have hint := witness_doseLaw.TA_memLp.integrable (by norm_num)
  calc (0 : ℝ) < ∫ _ : ΩW, (1 : ℝ) / 3 ∂PW := by
        rw [integral_const, probReal_univ, smul_eq_mul, one_mul]; norm_num
    _ ≤ ∫ ω, TA Measure.count pL mW (AW ω) ∂PW := integral_mono (integrable_const _) hint h1

/-- **The candidate is not almost surely zero**: `E[φ · sgn V] = E[W] = 1`. -/
theorem candidateW_not_ae_zero :
    ¬ (candidateRaw Measure.count fAW pL fALW mW AW LW YW
        (2 * target Measure.count fAW pL mW) =ᵐ[PW] 0) := by
  intro hzero
  have hS := witness_doseLaw
  set c := 2 * target Measure.count fAW pL mW with hc
  have hpt : ∀ ω : ΩW, candidateRaw Measure.count fAW pL fALW mW AW LW YW c ω * sgn ω.2
      = weightAt fAW pL fALW AW LW ω
        + (TL fAW mW (LW ω) + TA Measure.count pL mW (AW ω) - c) * sgn ω.2 := by
    intro ω
    have hss := sgn_mul_self ω.2
    simp only [candidateRaw, regAt, YW]
    linear_combination (weightAt fAW pL fALW AW LW ω) * hss
  have hint_r : Integrable (weightAt fAW pL fALW AW LW) PW :=
    hS.weightAt_memLp.integrable (by norm_num)
  have hU2 : MemLp (fun ω => TL fAW mW (LW ω) + TA Measure.count pL mW (AW ω) - c) 2 PW :=
    (hS.TL_memLp.add hS.TA_memLp).sub (memLp_const c)
  have hsg2 : MemLp (fun ω : ΩW => sgn ω.2) 2 PW :=
    MemLp.of_bound (measurable_sgn.comp measurable_snd).aestronglyMeasurable 1
      (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact (abs_sgn ω.2).le)
  have hint_2 : Integrable
      (fun ω => (TL fAW mW (LW ω) + TA Measure.count pL mW (AW ω) - c) * sgn ω.2) PW :=
    hU2.integrable_mul hsg2
  have hprod : ∫ ω, (TL fAW mW (LW ω) + TA Measure.count pL mW (AW ω) - c) * sgn ω.2 ∂PW
      = 0 := by
    have e := integral_prod_mul (μ := QW) (ν := unif2)
      (fun p : Bool × ℝ => TL fAW mW p.1 + TA Measure.count pL mW p.2 - c) sgn
    rw [integral_sgn, mul_zero] at e
    exact e
  have key : ∫ ω, candidateRaw Measure.count fAW pL fALW mW AW LW YW c ω * sgn ω.2 ∂PW
      = 1 := by
    rw [integral_congr_ae (Filter.Eventually.of_forall hpt), integral_add hint_r hint_2,
      hS.integral_weightAt_eq_one, hprod, add_zero]
  have hz : ∫ ω, candidateRaw Measure.count fAW pL fALW mW AW LW YW c ω * sgn ω.2 ∂PW
      = 0 := by
    have hae : (fun ω : ΩW => candidateRaw Measure.count fAW pL fALW mW AW LW YW c ω * sgn ω.2)
        =ᵐ[PW] fun _ => (0 : ℝ) := by
      filter_upwards [hzero] with ω hω
      rw [hω, Pi.zero_apply, zero_mul]
    rw [integral_congr_ae hae, integral_zero]
  rw [key] at hz
  exact one_ne_zero hz

/-- **The bundled non-vacuity statement.** One law satisfying `DoseLaw` (Kennedy
et al.'s positivity with `π_min = 1/2`, `ϖ ≤ 3/2`, a compact treatment support,
counting measure on the covariate) with a strictly intermediate conditioning
σ-algebra, dependent `A` and `L`, a weight that is not a.s. constant,
non-degenerate and DIFFERENT marginal blocks, a positive estimand and a candidate
that is not a.s. zero. -/
theorem hypotheses_satisfiable :
    DoseLaw mObs PW Measure.count AW LW YW fAW pL fALW mW
      ∧ (MeasurableSet[mObs] {ω : ΩW | ω.1.2 ≤ 0}
          ∧ ¬ MeasurableSet[mObs] {ω : ΩW | ω.2 = true})
      ∧ PW.map (fun ω => (LW ω, AW ω)) ≠ (PW.map LW).prod (PW.map AW)
      ∧ (¬ ∃ k : ℝ, weightAt fAW pL fALW AW LW =ᵐ[PW] fun _ => k)
      ∧ (∀ k : ℝ, ¬ (fun ω => TL fAW mW (LW ω)) =ᵐ[PW] fun _ => k)
      ∧ (∀ k : ℝ, ¬ (fun ω => TA Measure.count pL mW (AW ω)) =ᵐ[PW] fun _ => k)
      ∧ ¬ (fun ω => TL fAW mW (LW ω)) =ᵐ[PW] (fun ω => TA Measure.count pL mW (AW ω))
      ∧ 0 < target Measure.count fAW pL mW
      ∧ ¬ (candidateRaw Measure.count fAW pL fALW mW AW LW YW
          (2 * target Measure.count fAW pL mW) =ᵐ[PW] 0) :=
  ⟨witness_doseLaw, mObs_strictly_intermediate, AW_LW_dependent, weightW_not_ae_const,
    TLW_not_ae_const, TAW_not_ae_const, TLW_ne_TAW, targetW_pos, candidateW_not_ae_zero⟩

/-! ## §MW The audit mutations fail at the witness -/

/-- The candidate with an arbitrary weight `Wt` in place of `ϖ/π`. -/
def mutantW (Wt : ℝ → Bool → ℝ) (c : ℝ) (ω : ΩW) : ℝ :=
  Wt (AW ω) (LW ω) * (YW ω - mW (AW ω) (LW ω)) + TL fAW mW (LW ω)
    + TA Measure.count pL mW (AW ω) - c

/-- The gap between the true weight and a candidate weight. -/
def gapW (Wt : ℝ → Bool → ℝ) (ω : ΩW) : ℝ :=
  weightAt fAW pL fALW AW LW ω - Wt (AW ω) (LW ω)

/-- The test score `(W − Wt)(A, L) · sgn V`. -/
def scoreW (Wt : ℝ → Bool → ℝ) (ω : ΩW) : ℝ := gapW Wt ω * sgn ω.2

theorem resid_eq_sgn (ω : ΩW) : YW ω - mW (AW ω) (LW ω) = sgn ω.2 := by
  simp only [YW]
  ring

/-- **The weight is pinned by the representation** at this law: any bounded
measurable weight whose mutant represents the compiled derivative on every
mean-zero `L²` score equals `ϖ/π` almost surely. -/
theorem weight_pinned (Wt : ℝ → Bool → ℝ) (hW : Measurable (Function.uncurry Wt))
    (C : ℝ) (hWb : ∀ a l, |Wt a l| ≤ C) (c : ℝ)
    (hrep : ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, mutantW Wt c ω * s ω ∂PW
        = ∫ ω, hRepr Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW) :
    (fun ω => Wt (AW ω) (LW ω)) =ᵐ[PW] weightAt fAW pL fALW AW LW := by
  have hS := witness_doseLaw
  obtain ⟨Cr, -, hCr⟩ := hS.exists_weightAt_bound
  have hpair : Measurable (fun ω : ΩW => (AW ω, LW ω)) := AW_meas₀.prodMk LW_meas₀
  have hgm : Measurable (gapW Wt) :=
    ((measurable_weight fAW_meas Measurable.of_discrete fALW_meas).comp hpair).sub
      (hW.comp hpair)
  have hgb : ∀ ω, |gapW Wt ω| ≤ Cr + C := fun ω =>
    (abs_sub _ _).trans (add_le_add (hCr ω) (hWb _ _))
  have hsm : Measurable (scoreW Wt) := hgm.mul (measurable_sgn.comp measurable_snd)
  have hs2 : MemLp (scoreW Wt) 2 PW :=
    MemLp.of_bound hsm.aestronglyMeasurable (Cr + C)
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, scoreW, abs_mul, abs_sgn, mul_one]
        exact hgb ω)
  have hs0 : ∫ ω, scoreW Wt ω ∂PW = 0 := by
    have e := integral_prod_mul (μ := QW) (ν := unif2)
      (fun p : Bool × ℝ => weight fAW pL fALW p.2 p.1 - Wt p.2 p.1) sgn
    rw [integral_sgn, mul_zero] at e
    exact e
  have hWt2 : MemLp (fun ω => Wt (AW ω) (LW ω) * (YW ω - mW (AW ω) (LW ω))) 2 PW :=
    MemLp.of_bound ((hW.comp hpair).mul (YW_meas.sub (mW_meas.comp hpair))).aestronglyMeasurable C
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, resid_eq_sgn, abs_mul, abs_sgn, mul_one]
        exact hWb _ _)
  have hmut2 : MemLp (mutantW Wt c) 2 PW :=
    ((hWt2.add hS.TL_memLp).add hS.TA_memLp).sub (memLp_const c)
  have hsq : Integrable (fun ω => gapW Wt ω ^ 2) PW :=
    (MemLp.of_bound (hgm.pow_const 2).aestronglyMeasurable ((Cr + C) ^ 2)
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) (hgb ω) 2)).integrable le_rfl
  have i1 : Integrable (fun ω => hRepr Measure.count fAW pL fALW mW AW LW YW ω * scoreW Wt ω)
      PW := hS.hRepr_memLp.integrable_mul hs2
  have i2 : Integrable (fun ω => mutantW Wt c ω * scoreW Wt ω) PW := hmut2.integrable_mul hs2
  have i3 : Integrable (scoreW Wt) PW := hs2.integrable (by norm_num)
  have hpt : ∀ ω, hRepr Measure.count fAW pL fALW mW AW LW YW ω * scoreW Wt ω
      - mutantW Wt c ω * scoreW Wt ω = gapW Wt ω ^ 2 + c * scoreW Wt ω := by
    intro ω
    have hss := sgn_mul_self ω.2
    simp only [hRepr, mutantW, scoreW, gapW, regAt]
    rw [resid_eq_sgn]
    linear_combination (weightAt fAW pL fALW AW LW ω - Wt (AW ω) (LW ω)) ^ 2 * hss
  have e1 : ∫ ω, (hRepr Measure.count fAW pL fALW mW AW LW YW ω * scoreW Wt ω
      - mutantW Wt c ω * scoreW Wt ω) ∂PW = ∫ ω, (gapW Wt ω ^ 2 + c * scoreW Wt ω) ∂PW :=
    integral_congr_ae (Filter.Eventually.of_forall hpt)
  rw [integral_sub i1 i2, integral_add hsq (i3.const_mul c), integral_const_mul, hs0,
    mul_zero, add_zero, hrep _ hs2 hs0, sub_self] at e1
  have hz := (integral_eq_zero_iff_of_nonneg (fun ω => sq_nonneg (gapW Wt ω)) hsq).1 e1.symm
  filter_upwards [hz] with ω hω
  have h0 : gapW Wt ω = 0 := pow_eq_zero_iff two_ne_zero |>.1 hω
  simp only [gapW] at h0
  linarith

/-- **The dropped-weight mutant fails representation** (any constant). -/
theorem dropped_weight_fails (c : ℝ) :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, mutantW (fun _ _ => 1) c ω * s ω ∂PW
        = ∫ ω, hRepr Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW := by
  intro hrep
  have hae := weight_pinned (fun _ _ => 1) measurable_const 1 (fun _ _ => by norm_num) c hrep
  exact weightW_not_ae_const ⟨1, hae.symm⟩

/-- **The audit mutations, at the witness law.** (1) frozen `ϖ` (drops `T_A`,
constant `ψ`): centred but fails representation; (2) deleted `T_A` block: mean
`−ψ ≠ 0` and fails representation; (3) deleted `T_L` block: mean `−ψ ≠ 0` and
fails representation; (4) `−ψ` instead of `−2ψ`: mean `ψ ≠ 0`; (5) `T_L` counted
twice: centred but fails representation; (6) dropped weight: fails
representation. -/
theorem audit_mutations_fail :
    (∫ ω, frozenRaw Measure.count fAW pL fALW mW AW LW YW ω ∂PW = 0
      ∧ ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
        ∫ ω, frozenRaw Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW
          = ∫ ω, hRepr Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW)
    ∧ (∫ ω, dropTARaw Measure.count fAW pL fALW mW AW LW YW ω ∂PW ≠ 0
      ∧ ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
        ∫ ω, dropTARaw Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW
          = ∫ ω, hRepr Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW)
    ∧ (∫ ω, dropTLRaw Measure.count fAW pL fALW mW AW LW YW ω ∂PW ≠ 0
      ∧ ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
        ∫ ω, dropTLRaw Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW
          = ∫ ω, hRepr Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW)
    ∧ ∫ ω, candidateRaw Measure.count fAW pL fALW mW AW LW YW
        (target Measure.count fAW pL mW) ω ∂PW ≠ 0
    ∧ (∫ ω, swapRaw Measure.count fAW pL fALW mW AW LW YW ω ∂PW = 0
      ∧ ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
        ∫ ω, swapRaw Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW
          = ∫ ω, hRepr Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW)
    ∧ (∀ c : ℝ, ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
        ∫ ω, mutantW (fun _ _ => 1) c ω * s ω ∂PW
          = ∫ ω, hRepr Measure.count fAW pL fALW mW AW LW YW ω * s ω ∂PW) := by
  have hS := witness_doseLaw
  have hpos := targetW_pos
  refine ⟨⟨frozen_mean_zero hS, frozen_fails hS (TAW_not_ae_const _)⟩,
    ⟨?_, dropTA_fails hS (TAW_not_ae_const _)⟩, ⟨?_, dropTL_fails hS (TLW_not_ae_const _)⟩,
    ?_, ⟨swap_mean_zero hS, swap_fails hS TLW_ne_TAW⟩, dropped_weight_fails⟩
  · rw [dropTA_integral hS]; exact neg_ne_zero.2 hpos.ne'
  · rw [dropTL_integral hS]; exact neg_ne_zero.2 hpos.ne'
  · rw [halfConst_integral hS]; exact hpos.ne'

/-! ## §D The Kennedy-aligned premise set against domination

`DomDoseLaw` is the domination premise set (domination in place of `pos` and
`varpi_bdd`). Every `DoseLaw` law is a `DomDoseLaw` law (`toDomDoseLaw`, via the
derived `DoseLaw.dom`); a Cauchy location mixture is a `DomDoseLaw` law but not a
`DoseLaw` law (`cauchy_domDoseLaw`, `cauchy_not_doseLaw`). -/

/-- **The domination premise set** (the domination version of this prelude): `DoseLaw`
with `pos` and `varpi_bdd` REPLACED by domination of the product of the marginals
by the joint law. -/
structure DomDoseLaw {Ω : Type*} (mSub : MeasurableSpace Ω) {m₀ : MeasurableSpace Ω}
    (P : Measure[m₀] Ω) {ι : Type*} [MeasurableSpace ι] (ν : Measure ι)
    (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) (fA : ℝ → ℝ) (fL : ι → ℝ)
    (fAL m : ℝ → ι → ℝ) : Prop where
  le : mSub ≤ m₀
  A_meas : Measurable[mSub] A
  L_meas : Measurable[mSub] L
  fA_meas : Measurable fA
  fL_meas : Measurable fL
  fAL_meas : Measurable (Function.uncurry fAL)
  m_meas : Measurable (Function.uncurry m)
  fA_nonneg : ∀ a, 0 ≤ fA a
  fL_nonneg : ∀ l, 0 ≤ fL l
  fAL_nonneg : ∀ a l, 0 ≤ fAL a l
  law : P.map (fun ω => (L ω, A ω))
    = (ν.prod volume).withDensity (fun p => ENNReal.ofReal (fAL p.2 p.1))
  lawA : P.map A = volume.withDensity (fun a => ENNReal.ofReal (fA a))
  lawL : P.map L = ν.withDensity (fun l => ENNReal.ofReal (fL l))
  dom : ∃ M : ℝ, ∀ a l, fA a * fL l ≤ M * fAL a l
  Y_L2 : MemLp Y 2 P
  nuis : P[Y | mSub] =ᵐ[P] fun ω => m (A ω) (L ω)

/-- **No law is gained**: every law satisfying the Kennedy-aligned `DoseLaw`
satisfies the domination premise set (`DoseLaw.dom`). -/
theorem toDomDoseLaw {Ω : Type*} {mSub m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
    {ι : Type*} [MeasurableSpace ι] {ν : Measure ι} {A : Ω → ℝ} {L : Ω → ι} {Y : Ω → ℝ}
    {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL m : ℝ → ι → ℝ}
    (h : DoseLaw mSub P ν A L Y fA fL fAL m) : DomDoseLaw mSub P ν A L Y fA fL fAL m where
  le := h.le
  A_meas := h.A_meas
  L_meas := h.L_meas
  fA_meas := h.fA_meas
  fL_meas := h.fL_meas
  fAL_meas := h.fAL_meas
  m_meas := h.m_meas
  fA_nonneg := h.fA_nonneg
  fL_nonneg := h.fL_nonneg
  fAL_nonneg := h.fAL_nonneg
  law := h.law
  lawA := h.lawA
  lawL := h.lawL
  dom := h.dom
  Y_L2 := h.Y_L2
  nuis := h.nuis

/-! ### A law domination admits and the Kennedy-aligned premise set excludes -/

/-- The location of `A` given `L = l` in the Cauchy comparison law. -/
def loc (l : Bool) : ℝ := if l then 1 else 0

theorem measurable_loc : Measurable loc := Measurable.of_discrete

/-- The comparison conditional density: Cauchy, location `loc l`, scale `1`. -/
def cC (a : ℝ) (l : Bool) : ℝ := cauchyPDFReal (loc l) 1 a

/-- The comparison joint density `f_A_L(a, l) = p(l) π(a | l)`. -/
def fALC (a : ℝ) (l : Bool) : ℝ := pL l * cC a l

/-- The comparison marginal treatment density: positive on the WHOLE line. -/
def fAC (a : ℝ) : ℝ := fALC a true + fALC a false

theorem fAC_eq (a : ℝ) :
    fAC a = 1 / 3 * cauchyPDFReal 1 1 a + 2 / 3 * cauchyPDFReal 0 1 a := rfl

theorem cauchy_eq (x₀ a : ℝ) :
    cauchyPDFReal x₀ 1 a = Real.pi⁻¹ * ((a - x₀) ^ 2 + 1)⁻¹ := by
  rw [cauchyPDFReal_def]
  simp

theorem cC_pos (a : ℝ) (l : Bool) : 0 < cC a l := cauchyPDF_pos _ one_ne_zero _

theorem fALC_pos (a : ℝ) (l : Bool) : 0 < fALC a l := mul_pos (pL_pos l) (cC_pos a l)

theorem fAC_pos (a : ℝ) : 0 < fAC a := add_pos (fALC_pos a true) (fALC_pos a false)

theorem cC_meas : Measurable (Function.uncurry cC) := by
  have e : Function.uncurry cC
      = fun p : ℝ × Bool => Real.pi⁻¹ * ((p.1 - loc p.2) ^ 2 + 1)⁻¹ := by
    funext p
    exact cauchy_eq (loc p.2) p.1
  rw [e]
  exact measurable_const.mul
    (((measurable_fst.sub (measurable_loc.comp measurable_snd)).pow_const 2).add
      measurable_const).inv

theorem fALC_meas : Measurable (Function.uncurry fALC) :=
  ((Measurable.of_discrete : Measurable pL).comp measurable_snd).mul cC_meas

theorem fAC_meas : Measurable fAC :=
  (fALC_meas.comp (measurable_id.prodMk measurable_const)).add
    (fALC_meas.comp (measurable_id.prodMk measurable_const))

/-- A Cauchy density is within a factor `4` of its unit translate. -/
theorem c0_le_c1 (a : ℝ) : cauchyPDFReal 0 1 a ≤ 4 * cauchyPDFReal 1 1 a := by
  rw [cauchy_eq, cauchy_eq]
  have hu : 0 < (a - 0) ^ 2 + 1 := by positivity
  have hv : 0 < (a - 1) ^ 2 + 1 := by positivity
  have hpi : 0 < Real.pi⁻¹ := inv_pos.2 Real.pi_pos
  have key : ((a - 0) ^ 2 + 1)⁻¹ ≤ 4 * ((a - 1) ^ 2 + 1)⁻¹ := by
    rw [show 4 * ((a - 1) ^ 2 + 1)⁻¹ = 4 / ((a - 1) ^ 2 + 1) by ring, inv_eq_one_div,
      div_le_div_iff₀ hu hv]
    nlinarith [sq_nonneg (3 * a + 1)]
  calc Real.pi⁻¹ * ((a - 0) ^ 2 + 1)⁻¹ ≤ Real.pi⁻¹ * (4 * ((a - 1) ^ 2 + 1)⁻¹) :=
        mul_le_mul_of_nonneg_left key hpi.le
    _ = 4 * (Real.pi⁻¹ * ((a - 1) ^ 2 + 1)⁻¹) := by ring

theorem c1_le_c0 (a : ℝ) : cauchyPDFReal 1 1 a ≤ 4 * cauchyPDFReal 0 1 a := by
  rw [cauchy_eq, cauchy_eq]
  have hu : 0 < (a - 0) ^ 2 + 1 := by positivity
  have hv : 0 < (a - 1) ^ 2 + 1 := by positivity
  have hpi : 0 < Real.pi⁻¹ := inv_pos.2 Real.pi_pos
  have key : ((a - 1) ^ 2 + 1)⁻¹ ≤ 4 * ((a - 0) ^ 2 + 1)⁻¹ := by
    rw [show 4 * ((a - 0) ^ 2 + 1)⁻¹ = 4 / ((a - 0) ^ 2 + 1) by ring, inv_eq_one_div,
      div_le_div_iff₀ hv hu]
    nlinarith [sq_nonneg (3 * a - 4)]
  calc Real.pi⁻¹ * ((a - 1) ^ 2 + 1)⁻¹ ≤ Real.pi⁻¹ * (4 * ((a - 0) ^ 2 + 1)⁻¹) :=
        mul_le_mul_of_nonneg_left key hpi.le
    _ = 4 * (Real.pi⁻¹ * ((a - 0) ^ 2 + 1)⁻¹) := by ring

/-- `ϖ(a) ≤ 3 π(a | l)` for both `l`. -/
theorem fAC_le (a : ℝ) (l : Bool) : fAC a ≤ 3 * cC a l := by
  have h01 := c0_le_c1 a
  have h10 := c1_le_c0 a
  have p0 : 0 < cauchyPDFReal 0 1 a := cauchyPDF_pos _ one_ne_zero _
  have p1 : 0 < cauchyPDFReal 1 1 a := cauchyPDF_pos _ one_ne_zero _
  rw [fAC_eq]
  cases l
  · show 1 / 3 * cauchyPDFReal 1 1 a + 2 / 3 * cauchyPDFReal 0 1 a ≤ 3 * cauchyPDFReal 0 1 a
    linarith
  · show 1 / 3 * cauchyPDFReal 1 1 a + 2 / 3 * cauchyPDFReal 0 1 a ≤ 3 * cauchyPDFReal 1 1 a
    linarith

/-- **Domination at the Cauchy law**, with `M = 3`. -/
theorem cauchy_dom (a : ℝ) (l : Bool) : fAC a * pL l ≤ 3 * fALC a l := by
  have h := fAC_le a l
  have hp := pL_pos l
  calc fAC a * pL l ≤ 3 * cC a l * pL l := mul_le_mul_of_nonneg_right h hp.le
    _ = 3 * fALC a l := by rw [fALC]; ring

theorem lintegral_fALC (l : Bool) :
    ∫⁻ a, ENNReal.ofReal (fALC a l) = ENNReal.ofReal (pL l) := by
  have hc : Measurable (fun a => ENNReal.ofReal (cC a l)) :=
    ENNReal.measurable_ofReal.comp (measurable_cauchyPDFReal _ _)
  have e : ∀ a, ENNReal.ofReal (fALC a l) = ENNReal.ofReal (pL l) * ENNReal.ofReal (cC a l) :=
    fun a => ENNReal.ofReal_mul (pL_pos l).le
  rw [lintegral_congr e, lintegral_const_mul _ hc]
  have h1 : ∫⁻ a, ENNReal.ofReal (cC a l) = 1 := lintegral_cauchyPDF_eq_one (loc l) one_ne_zero
  rw [h1, mul_one]

/-- The comparison law of `(L, A)`. -/
def QC : Measure (Bool × ℝ) := jointLaw fALC

theorem QC_map_fst :
    QC.map Prod.fst = Measure.count.withDensity (fun l => ENNReal.ofReal (pL l)) :=
  jointLaw_map_fst fALC fALC_meas pL lintegral_fALC

theorem QC_map_snd : QC.map Prod.snd = volume.withDensity (fun a => ENNReal.ofReal (fAC a)) :=
  jointLaw_map_snd fALC fALC_meas (fun a l => (fALC_pos a l).le)

instance QC_isProb : IsProbabilityMeasure QC := by
  constructor
  have h1 : QC Set.univ = (QC.map Prod.fst) Set.univ := by
    rw [Measure.map_apply measurable_fst MeasurableSet.univ, Set.preimage_univ]
  rw [h1, QC_map_fst, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    lintegral_count, tsum_fintype, Fintype.sum_bool, pL_true, pL_false,
    ← ENNReal.ofReal_add (by norm_num : (0 : ℝ) ≤ 1 / 3) (by norm_num : (0 : ℝ) ≤ 2 / 3)]
  norm_num

/-- The comparison sample law: `(L, A) ~ QC`, independent of a fair sign. -/
def PC : Measure ΩW := QC.prod unif2

instance PC_isProb : IsProbabilityMeasure PC := by
  unfold PC
  infer_instance

theorem PC_map_fst : PC.map Prod.fst = QC := by
  rw [PC, Measure.map_fst_prod, measure_univ, one_smul]

theorem PC_map_pair : PC.map (fun ω => (LW ω, AW ω)) = QC := by
  have hfun : (fun ω : ΩW => (LW ω, AW ω)) = Prod.fst := rfl
  rw [hfun, PC_map_fst]

theorem PC_map_L : PC.map LW = Measure.count.withDensity (fun l => ENNReal.ofReal (pL l)) := by
  have hfun : LW = Prod.fst ∘ (Prod.fst : ΩW → Bool × ℝ) := rfl
  rw [hfun, ← Measure.map_map measurable_fst measurable_fst, PC_map_fst, QC_map_fst]

theorem PC_map_A : PC.map AW = volume.withDensity (fun a => ENNReal.ofReal (fAC a)) := by
  have hfun : AW = Prod.snd ∘ (Prod.fst : ΩW → Bool × ℝ) := rfl
  rw [hfun, ← Measure.map_map measurable_snd measurable_fst, PC_map_fst, QC_map_snd]

/-- The comparison outcome `Y = sgn V` (regression `0`). -/
def YC (ω : ΩW) : ℝ := sgn ω.2

def mC (_a : ℝ) (_l : Bool) : ℝ := 0

theorem Y_L2_C : MemLp YC 2 PC :=
  MemLp.of_bound (measurable_sgn.comp measurable_snd).aestronglyMeasurable 1
    (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact (abs_sgn ω.2).le)

theorem nuis_C : PC[YC | mObs] =ᵐ[PC] fun ω => mC (AW ω) (LW ω) := by
  have hfun : YC = fun ω : ΩW => (fun _ : Bool × ℝ => (0 : ℝ)) ω.1 + sgn ω.2 := by
    funext ω
    simp [YC]
  rw [hfun]
  exact nuis_generic QC (fun _ => 0) measurable_const 0 (fun _ => by simp)

/-- **The Cauchy location mixture satisfies the domination premise set** (`M = 3`;
full-line treatment support). -/
theorem cauchy_domDoseLaw : DomDoseLaw mObs PC Measure.count AW LW YC fAC pL fALC mC where
  le := mObs_le
  A_meas := AW_meas
  L_meas := LW_meas
  fA_meas := fAC_meas
  fL_meas := Measurable.of_discrete
  fAL_meas := fALC_meas
  m_meas := measurable_const
  fA_nonneg := fun a => (fAC_pos a).le
  fL_nonneg := fun l => (pL_pos l).le
  fAL_nonneg := fun a l => (fALC_pos a l).le
  law := PC_map_pair
  lawA := PC_map_A
  lawL := PC_map_L
  dom := ⟨3, cauchy_dom⟩
  Y_L2 := Y_L2_C
  nuis := nuis_C

/-- **…but not the Kennedy-aligned premise set**: its treatment density is positive
on the whole line (`not_full_support`). -/
theorem cauchy_not_doseLaw : ¬ DoseLaw mObs PC Measure.count AW LW YC fAC pL fALC mC :=
  fun h => not_full_support h fAC_pos

/-- **The Kennedy-aligned premise set is STRICTLY stronger than domination**: with
`toDomDoseLaw` (every `DoseLaw` law is a `DomDoseLaw` law), a law in the
difference. -/
theorem kennedy_strictly_stronger_than_dom :
    DomDoseLaw mObs PC Measure.count AW LW YC fAC pL fALC mC
      ∧ ¬ DoseLaw mObs PC Measure.count AW LW YC fAC pL fALC mC :=
  ⟨cauchy_domDoseLaw, cauchy_not_doseLaw⟩

/-- **A Gaussian location mixture violates domination** (and, a fortiori, the
Kennedy-aligned premise set): for `L` fair and `A | L = l ~ N(l, 1)`,
`ϖ(a) p(0) ≤ M f_A_L(a, 0)` would force `φ(a − 1) ≤ 2M φ(a)` for all `a`, but
`φ(a − 1)/φ(a) = e^{a − 1/2}` is unbounded. (Normalising constants cancel.) Such
laws are OUTSIDE the certificate's hypotheses even though their efficient
influence function is square integrable under mild moment conditions. -/
theorem gaussian_mixture_violates_domination :
    ¬ ∃ M : ℝ, ∀ a : ℝ,
      (Real.exp (-a ^ 2 / 2) + Real.exp (-(a - 1) ^ 2 / 2)) / 2 ≤ M * Real.exp (-a ^ 2 / 2) := by
  rintro ⟨M, hM⟩
  have key : ∀ a : ℝ, Real.exp (-(a - 1) ^ 2 / 2) ≤ 2 * M * Real.exp (-a ^ 2 / 2) := by
    intro a
    have h := hM a
    have hp := Real.exp_pos (-a ^ 2 / 2)
    linarith
  have h1 := key (2 * M + 1 / 2)
  have hsplit : Real.exp (-((2 * M + 1 / 2) - 1) ^ 2 / 2)
      = Real.exp (2 * M) * Real.exp (-(2 * M + 1 / 2) ^ 2 / 2) := by
    rw [← Real.exp_add]
    congr 1
    ring
  rw [hsplit] at h1
  have h2 : Real.exp (2 * M) ≤ 2 * M := le_of_mul_le_mul_right h1 (Real.exp_pos _)
  have h3 := Real.add_one_le_exp (2 * M)
  linarith

/-! ## §X Why `varpi_bdd`: positivity alone is insufficient -/

/-- **The weaker premise set**: `DoseLaw` WITHOUT `varpi_bdd` -- Kennedy et al.'s
Assumption 2 (`pos`, a propensity lower bound on the support of `ϖ`) is kept --
plus everywhere-finite cross-section integrals (`TL_int`, `TA_int`) and the
requirement that the marginal blocks are `L²` (`TL_L2`, `TA_L2`). -/
structure WeakDoseLaw {Ω : Type*} (mSub : MeasurableSpace Ω) {m₀ : MeasurableSpace Ω}
    (P : Measure[m₀] Ω) {ι : Type*} [MeasurableSpace ι] (ν : Measure ι)
    (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) (fA : ℝ → ℝ) (fL : ι → ℝ)
    (fAL m : ℝ → ι → ℝ) : Prop where
  le : mSub ≤ m₀
  A_meas : Measurable[mSub] A
  L_meas : Measurable[mSub] L
  fA_meas : Measurable fA
  fL_meas : Measurable fL
  fAL_meas : Measurable (Function.uncurry fAL)
  m_meas : Measurable (Function.uncurry m)
  fA_nonneg : ∀ a, 0 ≤ fA a
  fL_nonneg : ∀ l, 0 ≤ fL l
  fAL_nonneg : ∀ a l, 0 ≤ fAL a l
  law : P.map (fun ω => (L ω, A ω))
    = (ν.prod volume).withDensity (fun p => ENNReal.ofReal (fAL p.2 p.1))
  lawA : P.map A = volume.withDensity (fun a => ENNReal.ofReal (fA a))
  lawL : P.map L = ν.withDensity (fun l => ENNReal.ofReal (fL l))
  pos : ∃ c : ℝ, 0 < c ∧ ∀ a l, 0 < fA a → c * fL l ≤ fAL a l
  Y_L2 : MemLp Y 2 P
  nuis : P[Y | mSub] =ᵐ[P] fun ω => m (A ω) (L ω)
  TL_int : ∀ l, Integrable (fun a => fA a * m a l)
  TA_int : ∀ a, Integrable (fun l => fL l * m a l) ν
  TL_L2 : MemLp (fun ω => TL fA m (L ω)) 2 P
  TA_L2 : MemLp (fun ω => TA ν fL m (A ω)) 2 P

/-- **`varpi_bdd` is the only field of `DoseLaw` that `WeakDoseLaw` lacks**: with a
bounded marginal treatment density added, the weaker premise set is `DoseLaw`. -/
theorem WeakDoseLaw.toDoseLaw {Ω : Type*} {mSub m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
    {ι : Type*} [MeasurableSpace ι] {ν : Measure ι} {A : Ω → ℝ} {L : Ω → ι} {Y : Ω → ℝ}
    {fA : ℝ → ℝ} {fL : ι → ℝ} {fAL m : ℝ → ι → ℝ}
    (h : WeakDoseLaw mSub P ν A L Y fA fL fAL m)
    (hB : ∃ K : ℝ, ∀ a, fA a ≤ K) :
    DoseLaw mSub P ν A L Y fA fL fAL m where
  le := h.le
  A_meas := h.A_meas
  L_meas := h.L_meas
  fA_meas := h.fA_meas
  fL_meas := h.fL_meas
  fAL_meas := h.fAL_meas
  m_meas := h.m_meas
  fA_nonneg := h.fA_nonneg
  fL_nonneg := h.fL_nonneg
  fAL_nonneg := h.fAL_nonneg
  law := h.law
  lawA := h.lawA
  lawL := h.lawL
  pos := h.pos
  varpi_bdd := hB
  Y_L2 := h.Y_L2
  nuis := h.nuis

/-- `a^{-1/2}/2` on `(0, 1)`: a probability density bounded below by `1/2` whose
square is not integrable. -/
def pi1X (a : ℝ) : ℝ := (Set.Ioo (0 : ℝ) 1).indicator (fun x => 1 / 2 * x ^ (-(1 / 2 : ℝ))) a

/-- The uniform density on `(0, 1)`. -/
def pi0X (a : ℝ) : ℝ := (Set.Ioo (0 : ℝ) 1).indicator (fun _ => (1 : ℝ)) a

/-- The joint density: `L` fair, `π(·|true) = pi1X`, `π(·|false) = pi0X`. -/
def fALX (a : ℝ) (l : Bool) : ℝ := 1 / 2 * (tW l * pi1X a + (1 - tW l) * pi0X a)

def fAX (a : ℝ) : ℝ := fALX a true + fALX a false

def fLX (_l : Bool) : ℝ := 1 / 2

def mX (_a : ℝ) (_l : Bool) : ℝ := 0

theorem fALX_true (a : ℝ) : fALX a true = 1 / 2 * pi1X a := by
  rw [fALX, tW_true]; ring

theorem fALX_false (a : ℝ) : fALX a false = 1 / 2 * pi0X a := by
  rw [fALX, tW_false]; ring

theorem pi1X_nonneg (a : ℝ) : 0 ≤ pi1X a := by
  unfold pi1X
  by_cases ha : a ∈ Set.Ioo (0 : ℝ) 1
  · rw [Set.indicator_of_mem ha]
    exact mul_nonneg (by norm_num) (Real.rpow_nonneg ha.1.le _)
  · rw [Set.indicator_of_notMem ha]

theorem pi0X_nonneg (a : ℝ) : 0 ≤ pi0X a := by
  unfold pi0X
  by_cases ha : a ∈ Set.Ioo (0 : ℝ) 1
  · rw [Set.indicator_of_mem ha]; norm_num
  · rw [Set.indicator_of_notMem ha]

theorem fALX_nonneg (a : ℝ) (l : Bool) : 0 ≤ fALX a l := by
  cases l
  · rw [fALX_false]; exact mul_nonneg (by norm_num) (pi0X_nonneg a)
  · rw [fALX_true]; exact mul_nonneg (by norm_num) (pi1X_nonneg a)

theorem pi1X_meas : Measurable pi1X :=
  (measurable_const.mul (measurable_id.pow_const _)).indicator measurableSet_Ioo

theorem pi0X_meas : Measurable pi0X := measurable_const.indicator measurableSet_Ioo

theorem fALX_meas : Measurable (Function.uncurry fALX) := by
  have htW : Measurable tW := Measurable.of_discrete
  exact measurable_const.mul
    (((htW.comp measurable_snd).mul (pi1X_meas.comp measurable_fst)).add
      ((measurable_const.sub (htW.comp measurable_snd)).mul (pi0X_meas.comp measurable_fst)))

theorem fAX_meas : Measurable fAX :=
  (fALX_meas.comp (measurable_id.prodMk measurable_const)).add
    (fALX_meas.comp (measurable_id.prodMk measurable_const))

theorem lintegral_fALX_false : ∫⁻ a, ENNReal.ofReal (fALX a false) = ENNReal.ofReal (1 / 2) := by
  have hpt : ∀ a, ENNReal.ofReal (fALX a false)
      = (Set.Ioo (0 : ℝ) 1).indicator (fun _ => ENNReal.ofReal (1 / 2)) a := by
    intro a
    rw [fALX_false, pi0X]
    by_cases ha : a ∈ Set.Ioo (0 : ℝ) 1
    · rw [Set.indicator_of_mem ha, Set.indicator_of_mem ha, mul_one]
    · rw [Set.indicator_of_notMem ha, Set.indicator_of_notMem ha, mul_zero,
        ENNReal.ofReal_zero]
  rw [lintegral_congr hpt, lintegral_indicator_const measurableSet_Ioo, Real.volume_Ioo]
  simp

theorem integral_rpow_half : ∫ x in Set.Ioo (0 : ℝ) 1, x ^ (-(1 / 2 : ℝ)) = 2 := by
  rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le zero_le_one,
    integral_rpow (r := -(1 / 2 : ℝ)) (Or.inl (by norm_num))]
  have e1 : -(1 / 2 : ℝ) + 1 = 1 / 2 := by norm_num
  rw [e1, Real.one_rpow, Real.zero_rpow (by norm_num : (1 / 2 : ℝ) ≠ 0)]
  norm_num

theorem lintegral_fALX_true : ∫⁻ a, ENNReal.ofReal (fALX a true) = ENNReal.ofReal (1 / 2) := by
  have hpt : ∀ a, ENNReal.ofReal (fALX a true)
      = (Set.Ioo (0 : ℝ) 1).indicator
          (fun x => ENNReal.ofReal (1 / 2 * (1 / 2 * x ^ (-(1 / 2 : ℝ))))) a := by
    intro a
    rw [fALX_true, pi1X]
    by_cases ha : a ∈ Set.Ioo (0 : ℝ) 1
    · rw [Set.indicator_of_mem ha, Set.indicator_of_mem ha]
    · rw [Set.indicator_of_notMem ha, Set.indicator_of_notMem ha, mul_zero,
        ENNReal.ofReal_zero]
  have hint : IntegrableOn (fun x : ℝ => 1 / 2 * (1 / 2 * x ^ (-(1 / 2 : ℝ))))
      (Set.Ioo (0 : ℝ) 1) :=
    Integrable.const_mul (Integrable.const_mul
      ((intervalIntegral.integrableOn_Ioo_rpow_iff (s := -(1 / 2 : ℝ)) zero_lt_one).2 (by norm_num)) (1 / 2))
      (1 / 2)
  have hnn : 0 ≤ᵐ[volume.restrict (Set.Ioo (0 : ℝ) 1)]
      fun x : ℝ => 1 / 2 * (1 / 2 * x ^ (-(1 / 2 : ℝ))) :=
    (ae_restrict_iff' measurableSet_Ioo).2 (Filter.Eventually.of_forall fun x hx =>
      mul_nonneg (by norm_num) (mul_nonneg (by norm_num) (Real.rpow_nonneg hx.1.le _)))
  rw [lintegral_congr hpt, lintegral_indicator measurableSet_Ioo,
    ← ofReal_integral_eq_lintegral_ofReal hint hnn, integral_const_mul, integral_const_mul,
    integral_rpow_half]
  norm_num

def QX : Measure (Bool × ℝ) := jointLaw fALX

theorem lintegral_fALX (l : Bool) : ∫⁻ a, ENNReal.ofReal (fALX a l) = ENNReal.ofReal (fLX l) := by
  cases l
  · exact lintegral_fALX_false
  · exact lintegral_fALX_true

theorem QX_map_fst :
    QX.map Prod.fst = Measure.count.withDensity (fun l => ENNReal.ofReal (fLX l)) :=
  jointLaw_map_fst fALX fALX_meas fLX lintegral_fALX

theorem QX_map_snd : QX.map Prod.snd = volume.withDensity (fun a => ENNReal.ofReal (fAX a)) :=
  jointLaw_map_snd fALX fALX_meas fALX_nonneg

instance QX_isProb : IsProbabilityMeasure QX := by
  constructor
  have h1 : QX Set.univ = (QX.map Prod.fst) Set.univ := by
    rw [Measure.map_apply measurable_fst MeasurableSet.univ, Set.preimage_univ]
  rw [h1, QX_map_fst, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    lintegral_count, tsum_fintype, Fintype.sum_bool]
  simp only [fLX]
  rw [← ENNReal.ofReal_add (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2)]
  norm_num

def PX : Measure ΩW := QX.prod unif2

instance PX_isProb : IsProbabilityMeasure PX := by
  unfold PX
  infer_instance

/-- The outcome `Y = sgn V`: `E[Y | L, A] = 0`. -/
def YX (ω : ΩW) : ℝ := sgn ω.2

theorem PX_map_fst : PX.map Prod.fst = QX := by
  rw [PX, Measure.map_fst_prod, measure_univ, one_smul]

theorem PX_map_pair : PX.map (fun ω => (LW ω, AW ω)) = QX := by
  have hfun : (fun ω : ΩW => (LW ω, AW ω)) = Prod.fst := rfl
  rw [hfun, PX_map_fst]

theorem PX_map_L : PX.map LW = Measure.count.withDensity (fun l => ENNReal.ofReal (fLX l)) := by
  have hfun : LW = Prod.fst ∘ (Prod.fst : ΩW → Bool × ℝ) := rfl
  rw [hfun, ← Measure.map_map measurable_fst measurable_fst, PX_map_fst, QX_map_fst]

theorem PX_map_A : PX.map AW = volume.withDensity (fun a => ENNReal.ofReal (fAX a)) := by
  have hfun : AW = Prod.snd ∘ (Prod.fst : ΩW → Bool × ℝ) := rfl
  rw [hfun, ← Measure.map_map measurable_snd measurable_fst, PX_map_fst, QX_map_snd]

theorem fAX_pos_mem {a : ℝ} (h : 0 < fAX a) : a ∈ Set.Ioo (0 : ℝ) 1 := by
  by_contra hn
  have h0 : fAX a = 0 := by
    rw [fAX, fALX_true, fALX_false, pi1X, pi0X, Set.indicator_of_notMem hn,
      Set.indicator_of_notMem hn]
    ring
  linarith

/-- **Kennedy et al.'s Assumption 2 holds** at the counterexample:
`π(a | l) ≥ 1/2` on the support `(0, 1)` of `ϖ`. -/
theorem posX : ∀ a l, 0 < fAX a → 1 / 2 * fLX l ≤ fALX a l := by
  intro a l ha
  have hm := fAX_pos_mem ha
  cases l
  · rw [fALX_false, pi0X, Set.indicator_of_mem hm, fLX]
    norm_num
  · rw [fALX_true, pi1X, Set.indicator_of_mem hm, fLX]
    have h1 : 1 ≤ a ^ (-(1 / 2 : ℝ)) :=
      Real.one_le_rpow_of_pos_of_le_one_of_nonpos hm.1 hm.2.le (by norm_num)
    linarith

theorem Y_L2_X : MemLp YX 2 PX :=
  MemLp.of_bound (measurable_sgn.comp measurable_snd).aestronglyMeasurable 1
    (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact (abs_sgn ω.2).le)

theorem nuis_X : PX[YX | mObs] =ᵐ[PX] fun ω => mX (AW ω) (LW ω) := by
  have hfun : YX = fun ω : ΩW => (fun _ : Bool × ℝ => (0 : ℝ)) ω.1 + sgn ω.2 := by
    funext ω
    simp [YX]
  rw [hfun]
  exact nuis_generic QX (fun _ => 0) measurable_const 0 (fun _ => by simp)

theorem TLX_zero (l : Bool) : TL fAX mX l = 0 := by
  simp [TL, mX]

theorem TAX_zero (a : ℝ) : TA Measure.count fLX mX a = 0 := by
  simp [TA, mX]

/-- **The weaker premise set holds** at the counterexample law. -/
theorem weak_X : WeakDoseLaw mObs PX Measure.count AW LW YX fAX fLX fALX mX where
  le := mObs_le
  A_meas := AW_meas
  L_meas := LW_meas
  fA_meas := fAX_meas
  fL_meas := Measurable.of_discrete
  fAL_meas := fALX_meas
  m_meas := measurable_const
  fA_nonneg := fun a => add_nonneg (fALX_nonneg a true) (fALX_nonneg a false)
  fL_nonneg := fun _ => by norm_num [fLX]
  fAL_nonneg := fALX_nonneg
  law := PX_map_pair
  lawA := PX_map_A
  lawL := PX_map_L
  pos := ⟨1 / 2, by norm_num, posX⟩
  Y_L2 := Y_L2_X
  nuis := nuis_X
  TL_int := fun l => by simp [mX]
  TA_int := fun a => by simp [mX]
  TL_L2 := by
    have e : (fun ω : ΩW => TL fAX mX (LW ω)) = fun _ => 0 := funext fun ω => TLX_zero _
    rw [e]; exact memLp_const 0
  TA_L2 := by
    have e : (fun ω : ΩW => TA Measure.count fLX mX (AW ω)) = fun _ => 0 :=
      funext fun ω => TAX_zero _
    rw [e]; exact memLp_const 0

/-- **The residual block is NOT square integrable** at the counterexample:
`E[W(A, L)²] ≥ ∫_0^1 ϖ(a)²/2 da = ∞`, because `ϖ ≥ a^{-1/2}/4` on `(0, 1)`. -/
theorem residual_not_L2_X :
    ¬ MemLp (fun ω => weightAt fAX fLX fALX AW LW ω * (YX ω - regAt mX AW LW ω)) 2 PX := by
  intro hR
  have hpair : Measurable (fun ω : ΩW => (LW ω, AW ω)) := LW_meas₀.prodMk AW_meas₀
  have hG : Measurable (fun p : Bool × ℝ => weight fAX fLX fALX p.2 p.1 ^ 2) :=
    ((measurable_weight fAX_meas Measurable.of_discrete fALX_meas).comp measurable_swap).pow_const 2
  have h1 := hR.integrable_sq
  have h2 : Integrable (fun ω : ΩW => weight fAX fLX fALX (AW ω) (LW ω) ^ 2) PX := by
    refine h1.congr (Filter.Eventually.of_forall fun ω => ?_)
    have hss := sgn_mul_self ω.2
    have hs2 : sgn ω.2 ^ 2 = 1 := by rw [sq]; exact hss
    simp only [weightAt, regAt, mX, YX, sub_zero]
    rw [mul_pow, hs2, mul_one]
  have h3 : Integrable (fun p : Bool × ℝ => weight fAX fLX fALX p.2 p.1 ^ 2) QX := by
    rw [← PX_map_pair]
    exact (integrable_map_measure hG.aestronglyMeasurable hpair.aemeasurable).2 h2
  have hd : Measurable (fun p : Bool × ℝ => ENNReal.ofReal (fALX p.2 p.1)) :=
    ENNReal.measurable_ofReal.comp (fALX_meas.comp measurable_swap)
  have h4 : Integrable (fun p : Bool × ℝ => fALX p.2 p.1 * weight fAX fLX fALX p.2 p.1 ^ 2)
      (Measure.count.prod volume) := by
    have := (integrable_withDensity_iff_integrable_smul' hd
      (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)).1 h3
    refine this.congr (Filter.Eventually.of_forall fun p => ?_)
    show (ENNReal.ofReal (fALX p.2 p.1)).toReal • weight fAX fLX fALX p.2 p.1 ^ 2
      = fALX p.2 p.1 * weight fAX fLX fALX p.2 p.1 ^ 2
    rw [smul_eq_mul, ENNReal.toReal_ofReal (fALX_nonneg _ _)]
  have h5 : Integrable (fun a : ℝ => fALX a false * weight fAX fLX fALX a false ^ 2) volume :=
    Measure.ae_count_iff.1 h4.prod_right_ae false
  have h6 : IntegrableOn (fun a : ℝ => a ^ (-1 : ℝ)) (Set.Ioo (0 : ℝ) 1) := by
    refine Integrable.mono' (Integrable.const_mul h5.integrableOn 32)
      (measurable_id.pow_const _).aestronglyMeasurable ?_
    refine (ae_restrict_iff' measurableSet_Ioo).2 (Filter.Eventually.of_forall fun a ha => ?_)
    have hapos : 0 < a := ha.1
    have e0 : fALX a false = 1 / 2 := by
      rw [fALX_false, pi0X, Set.indicator_of_mem ha]; ring
    have e1 : fALX a true = 1 / 2 * (1 / 2 * a ^ (-(1 / 2 : ℝ))) := by
      rw [fALX_true, pi1X, Set.indicator_of_mem ha]
    have ew : weight fAX fLX fALX a false = fAX a := by
      rw [weight, e0, fLX, mul_div_assoc, div_self (by norm_num : (1 / 2 : ℝ) ≠ 0), mul_one]
    have hr : (a ^ (-(1 / 2 : ℝ))) ^ 2 = a ^ (-1 : ℝ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hapos.le]
      norm_num
    have hx : 0 ≤ a ^ (-(1 / 2 : ℝ)) := Real.rpow_nonneg hapos.le _
    have hf : fAX a = 1 / 2 * (1 / 2 * a ^ (-(1 / 2 : ℝ))) + 1 / 2 := by
      rw [fAX, e1, e0]
    rw [Real.norm_eq_abs, abs_of_nonneg (Real.rpow_nonneg hapos.le _), ew, e0, hf, ← hr]
    nlinarith [hx]
  have h7 := (intervalIntegral.integrableOn_Ioo_rpow_iff zero_lt_one).1 h6
  norm_num at h7

/-- **The insufficiency theorem.** A law satisfying the WHOLE weaker premise set
(Kennedy et al.'s Assumption 2 on the support, an `L²` -- indeed bounded --
outcome, the regression identity, everywhere-finite cross sections, and
`T_L(L), T_A(A) ∈ L²`) at which the residual block, hence the candidate, is NOT
square integrable. The same law violates domination and has an unbounded
marginal density `ϖ` -- the one field of `DoseLaw` it lacks. -/
theorem weak_hypotheses_insufficient :
    WeakDoseLaw mObs PX Measure.count AW LW YX fAX fLX fALX mX
      ∧ ¬ MemLp (fun ω => weightAt fAX fLX fALX AW LW ω * (YX ω - regAt mX AW LW ω)) 2 PX
      ∧ ¬ MemLp (candidateRaw Measure.count fAX fLX fALX mX AW LW YX
          (2 * target Measure.count fAX fLX mX)) 2 PX
      ∧ (¬ ∃ M : ℝ, ∀ a l, fAX a * fLX l ≤ M * fALX a l)
      ∧ (¬ ∃ B : ℝ, ∀ a, fAX a ≤ B) := by
  have hnobdd : ¬ ∃ B : ℝ, ∀ a, fAX a ≤ B := fun hB =>
    residual_not_L2_X ((weak_X.toDoseLaw hB).weighted_residual.1)
  have hnodom : ¬ ∃ M : ℝ, ∀ a l, fAX a * fLX l ≤ M * fALX a l := by
    rintro ⟨M, hM⟩
    apply residual_not_L2_X
    have hWm : StronglyMeasurable[mObs] (weightAt fAX fLX fALX AW LW) :=
      ((measurable_weight weak_X.fA_meas weak_X.fL_meas weak_X.fAL_meas).comp
        (weak_X.A_meas.prodMk weak_X.L_meas)).stronglyMeasurable
    have hRy : StronglyMeasurable[mObs] (regAt mX AW LW) :=
      (weak_X.m_meas.comp (weak_X.A_meas.prodMk weak_X.L_meas)).stronglyMeasurable
    exact (weighted_residual_memLp_and_mean_zero (mS := mObs) mObs_le hWm
      (Filter.Eventually.of_forall fun ω =>
        abs_weight_le weak_X.fA_nonneg weak_X.fL_nonneg weak_X.fAL_nonneg hM (AW ω) (LW ω))
      hRy Y_L2_X nuis_X).1
  refine ⟨weak_X, residual_not_L2_X, ?_, hnodom, hnobdd⟩
  have htarget : target Measure.count fAX fLX mX = 0 := by simp [target, mX]
  have e : candidateRaw Measure.count fAX fLX fALX mX AW LW YX
      (2 * target Measure.count fAX fLX mX)
      = fun ω => weightAt fAX fLX fALX AW LW ω * (YX ω - regAt mX AW LW ω) := by
    funext ω
    simp only [candidateRaw, TLX_zero, TAX_zero, htarget]
    ring
  rw [e]
  exact residual_not_L2_X

/-- **The counterexample law violates `varpi_bdd`**: its marginal treatment density
`ϖ(a) = 1/2 + a^{-1/2}/4` on `(0, 1)` is unbounded. -/
theorem weak_X_violates_varpi_bdd : ¬ ∃ K : ℝ, ∀ a, fAX a ≤ K :=
  weak_hypotheses_insufficient.2.2.2.2

end

#print axioms mutant_fails
#print axioms frozen_mean_zero
#print axioms frozen_fails
#print axioms dropTA_fails
#print axioms dropTL_fails
#print axioms swap_fails
#print axioms support_volume_le
#print axioms not_full_support
#print axioms integral_lin
#print axioms lintegral_piW
#print axioms witness_doseLaw
#print axioms witness_kennedy
#print axioms nuis_generic
#print axioms weightW_not_ae_const
#print axioms weight_sq_of_indep
#print axioms AW_LW_dependent
#print axioms TAW_not_ae_const
#print axioms TLW_not_ae_const
#print axioms TLW_ne_TAW
#print axioms targetW_pos
#print axioms candidateW_not_ae_zero
#print axioms hypotheses_satisfiable
#print axioms weight_pinned
#print axioms dropped_weight_fails
#print axioms audit_mutations_fail
#print axioms toDomDoseLaw
#print axioms cauchy_domDoseLaw
#print axioms cauchy_not_doseLaw
#print axioms kennedy_strictly_stronger_than_dom
#print axioms gaussian_mixture_violates_domination
#print axioms WeakDoseLaw.toDoseLaw
#print axioms weak_X
#print axioms residual_not_L2_X
#print axioms weak_hypotheses_insufficient
#print axioms weak_X_violates_varpi_bdd

end AutoEIF.StochasticDoseResponseWitness
