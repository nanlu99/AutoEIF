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
