-- ShiftedPolicyMean.lean VERBATIM (+1 import), then the witness; tests/test_shifted_policy_mean.py checks the inclusion byte for byte.
/-
# The analytic core of the continuous shifted-policy mean

Díaz, Williams, Hoffman & Schenck (2023), Theorem 2 case (ii), at `τ = 1`, for
the additive shift `d(a, l) = a + δ` on a **real** exposure. With `O = (L, A, Y)`,
`A ∈ ℝ`, `m(a, l) = E[Y | A = a, L = l]` and `f(a, l)` the joint density of
`(A, L)` with respect to `λ ⊗ ν` (Lebesgue on the exposure, a σ-finite measure
`ν` on the covariate space, counting measure for a discrete `L`):

    θ = E[m(A + δ, L)] = ∫∫ m(a, l) f(a − δ, l) da dν(l),
    r(a, l) = f(a − δ, l) / f(a, l),
    φ = r(A, L)(Y − m(A, L)) + m(A + δ, L) − θ.

The translation's Jacobian is one (`|b'| = 1` in Assumption 4 with a single
piece), so no Jacobian factor appears anywhere below; a policy that is not
volume preserving would need a different contract.

## The hypotheses (`ShiftLaw`, §4), all about the law

`mSub ≤ m₀` with `A`, `L` `mSub`-measurable (`σ(A, L)` intended); `f`, `m`
jointly measurable, `f ≥ 0`; **the law of `(L, A)` is `(ν ⊗ λ).withDensity f`**;
**domination** `∃ M, ∀ a l, f(a − δ, l) ≤ M f(a, l)`; `Y ∈ L²`; and
`E[Y | mSub] = m(A, L)`. `δ` is any real number. `[IsProbabilityMeasure P]`
and `[SFinite ν]` are instance arguments. `Y` needs no density.

## What is proved here, from those hypotheses alone

* `measurePreserving_shiftMap`, `map_shiftMap_withDensity`, `ShiftLaw.map_shifted`
  -- **the translation identity**: Lebesgue measure is translation invariant, so
  if `(L, A)` has density `f(a, l)` then `(L, A + δ)` has density `f(a − δ, l)`.
  `ShiftLaw.regShift_integral_eq_target` is its consequence
  `E[m(A + δ, L)] = ∫∫ m(a, l) f(a − δ, l) da dν(l)` -- the change of variables,
  proved, with the right-hand side in the iterated form the compiler lowered;
* `ratio_mul_density`, `ShiftLaw.exists_ratio_bound` -- the ratio is **well
  defined** (`r·f = f(· − δ)` everywhere, never the junk value of a division by
  zero) and **bounded** (by `max M 0`), both derived from domination;
* `ShiftLaw.map_shifted_le` -- domination at the level of laws:
  `law(L, A + δ) ≤ M · law(L, A)`;
* `ShiftLaw.weighted_residual` -- `r(Y − m)` is `L²` with mean zero, by
  `E[Y | mSub] = m(A, L)`;
* `ShiftLaw.regShift_memLp` -- **the shifted regression is `L²`**, DERIVED (not
  assumed) from domination of laws and conditional Jensen;
* `ShiftLaw.hRepr_integral`, `ShiftLaw.candidateRaw_integral_target`,
  `ShiftLaw.centring_constant_unique` -- `E[K] = θ`, centring, and the constant
  pinned by an IFF to the compiled target;
* `ShiftLaw.representation` -- representation against the compiled kernel;
* `ShiftLaw.integral_ratio_weighted`, `ShiftLaw.target_eq_ipw`,
  `ShiftLaw.integral_ratioAt_eq_one` -- the ratio is the RIGHT one: re-weighting
  by `r` is shifting by `+δ`;
* `ShiftLaw.zero_shift_candidate_ae_eq` -- the `δ = 0` reduction: the candidate
  is a.s. `Y − E[Y]`;
* `ShiftLaw.ae_density_pos`, `ShiftLaw.candidateRaw_ae_eq_single_fraction` --
  a.s. `f(A, L) > 0`, so the single fraction the derivation prints equals the
  split form here ALMOST SURELY (and only almost surely);
* §6, `shifted_policy_mean_isEIF` -- the StatLean adapter: the candidate is the
  efficient influence function of `⟪hRepr, ·⟫` on the full tangent space.

## Scope -- `docs/trust-model.md`

`hRepr` is the compiled derivative's representer (route `shifted_policy_mean`,
`docs/formal-verification.md`); Lean verification begins there
and nothing here re-proves that it is the Gâteaux derivative of `θ`.
(`ShiftLaw.compiled_shift_term` proves the one step of that derivation the
translation acts on, as optional information; nothing depends on it.)
No hypothesis mentions an influence function, a candidate, a tangent space or
efficiency.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.Probability.Distributions.Cauchy

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.ShiftedPolicyMean

noncomputable section

/-! ## §1 Generic analytic lemmas

Restated from `TransportedMediation.lean` (a certificate inlines this file's text,
so it has to stand alone).
They are statements about a measure, a sub-σ-algebra and real functions; none
of them knows what a policy is. -/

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

/-! ## §2 The intervention density ratio

Real algebra only. The domination hypothesis `f(a − δ, l) ≤ M·f(a, l)` is the
quantitative form of Díaz et al.'s Assumption 1 (positivity) for this policy:
it says the post-intervention density is dominated by the observed one, so in
particular `f(a, l) = 0` forces `f(a − δ, l) = 0` -- the shift never moves mass
off the support. Everything about the ratio is DERIVED from it. -/

section Ratio

variable {ι : Type*}

/-- The intervention density ratio `r(a, l) = f(a − δ, l) / f(a, l)`; the
covariate marginal cancels, so this is `g(a − δ | l) / g(a | l)`. -/
noncomputable def ratio (δ : ℝ) (f : ℝ → ι → ℝ) (a : ℝ) (l : ι) : ℝ :=
  f (a - δ) l / f a l

/-- Domination forces the shifted density to vanish wherever the density does. -/
theorem shifted_eq_zero_of_eq_zero {δ M : ℝ} {f : ℝ → ι → ℝ}
    (hf0 : ∀ a l, 0 ≤ f a l) (hdom : ∀ a l, f (a - δ) l ≤ M * f a l)
    {a : ℝ} {l : ι} (h : f a l = 0) : f (a - δ) l = 0 := by
  have h1 := hdom a l
  rw [h, mul_zero] at h1
  exact le_antisymm h1 (hf0 _ _)

/-- **The ratio is well defined**: it solves `r(a,l)·f(a,l) = f(a − δ, l)` at
EVERY point, including where `f(a, l) = 0` (there both sides vanish, by
domination), rather than being the junk value of a division by zero. -/
theorem ratio_mul_density {δ M : ℝ} {f : ℝ → ι → ℝ}
    (hf0 : ∀ a l, 0 ≤ f a l) (hdom : ∀ a l, f (a - δ) l ≤ M * f a l)
    (a : ℝ) (l : ι) : ratio δ f a l * f a l = f (a - δ) l := by
  by_cases h : f a l = 0
  · rw [h, mul_zero, shifted_eq_zero_of_eq_zero hf0 hdom h]
  · rw [ratio, div_mul_cancel₀ _ h]

theorem ratio_nonneg {δ : ℝ} {f : ℝ → ι → ℝ} (hf0 : ∀ a l, 0 ≤ f a l)
    (a : ℝ) (l : ι) : 0 ≤ ratio δ f a l :=
  div_nonneg (hf0 _ _) (hf0 _ _)

/-- **Domination ⟹ a bounded ratio**, `0 ≤ r ≤ max M 0`, everywhere. -/
theorem ratio_le {δ M : ℝ} {f : ℝ → ι → ℝ}
    (hf0 : ∀ a l, 0 ≤ f a l) (hdom : ∀ a l, f (a - δ) l ≤ M * f a l)
    (a : ℝ) (l : ι) : ratio δ f a l ≤ max M 0 := by
  rcases (hf0 a l).lt_or_eq with hpos | hzero
  · rw [ratio, div_le_iff₀ hpos]
    calc f (a - δ) l ≤ M * f a l := hdom a l
      _ ≤ max M 0 * f a l := mul_le_mul_of_nonneg_right (le_max_left _ _) hpos.le
  · rw [ratio, ← hzero, div_zero]
    exact le_max_right _ _

theorem abs_ratio_le {δ M : ℝ} {f : ℝ → ι → ℝ}
    (hf0 : ∀ a l, 0 ≤ f a l) (hdom : ∀ a l, f (a - δ) l ≤ M * f a l)
    (a : ℝ) (l : ι) : |ratio δ f a l| ≤ max M 0 := by
  rw [abs_of_nonneg (ratio_nonneg hf0 a l)]
  exact ratio_le hf0 hdom a l

theorem measurable_ratio [MeasurableSpace ι] {δ : ℝ} {f : ℝ → ι → ℝ}
    (hf : Measurable (Function.uncurry f)) :
    Measurable (Function.uncurry (ratio δ f)) := by
  have h1 : Measurable (fun p : ℝ × ι => f (p.1 - δ) p.2) :=
    hf.comp ((measurable_fst.sub_const δ).prodMk measurable_snd)
  exact h1.div hf

end Ratio

/-! ## §3 The translation on `ν ⊗ λ`

`λ` is Lebesgue measure on the whole line, so `a ↦ a + c` preserves it, and with
`ν` on the covariate the product measure is preserved by `(l, a) ↦ (l, a + c)`.
This is the ONLY place the continuity of the exposure enters, and it is where
`|b'| = 1` lives: a translation has Jacobian one. -/

section Translation

variable {ι : Type*} [MeasurableSpace ι]

/-- The translation `(l, a) ↦ (l, a + c)`. -/
noncomputable def shiftMap (c : ℝ) : ι × ℝ → ι × ℝ := fun p => (p.1, p.2 + c)

theorem measurable_shiftMap (c : ℝ) : Measurable (shiftMap (ι := ι) c) :=
  measurable_fst.prodMk (measurable_snd.add_const c)

/-- The translation as a measurable equivalence (its inverse is the translation
by `−c`). -/
noncomputable def shiftEquiv (c : ℝ) : ι × ℝ ≃ᵐ ι × ℝ :=
  MeasurableEquiv.prodCongr (MeasurableEquiv.refl ι) (MeasurableEquiv.addRight c)

theorem measurableEmbedding_shiftMap (c : ℝ) :
    MeasurableEmbedding (shiftMap (ι := ι) c) :=
  (shiftEquiv c).measurableEmbedding

variable (ν : Measure ι) [SFinite ν]

/-- **Translation invariance of Lebesgue measure, on the product.** -/
theorem measurePreserving_shiftMap (c : ℝ) :
    MeasurePreserving (shiftMap (ι := ι) c) (ν.prod volume) (ν.prod volume) :=
  (MeasurePreserving.id ν).prod (measurePreserving_add_right volume c)

theorem lintegral_comp_shiftMap (c : ℝ) (G : ι × ℝ → ℝ≥0∞) :
    ∫⁻ p, G (shiftMap c p) ∂(ν.prod volume) = ∫⁻ p, G p ∂(ν.prod volume) :=
  (measurePreserving_shiftMap ν c).lintegral_comp_emb (measurableEmbedding_shiftMap c) G

theorem integral_comp_shiftMap (c : ℝ) (G : ι × ℝ → ℝ) :
    ∫ p, G (shiftMap c p) ∂(ν.prod volume) = ∫ p, G p ∂(ν.prod volume) :=
  (measurePreserving_shiftMap ν c).integral_comp (measurableEmbedding_shiftMap c) G

/-- **The change of variables, at the level of laws.** If a law has density `F`
with respect to `ν ⊗ λ`, its image under the translation by `c` has density
`F(l, a − c)`. No integrability is needed: this is an identity of measures. -/
theorem map_shiftMap_withDensity (c : ℝ) (F : ι × ℝ → ℝ≥0∞) :
    ((ν.prod volume).withDensity F).map (shiftMap c)
      = (ν.prod volume).withDensity (fun p => F (shiftMap (-c) p)) := by
  ext S hS
  rw [Measure.map_apply (measurable_shiftMap c) hS,
    withDensity_apply _ (measurable_shiftMap c hS), withDensity_apply _ hS,
    ← lintegral_indicator (measurable_shiftMap c hS), ← lintegral_indicator hS,
    ← lintegral_comp_shiftMap ν c (S.indicator fun p => F (shiftMap (-c) p))]
  congr 1
  funext p
  by_cases hp : shiftMap c p ∈ S
  · rw [Set.indicator_of_mem (show p ∈ shiftMap c ⁻¹' S from hp),
      Set.indicator_of_mem hp]
    simp [shiftMap]
  · rw [Set.indicator_of_notMem (show p ∉ shiftMap c ⁻¹' S from hp),
      Set.indicator_of_notMem hp]

end Translation

/-! ## §4 The hypotheses, and the objects (estimand, representer, candidate) -/

/-- **The hypotheses**, all about the law of `O = (L, A, Y)` under `P` and the
symbols `f`, `m` the derivation registered; none mentions a candidate, an
influence function, a tangent space or efficiency.

* `mSub` is the conditioning σ-algebra; `σ(A, L)` is the intended instance, and
  quantifying over it only strengthens the statement.
* `law`: the law of `(L, A)` has density `f(a, l)` with respect to `ν ⊗ λ` --
  `λ` Lebesgue measure on the WHOLE real line. `f` is a fixed jointly measurable
  nonnegative version.
* `dom`: domination, some `M` with `f(a − δ, l) ≤ M f(a, l)` for every `(a, l)`
  -- the quantitative form of positivity for the shift (see §2): the
  post-intervention density is dominated by the observed one. Stated for the
  chosen version everywhere; a `λ ⊗ ν`-a.e. version can be modified on a
  shift-invariant null set to satisfy it everywhere.
* `Y_L2`: `E[Y²] < ∞`.
* `nuis`: `E[Y | mSub] = m(A, L)`, `m` a fixed jointly measurable version of the
  regression.

`δ` is any real number: positive, negative or zero. -/
structure ShiftLaw {Ω : Type*} (mSub : MeasurableSpace Ω) {m₀ : MeasurableSpace Ω}
    (P : Measure[m₀] Ω) {ι : Type*} [MeasurableSpace ι] (ν : Measure ι) (δ : ℝ)
    (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) (f m : ℝ → ι → ℝ) : Prop where
  le : mSub ≤ m₀
  A_meas : Measurable[mSub] A
  L_meas : Measurable[mSub] L
  f_meas : Measurable (Function.uncurry f)
  m_meas : Measurable (Function.uncurry m)
  f_nonneg : ∀ a l, 0 ≤ f a l
  law : P.map (fun ω => (L ω, A ω))
    = (ν.prod volume).withDensity (fun p => ENNReal.ofReal (f p.2 p.1))
  dom : ∃ M : ℝ, ∀ a l, f (a - δ) l ≤ M * f a l
  Y_L2 : MemLp Y 2 P
  nuis : P[Y | mSub] =ᵐ[P] fun ω => m (A ω) (L ω)

section Objects

variable {Ω : Type*} {ι : Type*}

/-- `r(A, L)`. -/
noncomputable def ratioAt (δ : ℝ) (f : ℝ → ι → ℝ) (A : Ω → ℝ) (L : Ω → ι) : Ω → ℝ :=
  fun ω => ratio δ f (A ω) (L ω)

/-- `m(A, L)`. -/
def regAt (m : ℝ → ι → ℝ) (A : Ω → ℝ) (L : Ω → ι) : Ω → ℝ :=
  fun ω => m (A ω) (L ω)

/-- `m(A + δ, L)`. -/
noncomputable def regShift (δ : ℝ) (m : ℝ → ι → ℝ) (A : Ω → ℝ) (L : Ω → ι) : Ω → ℝ :=
  fun ω => m (A ω + δ) (L ω)

/-- **The estimand, in the form the DSL states and the compiler lowered**:
`θ = ∫_L ∫_A m(a, l) f(a − δ, l) da dν(l)` (inner integral over the exposure,
outer over the covariate). `regShift_integral_eq_target` proves it is
`E[m(A + δ, L)]`. -/
noncomputable def target [MeasurableSpace ι] (ν : Measure ι) (δ : ℝ) (f m : ℝ → ι → ℝ) : ℝ :=
  ∫ l, ∫ a, m a l * f (a - δ) l ∂volume ∂ν

/-- **The compiled derivative's representer**:
`K(y, a, l) = r(a, l)(y − m(a, l)) + m(a + δ, l)`. Taken as given: the
compiled derivative is the starting point (`docs/trust-model.md`). -/
noncomputable def hRepr (δ : ℝ) (f m : ℝ → ι → ℝ) (A : Ω → ℝ) (L : Ω → ι) (Y : Ω → ℝ) :
    Ω → ℝ :=
  fun ω => ratioAt δ f A L ω * (Y ω - regAt m A L ω) + regShift δ m A L ω

/-- **The candidate**, with a free centring constant `θ`. -/
noncomputable def candidateRaw (δ : ℝ) (f m : ℝ → ι → ℝ) (A : Ω → ℝ) (L : Ω → ι)
    (Y : Ω → ℝ) (θ : ℝ) : Ω → ℝ :=
  fun ω => ratioAt δ f A L ω * (Y ω - regAt m A L ω) + regShift δ m A L ω - θ

/-- `K − φ = θ`, a constant. -/
theorem hRepr_sub_candidateRaw (δ : ℝ) (f m : ℝ → ι → ℝ) (A : Ω → ℝ) (L : Ω → ι)
    (Y : Ω → ℝ) (θ : ℝ) (ω : Ω) :
    hRepr δ f m A L Y ω - candidateRaw δ f m A L Y θ ω = θ := by
  simp [hRepr, candidateRaw]

end Objects

/-! ## §5 What the hypotheses imply

The sub-σ-algebra is declared BEFORE the ambient `m₀`, so instance search for
the sample space's σ-algebra (in `P.map`, `CandidateIF P`, …) finds `m₀`. -/

section Law

variable {Ω : Type*} {mSub m₀ : MeasurableSpace Ω} {ι : Type*} [MeasurableSpace ι]
  {P : Measure[m₀] Ω} {ν : Measure ι} {δ : ℝ} {A : Ω → ℝ} {L : Ω → ι} {Y : Ω → ℝ}
  {f m : ℝ → ι → ℝ}

namespace ShiftLaw

theorem A_meas₀ (h : ShiftLaw mSub P ν δ A L Y f m) : Measurable A :=
  h.A_meas.mono h.le le_rfl

theorem L_meas₀ (h : ShiftLaw mSub P ν δ A L Y f m) : Measurable L :=
  h.L_meas.mono h.le le_rfl

theorem pair_meas (h : ShiftLaw mSub P ν δ A L Y f m) :
    Measurable (fun ω => (L ω, A ω)) :=
  h.L_meas₀.prodMk h.A_meas₀

theorem shiftedPair_meas (h : ShiftLaw mSub P ν δ A L Y f m) :
    Measurable (fun ω => (L ω, A ω + δ)) :=
  h.L_meas₀.prodMk (h.A_meas₀.add_const δ)

theorem dens_meas (h : ShiftLaw mSub P ν δ A L Y f m) (c : ℝ) :
    Measurable (fun p : ι × ℝ => ENNReal.ofReal (f (p.2 - c) p.1)) :=
  ENNReal.measurable_ofReal.comp
    (h.f_meas.comp ((measurable_snd.sub_const c).prodMk measurable_fst))

theorem ratioAt_sm (h : ShiftLaw mSub P ν δ A L Y f m) :
    StronglyMeasurable[mSub] (ratioAt δ f A L) :=
  ((measurable_ratio (δ := δ) h.f_meas).comp (h.A_meas.prodMk h.L_meas)).stronglyMeasurable

theorem regAt_sm (h : ShiftLaw mSub P ν δ A L Y f m) :
    StronglyMeasurable[mSub] (regAt m A L) :=
  (h.m_meas.comp (h.A_meas.prodMk h.L_meas)).stronglyMeasurable

theorem regShift_meas (h : ShiftLaw mSub P ν δ A L Y f m) :
    Measurable (regShift δ m A L) :=
  h.m_meas.comp ((h.A_meas₀.add_const δ).prodMk h.L_meas₀)

/-- **The ratio is well defined**, at every point: `r(a, l)·f(a, l) = f(a − δ, l)`. -/
theorem ratio_mul_density' (h : ShiftLaw mSub P ν δ A L Y f m) (a : ℝ) (l : ι) :
    ratio δ f a l * f a l = f (a - δ) l := by
  obtain ⟨M, hM⟩ := h.dom
  exact ratio_mul_density h.f_nonneg hM a l

/-- **Domination ⟹ a bounded ratio.** The bound is derived (`max M 0`), not
assumed. -/
theorem exists_ratio_bound (h : ShiftLaw mSub P ν δ A L Y f m) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ a l, |ratio δ f a l| ≤ C := by
  obtain ⟨M, hM⟩ := h.dom
  exact ⟨max M 0, le_max_right _ _, fun a l => abs_ratio_le h.f_nonneg hM a l⟩

theorem exists_ratioAt_bound (h : ShiftLaw mSub P ν δ A L Y f m) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ ω, |ratioAt δ f A L ω| ≤ C := by
  obtain ⟨C, hC0, hC⟩ := h.exists_ratio_bound
  exact ⟨C, hC0, fun ω => hC _ _⟩

/-- `r(A, L) ∈ L²` (indeed `L^∞`). -/
theorem ratioAt_memLp (h : ShiftLaw mSub P ν δ A L Y f m) [IsProbabilityMeasure P] :
    MemLp (ratioAt δ f A L) 2 P := by
  obtain ⟨C, -, hC⟩ := h.exists_ratioAt_bound
  exact MemLp.of_bound (h.ratioAt_sm.mono h.le).aestronglyMeasurable C
    (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hC ω)

/-- **Almost surely the density at the observation is positive.** Derived from
the law: the set `{f ≤ 0}` has `f·(ν ⊗ λ)`-mass zero. A certificate uses this to
move between the single-fraction form `(…)/f(A, L)` the derivation prints and the
split form `r(A, L)(Y − m) + …` used here. -/
theorem ae_density_pos (h : ShiftLaw mSub P ν δ A L Y f m) :
    ∀ᵐ ω ∂P, 0 < f (A ω) (L ω) := by
  have hS : MeasurableSet {p : ι × ℝ | f p.2 p.1 ≤ 0} :=
    measurableSet_le (h.f_meas.comp measurable_swap) measurable_const
  have h0 : P.map (fun ω => (L ω, A ω)) {p : ι × ℝ | f p.2 p.1 ≤ 0} = 0 := by
    rw [h.law, withDensity_apply _ hS]
    have hz : Set.EqOn (fun p : ι × ℝ => ENNReal.ofReal (f p.2 p.1)) (fun _ => 0)
        {p : ι × ℝ | f p.2 p.1 ≤ 0} := fun p hp => ENNReal.ofReal_eq_zero.2 hp
    rw [setLIntegral_congr_fun hS hz]
    simp
  rw [Measure.map_apply h.pair_meas hS] at h0
  rw [ae_iff]
  refine measure_mono_null (fun ω hω => ?_) h0
  simp only [Set.mem_setOf_eq, not_lt] at hω
  exact hω

/-- **The translation identity for the observation.** The law of `(L, A + δ)`
has density `f(a − δ, l)` with respect to `ν ⊗ λ`. -/
theorem map_shifted (h : ShiftLaw mSub P ν δ A L Y f m) [SFinite ν] :
    P.map (fun ω => (L ω, A ω + δ))
      = (ν.prod volume).withDensity (fun p => ENNReal.ofReal (f (p.2 - δ) p.1)) := by
  have hcomp : (fun ω => (L ω, A ω + δ)) = shiftMap δ ∘ (fun ω => (L ω, A ω)) := rfl
  rw [hcomp, ← Measure.map_map (measurable_shiftMap δ) h.pair_meas, h.law,
    map_shiftMap_withDensity ν δ]
  -- `(shiftMap (-δ) p).2 = p.2 + -δ`, which is `p.2 - δ` definitionally.
  congr 1

/-- **Domination of laws**: `law(L, A + δ) ≤ M · law(L, A)` for a finite `M`. -/
theorem map_shifted_le (h : ShiftLaw mSub P ν δ A L Y f m) [SFinite ν] :
    ∃ c : ℝ≥0∞, c ≠ ∞ ∧
      P.map (fun ω => (L ω, A ω + δ)) ≤ c • P.map (fun ω => (L ω, A ω)) := by
  obtain ⟨M, hM⟩ := h.dom
  refine ⟨ENNReal.ofReal M, ENNReal.ofReal_ne_top, ?_⟩
  have hd0 : Measurable (fun p : ι × ℝ => ENNReal.ofReal (f p.2 p.1)) :=
    ENNReal.measurable_ofReal.comp (h.f_meas.comp measurable_swap)
  rw [h.map_shifted, h.law, ← withDensity_smul _ hd0]
  refine withDensity_mono (Filter.Eventually.of_forall fun p => ?_)
  simp only [Pi.smul_apply, smul_eq_mul]
  rw [← ENNReal.ofReal_mul' (h.f_nonneg _ _)]
  exact ENNReal.ofReal_le_ofReal (hM p.2 p.1)

/-- `m(A, L) ∈ L²`, from conditional Jensen and the regression identity. -/
theorem regAt_memLp (h : ShiftLaw mSub P ν δ A L Y f m) [IsProbabilityMeasure P] :
    MemLp (regAt m A L) 2 P :=
  MemLp.ae_eq h.nuis (h.Y_L2.condExp (m := mSub))

/-- **(ii) The shifted regression is `L²`** -- DERIVED, not assumed:
`E[m(A + δ, L)²] ≤ M · E[m(A, L)²] ≤ M · E[Y²]` by domination of laws. -/
theorem regShift_memLp (h : ShiftLaw mSub P ν δ A L Y f m) [IsProbabilityMeasure P]
    [SFinite ν] : MemLp (regShift δ m A L) 2 P := by
  have hg : Measurable (fun p : ι × ℝ => m p.2 p.1) := h.m_meas.comp measurable_swap
  have h1 : MemLp (fun p : ι × ℝ => m p.2 p.1) 2 (P.map (fun ω => (L ω, A ω))) :=
    (memLp_map_measure_iff hg.aestronglyMeasurable h.pair_meas.aemeasurable).2
      h.regAt_memLp
  obtain ⟨c, hc, hle⟩ := h.map_shifted_le
  have h2 : MemLp (fun p : ι × ℝ => m p.2 p.1) 2 (P.map (fun ω => (L ω, A ω + δ))) :=
    h1.of_measure_le_smul hc hle
  exact (memLp_map_measure_iff hg.aestronglyMeasurable h.shiftedPair_meas.aemeasurable).1 h2

/-- Integrals of functions of `(L, A)` against the law. -/
theorem integral_unshifted (h : ShiftLaw mSub P ν δ A L Y f m) (g : ι × ℝ → ℝ)
    (hg : Measurable g) :
    ∫ ω, g (L ω, A ω) ∂P = ∫ p, f p.2 p.1 * g p ∂(ν.prod volume) := by
  have hd0 : Measurable (fun p : ι × ℝ => ENNReal.ofReal (f p.2 p.1)) :=
    ENNReal.measurable_ofReal.comp (h.f_meas.comp measurable_swap)
  have e1 : ∫ ω, g (L ω, A ω) ∂P = ∫ p, g p ∂(P.map (fun ω => (L ω, A ω))) :=
    (integral_map h.pair_meas.aemeasurable hg.aestronglyMeasurable).symm
  rw [e1, h.law, integral_withDensity_eq_integral_toReal_smul hd0
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
  simp only [smul_eq_mul]
  rw [ENNReal.toReal_ofReal (h.f_nonneg _ _)]

/-- Integrals of functions of `(L, A + δ)`: **the density-ratio form**. -/
theorem integral_shifted (h : ShiftLaw mSub P ν δ A L Y f m) [SFinite ν]
    (g : ι × ℝ → ℝ) (hg : Measurable g) :
    ∫ ω, g (L ω, A ω + δ) ∂P = ∫ p, f (p.2 - δ) p.1 * g p ∂(ν.prod volume) := by
  have e1 : ∫ ω, g (L ω, A ω + δ) ∂P = ∫ p, g p ∂(P.map (fun ω => (L ω, A ω + δ))) :=
    (integral_map h.shiftedPair_meas.aemeasurable hg.aestronglyMeasurable).symm
  rw [e1, h.map_shifted, integral_withDensity_eq_integral_toReal_smul (h.dens_meas δ)
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
  simp only [smul_eq_mul]
  rw [ENNReal.toReal_ofReal (h.f_nonneg _ _)]

/-- **Re-weighting by the ratio IS shifting by `δ`.** For every measurable `g`,
`E[r(A, L) g(L, A)] = E[g(L, A + δ)]`. This is where `r` is shown to be the
right ratio, and it needs no integrability (both sides are the same integral
against `ν ⊗ λ`). -/
theorem integral_ratio_weighted (h : ShiftLaw mSub P ν δ A L Y f m) [SFinite ν]
    (g : ι × ℝ → ℝ) (hg : Measurable g) :
    ∫ ω, ratioAt δ f A L ω * g (L ω, A ω) ∂P = ∫ ω, g (L ω, A ω + δ) ∂P := by
  have hr : Measurable (fun p : ι × ℝ => ratio δ f p.2 p.1 * g p) :=
    ((measurable_ratio (δ := δ) h.f_meas).comp measurable_swap).mul hg
  have e1 := h.integral_unshifted (fun p : ι × ℝ => ratio δ f p.2 p.1 * g p) hr
  have e2 := h.integral_shifted g hg
  calc ∫ ω, ratioAt δ f A L ω * g (L ω, A ω) ∂P
      = ∫ p, f p.2 p.1 * (ratio δ f p.2 p.1 * g p) ∂(ν.prod volume) := e1
    _ = ∫ p, f (p.2 - δ) p.1 * g p ∂(ν.prod volume) := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
        show f p.2 p.1 * (ratio δ f p.2 p.1 * g p) = f (p.2 - δ) p.1 * g p
        rw [← mul_assoc, mul_comm (f p.2 p.1), h.ratio_mul_density']
    _ = ∫ ω, g (L ω, A ω + δ) ∂P := e2.symm

/-- The ratio has mean one: the post-intervention law is a probability law. -/
theorem integral_ratioAt_eq_one (h : ShiftLaw mSub P ν δ A L Y f m)
    [IsProbabilityMeasure P] [SFinite ν] :
    ∫ ω, ratioAt δ f A L ω ∂P = 1 := by
  have e := h.integral_ratio_weighted (fun _ => (1 : ℝ)) measurable_const
  simp only [mul_one] at e
  rw [e]
  simp

/-- **(iii) The translation identity for the estimand.**
`E[m(A + δ, L)] = ∫_L ∫_A m(a, l) f(a − δ, l) da dν(l)`: the substitution
`a ↦ a + δ`, proved (Lebesgue translation invariance,
Jacobian one), with Fubini licensed by the derived integrability. -/
theorem regShift_integral_eq_target (h : ShiftLaw mSub P ν δ A L Y f m)
    [IsProbabilityMeasure P] [SFinite ν] :
    ∫ ω, regShift δ m A L ω ∂P = target ν δ f m := by
  have hg : Measurable (fun p : ι × ℝ => m p.2 p.1) := h.m_meas.comp measurable_swap
  have e1 : ∫ ω, regShift δ m A L ω ∂P
      = ∫ p, f (p.2 - δ) p.1 * m p.2 p.1 ∂(ν.prod volume) :=
    h.integral_shifted (fun p : ι × ℝ => m p.2 p.1) hg
  have i1 : Integrable (regShift δ m A L) P := h.regShift_memLp.integrable (by norm_num)
  have i2 : Integrable (fun p : ι × ℝ => m p.2 p.1) (P.map (fun ω => (L ω, A ω + δ))) :=
    (integrable_map_measure hg.aestronglyMeasurable h.shiftedPair_meas.aemeasurable).2 i1
  rw [h.map_shifted] at i2
  have i3 := (integrable_withDensity_iff_integrable_smul' (h.dens_meas δ)
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)).1 i2
  have i4 : Integrable (fun p : ι × ℝ => m p.2 p.1 * f (p.2 - δ) p.1) (ν.prod volume) := by
    refine i3.congr (Filter.Eventually.of_forall fun p => ?_)
    show (ENNReal.ofReal (f (p.2 - δ) p.1)).toReal • m p.2 p.1 = m p.2 p.1 * f (p.2 - δ) p.1
    rw [smul_eq_mul, ENNReal.toReal_ofReal (h.f_nonneg _ _), mul_comm]
  have e2 := integral_prod (fun p : ι × ℝ => m p.2 p.1 * f (p.2 - δ) p.1) i4
  rw [e1, target]
  calc ∫ p, f (p.2 - δ) p.1 * m p.2 p.1 ∂(ν.prod volume)
      = ∫ p, m p.2 p.1 * f (p.2 - δ) p.1 ∂(ν.prod volume) := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun p => ?_)
        show f (p.2 - δ) p.1 * m p.2 p.1 = m p.2 p.1 * f (p.2 - δ) p.1
        ring
    _ = ∫ l, ∫ a, m a l * f (a - δ) l ∂volume ∂ν := e2

/-- The density-ratio form of the estimand: `θ = E[r(A, L) m(A, L)]`. -/
theorem target_eq_ratio_weighted (h : ShiftLaw mSub P ν δ A L Y f m)
    [IsProbabilityMeasure P] [SFinite ν] :
    target ν δ f m = ∫ ω, ratioAt δ f A L ω * regAt m A L ω ∂P := by
  rw [← h.regShift_integral_eq_target]
  exact (h.integral_ratio_weighted (fun p : ι × ℝ => m p.2 p.1)
    (h.m_meas.comp measurable_swap)).symm

/-- **(i) The weighted residual** `r(A, L)(Y − m(A, L))` is `L²` with mean zero:
`r` is bounded and `mSub`-measurable, and `E[Y | mSub] = m(A, L)`. -/
theorem weighted_residual (h : ShiftLaw mSub P ν δ A L Y f m) [IsProbabilityMeasure P] :
    MemLp (fun ω => ratioAt δ f A L ω * (Y ω - regAt m A L ω)) 2 P
      ∧ ∫ ω, ratioAt δ f A L ω * (Y ω - regAt m A L ω) ∂P = 0 := by
  obtain ⟨C, -, hC⟩ := h.exists_ratioAt_bound
  exact weighted_residual_memLp_and_mean_zero (mS := mSub) h.le h.ratioAt_sm
    (Filter.Eventually.of_forall hC) h.regAt_sm h.Y_L2 h.nuis

/-- **The inverse-weighting identity** `θ = E[r(A, L) Y]`. Not needed for the
centring argument; it is the second place the ratio has to be the right one,
and a dropped ratio (`r ≡ 1`) would make it read `θ = E[Y]`. -/
theorem target_eq_ipw (h : ShiftLaw mSub P ν δ A L Y f m)
    [IsProbabilityMeasure P] [SFinite ν] :
    target ν δ f m = ∫ ω, ratioAt δ f A L ω * Y ω ∂P := by
  obtain ⟨-, hres0⟩ := h.weighted_residual
  have hr2 : MemLp (ratioAt δ f A L) 2 P := h.ratioAt_memLp
  have hrY : Integrable (fun ω => ratioAt δ f A L ω * Y ω) P := hr2.integrable_mul h.Y_L2
  have hrM : Integrable (fun ω => ratioAt δ f A L ω * regAt m A L ω) P :=
    hr2.integrable_mul h.regAt_memLp
  have hsplit :
      ∫ ω, ratioAt δ f A L ω * (Y ω - regAt m A L ω) ∂P
        = (∫ ω, ratioAt δ f A L ω * Y ω ∂P)
          - ∫ ω, ratioAt δ f A L ω * regAt m A L ω ∂P := by
    rw [← integral_sub hrY hrM]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show ratioAt δ f A L ω * (Y ω - regAt m A L ω)
      = ratioAt δ f A L ω * Y ω - ratioAt δ f A L ω * regAt m A L ω
    ring
  rw [hsplit] at hres0
  rw [h.target_eq_ratio_weighted]
  linarith

/-! ### Square integrability, centring, representation -/

/-- The compiled representer is `L²`. -/
theorem hRepr_memLp (h : ShiftLaw mSub P ν δ A L Y f m) [IsProbabilityMeasure P]
    [SFinite ν] : MemLp (hRepr δ f m A L Y) 2 P :=
  h.weighted_residual.1.add h.regShift_memLp

/-- **`E_P[K] = θ`**: the residual block drops by conditional centring, and the
shifted regression integrates to the compiled target by the translation
identity. -/
theorem hRepr_integral (h : ShiftLaw mSub P ν δ A L Y f m) [IsProbabilityMeasure P]
    [SFinite ν] : ∫ ω, hRepr δ f m A L Y ω ∂P = target ν δ f m := by
  have i1 := h.weighted_residual.1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := h.regShift_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  show ∫ ω, (ratioAt δ f A L ω * (Y ω - regAt m A L ω) + regShift δ m A L ω) ∂P
    = target ν δ f m
  rw [integral_add i1 i2, h.weighted_residual.2, zero_add, h.regShift_integral_eq_target]

/-- **(iv-a) `φ_θ ∈ L²`** for every constant `θ`. -/
theorem candidateRaw_memLp (h : ShiftLaw mSub P ν δ A L Y f m) [IsProbabilityMeasure P]
    [SFinite ν] (θ : ℝ) : MemLp (candidateRaw δ f m A L Y θ) 2 P :=
  h.hRepr_memLp.sub (memLp_const θ)

/-- The integral of the candidate is `target − θ`. -/
theorem candidateRaw_integral (h : ShiftLaw mSub P ν δ A L Y f m) [IsProbabilityMeasure P]
    [SFinite ν] (θ : ℝ) :
    ∫ ω, candidateRaw δ f m A L Y θ ω ∂P = target ν δ f m - θ := by
  have hK := h.hRepr_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  show ∫ ω, (hRepr δ f m A L Y ω - θ) ∂P = target ν δ f m - θ
  rw [integral_sub hK (integrable_const θ), h.hRepr_integral]
  simp

/-- **(iv-b) Centring**: with the constant taken to be the compiled target,
`E_P[φ] = 0`. -/
theorem candidateRaw_integral_target (h : ShiftLaw mSub P ν δ A L Y f m)
    [IsProbabilityMeasure P] [SFinite ν] :
    ∫ ω, candidateRaw δ f m A L Y (target ν δ f m) ω ∂P = 0 := by
  rw [h.candidateRaw_integral]
  ring

/-- **The centring constant, pinned.** For a real `θ`, `E_P[φ_θ] = 0` **iff**
`θ` is the compiled target `∫∫ m(a, l) f(a − δ, l) da dν(l)`
(`= E[m(A + δ, L)]`). One copy of the estimand, derived: the intervention is a
fixed known map, so no second copy of the functional appears. -/
theorem centring_constant_unique (h : ShiftLaw mSub P ν δ A L Y f m)
    [IsProbabilityMeasure P] [SFinite ν] (θ : ℝ) :
    ∫ ω, candidateRaw δ f m A L Y θ ω ∂P = 0 ↔ θ = target ν δ f m := by
  rw [h.candidateRaw_integral]
  constructor
  · intro e; linarith
  · intro e; rw [e]; ring

/-- **Representation against the compiled derivative.** For every mean-zero
`s ∈ L²`, `⟪φ_θ, s⟫ = ∫ K·s dP = DΨ[s]`, whatever the constant. -/
theorem representation (h : ShiftLaw mSub P ν δ A L Y f m) [IsProbabilityMeasure P]
    [SFinite ν] (θ : ℝ) (s : Ω → ℝ) (hs2 : MemLp s 2 P) (hs0 : ∫ ω, s ω ∂P = 0) :
    ∫ ω, candidateRaw δ f m A L Y θ ω * s ω ∂P = ∫ ω, hRepr δ f m A L Y ω * s ω ∂P := by
  have hKs : Integrable (fun ω => hRepr δ f m A L Y ω * s ω) P :=
    h.hRepr_memLp.integrable_mul hs2
  have hcs : Integrable (fun ω => θ * s ω) P := (hs2.integrable (by norm_num)).const_mul θ
  have hrw : (fun ω => candidateRaw δ f m A L Y θ ω * s ω)
      = fun ω => hRepr δ f m A L Y ω * s ω - θ * s ω := by
    funext ω; simp only [hRepr, candidateRaw]; ring
  rw [hrw, integral_sub hKs hcs, integral_const_mul, hs0]
  ring

/-- **(iv) The candidate lies in `L²₀(P)`.** -/
theorem candidate_memLp_and_mean_zero (h : ShiftLaw mSub P ν δ A L Y f m)
    [IsProbabilityMeasure P] [SFinite ν] :
    MemLp (candidateRaw δ f m A L Y (target ν δ f m)) 2 P
      ∧ ∫ ω, candidateRaw δ f m A L Y (target ν δ f m) ω ∂P = 0 :=
  ⟨h.candidateRaw_memLp _, h.candidateRaw_integral_target⟩

/-- **The shifted regression does not depend on the version of `m`.** Two
regressions satisfying the hypotheses agree `law(L, A)`-a.e.; by domination of
laws they then agree `law(L, A + δ)`-a.e., i.e. `m(A + δ, L) = m'(A + δ, L)`
`P`-a.s. This is the role of domination in IDENTIFICATION: the shift never
evaluates the regression off the support of `(A, L)`, up to null sets. (For a
shift that moves mass off the support -- a bounded exposure range -- this fails,
and `E[m(A + δ, L)]` would depend on an arbitrary extension of `m`.) -/
theorem regShift_version_free {m' : ℝ → ι → ℝ} (h : ShiftLaw mSub P ν δ A L Y f m)
    (h' : ShiftLaw mSub P ν δ A L Y f m') [SFinite ν] :
    regShift δ m A L =ᵐ[P] regShift δ m' A L := by
  have hS : MeasurableSet {p : ι × ℝ | m p.2 p.1 ≠ m' p.2 p.1} :=
    (_root_.measurableSet_eq_fun (h.m_meas.comp measurable_swap)
      (h'.m_meas.comp measurable_swap)).compl
  have h0 : P.map (fun ω => (L ω, A ω)) {p : ι × ℝ | m p.2 p.1 ≠ m' p.2 p.1} = 0 := by
    rw [Measure.map_apply h.pair_meas hS]
    have hae : ∀ᵐ ω ∂P, m (A ω) (L ω) = m' (A ω) (L ω) := by
      filter_upwards [h.nuis, h'.nuis] with ω e1 e2
      rw [← e1, ← e2]
    rw [ae_iff] at hae
    exact hae
  obtain ⟨c, -, hle⟩ := h.map_shifted_le
  have h1 : P.map (fun ω => (L ω, A ω + δ)) {p : ι × ℝ | m p.2 p.1 ≠ m' p.2 p.1} = 0 := by
    refine le_antisymm ((Measure.le_iff'.1 hle _).trans ?_) (zero_le _)
    rw [Measure.smul_apply, h0, smul_zero]
  rw [Measure.map_apply h.shiftedPair_meas hS] at h1
  rw [Filter.EventuallyEq, ae_iff]
  exact h1

/-- …and so neither does the estimand. -/
theorem target_version_free {m' : ℝ → ι → ℝ} (h : ShiftLaw mSub P ν δ A L Y f m)
    (h' : ShiftLaw mSub P ν δ A L Y f m') [IsProbabilityMeasure P] [SFinite ν] :
    target ν δ f m = target ν δ f m' := by
  rw [← h.regShift_integral_eq_target, ← h'.regShift_integral_eq_target]
  exact integral_congr_ae (h.regShift_version_free h')

/-- **The printed form and the split form agree almost surely.** The derivation
prints the candidate as one fraction over `f(A, L)`; this file uses the split
form `r(A, L)(Y − m) + m(A + δ, L) − θ`. They agree wherever `f(A, L) ≠ 0`,
which is `P`-a.s. (`ae_density_pos`) -- and ONLY almost surely: on the null set
`{f(A, L) = 0}` Lean's `x / 0 = 0` makes the printed form `0` while the split
form is `m(A + δ, L) − θ`. A certificate therefore binds the printed candidate
by an a.e. equality (`CandidateIF.toL2ZeroMean_eq_of_aeEq`), never pointwise. -/
theorem candidateRaw_ae_eq_single_fraction (h : ShiftLaw mSub P ν δ A L Y f m) (θ : ℝ) :
    candidateRaw δ f m A L Y θ =ᵐ[P] fun ω =>
      (Y ω * f (A ω - δ) (L ω) - f (A ω) (L ω) * θ + f (A ω) (L ω) * m (A ω + δ) (L ω)
        - f (A ω - δ) (L ω) * m (A ω) (L ω)) / f (A ω) (L ω) := by
  filter_upwards [h.ae_density_pos] with ω hω
  have hne : f (A ω) (L ω) ≠ 0 := hω.ne'
  have key : f (A ω - δ) (L ω) / f (A ω) (L ω) * f (A ω) (L ω) = f (A ω - δ) (L ω) :=
    div_mul_cancel₀ _ hne
  simp only [candidateRaw, ratioAt, ratio, regAt, regShift]
  rw [eq_div_iff hne]
  linear_combination (Y ω - m (A ω) (L ω)) * key

/-- **The `δ = 0` reduction.** With no shift the ratio is a.s. one, the shifted
regression is the regression, the target is `E[Y]`, and the candidate is a.s.
`Y − E[Y]` -- the influence function of the mean. -/
theorem zero_shift_candidate_ae_eq (h : ShiftLaw mSub P ν 0 A L Y f m)
    [IsProbabilityMeasure P] [SFinite ν] :
    candidateRaw 0 f m A L Y (target ν 0 f m) =ᵐ[P] fun ω => Y ω - ∫ ω', Y ω' ∂P := by
  have ht : target ν 0 f m = ∫ ω, Y ω ∂P := by
    rw [← h.regShift_integral_eq_target]
    have e1 : ∫ ω, regShift 0 m A L ω ∂P = ∫ ω, regAt m A L ω ∂P := by
      refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
      simp [regShift, regAt]
    have e2 : ∫ ω, Y ω ∂P = ∫ ω, (P[Y | mSub]) ω ∂P := (integral_condExp h.le).symm
    rw [e1, e2]
    exact integral_congr_ae h.nuis.symm
  rw [ht]
  filter_upwards [h.ae_density_pos] with ω hω
  simp only [candidateRaw, ratioAt, ratio, regShift, regAt, sub_zero, add_zero]
  rw [div_self hω.ne']
  ring

/-- **Where the translation acts in the compiled derivative** (optional,
informational; nothing depends on it). The compiled derivative's first term
integrates the regression against the perturbation of `f` at `a − δ`; for a
perturbation `s̄(a, l)·f(a, l)` this is
`∫∫ m(a, l) s̄(a − δ, l) f(a − δ, l) = E[m(A + δ, L) s̄(A, L)]` -- the score moved
from `a − δ` back onto the observation by the same translation. -/
theorem compiled_shift_term (h : ShiftLaw mSub P ν δ A L Y f m) [SFinite ν]
    (sbar : ℝ → ι → ℝ) (hs : Measurable (Function.uncurry sbar)) :
    ∫ p, f (p.2 - δ) p.1 * (m p.2 p.1 * sbar (p.2 - δ) p.1) ∂(ν.prod volume)
      = ∫ ω, m (A ω + δ) (L ω) * sbar (A ω) (L ω) ∂P := by
  have hg : Measurable (fun p : ι × ℝ => m p.2 p.1 * sbar (p.2 - δ) p.1) :=
    (h.m_meas.comp measurable_swap).mul
      (hs.comp ((measurable_snd.sub_const δ).prodMk measurable_fst))
  have e := h.integral_shifted (fun p : ι × ℝ => m p.2 p.1 * sbar (p.2 - δ) p.1) hg
  calc ∫ p, f (p.2 - δ) p.1 * (m p.2 p.1 * sbar (p.2 - δ) p.1) ∂(ν.prod volume)
      = ∫ ω, m (A ω + δ) (L ω) * sbar (A ω + δ - δ) (L ω) ∂P := e.symm
    _ = ∫ ω, m (A ω + δ) (L ω) * sbar (A ω) (L ω) ∂P := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
        show m (A ω + δ) (L ω) * sbar (A ω + δ - δ) (L ω)
          = m (A ω + δ) (L ω) * sbar (A ω) (L ω)
        rw [add_sub_cancel_right]

end ShiftLaw

end Law

/-! ## §6 The StatLean adapter (as in `TransportedMediation.lean`) -/

section Certificate

variable {Ω : Type*} {mSub m₀ : MeasurableSpace Ω} {ι : Type*} [MeasurableSpace ι]
  {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {ν : Measure ι} [SFinite ν] {δ : ℝ}
  {A : Ω → ℝ} {L : Ω → ι} {Y : Ω → ℝ} {f m : ℝ → ι → ℝ}

/-- The candidate as a StatLean `CandidateIF`; obligations from §5. -/
noncomputable def candidate (h : ShiftLaw mSub P ν δ A L Y f m) : CandidateIF P where
  raw := candidateRaw δ f m A L Y (target ν δ f m)
  memLp2 := h.candidate_memLp_and_mean_zero.1
  mean_zero := h.candidate_memLp_and_mean_zero.2

/-- **The pathwise derivative** `dθ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def derivCLM (h : ShiftLaw mSub P ν δ A L Y f m)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (h.hRepr_memLp.toLp (hRepr δ f m A L Y))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : ShiftLaw mSub P ν δ A L Y f m) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = h.hRepr_memLp.toLp (hRepr δ f m A L Y)
        - (∫ ω, hRepr δ f m A L Y ω ∂P) • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := h.hRepr_memLp.coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub (h.hRepr_memLp.toLp (hRepr δ f m A L Y))
    ((∫ ω, hRepr δ f m A L Y ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, hRepr δ f m A L Y ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3, h.hRepr_integral]
  simp only [candidate, candidateRaw, hRepr]
  ring

theorem eif_clause (h : ShiftLaw mSub P ν δ A L Y f m) :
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

/-- **Headline.** For a real exposure shifted by any `δ`, a law of `(L, A)` with
a density with respect to `ν ⊗ λ` dominated under the shift, an `L²` outcome and
its regression, the shifted-policy candidate is the efficient influence function
of `dθ = ⟪hRepr, ·⟫` on the full nonparametric tangent space. -/
theorem shifted_policy_mean_isEIF (h : ShiftLaw mSub P ν δ A L Y f m) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

#print axioms map_shiftMap_withDensity
#print axioms ShiftLaw.ae_density_pos
#print axioms ShiftLaw.map_shifted_le
#print axioms ShiftLaw.regShift_memLp
#print axioms ShiftLaw.integral_ratio_weighted
#print axioms ShiftLaw.regShift_integral_eq_target
#print axioms ShiftLaw.target_eq_ipw
#print axioms ShiftLaw.weighted_residual
#print axioms ShiftLaw.hRepr_integral
#print axioms ShiftLaw.centring_constant_unique
#print axioms ShiftLaw.representation
#print axioms ShiftLaw.candidate_memLp_and_mean_zero
#print axioms ShiftLaw.zero_shift_candidate_ae_eq
#print axioms ShiftLaw.candidateRaw_ae_eq_single_fraction
#print axioms ShiftLaw.integral_ratioAt_eq_one
#print axioms ShiftLaw.exists_ratio_bound
#print axioms ShiftLaw.compiled_shift_term
#print axioms ShiftLaw.regShift_version_free
#print axioms ShiftLaw.target_version_free
#print axioms candidate_coe
#print axioms shifted_policy_mean_isEIF

end

end AutoEIF.ShiftedPolicyMean

/-!
# Witness: the prelude's hypotheses are satisfiable, and not degenerately

WHY THIS SECTION EXISTS. A theorem whose hypotheses nothing satisfies compiles,
prints a clean axiom list, and says nothing. `ShiftLaw` is an interacting
premise set -- a density of `(L, A)` w.r.t. `ν ⊗ λ`, domination under the
shift, an `L²` outcome, and a regression identity -- and that they can hold at
once, for shifts of EITHER sign, is a claim. This section is its proof, for the
very `ShiftLaw` the headline theorem quantifies over (the prelude above is
included verbatim, not restated).

## The law

`O = ((L, A), V)`: `L ∈ Bool` uniform; given `L = l`, `A` is Cauchy with
location `loc l` (`0` or `1`) and scale `1`, so `A` and `L` are DEPENDENT; `V`
is an independent fair sign; `Y = m(A, L) + sgn V` with `m(a, l) = 1{a > 2}`.
The conditional density of `A` is positive on the whole line, and

    g(a − δ | l) ≤ 2 (1 + δ²) g(a | l)    for EVERY real δ,

because `1 + u² ≤ 2 (1 + δ²)(1 + (u − δ)²)`. So one law satisfies `ShiftLaw`
for every shift, positive, negative or zero (`witness_shiftLaw`).

Why Cauchy and not Gaussian or uniform: the Gaussian location family has
`g(a − δ)/g(a) = exp(aδ − δ²/2)`, unbounded (`gaussian_violates_domination`),
and a bounded support moves mass off the support (`uniform_violates_domination`).
A one-sided exponential law is dominated for shifts into its tail and not for
the other sign (`exponential_dominated_of_nonneg`,
`exponential_violates_domination_of_neg`). These are statements about the
hypothesis, recorded so its strength is visible.

## Non-degeneracy

* `mObs_strictly_intermediate` -- the conditioning σ-algebra `σ(L, A)` sees the
  exposure and not the sign, so the regression identity is a genuine average;
* `ratioW_not_ae_const` -- for every `δ ≠ 0` the density ratio is NOT a.s.
  constant (it equals one only on the null set `A = loc L + δ/2`);
* `candidateW_not_ae_zero` -- for every `δ` the candidate is NOT a.s. zero:
  `E[φ · sgn V] = E[r(A, L)] = 1`.

Nothing here mentions an influence function; it says only that the premise set
of the prelude is inhabited.
-/

namespace AutoEIF.ShiftedPolicyMeanWitness

open MeasureTheory ProbabilityTheory
open AutoEIF.ShiftedPolicyMean
open scoped ENNReal

noncomputable section

/-! ## The covariate law and the noise -/

/-- The uniform law on `Bool`: the law of `L`, and of the noise `V`. -/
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

theorem sgn_true : sgn true = 1 := rfl

theorem sgn_false : sgn false = -1 := rfl

theorem abs_sgn (b : Bool) : |sgn b| = 1 := by
  cases b <;> norm_num [sgn]

theorem measurable_sgn : Measurable sgn := Measurable.of_discrete

theorem integral_sgn : ∫ b, sgn b ∂unif2 = 0 := by
  rw [integral_fintype Integrable.of_finite]
  simp [unif2_real_singleton, sgn]

/-! ## The exposure density -/

/-- The location of `A` given `L = l`. -/
def loc (l : Bool) : ℝ := if l then 1 else 0

theorem measurable_loc : Measurable loc := Measurable.of_discrete

/-- `f(a, l) = g(a | l)`: the Cauchy density with location `loc l` and scale
`1`. With `ν = unif2` (the law of `L`) it is the density of `(L, A)` with
respect to `ν ⊗ λ`. -/
def fW (a : ℝ) (l : Bool) : ℝ := cauchyPDFReal (loc l) 1 a

theorem cauchy_eq (x₀ a : ℝ) :
    cauchyPDFReal x₀ 1 a = Real.pi⁻¹ * ((a - x₀) ^ 2 + 1)⁻¹ := by
  rw [cauchyPDFReal_def]
  simp

theorem fW_pos (a : ℝ) (l : Bool) : 0 < fW a l := cauchyPDF_pos _ one_ne_zero _

theorem fW_meas : Measurable (Function.uncurry fW) := by
  have e : Function.uncurry fW
      = fun p : ℝ × Bool => Real.pi⁻¹ * ((p.1 - loc p.2) ^ 2 + 1)⁻¹ := by
    funext p
    exact cauchy_eq (loc p.2) p.1
  rw [e]
  exact measurable_const.mul
    (((measurable_fst.sub (measurable_loc.comp measurable_snd)).pow_const 2).add
      measurable_const).inv

/-- **Domination for every shift**: `g(a − δ | l) ≤ 2(1 + δ²) g(a | l)`. -/
theorem cauchy_dom (x₀ δ a : ℝ) :
    cauchyPDFReal x₀ 1 (a - δ) ≤ (2 * (1 + δ ^ 2)) * cauchyPDFReal x₀ 1 a := by
  rw [cauchy_eq, cauchy_eq]
  have hv : 0 < (a - δ - x₀) ^ 2 + 1 := by positivity
  have hw : 0 < (a - x₀) ^ 2 + 1 := by positivity
  have hpi : 0 < Real.pi⁻¹ := inv_pos.2 Real.pi_pos
  have key : (a - x₀) ^ 2 + 1 ≤ 2 * (1 + δ ^ 2) * ((a - δ - x₀) ^ 2 + 1) := by
    nlinarith [sq_nonneg (a - δ - x₀ - δ), mul_nonneg (sq_nonneg δ) (sq_nonneg (a - δ - x₀))]
  have h2 : ((a - δ - x₀) ^ 2 + 1)⁻¹ ≤ 2 * (1 + δ ^ 2) * ((a - x₀) ^ 2 + 1)⁻¹ := by
    rw [show 2 * (1 + δ ^ 2) * ((a - x₀) ^ 2 + 1)⁻¹
        = (2 * (1 + δ ^ 2)) / ((a - x₀) ^ 2 + 1) by ring,
      inv_eq_one_div, div_le_div_iff₀ hv hw]
    linarith
  calc Real.pi⁻¹ * ((a - δ - x₀) ^ 2 + 1)⁻¹
      ≤ Real.pi⁻¹ * (2 * (1 + δ ^ 2) * ((a - x₀) ^ 2 + 1)⁻¹) :=
        mul_le_mul_of_nonneg_left h2 hpi.le
    _ = 2 * (1 + δ ^ 2) * (Real.pi⁻¹ * ((a - x₀) ^ 2 + 1)⁻¹) := by ring

/-- The regression `m(a, l) = 1{a > 2}`. -/
def mW (a : ℝ) (_l : Bool) : ℝ := if 2 < a then 1 else 0

theorem mW_meas : Measurable (Function.uncurry mW) := by
  show Measurable (fun p : ℝ × Bool => if 2 < p.1 then (1 : ℝ) else 0)
  exact Measurable.ite (measurableSet_lt measurable_const measurable_fst)
    measurable_const measurable_const

theorem abs_mW_le (a : ℝ) (l : Bool) : |mW a l| ≤ 1 := by
  unfold mW
  split_ifs <;> norm_num

/-! ## The law of `(L, A)`, and the sample space -/

/-- The law of `(L, A)`: density `fW(a, l)` with respect to `unif2 ⊗ λ`. -/
def QW : Measure (Bool × ℝ) :=
  (unif2.prod volume).withDensity (fun p => ENNReal.ofReal (fW p.2 p.1))

instance QW_isProb : IsProbabilityMeasure QW := by
  constructor
  have hmeas : Measurable (fun p : Bool × ℝ => ENNReal.ofReal (fW p.2 p.1)) :=
    ENNReal.measurable_ofReal.comp (fW_meas.comp measurable_swap)
  rw [QW, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    lintegral_prod _ hmeas.aemeasurable]
  have hl : ∀ l : Bool, ∫⁻ a, ENNReal.ofReal (fW a l) = 1 := fun l =>
    lintegral_cauchyPDF_eq_one (loc l) one_ne_zero
  simp only [hl, lintegral_const, measure_univ, one_mul]

/-- The sample space `((L, A), V)`. -/
abbrev ΩW := (Bool × ℝ) × Bool

/-- `(L, A) ~ QW`, independent of the fair sign `V ~ unif2`. -/
def PW : Measure ΩW := QW.prod unif2

instance PW_isProb : IsProbabilityMeasure PW := by
  unfold PW
  infer_instance

def LW (ω : ΩW) : Bool := ω.1.1

def AW (ω : ΩW) : ℝ := ω.1.2

/-- The outcome `Y = m(A, L) + sgn V`: bounded, and NOT a function of `(L, A)`. -/
def YW (ω : ΩW) : ℝ := mW (AW ω) (LW ω) + sgn ω.2

/-- The ambient σ-algebra, NAMED (see `ModifiedTreatmentPolicyMeanWitness.lean`
for why `inferInstance` must not appear under a binder of class type). -/
@[reducible] def mFull : MeasurableSpace ΩW := inferInstance

/-- `σ(L, A)`. -/
@[reducible] def mObs : MeasurableSpace ΩW :=
  MeasurableSpace.comap Prod.fst (inferInstance : MeasurableSpace (Bool × ℝ))

theorem mObs_le : mObs ≤ mFull := measurable_fst.comap_le

theorem measurable_fst_mObs : Measurable[mObs] (Prod.fst : ΩW → Bool × ℝ) :=
  measurable_iff_comap_le.mpr le_rfl

theorem AW_meas : Measurable[mObs] AW := measurable_snd.comp measurable_fst_mObs

theorem LW_meas : Measurable[mObs] LW := measurable_fst.comp measurable_fst_mObs

theorem AW_meas₀ : Measurable AW := measurable_snd.comp measurable_fst

theorem LW_meas₀ : Measurable LW := measurable_fst.comp measurable_fst

theorem YW_meas : Measurable YW :=
  (mW_meas.comp ((measurable_snd.comp measurable_fst).prodMk
    (measurable_fst.comp measurable_fst))).add (measurable_sgn.comp measurable_snd)

theorem abs_YW_le (ω : ΩW) : |YW ω| ≤ 2 := by
  have h1 := abs_mW_le (AW ω) (LW ω)
  have h2 := abs_sgn ω.2
  calc |YW ω| ≤ |mW (AW ω) (LW ω)| + |sgn ω.2| := abs_add_le _ _
    _ ≤ 2 := by rw [h2]; linarith

theorem Y_L2_W : MemLp YW 2 PW :=
  MemLp.of_bound YW_meas.aestronglyMeasurable 2
    (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact abs_YW_le ω)

theorem regW_meas_obs : Measurable[mObs] (fun ω : ΩW => mW (AW ω) (LW ω)) :=
  mW_meas.comp (AW_meas.prodMk LW_meas)

theorem integrable_regW : Integrable (fun ω : ΩW => mW (AW ω) (LW ω)) PW :=
  (MemLp.of_bound ((regW_meas_obs.mono mObs_le le_rfl).aestronglyMeasurable) 1
    (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact abs_mW_le _ _)).integrable le_rfl

theorem integrable_sgnW : Integrable (fun ω : ΩW => sgn ω.2) PW :=
  (MemLp.of_bound ((measurable_sgn.comp measurable_snd).aestronglyMeasurable) 1
    (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact (abs_sgn ω.2).le)).integrable le_rfl

/-- **The regression identity.** `E[Y | σ(L, A)] = m(A, L)`: the sign averages
out because it is independent of `(L, A)` and has mean zero. -/
theorem nuis_W : PW[YW | mObs] =ᵐ[PW] fun ω => mW (AW ω) (LW ω) := by
  have hYint : Integrable YW PW := Y_L2_W.integrable (by norm_num)
  refine (ae_eq_condExp_of_forall_setIntegral_eq mObs_le hYint
    (fun s _ _ => integrable_regW.integrableOn) (fun s hs _ => ?_)
    regW_meas_obs.aestronglyMeasurable).symm
  obtain ⟨B, hB, rfl⟩ := hs
  have hzero : ∫ x in Prod.fst ⁻¹' B, sgn x.2 ∂PW = 0 := by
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
    have e := integral_prod_mul (μ := QW) (ν := unif2) (B.indicator (fun _ => (1 : ℝ))) sgn
    rw [integral_sgn, mul_zero] at e
    exact e
  have hsplit : ∫ x in Prod.fst ⁻¹' B, YW x ∂PW
      = ∫ x in Prod.fst ⁻¹' B, mW (AW x) (LW x) ∂PW
        + ∫ x in Prod.fst ⁻¹' B, sgn x.2 ∂PW :=
    integral_add integrable_regW.integrableOn integrable_sgnW.integrableOn
  rw [hsplit, hzero, add_zero]

/-! ## Every hypothesis, for every shift -/

/-- **The premise set of the prelude is inhabited, for every `δ ∈ ℝ`**, with
the domination constant `M = 2(1 + δ²)`. -/
theorem witness_shiftLaw (δ : ℝ) : ShiftLaw mObs PW unif2 δ AW LW YW fW mW where
  le := mObs_le
  A_meas := AW_meas
  L_meas := LW_meas
  f_meas := fW_meas
  m_meas := mW_meas
  f_nonneg := fun a l => (fW_pos a l).le
  law := by
    have hfun : (fun ω : ΩW => (LW ω, AW ω)) = Prod.fst := rfl
    rw [hfun, PW, Measure.map_fst_prod, measure_univ, one_smul]
    rfl
  dom := ⟨2 * (1 + δ ^ 2), fun a l => cauchy_dom (loc l) δ a⟩
  Y_L2 := Y_L2_W
  nuis := nuis_W

/-! ## Non-degeneracy -/

/-- **The conditioning σ-algebra is strictly intermediate.** -/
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

/-- The ratio equals one only at `a = loc l + δ/2` (for `δ ≠ 0`). -/
theorem ratioW_eq_one {δ : ℝ} (hδ : δ ≠ 0) (a : ℝ) (l : Bool)
    (h : ratio δ fW a l = 1) : a = loc l + δ / 2 := by
  have hpos := fW_pos a l
  have h1 : fW (a - δ) l = fW a l := by
    rw [ratio, div_eq_one_iff_eq hpos.ne'] at h
    exact h
  simp only [fW, cauchy_eq] at h1
  have hpi : Real.pi⁻¹ ≠ 0 := inv_ne_zero Real.pi_pos.ne'
  have h2 := mul_left_cancel₀ hpi h1
  have h3 : (a - δ - loc l) ^ 2 + 1 = (a - loc l) ^ 2 + 1 := inv_injective h2
  have h4 : δ * (δ - 2 * (a - loc l)) = 0 := by linear_combination h3
  rcases mul_eq_zero.1 h4 with h5 | h5
  · exact absurd h5 hδ
  · linarith

/-- The graph `{A = c(L)}` is `PW`-null: `A` has a density given `L`. -/
theorem graph_null (c : Bool → ℝ) : PW {ω : ΩW | AW ω = c (LW ω)} = 0 := by
  have hc : Measurable c := Measurable.of_discrete
  have hS : MeasurableSet {p : Bool × ℝ | p.2 = c p.1} :=
    _root_.measurableSet_eq_fun measurable_snd (hc.comp measurable_fst)
  have h0 : (unif2.prod volume) {p : Bool × ℝ | p.2 = c p.1} = 0 := by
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

/-- **For every `δ ≠ 0` the density ratio is not almost surely constant.** If
it were, its mean (one, `integral_ratioAt_eq_one`) would force it to be one
a.s.; but it is one only on a null graph. -/
theorem ratioW_not_ae_const {δ : ℝ} (hδ : δ ≠ 0) :
    ¬ ∃ c : ℝ, ratioAt δ fW AW LW =ᵐ[PW] fun _ => c := by
  rintro ⟨c, hc⟩
  have h1 : ∫ ω, ratioAt δ fW AW LW ω ∂PW = 1 := (witness_shiftLaw δ).integral_ratioAt_eq_one
  have h2 : ∫ ω, ratioAt δ fW AW LW ω ∂PW = c := by
    rw [integral_congr_ae hc]
    simp
  have hc1 : c = 1 := h2.symm.trans h1
  have hsub : ∀ᵐ ω ∂PW, ω ∈ {ω : ΩW | AW ω = loc (LW ω) + δ / 2} := by
    filter_upwards [hc] with ω hω
    exact ratioW_eq_one hδ (AW ω) (LW ω) (hω.trans hc1)
  exact not_ae_mem_of_null (graph_null (fun l => loc l + δ / 2)) hsub

/-- **For every `δ` the candidate is not almost surely zero**:
`E[φ · sgn V] = E[r(A, L)] = 1`. -/
theorem candidateW_not_ae_zero (δ : ℝ) :
    ¬ (candidateRaw δ fW mW AW LW YW (target unif2 δ fW mW) =ᵐ[PW] 0) := by
  intro hzero
  have hS := witness_shiftLaw δ
  set θ := target unif2 δ fW mW with hθ
  have hpt : ∀ ω : ΩW, candidateRaw δ fW mW AW LW YW θ ω * sgn ω.2
      = ratioAt δ fW AW LW ω + (mW (AW ω + δ) (LW ω) - θ) * sgn ω.2 := by
    rintro ⟨⟨l, a⟩, b⟩
    cases b <;> simp only [candidateRaw, regAt, regShift, YW, AW, LW, sgn_true, sgn_false] <;>
      ring
  have hint_r : Integrable (ratioAt δ fW AW LW) PW := hS.ratioAt_memLp.integrable (by norm_num)
  have hmeas2 : Measurable (fun ω : ΩW => (mW (AW ω + δ) (LW ω) - θ) * sgn ω.2) :=
    ((mW_meas.comp (((measurable_snd.comp measurable_fst).add_const δ).prodMk
      (measurable_fst.comp measurable_fst))).sub_const θ).mul
      (measurable_sgn.comp measurable_snd)
  have hint_2 : Integrable (fun ω : ΩW => (mW (AW ω + δ) (LW ω) - θ) * sgn ω.2) PW := by
    refine (MemLp.of_bound hmeas2.aestronglyMeasurable (1 + |θ|)
      (Filter.Eventually.of_forall fun ω => ?_)).integrable le_rfl
    rw [Real.norm_eq_abs, abs_mul, abs_sgn, mul_one]
    calc |mW (AW ω + δ) (LW ω) - θ| ≤ |mW (AW ω + δ) (LW ω)| + |θ| := abs_sub _ _
      _ ≤ 1 + |θ| := by linarith [abs_mW_le (AW ω + δ) (LW ω)]
  have hprod : ∫ ω, (mW (AW ω + δ) (LW ω) - θ) * sgn ω.2 ∂PW = 0 := by
    have e := integral_prod_mul (μ := QW) (ν := unif2)
      (fun p : Bool × ℝ => mW (p.2 + δ) p.1 - θ) sgn
    rw [integral_sgn, mul_zero] at e
    exact e
  have key : ∫ ω, candidateRaw δ fW mW AW LW YW θ ω * sgn ω.2 ∂PW = 1 := by
    rw [integral_congr_ae (Filter.Eventually.of_forall hpt), integral_add hint_r hint_2,
      hS.integral_ratioAt_eq_one, hprod, add_zero]
  have hz : ∫ ω, candidateRaw δ fW mW AW LW YW θ ω * sgn ω.2 ∂PW = 0 := by
    have hae : (fun ω : ΩW => candidateRaw δ fW mW AW LW YW θ ω * sgn ω.2)
        =ᵐ[PW] fun _ => (0 : ℝ) := by
      filter_upwards [hzero] with ω hω
      rw [hω, Pi.zero_apply, zero_mul]
    rw [integral_congr_ae hae, integral_zero]
  rw [key] at hz
  exact one_ne_zero hz

/-- **The bundled statement.** One law satisfying `ShiftLaw` for EVERY shift
`δ`, with a strictly intermediate conditioning σ-algebra, an everywhere
positive density, a ratio that is not a.s. constant for every `δ ≠ 0`, and a
candidate that is not a.s. zero for every `δ`. -/
theorem hypotheses_satisfiable :
    ∃ (mSub : MeasurableSpace ΩW) (A : ΩW → ℝ) (L : ΩW → Bool) (Y : ΩW → ℝ)
      (f m : ℝ → Bool → ℝ),
      (∀ δ : ℝ, ShiftLaw mSub PW unif2 δ A L Y f m)
      ∧ (∀ a l, 0 < f a l)
      ∧ (MeasurableSet[mSub] {ω : ΩW | ω.1.2 ≤ 0}
          ∧ ¬ MeasurableSet[mSub] {ω : ΩW | ω.2 = true})
      ∧ (∀ δ : ℝ, δ ≠ 0 → ¬ ∃ c : ℝ, ratioAt δ f A L =ᵐ[PW] fun _ => c)
      ∧ (∀ δ : ℝ, ¬ (candidateRaw δ f m A L Y (target unif2 δ f m) =ᵐ[PW] 0)) :=
  ⟨mObs, AW, LW, YW, fW, mW, witness_shiftLaw, fW_pos, mObs_strictly_intermediate,
    fun _ hδ => ratioW_not_ae_const hδ, candidateW_not_ae_zero⟩

/-! ## The audit mutations fail at this law (kernel-checked)

A MUTANT is the candidate with an arbitrary bounded weight `W(a, l)` in place of
the ratio. At this law `Y − m(A, L) = sgn V` with `V` independent of `(L, A)`,
so the weight is identified by the representation: a mutant that represents the
compiled derivative on every mean-zero `L²` score has `W(A, L) = r(A, L)` a.s.
(`weight_pinned`, tested against the score `(r − W)(A, L)·sgn V`). Hence the
"dropped ratio" mutant (`W ≡ 1`) and the "wrong shift direction" mutant
(`W = f(a + δ, l)/f(a, l)`) FAIL representation for every `δ ≠ 0`, and the
"omitted centring" mutant (constant `0`) is not mean zero, for every `δ`. -/

/-- The candidate with weight `W` in place of the density ratio. -/
def mutant (δ : ℝ) (W : ℝ → Bool → ℝ) (θ : ℝ) (ω : ΩW) : ℝ :=
  W (AW ω) (LW ω) * (YW ω - mW (AW ω) (LW ω)) + mW (AW ω + δ) (LW ω) - θ

/-- The gap between the ratio and a weight. -/
def gapW (δ : ℝ) (W : ℝ → Bool → ℝ) (ω : ΩW) : ℝ :=
  ratioAt δ fW AW LW ω - W (AW ω) (LW ω)

/-- The test score `(r − W)(A, L) · sgn V`. -/
def scoreW (δ : ℝ) (W : ℝ → Bool → ℝ) (ω : ΩW) : ℝ := gapW δ W ω * sgn ω.2

theorem resid_eq_sgn (ω : ΩW) : YW ω - mW (AW ω) (LW ω) = sgn ω.2 := by
  simp only [YW]
  ring

theorem sgn_mul_self (b : Bool) : sgn b * sgn b = 1 := by
  cases b <;> norm_num [sgn]

/-- **The weight is pinned by the representation** at this law. -/
theorem weight_pinned (δ : ℝ) (W : ℝ → Bool → ℝ) (hW : Measurable (Function.uncurry W))
    (C : ℝ) (hWb : ∀ a l, |W a l| ≤ C) (θ : ℝ)
    (hrep : ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, mutant δ W θ ω * s ω ∂PW = ∫ ω, hRepr δ fW mW AW LW YW ω * s ω ∂PW) :
    (fun ω => W (AW ω) (LW ω)) =ᵐ[PW] ratioAt δ fW AW LW := by
  have hS := witness_shiftLaw δ
  obtain ⟨Cr, -, hCr⟩ := hS.exists_ratioAt_bound
  have hpair : Measurable (fun ω : ΩW => (AW ω, LW ω)) := AW_meas₀.prodMk LW_meas₀
  have hgm : Measurable (gapW δ W) :=
    ((measurable_ratio (δ := δ) fW_meas).comp hpair).sub (hW.comp hpair)
  have hgb : ∀ ω, |gapW δ W ω| ≤ Cr + C := fun ω =>
    (abs_sub _ _).trans (add_le_add (hCr ω) (hWb _ _))
  have hsm : Measurable (scoreW δ W) := hgm.mul (measurable_sgn.comp measurable_snd)
  have hs2 : MemLp (scoreW δ W) 2 PW :=
    MemLp.of_bound hsm.aestronglyMeasurable (Cr + C)
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, scoreW, abs_mul, abs_sgn, mul_one]
        exact hgb ω)
  have hs0 : ∫ ω, scoreW δ W ω ∂PW = 0 := by
    have e := integral_prod_mul (μ := QW) (ν := unif2)
      (fun p : Bool × ℝ => ratio δ fW p.2 p.1 - W p.2 p.1) sgn
    rw [integral_sgn, mul_zero] at e
    exact e
  have hmutm : Measurable (mutant δ W θ) :=
    (((hW.comp hpair).mul (YW_meas.sub (mW_meas.comp hpair))).add
      (mW_meas.comp ((AW_meas₀.add_const δ).prodMk LW_meas₀))).sub_const θ
  have hmut2 : MemLp (mutant δ W θ) 2 PW :=
    MemLp.of_bound hmutm.aestronglyMeasurable (C + 1 + |θ|)
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, mutant, resid_eq_sgn]
        calc |W (AW ω) (LW ω) * sgn ω.2 + mW (AW ω + δ) (LW ω) - θ|
            ≤ |W (AW ω) (LW ω) * sgn ω.2 + mW (AW ω + δ) (LW ω)| + |θ| := abs_sub _ _
          _ ≤ |W (AW ω) (LW ω) * sgn ω.2| + |mW (AW ω + δ) (LW ω)| + |θ| :=
              add_le_add (abs_add_le _ _) le_rfl
          _ ≤ C + 1 + |θ| := by
              rw [abs_mul, abs_sgn, mul_one]
              exact add_le_add (add_le_add (hWb _ _) (abs_mW_le _ _)) le_rfl)
  have hsq : Integrable (fun ω => gapW δ W ω ^ 2) PW :=
    (MemLp.of_bound (hgm.pow_const 2).aestronglyMeasurable ((Cr + C) ^ 2)
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) (hgb ω) 2)).integrable le_rfl
  have i1 : Integrable (fun ω => hRepr δ fW mW AW LW YW ω * scoreW δ W ω) PW :=
    hS.hRepr_memLp.integrable_mul hs2
  have i2 : Integrable (fun ω => mutant δ W θ ω * scoreW δ W ω) PW :=
    hmut2.integrable_mul hs2
  have i3 : Integrable (scoreW δ W) PW := hs2.integrable (by norm_num)
  have hpt : ∀ ω, hRepr δ fW mW AW LW YW ω * scoreW δ W ω - mutant δ W θ ω * scoreW δ W ω
      = gapW δ W ω ^ 2 + θ * scoreW δ W ω := by
    intro ω
    have hss := sgn_mul_self ω.2
    simp only [hRepr, mutant, scoreW, gapW, regAt, regShift]
    rw [resid_eq_sgn]
    linear_combination (ratioAt δ fW AW LW ω - W (AW ω) (LW ω)) ^ 2 * hss
  have e1 : ∫ ω, (hRepr δ fW mW AW LW YW ω * scoreW δ W ω - mutant δ W θ ω * scoreW δ W ω) ∂PW
      = ∫ ω, (gapW δ W ω ^ 2 + θ * scoreW δ W ω) ∂PW :=
    integral_congr_ae (Filter.Eventually.of_forall hpt)
  rw [integral_sub i1 i2, integral_add hsq (i3.const_mul θ), integral_const_mul, hs0,
    mul_zero, add_zero, hrep _ hs2 hs0, sub_self] at e1
  have hz := (integral_eq_zero_iff_of_nonneg (fun ω => sq_nonneg (gapW δ W ω)) hsq).1 e1.symm
  filter_upwards [hz] with ω hω
  have h0 : gapW δ W ω = 0 := pow_eq_zero_iff (two_ne_zero) |>.1 hω
  simp only [gapW] at h0
  linarith

/-- **The "dropped ratio" mutant fails representation** (`δ ≠ 0`). -/
theorem dropped_ratio_fails {δ : ℝ} (hδ : δ ≠ 0) (θ : ℝ) :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, mutant δ (fun _ _ => 1) θ ω * s ω ∂PW
        = ∫ ω, hRepr δ fW mW AW LW YW ω * s ω ∂PW := by
  intro hrep
  have hae := weight_pinned δ (fun _ _ => 1) measurable_const 1 (fun _ _ => by norm_num) θ hrep
  exact ratioW_not_ae_const hδ ⟨1, hae.symm⟩

/-- The forward and backward ratios agree only at `a = loc l` (`δ ≠ 0`). -/
theorem ratio_flip_eq {δ : ℝ} (hδ : δ ≠ 0) (a : ℝ) (l : Bool)
    (h : ratio (-δ) fW a l = ratio δ fW a l) : a = loc l := by
  have hpos := fW_pos a l
  rw [ratio, ratio, div_left_inj' hpos.ne'] at h
  simp only [fW, cauchy_eq] at h
  have hpi : Real.pi⁻¹ ≠ 0 := inv_ne_zero Real.pi_pos.ne'
  have h2 := mul_left_cancel₀ hpi h
  have h3 : (a - -δ - loc l) ^ 2 + 1 = (a - δ - loc l) ^ 2 + 1 := inv_injective h2
  have h4 : δ * (a - loc l) = 0 := by linear_combination h3 / 4
  rcases mul_eq_zero.1 h4 with h5 | h5
  · exact absurd h5 hδ
  · linarith

/-- **The "wrong shift direction" mutant fails representation** (`δ ≠ 0`):
weighting by `f(a + δ, l)/f(a, l)` instead of `f(a − δ, l)/f(a, l)`. -/
theorem wrong_direction_fails {δ : ℝ} (hδ : δ ≠ 0) (θ : ℝ) :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, mutant δ (ratio (-δ) fW) θ ω * s ω ∂PW
        = ∫ ω, hRepr δ fW mW AW LW YW ω * s ω ∂PW := by
  intro hrep
  have hb : ∀ a l, |ratio (-δ) fW a l| ≤ max (2 * (1 + (-δ) ^ 2)) 0 := fun a l =>
    abs_ratio_le (fun a l => (fW_pos a l).le) (fun a l => cauchy_dom (loc l) (-δ) a) a l
  have hae := weight_pinned δ (ratio (-δ) fW) (measurable_ratio fW_meas) _ hb θ hrep
  have hsub : ∀ᵐ ω ∂PW, ω ∈ {ω : ΩW | AW ω = loc (LW ω)} := by
    filter_upwards [hae] with ω hω
    exact ratio_flip_eq hδ (AW ω) (LW ω) hω
  exact not_ae_mem_of_null (graph_null loc) hsub

/-- The estimand is positive at this law: `θ = P(A + δ > 2) > 0`. -/
theorem target_pos (δ : ℝ) : 0 < target unif2 δ fW mW := by
  have hS := witness_shiftLaw δ
  rw [← hS.regShift_integral_eq_target]
  have hnn : 0 ≤ᵐ[PW] regShift δ mW AW LW := Filter.Eventually.of_forall fun ω => by
    show (0 : ℝ) ≤ mW (AW ω + δ) (LW ω)
    unfold mW
    split_ifs <;> norm_num
  have hint : Integrable (regShift δ mW AW LW) PW := hS.regShift_memLp.integrable (by norm_num)
  rw [integral_pos_iff_support_of_nonneg_ae hnn hint]
  have hsupp : Function.support (regShift δ mW AW LW)
      = {p : Bool × ℝ | 2 - δ < p.2} ×ˢ (Set.univ : Set Bool) := by
    ext ω
    simp only [Function.mem_support, regShift, mW, AW, Set.mem_prod, Set.mem_setOf_eq,
      Set.mem_univ, and_true]
    constructor
    · intro h
      by_contra hc
      exact h (if_neg (not_lt.2 (by linarith)))
    · intro h
      rw [if_pos (by linarith)]
      exact one_ne_zero
  rw [hsupp, PW, Measure.prod_prod, measure_univ, mul_one, pos_iff_ne_zero]
  intro h0
  have hmeas : Measurable (fun p : Bool × ℝ => ENNReal.ofReal (fW p.2 p.1)) :=
    ENNReal.measurable_ofReal.comp (fW_meas.comp measurable_swap)
  rw [QW, withDensity_apply_eq_zero hmeas] at h0
  have huniv : {x : Bool × ℝ | ENNReal.ofReal (fW x.2 x.1) ≠ 0} = Set.univ := by
    ext x
    simp [fW_pos x.2 x.1]
  rw [huniv, Set.univ_inter] at h0
  have e : {p : Bool × ℝ | 2 - δ < p.2} = (Set.univ : Set Bool) ×ˢ Set.Ioi (2 - δ) := by
    ext p
    simp
  rw [e, Measure.prod_prod, measure_univ, one_mul, Real.volume_Ioi] at h0
  exact ENNReal.top_ne_zero h0

/-- **The "omitted centring" mutant is not mean zero**, for every `δ`. -/
theorem omitted_centering_fails (δ : ℝ) :
    ∫ ω, candidateRaw δ fW mW AW LW YW 0 ω ∂PW ≠ 0 := by
  rw [(witness_shiftLaw δ).candidateRaw_integral, sub_zero]
  exact (target_pos δ).ne'

/-- **The audit mutations, bundled.** -/
theorem audit_mutations_fail :
    (∀ δ : ℝ, δ ≠ 0 → ∀ θ : ℝ, ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, mutant δ (fun _ _ => 1) θ ω * s ω ∂PW
        = ∫ ω, hRepr δ fW mW AW LW YW ω * s ω ∂PW)
    ∧ (∀ δ : ℝ, δ ≠ 0 → ∀ θ : ℝ, ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, mutant δ (ratio (-δ) fW) θ ω * s ω ∂PW
        = ∫ ω, hRepr δ fW mW AW LW YW ω * s ω ∂PW)
    ∧ (∀ δ : ℝ, ∫ ω, candidateRaw δ fW mW AW LW YW 0 ω ∂PW ≠ 0) :=
  ⟨fun _ hδ θ => dropped_ratio_fails hδ θ, fun _ hδ θ => wrong_direction_fails hδ θ,
    omitted_centering_fails⟩

/-! ## What the domination hypothesis excludes (statements about the hypothesis) -/

/-- **A Gaussian location family violates domination for every `δ ≠ 0`**:
`exp(−(a − δ)²/2) / exp(−a²/2) = exp(aδ − δ²/2)` is unbounded. (The Gaussian
normalising constant is positive and cancels.) -/
theorem gaussian_violates_domination {δ : ℝ} (hδ : δ ≠ 0) :
    ¬ ∃ M : ℝ, ∀ a : ℝ, Real.exp (-(a - δ) ^ 2 / 2) ≤ M * Real.exp (-a ^ 2 / 2) := by
  rintro ⟨M, hM⟩
  have h1 := hM ((M + δ ^ 2 / 2) / δ)
  have hsplit : Real.exp (-((M + δ ^ 2 / 2) / δ - δ) ^ 2 / 2)
      = Real.exp ((M + δ ^ 2 / 2) / δ * δ - δ ^ 2 / 2)
        * Real.exp (-((M + δ ^ 2 / 2) / δ) ^ 2 / 2) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have hlin : (M + δ ^ 2 / 2) / δ * δ - δ ^ 2 / 2 = M := by
    rw [div_mul_cancel₀ _ hδ]
    ring
  rw [hsplit, hlin] at h1
  have h2 : Real.exp M ≤ M := le_of_mul_le_mul_right h1 (Real.exp_pos _)
  have h3 := Real.add_one_le_exp M
  linarith

/-- **A bounded support violates domination for every `δ ≠ 0`**: the uniform
density on `[0, 1]` (the shift moves mass off the support). -/
theorem uniform_violates_domination {δ : ℝ} (hδ : δ ≠ 0) :
    ¬ ∃ M : ℝ, ∀ a : ℝ, (Set.Icc (0 : ℝ) 1).indicator (fun _ => (1 : ℝ)) (a - δ)
        ≤ M * (Set.Icc (0 : ℝ) 1).indicator (fun _ => (1 : ℝ)) a := by
  rintro ⟨M, hM⟩
  rcases lt_or_gt_of_ne hδ with hneg | hpos
  · have h := hM δ
    rw [Set.indicator_of_mem (show δ - δ ∈ Set.Icc (0 : ℝ) 1 by
        rw [sub_self]; exact ⟨le_refl 0, zero_le_one⟩),
      Set.indicator_of_notMem (show δ ∉ Set.Icc (0 : ℝ) 1 from fun hm => by
        linarith [hm.1]), mul_zero] at h
    linarith
  · have h := hM (1 + δ)
    rw [Set.indicator_of_mem (show 1 + δ - δ ∈ Set.Icc (0 : ℝ) 1 by
        rw [add_sub_cancel_right]; exact ⟨zero_le_one, le_refl 1⟩),
      Set.indicator_of_notMem (show 1 + δ ∉ Set.Icc (0 : ℝ) 1 from fun hm => by
        linarith [hm.2]), mul_zero] at h
    linarith

/-- The one-sided exponential density `e^{−a} 1{a ≥ 0}`. -/
def expDens (a : ℝ) : ℝ := if 0 ≤ a then Real.exp (-a) else 0

/-- **A one-sided support is dominated for shifts INTO its tail** (`δ ≥ 0`),
with `M = e^δ`. -/
theorem exponential_dominated_of_nonneg {δ : ℝ} (hδ : 0 ≤ δ) (a : ℝ) :
    expDens (a - δ) ≤ Real.exp δ * expDens a := by
  unfold expDens
  by_cases h1 : 0 ≤ a - δ
  · have h2 : 0 ≤ a := by linarith
    rw [if_pos h1, if_pos h2, ← Real.exp_add]
    exact le_of_eq (congrArg Real.exp (by ring))
  · rw [if_neg h1]
    split_ifs
    · exact mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le
    · simp

/-- **…and violates it for shifts of the other sign** (`δ < 0`): mass is moved
below zero, where the density vanishes. -/
theorem exponential_violates_domination_of_neg {δ : ℝ} (hδ : δ < 0) :
    ¬ ∃ M : ℝ, ∀ a : ℝ, expDens (a - δ) ≤ M * expDens a := by
  rintro ⟨M, hM⟩
  have h := hM (δ / 2)
  have h1 : 0 ≤ δ / 2 - δ := by linarith
  have h2 : ¬ 0 ≤ δ / 2 := by linarith
  simp only [expDens, if_pos h1, if_neg h2, mul_zero] at h
  linarith [Real.exp_pos (-(δ / 2 - δ))]

end

#print axioms witness_shiftLaw
#print axioms nuis_W
#print axioms graph_null
#print axioms ratioW_not_ae_const
#print axioms candidateW_not_ae_zero
#print axioms hypotheses_satisfiable
#print axioms gaussian_violates_domination
#print axioms uniform_violates_domination
#print axioms exponential_dominated_of_nonneg
#print axioms exponential_violates_domination_of_neg
#print axioms weight_pinned
#print axioms dropped_ratio_fails
#print axioms wrong_direction_fails
#print axioms target_pos
#print axioms omitted_centering_fails
#print axioms audit_mutations_fail

end AutoEIF.ShiftedPolicyMeanWitness
