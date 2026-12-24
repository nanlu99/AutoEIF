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
