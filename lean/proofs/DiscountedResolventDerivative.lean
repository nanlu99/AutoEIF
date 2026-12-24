import AutoEIF.DiscountedOPE
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Topology.Order.Basic

/-!
# The derivative of a discounted resolvent of a law-dependent averaging operator

This file is purely analytic and certifies no estimand by itself.

## What this module adds

`AutoEIF.DiscountedOPE` builds the value fixed point `q = r + γ P^{π_e} q` as a Neumann
series (`qfun`), proves the Bellman equation everywhere (`qfun_bellman`) and proves that
the bounded measurable solution is unique (`qfun_unique`). It does NOT differentiate
anything law-dependent: `derivCLM` is *defined* as the inner product against the compiled
representer `hRepr`, and `pathwise` is therefore true by `rfl` up to an `L²` congruence.
The module docstring says so: "Nothing here re-proves the Gâteaux step."

This module supplies an analytic step in a form that mentions no model, no
estimand and no named problem: **along a path of discounted resolvents, the solution is
differentiable and its derivative is the resolvent of the differentiated source.**

## The mechanism, and why the obvious route is the wrong way round

Differentiating `q_t = b_t + γ L_t q_t` formally gives

    q̇ = ḃ + γ L̇ q₀ + γ L₀ q̇,

which is the SAME discounted resolvent equation with a NEW bounded source `ḃ + γ L̇ q₀`.
So uniqueness of the bounded solution applies to the differentiated equation verbatim —
`qfun_unique` needs only that the new source is measurable and bounded.

That observation alone does not prove differentiability. Applying a uniqueness lemma to
`q̇` presupposes a `q̇` satisfying the differentiated equation, which is exactly what is
to be established. The route is therefore run in the other direction here:

* `resolventSource`/`qfun` DEFINE the candidate `qd` as the resolvent of the differentiated
  source, so its existence is the Neumann series and its own Bellman equation is
  `qfun_bellman`; neither needs new work.
* `abs_le_of_resolvent_eq` is the engine: a bounded measurable solution of the
  INHOMOGENEOUS equation `e = ρ + γ L e` obeys `‖e‖ ≤ ‖ρ‖/(1 − γ)`. This is the
  `qfun_unique` geometric induction with the homogeneity dropped.
* `abs_sub_resolvent_le` exhibits the first-order error `e_t = q_t − q₀ − t·qd` as such a
  solution, with `ρ_t` built only from the three first-order remainders of the DATA. No
  term of the Neumann series is differentiated.
* `eq_of_resolvent_eq` is then the `ρ = 0` corollary, used only to say the candidate is
  THE solution.

## The three hypotheses, stated in the sup norm, and the price

`abs_sub_resolvent_le` asks for
* `|b t x − b 0 x − t · bd x| ≤ |t| · δb t`,
* `|L t (q 0) x − L 0 (q 0) x − t · Ld x| ≤ |t| · δL t`,
* `|L t qd x − L 0 qd x| ≤ ηL t`,
uniformly in `x`, with `δb, δL, ηL → 0`. The second is differentiability of the operator
path applied to the FROZEN baseline solution; the third is mere continuity of the operator
path at the FROZEN candidate derivative. Both read `q 0` and `qd`, never `q t`.

These are sup-norm conditions. They are strictly stronger than the `L²`/quadratic-mean
regularity used everywhere else in this development, and they are NOT implied by the law
hypotheses of `DiscountedOPELaw`. The scope they do cover is exactly the generating set of
the tangent space in `§H` of `AutoEIF.DiscountedOPE`: there the tilts are
`(1 + c u) · P` with `|u| ≤ M` everywhere (`bddBlk`), bounded block elements are dense in
each block, and an everywhere-bounded affine tilt of a conditional density does give
sup-norm control of the induced averaging operator for small `|c|`. On a finite state and
action space the three hypotheses hold with `δb = δL = 0` and `ηL t = |t| · ‖L̇ qd‖`.

## The composition, and the frozen averaging measure

`hasDerivAt_resolvent_integral` composes with integration against a measure that does NOT
move with the path. That restriction is not a convenience: the differentiation contract
requires the averaging measure to be frozen before differentiation. For the discounted
policy value `(1 − γ) ∫ v dν₀` it is also satisfied on the nose, because the initial law
`ν₀` and the evaluation policy `π_e` are declared known, so the averaging measure
`ν₀ ⊗ₘ π_e` is fixed and the path moves only the reward kernel and the transition kernel.

## What is NOT claimed

Nothing here identifies an influence function, an efficient influence function, a tangent
space or a representer. Nothing here extracts a kernel from a tilted law: `L t` is given,
not constructed, so applying this module to a concrete tilt path requires producing
the kernels `κS t` and the sources `b t` from the tilt and verifying the three sup-norm
hypotheses for them; this module does not do that.
-/

open MeasureTheory ProbabilityTheory Filter Topology
open AutoEIF.DiscountedOPE

namespace AutoEIF.DiscountedResolventDerivative

/-! ## §1 Averaging operators -/

section Abstract

variable {X : Type*} [MeasurableSpace X]

/-- **A sup-norm averaging operator.** `L` maps bounded measurable functions to bounded
measurable functions without increasing the sup bound, is additive on differences of
bounded measurable functions, and commutes with scalars. Every field is stated with
explicit `f` and explicit bounds, so no field depends on implicit-argument elaboration.

`Kop πE κS` for Markov kernels is the motivating instance (`avgOp_Kop`). The fields are
exactly `Kop_meas`, `Kop_abs_le`, `Kop_sub` and the scalar pull-out of the two integrals;
nothing about kernels, conditional independence or a model enters. -/
structure AvgOp (L : (X → ℝ) → X → ℝ) : Prop where
  /-- Bounded measurable in, measurable out. -/
  meas : ∀ f : X → ℝ, Measurable f → Measurable (L f)
  /-- The sup bound is not increased: `‖L f‖ ≤ ‖f‖`. -/
  bdd : ∀ (f : X → ℝ) (M : ℝ), Measurable f → (∀ x, |f x| ≤ M) → ∀ x, |L f x| ≤ M
  /-- Additive on differences of bounded measurable functions. -/
  sub : ∀ (f g : X → ℝ) (M N : ℝ), Measurable f → Measurable g →
    (∀ x, |f x| ≤ M) → (∀ x, |g x| ≤ N) →
    ∀ x, L (fun y => f y - g y) x = L f x - L g x
  /-- Commutes with scalars. -/
  smul : ∀ (f : X → ℝ) (M c : ℝ), Measurable f → (∀ x, |f x| ≤ M) →
    ∀ x, L (fun y => c * f y) x = c * L f x

/-! ## §2 The resolvent estimate: the engine -/

/-- **The discounted resolvent estimate.** If a bounded measurable `e` solves the
inhomogeneous equation `e = ρ + γ L e` with `‖ρ‖ ≤ c`, then `‖e‖ ≤ c/(1 − γ)`.

This is `qfun_unique`'s geometric induction with the source kept: there the difference of
two solutions satisfies `d = γ L d` and the iteration drives it to `0`; here the iteration
drives it to the fixed point `c/(1 − γ)` of `y ↦ c + γ y`. No summability, no Neumann
series, no nonemptiness of `X` and no sign condition on the a-priori bound `D` are used. -/
theorem abs_le_of_resolvent_eq {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    {L : (X → ℝ) → X → ℝ} (hL : AvgOp L) {e ρ : X → ℝ}
    (hem : Measurable e) {D : ℝ} (heD : ∀ x, |e x| ≤ D)
    {c : ℝ} (hc0 : 0 ≤ c) (hρc : ∀ x, |ρ x| ≤ c)
    (hrec : ∀ x, e x = ρ x + γ * L e x) :
    ∀ x, |e x| ≤ c / (1 - γ) := by
  have hγpos : (0 : ℝ) < 1 - γ := by linarith
  have hcnn : 0 ≤ c / (1 - γ) := div_nonneg hc0 hγpos.le
  -- `c + γ * (c/(1 − γ)) = c/(1 − γ)`: the fixed point of the affine update.
  have hfix : c + γ * (c / (1 - γ)) = c / (1 - γ) := by
    field_simp
    ring
  have hstep : ∀ n : ℕ, ∀ x, |e x| ≤ c / (1 - γ) + γ ^ n * D := by
    intro n
    induction n with
    | zero =>
        intro x
        simpa using le_trans (heD x) (by linarith)
    | succ n ih =>
        intro x
        have hLb : ∀ y, |L e y| ≤ c / (1 - γ) + γ ^ n * D :=
          hL.bdd e _ hem ih
        have h1 : |e x| ≤ |ρ x| + |γ * L e x| := by
          rw [hrec x]; exact abs_add_le _ _
        have h2 : |γ * L e x| ≤ γ * (c / (1 - γ) + γ ^ n * D) := by
          rw [abs_mul, abs_of_nonneg hγ0]
          exact mul_le_mul_of_nonneg_left (hLb x) hγ0
        have h3 : c + γ * (c / (1 - γ) + γ ^ n * D)
            = c / (1 - γ) + γ ^ (n + 1) * D := by
          have : γ * (c / (1 - γ) + γ ^ n * D)
              = γ * (c / (1 - γ)) + γ ^ (n + 1) * D := by
            rw [pow_succ]; ring
          rw [this, ← add_assoc, hfix]
        calc |e x| ≤ |ρ x| + |γ * L e x| := h1
          _ ≤ c + γ * (c / (1 - γ) + γ ^ n * D) := add_le_add (hρc x) h2
          _ = c / (1 - γ) + γ ^ (n + 1) * D := h3
  intro x
  have hlim : Tendsto (fun n : ℕ => c / (1 - γ) + γ ^ n * D) atTop
      (nhds (c / (1 - γ))) := by
    have h := (tendsto_pow_atTop_nhds_zero_of_lt_one hγ0 hγ1).mul_const D
    simpa using (tendsto_const_nhds (x := c / (1 - γ)) (f := atTop)).add h
  exact ge_of_tendsto' hlim (fun n => hstep n x)

/-- **Uniqueness of the bounded solution, with the source and the operator general.** The
`ρ = 0` case of `abs_le_of_resolvent_eq`. The source `b` need be neither measurable nor
bounded: it cancels. -/
theorem eq_of_resolvent_eq {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    {L : (X → ℝ) → X → ℝ} (hL : AvgOp L) {b q q' : X → ℝ}
    (hqm : Measurable q) (hq'm : Measurable q') {B B' : ℝ}
    (hqB : ∀ x, |q x| ≤ B) (hq'B : ∀ x, |q' x| ≤ B')
    (hq : ∀ x, q x = b x + γ * L q x) (hq' : ∀ x, q' x = b x + γ * L q' x) :
    q = q' := by
  have hdm : Measurable fun x => q x - q' x := hqm.sub hq'm
  have hdD : ∀ x, |q x - q' x| ≤ B + B' := by
    intro x
    have h1 := abs_le.1 (hqB x)
    have h2 := abs_le.1 (hq'B x)
    rw [abs_le]
    exact ⟨by linarith [h1.1, h2.2], by linarith [h1.2, h2.1]⟩
  have hrec : ∀ x, (q x - q' x) = (0 : ℝ) + γ * L (fun y => q y - q' y) x := by
    intro x
    rw [hL.sub q q' B B' hqm hq'm hqB hq'B x, hq x, hq' x]
    ring
  have hbound := abs_le_of_resolvent_eq hγ0 hγ1 hL hdm hdD (le_refl (0 : ℝ))
    (fun _ => by simp) hrec
  funext x
  have h0 : |q x - q' x| ≤ 0 := by simpa using hbound x
  have : q x - q' x = 0 := abs_nonpos_iff.1 h0
  linarith

/-! ## §3 The first-order expansion of the solution path -/

/-- **The uniform first-order expansion of a discounted resolvent along a path.**

The error `e_t = q t − q 0 − t · qd` solves `e_t = ρ_t + γ L t e_t` with

    ρ_t = (b t − b 0 − t · bd)
          + γ · (L t (q 0) − L 0 (q 0) − t · Ld)
          + γ · t · (L t qd − L 0 qd),

so the resolvent estimate bounds it by `|t| · (δb t + γ δL t + γ ηL t)/(1 − γ)`. Note what
`ρ_t` reads: the FROZEN baseline solution `q 0` and the FROZEN candidate `qd`, never the
moving `q t`. The moving solution appears only inside `L t e_t`, where the contraction
absorbs it. This is the step that replaces term-by-term differentiation of the series. -/
theorem abs_sub_resolvent_le {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    {L : ℝ → (X → ℝ) → X → ℝ} (hL : ∀ t, AvgOp (L t))
    {b q : ℝ → X → ℝ}
    (hqm : ∀ t, Measurable (q t)) {Bq : ℝ} (hqB : ∀ t x, |q t x| ≤ Bq)
    (hbell : ∀ t x, q t x = b t x + γ * L t (q t) x)
    {bd Ld qd : X → ℝ}
    (hqdm : Measurable qd) {Bd : ℝ} (hqdB : ∀ x, |qd x| ≤ Bd)
    (hqd : ∀ x, qd x = (bd x + γ * Ld x) + γ * L 0 qd x)
    {δb δL ηL : ℝ → ℝ}
    (hδb0 : ∀ t, 0 ≤ δb t) (hδL0 : ∀ t, 0 ≤ δL t) (hηL0 : ∀ t, 0 ≤ ηL t)
    (hb : ∀ t x, |b t x - b 0 x - t * bd x| ≤ |t| * δb t)
    (hLq : ∀ t x, |L t (q 0) x - L 0 (q 0) x - t * Ld x| ≤ |t| * δL t)
    (hLqd : ∀ t x, |L t qd x - L 0 qd x| ≤ ηL t) :
    ∀ t x, |q t x - q 0 x - t * qd x|
      ≤ |t| * ((δb t + γ * δL t + γ * ηL t) / (1 - γ)) := by
  intro t
  -- The three bounded measurable arguments the operator is applied to.
  have hd1m : Measurable fun y => q t y - q 0 y := (hqm t).sub (hqm 0)
  have hd1B : ∀ x, |q t x - q 0 x| ≤ Bq + Bq := by
    intro x
    have h1 := abs_le.1 (hqB t x)
    have h2 := abs_le.1 (hqB 0 x)
    rw [abs_le]
    exact ⟨by linarith [h1.1, h2.2], by linarith [h1.2, h2.1]⟩
  have hd2m : Measurable fun y => t * qd y := hqdm.const_mul t
  have hd2B : ∀ x, |t * qd x| ≤ |t| * Bd := by
    intro x
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (hqdB x) (abs_nonneg t)
  have hem : Measurable fun x => q t x - q 0 x - t * qd x := hd1m.sub hd2m
  have heD : ∀ x, |q t x - q 0 x - t * qd x| ≤ (Bq + Bq) + |t| * Bd := by
    intro x
    have h1 := abs_le.1 (hd1B x)
    have h2 := abs_le.1 (hd2B x)
    rw [abs_le]
    exact ⟨by linarith [h1.1, h2.2], by linarith [h1.2, h2.1]⟩
  -- The operator applied to the error, expanded by additivity and homogeneity.
  have hLe : ∀ x, L t (fun y => q t y - q 0 y - t * qd y) x
      = (L t (q t) x - L t (q 0) x) - t * L t qd x := by
    intro x
    have e1 : L t (fun y => (fun z => q t z - q 0 z) y - (fun z => t * qd z) y) x
        = L t (fun z => q t z - q 0 z) x - L t (fun z => t * qd z) x :=
      (hL t).sub _ _ (Bq + Bq) (|t| * Bd) hd1m hd2m hd1B hd2B x
    have e2 : L t (fun z => q t z - q 0 z) x = L t (q t) x - L t (q 0) x :=
      (hL t).sub (q t) (q 0) Bq Bq (hqm t) (hqm 0) (fun y => hqB t y) (fun y => hqB 0 y) x
    have e3 : L t (fun z => t * qd z) x = t * L t qd x :=
      (hL t).smul qd Bd t hqdm hqdB x
    simpa [e2, e3] using e1
  -- The error solves the inhomogeneous resolvent equation.
  set ρ : X → ℝ := fun x =>
    (b t x - b 0 x - t * bd x)
      + γ * (L t (q 0) x - L 0 (q 0) x - t * Ld x)
      + γ * (t * (L t qd x - L 0 qd x)) with hρdef
  have hrec : ∀ x, (q t x - q 0 x - t * qd x)
      = ρ x + γ * L t (fun y => q t y - q 0 y - t * qd y) x := by
    intro x
    rw [hLe x, hρdef]
    rw [hbell t x, hbell 0 x, hqd x]
    ring
  -- The source bound.
  set c : ℝ := |t| * (δb t + γ * δL t + γ * ηL t) with hcdef
  have hc0 : 0 ≤ c := by
    have : 0 ≤ δb t + γ * δL t + γ * ηL t := by
      have := mul_nonneg hγ0 (hδL0 t)
      have := mul_nonneg hγ0 (hηL0 t)
      linarith [hδb0 t]
    exact mul_nonneg (abs_nonneg t) this
  have hρc : ∀ x, |ρ x| ≤ c := by
    intro x
    have h1 : |b t x - b 0 x - t * bd x| ≤ |t| * δb t := hb t x
    have h2 : |γ * (L t (q 0) x - L 0 (q 0) x - t * Ld x)| ≤ γ * (|t| * δL t) := by
      rw [abs_mul, abs_of_nonneg hγ0]
      exact mul_le_mul_of_nonneg_left (hLq t x) hγ0
    have h3 : |γ * (t * (L t qd x - L 0 qd x))| ≤ γ * (|t| * ηL t) := by
      rw [abs_mul, abs_of_nonneg hγ0, abs_mul]
      exact mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left (hLqd t x) (abs_nonneg t)) hγ0
    calc |ρ x| ≤ |(b t x - b 0 x - t * bd x)
            + γ * (L t (q 0) x - L 0 (q 0) x - t * Ld x)|
          + |γ * (t * (L t qd x - L 0 qd x))| := abs_add_le _ _
      _ ≤ (|b t x - b 0 x - t * bd x|
            + |γ * (L t (q 0) x - L 0 (q 0) x - t * Ld x)|)
          + |γ * (t * (L t qd x - L 0 qd x))| := add_le_add (abs_add_le _ _) le_rfl
      _ ≤ (|t| * δb t + γ * (|t| * δL t)) + γ * (|t| * ηL t) :=
          add_le_add (add_le_add h1 h2) h3
      _ = c := by rw [hcdef]; ring
  have hmain := abs_le_of_resolvent_eq hγ0 hγ1 (hL t) hem heD hc0 hρc hrec
  intro x
  have := hmain x
  rwa [hcdef, mul_div_assoc] at this

/-- **The derivative of the resolvent, pointwise in the state.** The moduli are required to
vanish along `𝓝[≠] 0` only, so a modulus may be left undefined at `t = 0`. -/
theorem hasDerivAt_resolvent {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    {L : ℝ → (X → ℝ) → X → ℝ} (hL : ∀ t, AvgOp (L t))
    {b q : ℝ → X → ℝ}
    (hqm : ∀ t, Measurable (q t)) {Bq : ℝ} (hqB : ∀ t x, |q t x| ≤ Bq)
    (hbell : ∀ t x, q t x = b t x + γ * L t (q t) x)
    {bd Ld qd : X → ℝ}
    (hqdm : Measurable qd) {Bd : ℝ} (hqdB : ∀ x, |qd x| ≤ Bd)
    (hqd : ∀ x, qd x = (bd x + γ * Ld x) + γ * L 0 qd x)
    {δb δL ηL : ℝ → ℝ}
    (hδb0 : ∀ t, 0 ≤ δb t) (hδL0 : ∀ t, 0 ≤ δL t) (hηL0 : ∀ t, 0 ≤ ηL t)
    (hb : ∀ t x, |b t x - b 0 x - t * bd x| ≤ |t| * δb t)
    (hLq : ∀ t x, |L t (q 0) x - L 0 (q 0) x - t * Ld x| ≤ |t| * δL t)
    (hLqd : ∀ t x, |L t qd x - L 0 qd x| ≤ ηL t)
    (hδbT : Tendsto δb (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (hδLT : Tendsto δL (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (hηLT : Tendsto ηL (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0)) :
    ∀ x, HasDerivAt (fun t => q t x) (qd x) 0 := by
  have hγpos : (0 : ℝ) < 1 - γ := by linarith
  have hexp := abs_sub_resolvent_le hγ0 hγ1 hL hqm hqB hbell hqdm hqdB hqd
    hδb0 hδL0 hηL0 hb hLq hLqd
  intro x
  set g : ℝ → ℝ := fun t => (δb t + γ * δL t + γ * ηL t) / (1 - γ) with hgdef
  have hgT : Tendsto g (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0) := by
    have h := ((hδbT.add (hδLT.const_mul γ)).add (hηLT.const_mul γ)).div_const (1 - γ)
    simpa [hgdef] using h
  -- The slope sits within `g t` of `qd x` off `t = 0`.
  have hslope : ∀ᶠ t in nhdsWithin (0 : ℝ) {(0 : ℝ)}ᶜ,
      |slope (fun s => q s x) 0 t - qd x| ≤ g t := by
    refine eventually_nhdsWithin_of_forall fun t ht => ?_
    have htne : t ≠ 0 := ht
    have hta : (0 : ℝ) < |t| := abs_pos.2 htne
    have h := hexp t x
    have e : slope (fun s => q s x) 0 t - qd x
        = (q t x - q 0 x - t * qd x) / t := by
      rw [slope_def_field, sub_zero]
      field_simp [htne]
    rw [e, abs_div, div_le_iff₀ hta]
    calc |q t x - q 0 x - t * qd x| ≤ |t| * g t := by simpa [hgdef] using h
      _ = g t * |t| := by ring
  have hlow : ∀ᶠ t in nhdsWithin (0 : ℝ) {(0 : ℝ)}ᶜ,
      qd x - g t ≤ slope (fun s => q s x) 0 t :=
    hslope.mono fun t ht => by linarith [(abs_le.1 ht).1]
  have hhigh : ∀ᶠ t in nhdsWithin (0 : ℝ) {(0 : ℝ)}ᶜ,
      slope (fun s => q s x) 0 t ≤ qd x + g t :=
    hslope.mono fun t ht => by linarith [(abs_le.1 ht).2]
  have hL' : Tendsto (fun t => qd x - g t) (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds (qd x)) := by
    simpa using (tendsto_const_nhds (x := qd x)).sub hgT
  have hH' : Tendsto (fun t => qd x + g t) (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds (qd x)) := by
    simpa using (tendsto_const_nhds (x := qd x)).add hgT
  rw [hasDerivAt_iff_tendsto_slope]
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' hL' hH' hlow hhigh

/-! ## §4 Composition with a frozen averaging measure -/

/-- **The derivative of a linear functional of the resolvent.** The averaging measure `μ`
does not depend on the path parameter: freezing it is part of the differentiation contract,
not an inessential simplification. The rate is the integral of the resolvent of the
differentiated source — no occupancy, no adjoint, no representer. -/
theorem hasDerivAt_resolvent_integral {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    (μ : Measure X) [IsProbabilityMeasure μ]
    {L : ℝ → (X → ℝ) → X → ℝ} (hL : ∀ t, AvgOp (L t))
    {b q : ℝ → X → ℝ}
    (hqm : ∀ t, Measurable (q t)) {Bq : ℝ} (hqB : ∀ t x, |q t x| ≤ Bq)
    (hbell : ∀ t x, q t x = b t x + γ * L t (q t) x)
    {bd Ld qd : X → ℝ}
    (hqdm : Measurable qd) {Bd : ℝ} (hqdB : ∀ x, |qd x| ≤ Bd)
    (hqd : ∀ x, qd x = (bd x + γ * Ld x) + γ * L 0 qd x)
    {δb δL ηL : ℝ → ℝ}
    (hδb0 : ∀ t, 0 ≤ δb t) (hδL0 : ∀ t, 0 ≤ δL t) (hηL0 : ∀ t, 0 ≤ ηL t)
    (hb : ∀ t x, |b t x - b 0 x - t * bd x| ≤ |t| * δb t)
    (hLq : ∀ t x, |L t (q 0) x - L 0 (q 0) x - t * Ld x| ≤ |t| * δL t)
    (hLqd : ∀ t x, |L t qd x - L 0 qd x| ≤ ηL t)
    (hδbT : Tendsto δb (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (hδLT : Tendsto δL (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (hηLT : Tendsto ηL (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0)) :
    HasDerivAt (fun t => ∫ x, q t x ∂μ) (∫ x, qd x ∂μ) 0 := by
  have hγpos : (0 : ℝ) < 1 - γ := by linarith
  have hexp := abs_sub_resolvent_le hγ0 hγ1 hL hqm hqB hbell hqdm hqdB hqd
    hδb0 hδL0 hηL0 hb hLq hLqd
  set g : ℝ → ℝ := fun t => (δb t + γ * δL t + γ * ηL t) / (1 - γ) with hgdef
  have hgT : Tendsto g (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0) := by
    have h := ((hδbT.add (hδLT.const_mul γ)).add (hηLT.const_mul γ)).div_const (1 - γ)
    simpa [hgdef] using h
  -- The integral of the error is the error of the integrals.
  have hint : ∀ t, ∫ x, (q t x - q 0 x - t * qd x) ∂μ
      = (∫ x, q t x ∂μ) - (∫ x, q 0 x ∂μ) - t * ∫ x, qd x ∂μ := by
    intro t
    have i1 : Integrable (q t) μ := integrable_of_bdd (hqm t) (fun x => hqB t x)
    have i0 : Integrable (q 0) μ := integrable_of_bdd (hqm 0) (fun x => hqB 0 x)
    have id1 : Integrable (fun x => t * qd x) μ :=
      (integrable_of_bdd hqdm hqdB).const_mul t
    rw [integral_sub (f := fun x => q t x - q 0 x) (i1.sub i0) id1,
      integral_sub i1 i0, integral_const_mul]
  have hslope : ∀ᶠ t in nhdsWithin (0 : ℝ) {(0 : ℝ)}ᶜ,
      |slope (fun s => ∫ x, q s x ∂μ) 0 t - ∫ x, qd x ∂μ| ≤ g t := by
    refine eventually_nhdsWithin_of_forall fun t ht => ?_
    have htne : t ≠ 0 := ht
    have hta : (0 : ℝ) < |t| := abs_pos.2 htne
    have hbdd : |∫ x, (q t x - q 0 x - t * qd x) ∂μ| ≤ |t| * g t := by
      refine abs_integral_le_of_bdd
        (((hqm t).sub (hqm 0)).sub (hqdm.const_mul t)) ?_
      intro x
      simpa [hgdef] using hexp t x
    have e : slope (fun s => ∫ x, q s x ∂μ) 0 t - ∫ x, qd x ∂μ
        = (∫ x, (q t x - q 0 x - t * qd x) ∂μ) / t := by
      rw [slope_def_field, hint t, sub_zero]
      field_simp [htne]
    rw [e, abs_div, div_le_iff₀ hta]
    calc |∫ x, (q t x - q 0 x - t * qd x) ∂μ| ≤ |t| * g t := hbdd
      _ = g t * |t| := by ring
  have hlow : ∀ᶠ t in nhdsWithin (0 : ℝ) {(0 : ℝ)}ᶜ,
      (∫ x, qd x ∂μ) - g t ≤ slope (fun s => ∫ x, q s x ∂μ) 0 t :=
    hslope.mono fun t ht => by linarith [(abs_le.1 ht).1]
  have hhigh : ∀ᶠ t in nhdsWithin (0 : ℝ) {(0 : ℝ)}ᶜ,
      slope (fun s => ∫ x, q s x ∂μ) 0 t ≤ (∫ x, qd x ∂μ) + g t :=
    hslope.mono fun t ht => by linarith [(abs_le.1 ht).2]
  have hL' : Tendsto (fun t => (∫ x, qd x ∂μ) - g t) (nhdsWithin 0 {(0 : ℝ)}ᶜ)
      (nhds (∫ x, qd x ∂μ)) := by
    simpa using (tendsto_const_nhds (x := ∫ x, qd x ∂μ)).sub hgT
  have hH' : Tendsto (fun t => (∫ x, qd x ∂μ) + g t) (nhdsWithin 0 {(0 : ℝ)}ᶜ)
      (nhds (∫ x, qd x ∂μ)) := by
    simpa using (tendsto_const_nhds (x := ∫ x, qd x ∂μ)).add hgT
  rw [hasDerivAt_iff_tendsto_slope]
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' hL' hH' hlow hhigh

end Abstract

/-! ## §5 The kernel instance and the value fixed point

`Kop` is an `AvgOp`, so §2–§4 apply to the value fixed point of `AutoEIF.DiscountedOPE`
with the candidate derivative DEFINED as a second `qfun`. The claims below are about the
discounted resolvent only; no model clause, no influence function, no tangent space. -/

section Kernels

variable {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]

/-- **`Kop πE κS` is a sup-norm averaging operator.** The four fields are `Kop_meas`,
`Kop_abs_le`, `Kop_sub` and the scalar pull-out of the two Bochner integrals. -/
theorem avgOp_Kop (πE : Kernel σ α) (κS : Kernel (σ × α) σ)
    [IsMarkovKernel πE] [IsMarkovKernel κS] : AvgOp (Kop πE κS) where
  meas := fun _f hf => Kop_meas hf
  bdd := fun _f _M hf hM => Kop_abs_le hf hM
  sub := fun _f _g _M _N hf hg hM hN x => Kop_sub hf hg hM hN x
  smul := fun f _M c hf _hM x => by
    have hV : ∀ s, Vop πE (fun y => c * f y) s = c * Vop πE f s := fun s => by
      show ∫ a, c * f (s, a) ∂(πE s) = c * ∫ a, f (s, a) ∂(πE s)
      exact integral_const_mul c _
    show ∫ s', Vop πE (fun y => c * f y) s' ∂(κS x) = c * ∫ s', Vop πE f s' ∂(κS x)
    simp_rw [hV]
    exact integral_const_mul c _

/-- **The differentiated Bellman equation is the same discounted resolvent.** Its bounded
solution exists because it is a `qfun`, and it satisfies the differentiated equation
because `qfun_bellman` applies to the new source; neither fact is new analysis. -/
theorem qfun_differentiated_bellman {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    (πE : Kernel σ α) (κS : Kernel (σ × α) σ)
    [IsMarkovKernel πE] [IsMarkovKernel κS]
    {bd Ld : σ × α → ℝ} (hbdm : Measurable bd) (hLdm : Measurable Ld)
    {Bb BL : ℝ} (hbdB : ∀ x, |bd x| ≤ Bb) (hLdB : ∀ x, |Ld x| ≤ BL)
    (x : σ × α) :
    qfun γ πE κS (fun y => bd y + γ * Ld y) x
      = (bd x + γ * Ld x)
        + γ * Kop πE κS (qfun γ πE κS (fun y => bd y + γ * Ld y)) x := by
  have hm : Measurable fun y => bd y + γ * Ld y := hbdm.add (hLdm.const_mul γ)
  have hM : ∀ y, |bd y + γ * Ld y| ≤ Bb + |γ| * BL := by
    intro y
    calc |bd y + γ * Ld y| ≤ |bd y| + |γ * Ld y| := abs_add_le _ _
      _ ≤ Bb + |γ| * BL := by
          refine add_le_add (hbdB y) ?_
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (hLdB y) (abs_nonneg γ)
  exact qfun_bellman hγ0 hγ1 hm hM x

/-- **The candidate derivative is the unique bounded solution of the differentiated
equation.** A corollary of `qfun_unique`, not the engine of the differentiability proof. -/
theorem qfun_differentiated_unique {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    (πE : Kernel σ α) (κS : Kernel (σ × α) σ)
    [IsMarkovKernel πE] [IsMarkovKernel κS]
    {bd Ld : σ × α → ℝ} (hbdm : Measurable bd) (hLdm : Measurable Ld)
    {Bb BL : ℝ} (hbdB : ∀ x, |bd x| ≤ Bb) (hLdB : ∀ x, |Ld x| ≤ BL)
    {qd : σ × α → ℝ} (hqdm : Measurable qd) {Bd : ℝ} (hqdB : ∀ x, |qd x| ≤ Bd)
    (hqd : ∀ x, qd x = (bd x + γ * Ld x) + γ * Kop πE κS qd x) :
    qd = qfun γ πE κS (fun y => bd y + γ * Ld y) := by
  have hm : Measurable fun y => bd y + γ * Ld y := hbdm.add (hLdm.const_mul γ)
  have hM : ∀ y, |bd y + γ * Ld y| ≤ Bb + |γ| * BL := by
    intro y
    calc |bd y + γ * Ld y| ≤ |bd y| + |γ * Ld y| := abs_add_le _ _
      _ ≤ Bb + |γ| * BL := by
          refine add_le_add (hbdB y) ?_
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (hLdB y) (abs_nonneg γ)
  exact qfun_unique hγ0 hγ1 hm hM hqdm hqdB hqd

/-- **The derivative of the value fixed point along a path of transition kernels and mean
rewards, with the evaluation policy FROZEN.**

The evaluation policy `πE` does not move: in the discounted off-policy setting it is the
known evaluation policy, so the averaging operator moves only through the transition
kernel. The source `r t` moves (it carries the conditional mean reward). The candidate
derivative is `qfun γ πE (κS 0) (rd + γ · Kd)`, where `rd` is the source derivative and
`Kd` is the derivative of `Kop πE (κS ·) (q 0)`, the operator path applied to the frozen
baseline solution. -/
theorem hasDerivAt_qfun_of_path {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    (πE : Kernel σ α) [IsMarkovKernel πE]
    (κS : ℝ → Kernel (σ × α) σ) [hκ : ∀ t, IsMarkovKernel (κS t)]
    (r : ℝ → σ × α → ℝ) (hrm : ∀ t, Measurable (r t)) {M : ℝ}
    (hrM : ∀ t x, |r t x| ≤ M)
    {rd Kd : σ × α → ℝ} (hrdm : Measurable rd) (hKdm : Measurable Kd)
    {Br BK : ℝ} (hrdB : ∀ x, |rd x| ≤ Br) (hKdB : ∀ x, |Kd x| ≤ BK)
    {δr δK ηK : ℝ → ℝ}
    (hδr0 : ∀ t, 0 ≤ δr t) (hδK0 : ∀ t, 0 ≤ δK t) (hηK0 : ∀ t, 0 ≤ ηK t)
    (hr : ∀ t x, |r t x - r 0 x - t * rd x| ≤ |t| * δr t)
    (hK : ∀ t x, |Kop πE (κS t) (qfun γ πE (κS 0) (r 0)) x
      - Kop πE (κS 0) (qfun γ πE (κS 0) (r 0)) x - t * Kd x| ≤ |t| * δK t)
    (hKd : ∀ t x, |Kop πE (κS t) (qfun γ πE (κS 0) (fun y => rd y + γ * Kd y)) x
      - Kop πE (κS 0) (qfun γ πE (κS 0) (fun y => rd y + γ * Kd y)) x| ≤ ηK t)
    (hδrT : Tendsto δr (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (hδKT : Tendsto δK (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (hηKT : Tendsto ηK (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0)) :
    ∀ x, HasDerivAt (fun t => qfun γ πE (κS t) (r t) x)
      (qfun γ πE (κS 0) (fun y => rd y + γ * Kd y) x) 0 := by
  have hγpos : (0 : ℝ) < 1 - γ := by linarith
  set qd : σ × α → ℝ := qfun γ πE (κS 0) (fun y => rd y + γ * Kd y) with hqddef
  have hsm : Measurable fun y => rd y + γ * Kd y := hrdm.add (hKdm.const_mul γ)
  have hsM : ∀ y, |rd y + γ * Kd y| ≤ Br + |γ| * BK := by
    intro y
    calc |rd y + γ * Kd y| ≤ |rd y| + |γ * Kd y| := abs_add_le _ _
      _ ≤ Br + |γ| * BK := by
          refine add_le_add (hrdB y) ?_
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (hKdB y) (abs_nonneg γ)
  have hqdm : Measurable qd := qfun_meas hγ0 hγ1 hsm hsM
  have hqdB : ∀ x, |qd x| ≤ (Br + |γ| * BK) / (1 - γ) := qfun_abs_le hγ0 hγ1 hsm hsM
  have hqd : ∀ x, qd x = ((rd x + γ * Kd x)) + γ * Kop πE (κS 0) qd x :=
    qfun_bellman hγ0 hγ1 hsm hsM
  refine hasDerivAt_resolvent (L := fun t => Kop πE (κS t))
    (b := r) (q := fun t => qfun γ πE (κS t) (r t))
    (bd := rd) (Ld := Kd) (qd := qd)
    hγ0 hγ1 (fun t => avgOp_Kop πE (κS t))
    (fun t => qfun_meas hγ0 hγ1 (hrm t) (hrM t))
    (fun t x => qfun_abs_le hγ0 hγ1 (hrm t) (hrM t) x)
    (fun t x => qfun_bellman hγ0 hγ1 (hrm t) (hrM t) x)
    hqdm hqdB ?_ hδr0 hδK0 hηK0 hr ?_ ?_ hδrT hδKT hηKT
  · intro x; simpa [hqddef] using hqd x
  · intro t x; simpa [hqddef] using hK t x
  · intro t x; simpa [hqddef] using hKd t x

/-- **The normalised discounted value functional of a known initial law, differentiated.**

`rhoVal γ ν0 πE κS r = (1 − γ) ∫ v dν0` and `∫ v dν0 = ∫ q d(ν0 ⊗ₘ πE)`, so with `ν0` and
`πE` frozen the averaging measure `ν0 ⊗ₘ πE` is frozen and §4 applies directly. -/
theorem integral_vfun_eq_integral_qfun {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    (ν0 : Measure σ) [IsProbabilityMeasure ν0]
    (πE : Kernel σ α) (κS : Kernel (σ × α) σ)
    [IsMarkovKernel πE] [IsMarkovKernel κS]
    {r : σ × α → ℝ} (hr : Measurable r) {M : ℝ} (hM : ∀ x, |r x| ≤ M) :
    ∫ s, vfun γ πE κS r s ∂ν0 = ∫ x, qfun γ πE κS r x ∂(ν0 ⊗ₘ πE) := by
  have hq : Measurable (qfun γ πE κS r) := qfun_meas hγ0 hγ1 hr hM
  have hqb : ∀ x, |qfun γ πE κS r x| ≤ M / (1 - γ) := qfun_abs_le hγ0 hγ1 hr hM
  exact (Measure.integral_compProd (μ := ν0) (κ := πE) (integrable_of_bdd hq hqb)).symm

/-- **The derivative of the normalised discounted value.** The rate is
`(1 − γ) ∫ qd d(ν0 ⊗ₘ πE)` with `qd` the resolvent of the differentiated source. This is
the fixed-point differentiation step ONLY: turning this rate into an occupancy-weighted
pairing is the adjoint step (`DiscountedOPELaw.adjoint`), which is not touched here. -/
theorem hasDerivAt_rhoVal_of_path {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    (ν0 : Measure σ) [IsProbabilityMeasure ν0]
    (πE : Kernel σ α) [IsMarkovKernel πE]
    (κS : ℝ → Kernel (σ × α) σ) [hκ : ∀ t, IsMarkovKernel (κS t)]
    (r : ℝ → σ × α → ℝ) (hrm : ∀ t, Measurable (r t)) {M : ℝ}
    (hrM : ∀ t x, |r t x| ≤ M)
    {rd Kd : σ × α → ℝ} (hrdm : Measurable rd) (hKdm : Measurable Kd)
    {Br BK : ℝ} (hrdB : ∀ x, |rd x| ≤ Br) (hKdB : ∀ x, |Kd x| ≤ BK)
    {δr δK ηK : ℝ → ℝ}
    (hδr0 : ∀ t, 0 ≤ δr t) (hδK0 : ∀ t, 0 ≤ δK t) (hηK0 : ∀ t, 0 ≤ ηK t)
    (hr : ∀ t x, |r t x - r 0 x - t * rd x| ≤ |t| * δr t)
    (hK : ∀ t x, |Kop πE (κS t) (qfun γ πE (κS 0) (r 0)) x
      - Kop πE (κS 0) (qfun γ πE (κS 0) (r 0)) x - t * Kd x| ≤ |t| * δK t)
    (hKd : ∀ t x, |Kop πE (κS t) (qfun γ πE (κS 0) (fun y => rd y + γ * Kd y)) x
      - Kop πE (κS 0) (qfun γ πE (κS 0) (fun y => rd y + γ * Kd y)) x| ≤ ηK t)
    (hδrT : Tendsto δr (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (hδKT : Tendsto δK (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0))
    (hηKT : Tendsto ηK (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds 0)) :
    HasDerivAt (fun t => rhoVal γ ν0 πE (κS t) (r t))
      ((1 - γ) * ∫ x, qfun γ πE (κS 0) (fun y => rd y + γ * Kd y) x ∂(ν0 ⊗ₘ πE)) 0 := by
  have hγpos : (0 : ℝ) < 1 - γ := by linarith
  set qd : σ × α → ℝ := qfun γ πE (κS 0) (fun y => rd y + γ * Kd y) with hqddef
  have hsm : Measurable fun y => rd y + γ * Kd y := hrdm.add (hKdm.const_mul γ)
  have hsM : ∀ y, |rd y + γ * Kd y| ≤ Br + |γ| * BK := by
    intro y
    calc |rd y + γ * Kd y| ≤ |rd y| + |γ * Kd y| := abs_add_le _ _
      _ ≤ Br + |γ| * BK := by
          refine add_le_add (hrdB y) ?_
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (hKdB y) (abs_nonneg γ)
  have hqdm : Measurable qd := qfun_meas hγ0 hγ1 hsm hsM
  have hqdB : ∀ x, |qd x| ≤ (Br + |γ| * BK) / (1 - γ) := qfun_abs_le hγ0 hγ1 hsm hsM
  have hqd : ∀ x, qd x = ((rd x + γ * Kd x)) + γ * Kop πE (κS 0) qd x :=
    qfun_bellman hγ0 hγ1 hsm hsM
  have hbase : HasDerivAt (fun t => ∫ x, qfun γ πE (κS t) (r t) x ∂(ν0 ⊗ₘ πE))
      (∫ x, qd x ∂(ν0 ⊗ₘ πE)) 0 := by
    refine hasDerivAt_resolvent_integral (L := fun t => Kop πE (κS t))
      (b := r) (q := fun t => qfun γ πE (κS t) (r t))
      (bd := rd) (Ld := Kd) (qd := qd)
      hγ0 hγ1 (ν0 ⊗ₘ πE) (fun t => avgOp_Kop πE (κS t))
      (fun t => qfun_meas hγ0 hγ1 (hrm t) (hrM t))
      (fun t x => qfun_abs_le hγ0 hγ1 (hrm t) (hrM t) x)
      (fun t x => qfun_bellman hγ0 hγ1 (hrm t) (hrM t) x)
      hqdm hqdB ?_ hδr0 hδK0 hηK0 hr ?_ ?_ hδrT hδKT hηKT
    · intro x; simpa [hqddef] using hqd x
    · intro t x; simpa [hqddef] using hK t x
    · intro t x; simpa [hqddef] using hKd t x
  have hrewrite : ∀ t, rhoVal γ ν0 πE (κS t) (r t)
      = (1 - γ) * ∫ x, qfun γ πE (κS t) (r t) x ∂(ν0 ⊗ₘ πE) := by
    intro t
    show (1 - γ) * ∫ s, vfun γ πE (κS t) (r t) s ∂ν0 = _
    rw [integral_vfun_eq_integral_qfun hγ0 hγ1 ν0 πE (κS t) (hrm t) (hrM t)]
  have := hbase.const_mul (1 - γ)
  refine this.congr_of_eventuallyEq ?_
  exact Filter.Eventually.of_forall fun t => (hrewrite t)

end Kernels

/-! ## Axiom audit -/

#print axioms abs_le_of_resolvent_eq
#print axioms eq_of_resolvent_eq
#print axioms abs_sub_resolvent_le
#print axioms hasDerivAt_resolvent
#print axioms hasDerivAt_resolvent_integral
#print axioms avgOp_Kop
#print axioms qfun_differentiated_bellman
#print axioms qfun_differentiated_unique
#print axioms hasDerivAt_qfun_of_path
#print axioms integral_vfun_eq_integral_qfun
#print axioms hasDerivAt_rhoVal_of_path

end AutoEIF.DiscountedResolventDerivative
