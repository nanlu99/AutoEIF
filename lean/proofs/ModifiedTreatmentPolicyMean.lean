/-
# The analytic core of the modified-treatment-policy mean

The estimand is the `τ = 1` g-formula for a **deterministic modified treatment
policy** `d` on a discrete exposure:

    θ(P) = Σ_{a,l} m(d(a), l) · f_{A,L}(a, l)   =   E_P[ m(d(A), L) ],

with `O = (Y, A, L)`, `A` in a finite exposure support, `L` in a finite
covariate support, `m(a,l) = E_P[Y | A = a, L = l]` and `f_{A,L}` the joint
mass of `(A, L)`. The candidate carries the **intervention density ratio**

    r(a,l) = g^d(a|l) / g(a|l) = (Σ_s 1{d(s) = a} f_{A,L}(s,l)) / f_{A,L}(a,l)

rather than an indicator over a propensity, and is

    φ(o) = r(a,l) · (y − m(a,l))  +  m(d(a), l)  −  θ.

The route is `modified_treatment_policy_mean` (see `docs/formal-verification.md`); this
file is the machine-checked core of its proof:

* `exists_pos_lower_bound`, `ratio_mul_den`, `exists_ratio_bound` — the density
  ratio is **well defined** (it solves `r · f = g^d`, not the junk value of a
  division by zero) and **bounded**, both derived from cell positivity alone;
* `sum_policy_reindex` — the exchange of summation that *produces* `r`:
  re-weighting by the policy `d` on the left is re-weighting by the ratio on the
  right. This is the discrete counterpart of the change of variables that turns
  the g-formula weighting into density-ratio weighting;
* `memLp2_mul_of_bounded`, `resid_condExp_eq_zero`,
  `integral_mul_eq_zero_of_condExp_eq_zero`,
  `weighted_residual_memLp_and_mean_zero` — the four measure-theoretic facts,
  in the shape `lean/proofs/FixedReferenceMean.lean` proves them (restated here
  rather than imported, for the reason that file gives: a certificate inlines
  its prelude's text, so each prelude has to stand alone);
* `candidate_memLp`, `candidate_integral_eq_zero`, `centring_constant_unique`,
  `representation`, `candidate_memLp_and_mean_zero` — the assembly.

## The centring constant

`centring_constant_unique` proves the constant rather than assuming it: for a
real `θ`, `∫ φ_θ dP = 0` **iff** `θ = target`, where `target = E_P[m(d(A),L)]`
is the estimand itself. So the constant is **one** copy of `ψ`. It is derived,
not carried over: the intervention `d` is a fixed known map, so the shifted
weight `f_{A,L}(a,l)` under the policy is the law's own marginal and no second
copy of the functional appears. The stochastic dose-response surrogate
(`StochasticDoseResponse.lean`), whose intervention
density is itself a functional of `P`, centres at `2ψ`; nothing in this file
would let that constant be substituted here, because
`centring_constant_unique` is an iff.

## Scope

Nothing in this file mentions an influence function, a candidate-for-
certification, a tangent space, or efficiency. Every statement is about a
probability measure, a sub-σ-algebra, a finite mass function and real-valued
functions. `representation` is stated **against the compiled derivative** — the
kernel `K` of the compiled derivative stated above — and says that the
candidate pairs with every mean-zero score exactly as `K` does; it does not
derive `K` from the functional: the compiled derivative is the starting point
(`docs/trust-model.md`).

`ModifiedTreatmentPolicyMeanWitness.lean` exhibits a law satisfying every
hypothesis below, with the ratio non-constant and the candidate not identically
zero, so that none of this is vacuous.
-/
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.ModifiedTreatmentPolicyMean

noncomputable section

/-! ## Part 1 — the intervention density ratio on a finite exposure support

Everything in this part is finite algebra: no measure, no σ-algebra. `fAL` is
the joint mass of `(A, L)`, `d` the deterministic policy. Because `d : α → α`,
admissibility (`d(𝒜) ⊆ 𝒜`) is carried by the type and cannot be violated. -/

section Ratio

variable {α ι : Type*} [Fintype α] [DecidableEq α] [Fintype ι]

/-- The post-intervention joint mass, `g^d(a|l)·f_L(l) = Σ_s 1{d(s)=a} f_{A,L}(s,l)`.

This is the discrete post-intervention mass; the covariate marginal cancels from the
ratio below, so it is not carried. -/
def shiftedMass (d : α → α) (fAL : α → ι → ℝ) (a : α) (l : ι) : ℝ :=
  ∑ s, if d s = a then fAL s l else 0

/-- The intervention density ratio `r(a,l) = g^d(a|l)/g(a|l)`. -/
def ratio (d : α → α) (fAL : α → ι → ℝ) (a : α) (l : ι) : ℝ :=
  shiftedMass d fAL a l / fAL a l

theorem shiftedMass_nonneg {d : α → α} {fAL : α → ι → ℝ}
    (h : ∀ a l, 0 ≤ fAL a l) (a : α) (l : ι) : 0 ≤ shiftedMass d fAL a l := by
  refine Finset.sum_nonneg fun s _ => ?_
  by_cases hs : d s = a
  · simpa [hs] using h s l
  · simp [hs]

theorem shiftedMass_le_colSum {d : α → α} {fAL : α → ι → ℝ}
    (h : ∀ a l, 0 ≤ fAL a l) (a : α) (l : ι) :
    shiftedMass d fAL a l ≤ ∑ s, fAL s l := by
  refine Finset.sum_le_sum fun s _ => ?_
  by_cases hs : d s = a
  · simp [hs]
  · simpa [hs] using h s l

/-- **The ratio is well defined**: it solves the defining equation
`r(a,l)·f_{A,L}(a,l) = g^d(a|l)·f_L(l)` rather than being the junk value Lean
assigns to a division by zero. Cell positivity is exactly what buys this. -/
theorem ratio_mul_den {d : α → α} {fAL : α → ι → ℝ} {a : α} {l : ι}
    (h : fAL a l ≠ 0) : ratio d fAL a l * fAL a l = shiftedMass d fAL a l := by
  rw [ratio, div_mul_eq_mul_div, mul_div_assoc, div_self h, mul_one]

/-- **Cell positivity on a finite support gives a uniform lower bound.**
This is the step that turns cell positivity (a pointwise strict inequality)
into the `ε` the bound below is taken over. -/
theorem exists_pos_lower_bound [Nonempty α] [Nonempty ι] (fAL : α → ι → ℝ)
    (hpos : ∀ a l, 0 < fAL a l) : ∃ ε : ℝ, 0 < ε ∧ ∀ a l, ε ≤ fAL a l := by
  obtain ⟨p, -, hp⟩ := Finset.exists_min_image (Finset.univ : Finset (α × ι))
    (fun q => fAL q.1 q.2) ⟨Classical.arbitrary (α × ι), Finset.mem_univ _⟩
  exact ⟨fAL p.1 p.2, hpos _ _, fun a l => hp (a, l) (Finset.mem_univ _)⟩

/-- Any function on a finite support is bounded. Used for the regression `m`,
whose boundedness is therefore derived and not assumed. -/
theorem exists_abs_bound [Nonempty α] [Nonempty ι] (g : α → ι → ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ a l, |g a l| ≤ C := by
  obtain ⟨p, -, hp⟩ := Finset.exists_max_image (Finset.univ : Finset (α × ι))
    (fun q => |g q.1 q.2|) ⟨Classical.arbitrary (α × ι), Finset.mem_univ _⟩
  exact ⟨|g p.1 p.2|, abs_nonneg _, fun a l => hp (a, l) (Finset.mem_univ _)⟩

/-- **Hypotheses ⟨cell positivity⟩ + ⟨total mass⟩ ⟹ a bounded ratio.**
`0 ≤ r ≤ M/ε`, with `ε` the smallest cell and `M` a bound on each column sum.
Nothing here is a conclusion of the route: `r` is the ratio of two explicit
finite sums and the bound is derived. -/
theorem exists_ratio_bound [Nonempty α] [Nonempty ι] (d : α → α) (fAL : α → ι → ℝ)
    (M : ℝ) (hpos : ∀ a l, 0 < fAL a l) (hmass : ∀ l, ∑ s, fAL s l ≤ M) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ a l, |ratio d fAL a l| ≤ C := by
  obtain ⟨ε, hε, hlow⟩ := exists_pos_lower_bound fAL hpos
  have hnn : ∀ a l, 0 ≤ fAL a l := fun a l => (hpos a l).le
  have hMnn : 0 ≤ M := by
    have h0 := shiftedMass_nonneg (d := d) hnn (Classical.arbitrary α)
      (Classical.arbitrary ι)
    have h1 := shiftedMass_le_colSum (d := d) hnn (Classical.arbitrary α)
      (Classical.arbitrary ι)
    exact le_trans h0 (le_trans h1 (hmass _))
  refine ⟨M / ε, div_nonneg hMnn hε.le, fun a l => ?_⟩
  have hd : (0 : ℝ) < fAL a l := hpos a l
  have hnum0 : 0 ≤ shiftedMass d fAL a l := shiftedMass_nonneg hnn a l
  have hnumM : shiftedMass d fAL a l ≤ M :=
    le_trans (shiftedMass_le_colSum hnn a l) (hmass l)
  have hrnn : 0 ≤ ratio d fAL a l :=
    div_nonneg hnum0 hd.le
  rw [abs_of_nonneg hrnn, ← sub_nonneg]
  have hdne : fAL a l ≠ 0 := ne_of_gt hd
  have hεne : ε ≠ 0 := ne_of_gt hε
  have expand : M / ε - ratio d fAL a l
      = (M * fAL a l - shiftedMass d fAL a l * ε) * ((fAL a l)⁻¹ * ε⁻¹) := by
    rw [ratio]
    field_simp
  rw [expand]
  refine mul_nonneg ?_ (le_of_lt (mul_pos (inv_pos.mpr hd) (inv_pos.mpr hε)))
  nlinarith [mul_le_mul_of_nonneg_left (hlow a l) hMnn,
             mul_le_mul_of_nonneg_right hnumM hε.le]

/-- **Where the density ratio comes from.**

Re-weighting a function of the exposure by the policy `d` against the true mass
is the same as re-weighting it by the intervention mass. Exchanging the order of
summation and collecting the coefficient of each level `b = d(a)` is exactly
the change of variables that turns the g-formula weighting into density-ratio
weighting, and the coefficient it collects is `shiftedMass`, i.e. `r · f_{A,L}`. -/
theorem sum_policy_reindex (d : α → α) (fAL : α → ι → ℝ) (c : α → ℝ) (l : ι) :
    ∑ a, c (d a) * fAL a l = ∑ b, c b * shiftedMass d fAL b l := by
  have h : ∀ b : α, c b * shiftedMass d fAL b l
      = ∑ a : α, (if d a = b then c (d a) * fAL a l else 0) := by
    intro b
    rw [shiftedMass, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    by_cases hb : d a = b <;> simp [hb]
  rw [Finset.sum_congr rfl fun b (_ : b ∈ Finset.univ) => h b, Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp

/-- The same statement with the ratio made explicit, which is the form the
measure-theoretic part consumes. -/
theorem sum_policy_reindex_ratio (d : α → α) (fAL : α → ι → ℝ) (c : α → ℝ)
    (l : ι) (hpos : ∀ a l, 0 < fAL a l) :
    ∑ a, c (d a) * fAL a l = ∑ b, ratio d fAL b l * c b * fAL b l := by
  rw [sum_policy_reindex d fAL c l]
  refine Finset.sum_congr rfl fun b _ => ?_
  have h : ratio d fAL b l * fAL b l = shiftedMass d fAL b l :=
    ratio_mul_den (ne_of_gt (hpos b l))
  rw [← h]
  ring

end Ratio

/-! ## Part 2 — the measure-theoretic core

These four are `lean/proofs/FixedReferenceMean.lean`'s, restated. They are
statements about a measure, a sub-σ-algebra and two real functions; none of them
knows what a policy is. -/

section Core

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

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

/-- **The conditional-mean identity ⟹ the outcome residual is conditionally
centred.** `hnuis` pins the registered regression symbol to the true conditional
mean under the same `P`; it mentions no candidate. -/
theorem resid_condExp_eq_zero {P : Measure[m₀] Ω} [IsProbabilityMeasure P]
    {m : MeasurableSpace Ω} (hm : m ≤ m₀) {Y My : Ω → ℝ}
    (hYint : Integrable Y P) (hMyint : Integrable My P)
    (hMySM : StronglyMeasurable[m] My)
    (hnuis : P[Y | m] =ᵐ[P] My) :
    P[fun ω => Y ω - My ω | m] =ᵐ[P] 0 := by
  have hsub : P[fun ω => Y ω - My ω | m] =ᵐ[P] P[Y | m] - P[My | m] :=
    condExp_sub hYint hMyint m
  have hself : P[My | m] = My := condExp_of_stronglyMeasurable hm hMySM hMyint
  filter_upwards [hsub, hnuis] with ω e1 e2
  rw [e1]
  simp only [Pi.sub_apply, hself, e2]
  simp

/-- A `m`-measurable factor times a conditionally centred factor integrates to
zero. -/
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

/-- The two conclusions the weighted-residual term needs, from premises about
the law alone. `My ∈ L²` is *derived* from conditional Jensen plus the nuisance
identity, not assumed. -/
theorem weighted_residual_memLp_and_mean_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    {W Y My : Ω → ℝ} {C : ℝ}
    (hWm : StronglyMeasurable[m] W) (hb : ∀ᵐ ω ∂P, |W ω| ≤ C)
    (hMySM : StronglyMeasurable[m] My)
    (hY2 : MemLp Y 2 P)
    (hnuis : P[Y | m] =ᵐ[P] My) :
    MemLp (fun ω => W ω * (Y ω - My ω)) 2 P
      ∧ ∫ ω, W ω * (Y ω - My ω) ∂P = 0 := by
  have hMy2 : MemLp My 2 P := MemLp.ae_eq hnuis (hY2.condExp (m := m))
  have hU2 : MemLp (fun ω => Y ω - My ω) 2 P := hY2.sub hMy2
  have hWU2 : MemLp (fun ω => W ω * (Y ω - My ω)) 2 P :=
    memLp2_mul_of_bounded ((hWm.mono hm).aestronglyMeasurable) hb hU2
  refine ⟨hWU2, ?_⟩
  have hUint : Integrable (fun ω => Y ω - My ω) P := hU2.integrable (by norm_num)
  have hWUint : Integrable (fun ω => W ω * (Y ω - My ω)) P :=
    hWU2.integrable (by norm_num)
  have hUc : P[fun ω => Y ω - My ω | m] =ᵐ[P] 0 :=
    resid_condExp_eq_zero hm (hY2.integrable (by norm_num))
      (hMy2.integrable (by norm_num)) hMySM hnuis
  exact integral_mul_eq_zero_of_condExp_eq_zero hm hWm hUint hWUint hUc

end Core

/-! ## Part 3 — the assembly -/

section E01

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {α ι : Type*}
  [Fintype α] [DecidableEq α] [Fintype ι] [Nonempty α] [Nonempty ι]

/-- The regression at the *observed* cell, `m(A, L)`. -/
def regAt (m : α → ι → ℝ) (A : Ω → α) (L : Ω → ι) : Ω → ℝ :=
  fun ω => m (A ω) (L ω)

/-- The regression at the *shifted* cell, `m(d(A), L)`. -/
def regShift (d : α → α) (m : α → ι → ℝ) (A : Ω → α) (L : Ω → ι) : Ω → ℝ :=
  fun ω => m (d (A ω)) (L ω)

/-- The intervention density ratio at the observed cell, `r(A, L)`. -/
def ratioAt (d : α → α) (fAL : α → ι → ℝ) (A : Ω → α) (L : Ω → ι) : Ω → ℝ :=
  fun ω => ratio d fAL (A ω) (L ω)

/-- **The estimand.** `θ(P) = E_P[m(d(A), L)]`, i.e. the `τ = 1` g-formula
`Σ_{a,l} m(d(a),l) f_{A,L}(a,l)` — see `target_eq_sum` below, which is that
identity. -/
def target (P : Measure[m₀] Ω) (d : α → α) (m : α → ι → ℝ) (A : Ω → α)
    (L : Ω → ι) : ℝ :=
  ∫ ω, regShift d m A L ω ∂P

/-- **The compiled derivative's kernel**: `DΨ[s] = ∫ K·s·f dμ` with
`K(y,a,l) = r(a,l)(y − m(a,l)) + m(d(a),l)`.

This file takes `K` as given: the compiled derivative is the starting point
(`docs/trust-model.md`). What is proved below is that the candidate represents
`K` on mean-zero scores. -/
def kernel (d : α → α) (fAL m : α → ι → ℝ) (A : Ω → α) (L : Ω → ι)
    (Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => ratioAt d fAL A L ω * (Y ω - regAt m A L ω) + regShift d m A L ω

/-- **The candidate**:
`φ(o) = r(a,l)(y − m(a,l)) + m(d(a),l) − θ`. -/
def candidate (d : α → α) (fAL m : α → ι → ℝ) (A : Ω → α) (L : Ω → ι)
    (Y : Ω → ℝ) (θ : ℝ) : Ω → ℝ :=
  fun ω =>
    ratioAt d fAL A L ω * (Y ω - regAt m A L ω) + regShift d m A L ω - θ

/-- `K − φ = θ`, a constant: the difference the route reports. -/
theorem kernel_sub_candidate (d : α → α) (fAL m : α → ι → ℝ) (A : Ω → α)
    (L : Ω → ι) (Y : Ω → ℝ) (θ : ℝ) (ω : Ω) :
    kernel d fAL m A L Y ω - candidate d fAL m A L Y θ ω = θ := by
  simp [kernel, candidate]

variable {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {mSub : MeasurableSpace Ω}
  {A : Ω → α} {L : Ω → ι} {Y : Ω → ℝ} {d : α → α} {fAL m : α → ι → ℝ}

/-! ### Consequences of the discrete-law hypothesis -/

/-- The total mass is one. Derived from the discrete-law hypothesis, not
assumed. -/
theorem total_mass_eq_one
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l) :
    ∑ a, ∑ l, fAL a l = 1 := by
  have h := hlaw (fun _ _ => (1 : ℝ))
  simp only [one_mul] at h
  rw [← h]
  simp

/-- Each column sum is at most one, so `M = 1` serves in `exists_ratio_bound`. -/
theorem colSum_le_one
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) (l : ι) : ∑ a, fAL a l ≤ 1 := by
  rw [← total_mass_eq_one (A := A) (L := L) hlaw]
  refine Finset.sum_le_sum fun a _ => ?_
  exact Finset.single_le_sum (f := fun l' => fAL a l')
    (fun l' _ => (hpos a l').le) (Finset.mem_univ l)

/-- The ratio is bounded, with `M = 1`. -/
theorem exists_ratioAt_bound
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ ω, |ratioAt d fAL A L ω| ≤ C := by
  obtain ⟨C, hC0, hC⟩ := exists_ratio_bound d fAL 1 hpos
    (colSum_le_one (A := A) (L := L) hlaw hpos)
  exact ⟨C, hC0, fun ω => hC _ _⟩

/-- Any function of `(A, L)` is in `L²`: it takes finitely many values. -/
theorem memLp_of_cellFun (hsub : mSub ≤ m₀)
    (hmeasAL : ∀ g : α → ι → ℝ, StronglyMeasurable[mSub] (fun ω => g (A ω) (L ω)))
    (g : α → ι → ℝ) : MemLp (fun ω => g (A ω) (L ω)) 2 P := by
  obtain ⟨C, _, hC⟩ := exists_abs_bound g
  refine MemLp.of_bound (((hmeasAL g).mono hsub).aestronglyMeasurable) C ?_
  filter_upwards with ω
  simpa [Real.norm_eq_abs] using hC (A ω) (L ω)

/-! ### The target, in three equal forms -/

/-- The estimand written as the g-formula sum. -/
theorem target_eq_sum
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l) :
    target P d m A L = ∑ a, ∑ l, m (d a) l * fAL a l :=
  hlaw (fun a l => m (d a) l)

/-- **The g-formula weighting equals the density-ratio weighting.**
`E_P[m(d(A),L)] = E_P[r(A,L)·m(A,L)]`. This is `sum_policy_reindex` transported
across the discrete law, and it is where `r` enters the measure-theoretic
argument. -/
theorem target_eq_ratio_weighted
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) :
    target P d m A L = ∫ ω, ratioAt d fAL A L ω * regAt m A L ω ∂P := by
  have key : ∀ l : ι, ∑ a, m (d a) l * fAL a l
      = ∑ a, ratio d fAL a l * m a l * fAL a l :=
    fun l => sum_policy_reindex_ratio d fAL (fun a => m a l) l hpos
  have h1 : ∫ ω, ratioAt d fAL A L ω * regAt m A L ω ∂P
      = ∑ a, ∑ l, ratio d fAL a l * m a l * fAL a l :=
    hlaw (fun a l => ratio d fAL a l * m a l)
  rw [target_eq_sum (d := d) (m := m) hlaw, h1,
    Finset.sum_comm (f := fun a l => m (d a) l * fAL a l),
    Finset.sum_comm (f := fun a l => ratio d fAL a l * m a l * fAL a l)]
  exact Finset.sum_congr rfl fun l _ => key l

/-- **The inverse-weighting identity.** `θ = E_P[r(A,L)·Y]`. Not needed for the
centring argument, but it is the second place the ratio has to be the right one,
and it is a statement about the law alone. -/
theorem target_eq_ipw (hsub : mSub ≤ m₀)
    (hmeasAL : ∀ g : α → ι → ℝ, StronglyMeasurable[mSub] (fun ω => g (A ω) (L ω)))
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) (hY2 : MemLp Y 2 P)
    (hnuis : P[Y | mSub] =ᵐ[P] regAt m A L) :
    target P d m A L = ∫ ω, ratioAt d fAL A L ω * Y ω ∂P := by
  obtain ⟨C, _, hC⟩ := exists_ratioAt_bound (d := d) (A := A) (L := L) hlaw hpos
  have hbnd : ∀ᵐ ω ∂P, |ratioAt d fAL A L ω| ≤ C :=
    Filter.Eventually.of_forall hC
  obtain ⟨hres2, hres0⟩ :=
    weighted_residual_memLp_and_mean_zero (P := P) hsub
      (W := ratioAt d fAL A L) (Y := Y) (My := regAt m A L) (C := C)
      (hmeasAL (ratio d fAL)) hbnd (hmeasAL m) hY2 hnuis
  have hr2 : MemLp (ratioAt d fAL A L) 2 P :=
    memLp_of_cellFun (P := P) hsub hmeasAL (ratio d fAL)
  have hreg2 : MemLp (regAt m A L) 2 P :=
    memLp_of_cellFun (P := P) hsub hmeasAL m
  have hrY : Integrable (fun ω => ratioAt d fAL A L ω * Y ω) P :=
    hr2.integrable_mul hY2
  have hrM : Integrable (fun ω => ratioAt d fAL A L ω * regAt m A L ω) P :=
    hr2.integrable_mul hreg2
  have hsplit :
      ∫ ω, ratioAt d fAL A L ω * (Y ω - regAt m A L ω) ∂P
        = (∫ ω, ratioAt d fAL A L ω * Y ω ∂P)
          - ∫ ω, ratioAt d fAL A L ω * regAt m A L ω ∂P := by
    rw [← integral_sub hrY hrM]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    ring
  rw [hsplit] at hres0
  rw [target_eq_ratio_weighted (d := d) (m := m) hlaw hpos]
  linarith

/-! ### Square integrability, centring, representation -/

/-- **(ii) `φ ∈ L²`.** -/
theorem candidate_memLp (hsub : mSub ≤ m₀)
    (hmeasAL : ∀ g : α → ι → ℝ, StronglyMeasurable[mSub] (fun ω => g (A ω) (L ω)))
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) (hY2 : MemLp Y 2 P)
    (hnuis : P[Y | mSub] =ᵐ[P] regAt m A L) (θ : ℝ) :
    MemLp (candidate d fAL m A L Y θ) 2 P := by
  obtain ⟨C, _, hC⟩ := exists_ratioAt_bound (d := d) (A := A) (L := L) hlaw hpos
  obtain ⟨hres2, -⟩ :=
    weighted_residual_memLp_and_mean_zero (P := P) hsub
      (W := ratioAt d fAL A L) (Y := Y) (My := regAt m A L) (C := C)
      (hmeasAL (ratio d fAL)) (Filter.Eventually.of_forall hC) (hmeasAL m) hY2 hnuis
  have hshift2 : MemLp (regShift d m A L) 2 P :=
    memLp_of_cellFun (P := P) hsub hmeasAL (fun a l => m (d a) l)
  exact (hres2.add hshift2).sub (memLp_const θ)

/-- The compiled derivative's kernel is in `L²`. -/
theorem kernel_memLp (hsub : mSub ≤ m₀)
    (hmeasAL : ∀ g : α → ι → ℝ, StronglyMeasurable[mSub] (fun ω => g (A ω) (L ω)))
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) (hY2 : MemLp Y 2 P)
    (hnuis : P[Y | mSub] =ᵐ[P] regAt m A L) :
    MemLp (kernel d fAL m A L Y) 2 P := by
  obtain ⟨C, _, hC⟩ := exists_ratioAt_bound (d := d) (A := A) (L := L) hlaw hpos
  obtain ⟨hres2, -⟩ :=
    weighted_residual_memLp_and_mean_zero (P := P) hsub
      (W := ratioAt d fAL A L) (Y := Y) (My := regAt m A L) (C := C)
      (hmeasAL (ratio d fAL)) (Filter.Eventually.of_forall hC) (hmeasAL m) hY2 hnuis
  have hshift2 : MemLp (regShift d m A L) 2 P :=
    memLp_of_cellFun (P := P) hsub hmeasAL (fun a l => m (d a) l)
  exact hres2.add hshift2

/-- **`E_P[K] = θ`.** The compiled derivative's kernel integrates to the
estimand: the residual term drops by conditional centring, and what is left is
the estimand by definition. -/
theorem kernel_integral_eq_target (hsub : mSub ≤ m₀)
    (hmeasAL : ∀ g : α → ι → ℝ, StronglyMeasurable[mSub] (fun ω => g (A ω) (L ω)))
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) (hY2 : MemLp Y 2 P)
    (hnuis : P[Y | mSub] =ᵐ[P] regAt m A L) :
    ∫ ω, kernel d fAL m A L Y ω ∂P = target P d m A L := by
  obtain ⟨C, _, hC⟩ := exists_ratioAt_bound (d := d) (A := A) (L := L) hlaw hpos
  obtain ⟨hres2, hres0⟩ :=
    weighted_residual_memLp_and_mean_zero (P := P) hsub
      (W := ratioAt d fAL A L) (Y := Y) (My := regAt m A L) (C := C)
      (hmeasAL (ratio d fAL)) (Filter.Eventually.of_forall hC) (hmeasAL m) hY2 hnuis
  have hshift2 : MemLp (regShift d m A L) 2 P :=
    memLp_of_cellFun (P := P) hsub hmeasAL (fun a l => m (d a) l)
  show ∫ ω, (ratioAt d fAL A L ω * (Y ω - regAt m A L ω)
      + regShift d m A L ω) ∂P = target P d m A L
  rw [integral_add (hres2.integrable (by norm_num))
    (hshift2.integrable (by norm_num)), hres0, zero_add]
  rfl

/-- **(i) Centring, and the constant.** With the constant taken to be the
estimand, `E_P[φ] = 0`. -/
theorem candidate_integral_eq_zero (hsub : mSub ≤ m₀)
    (hmeasAL : ∀ g : α → ι → ℝ, StronglyMeasurable[mSub] (fun ω => g (A ω) (L ω)))
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) (hY2 : MemLp Y 2 P)
    (hnuis : P[Y | mSub] =ᵐ[P] regAt m A L) :
    ∫ ω, candidate d fAL m A L Y (target P d m A L) ω ∂P = 0 := by
  have hK2 := kernel_memLp (d := d) hsub hmeasAL hlaw hpos hY2 hnuis
  have hKt := kernel_integral_eq_target (d := d) hsub hmeasAL hlaw hpos hY2 hnuis
  have hrw : (fun ω => candidate d fAL m A L Y (target P d m A L) ω)
      = fun ω => kernel d fAL m A L Y ω - target P d m A L := by
    funext ω; simp [kernel, candidate]
  rw [hrw, integral_sub (hK2.integrable (by norm_num)) (integrable_const _), hKt]
  simp

/-- **The centring constant, pinned.** For a real `θ`, `E_P[φ_θ] = 0` **iff**
`θ` is the estimand. So the constant this case centres at is exactly one copy of
`ψ` — not two, as in the stochastic dose-response surrogate, whose intervention density is itself a
functional of `P`. The iff is what rules the substitution out. -/
theorem centring_constant_unique (hsub : mSub ≤ m₀)
    (hmeasAL : ∀ g : α → ι → ℝ, StronglyMeasurable[mSub] (fun ω => g (A ω) (L ω)))
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) (hY2 : MemLp Y 2 P)
    (hnuis : P[Y | mSub] =ᵐ[P] regAt m A L) (θ : ℝ) :
    ∫ ω, candidate d fAL m A L Y θ ω ∂P = 0 ↔ θ = target P d m A L := by
  have hK2 := kernel_memLp (d := d) hsub hmeasAL hlaw hpos hY2 hnuis
  have hKt := kernel_integral_eq_target (d := d) hsub hmeasAL hlaw hpos hY2 hnuis
  have hrw : (fun ω => candidate d fAL m A L Y θ ω)
      = fun ω => kernel d fAL m A L Y ω - θ := by
    funext ω; simp [kernel, candidate]
  have hval : ∫ ω, candidate d fAL m A L Y θ ω ∂P = target P d m A L - θ := by
    rw [hrw, integral_sub (hK2.integrable (by norm_num)) (integrable_const _), hKt]
    simp
  rw [hval]
  constructor
  · intro h; linarith
  · intro h; rw [h]; ring

/-- **(iii) Representation against the compiled derivative.**

For every mean-zero score `s ∈ L²`, the candidate pairs with `s` exactly as the
compiled derivative's kernel does:
`⟪φ, s⟫ = ∫ K·s dP = DΨ[s]`.

The constant that separates them is invisible to a mean-zero score, which is
precisely why the centring constant is not free: `centring_constant_unique`
fixes it, and this lemma says the representation is insensitive to it. -/
theorem representation (θ : ℝ) (s : Ω → ℝ) (hs2 : MemLp s 2 P)
    (hs0 : ∫ ω, s ω ∂P = 0) (hsub : mSub ≤ m₀)
    (hmeasAL : ∀ g : α → ι → ℝ, StronglyMeasurable[mSub] (fun ω => g (A ω) (L ω)))
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) (hY2 : MemLp Y 2 P)
    (hnuis : P[Y | mSub] =ᵐ[P] regAt m A L) :
    ∫ ω, candidate d fAL m A L Y θ ω * s ω ∂P
      = ∫ ω, kernel d fAL m A L Y ω * s ω ∂P := by
  have hK2 := kernel_memLp (d := d) hsub hmeasAL hlaw hpos hY2 hnuis
  have hKs : Integrable (fun ω => kernel d fAL m A L Y ω * s ω) P :=
    hK2.integrable_mul hs2
  have hs1 : Integrable s P := hs2.integrable (by norm_num)
  have hcs : Integrable (fun ω => θ * s ω) P := hs1.const_mul θ
  have hrw : (fun ω => candidate d fAL m A L Y θ ω * s ω)
      = fun ω => kernel d fAL m A L Y ω * s ω - θ * s ω := by
    funext ω; simp only [kernel, candidate]; ring
  rw [hrw, integral_sub hKs hcs, integral_const_mul, hs0]
  ring

/-- **(ii) + (i) together: the candidate lies in `L²₀(P)`.**

Under the locally nonparametric declaration the tangent space at `P` **is**
`L²₀(P)`, so this pair is exactly tangent membership; no projection is
required and none is performed. Stating it as `L²` plus centring keeps the
conclusion a statement about the law. -/
theorem candidate_memLp_and_mean_zero (hsub : mSub ≤ m₀)
    (hmeasAL : ∀ g : α → ι → ℝ, StronglyMeasurable[mSub] (fun ω => g (A ω) (L ω)))
    (hlaw : ∀ g : α → ι → ℝ, ∫ ω, g (A ω) (L ω) ∂P = ∑ a, ∑ l, g a l * fAL a l)
    (hpos : ∀ a l, 0 < fAL a l) (hY2 : MemLp Y 2 P)
    (hnuis : P[Y | mSub] =ᵐ[P] regAt m A L) :
    MemLp (candidate d fAL m A L Y (target P d m A L)) 2 P
      ∧ ∫ ω, candidate d fAL m A L Y (target P d m A L) ω ∂P = 0 :=
  ⟨candidate_memLp hsub hmeasAL hlaw hpos hY2 hnuis _,
   candidate_integral_eq_zero hsub hmeasAL hlaw hpos hY2 hnuis⟩

end E01

end

/-! Note: this file uses no `omit [..] in`. Generated certificates INLINE this
file, and the certificate language refuses `omit`/`include` (`src/autoeif/formal/runner.py`),
so some lemmas carry section instance arguments they do not use; every caller
has them. -/

end AutoEIF.ModifiedTreatmentPolicyMean
