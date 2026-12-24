/-
# The analytic core of the two-stage policy value in the NON-Markov model

Kallus and Uehara (2020), "Double reinforcement learning for efficient off-policy
evaluation in Markov decision processes", JMLR 21(167), Theorem 1, Eq. (1), p. 9, at
`T = 1` with the terminal reward only (`r_0 ≡ 0`, `r_1 = R`). The observation is the
trajectory `O = (S0, A0, S1, A1, R)` drawn under a behaviour policy; the model is their
M1 (p. 4: "the nonparametric model where each distribution is unknown and free"): the
initial-state law, both behaviour policies, the transition and the reward law are
unknown, and every one of them may read the WHOLE history. The evaluation policy
`π^e` is FIXED and KNOWN.

## The target and the compiled representer

The joint density `f0123` of `(S0, A0, S1, A1)` is taken with respect to
`(ν ⊗ μA) ⊗ (ν ⊗ μA)` (`law`); the history marginals are `f012(s0, a0, s1) =
∫ f0123(s0, a0, s1, a1) dμA(a1)` (`marg012`), `f01`, the density of `(S0, A0)` with respect
to `ν ⊗ μA` (`law01`), and `f0(s0) = ∫ f01(s0, a0) dμA(a0)` (`marg0`). The behaviour policies
are `π^b_0(a0 | s0) = f01/f0` and `π^b_1(a1 | s0, a0, s1) = f0123/f012`, functionals of `P`.
The evaluation policy enters as measurable functions `pe0(a0, s0)` and
`pe1(a1, s0, a0, s1)`, its densities with respect to `μA` (a history-reading `pe1` is
allowed: the theorem is general; AutoEIF prints the Markov
`π^e(a1 | s1)`, the instance). The estimand, exactly as the MDP builder writes it and the
compiler lowers it, is the IPW integral

    θ(P) = E_P[ R · pe0 · pe1 · f0 · f012 / (f01 · f0123) ] = E_P[ η₀ η₁ R ]   (`target`)

with `η₀ = pe0·f0/f01 = π^e/π^b_0` (`W0`) and `η₁ = pe1·f012/f0123 = π^e/π^b_1` (`W1`) the
action density ratios and `λ₁ = η₀ η₁` the cumulative ratio. The compiled derivative's
representer is Theorem 1's sum of weighted stage residuals and the initial value,

    hRepr = λ₁·(R − q1) + η₀·(v1 − q0) + v0,

    q1(H_a1) = E[R | H_a1],          v1(H_s1) = f012·g1 = E[η₁ R | H_s1],
    q0(s0, a0) = E[v1 | s0, a0],     v0(s0) = f0·g0 = E[η₀ v1 | s0],

Kallus and Uehara's full-history `q_t`, `v_t` (p. 4); the derivation prints the candidate over
one denominator `f01·f0123`.

## The hypotheses are Kallus and Uehara's 

Theorem 1 itself assumes neither of Kallus and Uehara's working assumptions ("Note that we do
not assume Assumptions 1 and 2 in the above", p. 9); the certificate therefore assumes them, as printed, and so covers the SUB-CLASS of
the theorem's laws that satisfy both. Each hypothesis is Kallus and Uehara's clause; whatever
the proof uses is DERIVED.

* `ovl` -- **Assumption 1 (sequential overlap)**, as printed (p. 5): "The density
  ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′ for all t = 0, . . . , T." The
  η-clause for `t = 0, 1`, one `C` for both stages, written without dividing:
  `0 ≤ pe0·f0 ≤ C·f01` and `0 ≤ pe1·f012 ≤ C·f0123` everywhere. The μ-clause
  (`μ_t = E[λ_t | s_t, a_t]`, Table 4, p. 36) is not a separate hypothesis: it is
  DERIVED (`mu_clause`: the bound `C` for `t = 0` and `C²` for `t = 1`, so
  `C′ = max(C, C²)` serves both), as are `|η_t| ≤ C` (`W0_abs_le`, `W1_abs_le`) and
  `0 ≤ λ_t ≤ C^{t+1}` (`lam_bounds`).
* `R_bdd` -- **Assumption 2 (bounded rewards)**, as printed (p. 5): "The reward r_t
  satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T." Here the terminal reward, almost
  surely (`r_0 ≡ 0` satisfies it trivially). `|R| ≤ R_max` and `R ∈ L²` are DERIVED
  (`R_abs_le`, `R_L2`), and so is the L² of every term.
* the model M1 with an unknown initial-state law: every density is a marginal of the
  same law (`law`, `law01`, `marg012`, `marg0`), and the tangent space is all of
  `L²₀(P)` (the headline is stated on `⊤`);
* `π^e` fixed and known: `pe0`, `pe1` are parameters of the statement;
* the filtration `σ(S0) ⊆ σ(H_a0) ⊆ σ(H_s1) ⊆ σ(H_a1)` (`sS0`, `sH0`, `sS1`, `sH1`);
* nuisance identities, in integrable form (see the binding note): `nuis_q1`, `nuis_v1`,
  `nuis_q0`, `nuis_v0`;
* measurability of the coordinates, the densities, the policy and the regressions.

No field mentions an influence function, a candidate, a tangent space or efficiency.

## What is proved (all from `NMDP2Law`)

* `R_abs_le`, `R_L2`; `f0_nonneg`, `f012_nonneg`; `dom0_abs`, `dom1_abs`;
  `W0_abs_le`, `W1_abs_le`, `lam_bounds`, `mu_clause`;
* `resid1` -- `λ₁(R − q1) ∈ L²`, mean zero (centred given `H_a1`);
* `v1_memLp`, `resid0` -- `v1 ∈ L²` (conditional Jensen), `η₀(v1 − q0) ∈ L²`, mean zero;
* `v0_memLp`, `v0_integral` -- `v0 ∈ L²` and `E[v0] = E[η₀ v1] = E[η₀ η₁ R] = θ` (the
  finite-horizon telescoping: two towers and one pull-out);
* `hRepr_memLp`, `hRepr_integral`, `centring_constant_unique` (an iff: one copy of `θ`),
  `representation`, `candidate_memLp_and_mean_zero`;
* `ae_f01_pos`, `ae_f0123_pos` -- the two printed denominators are positive a.s.;
* `nmdp2_value_isEIF` -- StatLean's `IsEfficientInfluenceFunction` on the full tangent
  space, via `EIF.candidate_isEIF_of_full_tangent`.

## Binding note (why the values are bound through products)

For a continuous state with unbounded support `1/f0(S0)` and `1/f012(H_s1)` are in
general not integrable, so the regressions `g0 = v0/f0` and `g1 = v1/f012` are bound in
the integrable forms `E[η₁ R | H_s1] = f012·g1` and `E[η₀ v1 | s0] = f0·g0`; a generated
certificate renders the IR's atoms `E[pe1 R/f0123 | H_s1]` and `E[pe0 f012 g1/f01 | s0]`
through these products, never as Mathlib conditional expectations of the quotients.

## Scope

`hRepr` is the compiled derivative's representer (docs/trust-model.md); nothing here
re-proves the Gâteaux step.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.NMDP2Value

/-! ## §1 Generic lemmas -/

section Generic

variable {Ω : Type*} {m m₀ : MeasurableSpace Ω}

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
    (hm : m ≤ m₀) {RY Ry : Ω → ℝ}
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

theorem integral_mul_eq_zero_of_condExp_eq_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] (hm : m ≤ m₀) {W U : Ω → ℝ}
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

theorem weighted_residual_memLp_and_mean_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] (hm : m ≤ m₀)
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

/-- A conditional expectation of a quantity in `[0, K]` is in `[0, K]` almost surely. -/
theorem condExp_mem_Icc {P : Measure[m₀] Ω} [IsProbabilityMeasure P] (hm : m ≤ m₀)
    {X : Ω → ℝ} {K : ℝ} (hXm : AEStronglyMeasurable X P) (hX : ∀ ω, 0 ≤ X ω ∧ X ω ≤ K) :
    ∀ᵐ ω ∂P, 0 ≤ (P[X | m]) ω ∧ (P[X | m]) ω ≤ K := by
  have hXi : Integrable X P :=
    Integrable.of_bound hXm K (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hX ω).1]; exact (hX ω).2)
  have h0 : 0 ≤ᵐ[P] P[X | m] := condExp_nonneg (Filter.Eventually.of_forall fun ω => (hX ω).1)
  have h1 : P[X | m] ≤ᵐ[P] P[fun _ => K | m] :=
    condExp_mono hXi (integrable_const K) (Filter.Eventually.of_forall fun ω => (hX ω).2)
  rw [condExp_const hm K] at h1
  filter_upwards [h0, h1] with ω e0 e1
  exact ⟨e0, e1⟩

end Generic

/-! ## §2 The objects -/

section Objects

variable {Ω σ α : Type*} {m₀ : MeasurableSpace Ω}

/-- The stage-0 action density ratio `η₀ = pe0(A0, S0)·f0(S0)/f01(S0, A0)` (`= π^e/π^b_0`
where `f01 > 0`, since `π^b_0 = f01/f0`). -/
noncomputable def W0 (pe0 : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) : Ω → ℝ :=
  fun ω => pe0 (A0 ω) (S0 ω) * f0 (S0 ω) / f01 (S0 ω) (A0 ω)

/-- The stage-1 action density ratio `η₁ = pe1(A1, H_s1)·f012(H_s1)/f0123(H_a1)`
(`= π^e/π^b_1`, the behaviour policy reading the whole history). -/
noncomputable def W1 (pe1 : α → σ → α → σ → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) :
    Ω → ℝ :=
  fun ω => pe1 (A1 ω) (S0 ω) (A0 ω) (S1 ω) * f012 (S0 ω) (A0 ω) (S1 ω)
    / f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω)

/-- The stage-1 value `v1(H_s1) = f012(H_s1)·g1(H_s1)`. -/
noncomputable def v1 (f012 : σ → α → σ → ℝ) (g1 : σ → α → σ → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) : Ω → ℝ :=
  fun ω => f012 (S0 ω) (A0 ω) (S1 ω) * g1 (S0 ω) (A0 ω) (S1 ω)

/-- The initial value `v0(s0) = f0(s0)·g0(s0)`. -/
noncomputable def v0 (f0 : σ → ℝ) (g0 : σ → ℝ) (S0 : Ω → σ) : Ω → ℝ :=
  fun ω => f0 (S0 ω) * g0 (S0 ω)

/-- **The estimand, as lowered**: `∫ R·pe0·pe1·f0·f012/(f01·f0123) dP` (the policy value
`ρ^{π^e} = E_{π^e}[R]` in importance-weighted form). -/
noncomputable def target (P : Measure[m₀] Ω) (pe0 : α → σ → ℝ) (pe1 : α → σ → α → σ → ℝ)
    (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (R : Ω → ℝ) : ℝ :=
  ∫ ω, R ω * pe0 (A0 ω) (S0 ω) * pe1 (A1 ω) (S0 ω) (A0 ω) (S1 ω) * f0 (S0 ω)
    * f012 (S0 ω) (A0 ω) (S1 ω) / (f01 (S0 ω) (A0 ω) * f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) ∂P

/-- **The compiled representer**: Theorem 1's weighted stage residuals plus the initial
value, `λ₁(R − q1) + η₀(v1 − q0) + v0`. -/
noncomputable def hRepr (pe0 : α → σ → ℝ) (pe1 : α → σ → α → σ → ℝ) (f0 : σ → ℝ)
    (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ)
    (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ) (q0 : σ → α → ℝ) (g0 : σ → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (R : Ω → ℝ) : Ω → ℝ :=
  fun ω => W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω
      * (R ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))
    + W0 pe0 f0 f01 S0 A0 ω * (v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω))
    + v0 f0 g0 S0 ω

noncomputable def candidateRaw (pe0 : α → σ → ℝ) (pe1 : α → σ → α → σ → ℝ) (f0 : σ → ℝ)
    (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ)
    (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ) (q0 : σ → α → ℝ) (g0 : σ → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (R : Ω → ℝ) (θ : ℝ) : Ω → ℝ :=
  fun ω => hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω - θ

/-- The lowered target is the mean of `η₀ η₁ R` (pointwise algebra, no positivity). -/
theorem target_eq (P : Measure[m₀] Ω) (pe0 : α → σ → ℝ) (pe1 : α → σ → α → σ → ℝ)
    (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (R : Ω → ℝ) :
    target P pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R
      = ∫ ω, W0 pe0 f0 f01 S0 A0 ω * (W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω) ∂P := by
  unfold target W0 W1
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  simp only [div_eq_mul_inv, mul_inv]
  ring

end Objects

/-! ## §3 The hypotheses -- every field is Kallus and Uehara's, or the definition of a
registered symbol -/

/-- The law hypotheses of the two-stage policy value in the non-Markov model M1, each
mapped to Kallus and Uehara (2020). `sS0`, `sH0`, `sS1`, `sH1` play `σ(S0)`,
`σ(S0, A0)`, `σ(S0, A0, S1)` and `σ(S0, A0, S1, A1)`. -/
structure NMDP2Law {Ω : Type*} (sS0 sH0 sS1 sH1 : MeasurableSpace Ω)
    {m₀ : MeasurableSpace Ω} (P : Measure[m₀] Ω)
    {σ : Type*} [MeasurableSpace σ] (ν : Measure σ)
    {α : Type*} [MeasurableSpace α] (μA : Measure α)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (R : Ω → ℝ)
    (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ)
    (pe0 : α → σ → ℝ) (pe1 : α → σ → α → σ → ℝ)
    (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ) (q0 : σ → α → ℝ) (g0 : σ → ℝ) :
    Prop where
  /-- The filtration: `σ(S0) ⊆ σ(H_a0)`. -/
  sS0_le : sS0 ≤ sH0
  /-- The filtration: `σ(H_a0) ⊆ σ(H_s1)`. -/
  sH0_le : sH0 ≤ sS1
  /-- The filtration: `σ(H_s1) ⊆ σ(H_a1)`. -/
  sS1_le : sS1 ≤ sH1
  /-- The filtration: `σ(H_a1)` is a sub-σ-algebra. -/
  sH1_le : sH1 ≤ m₀
  /-- Measurability: the initial state is `sS0`-measurable. -/
  S0_meas : Measurable[sS0] S0
  /-- Measurability: the first action is `sH0`-measurable. -/
  A0_meas : Measurable[sH0] A0
  /-- Measurability: the second state is `sS1`-measurable. -/
  S1_meas : Measurable[sS1] S1
  /-- Measurability: the second action is `sH1`-measurable. -/
  A1_meas : Measurable[sH1] A1
  /-- Measurability of the history densities. -/
  f0_meas : Measurable f0
  f01_meas : Measurable (Function.uncurry f01)
  f012_meas : Measurable (fun p : (σ × α) × σ => f012 p.1.1 p.1.2 p.2)
  f0123_meas : Measurable (fun p : (σ × α) × (σ × α) => f0123 p.1.1 p.1.2 p.2.1 p.2.2)
  /-- Measurability of the (fixed, known) evaluation policy at both stages. -/
  pe0_meas : Measurable (Function.uncurry pe0)
  pe1_meas : Measurable (fun p : α × ((σ × α) × σ) => pe1 p.1 p.2.1.1 p.2.1.2 p.2.2)
  /-- Measurability of the two regressions. -/
  q1_meas : Measurable (fun p : (σ × α) × (σ × α) => q1 p.1.1 p.1.2 p.2.1 p.2.2)
  q0_meas : Measurable (Function.uncurry q0)
  /-- The densities of `(S0, A0)` and of `(S0, A0, S1, A1)` are nonnegative. -/
  f01_nonneg : ∀ s a, 0 ≤ f01 s a
  f0123_nonneg : ∀ s a s' a', 0 ≤ f0123 s a s' a'
  /-- The binding of `f_S0`: the initial-state marginal of the same law (UNKNOWN). -/
  marg0 : ∀ s, f0 s = ∫ a, f01 s a ∂μA
  /-- The binding of `f_S0_A0_S1`: the `H_s1` marginal of the joint density. -/
  marg012 : ∀ s a s', f012 s a s' = ∫ a', f0123 s a s' a' ∂μA
  /-- The binding of `f_S0_A0`: `(S0, A0)` has density `f01` w.r.t. `ν ⊗ μA`. -/
  law01 : P.map (fun ω => (S0 ω, A0 ω))
    = (ν.prod μA).withDensity (fun p => ENNReal.ofReal (f01 p.1 p.2))
  /-- The binding of `f_S0_A0_S1_A1`: `(S0, A0, S1, A1)` has density `f0123` w.r.t.
  `(ν ⊗ μA) ⊗ (ν ⊗ μA)` -- Kallus and Uehara's densities with respect to reference
  measures; every factor of it free (the model M1). -/
  law : P.map (fun ω => ((S0 ω, A0 ω), (S1 ω, A1 ω)))
    = ((ν.prod μA).prod (ν.prod μA)).withDensity
        (fun p => ENNReal.ofReal (f0123 p.1.1 p.1.2 p.2.1 p.2.2))
  /-- **Kallus and Uehara's Assumption 1 (sequential overlap)**, as printed (JMLR
  p. 5): "The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′ for all
  t = 0, . . . , T." The η-clause at `t = 0, 1` with one `C`, written without dividing
  (`π^b_0 = f01/f0`, `π^b_1 = f0123/f012`): `0 ≤ pe0·f0 ≤ C·f01` and
  `0 ≤ pe1·f012 ≤ C·f0123` everywhere. The μ-clause is derived (`mu_clause`). A
  property of the law and the FIXED policy. -/
  ovl : ∃ C : ℝ, (∀ s a, 0 ≤ pe0 a s * f0 s ∧ pe0 a s * f0 s ≤ C * f01 s a)
    ∧ (∀ s a s' a', 0 ≤ pe1 a' s a s' * f012 s a s'
        ∧ pe1 a' s a s' * f012 s a s' ≤ C * f0123 s a s' a')
  /-- Measurability: the reward is a random variable. -/
  R_meas : AEStronglyMeasurable R P
  /-- **Kallus and Uehara's Assumption 2 (bounded rewards)**, as printed (JMLR p. 5):
  "The reward r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T." Here the terminal
  reward, almost surely (`r_0 ≡ 0`). -/
  R_bdd : ∃ Rmax : ℝ, ∀ᵐ ω ∂P, 0 ≤ R ω ∧ R ω ≤ Rmax
  /-- Nuisance identity: `q1` is the reward regression `E[R | H_a1]` (`q_1`). -/
  nuis_q1 : P[R | sH1] =ᵐ[P] fun ω => q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)
  /-- Nuisance identity: `v1 = f012·g1` is `E[η₁ R | H_s1]` (`v_1`, integrable form). -/
  nuis_v1 : P[fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω | sS1]
    =ᵐ[P] v1 f012 g1 S0 A0 S1
  /-- Nuisance identity: `q0` is the regression `E[v1 | H_a0]` (`q_0`). -/
  nuis_q0 : P[v1 f012 g1 S0 A0 S1 | sH0] =ᵐ[P] fun ω => q0 (S0 ω) (A0 ω)
  /-- Nuisance identity: `v0 = f0·g0` is `E[η₀ v1 | S0]` (`v_0`, integrable form). -/
  nuis_v0 : P[fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω | sS0]
    =ᵐ[P] v0 f0 g0 S0

namespace NMDP2Law

variable {Ω : Type*} {sS0 sH0 sS1 sH1 m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} {σ : Type*} [MeasurableSpace σ] {ν : Measure σ}
  {α : Type*} [MeasurableSpace α] {μA : Measure α}
  {S0 : Ω → σ} {A0 : Ω → α} {S1 : Ω → σ} {A1 : Ω → α} {R : Ω → ℝ}
  {f0 : σ → ℝ} {f01 : σ → α → ℝ} {f012 : σ → α → σ → ℝ} {f0123 : σ → α → σ → α → ℝ}
  {pe0 : α → σ → ℝ} {pe1 : α → σ → α → σ → ℝ}
  {q1 : σ → α → σ → α → ℝ} {g1 : σ → α → σ → ℝ} {q0 : σ → α → ℝ} {g0 : σ → ℝ}

/-! ### Measurability -/

theorem sS0_le_sS1 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : sS0 ≤ sS1 := h.sS0_le.trans h.sH0_le
theorem sS0_le_sH1 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : sS0 ≤ sH1 := h.sS0_le_sS1.trans h.sS1_le
theorem sH0_le_sH1 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : sH0 ≤ sH1 := h.sH0_le.trans h.sS1_le
theorem sS1_le_m (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : sS1 ≤ m₀ := h.sS1_le.trans h.sH1_le
theorem sH0_le_m (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : sH0 ≤ m₀ := h.sH0_le_sH1.trans h.sH1_le
theorem sS0_le_m (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : sS0 ≤ m₀ := h.sS0_le_sH1.trans h.sH1_le

theorem S0_meas_sH0 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : Measurable[sH0] S0 := h.S0_meas.mono h.sS0_le le_rfl
theorem S0_meas_sS1 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : Measurable[sS1] S0 := h.S0_meas.mono h.sS0_le_sS1 le_rfl
theorem A0_meas_sS1 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : Measurable[sS1] A0 := h.A0_meas.mono h.sH0_le le_rfl
theorem S0_meas_sH1 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : Measurable[sH1] S0 := h.S0_meas.mono h.sS0_le_sH1 le_rfl
theorem A0_meas_sH1 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : Measurable[sH1] A0 := h.A0_meas.mono h.sH0_le_sH1 le_rfl
theorem S1_meas_sH1 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : Measurable[sH1] S1 := h.S1_meas.mono h.sS1_le le_rfl

theorem S0_meas₀ (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : Measurable S0 := h.S0_meas.mono h.sS0_le_m le_rfl
theorem A0_meas₀ (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : Measurable A0 := h.A0_meas.mono h.sH0_le_m le_rfl
theorem S1_meas₀ (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : Measurable S1 := h.S1_meas.mono h.sS1_le_m le_rfl
theorem A1_meas₀ (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : Measurable A1 := h.A1_meas.mono h.sH1_le le_rfl

theorem W0_sm (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : StronglyMeasurable[sH0] (W0 pe0 f0 f01 S0 A0) := by
  have hpe : Measurable[sH0] (fun ω => pe0 (A0 ω) (S0 ω)) :=
    h.pe0_meas.comp (h.A0_meas.prodMk h.S0_meas_sH0)
  have hf0 : Measurable[sH0] (fun ω => f0 (S0 ω)) := h.f0_meas.comp h.S0_meas_sH0
  have hf01 : Measurable[sH0] (fun ω => f01 (S0 ω) (A0 ω)) :=
    h.f01_meas.comp (h.S0_meas_sH0.prodMk h.A0_meas)
  exact ((hpe.mul hf0).div hf01).stronglyMeasurable

theorem W1_sm (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : StronglyMeasurable[sH1] (W1 pe1 f012 f0123 S0 A0 S1 A1) := by
  have hH : Measurable[sH1] (fun ω => (S0 ω, A0 ω)) := h.S0_meas_sH1.prodMk h.A0_meas_sH1
  have hpe : Measurable[sH1] (fun ω => pe1 (A1 ω) (S0 ω) (A0 ω) (S1 ω)) :=
    h.pe1_meas.comp (h.A1_meas.prodMk (hH.prodMk h.S1_meas_sH1))
  have hf012 : Measurable[sH1] (fun ω => f012 (S0 ω) (A0 ω) (S1 ω)) :=
    h.f012_meas.comp (hH.prodMk h.S1_meas_sH1)
  have hf0123 : Measurable[sH1] (fun ω => f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) :=
    h.f0123_meas.comp (hH.prodMk (h.S1_meas_sH1.prodMk h.A1_meas))
  exact ((hpe.mul hf012).div hf0123).stronglyMeasurable

theorem q1_sm (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    StronglyMeasurable[sH1] (fun ω => q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) :=
  (h.q1_meas.comp ((h.S0_meas_sH1.prodMk h.A0_meas_sH1).prodMk
    (h.S1_meas_sH1.prodMk h.A1_meas))).stronglyMeasurable

theorem q0_sm (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : StronglyMeasurable[sH0] (fun ω => q0 (S0 ω) (A0 ω)) :=
  (h.q0_meas.comp (h.S0_meas_sH0.prodMk h.A0_meas)).stronglyMeasurable

/-! ### Square-integrable rewards (derived from Assumption 2, never assumed) -/

/-- **`|R| ≤ R_max` almost surely**, from the printed `0 ≤ R ≤ R_max`. -/
theorem R_abs_le (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : ∃ Rmax : ℝ, ∀ᵐ ω ∂P, |R ω| ≤ Rmax := by
  obtain ⟨M, hM⟩ := h.R_bdd
  exact ⟨M, hM.mono fun ω hω => abs_le.2 ⟨by linarith [hω.1, hω.2], hω.2⟩⟩

/-- **`R ∈ L²`**, from the bounded rewards of Assumption 2. -/
theorem R_L2 [IsFiniteMeasure P] (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : MemLp R 2 P := by
  obtain ⟨M, hM⟩ := h.R_abs_le
  exact MemLp.of_bound h.R_meas M (hM.mono fun ω hω => by rwa [Real.norm_eq_abs])

/-! ### The ratios are bounded (derived from Assumption 1, never assumed) -/

theorem f0_nonneg (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) (s : σ) : 0 ≤ f0 s := by
  rw [h.marg0 s]
  exact integral_nonneg fun a => h.f01_nonneg s a

theorem f012_nonneg (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) (s : σ) (a : α) (s' : σ) : 0 ≤ f012 s a s' := by
  rw [h.marg012 s a s']
  exact integral_nonneg fun a' => h.f0123_nonneg s a s' a'

/-- **`|pe0|·f0 ≤ C·f01` and `|pe1|·f012 ≤ C·f0123`**: what the proof uses of
Assumption 1, derived from its printed form. -/
theorem dom_abs (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : ∃ C : ℝ, (∀ s a, |pe0 a s| * f0 s ≤ C * f01 s a)
    ∧ (∀ s a s' a', |pe1 a' s a s'| * f012 s a s' ≤ C * f0123 s a s' a') := by
  obtain ⟨C, h0, h1⟩ := h.ovl
  refine ⟨C, fun s a => ?_, fun s a s' a' => ?_⟩
  · calc |pe0 a s| * f0 s = |pe0 a s * f0 s| := by rw [abs_mul, abs_of_nonneg (h.f0_nonneg s)]
      _ = pe0 a s * f0 s := abs_of_nonneg (h0 s a).1
      _ ≤ C * f01 s a := (h0 s a).2
  · calc |pe1 a' s a s'| * f012 s a s' = |pe1 a' s a s' * f012 s a s'| := by
          rw [abs_mul, abs_of_nonneg (h.f012_nonneg s a s')]
      _ = pe1 a' s a s' * f012 s a s' := abs_of_nonneg (h1 s a s' a').1
      _ ≤ C * f0123 s a s' a' := (h1 s a s' a').2

/-- A nonnegative ratio `x / y` with `0 ≤ x ≤ C·y`, `0 ≤ y`, lies in `[0, max C 0]`
(Lean's `x/0 = 0` handles `y = 0`). -/
theorem ratio_mem (x y C : ℝ) (hx : 0 ≤ x) (hxy : x ≤ C * y) (hy : 0 ≤ y) :
    0 ≤ x / y ∧ x / y ≤ max C 0 := by
  refine ⟨div_nonneg hx hy, ?_⟩
  rcases hy.eq_or_lt with hz | hpos
  · rw [← hz, div_zero]; exact le_max_right C 0
  · rw [div_le_iff₀ hpos]
    exact hxy.trans (mul_le_mul_of_nonneg_right (le_max_left C 0) hpos.le)

/-- **`0 ≤ η_t ≤ C`** at both stages, EVERYWHERE, and **`0 ≤ λ_t ≤ C^{t+1}`**: the bounds
the proof uses, derived from Assumption 1's printed η-clause. -/
theorem lam_bounds (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : ∃ C : ℝ, 0 ≤ C
    ∧ (∀ ω, 0 ≤ W0 pe0 f0 f01 S0 A0 ω ∧ W0 pe0 f0 f01 S0 A0 ω ≤ C)
    ∧ (∀ ω, 0 ≤ W1 pe1 f012 f0123 S0 A0 S1 A1 ω ∧ W1 pe1 f012 f0123 S0 A0 S1 A1 ω ≤ C)
    ∧ (∀ ω, 0 ≤ W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω
        ∧ W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω ≤ C ^ 2) := by
  obtain ⟨C, h0, h1⟩ := h.ovl
  have e0 : ∀ ω, 0 ≤ W0 pe0 f0 f01 S0 A0 ω ∧ W0 pe0 f0 f01 S0 A0 ω ≤ max C 0 := fun ω =>
    ratio_mem _ _ C (h0 (S0 ω) (A0 ω)).1 (h0 (S0 ω) (A0 ω)).2 (h.f01_nonneg _ _)
  have e1 : ∀ ω, 0 ≤ W1 pe1 f012 f0123 S0 A0 S1 A1 ω
      ∧ W1 pe1 f012 f0123 S0 A0 S1 A1 ω ≤ max C 0 := fun ω =>
    ratio_mem _ _ C (h1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)).1 (h1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)).2
      (h.f0123_nonneg _ _ _ _)
  refine ⟨max C 0, le_max_right C 0, e0, e1, fun ω => ⟨mul_nonneg (e0 ω).1 (e1 ω).1, ?_⟩⟩
  rw [sq]
  exact mul_le_mul (e0 ω).2 (e1 ω).2 (e1 ω).1 (le_max_right C 0)

theorem W0_abs_le (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : ∃ C : ℝ, ∀ ω, |W0 pe0 f0 f01 S0 A0 ω| ≤ C := by
  obtain ⟨C, -, e0, -, -⟩ := h.lam_bounds
  exact ⟨C, fun ω => by rw [abs_of_nonneg (e0 ω).1]; exact (e0 ω).2⟩

theorem W1_abs_le (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : ∃ C : ℝ, ∀ ω, |W1 pe1 f012 f0123 S0 A0 S1 A1 ω| ≤ C := by
  obtain ⟨C, -, -, e1, -⟩ := h.lam_bounds
  exact ⟨C, fun ω => by rw [abs_of_nonneg (e1 ω).1]; exact (e1 ω).2⟩

theorem lam1_abs_le (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : ∃ C : ℝ,
    ∀ ω, |W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω| ≤ C := by
  obtain ⟨C, -, -, -, e⟩ := h.lam_bounds
  exact ⟨C ^ 2, fun ω => by rw [abs_of_nonneg (e ω).1]; exact (e ω).2⟩

/-- **Assumption 1's μ-clause, DERIVED** (not assumed): for ANY sub-σ-algebra `m` -- in
particular `σ(s_t, a_t)`, where `μ_t = E[λ_t | s_t, a_t]` (Table 4, p. 36) -- the
conditional means of `λ_0 = η₀` and `λ_1 = η₀ η₁` lie in `[0, C]` and `[0, C²]` almost
surely (`μ_t ≤ C^{t+1}`), so Kallus and Uehara's single `C′ = max(C, C²)` serves every `t`; both
bounds are stated, so no relation between `C` and `C²` is needed. -/
theorem mu_clause [IsProbabilityMeasure P] (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) (m : MeasurableSpace Ω)
    (hm : m ≤ m₀) : ∃ C C' : ℝ,
    (∀ᵐ ω ∂P, 0 ≤ (P[W0 pe0 f0 f01 S0 A0 | m]) ω ∧ (P[W0 pe0 f0 f01 S0 A0 | m]) ω ≤ C)
    ∧ (∀ᵐ ω ∂P, 0 ≤ (P[fun ω => W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω | m]) ω
        ∧ (P[fun ω => W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω | m]) ω ≤ C') := by
  obtain ⟨C, -, e0, -, e⟩ := h.lam_bounds
  refine ⟨C, C ^ 2, condExp_mem_Icc hm ((h.W0_sm.mono h.sH0_le_m).aestronglyMeasurable) e0,
    condExp_mem_Icc hm ?_ e⟩
  exact (((h.W0_sm.mono h.sH0_le_sH1).mul h.W1_sm).mono h.sH1_le).aestronglyMeasurable

/-! ### The three terms -/

section Core

variable [IsProbabilityMeasure P]

/-- **The stage-1 weighted residual** `λ₁(R − q1)` is `L²` and has mean zero. -/
theorem resid1 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    MemLp (fun ω => W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω
        * (R ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))) 2 P
      ∧ ∫ ω, W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω
        * (R ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.lam1_abs_le
  exact weighted_residual_memLp_and_mean_zero (m := sH1) h.sH1_le
    ((h.W0_sm.mono h.sH0_le_sH1).mul h.W1_sm)
    (Filter.Eventually.of_forall hC) h.q1_sm h.R_L2 h.nuis_q1

theorem W1R_memLp (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    MemLp (fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω) 2 P := by
  obtain ⟨C, hC⟩ := h.W1_abs_le
  exact memLp2_mul_of_bounded ((h.W1_sm.mono h.sH1_le).aestronglyMeasurable)
    (Filter.Eventually.of_forall hC) h.R_L2

/-- **The stage-1 value** `v1 = E[η₁ R | H_s1]` is `L²` (conditional Jensen). -/
theorem v1_memLp (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : MemLp (v1 f012 g1 S0 A0 S1) 2 P :=
  MemLp.ae_eq h.nuis_v1 (h.W1R_memLp.condExp (m := sS1))

/-- **The stage-0 weighted residual** `η₀(v1 − q0)` is `L²` and has mean zero. -/
theorem resid0 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    MemLp (fun ω => W0 pe0 f0 f01 S0 A0 ω * (v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω))) 2 P
      ∧ ∫ ω, W0 pe0 f0 f01 S0 A0 ω * (v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω)) ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.W0_abs_le
  exact weighted_residual_memLp_and_mean_zero (m := sH0) h.sH0_le_m h.W0_sm
    (Filter.Eventually.of_forall hC) h.q0_sm h.v1_memLp h.nuis_q0

theorem W0v1_memLp (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    MemLp (fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω) 2 P := by
  obtain ⟨C, hC⟩ := h.W0_abs_le
  exact memLp2_mul_of_bounded ((h.W0_sm.mono h.sH0_le_m).aestronglyMeasurable)
    (Filter.Eventually.of_forall hC) h.v1_memLp

/-- **The initial value** `v0 = E[η₀ v1 | S0]` is `L²` (conditional Jensen). -/
theorem v0_memLp (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : MemLp (v0 f0 g0 S0) 2 P :=
  MemLp.ae_eq h.nuis_v0 (h.W0v1_memLp.condExp (m := sS0))

/-- `E[η₀ v1] = E[η₀ η₁ R]`: the tower over `H_s1`, pulling out the `H_s1`-measurable
`η₀`. -/
theorem W0v1_integral (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    ∫ ω, W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω ∂P
      = ∫ ω, W0 pe0 f0 f01 S0 A0 ω * (W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω) ∂P := by
  obtain ⟨C, hC⟩ := h.W0_abs_le
  have hW0 : StronglyMeasurable[sS1] (W0 pe0 f0 f01 S0 A0) := h.W0_sm.mono h.sH0_le
  have hU : Integrable (fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω) P :=
    h.W1R_memLp.integrable (by norm_num)
  have hWU : Integrable
      (fun ω => W0 pe0 f0 f01 S0 A0 ω * (W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω)) P :=
    (memLp2_mul_of_bounded ((h.W0_sm.mono h.sH0_le_m).aestronglyMeasurable)
      (Filter.Eventually.of_forall hC) h.W1R_memLp).integrable (by norm_num)
  have hpull := condExp_mul_of_stronglyMeasurable_left hW0 hWU hU
  have hv : (fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω)
      =ᵐ[P] fun ω => W0 pe0 f0 f01 S0 A0 ω
        * (P[fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω | sS1]) ω := by
    filter_upwards [h.nuis_v1] with ω hω
    rw [hω]
  rw [integral_congr_ae hv]
  calc ∫ ω, W0 pe0 f0 f01 S0 A0 ω
          * (P[fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω | sS1]) ω ∂P
        = ∫ ω, (P[W0 pe0 f0 f01 S0 A0 * fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω
            | sS1]) ω ∂P := (integral_congr_ae hpull).symm
      _ = ∫ ω, (W0 pe0 f0 f01 S0 A0 * fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω) ω ∂P :=
          integral_condExp h.sS1_le_m
      _ = _ := rfl

/-- **The initial value has mean `θ`**: `E[v0] = E[η₀ v1] = E[η₀ η₁ R] = θ` -- the
finite-horizon telescoping (towers over `S0` and `H_s1`). This is also the binding of
the IR's centring atom to the lowered target. -/
theorem v0_integral (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    ∫ ω, v0 f0 g0 S0 ω ∂P = target P pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R := by
  rw [target_eq, ← h.W0v1_integral, ← integral_congr_ae h.nuis_v0]
  exact integral_condExp h.sS0_le_m

/-- **The stage-1 value through the reward regression.** A candidate may write the stage-1
value as the conditional expectation of the weighted regression, `E[η₁ q1 | H_s1]`,
instead of `E[η₁ R | H_s1]`: they agree almost surely (pull-out of the `H_a1`-measurable
weight, `nuis_q1`, then the tower property), and the common value is `v1` by `nuis_v1`. -/
theorem condExp_W1_q1 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    P[fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω) | sS1]
      =ᵐ[P] v1 f012 g1 S0 A0 S1 := by
  have hR : Integrable R P := h.R_L2.integrable (by norm_num)
  have hWR : Integrable (fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω) P :=
    h.W1R_memLp.integrable (by norm_num)
  have h1 : P[fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω | sH1]
      =ᵐ[P] fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * (P[R | sH1]) ω :=
    condExp_mul_of_stronglyMeasurable_left h.W1_sm hWR hR
  have h2 : (fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * (P[R | sH1]) ω)
      =ᵐ[P] fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω) := by
    filter_upwards [h.nuis_q1] with ω hω
    simp only [hω]
  have h3 : P[P[fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω | sH1] | sS1]
      =ᵐ[P] P[fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω | sS1] :=
    condExp_condExp_of_le h.sS1_le h.sH1_le
  have h4 : P[fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω) | sS1]
      =ᵐ[P] P[P[fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω | sH1] | sS1] :=
    condExp_congr_ae (h1.trans h2).symm
  exact h4.trans (h3.trans h.nuis_v1)

/-- **The initial value through the stage-0 regression**: `E[η₀ q0 | S0] = v0` almost
surely (pull-out of the `H_a0`-measurable weight, `nuis_q0`, tower, `nuis_v0`). -/
theorem condExp_W0_q0 (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    P[fun ω => W0 pe0 f0 f01 S0 A0 ω * q0 (S0 ω) (A0 ω) | sS0] =ᵐ[P] v0 f0 g0 S0 := by
  have hv : Integrable (v1 f012 g1 S0 A0 S1) P := h.v1_memLp.integrable (by norm_num)
  have hWv : Integrable (fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω) P :=
    h.W0v1_memLp.integrable (by norm_num)
  have h1 : P[fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω | sH0]
      =ᵐ[P] fun ω => W0 pe0 f0 f01 S0 A0 ω * (P[v1 f012 g1 S0 A0 S1 | sH0]) ω :=
    condExp_mul_of_stronglyMeasurable_left h.W0_sm hWv hv
  have h2 : (fun ω => W0 pe0 f0 f01 S0 A0 ω * (P[v1 f012 g1 S0 A0 S1 | sH0]) ω)
      =ᵐ[P] fun ω => W0 pe0 f0 f01 S0 A0 ω * q0 (S0 ω) (A0 ω) := by
    filter_upwards [h.nuis_q0] with ω hω
    simp only [hω]
  have h3 : P[P[fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω | sH0] | sS0]
      =ᵐ[P] P[fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω | sS0] :=
    condExp_condExp_of_le h.sS0_le h.sH0_le_m
  have h4 : P[fun ω => W0 pe0 f0 f01 S0 A0 ω * q0 (S0 ω) (A0 ω) | sS0]
      =ᵐ[P] P[P[fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω | sH0] | sS0] :=
    condExp_congr_ae (h1.trans h2).symm
  exact h4.trans (h3.trans h.nuis_v0)

theorem hRepr_memLp (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    MemLp (hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R) 2 P :=
  ((h.resid1).1.add (h.resid0).1).add h.v0_memLp

theorem hRepr_integral (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    ∫ ω, hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω ∂P
      = target P pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R := by
  have i1 := (h.resid1).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i0 := (h.resid0).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have iv := h.v0_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  show ∫ ω, (W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω
      * (R ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))
    + W0 pe0 f0 f01 S0 A0 ω * (v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω))
    + v0 f0 g0 S0 ω) ∂P = _
  have i10 : Integrable (fun ω => W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω
      * (R ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))
    + W0 pe0 f0 f01 S0 A0 ω * (v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω))) P := i1.add i0
  rw [integral_add i10 iv, integral_add i1 i0, (h.resid1).2, (h.resid0).2,
    h.v0_integral, zero_add, zero_add]

theorem candidateRaw_integral (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) (θ : ℝ) :
    ∫ ω, candidateRaw pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R θ ω ∂P
      = target P pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R - θ := by
  have hint : Integrable (hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R) P :=
    h.hRepr_memLp.integrable (by norm_num)
  show ∫ ω, (hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω - θ) ∂P = _
  rw [integral_sub hint (integrable_const θ), h.hRepr_integral]
  simp

/-- **The centring constant, pinned (an iff)**: one copy of `θ`. The policy is FIXED,
so no second copy of the functional appears. -/
theorem centring_constant_unique (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) (θ : ℝ) :
    ∫ ω, candidateRaw pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R θ ω ∂P = 0
      ↔ θ = target P pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R := by
  rw [h.candidateRaw_integral]
  constructor
  · intro e; linarith
  · intro e; rw [e]; ring

/-- **Representation against the compiled derivative**, for every mean-zero `s ∈ L²`. -/
theorem representation (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) (θ : ℝ) (s : Ω → ℝ) (hs2 : MemLp s 2 P)
    (hs0 : ∫ ω, s ω ∂P = 0) :
    ∫ ω, candidateRaw pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R θ ω * s ω ∂P
      = ∫ ω, hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω * s ω ∂P := by
  have hKs : Integrable
      (fun ω => hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω * s ω) P :=
    h.hRepr_memLp.integrable_mul hs2
  have hcs : Integrable (fun ω => θ * s ω) P := (hs2.integrable (by norm_num)).const_mul θ
  have hrw : (fun ω => candidateRaw pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R θ ω
        * s ω)
      = fun ω => hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω * s ω
        - θ * s ω := by
    funext ω; simp only [candidateRaw]; ring
  rw [hrw, integral_sub hKs hcs, integral_const_mul, hs0]
  ring

theorem candidate_memLp_and_mean_zero (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    MemLp (candidateRaw pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R
        (target P pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R)) 2 P
      ∧ ∫ ω, candidateRaw pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R
        (target P pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R) ω ∂P = 0 := by
  refine ⟨?_, (h.centring_constant_unique _).2 rfl⟩
  show MemLp (fun ω => hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω
    - target P pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R) 2 P
  exact h.hRepr_memLp.sub (memLp_const _)

end Core

/-! ### The printed denominators are positive almost surely -/

/-- `f01(S0, A0) > 0` almost surely: `{f01 ≤ 0}` has `f01·(ν ⊗ μA)`-mass 0. -/
theorem ae_f01_pos (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : ∀ᵐ ω ∂P, 0 < f01 (S0 ω) (A0 ω) := by
  have hS : MeasurableSet {p : σ × α | f01 p.1 p.2 ≤ 0} :=
    measurableSet_le h.f01_meas measurable_const
  have h0 : P.map (fun ω => (S0 ω, A0 ω)) {p : σ × α | f01 p.1 p.2 ≤ 0} = 0 := by
    rw [h.law01, withDensity_apply _ hS]
    have hz : Set.EqOn (fun p : σ × α => ENNReal.ofReal (f01 p.1 p.2)) (fun _ => 0)
        {p : σ × α | f01 p.1 p.2 ≤ 0} := fun p hp => ENNReal.ofReal_eq_zero.2 hp
    rw [setLIntegral_congr_fun hS hz]
    simp
  rw [Measure.map_apply (h.S0_meas₀.prodMk h.A0_meas₀) hS] at h0
  rw [ae_iff]
  refine measure_mono_null (fun ω hω => ?_) h0
  simp only [Set.mem_setOf_eq, not_lt] at hω
  exact hω

/-- `f0123(H_a1) > 0` almost surely, from the joint law. -/
theorem ae_f0123_pos (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : ∀ᵐ ω ∂P, 0 < f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω) := by
  have hS : MeasurableSet {p : (σ × α) × (σ × α) | f0123 p.1.1 p.1.2 p.2.1 p.2.2 ≤ 0} :=
    measurableSet_le h.f0123_meas measurable_const
  have h0 : P.map (fun ω => ((S0 ω, A0 ω), (S1 ω, A1 ω)))
      {p : (σ × α) × (σ × α) | f0123 p.1.1 p.1.2 p.2.1 p.2.2 ≤ 0} = 0 := by
    rw [h.law, withDensity_apply _ hS]
    have hz : Set.EqOn (fun p : (σ × α) × (σ × α) =>
        ENNReal.ofReal (f0123 p.1.1 p.1.2 p.2.1 p.2.2)) (fun _ => 0)
        {p : (σ × α) × (σ × α) | f0123 p.1.1 p.1.2 p.2.1 p.2.2 ≤ 0} :=
      fun p hp => ENNReal.ofReal_eq_zero.2 hp
    rw [setLIntegral_congr_fun hS hz]
    simp
  rw [Measure.map_apply ((h.S0_meas₀.prodMk h.A0_meas₀).prodMk
    (h.S1_meas₀.prodMk h.A1_meas₀)) hS] at h0
  rw [ae_iff]
  refine measure_mono_null (fun ω hω => ?_) h0
  simp only [Set.mem_setOf_eq, not_lt] at hω
  exact hω

end NMDP2Law

/-! ## §4 The StatLean adapter -/

section Certificate

variable {Ω : Type*} {sS0 sH0 sS1 sH1 m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {σ : Type*} [MeasurableSpace σ]
  {ν : Measure σ} {α : Type*} [MeasurableSpace α] {μA : Measure α}
  {S0 : Ω → σ} {A0 : Ω → α} {S1 : Ω → σ} {A1 : Ω → α} {R : Ω → ℝ}
  {f0 : σ → ℝ} {f01 : σ → α → ℝ} {f012 : σ → α → σ → ℝ} {f0123 : σ → α → σ → α → ℝ}
  {pe0 : α → σ → ℝ} {pe1 : α → σ → α → σ → ℝ}
  {q1 : σ → α → σ → α → ℝ} {g1 : σ → α → σ → ℝ} {q0 : σ → α → ℝ} {g0 : σ → ℝ}

noncomputable def candidate (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) : CandidateIF P where
  raw := candidateRaw pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R
    (target P pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R)
  memLp2 := h.candidate_memLp_and_mean_zero.1
  mean_zero := h.candidate_memLp_and_mean_zero.2

/-- **The pathwise derivative** `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED representer. -/
noncomputable def derivCLM (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (h.hRepr_memLp.toLp
    (hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = h.hRepr_memLp.toLp (hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R)
        - (∫ ω, hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω ∂P)
          • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := h.hRepr_memLp.coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub
    (h.hRepr_memLp.toLp (hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R))
    ((∫ ω, hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul
    (∫ ω, hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3]
  simp only [candidate, candidateRaw]
  rw [h.hRepr_integral]
  ring

theorem eif_clause (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g'
  have hg : integralL2 P ((g' : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
    have hmem := (g' : ↥(L2ZeroMean P)).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hcoe := candidate_coe h
  show inner ℝ ((candidate h).toL2ZeroMean) ((g' : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate h).toL2ZeroMean) ((g' : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate h).toL2ZeroMean : Lp ℝ 2 P))
            (((g' : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe, inner_sub_left, real_inner_smul_left]
  simp only [derivCLM, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  rw [show (inner ℝ (oneL2 P) (((g' : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
        = integralL2 P (((g' : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hg]
  ring

/-- **Headline.** The two-stage non-Markov policy-value candidate (Kallus and Uehara's
Theorem 1 at `T = 1`) is the efficient influence function of `dψ = ⟪hRepr, ·⟫` on the
full tangent space of the model M1, at every law satisfying `NMDP2Law` (their
Assumptions 1 and 2 as printed), for every fixed evaluation policy. -/
theorem nmdp2_value_isEIF (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
    pe0 pe1 q1 g1 q0 g0) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

#print axioms NMDP2Law.R_abs_le
#print axioms NMDP2Law.R_L2
#print axioms NMDP2Law.dom_abs
#print axioms NMDP2Law.lam_bounds
#print axioms NMDP2Law.mu_clause
#print axioms NMDP2Law.resid1
#print axioms NMDP2Law.resid0
#print axioms NMDP2Law.v0_integral
#print axioms NMDP2Law.condExp_W1_q1
#print axioms NMDP2Law.condExp_W0_q0
#print axioms NMDP2Law.hRepr_integral
#print axioms NMDP2Law.centring_constant_unique
#print axioms NMDP2Law.representation
#print axioms NMDP2Law.ae_f01_pos
#print axioms NMDP2Law.ae_f0123_pos
#print axioms nmdp2_value_isEIF

end AutoEIF.NMDP2Value
