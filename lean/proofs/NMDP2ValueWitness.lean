-- NMDP2Value.lean verbatim (+0 imports), then the witness; tests/test_policy_value_nonmarkov_two_stage.py checks the inclusion byte for byte.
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

/-!
# Witness: the prelude's hypotheses are satisfiable, not degenerately, and the audit mutants fail

WHY THIS SECTION EXISTS. A theorem whose hypotheses nothing satisfies compiles cleanly
and says nothing. `NMDP2Law` is an interacting premise set -- the joint density of
`(S0, A0, S1, A1)`, the density of `(S0, A0)` and the two marginals OF THE SAME law,
Kallus and Uehara's Assumption 1 (the η-clause at both stages) and Assumption 2, and four
nuisance identities over a four-level filtration -- and that they can hold at once,
non-degenerately and OUTSIDE the Markov model, is a claim. This section proves it for the
very `NMDP2Law` the headline theorem `nmdp2_value_isEIF` quantifies over (the prelude
above is embedded verbatim, not restated), and then shows that eight audit mutants of the
candidate fail at the same law while the candidate itself passes.

## The law (32 atoms)

`O = (((S0, A0), (S1, A1)), V)`: Boolean states and actions and an unobserved fair sign
`V`. The reference measures are `ν = μA = unif2`, the uniform probability on `Bool`.

* `P(S0 = s) = 1/2`; the behaviour policy `π^b_0(T | T) = 1/4`, `π^b_0(T | F) = 1/2`;
* the transition `P(S1 = T | s0, a0)` is `1/2, 1/4, 3/4, 1/2` at `TT, TF, FT, FF`: it reads
  the ACTION `a0`;
* the stage-1 behaviour policy `π^b_1(T | s0, a0, s1) = 1/4` if `a0 = s1`, else `1/2`: it
  reads the PAST action `a0`, so the law is OUTSIDE the Markov model (`π^b_1` is not a
  function of `s1`);
* the reward `R = r + sgn V`, `r = 2 + [a1] + [s0 ∧ a0]`: it reads the PAST `(s0, a0)`;
  `1 ≤ R ≤ 5` (Assumption 2 with `R_max = 5`);
* the evaluation policy (density w.r.t. `μA`) `pe(a, s) = 3/2` if `a = s`, `1/2` otherwise
  (`π^e(a = s | s) = 3/4`), applied at both stages (the Markov `π^e` AutoEIF prints).

Densities with respect to the reference measures: `f0 = 1`, `f01 = 2 π^b_0`,
`f012 = 4 π^b_0 P(s1 | s0, a0)`, `f0123 = 8 π^b_0 P(s1 | s0, a0) π^b_1`. The ratios are
`η_0 ∈ {3, 1/3, 1/2, 3/2}`, `η_1 ∈ {3, 1/3, 1/2, 3/2, 1}`: Assumption 1 holds with `C = 3`.
The nuisances: `q1 = r`; `v1 = 2 + [s0 ∧ a0] + (3/4 if s1 else 1/4)`; `q0 = 7/2, 19/8,
21/8, 5/2`; `v0(T) = 103/32`, `v0(F) = 81/32`; the policy value `θ = 23/8`.

## Non-degeneracy (all kernel-checked)

The behaviour policy at stage 1, the transition and the reward read the past
(`history_dependent`); the cumulative ratio `λ_1 = η_0 η_1` is NOT almost surely the
marginal ratio `μ_1 = E[λ_1 | S1, A1]` (`lambda_ne_mu`: the law is where Theorem 1 and
Theorem 3 differ); `targetW_ne_zero`; `candidateW_not_ae_zero`; the reward is stochastic
given the whole history.

## The audit mutants (`§M`)

(1) the stage-1 residual dropped; (2) the stage-0 residual dropped; (3) `η_1` alone for
`λ_1` (the wrong action ratio); (4) the MARKOV ratio `μ_1 = E[λ_1 | S1, A1]` for `λ_1`
(Theorem 3's weight, at a law outside the Markov model); (5) no centring; (6) double
centring; (7) the known-initial-law form (`v0 − θ` dropped); (8) IPW only. The mean-zero
ones fail representation (`mutant_fails`), the centring ones fail the mean, and the true
candidate passes both (`candidateW_passes`).

Nothing in this section asserts efficiency: it shows only that the premise set of the
prelude is inhabited, non-degenerately, and that the audit is sharp at it.
-/

namespace AutoEIF.NMDP2ValueWitness

open MeasureTheory
open AutoEIF.NMDP2Value
open scoped ENNReal

noncomputable section

/-! ## §W1 The reference measure and the noise -/

/-- The uniform probability on `Bool`: the reference measure `ν = μA`, and the law of the
noise sign `V`. -/
def unif2 : Measure Bool := (2 : ℝ≥0∞)⁻¹ • Measure.count

instance unif2_isProb : IsProbabilityMeasure unif2 := by
  constructor
  have h : Measure.count (Set.univ : Set Bool) = 2 := by
    rw [Measure.count_univ]; simp
  rw [unif2, Measure.smul_apply, smul_eq_mul, h]
  rw [ENNReal.inv_mul_cancel] <;> norm_num

theorem unif2_singleton (b : Bool) : unif2 {b} = ENNReal.ofReal (1 / 2) := by
  rw [unif2, Measure.smul_apply, smul_eq_mul, Measure.count_singleton, mul_one, one_div,
    ENNReal.ofReal_inv_of_pos (by norm_num : (0 : ℝ) < 2), ENNReal.ofReal_ofNat]

theorem unif2_real_singleton (b : Bool) : unif2.real {b} = 1 / 2 := by
  rw [measureReal_def, unif2_singleton, ENNReal.toReal_ofReal (by norm_num : (0 : ℝ) ≤ 1 / 2)]

theorem integral_unif2 (f : Bool → ℝ) : ∫ b, f b ∂unif2 = (f true + f false) / 2 := by
  rw [integral_fintype Integrable.of_finite, Fintype.sum_bool]
  simp only [unif2_real_singleton, smul_eq_mul]
  ring

/-- `±1` from a Boolean coordinate. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

@[simp] theorem sgn_true : sgn true = 1 := rfl

@[simp] theorem sgn_false : sgn false = -1 := rfl

/-- A Boolean as `0`/`1`. -/
def ind (b : Bool) : ℝ := if b then 1 else 0

@[simp] theorem ind_true : ind true = 1 := rfl

@[simp] theorem ind_false : ind false = 0 := rfl

/-! ## §W2 The tables -/

/-- The stage-0 behaviour policy `π^b_0(a0 | s0)`. -/
def pb0W : Bool → Bool → ℝ
  | true, true => 1 / 4
  | true, false => 3 / 4
  | false, true => 1 / 2
  | false, false => 1 / 2

/-- The transition `P(S1 = s1 | s0, a0)`: it reads the action. -/
def trW : Bool → Bool → Bool → ℝ
  | true, true, true => 1 / 2
  | true, true, false => 1 / 2
  | true, false, true => 1 / 4
  | true, false, false => 3 / 4
  | false, true, true => 3 / 4
  | false, true, false => 1 / 4
  | false, false, true => 1 / 2
  | false, false, false => 1 / 2

/-- The stage-1 behaviour policy `π^b_1(a1 | s0, a0, s1)`: `1/4` on `a1 = T` when
`a0 = s1`, else `1/2` -- it reads the PAST action. -/
def pb1W : Bool → Bool → Bool → Bool → ℝ
  | _, true, true, true => 1 / 4
  | _, true, true, false => 3 / 4
  | _, false, false, true => 1 / 4
  | _, false, false, false => 3 / 4
  | _, true, false, _ => 1 / 2
  | _, false, true, _ => 1 / 2

/-- The joint density of `(S0, A0, S1, A1)` w.r.t. `(unif2 ⊗ unif2) ⊗ (unif2 ⊗ unif2)`:
sixteen times the cell probability `(1/2) π^b_0 P(s1 | s0, a0) π^b_1`. -/
def f0123W (s a s' a' : Bool) : ℝ := 8 * pb0W s a * trW s a s' * pb1W s a s' a'

/-- The density of `(S0, A0, S1)`: its `A1`-marginal. -/
def f012W (s a s' : Bool) : ℝ := 4 * pb0W s a * trW s a s'

/-- The density of `(S0, A0)`. -/
def f01W (s a : Bool) : ℝ := 2 * pb0W s a

/-- The initial-state density (`P(S0 = s) = 1/2`). -/
def f0W (_s : Bool) : ℝ := 1

/-- The evaluation policy as a density w.r.t. `μA`: `pe(a, s) = 2 π^e(a | s)`,
`π^e(a = s | s) = 3/4`. -/
def peW : Bool → Bool → ℝ
  | true, true => 3 / 2
  | false, true => 1 / 2
  | true, false => 1 / 2
  | false, false => 3 / 2

/-- The stage-1 evaluation policy in the prelude's history-reading form: the Markov
`π^e(a1 | s1)` (the instance AutoEIF prints). -/
def pe1W (a : Bool) (_s : Bool) (_a0 : Bool) (s' : Bool) : ℝ := peW a s'

/-- The mean reward `r = 2 + [a1] + [s0 ∧ a0]`: it reads the PAST. -/
def rW (s a _s' a' : Bool) : ℝ := 2 + ind a' + ind (s && a)

/-- The reward regression `q1 = E[R | H_a1] = r` (`nuis_q1W`). -/
def q1W (s a s' a' : Bool) : ℝ := rW s a s' a'

/-- The stage-1 value `v1 = Σ_a1 π^e(a1 | s1) r = 2 + [s0 ∧ a0] + (3/4 or 1/4)`. -/
def v1W (s a s' : Bool) : ℝ := 2 + ind (s && a) + (if s' then 3 / 4 else 1 / 4)

/-- `g1 = v1/f012` (`nuis_v1W`). -/
def g1W (s a s' : Bool) : ℝ := v1W s a s' / f012W s a s'

/-- The stage-0 regression `q0 = E[v1 | S0, A0]` (`nuis_q0W`). -/
def q0W : Bool → Bool → ℝ
  | true, true => 7 / 2
  | true, false => 19 / 8
  | false, true => 21 / 8
  | false, false => 5 / 2

/-- `g0 = v0/f0 = v0`, the initial value (`nuis_v0W`). -/
def g0W : Bool → ℝ
  | true => 103 / 32
  | false => 81 / 32

@[simp] theorem pb0W_tt : pb0W true true = 1 / 4 := rfl
@[simp] theorem pb0W_tf : pb0W true false = 3 / 4 := rfl
@[simp] theorem pb0W_ft : pb0W false true = 1 / 2 := rfl
@[simp] theorem pb0W_ff : pb0W false false = 1 / 2 := rfl
@[simp] theorem trW_ttt : trW true true true = 1 / 2 := rfl
@[simp] theorem trW_ttf : trW true true false = 1 / 2 := rfl
@[simp] theorem trW_tft : trW true false true = 1 / 4 := rfl
@[simp] theorem trW_tff : trW true false false = 3 / 4 := rfl
@[simp] theorem trW_ftt : trW false true true = 3 / 4 := rfl
@[simp] theorem trW_ftf : trW false true false = 1 / 4 := rfl
@[simp] theorem trW_fft : trW false false true = 1 / 2 := rfl
@[simp] theorem trW_fff : trW false false false = 1 / 2 := rfl
@[simp] theorem pb1W_ttt (s : Bool) : pb1W s true true true = 1 / 4 := rfl
@[simp] theorem pb1W_ttf (s : Bool) : pb1W s true true false = 3 / 4 := rfl
@[simp] theorem pb1W_fft (s : Bool) : pb1W s false false true = 1 / 4 := rfl
@[simp] theorem pb1W_fff (s : Bool) : pb1W s false false false = 3 / 4 := rfl
@[simp] theorem pb1W_tf (s a' : Bool) : pb1W s true false a' = 1 / 2 := by cases a' <;> rfl
@[simp] theorem pb1W_ft (s a' : Bool) : pb1W s false true a' = 1 / 2 := by cases a' <;> rfl
@[simp] theorem peW_tt : peW true true = 3 / 2 := rfl
@[simp] theorem peW_ft : peW false true = 1 / 2 := rfl
@[simp] theorem peW_tf : peW true false = 1 / 2 := rfl
@[simp] theorem peW_ff : peW false false = 3 / 2 := rfl
@[simp] theorem q0W_tt : q0W true true = 7 / 2 := rfl
@[simp] theorem q0W_tf : q0W true false = 19 / 8 := rfl
@[simp] theorem q0W_ft : q0W false true = 21 / 8 := rfl
@[simp] theorem q0W_ff : q0W false false = 5 / 2 := rfl
@[simp] theorem g0W_t : g0W true = 103 / 32 := rfl
@[simp] theorem g0W_f : g0W false = 81 / 32 := rfl

theorem pb0W_pos (s a : Bool) : 0 < pb0W s a := by cases s <;> cases a <;> norm_num
theorem trW_pos (s a s' : Bool) : 0 < trW s a s' := by
  cases s <;> cases a <;> cases s' <;> norm_num
theorem pb1W_pos (s a s' a' : Bool) : 0 < pb1W s a s' a' := by
  cases a <;> cases s' <;> cases a' <;> norm_num
theorem peW_nonneg (a s : Bool) : 0 ≤ peW a s := by cases a <;> cases s <;> norm_num

theorem f0123W_pos (s a s' a' : Bool) : 0 < f0123W s a s' a' := by
  unfold f0123W
  have := pb0W_pos s a; have := trW_pos s a s'; have := pb1W_pos s a s' a'
  positivity

theorem f0123W_nonneg (s a s' a' : Bool) : 0 ≤ f0123W s a s' a' := (f0123W_pos s a s' a').le

theorem f01W_pos (s a : Bool) : 0 < f01W s a := by
  unfold f01W; have := pb0W_pos s a; positivity

theorem f01W_nonneg (s a : Bool) : 0 ≤ f01W s a := (f01W_pos s a).le

theorem f012W_pos (s a s' : Bool) : 0 < f012W s a s' := by
  unfold f012W; have := pb0W_pos s a; have := trW_pos s a s'; positivity

/-- **The binding `marg012`**: `f012(s0, a0, s1) = ∫ f0123(s0, a0, s1, a1) dμA(a1)`. -/
theorem f012W_marginal (s a s' : Bool) : f012W s a s' = ∫ a', f0123W s a s' a' ∂unif2 := by
  rw [integral_unif2]
  unfold f012W f0123W
  cases a <;> cases s' <;> (simp; ring)

/-- **The binding `marg0`**: `f0(s0) = ∫ f01(s0, a0) dμA(a0)`. -/
theorem f0W_marginal (s : Bool) : f0W s = ∫ a, f01W s a ∂unif2 := by
  rw [integral_unif2]
  unfold f0W f01W
  cases s <;> norm_num

/-! ## §W3 The law and the sample space -/

/-- The history space `(Bool × Bool) × (Bool × Bool)` and its reference product measure. -/
abbrev HW := (Bool × Bool) × (Bool × Bool)

def refW : Measure HW := (unif2.prod unif2).prod (unif2.prod unif2)

theorem unif2_prod_singleton (s a : Bool) :
    (unif2.prod unif2) {(s, a)} = ENNReal.ofReal (1 / 4) := by
  rw [← Set.singleton_prod_singleton, Measure.prod_prod, unif2_singleton, unif2_singleton,
    ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 2)]
  norm_num

theorem refW_singleton (x : HW) : refW {x} = ENNReal.ofReal (1 / 16) := by
  obtain ⟨⟨s, a⟩, ⟨s', a'⟩⟩ := x
  rw [refW, ← Set.singleton_prod_singleton, Measure.prod_prod, unif2_prod_singleton,
    unif2_prod_singleton, ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 4)]
  norm_num

/-- The law of the history: density `f0123W` w.r.t. `refW`. -/
def QW : Measure HW :=
  refW.withDensity (fun p => ENNReal.ofReal (f0123W p.1.1 p.1.2 p.2.1 p.2.2))

theorem QW_singleton (x : HW) :
    QW {x} = ENNReal.ofReal (f0123W x.1.1 x.1.2 x.2.1 x.2.2 / 16) := by
  rw [QW, withDensity_apply _ (measurableSet_singleton _), lintegral_singleton,
    refW_singleton, ← ENNReal.ofReal_mul (f0123W_nonneg _ _ _ _)]
  congr 1
  ring

theorem f0123W_sum : ∑ x : HW, f0123W x.1.1 x.1.2 x.2.1 x.2.2 / 16 = 1 := by
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, f0123W]
  norm_num

instance QW_isProb : IsProbabilityMeasure QW := by
  constructor
  rw [← Finset.coe_univ, ← sum_measure_singleton]
  simp only [QW_singleton]
  rw [← ENNReal.ofReal_sum_of_nonneg
    (fun x _ => div_nonneg (f0123W_nonneg _ _ _ _) (by norm_num)), f0123W_sum,
    ENNReal.ofReal_one]

/-- The sample space `(history, V)`: 32 atoms. -/
abbrev ΩW := HW × Bool

/-- The history, independent of the fair sign `V ~ unif2`. -/
def PW : Measure ΩW := QW.prod unif2

instance PW_isProb : IsProbabilityMeasure PW := by
  unfold PW
  infer_instance

theorem PW_singleton (x : ΩW) :
    PW {x} = ENNReal.ofReal (f0123W x.1.1.1 x.1.1.2 x.1.2.1 x.1.2.2 / 32) := by
  obtain ⟨h, v⟩ := x
  rw [← Set.singleton_prod_singleton, PW, Measure.prod_prod, QW_singleton, unif2_singleton,
    ← ENNReal.ofReal_mul (div_nonneg (f0123W_nonneg _ _ _ _) (by norm_num : (0 : ℝ) ≤ 16))]
  congr 1
  ring

theorem PW_real_singleton (x : ΩW) :
    PW.real {x} = f0123W x.1.1.1 x.1.1.2 x.1.2.1 x.1.2.2 / 32 := by
  rw [measureReal_def, PW_singleton,
    ENNReal.toReal_ofReal (div_nonneg (f0123W_nonneg _ _ _ _) (by norm_num : (0 : ℝ) ≤ 32))]

theorem PW_singleton_ne_zero (x : ΩW) : PW {x} ≠ 0 := by
  rw [PW_singleton, ne_eq, ENNReal.ofReal_eq_zero, not_le]
  exact div_pos (f0123W_pos _ _ _ _) (by norm_num)

/-- **Integration at the witness** is a finite sum over the 32 atoms. -/
theorem integral_atom (f : ΩW → ℝ) :
    ∫ ω, f ω ∂PW = ∑ s : Bool, ∑ a : Bool, ∑ s' : Bool, ∑ a' : Bool, ∑ v : Bool,
      f0123W s a s' a' / 32 * f (((s, a), (s', a')), v) := by
  rw [integral_fintype Integrable.of_finite]
  simp only [Fintype.sum_prod_type, PW_real_singleton, smul_eq_mul]

theorem holds_at_atom {p : ΩW → Prop} (h : ∀ᵐ ω ∂PW, p ω) (x : ΩW) : p x := by
  by_contra hx
  refine PW_singleton_ne_zero x (measure_mono_null (fun y hy => ?_) (ae_iff.1 h))
  rw [Set.mem_singleton_iff.1 hy]
  exact hx

theorem eq_at_atom {f g : ΩW → ℝ} (h : f =ᵐ[PW] g) (x : ΩW) : f x = g x := holds_at_atom h x

theorem not_ae_eq_const_of_atom {f : ΩW → ℝ} {c : ℝ} (x : ΩW) (hx : f x ≠ c) :
    ¬ f =ᵐ[PW] fun _ => c := fun h => hx (eq_at_atom h x)

/-! ## §W4 The observation and the filtration -/

def S0W (ω : ΩW) : Bool := ω.1.1.1
def A0W (ω : ΩW) : Bool := ω.1.1.2
def S1W (ω : ΩW) : Bool := ω.1.2.1
def A1W (ω : ΩW) : Bool := ω.1.2.2

/-- The reward `R = r + sgn V`: bounded, and NOT a function of the history. -/
def RW (ω : ΩW) : ℝ := rW (S0W ω) (A0W ω) (S1W ω) (A1W ω) + sgn ω.2

@[simp] theorem S0W_mk (s a s' a' v : Bool) : S0W (((s, a), (s', a')), v) = s := rfl
@[simp] theorem A0W_mk (s a s' a' v : Bool) : A0W (((s, a), (s', a')), v) = a := rfl
@[simp] theorem S1W_mk (s a s' a' v : Bool) : S1W (((s, a), (s', a')), v) = s' := rfl
@[simp] theorem A1W_mk (s a s' a' v : Bool) : A1W (((s, a), (s', a')), v) = a' := rfl
@[simp] theorem RW_mk (s a s' a' v : Bool) :
    RW (((s, a), (s', a')), v) = rW s a s' a' + sgn v := rfl

theorem RW_bounds (ω : ΩW) : 0 ≤ RW ω ∧ RW ω ≤ 5 := by
  obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, v⟩ := ω
  cases s <;> cases a <;> cases a' <;> cases v <;> norm_num [rW]

/-- The ambient σ-algebra, NAMED. -/
@[reducible] def mFull : MeasurableSpace ΩW := inferInstance

/-- `σ(S0)`. -/
@[reducible] def sS0W : MeasurableSpace ΩW :=
  MeasurableSpace.comap S0W (inferInstance : MeasurableSpace Bool)

/-- `σ(H_a0) = σ(S0, A0)`. -/
@[reducible] def sH0W : MeasurableSpace ΩW :=
  MeasurableSpace.comap (fun ω : ΩW => ω.1.1) (inferInstance : MeasurableSpace (Bool × Bool))

/-- `σ(H_s1) = σ(S0, A0, S1)`. -/
@[reducible] def sS1W : MeasurableSpace ΩW :=
  MeasurableSpace.comap (fun ω : ΩW => (ω.1.1, ω.1.2.1))
    (inferInstance : MeasurableSpace ((Bool × Bool) × Bool))

/-- `σ(H_a1) = σ(S0, A0, S1, A1)`. -/
@[reducible] def sH1W : MeasurableSpace ΩW :=
  MeasurableSpace.comap (fun ω : ΩW => ω.1) (inferInstance : MeasurableSpace HW)

/-- `σ(S1, A1)`: the Markov model's conditioning set at stage 1 (for `μ_1`). -/
@[reducible] def sSA1W : MeasurableSpace ΩW :=
  MeasurableSpace.comap (fun ω : ΩW => ω.1.2) (inferInstance : MeasurableSpace (Bool × Bool))

theorem sH1W_le : sH1W ≤ mFull := measurable_fst.comap_le

theorem sSA1W_le : sSA1W ≤ mFull := (measurable_snd.comp measurable_fst).comap_le

theorem G1_meas : Measurable[sH1W] (fun ω : ΩW => ω.1) := measurable_iff_comap_le.mpr le_rfl

theorem GS1_meas : Measurable[sS1W] (fun ω : ΩW => (ω.1.1, ω.1.2.1)) :=
  measurable_iff_comap_le.mpr le_rfl

theorem G0_meas : Measurable[sH0W] (fun ω : ΩW => ω.1.1) := measurable_iff_comap_le.mpr le_rfl

theorem S0W_meas_sS0 : Measurable[sS0W] S0W := measurable_iff_comap_le.mpr le_rfl

theorem S0W_meas_sH0 : Measurable[sH0W] S0W := measurable_fst.comp G0_meas

theorem A0W_meas_sH0 : Measurable[sH0W] A0W := measurable_snd.comp G0_meas

theorem S1W_meas_sS1 : Measurable[sS1W] S1W := measurable_snd.comp GS1_meas

theorem A1W_meas_sH1 : Measurable[sH1W] A1W := (measurable_snd.comp measurable_snd).comp G1_meas

theorem sS0W_le_sH0W : sS0W ≤ sH0W := S0W_meas_sH0.comap_le

theorem sH0W_le_sS1W : sH0W ≤ sS1W := (measurable_fst.comp GS1_meas).comap_le

theorem sS1W_le_sH1W : sS1W ≤ sH1W :=
  ((measurable_fst.prodMk (measurable_fst.comp measurable_snd)).comp G1_meas).comap_le

theorem sS1W_le : sS1W ≤ mFull := sS1W_le_sH1W.trans sH1W_le
theorem sH0W_le : sH0W ≤ mFull := sH0W_le_sS1W.trans sS1W_le
theorem sS0W_le : sS0W ≤ mFull := sS0W_le_sH0W.trans sH0W_le

/-! ## §W5 Conditional expectations at the witness, fibre by fibre -/

/-- **Conditioning on σ(H_a1)**: the noise averages out. -/
theorem condExp_H1_of_fibre (F : ΩW → ℝ) (G : Bool → Bool → Bool → Bool → ℝ)
    (hfib : ∀ s a s' a', F (((s, a), (s', a')), true) + F (((s, a), (s', a')), false)
      = 2 * G s a s' a') :
    PW[F | sH1W] =ᵐ[PW] fun ω => G (S0W ω) (A0W ω) (S1W ω) (A1W ω) := by
  have hGm : Measurable[sH1W] (fun ω : ΩW => G (S0W ω) (A0W ω) (S1W ω) (A1W ω)) :=
    (Measurable.of_discrete (f := fun x : HW => G x.1.1 x.1.2 x.2.1 x.2.2)).comp G1_meas
  refine (ae_eq_condExp_of_forall_setIntegral_eq sH1W_le Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete, integral_atom, integral_atom]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ =>
    Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun a' _ => ?_
  by_cases hB : ((s, a), (s', a')) ∈ B
  · simp only [Set.indicator_of_mem, Set.mem_preimage, hB, S0W_mk, A0W_mk, S1W_mk, A1W_mk,
      Fintype.sum_bool]
    linear_combination (-(f0123W s a s' a' / 32)) * hfib s a s' a'
  · simp only [Set.indicator_of_notMem, Set.mem_preimage, hB, not_false_eq_true,
      Fintype.sum_bool, mul_zero, add_zero]

/-- **Conditioning on σ(H_s1)**: the `f0123`-weighted average over `A1` and the noise. -/
theorem condExp_S1_of_fibre (F : ΩW → ℝ) (G : Bool → Bool → Bool → ℝ)
    (hfib : ∀ s a s', f0123W s a s' true * (F (((s, a), (s', true)), true)
          + F (((s, a), (s', true)), false))
        + f0123W s a s' false * (F (((s, a), (s', false)), true)
          + F (((s, a), (s', false)), false))
      = 2 * (f0123W s a s' true + f0123W s a s' false) * G s a s') :
    PW[F | sS1W] =ᵐ[PW] fun ω => G (S0W ω) (A0W ω) (S1W ω) := by
  have hGm : Measurable[sS1W] (fun ω : ΩW => G (S0W ω) (A0W ω) (S1W ω)) :=
    (Measurable.of_discrete (f := fun x : (Bool × Bool) × Bool => G x.1.1 x.1.2 x.2)).comp
      GS1_meas
  refine (ae_eq_condExp_of_forall_setIntegral_eq sS1W_le Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete, integral_atom, integral_atom]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ =>
    Finset.sum_congr rfl fun s' _ => ?_
  by_cases hB : ((s, a), s') ∈ B
  · simp only [Set.indicator_of_mem, Set.mem_preimage, hB, S0W_mk, A0W_mk, S1W_mk,
      Fintype.sum_bool]
    linear_combination (-(1 / 32 : ℝ)) * hfib s a s'
  · simp only [Set.indicator_of_notMem, Set.mem_preimage, hB, not_false_eq_true,
      Fintype.sum_bool, mul_zero, add_zero]

/-- **Conditioning on σ(H_a0)**: the `f0123`-weighted average over `(S1, A1)` and the
noise. -/
theorem condExp_H0_of_fibre (F : ΩW → ℝ) (G : Bool → Bool → ℝ)
    (hfib : ∀ s a, ∑ s' : Bool, ∑ a' : Bool, f0123W s a s' a'
          * (F (((s, a), (s', a')), true) + F (((s, a), (s', a')), false))
      = 2 * (∑ s' : Bool, ∑ a' : Bool, f0123W s a s' a') * G s a) :
    PW[F | sH0W] =ᵐ[PW] fun ω => G (S0W ω) (A0W ω) := by
  have hGm : Measurable[sH0W] (fun ω : ΩW => G (S0W ω) (A0W ω)) :=
    (Measurable.of_discrete (f := fun x : Bool × Bool => G x.1 x.2)).comp G0_meas
  refine (ae_eq_condExp_of_forall_setIntegral_eq sH0W_le Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete, integral_atom, integral_atom]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ => ?_
  have h := hfib s a
  simp only [Fintype.sum_bool] at h
  by_cases hB : (s, a) ∈ B
  · simp only [Set.indicator_of_mem, Set.mem_preimage, hB, S0W_mk, A0W_mk, Fintype.sum_bool]
    linear_combination (-(1 / 32 : ℝ)) * h
  · simp only [Set.indicator_of_notMem, Set.mem_preimage, hB, not_false_eq_true,
      Fintype.sum_bool, mul_zero, add_zero]

/-- **Conditioning on σ(S0)**: the `f0123`-weighted average over `(A0, S1, A1)` and the
noise. -/
theorem condExp_S0_of_fibre (F : ΩW → ℝ) (G : Bool → ℝ)
    (hfib : ∀ s, ∑ a : Bool, ∑ s' : Bool, ∑ a' : Bool, f0123W s a s' a'
          * (F (((s, a), (s', a')), true) + F (((s, a), (s', a')), false))
      = 2 * (∑ a : Bool, ∑ s' : Bool, ∑ a' : Bool, f0123W s a s' a') * G s) :
    PW[F | sS0W] =ᵐ[PW] fun ω => G (S0W ω) := by
  have hGm : Measurable[sS0W] (fun ω : ΩW => G (S0W ω)) :=
    (Measurable.of_discrete (f := G)).comp S0W_meas_sS0
  refine (ae_eq_condExp_of_forall_setIntegral_eq sS0W_le Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨u, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete, integral_atom, integral_atom]
  refine Finset.sum_congr rfl fun s _ => ?_
  have h := hfib s
  simp only [Fintype.sum_bool] at h
  by_cases hs : s ∈ u
  · simp only [Set.indicator_of_mem, Set.mem_preimage, hs, S0W_mk, Fintype.sum_bool]
    linear_combination (-(1 / 32 : ℝ)) * h
  · simp only [Set.indicator_of_notMem, Set.mem_preimage, hs, S0W_mk, not_false_eq_true,
      Fintype.sum_bool, mul_zero, add_zero]

/-- The weights at the witness. -/
def W0W : ΩW → ℝ := W0 peW f0W f01W S0W A0W
def W1W : ΩW → ℝ := W1 pe1W f012W f0123W S0W A0W S1W A1W

@[simp] theorem W0W_mk (s a s' a' v : Bool) :
    W0W (((s, a), (s', a')), v) = peW a s * f0W s / f01W s a := rfl
@[simp] theorem W1W_mk (s a s' a' v : Bool) :
    W1W (((s, a), (s', a')), v) = peW a' s' * f012W s a s' / f0123W s a s' a' := rfl

/-- **The reward regression** `E[R | σ(H_a1)] = q1(H_a1)`. -/
theorem nuis_q1W : PW[RW | sH1W] =ᵐ[PW] fun ω => q1W (S0W ω) (A0W ω) (S1W ω) (A1W ω) :=
  condExp_H1_of_fibre RW q1W fun s a s' a' => by
    simp only [RW_mk, sgn_true, sgn_false, q1W]
    ring

/-- **The stage-1 value** `E[η_1 R | σ(H_s1)] = f012·g1 = v1`. -/
theorem nuis_v1W : PW[fun ω => W1 pe1W f012W f0123W S0W A0W S1W A1W ω * RW ω | sS1W]
    =ᵐ[PW] v1 f012W g1W S0W A0W S1W :=
  condExp_S1_of_fibre _ (fun s a s' => f012W s a s' * g1W s a s') fun s a s' => by
    cases s <;> cases a <;> cases s' <;>
      norm_num [W1, pe1W, f0123W, f012W, g1W, v1W, rW, ind]

/-- **The stage-0 regression** `E[v1 | σ(H_a0)] = q0(S0, A0)`. -/
theorem nuis_q0W : PW[v1 f012W g1W S0W A0W S1W | sH0W] =ᵐ[PW] fun ω => q0W (S0W ω) (A0W ω) :=
  condExp_H0_of_fibre _ q0W fun s a => by
    cases s <;> cases a <;> norm_num [v1, Fintype.sum_bool, g1W, f012W, f0123W, v1W, ind]

/-- **The initial value** `E[η_0 v1 | σ(S0)] = f0·g0 = v0`. -/
theorem nuis_v0W : PW[fun ω => W0 peW f0W f01W S0W A0W ω * v1 f012W g1W S0W A0W S1W ω | sS0W]
    =ᵐ[PW] v0 f0W g0W S0W :=
  condExp_S0_of_fibre _ (fun s => f0W s * g0W s) fun s => by
    cases s <;> norm_num [W0, v1, Fintype.sum_bool, g1W, f012W, f0123W, f01W, f0W, v1W, ind]

/-! ## §W6 Every field of `NMDP2Law`, at the witness -/

theorem law01W : PW.map (fun ω => (S0W ω, A0W ω))
    = (unif2.prod unif2).withDensity (fun p => ENNReal.ofReal (f01W p.1 p.2)) := by
  refine Measure.ext_of_singleton fun x => ?_
  obtain ⟨s, a⟩ := x
  rw [Measure.map_apply (Measurable.of_discrete) (measurableSet_singleton _),
    withDensity_apply _ (measurableSet_singleton _), lintegral_singleton, unif2_prod_singleton,
    ← ENNReal.ofReal_mul (f01W_nonneg s a),
    ← ENNReal.ofReal_toReal (measure_ne_top PW ((fun ω => (S0W ω, A0W ω)) ⁻¹' {(s, a)}))]
  congr 1
  rw [← measureReal_def, ← integral_indicator_one (MeasurableSet.of_discrete), integral_atom]
  simp only [Fintype.sum_bool, Set.indicator, Set.mem_preimage, Set.mem_singleton_iff,
    S0W_mk, A0W_mk, Pi.one_apply, Prod.mk.injEq]
  cases s <;> cases a <;> norm_num [f0123W, f01W]

theorem lawW : PW.map (fun ω => ((S0W ω, A0W ω), (S1W ω, A1W ω)))
    = ((unif2.prod unif2).prod (unif2.prod unif2)).withDensity
        (fun p => ENNReal.ofReal (f0123W p.1.1 p.1.2 p.2.1 p.2.2)) := by
  have hfun : (fun ω : ΩW => ((S0W ω, A0W ω), (S1W ω, A1W ω))) = Prod.fst := rfl
  rw [hfun, PW, Measure.map_fst_prod, measure_univ, one_smul]
  rfl

/-- **Kallus and Uehara's Assumption 1 at the witness**, as printed: the η-clause at
both stages with `C = 3`, written without dividing. -/
theorem ovlW : ∃ C : ℝ, (∀ s a, 0 ≤ peW a s * f0W s ∧ peW a s * f0W s ≤ C * f01W s a)
    ∧ (∀ s a s' a', 0 ≤ pe1W a' s a s' * f012W s a s'
        ∧ pe1W a' s a s' * f012W s a s' ≤ C * f0123W s a s' a') := by
  refine ⟨3, fun s a => ?_, fun s a s' a' => ?_⟩
  · cases s <;> cases a <;> norm_num [f0W, f01W]
  · cases s <;> cases a <;> cases s' <;> cases a' <;> norm_num [pe1W, f012W, f0123W]

/-- **The premise set of the prelude is inhabited.** Every field of `NMDP2Law` holds at
the 32-atom law. -/
theorem witness_nmdp2Law :
    NMDP2Law sS0W sH0W sS1W sH1W PW unif2 unif2 S0W A0W S1W A1W RW f0W f01W f012W f0123W
      peW pe1W q1W g1W q0W g0W where
  sS0_le := sS0W_le_sH0W
  sH0_le := sH0W_le_sS1W
  sS1_le := sS1W_le_sH1W
  sH1_le := sH1W_le
  S0_meas := S0W_meas_sS0
  A0_meas := A0W_meas_sH0
  S1_meas := S1W_meas_sS1
  A1_meas := A1W_meas_sH1
  f0_meas := Measurable.of_discrete
  f01_meas := Measurable.of_discrete
  f012_meas := Measurable.of_discrete
  f0123_meas := Measurable.of_discrete
  pe0_meas := Measurable.of_discrete
  pe1_meas := Measurable.of_discrete
  q1_meas := Measurable.of_discrete
  q0_meas := Measurable.of_discrete
  f01_nonneg := f01W_nonneg
  f0123_nonneg := f0123W_nonneg
  marg0 := f0W_marginal
  marg012 := f012W_marginal
  law01 := law01W
  law := lawW
  ovl := ovlW
  R_meas := Measurable.of_discrete.aestronglyMeasurable
  R_bdd := ⟨5, Filter.Eventually.of_forall fun ω => RW_bounds ω⟩
  nuis_q1 := nuis_q1W
  nuis_v1 := nuis_v1W
  nuis_q0 := nuis_q0W
  nuis_v0 := nuis_v0W

/-- **Kallus and Uehara's assumptions in their PRINTED form, at the witness.**
Assumption 1 (the η-clause at both stages, without dividing) with `C = 3`; Assumption 2
EVERYWHERE with `R_max = 5`; `π^e` is a policy (its density w.r.t. `μA` is nonnegative and
integrates to one in every state), and so are both behaviour policies. -/
theorem witness_kallus_uehara :
    (∃ C : ℝ, (∀ s a, 0 ≤ peW a s * f0W s ∧ peW a s * f0W s ≤ C * f01W s a)
      ∧ (∀ s a s' a', 0 ≤ pe1W a' s a s' * f012W s a s'
          ∧ pe1W a' s a s' * f012W s a s' ≤ C * f0123W s a s' a'))
      ∧ (∃ Rmax : ℝ, ∀ ω, 0 ≤ RW ω ∧ RW ω ≤ Rmax)
      ∧ (∀ s, ∫ a, peW a s ∂unif2 = 1) ∧ (∀ a s, 0 ≤ peW a s)
      ∧ (∀ s, ∫ a, f01W s a / f0W s ∂unif2 = 1)
      ∧ (∀ s a s', ∫ a', f0123W s a s' a' / f012W s a s' ∂unif2 = 1) := by
  refine ⟨ovlW, ⟨5, RW_bounds⟩, fun s => ?_, peW_nonneg, fun s => ?_, fun s a s' => ?_⟩
  · rw [integral_unif2]; cases s <;> norm_num
  · rw [integral_unif2]; cases s <;> norm_num [f01W, f0W]
  · rw [integral_unif2]
    cases s <;> cases a <;> cases s' <;> norm_num [f0123W, f012W]

/-! ## §W7 Non-degeneracy: the law is OUTSIDE the Markov model -/

/-- **The stage-1 behaviour policy, the transition and the reward read the past**:
`π^b_1(T | T, T, T) = 1/4` but `π^b_1(T | T, F, T) = 1/2`; `P(S1 = T | T, T) = 1/2` but
`P(S1 = T | T, F) = 1/4`; `r(T, T, T, T) = 4` but `r(F, T, T, T) = 3`. -/
theorem history_dependent :
    pb1W true true true true ≠ pb1W true false true true
      ∧ trW true true true ≠ trW true false true
      ∧ rW true true true true ≠ rW false true true true := by
  refine ⟨by norm_num, by norm_num, by norm_num [rW]⟩

/-- A function measurable for `σ(S1, A1)` takes one value on each `(S1, A1)` fibre. -/
theorem sSA1_const {f : ΩW → ℝ} (hf : StronglyMeasurable[sSA1W] f) {x y : ΩW}
    (hxy : x.1.2 = y.1.2) : f x = f y := by
  have hs : MeasurableSet[sSA1W] (f ⁻¹' {f x}) := hf.measurable (measurableSet_singleton _)
  obtain ⟨B, -, hB⟩ := hs
  have hxB : x ∈ (fun ω : ΩW => ω.1.2) ⁻¹' B := by rw [hB]; exact Set.mem_singleton _
  have hyB : y ∈ (fun ω : ΩW => ω.1.2) ⁻¹' B := by
    show y.1.2 ∈ B
    rw [← hxy]
    exact hxB
  rw [hB] at hyB
  exact (Set.mem_singleton_iff.1 hyB).symm

/-- The cumulative ratio `λ_1 = η_0 η_1` at the witness. -/
def lamW (ω : ΩW) : ℝ := W0W ω * W1W ω

/-- The MARKOV (marginal) ratio `μ_1 = E[λ_1 | S1, A1]` (Table 4, p. 36). -/
def muW : ΩW → ℝ := PW[lamW | sSA1W]

@[simp] theorem lamW_mk (s a s' a' v : Bool) :
    lamW (((s, a), (s', a')), v)
      = peW a s * f0W s / f01W s a * (peW a' s' * f012W s a s' / f0123W s a s' a') := rfl

theorem lamW_tttt : lamW (((true, true), (true, true)), true) = 9 := by
  norm_num [lamW, f0W, f01W, f012W, f0123W]

theorem lamW_tftt : lamW (((true, false), (true, true)), true) = 1 / 2 := by
  norm_num [lamW, f0W, f01W, f012W, f0123W]

/-- **The cumulative ratio is NOT the marginal ratio** (`λ_1 ≠ μ_1` almost surely fails):
two atoms with the same `(S1, A1)` carry `λ_1 = 9` and `λ_1 = 1/2`, while `μ_1` is a
function of `(S1, A1)`. This is where Kallus and Uehara's Theorems 1 and 3 differ. -/
theorem lambda_ne_mu : ¬ lamW =ᵐ[PW] muW := by
  intro h
  have hx := eq_at_atom h (((true, true), (true, true)), true)
  have hy := eq_at_atom h (((true, false), (true, true)), true)
  have hc : muW (((true, true), (true, true)), true) = muW (((true, false), (true, true)), true) :=
    sSA1_const stronglyMeasurable_condExp rfl
  rw [lamW_tttt] at hx
  rw [lamW_tftt] at hy
  rw [← hx, ← hy] at hc
  norm_num at hc

/-- **The reward is stochastic given the whole history**: `R − q1 = sgn V`. -/
theorem reward_stochastic :
    ¬ (fun ω => RW ω - q1W (S0W ω) (A0W ω) (S1W ω) (A1W ω)) =ᵐ[PW] 0 := by
  intro h
  have h1 := eq_at_atom h (((true, true), (true, true)), true)
  norm_num [q1W] at h1

/-- The policy value at the witness, the prelude's lowered IPW integral. -/
def θW : ℝ := target PW peW pe1W f0W f01W f012W f0123W S0W A0W S1W A1W RW

/-- **The policy value at the witness**: `θ = 23/8`. -/
theorem θW_eq : θW = 23 / 8 := by
  rw [θW, target, integral_atom]
  simp only [Fintype.sum_bool, RW_mk, S0W_mk, A0W_mk, S1W_mk, A1W_mk, sgn_true, sgn_false,
    pe1W]
  norm_num [f0123W, f012W, f01W, f0W, rW]

theorem targetW_ne_zero : θW ≠ 0 := by rw [θW_eq]; norm_num

@[simp] theorem v1_mk (s a s' a' v : Bool) :
    v1 f012W g1W S0W A0W S1W (((s, a), (s', a')), v) = v1W s a s' := by
  have := (f012W_pos s a s').ne'
  simp only [v1, g1W, S0W_mk, A0W_mk, S1W_mk]
  field_simp

@[simp] theorem v0_mk (s a s' a' v : Bool) :
    v0 f0W g0W S0W (((s, a), (s', a')), v) = g0W s := by
  simp [v0, f0W]

/-- The representer at the witness. -/
def hReprW : ΩW → ℝ := hRepr peW pe1W f0W f01W f012W f0123W q1W g1W q0W g0W S0W A0W S1W A1W RW

/-- **The candidate is not almost surely zero**: at the atom `((T, T), (T, T)), +` it is
`9·1 + 3·(15/4 − 7/2) + 103/32 − 23/8 = 323/32`. -/
theorem candidateW_not_ae_zero :
    ¬ candidateRaw peW pe1W f0W f01W f012W f0123W q1W g1W q0W g0W S0W A0W S1W A1W RW θW
      =ᵐ[PW] 0 := by
  intro h
  have h1 := eq_at_atom h (((true, true), (true, true)), true)
  simp only [candidateRaw, hRepr, θW_eq, v1_mk, v0_mk, Pi.zero_apply] at h1
  norm_num [W0, W1, pe1W, q1W, rW, v1W, f0W, f01W, f012W, f0123W] at h1

/-- **The bundled non-vacuity statement.** The 32-atom law satisfies every field of
`NMDP2Law`; Kallus and Uehara's Assumptions 1 and 2 hold in their printed form (with
`π^e` and both behaviour policies policies); the stage-1 behaviour policy, the
transition and the reward read the past, so the law is OUTSIDE the Markov model; the
cumulative ratio is not the marginal ratio; the reward is stochastic given the whole
history; the estimand is not zero and the candidate is not a.s. zero. -/
theorem hypotheses_satisfiable :
    NMDP2Law sS0W sH0W sS1W sH1W PW unif2 unif2 S0W A0W S1W A1W RW f0W f01W f012W f0123W
        peW pe1W q1W g1W q0W g0W
      ∧ ((∃ C : ℝ, (∀ s a, 0 ≤ peW a s * f0W s ∧ peW a s * f0W s ≤ C * f01W s a)
          ∧ (∀ s a s' a', 0 ≤ pe1W a' s a s' * f012W s a s'
              ∧ pe1W a' s a s' * f012W s a s' ≤ C * f0123W s a s' a'))
          ∧ (∃ Rmax : ℝ, ∀ ω, 0 ≤ RW ω ∧ RW ω ≤ Rmax)
          ∧ (∀ s, ∫ a, peW a s ∂unif2 = 1) ∧ (∀ a s, 0 ≤ peW a s)
          ∧ (∀ s, ∫ a, f01W s a / f0W s ∂unif2 = 1)
          ∧ (∀ s a s', ∫ a', f0123W s a s' a' / f012W s a s' ∂unif2 = 1))
      ∧ (pb1W true true true true ≠ pb1W true false true true
          ∧ trW true true true ≠ trW true false true
          ∧ rW true true true true ≠ rW false true true true)
      ∧ ¬ lamW =ᵐ[PW] muW
      ∧ ¬ (fun ω => RW ω - q1W (S0W ω) (A0W ω) (S1W ω) (A1W ω)) =ᵐ[PW] 0
      ∧ θW ≠ 0
      ∧ ¬ candidateRaw peW pe1W f0W f01W f012W f0123W q1W g1W q0W g0W S0W A0W S1W A1W RW θW
          =ᵐ[PW] 0 :=
  ⟨witness_nmdp2Law, witness_kallus_uehara, history_dependent, lambda_ne_mu,
    reward_stochastic, targetW_ne_zero, candidateW_not_ae_zero⟩

/-! ## §M The audit mutants fail at the witness -/

/-- **A generic refutation** (as in `PolicyValueWitness.lean`). If a mutant `φ` differs
from the representer `K` by `g + k` with `g ∈ L²`, `E[g] = c` and `g` NOT a.s. equal to
`c`, then `φ` does not represent `K` on mean-zero scores. -/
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

/-- The stage-1 residual `R − q1` and the stage-0 residual `v1 − q0`. -/
def r1W (ω : ΩW) : ℝ := RW ω - q1W (S0W ω) (A0W ω) (S1W ω) (A1W ω)
def r0W (ω : ΩW) : ℝ := v1 f012W g1W S0W A0W S1W ω - q0W (S0W ω) (A0W ω)
def v0W (ω : ΩW) : ℝ := v0 f0W g0W S0W ω

@[simp] theorem r1W_mk (s a s' a' v : Bool) : r1W (((s, a), (s', a')), v) = sgn v := by
  simp only [r1W, RW_mk, S0W_mk, A0W_mk, S1W_mk, A1W_mk, q1W]
  ring

@[simp] theorem r0W_mk (s a s' a' v : Bool) :
    r0W (((s, a), (s', a')), v) = v1W s a s' - q0W s a := by
  simp [r0W]

@[simp] theorem v0W_mk (s a s' a' v : Bool) : v0W (((s, a), (s', a')), v) = g0W s := by
  simp [v0W]

theorem hReprW_eq (ω : ΩW) : hReprW ω = lamW ω * r1W ω + W0W ω * r0W ω + v0W ω := by
  simp only [hReprW, hRepr, lamW, r1W, r0W, v0W, W0W, W1W]

/-- Mutant 1, **the stage-1 residual dropped**: `η_0 (v1 − q0) + v0 − θ`. -/
def droppedStage1W (ω : ΩW) : ℝ := W0W ω * r0W ω + v0W ω - θW

/-- Mutant 2, **the stage-0 residual dropped**: `λ_1 (R − q1) + v0 − θ`. -/
def droppedStage0W (ω : ΩW) : ℝ := lamW ω * r1W ω + v0W ω - θW

/-- Mutant 3, **`η_1` alone** for `λ_1` (the wrong action ratio). -/
def eta1AloneW (ω : ΩW) : ℝ := W1W ω * r1W ω + W0W ω * r0W ω + v0W ω - θW

/-- Mutant 4, **the Markov ratio** `μ_1 = E[λ_1 | S1, A1]` for `λ_1` (Theorem 3's
weight, at a law outside the Markov model). -/
def markovRatioW (ω : ΩW) : ℝ := muW ω * r1W ω + W0W ω * r0W ω + v0W ω - θW

/-- Mutant 5, **no centring**. -/
def noCentringW (ω : ΩW) : ℝ := lamW ω * r1W ω + W0W ω * r0W ω + v0W ω

/-- Mutant 6, **double centring**. -/
def doubleCentringW (ω : ΩW) : ℝ := lamW ω * r1W ω + W0W ω * r0W ω + v0W ω - 2 * θW

/-- Mutant 7, **the known-initial-law form** (`v0 − θ` dropped). -/
def knownInitialLawW (ω : ΩW) : ℝ := lamW ω * r1W ω + W0W ω * r0W ω

/-- Mutant 8, **IPW only**: `λ_1 R − θ`. -/
def ipwOnlyW (ω : ΩW) : ℝ := lamW ω * RW ω - θW

theorem lamr1_mean : ∫ ω, lamW ω * r1W ω ∂PW = 0 := by
  rw [integral_atom]
  simp only [Fintype.sum_bool, r1W_mk, sgn_true, sgn_false, lamW_mk]
  ring

theorem lamr1_not_zero : ¬ (fun ω => lamW ω * r1W ω) =ᵐ[PW] fun _ => 0 := by
  refine not_ae_eq_const_of_atom (((true, true), (true, true)), true) ?_
  rw [r1W_mk, lamW_tttt]; norm_num

theorem W0r0_mean : ∫ ω, W0W ω * r0W ω ∂PW = 0 := by
  rw [integral_atom]
  simp only [Fintype.sum_bool, W0W_mk, r0W_mk]
  norm_num [f0123W, f01W, f0W, v1W]

theorem W0r0_not_zero : ¬ (fun ω => W0W ω * r0W ω) =ᵐ[PW] fun _ => 0 := by
  refine not_ae_eq_const_of_atom (((true, true), (true, true)), true) ?_
  rw [W0W_mk, r0W_mk]; norm_num [f0W, f01W, v1W]

/-- Mutant 1 **fails representation**: `K − φ = λ_1 (R − q1) + θ`. -/
theorem dropped_stage1_residual_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, droppedStage1W ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW := by
  refine mutant_fails (P := PW) (g := fun ω => lamW ω * r1W ω) (c := 0) (k := θW)
    MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete lamr1_mean ?_ lamr1_not_zero
  intro ω; rw [hReprW_eq]; simp only [droppedStage1W]; ring

/-- Mutant 2 **fails representation**: `K − φ = η_0 (v1 − q0) + θ`. -/
theorem dropped_stage0_residual_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, droppedStage0W ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW := by
  refine mutant_fails (P := PW) (g := fun ω => W0W ω * r0W ω) (c := 0) (k := θW)
    MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete W0r0_mean ?_ W0r0_not_zero
  intro ω; rw [hReprW_eq]; simp only [droppedStage0W]; ring

/-- Mutant 3 **fails representation**: `K − φ = (λ_1 − η_1)(R − q1)`, which is `6` at
`((T, T), (T, T)), +`. -/
theorem eta1_alone_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, eta1AloneW ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW := by
  refine mutant_fails (P := PW) (g := fun ω => (lamW ω - W1W ω) * r1W ω) (c := 0) (k := θW)
    MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete ?_ ?_ ?_
  · rw [integral_atom]
    simp only [Fintype.sum_bool, r1W_mk, sgn_true, sgn_false, lamW_mk, W1W_mk]
    ring
  · intro ω; rw [hReprW_eq]; simp only [eta1AloneW]; ring
  · refine not_ae_eq_const_of_atom (((true, true), (true, true)), true) ?_
    rw [r1W_mk, lamW_tttt, W1W_mk]; norm_num [f012W, f0123W]

/-- `μ_1` takes one value on the two noise atoms of each history. -/
theorem muW_noise (s a s' a' : Bool) :
    muW (((s, a), (s', a')), false) = muW (((s, a), (s', a')), true) :=
  sSA1_const stronglyMeasurable_condExp rfl

/-- Mutant 4 **fails representation**: `K − φ = (λ_1 − μ_1)(R − q1)`, mean zero, and not
a.s. zero because `λ_1` is not a.s. `μ_1` (`lambda_ne_mu`). -/
theorem markov_ratio_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, markovRatioW ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW := by
  refine mutant_fails (P := PW) (g := fun ω => (lamW ω - muW ω) * r1W ω) (c := 0) (k := θW)
    MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete ?_ ?_ ?_
  · rw [integral_atom]
    simp only [Fintype.sum_bool, r1W_mk, sgn_true, sgn_false, muW_noise, lamW_mk]
    ring
  · intro ω; rw [hReprW_eq]; simp only [markovRatioW]; ring
  · intro h
    apply lambda_ne_mu
    refine Filter.Eventually.of_forall fun x => ?_
    obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, v⟩ := x
    have hx := eq_at_atom h (((s, a), (s', a')), true)
    have hm := muW_noise s a s' a'
    simp only [r1W_mk, sgn_true, mul_one, sub_eq_zero] at hx
    cases v
    · rw [hm]
      have hl : lamW (((s, a), (s', a')), false) = lamW (((s, a), (s', a')), true) := rfl
      rw [hl]
      exact hx
    · exact hx

/-- **Mutant 5 (no centring) is not mean zero**: its mean is `θ = 23/8`. -/
theorem no_centring_fails : ∫ ω, noCentringW ω ∂PW ≠ 0 := by
  have e : ∫ ω, noCentringW ω ∂PW = θW := by
    have := (witness_nmdp2Law.hRepr_integral)
    rw [← θW] at this
    rw [← this]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ω => (hReprW_eq ω).symm)
  rw [e, θW_eq]; norm_num

/-- **Mutant 6 (double centring) is not mean zero**: its mean is `−θ`. -/
theorem double_centring_fails : ∫ ω, doubleCentringW ω ∂PW ≠ 0 := by
  have e : ∫ ω, doubleCentringW ω ∂PW = ∫ ω, noCentringW ω ∂PW - 2 * θW := by
    show ∫ ω, (noCentringW ω - 2 * θW) ∂PW = _
    rw [integral_sub Integrable.of_finite (integrable_const _), integral_const]
    simp
  have e2 : ∫ ω, noCentringW ω ∂PW = θW := by
    have := (witness_nmdp2Law.hRepr_integral)
    rw [← θW] at this
    rw [← this]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ω => (hReprW_eq ω).symm)
  rw [e, e2, θW_eq]; norm_num

/-- Mutant 7 **fails representation**: `K − φ = v0`, whose mean is `θ` and which is not
a.s. `θ` (`103/32 ≠ 23/8` at `S0 = T`): with an UNKNOWN initial law the initial value is
part of the influence function. -/
theorem known_initial_law_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, knownInitialLawW ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW := by
  refine mutant_fails (P := PW) (g := v0W) (c := θW) (k := 0)
    MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete ?_ ?_ ?_
  · rw [θW_eq, integral_atom]
    simp only [Fintype.sum_bool, v0W_mk]
    norm_num [f0123W]
  · intro ω; rw [hReprW_eq]; simp only [knownInitialLawW]; ring
  · refine not_ae_eq_const_of_atom (((true, true), (true, true)), true) ?_
    rw [v0W_mk, θW_eq]; norm_num

/-- Mutant 8 **fails representation**: `K − φ = −λ_1 q1 + η_0 (v1 − q0) + v0 + θ`, and the
non-constant part (mean zero) is `−1025/32` at `((T, T), (T, T)), +`. -/
theorem ipw_only_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, ipwOnlyW ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW := by
  refine mutant_fails (P := PW)
    (g := fun ω => -(lamW ω * q1W (S0W ω) (A0W ω) (S1W ω) (A1W ω)) + W0W ω * r0W ω + v0W ω)
    (c := 0) (k := θW) MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete ?_ ?_ ?_
  · rw [integral_atom]
    simp only [Fintype.sum_bool, W0W_mk, W1W_mk, r0W_mk, v0W_mk, lamW, S0W_mk, A0W_mk,
      S1W_mk, A1W_mk]
    norm_num [f0123W, f012W, f01W, f0W, v1W, q1W, rW, pe1W]
  · intro ω
    rw [hReprW_eq]
    simp only [ipwOnlyW, r1W]
    ring
  · refine not_ae_eq_const_of_atom (((true, true), (true, true)), true) ?_
    simp only [r0W_mk, v0W_mk, lamW_tttt, W0W_mk, S0W_mk, A0W_mk, S1W_mk, A1W_mk]
    norm_num [q1W, rW, f0W, f01W, v1W]

/-- **The true candidate passes both checks** at the witness (from the prelude). -/
theorem candidateW_passes :
    ∫ ω, candidateRaw peW pe1W f0W f01W f012W f0123W q1W g1W q0W g0W S0W A0W S1W A1W RW θW ω
        ∂PW = 0
      ∧ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
        ∫ ω, candidateRaw peW pe1W f0W f01W f012W f0123W q1W g1W q0W g0W S0W A0W S1W A1W
            RW θW ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW :=
  ⟨witness_nmdp2Law.candidate_memLp_and_mean_zero.2, witness_nmdp2Law.representation θW⟩

/-- **The audit mutations, bundled.** (1) the stage-1 residual dropped, (2) the stage-0
residual dropped, (3) `η_1` alone, (4) the Markov ratio `μ_1`, (7) the known-initial-law
form, (8) IPW only: fail representation; (5) no centring, (6) double centring: not mean
zero. -/
theorem audit_mutations_fail :
    (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, droppedStage1W ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW)
    ∧ (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, droppedStage0W ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW)
    ∧ (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, eta1AloneW ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW)
    ∧ (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, markovRatioW ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW)
    ∧ ∫ ω, noCentringW ω ∂PW ≠ 0
    ∧ ∫ ω, doubleCentringW ω ∂PW ≠ 0
    ∧ (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, knownInitialLawW ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW)
    ∧ (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, ipwOnlyW ω * s ω ∂PW = ∫ ω, hReprW ω * s ω ∂PW) :=
  ⟨dropped_stage1_residual_fails, dropped_stage0_residual_fails, eta1_alone_fails,
    markov_ratio_fails, no_centring_fails, double_centring_fails, known_initial_law_fails,
    ipw_only_fails⟩

end

#print axioms witness_nmdp2Law
#print axioms witness_kallus_uehara
#print axioms hypotheses_satisfiable
#print axioms audit_mutations_fail

end AutoEIF.NMDP2ValueWitness
