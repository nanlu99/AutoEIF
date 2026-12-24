import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.PiSystem
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity
import Mathlib.MeasureTheory.Integral.Lebesgue.DominatedConvergence
import Mathlib.MeasureTheory.Function.LpSeminorm.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# The two-stage policy value in the MARKOV model M2, as AutoEIF compiles it

Source: N. Kallus and M. Uehara, *Double Reinforcement Learning for Efficient Off-Policy
Evaluation in Markov Decision Processes*, JMLR 21(167), 2020: model M2 (p. 3), Theorems 1 and 3
(pp. 9–10), Assumptions 1 and 2 (p. 5), Table 4 (p. 36: `μ_t = E[λ_t | s_t, a_t]`), the M2
tangent space (p. 44).

Self-contained prelude, assembled by text operations only:

1. the non-Markov two-stage prelude `NMDP2Value.lean` VERBATIM (namespace `AutoEIF.NMDP2Value`): the law
   `NMDP2Law` of the non-Markov model M1 in density form, the compiled representer
   `hRepr = λ₁(R − q1) + η₀(v1 − q0) + v0` with the FULL-HISTORY density ratios
   `η₀ = W0`, `η₁ = W1` and full-history regressions `q1, g1, q0, g0`, the target and
   `derivCLM`;
2. the Markov-tangent library (namespace `AutoEIF.MarkovTangent`: conditional-expectation tools,
   Markov clauses, block submodules, the time-varying MDP, the QMD complement, attainability) and its `T = 1`
   instance data (`AutoEIF.MarkovTangent.MDP2Value`: `σS2`, `σA2`, `TM2`), VERBATIM;
3. the Markov bridge (`AutoEIF.MarkovTangent.MDP2Value`, section `F02Bridge`): `MDP2DensityLaw` = `NMDP2Law`
   at the natural filtration with the Markov evaluation policy PLUS the M2 clauses (Markov
   stage-1 behaviour policy, Markov emission); the projected candidate
   `φ3 = μ₁(R − q1) + η₀(v1 − q0) + v0 − θ`, `μ₁ = E[λ₁ | σ(S1) ⊔ σ(A1)]` (a Mathlib
   conditional expectation), and the proofs that it is the efficient influence function of
   the compiled derivative on `T_M2` and on its closure (via the QMD tangent connection).

Scope (docs/trust-model.md): `hRepr` is the compiled derivative's representer;
nothing here re-proves the Gâteaux step.
-/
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
# Kallus–Uehara M2: tangent-space geometry and the Markov projection step (the two- and three-stage Markov projections)

Library of the tangent-space geometry and the Markov projection step; it is inlined into the
two- and three-stage Markov policy-value certificates. Not a route, not a certificate.

Source: N. Kallus and M. Uehara, *Double Reinforcement Learning for Efficient Off-Policy
Evaluation in Markov Decision Processes*, JMLR 21(167), 2020: model M2 (p. 3), Theorems 1 and 3
(pp. 9–10), Assumptions 1 and 2 (p. 5), Table 4 (p. 36), the M2 tangent space (p. 44), the proof
of Theorem 4 (p. 46).

* §1 conditional-expectation tools.
* §2 `MarkovClause P G H V` — `P(B | H) = P(B | G)` a.s. for every event `B` of the new variable
  (the conditional-expectation form of each M2 clause; no `StandardBorelSpace`), and its
  consequences `condExp_sup_eq_of_markov` (ci_drop), `condExp_eq_of_markov`,
  `condExp_eq_of_markov₂` (two consecutive clauses compose).
* §3 the block submodules `Blk P G V = B(v | pa) ⊆ L²₀(P)`.
* §4 the time-varying MDP at any horizon (`MarkovMDP`): the blocks of `T_M2`, their pairwise
  orthogonality (`orth_*`), `ci_drop`, and THE projection step `stage_resid_perp`, derived.
* §5 the policy value (`MDPValueLaw`): `cand3_mem` (φ3 ∈ T_M2), `resid_mem_orth`
  (φ1 − φ3 ∈ T_M2ᗮ), `isEIF`, `var_le`, `pythagoras`, `gap_formula` (corrected Theorem 4),
  `μ_bdd` (Assumption 1's μ-clause, derived), `psi_eq_target`, `q_hist`/`v_hist` (bridges to the
  full-history bindings).
* §6 random-variable helpers for the instances.

Scope (docs/trust-model.md): `hRepr` is the compiled derivative's representer; nothing
re-proves the Gâteaux step. No structure field mentions a candidate, an influence function, an
efficiency claim, or a tangent-space membership of a candidate.
-/

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal NNReal InnerProductSpace

namespace AutoEIF.MarkovTangent

/-! ## §1 Conditional-expectation tools -/

section CondExpTools

-- Every sub-σ-algebra is declared BEFORE the ambient `m₀`, so `m₀` is the last local
-- `MeasurableSpace` and instance search never picks a sub-σ-algebra.
variable {Ω : Type*} {m G H V G₁ H₁ V₁ H₂ V₂ K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- The real indicator `1_s`. -/
noncomputable def ind (s : Set Ω) : Ω → ℝ := s.indicator fun _ => (1 : ℝ)

theorem ind_abs_le (s : Set Ω) (ω : Ω) : |ind s ω| ≤ 1 := by
  unfold ind
  by_cases h : ω ∈ s <;> simp [h]

theorem ind_sm {s : Set Ω} (hs : MeasurableSet[m] s) : StronglyMeasurable[m] (ind s) :=
  stronglyMeasurable_const.indicator hs

theorem ind_integrable [IsFiniteMeasure P] {s : Set Ω} (hs : MeasurableSet[m₀] s) :
    Integrable (ind s) P :=
  (integrable_const (1 : ℝ)).indicator hs

theorem ind_ae_bdd (s : Set Ω) : ∀ᵐ ω ∂P, |ind s ω| ≤ 1 :=
  Filter.Eventually.of_forall (ind_abs_le s)

theorem condExp_ind_abs_le (s : Set Ω) : ∀ᵐ ω ∂P, |(P[ind s | m]) ω| ≤ 1 := by
  have h := ae_bdd_condExp_of_ae_bdd (m := m) (μ := P) (R := (1 : ℝ≥0)) (f := ind s)
    (Filter.Eventually.of_forall fun ω => by simpa using ind_abs_le s ω)
  simpa using h

/-- A bounded factor times an `L²` factor is `L²`. -/
theorem memLp2_mul_of_bounded {W U : Ω → ℝ} {c : ℝ}
    (hWm : AEStronglyMeasurable W P) (hb : ∀ᵐ ω ∂P, |W ω| ≤ c)
    (hU : MemLp U 2 P) : MemLp (fun ω => W ω * U ω) 2 P := by
  refine MemLp.mono (hU.const_mul c) (hWm.mul hU.aestronglyMeasurable) ?_
  filter_upwards [hb] with ω hω
  have h1 : ‖W ω * U ω‖ = |W ω| * |U ω| := by simp [Real.norm_eq_abs]
  have h2 : ‖c * U ω‖ = |c| * |U ω| := by simp [Real.norm_eq_abs]
  rw [h1, h2]
  exact mul_le_mul_of_nonneg_right (le_trans hω (le_abs_self c)) (abs_nonneg _)

/-- A bounded measurable function is `L²` (on a finite measure space). -/
theorem memLp2_of_bounded [IsFiniteMeasure P] {W : Ω → ℝ} {c : ℝ}
    (hWm : AEStronglyMeasurable W P) (hb : ∀ᵐ ω ∂P, |W ω| ≤ c) : MemLp W 2 P :=
  MemLp.of_bound hWm c (hb.mono fun ω h => by rwa [Real.norm_eq_abs])

/-- **Conditioning inside an integral, `m`-measurable integrable factor.**
`∫ X·Y = ∫ X·E[Y | m]` for `X` `m`-measurable and integrable, `Y` bounded. -/
theorem integral_mul_condExp_right [IsFiniteMeasure P] (hm : m ≤ m₀)
    {X Y : Ω → ℝ} {c : ℝ} (hX : StronglyMeasurable[m] X) (hXi : Integrable X P)
    (hYm : AEStronglyMeasurable Y P) (hYb : ∀ᵐ ω ∂P, |Y ω| ≤ c) :
    ∫ ω, X ω * Y ω ∂P = ∫ ω, X ω * (P[Y | m]) ω ∂P := by
  have hYb' : ∀ᵐ ω ∂P, ‖Y ω‖ ≤ c := hYb.mono fun ω h => by rwa [Real.norm_eq_abs]
  have hYi : Integrable Y P := Integrable.of_bound hYm c hYb'
  have hXY : Integrable (X * Y) P := hXi.mul_bdd hYm hYb'
  have h1 : ∫ ω, (P[X * Y | m]) ω ∂P = ∫ ω, (X * Y) ω ∂P := integral_condExp hm
  have h2 : P[X * Y | m] =ᵐ[P] X * P[Y | m] :=
    condExp_mul_of_stronglyMeasurable_left hX hXY hYi
  calc ∫ ω, X ω * Y ω ∂P = ∫ ω, (X * Y) ω ∂P := rfl
    _ = ∫ ω, (P[X * Y | m]) ω ∂P := h1.symm
    _ = ∫ ω, (X * P[Y | m]) ω ∂P := integral_congr_ae h2
    _ = ∫ ω, X ω * (P[Y | m]) ω ∂P := rfl

/-- **Conditioning inside an integral, bounded `m`-measurable factor.**
`∫ Z·f = ∫ Z·E[f | m]` for `Z` `m`-measurable and bounded, `f` integrable. -/
theorem integral_bdd_mul_condExp [IsFiniteMeasure P] (hm : m ≤ m₀)
    {Z f : Ω → ℝ} {c : ℝ} (hZ : StronglyMeasurable[m] Z) (hZb : ∀ᵐ ω ∂P, |Z ω| ≤ c)
    (hf : Integrable f P) :
    ∫ ω, Z ω * f ω ∂P = ∫ ω, Z ω * (P[f | m]) ω ∂P := by
  have hZb' : ∀ᵐ ω ∂P, ‖Z ω‖ ≤ c := hZb.mono fun ω h => by rwa [Real.norm_eq_abs]
  have h1 : ∫ ω, (P[Z * f | m]) ω ∂P = ∫ ω, (Z * f) ω ∂P := integral_condExp hm
  have h2 : P[Z * f | m] =ᵐ[P] Z * P[f | m] :=
    condExp_stronglyMeasurable_mul_of_bound hm hZ hf c hZb'
  calc ∫ ω, Z ω * f ω ∂P = ∫ ω, (Z * f) ω ∂P := rfl
    _ = ∫ ω, (P[Z * f | m]) ω ∂P := h1.symm
    _ = ∫ ω, (Z * P[f | m]) ω ∂P := integral_congr_ae h2
    _ = ∫ ω, Z ω * (P[f | m]) ω ∂P := rfl

/-- **Orthogonality by conditioning.** If `X` is `m`-measurable and `Y` is centred given
`m`, then `∫ X·Y = 0` (both in `L²`). -/
theorem integral_mul_eq_zero_of_condExp [IsFiniteMeasure P] (hm : m ≤ m₀)
    {X Y : Ω → ℝ} (hX : StronglyMeasurable[m] X) (hX2 : MemLp X 2 P) (hY2 : MemLp Y 2 P)
    (hYc : P[Y | m] =ᵐ[P] 0) : ∫ ω, X ω * Y ω ∂P = 0 := by
  have hXY : Integrable (X * Y) P := hX2.integrable_mul hY2
  have hYi : Integrable Y P := hY2.integrable (by norm_num)
  have h1 : ∫ ω, (P[X * Y | m]) ω ∂P = ∫ ω, (X * Y) ω ∂P := integral_condExp hm
  have h2 : P[X * Y | m] =ᵐ[P] X * P[Y | m] :=
    condExp_mul_of_stronglyMeasurable_left hX hXY hYi
  have h3 : X * P[Y | m] =ᵐ[P] (0 : Ω → ℝ) := by
    filter_upwards [hYc] with ω hω
    simp [hω]
  calc ∫ ω, X ω * Y ω ∂P = ∫ ω, (X * Y) ω ∂P := rfl
    _ = ∫ ω, (P[X * Y | m]) ω ∂P := h1.symm
    _ = ∫ ω, (0 : Ω → ℝ) ω ∂P := integral_congr_ae (h2.trans h3)
    _ = 0 := by simp

/-- The same, with the factors in the other order. -/
theorem integral_mul_eq_zero_of_condExp' [IsFiniteMeasure P] (hm : m ≤ m₀)
    {X Y : Ω → ℝ} (hX : StronglyMeasurable[m] X) (hX2 : MemLp X 2 P) (hY2 : MemLp Y 2 P)
    (hYc : P[Y | m] =ᵐ[P] 0) : ∫ ω, Y ω * X ω ∂P = 0 := by
  have h := integral_mul_eq_zero_of_condExp hm hX hX2 hY2 hYc
  simpa [mul_comm] using h

theorem indicator_inter_eq (a b : Set Ω) (g : Ω → ℝ) :
    (a ∩ b).indicator g = fun x => ind a x * (ind b x * g x) := by
  funext x
  by_cases ha : x ∈ a <;> by_cases hb : x ∈ b <;> simp [ind, ha, hb]

theorem setIntegral_eq_integral_mul_ind {c : Set Ω} (hc : MeasurableSet[m₀] c) (g : Ω → ℝ) :
    ∫ x in c, g x ∂P = ∫ x, g x * ind c x ∂P := by
  rw [← integral_indicator hc]
  congr 1
  funext x
  by_cases h : x ∈ c <;> simp [ind, h]

end CondExpTools

/-! ## §2 The Markov clause and its consequences

`MarkovClause P G H V` is the conditional-expectation form of the statement "the conditional law
of the variable generating `V`, given the history `H`, equals its conditional law given the
present `G`": for every event `B` of the variable, `P(B | H) = P(B | G)` almost surely. This is
how JMLR p. 3 phrases each restriction of M2 (`P(s_t | H_{a_{t-1}}) = P(s_t | s_{t-1}, a_{t-1})`,
`P(r_t | H_{a_t}) = P(r_t | s_t, a_t)`, `π_t(a_t | H_{s_t}) = π_t(a_t | s_t)`). No
`StandardBorelSpace` is needed. -/

section Markov

variable {Ω : Type*} {m G H V G₁ H₁ V₁ H₂ V₂ K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- **The Markov clause** (conditional-expectation form of a conditional independence):
`P(B | H) = P(B | G)` a.s. for every event `B` of `V`. -/
def MarkovClause (P : Measure[m₀] Ω) (G H V : MeasurableSpace Ω) : Prop :=
  ∀ s, MeasurableSet[V] s → P[ind s | H] =ᵐ[P] P[ind s | G]

/-- A clause whose history is its present is trivially true. -/
theorem markovClause_of_eq (h : H = G) : MarkovClause P G H V := by
  intro s _
  subst h
  exact Filter.EventuallyEq.rfl

/-- **`ci_drop`: the present screens off the past (dual form).** Under the Markov clause, a
conditional expectation of a HISTORY-measurable integrable variable given (present, new
variable) drops the new variable: `E[f | G ⊔ V] = E[f | G]`.

Proof: the two sides have equal integrals over every rectangle `a ∩ b` (`a ∈ G`, `b ∈ V`) by
conditioning on `H` and on `G` and using the clause; rectangles form a π-system generating
`G ⊔ V`, and the set functions are countably additive. -/
theorem condExp_sup_eq_of_markov [IsProbabilityMeasure P]
    (hGH : G ≤ H) (hH : H ≤ m₀) (hV : V ≤ m₀) (hcl : MarkovClause P G H V)
    {f : Ω → ℝ} (hf : StronglyMeasurable[H] f) (hfi : Integrable f P) :
    P[f | G ⊔ V] =ᵐ[P] P[f | G] := by
  have hG : G ≤ m₀ := hGH.trans hH
  have hGV : G ⊔ V ≤ m₀ := sup_le hG hV
  have hgm : StronglyMeasurable[G ⊔ V] (P[f | G]) := stronglyMeasurable_condExp.mono le_sup_left
  refine (ae_eq_condExp_of_forall_setIntegral_eq hGV hfi
    (fun s _ _ => integrable_condExp.integrableOn) (fun s hs _ => ?_)
    hgm.aestronglyMeasurable).symm
  let S : Set (Set Ω) := {r | ∃ a b, MeasurableSet[G] a ∧ MeasurableSet[V] b ∧ r = a ∩ b}
  have hpi : IsPiSystem S := by
    rintro _ ⟨a1, b1, ha1, hb1, rfl⟩ _ ⟨a2, b2, ha2, hb2, rfl⟩ _
    exact ⟨a1 ∩ a2, b1 ∩ b2, ha1.inter ha2, hb1.inter hb2,
      Set.inter_inter_inter_comm a1 b1 a2 b2⟩
  have hgen : G ⊔ V = MeasurableSpace.generateFrom S := by
    apply le_antisymm
    · refine sup_le (fun a ha => ?_) (fun b hb => ?_)
      · exact MeasurableSpace.measurableSet_generateFrom
          ⟨a, Set.univ, ha, MeasurableSet.univ, (Set.inter_univ a).symm⟩
      · exact MeasurableSpace.measurableSet_generateFrom
          ⟨Set.univ, b, MeasurableSet.univ, hb, (Set.univ_inter b).symm⟩
    · refine MeasurableSpace.generateFrom_le ?_
      rintro _ ⟨a, b, ha, hb, rfl⟩
      exact MeasurableSet.inter ((le_sup_left : G ≤ G ⊔ V) a ha)
        ((le_sup_right : V ≤ G ⊔ V) b hb)
  revert hs
  suffices key : ∀ t, MeasurableSet[G ⊔ V] t → ∫ x in t, (P[f | G]) x ∂P = ∫ x in t, f x ∂P by
    intro hs; exact key s hs
  intro s hs
  induction s, hs using MeasurableSpace.induction_on_inter hgen hpi with
  | empty => simp
  | basic t ht =>
    have ht' : ∃ a b, MeasurableSet[G] a ∧ MeasurableSet[V] b ∧ t = a ∩ b := ht
    obtain ⟨a, b, ha, hb, rfl⟩ := ht'
    have haH : MeasurableSet[H] a := hGH a ha
    have ha0 : MeasurableSet[m₀] a := hG a ha
    have hb0 : MeasurableSet[m₀] b := hV b hb
    have hab : MeasurableSet[m₀] (a ∩ b) := ha0.inter hb0
    rw [← integral_indicator hab, ← integral_indicator hab, indicator_inter_eq,
      indicator_inter_eq]
    have hIaG : StronglyMeasurable[G] (ind a) := ind_sm ha
    have hIaH : StronglyMeasurable[H] (ind a) := ind_sm haH
    have hIb : AEStronglyMeasurable (ind b) P := (ind_sm hb0).aestronglyMeasurable
    have hIa_ae : AEStronglyMeasurable (ind a) P := (ind_sm ha0).aestronglyMeasurable
    have hIab' : ∀ᵐ ω ∂P, ‖ind a ω‖ ≤ 1 :=
      Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact ind_abs_le a ω
    have hcE : Integrable (P[f | G]) P := integrable_condExp
    have hcEsm : StronglyMeasurable[G] (P[f | G]) := stronglyMeasurable_condExp
    have hcb : StronglyMeasurable[G] (P[ind b | G]) := stronglyMeasurable_condExp
    have hZb : ∀ᵐ ω ∂P, |ind a ω * (P[ind b | G]) ω| ≤ 1 := by
      filter_upwards [condExp_ind_abs_le (m := G) (P := P) b] with ω hω
      rw [abs_mul]
      calc |ind a ω| * |(P[ind b | G]) ω| ≤ 1 * 1 :=
            mul_le_mul (ind_abs_le a ω) hω (abs_nonneg _) zero_le_one
        _ = 1 := one_mul 1
    have e1 : ∫ x, ind a x * (ind b x * f x) ∂P = ∫ x, (ind a x * f x) * ind b x ∂P := by
      congr 1; funext x; ring
    have e2 : ∫ x, (ind a x * f x) * ind b x ∂P
        = ∫ x, (ind a x * f x) * (P[ind b | H]) x ∂P :=
      integral_mul_condExp_right hH (hIaH.mul hf) (hfi.bdd_mul hIa_ae hIab') hIb (ind_ae_bdd b)
    have e3 : ∫ x, (ind a x * f x) * (P[ind b | H]) x ∂P
        = ∫ x, (ind a x * f x) * (P[ind b | G]) x ∂P := by
      apply integral_congr_ae
      filter_upwards [hcl b hb] with x hx
      rw [hx]
    have e4 : ∫ x, (ind a x * f x) * (P[ind b | G]) x ∂P
        = ∫ x, (ind a x * (P[ind b | G]) x) * f x ∂P := by
      congr 1; funext x; ring
    have e5 : ∫ x, (ind a x * (P[ind b | G]) x) * f x ∂P
        = ∫ x, (ind a x * (P[ind b | G]) x) * (P[f | G]) x ∂P :=
      integral_bdd_mul_condExp hG (hIaG.mul hcb) hZb hfi
    have e6 : ∫ x, (ind a x * (P[ind b | G]) x) * (P[f | G]) x ∂P
        = ∫ x, (ind a x * (P[f | G]) x) * (P[ind b | G]) x ∂P := by
      congr 1; funext x; ring
    have e7 : ∫ x, (ind a x * (P[f | G]) x) * ind b x ∂P
        = ∫ x, (ind a x * (P[f | G]) x) * (P[ind b | G]) x ∂P :=
      integral_mul_condExp_right hG (hIaG.mul hcEsm) (hcE.bdd_mul hIa_ae hIab') hIb
        (ind_ae_bdd b)
    have e8 : ∫ x, ind a x * (ind b x * (P[f | G]) x) ∂P
        = ∫ x, (ind a x * (P[f | G]) x) * ind b x ∂P := by
      congr 1; funext x; ring
    linarith [e1, e2, e3, e4, e5, e6, e7, e8]
  | compl t htm ih =>
    rw [setIntegral_compl (hGV t htm) integrable_condExp, setIntegral_compl (hGV t htm) hfi, ih,
      integral_condExp hG]
  | iUnion g hdisj hgm ih =>
    rw [integral_iUnion (fun i => hGV _ (hgm i)) hdisj integrable_condExp.integrableOn,
      integral_iUnion (fun i => hGV _ (hgm i)) hdisj hfi.integrableOn]
    exact tsum_congr ih

/-- **`ci_fwd`: a function of (present, new variable) has the same conditional expectation
given the history as given the present.** Under the Markov clause, for every integrable
`(G ⊔ V)`-measurable `u`: `E[u | H] = E[u | G]`. (The clause extended from indicators of `V`
to all integrable functions of `(G, V)`.) -/
theorem condExp_eq_of_markov [IsProbabilityMeasure P]
    (hGH : G ≤ H) (hH : H ≤ m₀) (hV : V ≤ m₀) (hcl : MarkovClause P G H V)
    {u : Ω → ℝ} (hu : StronglyMeasurable[G ⊔ V] u) (hui : Integrable u P) :
    P[u | H] =ᵐ[P] P[u | G] := by
  have hG : G ≤ m₀ := hGH.trans hH
  have hGV : G ⊔ V ≤ m₀ := sup_le hG hV
  have hgm : StronglyMeasurable[H] (P[u | G]) := stronglyMeasurable_condExp.mono hGH
  refine (ae_eq_condExp_of_forall_setIntegral_eq hH hui
    (fun s _ _ => integrable_condExp.integrableOn) (fun c hc _ => ?_)
    hgm.aestronglyMeasurable).symm
  have hc0 : MeasurableSet[m₀] c := hH c hc
  have hIc : StronglyMeasurable[H] (ind c) := ind_sm hc
  have hIci : Integrable (ind c) P := ind_integrable hc0
  have hIc_ae : AEStronglyMeasurable (ind c) P := (ind_sm hc0).aestronglyMeasurable
  have hA : P[ind c | G ⊔ V] =ᵐ[P] P[ind c | G] :=
    condExp_sup_eq_of_markov hGH hH hV hcl hIc hIci
  have l1 : ∫ x in c, (P[u | G]) x ∂P = ∫ x, (P[u | G]) x * ind c x ∂P :=
    setIntegral_eq_integral_mul_ind hc0 _
  have l2 : ∫ x in c, u x ∂P = ∫ x, u x * ind c x ∂P := setIntegral_eq_integral_mul_ind hc0 _
  have e1 : ∫ x, u x * ind c x ∂P = ∫ x, u x * (P[ind c | G ⊔ V]) x ∂P :=
    integral_mul_condExp_right hGV hu hui hIc_ae (ind_ae_bdd c)
  have e2 : ∫ x, u x * (P[ind c | G ⊔ V]) x ∂P = ∫ x, u x * (P[ind c | G]) x ∂P := by
    apply integral_congr_ae
    filter_upwards [hA] with x hx
    rw [hx]
  have e3 : ∫ x, (P[ind c | G]) x * u x ∂P = ∫ x, (P[ind c | G]) x * (P[u | G]) x ∂P :=
    integral_bdd_mul_condExp hG stronglyMeasurable_condExp (condExp_ind_abs_le c) hui
  have e4 : ∫ x, (P[u | G]) x * ind c x ∂P = ∫ x, (P[u | G]) x * (P[ind c | G]) x ∂P :=
    integral_mul_condExp_right hG stronglyMeasurable_condExp integrable_condExp hIc_ae
      (ind_ae_bdd c)
  have c1 : ∫ x, u x * (P[ind c | G]) x ∂P = ∫ x, (P[ind c | G]) x * u x ∂P := by
    congr 1; funext x; ring
  have c2 : ∫ x, (P[ind c | G]) x * (P[u | G]) x ∂P
      = ∫ x, (P[u | G]) x * (P[ind c | G]) x ∂P := by
    congr 1; funext x; ring
  rw [l1, l2]
  linarith [e1, e2, e3, e4, c1, c2]

/-- **Two consecutive clauses compose.** If the variable of `V₁` is Markov given `G₁` (history
`H₁`) and the variable of `V₂` is Markov given `G₁ ⊔ V₁` (history `H₂ ⊇ H₁ ⊔ V₁`), then every
integrable function of `(G₁, V₁, V₂)` has the same conditional expectation given `H₁` as given
`G₁`. (MDP: `π_t` Markov and `P(s_{t+1} | ·)` Markov give
`E[g(s_t, a_t, s_{t+1}) | H_{s_t}] = E[g | s_t]`.) -/
theorem condExp_eq_of_markov₂ [IsProbabilityMeasure P]
    (hGH₁ : G₁ ≤ H₁) (hH₁₂ : H₁ ⊔ V₁ ≤ H₂) (hH₂ : H₂ ≤ m₀) (hV₂ : V₂ ≤ m₀)
    (hcl₁ : MarkovClause P G₁ H₁ V₁) (hcl₂ : MarkovClause P (G₁ ⊔ V₁) H₂ V₂)
    {u : Ω → ℝ} (hu : StronglyMeasurable[G₁ ⊔ V₁ ⊔ V₂] u) (hui : Integrable u P) :
    P[u | H₁] =ᵐ[P] P[u | G₁] := by
  have hH₁ : H₁ ≤ H₂ := le_sup_left.trans hH₁₂
  have hV₁ : V₁ ≤ H₂ := le_sup_right.trans hH₁₂
  have hG₁₂ : G₁ ⊔ V₁ ≤ H₂ := sup_le (hGH₁.trans hH₁) hV₁
  have hH₁0 : H₁ ≤ m₀ := hH₁.trans hH₂
  have hV₁0 : V₁ ≤ m₀ := hV₁.trans hH₂
  have s1 : P[u | H₂] =ᵐ[P] P[u | G₁ ⊔ V₁] := condExp_eq_of_markov hG₁₂ hH₂ hV₂ hcl₂ hu hui
  have s2 : P[P[u | G₁ ⊔ V₁] | H₁] =ᵐ[P] P[P[u | G₁ ⊔ V₁] | G₁] :=
    condExp_eq_of_markov hGH₁ hH₁0 hV₁0 hcl₁ stronglyMeasurable_condExp integrable_condExp
  exact ((condExp_condExp_of_le hH₁ hH₂).symm.trans (condExp_congr_ae s1)).trans
    (s2.trans (condExp_condExp_of_le le_sup_left (hG₁₂.trans hH₂)))

end Markov

/-! ## §3 Blocks `B(v | pa) = {u(pa, v) : E[u | pa] = 0}` as submodules of `L²₀(P)` -/

section Blocks

variable {Ω : Type*} {m G H V G₁ H₁ V₁ H₂ V₂ K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- A raw representative of block `B(v | pa)`: `(pa, v)`-measurable, square integrable, and
centred given `pa`. Here `G = σ(pa)` and `V = σ(v)`. -/
structure IsBlk (P : Measure[m₀] Ω) (G V : MeasurableSpace Ω) (f : Ω → ℝ) : Prop where
  meas : StronglyMeasurable[G ⊔ V] f
  memLp : MemLp f 2 P
  centred : P[f | G] =ᵐ[P] 0

theorem IsBlk.integrable [IsFiniteMeasure P] {f : Ω → ℝ} (hb : IsBlk P G V f) :
    Integrable f P :=
  hb.memLp.integrable (by norm_num)

theorem IsBlk.integral_eq_zero [IsProbabilityMeasure P] {f : Ω → ℝ} (hG : G ≤ m₀)
    (hb : IsBlk P G V f) : ∫ ω, f ω ∂P = 0 := by
  rw [← integral_condExp (m := G) hG, integral_congr_ae hb.centred]
  simp

theorem IsBlk.add [IsFiniteMeasure P] {f g : Ω → ℝ} (hf : IsBlk P G V f) (hg : IsBlk P G V g) :
    IsBlk P G V (f + g) where
  meas := hf.meas.add hg.meas
  memLp := hf.memLp.add hg.memLp
  centred := by
    have h := condExp_add hf.integrable hg.integrable G
    filter_upwards [h, hf.centred, hg.centred] with ω h1 h2 h3
    rw [h1]
    simp [h2, h3]

theorem IsBlk.smul {f : Ω → ℝ} (c : ℝ) (hf : IsBlk P G V f) : IsBlk P G V (c • f) where
  meas := hf.meas.const_smul c
  memLp := hf.memLp.const_smul c
  centred := by
    filter_upwards [condExp_smul (μ := P) c f G, hf.centred] with ω h1 h2
    rw [h1]
    simp [h2]

theorem IsBlk.zero : IsBlk P G V (0 : Ω → ℝ) where
  meas := stronglyMeasurable_zero
  memLp := MemLp.zero
  centred := by rw [condExp_zero]

/-- A bounded `pa`-measurable weight times a block element stays in the block. -/
theorem IsBlk.mul_left [IsFiniteMeasure P] (hG : G ≤ m₀) {w ε : Ω → ℝ} {c : ℝ}
    (hb : IsBlk P G V ε) (hw : StronglyMeasurable[G] w) (hwb : ∀ᵐ ω ∂P, |w ω| ≤ c) :
    IsBlk P G V (fun ω => w ω * ε ω) where
  meas := by
    have h := (hw.mono (le_sup_left : G ≤ G ⊔ V)).mul hb.meas
    exact h
  memLp := memLp2_mul_of_bounded ((hw.mono hG).aestronglyMeasurable) hwb hb.memLp
  centred := by
    have h : P[w * ε | G] =ᵐ[P] w * P[ε | G] :=
      condExp_stronglyMeasurable_mul_of_bound hG hw hb.integrable c
        (hwb.mono fun ω h => by rwa [Real.norm_eq_abs])
    have h' : P[fun ω => w ω * ε ω | G] =ᵐ[P] w * P[ε | G] := h
    filter_upwards [h', hb.centred] with ω h1 h2
    rw [h1]
    simp [h2]

/-- A residual `Y − E[Y | pa]` of a square-integrable `(pa, v)`-measurable `Y` is in the
block. -/
theorem isBlk_sub_condExp [IsProbabilityMeasure P] (hG : G ≤ m₀) {Y q : Ω → ℝ}
    (hY : StronglyMeasurable[G ⊔ V] Y) (hY2 : MemLp Y 2 P) (hq : StronglyMeasurable[G] q)
    (hnuis : P[Y | G] =ᵐ[P] q) : IsBlk P G V (fun ω => Y ω - q ω) where
  meas := hY.sub (hq.mono le_sup_left)
  memLp := hY2.sub (MemLp.ae_eq hnuis (hY2.condExp (m := G)))
  centred := by
    have hq2 : MemLp q 2 P := MemLp.ae_eq hnuis (hY2.condExp (m := G))
    have hsub : P[fun ω => Y ω - q ω | G] =ᵐ[P] P[Y | G] - P[q | G] :=
      condExp_sub (hY2.integrable (by norm_num)) (hq2.integrable (by norm_num)) G
    have hself : P[q | G] = q := condExp_of_stronglyMeasurable hG hq (hq2.integrable (by norm_num))
    filter_upwards [hsub, hnuis] with ω e1 e2
    rw [e1]
    simp [hself, e2]

/-- **The block submodule** `B(v | pa) ⊆ L²₀(P)`, `G = σ(pa)`, `V = σ(v)`. -/
noncomputable def Blk (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (G V : MeasurableSpace Ω) :
    Submodule ℝ ↥(@L2ZeroMean Ω m₀ P _) where
  carrier := {x | ∃ f, IsBlk P G V f ∧ (((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] f)}
  add_mem' := by
    rintro x y ⟨f, hf, hxf⟩ ⟨g, hg, hyg⟩
    refine ⟨f + g, hf.add hg, ?_⟩
    have h := Lp.coeFn_add (x : Lp ℝ 2 P) (y : Lp ℝ 2 P)
    filter_upwards [h, hxf, hyg] with ω h1 h2 h3
    simp only [Submodule.coe_add, Pi.add_apply] at h1 ⊢
    rw [h1, h2, h3]
  zero_mem' := by
    refine ⟨0, IsBlk.zero, ?_⟩
    have h := Lp.coeFn_zero ℝ 2 P
    simpa using h
  smul_mem' := by
    rintro c x ⟨f, hf, hxf⟩
    refine ⟨c • f, hf.smul c, ?_⟩
    have h := Lp.coeFn_smul c (x : Lp ℝ 2 P)
    filter_upwards [h, hxf] with ω h1 h2
    simp only [Submodule.coe_smul] at h1 ⊢
    rw [h1]
    simp [h2]

/-- `f` represents an element of the submodule `K` of `L²₀(P)`. -/
def RepIn [IsProbabilityMeasure P] (K : Submodule ℝ ↥(L2ZeroMean P)) (f : Ω → ℝ) : Prop :=
  ∃ x ∈ K, ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] f

theorem RepIn.zero [IsProbabilityMeasure P] (K : Submodule ℝ ↥(L2ZeroMean P)) :
    RepIn K (0 : Ω → ℝ) :=
  ⟨0, K.zero_mem, by simpa using Lp.coeFn_zero ℝ 2 P⟩

theorem RepIn.add [IsProbabilityMeasure P] {K : Submodule ℝ ↥(L2ZeroMean P)} {f g : Ω → ℝ}
    (hf : RepIn K f) (hg : RepIn K g) : RepIn K (fun ω => f ω + g ω) := by
  obtain ⟨x, hx, hxf⟩ := hf
  obtain ⟨y, hy, hyg⟩ := hg
  refine ⟨x + y, K.add_mem hx hy, ?_⟩
  have h := Lp.coeFn_add (x : Lp ℝ 2 P) (y : Lp ℝ 2 P)
  filter_upwards [h, hxf, hyg] with ω h1 h2 h3
  simp only [Submodule.coe_add, Pi.add_apply] at h1 ⊢
  rw [h1, h2, h3]

theorem RepIn.congr [IsProbabilityMeasure P] {K : Submodule ℝ ↥(L2ZeroMean P)} {f g : Ω → ℝ}
    (hf : RepIn K f) (hfg : f =ᵐ[P] g) : RepIn K g := by
  obtain ⟨x, hx, hxf⟩ := hf
  exact ⟨x, hx, hxf.trans hfg⟩

theorem RepIn.mono [IsProbabilityMeasure P] {K L : Submodule ℝ ↥(L2ZeroMean P)} {f : Ω → ℝ}
    (hKL : K ≤ L) (hf : RepIn K f) : RepIn L f := by
  obtain ⟨x, hx, hxf⟩ := hf
  exact ⟨x, hKL hx, hxf⟩

theorem RepIn.sum [IsProbabilityMeasure P] {K : Submodule ℝ ↥(L2ZeroMean P)} {ι : Type*}
    (s : Finset ι) {f : ι → Ω → ℝ} (hf : ∀ i ∈ s, RepIn K (f i)) :
    RepIn K (fun ω => ∑ i ∈ s, f i ω) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using RepIn.zero K
  | insert a s has ih =>
    have h1 : RepIn K (f a) := hf a (Finset.mem_insert_self a s)
    have h2 : RepIn K (fun ω => ∑ i ∈ s, f i ω) :=
      ih fun i hi => hf i (Finset.mem_insert_of_mem hi)
    have h3 := h1.add h2
    refine h3.congr (Filter.Eventually.of_forall fun ω => ?_)
    simp [Finset.sum_insert has]

theorem IsBlk.repIn [IsProbabilityMeasure P] (hG : G ≤ m₀) {f : Ω → ℝ} (hb : IsBlk P G V f) :
    RepIn (Blk P G V) f :=
  ⟨(⟨f, hb.memLp, IsBlk.integral_eq_zero (P := P) hG hb⟩ : CandidateIF P).toL2ZeroMean,
    ⟨f, hb, CandidateIF.coeFn_toL2ZeroMean _⟩, CandidateIF.coeFn_toL2ZeroMean _⟩

/-- A candidate whose raw function represents an element of `K` IS that element. -/
theorem CandidateIF_mem_of_repIn [IsProbabilityMeasure P] {K : Submodule ℝ ↥(L2ZeroMean P)}
    (φ : CandidateIF P) (h : RepIn K φ.raw) : φ.toL2ZeroMean ∈ K := by
  obtain ⟨x, hx, hxf⟩ := h
  have hxe : φ.toL2ZeroMean = x := by
    apply Subtype.ext
    apply Lp.ext
    exact (CandidateIF.coeFn_toL2ZeroMean φ).trans hxf.symm
  rw [hxe]
  exact hx

/-- Inner product of two `L²₀` elements from raw representatives. -/
theorem inner_eq_integral_of_rep [IsProbabilityMeasure P] {x y : ↥(L2ZeroMean P)}
    {f g : Ω → ℝ} (hx : ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] f)
    (hy : ((y : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] g) :
    ⟪x, y⟫_ℝ = ∫ ω, f ω * g ω ∂P := by
  have hcast : ⟪x, y⟫_ℝ = ⟪(x : Lp ℝ 2 P), (y : Lp ℝ 2 P)⟫_ℝ := rfl
  rw [hcast, MeasureTheory.L2.inner_def]
  apply integral_congr_ae
  filter_upwards [hx, hy] with ω e1 e2
  have hcomm : ⟪((x : Lp ℝ 2 P) : Ω → ℝ) ω, ((y : Lp ℝ 2 P) : Ω → ℝ) ω⟫_ℝ
      = ((y : Lp ℝ 2 P) : Ω → ℝ) ω * ((x : Lp ℝ 2 P) : Ω → ℝ) ω := rfl
  rw [hcomm, e1, e2]
  ring

/-- Orthogonality to a block from orthogonality to its raw representatives. -/
theorem mem_orth_Blk [IsProbabilityMeasure P] {x : ↥(L2ZeroMean P)} {r : Ω → ℝ}
    (hx : ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] r)
    (h : ∀ g, IsBlk P G V g → ∫ ω, r ω * g ω ∂P = 0) : x ∈ (Blk P G V)ᗮ := by
  refine (Submodule.mem_orthogonal' _ x).2 ?_
  rintro y ⟨g, hg, hyg⟩
  exact (inner_eq_integral_of_rep hx hyg).trans (h g hg)

/-- Orthogonality is inherited by sups. -/
theorem mem_orth_sup [IsProbabilityMeasure P] {K L : Submodule ℝ ↥(L2ZeroMean P)}
    {x : ↥(L2ZeroMean P)} (hK : x ∈ Kᗮ) (hL : x ∈ Lᗮ) : x ∈ (K ⊔ L)ᗮ := by
  rw [← Submodule.inf_orthogonal]
  exact Submodule.mem_inf.2 ⟨hK, hL⟩

theorem mem_orth_iSup_range [IsProbabilityMeasure P] (n : ℕ)
    {K : ℕ → Submodule ℝ ↥(L2ZeroMean P)} {x : ↥(L2ZeroMean P)}
    (h : ∀ t ∈ Finset.range n, x ∈ (K t)ᗮ) : x ∈ (⨆ t ∈ Finset.range n, K t)ᗮ := by
  have hle : (⨆ t ∈ Finset.range n, K t) ≤ (Submodule.span ℝ {x})ᗮ := by
    refine iSup₂_le fun t ht => ?_
    intro u hu
    exact Submodule.mem_orthogonal_singleton_iff_inner_right.2
      ((Submodule.mem_orthogonal' (K t) x).1 (h t ht) u hu)
  exact (Submodule.mem_orthogonal' _ x).2 fun u hu =>
    Submodule.mem_orthogonal_singleton_iff_inner_right.1 (hle hu)

end Blocks


/-! ## §4 The time-varying Markov decision process (JMLR M2), any horizon

Stages `t = 0, …, T` (horizon `H = T + 1`). `σS t = σ(s_t)` and `σA t = σ(a_t)`. The terminal
reward is the `(T+1)`-st "state": `σS (T+1) = σ(r_T)`, so the emission clause
`P(r_T | H_{a_T}) = P(r_T | s_T, a_T)` is the transition clause at stage `T` (with
`r_0 = … = r_{T-1} ≡ 0`, whose emission blocks are `{0}`). -/

section MDP

variable {Ω : Type*} {K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- `σ(H_{s_t}) = σ(s₀, a₀, …, a_{t-1}, s_t)`. -/
@[reducible] noncomputable def Hs (σS σA : ℕ → MeasurableSpace Ω) : ℕ → MeasurableSpace Ω
  | 0 => σS 0
  | t + 1 => Hs σS σA t ⊔ σA t ⊔ σS (t + 1)

/-- `σ(H_{a_t}) = σ(s₀, a₀, …, s_t, a_t)`. -/
@[reducible] noncomputable def Ha (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) : MeasurableSpace Ω := Hs σS σA t ⊔ σA t

theorem Hs_succ (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) :
    Hs σS σA (t + 1) = Ha σS σA t ⊔ σS (t + 1) := rfl

theorem S_le_Hs (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) : σS t ≤ Hs σS σA t := by
  cases t with
  | zero => exact le_rfl
  | succ t => exact le_sup_right

theorem Hs_le_Ha (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) : Hs σS σA t ≤ Ha σS σA t :=
  le_sup_left

theorem A_le_Ha (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) : σA t ≤ Ha σS σA t := le_sup_right

theorem Ha_le_Hs_succ (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) :
    Ha σS σA t ≤ Hs σS σA (t + 1) := le_sup_left

theorem SA_le_Ha (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) : σS t ⊔ σA t ≤ Ha σS σA t :=
  sup_le ((S_le_Hs σS σA t).trans (Hs_le_Ha σS σA t)) (A_le_Ha σS σA t)

theorem Hs_mono (σS σA : ℕ → MeasurableSpace Ω) : Monotone (Hs σS σA) :=
  monotone_nat_of_le_succ fun t => (Hs_le_Ha σS σA t).trans (Ha_le_Hs_succ σS σA t)

theorem Ha_mono (σS σA : ℕ → MeasurableSpace Ω) : Monotone (Ha σS σA) :=
  monotone_nat_of_le_succ fun t => (Ha_le_Hs_succ σS σA t).trans (Hs_le_Ha σS σA (t + 1))

theorem Ha_le_Hs_of_lt (σS σA : ℕ → MeasurableSpace Ω) {t t' : ℕ} (h : t < t') :
    Ha σS σA t ≤ Hs σS σA t' :=
  (Ha_le_Hs_succ σS σA t).trans (Hs_mono σS σA (Nat.succ_le_of_lt h))

theorem SAS_le_Hs_succ (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) :
    σS t ⊔ σA t ⊔ σS (t + 1) ≤ Hs σS σA (t + 1) :=
  sup_le ((SA_le_Ha σS σA t).trans (Ha_le_Hs_succ σS σA t)) le_sup_right

/-- **JMLR M2 (p. 3), clause by clause, in conditional-expectation form.**
* `policy t`: `π_t(a_t | H_{s_t}) = π_t(a_t | s_t)` — for every event `B` of `a_t`,
  `P(B | H_{s_t}) = P(B | s_t)` a.s.;
* `transition t`: `P_{s_{t+1}}(s_{t+1} | H_{a_t}) = P_{s_{t+1}}(s_{t+1} | s_t, a_t)` for `t < T`,
  and, at `t = T` (where `σS (T+1) = σ(r_T)`), the emission clause
  `P_{r_T}(r_T | H_{a_T}) = P_{r_T}(r_T | s_T, a_T)`.
At `t = 0` both clauses are trivial (`H_{s_0} = s_0`, `H_{a_0} = (s_0, a_0)`). -/
structure MarkovMDP (P : Measure[m₀] Ω) (T : ℕ) (σS σA : ℕ → MeasurableSpace Ω) : Prop where
  S_le : ∀ t, σS t ≤ m₀
  A_le : ∀ t, σA t ≤ m₀
  policy : ∀ t ≤ T, MarkovClause P (σS t) (Hs σS σA t) (σA t)
  transition : ∀ t ≤ T, MarkovClause P (σS t ⊔ σA t) (Ha σS σA t) (σS (t + 1))

namespace MarkovMDP

variable {T : ℕ} {σS σA : ℕ → MeasurableSpace Ω}

theorem Hs_le (h : MarkovMDP P T σS σA) : ∀ t, Hs σS σA t ≤ m₀
  | 0 => h.S_le 0
  | t + 1 => sup_le (sup_le (h.Hs_le t) (h.A_le t)) (h.S_le (t + 1))

theorem Ha_le (h : MarkovMDP P T σS σA) (t : ℕ) : Ha σS σA t ≤ m₀ :=
  sup_le (h.Hs_le t) (h.A_le t)

theorem SA_le (h : MarkovMDP P T σS σA) (t : ℕ) : σS t ⊔ σA t ≤ m₀ :=
  sup_le (h.S_le t) (h.A_le t)

theorem SAS_le (h : MarkovMDP P T σS σA) (t : ℕ) : σS t ⊔ σA t ⊔ σS (t + 1) ≤ m₀ :=
  sup_le (h.SA_le t) (h.S_le (t + 1))

/-- **Policy block, centred given the whole history.** An element `u(s_t, a_t)` of
`B(a_t | s_t)` satisfies `E[u | H_{s_t}] = 0` (Markov policy clause). -/
theorem blkA_hist [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {t : ℕ} (ht : t ≤ T)
    {g : Ω → ℝ} (hb : IsBlk P (σS t) (σA t) g) : P[g | Hs σS σA t] =ᵐ[P] 0 :=
  (condExp_eq_of_markov (S_le_Hs σS σA t) (h.Hs_le t) (h.A_le t) (h.policy t ht) hb.meas
    hb.integrable).trans hb.centred

/-- **Transition/emission block, centred given the whole history.** An element
`u(s_t, a_t, s_{t+1})` of `B(s_{t+1} | s_t, a_t)` satisfies `E[u | H_{a_t}] = 0`. -/
theorem blkN_hist [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {t : ℕ} (ht : t ≤ T)
    {g : Ω → ℝ} (hb : IsBlk P (σS t ⊔ σA t) (σS (t + 1)) g) : P[g | Ha σS σA t] =ᵐ[P] 0 :=
  (condExp_eq_of_markov (SA_le_Ha σS σA t) (h.Ha_le t) (h.S_le (t + 1)) (h.transition t ht)
    hb.meas hb.integrable).trans hb.centred

/-- **`ci_drop`** (stage `t`): a conditional expectation of an `H_{a_t}`-measurable integrable
variable given `(s_t, a_t, s_{t+1})` drops `s_{t+1}` — the past is screened off by the present.
(At `t = T`, `s_{T+1} = r_T`.) -/
theorem ci_drop [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {t : ℕ} (ht : t ≤ T)
    {f : Ω → ℝ} (hf : StronglyMeasurable[Ha σS σA t] f) (hfi : Integrable f P) :
    P[f | σS t ⊔ σA t ⊔ σS (t + 1)] =ᵐ[P] P[f | σS t ⊔ σA t] :=
  condExp_sup_eq_of_markov (SA_le_Ha σS σA t) (h.Ha_le t) (h.S_le (t + 1)) (h.transition t ht)
    hf hfi

/-- The policy-stage `ci_drop`: an `H_{s_t}`-measurable variable given `(s_t, a_t)` drops
`a_t`. -/
theorem ci_drop_policy [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {t : ℕ} (ht : t ≤ T)
    {f : Ω → ℝ} (hf : StronglyMeasurable[Hs σS σA t] f) (hfi : Integrable f P) :
    P[f | σS t ⊔ σA t] =ᵐ[P] P[f | σS t] :=
  condExp_sup_eq_of_markov (S_le_Hs σS σA t) (h.Hs_le t) (h.A_le t) (h.policy t ht) hf hfi

/-- **The two clauses of stage `t` compose:** `E[g(s_t, a_t, s_{t+1}) | H_{s_t}] = E[g | s_t]`. -/
theorem ci_stage [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {t : ℕ} (ht : t ≤ T)
    {u : Ω → ℝ} (hu : StronglyMeasurable[σS t ⊔ σA t ⊔ σS (t + 1)] u) (hui : Integrable u P) :
    P[u | Hs σS σA t] =ᵐ[P] P[u | σS t] :=
  condExp_eq_of_markov₂ (S_le_Hs σS σA t) le_rfl (h.Ha_le t) (h.S_le (t + 1))
    (h.policy t ht) (h.transition t ht) hu hui

end MarkovMDP

/-! ### The blocks of `T_M2` (JMLR p. 44) and their pairwise orthogonality -/

/-- `B(s₀) = {u(s₀) : E u = 0}` (Kallus and Uehara's `A_0`). -/
noncomputable def blkS0 (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (σS : ℕ → MeasurableSpace Ω) :
    Submodule ℝ ↥(L2ZeroMean P) :=
  Blk P ⊥ (σS 0)

/-- `B(a_t | s_t) = {u(a_t, s_t) : E[u | s_t] = 0}` (Kallus and Uehara's `B_t`). -/
noncomputable def blkA (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) : Submodule ℝ ↥(L2ZeroMean P) :=
  Blk P (σS t) (σA t)

/-- `B(s_{t+1} | s_t, a_t) = {u(s_{t+1}, s_t, a_t) : E[u | s_t, a_t] = 0}` (Kallus and Uehara's `A_{t+1}`
for `t < T`; at `t = T` the emission block `C_T` of `r_T`). -/
noncomputable def blkN (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) : Submodule ℝ ↥(L2ZeroMean P) :=
  Blk P (σS t ⊔ σA t) (σS (t + 1))

/-- **The M2 tangent space** `T_M2 = B(s₀) ⊕ ⊕_{t ≤ T} B(a_t | s_t) ⊕ ⊕_{t ≤ T} B(s_{t+1} | s_t, a_t)`
(JMLR p. 44, with `r_t ≡ 0` for `t < T`; generated from the declared factorisation
`p(s₀) ∏_t π^b_t(a_t | s_t) p(s_{t+1} | s_t, a_t)`, never supplied by the user). -/
noncomputable def tangentM2 (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (T : ℕ)
    (σS σA : ℕ → MeasurableSpace Ω) : Submodule ℝ ↥(L2ZeroMean P) :=
  blkS0 P σS ⊔ (⨆ t ∈ Finset.range (T + 1), blkA P σS σA t)
    ⊔ (⨆ t ∈ Finset.range (T + 1), blkN P σS σA t)

namespace MarkovMDP

variable {T : ℕ} {σS σA : ℕ → MeasurableSpace Ω}

theorem inner_eq_zero_of_meas_centred [IsProbabilityMeasure P] (hK : K ≤ m₀)
    {x y : ↥(L2ZeroMean P)} {f g : Ω → ℝ}
    (hxf : ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] f) (hyg : ((y : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] g)
    (hf : StronglyMeasurable[K] f) (hf2 : MemLp f 2 P) (hg2 : MemLp g 2 P)
    (hgc : P[g | K] =ᵐ[P] 0) : ⟪x, y⟫_ℝ = 0 := by
  rw [inner_eq_integral_of_rep hxf hyg]
  exact integral_mul_eq_zero_of_condExp hK hf hf2 hg2 hgc

theorem S0_le_Hs (σS σA : ℕ → MeasurableSpace Ω) (t : ℕ) :
    (⊥ : MeasurableSpace Ω) ⊔ σS 0 ≤ Hs σS σA t :=
  sup_le bot_le ((S_le_Hs σS σA 0).trans (Hs_mono σS σA (Nat.zero_le t)))

/-- `B(s₀) ⊥ B(a_t | s_t)`. -/
theorem orth_S0_A [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {t : ℕ} (ht : t ≤ T)
    {x y : ↥(L2ZeroMean P)} (hx : x ∈ blkS0 P σS) (hy : y ∈ blkA P σS σA t) : ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred (h.Hs_le t) hxf hyg (hf.meas.mono (S0_le_Hs σS σA t))
    hf.memLp hg.memLp (h.blkA_hist ht hg)

/-- `B(s₀) ⊥ B(s_{t+1} | s_t, a_t)`. -/
theorem orth_S0_N [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {t : ℕ} (ht : t ≤ T)
    {x y : ↥(L2ZeroMean P)} (hx : x ∈ blkS0 P σS) (hy : y ∈ blkN P σS σA t) : ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred (h.Ha_le t) hxf hyg
    (hf.meas.mono ((S0_le_Hs σS σA t).trans (Hs_le_Ha σS σA t))) hf.memLp hg.memLp
    (h.blkN_hist ht hg)

/-- `B(a_s | s_s) ⊥ B(a_t | s_t)` for `s < t` (uses the policy clause at `t`). -/
theorem orth_A_A [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {s t : ℕ} (hst : s < t)
    (ht : t ≤ T) {x y : ↥(L2ZeroMean P)} (hx : x ∈ blkA P σS σA s) (hy : y ∈ blkA P σS σA t) :
    ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred (h.Hs_le t) hxf hyg
    (hf.meas.mono ((SA_le_Ha σS σA s).trans (Ha_le_Hs_of_lt σS σA hst))) hf.memLp hg.memLp
    (h.blkA_hist ht hg)

/-- `B(a_s | s_s) ⊥ B(s_{t+1} | s_t, a_t)` for `s ≤ t`. -/
theorem orth_A_N [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {s t : ℕ} (hst : s ≤ t)
    (ht : t ≤ T) {x y : ↥(L2ZeroMean P)} (hx : x ∈ blkA P σS σA s) (hy : y ∈ blkN P σS σA t) :
    ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred (h.Ha_le t) hxf hyg
    (hf.meas.mono ((SA_le_Ha σS σA s).trans (Ha_mono σS σA hst))) hf.memLp hg.memLp
    (h.blkN_hist ht hg)

/-- `B(s_{s+1} | s_s, a_s) ⊥ B(a_t | s_t)` for `s < t`. -/
theorem orth_N_A [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {s t : ℕ} (hst : s < t)
    (ht : t ≤ T) {x y : ↥(L2ZeroMean P)} (hx : x ∈ blkN P σS σA s) (hy : y ∈ blkA P σS σA t) :
    ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred (h.Hs_le t) hxf hyg
    (hf.meas.mono ((SAS_le_Hs_succ σS σA s).trans (Hs_mono σS σA (Nat.succ_le_of_lt hst))))
    hf.memLp hg.memLp (h.blkA_hist ht hg)

/-- `B(s_{s+1} | s_s, a_s) ⊥ B(s_{t+1} | s_t, a_t)` for `s < t` (uses the transition clause at
`t`). -/
theorem orth_N_N [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {s t : ℕ} (hst : s < t)
    (ht : t ≤ T) {x y : ↥(L2ZeroMean P)} (hx : x ∈ blkN P σS σA s) (hy : y ∈ blkN P σS σA t) :
    ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred (h.Ha_le t) hxf hyg
    (hf.meas.mono (((SAS_le_Hs_succ σS σA s).trans
      (Hs_mono σS σA (Nat.succ_le_of_lt hst))).trans (Hs_le_Ha σS σA t)))
    hf.memLp hg.memLp (h.blkN_hist ht hg)

/-! ### THE projection step -/

/-- `|E[W | m]| ≤ max c 0` when `|W| ≤ c`. -/
theorem condExp_abs_le_of_bdd {m : MeasurableSpace Ω} {W : Ω → ℝ} {c : ℝ}
    (hWb : ∀ᵐ ω ∂P, |W ω| ≤ c) : ∀ᵐ ω ∂P, |(P[W | m]) ω| ≤ max c 0 := by
  have h := ae_bdd_condExp_of_ae_bdd (m := m) (μ := P) (R := c.toNNReal) (f := W)
    (hWb.mono fun ω hω => hω.trans (Real.le_coe_toNNReal c))
  simpa [Real.coe_toNNReal'] using h

/-- **The stage residual's position (per stage `t`).** Let `W` be a bounded `H_{a_t}`-measurable
weight, `ε ∈ B(s_{t+1} | s_t, a_t)` and `μ = E[W | s_t, a_t]`. Then `r = (W − μ)·ε` is square
integrable, `H_{s_{t+1}}`-measurable, centred given the history `H_{a_t}` and centred given
`(s_t, a_t, s_{t+1})`. The last fact is `ci_drop` — the Markov transition/emission clause. -/
theorem stage_resid_facts [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {t : ℕ} (ht : t ≤ T)
    {W ε μ : Ω → ℝ} {c : ℝ} (hW : StronglyMeasurable[Ha σS σA t] W)
    (hWb : ∀ᵐ ω ∂P, |W ω| ≤ c) (hε : IsBlk P (σS t ⊔ σA t) (σS (t + 1)) ε)
    (hμ : StronglyMeasurable[σS t ⊔ σA t] μ) (hWμ : P[W | σS t ⊔ σA t] =ᵐ[P] μ) :
    MemLp (fun ω => (W ω - μ ω) * ε ω) 2 P ∧
      StronglyMeasurable[Hs σS σA (t + 1)] (fun ω => (W ω - μ ω) * ε ω) ∧
      P[fun ω => (W ω - μ ω) * ε ω | Ha σS σA t] =ᵐ[P] 0 ∧
      P[fun ω => (W ω - μ ω) * ε ω | σS t ⊔ σA t ⊔ σS (t + 1)] =ᵐ[P] 0 := by
  have hHa := h.Ha_le t
  have hKle := h.SAS_le t
  have hμb : ∀ᵐ ω ∂P, |μ ω| ≤ max c 0 := by
    filter_upwards [condExp_abs_le_of_bdd (m := σS t ⊔ σA t) hWb, hWμ] with ω h1 h2
    rwa [← h2]
  have hDm : StronglyMeasurable[Ha σS σA t] (fun ω => W ω - μ ω) :=
    hW.sub (hμ.mono (SA_le_Ha σS σA t))
  have hDb : ∀ᵐ ω ∂P, |W ω - μ ω| ≤ c + max c 0 := by
    filter_upwards [hWb, hμb] with ω h1 h2
    exact (abs_sub _ _).trans (add_le_add h1 h2)
  have hDae : AEStronglyMeasurable (fun ω => W ω - μ ω) P := (hDm.mono hHa).aestronglyMeasurable
  have hr2 : MemLp (fun ω => (W ω - μ ω) * ε ω) 2 P := memLp2_mul_of_bounded hDae hDb hε.memLp
  refine ⟨hr2, ?_, ?_, ?_⟩
  · have hεm : StronglyMeasurable[Hs σS σA (t + 1)] ε := hε.meas.mono (SAS_le_Hs_succ σS σA t)
    have h' := (hDm.mono (Ha_le_Hs_succ σS σA t)).mul hεm
    exact h'
  · -- E[(W − μ) ε | H_{a_t}] = (W − μ) E[ε | H_{a_t}] = 0
    have hpull : P[(fun ω => W ω - μ ω) * ε | Ha σS σA t]
        =ᵐ[P] (fun ω => W ω - μ ω) * P[ε | Ha σS σA t] :=
      condExp_stronglyMeasurable_mul_of_bound hHa hDm hε.integrable (c + max c 0)
        (hDb.mono fun ω h => by rwa [Real.norm_eq_abs])
    have hpull' : P[fun ω => (W ω - μ ω) * ε ω | Ha σS σA t]
        =ᵐ[P] (fun ω => W ω - μ ω) * P[ε | Ha σS σA t] := hpull
    filter_upwards [hpull', h.blkN_hist ht hε] with ω h1 h2
    rw [h1]
    simp [h2]
  · -- E[(W − μ) ε | s_t, a_t, s_{t+1}] = (E[W | s_t, a_t, s_{t+1}] − μ) ε = (μ − μ) ε = 0
    have hWi : Integrable W P := Integrable.of_bound ((hW.mono hHa).aestronglyMeasurable) c
      (hWb.mono fun ω h => by rwa [Real.norm_eq_abs])
    have hμi : Integrable μ P := Integrable.of_bound
      ((hμ.mono (h.SA_le t)).aestronglyMeasurable) (max c 0)
      (hμb.mono fun ω h => by rwa [Real.norm_eq_abs])
    have hDi : Integrable (fun ω => W ω - μ ω) P := hWi.sub hμi
    have hεK : StronglyMeasurable[σS t ⊔ σA t ⊔ σS (t + 1)] ε := hε.meas
    have hpull : P[(fun ω => W ω - μ ω) * ε | σS t ⊔ σA t ⊔ σS (t + 1)]
        =ᵐ[P] P[fun ω => W ω - μ ω | σS t ⊔ σA t ⊔ σS (t + 1)] * ε :=
      condExp_mul_of_stronglyMeasurable_right hεK (hr2.integrable (by norm_num)) hDi
    have hpull' : P[fun ω => (W ω - μ ω) * ε ω | σS t ⊔ σA t ⊔ σS (t + 1)]
        =ᵐ[P] P[fun ω => W ω - μ ω | σS t ⊔ σA t ⊔ σS (t + 1)] * ε := hpull
    have hsub : P[fun ω => W ω - μ ω | σS t ⊔ σA t ⊔ σS (t + 1)]
        =ᵐ[P] P[W | σS t ⊔ σA t ⊔ σS (t + 1)] - P[μ | σS t ⊔ σA t ⊔ σS (t + 1)] :=
      condExp_sub hWi hμi _
    have hdrop : P[W | σS t ⊔ σA t ⊔ σS (t + 1)] =ᵐ[P] P[W | σS t ⊔ σA t] := h.ci_drop ht hW hWi
    have hμself : P[μ | σS t ⊔ σA t ⊔ σS (t + 1)] = μ :=
      condExp_of_stronglyMeasurable hKle (hμ.mono le_sup_left) hμi
    filter_upwards [hpull', hsub, hdrop, hWμ] with ω h1 h2 h3 h4
    rw [h1]
    simp only [Pi.mul_apply, Pi.zero_apply]
    rw [h2]
    simp only [Pi.sub_apply, hμself]
    rw [h3, h4]
    ring

/-- **THE projection step (per stage `t`), raw form.** Under the M2 clauses, the stage
residual `(W − μ)·ε` (with `W` bounded `H_{a_t}`-measurable, `ε ∈ B(s_{t+1} | s_t, a_t)` and
`μ = E[W | s_t, a_t]`) is orthogonal to every element of every block of `T_M2`. -/
theorem stage_resid_perp_raw [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {t : ℕ}
    (ht : t ≤ T) {W ε μ : Ω → ℝ} {c : ℝ} (hW : StronglyMeasurable[Ha σS σA t] W)
    (hWb : ∀ᵐ ω ∂P, |W ω| ≤ c) (hε : IsBlk P (σS t ⊔ σA t) (σS (t + 1)) ε)
    (hμ : StronglyMeasurable[σS t ⊔ σA t] μ) (hWμ : P[W | σS t ⊔ σA t] =ᵐ[P] μ) :
    (∀ g, IsBlk P ⊥ (σS 0) g → ∫ ω, (W ω - μ ω) * ε ω * g ω ∂P = 0) ∧
    (∀ k ≤ T, ∀ g, IsBlk P (σS k) (σA k) g → ∫ ω, (W ω - μ ω) * ε ω * g ω ∂P = 0) ∧
    (∀ k ≤ T, ∀ g, IsBlk P (σS k ⊔ σA k) (σS (k + 1)) g →
      ∫ ω, (W ω - μ ω) * ε ω * g ω ∂P = 0) := by
  obtain ⟨hr2, hrm, hrHa, hrK⟩ := h.stage_resid_facts ht hW hWb hε hμ hWμ
  refine ⟨fun g hg => ?_, fun k hk g hg => ?_, fun k hk g hg => ?_⟩
  · -- `g(s₀)` is `H_{a_t}`-measurable and `r` is centred given `H_{a_t}`
    exact integral_mul_eq_zero_of_condExp' (h.Ha_le t)
      (hg.meas.mono ((S0_le_Hs σS σA t).trans (Hs_le_Ha σS σA t))) hg.memLp hr2 hrHa
  · rcases le_or_gt k t with hkt | hkt
    · -- earlier policy block: `g` is `H_{a_t}`-measurable
      exact integral_mul_eq_zero_of_condExp' (h.Ha_le t)
        (hg.meas.mono ((SA_le_Ha σS σA k).trans (Ha_mono σS σA hkt))) hg.memLp hr2 hrHa
    · -- later policy block: `r` is `H_{s_k}`-measurable and `g` is centred given `H_{s_k}`
      exact integral_mul_eq_zero_of_condExp (h.Hs_le k)
        (hrm.mono (Hs_mono σS σA (Nat.succ_le_of_lt hkt))) hr2 hg.memLp (h.blkA_hist hk hg)
  · rcases lt_trichotomy k t with hkt | rfl | hkt
    · -- earlier transition block: `g` is `H_{s_{k+1}} ⊆ H_{a_t}`-measurable
      exact integral_mul_eq_zero_of_condExp' (h.Ha_le t)
        (hg.meas.mono (((SAS_le_Hs_succ σS σA k).trans
          (Hs_mono σS σA (Nat.succ_le_of_lt hkt))).trans (Hs_le_Ha σS σA t))) hg.memLp hr2 hrHa
    · -- THE SAME BLOCK: `g` is `(s_t, a_t, s_{t+1})`-measurable, `r` centred given it (ci_drop)
      exact integral_mul_eq_zero_of_condExp' (h.SAS_le k) hg.meas hg.memLp hr2 hrK
    · -- later transition block: `r` is `H_{a_k}`-measurable, `g` centred given `H_{a_k}`
      exact integral_mul_eq_zero_of_condExp (h.Ha_le k)
        (hrm.mono ((Hs_mono σS σA (Nat.succ_le_of_lt hkt)).trans (Hs_le_Ha σS σA k))) hr2
        hg.memLp (h.blkN_hist hk hg)

/-- **THE projection step (per stage `t`), `L²₀` form: `stage_resid_perp`.** The stage
residual `(W − μ_t)·ε_t` lies in `T_M2ᗮ`. DERIVED from the M2 clauses (policy clauses at later
stages, the transition/emission clause at stage `t` via `ci_drop`, and the transition clauses at
the other stages); nothing about the residual, a candidate, or `T_M2` is assumed. -/
theorem stage_resid_perp [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {t : ℕ}
    (ht : t ≤ T) {W ε μ : Ω → ℝ} {c : ℝ} (hW : StronglyMeasurable[Ha σS σA t] W)
    (hWb : ∀ᵐ ω ∂P, |W ω| ≤ c) (hε : IsBlk P (σS t ⊔ σA t) (σS (t + 1)) ε)
    (hμ : StronglyMeasurable[σS t ⊔ σA t] μ) (hWμ : P[W | σS t ⊔ σA t] =ᵐ[P] μ) :
    RepIn (tangentM2 P T σS σA)ᗮ (fun ω => (W ω - μ ω) * ε ω) := by
  obtain ⟨hr2, _, hrHa, _⟩ := h.stage_resid_facts ht hW hWb hε hμ hWμ
  obtain ⟨hS0, hA, hN⟩ := h.stage_resid_perp_raw ht hW hWb hε hμ hWμ
  have hr0 : ∫ ω, (W ω - μ ω) * ε ω ∂P = 0 := by
    rw [← integral_condExp (h.Ha_le t), integral_congr_ae hrHa]
    simp
  let x : ↥(L2ZeroMean P) := (⟨_, hr2, hr0⟩ : CandidateIF P).toL2ZeroMean
  have hx : ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] fun ω => (W ω - μ ω) * ε ω :=
    CandidateIF.coeFn_toL2ZeroMean _
  refine ⟨x, ?_, hx⟩
  refine mem_orth_sup (mem_orth_sup ?_ ?_) ?_
  · exact mem_orth_Blk hx hS0
  · exact mem_orth_iSup_range (T + 1) fun k hk =>
      mem_orth_Blk hx (hA k (Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)))
  · exact mem_orth_iSup_range (T + 1) fun k hk =>
      mem_orth_Blk hx (hN k (Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)))

end MarkovMDP

end MDP

/-! ## §5 The policy value on an M2 law: Theorem 1's representer projects onto Theorem 3

Terminal reward only (`r_0 = … = r_{T-1} ≡ 0`, `r_T = v_{T+1}`). Bindings, all in Kallus and Uehara's
Markov form (JMLR p. 4, Table 4 / Eq. (5)):
* `q_t = E[v_{t+1} | s_t, a_t]` (`= E_{π^e}[r_T | s_t, a_t]`, Kallus and Uehara's `q_t`),
* `v_t = E[η_t · v_{t+1} | s_t]` (`= E_{π^e}[q_t | s_t]`, integrable binding form),
* `μ_t = E[λ_t | s_t, a_t]` (Table 4's definition of the marginal density ratio).
`MDPValueLaw.q_hist` and `MDPValueLaw.v_hist` show that on M2 these ARE the full-history (M1)
nuisances `E[v_{t+1} | H_{a_t}]` and `E[η_t v_{t+1} | H_{s_t}]`, so the representer below is the
compiled M1 derivative evaluated on the law. -/

section Value

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- `λ_t = ∏_{k ≤ t} η_k` (JMLR p. 4; index as corrected by Remark 8, p. 12). -/
noncomputable def lam (η : ℕ → Ω → ℝ) (t : ℕ) : Ω → ℝ :=
  fun ω => ∏ k ∈ Finset.range (t + 1), η k ω

theorem lam_zero (η : ℕ → Ω → ℝ) : lam η 0 = η 0 := by
  funext ω
  simp [lam]

theorem lam_succ (η : ℕ → Ω → ℝ) (t : ℕ) :
    lam η (t + 1) = fun ω => lam η t ω * η (t + 1) ω := by
  funext ω
  simp [lam, Finset.prod_range_succ]

/-- **An M2 law with the policy-value nuisances bound.** `η_t` is the action density ratio
`π^e_t(a_t | s_t)/π^b_t(a_t | s_t)` (bounded: Assumption 1's η-clause), `v (T+1)` the terminal
reward (square integrable: implied by Assumption 2). No field mentions a candidate, an influence
function, an efficiency claim or a tangent-space membership. -/
structure MDPValueLaw (P : Measure[m₀] Ω) (T : ℕ) (σS σA : ℕ → MeasurableSpace Ω)
    (η q v μ : ℕ → Ω → ℝ) (C : ℝ) : Prop extends MarkovMDP P T σS σA where
  η_meas : ∀ t ≤ T, StronglyMeasurable[σS t ⊔ σA t] (η t)
  η_bdd : ∀ t ≤ T, ∀ ω, 0 ≤ η t ω ∧ η t ω ≤ C
  q_meas : ∀ t ≤ T, StronglyMeasurable[σS t ⊔ σA t] (q t)
  v_meas : ∀ t ≤ T + 1, StronglyMeasurable[σS t] (v t)
  μ_meas : ∀ t ≤ T, StronglyMeasurable[σS t ⊔ σA t] (μ t)
  outcome_L2 : MemLp (v (T + 1)) 2 P
  nuis_q : ∀ t ≤ T, P[v (t + 1) | σS t ⊔ σA t] =ᵐ[P] q t
  nuis_v : ∀ t ≤ T, P[fun ω => η t ω * v (t + 1) ω | σS t] =ᵐ[P] v t
  nuis_μ : ∀ t ≤ T, P[lam η t | σS t ⊔ σA t] =ᵐ[P] μ t

/-- **Theorem 1's function plus `Ψ`** (the compiled derivative's representer, uncentred), terminal
reward: `v₀ + Σ_{t ≤ T} λ_t (v_{t+1} − q_t)`. -/
noncomputable def hRepr (T : ℕ) (η q v : ℕ → Ω → ℝ) : Ω → ℝ :=
  fun ω => v 0 ω + ∑ t ∈ Finset.range (T + 1), lam η t ω * (v (t + 1) ω - q t ω)

/-- **Theorem 3's function** (JMLR Eq. (3), terminal reward):
`−Ψ + v₀ + Σ_{t ≤ T} μ_t (v_{t+1} − q_t)` with `Ψ = E[v₀]`. -/
noncomputable def phi3Raw (P : Measure[m₀] Ω) (T : ℕ) (q v μ : ℕ → Ω → ℝ) : Ω → ℝ :=
  fun ω => v 0 ω - (∫ ω', v 0 ω' ∂P)
    + ∑ t ∈ Finset.range (T + 1), μ t ω * (v (t + 1) ω - q t ω)

/-- **Theorem 1's function** (JMLR Eq. (1), terminal reward): `hRepr − Ψ`. -/
noncomputable def phi1Raw (P : Measure[m₀] Ω) (T : ℕ) (η q v : ℕ → Ω → ℝ) : Ω → ℝ :=
  fun ω => hRepr T η q v ω - ∫ ω', v 0 ω' ∂P

/-- `⟪φ, g⟫ = ⟪h, g⟫` on `L²₀` when `φ = h − E h` (restated from `Projection.lean`). -/
theorem candidate_coe_of_centred [IsProbabilityMeasure P] {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P)
    (φ : CandidateIF P) (hform : ∀ ω, φ.raw ω = hRaw ω - ∫ ω', hRaw ω' ∂P) :
    ((φ.toL2ZeroMean : Lp ℝ 2 P)) = hh.toLp hRaw - (∫ ω, hRaw ω ∂P) • oneL2 P := by
  have h : ((φ.toL2ZeroMean : Lp ℝ 2 P)) = φ.memLp2.toLp φ.raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := φ.memLp2.coeFn_toLp
  have h2 := hh.coeFn_toLp
  have h3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have h4 := Lp.coeFn_sub (hh.toLp hRaw) ((∫ ω, hRaw ω ∂P) • oneL2 P)
  have h5 := Lp.coeFn_smul (∫ ω, hRaw ω ∂P) (oneL2 P)
  filter_upwards [h1, h2, h3, h4, h5] with ω e1 e2 e3 e4 e5
  simp only [e4, e5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [e1, e2]
  simp only [oneL2]
  rw [e3, hform ω]
  ring

theorem inner_centred_eq [IsProbabilityMeasure P] {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P)
    (φ : CandidateIF P) (hform : ∀ ω, φ.raw ω = hRaw ω - ∫ ω', hRaw ω' ∂P)
    (g : ↥(L2ZeroMean P)) :
    ⟪φ.toL2ZeroMean, g⟫_ℝ = ⟪hh.toLp hRaw, (g : Lp ℝ 2 P)⟫_ℝ := by
  have hg : integralL2 P ((g : Lp ℝ 2 P)) = 0 := LinearMap.mem_ker.1 g.property
  have hcast : ⟪φ.toL2ZeroMean, g⟫_ℝ
      = ⟪((φ.toL2ZeroMean : Lp ℝ 2 P)), ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ := rfl
  rw [hcast, candidate_coe_of_centred hh φ hform]
  have hs : ⟪hh.toLp hRaw - (∫ ω, hRaw ω ∂P) • oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ
      = ⟪hh.toLp hRaw, (g : Lp ℝ 2 P)⟫_ℝ
        - ⟪(∫ ω, hRaw ω ∂P) • oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ := inner_sub_left _ _ _
  rw [hs]
  have hsm : ⟪(∫ ω, hRaw ω ∂P) • oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ
      = (∫ ω, hRaw ω ∂P) * ⟪oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ := real_inner_smul_left _ _ _
  rw [hsm]
  have hone : (⟪oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ : ℝ) = integralL2 P ((g : Lp ℝ 2 P)) := rfl
  rw [hone, hg]
  ring

namespace MDPValueLaw

variable {T : ℕ} {σS σA : ℕ → MeasurableSpace Ω} {η q v μ : ℕ → Ω → ℝ} {C : ℝ}

theorem η_abs (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ} (ht : t ≤ T) (ω : Ω) :
    |η t ω| ≤ C := by
  rw [abs_of_nonneg (h.η_bdd t ht ω).1]
  exact (h.η_bdd t ht ω).2

theorem lam_sm (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ} (ht : t ≤ T) :
    StronglyMeasurable[Ha σS σA t] (lam η t) := by
  unfold lam
  refine Finset.stronglyMeasurable_fun_prod (Finset.range (t + 1)) fun k hk => ?_
  have hk' : k ≤ t := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
  exact (h.η_meas k (hk'.trans ht)).mono ((SA_le_Ha σS σA k).trans (Ha_mono σS σA hk'))

theorem lam_bdd (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ} (ht : t ≤ T) (ω : Ω) :
    0 ≤ lam η t ω ∧ lam η t ω ≤ C ^ (t + 1) := by
  have hkT : ∀ k ∈ Finset.range (t + 1), k ≤ T := fun k hk =>
    (Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)).trans ht
  refine ⟨Finset.prod_nonneg fun k hk => (h.η_bdd k (hkT k hk) ω).1, ?_⟩
  calc lam η t ω = ∏ k ∈ Finset.range (t + 1), η k ω := rfl
    _ ≤ ∏ _k ∈ Finset.range (t + 1), C :=
        Finset.prod_le_prod (fun k hk => (h.η_bdd k (hkT k hk) ω).1)
          (fun k hk => (h.η_bdd k (hkT k hk) ω).2)
    _ = C ^ (t + 1) := by simp

theorem lam_abs (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ} (ht : t ≤ T) :
    ∀ᵐ ω ∂P, |lam η t ω| ≤ C ^ (t + 1) :=
  Filter.Eventually.of_forall fun ω => by
    rw [abs_of_nonneg (h.lam_bdd ht ω).1]
    exact (h.lam_bdd ht ω).2

theorem lam_integrable [IsFiniteMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) : Integrable (lam η t) P :=
  Integrable.of_bound ((h.lam_sm ht).mono (h.toMarkovMDP.Ha_le t)).aestronglyMeasurable
    (C ^ (t + 1)) ((h.lam_abs ht).mono fun ω hω => by rwa [Real.norm_eq_abs])

theorem lam_memLp [IsFiniteMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) : MemLp (lam η t) 2 P :=
  memLp2_of_bounded ((h.lam_sm ht).mono (h.toMarkovMDP.Ha_le t)).aestronglyMeasurable
    (h.lam_abs ht)

/-- **Assumption 1's μ-clause, DERIVED** (not assumed): `0 ≤ μ_t ≤ C^{t+1}` a.s. -/
theorem μ_bdd [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) : ∀ᵐ ω ∂P, 0 ≤ μ t ω ∧ μ t ω ≤ C ^ (t + 1) := by
  have hle : P[lam η t | σS t ⊔ σA t] ≤ᵐ[P] P[fun _ => C ^ (t + 1) | σS t ⊔ σA t] :=
    condExp_mono (h.lam_integrable ht) (integrable_const _)
      (Filter.Eventually.of_forall fun ω => (h.lam_bdd ht ω).2)
  have hnn : 0 ≤ᵐ[P] P[lam η t | σS t ⊔ σA t] :=
    condExp_nonneg (Filter.Eventually.of_forall fun ω => (h.lam_bdd ht ω).1)
  rw [condExp_const (h.toMarkovMDP.SA_le t)] at hle
  filter_upwards [hle, hnn, h.nuis_μ t ht] with ω h1 h2 h3
  rw [← h3]
  exact ⟨h2, h1⟩

theorem μ_abs [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) : ∀ᵐ ω ∂P, |μ t ω| ≤ C ^ (t + 1) := by
  filter_upwards [h.μ_bdd ht] with ω hω
  rw [abs_of_nonneg hω.1]
  exact hω.2

/-- The values are square integrable (downward induction from `v_{T+1} = r_T ∈ L²`). -/
theorem v_memLp [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    ∀ t ≤ T + 1, MemLp (v t) 2 P := by
  have key : ∀ k, k ≤ T + 1 → MemLp (v (T + 1 - k)) 2 P := by
    intro k
    induction k with
    | zero =>
      intro _
      rw [Nat.sub_zero]
      exact h.outcome_L2
    | succ k ih =>
      intro hk
      have ht : T + 1 - (k + 1) ≤ T := by omega
      have he : T + 1 - (k + 1) + 1 = T + 1 - k := by omega
      have hprev : MemLp (v (T + 1 - (k + 1) + 1)) 2 P := by
        rw [he]
        exact ih (by omega)
      have hprod : MemLp (fun ω => η (T + 1 - (k + 1)) ω * v (T + 1 - (k + 1) + 1) ω) 2 P :=
        memLp2_mul_of_bounded
          (((h.η_meas _ ht).mono (h.toMarkovMDP.SA_le _)).aestronglyMeasurable)
          (Filter.Eventually.of_forall (h.η_abs ht)) hprev
      exact MemLp.ae_eq (h.nuis_v _ ht) (hprod.condExp (m := σS (T + 1 - (k + 1))))
  intro t ht
  have := key (T + 1 - t) (by omega)
  rwa [show T + 1 - (T + 1 - t) = t by omega] at this

theorem q_memLp [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) : MemLp (q t) 2 P :=
  MemLp.ae_eq (h.nuis_q t ht) ((h.v_memLp (t + 1) (by omega)).condExp (m := σS t ⊔ σA t))

/-- The stage residual `ε_t = v_{t+1} − q_t` is in `B(s_{t+1} | s_t, a_t)`. -/
theorem eps_blk [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) : IsBlk P (σS t ⊔ σA t) (σS (t + 1)) (fun ω => v (t + 1) ω - q t ω) :=
  isBlk_sub_condExp (h.toMarkovMDP.SA_le t) ((h.v_meas (t + 1) (by omega)).mono le_sup_right)
    (h.v_memLp (t + 1) (by omega)) (h.q_meas t ht) (h.nuis_q t ht)

/-- Theorem 3's stage term `μ_t ε_t` is in `B(s_{t+1} | s_t, a_t)`. -/
theorem stage_blk [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) :
    IsBlk P (σS t ⊔ σA t) (σS (t + 1)) (fun ω => μ t ω * (v (t + 1) ω - q t ω)) :=
  (h.eps_blk ht).mul_left (h.toMarkovMDP.SA_le t) (h.μ_meas t ht) (h.μ_abs ht)

/-- `v₀ − Ψ` is in `B(s₀)`. -/
theorem v0_blk [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    IsBlk P ⊥ (σS 0) (fun ω => v 0 ω - ∫ ω', v 0 ω' ∂P) where
  meas := by
    have h1 : StronglyMeasurable[(⊥ : MeasurableSpace Ω) ⊔ σS 0] (v 0) :=
      (h.v_meas 0 (Nat.zero_le _)).mono le_sup_right
    exact h1.sub stronglyMeasurable_const
  memLp := (h.v_memLp 0 (Nat.zero_le _)).sub (memLp_const _)
  centred := by
    rw [condExp_bot]
    refine Filter.Eventually.of_forall fun ω => ?_
    have hi : Integrable (v 0) P := (h.v_memLp 0 (Nat.zero_le _)).integrable (by norm_num)
    simp only [Pi.zero_apply]
    rw [integral_sub hi (integrable_const _)]
    simp

theorem lam_eps_memLp [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) : MemLp (fun ω => lam η t ω * (v (t + 1) ω - q t ω)) 2 P :=
  memLp2_mul_of_bounded ((h.lam_sm ht).mono (h.toMarkovMDP.Ha_le t)).aestronglyMeasurable
    (h.lam_abs ht) (h.eps_blk ht).memLp

/-- `E[λ_t ε_t] = 0` (Markov transition/emission clause: `E[ε_t | H_{a_t}] = 0`). -/
theorem lam_eps_mean_zero [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C)
    {t : ℕ} (ht : t ≤ T) : ∫ ω, lam η t ω * (v (t + 1) ω - q t ω) ∂P = 0 :=
  integral_mul_eq_zero_of_condExp (h.toMarkovMDP.Ha_le t) (h.lam_sm ht) (h.lam_memLp ht)
    (h.eps_blk ht).memLp (h.toMarkovMDP.blkN_hist ht (h.eps_blk ht))

theorem hRepr_memLp [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    MemLp (hRepr T η q v) 2 P := by
  have h1 := (h.v_memLp 0 (Nat.zero_le _)).add
    (memLp_finset_sum (f := fun t ω => lam η t ω * (v (t + 1) ω - q t ω)) (Finset.range (T + 1))
      fun t ht => h.lam_eps_memLp (Nat.lt_succ_iff.mp (Finset.mem_range.mp ht)))
  exact h1

/-- **The centring constant**: `E[hRepr] = E[v₀] = Ψ`. -/
theorem hRepr_integral [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    ∫ ω, hRepr T η q v ω ∂P = ∫ ω, v 0 ω ∂P := by
  have hv0 : Integrable (v 0) P := (h.v_memLp 0 (Nat.zero_le _)).integrable (by norm_num)
  have hint : ∀ t ∈ Finset.range (T + 1),
      Integrable (fun ω => lam η t ω * (v (t + 1) ω - q t ω)) P := fun t ht =>
    (h.lam_eps_memLp (Nat.lt_succ_iff.mp (Finset.mem_range.mp ht))).integrable (by norm_num)
  unfold hRepr
  rw [integral_add hv0 (integrable_finset_sum _ hint), integral_finset_sum _ hint,
    Finset.sum_eq_zero fun t ht =>
      h.lam_eps_mean_zero (Nat.lt_succ_iff.mp (Finset.mem_range.mp ht))]
  simp

theorem phi3_memLp [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    MemLp (phi3Raw P T q v μ) 2 P := by
  have h1 := h.v0_blk.memLp.add
    (memLp_finset_sum (f := fun t ω => μ t ω * (v (t + 1) ω - q t ω)) (Finset.range (T + 1))
      fun t ht => (h.stage_blk (Nat.lt_succ_iff.mp (Finset.mem_range.mp ht))).memLp)
  exact h1

theorem phi3_mean_zero [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    ∫ ω, phi3Raw P T q v μ ω ∂P = 0 := by
  have h1 : Integrable (fun ω => v 0 ω - ∫ ω', v 0 ω' ∂P) P := h.v0_blk.integrable
  have h2 : ∀ t ∈ Finset.range (T + 1),
      Integrable (fun ω => μ t ω * (v (t + 1) ω - q t ω)) P := fun t ht =>
    (h.stage_blk (Nat.lt_succ_iff.mp (Finset.mem_range.mp ht))).integrable
  unfold phi3Raw
  rw [integral_add h1 (integrable_finset_sum _ h2), integral_finset_sum _ h2,
    h.v0_blk.integral_eq_zero bot_le,
    Finset.sum_eq_zero fun t ht =>
      (h.stage_blk (Nat.lt_succ_iff.mp (Finset.mem_range.mp ht))).integral_eq_zero
        (h.toMarkovMDP.SA_le t)]
  simp

theorem phi1_memLp [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    MemLp (phi1Raw P T η q v) 2 P :=
  h.hRepr_memLp.sub (memLp_const _)

theorem phi1_mean_zero [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    ∫ ω, phi1Raw P T η q v ω ∂P = 0 := by
  unfold phi1Raw
  rw [integral_sub (h.hRepr_memLp.integrable (by norm_num)) (integrable_const _),
    h.hRepr_integral]
  simp

/-- Theorem 3's function as a candidate in `L²₀(P)`. -/
noncomputable def cand3 [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    CandidateIF P :=
  ⟨phi3Raw P T q v μ, h.phi3_memLp, h.phi3_mean_zero⟩

/-- Theorem 1's function (the non-Markov EIF) as a candidate in `L²₀(P)`. -/
noncomputable def cand1 [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    CandidateIF P :=
  ⟨phi1Raw P T η q v, h.phi1_memLp, h.phi1_mean_zero⟩

/-- **The pathwise derivative** `dψ(g) = ⟪hRepr, g⟫` — the compiled (M1) derivative's
representer, restricted to a tangent space `K`. -/
noncomputable def derivCLM [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C)
    (K : Submodule ℝ ↥(L2ZeroMean P)) : ↥K →L[ℝ] ℝ :=
  (innerSL ℝ (h.hRepr_memLp.toLp (hRepr T η q v))).comp
    ((L2ZeroMean P).subtypeL.comp K.subtypeL)

theorem derivCLM_apply [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C)
    (K : Submodule ℝ ↥(L2ZeroMean P)) (g : ↥K) :
    h.derivCLM K g = ⟪h.hRepr_memLp.toLp (hRepr T η q v), ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ := by
  simp only [derivCLM, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

theorem phi1_sub_phi3 (ω : Ω) :
    phi1Raw P T η q v ω - phi3Raw P T q v μ ω
      = ∑ t ∈ Finset.range (T + 1), (lam η t ω - μ t ω) * (v (t + 1) ω - q t ω) := by
  have hs : ∑ t ∈ Finset.range (T + 1), (lam η t ω - μ t ω) * (v (t + 1) ω - q t ω)
      = ∑ t ∈ Finset.range (T + 1), lam η t ω * (v (t + 1) ω - q t ω)
        - ∑ t ∈ Finset.range (T + 1), μ t ω * (v (t + 1) ω - q t ω) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    ring
  rw [hs]
  simp only [phi1Raw, phi3Raw, hRepr]
  ring

theorem blkS0_le_tangent [IsProbabilityMeasure P] :
    blkS0 P σS ≤ tangentM2 P T σS σA := by
  unfold tangentM2
  exact le_sup_left.trans le_sup_left

theorem blkA_le_tangent [IsProbabilityMeasure P] {t : ℕ} (ht : t ≤ T) :
    blkA P σS σA t ≤ tangentM2 P T σS σA := by
  unfold tangentM2
  exact (le_iSup₂_of_le (f := fun t (_ : t ∈ Finset.range (T + 1)) => blkA P σS σA t) t
    (Finset.mem_range.2 (Nat.lt_succ_of_le ht)) le_rfl).trans (le_sup_right.trans le_sup_left)

theorem blkN_le_tangent [IsProbabilityMeasure P] {t : ℕ} (ht : t ≤ T) :
    blkN P σS σA t ≤ tangentM2 P T σS σA := by
  unfold tangentM2
  exact (le_iSup₂_of_le (f := fun t (_ : t ∈ Finset.range (T + 1)) => blkN P σS σA t) t
    (Finset.mem_range.2 (Nat.lt_succ_of_le ht)) le_rfl).trans le_sup_right

/-- **`phi3_mem`: Theorem 3's function lies in `T_M2`** (block by block: `v₀ − Ψ ∈ B(s₀)`,
`μ_t ε_t ∈ B(s_{t+1} | s_t, a_t)`). -/
theorem cand3_mem [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    (h.cand3).toL2ZeroMean ∈ tangentM2 P T σS σA := by
  apply CandidateIF_mem_of_repIn
  have hA : RepIn (tangentM2 P T σS σA) (fun ω => v 0 ω - ∫ ω', v 0 ω' ∂P) :=
    (h.v0_blk.repIn bot_le).mono blkS0_le_tangent
  have hB : RepIn (tangentM2 P T σS σA)
      (fun ω => ∑ t ∈ Finset.range (T + 1), μ t ω * (v (t + 1) ω - q t ω)) := by
    refine RepIn.sum (Finset.range (T + 1)) fun t ht => ?_
    have ht' : t ≤ T := Nat.lt_succ_iff.mp (Finset.mem_range.mp ht)
    exact ((h.stage_blk ht').repIn (h.toMarkovMDP.SA_le t)).mono (blkN_le_tangent ht')
  exact hA.add hB

/-- **`resid_perp`: `φ1 − φ3 = Σ_{t ≤ T} (λ_t − μ_t) ε_t ∈ T_M2ᗮ`** — the sum of the per-stage
projection steps `stage_resid_perp`, each DERIVED from the M2 clauses. -/
theorem resid_mem_orth [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    (h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean ∈ (tangentM2 P T σS σA)ᗮ := by
  have hR : RepIn (tangentM2 P T σS σA)ᗮ (fun ω => ∑ t ∈ Finset.range (T + 1),
      (lam η t ω - μ t ω) * (v (t + 1) ω - q t ω)) := by
    refine RepIn.sum (Finset.range (T + 1)) fun t ht => ?_
    have ht' : t ≤ T := Nat.lt_succ_iff.mp (Finset.mem_range.mp ht)
    exact h.toMarkovMDP.stage_resid_perp ht' (h.lam_sm ht') (h.lam_abs ht') (h.eps_blk ht')
      (h.μ_meas t ht') (h.nuis_μ t ht')
  obtain ⟨x, hx, hxf⟩ := hR
  have heq : (h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean = x := by
    apply Subtype.ext
    apply Lp.ext
    have e1 := CandidateIF.coeFn_toL2ZeroMean (h.cand1)
    have e2 := CandidateIF.coeFn_toL2ZeroMean (h.cand3)
    have e3 := Lp.coeFn_sub ((h.cand1).toL2ZeroMean : Lp ℝ 2 P)
      ((h.cand3).toL2ZeroMean : Lp ℝ 2 P)
    filter_upwards [e1, e2, e3, hxf] with ω f1 f2 f3 f4
    simp only [Submodule.coe_sub] at f3 ⊢
    rw [f3, Pi.sub_apply, f1, f2, f4]
    exact phi1_sub_phi3 ω
  rw [heq]
  exact hx

theorem inner_cand1 [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C)
    (g : ↥(L2ZeroMean P)) :
    ⟪(h.cand1).toL2ZeroMean, g⟫_ℝ = ⟪h.hRepr_memLp.toLp (hRepr T η q v), (g : Lp ℝ 2 P)⟫_ℝ := by
  refine inner_centred_eq h.hRepr_memLp (h.cand1) (fun ω => ?_) g
  show hRepr T η q v ω - ∫ ω', v 0 ω' ∂P = hRepr T η q v ω - ∫ ω', hRepr T η q v ω' ∂P
  rw [h.hRepr_integral]

/-- **Theorem 1's function is an influence function on `T_M2`** (it represents the compiled
derivative on every model-preserving direction) — but, by `cand1_not_mem`-type witnesses, it is
not in `T_M2` in general. -/
theorem cand1_isIF [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    Pathwise.IsInfluenceFunction P (tangentM2 P T σS σA) (h.derivCLM (tangentM2 P T σS σA))
      (h.cand1).toL2ZeroMean := by
  intro g
  rw [h.inner_cand1, h.derivCLM_apply]

/-- **HEADLINE (generic horizon): Theorem 3's function is the efficient influence function of
`dψ = ⟪hRepr, ·⟫` on `T_M2`**, via StatLean's `EIF.candidate_isEIF_of_membership`. -/
theorem isEIF [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    Pathwise.IsEfficientInfluenceFunction P (tangentM2 P T σS σA)
      (h.derivCLM (tangentM2 P T σS σA)) (h.cand3).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_membership ?_ h.cand3_mem
  intro g
  have hperp : ⟪(h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean,
      (g : ↥(L2ZeroMean P))⟫_ℝ = 0 :=
    Submodule.inner_left_of_mem_orthogonal g.2 h.resid_mem_orth
  have hsub : ⟪(h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
      = ⟪(h.cand1).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
        - ⟪(h.cand3).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ :=
    inner_sub_left _ _ _
  have h1 : ⟪(h.cand1).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
      = h.derivCLM (tangentM2 P T σS σA) g := h.cand1_isIF g
  have key : ⟪(h.cand3).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
      = ⟪(h.cand1).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ := by linarith
  exact key.trans h1

/-- **`projection_char`**: `φ3 ∈ T_M2` and `φ1 − φ3 ∈ T_M2ᗮ`. -/
theorem projection_char [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    (h.cand3).toL2ZeroMean ∈ tangentM2 P T σS σA ∧
      (h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean ∈ (tangentM2 P T σS σA)ᗮ :=
  ⟨h.cand3_mem, h.resid_mem_orth⟩

/-- When `T_M2` admits an orthogonal projection, `Π_{T_M2} φ1 = φ3` (JMLR Remark 6). -/
theorem starProjection_eq [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C)
    [(tangentM2 P T σS σA).HasOrthogonalProjection] :
    (tangentM2 P T σS σA).starProjection (h.cand1).toL2ZeroMean = (h.cand3).toL2ZeroMean :=
  Submodule.eq_starProjection_of_mem_orthogonal h.cand3_mem h.resid_mem_orth

/-- **`var_le`**: `‖φ3‖ ≤ ‖φ1‖` (Theorem 4's inequality; StatLean's `efficient_bound_eq_sqNorm`). -/
theorem var_le [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    ‖(h.cand3).toL2ZeroMean‖ ≤ ‖(h.cand1).toL2ZeroMean‖ :=
  EIF.efficient_bound_eq_sqNorm h.isEIF h.cand1_isIF

/-- **The variance gap is the squared norm of the projected-away residual** (Pythagoras):
`‖φ1‖² = ‖φ3‖² + ‖φ1 − φ3‖²`, with `φ1 − φ3 = Σ_t (λ_t − μ_t) ε_t`. This is the corrected form of
Theorem 4's strictness: the inequality is strict iff that residual is non-zero in `L²`. -/
theorem pythagoras [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    ‖(h.cand1).toL2ZeroMean‖ ^ 2 = ‖(h.cand3).toL2ZeroMean‖ ^ 2
      + ‖(h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean‖ ^ 2 := by
  have hperp : ⟪(h.cand3).toL2ZeroMean,
      (h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean⟫_ℝ = 0 :=
    Submodule.inner_right_of_mem_orthogonal h.cand3_mem h.resid_mem_orth
  have hsum : (h.cand3).toL2ZeroMean + ((h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean)
      = (h.cand1).toL2ZeroMean := by abel
  have := norm_add_sq_real (h.cand3).toL2ZeroMean
    ((h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean)
  rw [hperp, mul_zero, add_zero, hsum] at this
  exact this

/-- `μ₀ = η₀` a.s. (`λ₀ = η₀` is already `(s₀, a₀)`-measurable). -/
theorem μ_zero [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    μ 0 =ᵐ[P] η 0 := by
  have hint : Integrable (lam η 0) P := h.lam_integrable (Nat.zero_le _)
  have hsm : StronglyMeasurable[σS 0 ⊔ σA 0] (lam η 0) := by
    rw [lam_zero]
    exact h.η_meas 0 (Nat.zero_le _)
  have h1 : P[lam η 0 | σS 0 ⊔ σA 0] = lam η 0 :=
    condExp_of_stronglyMeasurable (h.toMarkovMDP.SA_le 0) hsm hint
  have h2 := h.nuis_μ 0 (Nat.zero_le _)
  rw [h1, lam_zero] at h2
  exact h2.symm

/-- **Bridge to the full-history (M1) bindings, part 1:** on M2,
`E[v_{t+1} | H_{a_t}] = q_t` (the transition/emission clause). -/
theorem q_hist [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) : P[v (t + 1) | Ha σS σA t] =ᵐ[P] q t :=
  (condExp_eq_of_markov (SA_le_Ha σS σA t) (h.toMarkovMDP.Ha_le t) (h.toMarkovMDP.S_le (t + 1))
    (h.transition t ht) ((h.v_meas (t + 1) (by omega)).mono le_sup_right)
    ((h.v_memLp (t + 1) (by omega)).integrable (by norm_num))).trans (h.nuis_q t ht)

theorem eta_v_memLp [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) : MemLp (fun ω => η t ω * v (t + 1) ω) 2 P :=
  memLp2_mul_of_bounded (((h.η_meas t ht).mono (h.toMarkovMDP.SA_le t)).aestronglyMeasurable)
    (Filter.Eventually.of_forall (h.η_abs ht)) (h.v_memLp (t + 1) (by omega))

theorem eta_v_sm (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ} (ht : t ≤ T) :
    StronglyMeasurable[σS t ⊔ σA t ⊔ σS (t + 1)] (fun ω => η t ω * v (t + 1) ω) :=
  ((h.η_meas t ht).mono le_sup_left).mul ((h.v_meas (t + 1) (by omega)).mono le_sup_right)

/-- **Bridge to the full-history (M1) bindings, part 2:** on M2,
`E[η_t v_{t+1} | H_{s_t}] = v_t` (policy and transition clauses of stage `t`). -/
theorem v_hist [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) : P[fun ω => η t ω * v (t + 1) ω | Hs σS σA t] =ᵐ[P] v t :=
  (h.toMarkovMDP.ci_stage ht (h.eta_v_sm ht)
    ((h.eta_v_memLp ht).integrable (by norm_num))).trans (h.nuis_v t ht)

/-- `E[λ_t v_{t+1}] = E[v₀]` for every `t ≤ T` (telescoping through the M2 clauses). -/
theorem integral_lam_v [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    ∀ t ≤ T, ∫ ω, lam η t ω * v (t + 1) ω ∂P = ∫ ω, v 0 ω ∂P := by
  intro t
  induction t with
  | zero =>
    intro _
    rw [lam_zero]
    have e1 : ∫ ω, (P[fun ω => η 0 ω * v (0 + 1) ω | σS 0]) ω ∂P
        = ∫ ω, η 0 ω * v (0 + 1) ω ∂P := integral_condExp (h.toMarkovMDP.S_le 0)
    rw [← e1]
    exact integral_congr_ae (h.nuis_v 0 (Nat.zero_le _))
  | succ t ih =>
    intro ht
    have ht' : t ≤ T := by omega
    have hint : Integrable (fun ω => η (t + 1) ω * v (t + 1 + 1) ω) P :=
      (h.eta_v_memLp ht).integrable (by norm_num)
    calc ∫ ω, lam η (t + 1) ω * v (t + 1 + 1) ω ∂P
        = ∫ ω, lam η t ω * (η (t + 1) ω * v (t + 1 + 1) ω) ∂P := by
          rw [lam_succ]
          congr 1
          funext ω
          ring
      _ = ∫ ω, lam η t ω * (P[fun ω => η (t + 1) ω * v (t + 1 + 1) ω | Hs σS σA (t + 1)]) ω ∂P :=
          integral_bdd_mul_condExp (h.toMarkovMDP.Hs_le (t + 1))
            ((h.lam_sm ht').mono (Ha_le_Hs_succ σS σA t)) (h.lam_abs ht') hint
      _ = ∫ ω, lam η t ω * v (t + 1) ω ∂P := by
          apply integral_congr_ae
          filter_upwards [h.v_hist ht] with ω hω
          rw [hω]
      _ = ∫ ω, v 0 ω ∂P := ih ht'

/-- **The centring constant is the IPW target**: `Ψ = E[v₀] = E[λ_T r_T]` (the lowered
estimand `E_{π^e}[r_T]` by importance weighting). -/
theorem psi_eq_target [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    ∫ ω, v 0 ω ∂P = ∫ ω, lam η T ω * v (T + 1) ω ∂P :=
  (h.integral_lam_v T le_rfl).symm

/-! ### The corrected Theorem 4: the variance gap, stage by stage -/

/-- The stage residual `r_t = (λ_t − μ_t)(v_{t+1} − q_t)` that the projection removes. -/
noncomputable def resid (η q v μ : ℕ → Ω → ℝ) (t : ℕ) : Ω → ℝ :=
  fun ω => (lam η t ω - μ t ω) * (v (t + 1) ω - q t ω)

theorem resid_facts [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {t : ℕ}
    (ht : t ≤ T) :
    MemLp (resid η q v μ t) 2 P ∧ StronglyMeasurable[Hs σS σA (t + 1)] (resid η q v μ t) ∧
      P[resid η q v μ t | Ha σS σA t] =ᵐ[P] 0 :=
  let hf := h.toMarkovMDP.stage_resid_facts ht (h.lam_sm ht) (h.lam_abs ht) (h.eps_blk ht)
    (h.μ_meas t ht) (h.nuis_μ t ht)
  ⟨hf.1, hf.2.1, hf.2.2.1⟩

/-- Residuals of different stages are orthogonal. -/
theorem resid_cross [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) {s t : ℕ}
    (hst : s < t) (ht : t ≤ T) :
    ∫ ω, resid η q v μ s ω * resid η q v μ t ω ∂P = 0 :=
  integral_mul_eq_zero_of_condExp (h.toMarkovMDP.Ha_le t)
    ((h.resid_facts (hst.le.trans ht)).2.1.mono
      ((Hs_mono σS σA (Nat.succ_le_of_lt hst)).trans (Hs_le_Ha σS σA t)))
    (h.resid_facts (hst.le.trans ht)).1 (h.resid_facts ht).1 (h.resid_facts ht).2.2

/-- `E[r_t²] = E[var(λ_t | s_t, a_t) · var(v_{t+1} | s_t, a_t)]` (the transition/emission clause
lets `E[ε_t² | H_{a_t}]` drop the past). -/
theorem integral_resid_sq [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C)
    {t : ℕ} (ht : t ≤ T) :
    ∫ ω, resid η q v μ t ω * resid η q v μ t ω ∂P
      = ∫ ω, (P[fun ω => (lam η t ω - μ t ω) ^ 2 | σS t ⊔ σA t]) ω
          * (P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | σS t ⊔ σA t]) ω ∂P := by
  have hm := h.toMarkovMDP
  have hεb := h.eps_blk ht
  have hμb := h.μ_abs ht
  have hD : StronglyMeasurable[Ha σS σA t] (fun ω => (lam η t ω - μ t ω) ^ 2) :=
    ((h.lam_sm ht).sub ((h.μ_meas t ht).mono (SA_le_Ha σS σA t))).pow 2
  have hDb : ∀ᵐ ω ∂P, |(lam η t ω - μ t ω) ^ 2| ≤ (C ^ (t + 1) + C ^ (t + 1)) ^ 2 := by
    filter_upwards [h.lam_abs ht, hμb] with ω h1 h2
    rw [abs_pow]
    have h3 : |lam η t ω - μ t ω| ≤ C ^ (t + 1) + C ^ (t + 1) :=
      (abs_sub _ _).trans (add_le_add h1 h2)
    exact pow_le_pow_left₀ (abs_nonneg _) h3 2
  have hE2 : Integrable (fun ω => (v (t + 1) ω - q t ω) ^ 2) P := hεb.memLp.integrable_sq
  have hE2m : StronglyMeasurable[σS t ⊔ σA t ⊔ σS (t + 1)]
      (fun ω => (v (t + 1) ω - q t ω) ^ 2) := hεb.meas.pow 2
  have hci : P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | Ha σS σA t]
      =ᵐ[P] P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | σS t ⊔ σA t] :=
    condExp_eq_of_markov (SA_le_Ha σS σA t) (hm.Ha_le t) (hm.S_le (t + 1)) (hm.transition t ht)
      hE2m hE2
  have e0 : ∫ ω, resid η q v μ t ω * resid η q v μ t ω ∂P
      = ∫ ω, (lam η t ω - μ t ω) ^ 2 * (v (t + 1) ω - q t ω) ^ 2 ∂P := by
    congr 1
    funext ω
    simp only [resid]
    ring
  have e1 : ∫ ω, (lam η t ω - μ t ω) ^ 2 * (v (t + 1) ω - q t ω) ^ 2 ∂P
      = ∫ ω, (lam η t ω - μ t ω) ^ 2
          * (P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | Ha σS σA t]) ω ∂P :=
    integral_bdd_mul_condExp (hm.Ha_le t) hD hDb hE2
  have e2 : ∫ ω, (lam η t ω - μ t ω) ^ 2
          * (P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | Ha σS σA t]) ω ∂P
      = ∫ ω, (P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | σS t ⊔ σA t]) ω
          * (lam η t ω - μ t ω) ^ 2 ∂P := by
    apply integral_congr_ae
    filter_upwards [hci] with ω hω
    rw [hω]
    ring
  have e3 : ∫ ω, (P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | σS t ⊔ σA t]) ω
          * (lam η t ω - μ t ω) ^ 2 ∂P
      = ∫ ω, (P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | σS t ⊔ σA t]) ω
          * (P[fun ω => (lam η t ω - μ t ω) ^ 2 | σS t ⊔ σA t]) ω ∂P :=
    integral_mul_condExp_right (hm.SA_le t) stronglyMeasurable_condExp integrable_condExp
      ((hD.mono (hm.Ha_le t)).aestronglyMeasurable) hDb
  have e4 : ∫ ω, (P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | σS t ⊔ σA t]) ω
          * (P[fun ω => (lam η t ω - μ t ω) ^ 2 | σS t ⊔ σA t]) ω ∂P
      = ∫ ω, (P[fun ω => (lam η t ω - μ t ω) ^ 2 | σS t ⊔ σA t]) ω
          * (P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | σS t ⊔ σA t]) ω ∂P := by
    congr 1
    funext ω
    ring
  rw [e0, e1, e2, e3, e4]

/-- **The corrected Theorem 4 (JMLR p. 46, its proof — not its printed statement).**
`‖φ1‖² − ‖φ3‖² = Σ_{t ≤ T} E[var(λ_t | s_t, a_t) · var(v_{t+1} | s_t, a_t)]`, with
`var(λ_t | s_t, a_t) = E[(λ_t − μ_t)² | s_t, a_t]` and
`var(v_{t+1} | s_t, a_t) = E[(v_{t+1} − q_t)² | s_t, a_t]` (`v_{T+1} = r_T`). Hence the efficiency
gain is strict iff some stage has `var(λ_t | s_t, a_t)·var(v_{t+1} | s_t, a_t)` not a.s. zero. -/
theorem gap_formula [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    ‖(h.cand1).toL2ZeroMean‖ ^ 2 - ‖(h.cand3).toL2ZeroMean‖ ^ 2
      = ∑ t ∈ Finset.range (T + 1),
          ∫ ω, (P[fun ω => (lam η t ω - μ t ω) ^ 2 | σS t ⊔ σA t]) ω
            * (P[fun ω => (v (t + 1) ω - q t ω) ^ 2 | σS t ⊔ σA t]) ω ∂P := by
  have hpy := h.pythagoras
  -- `φ1 − φ3` is represented by `Σ_t r_t`
  have hrep : (((h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean : ↥(L2ZeroMean P)) : Ω → ℝ)
      =ᵐ[P] fun ω => ∑ t ∈ Finset.range (T + 1), resid η q v μ t ω := by
    have e1 := CandidateIF.coeFn_toL2ZeroMean (h.cand1)
    have e2 := CandidateIF.coeFn_toL2ZeroMean (h.cand3)
    have e3 := Lp.coeFn_sub ((h.cand1).toL2ZeroMean : Lp ℝ 2 P)
      ((h.cand3).toL2ZeroMean : Lp ℝ 2 P)
    filter_upwards [e1, e2, e3] with ω f1 f2 f3
    simp only [Submodule.coe_sub] at f3 ⊢
    rw [f3, Pi.sub_apply, f1, f2]
    exact phi1_sub_phi3 ω
  have hnorm : ‖(h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean‖ ^ 2
      = ∫ ω, (∑ t ∈ Finset.range (T + 1), resid η q v μ t ω)
          * (∑ t ∈ Finset.range (T + 1), resid η q v μ t ω) ∂P := by
    rw [← real_inner_self_eq_norm_sq, inner_eq_integral_of_rep hrep hrep]
  have hint : ∀ s ∈ Finset.range (T + 1), ∀ t ∈ Finset.range (T + 1),
      Integrable (fun ω => resid η q v μ s ω * resid η q v μ t ω) P := fun s hs t ht =>
    (h.resid_facts (Nat.lt_succ_iff.mp (Finset.mem_range.mp hs))).1.integrable_mul
      (h.resid_facts (Nat.lt_succ_iff.mp (Finset.mem_range.mp ht))).1
  have hexp : ∫ ω, (∑ t ∈ Finset.range (T + 1), resid η q v μ t ω)
          * (∑ t ∈ Finset.range (T + 1), resid η q v μ t ω) ∂P
      = ∑ s ∈ Finset.range (T + 1), ∑ t ∈ Finset.range (T + 1),
          ∫ ω, resid η q v μ s ω * resid η q v μ t ω ∂P := by
    simp_rw [Finset.sum_mul_sum]
    rw [integral_finset_sum _ fun s hs => integrable_finset_sum _ fun t ht => hint s hs t ht]
    refine Finset.sum_congr rfl fun s hs => ?_
    rw [integral_finset_sum _ fun t ht => hint s hs t ht]
  have hdiag : ∀ s ∈ Finset.range (T + 1), ∑ t ∈ Finset.range (T + 1),
      ∫ ω, resid η q v μ s ω * resid η q v μ t ω ∂P
        = ∫ ω, resid η q v μ s ω * resid η q v μ s ω ∂P := by
    intro s hs
    refine Finset.sum_eq_single s (fun t ht hts => ?_) (fun hs' => absurd hs hs')
    have ht' : t ≤ T := Nat.lt_succ_iff.mp (Finset.mem_range.mp ht)
    have hs'' : s ≤ T := Nat.lt_succ_iff.mp (Finset.mem_range.mp hs)
    rcases lt_or_gt_of_ne hts with hlt | hgt
    · have := h.resid_cross hlt hs''
      rw [← this]
      congr 1
      funext ω
      ring
    · exact h.resid_cross hgt ht'
  rw [hpy, add_sub_cancel_left, hnorm, hexp, Finset.sum_congr rfl hdiag]
  exact Finset.sum_congr rfl fun t ht =>
    h.integral_resid_sq (Nat.lt_succ_iff.mp (Finset.mem_range.mp ht))

end MDPValueLaw

end Value

/-! ## §6 Random-variable helpers for the instances

`σ(X)`, the importance ratio `η = π^e/π^b` at the observed `(s, a)`, the conversion of a clause
stated on the events `{X ∈ E}` into a `MarkovClause`, and Assumption 1's η-clause written without
division. -/

section RV

variable {Ω : Type*} {G H m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- `σ(X)`, the σ-algebra generated by a random variable. -/
abbrev sig {β : Type*} [mβ : MeasurableSpace β] (X : Ω → β) : MeasurableSpace Ω :=
  MeasurableSpace.comap X mβ

/-- **`σ(X, Y)` as a pullback IS `σ(X) ⊔ σ(Y)`.** A conditioning pair rendered generically
(`MeasurableSpace.comap (fun ω => (X ω, Y ω)) inferInstance`, the pullback of the product
σ-algebra along the pair map) is the supremum of the two single-coordinate pullbacks: the
form the prelude's `mu` definitions and Markov lemmas are stated against. Pure σ-algebra
algebra (`Prod.instMeasurableSpace = mβ.prod mγ = mβ.comap fst ⊔ mγ.comap snd`). -/
theorem sig_pair {β γ : Type*} [mβ : MeasurableSpace β] [mγ : MeasurableSpace γ]
    (X : Ω → β) (Y : Ω → γ) :
    MeasurableSpace.comap (fun ω => (X ω, Y ω)) inferInstance = sig X ⊔ sig Y := by
  show MeasurableSpace.comap (fun ω => (X ω, Y ω)) (mβ.prod mγ) = _
  simp_rw [MeasurableSpace.prod, MeasurableSpace.comap_sup, MeasurableSpace.comap_comp]
  rfl

/-- The same with the pair in the other order: `σ((Y, X)) = σ(X) ⊔ σ(Y)`. -/
theorem sig_pair_swap {β γ : Type*} [MeasurableSpace β] [MeasurableSpace γ]
    (X : Ω → β) (Y : Ω → γ) :
    MeasurableSpace.comap (fun ω => (Y ω, X ω)) inferInstance = sig X ⊔ sig Y :=
  (sig_pair Y X).trans (sup_comm _ _)

/-- The action density ratio `η = π^e(a | s)/π^b(a | s)` at the observed `(s, a)` (Lean's
`x / 0 = 0`; under the domination hypothesis `π^e = 0` wherever `π^b = 0`). -/
noncomputable def eta {𝒮 𝒜 : Type*} (pe pb : 𝒜 → 𝒮 → ℝ) (S : Ω → 𝒮) (A : Ω → 𝒜) : Ω → ℝ :=
  fun ω => pe (A ω) (S ω) / pb (A ω) (S ω)

/-- A clause stated for the events `{X ∈ E}` of a random variable is a `MarkovClause` for
`σ(X)`. -/
theorem markovClause_of_preimage {β : Type*} [MeasurableSpace β] (X : Ω → β)
    (h : ∀ E : Set β, MeasurableSet E → P[ind (X ⁻¹' E) | H] =ᵐ[P] P[ind (X ⁻¹' E) | G]) :
    MarkovClause P G H (sig X) := by
  intro s hs
  obtain ⟨E, hE, rfl⟩ := hs
  exact h E hE

theorem sig_le {β : Type*} [MeasurableSpace β] {X : Ω → β} (hX : Measurable X) :
    sig X ≤ m₀ :=
  hX.comap_le

theorem measurable_sig {β : Type*} [MeasurableSpace β] (X : Ω → β) : Measurable[sig X] X :=
  comap_measurable X

/-- `η(S, A)` is `σ(S) ⊔ σ(A)`-measurable. -/
theorem eta_sm {𝒮 𝒜 : Type*} [MeasurableSpace 𝒮] [MeasurableSpace 𝒜] {pe pb : 𝒜 → 𝒮 → ℝ}
    (hpe : Measurable (Function.uncurry pe)) (hpb : Measurable (Function.uncurry pb))
    (S : Ω → 𝒮) (A : Ω → 𝒜) : StronglyMeasurable[sig S ⊔ sig A] (eta pe pb S A) := by
  have hpair : Measurable[sig S ⊔ sig A] (fun ω => (A ω, S ω)) :=
    ((measurable_sig A).mono le_sup_right le_rfl).prodMk
      ((measurable_sig S).mono le_sup_left le_rfl)
  exact ((hpe.comp hpair).div (hpb.comp hpair)).stronglyMeasurable

/-- `g(S, A)` is `σ(S) ⊔ σ(A)`-measurable. -/
theorem comp2_sm {𝒮 𝒜 : Type*} [MeasurableSpace 𝒮] [MeasurableSpace 𝒜] {g : 𝒮 → 𝒜 → ℝ}
    (hg : Measurable (Function.uncurry g)) (S : Ω → 𝒮) (A : Ω → 𝒜) :
    StronglyMeasurable[sig S ⊔ sig A] (fun ω => g (S ω) (A ω)) := by
  have hpair : Measurable[sig S ⊔ sig A] (fun ω => (S ω, A ω)) :=
    ((measurable_sig S).mono le_sup_left le_rfl).prodMk
      ((measurable_sig A).mono le_sup_right le_rfl)
  exact (hg.comp hpair).stronglyMeasurable

/-- `g(S)` is `σ(S)`-measurable. -/
theorem comp1_sm {𝒮 : Type*} [MeasurableSpace 𝒮] {g : 𝒮 → ℝ} (hg : Measurable g) (S : Ω → 𝒮) :
    StronglyMeasurable[sig S] (fun ω => g (S ω)) :=
  (hg.comp (measurable_sig S)).stronglyMeasurable

/-- **Assumption 1's η-clause, written without division, gives `0 ≤ η ≤ max C 0`.** -/
theorem eta_bdd {𝒮 𝒜 : Type*} {pe pb : 𝒜 → 𝒮 → ℝ} {C : ℝ} (hpe : ∀ a s, 0 ≤ pe a s)
    (hpb : ∀ a s, 0 ≤ pb a s) (hdom : ∀ a s, pe a s ≤ C * pb a s) (S : Ω → 𝒮) (A : Ω → 𝒜)
    (ω : Ω) : 0 ≤ eta pe pb S A ω ∧ eta pe pb S A ω ≤ max C 0 := by
  unfold eta
  rcases eq_or_lt_of_le (hpb (A ω) (S ω)) with h0 | hpos
  · rw [← h0, div_zero]
    exact ⟨le_rfl, le_max_right C 0⟩
  · refine ⟨div_nonneg (hpe _ _) hpos.le, ?_⟩
    rw [div_le_iff₀ hpos]
    calc pe (A ω) (S ω) ≤ C * pb (A ω) (S ω) := hdom _ _
      _ ≤ max C 0 * pb (A ω) (S ω) := mul_le_mul_of_nonneg_right (le_max_left C 0) hpos.le

end RV

#print axioms condExp_sup_eq_of_markov
#print axioms condExp_eq_of_markov
#print axioms condExp_eq_of_markov₂
#print axioms MarkovMDP.ci_drop
#print axioms MarkovMDP.stage_resid_facts
#print axioms MarkovMDP.stage_resid_perp_raw
#print axioms MarkovMDP.stage_resid_perp
#print axioms MarkovMDP.orth_N_N
#print axioms MDPValueLaw.μ_bdd
#print axioms MDPValueLaw.cand3_mem
#print axioms MDPValueLaw.resid_mem_orth
#print axioms MDPValueLaw.isEIF
#print axioms MDPValueLaw.var_le
#print axioms MDPValueLaw.pythagoras
#print axioms MDPValueLaw.starProjection_eq
#print axioms MDPValueLaw.psi_eq_target
#print axioms MDPValueLaw.μ_zero
#print axioms MDPValueLaw.resid_cross
#print axioms MDPValueLaw.integral_resid_sq
#print axioms MDPValueLaw.gap_formula
#print axioms MDPValueLaw.q_hist
#print axioms MDPValueLaw.v_hist

end AutoEIF.MarkovTangent

/-! # Inlined from the StatLean complement (`lean/statlean_ext`), verbatim

Not in the pinned build, so inlined declaration by declaration. Sources:
`StatLean/AsymptoticStatistics/ForMathlib/SqrtDensityCalculus.lean` (three lemmas, the Jensen
lemma omitted), `DQM/DensityCurve.lean`, `DQM/QMDPathOfDifferenceQuotient.lean`,
`DQM/QMDPathOfDominatedDerivative.lean` (all axioms standard). -/



open MeasureTheory Filter Topology
open scoped ENNReal

namespace AsymptoticStatistics.ForMathlib

/-- **Mean value inequality on a symmetric interval.** If `F` has derivative `F' u` at every
`|u| < ε` and `|F' u| ≤ C` there, then `|F t - F 0| ≤ C * |t|` for every `|t| < ε`. -/
theorem abs_sub_le_mul_abs_of_hasDerivAt {F F' : ℝ → ℝ} {ε C t : ℝ}
    (hF : ∀ u, |u| < ε → HasDerivAt F (F' u) u) (hC : ∀ u, |u| < ε → |F' u| ≤ C)
    (ht : |t| < ε) : |F t - F 0| ≤ C * |t| := by
  have hmem : ∀ u : ℝ, u ∈ Metric.ball (0 : ℝ) ε ↔ |u| < ε := fun u ↦ by
    rw [Metric.mem_ball, Real.dist_eq, sub_zero]
  have h0 : |(0 : ℝ)| < ε := by
    rw [abs_zero]
    exact (abs_nonneg t).trans_lt ht
  have key := (convex_ball (0 : ℝ) ε).norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := F) (f' := F') (C := C) (fun u hu ↦ (hF u ((hmem u).1 hu)).hasDerivWithinAt)
    (fun u hu ↦ by rw [Real.norm_eq_abs]; exact hC u ((hmem u).1 hu))
    ((hmem 0).2 h0) ((hmem t).2 ht)
  rwa [Real.norm_eq_abs, Real.norm_eq_abs, sub_zero] at key

/-- **Derivative of a square root versus derivative of a logarithm.** Let `q ≥ 0` near `0` and
let `t ↦ √(q t)` have derivative `s` at `0`. If `t ↦ log (q t)` has derivative `ℓ` at `0`
whenever `q 0 > 0`, then `s = ℓ / 2 * √(q 0)`. (When `q 0 = 0`, `0` is a minimum of `√q`, so
`s = 0`.) -/
theorem sqrt_deriv_eq_half_mul_sqrt {q : ℝ → ℝ} {s ℓ : ℝ} (hq : ∀ᶠ t in 𝓝 0, 0 ≤ q t)
    (hs : HasDerivAt (fun t ↦ √(q t)) s 0)
    (hlog : 0 < q 0 → HasDerivAt (fun t ↦ Real.log (q t)) ℓ 0) :
    s = ℓ / 2 * √(q 0) := by
  rcases hq.self_of_nhds.lt_or_eq with hpos | hzero
  · have hsq : √(q 0) ≠ 0 := (Real.sqrt_pos.2 hpos).ne'
    have h2 : HasDerivAt (fun t ↦ Real.log (q t)) (2 * (s / √(q 0))) 0 := by
      refine ((hs.log hsq).const_mul 2).congr_of_eventuallyEq ?_
      filter_upwards [hq] with t ht
      rw [Real.log_sqrt ht]
      ring
    have h3 : 2 * (s / √(q 0)) / 2 * √(q 0) = s := by
      field_simp
    rw [(hlog hpos).unique h2, h3]
  · have hmin : IsLocalMin (fun t ↦ √(q t)) 0 := Filter.Eventually.of_forall fun t ↦ by
      dsimp only
      rw [← hzero, Real.sqrt_zero]
      exact Real.sqrt_nonneg _
    rw [hmin.hasDerivAt_eq_zero hs, ← hzero, Real.sqrt_zero, mul_zero]

/-- **Dominated convergence in `L²` along a countably generated filter.** If eventually
`|F i| ≤ G` almost everywhere, with `G ∈ L²(μ)`, and `F i → 0` almost everywhere, then
`‖F i‖_{L²(μ)} → 0`. -/
theorem tendsto_eLpNorm_two_zero_of_dominated {α ι : Type*} [MeasurableSpace α]
    {μ : Measure α} {l : Filter ι} [l.IsCountablyGenerated] {F : ι → α → ℝ} {G : α → ℝ}
    (hG : MemLp G 2 μ) (hF_meas : ∀ᶠ i in l, Measurable (F i))
    (h_bound : ∀ᶠ i in l, ∀ᵐ x ∂μ, |F i x| ≤ G x)
    (h_lim : ∀ᵐ x ∂μ, Tendsto (fun i ↦ F i x) l (𝓝 0)) :
    Tendsto (fun i ↦ eLpNorm (F i) 2 μ) l (𝓝 0) := by
  have h2 : (2 : ℝ≥0∞) ≠ 0 := two_ne_zero
  have h2t : (2 : ℝ≥0∞) ≠ ∞ := ENNReal.ofNat_ne_top
  have hlim' : ∀ᵐ x ∂μ, Tendsto (fun i ↦ ‖F i x‖ₑ ^ (2 : ℝ)) l (𝓝 0) := by
    filter_upwards [h_lim] with x hx
    have h1 : Tendsto (fun i ↦ ‖F i x‖ₑ) l (𝓝 0) := by
      simpa using (continuous_enorm.tendsto (0 : ℝ)).comp hx
    have h3 := ((ENNReal.continuous_rpow_const (y := (2 : ℝ))).tendsto 0).comp h1
    rwa [ENNReal.zero_rpow_of_pos (y := 2) (by norm_num)] at h3
  have hbd : ∀ᶠ i in l, ∀ᵐ x ∂μ, ‖F i x‖ₑ ^ (2 : ℝ) ≤ ‖G x‖ₑ ^ (2 : ℝ) := by
    filter_upwards [h_bound] with i hi
    filter_upwards [hi] with x hx
    refine ENNReal.rpow_le_rpow ?_ (by norm_num)
    rw [Real.enorm_eq_ofReal_abs, Real.enorm_eq_ofReal_abs]
    exact ENNReal.ofReal_le_ofReal (hx.trans (le_abs_self _))
  have hfin : ∫⁻ x, ‖G x‖ₑ ^ (2 : ℝ) ∂μ ≠ ∞ := by
    have := lintegral_rpow_enorm_lt_top_of_eLpNorm_lt_top h2 h2t hG.eLpNorm_lt_top
    rw [ENNReal.toReal_ofNat] at this
    exact this.ne
  have hint : Tendsto (fun i ↦ ∫⁻ x, ‖F i x‖ₑ ^ (2 : ℝ) ∂μ) l (𝓝 0) := by
    have key := tendsto_lintegral_filter_of_dominated_convergence (μ := μ)
      (F := fun i x ↦ ‖F i x‖ₑ ^ (2 : ℝ)) (f := fun _ ↦ 0) (fun x ↦ ‖G x‖ₑ ^ (2 : ℝ))
      (hF_meas.mono fun i hi ↦ hi.enorm.pow_const _) hbd hfin hlim'
    rwa [lintegral_zero] at key
  have hc : Tendsto (fun y : ℝ≥0∞ ↦ y ^ (1 / (2 : ℝ))) (𝓝 0) (𝓝 0) := by
    have := (ENNReal.continuous_rpow_const (y := 1 / (2 : ℝ))).tendsto 0
    rwa [ENNReal.zero_rpow_of_pos (y := 1 / 2) (by norm_num)] at this
  refine (hc.comp hint).congr fun i ↦ ?_
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal h2 h2t, ENNReal.toReal_ofNat]
  rfl

end AsymptoticStatistics.ForMathlib



open MeasureTheory

namespace AsymptoticStatistics.Core.QMDPath

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The parameter `t`, frozen at `0` when `|t| ≥ ε`. -/
noncomputable def clampParam (ε t : ℝ) : ℝ := if |t| < ε then t else 0

/-- The frozen parameter stays in `(-ε, ε)`. -/
theorem abs_clampParam_lt {ε : ℝ} (hε : 0 < ε) (t : ℝ) : |clampParam ε t| < ε := by
  unfold clampParam
  split_ifs with h
  · exact h
  · rwa [abs_zero]

/-- Inside `(-ε, ε)` the parameter is not changed. -/
theorem clampParam_of_abs_lt {ε t : ℝ} (h : |t| < ε) : clampParam ε t = t := if_pos h

/-- The parameter `0` is not changed. -/
theorem clampParam_zero {ε : ℝ} (hε : 0 < ε) : clampParam ε 0 = 0 :=
  clampParam_of_abs_lt (by rwa [abs_zero])

/-- **The curve of the densities `p t` with respect to `ν`**, `t ↦ p_t · ν`, frozen at `t = 0`
outside `|t| < ε`. -/
noncomputable def densityCurve (ν : Measure Ω) (p : ℝ → Ω → ℝ) (ε t : ℝ) : Measure Ω :=
  ν.withDensity fun x ↦ ENNReal.ofReal (p (clampParam ε t) x)

/-- Inside `(-ε, ε)` the curve is `p_t · ν`. -/
theorem densityCurve_of_abs_lt (ν : Measure Ω) (p : ℝ → Ω → ℝ) {ε t : ℝ} (h : |t| < ε) :
    densityCurve ν p ε t = ν.withDensity fun x ↦ ENNReal.ofReal (p t x) := by
  rw [densityCurve, clampParam_of_abs_lt h]

/-- At `t = 0` the curve is `p_0 · ν`. -/
theorem densityCurve_zero (ν : Measure Ω) (p : ℝ → Ω → ℝ) {ε : ℝ} (hε : 0 < ε) :
    densityCurve ν p ε 0 = ν.withDensity fun x ↦ ENNReal.ofReal (p 0 x) := by
  rw [densityCurve, clampParam_zero hε]

/-- The curve consists of probability measures when every `p t`, `|t| < ε`, is a probability
density with respect to `ν`. -/
theorem isProbabilityMeasure_densityCurve {ν : Measure Ω} {p : ℝ → Ω → ℝ} {ε : ℝ} (hε : 0 < ε)
    (hp_mass : ∀ t, |t| < ε → ∫⁻ x, ENNReal.ofReal (p t x) ∂ν = 1) (t : ℝ) :
    IsProbabilityMeasure (densityCurve ν p ε t) := by
  constructor
  rw [densityCurve, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
  exact hp_mass _ (abs_clampParam_lt hε t)

/-- The curve is dominated by `ν`. -/
theorem densityCurve_absolutelyContinuous (ν : Measure Ω) (p : ℝ → Ω → ℝ) (ε t : ℝ) :
    densityCurve ν p ε t ≪ ν :=
  withDensity_absolutelyContinuous _ _

/-- The Radon–Nikodym derivative of the curve with respect to `ν` is the density `p_t` (at the
frozen parameter), `ν`-almost everywhere. -/
theorem toReal_rnDeriv_densityCurve {ν : Measure Ω} [SigmaFinite ν] {p : ℝ → Ω → ℝ} {ε : ℝ}
    (hε : 0 < ε) (hp_meas : ∀ t, |t| < ε → Measurable (p t))
    (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x) (t : ℝ) :
    ∀ᵐ x ∂ν, ((densityCurve ν p ε t).rnDeriv ν x).toReal = p (clampParam ε t) x := by
  have hm : Measurable fun x ↦ ENNReal.ofReal (p (clampParam ε t) x) :=
    (hp_meas _ (abs_clampParam_lt hε t)).ennreal_ofReal
  filter_upwards [Measure.rnDeriv_withDensity ν hm] with x hx
  rw [densityCurve, hx, ENNReal.toReal_ofReal (hp_nonneg _ (abs_clampParam_lt hε t) x)]

end AsymptoticStatistics.Core.QMDPath



open MeasureTheory Filter Topology
open scoped ENNReal

namespace AsymptoticStatistics.Core.QMDPath

open AsymptoticStatistics.Core.Hilbert AsymptoticStatistics.ForMathlib

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A property that holds `P`-almost surely, for `P = p₀ · ν`, holds `ν`-almost everywhere on
the set `{p₀ > 0}`. -/
theorem ae_of_ae_withDensity {P ν : Measure Ω} {p₀ : Ω → ℝ} (hp₀ : Measurable p₀)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p₀ x)) = P) {S : Ω → Prop}
    (hS : ∀ᵐ x ∂P, S x) : ∀ᵐ x ∂ν, 0 < p₀ x → S x := by
  rw [← hP] at hS
  filter_upwards [(ae_withDensity_iff hp₀.ennreal_ofReal).1 hS] with x hx hpos
  exact hx (ENNReal.ofReal_pos.2 hpos).ne'

/-- **The derivative of the root density is half the score times the root density.** If, for
`ν`-almost every `x`, `t ↦ √(p t x)` has derivative `ṡ x` at `0` (with `p t x ≥ 0` for `t` near
`0`), and, for `P`-almost every `x`, `t ↦ log (p t x)` has derivative `g x` at `0`, where
`P = p₀ · ν`, then `ṡ = g / 2 · √p₀` `ν`-almost everywhere. -/
theorem ae_sqrt_deriv_eq_half_mul_sqrt {P ν : Measure Ω} {p : ℝ → Ω → ℝ} {ε : ℝ} (hε : 0 < ε)
    (hp₀ : Measurable (p 0)) (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p 0 x)) = P) {sd : Ω → ℝ}
    (h_deriv : ∀ᵐ x ∂ν, HasDerivAt (fun u ↦ √(p u x)) (sd x) 0) {g : Ω → ℝ}
    (h_score : ∀ᵐ x ∂P, HasDerivAt (fun t ↦ Real.log (p t x)) (g x) 0) :
    ∀ᵐ x ∂ν, sd x = g x / 2 * √(p 0 x) := by
  filter_upwards [h_deriv, ae_of_ae_withDensity hp₀ hP h_score] with x hx hsx
  refine sqrt_deriv_eq_half_mul_sqrt ?_ hx hsx
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hε] with t ht
  exact hp_nonneg t (by rwa [Metric.mem_ball, Real.dist_eq, sub_zero] at ht) x

/-- **Differentiability in quadratic mean from the difference quotient.** Let `p t`, `|t| < ε`,
be probability densities with respect to the σ-finite measure `ν`, with `P = p_0 · ν`, and let
`g` be measurable. If `‖(√p_t − √p_0)/t − g/2 · √p_0‖_{L²(ν)} → 0` as `t → 0`, then the curve
`t ↦ p_t · ν` is a `QMDPath` through `P` with dominating measure `ν` and score `g` (in particular
`g ∈ L²₀(P)`). -/
theorem exists_qmdPath_of_tendsto_diffQuot {P : Measure Ω} [IsProbabilityMeasure P]
    (ν : Measure Ω) [SigmaFinite ν] (p : ℝ → Ω → ℝ) {ε : ℝ} (hε : 0 < ε)
    (hp_meas : ∀ t, |t| < ε → Measurable (p t))
    (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x)
    (hp_mass : ∀ t, |t| < ε → ∫⁻ x, ENNReal.ofReal (p t x) ∂ν = 1)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p 0 x)) = P) {g : Ω → ℝ} (hg : Measurable g)
    (h_lim : Tendsto (fun t ↦ eLpNorm
      (fun x ↦ (√(p t x) - √(p 0 x)) / t - g x / 2 * √(p 0 x)) 2 ν) (𝓝[≠] 0) (𝓝 0)) :
    ∃ γ : QMDPath P, γ.curve = densityCurve ν p ε ∧ γ.dominating = ν ∧
      (γ.score : Ω → ℝ) =ᵐ[P] g := by
  have hε0 : |(0 : ℝ)| < ε := by rwa [abs_zero]
  have hball : ∀ t : ℝ, t ∈ Metric.ball (0 : ℝ) ε → |t| < ε := fun t ht ↦ by
    rwa [Metric.mem_ball, Real.dist_eq, sub_zero] at ht
  have hsmall : ∀ᶠ t in 𝓝[≠] (0 : ℝ), |t| < ε :=
    nhdsWithin_le_nhds (Filter.eventually_of_mem (Metric.ball_mem_nhds (0 : ℝ) hε) hball)
  have h_prob := isProbabilityMeasure_densityCurve (ν := ν) hε hp_mass
  have h_zero : densityCurve ν p ε 0 = P := by rw [densityCurve_zero ν p hε, hP]
  have h_ac := densityCurve_absolutelyContinuous ν p ε
  have h_rn := toReal_rnDeriv_densityCurve (ν := ν) hε hp_meas hp_nonneg
  -- the QMD limit for the bare score `g`
  have h_qmd : Tendsto (fun t : ℝ ↦ eLpNorm (fun ω ↦
        √((densityCurve ν p ε t).rnDeriv ν ω).toReal
          - √((densityCurve ν p ε 0).rnDeriv ν ω).toReal
          - (t / 2) * g ω * √((densityCurve ν p ε 0).rnDeriv ν ω).toReal) 2 ν
        / ENNReal.ofReal |t|) (𝓝[≠] 0) (𝓝 0) := by
    refine h_lim.congr' ?_
    filter_upwards [hsmall, self_mem_nhdsWithin] with t ht ht0
    have hres : (fun ω ↦ √((densityCurve ν p ε t).rnDeriv ν ω).toReal
          - √((densityCurve ν p ε 0).rnDeriv ν ω).toReal
          - (t / 2) * g ω * √((densityCurve ν p ε 0).rnDeriv ν ω).toReal)
        =ᵐ[ν] fun ω ↦ t * ((√(p t ω) - √(p 0 ω)) / t - g ω / 2 * √(p 0 ω)) := by
      filter_upwards [h_rn t, h_rn 0] with ω h1 h2
      rw [h1, h2, clampParam_of_abs_lt ht, clampParam_zero hε]
      have htt : t * t⁻¹ = 1 := mul_inv_cancel₀ ht0
      calc √(p t ω) - √(p 0 ω) - t / 2 * g ω * √(p 0 ω)
          = (√(p t ω) - √(p 0 ω)) * (t * t⁻¹) - t / 2 * g ω * √(p 0 ω) := by
            rw [htt, mul_one]
        _ = t * ((√(p t ω) - √(p 0 ω)) / t - g ω / 2 * √(p 0 ω)) := by ring
    have hsmul : eLpNorm (fun ω ↦ t * ((√(p t ω) - √(p 0 ω)) / t - g ω / 2 * √(p 0 ω))) 2 ν
        = eLpNorm (fun x ↦ (√(p t x) - √(p 0 x)) / t - g x / 2 * √(p 0 x)) 2 ν
          * ENNReal.ofReal |t| := by
      rw [mul_comm, ← Real.enorm_eq_ofReal_abs]
      exact eLpNorm_const_smul t _ 2 ν
    rw [eLpNorm_congr_ae hres, hsmul, ENNReal.mul_div_cancel_right
      (ENNReal.ofReal_pos.2 (abs_pos.2 ht0)).ne' ENNReal.ofReal_ne_top]
  -- the score is in `L²₀(P)`
  obtain ⟨g', hg'⟩ := score_in_L2ZeroMean (densityCurve ν p ε) h_prob h_zero h_ac g hg h_qmd
  have hgg' : ∀ᵐ x ∂ν, 0 < p 0 x → g x = (g' : Ω → ℝ) x :=
    ae_of_ae_withDensity (hp_meas 0 hε0) hP hg'
  have h_qmd' : Tendsto (fun t : ℝ ↦ eLpNorm (fun ω ↦
        √((densityCurve ν p ε t).rnDeriv ν ω).toReal
          - √((densityCurve ν p ε 0).rnDeriv ν ω).toReal
          - (t / 2) * (g' : Ω → ℝ) ω * √((densityCurve ν p ε 0).rnDeriv ν ω).toReal) 2 ν
        / ENNReal.ofReal |t|) (𝓝[≠] 0) (𝓝 0) := by
    refine h_qmd.congr' (Eventually.of_forall fun t ↦ ?_)
    congr 1
    refine eLpNorm_congr_ae ?_
    filter_upwards [hgg', h_rn 0] with ω hω h0
    rw [h0, clampParam_zero hε]
    rcases lt_or_ge 0 (p 0 ω) with hpos | hnpos
    · rw [hω hpos]
    · rw [Real.sqrt_eq_zero'.2 hnpos, mul_zero, mul_zero]
  let γ : QMDPath P :=
    { curve := densityCurve ν p ε
      curve_at_zero := h_zero
      curve_isProbability := h_prob
      dominating := ν
      curve_absContinuous := h_ac
      dominating_sigmaFinite := inferInstance
      score := g'
      qmd_limit := h_qmd' }
  exact ⟨γ, rfl, rfl, hg'.symm⟩

end AsymptoticStatistics.Core.QMDPath



open MeasureTheory Filter Topology
open scoped ENNReal

namespace AsymptoticStatistics.Core.QMDPath

open AsymptoticStatistics.Core.Hilbert AsymptoticStatistics.ForMathlib

variable {Ω : Type*} [MeasurableSpace Ω]

/-- **Differentiability in quadratic mean from a dominated derivative of the root density**
(a dominated form of van der Vaart 1998, Lemma 7.6). Let `p t`, `|t| < ε`, be probability
densities with respect to the σ-finite measure `ν`, with `P = p_0 · ν`. If, for `ν`-almost
every `x`, `t ↦ √(p t x)` has derivative `sd t x` at every `|t| < ε` with `|sd t x| ≤ G x` for
some `G ∈ L²(ν)`, and if, for `P`-almost every `x`, `t ↦ log (p t x)` has derivative `g x` at
`t = 0`, then the curve `t ↦ p_t · ν` is a `QMDPath` through `P` with dominating measure `ν`
and score `g`. -/
theorem exists_qmdPath_of_dominated_sqrt_deriv {P : Measure Ω} [IsProbabilityMeasure P]
    (ν : Measure Ω) [SigmaFinite ν] (p : ℝ → Ω → ℝ) {ε : ℝ} (hε : 0 < ε)
    (hp_meas : ∀ t, |t| < ε → Measurable (p t))
    (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x)
    (hp_mass : ∀ t, |t| < ε → ∫⁻ x, ENNReal.ofReal (p t x) ∂ν = 1)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p 0 x)) = P)
    {sd : ℝ → Ω → ℝ} {G : Ω → ℝ} (hG : MemLp G 2 ν)
    (h_deriv : ∀ᵐ x ∂ν, ∀ t, |t| < ε →
      HasDerivAt (fun u ↦ √(p u x)) (sd t x) t ∧ |sd t x| ≤ G x)
    {g : Ω → ℝ} (hg : Measurable g)
    (h_score : ∀ᵐ x ∂P, HasDerivAt (fun t ↦ Real.log (p t x)) (g x) 0) :
    ∃ γ : QMDPath P, γ.curve = densityCurve ν p ε ∧ γ.dominating = ν ∧
      (γ.score : Ω → ℝ) =ᵐ[P] g := by
  have hε0 : |(0 : ℝ)| < ε := by rwa [abs_zero]
  have hball : ∀ t : ℝ, t ∈ Metric.ball (0 : ℝ) ε → |t| < ε := fun t ht ↦ by
    rwa [Metric.mem_ball, Real.dist_eq, sub_zero] at ht
  have hsmall : ∀ᶠ t in 𝓝[≠] (0 : ℝ), |t| < ε :=
    nhdsWithin_le_nhds (Filter.eventually_of_mem (Metric.ball_mem_nhds (0 : ℝ) hε) hball)
  -- the derivative of the root density at `0` is half the score times the root density
  have h_id : ∀ᵐ x ∂ν, sd 0 x = g x / 2 * √(p 0 x) :=
    ae_sqrt_deriv_eq_half_mul_sqrt hε (hp_meas 0 hε0) hp_nonneg hP
      (h_deriv.mono fun x hx ↦ (hx 0 hε0).1) h_score
  -- the normalized residual tends to `0` in `L²(ν)`, by dominated convergence
  refine exists_qmdPath_of_tendsto_diffQuot ν p hε hp_meas hp_nonneg hp_mass hP hg ?_
  refine tendsto_eLpNorm_two_zero_of_dominated (G := fun x ↦ 2 * G x) (hG.const_mul 2)
    ?_ ?_ ?_
  · filter_upwards [hsmall] with t ht
    exact (((hp_meas t ht).sqrt.sub (hp_meas 0 hε0).sqrt).div_const t).sub
      ((hg.div_const 2).mul (hp_meas 0 hε0).sqrt)
  · filter_upwards [hsmall, self_mem_nhdsWithin] with t ht ht0
    filter_upwards [h_deriv, h_id] with x hx hix
    have hmvt := abs_sub_le_mul_abs_of_hasDerivAt (F := fun u ↦ √(p u x))
      (fun u hu ↦ (hx u hu).1) (fun u hu ↦ (hx u hu).2) ht
    have h1 : |(√(p t x) - √(p 0 x)) / t| ≤ G x := by
      rw [abs_div]
      exact (div_le_iff₀ (abs_pos.2 ht0)).2 hmvt
    have h2 : |g x / 2 * √(p 0 x)| ≤ G x := hix ▸ (hx 0 hε0).2
    calc |(√(p t x) - √(p 0 x)) / t - g x / 2 * √(p 0 x)|
        ≤ |(√(p t x) - √(p 0 x)) / t| + |g x / 2 * √(p 0 x)| := abs_sub _ _
      _ ≤ G x + G x := add_le_add h1 h2
      _ = 2 * G x := by ring
  · filter_upwards [h_deriv, h_id] with x hx hix
    have hd := ((hx 0 hε0).1.tendsto_slope).sub_const (g x / 2 * √(p 0 x))
    rw [← hix, sub_self] at hd
    refine hd.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t _
    rw [slope_def_field, sub_zero, hix]

/-- **Differentiability in quadratic mean with a prescribed score** (dominated form of van der
Vaart 1998, Lemma 7.6). The same as `exists_qmdPath_of_dominated_sqrt_deriv`, for a score
`g ∈ L²₀(P)` given in advance: the `QMDPath` has score exactly `g`. -/
theorem exists_qmdPath_of_dominated_sqrt_deriv_score {P : Measure Ω} [IsProbabilityMeasure P]
    (ν : Measure Ω) [SigmaFinite ν] (p : ℝ → Ω → ℝ) {ε : ℝ} (hε : 0 < ε)
    (hp_meas : ∀ t, |t| < ε → Measurable (p t))
    (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x)
    (hp_mass : ∀ t, |t| < ε → ∫⁻ x, ENNReal.ofReal (p t x) ∂ν = 1)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p 0 x)) = P)
    {sd : ℝ → Ω → ℝ} {G : Ω → ℝ} (hG : MemLp G 2 ν)
    (h_deriv : ∀ᵐ x ∂ν, ∀ t, |t| < ε →
      HasDerivAt (fun u ↦ √(p u x)) (sd t x) t ∧ |sd t x| ≤ G x)
    (g : ↥(L2ZeroMean P))
    (h_score : ∀ᵐ x ∂P, HasDerivAt (fun t ↦ Real.log (p t x)) ((g : Ω → ℝ) x) 0) :
    ∃ γ : QMDPath P, γ.curve = densityCurve ν p ε ∧ γ.dominating = ν ∧ γ.score = g := by
  obtain ⟨γ, hγc, hγd, hγs⟩ := exists_qmdPath_of_dominated_sqrt_deriv ν p hε hp_meas hp_nonneg
    hp_mass hP hG h_deriv (Lp.stronglyMeasurable (g : Lp ℝ 2 P)).measurable h_score
  exact ⟨γ, hγc, hγd, Subtype.ext (Lp.ext hγs)⟩

end AsymptoticStatistics.Core.QMDPath

/-! # Attainability: `T_M2` is the closed span of scores of QMD submodels INSIDE M2

For every block `B(v | pa)` of `T_M2` and every everywhere-bounded `u ∈ B(v | pa)` (`|u| ≤ M`),
the bounded tilt `P_c = (1 + c u) · P`, `|c| M ≤ 1/2`, is a law of M2 (all the Markov clauses
hold under `P_c`: `MarkovMDP.tilt_S0/A/N`, via the Bayes formula `condExp_tilt` and three tilt
lemmas), and `c ↦ P_c` is a QMD path through `P` with score `u` (the QMD complement's
`exists_qmdPath_of_dominated_sqrt_deriv_score`, inlined above). The bounded block elements are
dense in each block (`mem_closure_bounded_of_mem_Blk`, truncation), so the closure of `T_M2` is
the closed linear span of these QMD scores (`MarkovMDP.tangent_connection`), and Theorem 3's
function is the EIF relative to that closed span (`MDPValueLaw.isEIF_qmd`).

What is NOT claimed: that the score of an ARBITRARY QMD submodel of M2 lies in `closure T_M2`
(the maximal tangent set); the tangent set is the explicit family of tilts. -/

namespace AutoEIF.MarkovTangent

open AsymptoticStatistics.Core.QMDPath AsymptoticStatistics.ForMathlib
open scoped Topology

section Tilt

variable {Ω : Type*} {m G H V K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- The tilted law `ρ · P`. -/
noncomputable def tilt (P : Measure[m₀] Ω) (ρ : Ω → ℝ) : Measure[m₀] Ω :=
  P.withDensity fun ω => ENNReal.ofReal (ρ ω)

/-- A bounded, bounded-away-from-zero, mean-one density. -/
structure GoodDensity (P : Measure[m₀] Ω) (ρ : Ω → ℝ) (a b : ℝ) : Prop where
  meas : StronglyMeasurable[m₀] ρ
  pos : 0 < a
  lower : ∀ ω, a ≤ ρ ω
  upper : ∀ ω, ρ ω ≤ b
  mean : ∫ ω, ρ ω ∂P = 1

variable {ρ : Ω → ℝ} {a b : ℝ}

theorem GoodDensity.nonneg (hρ : GoodDensity P ρ a b) (ω : Ω) : 0 ≤ ρ ω :=
  hρ.pos.le.trans (hρ.lower ω)

theorem GoodDensity.abs_le (hρ : GoodDensity P ρ a b) (ω : Ω) : |ρ ω| ≤ b := by
  rw [abs_of_nonneg (hρ.nonneg ω)]
  exact hρ.upper ω

theorem GoodDensity.integrable [IsFiniteMeasure P] (hρ : GoodDensity P ρ a b) :
    Integrable ρ P :=
  Integrable.of_bound hρ.meas.aestronglyMeasurable b
    (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hρ.abs_le ω)

theorem tilt_isProb [IsProbabilityMeasure P] (hρ : GoodDensity P ρ a b) :
    IsProbabilityMeasure (tilt P ρ) := by
  constructor
  rw [tilt, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal hρ.integrable
      (Filter.Eventually.of_forall fun ω => hρ.nonneg ω), hρ.mean, ENNReal.ofReal_one]

theorem tilt_ac (ρ : Ω → ℝ) : tilt P ρ ≪ P :=
  withDensity_absolutelyContinuous _ _

theorem integral_tilt (hρ : GoodDensity P ρ a b) (g : Ω → ℝ) :
    ∫ ω, g ω ∂(tilt P ρ) = ∫ ω, ρ ω * g ω ∂P := by
  have hm : Measurable (fun ω => (ρ ω).toNNReal) := hρ.meas.measurable.real_toNNReal
  have h := integral_withDensity_eq_integral_smul (μ := P) hm g
  have e : tilt P ρ = P.withDensity (fun x => ((ρ x).toNNReal : ℝ≥0∞)) := rfl
  rw [e, h]
  congr 1
  funext ω
  rw [NNReal.smul_def, Real.coe_toNNReal _ (hρ.nonneg ω), smul_eq_mul]

theorem setIntegral_tilt (hρ : GoodDensity P ρ a b) (g : Ω → ℝ) {s : Set Ω}
    (hs : MeasurableSet[m₀] s) :
    ∫ ω in s, g ω ∂(tilt P ρ) = ∫ ω in s, ρ ω * g ω ∂P := by
  rw [← integral_indicator hs, ← integral_indicator hs, integral_tilt hρ]
  congr 1
  funext ω
  by_cases h : ω ∈ s <;> simp [h]

theorem condExp_ge_of_good [IsProbabilityMeasure P] (hm : m ≤ m₀) (hρ : GoodDensity P ρ a b) :
    ∀ᵐ ω ∂P, a ≤ (P[ρ | m]) ω := by
  have h := condExp_mono (m := m) (integrable_const a) hρ.integrable
    (Filter.Eventually.of_forall fun ω => hρ.lower ω)
  rw [condExp_const hm] at h
  exact h

/-- **Bayes formula for the tilted law**: `E_Q[f | m] = E_P[ρ f | m] / E_P[ρ | m]`, `Q = ρ · P`. -/
theorem condExp_tilt [IsProbabilityMeasure P] (hm : m ≤ m₀) (hρ : GoodDensity P ρ a b)
    {f : Ω → ℝ} {c : ℝ} (hf : StronglyMeasurable[m₀] f) (hfb : ∀ ω, |f ω| ≤ c) :
    (tilt P ρ)[f | m] =ᵐ[tilt P ρ]
      fun ω => (P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω := by
  haveI := tilt_isProb hρ
  have hQP : tilt P ρ ≪ P := tilt_ac ρ
  have hgsm : StronglyMeasurable[m]
      (fun ω => (P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω) :=
    (stronglyMeasurable_condExp.measurable.div stronglyMeasurable_condExp.measurable).stronglyMeasurable
  have hlow := condExp_ge_of_good hm hρ
  have hρf : ∀ ω, |ρ ω * f ω| ≤ b * c := by
    intro ω
    rw [abs_mul]
    exact mul_le_mul (hρ.abs_le ω) (hfb ω) (abs_nonneg _) ((abs_nonneg _).trans (hρ.abs_le ω))
  have hnum : ∀ᵐ ω ∂P, |(P[fun ω => ρ ω * f ω | m]) ω| ≤ max (b * c) 0 :=
    MarkovMDP.condExp_abs_le_of_bdd (Filter.Eventually.of_forall hρf)
  have hgb : ∀ᵐ ω ∂P, |(P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω| ≤ max (b * c) 0 / a := by
    filter_upwards [hlow, hnum] with ω h1 h2
    have hpos : 0 < (P[ρ | m]) ω := hρ.pos.trans_le h1
    rw [abs_div, abs_of_pos hpos]
    calc |(P[fun ω => ρ ω * f ω | m]) ω| / (P[ρ | m]) ω
        ≤ max (b * c) 0 / (P[ρ | m]) ω := div_le_div_of_nonneg_right h2 hpos.le
      _ ≤ max (b * c) 0 / a := div_le_div_of_nonneg_left (le_max_right _ _) hρ.pos h1
  have hfQ : Integrable f (tilt P ρ) := Integrable.of_bound hf.aestronglyMeasurable c
    (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hfb ω)
  have hgQ : Integrable (fun ω => (P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω) (tilt P ρ) :=
    Integrable.of_bound (hgsm.mono hm).aestronglyMeasurable (max (b * c) 0 / a)
      (hQP.ae_le (hgb.mono fun ω h => by rw [Real.norm_eq_abs]; exact h))
  refine (ae_eq_condExp_of_forall_setIntegral_eq hm hfQ (fun s _ _ => hgQ.integrableOn)
    (fun s hs _ => ?_) hgsm.aestronglyMeasurable).symm
  have hs0 : MeasurableSet[m₀] s := hm s hs
  rw [setIntegral_tilt hρ _ hs0, setIntegral_tilt hρ _ hs0]
  have hρfi : Integrable (fun ω => ρ ω * f ω) P :=
    Integrable.of_bound (hρ.meas.mul hf).aestronglyMeasurable (b * c)
      (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hρf ω)
  have hX : StronglyMeasurable[m]
      (fun ω => ind s ω * ((P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω)) :=
    (ind_sm hs).mul hgsm
  have hXi : Integrable
      (fun ω => ind s ω * ((P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω)) P :=
    Integrable.of_bound (hX.mono hm).aestronglyMeasurable (max (b * c) 0 / a)
      (by
        filter_upwards [hgb] with ω h
        rw [Real.norm_eq_abs, abs_mul]
        calc |ind s ω| * |(P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω|
            ≤ 1 * (max (b * c) 0 / a) :=
              mul_le_mul (ind_abs_le s ω) h (abs_nonneg _) zero_le_one
          _ = max (b * c) 0 / a := one_mul _)
  have e1 : ∫ ω in s, ρ ω * ((P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω) ∂P
      = ∫ ω, (ind s ω * ((P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω)) * ρ ω ∂P := by
    rw [setIntegral_eq_integral_mul_ind hs0]
    congr 1
    funext ω
    ring
  have e2 : ∫ ω, (ind s ω * ((P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω)) * ρ ω ∂P
      = ∫ ω, (ind s ω * ((P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω)) * (P[ρ | m]) ω ∂P :=
    integral_mul_condExp_right hm hX hXi hρ.meas.aestronglyMeasurable
      (Filter.Eventually.of_forall hρ.abs_le)
  have e3 : ∫ ω, (ind s ω * ((P[fun ω => ρ ω * f ω | m]) ω / (P[ρ | m]) ω)) * (P[ρ | m]) ω ∂P
      = ∫ ω, (P[fun ω => ρ ω * f ω | m]) ω * ind s ω ∂P := by
    apply integral_congr_ae
    filter_upwards [hlow] with ω h1
    have hne : (P[ρ | m]) ω ≠ 0 := (hρ.pos.trans_le h1).ne'
    field_simp
  have e4 : ∫ ω, (P[fun ω => ρ ω * f ω | m]) ω * ind s ω ∂P
      = ∫ ω in s, (P[fun ω => ρ ω * f ω | m]) ω ∂P :=
    (setIntegral_eq_integral_mul_ind hs0 _).symm
  rw [e1, e2, e3, e4, setIntegral_condExp hm hρfi hs]

/-- **Tilting by a history-measurable density preserves a clause** (the tilt's variable comes
before or at the clause's history). -/
theorem markovClause_tilt_of_hist [IsProbabilityMeasure P] (hGH : G ≤ H) (hH : H ≤ m₀)
    (hV : V ≤ m₀) (hcl : MarkovClause P G H V) (hρ : GoodDensity P ρ a b)
    (hρH : StronglyMeasurable[H] ρ) : MarkovClause (tilt P ρ) G H V := by
  intro s hs
  have hG : G ≤ m₀ := hGH.trans hH
  have hs0 : MeasurableSet[m₀] s := hV s hs
  have hI : StronglyMeasurable[m₀] (ind s) := ind_sm hs0
  have hIi : Integrable (ind s) P := ind_integrable hs0
  refine (condExp_tilt hH hρ hI (ind_abs_le s)).trans
    (Filter.EventuallyEq.trans ?_ (condExp_tilt hG hρ hI (ind_abs_le s)).symm)
  refine (tilt_ac ρ).ae_le ?_
  have hpullH : P[fun ω => ρ ω * ind s ω | H] =ᵐ[P] fun ω => ρ ω * (P[ind s | H]) ω :=
    condExp_stronglyMeasurable_mul_of_bound hH hρH hIi b
      (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hρ.abs_le ω)
  have hρself : P[ρ | H] = ρ := condExp_of_stronglyMeasurable hH hρH hρ.integrable
  have hcl' := hcl s hs
  have hcGi : Integrable (fun ω => ρ ω * (P[ind s | G]) ω) P :=
    Integrable.of_bound ((hρ.meas.mul (stronglyMeasurable_condExp.mono hG))).aestronglyMeasurable b
      (by
        filter_upwards [condExp_ind_abs_le (m := G) (P := P) s] with ω h
        rw [Real.norm_eq_abs, abs_mul]
        calc |ρ ω| * |(P[ind s | G]) ω| ≤ b * 1 :=
              mul_le_mul (hρ.abs_le ω) h (abs_nonneg _) ((abs_nonneg _).trans (hρ.abs_le ω))
          _ = b := mul_one b)
  have hG1 : P[fun ω => ρ ω * ind s ω | G]
      =ᵐ[P] fun ω => (P[ρ | G]) ω * (P[ind s | G]) ω := by
    have t1 : P[fun ω => ρ ω * ind s ω | G]
        =ᵐ[P] P[P[fun ω => ρ ω * ind s ω | H] | G] := (condExp_condExp_of_le hGH hH).symm
    have t2 : P[P[fun ω => ρ ω * ind s ω | H] | G]
        =ᵐ[P] P[fun ω => ρ ω * (P[ind s | G]) ω | G] := by
      refine condExp_congr_ae ?_
      filter_upwards [hpullH, hcl'] with ω e1 e2
      rw [e1, e2]
    have t3 : P[fun ω => ρ ω * (P[ind s | G]) ω | G]
        =ᵐ[P] fun ω => (P[ρ | G]) ω * (P[ind s | G]) ω :=
      condExp_mul_of_stronglyMeasurable_right stronglyMeasurable_condExp hcGi hρ.integrable
    exact (t1.trans t2).trans t3
  filter_upwards [hpullH, hcl', hG1, condExp_ge_of_good hG hρ] with ω e1 e2 e3 e4
  have hpos : 0 < (P[ρ | G]) ω := hρ.pos.trans_le e4
  have hρpos : 0 < ρ ω := hρ.pos.trans_le (hρ.lower ω)
  rw [e1, hρself, e2, e3]
  field_simp

/-- **Tilting by a density whose conditional mean given (history, variable) is one preserves a
clause** (the tilt's variable comes after the clause's variable). -/
theorem markovClause_tilt_of_future [IsProbabilityMeasure P] (hGH : G ≤ H) (hH : H ≤ m₀)
    (hV : V ≤ m₀) (hcl : MarkovClause P G H V) (hρ : GoodDensity P ρ a b)
    (hρ1 : P[ρ | H ⊔ V] =ᵐ[P] fun _ => 1) : MarkovClause (tilt P ρ) G H V := by
  intro s hs
  have hG : G ≤ m₀ := hGH.trans hH
  have hHV : H ⊔ V ≤ m₀ := sup_le hH hV
  have hs0 : MeasurableSet[m₀] s := hV s hs
  have hI : StronglyMeasurable[m₀] (ind s) := ind_sm hs0
  have hIHV : StronglyMeasurable[H ⊔ V] (ind s) := ind_sm ((le_sup_right : V ≤ H ⊔ V) s hs)
  have hρIi : Integrable (fun ω => ρ ω * ind s ω) P :=
    Integrable.of_bound (hρ.meas.mul hI).aestronglyMeasurable b
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_mul]
        calc |ρ ω| * |ind s ω| ≤ b * 1 :=
              mul_le_mul (hρ.abs_le ω) (ind_abs_le s ω) (abs_nonneg _)
                ((abs_nonneg _).trans (hρ.abs_le ω))
          _ = b := mul_one b)
  -- `E[ρ 1_B | K] = E[1_B | K]` and `E[ρ | K] = 1` for `K ≤ H ⊔ V`
  have key : ∀ {L : MeasurableSpace Ω}, L ≤ H ⊔ V →
      P[fun ω => ρ ω * ind s ω | L] =ᵐ[P] P[ind s | L] ∧ P[ρ | L] =ᵐ[P] fun _ => 1 := by
    intro L hL
    have hpull : P[fun ω => ρ ω * ind s ω | H ⊔ V]
        =ᵐ[P] fun ω => (P[ρ | H ⊔ V]) ω * ind s ω :=
      condExp_mul_of_stronglyMeasurable_right hIHV hρIi hρ.integrable
    have hpull' : P[fun ω => ρ ω * ind s ω | H ⊔ V] =ᵐ[P] ind s := by
      filter_upwards [hpull, hρ1] with ω e1 e2
      rw [e1, e2, one_mul]
    constructor
    · exact (condExp_condExp_of_le hL hHV).symm.trans (condExp_congr_ae hpull')
    · refine (condExp_condExp_of_le hL hHV).symm.trans ((condExp_congr_ae hρ1).trans ?_)
      rw [condExp_const (hL.trans hHV)]
  obtain ⟨kH1, kH2⟩ := key (le_sup_left : H ≤ H ⊔ V)
  obtain ⟨kG1, kG2⟩ := key (hGH.trans (le_sup_left : H ≤ H ⊔ V))
  refine (condExp_tilt hH hρ hI (ind_abs_le s)).trans
    (Filter.EventuallyEq.trans ?_ (condExp_tilt hG hρ hI (ind_abs_le s)).symm)
  refine (tilt_ac ρ).ae_le ?_
  filter_upwards [kH1, kH2, kG1, kG2, hcl s hs] with ω e1 e2 e3 e4 e5
  rw [e1, e2, e3, e4, e5]

/-- **Tilting within the clause's own block preserves the clause**: `ρ` is a function of
(present, variable) with `E[ρ | present] = 1`. -/
theorem markovClause_tilt_of_same [IsProbabilityMeasure P] (hGH : G ≤ H) (hH : H ≤ m₀)
    (hV : V ≤ m₀) (hcl : MarkovClause P G H V) (hρ : GoodDensity P ρ a b)
    (hρGV : StronglyMeasurable[G ⊔ V] ρ) (hρG : P[ρ | G] =ᵐ[P] fun _ => 1) :
    MarkovClause (tilt P ρ) G H V := by
  intro s hs
  have hG : G ≤ m₀ := hGH.trans hH
  have hs0 : MeasurableSet[m₀] s := hV s hs
  have hI : StronglyMeasurable[m₀] (ind s) := ind_sm hs0
  have hIGV : StronglyMeasurable[G ⊔ V] (ind s) := ind_sm ((le_sup_right : V ≤ G ⊔ V) s hs)
  have hρIi : Integrable (fun ω => ρ ω * ind s ω) P :=
    Integrable.of_bound (hρ.meas.mul hI).aestronglyMeasurable b
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_mul]
        calc |ρ ω| * |ind s ω| ≤ b * 1 :=
              mul_le_mul (hρ.abs_le ω) (ind_abs_le s ω) (abs_nonneg _)
                ((abs_nonneg _).trans (hρ.abs_le ω))
          _ = b := mul_one b)
  have h1 : P[fun ω => ρ ω * ind s ω | H] =ᵐ[P] P[fun ω => ρ ω * ind s ω | G] :=
    condExp_eq_of_markov hGH hH hV hcl (hρGV.mul hIGV) hρIi
  have h2 : P[ρ | H] =ᵐ[P] P[ρ | G] := condExp_eq_of_markov hGH hH hV hcl hρGV hρ.integrable
  refine (condExp_tilt hH hρ hI (ind_abs_le s)).trans
    (Filter.EventuallyEq.trans ?_ (condExp_tilt hG hρ hI (ind_abs_le s)).symm)
  refine (tilt_ac ρ).ae_le ?_
  filter_upwards [h1, h2, hρG] with ω e1 e2 e3
  rw [e1, e2, e3]

end Tilt

/-! ### Bounded tilts of the M2 blocks stay in M2 -/

section MDPTilt

variable {Ω : Type*} {K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  {T : ℕ} {σS σA : ℕ → MeasurableSpace Ω}

/-- `1 + c u` is a good density when `u` is a block element with `|u| ≤ M`, `|c| M ≤ 1/2`. -/
theorem goodDensity_of_blk [IsProbabilityMeasure P] {G V : MeasurableSpace Ω} (hG : G ≤ m₀)
    (hV : V ≤ m₀) {u : Ω → ℝ} {M c : ℝ} (hu : IsBlk P G V u) (huM : ∀ ω, |u ω| ≤ M)
    (hc : |c| * M ≤ 1 / 2) : GoodDensity P (fun ω => 1 + c * u ω) (1 / 2) (3 / 2) where
  meas := stronglyMeasurable_const.add (stronglyMeasurable_const.mul (hu.meas.mono (sup_le hG hV)))
  pos := by norm_num
  lower := fun ω => by
    have h1 : |c * u ω| ≤ 1 / 2 := by
      rw [abs_mul]
      exact (mul_le_mul_of_nonneg_left (huM ω) (abs_nonneg c)).trans hc
    have h2 := neg_abs_le (c * u ω)
    linarith
  upper := fun ω => by
    have h1 : |c * u ω| ≤ 1 / 2 := by
      rw [abs_mul]
      exact (mul_le_mul_of_nonneg_left (huM ω) (abs_nonneg c)).trans hc
    have h2 := le_abs_self (c * u ω)
    linarith
  mean := by
    rw [integral_add (integrable_const _) (hu.integrable.const_mul c), integral_const_mul,
      hu.integral_eq_zero hG]
    simp

/-- `E[1 + c u | L] = 1` when `E[u | L] = 0`. -/
theorem condExp_one_add_of_centred [IsProbabilityMeasure P] {L : MeasurableSpace Ω} (hL : L ≤ m₀)
    {u : Ω → ℝ} (c : ℝ) (hui : Integrable u P) (hu : P[u | L] =ᵐ[P] 0) :
    P[fun ω => 1 + c * u ω | L] =ᵐ[P] fun _ => 1 := by
  have h1 : P[fun ω => 1 + c * u ω | L] =ᵐ[P] P[fun _ => (1 : ℝ) | L] + P[fun ω => c * u ω | L] :=
    condExp_add (integrable_const _) (hui.const_mul c) L
  have h2 : P[fun ω => c * u ω | L] =ᵐ[P] c • P[u | L] := condExp_smul (μ := P) c u L
  filter_upwards [h1, h2, hu] with ω e1 e2 e3
  rw [e1, Pi.add_apply, e2, condExp_const hL]
  simp [e3]

namespace MarkovMDP

/-- **A bounded tilt of `B(s₀)` stays in M2.** -/
theorem tilt_S0 [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {u : Ω → ℝ} {M c : ℝ}
    (hu : IsBlk P ⊥ (σS 0) u) (huM : ∀ ω, |u ω| ≤ M) (hc : |c| * M ≤ 1 / 2) :
    MarkovMDP (tilt P (fun ω => 1 + c * u ω)) T σS σA := by
  have hρ := goodDensity_of_blk bot_le (h.S_le 0) hu huM hc
  have hρm : ∀ {L : MeasurableSpace Ω}, σS 0 ≤ L → StronglyMeasurable[L] (fun ω => 1 + c * u ω) :=
    fun hL => stronglyMeasurable_const.add (stronglyMeasurable_const.mul
      (hu.meas.mono (sup_le bot_le hL)))
  refine ⟨h.S_le, h.A_le, fun t ht => ?_, fun t ht => ?_⟩
  · exact markovClause_tilt_of_hist (S_le_Hs σS σA t) (h.Hs_le t) (h.A_le t) (h.policy t ht) hρ
      (hρm ((S_le_Hs σS σA 0).trans (Hs_mono σS σA (Nat.zero_le t))))
  · exact markovClause_tilt_of_hist (SA_le_Ha σS σA t) (h.Ha_le t) (h.S_le (t + 1))
      (h.transition t ht) hρ
      (hρm (((S_le_Hs σS σA 0).trans (Hs_mono σS σA (Nat.zero_le t))).trans (Hs_le_Ha σS σA t)))

/-- **A bounded tilt of `B(a_k | s_k)` stays in M2.** -/
theorem tilt_A [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {k : ℕ} (hk : k ≤ T)
    {u : Ω → ℝ} {M c : ℝ} (hu : IsBlk P (σS k) (σA k) u) (huM : ∀ ω, |u ω| ≤ M)
    (hc : |c| * M ≤ 1 / 2) : MarkovMDP (tilt P (fun ω => 1 + c * u ω)) T σS σA := by
  have hρ := goodDensity_of_blk (h.S_le k) (h.A_le k) hu huM hc
  have hρm : ∀ {L : MeasurableSpace Ω}, σS k ⊔ σA k ≤ L →
      StronglyMeasurable[L] (fun ω => 1 + c * u ω) :=
    fun hL => stronglyMeasurable_const.add (stronglyMeasurable_const.mul (hu.meas.mono hL))
  have hhist := h.blkA_hist hk hu
  refine ⟨h.S_le, h.A_le, fun t ht => ?_, fun t ht => ?_⟩
  · rcases lt_trichotomy t k with htk | rfl | htk
    · -- earlier clause: `E[1 + c u | H_{a_t}] = 1` since `H_{a_t} ⊆ H_{s_k}`
      refine markovClause_tilt_of_future (S_le_Hs σS σA t) (h.Hs_le t) (h.A_le t) (h.policy t ht)
        hρ (condExp_one_add_of_centred (h.Ha_le t) c hu.integrable ?_)
      exact (condExp_condExp_of_le (Ha_le_Hs_of_lt σS σA htk) (h.Hs_le k)).symm.trans
        ((condExp_congr_ae hhist).trans (by rw [condExp_zero]))
    · -- the same clause
      exact markovClause_tilt_of_same (S_le_Hs σS σA t) (h.Hs_le t) (h.A_le t) (h.policy t ht)
        hρ (hρm le_rfl) (condExp_one_add_of_centred (h.S_le t) c hu.integrable hu.centred)
    · -- later clause: `1 + c u` is `H_{s_t}`-measurable
      exact markovClause_tilt_of_hist (S_le_Hs σS σA t) (h.Hs_le t) (h.A_le t) (h.policy t ht) hρ
        (hρm ((SA_le_Ha σS σA k).trans (Ha_le_Hs_of_lt σS σA htk)))
  · rcases lt_or_ge t k with htk | htk
    · refine markovClause_tilt_of_future (SA_le_Ha σS σA t) (h.Ha_le t) (h.S_le (t + 1))
        (h.transition t ht) hρ (condExp_one_add_of_centred (h.Hs_le (t + 1)) c hu.integrable ?_)
      exact (condExp_condExp_of_le (Hs_mono σS σA (Nat.succ_le_of_lt htk)) (h.Hs_le k)).symm.trans
        ((condExp_congr_ae hhist).trans (by rw [condExp_zero]))
    · exact markovClause_tilt_of_hist (SA_le_Ha σS σA t) (h.Ha_le t) (h.S_le (t + 1))
        (h.transition t ht) hρ (hρm ((SA_le_Ha σS σA k).trans (Ha_mono σS σA htk)))

/-- **A bounded tilt of `B(s_{k+1} | s_k, a_k)` stays in M2.** -/
theorem tilt_N [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) {k : ℕ} (hk : k ≤ T)
    {u : Ω → ℝ} {M c : ℝ} (hu : IsBlk P (σS k ⊔ σA k) (σS (k + 1)) u) (huM : ∀ ω, |u ω| ≤ M)
    (hc : |c| * M ≤ 1 / 2) : MarkovMDP (tilt P (fun ω => 1 + c * u ω)) T σS σA := by
  have hρ := goodDensity_of_blk (h.SA_le k) (h.S_le (k + 1)) hu huM hc
  have hρm : ∀ {L : MeasurableSpace Ω}, σS k ⊔ σA k ⊔ σS (k + 1) ≤ L →
      StronglyMeasurable[L] (fun ω => 1 + c * u ω) :=
    fun hL => stronglyMeasurable_const.add (stronglyMeasurable_const.mul (hu.meas.mono hL))
  have hhist := h.blkN_hist hk hu
  refine ⟨h.S_le, h.A_le, fun t ht => ?_, fun t ht => ?_⟩
  · rcases le_or_gt t k with htk | htk
    · refine markovClause_tilt_of_future (S_le_Hs σS σA t) (h.Hs_le t) (h.A_le t) (h.policy t ht)
        hρ (condExp_one_add_of_centred (h.Ha_le t) c hu.integrable ?_)
      exact (condExp_condExp_of_le (Ha_mono σS σA htk) (h.Ha_le k)).symm.trans
        ((condExp_congr_ae hhist).trans (by rw [condExp_zero]))
    · exact markovClause_tilt_of_hist (S_le_Hs σS σA t) (h.Hs_le t) (h.A_le t) (h.policy t ht) hρ
        (hρm ((SAS_le_Hs_succ σS σA k).trans (Hs_mono σS σA (Nat.succ_le_of_lt htk))))
  · rcases lt_trichotomy t k with htk | rfl | htk
    · refine markovClause_tilt_of_future (SA_le_Ha σS σA t) (h.Ha_le t) (h.S_le (t + 1))
        (h.transition t ht) hρ (condExp_one_add_of_centred (h.Hs_le (t + 1)) c hu.integrable ?_)
      exact (condExp_condExp_of_le
          ((Hs_mono σS σA (Nat.succ_le_of_lt htk)).trans (Hs_le_Ha σS σA k)) (h.Ha_le k)).symm.trans
        ((condExp_congr_ae hhist).trans (by rw [condExp_zero]))
    · exact markovClause_tilt_of_same (SA_le_Ha σS σA t) (h.Ha_le t) (h.S_le (t + 1))
        (h.transition t ht) hρ (hρm le_rfl)
        (condExp_one_add_of_centred (h.SA_le t) c hu.integrable hu.centred)
    · exact markovClause_tilt_of_hist (SA_le_Ha σS σA t) (h.Ha_le t) (h.S_le (t + 1))
        (h.transition t ht) hρ
        (hρm ((SAS_le_Hs_succ σS σA k).trans
          ((Hs_mono σS σA (Nat.succ_le_of_lt htk)).trans (Hs_le_Ha σS σA t))))

end MarkovMDP

end MDPTilt

/-! ### The tilts are QMD paths with the block element as score -/

section QMD

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- **The bounded tilt `c ↦ (1 + c u) · P` is a QMD path through `P` with score `u`**
(a dominated form of van der Vaart 1998, Lemma 7.6). Every law on the path is a tilt
`(1 + c u) · P` with `|c| M ≤ 1/2`. -/
theorem exists_qmdPath_tilt [IsProbabilityMeasure P] {u : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hu : StronglyMeasurable[m₀] u) (huM : ∀ ω, |u ω| ≤ M) (hu0 : ∫ ω, u ω ∂P = 0)
    (x : ↥(L2ZeroMean P)) (hx : ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] u) :
    ∃ γ : QMDPath P, γ.score = x ∧ γ.dominating = P ∧
      ∀ t, ∃ c : ℝ, |c| * M ≤ 1 / 2 ∧ γ.curve t = tilt P (fun ω => 1 + c * u ω) := by
  set ε : ℝ := 1 / (2 * M) with hεdef
  have hε : 0 < ε := by positivity
  have hεM : ε * M = 1 / 2 := by rw [hεdef]; field_simp
  have hsmall : ∀ t : ℝ, |t| < ε → ∀ ω, |t * u ω| ≤ 1 / 2 := by
    intro t ht ω
    rw [abs_mul]
    calc |t| * |u ω| ≤ ε * M := mul_le_mul ht.le (huM ω) (abs_nonneg _) hε.le
      _ = 1 / 2 := hεM
  have hpos : ∀ t : ℝ, |t| < ε → ∀ ω, 1 / 2 ≤ 1 + t * u ω := by
    intro t ht ω
    have h1 := hsmall t ht ω
    have h2 := neg_abs_le (t * u ω)
    linarith
  have hui : Integrable u P := Integrable.of_bound hu.aestronglyMeasurable M
    (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact huM ω)
  let p : ℝ → Ω → ℝ := fun t ω => 1 + t * u ω
  have hp_meas : ∀ t, |t| < ε → Measurable (p t) := fun t _ =>
    (measurable_const.add (measurable_const.mul hu.measurable))
  have hp_nonneg : ∀ t, |t| < ε → ∀ ω, 0 ≤ p t ω := fun t ht ω =>
    le_trans (by norm_num) (hpos t ht ω)
  have hp_mass : ∀ t, |t| < ε → ∫⁻ ω, ENNReal.ofReal (p t ω) ∂P = 1 := by
    intro t ht
    have hint : Integrable (p t) P := (integrable_const _).add (hui.const_mul t)
    rw [← ofReal_integral_eq_lintegral_ofReal hint
      (Filter.Eventually.of_forall fun ω => hp_nonneg t ht ω)]
    have : ∫ ω, p t ω ∂P = 1 := by
      show ∫ ω, (1 + t * u ω) ∂P = 1
      rw [integral_add (integrable_const _) (hui.const_mul t), integral_const_mul, hu0]
      simp
    rw [this, ENNReal.ofReal_one]
  have hP : P.withDensity (fun ω => ENNReal.ofReal (p 0 ω)) = P := by
    have : (fun ω => ENNReal.ofReal (p 0 ω)) = 1 := by
      funext ω
      simp [p]
    rw [this, withDensity_one]
  -- derivative of the root density, with an `L²` envelope
  let sd : ℝ → Ω → ℝ := fun t ω => u ω / (2 * √(1 + t * u ω))
  have h_deriv : ∀ᵐ ω ∂P, ∀ t, |t| < ε →
      HasDerivAt (fun s => √(p s ω)) (sd t ω) t ∧ |sd t ω| ≤ (fun _ => M) ω := by
    refine Filter.Eventually.of_forall fun ω t ht => ?_
    have hlin : HasDerivAt (fun s : ℝ => 1 + s * u ω) (u ω) t := by
      simpa using ((hasDerivAt_id t).mul_const (u ω)).const_add 1
    have hq : 1 / 2 ≤ 1 + t * u ω := hpos t ht ω
    have hq0 : 0 < 1 + t * u ω := by linarith
    refine ⟨hlin.sqrt hq0.ne', ?_⟩
    have hsq : 1 / 2 ≤ √(1 + t * u ω) := by
      rw [show (1 / 2 : ℝ) = √((1 / 2) ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
      exact Real.sqrt_le_sqrt (by nlinarith)
    have hden : 0 < 2 * √(1 + t * u ω) := by positivity
    show |u ω / (2 * √(1 + t * u ω))| ≤ M
    rw [abs_div, abs_of_pos hden, div_le_iff₀ hden]
    calc |u ω| ≤ M := huM ω
      _ = M * 1 := (mul_one M).symm
      _ ≤ M * (2 * √(1 + t * u ω)) := mul_le_mul_of_nonneg_left (by linarith) hM.le
  have h_score : ∀ᵐ ω ∂P, HasDerivAt (fun t => Real.log (p t ω)) ((x : Ω → ℝ) ω) 0 := by
    filter_upwards [hx] with ω hω
    have hlin : HasDerivAt (fun s : ℝ => 1 + s * u ω) (u ω) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (u ω)).const_add 1
    have hlog := hlin.log (by simp)
    rw [hω]
    simpa using hlog
  obtain ⟨γ, hγc, hγd, hγs⟩ := exists_qmdPath_of_dominated_sqrt_deriv_score P p hε hp_meas
    hp_nonneg hp_mass hP (memLp_const M) h_deriv x h_score
  refine ⟨γ, hγs, hγd, fun t => ⟨clampParam ε t, ?_, ?_⟩⟩
  · calc |clampParam ε t| * M ≤ ε * M :=
          mul_le_mul_of_nonneg_right (abs_clampParam_lt hε t).le hM.le
      _ = 1 / 2 := hεM
  · rw [hγc]
    rfl

end QMD

/-! ### Density of the bounded block elements -/

section Density

variable {Ω : Type*} {G V m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- Truncation at level `n`. -/
noncomputable def trunc (n : ℝ) (f : Ω → ℝ) : Ω → ℝ := fun ω => max (-n) (min (f ω) n)

theorem trunc_abs_le {n : ℝ} (hn : 0 ≤ n) (f : Ω → ℝ) (ω : Ω) : |trunc n f ω| ≤ n := by
  unfold trunc
  rw [abs_le]
  constructor
  · exact le_max_left _ _
  · exact max_le (by linarith) (min_le_right _ _)

theorem trunc_sm {m : MeasurableSpace Ω} {n : ℝ} {f : Ω → ℝ} (hf : StronglyMeasurable[m] f) :
    StronglyMeasurable[m] (trunc n f) :=
  (measurable_const.max (hf.measurable.min measurable_const)).stronglyMeasurable

theorem abs_trunc_sub_le {n : ℝ} (hn : 0 ≤ n) (f : Ω → ℝ) (ω : Ω) :
    |trunc n f ω - f ω| ≤ |f ω| := by
  unfold trunc
  have ha := le_abs_self (f ω)
  have hb := neg_abs_le (f ω)
  rcases le_total (f ω) n with h1 | h1 <;> rcases le_total (-n) (f ω) with h2 | h2
  · rw [min_eq_left h1, max_eq_right h2, sub_self, abs_zero]
    exact abs_nonneg _
  · rw [min_eq_left h1, max_eq_left h2, abs_le]
    constructor <;> linarith
  · rw [min_eq_right h1, max_eq_right (by linarith), abs_le]
    constructor <;> linarith
  · rw [min_eq_right h1, max_eq_left (by linarith), abs_le]
    constructor <;> linarith

theorem trunc_eventually_eq (f : Ω → ℝ) (ω : Ω) :
    ∀ᶠ n : ℕ in Filter.atTop, trunc (n : ℝ) f ω = f ω := by
  obtain ⟨N, hN⟩ := exists_nat_ge |f ω|
  refine Filter.eventually_atTop.2 ⟨N, fun n hn => ?_⟩
  have hn' : |f ω| ≤ (n : ℝ) := hN.trans (by exact_mod_cast hn)
  have h1 : f ω ≤ n := (le_abs_self _).trans hn'
  have h2 : -(n : ℝ) ≤ f ω := by have := neg_abs_le (f ω); linarith
  unfold trunc
  rw [min_eq_left h1, max_eq_right h2]

/-- The bounded approximant `trunc_{2n}(trunc_n f − E[trunc_n f | pa])` of a block element. -/
noncomputable def blkApprox (P : Measure[m₀] Ω) (G : MeasurableSpace Ω) (f : Ω → ℝ) (n : ℕ) :
    Ω → ℝ :=
  trunc (2 * n) (fun ω => trunc n f ω - (P[trunc n f | G]) ω)

theorem trunc_of_abs_le {n : ℝ} {f : Ω → ℝ} {ω : Ω} (h : |f ω| ≤ n) : trunc n f ω = f ω := by
  unfold trunc
  rw [abs_le] at h
  rw [min_eq_left h.2, max_eq_right h.1]

theorem blkApprox_ae_eq [IsProbabilityMeasure P] (f : Ω → ℝ) (n : ℕ) :
    blkApprox P G f n =ᵐ[P] fun ω => trunc n f ω - (P[trunc n f | G]) ω := by
  have hb := MarkovMDP.condExp_abs_le_of_bdd (m := G) (P := P) (W := trunc n f) (c := n)
    (Filter.Eventually.of_forall fun ω => trunc_abs_le (Nat.cast_nonneg n) f ω)
  filter_upwards [hb] with ω h
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rw [max_eq_left hn] at h
  have h1 := trunc_abs_le hn f ω
  have hd : |trunc n f ω - (P[trunc n f | G]) ω| ≤ 2 * n := by
    calc |trunc n f ω - (P[trunc n f | G]) ω| ≤ |trunc n f ω| + |(P[trunc n f | G]) ω| :=
          abs_sub _ _
      _ ≤ n + n := add_le_add h1 h
      _ = 2 * n := by ring
  exact trunc_of_abs_le (f := fun ω => trunc n f ω - (P[trunc n f | G]) ω) (ω := ω) hd

theorem blkApprox_isBlk [IsProbabilityMeasure P] (hG : G ≤ m₀) (hV : V ≤ m₀) {f : Ω → ℝ}
    (hf : IsBlk P G V f) (n : ℕ) : IsBlk P G V (blkApprox P G f n) where
  meas := trunc_sm ((trunc_sm hf.meas).sub (stronglyMeasurable_condExp.mono le_sup_left))
  memLp := memLp2_of_bounded
    ((trunc_sm ((trunc_sm hf.meas).sub (stronglyMeasurable_condExp.mono le_sup_left))).mono
      (sup_le hG hV)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun ω => trunc_abs_le (by positivity) _ ω)
  centred := by
    have hti : Integrable (trunc n f) P := Integrable.of_bound
      ((trunc_sm hf.meas).mono (sup_le hG hV)).aestronglyMeasurable n
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs]; exact trunc_abs_le (Nat.cast_nonneg n) f ω)
    refine (condExp_congr_ae (blkApprox_ae_eq f n)).trans ?_
    have h1 : P[fun ω => trunc n f ω - (P[trunc n f | G]) ω | G]
        =ᵐ[P] P[trunc n f | G] - P[P[trunc n f | G] | G] :=
      condExp_sub (m := G) hti (integrable_condExp (m := G) (μ := P) (f := trunc n f))
    have h2 : P[P[trunc n f | G] | G] = P[trunc n f | G] :=
      condExp_of_stronglyMeasurable hG stronglyMeasurable_condExp integrable_condExp
    filter_upwards [h1] with ω e1
    rw [e1, Pi.sub_apply, h2]
    simp

end Density


/-! ### Bounded block elements are dense; the closed span of the QMD scores -/

section Closure

variable {Ω : Type*} {G V m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- The everywhere-bounded elements of the block `B(v | pa)`. -/
def bddBlk (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (G V : MeasurableSpace Ω) :
    Set ↥(@L2ZeroMean Ω m₀ P _) :=
  {y | ∃ f : Ω → ℝ, ∃ M : ℝ, (∀ ω, |f ω| ≤ M) ∧ IsBlk P G V f ∧
    ((y : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] f}

theorem bddBlk_subset_Blk [IsProbabilityMeasure P] : bddBlk P G V ⊆ Blk P G V := by
  rintro y ⟨f, M, _, hf, hyf⟩
  exact ⟨f, hf, hyf⟩

/-- **Density of the bounded block elements** (truncation + recentring). -/
theorem mem_closure_bddBlk [IsProbabilityMeasure P] (hG : G ≤ m₀) (hV : V ≤ m₀)
    {x : ↥(L2ZeroMean P)} (hx : x ∈ Blk P G V) : x ∈ closure (bddBlk P G V) := by
  obtain ⟨f, hf, hxf⟩ := hx
  have hfm : StronglyMeasurable[m₀] f := hf.meas.mono (sup_le hG hV)
  let y : ℕ → ↥(L2ZeroMean P) := fun n =>
    (⟨blkApprox P G f n, (blkApprox_isBlk hG hV hf n).memLp,
      (blkApprox_isBlk hG hV hf n).integral_eq_zero hG⟩ : CandidateIF P).toL2ZeroMean
  have hyrep : ∀ n, ((y n : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] blkApprox P G f n := fun n =>
    CandidateIF.coeFn_toL2ZeroMean _
  have hy : ∀ n, y n ∈ bddBlk P G V := fun n =>
    ⟨blkApprox P G f n, 2 * n, fun ω => trunc_abs_le (by positivity) _ ω,
      blkApprox_isBlk hG hV hf n, hyrep n⟩
  refine mem_closure_of_tendsto (b := Filter.atTop) (f := y) ?_
    (Filter.Eventually.of_forall hy)
  rw [tendsto_subtype_rng, Lp.tendsto_Lp_iff_tendsto_eLpNorm']
  -- `D n = trunc_n f − f → 0` in `L²` (dominated convergence)
  let D : ℕ → Ω → ℝ := fun n ω => trunc n f ω - f ω
  have hDm : ∀ n, StronglyMeasurable[m₀] (D n) := fun n => (trunc_sm hfm).sub hfm
  have hD : Filter.Tendsto (fun n => eLpNorm (D n) 2 P) Filter.atTop (𝓝 0) := by
    refine tendsto_eLpNorm_two_zero_of_dominated (G := fun ω => ‖f ω‖) hf.memLp.norm
      (Filter.Eventually.of_forall fun n => (hDm n).measurable)
      (Filter.Eventually.of_forall fun n => Filter.Eventually.of_forall fun ω => ?_) ?_
    · show |D n ω| ≤ ‖f ω‖
      rw [Real.norm_eq_abs]
      exact abs_trunc_sub_le (Nat.cast_nonneg n) f ω
    · refine Filter.Eventually.of_forall fun ω => ?_
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [trunc_eventually_eq f ω] with n hn
      show (0 : ℝ) = trunc n f ω - f ω
      rw [hn, sub_self]
  have h2D : Filter.Tendsto (fun n => 2 * eLpNorm (D n) 2 P) Filter.atTop (𝓝 0) := by
    have := ENNReal.Tendsto.const_mul hD (Or.inr ENNReal.ofNat_ne_top) (a := 2)
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h2D
    (fun n => zero_le _) (fun n => ?_)
  -- `y n − x =ᵐ D n − E[D n | pa]`
  have hfi : Integrable f P := hf.integrable
  have hti : Integrable (trunc n f) P := Integrable.of_bound
    (trunc_sm hfm).aestronglyMeasurable n
    (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact trunc_abs_le (Nat.cast_nonneg n) f ω)
  have hDi : Integrable (D n) P := hti.sub hfi
  have hsplit : P[D n | G] =ᵐ[P] P[trunc n f | G] - P[f | G] := condExp_sub hti hfi G
  have heq : (fun ω => ((y n : Lp ℝ 2 P) : Ω → ℝ) ω - ((x : Lp ℝ 2 P) : Ω → ℝ) ω)
      =ᵐ[P] fun ω => D n ω - (P[D n | G]) ω := by
    filter_upwards [hyrep n, hxf, blkApprox_ae_eq (G := G) (P := P) f n, hsplit, hf.centred]
      with ω e1 e2 e3 e4 e5
    rw [e1, e2, e3, e4]
    simp only [Pi.sub_apply, D]
    rw [e5]
    simp only [Pi.zero_apply, sub_zero]
    ring
  have hle : eLpNorm (fun ω => D n ω - (P[D n | G]) ω) 2 P ≤ 2 * eLpNorm (D n) 2 P := by
    calc eLpNorm (fun ω => D n ω - (P[D n | G]) ω) 2 P
        ≤ eLpNorm (D n) 2 P + eLpNorm (P[D n | G]) 2 P :=
          eLpNorm_sub_le (hDm n).aestronglyMeasurable
            ((stronglyMeasurable_condExp.mono hG).aestronglyMeasurable) (by norm_num)
      _ ≤ eLpNorm (D n) 2 P + eLpNorm (D n) 2 P := add_le_add le_rfl eLpNorm_condExp_le
      _ = 2 * eLpNorm (D n) 2 P := by rw [two_mul]
  calc eLpNorm (⇑(y n : Lp ℝ 2 P) - ⇑(x : Lp ℝ 2 P)) 2 P
      = eLpNorm (fun ω => D n ω - (P[D n | G]) ω) 2 P := eLpNorm_congr_ae heq
    _ ≤ 2 * eLpNorm (D n) 2 P := hle

/-- A block lies in the closed span of any set containing its bounded elements. -/
theorem Blk_le_closure_span [IsProbabilityMeasure P] (hG : G ≤ m₀) (hV : V ≤ m₀)
    {S : Set ↥(L2ZeroMean P)} (hS : bddBlk P G V ⊆ S) :
    Blk P G V ≤ (Submodule.span ℝ S).topologicalClosure := by
  intro x hx
  have h1 : x ∈ closure (bddBlk P G V) := mem_closure_bddBlk hG hV hx
  have h2 : closure (bddBlk P G V) ⊆ closure ((Submodule.span ℝ S : Set ↥(L2ZeroMean P))) :=
    closure_mono (hS.trans Submodule.subset_span)
  rw [← SetLike.mem_coe, Submodule.topologicalClosure_coe]
  exact h2 h1

theorem mem_orth_closure [IsProbabilityMeasure P] {K : Submodule ℝ ↥(L2ZeroMean P)}
    {x : ↥(L2ZeroMean P)} (hx : x ∈ Kᗮ) : x ∈ (K.topologicalClosure)ᗮ := by
  have hle : K ≤ (Submodule.span ℝ {x})ᗮ := fun u hu =>
    Submodule.mem_orthogonal_singleton_iff_inner_right.2 ((Submodule.mem_orthogonal' K x).1 hx u hu)
  have hcl : K.topologicalClosure ≤ (Submodule.span ℝ {x})ᗮ :=
    Submodule.topologicalClosure_minimal K hle (Submodule.isClosed_orthogonal _)
  exact (Submodule.mem_orthogonal' _ x).2 fun u hu =>
    Submodule.mem_orthogonal_singleton_iff_inner_right.1 (hcl hu)

end Closure

section TangentConnection

variable {Ω : Type*} {G V m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  {T : ℕ} {σS σA : ℕ → MeasurableSpace Ω}

/-- **The QMD tangent set of M2**: the everywhere-bounded elements of the blocks of `T_M2`. -/
def m2Scores (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (T : ℕ)
    (σS σA : ℕ → MeasurableSpace Ω) : Set ↥(L2ZeroMean P) :=
  bddBlk P ⊥ (σS 0) ∪ (⋃ t ∈ Finset.range (T + 1), bddBlk P (σS t) (σA t))
    ∪ (⋃ t ∈ Finset.range (T + 1), bddBlk P (σS t ⊔ σA t) (σS (t + 1)))

/-- A bounded block element is the score of a QMD path every law of which is a bounded tilt
of `P` by that element. -/
theorem qmd_of_bddBlk [IsProbabilityMeasure P] (hG : G ≤ m₀) (hV : V ≤ m₀)
    {x : ↥(L2ZeroMean P)} (hx : x ∈ bddBlk P G V) :
    ∃ f : Ω → ℝ, ∃ M : ℝ, (∀ ω, |f ω| ≤ M) ∧ IsBlk P G V f ∧
      ∃ γ : QMDPath P, γ.score = x ∧ γ.dominating = P ∧
        ∀ t, ∃ c : ℝ, |c| * M ≤ 1 / 2 ∧ γ.curve t = tilt P (fun ω => 1 + c * f ω) := by
  obtain ⟨f, M, hfM, hf, hxf⟩ := hx
  have hM' : 0 < max M 1 := lt_of_lt_of_le one_pos (le_max_right _ _)
  have hfM' : ∀ ω, |f ω| ≤ max M 1 := fun ω => (hfM ω).trans (le_max_left _ _)
  obtain ⟨γ, hs, hd, hc⟩ := exists_qmdPath_tilt hM' (hf.meas.mono (sup_le hG hV)) hfM'
    (hf.integral_eq_zero hG) x hxf
  exact ⟨f, max M 1, hfM', hf, γ, hs, hd, hc⟩

/-- **Every element of the QMD tangent set is the score of a QMD submodel INSIDE M2**: a
`QMDPath` through `P` whose every law satisfies all the M2 clauses. -/
theorem MarkovMDP.m2Scores_isModelScore [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA)
    {x : ↥(L2ZeroMean P)} (hx : x ∈ m2Scores P T σS σA) :
    ∃ γ : QMDPath P, γ.score = x ∧ γ.dominating = P ∧ ∀ t, MarkovMDP (γ.curve t) T σS σA := by
  rcases hx with (hx | hx) | hx
  · obtain ⟨f, M, hfM, hf, γ, hs, hd, hc⟩ := qmd_of_bddBlk bot_le (h.S_le 0) hx
    refine ⟨γ, hs, hd, fun t => ?_⟩
    obtain ⟨c, hcM, hct⟩ := hc t
    rw [hct]
    exact h.tilt_S0 hf hfM hcM
  · simp only [Set.mem_iUnion, Finset.mem_range] at hx
    obtain ⟨k, hk, hx⟩ := hx
    have hk' : k ≤ T := Nat.lt_succ_iff.mp hk
    obtain ⟨f, M, hfM, hf, γ, hs, hd, hc⟩ := qmd_of_bddBlk (h.S_le k) (h.A_le k) hx
    refine ⟨γ, hs, hd, fun t => ?_⟩
    obtain ⟨c, hcM, hct⟩ := hc t
    rw [hct]
    exact h.tilt_A hk' hf hfM hcM
  · simp only [Set.mem_iUnion, Finset.mem_range] at hx
    obtain ⟨k, hk, hx⟩ := hx
    have hk' : k ≤ T := Nat.lt_succ_iff.mp hk
    obtain ⟨f, M, hfM, hf, γ, hs, hd, hc⟩ := qmd_of_bddBlk (h.SA_le k) (h.S_le (k + 1)) hx
    refine ⟨γ, hs, hd, fun t => ?_⟩
    obtain ⟨c, hcM, hct⟩ := hc t
    rw [hct]
    exact h.tilt_N hk' hf hfM hcM

/-- **The M2 tangent specification** (StatLean's `TangentSpec`): carrier = the QMD tangent set,
each carrier element realised by a QMD path inside M2. -/
noncomputable def MarkovMDP.m2TangentSpec [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) :
    TangentAbstract.TangentSpec P where
  carrier := m2Scores P T σS σA
  submodelOf _ hg := (h.m2Scores_isModelScore hg).imp fun _ hγ => hγ.1

theorem m2Scores_subset [IsProbabilityMeasure P] :
    m2Scores P T σS σA ⊆ (tangentM2 P T σS σA : Set ↥(L2ZeroMean P)) := by
  rintro x ((hx | hx) | hx)
  · exact MDPValueLaw.blkS0_le_tangent (bddBlk_subset_Blk hx)
  · simp only [Set.mem_iUnion, Finset.mem_range] at hx
    obtain ⟨k, hk, hx⟩ := hx
    exact MDPValueLaw.blkA_le_tangent (Nat.lt_succ_iff.mp hk) (bddBlk_subset_Blk hx)
  · simp only [Set.mem_iUnion, Finset.mem_range] at hx
    obtain ⟨k, hk, hx⟩ := hx
    exact MDPValueLaw.blkN_le_tangent (Nat.lt_succ_iff.mp hk) (bddBlk_subset_Blk hx)

/-- **THE TANGENT CONNECTION, PROVED**: the closure of `T_M2` is the closed linear span of the
scores of QMD submodels inside M2 (the bounded block tilts). -/
theorem MarkovMDP.tangent_connection [IsProbabilityMeasure P] (h : MarkovMDP P T σS σA) :
    (tangentM2 P T σS σA).topologicalClosure
      = TangentAbstract.tangentSpace h.m2TangentSpec := by
  show (tangentM2 P T σS σA).topologicalClosure
    = (Submodule.span ℝ (m2Scores P T σS σA)).topologicalClosure
  apply le_antisymm
  · refine Submodule.topologicalClosure_minimal _ ?_ (Submodule.isClosed_topologicalClosure _)
    unfold tangentM2
    refine sup_le (sup_le ?_ ?_) ?_
    · exact Blk_le_closure_span bot_le (h.S_le 0)
        (fun x hx => Or.inl (Or.inl hx))
    · refine iSup₂_le fun t ht => Blk_le_closure_span (h.S_le t) (h.A_le t) fun x hx => ?_
      exact Or.inl (Or.inr (Set.mem_biUnion ht hx))
    · refine iSup₂_le fun t ht => Blk_le_closure_span (h.SA_le t) (h.S_le (t + 1)) fun x hx => ?_
      exact Or.inr (Set.mem_biUnion ht hx)
  · exact Submodule.topologicalClosure_mono (Submodule.span_le.2 m2Scores_subset)

end TangentConnection

section EIFClosed

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  {T : ℕ} {σS σA : ℕ → MeasurableSpace Ω} {η q v μ : ℕ → Ω → ℝ} {C : ℝ}

/-- Theorem 3's function is the EIF relative to the CLOSED tangent space `closure T_M2`. -/
theorem MDPValueLaw.isEIF_closure [IsProbabilityMeasure P]
    (h : MDPValueLaw P T σS σA η q v μ C) :
    Pathwise.IsEfficientInfluenceFunction P (tangentM2 P T σS σA).topologicalClosure
      (h.derivCLM (tangentM2 P T σS σA).topologicalClosure) (h.cand3).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_membership ?_
    (Submodule.le_topologicalClosure _ h.cand3_mem)
  intro g
  have hperp : ⟪(h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean,
      (g : ↥(L2ZeroMean P))⟫_ℝ = 0 :=
    Submodule.inner_left_of_mem_orthogonal g.2 (mem_orth_closure h.resid_mem_orth)
  have hsub : ⟪(h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
      = ⟪(h.cand1).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
        - ⟪(h.cand3).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ :=
    inner_sub_left _ _ _
  have h1 : ⟪(h.cand1).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
      = h.derivCLM (tangentM2 P T σS σA).topologicalClosure g := by
    rw [h.inner_cand1, h.derivCLM_apply]
  have key : ⟪(h.cand3).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
      = ⟪(h.cand1).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ := by linarith
  exact key.trans h1

/-- **HEADLINE WITH THE TANGENT CONNECTION PROVED (generic horizon)**: Theorem 3's function is the
efficient influence function of the compiled derivative relative to StatLean's tangent space of
the M2 tangent specification — the closed linear span of the scores of QMD submodels inside
M2. -/
theorem MDPValueLaw.isEIF_qmd [IsProbabilityMeasure P] (h : MDPValueLaw P T σS σA η q v μ C) :
    Pathwise.IsEfficientInfluenceFunction P
      (TangentAbstract.tangentSpace h.toMarkovMDP.m2TangentSpec)
      (h.derivCLM (TangentAbstract.tangentSpace h.toMarkovMDP.m2TangentSpec))
      (h.cand3).toL2ZeroMean := by
  rw [← h.toMarkovMDP.tangent_connection]
  exact h.isEIF_closure

end EIFClosed

end AutoEIF.MarkovTangent

#print axioms AutoEIF.MarkovTangent.condExp_tilt
#print axioms AutoEIF.MarkovTangent.markovClause_tilt_of_hist
#print axioms AutoEIF.MarkovTangent.markovClause_tilt_of_future
#print axioms AutoEIF.MarkovTangent.markovClause_tilt_of_same
#print axioms AutoEIF.MarkovTangent.MarkovMDP.tilt_S0
#print axioms AutoEIF.MarkovTangent.MarkovMDP.tilt_A
#print axioms AutoEIF.MarkovTangent.MarkovMDP.tilt_N
#print axioms AutoEIF.MarkovTangent.exists_qmdPath_tilt
#print axioms AutoEIF.MarkovTangent.mem_closure_bddBlk
#print axioms AutoEIF.MarkovTangent.MarkovMDP.m2Scores_isModelScore
#print axioms AutoEIF.MarkovTangent.MarkovMDP.tangent_connection
#print axioms AutoEIF.MarkovTangent.MDPValueLaw.isEIF_closure
#print axioms AutoEIF.MarkovTangent.MDPValueLaw.isEIF_qmd

/-! # The H = 2 instance: JMLR M2 at `T = 1`, clause by clause

Observation `O = (s₀, a₀, s₁, a₁, r₁)` (terminal reward; `r₀ ≡ 0`), general state and action
spaces `𝒮₀ 𝒜₀ 𝒮₁ 𝒜₁` (any measurable spaces), reference measures `μA₀`, `μA₁` on the action
spaces, a known Markov evaluation policy `π^e_t(a | s)` and the behaviour policy `π^b_t(a | s)`
given as densities with respect to `μA_t`. -/

namespace AutoEIF.MarkovTangent.MDP2Value

section Instance

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

variable {𝒮₀ 𝒜₀ 𝒮₁ 𝒜₁ : Type*} [MeasurableSpace 𝒮₀] [MeasurableSpace 𝒜₀]
  [MeasurableSpace 𝒮₁] [MeasurableSpace 𝒜₁]

/-- **The H = 2 law of JMLR M2 (p. 3), with Assumptions 1 and 2 (p. 5), clause by clause.**
No field mentions a candidate, an influence function, efficiency, or a tangent space. -/
structure MDP2Law (P : Measure[m₀] Ω) (μA₀ : Measure 𝒜₀) (μA₁ : Measure 𝒜₁)
    (S0 : Ω → 𝒮₀) (A0 : Ω → 𝒜₀) (S1 : Ω → 𝒮₁) (A1 : Ω → 𝒜₁) (R : Ω → ℝ)
    (pe0 pb0 : 𝒜₀ → 𝒮₀ → ℝ) (pe1 pb1 : 𝒜₁ → 𝒮₁ → ℝ)
    (q0 : 𝒮₀ → 𝒜₀ → ℝ) (v0 : 𝒮₀ → ℝ) (q1 : 𝒮₁ → 𝒜₁ → ℝ) (v1 : 𝒮₁ → ℝ)
    (mu1 : 𝒮₁ → 𝒜₁ → ℝ) : Prop where
  /-- The observation `(s₀, a₀, s₁, a₁, r₁)`. -/
  S0_meas : Measurable S0
  A0_meas : Measurable A0
  S1_meas : Measurable S1
  A1_meas : Measurable A1
  R_meas : Measurable R
  /-- **M2, policies** (p. 3): `π₁(a₁ | H_{s₁}) = π₁(a₁ | s₁)`, i.e. for every event `E` of the
  action, `P(a₁ ∈ E | s₀, a₀, s₁) = P(a₁ ∈ E | s₁)` a.s. (`π₀`'s clause is vacuous:
  `H_{s₀} = s₀`.) -/
  policy_markov : ∀ E : Set 𝒜₁, MeasurableSet E →
    P[ind (A1 ⁻¹' E) | sig S0 ⊔ sig A0 ⊔ sig S1] =ᵐ[P] P[ind (A1 ⁻¹' E) | sig S1]
  /-- **M2, emissions** (p. 3): `P_{r₁}(r₁ | H_{a₁}) = P_{r₁}(r₁ | s₁, a₁)`. (The emission of
  `r₀ ≡ 0` is degenerate; **M2, transitions**: `P(s₁ | H_{a₀}) = P(s₁ | s₀, a₀)` is vacuous
  since `H_{a₀} = (s₀, a₀)`.) -/
  emission_markov : ∀ E : Set ℝ, MeasurableSet E →
    P[ind (R ⁻¹' E) | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1] =ᵐ[P]
      P[ind (R ⁻¹' E) | sig S1 ⊔ sig A1]
  /-- The behaviour policy `π^b_t(a | s)`: the conditional law of `a_t` given `s_t` has density
  `pb_t(·, s_t)` with respect to `μA_t`. -/
  pb0_meas : Measurable (Function.uncurry pb0)
  pb1_meas : Measurable (Function.uncurry pb1)
  pb0_nonneg : ∀ a s, 0 ≤ pb0 a s
  pb1_nonneg : ∀ a s, 0 ≤ pb1 a s
  pb0_law : ∀ E : Set 𝒜₀, MeasurableSet E →
    P[ind (A0 ⁻¹' E) | sig S0] =ᵐ[P] fun ω => ∫ a in E, pb0 a (S0 ω) ∂μA₀
  pb1_law : ∀ E : Set 𝒜₁, MeasurableSet E →
    P[ind (A1 ⁻¹' E) | sig S1] =ᵐ[P] fun ω => ∫ a in E, pb1 a (S1 ω) ∂μA₁
  /-- The evaluation policy `π^e_t(a | s)`: known, Markov (M2 restricts policies), a density with
  respect to `μA_t`. -/
  pe0_meas : Measurable (Function.uncurry pe0)
  pe1_meas : Measurable (Function.uncurry pe1)
  pe0_nonneg : ∀ a s, 0 ≤ pe0 a s
  pe1_nonneg : ∀ a s, 0 ≤ pe1 a s
  /-- **Assumption 1** (p. 5), η-clause, written without division: `π^e_t ≤ C π^b_t` for all
  `t` (`0 ≤ η_t ≤ C`). The μ-clause `0 ≤ μ_t ≤ C′` is DERIVED (`MDP2Law.mu_clause`). -/
  overlap : ∃ C : ℝ, (∀ a s, pe0 a s ≤ C * pb0 a s) ∧ (∀ a s, pe1 a s ≤ C * pb1 a s)
  /-- **Assumption 2** (p. 5), verbatim: `0 ≤ r_t ≤ R_max` (for `r₀ ≡ 0` trivially). -/
  reward_bdd : ∃ Rmax : ℝ, ∀ᵐ ω ∂P, 0 ≤ R ω ∧ R ω ≤ Rmax
  /-- The nuisances (p. 4, Table 4), Markov forms (Theorem 3). -/
  q0_meas : Measurable (Function.uncurry q0)
  v0_meas : Measurable v0
  q1_meas : Measurable (Function.uncurry q1)
  v1_meas : Measurable v1
  mu1_meas : Measurable (Function.uncurry mu1)
  /-- `q₁(s₁, a₁) = E[r₁ | s₁, a₁]`. -/
  nuis_q1 : P[R | sig S1 ⊔ sig A1] =ᵐ[P] fun ω => q1 (S1 ω) (A1 ω)
  /-- `v₁(s₁) = E_{π^e}[r₁ | s₁] = E[η₁ r₁ | s₁]`. -/
  nuis_v1 : P[fun ω => eta pe1 pb1 S1 A1 ω * R ω | sig S1] =ᵐ[P] fun ω => v1 (S1 ω)
  /-- `q₀(s₀, a₀) = E_{π^e}[r₁ | s₀, a₀] = E[v₁(s₁) | s₀, a₀]`. -/
  nuis_q0 : P[fun ω => v1 (S1 ω) | sig S0 ⊔ sig A0] =ᵐ[P] fun ω => q0 (S0 ω) (A0 ω)
  /-- `v₀(s₀) = E[η₀ v₁(s₁) | s₀]`. -/
  nuis_v0 : P[fun ω => eta pe0 pb0 S0 A0 ω * v1 (S1 ω) | sig S0] =ᵐ[P] fun ω => v0 (S0 ω)
  /-- `μ₁ = E[λ₁ | s₁, a₁]`, `λ₁ = η₀η₁` (Table 4). -/
  nuis_mu1 : P[fun ω => eta pe0 pb0 S0 A0 ω * eta pe1 pb1 S1 A1 ω | sig S1 ⊔ sig A1] =ᵐ[P]
    fun ω => mu1 (S1 ω) (A1 ω)

/-! ### The stage data of the generic engine (`T = 1`, `s₂ := r₁`) -/

@[reducible] def σS2 (S0 : Ω → 𝒮₀) (S1 : Ω → 𝒮₁) (R : Ω → ℝ) : ℕ → MeasurableSpace Ω
  | 0 => sig S0
  | 1 => sig S1
  | _ => sig R

@[reducible] def σA2 (A0 : Ω → 𝒜₀) (A1 : Ω → 𝒜₁) : ℕ → MeasurableSpace Ω
  | 0 => sig A0
  | _ => sig A1

noncomputable def ηs2 (pe0 pb0 : 𝒜₀ → 𝒮₀ → ℝ) (pe1 pb1 : 𝒜₁ → 𝒮₁ → ℝ) (S0 : Ω → 𝒮₀)
    (A0 : Ω → 𝒜₀) (S1 : Ω → 𝒮₁) (A1 : Ω → 𝒜₁) : ℕ → Ω → ℝ
  | 0 => eta pe0 pb0 S0 A0
  | _ => eta pe1 pb1 S1 A1

noncomputable def qs2 (q0 : 𝒮₀ → 𝒜₀ → ℝ) (q1 : 𝒮₁ → 𝒜₁ → ℝ) (S0 : Ω → 𝒮₀) (A0 : Ω → 𝒜₀)
    (S1 : Ω → 𝒮₁) (A1 : Ω → 𝒜₁) : ℕ → Ω → ℝ
  | 0 => fun ω => q0 (S0 ω) (A0 ω)
  | _ => fun ω => q1 (S1 ω) (A1 ω)

noncomputable def vs2 (v0 : 𝒮₀ → ℝ) (v1 : 𝒮₁ → ℝ) (S0 : Ω → 𝒮₀) (S1 : Ω → 𝒮₁) (R : Ω → ℝ) :
    ℕ → Ω → ℝ
  | 0 => fun ω => v0 (S0 ω)
  | 1 => fun ω => v1 (S1 ω)
  | _ => R

noncomputable def μs2 (pe0 pb0 : 𝒜₀ → 𝒮₀ → ℝ) (mu1 : 𝒮₁ → 𝒜₁ → ℝ) (S0 : Ω → 𝒮₀)
    (A0 : Ω → 𝒜₀) (S1 : Ω → 𝒮₁) (A1 : Ω → 𝒜₁) : ℕ → Ω → ℝ
  | 0 => eta pe0 pb0 S0 A0
  | _ => fun ω => mu1 (S1 ω) (A1 ω)

/-! ### The objects of the two-stage Markov value, as Kallus and Uehara print them -/

/-- **The compiled derivative** (AutoEIF's raw output, the same as in the non-Markov model; JMLR Eq. (1) + Ψ at
`T = 1`): `λ₁r₁ − λ₁q₁ + η₀v₁ − η₀q₀ + v₀`, `λ₁ = η₀η₁`. -/
noncomputable def hRepr2 (pe0 pb0 : 𝒜₀ → 𝒮₀ → ℝ) (pe1 pb1 : 𝒜₁ → 𝒮₁ → ℝ)
    (q0 : 𝒮₀ → 𝒜₀ → ℝ) (v0 : 𝒮₀ → ℝ) (q1 : 𝒮₁ → 𝒜₁ → ℝ) (v1 : 𝒮₁ → ℝ)
    (S0 : Ω → 𝒮₀) (A0 : Ω → 𝒜₀) (S1 : Ω → 𝒮₁) (A1 : Ω → 𝒜₁) (R : Ω → ℝ) : Ω → ℝ :=
  fun ω => eta pe0 pb0 S0 A0 ω * eta pe1 pb1 S1 A1 ω * R ω
    - eta pe0 pb0 S0 A0 ω * eta pe1 pb1 S1 A1 ω * q1 (S1 ω) (A1 ω)
    + eta pe0 pb0 S0 A0 ω * v1 (S1 ω) - eta pe0 pb0 S0 A0 ω * q0 (S0 ω) (A0 ω) + v0 (S0 ω)

/-- **JMLR Eq. (3) at `T = 1`**: `φ3 = −Ψ + v₀ + η₀(v₁ − q₀) + μ₁(r₁ − q₁)`, `Ψ = E[v₀]`. -/
noncomputable def phi3_2 (P : Measure[m₀] Ω) (pe0 pb0 : 𝒜₀ → 𝒮₀ → ℝ)
    (q0 : 𝒮₀ → 𝒜₀ → ℝ) (v0 : 𝒮₀ → ℝ) (q1 : 𝒮₁ → 𝒜₁ → ℝ) (v1 : 𝒮₁ → ℝ)
    (mu1 : 𝒮₁ → 𝒜₁ → ℝ) (S0 : Ω → 𝒮₀) (A0 : Ω → 𝒜₀) (S1 : Ω → 𝒮₁) (A1 : Ω → 𝒜₁)
    (R : Ω → ℝ) : Ω → ℝ :=
  fun ω => -(∫ ω', v0 (S0 ω') ∂P) + v0 (S0 ω)
    + eta pe0 pb0 S0 A0 ω * (v1 (S1 ω) - q0 (S0 ω) (A0 ω))
    + mu1 (S1 ω) (A1 ω) * (R ω - q1 (S1 ω) (A1 ω))

/-- **JMLR Eq. (1) at `T = 1`** (the non-Markov EIF): `φ1 = hRepr2 − Ψ`. -/
noncomputable def phi1_2 (P : Measure[m₀] Ω) (pe0 pb0 : 𝒜₀ → 𝒮₀ → ℝ)
    (pe1 pb1 : 𝒜₁ → 𝒮₁ → ℝ) (q0 : 𝒮₀ → 𝒜₀ → ℝ) (v0 : 𝒮₀ → ℝ) (q1 : 𝒮₁ → 𝒜₁ → ℝ)
    (v1 : 𝒮₁ → ℝ) (S0 : Ω → 𝒮₀) (A0 : Ω → 𝒜₀) (S1 : Ω → 𝒮₁) (A1 : Ω → 𝒜₁) (R : Ω → ℝ) :
    Ω → ℝ :=
  fun ω => hRepr2 pe0 pb0 pe1 pb1 q0 v0 q1 v1 S0 A0 S1 A1 R ω - ∫ ω', v0 (S0 ω') ∂P

/-- **`T_M2` at H = 2** — generated from the M2 factorisation
`p(s₀) π^b₀(a₀|s₀) p(s₁|s₀,a₀) π^b₁(a₁|s₁) p(r₁|s₁,a₁)`; equal to the five blocks
`B(s₀) ⊕ B(a₀|s₀) ⊕ B(s₁|s₀,a₀) ⊕ B(a₁|s₁) ⊕ B(r₁|s₁,a₁)` (`tangentM2_two_eq`). -/
noncomputable def TM2 (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (S0 : Ω → 𝒮₀) (A0 : Ω → 𝒜₀)
    (S1 : Ω → 𝒮₁) (A1 : Ω → 𝒜₁) (R : Ω → ℝ) : Submodule ℝ ↥(L2ZeroMean P) :=
  tangentM2 P 1 (σS2 S0 S1 R) (σA2 A0 A1)

theorem tangentM2_two_eq [IsProbabilityMeasure P] (S0 : Ω → 𝒮₀) (A0 : Ω → 𝒜₀) (S1 : Ω → 𝒮₁)
    (A1 : Ω → 𝒜₁) (R : Ω → ℝ) :
    TM2 P S0 A0 S1 A1 R = Blk P ⊥ (sig S0) ⊔ (Blk P (sig S1) (sig A1) ⊔ Blk P (sig S0) (sig A0))
      ⊔ (Blk P (sig S1 ⊔ sig A1) (sig R) ⊔ Blk P (sig S0 ⊔ sig A0) (sig S1)) := by
  have h2 : Finset.range (1 + 1) = insert 1 ({0} : Finset ℕ) := by decide
  simp only [TM2, tangentM2, blkS0, blkA, blkN, h2, Finset.iSup_insert, Finset.iSup_singleton]

namespace MDP2Law

variable {μA₀ : Measure 𝒜₀} {μA₁ : Measure 𝒜₁} {S0 : Ω → 𝒮₀} {A0 : Ω → 𝒜₀} {S1 : Ω → 𝒮₁}
  {A1 : Ω → 𝒜₁} {R : Ω → ℝ} {pe0 pb0 : 𝒜₀ → 𝒮₀ → ℝ} {pe1 pb1 : 𝒜₁ → 𝒮₁ → ℝ}
  {q0 : 𝒮₀ → 𝒜₀ → ℝ} {v0 : 𝒮₀ → ℝ} {q1 : 𝒮₁ → 𝒜₁ → ℝ} {v1 : 𝒮₁ → ℝ} {mu1 : 𝒮₁ → 𝒜₁ → ℝ}

theorem lam1_eq : lam (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1) 1
    = fun ω => eta pe0 pb0 S0 A0 ω * eta pe1 pb1 S1 A1 ω := by
  funext ω
  simp [lam, Finset.prod_range_succ, ηs2]

/-- **Assumption 2 ⇒ `|r₁| ≤ R_max` a.s.** -/
theorem abs_R_le (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    ∃ Rmax : ℝ, ∀ᵐ ω ∂P, |R ω| ≤ Rmax := by
  obtain ⟨Rmax, hR⟩ := h.reward_bdd
  exact ⟨Rmax, hR.mono fun ω hω => by rw [abs_of_nonneg hω.1]; exact hω.2⟩

theorem R_memLp [IsFiniteMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) : MemLp R 2 P := by
  obtain ⟨Rmax, hR⟩ := h.abs_R_le
  exact memLp2_of_bounded h.R_meas.aestronglyMeasurable hR

/-- **The bridge to the generic engine**: an `MDP2Law` is an `MDPValueLaw` at `T = 1`. -/
theorem toValueLaw [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    ∃ C, MDPValueLaw P 1 (σS2 S0 S1 R) (σA2 A0 A1) (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1)
      (qs2 q0 q1 S0 A0 S1 A1) (vs2 v0 v1 S0 S1 R) (μs2 pe0 pb0 mu1 S0 A0 S1 A1) C := by
  obtain ⟨C, hC0, hC1⟩ := h.overlap
  have hb0 := eta_bdd (S := S0) (A := A0) h.pe0_nonneg h.pb0_nonneg hC0
  have hb1 := eta_bdd (S := S1) (A := A1) h.pe1_nonneg h.pb1_nonneg hC1
  have he0 := eta_sm h.pe0_meas h.pb0_meas S0 A0
  have he1 := eta_sm h.pe1_meas h.pb1_meas S1 A1
  refine ⟨max C 0, ?_⟩
  refine
    { S_le := fun t => ?_
      A_le := fun t => ?_
      policy := fun t ht => ?_
      transition := fun t ht => ?_
      η_meas := fun t ht => ?_
      η_bdd := fun t ht => ?_
      q_meas := fun t ht => ?_
      v_meas := fun t ht => ?_
      μ_meas := fun t ht => ?_
      outcome_L2 := ?_
      nuis_q := fun t ht => ?_
      nuis_v := fun t ht => ?_
      nuis_μ := fun t ht => ?_ }
  · rcases t with _ | _ | t
    · exact sig_le h.S0_meas
    · exact sig_le h.S1_meas
    · exact sig_le h.R_meas
  · rcases t with _ | t
    · exact sig_le h.A0_meas
    · exact sig_le h.A1_meas
  · rcases t with _ | _ | t
    · exact markovClause_of_eq rfl
    · exact markovClause_of_preimage A1 h.policy_markov
    · omega
  · rcases t with _ | _ | t
    · exact markovClause_of_eq rfl
    · exact markovClause_of_preimage R h.emission_markov
    · omega
  · rcases t with _ | _ | t
    · exact he0
    · exact he1
    · omega
  · rcases t with _ | _ | t
    · exact hb0
    · exact hb1
    · omega
  · rcases t with _ | _ | t
    · exact comp2_sm h.q0_meas S0 A0
    · exact comp2_sm h.q1_meas S1 A1
    · omega
  · rcases t with _ | _ | _ | t
    · exact comp1_sm h.v0_meas S0
    · exact comp1_sm h.v1_meas S1
    · exact (measurable_sig R).stronglyMeasurable
    · omega
  · rcases t with _ | _ | t
    · exact he0
    · exact comp2_sm h.mu1_meas S1 A1
    · omega
  · exact h.R_memLp
  · rcases t with _ | _ | t
    · exact h.nuis_q0
    · exact h.nuis_q1
    · omega
  · rcases t with _ | _ | t
    · exact h.nuis_v0
    · exact h.nuis_v1
    · omega
  · rcases t with _ | _ | t
    · -- `λ₀ = η₀` is `σ(s₀, a₀)`-measurable and bounded, so `μ₀ = E[λ₀ | s₀, a₀] = η₀`
      have hle : sig S0 ⊔ sig A0 ≤ m₀ := sup_le (sig_le h.S0_meas) (sig_le h.A0_meas)
      have hint : Integrable (eta pe0 pb0 S0 A0) P :=
        Integrable.of_bound (he0.mono hle).aestronglyMeasurable (max C 0)
          (Filter.Eventually.of_forall fun ω => by
            rw [Real.norm_eq_abs, abs_of_nonneg (hb0 ω).1]; exact (hb0 ω).2)
      show P[lam (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1) 0 | sig S0 ⊔ sig A0] =ᵐ[P] eta pe0 pb0 S0 A0
      rw [lam_zero]
      exact Filter.EventuallyEq.of_eq (condExp_of_stronglyMeasurable hle he0 hint)
    · show P[lam (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1) 1 | sig S1 ⊔ sig A1] =ᵐ[P]
        fun ω => mu1 (S1 ω) (A1 ω)
      rw [lam1_eq]
      exact h.nuis_mu1
    · omega

/-! ### The certificate statements (H = 2) -/

theorem hRepr2_eq : hRepr2 pe0 pb0 pe1 pb1 q0 v0 q1 v1 S0 A0 S1 A1 R
    = hRepr 1 (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1) (qs2 q0 q1 S0 A0 S1 A1) (vs2 v0 v1 S0 S1 R) := by
  funext ω
  simp only [hRepr, hRepr2, lam, Finset.sum_range_succ, Finset.prod_range_succ,
    Finset.sum_range_zero, Finset.prod_range_zero, ηs2, qs2, vs2]
  ring

theorem phi3_2_eq : phi3_2 P pe0 pb0 q0 v0 q1 v1 mu1 S0 A0 S1 A1 R
    = phi3Raw P 1 (qs2 q0 q1 S0 A0 S1 A1) (vs2 v0 v1 S0 S1 R) (μs2 pe0 pb0 mu1 S0 A0 S1 A1) := by
  funext ω
  simp only [phi3_2, phi3Raw, Finset.sum_range_succ, Finset.sum_range_zero, qs2, vs2, μs2]
  ring

theorem phi1_2_eq : phi1_2 P pe0 pb0 pe1 pb1 q0 v0 q1 v1 S0 A0 S1 A1 R
    = phi1Raw P 1 (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1) (qs2 q0 q1 S0 A0 S1 A1)
      (vs2 v0 v1 S0 S1 R) := by
  funext ω
  simp only [phi1_2, phi1Raw]
  rw [hRepr2_eq]
  rfl

theorem hRepr2_memLp [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    MemLp (hRepr2 pe0 pb0 pe1 pb1 q0 v0 q1 v1 S0 A0 S1 A1 R) 2 P := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  rw [hRepr2_eq]
  exact hv.hRepr_memLp

theorem phi3_2_memLp [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    MemLp (phi3_2 P pe0 pb0 q0 v0 q1 v1 mu1 S0 A0 S1 A1 R) 2 P := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  rw [phi3_2_eq]
  exact hv.phi3_memLp

theorem phi3_2_mean_zero [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    ∫ ω, phi3_2 P pe0 pb0 q0 v0 q1 v1 mu1 S0 A0 S1 A1 R ω ∂P = 0 := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  rw [phi3_2_eq]
  exact hv.phi3_mean_zero

theorem phi1_2_memLp [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    MemLp (phi1_2 P pe0 pb0 pe1 pb1 q0 v0 q1 v1 S0 A0 S1 A1 R) 2 P := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  rw [phi1_2_eq]
  exact hv.phi1_memLp

theorem phi1_2_mean_zero [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    ∫ ω, phi1_2 P pe0 pb0 pe1 pb1 q0 v0 q1 v1 S0 A0 S1 A1 R ω ∂P = 0 := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  rw [phi1_2_eq]
  exact hv.phi1_mean_zero

/-- Theorem 3's function (Eq. (3)) as a candidate. -/
noncomputable def cand3 [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) : CandidateIF P :=
  ⟨phi3_2 P pe0 pb0 q0 v0 q1 v1 mu1 S0 A0 S1 A1 R, h.phi3_2_memLp, h.phi3_2_mean_zero⟩

/-- Theorem 1's function (Eq. (1), the non-Markov EIF) as a candidate. -/
noncomputable def cand1 [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) : CandidateIF P :=
  ⟨phi1_2 P pe0 pb0 pe1 pb1 q0 v0 q1 v1 S0 A0 S1 A1 R, h.phi1_2_memLp, h.phi1_2_mean_zero⟩

/-- **`dψ`**: the inner product with the compiled (non-Markov) derivative's representer
`hRepr2`, restricted to a tangent space `K`. -/
noncomputable def derivCLM [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1)
    (K : Submodule ℝ ↥(L2ZeroMean P)) : ↥K →L[ℝ] ℝ :=
  (innerSL ℝ (h.hRepr2_memLp.toLp (hRepr2 pe0 pb0 pe1 pb1 q0 v0 q1 v1 S0 A0 S1 A1 R))).comp
    ((L2ZeroMean P).subtypeL.comp K.subtypeL)

theorem cand3_eq [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) {C : ℝ}
    (hv : MDPValueLaw P 1 (σS2 S0 S1 R) (σA2 A0 A1) (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1)
      (qs2 q0 q1 S0 A0 S1 A1) (vs2 v0 v1 S0 S1 R) (μs2 pe0 pb0 mu1 S0 A0 S1 A1) C) :
    (h.cand3).toL2ZeroMean = (hv.cand3).toL2ZeroMean :=
  CandidateIF.toL2ZeroMean_eq_of_aeEq (Filter.EventuallyEq.of_eq phi3_2_eq)

theorem cand1_eq [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) {C : ℝ}
    (hv : MDPValueLaw P 1 (σS2 S0 S1 R) (σA2 A0 A1) (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1)
      (qs2 q0 q1 S0 A0 S1 A1) (vs2 v0 v1 S0 S1 R) (μs2 pe0 pb0 mu1 S0 A0 S1 A1) C) :
    (h.cand1).toL2ZeroMean = (hv.cand1).toL2ZeroMean :=
  CandidateIF.toL2ZeroMean_eq_of_aeEq (Filter.EventuallyEq.of_eq phi1_2_eq)

theorem derivCLM_eq [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) {C : ℝ}
    (hv : MDPValueLaw P 1 (σS2 S0 S1 R) (σA2 A0 A1) (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1)
      (qs2 q0 q1 S0 A0 S1 A1) (vs2 v0 v1 S0 S1 R) (μs2 pe0 pb0 mu1 S0 A0 S1 A1) C)
    (K : Submodule ℝ ↥(L2ZeroMean P)) : h.derivCLM K = hv.derivCLM K := by
  have hL : h.hRepr2_memLp.toLp (hRepr2 pe0 pb0 pe1 pb1 q0 v0 q1 v1 S0 A0 S1 A1 R)
      = hv.hRepr_memLp.toLp (hRepr 1 (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1) (qs2 q0 q1 S0 A0 S1 A1)
        (vs2 v0 v1 S0 S1 R)) :=
    MemLp.toLp_congr _ _ (Filter.EventuallyEq.of_eq hRepr2_eq)
  simp only [derivCLM, MDPValueLaw.derivCLM, hL]

/-- **HEADLINE (H = 2): JMLR Theorem 3's function `φ3 = −Ψ + v₀ + η₀(v₁ − q₀) + μ₁(r₁ − q₁)`
is the efficient influence function, on the M2 tangent space, of the compiled (non-Markov)
derivative `dψ = ⟪λ₁r₁ − λ₁q₁ + η₀v₁ − η₀q₀ + v₀, ·⟫`.** Via StatLean's
`EIF.candidate_isEIF_of_membership`; the projection step is DERIVED from the M2 clauses. -/
theorem mdp2_value_isEIF [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    Pathwise.IsEfficientInfluenceFunction P (TM2 P S0 A0 S1 A1 R)
      (h.derivCLM (TM2 P S0 A0 S1 A1 R)) (h.cand3).toL2ZeroMean := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  rw [h.cand3_eq hv, h.derivCLM_eq hv]
  exact hv.isEIF

/-- **`projection_char` (H = 2)**: `φ3 ∈ T_M2` and `φ1 − φ3 = (λ₁ − μ₁)(r₁ − q₁) ∈ T_M2ᗮ`. -/
theorem projection_char [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    (h.cand3).toL2ZeroMean ∈ TM2 P S0 A0 S1 A1 R ∧
      (h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean ∈ (TM2 P S0 A0 S1 A1 R)ᗮ := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  rw [h.cand3_eq hv, h.cand1_eq hv]
  exact hv.projection_char

/-- **`phi3_mem` (H = 2).** -/
theorem phi3_mem [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    (h.cand3).toL2ZeroMean ∈ TM2 P S0 A0 S1 A1 R :=
  h.projection_char.1

/-- **`resid_perp` (H = 2): `(λ₁ − μ₁)(r₁ − q₁) ∈ T_M2ᗮ`** — THE projection step, derived. -/
theorem resid_perp [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    (h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean ∈ (TM2 P S0 A0 S1 A1 R)ᗮ :=
  h.projection_char.2

/-- **`var_le` (H = 2)**: `‖φ3‖ ≤ ‖φ1‖`. -/
theorem var_le [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    ‖(h.cand3).toL2ZeroMean‖ ≤ ‖(h.cand1).toL2ZeroMean‖ := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  rw [h.cand3_eq hv, h.cand1_eq hv]
  exact hv.var_le

/-- Theorem 1's function is an influence function (not the efficient one) on `T_M2`. -/
theorem cand1_isIF [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    Pathwise.IsInfluenceFunction P (TM2 P S0 A0 S1 A1 R) (h.derivCLM (TM2 P S0 A0 S1 A1 R))
      (h.cand1).toL2ZeroMean := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  rw [h.cand1_eq hv, h.derivCLM_eq hv]
  exact hv.cand1_isIF

/-- The variance gap is `‖(λ₁ − μ₁)(r₁ − q₁)‖²` (Pythagoras). -/
theorem pythagoras [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    ‖(h.cand1).toL2ZeroMean‖ ^ 2 = ‖(h.cand3).toL2ZeroMean‖ ^ 2
      + ‖(h.cand1).toL2ZeroMean - (h.cand3).toL2ZeroMean‖ ^ 2 := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  rw [h.cand3_eq hv, h.cand1_eq hv]
  exact hv.pythagoras

/-- **Assumption 1's μ-clause, DERIVED (H = 2)**: `0 ≤ μ₁ ≤ C²` a.s. (and `μ₀ = η₀ ≤ C`). -/
theorem mu_clause [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    ∃ C : ℝ, (∀ ω, 0 ≤ eta pe0 pb0 S0 A0 ω ∧ eta pe0 pb0 S0 A0 ω ≤ C) ∧
      ∀ᵐ ω ∂P, 0 ≤ mu1 (S1 ω) (A1 ω) ∧ mu1 (S1 ω) (A1 ω) ≤ C ^ 2 := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  refine ⟨C, fun ω => hv.η_bdd 0 (Nat.zero_le _) ω, ?_⟩
  exact hv.μ_bdd (t := 1) le_rfl

/-- **`ci_drop` (H = 2):** for an integrable `f(s₀, a₀)`,
`E[f | s₁, a₁, r₁] = E[f | s₁]` — from the emission and policy clauses. -/
theorem ci_drop2 [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) {f : Ω → ℝ}
    (hf : StronglyMeasurable[sig S0 ⊔ sig A0] f) (hfi : Integrable f P) :
    P[f | sig S1 ⊔ sig A1 ⊔ sig R] =ᵐ[P] P[f | sig S1] := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  have hm := hv.toMarkovMDP
  have hf1 : StronglyMeasurable[Ha (σS2 S0 S1 R) (σA2 A0 A1) 1] f :=
    hf.mono ((SA_le_Ha (σS2 S0 S1 R) (σA2 A0 A1) 0).trans (Ha_mono _ _ (Nat.zero_le 1)))
  have hf1' : StronglyMeasurable[Hs (σS2 S0 S1 R) (σA2 A0 A1) 1] f :=
    hf.mono ((SA_le_Ha (σS2 S0 S1 R) (σA2 A0 A1) 0).trans (Ha_le_Hs_succ _ _ 0))
  have e1 : P[f | sig S1 ⊔ sig A1 ⊔ sig R] =ᵐ[P] P[f | sig S1 ⊔ sig A1] := hm.ci_drop le_rfl hf1 hfi
  have e2 : P[f | sig S1 ⊔ sig A1] =ᵐ[P] P[f | sig S1] := hm.ci_drop_policy le_rfl hf1' hfi
  exact e1.trans e2

/-- **The corrected Theorem 4 at H = 2** (JMLR p. 46, the proof's condition):
`‖φ1‖² − ‖φ3‖² = E[η₁² · var(η₀ | s₁) · var(r₁ | s₁, a₁)]`. The printed
condition of Theorem 4 (`λ_{t−1}` and `r_{t−1} + v_t` non-constant given `(s_{t−1}, a_{t−1})`,
`t ≤ T`) can never hold at `T = 1`; strictness holds exactly when this expectation is positive. -/
theorem gap_two [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    ‖(h.cand1).toL2ZeroMean‖ ^ 2 - ‖(h.cand3).toL2ZeroMean‖ ^ 2
      = ∫ ω, (eta pe1 pb1 S1 A1 ω) ^ 2
          * (P[fun ω => (eta pe0 pb0 S0 A0 ω - (P[eta pe0 pb0 S0 A0 | sig S1]) ω) ^ 2 | sig S1]) ω
          * (P[fun ω => (R ω - q1 (S1 ω) (A1 ω)) ^ 2 | sig S1 ⊔ sig A1]) ω ∂P := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  have hm := hv.toMarkovMDP
  rw [h.cand1_eq hv, h.cand3_eq hv, hv.gap_formula]
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add]
  -- stage 0 contributes nothing: `λ₀ = μ₀ = η₀`
  have h0 : (fun ω => (lam (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1) 0 ω
      - μs2 pe0 pb0 mu1 S0 A0 S1 A1 0 ω) ^ 2) = 0 := by
    funext ω
    simp [lam, ηs2, μs2]
  rw [h0, condExp_zero]
  simp only [Pi.zero_apply, zero_mul, integral_zero, zero_add]
  -- stage 1: `E[(λ₁ − μ₁)² | s₁, a₁] = η₁² var(η₀ | s₁)`
  set e0 := eta pe0 pb0 S0 A0 with he0
  set e1 := eta pe1 pb1 S1 A1 with he1
  obtain ⟨C0, hC0, hC1⟩ := h.overlap
  have hb0 := eta_bdd (S := S0) (A := A0) h.pe0_nonneg h.pb0_nonneg hC0
  have hb1 := eta_bdd (S := S1) (A := A1) h.pe1_nonneg h.pb1_nonneg hC1
  have hle0 : sig S0 ⊔ sig A0 ≤ m₀ := sup_le (sig_le h.S0_meas) (sig_le h.A0_meas)
  have hle1 : sig S1 ⊔ sig A1 ≤ m₀ := sup_le (sig_le h.S1_meas) (sig_le h.A1_meas)
  have hsm0 : StronglyMeasurable[sig S0 ⊔ sig A0] e0 := eta_sm h.pe0_meas h.pb0_meas S0 A0
  have hsm1 : StronglyMeasurable[sig S1 ⊔ sig A1] e1 := eta_sm h.pe1_meas h.pb1_meas S1 A1
  have hab0 : ∀ ω, |e0 ω| ≤ max C0 0 := fun ω => by
    rw [abs_of_nonneg (hb0 ω).1]; exact (hb0 ω).2
  have hab1 : ∀ ω, |e1 ω| ≤ max C0 0 := fun ω => by
    rw [abs_of_nonneg (hb1 ω).1]; exact (hb1 ω).2
  have hi0 : Integrable e0 P := Integrable.of_bound (hsm0.mono hle0).aestronglyMeasurable _
    (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hab0 ω)
  have hHs1 : StronglyMeasurable[Hs (σS2 S0 S1 R) (σA2 A0 A1) 1] e0 :=
    hsm0.mono ((SA_le_Ha (σS2 S0 S1 R) (σA2 A0 A1) 0).trans (Ha_le_Hs_succ _ _ 0))
  -- `μ₁ = η₁ E[η₀ | s₁]`
  have hmu : (fun ω => mu1 (S1 ω) (A1 ω)) =ᵐ[P] fun ω => e1 ω * (P[e0 | sig S1]) ω := by
    have t1 : P[fun ω => e0 ω * e1 ω | sig S1 ⊔ sig A1] =ᵐ[P] fun ω => mu1 (S1 ω) (A1 ω) :=
      h.nuis_mu1
    have t2 : P[fun ω => e0 ω * e1 ω | sig S1 ⊔ sig A1] =ᵐ[P] e1 * P[e0 | sig S1 ⊔ sig A1] := by
      have : (fun ω => e0 ω * e1 ω) = e1 * e0 := by funext ω; simp [mul_comm]
      rw [this]
      exact condExp_stronglyMeasurable_mul_of_bound hle1 hsm1 hi0 (max C0 0)
        (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hab1 ω)
    have t3 : P[e0 | sig S1 ⊔ sig A1] =ᵐ[P] P[e0 | sig S1] :=
      hm.ci_drop_policy (t := 1) le_rfl hHs1 hi0
    filter_upwards [t1, t2, t3] with ω f1 f2 f3
    rw [← f1, f2, Pi.mul_apply, f3]
  -- `(λ₁ − μ₁)² = η₁² (η₀ − E[η₀ | s₁])²`
  have hsq : (fun ω => (lam (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1) 1 ω
      - μs2 pe0 pb0 mu1 S0 A0 S1 A1 1 ω) ^ 2)
      =ᵐ[P] fun ω => e1 ω ^ 2 * (e0 ω - (P[e0 | sig S1]) ω) ^ 2 := by
    filter_upwards [hmu] with ω hω
    simp only [lam1_eq, μs2]
    rw [hω]
    ring
  have hD : StronglyMeasurable[Hs (σS2 S0 S1 R) (σA2 A0 A1) 1]
      (fun ω => (e0 ω - (P[e0 | sig S1]) ω) ^ 2) :=
    (hHs1.sub (stronglyMeasurable_condExp.mono (S_le_Hs (σS2 S0 S1 R) (σA2 A0 A1) 1))).pow 2
  have hDi : Integrable (fun ω => (e0 ω - (P[e0 | sig S1]) ω) ^ 2) P :=
    Integrable.of_bound (hD.mono (hm.Hs_le 1)).aestronglyMeasurable ((max C0 0 + max C0 0) ^ 2)
      (by
        filter_upwards [MarkovMDP.condExp_abs_le_of_bdd (m := sig S1) (P := P) (W := e0)
          (Filter.Eventually.of_forall hab0)] with ω h1
        rw [Real.norm_eq_abs, abs_pow]
        have h2 : |e0 ω - (P[e0 | sig S1]) ω| ≤ max C0 0 + max (max C0 0) 0 :=
          (abs_sub _ _).trans (add_le_add (hab0 ω) h1)
        rw [max_eq_left (le_max_right C0 0)] at h2
        exact pow_le_pow_left₀ (abs_nonneg _) h2 2)
  have hcond : P[fun ω => (lam (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1) 1 ω
      - μs2 pe0 pb0 mu1 S0 A0 S1 A1 1 ω) ^ 2 | sig S1 ⊔ sig A1]
      =ᵐ[P] fun ω => e1 ω ^ 2
        * (P[fun ω => (e0 ω - (P[e0 | sig S1]) ω) ^ 2 | sig S1]) ω := by
    have t1 := condExp_congr_ae (m := sig S1 ⊔ sig A1) hsq
    have t2 : P[fun ω => e1 ω ^ 2 * (e0 ω - (P[e0 | sig S1]) ω) ^ 2 | sig S1 ⊔ sig A1]
        =ᵐ[P] (fun ω => e1 ω ^ 2)
          * P[fun ω => (e0 ω - (P[e0 | sig S1]) ω) ^ 2 | sig S1 ⊔ sig A1] :=
      condExp_stronglyMeasurable_mul_of_bound hle1 (hsm1.pow 2) hDi (max C0 0 ^ 2)
        (Filter.Eventually.of_forall fun ω => by
          rw [Real.norm_eq_abs, abs_pow]
          exact pow_le_pow_left₀ (abs_nonneg _) (hab1 ω) 2)
    have t3 : P[fun ω => (e0 ω - (P[e0 | sig S1]) ω) ^ 2 | sig S1 ⊔ sig A1]
        =ᵐ[P] P[fun ω => (e0 ω - (P[e0 | sig S1]) ω) ^ 2 | sig S1] :=
      hm.ci_drop_policy (t := 1) le_rfl hD hDi
    filter_upwards [t1, t2, t3] with ω f1 f2 f3
    rw [f1, f2, Pi.mul_apply, f3]
  apply integral_congr_ae
  filter_upwards [hcond] with ω hω
  show (P[fun ω => (lam (ηs2 pe0 pb0 pe1 pb1 S0 A0 S1 A1) 1 ω
      - μs2 pe0 pb0 mu1 S0 A0 S1 A1 1 ω) ^ 2 | sig S1 ⊔ sig A1]) ω
      * (P[fun ω => (R ω - q1 (S1 ω) (A1 ω)) ^ 2 | sig S1 ⊔ sig A1]) ω = _
  rw [hω]

/-- **Bridge to the full-history (M1) bindings.** On an M2 law the Markov-form nuisances are
also the full-history ones, so the compiled M1 derivative evaluated with full-history bindings
is the same `L²` element as `hRepr2`: `E[r₁ | H_{a₁}] = q₁(s₁, a₁)`,
`E[η₁ r₁ | H_{s₁}] = v₁(s₁)` (with `H_{a₀} = (s₀, a₀)`, `H_{s₀} = s₀` the stage-0 bindings are
already full-history), and the conditional law of `a₁` given `H_{s₁}` has density
`π^b₁(· | s₁)`, so `η₁` is the full-history ratio. -/
theorem full_history_bindings [IsProbabilityMeasure P]
    (h : MDP2Law P μA₀ μA₁ S0 A0 S1 A1 R pe0 pb0 pe1 pb1 q0 v0 q1 v1 mu1) :
    P[R | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1] =ᵐ[P] (fun ω => q1 (S1 ω) (A1 ω)) ∧
    P[fun ω => eta pe1 pb1 S1 A1 ω * R ω | sig S0 ⊔ sig A0 ⊔ sig S1] =ᵐ[P]
      (fun ω => v1 (S1 ω)) ∧
    (∀ E : Set 𝒜₁, MeasurableSet E → P[ind (A1 ⁻¹' E) | sig S0 ⊔ sig A0 ⊔ sig S1] =ᵐ[P]
      fun ω => ∫ a in E, pb1 a (S1 ω) ∂μA₁) := by
  obtain ⟨C, hv⟩ := h.toValueLaw
  exact ⟨hv.q_hist (t := 1) le_rfl, hv.v_hist (t := 1) le_rfl,
    fun E hE => (h.policy_markov E hE).trans (h.pb1_law E hE)⟩

end MDP2Law

end Instance

#print axioms MDP2Law.toValueLaw
#print axioms MDP2Law.mdp2_value_isEIF
#print axioms MDP2Law.projection_char
#print axioms MDP2Law.phi3_mem
#print axioms MDP2Law.resid_perp
#print axioms MDP2Law.var_le
#print axioms MDP2Law.cand1_isIF
#print axioms MDP2Law.pythagoras
#print axioms MDP2Law.mu_clause
#print axioms MDP2Law.abs_R_le
#print axioms MDP2Law.ci_drop2
#print axioms MDP2Law.full_history_bindings
#print axioms MDP2Law.gap_two
#print axioms tangentM2_two_eq

end AutoEIF.MarkovTangent.MDP2Value

/-! # The Markov bridge: projecting the compiled non-Markov representer onto `T_M2` (H = 2)

AutoEIF derives, for Kallus and Uehara's two-stage policy value, the SAME compiled derivative
as in the non-Markov model M1: `dψ = ⟪hRepr, ·⟫`, `hRepr = λ₁(R − q1) + η₀(v1 − q0) + v0`, with the full-history
density ratios `η₀ = W0`, `η₁ = W1` and the full-history regressions `q1, g1, q0, g0` bound
exactly as in `NMDP2Law`. For the Markov model M2 (JMLR p. 3) it then PROJECTS onto
`T_M2` (p. 44) by replacing the cumulative ratio `λ₁ = η₀ η₁` with
`μ₁ = E[λ₁ | s₁, a₁]` (Table 4, p. 36), here the Mathlib conditional expectation
`P[λ₁ | σ(S1) ⊔ σ(A1)]` (`mu1`). The projected function `cand3Raw` is Theorem 3's
(p. 10, Eq. (3)) at `T = 1`.

The hypotheses (`MDP2DensityLaw`) are the non-Markov `NMDP2Law` -- densities, Assumption 1's η-clause
in density form, Assumption 2 (p. 5), full-history bindings -- at the natural filtration
`σ(S0) ⊆ σ(S0, A0) ⊆ σ(S0, A0, S1) ⊆ σ(S0, A0, S1, A1)` with the Markov evaluation policy
`peM pe`, PLUS the two non-vacuous M2 clauses at `T = 1`. No Markov behaviour-policy DENSITY
is needed: `stage_resid_perp` only needs `W = λ₁` bounded and `σ(H_{a₁})`-measurable,
`ε = R − E[R | s₁, a₁]` in the emission block, and `μ = μ₁`; the emission clause identifies
the compiled full-history regression `q1(H_{a₁}) = E[R | H_{a₁}]` with `E[R | s₁, a₁]`
almost surely (`q1_markov`). -/

namespace AutoEIF.MarkovTangent.MDP2Value

open AsymptoticStatistics.Core.QMDPath

section F02Bridge

/-- **The stage-1 evaluation policy as `NMDP2Value`'s history-reading `pe1`: Markov**
(`π^e(a₁ | s₁)`). M2 "restrict[s] to policies that depend only on the recent state"
(Kallus and Uehara, JMLR 2020, p. 3); the evaluation policy is fixed and known. -/
def peM {σ α : Type*} (pe : α → σ → ℝ) : α → σ → α → σ → ℝ := fun a₁ _ _ s₁ => pe a₁ s₁

/-- **The two-stage Markov law: `NMDP2Law` at the natural filtration with the Markov evaluation
policy, plus Kallus and Uehara's M2 clauses (JMLR 2020, p. 3).** M2 is the model where
"transitions and emissions depend only on the recent state and action ...
P_{rt}(rt | H_{at}) = P_{rt}(rt | st, at), and where we restrict to policies that depend
only on the recent state, πt(at | H_{st}) = πt(at | st)". At `T = 1` (observation
`(s₀, a₀, s₁, a₁, r₁)`, `r₀ ≡ 0`) the transition clause
`P(s₁ | H_{a₀}) = P(s₁ | s₀, a₀)` and the stage-0 policy clause
`π₀(a₀ | H_{s₀}) = π₀(a₀ | s₀)` are VACUOUS (`H_{a₀} = (s₀, a₀)`, `H_{s₀} = s₀`), and the
emission of `r₀ ≡ 0` is degenerate; the two remaining clauses are the fields
`policy_markov` and `emission_markov`, stated in conditional-expectation form on the events
of the new variable. No field mentions a candidate, an influence function, efficiency, or a
tangent space. -/
structure MDP2DensityLaw {Ω : Type*} {m₀ : MeasurableSpace Ω} (P : Measure[m₀] Ω)
    {σ : Type*} [MeasurableSpace σ] (ν : Measure σ) {α : Type*} [MeasurableSpace α]
    (μA : Measure α)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (R : Ω → ℝ)
    (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ)
    (pe : α → σ → ℝ) (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ) (q0 : σ → α → ℝ)
    (g0 : σ → ℝ) : Prop where
  /-- **The non-Markov hypotheses** (`NMDP2Law`: the densities of one law, Kallus and Uehara's
  Assumption 1 η-clause in density form and Assumption 2 (JMLR p. 5), the full-history
  nuisance bindings), at the natural filtration `σ(S0) ⊆ σ(S0, A0) ⊆ σ(S0, A0, S1) ⊆
  σ(S0, A0, S1, A1)`, with the fixed Markov evaluation policy `π^e(a | s)` at both stages
  (`pe0 = pe`, `pe1 = peM pe`). -/
  base : AutoEIF.NMDP2Value.NMDP2Law (sig S0) (sig S0 ⊔ sig A0) (sig S0 ⊔ sig A0 ⊔ sig S1)
    (sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1) P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe (peM pe)
    q1 g1 q0 g0
  /-- Measurability: the terminal reward is a random variable. -/
  R_measurable : Measurable R
  /-- **M2, policies** (JMLR p. 3): "we restrict to policies that depend only on the recent
  state, πt(at | H_{st}) = πt(at | st)" -- at `t = 1`, for every event `E` of the action,
  `P(A1 ∈ E | S0, A0, S1) = P(A1 ∈ E | S1)` almost surely. (At `t = 0` the clause is vacuous:
  `H_{s₀} = s₀`.) -/
  policy_markov : ∀ E : Set α, MeasurableSet E →
    P[ind (A1 ⁻¹' E) | sig S0 ⊔ sig A0 ⊔ sig S1] =ᵐ[P] P[ind (A1 ⁻¹' E) | sig S1]
  /-- **M2, emissions** (JMLR p. 3): "transitions and emissions depend only on the recent
  state and action ... P_{rt}(rt | H_{at}) = P_{rt}(rt | st, at)" -- at `t = 1`, for every
  Borel `E`, `P(R ∈ E | S0, A0, S1, A1) = P(R ∈ E | S1, A1)` almost surely. (The transition
  clause `P(s₁ | H_{a₀}) = P(s₁ | s₀, a₀)` is vacuous at `T = 1`.) -/
  emission_markov : ∀ E : Set ℝ, MeasurableSet E →
    P[ind (R ⁻¹' E) | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1] =ᵐ[P]
      P[ind (R ⁻¹' E) | sig S1 ⊔ sig A1]

section Defs

variable {Ω σ α : Type*} {m₀ : MeasurableSpace Ω}

/-- **The cumulative ratio** `λ₁ = η₀ η₁` (JMLR p. 4), with the full-history ratios
`η₀ = W0` and `η₁ = W1` (the compiled forms `pe·f0/f01` and `pe·f012/f0123`). -/
noncomputable def lam1 (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ)
    (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α)
    (S1 : Ω → σ) (A1 : Ω → α) : Ω → ℝ :=
  fun ω => NMDP2Value.W0 pe f0 f01 S0 A0 ω * NMDP2Value.W1 (peM pe) f012 f0123 S0 A0 S1 A1 ω

/-- **The marginal ratio** `μ₁ = E[λ₁ | s₁, a₁]` (JMLR Table 4, p. 36): the Mathlib
conditional expectation of `λ₁` given `σ(S1) ⊔ σ(A1)`. -/
noncomputable def mu1 [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) :
    Ω → ℝ :=
  P[lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 | sig S1 ⊔ sig A1]

/-- **`μ₁` written generically IS `mu1`.** A candidate's `E[g | A1, S1]` with the ratio
product `g` in any arrangement equal to `λ₁` pointwise, conditioned on `σ(A1, S1)` rendered
as the pullback along the pair map, is `mu1` -- a rewriting lemma for the generated binding
proofs (`sig_pair_swap` + the pointwise identity the generated proof discharges by `ring`).
No hypothesis on the law. -/
theorem mu1_of_pair_AS [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α)
    {g : Ω → ℝ} (hg : g = lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1) :
    P[g | MeasurableSpace.comap (fun ω => (A1 ω, S1 ω)) inferInstance]
      = mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 := by
  unfold mu1
  rw [hg, sig_pair_swap]

/-- The same with the pair written `(S1, A1)`. -/
theorem mu1_of_pair_SA [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α)
    {g : Ω → ℝ} (hg : g = lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1) :
    P[g | MeasurableSpace.comap (fun ω => (S1 ω, A1 ω)) inferInstance]
      = mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 := by
  unfold mu1
  rw [hg, sig_pair]

/-- **The projected candidate** (JMLR Theorem 3, Eq. (3), p. 10, at `T = 1`), written over the
compiled full-history nuisances: `μ₁(R − q1) + η₀(v1 − q0) + v0 − θ`. -/
noncomputable def cand3Raw [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ)
    (q0 : σ → α → ℝ) (g0 : σ → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α)
    (R : Ω → ℝ) (θ : ℝ) : Ω → ℝ :=
  fun ω => mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω * (R ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))
    + NMDP2Value.W0 pe f0 f01 S0 A0 ω * (NMDP2Value.v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω))
    + NMDP2Value.v0 f0 g0 S0 ω - θ

/-- The Markov reward residual `ε₁ = R − E[R | s₁, a₁]`, an element of the emission block
`B(r₁ | s₁, a₁)` (`eps_blk`). -/
noncomputable def epsM [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (S1 : Ω → σ) (A1 : Ω → α) (R : Ω → ℝ) : Ω → ℝ :=
  fun ω => R ω - (P[R | sig S1 ⊔ sig A1]) ω

end Defs

section Helpers

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- Linearity of the integral over three summands. -/
theorem integral_three {f g k : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P)
    (hk : Integrable k P) :
    ∫ ω, (f ω + g ω + k ω) ∂P = ∫ ω, f ω ∂P + ∫ ω, g ω ∂P + ∫ ω, k ω ∂P := by
  have hfg : Integrable (fun ω => f ω + g ω) P := hf.add hg
  rw [integral_add hfg hk, integral_add hf hg]

/-- A difference of two candidates whose raw difference represents an element of `K` lies
in `K`. -/
theorem toL2_sub_mem_of_repIn [IsProbabilityMeasure P] {K : Submodule ℝ ↥(L2ZeroMean P)}
    (φ ψ : CandidateIF P) {r : Ω → ℝ} (hr : RepIn K r)
    (hφψ : ∀ᵐ ω ∂P, φ.raw ω - ψ.raw ω = r ω) :
    φ.toL2ZeroMean - ψ.toL2ZeroMean ∈ K := by
  obtain ⟨x, hx, hxr⟩ := hr
  have heq : φ.toL2ZeroMean - ψ.toL2ZeroMean = x := by
    apply Subtype.ext
    apply Lp.ext
    have e1 := CandidateIF.coeFn_toL2ZeroMean φ
    have e2 := CandidateIF.coeFn_toL2ZeroMean ψ
    have e3 := Lp.coeFn_sub (φ.toL2ZeroMean : Lp ℝ 2 P) (ψ.toL2ZeroMean : Lp ℝ 2 P)
    filter_upwards [e1, e2, e3, hxr, hφψ] with ω f1 f2 f3 f4 f5
    simp only [Submodule.coe_sub] at f3 ⊢
    rw [f3, Pi.sub_apply, f1, f2, f4]
    exact f5
  rw [heq]
  exact hx

end Helpers

namespace MDP2DensityLaw

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  {σ : Type*} [MeasurableSpace σ] {ν : Measure σ} {α : Type*} [MeasurableSpace α]
  {μA : Measure α}
  {S0 : Ω → σ} {A0 : Ω → α} {S1 : Ω → σ} {A1 : Ω → α} {R : Ω → ℝ}
  {f0 : σ → ℝ} {f01 : σ → α → ℝ} {f012 : σ → α → σ → ℝ} {f0123 : σ → α → σ → α → ℝ}
  {pe : α → σ → ℝ} {q1 : σ → α → σ → α → ℝ} {g1 : σ → α → σ → ℝ} {q0 : σ → α → ℝ}
  {g0 : σ → ℝ}

/-! ### The Markov structure -/

/-- **1. The M2 clauses make the law a `MarkovMDP` at `T = 1`** (`s₂ := r₁`): the stage-1
policy clause is `policy_markov`, the stage-1 transition clause (the emission of `r₁`) is
`emission_markov`, and the stage-0 clauses are trivial (`markovClause_of_eq`). -/
theorem toMarkovMDP
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    MarkovMDP P 1 (σS2 S0 S1 R) (σA2 A0 A1) := by
  refine
    { S_le := fun t => ?_
      A_le := fun t => ?_
      policy := fun t ht => ?_
      transition := fun t ht => ?_ }
  · rcases t with _ | _ | t
    · exact sig_le h.base.S0_meas₀
    · exact sig_le h.base.S1_meas₀
    · exact sig_le h.R_measurable
  · rcases t with _ | t
    · exact sig_le h.base.A0_meas₀
    · exact sig_le h.base.A1_meas₀
  · rcases t with _ | _ | t
    · exact markovClause_of_eq rfl
    · exact markovClause_of_preimage A1 h.policy_markov
    · omega
  · rcases t with _ | _ | t
    · exact markovClause_of_eq rfl
    · exact markovClause_of_preimage R h.emission_markov
    · omega

theorem sigSA1_le (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    sig S1 ⊔ sig A1 ≤ m₀ :=
  sup_le (sig_le h.base.S1_meas₀) (sig_le h.base.A1_meas₀)

theorem sigSA1_le_hist (X0 : Ω → σ) (Y0 : Ω → α) (X1 : Ω → σ) (Y1 : Ω → α) :
    sig X1 ⊔ sig Y1 ≤ sig X0 ⊔ sig Y0 ⊔ sig X1 ⊔ sig Y1 :=
  sup_le ((le_sup_right : sig X1 ≤ sig X0 ⊔ sig Y0 ⊔ sig X1).trans le_sup_left) le_sup_right

/-! ### The weight `λ₁` and the marginal ratio `μ₁` -/

theorem lam1_sm (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    StronglyMeasurable[sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1]
      (lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1) :=
  (h.base.W0_sm.mono h.base.sH0_le_sH1).mul h.base.W1_sm

/-- `0 ≤ λ₁ ≤ C²` everywhere (from Assumption 1's η-clause, via `NMDP2Law.lam_bounds`). -/
theorem lam1_bounds
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ ω, 0 ≤ lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 ω
      ∧ lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 ω ≤ C ^ 2 := by
  obtain ⟨C, hC, -, -, e⟩ := h.base.lam_bounds
  exact ⟨C, hC, e⟩

theorem mu1_sm (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    StronglyMeasurable[sig S1 ⊔ sig A1] (mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1) := by
  have _h := h
  unfold mu1
  exact stronglyMeasurable_condExp

/-- **2. Assumption 1's μ-clause at `t = 1`, DERIVED** (JMLR p. 5: "0 ≤ μ_t ≤ C′"):
`0 ≤ μ₁ = E[λ₁ | s₁, a₁] ≤ C²` almost surely. (At `t = 0`, `μ₀ = E[λ₀ | s₀, a₀] = η₀`, whose
bound `0 ≤ η₀ ≤ C` is `NMDP2Law.lam_bounds`.) -/
theorem mu_clause [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    ∃ C : ℝ, ∀ᵐ ω ∂P, 0 ≤ mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω
      ∧ mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω ≤ C ^ 2 := by
  obtain ⟨C, -, e⟩ := h.lam1_bounds
  exact ⟨C, NMDP2Value.condExp_mem_Icc h.sigSA1_le
    ((h.lam1_sm.mono h.base.sH1_le).aestronglyMeasurable) e⟩

theorem mu1_abs [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    ∃ c : ℝ, ∀ᵐ ω ∂P, |mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω| ≤ c := by
  obtain ⟨C, hC⟩ := h.mu_clause
  exact ⟨C ^ 2, hC.mono fun ω hω => by rw [abs_of_nonneg hω.1]; exact hω.2⟩

/-! ### The reward residual: the compiled regression is the Markov one -/

/-- **3. The full-history reward regression is the Markov one**: `q1(H_{a₁})`, bound by
`nuis_q1` to `E[R | H_{a₁}]`, equals `E[R | s₁, a₁]` almost surely -- the emission clause
(`condExp_eq_of_markov`). -/
theorem q1_markov [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    (fun ω => q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) =ᵐ[P] P[R | sig S1 ⊔ sig A1] := by
  have hR : StronglyMeasurable[(sig S1 ⊔ sig A1) ⊔ sig R] R :=
    (measurable_sig R).stronglyMeasurable.mono le_sup_right
  exact h.base.nuis_q1.symm.trans (condExp_eq_of_markov (sigSA1_le_hist S0 A0 S1 A1)
    h.base.sH1_le (sig_le h.R_measurable) (markovClause_of_preimage R h.emission_markov) hR
    (h.base.R_L2.integrable (by norm_num)))

/-- `q1_markov` against a candidate's generic rendering of `σ(A1, S1)`: `E[R | (A1, S1)]`
(pullback along the pair map) is the compiled `q1(H_{a₁})` almost surely. -/
theorem q1_markov_pair_AS [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    P[R | MeasurableSpace.comap (fun ω => (A1 ω, S1 ω)) inferInstance]
      =ᵐ[P] fun ω => q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω) := by
  rw [sig_pair_swap]
  exact h.q1_markov.symm

/-- The same with the pair written `(S1, A1)`. -/
theorem q1_markov_pair_SA [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    P[R | MeasurableSpace.comap (fun ω => (S1 ω, A1 ω)) inferInstance]
      =ᵐ[P] fun ω => q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω) := by
  rw [sig_pair]
  exact h.q1_markov.symm

/-- `ε₁ = R − E[R | s₁, a₁]` is in the emission block `B(r₁ | s₁, a₁)`. -/
theorem eps_blk [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    IsBlk P (sig S1 ⊔ sig A1) (sig R) (epsM P S1 A1 R) :=
  isBlk_sub_condExp (V := sig R) h.sigSA1_le
    ((measurable_sig R).stronglyMeasurable.mono le_sup_right) h.base.R_L2
    stronglyMeasurable_condExp Filter.EventuallyEq.rfl

/-- The compiled stage-1 residual `R − q1` is the Markov residual `ε₁` almost surely. -/
theorem resid_q1_eq [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    (fun ω => R ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) =ᵐ[P] epsM P S1 A1 R := by
  filter_upwards [h.q1_markov] with ω hω
  show R ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω) = R ω - (P[R | sig S1 ⊔ sig A1]) ω
  rw [hω]

/-! ### The three blocks of the projected candidate -/

/-- `v0 − θ` (with `v0 = E[η₀ v1 | S0]` in its conditional-expectation version) is in the
initial-state block `B(s₀)`. -/
theorem v0_blk [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    IsBlk P ⊥ (sig S0) (fun ω =>
      (P[fun ω => NMDP2Value.W0 pe f0 f01 S0 A0 ω * NMDP2Value.v1 f012 g1 S0 A0 S1 ω
        | sig S0]) ω - NMDP2Value.target P pe (peM pe) f0 f01 f012 f0123 S0 A0 S1 A1 R) where
  meas := by
    have h1 : StronglyMeasurable[(⊥ : MeasurableSpace Ω) ⊔ sig S0]
        (P[fun ω => NMDP2Value.W0 pe f0 f01 S0 A0 ω * NMDP2Value.v1 f012 g1 S0 A0 S1 ω
          | sig S0]) := stronglyMeasurable_condExp.mono le_sup_right
    exact h1.sub stronglyMeasurable_const
  memLp := (h.base.W0v1_memLp.condExp (m := sig S0)).sub (memLp_const _)
  centred := by
    rw [condExp_bot]
    refine Filter.Eventually.of_forall fun ω => ?_
    have hi : Integrable (P[fun ω => NMDP2Value.W0 pe f0 f01 S0 A0 ω
        * NMDP2Value.v1 f012 g1 S0 A0 S1 ω | sig S0]) P := integrable_condExp
    simp only [Pi.zero_apply]
    rw [integral_sub hi (integrable_const _), integral_congr_ae h.base.nuis_v0,
      h.base.v0_integral]
    simp

/-- The stage-0 term `η₀(v1 − q0)` (with `v1 = E[η₁ R | H_{s₁}]` in its
conditional-expectation version) is in the transition block `B(s₁ | s₀, a₀)`. -/
theorem stage0_blk [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    IsBlk P (sig S0 ⊔ sig A0) (sig S1) (fun ω => NMDP2Value.W0 pe f0 f01 S0 A0 ω
      * ((P[fun ω => NMDP2Value.W1 (peM pe) f012 f0123 S0 A0 S1 A1 ω * R ω
          | sig S0 ⊔ sig A0 ⊔ sig S1]) ω - q0 (S0 ω) (A0 ω))) := by
  obtain ⟨C, hC⟩ := h.base.W0_abs_le
  have hε : IsBlk P (sig S0 ⊔ sig A0) (sig S1) (fun ω =>
      (P[fun ω => NMDP2Value.W1 (peM pe) f012 f0123 S0 A0 S1 A1 ω * R ω
        | sig S0 ⊔ sig A0 ⊔ sig S1]) ω - q0 (S0 ω) (A0 ω)) :=
    isBlk_sub_condExp h.base.sH0_le_m stronglyMeasurable_condExp
      (h.base.W1R_memLp.condExp (m := sig S0 ⊔ sig A0 ⊔ sig S1)) h.base.q0_sm
      ((condExp_congr_ae h.base.nuis_v1).trans h.base.nuis_q0)
  exact hε.mul_left h.base.sH0_le_m h.base.W0_sm (Filter.Eventually.of_forall hC)

/-- The stage-1 term `μ₁ ε₁` is in the emission block `B(r₁ | s₁, a₁)`. -/
theorem stage1_blk [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    IsBlk P (sig S1 ⊔ sig A1) (sig R) (fun ω =>
      mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω * epsM P S1 A1 R ω) := by
  obtain ⟨c, hc⟩ := h.mu1_abs
  exact h.eps_blk.mul_left h.sigSA1_le h.mu1_sm hc

/-- The projected candidate is, almost surely, the sum of its three block components. -/
theorem cand3Raw_ae [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    cand3Raw P pe f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R
        (NMDP2Value.target P pe (peM pe) f0 f01 f012 f0123 S0 A0 S1 A1 R) =ᵐ[P]
      fun ω => ((P[fun ω => NMDP2Value.W0 pe f0 f01 S0 A0 ω * NMDP2Value.v1 f012 g1 S0 A0 S1 ω
          | sig S0]) ω - NMDP2Value.target P pe (peM pe) f0 f01 f012 f0123 S0 A0 S1 A1 R)
        + NMDP2Value.W0 pe f0 f01 S0 A0 ω
          * ((P[fun ω => NMDP2Value.W1 (peM pe) f012 f0123 S0 A0 S1 A1 ω * R ω
            | sig S0 ⊔ sig A0 ⊔ sig S1]) ω - q0 (S0 ω) (A0 ω))
        + mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω * epsM P S1 A1 R ω := by
  filter_upwards [h.base.nuis_v0, h.base.nuis_v1, h.resid_q1_eq] with ω e0 e1 e2
  simp only [cand3Raw]
  rw [e0, e1, e2]
  ring

/-! ### The projected candidate -/

/-- **4. The projected candidate is square integrable and has mean zero.** -/
theorem cand3_memLp_and_mean_zero [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    MemLp (cand3Raw P pe f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R
        (NMDP2Value.target P pe (peM pe) f0 f01 f012 f0123 S0 A0 S1 A1 R)) 2 P
      ∧ ∫ ω, cand3Raw P pe f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R
        (NMDP2Value.target P pe (peM pe) f0 f01 f012 f0123 S0 A0 S1 A1 R) ω ∂P = 0 := by
  have hA := h.v0_blk
  have hB := h.stage0_blk
  have hC := h.stage1_blk
  have hae := h.cand3Raw_ae
  refine ⟨MemLp.ae_eq hae.symm ((hA.memLp.add hB.memLp).add hC.memLp), ?_⟩
  rw [integral_congr_ae hae, integral_three hA.integrable hB.integrable hC.integrable,
    hA.integral_eq_zero bot_le, hB.integral_eq_zero h.base.sH0_le_m,
    hC.integral_eq_zero h.sigSA1_le]
  norm_num

/-- **5. The projected candidate** (Theorem 3's function over the compiled nuisances) as a
StatLean candidate. -/
noncomputable def cand3 [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    CandidateIF P where
  raw := cand3Raw P pe f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R
    (NMDP2Value.target P pe (peM pe) f0 f01 f012 f0123 S0 A0 S1 A1 R)
  memLp2 := h.cand3_memLp_and_mean_zero.1
  mean_zero := h.cand3_memLp_and_mean_zero.2

/-- **6. The projected candidate lies in `T_M2`** (JMLR p. 44): `v0 − θ ∈ B(s₀)`,
`η₀(v1 − q0) ∈ B(s₁ | s₀, a₀)`, `μ₁(R − q1) ∈ B(r₁ | s₁, a₁)`. -/
theorem cand3_mem [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    h.cand3.toL2ZeroMean ∈ TM2 P S0 A0 S1 A1 R := by
  apply CandidateIF_mem_of_repIn
  have hA := (h.v0_blk.repIn bot_le).mono
    (MDPValueLaw.blkS0_le_tangent (P := P) (T := 1) (σS := σS2 S0 S1 R) (σA := σA2 A0 A1))
  have hB := (h.stage0_blk.repIn h.base.sH0_le_m).mono
    (MDPValueLaw.blkN_le_tangent (P := P) (T := 1) (σS := σS2 S0 S1 R) (σA := σA2 A0 A1)
      (t := 0) (Nat.zero_le 1))
  have hC := (h.stage1_blk.repIn h.sigSA1_le).mono
    (MDPValueLaw.blkN_le_tangent (P := P) (T := 1) (σS := σS2 S0 S1 R) (σA := σA2 A0 A1)
      (t := 1) le_rfl)
  exact ((hA.add hB).add hC).congr h.cand3Raw_ae.symm

/-- `φ1 − φ3 = (λ₁ − μ₁)(R − q1)`, pointwise. -/
theorem cand_sub_raw (θ : ℝ) (ω : Ω) :
    NMDP2Value.candidateRaw pe (peM pe) f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R θ ω
      - cand3Raw P pe f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R θ ω
      = (lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 ω - mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω)
        * (R ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) := by
  simp only [NMDP2Value.candidateRaw, NMDP2Value.hRepr, cand3Raw, lam1]
  ring

/-- **The stage-1 Markov residual is orthogonal to `T_M2`**: `stage_resid_perp` at `t = 1`
with `W = λ₁` (bounded, `σ(H_{a₁})`-measurable), `ε = ε₁` (emission block), `μ = μ₁`. -/
theorem stage1_perp [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    RepIn (TM2 P S0 A0 S1 A1 R)ᗮ (fun ω =>
      (lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 ω - mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω)
        * epsM P S1 A1 R ω) := by
  obtain ⟨C, -, e⟩ := h.lam1_bounds
  have hWb : ∀ᵐ ω ∂P, |lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 ω| ≤ C ^ 2 :=
    Filter.Eventually.of_forall fun ω => by rw [abs_of_nonneg (e ω).1]; exact (e ω).2
  exact h.toMarkovMDP.stage_resid_perp (t := 1) le_rfl
    (W := lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1) (ε := epsM P S1 A1 R)
    (μ := mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1) h.lam1_sm hWb h.eps_blk h.mu1_sm
    Filter.EventuallyEq.rfl

/-- **7. THE projection step**: `φ1 − φ3 = (λ₁ − μ₁)(R − q1) ∈ T_M2ᗮ`, DERIVED from the M2
clauses (emission: `q1 = E[R | s₁, a₁]` a.s. and `ci_drop`; policy: later policy blocks)
via `stage_resid_perp`. -/
theorem resid_perp [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    (NMDP2Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean
      ∈ (TM2 P S0 A0 S1 A1 R)ᗮ := by
  refine toL2_sub_mem_of_repIn _ _ h.stage1_perp ?_
  filter_upwards [h.resid_q1_eq] with ω hω
  show NMDP2Value.candidateRaw pe (peM pe) f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R
      (NMDP2Value.target P pe (peM pe) f0 f01 f012 f0123 S0 A0 S1 A1 R) ω
    - cand3Raw P pe f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R
      (NMDP2Value.target P pe (peM pe) f0 f01 f012 f0123 S0 A0 S1 A1 R) ω = _
  rw [cand_sub_raw, hω]

/-- **8. The projection characterisation**: `φ3 ∈ T_M2` and `φ1 − φ3 ∈ T_M2ᗮ` (JMLR
Remark 6: `φ3` is the projection of the M1 EIF `φ1` onto `T_M2`). -/
theorem projection_char [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    h.cand3.toL2ZeroMean ∈ TM2 P S0 A0 S1 A1 R
      ∧ (NMDP2Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean
        ∈ (TM2 P S0 A0 S1 A1 R)ᗮ :=
  ⟨h.cand3_mem, h.resid_perp⟩

/-! ### The EIF statements -/

/-- `⟪φ1, g⟫ = ⟪hRepr, g⟫` on `L²₀(P)`: the compiled candidate is `hRepr − E hRepr`. -/
theorem inner_cand1 [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0)
    (g : ↥(L2ZeroMean P)) :
    ⟪(NMDP2Value.candidate h.base).toL2ZeroMean, g⟫_ℝ
      = ⟪h.base.hRepr_memLp.toLp
          (NMDP2Value.hRepr pe (peM pe) f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R),
        (g : Lp ℝ 2 P)⟫_ℝ := by
  refine inner_centred_eq h.base.hRepr_memLp (NMDP2Value.candidate h.base) (fun ω => ?_) g
  show NMDP2Value.hRepr pe (peM pe) f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω
      - NMDP2Value.target P pe (peM pe) f0 f01 f012 f0123 S0 A0 S1 A1 R
    = NMDP2Value.hRepr pe (peM pe) f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω
      - ∫ ω', NMDP2Value.hRepr pe (peM pe) f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R ω' ∂P
  rw [h.base.hRepr_integral]

theorem derivCLM_apply [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0)
    (K : Submodule ℝ ↥(L2ZeroMean P)) (g : ↥K) :
    NMDP2Value.derivCLM h.base K g
      = ⟪h.base.hRepr_memLp.toLp
          (NMDP2Value.hRepr pe (peM pe) f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R),
        ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ := by
  simp only [NMDP2Value.derivCLM, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

/-- The compiled (M1) candidate is an influence function of the compiled derivative on
every tangent space `K`. -/
theorem cand1_isIF [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0)
    (K : Submodule ℝ ↥(L2ZeroMean P)) :
    Pathwise.IsInfluenceFunction P K (NMDP2Value.derivCLM h.base K)
      (NMDP2Value.candidate h.base).toL2ZeroMean := by
  intro g
  rw [h.inner_cand1, h.derivCLM_apply]

/-- If `φ3 ∈ K` and `φ1 − φ3 ⊥ K`, then `φ3` is the EIF of the compiled derivative on `K`
(StatLean's `EIF.candidate_isEIF_of_membership`). -/
theorem isEIF_of_orth [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0)
    (K : Submodule ℝ ↥(L2ZeroMean P)) (hmem : h.cand3.toL2ZeroMean ∈ K)
    (horth : (NMDP2Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean ∈ Kᗮ) :
    Pathwise.IsEfficientInfluenceFunction P K (NMDP2Value.derivCLM h.base K)
      h.cand3.toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_membership ?_ hmem
  intro g
  have hperp : ⟪(NMDP2Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean,
      (g : ↥(L2ZeroMean P))⟫_ℝ = 0 :=
    Submodule.inner_left_of_mem_orthogonal g.2 horth
  have hsub : ⟪(NMDP2Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean,
      (g : ↥(L2ZeroMean P))⟫_ℝ
      = ⟪(NMDP2Value.candidate h.base).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
        - ⟪h.cand3.toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ :=
    inner_sub_left _ _ _
  have h1 : ⟪(NMDP2Value.candidate h.base).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
      = NMDP2Value.derivCLM h.base K g := h.cand1_isIF K g
  have key : ⟪h.cand3.toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
      = ⟪(NMDP2Value.candidate h.base).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ := by
    linarith
  exact key.trans h1

/-- **9. HEADLINE (H = 2): the projected candidate is the efficient influence function
of the COMPILED derivative `dψ = ⟪hRepr, ·⟫` on `T_M2`** (JMLR Theorem 3, p. 10), at every
law satisfying `MDP2DensityLaw`. -/
theorem mdp2_value_isEIF [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    Pathwise.IsEfficientInfluenceFunction P (TM2 P S0 A0 S1 A1 R)
      (NMDP2Value.derivCLM h.base (TM2 P S0 A0 S1 A1 R)) h.cand3.toL2ZeroMean :=
  h.isEIF_of_orth _ h.cand3_mem h.resid_perp

/-- **10. HEADLINE WITH THE TANGENT CONNECTION PROVED**: there is a tangent specification
whose every generator is the score of a QMD path through `P` all of whose laws satisfy the M2
clauses (`MarkovMDP` at `T = 1`), whose tangent space (closed linear span) is the closure of
`T_M2`, and relative to which the projected candidate is the efficient influence function of
the compiled derivative. -/
theorem mdp2_value_isEIF_qmd [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    ∃ spec : TangentAbstract.TangentSpec P,
      (∀ x ∈ spec.carrier, ∃ γ : QMDPath P, γ.score = x ∧ γ.dominating = P ∧
        ∀ t, MarkovMDP (γ.curve t) 1 (σS2 S0 S1 R) (σA2 A0 A1)) ∧
      TangentAbstract.tangentSpace spec = (TM2 P S0 A0 S1 A1 R).topologicalClosure ∧
      Pathwise.IsEfficientInfluenceFunction P (TangentAbstract.tangentSpace spec)
        (NMDP2Value.derivCLM h.base (TangentAbstract.tangentSpace spec))
        h.cand3.toL2ZeroMean := by
  have hM := h.toMarkovMDP
  have hconn : TangentAbstract.tangentSpace hM.m2TangentSpec
      = (TM2 P S0 A0 S1 A1 R).topologicalClosure := hM.tangent_connection.symm
  refine ⟨hM.m2TangentSpec, fun x hx => hM.m2Scores_isModelScore hx, hconn, ?_⟩
  refine h.isEIF_of_orth _ ?_ ?_
  · rw [hconn]
    exact Submodule.le_topologicalClosure _ h.cand3_mem
  · rw [hconn]
    exact mem_orth_closure h.resid_perp

/-- **11. `var_le`**: `‖φ3‖ ≤ ‖φ1‖` (Theorem 4's inequality; StatLean's
`efficient_bound_eq_sqNorm`). -/
theorem var_le [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    ‖h.cand3.toL2ZeroMean‖ ≤ ‖(NMDP2Value.candidate h.base).toL2ZeroMean‖ :=
  EIF.efficient_bound_eq_sqNorm h.mdp2_value_isEIF (h.cand1_isIF _)

/-- **Pythagoras**: `‖φ1‖² = ‖φ3‖² + ‖φ1 − φ3‖²`; the variance gap is the squared norm of the
projected-away residual `(λ₁ − μ₁)(R − q1)`. -/
theorem pythagoras [IsProbabilityMeasure P]
    (h : MDP2DensityLaw P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123 pe q1 g1 q0 g0) :
    ‖(NMDP2Value.candidate h.base).toL2ZeroMean‖ ^ 2 = ‖h.cand3.toL2ZeroMean‖ ^ 2
      + ‖(NMDP2Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean‖ ^ 2 := by
  have hperp : ⟪h.cand3.toL2ZeroMean,
      (NMDP2Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean⟫_ℝ = 0 :=
    Submodule.inner_right_of_mem_orthogonal h.cand3_mem h.resid_perp
  have hsum : h.cand3.toL2ZeroMean
      + ((NMDP2Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean)
      = (NMDP2Value.candidate h.base).toL2ZeroMean := by abel
  have := norm_add_sq_real h.cand3.toL2ZeroMean
    ((NMDP2Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean)
  rw [hperp, mul_zero, add_zero, hsum] at this
  exact this

end MDP2DensityLaw

end F02Bridge

#print axioms MDP2DensityLaw.toMarkovMDP
#print axioms MDP2DensityLaw.mu_clause
#print axioms MDP2DensityLaw.q1_markov
#print axioms MDP2DensityLaw.cand3_memLp_and_mean_zero
#print axioms MDP2DensityLaw.cand3
#print axioms MDP2DensityLaw.cand3_mem
#print axioms MDP2DensityLaw.resid_perp
#print axioms MDP2DensityLaw.projection_char
#print axioms MDP2DensityLaw.mdp2_value_isEIF
#print axioms MDP2DensityLaw.mdp2_value_isEIF_qmd
#print axioms MDP2DensityLaw.var_le
#print axioms MDP2DensityLaw.pythagoras

end AutoEIF.MarkovTangent.MDP2Value

/-!
# Witness: the two-stage Markov hypotheses are satisfiable, and the projection genuinely moves the candidate

A theorem whose hypotheses nothing satisfies says nothing. This section proves that the very
`MDP2DensityLaw` the two-stage headlines quantify over (the prelude above is embedded verbatim) is
inhabited by a 32-atom law, and that at that law the projection is NOT the identity: the
compiled (M1) candidate `φ1` and the projected candidate `φ3` are different elements of
`L²₀(P)`, and `‖φ3‖ < ‖φ1‖`.

## The law (32 atoms), adapted from the non-Markov two-stage witness

`O = (((S0, A0), (S1, A1)), V)`: Boolean states and actions and an unobserved fair sign `V`;
reference measures `ν = μA = unif2`.

* `P(S0 = s) = 1/2`; the stage-0 behaviour policy `π^b_0(T | T) = 1/4`, `π^b_0(T | F) = 1/2`;
* the transition `P(S1 = T | s0, a0)` is `1/2, 1/4, 3/4, 1/2` at `TT, TF, FT, FF` (it reads
  the action, as M2 allows);
* the stage-1 behaviour policy is MARKOV: `π^b_1(T | s1) = 1/4` if `s1 = T`, `1/2` if `s1 = F`;
* the reward is MARKOV: `R = r(s1, a1) + sgn V`, `r = 2 + [a1] + [s1]`, so `1 ≤ R ≤ 5`
  (Assumption 2 with `R_max = 5`) and `R` is stochastic given `(s1, a1)`;
* the evaluation policy `pe(a, s) = 3/2` if `a = s`, `1/2` otherwise (density w.r.t. `μA`),
  at both stages (`peM pe` at stage 1).

Densities: `f0 = 1`, `f01 = 2 π^b_0`, `f012 = 4 π^b_0 P(s1 | s0, a0)`,
`f0123 = 8 π^b_0 P(s1 | s0, a0) π^b_1(a1 | s1)`. Assumption 1's η-clause holds with `C = 3`.
Nuisances: `q1 = r(s1, a1)`; `v1 = 2 + [s1] + (3/4 or 1/4)`; `q0 = 3, 21/8, 27/8, 3`;
`v0(T) = 93/32`, `v0(F) = 99/32`.

## Non-degeneracy

`η₀` is NOT constant given `s1`: on the fibre `(s1, a1) = (T, T)` the cumulative ratio
`λ₁ = η₀ η₁` takes the values `9` (at `(s0, a0) = (T, T)`) and `1` (at `(T, F)`), while
`μ₁ = E[λ₁ | s1, a1]` is constant on the fibre; since `R − q1 = sgn V = ±1`, the residual
`φ1 − φ3 = (λ₁ − μ₁)(R − q1)` is non-zero in `L²` (`witness_projection_nontrivial`,
`witness_strict`).
-/

namespace AutoEIF.MDP2ValueWitness

open MeasureTheory
open AutoEIF.MarkovTangent AutoEIF.MarkovTangent.MDP2Value
open scoped ENNReal InnerProductSpace

noncomputable section

/-! ## §W1 The reference measure and the noise -/

/-- The uniform probability on `Bool`: the reference measure `ν = μA`, and the law of `V`. -/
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
def bI (b : Bool) : ℝ := if b then 1 else 0

@[simp] theorem bI_true : bI true = 1 := rfl
@[simp] theorem bI_false : bI false = 0 := rfl

/-! ## §W2 The tables -/

/-- The stage-0 behaviour policy `π^b_0(a0 | s0)`. -/
def pb0W : Bool → Bool → ℝ
  | true, true => 1 / 4
  | true, false => 3 / 4
  | false, true => 1 / 2
  | false, false => 1 / 2

/-- The transition `P(S1 = s1 | s0, a0)` (reads the action, as M2 allows). -/
def trW : Bool → Bool → Bool → ℝ
  | true, true, true => 1 / 2
  | true, true, false => 1 / 2
  | true, false, true => 1 / 4
  | true, false, false => 3 / 4
  | false, true, true => 3 / 4
  | false, true, false => 1 / 4
  | false, false, true => 1 / 2
  | false, false, false => 1 / 2

/-- The stage-1 behaviour policy `π^b_1(a1 | s1)`: MARKOV. -/
def pb1M : Bool → Bool → ℝ
  | true, true => 1 / 4
  | true, false => 3 / 4
  | false, true => 1 / 2
  | false, false => 1 / 2

/-- The joint density of `(S0, A0, S1, A1)` w.r.t. `(unif2 ⊗ unif2) ⊗ (unif2 ⊗ unif2)`. -/
def f0123W (s a s' a' : Bool) : ℝ := 8 * pb0W s a * trW s a s' * pb1M s' a'

/-- The density of `(S0, A0, S1)`. -/
def f012W (s a s' : Bool) : ℝ := 4 * pb0W s a * trW s a s'

/-- The density of `(S0, A0)`. -/
def f01W (s a : Bool) : ℝ := 2 * pb0W s a

/-- The initial-state density (`P(S0 = s) = 1/2`). -/
def f0W (_s : Bool) : ℝ := 1

/-- The evaluation policy as a density w.r.t. `μA`: `π^e(a = s | s) = 3/4`. -/
def peW : Bool → Bool → ℝ
  | true, true => 3 / 2
  | false, true => 1 / 2
  | true, false => 1 / 2
  | false, false => 3 / 2

/-- The mean reward `r = 2 + [a1] + [s1]`: MARKOV (reads only `(s1, a1)`). -/
def rW (s' a' : Bool) : ℝ := 2 + bI a' + bI s'

/-- The full-history reward regression `q1(H_a1) = r(s1, a1)`. -/
def q1W (_s _a s' a' : Bool) : ℝ := rW s' a'

/-- The stage-1 value `v1 = Σ_a1 π^e(a1 | s1) r(s1, a1)`. -/
def v1W (s' : Bool) : ℝ := 2 + bI s' + (if s' then 3 / 4 else 1 / 4)

/-- `g1 = v1/f012`. -/
def g1W (s a s' : Bool) : ℝ := v1W s' / f012W s a s'

/-- The stage-0 regression `q0 = E[v1 | S0, A0]`. -/
def q0W : Bool → Bool → ℝ
  | true, true => 3
  | true, false => 21 / 8
  | false, true => 27 / 8
  | false, false => 3

/-- `g0 = v0/f0 = v0`, the initial value. -/
def g0W : Bool → ℝ
  | true => 93 / 32
  | false => 99 / 32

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
@[simp] theorem pb1M_tt : pb1M true true = 1 / 4 := rfl
@[simp] theorem pb1M_tf : pb1M true false = 3 / 4 := rfl
@[simp] theorem pb1M_ft : pb1M false true = 1 / 2 := rfl
@[simp] theorem pb1M_ff : pb1M false false = 1 / 2 := rfl
@[simp] theorem peW_tt : peW true true = 3 / 2 := rfl
@[simp] theorem peW_ft : peW false true = 1 / 2 := rfl
@[simp] theorem peW_tf : peW true false = 1 / 2 := rfl
@[simp] theorem peW_ff : peW false false = 3 / 2 := rfl
@[simp] theorem q0W_tt : q0W true true = 3 := rfl
@[simp] theorem q0W_tf : q0W true false = 21 / 8 := rfl
@[simp] theorem q0W_ft : q0W false true = 27 / 8 := rfl
@[simp] theorem q0W_ff : q0W false false = 3 := rfl
@[simp] theorem g0W_t : g0W true = 93 / 32 := rfl
@[simp] theorem g0W_f : g0W false = 99 / 32 := rfl

theorem pb0W_pos (s a : Bool) : 0 < pb0W s a := by cases s <;> cases a <;> norm_num
theorem trW_pos (s a s' : Bool) : 0 < trW s a s' := by
  cases s <;> cases a <;> cases s' <;> norm_num
theorem pb1M_pos (s' a' : Bool) : 0 < pb1M s' a' := by cases s' <;> cases a' <;> norm_num
theorem pb1M_sum (s' : Bool) : pb1M s' true + pb1M s' false = 1 := by cases s' <;> norm_num

theorem f0123W_pos (s a s' a' : Bool) : 0 < f0123W s a s' a' := by
  unfold f0123W
  have := pb0W_pos s a; have := trW_pos s a s'; have := pb1M_pos s' a'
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
  linear_combination (-(4 * pb0W s a * trW s a s')) * pb1M_sum s'

/-- **The binding `marg0`**: `f0(s0) = ∫ f01(s0, a0) dμA(a0)`. -/
theorem f0W_marginal (s : Bool) : f0W s = ∫ a, f01W s a ∂unif2 := by
  rw [integral_unif2]
  unfold f0W f01W
  cases s <;> norm_num

/-! ## §W3 The law and the sample space -/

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

/-- The atom sum with `s1` outermost. -/
theorem integral_atom_s1 (f : ΩW → ℝ) :
    ∫ ω, f ω ∂PW = ∑ s' : Bool, ∑ s : Bool, ∑ a : Bool, ∑ a' : Bool, ∑ v : Bool,
      f0123W s a s' a' / 32 * f (((s, a), (s', a')), v) := by
  rw [integral_atom]
  simp only [Fintype.sum_bool]
  ring

/-- The atom sum with `(s1, a1)` outermost. -/
theorem integral_atom_sa1 (f : ΩW → ℝ) :
    ∫ ω, f ω ∂PW = ∑ s' : Bool, ∑ a' : Bool, ∑ s : Bool, ∑ a : Bool, ∑ v : Bool,
      f0123W s a s' a' / 32 * f (((s, a), (s', a')), v) := by
  rw [integral_atom]
  simp only [Fintype.sum_bool]
  ring

theorem holds_at_atom {p : ΩW → Prop} (h : ∀ᵐ ω ∂PW, p ω) (x : ΩW) : p x := by
  by_contra hx
  refine PW_singleton_ne_zero x (measure_mono_null (fun y hy => ?_) (ae_iff.1 h))
  rw [Set.mem_singleton_iff.1 hy]
  exact hx

theorem eq_at_atom {f g : ΩW → ℝ} (h : f =ᵐ[PW] g) (x : ΩW) : f x = g x := holds_at_atom h x

/-! ## §W4 The observation and the σ-algebras -/

def S0W (ω : ΩW) : Bool := ω.1.1.1
def A0W (ω : ΩW) : Bool := ω.1.1.2
def S1W (ω : ΩW) : Bool := ω.1.2.1
def A1W (ω : ΩW) : Bool := ω.1.2.2

/-- The reward `R = r(S1, A1) + sgn V`: bounded, stochastic given `(S1, A1)`. -/
def RW (ω : ΩW) : ℝ := rW (S1W ω) (A1W ω) + sgn ω.2

@[simp] theorem S0W_mk (s a s' a' v : Bool) : S0W (((s, a), (s', a')), v) = s := rfl
@[simp] theorem A0W_mk (s a s' a' v : Bool) : A0W (((s, a), (s', a')), v) = a := rfl
@[simp] theorem S1W_mk (s a s' a' v : Bool) : S1W (((s, a), (s', a')), v) = s' := rfl
@[simp] theorem A1W_mk (s a s' a' v : Bool) : A1W (((s, a), (s', a')), v) = a' := rfl
@[simp] theorem RW_mk (s a s' a' v : Bool) :
    RW (((s, a), (s', a')), v) = rW s' a' + sgn v := rfl

theorem RW_bounds (ω : ΩW) : 0 ≤ RW ω ∧ RW ω ≤ 5 := by
  obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, v⟩ := ω
  cases s' <;> cases a' <;> cases v <;> norm_num [rW]

/-- The ambient σ-algebra, NAMED. -/
@[reducible] def mFull : MeasurableSpace ΩW := inferInstance

/-- `σ(S0)`. -/
@[reducible] def sS0W : MeasurableSpace ΩW :=
  MeasurableSpace.comap S0W (inferInstance : MeasurableSpace Bool)

/-- `σ(S0, A0)`. -/
@[reducible] def sH0W : MeasurableSpace ΩW :=
  MeasurableSpace.comap (fun ω : ΩW => ω.1.1) (inferInstance : MeasurableSpace (Bool × Bool))

/-- `σ(S0, A0, S1)`. -/
@[reducible] def sS1W : MeasurableSpace ΩW :=
  MeasurableSpace.comap (fun ω : ΩW => (ω.1.1, ω.1.2.1))
    (inferInstance : MeasurableSpace ((Bool × Bool) × Bool))

/-- `σ(S0, A0, S1, A1)`. -/
@[reducible] def sH1W : MeasurableSpace ΩW :=
  MeasurableSpace.comap (fun ω : ΩW => ω.1) (inferInstance : MeasurableSpace HW)

/-- `σ(S1)`. -/
@[reducible] def sS1oW : MeasurableSpace ΩW :=
  MeasurableSpace.comap S1W (inferInstance : MeasurableSpace Bool)

/-- `σ(S1, A1)`. -/
@[reducible] def sSA1W : MeasurableSpace ΩW :=
  MeasurableSpace.comap (fun ω : ΩW => ω.1.2) (inferInstance : MeasurableSpace (Bool × Bool))

theorem sH1W_le : sH1W ≤ mFull := measurable_fst.comap_le
theorem sSA1W_le : sSA1W ≤ mFull := (measurable_snd.comp measurable_fst).comap_le

theorem G1_meas : Measurable[sH1W] (fun ω : ΩW => ω.1) := measurable_iff_comap_le.mpr le_rfl
theorem GS1_meas : Measurable[sS1W] (fun ω : ΩW => (ω.1.1, ω.1.2.1)) :=
  measurable_iff_comap_le.mpr le_rfl
theorem G0_meas : Measurable[sH0W] (fun ω : ΩW => ω.1.1) := measurable_iff_comap_le.mpr le_rfl
theorem GSA1_meas : Measurable[sSA1W] (fun ω : ΩW => ω.1.2) :=
  measurable_iff_comap_le.mpr le_rfl

theorem S0W_meas_sS0 : Measurable[sS0W] S0W := measurable_iff_comap_le.mpr le_rfl
theorem S1W_meas_sS1o : Measurable[sS1oW] S1W := measurable_iff_comap_le.mpr le_rfl
theorem S0W_meas_sH0 : Measurable[sH0W] S0W := measurable_fst.comp G0_meas
theorem A0W_meas_sH0 : Measurable[sH0W] A0W := measurable_snd.comp G0_meas
theorem S0W_meas_sS1 : Measurable[sS1W] S0W := by
  have h := (measurable_fst.comp measurable_fst).comp GS1_meas
  exact h
theorem A0W_meas_sS1 : Measurable[sS1W] A0W := by
  have h := (measurable_snd.comp measurable_fst).comp GS1_meas
  exact h
theorem S1W_meas_sS1 : Measurable[sS1W] S1W := measurable_snd.comp GS1_meas
theorem S0W_meas_sH1 : Measurable[sH1W] S0W :=
  (measurable_fst.comp measurable_fst).comp G1_meas
theorem A0W_meas_sH1 : Measurable[sH1W] A0W :=
  (measurable_snd.comp measurable_fst).comp G1_meas
theorem S1W_meas_sH1 : Measurable[sH1W] S1W :=
  (measurable_fst.comp measurable_snd).comp G1_meas
theorem A1W_meas_sH1 : Measurable[sH1W] A1W :=
  (measurable_snd.comp measurable_snd).comp G1_meas
theorem S1W_meas_sSA1 : Measurable[sSA1W] S1W := measurable_fst.comp GSA1_meas
theorem A1W_meas_sSA1 : Measurable[sSA1W] A1W := measurable_snd.comp GSA1_meas

theorem sS1W_le : sS1W ≤ mFull :=
  (Measurable.of_discrete : Measurable (fun ω : ΩW => (ω.1.1, ω.1.2.1))).comap_le
theorem sH0W_le : sH0W ≤ mFull :=
  (Measurable.of_discrete : Measurable (fun ω : ΩW => ω.1.1)).comap_le
theorem sS0W_le : sS0W ≤ mFull := (Measurable.of_discrete : Measurable S0W).comap_le
theorem sS1oW_le : sS1oW ≤ mFull := (Measurable.of_discrete : Measurable S1W).comap_le

theorem meas_of_sig_le {m : MeasurableSpace ΩW} {X : ΩW → Bool} (h : sig X ≤ m) :
    Measurable[m] X :=
  (comap_measurable X).mono h le_rfl

/-- **The prelude's σ-algebras ARE the coordinate σ-algebras** (`σ(X) ⊔ σ(Y) = σ(X, Y)`). -/
theorem eq_sH0 : sig S0W ⊔ sig A0W = sH0W := by
  refine le_antisymm (sup_le S0W_meas_sH0.comap_le A0W_meas_sH0.comap_le) ?_
  have h : Measurable[sig S0W ⊔ sig A0W] (fun ω : ΩW => (S0W ω, A0W ω)) :=
    (meas_of_sig_le le_sup_left).prodMk (meas_of_sig_le le_sup_right)
  exact h.comap_le

theorem eq_sS1 : sig S0W ⊔ sig A0W ⊔ sig S1W = sS1W := by
  refine le_antisymm (sup_le (sup_le S0W_meas_sS1.comap_le A0W_meas_sS1.comap_le)
    S1W_meas_sS1.comap_le) ?_
  have hS0 : Measurable[sig S0W ⊔ sig A0W ⊔ sig S1W] S0W :=
    meas_of_sig_le (le_sup_of_le_left le_sup_left)
  have hA0 : Measurable[sig S0W ⊔ sig A0W ⊔ sig S1W] A0W :=
    meas_of_sig_le (le_sup_of_le_left le_sup_right)
  have hS1 : Measurable[sig S0W ⊔ sig A0W ⊔ sig S1W] S1W := meas_of_sig_le le_sup_right
  have h : Measurable[sig S0W ⊔ sig A0W ⊔ sig S1W] (fun ω : ΩW => (ω.1.1, ω.1.2.1)) := by
    have e : (fun ω : ΩW => (ω.1.1, ω.1.2.1)) = fun ω : ΩW => ((S0W ω, A0W ω), S1W ω) := rfl
    rw [e]
    exact (hS0.prodMk hA0).prodMk hS1
  exact h.comap_le

theorem eq_sH1 : sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W = sH1W := by
  refine le_antisymm (sup_le (sup_le (sup_le S0W_meas_sH1.comap_le A0W_meas_sH1.comap_le)
    S1W_meas_sH1.comap_le) A1W_meas_sH1.comap_le) ?_
  have hS0 : Measurable[sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W] S0W :=
    meas_of_sig_le (le_sup_of_le_left (le_sup_of_le_left le_sup_left))
  have hA0 : Measurable[sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W] A0W :=
    meas_of_sig_le (le_sup_of_le_left (le_sup_of_le_left le_sup_right))
  have hS1 : Measurable[sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W] S1W :=
    meas_of_sig_le (le_sup_of_le_left le_sup_right)
  have hA1 : Measurable[sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W] A1W :=
    meas_of_sig_le le_sup_right
  have h : Measurable[sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W] (fun ω : ΩW => ω.1) := by
    have e : (fun ω : ΩW => ω.1) = fun ω : ΩW => ((S0W ω, A0W ω), (S1W ω, A1W ω)) := rfl
    rw [e]
    exact (hS0.prodMk hA0).prodMk (hS1.prodMk hA1)
  exact h.comap_le

theorem eq_sSA1 : sig S1W ⊔ sig A1W = sSA1W := by
  refine le_antisymm (sup_le S1W_meas_sSA1.comap_le A1W_meas_sSA1.comap_le) ?_
  have h : Measurable[sig S1W ⊔ sig A1W] (fun ω : ΩW => (S1W ω, A1W ω)) :=
    (meas_of_sig_le le_sup_left).prodMk (meas_of_sig_le le_sup_right)
  exact h.comap_le

/-! ## §W5 Conditional expectations at the witness, fibre by fibre -/

/-- **Conditioning on σ(S0, A0, S1, A1)**: the noise averages out. -/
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

/-- **Conditioning on σ(S0, A0, S1)**: the `f0123`-weighted average over `A1` and the noise. -/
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

/-- **Conditioning on σ(S0, A0)**. -/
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

/-- **Conditioning on σ(S0)**. -/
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

/-- **Conditioning on σ(S1)** (the present state only). -/
theorem condExp_s1_of_fibre (F : ΩW → ℝ) (G : Bool → ℝ)
    (hfib : ∀ s', ∑ s : Bool, ∑ a : Bool, ∑ a' : Bool, f0123W s a s' a'
          * (F (((s, a), (s', a')), true) + F (((s, a), (s', a')), false))
      = 2 * (∑ s : Bool, ∑ a : Bool, ∑ a' : Bool, f0123W s a s' a') * G s') :
    PW[F | sS1oW] =ᵐ[PW] fun ω => G (S1W ω) := by
  have hGm : Measurable[sS1oW] (fun ω : ΩW => G (S1W ω)) :=
    (Measurable.of_discrete (f := G)).comp S1W_meas_sS1o
  refine (ae_eq_condExp_of_forall_setIntegral_eq sS1oW_le Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨u, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete, integral_atom_s1, integral_atom_s1]
  refine Finset.sum_congr rfl fun s' _ => ?_
  have h := hfib s'
  simp only [Fintype.sum_bool] at h
  by_cases hs : s' ∈ u
  · simp only [Set.indicator_of_mem, Set.mem_preimage, hs, S1W_mk, Fintype.sum_bool]
    linear_combination (-(1 / 32 : ℝ)) * h
  · simp only [Set.indicator_of_notMem, Set.mem_preimage, hs, S1W_mk, not_false_eq_true,
      Fintype.sum_bool, mul_zero, add_zero]

/-- **Conditioning on σ(S1, A1)** (the present state and action). -/
theorem condExp_SA1_of_fibre (F : ΩW → ℝ) (G : Bool → Bool → ℝ)
    (hfib : ∀ s' a', ∑ s : Bool, ∑ a : Bool, f0123W s a s' a'
          * (F (((s, a), (s', a')), true) + F (((s, a), (s', a')), false))
      = 2 * (∑ s : Bool, ∑ a : Bool, f0123W s a s' a') * G s' a') :
    PW[F | sSA1W] =ᵐ[PW] fun ω => G (S1W ω) (A1W ω) := by
  have hGm : Measurable[sSA1W] (fun ω : ΩW => G (S1W ω) (A1W ω)) :=
    (Measurable.of_discrete (f := fun x : Bool × Bool => G x.1 x.2)).comp GSA1_meas
  refine (ae_eq_condExp_of_forall_setIntegral_eq sSA1W_le Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete, integral_atom_sa1, integral_atom_sa1]
  refine Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun a' _ => ?_
  have h := hfib s' a'
  simp only [Fintype.sum_bool] at h
  by_cases hB : (s', a') ∈ B
  · simp only [Set.indicator_of_mem, Set.mem_preimage, hB, S1W_mk, A1W_mk, Fintype.sum_bool]
    linear_combination (-(1 / 32 : ℝ)) * h
  · simp only [Set.indicator_of_notMem, Set.mem_preimage, hB, not_false_eq_true,
      Fintype.sum_bool, mul_zero, add_zero]

/-! ## §W6 The nuisance bindings and the M2 clauses at the witness -/

@[simp] theorem W0_mk (s a s' a' v : Bool) :
    NMDP2Value.W0 peW f0W f01W S0W A0W (((s, a), (s', a')), v) = peW a s * f0W s / f01W s a :=
  rfl
@[simp] theorem W1_mk (s a s' a' v : Bool) :
    NMDP2Value.W1 (peM peW) f012W f0123W S0W A0W S1W A1W (((s, a), (s', a')), v)
      = peW a' s' * f012W s a s' / f0123W s a s' a' := rfl

@[simp] theorem v1_mk (s a s' a' v : Bool) :
    NMDP2Value.v1 f012W g1W S0W A0W S1W (((s, a), (s', a')), v) = v1W s' := by
  have := (f012W_pos s a s').ne'
  simp only [NMDP2Value.v1, g1W, S0W_mk, A0W_mk, S1W_mk]
  field_simp

@[simp] theorem v0_mk (s a s' a' v : Bool) :
    NMDP2Value.v0 f0W g0W S0W (((s, a), (s', a')), v) = g0W s := by
  simp [NMDP2Value.v0, f0W]

/-- The reward regression `E[R | σ(H_a1)] = q1(H_a1)`. -/
theorem nuis_q1W : PW[RW | sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W]
    =ᵐ[PW] fun ω => q1W (S0W ω) (A0W ω) (S1W ω) (A1W ω) := by
  rw [eq_sH1]
  exact condExp_H1_of_fibre RW q1W fun s a s' a' => by
    simp only [RW_mk, sgn_true, sgn_false, q1W]
    ring

/-- The stage-1 value `E[η_1 R | σ(H_s1)] = f012·g1 = v1`. -/
theorem nuis_v1W :
    PW[fun ω => NMDP2Value.W1 (peM peW) f012W f0123W S0W A0W S1W A1W ω * RW ω
      | sig S0W ⊔ sig A0W ⊔ sig S1W] =ᵐ[PW] NMDP2Value.v1 f012W g1W S0W A0W S1W := by
  rw [eq_sS1]
  have h := condExp_S1_of_fibre (fun ω => NMDP2Value.W1 (peM peW) f012W f0123W S0W A0W S1W A1W ω
      * RW ω) (fun _ _ s' => v1W s') fun s a s' => by
    simp only [W1_mk, RW_mk, sgn_true, sgn_false]
    cases s <;> cases a <;> cases s' <;> norm_num [f0123W, f012W, v1W, rW]
  refine h.trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, v⟩ := ω
  simp only [S1W_mk, v1_mk]

/-- The stage-0 regression `E[v1 | σ(H_a0)] = q0(S0, A0)`. -/
theorem nuis_q0W : PW[NMDP2Value.v1 f012W g1W S0W A0W S1W | sig S0W ⊔ sig A0W]
    =ᵐ[PW] fun ω => q0W (S0W ω) (A0W ω) := by
  rw [eq_sH0]
  exact condExp_H0_of_fibre _ q0W fun s a => by
    simp only [v1_mk, Fintype.sum_bool]
    cases s <;> cases a <;> norm_num [f0123W, v1W]

/-- The initial value `E[η_0 v1 | σ(S0)] = f0·g0 = v0`. -/
theorem nuis_v0W : PW[fun ω => NMDP2Value.W0 peW f0W f01W S0W A0W ω
      * NMDP2Value.v1 f012W g1W S0W A0W S1W ω | sig S0W] =ᵐ[PW] NMDP2Value.v0 f0W g0W S0W := by
  have h := condExp_S0_of_fibre (fun ω => NMDP2Value.W0 peW f0W f01W S0W A0W ω
      * NMDP2Value.v1 f012W g1W S0W A0W S1W ω) g0W fun s => by
    simp only [W0_mk, v1_mk, Fintype.sum_bool]
    cases s <;> norm_num [f0123W, f01W, f0W, v1W]
  refine h.trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, v⟩ := ω
  simp only [S0W_mk, v0_mk]

theorem ind_A1_mk (E : Set Bool) (s a s' a' v : Bool) :
    ind (A1W ⁻¹' E) (((s, a), (s', a')), v) = E.indicator (fun _ => (1 : ℝ)) a' := rfl

theorem ind_R_mk (E : Set ℝ) (s a s' a' v : Bool) :
    ind (RW ⁻¹' E) (((s, a), (s', a')), v) = E.indicator (fun _ => (1 : ℝ)) (rW s' a' + sgn v) :=
  rfl

/-- **M2, policies, at the witness**: `P(A1 ∈ E | S0, A0, S1) = P(A1 ∈ E | S1)`; both sides are
`π^b_1(E | S1)`. -/
theorem policy_markovW : ∀ E : Set Bool, MeasurableSet E →
    PW[ind (A1W ⁻¹' E) | sig S0W ⊔ sig A0W ⊔ sig S1W] =ᵐ[PW] PW[ind (A1W ⁻¹' E) | sig S1W] := by
  intro E _
  have h1 := condExp_S1_of_fibre (ind (A1W ⁻¹' E))
    (fun _ _ s' => pb1M s' true * E.indicator (fun _ => (1 : ℝ)) true
      + pb1M s' false * E.indicator (fun _ => (1 : ℝ)) false) fun s a s' => by
      simp only [ind_A1_mk]
      unfold f0123W
      linear_combination (-(16 * pb0W s a * trW s a s'
        * (pb1M s' true * E.indicator (fun _ => (1 : ℝ)) true
          + pb1M s' false * E.indicator (fun _ => (1 : ℝ)) false))) * pb1M_sum s'
  have h2 := condExp_s1_of_fibre (ind (A1W ⁻¹' E))
    (fun s' => pb1M s' true * E.indicator (fun _ => (1 : ℝ)) true
      + pb1M s' false * E.indicator (fun _ => (1 : ℝ)) false) fun s' => by
      simp only [ind_A1_mk, Fintype.sum_bool]
      unfold f0123W
      linear_combination (-(16 * (pb0W true true * trW true true s' + pb0W true false
        * trW true false s' + pb0W false true * trW false true s' + pb0W false false
        * trW false false s') * (pb1M s' true * E.indicator (fun _ => (1 : ℝ)) true
          + pb1M s' false * E.indicator (fun _ => (1 : ℝ)) false))) * pb1M_sum s'
  rw [eq_sS1]
  exact h1.trans h2.symm

/-- **M2, emissions, at the witness**: `P(R ∈ E | S0, A0, S1, A1) = P(R ∈ E | S1, A1)`; both
sides are the noise average at `r(S1, A1)`. -/
theorem emission_markovW : ∀ E : Set ℝ, MeasurableSet E →
    PW[ind (RW ⁻¹' E) | sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W]
      =ᵐ[PW] PW[ind (RW ⁻¹' E) | sig S1W ⊔ sig A1W] := by
  intro E _
  have h1 := condExp_H1_of_fibre (ind (RW ⁻¹' E))
    (fun _ _ s' a' => (E.indicator (fun _ => (1 : ℝ)) (rW s' a' + sgn true)
      + E.indicator (fun _ => (1 : ℝ)) (rW s' a' + sgn false)) / 2) fun s a s' a' => by
      simp only [ind_R_mk]
      ring
  have h2 := condExp_SA1_of_fibre (ind (RW ⁻¹' E))
    (fun s' a' => (E.indicator (fun _ => (1 : ℝ)) (rW s' a' + sgn true)
      + E.indicator (fun _ => (1 : ℝ)) (rW s' a' + sgn false)) / 2) fun s' a' => by
      simp only [ind_R_mk, Fintype.sum_bool]
      ring
  rw [eq_sH1, eq_sSA1]
  exact h1.trans h2.symm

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

/-- Kallus and Uehara's Assumption 1 at the witness (η-clause, both stages, `C = 3`). -/
theorem ovlW : ∃ C : ℝ, (∀ s a, 0 ≤ peW a s * f0W s ∧ peW a s * f0W s ≤ C * f01W s a)
    ∧ (∀ s a s' a', 0 ≤ peM peW a' s a s' * f012W s a s'
        ∧ peM peW a' s a s' * f012W s a s' ≤ C * f0123W s a s' a') := by
  refine ⟨3, fun s a => ?_, fun s a s' a' => ?_⟩
  · cases s <;> cases a <;> norm_num [f0W, f01W]
  · cases s <;> cases a <;> cases s' <;> cases a' <;> norm_num [peM, f012W, f0123W]

/-! ## §W7 The witness law -/

theorem S0W_m : Measurable S0W := Measurable.of_discrete
theorem A0W_m : Measurable A0W := Measurable.of_discrete
theorem S1W_m : Measurable S1W := Measurable.of_discrete
theorem A1W_m : Measurable A1W := Measurable.of_discrete

/-- **The premise set of the two-stage Markov prelude is inhabited**: every field of `MDP2DensityLaw` (the
`NMDP2Law` at the natural filtration, Markov `π^e`, and the two M2 clauses) holds at the
32-atom law. -/
theorem witness_law : MDP2DensityLaw PW unif2 unif2 S0W A0W S1W A1W RW f0W f01W f012W f0123W
    peW q1W g1W q0W g0W where
  base :=
    { sS0_le := le_sup_left
      sH0_le := le_sup_left
      sS1_le := le_sup_left
      sH1_le := sup_le (sup_le (sup_le (sig_le S0W_m) (sig_le A0W_m)) (sig_le S1W_m))
        (sig_le A1W_m)
      S0_meas := comap_measurable S0W
      A0_meas := meas_of_sig_le le_sup_right
      S1_meas := meas_of_sig_le le_sup_right
      A1_meas := meas_of_sig_le le_sup_right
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
      nuis_v0 := nuis_v0W }
  R_measurable := Measurable.of_discrete
  policy_markov := policy_markovW
  emission_markov := emission_markovW

/-! ## §W8 Non-degeneracy: the projection genuinely moves the candidate -/

/-- A function measurable for `σ(S1) ⊔ σ(A1)` takes one value on each `(S1, A1)` fibre. -/
theorem sSA1_const {f : ΩW → ℝ} (hf : StronglyMeasurable[sig S1W ⊔ sig A1W] f) {x y : ΩW}
    (hxy : x.1.2 = y.1.2) : f x = f y := by
  rw [eq_sSA1] at hf
  have hs : MeasurableSet[sSA1W] (f ⁻¹' {f x}) := hf.measurable (measurableSet_singleton _)
  obtain ⟨B, -, hB⟩ := hs
  have hxB : x ∈ (fun ω : ΩW => ω.1.2) ⁻¹' B := by rw [hB]; exact Set.mem_singleton _
  have hyB : y ∈ (fun ω : ΩW => ω.1.2) ⁻¹' B := by
    show y.1.2 ∈ B
    rw [← hxy]
    exact hxB
  rw [hB] at hyB
  exact (Set.mem_singleton_iff.1 hyB).symm

/-- The cumulative ratio at the witness. -/
abbrev lamW : ΩW → ℝ := lam1 peW f0W f01W f012W f0123W S0W A0W S1W A1W

/-- The marginal ratio `μ₁ = E[λ₁ | S1, A1]` at the witness. -/
abbrev muW : ΩW → ℝ := mu1 PW peW f0W f01W f012W f0123W S0W A0W S1W A1W

theorem lamW_tttt : lamW (((true, true), (true, true)), true) = 9 := by
  norm_num [lamW, lam1, f0W, f01W, f012W, f0123W]

theorem lamW_tftt : lamW (((true, false), (true, true)), true) = 1 := by
  norm_num [lamW, lam1, f0W, f01W, f012W, f0123W]

/-- **`λ₁ = μ₁` almost surely FAILS**: on the fibre `(S1, A1) = (T, T)` the cumulative ratio
takes the values `9` and `1`, while `μ₁` is constant on the fibre. -/
theorem witness_lambda_ne_mu : ¬ lamW =ᵐ[PW] muW := by
  intro h
  have hx := eq_at_atom h (((true, true), (true, true)), true)
  have hy := eq_at_atom h (((true, false), (true, true)), true)
  have hc : muW (((true, true), (true, true)), true) = muW (((true, false), (true, true)), true) :=
    sSA1_const witness_law.mu1_sm rfl
  rw [lamW_tttt] at hx
  rw [lamW_tftt] at hy
  rw [← hx, ← hy] at hc
  norm_num at hc

/-- **The projection genuinely moves the candidate**: the compiled (M1) candidate `φ1` and the
projected candidate `φ3` are different elements of `L²₀(P)` at the witness. -/
theorem witness_projection_nontrivial :
    (NMDP2Value.candidate witness_law.base).toL2ZeroMean ≠ witness_law.cand3.toL2ZeroMean := by
  intro heq
  have hae : (NMDP2Value.candidate witness_law.base).raw =ᵐ[PW] witness_law.cand3.raw := by
    have e1 := CandidateIF.coeFn_toL2ZeroMean (NMDP2Value.candidate witness_law.base)
    have e2 := CandidateIF.coeFn_toL2ZeroMean witness_law.cand3
    rw [heq] at e1
    exact e1.symm.trans e2
  have hpt : ∀ x : ΩW, (lamW x - muW x) * (RW x - q1W (S0W x) (A0W x) (S1W x) (A1W x)) = 0 := by
    intro x
    have h := eq_at_atom hae x
    have h' := MDP2DensityLaw.cand_sub_raw (P := PW) (pe := peW) (f0 := f0W) (f01 := f01W)
      (f012 := f012W) (f0123 := f0123W) (q1 := q1W) (g1 := g1W) (q0 := q0W) (g0 := g0W)
      (S0 := S0W) (A0 := A0W) (S1 := S1W) (A1 := A1W) (R := RW)
      (NMDP2Value.target PW peW (peM peW) f0W f01W f012W f0123W S0W A0W S1W A1W RW) x
    have h0 : NMDP2Value.candidateRaw peW (peM peW) f0W f01W f012W f0123W q1W g1W q0W g0W S0W A0W
        S1W A1W RW (NMDP2Value.target PW peW (peM peW) f0W f01W f012W f0123W S0W A0W S1W A1W RW) x
        - cand3Raw PW peW f0W f01W f012W f0123W q1W g1W q0W g0W S0W A0W S1W A1W RW
          (NMDP2Value.target PW peW (peM peW) f0W f01W f012W f0123W S0W A0W S1W A1W RW) x = 0 :=
      sub_eq_zero.mpr h
    rw [h'] at h0
    exact h0
  refine witness_lambda_ne_mu (Filter.Eventually.of_forall fun x => ?_)
  obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, v⟩ := x
  have h := hpt (((s, a), (s', a')), v)
  have hR : RW (((s, a), (s', a')), v) - q1W s a s' a' = sgn v := by
    simp only [RW_mk, q1W]
    ring
  simp only [S0W_mk, A0W_mk, S1W_mk, A1W_mk] at h
  rw [hR] at h
  cases v
  · simp only [sgn_false] at h
    linarith
  · simp only [sgn_true] at h
    linarith

/-- **Strict variance reduction at the witness**: `‖φ3‖ < ‖φ1‖`. -/
theorem witness_strict :
    ‖witness_law.cand3.toL2ZeroMean‖ < ‖(NMDP2Value.candidate witness_law.base).toL2ZeroMean‖ := by
  have hp := witness_law.pythagoras
  have hd : 0 < ‖(NMDP2Value.candidate witness_law.base).toL2ZeroMean
      - witness_law.cand3.toL2ZeroMean‖ :=
    norm_pos_iff.mpr (sub_ne_zero.mpr witness_projection_nontrivial)
  have h1 := norm_nonneg witness_law.cand3.toL2ZeroMean
  have h2 := norm_nonneg (NMDP2Value.candidate witness_law.base).toL2ZeroMean
  nlinarith

/-- At the witness the compiled full-history ratio `η₁ = pe·f012/f0123` IS the Markov ratio
`π^e(a1 | s1)/π^b_1(a1 | s1)` (here `pe = 2 π^e`), pointwise. -/
theorem witness_ratio_markov (ω : ΩW) :
    NMDP2Value.W1 (peM peW) f012W f0123W S0W A0W S1W A1W ω
      = peW (A1W ω) (S1W ω) / (2 * pb1M (S1W ω) (A1W ω)) := by
  obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, v⟩ := ω
  have h1 := (pb0W_pos s a).ne'
  have h2 := (trW_pos s a s').ne'
  have h3 := (pb1M_pos s' a').ne'
  simp only [W1_mk, A1W_mk, S1W_mk, f012W, f0123W]
  field_simp
  ring

/-- The two-stage headline instantiated at the witness. -/
theorem witness_isEIF :
    Pathwise.IsEfficientInfluenceFunction PW (TM2 PW S0W A0W S1W A1W RW)
      (NMDP2Value.derivCLM witness_law.base (TM2 PW S0W A0W S1W A1W RW))
      witness_law.cand3.toL2ZeroMean :=
  witness_law.mdp2_value_isEIF

end

#print axioms witness_law
#print axioms policy_markovW
#print axioms emission_markovW
#print axioms witness_lambda_ne_mu
#print axioms witness_projection_nontrivial
#print axioms witness_strict
#print axioms witness_isEIF
#print axioms witness_ratio_markov

end AutoEIF.MDP2ValueWitness

/-! # A non-Markov counterexample: the emission clause is load-bearing

The fair coin `u`, the product law `PW` of two independent fair coins and the integration
formulas `integral_u`, `integral_PW` are proved from `Measure.count` and `integral_fintype`.
On this law, with the stage σ-algebras defined below, the policy clauses and the stage-0
transition clause hold but the emission clause fails, and `nonMarkov_counterexample` shows that
the stage residual is then not orthogonal to the M2 tangent space. -/

namespace AutoEIF.MDPWitness

open AutoEIF.MarkovTangent AutoEIF.MarkovTangent.MDP2Value

/-- A fair coin. -/
noncomputable def u : Measure Bool := (2 : ℝ≥0∞)⁻¹ • Measure.count

instance : IsProbabilityMeasure u := by
  constructor
  have h : Measure.count (Set.univ : Set Bool) = 2 := by
    rw [Measure.count_univ]; simp
  rw [u, Measure.smul_apply, smul_eq_mul, h]
  rw [ENNReal.inv_mul_cancel] <;> norm_num

/-- The law of `(a₀, x)`: two independent fair coins. -/
noncomputable def PW : Measure (Bool × Bool) := u.prod u

instance : IsProbabilityMeasure PW := by
  unfold PW
  infer_instance

theorem u_singleton (b : Bool) : u {b} = ENNReal.ofReal (1 / 2) := by
  rw [u, Measure.smul_apply, smul_eq_mul, Measure.count_singleton, mul_one, one_div,
    ENNReal.ofReal_inv_of_pos (by norm_num : (0 : ℝ) < 2), ENNReal.ofReal_ofNat]

theorem u_real_singleton (b : Bool) : u.real {b} = 1 / 2 := by
  rw [measureReal_def, u_singleton, ENNReal.toReal_ofReal (by norm_num : (0 : ℝ) ≤ 1 / 2)]

theorem integral_u (f : Bool → ℝ) : ∫ b, f b ∂u = (f true + f false) / 2 := by
  rw [integral_fintype Integrable.of_finite, Fintype.sum_bool]
  simp only [u_real_singleton, smul_eq_mul]
  ring

theorem PW_real_singleton (x : Bool × Bool) : PW.real {x} = 1 / 4 := by
  obtain ⟨a, b⟩ := x
  rw [measureReal_def, ← Set.singleton_prod_singleton, PW, Measure.prod_prod, u_singleton,
    u_singleton, ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 2),
    ENNReal.toReal_ofReal (by norm_num : (0 : ℝ) ≤ 1 / 2 * (1 / 2))]
  norm_num

theorem integral_PW (f : Bool × Bool → ℝ) :
    ∫ ω, f ω ∂PW = (f (true, true) + f (true, false) + f (false, true) + f (false, false)) / 4 := by
  rw [integral_fintype Integrable.of_finite]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, PW_real_singleton, smul_eq_mul]
  ring

/-- The ambient σ-algebra of `Ω = Bool × Bool`: every set is measurable. -/
abbrev mW : MeasurableSpace (Bool × Bool) := Prod.instMeasurableSpace

theorem measurableSet_W (s : Set (Bool × Bool)) : MeasurableSet[mW] s :=
  (Set.toFinite s).measurableSet

theorem le_mW (m : MeasurableSpace (Bool × Bool)) : m ≤ mW := fun s _ => measurableSet_W s

theorem condExp_const' (m : MeasurableSpace (Bool × Bool)) (c : ℝ) :
    PW[fun _ => c | m] = fun _ => c :=
  condExp_const (le_mW m) c


/-! ## The non-Markov counterexample: a law on which the projection step fails -/

/-- `r₁ = 1{a₀ ∧ x}` — depends on the past action `a₀` given `(s₁, a₁)`. -/
noncomputable def Rc : Bool × Bool → ℝ := fun ω => if ω.1 && ω.2 then 1 else 0

/-- Stage σ-algebras: `s₀, s₁, a₁` trivial, `a₀ = ω.1`, `s₂ := r₁`. -/
@[reducible] noncomputable def σSc : ℕ → MeasurableSpace (Bool × Bool)
  | 2 => MeasurableSpace.comap Rc inferInstance
  | _ => ⊥

@[reducible] def σAc : ℕ → MeasurableSpace (Bool × Bool)
  | 0 => MeasurableSpace.comap Prod.fst inferInstance
  | _ => ⊥

/-- `λ₁ = η₀ = π^e₀/π^b₀` for `π^e₀ = δ_true`, `π^b₀` the fair coin (`η₁ = 1`). -/
noncomputable def Wc : Bool × Bool → ℝ := fun ω => if ω.1 then 2 else 0
/-- `μ₁ = E[λ₁ | s₁, a₁] = E[η₀] = 1`. -/
noncomputable def μc : Bool × Bool → ℝ := fun _ => 1
/-- `ε₁ = r₁ − E[r₁ | s₁, a₁] = r₁ − 1/4`. -/
noncomputable def εc : Bool × Bool → ℝ := fun ω => Rc ω - 1 / 4

theorem markovClause_bot (G H : MeasurableSpace (Bool × Bool)) : MarkovClause PW G H ⊥ := by
  intro s hs
  refine Filter.EventuallyEq.of_eq ?_
  rcases MeasurableSpace.measurableSet_bot_iff.mp hs with rfl | rfl
  · have h0 : ind (∅ : Set (Bool × Bool)) = fun _ => (0 : ℝ) := by funext ω; simp [ind]
    rw [h0, condExp_const', condExp_const']
  · have h1 : ind (Set.univ : Set (Bool × Bool)) = fun _ => (1 : ℝ) := by funext ω; simp [ind]
    rw [h1, condExp_const', condExp_const']

/-- **The non-Markov counterexample (the M2 clauses are load-bearing).** On this law the policy clauses and the
stage-0 transition clause hold, the EMISSION clause fails, every other hypothesis of
`stage_resid_perp` at `t = 1` holds (`W = λ₁` bounded `H_{a₁}`-measurable, `ε = r₁ − q₁` in the
emission block, `μ = E[λ₁ | s₁, a₁]`), and the stage residual `(λ₁ − μ₁)ε₁` has inner product
`1/8 ≠ 0` with an element of the emission block of `T_M2`, so it is NOT in `T_M2ᗮ`. -/
theorem nonMarkov_counterexample :
    (∀ t ≤ 1, MarkovClause PW (σSc t) (Hs σSc σAc t) (σAc t)) ∧
    MarkovClause PW (σSc 0 ⊔ σAc 0) (Ha σSc σAc 0) (σSc 1) ∧
    ¬ MarkovClause PW (σSc 1 ⊔ σAc 1) (Ha σSc σAc 1) (σSc 2) ∧
    StronglyMeasurable[Ha σSc σAc 1] Wc ∧ (∀ ω, |Wc ω| ≤ 2) ∧
    IsBlk PW (σSc 1 ⊔ σAc 1) (σSc 2) εc ∧
    StronglyMeasurable[σSc 1 ⊔ σAc 1] μc ∧ PW[Wc | σSc 1 ⊔ σAc 1] =ᵐ[PW] μc ∧
    ∫ ω, (Wc ω - μc ω) * εc ω * εc ω ∂PW = 1 / 8 ∧
    ¬ RepIn (tangentM2 PW 1 σSc σAc)ᗮ (fun ω => (Wc ω - μc ω) * εc ω) := by
  have hbot : (σSc 1 ⊔ σAc 1) = (⊥ : MeasurableSpace (Bool × Bool)) := by simp
  have hεblk : IsBlk PW (σSc 1 ⊔ σAc 1) (σSc 2) εc := by
    refine ⟨?_, ?_, ?_⟩
    · have hR : StronglyMeasurable[σSc 2] Rc := (comap_measurable Rc).stronglyMeasurable
      have hR' : StronglyMeasurable[σSc 1 ⊔ σAc 1 ⊔ σSc 2] Rc := hR.mono le_sup_right
      exact hR'.sub stronglyMeasurable_const
    · exact memLp2_of_bounded (c := 1) (measurable_of_finite _).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by
          unfold εc Rc; split_ifs <;> norm_num [abs_le])
    · rw [hbot, condExp_bot]
      refine Filter.Eventually.of_forall fun ω => ?_
      rw [integral_PW]
      simp [εc, Rc]
      norm_num
  have hint : ∫ ω, (Wc ω - μc ω) * εc ω * εc ω ∂PW = 1 / 8 := by
    rw [integral_PW]
    simp [Wc, μc, εc, Rc]
    norm_num
  refine ⟨?_, ?_, ?_, ?_, ?_, hεblk, ?_, ?_, hint, ?_⟩
  · intro t ht
    rcases t with _ | _ | t
    · exact markovClause_of_eq rfl
    · exact markovClause_bot _ _
    · omega
  · exact markovClause_of_eq rfl
  · -- the emission clause fails: integrate over `{a₀ = true} ∈ H_{a₁}`
    intro hcl
    have hs : MeasurableSet[σSc 2] (Rc ⁻¹' {1}) := ⟨{1}, measurableSet_singleton 1, rfl⟩
    have h := hcl _ hs
    have hc : MeasurableSet[Ha σSc σAc 1] (Prod.fst ⁻¹' {true}) := by
      have h0 : MeasurableSet[σAc 0] (Prod.fst ⁻¹' {true} : Set (Bool × Bool)) :=
        ⟨{true}, MeasurableSet.of_discrete, rfl⟩
      exact (SA_le_Ha σSc σAc 0 |>.trans (Ha_mono σSc σAc (Nat.zero_le 1))) _
        ((le_sup_right : σAc 0 ≤ σSc 0 ⊔ σAc 0) _ h0)
    have e1 : ∫ ω in Prod.fst ⁻¹' {true}, (PW[ind (Rc ⁻¹' {1}) | Ha σSc σAc 1]) ω ∂PW
        = ∫ ω in Prod.fst ⁻¹' {true}, ind (Rc ⁻¹' {1}) ω ∂PW :=
      setIntegral_condExp (le_mW _) (ind_integrable (measurableSet_W _)) hc
    have e2 : ∫ ω in Prod.fst ⁻¹' {true}, (PW[ind (Rc ⁻¹' {1}) | Ha σSc σAc 1]) ω ∂PW
        = ∫ ω in Prod.fst ⁻¹' {true}, (PW[ind (Rc ⁻¹' {1}) | σSc 1 ⊔ σAc 1]) ω ∂PW :=
      setIntegral_congr_ae (measurableSet_W _) (h.mono fun ω hω _ => hω)
    rw [hbot, condExp_bot] at e2
    rw [e2] at e1
    rw [← integral_indicator (measurableSet_W _),
      ← integral_indicator (measurableSet_W _), integral_PW, integral_PW] at e1
    simp [ind, Rc, integral_PW] at e1
    norm_num at e1
  · have hfst : StronglyMeasurable[σAc 0] (fun ω : Bool × Bool => if ω.1 then (2 : ℝ) else 0) :=
      ((measurable_of_finite (fun b : Bool => if b then (2 : ℝ) else 0)).comp
        (comap_measurable Prod.fst)).stronglyMeasurable
    exact hfst.mono ((le_sup_right : σAc 0 ≤ σSc 0 ⊔ σAc 0).trans
      ((SA_le_Ha σSc σAc 0).trans (Ha_mono σSc σAc (Nat.zero_le 1))))
  · intro ω
    unfold Wc
    split_ifs <;> norm_num
  · exact stronglyMeasurable_const
  · rw [hbot, condExp_bot]
    refine Filter.Eventually.of_forall fun ω => ?_
    rw [integral_PW]
    simp [Wc, μc]
    norm_num
  · -- the conclusion of `stage_resid_perp` fails
    rintro ⟨x, hx, hxr⟩
    have hy := hεblk.repIn (G := σSc 1 ⊔ σAc 1) (by rw [hbot]; exact bot_le)
    obtain ⟨y, hyB, hyg⟩ := hy
    have hyT : y ∈ tangentM2 PW 1 σSc σAc :=
      MDPValueLaw.blkN_le_tangent (T := 1) (σS := σSc) (σA := σAc) (P := PW) le_rfl hyB
    have h0 : ⟪x, y⟫_ℝ = 0 := Submodule.inner_left_of_mem_orthogonal hyT hx
    rw [inner_eq_integral_of_rep hxr hyg] at h0
    have : ∫ ω, (Wc ω - μc ω) * εc ω * εc ω ∂PW = 0 := h0
    rw [hint] at this
    norm_num at this

end AutoEIF.MDPWitness

#print axioms AutoEIF.MDPWitness.nonMarkov_counterexample
