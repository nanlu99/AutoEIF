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
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Function.FactorsThrough

/-!
# The three-stage policy value in the MARKOV model M2, as AutoEIF compiles it

Source: N. Kallus and M. Uehara, *Double Reinforcement Learning for Efficient Off-Policy
Evaluation in Markov Decision Processes*, JMLR 21(167), 2020: model M2 (p. 3), Theorems 1 and 3
(pp. 9–10), Assumptions 1 and 2 (p. 5), Table 4 (p. 36: `μ_t = E[λ_t | s_t, a_t]`), the M2
tangent space (p. 44).

Self-contained. Its parts:

1. `AutoEIF.NMDP3Value`: the three-stage analogue of the `NMDP2Value` prelude -- the law
   `NMDP3Law` of the non-Markov model M1 in density form, the compiled representer
   `hRepr = λ₂(R − q2) + λ₁(v2 − q1) + η₀(v1 − q0) + v0` with the full-history ratios and the
   derivation's atoms bound as the canonical IR prints them, the target, `derivCLM`, and the M1
   headline `nmdp3_value_isEIF` on the full tangent space;
2. the Markov-tangent library (namespace `AutoEIF.MarkovTangent`, the QMD complement and the
   attainability section), VERBATIM from `lean/proofs/MDP2Value.lean` (its MDP2 instance and
   two-stage Markov bridge are not included);
3. the Markov bridge (`AutoEIF.MarkovTangent.MDP3Value`, section `F03Bridge`): `MDP3DensityLaw` =
   `NMDP3Law` at the natural filtration PLUS the M2 clauses at `T = 2`; the projected candidate
   `φ3 = μ₂(R − q2) + μ₁(v2 − q1) + η₀(v1 − q0) + v0 − θ`, `μ_t = E[λ_t | σ(S_t) ⊔ σ(A_t)]`, and
   the proofs that it is the efficient influence function of the compiled derivative on `T_M2`
   and on its closure (QMD tangent connection).

Scope (docs/trust-model.md): `hRepr` is the compiled derivative's representer;
nothing here re-proves the Gâteaux step.
-/
/-
# The analytic core of the THREE-stage policy value in the NON-Markov model (the compiled derivative)

Kallus and Uehara (2020), "Double reinforcement learning for efficient off-policy
evaluation in Markov decision processes", JMLR 21(167), Theorem 1, Eq. (1), p. 9, at
`T = 2` with the terminal reward only (`r_0 = r_1 ≡ 0`, `r_2 = R`). The observation is the
trajectory `O = (S0, A0, S1, A1, S2, A2, R)` drawn under a behaviour policy; the model is
their M1 (p. 4: "the nonparametric model where each distribution is unknown and free"). The
evaluation policy `π^e` is FIXED, KNOWN and Markov, one density `pe(a, s)` w.r.t. `μA` used at
every stage (`pe (A_t ω) (S_t ω)`), as AutoEIF's typed kind prints it.

## The target and the compiled representer

The history marginals are densities w.r.t. products of `ν ⊗ μA`: `f01` of `(S0, A0)`
(`law01`), `f0123` of `(S0, A0, S1, A1)` (`law0123`), `f012345` of the whole action history
(`law012345`), and `f0`, `f012`, `f01234` their marginals over the next action (`marg0`,
`marg012`, `marg01234`). The behaviour policies are the ratios `π^b_t = f_{H_{a_t}}/f_{H_{s_t}}`,
functionals of `P`. The estimand, as lowered, is

    θ(P) = E_P[ R · pe(A0,S0) pe(A1,S1) pe(A2,S2) · f0 f012 f01234 / (f01 f0123 f012345) ]
         = E_P[ η₀ η₁ η₂ R ]                                                      (`target`)

with `η₀ = W0 = pe·f0/f01`, `η₁ = W1 = pe·f012/f0123`, `η₂ = W2 = pe·f01234/f012345`. The
compiled derivative's representer is Theorem 1's sum of weighted stage residuals and the
initial value,

    hRepr = λ₂(R − q2) + λ₁(v2 − q1) + η₀(v1 − q0) + v0,   λ₁ = η₀η₁, λ₂ = η₀η₁η₂,

with the derivation's atoms bound exactly as the canonical IR prints them:
`q2 = E[R | H_a2]`, `v2 = f01234·g2 = E[η₂ R | H_s2]`, `q1 = E[v2 | H_a1]`,
`v1 = f012·g1 = E[η₁ v2 | H_s1]`, and the two FLAT atoms the three-stage derivation prints,
`q0 = E[η₁ η₂ R | H_a0]` and `v0 = f0·g0 = E[η₀ η₁ η₂ R | S0]`. That these are Theorem 1's
nested regressions `q0 = E[v1 | H_a0]` and `v0 = E[η₀ v1 | S0]` is DERIVED here (towers and
pull-outs: `W1v2_tower`, `q0_tower`).

## The hypotheses are Kallus and Uehara's 

Theorem 1 assumes neither Assumption 1 nor 2 ("Note that we do not assume Assumptions 1 and 2
in the above", p. 9); the certificate assumes both, as printed, and so covers the sub-class of
the theorem's laws satisfying them:

* `ovl` -- **Assumption 1** (p. 5: "The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C,
  0 ≤ μ_t ≤ C′ for all t = 0, . . . , T"), its η-clause at `t = 0, 1, 2`, one `C`, written
  without dividing. The μ-clause is DERIVED (`mu_clause`).
* `R_bdd` -- **Assumption 2** (p. 5: "The reward r_t satisfies 0 ≤ r_t ≤ R_max"), as printed,
  for the terminal reward almost surely.
* the densities of one law (`law01`, `law0123`, `law012345`, `marg0`, `marg012`, `marg01234`),
  the filtration, measurability, and the nuisance bindings of the derivation's atoms.

No field mentions an influence function, a candidate, a tangent space or efficiency.

## Scope

`hRepr` is the compiled derivative's representer (docs/trust-model.md); nothing here
re-proves the Gâteaux step.
-/

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.NMDP3Value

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

/-- **Tower with a pulled-out weight.** For `W` `m'`-measurable and bounded and
`m ≤ m' ≤ m₀`: `E[W · E[X | m'] | m] = E[W X | m]`. -/
theorem condExp_mul_condExp_of_le {P : Measure[m₀] Ω} [IsProbabilityMeasure P]
    {m' : MeasurableSpace Ω} (hm : m ≤ m') (hm' : m' ≤ m₀) {W X : Ω → ℝ} {C : ℝ}
    (hW : StronglyMeasurable[m'] W) (hWb : ∀ᵐ ω ∂P, |W ω| ≤ C) (hX : MemLp X 2 P) :
    P[fun ω => W ω * (P[X | m']) ω | m] =ᵐ[P] P[fun ω => W ω * X ω | m] := by
  have hWX : Integrable (fun ω => W ω * X ω) P :=
    (memLp2_mul_of_bounded ((hW.mono hm').aestronglyMeasurable) hWb hX).integrable
      (by norm_num)
  have hpull : P[fun ω => W ω * X ω | m'] =ᵐ[P] fun ω => W ω * (P[X | m']) ω :=
    condExp_mul_of_stronglyMeasurable_left hW hWX (hX.integrable (by norm_num))
  exact (condExp_congr_ae hpull.symm).trans (condExp_condExp_of_le hm hm')

/-- A nonnegative ratio `x / y` with `0 ≤ x ≤ C·y`, `0 ≤ y`, lies in `[0, max C 0]`
(Lean's `x/0 = 0` handles `y = 0`). -/
theorem ratio_mem (x y C : ℝ) (hx : 0 ≤ x) (hxy : x ≤ C * y) (hy : 0 ≤ y) :
    0 ≤ x / y ∧ x / y ≤ max C 0 := by
  refine ⟨div_nonneg hx hy, ?_⟩
  rcases hy.eq_or_lt with hz | hpos
  · rw [← hz, div_zero]; exact le_max_right C 0
  · rw [div_le_iff₀ hpos]
    exact hxy.trans (mul_le_mul_of_nonneg_right (le_max_left C 0) hpos.le)

/-- Linearity of the integral over four summands. -/
theorem integral_four {P : Measure[m₀] Ω} {f g k l : Ω → ℝ} (hf : Integrable f P)
    (hg : Integrable g P) (hk : Integrable k P) (hl : Integrable l P) :
    ∫ ω, (f ω + g ω + k ω + l ω) ∂P
      = ∫ ω, f ω ∂P + ∫ ω, g ω ∂P + ∫ ω, k ω ∂P + ∫ ω, l ω ∂P := by
  have h1 : Integrable (fun ω => f ω + g ω) P := hf.add hg
  have h2 : Integrable (fun ω => f ω + g ω + k ω) P := h1.add hk
  rw [integral_add h2 hl, integral_add h1 hk, integral_add hf hg]

theorem abs_le_of_mem {x C : ℝ} (hx : 0 ≤ x ∧ x ≤ C) : |x| ≤ C := by
  rw [abs_of_nonneg hx.1]; exact hx.2

end Generic

/-! ## §2 The objects -/

section Objects

variable {Ω σ α : Type*} {m₀ : MeasurableSpace Ω}

/-- `η₀ = pe(A0, S0)·f0(S0)/f01(S0, A0)` (`= π^e/π^b_0` where `f01 > 0`). -/
noncomputable def W0 (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) : Ω → ℝ :=
  fun ω => pe (A0 ω) (S0 ω) * f0 (S0 ω) / f01 (S0 ω) (A0 ω)

/-- `η₁ = pe(A1, S1)·f012(H_s1)/f0123(H_a1)` (the behaviour policy reads the whole history). -/
noncomputable def W1 (pe : α → σ → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) :
    Ω → ℝ :=
  fun ω => pe (A1 ω) (S1 ω) * f012 (S0 ω) (A0 ω) (S1 ω) / f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω)

/-- `η₂ = pe(A2, S2)·f01234(H_s2)/f012345(H_a2)`. -/
noncomputable def W2 (pe : α → σ → ℝ) (f01234 : σ → α → σ → α → σ → ℝ)
    (f012345 : σ → α → σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ)
    (A1 : Ω → α) (S2 : Ω → σ) (A2 : Ω → α) : Ω → ℝ :=
  fun ω => pe (A2 ω) (S2 ω) * f01234 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω)
    / f012345 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)

/-- The stage-2 value `v2(H_s2) = f01234(H_s2)·g2(H_s2)`. -/
noncomputable def v2 (f01234 : σ → α → σ → α → σ → ℝ) (g2 : σ → α → σ → α → σ → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (S2 : Ω → σ) : Ω → ℝ :=
  fun ω => f01234 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) * g2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω)

/-- The stage-1 value `v1(H_s1) = f012(H_s1)·g1(H_s1)`. -/
noncomputable def v1 (f012 : σ → α → σ → ℝ) (g1 : σ → α → σ → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) : Ω → ℝ :=
  fun ω => f012 (S0 ω) (A0 ω) (S1 ω) * g1 (S0 ω) (A0 ω) (S1 ω)

/-- The initial value `v0(s0) = f0(s0)·g0(s0)`. -/
noncomputable def v0 (f0 : σ → ℝ) (g0 : σ → ℝ) (S0 : Ω → σ) : Ω → ℝ :=
  fun ω => f0 (S0 ω) * g0 (S0 ω)

/-- **The estimand, as lowered**: `∫ R·pe·pe·pe·f0·f012·f01234/(f01·f0123·f012345) dP`. -/
noncomputable def target (P : Measure[m₀] Ω) (pe : α → σ → ℝ) (f0 : σ → ℝ)
    (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ)
    (f01234 : σ → α → σ → α → σ → ℝ) (f012345 : σ → α → σ → α → σ → α → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (S2 : Ω → σ) (A2 : Ω → α)
    (R : Ω → ℝ) : ℝ :=
  ∫ ω, R ω * pe (A0 ω) (S0 ω) * pe (A1 ω) (S1 ω) * pe (A2 ω) (S2 ω) * f0 (S0 ω)
    * f012 (S0 ω) (A0 ω) (S1 ω) * f01234 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω)
    / (f01 (S0 ω) (A0 ω) * f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω)
      * f012345 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)) ∂P

/-- **The compiled representer**: Theorem 1's weighted stage residuals plus the initial value,
`λ₂(R − q2) + λ₁(v2 − q1) + η₀(v1 − q0) + v0`. -/
noncomputable def hRepr (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ)
    (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ) (f01234 : σ → α → σ → α → σ → ℝ)
    (f012345 : σ → α → σ → α → σ → α → ℝ) (q2 : σ → α → σ → α → σ → α → ℝ)
    (g2 : σ → α → σ → α → σ → ℝ) (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ)
    (q0 : σ → α → ℝ) (g0 : σ → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α)
    (S2 : Ω → σ) (A2 : Ω → α) (R : Ω → ℝ) : Ω → ℝ :=
  fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * (R ω - q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω))
    + W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * (v2 f01234 g2 S0 A0 S1 A1 S2 ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))
    + W0 pe f0 f01 S0 A0 ω * (v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω))
    + v0 f0 g0 S0 ω

noncomputable def candidateRaw (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ)
    (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ) (f01234 : σ → α → σ → α → σ → ℝ)
    (f012345 : σ → α → σ → α → σ → α → ℝ) (q2 : σ → α → σ → α → σ → α → ℝ)
    (g2 : σ → α → σ → α → σ → ℝ) (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ)
    (q0 : σ → α → ℝ) (g0 : σ → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α)
    (S2 : Ω → σ) (A2 : Ω → α) (R : Ω → ℝ) (θ : ℝ) : Ω → ℝ :=
  fun ω => hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω - θ

/-- The lowered target is the mean of `η₀ η₁ η₂ R` (pointwise algebra, no positivity). -/
theorem target_eq (P : Measure[m₀] Ω) (pe : α → σ → ℝ) (f0 : σ → ℝ)
    (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ)
    (f01234 : σ → α → σ → α → σ → ℝ) (f012345 : σ → α → σ → α → σ → α → ℝ)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (S2 : Ω → σ) (A2 : Ω → α)
    (R : Ω → ℝ) :
    target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R = ∫ ω, W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω ∂P := by
  unfold target W0 W1 W2
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  simp only [div_eq_mul_inv, mul_inv]
  ring

end Objects

/-! ## §3 The hypotheses -- every field is Kallus and Uehara's, or the definition of a
registered symbol -/

/-- The law hypotheses of the three-stage policy value in the non-Markov model M1, each mapped
to Kallus and Uehara (2020). `sS0, sH0, sS1, sH1, sS2, sH2` play `σ(H_s0) ⊆ σ(H_a0) ⊆ σ(H_s1) ⊆
σ(H_a1) ⊆ σ(H_s2) ⊆ σ(H_a2)`. -/
structure NMDP3Law {Ω : Type*} (sS0 sH0 sS1 sH1 sS2 sH2 : MeasurableSpace Ω)
    {m₀ : MeasurableSpace Ω} (P : Measure[m₀] Ω)
    {σ : Type*} [MeasurableSpace σ] (ν : Measure σ)
    {α : Type*} [MeasurableSpace α] (μA : Measure α)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (S2 : Ω → σ) (A2 : Ω → α)
    (R : Ω → ℝ)
    (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ)
    (f01234 : σ → α → σ → α → σ → ℝ) (f012345 : σ → α → σ → α → σ → α → ℝ)
    (pe : α → σ → ℝ)
    (q2 : σ → α → σ → α → σ → α → ℝ) (g2 : σ → α → σ → α → σ → ℝ)
    (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ) (q0 : σ → α → ℝ) (g0 : σ → ℝ) :
    Prop where
  /-- The filtration `σ(H_s0) ⊆ σ(H_a0) ⊆ σ(H_s1) ⊆ σ(H_a1) ⊆ σ(H_s2) ⊆ σ(H_a2) ⊆ m₀`. -/
  sS0_le : sS0 ≤ sH0
  sH0_le : sH0 ≤ sS1
  sS1_le : sS1 ≤ sH1
  sH1_le : sH1 ≤ sS2
  sS2_le : sS2 ≤ sH2
  sH2_le : sH2 ≤ m₀
  /-- Measurability of the coordinates at their place in the filtration. -/
  S0_meas : Measurable[sS0] S0
  A0_meas : Measurable[sH0] A0
  S1_meas : Measurable[sS1] S1
  A1_meas : Measurable[sH1] A1
  S2_meas : Measurable[sS2] S2
  A2_meas : Measurable[sH2] A2
  /-- Measurability of the history densities. -/
  f0_meas : Measurable f0
  f01_meas : Measurable (Function.uncurry f01)
  f012_meas : Measurable (fun p : (σ × α) × σ => f012 p.1.1 p.1.2 p.2)
  f0123_meas : Measurable (fun p : (σ × α) × (σ × α) => f0123 p.1.1 p.1.2 p.2.1 p.2.2)
  f01234_meas : Measurable (fun p : ((σ × α) × (σ × α)) × σ =>
    f01234 p.1.1.1 p.1.1.2 p.1.2.1 p.1.2.2 p.2)
  f012345_meas : Measurable (fun p : ((σ × α) × (σ × α)) × (σ × α) =>
    f012345 p.1.1.1 p.1.1.2 p.1.2.1 p.1.2.2 p.2.1 p.2.2)
  /-- Measurability of the (fixed, known) evaluation policy. -/
  pe_meas : Measurable (Function.uncurry pe)
  /-- Measurability of the three regressions. -/
  q2_meas : Measurable (fun p : ((σ × α) × (σ × α)) × (σ × α) =>
    q2 p.1.1.1 p.1.1.2 p.1.2.1 p.1.2.2 p.2.1 p.2.2)
  q1_meas : Measurable (fun p : (σ × α) × (σ × α) => q1 p.1.1 p.1.2 p.2.1 p.2.2)
  q0_meas : Measurable (Function.uncurry q0)
  /-- The densities of the action histories are nonnegative. -/
  f01_nonneg : ∀ s a, 0 ≤ f01 s a
  f0123_nonneg : ∀ s a s' a', 0 ≤ f0123 s a s' a'
  f012345_nonneg : ∀ s a s' a' s'' a'', 0 ≤ f012345 s a s' a' s'' a''
  /-- The binding of `f_S0`: the initial-state marginal of the same law (UNKNOWN). -/
  marg0 : ∀ s, f0 s = ∫ a, f01 s a ∂μA
  /-- The binding of `f_S0_A0_S1`: the `H_s1` marginal. -/
  marg012 : ∀ s a s', f012 s a s' = ∫ a', f0123 s a s' a' ∂μA
  /-- The binding of `f_S0_A0_S1_A1_S2`: the `H_s2` marginal. -/
  marg01234 : ∀ s a s' a' s'', f01234 s a s' a' s'' = ∫ a'', f012345 s a s' a' s'' a'' ∂μA
  /-- The binding of `f_S0_A0`: `(S0, A0)` has density `f01` w.r.t. `ν ⊗ μA`. -/
  law01 : P.map (fun ω => (S0 ω, A0 ω))
    = (ν.prod μA).withDensity (fun p => ENNReal.ofReal (f01 p.1 p.2))
  /-- The binding of `f_S0_A0_S1_A1`: `H_a1` has density `f0123`. -/
  law0123 : P.map (fun ω => ((S0 ω, A0 ω), (S1 ω, A1 ω)))
    = ((ν.prod μA).prod (ν.prod μA)).withDensity
        (fun p => ENNReal.ofReal (f0123 p.1.1 p.1.2 p.2.1 p.2.2))
  /-- The binding of `f_S0_A0_S1_A1_S2_A2`: `H_a2` has density `f012345` -- Kallus and
  Uehara's densities with respect to reference measures; every factor free (the model M1). -/
  law012345 : P.map (fun ω => (((S0 ω, A0 ω), (S1 ω, A1 ω)), (S2 ω, A2 ω)))
    = (((ν.prod μA).prod (ν.prod μA)).prod (ν.prod μA)).withDensity
        (fun p => ENNReal.ofReal (f012345 p.1.1.1 p.1.1.2 p.1.2.1 p.1.2.2 p.2.1 p.2.2))
  /-- **Kallus and Uehara's Assumption 1 (sequential overlap)**, as printed (JMLR p. 5):
  "The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′ for all t = 0, . . . , T."
  The η-clause at `t = 0, 1, 2`, one `C`, without dividing (`π^b_t = f_{H_{a_t}}/f_{H_{s_t}}`).
  The μ-clause is derived (`mu_clause`). -/
  ovl : ∃ C : ℝ, (∀ s a, 0 ≤ pe a s * f0 s ∧ pe a s * f0 s ≤ C * f01 s a)
    ∧ (∀ s a s' a', 0 ≤ pe a' s' * f012 s a s' ∧ pe a' s' * f012 s a s' ≤ C * f0123 s a s' a')
    ∧ (∀ s a s' a' s'' a'', 0 ≤ pe a'' s'' * f01234 s a s' a' s''
        ∧ pe a'' s'' * f01234 s a s' a' s'' ≤ C * f012345 s a s' a' s'' a'')
  /-- Measurability: the reward is a random variable. -/
  R_meas : AEStronglyMeasurable R P
  /-- **Kallus and Uehara's Assumption 2 (bounded rewards)**, as printed (JMLR p. 5): "The
  reward r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T." The terminal reward, almost
  surely (`r_0 = r_1 ≡ 0`). -/
  R_bdd : ∃ Rmax : ℝ, ∀ᵐ ω ∂P, 0 ≤ R ω ∧ R ω ≤ Rmax
  /-- Nuisance identity: `q2` is the reward regression `E[R | H_a2]` (`q_2`). -/
  nuis_q2 : P[R | sH2] =ᵐ[P] fun ω => q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)
  /-- Nuisance identity: `v2 = f01234·g2` is `E[η₂ R | H_s2]` (`v_2`, integrable form; the IR
  atom `g2 = E[pe·R/f012345 | H_s2]`). -/
  nuis_v2 : P[fun ω => W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sS2] =ᵐ[P] v2 f01234 g2 S0 A0 S1 A1 S2
  /-- Nuisance identity: `q1` is `E[v2 | H_a1]` (`q_1`; the IR atom `E[g2·f01234 | H_a1]`). -/
  nuis_q1 : P[v2 f01234 g2 S0 A0 S1 A1 S2 | sH1] =ᵐ[P] fun ω => q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)
  /-- Nuisance identity: `v1 = f012·g1` is `E[η₁ v2 | H_s1]` (`v_1`, integrable form). -/
  nuis_v1 : P[fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * v2 f01234 g2 S0 A0 S1 A1 S2 ω | sS1] =ᵐ[P] v1 f012 g1 S0 A0 S1
  /-- Nuisance identity (the IR's FLAT atom): `q0 = E[η₁ η₂ R | H_a0]`. -/
  nuis_q0 : P[fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sH0] =ᵐ[P] fun ω => q0 (S0 ω) (A0 ω)
  /-- Nuisance identity (the IR's FLAT atom, integrable form): `v0 = f0·g0 = E[η₀ η₁ η₂ R | S0]`. -/
  nuis_v0 : P[fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sS0] =ᵐ[P] v0 f0 g0 S0

namespace NMDP3Law

variable {Ω : Type*} {sS0 sH0 sS1 sH1 sS2 sH2 m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} {σ : Type*} [MeasurableSpace σ] {ν : Measure σ}
  {α : Type*} [MeasurableSpace α] {μA : Measure α}
  {S0 : Ω → σ} {A0 : Ω → α} {S1 : Ω → σ} {A1 : Ω → α} {S2 : Ω → σ} {A2 : Ω → α}
  {R : Ω → ℝ}
  {f0 : σ → ℝ} {f01 : σ → α → ℝ} {f012 : σ → α → σ → ℝ} {f0123 : σ → α → σ → α → ℝ}
  {f01234 : σ → α → σ → α → σ → ℝ} {f012345 : σ → α → σ → α → σ → α → ℝ}
  {pe : α → σ → ℝ}
  {q2 : σ → α → σ → α → σ → α → ℝ} {g2 : σ → α → σ → α → σ → ℝ}
  {q1 : σ → α → σ → α → ℝ} {g1 : σ → α → σ → ℝ} {q0 : σ → α → ℝ} {g0 : σ → ℝ}

/-! ### The filtration and measurability -/

theorem sS0_le_sS1 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sS0 ≤ sS1 := h.sS0_le.trans h.sH0_le
theorem sH0_le_sH1 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sH0 ≤ sH1 := h.sH0_le.trans h.sS1_le
theorem sH1_le_sH2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sH1 ≤ sH2 := h.sH1_le.trans h.sS2_le
theorem sH0_le_sS2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sH0 ≤ sS2 := h.sH0_le_sH1.trans h.sH1_le
theorem sH0_le_sH2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sH0 ≤ sH2 := h.sH0_le_sS2.trans h.sS2_le
theorem sS2_le_m (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sS2 ≤ m₀ := h.sS2_le.trans h.sH2_le
theorem sH1_le_m (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sH1 ≤ m₀ := h.sH1_le.trans h.sS2_le_m
theorem sS1_le_m (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sS1 ≤ m₀ := h.sS1_le.trans h.sH1_le_m
theorem sH0_le_m (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sH0 ≤ m₀ := h.sH0_le.trans h.sS1_le_m
theorem sS0_le_m (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sS0 ≤ m₀ := h.sS0_le.trans h.sH0_le_m

theorem S0_h0 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sH0] S0 := h.S0_meas.mono h.sS0_le le_rfl
theorem S0_s1 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sS1] S0 := h.S0_meas.mono h.sS0_le_sS1 le_rfl
theorem A0_s1 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sS1] A0 := h.A0_meas.mono h.sH0_le le_rfl
theorem S0_h1 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sH1] S0 := h.S0_s1.mono h.sS1_le le_rfl
theorem A0_h1 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sH1] A0 := h.A0_s1.mono h.sS1_le le_rfl
theorem S1_h1 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sH1] S1 := h.S1_meas.mono h.sS1_le le_rfl
theorem S0_s2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sS2] S0 := h.S0_h1.mono h.sH1_le le_rfl
theorem A0_s2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sS2] A0 := h.A0_h1.mono h.sH1_le le_rfl
theorem S1_s2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sS2] S1 := h.S1_h1.mono h.sH1_le le_rfl
theorem A1_s2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sS2] A1 := h.A1_meas.mono h.sH1_le le_rfl
theorem S0_h2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sH2] S0 := h.S0_s2.mono h.sS2_le le_rfl
theorem A0_h2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sH2] A0 := h.A0_s2.mono h.sS2_le le_rfl
theorem S1_h2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sH2] S1 := h.S1_s2.mono h.sS2_le le_rfl
theorem A1_h2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sH2] A1 := h.A1_s2.mono h.sS2_le le_rfl
theorem S2_h2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable[sH2] S2 := h.S2_meas.mono h.sS2_le le_rfl
theorem S0_meas₀ (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable S0 := h.S0_h2.mono h.sH2_le le_rfl
theorem A0_meas₀ (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable A0 := h.A0_h2.mono h.sH2_le le_rfl
theorem S1_meas₀ (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable S1 := h.S1_h2.mono h.sH2_le le_rfl
theorem A1_meas₀ (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable A1 := h.A1_h2.mono h.sH2_le le_rfl
theorem S2_meas₀ (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable S2 := h.S2_h2.mono h.sH2_le le_rfl
theorem A2_meas₀ (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : Measurable A2 := h.A2_meas.mono h.sH2_le le_rfl

theorem W0_sm (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : StronglyMeasurable[sH0] (W0 pe f0 f01 S0 A0) := by
  have hpe : Measurable[sH0] (fun ω => pe (A0 ω) (S0 ω)) :=
    h.pe_meas.comp (h.A0_meas.prodMk h.S0_h0)
  have hf0 : Measurable[sH0] (fun ω => f0 (S0 ω)) := h.f0_meas.comp h.S0_h0
  have hf01 : Measurable[sH0] (fun ω => f01 (S0 ω) (A0 ω)) :=
    h.f01_meas.comp (h.S0_h0.prodMk h.A0_meas)
  exact ((hpe.mul hf0).div hf01).stronglyMeasurable

theorem W1_sm (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : StronglyMeasurable[sH1] (W1 pe f012 f0123 S0 A0 S1 A1) := by
  have hH : Measurable[sH1] (fun ω => (S0 ω, A0 ω)) := h.S0_h1.prodMk h.A0_h1
  have hpe : Measurable[sH1] (fun ω => pe (A1 ω) (S1 ω)) :=
    h.pe_meas.comp (h.A1_meas.prodMk h.S1_h1)
  have hf012 : Measurable[sH1] (fun ω => f012 (S0 ω) (A0 ω) (S1 ω)) :=
    h.f012_meas.comp (hH.prodMk h.S1_h1)
  have hf0123 : Measurable[sH1] (fun ω => f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) :=
    h.f0123_meas.comp (hH.prodMk (h.S1_h1.prodMk h.A1_meas))
  exact ((hpe.mul hf012).div hf0123).stronglyMeasurable

theorem H4_h2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    Measurable[sH2] (fun ω => ((S0 ω, A0 ω), (S1 ω, A1 ω))) :=
  (h.S0_h2.prodMk h.A0_h2).prodMk (h.S1_h2.prodMk h.A1_h2)

theorem W2_sm (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : StronglyMeasurable[sH2] (W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2) := by
  have hpe : Measurable[sH2] (fun ω => pe (A2 ω) (S2 ω)) :=
    h.pe_meas.comp (h.A2_meas.prodMk h.S2_h2)
  have hf5 : Measurable[sH2] (fun ω => f01234 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω)) :=
    h.f01234_meas.comp (h.H4_h2.prodMk h.S2_h2)
  have hf6 : Measurable[sH2]
      (fun ω => f012345 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)) :=
    h.f012345_meas.comp (h.H4_h2.prodMk (h.S2_h2.prodMk h.A2_meas))
  exact ((hpe.mul hf5).div hf6).stronglyMeasurable

theorem q2_sm (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : StronglyMeasurable[sH2] (fun ω => q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)) :=
  (h.q2_meas.comp (h.H4_h2.prodMk (h.S2_h2.prodMk h.A2_meas))).stronglyMeasurable

theorem q1_sm (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : StronglyMeasurable[sH1] (fun ω => q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) :=
  (h.q1_meas.comp ((h.S0_h1.prodMk h.A0_h1).prodMk (h.S1_h1.prodMk h.A1_meas))).stronglyMeasurable

theorem q0_sm (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : StronglyMeasurable[sH0] (fun ω => q0 (S0 ω) (A0 ω)) :=
  (h.q0_meas.comp (h.S0_h0.prodMk h.A0_meas)).stronglyMeasurable

theorem lam1_sm (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    StronglyMeasurable[sH1] (fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω) :=
  (h.W0_sm.mono h.sH0_le_sH1).mul h.W1_sm

theorem lam2_sm (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    StronglyMeasurable[sH2] (fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω) :=
  (h.lam1_sm.mono h.sH1_le_sH2).mul h.W2_sm

/-! ### Square-integrable rewards (derived from Assumption 2, never assumed) -/

theorem R_abs_le (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∃ Rmax : ℝ, ∀ᵐ ω ∂P, |R ω| ≤ Rmax := by
  obtain ⟨M, hM⟩ := h.R_bdd
  exact ⟨M, hM.mono fun ω hω => abs_le.2 ⟨by linarith [hω.1, hω.2], hω.2⟩⟩

theorem R_L2 [IsFiniteMeasure P] (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : MemLp R 2 P := by
  obtain ⟨M, hM⟩ := h.R_abs_le
  exact MemLp.of_bound h.R_meas M (hM.mono fun ω hω => by rwa [Real.norm_eq_abs])

/-! ### The ratios are bounded (derived from Assumption 1, never assumed) -/

/-- **`0 ≤ η_t ≤ C`** at every stage, EVERYWHERE (from the printed η-clause). -/
theorem lam_bounds (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∃ C : ℝ, 0 ≤ C
    ∧ (∀ ω, 0 ≤ W0 pe f0 f01 S0 A0 ω ∧ W0 pe f0 f01 S0 A0 ω ≤ C)
    ∧ (∀ ω, 0 ≤ W1 pe f012 f0123 S0 A0 S1 A1 ω ∧ W1 pe f012 f0123 S0 A0 S1 A1 ω ≤ C)
    ∧ (∀ ω, 0 ≤ W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω ∧ W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω ≤ C) := by
  obtain ⟨C, h0, h1, h2⟩ := h.ovl
  refine ⟨max C 0, le_max_right C 0, fun ω => ?_, fun ω => ?_, fun ω => ?_⟩
  · exact ratio_mem _ _ C (h0 (S0 ω) (A0 ω)).1 (h0 (S0 ω) (A0 ω)).2 (h.f01_nonneg _ _)
  · exact ratio_mem _ _ C (h1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)).1
      (h1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)).2 (h.f0123_nonneg _ _ _ _)
  · exact ratio_mem _ _ C (h2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)).1
      (h2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)).2 (h.f012345_nonneg _ _ _ _ _ _)

/-- **`0 ≤ λ₁ ≤ C²` and `0 ≤ λ₂ ≤ C³`** everywhere. -/
theorem lam12_bounds (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∃ C : ℝ, 0 ≤ C
    ∧ (∀ ω, 0 ≤ W0 pe f0 f01 S0 A0 ω ∧ W0 pe f0 f01 S0 A0 ω ≤ C)
    ∧ (∀ ω, 0 ≤ W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω ∧ W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω ≤ C ^ 2)
    ∧ (∀ ω, 0 ≤ W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω
        ∧ W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω ≤ C ^ 3) := by
  obtain ⟨C, hC, e0, e1, e2⟩ := h.lam_bounds
  have l1 : ∀ ω, 0 ≤ W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω ∧ W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω ≤ C ^ 2 := fun ω =>
    ⟨mul_nonneg (e0 ω).1 (e1 ω).1, by
      rw [sq]; exact mul_le_mul (e0 ω).2 (e1 ω).2 (e1 ω).1 hC⟩
  refine ⟨C, hC, e0, l1, fun ω => ⟨mul_nonneg (l1 ω).1 (e2 ω).1, ?_⟩⟩
  rw [pow_succ]
  exact mul_le_mul (l1 ω).2 (e2 ω).2 (e2 ω).1 (pow_nonneg hC 2)

theorem W0_abs (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∃ C : ℝ, ∀ ω, |W0 pe f0 f01 S0 A0 ω| ≤ C := by
  obtain ⟨C, -, e0, -, -⟩ := h.lam_bounds
  exact ⟨C, fun ω => abs_le_of_mem (e0 ω)⟩

theorem W1_abs (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∃ C : ℝ, ∀ ω, |W1 pe f012 f0123 S0 A0 S1 A1 ω| ≤ C := by
  obtain ⟨C, -, -, e1, -⟩ := h.lam_bounds
  exact ⟨C, fun ω => abs_le_of_mem (e1 ω)⟩

theorem W2_abs (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∃ C : ℝ, ∀ ω, |W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω| ≤ C := by
  obtain ⟨C, -, -, -, e2⟩ := h.lam_bounds
  exact ⟨C, fun ω => abs_le_of_mem (e2 ω)⟩

theorem W12_abs (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∃ C : ℝ, ∀ ω, |W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω| ≤ C := by
  obtain ⟨C, hC, -, e1, e2⟩ := h.lam_bounds
  exact ⟨C * C, fun ω => abs_le_of_mem ⟨mul_nonneg (e1 ω).1 (e2 ω).1,
    mul_le_mul (e1 ω).2 (e2 ω).2 (e2 ω).1 hC⟩⟩

theorem lam1_abs (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∃ C : ℝ, ∀ ω, |W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω| ≤ C := by
  obtain ⟨C, -, -, e, -⟩ := h.lam12_bounds
  exact ⟨C ^ 2, fun ω => abs_le_of_mem (e ω)⟩

theorem lam2_abs (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∃ C : ℝ, ∀ ω, |W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω| ≤ C := by
  obtain ⟨C, -, -, -, e⟩ := h.lam12_bounds
  exact ⟨C ^ 3, fun ω => abs_le_of_mem (e ω)⟩

/-- **Assumption 1's μ-clause, DERIVED** (not assumed): for ANY sub-σ-algebra `m` -- in
particular `σ(s_t, a_t)`, where `μ_t = E[λ_t | s_t, a_t]` (Table 4, p. 36) -- the conditional
means of `λ₀ = η₀`, `λ₁` and `λ₂` lie in `[0, C]`, `[0, C²]`, `[0, C³]` almost surely. -/
theorem mu_clause [IsProbabilityMeasure P] (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) (m : MeasurableSpace Ω)
    (hm : m ≤ m₀) : ∃ C : ℝ,
    (∀ᵐ ω ∂P, 0 ≤ (P[W0 pe f0 f01 S0 A0 | m]) ω ∧ (P[W0 pe f0 f01 S0 A0 | m]) ω ≤ C)
    ∧ (∀ᵐ ω ∂P, 0 ≤ (P[fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω | m]) ω
        ∧ (P[fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω | m]) ω ≤ C ^ 2)
    ∧ (∀ᵐ ω ∂P, 0 ≤ (P[fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω | m]) ω
        ∧ (P[fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω | m]) ω ≤ C ^ 3) := by
  obtain ⟨C, -, e0, e1, e2⟩ := h.lam12_bounds
  exact ⟨C, condExp_mem_Icc hm ((h.W0_sm.mono h.sH0_le_m).aestronglyMeasurable) e0,
    condExp_mem_Icc hm ((h.lam1_sm.mono h.sH1_le_m).aestronglyMeasurable) e1,
    condExp_mem_Icc hm ((h.lam2_sm.mono h.sH2_le).aestronglyMeasurable) e2⟩

/-! ### The four terms -/

section Core

variable [IsProbabilityMeasure P]

theorem W2R_memLp (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : MemLp (fun ω => W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω) 2 P := by
  obtain ⟨C, hC⟩ := h.W2_abs
  exact memLp2_mul_of_bounded ((h.W2_sm.mono h.sH2_le).aestronglyMeasurable)
    (Filter.Eventually.of_forall hC) h.R_L2

theorem W12R_memLp (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : MemLp (fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω) 2 P := by
  obtain ⟨C, hC⟩ := h.W12_abs
  exact memLp2_mul_of_bounded
    ((((h.W1_sm.mono h.sH1_le_sH2).mul h.W2_sm).mono h.sH2_le).aestronglyMeasurable)
    (Filter.Eventually.of_forall hC) h.R_L2

theorem lam2R_memLp (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    MemLp (fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω) 2 P := by
  obtain ⟨C, hC⟩ := h.lam2_abs
  exact memLp2_mul_of_bounded ((h.lam2_sm.mono h.sH2_le).aestronglyMeasurable)
    (Filter.Eventually.of_forall hC) h.R_L2

/-- **The stage-2 value** `v2 = E[η₂ R | H_s2]` is `L²` (conditional Jensen). -/
theorem v2_memLp (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : MemLp (v2 f01234 g2 S0 A0 S1 A1 S2) 2 P :=
  MemLp.ae_eq h.nuis_v2 (h.W2R_memLp.condExp (m := sS2))

theorem W1v2_memLp (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : MemLp (fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * v2 f01234 g2 S0 A0 S1 A1 S2 ω) 2 P := by
  obtain ⟨C, hC⟩ := h.W1_abs
  exact memLp2_mul_of_bounded ((h.W1_sm.mono h.sH1_le_m).aestronglyMeasurable)
    (Filter.Eventually.of_forall hC) h.v2_memLp

/-- **The stage-1 value** `v1 = E[η₁ v2 | H_s1]` is `L²`. -/
theorem v1_memLp (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : MemLp (v1 f012 g1 S0 A0 S1) 2 P :=
  MemLp.ae_eq h.nuis_v1 (h.W1v2_memLp.condExp (m := sS1))

/-- **The initial value** `v0 = E[η₀ η₁ η₂ R | S0]` is `L²`. -/
theorem v0_memLp (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : MemLp (v0 f0 g0 S0) 2 P :=
  MemLp.ae_eq h.nuis_v0 (h.lam2R_memLp.condExp (m := sS0))

/-- **The flat and the nested stage-0 regressions agree**: `E[η₁ v2 | H_a0] = E[η₁ η₂ R | H_a0]`
(pull `η₁` out at `H_s2`, then the tower). -/
theorem W1v2_tower (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    P[fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * v2 f01234 g2 S0 A0 S1 A1 S2 ω | sH0] =ᵐ[P] P[fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sH0] := by
  obtain ⟨C, hC⟩ := h.W1_abs
  have e1 : (fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * v2 f01234 g2 S0 A0 S1 A1 S2 ω)
      =ᵐ[P] fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * (P[fun ω => W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sS2]) ω := by
    filter_upwards [h.nuis_v2] with ω hω
    rw [hω]
  have e2 : P[fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * (P[fun ω => W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sS2]) ω | sH0]
      =ᵐ[P] P[fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * (W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω) | sH0] :=
    condExp_mul_condExp_of_le h.sH0_le_sS2 h.sS2_le_m (h.W1_sm.mono h.sH1_le)
      (Filter.Eventually.of_forall hC) h.W2R_memLp
  have e3 : P[fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * (W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω) | sH0]
      = P[fun ω => W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sH0] := by
    congr 1
    funext ω
    ring
  rw [e3] at e2
  exact (condExp_congr_ae e1).trans e2

/-- **`q0 = E[v1 | H_a0]`**: Theorem 1's nested regression, DERIVED from the flat binding. -/
theorem q0_tower (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : P[v1 f012 g1 S0 A0 S1 | sH0] =ᵐ[P] fun ω => q0 (S0 ω) (A0 ω) :=
  (condExp_congr_ae h.nuis_v1.symm).trans
    ((condExp_condExp_of_le h.sH0_le h.sS1_le_m).trans (h.W1v2_tower.trans h.nuis_q0))

/-- **The stage-2 weighted residual** `λ₂(R − q2)` is `L²` and has mean zero. -/
theorem resid2 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    MemLp (fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * (R ω - q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω))) 2 P
      ∧ ∫ ω, W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * (R ω - q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)) ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.lam2_abs
  exact weighted_residual_memLp_and_mean_zero (m := sH2) h.sH2_le h.lam2_sm
    (Filter.Eventually.of_forall hC) h.q2_sm h.R_L2 h.nuis_q2

/-- **The stage-1 weighted residual** `λ₁(v2 − q1)` is `L²` and has mean zero. -/
theorem resid1 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    MemLp (fun ω => W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * (v2 f01234 g2 S0 A0 S1 A1 S2 ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))) 2 P
      ∧ ∫ ω, W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * (v2 f01234 g2 S0 A0 S1 A1 S2 ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.lam1_abs
  exact weighted_residual_memLp_and_mean_zero (m := sH1) h.sH1_le_m h.lam1_sm
    (Filter.Eventually.of_forall hC) h.q1_sm h.v2_memLp h.nuis_q1

/-- **The stage-0 weighted residual** `η₀(v1 − q0)` is `L²` and has mean zero. -/
theorem resid0 (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    MemLp (fun ω => W0 pe f0 f01 S0 A0 ω * (v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω))) 2 P
      ∧ ∫ ω, W0 pe f0 f01 S0 A0 ω * (v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω)) ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.W0_abs
  exact weighted_residual_memLp_and_mean_zero (m := sH0) h.sH0_le_m h.W0_sm
    (Filter.Eventually.of_forall hC) h.q0_sm h.v1_memLp h.q0_tower

/-- **The initial value has mean `θ`**: `E[v0] = E[η₀ η₁ η₂ R] = θ`. This is also the binding of
the IR's centring atom to the lowered target. -/
theorem v0_integral (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∫ ω, v0 f0 g0 S0 ω ∂P = target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R := by
  rw [target_eq, ← integral_congr_ae h.nuis_v0]
  exact integral_condExp h.sS0_le_m

theorem hRepr_memLp (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : MemLp (hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R) 2 P :=
  (((h.resid2).1.add (h.resid1).1).add (h.resid0).1).add h.v0_memLp

theorem hRepr_integral (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∫ ω, hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω ∂P = target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R := by
  have i2 := (h.resid2).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i1 := (h.resid1).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i0 := (h.resid0).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have iv := h.v0_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  show ∫ ω, (W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * (R ω - q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω))
      + W0 pe f0 f01 S0 A0 ω * W1 pe f012 f0123 S0 A0 S1 A1 ω * (v2 f01234 g2 S0 A0 S1 A1 S2 ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))
      + W0 pe f0 f01 S0 A0 ω * (v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω))
      + v0 f0 g0 S0 ω) ∂P = _
  rw [integral_four i2 i1 i0 iv, (h.resid2).2, (h.resid1).2, (h.resid0).2, h.v0_integral]
  ring

theorem candidateRaw_integral (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) (θ : ℝ) :
    ∫ ω, candidateRaw pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R θ ω ∂P = target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R - θ := by
  have hint : Integrable (hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R) P := h.hRepr_memLp.integrable (by norm_num)
  show ∫ ω, (hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω - θ) ∂P = _
  rw [integral_sub hint (integrable_const θ), h.hRepr_integral]
  simp

/-- **The centring constant, pinned (an iff)**: one copy of `θ`. -/
theorem centring_constant_unique (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) (θ : ℝ) :
    ∫ ω, candidateRaw pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R θ ω ∂P = 0 ↔ θ = target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R := by
  rw [h.candidateRaw_integral]
  constructor
  · intro e; linarith
  · intro e; rw [e]; ring

/-- **Representation against the compiled derivative**, for every mean-zero `s ∈ L²`. -/
theorem representation (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) (θ : ℝ) (s : Ω → ℝ) (hs2 : MemLp s 2 P)
    (hs0 : ∫ ω, s ω ∂P = 0) :
    ∫ ω, candidateRaw pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R θ ω * s ω ∂P = ∫ ω, hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω * s ω ∂P := by
  have hKs : Integrable (fun ω => hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω * s ω) P := h.hRepr_memLp.integrable_mul hs2
  have hcs : Integrable (fun ω => θ * s ω) P := (hs2.integrable (by norm_num)).const_mul θ
  have hrw : (fun ω => candidateRaw pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R θ ω * s ω) = fun ω => hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω * s ω - θ * s ω := by
    funext ω; simp only [candidateRaw]; ring
  rw [hrw, integral_sub hKs hcs, integral_const_mul, hs0]
  ring

theorem candidate_memLp_and_mean_zero (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    MemLp (candidateRaw pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R (target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R)) 2 P ∧ ∫ ω, candidateRaw pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R (target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R) ω ∂P = 0 := by
  refine ⟨?_, (h.centring_constant_unique _).2 rfl⟩
  show MemLp (fun ω => hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω - target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R) 2 P
  exact h.hRepr_memLp.sub (memLp_const _)

end Core

/-! ### The printed denominators are positive almost surely -/

theorem ae_f01_pos (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∀ᵐ ω ∂P, 0 < f01 (S0 ω) (A0 ω) := by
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

theorem ae_f0123_pos (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∀ᵐ ω ∂P, 0 < f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω) := by
  have hS : MeasurableSet {p : (σ × α) × (σ × α) | f0123 p.1.1 p.1.2 p.2.1 p.2.2 ≤ 0} :=
    measurableSet_le h.f0123_meas measurable_const
  have h0 : P.map (fun ω => ((S0 ω, A0 ω), (S1 ω, A1 ω)))
      {p : (σ × α) × (σ × α) | f0123 p.1.1 p.1.2 p.2.1 p.2.2 ≤ 0} = 0 := by
    rw [h.law0123, withDensity_apply _ hS]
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

theorem ae_f012345_pos (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    ∀ᵐ ω ∂P, 0 < f012345 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω) := by
  have hS : MeasurableSet {p : ((σ × α) × (σ × α)) × (σ × α) |
      f012345 p.1.1.1 p.1.1.2 p.1.2.1 p.1.2.2 p.2.1 p.2.2 ≤ 0} :=
    measurableSet_le h.f012345_meas measurable_const
  have h0 : P.map (fun ω => (((S0 ω, A0 ω), (S1 ω, A1 ω)), (S2 ω, A2 ω)))
      {p : ((σ × α) × (σ × α)) × (σ × α) |
        f012345 p.1.1.1 p.1.1.2 p.1.2.1 p.1.2.2 p.2.1 p.2.2 ≤ 0} = 0 := by
    rw [h.law012345, withDensity_apply _ hS]
    have hz : Set.EqOn (fun p : ((σ × α) × (σ × α)) × (σ × α) =>
        ENNReal.ofReal (f012345 p.1.1.1 p.1.1.2 p.1.2.1 p.1.2.2 p.2.1 p.2.2)) (fun _ => 0)
        {p : ((σ × α) × (σ × α)) × (σ × α) |
          f012345 p.1.1.1 p.1.1.2 p.1.2.1 p.1.2.2 p.2.1 p.2.2 ≤ 0} :=
      fun p hp => ENNReal.ofReal_eq_zero.2 hp
    rw [setLIntegral_congr_fun hS hz]
    simp
  rw [Measure.map_apply (((h.S0_meas₀.prodMk h.A0_meas₀).prodMk
    (h.S1_meas₀.prodMk h.A1_meas₀)).prodMk (h.S2_meas₀.prodMk h.A2_meas₀)) hS] at h0
  rw [ae_iff]
  refine measure_mono_null (fun ω hω => ?_) h0
  simp only [Set.mem_setOf_eq, not_lt] at hω
  exact hω

end NMDP3Law

/-! ## §4 The StatLean adapter -/

section Certificate

variable {Ω : Type*} {sS0 sH0 sS1 sH1 sS2 sH2 m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {σ : Type*} [MeasurableSpace σ]
  {ν : Measure σ} {α : Type*} [MeasurableSpace α] {μA : Measure α}
  {S0 : Ω → σ} {A0 : Ω → α} {S1 : Ω → σ} {A1 : Ω → α} {S2 : Ω → σ} {A2 : Ω → α}
  {R : Ω → ℝ}
  {f0 : σ → ℝ} {f01 : σ → α → ℝ} {f012 : σ → α → σ → ℝ} {f0123 : σ → α → σ → α → ℝ}
  {f01234 : σ → α → σ → α → σ → ℝ} {f012345 : σ → α → σ → α → σ → α → ℝ}
  {pe : α → σ → ℝ}
  {q2 : σ → α → σ → α → σ → α → ℝ} {g2 : σ → α → σ → α → σ → ℝ}
  {q1 : σ → α → σ → α → ℝ} {g1 : σ → α → σ → ℝ} {q0 : σ → α → ℝ} {g0 : σ → ℝ}

noncomputable def candidate (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : CandidateIF P where
  raw := candidateRaw pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R (target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R)
  memLp2 := h.candidate_memLp_and_mean_zero.1
  mean_zero := h.candidate_memLp_and_mean_zero.2

/-- **The pathwise derivative** `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED representer. -/
noncomputable def derivCLM (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (h.hRepr_memLp.toLp (hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R))).comp ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = h.hRepr_memLp.toLp (hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R) - (∫ ω, hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω ∂P) • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := h.hRepr_memLp.coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub (h.hRepr_memLp.toLp (hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R)) ((∫ ω, hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3]
  simp only [candidate, candidateRaw]
  rw [h.hRepr_integral]
  ring

theorem eif_clause (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P))) (candidate h).toL2ZeroMean := by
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

/-- **Headline (M1, three stages).** The three-stage non-Markov policy-value candidate (Kallus
and Uehara's Theorem 1 at `T = 2`) is the efficient influence function of `dψ = ⟪hRepr, ·⟫`
on the full tangent space of the model M1, at every law satisfying `NMDP3Law`. -/
theorem nmdp3_value_isEIF (h : NMDP3Law sS0 sH0 sS1 sH1 sS2 sH2 P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P))) (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

#print axioms NMDP3Law.R_L2
#print axioms NMDP3Law.lam_bounds
#print axioms NMDP3Law.mu_clause
#print axioms NMDP3Law.W1v2_tower
#print axioms NMDP3Law.q0_tower
#print axioms NMDP3Law.resid2
#print axioms NMDP3Law.resid1
#print axioms NMDP3Law.resid0
#print axioms NMDP3Law.v0_integral
#print axioms NMDP3Law.hRepr_integral
#print axioms NMDP3Law.centring_constant_unique
#print axioms NMDP3Law.representation
#print axioms NMDP3Law.ae_f01_pos
#print axioms NMDP3Law.ae_f0123_pos
#print axioms NMDP3Law.ae_f012345_pos
#print axioms nmdp3_value_isEIF

end AutoEIF.NMDP3Value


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


/-! # The importance-ratio identity

The compiled stage-2 ratio `η₂ = pe·f01234/f012345` acts on functions of `(s₂, a₂)` as the
evaluation policy does: `E[η₂·G(S2, A2) | H_s2] = ∫ pe(a, S2)·G(S2, a) dμA(a)` almost surely --
from the density bindings and Assumption 1's η-clause alone (Tonelli twice, the marginal binding
`f01234 = ∫ f012345 dμA`). This is what makes the stage-2 value a function of `s₂`
(`MDP3DensityLaw.v2_markov`) without any density-form policy clause. The reference measures
are s-finite (`[SFinite ν] [SFinite μA]`), the standard setting of densities. -/

namespace AutoEIF.MarkovTangent.ImportanceRatio

open MeasureTheory
open scoped ENNReal

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  {β σ α : Type*} [MeasurableSpace β] [MeasurableSpace σ] [MeasurableSpace α]
  {ρ : Measure β} {ν : Measure σ} {μA : Measure α}

/-- The `(b, s)`-section of a set `E ⊆ β × σ`, as an indicator on `β × (σ × α)`. -/
noncomputable def indE (E : Set (β × σ)) (p : β × (σ × α)) : ℝ≥0∞ :=
  E.indicator (fun _ => (1 : ℝ≥0∞)) (p.1, p.2.1)

theorem indE_meas {E : Set (β × σ)} (hE : MeasurableSet E) :
    Measurable (indE (α := α) E) :=
  (measurable_const.indicator hE).comp (measurable_fst.prodMk (measurable_fst.comp measurable_snd))

/-- **Tonelli, twice**: an integral over `β × (σ × α)` as an iterated one. -/
theorem lintegral_triple [SFinite ν] [SFinite μA] {f : β × (σ × α) → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ p, f p ∂(ρ.prod (ν.prod μA)) = ∫⁻ b, ∫⁻ s, ∫⁻ a, f (b, (s, a)) ∂μA ∂ν ∂ρ := by
  rw [lintegral_prod _ hf.aemeasurable]
  refine lintegral_congr fun b => ?_
  exact lintegral_prod _ ((hf.comp measurable_prodMk_left).aemeasurable)

/-- **The importance-ratio identity** (lintegral form). If `Y = (H, (S, A))` has density `F`
w.r.t. `ρ ⊗ (ν ⊗ μA)`, `D = ∫ F dμA` is the `(H, S)`-marginal density and `pe·D ≤ C·F`
(overlap), then for every measurable `E ⊆ β × σ` and measurable `G ≥ 0`,
`∫_{(H,S) ∈ E} (pe·D/F)(Y)·G(S, A) dP = ∫_{(H,S) ∈ E} (∫ pe(a, S)·G(S, a) dμA(a)) dP`. -/
theorem lintegral_ratio_eq [SFinite ν] [SFinite μA] [IsProbabilityMeasure P]
    {Y : Ω → β × (σ × α)} (hY : Measurable Y)
    {F : β → σ → α → ℝ} (hF : Measurable (fun p : β × (σ × α) => F p.1 p.2.1 p.2.2))
    (hF0 : ∀ b s a, 0 ≤ F b s a)
    (hlaw : P.map Y = (ρ.prod (ν.prod μA)).withDensity
      (fun p => ENNReal.ofReal (F p.1 p.2.1 p.2.2)))
    {D : β → σ → ℝ} (hDm : Measurable (fun p : β × σ => D p.1 p.2))
    (hD : ∀ b s, D b s = ∫ a, F b s a ∂μA)
    {pe : α → σ → ℝ} (hpe : Measurable (Function.uncurry pe)) {C : ℝ}
    (hov : ∀ b s a, 0 ≤ pe a s * D b s ∧ pe a s * D b s ≤ C * F b s a)
    {G : σ × α → ℝ≥0∞} (hG : Measurable G)
    {E : Set (β × σ)} (hE : MeasurableSet E) :
    ∫⁻ ω, indE E (Y ω) * (ENNReal.ofReal (pe (Y ω).2.2 (Y ω).2.1 * D (Y ω).1 (Y ω).2.1
        / F (Y ω).1 (Y ω).2.1 (Y ω).2.2) * G (Y ω).2) ∂P
      = ∫⁻ ω, indE E (Y ω) * ∫⁻ a, ENNReal.ofReal (pe a (Y ω).2.1) * G ((Y ω).2.1, a) ∂μA ∂P := by
  -- measurability of the pieces
  have hFm' : Measurable (fun p : β × (σ × α) => ENNReal.ofReal (F p.1 p.2.1 p.2.2)) :=
    ENNReal.measurable_ofReal.comp hF
  have hpe' : Measurable (fun p : β × (σ × α) => pe p.2.2 p.2.1) :=
    hpe.comp ((measurable_snd.comp measurable_snd).prodMk (measurable_fst.comp measurable_snd))
  have hD' : Measurable (fun p : β × (σ × α) => D p.1 p.2.1) :=
    hDm.comp (measurable_fst.prodMk (measurable_fst.comp measurable_snd))
  have hG' : Measurable (fun p : β × (σ × α) => G p.2) := hG.comp measurable_snd
  have hI : Measurable (indE (α := α) E) := indE_meas hE
  have hΦ : Measurable (fun s : σ => ∫⁻ a, ENNReal.ofReal (pe a s) * G (s, a) ∂μA) := by
    have : Measurable (fun q : σ × α => ENNReal.ofReal (pe q.2 q.1) * G q) :=
      (ENNReal.measurable_ofReal.comp (hpe.comp (measurable_snd.prodMk measurable_fst))).mul hG
    exact this.lintegral_prod_right'
  have hl : Measurable (fun p : β × (σ × α) =>
      indE E p * (ENNReal.ofReal (pe p.2.2 p.2.1 * D p.1 p.2.1 / F p.1 p.2.1 p.2.2) * G p.2)) :=
    hI.mul ((ENNReal.measurable_ofReal.comp ((hpe'.mul hD').div hF)).mul hG')
  have hr : Measurable (fun p : β × (σ × α) =>
      indE E p * ∫⁻ a, ENNReal.ofReal (pe a p.2.1) * G (p.2.1, a) ∂μA) :=
    hI.mul (hΦ.comp (measurable_fst.comp measurable_snd))
  -- D is nonnegative
  have hD0 : ∀ b s, 0 ≤ D b s := fun b s => by
    rw [hD]; exact integral_nonneg fun a => hF0 b s a
  -- push both sides to the law of Y, then to the reference measure
  rw [← lintegral_map hl hY, ← lintegral_map hr hY, hlaw,
    lintegral_withDensity_eq_lintegral_mul _ hFm' hl,
    lintegral_withDensity_eq_lintegral_mul _ hFm' hr]
  simp only [Pi.mul_apply]
  rw [lintegral_triple (hFm'.mul hl), lintegral_triple (hFm'.mul hr)]
  -- the total mass is one, so the inner marginal lintegral is `ofReal D` almost everywhere
  have htot : ∫⁻ b, ∫⁻ s, ∫⁻ a, ENNReal.ofReal (F b s a) ∂μA ∂ν ∂ρ = 1 := by
    have h1 : (P.map Y) Set.univ = 1 := by
      rw [Measure.map_apply hY MeasurableSet.univ, Set.preimage_univ, measure_univ]
    rw [hlaw, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
      lintegral_triple hFm'] at h1
    exact h1
  have hin : Measurable (fun q : β × σ => ∫⁻ a, ENNReal.ofReal (F q.1 q.2 a) ∂μA) := by
    have : Measurable (fun q : (β × σ) × α => ENNReal.ofReal (F q.1.1 q.1.2 q.2)) :=
      ENNReal.measurable_ofReal.comp (hF.comp
        ((measurable_fst.comp measurable_fst).prodMk
          ((measurable_snd.comp measurable_fst).prodMk measurable_snd)))
    exact this.lintegral_prod_right'
  have hmid : Measurable (fun b : β => ∫⁻ s, ∫⁻ a, ENNReal.ofReal (F b s a) ∂μA ∂ν) :=
    hin.lintegral_prod_right'
  have hb : ∀ᵐ b ∂ρ, ∫⁻ s, ∫⁻ a, ENNReal.ofReal (F b s a) ∂μA ∂ν < ∞ :=
    ae_lt_top hmid (by rw [htot]; exact ENNReal.one_ne_top)
  have hbs : ∀ᵐ b ∂ρ, ∀ᵐ s ∂ν, ∫⁻ a, ENNReal.ofReal (F b s a) ∂μA = ENNReal.ofReal (D b s) := by
    filter_upwards [hb] with b hb
    have hs : ∀ᵐ s ∂ν, ∫⁻ a, ENNReal.ofReal (F b s a) ∂μA < ∞ :=
      ae_lt_top (hin.comp measurable_prodMk_left) hb.ne
    filter_upwards [hs] with s hs
    have hint : Integrable (fun a => F b s a) μA := by
      refine ⟨(hF.comp (measurable_const.prodMk (measurable_const.prodMk measurable_id))
        ).aestronglyMeasurable, ?_⟩
      rw [hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall fun a => hF0 b s a)]
      exact hs
    rw [hD, ofReal_integral_eq_lintegral_ofReal hint
      (Filter.Eventually.of_forall fun a => hF0 b s a)]
  -- compute both sides to `∫ b, ∫ s, 1_E · ofReal D · Φ(s)`
  have lhs : ∀ b s, ∫⁻ a, ENNReal.ofReal (F b s a) * (indE E (b, (s, a)) *
        (ENNReal.ofReal (pe a s * D b s / F b s a) * G (s, a))) ∂μA
      = E.indicator (fun _ => (1 : ℝ≥0∞)) (b, s) * ENNReal.ofReal (D b s)
          * ∫⁻ a, ENNReal.ofReal (pe a s) * G (s, a) ∂μA := by
    intro b s
    have hpt : ∀ a, ENNReal.ofReal (F b s a) * (indE E (b, (s, a)) *
        (ENNReal.ofReal (pe a s * D b s / F b s a) * G (s, a)))
        = E.indicator (fun _ => (1 : ℝ≥0∞)) (b, s) * ENNReal.ofReal (D b s)
          * (ENNReal.ofReal (pe a s) * G (s, a)) := by
      intro a
      have hx : F b s a * (pe a s * D b s / F b s a) = D b s * pe a s := by
        rcases eq_or_ne (F b s a) 0 with h0 | h0
        · have hz : pe a s * D b s = 0 := by
            have := hov b s a
            rw [h0, mul_zero] at this
            exact le_antisymm this.2 this.1
          rw [h0, zero_mul, mul_comm (D b s), hz]
        · field_simp
      have e1 : ENNReal.ofReal (F b s a) * ENNReal.ofReal (pe a s * D b s / F b s a)
          = ENNReal.ofReal (D b s) * ENNReal.ofReal (pe a s) := by
        rw [← ENNReal.ofReal_mul (hF0 b s a), hx, ENNReal.ofReal_mul (hD0 b s)]
      simp only [indE]
      calc ENNReal.ofReal (F b s a) * (E.indicator (fun _ => (1 : ℝ≥0∞)) (b, s) *
            (ENNReal.ofReal (pe a s * D b s / F b s a) * G (s, a)))
          = E.indicator (fun _ => (1 : ℝ≥0∞)) (b, s) *
            ((ENNReal.ofReal (F b s a) * ENNReal.ofReal (pe a s * D b s / F b s a)) * G (s, a)) := by ring
        _ = _ := by rw [e1]; ring
    simp_rw [hpt]
    rw [lintegral_const_mul]
    exact (ENNReal.measurable_ofReal.comp (hpe.comp (measurable_id.prodMk measurable_const))).mul
      (hG.comp (measurable_const.prodMk measurable_id))
  have rhs : ∀ b s, ∫⁻ a, ENNReal.ofReal (F b s a) * (indE E (b, (s, a)) *
        ∫⁻ a', ENNReal.ofReal (pe a' s) * G (s, a') ∂μA) ∂μA
      = (E.indicator (fun _ => (1 : ℝ≥0∞)) (b, s) *
          ∫⁻ a', ENNReal.ofReal (pe a' s) * G (s, a') ∂μA) *
        ∫⁻ a, ENNReal.ofReal (F b s a) ∂μA := by
    intro b s
    simp only [indE]
    simp_rw [mul_comm (ENNReal.ofReal (F b s _))]
    rw [lintegral_const_mul]
    exact ENNReal.measurable_ofReal.comp
      (hF.comp (measurable_const.prodMk (measurable_const.prodMk measurable_id)))
  simp_rw [lhs, rhs]
  refine lintegral_congr_ae ?_
  filter_upwards [hbs] with b hb
  refine lintegral_congr_ae ?_
  filter_upwards [hb] with s hs
  rw [hs]
  ring


/-- `σ(X) ⊔ σ(Y) = σ((X, Y))`. -/
theorem sig_sup_sig {Ω β γ : Type*} [MeasurableSpace β] [MeasurableSpace γ]
    (X : Ω → β) (Y : Ω → γ) : sig X ⊔ sig Y = sig (fun ω => (X ω, Y ω)) := by
  apply le_antisymm
  · refine sup_le ?_ ?_
    · exact (measurable_fst.comp (comap_measurable (fun ω => (X ω, Y ω)))).comap_le
    · exact (measurable_snd.comp (comap_measurable (fun ω => (X ω, Y ω)))).comap_le
  · exact (((comap_measurable X).mono le_sup_left le_rfl).prodMk
      ((comap_measurable Y).mono le_sup_right le_rfl)).comap_le

/-- **The importance-ratio identity, as a conditional expectation.** Under the hypotheses of
`lintegral_ratio_eq`, for a measurable `G` with values in `[0, M]`, the conditional expectation of
`(pe·D/F)(H, S, A)·G(S, A)` given `σ(H, S)` is, almost surely, `Φ(S)` with
`Φ(s) = ∫ pe(a, s)·G(s, a) dμA(a)` -- a function of `S` alone. -/
theorem condExp_ratio_eq [SFinite ν] [SFinite μA] [IsProbabilityMeasure P]
    {H : Ω → β} {S : Ω → σ} {A : Ω → α} (hH : Measurable H) (hS : Measurable S)
    (hA : Measurable A)
    {F : β → σ → α → ℝ} (hF : Measurable (fun p : β × (σ × α) => F p.1 p.2.1 p.2.2))
    (hF0 : ∀ b s a, 0 ≤ F b s a)
    (hlaw : P.map (fun ω => (H ω, (S ω, A ω))) = (ρ.prod (ν.prod μA)).withDensity
      (fun p => ENNReal.ofReal (F p.1 p.2.1 p.2.2)))
    {D : β → σ → ℝ} (hDm : Measurable (fun p : β × σ => D p.1 p.2))
    (hD : ∀ b s, D b s = ∫ a, F b s a ∂μA)
    {pe : α → σ → ℝ} (hpe : Measurable (Function.uncurry pe)) {C : ℝ}
    (hov : ∀ b s a, 0 ≤ pe a s * D b s ∧ pe a s * D b s ≤ C * F b s a)
    {G : σ × α → ℝ} (hG : Measurable G) {M : ℝ} (hG0 : ∀ x, 0 ≤ G x) (hGM : ∀ x, G x ≤ M) :
    P[fun ω => pe (A ω) (S ω) * D (H ω) (S ω) / F (H ω) (S ω) (A ω) * G (S ω, A ω)
        | sig (fun ω => (H ω, S ω))]
      =ᵐ[P] fun ω => (∫⁻ a, ENNReal.ofReal (pe a (S ω)) * ENNReal.ofReal (G (S ω, a)) ∂μA).toReal := by
  have hHS : Measurable (fun ω => (H ω, S ω)) := hH.prodMk hS
  have hm : sig (fun ω => (H ω, S ω)) ≤ m₀ := hHS.comap_le
  have hY : Measurable (fun ω => (H ω, (S ω, A ω))) := hH.prodMk (hS.prodMk hA)
  -- the weight
  set W : Ω → ℝ := fun ω => pe (A ω) (S ω) * D (H ω) (S ω) / F (H ω) (S ω) (A ω) with hWdef
  have hW0 : ∀ ω, 0 ≤ W ω := fun ω =>
    div_nonneg (hov _ _ _).1 (hF0 _ _ _)
  have hWC : ∀ ω, W ω ≤ max C 0 := by
    intro ω
    rcases eq_or_lt_of_le (hF0 (H ω) (S ω) (A ω)) with h0 | hpos
    · simp only [hWdef, ← h0, div_zero]; exact le_max_right _ _
    · rw [hWdef]
      refine (div_le_iff₀ hpos).2 ((hov _ _ _).2.trans ?_)
      exact mul_le_mul_of_nonneg_right (le_max_left _ _) (hF0 _ _ _)
  have hpeω : Measurable (fun ω => pe (A ω) (S ω)) := hpe.comp (hA.prodMk hS)
  have hDω : Measurable (fun ω => D (H ω) (S ω)) := hDm.comp hHS
  have hFω : Measurable (fun ω => F (H ω) (S ω) (A ω)) := hF.comp hY
  have hWm : Measurable W := (hpeω.mul hDω).div hFω
  have hGω : Measurable (fun ω => G (S ω, A ω)) := hG.comp (hS.prodMk hA)
  set f : Ω → ℝ := fun ω => W ω * G (S ω, A ω) with hfdef
  have hfm : Measurable f := hWm.mul hGω
  have hf0 : ∀ ω, 0 ≤ f ω := fun ω => mul_nonneg (hW0 ω) (hG0 _)
  have hfb : ∀ ω, f ω ≤ max C 0 * max M 0 := fun ω =>
    mul_le_mul (hWC ω) ((hGM _).trans (le_max_left _ _)) (hG0 _) (le_max_right _ _)
  have hfi : Integrable f P :=
    Integrable.of_bound hfm.aestronglyMeasurable (max C 0 * max M 0)
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (hf0 ω)]; exact hfb ω)
  -- Φ
  set Φ : σ → ℝ≥0∞ := fun s => ∫⁻ a, ENNReal.ofReal (pe a s) * ENNReal.ofReal (G (s, a)) ∂μA
    with hΦdef
  have hΦm : Measurable Φ := by
    have : Measurable (fun q : σ × α => ENNReal.ofReal (pe q.2 q.1) * ENNReal.ofReal (G q)) :=
      (ENNReal.measurable_ofReal.comp (hpe.comp (measurable_snd.prodMk measurable_fst))).mul
        (ENNReal.measurable_ofReal.comp hG)
    exact this.lintegral_prod_right'
  have hΦS : Measurable (fun ω => Φ (S ω)) := hΦm.comp hS
  -- the identity on every set of `m`, in lintegral form
  have key : ∀ E : Set (β × σ), MeasurableSet E →
      ∫⁻ ω in (fun ω => (H ω, S ω)) ⁻¹' E, ENNReal.ofReal (f ω) ∂P
        = ∫⁻ ω in (fun ω => (H ω, S ω)) ⁻¹' E, Φ (S ω) ∂P := by
    intro E hE
    have hs : MeasurableSet ((fun ω => (H ω, S ω)) ⁻¹' E) := hHS hE
    have base := lintegral_ratio_eq (P := P) (ρ := ρ) hY hF hF0 hlaw hDm hD hpe hov
      (G := fun x => ENNReal.ofReal (G x)) (ENNReal.measurable_ofReal.comp hG) hE
    rw [← lintegral_indicator hs, ← lintegral_indicator hs]
    have e1 : ∀ ω, ((fun ω => (H ω, S ω)) ⁻¹' E).indicator (fun ω => ENNReal.ofReal (f ω)) ω
        = indE E (H ω, (S ω, A ω)) * (ENNReal.ofReal (pe (A ω) (S ω) * D (H ω) (S ω)
            / F (H ω) (S ω) (A ω)) * ENNReal.ofReal (G (S ω, A ω))) := by
      intro ω
      by_cases hω : (H ω, S ω) ∈ E
      · have : ω ∈ (fun ω => (H ω, S ω)) ⁻¹' E := hω
        simp only [Set.indicator_of_mem this, indE, Set.indicator_of_mem hω, one_mul, hfdef,
          hWdef]
        exact ENNReal.ofReal_mul (hW0 ω)
      · have : ω ∉ (fun ω => (H ω, S ω)) ⁻¹' E := hω
        simp only [Set.indicator_of_notMem this, indE, Set.indicator_of_notMem hω, zero_mul]
    have e2 : ∀ ω, ((fun ω => (H ω, S ω)) ⁻¹' E).indicator (fun ω => Φ (S ω)) ω
        = indE E (H ω, (S ω, A ω)) * Φ (S ω) := by
      intro ω
      by_cases hω : (H ω, S ω) ∈ E
      · have : ω ∈ (fun ω => (H ω, S ω)) ⁻¹' E := hω
        simp only [Set.indicator_of_mem this, indE, Set.indicator_of_mem hω, one_mul]
      · have : ω ∉ (fun ω => (H ω, S ω)) ⁻¹' E := hω
        simp only [Set.indicator_of_notMem this, indE, Set.indicator_of_notMem hω, zero_mul]
    simp_rw [e1, e2]
    exact base
  -- Φ(S) is finite almost surely
  have hfin : ∫⁻ ω, Φ (S ω) ∂P ≠ ∞ := by
    have h := key Set.univ MeasurableSet.univ
    simp only [Set.preimage_univ, Measure.restrict_univ] at h
    rw [← h]
    refine ne_top_of_le_ne_top (ENNReal.ofReal_ne_top (r := max C 0 * max M 0)) ?_
    calc ∫⁻ ω, ENNReal.ofReal (f ω) ∂P ≤ ∫⁻ _ω, ENNReal.ofReal (max C 0 * max M 0) ∂P :=
          lintegral_mono fun ω => ENNReal.ofReal_le_ofReal (hfb ω)
      _ = ENNReal.ofReal (max C 0 * max M 0) := by rw [lintegral_const, measure_univ, mul_one]
  have hlt : ∀ᵐ ω ∂P, Φ (S ω) < ∞ := ae_lt_top hΦS hfin
  have hgi : Integrable (fun ω => (Φ (S ω)).toReal) P :=
    integrable_toReal_of_lintegral_ne_top hΦS.aemeasurable hfin
  -- the candidate is `m`-measurable
  have hgm : StronglyMeasurable[sig (fun ω => (H ω, S ω))] (fun ω => (Φ (S ω)).toReal) := by
    have hSm : Measurable[sig (fun ω => (H ω, S ω))] S :=
      measurable_snd.comp (comap_measurable (fun ω => (H ω, S ω)))
    exact ((ENNReal.measurable_toReal.comp hΦm).comp hSm).stronglyMeasurable
  refine (ae_eq_condExp_of_forall_setIntegral_eq hm hfi (fun s _ _ => hgi.integrableOn)
    ?_ hgm.aestronglyMeasurable).symm
  intro s hs _
  obtain ⟨E, hE, rfl⟩ := hs
  rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun ω => ENNReal.toReal_nonneg)
      hgi.aestronglyMeasurable.restrict,
    integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun ω => hf0 ω)
      hfi.aestronglyMeasurable.restrict, key E hE]
  congr 1
  refine lintegral_congr_ae ?_
  filter_upwards [ae_restrict_of_ae hlt] with ω hω
  exact ENNReal.ofReal_toReal hω.ne

#print axioms lintegral_ratio_eq
#print axioms condExp_ratio_eq
#print axioms sig_sup_sig

end AutoEIF.MarkovTangent.ImportanceRatio

/-! # The Markov bridge: projecting the compiled three-stage representer onto `T_M2` (H = 3)

AutoEIF derives, for Kallus and Uehara's three-stage policy value, the compiled derivative
`dψ = ⟪hRepr, ·⟫`, `hRepr = λ₂(R − q2) + λ₁(v2 − q1) + η₀(v1 − q0) + v0`, with the
full-history density ratios `η₀ = W0`, `η₁ = W1`, `η₂ = W2` and the full-history atoms bound
exactly as in `NMDP3Law`. For the Markov model M2 (JMLR p. 3) it then PROJECTS onto
`T_M2` (p. 44) by replacing each cumulative ratio `λ_t` (`t = 1, 2`) with
`μ_t = E[λ_t | s_t, a_t]` (Table 4, p. 36), here the Mathlib conditional expectations
`P[λ_t | σ(S_t) ⊔ σ(A_t)]` (`mu1`, `mu2`). The projected function `cand3Raw` is Theorem 3's
(p. 10, Eq. (3)) at `T = 2`.

The hypotheses (`MDP3DensityLaw`) are `NMDP3Law` at the natural filtration PLUS the
non-vacuous M2 clauses at `T = 2` (policy at stages 1 and 2, the stage-2 transition, the
emission), each stated in conditional-expectation form on the events of the new variable --
nothing else. The step specific to three stages is `v2_markov`: the compiled stage-2 value
`E[η₂ R | H_s2]` is almost surely a function of `s₂` -- the full-history reward regression is
the Markov one (emission clause), and the compiled ratio acts on functions of `(s₂, a₂)` as the
evaluation policy does (`ImportanceRatio.condExp_ratio_eq`, from the density bindings and
Assumption 1 alone; s-finite reference measures). -/

namespace AutoEIF.MarkovTangent.MDP3Value

open AsymptoticStatistics.Core.QMDPath

section F03Bridge

/-- The state σ-algebras of the generic engine at `T = 2` (`s₃ := r₂`). -/
@[reducible] def σS3 {Ω σ : Type*} [MeasurableSpace σ] (S0 S1 S2 : Ω → σ) (R : Ω → ℝ) :
    ℕ → MeasurableSpace Ω
  | 0 => sig S0
  | 1 => sig S1
  | 2 => sig S2
  | _ => sig R

/-- The action σ-algebras of the generic engine at `T = 2`. -/
@[reducible] def σA3 {Ω α : Type*} [MeasurableSpace α] (A0 A1 A2 : Ω → α) :
    ℕ → MeasurableSpace Ω
  | 0 => sig A0
  | 1 => sig A1
  | _ => sig A2

/-- **`T_M2` at H = 3** (seven blocks: `B(s₀)`, `B(a_t | s_t)`, `B(s_{t+1} | s_t, a_t)` for
`t = 0, 1, 2`, the last the emission block of `r₂`), generated from the M2 factorisation. -/
noncomputable def TM3 {Ω σ α : Type*} {m₀ : MeasurableSpace Ω} [MeasurableSpace σ]
    [MeasurableSpace α] (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (S0 : Ω → σ)
    (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (S2 : Ω → σ) (A2 : Ω → α) (R : Ω → ℝ) :
    Submodule ℝ ↥(L2ZeroMean P) :=
  tangentM2 P 2 (σS3 S0 S1 S2 R) (σA3 A0 A1 A2)

/-- **The three-stage Markov law: `NMDP3Law` at the natural filtration with the fixed Markov evaluation
policy, plus Kallus and Uehara's M2 clauses (JMLR 2020, p. 3).** M2 is the model where
"transitions and emissions depend only on the recent state and action and the time index t,
P_{st}(st | H_{at−1}) = P_{st}(st | st−1, at−1) and P_{rt}(rt | H_{at}) = P_{rt}(rt | st, at),
and where we restrict to policies that depend only on the recent state, πt(at | H_{st}) =
πt(at | st)". At `T = 2` (observation `(s₀, a₀, s₁, a₁, s₂, a₂, r₂)`, `r₀ = r₁ ≡ 0`) the stage-0
policy clause and the stage-1 transition clause are VACUOUS (`H_{s₀} = s₀`, `H_{a₀} = (s₀, a₀)`)
and the emissions of `r₀, r₁ ≡ 0` are degenerate; the remaining clauses are fields. No field
mentions a candidate, an influence function, efficiency, or a tangent space. -/
structure MDP3DensityLaw {Ω : Type*} {m₀ : MeasurableSpace Ω} (P : Measure[m₀] Ω)
    {σ : Type*} [MeasurableSpace σ] (ν : Measure σ) {α : Type*} [MeasurableSpace α]
    (μA : Measure α)
    (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (S2 : Ω → σ) (A2 : Ω → α)
    (R : Ω → ℝ)
    (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ)
    (f01234 : σ → α → σ → α → σ → ℝ) (f012345 : σ → α → σ → α → σ → α → ℝ)
    (pe : α → σ → ℝ)
    (q2 : σ → α → σ → α → σ → α → ℝ) (g2 : σ → α → σ → α → σ → ℝ)
    (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ) (q0 : σ → α → ℝ) (g0 : σ → ℝ) :
    Prop where
  /-- **The M1 hypotheses** (`NMDP3Law`: the densities of one law, Kallus and Uehara's
  Assumption 1 η-clause in density form and Assumption 2 (JMLR p. 5), the bindings of the
  derivation's atoms), at the natural filtration `σ(S0) ⊆ σ(S0, A0) ⊆ … ⊆ σ(H_a2)`. -/
  base : AutoEIF.NMDP3Value.NMDP3Law (sig S0) (sig S0 ⊔ sig A0) (sig S0 ⊔ sig A0 ⊔ sig S1) (sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1) (sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2) (sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2 ⊔ sig A2)
    P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0
  /-- Measurability: the terminal reward is a random variable. -/
  R_measurable : Measurable R
  /-- **M2, policies** (p. 3), `t = 1`: `π₁(a₁ | H_{s₁}) = π₁(a₁ | s₁)` -- for every event `E`
  of the action, `P(A1 ∈ E | S0, A0, S1) = P(A1 ∈ E | S1)` almost surely. -/
  policy_markov1 : ∀ E : Set α, MeasurableSet E →
    P[ind (A1 ⁻¹' E) | sig S0 ⊔ sig A0 ⊔ sig S1] =ᵐ[P] P[ind (A1 ⁻¹' E) | sig S1]
  /-- **M2, policies** (p. 3), `t = 2`: `π₂(a₂ | H_{s₂}) = π₂(a₂ | s₂)` (events). -/
  policy_markov2 : ∀ E : Set α, MeasurableSet E →
    P[ind (A2 ⁻¹' E) | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2] =ᵐ[P] P[ind (A2 ⁻¹' E) | sig S2]
  /-- **M2, transitions** (p. 3), `t = 2`: `P(s₂ | H_{a₁}) = P(s₂ | s₁, a₁)` (events). -/
  transition_markov2 : ∀ E : Set σ, MeasurableSet E →
    P[ind (S2 ⁻¹' E) | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1] =ᵐ[P] P[ind (S2 ⁻¹' E) | sig S1 ⊔ sig A1]
  /-- **M2, emissions** (p. 3): `P_{r₂}(r₂ | H_{a₂}) = P_{r₂}(r₂ | s₂, a₂)` (events). -/
  emission_markov : ∀ E : Set ℝ, MeasurableSet E →
    P[ind (R ⁻¹' E) | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2 ⊔ sig A2] =ᵐ[P] P[ind (R ⁻¹' E) | sig S2 ⊔ sig A2]

section Defs

variable {Ω σ α : Type*} {m₀ : MeasurableSpace Ω}

/-- **The cumulative ratio** `λ₁ = η₀ η₁` (JMLR p. 4), with the compiled full-history ratios. -/
noncomputable def lam1 (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ)
    (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α)
    (S1 : Ω → σ) (A1 : Ω → α) : Ω → ℝ :=
  fun ω => AutoEIF.NMDP3Value.W0 pe f0 f01 S0 A0 ω * AutoEIF.NMDP3Value.W1 pe f012 f0123 S0 A0 S1 A1 ω

/-- **The cumulative ratio** `λ₂ = η₀ η₁ η₂`. -/
noncomputable def lam2 (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ)
    (f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ) (f01234 : σ → α → σ → α → σ → ℝ)
    (f012345 : σ → α → σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ)
    (A1 : Ω → α) (S2 : Ω → σ) (A2 : Ω → α) : Ω → ℝ :=
  fun ω => AutoEIF.NMDP3Value.W0 pe f0 f01 S0 A0 ω * AutoEIF.NMDP3Value.W1 pe f012 f0123 S0 A0 S1 A1 ω * AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω

/-- **The marginal ratio** `μ₁ = E[λ₁ | s₁, a₁]` (JMLR Table 4, p. 36). -/
noncomputable def mu1 [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) :
    Ω → ℝ :=
  P[lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 | sig S1 ⊔ sig A1]

/-- **The marginal ratio** `μ₂ = E[λ₂ | s₂, a₂]` (JMLR Table 4, p. 36). -/
noncomputable def mu2 [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (f01234 : σ → α → σ → α → σ → ℝ)
    (f012345 : σ → α → σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ)
    (A1 : Ω → α) (S2 : Ω → σ) (A2 : Ω → α) : Ω → ℝ :=
  P[lam2 pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 | sig S2 ⊔ sig A2]

/-- **`μ₁` written generically IS `mu1`** (ratio product in any arrangement equal to `λ₁`,
`σ(A1, S1)` as the pullback along the pair map); a rewriting lemma for the generated binding
proofs. No hypothesis on the law. -/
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

/-- **`μ₂` written generically IS `mu2`** (`σ(A2, S2)` as the pullback along the pair map). -/
theorem mu2_of_pair_AS [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (f01234 : σ → α → σ → α → σ → ℝ)
    (f012345 : σ → α → σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ)
    (A1 : Ω → α) (S2 : Ω → σ) (A2 : Ω → α)
    {g : Ω → ℝ} (hg : g = lam2 pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2) :
    P[g | MeasurableSpace.comap (fun ω => (A2 ω, S2 ω)) inferInstance]
      = mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 := by
  unfold mu2
  rw [hg, sig_pair_swap]

/-- The same with the pair written `(S2, A2)`. -/
theorem mu2_of_pair_SA [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (f01234 : σ → α → σ → α → σ → ℝ)
    (f012345 : σ → α → σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ)
    (A1 : Ω → α) (S2 : Ω → σ) (A2 : Ω → α)
    {g : Ω → ℝ} (hg : g = lam2 pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2) :
    P[g | MeasurableSpace.comap (fun ω => (S2 ω, A2 ω)) inferInstance]
      = mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 := by
  unfold mu2
  rw [hg, sig_pair]

/-- **The projected candidate** (JMLR Theorem 3, Eq. (3), p. 10, at `T = 2`), over the compiled
full-history nuisances: `μ₂(R − q2) + μ₁(v2 − q1) + η₀(v1 − q0) + v0 − θ`. -/
noncomputable def cand3Raw [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (pe : α → σ → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (f01234 : σ → α → σ → α → σ → ℝ)
    (f012345 : σ → α → σ → α → σ → α → ℝ) (q2 : σ → α → σ → α → σ → α → ℝ)
    (g2 : σ → α → σ → α → σ → ℝ) (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ)
    (q0 : σ → α → ℝ) (g0 : σ → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α)
    (S2 : Ω → σ) (A2 : Ω → α) (R : Ω → ℝ) (θ : ℝ) : Ω → ℝ :=
  fun ω => mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω * (R ω - q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω))
    + mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω * (AutoEIF.NMDP3Value.v2 f01234 g2 S0 A0 S1 A1 S2 ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))
    + AutoEIF.NMDP3Value.W0 pe f0 f01 S0 A0 ω * (AutoEIF.NMDP3Value.v1 f012 g1 S0 A0 S1 ω - q0 (S0 ω) (A0 ω))
    + AutoEIF.NMDP3Value.v0 f0 g0 S0 ω - θ

/-- The Markov reward residual `ε₂ = R − E[R | s₂, a₂]` (emission block `B(r₂ | s₂, a₂)`). -/
noncomputable def eps2M [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (S2 : Ω → σ) (A2 : Ω → α) (R : Ω → ℝ) : Ω → ℝ :=
  fun ω => R ω - (P[R | sig S2 ⊔ sig A2]) ω

/-- The Markov version of the stage-2 value, `E[v2 | s₂]`. -/
noncomputable def v2M [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (f01234 : σ → α → σ → α → σ → ℝ) (g2 : σ → α → σ → α → σ → ℝ) (S0 : Ω → σ)
    (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (S2 : Ω → σ) : Ω → ℝ :=
  P[AutoEIF.NMDP3Value.v2 f01234 g2 S0 A0 S1 A1 S2 | sig S2]

/-- The Markov stage-1 residual `ε₁ = v2M − E[v2M | s₁, a₁]` (block `B(s₂ | s₁, a₁)`). -/
noncomputable def eps1M [MeasurableSpace σ] [MeasurableSpace α] (P : Measure[m₀] Ω)
    (f01234 : σ → α → σ → α → σ → ℝ) (g2 : σ → α → σ → α → σ → ℝ) (S0 : Ω → σ)
    (A0 : Ω → α) (S1 : Ω → σ) (A1 : Ω → α) (S2 : Ω → σ) : Ω → ℝ :=
  fun ω => v2M P f01234 g2 S0 A0 S1 A1 S2 ω - (P[v2M P f01234 g2 S0 A0 S1 A1 S2 | sig S1 ⊔ sig A1]) ω

end Defs

section Helpers

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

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

namespace MDP3DensityLaw

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  {σ : Type*} [MeasurableSpace σ] {ν : Measure σ} {α : Type*} [MeasurableSpace α]
  {μA : Measure α}
  {S0 : Ω → σ} {A0 : Ω → α} {S1 : Ω → σ} {A1 : Ω → α} {S2 : Ω → σ} {A2 : Ω → α}
  {R : Ω → ℝ}
  {f0 : σ → ℝ} {f01 : σ → α → ℝ} {f012 : σ → α → σ → ℝ} {f0123 : σ → α → σ → α → ℝ}
  {f01234 : σ → α → σ → α → σ → ℝ} {f012345 : σ → α → σ → α → σ → α → ℝ}
  {pe : α → σ → ℝ}
  {q2 : σ → α → σ → α → σ → α → ℝ} {g2 : σ → α → σ → α → σ → ℝ}
  {q1 : σ → α → σ → α → ℝ} {g1 : σ → α → σ → ℝ} {q0 : σ → α → ℝ} {g0 : σ → ℝ}

/-! ### The Markov structure -/

/-- **1. The M2 clauses make the law a `MarkovMDP` at `T = 2`** (`s₃ := r₂`). -/
theorem toMarkovMDP (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : MarkovMDP P 2 (σS3 S0 S1 S2 R) (σA3 A0 A1 A2) := by
  refine
    { S_le := fun t => ?_
      A_le := fun t => ?_
      policy := fun t ht => ?_
      transition := fun t ht => ?_ }
  · rcases t with _ | _ | _ | t
    · exact sig_le h.base.S0_meas₀
    · exact sig_le h.base.S1_meas₀
    · exact sig_le h.base.S2_meas₀
    · exact sig_le h.R_measurable
  · rcases t with _ | _ | t
    · exact sig_le h.base.A0_meas₀
    · exact sig_le h.base.A1_meas₀
    · exact sig_le h.base.A2_meas₀
  · rcases t with _ | _ | _ | t
    · exact markovClause_of_eq rfl
    · exact markovClause_of_preimage A1 h.policy_markov1
    · exact markovClause_of_preimage A2 h.policy_markov2
    · omega
  · rcases t with _ | _ | _ | t
    · exact markovClause_of_eq rfl
    · exact markovClause_of_preimage S2 h.transition_markov2
    · exact markovClause_of_preimage R h.emission_markov
    · omega

theorem sigSA1_le (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sig S1 ⊔ sig A1 ≤ m₀ :=
  sup_le (sig_le h.base.S1_meas₀) (sig_le h.base.A1_meas₀)

theorem sigSA2_le (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sig S2 ⊔ sig A2 ≤ m₀ :=
  sup_le (sig_le h.base.S2_meas₀) (sig_le h.base.A2_meas₀)

theorem sigS2_le (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sig S2 ≤ m₀ := sig_le h.base.S2_meas₀

theorem SA1_le_H1 (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sig S1 ⊔ sig A1 ≤ sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 := by
  have _h := h
  exact sup_le ((le_sup_right : sig S1 ≤ sig S0 ⊔ sig A0 ⊔ sig S1).trans le_sup_left) le_sup_right

theorem SA2_le_H2 (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sig S2 ⊔ sig A2 ≤ sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2 ⊔ sig A2 := by
  have _h := h
  exact sup_le ((le_sup_right : sig S2 ≤ sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2).trans le_sup_left) le_sup_right

theorem S2_le_S2H (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : sig S2 ≤ sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2 := by
  have _h := h
  exact le_sup_right

/-! ### The weights `λ_t` and the marginal ratios `μ_t` -/

theorem lam1_sm (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    StronglyMeasurable[sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1] (lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1) :=
  h.base.lam1_sm

theorem lam2_sm (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    StronglyMeasurable[sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2 ⊔ sig A2] (lam2 pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2) :=
  h.base.lam2_sm

theorem lam_bounds (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : ∃ C : ℝ, 0 ≤ C
    ∧ (∀ ω, 0 ≤ lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 ω
        ∧ lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 ω ≤ C ^ 2)
    ∧ (∀ ω, 0 ≤ lam2 pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω
        ∧ lam2 pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω ≤ C ^ 3) := by
  obtain ⟨C, hC, -, e1, e2⟩ := h.base.lam12_bounds
  exact ⟨C, hC, e1, e2⟩

theorem mu1_sm (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    StronglyMeasurable[sig S1 ⊔ sig A1] (mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1) := by
  have _h := h
  unfold mu1
  exact stronglyMeasurable_condExp

theorem mu2_sm (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    StronglyMeasurable[sig S2 ⊔ sig A2] (mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2) := by
  have _h := h
  unfold mu2
  exact stronglyMeasurable_condExp

/-- **2. Assumption 1's μ-clause at `t = 1, 2`, DERIVED** (JMLR p. 5: "0 ≤ μ_t ≤ C′"):
`0 ≤ μ₁ ≤ C²` and `0 ≤ μ₂ ≤ C³` almost surely (and `μ₀ = η₀ ≤ C`, `NMDP3Law.lam_bounds`). -/
theorem mu_clause [IsProbabilityMeasure P] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    ∃ C : ℝ, (∀ᵐ ω ∂P, 0 ≤ mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω ∧ mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω ≤ C ^ 2)
      ∧ (∀ᵐ ω ∂P, 0 ≤ mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω ∧ mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω ≤ C ^ 3) := by
  obtain ⟨C, -, e1, e2⟩ := h.lam_bounds
  exact ⟨C, AutoEIF.NMDP3Value.condExp_mem_Icc h.sigSA1_le
      ((h.lam1_sm.mono h.base.sH1_le_m).aestronglyMeasurable) e1,
    AutoEIF.NMDP3Value.condExp_mem_Icc h.sigSA2_le
      ((h.lam2_sm.mono h.base.sH2_le).aestronglyMeasurable) e2⟩

theorem mu1_abs [IsProbabilityMeasure P] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    ∃ c : ℝ, ∀ᵐ ω ∂P, |mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω| ≤ c := by
  obtain ⟨C, hC, -⟩ := h.mu_clause
  exact ⟨C ^ 2, hC.mono fun ω hω => by rw [abs_of_nonneg hω.1]; exact hω.2⟩

theorem mu2_abs [IsProbabilityMeasure P] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    ∃ c : ℝ, ∀ᵐ ω ∂P, |mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω| ≤ c := by
  obtain ⟨C, -, hC⟩ := h.mu_clause
  exact ⟨C ^ 3, hC.mono fun ω hω => by rw [abs_of_nonneg hω.1]; exact hω.2⟩

/-! ### The stage-2 residual: the compiled regression is the Markov one -/

/-- **3. The full-history reward regression is the Markov one**: `q2(H_{a₂}) = E[R | H_{a₂}]`
equals `E[R | s₂, a₂]` almost surely -- the emission clause. -/
theorem q2_markov [IsProbabilityMeasure P] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    (fun ω => q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)) =ᵐ[P] P[R | sig S2 ⊔ sig A2] := by
  have hR : StronglyMeasurable[(sig S2 ⊔ sig A2) ⊔ sig R] R :=
    (measurable_sig R).stronglyMeasurable.mono le_sup_right
  exact h.base.nuis_q2.symm.trans (condExp_eq_of_markov h.SA2_le_H2 h.base.sH2_le
    (sig_le h.R_measurable) (markovClause_of_preimage R h.emission_markov) hR
    (h.base.R_L2.integrable (by norm_num)))

/-- `q2_markov` against a candidate's generic rendering of `σ(A2, S2)`: `E[R | (A2, S2)]`
(pullback along the pair map) is the compiled `q2(H_{a₂})` almost surely. -/
theorem q2_markov_pair_AS [IsProbabilityMeasure P] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    P[R | MeasurableSpace.comap (fun ω => (A2 ω, S2 ω)) inferInstance]
      =ᵐ[P] fun ω => q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω) := by
  rw [sig_pair_swap]
  exact h.q2_markov.symm

/-- The same with the pair written `(S2, A2)`. -/
theorem q2_markov_pair_SA [IsProbabilityMeasure P] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    P[R | MeasurableSpace.comap (fun ω => (S2 ω, A2 ω)) inferInstance]
      =ᵐ[P] fun ω => q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω) := by
  rw [sig_pair]
  exact h.q2_markov.symm
theorem eps2_blk [IsProbabilityMeasure P] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    IsBlk P (sig S2 ⊔ sig A2) (sig R) (eps2M P S2 A2 R) :=
  isBlk_sub_condExp (V := sig R) h.sigSA2_le
    ((measurable_sig R).stronglyMeasurable.mono le_sup_right) h.base.R_L2
    stronglyMeasurable_condExp Filter.EventuallyEq.rfl

theorem resid2_eq [IsProbabilityMeasure P] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    (fun ω => R ω - q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)) =ᵐ[P] eps2M P S2 A2 R := by
  filter_upwards [h.q2_markov] with ω hω
  show R ω - q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω) = R ω - (P[R | sig S2 ⊔ sig A2]) ω
  rw [hω]

/-! ### The stage-1 residual: the compiled stage-2 value is Markov (THE step specific to H = 3) -/

/-- **4. The compiled stage-2 value is a function of `s₂` almost surely**:
`v2 = E[η₂ R | H_{s₂}] = E[v2 | s₂]` a.s. Proof: `E[R | H_{a₂}] = E[R | s₂, a₂]` (emission
clause), which factors as `G(s₂, a₂)` with `G` measurable and valued in `[0, R_max]` (Doob--Dynkin;
Assumption 2); pulling the `H_{a₂}`-measurable ratio out, `v2 = E[η₂·G(S2, A2) | H_{s₂}]`; and
the compiled ratio acts on functions of `(s₂, a₂)` as the evaluation policy does,
`E[η₂·G(S2, A2) | H_{s₂}] = ∫ pe(a, S2)·G(S2, a) dμA(a)` (`ImportanceRatio.condExp_ratio_eq`:
the density bindings `law012345`, `marg01234` and Assumption 1's η-clause, Tonelli over the
s-finite reference measures) -- a function of `s₂`. No density-form policy clause is used. -/
theorem v2_markov [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    AutoEIF.NMDP3Value.v2 f01234 g2 S0 A0 S1 A1 S2 =ᵐ[P] v2M P f01234 g2 S0 A0 S1 A1 S2 := by
  obtain ⟨C, -, -, -, e2⟩ := h.base.lam_bounds
  obtain ⟨Rmax, hR⟩ := h.base.R_bdd
  have hRi : Integrable R P := h.base.R_L2.integrable (by norm_num)
  -- the Markov reward regression factors through `(S2, A2)` and lies in `[0, Rmax]`
  have hq2m : Measurable[sig (fun ω => (S2 ω, A2 ω))] (P[R | sig S2 ⊔ sig A2]) :=
    (stronglyMeasurable_condExp (m := sig S2 ⊔ sig A2) (μ := P) (f := R)).measurable.mono
      (le_of_eq (ImportanceRatio.sig_sup_sig S2 A2)) le_rfl
  obtain ⟨g0, hg0m, hg0⟩ := hq2m.exists_eq_measurable_comp
  have h0 : 0 ≤ᵐ[P] P[R | sig S2 ⊔ sig A2] := condExp_nonneg (hR.mono fun ω hω => hω.1)
  have h1 : P[R | sig S2 ⊔ sig A2] ≤ᵐ[P] fun _ => Rmax := by
    have hm := condExp_mono (m := sig S2 ⊔ sig A2) hRi (integrable_const Rmax)
      (hR.mono fun ω hω => hω.2)
    rwa [condExp_const h.sigSA2_le Rmax] at hm
  have hGm : Measurable (fun x : σ × α => max 0 (min Rmax (g0 x))) :=
    measurable_const.max (measurable_const.min hg0m)
  have hq2G : P[R | sig S2 ⊔ sig A2] =ᵐ[P] fun ω => max 0 (min Rmax (g0 (S2 ω, A2 ω))) := by
    filter_upwards [h0, h1] with ω ha hb
    have e : (P[R | sig S2 ⊔ sig A2]) ω = g0 (S2 ω, A2 ω) := congrFun hg0 ω
    have ha' : (0 : ℝ) ≤ (P[R | sig S2 ⊔ sig A2]) ω := ha
    rw [← e, min_eq_right hb, max_eq_right ha']
  -- the compiled stage-2 ratio: `H_{a₂}`-measurable and bounded
  have hWm : StronglyMeasurable[sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2 ⊔ sig A2]
      (AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2) := h.base.W2_sm
  have hWb : ∀ᵐ ω ∂P, |AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω| ≤ C :=
    Filter.Eventually.of_forall fun ω => AutoEIF.NMDP3Value.abs_le_of_mem (e2 ω)
  have hWR : MemLp (fun ω => AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω) 2 P :=
    memLp2_mul_of_bounded (hWm.mono h.base.sH2_le).aestronglyMeasurable hWb h.base.R_L2
  -- `v2 = E[η₂·G(S2, A2) | H_{s₂}]`
  have s2 : P[fun ω => AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω
        | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2]
      =ᵐ[P] P[fun ω => AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω
          * max 0 (min Rmax (g0 (S2 ω, A2 ω))) | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2] := by
    have t1 := (condExp_condExp_of_le (μ := P)
      (f := fun ω => AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω)
      h.base.sS2_le h.base.sH2_le).symm
    have p1 : P[fun ω => AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω
          | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2 ⊔ sig A2]
        =ᵐ[P] fun ω => AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω
          * (P[R | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2 ⊔ sig A2]) ω :=
      condExp_mul_of_stronglyMeasurable_left hWm (hWR.integrable (by norm_num)) hRi
    have p2 : P[R | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2 ⊔ sig A2]
        =ᵐ[P] fun ω => max 0 (min Rmax (g0 (S2 ω, A2 ω))) :=
      (h.base.nuis_q2.trans h.q2_markov).trans hq2G
    have t2 : P[fun ω => AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω
          | sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2 ⊔ sig A2]
        =ᵐ[P] fun ω => AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω
          * max 0 (min Rmax (g0 (S2 ω, A2 ω))) := by
      filter_upwards [p1, p2] with ω u1 u2
      rw [u1, u2]
    exact t1.trans (condExp_congr_ae t2)
  -- the importance-ratio identity: a function of `S2`
  have hsig : sig S0 ⊔ sig A0 ⊔ sig S1 ⊔ sig A1 ⊔ sig S2
      = sig (fun ω => (((S0 ω, A0 ω), (S1 ω, A1 ω)), S2 ω)) := by
    rw [← ImportanceRatio.sig_sup_sig, ← ImportanceRatio.sig_sup_sig,
      ← ImportanceRatio.sig_sup_sig, ← ImportanceRatio.sig_sup_sig]
    simp only [sup_assoc]
  obtain ⟨C', -, -, hov⟩ := h.base.ovl
  have s3 := ImportanceRatio.condExp_ratio_eq (P := P)
    (H := fun ω => ((S0 ω, A0 ω), (S1 ω, A1 ω))) (S := S2) (A := A2)
    ((h.base.S0_meas₀.prodMk h.base.A0_meas₀).prodMk (h.base.S1_meas₀.prodMk h.base.A1_meas₀))
    h.base.S2_meas₀ h.base.A2_meas₀
    (F := fun b s a => f012345 b.1.1 b.1.2 b.2.1 b.2.2 s a) h.base.f012345_meas
    (fun b s a => h.base.f012345_nonneg _ _ _ _ _ _) h.base.law012345
    (D := fun b s => f01234 b.1.1 b.1.2 b.2.1 b.2.2 s) h.base.f01234_meas
    (fun b s => h.base.marg01234 _ _ _ _ _) h.base.pe_meas
    (fun b s a => hov b.1.1 b.1.2 b.2.1 b.2.2 s a)
    hGm (M := max 0 Rmax) (fun x => le_max_left _ _)
    (fun x => max_le_max le_rfl (min_le_left _ _))
  rw [← hsig] at s3
  set Φ : Ω → ℝ := fun ω =>
    (∫⁻ a, ENNReal.ofReal (pe a (S2 ω)) * ENNReal.ofReal (max 0 (min Rmax (g0 (S2 ω, a)))) ∂μA).toReal
    with hΦdef
  have hv : AutoEIF.NMDP3Value.v2 f01234 g2 S0 A0 S1 A1 S2 =ᵐ[P] Φ :=
    h.base.nuis_v2.symm.trans (s2.trans s3)
  have hΦsm : StronglyMeasurable[sig S2] Φ := by
    have hq : Measurable (fun q : σ × α => ENNReal.ofReal (pe q.2 q.1)
        * ENNReal.ofReal (max 0 (min Rmax (g0 q)))) :=
      (ENNReal.measurable_ofReal.comp (h.base.pe_meas.comp (measurable_snd.prodMk measurable_fst))).mul
        (ENNReal.measurable_ofReal.comp hGm)
    exact ((ENNReal.measurable_toReal.comp hq.lintegral_prod_right').comp
      (measurable_sig S2)).stronglyMeasurable
  have hΦi : Integrable Φ P :=
    (h.base.v2_memLp.integrable (by norm_num)).congr hv
  have hself : P[Φ | sig S2] = Φ := condExp_of_stronglyMeasurable h.sigS2_le hΦsm hΦi
  have hM : v2M P f01234 g2 S0 A0 S1 A1 S2 =ᵐ[P] Φ := by
    unfold v2M
    rw [← hself]
    exact condExp_congr_ae hv
  exact hv.trans hM.symm

theorem v2M_sm (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : StronglyMeasurable[sig S2] (v2M P f01234 g2 S0 A0 S1 A1 S2) := by
  have _h := h
  unfold v2M
  exact stronglyMeasurable_condExp

theorem v2M_memLp [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : MemLp (v2M P f01234 g2 S0 A0 S1 A1 S2) 2 P := by
  unfold v2M
  exact h.base.v2_memLp.condExp

/-- **5. The full-history stage-1 regression is the Markov one**: `q1(H_{a₁}) = E[v2 | H_{a₁}]`
equals `E[v2M | s₁, a₁]` almost surely (`v2_markov` and the stage-1 transition clause). -/
theorem q1_markov [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    (fun ω => q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) =ᵐ[P] P[v2M P f01234 g2 S0 A0 S1 A1 S2 | sig S1 ⊔ sig A1] := by
  have hu : StronglyMeasurable[(sig S1 ⊔ sig A1) ⊔ sig S2] (v2M P f01234 g2 S0 A0 S1 A1 S2) :=
    h.v2M_sm.mono le_sup_right
  exact (h.base.nuis_q1.symm.trans (condExp_congr_ae h.v2_markov)).trans
    (condExp_eq_of_markov h.SA1_le_H1 h.base.sH1_le_m (sig_le h.base.S2_meas₀)
      (markovClause_of_preimage S2 h.transition_markov2) hu
      (h.v2M_memLp.integrable (by norm_num)))

theorem eps1_blk [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    IsBlk P (sig S1 ⊔ sig A1) (sig S2) (eps1M P f01234 g2 S0 A0 S1 A1 S2) :=
  isBlk_sub_condExp (V := sig S2) h.sigSA1_le (h.v2M_sm.mono le_sup_right) h.v2M_memLp
    stronglyMeasurable_condExp Filter.EventuallyEq.rfl

theorem resid1_eq [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    (fun ω => AutoEIF.NMDP3Value.v2 f01234 g2 S0 A0 S1 A1 S2 ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω)) =ᵐ[P] eps1M P f01234 g2 S0 A0 S1 A1 S2 := by
  filter_upwards [h.v2_markov, h.q1_markov] with ω e1 e2
  show AutoEIF.NMDP3Value.v2 f01234 g2 S0 A0 S1 A1 S2 ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω) = v2M P f01234 g2 S0 A0 S1 A1 S2 ω - (P[v2M P f01234 g2 S0 A0 S1 A1 S2 | sig S1 ⊔ sig A1]) ω
  rw [e1, e2]

/-! ### The four blocks of the projected candidate -/

/-- `v0 − θ` (with `v0 = E[η₀ η₁ η₂ R | S0]` in its conditional-expectation version) is in the
initial-state block `B(s₀)`. -/
theorem v0_blk [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    IsBlk P ⊥ (sig S0) (fun ω =>
      (P[fun ω => AutoEIF.NMDP3Value.W0 pe f0 f01 S0 A0 ω * AutoEIF.NMDP3Value.W1 pe f012 f0123 S0 A0 S1 A1 ω * AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sig S0]) ω - AutoEIF.NMDP3Value.target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R) where
  meas := by
    have h1 : StronglyMeasurable[(⊥ : MeasurableSpace Ω) ⊔ sig S0]
        (P[fun ω => AutoEIF.NMDP3Value.W0 pe f0 f01 S0 A0 ω * AutoEIF.NMDP3Value.W1 pe f012 f0123 S0 A0 S1 A1 ω * AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sig S0]) :=
      stronglyMeasurable_condExp.mono le_sup_right
    exact h1.sub stronglyMeasurable_const
  memLp := (h.base.lam2R_memLp.condExp (m := sig S0)).sub (memLp_const _)
  centred := by
    rw [condExp_bot]
    refine Filter.Eventually.of_forall fun ω => ?_
    have hi : Integrable (P[fun ω => AutoEIF.NMDP3Value.W0 pe f0 f01 S0 A0 ω * AutoEIF.NMDP3Value.W1 pe f012 f0123 S0 A0 S1 A1 ω * AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sig S0]) P :=
      integrable_condExp
    simp only [Pi.zero_apply]
    rw [integral_sub hi (integrable_const _), integral_congr_ae h.base.nuis_v0,
      h.base.v0_integral]
    simp

/-- The stage-0 term `η₀(v1 − q0)` (with `v1 = E[η₁ v2 | H_{s₁}]` in its conditional-expectation
version) is in the transition block `B(s₁ | s₀, a₀)`. -/
theorem stage0_blk [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    IsBlk P (sig S0 ⊔ sig A0) (sig S1) (fun ω => AutoEIF.NMDP3Value.W0 pe f0 f01 S0 A0 ω
      * ((P[fun ω => AutoEIF.NMDP3Value.W1 pe f012 f0123 S0 A0 S1 A1 ω * AutoEIF.NMDP3Value.v2 f01234 g2 S0 A0 S1 A1 S2 ω | sig S0 ⊔ sig A0 ⊔ sig S1]) ω - q0 (S0 ω) (A0 ω))) := by
  obtain ⟨C, hC⟩ := h.base.W0_abs
  have hε : IsBlk P (sig S0 ⊔ sig A0) (sig S1) (fun ω =>
      (P[fun ω => AutoEIF.NMDP3Value.W1 pe f012 f0123 S0 A0 S1 A1 ω * AutoEIF.NMDP3Value.v2 f01234 g2 S0 A0 S1 A1 S2 ω | sig S0 ⊔ sig A0 ⊔ sig S1]) ω - q0 (S0 ω) (A0 ω)) :=
    isBlk_sub_condExp h.base.sH0_le_m stronglyMeasurable_condExp
      (h.base.W1v2_memLp.condExp (m := sig S0 ⊔ sig A0 ⊔ sig S1)) h.base.q0_sm
      ((condExp_congr_ae h.base.nuis_v1).trans h.base.q0_tower)
  exact hε.mul_left h.base.sH0_le_m h.base.W0_sm (Filter.Eventually.of_forall hC)

/-- The stage-1 term `μ₁ ε₁` is in the transition block `B(s₂ | s₁, a₁)`. -/
theorem stage1_blk [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    IsBlk P (sig S1 ⊔ sig A1) (sig S2) (fun ω =>
      mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω * eps1M P f01234 g2 S0 A0 S1 A1 S2 ω) := by
  obtain ⟨c, hc⟩ := h.mu1_abs
  exact h.eps1_blk.mul_left h.sigSA1_le h.mu1_sm hc

/-- The stage-2 term `μ₂ ε₂` is in the emission block `B(r₂ | s₂, a₂)`. -/
theorem stage2_blk [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    IsBlk P (sig S2 ⊔ sig A2) (sig R) (fun ω => mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω * eps2M P S2 A2 R ω) := by
  obtain ⟨c, hc⟩ := h.mu2_abs
  exact h.eps2_blk.mul_left h.sigSA2_le h.mu2_sm hc

/-- The projected candidate is, almost surely, the sum of its four block components. -/
theorem cand3Raw_ae [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    cand3Raw P pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R (AutoEIF.NMDP3Value.target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R) =ᵐ[P]
      fun ω => ((P[fun ω => AutoEIF.NMDP3Value.W0 pe f0 f01 S0 A0 ω * AutoEIF.NMDP3Value.W1 pe f012 f0123 S0 A0 S1 A1 ω * AutoEIF.NMDP3Value.W2 pe f01234 f012345 S0 A0 S1 A1 S2 A2 ω * R ω | sig S0]) ω - AutoEIF.NMDP3Value.target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R)
        + AutoEIF.NMDP3Value.W0 pe f0 f01 S0 A0 ω * ((P[fun ω => AutoEIF.NMDP3Value.W1 pe f012 f0123 S0 A0 S1 A1 ω * AutoEIF.NMDP3Value.v2 f01234 g2 S0 A0 S1 A1 S2 ω | sig S0 ⊔ sig A0 ⊔ sig S1]) ω - q0 (S0 ω) (A0 ω))
        + mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω * eps1M P f01234 g2 S0 A0 S1 A1 S2 ω
        + mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω * eps2M P S2 A2 R ω := by
  filter_upwards [h.base.nuis_v0, h.base.nuis_v1, h.resid1_eq, h.resid2_eq] with ω e0 e1 e2 e3
  simp only [cand3Raw]
  rw [e0, e1, e2, e3]
  ring

/-! ### The projected candidate -/

/-- **6. The projected candidate is square integrable and has mean zero.** -/
theorem cand3_memLp_and_mean_zero [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    MemLp (cand3Raw P pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R (AutoEIF.NMDP3Value.target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R)) 2 P ∧ ∫ ω, cand3Raw P pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R (AutoEIF.NMDP3Value.target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R) ω ∂P = 0 := by
  have hA := h.v0_blk
  have hB := h.stage0_blk
  have hC := h.stage1_blk
  have hD := h.stage2_blk
  have hae := h.cand3Raw_ae
  refine ⟨MemLp.ae_eq hae.symm (((hA.memLp.add hB.memLp).add hC.memLp).add hD.memLp), ?_⟩
  rw [integral_congr_ae hae,
    AutoEIF.NMDP3Value.integral_four hA.integrable hB.integrable hC.integrable hD.integrable,
    hA.integral_eq_zero bot_le, hB.integral_eq_zero h.base.sH0_le_m,
    hC.integral_eq_zero h.sigSA1_le, hD.integral_eq_zero h.sigSA2_le]
  norm_num

/-- **7. The projected candidate** (Theorem 3's function over the compiled nuisances) as a
StatLean candidate. -/
noncomputable def cand3 [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) : CandidateIF P where
  raw := cand3Raw P pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R (AutoEIF.NMDP3Value.target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R)
  memLp2 := h.cand3_memLp_and_mean_zero.1
  mean_zero := h.cand3_memLp_and_mean_zero.2

/-- **8. The projected candidate lies in `T_M2`** (JMLR p. 44): `v0 − θ ∈ B(s₀)`,
`η₀(v1 − q0) ∈ B(s₁ | s₀, a₀)`, `μ₁ε₁ ∈ B(s₂ | s₁, a₁)`, `μ₂ε₂ ∈ B(r₂ | s₂, a₂)`. -/
theorem cand3_mem [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    h.cand3.toL2ZeroMean ∈ TM3 P S0 A0 S1 A1 S2 A2 R := by
  apply CandidateIF_mem_of_repIn
  have hA := (h.v0_blk.repIn bot_le).mono
    (MDPValueLaw.blkS0_le_tangent (P := P) (T := 2) (σS := σS3 S0 S1 S2 R)
      (σA := σA3 A0 A1 A2))
  have hB := (h.stage0_blk.repIn h.base.sH0_le_m).mono
    (MDPValueLaw.blkN_le_tangent (P := P) (T := 2) (σS := σS3 S0 S1 S2 R)
      (σA := σA3 A0 A1 A2) (t := 0) (by norm_num))
  have hC := (h.stage1_blk.repIn h.sigSA1_le).mono
    (MDPValueLaw.blkN_le_tangent (P := P) (T := 2) (σS := σS3 S0 S1 S2 R)
      (σA := σA3 A0 A1 A2) (t := 1) (by norm_num))
  have hD := (h.stage2_blk.repIn h.sigSA2_le).mono
    (MDPValueLaw.blkN_le_tangent (P := P) (T := 2) (σS := σS3 S0 S1 S2 R)
      (σA := σA3 A0 A1 A2) (t := 2) le_rfl)
  exact (((hA.add hB).add hC).add hD).congr h.cand3Raw_ae.symm

/-- `φ1 − φ3 = (λ₁ − μ₁)(v2 − q1) + (λ₂ − μ₂)(R − q2)`, pointwise. -/
theorem cand_sub_raw (θ : ℝ) (ω : Ω) :
    AutoEIF.NMDP3Value.candidateRaw pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R θ ω - cand3Raw P pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R θ ω
      = (lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 ω - mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω) * (AutoEIF.NMDP3Value.v2 f01234 g2 S0 A0 S1 A1 S2 ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))
        + (lam2 pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω - mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω)
          * (R ω - q2 (S0 ω) (A0 ω) (S1 ω) (A1 ω) (S2 ω) (A2 ω)) := by
  simp only [AutoEIF.NMDP3Value.candidateRaw, AutoEIF.NMDP3Value.hRepr, cand3Raw, lam1, lam2]
  ring

/-- **The stage-1 Markov residual is orthogonal to `T_M2`**: `stage_resid_perp` at `t = 1`. -/
theorem stage1_perp [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    RepIn (TM3 P S0 A0 S1 A1 S2 A2 R)ᗮ (fun ω =>
      (lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 ω - mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1 ω)
        * eps1M P f01234 g2 S0 A0 S1 A1 S2 ω) := by
  obtain ⟨C, -, e1, -⟩ := h.lam_bounds
  have hWb : ∀ᵐ ω ∂P, |lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1 ω| ≤ C ^ 2 :=
    Filter.Eventually.of_forall fun ω => AutoEIF.NMDP3Value.abs_le_of_mem (e1 ω)
  exact h.toMarkovMDP.stage_resid_perp (t := 1) (by norm_num)
    (W := lam1 pe f0 f01 f012 f0123 S0 A0 S1 A1) (ε := eps1M P f01234 g2 S0 A0 S1 A1 S2)
    (μ := mu1 P pe f0 f01 f012 f0123 S0 A0 S1 A1) h.lam1_sm hWb h.eps1_blk h.mu1_sm Filter.EventuallyEq.rfl

/-- **The stage-2 Markov residual is orthogonal to `T_M2`**: `stage_resid_perp` at `t = 2`. -/
theorem stage2_perp [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    RepIn (TM3 P S0 A0 S1 A1 S2 A2 R)ᗮ (fun ω =>
      (lam2 pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω - mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω)
        * eps2M P S2 A2 R ω) := by
  obtain ⟨C, -, -, e2⟩ := h.lam_bounds
  have hWb : ∀ᵐ ω ∂P,
      |lam2 pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 ω| ≤ C ^ 3 :=
    Filter.Eventually.of_forall fun ω => AutoEIF.NMDP3Value.abs_le_of_mem (e2 ω)
  exact h.toMarkovMDP.stage_resid_perp (t := 2) le_rfl
    (W := lam2 pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2)
    (ε := eps2M P S2 A2 R) (μ := mu2 P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2) h.lam2_sm hWb h.eps2_blk h.mu2_sm
    Filter.EventuallyEq.rfl

/-- **9. THE projection step**: `φ1 − φ3 = (λ₁ − μ₁)(v2 − q1) + (λ₂ − μ₂)(R − q2) ∈ T_M2ᗮ`,
DERIVED from the M2 clauses via `stage_resid_perp` at `t = 1, 2`. -/
theorem resid_perp [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    (AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean
      ∈ (TM3 P S0 A0 S1 A1 S2 A2 R)ᗮ := by
  refine toL2_sub_mem_of_repIn _ _ (h.stage1_perp.add h.stage2_perp) ?_
  filter_upwards [h.resid1_eq, h.resid2_eq] with ω e1 e2
  show AutoEIF.NMDP3Value.candidateRaw pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R (AutoEIF.NMDP3Value.target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R) ω - cand3Raw P pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R (AutoEIF.NMDP3Value.target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R) ω = _
  rw [cand_sub_raw, e1, e2]

/-- **10. The projection characterisation**: `φ3 ∈ T_M2` and `φ1 − φ3 ∈ T_M2ᗮ` (JMLR Remark 6:
`φ3` is the projection of the M1 EIF `φ1` onto `T_M2`). -/
theorem projection_char [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    h.cand3.toL2ZeroMean ∈ TM3 P S0 A0 S1 A1 S2 A2 R
      ∧ (AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean
        ∈ (TM3 P S0 A0 S1 A1 S2 A2 R)ᗮ :=
  ⟨h.cand3_mem, h.resid_perp⟩

/-! ### The EIF statements -/

theorem inner_cand1 [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) (g : ↥(L2ZeroMean P)) :
    ⟪(AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean, g⟫_ℝ
      = ⟪h.base.hRepr_memLp.toLp (AutoEIF.NMDP3Value.hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R), (g : Lp ℝ 2 P)⟫_ℝ := by
  refine inner_centred_eq h.base.hRepr_memLp (AutoEIF.NMDP3Value.candidate h.base)
    (fun ω => ?_) g
  show AutoEIF.NMDP3Value.hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω - AutoEIF.NMDP3Value.target P pe f0 f01 f012 f0123 f01234 f012345 S0 A0 S1 A1 S2 A2 R = AutoEIF.NMDP3Value.hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω - ∫ ω', AutoEIF.NMDP3Value.hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R ω' ∂P
  rw [h.base.hRepr_integral]

theorem derivCLM_apply [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0)
    (K : Submodule ℝ ↥(L2ZeroMean P)) (g : ↥K) :
    AutoEIF.NMDP3Value.derivCLM h.base K g
      = ⟪h.base.hRepr_memLp.toLp (AutoEIF.NMDP3Value.hRepr pe f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R), ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ := by
  simp only [AutoEIF.NMDP3Value.derivCLM, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

/-- The compiled (M1) candidate is an influence function of the compiled derivative on every
tangent space `K`. -/
theorem cand1_isIF [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0)
    (K : Submodule ℝ ↥(L2ZeroMean P)) :
    Pathwise.IsInfluenceFunction P K (AutoEIF.NMDP3Value.derivCLM h.base K)
      (AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean := by
  intro g
  rw [h.inner_cand1, h.derivCLM_apply]

/-- If `φ3 ∈ K` and `φ1 − φ3 ⊥ K`, then `φ3` is the EIF of the compiled derivative on `K`. -/
theorem isEIF_of_orth [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0)
    (K : Submodule ℝ ↥(L2ZeroMean P)) (hmem : h.cand3.toL2ZeroMean ∈ K)
    (horth : (AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean ∈ Kᗮ) :
    Pathwise.IsEfficientInfluenceFunction P K (AutoEIF.NMDP3Value.derivCLM h.base K)
      h.cand3.toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_membership ?_ hmem
  intro g
  have hperp : ⟪(AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean,
      (g : ↥(L2ZeroMean P))⟫_ℝ = 0 :=
    Submodule.inner_left_of_mem_orthogonal g.2 horth
  have hsub : ⟪(AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean,
      (g : ↥(L2ZeroMean P))⟫_ℝ
      = ⟪(AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
        - ⟪h.cand3.toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ :=
    inner_sub_left _ _ _
  have h1 : ⟪(AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
      = AutoEIF.NMDP3Value.derivCLM h.base K g := h.cand1_isIF K g
  have key : ⟪h.cand3.toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ
      = ⟪(AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ := by
    linarith
  exact key.trans h1

/-- **11. HEADLINE (H = 3): the projected candidate is the efficient influence function of
the COMPILED derivative `dψ = ⟪hRepr, ·⟫` on `T_M2`** (JMLR Theorem 3, p. 10, at `T = 2`), at
every law satisfying `MDP3DensityLaw`. -/
theorem mdp3_value_isEIF [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    Pathwise.IsEfficientInfluenceFunction P (TM3 P S0 A0 S1 A1 S2 A2 R)
      (AutoEIF.NMDP3Value.derivCLM h.base (TM3 P S0 A0 S1 A1 S2 A2 R)) h.cand3.toL2ZeroMean :=
  h.isEIF_of_orth _ h.cand3_mem h.resid_perp

/-- **12. HEADLINE WITH THE TANGENT CONNECTION PROVED**: there is a tangent specification whose
every generator is the score of a QMD path through `P` all of whose laws satisfy the M2 clauses
(`MarkovMDP` at `T = 2`), whose tangent space is the closure of `T_M2`, and relative to which the
projected candidate is the efficient influence function of the compiled derivative. -/
theorem mdp3_value_isEIF_qmd [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    ∃ spec : TangentAbstract.TangentSpec P,
      (∀ x ∈ spec.carrier, ∃ γ : QMDPath P, γ.score = x ∧ γ.dominating = P ∧
        ∀ t, MarkovMDP (γ.curve t) 2 (σS3 S0 S1 S2 R) (σA3 A0 A1 A2)) ∧
      TangentAbstract.tangentSpace spec = (TM3 P S0 A0 S1 A1 S2 A2 R).topologicalClosure ∧
      Pathwise.IsEfficientInfluenceFunction P (TangentAbstract.tangentSpace spec)
        (AutoEIF.NMDP3Value.derivCLM h.base (TangentAbstract.tangentSpace spec))
        h.cand3.toL2ZeroMean := by
  have hM := h.toMarkovMDP
  have hconn : TangentAbstract.tangentSpace hM.m2TangentSpec
      = (TM3 P S0 A0 S1 A1 S2 A2 R).topologicalClosure := hM.tangent_connection.symm
  refine ⟨hM.m2TangentSpec, fun x hx => hM.m2Scores_isModelScore hx, hconn, ?_⟩
  refine h.isEIF_of_orth _ ?_ ?_
  · rw [hconn]
    exact Submodule.le_topologicalClosure _ h.cand3_mem
  · rw [hconn]
    exact mem_orth_closure h.resid_perp

/-- **13. `var_le`**: `‖φ3‖ ≤ ‖φ1‖` (Theorem 4's inequality). -/
theorem var_le [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    ‖h.cand3.toL2ZeroMean‖ ≤ ‖(AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean‖ :=
  EIF.efficient_bound_eq_sqNorm h.mdp3_value_isEIF (h.cand1_isIF _)

/-- **Pythagoras**: `‖φ1‖² = ‖φ3‖² + ‖φ1 − φ3‖²`. -/
theorem pythagoras [IsProbabilityMeasure P] [SFinite ν] [SFinite μA] (h : MDP3DensityLaw P ν μA S0 A0 S1 A1 S2 A2 R f0 f01 f012 f0123 f01234 f012345 pe q2 g2 q1 g1 q0 g0) :
    ‖(AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean‖ ^ 2 = ‖h.cand3.toL2ZeroMean‖ ^ 2
      + ‖(AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean‖ ^ 2 := by
  have hperp : ⟪h.cand3.toL2ZeroMean,
      (AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean⟫_ℝ = 0 :=
    Submodule.inner_right_of_mem_orthogonal h.cand3_mem h.resid_perp
  have hsum : h.cand3.toL2ZeroMean
      + ((AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean)
      = (AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean := by abel
  have := norm_add_sq_real h.cand3.toL2ZeroMean
    ((AutoEIF.NMDP3Value.candidate h.base).toL2ZeroMean - h.cand3.toL2ZeroMean)
  rw [hperp, mul_zero, add_zero, hsum] at this
  exact this

end MDP3DensityLaw

end F03Bridge

#print axioms MDP3DensityLaw.toMarkovMDP
#print axioms MDP3DensityLaw.mu_clause
#print axioms MDP3DensityLaw.q2_markov
#print axioms MDP3DensityLaw.v2_markov
#print axioms MDP3DensityLaw.q1_markov
#print axioms MDP3DensityLaw.cand3_memLp_and_mean_zero
#print axioms MDP3DensityLaw.cand3
#print axioms MDP3DensityLaw.cand3_mem
#print axioms MDP3DensityLaw.resid_perp
#print axioms MDP3DensityLaw.projection_char
#print axioms MDP3DensityLaw.mdp3_value_isEIF
#print axioms MDP3DensityLaw.mdp3_value_isEIF_qmd
#print axioms MDP3DensityLaw.var_le
#print axioms MDP3DensityLaw.pythagoras

end AutoEIF.MarkovTangent.MDP3Value

/-!
# Witness: the three-stage Markov hypotheses are satisfiable at a NON-degenerate law, and the projection
# genuinely moves the candidate

A theorem whose hypotheses nothing satisfies says nothing, and a hypothesis satisfiable only by a
law with `L²₀ = {0}` says little more. This section proves that the very `MDP3DensityLaw` the
three-stage headlines quantify over (the prelude above is embedded verbatim) is inhabited by a
non-degenerate three-stage Markov law, and that at that law the projection is NOT the
identity: `λ_t ≠ μ_t` at both stages, the compiled (M1) candidate `φ1` and the projected `φ3` are
different elements of `L²₀(P)`, and `‖φ3‖ < ‖φ1‖`.

## The law (1024 atoms)

`O = (S0, A0, S1, A1, S2, A2, R)`, Boolean states and actions (`false ↔ 0`, `true ↔ 1`), reference
measures `ν = μA = unif2` (mass `1/2` per point):

* `S0` uniform; the stage-0 behaviour policy `π^b_0(1 | s0) = 1/4` if `s0 = 0`, `3/4` if `s0 = 1`;
* `S1` uniform, independent of `(S0, A0)`; `π^b_1 = 1/2`;
* `P(S2 = 1 | A1) = 1/3` if `A1 = 0`, `2/3` if `A1 = 1` (the transition reads the action only);
* `π^b_2 = 1/2`;
* `R ∈ {0, 1, 3}` with `P(R = 0) = 1/2`, `P(R = 1) = 1/4 + k/16`, `P(R = 3) = 1/4 − k/16`,
  `k = s2 + a2`.

ENCODING. The history `H_a2` is the coordinate `ω.1` of `Ω = H6 × U`; the reward is a function
`R = rew(S2, A2, U)` of an independent uniform noise `U = (b1, b2, b3, b4) ∈ Bool⁴`:
`R = 0` if `b1 = 0`; otherwise, with `n = 4 b2 + 2 b3 + b4 ∈ {0, …, 7}` uniform, `R = 1` if
`n < 4 + k` and `R = 3` otherwise. This is the same law of `O`.

The evaluation policy: `π^e(1 | 0) = 3/4`, `π^e(1 | 1) = 1/3`, as a density
w.r.t. `μA` `pe = 2 π^e`. Assumption 1 holds with `C = 3`, Assumption 2 with `R_max = 3`.
-/

namespace AutoEIF.MDP3ValueWitness

open MeasureTheory
open AsymptoticStatistics.Core AsymptoticStatistics.Core.Hilbert
open AutoEIF.MarkovTangent AutoEIF.MarkovTangent.MDP3Value
open scoped ENNReal InnerProductSpace

noncomputable section

/-! ## §W1 The reference measure -/

/-- The uniform probability on `Bool`: the reference measure `ν = μA`. -/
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

/-- A Boolean as `0`/`1`. -/
def bI (b : Bool) : ℝ := if b then 1 else 0

@[simp] theorem bI_true : bI true = 1 := rfl
@[simp] theorem bI_false : bI false = 0 := rfl

/-! ## §W2 The tables -/

/-- The stage-0 behaviour policy `π^b_0(a0 | s0)`. -/
def pb0W : Bool → Bool → ℝ
  | false, true => 1 / 4
  | false, false => 3 / 4
  | true, true => 3 / 4
  | true, false => 1 / 4

/-- The transition `P(S2 = s2 | A1 = a1)`. -/
def tr2W : Bool → Bool → ℝ
  | false, true => 1 / 3
  | false, false => 2 / 3
  | true, true => 2 / 3
  | true, false => 1 / 3

/-- The evaluation policy as a density w.r.t. `μA`: `pe(a, s) = 2 π^e(a | s)`. -/
def peW : Bool → Bool → ℝ
  | false, false => 1 / 2
  | true, false => 3 / 2
  | false, true => 4 / 3
  | true, true => 2 / 3

@[simp] theorem pb0W_ft : pb0W false true = 1 / 4 := rfl
@[simp] theorem pb0W_ff : pb0W false false = 3 / 4 := rfl
@[simp] theorem pb0W_tt : pb0W true true = 3 / 4 := rfl
@[simp] theorem pb0W_tf : pb0W true false = 1 / 4 := rfl
@[simp] theorem tr2W_ft : tr2W false true = 1 / 3 := rfl
@[simp] theorem tr2W_ff : tr2W false false = 2 / 3 := rfl
@[simp] theorem tr2W_tt : tr2W true true = 2 / 3 := rfl
@[simp] theorem tr2W_tf : tr2W true false = 1 / 3 := rfl
@[simp] theorem peW_ff : peW false false = 1 / 2 := rfl
@[simp] theorem peW_tf : peW true false = 3 / 2 := rfl
@[simp] theorem peW_ft : peW false true = 4 / 3 := rfl
@[simp] theorem peW_tt : peW true true = 2 / 3 := rfl

/-- The history densities w.r.t. the products of `unif2`. -/
def f0W (_s : Bool) : ℝ := 1
def f01W (s a : Bool) : ℝ := 2 * pb0W s a
def f012W (s a _s' : Bool) : ℝ := 2 * pb0W s a
def f0123W (s a _s' _a' : Bool) : ℝ := 2 * pb0W s a
def f01234W (s a _s' a' s'' : Bool) : ℝ := 4 * pb0W s a * tr2W a' s''
def f012345W (s a _s' a' s'' _a'' : Bool) : ℝ := 4 * pb0W s a * tr2W a' s''

/-- The reward regression `q2(H_a2) = E[R | s2, a2] = 1 − (s2 + a2)/8`. -/
def q2W (_s _a _s' _a' s'' a'' : Bool) : ℝ := 1 - (bI s'' + bI a'') / 8

/-- The stage-2 value `v2(s2) = Σ_a π^e(a | s2) q2(s2, a)`. -/
def v2W : Bool → ℝ
  | false => 29 / 32
  | true => 5 / 6

/-- `g2 = v2/f01234`. -/
def g2W (s a s' a' s'' : Bool) : ℝ := v2W s'' / f01234W s a s' a' s''

/-- The stage-1 regression `q1 = E[v2(S2) | A1]`. -/
def q1W (_s _a _s' : Bool) : Bool → ℝ
  | false => 127 / 144
  | true => 247 / 288

/-- The stage-1 value `v1(s1) = Σ_a π^e(a | s1) q1(a)`. -/
def v1W : Bool → ℝ
  | false => 995 / 1152
  | true => 755 / 864

/-- `g1 = v1/f012`. -/
def g1W (s a s' : Bool) : ℝ := v1W s' / f012W s a s'

/-- The flat stage-0 regression `q0 = E[η₁η₂R | S0, A0]` (constant: `S1` is independent). -/
def q0W (_s _a : Bool) : ℝ := 6005 / 6912

/-- `g0 = v0/f0 = v0 = q0`. -/
def g0W (_s : Bool) : ℝ := 6005 / 6912

@[simp] theorem v2W_f : v2W false = 29 / 32 := rfl
@[simp] theorem v2W_t : v2W true = 5 / 6 := rfl
@[simp] theorem v1W_f : v1W false = 995 / 1152 := rfl
@[simp] theorem v1W_t : v1W true = 755 / 864 := rfl
@[simp] theorem q1W_f (s a s' : Bool) : q1W s a s' false = 127 / 144 := rfl
@[simp] theorem q1W_t (s a s' : Bool) : q1W s a s' true = 247 / 288 := rfl

theorem pb0W_pos (s a : Bool) : 0 < pb0W s a := by cases s <;> cases a <;> norm_num
theorem tr2W_pos (a s : Bool) : 0 < tr2W a s := by cases a <;> cases s <;> norm_num
theorem tr2W_sum (a : Bool) : tr2W a true + tr2W a false = 1 := by cases a <;> norm_num
theorem pb0W_sum (s : Bool) : pb0W s true + pb0W s false = 1 := by cases s <;> norm_num

theorem f012345W_pos (s a s' a' s'' a'' : Bool) : 0 < f012345W s a s' a' s'' a'' := by
  unfold f012345W; have := pb0W_pos s a; have := tr2W_pos a' s''; positivity
theorem f012345W_nonneg (s a s' a' s'' a'' : Bool) : 0 ≤ f012345W s a s' a' s'' a'' :=
  (f012345W_pos s a s' a' s'' a'').le
theorem f01234W_pos (s a s' a' s'' : Bool) : 0 < f01234W s a s' a' s'' := by
  unfold f01234W; have := pb0W_pos s a; have := tr2W_pos a' s''; positivity
theorem f0123W_nonneg (s a s' a' : Bool) : 0 ≤ f0123W s a s' a' := by
  unfold f0123W; have := pb0W_pos s a; positivity
theorem f012W_pos (s a s' : Bool) : 0 < f012W s a s' := by
  unfold f012W; have := pb0W_pos s a; positivity
theorem f01W_pos (s a : Bool) : 0 < f01W s a := by
  unfold f01W; have := pb0W_pos s a; positivity
theorem f01W_nonneg (s a : Bool) : 0 ≤ f01W s a := (f01W_pos s a).le

/-- **The binding `marg0`**. -/
theorem f0W_marginal (s : Bool) : f0W s = ∫ a, f01W s a ∂unif2 := by
  rw [integral_unif2]; unfold f0W f01W; linear_combination (-1 : ℝ) * pb0W_sum s

/-- **The binding `marg012`**. -/
theorem f012W_marginal (s a s' : Bool) : f012W s a s' = ∫ a', f0123W s a s' a' ∂unif2 := by
  rw [integral_unif2]; unfold f012W f0123W; ring

/-- **The binding `marg01234`**. -/
theorem f01234W_marginal (s a s' a' s'' : Bool) :
    f01234W s a s' a' s'' = ∫ a'', f012345W s a s' a' s'' a'' ∂unif2 := by
  rw [integral_unif2]; unfold f01234W f012345W; ring

/-! ## §W3 The sample space and the law -/

abbrev H6 := ((Bool × Bool) × (Bool × Bool)) × (Bool × Bool)
abbrev UW := (Bool × Bool) × (Bool × Bool)
/-- The sample space `(history, noise)`: 1024 atoms. -/
abbrev ΩW := H6 × UW

/-- The density of the history at a point of `H6`. -/
def fH (h : H6) : ℝ := f012345W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1 h.2.2

theorem fH_pos (h : H6) : 0 < fH h := f012345W_pos _ _ _ _ _ _
theorem fH_nonneg (h : H6) : 0 ≤ fH h := (fH_pos h).le

def refH : Measure H6 := ((unif2.prod unif2).prod (unif2.prod unif2)).prod (unif2.prod unif2)
def refU : Measure UW := (unif2.prod unif2).prod (unif2.prod unif2)

theorem unif2_prod_singleton (s a : Bool) :
    (unif2.prod unif2) {(s, a)} = ENNReal.ofReal (1 / 4) := by
  rw [← Set.singleton_prod_singleton, Measure.prod_prod, unif2_singleton, unif2_singleton,
    ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 2)]
  norm_num

theorem unif4_singleton (x : (Bool × Bool) × (Bool × Bool)) :
    ((unif2.prod unif2).prod (unif2.prod unif2)) {x} = ENNReal.ofReal (1 / 16) := by
  obtain ⟨⟨s, a⟩, ⟨s', a'⟩⟩ := x
  rw [← Set.singleton_prod_singleton, Measure.prod_prod, unif2_prod_singleton,
    unif2_prod_singleton, ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 4)]
  norm_num

theorem refH_singleton (x : H6) : refH {x} = ENNReal.ofReal (1 / 64) := by
  obtain ⟨p, q⟩ := x
  obtain ⟨s, a⟩ := q
  rw [refH, ← Set.singleton_prod_singleton, Measure.prod_prod, unif4_singleton,
    unif2_prod_singleton, ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 16)]
  norm_num

/-- The law of the history: density `f012345W` w.r.t. `refH`. -/
def QW : Measure H6 :=
  refH.withDensity (fun p => ENNReal.ofReal (f012345W p.1.1.1 p.1.1.2 p.1.2.1 p.1.2.2 p.2.1 p.2.2))

theorem QW_singleton (x : H6) : QW {x} = ENNReal.ofReal (fH x / 64) := by
  rw [QW, withDensity_apply _ (measurableSet_singleton _), lintegral_singleton,
    refH_singleton, ← ENNReal.ofReal_mul (f012345W_nonneg _ _ _ _ _ _)]
  congr 1
  unfold fH
  ring

theorem fH_sum : ∑ x : H6, fH x / 64 = 1 := by
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, fH, f012345W]
  norm_num

instance QW_isProb : IsProbabilityMeasure QW := by
  constructor
  rw [← Finset.coe_univ, ← sum_measure_singleton]
  simp only [QW_singleton]
  rw [← ENNReal.ofReal_sum_of_nonneg (fun x _ => div_nonneg (fH_nonneg x) (by norm_num)),
    fH_sum, ENNReal.ofReal_one]

instance refU_isProb : IsProbabilityMeasure refU := by
  unfold refU; infer_instance

/-- The history, independent of the uniform noise. -/
def PW : Measure ΩW := QW.prod refU

instance PW_isProb : IsProbabilityMeasure PW := by
  unfold PW; infer_instance

theorem PW_singleton (x : ΩW) : PW {x} = ENNReal.ofReal (fH x.1 / 1024) := by
  obtain ⟨h, u⟩ := x
  rw [← Set.singleton_prod_singleton, PW, Measure.prod_prod, QW_singleton, refU,
    unif4_singleton, ← ENNReal.ofReal_mul (div_nonneg (fH_nonneg h) (by norm_num : (0 : ℝ) ≤ 64))]
  congr 1
  ring

theorem PW_real_singleton (x : ΩW) : PW.real {x} = fH x.1 / 1024 := by
  rw [measureReal_def, PW_singleton,
    ENNReal.toReal_ofReal (div_nonneg (fH_nonneg _) (by norm_num : (0 : ℝ) ≤ 1024))]

theorem PW_singleton_ne_zero (x : ΩW) : PW {x} ≠ 0 := by
  rw [PW_singleton, ne_eq, ENNReal.ofReal_eq_zero, not_le]
  exact div_pos (fH_pos _) (by norm_num)

/-- **Integration at the witness**: a finite sum over histories and noises. -/
theorem integral_atom (F : ΩW → ℝ) :
    ∫ ω, F ω ∂PW = ∑ h : H6, ∑ u : UW, fH h / 1024 * F (h, u) := by
  rw [integral_fintype Integrable.of_finite, Fintype.sum_prod_type]
  simp only [PW_real_singleton, smul_eq_mul]

/-- **Integration of a function of the history**: the noise integrates out. -/
theorem integral_of_hist (F : ΩW → ℝ) (Ψ : H6 → ℝ) (hF : ∀ h u, F (h, u) = Ψ h) :
    ∫ ω, F ω ∂PW = ∑ h : H6, fH h / 64 * Ψ h := by
  rw [integral_atom]
  refine Finset.sum_congr rfl fun h _ => ?_
  simp only [hF]
  rw [Finset.sum_const, Finset.card_univ]
  simp only [Fintype.card_prod, Fintype.card_bool, nsmul_eq_mul]
  push_cast
  ring

theorem holds_at_atom {p : ΩW → Prop} (h : ∀ᵐ ω ∂PW, p ω) (x : ΩW) : p x := by
  by_contra hx
  refine PW_singleton_ne_zero x (measure_mono_null (fun y hy => ?_) (ae_iff.1 h))
  rw [Set.mem_singleton_iff.1 hy]
  exact hx

theorem eq_at_atom {f g : ΩW → ℝ} (h : f =ᵐ[PW] g) (x : ΩW) : f x = g x := holds_at_atom h x

/-! ## §W4 The observation and the σ-algebras -/

def S0W (ω : ΩW) : Bool := ω.1.1.1.1
def A0W (ω : ΩW) : Bool := ω.1.1.1.2
def S1W (ω : ΩW) : Bool := ω.1.1.2.1
def A1W (ω : ΩW) : Bool := ω.1.1.2.2
def S2W (ω : ΩW) : Bool := ω.1.2.1
def A2W (ω : ΩW) : Bool := ω.1.2.2

/-- The reward from `(s2, a2)` and the noise. -/
def rewW (s'' a'' : Bool) (u : UW) : ℝ :=
  if u.1.1 then (if 4 * bI u.1.2 + 2 * bI u.2.1 + bI u.2.2 < 4 + (bI s'' + bI a'') then 1 else 3)
  else 0

/-- The terminal reward. -/
def RW (ω : ΩW) : ℝ := rewW (S2W ω) (A2W ω) ω.2

theorem rewW_bounds (s'' a'' : Bool) (u : UW) : 0 ≤ rewW s'' a'' u ∧ rewW s'' a'' u ≤ 3 := by
  unfold rewW
  split_ifs <;> norm_num

/-- `Σ_u rew(s2, a2, u) = 16 q2(s2, a2)`. -/
theorem sum_rewW (s'' a'' : Bool) :
    ∑ u : UW, rewW s'' a'' u = 16 * (1 - (bI s'' + bI a'') / 8) := by
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, rewW, bI]
  cases s'' <;> cases a'' <;> norm_num

theorem rewW_zero (s'' a'' : Bool) : rewW s'' a'' ((false, false), (false, false)) = 0 := rfl

theorem rewW_three (s'' a'' : Bool) : rewW s'' a'' ((true, true), (true, true)) = 3 := by
  unfold rewW
  cases s'' <;> cases a'' <;> norm_num

@[simp] theorem S0W_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    S0W ((((s, a), (s', a')), (s'', a'')), u) = s := rfl
@[simp] theorem A0W_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    A0W ((((s, a), (s', a')), (s'', a'')), u) = a := rfl
@[simp] theorem S1W_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    S1W ((((s, a), (s', a')), (s'', a'')), u) = s' := rfl
@[simp] theorem A1W_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    A1W ((((s, a), (s', a')), (s'', a'')), u) = a' := rfl
@[simp] theorem S2W_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    S2W ((((s, a), (s', a')), (s'', a'')), u) = s'' := rfl
@[simp] theorem A2W_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    A2W ((((s, a), (s', a')), (s'', a'')), u) = a'' := rfl

/-- The ambient σ-algebra, NAMED. -/
@[reducible] def mFull : MeasurableSpace ΩW := inferInstance

theorem meas_of_sig_le {β : Type} [MeasurableSpace β] {m : MeasurableSpace ΩW} {X : ΩW → β}
    (h : sig X ≤ m) : Measurable[m] X :=
  (comap_measurable X).mono h le_rfl

theorem sig_le_full {β : Type} [MeasurableSpace β] (X : ΩW → β) : sig X ≤ mFull :=
  (Measurable.of_discrete : Measurable X).comap_le

/-- `σ(X) ⊔ σ(Y) = σ(X, Y)`. -/
theorem sup_sig {β γ : Type} [MeasurableSpace β] [MeasurableSpace γ] (X : ΩW → β)
    (Y : ΩW → γ) : sig X ⊔ sig Y = sig (fun ω => (X ω, Y ω)) :=
  (MeasurableSpace.comap_prodMk X Y).symm

/-- The history prefixes. -/
@[reducible] def KH0 (ω : ΩW) : Bool × Bool := (S0W ω, A0W ω)
@[reducible] def KS1 (ω : ΩW) : (Bool × Bool) × Bool := ((S0W ω, A0W ω), S1W ω)
@[reducible] def KH1 (ω : ΩW) : ((Bool × Bool) × Bool) × Bool := (((S0W ω, A0W ω), S1W ω), A1W ω)
@[reducible] def KS2 (ω : ΩW) : (((Bool × Bool) × Bool) × Bool) × Bool :=
  ((((S0W ω, A0W ω), S1W ω), A1W ω), S2W ω)
@[reducible] def KH2 (ω : ΩW) : ((((Bool × Bool) × Bool) × Bool) × Bool) × Bool :=
  (((((S0W ω, A0W ω), S1W ω), A1W ω), S2W ω), A2W ω)

theorem eq_sH0 : sig S0W ⊔ sig A0W = sig KH0 := sup_sig S0W A0W
theorem eq_sS1 : sig S0W ⊔ sig A0W ⊔ sig S1W = sig KS1 := by
  rw [sup_sig S0W A0W, sup_sig]
theorem eq_sH1 : sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W = sig KH1 := by
  rw [eq_sS1, sup_sig]
theorem eq_sS2 : sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W ⊔ sig S2W = sig KS2 := by
  rw [eq_sH1, sup_sig]
theorem eq_sH2 : sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W ⊔ sig S2W ⊔ sig A2W = sig KH2 := by
  rw [eq_sS2, sup_sig]

/-! ## §W5 Conditional expectations at the witness, fibre by fibre -/

/-- **Conditioning on the whole history `H_a2`**: the noise averages out. -/
theorem condExp_H2_of_fibre (F : ΩW → ℝ) (G : H6 → ℝ)
    (hfib : ∀ h : H6, ∑ u : UW, F (h, u) = 16 * G h) :
    PW[F | sig KH2] =ᵐ[PW] fun ω => G ω.1 := by
  have hGm : Measurable[sig KH2] (fun ω : ΩW => G ω.1) := by
    have e : (fun ω : ΩW => G ω.1) = (fun y : ((((Bool × Bool) × Bool) × Bool) × Bool) × Bool =>
        G (((y.1.1.1.1.1, y.1.1.1.1.2), (y.1.1.1.2, y.1.1.2)), (y.1.2, y.2))) ∘ KH2 := rfl
    rw [e]
    exact (Measurable.of_discrete).comp (measurable_sig KH2)
  refine (ae_eq_condExp_of_forall_setIntegral_eq (sig_le_full KH2) Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete, integral_atom, integral_atom]
  refine Finset.sum_congr rfl fun h _ => ?_
  obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, ⟨s'', a''⟩⟩ := h
  by_cases hB : (((((s, a), s'), a'), s''), a'') ∈ B
  · simp only [Set.indicator, Set.mem_preimage, KH2, S0W_mk, A0W_mk, S1W_mk, A1W_mk,
      S2W_mk, A2W_mk, hB, ↓reduceIte]
    rw [← Finset.mul_sum, ← Finset.mul_sum, hfib, Finset.sum_const, Finset.card_univ]
    simp only [Fintype.card_prod, Fintype.card_bool, nsmul_eq_mul]
    push_cast
    ring
  · simp only [Set.indicator, Set.mem_preimage, KH2, S0W_mk, A0W_mk, S1W_mk, A1W_mk,
      S2W_mk, A2W_mk, hB, ↓reduceIte, mul_zero, Finset.sum_const_zero]

/-- **Conditioning on `σ(H_s2)`**. -/
theorem condExp_S2_of_fibre (Φ : H6 → ℝ) (G : Bool → Bool → Bool → Bool → Bool → ℝ)
    (hfib : ∀ s a s' a' s'', ∑ a'' : Bool, f012345W s a s' a' s'' a''
        * Φ (((s, a), (s', a')), (s'', a''))
      = (∑ a'' : Bool, f012345W s a s' a' s'' a'') * G s a s' a' s'') :
    PW[fun ω => Φ ω.1 | sig KS2] =ᵐ[PW] fun ω => G (S0W ω) (A0W ω) (S1W ω) (A1W ω) (S2W ω) := by
  have hGm : Measurable[sig KS2] (fun ω => G (S0W ω) (A0W ω) (S1W ω) (A1W ω) (S2W ω)) := by
    have e : (fun ω => G (S0W ω) (A0W ω) (S1W ω) (A1W ω) (S2W ω)) =
        (fun y : (((Bool × Bool) × Bool) × Bool) × Bool =>
          G y.1.1.1.1 y.1.1.1.2 y.1.1.2 y.1.2 y.2) ∘ KS2 := rfl
    rw [e]
    exact (Measurable.of_discrete).comp (measurable_sig KS2)
  refine (ae_eq_condExp_of_forall_setIntegral_eq (sig_le_full KS2) Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete,
    integral_of_hist ((KS2 ⁻¹' B).indicator (fun ω => G (S0W ω) (A0W ω) (S1W ω) (A1W ω) (S2W ω)))
      (((fun h : H6 => ((((h.1.1.1, h.1.1.2), h.1.2.1), h.1.2.2), h.2.1)) ⁻¹' B).indicator (fun h : H6 => G h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1)) (fun h u => rfl),
    integral_of_hist ((KS2 ⁻¹' B).indicator (fun ω => Φ ω.1))
      (((fun h : H6 => ((((h.1.1.1, h.1.1.2), h.1.2.1), h.1.2.2), h.2.1)) ⁻¹' B).indicator Φ) (fun h u => rfl)]
  simp only [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ =>
    Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun a' _ =>
      Finset.sum_congr rfl fun s'' _ => ?_
  have h := hfib s a s' a' s''
  simp only [Fintype.sum_bool] at h
  by_cases hB : (((((s, a), s'), a'), s'') ∈ B)
  · simp only [Set.indicator, Set.mem_preimage, fH, hB, ↓reduceIte, Fintype.sum_bool]
    linear_combination (-(1 / 64 : ℝ)) * h
  · simp only [Set.indicator, Set.mem_preimage, hB, ↓reduceIte, mul_zero, Fintype.sum_bool,
      add_zero]

/-- **Conditioning on `σ(H_a1)`**. -/
theorem condExp_H1_of_fibre (Φ : H6 → ℝ) (G : Bool → Bool → Bool → Bool → ℝ)
    (hfib : ∀ s a s' a', ∑ s'' : Bool, ∑ a'' : Bool, f012345W s a s' a' s'' a''
        * Φ (((s, a), (s', a')), (s'', a''))
      = (∑ s'' : Bool, ∑ a'' : Bool, f012345W s a s' a' s'' a'') * G s a s' a') :
    PW[fun ω => Φ ω.1 | sig KH1] =ᵐ[PW] fun ω => G (S0W ω) (A0W ω) (S1W ω) (A1W ω) := by
  have hGm : Measurable[sig KH1] (fun ω => G (S0W ω) (A0W ω) (S1W ω) (A1W ω)) := by
    have e : (fun ω => G (S0W ω) (A0W ω) (S1W ω) (A1W ω)) =
        (fun y : ((Bool × Bool) × Bool) × Bool => G y.1.1.1 y.1.1.2 y.1.2 y.2) ∘ KH1 := rfl
    rw [e]
    exact (Measurable.of_discrete).comp (measurable_sig KH1)
  refine (ae_eq_condExp_of_forall_setIntegral_eq (sig_le_full KH1) Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete,
    integral_of_hist ((KH1 ⁻¹' B).indicator (fun ω => G (S0W ω) (A0W ω) (S1W ω) (A1W ω)))
      (((fun h : H6 => (((h.1.1.1, h.1.1.2), h.1.2.1), h.1.2.2)) ⁻¹' B).indicator (fun h : H6 => G h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2)) (fun h u => rfl),
    integral_of_hist ((KH1 ⁻¹' B).indicator (fun ω => Φ ω.1))
      (((fun h : H6 => (((h.1.1.1, h.1.1.2), h.1.2.1), h.1.2.2)) ⁻¹' B).indicator Φ) (fun h u => rfl)]
  simp only [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ =>
    Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun a' _ => ?_
  have h := hfib s a s' a'
  simp only [Fintype.sum_bool] at h
  by_cases hB : ((((s, a), s'), a') ∈ B)
  · simp only [Set.indicator, Set.mem_preimage, fH, hB, ↓reduceIte, Fintype.sum_bool]
    linear_combination (-(1 / 64 : ℝ)) * h
  · simp only [Set.indicator, Set.mem_preimage, hB, ↓reduceIte, mul_zero, Fintype.sum_bool,
      add_zero]

/-- **Conditioning on `σ(H_s1)`**. -/
theorem condExp_S1_of_fibre (Φ : H6 → ℝ) (G : Bool → Bool → Bool → ℝ)
    (hfib : ∀ s a s', ∑ a' : Bool, ∑ s'' : Bool, ∑ a'' : Bool, f012345W s a s' a' s'' a''
        * Φ (((s, a), (s', a')), (s'', a''))
      = (∑ a' : Bool, ∑ s'' : Bool, ∑ a'' : Bool, f012345W s a s' a' s'' a'') * G s a s') :
    PW[fun ω => Φ ω.1 | sig KS1] =ᵐ[PW] fun ω => G (S0W ω) (A0W ω) (S1W ω) := by
  have hGm : Measurable[sig KS1] (fun ω => G (S0W ω) (A0W ω) (S1W ω)) := by
    have e : (fun ω => G (S0W ω) (A0W ω) (S1W ω)) =
        (fun y : (Bool × Bool) × Bool => G y.1.1 y.1.2 y.2) ∘ KS1 := rfl
    rw [e]
    exact (Measurable.of_discrete).comp (measurable_sig KS1)
  refine (ae_eq_condExp_of_forall_setIntegral_eq (sig_le_full KS1) Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete,
    integral_of_hist ((KS1 ⁻¹' B).indicator (fun ω => G (S0W ω) (A0W ω) (S1W ω)))
      (((fun h : H6 => ((h.1.1.1, h.1.1.2), h.1.2.1)) ⁻¹' B).indicator (fun h : H6 => G h.1.1.1 h.1.1.2 h.1.2.1)) (fun h u => rfl),
    integral_of_hist ((KS1 ⁻¹' B).indicator (fun ω => Φ ω.1))
      (((fun h : H6 => ((h.1.1.1, h.1.1.2), h.1.2.1)) ⁻¹' B).indicator Φ) (fun h u => rfl)]
  simp only [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ =>
    Finset.sum_congr rfl fun s' _ => ?_
  have h := hfib s a s'
  simp only [Fintype.sum_bool] at h
  by_cases hB : (((s, a), s') ∈ B)
  · simp only [Set.indicator, Set.mem_preimage, fH, hB, ↓reduceIte, Fintype.sum_bool]
    linear_combination (-(1 / 64 : ℝ)) * h
  · simp only [Set.indicator, Set.mem_preimage, hB, ↓reduceIte, mul_zero, Fintype.sum_bool,
      add_zero]

/-- **Conditioning on `σ(H_a0)`**. -/
theorem condExp_H0_of_fibre (Φ : H6 → ℝ) (G : Bool → Bool → ℝ)
    (hfib : ∀ s a, ∑ s' : Bool, ∑ a' : Bool, ∑ s'' : Bool, ∑ a'' : Bool,
        f012345W s a s' a' s'' a'' * Φ (((s, a), (s', a')), (s'', a''))
      = (∑ s' : Bool, ∑ a' : Bool, ∑ s'' : Bool, ∑ a'' : Bool, f012345W s a s' a' s'' a'')
        * G s a) :
    PW[fun ω => Φ ω.1 | sig KH0] =ᵐ[PW] fun ω => G (S0W ω) (A0W ω) := by
  have hGm : Measurable[sig KH0] (fun ω => G (S0W ω) (A0W ω)) := by
    have e : (fun ω => G (S0W ω) (A0W ω)) = (fun y : Bool × Bool => G y.1 y.2) ∘ KH0 := rfl
    rw [e]
    exact (Measurable.of_discrete).comp (measurable_sig KH0)
  refine (ae_eq_condExp_of_forall_setIntegral_eq (sig_le_full KH0) Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete,
    integral_of_hist ((KH0 ⁻¹' B).indicator (fun ω => G (S0W ω) (A0W ω)))
      (((fun h : H6 => (h.1.1.1, h.1.1.2)) ⁻¹' B).indicator (fun h : H6 => G h.1.1.1 h.1.1.2)) (fun h u => rfl),
    integral_of_hist ((KH0 ⁻¹' B).indicator (fun ω => Φ ω.1))
      (((fun h : H6 => (h.1.1.1, h.1.1.2)) ⁻¹' B).indicator Φ) (fun h u => rfl)]
  simp only [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ => ?_
  have h := hfib s a
  simp only [Fintype.sum_bool] at h
  by_cases hB : ((s, a) ∈ B)
  · simp only [Set.indicator, Set.mem_preimage, fH, hB, ↓reduceIte, Fintype.sum_bool]
    linear_combination (-(1 / 64 : ℝ)) * h
  · simp only [Set.indicator, Set.mem_preimage, hB, ↓reduceIte, mul_zero, Fintype.sum_bool,
      add_zero]

/-- **Conditioning on `σ(S0)`**. -/
theorem condExp_S0_of_fibre (Φ : H6 → ℝ) (G : Bool → ℝ)
    (hfib : ∀ s, ∑ a : Bool, ∑ s' : Bool, ∑ a' : Bool, ∑ s'' : Bool, ∑ a'' : Bool,
        f012345W s a s' a' s'' a'' * Φ (((s, a), (s', a')), (s'', a''))
      = (∑ a : Bool, ∑ s' : Bool, ∑ a' : Bool, ∑ s'' : Bool, ∑ a'' : Bool,
          f012345W s a s' a' s'' a'') * G s) :
    PW[fun ω => Φ ω.1 | sig S0W] =ᵐ[PW] fun ω => G (S0W ω) := by
  have hGm : Measurable[sig S0W] (fun ω => G (S0W ω)) :=
    (Measurable.of_discrete (f := G)).comp (measurable_sig S0W)
  refine (ae_eq_condExp_of_forall_setIntegral_eq (sig_le_full S0W) Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete,
    integral_of_hist ((S0W ⁻¹' B).indicator (fun ω => G (S0W ω)))
      (((fun h : H6 => h.1.1.1) ⁻¹' B).indicator (fun h : H6 => G h.1.1.1)) (fun h u => rfl),
    integral_of_hist ((S0W ⁻¹' B).indicator (fun ω => Φ ω.1))
      (((fun h : H6 => h.1.1.1) ⁻¹' B).indicator Φ) (fun h u => rfl)]
  simp only [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun s _ => ?_
  have h := hfib s
  simp only [Fintype.sum_bool] at h
  by_cases hB : (s ∈ B)
  · simp only [Set.indicator, Set.mem_preimage, fH, hB, ↓reduceIte, Fintype.sum_bool]
    linear_combination (-(1 / 64 : ℝ)) * h
  · simp only [Set.indicator, Set.mem_preimage, hB, ↓reduceIte, mul_zero, Fintype.sum_bool,
      add_zero]

/-- **The tower**: conditioning on a coarser σ-algebra after the finer one. -/
theorem tower {m m' : MeasurableSpace ΩW} (hm : m ≤ m') (hm' : m' ≤ mFull) (F : ΩW → ℝ)
    {G : ΩW → ℝ} (h : PW[F | m'] =ᵐ[PW] G) : PW[F | m] =ᵐ[PW] PW[G | m] :=
  (condExp_condExp_of_le hm hm').symm.trans (condExp_congr_ae h)

/-- A function measurable for the conditioning σ-algebra is its own conditional expectation. -/
theorem cond_self {m : MeasurableSpace ΩW} (hm : m ≤ mFull) {G : ΩW → ℝ}
    (hG : Measurable[m] G) : PW[G | m] = G :=
  condExp_of_stronglyMeasurable hm hG.stronglyMeasurable Integrable.of_finite

theorem le_H2_of_S2 : sig KS2 ≤ sig KH2 := by
  rw [← eq_sS2, ← eq_sH2]; exact le_sup_left
theorem le_H2_of_H0 : sig KH0 ≤ sig KH2 := by
  rw [← eq_sH0, ← eq_sH2]
  exact le_sup_of_le_left (le_sup_of_le_left (le_sup_of_le_left le_sup_left))
theorem le_H2_of_S0 : sig S0W ≤ sig KH2 := by
  rw [← eq_sH2]
  exact le_sup_of_le_left (le_sup_of_le_left (le_sup_of_le_left (le_sup_of_le_left
    le_sup_left)))

/-! ## §W6 The nuisance bindings and the M2 clauses at the witness -/

@[simp] theorem W0_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    AutoEIF.NMDP3Value.W0 peW f0W f01W S0W A0W ((((s, a), (s', a')), (s'', a'')), u)
      = peW a s * f0W s / f01W s a := rfl
@[simp] theorem W1_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    AutoEIF.NMDP3Value.W1 peW f012W f0123W S0W A0W S1W A1W ((((s, a), (s', a')), (s'', a'')), u)
      = peW a' s' * f012W s a s' / f0123W s a s' a' := rfl
@[simp] theorem W2_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    AutoEIF.NMDP3Value.W2 peW f01234W f012345W S0W A0W S1W A1W S2W A2W
      ((((s, a), (s', a')), (s'', a'')), u)
      = peW a'' s'' * f01234W s a s' a' s'' / f012345W s a s' a' s'' a'' := rfl
@[simp] theorem RW_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    RW ((((s, a), (s', a')), (s'', a'')), u) = rewW s'' a'' u := rfl

@[simp] theorem v2_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    AutoEIF.NMDP3Value.v2 f01234W g2W S0W A0W S1W A1W S2W ((((s, a), (s', a')), (s'', a'')), u)
      = v2W s'' := by
  have := (f01234W_pos s a s' a' s'').ne'
  simp only [AutoEIF.NMDP3Value.v2, g2W, S0W_mk, A0W_mk, S1W_mk, A1W_mk, S2W_mk]
  field_simp

@[simp] theorem v1_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    AutoEIF.NMDP3Value.v1 f012W g1W S0W A0W S1W ((((s, a), (s', a')), (s'', a'')), u)
      = v1W s' := by
  have := (f012W_pos s a s').ne'
  simp only [AutoEIF.NMDP3Value.v1, g1W, S0W_mk, A0W_mk, S1W_mk]
  field_simp

@[simp] theorem v0_mk (s a s' a' s'' a'' : Bool) (u : UW) :
    AutoEIF.NMDP3Value.v0 f0W g0W S0W ((((s, a), (s', a')), (s'', a'')), u) = g0W s := by
  simp [AutoEIF.NMDP3Value.v0, f0W]

/-- The reward regression `E[R | σ(H_a2)] = q2`. -/
theorem nuis_q2W : PW[RW | sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W ⊔ sig S2W ⊔ sig A2W]
    =ᵐ[PW] fun ω => q2W (S0W ω) (A0W ω) (S1W ω) (A1W ω) (S2W ω) (A2W ω) := by
  rw [eq_sH2]
  refine (condExp_H2_of_fibre RW (fun h => q2W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1 h.2.2)
    fun h => ?_).trans (Filter.Eventually.of_forall fun ω => rfl)
  obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, ⟨s'', a''⟩⟩ := h
  simp only [RW_mk, q2W]
  rw [sum_rewW]

/-- `E[F·R | H_a2] = F·q2` for a function `F` of the history. -/
theorem condExp_H2_mul_R (Φ : H6 → ℝ) :
    PW[fun ω => Φ ω.1 * RW ω | sig KH2] =ᵐ[PW] fun ω => Φ ω.1
      * q2W (S0W ω) (A0W ω) (S1W ω) (A1W ω) (S2W ω) (A2W ω) :=
  condExp_H2_of_fibre _ (fun h => Φ h * q2W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1 h.2.2)
    fun h => by
      obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, ⟨s'', a''⟩⟩ := h
      simp only [RW_mk, q2W]
      rw [← Finset.mul_sum, sum_rewW]
      ring

/-- The stage-2 value `E[η₂ R | σ(H_s2)] = f01234·g2 = v2`. -/
theorem nuis_v2W :
    PW[fun ω => AutoEIF.NMDP3Value.W2 peW f01234W f012345W S0W A0W S1W A1W S2W A2W ω * RW ω
      | sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W ⊔ sig S2W]
      =ᵐ[PW] AutoEIF.NMDP3Value.v2 f01234W g2W S0W A0W S1W A1W S2W := by
  rw [eq_sS2]
  let Φ : H6 → ℝ := fun h => peW h.2.2 h.2.1 * f01234W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1
    / f012345W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1 h.2.2
  have h1 := tower le_H2_of_S2 (sig_le_full KH2)
    (fun ω => AutoEIF.NMDP3Value.W2 peW f01234W f012345W S0W A0W S1W A1W S2W A2W ω * RW ω)
    (condExp_H2_mul_R Φ)
  refine h1.trans ((condExp_S2_of_fibre (fun h => Φ h
    * q2W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1 h.2.2) (fun _ _ _ _ s'' => v2W s'')
    fun s a s' a' s'' => ?_).trans (Filter.Eventually.of_forall fun ω => ?_))
  · simp only [Φ, Fintype.sum_bool, f012345W, f01234W, q2W]
    cases s <;> cases a <;> cases a' <;> cases s'' <;> norm_num
  · obtain ⟨⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, ⟨s'', a''⟩⟩, u⟩ := ω
    simp only [S2W_mk, v2_mk]

/-- The stage-1 regression `E[v2 | σ(H_a1)] = q1`. -/
theorem nuis_q1W : PW[AutoEIF.NMDP3Value.v2 f01234W g2W S0W A0W S1W A1W S2W
      | sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W]
      =ᵐ[PW] fun ω => q1W (S0W ω) (A0W ω) (S1W ω) (A1W ω) := by
  rw [eq_sH1]
  have e : AutoEIF.NMDP3Value.v2 f01234W g2W S0W A0W S1W A1W S2W = fun ω => v2W ω.1.2.1 := by
    funext ω
    obtain ⟨⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, ⟨s'', a''⟩⟩, u⟩ := ω
    exact v2_mk s a s' a' s'' a'' u
  rw [e]
  exact condExp_H1_of_fibre (fun h => v2W h.2.1) q1W fun s a s' a' => by
    simp only [Fintype.sum_bool, f012345W]
    cases s <;> cases a <;> cases a' <;> norm_num

/-- The stage-1 value `E[η₁ v2 | σ(H_s1)] = f012·g1 = v1`. -/
theorem nuis_v1W :
    PW[fun ω => AutoEIF.NMDP3Value.W1 peW f012W f0123W S0W A0W S1W A1W ω
        * AutoEIF.NMDP3Value.v2 f01234W g2W S0W A0W S1W A1W S2W ω
      | sig S0W ⊔ sig A0W ⊔ sig S1W] =ᵐ[PW] AutoEIF.NMDP3Value.v1 f012W g1W S0W A0W S1W := by
  rw [eq_sS1]
  have e : (fun ω => AutoEIF.NMDP3Value.W1 peW f012W f0123W S0W A0W S1W A1W ω
        * AutoEIF.NMDP3Value.v2 f01234W g2W S0W A0W S1W A1W S2W ω)
      = fun ω : ΩW => (fun h : H6 => peW h.1.2.2 h.1.2.1
          * f012W h.1.1.1 h.1.1.2 h.1.2.1 / f0123W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2
          * v2W h.2.1) ω.1 := by
    funext ω
    obtain ⟨⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, ⟨s'', a''⟩⟩, u⟩ := ω
    simp only [W1_mk, v2_mk]
  rw [e]
  refine (condExp_S1_of_fibre (fun h : H6 => peW h.1.2.2 h.1.2.1
          * f012W h.1.1.1 h.1.1.2 h.1.2.1 / f0123W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2
          * v2W h.2.1) (fun _ _ s' => v1W s') fun s a s' => ?_).trans
    (Filter.Eventually.of_forall fun ω => ?_)
  · simp only [Fintype.sum_bool, f012345W, f012W, f0123W]
    cases s <;> cases a <;> cases s' <;> norm_num
  · obtain ⟨⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, ⟨s'', a''⟩⟩, u⟩ := ω
    simp only [S1W_mk, v1_mk]

/-- The FLAT stage-0 regression `E[η₁ η₂ R | σ(H_a0)] = q0`. -/
theorem nuis_q0W :
    PW[fun ω => AutoEIF.NMDP3Value.W1 peW f012W f0123W S0W A0W S1W A1W ω
        * AutoEIF.NMDP3Value.W2 peW f01234W f012345W S0W A0W S1W A1W S2W A2W ω * RW ω
      | sig S0W ⊔ sig A0W] =ᵐ[PW] fun ω => q0W (S0W ω) (A0W ω) := by
  rw [eq_sH0]
  let Φ : H6 → ℝ := fun h => peW h.1.2.2 h.1.2.1 * f012W h.1.1.1 h.1.1.2 h.1.2.1
      / f0123W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2
    * (peW h.2.2 h.2.1 * f01234W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1
      / f012345W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1 h.2.2)
  have h1 := tower le_H2_of_H0 (sig_le_full KH2)
    (fun ω => AutoEIF.NMDP3Value.W1 peW f012W f0123W S0W A0W S1W A1W ω
        * AutoEIF.NMDP3Value.W2 peW f01234W f012345W S0W A0W S1W A1W S2W A2W ω * RW ω)
    (condExp_H2_mul_R Φ)
  refine h1.trans (condExp_H0_of_fibre (fun h => Φ h
    * q2W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1 h.2.2) q0W fun s a => ?_)
  simp only [Φ, Fintype.sum_bool, f012345W, f01234W, f0123W, f012W, q2W, q0W]
  cases s <;> cases a <;> norm_num

/-- The FLAT initial value `E[η₀ η₁ η₂ R | σ(S0)] = f0·g0 = v0`. -/
theorem nuis_v0W :
    PW[fun ω => AutoEIF.NMDP3Value.W0 peW f0W f01W S0W A0W ω
        * AutoEIF.NMDP3Value.W1 peW f012W f0123W S0W A0W S1W A1W ω
        * AutoEIF.NMDP3Value.W2 peW f01234W f012345W S0W A0W S1W A1W S2W A2W ω * RW ω
      | sig S0W] =ᵐ[PW] AutoEIF.NMDP3Value.v0 f0W g0W S0W := by
  let Φ : H6 → ℝ := fun h => peW h.1.1.2 h.1.1.1 * f0W h.1.1.1 / f01W h.1.1.1 h.1.1.2
    * (peW h.1.2.2 h.1.2.1 * f012W h.1.1.1 h.1.1.2 h.1.2.1
      / f0123W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2)
    * (peW h.2.2 h.2.1 * f01234W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1
      / f012345W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1 h.2.2)
  have h1 := tower le_H2_of_S0 (sig_le_full KH2)
    (fun ω => AutoEIF.NMDP3Value.W0 peW f0W f01W S0W A0W ω
        * AutoEIF.NMDP3Value.W1 peW f012W f0123W S0W A0W S1W A1W ω
        * AutoEIF.NMDP3Value.W2 peW f01234W f012345W S0W A0W S1W A1W S2W A2W ω * RW ω)
    (condExp_H2_mul_R Φ)
  refine h1.trans ((condExp_S0_of_fibre (fun h => Φ h
    * q2W h.1.1.1 h.1.1.2 h.1.2.1 h.1.2.2 h.2.1 h.2.2) g0W fun s => ?_).trans
    (Filter.Eventually.of_forall fun ω => ?_))
  · simp only [Φ, Fintype.sum_bool, f012345W, f01234W, f0123W, f012W, f01W, f0W, q2W, g0W]
    cases s <;> norm_num
  · obtain ⟨⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, ⟨s'', a''⟩⟩, u⟩ := ω
    simp only [S0W_mk, v0_mk]

theorem ind_mk {β : Type} (X : ΩW → β) (E : Set β) (ω : ΩW) :
    ind (X ⁻¹' E) ω = E.indicator (fun _ => (1 : ℝ)) (X ω) := rfl

/-- `E[F | m] = c` for a constant `c` as soon as `E[F | m'] = c` for some `m' ⊇ m`. -/
theorem const_of_tower {m m' : MeasurableSpace ΩW} (hm : m ≤ m') (hm' : m' ≤ mFull)
    (F : ΩW → ℝ) (c : ℝ) (h : PW[F | m'] =ᵐ[PW] fun _ => c) : PW[F | m] =ᵐ[PW] fun _ => c := by
  refine (tower hm hm' F h).trans ?_
  rw [condExp_const (hm.trans hm') c]

/-- **M2, policies, `t = 1`**: both sides are the constant `π^b_1(E) = (1_E(1) + 1_E(0))/2`. -/
theorem policy_markov1W : ∀ E : Set Bool, MeasurableSet E →
    PW[ind (A1W ⁻¹' E) | sig S0W ⊔ sig A0W ⊔ sig S1W] =ᵐ[PW] PW[ind (A1W ⁻¹' E) | sig S1W] := by
  intro E _
  set c : ℝ := (E.indicator (fun _ => (1 : ℝ)) true + E.indicator (fun _ => (1 : ℝ)) false) / 2
  have e : ind (A1W ⁻¹' E) = fun ω : ΩW =>
      (fun h : H6 => E.indicator (fun _ => (1 : ℝ)) h.1.2.2) ω.1 := funext fun ω => rfl
  have h1 : PW[ind (A1W ⁻¹' E) | sig KS1] =ᵐ[PW] fun _ => c := by
    rw [e]
    exact condExp_S1_of_fibre (fun h : H6 => E.indicator (fun _ => (1 : ℝ)) h.1.2.2)
      (fun _ _ _ => c) fun s a s' => by
      simp only [Fintype.sum_bool, f012345W, c, tr2W_tt, tr2W_tf, tr2W_ft, tr2W_ff]
      ring
  have hle : sig S1W ≤ sig KS1 := by rw [← eq_sS1]; exact le_sup_right
  rw [eq_sS1]
  exact h1.trans (const_of_tower hle (sig_le_full KS1) _ c h1).symm

/-- **M2, policies, `t = 2`**: both sides are the constant `π^b_2(E)`. -/
theorem policy_markov2W : ∀ E : Set Bool, MeasurableSet E →
    PW[ind (A2W ⁻¹' E) | sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W ⊔ sig S2W]
      =ᵐ[PW] PW[ind (A2W ⁻¹' E) | sig S2W] := by
  intro E _
  set c : ℝ := (E.indicator (fun _ => (1 : ℝ)) true + E.indicator (fun _ => (1 : ℝ)) false) / 2
  have e : ind (A2W ⁻¹' E) = fun ω : ΩW =>
      (fun h : H6 => E.indicator (fun _ => (1 : ℝ)) h.2.2) ω.1 := funext fun ω => rfl
  have h1 : PW[ind (A2W ⁻¹' E) | sig KS2] =ᵐ[PW] fun _ => c := by
    rw [e]
    exact condExp_S2_of_fibre (fun h : H6 => E.indicator (fun _ => (1 : ℝ)) h.2.2)
      (fun _ _ _ _ _ => c) fun s a s' a' s'' => by
      simp only [Fintype.sum_bool, f012345W, c]
      ring
  have hle : sig S2W ≤ sig KS2 := by rw [← eq_sS2]; exact le_sup_right
  rw [eq_sS2]
  exact h1.trans (const_of_tower hle (sig_le_full KS2) _ c h1).symm

/-- **M2, transitions, `t = 2`**: both sides are `P(S2 ∈ E | A1)`. -/
theorem transition_markov2W : ∀ E : Set Bool, MeasurableSet E →
    PW[ind (S2W ⁻¹' E) | sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W]
      =ᵐ[PW] PW[ind (S2W ⁻¹' E) | sig S1W ⊔ sig A1W] := by
  intro E _
  let G : Bool → ℝ := fun a' => tr2W a' true * E.indicator (fun _ => (1 : ℝ)) true
    + tr2W a' false * E.indicator (fun _ => (1 : ℝ)) false
  have e : ind (S2W ⁻¹' E) = fun ω : ΩW =>
      (fun h : H6 => E.indicator (fun _ => (1 : ℝ)) h.2.1) ω.1 := funext fun ω => rfl
  have h1 : PW[ind (S2W ⁻¹' E) | sig KH1] =ᵐ[PW] fun ω => G (A1W ω) := by
    rw [e]
    exact condExp_H1_of_fibre (fun h : H6 => E.indicator (fun _ => (1 : ℝ)) h.2.1)
      (fun _ _ _ a' => G a') fun s a s' a' => by
      simp only [Fintype.sum_bool, f012345W, G]
      cases a' <;> simp only [tr2W_tt, tr2W_tf, tr2W_ft, tr2W_ff] <;> ring
  have hle : sig S1W ⊔ sig A1W ≤ sig KH1 := by
    rw [← eq_sH1]; exact sup_le (le_sup_of_le_left le_sup_right) le_sup_right
  have hG : Measurable[sig S1W ⊔ sig A1W] (fun ω => G (A1W ω)) :=
    (Measurable.of_discrete (f := G)).comp (meas_of_sig_le le_sup_right)
  rw [eq_sH1]
  refine h1.trans ?_
  have h2 := tower hle (sig_le_full KH1) (ind (S2W ⁻¹' E)) h1
  rw [cond_self (hle.trans (sig_le_full KH1)) hG] at h2
  exact h2.symm

/-- **M2, emissions**: both sides are the noise average at `(S2, A2)`. -/
theorem emission_markovW : ∀ E : Set ℝ, MeasurableSet E →
    PW[ind (RW ⁻¹' E) | sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W ⊔ sig S2W ⊔ sig A2W]
      =ᵐ[PW] PW[ind (RW ⁻¹' E) | sig S2W ⊔ sig A2W] := by
  intro E _
  let G : Bool → Bool → ℝ := fun s'' a'' =>
    (∑ u : UW, E.indicator (fun _ => (1 : ℝ)) (rewW s'' a'' u)) / 16
  have h1 : PW[ind (RW ⁻¹' E) | sig KH2] =ᵐ[PW] fun ω => G (S2W ω) (A2W ω) :=
    (condExp_H2_of_fibre _ (fun h => G h.2.1 h.2.2) fun h => by
      obtain ⟨⟨⟨s, a⟩, ⟨s', a'⟩⟩, ⟨s'', a''⟩⟩ := h
      simp only [ind_mk, RW_mk, G]
      ring).trans (Filter.Eventually.of_forall fun ω => rfl)
  have hle : sig S2W ⊔ sig A2W ≤ sig KH2 := by
    rw [← eq_sH2]; exact sup_le (le_sup_of_le_left le_sup_right) le_sup_right
  have hG : Measurable[sig S2W ⊔ sig A2W] (fun ω => G (S2W ω) (A2W ω)) :=
    (Measurable.of_discrete (f := fun p : Bool × Bool => G p.1 p.2)).comp
      ((meas_of_sig_le le_sup_left).prodMk (meas_of_sig_le le_sup_right))
  rw [eq_sH2]
  refine h1.trans ?_
  have h2 := tower hle (sig_le_full KH2) (ind (RW ⁻¹' E)) h1
  rw [cond_self (hle.trans (sig_le_full KH2)) hG] at h2
  exact h2.symm

theorem law01W : PW.map (fun ω => (S0W ω, A0W ω))
    = (unif2.prod unif2).withDensity (fun p => ENNReal.ofReal (f01W p.1 p.2)) := by
  refine Measure.ext_of_singleton fun x => ?_
  obtain ⟨s, a⟩ := x
  rw [Measure.map_apply (Measurable.of_discrete) (measurableSet_singleton _),
    withDensity_apply _ (measurableSet_singleton _), lintegral_singleton, unif2_prod_singleton,
    ← ENNReal.ofReal_mul (f01W_nonneg s a),
    ← ENNReal.ofReal_toReal (measure_ne_top PW ((fun ω => (S0W ω, A0W ω)) ⁻¹' {(s, a)}))]
  congr 1
  rw [← measureReal_def, ← integral_indicator_one (MeasurableSet.of_discrete),
    integral_of_hist (((fun ω => (S0W ω, A0W ω)) ⁻¹' {(s, a)}).indicator 1)
      (((fun h : H6 => (h.1.1.1, h.1.1.2)) ⁻¹' {(s, a)}).indicator 1) (fun h u => rfl)]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, Set.indicator, Set.mem_preimage,
    Set.mem_singleton_iff, Pi.one_apply, fH]
  cases s <;> cases a <;> norm_num [f012345W, f01W, Prod.mk.injEq]

theorem law0123W : PW.map (fun ω => ((S0W ω, A0W ω), (S1W ω, A1W ω)))
    = ((unif2.prod unif2).prod (unif2.prod unif2)).withDensity
        (fun p => ENNReal.ofReal (f0123W p.1.1 p.1.2 p.2.1 p.2.2)) := by
  refine Measure.ext_of_singleton fun x => ?_
  obtain ⟨⟨s, a⟩, ⟨s', a'⟩⟩ := x
  rw [Measure.map_apply (Measurable.of_discrete) (measurableSet_singleton _),
    withDensity_apply _ (measurableSet_singleton _), lintegral_singleton, unif4_singleton,
    ← ENNReal.ofReal_mul (f0123W_nonneg s a s' a'),
    ← ENNReal.ofReal_toReal (measure_ne_top PW _)]
  congr 1
  rw [← measureReal_def, ← integral_indicator_one (MeasurableSet.of_discrete),
    integral_of_hist (((fun ω => ((S0W ω, A0W ω), (S1W ω, A1W ω))) ⁻¹'
        {((s, a), (s', a'))}).indicator 1)
      (((fun h : H6 => h.1) ⁻¹' {((s, a), (s', a'))}).indicator 1) (fun h u => rfl)]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, Set.indicator, Set.mem_preimage,
    Set.mem_singleton_iff, Pi.one_apply, fH]
  cases s <;> cases a <;> cases s' <;> cases a' <;> norm_num [f012345W, f0123W, Prod.mk.injEq]

theorem law012345W : PW.map (fun ω => (((S0W ω, A0W ω), (S1W ω, A1W ω)), (S2W ω, A2W ω)))
    = (((unif2.prod unif2).prod (unif2.prod unif2)).prod (unif2.prod unif2)).withDensity
        (fun p => ENNReal.ofReal (f012345W p.1.1.1 p.1.1.2 p.1.2.1 p.1.2.2 p.2.1 p.2.2)) := by
  have hfun : (fun ω : ΩW => (((S0W ω, A0W ω), (S1W ω, A1W ω)), (S2W ω, A2W ω))) = Prod.fst :=
    rfl
  rw [hfun, PW, Measure.map_fst_prod, measure_univ, one_smul]
  rfl

/-- Kallus and Uehara's Assumption 1 at the witness (η-clause, three stages, `C = 3`). -/
theorem ovlW : ∃ C : ℝ, (∀ s a, 0 ≤ peW a s * f0W s ∧ peW a s * f0W s ≤ C * f01W s a)
    ∧ (∀ s a s' a', 0 ≤ peW a' s' * f012W s a s' ∧ peW a' s' * f012W s a s' ≤ C * f0123W s a s' a')
    ∧ (∀ s a s' a' s'' a'', 0 ≤ peW a'' s'' * f01234W s a s' a' s''
        ∧ peW a'' s'' * f01234W s a s' a' s'' ≤ C * f012345W s a s' a' s'' a'') := by
  refine ⟨3, fun s a => ?_, fun s a s' a' => ?_, fun s a s' a' s'' a'' => ?_⟩
  · cases s <;> cases a <;> norm_num [f0W, f01W]
  · cases s <;> cases a <;> cases s' <;> cases a' <;> norm_num [f012W, f0123W]
  · cases s <;> cases a <;> cases a' <;> cases s'' <;> cases a'' <;> norm_num [f01234W, f012345W]

/-! ## §W7 The witness law -/

theorem S0W_m : Measurable S0W := Measurable.of_discrete
theorem A0W_m : Measurable A0W := Measurable.of_discrete
theorem S1W_m : Measurable S1W := Measurable.of_discrete
theorem A1W_m : Measurable A1W := Measurable.of_discrete
theorem S2W_m : Measurable S2W := Measurable.of_discrete
theorem A2W_m : Measurable A2W := Measurable.of_discrete

/-- The full-history law `NMDP3Law` at the natural filtration (the `base` field). -/
theorem witness_base : AutoEIF.NMDP3Value.NMDP3Law (sig S0W) (sig S0W ⊔ sig A0W)
    (sig S0W ⊔ sig A0W ⊔ sig S1W) (sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W)
    (sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W ⊔ sig S2W)
    (sig S0W ⊔ sig A0W ⊔ sig S1W ⊔ sig A1W ⊔ sig S2W ⊔ sig A2W)
    PW unif2 unif2 S0W A0W S1W A1W S2W A2W RW f0W f01W f012W f0123W f01234W f012345W peW
    q2W g2W q1W g1W q0W g0W where
  sS0_le := le_sup_left
  sH0_le := le_sup_left
  sS1_le := le_sup_left
  sH1_le := le_sup_left
  sS2_le := le_sup_left
  sH2_le := sup_le (sup_le (sup_le (sup_le (sup_le (sig_le S0W_m) (sig_le A0W_m))
    (sig_le S1W_m)) (sig_le A1W_m)) (sig_le S2W_m)) (sig_le A2W_m)
  S0_meas := comap_measurable S0W
  A0_meas := meas_of_sig_le le_sup_right
  S1_meas := meas_of_sig_le le_sup_right
  A1_meas := meas_of_sig_le le_sup_right
  S2_meas := meas_of_sig_le le_sup_right
  A2_meas := meas_of_sig_le le_sup_right
  f0_meas := Measurable.of_discrete
  f01_meas := Measurable.of_discrete
  f012_meas := Measurable.of_discrete
  f0123_meas := Measurable.of_discrete
  f01234_meas := Measurable.of_discrete
  f012345_meas := Measurable.of_discrete
  pe_meas := Measurable.of_discrete
  q2_meas := Measurable.of_discrete
  q1_meas := Measurable.of_discrete
  q0_meas := Measurable.of_discrete
  f01_nonneg := f01W_nonneg
  f0123_nonneg := f0123W_nonneg
  f012345_nonneg := f012345W_nonneg
  marg0 := f0W_marginal
  marg012 := f012W_marginal
  marg01234 := f01234W_marginal
  law01 := law01W
  law0123 := law0123W
  law012345 := law012345W
  ovl := ovlW
  R_meas := Measurable.of_discrete.aestronglyMeasurable
  R_bdd := ⟨3, Filter.Eventually.of_forall fun ω => rewW_bounds _ _ _⟩
  nuis_q2 := nuis_q2W
  nuis_v2 := nuis_v2W
  nuis_q1 := nuis_q1W
  nuis_v1 := nuis_v1W
  nuis_q0 := nuis_q0W
  nuis_v0 := nuis_v0W

end

noncomputable section

/-- **The premise set of the three-stage Markov prelude is inhabited by a non-degenerate law**: every field of
`MDP3DensityLaw` (the full-history `NMDP3Law` at the natural filtration and M2's clauses) holds
jointly at the 1024-atom law. -/
theorem witness_law : MDP3DensityLaw PW unif2 unif2 S0W A0W S1W A1W S2W A2W RW f0W f01W f012W
    f0123W f01234W f012345W peW q2W g2W q1W g1W q0W g0W where
  base := witness_base
  R_measurable := Measurable.of_discrete
  policy_markov1 := policy_markov1W
  policy_markov2 := policy_markov2W
  transition_markov2 := transition_markov2W
  emission_markov := emission_markovW

/-! ## §W8 Non-degeneracy: the projection genuinely moves the candidate -/

/-- A function measurable for `σ(X)` takes one value on each fibre of `X`. -/
theorem sig_const {β : Type} [MeasurableSpace β] {X : ΩW → β} {f : ΩW → ℝ}
    (hf : StronglyMeasurable[sig X] f) {x y : ΩW} (hxy : X x = X y) : f x = f y := by
  have hs : MeasurableSet[sig X] (f ⁻¹' {f x}) := hf.measurable (measurableSet_singleton _)
  obtain ⟨B, -, hB⟩ := hs
  have hxB : x ∈ X ⁻¹' B := by rw [hB]; exact Set.mem_singleton _
  have hyB : y ∈ X ⁻¹' B := by
    show X y ∈ B
    rw [← hxy]
    exact hxB
  rw [hB] at hyB
  exact (Set.mem_singleton_iff.1 hyB).symm

/-- The cumulative ratios and the marginal ratios at the witness. -/
abbrev lam1W : ΩW → ℝ := lam1 peW f0W f01W f012W f0123W S0W A0W S1W A1W
abbrev mu1W : ΩW → ℝ := mu1 PW peW f0W f01W f012W f0123W S0W A0W S1W A1W
abbrev lam2W : ΩW → ℝ := lam2 peW f0W f01W f012W f0123W f01234W f012345W S0W A0W S1W A1W S2W A2W
abbrev mu2W : ΩW → ℝ :=
  mu2 PW peW f0W f01W f012W f0123W f01234W f012345W S0W A0W S1W A1W S2W A2W

theorem mu1W_sm : StronglyMeasurable[sig (fun ω : ΩW => (S1W ω, A1W ω))] mu1W := by
  have h := witness_law.mu1_sm
  rw [sup_sig] at h
  exact h

theorem mu2W_sm : StronglyMeasurable[sig (fun ω : ΩW => (S2W ω, A2W ω))] mu2W := by
  have h := witness_law.mu2_sm
  rw [sup_sig] at h
  exact h

/-- The noise value with `R = 0`. -/
abbrev u0 : UW := ((false, false), (false, false))
/-- The noise value with `R = 3`. -/
abbrev u3 : UW := ((true, true), (true, true))

/-- Two histories in one `(S1, A1) = (S2, A2) = (0, 0)` fibre, differing in `A0`. -/
abbrev x1 : ΩW := ((((false, true), (false, false)), (false, false)), u0)
abbrev x2 : ΩW := ((((false, false), (false, false)), (false, false)), u0)

theorem lam1W_x1 : lam1W x1 = 3 / 2 := by
  simp only [lam1W, lam1, W0_mk, W1_mk]
  norm_num [f0W, f01W, f012W, f0123W]

theorem lam1W_x2 : lam1W x2 = 1 / 6 := by
  simp only [lam1W, lam1, W0_mk, W1_mk]
  norm_num [f0W, f01W, f012W, f0123W]

theorem lam2W_x1 : lam2W x1 = 3 / 4 := by
  simp only [lam2W, lam2, W0_mk, W1_mk, W2_mk]
  norm_num [f0W, f01W, f012W, f0123W, f01234W, f012345W]

theorem lam2W_x2 : lam2W x2 = 1 / 12 := by
  simp only [lam2W, lam2, W0_mk, W1_mk, W2_mk]
  norm_num [f0W, f01W, f012W, f0123W, f01234W, f012345W]

/-- **`λ₁ = μ₁` almost surely FAILS**: on the fibre `(S1, A1) = (0, 0)` the cumulative ratio
takes the values `3/2` and `1/6`, while `μ₁` is constant on the fibre. -/
theorem witness_lambda_ne_mu : ¬ lam1W =ᵐ[PW] mu1W := by
  intro h
  have hx := eq_at_atom h x1
  have hy := eq_at_atom h x2
  have hc : mu1W x1 = mu1W x2 := sig_const mu1W_sm rfl
  rw [lam1W_x1] at hx
  rw [lam1W_x2] at hy
  rw [← hx, ← hy] at hc
  norm_num at hc

/-- **`λ₂ = μ₂` almost surely FAILS** (the last stage): on the fibre `(S2, A2) = (0, 0)` the
cumulative ratio takes the values `3/4` and `1/12`. -/
theorem witness_lambda2_ne_mu2 : ¬ lam2W =ᵐ[PW] mu2W := by
  intro h
  have hx := eq_at_atom h x1
  have hy := eq_at_atom h x2
  have hc : mu2W x1 = mu2W x2 := sig_const mu2W_sm rfl
  rw [lam2W_x1] at hx
  rw [lam2W_x2] at hy
  rw [← hx, ← hy] at hc
  norm_num at hc

/-- **The projection genuinely moves the candidate**: the compiled (M1) candidate `φ1` and the
projected candidate `φ3` are different elements of `L²₀(P)` at the witness. -/
theorem witness_projection_nontrivial :
    (AutoEIF.NMDP3Value.candidate witness_law.base).toL2ZeroMean
      ≠ witness_law.cand3.toL2ZeroMean := by
  intro heq
  have hae : (AutoEIF.NMDP3Value.candidate witness_law.base).raw =ᵐ[PW] witness_law.cand3.raw := by
    have e1 := CandidateIF.coeFn_toL2ZeroMean (AutoEIF.NMDP3Value.candidate witness_law.base)
    have e2 := CandidateIF.coeFn_toL2ZeroMean witness_law.cand3
    rw [heq] at e1
    exact e1.symm.trans e2
  have hpt : ∀ x : ΩW, (lam1W x - mu1W x)
        * (AutoEIF.NMDP3Value.v2 f01234W g2W S0W A0W S1W A1W S2W x
          - q1W (S0W x) (A0W x) (S1W x) (A1W x))
      + (lam2W x - mu2W x) * (RW x - q2W (S0W x) (A0W x) (S1W x) (A1W x) (S2W x) (A2W x))
      = 0 := by
    intro x
    have h := eq_at_atom hae x
    have h' := MDP3DensityLaw.cand_sub_raw (P := PW) (pe := peW) (f0 := f0W) (f01 := f01W)
      (f012 := f012W) (f0123 := f0123W) (f01234 := f01234W) (f012345 := f012345W)
      (q2 := q2W) (g2 := g2W) (q1 := q1W) (g1 := g1W) (q0 := q0W) (g0 := g0W)
      (S0 := S0W) (A0 := A0W) (S1 := S1W) (A1 := A1W) (S2 := S2W) (A2 := A2W) (R := RW)
      (AutoEIF.NMDP3Value.target PW peW f0W f01W f012W f0123W f01234W f012345W S0W A0W S1W A1W
        S2W A2W RW) x
    have h0 : AutoEIF.NMDP3Value.candidateRaw peW f0W f01W f012W f0123W f01234W f012345W q2W g2W
        q1W g1W q0W g0W S0W A0W S1W A1W S2W A2W RW
        (AutoEIF.NMDP3Value.target PW peW f0W f01W f012W f0123W f01234W f012345W S0W A0W S1W A1W
          S2W A2W RW) x
        - cand3Raw PW peW f0W f01W f012W f0123W f01234W f012345W q2W g2W q1W g1W q0W g0W S0W A0W
          S1W A1W S2W A2W RW
          (AutoEIF.NMDP3Value.target PW peW f0W f01W f012W f0123W f01234W f012345W S0W A0W S1W
            A1W S2W A2W RW) x = 0 :=
      sub_eq_zero.mpr h
    rw [h'] at h0
    exact h0
  have hlam : ∀ h : H6, lam2W (h, u0) = mu2W (h, u0) := by
    intro h
    have e0 := hpt (h, u0)
    have e3 := hpt (h, u3)
    have hm1 : mu1W (h, u3) = mu1W (h, u0) := sig_const mu1W_sm rfl
    have hm2 : mu2W (h, u3) = mu2W (h, u0) := sig_const mu2W_sm rfl
    have hl1 : lam1W (h, u3) = lam1W (h, u0) := rfl
    have hl2 : lam2W (h, u3) = lam2W (h, u0) := rfl
    have hv : AutoEIF.NMDP3Value.v2 f01234W g2W S0W A0W S1W A1W S2W (h, u3)
        = AutoEIF.NMDP3Value.v2 f01234W g2W S0W A0W S1W A1W S2W (h, u0) := rfl
    have hq1 : q1W (S0W (h, u3)) (A0W (h, u3)) (S1W (h, u3)) (A1W (h, u3))
        = q1W (S0W (h, u0)) (A0W (h, u0)) (S1W (h, u0)) (A1W (h, u0)) := rfl
    have hq2 : q2W (S0W (h, u3)) (A0W (h, u3)) (S1W (h, u3)) (A1W (h, u3)) (S2W (h, u3))
          (A2W (h, u3))
        = q2W (S0W (h, u0)) (A0W (h, u0)) (S1W (h, u0)) (A1W (h, u0)) (S2W (h, u0))
          (A2W (h, u0)) := rfl
    have hr0 : RW (h, u0) = 0 := rewW_zero _ _
    have hr3 : RW (h, u3) = 3 := rewW_three _ _
    rw [hm1, hm2, hl1, hl2, hv, hq1, hq2, hr3] at e3
    rw [hr0] at e0
    linear_combination (e3 - e0) / 3
  refine witness_lambda2_ne_mu2 (Filter.Eventually.of_forall fun x => ?_)
  obtain ⟨h, u⟩ := x
  calc lam2W (h, u) = lam2W (h, u0) := rfl
    _ = mu2W (h, u0) := hlam h
    _ = mu2W (h, u) := sig_const mu2W_sm rfl

/-- **Strict variance reduction at the witness**: `‖φ3‖ < ‖φ1‖`. -/
theorem witness_strict :
    ‖witness_law.cand3.toL2ZeroMean‖
      < ‖(AutoEIF.NMDP3Value.candidate witness_law.base).toL2ZeroMean‖ := by
  have hp := witness_law.pythagoras
  have hd : 0 < ‖(AutoEIF.NMDP3Value.candidate witness_law.base).toL2ZeroMean
      - witness_law.cand3.toL2ZeroMean‖ :=
    norm_pos_iff.mpr (sub_ne_zero.mpr witness_projection_nontrivial)
  have h1 := norm_nonneg witness_law.cand3.toL2ZeroMean
  have h2 := norm_nonneg (AutoEIF.NMDP3Value.candidate witness_law.base).toL2ZeroMean
  nlinarith

/-- **Instantiation at the witness**: the three-stage headline (on `T_M2`) instantiated at the witness law. -/
theorem witness_isEIF :
    Pathwise.IsEfficientInfluenceFunction PW (TM3 PW S0W A0W S1W A1W S2W A2W RW)
      (AutoEIF.NMDP3Value.derivCLM witness_law.base (TM3 PW S0W A0W S1W A1W S2W A2W RW))
      witness_law.cand3.toL2ZeroMean :=
  witness_law.mdp3_value_isEIF

/-- **Instantiation at the witness**: the headline with the tangent connection, at the witness law. -/
theorem witness_isEIF_qmd :
    ∃ spec : TangentAbstract.TangentSpec PW,
      (∀ x ∈ spec.carrier, ∃ γ : AsymptoticStatistics.Core.QMDPath.QMDPath PW,
        γ.score = x ∧ γ.dominating = PW ∧
        ∀ t, MarkovMDP (γ.curve t) 2 (σS3 S0W S1W S2W RW) (σA3 A0W A1W A2W)) ∧
      TangentAbstract.tangentSpace spec = (TM3 PW S0W A0W S1W A1W S2W A2W RW).topologicalClosure ∧
      Pathwise.IsEfficientInfluenceFunction PW (TangentAbstract.tangentSpace spec)
        (AutoEIF.NMDP3Value.derivCLM witness_law.base (TangentAbstract.tangentSpace spec))
        witness_law.cand3.toL2ZeroMean :=
  witness_law.mdp3_value_isEIF_qmd

/-- **Instantiation at the witness**: the M1 headline (`NMDP3Law`, on the full tangent space) at the witness. -/
theorem witness_nmdp3_isEIF :
    Pathwise.IsEfficientInfluenceFunction PW (⊤ : Submodule ℝ ↥(L2ZeroMean PW))
      (AutoEIF.NMDP3Value.derivCLM witness_law.base (⊤ : Submodule ℝ ↥(L2ZeroMean PW)))
      (AutoEIF.NMDP3Value.candidate witness_law.base).toL2ZeroMean :=
  AutoEIF.NMDP3Value.nmdp3_value_isEIF witness_law.base

end

end AutoEIF.MDP3ValueWitness

#print axioms AutoEIF.MDP3ValueWitness.witness_law
#print axioms AutoEIF.MDP3ValueWitness.witness_lambda_ne_mu
#print axioms AutoEIF.MDP3ValueWitness.witness_lambda2_ne_mu2
#print axioms AutoEIF.MDP3ValueWitness.witness_projection_nontrivial
#print axioms AutoEIF.MDP3ValueWitness.witness_strict
#print axioms AutoEIF.MDP3ValueWitness.witness_isEIF
#print axioms AutoEIF.MDP3ValueWitness.witness_isEIF_qmd
#print axioms AutoEIF.MDP3ValueWitness.witness_nmdp3_isEIF

/-! # A non-Markov counterexample: the emission clause is load-bearing

The fair coin `u`, the product law `PW` of two independent fair coins and the integration
formulas `integral_u`, `integral_PW` are proved from `Measure.count` and `integral_fintype`.
On this law, with the stage σ-algebras defined below, the policy clauses and the stage-0
transition clause hold but the emission clause fails, and `nonMarkov_counterexample` shows that
the stage residual is then not orthogonal to the M2 tangent space. -/

namespace AutoEIF.MDPWitness

open AutoEIF.MarkovTangent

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
