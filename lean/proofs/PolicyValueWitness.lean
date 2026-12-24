-- PolicyValue.lean verbatim (+0 imports), then the witness; tests/test_policy_value_one_stage.py checks the inclusion byte for byte.
/-
# The analytic core of the one-step known-policy value

Kallus and Uehara (2020), "Double reinforcement learning for efficient off-policy
evaluation in Markov decision processes", JMLR 21(167) (arXiv:1908.08526v3), Theorem 3
specialised to one stage (`T = 0`; at one stage their Theorems 1 and 3 coincide). The
observation is `O = (S, A, R)` (initial state, action, reward), drawn under a behaviour
policy; the initial-state law is UNKNOWN (part of `P`); the evaluation policy `π^e` is
FIXED and KNOWN.

## The target and the compiled representer

The joint density `fSA` of `(S, A)` is taken with respect to `ν ⊗ μA` (`law`), the
state marginal is `fS(s) = ∫ fSA(s, a) dμA(a)` (`marginal`), and the behaviour policy
is `π^b(a | s) = fSA(s, a)/fS(s)`, a functional of `P`. The evaluation policy enters as
a measurable function `pe(a, s)`, the density of `π^e(· | s)` with respect to `μA`
(argument order (action, state), as the MDP surface prints `pi_e(A0, S0)`). The
estimand, exactly as the MDP builder writes it and the compiler lowers it, is the IPW
integral

    θ(P) = E_P[ R · pe(A, S) · fS(S) / fSA(S, A) ] = E_P[ η₀(S, A) · R ]   (`target`)

with `η₀ = π^e/π^b = pe·fS/fSA` the action density ratio (`weight`). The compiled
derivative's representer is the policy-weighted residual plus the initial-value term,

    hRepr = W·(R − q) + fS·g,   W = pe·fS/fSA,   q(s, a) = E[R | S = s, A = a],

with `fS(s)·g(s) = E[W·R | S = s] = v₀(s) = Σ_a π^e(a | s) q(s, a)` the value function;
the derivation prints it over one denominator (`printedCandidate`).

GENERALITY. The state space `σ` is any measurable space with any
reference measure `ν` (Lebesgue for a continuous state); the action space `α` is any
measurable space with any reference measure `μA` (counting measure for finitely
many actions; Lebesgue for continuous actions), and the policies are densities with
respect to `μA`, as Kallus and Uehara write them. The theorem
does not need `pe` to integrate to one: every bounded-ratio measurable weight is covered.

## The hypotheses are Kallus and Uehara's 

Each hypothesis is Kallus and Uehara's clause as printed; whatever the proof uses is derived.

* `dom` -- **Assumption 1 (sequential overlap)**, as printed: "The density ratios
  η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′ for all t = 0, . . . , T." At one stage
  `μ_0 = η_0`, so the μ-clause is the η-clause. Written without dividing
  (`π^b = fSA/fS`): `0 ≤ pe(a, s)·fS(s) ≤ C·fSA(s, a)` for every `(s, a)`. The bound
  the proof uses, `|pe|·fS ≤ C·fSA` (`dom_abs`) and hence `|W| ≤ max C 0`
  (`weight_abs_le`), is DERIVED.
* `R_bdd` -- **Assumption 2 (bounded rewards)**, as printed (JMLR p. 5): "The reward
  r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T." Here the one reward, almost
  surely: `0 ≤ R ≤ R_max` a.s. What the proof uses, `|R| ≤ R_max` a.s. (`R_abs_le`) and
  `R ∈ L²` (`R_L2`), is DERIVED, and so are the weighted residual's and the value
  term's L².
* the nonparametric model with an unknown initial-state law: `fS` is the state
  marginal of the same joint density (`marginal`), and the tangent space is all of
  `L²₀(P)` (the headline is stated on `⊤`);
* `π^e` fixed and known: `pe` is a parameter of the statement, not a functional of `P`;
* nuisance identities: `nuis_q` (`q` is the regression `E[R | σ(S, A)]`) and `nuis_g`
  (`g` is `E[pe·R/fSA | S]`, stated in its integrable form `E[W·R | σ(S)] = fS(S)·g(S)`,
  see the binding note);
* measurability of the coordinates, the densities, the policy and the regression.

No field mentions an influence function, a candidate, a tangent space or efficiency.

## What is proved (all from `PolicyValueLaw`)

* `R_abs_le`, `R_L2` -- `|R| ≤ R_max` a.s. and `R ∈ L²`, from the bounded rewards;
* `dom_abs` -- `|pe|·fS ≤ C·fSA`, from the printed Assumption 1;
* `weight_abs_le` -- `|W| ≤ max C 0` EVERYWHERE, from the bounded ratio (Lean's
  `x/0 = 0` handles `fSA = 0`);
* `resid` -- `W·(R − q) ∈ L²` and `E[W·(R − q)] = 0`;
* `vterm_memLp`, `vterm_integral` -- `fS(S)·g(S) ∈ L²` and `E[fS·g] = θ`
  (conditional Jensen + tower);
* `hRepr_memLp`, `hRepr_integral`, `centring_constant_unique` (an iff: one copy of `θ`;
  the policy is fixed, so no second copy of the functional appears), `representation`;
* `ae_fSA_pos`, `printed_ae_eq` -- `fSA(S, A) > 0` a.s. from the law, so the printed
  single fraction equals the split form ALMOST SURELY (only a.s.);
* `policy_value_isEIF` -- StatLean's `IsEfficientInfluenceFunction` on the full tangent
  space, via `EIF.candidate_isEIF_of_full_tangent`.

## Binding note (why `nuis_g` binds the product)

For a continuous state with unbounded support `E[1/fS(S)] = ν(supp) = ∞`, so
`g(S) = v₀(S)/fS(S)` is in general NOT integrable and Mathlib's `condExp` of
`pe·R/fSA` is the junk value 0. The hypothesis therefore states the definition of `g`
in the integrable form `E[W·R | σ(S)] = fS(S)·g(S)`; a generated certificate renders
the IR atom through this product, never as `P[pe·R/fSA | σ(S)]`.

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

namespace AutoEIF.PolicyValue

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

end Generic

/-! ## §2 The objects -/

section Objects

variable {Ω σ α : Type*} {m₀ : MeasurableSpace Ω}

/-- The action density ratio `W = pe(A,S)·fS(S)/fSA(S,A)`: Kallus and Uehara's
`η₀ = π^e/π^b` (where `fSA > 0`), since `π^b(a | s) = fSA(s, a)/fS(s)`. -/
noncomputable def weight (pe : α → σ → ℝ) (fS : σ → ℝ) (fSA : σ → α → ℝ)
    (S : Ω → σ) (A : Ω → α) : Ω → ℝ :=
  fun ω => pe (A ω) (S ω) * fS (S ω) / fSA (S ω) (A ω)

/-- **The estimand, as lowered**: `∫ R·pe·fS/fSA dP` (the policy value
`ρ^{π^e} = E_{π^e}[r₀]` in importance-weighted form). -/
noncomputable def target (P : Measure[m₀] Ω) (pe : α → σ → ℝ) (fS : σ → ℝ)
    (fSA : σ → α → ℝ) (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) : ℝ :=
  ∫ ω, R ω * pe (A ω) (S ω) * fS (S ω) / fSA (S ω) (A ω) ∂P

/-- **The compiled representer**: policy-weighted residual + initial-value term. -/
noncomputable def hRepr (pe : α → σ → ℝ) (fS : σ → ℝ) (fSA : σ → α → ℝ)
    (q : σ → α → ℝ) (g : σ → ℝ) (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) : Ω → ℝ :=
  fun ω => weight pe fS fSA S A ω * (R ω - q (S ω) (A ω)) + fS (S ω) * g (S ω)

noncomputable def candidateRaw (pe : α → σ → ℝ) (fS : σ → ℝ) (fSA : σ → α → ℝ)
    (q : σ → α → ℝ) (g : σ → ℝ) (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) (θ : ℝ) :
    Ω → ℝ :=
  fun ω => hRepr pe fS fSA q g S A R ω - θ

/-- The candidate exactly as the derivation prints it: one fraction over `fSA`. -/
noncomputable def printedCandidate (pe : α → σ → ℝ) (fS : σ → ℝ) (fSA : σ → α → ℝ)
    (q : σ → α → ℝ) (g : σ → ℝ) (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) (θ : ℝ) :
    Ω → ℝ :=
  fun ω => (fS (S ω) * pe (A ω) (S ω) * R ω - fS (S ω) * pe (A ω) (S ω) * q (S ω) (A ω)
    + fS (S ω) * fSA (S ω) (A ω) * g (S ω) - θ * fSA (S ω) (A ω)) / fSA (S ω) (A ω)

/-- The lowered target is the mean of `W·R` (pointwise algebra, no positivity). -/
theorem target_eq (P : Measure[m₀] Ω) (pe : α → σ → ℝ) (fS : σ → ℝ) (fSA : σ → α → ℝ)
    (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) :
    target P pe fS fSA S A R = ∫ ω, weight pe fS fSA S A ω * R ω ∂P := by
  unfold target weight
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  simp only
  ring

end Objects

/-! ## §3 The hypotheses -- every field is Kallus and Uehara's, or the definition of a
registered symbol -/

/-- The law hypotheses of the one-step policy value, each mapped to Kallus and Uehara
(2020). `sSA` plays `σ(S, A)` and `sS` plays `σ(S)`. -/
structure PolicyValueLaw {Ω : Type*} (sSA sS : MeasurableSpace Ω)
    {m₀ : MeasurableSpace Ω} (P : Measure[m₀] Ω)
    {σ : Type*} [MeasurableSpace σ] (ν : Measure σ)
    {α : Type*} [MeasurableSpace α] (μA : Measure α)
    (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) (fSA : σ → α → ℝ) (fS : σ → ℝ)
    (pe : α → σ → ℝ) (q : σ → α → ℝ) (g : σ → ℝ) : Prop where
  /-- Measurability: `sSA` is a sub-σ-algebra (σ(S, A) is the intended one). -/
  sSA_le : sSA ≤ m₀
  /-- Measurability: `sS ≤ sSA` (σ(S) ⊆ σ(S, A)). -/
  sS_le : sS ≤ sSA
  /-- Measurability: the initial state is `sS`-measurable. -/
  S_meas : Measurable[sS] S
  /-- Measurability: the action is `sSA`-measurable. -/
  A_meas : Measurable[sSA] A
  /-- Measurability of the joint density of `(S, A)`. -/
  fSA_meas : Measurable (Function.uncurry fSA)
  /-- Measurability of the state marginal. -/
  fS_meas : Measurable fS
  /-- Measurability of the (fixed, known) evaluation policy. -/
  pe_meas : Measurable (Function.uncurry pe)
  /-- Measurability of the reward regression. -/
  q_meas : Measurable (Function.uncurry q)
  /-- `fSA` is a density (nonnegative). -/
  fSA_nonneg : ∀ s a, 0 ≤ fSA s a
  /-- The model with an UNKNOWN initial-state law: `fS` is the state marginal of the
  same joint density (the density binding of `f_S0`), so it moves with `P`. -/
  marginal : ∀ s, fS s = ∫ a, fSA s a ∂μA
  /-- `(S, A)` has density `fSA` with respect to `ν ⊗ μA` (the binding of `f_S0_A0`):
  Kallus and Uehara's densities with respect to reference measures. -/
  law : P.map (fun ω => (S ω, A ω))
    = (ν.prod μA).withDensity (fun p => ENNReal.ofReal (fSA p.1 p.2))
  /-- **Kallus and Uehara's Assumption 1 (sequential overlap)**, as printed: "The
  density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′ for all t = 0, . . . , T."
  At one stage `μ_0 = η_0 = π^e/π^b`, so both clauses are this one. Written without
  dividing (`π^b = fSA/fS`): `0 ≤ pe(a, s)·fS(s) ≤ C·fSA(s, a)` for every `(s, a)`;
  where `fSA = 0` it forces `pe·fS = 0`. A property of the law and the FIXED policy. -/
  dom : ∃ C : ℝ, ∀ s a, 0 ≤ pe a s * fS s ∧ pe a s * fS s ≤ C * fSA s a
  /-- Measurability: the reward is a random variable. -/
  R_meas : AEStronglyMeasurable R P
  /-- **Kallus and Uehara's Assumption 2 (bounded rewards)**, as printed (JMLR p. 5):
  "The reward r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T." Here the one
  reward, almost surely. `|R| ≤ R_max` and `R ∈ L²` are derived (`R_abs_le`, `R_L2`). -/
  R_bdd : ∃ Rmax : ℝ, ∀ᵐ ω ∂P, 0 ≤ R ω ∧ R ω ≤ Rmax
  /-- Nuisance identity: `q` is the reward regression `E[R | σ(S, A)]` (`q₀`). -/
  nuis_q : P[R | sSA] =ᵐ[P] fun ω => q (S ω) (A ω)
  /-- Nuisance identity: `g` is `E[pe·R/fSA | S]`, stated in the integrable form
  `E[W·R | σ(S)] = fS(S)·g(S)` (`fS·g = v₀`; see the module note). -/
  nuis_g : P[fun ω => weight pe fS fSA S A ω * R ω | sS] =ᵐ[P] fun ω => fS (S ω) * g (S ω)

namespace PolicyValueLaw

variable {Ω : Type*} {sSA sS m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} {σ : Type*} [MeasurableSpace σ] {ν : Measure σ}
  {α : Type*} [MeasurableSpace α] {μA : Measure α}
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {fSA : σ → α → ℝ} {fS : σ → ℝ}
  {pe : α → σ → ℝ} {q : σ → α → ℝ} {g : σ → ℝ}

/-! ### Measurability -/

theorem S_meas' (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    Measurable[sSA] S :=
  h.S_meas.mono h.sS_le le_rfl

theorem S_meas₀ (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) : Measurable S :=
  h.S_meas.mono (h.sS_le.trans h.sSA_le) le_rfl

theorem A_meas₀ (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) : Measurable A :=
  h.A_meas.mono h.sSA_le le_rfl

theorem pair_meas (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    Measurable (fun ω => (S ω, A ω)) :=
  h.S_meas₀.prodMk h.A_meas₀

theorem weight_sm (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    StronglyMeasurable[sSA] (weight pe fS fSA S A) := by
  have hpe : Measurable[sSA] (fun ω => pe (A ω) (S ω)) :=
    h.pe_meas.comp (h.A_meas.prodMk h.S_meas')
  have hfS : Measurable[sSA] (fun ω => fS (S ω)) := h.fS_meas.comp h.S_meas'
  have hfSA : Measurable[sSA] (fun ω => fSA (S ω) (A ω)) :=
    h.fSA_meas.comp (h.S_meas'.prodMk h.A_meas)
  exact ((hpe.mul hfS).div hfSA).stronglyMeasurable

theorem q_sm (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    StronglyMeasurable[sSA] (fun ω => q (S ω) (A ω)) :=
  (h.q_meas.comp (h.S_meas'.prodMk h.A_meas)).stronglyMeasurable

/-! ### Square-integrable rewards (derived from Assumption 2, never assumed) -/

/-- **`|R| ≤ R_max` almost surely**: what the proof uses of Kallus and Uehara's
Assumption 2, derived from its printed form `0 ≤ R ≤ R_max`. -/
theorem R_abs_le (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    ∃ Rmax : ℝ, ∀ᵐ ω ∂P, |R ω| ≤ Rmax := by
  obtain ⟨M, hM⟩ := h.R_bdd
  exact ⟨M, hM.mono fun ω hω => abs_le.2 ⟨by linarith [hω.1, hω.2], hω.2⟩⟩

/-- **`R ∈ L²`**, from the bounded rewards of Kallus and Uehara's Assumption 2. -/
theorem R_L2 [IsFiniteMeasure P] (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    MemLp R 2 P := by
  obtain ⟨M, hM⟩ := h.R_abs_le
  exact MemLp.of_bound h.R_meas M (hM.mono fun ω hω => by rwa [Real.norm_eq_abs])

/-! ### The weight is bounded (derived from Assumption 1, never assumed) -/

theorem fS_nonneg (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) (s : σ) :
    0 ≤ fS s := by
  rw [h.marginal s]
  exact integral_nonneg fun a => h.fSA_nonneg s a

/-- **`|pe|·fS ≤ C·fSA`**: what the proof uses of Kallus and Uehara's Assumption 1,
derived from its printed form `0 ≤ pe·fS ≤ C·fSA`. -/
theorem dom_abs (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    ∃ C : ℝ, ∀ s a, |pe a s| * fS s ≤ C * fSA s a := by
  obtain ⟨C, hC⟩ := h.dom
  refine ⟨C, fun s a => ?_⟩
  calc |pe a s| * fS s = |pe a s * fS s| := by rw [abs_mul, abs_of_nonneg (h.fS_nonneg s)]
    _ = pe a s * fS s := abs_of_nonneg (hC s a).1
    _ ≤ C * fSA s a := (hC s a).2

theorem weight_abs_le (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    ∃ C : ℝ, ∀ ω, |weight pe fS fSA S A ω| ≤ C := by
  obtain ⟨M, hM⟩ := h.dom_abs
  refine ⟨max M 0, fun ω => ?_⟩
  simp only [weight]
  by_cases hz : fSA (S ω) (A ω) = 0
  · rw [hz, div_zero, abs_zero]
    exact le_max_right M 0
  · have hpos : 0 < fSA (S ω) (A ω) :=
      lt_of_le_of_ne (h.fSA_nonneg (S ω) (A ω)) (Ne.symm hz)
    have hfs := h.fS_nonneg (S ω)
    rw [abs_div, abs_mul, abs_of_nonneg hfs, abs_of_pos hpos, div_le_iff₀ hpos]
    calc |pe (A ω) (S ω)| * fS (S ω) ≤ M * fSA (S ω) (A ω) := hM (S ω) (A ω)
      _ ≤ max M 0 * fSA (S ω) (A ω) :=
        mul_le_mul_of_nonneg_right (le_max_left M 0) hpos.le

/-! ### The two blocks -/

section Core

variable [IsProbabilityMeasure P]

/-- **The policy-weighted residual** is `L²` and has mean zero. -/
theorem resid (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    MemLp (fun ω => weight pe fS fSA S A ω * (R ω - q (S ω) (A ω))) 2 P
      ∧ ∫ ω, weight pe fS fSA S A ω * (R ω - q (S ω) (A ω)) ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.weight_abs_le
  exact weighted_residual_memLp_and_mean_zero (m := sSA) h.sSA_le h.weight_sm
    (Filter.Eventually.of_forall hC) h.q_sm h.R_L2 h.nuis_q

theorem WR_memLp (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    MemLp (fun ω => weight pe fS fSA S A ω * R ω) 2 P := by
  obtain ⟨C, hC⟩ := h.weight_abs_le
  exact memLp2_mul_of_bounded ((h.weight_sm.mono h.sSA_le).aestronglyMeasurable)
    (Filter.Eventually.of_forall hC) h.R_L2

/-- **The initial-value term** `fS(S)·g(S)` is `L²` (conditional Jensen). -/
theorem vterm_memLp (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    MemLp (fun ω => fS (S ω) * g (S ω)) 2 P :=
  MemLp.ae_eq h.nuis_g (h.WR_memLp.condExp (m := sS))

/-- **The initial-value term has mean `θ`** (tower property). This is also the
binding of the IR's centring atom `E[g(S)·fS(S)]` to the lowered target. -/
theorem vterm_integral (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    ∫ ω, fS (S ω) * g (S ω) ∂P = target P pe fS fSA S A R := by
  have hm : sS ≤ m₀ := h.sS_le.trans h.sSA_le
  rw [target_eq, ← integral_congr_ae h.nuis_g]
  exact integral_condExp hm

theorem hRepr_memLp (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    MemLp (hRepr pe fS fSA q g S A R) 2 P :=
  (h.resid).1.add h.vterm_memLp

theorem hRepr_integral (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    ∫ ω, hRepr pe fS fSA q g S A R ω ∂P = target P pe fS fSA S A R := by
  have i1 := (h.resid).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := h.vterm_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  show ∫ ω, (weight pe fS fSA S A ω * (R ω - q (S ω) (A ω)) + fS (S ω) * g (S ω)) ∂P = _
  rw [integral_add i1 i2, (h.resid).2, h.vterm_integral, zero_add]

theorem candidateRaw_integral (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    (θ : ℝ) :
    ∫ ω, candidateRaw pe fS fSA q g S A R θ ω ∂P = target P pe fS fSA S A R - θ := by
  have hint : Integrable (hRepr pe fS fSA q g S A R) P :=
    h.hRepr_memLp.integrable (by norm_num)
  show ∫ ω, (hRepr pe fS fSA q g S A R ω - θ) ∂P = _
  rw [integral_sub hint (integrable_const θ), h.hRepr_integral]
  simp

/-- **The centring constant, pinned (an iff)**: one copy of `θ`. The policy is
FIXED, so no second copy of the functional appears. -/
theorem centring_constant_unique (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    (θ : ℝ) :
    ∫ ω, candidateRaw pe fS fSA q g S A R θ ω ∂P = 0 ↔ θ = target P pe fS fSA S A R := by
  rw [h.candidateRaw_integral]
  constructor
  · intro e; linarith
  · intro e; rw [e]; ring

/-- **Representation against the compiled derivative**, for every mean-zero `s ∈ L²`. -/
theorem representation (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) (θ : ℝ)
    (s : Ω → ℝ) (hs2 : MemLp s 2 P) (hs0 : ∫ ω, s ω ∂P = 0) :
    ∫ ω, candidateRaw pe fS fSA q g S A R θ ω * s ω ∂P
      = ∫ ω, hRepr pe fS fSA q g S A R ω * s ω ∂P := by
  have hKs : Integrable (fun ω => hRepr pe fS fSA q g S A R ω * s ω) P :=
    h.hRepr_memLp.integrable_mul hs2
  have hcs : Integrable (fun ω => θ * s ω) P := (hs2.integrable (by norm_num)).const_mul θ
  have hrw : (fun ω => candidateRaw pe fS fSA q g S A R θ ω * s ω)
      = fun ω => hRepr pe fS fSA q g S A R ω * s ω - θ * s ω := by
    funext ω; simp only [candidateRaw]; ring
  rw [hrw, integral_sub hKs hcs, integral_const_mul, hs0]
  ring

theorem candidate_memLp_and_mean_zero
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    MemLp (candidateRaw pe fS fSA q g S A R (target P pe fS fSA S A R)) 2 P
      ∧ ∫ ω, candidateRaw pe fS fSA q g S A R (target P pe fS fSA S A R) ω ∂P = 0 := by
  refine ⟨?_, (h.centring_constant_unique _).2 rfl⟩
  show MemLp (fun ω => hRepr pe fS fSA q g S A R ω - target P pe fS fSA S A R) 2 P
  exact h.hRepr_memLp.sub (memLp_const _)

end Core

/-! ### The printed single fraction, almost surely -/

/-- `fSA(S, A) > 0` almost surely: the set `{fSA ≤ 0}` has `fSA·(ν ⊗ μA)`-mass 0. -/
theorem ae_fSA_pos (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    ∀ᵐ ω ∂P, 0 < fSA (S ω) (A ω) := by
  have hS : MeasurableSet {p : σ × α | fSA p.1 p.2 ≤ 0} :=
    measurableSet_le h.fSA_meas measurable_const
  have h0 : P.map (fun ω => (S ω, A ω)) {p : σ × α | fSA p.1 p.2 ≤ 0} = 0 := by
    rw [h.law, withDensity_apply _ hS]
    have hz : Set.EqOn (fun p : σ × α => ENNReal.ofReal (fSA p.1 p.2)) (fun _ => 0)
        {p : σ × α | fSA p.1 p.2 ≤ 0} := fun p hp => ENNReal.ofReal_eq_zero.2 hp
    rw [setLIntegral_congr_fun hS hz]
    simp
  rw [Measure.map_apply h.pair_meas hS] at h0
  rw [ae_iff]
  refine measure_mono_null (fun ω hω => ?_) h0
  simp only [Set.mem_setOf_eq, not_lt] at hω
  exact hω

/-- **The printed candidate and the split form agree almost surely** (and only
almost surely: on `{fSA(S, A) = 0}` Lean's `x/0 = 0` makes the printed form 0). -/
theorem printed_ae_eq (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) (θ : ℝ) :
    printedCandidate pe fS fSA q g S A R θ =ᵐ[P] candidateRaw pe fS fSA q g S A R θ := by
  filter_upwards [h.ae_fSA_pos] with ω hω
  have hne : fSA (S ω) (A ω) ≠ 0 := hω.ne'
  have key : pe (A ω) (S ω) * fS (S ω) / fSA (S ω) (A ω) * fSA (S ω) (A ω)
      = pe (A ω) (S ω) * fS (S ω) := div_mul_cancel₀ _ hne
  simp only [printedCandidate, candidateRaw, hRepr, weight]
  rw [div_eq_iff hne]
  linear_combination (-(R ω - q (S ω) (A ω))) * key

/-- **The value function written through the reward regression.** A candidate may
write the initial-value term `fS·g` as the conditional expectation of the weighted
regression, `E[W·q(S, A) | σ(S)]`, instead of `E[W·R | σ(S)]`: the two agree almost
surely (pull-out of the `σ(S, A)`-measurable weight, `nuis_q`, then the tower
property), and the common value is `fS(S)·g(S)` by `nuis_g`. -/
theorem condExp_weight_q [IsProbabilityMeasure P]
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    P[fun ω => weight pe fS fSA S A ω * q (S ω) (A ω) | sS]
      =ᵐ[P] fun ω => fS (S ω) * g (S ω) := by
  have hWR : Integrable (fun ω => weight pe fS fSA S A ω * R ω) P :=
    h.WR_memLp.integrable (by norm_num)
  have hR : Integrable R P := h.R_L2.integrable (by norm_num)
  have h1 : P[fun ω => weight pe fS fSA S A ω * R ω | sSA]
      =ᵐ[P] fun ω => weight pe fS fSA S A ω * (P[R | sSA]) ω :=
    condExp_mul_of_stronglyMeasurable_left h.weight_sm hWR hR
  have h2 : (fun ω => weight pe fS fSA S A ω * (P[R | sSA]) ω)
      =ᵐ[P] fun ω => weight pe fS fSA S A ω * q (S ω) (A ω) := by
    filter_upwards [h.nuis_q] with ω hω
    simp only [hω]
  have h3 : P[P[fun ω => weight pe fS fSA S A ω * R ω | sSA] | sS]
      =ᵐ[P] P[fun ω => weight pe fS fSA S A ω * R ω | sS] :=
    condExp_condExp_of_le h.sS_le h.sSA_le
  have h4 : P[fun ω => weight pe fS fSA S A ω * q (S ω) (A ω) | sS]
      =ᵐ[P] P[P[fun ω => weight pe fS fSA S A ω * R ω | sSA] | sS] :=
    condExp_congr_ae (h1.trans h2).symm
  exact h4.trans (h3.trans h.nuis_g)

end PolicyValueLaw

/-! ## §4 The StatLean adapter -/

section Certificate

variable {Ω : Type*} {sSA sS m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {σ : Type*} [MeasurableSpace σ]
  {ν : Measure σ} {α : Type*} [MeasurableSpace α] {μA : Measure α}
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {fSA : σ → α → ℝ} {fS : σ → ℝ}
  {pe : α → σ → ℝ} {q : σ → α → ℝ} {g : σ → ℝ}

noncomputable def candidate (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    CandidateIF P where
  raw := candidateRaw pe fS fSA q g S A R (target P pe fS fSA S A R)
  memLp2 := h.candidate_memLp_and_mean_zero.1
  mean_zero := h.candidate_memLp_and_mean_zero.2

/-- **The pathwise derivative** `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED representer. -/
noncomputable def derivCLM (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (h.hRepr_memLp.toLp (hRepr pe fS fSA q g S A R))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = h.hRepr_memLp.toLp (hRepr pe fS fSA q g S A R)
        - (∫ ω, hRepr pe fS fSA q g S A R ω ∂P) • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := h.hRepr_memLp.coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub (h.hRepr_memLp.toLp (hRepr pe fS fSA q g S A R))
    ((∫ ω, hRepr pe fS fSA q g S A R ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, hRepr pe fS fSA q g S A R ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3]
  simp only [candidate, candidateRaw]
  rw [h.hRepr_integral]
  ring

theorem eif_clause (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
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

/-- **Headline.** The one-step known-policy-value candidate is the efficient
influence function of `dψ = ⟪hRepr, ·⟫` on the full nonparametric tangent space, at
every law satisfying `PolicyValueLaw` (Kallus and Uehara's Assumptions 1 and 2). -/
theorem policy_value_isEIF (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

#print axioms PolicyValueLaw.R_abs_le
#print axioms PolicyValueLaw.R_L2
#print axioms PolicyValueLaw.dom_abs
#print axioms PolicyValueLaw.weight_abs_le
#print axioms PolicyValueLaw.resid
#print axioms PolicyValueLaw.vterm_integral
#print axioms PolicyValueLaw.hRepr_integral
#print axioms PolicyValueLaw.centring_constant_unique
#print axioms PolicyValueLaw.representation
#print axioms PolicyValueLaw.ae_fSA_pos
#print axioms PolicyValueLaw.printed_ae_eq
#print axioms policy_value_isEIF

end AutoEIF.PolicyValue

/-!
# Witness: the prelude's hypotheses are satisfiable, not degenerately, and the audit mutants fail

WHY THIS SECTION EXISTS. A theorem whose hypotheses nothing satisfies compiles cleanly
and says nothing. `PolicyValueLaw` is an interacting premise set -- a joint density of
`(S, A)` with respect to `ν ⊗ μA`, the state marginal OF THE SAME density, Kallus and
Uehara's bounded density ratio (Assumption 1) and bounded rewards (Assumption 2), and
two nuisance identities (the reward regression, and the value function through
`E[W·R | σ(S)] = fS(S)·g(S)`) -- and that they can hold at once, non-degenerately, is
a claim. This section proves it for the very `PolicyValueLaw` the headline theorem
`policy_value_isEIF` quantifies over (the prelude above is embedded verbatim, not
restated), and then shows that eight audit mutants of the candidate fail at the same
law while the candidate itself passes.

## The law (eight atoms)

`O = ((S, A), V)`: a state `S ∈ Bool`, an action `A ∈ Bool`, and an unobserved fair
sign `V`. The reference measures are `ν = μA = unif2`, the uniform probability on
`Bool`, so every density is twice (or, for `(S, A)`, four times) a probability.

* The joint density of `(S, A)` with respect to `unif2 ⊗ unif2` is
  `fSA(T,T) = 2/3`, `fSA(T,F) = 2`, `fSA(F,T) = 2/3`, `fSA(F,F) = 2/3`, i.e. the cell
  probabilities are `1/6, 1/2, 1/6, 1/6`.
* The state marginal `fS(s) = ∫ fSA(s, a) dμA(a)` is `fS(T) = 4/3`, `fS(F) = 2/3`:
  the initial-state law is NOT the reference law (`P(S = T) = 2/3`).
* The behaviour policy `π^b(a | s) = fSA(s, a)/fS(s)` DEPENDS on the state: as
  probabilities, `π^b(T | T) = 1/4` and `π^b(T | F) = 1/2`.
* The evaluation policy is fixed, genuinely stochastic and state dependent: its
  density with respect to `μA` is `pe(a, s) = 3/2` if `a = s` and `1/2` otherwise,
  i.e. `π^e(a = s | s) = 3/4`. It is not the behaviour policy.
* The weight `W = pe·fS/fSA = π^e/π^b` is `3, 1/3, 1/2, 3/2` on the cells
  `(T,T), (T,F), (F,T), (F,F)`, so Assumption 1 holds with `C = 3` (attained at
  `(T, T)`), and `W` is neither `pe` nor `fS/fSA`.
* The reward is `R = r(S, A) + sgn V` with `r(T,T) = 3`, `r(T,F) = 2`, `r(F,T) = 1`,
  `r(F,F) = 2`, so `0 ≤ R ≤ 4` (Assumption 2 with `R_max = 4`); the reward regression
  is `q = r` and the state regression is `m(T) = 9/4`, `m(F) = 3/2`.
* The value function `v(s) = Σ_a π^e(a | s) r(s, a)` is `v(T) = 11/4`, `v(F) = 7/4`;
  `g = v/fS` is `g(T) = 33/16`, `g(F) = 21/8`.
* The policy value is `θ = 29/12`.

## Non-degeneracy (all kernel-checked)

`sigma_strictly_intermediate` (σ(S, A) sees the action and not the noise; σ(S) sees
the state and not the action), `behaviour_depends_on_state`,
`evaluation_policy_genuine`, `weightW_not_ae_const`, `valueW_not_ae_const`,
`reward_stochastic`, `targetW_ne_zero`, `candidateW_not_ae_zero`.

## The audit mutants (`§M`)

With `θ = target …`: dropped residual `fS g − θ`; IPW only `W R − θ`; `π^e` alone
`pe (R − q) + fS g − θ`; `1/π^b` alone `(fS/fSA)(R − q) + fS g − θ`; no centring
`W (R − q) + fS g`; double centring `W (R − q) + fS g − 2θ`; known initial law
`W (R − q)`; regression on the state only `W (R − m(S)) + fS g − θ`, with
`m(s) = E[R | S = s]` (`state_regression`). The five mean-zero mutants (dropped
residual, IPW only, `π^e` alone, `1/π^b` alone, known initial law; their means are
computed in `centred_mutants_mean_zero`, so centring alone cannot catch them) and the
state-regression mutant (mean `5/12`) FAIL to represent the compiled derivative on
mean-zero `L²` scores (`mutant_fails`: the difference from the representer is an `L²`
function that is not a.s. equal to its mean, plus a constant); the two centring mutants
DO represent it (`centring_mutants_represent`) but are NOT mean zero. The true candidate
passes both checks (`candidateW_passes`, from the prelude).

Nothing in this section asserts efficiency: it shows only that the premise set of the
prelude is inhabited, non-degenerately, and that the audit is sharp at it.
-/

namespace AutoEIF.PolicyValueWitness

open MeasureTheory
open AutoEIF.PolicyValue
open scoped ENNReal

noncomputable section

/-! ## §W1 The reference measure and the noise -/

/-- The uniform probability on `Bool`: the reference measure `ν = μA` of the state and
the action, and the law of the noise sign `V`. -/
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

/-! ## §W2 The densities, the policy and the reward (tables on `Bool`) -/

/-- The joint density of `(S, A)` with respect to `unif2 ⊗ unif2`: four times the cell
probabilities `1/6, 1/2, 1/6, 1/6`. -/
def fSAW : Bool → Bool → ℝ
  | true, true => 2 / 3
  | true, false => 2
  | false, true => 2 / 3
  | false, false => 2 / 3

/-- The state marginal density with respect to `unif2`: `P(S = true) = 2/3`. -/
def fSW : Bool → ℝ
  | true => 4 / 3
  | false => 2 / 3

/-- The evaluation policy as a density with respect to `μA = unif2`, argument order
(action, state): `pe(a, s) = 2 π^e(a | s)`, with `π^e(a = s | s) = 3/4`. -/
def peW : Bool → Bool → ℝ
  | true, true => 3 / 2
  | false, true => 1 / 2
  | true, false => 1 / 2
  | false, false => 3 / 2

/-- The mean reward `r(s, a)`. -/
def rW : Bool → Bool → ℝ
  | true, true => 3
  | true, false => 2
  | false, true => 1
  | false, false => 2

/-- The reward regression `q(s, a) = E[R | S = s, A = a] = r(s, a)` (`nuis_qW`). -/
def qW (s a : Bool) : ℝ := rW s a

/-- `g = v/fS`, with `v(s) = Σ_a π^e(a | s) r(s, a)` the value function (`nuis_gW`). -/
def gW : Bool → ℝ
  | true => 33 / 16
  | false => 21 / 8

/-- The state regression `m(s) = E[R | S = s]` (`state_regression`), used by the
"regression on the state only" mutant. -/
def mSW : Bool → ℝ
  | true => 9 / 4
  | false => 3 / 2

@[simp] theorem fSAW_tt : fSAW true true = 2 / 3 := rfl
@[simp] theorem fSAW_tf : fSAW true false = 2 := rfl
@[simp] theorem fSAW_ft : fSAW false true = 2 / 3 := rfl
@[simp] theorem fSAW_ff : fSAW false false = 2 / 3 := rfl
@[simp] theorem fSW_t : fSW true = 4 / 3 := rfl
@[simp] theorem fSW_f : fSW false = 2 / 3 := rfl
@[simp] theorem peW_tt : peW true true = 3 / 2 := rfl
@[simp] theorem peW_ft : peW false true = 1 / 2 := rfl
@[simp] theorem peW_tf : peW true false = 1 / 2 := rfl
@[simp] theorem peW_ff : peW false false = 3 / 2 := rfl
@[simp] theorem rW_tt : rW true true = 3 := rfl
@[simp] theorem rW_tf : rW true false = 2 := rfl
@[simp] theorem rW_ft : rW false true = 1 := rfl
@[simp] theorem rW_ff : rW false false = 2 := rfl
@[simp] theorem qW_eq (s a : Bool) : qW s a = rW s a := rfl
@[simp] theorem gW_t : gW true = 33 / 16 := rfl
@[simp] theorem gW_f : gW false = 21 / 8 := rfl
@[simp] theorem mSW_t : mSW true = 9 / 4 := rfl
@[simp] theorem mSW_f : mSW false = 3 / 2 := rfl

theorem fSAW_pos (s a : Bool) : 0 < fSAW s a := by
  cases s <;> cases a <;> norm_num

theorem fSAW_nonneg (s a : Bool) : 0 ≤ fSAW s a := (fSAW_pos s a).le

theorem peW_nonneg (a s : Bool) : 0 ≤ peW a s := by
  cases a <;> cases s <;> norm_num

/-- **The state marginal is the marginal of the joint density** (the `marginal`
field): `fS(s) = ∫ fSA(s, a) dμA(a)`. -/
theorem fSW_marginal (s : Bool) : fSW s = ∫ a, fSAW s a ∂unif2 := by
  rw [integral_unif2]
  cases s <;> norm_num

/-! ## §W3 The law of `(S, A)` and the sample space -/

/-- The law of `(S, A)`: density `fSAW` with respect to `unif2 ⊗ unif2`. -/
def QW : Measure (Bool × Bool) :=
  (unif2.prod unif2).withDensity (fun p => ENNReal.ofReal (fSAW p.1 p.2))

theorem unif2_prod_singleton (s a : Bool) :
    (unif2.prod unif2) {(s, a)} = ENNReal.ofReal (1 / 4) := by
  rw [← Set.singleton_prod_singleton, Measure.prod_prod, unif2_singleton, unif2_singleton,
    ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 2)]
  norm_num

theorem QW_singleton (s a : Bool) : QW {(s, a)} = ENNReal.ofReal (fSAW s a / 4) := by
  rw [QW, withDensity_apply _ (measurableSet_singleton _), lintegral_singleton,
    unif2_prod_singleton]
  dsimp only
  rw [← ENNReal.ofReal_mul (fSAW_nonneg s a)]
  congr 1
  ring

instance QW_isProb : IsProbabilityMeasure QW := by
  constructor
  rw [← Finset.coe_univ, ← sum_measure_singleton, Fintype.sum_prod_type, Fintype.sum_bool,
    Fintype.sum_bool, Fintype.sum_bool, QW_singleton, QW_singleton, QW_singleton,
    QW_singleton, ← ENNReal.ofReal_add, ← ENNReal.ofReal_add, ← ENNReal.ofReal_add]
  all_goals norm_num

/-- The sample space `((S, A), V)`: eight atoms. -/
abbrev ΩW := (Bool × Bool) × Bool

/-- `(S, A) ~ QW`, independent of the fair sign `V ~ unif2`. -/
def PW : Measure ΩW := QW.prod unif2

instance PW_isProb : IsProbabilityMeasure PW := by
  unfold PW
  infer_instance

theorem PW_singleton (s a v : Bool) : PW {((s, a), v)} = ENNReal.ofReal (fSAW s a / 8) := by
  rw [← Set.singleton_prod_singleton, PW, Measure.prod_prod, QW_singleton, unif2_singleton,
    ← ENNReal.ofReal_mul (div_nonneg (fSAW_nonneg s a) (by norm_num : (0 : ℝ) ≤ 4))]
  congr 1
  ring

theorem PW_real_singleton' (s a v : Bool) : PW.real {((s, a), v)} = fSAW s a / 8 := by
  rw [measureReal_def, PW_singleton,
    ENNReal.toReal_ofReal (div_nonneg (fSAW_nonneg s a) (by norm_num : (0 : ℝ) ≤ 8))]

theorem PW_real_singleton (x : ΩW) : PW.real {x} = fSAW x.1.1 x.1.2 / 8 := by
  obtain ⟨⟨s, a⟩, v⟩ := x
  exact PW_real_singleton' s a v

/-- Every atom has positive probability. -/
theorem PW_singleton_ne_zero (x : ΩW) : PW {x} ≠ 0 := by
  obtain ⟨⟨s, a⟩, v⟩ := x
  rw [PW_singleton, ne_eq, ENNReal.ofReal_eq_zero, not_le]
  exact div_pos (fSAW_pos s a) (by norm_num)

/-- **Integration at the witness** is a finite sum over the eight atoms. -/
theorem integral_atom (f : ΩW → ℝ) :
    ∫ ω, f ω ∂PW = ∑ s : Bool, ∑ a : Bool, ∑ v : Bool, fSAW s a / 8 * f ((s, a), v) := by
  rw [integral_fintype Integrable.of_finite]
  simp only [Fintype.sum_prod_type, PW_real_singleton, smul_eq_mul]

/-- An almost-sure property holds at EVERY atom (each has positive mass). -/
theorem holds_at_atom {p : ΩW → Prop} (h : ∀ᵐ ω ∂PW, p ω) (x : ΩW) : p x := by
  by_contra hx
  refine PW_singleton_ne_zero x (measure_mono_null (fun y hy => ?_) (ae_iff.1 h))
  rw [Set.mem_singleton_iff.1 hy]
  exact hx

theorem eq_at_atom {f g : ΩW → ℝ} (h : f =ᵐ[PW] g) (x : ΩW) : f x = g x := holds_at_atom h x

/-- A function that differs from `c` at one atom is not almost surely `c`. -/
theorem not_ae_eq_const_of_atom {f : ΩW → ℝ} {c : ℝ} (x : ΩW) (hx : f x ≠ c) :
    ¬ f =ᵐ[PW] fun _ => c := fun h => hx (eq_at_atom h x)

/-! ## §W4 The observation and the σ-algebras -/

/-- The initial state `S`. -/
def SW (ω : ΩW) : Bool := ω.1.1

/-- The action `A`. -/
def AW (ω : ΩW) : Bool := ω.1.2

/-- The reward `R = r(S, A) + sgn V`: bounded, and NOT a function of `(S, A)`. -/
def RW (ω : ΩW) : ℝ := rW (SW ω) (AW ω) + sgn ω.2

/-- The weight `W = pe·fS/fSA` at the witness (the prelude's `weight`). -/
def WW : ΩW → ℝ := weight peW fSW fSAW SW AW

@[simp] theorem SW_mk (s a v : Bool) : SW ((s, a), v) = s := rfl
@[simp] theorem AW_mk (s a v : Bool) : AW ((s, a), v) = a := rfl
@[simp] theorem RW_mk (s a v : Bool) : RW ((s, a), v) = rW s a + sgn v := rfl
@[simp] theorem WW_mk (s a v : Bool) :
    WW ((s, a), v) = peW a s * fSW s / fSAW s a := rfl

theorem RW_bounds (ω : ΩW) : 0 ≤ RW ω ∧ RW ω ≤ 4 := by
  obtain ⟨⟨s, a⟩, v⟩ := ω
  cases s <;> cases a <;> cases v <;> norm_num

/-- The ambient σ-algebra, NAMED (see `ModifiedTreatmentPolicyMeanWitness.lean` for why
`inferInstance` must not appear under a binder of class type). -/
@[reducible] def mFull : MeasurableSpace ΩW := inferInstance

/-- `σ(S, A)`. -/
@[reducible] def sSAW : MeasurableSpace ΩW :=
  MeasurableSpace.comap Prod.fst (inferInstance : MeasurableSpace (Bool × Bool))

/-- `σ(S)`. -/
@[reducible] def sSW : MeasurableSpace ΩW :=
  MeasurableSpace.comap SW (inferInstance : MeasurableSpace Bool)

theorem sSAW_le : sSAW ≤ mFull := measurable_fst.comap_le

theorem measurable_fst_sSAW : Measurable[sSAW] (Prod.fst : ΩW → Bool × Bool) :=
  measurable_iff_comap_le.mpr le_rfl

theorem SW_meas_sS : Measurable[sSW] SW := measurable_iff_comap_le.mpr le_rfl

theorem SW_meas_sSA : Measurable[sSAW] SW := measurable_fst.comp measurable_fst_sSAW

theorem AW_meas_sSA : Measurable[sSAW] AW := measurable_snd.comp measurable_fst_sSAW

theorem sSW_le_sSAW : sSW ≤ sSAW := SW_meas_sSA.comap_le

theorem sSW_le : sSW ≤ mFull := sSW_le_sSAW.trans sSAW_le

/-! ## §W5 Conditional expectations at the witness, fibre by fibre -/

/-- **Conditioning on σ(S, A)**: if, in every cell `(s, a)`, the noise average of `F`
is `G(s, a)`, then `E[F | σ(S, A)] = G(S, A)`. -/
theorem condExp_SA_of_fibre (F : ΩW → ℝ) (G : Bool → Bool → ℝ)
    (hfib : ∀ s a, F ((s, a), true) + F ((s, a), false) = 2 * G s a) :
    PW[F | sSAW] =ᵐ[PW] fun ω => G (SW ω) (AW ω) := by
  have hGm : Measurable[sSAW] (fun ω : ΩW => G (SW ω) (AW ω)) :=
    (Measurable.of_discrete (f := Function.uncurry G)).comp (SW_meas_sSA.prodMk AW_meas_sSA)
  refine (ae_eq_condExp_of_forall_setIntegral_eq sSAW_le Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete, integral_atom, integral_atom]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ => ?_
  by_cases hB : (s, a) ∈ B
  · simp only [Set.indicator_of_mem, Set.mem_preimage, hB, SW_mk, AW_mk, Fintype.sum_bool]
    linear_combination (-(fSAW s a / 8)) * hfib s a
  · simp only [Set.indicator_of_notMem, Set.mem_preimage, hB, not_false_eq_true,
      Fintype.sum_bool, mul_zero, add_zero]

/-- **Conditioning on σ(S)**: if, in every state `s`, the `fSA`-weighted average of `F`
over the action and the noise is `G(s)`, then `E[F | σ(S)] = G(S)`. -/
theorem condExp_S_of_fibre (F : ΩW → ℝ) (G : Bool → ℝ)
    (hfib : ∀ s, fSAW s true * (F ((s, true), true) + F ((s, true), false))
        + fSAW s false * (F ((s, false), true) + F ((s, false), false))
        = 2 * (fSAW s true + fSAW s false) * G s) :
    PW[F | sSW] =ᵐ[PW] fun ω => G (SW ω) := by
  have hGm : Measurable[sSW] (fun ω : ΩW => G (SW ω)) :=
    (Measurable.of_discrete (f := G)).comp SW_meas_sS
  refine (ae_eq_condExp_of_forall_setIntegral_eq sSW_le Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨u, -, rfl⟩ := ht
  rw [← integral_indicator MeasurableSet.of_discrete,
    ← integral_indicator MeasurableSet.of_discrete, integral_atom, integral_atom]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hs : s ∈ u
  · simp only [Set.indicator_of_mem, Set.mem_preimage, hs, SW_mk, Fintype.sum_bool]
    linear_combination (-(1 / 8 : ℝ)) * hfib s
  · simp only [Set.indicator_of_notMem, Set.mem_preimage, hs, SW_mk, not_false_eq_true,
      Fintype.sum_bool, mul_zero, add_zero]

/-- **The reward regression** `E[R | σ(S, A)] = q(S, A)`: the sign averages out. -/
theorem nuis_qW : PW[RW | sSAW] =ᵐ[PW] fun ω => qW (SW ω) (AW ω) :=
  condExp_SA_of_fibre RW qW fun s a => by
    simp only [RW_mk, sgn_true, sgn_false, qW_eq]
    ring

/-- **The value function** `E[W·R | σ(S)] = fS(S)·g(S) = v(S)`. -/
theorem nuis_gW : PW[fun ω => weight peW fSW fSAW SW AW ω * RW ω | sSW]
    =ᵐ[PW] fun ω => fSW (SW ω) * gW (SW ω) :=
  condExp_S_of_fibre _ (fun s => fSW s * gW s) fun s => by
    cases s <;> norm_num [weight]

/-- **The state regression** `E[R | σ(S)] = m(S)`, with `m(T) = 9/4`, `m(F) = 3/2`: the
`m` of the "regression on the state only" mutant is the true one. -/
theorem state_regression : PW[RW | sSW] =ᵐ[PW] fun ω => mSW (SW ω) :=
  condExp_S_of_fibre RW mSW fun s => by
    cases s <;> norm_num

/-! ## §W6 Every field of `PolicyValueLaw`, at the witness -/

/-- `(S, A) = Prod.fst`, whose law under `PW = QW ⊗ unif2` is `QW`. -/
theorem PW_law : PW.map (fun ω => (SW ω, AW ω))
    = (unif2.prod unif2).withDensity (fun p => ENNReal.ofReal (fSAW p.1 p.2)) := by
  have hfun : (fun ω : ΩW => (SW ω, AW ω)) = Prod.fst := rfl
  rw [hfun, PW, Measure.map_fst_prod, measure_univ, one_smul]
  rfl

/-- **Kallus and Uehara's Assumption 1 at the witness**, in the prelude's form, with
`C = 3`. -/
theorem dom_bound (s a : Bool) : |peW a s| * fSW s ≤ 3 * fSAW s a := by
  rw [abs_of_nonneg (peW_nonneg a s)]
  cases s <;> cases a <;> norm_num

/-- Kallus and Uehara's Assumption 1 in its printed form at the witness:
`0 ≤ η₀ ≤ 3`, written `0 ≤ pe·fS ≤ 3·fSA`. -/
theorem dom_printed (s a : Bool) :
    0 ≤ peW a s * fSW s ∧ peW a s * fSW s ≤ 3 * fSAW s a := by
  cases s <;> cases a <;> norm_num

/-- **The premise set of the prelude is inhabited.** Every field of `PolicyValueLaw`
holds at the eight-atom law. -/
theorem witness_policyValueLaw :
    PolicyValueLaw sSAW sSW PW unif2 unif2 SW AW RW fSAW fSW peW qW gW where
  sSA_le := sSAW_le
  sS_le := sSW_le_sSAW
  S_meas := SW_meas_sS
  A_meas := AW_meas_sSA
  fSA_meas := Measurable.of_discrete
  fS_meas := Measurable.of_discrete
  pe_meas := Measurable.of_discrete
  q_meas := Measurable.of_discrete
  fSA_nonneg := fSAW_nonneg
  marginal := fSW_marginal
  law := PW_law
  dom := ⟨3, dom_printed⟩
  R_meas := Measurable.of_discrete.aestronglyMeasurable
  R_bdd := ⟨4, Filter.Eventually.of_forall fun ω => RW_bounds ω⟩
  nuis_q := nuis_qW
  nuis_g := nuis_gW

/-- **Kallus and Uehara's assumptions in their PRINTED form, at the witness.**
Assumption 1 (sequential overlap): `0 ≤ η₀ ≤ C`, written without dividing as
`0 ≤ pe·fS ≤ C·fSA`, with `C = 3`; Assumption 2 (bounded rewards): `0 ≤ R ≤ R_max`
EVERYWHERE, with `R_max = 4`; and `π^e` is a policy: its density with respect to `μA`
is nonnegative and integrates to one in every state. -/
theorem witness_kallus_uehara :
    (∃ C : ℝ, ∀ s a, 0 ≤ peW a s * fSW s ∧ peW a s * fSW s ≤ C * fSAW s a)
      ∧ (∃ Rmax : ℝ, ∀ ω, 0 ≤ RW ω ∧ RW ω ≤ Rmax)
      ∧ (∀ s, ∫ a, peW a s ∂unif2 = 1)
      ∧ (∀ a s, 0 ≤ peW a s) := by
  refine ⟨⟨3, fun s a => ?_⟩, ⟨4, RW_bounds⟩, fun s => ?_, peW_nonneg⟩
  · cases s <;> cases a <;> norm_num
  · rw [integral_unif2]
    cases s <;> norm_num

/-- The behaviour policy is a policy too: `π^b(· | s) = fSA(s, ·)/fS(s)` integrates to
one against `μA` in every state. -/
theorem behaviour_is_policy (s : Bool) : ∫ a, fSAW s a / fSW s ∂unif2 = 1 := by
  rw [integral_unif2]
  cases s <;> norm_num

/-! ## §W7 Non-degeneracy -/

/-- **The two conditioning σ-algebras are strictly intermediate.** σ(S, A) sees the
action and not the noise; σ(S) sees the state and not the action. -/
theorem sigma_strictly_intermediate :
    (MeasurableSet[sSAW] {ω : ΩW | ω.1.2 = true}
        ∧ ¬ MeasurableSet[sSAW] {ω : ΩW | ω.2 = true})
      ∧ (MeasurableSet[sSW] {ω : ΩW | ω.1.1 = true}
        ∧ ¬ MeasurableSet[sSW] {ω : ΩW | ω.1.2 = true}) := by
  refine ⟨⟨⟨{p : Bool × Bool | p.2 = true}, MeasurableSet.of_discrete, rfl⟩, ?_⟩,
    ⟨⟨{true}, MeasurableSet.of_discrete, ?_⟩, ?_⟩⟩
  · rintro ⟨u, -, hu⟩
    have h1 : (((true, true), true) : ΩW) ∈ Prod.fst ⁻¹' u := by
      rw [hu]; simp
    have h2 : (((true, true), false) : ΩW) ∉ Prod.fst ⁻¹' u := by
      rw [hu]; simp
    exact h2 h1
  · ext ω
    simp [SW]
  · rintro ⟨u, -, hu⟩
    have h1 : (((true, true), true) : ΩW) ∈ SW ⁻¹' u := by
      rw [hu]; simp
    have h2 : (((true, false), true) : ΩW) ∉ SW ⁻¹' u := by
      rw [hu]; simp
    exact h2 h1

/-- **The behaviour policy depends on the state**: `π^b(T | T) = 1/4` but
`π^b(T | F) = 1/2` (densities `1/2` and `1` with respect to `μA`). -/
theorem behaviour_depends_on_state :
    ∃ a : Bool, fSAW true a / fSW true ≠ fSAW false a / fSW false :=
  ⟨true, by norm_num⟩

/-- **The evaluation policy is genuine**: stochastic (`0 < π^e < 1`), state dependent,
and different from the behaviour policy. -/
theorem evaluation_policy_genuine :
    (∀ a s, 0 < peW a s ∧ peW a s < 2)
      ∧ peW true true ≠ peW true false
      ∧ peW true true ≠ fSAW true true / fSW true := by
  refine ⟨fun a s => ?_, by norm_num, by norm_num⟩
  cases a <;> cases s <;> norm_num

/-- **The weight is not almost surely constant**: `W = 3` on `(T, T)` and `1/3` on
`(T, F)`. -/
theorem weightW_not_ae_const :
    ¬ ∃ k : ℝ, weight peW fSW fSAW SW AW =ᵐ[PW] fun _ => k := by
  rintro ⟨k, hk⟩
  have h1 := eq_at_atom hk ((true, true), true)
  have h2 := eq_at_atom hk ((true, false), true)
  norm_num [weight] at h1 h2
  linarith

/-- **The weight is neither `π^e` nor `1/π^b`** (both differ from `W` at `(T, T)`). -/
theorem weightW_ne_pe_and_inv_pib :
    weight peW fSW fSAW SW AW ((true, true), true) ≠ peW true true
      ∧ weight peW fSW fSAW SW AW ((true, true), true) ≠ fSW true / fSAW true true := by
  constructor <;> norm_num [weight]

/-- **The value term is not almost surely constant**: `v(T) = 11/4`, `v(F) = 7/4`. -/
theorem valueW_not_ae_const :
    ¬ ∃ k : ℝ, (fun ω => fSW (SW ω) * gW (SW ω)) =ᵐ[PW] fun _ => k := by
  rintro ⟨k, hk⟩
  have h1 := eq_at_atom hk ((true, true), true)
  have h2 := eq_at_atom hk ((false, true), true)
  norm_num at h1 h2
  linarith

/-- **The reward is stochastic given `(S, A)`**: `R − q(S, A) = sgn V` is not a.s. 0. -/
theorem reward_stochastic : ¬ (fun ω => RW ω - qW (SW ω) (AW ω)) =ᵐ[PW] 0 := by
  intro h
  have h1 := eq_at_atom h ((true, true), true)
  norm_num at h1

/-- **The policy value at the witness**: `θ = 29/12`. -/
theorem targetW_eq : target PW peW fSW fSAW SW AW RW = 29 / 12 := by
  rw [target, integral_atom]
  simp only [Fintype.sum_bool, RW_mk, SW_mk, AW_mk, sgn_true, sgn_false]
  norm_num

/-- **The estimand is not zero.** -/
theorem targetW_ne_zero : target PW peW fSW fSAW SW AW RW ≠ 0 := by
  rw [targetW_eq]; norm_num

/-- **The candidate is not almost surely zero**: at the atom `((T, T), +)` it is
`3·1 + 11/4 − 29/12 = 10/3`. -/
theorem candidateW_not_ae_zero :
    ¬ candidateRaw peW fSW fSAW qW gW SW AW RW (target PW peW fSW fSAW SW AW RW) =ᵐ[PW] 0 := by
  intro h
  have h1 := eq_at_atom h ((true, true), true)
  rw [targetW_eq] at h1
  norm_num [candidateRaw, hRepr, weight] at h1

/-- **The bundled non-vacuity statement.** The eight-atom law satisfies every field of
`PolicyValueLaw`, Kallus and Uehara's Assumptions 1 and 2 hold in their printed form
(with `π^e` a policy), the two conditioning σ-algebras are strictly intermediate, the
behaviour policy depends on the state, the weight and the value term are not a.s.
constant, the reward is stochastic given `(S, A)`, the estimand is not zero and the
candidate is not a.s. zero; moreover the behaviour policy is a policy, the evaluation
policy is stochastic, state dependent and not the behaviour policy, and the weight is
neither `π^e` nor `1/π^b`. -/
theorem hypotheses_satisfiable :
    PolicyValueLaw sSAW sSW PW unif2 unif2 SW AW RW fSAW fSW peW qW gW
      ∧ ((∃ C : ℝ, ∀ s a, 0 ≤ peW a s * fSW s ∧ peW a s * fSW s ≤ C * fSAW s a)
          ∧ (∃ Rmax : ℝ, ∀ ω, 0 ≤ RW ω ∧ RW ω ≤ Rmax)
          ∧ (∀ s, ∫ a, peW a s ∂unif2 = 1)
          ∧ (∀ a s, 0 ≤ peW a s))
      ∧ ((MeasurableSet[sSAW] {ω : ΩW | ω.1.2 = true}
            ∧ ¬ MeasurableSet[sSAW] {ω : ΩW | ω.2 = true})
          ∧ (MeasurableSet[sSW] {ω : ΩW | ω.1.1 = true}
            ∧ ¬ MeasurableSet[sSW] {ω : ΩW | ω.1.2 = true}))
      ∧ (∃ a : Bool, fSAW true a / fSW true ≠ fSAW false a / fSW false)
      ∧ (¬ ∃ k : ℝ, weight peW fSW fSAW SW AW =ᵐ[PW] fun _ => k)
      ∧ (¬ ∃ k : ℝ, (fun ω => fSW (SW ω) * gW (SW ω)) =ᵐ[PW] fun _ => k)
      ∧ ¬ (fun ω => RW ω - qW (SW ω) (AW ω)) =ᵐ[PW] 0
      ∧ target PW peW fSW fSAW SW AW RW ≠ 0
      ∧ ¬ candidateRaw peW fSW fSAW qW gW SW AW RW (target PW peW fSW fSAW SW AW RW)
          =ᵐ[PW] 0
      ∧ (∀ s, ∫ a, fSAW s a / fSW s ∂unif2 = 1)
      ∧ ((∀ a s, 0 < peW a s ∧ peW a s < 2)
          ∧ peW true true ≠ peW true false
          ∧ peW true true ≠ fSAW true true / fSW true)
      ∧ (weight peW fSW fSAW SW AW ((true, true), true) ≠ peW true true
          ∧ weight peW fSW fSAW SW AW ((true, true), true) ≠ fSW true / fSAW true true) :=
  ⟨witness_policyValueLaw, witness_kallus_uehara, sigma_strictly_intermediate,
    behaviour_depends_on_state, weightW_not_ae_const, valueW_not_ae_const,
    reward_stochastic, targetW_ne_zero, candidateW_not_ae_zero, behaviour_is_policy,
    evaluation_policy_genuine, weightW_ne_pe_and_inv_pib⟩

/-! ## §M The audit mutants fail at the witness -/

/-- **A generic refutation** (as in `StochasticDoseResponseWitness.lean`). If a mutant
`φ` differs from the representer `K` by `g + k` with `g ∈ L²`, `E[g] = c` and `g` NOT
a.s. equal to `c`, then `φ` does not represent `K` on mean-zero scores: the score
`s = g − c` gives `∫ (K − φ) s = ∫ (g − c)² > 0`. -/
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

/-- The policy value at the witness, `θ = target …` (the prelude's lowered IPW
integral). -/
def θW : ℝ := target PW peW fSW fSAW SW AW RW

theorem θW_eq : θW = 29 / 12 := targetW_eq

/-- Mutant 1, **dropped residual**: `fS(S)·g(S) − θ`. -/
def droppedResidualW (ω : ΩW) : ℝ := fSW (SW ω) * gW (SW ω) - θW

/-- Mutant 2, **IPW only**: `W·R − θ`. -/
def ipwOnlyW (ω : ΩW) : ℝ := WW ω * RW ω - θW

/-- Mutant 3, **`π^e` alone** in place of `W`: `pe(A, S)·(R − q) + fS g − θ`. -/
def piEAloneW (ω : ΩW) : ℝ :=
  peW (AW ω) (SW ω) * (RW ω - qW (SW ω) (AW ω)) + fSW (SW ω) * gW (SW ω) - θW

/-- Mutant 4, **`1/π^b` alone** in place of `W`: `(fS/fSA)·(R − q) + fS g − θ`. -/
def invPiBAloneW (ω : ΩW) : ℝ :=
  fSW (SW ω) / fSAW (SW ω) (AW ω) * (RW ω - qW (SW ω) (AW ω)) + fSW (SW ω) * gW (SW ω) - θW

/-- Mutant 5, **no centring**: `W·(R − q) + fS g`. -/
def noCentringW (ω : ΩW) : ℝ := WW ω * (RW ω - qW (SW ω) (AW ω)) + fSW (SW ω) * gW (SW ω)

/-- Mutant 6, **double centring**: `W·(R − q) + fS g − 2θ`. -/
def doubleCentringW (ω : ΩW) : ℝ :=
  WW ω * (RW ω - qW (SW ω) (AW ω)) + fSW (SW ω) * gW (SW ω) - 2 * θW

/-- Mutant 7, **known initial law** (the value term and the centring dropped):
`W·(R − q)`. -/
def knownInitialLawW (ω : ΩW) : ℝ := WW ω * (RW ω - qW (SW ω) (AW ω))

/-- Mutant 8, **regression on the state only**: `W·(R − m(S)) + fS g − θ`, with
`m(s) = E[R | S = s]` (`state_regression`). -/
def regressionOnStateW (ω : ΩW) : ℝ :=
  WW ω * (RW ω - mSW (SW ω)) + fSW (SW ω) * gW (SW ω) - θW

/-- Mutant 1 is mean zero (centring cannot catch it) ... -/
theorem dropped_residual_mean_zero : ∫ ω, droppedResidualW ω ∂PW = 0 := by
  rw [integral_atom]
  simp only [droppedResidualW, θW_eq, Fintype.sum_bool, SW_mk]
  norm_num

/-- ... and **fails representation**: `K − φ = W·(R − q) + θ`, and `W·(R − q)` is not
a.s. zero. -/
theorem dropped_residual_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, droppedResidualW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW := by
  refine mutant_fails (P := PW) (g := fun ω => WW ω * (RW ω - qW (SW ω) (AW ω))) (c := 0)
    (k := θW) MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete ?_ ?_ ?_
  · rw [integral_atom]
    simp only [Fintype.sum_bool, WW_mk, RW_mk, SW_mk, AW_mk, sgn_true, sgn_false, qW_eq]
    norm_num
  · intro ω
    simp only [hRepr, droppedResidualW, WW]
    ring
  · refine not_ae_eq_const_of_atom ((true, true), true) ?_
    norm_num

/-- Mutant 2 is mean zero ... -/
theorem ipw_only_mean_zero : ∫ ω, ipwOnlyW ω ∂PW = 0 := by
  rw [integral_atom]
  simp only [ipwOnlyW, θW_eq, Fintype.sum_bool, WW_mk, RW_mk, sgn_true, sgn_false]
  norm_num

/-- ... and **fails representation**: `K − φ = (fS g − W q) + θ`, and `fS g − W q` is
not a.s. zero (it is `11/4 − 9` at `(T, T)`). -/
theorem ipw_only_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, ipwOnlyW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW := by
  refine mutant_fails (P := PW)
    (g := fun ω => fSW (SW ω) * gW (SW ω) - WW ω * qW (SW ω) (AW ω)) (c := 0)
    (k := θW) MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete ?_ ?_ ?_
  · rw [integral_atom]
    simp only [Fintype.sum_bool, WW_mk, SW_mk, AW_mk, qW_eq]
    norm_num
  · intro ω
    simp only [hRepr, ipwOnlyW, WW]
    ring
  · refine not_ae_eq_const_of_atom ((true, true), true) ?_
    norm_num

/-- Mutant 3 is mean zero ... -/
theorem pi_e_alone_mean_zero : ∫ ω, piEAloneW ω ∂PW = 0 := by
  rw [integral_atom]
  simp only [piEAloneW, θW_eq, Fintype.sum_bool, RW_mk, SW_mk, AW_mk, sgn_true, sgn_false,
    qW_eq]
  norm_num

/-- ... and **fails representation**: `K − φ = (W − pe)·(R − q) + θ`, and
`(W − pe)·(R − q)` is not a.s. zero. -/
theorem pi_e_alone_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, piEAloneW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW := by
  refine mutant_fails (P := PW)
    (g := fun ω => (WW ω - peW (AW ω) (SW ω)) * (RW ω - qW (SW ω) (AW ω))) (c := 0)
    (k := θW) MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete ?_ ?_ ?_
  · rw [integral_atom]
    simp only [Fintype.sum_bool, WW_mk, RW_mk, SW_mk, AW_mk, sgn_true, sgn_false, qW_eq]
    norm_num
  · intro ω
    simp only [hRepr, piEAloneW, WW]
    ring
  · refine not_ae_eq_const_of_atom ((true, true), true) ?_
    norm_num

/-- Mutant 4 is mean zero ... -/
theorem inv_pi_b_alone_mean_zero : ∫ ω, invPiBAloneW ω ∂PW = 0 := by
  rw [integral_atom]
  simp only [invPiBAloneW, θW_eq, Fintype.sum_bool, RW_mk, SW_mk, AW_mk, sgn_true,
    sgn_false, qW_eq]
  norm_num

/-- ... and **fails representation**: `K − φ = (W − fS/fSA)·(R − q) + θ`, and
`(W − fS/fSA)·(R − q)` is not a.s. zero. -/
theorem inv_pi_b_alone_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, invPiBAloneW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW := by
  refine mutant_fails (P := PW)
    (g := fun ω => (WW ω - fSW (SW ω) / fSAW (SW ω) (AW ω)) * (RW ω - qW (SW ω) (AW ω)))
    (c := 0) (k := θW) MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete ?_ ?_ ?_
  · rw [integral_atom]
    simp only [Fintype.sum_bool, WW_mk, RW_mk, SW_mk, AW_mk, sgn_true, sgn_false, qW_eq]
    norm_num
  · intro ω
    simp only [hRepr, invPiBAloneW, WW]
    ring
  · refine not_ae_eq_const_of_atom ((true, true), true) ?_
    norm_num

/-- **Mutant 5 (no centring) is not mean zero**: its mean is `θ = 29/12`. (It differs
from the representer by nothing, so only the centring check catches it.) -/
theorem no_centring_fails : ∫ ω, noCentringW ω ∂PW ≠ 0 := by
  rw [integral_atom]
  simp only [noCentringW, Fintype.sum_bool, WW_mk, RW_mk, SW_mk, AW_mk, sgn_true,
    sgn_false, qW_eq]
  norm_num

/-- **Mutant 6 (double centring) is not mean zero**: its mean is `−θ = −29/12`. -/
theorem double_centring_fails : ∫ ω, doubleCentringW ω ∂PW ≠ 0 := by
  rw [integral_atom]
  simp only [doubleCentringW, θW_eq, Fintype.sum_bool, WW_mk, RW_mk, SW_mk, AW_mk, sgn_true,
    sgn_false, qW_eq]
  norm_num

/-- Mutant 7 is mean zero ... -/
theorem known_initial_law_mean_zero : ∫ ω, knownInitialLawW ω ∂PW = 0 := by
  rw [integral_atom]
  simp only [knownInitialLawW, Fintype.sum_bool, WW_mk, RW_mk, SW_mk, AW_mk, sgn_true,
    sgn_false, qW_eq]
  norm_num

/-- ... and **fails representation**: `K − φ = fS(S)·g(S)`, whose mean is `θ` and which
is not a.s. `θ` (`11/4 ≠ 29/12` at `S = T`): with an UNKNOWN initial law the value term
is part of the influence function. -/
theorem known_initial_law_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, knownInitialLawW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW := by
  refine mutant_fails (P := PW) (g := fun ω => fSW (SW ω) * gW (SW ω)) (c := θW) (k := 0)
    MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete ?_ ?_ ?_
  · rw [θW_eq, integral_atom]
    simp only [Fintype.sum_bool, SW_mk]
    norm_num
  · intro ω
    simp only [hRepr, knownInitialLawW, WW]
    ring
  · refine not_ae_eq_const_of_atom ((true, true), true) ?_
    rw [θW_eq]
    norm_num

/-- **Mutant 8 (regression on the state only) is not mean zero** (its mean is
`θ − E[R] = 29/12 − 2 = 5/12`) **and fails representation**: `K − φ = W·(m(S) − q) + θ`,
and `W·(m(S) − q)` (mean `−5/12`) is not a.s. constant. -/
theorem regression_on_state_fails :
    ∫ ω, regressionOnStateW ω ∂PW ≠ 0
      ∧ ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
        ∫ ω, regressionOnStateW ω * s ω ∂PW
          = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW := by
  constructor
  · rw [integral_atom]
    simp only [regressionOnStateW, θW_eq, Fintype.sum_bool, WW_mk, RW_mk, SW_mk, sgn_true,
      sgn_false]
    norm_num
  · refine mutant_fails (P := PW)
      (g := fun ω => WW ω * (mSW (SW ω) - qW (SW ω) (AW ω))) (c := -5 / 12) (k := θW)
      MemLp.of_discrete MemLp.of_discrete MemLp.of_discrete ?_ ?_ ?_
    · rw [integral_atom]
      simp only [Fintype.sum_bool, WW_mk, SW_mk, AW_mk, qW_eq]
      norm_num
    · intro ω
      simp only [hRepr, regressionOnStateW, WW]
      ring
    · refine not_ae_eq_const_of_atom ((true, true), true) ?_
      norm_num

/-- **Five of the mutants are centred**: dropped residual, IPW only, `π^e` alone,
`1/π^b` alone and known initial law all have mean zero at the witness, so only the
representation check refutes them. -/
theorem centred_mutants_mean_zero :
    ∫ ω, droppedResidualW ω ∂PW = 0
      ∧ ∫ ω, ipwOnlyW ω ∂PW = 0
      ∧ ∫ ω, piEAloneW ω ∂PW = 0
      ∧ ∫ ω, invPiBAloneW ω ∂PW = 0
      ∧ ∫ ω, knownInitialLawW ω ∂PW = 0 :=
  ⟨dropped_residual_mean_zero, ipw_only_mean_zero, pi_e_alone_mean_zero,
    inv_pi_b_alone_mean_zero, known_initial_law_mean_zero⟩

/-- **The two centring mutants DO represent the compiled derivative**: no centring is
the representer itself, and double centring differs from it by the constant `2θ`, which
is orthogonal to every mean-zero score. So only the centring check catches them
(`no_centring_fails`, `double_centring_fails`). -/
theorem centring_mutants_represent :
    (∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, noCentringW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW)
    ∧ (∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, doubleCentringW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW) :=
  ⟨fun _ _ _ => rfl, witness_policyValueLaw.representation (2 * θW)⟩

/-- **The true candidate passes both checks** at the witness (from the prelude: it is
mean zero and represents the compiled derivative on every mean-zero `L²` score). The
audit is therefore sharp: it refutes the eight mutants and not the candidate. -/
theorem candidateW_passes :
    ∫ ω, candidateRaw peW fSW fSAW qW gW SW AW RW θW ω ∂PW = 0
      ∧ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
        ∫ ω, candidateRaw peW fSW fSAW qW gW SW AW RW θW ω * s ω ∂PW
          = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW :=
  ⟨witness_policyValueLaw.candidate_memLp_and_mean_zero.2,
    witness_policyValueLaw.representation θW⟩

/-- **The audit mutations, bundled.** (1) dropped residual, (2) IPW only, (3) `π^e`
alone, (4) `1/π^b` alone, (7) known initial law: mean zero but fail representation;
(5) no centring, (6) double centring: not mean zero; (8) regression on the state only:
not mean zero and fails representation. -/
theorem audit_mutations_fail :
    (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, droppedResidualW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW)
    ∧ (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, ipwOnlyW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW)
    ∧ (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, piEAloneW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW)
    ∧ (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, invPiBAloneW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW)
    ∧ ∫ ω, noCentringW ω ∂PW ≠ 0
    ∧ ∫ ω, doubleCentringW ω ∂PW ≠ 0
    ∧ (¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, knownInitialLawW ω * s ω ∂PW
        = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW)
    ∧ (∫ ω, regressionOnStateW ω ∂PW ≠ 0
      ∧ ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
        ∫ ω, regressionOnStateW ω * s ω ∂PW
          = ∫ ω, hRepr peW fSW fSAW qW gW SW AW RW ω * s ω ∂PW) :=
  ⟨dropped_residual_fails, ipw_only_fails, pi_e_alone_fails, inv_pi_b_alone_fails,
    no_centring_fails, double_centring_fails, known_initial_law_fails,
    regression_on_state_fails⟩

end

#print axioms witness_policyValueLaw
#print axioms witness_kallus_uehara
#print axioms hypotheses_satisfiable
#print axioms audit_mutations_fail

end AutoEIF.PolicyValueWitness
