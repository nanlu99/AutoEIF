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
