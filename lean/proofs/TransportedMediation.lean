/-
# The analytic core for the transported interventional mediation parameter

Rudolph, Williams & Díaz (2024), Theorem 2 (transported): for
`O = (S, W, A, Z, M, Y)` with a binary population indicator `S` (`1` the
source, `0` the target) and a binary treatment `A` (arms `a'`, `a*`),

    θ^T = E[ Σ_{z,m} b(a', z, m, W) q(z | a', W) p(m | a*, W) | S = 0 ],

with `b` the SOURCE population's outcome regression and every other law the
TARGET population's. The compiled derivative's representer is

    K = S 1{A=a'} w_Y (Y − B) + (1 − S) 1{A=a'} w_U (U − Ū)
        + (1 − S) 1{A=a*} w_V (V − Ū) + (1 − S)/P(S=0) · (Ū − θ^T),

`B = b(a', Z, M, W)`, `U = u(Z, W)`, `V = v(M, W)`, `Ū = ū(W)` (`= v̄(W)`, the same
double integral by Fubini, `TransportLaw.fubini`), with bounded weights `w_Y` (the
transport odds times Rudolph et al.'s `h_M`, over `P(S = 0) g(a' | W)`),
`w_U = 1/(P(S=0) g(a' | W))`,
`w_V = 1/(P(S=0) g(a* | W))`. θ^T is a ratio (an average GIVEN `S = 0`), so its
derivative carries the denominator's term `−(1 − S)/P(S = 0) · θ^T`: `K` already
has mean zero and IS the candidate.

## What is proved here

The weights enter only through measurability and boundedness; the regressions
only through their defining conditional expectations:

* `∫ S 1{A=a'} w_Y (Y − B) = 0` by `E[S 1{A=a'} Y | σ(S, A, Z, M, W)] = S 1{A=a'} B`
  (the source regression);
* `∫ (1 − S) 1{A=a'} w_U (U − Ū) = 0` by `E[(1 − S) 1{A=a'} U | σ(S, A, W)]
  = (1 − S) 1{A=a'} Ū` (ū's definition), and likewise for `V` on `1{A=a*}`, whose
  block is centred by `Ū` because `v̄ = ū`. That identity is DERIVED
  (`HeldDefinitions.fubini`, `TransportLaw.fubini`), not assumed: from Rudolph et al.'s
  definitions of `u, ū, v, v̄` as held iterated integrals of `b(a', ·, ·, w)` against
  the target-arm laws `κZ(w) = P(Z ∈ · | S = 0, A = a', W = w)` and
  `κM(w) = P(M ∈ · | S = 0, A = a*, W = w)`, and Fubini's integrability condition
  for `b(a', ·, ·, w)` on `κZ(w) ⊗ κM(w)`;
* `∫ (1 − S)/P(S=0) · (Ū − θ^T) = 0` by θ^T's identification formula
  `θ^T = E[(1 − S) Ū] / E[1 − S]`;
* so `K ∈ L²` with `∫ K = 0`, and `transported_mediation_isEIF` follows from
  StatLean's `EIF.candidate_isEIF_of_full_tangent`.

The sub-σ-algebras `u1`, `u2` and the kernels `κZ`, `κM` are arguments (intended:
`σ(S, A, W)`, `σ(S, A, Z, M, W)` and the two target-arm conditional laws);
quantifying over them only strengthens the statement.

## Scope -- `docs/trust-model.md`

Lean verification begins at the compiled derivative `K`; nothing here re-proves
that it is the Gâteaux derivative of `θ^T`. No hypothesis mentions an influence
function, a candidate, a tangent space or efficiency.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Integral.Prod

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.TransportedMediation

/-! ## §1 Generic analytic lemmas -/

-- Sub-σ-algebras are declared BEFORE the ambient `m₀`.
variable {Ω : Type*} {m u1 u2 m₀ : MeasurableSpace Ω}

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

/-- A bounded `m`-measurable weight times a residual centred given `m` is `L²`
and has mean zero. -/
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

/-- A 0/1-valued factor times an `L²` function is `L²`. -/
theorem memLp2_indicator_mul {P : Measure[m₀] Ω} {I U : Ω → ℝ}
    (hIm : AEStronglyMeasurable I P) (hI : ∀ ω, I ω = 0 ∨ I ω = 1)
    (hU : MemLp U 2 P) : MemLp (fun ω => I ω * U ω) 2 P :=
  memLp2_mul_of_bounded (C := 1) hIm (Filter.Eventually.of_forall fun ω => by
    rcases hI ω with h | h <;> simp [h]) hU

/-! ## §2 The objects -/

/-- `θ^T = E[(1 − S) Ū] / E[1 − S]`: the identification formula. -/
noncomputable def psi (P : Measure[m₀] Ω) (S Ub : Ω → ℝ) : ℝ :=
  (∫ ω, (1 - S ω) * Ub ω ∂P) / (∫ ω, (1 - S ω) ∂P)

/-- **The compiled derivative's representer** (Theorem 2). It has mean zero
already: the centring term is the derivative of θ^T's denominator `P(S = 0)`. -/
noncomputable def hRepr (P : Measure[m₀] Ω) (t1 : ℝ)
    (S IA1 IA0 wY Y B wU U Ub wV V : Ω → ℝ) : Ω → ℝ :=
  fun ω => S ω * IA1 ω * wY ω * (Y ω - B ω)
    + (1 - S ω) * IA1 ω * wU ω * (U ω - Ub ω)
    + (1 - S ω) * IA0 ω * wV ω * (V ω - Ub ω)
    + (1 - S ω) / (1 - t1) * (Ub ω - psi P S Ub)

/-- The four terms of the representer, each a weight times a residual (or the
centring term). -/
noncomputable def termY (S IA1 wY Y B : Ω → ℝ) : Ω → ℝ :=
  fun ω => wY ω * (S ω * IA1 ω * Y ω - S ω * IA1 ω * B ω)

noncomputable def termU (S IA1 wU U Ub : Ω → ℝ) : Ω → ℝ :=
  fun ω => wU ω * ((1 - S ω) * IA1 ω * U ω - (1 - S ω) * IA1 ω * Ub ω)

noncomputable def termV (S IA0 wV V Ub : Ω → ℝ) : Ω → ℝ :=
  fun ω => wV ω * ((1 - S ω) * IA0 ω * V ω - (1 - S ω) * IA0 ω * Ub ω)

noncomputable def termC (P : Measure[m₀] Ω) (t1 : ℝ) (S Ub : Ω → ℝ) : Ω → ℝ :=
  fun ω => (1 - S ω) / (1 - t1) * (Ub ω - psi P S Ub)

theorem hRepr_eq_terms (P : Measure[m₀] Ω) (t1 : ℝ) (S IA1 IA0 wY Y B wU U Ub wV V : Ω → ℝ) :
    hRepr P t1 S IA1 IA0 wY Y B wU U Ub wV V
      = fun ω => termY S IA1 wY Y B ω + termU S IA1 wU U Ub ω + termV S IA0 wV V Ub ω
        + termC P t1 S Ub ω := by
  funext ω
  simp only [hRepr, termY, termU, termV, termC]
  ring

/-! ## §3 The hypotheses -/

/-- **Rudolph et al.'s definitions of the held pseudo-outcomes and their target-arm
averages** (Rudolph, Williams & Díaz 2024, Theorem 2), for kernels `κZ w` (the law
of `Z` given `S = 0, A = a', W = w`) and `κM w` (the law of `M` given `S = 0, A = a*,
W = w`) and the source regression `b z m w = b(a', z, m, w)`:

    u(z, w) = ∫ b(a', z, m, w) κM(w)(dm),     ū(w) = ∫ u(z, w) κZ(w)(dz),
    v(m, w) = ∫ b(a', z, m, w) κZ(w)(dz),     v̄(w) = ∫ v(m, w) κM(w)(dm),

(`z`, respectively `m`, HELD), with Fubini's integrability condition on
`b(a', ·, ·, w)`. -/
structure HeldDefinitions {𝒵 ℳ 𝒲 : Type*} [MeasurableSpace 𝒵] [MeasurableSpace ℳ]
    (κZ : 𝒲 → Measure 𝒵) (κM : 𝒲 → Measure ℳ) (b : 𝒵 → ℳ → 𝒲 → ℝ) (u : 𝒵 → 𝒲 → ℝ)
    (ubar : 𝒲 → ℝ) (v : ℳ → 𝒲 → ℝ) (vbar : 𝒲 → ℝ) : Prop where
  /-- `κZ(w)` is a probability law (a conditional law of `Z`). -/
  kZ_prob : ∀ w, IsProbabilityMeasure (κZ w)
  /-- `κM(w)` is a probability law (a conditional law of `M`). -/
  kM_prob : ∀ w, IsProbabilityMeasure (κM w)
  /-- Fubini's condition: `b(a', ·, ·, w) ∈ L¹(κZ(w) ⊗ κM(w))`. -/
  b_int : ∀ w, Integrable (fun p : 𝒵 × ℳ => b p.1 p.2 w) ((κZ w).prod (κM w))
  /-- `u(z, w) = E[b(a', z, M, w) | S = 0, A = a*, W = w]`, `z` held. -/
  u_def : ∀ z w, u z w = ∫ x, b z x w ∂(κM w)
  /-- `ū(w) = E[u(Z, W) | S = 0, A = a', W = w]`. -/
  ubar_def : ∀ w, ubar w = ∫ z, u z w ∂(κZ w)
  /-- `v(m, w) = E[b(a', Z, m, w) | S = 0, A = a', W = w]`, `m` held. -/
  v_def : ∀ x w, v x w = ∫ z, b z x w ∂(κZ w)
  /-- `v̄(w) = E[v(M, W) | S = 0, A = a*, W = w]`. -/
  vbar_def : ∀ w, vbar w = ∫ x, v x w ∂(κM w)

/-- **Fubini: `v̄ = ū`**, from the definitions. Both are
`∫∫ b(a', z, m, w) κZ(w)(dz) κM(w)(dm)`, in the two orders. -/
theorem HeldDefinitions.fubini {𝒵 ℳ 𝒲 : Type*} [MeasurableSpace 𝒵] [MeasurableSpace ℳ]
    {κZ : 𝒲 → Measure 𝒵} {κM : 𝒲 → Measure ℳ} {b : 𝒵 → ℳ → 𝒲 → ℝ} {u : 𝒵 → 𝒲 → ℝ}
    {ubar : 𝒲 → ℝ} {v : ℳ → 𝒲 → ℝ} {vbar : 𝒲 → ℝ}
    (h : HeldDefinitions κZ κM b u ubar v vbar) (w : 𝒲) : vbar w = ubar w := by
  haveI := h.kZ_prob w
  haveI := h.kM_prob w
  rw [h.vbar_def, h.ubar_def]
  simp_rw [h.v_def, h.u_def]
  exact (integral_integral_swap (f := fun z x => b z x w) (h.b_int w)).symm

/-- `u1 = σ(S, A, W)`, `u2 = σ(S, A, Z, M, W)` are the intended instances.
`IA1 = 1{A = a'}`, `IA0 = 1{A = a*}`. `c, r, g, e` (the selection model
`P(S = 1 | a', Z, M, W)`, `P(Z | a', M, W, S = 0)`, `P(A = 1 | W, S = 0)`,
`P(A = 1 | M, W, S = 0)` at the observation) and `t1 = P(S = 1)` are carried for
the certificate's cell algebra (positivity), which the analytic core does not
need. `W` is the covariate; `κZ`, `κM`, `b = b(a', ·, ·, ·)`, `u`, `ubar`, `v`,
`vbar` are the objects of Rudolph et al.'s held definitions (`HeldDefinitions`), with
`Ub = ū(W)` and `Vbar = v̄(W)`. No field states `v̄ = ū`: it is derived
(`TransportLaw.fubini`). -/
structure TransportLaw (P : Measure[m₀] Ω) (u1 u2 : MeasurableSpace Ω) (t1 : ℝ)
    (S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar : Ω → ℝ) (W : Ω → ℝ)
    (κZ κM : ℝ → Measure ℝ) (b : ℝ → ℝ → ℝ → ℝ) (u : ℝ → ℝ → ℝ) (ubar : ℝ → ℝ)
    (v : ℝ → ℝ → ℝ) (vbar : ℝ → ℝ) : Prop where
  le1 : u1 ≤ m₀
  le2 : u2 ≤ m₀
  S_binary : ∀ ω, S ω = 0 ∨ S ω = 1
  IA1_binary : ∀ ω, IA1 ω = 0 ∨ IA1 ω = 1
  IA0_binary : ∀ ω, IA0 ω = 0 ∨ IA0 ω = 1
  S_meas1 : StronglyMeasurable[u1] S
  IA1_meas1 : StronglyMeasurable[u1] IA1
  IA0_meas1 : StronglyMeasurable[u1] IA0
  S_meas2 : StronglyMeasurable[u2] S
  IA1_meas2 : StronglyMeasurable[u2] IA1
  wY_meas : StronglyMeasurable[u2] wY
  wU_meas : StronglyMeasurable[u1] wU
  wV_meas : StronglyMeasurable[u1] wV
  B_meas : StronglyMeasurable[u2] B
  Ub_meas : StronglyMeasurable[u1] Ub
  /-- The weights are bounded (positivity, as Rudolph, Williams & Díaz assume). -/
  wY_bdd : ∃ C, ∀ ω, |wY ω| ≤ C
  wU_bdd : ∃ C, ∀ ω, |wU ω| ≤ C
  wV_bdd : ∃ C, ∀ ω, |wV ω| ≤ C
  /-- Positivity of the selection model, the target laws and `P(S = 0)`. -/
  c_pos : ∀ ω, 0 < c ω ∧ c ω < 1
  r_pos : ∀ ω, 0 < r ω
  g_pos : ∀ ω, 0 < g ω ∧ g ω < 1
  e_pos : ∀ ω, 0 < e ω ∧ e ω < 1
  t_pos : 0 < t1 ∧ t1 < 1
  /-- `t1 = P(S = 1)`, so `E[1 − S] = 1 − t1`. -/
  t_mass : ∫ ω, (1 - S ω) ∂P = 1 - t1
  Y_L2 : MemLp Y 2 P
  U_L2 : MemLp U 2 P
  V_L2 : MemLp V 2 P
  Ub_L2 : MemLp Ub 2 P
  /-- The source regression: `E[S 1{A=a'} Y | σ(S, A, Z, M, W)] = S 1{A=a'} b(a', Z, M, W)`. -/
  reg_b : P[fun ω => S ω * IA1 ω * Y ω | u2] =ᵐ[P] fun ω => S ω * IA1 ω * B ω
  /-- `ū(W) = E[u(Z, W) | W, S = 0, A = a']`. -/
  reg_u : P[fun ω => (1 - S ω) * IA1 ω * U ω | u1] =ᵐ[P]
    fun ω => (1 - S ω) * IA1 ω * Ub ω
  /-- `v̄(W) = E[v(M, W) | W, S = 0, A = a*]`: v̄'s definition. -/
  reg_v : P[fun ω => (1 - S ω) * IA0 ω * V ω | u1] =ᵐ[P]
    fun ω => (1 - S ω) * IA0 ω * Vbar ω
  /-- `Ub = ū(W)`: the law's `ū` IS the held definition's, at the covariate. -/
  Ub_at : ∀ ω, Ub ω = ubar (W ω)
  /-- `Vbar = v̄(W)`. -/
  Vbar_at : ∀ ω, Vbar ω = vbar (W ω)
  /-- Rudolph et al.'s definitions of `u, ū, v, v̄` as held iterated integrals of
  `b(a', ·, ·, w)` against the target-arm laws, with Fubini's integrability
  condition. -/
  held : HeldDefinitions κZ κM b u ubar v vbar

variable {P : Measure[m₀] Ω} {t1 : ℝ} {S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar : Ω → ℝ}
  {W : Ω → ℝ} {κZ κM : ℝ → Measure ℝ} {b : ℝ → ℝ → ℝ → ℝ} {u : ℝ → ℝ → ℝ} {ubar : ℝ → ℝ}
  {v : ℝ → ℝ → ℝ} {vbar : ℝ → ℝ}

/-- **`v̄ = ū` at the observation, derived** from the held definitions (Fubini). It
is what centres the `V` block by `Ū`. -/
theorem TransportLaw.fubini
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u ubar
      v vbar) : ∀ ω, Vbar ω = Ub ω := fun ω => by
  rw [h.Vbar_at ω, h.Ub_at ω]
  exact h.held.fubini (W ω)

/-! ## §4 Square-integrability and centring -/

section Core

variable [IsProbabilityMeasure P]

theorem blockY
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar) :
    MemLp (termY S IA1 wY Y B) 2 P ∧ ∫ ω, termY S IA1 wY Y B ω ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.wY_bdd
  have hSI : StronglyMeasurable[u2] (fun ω => S ω * IA1 ω) := h.S_meas2.mul h.IA1_meas2
  have hSIb : ∀ ω, S ω * IA1 ω = 0 ∨ S ω * IA1 ω = 1 := fun ω => by
    rcases h.S_binary ω with hs | hs <;> rcases h.IA1_binary ω with ha | ha <;> simp [hs, ha]
  have hRY : MemLp (fun ω => S ω * IA1 ω * Y ω) 2 P :=
    memLp2_indicator_mul ((hSI.mono h.le2).aestronglyMeasurable) hSIb h.Y_L2
  exact weighted_residual_memLp_and_mean_zero (m := u2) h.le2 h.wY_meas
    (Filter.Eventually.of_forall hC) (hSI.mul h.B_meas) hRY h.reg_b

theorem blockU
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar) :
    MemLp (termU S IA1 wU U Ub) 2 P ∧ ∫ ω, termU S IA1 wU U Ub ω ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.wU_bdd
  have hSI : StronglyMeasurable[u1] (fun ω => (1 - S ω) * IA1 ω) :=
    (stronglyMeasurable_const.sub h.S_meas1).mul h.IA1_meas1
  have hSIb : ∀ ω, (1 - S ω) * IA1 ω = 0 ∨ (1 - S ω) * IA1 ω = 1 := fun ω => by
    rcases h.S_binary ω with hs | hs <;> rcases h.IA1_binary ω with ha | ha <;> simp [hs, ha]
  have hRY : MemLp (fun ω => (1 - S ω) * IA1 ω * U ω) 2 P :=
    memLp2_indicator_mul ((hSI.mono h.le1).aestronglyMeasurable) hSIb h.U_L2
  exact weighted_residual_memLp_and_mean_zero (m := u1) h.le1 h.wU_meas
    (Filter.Eventually.of_forall hC) (hSI.mul h.Ub_meas) hRY h.reg_u

theorem blockV
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar) :
    MemLp (termV S IA0 wV V Ub) 2 P ∧ ∫ ω, termV S IA0 wV V Ub ω ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.wV_bdd
  have hSI : StronglyMeasurable[u1] (fun ω => (1 - S ω) * IA0 ω) :=
    (stronglyMeasurable_const.sub h.S_meas1).mul h.IA0_meas1
  have hSIb : ∀ ω, (1 - S ω) * IA0 ω = 0 ∨ (1 - S ω) * IA0 ω = 1 := fun ω => by
    rcases h.S_binary ω with hs | hs <;> rcases h.IA0_binary ω with ha | ha <;> simp [hs, ha]
  have hRY : MemLp (fun ω => (1 - S ω) * IA0 ω * V ω) 2 P :=
    memLp2_indicator_mul ((hSI.mono h.le1).aestronglyMeasurable) hSIb h.V_L2
  have hv : P[fun ω => (1 - S ω) * IA0 ω * V ω | u1] =ᵐ[P]
      fun ω => (1 - S ω) * IA0 ω * Ub ω := by
    filter_upwards [h.reg_v] with ω hω
    rw [hω, h.fubini ω]
  exact weighted_residual_memLp_and_mean_zero (m := u1) h.le1 h.wV_meas
    (Filter.Eventually.of_forall hC) (hSI.mul h.Ub_meas) hRY hv

/-- The centring term: `L²`, and mean zero by θ^T's identification formula. -/
theorem blockC
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar) :
    MemLp (termC P t1 S Ub) 2 P ∧ ∫ ω, termC P t1 S Ub ω ∂P = 0 := by
  have hT : (1 - t1) ≠ 0 := sub_ne_zero.mpr (ne_of_gt h.t_pos.2)
  have hSm : AEStronglyMeasurable (fun ω => 1 - S ω) P :=
    ((stronglyMeasurable_const.sub h.S_meas1).mono h.le1).aestronglyMeasurable
  have hSb : ∀ ω, (1 - S ω) = 0 ∨ (1 - S ω) = 1 := fun ω => by
    rcases h.S_binary ω with hs | hs <;> simp [hs]
  have hD2 : MemLp (fun ω => Ub ω - psi P S Ub) 2 P := h.Ub_L2.sub (memLp_const _)
  have hSU2 : MemLp (fun ω => (1 - S ω) * (Ub ω - psi P S Ub)) 2 P :=
    memLp2_indicator_mul hSm hSb hD2
  have hrw : termC P t1 S Ub
      = fun ω => (1 - t1)⁻¹ * ((1 - S ω) * (Ub ω - psi P S Ub)) := by
    funext ω; simp only [termC]; rw [div_eq_mul_inv]; ring
  rw [hrw]
  refine ⟨hSU2.const_mul _, ?_⟩
  rw [integral_const_mul]
  have hSUb : Integrable (fun ω => (1 - S ω) * Ub ω) P :=
    (memLp2_indicator_mul hSm hSb h.Ub_L2).integrable (by norm_num)
  have hS1' : Integrable (fun ω => (1 - S ω) * (1 : ℝ)) P :=
    (memLp2_indicator_mul hSm hSb (memLp_const (1 : ℝ))).integrable (by norm_num)
  have hS1 : Integrable (fun ω => 1 - S ω) P := by simpa using hS1'
  have hpt : (fun ω => (1 - S ω) * (Ub ω - psi P S Ub))
      = fun ω => (1 - S ω) * Ub ω - psi P S Ub * (1 - S ω) := by
    funext ω; ring
  have hsub : ∫ ω, ((1 - S ω) * Ub ω - psi P S Ub * (1 - S ω)) ∂P
      = ∫ ω, (1 - S ω) * Ub ω ∂P - ∫ ω, psi P S Ub * (1 - S ω) ∂P :=
    integral_sub hSUb (hS1.const_mul _)
  have hcm : ∫ ω, psi P S Ub * (1 - S ω) ∂P = psi P S Ub * ∫ ω, (1 - S ω) ∂P :=
    integral_const_mul _ _
  have hsplit : ∫ ω, (1 - S ω) * (Ub ω - psi P S Ub) ∂P
      = ∫ ω, (1 - S ω) * Ub ω ∂P - psi P S Ub * ∫ ω, (1 - S ω) ∂P := by
    rw [hpt, hsub, hcm]
  rw [hsplit]
  have hpsi : psi P S Ub * ∫ ω, (1 - S ω) ∂P = ∫ ω, (1 - S ω) * Ub ω ∂P := by
    unfold psi
    rw [h.t_mass]
    field_simp
  rw [hpsi, sub_self, mul_zero]

theorem hRepr_memLp
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar) :
    MemLp (hRepr P t1 S IA1 IA0 wY Y B wU U Ub wV V) 2 P := by
  rw [hRepr_eq_terms]
  exact (((blockY h).1.add (blockU h).1).add (blockV h).1).add (blockC h).1

theorem hRepr_integral
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar) :
    ∫ ω, hRepr P t1 S IA1 IA0 wY Y B wU U Ub wV V ω ∂P = 0 := by
  rw [hRepr_eq_terms]
  have i1 := (blockY h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := (blockU h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i3 := (blockV h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i4 := (blockC h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have e1 : ∫ ω, (termY S IA1 wY Y B ω + termU S IA1 wU U Ub ω + termV S IA0 wV V Ub ω
        + termC P t1 S Ub ω) ∂P
      = ∫ ω, (termY S IA1 wY Y B ω + termU S IA1 wU U Ub ω + termV S IA0 wV V Ub ω) ∂P
        + ∫ ω, termC P t1 S Ub ω ∂P := integral_add ((i1.add i2).add i3) i4
  have e2 : ∫ ω, (termY S IA1 wY Y B ω + termU S IA1 wU U Ub ω + termV S IA0 wV V Ub ω) ∂P
      = ∫ ω, (termY S IA1 wY Y B ω + termU S IA1 wU U Ub ω) ∂P
        + ∫ ω, termV S IA0 wV V Ub ω ∂P := integral_add (i1.add i2) i3
  have e3 : ∫ ω, (termY S IA1 wY Y B ω + termU S IA1 wU U Ub ω) ∂P
      = ∫ ω, termY S IA1 wY Y B ω ∂P + ∫ ω, termU S IA1 wU U Ub ω ∂P := integral_add i1 i2
  rw [e1, e2, e3, (blockY h).2, (blockU h).2, (blockV h).2, (blockC h).2]
  simp

end Core

/-! ## §5 The certificate -/

section Certificate

variable [IsProbabilityMeasure P]

noncomputable def candidateRaw (P : Measure[m₀] Ω) (t1 : ℝ)
    (S IA1 IA0 wY Y B wU U Ub wV V : Ω → ℝ) : Ω → ℝ :=
  hRepr P t1 S IA1 IA0 wY Y B wU U Ub wV V

noncomputable def candidate
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar) :
    CandidateIF P where
  raw := candidateRaw P t1 S IA1 IA0 wY Y B wU U Ub wV V
  memLp2 := hRepr_memLp h
  mean_zero := hRepr_integral h

/-- **The pathwise derivative** `dθ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def derivCLM
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((hRepr_memLp h).toLp (hRepr P t1 S IA1 IA0 wY Y B wU U Ub wV V))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (hRepr_memLp h).toLp (hRepr P t1 S IA1 IA0 wY Y B wU U Ub wV V)
        - (∫ ω, hRepr P t1 S IA1 IA0 wY Y B wU U Ub wV V ω ∂P) • oneL2 P := by
  rw [hRepr_integral h, zero_smul, sub_zero]
  rfl

theorem eif_clause
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar) :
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

/-- **Headline.** The transported-mediation candidate is the efficient
influence function of `dθ^T = ⟪hRepr, ·⟫` on the full nonparametric tangent
space. -/
theorem transported_mediation_isEIF
    (h : TransportLaw P u1 u2 t1 S IA1 IA0 c r g e wY Y B wU U Ub wV V Vbar W κZ κM b u
      ubar v vbar) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

#print axioms HeldDefinitions.fubini
#print axioms TransportLaw.fubini
#print axioms blockC
#print axioms hRepr_memLp
#print axioms hRepr_integral
#print axioms transported_mediation_isEIF

end AutoEIF.TransportedMediation
