/-
# The analytic core, and the certificate, for the two-stage modified treatment
  policy

For binary covariates and treatments `L₁, A₁, L₂, A₂`, histories `H₁ = L₁`,
`H₂ = (L₁, A₁, L₂)` and a policy `d_t(a, l)` on `{0,1}²`, Díaz, Williams,
Hoffman & Schenck (2023, Theorem 1) identify

    θ(P) = E[m₁(A₁ᵈ, L₁)],   m₂(a, h₂) = E[Y | A₂ = a, H₂ = h₂],
    m₁(a, l₁) = E[m₂(A₂ᵈ, H₂) | A₁ = a, L₁ = l₁],   A_tᵈ = d_t(A_t, L_t),

and the compiled derivative's representer is Theorem 2 at `τ = 2`, uncentred,

    K = r₁ (M₂ᵈ − M₁) + r₁ r₂ (Y − M₂) + M₁ᵈ,
    M₂ = m₂(A₂, H₂),  M₂ᵈ = m₂(A₂ᵈ, H₂),  M₁ = m₁(A₁, L₁),  M₁ᵈ = m₁(A₁ᵈ, L₁),
    r_t = g_tᵈ(A_t | H_t) / g_t(A_t | H_t).

## What is proved here

The weights enter only through two facts: `r₁` is `σ(H₁, A₁)`-measurable and
`r₂` is `σ(H₂, A₂)`-measurable, and both are bounded. Then

* `∫ r₁ r₂ (Y − M₂) = 0` by `E[Y | σ(H₂, A₂)] = M₂` (the regression);
* `∫ r₁ (M₂ᵈ − M₁) = 0` by `E[M₂ᵈ | σ(H₁, A₁)] = M₁` (Theorem 1's recursion,
  which is where the stage-two policy enters);
* so `∫ K = E[M₁ᵈ] = θ` (`hRepr_integral`), each block is `L²` (`hRepr_memLp`),
  and `modified_treatment_policy_two_stage_isEIF` follows from StatLean's
  `EIF.candidate_isEIF_of_full_tangent`.

The policy, the density ratios and the stage-one shift are bound by the
certificate's `hRepr` and the law's arguments (see
`autoeif.formal.mtp_longitudinal_codegen`), not re-derived here. The law also
carries the positivity of both stage propensities (`g1_pos`, `g2_pos`), which
the certificate needs to cancel the cells' denominators.

## Scope -- `docs/trust-model.md`

Lean verification begins at the compiled derivative `K`; nothing here re-proves
that it is the Gâteaux derivative of `θ`. No hypothesis mentions an influence
function, a candidate, a tangent space or efficiency.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.ModifiedTreatmentPolicyLongitudinal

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

/-! ## §2 The two-stage objects -/

/-- **The compiled derivative's representer**, Theorem 2 at `τ = 2`, uncentred. -/
noncomputable def hRepr (r1 r2 Y M2 M2d M1 M1d : Ω → ℝ) : Ω → ℝ :=
  fun ω => r1 ω * (M2d ω - M1 ω) + (r1 ω * r2 ω) * (Y ω - M2 ω) + M1d ω

/-- `θ(P) = E_P[m₁(A₁ᵈ, L₁)]`. -/
noncomputable def psi (P : Measure[m₀] Ω) (M1d : Ω → ℝ) : ℝ := ∫ ω, M1d ω ∂P

noncomputable def candidateRaw (P : Measure[m₀] Ω) (r1 r2 Y M2 M2d M1 M1d : Ω → ℝ) :
    Ω → ℝ :=
  fun ω => hRepr r1 r2 Y M2 M2d M1 M1d ω - psi P M1d

/-! ## §3 The hypotheses

`v1 = σ(H₁, A₁)`, `v2 = σ(H₂, A₂)`. `g1`, `g2` are the stage propensities at
level one (`P(A₁ = 1 | H₁)`, `P(A₂ = 1 | H₂)`), and `L1 A1 L2 A2` the
coordinates; both are carried for the certificate's cell-by-cell algebra
(positivity and binarity), which the analytic core below does not need. -/
structure MTP2Law (P : Measure[m₀] Ω) (v1 v2 : MeasurableSpace Ω)
    (L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d : Ω → ℝ) : Prop where
  le1 : v1 ≤ v2
  le2 : v2 ≤ m₀
  r1_meas : StronglyMeasurable[v1] r1
  r2_meas : StronglyMeasurable[v2] r2
  M1_meas : StronglyMeasurable[v1] M1
  M2_meas : StronglyMeasurable[v2] M2
  /-- The density ratios are bounded (positivity, as Díaz et al. assume). -/
  r1_bdd : ∃ C, ∀ ω, |r1 ω| ≤ C
  r2_bdd : ∃ C, ∀ ω, |r2 ω| ≤ C
  /-- All four coordinates are binary. -/
  L1_binary : ∀ ω, L1 ω = 0 ∨ L1 ω = 1
  A1_binary : ∀ ω, A1 ω = 0 ∨ A1 ω = 1
  L2_binary : ∀ ω, L2 ω = 0 ∨ L2 ω = 1
  A2_binary : ∀ ω, A2 ω = 0 ∨ A2 ω = 1
  /-- Positivity of both stage propensities. -/
  g1_pos : ∀ ω, 0 < g1 ω ∧ g1 ω < 1
  g2_pos : ∀ ω, 0 < g2 ω ∧ g2 ω < 1
  Y_L2 : MemLp Y 2 P
  M2d_L2 : MemLp M2d 2 P
  M1d_L2 : MemLp M1d 2 P
  /-- `E[Y | H₂, A₂] = m₂(A₂, H₂)`. -/
  nuisance_m2 : P[Y | v2] =ᵐ[P] M2
  /-- Theorem 1: `E[m₂(A₂ᵈ, H₂) | H₁, A₁] = m₁(A₁, L₁)`. -/
  nuisance_m1 : P[M2d | v1] =ᵐ[P] M1

variable {P : Measure[m₀] Ω} {L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d : Ω → ℝ}

/-! ## §4 Square-integrability and centring -/

section Core

variable [IsProbabilityMeasure P]

theorem block1 (h : MTP2Law P u1 u2 L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d) :
    MemLp (fun ω => r1 ω * (M2d ω - M1 ω)) 2 P
      ∧ ∫ ω, r1 ω * (M2d ω - M1 ω) ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.r1_bdd
  exact weighted_residual_memLp_and_mean_zero (m := u1) (h.le1.trans h.le2) h.r1_meas
    (Filter.Eventually.of_forall hC) h.M1_meas h.M2d_L2 h.nuisance_m1

theorem block2 (h : MTP2Law P u1 u2 L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d) :
    MemLp (fun ω => (r1 ω * r2 ω) * (Y ω - M2 ω)) 2 P
      ∧ ∫ ω, (r1 ω * r2 ω) * (Y ω - M2 ω) ∂P = 0 := by
  obtain ⟨C1, hC1⟩ := h.r1_bdd
  obtain ⟨C2, hC2⟩ := h.r2_bdd
  have hW : StronglyMeasurable[u2] (fun ω => r1 ω * r2 ω) :=
    (h.r1_meas.mono h.le1).mul h.r2_meas
  have hb : ∀ᵐ ω ∂P, |r1 ω * r2 ω| ≤ C1 * C2 := Filter.Eventually.of_forall fun ω => by
    rw [abs_mul]
    exact mul_le_mul (hC1 ω) (hC2 ω) (abs_nonneg _) (le_trans (abs_nonneg _) (hC1 ω))
  exact weighted_residual_memLp_and_mean_zero (m := u2) h.le2 hW hb h.M2_meas h.Y_L2
    h.nuisance_m2

theorem hRepr_memLp (h : MTP2Law P u1 u2 L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d) :
    MemLp (hRepr r1 r2 Y M2 M2d M1 M1d) 2 P :=
  ((block1 h).1.add (block2 h).1).add h.M1d_L2

theorem hRepr_integral (h : MTP2Law P u1 u2 L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d) :
    ∫ ω, hRepr r1 r2 Y M2 M2d M1 M1d ω ∂P = psi P M1d := by
  have i1 := (block1 h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := (block2 h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i3 := h.M1d_L2.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have s2 : ∫ ω, hRepr r1 r2 Y M2 M2d M1 M1d ω ∂P
      = ∫ ω, (r1 ω * (M2d ω - M1 ω) + (r1 ω * r2 ω) * (Y ω - M2 ω)) ∂P
        + ∫ ω, M1d ω ∂P :=
    integral_add (i1.add i2) i3
  have s1 : ∫ ω, (r1 ω * (M2d ω - M1 ω) + (r1 ω * r2 ω) * (Y ω - M2 ω)) ∂P
      = ∫ ω, r1 ω * (M2d ω - M1 ω) ∂P + ∫ ω, (r1 ω * r2 ω) * (Y ω - M2 ω) ∂P :=
    integral_add i1 i2
  rw [s2, s1, (block1 h).2, (block2 h).2]
  simp [psi]

theorem candidate_memLp_and_mean_zero (h : MTP2Law P u1 u2 L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d) :
    MemLp (candidateRaw P r1 r2 Y M2 M2d M1 M1d) 2 P
      ∧ ∫ ω, candidateRaw P r1 r2 Y M2 M2d M1 M1d ω ∂P = 0 := by
  have hh := hRepr_memLp h
  have hint : Integrable (hRepr r1 r2 Y M2 M2d M1 M1d) P := hh.integrable (by norm_num)
  constructor
  · show MemLp (fun ω => hRepr r1 r2 Y M2 M2d M1 M1d ω - psi P M1d) 2 P
    exact hh.sub (memLp_const _)
  · show ∫ ω, (hRepr r1 r2 Y M2 M2d M1 M1d ω - psi P M1d) ∂P = 0
    rw [integral_sub hint (integrable_const _), hRepr_integral h]
    simp

end Core

/-! ## §5 The certificate -/

section Certificate

variable [IsProbabilityMeasure P]

noncomputable def candidate (h : MTP2Law P u1 u2 L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d) :
    CandidateIF P where
  raw := candidateRaw P r1 r2 Y M2 M2d M1 M1d
  memLp2 := (candidate_memLp_and_mean_zero h).1
  mean_zero := (candidate_memLp_and_mean_zero h).2

/-- **The pathwise derivative** `dθ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def derivCLM (h : MTP2Law P u1 u2 L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((hRepr_memLp h).toLp (hRepr r1 r2 Y M2 M2d M1 M1d))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : MTP2Law P u1 u2 L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (hRepr_memLp h).toLp (hRepr r1 r2 Y M2 M2d M1 M1d)
        - (∫ ω, hRepr r1 r2 Y M2 M2d M1 M1d ω ∂P) • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := (hRepr_memLp h).coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub ((hRepr_memLp h).toLp (hRepr r1 r2 Y M2 M2d M1 M1d))
    ((∫ ω, hRepr r1 r2 Y M2 M2d M1 M1d ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, hRepr r1 r2 Y M2 M2d M1 M1d ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3]
  simp only [candidate, candidateRaw]
  rw [hRepr_integral h]
  ring

theorem eif_clause (h : MTP2Law P u1 u2 L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d) :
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

/-- **Headline.** The two-stage modified-treatment-policy candidate is the
efficient influence function of `dθ = ⟪hRepr, ·⟫` on the full nonparametric
tangent space. -/
theorem modified_treatment_policy_two_stage_isEIF
    (h : MTP2Law P u1 u2 L1 A1 L2 A2 g1 g2 r1 r2 Y M2 M2d M1 M1d) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

/-! ## §6 The identity policy: the candidate is `Y − E[Y]`

With `d_t(a, l) = a` the ratios are one, `M₂ᵈ = M₂` and `M₁ᵈ = M₁`, and the
representer collapses to `Y` pointwise. -/
theorem hRepr_identity (Y M2 M1 : Ω → ℝ) :
    hRepr (fun _ => 1) (fun _ => 1) Y M2 M2 M1 M1 = Y := by
  funext ω
  simp only [hRepr]
  ring

#print axioms weighted_residual_memLp_and_mean_zero
#print axioms hRepr_memLp
#print axioms hRepr_integral
#print axioms modified_treatment_policy_two_stage_isEIF
#print axioms hRepr_identity

end AutoEIF.ModifiedTreatmentPolicyLongitudinal
