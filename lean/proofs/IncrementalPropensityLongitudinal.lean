/-
# The analytic core, and the certificate, for the two-stage incremental
  propensity score intervention

For binary treatments `A₁, A₂`, histories `H₁ = X₁`, `H₂ = (X₁, A₁, X₂)`, an
odds-ratio shift `δ > 0` and propensities `π_t = P(A_t = 1 | H_t)`, Kennedy
(2019, Theorem 1 with Remark 2) identifies

    ψ_δ(P) = E_P[R₁],
    R_t    = (δ π_t m_t(H_t, 1) + (1 − π_t) m_t(H_t, 0)) / D_t,
    D_t    = δ π_t + 1 − π_t,
    m₂     = μ = E[Y | H₂, A₂],   m₁(H₁, a) = E[R₂ | H₁, A₁ = a],

and the compiled derivative's representer is Theorem 2 at `T = 2`, uncentred,

    K = W₁V₁R₁ + W₁W₂V₂R₂ + W₁W₂·Y,
    W_t = (δA_t + 1 − A_t)/D_t,   V_t = (A_t(1 − π_t) − (1 − A_t)δπ_t)·(1 − δ)/δ,

with `Y` multiplied ONCE (Kennedy's display puts it inside the product; its
Lemma `eif_qknown` and Algorithm 2 do not -- see `benchmarks/literature_eif/references/D_kennedy.py`).

## What is proved here

* `stage_split`, `stage_WV` -- two identities of real numbers, for a binary
  `a` and `D > 0`:
  `W·(a g₁ + (1 − a) g₀) = (δg₁ − g₀)/D·(a − p) + (δp g₁ + (1 − p) g₀)/D` and
  `W·V = (1 − δ)/D·(a − p)`. Every centring step below is one of these
  followed by `E[A_t | H_t] = π_t`.
* the telescoping (`hRepr_integral`): `∫ W₁W₂Y = ∫ W₁R₂` (tower through
  `σ(H₂, A₂)`, then `stage_split` at stage 2), `∫ W₁R₂ = ∫ R₁` (tower through
  `σ(H₁, A₁)` with the Remark-2 recursion, then `stage_split` at stage 1), and
  `∫ W₁V₁R₁ = ∫ W₁W₂V₂R₂ = 0` (`stage_WV`). So `∫ K dP = ψ_δ(P)`.
* `hRepr_memLp` -- `K ∈ L²(P)`: the weights are bounded for every `π ∈ [0, 1]`
  (`D ≥ δ/(δ + 1)`, `D_pos`, `delta_le`), so NO positivity is assumed.
* `incremental_propensity_two_stage_isEIF` -- the headline, from StatLean's
  `EIF.candidate_isEIF_of_full_tangent`.
* `hRepr_at_one`, `psi_at_one`, `candidateRaw_at_one` -- at `δ = 1` the whole
  representer is `Y` (an identity in `ℝ`), so `ψ₁ = E[Y]` and the candidate is
  `Y − E[Y]`: "all increments one gives the observed mean".

## Scope -- `docs/trust-model.md`

Lean verification begins at the compiled derivative `K`; nothing here re-proves
that it is the Gâteaux derivative of `ψ_δ`. No hypothesis mentions an
influence function, a candidate, a tangent space or efficiency.

## Binder order

Sub-σ-algebras are declared before the ambient `m₀`, and the structure's own
σ-algebra parameters are named apart from the section variables, as in
`IncrementalPropensity.lean`.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.IncrementalPropensityLongitudinal

/-! ## §1 Scalars: the shift's denominator, and the two stage identities -/

theorem D_pos {δ p : ℝ} (hδ : 0 < δ) (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    0 < δ * p + 1 - p := by
  rcases eq_or_lt_of_le h1 with h | h
  · rw [h]; linarith
  · nlinarith [mul_nonneg hδ.le h0]

theorem delta_le {δ p : ℝ} (hδ : 0 < δ) (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    δ ≤ (δ + 1) * (δ * p + 1 - p) := by
  nlinarith [mul_nonneg (sub_nonneg.mpr h1) zero_le_one, mul_nonneg (sq_nonneg δ) h0,
    mul_nonneg hδ.le h0]

/-- `0 < 1/D ≤ (δ + 1)/δ`. -/
theorem Dinv_bounds {δ p : ℝ} (hδ : 0 < δ) (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    0 < (δ * p + 1 - p)⁻¹ ∧ (δ * p + 1 - p)⁻¹ ≤ (δ + 1) / δ := by
  have hD := D_pos hδ h0 h1
  refine ⟨inv_pos.mpr hD, ?_⟩
  rw [inv_eq_one_div, div_le_div_iff₀ hD hδ]
  linarith [delta_le hδ h0 h1]

/-- **Stage identity.** For a binary `a`, the stage weight times the arm-split
regression is a centred term plus the stage's pseudo-outcome. -/
theorem stage_split {δ p a g1 g0 : ℝ} (hδ : 0 < δ) (h0 : 0 ≤ p) (h1 : p ≤ 1)
    (ha : a = 0 ∨ a = 1) :
    (δ * a + 1 - a) * (δ * p + 1 - p)⁻¹ * (a * g1 + (1 - a) * g0)
      = (δ * g1 - g0) * (δ * p + 1 - p)⁻¹ * (a - p)
        + (δ * p * g1 + (1 - p) * g0) * (δ * p + 1 - p)⁻¹ := by
  have hD : δ * p + 1 - p ≠ 0 := ne_of_gt (D_pos hδ h0 h1)
  rcases ha with e | e <;> subst e <;> field_simp <;> ring

/-- **Propensity identity.** `W·V = (1 − δ)/D·(a − p)` for a binary `a`. -/
theorem stage_WV {δ p a : ℝ} (hδ : 0 < δ) (h0 : 0 ≤ p) (h1 : p ≤ 1)
    (ha : a = 0 ∨ a = 1) :
    (δ * a + 1 - a) * (δ * p + 1 - p)⁻¹ * ((a * (1 - p) - (1 - a) * δ * p) * ((1 - δ) / δ))
      = (1 - δ) * (δ * p + 1 - p)⁻¹ * (a - p) := by
  have hD : δ * p + 1 - p ≠ 0 := ne_of_gt (D_pos hδ h0 h1)
  have hδ0 : δ ≠ 0 := ne_of_gt hδ
  rcases ha with e | e <;> subst e <;> field_simp <;> ring

/-- `|δa + 1 − a| ≤ δ + 1` for a binary `a`. -/
theorem num_abs_le {δ a : ℝ} (hδ : 0 < δ) (ha : a = 0 ∨ a = 1) :
    |δ * a + 1 - a| ≤ δ + 1 := by
  rcases ha with e | e <;> subst e
  · rw [show δ * 0 + 1 - 0 = (1 : ℝ) by ring, abs_one]; linarith
  · rw [show δ * 1 + 1 - 1 = δ by ring, abs_of_pos hδ]; linarith

/-- `|a(1 − p) − (1 − a)δp| ≤ 1 + δ` for a binary `a` and `p ∈ [0, 1]`. -/
theorem vnum_abs_le {δ p a : ℝ} (hδ : 0 < δ) (h0 : 0 ≤ p) (h1 : p ≤ 1)
    (ha : a = 0 ∨ a = 1) :
    |a * (1 - p) - (1 - a) * δ * p| ≤ 1 + δ := by
  rcases ha with e | e <;> subst e
  · rw [show (0 : ℝ) * (1 - p) - (1 - 0) * δ * p = -(δ * p) by ring, abs_neg,
      abs_of_nonneg (mul_nonneg hδ.le h0)]
    nlinarith
  · rw [show (1 : ℝ) * (1 - p) - (1 - 1) * δ * p = 1 - p by ring,
      abs_of_nonneg (sub_nonneg.mpr h1)]
    linarith

/-! ## §2 Generic analytic lemmas -/

-- Every sub-σ-algebra is declared BEFORE the ambient `m₀`, so `m₀` is the last
-- local `MeasurableSpace` and instance search never picks a sub-σ-algebra.
variable {Ω : Type*} {m t s1 s1a s2 s2a m₀ : MeasurableSpace Ω}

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

/-- A bounded measurable function is `L²` (on a probability space). -/
theorem memLp2_of_bounded {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {W : Ω → ℝ} {C : ℝ}
    (hWm : AEStronglyMeasurable W P) (hb : ∀ᵐ ω ∂P, |W ω| ≤ C) : MemLp W 2 P := by
  refine MemLp.mono (memLp_const C) hWm ?_
  filter_upwards [hb] with ω hω
  simp only [Real.norm_eq_abs]
  exact le_trans hω (le_abs_self C)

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

/-- **The stage residual.** `∫ F·(A − π) = 0` for an `m`-measurable `F ∈ L²`
and a treatment `A` with `|A| ≤ 1`, `E[A | m] = π`, `|π| ≤ 1`. -/
theorem integral_mul_resid_eq_zero {P : Measure[m₀] Ω} [IsProbabilityMeasure P]
    (hm : m ≤ m₀) {F A pi : Ω → ℝ}
    (hF : StronglyMeasurable[m] F) (hF2 : MemLp F 2 P)
    (hAm : AEStronglyMeasurable A P) (hA : ∀ᵐ ω ∂P, |A ω| ≤ 1)
    (hpiSM : StronglyMeasurable[m] pi) (hpi : ∀ᵐ ω ∂P, |pi ω| ≤ 1)
    (hnuis : P[A | m] =ᵐ[P] pi) :
    ∫ ω, F ω * (A ω - pi ω) ∂P = 0 := by
  have hA2 : MemLp A 2 P := memLp2_of_bounded hAm hA
  have hpi2 : MemLp pi 2 P := memLp2_of_bounded (hpiSM.mono hm).aestronglyMeasurable hpi
  have hUm : AEStronglyMeasurable (fun ω => A ω - pi ω) P :=
    hAm.sub (hpiSM.mono hm).aestronglyMeasurable
  have hUb : ∀ᵐ ω ∂P, |A ω - pi ω| ≤ 2 := by
    filter_upwards [hA, hpi] with ω h1 h2
    calc |A ω - pi ω| ≤ |A ω| + |pi ω| := abs_sub _ _
      _ ≤ 2 := by linarith
  have hFU2 : MemLp (fun ω => (A ω - pi ω) * F ω) 2 P :=
    memLp2_mul_of_bounded hUm hUb hF2
  have hFU : Integrable (fun ω => F ω * (A ω - pi ω)) P := by
    have := hFU2.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
    simpa [mul_comm] using this
  have hUint : Integrable (fun ω => A ω - pi ω) P :=
    (hA2.sub hpi2).integrable (by norm_num)
  have hUc : P[fun ω => A ω - pi ω | m] =ᵐ[P] 0 :=
    resid_condExp_eq_zero hm (hA2.integrable (by norm_num)) (hpi2.integrable (by norm_num))
      hpiSM hnuis
  exact integral_mul_eq_zero_of_condExp_eq_zero hm hF hUint hFU hUc

/-- **The tower step.** `∫ F·Z = ∫ F·Z'` for an `m`-measurable `F` when
`E[Z | m] = Z'`. -/
theorem integral_mul_condExp_eq {P : Measure[m₀] Ω} [IsProbabilityMeasure P]
    (hm : m ≤ m₀) {F Z Z' : Ω → ℝ}
    (hF : StronglyMeasurable[m] F) (hZ : Integrable Z P)
    (hFZ : Integrable (fun ω => F ω * Z ω) P)
    (hnuis : P[Z | m] =ᵐ[P] Z') :
    ∫ ω, F ω * Z ω ∂P = ∫ ω, F ω * Z' ω ∂P := by
  have h1 : ∫ ω, (P[fun ω => F ω * Z ω | m]) ω ∂P = ∫ ω, F ω * Z ω ∂P :=
    integral_condExp hm
  have h2 : P[fun ω => F ω * Z ω | m] =ᵐ[P] fun ω => F ω * (P[Z | m]) ω :=
    condExp_mul_of_stronglyMeasurable_left hF hFZ hZ
  rw [← h1, integral_congr_ae h2]
  apply integral_congr_ae
  filter_upwards [hnuis] with ω hω
  rw [hω]

/-! ## §3 The two-stage objects -/

/-- `D = δπ + 1 − π`. -/
noncomputable def Dd (δ : ℝ) (pi : Ω → ℝ) : Ω → ℝ := fun ω => δ * pi ω + 1 - pi ω

/-- The stage weight `W = (δA + 1 − A)/D`. -/
noncomputable def Wt (δ : ℝ) (pi A : Ω → ℝ) : Ω → ℝ :=
  fun ω => (δ * A ω + 1 - A ω) * (Dd δ pi ω)⁻¹

/-- The stage propensity factor `V = (A(1 − π) − (1 − A)δπ)(1 − δ)/δ` --
Theorem 2's first bracket in its multiplicative, `δ = 1`-safe form. -/
noncomputable def Vt (δ : ℝ) (pi A : Ω → ℝ) : Ω → ℝ :=
  fun ω => (A ω * (1 - pi ω) - (1 - A ω) * δ * pi ω) * ((1 - δ) / δ)

/-- The stage pseudo-outcome `R = (δπ g₁ + (1 − π) g₀)/D`. -/
noncomputable def Rt (δ : ℝ) (pi g1 g0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => (δ * pi ω * g1 ω + (1 - pi ω) * g0 ω) * (Dd δ pi ω)⁻¹

/-- **The compiled derivative's representer**, Theorem 2 at `T = 2`, uncentred. -/
noncomputable def hRepr (δ : ℝ) (pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 : Ω → ℝ) : Ω → ℝ :=
  fun ω => Wt δ pi1 A1 ω * Vt δ pi1 A1 ω * Rt δ pi1 m11 m10 ω
    + Wt δ pi1 A1 ω * Wt δ pi2 A2 ω * Vt δ pi2 A2 ω * Rt δ pi2 mu1 mu0 ω
    + Wt δ pi1 A1 ω * Wt δ pi2 A2 ω * Y ω

/-- `ψ_δ(P) = E_P[R₁]`. -/
noncomputable def psi (P : Measure[m₀] Ω) (δ : ℝ) (pi1 m11 m10 : Ω → ℝ) : ℝ :=
  ∫ ω, Rt δ pi1 m11 m10 ω ∂P

noncomputable def candidateRaw (P : Measure[m₀] Ω) (δ : ℝ)
    (pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 : Ω → ℝ) : Ω → ℝ :=
  fun ω => hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 ω - psi P δ pi1 m11 m10

/-! ## §4 The hypotheses

Every field constrains the law `P`, the four sub-σ-algebras or the registered
nuisance symbols: `t1 = σ(H₁)`, `t1a = σ(H₁, A₁)`, `t2 = σ(H₂)`,
`t2a = σ(H₂, A₂)`. `mu1`, `mu0` are `μ(H₂, 1)`, `μ(H₂, 0)` and `m11`, `m10` are
`m₁(H₁, 1)`, `m₁(H₁, 0)`. -/
structure IPSI2Law (P : Measure[m₀] Ω) (t1 t1a t2 t2a : MeasurableSpace Ω) (δ : ℝ)
    (pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 : Ω → ℝ) : Prop where
  le1 : t1 ≤ t1a
  le2 : t1a ≤ t2
  le3 : t2 ≤ t2a
  le4 : t2a ≤ m₀
  A1_meas : StronglyMeasurable[t1a] A1
  A2_meas : StronglyMeasurable[t2a] A2
  pi1_meas : StronglyMeasurable[t1] pi1
  m11_meas : StronglyMeasurable[t1] m11
  m10_meas : StronglyMeasurable[t1] m10
  pi2_meas : StronglyMeasurable[t2] pi2
  mu1_meas : StronglyMeasurable[t2] mu1
  mu0_meas : StronglyMeasurable[t2] mu0
  /-- Both treatments are binary. -/
  A1_binary : ∀ ω, A1 ω = 0 ∨ A1 ω = 1
  A2_binary : ∀ ω, A2 ω = 0 ∨ A2 ω = 1
  /-- The propensities are probabilities (no positivity: `0` and `1` allowed). -/
  pi1_unit : ∀ ω, 0 ≤ pi1 ω ∧ pi1 ω ≤ 1
  pi2_unit : ∀ ω, 0 ≤ pi2 ω ∧ pi2 ω ≤ 1
  delta_pos : 0 < δ
  Y_L2 : MemLp Y 2 P
  mu1_L2 : MemLp mu1 2 P
  mu0_L2 : MemLp mu0 2 P
  m11_L2 : MemLp m11 2 P
  m10_L2 : MemLp m10 2 P
  /-- `π₁ = E[A₁ | H₁]`, `π₂ = E[A₂ | H₂]`. -/
  nuisance_pi1 : P[A1 | t1] =ᵐ[P] pi1
  nuisance_pi2 : P[A2 | t2] =ᵐ[P] pi2
  /-- `E[Y | H₂, A₂] = μ(H₂, A₂)`. -/
  nuisance_mu : P[Y | t2a] =ᵐ[P] fun ω => A2 ω * mu1 ω + (1 - A2 ω) * mu0 ω
  /-- Remark 2: `E[R₂ | H₁, A₁] = m₁(H₁, A₁)`. -/
  nuisance_m1 : P[Rt δ pi2 mu1 mu0 | t1a] =ᵐ[P] fun ω => A1 ω * m11 ω + (1 - A1 ω) * m10 ω

variable {P : Measure[m₀] Ω} {δ : ℝ} {pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 : Ω → ℝ}

/-! ## §5 Bounded, measurable weights -/

section Weights

variable {pi A : Ω → ℝ}

theorem Dinv_meas (hpi : StronglyMeasurable[t] pi) :
    StronglyMeasurable[t] (fun ω => (Dd δ pi ω)⁻¹) :=
  (((measurable_const.mul hpi.measurable).add measurable_const).sub
    hpi.measurable).inv.stronglyMeasurable

theorem Wt_meas (hpi : StronglyMeasurable[t] pi) (hA : StronglyMeasurable[t] A) :
    StronglyMeasurable[t] (Wt δ pi A) :=
  (((stronglyMeasurable_const.mul hA).add stronglyMeasurable_const).sub hA).mul
    (Dinv_meas hpi)

theorem Vt_meas (hpi : StronglyMeasurable[t] pi) (hA : StronglyMeasurable[t] A) :
    StronglyMeasurable[t] (Vt δ pi A) :=
  ((hA.mul (stronglyMeasurable_const.sub hpi)).sub
    (((stronglyMeasurable_const.sub hA).mul stronglyMeasurable_const).mul hpi)).mul
    stronglyMeasurable_const

theorem Rt_meas {g1 g0 : Ω → ℝ} (hpi : StronglyMeasurable[t] pi)
    (h1 : StronglyMeasurable[t] g1) (h0 : StronglyMeasurable[t] g0) :
    StronglyMeasurable[t] (Rt δ pi g1 g0) :=
  (((stronglyMeasurable_const.mul hpi).mul h1).add
    ((stronglyMeasurable_const.sub hpi).mul h0)).mul (Dinv_meas hpi)

theorem Wt_abs_le (hδ : 0 < δ) (hu : ∀ ω, 0 ≤ pi ω ∧ pi ω ≤ 1)
    (hb : ∀ ω, A ω = 0 ∨ A ω = 1) (ω : Ω) :
    |Wt δ pi A ω| ≤ (δ + 1) * ((δ + 1) / δ) := by
  have hn := num_abs_le hδ (hb ω)
  have hd := Dinv_bounds hδ (hu ω).1 (hu ω).2
  show |(δ * A ω + 1 - A ω) * (δ * pi ω + 1 - pi ω)⁻¹| ≤ _
  rw [abs_mul, abs_of_pos hd.1]
  exact mul_le_mul hn hd.2 hd.1.le (by linarith)

theorem Vt_abs_le (hδ : 0 < δ) (hu : ∀ ω, 0 ≤ pi ω ∧ pi ω ≤ 1)
    (hb : ∀ ω, A ω = 0 ∨ A ω = 1) (ω : Ω) :
    |Vt δ pi A ω| ≤ (1 + δ) * |(1 - δ) / δ| := by
  show |(A ω * (1 - pi ω) - (1 - A ω) * δ * pi ω) * ((1 - δ) / δ)| ≤ _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (vnum_abs_le hδ (hu ω).1 (hu ω).2 (hb ω)) (abs_nonneg _)

/-- `R = (δπ/D)·g₁ + ((1 − π)/D)·g₀`. -/
theorem Rt_eq {g1 g0 : Ω → ℝ} :
    Rt δ pi g1 g0 = fun ω => (δ * pi ω * (Dd δ pi ω)⁻¹) * g1 ω
      + ((1 - pi ω) * (Dd δ pi ω)⁻¹) * g0 ω := by
  funext ω; simp only [Rt]; ring

theorem Rt_memLp [IsProbabilityMeasure P] {g1 g0 : Ω → ℝ} (ht : t ≤ m₀) (hδ : 0 < δ)
    (hu : ∀ ω, 0 ≤ pi ω ∧ pi ω ≤ 1) (hpi : StronglyMeasurable[t] pi)
    (h1 : MemLp g1 2 P) (h0 : MemLp g0 2 P) :
    MemLp (Rt δ pi g1 g0) 2 P := by
  rw [Rt_eq]
  have b1 : ∀ᵐ ω ∂P, |δ * pi ω * (Dd δ pi ω)⁻¹| ≤ δ * ((δ + 1) / δ) :=
    Filter.Eventually.of_forall fun ω => by
      have hd := Dinv_bounds hδ (hu ω).1 (hu ω).2
      show |δ * pi ω * (δ * pi ω + 1 - pi ω)⁻¹| ≤ _
      rw [abs_of_nonneg (mul_nonneg (mul_nonneg hδ.le (hu ω).1) hd.1.le)]
      calc δ * pi ω * (δ * pi ω + 1 - pi ω)⁻¹ ≤ δ * 1 * ((δ + 1) / δ) :=
            mul_le_mul (mul_le_mul_of_nonneg_left (hu ω).2 hδ.le) hd.2 hd.1.le
              (by linarith)
        _ = δ * ((δ + 1) / δ) := by ring
  have b0 : ∀ᵐ ω ∂P, |(1 - pi ω) * (Dd δ pi ω)⁻¹| ≤ (δ + 1) / δ :=
    Filter.Eventually.of_forall fun ω => by
      have hd := Dinv_bounds hδ (hu ω).1 (hu ω).2
      show |(1 - pi ω) * (δ * pi ω + 1 - pi ω)⁻¹| ≤ _
      rw [abs_of_nonneg (mul_nonneg (sub_nonneg.mpr (hu ω).2) hd.1.le)]
      calc (1 - pi ω) * (δ * pi ω + 1 - pi ω)⁻¹ ≤ 1 * ((δ + 1) / δ) :=
            mul_le_mul (by linarith [(hu ω).1]) hd.2 hd.1.le (by norm_num)
        _ = (δ + 1) / δ := by ring
  have s1 : StronglyMeasurable[t] (fun ω => δ * pi ω * (Dd δ pi ω)⁻¹) :=
    ((stronglyMeasurable_const (b := δ)).mul hpi).mul (Dinv_meas (δ := δ) hpi)
  have s0 : StronglyMeasurable[t] (fun ω => (1 - pi ω) * (Dd δ pi ω)⁻¹) :=
    ((stronglyMeasurable_const (b := (1 : ℝ))).sub hpi).mul (Dinv_meas (δ := δ) hpi)
  have m1 : AEStronglyMeasurable (fun ω => δ * pi ω * (Dd δ pi ω)⁻¹) P :=
    (s1.mono ht).aestronglyMeasurable
  have m0 : AEStronglyMeasurable (fun ω => (1 - pi ω) * (Dd δ pi ω)⁻¹) P :=
    (s0.mono ht).aestronglyMeasurable
  exact (memLp2_mul_of_bounded m1 b1 h1).add (memLp2_mul_of_bounded m0 b0 h0)

end Weights

/-! ## §6 Square-integrability and the telescoping -/

section Core

variable [IsProbabilityMeasure P]

theorem A_abs_le {A : Ω → ℝ} (hb : ∀ ω, A ω = 0 ∨ A ω = 1) : ∀ᵐ ω ∂P, |A ω| ≤ 1 :=
  Filter.Eventually.of_forall fun ω => by
    rcases hb ω with e | e <;> rw [e] <;> norm_num

theorem pi_abs_le {pi : Ω → ℝ} (hu : ∀ ω, 0 ≤ pi ω ∧ pi ω ≤ 1) :
    ∀ᵐ ω ∂P, |pi ω| ≤ 1 :=
  Filter.Eventually.of_forall fun ω => by
    rw [abs_of_nonneg (hu ω).1]; exact (hu ω).2

theorem R1_memLp (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    MemLp (Rt δ pi1 m11 m10) 2 P :=
  Rt_memLp (h.le1.trans (h.le2.trans (h.le3.trans h.le4))) h.delta_pos h.pi1_unit
    h.pi1_meas h.m11_L2 h.m10_L2

theorem R2_memLp (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    MemLp (Rt δ pi2 mu1 mu0) 2 P :=
  Rt_memLp (h.le3.trans h.le4) h.delta_pos h.pi2_unit h.pi2_meas h.mu1_L2 h.mu0_L2

theorem W1_meas (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    StronglyMeasurable[s1a] (Wt δ pi1 A1) :=
  Wt_meas (h.pi1_meas.mono h.le1) h.A1_meas

theorem W2_meas (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    StronglyMeasurable[s2a] (Wt δ pi2 A2) :=
  Wt_meas (h.pi2_meas.mono h.le3) h.A2_meas

/-- The three terms of `hRepr`, each a bounded factor times an `L²` one. -/
theorem term1_memLp (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    MemLp (fun ω => (Wt δ pi1 A1 ω * Vt δ pi1 A1 ω) * Rt δ pi1 m11 m10 ω) 2 P := by
  have hm : s1a ≤ m₀ := h.le2.trans (h.le3.trans h.le4)
  refine memLp2_mul_of_bounded
    (((W1_meas h).mul (Vt_meas (h.pi1_meas.mono h.le1) h.A1_meas)).mono hm).aestronglyMeasurable
    (C := (δ + 1) * ((δ + 1) / δ) * ((1 + δ) * |(1 - δ) / δ|)) ?_ (R1_memLp h)
  refine Filter.Eventually.of_forall fun ω => ?_
  rw [abs_mul]
  exact mul_le_mul (Wt_abs_le h.delta_pos h.pi1_unit h.A1_binary ω)
    (Vt_abs_le h.delta_pos h.pi1_unit h.A1_binary ω) (abs_nonneg _)
    (le_trans (abs_nonneg _) (Wt_abs_le h.delta_pos h.pi1_unit h.A1_binary ω))

theorem term2_memLp (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    MemLp (fun ω => (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω * Vt δ pi2 A2 ω)
      * Rt δ pi2 mu1 mu0 ω) 2 P := by
  have hm : s2a ≤ m₀ := h.le4
  have hW1 := ((W1_meas h).mono (h.le2.trans h.le3))
  refine memLp2_mul_of_bounded
    (((hW1.mul (W2_meas h)).mul (Vt_meas (h.pi2_meas.mono h.le3) h.A2_meas)).mono
      hm).aestronglyMeasurable
    (C := (δ + 1) * ((δ + 1) / δ) * ((δ + 1) * ((δ + 1) / δ)) * ((1 + δ) * |(1 - δ) / δ|))
    ?_ (R2_memLp h)
  refine Filter.Eventually.of_forall fun ω => ?_
  have a1 := Wt_abs_le h.delta_pos h.pi1_unit h.A1_binary ω
  have a2 := Wt_abs_le h.delta_pos h.pi2_unit h.A2_binary ω
  have a3 := Vt_abs_le h.delta_pos h.pi2_unit h.A2_binary ω
  rw [abs_mul, abs_mul]
  exact mul_le_mul (mul_le_mul a1 a2 (abs_nonneg _) (le_trans (abs_nonneg _) a1)) a3
    (abs_nonneg _) (mul_nonneg (le_trans (abs_nonneg _) a1) (le_trans (abs_nonneg _) a2))

theorem term3_memLp (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    MemLp (fun ω => (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω) * Y ω) 2 P := by
  have hW1 := ((W1_meas h).mono (h.le2.trans h.le3))
  refine memLp2_mul_of_bounded ((hW1.mul (W2_meas h)).mono h.le4).aestronglyMeasurable
    (C := (δ + 1) * ((δ + 1) / δ) * ((δ + 1) * ((δ + 1) / δ))) ?_ h.Y_L2
  refine Filter.Eventually.of_forall fun ω => ?_
  have a1 := Wt_abs_le h.delta_pos h.pi1_unit h.A1_binary ω
  have a2 := Wt_abs_le h.delta_pos h.pi2_unit h.A2_binary ω
  rw [abs_mul]
  exact mul_le_mul a1 a2 (abs_nonneg _) (le_trans (abs_nonneg _) a1)

theorem hRepr_memLp (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    MemLp (hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) 2 P := by
  have e : hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10
      = fun ω => (Wt δ pi1 A1 ω * Vt δ pi1 A1 ω) * Rt δ pi1 m11 m10 ω
        + (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω * Vt δ pi2 A2 ω) * Rt δ pi2 mu1 mu0 ω
        + (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω) * Y ω := rfl
  rw [e]
  exact ((term1_memLp h).add (term2_memLp h)).add (term3_memLp h)

/-- `∫ W₁V₁R₁ = 0`: `W₁V₁ = (1 − δ)/D₁·(A₁ − π₁)` and `E[A₁ | H₁] = π₁`. -/
theorem term1_integral (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    ∫ ω, (Wt δ pi1 A1 ω * Vt δ pi1 A1 ω) * Rt δ pi1 m11 m10 ω ∂P = 0 := by
  have hm : s1 ≤ m₀ := h.le1.trans (h.le2.trans (h.le3.trans h.le4))
  have e : (fun ω => (Wt δ pi1 A1 ω * Vt δ pi1 A1 ω) * Rt δ pi1 m11 m10 ω)
      = fun ω => (Rt δ pi1 m11 m10 ω * ((1 - δ) * (Dd δ pi1 ω)⁻¹)) * (A1 ω - pi1 ω) := by
    funext ω
    have k := stage_WV h.delta_pos (h.pi1_unit ω).1 (h.pi1_unit ω).2 (h.A1_binary ω)
    simp only [Wt, Vt, Dd] at k ⊢
    linear_combination (Rt δ pi1 m11 m10 ω) * k
  rw [e]
  have hFm : StronglyMeasurable[s1] (fun ω => Rt δ pi1 m11 m10 ω * ((1 - δ) * (Dd δ pi1 ω)⁻¹)) :=
    (Rt_meas h.pi1_meas h.m11_meas h.m10_meas).mul
      (stronglyMeasurable_const.mul (Dinv_meas h.pi1_meas))
  have hF2 : MemLp (fun ω => Rt δ pi1 m11 m10 ω * ((1 - δ) * (Dd δ pi1 ω)⁻¹)) 2 P := by
    have hc : StronglyMeasurable[s1] (fun ω => (1 - δ) * (Dd δ pi1 ω)⁻¹) :=
      (stronglyMeasurable_const (b := 1 - δ)).mul (Dinv_meas (δ := δ) h.pi1_meas)
    have := memLp2_mul_of_bounded
      (W := fun ω => (1 - δ) * (Dd δ pi1 ω)⁻¹) (U := Rt δ pi1 m11 m10)
      ((hc.mono hm).aestronglyMeasurable)
      (C := |1 - δ| * ((δ + 1) / δ))
      (Filter.Eventually.of_forall fun ω => by
        have hd := Dinv_bounds h.delta_pos (h.pi1_unit ω).1 (h.pi1_unit ω).2
        show |(1 - δ) * (δ * pi1 ω + 1 - pi1 ω)⁻¹| ≤ _
        rw [abs_mul, abs_of_pos hd.1]
        exact mul_le_mul_of_nonneg_left hd.2 (abs_nonneg _)) (R1_memLp h)
    simpa [mul_comm] using this
  exact integral_mul_resid_eq_zero hm hFm hF2
    ((h.A1_meas.mono (h.le2.trans (h.le3.trans h.le4))).aestronglyMeasurable)
    (A_abs_le h.A1_binary) h.pi1_meas (pi_abs_le h.pi1_unit) h.nuisance_pi1

/-- `∫ W₁W₂V₂R₂ = 0`: `W₂V₂ = (1 − δ)/D₂·(A₂ − π₂)` and `E[A₂ | H₂] = π₂`. -/
theorem term2_integral (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    ∫ ω, (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω * Vt δ pi2 A2 ω) * Rt δ pi2 mu1 mu0 ω ∂P = 0 := by
  have hm : s2 ≤ m₀ := h.le3.trans h.le4
  have e : (fun ω => (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω * Vt δ pi2 A2 ω) * Rt δ pi2 mu1 mu0 ω)
      = fun ω => (Wt δ pi1 A1 ω * Rt δ pi2 mu1 mu0 ω * ((1 - δ) * (Dd δ pi2 ω)⁻¹))
          * (A2 ω - pi2 ω) := by
    funext ω
    have k := stage_WV h.delta_pos (h.pi2_unit ω).1 (h.pi2_unit ω).2 (h.A2_binary ω)
    simp only [Wt, Vt, Dd] at k ⊢
    linear_combination ((δ * A1 ω + 1 - A1 ω) * (δ * pi1 ω + 1 - pi1 ω)⁻¹
      * Rt δ pi2 mu1 mu0 ω) * k
  rw [e]
  have hW1 : StronglyMeasurable[s2] (Wt δ pi1 A1) := (W1_meas h).mono h.le2
  have hFm : StronglyMeasurable[s2]
      (fun ω => Wt δ pi1 A1 ω * Rt δ pi2 mu1 mu0 ω * ((1 - δ) * (Dd δ pi2 ω)⁻¹)) :=
    (hW1.mul (Rt_meas h.pi2_meas h.mu1_meas h.mu0_meas)).mul
      (stronglyMeasurable_const.mul (Dinv_meas h.pi2_meas))
  have hF2 : MemLp
      (fun ω => Wt δ pi1 A1 ω * Rt δ pi2 mu1 mu0 ω * ((1 - δ) * (Dd δ pi2 ω)⁻¹)) 2 P := by
    have hWc : StronglyMeasurable[s2]
        (fun ω => Wt δ pi1 A1 ω * ((1 - δ) * (Dd δ pi2 ω)⁻¹)) :=
      hW1.mul ((stronglyMeasurable_const (b := 1 - δ)).mul (Dinv_meas (δ := δ) h.pi2_meas))
    have := memLp2_mul_of_bounded
      (W := fun ω => Wt δ pi1 A1 ω * ((1 - δ) * (Dd δ pi2 ω)⁻¹)) (U := Rt δ pi2 mu1 mu0)
      ((hWc.mono hm).aestronglyMeasurable)
      (C := (δ + 1) * ((δ + 1) / δ) * (|1 - δ| * ((δ + 1) / δ)))
      (Filter.Eventually.of_forall fun ω => by
        have a1 := Wt_abs_le h.delta_pos h.pi1_unit h.A1_binary ω
        have hd := Dinv_bounds h.delta_pos (h.pi2_unit ω).1 (h.pi2_unit ω).2
        have hc : |(1 - δ) * (Dd δ pi2 ω)⁻¹| ≤ |1 - δ| * ((δ + 1) / δ) := by
          show |(1 - δ) * (δ * pi2 ω + 1 - pi2 ω)⁻¹| ≤ _
          rw [abs_mul, abs_of_pos hd.1]
          exact mul_le_mul_of_nonneg_left hd.2 (abs_nonneg _)
        rw [abs_mul]
        exact mul_le_mul a1 hc (abs_nonneg _) (le_trans (abs_nonneg _) a1))
      (R2_memLp h)
    refine this.ae_eq (Filter.Eventually.of_forall fun ω => ?_)
    simp only; ring
  exact integral_mul_resid_eq_zero hm hFm hF2
    ((h.A2_meas.mono h.le4).aestronglyMeasurable)
    (A_abs_le h.A2_binary) h.pi2_meas (pi_abs_le h.pi2_unit) h.nuisance_pi2

/-- **Stage 2 of the telescoping.** `∫ W₁W₂Y = ∫ W₁R₂`. -/
theorem term3_integral (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    ∫ ω, (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω) * Y ω ∂P
      = ∫ ω, Wt δ pi1 A1 ω * Rt δ pi2 mu1 mu0 ω ∂P := by
  have hm2 : s2 ≤ m₀ := h.le3.trans h.le4
  have hW1 : StronglyMeasurable[s2] (Wt δ pi1 A1) := (W1_meas h).mono h.le2
  -- the tower through σ(H₂, A₂)
  have hFm : StronglyMeasurable[s2a] (fun ω => Wt δ pi1 A1 ω * Wt δ pi2 A2 ω) :=
    (hW1.mono h.le3).mul (W2_meas h)
  have tower : ∫ ω, (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω) * Y ω ∂P
      = ∫ ω, (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω) * (A2 ω * mu1 ω + (1 - A2 ω) * mu0 ω) ∂P :=
    integral_mul_condExp_eq (P := P) (F := fun ω => Wt δ pi1 A1 ω * Wt δ pi2 A2 ω)
      h.le4 hFm (h.Y_L2.integrable (by norm_num))
      ((term3_memLp h).integrable (by norm_num)) h.nuisance_mu
  rw [tower]
  -- `W₂·μ(H₂, A₂) = (δμ₁ − μ₀)/D₂·(A₂ − π₂) + R₂`
  have e : (fun ω => (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω) * (A2 ω * mu1 ω + (1 - A2 ω) * mu0 ω))
      = fun ω => (Wt δ pi1 A1 ω * ((δ * mu1 ω - mu0 ω) * (Dd δ pi2 ω)⁻¹)) * (A2 ω - pi2 ω)
          + Wt δ pi1 A1 ω * Rt δ pi2 mu1 mu0 ω := by
    funext ω
    have k := stage_split (g1 := mu1 ω) (g0 := mu0 ω) h.delta_pos (h.pi2_unit ω).1
      (h.pi2_unit ω).2 (h.A2_binary ω)
    simp only [Wt, Rt, Dd] at k ⊢
    linear_combination ((δ * A1 ω + 1 - A1 ω) * (δ * pi1 ω + 1 - pi1 ω)⁻¹) * k
  rw [e]
  have hG : StronglyMeasurable[s2]
      (fun ω => Wt δ pi1 A1 ω * ((δ * mu1 ω - mu0 ω) * (Dd δ pi2 ω)⁻¹)) :=
    hW1.mul (((stronglyMeasurable_const.mul h.mu1_meas).sub h.mu0_meas).mul
      (Dinv_meas h.pi2_meas))
  have hG2 : MemLp (fun ω => Wt δ pi1 A1 ω * ((δ * mu1 ω - mu0 ω) * (Dd δ pi2 ω)⁻¹)) 2 P := by
    have hdiff : MemLp (fun ω => δ * mu1 ω - mu0 ω) 2 P := (h.mu1_L2.const_mul δ).sub h.mu0_L2
    have hWd : StronglyMeasurable[s2] (fun ω => Wt δ pi1 A1 ω * (Dd δ pi2 ω)⁻¹) :=
      hW1.mul (Dinv_meas (δ := δ) h.pi2_meas)
    have := memLp2_mul_of_bounded
      (W := fun ω => Wt δ pi1 A1 ω * (Dd δ pi2 ω)⁻¹) (U := fun ω => δ * mu1 ω - mu0 ω)
      ((hWd.mono hm2).aestronglyMeasurable)
      (C := (δ + 1) * ((δ + 1) / δ) * ((δ + 1) / δ))
      (Filter.Eventually.of_forall fun ω => by
        have a1 := Wt_abs_le h.delta_pos h.pi1_unit h.A1_binary ω
        have hd := Dinv_bounds h.delta_pos (h.pi2_unit ω).1 (h.pi2_unit ω).2
        show |Wt δ pi1 A1 ω * (δ * pi2 ω + 1 - pi2 ω)⁻¹| ≤ _
        rw [abs_mul, abs_of_pos hd.1]
        exact mul_le_mul a1 hd.2 hd.1.le (le_trans (abs_nonneg _) a1)) hdiff
    refine this.ae_eq (Filter.Eventually.of_forall fun ω => ?_)
    simp only; ring
  have hres := integral_mul_resid_eq_zero hm2 hG hG2
    ((h.A2_meas.mono h.le4).aestronglyMeasurable)
    (A_abs_le h.A2_binary) h.pi2_meas (pi_abs_le h.pi2_unit) h.nuisance_pi2
  have i1 : Integrable (fun ω => (Wt δ pi1 A1 ω * ((δ * mu1 ω - mu0 ω) * (Dd δ pi2 ω)⁻¹))
      * (A2 ω - pi2 ω)) P := by
    have hU : MemLp (fun ω => A2 ω - pi2 ω) 2 P :=
      (memLp2_of_bounded ((h.A2_meas.mono h.le4).aestronglyMeasurable) (A_abs_le h.A2_binary)).sub
        (memLp2_of_bounded ((h.pi2_meas.mono hm2).aestronglyMeasurable) (pi_abs_le h.pi2_unit))
    exact hG2.integrable_mul hU
  have i2 : Integrable (fun ω => Wt δ pi1 A1 ω * Rt δ pi2 mu1 mu0 ω) P :=
    (memLp2_mul_of_bounded ((hW1.mono hm2).aestronglyMeasurable)
      (Filter.Eventually.of_forall (Wt_abs_le h.delta_pos h.pi1_unit h.A1_binary))
      (R2_memLp h)).integrable (by norm_num)
  rw [integral_add i1 i2, hres, zero_add]

/-- **Stage 1 of the telescoping.** `∫ W₁R₂ = ∫ R₁`, by the Remark-2 recursion. -/
theorem stage1_integral (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    ∫ ω, Wt δ pi1 A1 ω * Rt δ pi2 mu1 mu0 ω ∂P = ∫ ω, Rt δ pi1 m11 m10 ω ∂P := by
  have hm1a : s1a ≤ m₀ := h.le2.trans (h.le3.trans h.le4)
  have hm1 : s1 ≤ m₀ := h.le1.trans hm1a
  have i0 : Integrable (fun ω => Wt δ pi1 A1 ω * Rt δ pi2 mu1 mu0 ω) P :=
    (memLp2_mul_of_bounded (((W1_meas h).mono hm1a).aestronglyMeasurable)
      (Filter.Eventually.of_forall (Wt_abs_le h.delta_pos h.pi1_unit h.A1_binary))
      (R2_memLp h)).integrable (by norm_num)
  have tower := integral_mul_condExp_eq (P := P) hm1a (W1_meas h)
    ((R2_memLp h).integrable (by norm_num)) i0 h.nuisance_m1
  rw [tower]
  have e : (fun ω => Wt δ pi1 A1 ω * (A1 ω * m11 ω + (1 - A1 ω) * m10 ω))
      = fun ω => ((δ * m11 ω - m10 ω) * (Dd δ pi1 ω)⁻¹) * (A1 ω - pi1 ω)
          + Rt δ pi1 m11 m10 ω := by
    funext ω
    have k := stage_split (g1 := m11 ω) (g0 := m10 ω) h.delta_pos (h.pi1_unit ω).1
      (h.pi1_unit ω).2 (h.A1_binary ω)
    simp only [Wt, Rt, Dd] at k ⊢
    linear_combination k
  rw [e]
  have hG : StronglyMeasurable[s1] (fun ω => (δ * m11 ω - m10 ω) * (Dd δ pi1 ω)⁻¹) :=
    ((stronglyMeasurable_const.mul h.m11_meas).sub h.m10_meas).mul (Dinv_meas h.pi1_meas)
  have hG2 : MemLp (fun ω => (δ * m11 ω - m10 ω) * (Dd δ pi1 ω)⁻¹) 2 P := by
    have hdiff : MemLp (fun ω => δ * m11 ω - m10 ω) 2 P := (h.m11_L2.const_mul δ).sub h.m10_L2
    have := memLp2_mul_of_bounded
      (W := fun ω => (Dd δ pi1 ω)⁻¹) (U := fun ω => δ * m11 ω - m10 ω)
      (((Dinv_meas (δ := δ) h.pi1_meas).mono hm1).aestronglyMeasurable)
      (C := (δ + 1) / δ)
      (Filter.Eventually.of_forall fun ω => by
        have hd := Dinv_bounds h.delta_pos (h.pi1_unit ω).1 (h.pi1_unit ω).2
        show |(δ * pi1 ω + 1 - pi1 ω)⁻¹| ≤ _
        rw [abs_of_pos hd.1]; exact hd.2) hdiff
    refine this.ae_eq (Filter.Eventually.of_forall fun ω => ?_)
    simp only; ring
  have hres := integral_mul_resid_eq_zero hm1 hG hG2
    ((h.A1_meas.mono hm1a).aestronglyMeasurable)
    (A_abs_le h.A1_binary) h.pi1_meas (pi_abs_le h.pi1_unit) h.nuisance_pi1
  have i1 : Integrable (fun ω => ((δ * m11 ω - m10 ω) * (Dd δ pi1 ω)⁻¹) * (A1 ω - pi1 ω)) P := by
    have hU : MemLp (fun ω => A1 ω - pi1 ω) 2 P :=
      (memLp2_of_bounded ((h.A1_meas.mono hm1a).aestronglyMeasurable) (A_abs_le h.A1_binary)).sub
        (memLp2_of_bounded ((h.pi1_meas.mono hm1).aestronglyMeasurable) (pi_abs_le h.pi1_unit))
    exact hG2.integrable_mul hU
  rw [integral_add i1 ((R1_memLp h).integrable (by norm_num)), hres, zero_add]

/-- **The telescoping.** `∫ hRepr dP = ψ_δ(P)`. -/
theorem hRepr_integral (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    ∫ ω, hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 ω ∂P = psi P δ pi1 m11 m10 := by
  have i1 := (term1_memLp h).integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := (term2_memLp h).integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i3 := (term3_memLp h).integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have s2 : ∫ ω, hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 ω ∂P
      = ∫ ω, ((Wt δ pi1 A1 ω * Vt δ pi1 A1 ω) * Rt δ pi1 m11 m10 ω
          + (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω * Vt δ pi2 A2 ω) * Rt δ pi2 mu1 mu0 ω) ∂P
        + ∫ ω, (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω) * Y ω ∂P :=
    integral_add (i1.add i2) i3
  have s1 : ∫ ω, ((Wt δ pi1 A1 ω * Vt δ pi1 A1 ω) * Rt δ pi1 m11 m10 ω
          + (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω * Vt δ pi2 A2 ω) * Rt δ pi2 mu1 mu0 ω) ∂P
      = ∫ ω, (Wt δ pi1 A1 ω * Vt δ pi1 A1 ω) * Rt δ pi1 m11 m10 ω ∂P
        + ∫ ω, (Wt δ pi1 A1 ω * Wt δ pi2 A2 ω * Vt δ pi2 A2 ω) * Rt δ pi2 mu1 mu0 ω ∂P :=
    integral_add i1 i2
  rw [s2, s1, term1_integral h, term2_integral h, term3_integral h, stage1_integral h]
  simp [psi]

theorem candidate_memLp_and_mean_zero
    (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    MemLp (candidateRaw P δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) 2 P
      ∧ ∫ ω, candidateRaw P δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 ω ∂P = 0 := by
  have hh := hRepr_memLp h
  have hint : Integrable (hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) P :=
    hh.integrable (by norm_num)
  constructor
  · show MemLp (fun ω => hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 ω - psi P δ pi1 m11 m10) 2 P
    exact hh.sub (memLp_const _)
  · show ∫ ω, (hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 ω - psi P δ pi1 m11 m10) ∂P = 0
    rw [integral_sub hint (integrable_const _), hRepr_integral h]
    simp

end Core

/-! ## §7 The certificate -/

section Certificate

variable [IsProbabilityMeasure P]

noncomputable def candidate (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    CandidateIF P where
  raw := candidateRaw P δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10
  memLp2 := (candidate_memLp_and_mean_zero h).1
  mean_zero := (candidate_memLp_and_mean_zero h).2

/-- **The pathwise derivative** `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def derivCLM (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((hRepr_memLp h).toLp (hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (hRepr_memLp h).toLp (hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10)
        - (∫ ω, hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 ω ∂P) • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := (hRepr_memLp h).coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub ((hRepr_memLp h).toLp (hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10))
    ((∫ ω, hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, hRepr δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3]
  simp only [candidate, candidateRaw]
  rw [hRepr_integral h]
  ring

theorem eif_clause (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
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

/-- **Headline.** The two-stage incremental-propensity candidate is the
efficient influence function of `dψ = ⟪hRepr, ·⟫` on the full nonparametric
tangent space, for every `δ > 0`, with no positivity hypothesis. -/
theorem incremental_propensity_two_stage_isEIF
    (h : IPSI2Law P s1 s1a s2 s2a δ pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

/-! ## §8 `δ = 1`: the whole candidate is `Y − E[Y]` -/

/-- At `δ = 1` every `V_t` vanishes and every `W_t` is `1`: the representer IS
`Y`, pointwise, with no hypothesis at all. -/
theorem hRepr_at_one (pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 : Ω → ℝ) :
    hRepr 1 pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 = Y := by
  funext ω
  simp only [hRepr, Wt, Vt, Rt, Dd]
  have e1 : (1 : ℝ) * pi1 ω + 1 - pi1 ω = 1 := by ring
  have e2 : (1 : ℝ) * pi2 ω + 1 - pi2 ω = 1 := by ring
  rw [e1, e2]
  simp only [inv_one, sub_self, zero_div, mul_zero, mul_one, zero_mul, zero_add]
  ring

/-- `ψ₁(P) = E_P[Y]`: from `∫ hRepr = ψ` and `hRepr = Y`. -/
theorem psi_at_one [IsProbabilityMeasure P]
    (h : IPSI2Law P s1 s1a s2 s2a 1 pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    psi P 1 pi1 m11 m10 = ∫ ω, Y ω ∂P := by
  rw [← hRepr_integral h, hRepr_at_one]

/-- **The whole candidate at `δ = 1` is `Y − E[Y]`.** -/
theorem candidateRaw_at_one [IsProbabilityMeasure P]
    (h : IPSI2Law P s1 s1a s2 s2a 1 pi1 pi2 A1 A2 Y mu1 mu0 m11 m10) :
    candidateRaw P 1 pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 = fun ω => Y ω - ∫ ω', Y ω' ∂P := by
  funext ω
  simp only [candidateRaw, psi_at_one h, hRepr_at_one]

#print axioms stage_split
#print axioms stage_WV
#print axioms integral_mul_resid_eq_zero
#print axioms hRepr_memLp
#print axioms hRepr_integral
#print axioms incremental_propensity_two_stage_isEIF
#print axioms hRepr_at_one
#print axioms candidateRaw_at_one

end AutoEIF.IncrementalPropensityLongitudinal
