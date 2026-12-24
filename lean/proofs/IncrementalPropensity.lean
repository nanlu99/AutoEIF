/-
# The analytic core, and the certificate, for the incremental propensity
  score intervention

The parameter (Kennedy 2019) is, for a binary treatment `A`, covariates `X`, an
odds-ratio shift `δ > 0` and `π(x) = P(A = 1 | X = x)`,

    ψ_δ(P) = E_P[ (δ π(X) μ₁(X) + (1 − π(X)) μ₀(X)) / D(X) ],
    D(x)   = δ π(x) + 1 − π(x),

and the compiled derivative's representer is

    K = δ/D · A (Y − μ₁) + 1/D · (1 − A)(Y − μ₀)            (weighted residuals)
        + δ (μ₁ − μ₀)(A − π) / D²                            (the propensity term)
        + (δ π μ₁ + (1 − π) μ₀) / D                          (the plug-in).

## What is proved here

* `D_pos` — `D > 0` whenever `δ > 0` and `0 ≤ π ≤ 1`. NO positivity of `π` is
  needed: the weights `δ/D`, `1/D`, `δ/D²` are bounded by `(δ+1)`,
  `(δ+1)/δ` and `δ((δ+1)/δ)²` (`w1_abs_le`, `w0_abs_le`, `w2_abs_le`).
* the two arm blocks and the propensity block are `L²` and mean zero, through
  ONE generic lemma (`weighted_residual_memLp_and_mean_zero`): a bounded,
  sub-σ-algebra-measurable weight times a conditionally centred residual. The
  arms are centred given `σ(X, A)` by the regression identities; the propensity
  block is centred given `σ(X)` by `E[A | σ(X)] = π`, pulled through the
  `σ(X)`-measurable factor `μ₁ − μ₀` (`chain_condExp`);
* `hRepr_memLp`, `hRepr_integral` — `K ∈ L²(P)` and `∫ K dP = ψ_δ(P)`;
* `incremental_propensity_isEIF` — the headline, from StatLean's
  `EIF.candidate_isEIF_of_full_tangent`;
* `hRepr_at_one`, `psi_at_one`, `candidateRaw_at_one` — at `δ = 1` the WHOLE
  representer is `Y` (an identity in `ℝ`, no hypothesis), so `ψ₁ = E[Y]` and the
  candidate is `Y − E[Y]`, proved rather than matched term by term.

## Scope — `docs/trust-model.md`

Lean verification begins at the compiled derivative. `hRepr` is the
representer the symbolic layer compiled (the law-dependent policy's
chain term included); nothing here re-proves that it is the Gâteaux derivative
of `ψ_δ`. The conclusion is the EIF property relative to that derivative and
the full nonparametric tangent space.

## What is NOT here

No hypothesis mentions an influence function, a candidate, a tangent space or
efficiency. No positivity hypothesis on `π` either: `0 ≤ π ≤ 1` is what a
probability is. The generic lemmas of §2 are `AutoEIF.SelectedMaximum`'s,
restated, because generated certificates inline their prelude's text, so
it must stand alone.

## Binder order

As in `SelectedMaximum.lean`: `{m m₀ : MeasurableSpace Ω}` with the ambient
`m₀` last, and every measure written `Measure[m₀] Ω`, so StatLean's
`CandidateIF P` / `L2ZeroMean P` synthesize the ambient σ-algebra.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.IncrementalPropensity

/-! ## §1 The shift's denominator is bounded below, without positivity -/

theorem D_pos {δ p : ℝ} (hδ : 0 < δ) (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    0 < δ * p + 1 - p := by
  rcases eq_or_lt_of_le h1 with h | h
  · rw [h]; linarith
  · nlinarith [mul_nonneg hδ.le h0]

/-- `δ ≤ (δ + 1)·D`: the one inequality every weight bound below reduces to. -/
theorem delta_le {δ p : ℝ} (hδ : 0 < δ) (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    δ ≤ (δ + 1) * (δ * p + 1 - p) := by
  nlinarith [mul_nonneg (sub_nonneg.mpr h1) zero_le_one, mul_nonneg (sq_nonneg δ) h0,
    mul_nonneg hδ.le h0]

/-! ## §2 Generic analytic lemmas (restated from `AutoEIF.SelectedMaximum`) -/

-- `mX` (σ(X)) and `m` (σ(X,A)) are declared BEFORE the ambient `m₀`, so `m₀` is
-- the last local `MeasurableSpace` and instance search never picks a sub-σ-algebra.
variable {Ω : Type*} {mX m m₀ : MeasurableSpace Ω}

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

/-! ## §3 The incremental-propensity objects -/

/-- `D = δπ + 1 − π`. -/
noncomputable def Dd (δ : ℝ) (pi : Ω → ℝ) : Ω → ℝ := fun ω => δ * pi ω + 1 - pi ω

/-- Arm-1 weight `δ/D` (= the shifted propensity over `π`, with `π` cancelled). -/
noncomputable def w1 (δ : ℝ) (pi : Ω → ℝ) : Ω → ℝ := fun ω => δ * (Dd δ pi ω)⁻¹

/-- Arm-0 weight `1/D`. -/
noncomputable def w0 (δ : ℝ) (pi : Ω → ℝ) : Ω → ℝ := fun ω => (Dd δ pi ω)⁻¹

/-- Propensity-term weight `δ/D²` -- the derivative of the shifted propensity
with respect to `π`. -/
noncomputable def w2 (δ : ℝ) (pi : Ω → ℝ) : Ω → ℝ :=
  fun ω => δ * ((Dd δ pi ω)⁻¹ * (Dd δ pi ω)⁻¹)

noncomputable def arm1 (δ : ℝ) (pi A Y mu1 : Ω → ℝ) : Ω → ℝ :=
  fun ω => w1 δ pi ω * (A ω * Y ω - A ω * mu1 ω)

noncomputable def arm0 (δ : ℝ) (pi A Y mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => w0 δ pi ω * ((1 - A ω) * Y ω - (1 - A ω) * mu0 ω)

/-- The propensity (law-dependent policy) term `δ(μ₁ − μ₀)(A − π)/D²`. -/
noncomputable def chain (δ : ℝ) (pi A mu1 mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => w2 δ pi ω * ((mu1 ω - mu0 ω) * A ω - (mu1 ω - mu0 ω) * pi ω)

/-- The plug-in `m_δ = (δπμ₁ + (1−π)μ₀)/D`. -/
noncomputable def plug (δ : ℝ) (pi mu1 mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => (w1 δ pi ω * pi ω) * mu1 ω + (w0 δ pi ω * (1 - pi ω)) * mu0 ω

/-- **The compiled derivative's representer.** Built from the ESTIMAND's
nuisances, never from a candidate. -/
noncomputable def hRepr (δ : ℝ) (pi A Y mu1 mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => arm1 δ pi A Y mu1 ω + arm0 δ pi A Y mu0 ω + chain δ pi A mu1 mu0 ω
    + plug δ pi mu1 mu0 ω

/-- `ψ_δ(P) = E_P[m_δ]`. -/
noncomputable def psi (P : Measure[m₀] Ω) (δ : ℝ) (pi mu1 mu0 : Ω → ℝ) : ℝ :=
  ∫ ω, plug δ pi mu1 mu0 ω ∂P

noncomputable def candidateRaw (P : Measure[m₀] Ω) (δ : ℝ) (pi A Y mu1 mu0 : Ω → ℝ) :
    Ω → ℝ :=
  fun ω => hRepr δ pi A Y mu1 mu0 ω - psi P δ pi mu1 mu0

/-! ## §4 The hypotheses

Every field constrains the law `P`, the two sub-σ-algebras or the registered
nuisance symbols. `sXA` plays `σ(X, A)` and `sX` plays `σ(X)`; they are
explicit parameters named apart from the section variables `m`, `mX`. -/
structure IPSILaw (P : Measure[m₀] Ω) (sXA sX : MeasurableSpace Ω)
    (δ : ℝ) (pi A Y mu1 mu0 : Ω → ℝ) : Prop where
  sigmaXA_le : sXA ≤ m₀
  sigmaX_le : sX ≤ sXA
  A_meas : StronglyMeasurable[sXA] A
  pi_meas : StronglyMeasurable[sX] pi
  mu1_meas : StronglyMeasurable[sX] mu1
  mu0_meas : StronglyMeasurable[sX] mu0
  /-- `A` is a binary treatment. -/
  A_binary : ∀ ω, A ω = 0 ∨ A ω = 1
  /-- `π` is a probability (no positivity: `π` may be `0` or `1`). -/
  pi_unit : ∀ ω, 0 ≤ pi ω ∧ pi ω ≤ 1
  delta_pos : 0 < δ
  armY1_L2 : MemLp (fun ω => A ω * Y ω) 2 P
  armY0_L2 : MemLp (fun ω => (1 - A ω) * Y ω) 2 P
  mu1_L2 : MemLp mu1 2 P
  mu0_L2 : MemLp mu0 2 P
  /-- The registered propensity IS `E[A | σ(X)]`. -/
  nuisance_pi : P[A | sX] =ᵐ[P] pi
  /-- `E[A·Y | σ(X,A)] = A·μ₁`. -/
  nuisance1 : P[fun ω => A ω * Y ω | sXA] =ᵐ[P] fun ω => A ω * mu1 ω
  /-- `E[(1−A)·Y | σ(X,A)] = (1−A)·μ₀`. -/
  nuisance0 : P[fun ω => (1 - A ω) * Y ω | sXA] =ᵐ[P] fun ω => (1 - A ω) * mu0 ω

variable {P : Measure[m₀] Ω} {δ : ℝ} {pi A Y mu1 mu0 : Ω → ℝ}

/-! ## §5 Bounded, measurable weights -/

theorem Dd_pos (h : IPSILaw P m mX δ pi A Y mu1 mu0) (ω : Ω) : 0 < Dd δ pi ω :=
  D_pos h.delta_pos (h.pi_unit ω).1 (h.pi_unit ω).2

theorem Dd_meas (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    Measurable[mX] (fun ω => (Dd δ pi ω)⁻¹) :=
  ((measurable_const.mul h.pi_meas.measurable).add measurable_const
    |>.sub h.pi_meas.measurable).inv

theorem w1_meas (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    StronglyMeasurable[mX] (w1 δ pi) :=
  (measurable_const.mul (Dd_meas h)).stronglyMeasurable

theorem w0_meas (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    StronglyMeasurable[mX] (w0 δ pi) :=
  (Dd_meas h).stronglyMeasurable

theorem w2_meas (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    StronglyMeasurable[mX] (w2 δ pi) :=
  (measurable_const.mul ((Dd_meas h).mul (Dd_meas h))).stronglyMeasurable

/-- `0 ≤ 1/D ≤ (δ+1)/δ`. -/
theorem w0_bounds (h : IPSILaw P m mX δ pi A Y mu1 mu0) (ω : Ω) :
    0 ≤ w0 δ pi ω ∧ w0 δ pi ω ≤ (δ + 1) / δ := by
  have hD := Dd_pos h ω
  have hδ := h.delta_pos
  have key := delta_le hδ (h.pi_unit ω).1 (h.pi_unit ω).2
  refine ⟨(inv_pos.mpr hD).le, ?_⟩
  show (Dd δ pi ω)⁻¹ ≤ (δ + 1) / δ
  rw [inv_eq_one_div, div_le_div_iff₀ hD hδ]
  simp only [Dd] at hD ⊢
  linarith

theorem w0_abs_le (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, |w0 δ pi ω| ≤ (δ + 1) / δ :=
  Filter.Eventually.of_forall fun ω => by
    rw [abs_of_nonneg (w0_bounds h ω).1]; exact (w0_bounds h ω).2

theorem w1_abs_le (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, |w1 δ pi ω| ≤ δ * ((δ + 1) / δ) :=
  Filter.Eventually.of_forall fun ω => by
    have hb := w0_bounds h ω
    have hδ := h.delta_pos
    have e : w1 δ pi ω = δ * w0 δ pi ω := rfl
    rw [e, abs_of_nonneg (mul_nonneg hδ.le hb.1)]
    exact mul_le_mul_of_nonneg_left hb.2 hδ.le

theorem w2_abs_le (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, |w2 δ pi ω| ≤ δ * (((δ + 1) / δ) * ((δ + 1) / δ)) :=
  Filter.Eventually.of_forall fun ω => by
    have hb := w0_bounds h ω
    have hδ := h.delta_pos
    have e : w2 δ pi ω = δ * (w0 δ pi ω * w0 δ pi ω) := rfl
    have hsq : w0 δ pi ω * w0 δ pi ω ≤ ((δ + 1) / δ) * ((δ + 1) / δ) :=
      mul_self_le_mul_self hb.1 hb.2
    rw [e, abs_of_nonneg (mul_nonneg hδ.le (mul_nonneg hb.1 hb.1))]
    exact mul_le_mul_of_nonneg_left hsq hδ.le

/-! ## §6 The three centred blocks and the plug-in -/

section Core

variable [IsProbabilityMeasure P]

theorem arm1_memLp_and_mean_zero (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (arm1 δ pi A Y mu1) 2 P ∧ ∫ ω, arm1 δ pi A Y mu1 ω ∂P = 0 :=
  weighted_residual_memLp_and_mean_zero (m := m) h.sigmaXA_le
    ((w1_meas h).mono h.sigmaX_le) (w1_abs_le h)
    (h.A_meas.mul (h.mu1_meas.mono h.sigmaX_le)) h.armY1_L2 h.nuisance1

theorem arm0_memLp_and_mean_zero (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (arm0 δ pi A Y mu0) 2 P ∧ ∫ ω, arm0 δ pi A Y mu0 ω ∂P = 0 :=
  weighted_residual_memLp_and_mean_zero (m := m) h.sigmaXA_le
    ((w0_meas h).mono h.sigmaX_le) (w0_abs_le h)
    ((stronglyMeasurable_const.sub h.A_meas).mul (h.mu0_meas.mono h.sigmaX_le))
    h.armY0_L2 h.nuisance0

/-- `|A| ≤ 1` for a binary `A`. -/
theorem A_abs_le (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, |A ω| ≤ 1 :=
  Filter.Eventually.of_forall fun ω => by
    rcases h.A_binary ω with e | e <;> rw [e] <;> norm_num

/-- `(μ₁ − μ₀)·A ∈ L²`: a bounded factor times an `L²` one. -/
theorem contrastA_L2 (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (fun ω => (mu1 ω - mu0 ω) * A ω) 2 P := by
  have hA : AEStronglyMeasurable A P :=
    ((h.A_meas.mono h.sigmaXA_le).aestronglyMeasurable)
  have := memLp2_mul_of_bounded hA (A_abs_le h) (h.mu1_L2.sub h.mu0_L2)
  simpa [mul_comm] using this

/-- **The propensity identity, pulled through `σ(X)`.**
`E[(μ₁ − μ₀)·A | σ(X)] = (μ₁ − μ₀)·π`, from `E[A | σ(X)] = π` and the
`σ(X)`-measurability of `μ₁ − μ₀`. -/
theorem chain_condExp (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    P[fun ω => (mu1 ω - mu0 ω) * A ω | mX]
      =ᵐ[P] fun ω => (mu1 ω - mu0 ω) * pi ω := by
  have hmX : mX ≤ m₀ := h.sigmaX_le.trans h.sigmaXA_le
  have hcm : StronglyMeasurable[mX] (fun ω => mu1 ω - mu0 ω) :=
    h.mu1_meas.sub h.mu0_meas
  have hAint : Integrable A P := by
    have hA2 : MemLp A 2 P := by
      have hA : AEStronglyMeasurable A P :=
        ((h.A_meas.mono h.sigmaXA_le).aestronglyMeasurable)
      refine MemLp.mono (memLp_const (1 : ℝ)) hA ?_
      filter_upwards [A_abs_le h] with ω hω
      simpa [Real.norm_eq_abs] using hω
    exact hA2.integrable (by norm_num)
  have hprod : Integrable (fun ω => (mu1 ω - mu0 ω) * A ω) P :=
    (contrastA_L2 h).integrable (by norm_num)
  have hpull : P[fun ω => (mu1 ω - mu0 ω) * A ω | mX]
      =ᵐ[P] fun ω => (mu1 ω - mu0 ω) * (P[A | mX]) ω :=
    condExp_mul_of_stronglyMeasurable_left hcm hprod hAint
  filter_upwards [hpull, h.nuisance_pi] with ω e1 e2
  rw [e1, e2]

theorem chain_memLp_and_mean_zero (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (chain δ pi A mu1 mu0) 2 P ∧ ∫ ω, chain δ pi A mu1 mu0 ω ∂P = 0 :=
  weighted_residual_memLp_and_mean_zero (m := mX)
    (h.sigmaX_le.trans h.sigmaXA_le) (w2_meas h) (w2_abs_le h)
    ((h.mu1_meas.sub h.mu0_meas).mul h.pi_meas) (contrastA_L2 h) (chain_condExp h)

/-- `A` is integrable (bounded, measurable). -/
theorem A_integrable (h : IPSILaw P m mX δ pi A Y mu1 mu0) : Integrable A P := by
  have hA : AEStronglyMeasurable A P :=
    ((h.A_meas.mono h.sigmaXA_le).aestronglyMeasurable)
  have hA2 : MemLp A 2 P := by
    refine MemLp.mono (memLp_const (1 : ℝ)) hA ?_
    filter_upwards [A_abs_le h] with ω hω
    simpa [Real.norm_eq_abs] using hω
  exact hA2.integrable (by norm_num)

/-- **A zero propensity forces the control arm, almost surely.** `π = E[A | σ(X)]`
and `A ≥ 0`: on the `σ(X)`-set `{π = 0}` the integral of `A` is `∫ π = 0`, so `A = 0`
a.e. there. This is what lets a candidate that divides by `π` be proved equal to the
bounded representer without a positivity hypothesis: the pole is only ever met on a
null set. -/
theorem A_zero_of_pi_zero_ae (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, pi ω = 0 → A ω = 0 := by
  have hmX : mX ≤ m₀ := h.sigmaX_le.trans h.sigmaXA_le
  have hAint := A_integrable h
  have hB : MeasurableSet[mX] {ω | pi ω = 0} :=
    h.pi_meas.measurable (measurableSet_singleton (0 : ℝ))
  have hB' : MeasurableSet {ω | pi ω = 0} := hmX _ hB
  have h1 : ∫ ω in {ω | pi ω = 0}, A ω ∂P = 0 := by
    rw [← setIntegral_condExp hmX hAint hB]
    have : ∫ ω in {ω | pi ω = 0}, (P[A | mX]) ω ∂P = ∫ ω in {ω | pi ω = 0}, (0 : ℝ) ∂P :=
      setIntegral_congr_ae hB' (by
        filter_upwards [h.nuisance_pi] with ω e hmem
        rw [e]; exact hmem)
    rw [this]; simp
  have hnn : 0 ≤ᵐ[P.restrict {ω | pi ω = 0}] A :=
    Filter.Eventually.of_forall fun ω => by
      rcases h.A_binary ω with e | e <;> rw [e] <;> norm_num
  have h2 := (setIntegral_eq_zero_iff_of_nonneg_ae hnn hAint.integrableOn).1 h1
  rw [Filter.EventuallyEq, ae_restrict_iff' hB'] at h2
  filter_upwards [h2] with ω hω hπ
  exact hω hπ

/-- **A unit propensity forces the treated arm, almost surely** (the mirror of
`A_zero_of_pi_zero_ae`, for `1 − A ≥ 0`). -/
theorem A_one_of_pi_one_ae (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, pi ω = 1 → A ω = 1 := by
  have hmX : mX ≤ m₀ := h.sigmaX_le.trans h.sigmaXA_le
  have hAint := A_integrable h
  have hB : MeasurableSet[mX] {ω | pi ω = 1} :=
    h.pi_meas.measurable (measurableSet_singleton (1 : ℝ))
  have hB' : MeasurableSet {ω | pi ω = 1} := hmX _ hB
  have h1 : ∫ ω in {ω | pi ω = 1}, (1 - A ω) ∂P = 0 := by
    rw [integral_sub (integrable_const (1 : ℝ)).integrableOn hAint.integrableOn,
      ← setIntegral_condExp hmX hAint hB]
    have : ∫ ω in {ω | pi ω = 1}, (P[A | mX]) ω ∂P = ∫ ω in {ω | pi ω = 1}, (1 : ℝ) ∂P :=
      setIntegral_congr_ae hB' (by
        filter_upwards [h.nuisance_pi] with ω e hmem
        rw [e]; exact hmem)
    rw [this]; simp
  have hnn : 0 ≤ᵐ[P.restrict {ω | pi ω = 1}] fun ω => 1 - A ω :=
    Filter.Eventually.of_forall fun ω => by
      show (0 : ℝ) ≤ 1 - A ω
      rcases h.A_binary ω with e | e <;> rw [e] <;> norm_num
  have h2 := (setIntegral_eq_zero_iff_of_nonneg_ae hnn
    ((integrable_const (1 : ℝ)).sub hAint).integrableOn).1 h1
  rw [Filter.EventuallyEq, ae_restrict_iff' hB'] at h2
  filter_upwards [h2] with ω hω hπ
  have := hω hπ
  simp only [Pi.zero_apply] at this
  linarith

theorem plug_memLp (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (plug δ pi mu1 mu0) 2 P := by
  have hm : mX ≤ m₀ := h.sigmaX_le.trans h.sigmaXA_le
  have b1 : ∀ᵐ ω ∂P, |w1 δ pi ω * pi ω| ≤ δ * ((δ + 1) / δ) := by
    filter_upwards [w1_abs_le h] with ω hω
    rw [abs_mul, abs_of_nonneg (h.pi_unit ω).1]
    calc |w1 δ pi ω| * pi ω ≤ |w1 δ pi ω| * 1 :=
          mul_le_mul_of_nonneg_left (h.pi_unit ω).2 (abs_nonneg _)
      _ ≤ δ * ((δ + 1) / δ) := by rw [mul_one]; exact hω
  have b0 : ∀ᵐ ω ∂P, |w0 δ pi ω * (1 - pi ω)| ≤ (δ + 1) / δ := by
    filter_upwards [w0_abs_le h] with ω hω
    rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr (h.pi_unit ω).2)]
    calc |w0 δ pi ω| * (1 - pi ω) ≤ |w0 δ pi ω| * 1 :=
          mul_le_mul_of_nonneg_left (by linarith [(h.pi_unit ω).1]) (abs_nonneg _)
      _ ≤ (δ + 1) / δ := by rw [mul_one]; exact hω
  have m1 : AEStronglyMeasurable (fun ω => w1 δ pi ω * pi ω) P :=
    (((w1_meas h).mul h.pi_meas).mono hm).aestronglyMeasurable
  have m0 : AEStronglyMeasurable (fun ω => w0 δ pi ω * (1 - pi ω)) P :=
    (((w0_meas h).mul (stronglyMeasurable_const.sub h.pi_meas)).mono hm).aestronglyMeasurable
  exact (memLp2_mul_of_bounded m1 b1 h.mu1_L2).add (memLp2_mul_of_bounded m0 b0 h.mu0_L2)

theorem hRepr_memLp (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (hRepr δ pi A Y mu1 mu0) 2 P :=
  (((arm1_memLp_and_mean_zero h).1.add (arm0_memLp_and_mean_zero h).1).add
    (chain_memLp_and_mean_zero h).1).add (plug_memLp h)

theorem hRepr_integral (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∫ ω, hRepr δ pi A Y mu1 mu0 ω ∂P = psi P δ pi mu1 mu0 := by
  have i1 := (arm1_memLp_and_mean_zero h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i0 := (arm0_memLp_and_mean_zero h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have ic := (chain_memLp_and_mean_zero h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have ip := (plug_memLp h).integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have s3 : ∫ ω, hRepr δ pi A Y mu1 mu0 ω ∂P
      = ∫ ω, (arm1 δ pi A Y mu1 ω + arm0 δ pi A Y mu0 ω + chain δ pi A mu1 mu0 ω) ∂P
        + ∫ ω, plug δ pi mu1 mu0 ω ∂P :=
    integral_add ((i1.add i0).add ic) ip
  have s2 : ∫ ω, (arm1 δ pi A Y mu1 ω + arm0 δ pi A Y mu0 ω + chain δ pi A mu1 mu0 ω) ∂P
      = ∫ ω, (arm1 δ pi A Y mu1 ω + arm0 δ pi A Y mu0 ω) ∂P
        + ∫ ω, chain δ pi A mu1 mu0 ω ∂P :=
    integral_add (i1.add i0) ic
  have s1 : ∫ ω, (arm1 δ pi A Y mu1 ω + arm0 δ pi A Y mu0 ω) ∂P
      = ∫ ω, arm1 δ pi A Y mu1 ω ∂P + ∫ ω, arm0 δ pi A Y mu0 ω ∂P :=
    integral_add i1 i0
  rw [s3, s2, s1, (arm1_memLp_and_mean_zero h).2, (arm0_memLp_and_mean_zero h).2,
    (chain_memLp_and_mean_zero h).2]
  simp [psi]

theorem candidate_memLp_and_mean_zero (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (candidateRaw P δ pi A Y mu1 mu0) 2 P
      ∧ ∫ ω, candidateRaw P δ pi A Y mu1 mu0 ω ∂P = 0 := by
  have hh := hRepr_memLp h
  have hint : Integrable (hRepr δ pi A Y mu1 mu0) P := hh.integrable (by norm_num)
  constructor
  · show MemLp (fun ω => hRepr δ pi A Y mu1 mu0 ω - psi P δ pi mu1 mu0) 2 P
    exact hh.sub (memLp_const _)
  · show ∫ ω, (hRepr δ pi A Y mu1 mu0 ω - psi P δ pi mu1 mu0) ∂P = 0
    rw [integral_sub hint (integrable_const _), hRepr_integral h]
    simp

end Core

/-! ## §7 The certificate -/

section Certificate

variable [IsProbabilityMeasure P]

noncomputable def candidate (h : IPSILaw P m mX δ pi A Y mu1 mu0) : CandidateIF P where
  raw := candidateRaw P δ pi A Y mu1 mu0
  memLp2 := (candidate_memLp_and_mean_zero h).1
  mean_zero := (candidate_memLp_and_mean_zero h).2

/-- **The pathwise derivative** `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def derivCLM (h : IPSILaw P m mX δ pi A Y mu1 mu0)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((hRepr_memLp h).toLp (hRepr δ pi A Y mu1 mu0))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (hRepr_memLp h).toLp (hRepr δ pi A Y mu1 mu0)
        - (∫ ω, hRepr δ pi A Y mu1 mu0 ω ∂P) • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := (hRepr_memLp h).coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub ((hRepr_memLp h).toLp (hRepr δ pi A Y mu1 mu0))
    ((∫ ω, hRepr δ pi A Y mu1 mu0 ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, hRepr δ pi A Y mu1 mu0 ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3]
  simp only [candidate, candidateRaw]
  rw [hRepr_integral h]
  ring

theorem eif_clause (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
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

/-- **Headline.** The incremental-propensity candidate is the efficient
influence function of `dψ = ⟪hRepr, ·⟫` on the full nonparametric tangent
space, for every `δ > 0`, with no positivity hypothesis on `π`. -/
theorem incremental_propensity_isEIF (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

/-! ## §8 `δ = 1`: the whole candidate is `Y − E[Y]` -/

/-- At `δ = 1` the representer IS `Y`, pointwise, with no hypothesis at all:
the propensity term exactly cancels what the arm weights and the plug-in
leave over. -/
theorem hRepr_at_one (pi A Y mu1 mu0 : Ω → ℝ) :
    hRepr 1 pi A Y mu1 mu0 = Y := by
  funext ω
  simp only [hRepr, arm1, arm0, chain, plug, w1, w0, w2, Dd]
  have e : (1 : ℝ) * pi ω + 1 - pi ω = 1 := by ring
  rw [e]
  simp only [inv_one, one_mul, mul_one]
  ring

/-- `ψ₁(P) = E_P[Y]`: from `∫ hRepr = ψ` and `hRepr = Y`. -/
theorem psi_at_one [IsProbabilityMeasure P] (h : IPSILaw P m mX 1 pi A Y mu1 mu0) :
    psi P 1 pi mu1 mu0 = ∫ ω, Y ω ∂P := by
  rw [← hRepr_integral h, hRepr_at_one]

/-- **The whole candidate at `δ = 1` is `Y − E[Y]`.** -/
theorem candidateRaw_at_one [IsProbabilityMeasure P]
    (h : IPSILaw P m mX 1 pi A Y mu1 mu0) :
    candidateRaw P 1 pi A Y mu1 mu0 = fun ω => Y ω - ∫ ω', Y ω' ∂P := by
  funext ω
  simp only [candidateRaw, psi_at_one h, hRepr_at_one]

#print axioms D_pos
#print axioms weighted_residual_memLp_and_mean_zero
#print axioms chain_condExp
#print axioms hRepr_memLp
#print axioms hRepr_integral
#print axioms incremental_propensity_isEIF
#print axioms hRepr_at_one
#print axioms candidateRaw_at_one

end AutoEIF.IncrementalPropensity
