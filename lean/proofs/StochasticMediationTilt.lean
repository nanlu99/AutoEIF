/-
# The analytic core for the stochastic interventional mediation parameter under
  an exponential tilt

Díaz & Hejazi (2020), Theorem 2 with Lemma 2: for `O = (W, A, Z, Y)` with a
binary exposure `A`, the tilted exposure law
`g_δ(1 | w) = ε g(1 | w) / (ε g(1 | w) + 1 − g(1 | w))` (`ε = exp δ`) and

    θ(P) = E[ Σ_a m(a, Z, W) g_δ(a | W) ],   m(a, z, w) = E[Y | A = a, Z = z, W = w],

the compiled derivative's representer is, uncentred,

    K = r_Y (Y − M) + r_A (Φ − Φ̄) + M_ZW,
    r_Y = g_δ(A | W) / e(A | Z, W),   r_A = g_δ(A | W) / g(A | W),
    M = m(A, Z, W),   Φ = φ(A, W),   Φ̄ = Σ_a φ(a, W) g_δ(a | W),
    M_ZW = Σ_a m(a, Z, W) g_δ(a | W),   φ(a, w) = E[m(a, Z, W) | W = w].

## What is proved here

The hypotheses (`TiltLaw`) are Díaz & Hejazi's definitions and assumptions: the
outcome regression `m` and the propensity `g` as conditional expectations, Lemma 2's
tilt weight `r_A = g_δ(A | W)/g(A | W)`, the definitions `Φ = φ(A, W)` and
`Φ̄ = Σ_a φ(a, W) g_δ(a | W)` (each `φ(a, ·)` a function of `W`), positivity, a
bounded outcome weight, and square-integrability. Then:

* `∫ r_Y (Y − M) = 0` by `E[Y | σ(A, Z, W)] = M` (the regression);
* `∫ r_A (Φ − Φ̄) = 0` by the two tilt identities `E[r_A Φ | σ(W)] = Φ̄` and
  `E[r_A | σ(W)] = 1` -- the tilt average of `φ` and the tilt's total mass
  (`Σ_a g(a|W) (g_δ(a|W)/g(a|W)) φ(a,W)` and `Σ_a g_δ(a|W) = 1`). Both are DERIVED
  (`tilt_identities_of_definitions`, `TiltLaw.tilt_phi`, `TiltLaw.tilt_one`) from
  `E[A | σ(W)] = g` and the definitions of `r_A`, `Φ` and `Φ̄`; so are the
  boundedness and measurability of `r_A` and the measurability and
  square-integrability of `Φ̄` (§3b), which are therefore not hypotheses;
* so `∫ K = E[M_ZW] = θ` (`hRepr_integral`), `K` is `L²` (`hRepr_memLp`), and
  `stochastic_mediation_tilt_isEIF` follows from StatLean's
  `EIF.candidate_isEIF_of_full_tangent`.

The sub-σ-algebras `u0`, `u2` are arguments (intended: `σ(W)`, `σ(A, Z, W)`);
quantifying over them only strengthens the statement. The certificate binds the
weights, regressions, `φ(1, W)`, `φ(0, W)` and the tilt from the estimand;
positivity of `g` and `e` is a declared model hypothesis it uses to clear
denominators.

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

namespace AutoEIF.StochasticMediationTilt

/-! ## §1 Generic analytic lemmas -/

-- Sub-σ-algebras are declared BEFORE the ambient `m₀`.
variable {Ω : Type*} {m u0 u2 m₀ : MeasurableSpace Ω}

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

/-- The tilt block: `E[r_A (Φ − Φ̄)] = 0` when `E[r_A Φ | u] = Φ̄`,
`E[r_A | u] = 1` and `Φ̄` is `u`-measurable; `L²` from a bounded weight. -/
theorem tilt_block_memLp_and_mean_zero {P : Measure[m₀] Ω} [IsProbabilityMeasure P]
    (hm : m ≤ m₀) {rA Phi Phib : Ω → ℝ} {C : ℝ}
    (hrA : AEStronglyMeasurable rA P) (hb : ∀ᵐ ω ∂P, |rA ω| ≤ C)
    (hPhi : MemLp Phi 2 P) (hPhibm : StronglyMeasurable[m] Phib) (hPhib : MemLp Phib 2 P)
    (htilt : P[fun ω => rA ω * Phi ω | m] =ᵐ[P] Phib)
    (hone : P[rA | m] =ᵐ[P] fun _ => (1 : ℝ)) :
    MemLp (fun ω => rA ω * (Phi ω - Phib ω)) 2 P
      ∧ ∫ ω, rA ω * (Phi ω - Phib ω) ∂P = 0 := by
  have hU2 : MemLp (fun ω => Phi ω - Phib ω) 2 P := hPhi.sub hPhib
  refine ⟨memLp2_mul_of_bounded hrA hb hU2, ?_⟩
  have i1 : Integrable (fun ω => rA ω * Phi ω) P :=
    (memLp2_mul_of_bounded hrA hb hPhi).integrable (by norm_num)
  have i2 : Integrable (fun ω => rA ω * Phib ω) P :=
    (memLp2_mul_of_bounded hrA hb hPhib).integrable (by norm_num)
  have i0 : Integrable rA P := by
    have h1 : Integrable (fun ω => rA ω * (1 : ℝ)) P :=
      (memLp2_mul_of_bounded hrA hb (memLp_const (1 : ℝ))).integrable (by norm_num)
    simpa using h1
  have e1 : ∫ ω, rA ω * Phi ω ∂P = ∫ ω, Phib ω ∂P := by
    rw [← integral_condExp hm]
    exact integral_congr_ae htilt
  have e2 : ∫ ω, rA ω * Phib ω ∂P = ∫ ω, Phib ω ∂P := by
    rw [← integral_condExp hm]
    have hpull : P[fun ω => rA ω * Phib ω | m] =ᵐ[P] fun ω => (P[rA | m]) ω * Phib ω :=
      condExp_mul_of_stronglyMeasurable_right hPhibm i2 i0
    rw [integral_congr_ae hpull]
    apply integral_congr_ae
    filter_upwards [hone] with ω hω
    simp [hω]
  have s : ∫ ω, rA ω * (Phi ω - Phib ω) ∂P
      = ∫ ω, rA ω * Phi ω ∂P - ∫ ω, rA ω * Phib ω ∂P := by
    rw [← integral_sub i1 i2]
    congr 1
    funext ω
    ring
  rw [s, e1, e2, sub_self]

/-- The tilt's normaliser is positive: `0 < ε g + 1 − g` for `ε > 0`, `g ∈ [0, 1]`. -/
theorem D_pos {ε p : ℝ} (hε : 0 < ε) (h0 : 0 ≤ p) (h1 : p ≤ 1) : 0 < ε * p + 1 - p := by
  rcases h0.lt_or_eq with hp | hp
  · nlinarith [mul_pos hε hp]
  · subst hp; norm_num

/-- **The tilt identities from the definitions.** For a binary `A` with
`g = E[A | m]` (`m`-measurable, in `(0, 1)`), a bounded weight
`r_A = ε^A/(ε g + 1 − g)`, and `Φ = A φ₁ + (1 − A) φ₀ ∈ L²`,
`Φ̄ (ε g + 1 − g) = ε g φ₁ + (1 − g) φ₀` with `m`-measurable `φ₁, φ₀`:
`E[r_A Φ | m] = Φ̄` and `E[r_A | m] = 1`. -/
theorem tilt_identities_of_definitions {P : Measure[m₀] Ω} [IsProbabilityMeasure P]
    (hm : m ≤ m₀) {eps C : ℝ} {A g rA Phi Phib phi1 phi0 : Ω → ℝ}
    (heps : 0 < eps) (hA : ∀ ω, A ω = 0 ∨ A ω = 1) (hg : ∀ ω, 0 < g ω ∧ g ω < 1)
    (hgm : StronglyMeasurable[m] g) (hAint : Integrable A P) (hprop : P[A | m] =ᵐ[P] g)
    (hrAm : AEStronglyMeasurable[m₀] rA P) (hrAb : ∀ ω, |rA ω| ≤ C)
    (hrA : ∀ ω, rA ω * (eps * g ω + (1 - g ω)) = eps * A ω + (1 - A ω))
    (h1m : StronglyMeasurable[m] phi1) (h0m : StronglyMeasurable[m] phi0)
    (hPhi : ∀ ω, Phi ω = A ω * phi1 ω + (1 - A ω) * phi0 ω)
    (hPhib : ∀ ω, Phib ω * (eps * g ω + (1 - g ω)) = eps * g ω * phi1 ω + (1 - g ω) * phi0 ω)
    (hPhi2 : MemLp Phi 2 P) :
    P[fun ω => rA ω * Phi ω | m] =ᵐ[P] Phib ∧ P[rA | m] =ᵐ[P] fun _ => (1 : ℝ) := by
  -- the tilt's normaliser `D = ε g + 1 − g`: positive, `m`-measurable
  have hD : ∀ ω, 0 < eps * g ω + (1 - g ω) := fun ω => by
    have := D_pos heps (hg ω).1.le (hg ω).2.le
    linarith
  have hDm : StronglyMeasurable[m] (fun ω => eps * g ω + (1 - g ω)) :=
    (stronglyMeasurable_const.mul hgm).add (stronglyMeasurable_const.sub hgm)
  have hDi : StronglyMeasurable[m] (fun ω => (eps * g ω + (1 - g ω))⁻¹) :=
    hDm.measurable.inv.stronglyMeasurable
  have hr : ∀ ω, rA ω = (eps * A ω + (1 - A ω)) * (eps * g ω + (1 - g ω))⁻¹ := fun ω => by
    rw [← hrA ω, mul_assoc, mul_inv_cancel₀ (hD ω).ne', mul_one]
  -- square-integrability of the pieces
  have hAm : AEStronglyMeasurable[m₀] A P := hAint.aestronglyMeasurable
  have hA1 : ∀ ω, |A ω| ≤ 1 := fun ω => by rcases hA ω with h | h <;> simp [h]
  have h1A1 : ∀ ω, |1 - A ω| ≤ 1 := fun ω => by rcases hA ω with h | h <;> simp [h]
  have hA2 : MemLp A 2 P := MemLp.of_bound hAm 1
    (Filter.Eventually.of_forall fun ω => by simpa [Real.norm_eq_abs] using hA1 ω)
  have h1A2 : MemLp (fun ω => 1 - A ω) 2 P := (memLp_const (1 : ℝ)).sub hA2
  have h1Aint : Integrable (fun ω => 1 - A ω) P := h1A2.integrable (by norm_num)
  have hAPhi : MemLp (fun ω => A ω * Phi ω) 2 P :=
    memLp2_mul_of_bounded hAm (Filter.Eventually.of_forall hA1) hPhi2
  have h1APhi : MemLp (fun ω => (1 - A ω) * Phi ω) 2 P :=
    memLp2_mul_of_bounded h1A2.aestronglyMeasurable (Filter.Eventually.of_forall h1A1) hPhi2
  have hb := Filter.Eventually.of_forall (f := ae P) hrAb
  -- the weight on each exposure cell
  have e1 : (fun ω => rA ω * (A ω * Phi ω))
      = (fun ω => eps * phi1 ω * (eps * g ω + (1 - g ω))⁻¹) * A := by
    funext ω
    simp only [Pi.mul_apply]
    rw [hr ω, hPhi ω]
    rcases hA ω with h | h <;> rw [h] <;> ring
  have e0 : (fun ω => rA ω * ((1 - A ω) * Phi ω))
      = (fun ω => phi0 ω * (eps * g ω + (1 - g ω))⁻¹) * (fun ω => 1 - A ω) := by
    funext ω
    simp only [Pi.mul_apply]
    rw [hr ω, hPhi ω]
    rcases hA ω with h | h <;> rw [h] <;> ring
  have f1 : (fun ω => rA ω * A ω) = (fun ω => eps * (eps * g ω + (1 - g ω))⁻¹) * A := by
    funext ω
    simp only [Pi.mul_apply]
    rw [hr ω]
    rcases hA ω with h | h <;> rw [h] <;> ring
  have f0 : (fun ω => rA ω * (1 - A ω))
      = (fun ω => (eps * g ω + (1 - g ω))⁻¹) * (fun ω => 1 - A ω) := by
    funext ω
    simp only [Pi.mul_apply]
    rw [hr ω]
    rcases hA ω with h | h <;> rw [h] <;> ring
  have i1 : Integrable ((fun ω => eps * phi1 ω * (eps * g ω + (1 - g ω))⁻¹) * A) P := by
    rw [← e1]; exact (memLp2_mul_of_bounded hrAm hb hAPhi).integrable (by norm_num)
  have i0 : Integrable ((fun ω => phi0 ω * (eps * g ω + (1 - g ω))⁻¹) * (fun ω => 1 - A ω)) P := by
    rw [← e0]; exact (memLp2_mul_of_bounded hrAm hb h1APhi).integrable (by norm_num)
  have j1 : Integrable ((fun ω => eps * (eps * g ω + (1 - g ω))⁻¹) * A) P := by
    rw [← f1]; exact (memLp2_mul_of_bounded hrAm hb hA2).integrable (by norm_num)
  have j0 : Integrable ((fun ω => (eps * g ω + (1 - g ω))⁻¹) * (fun ω => 1 - A ω)) P := by
    rw [← f0]; exact (memLp2_mul_of_bounded hrAm hb h1A2).integrable (by norm_num)
  -- `E[1 − A | m] = 1 − g`
  have c1A : P[fun ω => 1 - A ω | m] =ᵐ[P] fun ω => 1 - g ω := by
    have hs : P[(fun _ => (1 : ℝ)) - A | m] =ᵐ[P] P[fun _ => (1 : ℝ) | m] - P[A | m] :=
      condExp_sub (integrable_const (1 : ℝ)) hAint m
    rw [condExp_const hm] at hs
    have he : (fun ω => 1 - A ω) = (fun _ => (1 : ℝ)) - A := by
      funext ω; simp
    rw [he]
    filter_upwards [hs, hprop] with ω h1 h2
    rw [h1, Pi.sub_apply, h2]
  -- pull the `m`-measurable factors out
  have p1 := condExp_mul_of_stronglyMeasurable_left
    (f := fun ω => eps * phi1 ω * (eps * g ω + (1 - g ω))⁻¹) (g := A)
    ((stronglyMeasurable_const.mul h1m).mul hDi) i1 hAint
  have p0 := condExp_mul_of_stronglyMeasurable_left
    (f := fun ω => phi0 ω * (eps * g ω + (1 - g ω))⁻¹) (g := fun ω => 1 - A ω)
    (h0m.mul hDi) i0 h1Aint
  have q1 := condExp_mul_of_stronglyMeasurable_left
    (f := fun ω => eps * (eps * g ω + (1 - g ω))⁻¹) (g := A)
    (stronglyMeasurable_const.mul hDi) j1 hAint
  have q0 := condExp_mul_of_stronglyMeasurable_left
    (f := fun ω => (eps * g ω + (1 - g ω))⁻¹) (g := fun ω => 1 - A ω) hDi j0 h1Aint
  constructor
  · have hsplit : (fun ω => rA ω * Phi ω)
        = (fun ω => rA ω * (A ω * Phi ω)) + (fun ω => rA ω * ((1 - A ω) * Phi ω)) := by
      funext ω; simp only [Pi.add_apply]; ring
    rw [hsplit, e1, e0]
    filter_upwards [condExp_add i1 i0 m, p1, p0, hprop, c1A] with ω ha h1 h0 hg' h1g
    rw [ha, Pi.add_apply, h1, h0, Pi.mul_apply, Pi.mul_apply, hg', h1g]
    have hPb : Phib ω = (eps * g ω * phi1 ω + (1 - g ω) * phi0 ω)
        * (eps * g ω + (1 - g ω))⁻¹ := by
      rw [← hPhib ω, mul_assoc, mul_inv_cancel₀ (hD ω).ne', mul_one]
    rw [hPb]
    ring
  · have hsplit : rA = (fun ω => rA ω * A ω) + (fun ω => rA ω * (1 - A ω)) := by
      funext ω; simp only [Pi.add_apply]; ring
    rw [hsplit, f1, f0]
    filter_upwards [condExp_add j1 j0 m, q1, q0, hprop, c1A] with ω ha h1 h0 hg' h1g
    rw [ha, Pi.add_apply, h1, h0, Pi.mul_apply, Pi.mul_apply, hg', h1g]
    linear_combination inv_mul_cancel₀ (hD ω).ne'

/-! ## §2 The objects -/

/-- **The compiled derivative's representer**, Theorem 2 + Lemma 2, uncentred. -/
noncomputable def hRepr (rY Y M rA Phi Phib MZW : Ω → ℝ) : Ω → ℝ :=
  fun ω => rY ω * (Y ω - M ω) + rA ω * (Phi ω - Phib ω) + MZW ω

/-- `θ(P) = E_P[Σ_a m(a, Z, W) g_δ(a | W)]`. -/
noncomputable def psi (P : Measure[m₀] Ω) (MZW : Ω → ℝ) : ℝ := ∫ ω, MZW ω ∂P

noncomputable def candidateRaw (P : Measure[m₀] Ω) (rY Y M rA Phi Phib MZW : Ω → ℝ) :
    Ω → ℝ :=
  fun ω => hRepr rY Y M rA Phi Phib MZW ω - psi P MZW

/-! ## §3 The hypotheses -/

/-- `u0 = σ(W)`, `u2 = σ(A, Z, W)` are the intended instances; `g = g(1 | W)` and
`e = e(1 | Z, W)` are the exposure mechanisms at the observation, and
`phi1 = φ(1, W)`, `phi0 = φ(0, W)`. Every field is one of Díaz & Hejazi's definitions or
assumptions; none states a tilt identity (those are derived in §3b). -/
structure TiltLaw (P : Measure[m₀] Ω) (u0 u2 : MeasurableSpace Ω) (eps : ℝ)
    (A g e rY Y M rA Phi Phib MZW phi1 phi0 : Ω → ℝ) : Prop where
  /-- The tilt parameter `ε = exp δ` is positive. -/
  eps_pos : 0 < eps
  le0 : u0 ≤ m₀
  le2 : u2 ≤ m₀
  rY_meas : StronglyMeasurable[u2] rY
  M_meas : StronglyMeasurable[u2] M
  /-- The outcome weight `g_δ(A | W)/e(A | Z, W)` is bounded (positivity, as Díaz &
  Hejazi assume). The tilt weight's bound is derived (`TiltLaw.rA_bdd`). -/
  rY_bdd : ∃ C, ∀ ω, |rY ω| ≤ C
  A_binary : ∀ ω, A ω = 0 ∨ A ω = 1
  /-- Positivity of both exposure mechanisms. -/
  g_pos : ∀ ω, 0 < g ω ∧ g ω < 1
  e_pos : ∀ ω, 0 < e ω ∧ e ω < 1
  Y_L2 : MemLp Y 2 P
  Phi_L2 : MemLp Phi 2 P
  MZW_L2 : MemLp MZW 2 P
  /-- `E[Y | A, Z, W] = m(A, Z, W)`. -/
  nuisance_m : P[Y | u2] =ᵐ[P] M
  /-- `g(1 | W) = P(A = 1 | W)`, the exposure mechanism: `E[A | σ(W)] = g`. -/
  nuisance_g : P[A | u0] =ᵐ[P] g
  /-- `g(1 | W)` is a function of `W`. -/
  g_meas : StronglyMeasurable[u0] g
  /-- Lemma 2's tilt weight: `r_A = g_δ(A | W)/g(A | W) = ε^A/(ε g + 1 − g)`, written
  without dividing. -/
  rA_tilt : ∀ ω, rA ω * (eps * g ω + (1 - g ω)) = eps * A ω + (1 - A ω)
  /-- `φ(1, ·)` and `φ(0, ·)` are functions of `W`. -/
  phi1_meas : StronglyMeasurable[u0] phi1
  phi0_meas : StronglyMeasurable[u0] phi0
  /-- `Φ = φ(A, W)`, for the binary exposure. -/
  Phi_def : ∀ ω, Phi ω = A ω * phi1 ω + (1 - A ω) * phi0 ω
  /-- `Φ̄ = Σ_a φ(a, W) g_δ(a | W)`, written without dividing. -/
  Phib_def : ∀ ω, Phib ω * (eps * g ω + (1 - g ω)) = eps * g ω * phi1 ω + (1 - g ω) * phi0 ω

variable {P : Measure[m₀] Ω} {eps : ℝ} {A g e rY Y M rA Phi Phib MZW phi1 phi0 : Ω → ℝ}

/-! ## §3b What `TiltLaw` implies: the two tilt identities, and the facts about `r_A`
and `Φ̄`

`TiltLaw` states the definitions the tilt identities rest on (`nuisance_g`, `g_meas`,
`rA_tilt`, `phi1_meas`, `phi0_meas`, `Phi_def`, `Phib_def`), not the identities
themselves. They are derived here, with the boundedness and measurability of `r_A`
and the measurability and square-integrability of `Φ̄` that the tilt block uses. -/

/-- The tilt's normaliser `ε g + 1 − g` is positive. -/
theorem TiltLaw.normaliser_pos (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0)
    (ω : Ω) : 0 < eps * g ω + (1 - g ω) := by
  have := D_pos h.eps_pos (h.g_pos ω).1.le (h.g_pos ω).2.le
  linarith

/-- The normaliser is a function of `W`. -/
theorem TiltLaw.normaliser_meas (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    StronglyMeasurable[u0] (fun ω => eps * g ω + (1 - g ω)) :=
  (stronglyMeasurable_const.mul h.g_meas).add (stronglyMeasurable_const.sub h.g_meas)

/-- Lemma 2's tilt weight, divided out: `r_A = ε^A/(ε g + 1 − g)`. -/
theorem TiltLaw.rA_eq (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) (ω : Ω) :
    rA ω = (eps * A ω + (1 - A ω)) * (eps * g ω + (1 - g ω))⁻¹ := by
  rw [← h.rA_tilt ω, mul_assoc, mul_inv_cancel₀ (h.normaliser_pos ω).ne', mul_one]

/-- `Φ̄ = (ε g φ(1, W) + (1 − g) φ(0, W))/(ε g + 1 − g)`. -/
theorem TiltLaw.Phib_eq (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0)
    (ω : Ω) :
    Phib ω = (eps * g ω * phi1 ω + (1 - g ω) * phi0 ω) * (eps * g ω + (1 - g ω))⁻¹ := by
  rw [← h.Phib_def ω, mul_assoc, mul_inv_cancel₀ (h.normaliser_pos ω).ne', mul_one]

/-- **`Φ̄` is a function of `W`**: derived from its definition. -/
theorem TiltLaw.Phib_meas (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    StronglyMeasurable[u0] Phib := by
  have hN : StronglyMeasurable[u0] (fun ω => eps * g ω * phi1 ω + (1 - g ω) * phi0 ω) :=
    ((stronglyMeasurable_const.mul h.g_meas).mul h.phi1_meas).add
      ((stronglyMeasurable_const.sub h.g_meas).mul h.phi0_meas)
  have e : Phib
      = fun ω => (eps * g ω * phi1 ω + (1 - g ω) * phi0 ω) * (eps * g ω + (1 - g ω))⁻¹ :=
    funext h.Phib_eq
  rw [e]
  exact hN.mul h.normaliser_meas.measurable.inv.stronglyMeasurable

/-- **The tilt weight is bounded**, by `max ε 1 / min ε 1`: derived from Lemma 2's
formula (`ε g + 1 − g ≥ min ε 1`), not assumed. -/
theorem TiltLaw.rA_bdd (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    ∃ C, ∀ ω, |rA ω| ≤ C := by
  refine ⟨max eps 1 / min eps 1, fun ω => ?_⟩
  have hD := h.normaliser_pos ω
  have hmin : 0 < min eps 1 := lt_min h.eps_pos one_pos
  have hDm : min eps 1 ≤ eps * g ω + (1 - g ω) := by
    have h1 := min_le_left eps 1
    have h2 := min_le_right eps 1
    have hg := h.g_pos ω
    nlinarith [mul_nonneg (sub_nonneg.mpr h1) hg.1.le,
      mul_nonneg (sub_nonneg.mpr h2) (sub_nonneg.mpr hg.2.le)]
  have hnum0 : 0 ≤ eps * A ω + (1 - A ω) := by
    rcases h.A_binary ω with hA | hA <;> rw [hA] <;> linarith [h.eps_pos]
  have hnum1 : eps * A ω + (1 - A ω) ≤ max eps 1 := by
    rcases h.A_binary ω with hA | hA <;> rw [hA]
    · rw [mul_zero, sub_zero, zero_add]; exact le_max_right _ _
    · rw [mul_one, sub_self, add_zero]; exact le_max_left _ _
  have hr0 : 0 ≤ rA ω := by
    rw [h.rA_eq ω]; exact mul_nonneg hnum0 (inv_nonneg.mpr hD.le)
  rw [abs_of_nonneg hr0, le_div_iff₀ hmin]
  calc rA ω * min eps 1 ≤ rA ω * (eps * g ω + (1 - g ω)) := mul_le_mul_of_nonneg_left hDm hr0
    _ = eps * A ω + (1 - A ω) := h.rA_tilt ω
    _ ≤ max eps 1 := hnum1

/-- The exposure indicator is integrable: otherwise its conditional expectation
would vanish, contradicting `g = E[A | σ(W)] > 0`. -/
theorem TiltLaw.A_integrable [IsProbabilityMeasure P]
    (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) : Integrable A P := by
  by_contra hni
  have h0 : P[A | u0] = 0 := condExp_of_not_integrable hni
  have hz : ∀ᵐ ω ∂P, g ω = 0 := by
    filter_upwards [h.nuisance_g] with ω hω
    rw [← hω, h0]
    rfl
  obtain ⟨ω, hω⟩ := hz.exists
  exact (h.g_pos ω).1.ne' hω

/-- **The tilt weight is measurable**: derived from Lemma 2's formula. -/
theorem TiltLaw.rA_aesm [IsProbabilityMeasure P]
    (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    AEStronglyMeasurable[m₀] rA P := by
  have hA : AEStronglyMeasurable[m₀] A P := h.A_integrable.aestronglyMeasurable
  have hDi : AEStronglyMeasurable[m₀] (fun ω => (eps * g ω + (1 - g ω))⁻¹) P :=
    (h.normaliser_meas.measurable.inv.stronglyMeasurable.mono h.le0).aestronglyMeasurable
  have hN : AEStronglyMeasurable[m₀] (fun ω => eps * A ω + (1 - A ω)) P :=
    (aestronglyMeasurable_const.mul hA).add (aestronglyMeasurable_const.sub hA)
  have e : rA = fun ω => (eps * A ω + (1 - A ω)) * (eps * g ω + (1 - g ω))⁻¹ :=
    funext h.rA_eq
  rw [e]
  exact hN.mul hDi

theorem TiltLaw.tilt_identities [IsProbabilityMeasure P]
    (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    P[fun ω => rA ω * Phi ω | u0] =ᵐ[P] Phib ∧ P[rA | u0] =ᵐ[P] fun _ => (1 : ℝ) := by
  obtain ⟨C, hC⟩ := h.rA_bdd
  exact tilt_identities_of_definitions h.le0 h.eps_pos h.A_binary h.g_pos h.g_meas
    h.A_integrable h.nuisance_g h.rA_aesm hC h.rA_tilt h.phi1_meas h.phi0_meas h.Phi_def
    h.Phib_def h.Phi_L2

/-- **The tilt average of `φ`** under `P`'s exposure law given `W`: derived. -/
theorem TiltLaw.tilt_phi [IsProbabilityMeasure P]
    (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    P[fun ω => rA ω * Phi ω | u0] =ᵐ[P] Phib :=
  h.tilt_identities.1

/-- **The tilted law has total mass one** given `W`: derived. -/
theorem TiltLaw.tilt_one [IsProbabilityMeasure P]
    (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    P[rA | u0] =ᵐ[P] fun _ => (1 : ℝ) :=
  h.tilt_identities.2

/-- **`Φ̄` is square-integrable**: derived, as the conditional expectation of the
`L²` function `r_A Φ` (`tilt_phi`). -/
theorem TiltLaw.Phib_L2 [IsProbabilityMeasure P]
    (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) : MemLp Phib 2 P := by
  obtain ⟨C, hC⟩ := h.rA_bdd
  have hrp : MemLp (fun ω => rA ω * Phi ω) 2 P :=
    memLp2_mul_of_bounded h.rA_aesm (Filter.Eventually.of_forall hC) h.Phi_L2
  exact MemLp.ae_eq h.tilt_phi (hrp.condExp (m := u0))

/-! ## §4 Square-integrability and centring -/

section Core

variable [IsProbabilityMeasure P]

theorem blockY (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    MemLp (fun ω => rY ω * (Y ω - M ω)) 2 P ∧ ∫ ω, rY ω * (Y ω - M ω) ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.rY_bdd
  exact weighted_residual_memLp_and_mean_zero (m := u2) h.le2 h.rY_meas
    (Filter.Eventually.of_forall hC) h.M_meas h.Y_L2 h.nuisance_m

theorem blockA (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    MemLp (fun ω => rA ω * (Phi ω - Phib ω)) 2 P
      ∧ ∫ ω, rA ω * (Phi ω - Phib ω) ∂P = 0 := by
  obtain ⟨C, hC⟩ := h.rA_bdd
  exact tilt_block_memLp_and_mean_zero (m := u0) h.le0 h.rA_aesm
    (Filter.Eventually.of_forall hC) h.Phi_L2 h.Phib_meas h.Phib_L2 h.tilt_phi h.tilt_one

theorem hRepr_memLp (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    MemLp (hRepr rY Y M rA Phi Phib MZW) 2 P :=
  ((blockY h).1.add (blockA h).1).add h.MZW_L2

theorem hRepr_integral (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    ∫ ω, hRepr rY Y M rA Phi Phib MZW ω ∂P = psi P MZW := by
  have i1 := (blockY h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := (blockA h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i3 := h.MZW_L2.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have s2 : ∫ ω, hRepr rY Y M rA Phi Phib MZW ω ∂P
      = ∫ ω, (rY ω * (Y ω - M ω) + rA ω * (Phi ω - Phib ω)) ∂P + ∫ ω, MZW ω ∂P :=
    integral_add (i1.add i2) i3
  have s1 : ∫ ω, (rY ω * (Y ω - M ω) + rA ω * (Phi ω - Phib ω)) ∂P
      = ∫ ω, rY ω * (Y ω - M ω) ∂P + ∫ ω, rA ω * (Phi ω - Phib ω) ∂P :=
    integral_add i1 i2
  rw [s2, s1, (blockY h).2, (blockA h).2]
  simp [psi]

theorem candidate_memLp_and_mean_zero (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    MemLp (candidateRaw P rY Y M rA Phi Phib MZW) 2 P
      ∧ ∫ ω, candidateRaw P rY Y M rA Phi Phib MZW ω ∂P = 0 := by
  have hh := hRepr_memLp h
  have hint : Integrable (hRepr rY Y M rA Phi Phib MZW) P := hh.integrable (by norm_num)
  constructor
  · show MemLp (fun ω => hRepr rY Y M rA Phi Phib MZW ω - psi P MZW) 2 P
    exact hh.sub (memLp_const _)
  · show ∫ ω, (hRepr rY Y M rA Phi Phib MZW ω - psi P MZW) ∂P = 0
    rw [integral_sub hint (integrable_const _), hRepr_integral h]
    simp

end Core

/-! ## §5 The certificate -/

section Certificate

variable [IsProbabilityMeasure P]

noncomputable def candidate (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    CandidateIF P where
  raw := candidateRaw P rY Y M rA Phi Phib MZW
  memLp2 := (candidate_memLp_and_mean_zero h).1
  mean_zero := (candidate_memLp_and_mean_zero h).2

/-- **The pathwise derivative** `dθ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def derivCLM (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((hRepr_memLp h).toLp (hRepr rY Y M rA Phi Phib MZW))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (hRepr_memLp h).toLp (hRepr rY Y M rA Phi Phib MZW)
        - (∫ ω, hRepr rY Y M rA Phi Phib MZW ω ∂P) • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := (hRepr_memLp h).coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub ((hRepr_memLp h).toLp (hRepr rY Y M rA Phi Phib MZW))
    ((∫ ω, hRepr rY Y M rA Phi Phib MZW ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, hRepr rY Y M rA Phi Phib MZW ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3]
  simp only [candidate, candidateRaw]
  rw [hRepr_integral h]
  ring

theorem eif_clause (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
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

/-- **Headline.** The stochastic-mediation candidate is the
efficient influence function of `dθ = ⟪hRepr, ·⟫` on the full nonparametric
tangent space. -/
theorem stochastic_mediation_tilt_isEIF
    (h : TiltLaw P u0 u2 eps A g e rY Y M rA Phi Phib MZW phi1 phi0) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

#print axioms D_pos
#print axioms tilt_identities_of_definitions
#print axioms TiltLaw.rA_bdd
#print axioms TiltLaw.rA_aesm
#print axioms TiltLaw.Phib_meas
#print axioms TiltLaw.tilt_phi
#print axioms TiltLaw.tilt_one
#print axioms TiltLaw.Phib_L2
#print axioms tilt_block_memLp_and_mean_zero
#print axioms hRepr_memLp
#print axioms hRepr_integral
#print axioms stochastic_mediation_tilt_isEIF

end AutoEIF.StochasticMediationTilt
