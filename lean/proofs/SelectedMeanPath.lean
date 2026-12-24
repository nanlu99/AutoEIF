import AutoEIF.CondExpIntegrablePath
import AutoEIF.SelectedRatioIntegral

/-!
# The complete moving selected-mean source along an affine path

The source is the outer average of the ratio of two conditional moments, both
under the moving law. Only the selected outcome `I * g` must be integrable.
The fixed baseline coefficients have a common integrable envelope. Bayes is
used separately for each local parameter, under that parameter's measure;
no common null set for moving conditional-expectation versions is asserted.

This is a scalar source derivative, not a candidate or efficiency certificate.
The mean-zero score premise records the probability-path restriction; the
calculus argument also holds for the corresponding finite positive tilts.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath
open AutoEIF.CondExpIntegrablePath
open AutoEIF.SelectedRatioIntegral

namespace AutoEIF.SelectedMeanPath

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Conditional domination from monotonicity applied to both signs. -/
private theorem condExp_abs_le_condExp {m : MeasurableSpace Ω}
    {P : Measure[m₀] Ω} {f h : Ω → ℝ}
    (hf : Integrable f P) (hh : Integrable h P)
    (hbound : ∀ᵐ ω ∂P, |f ω| ≤ h ω) :
    ∀ᵐ ω ∂P, |(P[f | m]) ω| ≤ (P[h | m]) ω := by
  have hu : f ≤ᵐ[P] h := by
    filter_upwards [hbound] with ω hb
    exact (le_abs_self (f ω)).trans hb
  have hl : -f ≤ᵐ[P] h := by
    filter_upwards [hbound] with ω hb
    exact (neg_le_abs (f ω)).trans hb
  filter_upwards [condExp_mono hf hh hu, condExp_mono hf.neg hh hl,
    condExp_neg (μ := P) f m] with ω hu' hl' hn
  have hn' : (P[-f | m]) ω = -(P[f | m]) ω := by
    simpa only [Pi.neg_apply] using hn
  rw [hn'] at hl'
  exact abs_le.mpr ⟨by linarith, hu'⟩

/-- Derivative of the actual selected-mean source, with all three laws moving.
No global bound or integrability assumption on the unselected outcome is used. -/
theorem hasDerivAt_selectedMean_affine {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (I g s : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hD : ∀ᵐ ω ∂P, ε ≤ (P[I | m]) ω)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    let A := P[fun ω => I ω * g ω | m]
    let B := P[fun ω => I ω * g ω * s ω | m]
    let D := P[I | m]
    let C := P[fun ω => I ω * s ω | m]
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        (((affinePath P s t)[fun x => I x * g x | m]) ω)
          / (((affinePath P s t)[I | m]) ω) ∂(affinePath P s t))
      (∫ ω, s ω * A ω / D ω + B ω / D ω
        - A ω * C ω / (D ω)^2 ∂P) 0 := by
  dsimp only
  let A := P[fun ω => I ω * g ω | m]
  let B := P[fun ω => I ω * g ω * s ω | m]
  let D := P[I | m]
  let C := P[fun ω => I ω * s ω | m]
  let H := P[fun ω => |I ω * g ω| | m]
  have hIi : Integrable I P := by
    apply integrable_of_bounded (μ := P) hI.stronglyMeasurable.aestronglyMeasurable
      (K := 1)
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_of_nonneg (hIb ω).1]
      exact (hIb ω).2
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb
  have hIgs : Integrable (fun ω => I ω * g ω * s ω) P :=
    hIg.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hIs : Integrable (fun ω => I ω * s ω) P :=
    hIi.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hHi : Integrable H P := integrable_condExp
  have hAb : ∀ᵐ ω ∂P, |A ω| ≤ H ω :=
    condExp_abs_le_condExp hIg hIg.abs
      (Filter.Eventually.of_forall fun _ => le_rfl)
  have hBraw : ∀ᵐ ω ∂P, |B ω| ≤
      (P[fun x => M * |I x * g x| | m]) ω := by
    apply condExp_abs_le_condExp hIgs (hIg.abs.const_mul M)
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_mul]
      calc |I ω * g ω| * |s ω| ≤ |I ω * g ω| * M :=
          mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg _)
        _ = M * |I ω * g ω| := mul_comm _ _
  have hMH : P[fun ω => M * |I ω * g ω| | m] =ᵐ[P]
      fun ω => M * H ω := by
    simpa [H, smul_eq_mul] using
      (condExp_smul (𝕜 := ℝ) (μ := P) M (fun ω => |I ω * g ω|) m)
  have hBb : ∀ᵐ ω ∂P, |B ω| ≤ M * H ω := by
    filter_upwards [hBraw, hMH] with ω hb he
    rwa [he] at hb
  have hCraw : ∀ᵐ ω ∂P, |C ω| ≤ (P[fun x => M * I x | m]) ω := by
    apply condExp_abs_le_condExp hIs (hIi.const_mul M)
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_mul, abs_of_nonneg (hIb ω).1]
      calc I ω * |s ω| ≤ I ω * M :=
          mul_le_mul_of_nonneg_left (hsb ω) (hIb ω).1
        _ = M * I ω := mul_comm _ _
  have hMD : P[fun ω => M * I ω | m] =ᵐ[P] fun ω => M * D ω := by
    simpa [D, smul_eq_mul] using (condExp_smul (𝕜 := ℝ) (μ := P) M I m)
  have hCb : ∀ᵐ ω ∂P, |C ω| ≤ M * D ω := by
    filter_upwards [hCraw, hMD] with ω hb he
    rwa [he] at hb
  have hb : ∀ᵐ ω ∂P, ε ≤ D ω ∧ |A ω| ≤ H ω ∧
      |B ω| ≤ M * H ω ∧ |C ω| ≤ M * D ω ∧ |s ω| ≤ M := by
    filter_upwards [hD, hAb, hBb, hCb] with ω hd ha hb hc
    exact ⟨hd, ha, hb, hc, hsb ω⟩
  have hd := hasDerivAt_integral_weighted_ratio P A B D C s H
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    hs.stronglyMeasurable.aestronglyMeasurable hHi hε hM hb
  refine hd.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  have hApath := condExp_affinePath_of_integrable hm P hM hs hsb hIg ht'
  have hDpath := condExp_affinePath_of_integrable hm P hM hs hsb hIi ht'
  have hTpos : ∀ᵐ ω ∂(affinePath P s t), 0 < 1 + t * (P[s | m]) ω :=
    (affinePath_ac P s t).ae_le (condExp_denom_pos P hM hsb ht')
  calc
    (∫ ω, (((affinePath P s t)[fun x => I x * g x | m]) ω)
        / (((affinePath P s t)[I | m]) ω) ∂(affinePath P s t))
      = ∫ ω, (A ω + t * B ω) / (D ω + t * C ω) ∂(affinePath P s t) := by
        apply integral_congr_ae
        filter_upwards [hApath, hDpath, hTpos] with ω ha hd htpos
        rw [ha, hd]
        exact div_div_div_cancel_right₀ (ne_of_gt htpos) _ _
    _ = ∫ ω, (1 + t * s ω) * ((A ω + t * B ω) / (D ω + t * C ω)) ∂P :=
      integral_affinePath P s t hs (fun ω => (affine_density_pos hM hsb ht' ω).le)
        (fun ω => (A ω + t * B ω) / (D ω + t * C ω))

end AutoEIF.SelectedMeanPath
