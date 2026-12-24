import AutoEIF.CondExpIntegrablePath
import AutoEIF.SelectedRatioIntegral

/-!
# A selected conditional mean integrated under a fixed external measure

The outer measure Q stays fixed, while both conditional moments use P_t.
Absolute continuity Q ≪ P transports baseline conditional bounds; local
equivalence P_t ~ P transports each time's Bayes identity to Q separately.
No common null set for all path times or pointwise derivative of a chosen
conditional-expectation version is required.

Only I*g must be integrable under P. The conditional absolute-outcome envelope
must separately be integrable under Q, and uniform selected overlap is stated
Q-almost everywhere. Absolute continuity alone implies neither requirement.
The selector may be any measurable function in [0,1], including different
selected events. Q need not be a probability measure or have finite support.

This is a generic same-observation-space source derivative along bounded
affine paths. A finite-coordinate lift, or a continuous-coordinate change of
measure, must separately identify an original density-ratio DSL source with
this functional. There is no candidate, L2, efficiency or all-QMD conclusion.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath
open AutoEIF.CondExpIntegrablePath
open AutoEIF.SelectedRatioIntegral

namespace AutoEIF.FixedSelectedMeanPath

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Conditional domination applied to both signs. The conclusion is under
the conditioning measure; callers transport it explicitly when integrating
under a different fixed measure. -/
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

/-- Differentiate the actual moving conditional ratio under fixed Q.
The mean-zero premise records the statistical probability-path restriction;
the scalar calculus itself also applies to finite positive affine tilts. -/
theorem hasDerivAt_fixedSelectedMean_affine {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P Q : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (hQP : Q ≪ P) (I g s : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hH : Integrable (P[fun ω => |I ω * g ω| | m]) Q)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hD : ∀ᵐ ω ∂Q, ε ≤ (P[I | m]) ω)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    let A := P[fun ω => I ω * g ω | m]
    let B := P[fun ω => I ω * g ω * s ω | m]
    let D := P[I | m]
    let C := P[fun ω => I ω * s ω | m]
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        (((affinePath P s t)[fun x => I x * g x | m]) ω)
          / (((affinePath P s t)[I | m]) ω) ∂Q)
      (∫ ω, B ω / D ω - A ω * C ω / (D ω)^2 ∂Q) 0 := by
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
  have hb : ∀ᵐ ω ∂Q, ε ≤ D ω ∧ |A ω| ≤ H ω ∧
      |B ω| ≤ M * H ω ∧ |C ω| ≤ M * D ω ∧ |(0 : ℝ)| ≤ M := by
    filter_upwards [hD, hQP.ae_le hAb, hQP.ae_le hBb, hQP.ae_le hCb]
      with ω hd ha hb hc
    exact ⟨hd, ha, hb, hc, by simpa only [abs_zero] using hM.le⟩
  have hd := hasDerivAt_integral_weighted_ratio Q A B D C (fun _ => 0) H
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    aestronglyMeasurable_const hH hε hM hb
  have hfixed : HasDerivAt
      (fun t : ℝ => ∫ ω, (A ω + t * B ω) / (D ω + t * C ω) ∂Q)
      (∫ ω, B ω / D ω - A ω * C ω / (D ω)^2 ∂Q) 0 := by
    simpa only [mul_zero, add_zero, one_mul, zero_mul, zero_div, zero_add] using hd
  refine hfixed.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  have hApath := condExp_affinePath_of_integrable hm P hM hs hsb hIg ht'
  have hDpath := condExp_affinePath_of_integrable hm P hM hs hsb hIi ht'
  have hreverse : P ≪ affinePath P s t := affinePath_reverse_ac P hs hM hsb ht'
  have hAQ := hQP.ae_le (hreverse.ae_le hApath)
  have hDQ := hQP.ae_le (hreverse.ae_le hDpath)
  have hTpos : ∀ᵐ ω ∂Q, 0 < 1 + t * (P[s | m]) ω :=
    hQP.ae_le (condExp_denom_pos P hM hsb ht')
  apply integral_congr_ae
  filter_upwards [hAQ, hDQ, hTpos] with ω ha hd htpos
  rw [ha, hd]
  exact div_div_div_cancel_right₀ (ne_of_gt htpos) _ _

end AutoEIF.FixedSelectedMeanPath
