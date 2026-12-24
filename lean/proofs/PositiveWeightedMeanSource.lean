import AutoEIF.SelectedMeanPath

/-!
# Positive fixed weights in the moving conditional-mean source

For a law-independent measurable weight l ≤ w ≤ K with l > 0 and K > 0,
rescale I = w / K and use the selected-mean source calculus. The
conditional lower bound l / K follows from monotonicity, not from a propensity
overlap assumption. Only w * g is assumed integrable.

The source equality under rescaling is proved for each measure Q separately.
It supplies every local affine-path parameter without asserting a common null
set for moving conditional-expectation versions. No final derivative, original
branch-source identity, candidate equality, L2 regularity or efficiency premise
is assumed. This file does not identify the branches of the single-stage
incremental propensity intervention with this weighted source, and does not cover
the moving inner child of the two-stage intervention.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.PositiveWeightedMeanSource

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

private theorem condExp_div_const (Q : Measure[m₀] Ω) (f : Ω → ℝ)
    (m : MeasurableSpace Ω) (K : ℝ) :
    Q[fun ω => f ω / K | m] =ᵐ[Q] fun ω => (Q[f | m]) ω / K := by
  have h := condExp_smul (𝕜 := ℝ) (μ := Q) K⁻¹ f m
  change Q[fun ω => K⁻¹ * f ω | m] =ᵐ[Q]
    (fun ω => K⁻¹ * (Q[f | m]) ω) at h
  simpa only [div_eq_mul_inv, mul_comm] using h

private theorem condExp_rescaled_mul (Q : Measure[m₀] Ω) (w f : Ω → ℝ)
    (m : MeasurableSpace Ω) (K : ℝ) :
    Q[fun ω => (w ω / K) * f ω | m] =ᵐ[Q]
      fun ω => (Q[fun x => w x * f x | m]) ω / K := by
  have he : (fun ω => (w ω / K) * f ω) = fun ω => (w ω * f ω) / K := by
    funext ω
    ring
  rw [he]
  exact condExp_div_const Q (fun ω => w ω * f ω) m K

/-- Rescaling a fixed weight by a nonzero constant preserves the actual
conditional-ratio source under every measure Q. This uses Mathlib's
conditional-expectation scalar rule and its total division convention; no
source-equality or derivative hypothesis is needed. -/
theorem integral_condExp_ratio_rescale (Q : Measure[m₀] Ω)
    (m : MeasurableSpace Ω) (w g : Ω → ℝ) {K : ℝ} (hK : K ≠ 0) :
    (∫ ω, (Q[fun x => (w x / K) * g x | m]) ω /
      (Q[fun x => w x / K | m]) ω ∂Q) =
    ∫ ω, (Q[fun x => w x * g x | m]) ω / (Q[w | m]) ω ∂Q := by
  apply integral_congr_ae
  filter_upwards [condExp_rescaled_mul Q w g m K, condExp_div_const Q w m K]
    with ω hA hD
  rw [hA, hD]
  exact div_div_div_cancel_right₀ hK _ _

/-- The full current-law weighted conditional-mean source along a bounded
mean-zero affine path. Both conditional moments and the outer law move.
The derivative is expressed using the source's unscaled baseline moments. -/
theorem hasDerivAt_positiveWeightedMean_affine {m : MeasurableSpace Ω}
    (hm : m ≤ m₀) (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (w g s : Ω → ℝ) (hw : Measurable[m₀] w)
    {l K M : ℝ} (hl : 0 < l) (hK : 0 < K)
    (hwb : ∀ ω, l ≤ w ω ∧ w ω ≤ K)
    (hwg : Integrable (fun ω => w ω * g ω) P)
    (hM : 0 < M) (hs : Measurable[m₀] s)
    (hsb : ∀ ω, |s ω| ≤ M) (hsmean : ∫ ω, s ω ∂P = 0) :
    let A := P[fun ω => w ω * g ω | m]
    let B := P[fun ω => w ω * g ω * s ω | m]
    let D := P[w | m]
    let C := P[fun ω => w ω * s ω | m]
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        ((affinePath P s t)[fun x => w x * g x | m]) ω /
          ((affinePath P s t)[w | m]) ω ∂(affinePath P s t))
      (∫ ω, s ω * A ω / D ω + B ω / D ω -
        A ω * C ω / (D ω)^2 ∂P) 0 := by
  dsimp only
  let I : Ω → ℝ := fun ω => w ω / K
  have hI : Measurable[m₀] I := hw.div_const K
  have hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1 := by
    intro ω
    exact ⟨div_nonneg (hl.le.trans (hwb ω).1) hK.le,
      (div_le_one hK).mpr (hwb ω).2⟩
  have hIg : Integrable (fun ω => I ω * g ω) P := by
    refine (hwg.div_const K).congr ?_
    exact Filter.Eventually.of_forall (fun ω => by dsimp [I]; ring)
  have hIi : Integrable I P := by
    apply integrable_of_bounded hI.stronglyMeasurable.aestronglyMeasurable (K := 1)
    exact Filter.Eventually.of_forall (fun ω => by
      rw [abs_of_nonneg (hIb ω).1]
      exact (hIb ω).2)
  have hIlower : (fun _ : Ω => l / K) ≤ᵐ[P] I :=
    Filter.Eventually.of_forall (fun ω =>
      div_le_div_of_nonneg_right (hwb ω).1 hK.le)
  have hD : ∀ᵐ ω ∂P, l / K ≤ (P[I | m]) ω := by
    have hmono := condExp_mono (m := m) (integrable_const (l / K)) hIi hIlower
    simpa only [condExp_const hm (l / K)] using hmono
  have hd := AutoEIF.SelectedMeanPath.hasDerivAt_selectedMean_affine hm P I g s
    hI hIb hIg (div_pos hl hK) hM hD hs hsb hsmean
  dsimp only at hd
  have hA := condExp_rescaled_mul P w g m K
  have hB : P[fun ω => I ω * g ω * s ω | m] =ᵐ[P]
      fun ω => (P[fun x => w x * g x * s x | m]) ω / K := by
    simpa only [I, mul_assoc] using
      (condExp_rescaled_mul P w (fun ω => g ω * s ω) m K)
  have hC := condExp_rescaled_mul P w s m K
  have hDscale := condExp_div_const P w m K
  have hrate :
      (∫ ω, s ω * (P[fun x => I x * g x | m]) ω / (P[I | m]) ω +
        (P[fun x => I x * g x * s x | m]) ω / (P[I | m]) ω -
        (P[fun x => I x * g x | m]) ω * (P[fun x => I x * s x | m]) ω /
          ((P[I | m]) ω)^2 ∂P) =
      ∫ ω, s ω * (P[fun x => w x * g x | m]) ω / (P[w | m]) ω +
        (P[fun x => w x * g x * s x | m]) ω / (P[w | m]) ω -
        (P[fun x => w x * g x | m]) ω * (P[fun x => w x * s x | m]) ω /
          ((P[w | m]) ω)^2 ∂P := by
    apply integral_congr_ae
    filter_upwards [hA, hB, hC, hDscale] with ω ha hb hc hd'
    dsimp [I] at hb ⊢
    rw [ha, hb, hc, hd']
    by_cases hzero : (P[w | m]) ω = 0
    · simp [hzero]
    · field_simp [ne_of_gt hK, hzero] <;> ring
  rw [hrate] at hd
  refine hd.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)
  exact (integral_condExp_ratio_rescale (affinePath P s t) m w g
    (ne_of_gt hK)).symm

end AutoEIF.PositiveWeightedMeanSource
