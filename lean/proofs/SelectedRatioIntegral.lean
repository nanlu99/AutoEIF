import AutoEIF.CondExpPath

/-!
# An L1 outer-integral rule for a selected conditional-ratio curve

The coefficients are fixed functions on an arbitrary measure space. Uniform
overlap and an integrable envelope suffice; neither bounded outcomes nor a
finite measure are assumed. This calculus lemma does not identify coefficients
with a source's conditional expectations or certify a candidate representer.
-/

open MeasureTheory
open AutoEIF.CondExpPath

namespace AutoEIF.SelectedRatioIntegral

private noncomputable def weightedRatio (a b c v t : ℝ) : ℝ :=
  (1 + t * v) * ((a + t * b) / (1 + t * c))

private noncomputable def weightedRatioDeriv (a b c v t : ℝ) : ℝ :=
  v * ((a + t * b) / (1 + t * c)) +
    (1 + t * v) * ((b - a * c) / (1 + t * c) ^ 2)

private theorem hasDerivAt_weightedRatio (a b c v t : ℝ)
    (hd : 1 + t * c ≠ 0) :
    HasDerivAt (weightedRatio a b c v) (weightedRatioDeriv a b c v t) t := by
  have hn : HasDerivAt (fun x : ℝ => a + x * b) b t := by
    simpa using ((hasDerivAt_id t).mul_const b).const_add a
  have hd' : HasDerivAt (fun x : ℝ => 1 + x * c) c t := by
    simpa using ((hasDerivAt_id t).mul_const c).const_add (1 : ℝ)
  have hq : HasDerivAt (fun x : ℝ => (a + x * b) / (1 + x * c))
      ((b - a * c) / (1 + t * c) ^ 2) t := by
    convert hn.div hd' hd using 1 <;> ring
  have hv : HasDerivAt (fun x : ℝ => 1 + x * v) v t := by
    simpa using ((hasDerivAt_id t).mul_const v).const_add (1 : ℝ)
  exact hv.mul hq

/-- A pointwise bound. In the integral theorem `K` varies with the observation
and is integrable; it is not a global bound on the outcome. -/
private theorem weightedRatioDeriv_bound {a b c v t K M : ℝ}
    (hK : 0 ≤ K) (hM : 0 < M) (ha : |a| ≤ K) (hb : |b| ≤ K * M)
    (hc : |c| ≤ M) (hv : |v| ≤ M) (ht : |t| < 1 / (2 * M)) :
    |weightedRatioDeriv a b c v t| ≤ 20 * K * M := by
  have htM : |t| * M < 1 / 2 := by
    have := abs_t_mul_M_lt_one (by positivity : 0 < 2 * M) ht
    nlinarith
  have htc : |t * c| ≤ |t| * M := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hc (abs_nonneg _)
  have htv : |t * v| ≤ |t| * M := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hv (abs_nonneg _)
  have hden : 1 / 2 < 1 + t * c := by
    have := (abs_le.mp htc).1
    linarith
  have hnum : |a + t * b| ≤ 2 * K := by
    calc |a + t * b| ≤ |a| + |t * b| := abs_add_le _ _
      _ ≤ K + |t| * (K * M) := by
        rw [abs_mul]
        exact add_le_add ha (mul_le_mul_of_nonneg_left hb (abs_nonneg _))
      _ ≤ 2 * K := by
        nlinarith [mul_nonneg hK (sub_nonneg.mpr htM.le)]
  have hq : |(a + t * b) / (1 + t * c)| ≤ 4 * K := by
    rw [abs_div, abs_of_pos (by linarith : 0 < 1 + t * c),
      div_le_iff₀ (by linarith)]
    nlinarith [mul_nonneg hK (sub_nonneg.mpr hden.le)]
  have hbc : |b - a * c| ≤ 2 * K * M := by
    calc |b - a * c| ≤ |b| + |a * c| := by simpa using abs_sub_le b 0 (a * c)
      _ ≤ K * M + K * M := by
        rw [abs_mul]
        exact add_le_add hb (mul_le_mul ha hc (abs_nonneg _) hK)
      _ = 2 * K * M := by ring
  have hqd : |(b - a * c) / (1 + t * c) ^ 2| ≤ 8 * K * M := by
    rw [abs_div, abs_of_nonneg (sq_nonneg (1 + t * c)),
      div_le_iff₀ (sq_pos_of_pos (by linarith))]
    have hsq : 1 / 4 ≤ (1 + t * c) ^ 2 := by nlinarith
    nlinarith [mul_nonneg (by positivity : 0 ≤ K * M) (sub_nonneg.mpr hsq)]
  have hw : |1 + t * v| ≤ 2 := by
    calc |1 + t * v| ≤ |(1 : ℝ)| + |t * v| := abs_add_le _ _
      _ ≤ 2 := by norm_num at *; linarith
  unfold weightedRatioDeriv
  calc
    |v * ((a + t * b) / (1 + t * c)) +
        (1 + t * v) * ((b - a * c) / (1 + t * c) ^ 2)|
      ≤ |v| * |(a + t * b) / (1 + t * c)| +
        |1 + t * v| * |(b - a * c) / (1 + t * c) ^ 2| := by
          calc
            _ ≤ |v * ((a + t * b) / (1 + t * c))| +
                |(1 + t * v) * ((b - a * c) / (1 + t * c) ^ 2)| :=
              abs_add_le _ _
            _ = _ := by rw [abs_mul, abs_mul]
    _ ≤ M * (4 * K) + 2 * (8 * K * M) := by gcongr
    _ = 20 * K * M := by ring

/-- Normalization changes neither the curve nor its zero-denominator
convention; this identity needs only the baseline denominator to be nonzero. -/
private theorem weightedRatio_normalize (a b d c v t : ℝ) (hd : d ≠ 0) :
    weightedRatio (a / d) (b / d) (c / d) v t =
      (1 + t * v) * ((a + t * b) / (d + t * c)) := by
  have hn : a / d + t * (b / d) = (a + t * b) / d := by ring
  have hden : 1 + t * (c / d) = (d + t * c) / d := by
    rw [add_div, div_self hd]
    ring
  unfold weightedRatio
  rw [hn, hden, div_div_div_cancel_right₀ hd]

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Differentiate the complete weighted ratio integral using an L1 envelope
and uniform positive overlap. All differentiation and domination claims are
derived from the displayed coefficient hypotheses. -/
theorem hasDerivAt_integral_weighted_ratio
    (P : Measure[m₀] Ω) (A B D C V H : Ω → ℝ)
    (hA : AEStronglyMeasurable A P)
    (hB : AEStronglyMeasurable B P)
    (hD : AEStronglyMeasurable D P)
    (hC : AEStronglyMeasurable C P)
    (hV : AEStronglyMeasurable V P)
    (hH : Integrable H P)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hb : ∀ᵐ ω ∂P,
      ε ≤ D ω ∧ |A ω| ≤ H ω ∧ |B ω| ≤ M * H ω ∧
      |C ω| ≤ M * D ω ∧ |V ω| ≤ M) :
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        (1 + t * V ω) * ((A ω + t * B ω) / (D ω + t * C ω)) ∂P)
      (∫ ω, V ω * A ω / D ω + B ω / D ω
        - A ω * C ω / (D ω)^2 ∂P) 0 := by
  let a := fun ω => A ω / D ω
  let b := fun ω => B ω / D ω
  let c := fun ω => C ω / D ω
  let K := fun ω => H ω / ε
  have ham : AEStronglyMeasurable a P := hA.div₀ hD
  have hbm : AEStronglyMeasurable b P := hB.div₀ hD
  have hcm : AEStronglyMeasurable c P := hC.div₀ hD
  have hKi : Integrable K P := hH.div_const ε
  have hnorm : ∀ᵐ ω ∂P, 0 ≤ K ω ∧ |a ω| ≤ K ω ∧
      |b ω| ≤ K ω * M ∧ |c ω| ≤ M ∧ |V ω| ≤ M := by
    filter_upwards [hb] with ω h
    have hεD : ε ≤ D ω := h.1
    have hd : 0 < D ω := lt_of_lt_of_le hε h.1
    have hH0 : 0 ≤ H ω := (abs_nonneg (A ω)).trans h.2.1
    have ha : |a ω| ≤ K ω := by
      dsimp [a, K]
      rw [abs_div, abs_of_pos hd]
      calc |A ω| / D ω ≤ H ω / D ω :=
          div_le_div_of_nonneg_right h.2.1 hd.le
        _ ≤ H ω / ε := by gcongr
    have hb' : |b ω| ≤ K ω * M := by
      dsimp [b, K]
      rw [abs_div, abs_of_pos hd]
      calc |B ω| / D ω ≤ (M * H ω) / D ω :=
          div_le_div_of_nonneg_right h.2.2.1 hd.le
        _ ≤ (M * H ω) / ε := by gcongr
        _ = H ω / ε * M := by ring
    have hc : |c ω| ≤ M := by
      dsimp [c]
      rw [abs_div, abs_of_pos hd, div_le_iff₀ hd]
      exact h.2.2.2.1
    exact ⟨div_nonneg hH0 hε.le, ha, hb', hc, h.2.2.2.2⟩
  let F := fun t ω => weightedRatio (a ω) (b ω) (c ω) (V ω) t
  let F' := fun t ω => weightedRatioDeriv (a ω) (b ω) (c ω) (V ω) t
  have hFm (t : ℝ) : AEStronglyMeasurable (F t) P := by
    dsimp [F, weightedRatio]
    exact (aestronglyMeasurable_const.add (aestronglyMeasurable_const.mul hV)).mul
      ((ham.add (aestronglyMeasurable_const.mul hbm)).div₀
        (aestronglyMeasurable_const.add (aestronglyMeasurable_const.mul hcm)))
  have hFi : Integrable (F 0) P := by
    refine hKi.mono' (hFm 0) ?_
    filter_upwards [hnorm] with ω h
    simpa [F, weightedRatio, Real.norm_eq_abs] using h.2.1
  have hF'm : AEStronglyMeasurable (F' 0) P := by
    simpa [F', weightedRatioDeriv] using
      ((hV.mul ham).add (hbm.sub (ham.mul hcm)))
  have hbound : ∀ᵐ ω ∂P, ∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * M)),
      ‖F' t ω‖ ≤ 20 * K ω * M := by
    filter_upwards [hnorm] with ω h t ht
    exact weightedRatioDeriv_bound h.1 hM h.2.1 h.2.2.1 h.2.2.2.1 h.2.2.2.2
      (by simpa [Real.dist_eq] using ht)
  have hdiff : ∀ᵐ ω ∂P, ∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * M)),
      HasDerivAt (fun x => F x ω) (F' t ω) t := by
    filter_upwards [hnorm] with ω h t ht
    apply hasDerivAt_weightedRatio
    have ht' : |t| < 1 / M := by
      have ht'' : |t| < 1 / (2 * M) := by simpa [Real.dist_eq] using ht
      have : 1 / (2 * M) < 1 / M := one_div_lt_one_div_of_lt hM (by linarith)
      exact ht''.trans this
    exact ne_of_gt (affine_density_pos hM (fun _ : Unit => h.2.2.2.1) ht' ())
  have hd := (hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / (2 * M)))
    (Filter.Eventually.of_forall hFm) hFi hF'm hbound
    ((hKi.const_mul 20).mul_const M) hdiff).2
  have hrate : (∫ ω, F' 0 ω ∂P) =
      ∫ ω, V ω * A ω / D ω + B ω / D ω - A ω * C ω / (D ω)^2 ∂P := by
    apply integral_congr_ae
    filter_upwards [hb] with ω h
    have hd0 : D ω ≠ 0 := ne_of_gt (lt_of_lt_of_le hε h.1)
    simp only [F', weightedRatioDeriv, zero_mul, add_zero, zero_add,
      one_mul, one_pow, div_one]
    dsimp [a, b, c]
    field_simp [hd0] <;> ring
  rw [hrate] at hd
  refine hd.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)
  apply integral_congr_ae
  filter_upwards [hb] with ω h
  exact (weightedRatio_normalize (A ω) (B ω) (D ω) (C ω) (V ω) t
    (ne_of_gt (lt_of_lt_of_le hε h.1))).symm

end AutoEIF.SelectedRatioIntegral
