import AutoEIF.SelectedRatioIntegral

/-!
# Dominated differentiation with two fixed affine normalizers

Pure integral calculus on an arbitrary measure. The coefficients are fixed
functions, not moving conditional kernels. The lower bounds are bounds on the
two normalizers, not propensity overlap. Identifying this curve with an original
nested conditional source is a separate obligation, including measurability,
nesting, pullout and integrability. No source-case or EIF acceptance is asserted.
-/

open MeasureTheory
open AutoEIF.CondExpPath

namespace AutoEIF.SelectedProductRatioIntegral

private noncomputable def ratio (v c t : ℝ) : ℝ :=
  (1 + t * v) / (1 + t * c)

private noncomputable def ratioDeriv (v c t : ℝ) : ℝ :=
  (v - c) / (1 + t * c) ^ 2

private theorem hasDerivAt_ratio (v c t : ℝ) (hd : 1 + t * c ≠ 0) :
    HasDerivAt (ratio v c) (ratioDeriv v c t) t := by
  have hv : HasDerivAt (fun x : ℝ => 1 + x * v) v t := by
    simpa using ((hasDerivAt_id t).mul_const v).const_add (1 : ℝ)
  have hc : HasDerivAt (fun x : ℝ => 1 + x * c) c t := by
    simpa using ((hasDerivAt_id t).mul_const c).const_add (1 : ℝ)
  convert hv.div hc hd using 1 <;> dsimp [ratio, ratioDeriv] <;> ring

private theorem ratio_bounds {v c t M : ℝ} (hM : 0 < M)
    (hv : |v| ≤ M) (hc : |c| ≤ M) (ht : |t| < 1 / (2 * M)) :
    0 < 1 + t * c ∧ |ratio v c t| ≤ 4 ∧ |ratioDeriv v c t| ≤ 8 * M := by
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
  have hnum : |1 + t * v| ≤ 2 := by
    calc |1 + t * v| ≤ |(1 : ℝ)| + |t * v| := abs_add_le _ _
      _ ≤ 2 := by norm_num at *; linarith
  have hvc : |v - c| ≤ 2 * M := by
    calc |v - c| ≤ |v| + |c| := by simpa using abs_sub_le v 0 c
      _ ≤ 2 * M := by linarith
  refine ⟨by linarith, ?_, ?_⟩
  · dsimp [ratio]
    rw [abs_div, abs_of_pos (by linarith : 0 < 1 + t * c),
      div_le_iff₀ (by linarith)]
    linarith
  · dsimp [ratioDeriv]
    rw [abs_div, abs_of_nonneg (sq_nonneg (1 + t * c)),
      div_le_iff₀ (sq_pos_of_pos (by linarith))]
    have hsq : 1 / 4 ≤ (1 + t * c) ^ 2 := by nlinarith
    nlinarith [mul_nonneg hM.le (sub_nonneg.mpr hsq)]

private noncomputable def productRatio (a c₁ c₂ v₀ v₁ v₂ t : ℝ) : ℝ :=
  a * ratio v₁ c₁ t * ratio v₂ c₂ t * (1 + t * v₀)

private noncomputable def productRatioDeriv (a c₁ c₂ v₀ v₁ v₂ t : ℝ) : ℝ :=
  (a * ratioDeriv v₁ c₁ t * ratio v₂ c₂ t +
    a * ratio v₁ c₁ t * ratioDeriv v₂ c₂ t) * (1 + t * v₀) +
    a * ratio v₁ c₁ t * ratio v₂ c₂ t * v₀

private theorem hasDerivAt_productRatio (a c₁ c₂ v₀ v₁ v₂ t : ℝ)
    (h₁ : 1 + t * c₁ ≠ 0) (h₂ : 1 + t * c₂ ≠ 0) :
    HasDerivAt (productRatio a c₁ c₂ v₀ v₁ v₂)
      (productRatioDeriv a c₁ c₂ v₀ v₁ v₂ t) t := by
  have hv : HasDerivAt (fun x : ℝ => 1 + x * v₀) v₀ t := by
    simpa using ((hasDerivAt_id t).mul_const v₀).const_add (1 : ℝ)
  exact (((hasDerivAt_ratio v₁ c₁ t h₁).const_mul a).mul
    (hasDerivAt_ratio v₂ c₂ t h₂)).mul hv

private theorem productRatioDeriv_bound {a c₁ c₂ v₀ v₁ v₂ t K M : ℝ}
    (hK : 0 ≤ K) (hM : 0 < M) (ha : |a| ≤ K)
    (hc₁ : |c₁| ≤ M) (hc₂ : |c₂| ≤ M)
    (hv₀ : |v₀| ≤ M) (hv₁ : |v₁| ≤ M) (hv₂ : |v₂| ≤ M)
    (ht : |t| < 1 / (2 * M)) :
    |productRatioDeriv a c₁ c₂ v₀ v₁ v₂ t| ≤ 144 * K * M := by
  obtain ⟨_, hr₁, hd₁⟩ := ratio_bounds hM hv₁ hc₁ ht
  obtain ⟨_, hr₂, hd₂⟩ := ratio_bounds hM hv₂ hc₂ ht
  have hw : |1 + t * v₀| ≤ 2 := by
    have htM := abs_t_mul_M_lt_one (by positivity : 0 < 2 * M) ht
    have htv : |t * v₀| ≤ |t| * M := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left hv₀ (abs_nonneg _)
    calc |1 + t * v₀| ≤ |(1 : ℝ)| + |t * v₀| := abs_add_le _ _
      _ ≤ 2 := by norm_num at *; nlinarith
  have hleft : |a * ratioDeriv v₁ c₁ t * ratio v₂ c₂ t +
      a * ratio v₁ c₁ t * ratioDeriv v₂ c₂ t| ≤ 64 * K * M := by
    calc
      _ ≤ |a * ratioDeriv v₁ c₁ t * ratio v₂ c₂ t| +
          |a * ratio v₁ c₁ t * ratioDeriv v₂ c₂ t| := abs_add_le _ _
      _ = |a| * |ratioDeriv v₁ c₁ t| * |ratio v₂ c₂ t| +
          |a| * |ratio v₁ c₁ t| * |ratioDeriv v₂ c₂ t| := by simp only [abs_mul]
      _ ≤ K * (8 * M) * 4 + K * 4 * (8 * M) := by gcongr
      _ = 64 * K * M := by ring
  unfold productRatioDeriv
  calc
    _ ≤ |(a * ratioDeriv v₁ c₁ t * ratio v₂ c₂ t +
        a * ratio v₁ c₁ t * ratioDeriv v₂ c₂ t) * (1 + t * v₀)| +
        |a * ratio v₁ c₁ t * ratio v₂ c₂ t * v₀| := abs_add_le _ _
    _ = |a * ratioDeriv v₁ c₁ t * ratio v₂ c₂ t +
        a * ratio v₁ c₁ t * ratioDeriv v₂ c₂ t| * |1 + t * v₀| +
        |a| * |ratio v₁ c₁ t| * |ratio v₂ c₂ t| * |v₀| := by simp only [abs_mul]
    _ ≤ (64 * K * M) * 2 + K * 4 * 4 * M := by gcongr
    _ = 144 * K * M := by ring

private theorem productRatio_normalize (A D₁ D₂ C₁ C₂ V₀ V₁ V₂ t : ℝ)
    (h₁ : D₁ ≠ 0) (h₂ : D₂ ≠ 0) :
    productRatio (A / (D₁ * D₂)) (C₁ / D₁) (C₂ / D₂) V₀ V₁ V₂ t =
      A * (1 + t * V₀) * (1 + t * V₁) * (1 + t * V₂) /
        ((D₁ + t * C₁) * (D₂ + t * C₂)) := by
  have hd₁ : 1 + t * (C₁ / D₁) = (D₁ + t * C₁) / D₁ := by
    rw [add_div, div_self h₁]; ring
  have hd₂ : 1 + t * (C₂ / D₂) = (D₂ + t * C₂) / D₂ := by
    rw [add_div, div_self h₂]; ring
  unfold productRatio ratio
  rw [hd₁, hd₂]
  by_cases ht₁ : D₁ + t * C₁ = 0
  · simp [ht₁]
  by_cases ht₂ : D₂ + t * C₂ = 0
  · simp [ht₂]
  field_simp [h₁, h₂, ht₁, ht₂] <;> ring

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Fixed-coefficient, two-normalizer integral derivative. No measure finiteness,
bounded outcome, final derivative or candidate premise. Domination is derived
on |t| < 1/(2*M) from the displayed AE coefficient bounds. -/
theorem hasDerivAt_integral_product_ratio
    (P : Measure[m₀] Ω) (A D₁ D₂ C₁ C₂ V₀ V₁ V₂ H : Ω → ℝ)
    (hA : AEStronglyMeasurable A P)
    (hD₁ : AEStronglyMeasurable D₁ P) (hD₂ : AEStronglyMeasurable D₂ P)
    (hC₁ : AEStronglyMeasurable C₁ P) (hC₂ : AEStronglyMeasurable C₂ P)
    (hV₀ : AEStronglyMeasurable V₀ P) (hV₁ : AEStronglyMeasurable V₁ P)
    (hV₂ : AEStronglyMeasurable V₂ P) (hH : Integrable H P)
    {ε₁ ε₂ M : ℝ} (hε₁ : 0 < ε₁) (hε₂ : 0 < ε₂) (hM : 0 < M)
    (hb : ∀ᵐ ω ∂P, ε₁ ≤ D₁ ω ∧ ε₂ ≤ D₂ ω ∧ |A ω| ≤ H ω ∧
      |C₁ ω| ≤ M * D₁ ω ∧ |C₂ ω| ≤ M * D₂ ω ∧
      |V₀ ω| ≤ M ∧ |V₁ ω| ≤ M ∧ |V₂ ω| ≤ M) :
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        A ω * (1 + t * V₀ ω) * (1 + t * V₁ ω) * (1 + t * V₂ ω) /
          ((D₁ ω + t * C₁ ω) * (D₂ ω + t * C₂ ω)) ∂P)
      (∫ ω, A ω / (D₁ ω * D₂ ω) *
        (V₀ ω + V₁ ω + V₂ ω - C₁ ω / D₁ ω - C₂ ω / D₂ ω) ∂P) 0 := by
  let a := fun ω => A ω / (D₁ ω * D₂ ω)
  let c₁ := fun ω => C₁ ω / D₁ ω
  let c₂ := fun ω => C₂ ω / D₂ ω
  let K := fun ω => H ω / (ε₁ * ε₂)
  have ham : AEStronglyMeasurable a P := hA.div₀ (hD₁.mul hD₂)
  have hc₁m : AEStronglyMeasurable c₁ P := hC₁.div₀ hD₁
  have hc₂m : AEStronglyMeasurable c₂ P := hC₂.div₀ hD₂
  have hKi : Integrable K P := hH.div_const (ε₁ * ε₂)
  have hnorm : ∀ᵐ ω ∂P, 0 ≤ K ω ∧ |a ω| ≤ K ω ∧
      |c₁ ω| ≤ M ∧ |c₂ ω| ≤ M ∧
      |V₀ ω| ≤ M ∧ |V₁ ω| ≤ M ∧ |V₂ ω| ≤ M := by
    filter_upwards [hb] with ω h
    rcases h with ⟨he₁, he₂, hA', hC₁', hC₂', hv₀, hv₁, hv₂⟩
    have hd₁ : 0 < D₁ ω := hε₁.trans_le he₁
    have hd₂ : 0 < D₂ ω := hε₂.trans_le he₂
    have hH0 : 0 ≤ H ω := (abs_nonneg _).trans hA'
    have ha : |a ω| ≤ K ω := by
      dsimp [a, K]
      rw [abs_div, abs_of_pos (mul_pos hd₁ hd₂)]
      calc |A ω| / (D₁ ω * D₂ ω) ≤ H ω / (D₁ ω * D₂ ω) := by gcongr
        _ ≤ H ω / (ε₁ * ε₂) := by gcongr
    have hc₁ : |c₁ ω| ≤ M := by
      dsimp [c₁]
      rw [abs_div, abs_of_pos hd₁, div_le_iff₀ hd₁]
      exact hC₁'
    have hc₂ : |c₂ ω| ≤ M := by
      dsimp [c₂]
      rw [abs_div, abs_of_pos hd₂, div_le_iff₀ hd₂]
      exact hC₂'
    exact ⟨div_nonneg hH0 (mul_pos hε₁ hε₂).le, ha, hc₁, hc₂, hv₀, hv₁, hv₂⟩
  let F := fun t ω => productRatio (a ω) (c₁ ω) (c₂ ω) (V₀ ω) (V₁ ω) (V₂ ω) t
  let F' := fun t ω => productRatioDeriv (a ω) (c₁ ω) (c₂ ω) (V₀ ω) (V₁ ω) (V₂ ω) t
  have hrm (t : ℝ) (v c : Ω → ℝ) (hv : AEStronglyMeasurable v P)
      (hc : AEStronglyMeasurable c P) : AEStronglyMeasurable (fun ω => ratio (v ω) (c ω) t) P :=
    (aestronglyMeasurable_const.add (aestronglyMeasurable_const.mul hv)).div₀
      (aestronglyMeasurable_const.add (aestronglyMeasurable_const.mul hc))
  have hFm (t : ℝ) : AEStronglyMeasurable (F t) P :=
    ((ham.mul (hrm t V₁ c₁ hV₁ hc₁m)).mul (hrm t V₂ c₂ hV₂ hc₂m)).mul
      (aestronglyMeasurable_const.add (aestronglyMeasurable_const.mul hV₀))
  have hFi : Integrable (F 0) P := by
    refine hKi.mono' (hFm 0) ?_
    filter_upwards [hnorm] with ω h
    simpa [F, productRatio, ratio, Real.norm_eq_abs] using h.2.1
  have hF'm : AEStronglyMeasurable (F' 0) P := by
    simpa [F', productRatioDeriv, ratio, ratioDeriv] using
      ((ham.mul (hV₁.sub hc₁m)).add (ham.mul (hV₂.sub hc₂m))).add (ham.mul hV₀)
  have hbound : ∀ᵐ ω ∂P, ∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * M)),
      ‖F' t ω‖ ≤ 144 * K ω * M := by
    filter_upwards [hnorm] with ω h t ht
    rcases h with ⟨hK, ha, hc₁, hc₂, hv₀, hv₁, hv₂⟩
    exact productRatioDeriv_bound hK hM ha hc₁ hc₂ hv₀ hv₁ hv₂
      (by simpa [Real.dist_eq] using ht)
  have hdiff : ∀ᵐ ω ∂P, ∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * M)),
      HasDerivAt (fun x => F x ω) (F' t ω) t := by
    filter_upwards [hnorm] with ω h t ht
    rcases h with ⟨_, _, hc₁, hc₂, _, hv₁, hv₂⟩
    have ht' : |t| < 1 / (2 * M) := by simpa [Real.dist_eq] using ht
    exact hasDerivAt_productRatio _ _ _ _ _ _ _
      (ne_of_gt (ratio_bounds hM hv₁ hc₁ ht').1)
      (ne_of_gt (ratio_bounds hM hv₂ hc₂ ht').1)
  have hd := (hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / (2 * M)))
    (Filter.Eventually.of_forall hFm) hFi hF'm hbound
    ((hKi.const_mul 144).mul_const M) hdiff).2
  have hrate : (∫ ω, F' 0 ω ∂P) =
      ∫ ω, A ω / (D₁ ω * D₂ ω) *
        (V₀ ω + V₁ ω + V₂ ω - C₁ ω / D₁ ω - C₂ ω / D₂ ω) ∂P := by
    apply integral_congr_ae
    exact Filter.Eventually.of_forall (fun ω => by
      simp only [F', productRatioDeriv, ratio, ratioDeriv, zero_mul,
        add_zero, one_pow, div_one, mul_one]
      dsimp [a, c₁, c₂]
      ring)
  rw [hrate] at hd
  refine hd.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)
  apply integral_congr_ae
  filter_upwards [hb] with ω h
  exact (productRatio_normalize _ _ _ _ _ _ _ _ t
    (ne_of_gt (hε₁.trans_le h.1)) (ne_of_gt (hε₂.trans_le h.2.1))).symm

end AutoEIF.SelectedProductRatioIntegral
