  intro g s hrep cM hpositive hbound hmeas hintegrable hzero
  refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, one_div_pos.mpr hpositive, ?_, ?_⟩
  · intro t ht
    exact ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hmeas hintegrable hzero hpositive hbound ht,
      withDensity_absolutelyContinuous P _⟩
  rw [deriv_apply_eq_integral P X A Y pi mu1 mu0 delta _ g hrep,
    hRepr_eq mXA mX P X A Y pi mu1 mu0 delta h]
  generalize (fun ω => pi (X ω)) = p at h ⊢
  generalize (fun ω => mu1 (X ω)) = m1 at h ⊢
  generalize (fun ω => mu0 (X ω)) = m0 at h ⊢
  -- basic facts
  have hm : mX ≤ m₀ := h.sigmaX_le.trans h.sigmaXA_le
  have hδ : 0 < delta := h.delta_pos
  have hAm : Measurable A := (h.A_meas.mono h.sigmaXA_le).measurable
  have hAb : ∀ ω, A ω = 0 ∨ A ω = 1 := h.A_binary
  have hA01 : ∀ ω, 0 ≤ A ω ∧ A ω ≤ 1 := fun ω => by
    rcases hAb ω with e | e <;> rw [e] <;> norm_num
  have hAbd : ∀ ω, |A ω| ≤ 1 := fun ω => by
    rcases hAb ω with e | e <;> rw [e] <;> norm_num
  have hbdint : ∀ (Q : Measure Ω) [IsFiniteMeasure Q] (f : Ω → ℝ) (K : ℝ), Measurable f →
      (∀ ω, |f ω| ≤ K) → Integrable f Q := by
    intro Q _ f K hf hK
    exact integrable_of_bounded hf.aestronglyMeasurable (Filter.Eventually.of_forall hK)
  have hAint : Integrable A P := hbdint P A 1 hAm hAbd
  have hAYint : Integrable (fun ω => A ω * Y ω) P := h.armY1_L2.integrable (by norm_num)
  have hAY0int : Integrable (fun ω => (1 - A ω) * Y ω) P := h.armY0_L2.integrable (by norm_num)
  obtain ⟨κ, hκ0, hκ1, hκδ⟩ : ∃ κ : ℝ, 0 < κ ∧ κ ≤ 1 ∧ κ * delta ≤ 1 := by
    have hmax : 0 < max delta 1 := lt_max_of_lt_right one_pos
    refine ⟨(max delta 1)⁻¹, inv_pos.mpr hmax, ?_, ?_⟩
    · exact inv_le_one_of_one_le₀ (le_max_right _ _)
    · rw [inv_mul_le_iff₀ hmax]
      simpa using le_max_left delta 1
  obtain ⟨I, hI⟩ : ∃ I : Ω → ℝ, ∀ ω, I ω = κ * (delta * A ω + (1 - A ω)) := ⟨_, fun _ => rfl⟩
  have hIm : Measurable I := by
    have : I = fun ω => κ * (delta * A ω + (1 - A ω)) := funext hI
    rw [this]
    exact measurable_const.mul ((measurable_const.mul hAm).add (measurable_const.sub hAm))
  have hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1 := by
    intro ω
    rw [hI]
    have hkd := mul_pos hκ0 hδ
    rcases hAb ω with e | e <;> rw [e]
    · exact ⟨by linarith, by linarith⟩
    · exact ⟨by linarith, by linarith⟩
  have hIYeq : ∀ ω, I ω * Y ω = κ * (delta * (A ω * Y ω) + (1 - A ω) * Y ω) := fun ω => by
    rw [hI]; ring
  have hIY : Integrable (fun ω => I ω * Y ω) P := by
    have : (fun ω => I ω * Y ω) = fun ω => κ * (delta * (A ω * Y ω) + (1 - A ω) * Y ω) :=
      funext hIYeq
    rw [this]
    exact ((hAYint.const_mul delta).add hAY0int).const_mul κ
  -- linearity of conditional expectation under any finite measure
  have e1 : ∀ (Q : Measure Ω) [IsFiniteMeasure Q],
      Q[fun ω => 1 - A ω | mX] =ᵐ[Q] fun ω => 1 - (Q[A | mX]) ω := by
    intro Q _
    have hAQ : Integrable A Q := hbdint Q A 1 hAm hAbd
    have h1 : Q[fun ω => 1 - A ω | mX] =ᵐ[Q] Q[fun _ => (1 : ℝ) | mX] - Q[A | mX] :=
      condExp_sub (integrable_const 1) hAQ mX
    have hc : Q[fun _ : Ω => (1 : ℝ) | mX] = fun _ => 1 := condExp_const hm 1
    filter_upwards [h1] with ω hω
    rw [hω]
    simp [hc]
  have eW : ∀ (Q : Measure Ω) [IsFiniteMeasure Q],
      Q[I | mX] =ᵐ[Q] fun ω => κ * (delta * (Q[A | mX]) ω + (1 - (Q[A | mX]) ω)) := by
    intro Q _
    have hAQ : Integrable A Q := hbdint Q A 1 hAm hAbd
    have hfun : I = fun ω => κ * (delta * A ω + (1 - A ω)) := funext hI
    have a1 : Q[fun ω => κ * (delta * A ω + (1 - A ω)) | mX]
        =ᵐ[Q] fun ω => κ * (Q[fun ω => delta * A ω + (1 - A ω) | mX]) ω := by
      simpa [smul_eq_mul] using
        condExp_smul (𝕜 := ℝ) (μ := Q) κ (fun ω => delta * A ω + (1 - A ω)) mX
    have b1 : Q[fun ω => delta * A ω + (1 - A ω) | mX]
        =ᵐ[Q] Q[fun ω => delta * A ω | mX] + Q[fun ω => 1 - A ω | mX] :=
      condExp_add (hAQ.const_mul delta) ((integrable_const (1 : ℝ)).sub hAQ) mX
    have b2 : Q[fun ω => delta * A ω | mX] =ᵐ[Q] fun ω => delta * (Q[A | mX]) ω := by
      simpa [smul_eq_mul] using condExp_smul (𝕜 := ℝ) (μ := Q) delta A mX
    rw [hfun]
    filter_upwards [a1, b1, b2, e1 Q] with ω ha hb1 hb2 he
    rw [ha, hb1]
    simp only [Pi.add_apply]
    rw [hb2, he]
  have eIY : ∀ (Q : Measure Ω) [IsFiniteMeasure Q], Integrable (fun ω => A ω * Y ω) Q →
      Integrable (fun ω => (1 - A ω) * Y ω) Q →
      Q[fun ω => I ω * Y ω | mX] =ᵐ[Q] fun ω => κ * (delta * (Q[fun ω => A ω * Y ω | mX]) ω
        + (Q[fun ω => (1 - A ω) * Y ω | mX]) ω) := by
    intro Q _ hq1 hq0
    have hfun : (fun ω => I ω * Y ω)
        = fun ω => κ * (delta * (A ω * Y ω) + (1 - A ω) * Y ω) := funext hIYeq
    have a1 : Q[fun ω => κ * (delta * (A ω * Y ω) + (1 - A ω) * Y ω) | mX]
        =ᵐ[Q] fun ω => κ * (Q[fun ω => delta * (A ω * Y ω) + (1 - A ω) * Y ω | mX]) ω := by
      simpa [smul_eq_mul] using condExp_smul (𝕜 := ℝ) (μ := Q) κ
        (fun ω => delta * (A ω * Y ω) + (1 - A ω) * Y ω) mX
    have b1 : Q[fun ω => delta * (A ω * Y ω) + (1 - A ω) * Y ω | mX]
        =ᵐ[Q] Q[fun ω => delta * (A ω * Y ω) | mX] + Q[fun ω => (1 - A ω) * Y ω | mX] :=
      condExp_add (hq1.const_mul delta) hq0 mX
    have b2 : Q[fun ω => delta * (A ω * Y ω) | mX]
        =ᵐ[Q] fun ω => delta * (Q[fun ω => A ω * Y ω | mX]) ω := by
      simpa [smul_eq_mul] using
        condExp_smul (𝕜 := ℝ) (μ := Q) delta (fun ω => A ω * Y ω) mX
    rw [hfun]
    filter_upwards [a1, b1, b2] with ω ha hb1 hb2
    rw [ha, hb1]
    simp only [Pi.add_apply]
    rw [hb2]
  -- where the conditional mass vanishes, so does the conditional first moment
  have hZ : ∀ (Q : Measure Ω) [IsFiniteMeasure Q] (f g : Ω → ℝ), Integrable f Q → 0 ≤ᵐ[Q] f →
      Integrable (fun ω => f ω * g ω) Q →
      ∀ᵐ ω ∂Q, (Q[f | mX]) ω = 0 → (Q[fun ω => f ω * g ω | mX]) ω = 0 := by
    intro Q _ f g hf hf0 hfg
    have hS : MeasurableSet[mX] {ω | (Q[f | mX]) ω = 0} :=
      (stronglyMeasurable_condExp (m := mX) (f := f) (μ := Q)).measurable
        (measurableSet_singleton (0 : ℝ))
    set S : Set Ω := {ω | (Q[f | mX]) ω = 0} with hSdef
    have h1 : ∫ ω in S, f ω ∂Q = 0 := by
      rw [← setIntegral_condExp hm hf hS]
      exact setIntegral_eq_zero_of_forall_eq_zero (fun x hx => hx)
    have h2 : f =ᵐ[Q.restrict S] 0 :=
      (setIntegral_eq_zero_iff_of_nonneg_ae (ae_restrict_of_ae hf0) hf.integrableOn).mp h1
    have h2' : ∀ᵐ x ∂Q, x ∈ S → f x = 0 := (ae_restrict_iff' (hm _ hS)).mp h2
    have h3 : S.indicator (fun ω => f ω * g ω) =ᵐ[Q] 0 := by
      filter_upwards [h2'] with x hx
      by_cases hxS : x ∈ S
      · simp [Set.indicator_of_mem hxS, hx hxS]
      · simp [Set.indicator_of_notMem hxS]
    have h4 := condExp_indicator hfg hS
    have h5 : Q[S.indicator (fun ω => f ω * g ω) | mX] =ᵐ[Q] 0 := by
      refine (condExp_congr_ae h3).trans ?_
      rw [condExp_zero]
    filter_upwards [h4, h5] with ω e4 e5 hω
    have : S.indicator (Q[fun ω => f ω * g ω | mX]) ω = 0 := by rw [← e4]; exact e5
    have hωS : ω ∈ S := hω
    rw [Set.indicator_of_mem hωS] at this
    exact this
  -- the algebra of the cancelled integrand
  have alg : ∀ π N1 N0 : ℝ, (π = 0 → N1 = 0) → (1 - π = 0 → N0 = 0) →
      delta * (delta * π + 1 - π)⁻¹ * π * (N1 / π) + (delta * π + 1 - π)⁻¹ * (1 - π) * (N0 / (1 - π))
        = κ * (delta * N1 + N0) / (κ * (delta * π + (1 - π))) := by
    intro π N1 N0 hz1 hz0
    have key : ∀ x n : ℝ, (x = 0 → n = 0) → x * (n / x) = n := by
      intro x n hx
      by_cases h0 : x = 0
      · rw [h0, hx h0]; simp
      · field_simp
    have hk1 := key _ _ hz1
    have hk0 := key _ _ hz0
    have hD' : delta * π + (1 - π) = delta * π + 1 - π := by ring
    rw [mul_div_mul_left _ _ hκ0.ne', hD']
    calc delta * (delta * π + 1 - π)⁻¹ * π * (N1 / π) + (delta * π + 1 - π)⁻¹ * (1 - π) * (N0 / (1 - π))
        = (delta * π + 1 - π)⁻¹ * (delta * (π * (N1 / π)) + (1 - π) * (N0 / (1 - π))) := by ring
      _ = (delta * N1 + N0) / (delta * π + 1 - π) := by
        rw [hk1, hk0]; ring
  -- psiFun at any finite measure
  have hQ : ∀ (Q : Measure Ω) [IsFiniteMeasure Q], Integrable (fun ω => A ω * Y ω) Q →
      Integrable (fun ω => (1 - A ω) * Y ω) Q →
      psiFun mX Q A Y delta = ∫ ω, (Q[fun ω => I ω * Y ω | mX]) ω / (Q[I | mX]) ω ∂Q := by
    intro Q _ hq1 hq0
    have hAQ : Integrable A Q := hbdint Q A 1 hAm hAbd
    have h1AQ : Integrable (fun ω => 1 - A ω) Q := (integrable_const (1 : ℝ)).sub hAQ
    have hz1 := hZ Q A Y hAQ (Filter.Eventually.of_forall fun ω => (hA01 ω).1) hq1
    have hz0 := hZ Q (fun ω => 1 - A ω) Y h1AQ
      (Filter.Eventually.of_forall fun ω => sub_nonneg.mpr (hA01 ω).2) hq0
    rw [psiFun_source_binding]
    apply integral_congr_ae
    filter_upwards [e1 Q, eW Q, eIY Q hq1 hq0, hz1, hz0] with ω he hW hIYq hzz1 hzz0
    simp only [hIYq, hW]
    simp only [he] at hzz0 ⊢
    exact alg _ _ _ hzz1 hzz0
  -- P-level closed forms
  have hp01 : ∀ ω, 0 ≤ p ω ∧ p ω ≤ 1 := h.pi_unit
  have hDpos : ∀ ω, 0 < delta * p ω + 1 - p ω := fun ω =>
    AutoEIF.IncrementalPropensity.D_pos hδ (hp01 ω).1 (hp01 ω).2
  have hDmin : ∀ ω, min delta 1 ≤ delta * p ω + 1 - p ω := by
    intro ω
    have := hp01 ω
    rcases le_total delta 1 with hh | hh
    · rw [min_eq_left hh]; nlinarith
    · rw [min_eq_right hh]; nlinarith
  have fD : P[I | mX] =ᵐ[P] fun ω => κ * (delta * p ω + 1 - p ω) := by
    filter_upwards [eW P, h.nuisance_pi] with ω hw hpi
    rw [hw, hpi]; ring
  have hm1int : Integrable m1 P := h.mu1_L2.integrable (by norm_num)
  have hm0int : Integrable m0 P := h.mu0_L2.integrable (by norm_num)
  have hnormA : ∀ᵐ ω ∂P, ‖A ω‖ ≤ 1 :=
    Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hAbd ω
  have hnorm1A : ∀ᵐ ω ∂P, ‖1 - A ω‖ ≤ 1 :=
    Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]
      rcases hAb ω with e | e <;> rw [e] <;> norm_num
  have tow1 : P[fun ω => A ω * Y ω | mX] =ᵐ[P] fun ω => m1 ω * p ω := by
    have t1 := condExp_condExp_of_le (μ := P) (f := fun ω => A ω * Y ω)
      h.sigmaX_le h.sigmaXA_le
    have t2 : P[P[fun ω => A ω * Y ω | mXA] | mX] =ᵐ[P] P[fun ω => A ω * m1 ω | mX] :=
      condExp_congr_ae h.nuisance1
    have hprod : Integrable (fun ω => m1 ω * A ω) P :=
      hm1int.mul_bdd hAm.aestronglyMeasurable hnormA
    have hpull : P[fun ω => m1 ω * A ω | mX] =ᵐ[P] fun ω => m1 ω * (P[A | mX]) ω :=
      condExp_mul_of_stronglyMeasurable_left h.mu1_meas hprod hAint
    have hcomm : (fun ω => A ω * m1 ω) = fun ω => m1 ω * A ω :=
      funext fun ω => mul_comm _ _
    rw [hcomm] at t2
    filter_upwards [t1, t2, hpull, h.nuisance_pi] with ω a b c d
    rw [← a, b, c, d]
  have tow0 : P[fun ω => (1 - A ω) * Y ω | mX] =ᵐ[P] fun ω => m0 ω * (1 - p ω) := by
    have t1 := condExp_condExp_of_le (μ := P) (f := fun ω => (1 - A ω) * Y ω)
      h.sigmaX_le h.sigmaXA_le
    have t2 : P[P[fun ω => (1 - A ω) * Y ω | mXA] | mX]
        =ᵐ[P] P[fun ω => (1 - A ω) * m0 ω | mX] :=
      condExp_congr_ae h.nuisance0
    have hmeas1A : Measurable (fun ω => 1 - A ω) := measurable_const.sub hAm
    have hprod : Integrable (fun ω => m0 ω * (1 - A ω)) P :=
      hm0int.mul_bdd hmeas1A.aestronglyMeasurable hnorm1A
    have hint1A : Integrable (fun ω => 1 - A ω) P := (integrable_const (1 : ℝ)).sub hAint
    have hpull : P[fun ω => m0 ω * (1 - A ω) | mX] =ᵐ[P] fun ω => m0 ω * (P[fun ω => 1 - A ω | mX]) ω :=
      condExp_mul_of_stronglyMeasurable_left h.mu0_meas hprod hint1A
    have hcomm : (fun ω => (1 - A ω) * m0 ω) = fun ω => m0 ω * (1 - A ω) :=
      funext fun ω => mul_comm _ _
    rw [hcomm] at t2
    filter_upwards [t1, t2, hpull, e1 P, h.nuisance_pi] with ω a b c d e
    rw [← a, b, c, d, e]
  have fA : P[fun ω => I ω * Y ω | mX] =ᵐ[P]
      fun ω => κ * (delta * (m1 ω * p ω) + m0 ω * (1 - p ω)) := by
    filter_upwards [eIY P hAYint hAY0int, tow1, tow0] with ω ha h1 h0
    rw [ha, h1, h0]
  -- pull-out helper
  have pull : ∀ (w f : Ω → ℝ), StronglyMeasurable[mX] w → Integrable (fun ω => w ω * f ω) P →
      Integrable f P →
      Integrable (fun ω => w ω * (P[f | mX]) ω) P ∧
        ∫ ω, w ω * (P[f | mX]) ω ∂P = ∫ ω, w ω * f ω ∂P := by
    intro w f hw hwf hf
    have e : P[fun ω => w ω * f ω | mX] =ᵐ[P] fun ω => w ω * (P[f | mX]) ω :=
      condExp_mul_of_stronglyMeasurable_left hw hwf hf
    refine ⟨integrable_condExp.congr e, ?_⟩
    rw [← integral_congr_ae e]
    exact integral_condExp hm
  -- weights for the rate
  have hDinv : Measurable[mX] (fun ω => (delta * p ω + 1 - p ω)⁻¹) :=
    AutoEIF.IncrementalPropensity.Dd_meas h
  have hu1m : StronglyMeasurable[mX] (fun ω => κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹) :=
    (measurable_const.mul hDinv).stronglyMeasurable
  have hw0 : ∀ ω, 0 ≤ (delta * p ω + 1 - p ω)⁻¹ ∧
      (delta * p ω + 1 - p ω)⁻¹ ≤ (delta + 1) / delta :=
    fun ω => AutoEIF.IncrementalPropensity.w0_bounds h ω
  have hu1b : ∀ ω, |κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹| ≤ κ⁻¹ * ((delta + 1) / delta) := by
    intro ω
    rw [abs_mul, abs_of_pos (inv_pos.mpr hκ0), abs_of_nonneg (hw0 ω).1]
    exact mul_le_mul_of_nonneg_left (hw0 ω).2 (inv_pos.mpr hκ0).le
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ cM :=
    Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hbound ω
  have hf1 : Integrable (fun ω => I ω * Y ω * s ω) P :=
    hIY.mul_bdd hmeas.aestronglyMeasurable hsnorm
  have hu1f1 : Integrable (fun ω => κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹ * (I ω * Y ω * s ω)) P :=
    hf1.bdd_mul (hu1m.mono hm).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hu1b ω)
  have pull1 := pull _ _ hu1m hu1f1 hf1
  have hplugint : Integrable (AutoEIF.IncrementalPropensity.plug delta p m1 m0) P :=
    (AutoEIF.IncrementalPropensity.plug_memLp h).integrable (by norm_num)
  have hplugm : StronglyMeasurable[mX] (AutoEIF.IncrementalPropensity.plug delta p m1 m0) :=
    (((AutoEIF.IncrementalPropensity.w1_meas h).mul h.pi_meas).mul h.mu1_meas).add
      (((AutoEIF.IncrementalPropensity.w0_meas h).mul
        (stronglyMeasurable_const.sub h.pi_meas)).mul h.mu0_meas)
  have hu2m : StronglyMeasurable[mX]
      (fun ω => AutoEIF.IncrementalPropensity.plug delta p m1 m0 ω * (κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹)) := hplugm.mul hu1m
  have hv : ∀ ω, |I ω * s ω| ≤ cM := fun ω => by
    rw [abs_mul, abs_of_nonneg (hIb ω).1]
    calc I ω * |s ω| ≤ 1 * cM := mul_le_mul (hIb ω).2 (hbound ω) (abs_nonneg _) zero_le_one
      _ = cM := one_mul _
  have hf2 : Integrable (fun ω => I ω * s ω) P := hbdint P _ cM (hIm.mul hmeas) hv
  have hu2f2 : Integrable
      (fun ω => AutoEIF.IncrementalPropensity.plug delta p m1 m0 ω * (κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹) * (I ω * s ω)) P := by
    have hb : ∀ᵐ ω ∂P, ‖κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹ * (I ω * s ω)‖
        ≤ κ⁻¹ * ((delta + 1) / delta) * cM := by
      refine Filter.Eventually.of_forall fun ω => ?_
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_mul (hu1b ω) (hv ω) (abs_nonneg _) (by positivity)
    have := hplugint.mul_bdd (g := fun ω => κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹ * (I ω * s ω))
      (((hu1m.mono hm).aestronglyMeasurable).mul hf2.aestronglyMeasurable) hb
    exact this.congr (Filter.Eventually.of_forall fun ω => by ring)
  have pull2 := pull _ _ hu2m hu2f2 hf2
  have ha : Integrable (fun ω => AutoEIF.IncrementalPropensity.plug delta p m1 m0 ω * s ω) P :=
    hplugint.mul_bdd hmeas.aestronglyMeasurable hsnorm
  have hRI : (fun ω => (s ω * (P[fun ω => I ω * Y ω | mX]) ω / (P[I | mX]) ω + (P[fun ω => I ω * Y ω * s ω | mX]) ω / (P[I | mX]) ω - (P[fun ω => I ω * Y ω | mX]) ω * (P[fun ω => I ω * s ω | mX]) ω / ((P[I | mX]) ω) ^ 2)) =ᵐ[P] fun ω => AutoEIF.IncrementalPropensity.plug delta p m1 m0 ω * s ω
      + κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹ * (P[fun ω => I ω * Y ω * s ω | mX]) ω
      - AutoEIF.IncrementalPropensity.plug delta p m1 m0 ω * (κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹) * (P[fun ω => I ω * s ω | mX]) ω := by
    filter_upwards [fA, fD] with ω ha' hd'
    rw [ha', hd']
    have hne : delta * p ω + 1 - p ω ≠ 0 := (hDpos ω).ne'
    simp only [AutoEIF.IncrementalPropensity.plug, AutoEIF.IncrementalPropensity.w1,
      AutoEIF.IncrementalPropensity.w0, AutoEIF.IncrementalPropensity.Dd]
    field_simp
    try ring
  have hab : Integrable (fun ω => AutoEIF.IncrementalPropensity.plug delta p m1 m0 ω * s ω
      + κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹ * (P[fun ω => I ω * Y ω * s ω | mX]) ω) P :=
    ha.add pull1.1
  have hab' : Integrable (fun ω => AutoEIF.IncrementalPropensity.plug delta p m1 m0 ω * s ω
      + κ⁻¹ * (delta * p ω + 1 - p ω)⁻¹ * (I ω * Y ω * s ω)) P :=
    ha.add hu1f1
  have hrate : ∫ ω, (s ω * (P[fun ω => I ω * Y ω | mX]) ω / (P[I | mX]) ω + (P[fun ω => I ω * Y ω * s ω | mX]) ω / (P[I | mX]) ω - (P[fun ω => I ω * Y ω | mX]) ω * (P[fun ω => I ω * s ω | mX]) ω / ((P[I | mX]) ω) ^ 2) ∂P
      = ∫ ω, AutoEIF.IncrementalPropensity.hRepr delta p A Y m1 m0 ω * s ω ∂P := by
    rw [integral_congr_ae hRI]
    rw [integral_sub hab pull2.1, integral_add ha pull1.1, pull1.2, pull2.2,
      ← integral_add ha hu1f1, ← integral_sub hab' hu2f2]
    apply integral_congr_ae
    refine Filter.Eventually.of_forall fun ω => ?_
    beta_reduce
    rw [hI]
    simp only [AutoEIF.IncrementalPropensity.hRepr, AutoEIF.IncrementalPropensity.arm1,
      AutoEIF.IncrementalPropensity.arm0, AutoEIF.IncrementalPropensity.chain,
      AutoEIF.IncrementalPropensity.plug, AutoEIF.IncrementalPropensity.w1,
      AutoEIF.IncrementalPropensity.w0, AutoEIF.IncrementalPropensity.w2,
      AutoEIF.IncrementalPropensity.Dd]
    have hne : delta * p ω + 1 - p ω ≠ 0 := (hDpos ω).ne'
    rcases hAb ω with e | e <;> rw [e] <;> field_simp <;> ring
  -- the derivative of the selected-mean source
  have hε : 0 < κ * min delta 1 := mul_pos hκ0 (lt_min hδ one_pos)
  have hD : ∀ᵐ ω ∂P, κ * min delta 1 ≤ (P[I | mX]) ω := by
    filter_upwards [fD] with ω hω
    rw [hω]
    exact mul_le_mul_of_nonneg_left (hDmin ω) hκ0.le
  have hd : HasDerivAt (fun t : ℝ => ∫ ω,
      (((AutoEIF.CondExpPath.affinePath P s t)[fun x => I x * Y x | mX]) ω)
        / (((AutoEIF.CondExpPath.affinePath P s t)[I | mX]) ω)
        ∂(AutoEIF.CondExpPath.affinePath P s t))
      (∫ ω, (s ω * (P[fun ω => I ω * Y ω | mX]) ω / (P[I | mX]) ω + (P[fun ω => I ω * Y ω * s ω | mX]) ω / (P[I | mX]) ω - (P[fun ω => I ω * Y ω | mX]) ω * (P[fun ω => I ω * s ω | mX]) ω / ((P[I | mX]) ω) ^ 2) ∂P) 0 :=
    AutoEIF.SelectedMeanPath.hasDerivAt_selectedMean_affine hm P I Y s hIm hIb hIY
      (ε := κ * min delta 1) (M := cM) hε hpositive hD hmeas hbound hzero
  have hfeq : (fun t => psiFun mX (AutoEIF.PsiDeriv.affinePath P s t) A Y delta) =ᶠ[nhds (0 : ℝ)]
      (fun t : ℝ => ∫ ω,
      (((AutoEIF.CondExpPath.affinePath P s t)[fun x => I x * Y x | mX]) ω)
        / (((AutoEIF.CondExpPath.affinePath P s t)[I | mX]) ω)
        ∂(AutoEIF.CondExpPath.affinePath P s t)) := by
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (one_div_pos.mpr hpositive)] with t ht
    have ht' : |t| < 1 / cM := by simpa [Real.dist_eq] using ht
    haveI : IsFiniteMeasure (AutoEIF.CondExpPath.affinePath P s t) :=
      isFiniteMeasure_affinePath P s hbound t
    have hts : ∀ ω, |t * s ω| < 1 := by
      intro ω
      rw [abs_mul]
      calc |t| * |s ω| ≤ |t| * cM := mul_le_mul_of_nonneg_left (hbound ω) (abs_nonneg t)
        _ < 1 := abs_t_mul_M_lt_one hpositive ht'
    have hint : ∀ f : Ω → ℝ, Integrable f P →
        Integrable f (AutoEIF.CondExpPath.affinePath P s t) := by
      intro f hf
      have hmeasd : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
        (measurable_const.add (measurable_const.mul hmeas)).ennreal_ofReal
      unfold AutoEIF.CondExpPath.affinePath
      rw [integrable_withDensity_iff hmeasd
        (Filter.Eventually.of_forall fun ω => ENNReal.ofReal_lt_top)]
      refine hf.mul_bdd (c := 2) hmeasd.ennreal_toReal.aestronglyMeasurable ?_
      refine Filter.Eventually.of_forall fun ω => ?_
      have hl := abs_lt.mp (hts ω)
      rw [ENNReal.toReal_ofReal (by linarith [hl.1]), Real.norm_eq_abs,
        abs_of_pos (by linarith [hl.1])]
      linarith [hl.2]
    exact hQ (AutoEIF.CondExpPath.affinePath P s t) (hint _ hAYint) (hint _ hAY0int)
  have hfin := hd.congr_of_eventuallyEq hfeq
  rw [hrate] at hfin
  exact hfin
