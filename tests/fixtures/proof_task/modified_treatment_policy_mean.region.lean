  refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, one_div_pos.mpr hpositive, ?_, ?_⟩
  · intro t ht
    exact ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hmeas hintegrable hzero hpositive hbound ht,
      withDensity_absolutelyContinuous P _⟩
  obtain ⟨I, hI⟩ : ∃ I : Fin 3 → Fin 2 → Ω → ℝ, ∀ a l ω,
      I a l ω = (if A ω = a then (1 : ℝ) else (0 : ℝ)) * (if L ω = l then (1 : ℝ) else (0 : ℝ)) :=
    ⟨fun a l ω => (if A ω = a then (1 : ℝ) else (0 : ℝ)) * (if L ω = l then (1 : ℝ) else (0 : ℝ)),
      fun _ _ _ => rfl⟩
  have hIb : ∀ a l ω, ‖I a l ω‖ ≤ 1 := by
    intro a l ω
    rw [hI, Real.norm_eq_abs]
    by_cases h1 : A ω = a <;> by_cases h2 : L ω = l <;> simp [h1, h2]
  have hIm : ∀ a l, Measurable (I a l) := by
    intro a l
    have h1 := ((h.hmeasAL (fun a' l' => (if a' = a then (1 : ℝ) else (0 : ℝ)) *
      (if l' = l then (1 : ℝ) else (0 : ℝ)))).mono h.hsub).measurable
    have e : I a l = fun ω => (if A ω = a then (1 : ℝ) else (0 : ℝ)) * (if L ω = l then (1 : ℝ) else (0 : ℝ)) :=
      funext (hI a l)
    rw [e]
    exact h1
  have hIint : ∀ (Q : Measure Ω) [IsFiniteMeasure Q] (a : Fin 3) (l : Fin 2), Integrable (I a l) Q :=
    fun Q _ a l => Integrable.of_bound (hIm a l).aestronglyMeasurable 1 (ae_of_all _ (hIb a l))
  have hY : Integrable Y P := h.hY2.integrable one_le_two
  have hbm : ∀ (f g : Ω → ℝ) (C : ℝ), Measurable f → (∀ ω, ‖f ω‖ ≤ C) → Integrable g P →
      Integrable (fun ω => f ω * g ω) P :=
    fun f g C hf hC hg => hg.bdd_mul hf.aestronglyMeasurable (ae_of_all _ hC)
  have hbm' : ∀ (f g : Ω → ℝ) (C : ℝ), Measurable f → (∀ ω, ‖f ω‖ ≤ C) → Integrable g P →
      Integrable (fun ω => g ω * f ω) P :=
    fun f g C hf hC hg => hg.mul_bdd hf.aestronglyMeasurable (ae_of_all _ hC)
  have hsb : ∀ ω, ‖s ω‖ ≤ cM := fun ω => by rw [Real.norm_eq_abs]; exact hbound ω
  have hIs : ∀ a l, Integrable (fun ω => I a l ω * s ω) P :=
    fun a l => hbm _ _ 1 (hIm a l) (hIb a l) hintegrable
  have hIY : ∀ a l, Integrable (fun ω => I a l ω * Y ω) P :=
    fun a l => hbm _ _ 1 (hIm a l) (hIb a l) hY
  have hIYs : ∀ a l, Integrable (fun ω => (I a l ω * Y ω) * s ω) P :=
    fun a l => hbm' s _ cM hmeas hsb (hIY a l)
  -- pointwise cell decomposition
  have hdec : ∀ (g : Fin 3 → Fin 2 → ℝ) ω, g (A ω) (L ω) = ∑ a, ∑ l, I a l ω * g a l := by
    intro g ω
    simp only [hI]
    generalize A ω = a0
    generalize L ω = l0
    fin_cases a0 <;> fin_cases l0 <;> simp [Fin.sum_univ_succ]
  have hcell : ∀ (Q : Measure Ω) [IsFiniteMeasure Q] (g : Fin 3 → Fin 2 → ℝ),
      ∫ ω, g (A ω) (L ω) ∂Q = ∑ a, ∑ l, (∫ ω, I a l ω ∂Q) * g a l := by
    intro Q _ g
    have e : (fun ω => g (A ω) (L ω)) = fun ω => ∑ a, ∑ l, I a l ω * g a l := funext (hdec g)
    rw [e]
    rw [integral_finset_sum _ (fun a _ => integrable_finset_sum _ (fun l _ => (hIint Q a l).mul_const _))]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [integral_finset_sum _ (fun l _ => (hIint Q a l).mul_const _)]
    refine Finset.sum_congr rfl fun l _ => ?_
    exact integral_mul_const _ _
  -- base values
  have hmass0 : ∀ a l, ∫ ω, I a l ω ∂P = fAL a l := by
    intro a l
    calc ∫ ω, I a l ω ∂P
        = ∫ ω, (if A ω = a then (1 : ℝ) else (0 : ℝ)) * (if L ω = l then (1 : ℝ) else (0 : ℝ)) ∂P := by
          simp only [hI]
      _ = ∑ a', ∑ l', ((if a' = a then (1 : ℝ) else (0 : ℝ)) * (if l' = l then (1 : ℝ) else (0 : ℝ))) * fAL a' l' :=
          h.hlaw (fun a' l' => (if a' = a then (1 : ℝ) else (0 : ℝ)) * (if l' = l then (1 : ℝ) else (0 : ℝ)))
      _ = fAL a l := by
          fin_cases a <;> fin_cases l <;> simp [Fin.sum_univ_succ]
  have hmom0 : ∀ a l, ∫ ω, I a l ω * Y ω ∂P = m a l * fAL a l := by
    intro a l
    have hWm : StronglyMeasurable[mSub] (I a l) := by
      have e : I a l = fun ω => (fun a' l' => (if a' = a then (1 : ℝ) else (0 : ℝ)) *
        (if l' = l then (1 : ℝ) else (0 : ℝ))) (A ω) (L ω) := funext (hI a l)
      rw [e]
      exact h.hmeasAL (fun a' l' => (if a' = a then (1 : ℝ) else (0 : ℝ)) *
        (if l' = l then (1 : ℝ) else (0 : ℝ)))
    have hres := (AutoEIF.ModifiedTreatmentPolicyMean.weighted_residual_memLp_and_mean_zero (P := P)
      h.hsub (W := I a l) (My := AutoEIF.ModifiedTreatmentPolicyMean.regAt m A L) (C := 1)
      hWm (ae_of_all _ (fun ω => by simpa [Real.norm_eq_abs] using hIb a l ω))
      (h.hmeasAL m) h.hY2 h.hnuis).2
    have hMint : Integrable (fun ω => I a l ω * m (A ω) (L ω)) P :=
      hbm _ _ 1 (hIm a l) (hIb a l)
        (((AutoEIF.ModifiedTreatmentPolicyMean.memLp_of_cellFun h.hsub h.hmeasAL m).integrable one_le_two))
    have e1 : ∫ ω, I a l ω * (Y ω - AutoEIF.ModifiedTreatmentPolicyMean.regAt m A L ω) ∂P
        = ∫ ω, I a l ω * Y ω ∂P - ∫ ω, I a l ω * m (A ω) (L ω) ∂P := by
      rw [← integral_sub (hIY a l) hMint]
      refine integral_congr_ae (ae_of_all _ fun ω => ?_)
      simp only [AutoEIF.ModifiedTreatmentPolicyMean.regAt]
      ring
    have e2 : ∫ ω, I a l ω * m (A ω) (L ω) ∂P = m a l * fAL a l := by
      calc ∫ ω, I a l ω * m (A ω) (L ω) ∂P
          = ∫ ω, (fun a' l' => ((if a' = a then (1 : ℝ) else (0 : ℝ)) *
              (if l' = l then (1 : ℝ) else (0 : ℝ))) * m a' l') (A ω) (L ω) ∂P := by
            simp only [hI]
        _ = ∑ a', ∑ l', (((if a' = a then (1 : ℝ) else (0 : ℝ)) *
              (if l' = l then (1 : ℝ) else (0 : ℝ))) * m a' l') * fAL a' l' :=
            h.hlaw (fun a' l' => ((if a' = a then (1 : ℝ) else (0 : ℝ)) *
              (if l' = l then (1 : ℝ) else (0 : ℝ))) * m a' l')
        _ = m a l * fAL a l := by
            fin_cases a <;> fin_cases l <;> simp [Fin.sum_univ_succ]
    rw [e1, e2] at hres
    linarith
  have hfne : ∀ a l, fAL a l ≠ 0 := fun a l => (h.hpos a l).ne'
  obtain ⟨S, hS⟩ : ∃ S : Fin 3 → Fin 2 → ℝ, ∀ a l, S a l = ∫ ω, I a l ω * s ω ∂P := ⟨_, fun _ _ => rfl⟩
  obtain ⟨T, hT⟩ : ∃ T : Fin 3 → Fin 2 → ℝ, ∀ a l, T a l = ∫ ω, (I a l ω * Y ω) * s ω ∂P := ⟨_, fun _ _ => rfl⟩
  obtain ⟨μ, hμ⟩ : ∃ μ : ℝ → Fin 3 → Fin 2 → ℝ, ∀ t a l,
      μ t a l = ∫ ω, I a l ω ∂(AutoEIF.PsiDeriv.affinePath P s t) := ⟨_, fun _ _ _ => rfl⟩
  obtain ⟨ν, hν⟩ : ∃ ν : ℝ → Fin 3 → Fin 2 → ℝ, ∀ t a l,
      ν t a l = ∫ ω, (I a l ω * Y ω) ∂(AutoEIF.PsiDeriv.affinePath P s t) := ⟨_, fun _ _ _ => rfl⟩
  have hcm : ∀ (Q : Measure Ω) a l, psiCellMass Q A L a l = ∫ ω, I a l ω ∂Q := by
    intro Q a l; simp only [psiCellMass, hI]
  have hcmo : ∀ (Q : Measure Ω) a l, psiCellMoment Q A L Y a l = ∫ ω, (I a l ω * Y ω) ∂Q := by
    intro Q a l; simp only [psiCellMoment, hI]
  have hμ0 : ∀ a l, μ 0 a l = fAL a l := by
    intro a l; rw [hμ, AutoEIF.PsiDeriv.affinePath_zero]; exact hmass0 a l
  have hν0 : ∀ a l, ν 0 a l = m a l * fAL a l := by
    intro a l; rw [hν, AutoEIF.PsiDeriv.affinePath_zero]; exact hmom0 a l
  have hμd : ∀ a l, HasDerivAt (fun t => μ t a l) (S a l) 0 := by
    intro a l
    have := AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine P (I a l) s hpositive hbound hmeas (hIint P a l) (hIs a l)
    have e : (fun t => μ t a l) = fun t => AutoEIF.PsiDeriv.psiMean (I a l) (AutoEIF.PsiDeriv.affinePath P s t) :=
      funext fun t => hμ t a l
    rw [e, hS]
    exact this
  have hνd : ∀ a l, HasDerivAt (fun t => ν t a l) (T a l) 0 := by
    intro a l
    have := AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine P (fun ω => I a l ω * Y ω) s hpositive hbound hmeas
      (hIY a l) (hIYs a l)
    have e : (fun t => ν t a l) = fun t => AutoEIF.PsiDeriv.psiMean (fun ω => I a l ω * Y ω) (AutoEIF.PsiDeriv.affinePath P s t) :=
      funext fun t => hν t a l
    rw [e, hT]
    exact this
  have hF0 : HasDerivAt (fun t => ∑ a, ∑ l, μ t a l * (ν t (dPol a) l / μ t (dPol a) l))
      (∑ a, ∑ l, (S a l * (ν 0 (dPol a) l / μ 0 (dPol a) l) +
        μ 0 a l * ((T (dPol a) l * μ 0 (dPol a) l - ν 0 (dPol a) l * S (dPol a) l) / μ 0 (dPol a) l ^ 2))) 0 :=
    HasDerivAt.fun_sum fun a _ => HasDerivAt.fun_sum fun l _ =>
      (hμd a l).mul ((hνd (dPol a) l).div (hμd (dPol a) l) (by rw [hμ0]; exact hfne _ _))
  have hpsi : ∀ (Q : Measure Ω) [IsFiniteMeasure Q], psiFun Q A L Y
      = ∑ a, ∑ l, (∫ ω, I a l ω ∂Q) * psiReg Q A L Y (dPol a) l := by
    intro Q _
    exact hcell Q (fun a l => psiReg Q A L Y (dPol a) l)
  have hev : (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) A L Y) =ᶠ[nhds (0 : ℝ)]
      (fun t => ∑ a, ∑ l, μ t a l * (ν t (dPol a) l / μ t (dPol a) l)) := by
    have hball : Metric.ball (0 : ℝ) (1 / cM) ∈ nhds (0 : ℝ) :=
      Metric.ball_mem_nhds _ (one_div_pos.mpr hpositive)
    filter_upwards [hball] with t ht
    have ht' : |t| < 1 / cM := by simpa [Real.dist_eq] using ht
    haveI := AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hmeas hintegrable hzero hpositive hbound ht'
    rw [hpsi (AutoEIF.PsiDeriv.affinePath P s t)]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun l _ => ?_
    have e1 : ∫ ω, I a l ω ∂(AutoEIF.PsiDeriv.affinePath P s t) = μ t a l := (hμ t a l).symm
    rw [e1]
    show μ t a l * (psiCellMoment _ A L Y (dPol a) l / psiCellMass _ A L (dPol a) l) = _
    rw [hcmo, hcm, ← hν, ← hμ]
  -- the derivative as an integral
  have hderiv : deriv P A L Y fAL m (hRepr_memLp mSub P A L Y fAL m h)
      (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g = ∫ ω, hRepr A L Y fAL m ω * s ω ∂P := by
    simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply, Submodule.coe_subtypeL',
      Submodule.coe_subtype, innerSL_apply_apply]
    exact AutoEIF.PsiDeriv.inner_toLp_eq_integral (hRepr_memLp mSub P A L Y fAL m h) _ hrep
  have hpt : ∀ ω, hRepr A L Y fAL m ω * s ω = ∑ a, ∑ l,
      (AutoEIF.ModifiedTreatmentPolicyMean.ratio dPol fAL a l * ((I a l ω * Y ω) * s ω) +
        (m (dPol a) l - AutoEIF.ModifiedTreatmentPolicyMean.ratio dPol fAL a l * m a l) * (I a l ω * s ω)) := by
    intro ω
    have h1 := hdec (fun a l => (AutoEIF.ModifiedTreatmentPolicyMean.ratio dPol fAL a l * (Y ω - m a l)
      + m (dPol a) l) * s ω) ω
    have h2 : hRepr A L Y fAL m ω * s ω = (AutoEIF.ModifiedTreatmentPolicyMean.ratio dPol fAL (A ω) (L ω) *
        (Y ω - m (A ω) (L ω)) + m (dPol (A ω)) (L ω)) * s ω := by
      rw [hRepr_eq]; rfl
    rw [h2]
    refine h1.trans (Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun l _ => ?_)
    ring
  have hint : ∫ ω, hRepr A L Y fAL m ω * s ω ∂P = ∑ a, ∑ l,
      (AutoEIF.ModifiedTreatmentPolicyMean.ratio dPol fAL a l * T a l +
        (m (dPol a) l - AutoEIF.ModifiedTreatmentPolicyMean.ratio dPol fAL a l * m a l) * S a l) := by
    have e : (fun ω => hRepr A L Y fAL m ω * s ω) = fun ω => ∑ a, ∑ l,
      (AutoEIF.ModifiedTreatmentPolicyMean.ratio dPol fAL a l * ((I a l ω * Y ω) * s ω) +
        (m (dPol a) l - AutoEIF.ModifiedTreatmentPolicyMean.ratio dPol fAL a l * m a l) * (I a l ω * s ω)) :=
      funext hpt
    have hterm : ∀ a l, Integrable (fun ω =>
        AutoEIF.ModifiedTreatmentPolicyMean.ratio dPol fAL a l * ((I a l ω * Y ω) * s ω) +
        (m (dPol a) l - AutoEIF.ModifiedTreatmentPolicyMean.ratio dPol fAL a l * m a l) * (I a l ω * s ω)) P :=
      fun a l => ((hIYs a l).const_mul _).add ((hIs a l).const_mul _)
    rw [e]
    rw [integral_finset_sum _ (fun a _ => integrable_finset_sum _ (fun l _ => hterm a l))]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [integral_finset_sum _ (fun l _ => hterm a l)]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [integral_add ((hIYs a l).const_mul _) ((hIs a l).const_mul _), integral_const_mul,
      integral_const_mul, hS, hT]
  refine HasDerivAt.congr_deriv (hF0.congr_of_eventuallyEq hev) ?_
  rw [hderiv, hint]
  simp only [hμ0, hν0]
  simp [Fin.sum_univ_three, Fin.sum_univ_two, AutoEIF.ModifiedTreatmentPolicyMean.ratio,
    AutoEIF.ModifiedTreatmentPolicyMean.shiftedMass, dPol]
  have h10 := hfne 1 0
  have h11 := hfne 1 1
  have h20 := hfne 2 0
  have h21 := hfne 2 1
  field_simp
  ring
