  have hm1 : MeasurableSet {ω | G ω = 1} := hG (measurableSet_singleton 1)
  have hm0 : MeasurableSet {ω | G ω = 0} := hG (measurableSet_singleton 0)
  have hf0 : P.real {ω | G ω = 0} = 1 - P.real {ω | G ω = 1} := by
    have : {ω | G ω = 0} = {ω | G ω = 1}ᶜ := by
      ext ω; rcases hGbin ω with h | h <;> simp [h]
    rw [this, probReal_compl_eq_one_sub hm1]
  have hpos0 : 0 < P.real {ω | G ω = 0} := by rw [hf0]; linarith
  have hYi : Integrable Y P := hYL2.integrable one_le_two
  have hphi := phi_eq P Y G hpos1.ne' hpos0.ne'
  have hu1 := uu_int (P := P) (Y := Y) hYi hm1
  have hu0 := uu_int (P := P) (Y := Y) hYi hm0
  have hv1 := vv_int (P := P) hm1
  have hv0 := vv_int (P := P) hm0
  refine ⟨?_, ?_, ?_⟩
  · rw [hphi]
    exact ((((uu_mem hYL2 hm1).const_mul _).sub ((uu_mem hYL2 hm0).const_mul _)).sub
      ((vv_mem (P := P) hm1).const_mul _)).add ((vv_mem (P := P) hm0).const_mul _)
  · have hl := lin (P := P) (1 / P.real {ω | G ω = 1}) (1 / P.real {ω | G ω = 0})
      (condMean01 P Y G 1 / P.real {ω | G ω = 1})
      (condMean01 P Y G 0 / P.real {ω | G ω = 0})
      (intMul (w := fun _ => (1:ℝ)) hu1 measurable_const (C := 1) (fun _ => by simp))
      (intMul (w := fun _ => (1:ℝ)) hu0 measurable_const (C := 1) (fun _ => by simp))
      (intMul (w := fun _ => (1:ℝ)) hv1 measurable_const (C := 1) (fun _ => by simp))
      (intMul (w := fun _ => (1:ℝ)) hv0 measurable_const (C := 1) (fun _ => by simp))
    simp only [mul_one] at hl
    rw [hphi]
    refine hl.trans ?_
    have h1 := hpos1.ne'
    have h0 := hpos0.ne'
    rw [← realv P hm1, ← realv P hm0, cm_P, cm_P]
    field_simp
    ring
  · intro s cM hcMpos hcbdd hcmeas hcsint hcszero
    refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, by positivity, fun t ht =>
      ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hcmeas hcsint hcszero hcMpos
        hcbdd ht, ?_⟩, ?_⟩
    · unfold AutoEIF.PsiDeriv.affinePath
      exact withDensity_absolutelyContinuous _ _
    · have h1 := deriv_cm P Y G s hcMpos hcbdd hcmeas hG hYi 1 hpos1
      have h0 := deriv_cm P Y G s hcMpos hcbdd hcmeas hG hYi 0 hpos0
      have e : (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y G)
          = fun t => condMean01 (AutoEIF.PsiDeriv.affinePath P s t) Y G 1
            - condMean01 (AutoEIF.PsiDeriv.affinePath P s t) Y G 0 := rfl
      rw [e]
      refine (h1.sub h0).congr_deriv ?_
      have hl := lin (P := P) (1 / P.real {ω | G ω = 1}) (1 / P.real {ω | G ω = 0})
        (condMean01 P Y G 1 / P.real {ω | G ω = 1})
        (condMean01 P Y G 0 / P.real {ω | G ω = 0})
        (intMul hu1 hcmeas hcbdd) (intMul hu0 hcmeas hcbdd)
        (intMul hv1 hcmeas hcbdd) (intMul hv0 hcmeas hcbdd)
      rw [hphi, hl]
      have h1' := hpos1.ne'
      have h0' := hpos0.ne'
      rw [cm_P, cm_P]
      field_simp
      ring
  
