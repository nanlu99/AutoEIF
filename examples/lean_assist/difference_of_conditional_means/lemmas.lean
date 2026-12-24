noncomputable def uu {Ω : Type*} (Y G : Ω → ℝ) (k : ℝ) : Ω → ℝ :=
  fun ω => if G ω = k then Y ω else 0

noncomputable def vv {Ω : Type*} (G : Ω → ℝ) (k : ℝ) : Ω → ℝ :=
  fun ω => if G ω = k then (1:ℝ) else 0

lemma uu_eq {Ω : Type*} (Y G : Ω → ℝ) (k : ℝ) :
    uu Y G k = Set.indicator {ω | G ω = k} Y := by
  funext ω; simp [uu, Set.indicator_apply]

lemma vv_eq {Ω : Type*} (G : Ω → ℝ) (k : ℝ) :
    vv G k = Set.indicator {ω | G ω = k} (1 : Ω → ℝ) := by
  funext ω; simp [vv, Set.indicator_apply]

lemma realv {Ω : Type*} [MeasurableSpace Ω] (Q : Measure Ω) {G : Ω → ℝ} {k : ℝ}
    (hm : MeasurableSet {ω | G ω = k}) :
    Q.real {ω | G ω = k} = ∫ ω, vv G k ω ∂Q := by
  rw [vv_eq]; exact (integral_indicator_one hm).symm

lemma cm_eq {Ω : Type*} [MeasurableSpace Ω] (Q : Measure Ω) (Y G : Ω → ℝ) {k : ℝ}
    (hm : MeasurableSet {ω | G ω = k}) :
    condMean01 Q Y G k = (∫ ω, uu Y G k ω ∂Q) / (∫ ω, vv G k ω ∂Q) := by
  rw [condMean01, realv Q hm] <;> rfl

lemma cm_P {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (Y G : Ω → ℝ) (k : ℝ) :
    condMean01 P Y G k = (∫ ω, uu Y G k ω ∂P) / P.real {ω | G ω = k} := rfl

lemma uu_int {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y G : Ω → ℝ} {k : ℝ}
    (hY : Integrable Y P) (hm : MeasurableSet {ω | G ω = k}) :
    Integrable (uu Y G k) P := by
  rw [uu_eq]; exact hY.indicator hm

lemma vv_int {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsFiniteMeasure P]
    {G : Ω → ℝ} {k : ℝ} (hm : MeasurableSet {ω | G ω = k}) :
    Integrable (vv G k) P := by
  rw [vv_eq]; exact (integrable_const (1:ℝ)).indicator hm

lemma uu_mem {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y G : Ω → ℝ} {k : ℝ}
    (hY : MemLp Y 2 P) (hm : MeasurableSet {ω | G ω = k}) :
    MemLp (uu Y G k) 2 P := by
  rw [uu_eq]; exact hY.indicator hm

lemma vv_mem {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsFiniteMeasure P]
    {G : Ω → ℝ} {k : ℝ} (hm : MeasurableSet {ω | G ω = k}) :
    MemLp (vv G k) 2 P := by
  rw [vv_eq]; exact (memLp_const (1:ℝ)).indicator hm

lemma intMul {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {h w : Ω → ℝ}
    (hh : Integrable h P) (hw : Measurable w) {C : ℝ} (hC : ∀ ω, |w ω| ≤ C) :
    Integrable (fun ω => h ω * w ω) P := by
  refine Integrable.mono' (hh.norm.mul_const C)
    (hh.aestronglyMeasurable.mul hw.aestronglyMeasurable) ?_
  filter_upwards with ω
  rw [norm_mul]
  exact mul_le_mul_of_nonneg_left (by simpa [Real.norm_eq_abs] using hC ω) (norm_nonneg _)

lemma lin {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {u1 u0 v1 v0 w : Ω → ℝ}
    (c1 c0 d1 d0 : ℝ)
    (h1 : Integrable (fun ω => u1 ω * w ω) P) (h0 : Integrable (fun ω => u0 ω * w ω) P)
    (g1 : Integrable (fun ω => v1 ω * w ω) P) (g0 : Integrable (fun ω => v0 ω * w ω) P) :
    ∫ ω, (c1 * u1 ω - c0 * u0 ω - d1 * v1 ω + d0 * v0 ω) * w ω ∂P
      = c1 * ∫ ω, u1 ω * w ω ∂P - c0 * ∫ ω, u0 ω * w ω ∂P
        - d1 * ∫ ω, v1 ω * w ω ∂P + d0 * ∫ ω, v0 ω * w ω ∂P := by
  have e : (fun ω => (c1 * u1 ω - c0 * u0 ω - d1 * v1 ω + d0 * v0 ω) * w ω)
      = fun ω => c1 * (u1 ω * w ω) - c0 * (u0 ω * w ω) - d1 * (v1 ω * w ω)
        + d0 * (v0 ω * w ω) := by funext ω; ring
  rw [e]
  have a1 := h1.const_mul c1
  have a0 := h0.const_mul c0
  have b1 := g1.const_mul d1
  have b0 := g0.const_mul d0
  have i1 : ∫ ω, (c1 * (u1 ω * w ω) - c0 * (u0 ω * w ω) - d1 * (v1 ω * w ω)
        + d0 * (v0 ω * w ω)) ∂P
      = ∫ ω, (c1 * (u1 ω * w ω) - c0 * (u0 ω * w ω) - d1 * (v1 ω * w ω)) ∂P
        + ∫ ω, d0 * (v0 ω * w ω) ∂P := integral_add ((a1.sub a0).sub b1) b0
  have i2 : ∫ ω, (c1 * (u1 ω * w ω) - c0 * (u0 ω * w ω) - d1 * (v1 ω * w ω)) ∂P
      = ∫ ω, (c1 * (u1 ω * w ω) - c0 * (u0 ω * w ω)) ∂P
        - ∫ ω, d1 * (v1 ω * w ω) ∂P := integral_sub (a1.sub a0) b1
  have i3 : ∫ ω, (c1 * (u1 ω * w ω) - c0 * (u0 ω * w ω)) ∂P
      = ∫ ω, c1 * (u1 ω * w ω) ∂P - ∫ ω, c0 * (u0 ω * w ω) ∂P := integral_sub a1 a0
  rw [i1, i2, i3, integral_const_mul, integral_const_mul, integral_const_mul,
    integral_const_mul]

lemma phi_eq {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (Y G : Ω → ℝ)
    (h1 : P.real {ω | G ω = 1} ≠ 0) (h0 : P.real {ω | G ω = 0} ≠ 0) :
    phiCand P Y G = fun ω =>
      (1 / P.real {ω | G ω = 1}) * uu Y G 1 ω - (1 / P.real {ω | G ω = 0}) * uu Y G 0 ω
      - (condMean01 P Y G 1 / P.real {ω | G ω = 1}) * vv G 1 ω
      + (condMean01 P Y G 0 / P.real {ω | G ω = 0}) * vv G 0 ω := by
  funext ω
  unfold phiCand uu vv
  split_ifs <;> first | (exfalso; simp_all; done) | (field_simp; ring)

lemma deriv_cm {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (Y G s : Ω → ℝ) {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    (hG : Measurable G) (hYi : Integrable Y P) (k : ℝ)
    (hk : 0 < P.real {ω | G ω = k}) :
    HasDerivAt (fun t => condMean01 (AutoEIF.PsiDeriv.affinePath P s t) Y G k)
      (((∫ ω, uu Y G k ω * s ω ∂P) * P.real {ω | G ω = k}
        - (∫ ω, uu Y G k ω ∂P) * (∫ ω, vv G k ω * s ω ∂P))
        / (P.real {ω | G ω = k}) ^ 2) 0 := by
  have hm : MeasurableSet {ω | G ω = k} := hG (measurableSet_singleton k)
  have hu := uu_int (P := P) (Y := Y) hYi hm
  have hv := vv_int (P := P) hm
  have hc := AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine P (uu Y G k) s hM hb hs hu
    (intMul hu hs hb)
  have hd := AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine P (vv G k) s hM hb hs hv
    (intMul hv hs hb)
  have h0 : AutoEIF.PsiDeriv.psiMean (vv G k) (AutoEIF.PsiDeriv.affinePath P s 0) ≠ 0 := by
    rw [AutoEIF.PsiDeriv.psiMean_affinePath_zero, AutoEIF.PsiDeriv.psiMean, ← realv P hm]
    exact hk.ne'
  have e : (fun t => condMean01 (AutoEIF.PsiDeriv.affinePath P s t) Y G k)
      = fun t => AutoEIF.PsiDeriv.psiMean (uu Y G k) (AutoEIF.PsiDeriv.affinePath P s t)
        / AutoEIF.PsiDeriv.psiMean (vv G k) (AutoEIF.PsiDeriv.affinePath P s t) := by
    funext t; rw [cm_eq _ Y G hm]; rfl
  rw [e]
  refine (hc.div hd h0).congr_deriv ?_
  rw [AutoEIF.PsiDeriv.affinePath_zero]
  simp only [AutoEIF.PsiDeriv.psiMean, ← realv P hm]
