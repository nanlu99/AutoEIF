  have part1 : ∀ (f : ℝ → ℝ) (q A : ℝ), 0 < A → Monotone f → HasDerivAt f A q → f q = 0 →
      sInf {y : ℝ | 0 ≤ f y} = q := by
    intro f q A hA hmono hf hfq
    have hlo := hf.isLittleO
    rw [Asymptotics.isLittleO_iff] at hlo
    have hev := hlo (show (0:ℝ) < A / 2 by linarith)
    rw [Metric.eventually_nhds_iff] at hev
    obtain ⟨δ, hδ, hδ'⟩ := hev
    have hmem : q ∈ {y : ℝ | 0 ≤ f y} := by simp [hfq]
    have hlb : ∀ y ∈ {y : ℝ | 0 ≤ f y}, q ≤ y := by
      intro y hy
      by_contra hlt
      push_neg at hlt
      have hu : max y (q - δ / 2) < q := max_lt hlt (by linarith)
      have hu2 : q - δ / 2 ≤ max y (q - δ / 2) := le_max_right _ _
      have hu3 : y ≤ max y (q - δ / 2) := le_max_left _ _
      have hd : dist (max y (q - δ / 2)) q < δ := by
        rw [Real.dist_eq, abs_of_neg (by linarith)]
        linarith
      have h1 := hδ' hd
      simp only [smul_eq_mul, Real.norm_eq_abs, hfq, sub_zero] at h1
      have habs : |max y (q - δ / 2) - q| = q - max y (q - δ / 2) := by
        rw [abs_of_neg (by linarith)]; ring
      rw [habs] at h1
      obtain ⟨_, h3⟩ := abs_le.1 h1
      have h4 : f (max y (q - δ / 2)) ≤ f q := hmono hu.le
      have h5 : f y ≤ f (max y (q - δ / 2)) := hmono hu3
      have h6 : 0 < A * (q - max y (q - δ / 2)) := mul_pos hA (by linarith)
      have hy' : 0 ≤ f y := hy
      first | linarith | nlinarith
    exact le_antisymm (csInf_le ⟨q, hlb⟩ hmem) (le_csInf ⟨q, hmem⟩ hlb)
  have key : ∀ (f G : ℝ → ℝ) (q A δ0 : ℝ), 0 < A → 0 < δ0 → HasDerivAt f A q → f q = 0 →
      ContinuousAt G q → (∀ t : ℝ, |t| < δ0 → Monotone (fun y => f y + t * G y)) →
      sInf {y : ℝ | 0 ≤ f y} = q →
      HasDerivAt (fun t => sInf {y : ℝ | 0 ≤ f y + t * G y}) (-(G q) / A) 0 := by
    intro f G q A δ0 hA hδ0 hf hfq hG hmono h0
    rw [hasDerivAt_iff_isLittleO_nhds_zero, Asymptotics.isLittleO_iff]
    intro e he
    obtain ⟨c, hc⟩ : ∃ c : ℝ, c = -(G q) / A := ⟨_, rfl⟩
    rw [← hc]
    have hAc : A * c = -(G q) := by rw [hc]; field_simp
    have hSum : 0 < |c| + e := by positivity
    obtain ⟨η, hη⟩ : ∃ η : ℝ, η = A * e / (4 * (|c| + e)) := ⟨_, rfl⟩
    have hηpos : 0 < η := by rw [hη]; positivity
    have hηle : η * (|c| + e) = A * e / 4 := by rw [hη]; field_simp
    have hlo := hf.isLittleO
    rw [Asymptotics.isLittleO_iff] at hlo
    have E1 := hlo hηpos
    have E2 : ∀ᶠ y in nhds q, |G y - G q| < A * e / 4 := by
      have hpos : 0 < A * e / 4 := by positivity
      filter_upwards [hG.eventually_mem (Metric.ball_mem_nhds (G q) hpos)] with y hy
      simpa [Real.dist_eq] using hy
    have hyp : Filter.Tendsto (fun t : ℝ => q + c * t + e * |t|) (nhds 0) (nhds q) := by
      have h := (show Continuous (fun t : ℝ => q + c * t + e * |t|) by fun_prop).tendsto 0
      simpa using h
    have hym : Filter.Tendsto (fun t : ℝ => q + c * t - e * |t|) (nhds 0) (nhds q) := by
      have h := (show Continuous (fun t : ℝ => q + c * t - e * |t|) by fun_prop).tendsto 0
      simpa using h
    have E3 : ∀ᶠ t : ℝ in nhds 0, |t| < δ0 := by
      filter_upwards [Metric.ball_mem_nhds (0:ℝ) hδ0] with t ht
      simpa [Real.dist_eq] using ht
    filter_upwards [hyp.eventually E1, hym.eventually E1, hyp.eventually E2,
      hym.eventually E2, E3] with t h1p h1m h2p h2m h3
    simp only [zero_add, zero_mul, add_zero, smul_eq_mul, Real.norm_eq_abs, h0]
    by_cases ht0 : t = 0
    · subst ht0
      simp [h0]
    have htpos : 0 < |t| := abs_pos.2 ht0
    have hAe : 0 < A * e * |t| := by positivity
    have hAct : A * (c * t) = -(G q) * t := by rw [← mul_assoc, hAc]
    simp only [smul_eq_mul, Real.norm_eq_abs, hfq, sub_zero] at h1p h1m
    -- upper point
    have hbp : |(q + c * t + e * |t|) - q| ≤ (|c| + e) * |t| := by
      rw [show (q + c * t + e * |t|) - q = c * t + e * |t| by ring]
      calc abs (c * t + e * |t|) ≤ abs (c * t) + abs (e * |t|) := abs_add_le _ _
        _ = (|c| + e) * |t| := by rw [abs_mul, abs_mul, abs_abs, abs_of_pos he]; ring
    have hbm : |(q + c * t - e * |t|) - q| ≤ (|c| + e) * |t| := by
      rw [show (q + c * t - e * |t|) - q = c * t - e * |t| by ring]
      calc abs (c * t - e * |t|) ≤ abs (c * t) + abs (e * |t|) := abs_sub _ _
        _ = (|c| + e) * |t| := by rw [abs_mul, abs_mul, abs_abs, abs_of_pos he]; ring
    have hηp : η * |(q + c * t + e * |t|) - q| ≤ A * e / 4 * |t| := by
      calc _ ≤ η * ((|c| + e) * |t|) := mul_le_mul_of_nonneg_left hbp hηpos.le
        _ = A * e / 4 * |t| := by rw [← mul_assoc, hηle]
    have hηm : η * |(q + c * t - e * |t|) - q| ≤ A * e / 4 * |t| := by
      calc _ ≤ η * ((|c| + e) * |t|) := mul_le_mul_of_nonneg_left hbm hηpos.le
        _ = A * e / 4 * |t| := by rw [← mul_assoc, hηle]
    have hdp : |t * (G (q + c * t + e * |t|) - G q)| ≤ |t| * (A * e / 4) := by
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left h2p.le (abs_nonneg t)
    have hdm : |t * (G (q + c * t - e * |t|) - G q)| ≤ |t| * (A * e / 4) := by
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left h2m.le (abs_nonneg t)
    obtain ⟨hp1, hp2⟩ := abs_le.1 h1p
    obtain ⟨hm1, hm2⟩ := abs_le.1 h1m
    obtain ⟨hdp1, hdp2⟩ := abs_le.1 hdp
    obtain ⟨hdm1, hdm2⟩ := abs_le.1 hdm
    have hposP : 0 < f (q + c * t + e * |t|) + t * G (q + c * t + e * |t|) := by
      first | linarith | nlinarith
    have hnegM : f (q + c * t - e * |t|) + t * G (q + c * t - e * |t|) < 0 := by
      first | linarith | nlinarith
    -- the squeeze
    have hmt := hmono t h3
    have hlb : ∀ y ∈ {y : ℝ | 0 ≤ f y + t * G y}, q + c * t - e * |t| ≤ y := by
      intro y hy
      by_contra hlt
      push_neg at hlt
      have this : f y + t * G y ≤ f (q + c * t - e * |t|) + t * G (q + c * t - e * |t|) :=
        hmt hlt.le
      simp only [Set.mem_setOf_eq] at hy
      linarith
    have hmemp : q + c * t + e * |t| ∈ {y : ℝ | 0 ≤ f y + t * G y} := by
      simp only [Set.mem_setOf_eq]; exact hposP.le
    have hlow := le_csInf ⟨_, hmemp⟩ hlb
    have hup := csInf_le ⟨_, hlb⟩ hmemp
    rw [abs_le]
    constructor <;> linarith
  have hUm : ∀ θ, Measurable (scoreU Y θ) := by
    intro θ
    unfold scoreU
    exact ((Measurable.ite (measurableSet_le measurable_const (measurable_const.sub hY))
      measurable_const measurable_const).const_mul (1 : ℝ)).add_const ((-1 : ℝ) / (3 : ℝ))
  have hUb : ∀ θ ω, |scoreU Y θ ω| ≤ 1 := by
    intro θ ω
    unfold scoreU
    split_ifs <;> (rw [abs_le]; constructor <;> norm_num)
  have hUint : ∀ (Q : Measure Ω) [IsFiniteMeasure Q] (θ : ℝ), Integrable (scoreU Y θ) Q := by
    intro Q _ θ
    exact Integrable.of_bound (hUm θ).aestronglyMeasurable 1
      (Filter.Eventually.of_forall (fun ω => by rw [Real.norm_eq_abs]; exact hUb θ ω))
  have hUmono : ∀ θ' θ : ℝ, ∀ ω, θ' ≤ θ → scoreU Y θ' ω ≤ scoreU Y θ ω := by
    intro θ' θ ω h
    unfold scoreU
    split_ifs <;> linarith
  have hmonoCdf : ∀ (Q : Measure Ω) [IsProbabilityMeasure Q],
      Monotone (fun θ => ∫ ω, scoreU Y θ ω ∂Q) := by
    intro Q _ θ θ' h
    show ∫ ω, scoreU Y θ ω ∂Q ≤ ∫ ω, scoreU Y θ' ω ∂Q
    rw [integral_scoreU_eq_cdf Q Y hY, integral_scoreU_eq_cdf Q Y hY]
    have := measureReal_mono (μ := Q)
      (show {ω | Y ω ≤ θ} ⊆ {ω | Y ω ≤ θ'} from fun ω hω => le_trans hω h)
    linarith
  have hApos : 0 < A := by
    have h0 : 0 ≤ A := by
      have := (hmonoCdf P).deriv_nonneg (x := q)
      rwa [hA.deriv] at this
    exact lt_of_le_of_ne h0 (Ne.symm hA0)
  have hpsi0 : psiFun P Y = q := by
    rw [psiFun_eq_sInf_score P Y hY]
    exact part1 _ q A hApos (hmonoCdf P) hA hroot
  refine ⟨hpsi0, ?_⟩
  intro g s hrep cM hcMpos hcbdd hcmeas hcsint hcszero
  have hUsint : ∀ θ, Integrable (fun ω => scoreU Y θ ω * s ω) P := by
    intro θ
    refine Integrable.of_bound ((hUm θ).mul hcmeas).aestronglyMeasurable cM
      (Filter.Eventually.of_forall (fun ω => ?_))
    rw [Real.norm_eq_abs, abs_mul]
    calc |scoreU Y θ ω| * |s ω| ≤ 1 * cM :=
          mul_le_mul (hUb θ ω) (hcbdd ω) (abs_nonneg _) zero_le_one
      _ = cM := one_mul _
  have hlip : ∀ θ' θ : ℝ, θ' ≤ θ →
      |(∫ ω, scoreU Y θ ω * s ω ∂P) - (∫ ω, scoreU Y θ' ω * s ω ∂P)| ≤
        cM * ((∫ ω, scoreU Y θ ω ∂P) - (∫ ω, scoreU Y θ' ω ∂P)) := by
    intro θ' θ h
    have e1 : (∫ ω, scoreU Y θ ω * s ω ∂P) - (∫ ω, scoreU Y θ' ω * s ω ∂P)
        = ∫ ω, (scoreU Y θ ω * s ω - scoreU Y θ' ω * s ω) ∂P :=
      (integral_sub (hUsint θ) (hUsint θ')).symm
    have e2 : (∫ ω, scoreU Y θ ω ∂P) - (∫ ω, scoreU Y θ' ω ∂P)
        = ∫ ω, (scoreU Y θ ω - scoreU Y θ' ω) ∂P :=
      (integral_sub (hUint P θ) (hUint P θ')).symm
    have hI : Integrable (fun ω => cM * (scoreU Y θ ω - scoreU Y θ' ω)) P :=
      ((hUint P θ).sub (hUint P θ')).const_mul cM
    rw [e1, e2, ← integral_const_mul, ← Real.norm_eq_abs]
    refine norm_integral_le_of_norm_le hI (Filter.Eventually.of_forall (fun ω => ?_))
    have hd := hUmono θ' θ ω h
    rw [Real.norm_eq_abs, ← sub_mul, abs_mul, abs_of_nonneg (sub_nonneg.2 hd)]
    calc (scoreU Y θ ω - scoreU Y θ' ω) * |s ω|
        ≤ (scoreU Y θ ω - scoreU Y θ' ω) * cM :=
          mul_le_mul_of_nonneg_left (hcbdd ω) (sub_nonneg.2 hd)
      _ = cM * (scoreU Y θ ω - scoreU Y θ' ω) := by ring
  have hGcont : ContinuousAt (fun θ => ∫ ω, scoreU Y θ ω * s ω ∂P) q := by
    have hfc : ContinuousAt (fun θ => ∫ ω, scoreU Y θ ω ∂P) q := hA.continuousAt
    rw [ContinuousAt, tendsto_iff_norm_sub_tendsto_zero]
    have hT : Filter.Tendsto (fun θ => cM * |(∫ ω, scoreU Y θ ω ∂P) - (∫ ω, scoreU Y q ω ∂P)|)
        (nhds q) (nhds 0) := by
      have h := ((hfc.tendsto.sub_const (∫ ω, scoreU Y q ω ∂P)).abs).const_mul cM
      simpa using h
    refine squeeze_zero (fun θ => norm_nonneg _) (fun θ => ?_) hT
    rw [Real.norm_eq_abs]
    rcases le_total θ q with hθ | hθ
    · have h1 := hlip θ q hθ
      have h2 : (∫ ω, scoreU Y θ ω ∂P) ≤ (∫ ω, scoreU Y q ω ∂P) := hmonoCdf P hθ
      have e : |(∫ ω, scoreU Y θ ω ∂P) - (∫ ω, scoreU Y q ω ∂P)|
          = (∫ ω, scoreU Y q ω ∂P) - (∫ ω, scoreU Y θ ω ∂P) := by
        rw [abs_sub_comm]; exact abs_of_nonneg (by linarith)
      rw [abs_sub_comm, e]
      exact h1
    · have h1 := hlip q θ hθ
      have h2 : (∫ ω, scoreU Y q ω ∂P) ≤ (∫ ω, scoreU Y θ ω ∂P) := hmonoCdf P hθ
      have e : |(∫ ω, scoreU Y θ ω ∂P) - (∫ ω, scoreU Y q ω ∂P)|
          = (∫ ω, scoreU Y θ ω ∂P) - (∫ ω, scoreU Y q ω ∂P) :=
        abs_of_nonneg (by linarith)
      rw [e]
      exact h1
  have hpath : ∀ t : ℝ, |t| < 1 / cM →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
      ∀ θ : ℝ, ∫ ω, scoreU Y θ ω ∂(AutoEIF.PsiDeriv.affinePath P s t)
        = (∫ ω, scoreU Y θ ω ∂P) + t * ∫ ω, scoreU Y θ ω * s ω ∂P := by
    intro t ht
    refine ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hcmeas hcsint hcszero hcMpos hcbdd ht,
      fun θ => ?_⟩
    exact AutoEIF.PsiDeriv.psiMean_affine P (scoreU Y θ) s t (hUint P θ) (hUsint θ)
      (fun ω => (AutoEIF.PsiDeriv.affine_density_pos hcMpos hcbdd ht ω).le)
      ((measurable_const.add (measurable_const.mul hcmeas)).ennreal_ofReal)
  have hmonoT : ∀ t : ℝ, |t| < 1 / cM →
      Monotone (fun θ => (∫ ω, scoreU Y θ ω ∂P) + t * ∫ ω, scoreU Y θ ω * s ω ∂P) := by
    intro t ht a b hab
    haveI := (hpath t ht).1
    have h : ∫ ω, scoreU Y a ω ∂(AutoEIF.PsiDeriv.affinePath P s t)
        ≤ ∫ ω, scoreU Y b ω ∂(AutoEIF.PsiDeriv.affinePath P s t) :=
      hmonoCdf (AutoEIF.PsiDeriv.affinePath P s t) hab
    rw [(hpath t ht).2 a, (hpath t ht).2 b] at h
    exact h
  have heq : ∀ t : ℝ, |t| < 1 / cM →
      psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y
        = sInf {θ : ℝ | 0 ≤ (∫ ω, scoreU Y θ ω ∂P) + t * ∫ ω, scoreU Y θ ω * s ω ∂P} := by
    intro t ht
    haveI := (hpath t ht).1
    rw [psiFun_eq_sInf_score _ Y hY]
    congr 1
    ext θ
    simp only [Set.mem_setOf_eq]
    rw [(hpath t ht).2 θ]
  have hder : deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g
      = -(∫ ω, scoreU Y q ω * s ω ∂P) / A := by
    rw [deriv_apply_eq_integral P Y q A hh g hrep]
    have h1 : ∀ ω, hRepr P Y q A ω * s ω = -(scoreU Y q ω * s ω) / A := by
      intro ω; simp only [hRepr]; ring
    simp only [h1]
    rw [integral_div, integral_neg]
  refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, one_div_pos.2 hcMpos,
    fun t ht => ⟨(hpath t ht).1, withDensity_absolutelyContinuous P _⟩, ?_⟩
  rw [hder]
  have hK := key (fun θ => ∫ ω, scoreU Y θ ω ∂P) (fun θ => ∫ ω, scoreU Y θ ω * s ω ∂P)
    q A (1 / cM) hApos (one_div_pos.2 hcMpos) hA hroot hGcont hmonoT
    (by rw [← psiFun_eq_sInf_score P Y hY]; exact hpsi0)
  refine hK.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (one_div_pos.2 hcMpos)] with t ht
  exact heq t (by simpa [Real.dist_eq] using ht)
