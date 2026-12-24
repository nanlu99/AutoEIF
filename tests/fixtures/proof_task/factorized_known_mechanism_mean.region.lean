namespace AutoEIF.LLM

open MeasureTheory ProbabilityTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AutoEIF.Generated
open scoped InnerProductSpace ENNReal

/-- A density depending on the first coordinate only passes through the composition product. -/
lemma compProd_withDensity_fst (μ : Measure ℝ) [SFinite μ] (κ : Kernel ℝ ℝ) [IsMarkovKernel κ]
    (g : ℝ → ℝ≥0∞) (hg : Measurable g) :
    (μ.withDensity g) ⊗ₘ κ = (μ ⊗ₘ κ).withDensity (fun p => g p.1) := by
  ext s hs
  have h1 : ∀ a, ∫⁻ b, s.indicator (fun p : ℝ × ℝ => g p.1) (a, b) ∂(κ a)
      = g a * κ a (Prod.mk a ⁻¹' s) := by
    intro a
    have : (fun b => s.indicator (fun p : ℝ × ℝ => g p.1) (a, b))
        = (Prod.mk a ⁻¹' s).indicator (fun _ => g a) := by
      ext b; by_cases h : (a, b) ∈ s <;> simp [Set.indicator, h]
    rw [this, lintegral_indicator_const (measurable_prodMk_left hs), mul_comm]
  rw [Measure.compProd_apply hs, withDensity_apply _ hs, ← lintegral_indicator hs,
    Measure.lintegral_compProd
      ((show Measurable (fun p : ℝ × ℝ => g p.1) from hg.comp measurable_fst).indicator hs)]
  simp_rw [h1]
  rw [lintegral_withDensity_eq_lintegral_mul _ hg (Kernel.measurable_kernel_prodMk_left hs)]
  rfl

lemma map_path_eq {Ω β : Type*} [MeasurableSpace Ω] [MeasurableSpace β]
    (P Q : Measure Ω) (f : Ω → β) (hf : Measurable f) (g : β → ℝ≥0∞) (hg : Measurable g)
    (hQ : ∀ D, MeasurableSet D → Q (f ⁻¹' D) = ∫⁻ ω in f ⁻¹' D, g (f ω) ∂P) :
    Q.map f = (P.map f).withDensity g := by
  ext D hD
  rw [Measure.map_apply hf hD, withDensity_apply _ hD, setLIntegral_map hD hg hf, hQ D hD]

lemma abs_mul_lt_one' {Ω : Type*} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) (ω : Ω) : |t * s ω| < 1 := by
  rw [abs_mul]
  calc |t| * |s ω| ≤ |t| * M := mul_le_mul_of_nonneg_left (hb ω) (abs_nonneg t)
    _ < (1 / M) * M := mul_lt_mul_of_pos_right ht hM
    _ = 1 := by field_simp

lemma path_set_apply {Ω : Type*} [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (u0 u2 : Ω → ℝ) (M : ℝ) (hM : 0 < M)
    (hi0 : Integrable u0 P) (hi2 : Integrable u2 P)
    (hb0 : ∀ ω, |u0 ω| ≤ M) (hb2 : ∀ ω, |u2 ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / (2 * M)) {S : Set Ω} (hS : MeasurableSet S)
    (hcent : ∫ ω in S, u2 ω ∂P = 0) :
    AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t S
      = ∫⁻ ω in S, ENNReal.ofReal (1 + t * u0 ω) ∂P := by
  have hM2 : 0 < 2 * M := by linarith
  have hb : ∀ ω, |u0 ω + u2 ω| ≤ 2 * M :=
    fun ω => (abs_add_le _ _).trans (by linarith [hb0 ω, hb2 ω])
  have hpos : ∀ ω, 0 < 1 + t * (u0 ω + u2 ω) :=
    fun ω => AutoEIF.PsiDeriv.affine_density_pos hM2 hb ht ω
  have hb0' : ∀ ω, |u0 ω| ≤ 2 * M := fun ω => (hb0 ω).trans (by linarith)
  have hpos0 : ∀ ω, 0 < 1 + t * u0 ω :=
    fun ω => AutoEIF.PsiDeriv.affine_density_pos hM2 hb0' ht ω
  unfold AutoEIF.PsiDeriv.affinePath
  rw [withDensity_apply _ hS]
  have hint1 : Integrable (fun ω => 1 + t * (u0 ω + u2 ω)) P :=
    (integrable_const 1).add ((hi0.add hi2).const_mul t)
  have hint0 : Integrable (fun ω => 1 + t * u0 ω) P :=
    (integrable_const 1).add (hi0.const_mul t)
  rw [← ofReal_integral_eq_lintegral_ofReal hint1.restrict
        (Filter.Eventually.of_forall fun ω => (hpos ω).le),
      ← ofReal_integral_eq_lintegral_ofReal hint0.restrict
        (Filter.Eventually.of_forall fun ω => (hpos0 ω).le)]
  congr 1
  have : (fun ω => 1 + t * (u0 ω + u2 ω)) = fun ω => (1 + t * u0 ω) + t * u2 ω := by
    ext ω; ring
  rw [this, integral_add hint0.restrict (hi2.restrict.const_mul t), integral_const_mul, hcent]
  ring

/-- (T-A) The bounded affine paths stay in the known-propensity model, and `Ψ` is differentiable
along them with derivative `⟪hRepr, s⟫`. -/
theorem target_derivative_along_model_paths :
    AutoEIF.Generated.TargetDerivativeAlongModelPaths_Statement.{u} := by
  unfold AutoEIF.Generated.TargetDerivativeAlongModelPaths_Statement
  intro Ω m₀ P instP c0 c1 c2 hh hk0 hMeas hmono hle htop π₀ instπ hP u0 u2 M hs
  have hM := hs.pos
  have hM2 : 0 < 2 * M := by linarith
  have hm1 : Measurable c1 := by
    have := hle 1; rw [filtration_one] at this; exact measurable_iff_comap_le.2 this
  have hm02 : Measurable (fun ω => (c0 ω, c1 ω)) := by
    have := hle 2; rw [filtration_two] at this; exact measurable_iff_comap_le.2 this
  have hm0 : Measurable c0 := measurable_fst.comp hm02
  have hm10 : Measurable (fun ω => (c1 ω, c0 ω)) := hm1.prodMk hm0
  have hu0m : Measurable u0 := (hs.block0.meas.mono (hle 1)).measurable
  have hu2m : Measurable u2 := (hs.block2.meas.mono (hle 3)).measurable
  have hi0 := hs.block0.intg
  have hi2 := hs.block2.intg
  have hmean0 : ∫ ω, u0 ω ∂P = 0 :=
    AutoEIF.FactorizedTangent.integral_eq_zero_of_condExp_eq_zero (hle 0) hs.block0.centred
  have hmean2 : ∫ ω, u2 ω ∂P = 0 :=
    AutoEIF.FactorizedTangent.integral_eq_zero_of_condExp_eq_zero (hle 2) hs.block2.centred
  have hset2 : ∀ S, MeasurableSet[filtration c0 c1 c2 2] S → ∫ ω in S, u2 ω ∂P = 0 := by
    intro S hS
    rw [← setIntegral_condExp (hle 2) hs.block2.intg hS]
    have : ∫ ω in S, (P[u2 | filtration c0 c1 c2 2]) ω ∂P = ∫ ω in S, (0 : Ω → ℝ) ω ∂P :=
      integral_congr_ae (ae_restrict_of_ae hs.block2.centred)
    rw [this]; simp
  obtain ⟨a, ha, hua⟩ : ∃ a : ℝ → ℝ, Measurable a ∧ u0 = a ∘ c1 := by
    have h1 : StronglyMeasurable[filtration c0 c1 c2 1] u0 := hs.block0.meas
    rw [filtration_one] at h1
    obtain ⟨a, ha, hua⟩ := h1.exists_eq_measurable_comp
    exact ⟨a, ha.measurable, hua⟩
  have hua' : ∀ ω, u0 ω = a (c1 ω) := fun ω => congrFun hua ω
  have hbs : ∀ ω, |u0 ω + u2 ω| ≤ 2 * M :=
    fun ω => (abs_add_le _ _).trans (by linarith [hs.bound0 ω, hs.bound2 ω])
  have hsint : Integrable (fun ω => u0 ω + u2 ω) P := hi0.add hi2
  have hsmean : ∫ ω, (u0 ω + u2 ω) ∂P = 0 := by
    rw [integral_add hi0 hi2, hmean0, hmean2]; simp
  refine ⟨AutoEIF.PsiDeriv.affinePath_zero P _, one_div_pos.2 hM2, ?_, ?_⟩
  · intro t ht
    have hprob : IsProbabilityMeasure
        (AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t) :=
      AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure (hu0m.add hu2m) hsint hsmean hM2 hbs ht
    refine ⟨⟨hprob, ?_, ?_⟩, MeasureTheory.withDensity_absolutelyContinuous _ _⟩
    · -- square integrability
      have hle2 : AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t ≤ (2 : ℝ≥0∞) • P := by
        refine Measure.le_iff.2 fun S hS => ?_
        unfold AutoEIF.PsiDeriv.affinePath
        rw [withDensity_apply _ hS, Measure.smul_apply, smul_eq_mul]
        calc ∫⁻ ω in S, ENNReal.ofReal (1 + t * (u0 ω + u2 ω)) ∂P
            ≤ ∫⁻ ω in S, 2 ∂P := by
              refine lintegral_mono fun ω => ?_
              have h1 := abs_mul_lt_one' hM2 hbs ht ω
              have h2 : 1 + t * (u0 ω + u2 ω) ≤ 2 := by
                have := le_abs_self (t * (u0 ω + u2 ω)); linarith
              calc ENNReal.ofReal (1 + t * (u0 ω + u2 ω)) ≤ ENNReal.ofReal 2 :=
                    ENNReal.ofReal_le_ofReal h2
                _ = 2 := by simp
          _ = 2 * P S := by rw [lintegral_const, Measure.restrict_apply_univ]
      exact hP.sqIntegrable.of_measure_le_smul (by simp) hle2
    · -- known factor
      set Q := AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t with hQdef
      have hg : Measurable (fun x : ℝ => ENNReal.ofReal (1 + t * a x)) :=
        (measurable_const.add (measurable_const.mul ha)).ennreal_ofReal
      have hQ : ∀ {β : Type} [MeasurableSpace β] (f : Ω → β), Measurable f →
          (∀ D, MeasurableSet D → MeasurableSet[filtration c0 c1 c2 2] (f ⁻¹' D)) →
          ∀ D, MeasurableSet D →
            Q (f ⁻¹' D) = ∫⁻ ω in f ⁻¹' D, ENNReal.ofReal (1 + t * a (c1 ω)) ∂P := by
        intro β _ f hf hF D hD
        have hS2 := hF D hD
        have := path_set_apply P u0 u2 M hM hi0 hi2 hs.bound0 hs.bound2 ht
          (hf hD) (hset2 _ hS2)
        rw [hQdef, this]
        simp_rw [hua']
      have hX2 : ∀ D, MeasurableSet D → MeasurableSet[filtration c0 c1 c2 2] (c1 ⁻¹' D) := by
        intro D hD
        have h1 : MeasurableSet[filtration c0 c1 c2 1] (c1 ⁻¹' D) := by
          rw [filtration_one]; exact (MeasurableSpace.measurableSet_comap).2 ⟨D, hD, rfl⟩
        exact hmono (by norm_num : 1 ≤ 2) _ h1
      have hXA2 : ∀ B, MeasurableSet B →
          MeasurableSet[filtration c0 c1 c2 2] ((fun ω => (c1 ω, c0 ω)) ⁻¹' B) := by
        intro B hB
        rw [filtration_two]
        refine (MeasurableSpace.measurableSet_comap).2 ⟨Prod.swap ⁻¹' B, measurable_swap hB, ?_⟩
        rfl
      have e1 : Q.map (fun ω => (c1 ω, c0 ω))
          = (P.map (fun ω => (c1 ω, c0 ω))).withDensity
              (fun p => ENNReal.ofReal (1 + t * a p.1)) :=
        map_path_eq P Q _ hm10 _ (hg.comp measurable_fst)
          (fun D hD => hQ _ hm10 hXA2 D hD)
      have e2 : Q.map c1 = (P.map c1).withDensity (fun x => ENNReal.ofReal (1 + t * a x)) :=
        map_path_eq P Q _ hm1 _ hg (fun D hD => hQ _ hm1 hX2 D hD)
      have hK := hP.knownFactor
      show Q.map (fun ω => (c1 ω, c0 ω)) = (Q.map (fun ω => c1 ω)) ⊗ₘ π₀
      rw [e1]
      have e2' : Q.map (fun ω => c1 ω) = (P.map c1).withDensity
          (fun x => ENNReal.ofReal (1 + t * a x)) := e2
      rw [e2', compProd_withDensity_fst _ _ _ hg, ← hK]
  · -- the derivative
    have hYs : Integrable (fun ω => c2 ω * (u0 ω + u2 ω)) P :=
      hk0.mul_bdd (hu0m.add hu2m).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hbs ω)
    have hd := AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine P c2 (fun ω => u0 ω + u2 ω) hM2 hbs
      (hu0m.add hu2m) hk0 hYs
    have e : ∫ ω, hRepr P c0 c1 c2 ω * (u0 ω + u2 ω) ∂P = ∫ ω, c2 ω * (u0 ω + u2 ω) ∂P := by
      have e' : ∀ ω, hRepr P c0 c1 c2 ω * (u0 ω + u2 ω)
          = c2 ω * (u0 ω + u2 ω) - (∫ ω', c2 ω' ∂P) * (u0 ω + u2 ω) := by
        intro ω; simp only [hRepr]; ring
      simp_rw [e']
      rw [integral_sub hYs (hsint.const_mul _), integral_const_mul, hsmean]; ring
    rw [e]
    exact hd

section TB1Helpers

variable {Ω : Type*} {G V m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- Truncation at level `n`. -/
noncomputable def ptrunc (n : ℝ) (f : Ω → ℝ) : Ω → ℝ := fun ω => max (-n) (min (f ω) n)

theorem ptrunc_abs_le {n : ℝ} (hn : 0 ≤ n) (f : Ω → ℝ) (ω : Ω) : |ptrunc n f ω| ≤ n := by
  unfold ptrunc
  rw [abs_le]
  constructor
  · exact le_max_left _ _
  · exact max_le (by linarith) (min_le_right _ _)

theorem ptrunc_sm {m : MeasurableSpace Ω} {n : ℝ} {f : Ω → ℝ} (hf : StronglyMeasurable[m] f) :
    StronglyMeasurable[m] (ptrunc n f) :=
  (measurable_const.max (hf.measurable.min measurable_const)).stronglyMeasurable

theorem abs_ptrunc_sub_le {n : ℝ} (hn : 0 ≤ n) (f : Ω → ℝ) (ω : Ω) :
    |ptrunc n f ω - f ω| ≤ |f ω| := by
  unfold ptrunc
  have ha := le_abs_self (f ω)
  have hb := neg_abs_le (f ω)
  rcases le_total (f ω) n with h1 | h1 <;> rcases le_total (-n) (f ω) with h2 | h2
  · rw [min_eq_left h1, max_eq_right h2, sub_self, abs_zero]
    exact abs_nonneg _
  · rw [min_eq_left h1, max_eq_left h2, abs_le]
    constructor <;> linarith
  · rw [min_eq_right h1, max_eq_right (by linarith), abs_le]
    constructor <;> linarith
  · rw [min_eq_right h1, max_eq_left (by linarith), abs_le]
    constructor <;> linarith

theorem ptrunc_eventually_eq (f : Ω → ℝ) (ω : Ω) :
    ∀ᶠ n : ℕ in Filter.atTop, ptrunc (n : ℝ) f ω = f ω := by
  obtain ⟨N, hN⟩ := exists_nat_ge |f ω|
  refine Filter.eventually_atTop.2 ⟨N, fun n hn => ?_⟩
  have hn' : |f ω| ≤ (n : ℝ) := hN.trans (by exact_mod_cast hn)
  have h1 : f ω ≤ n := (le_abs_self _).trans hn'
  have h2 : -(n : ℝ) ≤ f ω := by have := neg_abs_le (f ω); linarith
  unfold ptrunc
  rw [min_eq_left h1, max_eq_right h2]

theorem ptrunc_of_abs_le {n : ℝ} {f : Ω → ℝ} {ω : Ω} (h : |f ω| ≤ n) : ptrunc n f ω = f ω := by
  unfold ptrunc
  rw [abs_le] at h
  rw [min_eq_left h.2, max_eq_right h.1]

/-- The bounded approximant `trunc_{2n}(trunc_n f − E[trunc_n f | G])` of a block element. -/
noncomputable def pApprox (P : Measure[m₀] Ω) (G : MeasurableSpace Ω) (f : Ω → ℝ) (n : ℕ) :
    Ω → ℝ :=
  ptrunc (2 * n) (fun ω => ptrunc n f ω - (P[ptrunc n f | G]) ω)

theorem pcondExp_abs_le_of_bdd {m : MeasurableSpace Ω} {W : Ω → ℝ} {c : ℝ}
    (hWb : ∀ᵐ ω ∂P, |W ω| ≤ c) : ∀ᵐ ω ∂P, |(P[W | m]) ω| ≤ max c 0 := by
  have h := ae_bdd_condExp_of_ae_bdd (m := m) (μ := P) (R := c.toNNReal) (f := W)
    (hWb.mono fun ω hω => hω.trans (Real.le_coe_toNNReal c))
  simpa [Real.coe_toNNReal'] using h

theorem pApprox_ae_eq [IsProbabilityMeasure P] (f : Ω → ℝ) (n : ℕ) :
    pApprox P G f n =ᵐ[P] fun ω => ptrunc n f ω - (P[ptrunc n f | G]) ω := by
  have hb := pcondExp_abs_le_of_bdd (m := G) (P := P) (W := ptrunc n f) (c := n)
    (Filter.Eventually.of_forall fun ω => ptrunc_abs_le (Nat.cast_nonneg n) f ω)
  filter_upwards [hb] with ω h
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rw [max_eq_left hn] at h
  have h1 := ptrunc_abs_le hn f ω
  have hd : |ptrunc n f ω - (P[ptrunc n f | G]) ω| ≤ 2 * n := by
    calc |ptrunc n f ω - (P[ptrunc n f | G]) ω| ≤ |ptrunc n f ω| + |(P[ptrunc n f | G]) ω| :=
          abs_sub _ _
      _ ≤ n + n := add_le_add h1 h
      _ = 2 * n := by ring
  exact ptrunc_of_abs_le (f := fun ω => ptrunc n f ω - (P[ptrunc n f | G]) ω) (ω := ω) hd

theorem ptendsto_eLpNorm_two_zero_of_dominated {α ι : Type*} [MeasurableSpace α]
    {μ : Measure α} {l : Filter ι} [l.IsCountablyGenerated] {F : ι → α → ℝ} {G : α → ℝ}
    (hG : MemLp G 2 μ) (hF_meas : ∀ᶠ i in l, Measurable (F i))
    (h_bound : ∀ᶠ i in l, ∀ᵐ x ∂μ, |F i x| ≤ G x)
    (h_lim : ∀ᵐ x ∂μ, Filter.Tendsto (fun i ↦ F i x) l (nhds 0)) :
    Filter.Tendsto (fun i ↦ eLpNorm (F i) 2 μ) l (nhds 0) := by
  have h2 : (2 : ℝ≥0∞) ≠ 0 := two_ne_zero
  have h2t : (2 : ℝ≥0∞) ≠ ∞ := ENNReal.ofNat_ne_top
  have hlim' : ∀ᵐ x ∂μ, Filter.Tendsto (fun i ↦ ‖F i x‖ₑ ^ (2 : ℝ)) l (nhds 0) := by
    filter_upwards [h_lim] with x hx
    have h1 : Filter.Tendsto (fun i ↦ ‖F i x‖ₑ) l (nhds 0) := by
      simpa using (continuous_enorm.tendsto (0 : ℝ)).comp hx
    have h3 := ((ENNReal.continuous_rpow_const (y := (2 : ℝ))).tendsto 0).comp h1
    rwa [ENNReal.zero_rpow_of_pos (y := 2) (by norm_num)] at h3
  have hbd : ∀ᶠ i in l, ∀ᵐ x ∂μ, ‖F i x‖ₑ ^ (2 : ℝ) ≤ ‖G x‖ₑ ^ (2 : ℝ) := by
    filter_upwards [h_bound] with i hi
    filter_upwards [hi] with x hx
    refine ENNReal.rpow_le_rpow ?_ (by norm_num)
    rw [Real.enorm_eq_ofReal_abs, Real.enorm_eq_ofReal_abs]
    exact ENNReal.ofReal_le_ofReal (hx.trans (le_abs_self _))
  have hfin : ∫⁻ x, ‖G x‖ₑ ^ (2 : ℝ) ∂μ ≠ ∞ := by
    have := lintegral_rpow_enorm_lt_top_of_eLpNorm_lt_top h2 h2t hG.eLpNorm_lt_top
    rw [ENNReal.toReal_ofNat] at this
    exact this.ne
  have hint : Filter.Tendsto (fun i ↦ ∫⁻ x, ‖F i x‖ₑ ^ (2 : ℝ) ∂μ) l (nhds 0) := by
    have key := tendsto_lintegral_filter_of_dominated_convergence (μ := μ)
      (F := fun i x ↦ ‖F i x‖ₑ ^ (2 : ℝ)) (f := fun _ ↦ 0) (fun x ↦ ‖G x‖ₑ ^ (2 : ℝ))
      (hF_meas.mono fun i hi ↦ hi.enorm.pow_const _) hbd hfin hlim'
    rwa [lintegral_zero] at key
  have hc : Filter.Tendsto (fun y : ℝ≥0∞ ↦ y ^ (1 / (2 : ℝ))) (nhds 0) (nhds 0) := by
    have := (ENNReal.continuous_rpow_const (y := 1 / (2 : ℝ))).tendsto 0
    rwa [ENNReal.zero_rpow_of_pos (y := 1 / 2) (by norm_num)] at this
  refine (hc.comp hint).congr fun i ↦ ?_
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal h2 h2t, ENNReal.toReal_ofNat]
  rfl

/-- Truncation + recentring: bounded block approximants of a block element. -/
theorem pApprox_facts [IsProbabilityMeasure P] (hG : G ≤ m₀) (hGV : G ≤ V) (hV : V ≤ m₀)
    {f : Ω → ℝ} (hfm : StronglyMeasurable[V] f) (hf2 : MemLp f 2 P)
    (hfc : P[f | G] =ᵐ[P] 0) :
    (∀ n : ℕ, StronglyMeasurable[V] (pApprox P G f n) ∧
        (∀ ω, |pApprox P G f n ω| ≤ 2 * (n : ℝ)) ∧ P[pApprox P G f n | G] =ᵐ[P] 0) ∧
      Filter.Tendsto (fun n : ℕ => eLpNorm (fun ω => pApprox P G f n ω - f ω) 2 P)
        Filter.atTop (nhds 0) := by
  have hfm0 : StronglyMeasurable[m₀] f := hfm.mono hV
  have hmeas : ∀ n : ℕ, StronglyMeasurable[V] (pApprox P G f n) := fun n => by
    unfold pApprox
    exact ptrunc_sm ((ptrunc_sm hfm).sub (stronglyMeasurable_condExp.mono hGV))
  have hti : ∀ n : ℕ, Integrable (ptrunc n f) P := fun n => Integrable.of_bound
    (ptrunc_sm hfm0).aestronglyMeasurable n
    (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact ptrunc_abs_le (Nat.cast_nonneg n) f ω)
  refine ⟨fun n => ⟨hmeas n, fun ω => ptrunc_abs_le (by positivity) _ ω, ?_⟩, ?_⟩
  · refine (condExp_congr_ae (pApprox_ae_eq f n)).trans ?_
    have h1 : P[fun ω => ptrunc n f ω - (P[ptrunc n f | G]) ω | G]
        =ᵐ[P] P[ptrunc n f | G] - P[P[ptrunc n f | G] | G] :=
      condExp_sub (m := G) (hti n) (integrable_condExp (m := G) (μ := P) (f := ptrunc n f))
    have h2 : P[P[ptrunc n f | G] | G] = P[ptrunc n f | G] :=
      condExp_of_stronglyMeasurable hG stronglyMeasurable_condExp integrable_condExp
    filter_upwards [h1] with ω e1
    rw [e1, Pi.sub_apply, h2]
    simp
  · let D : ℕ → Ω → ℝ := fun n ω => ptrunc n f ω - f ω
    have hDm : ∀ n, StronglyMeasurable[m₀] (D n) := fun n => (ptrunc_sm hfm0).sub hfm0
    have hD : Filter.Tendsto (fun n => eLpNorm (D n) 2 P) Filter.atTop (nhds 0) := by
      refine ptendsto_eLpNorm_two_zero_of_dominated (G := fun ω => ‖f ω‖) hf2.norm
        (Filter.Eventually.of_forall fun n => (hDm n).measurable)
        (Filter.Eventually.of_forall fun n => Filter.Eventually.of_forall fun ω => ?_) ?_
      · show |D n ω| ≤ ‖f ω‖
        rw [Real.norm_eq_abs]
        exact abs_ptrunc_sub_le (Nat.cast_nonneg n) f ω
      · refine Filter.Eventually.of_forall fun ω => ?_
        refine tendsto_const_nhds.congr' ?_
        filter_upwards [ptrunc_eventually_eq f ω] with n hn
        show (0 : ℝ) = ptrunc n f ω - f ω
        rw [hn, sub_self]
    have h2D : Filter.Tendsto (fun n => 2 * eLpNorm (D n) 2 P) Filter.atTop (nhds 0) := by
      have := ENNReal.Tendsto.const_mul hD (Or.inr ENNReal.ofNat_ne_top) (a := 2)
      simpa using this
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h2D
      (fun n => zero_le _) (fun n => ?_)
    have hfi : Integrable f P := hf2.integrable (by norm_num)
    have hDi : Integrable (D n) P := (hti n).sub hfi
    have hsplit : P[D n | G] =ᵐ[P] P[ptrunc n f | G] - P[f | G] := condExp_sub (hti n) hfi G
    have heq : (fun ω => pApprox P G f n ω - f ω)
        =ᵐ[P] fun ω => D n ω - (P[D n | G]) ω := by
      filter_upwards [pApprox_ae_eq (G := G) (P := P) f n, hsplit, hfc]
        with ω e3 e4 e5
      rw [e3, e4]
      simp only [Pi.sub_apply, D]
      rw [e5]
      simp only [Pi.zero_apply, sub_zero]
      ring
    have hle : eLpNorm (fun ω => D n ω - (P[D n | G]) ω) 2 P ≤ 2 * eLpNorm (D n) 2 P := by
      calc eLpNorm (fun ω => D n ω - (P[D n | G]) ω) 2 P
          ≤ eLpNorm (D n) 2 P + eLpNorm (P[D n | G]) 2 P :=
            eLpNorm_sub_le (hDm n).aestronglyMeasurable
              ((stronglyMeasurable_condExp.mono hG).aestronglyMeasurable) (by norm_num)
        _ ≤ eLpNorm (D n) 2 P + eLpNorm (D n) 2 P := add_le_add le_rfl eLpNorm_condExp_le
        _ = 2 * eLpNorm (D n) 2 P := by rw [two_mul]
    calc eLpNorm (fun ω => pApprox P G f n ω - f ω) 2 P
        = eLpNorm (fun ω => D n ω - (P[D n | G]) ω) 2 P := eLpNorm_congr_ae heq
      _ ≤ 2 * eLpNorm (D n) 2 P := hle

end TB1Helpers

section TB1Main

variable {Ω : Type*} [m₀ : MeasurableSpace Ω]

/-- A generator of the declared tangent space lies in the closed span of the bounded scores. -/
theorem mem_pathTangent_of_block (P : Measure Ω) [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ)
    (hmono : Monotone (filtration c0 c1 c2))
    (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀) (j : ℕ) (hj : j = 0 ∨ j = 2)
    (c : CandidateIF P) (hc : AutoEIF.FactorizedTangent.MemBlock P (filtration c0 c1 c2) j c.raw) :
    c.toL2ZeroMean ∈ pathTangent P c0 c1 c2 := by
  have hGV : filtration c0 c1 c2 j ≤ filtration c0 c1 c2 (j + 1) := hmono (Nat.le_succ j)
  obtain ⟨hAm, hAt⟩ := pApprox_facts (P := P) (hle j) hGV (hle (j + 1)) hc.meas c.memLp2 hc.centred
  have hz : ∀ i, AutoEIF.FactorizedTangent.MemBlock P (filtration c0 c1 c2) i (0 : Ω → ℝ) :=
    fun i => ⟨stronglyMeasurable_zero, integrable_zero _ _ _, by rw [condExp_zero]⟩
  have key : ∀ n : ℕ, ∃ g ∈ boundedModelScores P c0 c1 c2,
      (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P]
        pApprox P (filtration c0 c1 c2 j) c.raw n := by
    intro n
    have hbl : AutoEIF.FactorizedTangent.MemBlock P (filtration c0 c1 c2) j
        (pApprox P (filtration c0 c1 c2 j) c.raw n) :=
      ⟨(hAm n).1, Integrable.of_bound ((hAm n).1.mono (hle (j + 1))).aestronglyMeasurable
        (2 * (n : ℝ)) (Filter.Eventually.of_forall fun ω => by
          rw [Real.norm_eq_abs]; exact (hAm n).2.1 ω), (hAm n).2.2⟩
    have hbd := (hAm n).2.1
    have hMpos : (0 : ℝ) < 2 * (n : ℝ) + 1 := by positivity
    rcases hj with rfl | rfl
    · have hs : IsModelScore P c0 c1 c2 (pApprox P (filtration c0 c1 c2 0) c.raw n) 0
          (2 * (n : ℝ) + 1) :=
        ⟨hMpos, hbl, fun ω => (hbd ω).trans (by linarith), hz 2, fun ω => by
          simpa using hMpos.le⟩
      refine ⟨_, scoreCandidate_mem_boundedModelScores P c0 c1 c2 hle hs, ?_⟩
      filter_upwards [scoreCandidate_coe P c0 c1 c2 hle hs] with ω h
      simpa using h
    · have hs : IsModelScore P c0 c1 c2 0 (pApprox P (filtration c0 c1 c2 2) c.raw n)
          (2 * (n : ℝ) + 1) :=
        ⟨hMpos, hz 0, fun ω => by simpa using hMpos.le, hbl,
          fun ω => (hbd ω).trans (by linarith)⟩
      refine ⟨_, scoreCandidate_mem_boundedModelScores P c0 c1 c2 hle hs, ?_⟩
      filter_upwards [scoreCandidate_coe P c0 c1 c2 hle hs] with ω h
      simpa using h
  choose g hgS hgc using key
  have hT : Filter.Tendsto g Filter.atTop (nhds c.toL2ZeroMean) := by
    rw [tendsto_subtype_rng, Lp.tendsto_Lp_iff_tendsto_eLpNorm']
    refine hAt.congr (fun n => ?_)
    refine eLpNorm_congr_ae ?_
    filter_upwards [hgc n, c.coeFn_toL2ZeroMean] with ω h1 h2
    simp only [Pi.sub_apply]
    rw [h1, h2]
  have h1 : c.toL2ZeroMean ∈ closure (boundedModelScores P c0 c1 c2) :=
    mem_closure_of_tendsto hT (Filter.Eventually.of_forall hgS)
  have h2 : closure (boundedModelScores P c0 c1 c2) ⊆
      closure ((Submodule.span ℝ (boundedModelScores P c0 c1 c2) : Set ↥(L2ZeroMean P))) :=
    closure_mono Submodule.subset_span
  unfold pathTangent
  rw [← SetLike.mem_coe, Submodule.topologicalClosure_coe]
  exact h2 h1

end TB1Main

/-- (T-B1) The bounded model scores are dense in the declared tangent space. -/
theorem tangent_le_pathTangent :
    AutoEIF.Generated.TangentLePathTangent_Statement.{u} := by
  unfold AutoEIF.Generated.TangentLePathTangent_Statement
  intro Ω m₀ P instP c0 c1 c2 hh hk0 hMeas hmono hle htop
  unfold tangent
  rw [Submodule.span_le]
  rintro _ ⟨j, hj, c, hc, rfl⟩
  have hj' : j = 0 ∨ j = 2 := by
    simpa [retainedIndices] using hj
  exact mem_pathTangent_of_block P c0 c1 c2 hmono hle j hj' c hc

/-! ### Auxiliary material for (T-B2): the declared tangent space is the kernel of a continuous
linear map `g ↦ E[g | F 2] - E[g | F 1]`, hence closed. -/

theorem integral_coe_of_mem_L2ZeroMean {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (g : ↥(L2ZeroMean P)) :
    ∫ ω, ((g : Lp ℝ 2 P) : Ω → ℝ) ω ∂P = 0 := by
  have hg := g.2
  change (g : Lp ℝ 2 P) ∈ LinearMap.ker (integralL2 P).toLinearMap at hg
  rw [LinearMap.mem_ker] at hg
  have h1 : integralL2 P (g : Lp ℝ 2 P) = ∫ ω, ((g : Lp ℝ 2 P) : Ω → ℝ) ω ∂P := by
    change ⟪oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ = _
    rw [MeasureTheory.L2.inner_def]
    have h_one_ae : (oneL2 P : Ω → ℝ) =ᵐ[P] fun _ => (1 : ℝ) :=
      MemLp.coeFn_toLp (memLp_const (1 : ℝ))
    apply integral_congr_ae
    filter_upwards [h_one_ae] with a ha
    have hcomm : ⟪((oneL2 P : Lp ℝ 2 P) : Ω → ℝ) a, ((g : Lp ℝ 2 P) : Ω → ℝ) a⟫_ℝ
        = ((g : Lp ℝ 2 P) : Ω → ℝ) a * ((oneL2 P : Lp ℝ 2 P) : Ω → ℝ) a := rfl
    rw [hcomm, ha, mul_one]
  rw [← h1]
  exact hg

/-- An element of `L²₀(P)` as a `CandidateIF`. -/
noncomputable def toCand {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (g : ↥(L2ZeroMean P)) : CandidateIF P where
  raw := ((g : Lp ℝ 2 P) : Ω → ℝ)
  memLp2 := Lp.memLp _
  mean_zero := integral_coe_of_mem_L2ZeroMean P g

/-- The continuous linear map `g ↦ E[g | F 2] - E[g | F 1]`, `L²₀(P) → L²(P)`. -/
noncomputable def Phi {Ω : Type*} [m₀ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ) (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀) :
    ↥(L2ZeroMean P) →L[ℝ] Lp ℝ 2 P :=
  ((lpMeas ℝ ℝ (filtration c0 c1 c2 2) 2 P).subtypeL ∘L condExpL2 ℝ ℝ (hle 2)
      ∘L (L2ZeroMean P).subtypeL)
    - ((lpMeas ℝ ℝ (filtration c0 c1 c2 1) 2 P).subtypeL ∘L condExpL2 ℝ ℝ (hle 1)
      ∘L (L2ZeroMean P).subtypeL)

theorem Phi_coeFn {Ω : Type*} [m₀ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ) (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀)
    (g : ↥(L2ZeroMean P)) :
    ((Phi P c0 c1 c2 hle g : Lp ℝ 2 P) : Ω → ℝ)
      =ᵐ[P] (P[((g : Lp ℝ 2 P) : Ω → ℝ) | filtration c0 c1 c2 2])
        - (P[((g : Lp ℝ 2 P) : Ω → ℝ) | filtration c0 c1 c2 1]) := by
  have e2 := MemLp.condExpL2_ae_eq_condExp (E := ℝ) (𝕜 := ℝ) (hle 2) (Lp.memLp (g : Lp ℝ 2 P))
  have e1 := MemLp.condExpL2_ae_eq_condExp (E := ℝ) (𝕜 := ℝ) (hle 1) (Lp.memLp (g : Lp ℝ 2 P))
  rw [Lp.toLp_coeFn] at e1 e2
  have hsub : (Phi P c0 c1 c2 hle g : Lp ℝ 2 P)
      = ((condExpL2 ℝ ℝ (hle 2) (g : Lp ℝ 2 P) : lpMeas ℝ ℝ (filtration c0 c1 c2 2) 2 P) : Lp ℝ 2 P)
        - ((condExpL2 ℝ ℝ (hle 1) (g : Lp ℝ 2 P) : lpMeas ℝ ℝ (filtration c0 c1 c2 1) 2 P) : Lp ℝ 2 P) := rfl
  rw [hsub]
  filter_upwards [Lp.coeFn_sub
      ((condExpL2 ℝ ℝ (hle 2) (g : Lp ℝ 2 P) : lpMeas ℝ ℝ (filtration c0 c1 c2 2) 2 P) : Lp ℝ 2 P)
      ((condExpL2 ℝ ℝ (hle 1) (g : Lp ℝ 2 P) : lpMeas ℝ ℝ (filtration c0 c1 c2 1) 2 P) : Lp ℝ 2 P),
      e1, e2] with ω h h1 h2
  rw [h]
  simp only [Pi.sub_apply, h1, h2]

theorem tangent_le_ker_Phi {Ω : Type*} [m₀ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ)
    (hmono : Monotone (filtration c0 c1 c2)) (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀) :
    tangent P c0 c1 c2 ≤ LinearMap.ker (Phi P c0 c1 c2 hle).toLinearMap := by
  unfold tangent
  rw [Submodule.span_le]
  rintro b ⟨j, hj, c, hc, rfl⟩
  have hj' : j = 0 ∨ j = 2 := by simpa [retainedIndices] using hj
  rw [SetLike.mem_coe, LinearMap.mem_ker]
  have hB : ((c.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] c.raw := c.coeFn_toL2ZeroMean
  have hc2 : P[((c.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) | filtration c0 c1 c2 2]
      =ᵐ[P] P[c.raw | filtration c0 c1 c2 2] := condExp_congr_ae hB
  have hc1 : P[((c.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) | filtration c0 c1 c2 1]
      =ᵐ[P] P[c.raw | filtration c0 c1 c2 1] := condExp_congr_ae hB
  have key : P[c.raw | filtration c0 c1 c2 2] =ᵐ[P] P[c.raw | filtration c0 c1 c2 1] := by
    rcases hj' with rfl | rfl
    · have hs1 : StronglyMeasurable[filtration c0 c1 c2 1] c.raw := hc.meas
      have hs2 : StronglyMeasurable[filtration c0 c1 c2 2] c.raw :=
        hs1.mono (hmono (by norm_num))
      rw [condExp_of_stronglyMeasurable (hle 2) hs2 hc.intg,
        condExp_of_stronglyMeasurable (hle 1) hs1 hc.intg]
    · have h0 : P[c.raw | filtration c0 c1 c2 2] =ᵐ[P] 0 := hc.centred
      have h1 : P[c.raw | filtration c0 c1 c2 1] =ᵐ[P] 0 := by
        have a1 : P[P[c.raw | filtration c0 c1 c2 2] | filtration c0 c1 c2 1]
            =ᵐ[P] P[c.raw | filtration c0 c1 c2 1] :=
          condExp_condExp_of_le (hmono (by norm_num)) (hle 2)
        have a2 : P[P[c.raw | filtration c0 c1 c2 2] | filtration c0 c1 c2 1]
            =ᵐ[P] P[(0 : Ω → ℝ) | filtration c0 c1 c2 1] := condExp_congr_ae h0
        have a3 : P[(0 : Ω → ℝ) | filtration c0 c1 c2 1] = 0 := condExp_zero
        rw [a3] at a2
        exact a1.symm.trans a2
      exact h0.trans h1.symm
  have hz : ((Phi P c0 c1 c2 hle c.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] 0 := by
    filter_upwards [Phi_coeFn P c0 c1 c2 hle c.toL2ZeroMean, hc2, hc1, key]
      with ω h h2 h1 hk
    rw [h]
    simp only [Pi.sub_apply, h2, h1, hk, sub_self, Pi.zero_apply]
  exact (Lp.eq_zero_iff_ae_eq_zero).2 hz

theorem ker_Phi_le_tangent {Ω : Type*} [m₀ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ)
    (hmono : Monotone (filtration c0 c1 c2)) (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀)
    (htop : filtration c0 c1 c2 3 = m₀) :
    LinearMap.ker (Phi P c0 c1 c2 hle).toLinearMap ≤ tangent P c0 c1 c2 := by
  intro g hg
  rw [LinearMap.mem_ker] at hg
  have hg' : (Phi P c0 c1 c2 hle g : Lp ℝ 2 P) = 0 := hg
  have hz : ((Phi P c0 c1 c2 hle g : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] 0 := by
    rw [hg']
    exact Lp.coeFn_zero _ _ _
  set G : Ω → ℝ := ((g : Lp ℝ 2 P) : Ω → ℝ) with hG
  have hGi : Integrable G P := (Lp.memLp (g : Lp ℝ 2 P)).integrable (by norm_num)
  have hcond : P[G | filtration c0 c1 c2 2] =ᵐ[P] P[G | filtration c0 c1 c2 1] := by
    filter_upwards [Phi_coeFn P c0 c1 c2 hle g, hz] with ω h h0
    rw [h] at h0
    simpa [sub_eq_zero] using h0
  have h3 : P[G | filtration c0 c1 c2 3] = G := by
    rw [htop]
    exact condExp_of_stronglyMeasurable le_rfl (Lp.stronglyMeasurable _) hGi
  have h0 : P[G | filtration c0 c1 c2 0] = fun _ => (0 : ℝ) := by
    rw [filtration_zero, condExp_bot]
    funext ω
    exact integral_coe_of_mem_L2ZeroMean P g
  let h : CandidateIF P := toCand P g
  have hmem := AutoEIF.RetainedBlockProjection.retainedCandidate_mem_span
    (P := P) (filtration c0 c1 c2) hmono hle retainedIndices h
  have heq : (AutoEIF.RetainedBlockProjection.retainedCandidate
      (filtration c0 c1 c2) hmono hle retainedIndices h).toL2ZeroMean = g := by
    apply Subtype.ext
    apply Lp.ext
    refine (CandidateIF.coeFn_toL2ZeroMean _).trans ?_
    filter_upwards [hcond] with ω hω
    have hraw : (AutoEIF.RetainedBlockProjection.retainedCandidate
        (filtration c0 c1 c2) hmono hle retainedIndices h).raw ω
        = ((P[G | filtration c0 c1 c2 1]) ω - (P[G | filtration c0 c1 c2 0]) ω)
          + ((P[G | filtration c0 c1 c2 3]) ω - (P[G | filtration c0 c1 c2 2]) ω) := by
      show (∑ j ∈ retainedIndices,
        ((P[G | filtration c0 c1 c2 (j + 1)]) - (P[G | filtration c0 c1 c2 j])) ω) = _
      rw [show retainedIndices = {0, 2} from rfl, Finset.sum_pair (by norm_num)]
      rfl
    have e1 : (P[G | filtration c0 c1 c2 3]) ω = G ω := by rw [h3]
    have e0 : (P[G | filtration c0 c1 c2 0]) ω = 0 := by rw [h0]
    show (AutoEIF.RetainedBlockProjection.retainedCandidate
        (filtration c0 c1 c2) hmono hle retainedIndices h).raw ω = G ω
    rw [hraw, e1, e0]
    linarith
  unfold tangent
  rw [← heq]
  exact hmem

theorem pathTangent_le_tangent_aux {Ω : Type*} [m₀ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ)
    (hmono : Monotone (filtration c0 c1 c2)) (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀)
    (htop : filtration c0 c1 c2 3 = m₀) :
    pathTangent P c0 c1 c2 ≤ tangent P c0 c1 c2 := by
  have hK : IsClosed (LinearMap.ker (Phi P c0 c1 c2 hle).toLinearMap : Set ↥(L2ZeroMean P)) :=
    (Phi P c0 c1 c2 hle).isClosed_ker
  unfold pathTangent
  exact (Submodule.topologicalClosure_minimal _
    ((span_boundedModelScores_le_tangent P c0 c1 c2 hle).trans
      (tangent_le_ker_Phi P c0 c1 c2 hmono hle)) hK).trans
    (ker_Phi_le_tangent P c0 c1 c2 hmono hle htop)

/-- (T-B2) The declared tangent space is closed. -/
theorem pathTangent_le_tangent :
    AutoEIF.Generated.PathTangentLeTangent_Statement.{u} := by
  unfold AutoEIF.Generated.PathTangentLeTangent_Statement
  intro Ω m₀ P instP c0 c1 c2 hh hk0 hMeas hmono hle htop
  exact pathTangent_le_tangent_aux P c0 c1 c2 hmono hle htop

end AutoEIF.LLM
