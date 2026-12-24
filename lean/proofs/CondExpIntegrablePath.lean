import AutoEIF.CondExpPath

/-!
# Conditional Bayes along a bounded-score affine path for an L1 outcome

This companion preserves `CondExpPath` and replaces its bounded-outcome
integrability argument by an L1 envelope. The equality is for each fixed local
path parameter, almost everywhere under that parameter's measure. It neither
asserts a common null set nor a derivative of a selected-arm functional.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.CondExpIntegrablePath

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Conditional Bayes on an affine path, requiring only an integrable outcome.
The score bound gives a strictly positive uniform denominator at the fixed
local parameter; no boundedness assumption on `g` is used. -/
theorem condExp_affinePath_of_integrable {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s)
    (hsb : ∀ ω, |s ω| ≤ M) (hg : Integrable g P)
    {t : ℝ} (ht : |t| < 1 / M) :
    (affinePath P s t)[g | m] =ᵐ[affinePath P s t]
      fun ω => ((P[g | m]) ω + t * (P[fun ω => g ω * s ω | m]) ω)
        / (1 + t * (P[s | m]) ω) := by
  haveI hfin : IsFiniteMeasure (affinePath P s t) :=
    isFiniteMeasure_affinePath P s hsb t
  have hpos : ∀ ω, (0 : ℝ) < 1 + t * s ω := affine_density_pos hM hsb ht
  have hlow : 0 < 1 - |t| * M := by
    have := abs_t_mul_M_lt_one hM ht
    linarith
  have hsi : Integrable s P :=
    integrable_of_bounded hs.stronglyMeasurable.aestronglyMeasurable
      (Filter.Eventually.of_forall hsb)
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb
  have hgsi : Integrable (fun ω => g ω * s ω) P :=
    hg.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  set A := P[g | m] with hAdef
  set B := P[fun ω => g ω * s ω | m] with hBdef
  set C := P[s | m] with hCdef
  set cand : Ω → ℝ := fun ω => (A ω + t * B ω) / (1 + t * C ω) with hcanddef
  have hcm : StronglyMeasurable[m] cand :=
    ((stronglyMeasurable_condExp (m := m) (f := g)).add
        (stronglyMeasurable_const.mul stronglyMeasurable_condExp)).div
      (stronglyMeasurable_const.add
        (stronglyMeasurable_const.mul stronglyMeasurable_condExp))
  have hCb : ∀ᵐ ω ∂P, |C ω| ≤ M := condExp_abs_le hM.le hsb
  have hdenlb : ∀ᵐ ω ∂P, 1 - |t| * M ≤ 1 + t * C ω := by
    filter_upwards [hCb] with ω hc
    have h2 : |t * C ω| ≤ |t| * M := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left hc (abs_nonneg t)
    have := (abs_le.1 h2).1
    linarith
  have hdenpos : ∀ᵐ ω ∂P, 0 < 1 + t * C ω := by
    filter_upwards [hdenlb] with ω h
    linarith
  -- Unlike a constant bound, this envelope allows unbounded integrable `g`.
  set H : Ω → ℝ := fun ω => (|A ω| + |t| * |B ω|) / (1 - |t| * M) with hHdef
  have hAi : Integrable A P := integrable_condExp
  have hBi : Integrable B P := integrable_condExp
  have hHi : Integrable H P :=
    (hAi.abs.add (hBi.abs.const_mul |t|)).div_const (1 - |t| * M)
  have hcandb : ∀ᵐ ω ∂P, |cand ω| ≤ H ω := by
    filter_upwards [hdenlb, hdenpos] with ω hdl hd
    have hH0 : 0 ≤ H ω := by
      dsimp only [H]
      exact div_nonneg (by positivity) hlow.le
    have hN : |A ω + t * B ω| ≤ |A ω| + |t| * |B ω| := by
      simpa only [abs_mul] using abs_add_le (A ω) (t * B ω)
    have hHD : H ω * (1 - |t| * M) = |A ω| + |t| * |B ω| := by
      dsimp only [H]
      field_simp
    have heq : |cand ω| * (1 + t * C ω) = |A ω + t * B ω| := by
      rw [hcanddef]
      simp only
      rw [abs_div, abs_of_pos hd]
      field_simp
    have hkey : |cand ω| * (1 + t * C ω) ≤ H ω * (1 + t * C ω) := by
      rw [heq]
      nlinarith [hN, hdl, hH0, hHD]
    exact le_of_mul_le_mul_right hkey hd
  have hcandP : Integrable cand P := by
    refine hHi.mono' (hcm.mono hm).aestronglyMeasurable ?_
    simpa only [Real.norm_eq_abs] using hcandb
  have hdensm : Measurable[m₀] (fun ω => 1 + t * s ω) :=
    measurable_const.add (measurable_const.mul hs)
  have hdensb : ∀ᵐ ω ∂P, ‖1 + t * s ω‖ ≤ 1 + |t| * M := by
    filter_upwards [] with ω
    rw [Real.norm_eq_abs]
    calc |1 + t * s ω| ≤ |(1 : ℝ)| + |t * s ω| := abs_add_le _ _
      _ ≤ 1 + |t| * M := by
        rw [abs_one, abs_mul]
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg t))
  have hprodP : Integrable (fun ω => (1 + t * s ω) * cand ω) P :=
    hcandP.bdd_mul hdensm.stronglyMeasurable.aestronglyMeasurable hdensb
  have hgprodP : Integrable (fun ω => (1 + t * s ω) * g ω) P :=
    hg.bdd_mul hdensm.stronglyMeasurable.aestronglyMeasurable hdensb
  have htransfer : ∀ f : Ω → ℝ,
      Integrable (fun ω => (1 + t * s ω) * f ω) P →
        Integrable f (affinePath P s t) := by
    intro f hf
    change Integrable f (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω)))
    refine (integrable_withDensity_iff_integrable_smul'
      hdensm.ennreal_ofReal
      (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)).2 ?_
    refine hf.congr ?_
    filter_upwards [] with ω
    simp only [smul_eq_mul, ENNReal.toReal_ofReal (hpos ω).le]
  have hcandμ' : Integrable cand (affinePath P s t) := htransfer cand hprodP
  have hgμ' : Integrable g (affinePath P s t) := htransfer g hgprodP
  have hdensP : Integrable (fun ω => 1 + t * s ω) P :=
    (integrable_const 1).add (hsi.const_mul t)
  refine (ae_eq_condExp_of_forall_setIntegral_eq hm hgμ'
    (fun E _ _ => hcandμ'.integrableOn) ?_ hcm.aestronglyMeasurable).symm
  intro E hE _
  have hE₀ : MeasurableSet[m₀] E := hm E hE
  rw [setIntegral_affinePath P s t hs (fun ω => (hpos ω).le) hE₀,
      setIntegral_affinePath P s t hs (fun ω => (hpos ω).le) hE₀]
  have hR : ∫ ω in E, (1 + t * s ω) * g ω ∂P
      = ∫ ω in E, A ω ∂P + t * ∫ ω in E, B ω ∂P := by
    rw [hAdef, hBdef, setIntegral_condExp hm hg hE, setIntegral_condExp hm hgsi hE]
    rw [setIntegral_congr_ae hE₀ (Filter.Eventually.of_forall
      (fun ω _ => by ring :
        ∀ ω, ω ∈ E → (1 + t * s ω) * g ω = g ω + t * (g ω * s ω)))]
    rw [integral_add hg.integrableOn (hgsi.const_mul t).integrableOn,
        integral_const_mul]
  have hpull : P[fun ω => (1 + t * s ω) * cand ω | m]
      =ᵐ[P] (P[fun ω => 1 + t * s ω | m]) * cand :=
    condExp_mul_of_stronglyMeasurable_right hcm hprodP hdensP
  have hclear : ∀ᵐ ω ∂P, (1 + t * C ω) * cand ω = A ω + t * B ω := by
    filter_upwards [hdenpos] with ω hd
    rw [hcanddef]
    field_simp
  have hL : ∫ ω in E, (1 + t * s ω) * cand ω ∂P
      = ∫ ω in E, A ω ∂P + t * ∫ ω in E, B ω ∂P := by
    rw [← setIntegral_condExp hm hprodP hE]
    have hcongr : ∀ᵐ ω ∂P, (P[fun ω => (1 + t * s ω) * cand ω | m]) ω
        = A ω + t * B ω := by
      filter_upwards [hpull, condExp_one_add_smul hm hsi t, hclear] with ω e1 e2 e3
      rw [e1]
      simp only [Pi.mul_apply]
      rw [e2]
      exact e3
    rw [setIntegral_congr_ae hE₀ (by filter_upwards [hcongr] with ω h using
      fun _ => h)]
    have hAint : IntegrableOn A E P := integrable_condExp.integrableOn
    have hBint : IntegrableOn (fun ω => t * B ω) E P :=
      (integrable_condExp.const_mul t).integrableOn
    rw [integral_add hAint hBint, integral_const_mul]
  rw [hL, hR]

end AutoEIF.CondExpIntegrablePath
