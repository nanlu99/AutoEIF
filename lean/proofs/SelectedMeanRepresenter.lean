import AutoEIF.CondExpPath

/-!
# L1 centering and score representation for the selected-mean source

The source's conditional moments determine the mathematical representer. This
file proves its mean and score identity; it does not replace a compiled IR,
assert its equality to this representer, or infer L2 regularity from L1.
Only `I * g` is required to be integrable. In particular `A / D^2` is treated
as an integrable, potentially unbounded, conditional-measurable multiplier.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.SelectedMeanRepresenter

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

private theorem integrable_div_of_overlap {P : Measure[m₀] Ω} {f D : Ω → ℝ}
    (hf : Integrable f P) (hDm : AEStronglyMeasurable[m₀] D P)
    {ε : ℝ} (hε : 0 < ε) (hD : ∀ᵐ ω ∂P, ε ≤ D ω) :
    Integrable (fun ω => f ω / D ω) P := by
  have hwm : AEStronglyMeasurable[m₀] (fun ω => (1 : ℝ) / D ω) P :=
    aestronglyMeasurable_const.div₀ hDm
  have hwb : ∀ᵐ ω ∂P, ‖(1 : ℝ) / D ω‖ ≤ 1 / ε := by
    filter_upwards [hD] with ω hd
    have hdpos : 0 < D ω := lt_of_lt_of_le hε hd
    rw [Real.norm_eq_abs, abs_div, abs_one, abs_of_pos hdpos]
    gcongr
  have hi := hf.mul_bdd hwm hwb
  simpa only [one_div, div_eq_mul_inv, one_mul] using hi

private theorem selected_terms_integrable {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (I g : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {ε : ℝ} (hε : 0 < ε) (hD : ∀ᵐ ω ∂P, ε ≤ (P[I | m]) ω) :
    let A := P[fun ω => I ω * g ω | m]
    let D := P[I | m]
    Integrable (fun ω => I ω * g ω / D ω) P ∧
      Integrable (fun ω => I ω * A ω / (D ω)^2) P ∧
      Integrable (fun ω => A ω / D ω) P := by
  dsimp only
  let A := P[fun ω => I ω * g ω | m]
  let D := P[I | m]
  have hDm : AEStronglyMeasurable[m₀] D P :=
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
  have hAi : Integrable A P := integrable_condExp
  have hU : Integrable (fun ω => I ω * g ω / D ω) P :=
    integrable_div_of_overlap hIg hDm hε hD
  have hT : Integrable (fun ω => A ω / D ω) P :=
    integrable_div_of_overlap hAi hDm hε hD
  have hk : Integrable (fun ω => A ω / (D ω)^2) P := by
    refine (integrable_div_of_overlap hT hDm hε hD).congr ?_
    exact Filter.Eventually.of_forall fun ω => by ring
  have hInorm : ∀ᵐ ω ∂P, ‖I ω‖ ≤ 1 :=
    Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hIb ω).1]
      exact (hIb ω).2
  have hW : Integrable (fun ω => I ω * A ω / (D ω)^2) P := by
    refine (hk.bdd_mul hI.stronglyMeasurable.aestronglyMeasurable hInorm).congr ?_
    exact Filter.Eventually.of_forall fun ω => by ring
  exact ⟨hU, hW, hT⟩

/-- Pull-out plus the tower identity, with product integrability established
by callers rather than an unwarranted boundedness assumption on the weight. -/
private theorem weighted_condExp_integral {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (k f : Ω → ℝ)
    (hk : StronglyMeasurable[m] k) (hf : Integrable f P)
    (hkf : Integrable (fun ω => k ω * f ω) P) :
    Integrable (fun ω => k ω * (P[f | m]) ω) P ∧
      (∫ ω, k ω * (P[f | m]) ω ∂P) = ∫ ω, k ω * f ω ∂P := by
  have hp := condExp_mul_of_stronglyMeasurable_left hk hkf hf
  refine ⟨integrable_condExp.congr hp, ?_⟩
  calc
    _ = ∫ ω, (P[fun x => k x * f x | m]) ω ∂P := integral_congr_ae hp.symm
    _ = _ := integral_condExp hm

/-- The complete source rate is the score action of its uncentered
representer. This identity does not require a mean-zero score or L2. -/
theorem selectedMean_rate_eq_score {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (I g s : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hD : ∀ᵐ ω ∂P, ε ≤ (P[I | m]) ω)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M) :
    let A := P[fun ω => I ω * g ω | m]
    let B := P[fun ω => I ω * g ω * s ω | m]
    let D := P[I | m]
    let C := P[fun ω => I ω * s ω | m]
    let r := fun ω => I ω * g ω / D ω - I ω * A ω / (D ω)^2 + A ω / D ω
    (∫ ω, s ω * A ω / D ω + B ω / D ω - A ω * C ω / (D ω)^2 ∂P)
      = ∫ ω, r ω * s ω ∂P := by
  dsimp only
  let A := P[fun ω => I ω * g ω | m]
  let B := P[fun ω => I ω * g ω * s ω | m]
  let D := P[I | m]
  let C := P[fun ω => I ω * s ω | m]
  let U := fun ω => I ω * g ω / D ω
  let W := fun ω => I ω * A ω / (D ω)^2
  let T := fun ω => A ω / D ω
  rcases selected_terms_integrable hm P I g hI hIb hIg hε hD with ⟨hU, hW, hT⟩
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb
  have hUs : Integrable (fun ω => U ω * s ω) P :=
    hU.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hWs : Integrable (fun ω => W ω * s ω) P :=
    hW.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hTs : Integrable (fun ω => T ω * s ω) P :=
    hT.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hIi : Integrable I P := by
    apply integrable_of_bounded (μ := P) hI.stronglyMeasurable.aestronglyMeasurable
      (K := 1)
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_of_nonneg (hIb ω).1]
      exact (hIb ω).2
  have hIgs : Integrable (fun ω => I ω * g ω * s ω) P :=
    hIg.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hIs : Integrable (fun ω => I ω * s ω) P :=
    hIi.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hAm : StronglyMeasurable[m] A := stronglyMeasurable_condExp
  have hDm : StronglyMeasurable[m] D := stronglyMeasurable_condExp
  have hk1 : StronglyMeasurable[m] (fun ω => (1 : ℝ) / D ω) :=
    stronglyMeasurable_const.div hDm
  have hk2 : StronglyMeasurable[m] (fun ω => A ω / (D ω)^2) := hAm.div (hDm.pow 2)
  have hk1f : Integrable (fun ω => (1 / D ω) * (I ω * g ω * s ω)) P := by
    refine hUs.congr ?_
    exact Filter.Eventually.of_forall fun ω => by dsimp [U]; ring
  have hk2f : Integrable (fun ω => (A ω / (D ω)^2) * (I ω * s ω)) P := by
    refine hWs.congr ?_
    exact Filter.Eventually.of_forall fun ω => by dsimp [W]; ring
  rcases weighted_condExp_integral hm P (fun ω => 1 / D ω)
    (fun ω => I ω * g ω * s ω) hk1 hIgs hk1f with ⟨hBint, hBeq⟩
  rcases weighted_condExp_integral hm P (fun ω => A ω / (D ω)^2)
    (fun ω => I ω * s ω) hk2 hIs hk2f with ⟨hCint, hCeq⟩
  have hBeq' : (∫ ω, (1 / D ω) * B ω ∂P) = ∫ ω, U ω * s ω ∂P := by
    calc
      _ = ∫ ω, (1 / D ω) * (I ω * g ω * s ω) ∂P := hBeq
      _ = _ := integral_congr_ae (Filter.Eventually.of_forall fun ω => by dsimp [U]; ring)
  have hCeq' : (∫ ω, (A ω / (D ω)^2) * C ω ∂P) = ∫ ω, W ω * s ω ∂P := by
    calc
      _ = ∫ ω, (A ω / (D ω)^2) * (I ω * s ω) ∂P := hCeq
      _ = _ := integral_congr_ae (Filter.Eventually.of_forall fun ω => by dsimp [W]; ring)
  change (∫ ω, s ω * A ω / D ω + B ω / D ω - A ω * C ω / (D ω)^2 ∂P) =
    ∫ ω, (U ω - W ω + T ω) * s ω ∂P
  calc
    _ = ∫ ω, (T ω * s ω + (1 / D ω) * B ω) - (A ω / (D ω)^2) * C ω ∂P :=
      integral_congr_ae (Filter.Eventually.of_forall fun ω => by dsimp [T]; ring)
    _ = (∫ ω, T ω * s ω ∂P) + (∫ ω, (1 / D ω) * B ω ∂P) -
        (∫ ω, (A ω / (D ω)^2) * C ω ∂P) := by
      have hsum : Integrable (fun ω => T ω * s ω + (1 / D ω) * B ω) P := by
        simpa only [Pi.add_apply] using hTs.add hBint
      rw [integral_sub hsum hCint, integral_add hTs hBint]
    _ = (∫ ω, U ω * s ω ∂P) - (∫ ω, W ω * s ω ∂P) +
        (∫ ω, T ω * s ω ∂P) := by rw [hBeq', hCeq']; ring
    _ = ∫ ω, (U ω * s ω - W ω * s ω) + T ω * s ω ∂P := by
      have hdiff : Integrable (fun ω => U ω * s ω - W ω * s ω) P := by
        simpa only [Pi.sub_apply] using hUs.sub hWs
      rw [integral_add hdiff hTs, integral_sub hUs hWs]
    _ = _ := integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)

/-- The source-derived uncentered representer is L1 and its mean is the
source value. The constant-score specialization proves centering rather than
assuming it; no score mean-zero premise is present in the score identity. -/
theorem selectedMean_representer_integrable_mean {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (I g : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {ε : ℝ} (hε : 0 < ε) (hD : ∀ᵐ ω ∂P, ε ≤ (P[I | m]) ω) :
    let A := P[fun ω => I ω * g ω | m]
    let D := P[I | m]
    let r := fun ω => I ω * g ω / D ω - I ω * A ω / (D ω)^2 + A ω / D ω
    Integrable r P ∧ (∫ ω, r ω ∂P) = ∫ ω, A ω / D ω ∂P := by
  dsimp only
  let A := P[fun ω => I ω * g ω | m]
  let D := P[I | m]
  let r := fun ω => I ω * g ω / D ω - I ω * A ω / (D ω)^2 + A ω / D ω
  rcases selected_terms_integrable hm P I g hI hIb hIg hε hD with ⟨hU, hW, hT⟩
  have hr : Integrable r P := (hU.sub hW).add hT
  refine ⟨hr, ?_⟩
  have he := selectedMean_rate_eq_score hm P I g (fun _ => 1) hI hIb hIg
    hε (show (0 : ℝ) < 1 by norm_num) hD measurable_const (fun _ => by norm_num)
  have he' : (∫ ω, A ω / D ω + A ω / D ω - A ω * D ω / (D ω)^2 ∂P) =
      ∫ ω, r ω ∂P := by
    simpa only [mul_one, one_mul] using he
  calc
    (∫ ω, r ω ∂P) = ∫ ω, A ω / D ω + A ω / D ω - A ω * D ω / (D ω)^2 ∂P := he'.symm
    _ = ∫ ω, A ω / D ω ∂P := by
      apply integral_congr_ae
      filter_upwards [hD] with ω hd
      have hd0 : D ω ≠ 0 := ne_of_gt (lt_of_lt_of_le hε hd)
      field_simp [hd0] <;> ring

end AutoEIF.SelectedMeanRepresenter
