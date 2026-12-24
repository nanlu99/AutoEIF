/-
Bounded fixed-weight conditional-square target on the SAME observation space.

Dependency: AutoEIF.CondExpPath (`lean/proofs/CondExpPath.lean`), compiled
into the same module directory before this file.

For Qw = P.withDensity (ofReal ∘ w), Qw is frozen while P_t varies inside
the conditional expectation. Bounded, nonnegative, m-measurable w is an
explicit sufficient assumption; absolute continuity alone would not imply
the L² bound proved here. Qw need not be a probability measure.

The representer is 2*w*A*(g-A), A = E_P[g|m]. There is no outer-law score
term and no subtraction of the target. This covers bounded affine paths,
not every QMD path, and does not identify a coordinate-domain Q_X target.
Source-target/candidate binding and independent kernel audit are separate
obligations; this library module does not change any verification verdict.
-/
import AutoEIF.CondExpPath
import AutoEIF.PsiDeriv

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.CondExpFixedWeight

open AutoEIF.CondExpPath

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- The outer measure is fixed at the baseline P and weight w. -/
noncomputable def fixedWeightMeasure (P : Measure[m₀] Ω) (w : Ω → ℝ) :
    Measure[m₀] Ω :=
  P.withDensity (fun ω => ENNReal.ofReal (w ω))

/-- The residual representer for the fixed outer measure. -/
noncomputable def fixedWeightGradient (P : Measure[m₀] Ω)
    (m : MeasurableSpace Ω) (w g : Ω → ℝ) : Ω → ℝ :=
  fun ω => 2 * w ω * (P[g | m] ω) * (g ω - P[g | m] ω)

theorem fixedWeightMeasure_finite (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    {w : Ω → ℝ} {L : ℝ} (hwb : ∀ ω, |w ω| ≤ L) :
    IsFiniteMeasure (fixedWeightMeasure P w) := by
  apply isFiniteMeasure_withDensity
  have hb : ∀ ω, ENNReal.ofReal (w ω) ≤ ENNReal.ofReal L := by
    intro ω
    exact ENNReal.ofReal_le_ofReal ((le_abs_self _).trans (hwb ω))
  have hi : ∫⁻ ω, ENNReal.ofReal (w ω) ∂P ≤ ENNReal.ofReal L := by
    calc
      _ ≤ ∫⁻ _ : Ω, ENNReal.ofReal L ∂P := lintegral_mono hb
      _ = _ := by simp
  exact ne_top_of_le_ne_top (by simp) hi

theorem integral_fixedWeightMeasure (P : Measure[m₀] Ω) {w : Ω → ℝ}
    (hw : Measurable[m₀] w) (hwn : ∀ ω, 0 ≤ w ω) (f : Ω → ℝ) :
    (∫ ω, f ω ∂(fixedWeightMeasure P w)) = ∫ ω, w ω * f ω ∂P := by
  rw [fixedWeightMeasure, integral_withDensity_eq_integral_toReal_smul
    hw.ennreal_ofReal (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top) f]
  apply integral_congr_ae
  exact Filter.Eventually.of_forall fun ω => by
    change (ENNReal.ofReal (w ω)).toReal • f ω = w ω * f ω
    rw [smul_eq_mul, ENNReal.toReal_ofReal (hwn ω)]

/-- L² and centering follow from boundedness and conditional residual
orthogonality, without assuming any candidate-correctness equation. -/
theorem fixedWeightGradient_memLp_zero {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {w g : Ω → ℝ}
    {L K : ℝ} (hL : 0 ≤ L) (hK : 0 ≤ K)
    (hw : StronglyMeasurable[m] w) (hwb : ∀ ω, |w ω| ≤ L)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    MemLp (fixedWeightGradient P m w g) 2 P ∧
      (∫ ω, fixedWeightGradient P m w g ω ∂P) = 0 := by
  let A := P[g | m]
  have hA : StronglyMeasurable[m₀] A := stronglyMeasurable_condExp.mono hm
  have hAb : ∀ᵐ ω ∂P, |A ω| ≤ K := condExp_abs_le hK hgb
  have hg2 : MemLp g 2 P := MemLp.of_bound hg.aestronglyMeasurable K
    (by simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hgb)
  have hA2 : MemLp A 2 P := MemLp.of_bound hA.aestronglyMeasurable K
    (by simpa only [Real.norm_eq_abs] using hAb)
  have hφm : StronglyMeasurable[m₀] (fixedWeightGradient P m w g) :=
    ((stronglyMeasurable_const.mul (hw.mono hm)).mul hA).mul (hg.sub hA)
  have hφ2 : MemLp (fixedWeightGradient P m w g) 2 P := by
    apply MemLp.of_bound hφm.aestronglyMeasurable (2 * L * K * (K + K))
    filter_upwards [hAb] with ω ha
    change |2 * w ω * A ω * (g ω - A ω)| ≤ _
    have hr : |g ω - A ω| ≤ K + K := by
      calc
        _ ≤ |g ω| + |A ω| := by simpa using abs_sub_le (g ω) 0 (A ω)
        _ ≤ K + K := add_le_add (hgb ω) ha
    calc
      _ = 2 * |w ω| * |A ω| * |g ω - A ω| := by
        simp only [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
      _ ≤ 2 * L * K * (K + K) := by
        gcongr
        exact hwb ω
  refine ⟨hφ2, ?_⟩
  exact residual_orthogonal hm (hg2.integrable (by norm_num))
    ((stronglyMeasurable_const.mul hw).mul stronglyMeasurable_condExp)
    ((hg2.sub hA2).integrable (by norm_num)) (hφ2.integrable (by norm_num))

/-- Complete derivative of the original scalar target with frozen Qw.
Mean zero is unnecessary for calculus; it is used for path legality below. -/
theorem hasDerivAt_condExp_square_fixed_weight {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {w g s : Ω → ℝ}
    {L K M : ℝ} (hL : 0 ≤ L) (hK : 0 ≤ K) (hM : 0 < M)
    (hw : StronglyMeasurable[m] w) (hwn : ∀ ω, 0 ≤ w ω)
    (hwb : ∀ ω, |w ω| ≤ L)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2
      ∂(fixedWeightMeasure P w))
      (∫ ω, fixedWeightGradient P m w g ω * s ω ∂P) 0 := by
  let A := P[g | m]
  let H := fun ω => 2 * w ω * A ω
  have hA : StronglyMeasurable[m₀] A := stronglyMeasurable_condExp.mono hm
  have hH : StronglyMeasurable[m] H :=
    (stronglyMeasurable_const.mul hw).mul stronglyMeasurable_condExp
  have hg2 : MemLp g 2 P := MemLp.of_bound hg.aestronglyMeasurable K
    (by simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hgb)
  have hs2 : MemLp s 2 P := MemLp.of_bound hs.stronglyMeasurable.aestronglyMeasurable M
    (by simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb)
  have hA2 : MemLp A 2 P := MemLp.of_bound hA.aestronglyMeasurable K
    (by simpa only [Real.norm_eq_abs] using (condExp_abs_le hK hgb (P := P) (m := m)))
  have hφ2 := (fixedWeightGradient_memLp_zero hm P hL hK hw hwb hg hgb).1
  have hprod : Integrable (fun ω => H ω * ((g ω - A ω) * s ω)) P := by
    exact (hφ2.integrable_mul hs2).congr (Filter.Eventually.of_forall fun ω => by
      dsimp [fixedWeightGradient, H, A]; ring)
  have hp := condExp_mul_of_stronglyMeasurable_left hH hprod
    ((hg2.sub hA2).integrable_mul hs2)
  have hr := condExp_residual_score hm (hg2.integrable_mul hs2)
    (hs2.integrable (by norm_num)) (hA2.integrable_mul hs2)
  have hrate : (∫ ω, w ω * (2 * A ω *
      ((P[fun x => g x * s x | m] ω) - A ω * (P[s | m] ω))) ∂P) =
      ∫ ω, fixedWeightGradient P m w g ω * s ω ∂P := by
    calc
      _ = ∫ ω, (P[fun x => H x * ((g x - A x) * s x) | m]) ω ∂P := by
        apply integral_congr_ae
        filter_upwards [hp, hr] with ω hpull hres
        change (P[fun x => H x * ((g x - A x) * s x) | m]) ω =
          H ω * (P[fun x => (g x - A x) * s x | m]) ω at hpull
        change (P[fun x => (g x - A x) * s x | m]) ω =
          (P[fun x => g x * s x | m] ω) - A ω * (P[s | m] ω) at hres
        rw [hpull, hres]
        dsimp [H]
        ring
      _ = ∫ ω, H ω * ((g ω - A ω) * s ω) ∂P := integral_condExp hm
      _ = _ := integral_congr_ae (Filter.Eventually.of_forall fun ω => by
        dsimp [fixedWeightGradient, H, A]; ring)
  letI := fixedWeightMeasure_finite P hwb
  have hd := hasDerivAt_condExp_square_fixed hm P (fixedWeightMeasure P w)
    (withDensity_absolutelyContinuous P _) hK hM hs hsb hg hgb
  have he : (∫ ω, 2 * A ω * ((P[fun x => g x * s x | m] ω) -
      A ω * (P[s | m] ω)) ∂(fixedWeightMeasure P w)) =
      ∫ ω, fixedWeightGradient P m w g ω * s ω ∂P := by
    rw [integral_fixedWeightMeasure P (hw.mono hm).measurable hwn]
    exact hrate
  exact he ▸ hd

/-- With a mean-zero score the named affine measures are probabilities
throughout the same explicit open interval used by the derivative proof. -/
theorem fixed_weight_probability_path (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hmean : ∫ ω, s ω ∂P = 0) {t : ℝ} (ht : |t| < 1 / M) :
    IsProbabilityMeasure (affinePath P s t) := by
  exact AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hs
    (integrable_of_bounded hs.stronglyMeasurable.aestronglyMeasurable
      (Filter.Eventually.of_forall hsb)) hmean hM hsb ht

/-- L² score pairing version of the same scalar derivative. The score's
representative is bound explicitly, and the gradient's L² proof is derived. -/
theorem hasDerivAt_condExp_square_fixed_weight_inner
    {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {w g s : Ω → ℝ}
    {L K M : ℝ} (hL : 0 ≤ L) (hK : 0 ≤ K) (hM : 0 < M)
    (hw : StronglyMeasurable[m] w) (hwn : ∀ ω, 0 ≤ w ω)
    (hwb : ∀ ω, |w ω| ≤ L)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K)
    (y : Lp ℝ 2 P) (hy : (y : Ω → ℝ) =ᵐ[P] s) :
    HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2
      ∂(fixedWeightMeasure P w))
      (inner ℝ ((fixedWeightGradient_memLp_zero hm P hL hK hw hwb hg hgb).1.toLp
        (fixedWeightGradient P m w g)) y) 0 := by
  have hi := @AutoEIF.PsiDeriv.inner_toLp_eq_integral Ω m₀ P inferInstance
    (fixedWeightGradient P m w g)
    (fixedWeightGradient_memLp_zero hm P hL hK hw hwb hg hgb).1 y s hy
  rw [hi]
  exact hasDerivAt_condExp_square_fixed_weight hm P hL hK hM hw hwn hwb hs hsb hg hgb

#print axioms fixedWeightMeasure_finite
#print axioms integral_fixedWeightMeasure
#print axioms fixedWeightGradient_memLp_zero
#print axioms hasDerivAt_condExp_square_fixed_weight
#print axioms fixed_weight_probability_path
#print axioms hasDerivAt_condExp_square_fixed_weight_inner

end AutoEIF.CondExpFixedWeight
