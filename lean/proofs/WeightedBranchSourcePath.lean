import AutoEIF.PositiveWeightedMeanSource
import AutoEIF.WeightedConditionalSource

/-!
# Moving-law branch sources along bounded affine paths

The selection I and positive tilt delta are fixed observations/parameters.
I is measurable and POINTWISE binary, so its tilted weight has pointwise
positive lower and finite upper bounds. No pointwise claim is inferred from
an almost-everywhere premise.

The propensity and both arm versions are functions of the argument measure.
Near zero they obey legitimate nested conditional regression equations under
that same measure. No smoothness of these versions, common moving-law null
set, assumed source equality or assumed final derivative is used.

The proof first establishes eventual equality of the two SCALAR sources.
It then reuses the positive-weight conditional-ratio derivative.
This is not an original-DSL denotation/pullback binding, a retained derivative
binding, a candidate or efficiency certificate, or an all-QMD result.
-/

open MeasureTheory
open scoped ENNReal Topology
open AutoEIF.CondExpPath

namespace AutoEIF.WeightedBranchSourcePath

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- An integrable fixed kernel stays integrable under a locally nonnegative
bounded affine density. This is the L1 Bayes proof's transfer step,
exposed here so the two arm-integrability obligations are derived, not assumed
under every moving law. -/
theorem integrable_affinePath_of_integrable
    (P : Measure[m₀] Ω) (s f : Ω → ℝ) (t : ℝ) {M : ℝ}
    (hs : Measurable[m₀] s) (hsb : ∀ x, |s x| ≤ M)
    (hpos : ∀ x, 0 ≤ 1 + t * s x) (hf : Integrable f P) :
    Integrable f (affinePath P s t) := by
  have hdensm : Measurable[m₀] (fun x => 1 + t * s x) :=
    measurable_const.add (measurable_const.mul hs)
  have hdensb : ∀ᵐ x ∂P, ‖1 + t * s x‖ ≤ 1 + |t| * M := by
    filter_upwards [] with x
    rw [Real.norm_eq_abs]
    calc
      |1 + t * s x| ≤ |(1 : ℝ)| + |t * s x| := abs_add_le _ _
      _ ≤ 1 + |t| * M := by
        rw [abs_one, abs_mul]
        exact add_le_add le_rfl
          (mul_le_mul_of_nonneg_left (hsb x) (abs_nonneg t))
  have hprod : Integrable (fun x => (1 + t * s x) * f x) P :=
    hf.bdd_mul hdensm.stronglyMeasurable.aestronglyMeasurable hdensb
  change Integrable f (P.withDensity (fun x => ENNReal.ofReal (1 + t * s x)))
  refine (integrable_withDensity_iff_integrable_smul'
    hdensm.ennreal_ofReal
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)).2 ?_
  refine hprod.congr ?_
  filter_upwards [] with x
  simp only [smul_eq_mul, ENNReal.toReal_ofReal (hpos x)]

/-- Derivative of the SAME version-based branch source, with propensity,
both regressions and the outer measure evaluated under the current law.
The rate is expressed in the generic weighted source's baseline moments.
The version premises are local conditional equations, not a derivative or
source-equality premise. -/
theorem hasDerivAt_branchSource_affine
    {m n : MeasurableSpace Ω} (hmn : m ≤ n) (hn : n ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (I g s : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hI : Measurable[m₀] I) (hIbinary : ∀ x, I x = 0 ∨ I x = 1)
    (hIg : Integrable (fun x => I x * g x) P)
    (hJg : Integrable (fun x => (1 - I x) * g x) P)
    {M : ℝ} (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ x, |s x| ≤ M)
    (hsmean : ∫ x, s x ∂P = 0)
    (p u₁ u₀ : Measure[m₀] Ω → Ω → ℝ)
    (hversions : ∀ᶠ t : ℝ in 𝓝 0,
      let Q := affinePath P s t
      StronglyMeasurable[m] (u₁ Q) ∧
      StronglyMeasurable[m] (u₀ Q) ∧
      (Q[I | m] =ᵐ[Q] p Q) ∧
      (Q[fun x => I x * g x | n] =ᵐ[Q] fun x => I x * u₁ Q x) ∧
      (Q[fun x => (1 - I x) * g x | n] =ᵐ[Q]
        fun x => (1 - I x) * u₀ Q x)) :
    let w := fun x => δ * I x + (1 - I x)
    let N := P[fun x => w x * g x | m]
    let B := P[fun x => w x * g x * s x | m]
    let D := P[w | m]
    let C := P[fun x => w x * s x | m]
    HasDerivAt
      (fun t : ℝ =>
        let Q := affinePath P s t
        ∫ x, u₁ Q x * (δ * p Q x / (δ * p Q x + (1 - p Q x))) +
          u₀ Q x * ((1 - p Q x) / (δ * p Q x + (1 - p Q x))) ∂Q)
      (∫ x, s x * N x / D x + B x / D x -
        N x * C x / (D x)^2 ∂P) 0 := by
  dsimp only
  let w : Ω → ℝ := fun x => δ * I x + (1 - I x)
  have hw : Measurable[m₀] w :=
    (measurable_const.mul hI).add (measurable_const.sub hI)
  have hl : 0 < min (1 : ℝ) δ := lt_min_iff.mpr ⟨by norm_num, hδ⟩
  have hK : 0 < max (1 : ℝ) δ :=
    lt_of_lt_of_le (by norm_num : (0 : ℝ) < 1) (le_max_left 1 δ)
  have hwb : ∀ x, min (1 : ℝ) δ ≤ w x ∧ w x ≤ max (1 : ℝ) δ := by
    intro x
    dsimp only [w]
    rcases hIbinary x with hx | hx
    · simp only [hx, mul_zero, sub_zero, zero_add]
      exact ⟨min_le_left 1 δ, le_max_left 1 δ⟩
    · simp only [hx, mul_one, sub_self, add_zero]
      exact ⟨min_le_right 1 δ, le_max_right 1 δ⟩
  have hwg : Integrable (fun x => w x * g x) P := by
    refine ((hIg.const_mul δ).add hJg).congr ?_
    exact Filter.Eventually.of_forall fun x => by
      change δ * (I x * g x) + (1 - I x) * g x =
        (δ * I x + (1 - I x)) * g x
      ring
  have hd := PositiveWeightedMeanSource.hasDerivAt_positiveWeightedMean_affine
    (hmn.trans hn) P w g s hw hl hK hwb hwg hM hs hsb hsmean
  dsimp only at hd
  have hInorm : ∀ x, |I x| ≤ 1 := by
    intro x
    rcases hIbinary x with hx | hx <;> simp [hx]
  have hevent :
      (fun t : ℝ =>
        let Q := affinePath P s t
        ∫ x, u₁ Q x * (δ * p Q x / (δ * p Q x + (1 - p Q x))) +
          u₀ Q x * ((1 - p Q x) / (δ * p Q x + (1 - p Q x))) ∂Q)
        =ᶠ[𝓝 0]
      (fun t : ℝ => ∫ x,
        ((affinePath P s t)[fun y => w y * g y | m]) x /
          ((affinePath P s t)[w | m]) x ∂(affinePath P s t)) := by
    filter_upwards [hversions,
      Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)] with t hv ht
    have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
    have hpos : ∀ x, 0 ≤ 1 + t * s x :=
      fun x => (affine_density_pos hM hsb ht' x).le
    letI : IsFiniteMeasure (affinePath P s t) :=
      isFiniteMeasure_affinePath P s hsb t
    have hIi : Integrable I (affinePath P s t) :=
      integrable_of_bounded hI.stronglyMeasurable.aestronglyMeasurable
        (Filter.Eventually.of_forall hInorm)
    have hIgQ : Integrable (fun x => I x * g x) (affinePath P s t) :=
      integrable_affinePath_of_integrable P s (fun x => I x * g x) t
        hs hsb hpos hIg
    have hJgQ : Integrable (fun x => (1 - I x) * g x) (affinePath P s t) :=
      integrable_affinePath_of_integrable P s (fun x => (1 - I x) * g x) t
        hs hsb hpos hJg
    rcases hv with ⟨hu₁, hu₀, hp, hreg₁, hreg₀⟩
    exact WeightedConditionalSource.integral_branch_mixture_eq_weighted_condExp
      hmn hn (affinePath P s t) I g
      (p (affinePath P s t)) (u₁ (affinePath P s t)) (u₀ (affinePath P s t))
      δ hδ hIi (Filter.Eventually.of_forall hIbinary) hIgQ hJgQ
      hu₁ hu₀ hp hreg₁ hreg₀
  exact hd.congr_of_eventuallyEq hevent

end AutoEIF.WeightedBranchSourcePath
