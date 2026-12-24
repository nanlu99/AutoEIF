import StatLean.AsymptoticStatistics.DQM.DensityCurve
import StatLean.AsymptoticStatistics.ForMathlib.SqrtDensityCalculus

/-!
# Differentiability in quadratic mean from the difference quotient of the root density

Let $\nu$ be a $\sigma$-finite measure and $(p_t)_{|t| < \varepsilon}$ probability densities
with respect to $\nu$, with $P = p_0 \cdot \nu$. Writing $s_t = \sqrt{p_t}$, the quadratic-mean
differentiability of the curve $t \mapsto p_t \cdot \nu$ at $t = 0$ with score $g$
(van der Vaart 1998, §25.3, Eq. (25.13); `AsymptoticStatistics.Core.QMDPath.QMDPath`) says
exactly that the normalized difference quotient of the root density converges in $L^2(\nu)$:
$$ \Big\| \frac{s_t - s_0}{t} - \tfrac12\, g\, s_0 \Big\|_{L^2(\nu)} \longrightarrow 0
  \qquad (t \to 0,\ t \neq 0). $$
This file packages that reformulation as a constructor of `QMDPath`
(`exists_qmdPath_of_tendsto_diffQuot`), producing the score as an element of $L^2_0(P)$ by
`AsymptoticStatistics.Core.QMDPath.score_in_L2ZeroMean`, and proves the identification of the
derivative of the root density with half the score times the root density
(`ae_sqrt_deriv_eq_half_mul_sqrt`). Both are shared by the sufficient conditions in
`StatLean.AsymptoticStatistics.DQM.QMDPathOfDominatedDerivative` and
`StatLean.AsymptoticStatistics.DQM.QMDPathOfFisherInformation`.

## Main statements

* `AsymptoticStatistics.Core.QMDPath.ae_of_ae_withDensity`: a `P`-almost sure property holds
  `ν`-almost everywhere on `{p₀ > 0}`.
* `AsymptoticStatistics.Core.QMDPath.ae_sqrt_deriv_eq_half_mul_sqrt`: if `t ↦ √p_t(x)` has
  derivative `ṡ(x)` at `0` and `t ↦ log p_t(x)` has derivative `g(x)` at `0`, then
  `ṡ = g/2 · √p₀` `ν`-almost everywhere.
* `AsymptoticStatistics.Core.QMDPath.exists_qmdPath_of_tendsto_diffQuot`: the
  difference-quotient form of differentiability in quadratic mean yields a `QMDPath`.

## References

* A. W. van der Vaart, *Asymptotic Statistics*, Cambridge University Press, 1998, §7.2
  (Eq. (7.1) and the remarks after it), Lemma 7.6, and §25.3, Eq. (25.13).
-/

open MeasureTheory Filter Topology
open scoped ENNReal

namespace AsymptoticStatistics.Core.QMDPath

open AsymptoticStatistics.Core.Hilbert AsymptoticStatistics.ForMathlib

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A property that holds `P`-almost surely, for `P = p₀ · ν`, holds `ν`-almost everywhere on
the set `{p₀ > 0}`. -/
theorem ae_of_ae_withDensity {P ν : Measure Ω} {p₀ : Ω → ℝ} (hp₀ : Measurable p₀)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p₀ x)) = P) {S : Ω → Prop}
    (hS : ∀ᵐ x ∂P, S x) : ∀ᵐ x ∂ν, 0 < p₀ x → S x := by
  rw [← hP] at hS
  filter_upwards [(ae_withDensity_iff hp₀.ennreal_ofReal).1 hS] with x hx hpos
  exact hx (ENNReal.ofReal_pos.2 hpos).ne'

/-- **The derivative of the root density is half the score times the root density.** If, for
`ν`-almost every `x`, `t ↦ √(p t x)` has derivative `ṡ x` at `0` (with `p t x ≥ 0` for `t` near
`0`), and, for `P`-almost every `x`, `t ↦ log (p t x)` has derivative `g x` at `0`, where
`P = p₀ · ν`, then `ṡ = g / 2 · √p₀` `ν`-almost everywhere. -/
theorem ae_sqrt_deriv_eq_half_mul_sqrt {P ν : Measure Ω} {p : ℝ → Ω → ℝ} {ε : ℝ} (hε : 0 < ε)
    (hp₀ : Measurable (p 0)) (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p 0 x)) = P) {sd : Ω → ℝ}
    (h_deriv : ∀ᵐ x ∂ν, HasDerivAt (fun u ↦ √(p u x)) (sd x) 0) {g : Ω → ℝ}
    (h_score : ∀ᵐ x ∂P, HasDerivAt (fun t ↦ Real.log (p t x)) (g x) 0) :
    ∀ᵐ x ∂ν, sd x = g x / 2 * √(p 0 x) := by
  filter_upwards [h_deriv, ae_of_ae_withDensity hp₀ hP h_score] with x hx hsx
  refine sqrt_deriv_eq_half_mul_sqrt ?_ hx hsx
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hε] with t ht
  exact hp_nonneg t (by rwa [Metric.mem_ball, Real.dist_eq, sub_zero] at ht) x

/-- **Differentiability in quadratic mean from the difference quotient.** Let `p t`, `|t| < ε`,
be probability densities with respect to the σ-finite measure `ν`, with `P = p_0 · ν`, and let
`g` be measurable. If `‖(√p_t − √p_0)/t − g/2 · √p_0‖_{L²(ν)} → 0` as `t → 0`, then the curve
`t ↦ p_t · ν` is a `QMDPath` through `P` with dominating measure `ν` and score `g` (in particular
`g ∈ L²₀(P)`). -/
theorem exists_qmdPath_of_tendsto_diffQuot {P : Measure Ω} [IsProbabilityMeasure P]
    (ν : Measure Ω) [SigmaFinite ν] (p : ℝ → Ω → ℝ) {ε : ℝ} (hε : 0 < ε)
    (hp_meas : ∀ t, |t| < ε → Measurable (p t))
    (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x)
    (hp_mass : ∀ t, |t| < ε → ∫⁻ x, ENNReal.ofReal (p t x) ∂ν = 1)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p 0 x)) = P) {g : Ω → ℝ} (hg : Measurable g)
    (h_lim : Tendsto (fun t ↦ eLpNorm
      (fun x ↦ (√(p t x) - √(p 0 x)) / t - g x / 2 * √(p 0 x)) 2 ν) (𝓝[≠] 0) (𝓝 0)) :
    ∃ γ : QMDPath P, γ.curve = densityCurve ν p ε ∧ γ.dominating = ν ∧
      (γ.score : Ω → ℝ) =ᵐ[P] g := by
  have hε0 : |(0 : ℝ)| < ε := by rwa [abs_zero]
  have hball : ∀ t : ℝ, t ∈ Metric.ball (0 : ℝ) ε → |t| < ε := fun t ht ↦ by
    rwa [Metric.mem_ball, Real.dist_eq, sub_zero] at ht
  have hsmall : ∀ᶠ t in 𝓝[≠] (0 : ℝ), |t| < ε :=
    nhdsWithin_le_nhds (Filter.eventually_of_mem (Metric.ball_mem_nhds (0 : ℝ) hε) hball)
  have h_prob := isProbabilityMeasure_densityCurve (ν := ν) hε hp_mass
  have h_zero : densityCurve ν p ε 0 = P := by rw [densityCurve_zero ν p hε, hP]
  have h_ac := densityCurve_absolutelyContinuous ν p ε
  have h_rn := toReal_rnDeriv_densityCurve (ν := ν) hε hp_meas hp_nonneg
  -- the QMD limit for the bare score `g`
  have h_qmd : Tendsto (fun t : ℝ ↦ eLpNorm (fun ω ↦
        √((densityCurve ν p ε t).rnDeriv ν ω).toReal
          - √((densityCurve ν p ε 0).rnDeriv ν ω).toReal
          - (t / 2) * g ω * √((densityCurve ν p ε 0).rnDeriv ν ω).toReal) 2 ν
        / ENNReal.ofReal |t|) (𝓝[≠] 0) (𝓝 0) := by
    refine h_lim.congr' ?_
    filter_upwards [hsmall, self_mem_nhdsWithin] with t ht ht0
    have hres : (fun ω ↦ √((densityCurve ν p ε t).rnDeriv ν ω).toReal
          - √((densityCurve ν p ε 0).rnDeriv ν ω).toReal
          - (t / 2) * g ω * √((densityCurve ν p ε 0).rnDeriv ν ω).toReal)
        =ᵐ[ν] fun ω ↦ t * ((√(p t ω) - √(p 0 ω)) / t - g ω / 2 * √(p 0 ω)) := by
      filter_upwards [h_rn t, h_rn 0] with ω h1 h2
      rw [h1, h2, clampParam_of_abs_lt ht, clampParam_zero hε]
      have htt : t * t⁻¹ = 1 := mul_inv_cancel₀ ht0
      calc √(p t ω) - √(p 0 ω) - t / 2 * g ω * √(p 0 ω)
          = (√(p t ω) - √(p 0 ω)) * (t * t⁻¹) - t / 2 * g ω * √(p 0 ω) := by
            rw [htt, mul_one]
        _ = t * ((√(p t ω) - √(p 0 ω)) / t - g ω / 2 * √(p 0 ω)) := by ring
    have hsmul : eLpNorm (fun ω ↦ t * ((√(p t ω) - √(p 0 ω)) / t - g ω / 2 * √(p 0 ω))) 2 ν
        = eLpNorm (fun x ↦ (√(p t x) - √(p 0 x)) / t - g x / 2 * √(p 0 x)) 2 ν
          * ENNReal.ofReal |t| := by
      rw [mul_comm, ← Real.enorm_eq_ofReal_abs]
      exact eLpNorm_const_smul t _ 2 ν
    rw [eLpNorm_congr_ae hres, hsmul, ENNReal.mul_div_cancel_right
      (ENNReal.ofReal_pos.2 (abs_pos.2 ht0)).ne' ENNReal.ofReal_ne_top]
  -- the score is in `L²₀(P)`
  obtain ⟨g', hg'⟩ := score_in_L2ZeroMean (densityCurve ν p ε) h_prob h_zero h_ac g hg h_qmd
  have hgg' : ∀ᵐ x ∂ν, 0 < p 0 x → g x = (g' : Ω → ℝ) x :=
    ae_of_ae_withDensity (hp_meas 0 hε0) hP hg'
  have h_qmd' : Tendsto (fun t : ℝ ↦ eLpNorm (fun ω ↦
        √((densityCurve ν p ε t).rnDeriv ν ω).toReal
          - √((densityCurve ν p ε 0).rnDeriv ν ω).toReal
          - (t / 2) * (g' : Ω → ℝ) ω * √((densityCurve ν p ε 0).rnDeriv ν ω).toReal) 2 ν
        / ENNReal.ofReal |t|) (𝓝[≠] 0) (𝓝 0) := by
    refine h_qmd.congr' (Eventually.of_forall fun t ↦ ?_)
    congr 1
    refine eLpNorm_congr_ae ?_
    filter_upwards [hgg', h_rn 0] with ω hω h0
    rw [h0, clampParam_zero hε]
    rcases lt_or_ge 0 (p 0 ω) with hpos | hnpos
    · rw [hω hpos]
    · rw [Real.sqrt_eq_zero'.2 hnpos, mul_zero, mul_zero]
  let γ : QMDPath P :=
    { curve := densityCurve ν p ε
      curve_at_zero := h_zero
      curve_isProbability := h_prob
      dominating := ν
      curve_absContinuous := h_ac
      dominating_sigmaFinite := inferInstance
      score := g'
      qmd_limit := h_qmd' }
  exact ⟨γ, rfl, rfl, hg'.symm⟩

end AsymptoticStatistics.Core.QMDPath
