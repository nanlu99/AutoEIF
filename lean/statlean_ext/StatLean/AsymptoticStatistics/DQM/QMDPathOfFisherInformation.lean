import StatLean.AsymptoticStatistics.DQM.QMDPathOfDifferenceQuotient
import StatLean.AsymptoticStatistics.ForMathlib.RieszScheffe
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.Function.StronglyMeasurable.Basic

/-!
# Differentiability in quadratic mean from a continuous Fisher information

This file proves van der Vaart's Lemma 7.6 for one-dimensional paths, in StatLean's sense of
differentiability in quadratic mean (`AsymptoticStatistics.Core.QMDPath.QMDPath`).

**Theorem** (`exists_qmdPath_of_continuous_fisherInformation`; van der Vaart 1998, Lemma 7.6).
Let $(p_t)_{|t| < \varepsilon}$ be probability densities with respect to a $\sigma$-finite measure
$\nu$, with $P = p_0 \cdot \nu$. Assume that for every $x$ the map $t \mapsto \sqrt{p_t(x)}$ is
continuously differentiable on $(-\varepsilon, \varepsilon)$, with derivative $\dot s_t(x)$, and
that the Fisher information
$$ I_t = \int \Big(\frac{\dot p_t}{p_t}\Big)^2 p_t \, d\nu = 4 \int \dot s_t^{\,2} \, d\nu $$
is finite at $t = 0$ and continuous at $t = 0$. If the pointwise derivative of the log-density
at $t = 0$ is $g(x)$ for $P$-almost every $x$, then the curve $t \mapsto p_t \cdot \nu$ is
differentiable in quadratic mean at $t = 0$ with score $g$ (in particular $g \in L^2_0(P)$).

The book assumes continuity of $I_\theta$ on the whole parameter set; continuity at the base
point suffices. The identity $I_t = 4 \int \dot s_t^2 \, d\nu$ is the book's (on $\{p_t > 0\}$,
$\dot s_t = \dot p_t / (2 \sqrt{p_t})$; on $\{p_t = 0\}$ both sides vanish).

**Proof** (following the book). (i) By the Riesz–Scheffé lemma
(`AsymptoticStatistics.ForMathlib.tendsto_lintegral_sq_sub_of_tendsto_lintegral_sq`), pointwise
continuity of $\dot s_t$ and continuity of $\int \dot s_t^2$ give
$\| \dot s_u - \dot s_0 \|_{L^2(\nu)} \to 0$ as $u \to 0$. (ii) By the fundamental theorem of
calculus, $(s_t - s_0)/t - \dot s_0 = \int_0^1 (\dot s_{\sigma t} - \dot s_0)\, d\sigma$, so by
Jensen's inequality and Tonelli's theorem
$$ \Big\| \frac{s_t - s_0}{t} - \dot s_0 \Big\|_{L^2(\nu)}^2
  \le \int_0^1 \| \dot s_{\sigma t} - \dot s_0 \|_{L^2(\nu)}^2 \, d\sigma \longrightarrow 0 . $$
(iii) $\dot s_0 = \tfrac12 g \sqrt{p_0}$ $\nu$-almost everywhere
(`AsymptoticStatistics.Core.QMDPath.ae_sqrt_deriv_eq_half_mul_sqrt`), and
`AsymptoticStatistics.Core.QMDPath.exists_qmdPath_of_tendsto_diffQuot` concludes.

## Main statements

* `AsymptoticStatistics.Core.QMDPath.exists_qmdPath_of_continuous_fisherInformation`.
* `AsymptoticStatistics.Core.QMDPath.exists_qmdPath_of_continuous_fisherInformation_score`: the
  same with a prescribed score in $L^2_0(P)$.

## References

* A. W. van der Vaart, *Asymptotic Statistics*, Cambridge University Press, 1998, Lemma 7.6
  (and §25.3, Eq. (25.13), for the one-dimensional paths of semiparametric models).
* L. Le Cam, *Asymptotic Methods in Statistical Decision Theory*, Springer, 1986, §17.3.
-/

open MeasureTheory Filter Topology
open scoped ENNReal

namespace AsymptoticStatistics.Core.QMDPath

open AsymptoticStatistics.Core.Hilbert AsymptoticStatistics.ForMathlib

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The derivative `ṡ_t` of the root density is measurable at every `|t| < ε` (a pointwise limit
of measurable difference quotients). -/
theorem measurable_sqrt_deriv {p : ℝ → Ω → ℝ} {ε : ℝ}
    (hp_meas : ∀ t, |t| < ε → Measurable (p t)) {sd : ℝ → Ω → ℝ}
    (h_deriv : ∀ x, ∀ t, |t| < ε → HasDerivAt (fun u ↦ √(p u x)) (sd t x) t)
    {t : ℝ} (ht : |t| < ε) : Measurable (sd t) := by
  have hδ0 : 0 < ε - |t| := by linarith
  let h : ℕ → ℝ := fun n ↦ (ε - |t|) / 2 * (1 / ((n : ℝ) + 1))
  have hpos : ∀ n, 0 < h n := fun n ↦ mul_pos (by linarith) (by positivity)
  have hle : ∀ n, h n ≤ (ε - |t|) / 2 := fun n ↦ by
    have h1 : 1 / ((n : ℝ) + 1) ≤ 1 := by
      rw [div_le_one (by positivity)]
      linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    calc h n ≤ (ε - |t|) / 2 * 1 := mul_le_mul_of_nonneg_left h1 (by linarith)
      _ = (ε - |t|) / 2 := mul_one _
  have hlt : ∀ n, |t + h n| < ε := fun n ↦ by
    calc |t + h n| ≤ |t| + |h n| := abs_add_le _ _
      _ = |t| + h n := by rw [abs_of_pos (hpos n)]
      _ < ε := by linarith [hle n]
  have hh0 : Tendsto h atTop (𝓝[≠] 0) := by
    refine tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ ?_
      (Eventually.of_forall fun n ↦ (hpos n).ne')
    have := tendsto_one_div_add_atTop_nhds_zero_nat.const_mul ((ε - |t|) / 2)
    rwa [mul_zero] at this
  refine measurable_of_tendsto_metrizable
    (f := fun n x ↦ (h n)⁻¹ * (√(p (t + h n) x) - √(p t x)))
    (fun n ↦ ((hp_meas _ (hlt n)).sqrt.sub (hp_meas t ht).sqrt).const_mul _) ?_
  rw [tendsto_pi_nhds]
  intro x
  exact ((h_deriv x t ht).tendsto_slope_zero).comp hh0

/-- **Differentiability in quadratic mean from a continuous Fisher information** (van der Vaart
1998, Lemma 7.6). Let `p t`, `|t| < ε`, be probability densities with respect to the σ-finite
measure `ν`, with `P = p_0 · ν`. If, for every `x`, `t ↦ √(p t x)` has derivative `sd t x` at
every `|t| < ε`, continuous in `t`, if the Fisher information `4 ∫ (sd t)² dν` is finite at `0`
and continuous at `0`, and if, for `P`-almost every `x`, `t ↦ log (p t x)` has derivative `g x`
at `0`, then the curve `t ↦ p_t · ν` is a `QMDPath` through `P` with dominating measure `ν` and
score `g`. -/
theorem exists_qmdPath_of_continuous_fisherInformation {P : Measure Ω} [IsProbabilityMeasure P]
    (ν : Measure Ω) [SigmaFinite ν] (p : ℝ → Ω → ℝ) {ε : ℝ} (hε : 0 < ε)
    (hp_meas : ∀ t, |t| < ε → Measurable (p t))
    (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x)
    (hp_mass : ∀ t, |t| < ε → ∫⁻ x, ENNReal.ofReal (p t x) ∂ν = 1)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p 0 x)) = P) {sd : ℝ → Ω → ℝ}
    (h_deriv : ∀ x, ∀ t, |t| < ε → HasDerivAt (fun u ↦ √(p u x)) (sd t x) t)
    (h_cont : ∀ x, ContinuousOn (fun t ↦ sd t x) (Set.Ioo (-ε) ε))
    (h_fisher : Tendsto (fun t ↦ ∫⁻ x, ENNReal.ofReal (sd t x ^ 2) ∂ν) (𝓝 0)
      (𝓝 (∫⁻ x, ENNReal.ofReal (sd 0 x ^ 2) ∂ν)))
    (h_fin : ∫⁻ x, ENNReal.ofReal (sd 0 x ^ 2) ∂ν ≠ ∞) {g : Ω → ℝ} (hg : Measurable g)
    (h_score : ∀ᵐ x ∂P, HasDerivAt (fun t ↦ Real.log (p t x)) (g x) 0) :
    ∃ γ : QMDPath P, γ.curve = densityCurve ν p ε ∧ γ.dominating = ν ∧
      (γ.score : Ω → ℝ) =ᵐ[P] g := by
  have hε0 : |(0 : ℝ)| < ε := by rwa [abs_zero]
  have hball : ∀ t : ℝ, t ∈ Metric.ball (0 : ℝ) ε → |t| < ε := fun t ht ↦ by
    rwa [Metric.mem_ball, Real.dist_eq, sub_zero] at ht
  have hsd := fun {t : ℝ} (ht : |t| < ε) ↦ measurable_sqrt_deriv hp_meas h_deriv ht
  -- (i) the root-density derivative is continuous in `L²(ν)` at `0` (Riesz–Scheffé)
  have hA : Tendsto (fun u ↦ ∫⁻ x, ENNReal.ofReal ((sd u x - sd 0 x) ^ 2) ∂ν) (𝓝 0) (𝓝 0) :=
    tendsto_lintegral_sq_sub_of_tendsto_lintegral_sq
      (Filter.eventually_of_mem (Metric.ball_mem_nhds (0 : ℝ) hε) fun u hu ↦ hsd (hball u hu))
      (hsd hε0)
      (Eventually.of_forall fun x ↦
        ((h_cont x).continuousAt (Ioo_mem_nhds (by linarith) hε)).tendsto)
      h_fisher h_fin
  -- the segment `σ ↦ σ t`, `σ ∈ [0, 1]`, clamped so that it is defined for all `σ`
  have hclampIoo : ∀ {t : ℝ}, |t| < ε → ∀ s : ℝ, max 0 (min 1 s) * t ∈ Set.Ioo (-ε) ε := by
    intro t ht s
    have h0 : 0 ≤ max 0 (min 1 s) := le_max_left _ _
    have h1 : max 0 (min 1 s) ≤ 1 := max_le zero_le_one (min_le_left _ _)
    have : |max 0 (min 1 s) * t| < ε := by
      rw [abs_mul, abs_of_nonneg h0]
      calc max 0 (min 1 s) * |t| ≤ 1 * |t| := mul_le_mul_of_nonneg_right h1 (abs_nonneg _)
        _ < ε := by linarith
    exact abs_lt.mp this
  have hclamp : ∀ s ∈ Set.Icc (0 : ℝ) 1, max 0 (min 1 s) = s := fun s hs ↦ by
    rw [min_eq_right hs.2, max_eq_right hs.1]
  have hUcont : ∀ {t : ℝ}, |t| < ε → ∀ x,
      Continuous fun s : ℝ ↦ sd (max 0 (min 1 s) * t) x := fun ht x ↦
    (h_cont x).comp_continuous
      ((continuous_const.max (continuous_const.min continuous_id)).mul continuous_const)
      (hclampIoo ht)
  -- (ii) FTC and Jensen along the segment
  have hE : ∀ {t : ℝ}, |t| < ε → t ≠ 0 → ∀ x,
      ENNReal.ofReal (((√(p t x) - √(p 0 x)) / t - sd 0 x) ^ 2)
        ≤ ∫⁻ s in Set.Ioc (0 : ℝ) 1,
          ENNReal.ofReal ((sd (max 0 (min 1 s) * t) x - sd 0 x) ^ 2) := by
    intro t ht ht0 x
    have hderiv : ∀ s ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun s ↦ √(p (s * t) x))
        (sd (max 0 (min 1 s) * t) x * t) s := by
      intro s hs
      rw [Set.uIcc_of_le zero_le_one] at hs
      have hst : |s * t| < ε := by
        have := hclampIoo ht s
        rw [hclamp s hs] at this
        exact abs_lt.mpr this
      have h1 := (h_deriv x (s * t) hst).comp s ((hasDerivAt_id s).mul_const t)
      rw [hclamp s hs]
      exact h1.congr_deriv (by ring)
    have hint : IntervalIntegrable (fun s ↦ sd (max 0 (min 1 s) * t) x * t) volume 0 1 :=
      ((hUcont ht x).mul continuous_const).intervalIntegrable 0 1
    have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint
    simp only [one_mul, zero_mul] at hftc
    rw [intervalIntegral.integral_mul_const] at hftc
    have hav : (√(p t x) - √(p 0 x)) / t - sd 0 x
        = ∫ s in (0 : ℝ)..1, (sd (max 0 (min 1 s) * t) x - sd 0 x) := by
      rw [intervalIntegral.integral_sub ((hUcont ht x).intervalIntegrable 0 1)
        intervalIntegrable_const, intervalIntegral.integral_const, sub_zero, one_smul,
        ← hftc, mul_div_assoc, div_self ht0, mul_one]
    have hJ := sq_intervalIntegral_le (h := fun s ↦ sd (max 0 (min 1 s) * t) x - sd 0 x)
      ((hUcont ht x).sub continuous_const).continuousOn
    rw [← hav] at hJ
    have hcont2 : Continuous fun s ↦ (sd (max 0 (min 1 s) * t) x - sd 0 x) ^ 2 :=
      ((hUcont ht x).sub continuous_const).pow 2
    rw [intervalIntegral.integral_of_le zero_le_one] at hJ
    calc ENNReal.ofReal (((√(p t x) - √(p 0 x)) / t - sd 0 x) ^ 2)
        ≤ ENNReal.ofReal (∫ s in Set.Ioc (0 : ℝ) 1,
            (sd (max 0 (min 1 s) * t) x - sd 0 x) ^ 2) := ENNReal.ofReal_le_ofReal hJ
      _ = ∫⁻ s in Set.Ioc (0 : ℝ) 1,
            ENNReal.ofReal ((sd (max 0 (min 1 s) * t) x - sd 0 x) ^ 2) :=
          ofReal_integral_eq_lintegral_ofReal
            (hcont2.integrableOn_Icc.mono_set Set.Ioc_subset_Icc_self)
            (Eventually.of_forall fun s ↦ sq_nonneg _)
  -- joint measurability along the segment, for Tonelli
  have hUm : ∀ {t : ℝ}, |t| < ε → Measurable (Function.uncurry fun (x : Ω) (s : ℝ) ↦
      ENNReal.ofReal ((sd (max 0 (min 1 s) * t) x - sd 0 x) ^ 2)) := by
    intro t ht
    have hc : Measurable (fun q : ℝ × Ω ↦ sd (max 0 (min 1 q.1) * t) q.2) :=
      measurable_uncurry_of_continuous_of_measurable (u := fun s x ↦ sd (max 0 (min 1 s) * t) x)
        (fun x ↦ hUcont ht x) (fun s ↦ hsd (abs_lt.mpr (hclampIoo ht s)))
    exact ((hc.comp measurable_swap).sub ((hsd hε0).comp measurable_fst)).pow_const 2
      |>.ennreal_ofReal
  -- (ii') the averaged bound tends to `0`
  have hB : Tendsto (fun t ↦ ∫⁻ x, ENNReal.ofReal
      (((√(p t x) - √(p 0 x)) / t - sd 0 x) ^ 2) ∂ν) (𝓝[≠] 0) (𝓝 0) := by
    rw [ENNReal.tendsto_nhds_zero]
    intro η hη
    obtain ⟨δ, hδ, hδη⟩ := Metric.eventually_nhds_iff.mp
      ((ENNReal.tendsto_nhds_zero.mp hA) η hη)
    have hev : ∀ᶠ t in 𝓝[≠] (0 : ℝ), |t| < min δ ε := nhdsWithin_le_nhds
      (Filter.eventually_of_mem (Metric.ball_mem_nhds (0 : ℝ) (lt_min hδ hε)) fun t ht ↦ by
        rwa [Metric.mem_ball, Real.dist_eq, sub_zero] at ht)
    filter_upwards [hev, self_mem_nhdsWithin] with t ht ht0
    have htε : |t| < ε := ht.trans_le (min_le_right _ _)
    have htδ : |t| < δ := ht.trans_le (min_le_left _ _)
    calc ∫⁻ x, ENNReal.ofReal (((√(p t x) - √(p 0 x)) / t - sd 0 x) ^ 2) ∂ν
        ≤ ∫⁻ x, (∫⁻ s in Set.Ioc (0 : ℝ) 1,
            ENNReal.ofReal ((sd (max 0 (min 1 s) * t) x - sd 0 x) ^ 2)) ∂ν :=
          lintegral_mono fun x ↦ hE htε ht0 x
      _ = ∫⁻ s in Set.Ioc (0 : ℝ) 1, ∫⁻ x,
            ENNReal.ofReal ((sd (max 0 (min 1 s) * t) x - sd 0 x) ^ 2) ∂ν :=
          lintegral_lintegral_swap (hUm htε).aemeasurable
      _ ≤ ∫⁻ _s in Set.Ioc (0 : ℝ) 1, η := by
          refine setLIntegral_mono measurable_const fun s _ ↦ ?_
          have hsδ : dist (max 0 (min 1 s) * t) 0 < δ := by
            rw [Real.dist_eq, sub_zero, abs_mul,
              abs_of_nonneg (le_max_left 0 (min 1 s))]
            calc max 0 (min 1 s) * |t| ≤ 1 * |t| :=
                  mul_le_mul_of_nonneg_right (max_le zero_le_one (min_le_left _ _))
                    (abs_nonneg _)
              _ < δ := by linarith
          exact hδη hsδ
      _ = η := by
          rw [setLIntegral_const, Real.volume_Ioc, sub_zero, ENNReal.ofReal_one, mul_one]
  -- (iii) identification and conclusion
  have h_id : ∀ᵐ x ∂ν, sd 0 x = g x / 2 * √(p 0 x) :=
    ae_sqrt_deriv_eq_half_mul_sqrt hε (hp_meas 0 hε0) hp_nonneg hP
      (Eventually.of_forall fun x ↦ h_deriv x 0 hε0) h_score
  refine exists_qmdPath_of_tendsto_diffQuot ν p hε hp_meas hp_nonneg hp_mass hP hg ?_
  refine (tendsto_eLpNorm_two_zero_of_tendsto_lintegral_sq hB).congr fun t ↦ ?_
  refine eLpNorm_congr_ae ?_
  filter_upwards [h_id] with x hx
  rw [hx]

/-- **Differentiability in quadratic mean from a continuous Fisher information, with a
prescribed score** (van der Vaart 1998, Lemma 7.6): the same as
`exists_qmdPath_of_continuous_fisherInformation`, for a score `g ∈ L²₀(P)` given in advance. -/
theorem exists_qmdPath_of_continuous_fisherInformation_score {P : Measure Ω}
    [IsProbabilityMeasure P] (ν : Measure Ω) [SigmaFinite ν] (p : ℝ → Ω → ℝ) {ε : ℝ}
    (hε : 0 < ε) (hp_meas : ∀ t, |t| < ε → Measurable (p t))
    (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x)
    (hp_mass : ∀ t, |t| < ε → ∫⁻ x, ENNReal.ofReal (p t x) ∂ν = 1)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p 0 x)) = P) {sd : ℝ → Ω → ℝ}
    (h_deriv : ∀ x, ∀ t, |t| < ε → HasDerivAt (fun u ↦ √(p u x)) (sd t x) t)
    (h_cont : ∀ x, ContinuousOn (fun t ↦ sd t x) (Set.Ioo (-ε) ε))
    (h_fisher : Tendsto (fun t ↦ ∫⁻ x, ENNReal.ofReal (sd t x ^ 2) ∂ν) (𝓝 0)
      (𝓝 (∫⁻ x, ENNReal.ofReal (sd 0 x ^ 2) ∂ν)))
    (h_fin : ∫⁻ x, ENNReal.ofReal (sd 0 x ^ 2) ∂ν ≠ ∞) (g : ↥(L2ZeroMean P))
    (h_score : ∀ᵐ x ∂P, HasDerivAt (fun t ↦ Real.log (p t x)) ((g : Ω → ℝ) x) 0) :
    ∃ γ : QMDPath P, γ.curve = densityCurve ν p ε ∧ γ.dominating = ν ∧ γ.score = g := by
  obtain ⟨γ, hγc, hγd, hγs⟩ := exists_qmdPath_of_continuous_fisherInformation ν p hε hp_meas
    hp_nonneg hp_mass hP h_deriv h_cont h_fisher h_fin
    (Lp.stronglyMeasurable (g : Lp ℝ 2 P)).measurable h_score
  exact ⟨γ, hγc, hγd, Subtype.ext (Lp.ext hγs)⟩

end AsymptoticStatistics.Core.QMDPath
