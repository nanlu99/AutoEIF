import StatLean.AsymptoticStatistics.DQM.QMDPathOfDifferenceQuotient

/-!
# Differentiability in quadratic mean from a dominated pointwise derivative

Let $\nu$ be a $\sigma$-finite measure and $(p_t)_{|t| < \varepsilon}$ probability densities
with respect to $\nu$, with $P = p_0 \cdot \nu$. The curve $t \mapsto p_t \cdot \nu$ is
*differentiable in quadratic mean* at $t = 0$ with score $g$ (van der Vaart 1998, §25.3,
Eq. (25.13); `AsymptoticStatistics.Core.QMDPath.QMDPath`) when
$$ \frac{1}{|t|}\,\Big\| \sqrt{p_t} - \sqrt{p_0} - \tfrac t2\, g\, \sqrt{p_0}
  \Big\|_{L^2(\nu)} \longrightarrow 0 \qquad (t \to 0). $$

This file proves the following sufficient condition, a dominated form of van der Vaart's
Lemma 7.6.

**Theorem** (`exists_qmdPath_of_dominated_sqrt_deriv`). Suppose that for $\nu$-almost every $x$
the map $t \mapsto \sqrt{p_t(x)}$ is differentiable on $(-\varepsilon, \varepsilon)$, with
derivative $\dot s_t(x)$ satisfying the envelope bound $|\dot s_t(x)| \le G(x)$ for some
$G \in L^2(\nu)$, and that for $P$-almost every $x$ the pointwise derivative of the
log-density at $t = 0$ is $g(x)$,
$$ \frac{d}{dt}\Big|_{t=0} \log p_t(x) = g(x). $$
Then the curve is differentiable in quadratic mean at $t = 0$, and its score is $g$: there is a
`QMDPath` through $P$ with curve $t \mapsto p_t \cdot \nu$, dominating measure $\nu$, and score
equal to $g$ $P$-almost everywhere (in particular $g \in L^2_0(P)$).

Van der Vaart's Lemma 7.6 assumes instead that $t \mapsto \sqrt{p_t(x)}$ is continuously
differentiable for every $x$ and that the Fisher information
$I_t = \int (\dot p_t / p_t)^2 p_t \, d\nu$ is finite and continuous in $t$. The two sets of
hypotheses are not comparable in general; the envelope form is the one that is easy to verify
for explicit semiparametric submodels such as multiplicative perturbations
$p_t = p_0 \, r_t$ with a bounded or square-integrable derivative of $r_t$.

**Proof.** By the mean value theorem, $|\sqrt{p_t} - \sqrt{p_0}| \le G\,|t|$ for
$|t| < \varepsilon$. At $t = 0$ the derivative of the root density is
$\dot s_0 = \tfrac12 g \sqrt{p_0}$ $\nu$-almost everywhere: on $\{p_0 > 0\}$ by the chain rule
for $\log p_t = 2 \log \sqrt{p_t}$, and on $\{p_0 = 0\}$ because $0$ is a minimum of
$t \mapsto \sqrt{p_t(x)}$. Hence the normalized residual
$(\sqrt{p_t} - \sqrt{p_0})/t - \tfrac12 g \sqrt{p_0}$ is dominated by $2G$ and tends to $0$
pointwise, so it tends to $0$ in $L^2(\nu)$ by dominated convergence
(`AsymptoticStatistics.Core.QMDPath.exists_qmdPath_of_tendsto_diffQuot` then gives the `QMDPath`,
with the score in $L^2_0(P)$ by `AsymptoticStatistics.Core.QMDPath.score_in_L2ZeroMean`).

## Main statements

* `AsymptoticStatistics.Core.QMDPath.exists_qmdPath_of_dominated_sqrt_deriv`: the theorem above,
  with the score produced as an element of $L^2_0(P)$.
* `AsymptoticStatistics.Core.QMDPath.exists_qmdPath_of_dominated_sqrt_deriv_score`: the same
  with a prescribed score $g \in L^2_0(P)$.

## References

* A. W. van der Vaart, *Asymptotic Statistics*, Cambridge University Press, 1998, Lemma 7.6
  (differentiability in quadratic mean from pointwise differentiability of the root density) and
  §25.3, Eq. (25.13) (differentiable paths).
* L. Le Cam, *Asymptotic Methods in Statistical Decision Theory*, Springer, 1986, §17.3.
-/

open MeasureTheory Filter Topology
open scoped ENNReal

namespace AsymptoticStatistics.Core.QMDPath

open AsymptoticStatistics.Core.Hilbert AsymptoticStatistics.ForMathlib

variable {Ω : Type*} [MeasurableSpace Ω]

/-- **Differentiability in quadratic mean from a dominated derivative of the root density**
(a dominated form of van der Vaart 1998, Lemma 7.6). Let `p t`, `|t| < ε`, be probability
densities with respect to the σ-finite measure `ν`, with `P = p_0 · ν`. If, for `ν`-almost
every `x`, `t ↦ √(p t x)` has derivative `sd t x` at every `|t| < ε` with `|sd t x| ≤ G x` for
some `G ∈ L²(ν)`, and if, for `P`-almost every `x`, `t ↦ log (p t x)` has derivative `g x` at
`t = 0`, then the curve `t ↦ p_t · ν` is a `QMDPath` through `P` with dominating measure `ν`
and score `g`. -/
theorem exists_qmdPath_of_dominated_sqrt_deriv {P : Measure Ω} [IsProbabilityMeasure P]
    (ν : Measure Ω) [SigmaFinite ν] (p : ℝ → Ω → ℝ) {ε : ℝ} (hε : 0 < ε)
    (hp_meas : ∀ t, |t| < ε → Measurable (p t))
    (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x)
    (hp_mass : ∀ t, |t| < ε → ∫⁻ x, ENNReal.ofReal (p t x) ∂ν = 1)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p 0 x)) = P)
    {sd : ℝ → Ω → ℝ} {G : Ω → ℝ} (hG : MemLp G 2 ν)
    (h_deriv : ∀ᵐ x ∂ν, ∀ t, |t| < ε →
      HasDerivAt (fun u ↦ √(p u x)) (sd t x) t ∧ |sd t x| ≤ G x)
    {g : Ω → ℝ} (hg : Measurable g)
    (h_score : ∀ᵐ x ∂P, HasDerivAt (fun t ↦ Real.log (p t x)) (g x) 0) :
    ∃ γ : QMDPath P, γ.curve = densityCurve ν p ε ∧ γ.dominating = ν ∧
      (γ.score : Ω → ℝ) =ᵐ[P] g := by
  have hε0 : |(0 : ℝ)| < ε := by rwa [abs_zero]
  have hball : ∀ t : ℝ, t ∈ Metric.ball (0 : ℝ) ε → |t| < ε := fun t ht ↦ by
    rwa [Metric.mem_ball, Real.dist_eq, sub_zero] at ht
  have hsmall : ∀ᶠ t in 𝓝[≠] (0 : ℝ), |t| < ε :=
    nhdsWithin_le_nhds (Filter.eventually_of_mem (Metric.ball_mem_nhds (0 : ℝ) hε) hball)
  -- the derivative of the root density at `0` is half the score times the root density
  have h_id : ∀ᵐ x ∂ν, sd 0 x = g x / 2 * √(p 0 x) :=
    ae_sqrt_deriv_eq_half_mul_sqrt hε (hp_meas 0 hε0) hp_nonneg hP
      (h_deriv.mono fun x hx ↦ (hx 0 hε0).1) h_score
  -- the normalized residual tends to `0` in `L²(ν)`, by dominated convergence
  refine exists_qmdPath_of_tendsto_diffQuot ν p hε hp_meas hp_nonneg hp_mass hP hg ?_
  refine tendsto_eLpNorm_two_zero_of_dominated (G := fun x ↦ 2 * G x) (hG.const_mul 2)
    ?_ ?_ ?_
  · filter_upwards [hsmall] with t ht
    exact (((hp_meas t ht).sqrt.sub (hp_meas 0 hε0).sqrt).div_const t).sub
      ((hg.div_const 2).mul (hp_meas 0 hε0).sqrt)
  · filter_upwards [hsmall, self_mem_nhdsWithin] with t ht ht0
    filter_upwards [h_deriv, h_id] with x hx hix
    have hmvt := abs_sub_le_mul_abs_of_hasDerivAt (F := fun u ↦ √(p u x))
      (fun u hu ↦ (hx u hu).1) (fun u hu ↦ (hx u hu).2) ht
    have h1 : |(√(p t x) - √(p 0 x)) / t| ≤ G x := by
      rw [abs_div]
      exact (div_le_iff₀ (abs_pos.2 ht0)).2 hmvt
    have h2 : |g x / 2 * √(p 0 x)| ≤ G x := hix ▸ (hx 0 hε0).2
    calc |(√(p t x) - √(p 0 x)) / t - g x / 2 * √(p 0 x)|
        ≤ |(√(p t x) - √(p 0 x)) / t| + |g x / 2 * √(p 0 x)| := abs_sub _ _
      _ ≤ G x + G x := add_le_add h1 h2
      _ = 2 * G x := by ring
  · filter_upwards [h_deriv, h_id] with x hx hix
    have hd := ((hx 0 hε0).1.tendsto_slope).sub_const (g x / 2 * √(p 0 x))
    rw [← hix, sub_self] at hd
    refine hd.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t _
    rw [slope_def_field, sub_zero, hix]

/-- **Differentiability in quadratic mean with a prescribed score** (dominated form of van der
Vaart 1998, Lemma 7.6). The same as `exists_qmdPath_of_dominated_sqrt_deriv`, for a score
`g ∈ L²₀(P)` given in advance: the `QMDPath` has score exactly `g`. -/
theorem exists_qmdPath_of_dominated_sqrt_deriv_score {P : Measure Ω} [IsProbabilityMeasure P]
    (ν : Measure Ω) [SigmaFinite ν] (p : ℝ → Ω → ℝ) {ε : ℝ} (hε : 0 < ε)
    (hp_meas : ∀ t, |t| < ε → Measurable (p t))
    (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x)
    (hp_mass : ∀ t, |t| < ε → ∫⁻ x, ENNReal.ofReal (p t x) ∂ν = 1)
    (hP : ν.withDensity (fun x ↦ ENNReal.ofReal (p 0 x)) = P)
    {sd : ℝ → Ω → ℝ} {G : Ω → ℝ} (hG : MemLp G 2 ν)
    (h_deriv : ∀ᵐ x ∂ν, ∀ t, |t| < ε →
      HasDerivAt (fun u ↦ √(p u x)) (sd t x) t ∧ |sd t x| ≤ G x)
    (g : ↥(L2ZeroMean P))
    (h_score : ∀ᵐ x ∂P, HasDerivAt (fun t ↦ Real.log (p t x)) ((g : Ω → ℝ) x) 0) :
    ∃ γ : QMDPath P, γ.curve = densityCurve ν p ε ∧ γ.dominating = ν ∧ γ.score = g := by
  obtain ⟨γ, hγc, hγd, hγs⟩ := exists_qmdPath_of_dominated_sqrt_deriv ν p hε hp_meas hp_nonneg
    hp_mass hP hG h_deriv (Lp.stronglyMeasurable (g : Lp ℝ 2 P)).measurable h_score
  exact ⟨γ, hγc, hγd, Subtype.ext (Lp.ext hγs)⟩

end AsymptoticStatistics.Core.QMDPath
