import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity
import Mathlib.MeasureTheory.Integral.Lebesgue.DominatedConvergence
import Mathlib.MeasureTheory.Function.LpSeminorm.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# Calculus for square-root densities

Four elementary facts used to verify differentiability in quadratic mean from pointwise
derivatives of square-root densities.

* **Mean value inequality on a symmetric interval** (`abs_sub_le_mul_abs_of_hasDerivAt`): if
  $F$ is differentiable on $(-\varepsilon, \varepsilon)$ with $|F'| \le C$ there, then
  $|F(t) - F(0)| \le C\,|t|$ for $|t| < \varepsilon$.
* **Square root versus logarithm** (`sqrt_deriv_eq_half_mul_sqrt`): if $q \ge 0$ near $0$ and
  $t \mapsto \sqrt{q(t)}$ has derivative $s$ at $0$, then $s = \tfrac{\ell}{2}\sqrt{q(0)}$,
  where $\ell$ is the derivative of $t \mapsto \log q(t)$ at $0$ when $q(0) > 0$; when
  $q(0) = 0$ the point $0$ is a minimum of $\sqrt q$, so $s = 0$. In statistical language: the
  derivative of the root density is half the score times the root density.
* **Dominated convergence in $L^2$ along a filter** (`tendsto_eLpNorm_two_zero_of_dominated`):
  if $|F_i| \le G$ eventually with $G \in L^2(\mu)$ and $F_i \to 0$ almost everywhere along a
  countably generated filter, then $\|F_i\|_{L^2(\mu)} \to 0$.
* **Jensen's inequality on $[0, 1]$** (`sq_intervalIntegral_le`): $(\int_0^1 h)^2 \le
  \int_0^1 h^2$ for continuous $h$ (used to average the root-density derivative along a segment
  in the proof of van der Vaart's Lemma 7.6).

## References

* A. W. van der Vaart, *Asymptotic Statistics*, Cambridge University Press, 1998, §7.2 (the
  identity $\dot s_\theta = \tfrac12 \dot\ell_\theta s_\theta$ for the root density
  $s_\theta = \sqrt{p_\theta}$ used in the proof of Lemma 7.6).
-/

open MeasureTheory Filter Topology
open scoped ENNReal

namespace AsymptoticStatistics.ForMathlib

/-- **Mean value inequality on a symmetric interval.** If `F` has derivative `F' u` at every
`|u| < ε` and `|F' u| ≤ C` there, then `|F t - F 0| ≤ C * |t|` for every `|t| < ε`. -/
theorem abs_sub_le_mul_abs_of_hasDerivAt {F F' : ℝ → ℝ} {ε C t : ℝ}
    (hF : ∀ u, |u| < ε → HasDerivAt F (F' u) u) (hC : ∀ u, |u| < ε → |F' u| ≤ C)
    (ht : |t| < ε) : |F t - F 0| ≤ C * |t| := by
  have hmem : ∀ u : ℝ, u ∈ Metric.ball (0 : ℝ) ε ↔ |u| < ε := fun u ↦ by
    rw [Metric.mem_ball, Real.dist_eq, sub_zero]
  have h0 : |(0 : ℝ)| < ε := by
    rw [abs_zero]
    exact (abs_nonneg t).trans_lt ht
  have key := (convex_ball (0 : ℝ) ε).norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := F) (f' := F') (C := C) (fun u hu ↦ (hF u ((hmem u).1 hu)).hasDerivWithinAt)
    (fun u hu ↦ by rw [Real.norm_eq_abs]; exact hC u ((hmem u).1 hu))
    ((hmem 0).2 h0) ((hmem t).2 ht)
  rwa [Real.norm_eq_abs, Real.norm_eq_abs, sub_zero] at key

/-- **Derivative of a square root versus derivative of a logarithm.** Let `q ≥ 0` near `0` and
let `t ↦ √(q t)` have derivative `s` at `0`. If `t ↦ log (q t)` has derivative `ℓ` at `0`
whenever `q 0 > 0`, then `s = ℓ / 2 * √(q 0)`. (When `q 0 = 0`, `0` is a minimum of `√q`, so
`s = 0`.) -/
theorem sqrt_deriv_eq_half_mul_sqrt {q : ℝ → ℝ} {s ℓ : ℝ} (hq : ∀ᶠ t in 𝓝 0, 0 ≤ q t)
    (hs : HasDerivAt (fun t ↦ √(q t)) s 0)
    (hlog : 0 < q 0 → HasDerivAt (fun t ↦ Real.log (q t)) ℓ 0) :
    s = ℓ / 2 * √(q 0) := by
  rcases hq.self_of_nhds.lt_or_eq with hpos | hzero
  · have hsq : √(q 0) ≠ 0 := (Real.sqrt_pos.2 hpos).ne'
    have h2 : HasDerivAt (fun t ↦ Real.log (q t)) (2 * (s / √(q 0))) 0 := by
      refine ((hs.log hsq).const_mul 2).congr_of_eventuallyEq ?_
      filter_upwards [hq] with t ht
      rw [Real.log_sqrt ht]
      ring
    have h3 : 2 * (s / √(q 0)) / 2 * √(q 0) = s := by
      field_simp
    rw [(hlog hpos).unique h2, h3]
  · have hmin : IsLocalMin (fun t ↦ √(q t)) 0 := Filter.Eventually.of_forall fun t ↦ by
      dsimp only
      rw [← hzero, Real.sqrt_zero]
      exact Real.sqrt_nonneg _
    rw [hmin.hasDerivAt_eq_zero hs, ← hzero, Real.sqrt_zero, mul_zero]

/-- **Dominated convergence in `L²` along a countably generated filter.** If eventually
`|F i| ≤ G` almost everywhere, with `G ∈ L²(μ)`, and `F i → 0` almost everywhere, then
`‖F i‖_{L²(μ)} → 0`. -/
theorem tendsto_eLpNorm_two_zero_of_dominated {α ι : Type*} [MeasurableSpace α]
    {μ : Measure α} {l : Filter ι} [l.IsCountablyGenerated] {F : ι → α → ℝ} {G : α → ℝ}
    (hG : MemLp G 2 μ) (hF_meas : ∀ᶠ i in l, Measurable (F i))
    (h_bound : ∀ᶠ i in l, ∀ᵐ x ∂μ, |F i x| ≤ G x)
    (h_lim : ∀ᵐ x ∂μ, Tendsto (fun i ↦ F i x) l (𝓝 0)) :
    Tendsto (fun i ↦ eLpNorm (F i) 2 μ) l (𝓝 0) := by
  have h2 : (2 : ℝ≥0∞) ≠ 0 := two_ne_zero
  have h2t : (2 : ℝ≥0∞) ≠ ∞ := ENNReal.ofNat_ne_top
  have hlim' : ∀ᵐ x ∂μ, Tendsto (fun i ↦ ‖F i x‖ₑ ^ (2 : ℝ)) l (𝓝 0) := by
    filter_upwards [h_lim] with x hx
    have h1 : Tendsto (fun i ↦ ‖F i x‖ₑ) l (𝓝 0) := by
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
  have hint : Tendsto (fun i ↦ ∫⁻ x, ‖F i x‖ₑ ^ (2 : ℝ) ∂μ) l (𝓝 0) := by
    have key := tendsto_lintegral_filter_of_dominated_convergence (μ := μ)
      (F := fun i x ↦ ‖F i x‖ₑ ^ (2 : ℝ)) (f := fun _ ↦ 0) (fun x ↦ ‖G x‖ₑ ^ (2 : ℝ))
      (hF_meas.mono fun i hi ↦ hi.enorm.pow_const _) hbd hfin hlim'
    rwa [lintegral_zero] at key
  have hc : Tendsto (fun y : ℝ≥0∞ ↦ y ^ (1 / (2 : ℝ))) (𝓝 0) (𝓝 0) := by
    have := (ENNReal.continuous_rpow_const (y := 1 / (2 : ℝ))).tendsto 0
    rwa [ENNReal.zero_rpow_of_pos (y := 1 / 2) (by norm_num)] at this
  refine (hc.comp hint).congr fun i ↦ ?_
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal h2 h2t, ENNReal.toReal_ofNat]
  rfl

/-- **Jensen's inequality on `[0, 1]`** for a continuous function:
`(∫₀¹ h)² ≤ ∫₀¹ h²`. -/
theorem sq_intervalIntegral_le {h : ℝ → ℝ} (hc : ContinuousOn h (Set.Icc 0 1)) :
    (∫ s in (0 : ℝ)..1, h s) ^ 2 ≤ ∫ s in (0 : ℝ)..1, h s ^ 2 := by
  have hi : IntervalIntegrable h MeasureTheory.volume 0 1 :=
    hc.intervalIntegrable_of_Icc zero_le_one
  have hi2 : IntervalIntegrable (fun s ↦ h s ^ 2) MeasureTheory.volume 0 1 :=
    (hc.pow 2).intervalIntegrable_of_Icc zero_le_one
  obtain ⟨m, hm⟩ : ∃ m, m = ∫ s in (0 : ℝ)..1, h s := ⟨_, rfl⟩
  have h0 : 0 ≤ ∫ s in (0 : ℝ)..1, (h s - m) ^ 2 :=
    intervalIntegral.integral_nonneg zero_le_one fun s _ ↦ sq_nonneg _
  have e : ∫ s in (0 : ℝ)..1, (h s - m) ^ 2 = (∫ s in (0 : ℝ)..1, h s ^ 2) - m ^ 2 := by
    have hpt : ∀ s, (h s - m) ^ 2 = (h s ^ 2 - 2 * m * h s) + m ^ 2 := fun s ↦ by ring
    simp_rw [hpt]
    rw [intervalIntegral.integral_add (hi2.sub (hi.const_mul _)) intervalIntegrable_const,
      intervalIntegral.integral_sub hi2 (hi.const_mul _), intervalIntegral.integral_const_mul,
      intervalIntegral.integral_const, ← hm, sub_zero, one_smul]
    ring
  rw [← hm]
  linarith

end AsymptoticStatistics.ForMathlib
