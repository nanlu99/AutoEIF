import Mathlib.MeasureTheory.Integral.Lebesgue.Add
import Mathlib.MeasureTheory.Integral.Lebesgue.Countable
import Mathlib.Topology.Instances.ENNReal.Lemmas
import Mathlib.Order.Filter.CountableInter
import Mathlib.MeasureTheory.Function.LpSeminorm.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity

/-!
# The Riesz–Scheffé lemma in `L²`

If real functions $F_i$ converge to $f$ almost everywhere and their $L^2(\mu)$ norms converge to
the (finite) $L^2(\mu)$ norm of $f$, then $F_i \to f$ in $L^2(\mu)$:
$$ F_i \to f \ \mu\text{-a.e.}, \quad \int F_i^2 \, d\mu \to \int f^2 \, d\mu < \infty
  \quad\Longrightarrow\quad \int (F_i - f)^2 \, d\mu \to 0 . $$
The proof is Fatou's lemma applied to $(F_i + f)^2$, combined with the parallelogram identity
$(F_i - f)^2 + (F_i + f)^2 = 2 F_i^2 + 2 f^2$. No finiteness of $\mu$ is needed.

This is the step in the proof of van der Vaart (1998), Lemma 7.6, that turns pointwise continuity
of the root-density derivative and continuity of the Fisher information into continuity in
$L^2(\mu)$ (there it is quoted as a consequence of Proposition 2.29).

## Main statements

* `AsymptoticStatistics.ForMathlib.tendsto_lintegral_sq_sub_of_tendsto_lintegral_sq`: the lemma
  along any countably generated filter, in `lintegral` form.
* `AsymptoticStatistics.ForMathlib.tendsto_eLpNorm_two_zero_of_tendsto_lintegral_sq`: the
  translation of `∫ F i² → 0` into `‖F i‖_{L²(μ)} → 0`.

## References

* A. W. van der Vaart, *Asymptotic Statistics*, Cambridge University Press, 1998, Proposition
  2.29 and the proof of Lemma 7.6.
* F. Riesz, *Sur la convergence en moyenne*, Acta Sci. Math. (Szeged) 4 (1928); H. Scheffé, *A
  useful convergence theorem for probability distributions*, Ann. Math. Statist. 18 (1947).
-/

open MeasureTheory Filter Topology
open scoped ENNReal

namespace AsymptoticStatistics.ForMathlib

variable {α : Type*} [MeasurableSpace α] {μ : Measure α}

/-- The parallelogram identity in `ℝ≥0∞`-form:
`ofReal ((a - b)²) + ofReal ((a + b)²) = 2 ofReal (a²) + 2 ofReal (b²)`. -/
theorem ofReal_sq_sub_add_ofReal_sq_add (a b : ℝ) :
    ENNReal.ofReal ((a - b) ^ 2) + ENNReal.ofReal ((a + b) ^ 2)
      = 2 * ENNReal.ofReal (a ^ 2) + 2 * ENNReal.ofReal (b ^ 2) := by
  rw [← ENNReal.ofReal_add (sq_nonneg _) (sq_nonneg _), ← ENNReal.ofReal_ofNat 2,
    ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by norm_num),
    ← ENNReal.ofReal_add (by positivity) (by positivity)]
  congr 1
  ring

/-- The Riesz–Scheffé lemma in `L²` for sequences with measurable terms. -/
theorem tendsto_lintegral_sq_sub_of_tendsto_lintegral_sq_nat {F : ℕ → α → ℝ} {f : α → ℝ}
    (hF : ∀ n, Measurable (F n)) (hf : Measurable f)
    (h_lim : ∀ᵐ x ∂μ, Tendsto (fun n ↦ F n x) atTop (𝓝 (f x)))
    (h_norm : Tendsto (fun n ↦ ∫⁻ x, ENNReal.ofReal (F n x ^ 2) ∂μ) atTop
      (𝓝 (∫⁻ x, ENNReal.ofReal (f x ^ 2) ∂μ)))
    (h_fin : ∫⁻ x, ENNReal.ofReal (f x ^ 2) ∂μ ≠ ∞) :
    Tendsto (fun n ↦ ∫⁻ x, ENNReal.ofReal ((F n x - f x) ^ 2) ∂μ) atTop (𝓝 0) := by
  obtain ⟨d, hd⟩ : ∃ d, d = ∫⁻ x, ENNReal.ofReal (f x ^ 2) ∂μ := ⟨_, rfl⟩
  rw [← hd] at h_norm h_fin
  have hmS : ∀ n, Measurable fun x ↦ ENNReal.ofReal ((F n x - f x) ^ 2) := fun n ↦
    (((hF n).sub hf).pow_const 2).ennreal_ofReal
  have hmA : ∀ n, Measurable fun x ↦ ENNReal.ofReal ((F n x + f x) ^ 2) := fun n ↦
    (((hF n).add hf).pow_const 2).ennreal_ofReal
  have hmF : ∀ n, Measurable fun x ↦ ENNReal.ofReal (F n x ^ 2) := fun n ↦
    ((hF n).pow_const 2).ennreal_ofReal
  have hmf : Measurable fun x ↦ ENNReal.ofReal (f x ^ 2) := (hf.pow_const 2).ennreal_ofReal
  -- the parallelogram identity, integrated
  have hsum : ∀ n, ∫⁻ x, ENNReal.ofReal ((F n x - f x) ^ 2) ∂μ
      + ∫⁻ x, ENNReal.ofReal ((F n x + f x) ^ 2) ∂μ
      = 2 * ∫⁻ x, ENNReal.ofReal (F n x ^ 2) ∂μ + 2 * d := by
    intro n
    rw [← lintegral_add_left (hmS n), hd, ← lintegral_const_mul _ (hmF n),
      ← lintegral_const_mul _ hmf, ← lintegral_add_left ((hmF n).const_mul _)]
    exact lintegral_congr fun x ↦ ofReal_sq_sub_add_ofReal_sq_add _ _
  -- Fatou for `(F n + f)²`
  have hfatou : 4 * d ≤ liminf (fun n ↦ ∫⁻ x, ENNReal.ofReal ((F n x + f x) ^ 2) ∂μ) atTop := by
    have hpt : ∀ᵐ x ∂μ, liminf (fun n ↦ ENNReal.ofReal ((F n x + f x) ^ 2)) atTop
        = 4 * ENNReal.ofReal (f x ^ 2) := by
      filter_upwards [h_lim] with x hx
      have h1 : Tendsto (fun n ↦ ENNReal.ofReal ((F n x + f x) ^ 2)) atTop
          (𝓝 (ENNReal.ofReal ((f x + f x) ^ 2))) :=
        ENNReal.tendsto_ofReal (((hx.add tendsto_const_nhds).pow 2))
      rw [h1.liminf_eq, ← ENNReal.ofReal_ofNat 4, ← ENNReal.ofReal_mul (by norm_num)]
      congr 1
      ring
    calc 4 * d = ∫⁻ x, liminf (fun n ↦ ENNReal.ofReal ((F n x + f x) ^ 2)) atTop ∂μ := by
          rw [lintegral_congr_ae hpt, lintegral_const_mul _ hmf, hd]
      _ ≤ liminf (fun n ↦ ∫⁻ x, ENNReal.ofReal ((F n x + f x) ^ 2) ∂μ) atTop :=
          lintegral_liminf_le hmA
  -- the bound `∫ (F n + f)² ≤ 2 ∫ F n² + 2 d`, and its limit
  have hlim2 : Tendsto (fun n ↦ 2 * ∫⁻ x, ENNReal.ofReal (F n x ^ 2) ∂μ + 2 * d) atTop
      (𝓝 (4 * d)) := by
    have := (ENNReal.Tendsto.const_mul (a := (2 : ℝ≥0∞)) h_norm
      (Or.inr ENNReal.ofNat_ne_top)).add_const (2 * d)
    rwa [← add_mul, show (2 : ℝ≥0∞) + 2 = 4 by norm_num] at this
  have hle : ∀ n, ∫⁻ x, ENNReal.ofReal ((F n x + f x) ^ 2) ∂μ
      ≤ 2 * ∫⁻ x, ENNReal.ofReal (F n x ^ 2) ∂μ + 2 * d := fun n ↦ by
    rw [← hsum n]
    exact le_add_self
  have hB : Tendsto (fun n ↦ ∫⁻ x, ENNReal.ofReal ((F n x + f x) ^ 2) ∂μ) atTop (𝓝 (4 * d)) :=
    tendsto_of_le_liminf_of_limsup_le hfatou
      ((limsup_le_limsup (Eventually.of_forall hle)).trans hlim2.limsup_eq.le)
  have h4 : 4 * d ≠ ∞ := ENNReal.mul_ne_top ENNReal.ofNat_ne_top h_fin
  -- `∫ (F n - f)² = (2 ∫ F n² + 2 d) - ∫ (F n + f)²` once `∫ F n²` is finite
  have hfinev : ∀ᶠ n in atTop, ∫⁻ x, ENNReal.ofReal (F n x ^ 2) ∂μ ≠ ∞ :=
    h_norm.eventually (eventually_ne_nhds h_fin)
  have heq : ∀ᶠ n in atTop, (2 * ∫⁻ x, ENNReal.ofReal (F n x ^ 2) ∂μ + 2 * d)
      - ∫⁻ x, ENNReal.ofReal ((F n x + f x) ^ 2) ∂μ
      = ∫⁻ x, ENNReal.ofReal ((F n x - f x) ^ 2) ∂μ := by
    filter_upwards [hfinev] with n hn
    have hBn : ∫⁻ x, ENNReal.ofReal ((F n x + f x) ^ 2) ∂μ ≠ ∞ :=
      ne_top_of_le_ne_top (ENNReal.add_ne_top.mpr ⟨ENNReal.mul_ne_top ENNReal.ofNat_ne_top hn,
        ENNReal.mul_ne_top ENNReal.ofNat_ne_top h_fin⟩) (hle n)
    exact (ENNReal.eq_sub_of_add_eq hBn (hsum n)).symm
  have := ENNReal.Tendsto.sub hlim2 hB (Or.inl h4)
  rw [tsub_self] at this
  exact this.congr' heq

/-- **The Riesz–Scheffé lemma in `L²`.** Along a countably generated filter, if `F i → f`
almost everywhere and `∫ F i² → ∫ f² < ∞`, then `∫ (F i − f)² → 0`. -/
theorem tendsto_lintegral_sq_sub_of_tendsto_lintegral_sq {ι : Type*} {l : Filter ι}
    [l.IsCountablyGenerated] {F : ι → α → ℝ} {f : α → ℝ}
    (hF : ∀ᶠ i in l, Measurable (F i)) (hf : Measurable f)
    (h_lim : ∀ᵐ x ∂μ, Tendsto (fun i ↦ F i x) l (𝓝 (f x)))
    (h_norm : Tendsto (fun i ↦ ∫⁻ x, ENNReal.ofReal (F i x ^ 2) ∂μ) l
      (𝓝 (∫⁻ x, ENNReal.ofReal (f x ^ 2) ∂μ)))
    (h_fin : ∫⁻ x, ENNReal.ofReal (f x ^ 2) ∂μ ≠ ∞) :
    Tendsto (fun i ↦ ∫⁻ x, ENNReal.ofReal ((F i x - f x) ^ 2) ∂μ) l (𝓝 0) := by
  rw [tendsto_iff_seq_tendsto]
  intro u hu
  obtain ⟨N, hN⟩ := eventually_atTop.mp (hu.eventually hF)
  rw [← tendsto_add_atTop_iff_nat N]
  exact tendsto_lintegral_sq_sub_of_tendsto_lintegral_sq_nat (F := fun n ↦ F (u (n + N)))
    (fun n ↦ hN _ (Nat.le_add_left N n)) hf
    (h_lim.mono fun x hx ↦ (hx.comp hu).comp (tendsto_add_atTop_nat N))
    ((h_norm.comp hu).comp (tendsto_add_atTop_nat N)) h_fin

/-- Convergence of `∫ F i²` to `0` is convergence of `F i` to `0` in `L²(μ)`. -/
theorem tendsto_eLpNorm_two_zero_of_tendsto_lintegral_sq {ι : Type*} {l : Filter ι}
    {F : ι → α → ℝ} (h : Tendsto (fun i ↦ ∫⁻ x, ENNReal.ofReal (F i x ^ 2) ∂μ) l (𝓝 0)) :
    Tendsto (fun i ↦ eLpNorm (F i) 2 μ) l (𝓝 0) := by
  have h2 : (2 : ℝ≥0∞) ≠ 0 := two_ne_zero
  have h2t : (2 : ℝ≥0∞) ≠ ∞ := ENNReal.ofNat_ne_top
  have hc : Tendsto (fun y : ℝ≥0∞ ↦ y ^ (1 / (2 : ℝ))) (𝓝 0) (𝓝 0) := by
    have := (ENNReal.continuous_rpow_const (y := 1 / (2 : ℝ))).tendsto 0
    rwa [ENNReal.zero_rpow_of_pos (y := 1 / 2) (by norm_num)] at this
  refine (hc.comp h).congr fun i ↦ ?_
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal h2 h2t, ENNReal.toReal_ofNat]
  change (∫⁻ x, ENNReal.ofReal (F i x ^ 2) ∂μ) ^ (1 / (2 : ℝ))
    = (∫⁻ x, ‖F i x‖ₑ ^ (2 : ℝ) ∂μ) ^ (1 / (2 : ℝ))
  congr 1
  refine lintegral_congr fun x ↦ ?_
  rw [Real.enorm_eq_ofReal_abs, ENNReal.ofReal_rpow_of_nonneg (abs_nonneg _) (by norm_num),
    Real.rpow_two, sq_abs]

end AsymptoticStatistics.ForMathlib
