import StatLean.AsymptoticStatistics.Core.QMDPath

/-!
# Curves of probability densities

Let $\nu$ be a $\sigma$-finite measure on $\Omega$ and let $(p_t)_{|t| < \varepsilon}$ be a
one-parameter family of probability densities with respect to $\nu$. The associated curve of
probability measures is
$$ t \longmapsto Q_t = p_t \cdot \nu, $$
which is the object to which the quadratic-mean differentiability of a one-dimensional
submodel (van der Vaart 1998, §25.3, Eq. (25.13); `AsymptoticStatistics.Core.QMDPath.QMDPath`)
refers. Because `QMDPath` asks for a probability measure at every real parameter, while a
submodel is usually only defined for small $|t|$, the curve `densityCurve ν p ε` is frozen at
$t = 0$ outside $(-\varepsilon, \varepsilon)$: this changes nothing near $t = 0$, where
differentiability in quadratic mean is decided.

## Main definitions

* `AsymptoticStatistics.Core.QMDPath.clampParam`: the parameter $t$, replaced by $0$ when
  $|t| \ge \varepsilon$.
* `AsymptoticStatistics.Core.QMDPath.densityCurve`: the curve $t \mapsto p_t \cdot \nu$, frozen
  at $t = 0$ outside $(-\varepsilon, \varepsilon)$.

## Main statements

* `isProbabilityMeasure_densityCurve`, `densityCurve_absolutelyContinuous`: the curve consists
  of probability measures dominated by $\nu$.
* `toReal_rnDeriv_densityCurve`: its Radon–Nikodym derivatives with respect to $\nu$ are the
  densities $p_t$, $\nu$-almost everywhere.

## References

* A. W. van der Vaart, *Asymptotic Statistics*, Cambridge University Press, 1998, §25.3,
  Eq. (25.13) (one-dimensional submodels $t \mapsto P_t$ and their densities).
-/

open MeasureTheory

namespace AsymptoticStatistics.Core.QMDPath

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The parameter `t`, frozen at `0` when `|t| ≥ ε`. -/
noncomputable def clampParam (ε t : ℝ) : ℝ := if |t| < ε then t else 0

/-- The frozen parameter stays in `(-ε, ε)`. -/
theorem abs_clampParam_lt {ε : ℝ} (hε : 0 < ε) (t : ℝ) : |clampParam ε t| < ε := by
  unfold clampParam
  split_ifs with h
  · exact h
  · rwa [abs_zero]

/-- Inside `(-ε, ε)` the parameter is not changed. -/
theorem clampParam_of_abs_lt {ε t : ℝ} (h : |t| < ε) : clampParam ε t = t := if_pos h

/-- The parameter `0` is not changed. -/
theorem clampParam_zero {ε : ℝ} (hε : 0 < ε) : clampParam ε 0 = 0 :=
  clampParam_of_abs_lt (by rwa [abs_zero])

/-- **The curve of the densities `p t` with respect to `ν`**, `t ↦ p_t · ν`, frozen at `t = 0`
outside `|t| < ε`. -/
noncomputable def densityCurve (ν : Measure Ω) (p : ℝ → Ω → ℝ) (ε t : ℝ) : Measure Ω :=
  ν.withDensity fun x ↦ ENNReal.ofReal (p (clampParam ε t) x)

/-- Inside `(-ε, ε)` the curve is `p_t · ν`. -/
theorem densityCurve_of_abs_lt (ν : Measure Ω) (p : ℝ → Ω → ℝ) {ε t : ℝ} (h : |t| < ε) :
    densityCurve ν p ε t = ν.withDensity fun x ↦ ENNReal.ofReal (p t x) := by
  rw [densityCurve, clampParam_of_abs_lt h]

/-- At `t = 0` the curve is `p_0 · ν`. -/
theorem densityCurve_zero (ν : Measure Ω) (p : ℝ → Ω → ℝ) {ε : ℝ} (hε : 0 < ε) :
    densityCurve ν p ε 0 = ν.withDensity fun x ↦ ENNReal.ofReal (p 0 x) := by
  rw [densityCurve, clampParam_zero hε]

/-- The curve consists of probability measures when every `p t`, `|t| < ε`, is a probability
density with respect to `ν`. -/
theorem isProbabilityMeasure_densityCurve {ν : Measure Ω} {p : ℝ → Ω → ℝ} {ε : ℝ} (hε : 0 < ε)
    (hp_mass : ∀ t, |t| < ε → ∫⁻ x, ENNReal.ofReal (p t x) ∂ν = 1) (t : ℝ) :
    IsProbabilityMeasure (densityCurve ν p ε t) := by
  constructor
  rw [densityCurve, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
  exact hp_mass _ (abs_clampParam_lt hε t)

/-- The curve is dominated by `ν`. -/
theorem densityCurve_absolutelyContinuous (ν : Measure Ω) (p : ℝ → Ω → ℝ) (ε t : ℝ) :
    densityCurve ν p ε t ≪ ν :=
  withDensity_absolutelyContinuous _ _

/-- The Radon–Nikodym derivative of the curve with respect to `ν` is the density `p_t` (at the
frozen parameter), `ν`-almost everywhere. -/
theorem toReal_rnDeriv_densityCurve {ν : Measure Ω} [SigmaFinite ν] {p : ℝ → Ω → ℝ} {ε : ℝ}
    (hε : 0 < ε) (hp_meas : ∀ t, |t| < ε → Measurable (p t))
    (hp_nonneg : ∀ t, |t| < ε → ∀ x, 0 ≤ p t x) (t : ℝ) :
    ∀ᵐ x ∂ν, ((densityCurve ν p ε t).rnDeriv ν x).toReal = p (clampParam ε t) x := by
  have hm : Measurable fun x ↦ ENNReal.ofReal (p (clampParam ε t) x) :=
    (hp_meas _ (abs_clampParam_lt hε t)).ennreal_ofReal
  filter_upwards [Measure.rnDeriv_withDensity ν hm] with x hx
  rw [densityCurve, hx, ENNReal.toReal_ofReal (hp_nonneg _ (abs_clampParam_lt hε t) x)]

end AsymptoticStatistics.Core.QMDPath
