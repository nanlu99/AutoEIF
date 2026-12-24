/-
ALMOST-EVERYWHERE SIBLING OF THE RESTRICTED-SCORE-SPAN SOURCE DERIVATIVE.

A library lemma, not a certificate.

WHY THIS FILE EXISTS. `AutoEIF.ScoreSpanSourcePath.hasDerivAt_integral_restricted_affine`
requires a POINTWISE bound `∀ ω, |s ω| ≤ M` on the representative of the
selected direction. Nothing in the mathematics needs that: the score enters only
through `P`-integrals and through the density `1 + t·s`, and both are insensitive
to a `P`-null set. This file restates the chain with `∀ᵐ ω ∂P, |s ω| ≤ M`.

WHAT CHANGES IN THE PROOFS. Exactly one step. `PsiDeriv.psiMean_affine` rewrites
`(ENNReal.ofReal (1 + t·s ω)).toReal` to `1 + t·s ω` POINTWISE under the
integral sign (`simp only [this]`), which an a.e. hypothesis cannot license;
`psiMean_affine_ae` below replaces that rewrite with `integral_congr_ae`.
Everything else -- the strict-positivity calculation, the total-mass
computation, `withDensity_apply`, `ofReal_integral_eq_lintegral_ofReal`,
the centring argument, the inner-product/integral bridge and the local
derivative transfer -- survives verbatim, because each already consumes its
positivity fact in the a.e. form `0 ≤ᵐ[P] fun ω => 1 + t * s ω`.

WHAT DOES *NOT* CHANGE. Boundedness itself. This is a weakening from pointwise
to almost-everywhere, not a removal. A law whose declared generator is genuinely
unbounded in `L²` (a Gaussian coordinate, say) satisfies NEITHER hypothesis and
is not covered by this file or by the tracked one. Covering it needs a
truncation/dominated-convergence argument for the affine path, which is a
separate and strictly larger obligation.

`Measurable s` is also retained rather than weakened to `AEMeasurable`:
`affinePath` is defined by `withDensity` on an honest function and the
measurability is used to build the ENNReal density, so weakening it is a
different change. Scope is one hypothesis.
-/
import AutoEIF.PsiDeriv

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.ScoreSpanSourcePathAE

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The pointwise core of `PsiDeriv.affine_density_pos`, stated at ONE point so
that it can be applied under `filter_upwards`. The three-line calculation is the
tracked one, unchanged. -/
theorem density_pos_at {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) {t : ℝ}
    (ht : |t| < 1 / M) {ω : Ω} (hb : |s ω| ≤ M) :
    0 < 1 + t * s ω := by
  have h1 : |t * s ω| < 1 := by
    rw [abs_mul]
    calc |t| * |s ω| ≤ |t| * M := mul_le_mul_of_nonneg_left hb (abs_nonneg t)
      _ < (1 / M) * M := mul_lt_mul_of_pos_right ht hM
      _ = 1 := by field_simp
  have := neg_lt_of_abs_lt h1
  linarith

/-- An almost-everywhere bounded score gives an almost-everywhere nonnegative
affine density on the same interval `|t| < 1/M`. -/
theorem density_nonneg_ae {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ᵐ ω ∂P, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    0 ≤ᵐ[P] fun ω => 1 + t * s ω := by
  filter_upwards [hb] with ω hω
  exact (density_pos_at hM ht hω).le

/-- Probability legality on the admissible interval under an a.e. bound.
The tracked proof already consumed positivity in a.e. form, so only the
construction of `hnn` differs. -/
theorem affinePath_isProbabilityMeasure_ae {P : Measure Ω} [IsProbabilityMeasure P]
    {s : Ω → ℝ} (hs : Measurable s) (hint : Integrable s P)
    (hmean : ∫ ω, s ω ∂P = 0)
    {M : ℝ} (hM : 0 < M) (hb : ∀ᵐ ω ∂P, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) := by
  constructor
  have hnn : 0 ≤ᵐ[P] fun ω => 1 + t * s ω := density_nonneg_ae hM hb ht
  have hintg : Integrable (fun ω => 1 + t * s ω) P :=
    (integrable_const 1).add (hint.const_mul t)
  have hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal
  rw [AutoEIF.PsiDeriv.affinePath, withDensity_apply _ MeasurableSet.univ,
    Measure.restrict_univ]
  rw [← ofReal_integral_eq_lintegral_ofReal hintg hnn]
  rw [integral_add (integrable_const 1) (hint.const_mul t), integral_const_mul,
      hmean]
  simp

/-- `Ψ(P_t) = Ψ(P) + t·⟪Y, s⟫` for a single admissible `t`, under an a.e.
nonnegative density. THIS is the one theorem whose proof genuinely changes:
the tracked version rewrites the `toReal` of the density pointwise under the
integral, which an a.e. hypothesis cannot license, so the rewrite becomes an
`integral_congr_ae`. -/
theorem psiMean_affine_ae (P : Measure Ω) [IsProbabilityMeasure P]
    (Y s : Ω → ℝ) (t : ℝ)
    (hY : Integrable Y P) (hYs : Integrable (fun ω => Y ω * s ω) P)
    (hpos : 0 ≤ᵐ[P] fun ω => 1 + t * s ω)
    (hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω))) :
    AutoEIF.PsiDeriv.psiMean Y (AutoEIF.PsiDeriv.affinePath P s t)
      = AutoEIF.PsiDeriv.psiMean Y P + t * (∫ ω, Y ω * s ω ∂P) := by
  simp only [AutoEIF.PsiDeriv.psiMean, AutoEIF.PsiDeriv.affinePath]
  have hfin : ∀ᵐ ω ∂P, ENNReal.ofReal (1 + t * s ω) < ⊤ :=
    Filter.Eventually.of_forall (fun _ => ENNReal.ofReal_lt_top)
  rw [integral_withDensity_eq_integral_toReal_smul hmeas hfin]
  have hcongr : (∫ ω, (ENNReal.ofReal (1 + t * s ω)).toReal • Y ω ∂P)
      = ∫ ω, (Y ω + t * (Y ω * s ω)) ∂P := by
    refine integral_congr_ae ?_
    filter_upwards [hpos] with ω hω
    rw [smul_eq_mul, ENNReal.toReal_ofReal hω]
    ring
  rw [hcongr, integral_add hY (hYs.const_mul t), integral_const_mul]

/-- The derivative along a.e.-bounded affine paths. The local transfer argument
is the tracked one; only the admissibility fact it feeds is a.e. -/
theorem psiMean_hasDerivAt_affine_ae (P : Measure Ω) [IsProbabilityMeasure P]
    (Y s : Ω → ℝ) {M : ℝ} (hM : 0 < M) (hb : ∀ᵐ ω ∂P, |s ω| ≤ M)
    (hs : Measurable s)
    (hY : Integrable Y P) (hYs : Integrable (fun ω => Y ω * s ω) P) :
    HasDerivAt
      (fun t => AutoEIF.PsiDeriv.psiMean Y (AutoEIF.PsiDeriv.affinePath P s t))
      (∫ ω, Y ω * s ω ∂P) 0 := by
  have hbase : HasDerivAt
      (fun t : ℝ => AutoEIF.PsiDeriv.psiMean Y P + t * (∫ ω, Y ω * s ω ∂P))
      (∫ ω, Y ω * s ω ∂P) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
      (∫ ω, Y ω * s ω ∂P)).const_add (AutoEIF.PsiDeriv.psiMean Y P)
  refine hbase.congr_of_eventuallyEq ?_
  have hball : Metric.ball (0 : ℝ) (1 / M) ∈ nhds (0 : ℝ) :=
    Metric.ball_mem_nhds _ (by positivity)
  filter_upwards [hball] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  exact psiMean_affine_ae P Y s t hY hYs (density_nonneg_ae hM hb ht')
    ((measurable_const.add (measurable_const.mul hs)).ennreal_ofReal)

/-- **The a.e. sibling of the tracked headline.** Same conclusion, same rate,
same probability-legality conjunct; the pointwise bound is weakened to an
almost-everywhere bound.

Surviving steps, named so a reader can check them one by one:
* `hs2` : `MemLp.of_bound` ALREADY takes an a.e. bound, so the tracked call
  merely drops its `Filter.Eventually.of_forall` wrapper;
* `hzero`/`hmean` : the centring argument via `PsiDeriv.inner_toLp_eq_integral`
  is pure a.e. reasoning and is unchanged;
* the rate identification is the same `inner_toLp_eq_integral` rewrite;
* the two downstream facts come from the a.e. siblings above. -/
theorem hasDerivAt_integral_restricted_affine_ae
    (P : Measure Ω) [IsProbabilityMeasure P]
    (f : Ω → ℝ) (hf : MemLp f 2 P)
    (T : Submodule ℝ ↥(L2ZeroMean P)) (g : ↥T)
    (s : Ω → ℝ) {M : ℝ} (hM : 0 < M)
    (hb : ∀ᵐ ω ∂P, |s ω| ≤ M) (hs : Measurable s)
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    HasDerivAt
      (fun t : ℝ => ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (((_root_.innerSL ℝ (hf.toLp f)).comp
        ((L2ZeroMean P).subtypeL.comp T.subtypeL)) g) 0 ∧
    (∀ t : ℝ, |t| < 1 / M →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t)) := by
  have hs2 : MemLp s 2 P :=
    MemLp.of_bound hs.aestronglyMeasurable M
      (by filter_upwards [hb] with ω hω
          simpa only [Real.norm_eq_abs] using hω)
  have hzero : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
    have hmem := (g : ↥(L2ZeroMean P)).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hmean : ∫ ω, s ω ∂P = 0 := by
    change inner ℝ ((memLp_const (1 : ℝ) (μ := P) (p := 2)).toLp
      (fun _ : Ω => (1 : ℝ))) ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 at hzero
    rw [AutoEIF.PsiDeriv.inner_toLp_eq_integral
      (memLp_const (1 : ℝ) (μ := P) (p := 2)) _ hrep] at hzero
    simpa only [one_mul] using hzero
  constructor
  · change HasDerivAt _
      (inner ℝ (hf.toLp f) ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) 0
    rw [AutoEIF.PsiDeriv.inner_toLp_eq_integral hf _ hrep]
    exact psiMean_hasDerivAt_affine_ae P f s hM hb hs
      (hf.integrable (by norm_num)) (hf.integrable_mul hs2)
  · intro t ht
    exact affinePath_isProbabilityMeasure_ae hs
      (hs2.integrable (by norm_num)) hmean hM hb ht

#print axioms hasDerivAt_integral_restricted_affine_ae

end AutoEIF.ScoreSpanSourcePathAE
