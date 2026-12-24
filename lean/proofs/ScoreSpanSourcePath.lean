/-
FIXED-KERNEL SOURCE DERIVATIVE ON A DECLARED SCORE SUBSPACE.

The source is the literal functional Q ↦ ∫ f dQ, independently of any
candidate. Its derivative is the restriction of the source kernel's inner
product functional to an arbitrary declared T ≤ L²₀(P). The score function s
is bound to the selected direction g : T by almost-everywhere equality.

The analytic work is the PsiDeriv bounded-affine mean theorem. This
bridge derives the required score integrability and centering, identifies its
rate with the restricted continuous linear functional, and proves local
probability legality. No final derivative or candidate identity is assumed.

MODEL SCOPE: probability legality is not membership in a statistical model.
T is declared geometry; this file proves neither score attainability nor that
the affine paths stay in any independently specified restricted model. It
does not quantify over all QMD paths or establish candidate membership/EIF
status. For the score-span mean, f is the outcome Y and T is its declared centered span.
Other fixed kernels (including Y² when square-integrable) use the same bridge;
their efficient projection remains a separate downstream obligation.
-/
import AutoEIF.PsiDeriv

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.ScoreSpanSourcePath

/-- The original fixed-kernel integral differentiates to its restricted
inner-product functional along a bounded measurable representative of g : T.
The second conjunct asserts probability legality only on the local interval. -/
theorem hasDerivAt_integral_restricted_affine
    {Ω : Type*} [MeasurableSpace Ω]
    (P : Measure Ω) [IsProbabilityMeasure P]
    (f : Ω → ℝ) (hf : MemLp f 2 P)
    (T : Submodule ℝ ↥(L2ZeroMean P)) (g : ↥T)
    (s : Ω → ℝ) {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    HasDerivAt
      (fun t : ℝ => ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (((_root_.innerSL ℝ (hf.toLp f)).comp
        ((L2ZeroMean P).subtypeL.comp T.subtypeL)) g) 0 ∧
    (∀ t : ℝ, |t| < 1 / M →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t)) := by
  have hs2 : MemLp s 2 P :=
    MemLp.of_bound hs.aestronglyMeasurable M
      (Filter.Eventually.of_forall (fun ω => by
        simpa only [Real.norm_eq_abs] using hb ω))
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
    exact AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine P f s hM hb hs
      (hf.integrable (by norm_num)) (hf.integrable_mul hs2)
  · intro t ht
    exact AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hs
      (hs2.integrable (by norm_num)) hmean hM hb ht

#print axioms hasDerivAt_integral_restricted_affine

end AutoEIF.ScoreSpanSourcePath
