import AutoEIF.CoordinateDensityBridge
import AutoEIF.FixedSelectedMeanPath

/-!
# A moving density-ratio source equals a fixed external-measure source

An original source may weight a conditional ratio by the relative density of a
FIXED external coordinate law against the ARGUMENT law's coordinate marginal,
and then integrate under the argument law itself. The argument law therefore
occurs three times: in the weight's denominator, in both conditional moments,
and as the outer measure. This file proves that such a source equals the SAME
conditional ratio integrated against the fixed external measure, at every
argument law separately, and then composes that identity with the
fixed-external-measure derivative of `AutoEIF.FixedSelectedMeanPath`.

What makes the identity possible is that the conditional ratio is measurable
with respect to the coordinate sigma algebra, so the outer measure only ever
sees the coordinate. The weight's moving denominator cancels the moving
coordinate marginal of the outer measure exactly. Nothing cancels if the
integrand is not coordinate measurable: `integral_subAlgebraDensity_mul` is
FALSE without `hphi`, and a two-point fibre already refutes it.

Scope. Every coordinate fibre may be null; no fibre, cell or singleton mass
appears in any hypothesis, and the coordinate type carries no finiteness,
countability or singleton-measurability assumption. The identity is therefore
NOT the finite-sum route, and it is not obtained by specialising one. What is
assumed is absolute continuity of the coordinate pushforwards, sigma
finiteness of the external pushforward, and nothing else about the coordinate.

Lean's integrals and division are total, so the sigma-finiteness hypothesis is
load bearing rather than decorative: where a relative density is infinite,
`ENNReal.toReal` silently returns zero and the identity would be false, not
vacuous. The `≠ ∞` transport below is what excludes that.

This is a change-of-measure identity and a composition. It is NOT a candidate,
an influence function, an efficiency claim, an L2 statement, a tangent space
statement or a lift construction. In
particular no theorem here constructs an external measure on the observation
space from an external law on the coordinate space: the external measure is an
input.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath
open AutoEIF.CoordinateDensityBridge

namespace AutoEIF.ContinuousFixedReferenceSource

variable {Ω C : Type*} {m₀ : MeasurableSpace Ω} [mC : MeasurableSpace C]

/-! ## The change-of-measure identity on a sub-sigma algebra -/

/-- Change of measure against a relative density that lives on a sub-sigma
algebra. The integrand must be measurable for that sub-sigma algebra; the
hypothesis is not cosmetic, since the two measures may disagree completely
inside a single fibre. -/
theorem integral_subAlgebraDensity_mul {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P Q : Measure[m₀] Ω) (w : Ω → ℝ≥0∞) (hw : Measurable[m] w)
    (hwfin : ∀ᵐ ω ∂(P.trim hm), w ω < ∞)
    (hQ : Q.trim hm = (P.trim hm).withDensity w)
    (φ : Ω → ℝ) (hφ : StronglyMeasurable[m] φ) :
    ∫ ω, φ ω ∂Q = ∫ ω, (w ω).toReal * φ ω ∂P := by
  have hwr : StronglyMeasurable[m] (fun ω => (w ω).toReal) :=
    hw.ennreal_toReal.stronglyMeasurable
  have hprod : StronglyMeasurable[m] (fun ω => (w ω).toReal * φ ω) := hwr.mul hφ
  have hstep : (∫ ω, (w ω).toReal • φ ω ∂(P.trim hm))
      = ∫ ω, (w ω).toReal * φ ω ∂(P.trim hm) := by
    simp only [smul_eq_mul]
  rw [integral_trim hm hφ, hQ,
    integral_withDensity_eq_integral_toReal_smul hw hwfin φ, hstep]
  exact (integral_trim hm hprod).symm

/-! ## The coordinate instance -/

/-- The relative density of a fixed external measure against the argument law,
read through a coordinate. Only the two coordinate pushforwards enter. -/
noncomputable def coordinateDensityRatio (X : Ω → C) (P Q : Measure[m₀] Ω) :
    Ω → ℝ :=
  fun ω => (((Q.map X).rnDeriv (P.map X)) (X ω)).toReal

/-- The relative density is measurable for the coordinate sigma algebra, which
is what lets it pass through the change of measure above. The coordinate is an
explicit argument: it is not determined by the conclusion's elaboration order
at every call site. -/
theorem measurable_coordinateDensityRatio_ennreal (X : Ω → C)
    (P Q : Measure[m₀] Ω) :
    Measurable[MeasurableSpace.comap X mC]
      (fun ω => ((Q.map X).rnDeriv (P.map X)) (X ω)) :=
  measurable_comp_comap _ (Measure.measurable_rnDeriv _ _)

/-- Change of measure through a coordinate. The weight is the actual
Radon--Nikodym derivative of the coordinate pushforwards, not a posited
density, and the hypothesis is coordinate absolute continuity only. -/
theorem integral_coordinateDensityRatio_mul {X : Ω → C} (hX : Measurable[m₀] X)
    (P Q : Measure[m₀] Ω) [SigmaFinite (Q.map X)] [SigmaFinite (P.map X)]
    [SigmaFinite (P.trim (comap_le hX))]
    (hQP : Q.map X ≪ P.map X) (φ : Ω → ℝ)
    (hφ : StronglyMeasurable[MeasurableSpace.comap X mC] φ) :
    ∫ ω, φ ω ∂Q = ∫ ω, coordinateDensityRatio X P Q ω * φ ω ∂P := by
  have hgm : Measurable ((Q.map X).rnDeriv (P.map X)) :=
    Measure.measurable_rnDeriv _ _
  have hp : MeasurableSet {c : C | ((Q.map X).rnDeriv (P.map X)) c ≠ ∞} :=
    hgm (measurableSet_singleton (⊤ : ℝ≥0∞)).compl
  have hne : ∀ᵐ ω ∂(P.trim (comap_le hX)),
      ((Q.map X).rnDeriv (P.map X)) (X ω) ≠ ∞ :=
    (ae_map_iff_ae_trim hX
      (p := fun c => ((Q.map X).rnDeriv (P.map X)) c ≠ ∞) hp).1
      (Measure.rnDeriv_ne_top (Q.map X) (P.map X))
  have hwfin : ∀ᵐ ω ∂(P.trim (comap_le hX)),
      ((Q.map X).rnDeriv (P.map X)) (X ω) < ∞ := by
    filter_upwards [hne] with ω hω
    exact lt_top_iff_ne_top.mpr hω
  exact integral_subAlgebraDensity_mul (comap_le hX) P Q
    (fun ω => ((Q.map X).rnDeriv (P.map X)) (X ω))
    (measurable_coordinateDensityRatio_ennreal X P Q) hwfin
    (trim_eq_withDensity_map_rnDeriv hX P Q hQP) φ hφ

/-! ## The two sources -/

/-- The literal moving density-ratio source. The argument law `P` appears in
the weight's denominator, in both conditional moments, and as the outer
measure; the fixed external measure `Q` appears only through the relative
density of its coordinate pushforward. -/
noncomputable def densityRatioSelectedSource (X : Ω → C) (I g : Ω → ℝ)
    (Q P : Measure[m₀] Ω) : ℝ :=
  ∫ ω, coordinateDensityRatio X P Q ω *
    ((P[fun x => I x * g x | MeasurableSpace.comap X mC]) ω /
      (P[I | MeasurableSpace.comap X mC]) ω) ∂P

/-- The fixed external-measure source: the same conditional ratio, integrated
against the fixed measure. The argument law survives only inside the
conditional moments. -/
noncomputable def fixedExternalSelectedSource (X : Ω → C) (I g : Ω → ℝ)
    (Q P : Measure[m₀] Ω) : ℝ :=
  ∫ ω, ((P[fun x => I x * g x | MeasurableSpace.comap X mC]) ω /
    (P[I | MeasurableSpace.comap X mC]) ω) ∂Q

/-- The conditional ratio is coordinate measurable. Division is total, so no
positivity of the denominator is needed for measurability. -/
theorem stronglyMeasurable_condExpRatio (P : Measure[m₀] Ω) (X : Ω → C)
    (I g : Ω → ℝ) :
    StronglyMeasurable[MeasurableSpace.comap X mC]
      (fun ω => (P[fun x => I x * g x | MeasurableSpace.comap X mC]) ω /
        (P[I | MeasurableSpace.comap X mC]) ω) :=
  ((stronglyMeasurable_condExp (m := MeasurableSpace.comap X mC) (μ := P)
      (f := fun x => I x * g x)).measurable.div
    (stronglyMeasurable_condExp (m := MeasurableSpace.comap X mC) (μ := P)
      (f := I)).measurable).stronglyMeasurable

/-- **The change-of-measure identity.** At each argument law, the moving density-ratio
source equals the fixed external-measure source. No fibre carries mass in any
hypothesis. -/
theorem densityRatioSelectedSource_eq_fixedExternal {X : Ω → C}
    (hX : Measurable[m₀] X) (P Q : Measure[m₀] Ω)
    [SigmaFinite (Q.map X)] [SigmaFinite (P.map X)]
    [SigmaFinite (P.trim (comap_le hX))]
    (hQP : Q.map X ≪ P.map X) (I g : Ω → ℝ) :
    densityRatioSelectedSource X I g Q P = fixedExternalSelectedSource X I g Q P :=
  (integral_coordinateDensityRatio_mul hX P Q hQP _
    (stronglyMeasurable_condExpRatio P X I g)).symm

/-! ## Composition with the fixed-external-measure derivative -/

/-- The moving density-ratio source is differentiable along a bounded affine
path, with the rate of the fixed external-measure source. The argument law
moves in all three of its occurrences.

Everything beyond the change of measure is quoted from the fixed
external-measure derivative (`AutoEIF.FixedSelectedMeanPath`); this theorem adds no derivative content of its
own. The selector bound, the uniform conditional overlap `ε ≤ P[I | σ(X)]`
`Q`-almost everywhere, and the envelope integrability are that theorem's
hypotheses, carried through unchanged. The overlap hypothesis is a bound on a
CONDITIONAL expectation, not on any fibre's mass. -/
theorem hasDerivAt_densityRatioSelectedSource_affine {X : Ω → C}
    (hX : Measurable[m₀] X) (P Q : Measure[m₀] Ω) [IsProbabilityMeasure P]
    [SigmaFinite (Q.map X)] (hQP : Q ≪ P) (I g s : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hH : Integrable (P[fun ω => |I ω * g ω| | MeasurableSpace.comap X mC]) Q)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hD : ∀ᵐ ω ∂Q, ε ≤ (P[I | MeasurableSpace.comap X mC]) ω)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    HasDerivAt
      (fun t : ℝ => densityRatioSelectedSource X I g Q (affinePath P s t))
      (∫ ω,
        (P[fun ω => I ω * g ω * s ω | MeasurableSpace.comap X mC]) ω /
            (P[I | MeasurableSpace.comap X mC]) ω
          - (P[fun ω => I ω * g ω | MeasurableSpace.comap X mC]) ω *
              (P[fun ω => I ω * s ω | MeasurableSpace.comap X mC]) ω /
            ((P[I | MeasurableSpace.comap X mC]) ω) ^ 2 ∂Q) 0 := by
  have hfixed : HasDerivAt
      (fun t : ℝ => ∫ ω,
        (((affinePath P s t)[fun x => I x * g x |
            MeasurableSpace.comap X mC]) ω)
          / (((affinePath P s t)[I | MeasurableSpace.comap X mC]) ω) ∂Q)
      (∫ ω,
        (P[fun ω => I ω * g ω * s ω | MeasurableSpace.comap X mC]) ω /
            (P[I | MeasurableSpace.comap X mC]) ω
          - (P[fun ω => I ω * g ω | MeasurableSpace.comap X mC]) ω *
              (P[fun ω => I ω * s ω | MeasurableSpace.comap X mC]) ω /
            ((P[I | MeasurableSpace.comap X mC]) ω) ^ 2 ∂Q) 0 :=
    FixedSelectedMeanPath.hasDerivAt_fixedSelectedMean_affine (comap_le hX) P Q
      hQP I g s hI hIb hIg hH hε hM hD hs hsb hsmean
  refine hfixed.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)]
    with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  haveI : IsFiniteMeasure (affinePath P s t) :=
    isFiniteMeasure_affinePath P s hsb t
  haveI : IsFiniteMeasure ((affinePath P s t).map X) :=
    Measure.isFiniteMeasure_map (affinePath P s t) X
  haveI : IsFiniteMeasure ((affinePath P s t).trim (comap_le hX)) :=
    isFiniteMeasure_trim (comap_le hX)
  have hac : Q.map X ≪ (affinePath P s t).map X :=
    (hQP.trans (affinePath_reverse_ac P hs hM hsb ht')).map hX
  simpa only [fixedExternalSelectedSource] using
    densityRatioSelectedSource_eq_fixedExternal hX (affinePath P s t) Q hac I g

#print axioms integral_subAlgebraDensity_mul
#print axioms measurable_coordinateDensityRatio_ennreal
#print axioms integral_coordinateDensityRatio_mul
#print axioms stronglyMeasurable_condExpRatio
#print axioms densityRatioSelectedSource_eq_fixedExternal
#print axioms hasDerivAt_densityRatioSelectedSource_affine

end AutoEIF.ContinuousFixedReferenceSource
