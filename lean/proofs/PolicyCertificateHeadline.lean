import AutoEIF.PolicySourceEquivalence
import AutoEIF.TrajectoryRepresenterIdentity

/-!
# The headline: the rendered source's derivative is the compiled representer pairing

This composes the whole chain for the one-stage policy value, from the source an
ENGINE RENDERS to the representer the ENGINE COMPILES:

    HasDerivAt (fun t => renderedSource (affinePath P s t) ν μA S A R pe)
      (∫ ω, hRepr pe fS fSA q g S A R ω * s ω ∂P) 0

Every link is already proved elsewhere and is reused here, not re-derived:

1. `PolicySourceEquivalence.renderedSource_eq_oneStepSource` — the rendered
   source at any argument law IS `oneStepSource` at the engine's own `weight`.
2. `TrajectorySourceDerivative.hasDerivAt_oneStepSource` — that functional has a
   pathwise derivative along an affine tilt.
3. `TrajectorySourceDerivative.oneStepRate_eq_integral_representer` — the rate is
   a pairing against the source integrand plus the stage representer.
4. `TrajectoryRepresenterIdentity.hRepr_eq_sourceIntegrand_add_stageRepresenter`
   — that function IS the engine's compiled representer.

## The applicability hypothesis

`PolicyValueLaw` carries ABSTRACT history sigma-algebras `sS ≤ sSA` with `S`
being `sS`-measurable and `A` being `sSA`-measurable. It does NOT require them to
be the coordinate-generated ones, although its own field documentation says
σ(S, A) "is the intended one". The source-derivative route is stated at the
coordinate comaps, and the two conditional expectations differ when the engine's
histories are strictly larger. So the two equalities are taken as EXPLICIT
hypotheses here. They state the documented intent of `PolicyValueLaw`, and a caller
discharges them by construction.

## What this is and is not

This is the mathematical content of the policy-value certificate's headline conjunct. It is
NOT a certificate: it does not assert that any rendered TEXT is
`renderedSource`, which is a codegen obligation the runner checks, and it binds
no candidate.
-/

open MeasureTheory
open AutoEIF.CondExpPath
open AutoEIF.PolicyValue
open AutoEIF.FinitePolicySourcePath
open AutoEIF.CoordinateDensityBridge
open AutoEIF.TrajectoryCoordinateSource
open AutoEIF.TrajectoryReferenceDensityBridge
open AutoEIF.TrajectorySourceDerivative
open AutoEIF.TrajectoryRepresenterIdentity
open AutoEIF.PolicySourceEquivalence

namespace AutoEIF.PolicyCertificateHeadline

variable {Ω σ α : Type*} {sSA sS m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  [MeasurableSpace σ] {ν : Measure σ} [MeasurableSpace α] {μA : Measure α}
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {fSA : σ → α → ℝ} {fS : σ → ℝ}
  {pe : α → σ → ℝ} {q : σ → α → ℝ} {g : σ → ℝ}

/-- **The rate is the compiled representer paired with the score.** Steps 3 and 4
of the chain, with the source integrand written in the order the derivative
produces it. -/
theorem rate_eq_integral_hRepr_mul
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [IsProbabilityMeasure P]
    -- NO comap hypotheses. This identity holds for the law's ABSTRACT history
    -- sigma-algebras: the proof uses only `h.sS_le`, `h.sSA_le` and the
    -- representer identity. The comap equalities `hSsig`/`hSAsig`
    -- ARE needed, but only downstream in
    -- `hasDerivAt_renderedSource_eq_hRepr_pairing`, to align the library's
    -- comap-stated derivative with the law's abstract histories.
    {s : Ω → ℝ} {M : ℝ} (hM : 0 ≤ M)
    (hsm : AEStronglyMeasurable[m₀] s P) (hsb : ∀ ω, |s ω| ≤ M) :
    ∫ ω, R ω * weight pe fS fSA S A ω * (s ω + stageScore sS sSA P s ω) ∂P
      = ∫ ω, hRepr pe fS fSA q g S A R ω * s ω ∂P := by
  have hJ : Integrable (sourceIntegrand pe fS fSA S A R) P :=
    h.WR_memLp.integrable (by norm_num)
  have hstep := oneStepRate_eq_integral_representer (J := sourceIntegrand pe fS fSA S A R)
    (mB := sS) (mA := sSA) (h.sS_le.trans h.sSA_le) h.sSA_le P hM hJ hsm hsb
  have hrep := hRepr_eq_sourceIntegrand_add_stageRepresenter h
  calc ∫ ω, R ω * weight pe fS fSA S A ω * (s ω + stageScore sS sSA P s ω) ∂P
      = ∫ ω, sourceIntegrand pe fS fSA S A R ω
          * (s ω + stageScore sS sSA P s ω) ∂P := by
        -- the derivative produces `R * W`; the source integrand is `W * R`
        refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
        simp only [sourceIntegrand]
        ring
    _ = ∫ ω, (sourceIntegrand pe fS fSA S A R ω
          + stageRepresenter sS sSA P (sourceIntegrand pe fS fSA S A R) ω) * s ω ∂P := hstep
    _ = ∫ ω, hRepr pe fS fSA q g S A R ω * s ω ∂P := by
        refine integral_congr_ae ?_
        filter_upwards [hrep] with ω hω
        rw [hω]

#print axioms rate_eq_integral_hRepr_mul
/-- **The headline conjunct.** The derivative of the source an engine RENDERS,
along an affine tilt of the baseline, is the pairing of the engine's COMPILED
representer with the score. This is the mathematical content the policy-value
certificate's headline asserts.

The `SFinite` families for the tilted law's pushforwards depend on the path
time, so they are taken as hypotheses quantified over it; they hold on the
admissible window, where the tilt is a finite measure. The positivity and
nonvanishing hypotheses are the ones the engine's own lemmas discharge. -/
theorem hasDerivAt_renderedSource_eq_hRepr_pairing
    (h : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    (hS : Measurable[m₀] S) (hSA : Measurable[m₀] (fun ω => (S ω, A ω)))
    [IsProbabilityMeasure P] [SigmaFinite ν] [SigmaFinite μA]
    [SigmaFinite (P.map S)] [SigmaFinite (P.trim (comap_le hS))]
    [SigmaFinite (P.map (fun ω => (S ω, A ω)))]
    [SigmaFinite (P.trim (comap_le hSA))]
    (hSsig : sS = MeasurableSpace.comap S inferInstance)
    (hSAsig : sSA = MeasurableSpace.comap (fun ω => (S ω, A ω)) inferInstance)
    (s H : Ω → ℝ) {M : ℝ} (hM : 0 < M)
    (hsmeas : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hH : Integrable H P)
    (hRW : ∀ᵐ ω ∂P, |R ω * weight pe fS fSA S A ω| ≤ H ω)
    (hint : ∀ s', Integrable (fun a => fSA s' a) μA)
    (hPrefB : P.map S ≪ ν)
    (hPrefA : P.map (fun ω => (S ω, A ω)) ≪ ν.prod μA)
    (hQBs : ∀ u : ℝ, |u| < 1 / M → SigmaFinite ((affinePath P s u).map S))
    (hQAs : ∀ u : ℝ, |u| < 1 / M →
      SigmaFinite ((affinePath P s u).map (fun ω => (S ω, A ω))))
    (hQBsf : ∀ u : ℝ, |u| < 1 / M → SFinite ((affinePath P s u).map S))
    (hQAsf : ∀ u : ℝ, |u| < 1 / M →
      SFinite ((affinePath P s u).map (fun ω => (S ω, A ω))))
    (hposA : ∀ᵐ ω ∂P,
      referenceDensity (fun ω' => (S ω', A ω')) (ν.prod μA) P ω ≠ 0)
    -- RESTRICTED to the admissible window, and that restriction is load
    -- bearing. Quantified over ALL `u`, this hypothesis is UNSATISFIABLE
    -- whenever the score is measurable with respect to σ(S, A) and not a.e.
    -- zero: `affinePath` tilts by `ENNReal.ofReal (1 + u · s)`, which CLIPS
    -- negatives to zero, so for a mean-zero `s` there is δ > 0 with
    -- P(s > δ) > 0, and at any `u < -1/δ` the tilted coordinate density
    -- vanishes on that positive-measure set. A `∀ u : ℝ` form would therefore
    -- make this theorem VACUOUS for exactly the σ(S)-directions that generate
    -- the `fS · g` term of `hRepr`. `HasDerivAt` at 0 only ever needed a
    -- neighbourhood, and `hasDerivAt_oneStepSource` is already local
    -- (`Metric.ball_mem_nhds (0 : ℝ) (1 / M)`), so nothing is lost.
    (hposQA : ∀ u : ℝ, |u| < 1 / M → ∀ᵐ ω ∂P,
      coordinateDensity (fun ω' => (S ω', A ω')) P (affinePath P s u) ω ≠ 0) :
    HasDerivAt (fun t : ℝ => renderedSource (affinePath P s t) ν μA S A R pe)
      (∫ ω, hRepr pe fS fSA q g S A R ω * s ω ∂P) 0 := by
  have hW : AEStronglyMeasurable[m₀] (weight pe fS fSA S A) P :=
    (h.weight_sm.mono h.sSA_le).aestronglyMeasurable
  have hRm : AEStronglyMeasurable[m₀] R P := h.R_meas
  have hd := hasDerivAt_oneStepSource (comap_le hS) (comap_le hSA) P
    (weight pe fS fSA S A) R s H hM hsmeas hsb hW hRm hH hRW
  have hrate := rate_eq_integral_hRepr_mul h (s := s) hM.le
    hsmeas.stronglyMeasurable.aestronglyMeasurable hsb
  subst hSsig
  subst hSAsig
  rw [hrate] at hd
  refine hd.congr_of_eventuallyEq ?_
  -- Locally, on the admissible window, exactly as `hasDerivAt_oneStepSource`
  -- does. `Filter.Eventually.of_forall` here would demand the congruence at
  -- EVERY `u` and so force the unsatisfiable global form of `hposQA`.
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)]
    with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  haveI := hQBs t ht'
  haveI := hQAs t ht'
  haveI := hQBsf t ht'
  haveI := hQAsf t ht'
  exact renderedSource_eq_oneStepSource h hS hSA (affinePath P s t) hint
    (affinePath_ac P s t) hPrefB hPrefA hposA (hposQA t ht')

#print axioms hasDerivAt_renderedSource_eq_hRepr_pairing


end AutoEIF.PolicyCertificateHeadline
