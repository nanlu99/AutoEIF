/-
  FROZEN STATEMENT FILE -- AutoEIF end-to-end certificate, case A15_score_span_mean.

  Estimand      : Ψ(P) = E_P[Y]
  Model         : score_span model on the observation (Y): an ABSTRACT set M of laws whose regular
                  one-dimensional submodels through any Q ∈ M have exactly the scores {a (Y − E_Q Y) : a ∈ ℝ};
                  T = closed span{Y − E_P Y} = span of one vector, a PROPER subspace of L²₀(P)
  Default route : representer_spanned_tangent
                  (certificate AutoEIFCertificate_074a0c5213dc.lean, inlined verbatim below)
  StatLean rev  : 0e16c01ad98bfc76110491598c334ce8aec273ee

  Canonical candidate (IR S-expression):
    (+ (* (E (obs Y)) (const -1/1)) (obs Y))
  Candidate hash (SHA-256): 074a0c5213dca05af6f61a9da72a675fd16483bc459914b1bc9aa7c796dca050

  WHAT THIS FILE IS.  The default certificate proves that the candidate φ = Y − E_P Y is the
  efficient influence function of the functional s ↦ ⟪Y, s⟫ on the DECLARED tangent space
  T = span{Y − E_P Y}.  It does not prove (a) that this functional is the derivative of
  Ψ(P) = E_P[Y] along the paths of the model, nor (b) that the model's paths have scores in T,
  nor (c) that the declared T is the model's tangent space.  This file adds, after the default
  certificate and with everything of it kept verbatim:
    * Ψ as a function of the measure (`psiFun`);
    * the model, as an abstract set `M` with the case's score structure (`ScoreSpanAt`);
    * three FROZEN theorems, each proved by `sorry` here:
        `target_derivative`            (bounded affine paths inside the model),
        `target_derivative_regular`    (all L²-differentiable regular submodels inside the model),
        `tangent_eq_pathTangent`       (the declared T IS the model's path tangent space);
    * the joined theorem `joined_certificate`, assembled from the default certificate and the three
      frozen theorems with no further `sorry`, and the type witnesses.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
-- the whole of Mathlib is made available to a later prover (it may not add imports)
import Mathlib

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal

/-! ## Inlined from `lean/proofs/PsiDeriv.lean`

Verbatim (lines of the namespace body up to `inner_toLp_eq_integral`), so this file is self-contained. -/
namespace AutoEIF.PsiDeriv

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The affine path `dP_t/dP = 1 + t·s`, as a measure.

`ENNReal.ofReal` clips negatives to zero, so this definition only means what it
says where `1 + t·s ≥ 0`. Every theorem below therefore carries an explicit
admissibility hypothesis rather than relying on the clipping. -/
noncomputable def affinePath (P : Measure Ω) (s : Ω → ℝ) (t : ℝ) : Measure Ω :=
  P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))

/-- **Ψ for the mean.** `Ψ(P) = ∫ Y dP`, as a function OF THE MEASURE — which is
the thing `representer_for` cannot supply. -/
noncomputable def psiMean (Y : Ω → ℝ) (P : Measure Ω) : ℝ := ∫ ω, Y ω ∂P

/-! ## Why a global-positivity hypothesis is vacuous -/

/-- Requiring `0 ≤ 1 + t·s ω` for EVERY real `t` forces `s ≡ 0`.

Stated as a theorem, not a comment: it is the precise reason a derivative
theorem with that hypothesis establishes nothing, and a test asserts that this
declaration exists. -/
theorem forall_t_pos_forces_zero (s : Ω → ℝ)
    (h : ∀ (t : ℝ) (ω : Ω), 0 ≤ 1 + t * s ω) : ∀ ω, s ω = 0 := by
  intro ω
  by_contra hne
  have := h (-2 / s ω) ω
  rw [div_mul_cancel₀] at this
  · norm_num at this
  · exact hne

/-! ## Local admissibility, which is what a derivative at zero actually needs -/

/-- A bounded score is admissible on a genuine neighbourhood of zero: if
`|s| ≤ M` and `|t| < 1/M` then the density `1 + t·s` is STRICTLY positive.

Strict positivity, not just `≥ 0`, so that nothing downstream depends on
`ENNReal.ofReal`'s clipping behaviour at the boundary. -/
theorem affine_density_pos {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) (ω : Ω) :
    0 < 1 + t * s ω := by
  have h1 : |t * s ω| < 1 := by
    rw [abs_mul]
    calc |t| * |s ω| ≤ |t| * M := mul_le_mul_of_nonneg_left (hb ω) (abs_nonneg t)
      _ < (1 / M) * M := mul_lt_mul_of_pos_right ht hM
      _ = 1 := by field_simp
  have := neg_lt_of_abs_lt h1
  linarith

/-- **The path really is a probability measure** on the admissible interval.

This is the obligation that makes `affinePath` a submodel rather than an
arbitrary signed perturbation: total mass one, for every `t` with `|t| < 1/M`.
It needs the score to be mean-zero, which is what being a score means. -/
theorem affinePath_isProbabilityMeasure {P : Measure Ω} [IsProbabilityMeasure P]
    {s : Ω → ℝ} (hs : Measurable s) (hint : Integrable s P)
    (hmean : ∫ ω, s ω ∂P = 0)
    {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    IsProbabilityMeasure (affinePath P s t) := by
  constructor
  have hnn : 0 ≤ᵐ[P] fun ω => 1 + t * s ω :=
    Filter.Eventually.of_forall (fun ω => (affine_density_pos hM hb ht ω).le)
  have hintg : Integrable (fun ω => 1 + t * s ω) P :=
    (integrable_const 1).add (hint.const_mul t)
  have hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal
  rw [affinePath, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
  rw [← ofReal_integral_eq_lintegral_ofReal hintg hnn]
  rw [integral_add (integrable_const 1) (hint.const_mul t), integral_const_mul,
      hmean]
  simp

/-! ## The path at its base point

Composed derivative rules state the product and quotient rules in terms of the
factors evaluated at the base point: `HasDerivAt.mul` produces `c' * d x + c x *
d'`. For the affine path that base point is `P` itself, but saying so is a
lemma, not an unfolding — `withDensity` has to be collapsed. Every nonlinear
functional below needs it, and needs it in exactly this form, because the
alternative is to leave a moment frozen at a measure that only *looks* like `P`.
-/

/-- `P_0 = P`. The path passes through the base measure. -/
theorem affinePath_zero (P : Measure Ω) (s : Ω → ℝ) : affinePath P s 0 = P := by
  simp [affinePath]

/-- Any moment of the path at `t = 0` is the corresponding moment of `P`.

Stated separately because it is the rewrite that turns a composed derivative's
base-point factors into honest baseline moments. A generated proof that could
not perform this step would have to *assume* the baseline value, that is, freeze
a moment at the baseline instead of differentiating it along the path. -/
theorem psiMean_affinePath_zero (P : Measure Ω) (Y s : Ω → ℝ) :
    psiMean Y (affinePath P s 0) = psiMean Y P := by
  rw [affinePath_zero]

#print axioms affinePath_zero
#print axioms psiMean_affinePath_zero

/-! ## The functional along the path -/

/-- `Ψ(P_t) = Ψ(P) + t·⟪Y, s⟫`, for a single admissible `t`.

The admissibility hypothesis is per-`t` and therefore satisfiable by nonzero
scores — contrast `forall_t_pos_forces_zero`. -/
theorem psiMean_affine (P : Measure Ω) [IsProbabilityMeasure P]
    (Y s : Ω → ℝ) (t : ℝ)
    (hY : Integrable Y P) (hYs : Integrable (fun ω => Y ω * s ω) P)
    (hpos : ∀ ω, 0 ≤ 1 + t * s ω)
    (hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω))) :
    psiMean Y (affinePath P s t)
      = psiMean Y P + t * (∫ ω, Y ω * s ω ∂P) := by
  have hcoe : ∀ ω, (ENNReal.ofReal (1 + t * s ω)).toReal = 1 + t * s ω :=
    fun ω => ENNReal.toReal_ofReal (hpos ω)
  simp only [psiMean, affinePath]
  have hfin : ∀ᵐ ω ∂P, ENNReal.ofReal (1 + t * s ω) < ⊤ :=
    Filter.Eventually.of_forall (fun ω => ENNReal.ofReal_lt_top)
  rw [integral_withDensity_eq_integral_toReal_smul hmeas hfin]
  have : ∀ ω, (ENNReal.ofReal (1 + t * s ω)).toReal • Y ω
      = Y ω + t * (Y ω * s ω) := by
    intro ω; rw [smul_eq_mul, hcoe ω]; ring
  simp only [this]
  rw [integral_add hY (hYs.const_mul t), integral_const_mul]

/-- **The derivative, along bounded affine paths.**

`d/dt Ψ(P_t)|₀ = ⟪Y, s⟫`. The equality with the affine expression holds only on
`|t| < 1/M`, so the proof is local: it transfers the derivative across an
eventual equality on a neighbourhood of zero, rather than claiming a global
identity that would need the vacuous hypothesis.

SCOPE. This is differentiability along ONE path class. It is not
`PathwiseDifferentiableAt`, which quantifies over all QMD paths with score in
the tangent space. -/
theorem psiMean_hasDerivAt_affine (P : Measure Ω) [IsProbabilityMeasure P]
    (Y s : Ω → ℝ) {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s)
    (hY : Integrable Y P) (hYs : Integrable (fun ω => Y ω * s ω) P) :
    HasDerivAt (fun t => psiMean Y (affinePath P s t))
      (∫ ω, Y ω * s ω ∂P) 0 := by
  have hbase : HasDerivAt
      (fun t : ℝ => psiMean Y P + t * (∫ ω, Y ω * s ω ∂P))
      (∫ ω, Y ω * s ω ∂P) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
      (∫ ω, Y ω * s ω ∂P)).const_add (psiMean Y P)
  refine hbase.congr_of_eventuallyEq ?_
  have hball : Metric.ball (0 : ℝ) (1 / M) ∈ nhds (0 : ℝ) :=
    Metric.ball_mem_nhds _ (by positivity)
  filter_upwards [hball] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  exact psiMean_affine P Y s t hY hYs
    (fun ω => (affine_density_pos hM hb ht' ω).le)
    ((measurable_const.add (measurable_const.mul hs)).ennreal_ofReal)

#print axioms forall_t_pos_forces_zero
#print axioms affine_density_pos
#print axioms affinePath_isProbabilityMeasure
#print axioms psiMean_affine
#print axioms psiMean_hasDerivAt_affine

/-! ## From the inner product to the integral

An efficient-influence-function statement is about an INNER PRODUCT in `L²₀(P)`;
the Ψ-derivative above is an INTEGRAL. A certificate whose headline mentions only
the first, while its functional block proves only the second, has two halves that
never meet — and a bridge that never reaches the headline is decorative: deleting
it leaves the headline provable. Without this lemma, a generated `mean`
certificate with the entire `psiFun` block removed still compiles and still
reports only the three standard axioms.

This lemma is the join. It lets a generated headline state its rate as `dψ g`
for the very `dψ` the influence-function clause is about, and discharge that rate
from the Ψ-derivative theorem — so the functional block becomes load-bearing in
the headline's own statement.
-/

/-- `⟪f, y⟫_{L²(P)} = ∫ f·s dP` whenever `s` is a pointwise representative of `y`.

`y` is an a.e.-equivalence class, while `affinePath P s t` needs an honest
function, so the representative is an explicit argument rather than one chosen by
the lemma. That is the whole content: the number the inner product produces and
the number the path differentiates to are the same number. -/
theorem inner_toLp_eq_integral {P : Measure Ω} [IsFiniteMeasure P]
    {f : Ω → ℝ} (hf : MemLp f 2 P) (y : Lp ℝ 2 P) {s : Ω → ℝ}
    (hy : (y : Ω → ℝ) =ᵐ[P] s) :
    inner ℝ (hf.toLp f) y = ∫ ω, f ω * s ω ∂P := by
  rw [MeasureTheory.L2.inner_def]
  apply integral_congr_ae
  filter_upwards [hf.coeFn_toLp, hy] with ω e1 e2
  have hcomm : inner ℝ (((hf.toLp f : Lp ℝ 2 P) : Ω → ℝ) ω) ((y : Ω → ℝ) ω)
      = ((y : Ω → ℝ) ω) * (((hf.toLp f : Lp ℝ 2 P) : Ω → ℝ) ω) := rfl
  rw [hcomm, e1, e2]
  ring

#print axioms inner_toLp_eq_integral



end AutoEIF.PsiDeriv

namespace AutoEIF.Generated

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/
noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P) : CandidateIF P where
  raw := fun ω => (((∫ ω', (Y ω') ∂P) * (-1 : ℝ)) + (Y ω))
  memLp2 := by
    have hform : (fun ω => (((∫ ω', (Y ω') ∂P) * (-1 : ℝ)) + (Y ω)))
        = fun ω => Y ω - ∫ ω', Y ω' ∂P := by
      funext ω; ring
    rw [hform]
    exact hY.sub (memLp_const _)
  mean_zero := by
    have hform : (fun ω => (((∫ ω', (Y ω') ∂P) * (-1 : ℝ)) + (Y ω)))
        = fun ω => Y ω - ∫ ω', Y ω' ∂P := by
      funext ω; ring
    have hint : Integrable Y P := hY.integrable (by norm_num)
    rw [hform, integral_sub hint (integrable_const _)]
    simp

/-- The DECLARED score direction: the model's generator, centred, rendered from
the specification. It never mentions the candidate. -/
noncomputable def gen (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P) : CandidateIF P where
  raw := fun ω => Y ω - ∫ ω', Y ω' ∂P
  memLp2 := hY.sub (memLp_const _)
  mean_zero := by
    have hint : Integrable Y P := hY.integrable (by norm_num)
    rw [integral_sub hint (integrable_const _)]
    simp

/-- The RESTRICTED tangent space declared by the model: the closed span of the
centred generator. A proper subspace of L²₀(P). Built from `gen`, NOT from the
candidate: a span of the candidate would make membership true by definition
and tie the tangent space to the object being certified. -/
noncomputable def T (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P) :
    Submodule ℝ ↥(L2ZeroMean P) :=
  Submodule.span ℝ {(gen P Y hY).toL2ZeroMean}

/-- The candidate IS the declared generator, as an element of L²₀(P). Proved
pointwise; a candidate that is not `Y − E[Y]` fails here. -/
theorem candidate_eq_gen (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P) :
    (candidate P Y hY).toL2ZeroMean = (gen P Y hY).toL2ZeroMean :=
  CandidateIF.toL2ZeroMean_eq_of_aeEq
    (Filter.Eventually.of_forall (fun ω => by simp only [candidate, gen]; ring))

theorem candidate_coe (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P) :
    ((candidate P Y hY).toL2ZeroMean : Lp ℝ 2 P)
      = hY.toLp Y - (∫ ω, Y ω ∂P) • oneL2 P := by
  have h : ((candidate P Y hY).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate P Y hY).memLp2.toLp
          (candidate P Y hY).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate P Y hY).memLp2.coeFn_toLp
  have h2 := hY.coeFn_toLp
  have h3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have h4 := Lp.coeFn_sub (hY.toLp Y)
      ((∫ ω, Y ω ∂P) • oneL2 P)
  have h5 := Lp.coeFn_smul (∫ ω, Y ω ∂P) (oneL2 P)
  filter_upwards [h1, h2, h3, h4, h5] with ω e1 e2 e3 e4 e5
  simp only [e4, e5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [e1, e2]
  simp only [oneL2]
  rw [e3]
  simp only [candidate]
  ring

/-- dψ(g) = ⟪Y, g⟫, built from the ESTIMAND and restricted to T. -/
noncomputable def deriv (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P) :
    ↥(T P Y hY) →L[ℝ] ℝ :=
  (innerSL ℝ (hY.toLp Y)).comp
    ((L2ZeroMean P).subtypeL.comp (T P Y hY).subtypeL)

/-- **AutoEIF certificate (restricted tangent).** Establishes both obligations:
the pathwise-derivative identity on T, and membership φ ∈ T. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P) :
    Pathwise.IsEfficientInfluenceFunction P (T P Y hY)
      (deriv P Y hY)
      (candidate P Y hY).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_membership ?_ ?_
  · intro g
    have hg : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
      have hmem := (g : ↥(L2ZeroMean P)).property
      simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
    have hcoe := candidate_coe P Y hY
    show inner ℝ ((candidate P Y hY).toL2ZeroMean)
        ((g : ↥(L2ZeroMean P))) = _
    rw [show (inner ℝ ((candidate P Y hY).toL2ZeroMean)
          ((g : ↥(L2ZeroMean P))) : ℝ)
          = inner ℝ (((candidate P Y hY).toL2ZeroMean : Lp ℝ 2 P))
              (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
    rw [hcoe, inner_sub_left, real_inner_smul_left]
    simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
      Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
    rw [show (inner ℝ (oneL2 P) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
          = integralL2 P (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
    rw [hg]
    ring
  · -- The obligation a proper subspace carries and ⊤ does not: the
    -- candidate is the declared generator, which spans T.
    rw [candidate_eq_gen P Y hY]
    exact Submodule.mem_span_singleton_self _

#print axioms autoeif_certificate

/-! ## Ψ itself, the model, and the frozen end-to-end statements

Everything from here to the end of the namespace is the end-to-end extension of the default
certificate above.  Nothing above this line was changed.

**The case.**  Observation `O = Y` (real valued), `Ψ(P) = E_P[Y]`.  The model `M` is a set of laws
with `E Y² < ∞` and `Var Y > 0` such that, at every `P ∈ M`, the scores of the regular
one-dimensional submodels through `P` are exactly `{a (Y − E_P Y) : a ∈ ℝ}`.  The tangent space
`span{Y − E_P Y}` is a proper subspace of `L²₀(P)`.

**How the model is formalised.**  The case gives the model only through its score structure (it does
not name a parametric family), so `M` is an ABSTRACT `Set (Measure Ω)` and the score structure is a
hypothesis `ScoreSpanAt M Y P`.  "Regular one-dimensional submodel through `P` with score
`s`" is `RegularSubmodel M P Pt s`: a curve `Pt : ℝ → Measure Ω` of probability measures, all
absolutely continuous w.r.t. `P` and (for small `|t|`) in `M`, with `Pt 0 = P`, whose likelihood
ratio `dP_t/dP` is differentiable in `L²(P)` at `t = 0` with derivative `s`.  This class contains
every bounded affine path `dP_t = (1 + t s) dP` and the exponential-family paths, and is a subclass
of the quadratic-mean-differentiable paths (see NOTES.md for why the full QMD class cannot be used
for the mean without a further hypothesis).
-/

section EndToEnd

open Filter Topology

/-- **Ψ as a function of the MEASURE**: `Ψ(Q) = E_Q[Y] = ∫ Y dQ`.  Written from the estimand of the
specification (`mean` of `Y`), not from the candidate.  The only "nuisance" is the mean itself, and
it is recomputed under `Q` (there is nothing frozen at `P`). -/
noncomputable def psiFun (Q : Measure Ω) (Y : Ω → ℝ) : ℝ := ∫ ω, Y ω ∂Q

/-- **A regular one-dimensional submodel of `M` through `P`, with score `s`.**

* `at_zero`    — the curve passes through `P` at `t = 0`;
* `isProb`     — `P_t` is a probability measure for all small `|t|`;
* `absCont`    — `P_t ≪ P` for all small `|t|`;
* `inModel`    — `P_t ∈ M` for all small `|t|` (the submodel lies INSIDE the model);
* `score_memLp`— the score `s` is in `L²(P)`;
* `diff`       — the likelihood ratio is differentiable in `L²(P)` at `0` with derivative `s`:
  `‖dP_t/dP − 1 − t s‖_{L²(P)} / |t| → 0`, in `ℝ≥0∞` form (so the residual is forced to be in
  `L²(P)` for all small `t ≠ 0`; the `toReal` form would be vacuous when it is not). -/
structure RegularSubmodel (M : Set (Measure Ω)) (P : Measure Ω) (Pt : ℝ → Measure Ω)
    (s : Ω → ℝ) : Prop where
  at_zero : Pt 0 = P
  isProb : ∀ᶠ t in 𝓝 (0 : ℝ), IsProbabilityMeasure (Pt t)
  absCont : ∀ᶠ t in 𝓝 (0 : ℝ), Measure.AbsolutelyContinuous (Pt t) P
  inModel : ∀ᶠ t in 𝓝 (0 : ℝ), Pt t ∈ M
  score_memLp : MemLp s 2 P
  diff : Tendsto
    (fun t : ℝ => eLpNorm (fun ω => ((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) 2 P
      / ENNReal.ofReal |t|)
    (𝓝[≠] (0 : ℝ)) (𝓝 (0 : ℝ≥0∞))

/-- **The `score_span` structure of the model at the law `P`, as stated in the case.**

The case says: `M` is a set of laws of the observation `Y`, each with `E Y² < ∞` and `Var Y > 0`,
such that at EVERY `Q ∈ M` the scores of the regular one-dimensional submodels of `M` through `Q`
are exactly `{a (Y − E_Q Y) : a ∈ ℝ}`.  Every statement below is about ONE law `P ∈ M`, so only the
structure at that `P` is needed, and that is what this predicate says (the case's assumption is
`∀ P ∈ M, ScoreSpanAt M Y P`; using it at the single `P` is weaker, hence the theorems are more
general):

* `varPos`     — `Var_P(Y) > 0`;
* `scores_sub` — the score of every regular submodel of `M` through `P` is of the form
  `a (Y − E_P Y)`, `a ∈ ℝ` (the tangent set is contained in the line spanned by the centred
  coordinate);
* `scores_sup` — every `a ∈ ℝ` is attained: there is a regular submodel of `M` through `P` with
  score `a (Y − E_P Y)` (so the tangent set is exactly that line and the model is not locally
  trivial).

(`P` being a probability measure with `E_P Y² < ∞` is `[IsProbabilityMeasure P]` and `hY`; `P ∈ M`
is the separate hypothesis `hP`.) -/
structure ScoreSpanAt (M : Set (Measure Ω)) (Y : Ω → ℝ) (P : Measure Ω) : Prop where
  varPos : 0 < ∫ ω, (Y ω - ∫ ω', Y ω' ∂P) ^ 2 ∂P
  scores_sub : ∀ (Pt : ℝ → Measure Ω) (s : Ω → ℝ), RegularSubmodel M P Pt s →
    ∃ a : ℝ, s =ᵐ[P] fun ω => a * (Y ω - ∫ ω', Y ω' ∂P)
  scores_sup : ∀ a : ℝ, ∃ Pt : ℝ → Measure Ω,
    RegularSubmodel M P Pt (fun ω => a * (Y ω - ∫ ω', Y ω' ∂P))

/-- **The tangent space of the model at `P`**: the closed linear span, in `L²₀(P)`, of the `L²₀(P)`
classes of the scores of the regular submodels of `M` through `P`. -/
noncomputable def pathTangent (M : Set (Measure Ω)) (P : Measure Ω) [IsProbabilityMeasure P] :
    Submodule ℝ ↥(L2ZeroMean P) :=
  (Submodule.span ℝ {g : ↥(L2ZeroMean P) | ∃ (Pt : ℝ → Measure Ω) (s : Ω → ℝ),
      RegularSubmodel M P Pt s ∧ ((((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)}
  ).topologicalClosure

/-- The derivative `dψ` evaluated at a tangent direction, as an integral against `Y`.

`s` is a pointwise representative of the tangent vector `g`: the path is built from an honest
function while `g` is an a.e. class, and this is the only place the two are tied. -/
theorem deriv_apply_eq_integral (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P)
    (g : ↥(T P Y hY)) {s : Ω → ℝ}
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv P Y hY g = ∫ ω, Y ω * s ω ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral hY _ hrep

#print axioms deriv_apply_eq_integral

/-! ### The frozen statements -/

-- BEGIN PROVER LEMMAS
theorem PL_inner {P : Measure Ω} [IsFiniteMeasure P]
    {f : Ω → ℝ} (hf : MemLp f 2 P) (y : Lp ℝ 2 P) {s : Ω → ℝ}
    (hy : (y : Ω → ℝ) =ᵐ[P] s) :
    inner ℝ (hf.toLp f) y = ∫ ω, f ω * s ω ∂P := by
  rw [MeasureTheory.L2.inner_def]
  apply integral_congr_ae
  filter_upwards [hf.coeFn_toLp, hy] with ω e1 e2
  have hcomm : inner ℝ (((hf.toLp f : Lp ℝ 2 P) : Ω → ℝ) ω) ((y : Ω → ℝ) ω)
      = ((y : Ω → ℝ) ω) * (((hf.toLp f : Lp ℝ 2 P) : Ω → ℝ) ω) := rfl
  rw [hcomm, e1, e2]
  ring

theorem PL_int_bound {P : Measure Ω} [IsFiniteMeasure P] {Y g : Ω → ℝ}
    (hY : MemLp Y 2 P) (hg : MemLp g 2 P) :
    |∫ ω, Y ω * g ω ∂P| ≤ ‖hY.toLp Y‖ * (eLpNorm g 2 P).toReal := by
  have h1 := PL_inner hY (hg.toLp g) hg.coeFn_toLp
  have h2 := abs_real_inner_le_norm (hY.toLp Y) (hg.toLp g)
  rw [h1, Lp.norm_toLp g hg] at h2
  exact h2

theorem PL_key {P : Measure Ω} [IsProbabilityMeasure P] {Y s : Ω → ℝ}
    (hY : MemLp Y 2 P) (hs : MemLp s 2 P)
    (Pt : ℝ → Measure Ω) (hP0 : Pt 0 = P)
    (hprob : ∀ᶠ t in 𝓝 (0:ℝ), IsProbabilityMeasure (Pt t))
    (habs : ∀ᶠ t in 𝓝 (0:ℝ), Pt t ≪ P)
    (hdiff : Tendsto (fun t : ℝ => eLpNorm (fun ω => ((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) 2 P
        / ENNReal.ofReal |t|) (𝓝[≠] (0:ℝ)) (𝓝 (0:ℝ≥0∞))) :
    HasDerivAt (fun t => ∫ ω, Y ω ∂(Pt t)) (∫ ω, Y ω * s ω ∂P) 0 := by
  have hfin : ∀ᶠ t in 𝓝[≠] (0:ℝ),
      eLpNorm (fun ω => ((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) 2 P < ⊤ := by
    filter_upwards [hdiff.eventually (Iio_mem_nhds (by norm_num : (0:ℝ≥0∞) < 1))] with t ht
    by_contra h
    rw [not_lt, top_le_iff] at h
    rw [h, ENNReal.top_div_of_ne_top ENNReal.ofReal_ne_top] at ht
    exact absurd ht (not_lt.mpr le_top)
  have hU : ∀ᶠ t in 𝓝[≠] (0:ℝ), IsProbabilityMeasure (Pt t) ∧ Pt t ≪ P ∧
      eLpNorm (fun ω => ((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) 2 P < ⊤ := by
    filter_upwards [eventually_nhdsWithin_of_eventually_nhds hprob,
      eventually_nhdsWithin_of_eventually_nhds habs, hfin] with t h1 h2 h3
    exact ⟨h1, h2, h3⟩
  have hPu : ∀ t, IsProbabilityMeasure (Pt t) → Pt t ≪ P →
      ∫ ω, Y ω ∂(Pt t) = ∫ ω, ((Pt t).rnDeriv P ω).toReal * Y ω ∂P := by
    intro t hpt hab
    haveI := hpt
    exact (MeasureTheory.integral_toReal_rnDeriv_mul hab).symm
  have hYint : Integrable Y P := hY.integrable one_le_two
  have hYs : Integrable (fun ω => Y ω * s ω) P := hY.integrable_mul hs
  have hident : ∀ t, IsProbabilityMeasure (Pt t) → Pt t ≪ P →
      MemLp (fun ω => ((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) 2 P →
      ∫ ω, Y ω ∂(Pt t) - ∫ ω, Y ω ∂P - t * ∫ ω, Y ω * s ω ∂P
        = ∫ ω, Y ω * (((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) ∂P := by
    intro t hpt hab hg
    haveI := hpt
    have hgY : Integrable (fun ω => Y ω * (((Pt t).rnDeriv P ω).toReal - 1 - t * s ω)) P :=
      hY.integrable_mul hg
    have hfun : (fun ω => ((Pt t).rnDeriv P ω).toReal * Y ω)
        = fun ω => (Y ω * (((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) + Y ω) + t * (Y ω * s ω) := by
      funext ω; ring
    have h1 : Integrable (fun ω => Y ω * (((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) + Y ω) P :=
      hgY.add hYint
    have h2 : Integrable (fun ω => t * (Y ω * s ω)) P := hYs.const_mul t
    rw [hPu t hpt hab, hfun, integral_add h1 h2, integral_add hgY hYint, integral_const_mul]
    ring
  have hbound : ∀ᶠ t in 𝓝[≠] (0:ℝ),
      |∫ ω, Y ω ∂(Pt t) - ∫ ω, Y ω ∂P - t * ∫ ω, Y ω * s ω ∂P|
        ≤ ‖hY.toLp Y‖ * (eLpNorm (fun ω => ((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) 2 P).toReal := by
    filter_upwards [hU] with t ht
    obtain ⟨h1, h2, h3⟩ := ht
    have hg : MemLp (fun ω => ((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) 2 P := by
      refine ⟨?_, h3⟩
      exact ((Measure.measurable_rnDeriv (Pt t) P).ennreal_toReal.aestronglyMeasurable.sub
        aestronglyMeasurable_const).sub (hs.1.const_mul t)
    rw [hident t h1 h2 hg]
    exact PL_int_bound hY hg
  have hR : Tendsto (fun t : ℝ =>
      (eLpNorm (fun ω => ((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) 2 P).toReal / |t|)
      (𝓝[≠] (0:ℝ)) (𝓝 0) := by
    have h := (ENNReal.tendsto_toReal ENNReal.zero_ne_top).comp hdiff
    have hof : ∀ t : ℝ, (ENNReal.ofReal |t|).toReal = |t| :=
      fun t => ENNReal.toReal_ofReal (abs_nonneg t)
    simp only [Function.comp_def, ENNReal.toReal_div, hof, ENNReal.toReal_zero] at h
    exact h
  have hC : Tendsto (fun t : ℝ => ‖hY.toLp Y‖ *
      ((eLpNorm (fun ω => ((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) 2 P).toReal / |t|))
      (𝓝[≠] (0:ℝ)) (𝓝 0) := by
    simpa using hR.const_mul ‖hY.toLp Y‖
  have hkey : Tendsto (fun t : ℝ =>
      (∫ ω, Y ω ∂(Pt t) - ∫ ω, Y ω ∂P) / (t - 0) - ∫ ω, Y ω * s ω ∂P) (𝓝[≠] (0:ℝ)) (𝓝 0) := by
    refine squeeze_zero_norm' ?_ hC
    filter_upwards [hbound, self_mem_nhdsWithin] with t hb ht
    have ht0 : t ≠ 0 := ht
    have e : (∫ ω, Y ω ∂(Pt t) - ∫ ω, Y ω ∂P) / (t - 0) - ∫ ω, Y ω * s ω ∂P
        = (∫ ω, Y ω ∂(Pt t) - ∫ ω, Y ω ∂P - t * ∫ ω, Y ω * s ω ∂P) / t := by
      rw [sub_zero, eq_div_iff ht0, sub_mul, div_mul_cancel₀ _ ht0]
      ring
    rw [e, Real.norm_eq_abs, abs_div]
    have h2 : |∫ ω, Y ω ∂(Pt t) - ∫ ω, Y ω ∂P - t * ∫ ω, Y ω * s ω ∂P| / |t|
        ≤ (‖hY.toLp Y‖ * (eLpNorm (fun ω => ((Pt t).rnDeriv P ω).toReal - 1 - t * s ω) 2 P).toReal) / |t| := by
      gcongr
    rw [mul_div_assoc] at h2
    exact h2
  have hslope : Tendsto (slope (fun t : ℝ => ∫ ω, Y ω ∂(Pt t)) 0) (𝓝[≠] (0:ℝ))
      (𝓝 (∫ ω, Y ω * s ω ∂P)) := by
    have h := hkey.add_const (∫ ω, Y ω * s ω ∂P)
    simp only [sub_add_cancel, zero_add] at h
    refine Tendsto.congr' (Eventually.of_forall fun t => ?_) h
    simp only [slope_def_field, hP0]
  rw [hasDerivAt_iff_tendsto_slope]
  exact hslope

theorem PL_gen_coe (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ) (hY : MemLp Y 2 P) :
    ((gen P Y hY).toL2ZeroMean : Lp ℝ 2 P) =ᵐ[P] fun ω => Y ω - ∫ ω', Y ω' ∂P := by
  have h : ((gen P Y hY).toL2ZeroMean : Lp ℝ 2 P)
      = (gen P Y hY).memLp2.toLp (gen P Y hY).raw := rfl
  rw [h]
  exact (gen P Y hY).memLp2.coeFn_toLp

theorem PL_smul_coe (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ) (hY : MemLp Y 2 P)
    (a : ℝ) :
    (((a • (gen P Y hY).toL2ZeroMean : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ)
      =ᵐ[P] fun ω => a * (Y ω - ∫ ω', Y ω' ∂P) := by
  rw [Submodule.coe_smul]
  filter_upwards [Lp.coeFn_smul a ((gen P Y hY).toL2ZeroMean : Lp ℝ 2 P),
    PL_gen_coe P Y hY] with ω e1 e2
  rw [e1, Pi.smul_apply, smul_eq_mul, e2]

theorem PL_tangent_of_score (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ)
    (hY : MemLp Y 2 P) (a : ℝ) :
    ∃ g : ↥(T P Y hY),
      (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] fun ω => a * (Y ω - ∫ ω', Y ω' ∂P) :=
  ⟨⟨a • (gen P Y hY).toL2ZeroMean,
      Submodule.smul_mem _ a (Submodule.mem_span_singleton_self _)⟩,
    PL_smul_coe P Y hY a⟩

theorem PL_mem_T_of_score (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ)
    (hY : MemLp Y 2 P) (a : ℝ) (g : ↥(L2ZeroMean P))
    (hg : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] fun ω => a * (Y ω - ∫ ω', Y ω' ∂P)) :
    g ∈ T P Y hY := by
  have hgeq : g = a • (gen P Y hY).toL2ZeroMean := by
    apply Subtype.ext
    apply Lp.ext
    filter_upwards [hg, PL_smul_coe P Y hY a] with ω e0 e1
    rw [e0, e1]
  rw [hgeq]
  exact Submodule.smul_mem _ a (Submodule.mem_span_singleton_self _)
-- END PROVER LEMMAS


-- A generous elaboration budget for the prover's proof (default 200000).
set_option maxHeartbeats 4000000 in
/-- **(T-A) FROZEN STATEMENT — bounded affine paths inside the model.**

Let `M` be a `score_span` model at `P` (`hM`), `P ∈ M` (`hP`), and `Y ∈ L²(P)` (`hY`, as in the default
certificate).  Let `s` be a bounded (`|s| ≤ cM` everywhere), measurable, integrable, mean-zero
function whose affine path `dP_t = (1 + t s) dP` stays inside the model for all small `|t|` (`hin`):
this is the class of bounded scores of the model, for the path class of the existing headlines.

1. `s` is the score of a tangent vector: some `g ∈ T = span{Y − E_P Y}` has `s` as a representative
   (this uses the model's score structure `hM.scores_sub`; it is the point that fails for a
   restricted model if one pretends the model is nonparametric);
2. for EVERY tangent vector `g` represented by `s`: `P_0 = P`; `0 < 1/cM`; for `|t| < 1/cM`,
   `P_t` is a probability measure absolutely continuous w.r.t. `P`; and
   `t ↦ Ψ(P_t) = ∫ Y dP_t` has derivative `dψ(g) = ⟪Y, g⟫ = ∫ (Y − E_P Y) s dP` at `t = 0`,
   where `dψ` is the very functional of the default certificate. -/
theorem target_derivative (M : Set (Measure Ω)) (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P) (hM : ScoreSpanAt M Y P) (hP : P ∈ M) :
    ∀ (s : Ω → ℝ) (cM : ℝ) (hcMpos : 0 < cM) (hcbdd : ∀ ω, |s ω| ≤ cM)
      (hcmeas : Measurable s) (hcsint : Integrable s P) (hcszero : ∫ ω, s ω ∂P = 0)
      (hin : ∀ᶠ t in 𝓝 (0 : ℝ), AutoEIF.PsiDeriv.affinePath P s t ∈ M),
      (∃ g : ↥(T P Y hY), (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) ∧
      ∀ (g : ↥(T P Y hY))
        (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s),
        AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
        (∀ t : ℝ, |t| < 1 / cM →
          IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
          Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
        HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y)
          (deriv P Y hY g) 0 := by
  intro s cM hcMpos hcbdd hcmeas hcsint hcszero hin
  have hcM' : 0 < 1 / cM := one_div_pos.mpr hcMpos
  have hsL2 : MemLp s 2 P :=
    MemLp.of_bound hcmeas.aestronglyMeasurable cM
      (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hcbdd ω)
  have hball : ∀ᶠ t in 𝓝 (0:ℝ), |t| < 1 / cM := by
    have h := Metric.ball_mem_nhds (0:ℝ) hcM'
    filter_upwards [h] with t ht
    simpa [Real.dist_eq] using ht
  have hreg : RegularSubmodel M P (AutoEIF.PsiDeriv.affinePath P s) s := by
    refine
      { at_zero := AutoEIF.PsiDeriv.affinePath_zero P s
        isProb := ?_
        absCont := ?_
        inModel := hin
        score_memLp := hsL2
        diff := ?_ }
    · filter_upwards [hball] with t ht
      exact AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hcmeas hcsint hcszero hcMpos hcbdd ht
    · exact Filter.Eventually.of_forall fun t => withDensity_absolutelyContinuous P _
    · have hrn : ∀ t : ℝ, |t| < 1 / cM → ∀ᵐ ω ∂P,
          ((AutoEIF.PsiDeriv.affinePath P s t).rnDeriv P ω).toReal - 1 - t * s ω = 0 := by
        intro t ht
        have hm : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
          (measurable_const.add (measurable_const.mul hcmeas)).ennreal_ofReal
        have h1 : (AutoEIF.PsiDeriv.affinePath P s t).rnDeriv P
            =ᵐ[P] fun ω => ENNReal.ofReal (1 + t * s ω) :=
          Measure.rnDeriv_withDensity P hm
        filter_upwards [h1] with ω hω
        rw [hω, ENNReal.toReal_ofReal (AutoEIF.PsiDeriv.affine_density_pos hcMpos hcbdd ht ω).le]
        ring
      refine Tendsto.congr' ?_ tendsto_const_nhds
      filter_upwards [eventually_nhdsWithin_of_eventually_nhds hball, self_mem_nhdsWithin]
        with t ht _
      have h0 : eLpNorm (fun ω => ((AutoEIF.PsiDeriv.affinePath P s t).rnDeriv P ω).toReal
          - 1 - t * s ω) 2 P = 0 := by
        rw [eLpNorm_congr_ae (hrn t ht)]
        simp
      simp only [h0, ENNReal.zero_div]
  refine ⟨?_, ?_⟩
  · obtain ⟨a, ha⟩ := hM.scores_sub _ s hreg
    obtain ⟨g, hg⟩ := PL_tangent_of_score P Y hY a
    exact ⟨g, hg.trans ha.symm⟩
  · intro g hrep
    have hYint : Integrable Y P := hY.integrable one_le_two
    have hYs : Integrable (fun ω => Y ω * s ω) P := hY.integrable_mul hsL2
    rw [deriv_apply_eq_integral P Y hY g hrep]
    refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, hcM', fun t ht => ⟨?_, ?_⟩, ?_⟩
    · exact AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hcmeas hcsint hcszero hcMpos hcbdd ht
    · exact withDensity_absolutelyContinuous P _
    · exact AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine P Y s hcMpos hcbdd hcmeas hYint hYs

#print axioms target_derivative

set_option maxHeartbeats 4000000 in
/-- **(T-R) FROZEN STATEMENT — every regular submodel of the model.**

Same hypotheses `hM`, `hP`, `hY`.  Let `Pt` be ANY regular submodel of `M` through `P` with score
`s` (`RegularSubmodel M P Pt s`: a curve in `M`, `L²(P)`-differentiable likelihood ratio; not
necessarily affine, not necessarily bounded score).  Then

1. `s` is the score of a tangent vector `g ∈ T = span{Y − E_P Y}`;
2. for every tangent vector `g` represented by `s`, `t ↦ Ψ(P_t) = ∫ Y dP_t` has derivative
   `dψ(g) = ⟪Y, g⟫` at `t = 0`.

This is the end-to-end statement in the case's own terms: the derivative of the ORIGINAL target
`Ψ(Q) = E_Q[Y]` along every regular submodel of the model is the functional of the default
certificate.  It covers models (e.g. natural exponential families with unbounded `Y`) that contain
no nonzero bounded affine path, for which (T-A) says nothing. -/
theorem target_derivative_regular (M : Set (Measure Ω)) (P : Measure Ω)
    [IsProbabilityMeasure P] (Y : Ω → ℝ) (hY : MemLp Y 2 P) (hM : ScoreSpanAt M Y P)
    (hP : P ∈ M) :
    ∀ (Pt : ℝ → Measure Ω) (s : Ω → ℝ) (hreg : RegularSubmodel M P Pt s),
      (∃ g : ↥(T P Y hY), (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) ∧
      ∀ (g : ↥(T P Y hY))
        (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s),
        HasDerivAt (fun t => psiFun (Pt t) Y) (deriv P Y hY g) 0 := by
  intro Pt s hreg
  obtain ⟨a, ha⟩ := hM.scores_sub Pt s hreg
  refine ⟨?_, ?_⟩
  · obtain ⟨g, hg⟩ := PL_tangent_of_score P Y hY a
    exact ⟨g, hg.trans ha.symm⟩
  · intro g hrep
    rw [deriv_apply_eq_integral P Y hY g hrep]
    exact PL_key hY hreg.score_memLp Pt hreg.at_zero hreg.isProb hreg.absCont hreg.diff

#print axioms target_derivative_regular

set_option maxHeartbeats 4000000 in
/-- **(T-B) FROZEN STATEMENT — the declared tangent space IS the model's tangent space.**

The default certificate takes `T = span{Y − E_P Y}` as DECLARED (`tangent_connection = DECLARED`).
Under the case's score structure the closed linear span of the scores of the regular submodels of
`M` through `P` equals it: `pathTangent M P = T P Y hY`.  (`⊆` is `scores_sub` plus closedness of a
line; `⊇` is `scores_sup` with `a = 1`.)  With it, `autoeif_certificate` is an EIF statement
relative to the model's own tangent space. -/
theorem tangent_eq_pathTangent (M : Set (Measure Ω)) (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P) (hM : ScoreSpanAt M Y P) (hP : P ∈ M) :
    pathTangent M P = T P Y hY := by
  haveI : FiniteDimensional ℝ (T P Y hY) := by unfold T; infer_instance
  apply le_antisymm
  · unfold pathTangent
    refine Submodule.topologicalClosure_minimal _ ?_ ?_
    · rw [Submodule.span_le]
      rintro g ⟨Pt, s, hreg, hrep⟩
      obtain ⟨a, ha⟩ := hM.scores_sub Pt s hreg
      exact PL_mem_T_of_score P Y hY a g (hrep.trans ha)
    · exact Submodule.closed_of_finiteDimensional _
  · unfold T
    rw [Submodule.span_le]
    intro g hg
    rw [Set.mem_singleton_iff] at hg
    rw [hg]
    obtain ⟨Pt, hPt⟩ := hM.scores_sup 1
    have hx : (gen P Y hY).toL2ZeroMean ∈ Submodule.span ℝ
        {g : ↥(L2ZeroMean P) | ∃ (Pt : ℝ → Measure Ω) (s : Ω → ℝ),
          RegularSubmodel M P Pt s ∧
            ((((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)} := by
      refine Submodule.subset_span ⟨Pt, fun ω => 1 * (Y ω - ∫ ω', Y ω' ∂P), hPt, ?_⟩
      filter_upwards [PL_gen_coe P Y hY] with ω hω
      rw [hω, one_mul]
    exact Submodule.le_topologicalClosure _ hx

#print axioms tangent_eq_pathTangent

/-- **AutoEIF joined certificate.**  Under the hypotheses of the default certificate (`P`, `Y`, `hY`)
and the case's model (`M`, `hM`, `hP`):

1. the candidate `φ = Y − E_P Y` is the efficient influence function of `dψ = ⟪Y, ·⟫` relative to
   `T = span{Y − E_P Y}` (the default certificate, unchanged);
2. `T` is the closed span of the scores of the regular submodels of the model through `P`
   (`pathTangent M P = T`: the declared tangent space is the model's);
3. along every bounded affine path inside the model, `Ψ(P_t) = E_{P_t}[Y]` has derivative `dψ(g)`
   at `0` and the score is in `T` (T-A);
4. along every regular submodel of the model, likewise (T-R).

Assembled from `autoeif_certificate`, `tangent_eq_pathTangent`, `target_derivative` and
`target_derivative_regular`; no proof content and no `sorry` of its own. -/
theorem joined_certificate (M : Set (Measure Ω)) (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY : MemLp Y 2 P) (hM : ScoreSpanAt M Y P) (hP : P ∈ M) :
    Pathwise.IsEfficientInfluenceFunction P (T P Y hY) (deriv P Y hY)
      (candidate P Y hY).toL2ZeroMean
    ∧ pathTangent M P = T P Y hY
    ∧ (∀ (s : Ω → ℝ) (cM : ℝ) (hcMpos : 0 < cM) (hcbdd : ∀ ω, |s ω| ≤ cM)
        (hcmeas : Measurable s) (hcsint : Integrable s P) (hcszero : ∫ ω, s ω ∂P = 0)
        (hin : ∀ᶠ t in 𝓝 (0 : ℝ), AutoEIF.PsiDeriv.affinePath P s t ∈ M),
        (∃ g : ↥(T P Y hY), (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) ∧
        ∀ (g : ↥(T P Y hY))
          (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s),
          AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
          (∀ t : ℝ, |t| < 1 / cM →
            IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
            Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
          HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y)
            (deriv P Y hY g) 0)
    ∧ (∀ (Pt : ℝ → Measure Ω) (s : Ω → ℝ) (hreg : RegularSubmodel M P Pt s),
        (∃ g : ↥(T P Y hY), (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) ∧
        ∀ (g : ↥(T P Y hY))
          (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s),
          HasDerivAt (fun t => psiFun (Pt t) Y) (deriv P Y hY g) 0) :=
  ⟨autoeif_certificate P Y hY,
   tangent_eq_pathTangent M P Y hY hM hP,
   target_derivative M P Y hY hM hP,
   target_derivative_regular M P Y hY hM hP⟩

#print axioms joined_certificate

end EndToEnd

end AutoEIF.Generated


/-! ## Type witness

Compilation and a clean axiom print establish that *something* was proved. They
do not establish *which* proposition. This declaration elaborates only if
`AutoEIF.Generated.autoeif_certificate` has exactly the type the proof route declared it would prove, which
is what binds this certificate to the declared functional, tangent space,
derivative and candidate.

It is part of the artifact rather than a check performed outside it, so anyone
re-checking this file with `lean` re-checks the binding too. -/
theorem AutoEIF.Generated.autoeif_certificate_binds_declared_statement :
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ) (hY : MemLp Y 2 P),
  Pathwise.IsEfficientInfluenceFunction P (T P Y hY)
    (deriv P Y hY)
    (candidate P Y hY).toL2ZeroMean :=
  @AutoEIF.Generated.autoeif_certificate

#print axioms AutoEIF.Generated.autoeif_certificate_binds_declared_statement


/-! ## Type witness for the joined certificate

Same purpose as the witness above, for `joined_certificate`.  Ψ is written INLINE here (`∫ Y dQ`,
not the name `psiFun`), so this declaration elaborates only if `psiFun` unfolds to exactly this
term: the definition of the target is bound into the checked statement. -/
theorem AutoEIF.Generated.joined_certificate_binds_declared_statement :
    ∀ {Ω : Type*} [MeasurableSpace Ω] (M : Set (Measure Ω)) (P : Measure Ω)
      [IsProbabilityMeasure P] (Y : Ω → ℝ) (hY : MemLp Y 2 P) (hM : ScoreSpanAt M Y P)
      (hP : P ∈ M),
    Pathwise.IsEfficientInfluenceFunction P (T P Y hY) (deriv P Y hY)
      (candidate P Y hY).toL2ZeroMean
    ∧ pathTangent M P = T P Y hY
    ∧ (∀ (s : Ω → ℝ) (cM : ℝ) (hcMpos : 0 < cM) (hcbdd : ∀ ω, |s ω| ≤ cM)
        (hcmeas : Measurable s) (hcsint : Integrable s P) (hcszero : ∫ ω, s ω ∂P = 0)
        (hin : ∀ᶠ t in nhds (0 : ℝ), AutoEIF.PsiDeriv.affinePath P s t ∈ M),
        (∃ g : ↥(T P Y hY), (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) ∧
        ∀ (g : ↥(T P Y hY))
          (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s),
          AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
          (∀ t : ℝ, |t| < 1 / cM →
            IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
            Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
          HasDerivAt (fun t => ∫ ω, Y ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
            (deriv P Y hY g) 0)
    ∧ (∀ (Pt : ℝ → Measure Ω) (s : Ω → ℝ) (hreg : RegularSubmodel M P Pt s),
        (∃ g : ↥(T P Y hY), (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) ∧
        ∀ (g : ↥(T P Y hY))
          (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s),
          HasDerivAt (fun t => ∫ ω, Y ω ∂(Pt t)) (deriv P Y hY g) 0) :=
  @AutoEIF.Generated.joined_certificate

#print axioms AutoEIF.Generated.joined_certificate_binds_declared_statement

#print axioms AutoEIF.Generated.target_derivative
#print axioms AutoEIF.Generated.target_derivative_regular
#print axioms AutoEIF.Generated.tangent_eq_pathTangent
#print axioms AutoEIF.Generated.joined_certificate
