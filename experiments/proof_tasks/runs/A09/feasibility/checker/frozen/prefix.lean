/-
  FROZEN STATEMENT FILE -- AutoEIF end-to-end LLM-proof feasibility test, case A09_quantile.

  Estimand      : Ψ(P) = q_P = F_P⁻¹(1/3) = inf {y : F_P(y) ≥ 1/3}
                  (typed spec: the root of E_P[U(O, q)] = 0 with U(O, q) = 1{Y <= q} − 1/3)
  Model         : nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)
  Default route : scalar_estimating_equation_threshold
                  (certificate AutoEIFCertificate_02a211cd8714.lean, inlined verbatim below)
  StatLean rev  : 0e16c01ad98bfc76110491598c334ce8aec273ee

  Canonical candidate (IR S-expression):
    (* (+ (* (const -3/1) (step (+ (* (const -1/1) (obs Y)) (param q)))) (const 1/1)) (^ (density Y (param q)) -1) (const 1/3))

  Candidate hash (SHA-256): 02a211cd87143b917d83a5620ba43b67c69b6c0521692013d22d7c7f12a6bbc6

  WHAT THIS FILE IS.  The default certificate proves that the candidate is the
  efficient influence function of the functional s ↦ ⟪hRepr, s⟫ on T = ⊤.  It does
  not prove that this functional is the pathwise derivative of Ψ.  This file adds
  Ψ as a function of the measure (`psiFun`), the FROZEN statement of the missing
  half (`target_derivative`, the only `sorry`), and the joined theorem
  (`joined_certificate`), assembled from the two halves with no further `sorry`.

  RULE.  Everything up to and including the statement of `target_derivative`
  (through its `:= by`) is frozen, and so is everything after its proof.  A
  prover replaces the single `sorry` by a tactic proof and changes nothing else.
  `check.sh` enforces this byte for byte.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
-- LLM-proof mode: the whole of Mathlib is made available to the prover, because
-- the prover may not add imports (they would precede the frozen statement).
import Mathlib

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal

/-! ## Inlined from `lean/proofs/PsiDeriv.lean`

Verbatim, so this certificate is self-contained: a reader re-checking
it needs only `lean` and the pinned StatLean, not this worktree. -/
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

/-! ## Why the global-positivity hypothesis was vacuous -/

/-- Requiring `0 ≤ 1 + t·s ω` for EVERY real `t` forces `s ≡ 0`.

Kept as a theorem, not a comment: it is the precise reason the earlier version
of `psiMean_hasDerivAt` established nothing, and a regression test asserts this
declaration still exists. -/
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
not perform this step would have to *assume* the baseline value, which is the
frozen-mean error §5.3 of the remediation guide names explicitly. -/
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
it leaves the headline provable. Measured, on a generated `mean` certificate,
before this existed: with the entire `psiFun` block removed the file still
compiled and still reported only the three standard axioms.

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
open scoped InnerProductSpace

namespace AutoEIF.Generated

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The score `U(t, ω)`, rendered from the SPECIFICATION's canonical terms. -/
noncomputable def scoreU (Y : Ω → ℝ) (t : ℝ) (ω : Ω) : ℝ :=
  ((1 : ℝ) * (if (0 : ℝ) ≤ t - Y ω then (1 : ℝ) else (0 : ℝ)) + ((-1 : ℝ) / (3 : ℝ)))

/-- The compiled derivative's representer `h = −U(θ, ·)/A`. Built from the
score; it never mentions the candidate. -/
noncomputable def hRepr (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) : Ω → ℝ :=
  fun ω => -(scoreU Y q ω) / A

/-- Under `hA`, the CDF of `Y` has slope `A / c1` at `q`. -/
theorem cdf_hasDerivAt (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) :
    HasDerivAt (fun ξ => ∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) (A / (1 : ℝ)) q := by
  have hint : ∀ ξ : ℝ, Integrable (fun ω₀ => (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ))) P := by
    intro ξ
    have hm : Measurable (fun ω₀ => (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ))) :=
      Measurable.ite (measurableSet_le measurable_const (measurable_const.sub hY))
        measurable_const measurable_const
    exact (memLp_top_of_bound hm.aestronglyMeasurable 1
      (Filter.Eventually.of_forall (fun ω₀ => by split_ifs <;> simp))).integrable le_top
  have hG : ∀ ξ : ℝ, ∫ ω, scoreU Y ξ ω ∂P
      = (1 : ℝ) * (∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) + ((-1 : ℝ) / (3 : ℝ)) := by
    intro ξ
    simp only [scoreU]
    rw [integral_add ((hint ξ).const_mul _) (integrable_const _), integral_const_mul]
    simp
  have hfun : (fun ξ => ∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) = fun ξ => ((1 : ℝ))⁻¹ * ((∫ ω, scoreU Y ξ ω ∂P) - ((-1 : ℝ) / (3 : ℝ))) := by
    funext ξ
    rw [hG ξ]
    first | ring1 | (field_simp; done) | (field_simp; ring1)
  rw [hfun]
  have h := (hA.sub_const ((-1 : ℝ) / (3 : ℝ))).const_mul (((1 : ℝ))⁻¹)
  convert h using 1
  first | ring1 | (field_simp; done) | (field_simp; ring1)

theorem cdf_slope (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) :
    _root_.deriv (fun ξ => ∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) q = A / (1 : ℝ) :=
  (cdf_hasDerivAt P Y q A hY hA).deriv

/-- The candidate, rendered from the IR with its density spelled as the CDF's
slope, IS `h`. Proved, with the slope supplied by `hA`. -/
theorem candidate_raw_eq (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0) :
    (fun ω => ((((-3 : ℝ) * (if (0 : ℝ) ≤ (((-1 : ℝ) * (Y ω)) + (q)) then (1 : ℝ) else (0 : ℝ))) + (1 : ℝ)) * ((_root_.deriv (fun ξ => ∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) (q)))⁻¹ * ((1 : ℝ) / (3 : ℝ)))) = hRepr P Y q A := by
  have hd := cdf_slope P Y q A hY hA
  funext ω
  simp only [hRepr, scoreU]
  first | rw [hd] | simp only [hd]
  split_ifs <;> first | (exfalso; linarith) | ring1 | (field_simp; ring1)

/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/
noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) : CandidateIF P where
  raw := fun ω => ((((-3 : ℝ) * (if (0 : ℝ) ≤ (((-1 : ℝ) * (Y ω)) + (q)) then (1 : ℝ) else (0 : ℝ))) + (1 : ℝ)) * ((_root_.deriv (fun ξ => ∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) (q)))⁻¹ * ((1 : ℝ) / (3 : ℝ)))
  memLp2 := by
    rw [candidate_raw_eq P Y q A hY hA hA0]
    exact hh
  mean_zero := by
    rw [candidate_raw_eq P Y q A hY hA hA0]
    show ∫ ω, -(scoreU Y q ω) / A ∂P = 0
    rw [integral_div, integral_neg, hroot]
    simp

theorem candidate_coe (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) :
    ((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean : Lp ℝ 2 P) = hh.toLp (hRepr P Y q A) := by
  have h : ((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate P Y q A hY hroot hA hA0 hh).memLp2.toLp (candidate P Y q A hY hroot hA hA0 hh).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate P Y q A hY hroot hA hA0 hh).memLp2.coeFn_toLp
  have h2 := hh.coeFn_toLp
  filter_upwards [h1, h2] with ω e1 e2
  rw [e1, e2]
  exact congrFun (candidate_raw_eq P Y q A hY hA hA0) ω

/-- The compiled derivative `dθ(s) = −L(s)/A = ⟪h, s⟫`, as a continuous linear
functional on the tangent space. -/
noncomputable def deriv (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hh : MemLp (hRepr P Y q A) 2 P)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (hh.toLp (hRepr P Y q A))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF certificate.** Relative to the compiled derivative `−L/A`. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hcoe := candidate_coe P Y q A hY hroot hA hA0 hh
  show inner ℝ ((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe]
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

#print axioms autoeif_certificate

/-! ## Ψ itself, as a function of the measure

Everything from here to the end of the namespace is the LLM-proof extension of
the default certificate above.  Nothing above this line was changed. -/

/-- **Ψ as a function of the MEASURE**: the case's own definition, the
generalized inverse of the distribution function of `Y` at level `1/3`,

    Ψ(Q) = F_Q⁻¹(1/3) = inf {y : F_Q(y) ≥ 1/3},     F_Q(y) = Q{Y ≤ y}.

It is NOT "a root of the estimating equation selected near `q`": no base point,
no bracket and no uniqueness assumption enters the definition, so `psiFun` of a
perturbed law is a property of that law alone.  (`Q.real B = (Q B).toReal`.) -/
noncomputable def psiFun (Q : Measure Ω) (Y : Ω → ℝ) : ℝ :=
  sInf {y : ℝ | ((1 : ℝ) / (3 : ℝ)) ≤ Q.real {ω | Y ω ≤ y}}

/-- For a probability measure the declared estimating function integrates to
`F_Q(θ) − 1/3`.  This is what ties the hypotheses `hroot`, `hA` of the default
certificate (stated through `scoreU`) to the distribution function in `psiFun`:
`hroot` says `F_P(q) = 1/3` and `hA` says `F_P` has slope `A` at `q`. -/
theorem integral_scoreU_eq_cdf (Q : Measure Ω) [IsProbabilityMeasure Q]
    (Y : Ω → ℝ) (hY : Measurable Y) (θ : ℝ) :
    ∫ ω, scoreU Y θ ω ∂Q = Q.real {ω | Y ω ≤ θ} - (1 : ℝ) / (3 : ℝ) := by
  have hset : MeasurableSet {ω | Y ω ≤ θ} := measurableSet_le hY measurable_const
  have hform : (fun ω => scoreU Y θ ω)
      = fun ω => Set.indicator {ω | Y ω ≤ θ} (fun _ => (1 : ℝ)) ω + ((-1 : ℝ) / (3 : ℝ)) := by
    funext ω
    by_cases h : Y ω ≤ θ
    · have h' : (0 : ℝ) ≤ θ - Y ω := by linarith
      simp [scoreU, Set.indicator, h, h']
    · have h' : ¬ (0 : ℝ) ≤ θ - Y ω := by intro h0; exact h (by linarith)
      simp [scoreU, Set.indicator, h, h']
  rw [hform, integral_add ((integrable_const (1 : ℝ)).indicator hset) (integrable_const _),
    integral_indicator_const _ hset]
  simp
  ring

/-- **`psiFun` is the generalized root of the declared estimating equation.**
For a probability measure, `psiFun Q Y = inf {θ : E_Q[U(θ, ·)] ≥ 0}` with `U` the
specification's score `scoreU`.  This is the form a generator renders from the
typed specification alone; it coincides with the case's own definition. -/
theorem psiFun_eq_sInf_score (Q : Measure Ω) [IsProbabilityMeasure Q]
    (Y : Ω → ℝ) (hY : Measurable Y) :
    psiFun Q Y = sInf {θ : ℝ | 0 ≤ ∫ ω, scoreU Y θ ω ∂Q} := by
  unfold psiFun
  congr 1
  ext θ
  simp only [Set.mem_setOf_eq]
  rw [integral_scoreU_eq_cdf Q Y hY θ]
  constructor <;> intro h <;> linarith

#print axioms integral_scoreU_eq_cdf
#print axioms psiFun_eq_sInf_score

/-- The derivative `dψ` evaluated at a tangent direction, as an integral against
`hRepr`.

`s` is a pointwise representative of the tangent vector `g`: the affine path is
built from an honest function while `g` is an a.e. class, and this is the only
place the two are tied. -/
theorem deriv_apply_eq_integral (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hh : MemLp (hRepr P Y q A) 2 P)
    (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) {s : Ω → ℝ}
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g = ∫ ω, hRepr P Y q A ω * s ω ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral hh _ hrep

#print axioms deriv_apply_eq_integral

/-! ## The frozen statement: the functional of the default certificate IS the
derivative of Ψ along bounded affine paths -/

-- A generous elaboration budget for the prover's proof (default 200000).  It is
-- part of the frozen text because the prover may not write before the statement.
set_option maxHeartbeats 4000000 in
/-- **Target derivative (FROZEN STATEMENT; the proof is the prover's).**

Under exactly the hypotheses of the default certificate -- `F_P(q) = 1/3`
(`hroot`), `F_P` differentiable at `q` with slope `A` (`hA`), `A ≠ 0` (`hA0`):

1. `q` IS the target: `Ψ(P) = q`;
2. for every tangent vector `g` and every bounded, measurable, mean-zero
   representative `s` of it, the path `dP_t = (1 + t·s) dP` passes through `P`,
   is a probability measure dominated by `P` for `|t| < 1/cM`, and
   `t ↦ Ψ(P_t)` -- the generalized inverse of the PERTURBED law, not a selected
   root -- has derivative `dψ(g) = ⟪hRepr, g⟫ = −E_P[s·(1{Y ≤ q} − 1/3)]/A` at
   `t = 0` (two-sided). -/
theorem target_derivative (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) :
    psiFun P Y = q
    ∧ ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) (cM : ℝ) (hcMpos : 0 < cM)
      (hcbdd : ∀ ω, |s ω| ≤ cM) (hcmeas : Measurable s)
      (hcsint : Integrable s P) (hcszero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y)
        (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 := by
