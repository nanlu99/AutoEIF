/-
Ψ AS A FUNCTION OF THE MEASURE, DIFFERENTIATED ALONG BOUNDED AFFINE PATHS.

WHAT THIS FILE IS FOR. A certificate that defines the pathwise derivative as
`dψ := ⟪h, ·⟫` proves that the candidate represents THAT derivative. `h` comes
from AutoEIF's `representer_for` — ordinary Python — so the step

    "h is the Riesz representer of the DECLARED estimand Ψ"

sits outside the formal boundary of such a certificate. This file supplies what that step needs: Ψ as a
function of the measure, and its derivative. `psiMean_hasDerivAt_affine` is the
linear case, which `src/autoeif/formal/functional_codegen.py` composes into products, sums
and quotients of moments; `psiIterated_hasDerivAt_affine` is the iterated mean,
via the tower property.

That turns the representer step into a proof obligation inside the generated
certificate instead of a Python assertion — FOR ONE PATH CLASS, and no further.
It does not establish StatLean's pathwise differentiability, and the next block
says why not.

SCOPE AND LIMITS.

  * It covers ONE path class: the affine path `dP_t/dP = 1 + t·s` with a
    BOUNDED score `s`. StatLean's `PathwiseDifferentiableAt.derivative_spec`
    quantifies over EVERY QMD path with score in `T`, using a punctured
    difference quotient. `HasDerivAt` along one affine family does not imply
    that statement, and no theorem here bridges the two.
  * The bridge it supports identifies a representer only up to an additive
    ω-free constant, because the score is mean-zero. That is inherent to
    L²₀(P), not a defect, but it means a wrong CENTRING is not caught here.
  * `psiIterated` below needs
    `Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic`, which the
    generated-certificate template does NOT import. The section is therefore
    proved here but travels into a certificate only when the host says it
    carries that import; see `src/autoeif/formal/functional_codegen.py::HOST_EXTRA_IMPORTS`.

A GLOBAL POSITIVITY HYPOTHESIS IS VACUOUS, AND THE KERNEL DOES NOT NOTICE.
The hypothesis

    hpos : ∀ t ω, 0 ≤ 1 + t * s ω

quantifies over ALL real `t`. For any `ω` with `s ω ≠ 0`, taking
`t = -2 / s ω` makes `1 + t · s ω = -1`. So the hypothesis is satisfiable only
when `s ≡ 0`: a derivative theorem carrying it is true, compiles, reports axioms
`[propext, Classical.choice, Quot.sound]`, and says nothing whatever about any
nonzero tangent direction. `forall_t_pos_forces_zero` below is that argument, as
a theorem.

Compiling with clean axioms is evidence that a proof proves its statement, never
that the statement is the intended one. The admissibility used here is LOCAL —
`|t| < 1/M` for a score bounded by `M` — which is a real neighbourhood of zero
and is exactly what a derivative at zero needs.
-/
import StatLean.AsymptoticStatistics.Core.EIF
-- `HasDerivAt` is not reachable from the StatLean EIF module; the pathwise
-- derivative statement needs it explicitly.
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
-- The tower property for the iterated mean. NOTE: the generated-certificate
-- template does not import this module, so the section that uses it is inlined
-- into a certificate only when the host says it carries the import; see
-- `src/autoeif/formal/functional_codegen.py::HOST_EXTRA_IMPORTS`.
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

open MeasureTheory
open scoped ENNReal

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


/-! ## The iterated mean: the tower property, proved rather than substituted

`Ψ(P) = E_P[ E_P[Y | m] ]` equals `E_P[Y]` for every law; the model determines the
EIF, not this identity. That equality is the TOWER PROPERTY — Mathlib's
`MeasureTheory.integral_condExp` — and it is a theorem, not a licence to replace
the declared functional by the mean in Python. It is proved here and applied AT
THE PATH MEASURE, for every admissible `t`, so the derivative below really is
the derivative of the iterated mean and not of a functional substituted for it.

This section needs `Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic`
and is therefore inlined into a generated certificate only when the certificate
template imports that module.
-/

section IteratedMean

variable {Ω : Type*} [MeasurableSpace Ω] {ι : Type*} [mι : MeasurableSpace ι]

/-- **Ψ for the iterated mean**: `E_P[ E_P[Y | Z] ]`, conditioning on the
σ-algebra GENERATED BY the declared coordinate `Z`.

The conditioning object is the COORDINATE, not an abstract sub-σ-algebra. That
is not cosmetic. A binder `(m : MeasurableSpace Ω)` is a local instance, so
every later `Measure Ω` / `Measurable s` in the same statement silently
elaborates against `m` instead of the ambient σ-algebra — a statement that looks
right and says something else. `MeasurableSpace.comap Z mι` is a term, so no
such capture is possible. -/
noncomputable def psiIterated (P : Measure Ω) (Z : Ω → ι) (Y : Ω → ℝ) : ℝ :=
  ∫ ω, (P[Y | MeasurableSpace.comap Z mι]) ω ∂P

/-- **The tower property**, at one finite measure.

This is the theorem `iterated_mean` needs, and it is a theorem: `Ψ = E[Y]` for
every finite measure is Mathlib's `integral_condExp`, not a licence to substitute
the kernel in Python. -/
theorem psiIterated_eq_psiMean (Q : Measure Ω) [IsFiniteMeasure Q] (Z : Ω → ι)
    (hZ : Measurable Z) (Y : Ω → ℝ) :
    psiIterated Q Z Y = psiMean Y Q :=
  integral_condExp hZ.comap_le

/-- **The derivative of the iterated mean**, along bounded affine paths.

Obtained by transporting `psiMean_hasDerivAt_affine` across the tower equality.
The transport is *local*: the equality is asserted at the PATH measure, and only
where the path really is a probability measure, `|t| < 1/M` — a neighbourhood of
zero, which is all a derivative at zero needs. Note what this does NOT do: it
does not replace Ψ by the mean and differentiate that instead. The function
being differentiated is `psiIterated` throughout, and the mean-zero hypothesis
on the score makes the path a probability measure, which in particular gives the
finiteness the tower step uses.

SCOPE. Bounded affine paths only, as for `psiMean_hasDerivAt_affine`. -/
theorem psiIterated_hasDerivAt_affine (P : Measure Ω) [IsProbabilityMeasure P]
    (Z : Ω → ι) (hZ : Measurable Z) (Y s : Ω → ℝ) {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) (hsint : Integrable s P)
    (hsmean : ∫ ω, s ω ∂P = 0) (hY : Integrable Y P)
    (hYs : Integrable (fun ω => Y ω * s ω) P) :
    HasDerivAt (fun t => psiIterated (affinePath P s t) Z Y)
      (∫ ω, Y ω * s ω ∂P) 0 := by
  refine (psiMean_hasDerivAt_affine P Y s hM hb hs hY hYs).congr_of_eventuallyEq ?_
  have hball : Metric.ball (0 : ℝ) (1 / M) ∈ nhds (0 : ℝ) :=
    Metric.ball_mem_nhds _ (by positivity)
  filter_upwards [hball] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  haveI := affinePath_isProbabilityMeasure hs hsint hsmean hM hb ht'
  exact psiIterated_eq_psiMean _ Z hZ Y

#print axioms psiIterated_eq_psiMean
#print axioms psiIterated_hasDerivAt_affine

end IteratedMean

/-! ## A nontrivial instance

A source scan for theorem names cannot tell a real theorem from a vacuous one. So the statements above are instantiated
here on an actual probability space, with a score that is **not** identically
zero and a derivative that is **not** zero.

Fair coin on `Bool`; score `s = ±1`; `Y = 1{true}`. Then `E[s] = 0`, `|s| ≤ 1`,
the admissible interval is `|t| < 1`, and `dΨ/dt|₀ = E[Y·s] = 1/2 ≠ 0`. -/

namespace Example

open scoped ENNReal

/-- A fair coin. -/
noncomputable def coin : Measure Bool :=
  (1/2 : ℝ≥0∞) • Measure.dirac true + (1/2 : ℝ≥0∞) • Measure.dirac false

instance : IsProbabilityMeasure coin := by
  constructor
  simp [coin]
  exact ENNReal.inv_two_add_inv_two

theorem integrable_coin (f : Bool → ℝ) : Integrable f coin := by
  have h1 : Integrable f ((1/2 : ℝ≥0∞) • Measure.dirac true) := by
    refine (integrable_smul_measure ?_ ?_).2 (integrable_dirac ?_) <;> simp
  have h2 : Integrable f ((1/2 : ℝ≥0∞) • Measure.dirac false) := by
    refine (integrable_smul_measure ?_ ?_).2 (integrable_dirac ?_) <;> simp
  exact h1.add_measure h2

theorem integral_coin (f : Bool → ℝ) :
    ∫ b, f b ∂coin = (1/2) * f true + (1/2) * f false := by
  have h1 : Integrable f ((1/2 : ℝ≥0∞) • Measure.dirac true) := by
    refine (integrable_smul_measure ?_ ?_).2 (integrable_dirac ?_) <;> simp
  have h2 : Integrable f ((1/2 : ℝ≥0∞) • Measure.dirac false) := by
    refine (integrable_smul_measure ?_ ?_).2 (integrable_dirac ?_) <;> simp
  rw [coin, integral_add_measure h1 h2, integral_smul_measure,
      integral_smul_measure, integral_dirac, integral_dirac]
  simp

/-- A genuinely nonzero score: `+1` on `true`, `-1` on `false`. -/
noncomputable def sCoin : Bool → ℝ := fun b => if b then 1 else -1

/-- The outcome `Y = 1{true}`. -/
noncomputable def yCoin : Bool → ℝ := fun b => if b then 1 else 0

theorem sCoin_ne_zero : sCoin true ≠ 0 := by simp [sCoin]

theorem sCoin_mean_zero : ∫ b, sCoin b ∂coin = 0 := by
  rw [integral_coin]; simp [sCoin]

theorem sCoin_bounded : ∀ b, |sCoin b| ≤ 1 := by
  intro b; cases b <;> simp [sCoin]

/-- `E[Y·s] = 1/2`: the derivative below is not zero. -/
theorem yCoin_sCoin_integral : ∫ b, yCoin b * sCoin b ∂coin = (1 : ℝ) / 2 := by
  rw [integral_coin]; simp [yCoin, sCoin]

/-- **The instantiated derivative.** A real probability space, a nonzero score,
and a nonzero derivative — which the vacuous version could never have had. -/
theorem coin_hasDerivAt :
    HasDerivAt (fun t => psiMean yCoin (affinePath coin sCoin t))
      ((1 : ℝ) / 2) 0 := by
  have h := psiMean_hasDerivAt_affine coin yCoin sCoin one_pos sCoin_bounded
    (Measurable.of_discrete) (integrable_coin _) (integrable_coin _)
  rwa [yCoin_sCoin_integral] at h

/-- And the path really is a probability measure for every admissible `t`. -/
theorem coin_path_isProbabilityMeasure {t : ℝ} (ht : |t| < 1) :
    IsProbabilityMeasure (affinePath coin sCoin t) :=
  affinePath_isProbabilityMeasure Measurable.of_discrete (integrable_coin _)
    sCoin_mean_zero one_pos sCoin_bounded (by simpa using ht)

#print axioms coin_hasDerivAt
#print axioms coin_path_isProbabilityMeasure

end Example

end AutoEIF.PsiDeriv
