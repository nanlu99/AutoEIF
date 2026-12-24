/-
AFFINE-PATH CHAIN LIBRARY: DERIVATIVES OF FUNCTIONALS OF INTEGRALS ALONG BOUNDED
AFFINE SCORE PATHS.

WHAT THIS FILE IS FOR. The frozen prelude `AutoEIF.PsiDeriv` (copied verbatim
below, between the import header and the library block) defines the affine path
`affinePath P s t = P.withDensity (1 + t * s)` and differentiates the MEAN along
it. A functional that is a ratio, a quotient, a square, or a finite sum of such
terms over the cells of a discrete covariate is a composition of finitely many
path integrals `t ↦ ∫ f d(affinePath P s t)`. This file proves, for arbitrary
measurable spaces, arbitrary measures and arbitrary integrands, the derivative
at `t = 0` of those compositions. A statement author then only supplies the
integrands and the side conditions (integrability, a bounded measurable score,
nonzero denominators); the calculus is done here.

HOW IT IS USED AS A BLOCK. The library is the text between the lines
`BEGIN AFFINE PATH CHAIN LIBRARY` and `END AFFINE PATH CHAIN LIBRARY`. It
assumes the imports and `open` lines of the frozen prelude and depends only on
`AutoEIF.PsiDeriv.affinePath`, `affinePath_zero` and `affine_density_pos`,
all fully qualified. It declares no `variable`, no notation, no attribute and no
`set_option`; everything sits in the namespace `AffChain`. Paste it after the
prelude (at top level, or inside any namespace); the lemmas are then available
as `AffChain.<name>`. The same text compiles unchanged as this standalone file.

THE HYPOTHESES, IN EVERY LEMMA. `hM : 0 < M`, `hb : ∀ ω, |s ω| ≤ M`,
`hs : Measurable s`: the score is a bounded measurable function (it need not be
mean zero for the derivative lemmas; mean zero only matters for the path to be a
probability measure, which the prelude proves). The derivative is taken at `0`
and the integrands are only required to be integrable; the integrability of
`f * s` is derived, never assumed. Lemmas that touch masses or constants need
`[IsFiniteMeasure P]`.

THE LEMMAS.
  L1  integral_affinePath, setIntegral_affinePath, integral_ite_affinePath,
      measureReal_affinePath: `∫ f d(P_t) = ∫ f dP + t * ∫ f * s dP` for
      `|t| < 1 / M`, for integrals, set integrals, `if`-integrands and masses.
  L2  hasDerivAt_integral_affinePath and its set / `if` / mass versions:
      `HasDerivAt (fun t => ∫ f d(affinePath P s t)) (∫ f * s dP) 0`.
  L3  hasDerivAt_comp_integrals: chain rule for `g (fun i => ∫ f i d(P_t))`,
      `g : (ι → ℝ) → ℝ` with `HasFDerivAt` at the base point, any finite `ι`
      (e.g. `Fin k`); the `_sum` and `_of_differentiableAt` forms give the
      derivative as `∑ i, ∂ᵢ g * ∫ f i * s dP`. Specialisations: sums,
      differences, products, quotients, squares, powers, a difference of
      ratios, composition with a real function; the cell mean
      `(∫_S f d(P_t)) / P_t(S)`, a ratio of masses, mass times cell mean, mass
      times a product of two cell means, and finite sums over cells or over the
      fibres of a finite-valued covariate (`integral_eq_sum_fiber` turns
      `∑ z, ∫_{Z = z} H z dP` into `∫ H (Z ω) ω dP`).
  L4  weights and bounded factors: integrand `f * w` with `w` bounded; a bounded
      integrand on a finite measure; `L²` integrands.
  L5  roots of estimating equations. Abstract: `hasDerivAt_of_affine_root` (the
      implicit-function formula `T'(0) = -B(τ₀) / A'(τ₀)` for a root `T t` of
      `A τ + t * B τ = 0`) and `continuousAt_root_of_antitone`. Concrete: the
      expectile score `expectileScore α y τ = (y - τ) * (α·1{y > τ} + (1-α)·1{y ≤ τ})`
      with `hasDerivAt_expectile_root_affinePath` (any root function `T`),
      `eventually_exists_expectile_root`, `expectile_pathIntegral_strictAnti`
      (uniqueness) and `hasDerivAt_expectile_sInf_affinePath` (the root defined as
      `sInf {θ | a ≤ θ ∧ θ ≤ b ∧ E_Q[ψ(Y, θ)] ≤ 0}`).
  L6  `MemLp` helpers: bounded factor, finite-valued covariate factor,
      `if`-integrand, `L⁴ · L⁴ ⊆ L²`, integrable product of two `L²` functions,
      centred cell integrand has mean zero.

WORKED EXAMPLE (ratio of integrals over a binary cell). Let `θ(Q) =
(∫ Y * 1{A = 1} dQ) / Q.real {A = 1}`; show it is differentiable along
`affinePath P s` with derivative `∫ phi * s dP`, `phi = 1{A = 1} (Y - m) / π`,
`m = (∫ (if A = 1 then Y else 0) dP) / π`, `π = P.real {A = 1}`:

    have hS : MeasurableSet {ω | A ω = 1} := ...
    have h := AffChain.hasDerivAt_cellMean_ite_affinePath (p := fun ω => A ω = 1)
      hM hb hs hS hY hπ          -- hY : Integrable Y P, hπ : P.real {A = 1} ≠ 0
    -- h : HasDerivAt (fun t => (∫ (if A = 1 then Y else 0) d(P_t)) / (P_t).real {A = 1})
    --       ((∫ (if A = 1 then (Y - m) * s else 0) dP) / π) 0
    -- the derivative equals `∫ phi * s dP` after pulling `1 / π` out of the integral.

For a functional that is a finite sum over a discrete covariate `Z`, prove one
`HasDerivAt` per cell with the cell lemmas (or use the `fiber` lemma directly),
combine with `HasDerivAt.fun_sum`, and rewrite the sum of cell integrals as one
integral with `integral_eq_sum_fiber`.

NOT ESTABLISHED. This is differentiability along ONE path class (bounded
measurable scores, density `1 + t * s`), exactly as in the prelude; it is not
`PathwiseDifferentiableAt`. No lemma here asserts anything about the functional
itself beyond its derivative at the base point.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal
open scoped InnerProductSpace

/-! ## Inlined from `lean/proofs/PsiDeriv.lean`

Verbatim, so this certificate is self-contained: a reader re-checking
it needs only `lean` and the pinned StatLean, not an AutoEIF checkout. -/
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

-- ============================================================================
-- BEGIN AFFINE PATH CHAIN LIBRARY
-- ============================================================================
namespace AffChain

open MeasureTheory Filter Topology

/-! ### Admissibility and integrability -/

/-- The admissible neighbourhood of `t = 0` for a score bounded by `M > 0`:
`|t| < 1 / M` is a neighbourhood of `0` in `ℝ`. -/
theorem eventually_abs_lt_inv {M : ℝ} (hM : 0 < M) :
    ∀ᶠ t : ℝ in 𝓝 0, |t| < 1 / M := by
  have hball : Metric.ball (0 : ℝ) (1 / M) ∈ 𝓝 (0 : ℝ) :=
    Metric.ball_mem_nhds _ (by positivity)
  filter_upwards [hball] with t ht
  simpa [Real.dist_eq] using ht

/-- If `f` is `P`-integrable and `s` is measurable and bounded by `M`, then `f * s` is
`P`-integrable. No mean-zero or probability hypothesis is used. -/
theorem integrable_mul_score {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {f : Ω → ℝ} (hf : Integrable f P) :
    Integrable (fun ω => f ω * s ω) P :=
  hf.mul_bdd hs.aestronglyMeasurable
    (Filter.Eventually.of_forall (fun ω => by simpa [Real.norm_eq_abs] using hb ω))

/-- `Integrable (f * g)` for `f` integrable and `g` measurable and bounded by `B`. -/
theorem integrable_mul_bounded {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {g : Ω → ℝ} {B : ℝ} (hb : ∀ ω, |g ω| ≤ B) (hg : Measurable g)
    {f : Ω → ℝ} (hf : Integrable f P) :
    Integrable (fun ω => f ω * g ω) P :=
  integrable_mul_score hb hg hf

/-! ### L1: the integral along the path is affine in `t` -/

/-- **L1, pointwise-admissible form.** Let `s` be measurable, `f` and `f * s` be
`P`-integrable, and `0 ≤ 1 + t * s ω` for every `ω`. Then
`∫ f d(affinePath P s t) = ∫ f dP + t * ∫ f * s dP`.
`P` is an arbitrary measure (no finiteness or mean-zero hypothesis). -/
theorem integral_affinePath_of_nonneg {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} (hs : Measurable s) {f : Ω → ℝ} (hf : Integrable f P)
    (hfs : Integrable (fun ω => f ω * s ω) P) {t : ℝ}
    (hpos : ∀ ω, 0 ≤ 1 + t * s ω) :
    ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t)
      = ∫ ω, f ω ∂P + t * ∫ ω, f ω * s ω ∂P := by
  have hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal
  have hfin : ∀ᵐ ω ∂P, ENNReal.ofReal (1 + t * s ω) < ⊤ :=
    Filter.Eventually.of_forall (fun ω => ENNReal.ofReal_lt_top)
  unfold AutoEIF.PsiDeriv.affinePath
  rw [integral_withDensity_eq_integral_toReal_smul hmeas hfin]
  have key : ∀ ω, (ENNReal.ofReal (1 + t * s ω)).toReal • f ω
      = f ω + t * (f ω * s ω) := by
    intro ω
    rw [smul_eq_mul, ENNReal.toReal_ofReal (hpos ω)]
    ring
  simp only [key]
  rw [integral_add hf (hfs.const_mul t), integral_const_mul]

/-- **L1.** Let `s` be measurable with `|s| ≤ M` (`M > 0`) and `f` be `P`-integrable.
For every `t` with `|t| < 1 / M`,
`∫ f d(affinePath P s t) = ∫ f dP + t * ∫ f * s dP`.
The integrability of `f * s` is derived, not assumed. `P` is an arbitrary measure. -/
theorem integral_affinePath {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {f : Ω → ℝ} (hf : Integrable f P) {t : ℝ} (ht : |t| < 1 / M) :
    ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t)
      = ∫ ω, f ω ∂P + t * ∫ ω, f ω * s ω ∂P :=
  integral_affinePath_of_nonneg hs hf (integrable_mul_score hb hs hf)
    (fun ω => (AutoEIF.PsiDeriv.affine_density_pos hM hb ht ω).le)

/-- **L1 for sets.** For `S` measurable, `f` integrable, `|s| ≤ M`, `|t| < 1 / M`:
`∫_S f d(affinePath P s t) = ∫_S f dP + t * ∫_S f * s dP`. -/
theorem setIntegral_affinePath {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {S : Set Ω} (hS : MeasurableSet S)
    {f : Ω → ℝ} (hf : Integrable f P) {t : ℝ} (ht : |t| < 1 / M) :
    ∫ ω in S, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t)
      = (∫ ω in S, f ω ∂P) + t * ∫ ω in S, f ω * s ω ∂P := by
  rw [← integral_indicator hS, ← integral_indicator hS, ← integral_indicator hS]
  have h := integral_affinePath hM hb hs (hf.indicator hS) ht
  have hind : ∀ ω, S.indicator f ω * s ω = S.indicator (fun ω => f ω * s ω) ω := by
    intro ω
    by_cases hω : ω ∈ S <;> simp [Set.indicator, hω]
  simp only [hind] at h
  exact h

/-- **L1 for a conditionally defined integrand** (the `if p ω then f ω else 0` form
used for cell integrals): for `{ω | p ω}` measurable,
`∫ (if p ω then f ω else 0) d(affinePath P s t)
  = ∫ (if p ω then f ω else 0) dP + t * ∫ (if p ω then f ω * s ω else 0) dP`. -/
theorem integral_ite_affinePath {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {p : Ω → Prop} [DecidablePred p] (hp : MeasurableSet {ω | p ω})
    {f : Ω → ℝ} (hf : Integrable f P) {t : ℝ} (ht : |t| < 1 / M) :
    ∫ ω, (if p ω then f ω else 0) ∂(AutoEIF.PsiDeriv.affinePath P s t)
      = (∫ ω, (if p ω then f ω else 0) ∂P)
        + t * ∫ ω, (if p ω then f ω * s ω else 0) ∂P := by
  have e1 : (fun ω => if p ω then f ω else 0) = {ω | p ω}.indicator f := by
    funext ω
    by_cases h : p ω <;> simp [Set.indicator, h]
  have e2 : (fun ω => if p ω then f ω * s ω else 0)
      = {ω | p ω}.indicator (fun ω => f ω * s ω) := by
    funext ω
    by_cases h : p ω <;> simp [Set.indicator, h]
  rw [e1, e2, integral_indicator hp, integral_indicator hp, integral_indicator hp]
  exact setIntegral_affinePath hM hb hs hp hf ht

/-- **L1 for masses.** For `P` finite, `S` measurable, `|s| ≤ M`, `|t| < 1 / M`:
`(affinePath P s t).real S = P.real S + t * ∫_S s dP`. -/
theorem measureReal_affinePath {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {S : Set Ω} (hS : MeasurableSet S) {t : ℝ} (ht : |t| < 1 / M) :
    (AutoEIF.PsiDeriv.affinePath P s t).real S
      = P.real S + t * ∫ ω in S, s ω ∂P := by
  have h := setIntegral_affinePath hM hb hs hS
    (integrable_const (1 : ℝ) : Integrable (fun _ : Ω => (1 : ℝ)) P) ht
  simp only [setIntegral_const, smul_eq_mul, mul_one, one_mul] at h
  exact h

/-! ### L2: derivatives at `t = 0` -/

/-- **L2.** `HasDerivAt (fun t => ∫ f d(affinePath P s t)) (∫ f * s dP) 0`, for `f`
integrable and `s` measurable with `|s| ≤ M`, `M > 0`. The function is the actual
function of `t` (clipped density outside `|t| < 1 / M`), not an affine surrogate. -/
theorem hasDerivAt_integral_affinePath {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {f : Ω → ℝ} (hf : Integrable f P) :
    HasDerivAt (fun t => ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (∫ ω, f ω * s ω ∂P) 0 := by
  have hbase : HasDerivAt
      (fun t : ℝ => ∫ ω, f ω ∂P + t * ∫ ω, f ω * s ω ∂P)
      (∫ ω, f ω * s ω ∂P) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
      (∫ ω, f ω * s ω ∂P)).const_add (∫ ω, f ω ∂P)
  refine hbase.congr_of_eventuallyEq ?_
  filter_upwards [eventually_abs_lt_inv hM] with t ht
  exact integral_affinePath hM hb hs hf ht

/-- **L2 for sets**: `d/dt ∫_S f d(P_t) |₀ = ∫_S f * s dP`, `S` measurable. -/
theorem hasDerivAt_setIntegral_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {S : Set Ω} (hS : MeasurableSet S)
    {f : Ω → ℝ} (hf : Integrable f P) :
    HasDerivAt (fun t => ∫ ω in S, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (∫ ω in S, f ω * s ω ∂P) 0 := by
  have hbase : HasDerivAt
      (fun t : ℝ => (∫ ω in S, f ω ∂P) + t * ∫ ω in S, f ω * s ω ∂P)
      (∫ ω in S, f ω * s ω ∂P) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
      (∫ ω in S, f ω * s ω ∂P)).const_add (∫ ω in S, f ω ∂P)
  refine hbase.congr_of_eventuallyEq ?_
  filter_upwards [eventually_abs_lt_inv hM] with t ht
  exact setIntegral_affinePath hM hb hs hS hf ht

/-- **L2 for a conditionally defined integrand** (`if p ω then f ω else 0`). -/
theorem hasDerivAt_integral_ite_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {p : Ω → Prop} [DecidablePred p]
    (hp : MeasurableSet {ω | p ω}) {f : Ω → ℝ} (hf : Integrable f P) :
    HasDerivAt
      (fun t => ∫ ω, (if p ω then f ω else 0) ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (∫ ω, (if p ω then f ω * s ω else 0) ∂P) 0 := by
  have hbase : HasDerivAt
      (fun t : ℝ => (∫ ω, (if p ω then f ω else 0) ∂P)
        + t * ∫ ω, (if p ω then f ω * s ω else 0) ∂P)
      (∫ ω, (if p ω then f ω * s ω else 0) ∂P) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
      (∫ ω, (if p ω then f ω * s ω else 0) ∂P)).const_add
        (∫ ω, (if p ω then f ω else 0) ∂P)
  refine hbase.congr_of_eventuallyEq ?_
  filter_upwards [eventually_abs_lt_inv hM] with t ht
  exact integral_ite_affinePath hM hb hs hp hf ht

/-- **L2 for masses**: `d/dt (affinePath P s t).real S |₀ = ∫_S s dP`, `P` finite,
`S` measurable. (For a probability measure and a mean-zero `s` the mass of the
whole space is constant; for a proper `S` this is the usual cell-mass derivative.) -/
theorem hasDerivAt_measureReal_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {S : Set Ω} (hS : MeasurableSet S) :
    HasDerivAt (fun t => (AutoEIF.PsiDeriv.affinePath P s t).real S)
      (∫ ω in S, s ω ∂P) 0 := by
  have hbase : HasDerivAt
      (fun t : ℝ => P.real S + t * ∫ ω in S, s ω ∂P)
      (∫ ω in S, s ω ∂P) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
      (∫ ω in S, s ω ∂P)).const_add (P.real S)
  refine hbase.congr_of_eventuallyEq ?_
  filter_upwards [eventually_abs_lt_inv hM] with t ht
  exact measureReal_affinePath hM hb hs hS ht

/-! ### L3: chain rule for functions of finitely many path integrals -/

/-- The vector of path integrals `t ↦ (∫ f i d(affinePath P s t))_i` is differentiable
at `0` with derivative `(∫ f i * s dP)_i`, for any index type. -/
theorem hasDerivAt_integrals_pi {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {ι : Type*} {f : ι → Ω → ℝ} (hf : ∀ i, Integrable (f i) P) :
    HasDerivAt (fun t => fun i => ∫ ω, f i ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (fun i => ∫ ω, f i ω * s ω ∂P) 0 :=
  hasDerivAt_pi.2 (fun i => hasDerivAt_integral_affinePath hM hb hs (hf i))

/-- **L3, chain rule.** Let `f i` (`i : ι`, `ι` a finite type, e.g. `Fin k`) be
`P`-integrable, `s` measurable with `|s| ≤ M`, `M > 0`, and `g : (ι → ℝ) → ℝ` have
Fréchet derivative `g'` at the point `(∫ f i dP)_i`. Then
`t ↦ g ((∫ f i d(affinePath P s t))_i)` has derivative `g' ((∫ f i * s dP)_i)` at `0`. -/
theorem hasDerivAt_comp_integrals {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {ι : Type*} [Fintype ι] {f : ι → Ω → ℝ} (hf : ∀ i, Integrable (f i) P)
    {g : (ι → ℝ) → ℝ} {g' : (ι → ℝ) →L[ℝ] ℝ}
    (hg : HasFDerivAt g g' (fun i => ∫ ω, f i ω ∂P)) :
    HasDerivAt (fun t => g (fun i => ∫ ω, f i ω ∂(AutoEIF.PsiDeriv.affinePath P s t)))
      (g' (fun i => ∫ ω, f i ω * s ω ∂P)) 0 := by
  have hc := hasDerivAt_integrals_pi hM hb hs hf
  have e : ((fun t : ℝ => fun i => ∫ ω, f i ω ∂(AutoEIF.PsiDeriv.affinePath P s t)) 0)
      = fun i => ∫ ω, f i ω ∂P := by
    funext i
    simp [AutoEIF.PsiDeriv.affinePath_zero]
  have hg0 : HasFDerivAt g g'
      ((fun t : ℝ => fun i => ∫ ω, f i ω ∂(AutoEIF.PsiDeriv.affinePath P s t)) 0) := by
    rw [e]
    exact hg
  exact hg0.comp_hasDerivAt 0 hc

/-- A continuous linear functional on `ι → ℝ` is the sum of its values on the
coordinate vectors, weighted by the coordinates. -/
theorem clm_apply_eq_sum {ι : Type*} [Fintype ι] [DecidableEq ι]
    (g' : (ι → ℝ) →L[ℝ] ℝ) (v : ι → ℝ) :
    g' v = ∑ i, v i * g' (Pi.single i 1) := by
  have hv : v = ∑ i, v i • (Pi.single i (1 : ℝ) : ι → ℝ) := by
    ext j
    simp [Finset.sum_apply, Pi.single_apply]
  conv_lhs => rw [hv]
  simp [map_sum, map_smul]

/-- **L3 with partial derivatives.** Same as `hasDerivAt_comp_integrals`, with the
derivative written as `∑ i, (∂ᵢ g) * ∫ f i * s dP`, where `∂ᵢ g = g' (Pi.single i 1)`
is the `i`-th partial derivative. -/
theorem hasDerivAt_comp_integrals_sum {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {ι : Type*} [Fintype ι] [DecidableEq ι] {f : ι → Ω → ℝ}
    (hf : ∀ i, Integrable (f i) P)
    {g : (ι → ℝ) → ℝ} {g' : (ι → ℝ) →L[ℝ] ℝ}
    (hg : HasFDerivAt g g' (fun i => ∫ ω, f i ω ∂P)) :
    HasDerivAt (fun t => g (fun i => ∫ ω, f i ω ∂(AutoEIF.PsiDeriv.affinePath P s t)))
      (∑ i, g' (Pi.single i 1) * ∫ ω, f i ω * s ω ∂P) 0 := by
  have h := hasDerivAt_comp_integrals hM hb hs hf hg
  rw [clm_apply_eq_sum] at h
  simpa [mul_comm] using h

/-- **L3 for a differentiable `g`**: the derivative is
`∑ i, (fderiv ℝ g x) (Pi.single i 1) * ∫ f i * s dP`, `x = (∫ f i dP)_i`. -/
theorem hasDerivAt_comp_integrals_of_differentiableAt {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {ι : Type*} [Fintype ι] [DecidableEq ι] {f : ι → Ω → ℝ}
    (hf : ∀ i, Integrable (f i) P) {g : (ι → ℝ) → ℝ}
    (hg : DifferentiableAt ℝ g (fun i => ∫ ω, f i ω ∂P)) :
    HasDerivAt (fun t => g (fun i => ∫ ω, f i ω ∂(AutoEIF.PsiDeriv.affinePath P s t)))
      (∑ i, (fderiv ℝ g (fun i => ∫ ω, f i ω ∂P)) (Pi.single i 1)
        * ∫ ω, f i ω * s ω ∂P) 0 :=
  hasDerivAt_comp_integrals_sum hM hb hs hf hg.hasFDerivAt

/-! ### Specialisations at the level of integrals

In each statement `D f` abbreviates `∫ f * s dP` and all base-point values are
integrals against `P` itself (`affinePath P s 0 = P` is already used). -/

/-- Composition with a differentiable real function: if `φ` has derivative `φ'` at
`∫ f dP`, then `t ↦ φ (∫ f d(affinePath P s t))` has derivative `φ' * ∫ f * s dP`. -/
theorem hasDerivAt_comp_real_integral {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {f : Ω → ℝ} (hf : Integrable f P) {φ : ℝ → ℝ} {φ' : ℝ}
    (hφ : HasDerivAt φ φ' (∫ ω, f ω ∂P)) :
    HasDerivAt (fun t => φ (∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t)))
      (φ' * ∫ ω, f ω * s ω ∂P) 0 := by
  have hφ0 : HasDerivAt φ φ'
      ((fun t => ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t)) 0) := by
    simpa [AutoEIF.PsiDeriv.affinePath_zero] using hφ
  exact hφ0.comp 0 (hasDerivAt_integral_affinePath hM hb hs hf)

/-- Sum of two path integrals. -/
theorem hasDerivAt_integral_add_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {f g : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P) :
    HasDerivAt (fun t => ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t)
        + ∫ ω, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (∫ ω, f ω * s ω ∂P + ∫ ω, g ω * s ω ∂P) 0 :=
  (hasDerivAt_integral_affinePath hM hb hs hf).fun_add
    (hasDerivAt_integral_affinePath hM hb hs hg)

/-- Difference of two path integrals. -/
theorem hasDerivAt_integral_sub_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {f g : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P) :
    HasDerivAt (fun t => ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t)
        - ∫ ω, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (∫ ω, f ω * s ω ∂P - ∫ ω, g ω * s ω ∂P) 0 :=
  (hasDerivAt_integral_affinePath hM hb hs hf).fun_sub
    (hasDerivAt_integral_affinePath hM hb hs hg)

/-- Product of two path integrals:
`d/dt (∫ f)(∫ g) = (∫ f s) (∫ g) + (∫ f) (∫ g s)`. -/
theorem hasDerivAt_integral_mul_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {f g : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P) :
    HasDerivAt (fun t => (∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
        * ∫ ω, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      ((∫ ω, f ω * s ω ∂P) * (∫ ω, g ω ∂P)
        + (∫ ω, f ω ∂P) * ∫ ω, g ω * s ω ∂P) 0 := by
  have h := (hasDerivAt_integral_affinePath hM hb hs hf).fun_mul
    (hasDerivAt_integral_affinePath hM hb hs hg)
  simpa only [AutoEIF.PsiDeriv.affinePath_zero] using h

/-- Quotient of two path integrals, the denominator being nonzero at `P`:
`d/dt (∫ f)/(∫ g) = ((∫ f s)(∫ g) - (∫ f)(∫ g s)) / (∫ g)^2`. -/
theorem hasDerivAt_integral_div_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {f g : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P)
    (hg0 : ∫ ω, g ω ∂P ≠ 0) :
    HasDerivAt (fun t => (∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
        / ∫ ω, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (((∫ ω, f ω * s ω ∂P) * (∫ ω, g ω ∂P)
        - (∫ ω, f ω ∂P) * ∫ ω, g ω * s ω ∂P) / (∫ ω, g ω ∂P) ^ 2) 0 := by
  have h := (hasDerivAt_integral_affinePath hM hb hs hf).fun_div
    (hasDerivAt_integral_affinePath hM hb hs hg)
    (by simpa [AutoEIF.PsiDeriv.affinePath_zero] using hg0)
  simpa only [AutoEIF.PsiDeriv.affinePath_zero] using h

/-- Square of a path integral: `d/dt (∫ f)^2 = 2 (∫ f) (∫ f s)`. -/
theorem hasDerivAt_integral_sq_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {f : Ω → ℝ} (hf : Integrable f P) :
    HasDerivAt (fun t => (∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t)) ^ 2)
      (2 * (∫ ω, f ω ∂P) * ∫ ω, f ω * s ω ∂P) 0 := by
  have h := (hasDerivAt_integral_affinePath hM hb hs hf).fun_pow 2
  simp only [AutoEIF.PsiDeriv.affinePath_zero] at h
  convert h using 1
  norm_num

/-- Natural power of a path integral:
`d/dt (∫ f)^n = n (∫ f)^(n-1) (∫ f s)`. -/
theorem hasDerivAt_integral_pow_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {f : Ω → ℝ} (hf : Integrable f P) (n : ℕ) :
    HasDerivAt (fun t => (∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t)) ^ n)
      ((n : ℝ) * (∫ ω, f ω ∂P) ^ (n - 1) * ∫ ω, f ω * s ω ∂P) 0 := by
  have h := (hasDerivAt_integral_affinePath hM hb hs hf).fun_pow n
  simpa only [AutoEIF.PsiDeriv.affinePath_zero] using h

/-- Difference of two ratios of path integrals (denominators nonzero at `P`), e.g. a
risk difference or a difference of conditional means. -/
theorem hasDerivAt_ratio_sub_ratio_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {f₁ g₁ f₂ g₂ : Ω → ℝ} (hf₁ : Integrable f₁ P)
    (hg₁ : Integrable g₁ P) (hf₂ : Integrable f₂ P) (hg₂ : Integrable g₂ P)
    (hg₁0 : ∫ ω, g₁ ω ∂P ≠ 0) (hg₂0 : ∫ ω, g₂ ω ∂P ≠ 0) :
    HasDerivAt (fun t =>
        (∫ ω, f₁ ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (∫ ω, g₁ ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
        - (∫ ω, f₂ ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (∫ ω, g₂ ω ∂(AutoEIF.PsiDeriv.affinePath P s t)))
      (((∫ ω, f₁ ω * s ω ∂P) * (∫ ω, g₁ ω ∂P)
          - (∫ ω, f₁ ω ∂P) * ∫ ω, g₁ ω * s ω ∂P) / (∫ ω, g₁ ω ∂P) ^ 2
        - ((∫ ω, f₂ ω * s ω ∂P) * (∫ ω, g₂ ω ∂P)
          - (∫ ω, f₂ ω ∂P) * ∫ ω, g₂ ω * s ω ∂P) / (∫ ω, g₂ ω ∂P) ^ 2) 0 :=
  (hasDerivAt_integral_div_affinePath hM hb hs hf₁ hg₁ hg₁0).fun_sub
    (hasDerivAt_integral_div_affinePath hM hb hs hf₂ hg₂ hg₂0)

/-! ### L4: weights and bounded factors -/

/-- **L4.** `∫ (f * w) d(affinePath P s t)` with a bounded measurable weight `w`
(`|w| ≤ B`) and `f` integrable: derivative `∫ f * w * s dP`. -/
theorem hasDerivAt_integral_mul_bounded_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {w : Ω → ℝ} {B : ℝ} (hwb : ∀ ω, |w ω| ≤ B)
    (hw : Measurable w) {f : Ω → ℝ} (hf : Integrable f P) :
    HasDerivAt (fun t => ∫ ω, f ω * w ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (∫ ω, f ω * w ω * s ω ∂P) 0 :=
  hasDerivAt_integral_affinePath hM hb hs (integrable_mul_bounded hwb hw hf)

/-- **L4, bounded integrand on a finite measure.** If `f` is measurable with `|f| ≤ B`
and `P` is finite, then `∫ f d(affinePath P s t)` has derivative `∫ f * s dP`. -/
theorem hasDerivAt_integral_bounded_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {f : Ω → ℝ} {B : ℝ}
    (hfb : ∀ ω, |f ω| ≤ B) (hf : Measurable f) :
    HasDerivAt (fun t => ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (∫ ω, f ω * s ω ∂P) 0 :=
  hasDerivAt_integral_affinePath hM hb hs
    (Integrable.of_bound hf.aestronglyMeasurable B
      (Filter.Eventually.of_forall (fun ω => by simpa [Real.norm_eq_abs] using hfb ω)))

/-- **L4, `L²` integrand.** If `f ∈ L²(P)` for a finite measure, then `f` is
integrable and `∫ f d(affinePath P s t)` has derivative `∫ f * s dP`. -/
theorem hasDerivAt_integral_memLp_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {f : Ω → ℝ} (hf : MemLp f 2 P) :
    HasDerivAt (fun t => ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (∫ ω, f ω * s ω ∂P) 0 :=
  hasDerivAt_integral_affinePath hM hb hs (hf.integrable (by norm_num))

/-- Product of two `L²` functions with the score: if `f, g ∈ L²(P)`, the integral
`∫ f * g d(affinePath P s t)` has derivative `∫ f * g * s dP` (`f * g` is integrable
by Hölder; `P` finite). -/
theorem hasDerivAt_integral_memLp_mul_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {f g : Ω → ℝ}
    (hf : MemLp f 2 P) (hg : MemLp g 2 P) :
    HasDerivAt (fun t => ∫ ω, f ω * g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (∫ ω, f ω * g ω * s ω ∂P) 0 :=
  hasDerivAt_integral_affinePath hM hb hs (hf.integrable_mul hg)

/-! ### Cells: masses, cell means, and their finite sums

A *cell* is a measurable set `S`. The cell mean of `f` under a measure `Q` is
`(∫_S f dQ) / Q.real S`. All lemmas below take the base measure `P` finite and
a cell of nonzero `P`-mass; the cell mean along the path is a quotient of two
affine functions of `t`. -/

/-- A bounded measurable score is integrable on a finite measure. -/
theorem integrable_score {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) : Integrable s P :=
  Integrable.of_bound hs.aestronglyMeasurable M
    (Filter.Eventually.of_forall (fun ω => by simpa [Real.norm_eq_abs] using hb ω))

/-- The fibre `{ω | Z ω = z}` of a measurable map into a countable-discrete
(`MeasurableSingletonClass`) type is measurable. -/
theorem measurableSet_fiber {Ω κ : Type*} [MeasurableSpace Ω] [MeasurableSpace κ]
    [MeasurableSingletonClass κ] {Z : Ω → κ} (hZ : Measurable Z) (z : κ) :
    MeasurableSet {ω | Z ω = z} :=
  hZ (measurableSet_singleton z)

/-- `∫ (if p ω then f ω else 0) dμ = ∫_{p} f dμ` for a measurable predicate. -/
theorem integral_ite_eq_setIntegral {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {p : Ω → Prop} [DecidablePred p] (hp : MeasurableSet {ω | p ω}) (f : Ω → ℝ) :
    ∫ ω, (if p ω then f ω else 0) ∂μ = ∫ ω in {ω | p ω}, f ω ∂μ := by
  have e : (fun ω => if p ω then f ω else 0) = {ω | p ω}.indicator f := by
    funext ω
    by_cases h : p ω <;> simp [Set.indicator, h]
  rw [e, integral_indicator hp]

/-- Linearity on a cell: for `f * s`, `g * s`, `s` integrable on `S`,
`∫_S (f * a + g * b - c) * s dP = a ∫_S f s + b ∫_S g s - c ∫_S s`. -/
theorem setIntegral_comb {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s f g : Ω → ℝ} {S : Set Ω}
    (hfs : IntegrableOn (fun ω => f ω * s ω) S P)
    (hgs : IntegrableOn (fun ω => g ω * s ω) S P) (hsI : IntegrableOn s S P)
    (a b c : ℝ) :
    ∫ ω in S, (f ω * a + g ω * b - c) * s ω ∂P
      = a * (∫ ω in S, f ω * s ω ∂P) + b * (∫ ω in S, g ω * s ω ∂P)
        - c * ∫ ω in S, s ω ∂P := by
  have e : ∀ ω, (f ω * a + g ω * b - c) * s ω
      = a * (f ω * s ω) + b * (g ω * s ω) - c * s ω := fun ω => by ring
  simp only [e]
  have h1 : IntegrableOn (fun ω => a * (f ω * s ω)) S P := hfs.const_mul a
  have h2 : IntegrableOn (fun ω => b * (g ω * s ω)) S P := hgs.const_mul b
  have h3 : IntegrableOn (fun ω => c * s ω) S P := hsI.const_mul c
  have h12 : IntegrableOn (fun ω => a * (f ω * s ω) + b * (g ω * s ω)) S P := h1.add h2
  rw [integral_sub h12 h3, integral_add h1 h2,
    integral_const_mul, integral_const_mul, integral_const_mul]

/-- **Cell mean along the path.** For `S` measurable with `P.real S ≠ 0` and `f`
integrable,
`d/dt [ (∫_S f d(P_t)) / (P_t).real S ] |₀ = (∫_S (f - m) * s dP) / P.real S`
with `m = (∫_S f dP) / P.real S` the cell mean at `P`. -/
theorem hasDerivAt_cellMean_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {S : Set Ω} (hS : MeasurableSet S)
    {f : Ω → ℝ} (hf : Integrable f P) (hS0 : P.real S ≠ 0) :
    HasDerivAt
      (fun t => (∫ ω in S, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
        / (AutoEIF.PsiDeriv.affinePath P s t).real S)
      ((∫ ω in S, (f ω - (∫ ω in S, f ω ∂P) / P.real S) * s ω ∂P) / P.real S) 0 := by
  have hc := hasDerivAt_setIntegral_affinePath hM hb hs hS hf
  have hd := hasDerivAt_measureReal_affinePath hM hb hs hS (P := P)
  have h := hc.fun_div hd (by simpa [AutoEIF.PsiDeriv.affinePath_zero] using hS0)
  simp only [AutoEIF.PsiDeriv.affinePath_zero] at h
  refine h.congr_deriv ?_
  have hfs : IntegrableOn (fun ω => f ω * s ω) S P :=
    (integrable_mul_score hb hs hf).integrableOn
  have hsI : IntegrableOn s S P := (integrable_score hb hs).integrableOn
  have e : ∀ ω, (f ω - (∫ ω in S, f ω ∂P) / P.real S) * s ω
      = f ω * s ω - ((∫ ω in S, f ω ∂P) / P.real S) * s ω := fun ω => by ring
  simp only [e]
  rw [integral_sub hfs (hsI.const_mul _), integral_const_mul]
  field_simp

/-- **Cell mean along the path, `if`-form.** For `{ω | p ω}` measurable with
`P.real {ω | p ω} ≠ 0`:
`d/dt [ (∫ (if p ω then f ω else 0) d(P_t)) / (P_t).real {p} ] |₀
   = (∫ (if p ω then (f ω - m) * s ω else 0) dP) / P.real {p}`,
`m = (∫ (if p ω then f ω else 0) dP) / P.real {p}`. -/
theorem hasDerivAt_cellMean_ite_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {p : Ω → Prop} [DecidablePred p]
    (hp : MeasurableSet {ω | p ω}) {f : Ω → ℝ} (hf : Integrable f P)
    (hp0 : P.real {ω | p ω} ≠ 0) :
    HasDerivAt
      (fun t => (∫ ω, (if p ω then f ω else 0) ∂(AutoEIF.PsiDeriv.affinePath P s t))
        / (AutoEIF.PsiDeriv.affinePath P s t).real {ω | p ω})
      ((∫ ω, (if p ω then (f ω
          - (∫ ω, (if p ω then f ω else 0) ∂P) / P.real {ω | p ω}) * s ω else 0) ∂P)
        / P.real {ω | p ω}) 0 := by
  simp only [integral_ite_eq_setIntegral hp]
  exact hasDerivAt_cellMean_affinePath hM hb hs hp hf hp0

/-- **Ratio of masses** (a conditional probability `P_t(S₁ | S₂)` or `P_t(S₁ ∩ S₂) /
P_t(S₂)`): for `P.real S₂ ≠ 0`,
`d/dt [ (P_t).real S₁ / (P_t).real S₂ ] |₀
   = ((∫_{S₁} s dP) * P.real S₂ - P.real S₁ * ∫_{S₂} s dP) / (P.real S₂)^2`. -/
theorem hasDerivAt_mass_div_mass_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {S₁ S₂ : Set Ω}
    (hS₁ : MeasurableSet S₁) (hS₂ : MeasurableSet S₂) (hS₂0 : P.real S₂ ≠ 0) :
    HasDerivAt
      (fun t => (AutoEIF.PsiDeriv.affinePath P s t).real S₁
        / (AutoEIF.PsiDeriv.affinePath P s t).real S₂)
      (((∫ ω in S₁, s ω ∂P) * P.real S₂ - P.real S₁ * ∫ ω in S₂, s ω ∂P)
        / (P.real S₂) ^ 2) 0 := by
  have h := (hasDerivAt_measureReal_affinePath hM hb hs hS₁ (P := P)).fun_div
    (hasDerivAt_measureReal_affinePath hM hb hs hS₂ (P := P))
    (by simpa [AutoEIF.PsiDeriv.affinePath_zero] using hS₂0)
  simpa only [AutoEIF.PsiDeriv.affinePath_zero] using h

/-- **Ratio of two cell integrals** (different cells and integrands), denominator
nonzero at `P`. -/
theorem hasDerivAt_setIntegral_div_setIntegral_affinePath {Ω : Type*}
    [MeasurableSpace Ω] {P : Measure Ω} {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {S₁ S₂ : Set Ω}
    (hS₁ : MeasurableSet S₁) (hS₂ : MeasurableSet S₂) {f g : Ω → ℝ}
    (hf : Integrable f P) (hg : Integrable g P) (hg0 : ∫ ω in S₂, g ω ∂P ≠ 0) :
    HasDerivAt
      (fun t => (∫ ω in S₁, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
        / ∫ ω in S₂, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (((∫ ω in S₁, f ω * s ω ∂P) * (∫ ω in S₂, g ω ∂P)
        - (∫ ω in S₁, f ω ∂P) * ∫ ω in S₂, g ω * s ω ∂P)
        / (∫ ω in S₂, g ω ∂P) ^ 2) 0 := by
  have h := (hasDerivAt_setIntegral_affinePath hM hb hs hS₁ hf).fun_div
    (hasDerivAt_setIntegral_affinePath hM hb hs hS₂ hg)
    (by simpa [AutoEIF.PsiDeriv.affinePath_zero] using hg0)
  simpa only [AutoEIF.PsiDeriv.affinePath_zero] using h

/-- **Mass times cell mean** on two different cells (the pattern
`Q(Z = z) * E_Q[f | A = a, Z = z]`), `P.real S₂ ≠ 0`:
`d/dt [ (P_t).real S₁ * ((∫_{S₂} f d(P_t)) / (P_t).real S₂) ] |₀
   = (∫_{S₁} s dP) * m + P.real S₁ * ((∫_{S₂} (f - m) * s dP) / P.real S₂)`,
`m = (∫_{S₂} f dP) / P.real S₂`. -/
theorem hasDerivAt_mass_mul_cellMean_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {S₁ S₂ : Set Ω}
    (hS₁ : MeasurableSet S₁) (hS₂ : MeasurableSet S₂) {f : Ω → ℝ}
    (hf : Integrable f P) (hS₂0 : P.real S₂ ≠ 0) :
    HasDerivAt
      (fun t => (AutoEIF.PsiDeriv.affinePath P s t).real S₁
        * ((∫ ω in S₂, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (AutoEIF.PsiDeriv.affinePath P s t).real S₂))
      ((∫ ω in S₁, s ω ∂P) * ((∫ ω in S₂, f ω ∂P) / P.real S₂)
        + P.real S₁
          * ((∫ ω in S₂, (f ω - (∫ ω in S₂, f ω ∂P) / P.real S₂) * s ω ∂P)
            / P.real S₂)) 0 := by
  have h := (hasDerivAt_measureReal_affinePath hM hb hs hS₁ (P := P)).fun_mul
    (hasDerivAt_cellMean_affinePath hM hb hs hS₂ hf hS₂0)
  simpa only [AutoEIF.PsiDeriv.affinePath_zero] using h

/-- **Mass times a product of two cell means on the same cell** (the pattern
`Q(Z = z) * E_Q[f | Z = z] * E_Q[g | Z = z]`), `P.real S ≠ 0`, `f`, `g` integrable:
`d/dt [ (P_t).real S * m_f(t) * m_g(t) ] |₀
   = ∫_S (f * m_g + g * m_f - m_f * m_g) * s dP`,
where `m_f = (∫_S f dP) / P.real S`, `m_g = (∫_S g dP) / P.real S` at `P`. Taking
`g = f` gives the square `Q(S) * m_f(t)^2` with derivative `∫_S (2 f m_f - m_f^2) s`. -/
theorem hasDerivAt_mass_mul_cellMean_mul_cellMean_affinePath {Ω : Type*}
    [MeasurableSpace Ω] {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ}
    (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {S : Set Ω}
    (hS : MeasurableSet S) {f g : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P)
    (hS0 : P.real S ≠ 0) :
    HasDerivAt
      (fun t => (AutoEIF.PsiDeriv.affinePath P s t).real S
        * ((∫ ω in S, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (AutoEIF.PsiDeriv.affinePath P s t).real S)
        * ((∫ ω in S, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (AutoEIF.PsiDeriv.affinePath P s t).real S))
      (∫ ω in S, (f ω * ((∫ ω in S, g ω ∂P) / P.real S)
          + g ω * ((∫ ω in S, f ω ∂P) / P.real S)
          - ((∫ ω in S, f ω ∂P) / P.real S) * ((∫ ω in S, g ω ∂P) / P.real S))
          * s ω ∂P) 0 := by
  have hW := hasDerivAt_measureReal_affinePath hM hb hs hS (P := P)
  have hA := hasDerivAt_setIntegral_affinePath hM hb hs hS hf
  have hB := hasDerivAt_setIntegral_affinePath hM hb hs hS hg
  have hW0 : (AutoEIF.PsiDeriv.affinePath P s 0).real S ≠ 0 := by
    simpa [AutoEIF.PsiDeriv.affinePath_zero] using hS0
  have h := (hA.fun_mul hB).fun_div hW hW0
  have hfun : (fun t : ℝ => (AutoEIF.PsiDeriv.affinePath P s t).real S
        * ((∫ ω in S, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (AutoEIF.PsiDeriv.affinePath P s t).real S)
        * ((∫ ω in S, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (AutoEIF.PsiDeriv.affinePath P s t).real S))
      = fun t => ((∫ ω in S, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          * ∫ ω in S, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
        / (AutoEIF.PsiDeriv.affinePath P s t).real S := by
    funext t
    by_cases hw : (AutoEIF.PsiDeriv.affinePath P s t).real S = 0
    · simp [hw]
    · field_simp
  rw [hfun]
  simp only [AutoEIF.PsiDeriv.affinePath_zero] at h
  refine h.congr_deriv ?_
  have hfs : IntegrableOn (fun ω => f ω * s ω) S P :=
    (integrable_mul_score hb hs hf).integrableOn
  have hgs : IntegrableOn (fun ω => g ω * s ω) S P :=
    (integrable_mul_score hb hs hg).integrableOn
  have hsI : IntegrableOn s S P := (integrable_score hb hs).integrableOn
  rw [setIntegral_comb hfs hgs hsI]
  field_simp

/-- **Finite sum over cells of mass times a product of two cell means.** For a finite
index type `κ`, measurable cells `S z` of nonzero `P`-mass and `f`, `g` integrable,
the function
`t ↦ ∑ z, (P_t).real (S z) * m_f^z(t) * m_g^z(t)`
(with `m_f^z(t) = (∫_{S z} f dP_t) / (P_t).real (S z)`) has derivative
`∑ z, ∫_{S z} (f * m_g^z + g * m_f^z - m_f^z * m_g^z) * s dP` at `0`
(`m_f^z`, `m_g^z` at `P`). -/
theorem hasDerivAt_sum_cell_mass_mul_cellMean_mul_cellMean_affinePath {Ω : Type*}
    [MeasurableSpace Ω] {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ}
    (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {κ : Type*} [Fintype κ] {S : κ → Set Ω} (hS : ∀ z, MeasurableSet (S z))
    {f g : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P)
    (hS0 : ∀ z, P.real (S z) ≠ 0) :
    HasDerivAt
      (fun t => ∑ z : κ, (AutoEIF.PsiDeriv.affinePath P s t).real (S z)
        * ((∫ ω in S z, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (AutoEIF.PsiDeriv.affinePath P s t).real (S z))
        * ((∫ ω in S z, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (AutoEIF.PsiDeriv.affinePath P s t).real (S z)))
      (∑ z : κ, ∫ ω in S z, (f ω * ((∫ ω in S z, g ω ∂P) / P.real (S z))
          + g ω * ((∫ ω in S z, f ω ∂P) / P.real (S z))
          - ((∫ ω in S z, f ω ∂P) / P.real (S z))
            * ((∫ ω in S z, g ω ∂P) / P.real (S z))) * s ω ∂P) 0 :=
  HasDerivAt.fun_sum (fun z _ =>
    hasDerivAt_mass_mul_cellMean_mul_cellMean_affinePath hM hb hs (hS z) hf hg (hS0 z))

/-- **Finite sum over cells of mass times a cell mean** with two cell families
(`∑ z, Q(S₁ z) * E_Q[f | S₂ z]`, e.g. `S₁ z = {Z = z}`, `S₂ z = {A = a, Z = z}`). -/
theorem hasDerivAt_sum_cell_mass_mul_cellMean_affinePath {Ω : Type*}
    [MeasurableSpace Ω] {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ}
    (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {κ : Type*} [Fintype κ] {S₁ S₂ : κ → Set Ω} (hS₁ : ∀ z, MeasurableSet (S₁ z))
    (hS₂ : ∀ z, MeasurableSet (S₂ z)) {f : Ω → ℝ} (hf : Integrable f P)
    (hS₂0 : ∀ z, P.real (S₂ z) ≠ 0) :
    HasDerivAt
      (fun t => ∑ z : κ, (AutoEIF.PsiDeriv.affinePath P s t).real (S₁ z)
        * ((∫ ω in S₂ z, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (AutoEIF.PsiDeriv.affinePath P s t).real (S₂ z)))
      (∑ z : κ, ((∫ ω in S₁ z, s ω ∂P) * ((∫ ω in S₂ z, f ω ∂P) / P.real (S₂ z))
        + P.real (S₁ z)
          * ((∫ ω in S₂ z, (f ω - (∫ ω in S₂ z, f ω ∂P) / P.real (S₂ z)) * s ω ∂P)
            / P.real (S₂ z)))) 0 :=
  HasDerivAt.fun_sum (fun z _ =>
    hasDerivAt_mass_mul_cellMean_affinePath hM hb hs (hS₁ z) (hS₂ z) hf (hS₂0 z))

/-! ### The discrete-covariate bridge -/

/-- **Fibre decomposition.** For `Z : Ω → κ` measurable into a finite type with
measurable singletons and `H z` integrable for each `z`,
`∫ H (Z ω) ω dμ = ∑ z, ∫_{Z = z} H z dμ`. -/
theorem integral_eq_sum_fiber {Ω κ : Type*} [MeasurableSpace Ω] [MeasurableSpace κ]
    [MeasurableSingletonClass κ] [Fintype κ] [DecidableEq κ] {μ : Measure Ω}
    {Z : Ω → κ} (hZ : Measurable Z) {H : κ → Ω → ℝ} (hH : ∀ z, Integrable (H z) μ) :
    ∫ ω, H (Z ω) ω ∂μ = ∑ z : κ, ∫ ω in {ω | Z ω = z}, H z ω ∂μ := by
  have e : ∀ ω, H (Z ω) ω = ∑ z : κ, (if Z ω = z then H z ω else 0) := by
    intro ω
    simp [Finset.sum_ite_eq]
  simp only [e]
  rw [integral_finset_sum]
  · refine Finset.sum_congr rfl (fun z _ => ?_)
    exact integral_ite_eq_setIntegral (measurableSet_fiber hZ z) (H z)
  · intro z _
    have e2 : (fun ω => if Z ω = z then H z ω else 0)
        = {ω | Z ω = z}.indicator (H z) := by
      funext ω
      by_cases h : Z ω = z <;> simp [Set.indicator, h]
    rw [e2]
    exact (hH z).indicator (measurableSet_fiber hZ z)

/-- **Discrete-covariate pattern.** `Z : Ω → κ` is measurable with `κ` finite and
`P.real {Z = z} ≠ 0`; `f`, `g` are integrable. Write, for a measure `Q`,
`m_f^z(Q) = (∫ (if Z = z then f else 0) dQ) / Q.real {Z = z}`. Then
`t ↦ ∑ z, (P_t).real {Z = z} * m_f^z(P_t) * m_g^z(P_t)`
has derivative at `0` equal to
`∫ (f * m_g^Z + g * m_f^Z - m_f^Z * m_g^Z) * s dP`, with `m_f^Z ω = m_f^{Z ω}(P)`.
(With `g = f` this is `Σ_z Q(Z = z) m_f^z(Q)^2`; in `Ψ(Q) = E_Q[XY] - Σ_z Q(Z = z)
m_X^z(Q) m_Y^z(Q)` the derivative of the second term is minus this.) -/
theorem hasDerivAt_sum_fiber_mass_mul_cellMean_mul_cellMean_affinePath {Ω κ : Type*}
    [MeasurableSpace Ω] [MeasurableSpace κ] [MeasurableSingletonClass κ] [Fintype κ]
    [DecidableEq κ] {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ}
    (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {Z : Ω → κ}
    (hZ : Measurable Z) {f g : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P)
    (hZ0 : ∀ z, P.real {ω | Z ω = z} ≠ 0) :
    HasDerivAt
      (fun t => ∑ z : κ, (AutoEIF.PsiDeriv.affinePath P s t).real {ω | Z ω = z}
        * ((∫ ω, (if Z ω = z then f ω else 0) ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (AutoEIF.PsiDeriv.affinePath P s t).real {ω | Z ω = z})
        * ((∫ ω, (if Z ω = z then g ω else 0) ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / (AutoEIF.PsiDeriv.affinePath P s t).real {ω | Z ω = z}))
      (∫ ω, (f ω * ((∫ ω', (if Z ω' = Z ω then g ω' else 0) ∂P) / P.real {ω' | Z ω' = Z ω})
          + g ω * ((∫ ω', (if Z ω' = Z ω then f ω' else 0) ∂P) / P.real {ω' | Z ω' = Z ω})
          - ((∫ ω', (if Z ω' = Z ω then f ω' else 0) ∂P) / P.real {ω' | Z ω' = Z ω})
            * ((∫ ω', (if Z ω' = Z ω then g ω' else 0) ∂P)
              / P.real {ω' | Z ω' = Z ω})) * s ω ∂P) 0 := by
  have h := hasDerivAt_sum_cell_mass_mul_cellMean_mul_cellMean_affinePath hM hb hs
    (S := fun z => {ω | Z ω = z}) (measurableSet_fiber hZ) hf hg hZ0
  simp only [integral_ite_eq_setIntegral (measurableSet_fiber hZ _)]
  refine h.congr_deriv ?_
  rw [integral_eq_sum_fiber hZ (H := fun z ω =>
      (f ω * ((∫ ω in {ω | Z ω = z}, g ω ∂P) / P.real {ω | Z ω = z})
        + g ω * ((∫ ω in {ω | Z ω = z}, f ω ∂P) / P.real {ω | Z ω = z})
        - ((∫ ω in {ω | Z ω = z}, f ω ∂P) / P.real {ω | Z ω = z})
          * ((∫ ω in {ω | Z ω = z}, g ω ∂P) / P.real {ω | Z ω = z})) * s ω)]
  intro z
  exact integrable_mul_score hb hs
    (((hf.mul_const _).add (hg.mul_const _)).sub (integrable_const _))

/-! ### L6: `MemLp` and integrability helpers -/

/-- A bounded factor preserves `L^p`: if `f ∈ L^p(P)`, `g` is a.e.-strongly measurable
and `|g| ≤ B`, then `g * f ∈ L^p(P)`. -/
theorem memLp_mul_bounded {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {p : ENNReal} {f g : Ω → ℝ} (hf : MemLp f p P)
    (hg : AEStronglyMeasurable g P) {B : ℝ} (hgb : ∀ ω, |g ω| ≤ B) :
    MemLp (fun ω => g ω * f ω) p P := by
  refine MemLp.of_le_mul hf (hg.mul hf.1) (c := B) (Filter.Eventually.of_forall ?_)
  intro ω
  rw [norm_mul]
  exact mul_le_mul_of_nonneg_right (by simpa [Real.norm_eq_abs] using hgb ω)
    (norm_nonneg _)

/-- `f * g` form of `memLp_mul_bounded`. -/
theorem memLp_mul_bounded_right {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {p : ENNReal} {f g : Ω → ℝ} (hf : MemLp f p P)
    (hg : AEStronglyMeasurable g P) {B : ℝ} (hgb : ∀ ω, |g ω| ≤ B) :
    MemLp (fun ω => f ω * g ω) p P := by
  simpa only [mul_comm] using memLp_mul_bounded hf hg hgb

/-- A function of a finite-valued covariate times an `L^p` function is in `L^p`:
for `Z : Ω → κ` measurable, `κ` finite with measurable singletons, any
`m : κ → ℝ` and `f ∈ L^p(P)`, `(fun ω => m (Z ω) * f ω) ∈ L^p(P)`. -/
theorem memLp_comp_finite_mul {Ω κ : Type*} [MeasurableSpace Ω] [MeasurableSpace κ]
    [MeasurableSingletonClass κ] [Fintype κ] {P : Measure Ω} {p : ENNReal}
    {Z : Ω → κ} (hZ : Measurable Z) (m : κ → ℝ) {f : Ω → ℝ} (hf : MemLp f p P) :
    MemLp (fun ω => m (Z ω) * f ω) p P := by
  have hm : Measurable (fun ω => m (Z ω)) := (measurable_of_finite m).comp hZ
  refine memLp_mul_bounded hf hm.aestronglyMeasurable (B := ∑ z, |m z|) ?_
  intro ω
  exact Finset.single_le_sum (f := fun z => |m z|) (fun z _ => abs_nonneg _)
    (Finset.mem_univ (Z ω))

/-- A conditionally defined integrand (`if p ω then f ω else 0`) of an `L^q` function
is in `L^q`, for a measurable predicate. -/
theorem memLp_ite {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {q : ENNReal}
    {p : Ω → Prop} [DecidablePred p] (hp : MeasurableSet {ω | p ω})
    {f : Ω → ℝ} (hf : MemLp f q P) :
    MemLp (fun ω => if p ω then f ω else 0) q P := by
  have e : (fun ω => if p ω then f ω else 0) = {ω | p ω}.indicator f := by
    funext ω
    by_cases h : p ω <;> simp [Set.indicator, h]
  rw [e]
  exact hf.indicator hp

/-- Two `L²` functions have an integrable product (any measure). -/
theorem integrable_mul_of_memLp_two {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {f g : Ω → ℝ} (hf : MemLp f 2 P) (hg : MemLp g 2 P) :
    Integrable (fun ω => f ω * g ω) P :=
  hf.integrable_mul hg

/-- **`L⁴ · L⁴ ⊆ L²`.** If `f, g ∈ L⁴(P)` then `f * g ∈ L²(P)` (for any measure).
In particular `f ∈ L⁴` gives `f² ∈ L²` (take `g = f`). -/
theorem memLp_two_mul_of_memLp_four {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {f g : Ω → ℝ} (hf : MemLp f 4 P) (hg : MemLp g 4 P) :
    MemLp (fun ω => f ω * g ω) 2 P := by
  have hm : AEStronglyMeasurable (fun ω => f ω * g ω) P := hf.1.mul hg.1
  rw [memLp_two_iff_integrable_sq hm]
  have hf4 : Integrable (fun ω => ‖f ω‖ ^ 4) P :=
    MemLp.integrable_norm_pow (p := 4) (by exact_mod_cast hf) (by norm_num)
  have hg4 : Integrable (fun ω => ‖g ω‖ ^ 4) P :=
    MemLp.integrable_norm_pow (p := 4) (by exact_mod_cast hg) (by norm_num)
  refine Integrable.mono' (hf4.add hg4) (hm.pow 2) (Filter.Eventually.of_forall ?_)
  intro ω
  simp only [Pi.add_apply, Real.norm_eq_abs, abs_pow, abs_mul]
  have ha := abs_nonneg (f ω)
  have hb' := abs_nonneg (g ω)
  nlinarith [sq_nonneg (|f ω| ^ 2 - |g ω| ^ 2), sq_nonneg (|f ω| ^ 2),
    sq_nonneg (|g ω| ^ 2)]

/-- **Centred cell integrand has mean zero.** For `{ω | p ω}` measurable of nonzero
`P`-mass, `P` finite and `f` integrable,
`∫ (if p ω then f ω - m else 0) dP = 0` with `m = (∫ (if p ω then f ω else 0) dP) /
P.real {p}` the cell mean. -/
theorem integral_ite_sub_cellMean {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsFiniteMeasure P] {p : Ω → Prop} [DecidablePred p]
    (hp : MeasurableSet {ω | p ω}) {f : Ω → ℝ} (hf : Integrable f P)
    (hp0 : P.real {ω | p ω} ≠ 0) :
    ∫ ω, (if p ω then f ω - (∫ ω, (if p ω then f ω else 0) ∂P) / P.real {ω | p ω}
      else 0) ∂P = 0 := by
  rw [integral_ite_eq_setIntegral hp, integral_ite_eq_setIntegral hp]
  rw [integral_sub hf.integrableOn (integrable_const _).integrableOn, setIntegral_const]
  simp only [smul_eq_mul]
  field_simp
  ring


/-- A function of a finite-valued covariate times an integrable function is
integrable: for `Z : Ω → κ` measurable, `κ` finite with measurable singletons, any
`m : κ → ℝ` and `f` integrable, `ω ↦ f ω * m (Z ω)` is integrable. -/
theorem integrable_mul_comp_finite {Ω κ : Type*} [MeasurableSpace Ω] [MeasurableSpace κ]
    [MeasurableSingletonClass κ] [Fintype κ] {P : Measure Ω} {Z : Ω → κ}
    (hZ : Measurable Z) (m : κ → ℝ) {f : Ω → ℝ} (hf : Integrable f P) :
    Integrable (fun ω => f ω * m (Z ω)) P := by
  have hm : Measurable (fun ω => m (Z ω)) := (measurable_of_finite m).comp hZ
  refine hf.mul_bdd hm.aestronglyMeasurable (c := ∑ z, |m z|)
    (Filter.Eventually.of_forall (fun ω => ?_))
  rw [Real.norm_eq_abs]
  exact Finset.single_le_sum (f := fun z => |m z|) (fun z _ => abs_nonneg _)
    (Finset.mem_univ (Z ω))
/-! ### L5: roots of estimating equations along the path

A parameter defined as the root `τ(t)` of `∫ ψ(ω, τ) d(affinePath P s t) = 0` is
differentiated through the equation `A τ + t * B τ = 0`, where
`A τ = ∫ ψ(·, τ) dP` and `B τ = ∫ ψ(·, τ) * s dP` (this is L1). The first two
lemmas are abstract (they speak of the real functions `A`, `B`, `T`); the last
section instantiates them for the expectile equation. -/

/-- Real-number core of `hasDerivAt_of_affine_root`: if `c * d = -B0`,
`A t + t * Bt = 0`, `|At - u * d| ≤ η |u|`, `|Bt - B0| ≤ η`, and `η` is small
relative to `ε`, then `|u - t * c| ≤ ε |t|`. -/
theorem root_estimate_aux {d c η ε t u At Bt B0 : ℝ} (hd : d ≠ 0) (hcd : c * d = -B0)
    (hη : 0 < η) (hη1 : η ≤ |d| / 2) (hη2 : η * (1 + |c|) ≤ ε * |d| / 2)
    (hroot : At + t * Bt = 0) (hr : |At - u * d| ≤ η * |u|) (hB : |Bt - B0| ≤ η) :
    |u - t * c| ≤ ε * |t| := by
  have h1 : d * (u - t * c) = -(At - u * d) + -(t * (Bt - B0)) := by
    linear_combination (-t) * hcd + hroot
  have hd' : 0 < |d| := abs_pos.2 hd
  have h3 : |t * (Bt - B0)| ≤ |t| * η := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hB (abs_nonneg t)
  have h2 : |d| * |u - t * c| ≤ η * |u| + |t| * η := by
    have h : |d * (u - t * c)| ≤ |At - u * d| + |t * (Bt - B0)| := by
      rw [h1]
      calc |-(At - u * d) + -(t * (Bt - B0))|
          ≤ |-(At - u * d)| + |-(t * (Bt - B0))| := abs_add_le _ _
        _ = |At - u * d| + |t * (Bt - B0)| := by rw [abs_neg, abs_neg]
    rw [abs_mul] at h
    linarith
  have h4 : |u| ≤ |u - t * c| + |t| * |c| := by
    calc |u| = |(u - t * c) + t * c| := by ring_nf
      _ ≤ |u - t * c| + |t * c| := abs_add_le _ _
      _ = |u - t * c| + |t| * |c| := by rw [abs_mul]
  have hE := abs_nonneg (u - t * c)
  have ht := abs_nonneg t
  have hc := abs_nonneg c
  have h5 : |d| / 2 * |u - t * c| ≤ ε * |d| / 2 * |t| := by
    nlinarith [mul_nonneg (sub_nonneg.2 hη1) hE, mul_le_mul_of_nonneg_right hη2 ht,
      mul_le_mul_of_nonneg_left h4 hη.le]
  by_contra hcon
  have hcon := not_le.1 hcon
  nlinarith [mul_lt_mul_of_pos_left hcon (by positivity : 0 < |d| / 2)]

/-- **L5, differentiating a root.** Let `A, B, T : ℝ → ℝ`, `T` continuous at `0` with
`T 0 = τ₀`, `A (T t) + t * B (T t) = 0` for `t` near `0`, `A` differentiable at `τ₀`
with derivative `d ≠ 0`, and `B` continuous at `τ₀`. Then `T` is differentiable at
`0` with derivative `-(B τ₀) / d` (the implicit-function formula). -/
theorem hasDerivAt_of_affine_root {A B T : ℝ → ℝ} {τ₀ d : ℝ}
    (hT0 : T 0 = τ₀) (hTc : ContinuousAt T 0)
    (hroot : ∀ᶠ t in 𝓝 (0 : ℝ), A (T t) + t * B (T t) = 0)
    (hA : HasDerivAt A d τ₀) (hd : d ≠ 0) (hB : ContinuousAt B τ₀) :
    HasDerivAt T (-(B τ₀) / d) 0 := by
  have hA0 : A τ₀ = 0 := by
    have h := hroot.self_of_nhds
    simpa [hT0] using h
  have hTt : Tendsto T (𝓝 0) (𝓝 τ₀) := by
    rw [← hT0]
    exact hTc
  rw [hasDerivAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro ε hε
  have hcd : (-(B τ₀) / d) * d = -(B τ₀) := by field_simp
  have hdpos : 0 < |d| := abs_pos.2 hd
  have hc0 : 0 ≤ |(-(B τ₀) / d)| := abs_nonneg _
  have hηpos : 0 < min (|d| / 2) (ε * |d| / (2 * (1 + |(-(B τ₀) / d)|))) :=
    lt_min (by positivity) (by positivity)
  have hη1 : min (|d| / 2) (ε * |d| / (2 * (1 + |(-(B τ₀) / d)|))) ≤ |d| / 2 :=
    min_le_left _ _
  have hη2 : min (|d| / 2) (ε * |d| / (2 * (1 + |(-(B τ₀) / d)|)))
      * (1 + |(-(B τ₀) / d)|) ≤ ε * |d| / 2 := by
    have hle : min (|d| / 2) (ε * |d| / (2 * (1 + |(-(B τ₀) / d)|)))
        ≤ ε * |d| / (2 * (1 + |(-(B τ₀) / d)|)) := min_le_right _ _
    calc min (|d| / 2) (ε * |d| / (2 * (1 + |(-(B τ₀) / d)|))) * (1 + |(-(B τ₀) / d)|)
        ≤ ε * |d| / (2 * (1 + |(-(B τ₀) / d)|)) * (1 + |(-(B τ₀) / d)|) :=
          mul_le_mul_of_nonneg_right hle (by positivity)
      _ = ε * |d| / 2 := by field_simp
  generalize min (|d| / 2) (ε * |d| / (2 * (1 + |(-(B τ₀) / d)|))) = η at hηpos hη1 hη2
  have e1 : ∀ᶠ τ in 𝓝 τ₀, ‖A τ - A τ₀ - (τ - τ₀) • d‖ ≤ η * ‖τ - τ₀‖ :=
    Asymptotics.isLittleO_iff.1 (hasDerivAt_iff_isLittleO.1 hA) hηpos
  have e1' := hTt.eventually e1
  have e2 : ∀ᶠ t in 𝓝 (0 : ℝ), |B (T t) - B τ₀| ≤ η := by
    have h := Metric.tendsto_nhds.1 (hB.tendsto.comp hTt) η hηpos
    filter_upwards [h] with t ht
    simpa [Real.dist_eq] using ht.le
  filter_upwards [e1', e2, hroot] with t h1 h2 h3
  have h1' : |A (T t) - (T t - τ₀) * d| ≤ η * |T t - τ₀| := by
    simpa [hA0, Real.norm_eq_abs] using h1
  have := root_estimate_aux hd hcd hηpos hη1 hη2 h3 h1' h2
  simpa [hT0, Real.norm_eq_abs] using this

/-- **L5, continuity of the root.** Let `T 0 = τ₀`, `A (T t) + t * B (T t) = 0` and
`τ ↦ A τ + t * B τ` antitone for `t` near `0`, and `A (τ₀ + ε) < 0 < A (τ₀ - ε)`
for every `ε > 0` (a strict sign change of the base equation at `τ₀`). Then `T` is
continuous at `0`: the root cannot leave any neighbourhood of `τ₀`. -/
theorem continuousAt_root_of_antitone {A B T : ℝ → ℝ} {τ₀ : ℝ}
    (hT0 : T 0 = τ₀)
    (hroot : ∀ᶠ t in 𝓝 (0 : ℝ), A (T t) + t * B (T t) = 0)
    (hmono : ∀ᶠ t in 𝓝 (0 : ℝ), Antitone (fun τ => A τ + t * B τ))
    (hlt : ∀ ε : ℝ, 0 < ε → A (τ₀ + ε) < 0 ∧ 0 < A (τ₀ - ε)) :
    ContinuousAt T 0 := by
  rw [ContinuousAt, hT0, Metric.tendsto_nhds]
  intro ε hε
  obtain ⟨hp, hm⟩ := hlt (ε / 2) (by positivity)
  have c1 : ∀ᶠ t in 𝓝 (0 : ℝ), A (τ₀ + ε / 2) + t * B (τ₀ + ε / 2) < 0 := by
    have hc : Continuous fun t : ℝ => A (τ₀ + ε / 2) + t * B (τ₀ + ε / 2) := by
      fun_prop
    exact hc.continuousAt.eventually_lt continuousAt_const (by simpa using hp)
  have c2 : ∀ᶠ t in 𝓝 (0 : ℝ), 0 < A (τ₀ - ε / 2) + t * B (τ₀ - ε / 2) := by
    have hc : Continuous fun t : ℝ => A (τ₀ - ε / 2) + t * B (τ₀ - ε / 2) := by
      fun_prop
    exact continuousAt_const.eventually_lt hc.continuousAt (by simpa using hm)
  filter_upwards [hroot, hmono, c1, c2] with t hr hmo h1 h2
  rw [Real.dist_eq, abs_lt]
  constructor
  · by_contra hcon
    have hcon := not_lt.1 hcon
    have hle : T t ≤ τ₀ - ε / 2 := by linarith
    have := hmo hle
    simp only at this
    linarith
  · by_contra hcon
    have hcon := not_lt.1 hcon
    have hle : τ₀ + ε / 2 ≤ T t := by linarith
    have := hmo hle
    simp only at this
    linarith


/-! ### The expectile estimating equation

`expectileScore α y τ = (y - τ) * (α * 1{y > τ} + (1 - α) * 1{y ≤ τ})`, the
asymmetric least-squares score. For `0 < α < 1` it is continuous, piecewise linear
and strictly decreasing in `τ`, with slope `-α` for `τ < y` and `-(1 - α)` for
`τ > y`. The root of `E_Q[expectileScore α Y τ] = 0` is the `α`-expectile of `Q`. -/

/-- The expectile estimating function `ψ_α(y, τ)`. -/
noncomputable def expectileScore (α y τ : ℝ) : ℝ :=
  (y - τ) * (if τ < y then α else 1 - α)

/-- `ψ_α(y, τ) = α (y - τ)⁺ - (1 - α) (τ - y)⁺`. -/
theorem expectileScore_eq_max (α y τ : ℝ) :
    expectileScore α y τ = α * max (y - τ) 0 - (1 - α) * max (τ - y) 0 := by
  unfold expectileScore
  rcases lt_or_ge τ y with h | h
  · rw [if_pos h, max_eq_left (by linarith), max_eq_right (by linarith)]
    ring
  · rw [if_neg (not_lt.2 h), max_eq_right (by linarith), max_eq_left (by linarith)]
    ring

/-- `y ↦ ψ_α(y, τ)` is continuous. -/
theorem continuous_expectileScore_left (α τ : ℝ) :
    Continuous fun y => expectileScore α y τ := by
  simp only [expectileScore_eq_max]
  exact (continuous_const.mul ((continuous_id.sub continuous_const).max
      continuous_const)).sub
    (continuous_const.mul ((continuous_const.sub continuous_id).max continuous_const))

/-- `τ ↦ ψ_α(y, τ)` is continuous. -/
theorem continuous_expectileScore_right (α y : ℝ) :
    Continuous fun τ => expectileScore α y τ := by
  simp only [expectileScore_eq_max]
  exact (continuous_const.mul ((continuous_const.sub continuous_id).max
      continuous_const)).sub
    (continuous_const.mul ((continuous_id.sub continuous_const).max continuous_const))

/-- `|ψ_α(y, τ)| ≤ |y - τ|` for `0 ≤ α ≤ 1`. -/
theorem abs_expectileScore_le {α : ℝ} (h0 : 0 ≤ α) (h1 : α ≤ 1) (y τ : ℝ) :
    |expectileScore α y τ| ≤ |y - τ| := by
  unfold expectileScore
  rw [abs_mul]
  have h : |(if τ < y then α else 1 - α)| ≤ 1 := by
    split_ifs
    · rw [abs_of_nonneg h0]
      exact h1
    · rw [abs_of_nonneg (by linarith)]
      linarith
  calc |y - τ| * |(if τ < y then α else 1 - α)| ≤ |y - τ| * 1 :=
        mul_le_mul_of_nonneg_left h (abs_nonneg _)
    _ = |y - τ| := mul_one _

/-- `τ ↦ ψ_α(y, τ)` is 1-Lipschitz for `0 ≤ α ≤ 1`. -/
theorem abs_expectileScore_sub_le {α : ℝ} (h0 : 0 ≤ α) (h1 : α ≤ 1) (y τ₁ τ₂ : ℝ) :
    |expectileScore α y τ₁ - expectileScore α y τ₂| ≤ |τ₁ - τ₂| := by
  rw [expectileScore_eq_max, expectileScore_eq_max]
  have hm := abs_max_sub_max_le_abs (y - τ₁) (y - τ₂) 0
  have hn := abs_max_sub_max_le_abs (τ₁ - y) (τ₂ - y) 0
  have e1 : |(y - τ₁) - (y - τ₂)| = |τ₁ - τ₂| := by
    rw [← abs_neg]
    ring_nf
  have e2 : |(τ₁ - y) - (τ₂ - y)| = |τ₁ - τ₂| := by ring_nf
  rw [e1] at hm
  rw [e2] at hn
  have e3 : α * max (y - τ₁) 0 - (1 - α) * max (τ₁ - y) 0
      - (α * max (y - τ₂) 0 - (1 - α) * max (τ₂ - y) 0)
      = α * (max (y - τ₁) 0 - max (y - τ₂) 0)
        + -((1 - α) * (max (τ₁ - y) 0 - max (τ₂ - y) 0)) := by ring
  rw [e3]
  refine (abs_add_le _ _).trans ?_
  rw [abs_neg, abs_mul, abs_mul, abs_of_nonneg h0, abs_of_nonneg (by linarith : 0 ≤ 1 - α)]
  nlinarith [abs_nonneg (τ₁ - y), abs_nonneg (τ₁ - τ₂)]

/-- **Uniform strict decrease of `ψ_α` in `τ`:** for `0 ≤ α ≤ 1` and `τ₁ ≤ τ₂`,
`min α (1 - α) * (τ₂ - τ₁) ≤ ψ_α(y, τ₁) - ψ_α(y, τ₂)`. -/
theorem expectileScore_gap {α : ℝ} (_h0 : 0 ≤ α) (_h1 : α ≤ 1) {y τ₁ τ₂ : ℝ}
    (h : τ₁ ≤ τ₂) :
    min α (1 - α) * (τ₂ - τ₁) ≤ expectileScore α y τ₁ - expectileScore α y τ₂ := by
  rw [expectileScore_eq_max, expectileScore_eq_max]
  have hκa : min α (1 - α) ≤ α := min_le_left _ _
  have hκb : min α (1 - α) ≤ 1 - α := min_le_right _ _
  have hd : 0 ≤ τ₂ - τ₁ := by linarith
  rcases le_or_gt y τ₁ with hy1 | hy1
  · rw [max_eq_right (by linarith : y - τ₁ ≤ 0), max_eq_right (by linarith : y - τ₂ ≤ 0),
      max_eq_left (by linarith : 0 ≤ τ₁ - y), max_eq_left (by linarith : 0 ≤ τ₂ - y)]
    nlinarith [mul_le_mul_of_nonneg_right hκb hd]
  · rcases lt_or_ge y τ₂ with hy2 | hy2
    · rw [max_eq_left (by linarith : 0 ≤ y - τ₁), max_eq_right (by linarith : y - τ₂ ≤ 0),
        max_eq_right (by linarith : τ₁ - y ≤ 0), max_eq_left (by linarith : 0 ≤ τ₂ - y)]
      nlinarith [mul_le_mul_of_nonneg_right hκa (by linarith : 0 ≤ y - τ₁),
        mul_le_mul_of_nonneg_right hκb (by linarith : 0 ≤ τ₂ - y)]
    · rw [max_eq_left (by linarith : 0 ≤ y - τ₁), max_eq_left (by linarith : 0 ≤ y - τ₂),
        max_eq_right (by linarith : τ₁ - y ≤ 0), max_eq_right (by linarith : τ₂ - y ≤ 0)]
      nlinarith [mul_le_mul_of_nonneg_right hκa hd]

/-- `ψ_α(y, ·)` is antitone for `0 < α < 1`. -/
theorem expectileScore_antitone {α : ℝ} (h0 : 0 < α) (h1 : α < 1) (y : ℝ) :
    Antitone fun τ => expectileScore α y τ := by
  intro τ₁ τ₂ h
  have hg := expectileScore_gap h0.le h1.le (y := y) h
  have hk : 0 ≤ min α (1 - α) * (τ₂ - τ₁) :=
    mul_nonneg (le_min h0.le (by linarith)) (by linarith)
  simp only
  linarith

/-- The pointwise derivative of `τ ↦ ψ_α(y, τ)` at `τ₀ ≠ y`: `-α` if `τ₀ < y`,
`-(1 - α)` if `y < τ₀`. -/
theorem hasDerivAt_expectileScore {α y τ₀ : ℝ} (hne : y ≠ τ₀) :
    HasDerivAt (fun τ => expectileScore α y τ) (-(if τ₀ < y then α else 1 - α)) τ₀ := by
  rcases lt_or_gt_of_ne hne with h | h
  · have hev : (fun τ => expectileScore α y τ) =ᶠ[𝓝 τ₀] fun τ => (y - τ) * (1 - α) := by
      filter_upwards [lt_mem_nhds h] with τ hτ
      simp [expectileScore, not_lt.2 hτ.le]
    have hd : HasDerivAt (fun τ : ℝ => (y - τ) * (1 - α)) (-(1 - α)) τ₀ := by
      simpa using ((hasDerivAt_id τ₀).const_sub y).mul_const (1 - α)
    rw [if_neg (not_lt.2 h.le)]
    exact hd.congr_of_eventuallyEq hev
  · have hev : (fun τ => expectileScore α y τ) =ᶠ[𝓝 τ₀] fun τ => (y - τ) * α := by
      filter_upwards [gt_mem_nhds h] with τ hτ
      simp [expectileScore, hτ]
    have hd : HasDerivAt (fun τ : ℝ => (y - τ) * α) (-α) τ₀ := by
      simpa using ((hasDerivAt_id τ₀).const_sub y).mul_const α
    rw [if_pos h]
    exact hd.congr_of_eventuallyEq hev

/-- `ω ↦ ψ_α(Y ω, τ)` is measurable when `Y` is. -/
theorem measurable_expectileScore {Ω : Type*} [MeasurableSpace Ω] {Y : Ω → ℝ}
    (hY : Measurable Y) (α τ : ℝ) : Measurable fun ω => expectileScore α (Y ω) τ :=
  (continuous_expectileScore_left α τ).measurable.comp hY

/-- `ω ↦ ψ_α(Y ω, τ)` is integrable when `Y` is (finite measure, `0 ≤ α ≤ 1`). -/
theorem integrable_expectileScore {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsFiniteMeasure P] {Y : Ω → ℝ} (hYm : Measurable Y) (hY : Integrable Y P)
    {α : ℝ} (h0 : 0 ≤ α) (h1 : α ≤ 1) (τ : ℝ) :
    Integrable (fun ω => expectileScore α (Y ω) τ) P := by
  refine Integrable.mono' (hY.norm.add (integrable_const |τ|))
    (measurable_expectileScore hYm α τ).aestronglyMeasurable
    (Filter.Eventually.of_forall (fun ω => ?_))
  rw [Real.norm_eq_abs]
  refine (abs_expectileScore_le h0 h1 _ _).trans ?_
  have := abs_sub (Y ω) τ
  simp only [Pi.add_apply, Real.norm_eq_abs]
  linarith

/-- The `ite` integral of two constants against a probability measure:
`∫ (if p ω then a else b) dP = a * P.real {p} + b * (1 - P.real {p})`. -/
theorem integral_ite_const {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsProbabilityMeasure P] {p : Ω → Prop} [DecidablePred p]
    (hp : MeasurableSet {ω | p ω}) (a b : ℝ) :
    ∫ ω, (if p ω then a else b) ∂P = a * P.real {ω | p ω} + b * (1 - P.real {ω | p ω}) := by
  have e : (fun ω => if p ω then a else b)
      = fun ω => b + (a - b) * {ω | p ω}.indicator (fun _ => (1 : ℝ)) ω := by
    funext ω
    by_cases h : p ω <;> simp [Set.indicator, h]
  rw [e, integral_add (integrable_const b)
    (((integrable_const (1 : ℝ)).indicator hp).const_mul (a - b)),
    integral_const_mul, integral_indicator_const (1 : ℝ) hp]
  simp only [integral_const, smul_eq_mul, probReal_univ, one_mul, mul_one]
  ring

/-- **Gap of the base equation.** For a probability measure, `Y` integrable,
`0 < α < 1` and `τ₁ ≤ τ₂`,
`min α (1 - α) * (τ₂ - τ₁) ≤ E[ψ_α(Y, τ₁)] - E[ψ_α(Y, τ₂)]`. -/
theorem expectile_integral_gap {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsProbabilityMeasure P] {Y : Ω → ℝ} (hYm : Measurable Y) (hY : Integrable Y P)
    {α : ℝ} (h0 : 0 < α) (h1 : α < 1) {τ₁ τ₂ : ℝ} (h : τ₁ ≤ τ₂) :
    min α (1 - α) * (τ₂ - τ₁) ≤ (∫ ω, expectileScore α (Y ω) τ₁ ∂P)
      - ∫ ω, expectileScore α (Y ω) τ₂ ∂P := by
  have hi := integrable_expectileScore hYm hY h0.le h1.le
  rw [← integral_sub (hi τ₁) (hi τ₂)]
  have hc : ∫ _ : Ω, min α (1 - α) * (τ₂ - τ₁) ∂P = min α (1 - α) * (τ₂ - τ₁) := by
    simp
  rw [← hc]
  exact integral_mono (integrable_const _) ((hi τ₁).sub (hi τ₂))
    (fun ω => expectileScore_gap h0.le h1.le h)

/-- **Differentiability of the base equation.** For a probability measure, `Y`
integrable and measurable, `0 < α < 1` and `P(Y = τ₀) = 0`,
`τ ↦ E[ψ_α(Y, τ)]` has derivative
`-(α * P(Y > τ₀) + (1 - α) * P(Y ≤ τ₀))` at `τ₀`. -/
theorem hasDerivAt_expectile_integral {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsProbabilityMeasure P] {Y : Ω → ℝ} (hYm : Measurable Y) (hY : Integrable Y P)
    {α : ℝ} (h0 : 0 < α) (h1 : α < 1) {τ₀ : ℝ} (hnoatom : P {ω | Y ω = τ₀} = 0) :
    HasDerivAt (fun τ => ∫ ω, expectileScore α (Y ω) τ ∂P)
      (-(α * P.real {ω | τ₀ < Y ω} + (1 - α) * P.real {ω | Y ω ≤ τ₀})) τ₀ := by
  have hi := integrable_expectileScore hYm hY h0.le h1.le
  rw [hasDerivAt_iff_tendsto_slope]
  have hslope : ∀ τ, slope (fun τ => ∫ ω, expectileScore α (Y ω) τ ∂P) τ₀ τ
      = ∫ ω, slope (fun τ => expectileScore α (Y ω) τ) τ₀ τ ∂P := by
    intro τ
    simp only [slope_def_field]
    rw [← integral_sub (hi τ) (hi τ₀), ← integral_div]
  have hlim : Tendsto (fun τ => ∫ ω, slope (fun τ => expectileScore α (Y ω) τ) τ₀ τ ∂P)
      (𝓝[≠] τ₀) (𝓝 (∫ ω, -(if τ₀ < Y ω then α else 1 - α) ∂P)) := by
    refine tendsto_integral_filter_of_dominated_convergence (fun _ => (1 : ℝ)) ?_ ?_
      (integrable_const 1) ?_
    · refine Filter.Eventually.of_forall (fun τ => ?_)
      simp only [slope_def_field]
      exact (((measurable_expectileScore hYm α τ).sub
        (measurable_expectileScore hYm α τ₀)).div_const _).aestronglyMeasurable
    · filter_upwards [self_mem_nhdsWithin] with τ hτ
      refine Filter.Eventually.of_forall (fun ω => ?_)
      have hτ' : τ ≠ τ₀ := hτ
      simp only [slope_def_field, Real.norm_eq_abs, abs_div]
      have hpos : 0 < |τ - τ₀| := abs_pos.2 (sub_ne_zero.2 hτ')
      rw [div_le_one hpos]
      exact abs_expectileScore_sub_le h0.le h1.le _ _ _
    · have hae : ∀ᵐ ω ∂P, Y ω ≠ τ₀ := ae_iff.2 (by simpa using hnoatom)
      filter_upwards [hae] with ω hω
      exact hasDerivAt_iff_tendsto_slope.1 (hasDerivAt_expectileScore hω)
  have hval : ∫ ω, -(if τ₀ < Y ω then α else 1 - α) ∂P
      = -(α * P.real {ω | τ₀ < Y ω} + (1 - α) * P.real {ω | Y ω ≤ τ₀}) := by
    have hS : MeasurableSet {ω | τ₀ < Y ω} := measurableSet_lt measurable_const hYm
    have hc : {ω | Y ω ≤ τ₀} = {ω | τ₀ < Y ω}ᶜ := by
      ext ω
      simp
    rw [integral_neg, integral_ite_const (p := fun ω => τ₀ < Y ω) hS, hc,
      probReal_compl_eq_one_sub hS]
  rw [hval] at hlim
  have hfun : slope (fun τ => ∫ ω, expectileScore α (Y ω) τ ∂P) τ₀
      = fun τ => ∫ ω, slope (fun τ => expectileScore α (Y ω) τ) τ₀ τ ∂P :=
    funext hslope
  rw [hfun]
  exact hlim

/-- **Continuity of the first-order term in `τ`.** For `s` measurable with
`|s| ≤ M`, `Y` integrable and `0 ≤ α ≤ 1`, `τ ↦ ∫ ψ_α(Y, τ) * s dP` is continuous. -/
theorem continuousAt_expectile_score_integral {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsFiniteMeasure P] {Y : Ω → ℝ} (hYm : Measurable Y)
    (hY : Integrable Y P) {α : ℝ} (h0 : 0 ≤ α) (h1 : α ≤ 1) {s : Ω → ℝ} {M : ℝ}
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) (τ₀ : ℝ) :
    ContinuousAt (fun τ => ∫ ω, expectileScore α (Y ω) τ * s ω ∂P) τ₀ := by
  refine continuousAt_of_dominated (bound := fun ω => (|Y ω| + |τ₀| + 1) * M) ?_ ?_ ?_ ?_
  · exact Filter.Eventually.of_forall (fun τ =>
      ((measurable_expectileScore hYm α τ).mul hs).aestronglyMeasurable)
  · filter_upwards [Metric.ball_mem_nhds τ₀ one_pos] with τ hτ
    refine Filter.Eventually.of_forall (fun ω => ?_)
    have hτ' : |τ - τ₀| < 1 := by simpa [Real.dist_eq] using hτ
    rw [Real.norm_eq_abs, abs_mul]
    have h1' := abs_expectileScore_le h0 h1 (Y ω) τ
    have h2' : |Y ω - τ| ≤ |Y ω| + |τ₀| + 1 := by
      have := abs_sub (Y ω) τ
      have h3 : |τ| ≤ |τ₀| + |τ - τ₀| := by
        calc |τ| = |τ₀ + (τ - τ₀)| := by ring_nf
          _ ≤ |τ₀| + |τ - τ₀| := abs_add_le _ _
      linarith
    exact mul_le_mul (h1'.trans h2') (hb ω) (abs_nonneg _)
      (by positivity)
  · exact (((hY.norm.add (integrable_const |τ₀|)).add (integrable_const 1)).mul_const M)
  · exact Filter.Eventually.of_forall (fun ω =>
      ((continuous_expectileScore_right α (Y ω)).mul continuous_const).continuousAt)

/-- Along the path, `τ ↦ E[ψ_α] + t * E[ψ_α * s]` (the equation of `P_t`) is antitone
for admissible `t`. -/
theorem expectile_affine_antitone {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsFiniteMeasure P] {Y : Ω → ℝ} (hYm : Measurable Y) (hY : Integrable Y P)
    {α : ℝ} (h0 : 0 < α) (h1 : α < 1) {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {t : ℝ} (ht : |t| < 1 / M) :
    Antitone (fun τ => (∫ ω, expectileScore α (Y ω) τ ∂P)
      + t * ∫ ω, expectileScore α (Y ω) τ * s ω ∂P) := by
  have hi := integrable_expectileScore hYm hY h0.le h1.le
  have e : ∀ τ, (∫ ω, expectileScore α (Y ω) τ ∂P)
      + t * ∫ ω, expectileScore α (Y ω) τ * s ω ∂P
      = ∫ ω, (expectileScore α (Y ω) τ + t * (expectileScore α (Y ω) τ * s ω)) ∂P := by
    intro τ
    rw [integral_add (hi τ) ((integrable_mul_score hb hs (hi τ)).const_mul t),
      integral_const_mul]
  intro τ₁ τ₂ h
  simp only [e]
  refine integral_mono ((hi τ₂).add ((integrable_mul_score hb hs (hi τ₂)).const_mul t))
    ((hi τ₁).add ((integrable_mul_score hb hs (hi τ₁)).const_mul t)) (fun ω => ?_)
  have hpos := (AutoEIF.PsiDeriv.affine_density_pos hM hb ht ω).le
  have hle := expectileScore_antitone h0 h1 (Y ω) h
  simp only at hle ⊢
  nlinarith [mul_nonneg (sub_nonneg.2 hle) hpos]

/-- **Root at `t = 0`.** If `∫ ψ_α(Y, τ₀) dP = 0` and `T 0` is a root of the equation of
`P_0 = P`, then `T 0 = τ₀` (the root is unique, by the strict decrease). -/
theorem expectile_root_at_zero {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsProbabilityMeasure P] {Y : Ω → ℝ} (hYm : Measurable Y) (hY : Integrable Y P)
    {α : ℝ} (h0 : 0 < α) (h1 : α < 1) {τ₀ τ : ℝ}
    (hroot0 : ∫ ω, expectileScore α (Y ω) τ₀ ∂P = 0)
    (hroot : ∫ ω, expectileScore α (Y ω) τ ∂P = 0) : τ = τ₀ := by
  have hκ : 0 < min α (1 - α) := lt_min h0 (by linarith)
  rcases lt_trichotomy τ τ₀ with h | h | h
  · have := expectile_integral_gap hYm hY h0 h1 h.le
    rw [hroot, hroot0] at this
    nlinarith [mul_pos hκ (sub_pos.2 h)]
  · exact h
  · have := expectile_integral_gap hYm hY h0 h1 h.le
    rw [hroot, hroot0] at this
    nlinarith [mul_pos hκ (sub_pos.2 h)]

/-- **The derivative of the expectile along an affine path.** Let `P` be a probability
measure, `s` measurable with `|s| ≤ M` (`M > 0`), `Y` measurable and integrable,
`0 < α < 1`, `τ₀` a root of `E_P[ψ_α(Y, τ)] = 0` with `P(Y = τ₀) = 0`, and `T : ℝ → ℝ`
any function with `E_{P_t}[ψ_α(Y, T t)] = 0` for `t` near `0` (the root along the path
`P_t = affinePath P s t`; no continuity of `T` is assumed, it is derived). Then
`T 0 = τ₀` and
`T'(0) = E_P[ψ_α(Y, τ₀) * s] / (α * P(Y > τ₀) + (1 - α) * P(Y ≤ τ₀))`.
The denominator is at least `min α (1 - α) > 0`. -/
theorem hasDerivAt_expectile_root_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsProbabilityMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {Y : Ω → ℝ} (hYm : Measurable Y)
    (hY : Integrable Y P) {α : ℝ} (h0 : 0 < α) (h1 : α < 1) {τ₀ : ℝ}
    (hroot0 : ∫ ω, expectileScore α (Y ω) τ₀ ∂P = 0)
    (hnoatom : P {ω | Y ω = τ₀} = 0) {T : ℝ → ℝ}
    (hroot : ∀ᶠ t in 𝓝 (0 : ℝ),
      ∫ ω, expectileScore α (Y ω) (T t) ∂(AutoEIF.PsiDeriv.affinePath P s t) = 0) :
    T 0 = τ₀ ∧ HasDerivAt T
      ((∫ ω, expectileScore α (Y ω) τ₀ * s ω ∂P)
        / (α * P.real {ω | τ₀ < Y ω} + (1 - α) * P.real {ω | Y ω ≤ τ₀})) 0 := by
  have hi := integrable_expectileScore hYm hY h0.le h1.le
  have hκ : 0 < min α (1 - α) := lt_min h0 (by linarith)
  have heq : ∀ᶠ t in 𝓝 (0 : ℝ),
      (∫ ω, expectileScore α (Y ω) (T t) ∂P)
        + t * ∫ ω, expectileScore α (Y ω) (T t) * s ω ∂P = 0 := by
    filter_upwards [hroot, eventually_abs_lt_inv hM] with t h ht
    rw [integral_affinePath hM hb hs (hi (T t)) ht] at h
    exact h
  have hT0 : T 0 = τ₀ := by
    have h := hroot.self_of_nhds
    rw [AutoEIF.PsiDeriv.affinePath_zero] at h
    exact expectile_root_at_zero hYm hY h0 h1 hroot0 h
  have hmono : ∀ᶠ t in 𝓝 (0 : ℝ), Antitone (fun τ => (∫ ω, expectileScore α (Y ω) τ ∂P)
      + t * ∫ ω, expectileScore α (Y ω) τ * s ω ∂P) :=
    (eventually_abs_lt_inv hM).mono
      (fun t ht => expectile_affine_antitone hYm hY h0 h1 hM hb hs ht)
  have hlt : ∀ ε : ℝ, 0 < ε → (∫ ω, expectileScore α (Y ω) (τ₀ + ε) ∂P) < 0
      ∧ 0 < ∫ ω, expectileScore α (Y ω) (τ₀ - ε) ∂P := by
    intro ε hε
    have g1 := expectile_integral_gap hYm hY h0 h1 (τ₁ := τ₀) (τ₂ := τ₀ + ε)
      (by linarith)
    have g2 := expectile_integral_gap hYm hY h0 h1 (τ₁ := τ₀ - ε) (τ₂ := τ₀)
      (by linarith)
    have hp := mul_pos hκ hε
    constructor
    · nlinarith
    · nlinarith
  have hTc := continuousAt_root_of_antitone
    (A := fun τ => ∫ ω, expectileScore α (Y ω) τ ∂P)
    (B := fun τ => ∫ ω, expectileScore α (Y ω) τ * s ω ∂P) hT0 heq hmono hlt
  have hAd := hasDerivAt_expectile_integral hYm hY h0 h1 hnoatom
  have hS : MeasurableSet {ω | τ₀ < Y ω} := measurableSet_lt measurable_const hYm
  have hc : {ω | Y ω ≤ τ₀} = {ω | τ₀ < Y ω}ᶜ := by
    ext ω
    simp
  have hq : P.real {ω | Y ω ≤ τ₀} = 1 - P.real {ω | τ₀ < Y ω} := by
    rw [hc, probReal_compl_eq_one_sub hS]
  have hp0 : 0 ≤ P.real {ω | τ₀ < Y ω} := measureReal_nonneg
  have hq0 : 0 ≤ P.real {ω | Y ω ≤ τ₀} := measureReal_nonneg
  have hD : min α (1 - α) ≤ α * P.real {ω | τ₀ < Y ω}
      + (1 - α) * P.real {ω | Y ω ≤ τ₀} := by
    have hκa : min α (1 - α) ≤ α := min_le_left _ _
    have hκb : min α (1 - α) ≤ 1 - α := min_le_right _ _
    nlinarith [mul_le_mul_of_nonneg_right hκa hp0, mul_le_mul_of_nonneg_right hκb hq0]
  have hDpos : 0 < α * P.real {ω | τ₀ < Y ω} + (1 - α) * P.real {ω | Y ω ≤ τ₀} :=
    lt_of_lt_of_le hκ hD
  have hB := continuousAt_expectile_score_integral hYm hY h0.le h1.le hb hs τ₀
  have hfin := hasDerivAt_of_affine_root (A := fun τ => ∫ ω, expectileScore α (Y ω) τ ∂P)
    (B := fun τ => ∫ ω, expectileScore α (Y ω) τ * s ω ∂P) hT0 hTc heq hAd
    (neg_ne_zero.2 hDpos.ne') hB
  refine ⟨hT0, ?_⟩
  rw [neg_div_neg_eq] at hfin
  exact hfin


/-! ### Existence, uniqueness and the `sInf` form of the expectile root -/

/-- If `F` is strictly decreasing, `F r = 0` and `a ≤ r ≤ b`, then
`sInf {θ | a ≤ θ ∧ θ ≤ b ∧ F θ ≤ 0} = r`. (The bracketed form of a root used to
define a functional of the measure.) -/
theorem sInf_bracket_eq_of_strictAnti {F : ℝ → ℝ} (hF : StrictAnti F) {r a b : ℝ}
    (hr : F r = 0) (ha : a ≤ r) (hb : r ≤ b) :
    sInf {θ : ℝ | a ≤ θ ∧ θ ≤ b ∧ F θ ≤ 0} = r := by
  apply IsLeast.csInf_eq
  refine ⟨⟨ha, hb, hr.le⟩, ?_⟩
  rintro θ ⟨_, _, hθ⟩
  by_contra hlt
  have := hF (not_le.1 hlt)
  linarith

/-- `τ ↦ E[ψ_α(Y, τ)]` is continuous. -/
theorem continuous_expectile_integral {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsFiniteMeasure P] {Y : Ω → ℝ} (hYm : Measurable Y) (hY : Integrable Y P)
    {α : ℝ} (h0 : 0 ≤ α) (h1 : α ≤ 1) :
    Continuous fun τ => ∫ ω, expectileScore α (Y ω) τ ∂P := by
  refine continuous_iff_continuousAt.2 (fun τ₀ => ?_)
  have := continuousAt_expectile_score_integral hYm hY h0 h1 (s := fun _ => (1 : ℝ))
    (M := 1) (fun ω => by simp) measurable_const τ₀
  simpa only [mul_one] using this

/-- `τ ↦ E[ψ_α(Y, τ) * s]` is continuous for a bounded measurable `s`. -/
theorem continuous_expectile_score_integral {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsFiniteMeasure P] {Y : Ω → ℝ} (hYm : Measurable Y)
    (hY : Integrable Y P) {α : ℝ} (h0 : 0 ≤ α) (h1 : α ≤ 1) {s : Ω → ℝ} {M : ℝ}
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) :
    Continuous fun τ => ∫ ω, expectileScore α (Y ω) τ * s ω ∂P :=
  continuous_iff_continuousAt.2 (fun τ₀ =>
    continuousAt_expectile_score_integral hYm hY h0 h1 hb hs τ₀)

/-- **Uniqueness of the root along the path.** For `P` a probability measure, `s` a
mean-zero measurable score with `|s| ≤ M`, `Y` integrable, `0 < α < 1` and
`|t| < 1 / M`, the map `τ ↦ ∫ ψ_α(Y, τ) d(affinePath P s t)` is strictly decreasing
(so it has at most one root, and `sInf_bracket_eq_of_strictAnti` applies). -/
theorem expectile_pathIntegral_strictAnti {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsProbabilityMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) (hmean : ∫ ω, s ω ∂P = 0)
    {Y : Ω → ℝ} (hYm : Measurable Y) (hY : Integrable Y P) {α : ℝ} (h0 : 0 < α)
    (h1 : α < 1) {t : ℝ} (ht : |t| < 1 / M) :
    StrictAnti fun τ => ∫ ω, expectileScore α (Y ω) τ
      ∂(AutoEIF.PsiDeriv.affinePath P s t) := by
  have hi := integrable_expectileScore hYm hY h0.le h1.le
  have hκ : 0 < min α (1 - α) := lt_min h0 (by linarith)
  have e : ∀ τ, ∫ ω, expectileScore α (Y ω) τ ∂(AutoEIF.PsiDeriv.affinePath P s t)
      = ∫ ω, (expectileScore α (Y ω) τ + t * (expectileScore α (Y ω) τ * s ω)) ∂P := by
    intro τ
    rw [integral_affinePath hM hb hs (hi τ) ht,
      integral_add (hi τ) ((integrable_mul_score hb hs (hi τ)).const_mul t),
      integral_const_mul]
  intro τ₁ τ₂ h
  simp only [e]
  have hint : Integrable (fun ω => min α (1 - α) * (τ₂ - τ₁) * (1 + t * s ω)) P :=
    ((integrable_const (1 : ℝ)).add ((integrable_score hb hs).const_mul t)).const_mul _
  have hc : ∫ ω, min α (1 - α) * (τ₂ - τ₁) * (1 + t * s ω) ∂P
      = min α (1 - α) * (τ₂ - τ₁) := by
    rw [integral_const_mul, integral_add (integrable_const (1 : ℝ))
      ((integrable_score hb hs).const_mul t), integral_const_mul, hmean]
    simp
  have hle : ∫ ω, min α (1 - α) * (τ₂ - τ₁) * (1 + t * s ω) ∂P
      ≤ ∫ ω, (expectileScore α (Y ω) τ₁ + t * (expectileScore α (Y ω) τ₁ * s ω)) ∂P
        - ∫ ω, (expectileScore α (Y ω) τ₂ + t * (expectileScore α (Y ω) τ₂ * s ω)) ∂P := by
    have i1 : Integrable (fun ω => expectileScore α (Y ω) τ₁
        + t * (expectileScore α (Y ω) τ₁ * s ω)) P :=
      (hi τ₁).add ((integrable_mul_score hb hs (hi τ₁)).const_mul t)
    have i2 : Integrable (fun ω => expectileScore α (Y ω) τ₂
        + t * (expectileScore α (Y ω) τ₂ * s ω)) P :=
      (hi τ₂).add ((integrable_mul_score hb hs (hi τ₂)).const_mul t)
    rw [← integral_sub i1 i2]
    refine integral_mono hint (i1.sub i2) (fun ω => ?_)
    have hpos := (AutoEIF.PsiDeriv.affine_density_pos hM hb ht ω).le
    have hg := expectileScore_gap h0.le h1.le (y := Y ω) h.le
    nlinarith [mul_le_mul_of_nonneg_right hg hpos]
  have hpos2 : 0 < min α (1 - α) * (τ₂ - τ₁) := mul_pos hκ (sub_pos.2 h)
  linarith

/-- **Existence of the root along the path.** For `P` a probability measure, `Y`
measurable and integrable, `0 < α < 1`, `s` measurable with `|s| ≤ M`, `τ₀` a root of
the base equation and `ε > 0`: for `t` near `0` there is a root `r` of the equation of
`affinePath P s t` with `|r - τ₀| ≤ ε` (intermediate value theorem on
`[τ₀ - ε, τ₀ + ε]`). -/
theorem eventually_exists_expectile_root {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsProbabilityMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {Y : Ω → ℝ} (hYm : Measurable Y)
    (hY : Integrable Y P) {α : ℝ} (h0 : 0 < α) (h1 : α < 1) {τ₀ : ℝ}
    (hroot0 : ∫ ω, expectileScore α (Y ω) τ₀ ∂P = 0) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ t in 𝓝 (0 : ℝ), ∃ r : ℝ, |r - τ₀| ≤ ε ∧
      ∫ ω, expectileScore α (Y ω) r ∂(AutoEIF.PsiDeriv.affinePath P s t) = 0 := by
  have hi := integrable_expectileScore hYm hY h0.le h1.le
  have hκ : 0 < min α (1 - α) := lt_min h0 (by linarith)
  have g1 := expectile_integral_gap hYm hY h0 h1 (τ₁ := τ₀) (τ₂ := τ₀ + ε) (by linarith)
  have g2 := expectile_integral_gap hYm hY h0 h1 (τ₁ := τ₀ - ε) (τ₂ := τ₀) (by linarith)
  have hp := mul_pos hκ hε
  have hA1 : (∫ ω, expectileScore α (Y ω) (τ₀ + ε) ∂P) < 0 := by
    have : τ₀ + ε - τ₀ = ε := by ring
    rw [this] at g1
    linarith
  have hA2 : 0 < ∫ ω, expectileScore α (Y ω) (τ₀ - ε) ∂P := by
    have : τ₀ - (τ₀ - ε) = ε := by ring
    rw [this] at g2
    linarith
  have c1 : ∀ᶠ t in 𝓝 (0 : ℝ), (∫ ω, expectileScore α (Y ω) (τ₀ + ε) ∂P)
      + t * ∫ ω, expectileScore α (Y ω) (τ₀ + ε) * s ω ∂P < 0 := by
    have hc : Continuous fun t : ℝ => (∫ ω, expectileScore α (Y ω) (τ₀ + ε) ∂P)
        + t * ∫ ω, expectileScore α (Y ω) (τ₀ + ε) * s ω ∂P := by fun_prop
    exact hc.continuousAt.eventually_lt continuousAt_const (by simpa using hA1)
  have c2 : ∀ᶠ t in 𝓝 (0 : ℝ), 0 < (∫ ω, expectileScore α (Y ω) (τ₀ - ε) ∂P)
      + t * ∫ ω, expectileScore α (Y ω) (τ₀ - ε) * s ω ∂P := by
    have hc : Continuous fun t : ℝ => (∫ ω, expectileScore α (Y ω) (τ₀ - ε) ∂P)
        + t * ∫ ω, expectileScore α (Y ω) (τ₀ - ε) * s ω ∂P := by fun_prop
    exact continuousAt_const.eventually_lt hc.continuousAt (by simpa using hA2)
  filter_upwards [c1, c2, eventually_abs_lt_inv hM] with t h1' h2' ht
  have hcont : Continuous fun τ => (∫ ω, expectileScore α (Y ω) τ ∂P)
      + t * ∫ ω, expectileScore α (Y ω) τ * s ω ∂P :=
    (continuous_expectile_integral hYm hY h0.le h1.le).add
      ((continuous_expectile_score_integral hYm hY h0.le h1.le hb hs).const_mul t)
  have hivt := intermediate_value_Icc' (by linarith : τ₀ - ε ≤ τ₀ + ε)
    hcont.continuousOn
  obtain ⟨r, hr, hr0⟩ := hivt ⟨h1'.le, h2'.le⟩
  refine ⟨r, abs_le.2 ⟨by linarith [hr.1], by linarith [hr.2]⟩, ?_⟩
  rw [integral_affinePath hM hb hs (hi r) ht]
  exact hr0

/-- **The `sInf`-bracket form: derivative of the expectile along the path.** Let
`Ψ(Q) = sInf {θ | a ≤ θ ∧ θ ≤ b ∧ E_Q[ψ_α(Y, θ)] ≤ 0}`, the smallest `θ` of a bracket
`[a, b]` with a nonpositive equation value. If `P` is a probability measure, `s` a
mean-zero measurable score with `|s| ≤ M`, `Y` measurable and integrable, `0 < α < 1`,
`τ₀ ∈ (a, b)` solves `E_P[ψ_α(Y, τ₀)] = 0` and `P(Y = τ₀) = 0`, then
`t ↦ Ψ(affinePath P s t)` has derivative at `0`
`E_P[ψ_α(Y, τ₀) * s] / (α * P(Y > τ₀) + (1 - α) * P(Y ≤ τ₀))`. -/
theorem hasDerivAt_expectile_sInf_affinePath {Ω : Type*} [MeasurableSpace Ω]
    {P : Measure Ω} [IsProbabilityMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) (hmean : ∫ ω, s ω ∂P = 0)
    {Y : Ω → ℝ} (hYm : Measurable Y) (hY : Integrable Y P) {α : ℝ} (h0 : 0 < α)
    (h1 : α < 1) {τ₀ a b : ℝ} (ha : a < τ₀) (hb' : τ₀ < b)
    (hroot0 : ∫ ω, expectileScore α (Y ω) τ₀ ∂P = 0)
    (hnoatom : P {ω | Y ω = τ₀} = 0) :
    HasDerivAt (fun t => sInf {θ : ℝ | a ≤ θ ∧ θ ≤ b ∧
        ∫ ω, expectileScore α (Y ω) θ ∂(AutoEIF.PsiDeriv.affinePath P s t) ≤ 0})
      ((∫ ω, expectileScore α (Y ω) τ₀ * s ω ∂P)
        / (α * P.real {ω | τ₀ < Y ω} + (1 - α) * P.real {ω | Y ω ≤ τ₀})) 0 := by
  have hε : 0 < min (τ₀ - a) (b - τ₀) := lt_min (by linarith) (by linarith)
  have hex := eventually_exists_expectile_root hM hb hs hYm hY h0 h1 hroot0 hε
  refine (hasDerivAt_expectile_root_affinePath hM hb hs hYm hY h0 h1 hroot0 hnoatom
    (T := fun t => sInf {θ : ℝ | a ≤ θ ∧ θ ≤ b ∧
      ∫ ω, expectileScore α (Y ω) θ ∂(AutoEIF.PsiDeriv.affinePath P s t) ≤ 0}) ?_).2
  filter_upwards [hex, eventually_abs_lt_inv hM] with t ⟨r, hr, hr0⟩ ht
  have hmin1 : min (τ₀ - a) (b - τ₀) ≤ τ₀ - a := min_le_left _ _
  have hmin2 : min (τ₀ - a) (b - τ₀) ≤ b - τ₀ := min_le_right _ _
  have hr' := abs_le.1 hr
  have hsInf := sInf_bracket_eq_of_strictAnti
    (expectile_pathIntegral_strictAnti hM hb hs hmean hYm hY h0 h1 ht) hr0
    (a := a) (b := b) (by linarith [hr'.1]) (by linarith [hr'.2])
  rw [hsInf]
  exact hr0

end AffChain
-- ============================================================================
-- END AFFINE PATH CHAIN LIBRARY
-- ============================================================================
