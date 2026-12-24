/-
CONDITIONAL EXPECTATION AS A FUNCTION OF THE MEASURE.

WHAT THIS FILE IS FOR. `autoeif.ir.CondExp(body, given)` denotes the random
function `E_P[body | σ(given)]`, and `autoeif.formal.lean_codegen.lean_expr` renders it
as Mathlib's `condExp` applied to the observation. That rendering is only
honest if the properties the derivation uses are properties `condExp` actually
has, and if the DEPENDENCE ON P is taken seriously: a conditional expectation
moves when the measure moves, and treating it as a frozen nuisance while
differentiating a functional that contains it loses terms.

This file records the second half. The first half — linearity, the tower
property, pull-out, a.e. congruence — is Mathlib's (`condExp_add`,
`condExp_smul`, `condExp_condExp_of_le`, `condExp_mul_of_stronglyMeasurable_*`,
`condExp_congr_ae`), so it is used rather than restated; the one shape the
Bayes formula needs, `P[1 + t·s | m] = 1 + t·P[s | m]`, is assembled from those
here.

WHAT IS PROVED.

  * `condExp_affinePath` — **conditional Bayes along the affine path.** For
    `dP_t/dP = 1 + t·s` with `|s| ≤ M` and `|t| < 1/M`,

        E_{P_t}[g | G] = (E_P[g|G] + t·E_P[g·s|G]) / (1 + t·E_P[s|G])   a.e.-P_t.

  * `condExp_residual_score` — `E[g·s|G] − E[g|G]·E[s|G] = E[(g − E[g|G])·s|G]`,
    the identity that turns the derivative of the Bayes formula into the
    residual form of the derivative rule below.

  * `hasDerivAt_condExp_ratio` — the derivative of the closed form at `t = 0`:
    `d/dt (A + t·B)/(1 + t·C)|₀ = B − A·C`. With `A = E[g|G]`, `B = E[g·s|G]`,
    `C = E[s|G]` and `condExp_residual_score`, that is the derivative rule
    `d/dt E_{P_t}[g|G]|₀ = E_P[(g − E_P[g|G])·s | G]`.

  * `residual_condExp_eq_zero`, `residual_orthogonal` — `E[Y − E[Y|G] | G] = 0`
    and its consequence, which is the cancellation the estimand
    `Ψ(P) = E[(Y − m_P(Z))²]` turns on.

  * `hasDerivAt_condExp_square_affine` — the COMPLETE scalar derivative of
    `E_{P_t}[E_{P_t}[g|G]^2]`. Reverse absolute continuity first transports the
    per-t Bayes identity to P. Local scalar integral equality then connects the
    target to a fixed-coefficient rational curve, whose derivative has the
    uniform integrable bound `144 K² M` on `|t| < 1/(2M)`.
  * `hasDerivAt_condExp_square_fixed` — fixed-Q outer integration on the SAME
    measurable observation space, with explicit `Q ≪ P`. There is no outer
    score term. A coordinate-domain Q_X requires a separate version/map bridge.

SCOPE AND LIMITS.

  * ONE PATH CLASS. `affinePath` with a BOUNDED score, exactly as in
    `PsiDeriv.lean`. It is not `PathwiseDifferentiableAt`, which quantifies over
    every QMD path with score in the tangent space.
  * PER-`t` ALMOST EVERYWHERE, NOT A COMMON NULL SET. `condExp_affinePath` is an
    a.e. identity FOR EACH FIXED `t`, and the exceptional set may depend on `t`.
    Nothing here upgrades that to "one null set outside which the identity holds
    for every nearby `t`", and the upgrade is not a presentational detail: the
    measure and the conditional version both move with `t`, so it would need an
    uncountable union of null sets. Any argument that differentiates
    `t ↦ E_{P_t}[g|G]` pointwise in `ω` needs the common-null-set form and must
    therefore supply it itself. `hasDerivAt_condExp_path_pointwise` does not need
    it: it is a statement about the CLOSED FORM `t ↦ (A ω + tB ω)/(1 + tC ω)`
    at a fixed `ω`, which is `t`-independent data, so no common null set is
    needed.
  * BOUNDED INTEGRAND. `g` is assumed bounded, which is what makes every
    interchange below elementary; the unbounded case is not covered.
  * `hasDerivAt_condExp_ratio` differentiates the CLOSED FORM the Bayes
    formula supplies. It is a statement about `t ↦ (A + tB)/(1 + tC)` at a
    fixed `ω`, not about differentiating `t ↦ E_{P_t}[g|G]` as a curve in L²,
    and it says nothing about interchanging that derivative with an outer
    integral. So it is NOT by itself a derivative of a functional: the
    bounded conditional-square theorem below supplies differentiation under the
    integral for its fixed-coefficient rational curve and proves the outer
    scalar derivative of that bounded target. It does not prove differentiation
    in L² or a moving-integrand conditional rule. The separate residual-square
    functional `Ψ(P) = E[(Y − m_P(Z))²]` is not claimed here.
  * GENERATION SCOPE. This lemma file alone is not a certificate for arbitrary
    input. A generated instance must bind the actual source, path, derivative
    and candidate, and establish the required outer scalar argument within its
    declared scope.
-/
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.ParametricIntegral

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.CondExpPath

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- The affine path `dP_t/dP = 1 + t·s`, as in `AutoEIF.PsiDeriv`. -/
noncomputable def affinePath (P : Measure[m₀] Ω) (s : Ω → ℝ) (t : ℝ) :
    Measure[m₀] Ω :=
  P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))

/-- A bounded score is admissible on a genuine neighbourhood of zero. -/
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

theorem abs_t_mul_M_lt_one {M t : ℝ} (hM : 0 < M) (ht : |t| < 1 / M) :
    |t| * M < 1 := by
  have := mul_lt_mul_of_pos_right ht hM
  rwa [one_div, inv_mul_cancel₀ (ne_of_gt hM)] at this

/-- A set integral against the path is a weighted set integral against `P`. -/
theorem setIntegral_affinePath (P : Measure[m₀] Ω) (s : Ω → ℝ) (t : ℝ)
    (hs : Measurable s) (hpos : ∀ ω, 0 ≤ 1 + t * s ω)
    {A : Set Ω} (hA : MeasurableSet A) (h : Ω → ℝ) :
    ∫ ω in A, h ω ∂(affinePath P s t) = ∫ ω in A, (1 + t * s ω) * h ω ∂P := by
  have hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal
  rw [affinePath, setIntegral_withDensity_eq_setIntegral_toReal_smul hmeas
      (Filter.Eventually.of_forall (fun ω => ENNReal.ofReal_lt_top)) h hA]
  refine integral_congr_ae (Filter.Eventually.of_forall (fun ω => ?_))
  show (ENNReal.ofReal (1 + t * s ω)).toReal • h ω = (1 + t * s ω) * h ω
  rw [smul_eq_mul, ENNReal.toReal_ofReal (hpos ω)]

/-- The same, over the whole space. -/
theorem integral_affinePath (P : Measure[m₀] Ω) (s : Ω → ℝ) (t : ℝ)
    (hs : Measurable s) (hpos : ∀ ω, 0 ≤ 1 + t * s ω) (h : Ω → ℝ) :
    ∫ ω, h ω ∂(affinePath P s t) = ∫ ω, (1 + t * s ω) * h ω ∂P := by
  have hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal
  rw [affinePath, integral_withDensity_eq_integral_toReal_smul hmeas
      (Filter.Eventually.of_forall (fun ω => ENNReal.ofReal_lt_top)) h]
  refine integral_congr_ae (Filter.Eventually.of_forall (fun ω => ?_))
  show (ENNReal.ofReal (1 + t * s ω)).toReal • h ω = (1 + t * s ω) * h ω
  rw [smul_eq_mul, ENNReal.toReal_ofReal (hpos ω)]

theorem isFiniteMeasure_affinePath (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (s : Ω → ℝ) {M : ℝ} (hsb : ∀ ω, |s ω| ≤ M) (t : ℝ) :
    IsFiniteMeasure (affinePath P s t) := by
  refine isFiniteMeasure_withDensity ?_
  have hb : ∀ ω, ENNReal.ofReal (1 + t * s ω) ≤ ENNReal.ofReal (1 + |t| * M) := by
    intro ω
    refine ENNReal.ofReal_le_ofReal ?_
    have : t * s ω ≤ |t| * M := by
      calc t * s ω ≤ |t * s ω| := le_abs_self _
        _ = |t| * |s ω| := abs_mul t (s ω)
        _ ≤ |t| * M := mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg t)
    linarith
  have hle : ∫⁻ ω, ENNReal.ofReal (1 + t * s ω) ∂P ≤ ENNReal.ofReal (1 + |t| * M) := by
    calc ∫⁻ ω, ENNReal.ofReal (1 + t * s ω) ∂P
        ≤ ∫⁻ _, ENNReal.ofReal (1 + |t| * M) ∂P := lintegral_mono hb
      _ = ENNReal.ofReal (1 + |t| * M) * P Set.univ := by simp
      _ = ENNReal.ofReal (1 + |t| * M) := by simp
  exact ne_top_of_le_ne_top (by simp) hle

theorem affinePath_ac (P : Measure[m₀] Ω) (s : Ω → ℝ) (t : ℝ) :
    affinePath P s t ≪ P := withDensity_absolutelyContinuous P _

/-- A bounded a.e.-strongly-measurable function is integrable on a finite
measure. -/
theorem integrable_of_bounded {μ : Measure[m₀] Ω} [IsFiniteMeasure μ] {f : Ω → ℝ}
    (hf : AEStronglyMeasurable f μ) {K : ℝ} (hb : ∀ᵐ ω ∂μ, |f ω| ≤ K) :
    Integrable f μ :=
  (integrable_const K).mono' hf (by simpa [Real.norm_eq_abs] using hb)

/-- A bounded function has a bounded conditional expectation. -/
theorem condExp_abs_le {m : MeasurableSpace Ω} {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] {f : Ω → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hb : ∀ ω, |f ω| ≤ K) : ∀ᵐ ω ∂P, |(P[f | m]) ω| ≤ K := by
  have := ae_bdd_condExp_of_ae_bdd (m := m) (μ := P) (f := f) (R := ⟨K, hK⟩)
    (Filter.Eventually.of_forall hb)
  filter_upwards [this] with ω hω
  simpa using hω

/-- The conditional denominator is bounded away from zero on the admissible
interval — which is what lets the Bayes formula below divide by it. -/
theorem condExp_denom_pos {m : MeasurableSpace Ω}
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hsb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    ∀ᵐ ω ∂P, 0 < 1 + t * (P[s | m]) ω := by
  have hbdd : ∀ᵐ ω ∂P, |s ω| ≤ (⟨M, hM.le⟩ : NNReal) :=
    Filter.Eventually.of_forall (fun ω => hsb ω)
  have hC := ae_bdd_condExp_of_ae_bdd (m := m) (μ := P) hbdd
  filter_upwards [hC] with ω hω
  have hle : |(P[s | m]) ω| ≤ M := by simpa using hω
  have h1 : |t * (P[s | m]) ω| < 1 := by
    rw [abs_mul]
    calc |t| * |(P[s | m]) ω| ≤ |t| * M := mul_le_mul_of_nonneg_left hle (abs_nonneg t)
      _ < (1 / M) * M := mul_lt_mul_of_pos_right ht hM
      _ = 1 := by field_simp
  have := neg_lt_of_abs_lt h1
  linarith

/-- Linearity, in the exact shape the Bayes formula needs. -/
theorem condExp_one_add_smul {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {s : Ω → ℝ}
    (hs : Integrable s P) (t : ℝ) :
    P[fun ω => 1 + t * s ω | m] =ᵐ[P] fun ω => 1 + t * (P[s | m]) ω := by
  have hadd : P[fun ω => 1 + t * s ω | m]
      =ᵐ[P] P[fun _ => (1 : ℝ) | m] + P[fun ω => t * s ω | m] :=
    condExp_add (integrable_const 1) (hs.const_mul t) m
  have hconst : P[fun _ => (1 : ℝ) | m] = fun _ => (1 : ℝ) :=
    condExp_const (μ := P) hm 1
  have hsmul : P[fun ω => t * s ω | m] =ᵐ[P] fun ω => t * (P[s | m]) ω := by
    simpa [smul_eq_mul] using (condExp_smul (𝕜 := ℝ) (μ := P) t s m)
  filter_upwards [hadd, hsmul] with ω h1 h2
  rw [h1]
  simp [Pi.add_apply, hconst, h2]

/-! ## Conditional Bayes along the path -/

/-- **Conditional Bayes along the affine path.**

`E_{P_t}[g | G] = (E_P[g|G] + t·E_P[g·s|G]) / (1 + t·E_P[s|G])`.

This is the statement that makes a conditional expectation a function OF THE
MEASURE. Freezing `E_P[g|G]` while differentiating a functional that contains
it loses exactly the terms this formula supplies. -/
theorem condExp_affinePath {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K)
    {t : ℝ} (ht : |t| < 1 / M) :
    (affinePath P s t)[g | m] =ᵐ[affinePath P s t]
      fun ω => ((P[g | m]) ω + t * (P[fun ω => g ω * s ω | m]) ω)
                 / (1 + t * (P[s | m]) ω) := by
  haveI hfin : IsFiniteMeasure (affinePath P s t) :=
    isFiniteMeasure_affinePath P s hsb t
  have hpos : ∀ ω, (0:ℝ) < 1 + t * s ω := affine_density_pos hM hsb ht
  have hac : affinePath P s t ≪ P := affinePath_ac P s t
  have hlow : 0 < 1 - |t| * M := by
    have := abs_t_mul_M_lt_one hM ht; linarith
  have hsi : Integrable s P :=
    integrable_of_bounded hs.stronglyMeasurable.aestronglyMeasurable
      (Filter.Eventually.of_forall hsb)
  have hgi : Integrable g P :=
    integrable_of_bounded hg.aestronglyMeasurable (Filter.Eventually.of_forall hgb)
  have hgsb : ∀ ω, |g ω * s ω| ≤ K * M := by
    intro ω
    rw [abs_mul]
    exact mul_le_mul (hgb ω) (hsb ω) (abs_nonneg _) hK
  have hgsi : Integrable (fun ω => g ω * s ω) P :=
    integrable_of_bounded (hg.mul hs.stronglyMeasurable).aestronglyMeasurable
      (Filter.Eventually.of_forall hgsb)
  set A := P[g | m] with hAdef
  set B := P[fun ω => g ω * s ω | m] with hBdef
  set C := P[s | m] with hCdef
  set cand : Ω → ℝ := fun ω => (A ω + t * B ω) / (1 + t * C ω) with hcanddef
  have hcm : StronglyMeasurable[m] cand :=
    ((stronglyMeasurable_condExp (m := m) (f := g)).add
        (stronglyMeasurable_const.mul stronglyMeasurable_condExp)).div
      (stronglyMeasurable_const.add
        (stronglyMeasurable_const.mul stronglyMeasurable_condExp))
  have hAb : ∀ᵐ ω ∂P, |A ω| ≤ K := condExp_abs_le hK hgb
  have hBb : ∀ᵐ ω ∂P, |B ω| ≤ K * M := condExp_abs_le (by positivity) hgsb
  have hCb : ∀ᵐ ω ∂P, |C ω| ≤ M := condExp_abs_le hM.le hsb
  have hdenlb : ∀ᵐ ω ∂P, 1 - |t| * M ≤ 1 + t * C ω := by
    filter_upwards [hCb] with ω hc
    have h2 : |t * C ω| ≤ |t| * M := by
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left hc (abs_nonneg t)
    have := (abs_le.1 h2).1
    linarith
  have hdenpos : ∀ᵐ ω ∂P, 0 < 1 + t * C ω := by
    filter_upwards [hdenlb] with ω h; linarith
  set Kb : ℝ := (K + |t| * (K * M)) / (1 - |t| * M) with hKbdef
  have hKb0 : 0 ≤ Kb := by
    refine div_nonneg ?_ hlow.le
    have : 0 ≤ |t| * (K * M) := by positivity
    linarith
  have hcandb : ∀ᵐ ω ∂P, |cand ω| ≤ Kb := by
    filter_upwards [hAb, hBb, hdenlb, hdenpos] with ω ha hb hdl hd
    have hN : |A ω + t * B ω| ≤ K + |t| * (K * M) := by
      calc |A ω + t * B ω| ≤ |A ω| + |t * B ω| := abs_add_le _ _
        _ ≤ K + |t| * (K * M) := by
            rw [abs_mul]
            exact add_le_add ha (mul_le_mul_of_nonneg_left hb (abs_nonneg t))
    have hNnn : (0:ℝ) ≤ |A ω + t * B ω| := abs_nonneg _
    have hKbD : Kb * (1 - |t| * M) = K + |t| * (K * M) := by
      rw [hKbdef]; field_simp
    have heq : |cand ω| * (1 + t * C ω) = |A ω + t * B ω| := by
      rw [hcanddef]
      simp only
      rw [abs_div, abs_of_pos hd]
      field_simp
    have hkey : |cand ω| * (1 + t * C ω) ≤ Kb * (1 + t * C ω) := by
      rw [heq]
      nlinarith [hN, hdl, hKb0, hKbD]
    exact le_of_mul_le_mul_right hkey hd
  have hcandμ' : Integrable cand (affinePath P s t) :=
    integrable_of_bounded (hcm.mono hm).aestronglyMeasurable (hac.ae_le hcandb)
  have hgμ' : Integrable g (affinePath P s t) :=
    integrable_of_bounded hg.aestronglyMeasurable (Filter.Eventually.of_forall hgb)
  have hdensP : Integrable (fun ω => 1 + t * s ω) P :=
    (integrable_const 1).add (hsi.const_mul t)
  have hprodP : Integrable (fun ω => (1 + t * s ω) * cand ω) P := by
    refine integrable_of_bounded
      (((stronglyMeasurable_const.add
        (stronglyMeasurable_const.mul hs.stronglyMeasurable)).mul
          (hcm.mono hm)).aestronglyMeasurable)
      (K := (1 + |t| * M) * Kb) ?_
    filter_upwards [hcandb] with ω hc
    rw [abs_mul, abs_of_pos (hpos ω)]
    refine mul_le_mul ?_ hc (abs_nonneg _) (by positivity)
    have h2 : t * s ω ≤ |t| * M := by
      calc t * s ω ≤ |t * s ω| := le_abs_self _
        _ = |t| * |s ω| := abs_mul t (s ω)
        _ ≤ |t| * M := mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg t)
    linarith
  refine (ae_eq_condExp_of_forall_setIntegral_eq hm hgμ'
    (fun E _ _ => hcandμ'.integrableOn) ?_ (hcm.aestronglyMeasurable)).symm
  intro E hE _
  have hE₀ : MeasurableSet[m₀] E := hm E hE
  rw [setIntegral_affinePath P s t hs (fun ω => (hpos ω).le) hE₀,
      setIntegral_affinePath P s t hs (fun ω => (hpos ω).le) hE₀]
  have hR : ∫ ω in E, (1 + t * s ω) * g ω ∂P
      = ∫ ω in E, A ω ∂P + t * ∫ ω in E, B ω ∂P := by
    rw [hAdef, hBdef, setIntegral_condExp hm hgi hE, setIntegral_condExp hm hgsi hE]
    rw [setIntegral_congr_ae hE₀ (Filter.Eventually.of_forall
      (fun ω _ => by ring :
        ∀ ω, ω ∈ E → (1 + t * s ω) * g ω = g ω + t * (g ω * s ω)))]
    rw [integral_add hgi.integrableOn (hgsi.const_mul t).integrableOn,
        integral_const_mul]
  have hpull : P[fun ω => (1 + t * s ω) * cand ω | m]
      =ᵐ[P] (P[fun ω => 1 + t * s ω | m]) * cand :=
    condExp_mul_of_stronglyMeasurable_right hcm hprodP hdensP
  have hclear : ∀ᵐ ω ∂P, (1 + t * C ω) * cand ω = A ω + t * B ω := by
    filter_upwards [hdenpos] with ω hd
    rw [hcanddef]
    field_simp
  have hL : ∫ ω in E, (1 + t * s ω) * cand ω ∂P
      = ∫ ω in E, A ω ∂P + t * ∫ ω in E, B ω ∂P := by
    rw [← setIntegral_condExp hm hprodP hE]
    have hcongr : ∀ᵐ ω ∂P, (P[fun ω => (1 + t * s ω) * cand ω | m]) ω
        = A ω + t * B ω := by
      filter_upwards [hpull, condExp_one_add_smul hm hsi t, hclear] with ω e1 e2 e3
      rw [e1]
      simp only [Pi.mul_apply]
      rw [e2]
      exact e3
    rw [setIntegral_congr_ae hE₀ (by filter_upwards [hcongr] with ω h using
      fun _ => h)]
    have hAint : IntegrableOn A E P := integrable_condExp.integrableOn
    have hBint : IntegrableOn (fun ω => t * B ω) E P :=
      (integrable_condExp.const_mul t).integrableOn
    rw [integral_add hAint hBint, integral_const_mul]
  rw [hL, hR]

/-! ## The derivative rule -/

/-- `E[g·s|G] − E[g|G]·E[s|G] = E[(g − E[g|G])·s | G]`.

The bridge between the derivative of the Bayes formula and the residual form
of the derivative rule. Pull-out is what does the work: `E[g|G]` is
`G`-measurable, so it comes out of the inner conditional expectation. -/
theorem condExp_residual_score {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {g s : Ω → ℝ}
    (hgs : Integrable (fun ω => g ω * s ω) P)
    (hs : Integrable s P)
    (hAs : Integrable (fun ω => (P[g | m]) ω * s ω) P) :
    P[fun ω => (g ω - (P[g | m]) ω) * s ω | m]
      =ᵐ[P] fun ω => (P[fun ω => g ω * s ω | m]) ω
                       - (P[g | m]) ω * (P[s | m]) ω := by
  have hexp : (fun ω => (g ω - (P[g | m]) ω) * s ω)
      = fun ω => g ω * s ω - (P[g | m]) ω * s ω := by
    funext ω; ring
  rw [hexp]
  have hsub : P[fun ω => g ω * s ω - (P[g | m]) ω * s ω | m]
      =ᵐ[P] P[fun ω => g ω * s ω | m] - P[fun ω => (P[g | m]) ω * s ω | m] :=
    condExp_sub hgs hAs m
  have hpull : P[fun ω => (P[g | m]) ω * s ω | m]
      =ᵐ[P] fun ω => (P[g | m]) ω * (P[s | m]) ω :=
    condExp_mul_of_stronglyMeasurable_left stronglyMeasurable_condExp hAs hs
  filter_upwards [hsub, hpull] with ω h1 h2
  rw [h1]
  simp [Pi.sub_apply, h2]

/-- **The density-path derivative rule for a conditional expectation.**

`d/dt (E_P[g|G] + t·E_P[g·s|G]) / (1 + t·E_P[s|G])` at `t = 0` equals
`E_P[g·s|G] − E_P[g|G]·E_P[s|G]`, which `condExp_residual_score` identifies
with `E_P[(g − E_P[g|G])·s | G]`.

SCOPE. Combined with `condExp_affinePath` this is the derivative rule for a
`t`-independent integrand. It differentiates the closed form at a fixed `ω`; it
is not a statement in `L²`, and it does not interchange with an outer
integral. -/
theorem hasDerivAt_condExp_ratio (a b c : ℝ) :
    HasDerivAt (fun t : ℝ => (a + t * b) / (1 + t * c)) (b - a * c) 0 := by
  have hnum : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const b).const_add a
  have hden : HasDerivAt (fun t : ℝ => 1 + t * c) c 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const c).const_add (1 : ℝ)
  have hne : (1 : ℝ) + 0 * c ≠ 0 := by norm_num
  have := hnum.div hden hne
  convert this using 1
  ring

/-- **The conditional-expectation derivative rule, assembled.**

`d/dt E_{P_t}[g | G]|₀ = E_P[(g − E_P[g|G])·s | G]`, almost everywhere,
where the left side is the closed form `condExp_affinePath` supplies.

The two ingredients are `hasDerivAt_condExp_ratio` (the derivative of the
closed form is `B − A·C`) and `condExp_residual_score` (`B − A·C` IS
`E[(g − E[g|G])·s | G]`). Stated as a theorem so that Lean checks the
combination of the two lemmas.

SCOPE, again: this differentiates the closed form pointwise in `ω`. It is not a
derivative in L², and it does not interchange with an outer integral. -/
theorem hasDerivAt_condExp_path_pointwise {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {g s : Ω → ℝ}
    (hgs : Integrable (fun ω => g ω * s ω) P)
    (hs : Integrable s P)
    (hAs : Integrable (fun ω => (P[g | m]) ω * s ω) P) :
    ∀ᵐ ω ∂P, HasDerivAt
      (fun t : ℝ => ((P[g | m]) ω + t * (P[fun ω => g ω * s ω | m]) ω)
                      / (1 + t * (P[s | m]) ω))
      ((P[fun ω => (g ω - (P[g | m]) ω) * s ω | m]) ω) 0 := by
  filter_upwards [condExp_residual_score hm hgs hs hAs] with ω hω
  have h := hasDerivAt_condExp_ratio ((P[g | m]) ω)
    ((P[fun ω => g ω * s ω | m]) ω) ((P[s | m]) ω)
  rwa [← hω] at h

/-! ## Complete outer scalar derivatives

The fixed baseline functions in the rational curve have a common a.e. bound.
The moving conditional version is used only to prove a scalar equality for each
fixed nearby t. In particular no interchange of `∀ t, ∀ᵐ ω` is made.
-/

/-- Strict local positivity supplies the missing direction of absolute continuity. -/
theorem affinePath_reverse_ac (P : Measure[m₀] Ω) {s : Ω → ℝ}
    (hs : Measurable s) {M : ℝ} (hM : 0 < M) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) : P ≪ affinePath P s t := by
  apply withDensity_absolutelyContinuous'
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal.aemeasurable
  exact Filter.Eventually.of_forall fun ω =>
    ne_of_gt (ENNReal.ofReal_pos.mpr (affine_density_pos hM hsb ht ω))

/-- Bayes at each fixed t, transported from P_t to P by reverse AC. -/
theorem condExp_affinePath_baseline_ae {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K)
    {t : ℝ} (ht : |t| < 1 / M) :
    (affinePath P s t)[g | m] =ᵐ[P]
      fun ω => ((P[g | m]) ω + t * (P[fun ω => g ω * s ω | m]) ω)
        / (1 + t * (P[s | m]) ω) :=
  (affinePath_reverse_ac P hs hM hsb ht).ae_le
    (condExp_affinePath hm P hK hM hs hsb hg hgb ht)

/-- Scalar integrand for a rational conditional curve and an affine outer weight.
The same construction with v=0 is the fixed-measure rule. -/
noncomputable def weightedRatioSquare (a b c v t : ℝ) : ℝ :=
  (1 + t * v) * ((a + t * b) / (1 + t * c)) ^ 2

noncomputable def weightedRatioSquareDeriv (a b c v t : ℝ) : ℝ :=
  v * ((a + t * b) / (1 + t * c)) ^ 2 +
    (1 + t * v) * (2 * ((a + t * b) / (1 + t * c)) *
      ((b - a * c) / (1 + t * c) ^ 2))

theorem hasDerivAt_weightedRatioSquare (a b c v t : ℝ)
    (hd : 1 + t * c ≠ 0) :
    HasDerivAt (weightedRatioSquare a b c v)
      (weightedRatioSquareDeriv a b c v t) t := by
  have hn : HasDerivAt (fun x : ℝ => a + x * b) b t := by
    simpa using ((hasDerivAt_id t).mul_const b).const_add a
  have hd' : HasDerivAt (fun x : ℝ => 1 + x * c) c t := by
    simpa using ((hasDerivAt_id t).mul_const c).const_add (1 : ℝ)
  have hq : HasDerivAt (fun x : ℝ => (a + x * b) / (1 + x * c))
      ((b - a * c) / (1 + t * c) ^ 2) t := by
    convert hn.div hd' hd using 1 <;> ring
  have hv : HasDerivAt (fun x : ℝ => 1 + x * v) v t := by
    simpa using ((hasDerivAt_id t).mul_const v).const_add (1 : ℝ)
  convert hv.mul (hq.pow 2) using 1 <;>
    simp only [weightedRatioSquare, weightedRatioSquareDeriv, Pi.pow_apply,
      Nat.cast_ofNat, pow_one] <;> ring

/-- Explicit uniform envelope on the half-radius. It depends only on the
bounded input and score, not t or an uncountable family of conditional versions. -/
theorem weightedRatioSquareDeriv_bound {a b c v t K M : ℝ}
    (hK : 0 ≤ K) (hM : 0 < M) (ha : |a| ≤ K) (hb : |b| ≤ K * M)
    (hc : |c| ≤ M) (hv : |v| ≤ M) (ht : |t| < 1 / (2 * M)) :
    |weightedRatioSquareDeriv a b c v t| ≤ 144 * K ^ 2 * M := by
  have htM : |t| * M < 1 / 2 := by
    have := abs_t_mul_M_lt_one (by positivity : 0 < 2 * M) ht
    nlinarith
  have htc : |t * c| ≤ |t| * M := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hc (abs_nonneg _)
  have htv : |t * v| ≤ |t| * M := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hv (abs_nonneg _)
  have hden : 1 / 2 < 1 + t * c := by
    have := (abs_le.mp htc).1; linarith
  have hnum : |a + t * b| ≤ 2 * K := by
    calc |a + t * b| ≤ |a| + |t * b| := abs_add_le _ _
      _ ≤ K + |t| * (K * M) := by
        rw [abs_mul]
        exact add_le_add ha (mul_le_mul_of_nonneg_left hb (abs_nonneg _))
      _ ≤ 2 * K := by
        nlinarith [mul_nonneg hK (sub_nonneg.mpr htM.le)]
  have hq : |(a + t * b) / (1 + t * c)| ≤ 4 * K := by
    rw [abs_div, abs_of_pos (by linarith : 0 < 1 + t * c), div_le_iff₀ (by linarith)]
    nlinarith [mul_nonneg hK (sub_nonneg.mpr hden.le)]
  have hbc : |b - a * c| ≤ 2 * K * M := by
    calc |b - a * c| ≤ |b| + |a * c| := by simpa using abs_sub_le b 0 (a * c)
      _ ≤ K * M + K * M := by
        rw [abs_mul]
        exact add_le_add hb (mul_le_mul ha hc (abs_nonneg _) hK)
      _ = 2 * K * M := by ring
  have hqd : |(b - a * c) / (1 + t * c) ^ 2| ≤ 8 * K * M := by
    rw [abs_div, abs_of_nonneg (sq_nonneg (1 + t * c)),
      div_le_iff₀ (sq_pos_of_pos (by linarith))]
    have hsq : 1 / 4 ≤ (1 + t * c) ^ 2 := by nlinarith
    nlinarith [mul_nonneg (by positivity : 0 ≤ K * M) (sub_nonneg.mpr hsq)]
  have hw : |1 + t * v| ≤ 2 := by
    calc |1 + t * v| ≤ |(1 : ℝ)| + |t * v| := abs_add_le _ _
      _ ≤ 2 := by norm_num at *; linarith
  unfold weightedRatioSquareDeriv
  calc
    |v * ((a + t * b) / (1 + t * c)) ^ 2 +
        (1 + t * v) * (2 * ((a + t * b) / (1 + t * c)) *
          ((b - a * c) / (1 + t * c) ^ 2))|
      ≤ |v| * |(a + t * b) / (1 + t * c)| ^ 2 +
        |1 + t * v| * (2 * |(a + t * b) / (1 + t * c)| *
          |(b - a * c) / (1 + t * c) ^ 2|) := by
        calc _ ≤ |v * ((a + t * b) / (1 + t * c)) ^ 2| +
            |(1 + t * v) * (2 * ((a + t * b) / (1 + t * c)) *
              ((b - a * c) / (1 + t * c) ^ 2))| := abs_add_le _ _
          _ = _ := by
            rw [abs_mul, abs_pow, abs_mul, abs_mul, abs_mul]
            norm_num
    _ ≤ M * (4 * K) ^ 2 + 2 * (2 * (4 * K) * (8 * K * M)) := by
      gcongr
    _ = 144 * K ^ 2 * M := by ring

/-- Generic outer-integral rule. All derivative and domination hypotheses are
proved here from bounds on four fixed measurable functions. -/
theorem hasDerivAt_integral_weighted_ratio_square
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q] (A B C V : Ω → ℝ)
    (hA : StronglyMeasurable A) (hB : StronglyMeasurable B)
    (hC : StronglyMeasurable C) (hV : StronglyMeasurable V)
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hb : ∀ᵐ ω ∂Q, |A ω| ≤ K ∧ |B ω| ≤ K * M ∧ |C ω| ≤ M ∧ |V ω| ≤ M) :
    HasDerivAt (fun t => ∫ ω, weightedRatioSquare (A ω) (B ω) (C ω) (V ω) t ∂Q)
      (∫ ω, V ω * (A ω) ^ 2 + 2 * A ω * (B ω - A ω * C ω) ∂Q) 0 := by
  let F := fun t ω => weightedRatioSquare (A ω) (B ω) (C ω) (V ω) t
  let F' := fun t ω => weightedRatioSquareDeriv (A ω) (B ω) (C ω) (V ω) t
  have hFm (t : ℝ) : StronglyMeasurable (F t) := by
    dsimp [F, weightedRatioSquare]
    exact (stronglyMeasurable_const.add (stronglyMeasurable_const.mul hV)).mul
      (((hA.add (stronglyMeasurable_const.mul hB)).div
        (stronglyMeasurable_const.add (stronglyMeasurable_const.mul hC))).pow 2)
  have hFi : Integrable (F 0) Q := by
    apply integrable_of_bounded (hFm 0).aestronglyMeasurable (K := K ^ 2)
    filter_upwards [hb] with ω h
    simpa [F, weightedRatioSquare, abs_pow] using pow_le_pow_left₀ (abs_nonneg _) h.1 2
  have hF'm : AEStronglyMeasurable (F' 0) Q := by
    simpa [F', weightedRatioSquareDeriv] using
      ((hV.mul (hA.pow 2)).add
        ((stronglyMeasurable_const.mul hA).mul (hB.sub (hA.mul hC)))).aestronglyMeasurable
  have hbound : ∀ᵐ ω ∂Q, ∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * M)),
      ‖F' t ω‖ ≤ 144 * K ^ 2 * M := by
    filter_upwards [hb] with ω h t ht
    exact weightedRatioSquareDeriv_bound hK hM h.1 h.2.1 h.2.2.1 h.2.2.2
      (by simpa [Real.dist_eq] using ht)
  have hdiff : ∀ᵐ ω ∂Q, ∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * M)),
      HasDerivAt (fun x => F x ω) (F' t ω) t := by
    filter_upwards [hb] with ω h t ht
    apply hasDerivAt_weightedRatioSquare
    have ht' : |t| < 1 / M := by
      have ht'' : |t| < 1 / (2 * M) := by simpa [Real.dist_eq] using ht
      have : 1 / (2 * M) < 1 / M := one_div_lt_one_div_of_lt hM (by linarith)
      exact ht''.trans this
    exact ne_of_gt (affine_density_pos hM (fun _ : Unit => h.2.2.1) ht' ())
  have hd := (hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / (2 * M)))
    (Filter.Eventually.of_forall fun t => (hFm t).aestronglyMeasurable)
    hFi hF'm hbound (integrable_const (144 * K ^ 2 * M)) hdiff).2
  simpa [F, F', weightedRatioSquareDeriv] using hd

/-- Derivative of the COMPLETE scalar target E_{P_t}[E_{P_t}[g|m]^2].
The outer variation is the first summand. Mean-zero scores additionally give
probability paths by the PsiDeriv adapter; the calculus holds even for
the finite positive tilted measures when that statistical restriction is absent. -/
theorem hasDerivAt_condExp_square_affine {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2
      ∂(affinePath P s t))
      (∫ ω, s ω * (P[g | m] ω) ^ 2 + 2 * (P[g | m] ω) *
        ((P[fun x => g x * s x | m] ω) - (P[g | m] ω) * (P[s | m] ω)) ∂P) 0 := by
  have hbB : ∀ ω, |g ω * s ω| ≤ K * M := by
    intro ω
    rw [abs_mul]
    exact mul_le_mul (hgb ω) (hsb ω) (abs_nonneg _) hK
  have hb : ∀ᵐ ω ∂P, |P[g | m] ω| ≤ K ∧
      |P[fun x => g x * s x | m] ω| ≤ K * M ∧ |P[s | m] ω| ≤ M ∧ |s ω| ≤ M := by
    filter_upwards [condExp_abs_le hK hgb,
      condExp_abs_le (mul_nonneg hK hM.le) hbB, condExp_abs_le hM.le hsb] with ω ha hb hc
    exact ⟨ha, hb, hc, hsb ω⟩
  have hd := hasDerivAt_integral_weighted_ratio_square P
    (P[g | m]) (P[fun x => g x * s x | m]) (P[s | m]) s
    (stronglyMeasurable_condExp.mono hm) (stronglyMeasurable_condExp.mono hm)
    (stronglyMeasurable_condExp.mono hm) hs.stronglyMeasurable hK hM hb
  refine hd.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  rw [integral_affinePath P s t hs (fun ω => (affine_density_pos hM hsb ht' ω).le)]
  apply integral_congr_ae
  filter_upwards [condExp_affinePath_baseline_ae hm P hK hM hs hsb hg hgb ht'] with ω he
  simp only [he, weightedRatioSquare]

/-- Fixed-Q control on the SAME measurable observation space. Q≪P transports
the chosen conditional version to Q. A coordinate-domain Q_X needs a separate
map/representative bridge and is not claimed by this theorem.
The derivative contains no variation of the outer law. -/
theorem hasDerivAt_condExp_square_fixed {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P Q : Measure[m₀] Ω) [IsProbabilityMeasure P] [IsFiniteMeasure Q]
    (hQP : Q ≪ P) {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2 ∂Q)
      (∫ ω, 2 * (P[g | m] ω) *
        ((P[fun x => g x * s x | m] ω) - (P[g | m] ω) * (P[s | m] ω)) ∂Q) 0 := by
  have hbB : ∀ ω, |g ω * s ω| ≤ K * M := by
    intro ω
    rw [abs_mul]
    exact mul_le_mul (hgb ω) (hsb ω) (abs_nonneg _) hK
  have hb : ∀ᵐ ω ∂Q, |P[g | m] ω| ≤ K ∧
      |P[fun x => g x * s x | m] ω| ≤ K * M ∧ |P[s | m] ω| ≤ M ∧ |(0 : ℝ)| ≤ M := by
    apply hQP.ae_le
    filter_upwards [condExp_abs_le hK hgb,
      condExp_abs_le (mul_nonneg hK hM.le) hbB, condExp_abs_le hM.le hsb] with ω ha hb hc
    exact ⟨ha, hb, hc, by simpa using hM.le⟩
  have hd := hasDerivAt_integral_weighted_ratio_square Q
    (P[g | m]) (P[fun x => g x * s x | m]) (P[s | m]) (fun _ => 0)
    (stronglyMeasurable_condExp.mono hm) (stronglyMeasurable_condExp.mono hm)
    (stronglyMeasurable_condExp.mono hm) stronglyMeasurable_const hK hM hb
  simp only [zero_mul, zero_add] at hd
  refine hd.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  apply integral_congr_ae
  filter_upwards [hQP.ae_le (condExp_affinePath_baseline_ae hm P hK hM hs hsb hg hgb ht')]
    with ω he
  simp [he, weightedRatioSquare]

/-- Pull-out converts the complete scalar rate into its raw score representer.
The hypotheses are integrability obligations, not a derivative or correctness
assumption; bounded g and s discharge them in the centered theorem below. -/
theorem condExp_square_rate_eq_integral {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    (hs : Integrable s P) (hgs : Integrable (fun ω => g ω * s ω) P)
    (hAgs : Integrable (fun ω => (P[g | m] ω) * (g ω * s ω)) P)
    (hAAs : Integrable (fun ω => (P[g | m] ω) ^ 2 * s ω) P) :
    (∫ ω, s ω * (P[g | m] ω) ^ 2 + 2 * (P[g | m] ω) *
      ((P[fun x => g x * s x | m] ω) - (P[g | m] ω) * (P[s | m] ω)) ∂P) =
    ∫ ω, (2 * (P[g | m] ω) * g ω - (P[g | m] ω) ^ 2) * s ω ∂P := by
  let A := P[g | m]
  let B := P[fun x => g x * s x | m]
  let C := P[s | m]
  have hpB := condExp_mul_of_stronglyMeasurable_left
    (f := A) (g := fun ω => g ω * s ω) stronglyMeasurable_condExp hAgs hgs
  have hpC := condExp_mul_of_stronglyMeasurable_left
    (f := fun ω => A ω ^ 2) (g := s) (stronglyMeasurable_condExp.pow 2) hAAs hs
  have hAB : Integrable (fun ω => A ω * B ω) P := integrable_condExp.congr hpB
  have hAC : Integrable (fun ω => A ω ^ 2 * C ω) P := integrable_condExp.congr hpC
  have hU : Integrable (fun ω => s ω * A ω ^ 2) P :=
    hAAs.congr (Filter.Eventually.of_forall fun ω => mul_comm _ _)
  have hsum : Integrable (fun ω => s ω * A ω ^ 2 + 2 * (A ω * B ω)) P := by
    simpa only [Pi.add_apply] using hU.add (hAB.const_mul 2)
  have hBeq : (∫ ω, A ω * B ω ∂P) = ∫ ω, A ω * (g ω * s ω) ∂P := by
    calc _ = ∫ ω, (P[fun x => A x * (g x * s x) | m]) ω ∂P := integral_congr_ae hpB.symm
      _ = _ := integral_condExp hm
  have hCeq : (∫ ω, A ω ^ 2 * C ω ∂P) = ∫ ω, A ω ^ 2 * s ω ∂P := by
    calc _ = ∫ ω, (P[fun x => A x ^ 2 * s x | m]) ω ∂P := integral_congr_ae hpC.symm
      _ = _ := integral_condExp hm
  have hUeq : (∫ ω, s ω * A ω ^ 2 ∂P) = ∫ ω, A ω ^ 2 * s ω ∂P :=
    integral_congr_ae (Filter.Eventually.of_forall fun ω => mul_comm _ _)
  change (∫ ω, s ω * A ω ^ 2 + 2 * A ω * (B ω - A ω * C ω) ∂P) = _
  calc
    _ = ∫ ω, (s ω * A ω ^ 2 + 2 * (A ω * B ω)) - 2 * (A ω ^ 2 * C ω) ∂P :=
      integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)
    _ = (∫ ω, s ω * A ω ^ 2 ∂P) + 2 * (∫ ω, A ω * B ω ∂P) -
        2 * (∫ ω, A ω ^ 2 * C ω ∂P) := by
      rw [integral_sub hsum (hAC.const_mul 2),
        integral_add hU (hAB.const_mul 2), integral_const_mul, integral_const_mul]
    _ = 2 * (∫ ω, A ω * (g ω * s ω) ∂P) - (∫ ω, A ω ^ 2 * s ω ∂P) := by
      rw [hUeq, hBeq, hCeq]; ring
    _ = ∫ ω, 2 * (A ω * (g ω * s ω)) - A ω ^ 2 * s ω ∂P := by
      rw [integral_sub (hAgs.const_mul 2) hAAs, integral_const_mul]
    _ = _ := integral_congr_ae (Filter.Eventually.of_forall fun ω => by dsimp [A]; ring)

/-- Centering is defined from the original conditional-square target. -/
noncomputable def condExpSquareGradient (P : Measure[m₀] Ω)
    (m : MeasurableSpace Ω) (g : Ω → ℝ) : Ω → ℝ :=
  fun ω => 2 * (P[g | m] ω) * g ω - (P[g | m] ω) ^ 2 -
    ∫ x, (P[g | m] x) ^ 2 ∂P

/-- The source-derived centered gradient has both required regularity properties.
Its zero mean is proved by pull-out; it is not assumed from the score identity. -/
theorem condExp_square_gradient_memLp_zero {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g : Ω → ℝ}
    {K : ℝ} (hK : 0 ≤ K) (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    MemLp (condExpSquareGradient P m g) 2 P ∧
      (∫ ω, condExpSquareGradient P m g ω ∂P) = 0 := by
  let A := P[g | m]
  let ψ := ∫ ω, A ω ^ 2 ∂P
  have hA : StronglyMeasurable[m₀] A := stronglyMeasurable_condExp.mono hm
  have hAb : ∀ᵐ ω ∂P, |A ω| ≤ K := condExp_abs_le hK hgb
  have hgi : Integrable g P := integrable_of_bounded hg.aestronglyMeasurable
    (Filter.Eventually.of_forall hgb)
  have hAg : Integrable (fun ω => A ω * g ω) P := by
    apply integrable_of_bounded (hA.mul hg).aestronglyMeasurable (K := K * K)
    filter_upwards [hAb] with ω ha
    change |A ω * g ω| ≤ K * K
    rw [abs_mul]
    exact mul_le_mul ha (hgb ω) (abs_nonneg _) hK
  have hAA : Integrable (fun ω => A ω ^ 2) P := by
    apply integrable_of_bounded (hA.pow 2).aestronglyMeasurable (K := K ^ 2)
    filter_upwards [hAb] with ω ha
    simpa [abs_pow] using pow_le_pow_left₀ (abs_nonneg _) ha 2
  have hp := condExp_mul_of_stronglyMeasurable_left
    (f := A) (g := g) stronglyMeasurable_condExp hAg hgi
  have hAgeq : (∫ ω, A ω * g ω ∂P) = ψ := by
    calc _ = ∫ ω, (P[fun x => A x * g x | m]) ω ∂P := (integral_condExp hm).symm
      _ = ψ := integral_congr_ae (by
        filter_upwards [hp] with ω he
        simpa [A, pow_two] using he)
  have hR : Integrable (fun ω => 2 * A ω * g ω - A ω ^ 2) P :=
    ((hAg.const_mul 2).sub hAA).congr (Filter.Eventually.of_forall fun ω => by
      simp only [Pi.sub_apply]; ring)
  have hRmean : (∫ ω, 2 * A ω * g ω - A ω ^ 2 ∂P) = ψ := by
    calc _ = ∫ ω, 2 * (A ω * g ω) - A ω ^ 2 ∂P :=
        integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)
      _ = 2 * ψ - ψ := by rw [integral_sub (hAg.const_mul 2) hAA, integral_const_mul, hAgeq]
      _ = ψ := by ring
  have hRb : ∀ᵐ ω ∂P, |2 * A ω * g ω - A ω ^ 2| ≤ 3 * K ^ 2 := by
    filter_upwards [hAb] with ω ha
    have hgω := hgb ω
    calc
      _ ≤ |2 * A ω * g ω| + |A ω ^ 2| := by
        simpa only [sub_zero, zero_sub, abs_neg] using
          abs_sub_le (2 * A ω * g ω) 0 (A ω ^ 2)
      _ = 2 * |A ω| * |g ω| + |A ω| ^ 2 := by rw [abs_mul, abs_mul, abs_pow]; norm_num
      _ ≤ 2 * K * K + K ^ 2 := by gcongr
      _ = 3 * K ^ 2 := by ring
  have hφ : StronglyMeasurable[m₀] (condExpSquareGradient P m g) :=
    (((stronglyMeasurable_const.mul hA).mul hg).sub (hA.pow 2)).sub stronglyMeasurable_const
  constructor
  · apply MemLp.of_bound hφ.aestronglyMeasurable (3 * K ^ 2 + |ψ|)
    filter_upwards [hRb] with ω hr
    change |(2 * A ω * g ω - A ω ^ 2) - ψ| ≤ _
    calc
      _ ≤ |2 * A ω * g ω - A ω ^ 2| + |ψ| := by
        simpa using abs_sub_le (2 * A ω * g ω - A ω ^ 2) 0 ψ
      _ ≤ _ := add_le_add hr le_rfl
  · change (∫ ω, (2 * A ω * g ω - A ω ^ 2) - ψ ∂P) = 0
    rw [integral_sub hR (integrable_const ψ), hRmean]
    simp

/-- Complete target derivative represented by the centered gradient on every
bounded measurable mean-zero score. Statistical probability-path legality is
the separate PsiDeriv affine adapter, not an all-QMD claim. -/
theorem hasDerivAt_condExp_square_centered {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M) (hmean : ∫ ω, s ω ∂P = 0)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2 ∂(affinePath P s t))
      (∫ ω, condExpSquareGradient P m g ω * s ω ∂P) 0 := by
  let A := P[g | m]
  let ψ := ∫ ω, A ω ^ 2 ∂P
  have hA : StronglyMeasurable[m₀] A := stronglyMeasurable_condExp.mono hm
  have hAb : ∀ᵐ ω ∂P, |A ω| ≤ K := condExp_abs_le hK hgb
  have hsi : Integrable s P := integrable_of_bounded hs.stronglyMeasurable.aestronglyMeasurable
    (Filter.Eventually.of_forall hsb)
  have hgsb : ∀ ω, |g ω * s ω| ≤ K * M := by
    intro ω; rw [abs_mul]
    exact mul_le_mul (hgb ω) (hsb ω) (abs_nonneg _) hK
  have hgsi : Integrable (fun ω => g ω * s ω) P :=
    integrable_of_bounded (hg.mul hs.stronglyMeasurable).aestronglyMeasurable
      (Filter.Eventually.of_forall hgsb)
  have hAgs : Integrable (fun ω => A ω * (g ω * s ω)) P := by
    apply integrable_of_bounded (hA.mul (hg.mul hs.stronglyMeasurable)).aestronglyMeasurable
      (K := K * (K * M))
    filter_upwards [hAb] with ω ha
    change |A ω * (g ω * s ω)| ≤ K * (K * M)
    rw [abs_mul]
    exact mul_le_mul ha (hgsb ω) (abs_nonneg _) hK
  have hAAs : Integrable (fun ω => A ω ^ 2 * s ω) P := by
    apply integrable_of_bounded ((hA.pow 2).mul hs.stronglyMeasurable).aestronglyMeasurable
      (K := K ^ 2 * M)
    filter_upwards [hAb] with ω ha
    change |A ω ^ 2 * s ω| ≤ K ^ 2 * M
    rw [abs_mul, abs_pow]
    exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) ha 2) (hsb ω) (abs_nonneg _) (sq_nonneg K)
  have hraw : Integrable (fun ω => (2 * A ω * g ω - A ω ^ 2) * s ω) P :=
    ((hAgs.const_mul 2).sub hAAs).congr (Filter.Eventually.of_forall fun ω => by
      simp only [Pi.sub_apply]; ring)
  have hcenter : (∫ ω, condExpSquareGradient P m g ω * s ω ∂P) =
      ∫ ω, (2 * A ω * g ω - A ω ^ 2) * s ω ∂P := by
    calc _ = ∫ ω, (2 * A ω * g ω - A ω ^ 2) * s ω - ψ * s ω ∂P :=
        integral_congr_ae (Filter.Eventually.of_forall fun ω => by
          dsimp [condExpSquareGradient, A, ψ]; ring)
      _ = _ := by rw [integral_sub hraw (hsi.const_mul ψ), integral_const_mul, hmean]; ring
  have hd := hasDerivAt_condExp_square_affine hm P hK hM hs hsb hg hgb
  rw [condExp_square_rate_eq_integral hm P hsi hgsi hAgs hAAs] at hd
  rwa [← hcenter] at hd

#print axioms condExp_square_rate_eq_integral
#print axioms condExp_square_gradient_memLp_zero
#print axioms hasDerivAt_condExp_square_centered
#print axioms affinePath_reverse_ac
#print axioms condExp_affinePath_baseline_ae
#print axioms hasDerivAt_weightedRatioSquare
#print axioms weightedRatioSquareDeriv_bound
#print axioms hasDerivAt_integral_weighted_ratio_square
#print axioms hasDerivAt_condExp_square_affine
#print axioms hasDerivAt_condExp_square_fixed

/-! ## The residual cancellation -/

/-- `E[Y − E[Y|G] | G] = 0`. -/
theorem residual_condExp_eq_zero
    {m : MeasurableSpace Ω} (hm : m ≤ m₀) {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] {Y : Ω → ℝ} (hY : Integrable Y P) :
    P[fun ω => Y ω - (P[Y | m]) ω | m] =ᵐ[P] 0 := by
  have hsub : P[fun ω => Y ω - (P[Y | m]) ω | m]
      =ᵐ[P] P[Y | m] - P[P[Y | m] | m] :=
    condExp_sub hY integrable_condExp m
  have hidem : P[P[Y | m] | m] =ᵐ[P] P[Y | m] := condExp_condExp_of_le le_rfl hm
  filter_upwards [hsub, hidem] with ω h1 h2
  rw [h1]
  simp [Pi.sub_apply, h2]

/-- The residual is orthogonal to every `G`-measurable function.

This is the cancellation the estimand `Ψ(P) = E[(Y − m_P(Z))²]` turns on: the terms
carrying the derivative of `m_P` are integrated against the residual and
vanish. -/
theorem residual_orthogonal
    {m : MeasurableSpace Ω} (hm : m ≤ m₀) {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P]
    {Y g : Ω → ℝ} (hY : Integrable Y P) (hg : StronglyMeasurable[m] g)
    (hres : Integrable (fun ω => Y ω - (P[Y | m]) ω) P)
    (hprod : Integrable (fun ω => g ω * (Y ω - (P[Y | m]) ω)) P) :
    ∫ ω, g ω * (Y ω - (P[Y | m]) ω) ∂P = 0 := by
  have h1 : ∫ ω, (P[fun ω => g ω * (Y ω - (P[Y | m]) ω) | m]) ω ∂P
      = ∫ ω, g ω * (Y ω - (P[Y | m]) ω) ∂P := integral_condExp hm
  have h2 : P[fun ω => g ω * (Y ω - (P[Y | m]) ω) | m]
      =ᵐ[P] fun ω => g ω * (P[fun ω => Y ω - (P[Y | m]) ω | m]) ω :=
    condExp_mul_of_stronglyMeasurable_left hg hprod hres
  rw [← h1, integral_congr_ae h2]
  have h3 : (fun ω => g ω * (P[fun ω => Y ω - (P[Y | m]) ω | m]) ω)
      =ᵐ[P] fun _ => (0 : ℝ) := by
    filter_upwards [residual_condExp_eq_zero hm hY] with ω hω
    simp only [Pi.zero_apply] at hω
    simp [hω]
  rw [integral_congr_ae h3]
  simp

/-! ## A worked instance, on a genuinely intermediate σ-algebra

WHY THIS IS HERE. Everything above is stated for an ARBITRARY sub-σ-algebra `m`.
A theorem whose hypotheses nothing interesting satisfies compiles, prints clean
axioms, and says nothing (compare `PsiDeriv.forall_t_pos_forces_zero`). The
instance below shows these hypotheses are satisfiable, on
the smallest space where every ingredient is non-degenerate at once:

  * four equally likely atoms `(Z, V)`, with `Z` and `V` independent fair signs;
  * `m = σ(Z)`, STRICTLY between `⊥` and the full σ-algebra —
    `mZ_does_not_see_V` proves the strictness, so the conditioning is not a
    disguised expectation and not a disguised identity;
  * `Y = s = Z + V`: the score is bounded (`|s| ≤ 2`), mean-zero and NOT
    a.e. zero, so the path is a genuine submodel on `|t| < 1/2`;
  * `E_P[Y|Z] = Z`, `E_P[Y·s|Z] = 2`, `E_P[s|Z] = Z`, so BOTH the numerator and
    the denominator of the Bayes formula move with `t`:

        E_{P_t}[Y | Z] = (Z + 2t) / (1 + t·Z),

    and the derivative at `t = 0` is `2 − Z² = 1`. Not zero.

LIMITATION OF THIS INSTANCE.

`condExp_affinePath` delivers, FOR EACH FIXED `t`, an almost-everywhere
identity, and the exceptional set is allowed to depend on `t`. That is NOT the
same statement as "there is one common null set outside which the identity holds
for every nearby `t`", and nothing in this file upgrades it. The upgrade is not a
presentational detail: both the measure and the conditional version move with
`t`, so passing from per-`t` a.e. to a common a.e. would need an uncountable
union of null sets, which is exactly the step that is unavailable. Every
Bayes statement in this file is therefore per-`t`, and
`hasDerivAt_condExp_path_pointwise` is phrased as "for a.e. `ω`, THE CLOSED FORM
has a derivative" — a statement about `t ↦ (A ω + tB ω)/(1 + tC ω)` at a fixed
`ω`, not about differentiating `t ↦ E_{P_t}[g|G]` as a curve. Read literally,
that is all the pointwise result says. The complete scalar-integral theorem
above avoids this obstacle by transporting each fixed-t identity and integrating
it before transferring a derivative across local equality of scalar functions.
-/

namespace Example

open scoped ENNReal

/-- The four-atom sample space: `(Z, V)`, each coordinate a fair sign. -/
abbrev Atom := Bool × Bool

/-- The uniform law on the four atoms. -/
noncomputable def unif : Measure Atom := (4 : ℝ≥0∞)⁻¹ • Measure.count

instance : IsProbabilityMeasure unif := by
  constructor
  have h : Measure.count (Set.univ : Set Atom) = 4 := by
    rw [Measure.count_univ]
    simp
  rw [unif, Measure.smul_apply, smul_eq_mul, h]
  rw [ENNReal.inv_mul_cancel] <;> norm_num

theorem unif_real_singleton (x : Atom) : unif.real {x} = 1 / 4 := by
  rw [measureReal_def, unif, Measure.smul_apply, smul_eq_mul,
    Measure.count_singleton, mul_one]
  norm_num

theorem integrable_atom (f : Atom → ℝ) : Integrable f unif := Integrable.of_finite

/-- `±1` from a Boolean coordinate. -/
noncomputable def sgn (b : Bool) : ℝ := if b then 1 else -1

/-- `Z`: the coordinate the conditioning σ-algebra is generated by. -/
noncomputable def Zc (ω : Atom) : ℝ := sgn ω.1

/-- `V`: the coordinate it is NOT. -/
noncomputable def Vc (ω : Atom) : ℝ := sgn ω.2

/-- `Y = s = Z + V`. Bounded, mean-zero, and not `σ(Z)`-measurable. -/
noncomputable def Ys (ω : Atom) : ℝ := Zc ω + Vc ω

/-- `σ(Z)`. -/
@[reducible] def mZ : MeasurableSpace Atom :=
  MeasurableSpace.comap Prod.fst (inferInstance : MeasurableSpace Bool)

theorem mZ_le : mZ ≤ (inferInstance : MeasurableSpace Atom) :=
  measurable_fst.comap_le

theorem measurable_fst_mZ : Measurable[mZ] (Prod.fst : Atom → Bool) :=
  measurable_iff_comap_le.mpr le_rfl

/-- **The conditioning σ-algebra is strictly intermediate.**

`{Z = true}` is in it and `{V = true}` is not, so `mZ` is neither `⊥` nor the
full σ-algebra. Without this the instance below could be a disguised
unconditional expectation, which is the degenerate case the whole file is about
avoiding. -/
theorem mZ_does_not_see_V :
    MeasurableSet[mZ] {ω : Atom | ω.1 = true}
      ∧ ¬ MeasurableSet[mZ] {ω : Atom | ω.2 = true} := by
  constructor
  · exact ⟨{true}, trivial, by ext ⟨a, b⟩; simp⟩
  · rintro ⟨u, -, hu⟩
    have h1 : ((true, true) : Atom) ∈ Prod.fst ⁻¹' u := by rw [hu]; simp
    have h2 : ((true, false) : Atom) ∉ Prod.fst ⁻¹' u := by rw [hu]; simp
    exact h2 h1

/-- **Conditioning on `Z` averages over `V`.**

Proved once, from the defining property of the conditional expectation, and used
three times below. The `σ(Z)`-measurable sets are exactly the four cylinders
`Prod.fst ⁻¹' u`, so the set-integral obligation is a finite identity. -/
theorem condExp_fst (g : Atom → ℝ) :
    unif[g | mZ] =ᵐ[unif] fun ω => (g (ω.1, true) + g (ω.1, false)) / 2 := by
  refine (ae_eq_condExp_of_forall_setIntegral_eq mZ_le (integrable_atom g)
    (fun s _ _ => (integrable_atom _).integrableOn)
    (fun s hs _ => ?_) ?_).symm
  · obtain ⟨u, -, rfl⟩ := hs
    rw [← integral_indicator (MeasurableSet.of_discrete),
      ← integral_indicator (MeasurableSet.of_discrete),
      integral_fintype (integrable_atom _),
      integral_fintype (integrable_atom _)]
    by_cases h1 : true ∈ u <;> by_cases h2 : false ∈ u <;>
      simp [Fintype.sum_prod_type, Set.indicator_apply, unif_real_singleton,
        Set.mem_preimage, h1, h2] <;> ring
  · exact ((Measurable.of_discrete
      (f := fun b : Bool => (g (b, true) + g (b, false)) / 2)).comp
      measurable_fst_mZ).aestronglyMeasurable

theorem condExp_Ys_eq_Zc : unif[Ys | mZ] =ᵐ[unif] Zc := by
  refine (condExp_fst Ys).trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨a, b⟩ := ω
  cases a <;> norm_num [Ys, Zc, Vc, sgn]

theorem condExp_Ys_sq : unif[fun ω => Ys ω * Ys ω | mZ] =ᵐ[unif] fun _ => (2 : ℝ) := by
  refine (condExp_fst _).trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨a, b⟩ := ω
  cases a <;> norm_num [Ys, Zc, Vc, sgn]

theorem Ys_bounded : ∀ ω, |Ys ω| ≤ 2 := by
  rintro ⟨a, b⟩
  cases a <;> cases b <;> norm_num [Ys, Zc, Vc, sgn]

/-- The score is genuinely non-zero: contrast `PsiDeriv.forall_t_pos_forces_zero`. -/
theorem Ys_ne_zero : Ys (true, true) = 2 := by norm_num [Ys, Zc, Vc, sgn]

theorem Ys_mean_zero : ∫ ω, Ys ω ∂unif = 0 := by
  rw [integral_fintype (integrable_atom _)]
  norm_num [Fintype.sum_prod_type, unif_real_singleton, Ys, Zc, Vc, sgn]

theorem Zc_sq (ω : Atom) : Zc ω * Zc ω = 1 := by
  obtain ⟨a, b⟩ := ω
  cases a <;> norm_num [Zc, sgn]

/-- **The instantiated Bayes formula.** `E_{P_t}[Y | Z] = (Z + 2t)/(1 + tZ)`,
for every admissible `t` — a per-`t` statement, as the header insists. -/
theorem coin4_condExp_affinePath {t : ℝ} (ht : |t| < 1 / 2) :
    (affinePath unif Ys t)[Ys | mZ] =ᵐ[affinePath unif Ys t]
      fun ω => (Zc ω + 2 * t) / (1 + t * Zc ω) := by
  have hmain := condExp_affinePath mZ_le unif (g := Ys) (s := Ys)
    (K := 2) (M := 2) (by norm_num) (by norm_num)
    Measurable.of_discrete Ys_bounded
    (Measurable.of_discrete (f := Ys)).stronglyMeasurable Ys_bounded
    (by simpa using ht)
  refine hmain.trans ?_
  have hac := (affinePath_ac unif Ys t).ae_le
  filter_upwards [condExp_Ys_eq_Zc.filter_mono hac,
    condExp_Ys_sq.filter_mono hac] with ω e1 e2
  rw [e1, e2]
  ring

/-- **The instantiated derivative: it is `1`, and `1 ≠ 0`.**

A nonzero derivative, on a nontrivial intermediate σ-algebra, with both the
numerator and the denominator of the Bayes formula moving. That is what makes
`hasDerivAt_condExp_ratio` a statement about something. -/
theorem coin4_hasDerivAt (ω : Atom) :
    HasDerivAt (fun t : ℝ => (Zc ω + t * 2) / (1 + t * Zc ω)) 1 0 := by
  have h := hasDerivAt_condExp_ratio (Zc ω) 2 (Zc ω)
  have hz : (2 : ℝ) - Zc ω * Zc ω = 1 := by rw [Zc_sq]; norm_num
  rwa [hz] at h

#print axioms unif_real_singleton
#print axioms mZ_does_not_see_V
#print axioms condExp_fst
#print axioms condExp_Ys_eq_Zc
#print axioms condExp_Ys_sq
#print axioms Ys_mean_zero
#print axioms coin4_condExp_affinePath
#print axioms coin4_hasDerivAt

end Example

#print axioms affine_density_pos
#print axioms setIntegral_affinePath
#print axioms integral_affinePath
#print axioms isFiniteMeasure_affinePath
#print axioms condExp_denom_pos
#print axioms condExp_one_add_smul
#print axioms condExp_affinePath
#print axioms condExp_residual_score
#print axioms hasDerivAt_condExp_ratio
#print axioms hasDerivAt_condExp_path_pointwise
#print axioms residual_condExp_eq_zero
#print axioms residual_orthogonal

end AutoEIF.CondExpPath
