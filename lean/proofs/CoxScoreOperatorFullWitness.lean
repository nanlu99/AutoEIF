/-
# The Cox efficient influence function by the score operator (`θ` = log hazard ratio)

Observation `O = (Y, Δ, Z)`, `Y = min(T*, C)`, `Δ = 1{T* ≤ C}`; CLOSED risk set `1{t ≤ Y}`
(`Heaviside(Y − t, 1)`, `atRisk`). `Λ` is the baseline cumulative hazard as a measure (the
code's `dLambda`) on the observation window.

## Hypotheses -- all about the law
* `CoxScoreLawPW` (§4): `Δ ∈ {0,1}`, `|Z| ≤ K`; `Λ` finite with no atoms; the COMPENSATOR IDENTITY
  (C1) `E[Δ k(Y,Z)] = E[e^{θZ} ∫_{(−∞,Y]} k(t,Z) dΛ(t)]` for every bounded measurable `k` (PH +
  conditionally independent censoring, stated on the observable law); `Ĩ ≠ 0` (law quantity).
* `CensoringHazard` (§10, headline B only): bounded censoring-hazard density w.r.t. a finite `ν`.
* `CensoringLaw` (§11): van der Vaart's censoring mechanism -- `f_{C|Z}` a conditional
  probability density w.r.t. a common finite dominating measure `μ` (which may carry the atom at
  `τ`) and the crude censoring hazard of the observed law is its net hazard
  `dF_{C|Z}/P(C ≥ · | Z)` (C2, Tonelli form). NO boundedness of the hazard.
* `VdVModel` (§13): van der Vaart's model LITERALLY -- the law of `X` has his density
  `[e^{θz} λ(y) e^{−e^{θz}Λ(y)} (1 − F_{C|Z}(y|z))]^δ [e^{−e^{θz}Λ(y)} f_{C|Z}(y|z)]^{1−δ} p_Z(z)`
  (`vdvDens`, `coxDens`), `Δ ∈ {0,1}` and `|Z| ≤ K` ALMOST SURELY (the design:
  no null-set normalisation), `Λ` finite atomless, `Ĩ ≠ 0`. (C1), (C2), `CoxScoreLawPW` (for the
  observation with `(Δ, Z)` modified on a `P`-null set, `modD`/`modZ`: same `L²(P)` classes) and
  `CensoringLaw` are DERIVED from it (`VdVModel.compensator`, `compensatorC`, `toCoxScoreLaw`,
  `toCensoringLaw`; `VdVModel.toPW` reduces to the pointwise-normalised auxiliary `VdVModelPW`).
  Registered symbols are bound by `Registered` (§7).

## What is proved (nothing about the candidate is assumed)
* the score operator `B a = Δ a(Y) − e^{θZ} ∫_{[0,Y]} a dΛ` and its ACTUAL adjoint
  `B* g (t) = E[e^{θZ} 1{t ≤ Y} (g(t,1,Z) − g(O))]`: the pairing `⟨Ba, g⟩_P = ⟨a, B*g⟩_Λ`
  (`pairing`); `B* ℓ̇ = L₁` (`adjoint_ellDot`); `B* B = L₀ ·` (`adjoint_scoreOp`);
* the NORMAL EQUATION `B*B a* = B* ℓ̇` solved by `a* = L₁/L₀` (`normal_equation`);
* orthogonality of `ℓ̃ = ℓ̇ − B a*` to every `B b` (`effScore_orth`), to every covariate score
  (`effScore_cov`) and to every censoring score (`effScore_cens` under a bounded hazard;
  `effScore_censRef` with an unbounded one); the efficient information
  `‖ℓ̃‖² = ⟨ℓ̃, ℓ̇⟩ = ∫ (L₀L₂ − L₁²)/L₀ dΛ` (`effScore_sq`, `effScore_ellDot`);
* TANGENT MEMBERSHIP and REPRESENTATION; the StatLean adapter: `φ = Ĩ⁻¹ ℓ̃` is the EIF relative
  to the declared tangent span (`cox_score_operator_isEIF`, headline A), to the full span under a
  bounded censoring hazard (`cox_full_isEIF`, headline B), and to the FULL tangent span of van der
  Vaart's model with no bounded hazard (`cox_full_isEIF_ref`; `VdVModel.cox_vdv_isEIF`); the
  printed candidate is bound a.s. (`printed_isEIF`, `printed_isEIF_ref`, `printed_isEIF_vdv`);
* the integrability of the censoring cumulative hazard is DERIVED: `E[Γ_Z(Y)] ≤ 1`,
  `E[Γ_Z(Y)²] ≤ 2` (`lintegral_cumHaz_le_one`, `lintegral_cumHaz_sq_le_two`);
* THE TANGENT CONNECTION (`VdVModel.tangent_connection`): every generator of the full span -- the
  θ-score, `B a`, `b(Z) − E b(Z)`, `M^C_c` -- is the derivative at `t = 0` of the log of van der
  Vaart's density along a submodel of his model through `P` (`score_theta`, `score_baseline`,
  `score_cov`, `score_cens`; `VdVPath`, `IsModelScore`);
* audit facts (`orth_iff`, `projection_unique`, `projection_sq`, `riskMomOpen_ae_eq`,
  `event_open_ae_eq`, `censRef_not_mem_tangent`) and the reconciliation with the Cox score-root route (`c01_root`,
  `c01_information_eq`, `c01_candidate_ae_eq`: the score-root `ρ/I_β` IS this `φ` a.s.;
  `cox_hazard_ratio_isEIF`).

## Scope (`docs/trust-model.md`)
The derivative of `ψ = θ` along the submodels is the θ-coordinate, specified on the generators
(`dψ ℓ̇ = 1`, `dψ = 0` on nuisance scores; existence and uniqueness proved). Under `VdVModel` the
generators are PROVED to be the scores of the model's submodels (pointwise derivative of the
log-density at the observation, `P`-a.s.); under `CoxScoreLawPW` alone they are declared.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Function.SpecialFunctions.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import StatLean.AsymptoticStatistics.DQM.QMDPathOfDominatedDerivative
import StatLean.AsymptoticStatistics.Efficiency.TangentSpaceClosure

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.CoxScoreOperator

noncomputable section

/-! ## §1 Bounded measurable functions -/

/-- Bounded and measurable. -/
def IsBM {α : Type*} [MeasurableSpace α] (f : α → ℝ) : Prop :=
  Measurable f ∧ ∃ C : ℝ, ∀ x, |f x| ≤ C

namespace IsBM

variable {α : Type*} [MeasurableSpace α] {f g : α → ℝ}

theorem const (c : ℝ) : IsBM (fun _ : α => c) := ⟨measurable_const, |c|, fun _ => le_rfl⟩

theorem add (hf : IsBM f) (hg : IsBM g) : IsBM (fun x => f x + g x) := by
  obtain ⟨hfm, Cf, hCf⟩ := hf
  obtain ⟨hgm, Cg, hCg⟩ := hg
  exact ⟨hfm.add hgm, Cf + Cg, fun x => (abs_add_le _ _).trans (add_le_add (hCf x) (hCg x))⟩

theorem sub (hf : IsBM f) (hg : IsBM g) : IsBM (fun x => f x - g x) := by
  obtain ⟨hfm, Cf, hCf⟩ := hf
  obtain ⟨hgm, Cg, hCg⟩ := hg
  exact ⟨hfm.sub hgm, Cf + Cg, fun x => (abs_sub _ _).trans (add_le_add (hCf x) (hCg x))⟩

theorem mul (hf : IsBM f) (hg : IsBM g) : IsBM (fun x => f x * g x) := by
  obtain ⟨hfm, Cf, hCf⟩ := hf
  obtain ⟨hgm, Cg, hCg⟩ := hg
  refine ⟨hfm.mul hgm, Cf * Cg, fun x => ?_⟩
  rw [abs_mul]
  exact mul_le_mul (hCf x) (hCg x) (abs_nonneg _) ((abs_nonneg _).trans (hCf x))

theorem comp {β : Type*} [MeasurableSpace β] (hf : IsBM f) {φ : β → α} (hφ : Measurable φ) :
    IsBM (fun x => f (φ x)) := by
  obtain ⟨hfm, C, hC⟩ := hf
  exact ⟨hfm.comp hφ, C, fun x => hC (φ x)⟩

theorem integrable {μ : Measure α} [IsFiniteMeasure μ] (hf : IsBM f) : Integrable f μ := by
  obtain ⟨hfm, C, hC⟩ := hf
  exact Integrable.of_bound hfm.aestronglyMeasurable C
    (Filter.Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hC x)

theorem memLp {μ : Measure α} [IsFiniteMeasure μ] (hf : IsBM f) : MemLp f 2 μ := by
  obtain ⟨hfm, C, hC⟩ := hf
  exact MemLp.of_bound hfm.aestronglyMeasurable C
    (Filter.Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hC x)

end IsBM

theorem isBM_div_const {α : Type*} [MeasurableSpace α] {f : α → ℝ} (hf : IsBM f) (c : ℝ) :
    IsBM (fun x => f x / c) := by
  obtain ⟨hfm, C, hC⟩ := hf
  exact ⟨hfm.div_const c, C / |c|, fun x => by
    rw [abs_div]; exact div_le_div_of_nonneg_right (hC x) (abs_nonneg c)⟩

/-- The `L²₀(P)` inner product of two candidates is the integral of the product of their raw
representatives (verbatim from `AutoEIF.Projection.inner_candidate`). -/
theorem inner_candidate {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    (φ ψ : CandidateIF P) :
    ⟪φ.toL2ZeroMean, ψ.toL2ZeroMean⟫_ℝ = ∫ ω, φ.raw ω * ψ.raw ω ∂P := by
  have hcast : ⟪φ.toL2ZeroMean, ψ.toL2ZeroMean⟫_ℝ
      = ⟪((φ.toL2ZeroMean : Lp ℝ 2 P)), ((ψ.toL2ZeroMean : Lp ℝ 2 P))⟫_ℝ := rfl
  rw [hcast, MeasureTheory.L2.inner_def]
  apply integral_congr_ae
  filter_upwards [φ.coeFn_toL2ZeroMean, ψ.coeFn_toL2ZeroMean] with ω e1 e2
  have hcomm : ⟪((φ.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) ω,
        ((ψ.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) ω⟫_ℝ
      = ((ψ.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) ω
        * ((φ.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) ω := rfl
  rw [hcomm, e1, e2]
  ring

/-! ## §2 The time axis: the closed at-risk indicator and cumulative integrals -/

/-- The CLOSED at-risk indicator `1{t ≤ y}` (SymPy `Heaviside(y − t, 1)`): a subject
observed until `y` is at risk at `t` iff `y ≥ t`. -/
def atRisk (t y : ℝ) : ℝ := if t ≤ y then 1 else 0

theorem atRisk_nonneg (t y : ℝ) : 0 ≤ atRisk t y := by
  unfold atRisk; split_ifs <;> norm_num

theorem atRisk_le_one (t y : ℝ) : atRisk t y ≤ 1 := by
  unfold atRisk; split_ifs <;> norm_num

theorem abs_atRisk_le (t y : ℝ) : |atRisk t y| ≤ 1 := by
  rw [abs_of_nonneg (atRisk_nonneg t y)]; exact atRisk_le_one t y

theorem atRisk_of_le {t y : ℝ} (h : t ≤ y) : atRisk t y = 1 := if_pos h

theorem atRisk_of_lt {t y : ℝ} (h : y < t) : atRisk t y = 0 := if_neg (not_le.mpr h)

theorem measurable_atRisk : Measurable (fun p : ℝ × ℝ => atRisk p.1 p.2) := by
  unfold atRisk
  exact Measurable.ite (measurableSet_le measurable_fst measurable_snd)
    measurable_const measurable_const

theorem isBM_atRisk {α : Type*} [MeasurableSpace α] {f g : α → ℝ} (hf : Measurable f)
    (hg : Measurable g) : IsBM (fun x => atRisk (f x) (g x)) :=
  ⟨measurable_atRisk.comp (hf.prodMk hg), 1, fun _ => abs_atRisk_le _ _⟩

/-- `cum Λ a y = ∫_{(−∞, y]} a dΛ` (with `Λ` living on `[0, ∞)` this is `∫_{[0,y]} a dΛ`). -/
def cum (Λ : Measure ℝ) (a : ℝ → ℝ) (y : ℝ) : ℝ := ∫ t, atRisk t y * a t ∂Λ

theorem abs_cum_le (Λ : Measure ℝ) [IsFiniteMeasure Λ] {a : ℝ → ℝ} {C : ℝ}
    (ha : ∀ t, |a t| ≤ C) (y : ℝ) : |cum Λ a y| ≤ C * Λ.real Set.univ := by
  have hb : ∀ᵐ t ∂Λ, ‖atRisk t y * a t‖ ≤ C := Filter.Eventually.of_forall fun t => by
    rw [Real.norm_eq_abs, abs_mul]
    calc |atRisk t y| * |a t| ≤ 1 * C :=
          mul_le_mul (abs_atRisk_le t y) (ha t) (abs_nonneg _) zero_le_one
      _ = C := one_mul C
  have := norm_integral_le_of_norm_le_const hb
  rwa [Real.norm_eq_abs] at this

theorem measurable_cum (Λ : Measure ℝ) [SFinite Λ] {k : ℝ → ℝ → ℝ}
    (hk : Measurable (Function.uncurry k)) :
    Measurable (fun p : ℝ × ℝ => cum Λ (fun s => k s p.2) p.1) := by
  have hm : Measurable (Function.uncurry fun (p : ℝ × ℝ) (s : ℝ) => atRisk s p.1 * k s p.2) := by
    have h1 : Measurable fun q : (ℝ × ℝ) × ℝ => atRisk q.2 q.1.1 :=
      measurable_atRisk.comp (measurable_snd.prodMk (measurable_fst.comp measurable_fst))
    have h2 : Measurable fun q : (ℝ × ℝ) × ℝ => k q.2 q.1.2 :=
      hk.comp (measurable_snd.prodMk (measurable_snd.comp measurable_fst))
    exact h1.mul h2
  exact (hm.stronglyMeasurable.integral_prod_right (ν := Λ)).measurable

theorem integrable_atRisk_mul (Λ : Measure ℝ) [IsFiniteMeasure Λ] {a : ℝ → ℝ} (ha : IsBM a)
    (y : ℝ) : Integrable (fun t => atRisk t y * a t) Λ :=
  ((isBM_atRisk measurable_id' measurable_const).mul ha).integrable

/-- **The tail identity** (this is where `Λ` having no atoms enters):
`∫ 1{s ≤ y} 1{t ≤ s} a(s) dΛ(s) = 1{t ≤ y} (∫_{(−∞,y]} a dΛ − ∫_{(−∞,t]} a dΛ)`. -/
theorem tail_eq (Λ : Measure ℝ) [IsFiniteMeasure Λ] (hΛ : ∀ t, Λ {t} = 0) {a : ℝ → ℝ}
    (ha : IsBM a) (t y : ℝ) :
    ∫ s, atRisk s y * atRisk t s * a s ∂Λ = atRisk t y * (cum Λ a y - cum Λ a t) := by
  have hne : ∀ᵐ s ∂Λ, s ≠ t := by
    rw [ae_iff]
    have : {s : ℝ | ¬s ≠ t} = {t} := by ext s; simp
    rw [this]; exact hΛ t
  by_cases hty : t ≤ y
  · rw [atRisk_of_le hty, one_mul, cum, cum,
      ← integral_sub (integrable_atRisk_mul Λ ha y) (integrable_atRisk_mul Λ ha t)]
    refine integral_congr_ae ?_
    filter_upwards [hne] with s hs
    rcases lt_trichotomy s t with hlt | heq | hgt
    · rw [atRisk_of_lt hlt, atRisk_of_le hlt.le, atRisk_of_le (hlt.le.trans hty)]; ring
    · exact absurd heq hs
    · rw [atRisk_of_le hgt.le, atRisk_of_lt hgt]; ring
  · rw [atRisk_of_lt (not_le.mp hty), zero_mul]
    refine integral_eq_zero_of_ae (Filter.Eventually.of_forall fun s => ?_)
    show atRisk s y * atRisk t s * a s = 0
    by_cases hsy : s ≤ y
    · rw [atRisk_of_lt (lt_of_le_of_lt hsy (not_le.mp hty))]; ring
    · rw [atRisk_of_lt (not_le.mp hsy)]; ring

/-- Constants come out of `cum`. -/
theorem cum_const_mul (Λ : Measure ℝ) (c : ℝ) (a : ℝ → ℝ) (y : ℝ) :
    cum Λ (fun t => c * a t) y = c * cum Λ a y := by
  unfold cum
  rw [← integral_const_mul]
  congr 1; funext t; ring

theorem cum_const (Λ : Measure ℝ) (c y : ℝ) :
    cum Λ (fun _ => c) y = c * cum Λ (fun _ => 1) y := by
  unfold cum
  rw [← integral_const_mul]
  congr 1; funext t; ring

theorem cum_sub (Λ : Measure ℝ) [IsFiniteMeasure Λ] {a b : ℝ → ℝ} (ha : IsBM a) (hb : IsBM b)
    (y : ℝ) : cum Λ (fun t => a t - b t) y = cum Λ a y - cum Λ b y := by
  unfold cum
  rw [← integral_sub (integrable_atRisk_mul Λ ha y) (integrable_atRisk_mul Λ hb y)]
  congr 1; funext t; ring

theorem isBM_integral_right {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    (μ : Measure β) [IsFiniteMeasure μ] {F : α × β → ℝ} (hF : IsBM F) :
    IsBM (fun a => ∫ b, F (a, b) ∂μ) := by
  obtain ⟨hFm, C, hC⟩ := hF
  refine ⟨(hFm.stronglyMeasurable.integral_prod_right' (ν := μ)).measurable, C * μ.real Set.univ,
    fun a => ?_⟩
  have hb : ∀ᵐ b ∂μ, ‖F (a, b)‖ ≤ C :=
    Filter.Eventually.of_forall fun b => by rw [Real.norm_eq_abs]; exact hC (a, b)
  have := norm_integral_le_of_norm_le_const hb
  rwa [Real.norm_eq_abs] at this

/-- **Product decomposition** (Fubini on the square; only `μ` needs to be atomless):
`(∫_{(−∞,y]} f dμ)(∫_{(−∞,y]} g dν) = ∫_{(−∞,y]} f(t) (∫_{(−∞,t]} g dν) dμ(t)
  + ∫_{(−∞,y]} g(v) (∫_{(−∞,v]} f dμ) dν(v)`. -/
theorem cum_mul_cum (μ ν : Measure ℝ) [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    (hμ : ∀ t, μ {t} = 0) {f g : ℝ → ℝ} (hf : IsBM f) (hg : IsBM g) (y : ℝ) :
    cum μ f y * cum ν g y
      = cum μ (fun t => f t * cum ν g t) y + cum ν (fun v => g v * cum μ f v) y := by
  have hA : IsBM (fun q : ℝ × ℝ => atRisk q.2 y * f q.2 * (atRisk q.1 y * g q.1)) :=
    ((isBM_atRisk measurable_snd measurable_const).mul (hf.comp measurable_snd)).mul
      ((isBM_atRisk measurable_fst measurable_const).mul (hg.comp measurable_fst))
  have hB : IsBM (fun q : ℝ × ℝ => atRisk q.1 y * (f q.1 * (atRisk q.2 q.1 * g q.2))) :=
    (isBM_atRisk measurable_fst measurable_const).mul
      ((hf.comp measurable_fst).mul ((isBM_atRisk measurable_snd measurable_fst).mul
        (hg.comp measurable_snd)))
  have hC : IsBM (fun q : ℝ × ℝ => atRisk q.1 y * (g q.1 * (atRisk q.2 q.1 * f q.2))) :=
    (isBM_atRisk measurable_fst measurable_const).mul
      ((hg.comp measurable_fst).mul ((isBM_atRisk measurable_snd measurable_fst).mul
        (hf.comp measurable_snd)))
  -- the swapped form of `hB` (outer `v`, inner `t`)
  have hBs : IsBM (fun q : ℝ × ℝ => atRisk q.2 y * (f q.2 * (atRisk q.1 q.2 * g q.1))) :=
    hB.comp measurable_swap
  have eL : cum μ f y * cum ν g y
      = ∫ v, ∫ t, atRisk t y * f t * (atRisk v y * g v) ∂μ ∂ν := by
    unfold cum
    rw [← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun v => ?_)
    show (∫ t, atRisk t y * f t ∂μ) * (atRisk v y * g v)
      = ∫ t, atRisk t y * f t * (atRisk v y * g v) ∂μ
    rw [integral_mul_const]
  have e1 : cum μ (fun t => f t * cum ν g t) y
      = ∫ v, ∫ t, atRisk t y * (f t * (atRisk v t * g v)) ∂μ ∂ν := by
    unfold cum
    have hint : Integrable (Function.uncurry fun (t : ℝ) (v : ℝ) =>
        atRisk t y * (f t * (atRisk v t * g v))) (μ.prod ν) := hB.integrable
    rw [← integral_integral_swap hint]
    refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
    show atRisk t y * (f t * ∫ v, atRisk v t * g v ∂ν)
      = ∫ v, atRisk t y * (f t * (atRisk v t * g v)) ∂ν
    rw [← integral_const_mul, ← integral_const_mul]
  have e2 : cum ν (fun v => g v * cum μ f v) y
      = ∫ v, ∫ t, atRisk v y * (g v * (atRisk t v * f t)) ∂μ ∂ν := by
    unfold cum
    refine integral_congr_ae (Filter.Eventually.of_forall fun v => ?_)
    show atRisk v y * (g v * ∫ t, atRisk t v * f t ∂μ)
      = ∫ t, atRisk v y * (g v * (atRisk t v * f t)) ∂μ
    rw [← integral_const_mul, ← integral_const_mul]
  have hI1 : IsBM (fun v => ∫ t, atRisk t y * (f t * (atRisk v t * g v)) ∂μ) :=
    isBM_integral_right μ hBs
  have hI2 : IsBM (fun v => ∫ t, atRisk v y * (g v * (atRisk t v * f t)) ∂μ) :=
    isBM_integral_right μ (hC.comp measurable_id)
  rw [eL, e1, e2, ← integral_add hI1.integrable hI2.integrable]
  refine integral_congr_ae (Filter.Eventually.of_forall fun v => ?_)
  show ∫ t, atRisk t y * f t * (atRisk v y * g v) ∂μ
    = ∫ t, atRisk t y * (f t * (atRisk v t * g v)) ∂μ
      + ∫ t, atRisk v y * (g v * (atRisk t v * f t)) ∂μ
  have i1 : Integrable (fun t => atRisk t y * (f t * (atRisk v t * g v))) μ :=
    ((isBM_atRisk measurable_id' measurable_const).mul (hf.mul
      ((isBM_atRisk measurable_const measurable_id').mul (IsBM.const (g v))))).integrable
  have i2 : Integrable (fun t => atRisk v y * (g v * (atRisk t v * f t))) μ :=
    ((IsBM.const (atRisk v y)).mul ((IsBM.const (g v)).mul
      ((isBM_atRisk measurable_id' measurable_const).mul hf))).integrable
  rw [← integral_add i1 i2]
  refine integral_congr_ae ?_
  have hne : ∀ᵐ t ∂μ, t ≠ v := by
    rw [ae_iff]
    have : {t : ℝ | ¬t ≠ v} = {v} := by ext t; simp
    rw [this]; exact hμ v
  filter_upwards [hne] with t ht
  show atRisk t y * f t * (atRisk v y * g v)
    = atRisk t y * (f t * (atRisk v t * g v)) + atRisk v y * (g v * (atRisk t v * f t))
  rcases lt_or_gt_of_ne ht with htv | hvt
  · rw [atRisk_of_lt htv, atRisk_of_le htv.le]
    by_cases hvy : v ≤ y
    · rw [atRisk_of_le hvy, atRisk_of_le (htv.le.trans hvy)]; ring
    · rw [atRisk_of_lt (not_le.mp hvy)]; ring
  · rw [atRisk_of_le hvt.le, atRisk_of_lt hvt]
    by_cases hty : t ≤ y
    · rw [atRisk_of_le hty, atRisk_of_le (hvt.le.trans hty)]; ring
    · rw [atRisk_of_lt (not_le.mp hty)]; ring

/-- The renderer's `Heaviside(y − t, 1)` IS the closed at-risk indicator. -/
theorem atRisk_eq_step (t y : ℝ) : atRisk t y = if (0 : ℝ) ≤ y - t then 1 else 0 := by
  unfold atRisk; simp only [sub_nonneg]

/-- `1 ≤ e^{|θ|K} e^{θ z}` on the covariate range. -/
theorem one_le_exp_mul_exp (θ : ℝ) {z K : ℝ} (hz : |z| ≤ K) :
    1 ≤ Real.exp (|θ| * K) * Real.exp (θ * z) := by
  rw [← Real.exp_add]
  apply Real.one_le_exp
  have h1 : -(|θ| * |z|) ≤ θ * z := by
    have := neg_abs_le (θ * z); rwa [abs_mul] at this
  have h2 : |θ| * |z| ≤ |θ| * K := mul_le_mul_of_nonneg_left hz (abs_nonneg θ)
  linarith

/-! ## §3 Directions and the objects of the score-operator calculus -/

/-- Directions of the baseline-hazard submodels `dΛ_τ = (1 + τ a) dΛ`: bounded measurable `a`. -/
def TimeDir (a : ℝ → ℝ) : Prop := Measurable a ∧ ∃ C : ℝ, ∀ t, |a t| ≤ C

/-- Jointly measurable `k(t, z)`, bounded on the covariate range `|z| ≤ K`. -/
def MartDir (K : ℝ) (k : ℝ → ℝ → ℝ) : Prop :=
  Measurable (Function.uncurry k) ∧ ∃ C : ℝ, ∀ t z, |z| ≤ K → |k t z| ≤ C

/-- Measurable functions `g(y, d, z)` of the observation, bounded for `|d| ≤ 1`, `|z| ≤ K`. -/
def ObsDir (K : ℝ) (g : ℝ → ℝ → ℝ → ℝ) : Prop :=
  Measurable (fun p : ℝ × ℝ × ℝ => g p.1 p.2.1 p.2.2) ∧
    ∃ C : ℝ, ∀ y d z, |d| ≤ 1 → |z| ≤ K → |g y d z| ≤ C

theorem TimeDir.isBM {a : ℝ → ℝ} (ha : TimeDir a) : IsBM a := ha

theorem TimeDir.mart {K : ℝ} {a : ℝ → ℝ} (ha : TimeDir a) : MartDir K (fun s _ => a s) := by
  obtain ⟨ham, C, hC⟩ := ha
  exact ⟨ham.comp measurable_fst, C, fun t _ _ => hC t⟩

theorem mart_id (K : ℝ) : MartDir K (fun _ z => z) := ⟨measurable_snd, K, fun _ _ hz => hz⟩

theorem mart_one (K : ℝ) : MartDir K (fun _ _ => (1 : ℝ)) :=
  ⟨measurable_const, 1, fun _ _ _ => by norm_num⟩

theorem exp_le_of_abs_le (θ : ℝ) {z K : ℝ} (hz : |z| ≤ K) :
    Real.exp (θ * z) ≤ Real.exp (|θ| * K) := by
  apply Real.exp_le_exp.mpr
  calc θ * z ≤ |θ * z| := le_abs_self _
    _ = |θ| * |z| := abs_mul _ _
    _ ≤ |θ| * K := mul_le_mul_of_nonneg_left hz (abs_nonneg θ)

theorem MartDir.mul {K : ℝ} {k j : ℝ → ℝ → ℝ} (hk : MartDir K k) (hj : MartDir K j) :
    MartDir K (fun t z => k t z * j t z) := by
  obtain ⟨hkm, Ck, hCk⟩ := hk
  obtain ⟨hjm, Cj, hCj⟩ := hj
  refine ⟨hkm.mul hjm, Ck * Cj, fun t z hz => ?_⟩
  rw [abs_mul]
  exact mul_le_mul (hCk t z hz) (hCj t z hz) (abs_nonneg _) ((abs_nonneg _).trans (hCk t z hz))

theorem MartDir.sub {K : ℝ} {k j : ℝ → ℝ → ℝ} (hk : MartDir K k) (hj : MartDir K j) :
    MartDir K (fun t z => k t z - j t z) := by
  obtain ⟨hkm, Ck, hCk⟩ := hk
  obtain ⟨hjm, Cj, hCj⟩ := hj
  exact ⟨hkm.sub hjm, Ck + Cj, fun t z hz =>
    (abs_sub _ _).trans (add_le_add (hCk t z hz) (hCj t z hz))⟩

theorem mart_exp (θ K : ℝ) : MartDir K (fun _ z => Real.exp (θ * z)) :=
  ⟨(measurable_const.mul measurable_snd).exp, Real.exp (|θ| * K), fun _ z hz => by
    rw [abs_of_pos (Real.exp_pos _)]; exact exp_le_of_abs_le θ hz⟩

/-- Freeze the time argument of a direction at `t`. -/
theorem MartDir.at {K : ℝ} {j : ℝ → ℝ → ℝ} (hj : MartDir K j) (t : ℝ) :
    MartDir K (fun _ z => j t z) := by
  obtain ⟨hjm, Cj, hCj⟩ := hj
  exact ⟨hjm.comp (measurable_const.prodMk measurable_snd), Cj, fun _ z hz => hCj t z hz⟩

theorem mart_atRisk_left (K t : ℝ) : MartDir K (fun s _ => atRisk t s) :=
  ⟨measurable_atRisk.comp (measurable_const.prodMk measurable_fst), 1,
    fun _ _ _ => abs_atRisk_le _ _⟩

section Objects

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A martingale-integral function of the observation `(y, d, z)`:
`M_k(y, d, z) = d k(y, z) − e^{θ z} ∫_{(−∞, y]} k(s, z) dΛ(s)`. -/
def martFun (Λ : Measure ℝ) (θ : ℝ) (k : ℝ → ℝ → ℝ) (y d z : ℝ) : ℝ :=
  d * k y z - Real.exp (θ * z) * cum Λ (fun s => k s z) y

/-- **The adjoint of the score operator**, as computed from the pairing (`pairing`):
`B* g (t) = E[e^{θZ} 1{t ≤ Y} (g(t, 1, Z) − g(Y, Δ, Z))]`. -/
def adjointOp (P : Measure Ω) (θ : ℝ) (Y D Z : Ω → ℝ) (g : ℝ → ℝ → ℝ → ℝ) (t : ℝ) : ℝ :=
  ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * (g t 1 (Z ω) - g (Y ω) (D ω) (Z ω)) ∂P

/-- The risk-set moments `L_k(s) = E[1{s ≤ Y} Z^k e^{θ Z}]`. -/
def riskMom (P : Measure Ω) (θ : ℝ) (Y Z : Ω → ℝ) (k : ℕ) (s : ℝ) : ℝ :=
  ∫ ω, atRisk s (Y ω) * Z ω ^ k * Real.exp (θ * Z ω) ∂P

/-- The solution of the normal equation, `a* = L₁/L₀` (Lean's `x/0 = 0`). -/
def aStar (P : Measure Ω) (θ : ℝ) (Y Z : Ω → ℝ) (s : ℝ) : ℝ :=
  riskMom P θ Y Z 1 s / riskMom P θ Y Z 0 s

/-- **The score operator** `B a = Δ a(Y) − e^{θZ} ∫_{[0,Y]} a dΛ`. -/
def scoreOp (Λ : Measure ℝ) (θ : ℝ) (Y D Z : Ω → ℝ) (a : ℝ → ℝ) (ω : Ω) : ℝ :=
  martFun Λ θ (fun s _ => a s) (Y ω) (D ω) (Z ω)

/-- **The ordinary θ-score** `ℓ̇ = Δ Z − Z e^{θZ} Λ(Y)` (`ellDot_eq`). -/
def ellDot (Λ : Measure ℝ) (θ : ℝ) (Y D Z : Ω → ℝ) (ω : Ω) : ℝ :=
  martFun Λ θ (fun _ z => z) (Y ω) (D ω) (Z ω)

/-- **The efficient score** `ℓ̃ = ℓ̇ − B a*`. -/
def effScore (P : Measure Ω) (Λ : Measure ℝ) (θ : ℝ) (Y D Z : Ω → ℝ) (ω : Ω) : ℝ :=
  ellDot Λ θ Y D Z ω - scoreOp Λ θ Y D Z (aStar P θ Y Z) ω

/-- **The efficient information** in the printed form `∫ (L₀ L₂ − L₁²)/L₀ dΛ`. -/
def effInfo (P : Measure Ω) (Λ : Measure ℝ) (θ : ℝ) (Y Z : Ω → ℝ) : ℝ :=
  ∫ s, (riskMom P θ Y Z 0 s * riskMom P θ Y Z 2 s - riskMom P θ Y Z 1 s ^ 2)
    / riskMom P θ Y Z 0 s ∂Λ

/-- The candidate `φ = Ĩ⁻¹ ℓ̃`. -/
def eifRaw (P : Measure Ω) (Λ : Measure ℝ) (θ : ℝ) (Y D Z : Ω → ℝ) (ω : Ω) : ℝ :=
  effScore P Λ θ Y D Z ω / effInfo P Λ θ Y Z

/-- A censoring martingale integral: `M^C_c(y, d, z) = (1 − d) c(y, z) − ∫_{(−∞,y]} c(v,z) γ(v,z) dν(v)`
(crude censoring hazard `γ(·, z) dν`). -/
def censFun (ν : Measure ℝ) (γ : ℝ → ℝ → ℝ) (c : ℝ → ℝ → ℝ) (y d z : ℝ) : ℝ :=
  (1 - d) * c y z - cum ν (fun v => c v z * γ v z) y

end Objects

section C01Objects

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The step of the Cox score-root route (`step`, verbatim): `Heaviside(u, 1) = 1{u ≥ 0}`. -/
def c01step (u : ℝ) : ℝ := if (0 : ℝ) ≤ u then 1 else 0

/-- The risk-set moments `S_k(t; w) = E[X^k w^X 1{T ≥ t}]` of the Cox score-root route (`riskMoment`, verbatim). -/
def c01riskMoment (P : Measure Ω) (T X : Ω → ℝ) (k : ℕ) (w t : ℝ) : ℝ :=
  ∫ ω, X ω ^ k * w ^ X ω * c01step (T ω - t) ∂P

/-- The estimand score functional of the Cox score-root route (`scoreFun`, verbatim). -/
def c01scoreFun (P : Measure Ω) (T Delta X : Ω → ℝ) (w : ℝ) : ℝ :=
  ∫ ω, Delta ω * (X ω - c01riskMoment P T X 1 w (T ω) / c01riskMoment P T X 0 w (T ω)) ∂P

/-- The information `I_β = E[Δ (S₂/S₀ − (S₁/S₀)²)(T)]` of the Cox score-root route (`information`, verbatim). -/
def c01information (P : Measure Ω) (T Delta : Ω → ℝ) (S0 S1 S2 : ℝ → ℝ) : ℝ :=
  ∫ ω, Delta ω * (S2 (T ω) / S0 (T ω) - (S1 (T ω) / S0 (T ω)) ^ 2) ∂P

/-- The compensator symbol of the Cox score-root route, exactly the right-hand side of its `κ_def` (verbatim). -/
def c01kappa (P : Measure Ω) (T Delta : Ω → ℝ) (S0 S1 : ℝ → ℝ) (w0 t x : ℝ) : ℝ :=
  ∫ ω, (-(Delta ω * x * w0 ^ x * c01step (t - T ω) / S0 (T ω))
      + Delta ω * w0 ^ x * S1 (T ω) * c01step (t - T ω) / S0 (T ω) ^ 2) ∂P

/-- The `ρ = U + κ(T, X)` of the Cox score-root route (`rho`, verbatim). -/
def c01rho (S0 S1 : ℝ → ℝ) (κ : ℝ → ℝ → ℝ) (T Delta X : Ω → ℝ) (ω : Ω) : ℝ :=
  Delta ω * (X ω - S1 (T ω) / S0 (T ω)) + κ (T ω) (X ω)

/-- The OPEN risk-set moments `E[1{Y > s} Z^k e^{θZ}]` (`Heaviside(Y − s, 0)`): the
wrong-boundary mutant. -/
def riskMomOpen (P : Measure Ω) (θ : ℝ) (Y Z : Ω → ℝ) (k : ℕ) (s : ℝ) : ℝ :=
  ∫ ω, (if s < Y ω then (1 : ℝ) else 0) * Z ω ^ k * Real.exp (θ * Z ω) ∂P

end C01Objects

/-! ## §4 The hypotheses: the law of the observation under the Cox model -/

/-- **The law.** `O = (Y, Δ, Z)`; `Δ ∈ {0,1}` and `|Z| ≤ K` ALMOST SURELY ;
`Λ` (the baseline cumulative hazard measure on the observation window) is finite and has no
atoms; the **compensator identity** -- for every bounded measurable `k(t, z)`,
`E[Δ k(Y, Z)] = E[e^{θZ} ∫_{(−∞,Y]} k(t, Z) dΛ(t)]` -- which says that the crude hazard of
the observed events given `Z` is `e^{θZ} dΛ` (proportional hazards + conditionally
independent censoring, stated on the observable law); and the efficient information
(a law quantity) is nonzero. Nothing here is about a candidate. The proofs work with the
pointwise-normalised form `CoxScoreLawPW` below, to which this law reduces for the
`P`-a.e.-equal observation `(Y, modD D Z K, modZ D Z K)` (`CoxScoreLaw.toPW`, section `ObsAS`):
no integral against `P` and no `L²(P)` class changes. -/
structure CoxScoreLaw {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (Y D Z : Ω → ℝ)
    (θ K : ℝ) (Λ : Measure ℝ) : Prop where
  Y_meas : Measurable Y
  D_meas : Measurable D
  Z_meas : Measurable Z
  D_bin : ∀ᵐ ω ∂P, D ω = 0 ∨ D ω = 1
  Z_bdd : ∀ᵐ ω ∂P, |Z ω| ≤ K
  Λ_finite : IsFiniteMeasure Λ
  Λ_noAtoms : ∀ t, Λ {t} = 0
  compensator : ∀ k : ℝ → ℝ → ℝ, MartDir K k →
    ∫ ω, D ω * k (Y ω) (Z ω) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω) ∂P
  info_ne : effInfo P Λ θ Y Z ≠ 0

/-- **The pointwise-normalised form of `CoxScoreLaw`**: the same hypotheses with `Δ ∈ {0,1}` and
`|Z| ≤ K` at EVERY `ω`. An auxiliary of the proofs (the `L²` layer below is built on it), as
`VdVModelPW` is for `VdVModel`: `CoxScoreLaw` reduces to it for the `P`-a.e.-equal modified
observation (`CoxScoreLaw.toPW`), and it implies `CoxScoreLaw` (`CoxScoreLawPW.toAS`). -/
structure CoxScoreLawPW {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (Y D Z : Ω → ℝ)
    (θ K : ℝ) (Λ : Measure ℝ) : Prop where
  Y_meas : Measurable Y
  D_meas : Measurable D
  Z_meas : Measurable Z
  D_bin : ∀ ω, D ω = 0 ∨ D ω = 1
  Z_bdd : ∀ ω, |Z ω| ≤ K
  Λ_finite : IsFiniteMeasure Λ
  Λ_noAtoms : ∀ t, Λ {t} = 0
  compensator : ∀ k : ℝ → ℝ → ℝ, MartDir K k →
    ∫ ω, D ω * k (Y ω) (Z ω) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω) ∂P
  info_ne : effInfo P Λ θ Y Z ≠ 0

/-- **The censoring mechanism** (only for the censoring tangent piece, §10): the crude censoring
hazard of the observed law given `Z` is `γ(·, Z) dν` -- the censoring compensator identity, for
every bounded measurable `c(v, z)`: `E[(1 − Δ) c(Y, Z)] = E[∫_{(−∞,Y]} c(v,Z) γ(v,Z) dν(v)]`
(`ν` finite, `γ` bounded on the covariate range). -/
structure CensoringHazard {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (Y D Z : Ω → ℝ)
    (K : ℝ) (ν : Measure ℝ) (γ : ℝ → ℝ → ℝ) : Prop where
  ν_finite : IsFiniteMeasure ν
  γ_dir : MartDir K γ
  compensatorC : ∀ c : ℝ → ℝ → ℝ, MartDir K c →
    ∫ ω, (1 - D ω) * c (Y ω) (Z ω) ∂P
      = ∫ ω, cum ν (fun v => c v (Z ω) * γ v (Z ω)) (Y ω) ∂P

section Law

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K : ℝ}
  {Λ : Measure ℝ}

namespace CoxScoreLawPW

theorem abs_D_le (h : CoxScoreLawPW P Y D Z θ K Λ) (ω : Ω) : |D ω| ≤ 1 := by
  rcases h.D_bin ω with e | e <;> rw [e] <;> norm_num

theorem isBM_D (h : CoxScoreLawPW P Y D Z θ K Λ) : IsBM D := ⟨h.D_meas, 1, h.abs_D_le⟩

theorem isBM_exp (h : CoxScoreLawPW P Y D Z θ K Λ) : IsBM (fun ω => Real.exp (θ * Z ω)) :=
  ⟨(measurable_const.mul h.Z_meas).exp, Real.exp (|θ| * K), fun ω => by
    rw [abs_of_pos (Real.exp_pos _)]; exact exp_le_of_abs_le θ (h.Z_bdd ω)⟩

theorem isBM_dir (h : CoxScoreLawPW P Y D Z θ K Λ) {k : ℝ → ℝ → ℝ} (hk : MartDir K k)
    {f : Ω → ℝ} (hf : Measurable f) : IsBM (fun ω => k (f ω) (Z ω)) := by
  obtain ⟨hkm, C, hC⟩ := hk
  exact ⟨hkm.comp (hf.prodMk h.Z_meas), C, fun ω => hC _ _ (h.Z_bdd ω)⟩

theorem isBM_cum (h : CoxScoreLawPW P Y D Z θ K Λ) {k : ℝ → ℝ → ℝ} (hk : MartDir K k)
    {f : Ω → ℝ} (hf : Measurable f) : IsBM (fun ω => cum Λ (fun s => k s (Z ω)) (f ω)) := by
  haveI := h.Λ_finite
  obtain ⟨hkm, C, hC⟩ := hk
  exact ⟨(measurable_cum Λ hkm).comp (hf.prodMk h.Z_meas), C * Λ.real Set.univ,
    fun ω => abs_cum_le Λ (fun s => hC s (Z ω) (h.Z_bdd ω)) (f ω)⟩

theorem isBM_mart (h : CoxScoreLawPW P Y D Z θ K Λ) {k : ℝ → ℝ → ℝ} (hk : MartDir K k) :
    IsBM (fun ω => martFun Λ θ k (Y ω) (D ω) (Z ω)) :=
  (h.isBM_D.mul (h.isBM_dir hk h.Y_meas)).sub (h.isBM_exp.mul (h.isBM_cum hk h.Y_meas))

/-- A martingale-integral function is an observation function. -/
theorem obsDir_mart (h : CoxScoreLawPW P Y D Z θ K Λ) {k : ℝ → ℝ → ℝ} (hk : MartDir K k) :
    ObsDir K (fun y d z => martFun Λ θ k y d z) := by
  haveI := h.Λ_finite
  obtain ⟨hkm, C, hC⟩ := hk
  have hcm : Measurable (fun p : ℝ × ℝ × ℝ => cum Λ (fun s => k s p.2.2) p.1) :=
    (measurable_cum Λ hkm).comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
  have hkm' : Measurable (fun p : ℝ × ℝ × ℝ => k p.1 p.2.2) :=
    hkm.comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
  have hem : Measurable (fun p : ℝ × ℝ × ℝ => Real.exp (θ * p.2.2)) :=
    (measurable_const.mul (measurable_snd.comp measurable_snd)).exp
  refine ⟨((measurable_fst.comp measurable_snd).mul hkm').sub (hem.mul hcm),
    1 * C + Real.exp (|θ| * K) * (C * Λ.real Set.univ), fun y d z hd hz => ?_⟩
  unfold martFun
  refine (abs_sub _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul]; exact mul_le_mul hd (hC y z hz) (abs_nonneg _) zero_le_one
  · rw [abs_mul, abs_of_pos (Real.exp_pos _)]
    exact mul_le_mul (exp_le_of_abs_le θ hz) (abs_cum_le Λ (fun s => hC s z hz) y)
      (abs_nonneg _) (Real.exp_pos _).le

/-- **Bartlett's first identity for every martingale-integral score**: `E[M_k] = 0`. -/
theorem mart_mean_zero (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {k : ℝ → ℝ → ℝ} (hk : MartDir K k) :
    ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) ∂P = 0 := by
  have e : (fun ω => martFun Λ θ k (Y ω) (D ω) (Z ω))
      = fun ω => D ω * k (Y ω) (Z ω) - Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) (Y ω) :=
    rfl
  rw [e, integral_sub (h.isBM_D.mul (h.isBM_dir hk h.Y_meas)).integrable
    (h.isBM_exp.mul (h.isBM_cum hk h.Y_meas)).integrable, h.compensator k hk, sub_self]

/-- **The generalized pairing**: for a martingale-integral `M_k` and any bounded observation
function `g`, `E[M_k g(O)] = ∫ E[e^{θZ} 1{t ≤ Y} k(t,Z) (g(t,1,Z) − g(O))] dΛ(t)`. -/
theorem pairing_gen (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {k : ℝ → ℝ → ℝ} (hk : MartDir K k) {g : ℝ → ℝ → ℝ → ℝ} (hg : ObsDir K g) :
    ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * g (Y ω) (D ω) (Z ω) ∂P
      = ∫ t, ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * k t (Z ω)
          * (g t 1 (Z ω) - g (Y ω) (D ω) (Z ω)) ∂P ∂Λ := by
  haveI := h.Λ_finite
  have hk' := hk
  obtain ⟨hkm, Ck, hCk⟩ := hk'
  obtain ⟨hgm, Cg, hCg⟩ := hg
  have hg1m : Measurable fun p : ℝ × ℝ => g p.1 1 p.2 :=
    hgm.comp (measurable_fst.prodMk (measurable_const.prodMk measurable_snd))
  have hH : MartDir K (fun t z => k t z * g t 1 z) :=
    hk.mul ⟨hg1m, Cg, fun t z hz => hCg t 1 z (by norm_num) hz⟩
  have hcomp : ∫ ω, D ω * (k (Y ω) (Z ω) * g (Y ω) 1 (Z ω)) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω) * g t 1 (Z ω)) (Y ω) ∂P :=
    h.compensator _ hH
  have hG : IsBM (fun ω => g (Y ω) (D ω) (Z ω)) :=
    ⟨hgm.comp (h.Y_meas.prodMk (h.D_meas.prodMk h.Z_meas)), Cg,
      fun ω => hCg _ _ _ (h.abs_D_le ω) (h.Z_bdd ω)⟩
  have hG1 : IsBM (fun ω => g (Y ω) 1 (Z ω)) :=
    ⟨hgm.comp (h.Y_meas.prodMk (measurable_const.prodMk h.Z_meas)), Cg,
      fun ω => hCg _ _ _ (by norm_num) (h.Z_bdd ω)⟩
  have hK : IsBM (fun ω => k (Y ω) (Z ω)) := h.isBM_dir hk h.Y_meas
  have hC : IsBM (fun ω => cum Λ (fun s => k s (Z ω)) (Y ω)) := h.isBM_cum hk h.Y_meas
  have step1 : ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * g (Y ω) (D ω) (Z ω) ∂P
      = ∫ ω, D ω * (k (Y ω) (Z ω) * g (Y ω) 1 (Z ω)) ∂P
        - ∫ ω, Real.exp (θ * Z ω) * (cum Λ (fun s => k s (Z ω)) (Y ω)
            * g (Y ω) (D ω) (Z ω)) ∂P := by
    rw [← integral_sub (h.isBM_D.mul (hK.mul hG1)).integrable
      (h.isBM_exp.mul (hC.mul hG)).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show martFun Λ θ k (Y ω) (D ω) (Z ω) * g (Y ω) (D ω) (Z ω)
      = D ω * (k (Y ω) (Z ω) * g (Y ω) 1 (Z ω))
        - Real.exp (θ * Z ω) * (cum Λ (fun s => k s (Z ω)) (Y ω) * g (Y ω) (D ω) (Z ω))
    unfold martFun
    rcases h.D_bin ω with e | e <;> rw [e] <;> ring
  have hHC : IsBM (fun ω => cum Λ (fun t => k t (Z ω) * g t 1 (Z ω)) (Y ω)) :=
    h.isBM_cum hH h.Y_meas
  rw [step1, hcomp, ← integral_sub (h.isBM_exp.mul hHC).integrable
    (h.isBM_exp.mul (hC.mul hG)).integrable]
  have inner : ∀ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω) * g t 1 (Z ω)) (Y ω)
        - Real.exp (θ * Z ω) * (cum Λ (fun s => k s (Z ω)) (Y ω) * g (Y ω) (D ω) (Z ω))
      = ∫ t, Real.exp (θ * Z ω) * atRisk t (Y ω) * k t (Z ω)
          * (g t 1 (Z ω) - g (Y ω) (D ω) (Z ω)) ∂Λ := by
    intro ω
    have hkω : IsBM (fun t => k t (Z ω)) :=
      ⟨hkm.comp (measurable_id'.prodMk measurable_const), Ck, fun t => hCk t _ (h.Z_bdd ω)⟩
    have hg1ω : IsBM (fun t => g t 1 (Z ω)) :=
      ⟨hgm.comp (measurable_id'.prodMk (measurable_const.prodMk measurable_const)), Cg,
        fun t => hCg t 1 _ (by norm_num) (h.Z_bdd ω)⟩
    have i1 := integrable_atRisk_mul Λ (hkω.mul hg1ω) (Y ω)
    have i2 := (integrable_atRisk_mul Λ hkω (Y ω)).mul_const (g (Y ω) (D ω) (Z ω))
    unfold cum
    rw [← mul_sub, ← integral_mul_const, ← integral_sub i1 i2, ← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
    show Real.exp (θ * Z ω) * (atRisk t (Y ω) * (k t (Z ω) * g t 1 (Z ω))
        - atRisk t (Y ω) * k t (Z ω) * g (Y ω) (D ω) (Z ω))
      = Real.exp (θ * Z ω) * atRisk t (Y ω) * k t (Z ω) * (g t 1 (Z ω) - g (Y ω) (D ω) (Z ω))
    ring
  rw [integral_congr_ae (Filter.Eventually.of_forall inner)]
  -- Fubini on `P ⊗ Λ`
  have hE' : IsBM (fun q : Ω × ℝ => Real.exp (θ * Z q.1)) := h.isBM_exp.comp measurable_fst
  have hA' : IsBM (fun q : Ω × ℝ => atRisk q.2 (Y q.1)) :=
    isBM_atRisk measurable_snd (h.Y_meas.comp measurable_fst)
  have hk' : IsBM (fun q : Ω × ℝ => k q.2 (Z q.1)) :=
    ⟨hkm.comp (measurable_snd.prodMk (h.Z_meas.comp measurable_fst)), Ck,
      fun q => hCk _ _ (h.Z_bdd q.1)⟩
  have hg1' : IsBM (fun q : Ω × ℝ => g q.2 1 (Z q.1)) :=
    ⟨hgm.comp (measurable_snd.prodMk (measurable_const.prodMk (h.Z_meas.comp measurable_fst))),
      Cg, fun q => hCg _ 1 _ (by norm_num) (h.Z_bdd q.1)⟩
  have hgO' : IsBM (fun q : Ω × ℝ => g (Y q.1) (D q.1) (Z q.1)) := hG.comp measurable_fst
  have hint : Integrable (Function.uncurry fun (ω : Ω) (t : ℝ) => Real.exp (θ * Z ω)
      * atRisk t (Y ω) * k t (Z ω) * (g t 1 (Z ω) - g (Y ω) (D ω) (Z ω))) (P.prod Λ) :=
    (((hE'.mul hA').mul hk').mul (hg1'.sub hgO')).integrable
  exact integral_integral_swap hint

/-- **The adjoint on martingale integrals**: for `M_k` and any left direction `j`,
`E[e^{θZ} 1{t ≤ Y} j(t,Z) (M_k(t,1,Z) − M_k(O))] = E[e^{θZ} 1{t ≤ Y} j(t,Z) k(t,Z)]`. -/
theorem adjoint_gen (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {k j : ℝ → ℝ → ℝ} (hk : MartDir K k) (hj : MartDir K j) (t : ℝ) :
    ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * j t (Z ω)
        * (martFun Λ θ k t 1 (Z ω) - martFun Λ θ k (Y ω) (D ω) (Z ω)) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * j t (Z ω) * k t (Z ω) ∂P := by
  haveI := h.Λ_finite
  have hk' := hk
  obtain ⟨hkm, Ck, hCk⟩ := hk'
  have hH : MartDir K (fun s z => Real.exp (θ * z) * atRisk t s * j t z * k s z) :=
    (((mart_exp θ K).mul (mart_atRisk_left K t)).mul (hj.at t)).mul hk
  have hcomp := h.compensator _ hH
  have key : ∀ ω, cum Λ (fun s => Real.exp (θ * Z ω) * atRisk t s * j t (Z ω) * k s (Z ω)) (Y ω)
      = Real.exp (θ * Z ω) * j t (Z ω) * (atRisk t (Y ω)
          * (cum Λ (fun s => k s (Z ω)) (Y ω) - cum Λ (fun s => k s (Z ω)) t)) := by
    intro ω
    have hkω : IsBM (fun s => k s (Z ω)) :=
      ⟨hkm.comp (measurable_id'.prodMk measurable_const), Ck, fun s => hCk s _ (h.Z_bdd ω)⟩
    rw [← tail_eq Λ h.Λ_noAtoms hkω t (Y ω), ← integral_const_mul]
    unfold cum
    refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
    show atRisk s (Y ω) * (Real.exp (θ * Z ω) * atRisk t s * j t (Z ω) * k s (Z ω))
      = Real.exp (θ * Z ω) * j t (Z ω) * (atRisk s (Y ω) * atRisk t s * k s (Z ω))
    ring
  have hA : IsBM (fun ω => Real.exp (θ * Z ω) * atRisk t (Y ω) * j t (Z ω) * k t (Z ω)) :=
    ((h.isBM_exp.mul (isBM_atRisk measurable_const h.Y_meas)).mul
      (h.isBM_dir (hj.at t) h.Y_meas)).mul (h.isBM_dir (hk.at t) h.Y_meas)
  have hDH : IsBM (fun ω => D ω * (Real.exp (θ * Z ω) * atRisk t (Y ω) * j t (Z ω)
      * k (Y ω) (Z ω))) := h.isBM_D.mul (h.isBM_dir hH h.Y_meas)
  have hEC : IsBM (fun ω => Real.exp (θ * Z ω)
      * cum Λ (fun s => Real.exp (θ * Z ω) * atRisk t s * j t (Z ω) * k s (Z ω)) (Y ω)) :=
    h.isBM_exp.mul (h.isBM_cum hH h.Y_meas)
  have hpt : ∀ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * j t (Z ω)
        * (martFun Λ θ k t 1 (Z ω) - martFun Λ θ k (Y ω) (D ω) (Z ω))
      = Real.exp (θ * Z ω) * atRisk t (Y ω) * j t (Z ω) * k t (Z ω)
        + (Real.exp (θ * Z ω)
            * cum Λ (fun s => Real.exp (θ * Z ω) * atRisk t s * j t (Z ω) * k s (Z ω)) (Y ω)
          - D ω * (Real.exp (θ * Z ω) * atRisk t (Y ω) * j t (Z ω) * k (Y ω) (Z ω))) := by
    intro ω
    rw [key ω]
    unfold martFun
    ring
  rw [integral_congr_ae (Filter.Eventually.of_forall hpt),
    integral_add hA.integrable (hEC.sub hDH).integrable,
    integral_sub hEC.integrable hDH.integrable]
  have hc : ∫ ω, D ω * (Real.exp (θ * Z ω) * atRisk t (Y ω) * j t (Z ω) * k (Y ω) (Z ω)) ∂P
      = ∫ ω, Real.exp (θ * Z ω)
          * cum Λ (fun s => Real.exp (θ * Z ω) * atRisk t s * j t (Z ω) * k s (Z ω)) (Y ω) ∂P :=
    hcomp
  rw [hc, sub_self, add_zero]

/-- The second-moment identity for martingale integrals, from the pairing and the adjoint:
`E[M_j M_k] = ∫ E[e^{θZ} 1{t ≤ Y} j(t,Z) k(t,Z)] dΛ(t)`. -/
theorem mart_inner (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {j k : ℝ → ℝ → ℝ} (hj : MartDir K j) (hk : MartDir K k) :
    ∫ ω, martFun Λ θ j (Y ω) (D ω) (Z ω) * martFun Λ θ k (Y ω) (D ω) (Z ω) ∂P
      = ∫ t, ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * j t (Z ω) * k t (Z ω) ∂P ∂Λ := by
  have e1 : ∫ ω, martFun Λ θ j (Y ω) (D ω) (Z ω) * martFun Λ θ k (Y ω) (D ω) (Z ω) ∂P
      = ∫ t, ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * j t (Z ω)
          * (martFun Λ θ k t 1 (Z ω) - martFun Λ θ k (Y ω) (D ω) (Z ω)) ∂P ∂Λ :=
    h.pairing_gen hj (h.obsDir_mart hk)
  rw [e1]
  exact integral_congr_ae (Filter.Eventually.of_forall fun t => h.adjoint_gen hk hj t)

/-- **THE ADJOINT PAIRING** (time directions): `⟨B a, g⟩_P = ⟨a, B* g⟩_Λ` for every bounded
measurable direction `a` and every bounded measurable observation function `g`. -/
theorem pairing (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {a : ℝ → ℝ}
    (ha : TimeDir a) {g : ℝ → ℝ → ℝ → ℝ} (hg : ObsDir K g) :
    ∫ ω, scoreOp Λ θ Y D Z a ω * g (Y ω) (D ω) (Z ω) ∂P
      = ∫ t, a t * adjointOp P θ Y D Z g t ∂Λ := by
  have e : ∫ ω, martFun Λ θ (fun s _ => a s) (Y ω) (D ω) (Z ω) * g (Y ω) (D ω) (Z ω) ∂P
      = ∫ t, ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * a t
          * (g t 1 (Z ω) - g (Y ω) (D ω) (Z ω)) ∂P ∂Λ :=
    h.pairing_gen ha.mart hg
  unfold scoreOp
  rw [e]
  refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
  show ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * a t
      * (g t 1 (Z ω) - g (Y ω) (D ω) (Z ω)) ∂P = a t * adjointOp P θ Y D Z g t
  unfold adjointOp
  rw [← integral_const_mul]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  show Real.exp (θ * Z ω) * atRisk t (Y ω) * a t * (g t 1 (Z ω) - g (Y ω) (D ω) (Z ω))
    = a t * (Real.exp (θ * Z ω) * atRisk t (Y ω) * (g t 1 (Z ω) - g (Y ω) (D ω) (Z ω)))
  ring

/-- `B*` of a martingale-integral function: `B* M_k (t) = E[e^{θZ} 1{t ≤ Y} k(t, Z)]`.
(This is exactly the Cox score-operator route's "Δ-coefficient" rule, which is therefore the
true adjoint on
this class -- and only on this class: see `CoxScoreOperatorWitness.lean`.) -/
theorem adjoint_mart (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {k : ℝ → ℝ → ℝ} (hk : MartDir K k) (t : ℝ) :
    adjointOp P θ Y D Z (fun y d z => martFun Λ θ k y d z) t
      = ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * k t (Z ω) ∂P := by
  have e : ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * (1 : ℝ)
        * (martFun Λ θ k t 1 (Z ω) - martFun Λ θ k (Y ω) (D ω) (Z ω)) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * (1 : ℝ) * k t (Z ω) ∂P :=
    h.adjoint_gen hk (mart_one K) t
  simp only [mul_one] at e
  exact e

/-- **`B* ℓ̇ = L₁`** (computed, not hard-coded). -/
theorem adjoint_ellDot (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (t : ℝ) :
    adjointOp P θ Y D Z (fun y d z => martFun Λ θ (fun _ z => z) y d z) t
      = riskMom P θ Y Z 1 t := by
  rw [h.adjoint_mart (mart_id K) t]
  unfold riskMom
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  show Real.exp (θ * Z ω) * atRisk t (Y ω) * Z ω = atRisk t (Y ω) * Z ω ^ 1 * Real.exp (θ * Z ω)
  ring

/-- **`B* B b = L₀ · b`**: the information operator is multiplication by `L₀`
(computed from the law, not hard-coded). -/
theorem adjoint_scoreOp (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {b : ℝ → ℝ} (hb : TimeDir b) (t : ℝ) :
    adjointOp P θ Y D Z (fun y d z => martFun Λ θ (fun s _ => b s) y d z) t
      = riskMom P θ Y Z 0 t * b t := by
  rw [h.adjoint_mart hb.mart t]
  unfold riskMom
  rw [← integral_mul_const]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  show Real.exp (θ * Z ω) * atRisk t (Y ω) * b t
    = atRisk t (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω) * b t
  ring

/-! ### The risk-set moments -/

theorem isBM_Zpow (h : CoxScoreLawPW P Y D Z θ K Λ) (k : ℕ) : IsBM (fun ω => Z ω ^ k) :=
  ⟨h.Z_meas.pow_const k, K ^ k, fun ω => by
    rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (h.Z_bdd ω) k⟩

theorem isBM_riskMom_integrand (h : CoxScoreLawPW P Y D Z θ K Λ) (k : ℕ) (s : ℝ) :
    IsBM (fun ω => atRisk s (Y ω) * Z ω ^ k * Real.exp (θ * Z ω)) :=
  ((isBM_atRisk measurable_const h.Y_meas).mul (h.isBM_Zpow k)).mul h.isBM_exp

theorem riskMom_integrable (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    (k : ℕ) (s : ℝ) : Integrable (fun ω => atRisk s (Y ω) * Z ω ^ k * Real.exp (θ * Z ω)) P :=
  (h.isBM_riskMom_integrand k s).integrable

theorem riskMom_zero_nonneg (s : ℝ) : 0 ≤ riskMom P θ Y Z 0 s :=
  integral_nonneg fun ω => by
    simp only [pow_zero, mul_one]
    exact mul_nonneg (atRisk_nonneg _ _) (Real.exp_pos _).le

theorem abs_riskMom_one_le (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (s : ℝ) :
    |riskMom P θ Y Z 1 s| ≤ K * riskMom P θ Y Z 0 s := by
  unfold riskMom
  rw [← integral_const_mul]
  refine (abs_integral_le_integral_abs).trans (integral_mono (h.riskMom_integrable 1 s).abs
    ((h.riskMom_integrable 0 s).const_mul K) fun ω => ?_)
  show |atRisk s (Y ω) * Z ω ^ 1 * Real.exp (θ * Z ω)|
    ≤ K * (atRisk s (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω))
  rw [pow_one, pow_zero, mul_one, abs_mul, abs_mul, abs_of_nonneg (atRisk_nonneg _ _),
    abs_of_pos (Real.exp_pos _)]
  have h1 := h.Z_bdd ω
  have h2 := atRisk_nonneg s (Y ω)
  have h3 := (Real.exp_pos (θ * Z ω)).le
  calc atRisk s (Y ω) * |Z ω| * Real.exp (θ * Z ω)
      ≤ atRisk s (Y ω) * K * Real.exp (θ * Z ω) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1 h2) h3
    _ = K * (atRisk s (Y ω) * Real.exp (θ * Z ω)) := by ring

theorem riskMom_two_nonneg (s : ℝ) : 0 ≤ riskMom P θ Y Z 2 s :=
  integral_nonneg fun _ =>
    mul_nonneg (mul_nonneg (atRisk_nonneg _ _) (sq_nonneg _)) (Real.exp_pos _).le

theorem riskMom_two_le (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (s : ℝ) :
    riskMom P θ Y Z 2 s ≤ K ^ 2 * riskMom P θ Y Z 0 s := by
  unfold riskMom
  rw [← integral_const_mul]
  refine integral_mono (h.riskMom_integrable 2 s) ((h.riskMom_integrable 0 s).const_mul _)
    fun ω => ?_
  show atRisk s (Y ω) * Z ω ^ 2 * Real.exp (θ * Z ω)
    ≤ K ^ 2 * (atRisk s (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω))
  have hZ2 : Z ω ^ 2 ≤ K ^ 2 := by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (h.Z_bdd ω) 2
  have h2 := atRisk_nonneg s (Y ω)
  have h3 := (Real.exp_pos (θ * Z ω)).le
  calc atRisk s (Y ω) * Z ω ^ 2 * Real.exp (θ * Z ω)
      ≤ atRisk s (Y ω) * K ^ 2 * Real.exp (θ * Z ω) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hZ2 h2) h3
    _ = K ^ 2 * (atRisk s (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω)) := by ring

theorem riskMom_one_eq_zero (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {s : ℝ}
    (h0 : riskMom P θ Y Z 0 s = 0) : riskMom P θ Y Z 1 s = 0 := by
  have := h.abs_riskMom_one_le s
  rw [h0, mul_zero] at this
  exact abs_nonpos_iff.mp this

theorem riskMom_two_eq_zero (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {s : ℝ}
    (h0 : riskMom P θ Y Z 0 s = 0) : riskMom P θ Y Z 2 s = 0 := by
  have := h.riskMom_two_le s
  rw [h0, mul_zero] at this
  exact le_antisymm this (riskMom_two_nonneg s)

theorem measurable_riskMom (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (k : ℕ) :
    Measurable (fun s => riskMom P θ Y Z k s) := by
  have hmeas : Measurable fun p : ℝ × Ω => atRisk p.1 (Y p.2) * Z p.2 ^ k
      * Real.exp (θ * Z p.2) :=
    ((measurable_atRisk.comp (measurable_fst.prodMk (h.Y_meas.comp measurable_snd))).mul
      ((h.Z_meas.comp measurable_snd).pow_const k)).mul
      (measurable_const.mul (h.Z_meas.comp measurable_snd)).exp
  have hm : StronglyMeasurable (Function.uncurry fun (s : ℝ) (ω : Ω) =>
      atRisk s (Y ω) * Z ω ^ k * Real.exp (θ * Z ω)) := hmeas.stronglyMeasurable
  exact (hm.integral_prod_right (ν := P)).measurable

theorem abs_integral_le_of_abs_le {α : Type*} [MeasurableSpace α] {μ : Measure α}
    [IsProbabilityMeasure μ] {f : α → ℝ} {C : ℝ} (hC : ∀ x, |f x| ≤ C) :
    |∫ x, f x ∂μ| ≤ C := by
  have h1 : ∀ᵐ x ∂μ, ‖f x‖ ≤ C :=
    Filter.Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hC x
  have h2 := norm_integral_le_of_norm_le_const h1
  rw [Real.norm_eq_abs, show μ.real Set.univ = 1 by simp [Measure.real], mul_one] at h2
  exact h2

theorem isBM_riskMom (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (k : ℕ) :
    IsBM (fun s => riskMom P θ Y Z k s) := by
  refine ⟨h.measurable_riskMom k, 1 * K ^ k * Real.exp (|θ| * K), fun s => ?_⟩
  refine abs_integral_le_of_abs_le fun ω => ?_
  rw [abs_mul, abs_mul, abs_pow, abs_of_pos (Real.exp_pos _)]
  have hZk : |Z ω| ^ k ≤ K ^ k := pow_le_pow_left₀ (abs_nonneg _) (h.Z_bdd ω) k
  have hKk : 0 ≤ K ^ k := (pow_nonneg (abs_nonneg _) k).trans hZk
  exact mul_le_mul (mul_le_mul (abs_atRisk_le _ _) hZk (pow_nonneg (abs_nonneg _) k)
    zero_le_one) (exp_le_of_abs_le θ (h.Z_bdd ω)) (Real.exp_pos _).le
    (mul_nonneg zero_le_one hKk)

/-- `a* = L₁/L₀` is a legitimate direction: measurable and bounded by `|K|` (no lower bound on
`L₀` is needed: `|L₁| ≤ K L₀` and Lean's `x/0 = 0`). -/
theorem aStar_timeDir (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    TimeDir (aStar P θ Y Z) := by
  refine ⟨(h.measurable_riskMom 1).div (h.measurable_riskMom 0), |K|, fun s => ?_⟩
  unfold aStar
  by_cases h0 : riskMom P θ Y Z 0 s = 0
  · rw [h0, div_zero, abs_zero]; exact abs_nonneg K
  · have hpos : 0 < riskMom P θ Y Z 0 s := lt_of_le_of_ne (riskMom_zero_nonneg s) (Ne.symm h0)
    rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
    exact (h.abs_riskMom_one_le s).trans
      (mul_le_mul_of_nonneg_right (le_abs_self K) hpos.le)

theorem abs_aStar_le (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (s : ℝ) :
    |aStar P θ Y Z s| ≤ |K| := by
  unfold aStar
  by_cases h0 : riskMom P θ Y Z 0 s = 0
  · rw [h0, div_zero, abs_zero]; exact abs_nonneg K
  · have hpos : 0 < riskMom P θ Y Z 0 s := lt_of_le_of_ne (riskMom_zero_nonneg s) (Ne.symm h0)
    rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
    exact (h.abs_riskMom_one_le s).trans (mul_le_mul_of_nonneg_right (le_abs_self K) hpos.le)

/-! ### The normal equation, solved -/

/-- **THE NORMAL EQUATION** `B* B a* = B* ℓ̇`, solved by `a* = L₁/L₀` and PROVED (pointwise in
`t`, for the actual adjoint `adjointOp`). -/
theorem normal_equation (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (t : ℝ) :
    adjointOp P θ Y D Z (fun y d z => martFun Λ θ (fun s _ => aStar P θ Y Z s) y d z) t
      = adjointOp P θ Y D Z (fun y d z => martFun Λ θ (fun _ z => z) y d z) t := by
  rw [h.adjoint_scoreOp h.aStar_timeDir t, h.adjoint_ellDot t]
  unfold aStar
  by_cases h0 : riskMom P θ Y Z 0 t = 0
  · rw [h0, div_zero, mul_zero]; exact (h.riskMom_one_eq_zero h0).symm
  · field_simp

/-! ### Orthogonality and the efficient information -/

theorem isBM_ellDot (h : CoxScoreLawPW P Y D Z θ K Λ) : IsBM (fun ω => ellDot Λ θ Y D Z ω) :=
  h.isBM_mart (mart_id K)

theorem isBM_scoreOp (h : CoxScoreLawPW P Y D Z θ K Λ) {a : ℝ → ℝ} (ha : TimeDir a) :
    IsBM (fun ω => scoreOp Λ θ Y D Z a ω) :=
  h.isBM_mart ha.mart

theorem isBM_effScore (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    IsBM (fun ω => effScore P Λ θ Y D Z ω) :=
  h.isBM_ellDot.sub (h.isBM_scoreOp h.aStar_timeDir)

/-- **ORTHOGONALITY**: `⟨ℓ̃, B b⟩ = 0` for every bounded measurable `b`, via the adjoint
pairing, `B* ℓ̇ = L₁`, `B* B = L₀ ·` and the normal equation. -/
theorem effScore_orth (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {b : ℝ → ℝ}
    (hb : TimeDir b) :
    ∫ ω, effScore P Λ θ Y D Z ω * scoreOp Λ θ Y D Z b ω ∂P = 0 := by
  have e1 : ∫ ω, scoreOp Λ θ Y D Z b ω * ellDot Λ θ Y D Z ω ∂P
      = ∫ t, b t * adjointOp P θ Y D Z (fun y d z => martFun Λ θ (fun _ z => z) y d z) t ∂Λ :=
    h.pairing hb (h.obsDir_mart (mart_id K))
  have e2 : ∫ ω, scoreOp Λ θ Y D Z b ω * scoreOp Λ θ Y D Z (aStar P θ Y Z) ω ∂P
      = ∫ t, b t * adjointOp P θ Y D Z
          (fun y d z => martFun Λ θ (fun s _ => aStar P θ Y Z s) y d z) t ∂Λ :=
    h.pairing hb (h.obsDir_mart h.aStar_timeDir.mart)
  have split : ∫ ω, effScore P Λ θ Y D Z ω * scoreOp Λ θ Y D Z b ω ∂P
      = ∫ ω, scoreOp Λ θ Y D Z b ω * ellDot Λ θ Y D Z ω ∂P
        - ∫ ω, scoreOp Λ θ Y D Z b ω * scoreOp Λ θ Y D Z (aStar P θ Y Z) ω ∂P := by
    rw [← integral_sub ((h.isBM_scoreOp hb).mul h.isBM_ellDot).integrable
      ((h.isBM_scoreOp hb).mul (h.isBM_scoreOp h.aStar_timeDir)).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show (ellDot Λ θ Y D Z ω - scoreOp Λ θ Y D Z (aStar P θ Y Z) ω) * scoreOp Λ θ Y D Z b ω
      = scoreOp Λ θ Y D Z b ω * ellDot Λ θ Y D Z ω
        - scoreOp Λ θ Y D Z b ω * scoreOp Λ θ Y D Z (aStar P θ Y Z) ω
    ring
  rw [split, e1, e2]
  have : ∀ t, b t * adjointOp P θ Y D Z
        (fun y d z => martFun Λ θ (fun s _ => aStar P θ Y Z s) y d z) t
      = b t * adjointOp P θ Y D Z (fun y d z => martFun Λ θ (fun _ z => z) y d z) t :=
    fun t => by rw [h.normal_equation t]
  simp_rw [this, sub_self]

/-- `E[ℓ̇²] = ∫ L₂ dΛ`. -/
theorem ellDot_sq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    ∫ ω, ellDot Λ θ Y D Z ω * ellDot Λ θ Y D Z ω ∂P = ∫ t, riskMom P θ Y Z 2 t ∂Λ := by
  have e := h.mart_inner (mart_id K) (mart_id K)
  unfold ellDot
  rw [e]
  refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
  unfold riskMom
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  show Real.exp (θ * Z ω) * atRisk t (Y ω) * Z ω * Z ω
    = atRisk t (Y ω) * Z ω ^ 2 * Real.exp (θ * Z ω)
  ring

/-- `E[(B a*) ℓ̇] = ∫ a* L₁ dΛ` (the pairing with `g = ℓ̇` and `B* ℓ̇ = L₁`). -/
theorem scoreOp_ellDot (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * ellDot Λ θ Y D Z ω ∂P
      = ∫ t, aStar P θ Y Z t * riskMom P θ Y Z 1 t ∂Λ := by
  have e1 : ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω
        * martFun Λ θ (fun _ z => z) (Y ω) (D ω) (Z ω) ∂P
      = ∫ t, aStar P θ Y Z t
          * adjointOp P θ Y D Z (fun y d z => martFun Λ θ (fun _ z => z) y d z) t ∂Λ :=
    h.pairing h.aStar_timeDir (h.obsDir_mart (mart_id K))
  unfold ellDot
  rw [e1]
  simp_rw [h.adjoint_ellDot]

/-- **THE EFFICIENT INFORMATION**: `E[ℓ̃ ℓ̇] = ∫ (L₀ L₂ − L₁²)/L₀ dΛ`. -/
theorem effScore_ellDot (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    ∫ ω, effScore P Λ θ Y D Z ω * ellDot Λ θ Y D Z ω ∂P = effInfo P Λ θ Y Z := by
  haveI := h.Λ_finite
  have split : ∫ ω, effScore P Λ θ Y D Z ω * ellDot Λ θ Y D Z ω ∂P
      = ∫ ω, ellDot Λ θ Y D Z ω * ellDot Λ θ Y D Z ω ∂P
        - ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * ellDot Λ θ Y D Z ω ∂P := by
    rw [← integral_sub (h.isBM_ellDot.mul h.isBM_ellDot).integrable
      ((h.isBM_scoreOp h.aStar_timeDir).mul h.isBM_ellDot).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show (ellDot Λ θ Y D Z ω - scoreOp Λ θ Y D Z (aStar P θ Y Z) ω) * ellDot Λ θ Y D Z ω
      = ellDot Λ θ Y D Z ω * ellDot Λ θ Y D Z ω
        - scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * ellDot Λ θ Y D Z ω
    ring
  rw [split, h.ellDot_sq, h.scoreOp_ellDot,
    ← integral_sub (h.isBM_riskMom 2).integrable
      (h.aStar_timeDir.isBM.mul (h.isBM_riskMom 1)).integrable]
  unfold effInfo
  refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
  show riskMom P θ Y Z 2 t - aStar P θ Y Z t * riskMom P θ Y Z 1 t
    = (riskMom P θ Y Z 0 t * riskMom P θ Y Z 2 t - riskMom P θ Y Z 1 t ^ 2) / riskMom P θ Y Z 0 t
  unfold aStar
  by_cases h0 : riskMom P θ Y Z 0 t = 0
  · rw [h.riskMom_two_eq_zero h0, h.riskMom_one_eq_zero h0, h0]; simp
  · field_simp

/-- `E[ℓ̃²] = Ĩ`: the efficient information is the variance of the efficient score. -/
theorem effScore_sq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    ∫ ω, effScore P Λ θ Y D Z ω * effScore P Λ θ Y D Z ω ∂P = effInfo P Λ θ Y Z := by
  have split : ∫ ω, effScore P Λ θ Y D Z ω * effScore P Λ θ Y D Z ω ∂P
      = ∫ ω, effScore P Λ θ Y D Z ω * ellDot Λ θ Y D Z ω ∂P
        - ∫ ω, effScore P Λ θ Y D Z ω * scoreOp Λ θ Y D Z (aStar P θ Y Z) ω ∂P := by
    rw [← integral_sub (h.isBM_effScore.mul h.isBM_ellDot).integrable
      (h.isBM_effScore.mul (h.isBM_scoreOp h.aStar_timeDir)).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show effScore P Λ θ Y D Z ω * effScore P Λ θ Y D Z ω
      = effScore P Λ θ Y D Z ω * ellDot Λ θ Y D Z ω
        - effScore P Λ θ Y D Z ω * scoreOp Λ θ Y D Z (aStar P θ Y Z) ω
    unfold effScore; ring
  rw [split, h.effScore_ellDot, h.effScore_orth h.aStar_timeDir, sub_zero]

theorem effInfo_pos (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    0 < effInfo P Λ θ Y Z := by
  rw [← h.effScore_sq]
  exact lt_of_le_of_ne (integral_nonneg fun ω => mul_self_nonneg _)
    (by rw [h.effScore_sq]; exact h.info_ne.symm)

theorem ellDot_mean_zero (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    ∫ ω, ellDot Λ θ Y D Z ω ∂P = 0 :=
  h.mart_mean_zero (mart_id K)

theorem scoreOp_mean_zero (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {a : ℝ → ℝ} (ha : TimeDir a) : ∫ ω, scoreOp Λ θ Y D Z a ω ∂P = 0 :=
  h.mart_mean_zero ha.mart

theorem effScore_mean_zero (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    ∫ ω, effScore P Λ θ Y D Z ω ∂P = 0 := by
  unfold effScore
  rw [integral_sub h.isBM_ellDot.integrable (h.isBM_scoreOp h.aStar_timeDir).integrable,
    h.ellDot_mean_zero, h.scoreOp_mean_zero h.aStar_timeDir, sub_zero]

/-- **Covariate scores**: every martingale-integral score is orthogonal to every function of
`Z` (the covariate tangent space `{b(Z) − E b(Z)}`). -/
theorem mart_cov (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {k : ℝ → ℝ → ℝ}
    (hk : MartDir K k) {b : ℝ → ℝ} (hb : TimeDir b) :
    ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * b (Z ω) ∂P = 0 := by
  haveI := h.Λ_finite
  have hb' := hb
  obtain ⟨hbm, Cb, hCb⟩ := hb'
  have hB : MartDir K (fun _ z => b z) := ⟨hbm.comp measurable_snd, Cb, fun _ z _ => hCb z⟩
  have hH := hk.mul hB
  have hcomp : ∫ ω, D ω * (k (Y ω) (Z ω) * b (Z ω)) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω) * b (Z ω)) (Y ω) ∂P :=
    h.compensator _ hH
  have hbZ : IsBM (fun ω => b (Z ω)) := hb.isBM.comp h.Z_meas
  have e1 : ∀ ω, cum Λ (fun t => k t (Z ω) * b (Z ω)) (Y ω)
      = cum Λ (fun s => k s (Z ω)) (Y ω) * b (Z ω) := by
    intro ω; unfold cum; rw [← integral_mul_const]
    refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
    show atRisk t (Y ω) * (k t (Z ω) * b (Z ω)) = atRisk t (Y ω) * k t (Z ω) * b (Z ω)
    ring
  have split : ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * b (Z ω) ∂P
      = ∫ ω, D ω * (k (Y ω) (Z ω) * b (Z ω)) ∂P
        - ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω) * b (Z ω)) (Y ω) ∂P := by
    rw [← integral_sub (h.isBM_D.mul ((h.isBM_dir hk h.Y_meas).mul hbZ)).integrable
      (h.isBM_exp.mul (h.isBM_cum hH h.Y_meas)).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show martFun Λ θ k (Y ω) (D ω) (Z ω) * b (Z ω)
      = D ω * (k (Y ω) (Z ω) * b (Z ω))
        - Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω) * b (Z ω)) (Y ω)
    rw [e1 ω]; unfold martFun; ring
  rw [split, hcomp, sub_self]

theorem effScore_cov (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {b : ℝ → ℝ}
    (hb : TimeDir b) : ∫ ω, effScore P Λ θ Y D Z ω * b (Z ω) ∂P = 0 := by
  have hbZ : IsBM (fun ω => b (Z ω)) := hb.isBM.comp h.Z_meas
  have split : ∫ ω, effScore P Λ θ Y D Z ω * b (Z ω) ∂P
      = ∫ ω, ellDot Λ θ Y D Z ω * b (Z ω) ∂P
        - ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * b (Z ω) ∂P := by
    rw [← integral_sub (h.isBM_ellDot.mul hbZ).integrable
      ((h.isBM_scoreOp h.aStar_timeDir).mul hbZ).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show effScore P Λ θ Y D Z ω * b (Z ω)
      = ellDot Λ θ Y D Z ω * b (Z ω) - scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * b (Z ω)
    unfold effScore; ring
  have c1 : ∫ ω, ellDot Λ θ Y D Z ω * b (Z ω) ∂P = 0 := h.mart_cov (mart_id K) hb
  have c2 : ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * b (Z ω) ∂P = 0 :=
    h.mart_cov h.aStar_timeDir.mart hb
  rw [split, c1, c2, sub_zero]

/-! ## §5 The L² layer: candidates, the declared tangent space, the EIF -/

/-- A martingale-integral score as a StatLean candidate (`E[M_k] = 0` is `mart_mean_zero`). -/
def martC (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (k : ℝ → ℝ → ℝ)
    (hk : MartDir K k) : CandidateIF P where
  raw := fun ω => martFun Λ θ k (Y ω) (D ω) (Z ω)
  memLp2 := (h.isBM_mart hk).memLp
  mean_zero := h.mart_mean_zero hk

/-- A covariate score `b(Z) − E b(Z)`. -/
def covC (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (b : ℝ → ℝ)
    (hb : TimeDir b) : CandidateIF P where
  raw := fun ω => b (Z ω) - ∫ ω', b (Z ω') ∂P
  memLp2 := ((hb.isBM.comp h.Z_meas).sub (IsBM.const _)).memLp
  mean_zero := by
    rw [integral_sub (hb.isBM.comp h.Z_meas).integrable (integrable_const _), integral_const]
    simp [Measure.real]

/-- **The candidate** `φ = Ĩ⁻¹ ℓ̃`. -/
def eifC (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] : CandidateIF P where
  raw := eifRaw P Λ θ Y D Z
  memLp2 := (isBM_div_const h.isBM_effScore _).memLp
  mean_zero := by
    show ∫ ω, effScore P Λ θ Y D Z ω / effInfo P Λ θ Y Z ∂P = 0
    rw [integral_div, h.effScore_mean_zero, zero_div]

/-- The θ-score `ℓ̇` as an element of `L²₀(P)`. -/
def thetaGen (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] : ↥(L2ZeroMean P) :=
  (h.martC (fun _ z => z) (mart_id K)).toL2ZeroMean

/-- The nuisance scores: the baseline-hazard scores `B a` (`a` bounded measurable) and the
covariate scores `b(Z) − E b(Z)` (`b` bounded measurable). -/
def nuisGen (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] : Set ↥(L2ZeroMean P) :=
  {x | (∃ (a : ℝ → ℝ) (ha : TimeDir a), x = (h.martC (fun s _ => a s) ha.mart).toL2ZeroMean)
    ∨ (∃ (b : ℝ → ℝ) (hb : TimeDir b), x = (h.covC b hb).toL2ZeroMean)}

/-- **The declared tangent space** `T = span({ℓ̇} ∪ {B a} ∪ {b(Z) − E b(Z)})` (the Cox model
with the censoring law held fixed; the censoring scores are added in §10 and §11). -/
def tangent (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    Submodule ℝ ↥(L2ZeroMean P) :=
  Submodule.span ℝ (insert h.thetaGen h.nuisGen)

theorem thetaGen_mem (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    h.thetaGen ∈ h.tangent :=
  Submodule.subset_span (Set.mem_insert _ _)

theorem nuisGen_mem (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {x : ↥(L2ZeroMean P)} (hx : x ∈ h.nuisGen) : x ∈ h.tangent :=
  Submodule.subset_span (Set.mem_insert_of_mem _ hx)

theorem inner_eif_mart (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {k : ℝ → ℝ → ℝ} (hk : MartDir K k) :
    ⟪h.eifC.toL2ZeroMean, (h.martC k hk).toL2ZeroMean⟫_ℝ
      = (∫ ω, effScore P Λ θ Y D Z ω * martFun Λ θ k (Y ω) (D ω) (Z ω) ∂P)
          / effInfo P Λ θ Y Z := by
  rw [inner_candidate, ← integral_div]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  show eifRaw P Λ θ Y D Z ω * martFun Λ θ k (Y ω) (D ω) (Z ω)
    = effScore P Λ θ Y D Z ω * martFun Λ θ k (Y ω) (D ω) (Z ω) / effInfo P Λ θ Y Z
  unfold eifRaw; ring

/-- `⟪φ, ℓ̇⟫ = 1`. -/
theorem inner_eif_theta (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    ⟪h.eifC.toL2ZeroMean, h.thetaGen⟫_ℝ = 1 := by
  rw [thetaGen, h.inner_eif_mart (mart_id K)]
  have e : ∫ ω, effScore P Λ θ Y D Z ω * martFun Λ θ (fun _ z => z) (Y ω) (D ω) (Z ω) ∂P
      = effInfo P Λ θ Y Z := h.effScore_ellDot
  rw [e, div_self h.info_ne]

/-- `⟪φ, B a⟫ = 0`. -/
theorem inner_eif_scoreOp (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {a : ℝ → ℝ} (ha : TimeDir a) :
    ⟪h.eifC.toL2ZeroMean, (h.martC (fun s _ => a s) ha.mart).toL2ZeroMean⟫_ℝ = 0 := by
  rw [h.inner_eif_mart ha.mart]
  have e : ∫ ω, effScore P Λ θ Y D Z ω * martFun Λ θ (fun s _ => a s) (Y ω) (D ω) (Z ω) ∂P
      = 0 := h.effScore_orth ha
  rw [e, zero_div]

/-- `⟪φ, b(Z) − E b(Z)⟫ = 0`. -/
theorem inner_eif_cov (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {b : ℝ → ℝ} (hb : TimeDir b) :
    ⟪h.eifC.toL2ZeroMean, (h.covC b hb).toL2ZeroMean⟫_ℝ = 0 := by
  rw [inner_candidate]
  have hbZ : IsBM (fun ω => b (Z ω)) := hb.isBM.comp h.Z_meas
  have e : ∫ ω, h.eifC.raw ω * (h.covC b hb).raw ω ∂P
      = (∫ ω, effScore P Λ θ Y D Z ω * b (Z ω) ∂P
          - (∫ ω', b (Z ω') ∂P) * ∫ ω, effScore P Λ θ Y D Z ω ∂P) / effInfo P Λ θ Y Z := by
    rw [← integral_const_mul, ← integral_sub (h.isBM_effScore.mul hbZ).integrable
      (h.isBM_effScore.integrable.const_mul _), ← integral_div]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show eifRaw P Λ θ Y D Z ω * (b (Z ω) - ∫ ω', b (Z ω') ∂P)
      = (effScore P Λ θ Y D Z ω * b (Z ω) - (∫ ω', b (Z ω') ∂P) * effScore P Λ θ Y D Z ω)
          / effInfo P Λ θ Y Z
    unfold eifRaw; ring
  rw [e, h.effScore_cov hb, h.effScore_mean_zero]
  simp

/-- The candidate as a vector: `φ = Ĩ⁻¹ (ℓ̇ − B a*)` in `L²₀(P)`. -/
theorem eif_eq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    h.eifC.toL2ZeroMean = (effInfo P Λ θ Y Z)⁻¹ • (h.thetaGen
      - (h.martC (fun s _ => aStar P θ Y Z s) h.aStar_timeDir.mart).toL2ZeroMean) := by
  apply Subtype.ext
  set x := h.martC (fun _ z => z) (mart_id K) with hx
  set y := h.martC (fun s _ => aStar P θ Y Z s) h.aStar_timeDir.mart with hy
  have hl : ((h.eifC.toL2ZeroMean : ↥(L2ZeroMean P)) : Lp ℝ 2 P)
      = h.eifC.memLp2.toLp h.eifC.raw := rfl
  have hr : (((effInfo P Λ θ Y Z)⁻¹ • (h.thetaGen - y.toL2ZeroMean) : ↥(L2ZeroMean P))
        : Lp ℝ 2 P)
      = (effInfo P Λ θ Y Z)⁻¹ • (x.memLp2.toLp x.raw - y.memLp2.toLp y.raw) := rfl
  rw [hl, hr]
  apply Lp.ext
  have h1 := h.eifC.memLp2.coeFn_toLp
  have h2 := x.memLp2.coeFn_toLp
  have h3 := y.memLp2.coeFn_toLp
  have h4 := Lp.coeFn_smul (effInfo P Λ θ Y Z)⁻¹ (x.memLp2.toLp x.raw - y.memLp2.toLp y.raw)
  have h5 := Lp.coeFn_sub (x.memLp2.toLp x.raw) (y.memLp2.toLp y.raw)
  filter_upwards [h1, h2, h3, h4, h5] with ω e1 e2 e3 e4 e5
  rw [e1, e4]
  simp only [Pi.smul_apply, smul_eq_mul]
  rw [e5, Pi.sub_apply, e2, e3]
  show eifRaw P Λ θ Y D Z ω = (effInfo P Λ θ Y Z)⁻¹
    * (martFun Λ θ (fun _ z => z) (Y ω) (D ω) (Z ω)
      - martFun Λ θ (fun s _ => aStar P θ Y Z s) (Y ω) (D ω) (Z ω))
  unfold eifRaw effScore ellDot scoreOp
  ring

/-- **TANGENT MEMBERSHIP**: `φ ∈ T`. -/
theorem eif_mem (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    h.eifC.toL2ZeroMean ∈ h.tangent := by
  rw [h.eif_eq]
  exact Submodule.smul_mem _ _ (Submodule.sub_mem _ h.thetaGen_mem
    (h.nuisGen_mem (Or.inl ⟨_, h.aStar_timeDir, rfl⟩)))

/-- **REPRESENTATION**: for every continuous linear `dψ` on `T` with `dψ(ℓ̇) = 1` and
`dψ = 0` on every nuisance score (the derivative of `ψ(P_{θ,Λ,…}) = θ` along the declared
submodels), `⟪φ, g⟫ = dψ g` for all `g ∈ T`. -/
theorem eif_represents (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    (dψ : ↥h.tangent →L[ℝ] ℝ) (h1 : dψ ⟨h.thetaGen, h.thetaGen_mem⟩ = 1)
    (h0 : ∀ x (hx : x ∈ h.nuisGen), dψ ⟨x, h.nuisGen_mem hx⟩ = 0) :
    ∀ g : ↥h.tangent, ⟪h.eifC.toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ = dψ g := by
  rintro ⟨g, hg⟩
  induction hg using Submodule.span_induction with
  | mem x hx =>
    show ⟪h.eifC.toL2ZeroMean, x⟫_ℝ = dψ ⟨x, _⟩
    rcases hx with hx | hx
    · subst hx; rw [h.inner_eif_theta]; exact h1.symm
    · rcases hx with ⟨a, ha, rfl⟩ | ⟨b, hb, rfl⟩
      · rw [h.inner_eif_scoreOp ha]; exact (h0 _ (Or.inl ⟨a, ha, rfl⟩)).symm
      · rw [h.inner_eif_cov hb]; exact (h0 _ (Or.inr ⟨b, hb, rfl⟩)).symm
  | zero =>
    show ⟪h.eifC.toL2ZeroMean, (0 : ↥(L2ZeroMean P))⟫_ℝ = dψ (0 : ↥h.tangent)
    have e : ⟪h.eifC.toL2ZeroMean, (0 : ↥(L2ZeroMean P))⟫_ℝ = 0 := inner_zero_right _
    rw [e, map_zero]
  | add x y hx hy ihx ihy =>
    have ihx' : ⟪h.eifC.toL2ZeroMean, x⟫_ℝ = dψ ⟨x, hx⟩ := ihx
    have ihy' : ⟪h.eifC.toL2ZeroMean, y⟫_ℝ = dψ ⟨y, hy⟩ := ihy
    show ⟪h.eifC.toL2ZeroMean, x + y⟫_ℝ = dψ (⟨x, hx⟩ + ⟨y, hy⟩)
    have e : ⟪h.eifC.toL2ZeroMean, x + y⟫_ℝ
        = ⟪h.eifC.toL2ZeroMean, x⟫_ℝ + ⟪h.eifC.toL2ZeroMean, y⟫_ℝ := inner_add_right _ _ _
    rw [e, ihx', ihy', map_add]
  | smul c x hx ihx =>
    have ihx' : ⟪h.eifC.toL2ZeroMean, x⟫_ℝ = dψ ⟨x, hx⟩ := ihx
    show ⟪h.eifC.toL2ZeroMean, c • x⟫_ℝ = dψ (c • ⟨x, hx⟩)
    have e : ⟪h.eifC.toL2ZeroMean, c • x⟫_ℝ = c * ⟪h.eifC.toL2ZeroMean, x⟫_ℝ :=
      real_inner_smul_right h.eifC.toL2ZeroMean x c
    rw [e, ihx', map_smul, smul_eq_mul]

/-- **HEADLINE.** Under `CoxScoreLawPW`, `φ = Ĩ⁻¹ (ℓ̇ − B a*)`, `a* = L₁/L₀`, is the efficient
influence function relative to the declared tangent space `T` and ANY derivative `dψ` that
is the θ-coordinate (`dψ ℓ̇ = 1`, `dψ = 0` on the nuisance scores). -/
theorem cox_score_operator_isEIF (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    (dψ : ↥h.tangent →L[ℝ] ℝ) (h1 : dψ ⟨h.thetaGen, h.thetaGen_mem⟩ = 1)
    (h0 : ∀ x (hx : x ∈ h.nuisGen), dψ ⟨x, h.nuisGen_mem hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P h.tangent dψ h.eifC.toL2ZeroMean :=
  EIF.candidate_isEIF_of_membership (h.eif_represents dψ h1 h0) h.eif_mem

/-- The θ-coordinate EXISTS as a continuous linear functional on `T` (so the derivative
hypotheses of the headline are satisfiable; this needs `Ĩ ≠ 0`). -/
theorem exists_thetaCoord (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    ∃ dψ : ↥h.tangent →L[ℝ] ℝ, dψ ⟨h.thetaGen, h.thetaGen_mem⟩ = 1 ∧
      ∀ x (hx : x ∈ h.nuisGen), dψ ⟨x, h.nuisGen_mem hx⟩ = 0 := by
  refine ⟨(innerSL ℝ h.eifC.toL2ZeroMean).comp h.tangent.subtypeL, ?_, ?_⟩
  · simp only [ContinuousLinearMap.coe_comp', Function.comp_apply, innerSL_apply_apply]
    exact h.inner_eif_theta
  · intro x hx
    simp only [ContinuousLinearMap.coe_comp', Function.comp_apply, innerSL_apply_apply]
    rcases hx with ⟨a, ha, rfl⟩ | ⟨b, hb, rfl⟩
    · exact h.inner_eif_scoreOp ha
    · exact h.inner_eif_cov hb

/-- ... and it is UNIQUE: the generator values determine `dψ` on `T`. -/
theorem thetaCoord_unique (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    (dψ₁ dψ₂ : ↥h.tangent →L[ℝ] ℝ)
    (h₁ : dψ₁ ⟨h.thetaGen, h.thetaGen_mem⟩ = 1)
    (h₀ : ∀ x (hx : x ∈ h.nuisGen), dψ₁ ⟨x, h.nuisGen_mem hx⟩ = 0)
    (h₂ : dψ₂ ⟨h.thetaGen, h.thetaGen_mem⟩ = 1)
    (h₀' : ∀ x (hx : x ∈ h.nuisGen), dψ₂ ⟨x, h.nuisGen_mem hx⟩ = 0) : dψ₁ = dψ₂ :=
  ContinuousLinearMap.ext fun g =>
    (h.eif_represents dψ₁ h₁ h₀ g).symm.trans (h.eif_represents dψ₂ h₂ h₀' g)

/-! ## §6 Audit-grade facts about the projection -/

/-- `L₀ a* = L₁` at every time (the normal equation, pointwise in `t`). -/
theorem L0_mul_aStar (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (t : ℝ) :
    riskMom P θ Y Z 0 t * aStar P θ Y Z t = riskMom P θ Y Z 1 t := by
  unfold aStar
  by_cases h0 : riskMom P θ Y Z 0 t = 0
  · rw [h0, div_zero, mul_zero]; exact (h.riskMom_one_eq_zero h0).symm
  · field_simp

/-- The residual pairing for an ARBITRARY direction `a`:
`⟨ℓ̇ − B a, B b⟩ = ∫ b (L₁ − L₀ a) dΛ` (adjoint pairing + `B* ℓ̇ = L₁` + `B* B = L₀ ·`). -/
theorem resid_pairing (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {a b : ℝ → ℝ}
    (ha : TimeDir a) (hb : TimeDir b) :
    ∫ ω, (ellDot Λ θ Y D Z ω - scoreOp Λ θ Y D Z a ω) * scoreOp Λ θ Y D Z b ω ∂P
      = ∫ t, b t * (riskMom P θ Y Z 1 t - riskMom P θ Y Z 0 t * a t) ∂Λ := by
  haveI := h.Λ_finite
  have e1 : ∫ ω, scoreOp Λ θ Y D Z b ω * ellDot Λ θ Y D Z ω ∂P
      = ∫ t, b t * adjointOp P θ Y D Z (fun y d z => martFun Λ θ (fun _ z => z) y d z) t ∂Λ :=
    h.pairing hb (h.obsDir_mart (mart_id K))
  have e2 : ∫ ω, scoreOp Λ θ Y D Z b ω * scoreOp Λ θ Y D Z a ω ∂P
      = ∫ t, b t * adjointOp P θ Y D Z (fun y d z => martFun Λ θ (fun s _ => a s) y d z) t ∂Λ :=
    h.pairing hb (h.obsDir_mart ha.mart)
  have split : ∫ ω, (ellDot Λ θ Y D Z ω - scoreOp Λ θ Y D Z a ω) * scoreOp Λ θ Y D Z b ω ∂P
      = ∫ ω, scoreOp Λ θ Y D Z b ω * ellDot Λ θ Y D Z ω ∂P
        - ∫ ω, scoreOp Λ θ Y D Z b ω * scoreOp Λ θ Y D Z a ω ∂P := by
    rw [← integral_sub ((h.isBM_scoreOp hb).mul h.isBM_ellDot).integrable
      ((h.isBM_scoreOp hb).mul (h.isBM_scoreOp ha)).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show (ellDot Λ θ Y D Z ω - scoreOp Λ θ Y D Z a ω) * scoreOp Λ θ Y D Z b ω
      = scoreOp Λ θ Y D Z b ω * ellDot Λ θ Y D Z ω
        - scoreOp Λ θ Y D Z b ω * scoreOp Λ θ Y D Z a ω
    ring
  rw [split, e1, e2]
  simp_rw [h.adjoint_ellDot, h.adjoint_scoreOp ha]
  rw [← integral_sub (hb.isBM.mul (h.isBM_riskMom 1)).integrable
    (hb.isBM.mul ((h.isBM_riskMom 0).mul ha.isBM)).integrable]
  congr 1; funext t; ring

/-- **The normal equation characterises the projection**: `ℓ̇ − B a ⊥ {B b}` iff
`L₀ a = L₁` `Λ`-a.e. Every "wrong operator", sign flip or dropped projection whose direction
violates this on a `Λ`-positive set fails orthogonality. -/
theorem orth_iff (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {a : ℝ → ℝ}
    (ha : TimeDir a) :
    (∀ b, TimeDir b →
      ∫ ω, (ellDot Λ θ Y D Z ω - scoreOp Λ θ Y D Z a ω) * scoreOp Λ θ Y D Z b ω ∂P = 0)
      ↔ ∀ᵐ t ∂Λ, riskMom P θ Y Z 0 t * a t = riskMom P θ Y Z 1 t := by
  haveI := h.Λ_finite
  constructor
  · intro H
    set r : ℝ → ℝ := fun t => riskMom P θ Y Z 1 t - riskMom P θ Y Z 0 t * a t with hr
    have hrd : IsBM r := (h.isBM_riskMom 1).sub ((h.isBM_riskMom 0).mul ha.isBM)
    have h0 := H r hrd
    rw [h.resid_pairing ha hrd] at h0
    have h0' : ∫ t, r t * r t ∂Λ = 0 := h0
    have hsq := (integral_eq_zero_iff_of_nonneg (fun t => mul_self_nonneg (r t))
      (hrd.mul hrd).integrable).mp h0'
    filter_upwards [hsq] with t ht
    have ht' : r t * r t = 0 := ht
    have : r t = 0 := mul_self_eq_zero.mp ht'
    simp only [hr] at this
    linarith
  · intro H b hb
    rw [h.resid_pairing ha hb]
    refine integral_eq_zero_of_ae ?_
    filter_upwards [H] with t ht
    show b t * (riskMom P θ Y Z 1 t - riskMom P θ Y Z 0 t * a t) = 0
    rw [ht, sub_self, mul_zero]

/-- The score operator is linear in the direction. -/
theorem scoreOp_sub (h : CoxScoreLawPW P Y D Z θ K Λ) {a b : ℝ → ℝ} (ha : TimeDir a)
    (hb : TimeDir b) (ω : Ω) :
    scoreOp Λ θ Y D Z a ω - scoreOp Λ θ Y D Z b ω
      = scoreOp Λ θ Y D Z (fun t => a t - b t) ω := by
  haveI := h.Λ_finite
  show D ω * a (Y ω) - Real.exp (θ * Z ω) * cum Λ a (Y ω)
      - (D ω * b (Y ω) - Real.exp (θ * Z ω) * cum Λ b (Y ω))
    = D ω * (a (Y ω) - b (Y ω)) - Real.exp (θ * Z ω) * cum Λ (fun t => a t - b t) (Y ω)
  rw [cum_sub Λ ha.isBM hb.isBM]
  ring

/-- **Uniqueness of the projection** ("invertibility of `B*B` on the range of `B`"): any bounded
direction solving the normal equation `Λ`-a.e. gives the same nuisance projection `B a = B a*`
`P`-a.s. -/
theorem projection_unique (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {a : ℝ → ℝ} (ha : TimeDir a) (hne : ∀ᵐ t ∂Λ, riskMom P θ Y Z 0 t * a t = riskMom P θ Y Z 1 t) :
    (fun ω => scoreOp Λ θ Y D Z a ω) =ᵐ[P] fun ω => scoreOp Λ θ Y D Z (aStar P θ Y Z) ω := by
  haveI := h.Λ_finite
  set d : ℝ → ℝ := fun t => a t - aStar P θ Y Z t with hd
  have hdd : IsBM d := ha.isBM.sub h.aStar_timeDir.isBM
  have hsq : ∫ ω, scoreOp Λ θ Y D Z d ω * scoreOp Λ θ Y D Z d ω ∂P
      = ∫ t, ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * d t * d t ∂P ∂Λ :=
    h.mart_inner (TimeDir.mart hdd) (TimeDir.mart hdd)
  have hzero : ∫ ω, scoreOp Λ θ Y D Z d ω * scoreOp Λ θ Y D Z d ω ∂P = 0 := by
    rw [hsq]
    refine integral_eq_zero_of_ae ?_
    filter_upwards [hne] with t ht
    show ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * d t * d t ∂P = 0
    have hL : riskMom P θ Y Z 0 t * d t = 0 := by
      simp only [hd]; rw [mul_sub, ht, h.L0_mul_aStar t, sub_self]
    have : ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * d t * d t ∂P
        = d t * (riskMom P θ Y Z 0 t * d t) := by
      unfold riskMom
      rw [← integral_mul_const, ← integral_const_mul]
      congr 1; funext ω; ring
    rw [this, hL, mul_zero]
  have hBd : IsBM (fun ω => scoreOp Λ θ Y D Z d ω) := h.isBM_scoreOp hdd
  have hae := (integral_eq_zero_iff_of_nonneg (fun ω => mul_self_nonneg _)
    (hBd.mul hBd).integrable).mp hzero
  filter_upwards [hae] with ω hω
  have h1 : scoreOp Λ θ Y D Z d ω * scoreOp Λ θ Y D Z d ω = 0 := hω
  have h2 : scoreOp Λ θ Y D Z d ω = 0 := mul_self_eq_zero.mp h1
  have h3 := h.scoreOp_sub ha h.aStar_timeDir ω
  show scoreOp Λ θ Y D Z a ω = scoreOp Λ θ Y D Z (aStar P θ Y Z) ω
  have : scoreOp Λ θ Y D Z (fun t => a t - aStar P θ Y Z t) ω = 0 := h2
  linarith

/-- The size of the nuisance projection: `‖B a*‖² = ∫ L₁²/L₀ dΛ` (so `B a* ≠ 0` iff `L₁ ≠ 0`
on a `Λ`-positive set: the projection is genuinely nonzero exactly then). -/
theorem projection_sq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * scoreOp Λ θ Y D Z (aStar P θ Y Z) ω ∂P
      = ∫ t, aStar P θ Y Z t * riskMom P θ Y Z 1 t ∂Λ := by
  have hsq : ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * scoreOp Λ θ Y D Z (aStar P θ Y Z) ω ∂P
      = ∫ t, ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * aStar P θ Y Z t * aStar P θ Y Z t ∂P ∂Λ :=
    h.mart_inner h.aStar_timeDir.mart h.aStar_timeDir.mart
  rw [hsq]
  refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
  show ∫ ω, Real.exp (θ * Z ω) * atRisk t (Y ω) * aStar P θ Y Z t * aStar P θ Y Z t ∂P
    = aStar P θ Y Z t * riskMom P θ Y Z 1 t
  rw [← h.L0_mul_aStar t]
  unfold riskMom
  rw [← integral_mul_const, ← integral_const_mul]
  congr 1; funext ω; ring

/-! ## §7 Binding: the registered symbols, the model declarations, the printed candidate -/

/-- `L₀(t) = 0` forces `P(Y ≥ t) = 0` (the risk score is bounded below). -/
theorem atRisk_integral_eq_zero (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {t : ℝ} (ht : riskMom P θ Y Z 0 t = 0) : ∫ ω, atRisk t (Y ω) ∂P = 0 := by
  have hle : ∫ ω, atRisk t (Y ω) ∂P ≤ Real.exp (|θ| * K) * riskMom P θ Y Z 0 t := by
    unfold riskMom
    rw [← integral_const_mul]
    refine integral_mono (isBM_atRisk measurable_const h.Y_meas).integrable
      ((h.riskMom_integrable 0 t).const_mul _) fun ω => ?_
    show atRisk t (Y ω) ≤ Real.exp (|θ| * K) * (atRisk t (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω))
    rw [pow_zero, mul_one]
    have h1 := one_le_exp_mul_exp θ (h.Z_bdd ω)
    have h2 := atRisk_nonneg t (Y ω)
    calc atRisk t (Y ω) = atRisk t (Y ω) * 1 := (mul_one _).symm
      _ ≤ atRisk t (Y ω) * (Real.exp (|θ| * K) * Real.exp (θ * Z ω)) :=
          mul_le_mul_of_nonneg_left h1 h2
      _ = Real.exp (|θ| * K) * (atRisk t (Y ω) * Real.exp (θ * Z ω)) := by ring
  rw [ht, mul_zero] at hle
  exact le_antisymm hle (integral_nonneg fun ω => atRisk_nonneg _ _)

/-- For `P`-a.e. observation, `L₀ ≠ 0` at `Λ`-a.e. time at which it is at risk. -/
theorem ae_riskSet_pos (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    ∀ᵐ ω ∂P, ∀ᵐ t ∂Λ, atRisk t (Y ω) ≠ 0 → riskMom P θ Y Z 0 t ≠ 0 := by
  haveI := h.Λ_finite
  set N : ℝ → ℝ := fun t => if riskMom P θ Y Z 0 t = 0 then 1 else 0 with hN
  have hNm : Measurable N :=
    Measurable.ite (measurableSet_eq_fun (h.measurable_riskMom 0) measurable_const)
      measurable_const measurable_const
  have hNnn : ∀ t, 0 ≤ N t := fun t => by simp only [hN]; split_ifs <;> norm_num
  have hNle : ∀ t, |N t| ≤ 1 := fun t => by simp only [hN]; split_ifs <;> norm_num
  have hNd : TimeDir N := ⟨hNm, 1, hNle⟩
  have hF : IsBM (fun ω => cum Λ (fun s => N s) (Y ω)) := h.isBM_cum hNd.mart h.Y_meas
  have hint : Integrable (Function.uncurry fun (ω : Ω) (t : ℝ) => atRisk t (Y ω) * N t)
      (P.prod Λ) :=
    ((isBM_atRisk measurable_snd (h.Y_meas.comp measurable_fst)).mul
      (hNd.isBM.comp measurable_snd)).integrable
  have hF0 : ∫ ω, cum Λ (fun s => N s) (Y ω) ∂P = 0 := by
    unfold cum
    rw [integral_integral_swap hint]
    refine integral_eq_zero_of_ae (Filter.Eventually.of_forall fun t => ?_)
    show ∫ ω, atRisk t (Y ω) * N t ∂P = 0
    by_cases ht : riskMom P θ Y Z 0 t = 0
    · rw [integral_mul_const, h.atRisk_integral_eq_zero ht, zero_mul]
    · have : N t = 0 := by simp only [hN, ht, if_false]
      rw [this]; simp
  have hcum_nn : ∀ ω, 0 ≤ cum Λ (fun s => N s) (Y ω) := fun ω =>
    integral_nonneg fun t => mul_nonneg (atRisk_nonneg _ _) (hNnn t)
  have hae := (integral_eq_zero_iff_of_nonneg hcum_nn hF.integrable).mp hF0
  filter_upwards [hae] with ω hω
  have hω' : ∫ t, atRisk t (Y ω) * N t ∂Λ = 0 := hω
  have hzero := (integral_eq_zero_iff_of_nonneg
    (fun t => mul_nonneg (atRisk_nonneg _ _) (hNnn t))
    (integrable_atRisk_mul Λ hNd.isBM (Y ω))).mp hω'
  filter_upwards [hzero] with t ht hat hL
  have h1 : atRisk t (Y ω) * N t = 0 := ht
  have h2 : N t = 1 := by simp only [hN, hL, if_true]
  rw [h2, mul_one] at h1
  exact hat h1

end CoxScoreLawPW

/-- **The registered symbols** of the score-operator route, each equal to its definition: `L_k(s, θ)` the closed
risk-set moments at the true `θ` (the manifest's `nuisance_functions`), `Lam` the cumulative
baseline hazard `Λ([0, y])` (the code's `Lambda`), and `Λ` (the code's `dLambda`) lives on
`[0, ∞)`. -/
structure Registered {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (Y Z : Ω → ℝ) (θ : ℝ)
    (Λ : Measure ℝ) (L0 L1 L2 : ℝ → ℝ → ℝ) (Lam : ℝ → ℝ) : Prop where
  L0_def : ∀ s, L0 s θ = ∫ ω, atRisk s (Y ω) * Real.exp (θ * Z ω) ∂P
  L1_def : ∀ s, L1 s θ = ∫ ω, atRisk s (Y ω) * Z ω * Real.exp (θ * Z ω) ∂P
  L2_def : ∀ s, L2 s θ = ∫ ω, atRisk s (Y ω) * Z ω ^ 2 * Real.exp (θ * Z ω) ∂P
  Lam_def : ∀ y, Lam y = Λ.real (Set.Icc 0 y)
  origin : Λ (Set.Iio 0) = 0

/-- The candidate EXACTLY as the derivation prints it (baseline `raw_output`), rendered with
the registered symbols and the Stieltjes integrals against `Λ` on `[0, Y]` and `[0, ∞)`:
`(ΔZ − Δ L₁(Y)/L₀(Y) + ∫_{[0,Y]} (−Z L₀ + L₁) e^{Zθ}/L₀ dΛ) / ∫_{[0,∞)} (L₀L₂ − L₁²)/L₀ dΛ`. -/
def printedRaw (Λ : Measure ℝ) (θ : ℝ) (Y D Z : Ω → ℝ) (L0 L1 L2 : ℝ → ℝ → ℝ) (ω : Ω) : ℝ :=
  (D ω * Z ω - D ω * L1 (Y ω) θ / L0 (Y ω) θ
    + ∫ t in Set.Icc 0 (Y ω), (-(Z ω) * L0 t θ + L1 t θ) * Real.exp (Z ω * θ) / L0 t θ ∂Λ)
  / ∫ t in Set.Ici 0, (L0 t θ * L2 t θ - L1 t θ ^ 2) / L0 t θ ∂Λ

namespace Registered

variable {L0 L1 L2 : ℝ → ℝ → ℝ} {Lam : ℝ → ℝ}

theorem L0_eq (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (s : ℝ) :
    L0 s θ = riskMom P θ Y Z 0 s := by
  rw [r.L0_def]; unfold riskMom; simp only [pow_zero, mul_one]

theorem L1_eq (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (s : ℝ) :
    L1 s θ = riskMom P θ Y Z 1 s := by
  rw [r.L1_def]; unfold riskMom; simp only [pow_one]

theorem L2_eq (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (s : ℝ) :
    L2 s θ = riskMom P θ Y Z 2 s := by
  rw [r.L2_def]; rfl

theorem ae_nonneg (r : Registered P Y Z θ Λ L0 L1 L2 Lam) : ∀ᵐ t ∂Λ, 0 ≤ t := by
  rw [ae_iff]
  have e : {t : ℝ | ¬ 0 ≤ t} = Set.Iio 0 := by ext t; simp [not_le]
  rw [e]; exact r.origin

theorem setIntegral_Icc_eq_cum (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (a : ℝ → ℝ) (y : ℝ) :
    ∫ t in Set.Icc 0 y, a t ∂Λ = cum Λ a y := by
  rw [← integral_indicator measurableSet_Icc]
  unfold cum
  refine integral_congr_ae ?_
  filter_upwards [r.ae_nonneg] with t ht
  by_cases hty : t ≤ y
  · rw [Set.indicator_of_mem (show t ∈ Set.Icc 0 y from ⟨ht, hty⟩), atRisk_of_le hty, one_mul]
  · rw [Set.indicator_of_notMem (show t ∉ Set.Icc 0 y from fun hm => hty hm.2),
      atRisk_of_lt (not_le.mp hty), zero_mul]

theorem setIntegral_Ici_eq (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (f : ℝ → ℝ) :
    ∫ t in Set.Ici 0, f t ∂Λ = ∫ t, f t ∂Λ := by
  rw [Measure.restrict_eq_self_of_ae_mem (s := Set.Ici 0) r.ae_nonneg]

theorem Lam_eq (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (y : ℝ) :
    Lam y = cum Λ (fun _ => 1) y := by
  rw [r.Lam_def, ← r.setIntegral_Icc_eq_cum, setIntegral_const, smul_eq_mul, mul_one]

/-- The prelude's `ℓ̇` IS the code's declared ordinary score `score_expr = Δ Z − Z e^{θZ} Λ(Y)`. -/
theorem ellDot_code (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (ω : Ω) :
    ellDot Λ θ Y D Z ω = D ω * Z ω - Z ω * Real.exp (θ * Z ω) * Lam (Y ω) := by
  rw [r.Lam_eq]
  show D ω * Z ω - Real.exp (θ * Z ω) * cum Λ (fun _ => Z ω) (Y ω) = _
  rw [cum_const]
  ring

/-- The prelude's `B` IS the code's `CoxScoreOperator.apply`: `B a = Δ a(Y) − e^{θZ} ∫_{[0,Y]} a dΛ`. -/
theorem scoreOp_code (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (a : ℝ → ℝ) (ω : Ω) :
    scoreOp Λ θ Y D Z a ω
      = D ω * a (Y ω) - Real.exp (θ * Z ω) * ∫ t in Set.Icc 0 (Y ω), a t ∂Λ := by
  rw [r.setIntegral_Icc_eq_cum]; rfl

end Registered

namespace CoxScoreLawPW

variable {L0 L1 L2 : ℝ → ℝ → ℝ} {Lam : ℝ → ℝ}

/-- **The printed candidate equals the prelude's `φ` ALMOST SURELY** (and only a.s.: where
`L₀ = 0` inside the observed risk window Lean's `x/0 = 0` differs). -/
theorem printed_ae_eq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    (r : Registered P Y Z θ Λ L0 L1 L2 Lam) :
    printedRaw Λ θ Y D Z L0 L1 L2 =ᵐ[P] eifRaw P Λ θ Y D Z := by
  haveI := h.Λ_finite
  have hden : ∫ t in Set.Ici 0, (L0 t θ * L2 t θ - L1 t θ ^ 2) / L0 t θ ∂Λ
      = effInfo P Λ θ Y Z := by
    rw [r.setIntegral_Ici_eq]
    unfold effInfo
    simp only [r.L0_eq, r.L1_eq, r.L2_eq]
  filter_upwards [h.ae_riskSet_pos] with ω hω
  have hint1 : Integrable (fun t => atRisk t (Y ω) * aStar P θ Y Z t) Λ :=
    integrable_atRisk_mul Λ h.aStar_timeDir.isBM _
  have hint2 : Integrable (fun t => atRisk t (Y ω) * Z ω) Λ :=
    integrable_atRisk_mul Λ (IsBM.const _) _
  have hcum : ∫ t in Set.Icc 0 (Y ω), (-(Z ω) * L0 t θ + L1 t θ) * Real.exp (Z ω * θ) / L0 t θ ∂Λ
      = Real.exp (θ * Z ω) * (cum Λ (aStar P θ Y Z) (Y ω) - cum Λ (fun _ => Z ω) (Y ω)) := by
    rw [r.setIntegral_Icc_eq_cum]
    unfold cum
    rw [← integral_sub hint1 hint2, ← integral_const_mul]
    refine integral_congr_ae ?_
    filter_upwards [hω] with t ht
    show atRisk t (Y ω) * ((-(Z ω) * L0 t θ + L1 t θ) * Real.exp (Z ω * θ) / L0 t θ)
      = Real.exp (θ * Z ω) * (atRisk t (Y ω) * aStar P θ Y Z t - atRisk t (Y ω) * Z ω)
    rw [r.L0_eq, r.L1_eq, mul_comm (Z ω) θ]
    by_cases hat : atRisk t (Y ω) = 0
    · rw [hat]; ring
    · have hL := ht hat
      unfold aStar
      field_simp
      ring
  unfold printedRaw eifRaw
  rw [hden, hcum, r.L0_eq, r.L1_eq]
  congr 1
  show _ = (D ω * Z ω - Real.exp (θ * Z ω) * cum Λ (fun _ => Z ω) (Y ω))
    - (D ω * aStar P θ Y Z (Y ω) - Real.exp (θ * Z ω) * cum Λ (aStar P θ Y Z) (Y ω))
  unfold aStar
  ring

/-- The printed candidate as a StatLean candidate (`L²` and mean zero transported a.s.). -/
def printedC (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    (r : Registered P Y Z θ Λ L0 L1 L2 Lam) : CandidateIF P where
  raw := printedRaw Λ θ Y D Z L0 L1 L2
  memLp2 := h.eifC.memLp2.ae_eq (h.printed_ae_eq r).symm
  mean_zero := by
    rw [integral_congr_ae (h.printed_ae_eq r)]
    exact h.eifC.mean_zero

/-- **The certificate shape**: the PRINTED candidate is the EIF relative to `T` and the
θ-coordinate. -/
theorem printed_isEIF (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    (r : Registered P Y Z θ Λ L0 L1 L2 Lam)
    (dψ : ↥h.tangent →L[ℝ] ℝ) (h1 : dψ ⟨h.thetaGen, h.thetaGen_mem⟩ = 1)
    (h0 : ∀ x (hx : x ∈ h.nuisGen), dψ ⟨x, h.nuisGen_mem hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P h.tangent dψ (h.printedC r).toL2ZeroMean := by
  rw [CandidateIF.toL2ZeroMean_eq_of_aeEq (φ := h.printedC r) (ψ := h.eifC)
    (h.printed_ae_eq r)]
  exact h.cox_score_operator_isEIF dψ h1 h0

/-! ## §8 Reconciliation with the Cox score-root route: same observation, same
closed risk set, same target, same information -/

theorem rpow_exp_eq (θ x : ℝ) : Real.exp θ ^ x = Real.exp (θ * x) := by
  rw [Real.rpow_def_of_pos (Real.exp_pos θ), Real.log_exp]

/-- The score-root risk-set moments at `w = e^θ` ARE the `L_k` above (same closed risk set `1{T ≥ t}`). -/
theorem c01_riskMoment_eq (k : ℕ) (t : ℝ) :
    c01riskMoment P Y Z k (Real.exp θ) t = riskMom P θ Y Z k t := by
  unfold c01riskMoment riskMom
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  show Z ω ^ k * Real.exp θ ^ Z ω * c01step (Y ω - t)
    = atRisk t (Y ω) * Z ω ^ k * Real.exp (θ * Z ω)
  rw [rpow_exp_eq]
  have : c01step (Y ω - t) = atRisk t (Y ω) := by
    unfold c01step atRisk; simp only [sub_nonneg]
  rw [this]; ring

/-- `E[Z^j e^{θZ} ∫_{(−∞,Y]} k dΛ] = ∫ k L_j dΛ` (Fubini). -/
theorem fubini_riskMom (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (j : ℕ)
    {k : ℝ → ℝ} (hk : TimeDir k) :
    ∫ ω, Z ω ^ j * Real.exp (θ * Z ω) * cum Λ k (Y ω) ∂P
      = ∫ s, k s * riskMom P θ Y Z j s ∂Λ := by
  haveI := h.Λ_finite
  have hint : Integrable (Function.uncurry fun (ω : Ω) (s : ℝ) =>
      Z ω ^ j * Real.exp (θ * Z ω) * (atRisk s (Y ω) * k s)) (P.prod Λ) :=
    ((((h.isBM_Zpow j).comp measurable_fst).mul (h.isBM_exp.comp measurable_fst)).mul
      ((isBM_atRisk measurable_snd (h.Y_meas.comp measurable_fst)).mul
        (hk.isBM.comp measurable_snd))).integrable
  calc ∫ ω, Z ω ^ j * Real.exp (θ * Z ω) * cum Λ k (Y ω) ∂P
      = ∫ ω, ∫ s, Z ω ^ j * Real.exp (θ * Z ω) * (atRisk s (Y ω) * k s) ∂Λ ∂P :=
        integral_congr_ae (Filter.Eventually.of_forall fun ω => by
          show Z ω ^ j * Real.exp (θ * Z ω) * cum Λ k (Y ω) = _
          unfold cum; rw [← integral_const_mul])
    _ = ∫ s, ∫ ω, Z ω ^ j * Real.exp (θ * Z ω) * (atRisk s (Y ω) * k s) ∂P ∂Λ :=
        integral_integral_swap hint
    _ = ∫ s, k s * riskMom P θ Y Z j s ∂Λ :=
        integral_congr_ae (Filter.Eventually.of_forall fun s => by
          show ∫ ω, Z ω ^ j * Real.exp (θ * Z ω) * (atRisk s (Y ω) * k s) ∂P
            = k s * riskMom P θ Y Z j s
          unfold riskMom; rw [← integral_const_mul]
          congr 1; funext ω; ring)

/-- **Same target**: at every law of this model, `w = e^θ` solves the score-root population
partial-likelihood score equation (its `root` hypothesis holds at `w₀ = e^θ`). -/
theorem c01_root (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    c01scoreFun P Y D Z (Real.exp θ) = 0 := by
  haveI := h.Λ_finite
  have hk : MartDir K (fun s z => z - aStar P θ Y Z s) := (mart_id K).sub h.aStar_timeDir.mart
  have e1 : c01scoreFun P Y D Z (Real.exp θ) = ∫ ω, D ω * (Z ω - aStar P θ Y Z (Y ω)) ∂P := by
    unfold c01scoreFun
    simp only [c01_riskMoment_eq]
    rfl
  have hcomp : ∫ ω, D ω * (Z ω - aStar P θ Y Z (Y ω)) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun s => Z ω - aStar P θ Y Z s) (Y ω) ∂P :=
    h.compensator _ hk
  have hlin : ∀ ω, Real.exp (θ * Z ω) * cum Λ (fun s => Z ω - aStar P θ Y Z s) (Y ω)
      = Z ω ^ 1 * Real.exp (θ * Z ω) * cum Λ (fun _ => 1) (Y ω)
        - Z ω ^ 0 * Real.exp (θ * Z ω) * cum Λ (aStar P θ Y Z) (Y ω) := by
    intro ω
    rw [cum_sub Λ (IsBM.const (Z ω)) h.aStar_timeDir.isBM, cum_const]
    ring
  have hone : TimeDir (fun _ : ℝ => (1 : ℝ)) := IsBM.const 1
  have i1 : IsBM (fun ω => Z ω ^ 1 * Real.exp (θ * Z ω) * cum Λ (fun _ => 1) (Y ω)) :=
    ((h.isBM_Zpow 1).mul h.isBM_exp).mul (h.isBM_cum hone.mart h.Y_meas)
  have i2 : IsBM (fun ω => Z ω ^ 0 * Real.exp (θ * Z ω) * cum Λ (aStar P θ Y Z) (Y ω)) :=
    ((h.isBM_Zpow 0).mul h.isBM_exp).mul (h.isBM_cum h.aStar_timeDir.mart h.Y_meas)
  rw [e1, hcomp, integral_congr_ae (Filter.Eventually.of_forall hlin),
    integral_sub i1.integrable i2.integrable, h.fubini_riskMom 1 hone,
    h.fubini_riskMom 0 h.aStar_timeDir,
    ← integral_sub (hone.isBM.mul (h.isBM_riskMom 1)).integrable
      (h.aStar_timeDir.isBM.mul (h.isBM_riskMom 0)).integrable]
  refine integral_eq_zero_of_ae (Filter.Eventually.of_forall fun s => ?_)
  show 1 * riskMom P θ Y Z 1 s - aStar P θ Y Z s * riskMom P θ Y Z 0 s = 0
  rw [mul_comm (aStar P θ Y Z s), h.L0_mul_aStar s]; ring

/-- **Same information**: the score-root `I_β = E[Δ (S₂/S₀ − (S₁/S₀)²)(T)]`, built from the same
moments, IS the efficient information `∫ (L₀L₂ − L₁²)/L₀ dΛ`. -/
theorem c01_information_eq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    c01information P Y D (riskMom P θ Y Z 0) (riskMom P θ Y Z 1) (riskMom P θ Y Z 2)
      = effInfo P Λ θ Y Z := by
  haveI := h.Λ_finite
  set q : ℝ → ℝ := fun s => riskMom P θ Y Z 2 s / riskMom P θ Y Z 0 s
    - (riskMom P θ Y Z 1 s / riskMom P θ Y Z 0 s) ^ 2 with hq
  have hqb : ∀ s, |q s| ≤ K ^ 2 + K ^ 2 := by
    intro s
    simp only [hq]
    refine (abs_sub _ _).trans (add_le_add ?_ ?_)
    · by_cases h0 : riskMom P θ Y Z 0 s = 0
      · rw [h0, div_zero, abs_zero]; exact sq_nonneg K
      · have hpos : 0 < riskMom P θ Y Z 0 s :=
          lt_of_le_of_ne (riskMom_zero_nonneg s) (Ne.symm h0)
        rw [abs_div, abs_of_nonneg (riskMom_two_nonneg s), abs_of_pos hpos, div_le_iff₀ hpos]
        exact h.riskMom_two_le s
    · have ha : |aStar P θ Y Z s| ≤ |K| := h.abs_aStar_le s
      have : (riskMom P θ Y Z 1 s / riskMom P θ Y Z 0 s) ^ 2 ≤ K ^ 2 := by
        rw [← sq_abs, ← sq_abs K]
        exact pow_le_pow_left₀ (abs_nonneg _) ha 2
      rw [abs_of_nonneg (sq_nonneg _)]
      exact this
  have hqm : Measurable q :=
    ((h.measurable_riskMom 2).div (h.measurable_riskMom 0)).sub
      (((h.measurable_riskMom 1).div (h.measurable_riskMom 0)).pow_const 2)
  have hqd : TimeDir q := ⟨hqm, K ^ 2 + K ^ 2, hqb⟩
  have hcomp : ∫ ω, D ω * q (Y ω) ∂P = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun s => q s) (Y ω) ∂P :=
    h.compensator (fun s _ => q s) hqd.mart
  have hfub : ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun s => q s) (Y ω) ∂P
      = ∫ s, q s * riskMom P θ Y Z 0 s ∂Λ := by
    have := h.fubini_riskMom 0 hqd
    simp only [pow_zero, one_mul] at this
    exact this
  show ∫ ω, D ω * q (Y ω) ∂P = effInfo P Λ θ Y Z
  rw [hcomp, hfub]
  unfold effInfo
  refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
  show q s * riskMom P θ Y Z 0 s
    = (riskMom P θ Y Z 0 s * riskMom P θ Y Z 2 s - riskMom P θ Y Z 1 s ^ 2) / riskMom P θ Y Z 0 s
  by_cases h0 : riskMom P θ Y Z 0 s = 0
  · rw [h0]; simp
  · simp only [hq]; field_simp

/-- `L₀` is antitone (closed risk sets shrink). -/
theorem L0_antitone (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {s s' : ℝ}
    (hss : s ≤ s') : riskMom P θ Y Z 0 s' ≤ riskMom P θ Y Z 0 s := by
  unfold riskMom
  refine integral_mono (h.riskMom_integrable 0 s') (h.riskMom_integrable 0 s) fun ω => ?_
  show atRisk s' (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω)
    ≤ atRisk s (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω)
  rw [pow_zero, mul_one, mul_one]
  refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
  by_cases h1 : s' ≤ Y ω
  · rw [atRisk_of_le h1, atRisk_of_le (hss.trans h1)]
  · rw [atRisk_of_lt (not_le.mp h1)]; exact atRisk_nonneg _ _

/-- **The score-root compensator at the laws of this model**: under the score-root risk-set bound
`c ≤ S₀(T)` a.s., `κ(t, x) = e^{θx} ∫ 1{s ≤ t} 1{L₀(s) ≥ c} (a*(s) − x) dΛ(s)` -- the Breslow
compensator, computed from the compensator identity (C1). -/
theorem c01_kappa_eq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {c : ℝ}
    (hc : 0 < c) (hlb : ∀ᵐ ω ∂P, c ≤ riskMom P θ Y Z 0 (Y ω)) (t x : ℝ) :
    c01kappa P Y D (riskMom P θ Y Z 0) (riskMom P θ Y Z 1) (Real.exp θ) t x
      = Real.exp (θ * x) * ∫ s, atRisk s t
          * (if c ≤ riskMom P θ Y Z 0 s then aStar P θ Y Z s - x else 0) ∂Λ := by
  haveI := h.Λ_finite
  set q : ℝ → ℝ := fun s => Real.exp (θ * x) * atRisk s t
    * (if c ≤ riskMom P θ Y Z 0 s
        then riskMom P θ Y Z 1 s / riskMom P θ Y Z 0 s ^ 2 - x / riskMom P θ Y Z 0 s
        else 0) with hq
  have hqm : Measurable q := by
    refine (measurable_const.mul (measurable_atRisk.comp
      (measurable_id.prodMk measurable_const))).mul ?_
    exact Measurable.ite (measurableSet_le measurable_const (h.measurable_riskMom 0))
      (((h.measurable_riskMom 1).div ((h.measurable_riskMom 0).pow_const 2)).sub
        (measurable_const.div (h.measurable_riskMom 0))) measurable_const
  have hqb : ∀ s, |q s| ≤ Real.exp (θ * x) * ((|K| + |x|) / c) := by
    intro s
    simp only [hq]
    rw [abs_mul, abs_mul, abs_of_pos (Real.exp_pos _), abs_of_nonneg (atRisk_nonneg _ _)]
    have hA := atRisk_le_one s t
    have hE := (Real.exp_pos (θ * x)).le
    have hB : 0 ≤ (|K| + |x|) / c := by positivity
    split_ifs with hs
    · have hL0 : 0 < riskMom P θ Y Z 0 s := lt_of_lt_of_le hc hs
      have e : riskMom P θ Y Z 1 s / riskMom P θ Y Z 0 s ^ 2 - x / riskMom P θ Y Z 0 s
          = (riskMom P θ Y Z 1 s / riskMom P θ Y Z 0 s - x) / riskMom P θ Y Z 0 s := by
        field_simp
      have h1 : |riskMom P θ Y Z 1 s / riskMom P θ Y Z 0 s ^ 2 - x / riskMom P θ Y Z 0 s|
          ≤ (|K| + |x|) / c := by
        rw [e, abs_div, abs_of_pos hL0, div_le_div_iff₀ hL0 hc]
        have ha : |riskMom P θ Y Z 1 s / riskMom P θ Y Z 0 s| ≤ |K| := h.abs_aStar_le s
        calc |riskMom P θ Y Z 1 s / riskMom P θ Y Z 0 s - x| * c ≤ (|K| + |x|) * c :=
              mul_le_mul_of_nonneg_right ((abs_sub _ _).trans (add_le_add ha le_rfl)) hc.le
          _ ≤ (|K| + |x|) * riskMom P θ Y Z 0 s :=
              mul_le_mul_of_nonneg_left hs (by positivity)
      calc Real.exp (θ * x) * atRisk s t
            * |riskMom P θ Y Z 1 s / riskMom P θ Y Z 0 s ^ 2 - x / riskMom P θ Y Z 0 s|
          ≤ Real.exp (θ * x) * 1 * ((|K| + |x|) / c) :=
            mul_le_mul (mul_le_mul_of_nonneg_left hA hE) h1 (abs_nonneg _)
              (mul_nonneg hE zero_le_one)
        _ = Real.exp (θ * x) * ((|K| + |x|) / c) := by ring
    · rw [abs_zero, mul_zero]; positivity
  have hqd : TimeDir q := ⟨hqm, _, hqb⟩
  have e1 : c01kappa P Y D (riskMom P θ Y Z 0) (riskMom P θ Y Z 1) (Real.exp θ) t x
      = ∫ ω, D ω * q (Y ω) ∂P := by
    unfold c01kappa
    refine integral_congr_ae ?_
    filter_upwards [hlb] with ω hω
    show -(D ω * x * Real.exp θ ^ x * c01step (t - Y ω) / riskMom P θ Y Z 0 (Y ω))
        + D ω * Real.exp θ ^ x * riskMom P θ Y Z 1 (Y ω) * c01step (t - Y ω)
          / riskMom P θ Y Z 0 (Y ω) ^ 2 = D ω * q (Y ω)
    have hst : c01step (t - Y ω) = atRisk (Y ω) t := by
      unfold c01step atRisk; simp only [sub_nonneg]
    simp only [hq, if_pos hω, rpow_exp_eq, hst]
    ring
  have hcomp : ∫ ω, D ω * q (Y ω) ∂P = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun s => q s) (Y ω) ∂P :=
    h.compensator (fun s _ => q s) hqd.mart
  have hf := h.fubini_riskMom 0 hqd
  simp only [pow_zero, one_mul] at hf
  rw [e1, hcomp, hf, ← integral_const_mul]
  refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
  show q s * riskMom P θ Y Z 0 s = Real.exp (θ * x)
    * (atRisk s t * (if c ≤ riskMom P θ Y Z 0 s then aStar P θ Y Z s - x else 0))
  simp only [hq]
  split_ifs with hs
  · have hpos : riskMom P θ Y Z 0 s ≠ 0 := (lt_of_lt_of_le hc hs).ne'
    unfold aStar; field_simp
  · ring

/-- **The score-root `ρ = U + κ(T, X)` IS the efficient score** (a.s.), under the score-root risk-set bound. -/
theorem c01_rho_ae_eq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {c : ℝ}
    (hc : 0 < c) (hlb : ∀ᵐ ω ∂P, c ≤ riskMom P θ Y Z 0 (Y ω)) :
    (fun ω => c01rho (riskMom P θ Y Z 0) (riskMom P θ Y Z 1)
        (c01kappa P Y D (riskMom P θ Y Z 0) (riskMom P θ Y Z 1) (Real.exp θ)) Y D Z ω)
      =ᵐ[P] fun ω => effScore P Λ θ Y D Z ω := by
  haveI := h.Λ_finite
  filter_upwards [hlb] with ω hω
  show D ω * (Z ω - riskMom P θ Y Z 1 (Y ω) / riskMom P θ Y Z 0 (Y ω))
      + c01kappa P Y D (riskMom P θ Y Z 0) (riskMom P θ Y Z 1) (Real.exp θ) (Y ω) (Z ω)
    = effScore P Λ θ Y D Z ω
  rw [h.c01_kappa_eq hc hlb (Y ω) (Z ω)]
  have hint1 : Integrable (fun s => atRisk s (Y ω) * aStar P θ Y Z s) Λ :=
    integrable_atRisk_mul Λ h.aStar_timeDir.isBM _
  have hint2 : Integrable (fun s => atRisk s (Y ω) * Z ω) Λ :=
    integrable_atRisk_mul Λ (IsBM.const _) _
  have hcum : ∫ s, atRisk s (Y ω)
        * (if c ≤ riskMom P θ Y Z 0 s then aStar P θ Y Z s - Z ω else 0) ∂Λ
      = cum Λ (aStar P θ Y Z) (Y ω) - cum Λ (fun _ => Z ω) (Y ω) := by
    unfold cum
    rw [← integral_sub hint1 hint2]
    refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
    show atRisk s (Y ω) * (if c ≤ riskMom P θ Y Z 0 s then aStar P θ Y Z s - Z ω else 0)
      = atRisk s (Y ω) * aStar P θ Y Z s - atRisk s (Y ω) * Z ω
    by_cases hs : s ≤ Y ω
    · rw [if_pos (hω.trans (h.L0_antitone hs))]; ring
    · rw [atRisk_of_lt (not_le.mp hs)]; ring
  rw [hcum]
  show _ = (D ω * Z ω - Real.exp (θ * Z ω) * cum Λ (fun _ => Z ω) (Y ω))
    - (D ω * aStar P θ Y Z (Y ω) - Real.exp (θ * Z ω) * cum Λ (aStar P θ Y Z) (Y ω))
  unfold aStar
  ring

/-- **The score-root β-scale candidate `ρ/I_β` IS the candidate `ℓ̃/Ĩ`** (a.s.) at every law of the
model satisfying the score-root risk-set bound. (the Cox score-root route's `hRepr_eq_w_mul_beta`: its w-scale candidate is
`w₀ ρ/I_β`, i.e. `e^θ` times this.) -/
theorem c01_candidate_ae_eq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {c : ℝ}
    (hc : 0 < c) (hlb : ∀ᵐ ω ∂P, c ≤ riskMom P θ Y Z 0 (Y ω)) :
    (fun ω => c01rho (riskMom P θ Y Z 0) (riskMom P θ Y Z 1)
        (c01kappa P Y D (riskMom P θ Y Z 0) (riskMom P θ Y Z 1) (Real.exp θ)) Y D Z ω
        / c01information P Y D (riskMom P θ Y Z 0) (riskMom P θ Y Z 1) (riskMom P θ Y Z 2))
      =ᵐ[P] eifRaw P Λ θ Y D Z := by
  filter_upwards [h.c01_rho_ae_eq hc hlb] with ω hω
  have hω' : c01rho (riskMom P θ Y Z 0) (riskMom P θ Y Z 1)
      (c01kappa P Y D (riskMom P θ Y Z 0) (riskMom P θ Y Z 1) (Real.exp θ)) Y D Z ω
      = effScore P Λ θ Y D Z ω := hω
  show _ / _ = effScore P Λ θ Y D Z ω / effInfo P Λ θ Y Z
  rw [hω', h.c01_information_eq]

/-! ## §9 The risk-set boundary in continuous time (audit) -/

/-- **The boundary is invisible in the continuous model**: the open risk-set moments equal the
closed ones `Λ`-a.e. (they differ only at atoms of the law of `Y`, a `Λ`-null set because `Λ`
has no atoms). A wrong-boundary mutant is therefore NOT a failing mutant here; it is pinned
only structurally (by the registered definitions) and must be audited on discrete laws. -/
theorem riskMomOpen_ae_eq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (k : ℕ) :
    ∀ᵐ s ∂Λ, riskMomOpen P θ Y Z k s = riskMom P θ Y Z k s := by
  haveI := h.Λ_finite
  set g : Ω → ℝ := fun ω => |Z ω ^ k * Real.exp (θ * Z ω)| with hg
  have hgb : IsBM g := by
    obtain ⟨hm, C, hC⟩ := (h.isBM_Zpow k).mul h.isBM_exp
    have hm' : Measurable fun ω => Z ω ^ k * Real.exp (θ * Z ω) := hm
    exact ⟨continuous_abs.measurable.comp hm', C, fun ω => by
      simp only [hg, abs_abs]; exact hC ω⟩
  have hEm : Measurable fun q : Ω × ℝ => (if Y q.1 = q.2 then (1 : ℝ) else 0) :=
    Measurable.ite (measurableSet_eq_fun (h.Y_meas.comp measurable_fst) measurable_snd)
      measurable_const measurable_const
  have hEb : IsBM fun q : Ω × ℝ => (if Y q.1 = q.2 then (1 : ℝ) else 0) :=
    ⟨hEm, 1, fun q => by
      show |(if Y q.1 = q.2 then (1 : ℝ) else 0)| ≤ 1
      split_ifs <;> norm_num⟩
  have hint : Integrable (Function.uncurry fun (ω : Ω) (s : ℝ) =>
      (if Y ω = s then (1 : ℝ) else 0) * g ω) (P.prod Λ) :=
    (hEb.mul (hgb.comp measurable_fst)).integrable
  have hzero : ∫ s, ∫ ω, (if Y ω = s then (1 : ℝ) else 0) * g ω ∂P ∂Λ = 0 := by
    rw [← integral_integral_swap hint]
    refine integral_eq_zero_of_ae (Filter.Eventually.of_forall fun ω => ?_)
    show ∫ s, (if Y ω = s then (1 : ℝ) else 0) * g ω ∂Λ = 0
    refine integral_eq_zero_of_ae ?_
    have hne : ∀ᵐ s ∂Λ, s ≠ Y ω := by
      rw [ae_iff]
      have : {s : ℝ | ¬s ≠ Y ω} = {Y ω} := by ext s; simp
      rw [this]; exact h.Λ_noAtoms _
    filter_upwards [hne] with s hs
    show (if Y ω = s then (1 : ℝ) else 0) * g ω = 0
    rw [if_neg (fun e => hs e.symm), zero_mul]
  have hFm : Measurable fun s => ∫ ω, (if Y ω = s then (1 : ℝ) else 0) * g ω ∂P := by
    have hs : StronglyMeasurable (Function.uncurry fun (s : ℝ) (ω : Ω) =>
        (if Y ω = s then (1 : ℝ) else 0) * g ω) :=
      ((hEm.comp measurable_swap).mul (hgb.1.comp measurable_snd)).stronglyMeasurable
    exact (hs.integral_prod_right (ν := P)).measurable
  have hFb : IsBM fun s => ∫ ω, (if Y ω = s then (1 : ℝ) else 0) * g ω ∂P := by
    obtain ⟨-, C, hC⟩ := hgb
    refine ⟨hFm, C, fun s => abs_integral_le_of_abs_le fun ω => ?_⟩
    have hI : |(if Y ω = s then (1 : ℝ) else 0)| ≤ 1 := by split_ifs <;> norm_num
    rw [abs_mul]
    calc |(if Y ω = s then (1 : ℝ) else 0)| * |g ω| ≤ 1 * C :=
          mul_le_mul hI (hC ω) (abs_nonneg _) zero_le_one
      _ = C := one_mul C
  have hFnn : 0 ≤ fun s => ∫ ω, (if Y ω = s then (1 : ℝ) else 0) * g ω ∂P := fun s =>
    integral_nonneg fun ω => by
      have hI : (0 : ℝ) ≤ (if Y ω = s then (1 : ℝ) else 0) := by split_ifs <;> norm_num
      exact mul_nonneg hI (abs_nonneg _)
  have hae := (integral_eq_zero_iff_of_nonneg hFnn hFb.integrable).mp hzero
  filter_upwards [hae] with s hs
  have hs' : ∫ ω, (if Y ω = s then (1 : ℝ) else 0) * g ω ∂P = 0 := hs
  have i1 := h.riskMom_integrable k s
  have hO : IsBM fun ω => (if s < Y ω then (1 : ℝ) else 0) :=
    ⟨Measurable.ite (measurableSet_lt measurable_const h.Y_meas) measurable_const
      measurable_const, 1, fun ω => by
        show |(if s < Y ω then (1 : ℝ) else 0)| ≤ 1
        split_ifs <;> norm_num⟩
  have i2 : Integrable (fun ω => (if s < Y ω then (1 : ℝ) else 0) * Z ω ^ k
      * Real.exp (θ * Z ω)) P :=
    ((hO.mul (h.isBM_Zpow k)).mul h.isBM_exp).integrable
  have hdiff : riskMom P θ Y Z k s - riskMomOpen P θ Y Z k s
      = ∫ ω, (if Y ω = s then (1 : ℝ) else 0) * (Z ω ^ k * Real.exp (θ * Z ω)) ∂P := by
    unfold riskMom riskMomOpen
    rw [← integral_sub i1 i2]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show atRisk s (Y ω) * Z ω ^ k * Real.exp (θ * Z ω)
        - (if s < Y ω then (1 : ℝ) else 0) * Z ω ^ k * Real.exp (θ * Z ω)
      = (if Y ω = s then (1 : ℝ) else 0) * (Z ω ^ k * Real.exp (θ * Z ω))
    unfold atRisk
    by_cases h1 : s < Y ω
    · rw [if_pos h1.le, if_pos h1, if_neg (ne_of_gt h1)]; ring
    · by_cases h2 : s = Y ω
      · rw [if_pos h2.le, if_neg h1, if_pos h2.symm]; ring
      · rw [if_neg (fun h3 => h1 (lt_of_le_of_ne h3 h2)), if_neg h1,
          if_neg (fun e => h2 e.symm)]; ring
  have habs : |∫ ω, (if Y ω = s then (1 : ℝ) else 0) * (Z ω ^ k * Real.exp (θ * Z ω)) ∂P|
      ≤ ∫ ω, (if Y ω = s then (1 : ℝ) else 0) * g ω ∂P := by
    refine (abs_integral_le_integral_abs).trans
      (le_of_eq (integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)))
    show |(if Y ω = s then (1 : ℝ) else 0) * (Z ω ^ k * Real.exp (θ * Z ω))|
      = (if Y ω = s then (1 : ℝ) else 0) * g ω
    rw [abs_mul]
    congr 1
    split_ifs <;> norm_num
  have h0 : |riskMom P θ Y Z k s - riskMomOpen P θ Y Z k s| ≤ 0 := by
    rw [hdiff]; exact habs.trans (le_of_eq hs')
  have h00 := abs_nonpos_iff.mp h0
  linarith

theorem measurable_riskMomOpen (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    (k : ℕ) : Measurable (fun s => riskMomOpen P θ Y Z k s) := by
  have hmeas : Measurable fun p : ℝ × Ω => (if p.1 < Y p.2 then (1 : ℝ) else 0) * Z p.2 ^ k
      * Real.exp (θ * Z p.2) :=
    ((Measurable.ite (measurableSet_lt measurable_fst (h.Y_meas.comp measurable_snd))
      measurable_const measurable_const).mul ((h.Z_meas.comp measurable_snd).pow_const k)).mul
      (measurable_const.mul (h.Z_meas.comp measurable_snd)).exp
  have hm : StronglyMeasurable (Function.uncurry fun (s : ℝ) (ω : Ω) =>
      (if s < Y ω then (1 : ℝ) else 0) * Z ω ^ k * Real.exp (θ * Z ω)) :=
    hmeas.stronglyMeasurable
  exact (hm.integral_prod_right (ν := P)).measurable

/-- **Events never happen in a `Λ`-null set of times**: `E[Δ 1{Y ∈ N}] = 0` if `Λ(N) = 0`. -/
theorem event_null (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] {N : Set ℝ}
    (hN : MeasurableSet N) (hΛN : Λ N = 0) :
    ∫ ω, D ω * N.indicator (fun _ => (1 : ℝ)) (Y ω) ∂P = 0 := by
  haveI := h.Λ_finite
  have hd : TimeDir (N.indicator fun _ => (1 : ℝ)) :=
    ⟨measurable_const.indicator hN, 1, fun t => by
      by_cases ht : t ∈ N <;> simp [ht]⟩
  have hcomp : ∫ ω, D ω * N.indicator (fun _ => (1 : ℝ)) (Y ω) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun s => N.indicator (fun _ => (1 : ℝ)) s) (Y ω) ∂P :=
    h.compensator (fun s _ => N.indicator (fun _ => (1 : ℝ)) s) hd.mart
  have hf := h.fubini_riskMom 0 hd
  simp only [pow_zero, one_mul] at hf
  rw [hcomp, hf]
  refine integral_eq_zero_of_ae ?_
  have hae : ∀ᵐ s ∂Λ, s ∉ N := by
    rw [ae_iff]; simpa using hΛN
  filter_upwards [hae] with s hs
  show N.indicator (fun _ => (1 : ℝ)) s * riskMom P θ Y Z 0 s = 0
  rw [Set.indicator_of_notMem hs, zero_mul]

/-- ... hence the open and closed risk-set moments agree at the observed time of every
EVENT, almost surely: `Δ L_k^>(Y) = Δ L_k(Y)` a.s. Together with `riskMomOpen_ae_eq` (the
`Λ`-integrals) this makes the open-boundary candidate a.s. equal to the closed one. -/
theorem event_open_ae_eq (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P] (k : ℕ) :
    ∀ᵐ ω ∂P, D ω * riskMomOpen P θ Y Z k (Y ω) = D ω * riskMom P θ Y Z k (Y ω) := by
  set N : Set ℝ := {s | riskMomOpen P θ Y Z k s = riskMom P θ Y Z k s}ᶜ with hNdef
  have hNm : MeasurableSet N :=
    (measurableSet_eq_fun (h.measurable_riskMomOpen k) (h.measurable_riskMom k)).compl
  have hΛN : Λ N = 0 := by
    have := h.riskMomOpen_ae_eq k
    rw [ae_iff] at this
    simpa [hNdef] using this
  have h0 := h.event_null hNm hΛN
  have hnn : 0 ≤ fun ω => D ω * N.indicator (fun _ => (1 : ℝ)) (Y ω) := fun ω => by
    show 0 ≤ D ω * N.indicator (fun _ => (1 : ℝ)) (Y ω)
    rcases h.D_bin ω with e | e <;> rw [e]
    · simp
    · by_cases hy : Y ω ∈ N <;> simp [hy]
  have hint : Integrable (fun ω => D ω * N.indicator (fun _ => (1 : ℝ)) (Y ω)) P :=
    (h.isBM_D.mul ⟨(measurable_const.indicator hNm).comp h.Y_meas, 1, fun ω => by
      by_cases hy : Y ω ∈ N <;> simp [hy]⟩).integrable
  have hae := (integral_eq_zero_iff_of_nonneg hnn hint).mp h0
  filter_upwards [hae] with ω hω
  have hω' : D ω * N.indicator (fun _ => (1 : ℝ)) (Y ω) = 0 := hω
  rcases h.D_bin ω with e | e
  · rw [e, zero_mul, zero_mul]
  · rw [e, one_mul] at hω'
    have hy : Y ω ∉ N := fun hy => by rw [Set.indicator_of_mem hy] at hω'; norm_num at hω'
    have : riskMomOpen P θ Y Z k (Y ω) = riskMom P θ Y Z k (Y ω) := by
      simpa [hNdef] using hy
    rw [this]

/-! ## §10 The censoring tangent piece -/

variable {ν : Measure ℝ} {γ : ℝ → ℝ → ℝ}

theorem isBM_cens (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    IsBM (fun ω => censFun ν γ c (Y ω) (D ω) (Z ω)) := by
  haveI := hC.ν_finite
  have hcg : MartDir K (fun v z => c v z * γ v z) := hc.mul hC.γ_dir
  obtain ⟨hcgm, C, hCc⟩ := hcg
  have hcum : IsBM (fun ω => cum ν (fun v => c v (Z ω) * γ v (Z ω)) (Y ω)) :=
    ⟨(measurable_cum ν hcgm).comp (h.Y_meas.prodMk h.Z_meas), C * ν.real Set.univ,
      fun ω => abs_cum_le ν (fun v => hCc v (Z ω) (h.Z_bdd ω)) (Y ω)⟩
  exact ((IsBM.const 1).sub h.isBM_D |>.mul (h.isBM_dir hc h.Y_meas)).sub hcum

/-- Censoring scores have mean zero. -/
theorem cens_mean_zero (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    ∫ ω, censFun ν γ c (Y ω) (D ω) (Z ω) ∂P = 0 := by
  haveI := hC.ν_finite
  have hcg : MartDir K (fun v z => c v z * γ v z) := hc.mul hC.γ_dir
  obtain ⟨hcgm, C, hCc⟩ := hcg
  have hcum : IsBM (fun ω => cum ν (fun v => c v (Z ω) * γ v (Z ω)) (Y ω)) :=
    ⟨(measurable_cum ν hcgm).comp (h.Y_meas.prodMk h.Z_meas), C * ν.real Set.univ,
      fun ω => abs_cum_le ν (fun v => hCc v (Z ω) (h.Z_bdd ω)) (Y ω)⟩
  have e : (fun ω => censFun ν γ c (Y ω) (D ω) (Z ω))
      = fun ω => (1 - D ω) * c (Y ω) (Z ω) - cum ν (fun v => c v (Z ω) * γ v (Z ω)) (Y ω) := rfl
  rw [e, integral_sub (((IsBM.const 1).sub h.isBM_D).mul (h.isBM_dir hc h.Y_meas)).integrable
    hcum.integrable, hC.compensatorC c hc, sub_self]

/-- **Every T*-martingale integral is orthogonal to every censoring score**:
`E[M_k M^C_c] = 0` -- (C1), (C2) and the product decomposition with the atomless `Λ`. -/
theorem mart_cens_orth (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    [IsProbabilityMeasure P] {k c : ℝ → ℝ → ℝ} (hk : MartDir K k) (hc : MartDir K c) :
    ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * censFun ν γ c (Y ω) (D ω) (Z ω) ∂P = 0 := by
  haveI := h.Λ_finite
  haveI := hC.ν_finite
  have hk' := hk
  obtain ⟨hkm, Ck, hCk⟩ := hk'
  have hcg : MartDir K (fun v z => c v z * γ v z) := hc.mul hC.γ_dir
  have hcg' := hcg
  obtain ⟨hcgm, Ccg, hCcg⟩ := hcg'
  -- the two compensator applications
  have hK1 : MartDir K (fun t z => k t z * cum ν (fun v => c v z * γ v z) t) :=
    hk.mul ⟨measurable_cum ν hcgm, Ccg * ν.real Set.univ,
      fun t z hz => abs_cum_le ν (fun v => hCcg v z hz) t⟩
  have hHd : MartDir K (fun v z => cum Λ (fun t => k t z) v) :=
    ⟨measurable_cum Λ hkm, Ck * Λ.real Set.univ,
      fun t z hz => abs_cum_le Λ (fun s => hCk s z hz) t⟩
  have hK2 : MartDir K (fun v z => Real.exp (θ * z) * cum Λ (fun t => k t z) v * c v z) :=
    ((mart_exp θ K).mul hHd).mul hc
  have c1 : ∫ ω, D ω * (k (Y ω) (Z ω) * cum ν (fun v => c v (Z ω) * γ v (Z ω)) (Y ω)) ∂P
      = ∫ ω, Real.exp (θ * Z ω)
          * cum Λ (fun t => k t (Z ω) * cum ν (fun v => c v (Z ω) * γ v (Z ω)) t) (Y ω) ∂P :=
    h.compensator _ hK1
  have c2 : ∫ ω, (1 - D ω) * (Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω)
        * c (Y ω) (Z ω)) ∂P
      = ∫ ω, cum ν (fun v => Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) v * c v (Z ω)
          * γ v (Z ω)) (Y ω) ∂P :=
    hC.compensatorC _ hK2
  -- bounded-measurable pieces
  have hCc : IsBM (fun ω => cum ν (fun v => c v (Z ω) * γ v (Z ω)) (Y ω)) :=
    ⟨(measurable_cum ν hcgm).comp (h.Y_meas.prodMk h.Z_meas), Ccg * ν.real Set.univ,
      fun ω => abs_cum_le ν (fun v => hCcg v (Z ω) (h.Z_bdd ω)) (Y ω)⟩
  have hHk : IsBM (fun ω => cum Λ (fun t => k t (Z ω)) (Y ω)) := h.isBM_cum hk h.Y_meas
  have hP1 : IsBM (fun ω => D ω * (k (Y ω) (Z ω)
      * cum ν (fun v => c v (Z ω) * γ v (Z ω)) (Y ω))) :=
    h.isBM_D.mul ((h.isBM_dir hk h.Y_meas).mul hCc)
  have hP2 : IsBM (fun ω => (1 - D ω) * (Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω)
      * c (Y ω) (Z ω))) :=
    ((IsBM.const 1).sub h.isBM_D).mul ((h.isBM_exp.mul hHk).mul (h.isBM_dir hc h.Y_meas))
  have hP3 : IsBM (fun ω => Real.exp (θ * Z ω)
      * cum Λ (fun t => k t (Z ω) * cum ν (fun v => c v (Z ω) * γ v (Z ω)) t) (Y ω)) :=
    h.isBM_exp.mul (h.isBM_cum hK1 h.Y_meas)
  have hP4 : IsBM (fun ω => cum ν (fun v => Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) v
      * c v (Z ω) * γ v (Z ω)) (Y ω)) := by
    have hK2γ := hK2.mul hC.γ_dir
    obtain ⟨hm, C4, hC4⟩ := hK2γ
    exact ⟨(measurable_cum ν hm).comp (h.Y_meas.prodMk h.Z_meas), C4 * ν.real Set.univ,
      fun ω => abs_cum_le ν (fun v => hC4 v (Z ω) (h.Z_bdd ω)) (Y ω)⟩
  -- pointwise expansion, with the product decomposition
  have hpt : ∀ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * censFun ν γ c (Y ω) (D ω) (Z ω)
      = (Real.exp (θ * Z ω)
          * cum Λ (fun t => k t (Z ω) * cum ν (fun v => c v (Z ω) * γ v (Z ω)) t) (Y ω)
        - D ω * (k (Y ω) (Z ω) * cum ν (fun v => c v (Z ω) * γ v (Z ω)) (Y ω)))
        + (cum ν (fun v => Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) v * c v (Z ω)
            * γ v (Z ω)) (Y ω)
          - (1 - D ω) * (Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω)
              * c (Y ω) (Z ω))) := by
    intro ω
    have hkω : IsBM (fun t => k t (Z ω)) :=
      ⟨hkm.comp (measurable_id'.prodMk measurable_const), Ck, fun t => hCk t _ (h.Z_bdd ω)⟩
    have hcω : IsBM (fun v => c v (Z ω) * γ v (Z ω)) :=
      ⟨hcgm.comp (measurable_id'.prodMk measurable_const), Ccg,
        fun v => hCcg v _ (h.Z_bdd ω)⟩
    have hprod := cum_mul_cum Λ ν h.Λ_noAtoms hkω hcω (Y ω)
    have hlin : cum ν (fun v => Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) v * c v (Z ω)
        * γ v (Z ω)) (Y ω)
        = Real.exp (θ * Z ω) * cum ν (fun v => c v (Z ω) * γ v (Z ω)
            * cum Λ (fun t => k t (Z ω)) v) (Y ω) := by
      rw [← cum_const_mul]
      congr 1; funext v; ring
    have hDD : D ω * (1 - D ω) = 0 := by
      rcases h.D_bin ω with e | e <;> rw [e] <;> norm_num
    rw [hlin]
    unfold martFun censFun
    have e2 : Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) (Y ω)
        * cum ν (fun v => c v (Z ω) * γ v (Z ω)) (Y ω)
        = Real.exp (θ * Z ω) * (cum Λ (fun t => k t (Z ω) * cum ν (fun v => c v (Z ω)
            * γ v (Z ω)) t) (Y ω) + cum ν (fun v => c v (Z ω) * γ v (Z ω)
            * cum Λ (fun t => k t (Z ω)) v) (Y ω)) := by
      rw [mul_assoc, hprod]
    linear_combination (k (Y ω) (Z ω) * c (Y ω) (Z ω)) * hDD + e2
  rw [integral_congr_ae (Filter.Eventually.of_forall hpt),
    integral_add (hP3.sub hP1).integrable (hP4.sub hP2).integrable,
    integral_sub hP3.integrable hP1.integrable, integral_sub hP4.integrable hP2.integrable,
    c1, c2, sub_self, sub_self, add_zero]

/-- **The efficient score is orthogonal to the censoring tangent piece.** -/
theorem effScore_cens (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    ∫ ω, effScore P Λ θ Y D Z ω * censFun ν γ c (Y ω) (D ω) (Z ω) ∂P = 0 := by
  have hM := h.isBM_cens hC hc
  have split : ∫ ω, effScore P Λ θ Y D Z ω * censFun ν γ c (Y ω) (D ω) (Z ω) ∂P
      = ∫ ω, ellDot Λ θ Y D Z ω * censFun ν γ c (Y ω) (D ω) (Z ω) ∂P
        - ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * censFun ν γ c (Y ω) (D ω) (Z ω) ∂P := by
    rw [← integral_sub (h.isBM_ellDot.mul hM).integrable
      ((h.isBM_scoreOp h.aStar_timeDir).mul hM).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show effScore P Λ θ Y D Z ω * censFun ν γ c (Y ω) (D ω) (Z ω)
      = ellDot Λ θ Y D Z ω * censFun ν γ c (Y ω) (D ω) (Z ω)
        - scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * censFun ν γ c (Y ω) (D ω) (Z ω)
    unfold effScore; ring
  have o1 : ∫ ω, ellDot Λ θ Y D Z ω * censFun ν γ c (Y ω) (D ω) (Z ω) ∂P = 0 :=
    h.mart_cens_orth hC (mart_id K) hc
  have o2 : ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * censFun ν γ c (Y ω) (D ω) (Z ω) ∂P = 0 :=
    h.mart_cens_orth hC h.aStar_timeDir.mart hc
  rw [split, o1, o2, sub_zero]

/-- A censoring score as a StatLean candidate. -/
def censC (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    [IsProbabilityMeasure P] (c : ℝ → ℝ → ℝ) (hc : MartDir K c) : CandidateIF P where
  raw := fun ω => censFun ν γ c (Y ω) (D ω) (Z ω)
  memLp2 := (h.isBM_cens hC hc).memLp
  mean_zero := h.cens_mean_zero hC hc

/-- The nuisance scores of the FULL model: baseline hazard, covariate law, censoring law. -/
def nuisGenFull (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    [IsProbabilityMeasure P] : Set ↥(L2ZeroMean P) :=
  h.nuisGen ∪ {x | ∃ (c : ℝ → ℝ → ℝ) (hc : MartDir K c), x = (h.censC hC c hc).toL2ZeroMean}

/-- **The full tangent span** `span({ℓ̇} ∪ {B a} ∪ {b(Z)} ∪ {M^C_c})`. -/
def tangentFull (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    [IsProbabilityMeasure P] : Submodule ℝ ↥(L2ZeroMean P) :=
  Submodule.span ℝ (insert h.thetaGen (h.nuisGenFull hC))

theorem thetaGen_mem_full (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    [IsProbabilityMeasure P] : h.thetaGen ∈ h.tangentFull hC :=
  Submodule.subset_span (Set.mem_insert _ _)

theorem nuisGenFull_mem (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    [IsProbabilityMeasure P] {x : ↥(L2ZeroMean P)} (hx : x ∈ h.nuisGenFull hC) :
    x ∈ h.tangentFull hC :=
  Submodule.subset_span (Set.mem_insert_of_mem _ hx)

theorem inner_eif_cens (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    ⟪h.eifC.toL2ZeroMean, (h.censC hC c hc).toL2ZeroMean⟫_ℝ = 0 := by
  rw [inner_candidate, ← zero_div (effInfo P Λ θ Y Z), ← h.effScore_cens hC hc, ← integral_div]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  show eifRaw P Λ θ Y D Z ω * censFun ν γ c (Y ω) (D ω) (Z ω)
    = effScore P Λ θ Y D Z ω * censFun ν γ c (Y ω) (D ω) (Z ω) / effInfo P Λ θ Y Z
  unfold eifRaw; ring

/-- **HEADLINE (full model)**: with the censoring mechanism of `CensoringHazard`, `φ` is the EIF
relative to the full tangent span (θ, baseline hazard, covariate law, censoring law). -/
theorem cox_full_isEIF (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringHazard P Y D Z K ν γ)
    [IsProbabilityMeasure P] (dψ : ↥(h.tangentFull hC) →L[ℝ] ℝ)
    (h1 : dψ ⟨h.thetaGen, h.thetaGen_mem_full hC⟩ = 1)
    (h0 : ∀ x (hx : x ∈ h.nuisGenFull hC), dψ ⟨x, h.nuisGenFull_mem hC hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P (h.tangentFull hC) dψ h.eifC.toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_membership ?_ ?_
  · rintro ⟨g, hg⟩
    induction hg using Submodule.span_induction with
    | mem x hx =>
      show ⟪h.eifC.toL2ZeroMean, x⟫_ℝ = dψ ⟨x, _⟩
      rcases hx with hx | hx
      · subst hx; rw [h.inner_eif_theta]; exact h1.symm
      · rcases hx with (⟨a, ha, rfl⟩ | ⟨b, hb, rfl⟩) | ⟨c, hc, rfl⟩
        · rw [h.inner_eif_scoreOp ha]; exact (h0 _ (Or.inl (Or.inl ⟨a, ha, rfl⟩))).symm
        · rw [h.inner_eif_cov hb]; exact (h0 _ (Or.inl (Or.inr ⟨b, hb, rfl⟩))).symm
        · rw [h.inner_eif_cens hC hc]; exact (h0 _ (Or.inr ⟨c, hc, rfl⟩)).symm
    | zero =>
      show ⟪h.eifC.toL2ZeroMean, (0 : ↥(L2ZeroMean P))⟫_ℝ = dψ (0 : ↥(h.tangentFull hC))
      have e : ⟪h.eifC.toL2ZeroMean, (0 : ↥(L2ZeroMean P))⟫_ℝ = 0 := inner_zero_right _
      rw [e, map_zero]
    | add x y hx hy ihx ihy =>
      have ihx' : ⟪h.eifC.toL2ZeroMean, x⟫_ℝ = dψ ⟨x, hx⟩ := ihx
      have ihy' : ⟪h.eifC.toL2ZeroMean, y⟫_ℝ = dψ ⟨y, hy⟩ := ihy
      show ⟪h.eifC.toL2ZeroMean, x + y⟫_ℝ = dψ (⟨x, hx⟩ + ⟨y, hy⟩)
      have e : ⟪h.eifC.toL2ZeroMean, x + y⟫_ℝ
          = ⟪h.eifC.toL2ZeroMean, x⟫_ℝ + ⟪h.eifC.toL2ZeroMean, y⟫_ℝ := inner_add_right _ _ _
      rw [e, ihx', ihy', map_add]
    | smul r x hx ihx =>
      have ihx' : ⟪h.eifC.toL2ZeroMean, x⟫_ℝ = dψ ⟨x, hx⟩ := ihx
      show ⟪h.eifC.toL2ZeroMean, r • x⟫_ℝ = dψ (r • ⟨x, hx⟩)
      have e : ⟪h.eifC.toL2ZeroMean, r • x⟫_ℝ = r * ⟪h.eifC.toL2ZeroMean, x⟫_ℝ :=
        real_inner_smul_right h.eifC.toL2ZeroMean x r
      rw [e, ihx', map_smul, smul_eq_mul]
  · rw [h.eif_eq]
    exact Submodule.smul_mem _ _ (Submodule.sub_mem _ (h.thetaGen_mem_full hC)
      (h.nuisGenFull_mem hC (Or.inl (Or.inl ⟨_, h.aStar_timeDir, rfl⟩))))

/-- The θ-coordinate exists on the full tangent span. -/
theorem exists_thetaCoord_full (h : CoxScoreLawPW P Y D Z θ K Λ)
    (hC : CensoringHazard P Y D Z K ν γ) [IsProbabilityMeasure P] :
    ∃ dψ : ↥(h.tangentFull hC) →L[ℝ] ℝ, dψ ⟨h.thetaGen, h.thetaGen_mem_full hC⟩ = 1 ∧
      ∀ x (hx : x ∈ h.nuisGenFull hC), dψ ⟨x, h.nuisGenFull_mem hC hx⟩ = 0 := by
  refine ⟨(innerSL ℝ h.eifC.toL2ZeroMean).comp (h.tangentFull hC).subtypeL, ?_, ?_⟩
  · simp only [ContinuousLinearMap.coe_comp', Function.comp_apply, innerSL_apply_apply]
    exact h.inner_eif_theta
  · intro x hx
    simp only [ContinuousLinearMap.coe_comp', Function.comp_apply, innerSL_apply_apply]
    rcases hx with (⟨a, ha, rfl⟩ | ⟨b, hb, rfl⟩) | ⟨c, hc, rfl⟩
    · exact h.inner_eif_scoreOp ha
    · exact h.inner_eif_cov hb
    · exact h.inner_eif_cens hC hc

end CoxScoreLawPW

/-- Scaling: if `φ` is the EIF of `dψ` on `T`, then `c φ` is the EIF of `c dψ` (the delta
method for `w = e^θ`, `dw = e^θ dθ`: the score-root scale). -/
theorem isEIF_smul [IsProbabilityMeasure P] {T : Submodule ℝ ↥(L2ZeroMean P)}
    {dψ : ↥T →L[ℝ] ℝ} {φ : ↥(L2ZeroMean P)} (c : ℝ)
    (hφ : Pathwise.IsEfficientInfluenceFunction P T dψ φ) :
    Pathwise.IsEfficientInfluenceFunction P T (c • dψ) (c • φ) := by
  refine ⟨fun g => ?_, T.smul_mem c hφ.2⟩
  have e : ⟪c • φ, (g : ↥(L2ZeroMean P))⟫_ℝ = c * ⟪φ, (g : ↥(L2ZeroMean P))⟫_ℝ :=
    real_inner_smul_left φ (g : ↥(L2ZeroMean P)) c
  rw [e, hφ.1 g]
  rfl

/-- **The hazard-ratio scale** (the score-root target `w = e^θ`): `e^θ φ` is the EIF of `e^θ dψ`. -/
theorem CoxScoreLawPW.cox_hazard_ratio_isEIF (h : CoxScoreLawPW P Y D Z θ K Λ)
    [IsProbabilityMeasure P] (dψ : ↥h.tangent →L[ℝ] ℝ)
    (h1 : dψ ⟨h.thetaGen, h.thetaGen_mem⟩ = 1)
    (h0 : ∀ x (hx : x ∈ h.nuisGen), dψ ⟨x, h.nuisGen_mem hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P h.tangent (Real.exp θ • dψ)
      (Real.exp θ • h.eifC.toL2ZeroMean) :=
  isEIF_smul (Real.exp θ) (h.cox_score_operator_isEIF dψ h1 h0)

end Law

/-! ## §11 The censoring piece in van der Vaart's model (no bounded censoring hazard)

In van der Vaart's model the censoring law `F_{C|Z}` is unrestricted: it has a density
`f = f_{C|Z}` w.r.t. a common finite dominating measure `μ` (which may carry the atom at `τ`),
and its hazard `dΓ_z = f(·, z) / P(C ≥ · | Z = z) dμ` may be unbounded (a covariate group
censored continuously up to the end of its support has hazard `→ ∞`). The censoring
compensator identity is therefore stated for every NONNEGATIVE measurable direction (Tonelli
form: no integrability side condition, no junk values), and the integrability of the censoring
cumulative hazard is DERIVED from it: `E[Γ_Z((−∞, Y])] ≤ 1` (`lintegral_cumHaz_le_one`) and
`E[Γ_Z((−∞, Y])²] ≤ 2` (`lintegral_cumHaz_sq_le_two`), with no boundedness assumption and no
use of `τ`. -/

/-- `P(C ≥ v | Z = z) = ∫ 1{v ≤ u} f(u, z) dμ(u)`: the censoring survival function at `v−` for
the conditional density `f = f_{C|Z}` of `C` given `Z` w.r.t. the dominating measure `μ`. -/
def censSurv (μ : Measure ℝ) (f : ℝ → ℝ → ℝ) (v z : ℝ) : ℝ := ∫ u, atRisk v u * f u z ∂μ

/-- `1 − F_{C|Z}(y | z) = P(C > y | Z = z) = ∫ 1{u > y} f(u, z) dμ(u)`. -/
def censTail (μ : Measure ℝ) (f : ℝ → ℝ → ℝ) (y z : ℝ) : ℝ :=
  ∫ u, (1 - atRisk u y) * f u z ∂μ

/-- The censoring hazard density of `F_{C|Z}` w.r.t. `μ`: `γ = f / P(C ≥ · | Z)` (Lean's
`x/0 = 0`), i.e. `dΓ_z = dF_{C|Z}(·|z) / P(C ≥ · | Z = z)`. -/
def censHaz (μ : Measure ℝ) (f : ℝ → ℝ → ℝ) (v z : ℝ) : ℝ := f v z / censSurv μ f v z

/-- The censoring cumulative hazard `Γ_z((−∞, y]) ∈ [0, ∞]` (it may be unbounded in `(y, z)`). -/
def cumHaz (μ : Measure ℝ) (f : ℝ → ℝ → ℝ) (y z : ℝ) : ℝ≥0∞ :=
  ∫⁻ v, ENNReal.ofReal (atRisk v y * censHaz μ f v z) ∂μ

section CensoringCalculus

variable {μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

theorem censSurv_nonneg (hf0 : ∀ v z, 0 ≤ f v z) (v z : ℝ) : 0 ≤ censSurv μ f v z :=
  integral_nonneg fun u => mul_nonneg (atRisk_nonneg _ _) (hf0 u z)

theorem censTail_nonneg (hf0 : ∀ v z, 0 ≤ f v z) (y z : ℝ) : 0 ≤ censTail μ f y z :=
  integral_nonneg fun u => mul_nonneg (by linarith [atRisk_le_one u y]) (hf0 u z)

theorem censHaz_nonneg (hf0 : ∀ v z, 0 ≤ f v z) (v z : ℝ) : 0 ≤ censHaz μ f v z :=
  div_nonneg (hf0 v z) (censSurv_nonneg hf0 v z)

theorem measurable_censSurv [SFinite μ] (hfm : Measurable (Function.uncurry f)) :
    Measurable (fun p : ℝ × ℝ => censSurv μ f p.1 p.2) := by
  have hm : Measurable (Function.uncurry fun (p : ℝ × ℝ) (u : ℝ) => atRisk p.1 u * f u p.2) :=
    (measurable_atRisk.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)).mul
      (hfm.comp (measurable_snd.prodMk (measurable_snd.comp measurable_fst)))
  exact (hm.stronglyMeasurable.integral_prod_right (ν := μ)).measurable

theorem measurable_censHaz [SFinite μ] (hfm : Measurable (Function.uncurry f)) :
    Measurable (fun p : ℝ × ℝ => censHaz μ f p.1 p.2) := by
  show Measurable fun p : ℝ × ℝ => f p.1 p.2 / censSurv μ f p.1 p.2
  exact hfm.div (measurable_censSurv hfm)

theorem measurable_censHaz_left [SFinite μ] (hfm : Measurable (Function.uncurry f)) (z : ℝ) :
    Measurable (fun v => censHaz μ f v z) :=
  (measurable_censHaz hfm).comp (measurable_id.prodMk measurable_const)

theorem measurable_cumHaz [SFinite μ] (hfm : Measurable (Function.uncurry f)) :
    Measurable (fun p : ℝ × ℝ => cumHaz μ f p.1 p.2) := by
  have hm : Measurable (fun q : (ℝ × ℝ) × ℝ =>
      ENNReal.ofReal (atRisk q.2 q.1.1 * censHaz μ f q.2 q.1.2)) :=
    ENNReal.measurable_ofReal.comp
      ((measurable_atRisk.comp (measurable_snd.prodMk (measurable_fst.comp measurable_fst))).mul
        ((measurable_censHaz hfm).comp
          (measurable_snd.prodMk (measurable_snd.comp measurable_fst))))
  show Measurable fun p : ℝ × ℝ =>
    ∫⁻ v, ENNReal.ofReal (atRisk v p.1 * censHaz μ f v p.2) ∂μ
  exact hm.lintegral_prod_right'

/-- `(∫ a dν)² ≤ 2 ∫_v a(v) ∫_{u ≤ v} a(u) dν dν` (Tonelli on the square: every pair is ordered;
no atomlessness is needed). -/
theorem sq_lintegral_le (ν : Measure ℝ) [SFinite ν] {a : ℝ → ℝ≥0∞} (ha : Measurable a) :
    (∫⁻ u, a u ∂ν) ^ 2 ≤ 2 * ∫⁻ v, a v * ∫⁻ u, ENNReal.ofReal (atRisk u v) * a u ∂ν ∂ν := by
  have hAm : Measurable (Function.uncurry fun (v u : ℝ) =>
      ENNReal.ofReal (atRisk u v) * (a v * a u)) :=
    (ENNReal.measurable_ofReal.comp (measurable_atRisk.comp
      (measurable_snd.prodMk measurable_fst))).mul
      ((ha.comp measurable_fst).mul (ha.comp measurable_snd))
  have hAm' : Measurable (Function.uncurry fun (v u : ℝ) =>
      ENNReal.ofReal (atRisk v u) * (a u * a v)) :=
    (ENNReal.measurable_ofReal.comp measurable_atRisk).mul
      ((ha.comp measurable_snd).mul (ha.comp measurable_fst))
  have hpt : ∀ v u, a v * a u ≤ ENNReal.ofReal (atRisk u v) * (a v * a u)
      + ENNReal.ofReal (atRisk v u) * (a u * a v) := by
    intro v u
    rcases le_total u v with h | h
    · rw [atRisk_of_le h, ENNReal.ofReal_one, one_mul]; exact le_self_add
    · rw [atRisk_of_le h, ENNReal.ofReal_one, one_mul, mul_comm (a u) (a v)]; exact le_add_self
  have hsq : (∫⁻ u, a u ∂ν) ^ 2 = ∫⁻ v, ∫⁻ u, a v * a u ∂ν ∂ν := by
    rw [sq, lintegral_lintegral_mul ha.aemeasurable ha.aemeasurable]
  have hsw : ∫⁻ v, ∫⁻ u, ENNReal.ofReal (atRisk v u) * (a u * a v) ∂ν ∂ν
      = ∫⁻ v, ∫⁻ u, ENNReal.ofReal (atRisk u v) * (a v * a u) ∂ν ∂ν :=
    lintegral_lintegral_swap hAm'.aemeasurable
  have hin : ∀ v, ∫⁻ u, ENNReal.ofReal (atRisk u v) * (a v * a u) ∂ν
      = a v * ∫⁻ u, ENNReal.ofReal (atRisk u v) * a u ∂ν := by
    intro v
    have hm : Measurable (fun u => ENNReal.ofReal (atRisk u v) * a u) :=
      (ENNReal.measurable_ofReal.comp (measurable_atRisk.comp
        (measurable_id'.prodMk measurable_const))).mul ha
    rw [← lintegral_const_mul _ hm]
    exact lintegral_congr fun u => by ring
  calc (∫⁻ u, a u ∂ν) ^ 2 = ∫⁻ v, ∫⁻ u, a v * a u ∂ν ∂ν := hsq
    _ ≤ ∫⁻ v, ∫⁻ u, (ENNReal.ofReal (atRisk u v) * (a v * a u)
          + ENNReal.ofReal (atRisk v u) * (a u * a v)) ∂ν ∂ν :=
        lintegral_mono fun v => lintegral_mono fun u => hpt v u
    _ = ∫⁻ v, ∫⁻ u, ENNReal.ofReal (atRisk u v) * (a v * a u) ∂ν ∂ν
          + ∫⁻ v, ∫⁻ u, ENNReal.ofReal (atRisk v u) * (a u * a v) ∂ν ∂ν := by
        rw [← lintegral_add_left (hAm.lintegral_prod_right (ν := ν))]
        refine lintegral_congr fun v => ?_
        have hmv : Measurable (fun u => ENNReal.ofReal (atRisk u v) * (a v * a u)) :=
          hAm.comp (measurable_const.prodMk measurable_id')
        exact lintegral_add_left hmv _
    _ = 2 * ∫⁻ v, ∫⁻ u, ENNReal.ofReal (atRisk u v) * (a v * a u) ∂ν ∂ν := by
        rw [hsw, two_mul]
    _ = 2 * ∫⁻ v, a v * ∫⁻ u, ENNReal.ofReal (atRisk u v) * a u ∂ν ∂ν := by
        rw [lintegral_congr hin]

/-- The same with the inner integral over `u ≥ v`. -/
theorem sq_lintegral_le' (ν : Measure ℝ) [SFinite ν] {a : ℝ → ℝ≥0∞} (ha : Measurable a) :
    (∫⁻ u, a u ∂ν) ^ 2 ≤ 2 * ∫⁻ v, a v * ∫⁻ u, ENNReal.ofReal (atRisk v u) * a u ∂ν ∂ν := by
  have hAm : Measurable (Function.uncurry fun (v u : ℝ) =>
      ENNReal.ofReal (atRisk v u) * (a v * a u)) :=
    (ENNReal.measurable_ofReal.comp measurable_atRisk).mul
      ((ha.comp measurable_fst).mul (ha.comp measurable_snd))
  have hAm' : Measurable (Function.uncurry fun (v u : ℝ) =>
      ENNReal.ofReal (atRisk u v) * (a u * a v)) :=
    (ENNReal.measurable_ofReal.comp (measurable_atRisk.comp
      (measurable_snd.prodMk measurable_fst))).mul
      ((ha.comp measurable_snd).mul (ha.comp measurable_fst))
  have hpt : ∀ v u, a v * a u ≤ ENNReal.ofReal (atRisk v u) * (a v * a u)
      + ENNReal.ofReal (atRisk u v) * (a u * a v) := by
    intro v u
    rcases le_total v u with h | h
    · rw [atRisk_of_le h, ENNReal.ofReal_one, one_mul]; exact le_self_add
    · rw [atRisk_of_le h, ENNReal.ofReal_one, one_mul, mul_comm (a u) (a v)]; exact le_add_self
  have hsq : (∫⁻ u, a u ∂ν) ^ 2 = ∫⁻ v, ∫⁻ u, a v * a u ∂ν ∂ν := by
    rw [sq, lintegral_lintegral_mul ha.aemeasurable ha.aemeasurable]
  have hsw : ∫⁻ v, ∫⁻ u, ENNReal.ofReal (atRisk u v) * (a u * a v) ∂ν ∂ν
      = ∫⁻ v, ∫⁻ u, ENNReal.ofReal (atRisk v u) * (a v * a u) ∂ν ∂ν :=
    lintegral_lintegral_swap hAm'.aemeasurable
  have hin : ∀ v, ∫⁻ u, ENNReal.ofReal (atRisk v u) * (a v * a u) ∂ν
      = a v * ∫⁻ u, ENNReal.ofReal (atRisk v u) * a u ∂ν := by
    intro v
    have hm : Measurable (fun u => ENNReal.ofReal (atRisk v u) * a u) :=
      (ENNReal.measurable_ofReal.comp (measurable_atRisk.comp
        (measurable_const.prodMk measurable_id'))).mul ha
    rw [← lintegral_const_mul _ hm]
    exact lintegral_congr fun u => by ring
  calc (∫⁻ u, a u ∂ν) ^ 2 = ∫⁻ v, ∫⁻ u, a v * a u ∂ν ∂ν := hsq
    _ ≤ ∫⁻ v, ∫⁻ u, (ENNReal.ofReal (atRisk v u) * (a v * a u)
          + ENNReal.ofReal (atRisk u v) * (a u * a v)) ∂ν ∂ν :=
        lintegral_mono fun v => lintegral_mono fun u => hpt v u
    _ = ∫⁻ v, ∫⁻ u, ENNReal.ofReal (atRisk v u) * (a v * a u) ∂ν ∂ν
          + ∫⁻ v, ∫⁻ u, ENNReal.ofReal (atRisk u v) * (a u * a v) ∂ν ∂ν := by
        rw [← lintegral_add_left (hAm.lintegral_prod_right (ν := ν))]
        refine lintegral_congr fun v => ?_
        have hmv : Measurable (fun u => ENNReal.ofReal (atRisk v u) * (a v * a u)) :=
          hAm.comp (measurable_const.prodMk measurable_id')
        exact lintegral_add_left hmv _
    _ = 2 * ∫⁻ v, ∫⁻ u, ENNReal.ofReal (atRisk v u) * (a v * a u) ∂ν ∂ν := by
        rw [hsw, two_mul]
    _ = 2 * ∫⁻ v, a v * ∫⁻ u, ENNReal.ofReal (atRisk v u) * a u ∂ν ∂ν := by
        rw [lintegral_congr hin]

/-- **The Stieltjes inequality behind the integrability of the censoring cumulative hazard**:
`Γ(y)² ≤ 2 ∫_{(−∞, y]} Γ dΓ` (atoms of `Γ` allowed). -/
theorem cumHaz_sq_le [SFinite μ] (hfm : Measurable (Function.uncurry f)) (y z : ℝ) :
    cumHaz μ f y z ^ 2
      ≤ 2 * ∫⁻ v, ENNReal.ofReal (atRisk v y * censHaz μ f v z) * cumHaz μ f v z ∂μ := by
  have ha : Measurable (fun v => ENNReal.ofReal (atRisk v y * censHaz μ f v z)) :=
    ENNReal.measurable_ofReal.comp
      ((measurable_atRisk.comp (measurable_id.prodMk measurable_const)).mul
        (measurable_censHaz_left hfm z))
  refine (sq_lintegral_le μ ha).trans (le_of_eq ?_)
  congr 1
  refine lintegral_congr fun v => ?_
  show ENNReal.ofReal (atRisk v y * censHaz μ f v z)
      * ∫⁻ u, ENNReal.ofReal (atRisk u v) * ENNReal.ofReal (atRisk u y * censHaz μ f u z) ∂μ
    = ENNReal.ofReal (atRisk v y * censHaz μ f v z) * cumHaz μ f v z
  by_cases hv : v ≤ y
  · congr 1
    unfold cumHaz
    refine lintegral_congr fun u => ?_
    rw [← ENNReal.ofReal_mul (atRisk_nonneg _ _)]
    congr 1
    by_cases hu : u ≤ v
    · rw [atRisk_of_le hu, atRisk_of_le (hu.trans hv)]; ring
    · rw [atRisk_of_lt (not_le.mp hu)]; ring
  · rw [atRisk_of_lt (not_le.mp hv), zero_mul, ENNReal.ofReal_zero, zero_mul, zero_mul]

/-- A censoring-compensator integrand is dominated by the cumulative hazard. -/
theorem lintegral_enorm_haz_le (hf0 : ∀ v z, 0 ≤ f v z) {g : ℝ → ℝ} {C : ℝ}
    (hg : ∀ v, |g v| ≤ C) (y z : ℝ) :
    ∫⁻ v, ‖atRisk v y * (g v * censHaz μ f v z)‖ₑ ∂μ ≤ ENNReal.ofReal C * cumHaz μ f y z := by
  unfold cumHaz
  rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun v => ?_
  have hC0 : 0 ≤ C := (abs_nonneg _).trans (hg v)
  have h1 := atRisk_nonneg v y
  have h2 := censHaz_nonneg (μ := μ) hf0 v z
  rw [Real.enorm_eq_ofReal_abs, ← ENNReal.ofReal_mul hC0]
  apply ENNReal.ofReal_le_ofReal
  rw [abs_mul, abs_mul, abs_of_nonneg h1, abs_of_nonneg h2]
  calc atRisk v y * (|g v| * censHaz μ f v z) = (atRisk v y * censHaz μ f v z) * |g v| := by ring
    _ ≤ (atRisk v y * censHaz μ f v z) * C := mul_le_mul_of_nonneg_left (hg v) (mul_nonneg h1 h2)
    _ = C * (atRisk v y * censHaz μ f v z) := by ring

theorem integrable_haz_of_lt_top [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) {g : ℝ → ℝ} (hg : IsBM g) {y z : ℝ} (hlt : cumHaz μ f y z < ∞) :
    Integrable (fun v => atRisk v y * (g v * censHaz μ f v z)) μ := by
  obtain ⟨hgm, C, hC⟩ := hg
  have hm : Measurable (fun v => atRisk v y * (g v * censHaz μ f v z)) :=
    (measurable_atRisk.comp (measurable_id.prodMk measurable_const)).mul
      (hgm.mul (measurable_censHaz_left hfm z))
  exact ⟨hm.aestronglyMeasurable,
    (lintegral_enorm_haz_le hf0 hC y z).trans_lt (ENNReal.mul_lt_top ENNReal.ofReal_lt_top hlt)⟩

end CensoringCalculus

/-- **The censoring mechanism of van der Vaart's model.** `f = f_{C|Z}` is a conditional
probability density of `C` given `Z` w.r.t. the common finite dominating measure `μ` (which may
carry the atom at `τ`; no other condition), and -- given `Z`, `T` and `C` independent, `T`
continuous -- the crude censoring hazard of the observed law is the net hazard
`dF_{C|Z}/P(C ≥ · | Z)` of `F_{C|Z}`: for every nonnegative measurable `c(v, z)`,
`E[(1 − Δ) c(Y, Z)] = E[∫_{(−∞,Y]} c(v, Z) dΓ_Z(v)]` (the censoring compensator identity, in
Tonelli form). No boundedness of the hazard is assumed. -/
structure CensoringLaw {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (Y D Z : Ω → ℝ)
    (μ : Measure ℝ) (f : ℝ → ℝ → ℝ) : Prop where
  μ_finite : IsFiniteMeasure μ
  f_meas : Measurable (Function.uncurry f)
  f_nonneg : ∀ v z, 0 ≤ f v z
  f_int : ∀ z, Integrable (fun v => f v z) μ
  f_prob : ∀ z, ∫ v, f v z ∂μ = 1
  compensatorC : ∀ c : ℝ → ℝ → ℝ≥0∞, Measurable (Function.uncurry c) →
    ∫⁻ ω, ENNReal.ofReal (1 - D ω) * c (Y ω) (Z ω) ∂P
      = ∫⁻ ω, ∫⁻ v, ENNReal.ofReal (atRisk v (Y ω) * censHaz μ f v (Z ω)) * c v (Z ω) ∂μ ∂P

section RefLaw

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K : ℝ}
  {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

namespace CoxScoreLawPW

theorem one_sub_D_nonneg (h : CoxScoreLawPW P Y D Z θ K Λ) (ω : Ω) : 0 ≤ 1 - D ω := by
  rcases h.D_bin ω with e | e <;> rw [e] <;> norm_num

theorem one_sub_D_le_one (h : CoxScoreLawPW P Y D Z θ K Λ) (ω : Ω) : 1 - D ω ≤ 1 := by
  rcases h.D_bin ω with e | e <;> rw [e] <;> norm_num

theorem ofReal_one_sub_D_le_one (h : CoxScoreLawPW P Y D Z θ K Λ) (ω : Ω) :
    ENNReal.ofReal (1 - D ω) ≤ 1 := by
  rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (h.one_sub_D_le_one ω)

/-- `E[Γ_Z((−∞, Y])] = P(Δ = 0) ≤ 1` (the compensator identity with `c ≡ 1`). -/
theorem lintegral_cumHaz_le_one (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] : ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ∂P ≤ 1 := by
  have e : ∫⁻ ω, ENNReal.ofReal (1 - D ω) * 1 ∂P
      = ∫⁻ ω, ∫⁻ v, ENNReal.ofReal (atRisk v (Y ω) * censHaz μ f v (Z ω)) * 1 ∂μ ∂P :=
    hC.compensatorC (fun _ _ => 1) measurable_const
  simp only [mul_one] at e
  calc ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ∂P = ∫⁻ ω, ENNReal.ofReal (1 - D ω) ∂P := e.symm
    _ ≤ ∫⁻ _ω, 1 ∂P := lintegral_mono fun ω => h.ofReal_one_sub_D_le_one ω
    _ = 1 := by rw [lintegral_const, measure_univ, one_mul]

theorem ae_cumHaz_lt_top (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] : ∀ᵐ ω ∂P, cumHaz μ f (Y ω) (Z ω) < ∞ := by
  haveI := hC.μ_finite
  have hm : Measurable (fun ω => cumHaz μ f (Y ω) (Z ω)) :=
    (measurable_cumHaz hC.f_meas).comp (h.Y_meas.prodMk h.Z_meas)
  exact ae_lt_top hm ((h.lintegral_cumHaz_le_one hC).trans_lt ENNReal.one_lt_top).ne

/-- **`E[Γ_Z((−∞, Y])²] ≤ 2`**, derived from the compensator identity (applied to `c = Γ`) and the
Stieltjes inequality `Γ² ≤ 2 ∫ Γ dΓ`: the censoring scores are in `L²` without any boundedness
of the censoring hazard and without `τ`. -/
theorem lintegral_cumHaz_sq_le_two (h : CoxScoreLawPW P Y D Z θ K Λ)
    (hC : CensoringLaw P Y D Z μ f) [IsProbabilityMeasure P] :
    ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ^ 2 ∂P ≤ 2 := by
  haveI := hC.μ_finite
  have e : ∫⁻ ω, ENNReal.ofReal (1 - D ω) * cumHaz μ f (Y ω) (Z ω) ∂P
      = ∫⁻ ω, ∫⁻ v, ENNReal.ofReal (atRisk v (Y ω) * censHaz μ f v (Z ω))
          * cumHaz μ f v (Z ω) ∂μ ∂P :=
    hC.compensatorC (fun v z => cumHaz μ f v z) (measurable_cumHaz hC.f_meas)
  calc ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ^ 2 ∂P
      ≤ ∫⁻ ω, 2 * ∫⁻ v, ENNReal.ofReal (atRisk v (Y ω) * censHaz μ f v (Z ω))
          * cumHaz μ f v (Z ω) ∂μ ∂P :=
        lintegral_mono fun ω => cumHaz_sq_le hC.f_meas (Y ω) (Z ω)
    _ = 2 * ∫⁻ ω, ENNReal.ofReal (1 - D ω) * cumHaz μ f (Y ω) (Z ω) ∂P := by
        rw [lintegral_const_mul' _ _ ENNReal.ofNat_ne_top, e]
    _ ≤ 2 * ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ∂P := by
        refine mul_le_mul_right (lintegral_mono fun ω => ?_) 2
        calc ENNReal.ofReal (1 - D ω) * cumHaz μ f (Y ω) (Z ω)
            ≤ 1 * cumHaz μ f (Y ω) (Z ω) :=
              mul_le_mul_left (h.ofReal_one_sub_D_le_one ω) _
          _ = cumHaz μ f (Y ω) (Z ω) := one_mul _
    _ ≤ 2 * 1 := mul_le_mul_right (h.lintegral_cumHaz_le_one hC) 2
    _ = 2 := mul_one 2

/-- The compensator part of a censoring score is integrable. -/
theorem integrable_censCum (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    Integrable (fun ω => cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω)) P := by
  haveI := hC.μ_finite
  obtain ⟨hcm, C, hCc⟩ := hc
  have hk : Measurable (Function.uncurry fun v z => c v z * censHaz μ f v z) :=
    hcm.mul (measurable_censHaz hC.f_meas)
  have hm : Measurable (fun ω => cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω)) :=
    (measurable_cum μ hk).comp (h.Y_meas.prodMk h.Z_meas)
  refine ⟨hm.aestronglyMeasurable, ?_⟩
  show ∫⁻ ω, ‖cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω)‖ₑ ∂P < ∞
  calc ∫⁻ ω, ‖cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω)‖ₑ ∂P
      ≤ ∫⁻ ω, ENNReal.ofReal C * cumHaz μ f (Y ω) (Z ω) ∂P := lintegral_mono fun ω =>
        (enorm_integral_le_lintegral_enorm _).trans
          (lintegral_enorm_haz_le hC.f_nonneg (fun v => hCc v _ (h.Z_bdd ω)) (Y ω) (Z ω))
    _ = ENNReal.ofReal C * ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ∂P :=
        lintegral_const_mul' _ _ ENNReal.ofReal_ne_top
    _ < ∞ := ENNReal.mul_lt_top ENNReal.ofReal_lt_top
        ((h.lintegral_cumHaz_le_one hC).trans_lt ENNReal.one_lt_top)

/-- The compensator part of a censoring score is in `L²(P)`. -/
theorem memLp_censCum (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    MemLp (fun ω => cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω)) 2 P := by
  haveI := hC.μ_finite
  have hi := h.integrable_censCum hC hc
  obtain ⟨hcm, C, hCc⟩ := hc
  rw [memLp_two_iff_integrable_sq hi.aestronglyMeasurable]
  refine ⟨hi.aestronglyMeasurable.pow 2, ?_⟩
  show ∫⁻ ω, ‖cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω) ^ 2‖ₑ ∂P < ∞
  calc ∫⁻ ω, ‖cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω) ^ 2‖ₑ ∂P
      ≤ ∫⁻ ω, (ENNReal.ofReal C * cumHaz μ f (Y ω) (Z ω)) ^ 2 ∂P := lintegral_mono fun ω => by
        rw [enorm_pow]
        exact pow_le_pow_left₀ (zero_le _) ((enorm_integral_le_lintegral_enorm _).trans
          (lintegral_enorm_haz_le hC.f_nonneg (fun v => hCc v _ (h.Z_bdd ω)) (Y ω) (Z ω))) 2
    _ = ENNReal.ofReal C ^ 2 * ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ^ 2 ∂P := by
        rw [← lintegral_const_mul' _ _ (ENNReal.pow_ne_top ENNReal.ofReal_ne_top)]
        exact lintegral_congr fun ω => by ring
    _ < ∞ := ENNReal.mul_lt_top (ENNReal.pow_lt_top ENNReal.ofReal_lt_top)
        ((h.lintegral_cumHaz_sq_le_two hC).trans_lt (lt_top_iff_ne_top.mpr ENNReal.ofNat_ne_top))

/-- The censoring compensator identity for bounded NONNEGATIVE directions, in real form. -/
theorem compensatorC_real_nonneg (h : CoxScoreLawPW P Y D Z θ K Λ)
    (hC : CensoringLaw P Y D Z μ f) [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ}
    (hc : MartDir K c) (hc0 : ∀ v z, 0 ≤ c v z) :
    ∫ ω, (1 - D ω) * c (Y ω) (Z ω) ∂P
      = ∫ ω, cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω) ∂P := by
  haveI := hC.μ_finite
  have hc' := hc
  obtain ⟨hcm, C, hCc⟩ := hc'
  have hL : IsBM (fun ω => (1 - D ω) * c (Y ω) (Z ω)) :=
    ((IsBM.const 1).sub h.isBM_D).mul (h.isBM_dir hc h.Y_meas)
  have hR := h.integrable_censCum hC hc
  have hLnn : ∀ ω, 0 ≤ (1 - D ω) * c (Y ω) (Z ω) := fun ω =>
    mul_nonneg (h.one_sub_D_nonneg ω) (hc0 _ _)
  have hRnn : ∀ ω, 0 ≤ cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω) := fun ω =>
    integral_nonneg fun v => mul_nonneg (atRisk_nonneg _ _)
      (mul_nonneg (hc0 _ _) (censHaz_nonneg hC.f_nonneg _ _))
  rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall hLnn)
      hL.1.aestronglyMeasurable,
    integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall hRnn) hR.aestronglyMeasurable]
  congr 1
  have e : ∫⁻ ω, ENNReal.ofReal (1 - D ω) * ENNReal.ofReal (c (Y ω) (Z ω)) ∂P
      = ∫⁻ ω, ∫⁻ v, ENNReal.ofReal (atRisk v (Y ω) * censHaz μ f v (Z ω))
          * ENNReal.ofReal (c v (Z ω)) ∂μ ∂P :=
    hC.compensatorC (fun v z => ENNReal.ofReal (c v z)) (ENNReal.measurable_ofReal.comp hcm)
  calc ∫⁻ ω, ENNReal.ofReal ((1 - D ω) * c (Y ω) (Z ω)) ∂P
      = ∫⁻ ω, ENNReal.ofReal (1 - D ω) * ENNReal.ofReal (c (Y ω) (Z ω)) ∂P :=
        lintegral_congr fun ω => ENNReal.ofReal_mul (h.one_sub_D_nonneg ω)
    _ = ∫⁻ ω, ∫⁻ v, ENNReal.ofReal (atRisk v (Y ω) * censHaz μ f v (Z ω))
          * ENNReal.ofReal (c v (Z ω)) ∂μ ∂P := e
    _ = ∫⁻ ω, ENNReal.ofReal (cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω)) ∂P := by
        refine lintegral_congr_ae ?_
        filter_upwards [h.ae_cumHaz_lt_top hC] with ω hω
        have hg : IsBM fun v => c v (Z ω) :=
          ⟨hcm.comp (measurable_id.prodMk measurable_const), C, fun v => hCc v _ (h.Z_bdd ω)⟩
        have hint := integrable_haz_of_lt_top hC.f_meas hC.f_nonneg hg hω
        show ∫⁻ v, ENNReal.ofReal (atRisk v (Y ω) * censHaz μ f v (Z ω))
            * ENNReal.ofReal (c v (Z ω)) ∂μ
          = ENNReal.ofReal (∫ v, atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω)) ∂μ)
        rw [ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall fun v =>
          mul_nonneg (atRisk_nonneg _ _) (mul_nonneg (hc0 _ _) (censHaz_nonneg hC.f_nonneg _ _)))]
        refine lintegral_congr fun v => ?_
        rw [← ENNReal.ofReal_mul (mul_nonneg (atRisk_nonneg _ _) (censHaz_nonneg hC.f_nonneg _ _))]
        congr 1; ring

/-- **The censoring compensator identity for bounded directions** (real form):
`E[(1 − Δ) c(Y, Z)] = E[∫_{(−∞,Y]} c(v, Z) dΓ_Z(v)]`. -/
theorem compensatorC_real (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    ∫ ω, (1 - D ω) * c (Y ω) (Z ω) ∂P
      = ∫ ω, cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω) ∂P := by
  haveI := hC.μ_finite
  have hc' := hc
  obtain ⟨hcm, C, hCc⟩ := hc'
  have hp : MartDir K (fun v z => max (c v z) 0) :=
    ⟨hcm.max measurable_const, C, fun v z hz => by
      rw [abs_of_nonneg (le_max_right _ _)]
      exact max_le ((le_abs_self _).trans (hCc v z hz)) ((abs_nonneg _).trans (hCc v z hz))⟩
  have hn : MartDir K (fun v z => max (-c v z) 0) :=
    ⟨hcm.neg.max measurable_const, C, fun v z hz => by
      rw [abs_of_nonneg (le_max_right _ _)]
      exact max_le ((neg_le_abs _).trans (hCc v z hz)) ((abs_nonneg _).trans (hCc v z hz))⟩
  have e1 : ∫ ω, (1 - D ω) * max (c (Y ω) (Z ω)) 0 ∂P
      = ∫ ω, cum μ (fun v => max (c v (Z ω)) 0 * censHaz μ f v (Z ω)) (Y ω) ∂P :=
    h.compensatorC_real_nonneg hC hp (fun _ _ => le_max_right _ _)
  have e2 : ∫ ω, (1 - D ω) * max (-c (Y ω) (Z ω)) 0 ∂P
      = ∫ ω, cum μ (fun v => max (-c v (Z ω)) 0 * censHaz μ f v (Z ω)) (Y ω) ∂P :=
    h.compensatorC_real_nonneg hC hn (fun _ _ => le_max_right _ _)
  have hbp : IsBM (fun ω => (1 - D ω) * max (c (Y ω) (Z ω)) 0) :=
    ((IsBM.const 1).sub h.isBM_D).mul (h.isBM_dir hp h.Y_meas)
  have hbn : IsBM (fun ω => (1 - D ω) * max (-c (Y ω) (Z ω)) 0) :=
    ((IsBM.const 1).sub h.isBM_D).mul (h.isBM_dir hn h.Y_meas)
  have hL : ∫ ω, (1 - D ω) * c (Y ω) (Z ω) ∂P
      = ∫ ω, (1 - D ω) * max (c (Y ω) (Z ω)) 0 ∂P
        - ∫ ω, (1 - D ω) * max (-c (Y ω) (Z ω)) 0 ∂P := by
    rw [← integral_sub hbp.integrable hbn.integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show (1 - D ω) * c (Y ω) (Z ω)
      = (1 - D ω) * max (c (Y ω) (Z ω)) 0 - (1 - D ω) * max (-c (Y ω) (Z ω)) 0
    linear_combination (-(1 - D ω)) * max_zero_sub_max_neg_zero_eq_self (c (Y ω) (Z ω))
  have hR : ∫ ω, cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω) ∂P
      = ∫ ω, cum μ (fun v => max (c v (Z ω)) 0 * censHaz μ f v (Z ω)) (Y ω) ∂P
        - ∫ ω, cum μ (fun v => max (-c v (Z ω)) 0 * censHaz μ f v (Z ω)) (Y ω) ∂P := by
    rw [← integral_sub (h.integrable_censCum hC hp) (h.integrable_censCum hC hn)]
    refine integral_congr_ae ?_
    filter_upwards [h.ae_cumHaz_lt_top hC] with ω hω
    have i1 := integrable_haz_of_lt_top hC.f_meas hC.f_nonneg
      (⟨(hcm.comp (measurable_id.prodMk measurable_const)).max measurable_const, C,
        fun v => by
          rw [abs_of_nonneg (le_max_right _ _)]
          exact max_le ((le_abs_self _).trans (hCc v _ (h.Z_bdd ω)))
            ((abs_nonneg _).trans (hCc v _ (h.Z_bdd ω)))⟩ :
        IsBM fun v => max (c v (Z ω)) 0) hω
    have i2 := integrable_haz_of_lt_top hC.f_meas hC.f_nonneg
      (⟨(hcm.comp (measurable_id.prodMk measurable_const)).neg.max measurable_const, C,
        fun v => by
          rw [abs_of_nonneg (le_max_right _ _)]
          exact max_le ((neg_le_abs _).trans (hCc v _ (h.Z_bdd ω)))
            ((abs_nonneg _).trans (hCc v _ (h.Z_bdd ω)))⟩ :
        IsBM fun v => max (-c v (Z ω)) 0) hω
    show ∫ v, atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω)) ∂μ
      = ∫ v, atRisk v (Y ω) * (max (c v (Z ω)) 0 * censHaz μ f v (Z ω)) ∂μ
        - ∫ v, atRisk v (Y ω) * (max (-c v (Z ω)) 0 * censHaz μ f v (Z ω)) ∂μ
    rw [← integral_sub i1 i2]
    refine integral_congr_ae (Filter.Eventually.of_forall fun v => ?_)
    show atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω))
      = atRisk v (Y ω) * (max (c v (Z ω)) 0 * censHaz μ f v (Z ω))
        - atRisk v (Y ω) * (max (-c v (Z ω)) 0 * censHaz μ f v (Z ω))
    linear_combination (-(atRisk v (Y ω) * censHaz μ f v (Z ω)))
      * max_zero_sub_max_neg_zero_eq_self (c v (Z ω))
  rw [hL, hR, e1, e2]

/-- A censoring score `M^C_c = (1 − Δ) c(Y, Z) − ∫_{(−∞,Y]} c(v, Z) dΓ_Z(v)` (`c` bounded
measurable) as a StatLean candidate: in `L²` because `E[Γ_Z((−∞,Y])²] ≤ 2`, mean zero by the
censoring compensator identity. -/
def censCRef (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] (c : ℝ → ℝ → ℝ) (hc : MartDir K c) : CandidateIF P where
  raw := fun ω => censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
  memLp2 := (((IsBM.const 1).sub h.isBM_D).mul (h.isBM_dir hc h.Y_meas)).memLp.sub
    (h.memLp_censCum hC hc)
  mean_zero := by
    show ∫ ω, ((1 - D ω) * c (Y ω) (Z ω)
      - cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω)) ∂P = 0
    rw [integral_sub (((IsBM.const 1).sub h.isBM_D).mul (h.isBM_dir hc h.Y_meas)).integrable
      (h.integrable_censCum hC hc), h.compensatorC_real hC hc, sub_self]

/-- **The martingale property at `v`**: for bounded `φ`,
`E[M_k · 1{v ≤ Y} φ(Z)] = −E[e^{θZ} (∫_{(−∞,v]} k(·, Z) dΛ) 1{v ≤ Y} φ(Z)]`
(the compensator identity and the tail identity). -/
theorem mart_weight (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {k : ℝ → ℝ → ℝ} (hk : MartDir K k) (v : ℝ) {φ : ℝ → ℝ} (hφ : IsBM φ) :
    ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * (atRisk v (Y ω) * φ (Z ω)) ∂P
      = -∫ ω, Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v
          * (atRisk v (Y ω) * φ (Z ω)) ∂P := by
  haveI := h.Λ_finite
  have hk' := hk
  obtain ⟨hkm, Ck, hCk⟩ := hk'
  have hφ' := hφ
  obtain ⟨hφm, Cφ, hCφ⟩ := hφ'
  have hH : MartDir K (fun t z => k t z * atRisk v t * φ z) :=
    (hk.mul (mart_atRisk_left K v)).mul ⟨hφm.comp measurable_snd, Cφ, fun _ z _ => hCφ z⟩
  have hcomp : ∫ ω, D ω * (k (Y ω) (Z ω) * atRisk v (Y ω) * φ (Z ω)) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω) * atRisk v t * φ (Z ω)) (Y ω) ∂P :=
    h.compensator _ hH
  have key : ∀ ω, cum Λ (fun t => k t (Z ω) * atRisk v t * φ (Z ω)) (Y ω)
      = φ (Z ω) * (atRisk v (Y ω)
          * (cum Λ (fun s => k s (Z ω)) (Y ω) - cum Λ (fun s => k s (Z ω)) v)) := by
    intro ω
    have hkω : IsBM (fun s => k s (Z ω)) :=
      ⟨hkm.comp (measurable_id'.prodMk measurable_const), Ck, fun s => hCk s _ (h.Z_bdd ω)⟩
    rw [← tail_eq Λ h.Λ_noAtoms hkω v (Y ω), ← integral_const_mul]
    unfold cum
    refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
    show atRisk s (Y ω) * (k s (Z ω) * atRisk v s * φ (Z ω))
      = φ (Z ω) * (atRisk s (Y ω) * atRisk v s * k s (Z ω))
    ring
  have hW : IsBM (fun ω => atRisk v (Y ω) * φ (Z ω)) :=
    (isBM_atRisk measurable_const h.Y_meas).mul (hφ.comp h.Z_meas)
  have i1 : Integrable (fun ω => D ω * (k (Y ω) (Z ω) * atRisk v (Y ω) * φ (Z ω))) P :=
    (h.isBM_D.mul (h.isBM_dir hH h.Y_meas)).integrable
  have i2 : Integrable (fun ω => Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) (Y ω)
      * (atRisk v (Y ω) * φ (Z ω))) P :=
    ((h.isBM_exp.mul (h.isBM_cum hk h.Y_meas)).mul hW).integrable
  have i3 : Integrable (fun ω => Real.exp (θ * Z ω)
      * cum Λ (fun t => k t (Z ω) * atRisk v t * φ (Z ω)) (Y ω)) P :=
    (h.isBM_exp.mul (h.isBM_cum hH h.Y_meas)).integrable
  have hpt : ∀ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * (atRisk v (Y ω) * φ (Z ω))
      = D ω * (k (Y ω) (Z ω) * atRisk v (Y ω) * φ (Z ω))
        - Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) (Y ω) * (atRisk v (Y ω) * φ (Z ω)) := by
    intro ω; unfold martFun; ring
  have hpt2 : ∀ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω) * atRisk v t * φ (Z ω)) (Y ω)
        - Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) (Y ω) * (atRisk v (Y ω) * φ (Z ω))
      = -(Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v * (atRisk v (Y ω) * φ (Z ω))) := by
    intro ω; rw [key ω]; ring
  rw [integral_congr_ae (Filter.Eventually.of_forall hpt), integral_sub i1 i2, hcomp,
    ← integral_sub i3 i2, integral_congr_ae (Filter.Eventually.of_forall hpt2), integral_neg]

theorem tendsto_clamp (x : ℝ) :
    Filter.Tendsto (fun n : ℕ => max (-(n : ℝ)) (min (n : ℝ) x)) Filter.atTop (nhds x) := by
  refine tendsto_const_nhds.congr' ?_
  rw [Filter.EventuallyEq, Filter.eventually_atTop]
  refine ⟨⌈|x|⌉₊, fun n hn => ?_⟩
  have h1 : |x| ≤ (n : ℝ) := (Nat.le_ceil _).trans (by exact_mod_cast hn)
  have h2 := le_abs_self x
  have h3 := neg_abs_le x
  show x = max (-(n : ℝ)) (min (n : ℝ) x)
  rw [min_eq_right (by linarith), max_eq_right (by linarith)]

theorem abs_clamp_le (n : ℕ) (x : ℝ) : |max (-(n : ℝ)) (min (n : ℝ) x)| ≤ |x| := by
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rw [abs_le]
  constructor
  · exact le_max_of_le_right (le_min (by linarith [abs_nonneg x]) (neg_abs_le x))
  · exact max_le (by linarith [abs_nonneg x]) ((min_le_right _ _).trans (le_abs_self x))

theorem abs_clamp_le_n (n : ℕ) (x : ℝ) : |max (-(n : ℝ)) (min (n : ℝ) x)| ≤ n := by
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rw [abs_le]
  exact ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

/-- **The martingale property at `v` for an INTEGRABLE weight** (dominated convergence over the
truncations of `φ`): needed because the censoring hazard `φ(z) = c(v, z) γ(v, z)` may be
unbounded in `z`. -/
theorem mart_weight_int (h : CoxScoreLawPW P Y D Z θ K Λ) [IsProbabilityMeasure P]
    {k : ℝ → ℝ → ℝ} (hk : MartDir K k) (v : ℝ) {φ : ℝ → ℝ} (hφm : Measurable φ)
    (hφi : Integrable (fun ω => atRisk v (Y ω) * φ (Z ω)) P) :
    ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * (atRisk v (Y ω) * φ (Z ω)) ∂P
      = -∫ ω, Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v
          * (atRisk v (Y ω) * φ (Z ω)) ∂P := by
  haveI := h.Λ_finite
  have hφnm : ∀ n : ℕ, Measurable (fun x => max (-(n : ℝ)) (min (n : ℝ) (φ x))) := fun n =>
    measurable_const.max (measurable_const.min hφm)
  have hφnBM : ∀ n : ℕ, IsBM (fun x => max (-(n : ℝ)) (min (n : ℝ) (φ x))) := fun n =>
    ⟨hφnm n, n, fun x => abs_clamp_le_n n (φ x)⟩
  have eqn : ∀ n : ℕ, ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω)
        * (atRisk v (Y ω) * max (-(n : ℝ)) (min (n : ℝ) (φ (Z ω)))) ∂P
      = -∫ ω, Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v
          * (atRisk v (Y ω) * max (-(n : ℝ)) (min (n : ℝ) (φ (Z ω)))) ∂P :=
    fun n => h.mart_weight hk v (hφnBM n)
  obtain ⟨hMm, CM, hCM⟩ := h.isBM_mart hk
  obtain ⟨hEm, CE, hCE⟩ : IsBM (fun ω => Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v) :=
    h.isBM_exp.mul (h.isBM_cum hk (measurable_const : Measurable fun _ : Ω => v))
  have hWm : ∀ n : ℕ, Measurable (fun ω => atRisk v (Y ω)
      * max (-(n : ℝ)) (min (n : ℝ) (φ (Z ω)))) := fun n =>
    (measurable_atRisk.comp (measurable_const.prodMk h.Y_meas)).mul ((hφnm n).comp h.Z_meas)
  have hlim : ∀ ω, Filter.Tendsto (fun n : ℕ => atRisk v (Y ω)
      * max (-(n : ℝ)) (min (n : ℝ) (φ (Z ω)))) Filter.atTop
      (nhds (atRisk v (Y ω) * φ (Z ω))) := fun ω => (tendsto_clamp (φ (Z ω))).const_mul _
  have hbnd : ∀ (n : ℕ) ω, |atRisk v (Y ω) * max (-(n : ℝ)) (min (n : ℝ) (φ (Z ω)))|
      ≤ |atRisk v (Y ω) * φ (Z ω)| := fun n ω => by
    rw [abs_mul, abs_mul]
    exact mul_le_mul_of_nonneg_left (abs_clamp_le n _) (abs_nonneg _)
  have hL := tendsto_integral_of_dominated_convergence
    (F := fun (n : ℕ) ω => martFun Λ θ k (Y ω) (D ω) (Z ω)
      * (atRisk v (Y ω) * max (-(n : ℝ)) (min (n : ℝ) (φ (Z ω)))))
    (f := fun ω => martFun Λ θ k (Y ω) (D ω) (Z ω) * (atRisk v (Y ω) * φ (Z ω)))
    (fun ω => CM * |atRisk v (Y ω) * φ (Z ω)|)
    (fun n => (hMm.mul (hWm n)).aestronglyMeasurable) (hφi.abs.const_mul CM)
    (fun n => Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_mul (hCM ω) (hbnd n ω) (abs_nonneg _) ((abs_nonneg _).trans (hCM ω)))
    (Filter.Eventually.of_forall fun ω => (hlim ω).const_mul _)
  have hR := tendsto_integral_of_dominated_convergence
    (F := fun (n : ℕ) ω => Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v
      * (atRisk v (Y ω) * max (-(n : ℝ)) (min (n : ℝ) (φ (Z ω)))))
    (f := fun ω => Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v
      * (atRisk v (Y ω) * φ (Z ω)))
    (fun ω => CE * |atRisk v (Y ω) * φ (Z ω)|)
    (fun n => (hEm.mul (hWm n)).aestronglyMeasurable) (hφi.abs.const_mul CE)
    (fun n => Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_mul (hCE ω) (hbnd n ω) (abs_nonneg _) ((abs_nonneg _).trans (hCE ω)))
    (Filter.Eventually.of_forall fun ω => (hlim ω).const_mul _)
  exact tendsto_nhds_unique (hL.congr eqn) hR.neg

/-- Integrability on `P ⊗ μ` of a bounded multiple of the censoring hazard integrand. -/
theorem integrable_prod_haz (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {B : Ω × ℝ → ℝ} (hBm : Measurable B) {C : ℝ}
    (hB : ∀ q, |B q| ≤ C) :
    Integrable (fun q : Ω × ℝ => B q * (atRisk q.2 (Y q.1) * censHaz μ f q.2 (Z q.1)))
      (P.prod μ) := by
  haveI := hC.μ_finite
  have hm : Measurable (fun q : Ω × ℝ => B q * (atRisk q.2 (Y q.1) * censHaz μ f q.2 (Z q.1))) :=
    hBm.mul ((measurable_atRisk.comp (measurable_snd.prodMk (h.Y_meas.comp measurable_fst))).mul
      ((measurable_censHaz hC.f_meas).comp
        (measurable_snd.prodMk (h.Z_meas.comp measurable_fst))))
  refine ⟨hm.aestronglyMeasurable, ?_⟩
  show ∫⁻ q, ‖B q * (atRisk q.2 (Y q.1) * censHaz μ f q.2 (Z q.1))‖ₑ ∂(P.prod μ) < ∞
  rw [lintegral_prod _ hm.enorm.aemeasurable]
  calc ∫⁻ ω, ∫⁻ v, ‖B (ω, v) * (atRisk v (Y ω) * censHaz μ f v (Z ω))‖ₑ ∂μ ∂P
      ≤ ∫⁻ ω, ENNReal.ofReal C * cumHaz μ f (Y ω) (Z ω) ∂P := lintegral_mono fun ω => by
        unfold cumHaz
        rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
        refine lintegral_mono fun v => ?_
        have hC0 : 0 ≤ C := (abs_nonneg _).trans (hB (ω, v))
        have h1 := atRisk_nonneg v (Y ω)
        have h2 := censHaz_nonneg (μ := μ) hC.f_nonneg v (Z ω)
        rw [Real.enorm_eq_ofReal_abs, ← ENNReal.ofReal_mul hC0]
        apply ENNReal.ofReal_le_ofReal
        rw [abs_mul, abs_mul, abs_of_nonneg h1, abs_of_nonneg h2]
        exact mul_le_mul_of_nonneg_right (hB (ω, v)) (mul_nonneg h1 h2)
    _ = ENNReal.ofReal C * ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ∂P :=
        lintegral_const_mul' _ _ ENNReal.ofReal_ne_top
    _ < ∞ := ENNReal.mul_lt_top ENNReal.ofReal_lt_top
        ((h.lintegral_cumHaz_le_one hC).trans_lt ENNReal.one_lt_top)

/-- **Every `T*`-martingale integral is orthogonal to every censoring score**, `E[M_k M^C_c] = 0`,
with the censoring hazard possibly unbounded: the counting part by the censoring compensator
identity, the compensator part by Fubini over `v` and the martingale property at `v`. -/
theorem mart_censRef_orth (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {k c : ℝ → ℝ → ℝ} (hk : MartDir K k) (hc : MartDir K c) :
    ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P
      = 0 := by
  haveI := h.Λ_finite
  haveI := hC.μ_finite
  have hk' := hk
  obtain ⟨hkm, Ck, hCk⟩ := hk'
  have hc' := hc
  obtain ⟨hcm, Cc, hCc⟩ := hc'
  obtain ⟨hMm, CM, hCM⟩ := h.isBM_mart hk
  have hKd : MartDir K (fun v z => cum Λ (fun s => k s z) v) :=
    ⟨measurable_cum Λ hkm, Ck * Λ.real Set.univ,
      fun t z hz => abs_cum_le Λ (fun s => hCk s z hz) t⟩
  have hc2 : MartDir K (fun v z => Real.exp (θ * z) * cum Λ (fun s => k s z) v * c v z) :=
    ((mart_exp θ K).mul hKd).mul hc
  obtain ⟨hc2m, C2, hC2⟩ := hc2
  -- (a) the counting part of the censoring score
  have ha : ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * ((1 - D ω) * c (Y ω) (Z ω)) ∂P
      = -∫ ω, cum μ (fun v => Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v * c v (Z ω)
          * censHaz μ f v (Z ω)) (Y ω) ∂P := by
    have e : ∫ ω, (1 - D ω) * (Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) (Y ω)
          * c (Y ω) (Z ω)) ∂P
        = ∫ ω, cum μ (fun v => Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v * c v (Z ω)
          * censHaz μ f v (Z ω)) (Y ω) ∂P :=
      h.compensatorC_real hC ((mart_exp θ K).mul hKd |>.mul hc)
    rw [← e, ← integral_neg]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show martFun Λ θ k (Y ω) (D ω) (Z ω) * ((1 - D ω) * c (Y ω) (Z ω))
      = -((1 - D ω) * (Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) (Y ω) * c (Y ω) (Z ω)))
    unfold martFun
    rcases h.D_bin ω with e | e <;> rw [e] <;> ring
  -- (b) the compensator part: Fubini over `v` and the martingale property at each `v`
  have hb : ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω)
        * cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω) ∂P
      = -∫ ω, cum μ (fun v => Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v * c v (Z ω)
          * censHaz μ f v (Z ω)) (Y ω) ∂P := by
    have hF : Integrable (Function.uncurry fun (ω : Ω) (v : ℝ) =>
        martFun Λ θ k (Y ω) (D ω) (Z ω)
          * (atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω)))) (P.prod μ) := by
      have hB : Measurable (fun q : Ω × ℝ => martFun Λ θ k (Y q.1) (D q.1) (Z q.1)
          * c q.2 (Z q.1)) :=
        (hMm.comp measurable_fst).mul
          (hcm.comp (measurable_snd.prodMk (h.Z_meas.comp measurable_fst)))
      refine (h.integrable_prod_haz hC hB (C := CM * Cc) (fun q => ?_)).congr
        (Filter.Eventually.of_forall fun q => ?_)
      · rw [abs_mul]
        exact mul_le_mul (hCM q.1) (hCc _ _ (h.Z_bdd q.1)) (abs_nonneg _)
          ((abs_nonneg _).trans (hCM q.1))
      · show martFun Λ θ k (Y q.1) (D q.1) (Z q.1) * c q.2 (Z q.1)
            * (atRisk q.2 (Y q.1) * censHaz μ f q.2 (Z q.1))
          = martFun Λ θ k (Y q.1) (D q.1) (Z q.1)
            * (atRisk q.2 (Y q.1) * (c q.2 (Z q.1) * censHaz μ f q.2 (Z q.1)))
        ring
    have hG : Integrable (Function.uncurry fun (ω : Ω) (v : ℝ) =>
        Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v
          * (atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω)))) (P.prod μ) := by
      have hB : Measurable (fun q : Ω × ℝ => Real.exp (θ * Z q.1)
          * cum Λ (fun s => k s (Z q.1)) q.2 * c q.2 (Z q.1)) :=
        hc2m.comp (measurable_snd.prodMk (h.Z_meas.comp measurable_fst))
      refine (h.integrable_prod_haz hC hB (C := C2) (fun q => hC2 _ _ (h.Z_bdd q.1))).congr
        (Filter.Eventually.of_forall fun q => ?_)
      show Real.exp (θ * Z q.1) * cum Λ (fun s => k s (Z q.1)) q.2 * c q.2 (Z q.1)
          * (atRisk q.2 (Y q.1) * censHaz μ f q.2 (Z q.1))
        = Real.exp (θ * Z q.1) * cum Λ (fun s => k s (Z q.1)) q.2
          * (atRisk q.2 (Y q.1) * (c q.2 (Z q.1) * censHaz μ f q.2 (Z q.1)))
      ring
    have hW : Integrable (fun q : Ω × ℝ =>
        atRisk q.2 (Y q.1) * (c q.2 (Z q.1) * censHaz μ f q.2 (Z q.1))) (P.prod μ) := by
      have hB : Measurable (fun q : Ω × ℝ => c q.2 (Z q.1)) :=
        hcm.comp (measurable_snd.prodMk (h.Z_meas.comp measurable_fst))
      refine (h.integrable_prod_haz hC hB (C := Cc) (fun q => hCc _ _ (h.Z_bdd q.1))).congr
        (Filter.Eventually.of_forall fun q => ?_)
      show c q.2 (Z q.1) * (atRisk q.2 (Y q.1) * censHaz μ f q.2 (Z q.1))
        = atRisk q.2 (Y q.1) * (c q.2 (Z q.1) * censHaz μ f q.2 (Z q.1))
      ring
    have e1 : ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω)
          * cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω) ∂P
        = ∫ ω, ∫ v, martFun Λ θ k (Y ω) (D ω) (Z ω)
          * (atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω))) ∂μ ∂P :=
      integral_congr_ae (Filter.Eventually.of_forall fun ω => by
        show martFun Λ θ k (Y ω) (D ω) (Z ω)
            * ∫ v, atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω)) ∂μ
          = ∫ v, martFun Λ θ k (Y ω) (D ω) (Z ω)
            * (atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω))) ∂μ
        rw [← integral_const_mul])
    have hae : ∀ᵐ v ∂μ, ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω)
          * (atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω))) ∂P
        = -∫ ω, Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v
          * (atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω))) ∂P := by
      filter_upwards [hW.prod_left_ae] with v hv
      have hφm : Measurable (fun z => c v z * censHaz μ f v z) :=
        (hcm.comp (measurable_const.prodMk measurable_id)).mul
          ((measurable_censHaz hC.f_meas).comp (measurable_const.prodMk measurable_id))
      exact h.mart_weight_int hk v hφm hv
    rw [e1, integral_integral_swap hF, integral_congr_ae hae, integral_neg,
      ← integral_integral_swap hG]
    congr 1
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show ∫ v, Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v
        * (atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω))) ∂μ
      = ∫ v, atRisk v (Y ω) * (Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v * c v (Z ω)
        * censHaz μ f v (Z ω)) ∂μ
    refine integral_congr_ae (Filter.Eventually.of_forall fun v => ?_)
    show Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v
        * (atRisk v (Y ω) * (c v (Z ω) * censHaz μ f v (Z ω)))
      = atRisk v (Y ω) * (Real.exp (θ * Z ω) * cum Λ (fun s => k s (Z ω)) v * c v (Z ω)
        * censHaz μ f v (Z ω))
    ring
  -- assemble
  have i1 : Integrable (fun ω => martFun Λ θ k (Y ω) (D ω) (Z ω)
      * ((1 - D ω) * c (Y ω) (Z ω))) P :=
    ((h.isBM_mart hk).mul (((IsBM.const 1).sub h.isBM_D).mul (h.isBM_dir hc h.Y_meas))).integrable
  have i2 : Integrable (fun ω => martFun Λ θ k (Y ω) (D ω) (Z ω)
      * cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω)) P :=
    (h.integrable_censCum hC hc).bdd_mul hMm.aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hCM ω)
  have split : ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω)
        * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P
      = ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω) * ((1 - D ω) * c (Y ω) (Z ω)) ∂P
        - ∫ ω, martFun Λ θ k (Y ω) (D ω) (Z ω)
          * cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω) ∂P := by
    rw [← integral_sub i1 i2]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show martFun Λ θ k (Y ω) (D ω) (Z ω) * ((1 - D ω) * c (Y ω) (Z ω)
        - cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω))
      = martFun Λ θ k (Y ω) (D ω) (Z ω) * ((1 - D ω) * c (Y ω) (Z ω))
        - martFun Λ θ k (Y ω) (D ω) (Z ω) * cum μ (fun v => c v (Z ω) * censHaz μ f v (Z ω)) (Y ω)
    ring
  rw [split, ha, hb, sub_self]

/-- Products of a bounded function with a censoring score are integrable. -/
theorem integrable_mul_censRef (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) {B : Ω → ℝ} (hB : IsBM B) :
    Integrable (fun ω => B ω * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)) P := by
  obtain ⟨hBm, CB, hCB⟩ := hB
  exact ((h.censCRef hC c hc).memLp2.integrable one_le_two).bdd_mul hBm.aestronglyMeasurable
    (Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hCB ω)

/-- **The efficient score is orthogonal to every censoring score** (no bounded hazard). -/
theorem effScore_censRef (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    ∫ ω, effScore P Λ θ Y D Z ω * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P = 0 := by
  have split : ∫ ω, effScore P Λ θ Y D Z ω * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P
      = ∫ ω, ellDot Λ θ Y D Z ω * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P
        - ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω
            * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P := by
    rw [← integral_sub (h.integrable_mul_censRef hC hc h.isBM_ellDot)
      (h.integrable_mul_censRef hC hc (h.isBM_scoreOp h.aStar_timeDir))]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show effScore P Λ θ Y D Z ω * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
      = ellDot Λ θ Y D Z ω * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
        - scoreOp Λ θ Y D Z (aStar P θ Y Z) ω * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
    unfold effScore; ring
  have o1 : ∫ ω, ellDot Λ θ Y D Z ω * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P = 0 :=
    h.mart_censRef_orth hC (mart_id K) hc
  have o2 : ∫ ω, scoreOp Λ θ Y D Z (aStar P θ Y Z) ω
      * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P = 0 :=
    h.mart_censRef_orth hC h.aStar_timeDir.mart hc
  rw [split, o1, o2, sub_zero]

/-- Censoring scores are orthogonal to the covariate scores. -/
theorem censRef_cov (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) {b : ℝ → ℝ} (hb : TimeDir b) :
    ∫ ω, censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) * b (Z ω) ∂P = 0 := by
  have hb' := hb
  obtain ⟨hbm, Cb, hCb⟩ := hb'
  have hcb : MartDir K (fun v z => c v z * b z) :=
    hc.mul ⟨hbm.comp measurable_snd, Cb, fun _ z _ => hCb z⟩
  have e : ∫ ω, (1 - D ω) * (c (Y ω) (Z ω) * b (Z ω)) ∂P
      = ∫ ω, cum μ (fun v => c v (Z ω) * b (Z ω) * censHaz μ f v (Z ω)) (Y ω) ∂P :=
    h.compensatorC_real hC hcb
  have hpt : ∀ ω, censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) * b (Z ω)
      = (1 - D ω) * (c (Y ω) (Z ω) * b (Z ω))
        - cum μ (fun v => c v (Z ω) * b (Z ω) * censHaz μ f v (Z ω)) (Y ω) := by
    intro ω
    simp only [censFun, cum]
    rw [sub_mul, ← integral_mul_const]
    congr 1
    · ring
    · congr 1; funext v; ring
  rw [integral_congr_ae (Filter.Eventually.of_forall hpt),
    integral_sub (((IsBM.const 1).sub h.isBM_D).mul (h.isBM_dir hcb h.Y_meas)).integrable
      (h.integrable_censCum hC hcb), e, sub_self]

/-- The `L²₀` inner product with a censoring score. -/
theorem inner_eif_censRef (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    ⟪h.eifC.toL2ZeroMean, (h.censCRef hC c hc).toL2ZeroMean⟫_ℝ = 0 := by
  rw [inner_candidate, ← zero_div (effInfo P Λ θ Y Z), ← h.effScore_censRef hC hc,
    ← integral_div]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  show eifRaw P Λ θ Y D Z ω * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
    = effScore P Λ θ Y D Z ω * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) / effInfo P Λ θ Y Z
  unfold eifRaw; ring

/-- **The censoring scores are orthogonal to the declared tangent span `T` of headline A**
(θ-score, baseline-hazard scores, covariate scores). -/
theorem censRef_orth_tangent (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    ∀ g ∈ h.tangent, ⟪(h.censCRef hC c hc).toL2ZeroMean, g⟫_ℝ = 0 := by
  intro g hg
  induction hg using Submodule.span_induction with
  | mem x hx =>
    rcases hx with hx | hx
    · subst hx
      rw [thetaGen, inner_candidate]
      show ∫ ω, censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
          * martFun Λ θ (fun _ z => z) (Y ω) (D ω) (Z ω) ∂P = 0
      rw [← h.mart_censRef_orth hC (mart_id K) hc]
      exact integral_congr_ae (Filter.Eventually.of_forall fun ω => mul_comm _ _)
    · rcases hx with ⟨a, ha, rfl⟩ | ⟨b, hb, rfl⟩
      · rw [inner_candidate]
        show ∫ ω, censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
            * martFun Λ θ (fun s _ => a s) (Y ω) (D ω) (Z ω) ∂P = 0
        rw [← h.mart_censRef_orth hC ha.mart hc]
        exact integral_congr_ae (Filter.Eventually.of_forall fun ω => mul_comm _ _)
      · rw [inner_candidate]
        show ∫ ω, censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
            * (b (Z ω) - ∫ ω', b (Z ω') ∂P) ∂P = 0
        have hM : Integrable (fun ω => censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)) P :=
          (h.censCRef hC c hc).memLp2.integrable one_le_two
        have hbZ : IsBM (fun ω => b (Z ω)) := hb.isBM.comp h.Z_meas
        have i1 := h.integrable_mul_censRef hC hc hbZ
        have e : ∫ ω, censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
            * (b (Z ω) - ∫ ω', b (Z ω') ∂P) ∂P
          = ∫ ω, b (Z ω) * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P
            - (∫ ω', b (Z ω') ∂P) * ∫ ω, censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P := by
          rw [← integral_const_mul, ← integral_sub i1 (hM.const_mul _)]
          refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
          show censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) * (b (Z ω) - ∫ ω', b (Z ω') ∂P)
            = b (Z ω) * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
              - (∫ ω', b (Z ω') ∂P) * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω)
          ring
        have e2 : ∫ ω, b (Z ω) * censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P = 0 := by
          rw [← h.censRef_cov hC hc hb]
          exact integral_congr_ae (Filter.Eventually.of_forall fun ω => mul_comm _ _)
        have e3 : ∫ ω, censFun μ (censHaz μ f) c (Y ω) (D ω) (Z ω) ∂P = 0 :=
          (h.censCRef hC c hc).mean_zero
        rw [e, e2, e3, mul_zero, sub_zero]
  | zero => exact inner_zero_right _
  | add x y hx hy ihx ihy =>
    have e : ⟪(h.censCRef hC c hc).toL2ZeroMean, x + y⟫_ℝ
        = ⟪(h.censCRef hC c hc).toL2ZeroMean, x⟫_ℝ
          + ⟪(h.censCRef hC c hc).toL2ZeroMean, y⟫_ℝ := inner_add_right _ _ _
    rw [e, ihx, ihy, add_zero]
  | smul r x hx ihx =>
    have e : ⟪(h.censCRef hC c hc).toL2ZeroMean, r • x⟫_ℝ
        = r * ⟪(h.censCRef hC c hc).toL2ZeroMean, x⟫_ℝ :=
      real_inner_smul_right (h.censCRef hC c hc).toL2ZeroMean x r
    rw [e, ihx, mul_zero]

/-- A NONZERO censoring score is NOT in the declared tangent span `T` of headline A: the
censoring scores are genuinely new tangent directions of the full model. -/
theorem censRef_not_mem_tangent (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ} (hc : MartDir K c)
    (hne : (h.censCRef hC c hc).toL2ZeroMean ≠ 0) :
    (h.censCRef hC c hc).toL2ZeroMean ∉ h.tangent := fun hmem =>
  hne (inner_self_eq_zero.mp (h.censRef_orth_tangent hC hc _ hmem))

/-- The nuisance scores of van der Vaart's FULL model: baseline hazard, covariate law, and the
censoring law (all bounded censoring directions; no bounded hazard). -/
def nuisGenRef (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] : Set ↥(L2ZeroMean P) :=
  h.nuisGen ∪ {x | ∃ (c : ℝ → ℝ → ℝ) (hc : MartDir K c), x = (h.censCRef hC c hc).toL2ZeroMean}

/-- **The full tangent span of van der Vaart's model**
`span({ℓ̇} ∪ {B a} ∪ {b(Z) − E b(Z)} ∪ {M^C_c})`. -/
def tangentRef (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] : Submodule ℝ ↥(L2ZeroMean P) :=
  Submodule.span ℝ (insert h.thetaGen (h.nuisGenRef hC))

theorem thetaGen_mem_ref (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] : h.thetaGen ∈ h.tangentRef hC :=
  Submodule.subset_span (Set.mem_insert _ _)

theorem nuisGenRef_mem (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {x : ↥(L2ZeroMean P)} (hx : x ∈ h.nuisGenRef hC) :
    x ∈ h.tangentRef hC :=
  Submodule.subset_span (Set.mem_insert_of_mem _ hx)

/-- The declared tangent span `T` of headline A is contained in the full span. -/
theorem tangent_le_tangentRef (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] : h.tangent ≤ h.tangentRef hC :=
  Submodule.span_mono (Set.insert_subset_insert Set.subset_union_left)

/-- REPRESENTATION on the full span. -/
theorem eif_represents_ref (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] (dψ : ↥(h.tangentRef hC) →L[ℝ] ℝ)
    (h1 : dψ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1)
    (h0 : ∀ x (hx : x ∈ h.nuisGenRef hC), dψ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0) :
    ∀ g : ↥(h.tangentRef hC), ⟪h.eifC.toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ = dψ g := by
  rintro ⟨g, hg⟩
  induction hg using Submodule.span_induction with
  | mem x hx =>
    show ⟪h.eifC.toL2ZeroMean, x⟫_ℝ = dψ ⟨x, _⟩
    rcases hx with hx | hx
    · subst hx; rw [h.inner_eif_theta]; exact h1.symm
    · rcases hx with (⟨a, ha, rfl⟩ | ⟨b, hb, rfl⟩) | ⟨c, hc, rfl⟩
      · rw [h.inner_eif_scoreOp ha]; exact (h0 _ (Or.inl (Or.inl ⟨a, ha, rfl⟩))).symm
      · rw [h.inner_eif_cov hb]; exact (h0 _ (Or.inl (Or.inr ⟨b, hb, rfl⟩))).symm
      · rw [h.inner_eif_censRef hC hc]; exact (h0 _ (Or.inr ⟨c, hc, rfl⟩)).symm
  | zero =>
    show ⟪h.eifC.toL2ZeroMean, (0 : ↥(L2ZeroMean P))⟫_ℝ = dψ (0 : ↥(h.tangentRef hC))
    have e : ⟪h.eifC.toL2ZeroMean, (0 : ↥(L2ZeroMean P))⟫_ℝ = 0 := inner_zero_right _
    rw [e, map_zero]
  | add x y hx hy ihx ihy =>
    have ihx' : ⟪h.eifC.toL2ZeroMean, x⟫_ℝ = dψ ⟨x, hx⟩ := ihx
    have ihy' : ⟪h.eifC.toL2ZeroMean, y⟫_ℝ = dψ ⟨y, hy⟩ := ihy
    show ⟪h.eifC.toL2ZeroMean, x + y⟫_ℝ = dψ (⟨x, hx⟩ + ⟨y, hy⟩)
    have e : ⟪h.eifC.toL2ZeroMean, x + y⟫_ℝ
        = ⟪h.eifC.toL2ZeroMean, x⟫_ℝ + ⟪h.eifC.toL2ZeroMean, y⟫_ℝ := inner_add_right _ _ _
    rw [e, ihx', ihy', map_add]
  | smul r x hx ihx =>
    have ihx' : ⟪h.eifC.toL2ZeroMean, x⟫_ℝ = dψ ⟨x, hx⟩ := ihx
    show ⟪h.eifC.toL2ZeroMean, r • x⟫_ℝ = dψ (r • ⟨x, hx⟩)
    have e : ⟪h.eifC.toL2ZeroMean, r • x⟫_ℝ = r * ⟪h.eifC.toL2ZeroMean, x⟫_ℝ :=
      real_inner_smul_right h.eifC.toL2ZeroMean x r
    rw [e, ihx', map_smul, smul_eq_mul]

/-- TANGENT MEMBERSHIP in the full span. -/
theorem eif_mem_ref (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] : h.eifC.toL2ZeroMean ∈ h.tangentRef hC :=
  h.tangent_le_tangentRef hC h.eif_mem

/-- **HEADLINE (van der Vaart's full model, no bounded censoring hazard).** Under `CoxScoreLawPW`
and van der Vaart's censoring mechanism `CensoringLaw` (conditional censoring density w.r.t. a
common finite dominating measure, crude = net censoring hazard), `φ = Ĩ⁻¹ (ℓ̇ − B a*)` is the
efficient influence function relative to the FULL tangent span (θ, baseline hazard, covariate
law, censoring law) and any θ-coordinate `dψ`. -/
theorem cox_full_isEIF_ref (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] (dψ : ↥(h.tangentRef hC) →L[ℝ] ℝ)
    (h1 : dψ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1)
    (h0 : ∀ x (hx : x ∈ h.nuisGenRef hC), dψ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P (h.tangentRef hC) dψ h.eifC.toL2ZeroMean :=
  EIF.candidate_isEIF_of_membership (h.eif_represents_ref hC dψ h1 h0) (h.eif_mem_ref hC)

/-- The θ-coordinate EXISTS on the full span (this needs `Ĩ ≠ 0`). -/
theorem exists_thetaCoord_ref (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] :
    ∃ dψ : ↥(h.tangentRef hC) →L[ℝ] ℝ, dψ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1 ∧
      ∀ x (hx : x ∈ h.nuisGenRef hC), dψ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0 := by
  refine ⟨(innerSL ℝ h.eifC.toL2ZeroMean).comp (h.tangentRef hC).subtypeL, ?_, ?_⟩
  · simp only [ContinuousLinearMap.coe_comp', Function.comp_apply, innerSL_apply_apply]
    exact h.inner_eif_theta
  · intro x hx
    simp only [ContinuousLinearMap.coe_comp', Function.comp_apply, innerSL_apply_apply]
    rcases hx with (⟨a, ha, rfl⟩ | ⟨b, hb, rfl⟩) | ⟨c, hc, rfl⟩
    · exact h.inner_eif_scoreOp ha
    · exact h.inner_eif_cov hb
    · exact h.inner_eif_censRef hC hc

/-- ... and it is UNIQUE on the full span. -/
theorem thetaCoord_unique_ref (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] (dψ₁ dψ₂ : ↥(h.tangentRef hC) →L[ℝ] ℝ)
    (h₁ : dψ₁ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1)
    (h₀ : ∀ x (hx : x ∈ h.nuisGenRef hC), dψ₁ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0)
    (h₂ : dψ₂ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1)
    (h₀' : ∀ x (hx : x ∈ h.nuisGenRef hC), dψ₂ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0) : dψ₁ = dψ₂ :=
  ContinuousLinearMap.ext fun g =>
    (h.eif_represents_ref hC dψ₁ h₁ h₀ g).symm.trans (h.eif_represents_ref hC dψ₂ h₂ h₀' g)

variable {L0 L1 L2 : ℝ → ℝ → ℝ} {Lam : ℝ → ℝ}

/-- **The certificate shape on the full span**: the PRINTED candidate is the EIF relative to the
full tangent span of van der Vaart's model. -/
theorem printed_isEIF_ref (h : CoxScoreLawPW P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] (r : Registered P Y Z θ Λ L0 L1 L2 Lam)
    (dψ : ↥(h.tangentRef hC) →L[ℝ] ℝ) (h1 : dψ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1)
    (h0 : ∀ x (hx : x ∈ h.nuisGenRef hC), dψ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P (h.tangentRef hC) dψ (h.printedC r).toL2ZeroMean := by
  rw [CandidateIF.toL2ZeroMean_eq_of_aeEq (φ := h.printedC r) (ψ := h.eifC)
    (h.printed_ae_eq r)]
  exact h.cox_full_isEIF_ref hC dψ h1 h0

end CoxScoreLawPW

end RefLaw

/-! ## §12 van der Vaart's density, its submodels, and their scores

The model of the reference is the parametrised family of densities of `X = (Y, Δ, Z)`
`[e^{θz} λ(y) e^{−e^{θz}Λ(y)} (1 − F_{C|Z}(y|z))]^δ [e^{−e^{θz}Λ(y)} f_{C|Z}(y|z)]^{1−δ} p_Z(z)`
(`vdvDens`, literally; `vdvDens_eq_rpow`). Each generator of the full tangent span is the
derivative at `t = 0` of the log-density along a submodel through the true parameter, at every
observation where the density is positive: the θ-shift (`score_theta`), the baseline-hazard paths
`dΛ_t = (1 + t a) dΛ` (`score_baseline`), the covariate paths `p_{Z,t} = 1 + t (b − E b)`
(`score_cov`), and the censoring paths `f_t = f · φ(t h_c) / N_t` -- the bounded tilt of
`f_{C|Z}` in the direction of the full-data censoring martingale `h_c = M^C_c(·, 0, ·)`, a
probability density for every `t` -- whose score is exactly `M^C_c` (`score_cens`; the
identity behind it is `integral_tail_f_censDir`, the full-data martingale property). -/

/-- **van der Vaart's density** of `X = (Y, Δ, Z)` at `δ ∈ {0, 1}`:
`[e^{θz} λ(y) e^{−e^{θz}Λ(y)} (1 − F_{C|Z}(y|z))]^δ [e^{−e^{θz}Λ(y)} f_{C|Z}(y|z)]^{1−δ} p_Z(z)`
with `lam = λ`, `Lam = Λ(·)`, `SC = 1 − F_{C|Z}`, `fC = f_{C|Z}`, `pZ = p_Z`. -/
def vdvDens (θ : ℝ) (lam Lam : ℝ → ℝ) (SC fC : ℝ → ℝ → ℝ) (pZ : ℝ → ℝ) (y d z : ℝ) : ℝ :=
  (if d = 1 then Real.exp (θ * z) * lam y * Real.exp (-(Real.exp (θ * z) * Lam y)) * SC y z
    else Real.exp (-(Real.exp (θ * z) * Lam y)) * fC y z) * pZ z

/-- The density IS van der Vaart's `[·]^δ [·]^{1−δ} p_Z` (real powers, `δ ∈ {0, 1}`). -/
theorem vdvDens_eq_rpow (θ : ℝ) (lam Lam : ℝ → ℝ) (SC fC : ℝ → ℝ → ℝ) (pZ : ℝ → ℝ) {y d z : ℝ}
    (hd : d = 0 ∨ d = 1) :
    vdvDens θ lam Lam SC fC pZ y d z
      = (Real.exp (θ * z) * lam y * Real.exp (-(Real.exp (θ * z) * Lam y)) * SC y z) ^ d
        * (Real.exp (-(Real.exp (θ * z) * Lam y)) * fC y z) ^ (1 - d) * pZ z := by
  rcases hd with rfl | rfl
  · rw [vdvDens, if_neg zero_ne_one, Real.rpow_zero, sub_zero, Real.rpow_one, one_mul]
  · rw [vdvDens, if_pos rfl, Real.rpow_one, sub_self, Real.rpow_zero, mul_one]

theorem vdvDens_one (θ : ℝ) (lam Lam : ℝ → ℝ) (SC fC : ℝ → ℝ → ℝ) (pZ : ℝ → ℝ) (y z : ℝ) :
    vdvDens θ lam Lam SC fC pZ y 1 z
      = Real.exp (θ * z) * lam y * Real.exp (-(Real.exp (θ * z) * Lam y)) * SC y z * pZ z := by
  rw [vdvDens, if_pos rfl]

theorem vdvDens_zero (θ : ℝ) (lam Lam : ℝ → ℝ) (SC fC : ℝ → ℝ → ℝ) (pZ : ℝ → ℝ) (y z : ℝ) :
    vdvDens θ lam Lam SC fC pZ y 0 z
      = Real.exp (-(Real.exp (θ * z) * Lam y)) * fC y z * pZ z := by
  rw [vdvDens, if_neg zero_ne_one]

/-- `Λ(y) = Λ((−∞, y])`: the cumulative baseline hazard. -/
def cumLam (Λ : Measure ℝ) (y : ℝ) : ℝ := cum Λ (fun _ => 1) y

/-- **The model at the parameter `(θ, Λ, f_{C|Z}, p_Z)`**, with event times dominated by `Λ`
itself (so `λ = dΛ/dΛ ≡ 1`), censoring times by `μ`, and `Z` by its own law (so `p_Z ≡ 1`). -/
def coxDens (Λ μ : Measure ℝ) (θ : ℝ) (f : ℝ → ℝ → ℝ) (y d z : ℝ) : ℝ :=
  vdvDens θ (fun _ => 1) (cumLam Λ) (censTail μ f) f (fun _ => 1) y d z

/-! ### The log-density derivative of the explicit formula -/

theorem hasDerivAt_log_event {th l L S pz : ℝ → ℝ} {th' l' L' S' pz' z : ℝ}
    (hth : HasDerivAt th th' 0) (hl : HasDerivAt l l' 0) (hL : HasDerivAt L L' 0)
    (hS : HasDerivAt S S' 0) (hp : HasDerivAt pz pz' 0)
    (hpos : 0 < Real.exp (th 0 * z) * l 0 * Real.exp (-(Real.exp (th 0 * z) * L 0)) * S 0
      * pz 0) :
    HasDerivAt (fun t => Real.log (Real.exp (th t * z) * l t
        * Real.exp (-(Real.exp (th t * z) * L t)) * S t * pz t))
      (th' * z + l' / l 0 - Real.exp (th 0 * z) * (th' * z * L 0 + L') + S' / S 0
        + pz' / pz 0) 0 := by
  have hA : HasDerivAt (fun t => Real.exp (th t * z)) (Real.exp (th 0 * z) * (th' * z)) 0 :=
    (hth.mul_const z).exp
  have hX : HasDerivAt (fun t => Real.exp (-(Real.exp (th t * z) * L t)))
      (Real.exp (-(Real.exp (th 0 * z) * L 0))
        * -(Real.exp (th 0 * z) * (th' * z) * L 0 + Real.exp (th 0 * z) * L')) 0 :=
    (hA.mul hL).neg.exp
  have hG := (((hA.mul hl).mul hX).mul hS).mul hp
  have hne := hpos.ne'
  have hlog := hG.log hne
  have h5 := mul_ne_zero_iff.mp hne
  have h4 := mul_ne_zero_iff.mp h5.1
  have h3 := mul_ne_zero_iff.mp h4.1
  have h2 := mul_ne_zero_iff.mp h3.1
  have hl0 : l 0 ≠ 0 := h2.2
  have hS0 : S 0 ≠ 0 := h4.2
  have hp0 : pz 0 ≠ 0 := h5.2
  have hE : Real.exp (th 0 * z) ≠ 0 := (Real.exp_pos _).ne'
  have hX0 : Real.exp (-(Real.exp (th 0 * z) * L 0)) ≠ 0 := (Real.exp_pos _).ne'
  convert hlog using 1
  simp only [Pi.mul_apply]
  field_simp
  ring

theorem hasDerivAt_log_cens {th L F pz : ℝ → ℝ} {th' L' F' pz' z : ℝ}
    (hth : HasDerivAt th th' 0) (hL : HasDerivAt L L' 0) (hF : HasDerivAt F F' 0)
    (hp : HasDerivAt pz pz' 0)
    (hpos : 0 < Real.exp (-(Real.exp (th 0 * z) * L 0)) * F 0 * pz 0) :
    HasDerivAt (fun t => Real.log (Real.exp (-(Real.exp (th t * z) * L t)) * F t * pz t))
      (-(Real.exp (th 0 * z) * (th' * z * L 0 + L')) + F' / F 0 + pz' / pz 0) 0 := by
  have hA : HasDerivAt (fun t => Real.exp (th t * z)) (Real.exp (th 0 * z) * (th' * z)) 0 :=
    (hth.mul_const z).exp
  have hX : HasDerivAt (fun t => Real.exp (-(Real.exp (th t * z) * L t)))
      (Real.exp (-(Real.exp (th 0 * z) * L 0))
        * -(Real.exp (th 0 * z) * (th' * z) * L 0 + Real.exp (th 0 * z) * L')) 0 :=
    (hA.mul hL).neg.exp
  have hG := (hX.mul hF).mul hp
  have hne := hpos.ne'
  have hlog := hG.log hne
  have h3 := mul_ne_zero_iff.mp hne
  have h2 := mul_ne_zero_iff.mp h3.1
  have hF0 : F 0 ≠ 0 := h2.2
  have hp0 : pz 0 ≠ 0 := h3.2
  have hX0 : Real.exp (-(Real.exp (th 0 * z) * L 0)) ≠ 0 := (Real.exp_pos _).ne'
  convert hlog using 1
  simp only [Pi.mul_apply]
  field_simp

theorem hasDerivAt_const_zero (c : ℝ) : HasDerivAt (fun _ : ℝ => c) 0 0 := hasDerivAt_const 0 c

theorem hasDerivAt_one_add_mul (c : ℝ) : HasDerivAt (fun t : ℝ => 1 + t * c) c 0 := by
  have := ((hasDerivAt_id' (0 : ℝ)).mul_const c).const_add 1
  simpa using this

/-! ### The θ-shift, the baseline-hazard paths, the covariate paths -/

/-- **The θ-score is the score of the θ-shift** `θ ↦ θ + t`. -/
theorem score_theta (Λ μ : Measure ℝ) (θ : ℝ) (f : ℝ → ℝ → ℝ) {y d z : ℝ} (hd : d = 0 ∨ d = 1)
    (hpos : 0 < coxDens Λ μ θ f y d z) :
    HasDerivAt (fun t => Real.log (vdvDens (θ + t) (fun _ => 1) (cumLam Λ) (censTail μ f) f
        (fun _ => 1) y d z)) (martFun Λ θ (fun _ z => z) y d z) 0 := by
  have hth : HasDerivAt (fun t : ℝ => θ + t) 1 0 := by
    simpa using (hasDerivAt_id' (0 : ℝ)).const_add θ
  have hcum : cum Λ (fun _ => z) y = z * cumLam Λ y := cum_const Λ z y
  rcases hd with rfl | rfl
  · simp only [coxDens, vdvDens_zero] at hpos
    simp only [vdvDens_zero]
    have key := hasDerivAt_log_cens (z := z) hth (hasDerivAt_const_zero (cumLam Λ y))
      (hasDerivAt_const_zero (f y z)) (hasDerivAt_const_zero 1) (by simpa only [add_zero] using hpos)
    convert key using 1
    simp only [martFun, hcum, add_zero, zero_div, zero_mul, one_mul]
    try ring
  · simp only [coxDens, vdvDens_one] at hpos
    simp only [vdvDens_one]
    have key := hasDerivAt_log_event (z := z) hth (hasDerivAt_const_zero 1)
      (hasDerivAt_const_zero (cumLam Λ y)) (hasDerivAt_const_zero (censTail μ f y z))
      (hasDerivAt_const_zero 1) (by simpa only [add_zero] using hpos)
    convert key using 1
    simp only [martFun, hcum, add_zero, zero_div, one_mul]
    try ring

theorem cum_one_add_mul (Λ : Measure ℝ) [IsFiniteMeasure Λ] {a : ℝ → ℝ} (ha : IsBM a)
    (t y : ℝ) : cum Λ (fun s => 1 + t * a s) y = cumLam Λ y + t * cum Λ a y := by
  unfold cumLam cum
  rw [← integral_const_mul, ← integral_add (integrable_atRisk_mul Λ (IsBM.const 1) y)
    ((integrable_atRisk_mul Λ ha y).const_mul t)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
  show atRisk s y * (1 + t * a s) = atRisk s y * 1 + t * (atRisk s y * a s)
  ring

/-- **The baseline-hazard scores are the scores of the paths `dΛ_t = (1 + t a) dΛ`**: along the
path, `λ_t = 1 + t a` (density w.r.t. `Λ`) and `Λ_t(y) = ∫_{(−∞,y]} (1 + t a) dΛ`. -/
theorem score_baseline (Λ μ : Measure ℝ) [IsFiniteMeasure Λ] (θ : ℝ) (f : ℝ → ℝ → ℝ)
    {a : ℝ → ℝ} (ha : IsBM a) {y d z : ℝ} (hd : d = 0 ∨ d = 1)
    (hpos : 0 < coxDens Λ μ θ f y d z) :
    HasDerivAt (fun t => Real.log (vdvDens θ (fun s => 1 + t * a s)
        (fun s => cum Λ (fun u => 1 + t * a u) s) (censTail μ f) f (fun _ => 1) y d z))
      (martFun Λ θ (fun s _ => a s) y d z) 0 := by
  have hth : HasDerivAt (fun _ : ℝ => θ) 0 0 := hasDerivAt_const_zero θ
  have hLfun : (fun t : ℝ => cum Λ (fun u => 1 + t * a u) y)
      = fun t => cumLam Λ y + t * cum Λ a y := funext fun t => cum_one_add_mul Λ ha t y
  have hL : HasDerivAt (fun t : ℝ => cum Λ (fun u => 1 + t * a u) y) (cum Λ a y) 0 := by
    rw [hLfun]
    simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (cum Λ a y)).const_add (cumLam Λ y)
  have hL0 : cum Λ (fun u => 1 + 0 * a u) y = cumLam Λ y := by
    rw [cum_one_add_mul Λ ha 0 y, zero_mul, add_zero]
  rcases hd with rfl | rfl
  · simp only [coxDens, vdvDens_zero] at hpos
    simp only [vdvDens_zero]
    have key := hasDerivAt_log_cens (z := z) hth hL (hasDerivAt_const_zero (f y z))
      (hasDerivAt_const_zero 1) (by rw [hL0]; exact hpos)
    convert key using 1
    simp only [martFun, add_zero, zero_div, zero_mul, zero_add]
    try ring
  · simp only [coxDens, vdvDens_one] at hpos
    simp only [vdvDens_one]
    have key := hasDerivAt_log_event (z := z) hth (hasDerivAt_one_add_mul (a y)) hL
      (hasDerivAt_const_zero (censTail μ f y z)) (hasDerivAt_const_zero 1)
      (by rw [hL0, zero_mul, add_zero]; exact hpos)
    convert key using 1
    simp only [martFun, add_zero, zero_div, zero_mul, zero_add, one_mul, div_one]
    try ring

/-- **The covariate scores are the scores of the paths `p_{Z,t} = 1 + t (b − E b)`** (densities
w.r.t. the law of `Z`). -/
theorem score_cov (Λ μ : Measure ℝ) (θ : ℝ) (f : ℝ → ℝ → ℝ) (b : ℝ → ℝ) (Eb : ℝ)
    {y d z : ℝ} (hd : d = 0 ∨ d = 1) (hpos : 0 < coxDens Λ μ θ f y d z) :
    HasDerivAt (fun t => Real.log (vdvDens θ (fun _ => 1) (cumLam Λ) (censTail μ f) f
        (fun z => 1 + t * (b z - Eb)) y d z)) (b z - Eb) 0 := by
  have hth : HasDerivAt (fun _ : ℝ => θ) 0 0 := hasDerivAt_const_zero θ
  rcases hd with rfl | rfl
  · simp only [coxDens, vdvDens_zero] at hpos
    simp only [vdvDens_zero]
    have key := hasDerivAt_log_cens (z := z) hth (hasDerivAt_const_zero (cumLam Λ y))
      (hasDerivAt_const_zero (f y z)) (hasDerivAt_one_add_mul (b z - Eb))
      (by simpa only [zero_mul, add_zero] using hpos)
    convert key using 1
    simp only [zero_mul, add_zero, mul_zero, zero_div, neg_zero, zero_add, div_one]
  · simp only [coxDens, vdvDens_one] at hpos
    simp only [vdvDens_one]
    have key := hasDerivAt_log_event (z := z) hth (hasDerivAt_const_zero 1)
      (hasDerivAt_const_zero (cumLam Λ y)) (hasDerivAt_const_zero (censTail μ f y z))
      (hasDerivAt_one_add_mul (b z - Eb)) (by simpa only [zero_mul, add_zero] using hpos)
    convert key using 1
    simp only [zero_mul, add_zero, mul_zero, zero_div, sub_zero, zero_add, div_one]

/-! ### The censoring paths: the bounded tilt of `f_{C|Z}` along the full-data martingale -/

/-- The bounded tilt `φ(x) = 1 + x/(1 + x²)`: `φ(0) = 1`, `φ'(0) = 1`, `1/2 ≤ φ ≤ 3/2`,
`|φ'| ≤ 1` (so `f φ(t h)/N_t` is a probability density for EVERY `t`). -/
def tilt (x : ℝ) : ℝ := 1 + x / (1 + x ^ 2)

/-- `φ'(x) = (1 − x²)/(1 + x²)²`. -/
def tiltDeriv (x : ℝ) : ℝ := (1 - x ^ 2) / (1 + x ^ 2) ^ 2

theorem one_add_sq_pos' (x : ℝ) : 0 < 1 + x ^ 2 := by positivity

theorem hasDerivAt_tilt (x : ℝ) : HasDerivAt tilt (tiltDeriv x) x := by
  have hd : HasDerivAt (fun x : ℝ => 1 + x ^ 2) (2 * x) x := by
    simpa using (hasDerivAt_pow 2 x).const_add 1
  have h1 : HasDerivAt (fun x : ℝ => x / (1 + x ^ 2))
      ((1 * (1 + x ^ 2) - x * (2 * x)) / (1 + x ^ 2) ^ 2) x :=
    (hasDerivAt_id' x).div hd (one_add_sq_pos' x).ne'
  have h2 := h1.const_add 1
  unfold tilt tiltDeriv
  convert h2 using 1
  ring

theorem measurable_tilt : Measurable tilt := by
  unfold tilt; fun_prop

theorem measurable_tiltDeriv : Measurable tiltDeriv := by
  unfold tiltDeriv; fun_prop

theorem tilt_zero : tilt 0 = 1 := by simp [tilt]

theorem tiltDeriv_zero : tiltDeriv 0 = 1 := by simp [tiltDeriv]

theorem abs_tiltDeriv_le (x : ℝ) : |tiltDeriv x| ≤ 1 := by
  unfold tiltDeriv
  have hp := one_add_sq_pos' x
  have hp2 : 0 < (1 + x ^ 2) ^ 2 := pow_pos hp 2
  rw [abs_div, abs_of_pos hp2, div_le_one hp2, abs_le]
  constructor <;> nlinarith [sq_nonneg x, sq_nonneg (x ^ 2)]

theorem tilt_ge (x : ℝ) : 1 / 2 ≤ tilt x := by
  unfold tilt
  have hp := one_add_sq_pos' x
  have : -(1 / 2) ≤ x / (1 + x ^ 2) := by
    rw [le_div_iff₀ hp]; nlinarith [sq_nonneg (x + 1)]
  linarith

theorem tilt_le (x : ℝ) : tilt x ≤ 3 / 2 := by
  unfold tilt
  have hp := one_add_sq_pos' x
  have : x / (1 + x ^ 2) ≤ 1 / 2 := by
    rw [div_le_iff₀ hp]; nlinarith [sq_nonneg (x - 1)]
  linarith

theorem abs_tilt_le (x : ℝ) : |tilt x| ≤ 3 / 2 := by
  rw [abs_of_nonneg (by linarith [tilt_ge x])]; exact tilt_le x

/-- Differentiation under the integral sign along the tilt. -/
theorem hasDerivAt_integral_tilt (ν : Measure ℝ) {w g h : ℝ → ℝ} (hw : IsBM w)
    (hgi : Integrable g ν) (hhm : Measurable h) (hghi : Integrable (fun u => g u * h u) ν) :
    HasDerivAt (fun t => ∫ u, w u * g u * tilt (t * h u) ∂ν) (∫ u, w u * g u * h u ∂ν) 0 := by
  obtain ⟨hwm, Cw, hCw⟩ := hw
  have hgm := hgi.aestronglyMeasurable
  have hderiv : ∀ u t, HasDerivAt (fun t => w u * g u * tilt (t * h u))
      (w u * g u * (tiltDeriv (t * h u) * h u)) t := by
    intro u t
    have h1 : HasDerivAt (fun t : ℝ => t * h u) (1 * h u) t := (hasDerivAt_id' t).mul_const (h u)
    have h2 := ((hasDerivAt_tilt (t * h u)).comp t h1).const_mul (w u * g u)
    simpa using h2
  have key := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := ν) (x₀ := (0 : ℝ))
    (F := fun t u => w u * g u * tilt (t * h u))
    (F' := fun t u => w u * g u * (tiltDeriv (t * h u) * h u))
    (bound := fun u => Cw * |g u * h u|) (s := Set.univ) Filter.univ_mem
    (Filter.Eventually.of_forall fun t =>
      ((hwm.aestronglyMeasurable.mul hgm).mul
        (measurable_tilt.comp (measurable_const.mul hhm)).aestronglyMeasurable))
    ((hgi.bdd_mul hwm.aestronglyMeasurable (Filter.Eventually.of_forall fun u => by
        rw [Real.norm_eq_abs]; exact hCw u)).mul_bdd
      (measurable_tilt.comp (measurable_const.mul hhm)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact abs_tilt_le _))
    ((hwm.aestronglyMeasurable.mul hgm).mul
      ((measurable_tiltDeriv.comp (measurable_const.mul hhm)).aestronglyMeasurable.mul
        hhm.aestronglyMeasurable))
    (Filter.Eventually.of_forall fun u t _ => by
      rw [Real.norm_eq_abs]
      have e : |w u * g u * (tiltDeriv (t * h u) * h u)|
          = |w u| * |tiltDeriv (t * h u)| * |g u * h u| := by
        rw [abs_mul, abs_mul, abs_mul, abs_mul]; ring
      rw [e]
      have h1 := hCw u
      have h2 := abs_tiltDeriv_le (t * h u)
      calc |w u| * |tiltDeriv (t * h u)| * |g u * h u| ≤ Cw * 1 * |g u * h u| :=
            mul_le_mul_of_nonneg_right (mul_le_mul h1 h2 (abs_nonneg _)
              ((abs_nonneg _).trans h1)) (abs_nonneg _)
        _ = Cw * |g u * h u| := by ring)
    (hghi.abs.const_mul Cw)
    (Filter.Eventually.of_forall fun u t _ => hderiv u t)
  have e : ∫ u, w u * g u * (tiltDeriv (0 * h u) * h u) ∂ν = ∫ u, w u * g u * h u ∂ν := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show w u * g u * (tiltDeriv (0 * h u) * h u) = w u * g u * h u
    rw [zero_mul, tiltDeriv_zero, one_mul]
  rw [← e]
  exact key.2

/-- The full-data censoring martingale `h_c(v, z) = c(v, z) − ∫_{(−∞,v]} c(·, z) dΓ_z`
(`= M^C_c(v, 0, z)`, the censoring score evaluated at a censoring at `v`). -/
def censDir (μ : Measure ℝ) (f c : ℝ → ℝ → ℝ) (v z : ℝ) : ℝ := censFun μ (censHaz μ f) c v 0 z

/-- The normalising constant `N_t(z) = ∫ f(u, z) φ(t h_c(u, z)) dμ(u)`. -/
def tiltNorm (μ : Measure ℝ) (f c : ℝ → ℝ → ℝ) (t z : ℝ) : ℝ :=
  ∫ u, f u z * tilt (t * censDir μ f c u z) ∂μ

/-- **The censoring submodel through `f_{C|Z}`** in direction `c`:
`f_t(v | z) = f(v, z) φ(t h_c(v, z)) / N_t(z)` (a conditional probability density for every `t`,
`censPath_valid`). -/
def censPath (μ : Measure ℝ) (f c : ℝ → ℝ → ℝ) (t v z : ℝ) : ℝ :=
  f v z * tilt (t * censDir μ f c v z) / tiltNorm μ f c t z

theorem abs_one_sub_atRisk_le (u y : ℝ) : |1 - atRisk u y| ≤ 1 := by
  rw [abs_le]; constructor <;> linarith [atRisk_nonneg u y, atRisk_le_one u y]

section CensPath

variable {μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

theorem measurable_censDir [SFinite μ] (hfm : Measurable (Function.uncurry f))
    {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c)) :
    Measurable (fun p : ℝ × ℝ => censDir μ f c p.1 p.2) := by
  have hk : Measurable (Function.uncurry fun v z => c v z * censHaz μ f v z) :=
    hcm.mul (measurable_censHaz hfm)
  show Measurable fun p : ℝ × ℝ =>
    (1 - 0) * c p.1 p.2 - cum μ (fun v => c v p.2 * censHaz μ f v p.2) p.1
  exact (measurable_const.mul hcm).sub (measurable_cum μ hk)

/-- `f = γ · P(C ≥ · | Z)` `μ`-a.e.: where `P(C ≥ v | Z = z) = 0`, `f(·, z) = 0` `μ`-a.e. (the
square inequality on the up-set `{v : P(C ≥ v | Z = z) = 0}`). -/
theorem censHaz_mul_censSurv_ae [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) (z : ℝ) :
    ∀ᵐ v ∂μ, censHaz μ f v z * censSurv μ f v z = f v z := by
  have hSm : Measurable (fun v => censSurv μ f v z) :=
    (measurable_censSurv hfm).comp (measurable_id.prodMk measurable_const)
  have hAm : MeasurableSet {v | censSurv μ f v z = 0} := measurableSet_eq_fun hSm measurable_const
  have hfzm : Measurable (fun v => f v z) := hfm.comp (measurable_id.prodMk measurable_const)
  have ham : Measurable ({v | censSurv μ f v z = 0}.indicator fun v => ENNReal.ofReal (f v z)) :=
    (ENNReal.measurable_ofReal.comp hfzm).indicator hAm
  have hin : ∀ v, ∫⁻ u, ENNReal.ofReal (atRisk v u)
        * {v | censSurv μ f v z = 0}.indicator (fun v => ENNReal.ofReal (f v z)) u ∂μ
      ≤ ENNReal.ofReal (censSurv μ f v z) := by
    intro v
    have hint : Integrable (fun u => atRisk v u * f u z) μ :=
      (hfi z).bdd_mul (measurable_atRisk.comp (measurable_const.prodMk measurable_id')).aestronglyMeasurable
        (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact abs_atRisk_le v u)
    rw [censSurv, ofReal_integral_eq_lintegral_ofReal hint
      (Filter.Eventually.of_forall fun u => mul_nonneg (atRisk_nonneg _ _) (hf0 u z))]
    refine lintegral_mono fun u => ?_
    rw [ENNReal.ofReal_mul (atRisk_nonneg _ _)]
    exact mul_le_mul_right (Set.indicator_le_self _ _ u) _
  have hzero : ∫⁻ v, {v | censSurv μ f v z = 0}.indicator (fun v => ENNReal.ofReal (f v z)) v
      * ∫⁻ u, ENNReal.ofReal (atRisk v u)
        * {v | censSurv μ f v z = 0}.indicator (fun v => ENNReal.ofReal (f v z)) u ∂μ ∂μ = 0 := by
    have hpt : ∀ v, {v | censSurv μ f v z = 0}.indicator (fun v => ENNReal.ofReal (f v z)) v
        * ∫⁻ u, ENNReal.ofReal (atRisk v u)
          * {v | censSurv μ f v z = 0}.indicator (fun v => ENNReal.ofReal (f v z)) u ∂μ = 0 := by
      intro v
      by_cases hv : censSurv μ f v z = 0
      · have h0 : ∫⁻ u, ENNReal.ofReal (atRisk v u)
            * {v | censSurv μ f v z = 0}.indicator (fun v => ENNReal.ofReal (f v z)) u ∂μ = 0 := by
          refine le_antisymm ((hin v).trans (le_of_eq ?_)) (zero_le _)
          rw [hv, ENNReal.ofReal_zero]
        rw [h0, mul_zero]
      · rw [Set.indicator_of_notMem (show v ∉ {v | censSurv μ f v z = 0} from hv), zero_mul]
    simp only [hpt, lintegral_zero]
  have hsq := sq_lintegral_le' μ ham
  rw [hzero, mul_zero, nonpos_iff_eq_zero, pow_eq_zero_iff two_ne_zero] at hsq
  have hae := (lintegral_eq_zero_iff ham).mp hsq
  filter_upwards [hae] with v hv
  by_cases hvA : censSurv μ f v z = 0
  · have h1 : ENNReal.ofReal (f v z) = 0 := by
      have e : {v | censSurv μ f v z = 0}.indicator (fun v => ENNReal.ofReal (f v z)) v = 0 := hv
      rwa [Set.indicator_of_mem (show v ∈ {v | censSurv μ f v z = 0} from hvA)] at e
    have h2 : f v z = 0 := le_antisymm (ENNReal.ofReal_eq_zero.mp h1) (hf0 v z)
    rw [hvA, mul_zero, h2]
  · rw [censHaz, div_mul_cancel₀ _ hvA]

/-- `∫ f(u, z) Γ_z((−∞, u]) dμ(u) ≤ ∫ f(·, z) dμ` (`E[Γ_Z(C) | Z] ≤ 1`, by Tonelli and
`γ · P(C ≥ ·) ≤ f`). -/
theorem lintegral_f_cumHaz_le [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) (z : ℝ) :
    ∫⁻ u, ENNReal.ofReal (f u z) * cumHaz μ f u z ∂μ ≤ ∫⁻ u, ENNReal.ofReal (f u z) ∂μ := by
  have hfzm : Measurable (fun v => f v z) := hfm.comp (measurable_id.prodMk measurable_const)
  have hγm := measurable_censHaz_left (μ := μ) hfm z
  have hF : Measurable (Function.uncurry fun (u v : ℝ) =>
      ENNReal.ofReal (f u z) * ENNReal.ofReal (atRisk v u * censHaz μ f v z)) :=
    (ENNReal.measurable_ofReal.comp (hfzm.comp measurable_fst)).mul
      (ENNReal.measurable_ofReal.comp ((measurable_atRisk.comp
        (measurable_snd.prodMk measurable_fst)).mul (hγm.comp measurable_snd)))
  calc ∫⁻ u, ENNReal.ofReal (f u z) * cumHaz μ f u z ∂μ
      = ∫⁻ u, ∫⁻ v, ENNReal.ofReal (f u z)
          * ENNReal.ofReal (atRisk v u * censHaz μ f v z) ∂μ ∂μ := by
        refine lintegral_congr fun u => ?_
        have hm : Measurable (fun v => ENNReal.ofReal (atRisk v u * censHaz μ f v z)) :=
          ENNReal.measurable_ofReal.comp ((measurable_atRisk.comp
            (measurable_id'.prodMk measurable_const)).mul hγm)
        rw [cumHaz, ← lintegral_const_mul _ hm]
    _ = ∫⁻ v, ∫⁻ u, ENNReal.ofReal (f u z)
          * ENNReal.ofReal (atRisk v u * censHaz μ f v z) ∂μ ∂μ :=
        lintegral_lintegral_swap hF.aemeasurable
    _ = ∫⁻ v, ENNReal.ofReal (censHaz μ f v z) * ENNReal.ofReal (censSurv μ f v z) ∂μ := by
        refine lintegral_congr fun v => ?_
        have hint : Integrable (fun u => atRisk v u * f u z) μ :=
          (hfi z).bdd_mul
            (measurable_atRisk.comp (measurable_const.prodMk measurable_id')).aestronglyMeasurable
            (Filter.Eventually.of_forall fun u => by
              rw [Real.norm_eq_abs]; exact abs_atRisk_le v u)
        have hm : Measurable (fun u => ENNReal.ofReal (atRisk v u * f u z)) :=
          ENNReal.measurable_ofReal.comp ((measurable_atRisk.comp
            (measurable_const.prodMk measurable_id')).mul hfzm)
        rw [censSurv, ofReal_integral_eq_lintegral_ofReal hint
          (Filter.Eventually.of_forall fun u => mul_nonneg (atRisk_nonneg _ _) (hf0 u z)),
          ← lintegral_const_mul _ hm]
        refine lintegral_congr fun u => ?_
        rw [← ENNReal.ofReal_mul (hf0 u z),
          ← ENNReal.ofReal_mul (censHaz_nonneg hf0 v z)]
        congr 1; ring
    _ ≤ ∫⁻ v, ENNReal.ofReal (f v z) ∂μ := by
        refine lintegral_mono fun v => ?_
        rw [← ENNReal.ofReal_mul (censHaz_nonneg hf0 v z)]
        apply ENNReal.ofReal_le_ofReal
        by_cases h0 : censSurv μ f v z = 0
        · rw [h0, mul_zero]; exact hf0 v z
        · rw [censHaz, div_mul_cancel₀ _ h0]

/-- Integrability on `μ ⊗ μ` of the full-data compensator integrand. -/
theorem integrable_prod_f_haz [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) {c : ℝ → ℝ → ℝ}
    (hcm : Measurable (Function.uncurry c)) {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) :
    Integrable (Function.uncurry fun (u v : ℝ) =>
      f u z * (atRisk v u * (c v z * censHaz μ f v z))) (μ.prod μ) := by
  have hm : Measurable (Function.uncurry fun (u v : ℝ) =>
      f u z * (atRisk v u * (c v z * censHaz μ f v z))) :=
    (hfm.comp (measurable_fst.prodMk measurable_const)).mul
      ((measurable_atRisk.comp (measurable_snd.prodMk measurable_fst)).mul
        ((hcm.comp (measurable_snd.prodMk measurable_const)).mul
          ((measurable_censHaz hfm).comp (measurable_snd.prodMk measurable_const))))
  refine ⟨hm.aestronglyMeasurable, ?_⟩
  show ∫⁻ q, ‖(Function.uncurry fun (u v : ℝ) =>
      f u z * (atRisk v u * (c v z * censHaz μ f v z))) q‖ₑ ∂(μ.prod μ) < ∞
  rw [lintegral_prod _ hm.enorm.aemeasurable]
  calc ∫⁻ u, ∫⁻ v, ‖f u z * (atRisk v u * (c v z * censHaz μ f v z))‖ₑ ∂μ ∂μ
      ≤ ∫⁻ u, ENNReal.ofReal C * (ENNReal.ofReal (f u z) * cumHaz μ f u z) ∂μ :=
        lintegral_mono fun u => by
          calc ∫⁻ v, ‖f u z * (atRisk v u * (c v z * censHaz μ f v z))‖ₑ ∂μ
              = ENNReal.ofReal (f u z)
                  * ∫⁻ v, ‖atRisk v u * (c v z * censHaz μ f v z)‖ₑ ∂μ := by
                rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
                refine lintegral_congr fun v => ?_
                rw [enorm_mul, Real.enorm_eq_ofReal (hf0 u z)]
            _ ≤ ENNReal.ofReal (f u z) * (ENNReal.ofReal C * cumHaz μ f u z) :=
                mul_le_mul_right (lintegral_enorm_haz_le hf0 hcz u z) _
            _ = ENNReal.ofReal C * (ENNReal.ofReal (f u z) * cumHaz μ f u z) := by ring
    _ = ENNReal.ofReal C * ∫⁻ u, ENNReal.ofReal (f u z) * cumHaz μ f u z ∂μ :=
        lintegral_const_mul' _ _ ENNReal.ofReal_ne_top
    _ ≤ ENNReal.ofReal C * ∫⁻ u, ENNReal.ofReal (f u z) ∂μ :=
        mul_le_mul_right (lintegral_f_cumHaz_le hfm hf0 hfi z) _
    _ < ∞ := ENNReal.mul_lt_top ENNReal.ofReal_lt_top (hfi z).lintegral_lt_top

/-- `f · h_c` is integrable (the full-data censoring martingale is in `L¹(F_{C|Z})`). -/
theorem integrable_f_censDir [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) {c : ℝ → ℝ → ℝ}
    (hcm : Measurable (Function.uncurry c)) {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) :
    Integrable (fun u => f u z * censDir μ f c u z) μ := by
  have hI := integrable_prod_f_haz hfm hf0 hfi hcm hcz
  have hcz' : Measurable (fun u => c u z) := hcm.comp (measurable_id.prodMk measurable_const)
  have hfc : Integrable (fun u => f u z * c u z) μ :=
    (hfi z).mul_bdd hcz'.aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact hcz u)
  refine (hfc.sub hI.integral_prod_left).congr (Filter.Eventually.of_forall fun u => ?_)
  show f u z * c u z - ∫ v, f u z * (atRisk v u * (c v z * censHaz μ f v z)) ∂μ
    = f u z * censDir μ f c u z
  rw [integral_const_mul]
  simp only [censDir, censFun, cum]
  ring

/-- **The full-data censoring martingale has mean zero**: `∫ f h_c dμ = 0`. -/
theorem integral_f_censDir [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) {c : ℝ → ℝ → ℝ}
    (hcm : Measurable (Function.uncurry c)) {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) :
    ∫ u, f u z * censDir μ f c u z ∂μ = 0 := by
  have hI := integrable_prod_f_haz hfm hf0 hfi hcm hcz
  have hcz' : Measurable (fun u => c u z) := hcm.comp (measurable_id.prodMk measurable_const)
  have hfc : Integrable (fun u => f u z * c u z) μ :=
    (hfi z).mul_bdd hcz'.aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact hcz u)
  have hII : Integrable (fun u => ∫ v, f u z * (atRisk v u * (c v z * censHaz μ f v z)) ∂μ) μ :=
    hI.integral_prod_left
  have e1 : ∫ u, f u z * censDir μ f c u z ∂μ = ∫ u, f u z * c u z ∂μ
      - ∫ u, ∫ v, f u z * (atRisk v u * (c v z * censHaz μ f v z)) ∂μ ∂μ := by
    rw [← integral_sub hfc hII]
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show f u z * censDir μ f c u z
      = f u z * c u z - ∫ v, f u z * (atRisk v u * (c v z * censHaz μ f v z)) ∂μ
    rw [integral_const_mul]
    simp only [censDir, censFun, cum]
    ring
  have e2 : ∀ v, ∫ u, f u z * (atRisk v u * (c v z * censHaz μ f v z)) ∂μ
      = c v z * censHaz μ f v z * censSurv μ f v z := by
    intro v
    rw [censSurv, ← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show f u z * (atRisk v u * (c v z * censHaz μ f v z))
      = c v z * censHaz μ f v z * (atRisk v u * f u z)
    ring
  rw [e1, integral_integral_swap hI, integral_congr_ae (Filter.Eventually.of_forall e2),
    sub_eq_zero]
  refine integral_congr_ae ?_
  filter_upwards [censHaz_mul_censSurv_ae hfm hf0 hfi z] with v hv
  show f v z * c v z = c v z * censHaz μ f v z * censSurv μ f v z
  rw [mul_assoc, hv]; ring

/-- Where `P(C > y | Z = z) > 0` the censoring cumulative hazard at `y` is finite. -/
theorem cumHaz_lt_top_of_censTail_pos (hf0 : ∀ v z, 0 ≤ f v z)
    (hfi : ∀ z, Integrable (fun v => f v z) μ) {y z : ℝ} (hSC : 0 < censTail μ f y z) :
    cumHaz μ f y z < ∞ := by
  have hle : ∀ v, v ≤ y → censTail μ f y z ≤ censSurv μ f v z := by
    intro v hv
    refine integral_mono ((hfi z).bdd_mul
        ((measurable_const.sub (measurable_atRisk.comp (measurable_id'.prodMk measurable_const))).aestronglyMeasurable)
        (Filter.Eventually.of_forall fun u => by
          rw [Real.norm_eq_abs]; exact abs_one_sub_atRisk_le u y))
      ((hfi z).bdd_mul (measurable_atRisk.comp (measurable_const.prodMk measurable_id')).aestronglyMeasurable
        (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact abs_atRisk_le v u))
      fun u => ?_
    show (1 - atRisk u y) * f u z ≤ atRisk v u * f u z
    refine mul_le_mul_of_nonneg_right ?_ (hf0 u z)
    by_cases hu : u ≤ y
    · rw [atRisk_of_le hu, sub_self]; exact atRisk_nonneg _ _
    · rw [atRisk_of_lt (not_le.mp hu), atRisk_of_le (hv.trans (not_le.mp hu).le)]; norm_num
  calc cumHaz μ f y z ≤ ∫⁻ v, ENNReal.ofReal ((censTail μ f y z)⁻¹ * f v z) ∂μ := by
        refine lintegral_mono fun v => ENNReal.ofReal_le_ofReal ?_
        by_cases hv : v ≤ y
        · rw [atRisk_of_le hv, one_mul, censHaz]
          have hS := (hSC.trans_le (hle v hv))
          rw [div_eq_inv_mul]
          exact mul_le_mul_of_nonneg_right ((inv_le_inv₀ hS hSC).mpr (hle v hv)) (hf0 v z)
        · rw [atRisk_of_lt (not_le.mp hv), zero_mul]
          exact mul_nonneg (inv_nonneg.mpr hSC.le) (hf0 v z)
    _ < ∞ := ((hfi z).const_mul _).lintegral_lt_top

/-- **The full-data martingale property** (`P(C > y | Z = z) > 0`):
`∫_{(y, ∞)} f h_c dμ = −P(C > y | Z = z) ∫_{(−∞,y]} c dΓ_z` -- the identity making `M^C_c` the score
of the censoring path at an uncensored observation. -/
theorem integral_tail_f_censDir [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) {c : ℝ → ℝ → ℝ}
    (hcm : Measurable (Function.uncurry c)) {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) {y : ℝ}
    (hSC : 0 < censTail μ f y z) :
    ∫ u, (1 - atRisk u y) * (f u z * censDir μ f c u z) ∂μ
      = -(censTail μ f y z * cum μ (fun v => c v z * censHaz μ f v z) y) := by
  have hI := integrable_prod_f_haz hfm hf0 hfi hcm hcz
  have hwm : Measurable (fun q : ℝ × ℝ => 1 - atRisk q.1 y) :=
    measurable_const.sub (measurable_atRisk.comp (measurable_fst.prodMk measurable_const))
  have hwb : ∀ u, |1 - atRisk u y| ≤ 1 := fun u => by
    rw [abs_le]; constructor <;> linarith [atRisk_nonneg u y, atRisk_le_one u y]
  have hIw : Integrable (Function.uncurry fun (u v : ℝ) =>
      (1 - atRisk u y) * (f u z * (atRisk v u * (c v z * censHaz μ f v z)))) (μ.prod μ) :=
    hI.bdd_mul hwm.aestronglyMeasurable
      (Filter.Eventually.of_forall fun q => by rw [Real.norm_eq_abs]; exact hwb q.1)
  have hcz' : Measurable (fun u => c u z) := hcm.comp (measurable_id.prodMk measurable_const)
  have hfc : Integrable (fun u => f u z * c u z) μ :=
    (hfi z).mul_bdd hcz'.aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact hcz u)
  have hw1m : Measurable (fun u => 1 - atRisk u y) :=
    measurable_const.sub (measurable_atRisk.comp (measurable_id'.prodMk measurable_const))
  have hwfc : Integrable (fun u => (1 - atRisk u y) * (f u z * c u z)) μ :=
    hfc.bdd_mul hw1m.aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact hwb u)
  have hIIw : Integrable (fun u => ∫ v, (1 - atRisk u y)
      * (f u z * (atRisk v u * (c v z * censHaz μ f v z))) ∂μ) μ := hIw.integral_prod_left
  have e1 : ∫ u, (1 - atRisk u y) * (f u z * censDir μ f c u z) ∂μ
      = ∫ u, (1 - atRisk u y) * (f u z * c u z) ∂μ
        - ∫ u, ∫ v, (1 - atRisk u y) * (f u z * (atRisk v u * (c v z * censHaz μ f v z))) ∂μ ∂μ := by
    rw [← integral_sub hwfc hIIw]
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show (1 - atRisk u y) * (f u z * censDir μ f c u z)
      = (1 - atRisk u y) * (f u z * c u z)
        - ∫ v, (1 - atRisk u y) * (f u z * (atRisk v u * (c v z * censHaz μ f v z))) ∂μ
    rw [integral_const_mul, integral_const_mul]
    simp only [censDir, censFun, cum]
    ring
  have hw : ∀ u v, (1 - atRisk u y) * atRisk v u
      = atRisk v y * (1 - atRisk u y) + (1 - atRisk v y) * atRisk v u := by
    intro u v
    by_cases hvy : v ≤ y
    · rw [atRisk_of_le hvy]
      by_cases huy : u ≤ y
      · rw [atRisk_of_le huy]; ring
      · rw [atRisk_of_lt (not_le.mp huy), atRisk_of_le (hvy.trans (not_le.mp huy).le)]; ring
    · rw [atRisk_of_lt (not_le.mp hvy)]
      by_cases hvu : v ≤ u
      · rw [atRisk_of_le hvu, atRisk_of_lt (lt_of_lt_of_le (not_le.mp hvy) hvu)]; ring
      · rw [atRisk_of_lt (not_le.mp hvu)]; ring
  have hA : Integrable (fun u => (1 - atRisk u y) * f u z) μ :=
    (hfi z).bdd_mul hw1m.aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact hwb u)
  have e2 : ∀ v, ∫ u, (1 - atRisk u y) * (f u z * (atRisk v u * (c v z * censHaz μ f v z))) ∂μ
      = c v z * censHaz μ f v z * atRisk v y * censTail μ f y z
        + c v z * censHaz μ f v z * (1 - atRisk v y) * censSurv μ f v z := by
    intro v
    have hB : Integrable (fun u => atRisk v u * f u z) μ :=
      (hfi z).bdd_mul (measurable_atRisk.comp (measurable_const.prodMk measurable_id')).aestronglyMeasurable
        (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact abs_atRisk_le v u)
    calc ∫ u, (1 - atRisk u y) * (f u z * (atRisk v u * (c v z * censHaz μ f v z))) ∂μ
        = ∫ u, (c v z * censHaz μ f v z * atRisk v y) * ((1 - atRisk u y) * f u z)
            + (c v z * censHaz μ f v z * (1 - atRisk v y)) * (atRisk v u * f u z) ∂μ := by
          refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
          show (1 - atRisk u y) * (f u z * (atRisk v u * (c v z * censHaz μ f v z)))
            = (c v z * censHaz μ f v z * atRisk v y) * ((1 - atRisk u y) * f u z)
              + (c v z * censHaz μ f v z * (1 - atRisk v y)) * (atRisk v u * f u z)
          linear_combination (f u z * (c v z * censHaz μ f v z)) * hw u v
      _ = c v z * censHaz μ f v z * atRisk v y * censTail μ f y z
            + c v z * censHaz μ f v z * (1 - atRisk v y) * censSurv μ f v z := by
          rw [integral_add (hA.const_mul _) (hB.const_mul _), integral_const_mul,
            integral_const_mul]
          rfl
  have hfin := cumHaz_lt_top_of_censTail_pos hf0 hfi hSC
  have hcγ : Integrable (fun v => atRisk v y * (c v z * censHaz μ f v z)) μ :=
    integrable_haz_of_lt_top hfm hf0 ⟨hcz', C, hcz⟩ hfin
  have hSm : Measurable (fun v => censSurv μ f v z) :=
    (measurable_censSurv hfm).comp (measurable_id.prodMk measurable_const)
  have hγm := measurable_censHaz_left (μ := μ) hfm z
  have hcγS : Integrable (fun v => c v z * censHaz μ f v z * (1 - atRisk v y)
      * censSurv μ f v z) μ := by
    refine Integrable.mono' (hfi z |>.const_mul C) ((((hcz'.mul hγm).mul hw1m).mul hSm).aestronglyMeasurable) ?_
    filter_upwards [censHaz_mul_censSurv_ae hfm hf0 hfi z] with v hv
    rw [Real.norm_eq_abs]
    have e : c v z * censHaz μ f v z * (1 - atRisk v y) * censSurv μ f v z
        = c v z * (1 - atRisk v y) * f v z := by
      rw [← hv]; ring
    rw [e, abs_mul, abs_mul, abs_of_nonneg (hf0 v z)]
    have h1 := hcz v
    have h2 := hwb v
    calc |c v z| * |1 - atRisk v y| * f v z ≤ C * 1 * f v z :=
          mul_le_mul_of_nonneg_right (mul_le_mul h1 h2 (abs_nonneg _)
            ((abs_nonneg _).trans h1)) (hf0 v z)
      _ = C * f v z := by ring
  rw [e1, integral_integral_swap hIw, integral_congr_ae (Filter.Eventually.of_forall e2),
    integral_add ((hcγ.const_mul (censTail μ f y z)).congr (Filter.Eventually.of_forall fun v => by
        show censTail μ f y z * (atRisk v y * (c v z * censHaz μ f v z))
          = c v z * censHaz μ f v z * atRisk v y * censTail μ f y z
        ring)) hcγS]
  have e3 : ∫ v, c v z * censHaz μ f v z * atRisk v y * censTail μ f y z ∂μ
      = censTail μ f y z * cum μ (fun v => c v z * censHaz μ f v z) y := by
    rw [cum, ← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun v => ?_)
    show c v z * censHaz μ f v z * atRisk v y * censTail μ f y z
      = censTail μ f y z * (atRisk v y * (c v z * censHaz μ f v z))
    ring
  have e4 : ∫ v, c v z * censHaz μ f v z * (1 - atRisk v y) * censSurv μ f v z ∂μ
      = ∫ u, (1 - atRisk u y) * (f u z * c u z) ∂μ := by
    refine integral_congr_ae ?_
    filter_upwards [censHaz_mul_censSurv_ae hfm hf0 hfi z] with v hv
    show c v z * censHaz μ f v z * (1 - atRisk v y) * censSurv μ f v z
      = (1 - atRisk v y) * (f v z * c v z)
    rw [← hv]; ring
  rw [e3, e4]
  ring

/-- The normaliser at `t = 0` is `∫ f = 1`. -/
theorem tiltNorm_zero (hfp : ∀ z, ∫ v, f v z ∂μ = 1) (c : ℝ → ℝ → ℝ) (z : ℝ) :
    tiltNorm μ f c 0 z = 1 := by
  rw [← hfp z]
  unfold tiltNorm
  refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
  show f u z * tilt (0 * censDir μ f c u z) = f u z
  rw [zero_mul, tilt_zero, mul_one]

theorem censPath_zero (hfp : ∀ z, ∫ v, f v z ∂μ = 1) (c : ℝ → ℝ → ℝ) :
    censPath μ f c 0 = f := by
  funext v z
  rw [censPath, tiltNorm_zero hfp c z, zero_mul, tilt_zero, mul_one, div_one]

theorem integrable_f_tilt [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hfi : ∀ z, Integrable (fun v => f v z) μ) {c : ℝ → ℝ → ℝ}
    (hcm : Measurable (Function.uncurry c)) (t z : ℝ) {w : ℝ → ℝ} (hw : IsBM w) :
    Integrable (fun u => w u * (f u z * tilt (t * censDir μ f c u z))) μ := by
  obtain ⟨hwm, Cw, hCw⟩ := hw
  have hdm : Measurable (fun u => censDir μ f c u z) :=
    (measurable_censDir hfm hcm).comp (measurable_id.prodMk measurable_const)
  exact ((hfi z).mul_bdd (measurable_tilt.comp (measurable_const.mul hdm)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact abs_tilt_le _)).bdd_mul
    hwm.aestronglyMeasurable (Filter.Eventually.of_forall fun u => by
      rw [Real.norm_eq_abs]; exact hCw u)

theorem tiltNorm_pos [SFinite μ] (hfm : Measurable (Function.uncurry f)) (hf0 : ∀ v z, 0 ≤ f v z)
    (hfi : ∀ z, Integrable (fun v => f v z) μ) (hfp : ∀ z, ∫ v, f v z ∂μ = 1)
    {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c)) (t z : ℝ) :
    0 < tiltNorm μ f c t z := by
  have hint : Integrable (fun u => f u z * tilt (t * censDir μ f c u z)) μ := by
    have := integrable_f_tilt hfm hfi hcm t z (IsBM.const 1)
    exact this.congr (Filter.Eventually.of_forall fun u => one_mul _)
  have hle : ∫ u, (1 / 2 : ℝ) * f u z ∂μ ≤ tiltNorm μ f c t z :=
    integral_mono ((hfi z).const_mul _) hint fun u => by
      show (1 / 2 : ℝ) * f u z ≤ f u z * tilt (t * censDir μ f c u z)
      nlinarith [tilt_ge (t * censDir μ f c u z), hf0 u z]
  rw [integral_const_mul, hfp z] at hle
  linarith

/-- **The censoring path is a submodel of the model**: for every `t`, `f_t(·|z)` is a
conditional probability density w.r.t. `μ`, jointly measurable. -/
theorem censPath_valid [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    (hfp : ∀ z, ∫ v, f v z ∂μ = 1) {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c))
    (t : ℝ) :
    Measurable (Function.uncurry (censPath μ f c t)) ∧ (∀ v z, 0 ≤ censPath μ f c t v z) ∧
      (∀ z, Integrable (fun v => censPath μ f c t v z) μ) ∧
      ∀ z, ∫ v, censPath μ f c t v z ∂μ = 1 := by
  have hdm := measurable_censDir (μ := μ) hfm hcm
  have hNm : Measurable (fun z => tiltNorm μ f c t z) := by
    have hm : Measurable (Function.uncurry fun (z : ℝ) (u : ℝ) =>
        f u z * tilt (t * censDir μ f c u z)) :=
      (hfm.comp (measurable_snd.prodMk measurable_fst)).mul
        (measurable_tilt.comp (measurable_const.mul (hdm.comp (measurable_snd.prodMk measurable_fst))))
    exact (hm.stronglyMeasurable.integral_prod_right (ν := μ)).measurable
  refine ⟨?_, fun v z => ?_, fun z => ?_, fun z => ?_⟩
  · show Measurable fun p : ℝ × ℝ =>
      f p.1 p.2 * tilt (t * censDir μ f c p.1 p.2) / tiltNorm μ f c t p.2
    exact (hfm.mul (measurable_tilt.comp (measurable_const.mul hdm))).div (hNm.comp measurable_snd)
  · exact div_nonneg (mul_nonneg (hf0 v z) (by linarith [tilt_ge (t * censDir μ f c v z)]))
      (tiltNorm_pos hfm hf0 hfi hfp hcm t z).le
  · have := (integrable_f_tilt hfm hfi hcm t z (IsBM.const 1)).div_const (tiltNorm μ f c t z)
    exact this.congr (Filter.Eventually.of_forall fun u => by
      show 1 * (f u z * tilt (t * censDir μ f c u z)) / tiltNorm μ f c t z = censPath μ f c t u z
      rw [one_mul]; rfl)
  · unfold censPath
    rw [integral_div]
    exact div_self (tiltNorm_pos hfm hf0 hfi hfp hcm t z).ne'

/-- `1 − F_{C|Z,t}(y|z)` along the censoring path. -/
theorem censTail_censPath (c : ℝ → ℝ → ℝ) (t y z : ℝ) :
    censTail μ (censPath μ f c t) y z
      = (∫ u, (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z)) ∂μ)
        / tiltNorm μ f c t z := by
  unfold censTail censPath
  rw [← integral_div]
  refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
  show (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z) / tiltNorm μ f c t z)
    = (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z)) / tiltNorm μ f c t z
  ring

theorem hasDerivAt_tiltNorm [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) {c : ℝ → ℝ → ℝ}
    (hcm : Measurable (Function.uncurry c)) {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) :
    HasDerivAt (fun t => tiltNorm μ f c t z) 0 0 := by
  have hdm : Measurable (fun u => censDir μ f c u z) :=
    (measurable_censDir hfm hcm).comp (measurable_id.prodMk measurable_const)
  have key := hasDerivAt_integral_tilt μ (IsBM.const 1) (hfi z) hdm
    (integrable_f_censDir hfm hf0 hfi hcm hcz)
  have e1 : (fun t => ∫ u, 1 * f u z * tilt (t * censDir μ f c u z) ∂μ)
      = fun t => tiltNorm μ f c t z := by
    funext t; unfold tiltNorm
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show 1 * f u z * tilt (t * censDir μ f c u z) = f u z * tilt (t * censDir μ f c u z)
    ring
  have e2 : ∫ u, 1 * f u z * censDir μ f c u z ∂μ = 0 := by
    rw [← integral_f_censDir hfm hf0 hfi hcm hcz]
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show 1 * f u z * censDir μ f c u z = f u z * censDir μ f c u z
    ring
  rw [e1, e2] at key
  exact key

theorem hasDerivAt_censTail_censPath [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    (hfp : ∀ z, ∫ v, f v z ∂μ = 1) {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c))
    {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) {y : ℝ} (hSC : 0 < censTail μ f y z) :
    HasDerivAt (fun t => censTail μ (censPath μ f c t) y z)
      (-(censTail μ f y z * cum μ (fun v => c v z * censHaz μ f v z) y)) 0 := by
  have hdm : Measurable (fun u => censDir μ f c u z) :=
    (measurable_censDir hfm hcm).comp (measurable_id.prodMk measurable_const)
  have hwb : IsBM (fun u => 1 - atRisk u y) :=
    (IsBM.const 1).sub (isBM_atRisk measurable_id' measurable_const)
  have hnum := hasDerivAt_integral_tilt μ hwb (hfi z) hdm
    (integrable_f_censDir hfm hf0 hfi hcm hcz)
  have hN := hasDerivAt_tiltNorm hfm hf0 hfi hcm hcz
  have hquot := hnum.div hN (tiltNorm_pos hfm hf0 hfi hfp hcm 0 z).ne'
  have enum0 : ∫ u, (1 - atRisk u y) * f u z * tilt (0 * censDir μ f c u z) ∂μ
      = censTail μ f y z := by
    unfold censTail
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show (1 - atRisk u y) * f u z * tilt (0 * censDir μ f c u z) = (1 - atRisk u y) * f u z
    rw [zero_mul, tilt_zero, mul_one]
  have ederiv : ∫ u, (1 - atRisk u y) * f u z * censDir μ f c u z ∂μ
      = -(censTail μ f y z * cum μ (fun v => c v z * censHaz μ f v z) y) := by
    rw [← integral_tail_f_censDir hfm hf0 hfi hcm hcz hSC]
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show (1 - atRisk u y) * f u z * censDir μ f c u z
      = (1 - atRisk u y) * (f u z * censDir μ f c u z)
    ring
  refine (hquot.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)).congr_deriv ?_
  · show censTail μ (censPath μ f c t) y z
      = (∫ u, (1 - atRisk u y) * f u z * tilt (t * censDir μ f c u z) ∂μ) / tiltNorm μ f c t z
    rw [censTail_censPath c t y z]
    congr 1
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z))
      = (1 - atRisk u y) * f u z * tilt (t * censDir μ f c u z)
    ring
  · rw [enum0, ederiv, tiltNorm_zero hfp c z]; ring

theorem hasDerivAt_censPath [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    (hfp : ∀ z, ∫ v, f v z ∂μ = 1) {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c))
    {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) (y : ℝ) :
    HasDerivAt (fun t => censPath μ f c t y z) (f y z * censDir μ f c y z) 0 := by
  have hN := hasDerivAt_tiltNorm hfm hf0 hfi hcm hcz
  have h1 : HasDerivAt (fun t : ℝ => t * censDir μ f c y z) (1 * censDir μ f c y z) 0 :=
    (hasDerivAt_id' 0).mul_const _
  have h2 := (hasDerivAt_tilt (0 * censDir μ f c y z)).comp 0 h1
  have hnum := h2.const_mul (f y z)
  have hquot := hnum.div hN (tiltNorm_pos hfm hf0 hfi hfp hcm 0 z).ne'
  refine (hquot.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)).congr_deriv ?_
  · rfl
  · rw [tiltNorm_zero hfp c z, zero_mul, tiltDeriv_zero]; ring

/-- **The censoring scores are the scores of the censoring paths**: at every observation where
the density is positive, `d/dt log p_t(y, δ, z) |_{t=0} = M^C_c(y, δ, z)` for the tilt of
`f_{C|Z}` (no boundedness of the censoring hazard). -/
theorem score_cens (Λ μ : Measure ℝ) [IsFiniteMeasure μ] (θ : ℝ) {f : ℝ → ℝ → ℝ}
    (hfm : Measurable (Function.uncurry f)) (hf0 : ∀ v z, 0 ≤ f v z)
    (hfi : ∀ z, Integrable (fun v => f v z) μ) (hfp : ∀ z, ∫ v, f v z ∂μ = 1)
    {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c)) {C : ℝ} {y d z : ℝ}
    (hcz : ∀ v, |c v z| ≤ C) (hd : d = 0 ∨ d = 1) (hpos : 0 < coxDens Λ μ θ f y d z) :
    HasDerivAt (fun t => Real.log (vdvDens θ (fun _ => 1) (cumLam Λ)
        (censTail μ (censPath μ f c t)) (censPath μ f c t) (fun _ => 1) y d z))
      (censFun μ (censHaz μ f) c y d z) 0 := by
  have hth : HasDerivAt (fun _ : ℝ => θ) 0 0 := hasDerivAt_const_zero θ
  rcases hd with rfl | rfl
  · simp only [coxDens, vdvDens_zero] at hpos
    simp only [vdvDens_zero]
    have hF := hasDerivAt_censPath hfm hf0 hfi hfp hcm hcz y
    have hF0 : censPath μ f c 0 y z = f y z := by rw [censPath_zero hfp c]
    have key := hasDerivAt_log_cens (z := z) hth (hasDerivAt_const_zero (cumLam Λ y)) hF
      (hasDerivAt_const_zero 1) (by rw [hF0]; exact hpos)
    have hfy : f y z ≠ 0 := by
      intro h0; rw [h0, mul_zero, zero_mul] at hpos; exact lt_irrefl 0 hpos
    convert key using 1
    rw [hF0, mul_div_cancel_left₀ _ hfy]
    simp only [zero_mul, add_zero, mul_zero, neg_zero, zero_add, zero_div]
    rfl
  · simp only [coxDens, vdvDens_one] at hpos
    simp only [vdvDens_one]
    have hSC : 0 < censTail μ f y z := by
      have h5 := (mul_pos_iff_of_pos_right (zero_lt_one' ℝ)).mp hpos
      exact (mul_pos_iff_of_pos_left (mul_pos (mul_pos (Real.exp_pos _) zero_lt_one)
        (Real.exp_pos _))).mp h5
    have hS := hasDerivAt_censTail_censPath hfm hf0 hfi hfp hcm hcz hSC
    have hS0 : censTail μ (censPath μ f c 0) y z = censTail μ f y z := by
      rw [censPath_zero hfp c]
    have key := hasDerivAt_log_event (z := z) hth (hasDerivAt_const_zero 1)
      (hasDerivAt_const_zero (cumLam Λ y)) hS (hasDerivAt_const_zero 1)
      (by rw [hS0]; exact hpos)
    convert key using 1
    rw [hS0, neg_div, mul_div_cancel_left₀ _ hSC.ne']
    simp only [censFun, zero_mul, add_zero, mul_zero, zero_add, zero_div, sub_self, zero_sub]

end CensPath

/-! ## §13 van der Vaart's model: the density hypothesis, the derived compensator identities,
and the tangent connection

`VdVModel` states van der Vaart's model literally: the law of `X = (Y, Δ, Z)` has the density
`coxDens` (his formula) w.r.t. `(Λ ⊗ δ₁ + μ ⊗ δ₀) ⊗ P_Z` (event times dominated by `Λ`, censoring
times by the common finite measure `μ`, `Z` by its own law), with `Z` bounded, `Λ` finite and
atomless, `f_{C|Z}` a conditional probability density, and `Ĩ ≠ 0`. The observation constraints
`Δ ∈ {0, 1}` and `|Z| ≤ K` are hypotheses ALMOST SURELY (`∀ᵐ ω ∂P`, as the score-root `CoxLaw` states
them): no null-set normalisation of `(Δ, Z)` is assumed.
From the density alone this section DERIVES the event compensator identity (C1) (`VdVModel.compensator`) and
the censoring compensator identity (C2) (`VdVModel.compensatorC`) -- via the exponential formula
`∫_{(−∞,y]} a e^{−a Λ(s)} dΛ(s) = 1 − e^{−a Λ(y)}` (`cum_exp_cumLam`) and the at-risk identity
`P(Y ≥ t | Z) = e^{−e^{θZ}Λ(t)} P(C ≥ t | Z)` (`atRisk_identity`) -- hence `CoxScoreLawPW` and
`CensoringLaw` (`toCoxScoreLaw`, `toCensoringLaw`); and it PROVES that every generator of the full
tangent span is the score of a submodel of the model through `P` (`tangent_connection`).

Proof organisation for the almost-sure hypotheses: the results whose proofs need `Δ ∈ {0, 1}` or
`|Z| ≤ K` at every `ω` are first proved for the pointwise-normalised auxiliary structure
`VdVModelPW`, and a law satisfying `VdVModel` is reduced to it INSIDE the proofs by the
`P`-a.e.-equal modification `(modD D Z K, modZ D Z K)` of `(Δ, Z)` (`VdVModel.toPW`): the
modification changes no integral against `P` and no `L²(P)` class. The `CoxScoreLawPW` produced by
`VdVModel.toCoxScoreLaw` is the observed-data law of the modified observation (same `L²(P)`
classes); the printed candidate `VdVModel.printedC` is evaluated at the observed `(Y, Δ, Z)`. -/

theorem cumLam_nonneg (Λ : Measure ℝ) (y : ℝ) : 0 ≤ cumLam Λ y :=
  integral_nonneg fun _ => mul_nonneg (atRisk_nonneg _ _) zero_le_one

theorem cumLam_le (Λ : Measure ℝ) [IsFiniteMeasure Λ] (y : ℝ) : cumLam Λ y ≤ Λ.real Set.univ := by
  have h := abs_cum_le Λ (a := fun _ => (1 : ℝ)) (C := 1) (fun _ => by norm_num) y
  rw [one_mul] at h
  exact (le_abs_self _).trans h

theorem measurable_cumLam (Λ : Measure ℝ) [SFinite Λ] : Measurable (cumLam Λ) := by
  have h : Measurable (fun p : ℝ × ℝ => cum Λ (fun _ => (1 : ℝ)) p.1) :=
    measurable_cum Λ (k := fun _ _ => (1 : ℝ)) measurable_const
  exact h.comp (measurable_id.prodMk (measurable_const : Measurable fun _ : ℝ => (0 : ℝ)))

theorem isBM_cumLam (Λ : Measure ℝ) [IsFiniteMeasure Λ] : IsBM (cumLam Λ) :=
  ⟨measurable_cumLam Λ, Λ.real Set.univ, fun s => by
    rw [abs_of_nonneg (cumLam_nonneg Λ s)]; exact cumLam_le Λ s⟩

/-- `∫_{(−∞,y]} Λ(s)ⁿ dΛ(s) = Λ(y)ⁿ⁺¹/(n + 1)` for atomless `Λ` (the product decomposition). -/
theorem cum_cumLam_pow (Λ : Measure ℝ) [IsFiniteMeasure Λ] (hΛ : ∀ t, Λ {t} = 0) (n : ℕ)
    (y : ℝ) : cum Λ (fun s => cumLam Λ s ^ n) y = cumLam Λ y ^ (n + 1) / ((n : ℝ) + 1) := by
  induction n generalizing y with
  | zero =>
    simp only [pow_zero, zero_add, pow_one, Nat.cast_zero, div_one]
    rfl
  | succ n ih =>
    have hFn : IsBM (fun s => cumLam Λ s ^ n) :=
      ⟨(measurable_cumLam Λ).pow_const n, Λ.real Set.univ ^ n, fun s => by
        rw [abs_pow, abs_of_nonneg (cumLam_nonneg Λ s)]
        exact pow_le_pow_left₀ (cumLam_nonneg Λ s) (cumLam_le Λ s) n⟩
    have hprod : cumLam Λ y * cum Λ (fun s => cumLam Λ s ^ n) y
        = cum Λ (fun t => 1 * cum Λ (fun s => cumLam Λ s ^ n) t) y
          + cum Λ (fun v => cumLam Λ v ^ n * cumLam Λ v) y :=
      cum_mul_cum Λ Λ hΛ (IsBM.const 1) hFn y
    have e1 : cum Λ (fun t => 1 * cum Λ (fun s => cumLam Λ s ^ n) t) y
        = cum Λ (fun t => cumLam Λ t ^ (n + 1)) y / ((n : ℝ) + 1) := by
      unfold cum
      rw [← integral_div]
      refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
      show atRisk t y * (1 * cum Λ (fun s => cumLam Λ s ^ n) t)
        = atRisk t y * cumLam Λ t ^ (n + 1) / ((n : ℝ) + 1)
      rw [ih t]; ring
    have e2 : cum Λ (fun v => cumLam Λ v ^ n * cumLam Λ v) y
        = cum Λ (fun t => cumLam Λ t ^ (n + 1)) y := by
      unfold cum
      refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
      show atRisk t y * (cumLam Λ t ^ n * cumLam Λ t) = atRisk t y * cumLam Λ t ^ (n + 1)
      ring
    rw [ih y, e1, e2] at hprod
    have hn : ((n : ℝ) + 1) ≠ 0 := by positivity
    have hn2 : ((n : ℝ) + 1 + 1) ≠ 0 := by positivity
    have h4 : cumLam Λ y * (cumLam Λ y ^ (n + 1) / ((n : ℝ) + 1)) * ((n : ℝ) + 1)
        = (cum Λ (fun t => cumLam Λ t ^ (n + 1)) y / ((n : ℝ) + 1)
          + cum Λ (fun t => cumLam Λ t ^ (n + 1)) y) * ((n : ℝ) + 1) := by rw [hprod]
    rw [mul_assoc, div_mul_cancel₀ _ hn, add_mul, div_mul_cancel₀ _ hn] at h4
    push_cast
    rw [eq_div_iff hn2]
    linear_combination (-1 : ℝ) * h4

theorem hasSum_exp_real (x : ℝ) :
    HasSum (fun n => x ^ n / (Nat.factorial n : ℝ)) (Real.exp x) := by
  rw [Real.exp_eq_exp_ℝ]
  exact NormedSpace.expSeries_div_hasSum_exp x

theorem abs_partialExp_le (x : ℝ) (N : ℕ) :
    |∑ n ∈ Finset.range N, x ^ n / (Nat.factorial n : ℝ)| ≤ Real.exp |x| := by
  calc |∑ n ∈ Finset.range N, x ^ n / (Nat.factorial n : ℝ)|
      ≤ ∑ n ∈ Finset.range N, |x ^ n / (Nat.factorial n : ℝ)| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ n ∈ Finset.range N, |x| ^ n / (Nat.factorial n : ℝ) := by
        refine Finset.sum_congr rfl fun n _ => ?_
        rw [abs_div, abs_pow, abs_of_pos
          (show (0 : ℝ) < (Nat.factorial n : ℝ) by exact_mod_cast Nat.factorial_pos n)]
    _ ≤ Real.exp |x| := Real.sum_le_exp_of_nonneg (abs_nonneg x) N

/-- **The exponential formula** for an atomless finite `Λ`:
`∫_{(−∞,y]} a e^{−a Λ(s)} dΛ(s) = 1 − e^{−a Λ(y)}`, i.e. `d e^{−aΛ} = −a e^{−aΛ} dΛ`
(termwise integration of the exponential series, `cum_cumLam_pow`). -/
theorem cum_exp_cumLam (Λ : Measure ℝ) [IsFiniteMeasure Λ] (hΛ : ∀ t, Λ {t} = 0) (a y : ℝ) :
    cum Λ (fun s => a * Real.exp (-(a * cumLam Λ s))) y = 1 - Real.exp (-(a * cumLam Λ y)) := by
  have hFm := measurable_cumLam Λ
  have hpart : ∀ N : ℕ, cum Λ (fun s => a * ∑ n ∈ Finset.range N,
        (-(a * cumLam Λ s)) ^ n / (Nat.factorial n : ℝ)) y
      = 1 - ∑ n ∈ Finset.range (N + 1), (-(a * cumLam Λ y)) ^ n / (Nat.factorial n : ℝ) := by
    intro N
    have hpt : ∀ s, atRisk s y * (a * ∑ n ∈ Finset.range N,
          (-(a * cumLam Λ s)) ^ n / (Nat.factorial n : ℝ))
        = ∑ n ∈ Finset.range N, a * (-a) ^ n / (Nat.factorial n : ℝ)
          * (atRisk s y * cumLam Λ s ^ n) := by
      intro s
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun n _ => ?_
      rw [neg_mul_eq_neg_mul, mul_pow]
      ring
    have hlin : cum Λ (fun s => a * ∑ n ∈ Finset.range N,
          (-(a * cumLam Λ s)) ^ n / (Nat.factorial n : ℝ)) y
        = ∑ n ∈ Finset.range N, a * (-a) ^ n / (Nat.factorial n : ℝ)
          * cum Λ (fun s => cumLam Λ s ^ n) y := by
      unfold cum
      rw [integral_congr_ae (Filter.Eventually.of_forall hpt), integral_finset_sum]
      · refine Finset.sum_congr rfl fun n _ => ?_
        rw [integral_const_mul]
      · intro n _
        have hFn : IsBM (fun s => cumLam Λ s ^ n) :=
          ⟨hFm.pow_const n, Λ.real Set.univ ^ n, fun s => by
            rw [abs_pow, abs_of_nonneg (cumLam_nonneg Λ s)]
            exact pow_le_pow_left₀ (cumLam_nonneg Λ s) (cumLam_le Λ s) n⟩
        exact (integrable_atRisk_mul Λ hFn y).const_mul _
    rw [hlin]
    simp only [cum_cumLam_pow Λ hΛ]
    clear hlin hpt
    induction N with
    | zero => simp
    | succ N ihN =>
      rw [Finset.sum_range_succ, ihN, Finset.sum_range_succ _ (N + 1), Nat.factorial_succ]
      push_cast
      field_simp
      ring
  have hexp : ∀ x : ℝ, Filter.Tendsto (fun N => ∑ n ∈ Finset.range N,
      x ^ n / (Nat.factorial n : ℝ)) Filter.atTop (nhds (Real.exp x)) :=
    fun x => (hasSum_exp_real x).tendsto_sum_nat
  have hbound : ∀ (N : ℕ) s, |atRisk s y * (a * ∑ n ∈ Finset.range N,
      (-(a * cumLam Λ s)) ^ n / (Nat.factorial n : ℝ))|
      ≤ |a| * Real.exp (|a| * Λ.real Set.univ) := by
    intro N s
    rw [abs_mul, abs_mul]
    have h1 := abs_atRisk_le s y
    have h2 := abs_partialExp_le (-(a * cumLam Λ s)) N
    have h3 : Real.exp |-(a * cumLam Λ s)| ≤ Real.exp (|a| * Λ.real Set.univ) := by
      apply Real.exp_le_exp.mpr
      rw [abs_neg, abs_mul, abs_of_nonneg (cumLam_nonneg Λ s)]
      exact mul_le_mul_of_nonneg_left (cumLam_le Λ s) (abs_nonneg a)
    calc |atRisk s y| * (|a| * |∑ n ∈ Finset.range N,
          (-(a * cumLam Λ s)) ^ n / (Nat.factorial n : ℝ)|)
        ≤ 1 * (|a| * Real.exp (|a| * Λ.real Set.univ)) :=
          mul_le_mul h1 (mul_le_mul_of_nonneg_left (h2.trans h3) (abs_nonneg a))
            (by positivity) zero_le_one
      _ = |a| * Real.exp (|a| * Λ.real Set.univ) := one_mul _
  have hL : Filter.Tendsto (fun N : ℕ => cum Λ (fun s => a * ∑ n ∈ Finset.range N,
      (-(a * cumLam Λ s)) ^ n / (Nat.factorial n : ℝ)) y) Filter.atTop
      (nhds (cum Λ (fun s => a * Real.exp (-(a * cumLam Λ s))) y)) := by
    unfold cum
    refine tendsto_integral_of_dominated_convergence
      (fun _ => |a| * Real.exp (|a| * Λ.real Set.univ)) (fun N => ?_) (integrable_const _)
      (fun N => Filter.Eventually.of_forall fun s => ?_)
      (Filter.Eventually.of_forall fun s => ?_)
    · have hm : Measurable (fun s => atRisk s y * (a * ∑ n ∈ Finset.range N,
          (-(a * cumLam Λ s)) ^ n / (Nat.factorial n : ℝ))) :=
        (measurable_atRisk.comp (measurable_id'.prodMk measurable_const)).mul
          (measurable_const.mul (Finset.measurable_sum _ fun n _ =>
            ((measurable_const.mul hFm).neg.pow_const n).div_const _))
      exact hm.aestronglyMeasurable
    · rw [Real.norm_eq_abs]; exact hbound N s
    · exact ((hexp _).const_mul a).const_mul _
  have hR : Filter.Tendsto (fun N : ℕ => 1 - ∑ n ∈ Finset.range (N + 1),
      (-(a * cumLam Λ y)) ^ n / (Nat.factorial n : ℝ)) Filter.atTop
      (nhds (1 - Real.exp (-(a * cumLam Λ y)))) :=
    ((hexp _).comp (Filter.tendsto_add_atTop_nat 1)).const_sub 1
  exact tendsto_nhds_unique (hL.congr hpart) hR

section VdVCalculus

variable {μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

theorem measurable_censTail [SFinite μ] (hfm : Measurable (Function.uncurry f)) :
    Measurable (fun p : ℝ × ℝ => censTail μ f p.1 p.2) := by
  have hm : Measurable (Function.uncurry fun (p : ℝ × ℝ) (u : ℝ) =>
      (1 - atRisk u p.1) * f u p.2) :=
    (measurable_const.sub (measurable_atRisk.comp
      (measurable_snd.prodMk (measurable_fst.comp measurable_fst)))).mul
      (hfm.comp (measurable_snd.prodMk (measurable_snd.comp measurable_fst)))
  exact (hm.stronglyMeasurable.integral_prod_right (ν := μ)).measurable

theorem measurable_coxDens_one (Λ : Measure ℝ) [SFinite Λ] [SFinite μ] (θ : ℝ)
    (hfm : Measurable (Function.uncurry f)) :
    Measurable (fun p : ℝ × ℝ => coxDens Λ μ θ f p.1 1 p.2) := by
  have hE : Measurable (fun p : ℝ × ℝ => Real.exp (θ * p.2)) :=
    (measurable_const.mul measurable_snd).exp
  show Measurable fun p : ℝ × ℝ => vdvDens θ (fun _ => 1) (cumLam Λ) (censTail μ f) f
    (fun _ => 1) p.1 1 p.2
  simp only [vdvDens_one]
  exact (((hE.mul measurable_const).mul (hE.mul ((measurable_cumLam Λ).comp
    measurable_fst)).neg.exp).mul (measurable_censTail hfm)).mul measurable_const

theorem measurable_coxDens_zero (Λ : Measure ℝ) [SFinite Λ] (θ : ℝ)
    (hfm : Measurable (Function.uncurry f)) :
    Measurable (fun p : ℝ × ℝ => coxDens Λ μ θ f p.1 0 p.2) := by
  have hE : Measurable (fun p : ℝ × ℝ => Real.exp (θ * p.2)) :=
    (measurable_const.mul measurable_snd).exp
  show Measurable fun p : ℝ × ℝ => vdvDens θ (fun _ => 1) (cumLam Λ) (censTail μ f) f
    (fun _ => 1) p.1 0 p.2
  simp only [vdvDens_zero]
  exact ((hE.mul ((measurable_cumLam Λ).comp measurable_fst)).neg.exp.mul hfm).mul
    measurable_const

theorem measurable_coxDens (Λ : Measure ℝ) [SFinite Λ] [SFinite μ] (θ : ℝ)
    (hfm : Measurable (Function.uncurry f)) :
    Measurable (fun p : ℝ × ℝ × ℝ => coxDens Λ μ θ f p.1 p.2.1 p.2.2) := by
  have h1 : Measurable (fun p : ℝ × ℝ × ℝ => coxDens Λ μ θ f p.1 1 p.2.2) :=
    (measurable_coxDens_one Λ θ hfm (μ := μ)).comp
      (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
  have h0 : Measurable (fun p : ℝ × ℝ × ℝ => coxDens Λ μ θ f p.1 0 p.2.2) :=
    (measurable_coxDens_zero Λ θ hfm (μ := μ)).comp
      (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
  have e : (fun p : ℝ × ℝ × ℝ => coxDens Λ μ θ f p.1 p.2.1 p.2.2)
      = fun p => if p.2.1 = 1 then coxDens Λ μ θ f p.1 1 p.2.2
          else coxDens Λ μ θ f p.1 0 p.2.2 := by
    funext p
    by_cases hp : p.2.1 = 1
    · rw [if_pos hp, hp]
    · rw [if_neg hp]
      simp only [coxDens, vdvDens, if_neg hp, if_neg (zero_ne_one' ℝ)]
  rw [e]
  exact Measurable.ite (measurableSet_eq_fun (measurable_fst.comp measurable_snd) measurable_const)
    h1 h0

theorem coxDens_one_eq (Λ : Measure ℝ) (θ : ℝ) (y z : ℝ) :
    coxDens Λ μ θ f y 1 z = Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))
      * censTail μ f y z := by
  rw [coxDens, vdvDens_one]; ring

theorem coxDens_zero_eq (Λ : Measure ℝ) (θ : ℝ) (y z : ℝ) :
    coxDens Λ μ θ f y 0 z = Real.exp (-(Real.exp (θ * z) * cumLam Λ y)) * f y z := by
  rw [coxDens, vdvDens_zero]; ring

theorem censTail_le (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    (y z : ℝ) : censTail μ f y z ≤ ∫ v, f v z ∂μ := by
  refine integral_mono ((hfi z).bdd_mul
      (measurable_const.sub (measurable_atRisk.comp
        (measurable_id'.prodMk measurable_const))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by
        rw [Real.norm_eq_abs]; exact abs_one_sub_atRisk_le u y)) (hfi z) fun u => ?_
  show (1 - atRisk u y) * f u z ≤ f u z
  nlinarith [atRisk_nonneg u y, hf0 u z]

/-- **`1 − F_{C|Z}(t|z) = P(C ≥ t|z)` for `Λ`-a.e. `t`**: they differ only at atoms of the
censoring law (Tonelli; `Λ` atomless). -/
theorem censTail_ae_eq_censSurv (Λ : Measure ℝ) [IsFiniteMeasure Λ] [IsFiniteMeasure μ]
    (hΛ : ∀ t, Λ {t} = 0) (hfm : Measurable (Function.uncurry f)) (hf0 : ∀ v z, 0 ≤ f v z)
    (hfi : ∀ z, Integrable (fun v => f v z) μ) (z : ℝ) :
    ∀ᵐ t ∂Λ, censTail μ f t z = censSurv μ f t z := by
  have hfzm : Measurable (fun v => f v z) := hfm.comp (measurable_id.prodMk measurable_const)
  have hd : ∀ t, censSurv μ f t z - censTail μ f t z
      = ∫ u, (if u = t then f u z else 0) ∂μ := by
    intro t
    have i1 : Integrable (fun u => atRisk t u * f u z) μ :=
      (hfi z).bdd_mul (measurable_atRisk.comp
        (measurable_const.prodMk measurable_id')).aestronglyMeasurable
        (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact abs_atRisk_le t u)
    have i2 : Integrable (fun u => (1 - atRisk u t) * f u z) μ :=
      (hfi z).bdd_mul (measurable_const.sub (measurable_atRisk.comp
        (measurable_id'.prodMk measurable_const))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun u => by
          rw [Real.norm_eq_abs]; exact abs_one_sub_atRisk_le u t)
    rw [censSurv, censTail, ← integral_sub i1 i2]
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show atRisk t u * f u z - (1 - atRisk u t) * f u z = if u = t then f u z else 0
    by_cases hut : u = t
    · rw [if_pos hut, hut, atRisk_of_le le_rfl]; ring
    · rw [if_neg hut]
      rcases lt_or_gt_of_ne hut with h1 | h1
      · rw [atRisk_of_lt h1, atRisk_of_le h1.le]; ring
      · rw [atRisk_of_le h1.le, atRisk_of_lt h1]; ring
  have hnn : ∀ t, 0 ≤ censSurv μ f t z - censTail μ f t z := fun t => by
    rw [hd t]
    exact integral_nonneg fun u => by
      show 0 ≤ (if u = t then f u z else 0)
      split_ifs
      · exact hf0 u z
      · exact le_rfl
  have hIm : Measurable (Function.uncurry fun (t u : ℝ) => if u = t then f u z else 0) :=
    Measurable.ite (measurableSet_eq_fun measurable_snd measurable_fst)
      (hfzm.comp measurable_snd) measurable_const
  have hI : Integrable (Function.uncurry fun (t u : ℝ) => if u = t then f u z else 0)
      (Λ.prod μ) := by
    refine Integrable.mono' ((integrable_const (1 : ℝ)).mul_prod (hfi z))
      hIm.aestronglyMeasurable (Filter.Eventually.of_forall fun q => ?_)
    show ‖(if q.2 = q.1 then f q.2 z else 0)‖ ≤ 1 * f q.2 z
    rw [Real.norm_eq_abs, one_mul]
    split_ifs
    · rw [abs_of_nonneg (hf0 _ _)]
    · rw [abs_zero]; exact hf0 _ _
  have hSm : Measurable (fun t => censSurv μ f t z - censTail μ f t z) :=
    ((measurable_censSurv hfm).comp (measurable_id.prodMk measurable_const)).sub
      ((measurable_censTail hfm).comp (measurable_id.prodMk measurable_const))
  have hSi : Integrable (fun t => censSurv μ f t z - censTail μ f t z) Λ := by
    refine Integrable.of_bound hSm.aestronglyMeasurable (∫ v, f v z ∂μ)
      (Filter.Eventually.of_forall fun t => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (hnn t)]
    have h1 : censSurv μ f t z ≤ ∫ v, f v z ∂μ :=
      integral_mono ((hfi z).bdd_mul (measurable_atRisk.comp
        (measurable_const.prodMk measurable_id')).aestronglyMeasurable
        (Filter.Eventually.of_forall fun u => by
          rw [Real.norm_eq_abs]; exact abs_atRisk_le t u)) (hfi z) fun u => by
        show atRisk t u * f u z ≤ f u z
        nlinarith [atRisk_le_one t u, hf0 u z]
    linarith [censTail_nonneg (μ := μ) hf0 t z]
  have hint0 : ∫ t, (censSurv μ f t z - censTail μ f t z) ∂Λ = 0 := by
    rw [integral_congr_ae (Filter.Eventually.of_forall hd), integral_integral_swap hI]
    refine integral_eq_zero_of_ae (Filter.Eventually.of_forall fun u => ?_)
    show ∫ t, (if u = t then f u z else 0) ∂Λ = 0
    refine integral_eq_zero_of_ae ?_
    have hne : ∀ᵐ t ∂Λ, t ≠ u := by
      rw [ae_iff]
      have : {t : ℝ | ¬t ≠ u} = {u} := by ext t; simp
      rw [this]; exact hΛ u
    filter_upwards [hne] with t ht
    show (if u = t then f u z else 0) = 0
    rw [if_neg (fun h => ht h.symm)]
  have hae := (integral_eq_zero_iff_of_nonneg hnn hSi).mp hint0
  filter_upwards [hae] with t ht
  have h0 : censSurv μ f t z - censTail μ f t z = 0 := ht
  linarith

/-- **The at-risk identity of van der Vaart's density**: `P(Y ≥ t | Z = z) = S_T(t|z) P(C ≥ t | Z = z)`
with `S_T(t|z) = e^{−e^{θz}Λ(t)}`, computed from the density (Fubini, the tail identity, and the
exponential formula). -/
theorem atRisk_identity (Λ : Measure ℝ) [IsFiniteMeasure Λ] [IsFiniteMeasure μ]
    (hΛ : ∀ t, Λ {t} = 0) (θ : ℝ) (hfm : Measurable (Function.uncurry f))
    (hfi : ∀ z, Integrable (fun v => f v z) μ) (z t : ℝ) :
    ∫ y, atRisk t y * coxDens Λ μ θ f y 1 z ∂Λ + ∫ y, atRisk t y * coxDens Λ μ θ f y 0 z ∂μ
      = Real.exp (-(Real.exp (θ * z) * cumLam Λ t)) * censSurv μ f t z := by
  have hfzm : Measurable (fun v => f v z) := hfm.comp (measurable_id.prodMk measurable_const)
  have hSTm : Measurable (fun y => Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) :=
    (measurable_const.mul (measurable_cumLam Λ)).neg.exp
  have hST1 : ∀ y, |Real.exp (-(Real.exp (θ * z) * cumLam Λ y))| ≤ 1 := fun y => by
    rw [abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff, neg_nonpos]
    exact mul_nonneg (Real.exp_pos _).le (cumLam_nonneg Λ y)
  have hg : IsBM (fun y => Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) :=
    (IsBM.const _).mul ⟨hSTm, 1, hST1⟩
  have hinner : ∀ u, ∫ y, atRisk t y * (1 - atRisk u y)
        * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) ∂Λ
      = atRisk t u * (Real.exp (-(Real.exp (θ * z) * cumLam Λ t))
          - Real.exp (-(Real.exp (θ * z) * cumLam Λ u))) := by
    intro u
    have hne : ∀ᵐ y ∂Λ, y ≠ u := by
      rw [ae_iff]
      have : {y : ℝ | ¬y ≠ u} = {u} := by ext y; simp
      rw [this]; exact hΛ u
    have e : ∫ y, atRisk t y * (1 - atRisk u y)
          * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) ∂Λ
        = ∫ y, atRisk y u * atRisk t y
          * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) ∂Λ := by
      refine integral_congr_ae ?_
      filter_upwards [hne] with y hy
      show atRisk t y * (1 - atRisk u y)
          * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y)))
        = atRisk y u * atRisk t y
          * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y)))
      rcases lt_or_gt_of_ne hy with hlt | hgt
      · rw [atRisk_of_lt hlt, atRisk_of_le hlt.le]; ring
      · rw [atRisk_of_le hgt.le, atRisk_of_lt hgt]; ring
    rw [e, tail_eq Λ hΛ hg t u, cum_exp_cumLam Λ hΛ _ u, cum_exp_cumLam Λ hΛ _ t]
    ring
  have hI : Integrable (Function.uncurry fun (y u : ℝ) => atRisk t y * (1 - atRisk u y)
      * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) * f u z) (Λ.prod μ) := by
    have hB : Measurable (fun q : ℝ × ℝ => atRisk t q.1 * (1 - atRisk q.2 q.1)
        * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ q.1)))) :=
      ((measurable_atRisk.comp (measurable_const.prodMk measurable_fst)).mul
        (measurable_const.sub (measurable_atRisk.comp (measurable_snd.prodMk measurable_fst)))).mul
        (measurable_const.mul (hSTm.comp measurable_fst))
    obtain ⟨-, Cg, hCg⟩ := hg
    refine (((integrable_const (1 : ℝ)).mul_prod (hfi z)).bdd_mul hB.aestronglyMeasurable
      (c := Cg) (Filter.Eventually.of_forall fun q => ?_)).congr
      (Filter.Eventually.of_forall fun q => ?_)
    · rw [Real.norm_eq_abs, abs_mul, abs_mul]
      calc |atRisk t q.1| * |1 - atRisk q.2 q.1|
            * |Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ q.1))|
          ≤ 1 * 1 * Cg := mul_le_mul (mul_le_mul (abs_atRisk_le _ _)
              (abs_one_sub_atRisk_le _ _) (abs_nonneg _) zero_le_one) (hCg q.1) (abs_nonneg _)
              (by norm_num)
        _ = Cg := by ring
    · show atRisk t q.1 * (1 - atRisk q.2 q.1)
          * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ q.1))) * (1 * f q.2 z)
        = atRisk t q.1 * (1 - atRisk q.2 q.1)
          * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ q.1))) * f q.2 z
      ring
  have e1 : ∫ y, atRisk t y * coxDens Λ μ θ f y 1 z ∂Λ
      = ∫ u, f u z * (atRisk t u * (Real.exp (-(Real.exp (θ * z) * cumLam Λ t))
          - Real.exp (-(Real.exp (θ * z) * cumLam Λ u)))) ∂μ := by
    have hpt1 : ∀ y, atRisk t y * coxDens Λ μ θ f y 1 z
        = ∫ u, atRisk t y * (1 - atRisk u y)
            * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) * f u z ∂μ := by
      intro y
      have e : ∫ u, atRisk t y * (1 - atRisk u y)
            * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) * f u z ∂μ
          = (atRisk t y * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))))
            * ∫ u, (1 - atRisk u y) * f u z ∂μ := by
        rw [← integral_const_mul]
        refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
        show atRisk t y * (1 - atRisk u y)
            * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) * f u z
          = atRisk t y * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y)))
            * ((1 - atRisk u y) * f u z)
        ring
      rw [e, coxDens_one_eq, censTail]
      ring
    calc ∫ y, atRisk t y * coxDens Λ μ θ f y 1 z ∂Λ
        = ∫ y, ∫ u, atRisk t y * (1 - atRisk u y)
            * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) * f u z ∂μ ∂Λ :=
          integral_congr_ae (Filter.Eventually.of_forall hpt1)
      _ = ∫ u, ∫ y, atRisk t y * (1 - atRisk u y)
            * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) * f u z ∂Λ ∂μ :=
          integral_integral_swap hI
      _ = _ := by
          refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
          show ∫ y, atRisk t y * (1 - atRisk u y)
              * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) * f u z ∂Λ
            = f u z * (atRisk t u * (Real.exp (-(Real.exp (θ * z) * cumLam Λ t))
              - Real.exp (-(Real.exp (θ * z) * cumLam Λ u))))
          rw [integral_mul_const, hinner u]; ring
  have e2 : ∫ y, atRisk t y * coxDens Λ μ θ f y 0 z ∂μ
      = ∫ u, atRisk t u * Real.exp (-(Real.exp (θ * z) * cumLam Λ u)) * f u z ∂μ := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    show atRisk t u * coxDens Λ μ θ f u 0 z = _
    rw [coxDens_zero_eq]; ring
  have i1 : Integrable (fun u => f u z * (atRisk t u * (Real.exp (-(Real.exp (θ * z) * cumLam Λ t))
      - Real.exp (-(Real.exp (θ * z) * cumLam Λ u))))) μ :=
    (hfi z).mul_bdd ((measurable_atRisk.comp (measurable_const.prodMk measurable_id')).mul
      (measurable_const.sub hSTm)).aestronglyMeasurable
      (c := 2) (Filter.Eventually.of_forall fun u => by
        rw [Real.norm_eq_abs, abs_mul]
        calc |atRisk t u| * |Real.exp (-(Real.exp (θ * z) * cumLam Λ t))
              - Real.exp (-(Real.exp (θ * z) * cumLam Λ u))|
            ≤ 1 * (1 + 1) := mul_le_mul (abs_atRisk_le _ _)
              ((abs_sub _ _).trans (add_le_add (hST1 t) (hST1 u))) (abs_nonneg _) zero_le_one
          _ = 2 := by norm_num)
  have i2 : Integrable (fun u => atRisk t u * Real.exp (-(Real.exp (θ * z) * cumLam Λ u))
      * f u z) μ :=
    (hfi z).bdd_mul ((measurable_atRisk.comp (measurable_const.prodMk measurable_id')).mul
      hSTm).aestronglyMeasurable (c := 1) (Filter.Eventually.of_forall fun u => by
        rw [Real.norm_eq_abs, abs_mul]
        calc |atRisk t u| * |Real.exp (-(Real.exp (θ * z) * cumLam Λ u))| ≤ 1 * 1 :=
              mul_le_mul (abs_atRisk_le _ _) (hST1 u) (abs_nonneg _) zero_le_one
          _ = 1 := one_mul 1)
  rw [e1, e2, ← integral_add i1 i2, censSurv, ← integral_const_mul]
  refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
  show f u z * (atRisk t u * (Real.exp (-(Real.exp (θ * z) * cumLam Λ t))
      - Real.exp (-(Real.exp (θ * z) * cumLam Λ u))))
      + atRisk t u * Real.exp (-(Real.exp (θ * z) * cumLam Λ u)) * f u z
    = Real.exp (-(Real.exp (θ * z) * cumLam Λ t)) * (atRisk t u * f u z)
  ring

/-- The at-risk identity in Tonelli form. -/
theorem atRisk_identity_lintegral (Λ : Measure ℝ) [IsFiniteMeasure Λ] [IsFiniteMeasure μ]
    (hΛ : ∀ t, Λ {t} = 0) (θ : ℝ) (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) (z t : ℝ) :
    ∫⁻ y, ENNReal.ofReal (atRisk t y) * ENNReal.ofReal (coxDens Λ μ θ f y 1 z) ∂Λ
      + ∫⁻ y, ENNReal.ofReal (atRisk t y) * ENNReal.ofReal (coxDens Λ μ θ f y 0 z) ∂μ
      = ENNReal.ofReal (Real.exp (-(Real.exp (θ * z) * cumLam Λ t)) * censSurv μ f t z) := by
  have hp1 : ∀ y, 0 ≤ coxDens Λ μ θ f y 1 z := fun y => by
    rw [coxDens_one_eq]
    exact mul_nonneg (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)
      (censTail_nonneg hf0 y z)
  have hp0 : ∀ y, 0 ≤ coxDens Λ μ θ f y 0 z := fun y => by
    rw [coxDens_zero_eq]; exact mul_nonneg (Real.exp_pos _).le (hf0 y z)
  have hm1 : Measurable (fun y => coxDens Λ μ θ f y 1 z) :=
    (measurable_coxDens_one Λ θ hfm (μ := μ)).comp (measurable_id.prodMk measurable_const)
  have hm0 : Measurable (fun y => coxDens Λ μ θ f y 0 z) :=
    (measurable_coxDens_zero Λ θ hfm (μ := μ)).comp (measurable_id.prodMk measurable_const)
  have i1 : Integrable (fun y => atRisk t y * coxDens Λ μ θ f y 1 z) Λ := by
    refine Integrable.of_bound ((measurable_atRisk.comp
      (measurable_const.prodMk measurable_id')).mul hm1).aestronglyMeasurable
      (Real.exp (θ * z) * ∫ v, f v z ∂μ) (Filter.Eventually.of_forall fun y => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp1 y), coxDens_one_eq]
    have h1 := abs_atRisk_le t y
    have h2 : Real.exp (-(Real.exp (θ * z) * cumLam Λ y)) ≤ 1 := by
      rw [Real.exp_le_one_iff, neg_nonpos]
      exact mul_nonneg (Real.exp_pos _).le (cumLam_nonneg Λ y)
    have h3 := censTail_le hf0 hfi y z
    have h4 := censTail_nonneg (μ := μ) hf0 y z
    have hE := (Real.exp_pos (θ * z)).le
    calc |atRisk t y| * (Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))
          * censTail μ f y z)
        ≤ 1 * (Real.exp (θ * z) * 1 * ∫ v, f v z ∂μ) :=
          mul_le_mul h1 (mul_le_mul (mul_le_mul_of_nonneg_left h2 hE) h3 h4 (by positivity))
            (by positivity) zero_le_one
      _ = Real.exp (θ * z) * ∫ v, f v z ∂μ := by ring
  have i0 : Integrable (fun y => atRisk t y * coxDens Λ μ θ f y 0 z) μ := by
    refine Integrable.mono' (hfi z) ((measurable_atRisk.comp
      (measurable_const.prodMk measurable_id')).mul hm0).aestronglyMeasurable
      (Filter.Eventually.of_forall fun y => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp0 y), coxDens_zero_eq]
    have h1 := abs_atRisk_le t y
    have h2 : Real.exp (-(Real.exp (θ * z) * cumLam Λ y)) ≤ 1 := by
      rw [Real.exp_le_one_iff, neg_nonpos]
      exact mul_nonneg (Real.exp_pos _).le (cumLam_nonneg Λ y)
    calc |atRisk t y| * (Real.exp (-(Real.exp (θ * z) * cumLam Λ y)) * f y z)
        ≤ 1 * (1 * f y z) := mul_le_mul h1 (mul_le_mul_of_nonneg_right h2 (hf0 y z))
          (mul_nonneg (Real.exp_pos _).le (hf0 y z)) zero_le_one
      _ = f y z := by ring
  have hnn1 : 0 ≤ᵐ[Λ] fun y => atRisk t y * coxDens Λ μ θ f y 1 z :=
    Filter.Eventually.of_forall fun y => mul_nonneg (atRisk_nonneg _ _) (hp1 y)
  have hnn0 : 0 ≤ᵐ[μ] fun y => atRisk t y * coxDens Λ μ θ f y 0 z :=
    Filter.Eventually.of_forall fun y => mul_nonneg (atRisk_nonneg _ _) (hp0 y)
  have e1 : ∫⁻ y, ENNReal.ofReal (atRisk t y) * ENNReal.ofReal (coxDens Λ μ θ f y 1 z) ∂Λ
      = ENNReal.ofReal (∫ y, atRisk t y * coxDens Λ μ θ f y 1 z ∂Λ) := by
    rw [ofReal_integral_eq_lintegral_ofReal i1 hnn1]
    exact lintegral_congr fun y => (ENNReal.ofReal_mul (atRisk_nonneg _ _)).symm
  have e0 : ∫⁻ y, ENNReal.ofReal (atRisk t y) * ENNReal.ofReal (coxDens Λ μ θ f y 0 z) ∂μ
      = ENNReal.ofReal (∫ y, atRisk t y * coxDens Λ μ θ f y 0 z ∂μ) := by
    rw [ofReal_integral_eq_lintegral_ofReal i0 hnn0]
    exact lintegral_congr fun y => (ENNReal.ofReal_mul (atRisk_nonneg _ _)).symm
  rw [e1, e0, ← ENNReal.ofReal_add (integral_nonneg_of_ae hnn1) (integral_nonneg_of_ae hnn0),
    atRisk_identity Λ hΛ θ hfm hfi z t]

/-- The density integrated against any at-risk transform `∫_{(−∞,y]} φ dρ` (Tonelli and the
at-risk identity). -/
theorem density_atRisk_lintegral (Λ ρ : Measure ℝ) [IsFiniteMeasure Λ] [IsFiniteMeasure μ]
    [SFinite ρ] (hΛ : ∀ t, Λ {t} = 0) (θ : ℝ) (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) (z : ℝ)
    {φ : ℝ → ℝ≥0∞} (hφ : Measurable φ) :
    ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 z)
        * ∫⁻ t, ENNReal.ofReal (atRisk t y) * φ t ∂ρ ∂Λ
      + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 z)
        * ∫⁻ t, ENNReal.ofReal (atRisk t y) * φ t ∂ρ ∂μ
      = ∫⁻ t, φ t * ENNReal.ofReal (Real.exp (-(Real.exp (θ * z) * cumLam Λ t))
          * censSurv μ f t z) ∂ρ := by
  have hR : Measurable (fun q : ℝ × ℝ => ENNReal.ofReal (atRisk q.1 q.2)) :=
    ENNReal.measurable_ofReal.comp measurable_atRisk
  have hm1 : Measurable (fun y => ENNReal.ofReal (coxDens Λ μ θ f y 1 z)) :=
    ENNReal.measurable_ofReal.comp
      ((measurable_coxDens_one Λ θ hfm (μ := μ)).comp (measurable_id.prodMk measurable_const))
  have hm0 : Measurable (fun y => ENNReal.ofReal (coxDens Λ μ θ f y 0 z)) :=
    ENNReal.measurable_ofReal.comp
      ((measurable_coxDens_zero Λ θ hfm (μ := μ)).comp (measurable_id.prodMk measurable_const))
  have swap : ∀ (ν : Measure ℝ) [SFinite ν] {p : ℝ → ℝ≥0∞}, Measurable p →
      ∫⁻ y, p y * ∫⁻ t, ENNReal.ofReal (atRisk t y) * φ t ∂ρ ∂ν
        = ∫⁻ t, φ t * ∫⁻ y, ENNReal.ofReal (atRisk t y) * p y ∂ν ∂ρ := by
    intro ν _ p hp
    have hF : Measurable (Function.uncurry fun (y t : ℝ) =>
        p y * (ENNReal.ofReal (atRisk t y) * φ t)) :=
      (hp.comp measurable_fst).mul ((hR.comp (measurable_snd.prodMk measurable_fst)).mul
        (hφ.comp measurable_snd))
    calc ∫⁻ y, p y * ∫⁻ t, ENNReal.ofReal (atRisk t y) * φ t ∂ρ ∂ν
        = ∫⁻ y, ∫⁻ t, p y * (ENNReal.ofReal (atRisk t y) * φ t) ∂ρ ∂ν := by
          refine lintegral_congr fun y => ?_
          have hmt : Measurable (fun t => ENNReal.ofReal (atRisk t y) * φ t) :=
            (ENNReal.measurable_ofReal.comp (measurable_atRisk.comp
              (measurable_id'.prodMk measurable_const))).mul hφ
          rw [lintegral_const_mul _ hmt]
      _ = ∫⁻ t, ∫⁻ y, p y * (ENNReal.ofReal (atRisk t y) * φ t) ∂ν ∂ρ :=
          lintegral_lintegral_swap hF.aemeasurable
      _ = ∫⁻ t, φ t * ∫⁻ y, ENNReal.ofReal (atRisk t y) * p y ∂ν ∂ρ := by
          refine lintegral_congr fun t => ?_
          have hmy : Measurable (fun y => ENNReal.ofReal (atRisk t y) * p y) :=
            (ENNReal.measurable_ofReal.comp (measurable_atRisk.comp
              (measurable_const.prodMk measurable_id'))).mul hp
          rw [← lintegral_const_mul _ hmy]
          exact lintegral_congr fun y => by ring
  have hA : Measurable (fun t => φ t
      * ∫⁻ y, ENNReal.ofReal (atRisk t y) * ENNReal.ofReal (coxDens Λ μ θ f y 1 z) ∂Λ) := by
    have hm : Measurable (Function.uncurry fun (t y : ℝ) =>
        ENNReal.ofReal (atRisk t y) * ENNReal.ofReal (coxDens Λ μ θ f y 1 z)) :=
      hR.mul (hm1.comp measurable_snd)
    exact hφ.mul hm.lintegral_prod_right
  rw [swap Λ hm1, swap μ hm0, ← lintegral_add_left hA]
  refine lintegral_congr fun t => ?_
  rw [← mul_add, atRisk_identity_lintegral Λ hΛ θ hfm hf0 hfi z t]

end VdVCalculus

/-- **van der Vaart's model** (the hypotheses of the reference, literally): the law of
`X = (Y, Δ, Z)` has van der Vaart's density `coxDens` (event part w.r.t. the baseline hazard
measure `Λ`, censoring part w.r.t. the common finite dominating measure `μ` of `F_{C|Z}`, which
may carry the atom at `τ`; `Z` w.r.t. its own law), `Δ ∈ {0, 1}` and `|Z| ≤ K` ALMOST SURELY
(`D_bin`, `Z_bdd`: no null-set normalisation), `Λ` finite (it is identified with its restriction
to `[0, τ]`) and atomless (`T` given `Z` has a continuous density), `f_{C|Z}` a conditional
probability density, and the efficient information is nonzero. -/
structure VdVModel {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (Y D Z : Ω → ℝ) (θ K : ℝ)
    (Λ μ : Measure ℝ) (f : ℝ → ℝ → ℝ) : Prop where
  Y_meas : Measurable Y
  D_meas : Measurable D
  Z_meas : Measurable Z
  D_bin : ∀ᵐ ω ∂P, D ω = 0 ∨ D ω = 1
  Z_bdd : ∀ᵐ ω ∂P, |Z ω| ≤ K
  Λ_finite : IsFiniteMeasure Λ
  Λ_noAtoms : ∀ t, Λ {t} = 0
  μ_finite : IsFiniteMeasure μ
  f_meas : Measurable (Function.uncurry f)
  f_nonneg : ∀ v z, 0 ≤ f v z
  f_int : ∀ z, Integrable (fun v => f v z) μ
  f_prob : ∀ z, ∫ v, f v z ∂μ = 1
  density : ∀ g : ℝ → ℝ → ℝ → ℝ≥0∞, Measurable (fun p : ℝ × ℝ × ℝ => g p.1 p.2.1 p.2.2) →
    ∫⁻ ω, g (Y ω) (D ω) (Z ω) ∂P
      = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω)) * g y 1 (Z ω) ∂Λ
          + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω)) * g y 0 (Z ω) ∂μ) ∂P
  info_ne : effInfo P Λ θ Y Z ≠ 0

section VdVCore

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K : ℝ}
  {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

namespace VdVModel
/-- **(C2) DERIVED from the density**: the crude censoring hazard is `dF_{C|Z}/P(C ≥ · | Z)`. -/
theorem compensatorC (hV : VdVModel P Y D Z θ K Λ μ f) (c : ℝ → ℝ → ℝ≥0∞)
    (hc : Measurable (Function.uncurry c)) :
    ∫⁻ ω, ENNReal.ofReal (1 - D ω) * c (Y ω) (Z ω) ∂P
      = ∫⁻ ω, ∫⁻ v, ENNReal.ofReal (atRisk v (Y ω) * censHaz μ f v (Z ω)) * c v (Z ω) ∂μ ∂P := by
  haveI := hV.Λ_finite
  haveI := hV.μ_finite
  have hγm := measurable_censHaz (μ := μ) hV.f_meas
  have hg1 : Measurable (fun p : ℝ × ℝ × ℝ => ENNReal.ofReal (1 - p.2.1) * c p.1 p.2.2) :=
    (ENNReal.measurable_ofReal.comp (measurable_const.sub (measurable_fst.comp measurable_snd))).mul
      (hc.comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd)))
  have hGm : Measurable (fun p : ℝ × ℝ => ∫⁻ v, ENNReal.ofReal (atRisk v p.1 * censHaz μ f v p.2)
      * c v p.2 ∂μ) := by
    have hm : Measurable (fun q : (ℝ × ℝ) × ℝ =>
        ENNReal.ofReal (atRisk q.2 q.1.1 * censHaz μ f q.2 q.1.2) * c q.2 q.1.2) :=
      (ENNReal.measurable_ofReal.comp ((measurable_atRisk.comp
        (measurable_snd.prodMk (measurable_fst.comp measurable_fst))).mul
        (hγm.comp (measurable_snd.prodMk (measurable_snd.comp measurable_fst))))).mul
        (hc.comp (measurable_snd.prodMk (measurable_snd.comp measurable_fst)))
    exact hm.lintegral_prod_right'
  have e1 : ∫⁻ ω, ENNReal.ofReal (1 - D ω) * c (Y ω) (Z ω) ∂P
      = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω))
          * (ENNReal.ofReal (1 - 1) * c y (Z ω)) ∂Λ
        + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω))
          * (ENNReal.ofReal (1 - 0) * c y (Z ω)) ∂μ) ∂P :=
    hV.density (fun y d z => ENNReal.ofReal (1 - d) * c y z) hg1
  have e2 : ∫⁻ ω, ∫⁻ v, ENNReal.ofReal (atRisk v (Y ω) * censHaz μ f v (Z ω)) * c v (Z ω) ∂μ ∂P
      = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω))
          * ∫⁻ v, ENNReal.ofReal (atRisk v y * censHaz μ f v (Z ω)) * c v (Z ω) ∂μ ∂Λ
        + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω))
          * ∫⁻ v, ENNReal.ofReal (atRisk v y * censHaz μ f v (Z ω)) * c v (Z ω) ∂μ ∂μ) ∂P :=
    hV.density (fun y _ z => ∫⁻ v, ENNReal.ofReal (atRisk v y * censHaz μ f v z) * c v z ∂μ)
      (hGm.comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd)))
  rw [e1, e2]
  refine lintegral_congr fun ω => ?_
  set z := Z ω
  have hφ : Measurable (fun v => ENNReal.ofReal (censHaz μ f v z) * c v z) :=
    (ENNReal.measurable_ofReal.comp (measurable_censHaz_left hV.f_meas z)).mul
      (hc.comp (measurable_id.prodMk measurable_const))
  have hrw : ∀ y, ∫⁻ v, ENNReal.ofReal (atRisk v y * censHaz μ f v z) * c v z ∂μ
      = ∫⁻ v, ENNReal.ofReal (atRisk v y) * (ENNReal.ofReal (censHaz μ f v z) * c v z) ∂μ := by
    intro y
    refine lintegral_congr fun v => ?_
    rw [ENNReal.ofReal_mul (atRisk_nonneg _ _), mul_assoc]
  simp only [hrw]
  rw [density_atRisk_lintegral Λ μ hV.Λ_noAtoms θ hV.f_meas hV.f_nonneg hV.f_int z hφ]
  simp only [sub_self, ENNReal.ofReal_zero, zero_mul, mul_zero, lintegral_zero, zero_add,
    sub_zero, ENNReal.ofReal_one, one_mul]
  refine lintegral_congr_ae ?_
  filter_upwards [censHaz_mul_censSurv_ae hV.f_meas hV.f_nonneg hV.f_int z] with v hv
  rw [coxDens_zero_eq, mul_comm (Real.exp _) (f v z)]
  rw [show ENNReal.ofReal (censHaz μ f v z) * c v z
      * ENNReal.ofReal (Real.exp (-(Real.exp (θ * z) * cumLam Λ v)) * censSurv μ f v z)
      = c v z * (ENNReal.ofReal (censHaz μ f v z)
        * ENNReal.ofReal (Real.exp (-(Real.exp (θ * z) * cumLam Λ v)) * censSurv μ f v z)) by ring,
    ← ENNReal.ofReal_mul (censHaz_nonneg hV.f_nonneg v z)]
  rw [show censHaz μ f v z * (Real.exp (-(Real.exp (θ * z) * cumLam Λ v)) * censSurv μ f v z)
      = censHaz μ f v z * censSurv μ f v z * Real.exp (-(Real.exp (θ * z) * cumLam Λ v)) by ring,
    hv, mul_comm]

/-- (C1) for bounded NONNEGATIVE directions, in Tonelli form, DERIVED from the density. -/
theorem compensator_lintegral (hV : VdVModel P Y D Z θ K Λ μ f) {k : ℝ → ℝ → ℝ}
    (hk : MartDir K k) (hk0 : ∀ t z, 0 ≤ k t z) :
    ∫⁻ ω, ENNReal.ofReal (D ω * k (Y ω) (Z ω)) ∂P
      = ∫⁻ ω, ENNReal.ofReal (Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω)) ∂P := by
  haveI := hV.Λ_finite
  haveI := hV.μ_finite
  obtain ⟨hkm, Ck, hCk⟩ := hk
  have hg1 : Measurable (fun p : ℝ × ℝ × ℝ => ENNReal.ofReal (p.2.1 * k p.1 p.2.2)) :=
    ENNReal.measurable_ofReal.comp ((measurable_fst.comp measurable_snd).mul
      (hkm.comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd))))
  have hKm : Measurable (fun p : ℝ × ℝ => Real.exp (θ * p.2) * cum Λ (fun t => k t p.2) p.1) :=
    (measurable_const.mul measurable_snd).exp.mul (measurable_cum Λ hkm)
  have e1 : ∫⁻ ω, ENNReal.ofReal (D ω * k (Y ω) (Z ω)) ∂P
      = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω))
          * ENNReal.ofReal (1 * k y (Z ω)) ∂Λ
        + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω))
          * ENNReal.ofReal (0 * k y (Z ω)) ∂μ) ∂P :=
    hV.density (fun y d z => ENNReal.ofReal (d * k y z)) hg1
  have e2 : ∫⁻ ω, ENNReal.ofReal (Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω)) ∂P
      = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω))
          * ENNReal.ofReal (Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) y) ∂Λ
        + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω))
          * ENNReal.ofReal (Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) y) ∂μ) ∂P :=
    hV.density (fun y _ z => ENNReal.ofReal (Real.exp (θ * z) * cum Λ (fun t => k t z) y))
      ((ENNReal.measurable_ofReal.comp hKm).comp
        (measurable_fst.prodMk (measurable_snd.comp measurable_snd)))
  rw [e1, e2]
  refine lintegral_congr_ae ?_
  filter_upwards [hV.Z_bdd] with ω hz
  set z := Z ω
  have hkz : IsBM (fun t => k t z) :=
    ⟨hkm.comp (measurable_id.prodMk measurable_const), Ck, fun t => hCk t z hz⟩
  have hφ : Measurable (fun t => ENNReal.ofReal (Real.exp (θ * z)) * ENNReal.ofReal (k t z)) :=
    measurable_const.mul (ENNReal.measurable_ofReal.comp hkz.1)
  have hrw : ∀ y, ENNReal.ofReal (Real.exp (θ * z) * cum Λ (fun t => k t z) y)
      = ∫⁻ t, ENNReal.ofReal (atRisk t y)
          * (ENNReal.ofReal (Real.exp (θ * z)) * ENNReal.ofReal (k t z)) ∂Λ := by
    intro y
    have hmt : Measurable (fun t => ENNReal.ofReal (atRisk t y * k t z)) :=
      ENNReal.measurable_ofReal.comp ((measurable_atRisk.comp
        (measurable_id'.prodMk measurable_const)).mul hkz.1)
    have hint : Integrable (fun t => atRisk t y * k t z) Λ := integrable_atRisk_mul Λ hkz y
    rw [ENNReal.ofReal_mul (Real.exp_pos _).le, cum, ofReal_integral_eq_lintegral_ofReal
      hint (Filter.Eventually.of_forall fun t =>
        mul_nonneg (atRisk_nonneg _ _) (hk0 t z)), ← lintegral_const_mul _ hmt]
    refine lintegral_congr fun t => ?_
    rw [ENNReal.ofReal_mul (atRisk_nonneg _ _)]; ring
  simp only [hrw]
  rw [density_atRisk_lintegral Λ Λ hV.Λ_noAtoms θ hV.f_meas hV.f_nonneg hV.f_int z hφ]
  simp only [zero_mul, ENNReal.ofReal_zero, mul_zero, lintegral_zero, add_zero, one_mul]
  refine lintegral_congr_ae ?_
  filter_upwards [censTail_ae_eq_censSurv Λ hV.Λ_noAtoms hV.f_meas hV.f_nonneg hV.f_int z]
    with y hy
  rw [coxDens_one_eq, hy, ← ENNReal.ofReal_mul (Real.exp_pos _).le,
    ← ENNReal.ofReal_mul (mul_nonneg (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)
      (censSurv_nonneg hV.f_nonneg y z)),
    ← ENNReal.ofReal_mul (mul_nonneg (Real.exp_pos _).le (hk0 y z))]
  congr 1; ring

/-- `CensoringLaw` is a CONSEQUENCE of van der Vaart's model. -/
theorem toCensoringLaw (hV : VdVModel P Y D Z θ K Λ μ f) : CensoringLaw P Y D Z μ f where
  μ_finite := hV.μ_finite
  f_meas := hV.f_meas
  f_nonneg := hV.f_nonneg
  f_int := hV.f_int
  f_prob := hV.f_prob
  compensatorC := hV.compensatorC

/-- The density is positive at the observation, almost surely. -/
theorem ae_coxDens_pos (hV : VdVModel P Y D Z θ K Λ μ f) :
    ∀ᵐ ω ∂P, 0 < coxDens Λ μ θ f (Y ω) (D ω) (Z ω) := by
  haveI := hV.Λ_finite
  haveI := hV.μ_finite
  have hm := measurable_coxDens Λ θ hV.f_meas (μ := μ)
  have hS : MeasurableSet {p : ℝ × ℝ × ℝ | coxDens Λ μ θ f p.1 p.2.1 p.2.2 ≤ 0} :=
    measurableSet_le hm measurable_const
  have hgm : Measurable (fun p : ℝ × ℝ × ℝ =>
      {p : ℝ × ℝ × ℝ | coxDens Λ μ θ f p.1 p.2.1 p.2.2 ≤ 0}.indicator (fun _ => (1 : ℝ≥0∞)) p) :=
    measurable_const.indicator hS
  have e := hV.density (fun y d z =>
    {p : ℝ × ℝ × ℝ | coxDens Λ μ θ f p.1 p.2.1 p.2.2 ≤ 0}.indicator (fun _ => (1 : ℝ≥0∞))
      (y, d, z)) hgm
  have hpt : ∀ (y d z : ℝ), ENNReal.ofReal (coxDens Λ μ θ f y d z)
      * {p : ℝ × ℝ × ℝ | coxDens Λ μ θ f p.1 p.2.1 p.2.2 ≤ 0}.indicator (fun _ => (1 : ℝ≥0∞))
        (y, d, z) = 0 := by
    intro y d z
    by_cases h : coxDens Λ μ θ f y d z ≤ 0
    · rw [ENNReal.ofReal_of_nonpos h, zero_mul]
    · rw [Set.indicator_of_notMem (show (y, d, z) ∉
        {p : ℝ × ℝ × ℝ | coxDens Λ μ θ f p.1 p.2.1 p.2.2 ≤ 0} from h), mul_zero]
  simp only [hpt, lintegral_zero, add_zero] at e
  have hae := (lintegral_eq_zero_iff (hgm.comp
    (hV.Y_meas.prodMk (hV.D_meas.prodMk hV.Z_meas)))).mp e
  filter_upwards [hae] with ω hω
  by_contra hneg
  have h1 : {p : ℝ × ℝ × ℝ | coxDens Λ μ θ f p.1 p.2.1 p.2.2 ≤ 0}.indicator (fun _ => (1 : ℝ≥0∞))
      (Y ω, D ω, Z ω) = 0 := hω
  rw [Set.indicator_of_mem (show (Y ω, D ω, Z ω) ∈
    {p : ℝ × ℝ × ℝ | coxDens Λ μ θ f p.1 p.2.1 p.2.2 ≤ 0} from not_lt.mp hneg)] at h1
  exact one_ne_zero h1

end VdVModel

end VdVCore

/-- **The pointwise-normalised form of `VdVModel`** (AUXILIARY, not the hypothesis of any
headline): the same hypotheses with `Δ ∈ {0, 1}` and `|Z| ≤ K` at EVERY `ω`. A law satisfying `VdVModel`
(almost-sure bounds) is reduced to it, inside the proofs, by the `P`-a.e.-equal modification of
`(Δ, Z)` (`VdVModel.toPW`). -/
structure VdVModelPW {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (Y D Z : Ω → ℝ) (θ K : ℝ)
    (Λ μ : Measure ℝ) (f : ℝ → ℝ → ℝ) : Prop where
  Y_meas : Measurable Y
  D_meas : Measurable D
  Z_meas : Measurable Z
  D_bin : ∀ ω, D ω = 0 ∨ D ω = 1
  Z_bdd : ∀ ω, |Z ω| ≤ K
  Λ_finite : IsFiniteMeasure Λ
  Λ_noAtoms : ∀ t, Λ {t} = 0
  μ_finite : IsFiniteMeasure μ
  f_meas : Measurable (Function.uncurry f)
  f_nonneg : ∀ v z, 0 ≤ f v z
  f_int : ∀ z, Integrable (fun v => f v z) μ
  f_prob : ∀ z, ∫ v, f v z ∂μ = 1
  density : ∀ g : ℝ → ℝ → ℝ → ℝ≥0∞, Measurable (fun p : ℝ × ℝ × ℝ => g p.1 p.2.1 p.2.2) →
    ∫⁻ ω, g (Y ω) (D ω) (Z ω) ∂P
      = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω)) * g y 1 (Z ω) ∂Λ
          + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω)) * g y 0 (Z ω) ∂μ) ∂P
  info_ne : effInfo P Λ θ Y Z ≠ 0

section VdV

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K : ℝ}
  {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

namespace VdVModelPW

/-- Pointwise bounds are in particular almost-sure bounds. -/
theorem toAS (hV : VdVModelPW P Y D Z θ K Λ μ f) : VdVModel P Y D Z θ K Λ μ f where
  Y_meas := hV.Y_meas
  D_meas := hV.D_meas
  Z_meas := hV.Z_meas
  D_bin := Filter.Eventually.of_forall hV.D_bin
  Z_bdd := Filter.Eventually.of_forall hV.Z_bdd
  Λ_finite := hV.Λ_finite
  Λ_noAtoms := hV.Λ_noAtoms
  μ_finite := hV.μ_finite
  f_meas := hV.f_meas
  f_nonneg := hV.f_nonneg
  f_int := hV.f_int
  f_prob := hV.f_prob
  density := hV.density
  info_ne := hV.info_ne

/-- (C2) for the pointwise-normalised form (`VdVModel.compensatorC`). -/
theorem compensatorC (hV : VdVModelPW P Y D Z θ K Λ μ f) (c : ℝ → ℝ → ℝ≥0∞)
    (hc : Measurable (Function.uncurry c)) :
    ∫⁻ ω, ENNReal.ofReal (1 - D ω) * c (Y ω) (Z ω) ∂P
      = ∫⁻ ω, ∫⁻ v, ENNReal.ofReal (atRisk v (Y ω) * censHaz μ f v (Z ω)) * c v (Z ω) ∂μ ∂P :=
  hV.toAS.compensatorC c hc

/-- (C1), Tonelli form, for the pointwise-normalised form (`VdVModel.compensator_lintegral`). -/
theorem compensator_lintegral (hV : VdVModelPW P Y D Z θ K Λ μ f) {k : ℝ → ℝ → ℝ}
    (hk : MartDir K k) (hk0 : ∀ t z, 0 ≤ k t z) :
    ∫⁻ ω, ENNReal.ofReal (D ω * k (Y ω) (Z ω)) ∂P
      = ∫⁻ ω, ENNReal.ofReal (Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω)) ∂P :=
  hV.toAS.compensator_lintegral hk hk0

/-- **(C1) DERIVED from the density**: for every bounded measurable `k`,
`E[Δ k(Y, Z)] = E[e^{θZ} ∫_{(−∞,Y]} k(t, Z) dΛ(t)]`. -/
theorem compensator (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (k : ℝ → ℝ → ℝ) (hk : MartDir K k) :
    ∫ ω, D ω * k (Y ω) (Z ω) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω) ∂P := by
  haveI := hV.Λ_finite
  have hk' := hk
  obtain ⟨hkm, Ck, hCk⟩ := hk'
  have hDm : IsBM D := ⟨hV.D_meas, 1, fun ω => by
    rcases hV.D_bin ω with e | e <;> rw [e] <;> norm_num⟩
  have hE : IsBM (fun ω => Real.exp (θ * Z ω)) :=
    ⟨(measurable_const.mul hV.Z_meas).exp, Real.exp (|θ| * K), fun ω => by
      rw [abs_of_pos (Real.exp_pos _)]; exact exp_le_of_abs_le θ (hV.Z_bdd ω)⟩
  have hdirBM : ∀ {j : ℝ → ℝ → ℝ}, MartDir K j → IsBM (fun ω => j (Y ω) (Z ω)) := by
    intro j hj
    obtain ⟨hjm, Cj, hCj⟩ := hj
    exact ⟨hjm.comp (hV.Y_meas.prodMk hV.Z_meas), Cj, fun ω => hCj _ _ (hV.Z_bdd ω)⟩
  have hcumBM : ∀ {j : ℝ → ℝ → ℝ}, MartDir K j →
      IsBM (fun ω => cum Λ (fun t => j t (Z ω)) (Y ω)) := by
    intro j hj
    obtain ⟨hjm, Cj, hCj⟩ := hj
    exact ⟨(measurable_cum Λ hjm).comp (hV.Y_meas.prodMk hV.Z_meas), Cj * Λ.real Set.univ,
      fun ω => abs_cum_le Λ (fun s => hCj s _ (hV.Z_bdd ω)) (Y ω)⟩
  have nonneg_case : ∀ {j : ℝ → ℝ → ℝ}, MartDir K j → (∀ t z, 0 ≤ j t z) →
      ∫ ω, D ω * j (Y ω) (Z ω) ∂P
        = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => j t (Z ω)) (Y ω) ∂P := by
    intro j hj hj0
    have hL : IsBM (fun ω => D ω * j (Y ω) (Z ω)) := hDm.mul (hdirBM hj)
    have hR : IsBM (fun ω => Real.exp (θ * Z ω) * cum Λ (fun t => j t (Z ω)) (Y ω)) :=
      hE.mul (hcumBM hj)
    have hLnn : ∀ ω, 0 ≤ D ω * j (Y ω) (Z ω) := fun ω =>
      mul_nonneg (by rcases hV.D_bin ω with e | e <;> simp [e]) (hj0 _ _)
    have hRnn : ∀ ω, 0 ≤ Real.exp (θ * Z ω) * cum Λ (fun t => j t (Z ω)) (Y ω) := fun ω =>
      mul_nonneg (Real.exp_pos _).le (integral_nonneg fun t =>
        mul_nonneg (atRisk_nonneg _ _) (hj0 _ _))
    rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall hLnn)
        hL.1.aestronglyMeasurable,
      integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall hRnn)
        hR.1.aestronglyMeasurable, hV.compensator_lintegral hj hj0]
  have hp : MartDir K (fun t z => max (k t z) 0) :=
    ⟨hkm.max measurable_const, Ck, fun t z hz => by
      rw [abs_of_nonneg (le_max_right _ _)]
      exact max_le ((le_abs_self _).trans (hCk t z hz)) ((abs_nonneg _).trans (hCk t z hz))⟩
  have hn : MartDir K (fun t z => max (-k t z) 0) :=
    ⟨hkm.neg.max measurable_const, Ck, fun t z hz => by
      rw [abs_of_nonneg (le_max_right _ _)]
      exact max_le ((neg_le_abs _).trans (hCk t z hz)) ((abs_nonneg _).trans (hCk t z hz))⟩
  have e1 : ∫ ω, D ω * max (k (Y ω) (Z ω)) 0 ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => max (k t (Z ω)) 0) (Y ω) ∂P :=
    nonneg_case hp (fun _ _ => le_max_right _ _)
  have e2 : ∫ ω, D ω * max (-k (Y ω) (Z ω)) 0 ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => max (-k t (Z ω)) 0) (Y ω) ∂P :=
    nonneg_case hn (fun _ _ => le_max_right _ _)
  have hL : ∫ ω, D ω * k (Y ω) (Z ω) ∂P
      = ∫ ω, D ω * max (k (Y ω) (Z ω)) 0 ∂P - ∫ ω, D ω * max (-k (Y ω) (Z ω)) 0 ∂P := by
    rw [← integral_sub (hDm.mul (hdirBM hp)).integrable (hDm.mul (hdirBM hn)).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show D ω * k (Y ω) (Z ω) = D ω * max (k (Y ω) (Z ω)) 0 - D ω * max (-k (Y ω) (Z ω)) 0
    linear_combination (-D ω) * max_zero_sub_max_neg_zero_eq_self (k (Y ω) (Z ω))
  have hR : ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => max (k t (Z ω)) 0) (Y ω) ∂P
        - ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => max (-k t (Z ω)) 0) (Y ω) ∂P := by
    rw [← integral_sub (hE.mul (hcumBM hp)).integrable (hE.mul (hcumBM hn)).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    have hkp : IsBM (fun t => max (k t (Z ω)) 0) := ⟨(hkm.comp (measurable_id.prodMk
      measurable_const)).max measurable_const, Ck, fun t => by
        rw [abs_of_nonneg (le_max_right _ _)]
        exact max_le ((le_abs_self _).trans (hCk t _ (hV.Z_bdd ω)))
          ((abs_nonneg _).trans (hCk t _ (hV.Z_bdd ω)))⟩
    have hkn : IsBM (fun t => max (-k t (Z ω)) 0) := ⟨(hkm.comp (measurable_id.prodMk
      measurable_const)).neg.max measurable_const, Ck, fun t => by
        rw [abs_of_nonneg (le_max_right _ _)]
        exact max_le ((neg_le_abs _).trans (hCk t _ (hV.Z_bdd ω)))
          ((abs_nonneg _).trans (hCk t _ (hV.Z_bdd ω)))⟩
    show Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω)
      = Real.exp (θ * Z ω) * cum Λ (fun t => max (k t (Z ω)) 0) (Y ω)
        - Real.exp (θ * Z ω) * cum Λ (fun t => max (-k t (Z ω)) 0) (Y ω)
    rw [← mul_sub, ← cum_sub Λ hkp hkn]
    congr 2
    funext t
    exact (max_zero_sub_max_neg_zero_eq_self (k t (Z ω))).symm
  rw [hL, hR, e1, e2]

/-- `CoxScoreLawPW` is a CONSEQUENCE of van der Vaart's model. -/
theorem toCoxScoreLaw (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    CoxScoreLawPW P Y D Z θ K Λ where
  Y_meas := hV.Y_meas
  D_meas := hV.D_meas
  Z_meas := hV.Z_meas
  D_bin := hV.D_bin
  Z_bdd := hV.Z_bdd
  Λ_finite := hV.Λ_finite
  Λ_noAtoms := hV.Λ_noAtoms
  compensator := hV.compensator
  info_ne := hV.info_ne

/-- `CensoringLaw` for the pointwise-normalised form (`VdVModel.toCensoringLaw`). -/
theorem toCensoringLaw (hV : VdVModelPW P Y D Z θ K Λ μ f) : CensoringLaw P Y D Z μ f :=
  hV.toAS.toCensoringLaw

/-- The density is positive at the observation, almost surely (`VdVModel.ae_coxDens_pos`). -/
theorem ae_coxDens_pos (hV : VdVModelPW P Y D Z θ K Λ μ f) :
    ∀ᵐ ω ∂P, 0 < coxDens Λ μ θ f (Y ω) (D ω) (Z ω) :=
  hV.toAS.ae_coxDens_pos

/-- The full tangent span of van der Vaart's model at `P`. -/
def tangent (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    Submodule ℝ ↥(L2ZeroMean P) :=
  hV.toCoxScoreLaw.tangentRef hV.toCensoringLaw

end VdVModelPW

/-- **A one-parameter submodel of van der Vaart's model through the true parameter**: for
`|t| < ε` the parameter `(θ_t, Λ_t = λ_t · Λ, f_{C|Z,t}, p_{Z,t} · P_Z)` is a valid parameter of the
model (`λ_t` bounded measurable `≥ 0`; `f_{C|Z,t}` a conditional probability density w.r.t. `μ`;
`p_{Z,t} ≥ 0` measurable with `E[p_{Z,t}(Z)] = 1`), and at `t = 0` it is the true parameter. -/
structure VdVPath {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (Z : Ω → ℝ) (θ : ℝ)
    (μ : Measure ℝ) (f : ℝ → ℝ → ℝ) where
  θt : ℝ → ℝ
  lamt : ℝ → ℝ → ℝ
  ft : ℝ → ℝ → ℝ → ℝ
  pZt : ℝ → ℝ → ℝ
  ε : ℝ
  ε_pos : 0 < ε
  θ_zero : θt 0 = θ
  lam_zero : lamt 0 = fun _ => 1
  f_zero : ft 0 = f
  pZ_zero : pZt 0 = fun _ => 1
  lam_valid : ∀ t, |t| < ε → IsBM (lamt t) ∧ ∀ s, 0 ≤ lamt t s
  f_valid : ∀ t, |t| < ε → Measurable (Function.uncurry (ft t)) ∧ (∀ v z, 0 ≤ ft t v z) ∧
    (∀ z, Integrable (fun v => ft t v z) μ) ∧ ∀ z, ∫ v, ft t v z ∂μ = 1
  pZ_valid : ∀ t, |t| < ε → Measurable (pZt t) ∧ (∀ z, 0 ≤ pZt t z) ∧ ∫ ω, pZt t (Z ω) ∂P = 1

/-- van der Vaart's density along the submodel (event times dominated by `Λ`, so
`Λ_t(y) = ∫_{(−∞,y]} λ_t dΛ`). -/
def VdVPath.dens (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) (t : ℝ) : ℝ → ℝ → ℝ → ℝ :=
  vdvDens (p.θt t) (p.lamt t) (fun y => cum Λ (p.lamt t) y) (censTail μ (p.ft t)) (p.ft t)
    (p.pZt t)

/-- `x` is (`P`-a.s.) the score at `t = 0` of a submodel of van der Vaart's model through `P`:
the derivative of the log-density along the submodel, at the observation. -/
def IsModelScore (P : Measure Ω) [IsProbabilityMeasure P] (Y D Z : Ω → ℝ) (θ : ℝ)
    (Λ μ : Measure ℝ) (f : ℝ → ℝ → ℝ) (x : ↥(L2ZeroMean P)) : Prop :=
  ∃ (p : VdVPath P Z θ μ f) (s : CandidateIF P), x = s.toL2ZeroMean ∧
    ∀ᵐ ω ∂P, HasDerivAt (fun t => Real.log (p.dens Λ t (Y ω) (D ω) (Z ω))) (s.raw ω) 0

namespace VdVModelPW

theorem one_pZ_valid (Z : Ω → ℝ) [IsProbabilityMeasure P] :
    Measurable (fun _ : ℝ => (1 : ℝ)) ∧ (∀ z, 0 ≤ (fun _ : ℝ => (1 : ℝ)) z) ∧
      ∫ ω, (fun _ : ℝ => (1 : ℝ)) (Z ω) ∂P = 1 :=
  ⟨measurable_const, fun _ => zero_le_one, by simp⟩

theorem f_valid' (hV : VdVModelPW P Y D Z θ K Λ μ f) :
    Measurable (Function.uncurry f) ∧ (∀ v z, 0 ≤ f v z) ∧
      (∀ z, Integrable (fun v => f v z) μ) ∧ ∀ z, ∫ v, f v z ∂μ = 1 :=
  ⟨hV.f_meas, hV.f_nonneg, hV.f_int, hV.f_prob⟩

/-- **The θ-score is a model score** (the θ-shift). -/
theorem thetaGen_isModelScore (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    IsModelScore P Y D Z θ Λ μ f hV.toCoxScoreLaw.thetaGen := by
  refine ⟨⟨fun t => θ + t, fun _ _ => 1, fun _ => f, fun _ _ => 1, 1, one_pos,
    add_zero θ, rfl, rfl, rfl, fun _ _ => ⟨IsBM.const 1, fun _ => zero_le_one⟩,
    fun _ _ => hV.f_valid', fun _ _ => one_pZ_valid Z⟩,
    hV.toCoxScoreLaw.martC (fun _ z => z) (mart_id K), rfl, ?_⟩
  filter_upwards [hV.ae_coxDens_pos] with ω hω
  exact score_theta Λ μ θ f (hV.D_bin ω) hω

/-- **Every baseline-hazard score `B a` is a model score** (the path `dΛ_t = (1 + t a) dΛ`). -/
theorem scoreOp_isModelScore (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {a : ℝ → ℝ} (ha : TimeDir a) :
    IsModelScore P Y D Z θ Λ μ f
      (hV.toCoxScoreLaw.martC (fun s _ => a s) ha.mart).toL2ZeroMean := by
  haveI := hV.Λ_finite
  have ha' := ha
  obtain ⟨ham, Ca, hCa⟩ := ha'
  have hCa0 : 0 ≤ Ca := (abs_nonneg _).trans (hCa 0)
  have hpos : 0 < Ca + 1 := by linarith
  have hlam : ∀ t, |t| < 1 / (Ca + 1) →
      IsBM (fun s => 1 + t * a s) ∧ ∀ s, 0 ≤ 1 + t * a s := by
    intro t ht
    have hta : ∀ s, |t * a s| ≤ Ca / (Ca + 1) := fun s => by
      rw [abs_mul]
      calc |t| * |a s| ≤ (1 / (Ca + 1)) * Ca :=
            mul_le_mul ht.le (hCa s) (abs_nonneg _) (by positivity)
        _ = Ca / (Ca + 1) := by ring
    have hlt : Ca / (Ca + 1) < 1 := by rw [div_lt_one hpos]; linarith
    refine ⟨⟨measurable_const.add (measurable_const.mul ham), 1 + Ca / (Ca + 1), fun s => ?_⟩,
      fun s => ?_⟩
    · exact (abs_add_le _ _).trans (by rw [abs_one]; linarith [hta s])
    · have := neg_abs_le (t * a s); linarith [hta s]
  refine ⟨⟨fun _ => θ, fun t s => 1 + t * a s, fun _ => f, fun _ _ => 1, 1 / (Ca + 1),
    by positivity, rfl, by funext s; simp, rfl, rfl, hlam,
    fun _ _ => hV.f_valid', fun _ _ => one_pZ_valid Z⟩,
    hV.toCoxScoreLaw.martC (fun s _ => a s) ha.mart, rfl, ?_⟩
  filter_upwards [hV.ae_coxDens_pos] with ω hω
  exact score_baseline Λ μ θ f (a := a) ⟨ham, Ca, hCa⟩ (hV.D_bin ω) hω

/-- **Every covariate score `b(Z) − E b(Z)` is a model score** (the path
`p_{Z,t} = 1 + t (b − E b)` w.r.t. the law of `Z`). -/
theorem covC_isModelScore (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {b : ℝ → ℝ} (hb : TimeDir b) :
    IsModelScore P Y D Z θ Λ μ f (hV.toCoxScoreLaw.covC b hb).toL2ZeroMean := by
  have hb' := hb
  obtain ⟨hbm, Cb, hCb⟩ := hb'
  have hCb0 : 0 ≤ Cb := (abs_nonneg _).trans (hCb 0)
  set Eb := ∫ ω, b (Z ω) ∂P with hEb
  have hbZ : IsBM (fun ω => b (Z ω)) := hb.isBM.comp hV.Z_meas
  have hEbb : |Eb| ≤ Cb := by
    rw [hEb]; exact CoxScoreLawPW.abs_integral_le_of_abs_le fun ω => hCb (Z ω)
  have hpos : 0 < 2 * Cb + 1 := by linarith
  have hpZ : ∀ t, |t| < 1 / (2 * Cb + 1) → Measurable (fun z => 1 + t * (b z - Eb)) ∧
      (∀ z, 0 ≤ 1 + t * (b z - Eb)) ∧ ∫ ω, (fun z => 1 + t * (b z - Eb)) (Z ω) ∂P = 1 := by
    intro t ht
    refine ⟨measurable_const.add (measurable_const.mul (hbm.sub measurable_const)),
      fun z => ?_, ?_⟩
    · have h1 : |t * (b z - Eb)| ≤ 2 * Cb / (2 * Cb + 1) := by
        rw [abs_mul]
        calc |t| * |b z - Eb| ≤ (1 / (2 * Cb + 1)) * (2 * Cb) :=
              mul_le_mul ht.le ((abs_sub _ _).trans (by linarith [hCb z]))
                (abs_nonneg _) (by positivity)
          _ = 2 * Cb / (2 * Cb + 1) := by ring
      have h2 : 2 * Cb / (2 * Cb + 1) < 1 := by rw [div_lt_one hpos]; linarith
      have := neg_abs_le (t * (b z - Eb)); linarith
    · show ∫ ω, (1 + t * (b (Z ω) - Eb)) ∂P = 1
      have i1 : Integrable (fun _ : Ω => (1 : ℝ)) P := integrable_const _
      have i2 : Integrable (fun ω => t * (b (Z ω) - Eb)) P :=
        (hbZ.integrable.sub (integrable_const Eb)).const_mul t
      have i3 : Integrable (fun _ : Ω => Eb) P := integrable_const _
      rw [integral_add i1 i2, integral_const_mul, integral_sub hbZ.integrable i3]
      simp [hEb]
  refine ⟨⟨fun _ => θ, fun _ _ => 1, fun _ => f, fun t z => 1 + t * (b z - Eb),
    1 / (2 * Cb + 1), by positivity, rfl, rfl, rfl, by funext z; simp,
    fun _ _ => ⟨IsBM.const 1, fun _ => zero_le_one⟩, fun _ _ => hV.f_valid', hpZ⟩,
    hV.toCoxScoreLaw.covC b hb, rfl, ?_⟩
  filter_upwards [hV.ae_coxDens_pos] with ω hω
  exact score_cov Λ μ θ f b Eb (hV.D_bin ω) hω

/-- **Every censoring score `M^C_c` is a model score** (the bounded tilt of `f_{C|Z}` along the
full-data censoring martingale; no boundedness of the censoring hazard). -/
theorem censCRef_isModelScore (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    IsModelScore P Y D Z θ Λ μ f
      (hV.toCoxScoreLaw.censCRef hV.toCensoringLaw c hc).toL2ZeroMean := by
  haveI := hV.μ_finite
  have hc' := hc
  obtain ⟨hcm, Cc, hCc⟩ := hc'
  refine ⟨⟨fun _ => θ, fun _ _ => 1, censPath μ f c, fun _ _ => 1, 1, one_pos, rfl, rfl,
    censPath_zero hV.f_prob c, rfl, fun _ _ => ⟨IsBM.const 1, fun _ => zero_le_one⟩,
    fun t _ => censPath_valid hV.f_meas hV.f_nonneg hV.f_int hV.f_prob hcm t,
    fun _ _ => one_pZ_valid Z⟩,
    hV.toCoxScoreLaw.censCRef hV.toCensoringLaw c hc, rfl, ?_⟩
  filter_upwards [hV.ae_coxDens_pos] with ω hω
  exact score_cens Λ μ θ hV.f_meas hV.f_nonneg hV.f_int hV.f_prob hcm
    (fun v => hCc v _ (hV.Z_bdd ω)) (hV.D_bin ω) hω

/-- **THE TANGENT CONNECTION (PROVED)**: every generator of the full tangent span is the score
of a submodel of van der Vaart's model through `P`; hence the full tangent span is generated by
the model's own submodel scores. -/
theorem tangent_connection (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    ∀ x ∈ insert hV.toCoxScoreLaw.thetaGen (hV.toCoxScoreLaw.nuisGenRef hV.toCensoringLaw),
      IsModelScore P Y D Z θ Λ μ f x := by
  intro x hx
  rcases hx with rfl | hx
  · exact hV.thetaGen_isModelScore
  · rcases hx with (⟨a, ha, rfl⟩ | ⟨b, hb, rfl⟩) | ⟨c, hc, rfl⟩
    · exact hV.scoreOp_isModelScore ha
    · exact hV.covC_isModelScore hb
    · exact hV.censCRef_isModelScore hc

/-- The full tangent span is contained in the span of the model's submodel scores. -/
theorem tangent_le_span_modelScores (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    hV.tangent ≤ Submodule.span ℝ {x | IsModelScore P Y D Z θ Λ μ f x} :=
  Submodule.span_mono fun x hx => hV.tangent_connection x hx

/-- **HEADLINE (van der Vaart's model, tangent space deduced from the model).** Under
`VdVModelPW` (van der Vaart's density and his assumptions; no bounded censoring hazard),
`φ = Ĩ⁻¹ (ℓ̇ − B a*)` is the efficient influence function relative to the full tangent span
(θ, baseline hazard, covariate law, censoring law) -- whose generators are the model's own
submodel scores (`tangent_connection`) -- and any θ-coordinate `dψ`. -/
theorem cox_vdv_isEIF (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (dψ : ↥hV.tangent →L[ℝ] ℝ)
    (h1 : dψ ⟨hV.toCoxScoreLaw.thetaGen, hV.toCoxScoreLaw.thetaGen_mem_ref hV.toCensoringLaw⟩ = 1)
    (h0 : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toCensoringLaw),
      dψ ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem hV.toCensoringLaw hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P hV.tangent dψ hV.toCoxScoreLaw.eifC.toL2ZeroMean :=
  hV.toCoxScoreLaw.cox_full_isEIF_ref hV.toCensoringLaw dψ h1 h0

/-- The θ-coordinate exists on the model's tangent span ... -/
theorem exists_thetaCoord_vdv (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    ∃ dψ : ↥hV.tangent →L[ℝ] ℝ,
      dψ ⟨hV.toCoxScoreLaw.thetaGen, hV.toCoxScoreLaw.thetaGen_mem_ref hV.toCensoringLaw⟩ = 1 ∧
      ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toCensoringLaw),
        dψ ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem hV.toCensoringLaw hx⟩ = 0 :=
  hV.toCoxScoreLaw.exists_thetaCoord_ref hV.toCensoringLaw

/-- ... and is unique. -/
theorem thetaCoord_unique_vdv (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (dψ₁ dψ₂ : ↥hV.tangent →L[ℝ] ℝ)
    (h₁ : dψ₁ ⟨hV.toCoxScoreLaw.thetaGen, hV.toCoxScoreLaw.thetaGen_mem_ref hV.toCensoringLaw⟩ = 1)
    (h₀ : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toCensoringLaw),
      dψ₁ ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem hV.toCensoringLaw hx⟩ = 0)
    (h₂ : dψ₂ ⟨hV.toCoxScoreLaw.thetaGen, hV.toCoxScoreLaw.thetaGen_mem_ref hV.toCensoringLaw⟩ = 1)
    (h₀' : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toCensoringLaw),
      dψ₂ ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem hV.toCensoringLaw hx⟩ = 0) : dψ₁ = dψ₂ :=
  hV.toCoxScoreLaw.thetaCoord_unique_ref hV.toCensoringLaw dψ₁ dψ₂ h₁ h₀ h₂ h₀'

variable {L0 L1 L2 : ℝ → ℝ → ℝ} {Lam : ℝ → ℝ}

/-- The certificate shape for van der Vaart's model: the PRINTED candidate is the EIF relative
to the model's tangent span. -/
theorem printed_isEIF_vdv (hV : VdVModelPW P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (dψ : ↥hV.tangent →L[ℝ] ℝ)
    (h1 : dψ ⟨hV.toCoxScoreLaw.thetaGen, hV.toCoxScoreLaw.thetaGen_mem_ref hV.toCensoringLaw⟩ = 1)
    (h0 : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toCensoringLaw),
      dψ ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem hV.toCensoringLaw hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P hV.tangent dψ
      (hV.toCoxScoreLaw.printedC r).toL2ZeroMean :=
  hV.toCoxScoreLaw.printed_isEIF_ref hV.toCensoringLaw r dψ h1 h0

end VdVModelPW

end VdV

/-! ### The almost-sure observation constraints: reduction to the pointwise-normalised form

Under `VdVModel` the constraints `Δ ∈ {0, 1}` and `|Z| ≤ K` hold almost surely. The headline
results below are proved by passing, inside the proofs, to the `P`-a.e.-equal modification
`(modD D Z K, modZ D Z K)` of `(Δ, Z)`, which satisfies them at every `ω` (`VdVModel.toPW`); no
integral against `P` and no `L²(P)` class changes. -/

/-- `Δ`, redefined as `0` on the event where `Δ ∉ {0, 1}` or `|Z| > K` (a `P`-null event under
`VdVModel`). -/
def modD {Ω : Type*} (D Z : Ω → ℝ) (K : ℝ) (ω : Ω) : ℝ :=
  if (D ω = 0 ∨ D ω = 1) ∧ |Z ω| ≤ K then D ω else 0

/-- `Z`, redefined as `0` on the same event. -/
def modZ {Ω : Type*} (D Z : Ω → ℝ) (K : ℝ) (ω : Ω) : ℝ :=
  if (D ω = 0 ∨ D ω = 1) ∧ |Z ω| ≤ K then Z ω else 0

theorem modD_bin {Ω : Type*} (D Z : Ω → ℝ) (K : ℝ) (ω : Ω) :
    modD D Z K ω = 0 ∨ modD D Z K ω = 1 := by
  unfold modD
  split_ifs with h
  · exact h.1
  · exact Or.inl rfl

theorem abs_modZ_le {Ω : Type*} {K : ℝ} (hK : 0 ≤ K) (D Z : Ω → ℝ) (ω : Ω) :
    |modZ D Z K ω| ≤ K := by
  unfold modZ
  split_ifs with h
  · exact h.2
  · rwa [abs_zero]

section VdVAS

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K : ℝ}
  {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

theorem measurableSet_obsOK (hD : Measurable D) (hZ : Measurable Z) (K : ℝ) :
    MeasurableSet {ω | (D ω = 0 ∨ D ω = 1) ∧ |Z ω| ≤ K} :=
  ((measurableSet_eq_fun hD measurable_const).union
    (measurableSet_eq_fun hD measurable_const)).inter
    (measurableSet_le (continuous_abs.measurable.comp hZ) measurable_const)

theorem measurable_modD (hD : Measurable D) (hZ : Measurable Z) (K : ℝ) :
    Measurable (modD D Z K) := by
  unfold modD
  exact Measurable.ite (measurableSet_obsOK hD hZ K) hD measurable_const

theorem measurable_modZ (hD : Measurable D) (hZ : Measurable Z) (K : ℝ) :
    Measurable (modZ D Z K) := by
  unfold modZ
  exact Measurable.ite (measurableSet_obsOK hD hZ K) hZ measurable_const

/-- The risk-set moments do not see a `P`-null modification of `Z`. -/
theorem riskMom_congr_ae {Z' : Ω → ℝ} (hZ : Z' =ᵐ[P] Z) (k : ℕ) :
    riskMom P θ Y Z' k = riskMom P θ Y Z k := by
  funext s
  unfold riskMom
  refine integral_congr_ae ?_
  filter_upwards [hZ] with ω h
  rw [h]

/-- The efficient information does not see a `P`-null modification of `Z`. -/
theorem effInfo_congr_ae {Z' : Ω → ℝ} (hZ : Z' =ᵐ[P] Z) :
    effInfo P Λ θ Y Z' = effInfo P Λ θ Y Z := by
  unfold effInfo
  simp only [riskMom_congr_ae hZ]

/-- The registered symbols do not see a `P`-null modification of `Z`. -/
theorem Registered.congr_ae {Z' : Ω → ℝ} {L0 L1 L2 : ℝ → ℝ → ℝ} {Lam : ℝ → ℝ}
    (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (hZ : Z' =ᵐ[P] Z) :
    Registered P Y Z' θ Λ L0 L1 L2 Lam where
  L0_def := fun s => (r.L0_def s).trans (integral_congr_ae (hZ.mono fun ω h => by simp only [h]))
  L1_def := fun s => (r.L1_def s).trans (integral_congr_ae (hZ.mono fun ω h => by simp only [h]))
  L2_def := fun s => (r.L2_def s).trans (integral_congr_ae (hZ.mono fun ω h => by simp only [h]))
  Lam_def := r.Lam_def
  origin := r.origin

/-- A submodel through `P` for one version of `Z` is a submodel for every `P`-a.e.-equal version
(only `E[p_{Z,t}(Z)] = 1` involves `Z`). -/
def VdVPath.congrZ {Z' : Ω → ℝ} (p : VdVPath P Z' θ μ f) (hZ : Z' =ᵐ[P] Z) :
    VdVPath P Z θ μ f where
  θt := p.θt
  lamt := p.lamt
  ft := p.ft
  pZt := p.pZt
  ε := p.ε
  ε_pos := p.ε_pos
  θ_zero := p.θ_zero
  lam_zero := p.lam_zero
  f_zero := p.f_zero
  pZ_zero := p.pZ_zero
  lam_valid := p.lam_valid
  f_valid := p.f_valid
  pZ_valid := fun t ht => ⟨(p.pZ_valid t ht).1, (p.pZ_valid t ht).2.1,
    (integral_congr_ae (hZ.mono fun ω h => by simp only [h])).trans (p.pZ_valid t ht).2.2⟩

/-- Being a model score does not depend on the `P`-version of `(Δ, Z)`. -/
theorem IsModelScore.congr_ae [IsProbabilityMeasure P] {D' Z' : Ω → ℝ} {x : ↥(L2ZeroMean P)}
    (hx : IsModelScore P Y D' Z' θ Λ μ f x) (hD : D' =ᵐ[P] D) (hZ : Z' =ᵐ[P] Z) :
    IsModelScore P Y D Z θ Λ μ f x := by
  obtain ⟨p, s, hxs, hs⟩ := hx
  refine ⟨p.congrZ hZ, s, hxs, ?_⟩
  filter_upwards [hs, hD, hZ] with ω h h1 h2
  rw [← h1, ← h2]
  exact h

namespace VdVModel

/-- Both observation constraints hold almost surely. -/
theorem ae_obsOK (hV : VdVModel P Y D Z θ K Λ μ f) :
    ∀ᵐ ω ∂P, (D ω = 0 ∨ D ω = 1) ∧ |Z ω| ≤ K :=
  hV.D_bin.and hV.Z_bdd

/-- The modification of `Δ` is `P`-a.e. equal to `Δ`. -/
theorem modD_ae_eq (hV : VdVModel P Y D Z θ K Λ μ f) : modD D Z K =ᵐ[P] D := by
  filter_upwards [hV.ae_obsOK] with ω h
  simp only [modD, if_pos h]

/-- The modification of `Z` is `P`-a.e. equal to `Z`. -/
theorem modZ_ae_eq (hV : VdVModel P Y D Z θ K Λ μ f) : modZ D Z K =ᵐ[P] Z := by
  filter_upwards [hV.ae_obsOK] with ω h
  simp only [modZ, if_pos h]

/-- Under a probability law the covariate bound is nonnegative. -/
theorem K_nonneg (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] : 0 ≤ K := by
  obtain ⟨ω, hω⟩ := hV.Z_bdd.exists
  exact (abs_nonneg _).trans hω

/-- **Reduction to the pointwise-normalised form**: the observation `(Y, modD D Z K, modZ D Z K)`
-- `P`-a.e. equal to `(Y, Δ, Z)` -- satisfies the model's hypotheses with the observation
constraints at every `ω`. -/
theorem toPW (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    VdVModelPW P Y (modD D Z K) (modZ D Z K) θ K Λ μ f where
  Y_meas := hV.Y_meas
  D_meas := measurable_modD hV.D_meas hV.Z_meas K
  Z_meas := measurable_modZ hV.D_meas hV.Z_meas K
  D_bin := modD_bin D Z K
  Z_bdd := abs_modZ_le hV.K_nonneg D Z
  Λ_finite := hV.Λ_finite
  Λ_noAtoms := hV.Λ_noAtoms
  μ_finite := hV.μ_finite
  f_meas := hV.f_meas
  f_nonneg := hV.f_nonneg
  f_int := hV.f_int
  f_prob := hV.f_prob
  density := fun g hg => by
    have e1 : ∫⁻ ω, g (Y ω) (modD D Z K ω) (modZ D Z K ω) ∂P
        = ∫⁻ ω, g (Y ω) (D ω) (Z ω) ∂P := by
      refine lintegral_congr_ae ?_
      filter_upwards [hV.modD_ae_eq, hV.modZ_ae_eq] with ω h1 h2
      rw [h1, h2]
    rw [e1, hV.density g hg]
    refine lintegral_congr_ae ?_
    filter_upwards [hV.modZ_ae_eq] with ω h2
    rw [h2]
  info_ne := by
    rw [effInfo_congr_ae hV.modZ_ae_eq]
    exact hV.info_ne

/-- **(C1) DERIVED from the density** (almost-sure observation constraints): for every bounded
measurable `k`, `E[Δ k(Y, Z)] = E[e^{θZ} ∫_{(−∞,Y]} k(t, Z) dΛ(t)]`. -/
theorem compensator (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (k : ℝ → ℝ → ℝ) (hk : MartDir K k) :
    ∫ ω, D ω * k (Y ω) (Z ω) ∂P
      = ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω) ∂P := by
  have e := hV.toPW.compensator k hk
  have e1 : ∫ ω, D ω * k (Y ω) (Z ω) ∂P
      = ∫ ω, modD D Z K ω * k (Y ω) (modZ D Z K ω) ∂P := by
    refine integral_congr_ae ?_
    filter_upwards [hV.modD_ae_eq, hV.modZ_ae_eq] with ω h1 h2
    rw [h1, h2]
  have e2 : ∫ ω, Real.exp (θ * Z ω) * cum Λ (fun t => k t (Z ω)) (Y ω) ∂P
      = ∫ ω, Real.exp (θ * modZ D Z K ω) * cum Λ (fun t => k t (modZ D Z K ω)) (Y ω) ∂P := by
    refine integral_congr_ae ?_
    filter_upwards [hV.modZ_ae_eq] with ω h2
    rw [h2]
  rw [e1, e2]
  exact e

/-- `CoxScoreLawPW` is a CONSEQUENCE of van der Vaart's model, for the observation with `(Δ, Z)`
modified on a `P`-null set (`modD`, `modZ`): `CoxScoreLawPW` states the observation constraints at
every `ω`. The `L²(P)` objects it defines are those of the observed `(Y, Δ, Z)`
(`VdVModel.eifC_ae_eq`, `VdVModel.printed_ae_eq_vdv`). -/
theorem toCoxScoreLaw (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    CoxScoreLawPW P Y (modD D Z K) (modZ D Z K) θ K Λ :=
  hV.toPW.toCoxScoreLaw

/-- The full tangent span of van der Vaart's model at `P`. -/
def tangent (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    Submodule ℝ ↥(L2ZeroMean P) :=
  hV.toCoxScoreLaw.tangentRef hV.toPW.toCensoringLaw

theorem one_pZ_valid (Z : Ω → ℝ) [IsProbabilityMeasure P] :
    Measurable (fun _ : ℝ => (1 : ℝ)) ∧ (∀ z, 0 ≤ (fun _ : ℝ => (1 : ℝ)) z) ∧
      ∫ ω, (fun _ : ℝ => (1 : ℝ)) (Z ω) ∂P = 1 :=
  VdVModelPW.one_pZ_valid (P := P) Z

theorem f_valid' (hV : VdVModel P Y D Z θ K Λ μ f) :
    Measurable (Function.uncurry f) ∧ (∀ v z, 0 ≤ f v z) ∧
      (∀ z, Integrable (fun v => f v z) μ) ∧ ∀ z, ∫ v, f v z ∂μ = 1 :=
  ⟨hV.f_meas, hV.f_nonneg, hV.f_int, hV.f_prob⟩

/-- The candidate is, `P`-a.s., the formula `Ĩ⁻¹ (ℓ̇ − B a*)` at the OBSERVED `(Y, Δ, Z)`. -/
theorem eifC_ae_eq (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    hV.toCoxScoreLaw.eifC.raw =ᵐ[P] eifRaw P Λ θ Y D Z := by
  filter_upwards [hV.modD_ae_eq, hV.modZ_ae_eq] with ω e1 e2
  change eifRaw P Λ θ Y (modD D Z K) (modZ D Z K) ω = eifRaw P Λ θ Y D Z ω
  simp only [eifRaw, effScore, ellDot, scoreOp, aStar, riskMom_congr_ae hV.modZ_ae_eq,
    effInfo_congr_ae hV.modZ_ae_eq, e1, e2]

/-- **The θ-score is a model score** (the θ-shift). -/
theorem thetaGen_isModelScore (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    IsModelScore P Y D Z θ Λ μ f hV.toCoxScoreLaw.thetaGen :=
  hV.toPW.thetaGen_isModelScore.congr_ae hV.modD_ae_eq hV.modZ_ae_eq

/-- **Every baseline-hazard score `B a` is a model score** (the path `dΛ_t = (1 + t a) dΛ`). -/
theorem scoreOp_isModelScore (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {a : ℝ → ℝ} (ha : TimeDir a) :
    IsModelScore P Y D Z θ Λ μ f
      (hV.toCoxScoreLaw.martC (fun s _ => a s) ha.mart).toL2ZeroMean :=
  (hV.toPW.scoreOp_isModelScore ha).congr_ae hV.modD_ae_eq hV.modZ_ae_eq

/-- **Every covariate score `b(Z) − E b(Z)` is a model score** (the path
`p_{Z,t} = 1 + t (b − E b)` w.r.t. the law of `Z`). -/
theorem covC_isModelScore (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {b : ℝ → ℝ} (hb : TimeDir b) :
    IsModelScore P Y D Z θ Λ μ f (hV.toCoxScoreLaw.covC b hb).toL2ZeroMean :=
  (hV.toPW.covC_isModelScore hb).congr_ae hV.modD_ae_eq hV.modZ_ae_eq

/-- **Every censoring score `M^C_c` is a model score** (the bounded tilt of `f_{C|Z}` along the
full-data censoring martingale; no boundedness of the censoring hazard). -/
theorem censCRef_isModelScore (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    IsModelScore P Y D Z θ Λ μ f
      (hV.toCoxScoreLaw.censCRef hV.toPW.toCensoringLaw c hc).toL2ZeroMean :=
  (hV.toPW.censCRef_isModelScore hc).congr_ae hV.modD_ae_eq hV.modZ_ae_eq

/-- **THE TANGENT CONNECTION (PROVED)**: every generator of the full tangent span is the score
of a submodel of van der Vaart's model through `P`, at the OBSERVED `(Y, Δ, Z)`. -/
theorem tangent_connection (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    ∀ x ∈ insert hV.toCoxScoreLaw.thetaGen
        (hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      IsModelScore P Y D Z θ Λ μ f x := fun x hx =>
  (hV.toPW.tangent_connection x hx).congr_ae hV.modD_ae_eq hV.modZ_ae_eq

/-- The full tangent span is contained in the span of the model's submodel scores. -/
theorem tangent_le_span_modelScores (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    hV.tangent ≤ Submodule.span ℝ {x | IsModelScore P Y D Z θ Λ μ f x} :=
  Submodule.span_mono fun x hx => hV.tangent_connection x hx

/-- **HEADLINE (van der Vaart's model, almost-sure observation constraints, tangent space
deduced from the model).** Under `VdVModel` (van der Vaart's density and his assumptions, `Δ` and
`Z` constrained almost surely; no bounded censoring hazard), `φ = Ĩ⁻¹ (ℓ̇ − B a*)` is the
efficient influence function relative to the full tangent span (θ, baseline hazard, covariate
law, censoring law) -- whose generators are the model's own submodel scores
(`tangent_connection`) -- and any θ-coordinate `dψ`. -/
theorem cox_vdv_isEIF (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (dψ : ↥hV.tangent →L[ℝ] ℝ)
    (h1 : dψ ⟨hV.toCoxScoreLaw.thetaGen,
      hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw⟩ = 1)
    (h0 : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      dψ ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P hV.tangent dψ hV.toCoxScoreLaw.eifC.toL2ZeroMean :=
  hV.toPW.cox_vdv_isEIF dψ h1 h0

/-- The θ-coordinate exists on the model's tangent span ... -/
theorem exists_thetaCoord_vdv (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    ∃ dψ : ↥hV.tangent →L[ℝ] ℝ,
      dψ ⟨hV.toCoxScoreLaw.thetaGen,
        hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw⟩ = 1 ∧
      ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
        dψ ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx⟩ = 0 :=
  hV.toPW.exists_thetaCoord_vdv

/-- ... and is unique. -/
theorem thetaCoord_unique_vdv (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (dψ₁ dψ₂ : ↥hV.tangent →L[ℝ] ℝ)
    (h₁ : dψ₁ ⟨hV.toCoxScoreLaw.thetaGen,
      hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw⟩ = 1)
    (h₀ : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      dψ₁ ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx⟩ = 0)
    (h₂ : dψ₂ ⟨hV.toCoxScoreLaw.thetaGen,
      hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw⟩ = 1)
    (h₀' : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      dψ₂ ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx⟩ = 0) : dψ₁ = dψ₂ :=
  hV.toPW.thetaCoord_unique_vdv dψ₁ dψ₂ h₁ h₀ h₂ h₀'

variable {L0 L1 L2 : ℝ → ℝ → ℝ} {Lam : ℝ → ℝ}

/-- The PRINTED candidate at the OBSERVED `(Y, Δ, Z)` equals the candidate `P`-a.s. -/
theorem printed_ae_eq_vdv (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (r : Registered P Y Z θ Λ L0 L1 L2 Lam) :
    printedRaw Λ θ Y D Z L0 L1 L2 =ᵐ[P] hV.toCoxScoreLaw.eifC.raw := by
  have h1 := hV.toCoxScoreLaw.printed_ae_eq (r.congr_ae hV.modZ_ae_eq)
  have h2 : printedRaw Λ θ Y D Z L0 L1 L2
      =ᵐ[P] printedRaw Λ θ Y (modD D Z K) (modZ D Z K) L0 L1 L2 := by
    filter_upwards [hV.modD_ae_eq, hV.modZ_ae_eq] with ω e1 e2
    unfold printedRaw
    rw [e1, e2]
  exact h2.trans h1

/-- The printed candidate, evaluated at the OBSERVED `(Y, Δ, Z)`, as a StatLean candidate. -/
def printedC (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (r : Registered P Y Z θ Λ L0 L1 L2 Lam) : CandidateIF P where
  raw := printedRaw Λ θ Y D Z L0 L1 L2
  memLp2 := hV.toCoxScoreLaw.eifC.memLp2.ae_eq (hV.printed_ae_eq_vdv r).symm
  mean_zero := by
    rw [integral_congr_ae (hV.printed_ae_eq_vdv r)]
    exact hV.toCoxScoreLaw.eifC.mean_zero

/-- The certificate shape for van der Vaart's model: the PRINTED candidate, evaluated at the
observed `(Y, Δ, Z)`, is the EIF relative to the model's tangent span. -/
theorem printed_isEIF_vdv (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (dψ : ↥hV.tangent →L[ℝ] ℝ)
    (h1 : dψ ⟨hV.toCoxScoreLaw.thetaGen,
      hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw⟩ = 1)
    (h0 : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      dψ ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P hV.tangent dψ (hV.printedC r).toL2ZeroMean := by
  rw [CandidateIF.toL2ZeroMean_eq_of_aeEq (φ := hV.printedC r) (ψ := hV.toCoxScoreLaw.eifC)
    (hV.printed_ae_eq_vdv r)]
  exact hV.cox_vdv_isEIF dψ h1 h0

end VdVModel

end VdVAS

/-! ### The observed-data law with almost-sure observation constraints 

`CoxScoreLaw` states `Δ ∈ {0, 1}` and `|Z| ≤ K` almost surely. Its results are those of the
pointwise-normalised `CoxScoreLawPW` for the `P`-a.e.-equal modification
`(Y, modD D Z K, modZ D Z K)` of the observation (`CoxScoreLaw.toPW`), exactly as for
`VdVModel` above: the generators are the same `L²(P)` classes, the censoring law does not see the
modification (`CensoringLaw.congr_ae`), and the candidate is, `P`-a.s., the formula at the
OBSERVED `(Y, Δ, Z)` (`CoxScoreLaw.printed_ae_eq`). -/

section ObsAS

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K : ℝ}
  {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

/-- The censoring law does not see a `P`-null modification of `(Δ, Z)`. -/
theorem CensoringLaw.congr_ae {D' Z' : Ω → ℝ} (hC : CensoringLaw P Y D Z μ f)
    (hD : D' =ᵐ[P] D) (hZ : Z' =ᵐ[P] Z) : CensoringLaw P Y D' Z' μ f where
  μ_finite := hC.μ_finite
  f_meas := hC.f_meas
  f_nonneg := hC.f_nonneg
  f_int := hC.f_int
  f_prob := hC.f_prob
  compensatorC := fun c hc => by
    have e1 : ∫⁻ ω, ENNReal.ofReal (1 - D' ω) * c (Y ω) (Z' ω) ∂P
        = ∫⁻ ω, ENNReal.ofReal (1 - D ω) * c (Y ω) (Z ω) ∂P := by
      refine lintegral_congr_ae ?_
      filter_upwards [hD, hZ] with ω h1 h2
      rw [h1, h2]
    rw [e1, hC.compensatorC c hc]
    refine lintegral_congr_ae ?_
    filter_upwards [hZ] with ω h2
    rw [h2]

namespace CoxScoreLawPW

/-- The pointwise-normalised form implies the almost-sure one. -/
theorem toAS (h : CoxScoreLawPW P Y D Z θ K Λ) : CoxScoreLaw P Y D Z θ K Λ where
  Y_meas := h.Y_meas
  D_meas := h.D_meas
  Z_meas := h.Z_meas
  D_bin := Filter.Eventually.of_forall h.D_bin
  Z_bdd := Filter.Eventually.of_forall h.Z_bdd
  Λ_finite := h.Λ_finite
  Λ_noAtoms := h.Λ_noAtoms
  compensator := h.compensator
  info_ne := h.info_ne

end CoxScoreLawPW

/-- **Every law of van der Vaart's model satisfies the observed-data law** at the OBSERVED
`(Y, Δ, Z)`, with its almost-sure constraints; the compensator identity is derived from the
density (`VdVModel.compensator`). -/
theorem VdVModel.toObsLaw (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    CoxScoreLaw P Y D Z θ K Λ where
  Y_meas := hV.Y_meas
  D_meas := hV.D_meas
  Z_meas := hV.Z_meas
  D_bin := hV.D_bin
  Z_bdd := hV.Z_bdd
  Λ_finite := hV.Λ_finite
  Λ_noAtoms := hV.Λ_noAtoms
  compensator := hV.compensator
  info_ne := hV.info_ne

namespace CoxScoreLaw

/-- Both observation constraints hold almost surely. -/
theorem ae_obsOK (h : CoxScoreLaw P Y D Z θ K Λ) :
    ∀ᵐ ω ∂P, (D ω = 0 ∨ D ω = 1) ∧ |Z ω| ≤ K :=
  h.D_bin.and h.Z_bdd

/-- The modification of `Δ` is `P`-a.e. equal to `Δ`. -/
theorem modD_ae_eq (h : CoxScoreLaw P Y D Z θ K Λ) : modD D Z K =ᵐ[P] D := by
  filter_upwards [h.ae_obsOK] with ω h'
  simp only [modD, if_pos h']

/-- The modification of `Z` is `P`-a.e. equal to `Z`. -/
theorem modZ_ae_eq (h : CoxScoreLaw P Y D Z θ K Λ) : modZ D Z K =ᵐ[P] Z := by
  filter_upwards [h.ae_obsOK] with ω h'
  simp only [modZ, if_pos h']

/-- Under a probability law the covariate bound is nonnegative. -/
theorem K_nonneg (h : CoxScoreLaw P Y D Z θ K Λ) [IsProbabilityMeasure P] : 0 ≤ K := by
  obtain ⟨ω, hω⟩ := h.Z_bdd.exists
  exact (abs_nonneg _).trans hω

/-- **Reduction to the pointwise-normalised form**: the observation `(Y, modD D Z K, modZ D Z K)`
-- `P`-a.e. equal to `(Y, Δ, Z)` -- satisfies the law with the observation constraints at every
`ω`. -/
theorem toPW (h : CoxScoreLaw P Y D Z θ K Λ) [IsProbabilityMeasure P] :
    CoxScoreLawPW P Y (modD D Z K) (modZ D Z K) θ K Λ where
  Y_meas := h.Y_meas
  D_meas := measurable_modD h.D_meas h.Z_meas K
  Z_meas := measurable_modZ h.D_meas h.Z_meas K
  D_bin := modD_bin D Z K
  Z_bdd := abs_modZ_le h.K_nonneg D Z
  Λ_finite := h.Λ_finite
  Λ_noAtoms := h.Λ_noAtoms
  compensator := fun k hk => by
    have e1 : ∫ ω, modD D Z K ω * k (Y ω) (modZ D Z K ω) ∂P
        = ∫ ω, D ω * k (Y ω) (Z ω) ∂P := by
      refine integral_congr_ae ?_
      filter_upwards [h.modD_ae_eq, h.modZ_ae_eq] with ω h1 h2
      rw [h1, h2]
    rw [e1, h.compensator k hk]
    refine integral_congr_ae ?_
    filter_upwards [h.modZ_ae_eq] with ω h2
    rw [h2]
  info_ne := by
    rw [effInfo_congr_ae h.modZ_ae_eq]
    exact h.info_ne

/-- The candidate `φ = Ĩ⁻¹ ℓ̃` (built on the pointwise-normalised observation; `P`-a.s. the
formula at the observed one, `printed_ae_eq`). -/
def eifC (h : CoxScoreLaw P Y D Z θ K Λ) [IsProbabilityMeasure P] : CandidateIF P :=
  h.toPW.eifC

/-- A martingale-integral score. -/
def martC (h : CoxScoreLaw P Y D Z θ K Λ) [IsProbabilityMeasure P] (k : ℝ → ℝ → ℝ)
    (hk : MartDir K k) : CandidateIF P :=
  h.toPW.martC k hk

/-- The θ-score `ℓ̇` as an element of `L²₀(P)`. -/
def thetaGen (h : CoxScoreLaw P Y D Z θ K Λ) [IsProbabilityMeasure P] : ↥(L2ZeroMean P) :=
  h.toPW.thetaGen

/-- The nuisance scores of van der Vaart's full model (baseline hazard, covariate law,
censoring law). -/
def nuisGenRef (h : CoxScoreLaw P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] : Set ↥(L2ZeroMean P) :=
  h.toPW.nuisGenRef (hC.congr_ae h.modD_ae_eq h.modZ_ae_eq)

/-- The full tangent span `span({ℓ̇} ∪ {B a} ∪ {b(Z) − E b(Z)} ∪ {M^C_c})`. -/
def tangentRef (h : CoxScoreLaw P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] : Submodule ℝ ↥(L2ZeroMean P) :=
  h.toPW.tangentRef (hC.congr_ae h.modD_ae_eq h.modZ_ae_eq)

theorem thetaGen_mem_ref (h : CoxScoreLaw P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] : h.thetaGen ∈ h.tangentRef hC :=
  h.toPW.thetaGen_mem_ref _

theorem nuisGenRef_mem (h : CoxScoreLaw P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] {x : ↥(L2ZeroMean P)} (hx : x ∈ h.nuisGenRef hC) :
    x ∈ h.tangentRef hC :=
  h.toPW.nuisGenRef_mem _ hx

/-- **HEADLINE (observed-data form, almost-sure observation constraints).** Under `CoxScoreLaw`
and `CensoringLaw`, `φ = Ĩ⁻¹ (ℓ̇ − B a*)` is the efficient influence function relative to the
full tangent span and any θ-coordinate `dψ`. -/
theorem cox_full_isEIF_ref (h : CoxScoreLaw P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] (dψ : ↥(h.tangentRef hC) →L[ℝ] ℝ)
    (h1 : dψ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1)
    (h0 : ∀ x (hx : x ∈ h.nuisGenRef hC), dψ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P (h.tangentRef hC) dψ h.eifC.toL2ZeroMean :=
  h.toPW.cox_full_isEIF_ref _ dψ h1 h0

/-- The θ-coordinate EXISTS on the full span. -/
theorem exists_thetaCoord_ref (h : CoxScoreLaw P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] :
    ∃ dψ : ↥(h.tangentRef hC) →L[ℝ] ℝ, dψ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1 ∧
      ∀ x (hx : x ∈ h.nuisGenRef hC), dψ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0 :=
  h.toPW.exists_thetaCoord_ref _

/-- ... and it is UNIQUE on the full span. -/
theorem thetaCoord_unique_ref (h : CoxScoreLaw P Y D Z θ K Λ) (hC : CensoringLaw P Y D Z μ f)
    [IsProbabilityMeasure P] (dψ₁ dψ₂ : ↥(h.tangentRef hC) →L[ℝ] ℝ)
    (h₁ : dψ₁ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1)
    (h₀ : ∀ x (hx : x ∈ h.nuisGenRef hC), dψ₁ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0)
    (h₂ : dψ₂ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1)
    (h₀' : ∀ x (hx : x ∈ h.nuisGenRef hC), dψ₂ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0) : dψ₁ = dψ₂ :=
  h.toPW.thetaCoord_unique_ref _ dψ₁ dψ₂ h₁ h₀ h₂ h₀'

variable {L0 L1 L2 : ℝ → ℝ → ℝ} {Lam : ℝ → ℝ}

/-- The PRINTED candidate at the OBSERVED `(Y, Δ, Z)` equals the candidate `P`-a.s. -/
theorem printed_ae_eq (h : CoxScoreLaw P Y D Z θ K Λ) [IsProbabilityMeasure P]
    (r : Registered P Y Z θ Λ L0 L1 L2 Lam) :
    printedRaw Λ θ Y D Z L0 L1 L2 =ᵐ[P] h.eifC.raw := by
  have h1 := h.toPW.printed_ae_eq (r.congr_ae h.modZ_ae_eq)
  have h2 : printedRaw Λ θ Y D Z L0 L1 L2
      =ᵐ[P] printedRaw Λ θ Y (modD D Z K) (modZ D Z K) L0 L1 L2 := by
    filter_upwards [h.modD_ae_eq, h.modZ_ae_eq] with ω e1 e2
    unfold printedRaw
    rw [e1, e2]
  exact h2.trans h1

end CoxScoreLaw

end ObsAS

#print axioms CoxScoreLawPW.pairing
#print axioms CoxScoreLawPW.pairing_gen
#print axioms CoxScoreLawPW.adjoint_gen
#print axioms CoxScoreLawPW.mart_inner
#print axioms CoxScoreLawPW.adjoint_ellDot
#print axioms CoxScoreLawPW.adjoint_scoreOp
#print axioms CoxScoreLawPW.normal_equation
#print axioms CoxScoreLawPW.effScore_orth
#print axioms CoxScoreLawPW.effScore_ellDot
#print axioms CoxScoreLawPW.effScore_sq
#print axioms CoxScoreLawPW.effInfo_pos
#print axioms CoxScoreLawPW.effScore_cov
#print axioms CoxScoreLawPW.eif_eq
#print axioms CoxScoreLawPW.eif_mem
#print axioms CoxScoreLawPW.eif_represents
#print axioms CoxScoreLawPW.cox_score_operator_isEIF
#print axioms CoxScoreLawPW.exists_thetaCoord
#print axioms CoxScoreLawPW.thetaCoord_unique
#print axioms CoxScoreLawPW.cox_hazard_ratio_isEIF
#print axioms CoxScoreLawPW.L0_mul_aStar
#print axioms CoxScoreLawPW.resid_pairing
#print axioms CoxScoreLawPW.orth_iff
#print axioms CoxScoreLawPW.projection_unique
#print axioms CoxScoreLawPW.projection_sq
#print axioms CoxScoreLawPW.ae_riskSet_pos
#print axioms Registered.ellDot_code
#print axioms Registered.scoreOp_code
#print axioms CoxScoreLawPW.printed_ae_eq
#print axioms CoxScoreLawPW.printed_isEIF
#print axioms CoxScoreLawPW.c01_riskMoment_eq
#print axioms CoxScoreLawPW.fubini_riskMom
#print axioms CoxScoreLawPW.c01_root
#print axioms CoxScoreLawPW.c01_information_eq
#print axioms CoxScoreLawPW.L0_antitone
#print axioms CoxScoreLawPW.c01_kappa_eq
#print axioms CoxScoreLawPW.c01_rho_ae_eq
#print axioms CoxScoreLawPW.c01_candidate_ae_eq
#print axioms CoxScoreLawPW.riskMomOpen_ae_eq
#print axioms CoxScoreLawPW.event_null
#print axioms CoxScoreLawPW.event_open_ae_eq
#print axioms cum_mul_cum
#print axioms CoxScoreLawPW.cens_mean_zero
#print axioms CoxScoreLawPW.mart_cens_orth
#print axioms CoxScoreLawPW.effScore_cens
#print axioms CoxScoreLawPW.cox_full_isEIF
#print axioms CoxScoreLawPW.exists_thetaCoord_full

#print axioms CoxScoreLawPW.lintegral_cumHaz_le_one
#print axioms CoxScoreLawPW.lintegral_cumHaz_sq_le_two
#print axioms CoxScoreLawPW.compensatorC_real
#print axioms CoxScoreLawPW.mart_weight_int
#print axioms CoxScoreLawPW.mart_censRef_orth
#print axioms CoxScoreLawPW.effScore_censRef
#print axioms CoxScoreLawPW.censRef_cov
#print axioms CoxScoreLawPW.censRef_orth_tangent
#print axioms CoxScoreLawPW.censRef_not_mem_tangent
#print axioms CoxScoreLawPW.eif_represents_ref
#print axioms CoxScoreLawPW.eif_mem_ref
#print axioms CoxScoreLawPW.cox_full_isEIF_ref
#print axioms CoxScoreLawPW.exists_thetaCoord_ref
#print axioms CoxScoreLawPW.thetaCoord_unique_ref
#print axioms CoxScoreLawPW.printed_isEIF_ref
#print axioms vdvDens_eq_rpow
#print axioms score_theta
#print axioms score_baseline
#print axioms score_cov
#print axioms censHaz_mul_censSurv_ae
#print axioms integral_f_censDir
#print axioms integral_tail_f_censDir
#print axioms censPath_valid
#print axioms score_cens
#print axioms cum_cumLam_pow
#print axioms cum_exp_cumLam
#print axioms censTail_ae_eq_censSurv
#print axioms atRisk_identity
#print axioms VdVModel.compensatorC
#print axioms VdVModel.compensator
#print axioms VdVModel.toCoxScoreLaw
#print axioms VdVModel.toCensoringLaw
#print axioms VdVModel.ae_coxDens_pos
#print axioms VdVModel.thetaGen_isModelScore
#print axioms VdVModel.scoreOp_isModelScore
#print axioms VdVModel.covC_isModelScore
#print axioms VdVModel.censCRef_isModelScore
#print axioms VdVModel.tangent_connection
#print axioms VdVModel.tangent_le_span_modelScores
#print axioms VdVModel.cox_vdv_isEIF
#print axioms VdVModel.exists_thetaCoord_vdv
#print axioms VdVModel.thetaCoord_unique_vdv
#print axioms VdVModel.printed_isEIF_vdv
#print axioms VdVModelPW.toAS
#print axioms VdVModelPW.compensator
#print axioms VdVModelPW.toCoxScoreLaw
#print axioms VdVModelPW.tangent_connection
#print axioms VdVModelPW.cox_vdv_isEIF
#print axioms VdVModelPW.printed_isEIF_vdv
#print axioms VdVModel.compensator_lintegral
#print axioms modD_bin
#print axioms abs_modZ_le
#print axioms measurable_modD
#print axioms measurable_modZ
#print axioms riskMom_congr_ae
#print axioms effInfo_congr_ae
#print axioms Registered.congr_ae
#print axioms IsModelScore.congr_ae
#print axioms VdVModel.modD_ae_eq
#print axioms VdVModel.modZ_ae_eq
#print axioms VdVModel.K_nonneg
#print axioms VdVModel.toPW
#print axioms VdVModel.eifC_ae_eq
#print axioms VdVModel.printed_ae_eq_vdv
#print axioms CensoringLaw.congr_ae
#print axioms CoxScoreLawPW.toAS
#print axioms VdVModel.toObsLaw
#print axioms CoxScoreLaw.modD_ae_eq
#print axioms CoxScoreLaw.modZ_ae_eq
#print axioms CoxScoreLaw.K_nonneg
#print axioms CoxScoreLaw.toPW
#print axioms CoxScoreLaw.cox_full_isEIF_ref
#print axioms CoxScoreLaw.exists_thetaCoord_ref
#print axioms CoxScoreLaw.thetaCoord_unique_ref
#print axioms CoxScoreLaw.printed_ae_eq

end

end AutoEIF.CoxScoreOperator

/-! # THE FULL STATEMENT: van der Vaart's model (almost-sure bounds), QMD scores, CLOSED tangent space

Appended to the score-operator prelude (`CoxScoreOperator.lean`, almost-sure `VdVModel`). Uses the StatLean
complement (`lean/statlean_ext/`, imported by its StatLean module names):
`StatLean.AsymptoticStatistics.DQM.QMDPathOfDominatedDerivative` (a sufficient condition for
differentiability in quadratic mean in StatLean's sense, `QMDPath`) and
`StatLean.AsymptoticStatistics.Efficiency.TangentSpaceClosure` (efficient influence functions pass
from a span to its closure).

* §14 van der Vaart's density integrates to one at every valid parameter (`coxDens_mass`,
  `vdvDens_mass`, `VdVPath.mass`).
* §15 the likelihood ratio of a submodel, the law along the submodel
  (`VdVModel.lintegral_densityCurve`) and a generic QMD criterion (`VdVModel.exists_qmdPath_of_lr_along`).
* §16 the four path families are QMD with the generators as scores (`thetaGen_isQMDModelScore`,
  `scoreOp_isQMDModelScore`, `covC_isQMDModelScore`, `censCRef_isQMDModelScore`).
* §17 THE FULL STATEMENT (`VdVModel.cox_vdv_full`, `cox_vdv_isEIF_closed`,
  `existsUnique_thetaCoord_closed`, `printed_isEIF_vdv_closed`).
* §18 van der Vaart's model AS PRINTED and the bridge to `VdVModel` (`VdVPrinted.toVdVModel`,
  with the input `Ĩ ≠ 0`).
* §19 the printed model with the CORRECTED (conditional) end-time condition and `Λ(τ) > 0`
  (`VdVPrintedCond`): `Ĩ > 0` is DERIVED by van der Vaart's argument
  (`VdVPrintedCond.effInfo_pos`, from the law-level `effInfo_pos_of_riskSet`) and the bridge holds
  without that input (`VdVPrintedCond.toVdVModel`). -/

/-! ## §14 van der Vaart's density is a probability density at every valid parameter

`coxDens_mass`: for every `z`, `∫ coxDens(·, 1, z) dΛ + ∫ coxDens(·, 0, z) dμ = 1` (the at-risk
identity at `t → −∞`); `vdvDens_mass`: the same at every valid parameter `(θ', λ, f', p_Z)`, with
total mass `p_Z(z)` (change of dominating measure `Λ' = λ · Λ`). That van der Vaart's density
integrates to one at every valid parameter is therefore proved, not assumed as part of the model. -/

namespace AutoEIF.CoxScoreOperator

noncomputable section

open Filter Topology

section Mass

variable {μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

theorem eventually_atRisk_neg_nat_left (y : ℝ) :
    ∀ᶠ n : ℕ in atTop, atRisk (-(n : ℝ)) y = 1 := by
  obtain ⟨N, hN⟩ := exists_nat_gt (-y)
  filter_upwards [eventually_ge_atTop N] with n hn
  have : (N : ℝ) ≤ n := by exact_mod_cast hn
  exact atRisk_of_le (by linarith)

theorem eventually_atRisk_neg_nat_right (s : ℝ) :
    ∀ᶠ n : ℕ in atTop, atRisk s (-(n : ℝ)) = 0 := by
  obtain ⟨N, hN⟩ := exists_nat_gt (-s)
  filter_upwards [eventually_ge_atTop N] with n hn
  have : (N : ℝ) ≤ n := by exact_mod_cast hn
  exact atRisk_of_lt (by linarith)

/-- `Λ((−∞, −n]) → 0`. -/
theorem tendsto_cumLam_neg_nat (Λ : Measure ℝ) [IsFiniteMeasure Λ] :
    Tendsto (fun n : ℕ => cumLam Λ (-(n : ℝ))) atTop (𝓝 0) := by
  have h := tendsto_integral_of_dominated_convergence (μ := Λ)
    (F := fun (n : ℕ) (s : ℝ) => atRisk s (-(n : ℝ)) * 1) (f := fun _ => (0 : ℝ))
    (fun _ => (1 : ℝ))
    (fun n => ((measurable_atRisk.comp (measurable_id'.prodMk measurable_const)).mul
      measurable_const).aestronglyMeasurable)
    (integrable_const 1)
    (fun n => Filter.Eventually.of_forall fun s =>
      (by simpa using abs_atRisk_le s (-(n : ℝ)) : ‖atRisk s (-(n : ℝ)) * 1‖ ≤ 1))
    (Filter.Eventually.of_forall fun s => tendsto_const_nhds.congr'
      ((eventually_atRisk_neg_nat_right s).mono fun n hn => by simp only [hn, zero_mul]))
  rw [integral_zero] at h
  exact h

/-- `P(C ≥ −n | Z = z) → ∫ f(·, z) dμ`. -/
theorem tendsto_censSurv_neg_nat (hfi : ∀ z, Integrable (fun v => f v z) μ) (z : ℝ) :
    Tendsto (fun n : ℕ => censSurv μ f (-(n : ℝ)) z) atTop (𝓝 (∫ v, f v z ∂μ)) := by
  have h := tendsto_integral_of_dominated_convergence (μ := μ)
    (F := fun (n : ℕ) (u : ℝ) => atRisk (-(n : ℝ)) u * f u z) (f := fun u => f u z)
    (fun u => |f u z|)
    (fun n => (measurable_atRisk.comp (measurable_const.prodMk measurable_id')).aestronglyMeasurable.mul
      (hfi z).aestronglyMeasurable)
    (hfi z).abs
    (fun n => Filter.Eventually.of_forall fun u => by
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_of_le_one_left (abs_nonneg _) (abs_atRisk_le _ _))
    (Filter.Eventually.of_forall fun u => tendsto_const_nhds.congr'
      ((eventually_atRisk_neg_nat_left u).mono fun n hn => by simp only [hn, one_mul]))
  exact h

theorem coxDens_nonneg (Λ : Measure ℝ) (θ : ℝ) (hf0 : ∀ v z, 0 ≤ f v z) (y d z : ℝ) :
    0 ≤ coxDens Λ μ θ f y d z := by
  unfold coxDens vdvDens
  split_ifs
  · exact mul_nonneg (mul_nonneg (mul_nonneg (mul_nonneg (Real.exp_pos _).le zero_le_one)
      (Real.exp_pos _).le) (censTail_nonneg hf0 y z)) zero_le_one
  · exact mul_nonneg (mul_nonneg (Real.exp_pos _).le (hf0 y z)) zero_le_one

/-- **van der Vaart's density integrates to one** (given `Z = z`), at the parameter
`(θ, Λ, f_{C|Z})`, for every finite atomless `Λ` and every conditional probability density `f`. -/
theorem coxDens_mass (Λ : Measure ℝ) [IsFiniteMeasure Λ] [IsFiniteMeasure μ]
    (hΛ : ∀ t, Λ {t} = 0) (θ : ℝ) (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    (hfp : ∀ z, ∫ v, f v z ∂μ = 1) (z : ℝ) :
    ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 z) ∂Λ
      + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 z) ∂μ = 1 := by
  have hm : ∀ d : ℝ, Measurable (fun y => ENNReal.ofReal (coxDens Λ μ θ f y d z)) := fun d =>
    ENNReal.measurable_ofReal.comp ((measurable_coxDens Λ θ hfm (μ := μ)).comp
      (measurable_id.prodMk (measurable_const.prodMk measurable_const)))
  have hmono : ∀ (ν : Measure ℝ) (d : ℝ), Tendsto (fun n : ℕ => ∫⁻ y,
      ENNReal.ofReal (atRisk (-(n : ℝ)) y) * ENNReal.ofReal (coxDens Λ μ θ f y d z) ∂ν) atTop
      (𝓝 (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y d z) ∂ν)) := by
    intro ν d
    refine lintegral_tendsto_of_tendsto_of_monotone (fun n => ?_)
      (Filter.Eventually.of_forall fun y => ?_) (Filter.Eventually.of_forall fun y => ?_)
    · exact ((ENNReal.measurable_ofReal.comp (measurable_atRisk.comp
        (measurable_const.prodMk measurable_id'))).mul (hm d)).aemeasurable
    · intro n m hnm
      have hnm' : (n : ℝ) ≤ m := by exact_mod_cast hnm
      show ENNReal.ofReal (atRisk (-(n : ℝ)) y) * _ ≤ ENNReal.ofReal (atRisk (-(m : ℝ)) y) * _
      refine mul_le_mul_of_nonneg_right (ENNReal.ofReal_le_ofReal ?_) (zero_le _)
      by_cases h : -(n : ℝ) ≤ y
      · rw [atRisk_of_le h, atRisk_of_le (by linarith)]
      · rw [atRisk_of_lt (not_le.mp h)]
        exact atRisk_nonneg _ _
    · refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_atRisk_neg_nat_left y] with n hn
      rw [hn, ENNReal.ofReal_one, one_mul]
  have hrhs : Tendsto (fun n : ℕ => ENNReal.ofReal (Real.exp (-(Real.exp (θ * z)
      * cumLam Λ (-(n : ℝ)))) * censSurv μ f (-(n : ℝ)) z)) atTop (𝓝 1) := by
    have h1 : Tendsto (fun n : ℕ => Real.exp (-(Real.exp (θ * z) * cumLam Λ (-(n : ℝ)))))
        atTop (𝓝 1) := by
      have := (((tendsto_cumLam_neg_nat Λ).const_mul (Real.exp (θ * z))).neg).rexp
      rwa [mul_zero, neg_zero, Real.exp_zero] at this
    have h2 := tendsto_censSurv_neg_nat (μ := μ) hfi z
    rw [hfp z] at h2
    have h3 := ENNReal.tendsto_ofReal (h1.mul h2)
    rwa [mul_one, ENNReal.ofReal_one] at h3
  have hsum := (hmono Λ 1).add (hmono μ 0)
  refine tendsto_nhds_unique hsum (hrhs.congr fun n => ?_)
  exact (atRisk_identity_lintegral Λ hΛ θ hfm hf0 hfi z (-(n : ℝ))).symm

/-- **van der Vaart's density at a valid parameter integrates to `p_Z(z)`** (given `Z = z`):
`θ'` arbitrary, `λ ≥ 0` bounded measurable (density of `Λ' = λ · Λ` w.r.t. `Λ`), `f'` a
conditional probability density w.r.t. `μ`. -/
theorem vdvDens_mass (Λ : Measure ℝ) [IsFiniteMeasure Λ] [IsFiniteMeasure μ]
    (hΛ : ∀ t, Λ {t} = 0) (θ' : ℝ) {lam : ℝ → ℝ} (hlam : IsBM lam) (hlam0 : ∀ s, 0 ≤ lam s)
    (hfm : Measurable (Function.uncurry f)) (hf0 : ∀ v z, 0 ≤ f v z)
    (hfi : ∀ z, Integrable (fun v => f v z) μ) (hfp : ∀ z, ∫ v, f v z ∂μ = 1)
    (pZ : ℝ → ℝ) {z : ℝ} (hpZ : 0 ≤ pZ z) :
    ∫⁻ y, ENNReal.ofReal (vdvDens θ' lam (fun y => cum Λ lam y) (censTail μ f) f pZ y 1 z) ∂Λ
      + ∫⁻ y, ENNReal.ofReal (vdvDens θ' lam (fun y => cum Λ lam y) (censTail μ f) f pZ y 0 z) ∂μ
      = ENNReal.ofReal (pZ z) := by
  have hlm : Measurable (fun s => ENNReal.ofReal (lam s)) := hlam.1.ennreal_ofReal
  haveI : IsFiniteMeasure (Λ.withDensity fun s => ENNReal.ofReal (lam s)) :=
    isFiniteMeasure_withDensity_ofReal hlam.integrable.hasFiniteIntegral
  have hΛ' : ∀ t, (Λ.withDensity fun s => ENNReal.ofReal (lam s)) {t} = 0 := fun t => by
    rw [withDensity_apply _ (measurableSet_singleton t)]
    exact setLIntegral_measure_zero _ _ (hΛ t)
  have hcum : ∀ y, cumLam (Λ.withDensity fun s => ENNReal.ofReal (lam s)) y = cum Λ lam y := by
    intro y
    change ∫ s, atRisk s y * 1 ∂(Λ.withDensity fun s => ENNReal.ofReal (lam s))
      = ∫ s, atRisk s y * lam s ∂Λ
    rw [integral_withDensity_eq_integral_toReal_smul hlm
      (Filter.Eventually.of_forall fun s => ENNReal.ofReal_lt_top)]
    refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
    simp only [ENNReal.toReal_ofReal (hlam0 s), smul_eq_mul, mul_one]
    ring
  have hm1 : Measurable (fun y => ENNReal.ofReal
      (coxDens (Λ.withDensity fun s => ENNReal.ofReal (lam s)) μ θ' f y 1 z)) :=
    ENNReal.measurable_ofReal.comp ((measurable_coxDens _ θ' hfm (μ := μ)).comp
      (measurable_id.prodMk (measurable_const.prodMk measurable_const)))
  have key := coxDens_mass (Λ.withDensity fun s => ENNReal.ofReal (lam s)) hΛ' θ' hfm hf0 hfi
    hfp z (μ := μ)
  rw [lintegral_withDensity_eq_lintegral_mul Λ hlm hm1] at key
  have e1 : ∀ y, ENNReal.ofReal (vdvDens θ' lam (fun y => cum Λ lam y) (censTail μ f) f pZ y 1 z)
      = ENNReal.ofReal (pZ z) * ((fun s => ENNReal.ofReal (lam s)) * fun y => ENNReal.ofReal
          (coxDens (Λ.withDensity fun s => ENNReal.ofReal (lam s)) μ θ' f y 1 z)) y := by
    intro y
    simp only [Pi.mul_apply]
    rw [← ENNReal.ofReal_mul (hlam0 y), ← ENNReal.ofReal_mul hpZ]
    congr 1
    simp only [vdvDens_one, coxDens_one_eq, hcum]
    ring
  have e0 : ∀ y, ENNReal.ofReal (vdvDens θ' lam (fun y => cum Λ lam y) (censTail μ f) f pZ y 0 z)
      = ENNReal.ofReal (pZ z) * ENNReal.ofReal
          (coxDens (Λ.withDensity fun s => ENNReal.ofReal (lam s)) μ θ' f y 0 z) := by
    intro y
    rw [← ENNReal.ofReal_mul hpZ]
    congr 1
    simp only [vdvDens_zero, coxDens_zero_eq, hcum]
    ring
  rw [lintegral_congr e1, lintegral_congr e0, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top,
    lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, ← mul_add, key, mul_one]

end Mass

/-! ## §15 The likelihood ratio of a submodel, its law, and a generic QMD criterion

For a submodel `p : VdVPath` the likelihood ratio at the observation is
`lr_t = p.dens_t(Y, Δ, Z) / coxDens(Y, Δ, Z)`. The curve `t ↦ lr_t(X) · P`
(`QMDPath.densityCurve P lr ε`) is a curve of PROBABILITY measures, and the law of the
observation under it is van der Vaart's law at the submodel's parameters
(`VdVModel.lintegral_densityCurve`), provided the submodel is dominated by the truth
(`coxDens = 0 ⇒ p.dens_t = 0`). The StatLean complement's dominated QMD criterion
(`QMDPath.exists_qmdPath_of_dominated_sqrt_deriv_score`) then turns a bound
`c ≤ lr_t`, `|∂_t lr_t| ≤ H ∈ L²(P)` on `|t| < ε` into a `QMDPath` whose score is the pointwise
derivative of the log-density (`VdVModel.exists_qmdPath_of_lr_along`). -/

section Ratio

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K : ℝ}
  {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

namespace VdVPath

theorem dens_zero (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) : p.dens Λ 0 = coxDens Λ μ θ f := by
  funext y d z
  rw [VdVPath.dens, p.θ_zero, p.lam_zero, p.f_zero, p.pZ_zero]
  rfl

theorem dens_nonneg (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) {t : ℝ} (ht : |t| < p.ε)
    (y d z : ℝ) : 0 ≤ p.dens Λ t y d z := by
  obtain ⟨_, hl0⟩ := p.lam_valid t ht
  obtain ⟨_, hf0, -, -⟩ := p.f_valid t ht
  obtain ⟨_, hp0, -⟩ := p.pZ_valid t ht
  unfold VdVPath.dens vdvDens
  split_ifs
  · exact mul_nonneg (mul_nonneg (mul_nonneg (mul_nonneg (Real.exp_pos _).le (hl0 y))
      (Real.exp_pos _).le) (censTail_nonneg hf0 y z)) (hp0 z)
  · exact mul_nonneg (mul_nonneg (Real.exp_pos _).le (hf0 y z)) (hp0 z)

theorem measurable_dens (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) [SFinite Λ] [SFinite μ]
    {t : ℝ} (ht : |t| < p.ε) :
    Measurable (fun q : ℝ × ℝ × ℝ => p.dens Λ t q.1 q.2.1 q.2.2) := by
  obtain ⟨⟨hlm, -⟩, -⟩ := p.lam_valid t ht
  obtain ⟨hfm, -, -, -⟩ := p.f_valid t ht
  obtain ⟨hpm, -, -⟩ := p.pZ_valid t ht
  have hE : Measurable (fun q : ℝ × ℝ × ℝ => Real.exp (p.θt t * q.2.2)) :=
    (measurable_const.mul (measurable_snd.comp measurable_snd)).exp
  have hL : Measurable (fun q : ℝ × ℝ × ℝ => cum Λ (p.lamt t) q.1) := by
    have := measurable_cum Λ (k := fun s _ => p.lamt t s) (hlm.comp measurable_fst)
    exact this.comp (measurable_fst.prodMk measurable_fst)
  have hS : Measurable (fun q : ℝ × ℝ × ℝ => censTail μ (p.ft t) q.1 q.2.2) :=
    (measurable_censTail hfm).comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
  have hF : Measurable (fun q : ℝ × ℝ × ℝ => p.ft t q.1 q.2.2) :=
    hfm.comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
  have hpz : Measurable (fun q : ℝ × ℝ × ℝ => p.pZt t q.2.2) :=
    hpm.comp (measurable_snd.comp measurable_snd)
  have hl : Measurable (fun q : ℝ × ℝ × ℝ => p.lamt t q.1) := hlm.comp measurable_fst
  change Measurable fun q : ℝ × ℝ × ℝ => vdvDens (p.θt t) (p.lamt t)
    (fun y => cum Λ (p.lamt t) y) (censTail μ (p.ft t)) (p.ft t) (p.pZt t) q.1 q.2.1 q.2.2
  unfold vdvDens
  exact (Measurable.ite (measurableSet_eq_fun (measurable_fst.comp measurable_snd)
    measurable_const) (((hE.mul hl).mul (hE.mul hL).neg.exp).mul hS)
    ((hE.mul hL).neg.exp.mul hF)).mul hpz

/-- **The likelihood ratio of the submodel at `t` against the truth**, at an observation. -/
def lr (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) (t y d z : ℝ) : ℝ :=
  p.dens Λ t y d z / coxDens Λ μ θ f y d z

theorem lr_nonneg (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) {t : ℝ} (ht : |t| < p.ε)
    (hf0 : ∀ v z, 0 ≤ f v z) (y d z : ℝ) : 0 ≤ p.lr Λ t y d z :=
  div_nonneg (p.dens_nonneg Λ ht y d z) (coxDens_nonneg Λ θ hf0 y d z)

theorem measurable_lr (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) [SFinite Λ] [SFinite μ]
    {t : ℝ} (ht : |t| < p.ε) (hfm : Measurable (Function.uncurry f)) :
    Measurable (fun q : ℝ × ℝ × ℝ => p.lr Λ t q.1 q.2.1 q.2.2) :=
  (p.measurable_dens Λ ht).div (measurable_coxDens Λ θ hfm)

theorem lr_zero (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) {y d z : ℝ}
    (hpos : 0 < coxDens Λ μ θ f y d z) : p.lr Λ 0 y d z = 1 := by
  rw [lr, p.dens_zero]
  exact div_self hpos.ne'

/-- `p.dens_t = lr_t · coxDens` where `coxDens > 0`. -/
theorem dens_eq_lr_mul (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) {t y d z : ℝ}
    (hpos : 0 < coxDens Λ μ θ f y d z) : p.dens Λ t y d z = p.lr Λ t y d z * coxDens Λ μ θ f y d z := by
  rw [lr, div_mul_cancel₀ _ hpos.ne']

/-- **The submodel's density integrates to `p_{Z,t}(z)`** given `Z = z` (`vdvDens_mass`). -/
theorem mass (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) [IsFiniteMeasure Λ] [IsFiniteMeasure μ]
    (hΛ : ∀ t, Λ {t} = 0) {t : ℝ} (ht : |t| < p.ε) (z : ℝ) :
    ∫⁻ y, ENNReal.ofReal (p.dens Λ t y 1 z) ∂Λ + ∫⁻ y, ENNReal.ofReal (p.dens Λ t y 0 z) ∂μ
      = ENNReal.ofReal (p.pZt t z) :=
  vdvDens_mass Λ hΛ (p.θt t) (p.lam_valid t ht).1 (p.lam_valid t ht).2 (p.f_valid t ht).1
    (p.f_valid t ht).2.1 (p.f_valid t ht).2.2.1 (p.f_valid t ht).2.2.2 (p.pZt t)
    ((p.pZ_valid t ht).2.1 z)

/-- A submodel is DOMINATED BY THE TRUTH at `t` if its density vanishes where `coxDens` does
(it suffices that `1 − F_{C|Z,t}` and `f_{C|Z,t}` vanish where those of the truth do). -/
theorem dens_eq_zero_of (p : VdVPath P Z θ μ f) (Λ : Measure ℝ) {t y d z : ℝ}
    (hS : censTail μ f y z = 0 → censTail μ (p.ft t) y z = 0)
    (hf : f y z = 0 → p.ft t y z = 0) (h0 : coxDens Λ μ θ f y d z = 0) :
    p.dens Λ t y d z = 0 := by
  unfold coxDens vdvDens at h0
  unfold VdVPath.dens vdvDens
  split_ifs with hd
  · rw [if_pos hd, mul_one] at h0
    have hS0 : censTail μ f y z = 0 := by
      rcases mul_eq_zero.mp h0 with h | h
      · exfalso
        exact (mul_pos (mul_pos (Real.exp_pos _) one_pos) (Real.exp_pos _)).ne' h
      · exact h
    rw [hS hS0, mul_zero, zero_mul]
  · rw [if_neg hd, mul_one] at h0
    have hf0 : f y z = 0 := by
      rcases mul_eq_zero.mp h0 with h | h
      · exact absurd h (Real.exp_pos _).ne'
      · exact h
    rw [hf hf0, mul_zero, zero_mul]

end VdVPath

/-- `x` is the score, in StatLean's sense of differentiability in quadratic mean, of a submodel
of van der Vaart's model through `P`: a `QMDPath` with score `x` whose curve is, for `|t| < ε`,
the law with van der Vaart's density at the submodel's parameters at `t`; and `x` is also the
pointwise derivative at `t = 0` of the log-density along the same submodel. -/
def IsQMDModelScore (P : Measure Ω) [IsProbabilityMeasure P] (Y D Z : Ω → ℝ) (θ : ℝ)
    (Λ μ : Measure ℝ) (f : ℝ → ℝ → ℝ) (x : ↥(L2ZeroMean P)) : Prop :=
  ∃ (p : VdVPath P Z θ μ f) (ε : ℝ) (γ : QMDPath.QMDPath P), 0 < ε ∧ γ.score = x ∧
    γ.dominating = P ∧
    (∀ t, |t| < ε → ∀ g : ℝ → ℝ → ℝ → ℝ≥0∞,
      Measurable (fun q : ℝ × ℝ × ℝ => g q.1 q.2.1 q.2.2) →
      ∫⁻ ω, g (Y ω) (D ω) (Z ω) ∂(γ.curve t)
        = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (p.dens Λ t y 1 (Z ω)) * g y 1 (Z ω) ∂Λ
            + ∫⁻ y, ENNReal.ofReal (p.dens Λ t y 0 (Z ω)) * g y 0 (Z ω) ∂μ) ∂P) ∧
    ∀ᵐ ω ∂P, HasDerivAt (fun t => Real.log (p.dens Λ t (Y ω) (D ω) (Z ω))) ((x : Ω → ℝ) ω) 0

/-- `IsQMDModelScore` along a submodel whose regression coefficient moves as `θt`: the θ-shift
has `θt = θ + t`, the nuisance submodels `θt = θ`, so the derivative of `θ` along them is `1` and
`0` -- what the θ-coordinate the certificate specifies on the generators says. -/
def IsQMDModelScoreAlong (P : Measure Ω) [IsProbabilityMeasure P] (Y D Z : Ω → ℝ) (θ : ℝ)
    (Λ μ : Measure ℝ) (f : ℝ → ℝ → ℝ) (θt : ℝ → ℝ) (x : ↥(L2ZeroMean P)) : Prop :=
  ∃ (p : VdVPath P Z θ μ f) (ε : ℝ) (γ : QMDPath.QMDPath P), p.θt = θt ∧ 0 < ε ∧
    γ.score = x ∧ γ.dominating = P ∧
    (∀ t, |t| < ε → ∀ g : ℝ → ℝ → ℝ → ℝ≥0∞,
      Measurable (fun q : ℝ × ℝ × ℝ => g q.1 q.2.1 q.2.2) →
      ∫⁻ ω, g (Y ω) (D ω) (Z ω) ∂(γ.curve t)
        = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (p.dens Λ t y 1 (Z ω)) * g y 1 (Z ω) ∂Λ
            + ∫⁻ y, ENNReal.ofReal (p.dens Λ t y 0 (Z ω)) * g y 0 (Z ω) ∂μ) ∂P) ∧
    ∀ᵐ ω ∂P, HasDerivAt (fun t => Real.log (p.dens Λ t (Y ω) (D ω) (Z ω))) ((x : Ω → ℝ) ω) 0

theorem IsQMDModelScoreAlong.isQMDModelScore [IsProbabilityMeasure P] {θt : ℝ → ℝ}
    {x : ↥(L2ZeroMean P)} (h : IsQMDModelScoreAlong P Y D Z θ Λ μ f θt x) :
    IsQMDModelScore P Y D Z θ Λ μ f x := by
  obtain ⟨p, ε, γ, -, h⟩ := h
  exact ⟨p, ε, γ, h⟩

namespace VdVModel

/-- The law of the observation reweighted by the likelihood ratio is van der Vaart's law at the
submodel's parameters (for a submodel dominated by the truth). -/
theorem lintegral_lr_mul (hV : VdVModel P Y D Z θ K Λ μ f) (p : VdVPath P Z θ μ f) {t : ℝ}
    (ht : |t| < p.ε) (hac : ∀ y d z, coxDens Λ μ θ f y d z = 0 → p.dens Λ t y d z = 0)
    (g : ℝ → ℝ → ℝ → ℝ≥0∞) (hg : Measurable fun q : ℝ × ℝ × ℝ => g q.1 q.2.1 q.2.2) :
    ∫⁻ ω, ENNReal.ofReal (p.lr Λ t (Y ω) (D ω) (Z ω)) * g (Y ω) (D ω) (Z ω) ∂P
      = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (p.dens Λ t y 1 (Z ω)) * g y 1 (Z ω) ∂Λ
          + ∫⁻ y, ENNReal.ofReal (p.dens Λ t y 0 (Z ω)) * g y 0 (Z ω) ∂μ) ∂P := by
  haveI := hV.Λ_finite
  haveI := hV.μ_finite
  have hlrm := p.measurable_lr Λ ht hV.f_meas
  rw [hV.density (fun y d z => ENNReal.ofReal (p.lr Λ t y d z) * g y d z)
    ((ENNReal.measurable_ofReal.comp hlrm).mul hg)]
  have key : ∀ y d z, ENNReal.ofReal (coxDens Λ μ θ f y d z)
      * (ENNReal.ofReal (p.lr Λ t y d z) * g y d z)
      = ENNReal.ofReal (p.dens Λ t y d z) * g y d z := by
    intro y d z
    rcases (coxDens_nonneg Λ θ hV.f_nonneg y d z (μ := μ)).lt_or_eq with hpos | hzero
    · rw [← mul_assoc, ← ENNReal.ofReal_mul hpos.le, p.dens_eq_lr_mul Λ hpos, mul_comm
        (coxDens Λ μ θ f y d z)]
    · rw [← hzero, ENNReal.ofReal_zero, zero_mul, hac y d z hzero.symm, ENNReal.ofReal_zero,
        zero_mul]
  simp only [key]

/-- The reweighted law is a probability law. -/
theorem lintegral_lr (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (p : VdVPath P Z θ μ f) {t : ℝ} (ht : |t| < p.ε)
    (hac : ∀ y d z, coxDens Λ μ θ f y d z = 0 → p.dens Λ t y d z = 0) :
    ∫⁻ ω, ENNReal.ofReal (p.lr Λ t (Y ω) (D ω) (Z ω)) ∂P = 1 := by
  haveI := hV.Λ_finite
  haveI := hV.μ_finite
  have e := hV.lintegral_lr_mul p ht hac (fun _ _ _ => 1) measurable_const
  simp only [mul_one] at e
  rw [e, lintegral_congr fun ω => p.mass Λ hV.Λ_noAtoms ht (Z ω)]
  obtain ⟨-, hp0, hp1⟩ := p.pZ_valid t ht
  have hint : Integrable (fun ω => p.pZt t (Z ω)) P :=
    Integrable.of_integral_ne_zero (by rw [hp1]; exact one_ne_zero)
  rw [← ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall fun ω => hp0 _),
    hp1, ENNReal.ofReal_one]

/-- **The law along the submodel.** For `|t| < ε ≤ p.ε`, the law of `X = (Y, Δ, Z)` under the
curve `QMDPath.densityCurve P lr ε` at `t` has van der Vaart's density at the submodel's
parameters at `t`. -/
theorem lintegral_densityCurve (hV : VdVModel P Y D Z θ K Λ μ f) (p : VdVPath P Z θ μ f)
    {ε t : ℝ} (hεp : ε ≤ p.ε) (ht : |t| < ε)
    (hac : ∀ y d z, coxDens Λ μ θ f y d z = 0 → p.dens Λ t y d z = 0)
    (g : ℝ → ℝ → ℝ → ℝ≥0∞) (hg : Measurable fun q : ℝ × ℝ × ℝ => g q.1 q.2.1 q.2.2) :
    ∫⁻ ω, g (Y ω) (D ω) (Z ω)
        ∂(QMDPath.densityCurve P (fun t ω => p.lr Λ t (Y ω) (D ω) (Z ω)) ε t)
      = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (p.dens Λ t y 1 (Z ω)) * g y 1 (Z ω) ∂Λ
          + ∫⁻ y, ENNReal.ofReal (p.dens Λ t y 0 (Z ω)) * g y 0 (Z ω) ∂μ) ∂P := by
  haveI := hV.Λ_finite
  haveI := hV.μ_finite
  have hpt : |t| < p.ε := ht.trans_le hεp
  have hXm : Measurable fun ω => (Y ω, D ω, Z ω) := hV.Y_meas.prodMk (hV.D_meas.prodMk hV.Z_meas)
  have hm : Measurable fun ω => ENNReal.ofReal (p.lr Λ t (Y ω) (D ω) (Z ω)) :=
    ENNReal.measurable_ofReal.comp ((p.measurable_lr Λ hpt hV.f_meas).comp hXm)
  have hgm : Measurable fun ω => g (Y ω) (D ω) (Z ω) := hg.comp hXm
  rw [QMDPath.densityCurve_of_abs_lt P _ ht, lintegral_withDensity_eq_lintegral_mul P hm hgm]
  exact hV.lintegral_lr_mul p hpt hac g hg

/-- **Generic QMD criterion for a submodel of van der Vaart's model.** If, almost surely, for
`|t| < ε` the likelihood ratio has derivative `R' t` with `c ≤ lr_t` and `|R' t| ≤ H ∈ L²(P)`,
and `x` is the pointwise derivative at `0` of the log-density along the submodel, then the
reweighted curve is a `QMDPath` through `P` with score `x` (and it is the submodel's law,
`lintegral_densityCurve`). -/
theorem exists_qmdPath_of_lr_along (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (p : VdVPath P Z θ μ f)
    (hac : ∀ t, |t| < p.ε → ∀ y d z, coxDens Λ μ θ f y d z = 0 → p.dens Λ t y d z = 0)
    {ε : ℝ} (hε : 0 < ε) (hεp : ε ≤ p.ε) {R' : ℝ → Ω → ℝ} {H : Ω → ℝ} (hH : MemLp H 2 P)
    {c : ℝ} (hc : 0 < c)
    (hR : ∀ᵐ ω ∂P, ∀ t, |t| < ε →
      HasDerivAt (fun u => p.lr Λ u (Y ω) (D ω) (Z ω)) (R' t ω) t ∧
        c ≤ p.lr Λ t (Y ω) (D ω) (Z ω) ∧ |R' t ω| ≤ H ω)
    (x : ↥(L2ZeroMean P))
    (hx : ∀ᵐ ω ∂P, HasDerivAt (fun t => Real.log (p.dens Λ t (Y ω) (D ω) (Z ω)))
      ((x : Ω → ℝ) ω) 0) :
    IsQMDModelScoreAlong P Y D Z θ Λ μ f p.θt x := by
  haveI := hV.Λ_finite
  haveI := hV.μ_finite
  have hXm : Measurable fun ω => (Y ω, D ω, Z ω) := hV.Y_meas.prodMk (hV.D_meas.prodMk hV.Z_meas)
  have hlt : ∀ t, |t| < ε → |t| < p.ε := fun t ht => ht.trans_le hεp
  have hP1 : (P.withDensity fun ω => ENNReal.ofReal (p.lr Λ 0 (Y ω) (D ω) (Z ω))) = P := by
    calc (P.withDensity fun ω => ENNReal.ofReal (p.lr Λ 0 (Y ω) (D ω) (Z ω)))
        = P.withDensity 1 := by
          refine withDensity_congr_ae ?_
          filter_upwards [hV.ae_coxDens_pos] with ω hω
          simp only [p.lr_zero Λ hω, ENNReal.ofReal_one, Pi.one_apply]
      _ = P := withDensity_one
  have hderiv : ∀ᵐ ω ∂P, ∀ t, |t| < ε →
      HasDerivAt (fun u => √(p.lr Λ u (Y ω) (D ω) (Z ω)))
        (R' t ω / (2 * √(p.lr Λ t (Y ω) (D ω) (Z ω)))) t ∧
      |R' t ω / (2 * √(p.lr Λ t (Y ω) (D ω) (Z ω)))| ≤ H ω / (2 * √c) := by
    filter_upwards [hR] with ω hω t ht
    obtain ⟨hd, hcl, hb⟩ := hω t ht
    have hpos : 0 < p.lr Λ t (Y ω) (D ω) (Z ω) := hc.trans_le hcl
    have hsc : 0 < √c := Real.sqrt_pos.2 hc
    have hsl : √c ≤ √(p.lr Λ t (Y ω) (D ω) (Z ω)) := Real.sqrt_le_sqrt hcl
    have hsl0 : 0 < √(p.lr Λ t (Y ω) (D ω) (Z ω)) := Real.sqrt_pos.2 hpos
    refine ⟨hd.sqrt hpos.ne', ?_⟩
    rw [abs_div, abs_of_pos (by linarith : (0 : ℝ) < 2 * √(p.lr Λ t (Y ω) (D ω) (Z ω)))]
    exact div_le_div₀ ((abs_nonneg _).trans hb) hb (by linarith) (by linarith)
  have hlog : ∀ᵐ ω ∂P, HasDerivAt (fun t => Real.log (p.lr Λ t (Y ω) (D ω) (Z ω)))
      ((x : Ω → ℝ) ω) 0 := by
    filter_upwards [hx, hR, hV.ae_coxDens_pos] with ω h hω hpos
    have hev : (fun t => Real.log (p.dens Λ t (Y ω) (D ω) (Z ω))
        - Real.log (coxDens Λ μ θ f (Y ω) (D ω) (Z ω)))
          =ᶠ[𝓝 0] fun t => Real.log (p.lr Λ t (Y ω) (D ω) (Z ω)) := by
      filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hε] with t ht
      have ht' : |t| < ε := by rwa [Metric.mem_ball, Real.dist_eq, sub_zero] at ht
      have hl : 0 < p.lr Λ t (Y ω) (D ω) (Z ω) := hc.trans_le (hω t ht').2.1
      rw [p.dens_eq_lr_mul Λ hpos, Real.log_mul hl.ne' hpos.ne']
      ring
    exact (h.sub_const _).congr_of_eventuallyEq hev.symm
  obtain ⟨γ, hγc, hγd, hγs⟩ := QMDPath.exists_qmdPath_of_dominated_sqrt_deriv_score P
    (fun t ω => p.lr Λ t (Y ω) (D ω) (Z ω)) hε
    (fun t ht => (p.measurable_lr Λ (hlt t ht) hV.f_meas).comp hXm)
    (fun t ht ω => p.lr_nonneg Λ (hlt t ht) hV.f_nonneg _ _ _)
    (fun t ht => hV.lintegral_lr p (hlt t ht) (hac t (hlt t ht))) hP1
    (by simpa only [div_eq_mul_inv] using hH.mul_const (2 * √c)⁻¹) hderiv x hlog
  refine ⟨p, ε, γ, rfl, hε, hγs, hγd, fun t ht g hg => ?_, hx⟩
  rw [hγc]
  exact hV.lintegral_densityCurve p hεp ht (hac t (hlt t ht)) g hg

end VdVModel

end Ratio

/-! ## §16 The four path families are differentiable in quadratic mean, in StatLean's sense

For each generator family the likelihood ratio along the submodel of §12 is written in closed
form at the observation, bounded below on a neighbourhood of `t = 0`, and its `t`-derivative is
dominated by an `L²(P)` envelope; `VdVModel.exists_qmdPath_of_lr_along` then gives a `QMDPath` whose
score is the generator (`IsQMDModelScore`). Only `VdVModel` is used: the bounds hold `P`-a.s.
(`D_bin`, `Z_bdd`, `ae_coxDens_pos`), and for the censoring family the envelope is
`c · (1 + Γ_Z(Y))`, square integrable by `E[Γ_Z(Y)²] ≤ 2` (derived, §11). -/

section Families

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K : ℝ}
  {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

theorem exp_mul_le_of_abs_le {a A z K : ℝ} (ha : |a| ≤ A) (hz : |z| ≤ K) :
    Real.exp (a * z) ≤ Real.exp (A * K) := by
  apply Real.exp_le_exp.mpr
  calc a * z ≤ |a * z| := le_abs_self _
    _ = |a| * |z| := abs_mul _ _
    _ ≤ A * K := mul_le_mul ha hz (abs_nonneg _) ((abs_nonneg _).trans ha)

theorem abs_D_le_one {d : ℝ} (hd : d = 0 ∨ d = 1) : |d| ≤ 1 := by
  rcases hd with rfl | rfl <;> norm_num

/-- The likelihood ratio of the θ-shift, `t ↦ exp(d t z − (e^{(θ+t)z} − e^{θz}) Λ(y))`, and its
derivative. -/
theorem hasDerivAt_thetaRatio (d z L θ t : ℝ) :
    HasDerivAt (fun u => Real.exp (d * u * z - (Real.exp ((θ + u) * z) - Real.exp (θ * z)) * L))
      (Real.exp (d * t * z - (Real.exp ((θ + t) * z) - Real.exp (θ * z)) * L)
        * (d * z - Real.exp ((θ + t) * z) * z * L)) t := by
  have h1 : HasDerivAt (fun u => d * u * z) (d * z) t := by
    simpa using ((hasDerivAt_id t).const_mul d).mul_const z
  have h2 : HasDerivAt (fun u => Real.exp ((θ + u) * z)) (Real.exp ((θ + t) * z) * z) t := by
    simpa using (((hasDerivAt_id t).const_add θ).mul_const z).exp
  have h4 : HasDerivAt (fun u => d * u * z - (Real.exp ((θ + u) * z) - Real.exp (θ * z)) * L)
      (d * z - Real.exp ((θ + t) * z) * z * L) t :=
    h1.sub ((h2.sub_const (Real.exp (θ * z))).mul_const L)
  exact h4.exp

/-- Bounds for the θ-shift ratio on `|t| < 1`. -/
theorem thetaRatio_bounds {d z L θ t K Lm : ℝ} (hd : |d| ≤ 1) (hz : |z| ≤ K) (hL0 : 0 ≤ L)
    (hL : L ≤ Lm) (ht : |t| < 1) :
    Real.exp (-(K + Real.exp ((|θ| + 1) * K) * Lm))
        ≤ Real.exp (d * t * z - (Real.exp ((θ + t) * z) - Real.exp (θ * z)) * L) ∧
      |Real.exp (d * t * z - (Real.exp ((θ + t) * z) - Real.exp (θ * z)) * L)
        * (d * z - Real.exp ((θ + t) * z) * z * L)|
        ≤ Real.exp (K + Real.exp ((|θ| + 1) * K) * Lm)
          * (K + Real.exp ((|θ| + 1) * K) * K * Lm) := by
  have hK : 0 ≤ K := (abs_nonneg z).trans hz
  obtain ⟨M, hM⟩ : ∃ M, M = Real.exp ((|θ| + 1) * K) := ⟨_, rfl⟩
  rw [← hM]
  have hθt : |θ + t| ≤ |θ| + 1 := (abs_add_le θ t).trans (by linarith)
  have hθ : |θ| ≤ |θ| + 1 := by linarith
  have hE1 : Real.exp ((θ + t) * z) ≤ M := by rw [hM]; exact exp_mul_le_of_abs_le hθt hz
  have hE0 : Real.exp (θ * z) ≤ M := by rw [hM]; exact exp_mul_le_of_abs_le hθ hz
  have hE1p := Real.exp_pos ((θ + t) * z)
  have hE0p := Real.exp_pos (θ * z)
  have hdtz : |d * t * z| ≤ K := by
    rw [abs_mul, abs_mul]
    calc |d| * |t| * |z| ≤ 1 * 1 * K :=
          mul_le_mul (mul_le_mul hd ht.le (abs_nonneg _) zero_le_one) hz (abs_nonneg _)
            (by norm_num)
      _ = K := by ring
  have hdiff : |Real.exp ((θ + t) * z) - Real.exp (θ * z)| ≤ M := by
    rw [abs_le]; constructor <;> linarith
  have hLm : 0 ≤ Lm := hL0.trans hL
  have hprod : |(Real.exp ((θ + t) * z) - Real.exp (θ * z)) * L| ≤ M * Lm := by
    rw [abs_mul, abs_of_nonneg hL0]
    exact mul_le_mul hdiff hL hL0 ((abs_nonneg _).trans hdiff)
  have hEx : |d * t * z - (Real.exp ((θ + t) * z) - Real.exp (θ * z)) * L| ≤ K + M * Lm :=
    (abs_sub _ _).trans (add_le_add hdtz hprod)
  have hlo := (abs_le.mp hEx).1
  have hhi := (abs_le.mp hEx).2
  refine ⟨Real.exp_le_exp.mpr hlo, ?_⟩
  rw [abs_mul, abs_of_pos (Real.exp_pos _)]
  have hder : |d * z - Real.exp ((θ + t) * z) * z * L| ≤ K + M * K * Lm := by
    have h1 : |d * z| ≤ K := by
      rw [abs_mul]
      calc |d| * |z| ≤ 1 * K := mul_le_mul hd hz (abs_nonneg _) zero_le_one
        _ = K := one_mul K
    have h2 : |Real.exp ((θ + t) * z) * z * L| ≤ M * K * Lm := by
      rw [abs_mul, abs_mul, abs_of_pos hE1p, abs_of_nonneg hL0]
      exact mul_le_mul (mul_le_mul hE1 hz (abs_nonneg _) ((Real.exp_pos _).le.trans hE1)) hL hL0
        (mul_nonneg ((Real.exp_pos _).le.trans hE1) hK)
    exact (abs_sub _ _).trans (add_le_add h1 h2)
  exact mul_le_mul (Real.exp_le_exp.mpr hhi) hder (abs_nonneg _) (Real.exp_pos _).le

namespace VdVModel

/-- The θ-shift submodel `θ_t = θ + t` (all other parameters fixed). -/
def thetaPath (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    VdVPath P Z θ μ f where
  θt := fun t => θ + t
  lamt := fun _ _ => 1
  ft := fun _ => f
  pZt := fun _ _ => 1
  ε := 1
  ε_pos := one_pos
  θ_zero := add_zero θ
  lam_zero := rfl
  f_zero := rfl
  pZ_zero := rfl
  lam_valid := fun _ _ => ⟨IsBM.const 1, fun _ => zero_le_one⟩
  f_valid := fun _ _ => hV.f_valid'
  pZ_valid := fun _ _ => VdVModel.one_pZ_valid Z

/-- The likelihood ratio of the θ-shift in closed form (where the density is positive). -/
theorem thetaPath_lr (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] {y d z : ℝ}
    (hd : d = 0 ∨ d = 1) (hpos : 0 < coxDens Λ μ θ f y d z) (t : ℝ) :
    hV.thetaPath.lr Λ t y d z
      = Real.exp (d * t * z - (Real.exp ((θ + t) * z) - Real.exp (θ * z)) * cumLam Λ y) := by
  have hL : cum Λ (fun _ => (1 : ℝ)) y = cumLam Λ y := rfl
  rw [VdVPath.lr, div_eq_iff hpos.ne']
  rcases hd with rfl | rfl
  · change vdvDens (θ + t) (fun _ => 1) (fun y => cum Λ (fun _ => 1) y) (censTail μ f) f
      (fun _ => 1) y 0 z = _
    have h0 : Real.exp (0 * t * z - (Real.exp ((θ + t) * z) - Real.exp (θ * z)) * cumLam Λ y)
        * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))
        = Real.exp (-(Real.exp ((θ + t) * z) * cumLam Λ y)) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [vdvDens_zero, coxDens_zero_eq, hL]
    linear_combination (-(f y z)) * h0
  · change vdvDens (θ + t) (fun _ => 1) (fun y => cum Λ (fun _ => 1) y) (censTail μ f) f
      (fun _ => 1) y 1 z = _
    have h1 : Real.exp (1 * t * z - (Real.exp ((θ + t) * z) - Real.exp (θ * z)) * cumLam Λ y)
        * Real.exp (θ * z) * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))
        = Real.exp ((θ + t) * z) * Real.exp (-(Real.exp ((θ + t) * z) * cumLam Λ y)) := by
      rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
    rw [vdvDens_one, coxDens_one_eq, hL]
    linear_combination (-(censTail μ f y z)) * h1

/-- **The θ-score is the score of a QMD submodel** (the θ-shift), in StatLean's sense. -/
theorem thetaGen_isQMDAlong (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    IsQMDModelScoreAlong P Y D Z θ Λ μ f (fun t => θ + t) hV.toCoxScoreLaw.thetaGen := by
  haveI := hV.Λ_finite
  have hK : 0 ≤ K := hV.K_nonneg
  refine hV.exists_qmdPath_of_lr_along hV.thetaPath
    (fun t _ y d z h0 => hV.thetaPath.dens_eq_zero_of Λ (fun h => h) (fun h => h) h0)
    one_pos le_rfl
    (R' := fun t ω => Real.exp (D ω * t * Z ω
        - (Real.exp ((θ + t) * Z ω) - Real.exp (θ * Z ω)) * cumLam Λ (Y ω))
      * (D ω * Z ω - Real.exp ((θ + t) * Z ω) * Z ω * cumLam Λ (Y ω)))
    (H := fun _ => Real.exp (K + Real.exp ((|θ| + 1) * K) * Λ.real Set.univ)
      * (K + Real.exp ((|θ| + 1) * K) * K * Λ.real Set.univ))
    (memLp_const _) (Real.exp_pos (-(K + Real.exp ((|θ| + 1) * K) * Λ.real Set.univ)))
    ?_ hV.toCoxScoreLaw.thetaGen ?_
  · filter_upwards [hV.ae_coxDens_pos, hV.D_bin, hV.Z_bdd] with ω hpos hd hz t ht
    have hfun : (fun u => hV.thetaPath.lr Λ u (Y ω) (D ω) (Z ω)) = fun u => Real.exp (D ω * u * Z ω
        - (Real.exp ((θ + u) * Z ω) - Real.exp (θ * Z ω)) * cumLam Λ (Y ω)) :=
      funext fun u => hV.thetaPath_lr hd hpos u
    have hb := thetaRatio_bounds (θ := θ) (abs_D_le_one hd) hz (cumLam_nonneg Λ (Y ω))
      (cumLam_le Λ (Y ω)) ht
    refine ⟨?_, ?_, hb.2⟩
    · rw [hfun]
      exact hasDerivAt_thetaRatio _ _ _ θ t
    · rw [hV.thetaPath_lr hd hpos t]
      exact hb.1
  · have hs := CandidateIF.coeFn_toL2ZeroMean (hV.toCoxScoreLaw.martC (fun _ z => z) (mart_id K))
    filter_upwards [hs, hV.ae_coxDens_pos, hV.D_bin, hV.modD_ae_eq, hV.modZ_ae_eq]
      with ω h hpos hd h1 h2
    change HasDerivAt _ ((((hV.toCoxScoreLaw.martC (fun _ z => z) (mart_id K)).toL2ZeroMean :
      Lp ℝ 2 P) : Ω → ℝ) ω) 0
    rw [h]
    change HasDerivAt _ (martFun Λ θ (fun _ z => z) (Y ω) (modD D Z K ω) (modZ D Z K ω)) 0
    rw [h1, h2]
    exact score_theta Λ μ θ f hd hpos

end VdVModel

/-- The likelihood ratio of the baseline-hazard path, `t ↦ (1 + d t a(y)) e^{−e^{θz} t A(y)}`,
and its derivative. -/
theorem hasDerivAt_baselineRatio (d a E A t : ℝ) :
    HasDerivAt (fun u => (1 + d * u * a) * Real.exp (-(E * (u * A))))
      (Real.exp (-(E * (t * A))) * (d * a - (1 + d * t * a) * (E * A))) t := by
  have h1 : HasDerivAt (fun u => 1 + d * u * a) (d * a) t := by
    simpa using (((hasDerivAt_id t).const_mul d).mul_const a).const_add 1
  have h2 : HasDerivAt (fun u => Real.exp (-(E * (u * A))))
      (Real.exp (-(E * (t * A))) * (-(E * A))) t := by
    simpa using ((((hasDerivAt_id t).mul_const A).const_mul E).neg).exp
  exact (h1.mul h2).congr_deriv (by ring)

/-- Bounds for the baseline-hazard ratio on `|t| ≤ 1/2`, `|t a| ≤ 1/2`. -/
theorem baselineRatio_bounds {d a E A t Ca B : ℝ} (hd : |d| ≤ 1) (ha : |a| ≤ Ca)
    (hta : |t * a| ≤ 1 / 2) (hEA : |E * (t * A)| ≤ B) (hEAb : |E * A| ≤ B) :
    1 / 2 * Real.exp (-B) ≤ (1 + d * t * a) * Real.exp (-(E * (t * A))) ∧
      |Real.exp (-(E * (t * A))) * (d * a - (1 + d * t * a) * (E * A))|
        ≤ Real.exp B * (Ca + 3 / 2 * B) := by
  have hdta : |d * t * a| ≤ 1 / 2 := by
    rw [mul_assoc, abs_mul]
    calc |d| * |t * a| ≤ 1 * (1 / 2) := mul_le_mul hd hta (abs_nonneg _) zero_le_one
      _ = 1 / 2 := one_mul _
  have hlo := (abs_le.mp hdta).1
  have hhi := (abs_le.mp hdta).2
  have hB : 0 ≤ B := (abs_nonneg _).trans hEA
  have hx1 : Real.exp (-B) ≤ Real.exp (-(E * (t * A))) :=
    Real.exp_le_exp.mpr (neg_le_neg ((le_abs_self _).trans hEA))
  have hx2 : Real.exp (-(E * (t * A))) ≤ Real.exp B :=
    Real.exp_le_exp.mpr ((neg_le_abs _).trans hEA)
  refine ⟨?_, ?_⟩
  · exact mul_le_mul (by linarith) hx1 (Real.exp_pos _).le (by linarith)
  · rw [abs_mul, abs_of_pos (Real.exp_pos _)]
    have hda : |d * a| ≤ Ca := by
      rw [abs_mul]
      calc |d| * |a| ≤ 1 * Ca := mul_le_mul hd ha (abs_nonneg _) zero_le_one
        _ = Ca := one_mul _
    have h2 : |(1 + d * t * a) * (E * A)| ≤ 3 / 2 * B := by
      rw [abs_mul, abs_of_pos (by linarith : (0 : ℝ) < 1 + d * t * a)]
      exact mul_le_mul (by linarith) hEAb (abs_nonneg _) (by norm_num)
    exact mul_le_mul hx2 ((abs_sub _ _).trans (add_le_add hda h2)) (abs_nonneg _)
      (Real.exp_pos _).le

namespace VdVModel

/-- The baseline-hazard submodel `dΛ_t = (1 + t a) dΛ` (`a` bounded by `Ca`). -/
def baselinePath (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] {a : ℝ → ℝ}
    (ham : Measurable a) {Ca : ℝ} (hCa : ∀ s, |a s| ≤ Ca) : VdVPath P Z θ μ f where
  θt := fun _ => θ
  lamt := fun t s => 1 + t * a s
  ft := fun _ => f
  pZt := fun _ _ => 1
  ε := 1 / (Ca + 1)
  ε_pos := div_pos one_pos (by linarith [(abs_nonneg (a 0)).trans (hCa 0)])
  θ_zero := rfl
  lam_zero := by funext s; simp
  f_zero := rfl
  pZ_zero := rfl
  lam_valid := fun t ht => by
    have hCa0 : 0 ≤ Ca := (abs_nonneg _).trans (hCa 0)
    have hpos : 0 < Ca + 1 := by linarith
    have hta : ∀ s, |t * a s| ≤ Ca / (Ca + 1) := fun s => by
      rw [abs_mul]
      calc |t| * |a s| ≤ (1 / (Ca + 1)) * Ca :=
            mul_le_mul ht.le (hCa s) (abs_nonneg _) (by positivity)
        _ = Ca / (Ca + 1) := by ring
    have hlt : Ca / (Ca + 1) < 1 := by rw [div_lt_one hpos]; linarith
    refine ⟨⟨measurable_const.add (measurable_const.mul ham), 1 + Ca / (Ca + 1), fun s => ?_⟩,
      fun s => ?_⟩
    · exact (abs_add_le _ _).trans (by rw [abs_one]; linarith [hta s])
    · have := neg_abs_le (t * a s); linarith [hta s]
  f_valid := fun _ _ => hV.f_valid'
  pZ_valid := fun _ _ => VdVModel.one_pZ_valid Z

/-- The likelihood ratio of the baseline-hazard path in closed form. -/
theorem baselinePath_lr (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {a : ℝ → ℝ} (ham : Measurable a) {Ca : ℝ} (hCa : ∀ s, |a s| ≤ Ca) {y d z : ℝ}
    (hd : d = 0 ∨ d = 1) (hpos : 0 < coxDens Λ μ θ f y d z) (t : ℝ) :
    (hV.baselinePath ham hCa).lr Λ t y d z
      = (1 + d * t * a y) * Real.exp (-(Real.exp (θ * z) * (t * cum Λ a y))) := by
  haveI := hV.Λ_finite
  have hcum : cum Λ (fun u => 1 + t * a u) y = cumLam Λ y + t * cum Λ a y :=
    cum_one_add_mul Λ ⟨ham, Ca, hCa⟩ t y
  have hexp : Real.exp (-(Real.exp (θ * z) * (t * cum Λ a y)))
      * Real.exp (-(Real.exp (θ * z) * cumLam Λ y))
      = Real.exp (-(Real.exp (θ * z) * (cumLam Λ y + t * cum Λ a y))) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [VdVPath.lr, div_eq_iff hpos.ne']
  rcases hd with rfl | rfl
  · change vdvDens θ (fun s => 1 + t * a s) (fun y => cum Λ (fun u => 1 + t * a u) y)
      (censTail μ f) f (fun _ => 1) y 0 z = _
    rw [vdvDens_zero, coxDens_zero_eq, hcum]
    linear_combination (-(f y z)) * hexp
  · change vdvDens θ (fun s => 1 + t * a s) (fun y => cum Λ (fun u => 1 + t * a u) y)
      (censTail μ f) f (fun _ => 1) y 1 z = _
    rw [vdvDens_one, coxDens_one_eq, hcum]
    linear_combination (-(Real.exp (θ * z) * (1 + t * a y) * censTail μ f y z)) * hexp

/-- **Every baseline-hazard score `B a` is the score of a QMD submodel**
(`dΛ_t = (1 + t a) dΛ`), in StatLean's sense. -/
theorem scoreOp_isQMDAlong (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {a : ℝ → ℝ} (ha : TimeDir a) :
    IsQMDModelScoreAlong P Y D Z θ Λ μ f (fun _ => θ)
      (hV.toCoxScoreLaw.martC (fun s _ => a s) ha.mart).toL2ZeroMean := by
  haveI := hV.Λ_finite
  have hK : 0 ≤ K := hV.K_nonneg
  obtain ⟨ham, Ca, hCa⟩ := ha
  have hCa0 : 0 ≤ Ca := (abs_nonneg _).trans (hCa 0)
  set Lm := Λ.real Set.univ with hLm
  have hLm0 : 0 ≤ Lm := measureReal_nonneg
  set B := Real.exp (|θ| * K) * (Ca * Lm) with hB
  have hε : 0 < 1 / (2 * (Ca + 1)) := by positivity
  have hεp : 1 / (2 * (Ca + 1)) ≤ (hV.baselinePath ham hCa).ε := by
    change 1 / (2 * (Ca + 1)) ≤ 1 / (Ca + 1)
    exact one_div_le_one_div_of_le (by positivity) (by linarith)
  refine hV.exists_qmdPath_of_lr_along (hV.baselinePath ham hCa)
    (fun t _ y d z h0 => (hV.baselinePath ham hCa).dens_eq_zero_of Λ (fun h => h) (fun h => h) h0)
    hε hεp
    (R' := fun t ω => Real.exp (-(Real.exp (θ * Z ω) * (t * cum Λ a (Y ω))))
      * (D ω * a (Y ω) - (1 + D ω * t * a (Y ω)) * (Real.exp (θ * Z ω) * cum Λ a (Y ω))))
    (H := fun _ => Real.exp B * (Ca + 3 / 2 * B)) (memLp_const _)
    (mul_pos (by norm_num : (0 : ℝ) < 1 / 2) (Real.exp_pos (-B))) ?_
    (hV.toCoxScoreLaw.martC (fun s _ => a s) (TimeDir.mart ⟨ham, Ca, hCa⟩)).toL2ZeroMean ?_
  · filter_upwards [hV.ae_coxDens_pos, hV.D_bin, hV.Z_bdd] with ω hpos hd hz t ht
    have hfun : (fun u => (hV.baselinePath ham hCa).lr Λ u (Y ω) (D ω) (Z ω))
        = fun u => (1 + D ω * u * a (Y ω))
          * Real.exp (-(Real.exp (θ * Z ω) * (u * cum Λ a (Y ω)))) :=
      funext fun u => hV.baselinePath_lr ham hCa hd hpos u
    have ht2 : |t| ≤ 1 / 2 := by
      have : 1 / (2 * (Ca + 1)) ≤ 1 / 2 :=
        one_div_le_one_div_of_le (by norm_num) (by linarith)
      linarith
    have hta : |t * a (Y ω)| ≤ 1 / 2 := by
      rw [abs_mul]
      calc |t| * |a (Y ω)| ≤ (1 / (2 * (Ca + 1))) * Ca :=
            mul_le_mul ht.le (hCa _) (abs_nonneg _) (by positivity)
        _ ≤ 1 / 2 := by
            rw [div_mul_eq_mul_div, one_mul, div_le_div_iff₀ (by positivity) (by norm_num)]
            linarith
    have hE0 := Real.exp_pos (θ * Z ω)
    have hE : Real.exp (θ * Z ω) ≤ Real.exp (|θ| * K) := exp_le_of_abs_le θ hz
    have hA : |cum Λ a (Y ω)| ≤ Ca * Lm := abs_cum_le Λ hCa (Y ω)
    have hEAb : |Real.exp (θ * Z ω) * cum Λ a (Y ω)| ≤ B := by
      rw [abs_mul, abs_of_pos hE0, hB]
      exact mul_le_mul hE hA (abs_nonneg _) (Real.exp_pos _).le
    have hEA : |Real.exp (θ * Z ω) * (t * cum Λ a (Y ω))| ≤ B := by
      rw [mul_left_comm, abs_mul]
      calc |t| * |Real.exp (θ * Z ω) * cum Λ a (Y ω)| ≤ 1 * B :=
            mul_le_mul (by linarith) hEAb (abs_nonneg _) zero_le_one
        _ = B := one_mul B
    have hb := baselineRatio_bounds (d := D ω) (abs_D_le_one hd) (hCa (Y ω)) hta hEA hEAb
    refine ⟨?_, ?_, hb.2⟩
    · rw [hfun]
      exact hasDerivAt_baselineRatio _ _ _ _ t
    · rw [hV.baselinePath_lr ham hCa hd hpos t]
      exact hb.1
  · have hs := CandidateIF.coeFn_toL2ZeroMean
      (hV.toCoxScoreLaw.martC (fun s _ => a s) (TimeDir.mart ⟨ham, Ca, hCa⟩))
    filter_upwards [hs, hV.ae_coxDens_pos, hV.D_bin, hV.modD_ae_eq, hV.modZ_ae_eq]
      with ω h hpos hd h1 h2
    rw [h]
    change HasDerivAt _ (martFun Λ θ (fun s _ => a s) (Y ω) (modD D Z K ω) (modZ D Z K ω)) 0
    rw [h1, h2]
    exact score_baseline Λ μ θ f ⟨ham, Ca, hCa⟩ hd hpos

/-- The covariate submodel `p_{Z,t} = 1 + t (b − E b(Z))` (`b` bounded by `Cb`). -/
def covPath (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] {b : ℝ → ℝ}
    (hbm : Measurable b) {Cb : ℝ} (hCb : ∀ z, |b z| ≤ Cb) : VdVPath P Z θ μ f where
  θt := fun _ => θ
  lamt := fun _ _ => 1
  ft := fun _ => f
  pZt := fun t z => 1 + t * (b z - ∫ ω, b (Z ω) ∂P)
  ε := 1 / (2 * Cb + 1)
  ε_pos := div_pos one_pos (by linarith [(abs_nonneg (b 0)).trans (hCb 0)])
  θ_zero := rfl
  lam_zero := rfl
  f_zero := rfl
  pZ_zero := by funext z; simp
  lam_valid := fun _ _ => ⟨IsBM.const 1, fun _ => zero_le_one⟩
  f_valid := fun _ _ => hV.f_valid'
  pZ_valid := fun t ht => by
    have hCb0 : 0 ≤ Cb := (abs_nonneg _).trans (hCb 0)
    have hbZ : IsBM (fun ω => b (Z ω)) := IsBM.comp ⟨hbm, Cb, hCb⟩ hV.Z_meas
    have hEbb : |∫ ω, b (Z ω) ∂P| ≤ Cb :=
      CoxScoreLawPW.abs_integral_le_of_abs_le fun ω => hCb (Z ω)
    have hpos : 0 < 2 * Cb + 1 := by linarith
    refine ⟨measurable_const.add (measurable_const.mul (hbm.sub measurable_const)),
      fun z => ?_, ?_⟩
    · have h1 : |t * (b z - ∫ ω, b (Z ω) ∂P)| ≤ 2 * Cb / (2 * Cb + 1) := by
        rw [abs_mul]
        calc |t| * |b z - ∫ ω, b (Z ω) ∂P| ≤ (1 / (2 * Cb + 1)) * (2 * Cb) :=
              mul_le_mul ht.le ((abs_sub _ _).trans (by linarith [hCb z]))
                (abs_nonneg _) (by positivity)
          _ = 2 * Cb / (2 * Cb + 1) := by ring
      have h2 : 2 * Cb / (2 * Cb + 1) < 1 := by rw [div_lt_one hpos]; linarith
      have := neg_abs_le (t * (b z - ∫ ω, b (Z ω) ∂P)); linarith
    · have i1 : Integrable (fun _ : Ω => (1 : ℝ)) P := integrable_const _
      have i2 : Integrable (fun ω => t * (b (Z ω) - ∫ ω, b (Z ω) ∂P)) P :=
        (hbZ.integrable.sub (integrable_const _)).const_mul t
      rw [integral_add i1 i2, integral_const_mul, integral_sub hbZ.integrable (integrable_const _)]
      simp

/-- **Every covariate score `b(Z) − E b(Z)` is the score of a QMD submodel**
(`p_{Z,t} = 1 + t (b − E b)`), in StatLean's sense. -/
theorem covC_isQMDAlong (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {b : ℝ → ℝ} (hb : TimeDir b) :
    IsQMDModelScoreAlong P Y D Z θ Λ μ f (fun _ => θ) (hV.toCoxScoreLaw.covC b hb).toL2ZeroMean := by
  obtain ⟨hbm, Cb, hCb⟩ := hb
  have hCb0 : 0 ≤ Cb := (abs_nonneg _).trans (hCb 0)
  set Eb := ∫ ω, b (Z ω) ∂P with hEb
  have hEbb : |Eb| ≤ Cb := CoxScoreLawPW.abs_integral_le_of_abs_le fun ω => hCb (Z ω)
  have hε : 0 < 1 / (2 * (2 * Cb + 1)) := by positivity
  have hεp : 1 / (2 * (2 * Cb + 1)) ≤ (hV.covPath hbm hCb).ε := by
    change 1 / (2 * (2 * Cb + 1)) ≤ 1 / (2 * Cb + 1)
    exact one_div_le_one_div_of_le (by positivity) (by linarith)
  have hlr : ∀ {y d z : ℝ}, 0 < coxDens Λ μ θ f y d z → ∀ t,
      (hV.covPath hbm hCb).lr Λ t y d z = 1 + t * (b z - Eb) := by
    intro y d z hpos t
    rw [VdVPath.lr, div_eq_iff hpos.ne']
    change vdvDens θ (fun _ => 1) (cumLam Λ) (censTail μ f) f (fun z => 1 + t * (b z - Eb)) y d z
      = (1 + t * (b z - Eb)) * vdvDens θ (fun _ => 1) (cumLam Λ) (censTail μ f) f (fun _ => 1)
        y d z
    simp only [vdvDens]
    ring
  refine hV.exists_qmdPath_of_lr_along (hV.covPath hbm hCb)
    (fun t _ y d z h0 => (hV.covPath hbm hCb).dens_eq_zero_of Λ (fun h => h) (fun h => h) h0)
    hε hεp (R' := fun _ ω => b (Z ω) - Eb) (H := fun _ => 2 * Cb) (memLp_const _)
    (by norm_num : (0 : ℝ) < 1 / 2) ?_ (hV.toCoxScoreLaw.covC b ⟨hbm, Cb, hCb⟩).toL2ZeroMean ?_
  · filter_upwards [hV.ae_coxDens_pos] with ω hpos t ht
    have hβ : |b (Z ω) - Eb| ≤ 2 * Cb := (abs_sub _ _).trans (by linarith [hCb (Z ω)])
    have htb : |t * (b (Z ω) - Eb)| ≤ 1 / 2 := by
      rw [abs_mul]
      calc |t| * |b (Z ω) - Eb| ≤ (1 / (2 * (2 * Cb + 1))) * (2 * Cb) :=
            mul_le_mul ht.le hβ (abs_nonneg _) (by positivity)
        _ ≤ 1 / 2 := by
            rw [div_mul_eq_mul_div, one_mul, div_le_div_iff₀ (by positivity) (by norm_num)]
            linarith
    refine ⟨?_, ?_, hβ⟩
    · have hfun : (fun u => (hV.covPath hbm hCb).lr Λ u (Y ω) (D ω) (Z ω))
          = fun u => 1 + u * (b (Z ω) - Eb) := funext fun u => hlr hpos u
      rw [hfun]
      simpa using ((hasDerivAt_id t).mul_const (b (Z ω) - Eb)).const_add 1
    · rw [hlr hpos t]
      have := neg_abs_le (t * (b (Z ω) - Eb))
      linarith
  · have hs := CandidateIF.coeFn_toL2ZeroMean (hV.toCoxScoreLaw.covC b ⟨hbm, Cb, hCb⟩)
    have hEm : ∫ ω, b (modZ D Z K ω) ∂P = Eb := by
      rw [hEb]
      exact integral_congr_ae (hV.modZ_ae_eq.mono fun ω h => by simp only [h])
    filter_upwards [hs, hV.ae_coxDens_pos, hV.D_bin, hV.modZ_ae_eq] with ω h hpos hd h2
    rw [h]
    change HasDerivAt _ (b (modZ D Z K ω) - ∫ ω', b (modZ D Z K ω') ∂P) 0
    rw [hEm, h2]
    exact score_cov Λ μ θ f b Eb hd hpos

end VdVModel

/-! ### The censoring paths: derivatives at every `t`, bounds, and the `L²` envelope -/

section CensQMD

variable {μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

/-- Differentiation under the integral sign along the tilt, at every `t₀`. -/
theorem hasDerivAt_integral_tilt_at (ν : Measure ℝ) {w g h : ℝ → ℝ} (hw : IsBM w)
    (hgi : Integrable g ν) (hhm : Measurable h) (hghi : Integrable (fun u => g u * h u) ν)
    (t₀ : ℝ) :
    HasDerivAt (fun t => ∫ u, w u * g u * tilt (t * h u) ∂ν)
      (∫ u, w u * g u * (tiltDeriv (t₀ * h u) * h u) ∂ν) t₀ := by
  obtain ⟨hwm, Cw, hCw⟩ := hw
  have hgm := hgi.aestronglyMeasurable
  have hderiv : ∀ u t, HasDerivAt (fun t => w u * g u * tilt (t * h u))
      (w u * g u * (tiltDeriv (t * h u) * h u)) t := by
    intro u t
    have h1 : HasDerivAt (fun t : ℝ => t * h u) (1 * h u) t := (hasDerivAt_id' t).mul_const (h u)
    have h2 := ((hasDerivAt_tilt (t * h u)).comp t h1).const_mul (w u * g u)
    simpa using h2
  have key := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := ν) (x₀ := t₀)
    (F := fun t u => w u * g u * tilt (t * h u))
    (F' := fun t u => w u * g u * (tiltDeriv (t * h u) * h u))
    (bound := fun u => Cw * |g u * h u|) (s := Set.univ) Filter.univ_mem
    (Filter.Eventually.of_forall fun t =>
      ((hwm.aestronglyMeasurable.mul hgm).mul
        (measurable_tilt.comp (measurable_const.mul hhm)).aestronglyMeasurable))
    ((hgi.bdd_mul hwm.aestronglyMeasurable (Filter.Eventually.of_forall fun u => by
        rw [Real.norm_eq_abs]; exact hCw u)).mul_bdd
      (measurable_tilt.comp (measurable_const.mul hhm)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact abs_tilt_le _))
    ((hwm.aestronglyMeasurable.mul hgm).mul
      ((measurable_tiltDeriv.comp (measurable_const.mul hhm)).aestronglyMeasurable.mul
        hhm.aestronglyMeasurable))
    (Filter.Eventually.of_forall fun u t _ => by
      rw [Real.norm_eq_abs]
      have e : |w u * g u * (tiltDeriv (t * h u) * h u)|
          = |w u| * |tiltDeriv (t * h u)| * |g u * h u| := by
        rw [abs_mul, abs_mul, abs_mul, abs_mul]; ring
      rw [e]
      have h1 := hCw u
      have h2 := abs_tiltDeriv_le (t * h u)
      calc |w u| * |tiltDeriv (t * h u)| * |g u * h u| ≤ Cw * 1 * |g u * h u| :=
            mul_le_mul_of_nonneg_right (mul_le_mul h1 h2 (abs_nonneg _)
              ((abs_nonneg _).trans h1)) (abs_nonneg _)
        _ = Cw * |g u * h u| := by ring)
    (hghi.abs.const_mul Cw)
    (Filter.Eventually.of_forall fun u t _ => hderiv u t)
  exact key.2

/-- `N_t' = ∫ f h_c φ'(t h_c) dμ`. -/
theorem hasDerivAt_tiltNorm_at [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) {c : ℝ → ℝ → ℝ}
    (hcm : Measurable (Function.uncurry c)) {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) (t₀ : ℝ) :
    HasDerivAt (fun t => tiltNorm μ f c t z)
      (∫ u, f u z * (tiltDeriv (t₀ * censDir μ f c u z) * censDir μ f c u z) ∂μ) t₀ := by
  have hdm : Measurable (fun u => censDir μ f c u z) :=
    (measurable_censDir hfm hcm).comp (measurable_id.prodMk measurable_const)
  have key := hasDerivAt_integral_tilt_at μ (IsBM.const 1) (hfi z) hdm
    (integrable_f_censDir hfm hf0 hfi hcm hcz) t₀
  simp only [one_mul] at key
  exact key

/-- `num_t' = ∫ 1{u > y} f h_c φ'(t h_c) dμ` for `num_t = ∫ 1{u > y} f φ(t h_c) dμ`. -/
theorem hasDerivAt_censNum_at [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) {c : ℝ → ℝ → ℝ}
    (hcm : Measurable (Function.uncurry c)) {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) (y t₀ : ℝ) :
    HasDerivAt (fun t => ∫ u, (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z)) ∂μ)
      (∫ u, (1 - atRisk u y) * (f u z * (tiltDeriv (t₀ * censDir μ f c u z)
        * censDir μ f c u z)) ∂μ) t₀ := by
  have hdm : Measurable (fun u => censDir μ f c u z) :=
    (measurable_censDir hfm hcm).comp (measurable_id.prodMk measurable_const)
  have hwb : IsBM (fun u => 1 - atRisk u y) :=
    (IsBM.const 1).sub (isBM_atRisk measurable_id' measurable_const)
  have key := hasDerivAt_integral_tilt_at μ hwb (hfi z) hdm
    (integrable_f_censDir hfm hf0 hfi hcm hcz) t₀
  simp only [mul_assoc] at key
  exact key

theorem tiltNorm_bounds [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    (hfp : ∀ z, ∫ v, f v z ∂μ = 1) {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c))
    (t z : ℝ) : 1 / 2 ≤ tiltNorm μ f c t z ∧ tiltNorm μ f c t z ≤ 3 / 2 := by
  have hint : Integrable (fun u => f u z * tilt (t * censDir μ f c u z)) μ := by
    have := integrable_f_tilt hfm hfi hcm t z (IsBM.const 1)
    exact this.congr (Filter.Eventually.of_forall fun u => one_mul _)
  constructor
  · have hle : ∫ u, (1 / 2 : ℝ) * f u z ∂μ ≤ tiltNorm μ f c t z :=
      integral_mono ((hfi z).const_mul _) hint fun u => by
        show (1 / 2 : ℝ) * f u z ≤ f u z * tilt (t * censDir μ f c u z)
        nlinarith [tilt_ge (t * censDir μ f c u z), hf0 u z]
    rwa [integral_const_mul, hfp z, mul_one] at hle
  · have hle : tiltNorm μ f c t z ≤ ∫ u, (3 / 2 : ℝ) * f u z ∂μ :=
      integral_mono hint ((hfi z).const_mul _) fun u => by
        show f u z * tilt (t * censDir μ f c u z) ≤ (3 / 2 : ℝ) * f u z
        nlinarith [tilt_le (t * censDir μ f c u z), hf0 u z]
    rwa [integral_const_mul, hfp z, mul_one] at hle

theorem censNum_bounds [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c)) (t y z : ℝ) :
    censTail μ f y z / 2 ≤ ∫ u, (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z)) ∂μ ∧
      ∫ u, (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z)) ∂μ
        ≤ 3 / 2 * censTail μ f y z := by
  have hwb : IsBM (fun u => 1 - atRisk u y) :=
    (IsBM.const 1).sub (isBM_atRisk measurable_id' measurable_const)
  have hint := integrable_f_tilt hfm hfi hcm t z hwb
  have hS : Integrable (fun u => (1 - atRisk u y) * f u z) μ :=
    (hfi z).bdd_mul hwb.1.aestronglyMeasurable (Filter.Eventually.of_forall fun u => by
      rw [Real.norm_eq_abs]; exact abs_one_sub_atRisk_le u y)
  have hw0 : ∀ u, 0 ≤ 1 - atRisk u y := fun u => by linarith [atRisk_le_one u y]
  constructor
  · have hle : ∫ u, (1 / 2 : ℝ) * ((1 - atRisk u y) * f u z) ∂μ
        ≤ ∫ u, (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z)) ∂μ :=
      integral_mono (hS.const_mul _) hint fun u => by
        show (1 / 2 : ℝ) * ((1 - atRisk u y) * f u z)
          ≤ (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z))
        have := mul_nonneg (hw0 u) (hf0 u z)
        nlinarith [tilt_ge (t * censDir μ f c u z)]
    rw [integral_const_mul] at hle
    unfold censTail
    linarith
  · have hle : ∫ u, (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z)) ∂μ
        ≤ ∫ u, (3 / 2 : ℝ) * ((1 - atRisk u y) * f u z) ∂μ :=
      integral_mono hint (hS.const_mul _) fun u => by
        show (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z))
          ≤ (3 / 2 : ℝ) * ((1 - atRisk u y) * f u z)
        have := mul_nonneg (hw0 u) (hf0 u z)
        nlinarith [tilt_le (t * censDir μ f c u z)]
    rw [integral_const_mul] at hle
    exact hle

/-- `‖h_c(u)‖ ≤ C (1 + Γ_z(u))` (the full-data censoring martingale is dominated by the
cumulative censoring hazard). -/
theorem enorm_censDir_le (hf0 : ∀ v z, 0 ≤ f v z) {c : ℝ → ℝ → ℝ} {C z : ℝ}
    (hcz : ∀ v, |c v z| ≤ C) (u : ℝ) :
    ‖censDir μ f c u z‖ₑ ≤ ENNReal.ofReal C * (1 + cumHaz μ f u z) := by
  have hC : 0 ≤ C := (abs_nonneg _).trans (hcz 0)
  change ‖(1 - 0) * c u z - cum μ (fun v => c v z * censHaz μ f v z) u‖ₑ ≤ _
  calc ‖(1 - 0) * c u z - cum μ (fun v => c v z * censHaz μ f v z) u‖ₑ
      ≤ ‖(1 - 0) * c u z‖ₑ + ‖cum μ (fun v => c v z * censHaz μ f v z) u‖ₑ := enorm_sub_le
    _ ≤ ENNReal.ofReal C + ENNReal.ofReal C * cumHaz μ f u z := by
        refine add_le_add ?_ ((enorm_integral_le_lintegral_enorm _).trans
          (lintegral_enorm_haz_le hf0 hcz u z))
        rw [sub_zero, one_mul, Real.enorm_eq_ofReal_abs]
        exact ENNReal.ofReal_le_ofReal (hcz u)
    _ = ENNReal.ofReal C * (1 + cumHaz μ f u z) := by ring

/-- **The tail inequality** `∫_{(y,∞)} f Γ dμ ≤ (Γ(y) + 1) P(C > y | z)` (`E[Γ(C) 1{C > y}] ≤
(Γ(y) + 1) P(C > y)`, Tonelli and `γ · P(C ≥ ·) ≤ f`). -/
theorem lintegral_tail_f_cumHaz_le [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) (y z : ℝ) :
    ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * f u z) * cumHaz μ f u z ∂μ
      ≤ ENNReal.ofReal (censTail μ f y z) * cumHaz μ f y z + ENNReal.ofReal (censTail μ f y z) := by
  have hfzm : Measurable (fun v => f v z) := hfm.comp (measurable_id.prodMk measurable_const)
  have hγm := measurable_censHaz_left (μ := μ) hfm z
  have hw0 : ∀ u, 0 ≤ 1 - atRisk u y := fun u => by linarith [atRisk_le_one u y]
  have hwm : Measurable (fun u => 1 - atRisk u y) :=
    measurable_const.sub (measurable_atRisk.comp (measurable_id'.prodMk measurable_const))
  have hF : Measurable (Function.uncurry fun (u v : ℝ) =>
      ENNReal.ofReal ((1 - atRisk u y) * f u z) * ENNReal.ofReal (atRisk v u * censHaz μ f v z)) :=
    (ENNReal.measurable_ofReal.comp ((hwm.comp measurable_fst).mul (hfzm.comp measurable_fst))).mul
      (ENNReal.measurable_ofReal.comp ((measurable_atRisk.comp
        (measurable_snd.prodMk measurable_fst)).mul (hγm.comp measurable_snd)))
  have hS : ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * f u z) ∂μ = ENNReal.ofReal (censTail μ f y z) :=
    by
      rw [censTail, ofReal_integral_eq_lintegral_ofReal ((hfi z).bdd_mul hwm.aestronglyMeasurable
        (Filter.Eventually.of_forall fun u => by
          rw [Real.norm_eq_abs]; exact abs_one_sub_atRisk_le u y))
        (Filter.Eventually.of_forall fun u => mul_nonneg (hw0 u) (hf0 u z))]
  have hsurv : ∀ v, ∫⁻ u, ENNReal.ofReal (atRisk v u * f u z) ∂μ
      = ENNReal.ofReal (censSurv μ f v z) := fun v => by
    have hint : Integrable (fun u => atRisk v u * f u z) μ := (hfi z).bdd_mul
      (measurable_atRisk.comp (measurable_const.prodMk measurable_id')).aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact abs_atRisk_le v u)
    rw [censSurv, ofReal_integral_eq_lintegral_ofReal hint
      (Filter.Eventually.of_forall fun u => mul_nonneg (atRisk_nonneg _ _) (hf0 u z))]
  have hpt : ∀ v, ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * f u z)
        * ENNReal.ofReal (atRisk v u * censHaz μ f v z) ∂μ
      ≤ ENNReal.ofReal (atRisk v y * censHaz μ f v z) * ENNReal.ofReal (censTail μ f y z)
        + ENNReal.ofReal ((1 - atRisk v y) * f v z) := by
    intro v
    have hγ0 := censHaz_nonneg (μ := μ) hf0 v z
    have hre : ∀ u, ENNReal.ofReal ((1 - atRisk u y) * f u z)
        * ENNReal.ofReal (atRisk v u * censHaz μ f v z)
        = ENNReal.ofReal (censHaz μ f v z) * ENNReal.ofReal ((1 - atRisk u y) * atRisk v u * f u z) :=
      fun u => by
        rw [← ENNReal.ofReal_mul (mul_nonneg (hw0 u) (hf0 u z)), ← ENNReal.ofReal_mul hγ0]
        congr 1; ring
    have hm : Measurable (fun u => ENNReal.ofReal ((1 - atRisk u y) * atRisk v u * f u z)) :=
      ENNReal.measurable_ofReal.comp ((hwm.mul (measurable_atRisk.comp
        (measurable_const.prodMk measurable_id'))).mul hfzm)
    rw [lintegral_congr hre, lintegral_const_mul _ hm]
    by_cases hvy : v ≤ y
    · have hle : ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * atRisk v u * f u z) ∂μ
          ≤ ENNReal.ofReal (censTail μ f y z) := by
        rw [← hS]
        refine lintegral_mono fun u => ENNReal.ofReal_le_ofReal ?_
        have := mul_nonneg (hw0 u) (hf0 u z)
        have h1 := atRisk_le_one v u
        have h0 := atRisk_nonneg v u
        nlinarith
      rw [atRisk_of_le hvy, one_mul]
      exact (mul_le_mul_right hle _).trans le_self_add
    · have hle : ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * atRisk v u * f u z) ∂μ
          ≤ ENNReal.ofReal (censSurv μ f v z) := by
        rw [← hsurv v]
        refine lintegral_mono fun u => ENNReal.ofReal_le_ofReal ?_
        have := mul_nonneg (atRisk_nonneg v u) (hf0 u z)
        have h1 := atRisk_le_one u y
        have h0 := atRisk_nonneg u y
        nlinarith
      rw [atRisk_of_lt (not_le.mp hvy), zero_mul, ENNReal.ofReal_zero, zero_mul, zero_add,
        sub_zero, one_mul]
      refine (mul_le_mul_right hle _).trans ?_
      rw [← ENNReal.ofReal_mul hγ0]
      apply ENNReal.ofReal_le_ofReal
      by_cases h0 : censSurv μ f v z = 0
      · rw [h0, mul_zero]; exact hf0 v z
      · rw [censHaz, div_mul_cancel₀ _ h0]
  have hA : Measurable (fun v => ENNReal.ofReal (atRisk v y * censHaz μ f v z)) :=
    ENNReal.measurable_ofReal.comp ((measurable_atRisk.comp
      (measurable_id'.prodMk measurable_const)).mul hγm)
  calc ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * f u z) * cumHaz μ f u z ∂μ
      = ∫⁻ u, ∫⁻ v, ENNReal.ofReal ((1 - atRisk u y) * f u z)
          * ENNReal.ofReal (atRisk v u * censHaz μ f v z) ∂μ ∂μ := by
        refine lintegral_congr fun u => ?_
        have hm : Measurable (fun v => ENNReal.ofReal (atRisk v u * censHaz μ f v z)) :=
          ENNReal.measurable_ofReal.comp ((measurable_atRisk.comp
            (measurable_id'.prodMk measurable_const)).mul hγm)
        rw [cumHaz, ← lintegral_const_mul _ hm]
    _ = ∫⁻ v, ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * f u z)
          * ENNReal.ofReal (atRisk v u * censHaz μ f v z) ∂μ ∂μ :=
        lintegral_lintegral_swap hF.aemeasurable
    _ ≤ ∫⁻ v, (ENNReal.ofReal (atRisk v y * censHaz μ f v z) * ENNReal.ofReal (censTail μ f y z)
          + ENNReal.ofReal ((1 - atRisk v y) * f v z)) ∂μ := lintegral_mono hpt
    _ = ENNReal.ofReal (censTail μ f y z) * cumHaz μ f y z + ENNReal.ofReal (censTail μ f y z) := by
        rw [lintegral_add_left (hA.mul measurable_const), lintegral_mul_const _ hA, hS, mul_comm]
        rfl

/-- `∫ (1 − 1{u ≤ y}) f |h_c| φ'(t h_c) dμ`-type integrands: the `L¹` bound
`∫⁻ 1{u > y} f ‖h_c‖ ≤ C (2 + Γ_z(y)) P(C > y | z)`. -/
theorem lintegral_tail_censDir_le [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ) {c : ℝ → ℝ → ℝ}
    {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) (y : ℝ) :
    ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * f u z) * ‖censDir μ f c u z‖ₑ ∂μ
      ≤ ENNReal.ofReal C * (ENNReal.ofReal (censTail μ f y z) * (2 + cumHaz μ f y z)) := by
  have hfzm : Measurable (fun v => f v z) := hfm.comp (measurable_id.prodMk measurable_const)
  have hwm : Measurable (fun u => 1 - atRisk u y) :=
    measurable_const.sub (measurable_atRisk.comp (measurable_id'.prodMk measurable_const))
  have hw0 : ∀ u, 0 ≤ 1 - atRisk u y := fun u => by linarith [atRisk_le_one u y]
  have hm1 : Measurable (fun u => ENNReal.ofReal ((1 - atRisk u y) * f u z)) :=
    ENNReal.measurable_ofReal.comp (hwm.mul hfzm)
  have hS : ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * f u z) ∂μ = ENNReal.ofReal (censTail μ f y z) :=
    by
      rw [censTail, ofReal_integral_eq_lintegral_ofReal ((hfi z).bdd_mul hwm.aestronglyMeasurable
        (Filter.Eventually.of_forall fun u => by
          rw [Real.norm_eq_abs]; exact abs_one_sub_atRisk_le u y))
        (Filter.Eventually.of_forall fun u => mul_nonneg (hw0 u) (hf0 u z))]
  calc ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * f u z) * ‖censDir μ f c u z‖ₑ ∂μ
      ≤ ∫⁻ u, ENNReal.ofReal C * (ENNReal.ofReal ((1 - atRisk u y) * f u z)
          + ENNReal.ofReal ((1 - atRisk u y) * f u z) * cumHaz μ f u z) ∂μ :=
        lintegral_mono fun u => by
          calc ENNReal.ofReal ((1 - atRisk u y) * f u z) * ‖censDir μ f c u z‖ₑ
              ≤ ENNReal.ofReal ((1 - atRisk u y) * f u z)
                  * (ENNReal.ofReal C * (1 + cumHaz μ f u z)) :=
                mul_le_mul_right (enorm_censDir_le hf0 hcz u) _
            _ = _ := by ring
    _ = ENNReal.ofReal C * (∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * f u z) ∂μ
          + ∫⁻ u, ENNReal.ofReal ((1 - atRisk u y) * f u z) * cumHaz μ f u z ∂μ) := by
        rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_add_left hm1]
    _ ≤ ENNReal.ofReal C * (ENNReal.ofReal (censTail μ f y z)
          + (ENNReal.ofReal (censTail μ f y z) * cumHaz μ f y z
            + ENNReal.ofReal (censTail μ f y z))) := by
        rw [hS]
        exact mul_le_mul_right (add_le_add le_rfl
          (lintegral_tail_f_cumHaz_le hfm hf0 hfi y z)) _
    _ = ENNReal.ofReal C * (ENNReal.ofReal (censTail μ f y z) * (2 + cumHaz μ f y z)) := by ring

/-- `∫⁻ f ‖h_c‖ ≤ 2 C`. -/
theorem lintegral_f_censDir_le [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    (hfp : ∀ z, ∫ v, f v z ∂μ = 1) {c : ℝ → ℝ → ℝ} {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) :
    ∫⁻ u, ENNReal.ofReal (f u z) * ‖censDir μ f c u z‖ₑ ∂μ ≤ ENNReal.ofReal C * 2 := by
  have hfzm : Measurable (fun v => f v z) := hfm.comp (measurable_id.prodMk measurable_const)
  have hm1 : Measurable (fun u => ENNReal.ofReal (f u z)) := ENNReal.measurable_ofReal.comp hfzm
  have h1 : ∫⁻ u, ENNReal.ofReal (f u z) ∂μ = 1 := by
    rw [← ofReal_integral_eq_lintegral_ofReal (hfi z) (Filter.Eventually.of_forall fun u => hf0 u z),
      hfp z, ENNReal.ofReal_one]
  calc ∫⁻ u, ENNReal.ofReal (f u z) * ‖censDir μ f c u z‖ₑ ∂μ
      ≤ ∫⁻ u, ENNReal.ofReal C * (ENNReal.ofReal (f u z)
          + ENNReal.ofReal (f u z) * cumHaz μ f u z) ∂μ :=
        lintegral_mono fun u => by
          calc ENNReal.ofReal (f u z) * ‖censDir μ f c u z‖ₑ
              ≤ ENNReal.ofReal (f u z) * (ENNReal.ofReal C * (1 + cumHaz μ f u z)) :=
                mul_le_mul_right (enorm_censDir_le hf0 hcz u) _
            _ = _ := by ring
    _ = ENNReal.ofReal C * (∫⁻ u, ENNReal.ofReal (f u z) ∂μ
          + ∫⁻ u, ENNReal.ofReal (f u z) * cumHaz μ f u z ∂μ) := by
        rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_add_left hm1]
    _ ≤ ENNReal.ofReal C * (1 + 1) := by
        rw [h1]
        exact mul_le_mul_right (add_le_add le_rfl
          ((lintegral_f_cumHaz_le hfm hf0 hfi z).trans h1.le)) _
    _ = ENNReal.ofReal C * 2 := by norm_num

/-- `|∫ w f h_c φ'(t h_c) dμ| ≤ (∫⁻ w f ‖h_c‖).toReal` for `w ≥ 0` (as `|φ'| ≤ 1`). -/
theorem abs_integral_tiltDeriv_le {w : ℝ → ℝ} (hw0 : ∀ u, 0 ≤ w u)
    {c : ℝ → ℝ → ℝ} (z t : ℝ) (hf0 : ∀ v z, 0 ≤ f v z)
    (hfin : ∫⁻ u, ENNReal.ofReal (w u * f u z) * ‖censDir μ f c u z‖ₑ ∂μ ≠ ⊤) :
    |∫ u, w u * (f u z * (tiltDeriv (t * censDir μ f c u z) * censDir μ f c u z)) ∂μ|
      ≤ (∫⁻ u, ENNReal.ofReal (w u * f u z) * ‖censDir μ f c u z‖ₑ ∂μ).toReal := by
  rw [← Real.norm_eq_abs]
  refine (norm_integral_le_lintegral_norm _).trans (ENNReal.toReal_mono hfin ?_)
  · refine lintegral_mono fun u => ?_
    rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_mul, abs_of_nonneg (hw0 u), abs_of_nonneg (hf0 u z),
      Real.enorm_eq_ofReal_abs, ← ENNReal.ofReal_mul (mul_nonneg (hw0 u) (hf0 u z))]
    apply ENNReal.ofReal_le_ofReal
    have h1 := abs_tiltDeriv_le (t * censDir μ f c u z)
    have h2 := abs_nonneg (censDir μ f c u z)
    have h3 := mul_nonneg (hw0 u) (hf0 u z)
    calc w u * (f u z * (|tiltDeriv (t * censDir μ f c u z)| * |censDir μ f c u z|))
        = w u * f u z * (|tiltDeriv (t * censDir μ f c u z)| * |censDir μ f c u z|) := by ring
      _ ≤ w u * f u z * (1 * |censDir μ f c u z|) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h1 h2) h3
      _ = w u * f u z * |censDir μ f c u z| := by ring

end CensQMD

section CensRatio

variable {μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

/-- `num_t(y, z) = ∫ 1{u > y} f(u, z) φ(t h_c(u, z)) dμ(u)` (so that
`1 − F_{C|Z,t}(y|z) = num_t / N_t`, `censTail_censPath`). -/
def censNum (μ : Measure ℝ) (f c : ℝ → ℝ → ℝ) (t y z : ℝ) : ℝ :=
  ∫ u, (1 - atRisk u y) * (f u z * tilt (t * censDir μ f c u z)) ∂μ

/-- `∂_t num_t`. -/
def censNumD (μ : Measure ℝ) (f c : ℝ → ℝ → ℝ) (t y z : ℝ) : ℝ :=
  ∫ u, (1 - atRisk u y) * (f u z * (tiltDeriv (t * censDir μ f c u z) * censDir μ f c u z)) ∂μ

/-- `∂_t N_t`. -/
def tiltNormD (μ : Measure ℝ) (f c : ℝ → ℝ → ℝ) (t z : ℝ) : ℝ :=
  ∫ u, f u z * (tiltDeriv (t * censDir μ f c u z) * censDir μ f c u z) ∂μ

/-- The likelihood ratio of the censoring path at an observation (closed form). -/
def censRatio (μ : Measure ℝ) (f c : ℝ → ℝ → ℝ) (t y d z : ℝ) : ℝ :=
  if d = 1 then censNum μ f c t y z / tiltNorm μ f c t z / censTail μ f y z
  else tilt (t * censDir μ f c y z) / tiltNorm μ f c t z

/-- Its `t`-derivative. -/
def censRatioD (μ : Measure ℝ) (f c : ℝ → ℝ → ℝ) (t y d z : ℝ) : ℝ :=
  if d = 1 then (censNumD μ f c t y z * tiltNorm μ f c t z
      - censNum μ f c t y z * tiltNormD μ f c t z) / tiltNorm μ f c t z ^ 2 / censTail μ f y z
  else (tiltDeriv (t * censDir μ f c y z) * censDir μ f c y z * tiltNorm μ f c t z
      - tilt (t * censDir μ f c y z) * tiltNormD μ f c t z) / tiltNorm μ f c t z ^ 2

theorem hasDerivAt_censRatio [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    (hfp : ∀ z, ∫ v, f v z ∂μ = 1) {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c))
    {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) (y d t : ℝ) :
    HasDerivAt (fun u => censRatio μ f c u y d z) (censRatioD μ f c t y d z) t := by
  have hN := hasDerivAt_tiltNorm_at hfm hf0 hfi hcm hcz t
  have hNpos := tiltNorm_pos hfm hf0 hfi hfp hcm t z
  by_cases hd : d = 1
  · have hfun : (fun u => censRatio μ f c u y d z)
        = fun u => censNum μ f c u y z / tiltNorm μ f c u z / censTail μ f y z :=
      funext fun u => if_pos hd
    rw [hfun]
    have hnum := hasDerivAt_censNum_at hfm hf0 hfi hcm hcz y t
    have := (hnum.div hN hNpos.ne').div_const (censTail μ f y z)
    unfold censRatioD
    rw [if_pos hd]
    exact this
  · have hfun : (fun u => censRatio μ f c u y d z)
        = fun u => tilt (u * censDir μ f c y z) / tiltNorm μ f c u z :=
      funext fun u => if_neg hd
    rw [hfun]
    have h1 : HasDerivAt (fun u : ℝ => u * censDir μ f c y z) (1 * censDir μ f c y z) t :=
      (hasDerivAt_id' t).mul_const _
    have h2 := (hasDerivAt_tilt (t * censDir μ f c y z)).comp t h1
    rw [one_mul] at h2
    have := h2.div hN hNpos.ne'
    unfold censRatioD
    rw [if_neg hd]
    exact this

theorem div_bound_one {a a' n n' S : ℝ} (hS : 0 < S) (hn1 : 1 / 2 ≤ n) (ha0 : 0 ≤ a)
    (ha : a ≤ 3 / 2 * S) :
    |(a' * n - a * n') / n ^ 2 / S| ≤ 2 * |a'| / S + 6 * |n'| := by
  have hn : 0 < n := by linarith
  have hn2 : 0 < n ^ 2 := by positivity
  rw [abs_div, abs_div, abs_of_pos hS, abs_of_pos hn2, div_div, div_le_iff₀ (by positivity)]
  have e : (2 * |a'| / S + 6 * |n'|) * (n ^ 2 * S) = 2 * |a'| * n ^ 2 + 6 * |n'| * n ^ 2 * S := by
    have e1 : 2 * |a'| / S * (n ^ 2 * S) = 2 * |a'| * n ^ 2 := by
      rw [div_mul_eq_mul_div, show 2 * |a'| * (n ^ 2 * S) = 2 * |a'| * n ^ 2 * S by ring,
        mul_div_cancel_right₀ _ hS.ne']
    rw [add_mul, e1]
    ring
  rw [e]
  have h1 : |a' * n - a * n'| ≤ |a'| * n + a * |n'| := by
    calc |a' * n - a * n'| ≤ |a' * n| + |a * n'| := abs_sub _ _
      _ = |a'| * n + a * |n'| := by rw [abs_mul, abs_mul, abs_of_pos hn, abs_of_nonneg ha0]
  have h2 : |a'| * n ≤ 2 * |a'| * n ^ 2 := by
    have h := mul_nonneg (mul_nonneg (abs_nonneg a') hn.le) (by linarith : (0 : ℝ) ≤ 2 * n - 1)
    nlinarith [h]
  have h3 : a * |n'| ≤ 6 * |n'| * n ^ 2 * S := by
    have hsq : 1 / 4 ≤ n ^ 2 := by nlinarith
    have : a ≤ 6 * n ^ 2 * S := by nlinarith
    nlinarith [abs_nonneg n']
  linarith

theorem div_bound_zero {p p' n n' h : ℝ} (hn1 : 1 / 2 ≤ n) (hp0 : 0 ≤ p) (hp : p ≤ 3 / 2)
    (hp' : |p'| ≤ 1) :
    |(p' * h * n - p * n') / n ^ 2| ≤ 2 * |h| + 6 * |n'| := by
  have hn : 0 < n := by linarith
  have hn2 : 0 < n ^ 2 := by positivity
  rw [abs_div, abs_of_pos hn2, div_le_iff₀ hn2]
  have h1 : |p' * h * n - p * n'| ≤ |h| * n + 3 / 2 * |n'| := by
    calc |p' * h * n - p * n'| ≤ |p' * h * n| + |p * n'| := abs_sub _ _
      _ = |p'| * |h| * n + p * |n'| := by
          rw [abs_mul, abs_mul, abs_mul, abs_of_pos hn, abs_of_nonneg hp0]
      _ ≤ 1 * |h| * n + 3 / 2 * |n'| := by
          gcongr
      _ = |h| * n + 3 / 2 * |n'| := by ring
  have h2 : |h| * n ≤ 2 * |h| * n ^ 2 := by
    have h' := mul_nonneg (mul_nonneg (abs_nonneg h) hn.le) (by linarith : (0 : ℝ) ≤ 2 * n - 1)
    nlinarith [h']
  have h3 : 3 / 2 * |n'| ≤ 6 * |n'| * n ^ 2 := by
    have hsq : 1 / 4 ≤ n ^ 2 := by nlinarith
    nlinarith [abs_nonneg n']
  nlinarith

theorem censRatio_ge [SFinite μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    (hfp : ∀ z, ∫ v, f v z ∂μ = 1) {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c))
    {t y d z : ℝ} (hS : d = 1 → 0 < censTail μ f y z) : 1 / 3 ≤ censRatio μ f c t y d z := by
  obtain ⟨hN1, hN2⟩ := tiltNorm_bounds hfm hf0 hfi hfp hcm t z
  have hNpos : 0 < tiltNorm μ f c t z := by linarith
  unfold censRatio
  split_ifs with hd
  · have hSp := hS hd
    obtain ⟨hn1, -⟩ := censNum_bounds hfm hf0 hfi hcm t y z
    have hn1' : censTail μ f y z / 2 ≤ censNum μ f c t y z := hn1
    rw [div_div, le_div_iff₀ (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_right hN2 hSp.le]
  · rw [le_div_iff₀ hNpos]
    have := tilt_ge (t * censDir μ f c y z)
    linarith

theorem abs_censRatioD_le [IsFiniteMeasure μ] (hfm : Measurable (Function.uncurry f))
    (hf0 : ∀ v z, 0 ≤ f v z) (hfi : ∀ z, Integrable (fun v => f v z) μ)
    (hfp : ∀ z, ∫ v, f v z ∂μ = 1) {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c))
    {C z : ℝ} (hcz : ∀ v, |c v z| ≤ C) {t y d : ℝ} (hS : d = 1 → 0 < censTail μ f y z)
    (hΓ : cumHaz μ f y z < ⊤) :
    |censRatioD μ f c t y d z| ≤ 16 * C + 2 * C * (cumHaz μ f y z).toReal := by
  have hC : 0 ≤ C := (abs_nonneg _).trans (hcz 0)
  have hΓ0 : 0 ≤ (cumHaz μ f y z).toReal := ENNReal.toReal_nonneg
  obtain ⟨hN1, hN2⟩ := tiltNorm_bounds hfm hf0 hfi hfp hcm t z
  -- `|N'| ≤ 2 C`
  have hND : |tiltNormD μ f c t z| ≤ 2 * C := by
    have hfin : ∫⁻ u, ENNReal.ofReal (1 * f u z) * ‖censDir μ f c u z‖ₑ ∂μ ≠ ⊤ := by
      simp only [one_mul]
      exact ne_top_of_le_ne_top (ENNReal.mul_ne_top ENNReal.ofReal_ne_top ENNReal.ofNat_ne_top)
        (lintegral_f_censDir_le hfm hf0 hfi hfp hcz)
    have h1 := abs_integral_tiltDeriv_le (μ := μ) (w := fun _ => 1) (fun _ => zero_le_one)
      (c := c) z t hf0 hfin
    simp only [one_mul] at h1
    refine h1.trans ?_
    have h2 := ENNReal.toReal_mono (ENNReal.mul_ne_top ENNReal.ofReal_ne_top ENNReal.ofNat_ne_top)
      (lintegral_f_censDir_le hfm hf0 hfi hfp hcz)
    rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal hC, ENNReal.toReal_ofNat] at h2
    linarith
  unfold censRatioD
  split_ifs with hd
  · have hSp := hS hd
    obtain ⟨hn1, hn2⟩ := censNum_bounds hfm hf0 hfi hcm t y z
    have hn0 : 0 ≤ censNum μ f c t y z := le_trans (by positivity) hn1
    have hbound := div_bound_one (a' := censNumD μ f c t y z) (n' := tiltNormD μ f c t z) hSp hN1
      hn0 hn2
    have hw0 : ∀ u, 0 ≤ 1 - atRisk u y := fun u => by linarith [atRisk_le_one u y]
    have hTle := lintegral_tail_censDir_le hfm hf0 hfi hcz y (c := c)
    have hTfin : ENNReal.ofReal C * (ENNReal.ofReal (censTail μ f y z) * (2 + cumHaz μ f y z)) ≠ ⊤ :=
      ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ENNReal.mul_ne_top ENNReal.ofReal_ne_top
        (ENNReal.add_ne_top.mpr ⟨ENNReal.ofNat_ne_top, hΓ.ne⟩))
    have hND' : |censNumD μ f c t y z| ≤ C * (censTail μ f y z * (2 + (cumHaz μ f y z).toReal)) := by
      have h1 := abs_integral_tiltDeriv_le (μ := μ) (w := fun u => 1 - atRisk u y) hw0
        (c := c) z t hf0 (ne_top_of_le_ne_top hTfin hTle)
      refine h1.trans ?_
      have h2 := ENNReal.toReal_mono hTfin hTle
      rw [ENNReal.toReal_mul, ENNReal.toReal_mul, ENNReal.toReal_ofReal hC,
        ENNReal.toReal_ofReal (censTail_nonneg hf0 y z),
        ENNReal.toReal_add ENNReal.ofNat_ne_top hΓ.ne, ENNReal.toReal_ofNat] at h2
      exact h2
    have h3 : 2 * |censNumD μ f c t y z| / censTail μ f y z
        ≤ 2 * (C * (2 + (cumHaz μ f y z).toReal)) := by
      rw [div_le_iff₀ hSp]
      nlinarith
    linarith [hbound, h3, hND]
  · have hh : |censDir μ f c y z| ≤ C * (1 + (cumHaz μ f y z).toReal) := by
      have h1 := enorm_censDir_le (μ := μ) hf0 hcz y
      have hfin : ENNReal.ofReal C * (1 + cumHaz μ f y z) ≠ ⊤ :=
        ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ENNReal.add_ne_top.mpr ⟨ENNReal.one_ne_top, hΓ.ne⟩)
      have h2 := ENNReal.toReal_mono hfin h1
      rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal hC, ENNReal.toReal_add ENNReal.one_ne_top hΓ.ne,
        ENNReal.toReal_one] at h2
      rw [← Real.norm_eq_abs]
      calc ‖censDir μ f c y z‖ = ‖censDir μ f c y z‖ₑ.toReal := by
            rw [toReal_enorm]
        _ ≤ _ := h2
    have hbound := div_bound_zero (p' := tiltDeriv (t * censDir μ f c y z))
      (h := censDir μ f c y z) (n' := tiltNormD μ f c t z) hN1
      (by linarith [tilt_ge (t * censDir μ f c y z)]) (tilt_le _) (abs_tiltDeriv_le _)
    linarith [hbound, hh, hND]

end CensRatio

namespace VdVModel

/-- The censoring submodel `f_{C|Z,t} = f φ(t h_c) / N_t` (`censPath`). -/
def censPathV (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] {c : ℝ → ℝ → ℝ}
    (hcm : Measurable (Function.uncurry c)) : VdVPath P Z θ μ f where
  θt := fun _ => θ
  lamt := fun _ _ => 1
  ft := censPath μ f c
  pZt := fun _ _ => 1
  ε := 1
  ε_pos := one_pos
  θ_zero := rfl
  lam_zero := rfl
  f_zero := censPath_zero hV.f_prob c
  pZ_zero := rfl
  lam_valid := fun _ _ => ⟨IsBM.const 1, fun _ => zero_le_one⟩
  f_valid := fun t _ => by
    haveI := hV.μ_finite
    exact censPath_valid hV.f_meas hV.f_nonneg hV.f_int hV.f_prob hcm t
  pZ_valid := fun _ _ => VdVModel.one_pZ_valid Z

/-- The likelihood ratio of the censoring path in closed form. -/
theorem censPathV_lr (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {c : ℝ → ℝ → ℝ} (hcm : Measurable (Function.uncurry c)) {y d z : ℝ} (hd : d = 0 ∨ d = 1)
    (hpos : 0 < coxDens Λ μ θ f y d z) (t : ℝ) :
    (hV.censPathV hcm).lr Λ t y d z = censRatio μ f c t y d z := by
  haveI := hV.μ_finite
  have hL : cum Λ (fun _ => (1 : ℝ)) y = cumLam Λ y := rfl
  have hNpos := tiltNorm_pos hV.f_meas hV.f_nonneg hV.f_int hV.f_prob hcm t z
  have hE1 := Real.exp_pos (θ * z)
  have hE2 := Real.exp_pos (-(Real.exp (θ * z) * cumLam Λ y))
  rw [VdVPath.lr]
  rcases hd with rfl | rfl
  · have hf : 0 < f y z := by
      rw [coxDens_zero_eq] at hpos
      exact (mul_pos_iff_of_pos_left hE2).mp hpos
    change vdvDens θ (fun _ => 1) (fun y => cum Λ (fun _ => 1) y) (censTail μ (censPath μ f c t))
      (censPath μ f c t) (fun _ => 1) y 0 z / coxDens Λ μ θ f y 0 z = _
    rw [vdvDens_zero, coxDens_zero_eq, hL, censRatio, if_neg (by norm_num)]
    unfold censPath
    field_simp
  · have hS : 0 < censTail μ f y z := by
      rw [coxDens_one_eq] at hpos
      exact (mul_pos_iff_of_pos_left (mul_pos hE1 hE2)).mp hpos
    change vdvDens θ (fun _ => 1) (fun y => cum Λ (fun _ => 1) y) (censTail μ (censPath μ f c t))
      (censPath μ f c t) (fun _ => 1) y 1 z / coxDens Λ μ θ f y 1 z = _
    rw [vdvDens_one, coxDens_one_eq, hL, censRatio, if_pos rfl, censTail_censPath]
    unfold censNum
    field_simp

/-- **Every censoring score `M^C_c` is the score of a QMD submodel** (the tilt of `f_{C|Z}`
along the full-data censoring martingale), in StatLean's sense: no boundedness of the censoring
hazard is used; the envelope is `16 C + 2 C Γ_Z(Y)`, square integrable since `E[Γ_Z(Y)²] ≤ 2`. -/
theorem censCRef_isQMDAlong (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    IsQMDModelScoreAlong P Y D Z θ Λ μ f (fun _ => θ)
      (hV.toCoxScoreLaw.censCRef hV.toPW.toCensoringLaw c hc).toL2ZeroMean := by
  haveI := hV.μ_finite
  have hc' := hc
  obtain ⟨hcm, Cc, hCc⟩ := hc'
  have hK := hV.K_nonneg
  have hCc0 : 0 ≤ Cc := (abs_nonneg _).trans (hCc 0 0 (by rw [abs_zero]; exact hK))
  have hΓm : Measurable (fun ω => cumHaz μ f (Y ω) (Z ω)) :=
    (measurable_cumHaz hV.f_meas).comp (hV.Y_meas.prodMk hV.Z_meas)
  have hΓ2 : ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ^ 2 ∂P ≤ 2 := by
    have h := hV.toCoxScoreLaw.lintegral_cumHaz_sq_le_two hV.toPW.toCensoringLaw
    calc ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ^ 2 ∂P
        = ∫⁻ ω, cumHaz μ f (Y ω) (modZ D Z K ω) ^ 2 ∂P :=
          lintegral_congr_ae (hV.modZ_ae_eq.mono fun ω h => by simp only [h])
      _ ≤ 2 := h
  have hΓfin : ∀ᵐ ω ∂P, cumHaz μ f (Y ω) (Z ω) < ⊤ := by
    filter_upwards [hV.toCoxScoreLaw.ae_cumHaz_lt_top hV.toPW.toCensoringLaw, hV.modZ_ae_eq]
      with ω h h2
    rwa [h2] at h
  have hΓ : MemLp (fun ω => (cumHaz μ f (Y ω) (Z ω)).toReal) 2 P := by
    refine ⟨hΓm.ennreal_toReal.aestronglyMeasurable, ?_⟩
    rw [eLpNorm_lt_top_iff_lintegral_rpow_enorm_lt_top two_ne_zero ENNReal.ofNat_ne_top]
    calc ∫⁻ ω, ‖(cumHaz μ f (Y ω) (Z ω)).toReal‖ₑ ^ (2 : ℝ≥0∞).toReal ∂P
        ≤ ∫⁻ ω, cumHaz μ f (Y ω) (Z ω) ^ 2 ∂P := lintegral_mono fun ω => by
          rw [ENNReal.toReal_ofNat, Real.enorm_eq_ofReal_abs,
            abs_of_nonneg ENNReal.toReal_nonneg, ENNReal.rpow_two]
          exact pow_le_pow_left₀ (zero_le _) ENNReal.ofReal_toReal_le 2
      _ ≤ 2 := hΓ2
      _ < ⊤ := by norm_num
  have hH : MemLp (fun ω => 16 * Cc + 2 * Cc * (cumHaz μ f (Y ω) (Z ω)).toReal) 2 P :=
    (memLp_const (16 * Cc)).add (hΓ.const_mul (2 * Cc))
  refine hV.exists_qmdPath_of_lr_along (hV.censPathV hcm) (fun t _ y d z h0 =>
      (hV.censPathV hcm).dens_eq_zero_of Λ (fun hS0 => ?_) (fun hf0 => ?_) h0)
    one_pos le_rfl (R' := fun t ω => censRatioD μ f c t (Y ω) (D ω) (Z ω)) hH
    (by norm_num : (0 : ℝ) < 1 / 3) ?_
    (hV.toCoxScoreLaw.censCRef hV.toPW.toCensoringLaw c ⟨hcm, Cc, hCc⟩).toL2ZeroMean ?_
  · -- the censoring path is dominated by the truth: `1 − F_C = 0 ⇒ 1 − F_{C,t} = 0`
    change censTail μ (censPath μ f c t) y z = 0
    rw [censTail_censPath]
    obtain ⟨hn1, hn2⟩ := censNum_bounds hV.f_meas hV.f_nonneg hV.f_int hcm t y z (μ := μ)
    rw [hS0] at hn1 hn2
    have : censNum μ f c t y z = 0 := le_antisymm (by simpa using hn2) (by simpa using hn1)
    unfold censNum at this
    rw [this, zero_div]
  · change censPath μ f c t y z = 0
    unfold censPath
    rw [hf0, zero_mul, zero_div]
  · filter_upwards [hV.ae_coxDens_pos, hV.D_bin, hV.Z_bdd, hΓfin] with ω hpos hd hz hΓω t _
    have hcz : ∀ v, |c v (Z ω)| ≤ Cc := fun v => hCc v _ hz
    have hS : D ω = 1 → 0 < censTail μ f (Y ω) (Z ω) := fun h1 => by
      rw [h1, coxDens_one_eq] at hpos
      exact (mul_pos_iff_of_pos_left (mul_pos (Real.exp_pos _) (Real.exp_pos _))).mp hpos
    have hfun : (fun u => (hV.censPathV hcm).lr Λ u (Y ω) (D ω) (Z ω))
        = fun u => censRatio μ f c u (Y ω) (D ω) (Z ω) :=
      funext fun u => hV.censPathV_lr hcm hd hpos u
    refine ⟨?_, ?_, ?_⟩
    · rw [hfun]
      exact hasDerivAt_censRatio hV.f_meas hV.f_nonneg hV.f_int hV.f_prob hcm hcz _ _ t
    · rw [hV.censPathV_lr hcm hd hpos t]
      exact censRatio_ge hV.f_meas hV.f_nonneg hV.f_int hV.f_prob hcm hS
    · exact abs_censRatioD_le hV.f_meas hV.f_nonneg hV.f_int hV.f_prob hcm hcz hS hΓω
  · have hs := CandidateIF.coeFn_toL2ZeroMean
      (hV.toCoxScoreLaw.censCRef hV.toPW.toCensoringLaw c ⟨hcm, Cc, hCc⟩)
    filter_upwards [hs, hV.ae_coxDens_pos, hV.D_bin, hV.Z_bdd, hV.modD_ae_eq, hV.modZ_ae_eq]
      with ω h hpos hd hz h1 h2
    rw [h]
    change HasDerivAt _ (censFun μ (censHaz μ f) c (Y ω) (modD D Z K ω) (modZ D Z K ω)) 0
    rw [h1, h2]
    exact score_cens Λ μ θ hV.f_meas hV.f_nonneg hV.f_int hV.f_prob hcm
      (fun v => hCc v _ hz) hd hpos

end VdVModel

end Families

/-! ## §17 THE FULL STATEMENT: QMD scores and the closed tangent space

Every generator of the full tangent span of van der Vaart's model is the score, in StatLean's
sense of differentiability in quadratic mean (`QMDPath`), of a submodel of the model through `P`
(`generator_isQMDModelScore`); they form a StatLean tangent set (`qmdTangentSpec`), whose tangent
space -- the CLOSED linear span, `closedTangent = hV.tangent.topologicalClosure` -- is the space of
the headline. With the StatLean complement (`IsEfficientInfluenceFunction.topologicalClosure`) the
candidate `φ = Ĩ⁻¹ (ℓ̇ − B a*)` is the efficient influence function relative to the closed
tangent space for the (unique) continuous extension of the θ-coordinate
(`cox_vdv_isEIF_closed`, `existsUnique_thetaCoord_closed`, `cox_vdv_full`); the printed candidate,
at the observed `(Y, Δ, Z)`, is bound a.s. (`printed_isEIF_vdv_closed`). -/

section Closed

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K : ℝ}
  {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ}

namespace VdVModel

theorem thetaGen_isQMDModelScore (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    IsQMDModelScore P Y D Z θ Λ μ f hV.toCoxScoreLaw.thetaGen :=
  hV.thetaGen_isQMDAlong.isQMDModelScore

theorem scoreOp_isQMDModelScore (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {a : ℝ → ℝ} (ha : TimeDir a) :
    IsQMDModelScore P Y D Z θ Λ μ f
      (hV.toCoxScoreLaw.martC (fun s _ => a s) ha.mart).toL2ZeroMean :=
  (hV.scoreOp_isQMDAlong ha).isQMDModelScore

theorem covC_isQMDModelScore (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {b : ℝ → ℝ} (hb : TimeDir b) :
    IsQMDModelScore P Y D Z θ Λ μ f (hV.toCoxScoreLaw.covC b hb).toL2ZeroMean :=
  (hV.covC_isQMDAlong hb).isQMDModelScore

theorem censCRef_isQMDModelScore (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    {c : ℝ → ℝ → ℝ} (hc : MartDir K c) :
    IsQMDModelScore P Y D Z θ Λ μ f
      (hV.toCoxScoreLaw.censCRef hV.toPW.toCensoringLaw c hc).toL2ZeroMean :=
  (hV.censCRef_isQMDAlong hc).isQMDModelScore

/-- **The derivative of θ along the generators' submodels**: the θ-generator is the QMD score of
the θ-shift (`θ_t = θ + t`), every nuisance generator the QMD score of a submodel with `θ_t = θ`
(baseline hazard, covariate law, censoring law). -/
theorem generator_isQMDAlong (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    IsQMDModelScoreAlong P Y D Z θ Λ μ f (fun t => θ + t) hV.toCoxScoreLaw.thetaGen ∧
      ∀ x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw,
        IsQMDModelScoreAlong P Y D Z θ Λ μ f (fun _ => θ) x := by
  refine ⟨hV.thetaGen_isQMDAlong, fun x hx => ?_⟩
  rcases hx with (⟨a, ha, rfl⟩ | ⟨b, hb, rfl⟩) | ⟨c, hc, rfl⟩
  · exact hV.scoreOp_isQMDAlong ha
  · exact hV.covC_isQMDAlong hb
  · exact hV.censCRef_isQMDAlong hc

/-- **Every generator of the full tangent span is the score of a QMD submodel** of van der
Vaart's model through `P` (θ-shift, baseline-hazard paths, covariate paths, censoring tilts). -/
theorem generator_isQMDModelScore (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    ∀ x ∈ insert hV.toCoxScoreLaw.thetaGen (hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      IsQMDModelScore P Y D Z θ Λ μ f x := by
  intro x hx
  rcases hx with rfl | hx
  · exact hV.thetaGen_isQMDModelScore
  · rcases hx with (⟨a, ha, rfl⟩ | ⟨b, hb, rfl⟩) | ⟨c, hc, rfl⟩
    · exact hV.scoreOp_isQMDModelScore ha
    · exact hV.covC_isQMDModelScore hb
    · exact hV.censCRef_isQMDModelScore hc

/-- **The tangent set of van der Vaart's model in StatLean's terms** (`TangentSpec`): the
generators, each realised as the score of a `QMDPath` through `P`. -/
def qmdTangentSpec (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    TangentAbstract.TangentSpec P where
  carrier := insert hV.toCoxScoreLaw.thetaGen (hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw)
  submodelOf := fun g hg => by
    obtain ⟨_, _, γ, _, hγ, -⟩ := hV.generator_isQMDModelScore g hg
    exact ⟨γ, hγ⟩

/-- **The closed tangent space** of van der Vaart's model: the closure of the full tangent span;
it is StatLean's `tangentSpace` of the QMD tangent set, i.e. the closed linear span of the QMD
scores of the model's submodels (`closedTangent_eq_tangentSpace`). -/
def closedTangent (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    Submodule ℝ ↥(L2ZeroMean P) :=
  hV.tangent.topologicalClosure

theorem closedTangent_eq_tangentSpace (hV : VdVModel P Y D Z θ K Λ μ f)
    [IsProbabilityMeasure P] :
    hV.closedTangent = TangentAbstract.tangentSpace hV.qmdTangentSpec := rfl

theorem tangent_le_closedTangent (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    hV.tangent ≤ hV.closedTangent :=
  Submodule.le_topologicalClosure _

/-- The inclusion of the span into the closed tangent space, as a continuous linear map. -/
def tangentInclusion (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P] :
    ↥hV.tangent →L[ℝ] ↥hV.closedTangent :=
  { Submodule.inclusion hV.tangent_le_closedTangent with
    cont := continuous_subtype_val.subtype_mk _ }

theorem tangentInclusion_apply (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (x : ↥hV.tangent) : hV.tangentInclusion x = ⟨x, hV.tangent_le_closedTangent x.2⟩ := rfl

/-- **HEADLINE (van der Vaart's model, almost-sure observation constraints, QMD scores, CLOSED
tangent space).** Under `VdVModel`, `φ = Ĩ⁻¹ (ℓ̇ − B a*)` is the efficient influence function
relative to the closed tangent space (the closed linear span of the QMD scores of the model's
submodels) for every continuous linear `dψ` on it that is the θ-coordinate on the generators. -/
theorem cox_vdv_isEIF_closed (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (dψ : ↥hV.closedTangent →L[ℝ] ℝ)
    (h1 : dψ ⟨hV.toCoxScoreLaw.thetaGen, hV.tangent_le_closedTangent
      (hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw)⟩ = 1)
    (h0 : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      dψ ⟨x, hV.tangent_le_closedTangent
        (hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx)⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P hV.closedTangent dψ
      hV.toCoxScoreLaw.eifC.toL2ZeroMean := by
  have h1' : (dψ.comp hV.tangentInclusion) ⟨hV.toCoxScoreLaw.thetaGen,
      hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw⟩ = 1 := by
    rw [ContinuousLinearMap.comp_apply, tangentInclusion_apply]
    exact h1
  have h0' : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      (dψ.comp hV.tangentInclusion) ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem
        hV.toPW.toCensoringLaw hx⟩ = 0 := by
    intro x hx
    rw [ContinuousLinearMap.comp_apply, tangentInclusion_apply]
    exact h0 x hx
  have hspan := hV.cox_vdv_isEIF (dψ.comp hV.tangentInclusion) h1' h0'
  have hext : ∀ x : ↥hV.tangent, dψ ⟨x, hV.tangent.le_topologicalClosure x.2⟩
      = (dψ.comp hV.tangentInclusion) x := fun x => by
    rw [ContinuousLinearMap.comp_apply, tangentInclusion_apply]
  exact hspan.topologicalClosure hext

/-- The θ-coordinate EXISTS on the closed tangent space and is UNIQUE (the continuous extension of
the θ-coordinate of the span). -/
theorem existsUnique_thetaCoord_closed (hV : VdVModel P Y D Z θ K Λ μ f)
    [IsProbabilityMeasure P] :
    ∃! dψ : ↥hV.closedTangent →L[ℝ] ℝ,
      dψ ⟨hV.toCoxScoreLaw.thetaGen, hV.tangent_le_closedTangent
        (hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw)⟩ = 1 ∧
      ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
        dψ ⟨x, hV.tangent_le_closedTangent
          (hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx)⟩ = 0 := by
  obtain ⟨dψ₀, h1, h0⟩ := hV.exists_thetaCoord_vdv
  obtain ⟨F, hF, -⟩ :=
    AsymptoticStatistics.ForMathlib.existsUnique_extension_topologicalClosure hV.tangent dψ₀
  refine ⟨F, ⟨(hF _).trans h1, fun x hx => (hF _).trans (h0 x hx)⟩, fun G hG => ?_⟩
  apply AsymptoticStatistics.ForMathlib.continuousLinearMap_ext_topologicalClosure
  intro x
  have hG1 : (G.comp hV.tangentInclusion) ⟨hV.toCoxScoreLaw.thetaGen,
      hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw⟩ = 1 := by
    rw [ContinuousLinearMap.comp_apply, tangentInclusion_apply]
    exact hG.1
  have hG0 : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      (G.comp hV.tangentInclusion) ⟨x, hV.toCoxScoreLaw.nuisGenRef_mem
        hV.toPW.toCensoringLaw hx⟩ = 0 := by
    intro x hx
    rw [ContinuousLinearMap.comp_apply, tangentInclusion_apply]
    exact hG.2 x hx
  have huniq := hV.thetaCoord_unique_vdv (G.comp hV.tangentInclusion) dψ₀ hG1 hG0 h1 h0
  rw [hF x]
  have := congrArg (fun L => L x) huniq
  simp only [ContinuousLinearMap.comp_apply, tangentInclusion_apply] at this
  exact this

/-- **THE FULL STATEMENT.** Under van der Vaart's model (`VdVModel`: his density and
assumptions, `Δ ∈ {0, 1}` and `|Z| ≤ K` almost surely, no bounded censoring hazard):
(i) every generator of the tangent set is the score of a submodel of the model that is
differentiable in quadratic mean in StatLean's sense (with the pointwise derivative of the
log-density as score); (ii) the tangent space is the closed linear span of these scores; and
(iii) `φ = Ĩ⁻¹ (ℓ̇ − B a*)` is the efficient influence function relative to it for every
θ-coordinate `dψ` (which exists and is unique, `existsUnique_thetaCoord_closed`). -/
theorem cox_vdv_full (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (dψ : ↥hV.closedTangent →L[ℝ] ℝ)
    (h1 : dψ ⟨hV.toCoxScoreLaw.thetaGen, hV.tangent_le_closedTangent
      (hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw)⟩ = 1)
    (h0 : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      dψ ⟨x, hV.tangent_le_closedTangent
        (hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx)⟩ = 0) :
    (∀ x ∈ hV.qmdTangentSpec.carrier, IsQMDModelScore P Y D Z θ Λ μ f x) ∧
      hV.closedTangent = TangentAbstract.tangentSpace hV.qmdTangentSpec ∧
      Pathwise.IsEfficientInfluenceFunction P hV.closedTangent dψ
        hV.toCoxScoreLaw.eifC.toL2ZeroMean :=
  ⟨hV.generator_isQMDModelScore, hV.closedTangent_eq_tangentSpace,
    hV.cox_vdv_isEIF_closed dψ h1 h0⟩

variable {L0 L1 L2 : ℝ → ℝ → ℝ} {Lam : ℝ → ℝ}

/-- The certificate shape on the closed tangent space: the PRINTED candidate, at the observed
`(Y, Δ, Z)`, is the EIF relative to the closed tangent space. -/
theorem printed_isEIF_vdv_closed (hV : VdVModel P Y D Z θ K Λ μ f) [IsProbabilityMeasure P]
    (r : Registered P Y Z θ Λ L0 L1 L2 Lam) (dψ : ↥hV.closedTangent →L[ℝ] ℝ)
    (h1 : dψ ⟨hV.toCoxScoreLaw.thetaGen, hV.tangent_le_closedTangent
      (hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw)⟩ = 1)
    (h0 : ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
      dψ ⟨x, hV.tangent_le_closedTangent
        (hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx)⟩ = 0) :
    Pathwise.IsEfficientInfluenceFunction P hV.closedTangent dψ (hV.printedC r).toL2ZeroMean := by
  rw [CandidateIF.toL2ZeroMean_eq_of_aeEq (φ := hV.printedC r) (ψ := hV.toCoxScoreLaw.eifC)
    (hV.printed_ae_eq_vdv r)]
  exact hV.cox_vdv_isEIF_closed dψ h1 h0

end VdVModel

end Closed

/-! ## §18 van der Vaart's model AS PRINTED, and the bridge to `VdVModel`

`VdVPrinted` states the model of van der Vaart, *Asymptotic Statistics* (1998), §25.12, as printed: the density
of `X = (Y, Δ, Z)` is
`[e^{θz} λ(y) e^{−e^{θz}Λ(y)} (1 − F_{C|Z}(y|z))]^δ [e^{−e^{θz}Λ(y)} f_{C|Z}(y|z)]^{1−δ} p_Z(z)`
with respect to `(Lebesgue ⊗ δ₁ + μ_C ⊗ δ₀) ⊗ ρ` (`μ_C`, `ρ` σ-finite), `Λ(y) = ∫_{(−∞,y]} λ`,
`λ` the (continuous) Lebesgue hazard density of `T` given `Z`, identified with its restriction to
`[0, τ]`; `Z` bounded; `P(C ≥ τ) = P(C = τ) > 0`; `P(T > τ) > 0`; and `P(Z ≠ h(Y)) > 0` for every
measurable `h`. (The independence of `T` and `C` given `Z` and the Cox form of `T` given `Z` are
what make the printed formula the density of `X`; as in the reference, the model is the family
of laws of `X` with this density.)

`VdVPrinted.toVdVModel` proves that such a law satisfies `VdVModel` with `Λ = λ · Lebesgue`, a
FINITE equivalent dominating measure `μ = w · μ_C` (`w > 0`, `∫ w dμ_C < 1`), `f = f_{C|Z}/w` (the
same censoring law), `λ ≡ 1` w.r.t. `Λ` and `p_Z ≡ 1` w.r.t. the law of `Z`. It takes the
nonsingularity of the efficient information, `Ĩ ≠ 0`, as an extra input: under the printed,
MARGINAL reading of the end-time condition (`P(C ≥ τ) = P(C = τ) > 0`) it does not follow from the
identifiability assumption (`P(Z ≠ h(Y)) > 0` for all `h`): a law with `λ = 0` on `[0, a)`, all
subjects with `Z = 1` censored before `a`, and both covariate values censored on `[0, a/2]`
satisfies every printed assumption and has `Ĩ = 0`. §19 DERIVES `Ĩ > 0` for the corrected model
`VdVPrintedCond` (the CONDITIONAL end-time condition `P(C ≥ τ | Z) = P(C = τ | Z) > 0` a.s., and
`Λ(τ) > 0`) by van der Vaart's argument, and gives the bridge without that input
(`VdVPrintedCond.toVdVModel`). The Lean model is more general: `Λ` need only be finite and
atomless (e.g. singular), `λ` need not be continuous, and no `τ`-conditions are used. -/

section Printed

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K τ : ℝ}
  {lam : ℝ → ℝ} {μC ρ : Measure ℝ} {fC : ℝ → ℝ → ℝ} {pZ : ℝ → ℝ}

/-- The cumulative baseline hazard of the printed model, `Λ(y) = ∫_{(−∞, y]} λ(s) ds`. -/
def printedCumHaz (lam : ℝ → ℝ) (y : ℝ) : ℝ := ∫ s in Set.Iic y, lam s

/-- van der Vaart's density of `X = (Y, Δ, Z)`, as printed, w.r.t.
`(Lebesgue ⊗ δ₁ + μ_C ⊗ δ₀) ⊗ ρ`. -/
def printedDens (θ : ℝ) (lam : ℝ → ℝ) (μC : Measure ℝ) (fC : ℝ → ℝ → ℝ) (pZ : ℝ → ℝ)
    (y d z : ℝ) : ℝ :=
  vdvDens θ lam (printedCumHaz lam) (censTail μC fC) fC pZ y d z

/-- **van der Vaart's Cox model under right censoring, AS PRINTED** (van der Vaart 1998, §25.12). -/
structure VdVPrinted (P : Measure Ω) (Y D Z : Ω → ℝ) (θ K τ : ℝ) (lam : ℝ → ℝ) (μC : Measure ℝ)
    (fC : ℝ → ℝ → ℝ) (ρ : Measure ℝ) (pZ : ℝ → ℝ) : Prop where
  Y_meas : Measurable Y
  D_meas : Measurable D
  Z_meas : Measurable Z
  /-- `Δ = 1{T ≤ C}`. -/
  D_bin : ∀ᵐ ω ∂P, D ω = 0 ∨ D ω = 1
  /-- "the covariate `Z` is bounded". -/
  Z_bdd : ∀ᵐ ω ∂P, |Z ω| ≤ K
  /-- `λ`: the Lebesgue density of the baseline cumulative hazard. -/
  lam_meas : Measurable lam
  lam_nonneg : ∀ s, 0 ≤ lam s
  /-- "a finite number `τ > 0`". -/
  τ_pos : 0 < τ
  /-- "`Λ` matters only on `[0, τ]`; we identify `Λ` with its restriction to this interval". -/
  lam_supp : ∀ s, s ∉ Set.Icc 0 τ → lam s = 0
  lam_int : IntegrableOn lam (Set.Icc 0 τ)
  /-- "the true conditional distribution of `T` given `Z` possesses a continuous Lebesgue
  density" (`e^{θz} λ e^{−e^{θz}Λ}`, i.e. `λ` continuous on `[0, τ]`). -/
  lam_cont : ContinuousOn lam (Set.Icc 0 τ)
  /-- `F_{C|Z}` has the density `f_{C|Z}` w.r.t. a σ-finite measure `μ_C`. -/
  μC_sigmaFinite : SigmaFinite μC
  fC_meas : Measurable (Function.uncurry fC)
  fC_nonneg : ∀ v z, 0 ≤ fC v z
  fC_int : ∀ z, Integrable (fun v => fC v z) μC
  fC_prob : ∀ z, ∫ v, fC v z ∂μC = 1
  /-- `Z` has the density `p_Z` w.r.t. a σ-finite measure `ρ`. -/
  ρ_sigmaFinite : SigmaFinite ρ
  pZ_meas : Measurable pZ
  pZ_nonneg : ∀ z, 0 ≤ pZ z
  /-- "the density of `X = (Y, Δ, Z)` is given by" van der Vaart's formula. -/
  density : ∀ g : ℝ → ℝ → ℝ → ℝ≥0∞, Measurable (fun q : ℝ × ℝ × ℝ => g q.1 q.2.1 q.2.2) →
    ∫⁻ ω, g (Y ω) (D ω) (Z ω) ∂P
      = ∫⁻ z, (∫⁻ y, ENNReal.ofReal (printedDens θ lam μC fC pZ y 1 z) * g y 1 z ∂volume
          + ∫⁻ y, ENNReal.ofReal (printedDens θ lam μC fC pZ y 0 z) * g y 0 z ∂μC) ∂ρ
  /-- "`P(C ≥ τ) = P(C = τ)`". -/
  cens_tau : ∫⁻ z, ENNReal.ofReal (pZ z) * ∫⁻ v in Set.Ici τ, ENNReal.ofReal (fC v z) ∂μC ∂ρ
      = ∫⁻ z, ENNReal.ofReal (pZ z) * ∫⁻ v in {τ}, ENNReal.ofReal (fC v z) ∂μC ∂ρ
  /-- "`P(C = τ) > 0`". -/
  cens_tau_pos : 0 < ∫⁻ z, ENNReal.ofReal (pZ z) * ∫⁻ v in {τ}, ENNReal.ofReal (fC v z) ∂μC ∂ρ
  /-- "`P(T > τ) > 0`". -/
  T_tau_pos : 0 < ∫⁻ z, ENNReal.ofReal (pZ z)
      * ENNReal.ofReal (Real.exp (-(Real.exp (θ * z) * printedCumHaz lam τ))) ∂ρ
  /-- "for any measurable function `h`, the probability that `Z ≠ h(Y)` is positive". -/
  ident : ∀ h : ℝ → ℝ, Measurable h → P {ω | Z ω ≠ h (Y ω)} ≠ 0

/-- **The density part of the printed model**: the fields of `VdVPrinted` other than `τ > 0`, the
continuity of `λ`, the conditions on `p_Z`, the end-time conditions, `P(T > τ) > 0` and
identifiability. It is what the bridge to `VdVModel` uses (`VdVPrinted.toCore`). -/
structure VdVPrintedCore (P : Measure Ω) (Y D Z : Ω → ℝ) (θ K τ : ℝ) (lam : ℝ → ℝ)
    (μC : Measure ℝ) (fC : ℝ → ℝ → ℝ) (ρ : Measure ℝ) (pZ : ℝ → ℝ) : Prop where
  Y_meas : Measurable Y
  D_meas : Measurable D
  Z_meas : Measurable Z
  /-- `Δ = 1{T ≤ C}`. -/
  D_bin : ∀ᵐ ω ∂P, D ω = 0 ∨ D ω = 1
  /-- "the covariate `Z` is bounded". -/
  Z_bdd : ∀ᵐ ω ∂P, |Z ω| ≤ K
  /-- `λ`: the Lebesgue density of the baseline cumulative hazard. -/
  lam_meas : Measurable lam
  lam_nonneg : ∀ s, 0 ≤ lam s
  /-- "`Λ` matters only on `[0, τ]`; we identify `Λ` with its restriction to this interval". -/
  lam_supp : ∀ s, s ∉ Set.Icc 0 τ → lam s = 0
  lam_int : IntegrableOn lam (Set.Icc 0 τ)
  /-- `F_{C|Z}` has the density `f_{C|Z}` w.r.t. a σ-finite measure `μ_C`. -/
  μC_sigmaFinite : SigmaFinite μC
  fC_meas : Measurable (Function.uncurry fC)
  fC_nonneg : ∀ v z, 0 ≤ fC v z
  fC_int : ∀ z, Integrable (fun v => fC v z) μC
  fC_prob : ∀ z, ∫ v, fC v z ∂μC = 1
  /-- `Z` has a density w.r.t. a σ-finite measure `ρ`. -/
  ρ_sigmaFinite : SigmaFinite ρ
  /-- "the density of `X = (Y, Δ, Z)` is given by" van der Vaart's formula. -/
  density : ∀ g : ℝ → ℝ → ℝ → ℝ≥0∞, Measurable (fun q : ℝ × ℝ × ℝ => g q.1 q.2.1 q.2.2) →
    ∫⁻ ω, g (Y ω) (D ω) (Z ω) ∂P
      = ∫⁻ z, (∫⁻ y, ENNReal.ofReal (printedDens θ lam μC fC pZ y 1 z) * g y 1 z ∂volume
          + ∫⁻ y, ENNReal.ofReal (printedDens θ lam μC fC pZ y 0 z) * g y 0 z ∂μC) ∂ρ

/-- The printed model has the density part `VdVPrintedCore`. -/
theorem VdVPrinted.toCore (h : VdVPrinted P Y D Z θ K τ lam μC fC ρ pZ) :
    VdVPrintedCore P Y D Z θ K τ lam μC fC ρ pZ :=
  { Y_meas := h.Y_meas
    D_meas := h.D_meas
    Z_meas := h.Z_meas
    D_bin := h.D_bin
    Z_bdd := h.Z_bdd
    lam_meas := h.lam_meas
    lam_nonneg := h.lam_nonneg
    lam_supp := h.lam_supp
    lam_int := h.lam_int
    μC_sigmaFinite := h.μC_sigmaFinite
    fC_meas := h.fC_meas
    fC_nonneg := h.fC_nonneg
    fC_int := h.fC_int
    fC_prob := h.fC_prob
    ρ_sigmaFinite := h.ρ_sigmaFinite
    density := h.density }

/-- **The inner identity**: for a GIVEN baseline-hazard measure `Λ` (with `∫ G dΛ = ∫ λ G`,
cumulative hazard `Λ(y)`) and a GIVEN finite dominating measure `μ` with conditional censoring
density `f` describing the printed censoring law (`∫ G f dμ = ∫ G f_{C|Z} dμ_C`), the printed
inner integral at `z` is `p_Z(z)` times the `VdVModel` inner integral. -/
theorem VdVPrintedCore.inner_of (h : VdVPrintedCore P Y D Z θ K τ lam μC fC ρ pZ)
    {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ} [IsFiniteMeasure Λ] [IsFiniteMeasure μ]
    (hcum : ∀ y, cumLam Λ y = printedCumHaz lam y)
    (hlΛ : ∀ G : ℝ → ℝ≥0∞, Measurable G → ∫⁻ y, G y ∂Λ = ∫⁻ y, ENNReal.ofReal (lam y) * G y)
    (hfm : Measurable (Function.uncurry f)) (hf0 : ∀ v z, 0 ≤ f v z)
    (hcens : ∀ y z, censTail μ f y z = censTail μC fC y z)
    (hlint : ∀ (z : ℝ) {G : ℝ → ℝ≥0∞}, Measurable G →
      ∫⁻ v, G v * ENNReal.ofReal (f v z) ∂μ = ∫⁻ v, G v * ENNReal.ofReal (fC v z) ∂μC)
    (g : ℝ → ℝ → ℝ → ℝ≥0∞) (hg : Measurable (fun q : ℝ × ℝ × ℝ => g q.1 q.2.1 q.2.2))
    (z : ℝ) :
    (∫⁻ y, ENNReal.ofReal (printedDens θ lam μC fC pZ y 1 z) * g y 1 z ∂volume
        + ∫⁻ y, ENNReal.ofReal (printedDens θ lam μC fC pZ y 0 z) * g y 0 z ∂μC)
      = ENNReal.ofReal (pZ z) * (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 z) * g y 1 z ∂Λ
        + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 z) * g y 0 z ∂μ) := by
  haveI := h.μC_sigmaFinite
  have hcox1 : ∀ y z, printedDens θ lam μC fC pZ y 1 z
      = lam y * coxDens Λ μ θ f y 1 z * pZ z := by
    intro y z
    rw [printedDens, vdvDens_one, coxDens_one_eq, hcum, hcens]
    ring
  have hcox0 : ∀ y z, printedDens θ lam μC fC pZ y 0 z
      = Real.exp (-(Real.exp (θ * z) * cumLam Λ y)) * fC y z * pZ z := by
    intro y z
    rw [printedDens, vdvDens_zero, hcum]
  have hmcox' : ∀ (d z : ℝ), Measurable fun y => ENNReal.ofReal (coxDens Λ μ θ f y d z) :=
    fun d z => ENNReal.measurable_ofReal.comp ((measurable_coxDens Λ θ hfm (μ := μ)).comp
      (measurable_id.prodMk (measurable_const.prodMk measurable_const)))
  have hg1 : Measurable fun y => g y 1 z :=
    hg.comp (measurable_id.prodMk (measurable_const.prodMk measurable_const))
  have hg0 : Measurable fun y => g y 0 z :=
    hg.comp (measurable_id.prodMk (measurable_const.prodMk measurable_const))
  have hE : Measurable fun y => ENNReal.ofReal (Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) :=
    ENNReal.measurable_ofReal.comp (measurable_const.mul (measurable_cumLam Λ)).neg.exp
  have ev : ∫⁻ y, ENNReal.ofReal (printedDens θ lam μC fC pZ y 1 z) * g y 1 z ∂volume
      = ENNReal.ofReal (pZ z) * ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 z) * g y 1 z ∂Λ := by
    rw [hlΛ _ ((hmcox' 1 z).mul hg1), ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine lintegral_congr fun y => ?_
    rw [hcox1, ENNReal.ofReal_mul (mul_nonneg (h.lam_nonneg y)
        (coxDens_nonneg Λ θ hf0 y 1 z)), ENNReal.ofReal_mul (h.lam_nonneg y)]
    ring
  have ce : ∫⁻ y, ENNReal.ofReal (printedDens θ lam μC fC pZ y 0 z) * g y 0 z ∂μC
      = ENNReal.ofReal (pZ z) * ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 z) * g y 0 z ∂μ := by
    have h2 := hlint z (hE.mul hg0)
    have l1 : ∀ y, ENNReal.ofReal (printedDens θ lam μC fC pZ y 0 z) * g y 0 z
        = ENNReal.ofReal (pZ z) * ((ENNReal.ofReal (Real.exp (-(Real.exp (θ * z)
          * cumLam Λ y))) * g y 0 z) * ENNReal.ofReal (fC y z)) := fun y => by
      rw [hcox0, ENNReal.ofReal_mul (mul_nonneg (Real.exp_pos _).le (h.fC_nonneg y z)),
        ENNReal.ofReal_mul (Real.exp_pos _).le]
      ring
    have l2 : ∀ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 z) * g y 0 z
        = (ENNReal.ofReal (Real.exp (-(Real.exp (θ * z) * cumLam Λ y))) * g y 0 z)
          * ENNReal.ofReal (f y z) := fun y => by
      rw [coxDens_zero_eq, ENNReal.ofReal_mul (Real.exp_pos _).le]
      ring
    rw [lintegral_congr l1, lintegral_congr l2, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top,
      h2]
  rw [ev, ce, mul_add]

/-- **The printed density, transported to `VdVModel`'s reference measures** (the `density` field
of `VdVModel`), for a GIVEN baseline-hazard measure `Λ` and a GIVEN finite dominating measure `μ`
with conditional censoring density `f` describing the printed laws (as in
`VdVPrintedCore.inner_of`). -/
theorem VdVPrintedCore.density_of (h : VdVPrintedCore P Y D Z θ K τ lam μC fC ρ pZ)
    {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ} [IsFiniteMeasure Λ] [IsFiniteMeasure μ]
    (hΛ0 : ∀ t, Λ {t} = 0) (hcum : ∀ y, cumLam Λ y = printedCumHaz lam y)
    (hlΛ : ∀ G : ℝ → ℝ≥0∞, Measurable G → ∫⁻ y, G y ∂Λ = ∫⁻ y, ENNReal.ofReal (lam y) * G y)
    (hfm : Measurable (Function.uncurry f)) (hf0 : ∀ v z, 0 ≤ f v z)
    (hfint : ∀ z, Integrable (fun v => f v z) μ) (hfprob : ∀ z, ∫ v, f v z ∂μ = 1)
    (hcens : ∀ y z, censTail μ f y z = censTail μC fC y z)
    (hlint : ∀ (z : ℝ) {G : ℝ → ℝ≥0∞}, Measurable G →
      ∫⁻ v, G v * ENNReal.ofReal (f v z) ∂μ = ∫⁻ v, G v * ENNReal.ofReal (fC v z) ∂μC)
    (g : ℝ → ℝ → ℝ → ℝ≥0∞) (hg : Measurable (fun q : ℝ × ℝ × ℝ => g q.1 q.2.1 q.2.2)) :
    ∫⁻ ω, g (Y ω) (D ω) (Z ω) ∂P
      = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω)) * g y 1 (Z ω) ∂Λ
          + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω)) * g y 0 (Z ω) ∂μ) ∂P := by
  have hmcox : ∀ d : ℝ, Measurable fun q : ℝ × ℝ => ENNReal.ofReal (coxDens Λ μ θ f q.2 d q.1) :=
    fun d => ENNReal.measurable_ofReal.comp ((measurable_coxDens Λ θ hfm (μ := μ)).comp
      (measurable_snd.prodMk (measurable_const.prodMk measurable_fst)))
  have hmcox' : ∀ (d z : ℝ), Measurable fun y => ENNReal.ofReal (coxDens Λ μ θ f y d z) :=
    fun d z => ENNReal.measurable_ofReal.comp ((measurable_coxDens Λ θ hfm (μ := μ)).comp
      (measurable_id.prodMk (measurable_const.prodMk measurable_const)))
  -- the `VdVModel` inner integral is measurable in `z`
  have hGm : Measurable fun z => ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 z) * g y 1 z ∂Λ
      + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 z) * g y 0 z ∂μ := by
    have m1 : Measurable fun q : ℝ × ℝ =>
        ENNReal.ofReal (coxDens Λ μ θ f q.2 1 q.1) * g q.2 1 q.1 :=
      (hmcox 1).mul (hg.comp (measurable_snd.prodMk (measurable_const.prodMk measurable_fst)))
    have m0 : Measurable fun q : ℝ × ℝ =>
        ENNReal.ofReal (coxDens Λ μ θ f q.2 0 q.1) * g q.2 0 q.1 :=
      (hmcox 0).mul (hg.comp (measurable_snd.prodMk (measurable_const.prodMk measurable_fst)))
    exact m1.lintegral_prod_right'.add m0.lintegral_prod_right'
  have hmass : ∀ z, ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 z) ∂Λ
      + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 z) ∂μ = 1 :=
    coxDens_mass Λ hΛ0 θ hfm hf0 hfint hfprob
  have hG3 : Measurable (fun q : ℝ × ℝ × ℝ =>
      ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 q.2.2) * g y 1 q.2.2 ∂Λ
        + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 q.2.2) * g y 0 q.2.2 ∂μ) :=
    hGm.comp (measurable_snd.comp measurable_snd)
  have e2 := h.density (fun _ _ z => ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 z) * g y 1 z ∂Λ
    + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 z) * g y 0 z ∂μ) hG3
  beta_reduce at e2
  rw [h.density g hg, e2]
  refine lintegral_congr fun z => ?_
  have hin2 := h.inner_of hcum hlΛ hfm hf0 hcens hlint
    (fun _ _ z => ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 z) * g y 1 z ∂Λ
      + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 z) * g y 0 z ∂μ) hG3 z
  beta_reduce at hin2
  rw [h.inner_of hcum hlΛ hfm hf0 hcens hlint g hg z, hin2]
  congr 1
  rw [lintegral_mul_const _ (hmcox' 1 z), lintegral_mul_const _ (hmcox' 0 z), ← add_mul, hmass z,
    one_mul]

/-- The bridge, for a GIVEN baseline-hazard measure `Λ` (with `∫ G dΛ = ∫ λ G`, cumulative
hazard `Λ(y)`) and a GIVEN finite dominating measure `μ` with conditional censoring density `f`
describing the printed censoring law (`∫ G f dμ = ∫ G f_{C|Z} dμ_C`). -/
theorem VdVPrinted.toVdVModel_of (h : VdVPrinted P Y D Z θ K τ lam μC fC ρ pZ)
    {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ} [IsFiniteMeasure Λ] [IsFiniteMeasure μ]
    (hΛ0 : ∀ t, Λ {t} = 0) (hcum : ∀ y, cumLam Λ y = printedCumHaz lam y)
    (hlΛ : ∀ G : ℝ → ℝ≥0∞, Measurable G → ∫⁻ y, G y ∂Λ = ∫⁻ y, ENNReal.ofReal (lam y) * G y)
    (hfm : Measurable (Function.uncurry f)) (hf0 : ∀ v z, 0 ≤ f v z)
    (hfint : ∀ z, Integrable (fun v => f v z) μ) (hfprob : ∀ z, ∫ v, f v z ∂μ = 1)
    (hcens : ∀ y z, censTail μ f y z = censTail μC fC y z)
    (hlint : ∀ (z : ℝ) {G : ℝ → ℝ≥0∞}, Measurable G →
      ∫⁻ v, G v * ENNReal.ofReal (f v z) ∂μ = ∫⁻ v, G v * ENNReal.ofReal (fC v z) ∂μC)
    (hI : effInfo P Λ θ Y Z ≠ 0) : VdVModel P Y D Z θ K Λ μ f :=
  { Y_meas := h.Y_meas
    D_meas := h.D_meas
    Z_meas := h.Z_meas
    D_bin := h.D_bin
    Z_bdd := h.Z_bdd
    Λ_finite := inferInstance
    Λ_noAtoms := hΛ0
    μ_finite := inferInstance
    f_meas := hfm
    f_nonneg := hf0
    f_int := hfint
    f_prob := hfprob
    density := h.toCore.density_of hΛ0 hcum hlΛ hfm hf0 hfint hfprob hcens hlint
    info_ne := hI }

/-- **The baseline-hazard measure of the printed model**, `Λ = λ · Lebesgue`: finite, atomless,
with cumulative hazard `Λ(y) = ∫_{(−∞, y]} λ` and `∫ G dΛ = ∫ λ G`. -/
theorem VdVPrintedCore.baseline_props (h : VdVPrintedCore P Y D Z θ K τ lam μC fC ρ pZ) :
    IsFiniteMeasure (volume.withDensity fun s => ENNReal.ofReal (lam s)) ∧
      (∀ t, (volume.withDensity fun s => ENNReal.ofReal (lam s)) {t} = 0) ∧
      (∀ y, cumLam (volume.withDensity fun s => ENNReal.ofReal (lam s)) y
        = printedCumHaz lam y) ∧
      ∀ G : ℝ → ℝ≥0∞, Measurable G →
        ∫⁻ y, G y ∂(volume.withDensity fun s => ENNReal.ofReal (lam s))
          = ∫⁻ y, ENNReal.ofReal (lam y) * G y := by
  have hlm : Measurable fun s => ENNReal.ofReal (lam s) := h.lam_meas.ennreal_ofReal
  have hlamI : Integrable lam volume :=
    h.lam_int.integrable_of_forall_notMem_eq_zero h.lam_supp
  refine ⟨isFiniteMeasure_withDensity_ofReal hlamI.hasFiniteIntegral, fun t => ?_, fun y => ?_,
    fun G hG => lintegral_withDensity_eq_lintegral_mul volume hlm hG⟩
  · rw [withDensity_apply _ (measurableSet_singleton t)]
    exact setLIntegral_measure_zero _ _ Real.volume_singleton
  · change ∫ s, atRisk s y * 1 ∂(volume.withDensity fun s => ENNReal.ofReal (lam s))
      = ∫ s in Set.Iic y, lam s
    rw [integral_withDensity_eq_integral_toReal_smul hlm
      (Filter.Eventually.of_forall fun s => ENNReal.ofReal_lt_top), ← integral_indicator
      measurableSet_Iic]
    refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
    simp only [ENNReal.toReal_ofReal (h.lam_nonneg s), smul_eq_mul, mul_one]
    by_cases hs : s ≤ y
    · rw [atRisk_of_le hs, mul_one, Set.indicator_of_mem (Set.mem_Iic.mpr hs)]
    · rw [atRisk_of_lt (not_le.mp hs), mul_zero,
        Set.indicator_of_notMem (fun hm => hs (Set.mem_Iic.mp hm))]

/-- **A finite dominating measure for the printed censoring law**: `μ = w · μ_C` (`w > 0`,
`∫ w dμ_C < 1`) with the conditional density `f = f_{C|Z}/w`, which describes the same censoring
law (`f · μ = f_{C|Z} · μ_C`). -/
theorem VdVPrintedCore.exists_censoring (h : VdVPrintedCore P Y D Z θ K τ lam μC fC ρ pZ) :
    ∃ (μ : Measure ℝ) (f : ℝ → ℝ → ℝ), IsFiniteMeasure μ ∧ Measurable (Function.uncurry f) ∧
      (∀ v z, 0 ≤ f v z) ∧ (∀ z, Integrable (fun v => f v z) μ) ∧
      (∀ z, ∫ v, f v z ∂μ = 1) ∧ (∀ y z, censTail μ f y z = censTail μC fC y z) ∧
      (∀ (z : ℝ) {G : ℝ → ℝ≥0∞}, Measurable G →
        ∫⁻ v, G v * ENNReal.ofReal (f v z) ∂μ = ∫⁻ v, G v * ENNReal.ofReal (fC v z) ∂μC) ∧
      ∀ z, (μ.withDensity fun v => ENNReal.ofReal (f v z))
        = μC.withDensity fun v => ENNReal.ofReal (fC v z) := by
  haveI := h.μC_sigmaFinite
  obtain ⟨w, hw0, hwm, hwint⟩ := exists_pos_lintegral_lt_of_sigmaFinite μC
    (ε := 1) one_ne_zero
  have hwm' : Measurable fun v => (w v : ℝ≥0∞) := hwm.coe_nnreal_ennreal
  haveI hμfin : IsFiniteMeasure (μC.withDensity fun v => (w v : ℝ≥0∞)) := by
    refine ⟨?_⟩
    rw [withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
    exact hwint.trans ENNReal.one_lt_top
  have hwpos : ∀ v, 0 < (w v : ℝ) := fun v => NNReal.coe_pos.mpr (hw0 v)
  have hfm : Measurable (Function.uncurry fun v z => fC v z / (w v : ℝ)) :=
    h.fC_meas.div (hwm.coe_nnreal_real.comp measurable_fst)
  have hf0 : ∀ v z, 0 ≤ fC v z / (w v : ℝ) := fun v z =>
    div_nonneg (h.fC_nonneg v z) (hwpos v).le
  have hlint : ∀ (z : ℝ) {G : ℝ → ℝ≥0∞}, Measurable G →
      ∫⁻ v, G v * ENNReal.ofReal (fC v z / (w v : ℝ)) ∂(μC.withDensity fun v => (w v : ℝ≥0∞))
        = ∫⁻ v, G v * ENNReal.ofReal (fC v z) ∂μC := by
    intro z G hG
    have hfzm : Measurable fun v => fC v z / (w v : ℝ) :=
      hfm.comp (measurable_id.prodMk measurable_const)
    rw [lintegral_withDensity_eq_lintegral_mul μC hwm' (hG.mul hfzm.ennreal_ofReal)]
    refine lintegral_congr fun v => ?_
    simp only [Pi.mul_apply]
    rw [ENNReal.ofReal_div_of_pos (hwpos v), ENNReal.ofReal_coe_nnreal, mul_left_comm,
      ENNReal.mul_div_cancel (by simpa using (hw0 v).ne') ENNReal.coe_ne_top]
  have hfmz : ∀ z, Measurable fun v => fC v z := fun z =>
    h.fC_meas.comp (measurable_id.prodMk measurable_const)
  have hfC1 : ∀ z, ∫⁻ v, ENNReal.ofReal (fC v z) ∂μC = 1 := fun z => by
    rw [← ofReal_integral_eq_lintegral_ofReal (h.fC_int z)
      (Filter.Eventually.of_forall fun v => h.fC_nonneg v z), h.fC_prob z, ENNReal.ofReal_one]
  have hf1 : ∀ z, ∫⁻ v, ENNReal.ofReal (fC v z / (w v : ℝ))
      ∂(μC.withDensity fun v => (w v : ℝ≥0∞)) = 1 := fun z => by
    have := hlint z (G := fun _ => 1) measurable_const
    simp only [one_mul] at this
    rw [this, hfC1 z]
  have hfint : ∀ z, Integrable (fun v => fC v z / (w v : ℝ))
      (μC.withDensity fun v => (w v : ℝ≥0∞)) := fun z => by
    refine ⟨(hfm.comp (measurable_id.prodMk measurable_const)).aestronglyMeasurable, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall fun v => hf0 v z), hf1 z]
    exact ENNReal.one_lt_top
  have hfprob : ∀ z, ∫ v, fC v z / (w v : ℝ) ∂(μC.withDensity fun v => (w v : ℝ≥0∞)) = 1 :=
    fun z => by
      rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun v => hf0 v z)
        (hfm.comp (measurable_id.prodMk measurable_const)).aestronglyMeasurable, hf1 z,
        ENNReal.toReal_one]
  have hcens : ∀ y z, censTail (μC.withDensity fun v => (w v : ℝ≥0∞))
      (fun v z => fC v z / (w v : ℝ)) y z = censTail μC fC y z := by
    intro y z
    have hwm1 : Measurable fun u => 1 - atRisk u y :=
      measurable_const.sub (measurable_atRisk.comp (measurable_id'.prodMk measurable_const))
    have hw01 : ∀ u, 0 ≤ 1 - atRisk u y := fun u => by linarith [atRisk_le_one u y]
    unfold censTail
    rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun u =>
        mul_nonneg (hw01 u) (hf0 u z))
        (hwm1.mul (hfm.comp (measurable_id.prodMk measurable_const))).aestronglyMeasurable,
      integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun u =>
        mul_nonneg (hw01 u) (h.fC_nonneg u z)) (hwm1.mul (hfmz z)).aestronglyMeasurable]
    congr 1
    have e1 : ∀ u, ENNReal.ofReal ((1 - atRisk u y) * (fC u z / (w u : ℝ)))
        = ENNReal.ofReal (1 - atRisk u y) * ENNReal.ofReal (fC u z / (w u : ℝ)) := fun u =>
      ENNReal.ofReal_mul (hw01 u)
    have e2 : ∀ u, ENNReal.ofReal ((1 - atRisk u y) * fC u z)
        = ENNReal.ofReal (1 - atRisk u y) * ENNReal.ofReal (fC u z) := fun u =>
      ENNReal.ofReal_mul (hw01 u)
    simp only [e1, e2]
    exact hlint z hwm1.ennreal_ofReal
  refine ⟨μC.withDensity fun v => (w v : ℝ≥0∞), fun v z => fC v z / (w v : ℝ), hμfin, hfm, hf0,
    hfint, hfprob, hcens, hlint, fun z => ?_⟩
  ext s hs
  rw [withDensity_apply _ hs, withDensity_apply _ hs, ← lintegral_indicator hs,
    ← lintegral_indicator hs]
  have e : ∀ (F : ℝ → ℝ≥0∞) v, s.indicator (fun _ => (1 : ℝ≥0∞)) v * F v = s.indicator F v :=
    fun F v => by
      by_cases hv : v ∈ s
      · rw [Set.indicator_of_mem hv, Set.indicator_of_mem hv, one_mul]
      · rw [Set.indicator_of_notMem hv, Set.indicator_of_notMem hv, zero_mul]
  have := hlint z (G := s.indicator fun _ => 1) (measurable_const.indicator hs)
  rw [lintegral_congr (e fun v => ENNReal.ofReal (fC v z / (w v : ℝ))),
    lintegral_congr (e fun v => ENNReal.ofReal (fC v z))] at this
  exact this

/-- **The law of `Z` in the printed model** is `p_Z · ρ`: `E F(Z) = ∫ p_Z F dρ` for every
measurable `F ≥ 0` (the printed density integrates to `p_Z(z)` given `Z = z`). -/
theorem VdVPrintedCore.lintegral_comp_Z (h : VdVPrintedCore P Y D Z θ K τ lam μC fC ρ pZ)
    {F : ℝ → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ ω, F (Z ω) ∂P = ∫⁻ z, ENNReal.ofReal (pZ z) * F z ∂ρ := by
  obtain ⟨hΛfin, hΛ0, hcum, hlΛ⟩ := h.baseline_props
  haveI := hΛfin
  obtain ⟨μ, f, hμfin, hfm, hf0, hfint, hfprob, hcens, hlint, -⟩ := h.exists_censoring
  haveI := hμfin
  have hg : Measurable (fun q : ℝ × ℝ × ℝ => F q.2.2) :=
    hF.comp (measurable_snd.comp measurable_snd)
  have e := h.density (fun _ _ z => F z) hg
  beta_reduce at e
  rw [e]
  refine lintegral_congr fun z => ?_
  have hi := h.inner_of hcum hlΛ hfm hf0 hcens hlint (fun _ _ z => F z) hg z
  beta_reduce at hi
  have hmcox' : ∀ d : ℝ, Measurable fun y => ENNReal.ofReal (coxDens (volume.withDensity
      fun s => ENNReal.ofReal (lam s)) μ θ f y d z) :=
    fun d => ENNReal.measurable_ofReal.comp ((measurable_coxDens _ θ hfm (μ := μ)).comp
      (measurable_id.prodMk (measurable_const.prodMk measurable_const)))
  rw [hi, lintegral_mul_const _ (hmcox' 1), lintegral_mul_const _ (hmcox' 0), ← add_mul,
    coxDens_mass _ hΛ0 θ hfm hf0 hfint hfprob z, one_mul]

/-- **THE BRIDGE: van der Vaart's model as printed satisfies `VdVModel`** (with almost-sure
observation constraints), for `Λ = λ · Lebesgue`, a finite dominating measure `μ` for the
censoring law equivalent to `μ_C` and a conditional density `f` w.r.t. it describing the SAME
censoring law (`f · μ = f_{C|Z} · μ_C`), given the nonsingularity `Ĩ ≠ 0` of the efficient
information. Under the printed (marginal) end-time condition `Ĩ ≠ 0` does not follow from the
other assumptions (see the section docstring); for the corrected model it is DERIVED
(`VdVPrintedCond.effInfo_pos`) and the bridge holds without it (`VdVPrintedCond.toVdVModel`). -/
theorem VdVPrinted.toVdVModel (h : VdVPrinted P Y D Z θ K τ lam μC fC ρ pZ)
    (hI : effInfo P (volume.withDensity fun s => ENNReal.ofReal (lam s)) θ Y Z ≠ 0) :
    ∃ (μ : Measure ℝ) (f : ℝ → ℝ → ℝ),
      VdVModel P Y D Z θ K (volume.withDensity fun s => ENNReal.ofReal (lam s)) μ f ∧
        ∀ z, (μ.withDensity fun v => ENNReal.ofReal (f v z))
          = μC.withDensity fun v => ENNReal.ofReal (fC v z) := by
  obtain ⟨hΛfin, hΛ0, hcum, hlΛ⟩ := h.toCore.baseline_props
  haveI := hΛfin
  obtain ⟨μ, f, hμfin, hfm, hf0, hfint, hfprob, hcens, hlint, hlaw⟩ := h.toCore.exists_censoring
  haveI := hμfin
  exact ⟨μ, f, h.toVdVModel_of hΛ0 hcum hlΛ hfm hf0 hfint hfprob hcens hlint hI, hlaw⟩

end Printed

/-! ## §19 Positive efficient information, DERIVED: the corrected printed model

The bridge DERIVES `Ĩ > 0` instead of assuming it.

`VdVPrintedCond` is van der Vaart's model as printed with
* the end-time condition read CONDITIONALLY :
  `P(C ≥ τ | Z) = P(C = τ | Z) > 0` almost surely (`cens_tau_cond`), in place of the printed,
  marginal `P(C ≥ τ) = P(C = τ) > 0`, which it implies (`VdVPrintedCond.toVdVPrinted`: the
  corrected model is a submodel of `VdVPrinted`); and
* the tacit condition that events can occur before `τ`: `Λ(τ) = ∫_{(−∞, τ]} λ > 0`
  (`cumHaz_tau_pos`; without it `Λ = 0`, since `λ` vanishes off `[0, τ]`, and `Ĩ = 0`);
all other fields, including the identifiability condition `P(Z ≠ h(Y)) > 0` for every measurable
`h`, are those of `VdVPrinted`.

van der Vaart's argument, formalised (`effInfo_pos_of_riskSet`, a statement about the law only):
the integrand of `Ĩ = ∫ (L₀ L₂ − L₁²)/L₀ dΛ` is the weighted variance
`E[1{s ≤ Y} e^{θZ} (Z − a*(s))²]` (`effInfoIntegrand_eq`), hence `≥ 0`; if it vanished at some
`s ≤ τ`, then `Z = a*(s)` almost surely on the risk set `{Y ≥ s}` (or the risk set would be null);
since `P(Y ≥ s | Z) = e^{−e^{θZ} Λ(s)} P(C ≥ s | Z) ≥ e^{−e^{θZ} Λ(s)} P(C ≥ τ | Z) > 0` almost
surely (`ae_eq_const_of_riskSet`: the at-risk identity and the conditional end-time condition),
`Z` would be almost surely constant, i.e. `Z = h(Y)` a.s. for a constant `h`, contradicting
identifiability. So the integrand is positive on `(−∞, τ]`, which has positive `Λ`-measure, and
`Ĩ > 0` (`VdVPrintedCond.effInfo_pos`). The bridge without `Ĩ ≠ 0` follows
(`VdVPrintedCond.toVdVModel`); `[IsProbabilityMeasure P]` (the law of the data) is the standing
instance argument of the headline theorems. Only CONSTANT `h` are used from identifiability. -/

section InfoPos

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y Z : Ω → ℝ} {θ K : ℝ}

/-- The risk-set moment integrands are bounded by `K^k e^{|θ| K}` where `|Z| ≤ K`. -/
theorem riskMom_integrand_norm_le (hZK : ∀ᵐ ω ∂P, |Z ω| ≤ K) (k : ℕ) (s : ℝ) :
    ∀ᵐ ω ∂P, ‖atRisk s (Y ω) * Z ω ^ k * Real.exp (θ * Z ω)‖ ≤ K ^ k * Real.exp (|θ| * K) := by
  filter_upwards [hZK] with ω hω
  rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_pow, abs_of_pos (Real.exp_pos _)]
  have hZk : |Z ω| ^ k ≤ K ^ k := pow_le_pow_left₀ (abs_nonneg _) hω k
  have hKk : 0 ≤ K ^ k := (pow_nonneg (abs_nonneg _) k).trans hZk
  calc |atRisk s (Y ω)| * |Z ω| ^ k * Real.exp (θ * Z ω)
      ≤ 1 * K ^ k * Real.exp (|θ| * K) :=
        mul_le_mul (mul_le_mul (abs_atRisk_le _ _) hZk (pow_nonneg (abs_nonneg _) k)
          zero_le_one) (exp_le_of_abs_le θ hω) (Real.exp_pos _).le (mul_nonneg zero_le_one hKk)
    _ = K ^ k * Real.exp (|θ| * K) := by rw [one_mul]

/-- The risk-set moment integrands are integrable when `|Z| ≤ K` almost surely. -/
theorem integrable_riskMom_integrand_of_ae [IsFiniteMeasure P] (hY : Measurable Y)
    (hZ : Measurable Z) (hZK : ∀ᵐ ω ∂P, |Z ω| ≤ K) (k : ℕ) (s : ℝ) :
    Integrable (fun ω => atRisk s (Y ω) * Z ω ^ k * Real.exp (θ * Z ω)) P :=
  Integrable.of_bound (((measurable_atRisk.comp (measurable_const.prodMk hY)).mul
    (hZ.pow_const k)).mul (measurable_const.mul hZ).exp).aestronglyMeasurable _
    (riskMom_integrand_norm_le hZK k s)

/-- `L_k(s) ≤ K^k e^{|θ| K}` when `|Z| ≤ K` almost surely. -/
theorem riskMom_le_of_ae [IsProbabilityMeasure P] (hZK : ∀ᵐ ω ∂P, |Z ω| ≤ K) (k : ℕ)
    (s : ℝ) : riskMom P θ Y Z k s ≤ K ^ k * Real.exp (|θ| * K) := by
  have h := norm_integral_le_of_norm_le_const
    (riskMom_integrand_norm_le (Y := Y) (θ := θ) hZK k s)
  rw [probReal_univ, mul_one, Real.norm_eq_abs] at h
  exact (le_abs_self _).trans h

/-- The risk-set moments are measurable in the time variable. -/
theorem measurable_riskMom_of [IsFiniteMeasure P] (hY : Measurable Y) (hZ : Measurable Z)
    (k : ℕ) : Measurable (fun s => riskMom P θ Y Z k s) := by
  have hmeas : Measurable fun p : ℝ × Ω => atRisk p.1 (Y p.2) * Z p.2 ^ k
      * Real.exp (θ * Z p.2) :=
    ((measurable_atRisk.comp (measurable_fst.prodMk (hY.comp measurable_snd))).mul
      ((hZ.comp measurable_snd).pow_const k)).mul
      (measurable_const.mul (hZ.comp measurable_snd)).exp
  have hm : StronglyMeasurable (Function.uncurry fun (s : ℝ) (ω : Ω) =>
      atRisk s (Y ω) * Z ω ^ k * Real.exp (θ * Z ω)) := hmeas.stronglyMeasurable
  exact (hm.integral_prod_right (ν := P)).measurable

/-- The integrand of the efficient information, `(L₀ L₂ − L₁²)/L₀`. -/
def effInfoIntegrand (P : Measure Ω) (θ : ℝ) (Y Z : Ω → ℝ) (s : ℝ) : ℝ :=
  (riskMom P θ Y Z 0 s * riskMom P θ Y Z 2 s - riskMom P θ Y Z 1 s ^ 2) / riskMom P θ Y Z 0 s

theorem effInfo_eq_integral_effInfoIntegrand (Λ : Measure ℝ) :
    effInfo P Λ θ Y Z = ∫ s, effInfoIntegrand P θ Y Z s ∂Λ := rfl

/-- The weighted squared deviation `1{s ≤ Y} e^{θZ} (Z − c)²` is integrable. -/
theorem integrable_riskSet_sq [IsFiniteMeasure P] (hY : Measurable Y) (hZ : Measurable Z)
    (hZK : ∀ᵐ ω ∂P, |Z ω| ≤ K) (s c : ℝ) :
    Integrable (fun ω => atRisk s (Y ω) * Real.exp (θ * Z ω) * (Z ω - c) ^ 2) P := by
  have i0 := integrable_riskMom_integrand_of_ae (θ := θ) hY hZ hZK 0 s
  have i1 := integrable_riskMom_integrand_of_ae (θ := θ) hY hZ hZK 1 s
  have i2 := integrable_riskMom_integrand_of_ae (θ := θ) hY hZ hZK 2 s
  refine ((i2.sub (i1.const_mul (2 * c))).add (i0.const_mul (c ^ 2))).congr
    (Filter.Eventually.of_forall fun ω => ?_)
  simp only [Pi.add_apply, Pi.sub_apply]
  ring

/-- **The integrand of the efficient information is a weighted variance**: where `L₀(s) ≠ 0`,
`(L₀ L₂ − L₁²)/L₀ (s) = E[1{s ≤ Y} e^{θZ} (Z − a*(s))²]` with `a* = L₁/L₀`. -/
theorem effInfoIntegrand_eq [IsFiniteMeasure P] (hY : Measurable Y) (hZ : Measurable Z)
    (hZK : ∀ᵐ ω ∂P, |Z ω| ≤ K) {s : ℝ} (h0 : riskMom P θ Y Z 0 s ≠ 0) :
    effInfoIntegrand P θ Y Z s
      = ∫ ω, atRisk s (Y ω) * Real.exp (θ * Z ω) * (Z ω - aStar P θ Y Z s) ^ 2 ∂P := by
  have i0 := integrable_riskMom_integrand_of_ae (θ := θ) hY hZ hZK 0 s
  have i1 := integrable_riskMom_integrand_of_ae (θ := θ) hY hZ hZK 1 s
  have i2 := integrable_riskMom_integrand_of_ae (θ := θ) hY hZ hZK 2 s
  have hpt : ∀ ω, atRisk s (Y ω) * Real.exp (θ * Z ω) * (Z ω - aStar P θ Y Z s) ^ 2
      = (atRisk s (Y ω) * Z ω ^ 2 * Real.exp (θ * Z ω)
          - 2 * aStar P θ Y Z s * (atRisk s (Y ω) * Z ω ^ 1 * Real.exp (θ * Z ω)))
        + aStar P θ Y Z s ^ 2 * (atRisk s (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω)) := fun ω => by
    ring
  have hint : ∫ ω, atRisk s (Y ω) * Real.exp (θ * Z ω) * (Z ω - aStar P θ Y Z s) ^ 2 ∂P
      = riskMom P θ Y Z 2 s - 2 * aStar P θ Y Z s * riskMom P θ Y Z 1 s
        + aStar P θ Y Z s ^ 2 * riskMom P θ Y Z 0 s := by
    have i1c : Integrable (fun ω => 2 * aStar P θ Y Z s
        * (atRisk s (Y ω) * Z ω ^ 1 * Real.exp (θ * Z ω))) P := i1.const_mul _
    have i0c : Integrable (fun ω => aStar P θ Y Z s ^ 2
        * (atRisk s (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω))) P := i0.const_mul _
    have i21 : Integrable (fun ω => atRisk s (Y ω) * Z ω ^ 2 * Real.exp (θ * Z ω)
        - 2 * aStar P θ Y Z s * (atRisk s (Y ω) * Z ω ^ 1 * Real.exp (θ * Z ω))) P :=
      i2.sub i1c
    simp_rw [hpt]
    rw [integral_add i21 i0c, integral_sub i2 i1c, integral_const_mul, integral_const_mul]
    try rfl
  rw [hint]
  have ha : aStar P θ Y Z s * riskMom P θ Y Z 0 s = riskMom P θ Y Z 1 s :=
    div_mul_cancel₀ _ h0
  unfold effInfoIntegrand
  rw [div_eq_iff h0, ← ha]
  ring

/-- The integrand of the efficient information is nonnegative. -/
theorem effInfoIntegrand_nonneg [IsFiniteMeasure P] (hY : Measurable Y) (hZ : Measurable Z)
    (hZK : ∀ᵐ ω ∂P, |Z ω| ≤ K) (s : ℝ) : 0 ≤ effInfoIntegrand P θ Y Z s := by
  by_cases h0 : riskMom P θ Y Z 0 s = 0
  · simp only [effInfoIntegrand, h0, div_zero, le_refl]
  · rw [effInfoIntegrand_eq hY hZ hZK h0]
    exact integral_nonneg fun ω =>
      mul_nonneg (mul_nonneg (atRisk_nonneg _ _) (Real.exp_pos _).le) (sq_nonneg _)

/-- The integrand of the efficient information is bounded by `K² e^{|θ| K}`. -/
theorem effInfoIntegrand_le [IsProbabilityMeasure P] (hZK : ∀ᵐ ω ∂P, |Z ω| ≤ K) (s : ℝ) :
    effInfoIntegrand P θ Y Z s ≤ K ^ 2 * Real.exp (|θ| * K) := by
  have hB : 0 ≤ K ^ 2 * Real.exp (|θ| * K) := mul_nonneg (sq_nonneg K) (Real.exp_pos _).le
  by_cases h0 : riskMom P θ Y Z 0 s = 0
  · simp only [effInfoIntegrand, h0, div_zero]
    exact hB
  · have hL0 : 0 ≤ riskMom P θ Y Z 0 s := integral_nonneg fun ω => by
      rw [pow_zero, mul_one]
      exact mul_nonneg (atRisk_nonneg _ _) (Real.exp_pos _).le
    have hpos : 0 < riskMom P θ Y Z 0 s := lt_of_le_of_ne hL0 (Ne.symm h0)
    have e : effInfoIntegrand P θ Y Z s
        = riskMom P θ Y Z 2 s - riskMom P θ Y Z 1 s ^ 2 / riskMom P θ Y Z 0 s := by
      unfold effInfoIntegrand
      rw [sub_div, mul_div_cancel_left₀ _ h0]
    rw [e]
    have h1 : 0 ≤ riskMom P θ Y Z 1 s ^ 2 / riskMom P θ Y Z 0 s :=
      div_nonneg (sq_nonneg _) hpos.le
    linarith [riskMom_le_of_ae (Y := Y) (θ := θ) hZK 2 s]

/-- The integrand of the efficient information is measurable. -/
theorem measurable_effInfoIntegrand [IsFiniteMeasure P] (hY : Measurable Y)
    (hZ : Measurable Z) : Measurable (effInfoIntegrand P θ Y Z) := by
  have m0 := measurable_riskMom_of (P := P) (θ := θ) hY hZ 0
  have m1 := measurable_riskMom_of (P := P) (θ := θ) hY hZ 1
  have m2 := measurable_riskMom_of (P := P) (θ := θ) hY hZ 2
  exact ((m0.mul m2).sub (m1.pow_const 2)).div m0

/-- **POSITIVITY OF THE EFFICIENT INFORMATION** (van der Vaart's argument), for any law of
`(Y, Z)` with `|Z| ≤ K` a.s. and a finite `Λ`, if
* `Λ((−∞, τ]) ≠ 0`;
* for every `s ≤ τ`, the risk set `{Y ≥ s}` carries the whole law of `Z`: if `Z = c` almost surely
  on `{Y ≥ s}`, then `Z = c` almost surely; and
* `Z` is not almost surely constant (identifiability with constant `h`),
then `Ĩ = ∫ (L₀ L₂ − L₁²)/L₀ dΛ > 0`. -/
theorem effInfo_pos_of_riskSet [IsProbabilityMeasure P] {τ : ℝ} {Λ : Measure ℝ}
    [IsFiniteMeasure Λ] (hY : Measurable Y) (hZ : Measurable Z) (hZK : ∀ᵐ ω ∂P, |Z ω| ≤ K)
    (hΛτ : Λ (Set.Iic τ) ≠ 0)
    (hrisk : ∀ s ≤ τ, ∀ c : ℝ, (∀ᵐ ω ∂P, s ≤ Y ω → Z ω = c) → ∀ᵐ ω ∂P, Z ω = c)
    (hident : ∀ c : ℝ, ¬ ∀ᵐ ω ∂P, Z ω = c) :
    0 < effInfo P Λ θ Y Z := by
  have hgi : Integrable (effInfoIntegrand P θ Y Z) Λ :=
    Integrable.of_bound (measurable_effInfoIntegrand hY hZ).aestronglyMeasurable
      (K ^ 2 * Real.exp (|θ| * K)) (Filter.Eventually.of_forall fun s => by
        rw [Real.norm_eq_abs, abs_of_nonneg (effInfoIntegrand_nonneg hY hZ hZK s)]
        exact effInfoIntegrand_le hZK s)
  -- on `(−∞, τ]` the integrand does not vanish
  have hne : ∀ s ≤ τ, effInfoIntegrand P θ Y Z s ≠ 0 := by
    intro s hs hgs
    obtain ⟨c, hc⟩ : ∃ c : ℝ, ∀ᵐ ω ∂P, s ≤ Y ω → Z ω = c := by
      by_cases h0 : riskMom P θ Y Z 0 s = 0
      · -- the risk set is null
        refine ⟨0, ?_⟩
        have hnn : (0 : Ω → ℝ) ≤ fun ω => atRisk s (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω) :=
          fun ω => by
            show 0 ≤ atRisk s (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω)
            rw [pow_zero, mul_one]
            exact mul_nonneg (atRisk_nonneg _ _) (Real.exp_pos _).le
        filter_upwards [(integral_eq_zero_iff_of_nonneg hnn
          (integrable_riskMom_integrand_of_ae hY hZ hZK 0 s)).mp h0] with ω hω hsY
        have h1 : atRisk s (Y ω) * Z ω ^ 0 * Real.exp (θ * Z ω) = 0 := hω
        rw [atRisk_of_le hsY, pow_zero, one_mul, one_mul] at h1
        exact absurd h1 (Real.exp_pos _).ne'
      · -- `Z = a*(s)` almost surely on the risk set
        refine ⟨aStar P θ Y Z s, ?_⟩
        rw [effInfoIntegrand_eq hY hZ hZK h0] at hgs
        have hnn : (0 : Ω → ℝ) ≤ fun ω =>
            atRisk s (Y ω) * Real.exp (θ * Z ω) * (Z ω - aStar P θ Y Z s) ^ 2 := fun ω =>
          mul_nonneg (mul_nonneg (atRisk_nonneg _ _) (Real.exp_pos _).le) (sq_nonneg _)
        filter_upwards [(integral_eq_zero_iff_of_nonneg hnn
          (integrable_riskSet_sq hY hZ hZK s _)).mp hgs] with ω hω hsY
        have h1 : atRisk s (Y ω) * Real.exp (θ * Z ω) * (Z ω - aStar P θ Y Z s) ^ 2 = 0 := hω
        rw [atRisk_of_le hsY, one_mul] at h1
        have h2 := (mul_eq_zero.mp h1).resolve_left (Real.exp_pos _).ne'
        exact sub_eq_zero.mp ((pow_eq_zero_iff two_ne_zero).mp h2)
    exact hident c (hrisk s hs c hc)
  rw [effInfo_eq_integral_effInfoIntegrand, integral_pos_iff_support_of_nonneg
    (f := effInfoIntegrand P θ Y Z) (fun s => effInfoIntegrand_nonneg hY hZ hZK s) hgi]
  exact pos_iff_ne_zero.mpr fun h0 => hΛτ (measure_mono_null (fun s hs => hne s hs) h0)

end InfoPos

section PrintedCond

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Y D Z : Ω → ℝ} {θ K τ : ℝ}
  {lam : ℝ → ℝ} {μC ρ : Measure ℝ} {fC : ℝ → ℝ → ℝ} {pZ : ℝ → ℝ}

/-- `P(C ≥ s | Z = z) > 0` for every `s ≤ τ` when `P(C ≥ τ | Z = z) > 0`, for a censoring
density `f` w.r.t. `μ` describing the printed censoring law. -/
theorem censSurv_pos_of_tail {μ : Measure ℝ} {f : ℝ → ℝ → ℝ} (hf0 : ∀ v z, 0 ≤ f v z)
    (hfint : ∀ z, Integrable (fun v => f v z) μ)
    (hlint : ∀ (z : ℝ) {G : ℝ → ℝ≥0∞}, Measurable G →
      ∫⁻ v, G v * ENNReal.ofReal (f v z) ∂μ = ∫⁻ v, G v * ENNReal.ofReal (fC v z) ∂μC)
    {s z : ℝ} (hs : s ≤ τ) (hτ : 0 < ∫⁻ v in Set.Ici τ, ENNReal.ofReal (fC v z) ∂μC) :
    0 < censSurv μ f s z := by
  have hAm : Measurable fun u : ℝ => atRisk s u :=
    measurable_atRisk.comp (measurable_const.prodMk measurable_id')
  have hint : Integrable (fun u => atRisk s u * f u z) μ :=
    (hfint z).bdd_mul hAm.aestronglyMeasurable
      (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs]; exact abs_atRisk_le s u)
  have e : ENNReal.ofReal (censSurv μ f s z)
      = ∫⁻ u, ENNReal.ofReal (atRisk s u) * ENNReal.ofReal (fC u z) ∂μC := by
    rw [censSurv, ofReal_integral_eq_lintegral_ofReal hint
      (Filter.Eventually.of_forall fun u => mul_nonneg (atRisk_nonneg _ _) (hf0 u z)),
      ← hlint z hAm.ennreal_ofReal]
    exact lintegral_congr fun u => ENNReal.ofReal_mul (atRisk_nonneg _ _)
  have hle : ∫⁻ v in Set.Ici τ, ENNReal.ofReal (fC v z) ∂μC
      ≤ ∫⁻ u, ENNReal.ofReal (atRisk s u) * ENNReal.ofReal (fC u z) ∂μC := by
    rw [← lintegral_indicator measurableSet_Ici]
    refine lintegral_mono fun u => ?_
    by_cases hu : u ∈ Set.Ici τ
    · have h1 : atRisk s u = 1 := atRisk_of_le (hs.trans hu)
      simp [Set.indicator_of_mem hu, h1]
    · rw [Set.indicator_of_notMem hu]
      exact zero_le _
  have h2 := hτ.trans_le hle
  rw [← e] at h2
  exact ENNReal.ofReal_pos.mp h2

/-- **The risk sets before `τ` carry the whole covariate law** (van der Vaart's step
`P(Y ≥ s | Z) > 0`), for a law with `VdVModel`'s density (`hdens`) whose censoring law satisfies
`P(C ≥ τ | Z) > 0` almost surely: by the at-risk identity
`P(Y ≥ s | Z) = e^{−e^{θZ} Λ(s)} P(C ≥ s | Z) > 0` for `s ≤ τ`, so if `Z = c` almost surely on
`{Y ≥ s}`, then `Z = c` almost surely. -/
theorem ae_eq_const_of_riskSet {Λ μ : Measure ℝ} {f : ℝ → ℝ → ℝ} [IsFiniteMeasure Λ]
    [IsFiniteMeasure μ] (hZ : Measurable Z) (hΛ0 : ∀ t, Λ {t} = 0)
    (hfm : Measurable (Function.uncurry f)) (hf0 : ∀ v z, 0 ≤ f v z)
    (hfint : ∀ z, Integrable (fun v => f v z) μ)
    (hlint : ∀ (z : ℝ) {G : ℝ → ℝ≥0∞}, Measurable G →
      ∫⁻ v, G v * ENNReal.ofReal (f v z) ∂μ = ∫⁻ v, G v * ENNReal.ofReal (fC v z) ∂μC)
    (hdens : ∀ g : ℝ → ℝ → ℝ → ℝ≥0∞, Measurable (fun q : ℝ × ℝ × ℝ => g q.1 q.2.1 q.2.2) →
      ∫⁻ ω, g (Y ω) (D ω) (Z ω) ∂P
        = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω)) * g y 1 (Z ω) ∂Λ
            + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω)) * g y 0 (Z ω) ∂μ) ∂P)
    (hcond : ∀ᵐ ω ∂P, 0 < ∫⁻ v in Set.Ici τ, ENNReal.ofReal (fC v (Z ω)) ∂μC)
    {s c : ℝ} (hs : s ≤ τ) (hae : ∀ᵐ ω ∂P, s ≤ Y ω → Z ω = c) : ∀ᵐ ω ∂P, Z ω = c := by
  obtain ⟨B, hB⟩ : ∃ B : Set ℝ, B = {c}ᶜ := ⟨_, rfl⟩
  have hBm : MeasurableSet B := hB ▸ (measurableSet_singleton c).compl
  have hmemB : ∀ z, z ∈ B ↔ z ≠ c := fun z => by
    rw [hB]
    exact Set.mem_compl_singleton_iff
  have hAm : Measurable fun y : ℝ => ENNReal.ofReal (atRisk s y) :=
    (measurable_atRisk.comp (measurable_const.prodMk measurable_id')).ennreal_ofReal
  have hIm : Measurable fun z : ℝ => B.indicator (fun _ => (1 : ℝ≥0∞)) z :=
    measurable_const.indicator hBm
  have hg : Measurable (fun q : ℝ × ℝ × ℝ =>
      ENNReal.ofReal (atRisk s q.1) * B.indicator (fun _ => (1 : ℝ≥0∞)) q.2.2) :=
    (hAm.comp measurable_fst).mul (hIm.comp (measurable_snd.comp measurable_snd))
  -- the observed side vanishes: almost surely, `Z = c` on the risk set
  have hL : ∫⁻ ω, ENNReal.ofReal (atRisk s (Y ω)) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) ∂P
      = 0 := by
    calc ∫⁻ ω, ENNReal.ofReal (atRisk s (Y ω)) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) ∂P
        = ∫⁻ _, 0 ∂P := lintegral_congr_ae (by
          filter_upwards [hae] with ω hω
          show ENNReal.ofReal (atRisk s (Y ω)) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) = 0
          by_cases hsY : s ≤ Y ω
          · rw [Set.indicator_of_notMem (fun hm => (hmemB _).mp hm (hω hsY)), mul_zero]
          · rw [atRisk_of_lt (not_le.mp hsY), ENNReal.ofReal_zero, zero_mul])
      _ = 0 := lintegral_zero
  -- the model side: `P(Y ≥ s | Z) × 1{Z ≠ c}`, by the at-risk identity
  have hR : ∀ ω, (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω))
          * (ENNReal.ofReal (atRisk s y) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω)) ∂Λ
        + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω))
          * (ENNReal.ofReal (atRisk s y) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω)) ∂μ)
      = ENNReal.ofReal (Real.exp (-(Real.exp (θ * Z ω) * cumLam Λ s)) * censSurv μ f s (Z ω))
        * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) := by
    intro ω
    have m1 : Measurable fun y => ENNReal.ofReal (atRisk s y)
        * ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω)) :=
      hAm.mul (ENNReal.measurable_ofReal.comp ((measurable_coxDens Λ θ hfm (μ := μ)).comp
        (measurable_id.prodMk (measurable_const.prodMk measurable_const))))
    have m0 : Measurable fun y => ENNReal.ofReal (atRisk s y)
        * ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω)) :=
      hAm.mul (ENNReal.measurable_ofReal.comp ((measurable_coxDens Λ θ hfm (μ := μ)).comp
        (measurable_id.prodMk (measurable_const.prodMk measurable_const))))
    calc (∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω))
            * (ENNReal.ofReal (atRisk s y) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω)) ∂Λ
          + ∫⁻ y, ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω))
            * (ENNReal.ofReal (atRisk s y) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω)) ∂μ)
        = (∫⁻ y, ENNReal.ofReal (atRisk s y) * ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω))
              * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) ∂Λ
            + ∫⁻ y, ENNReal.ofReal (atRisk s y) * ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω))
              * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) ∂μ) := by
          congr 1 <;> exact lintegral_congr fun y => by ring
      _ = (∫⁻ y, ENNReal.ofReal (atRisk s y) * ENNReal.ofReal (coxDens Λ μ θ f y 1 (Z ω)) ∂Λ
            + ∫⁻ y, ENNReal.ofReal (atRisk s y) * ENNReal.ofReal (coxDens Λ μ θ f y 0 (Z ω))
              ∂μ) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) := by
          rw [lintegral_mul_const _ m1, lintegral_mul_const _ m0, add_mul]
      _ = ENNReal.ofReal (Real.exp (-(Real.exp (θ * Z ω) * cumLam Λ s))
            * censSurv μ f s (Z ω)) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) := by
          rw [atRisk_identity_lintegral Λ hΛ0 θ hfm hf0 hfint (Z ω) s]
  have e := hdens (fun y _ z => ENNReal.ofReal (atRisk s y) * B.indicator (fun _ => (1 : ℝ≥0∞)) z)
    hg
  have hzero : ∫⁻ ω, ENNReal.ofReal (Real.exp (-(Real.exp (θ * Z ω) * cumLam Λ s))
      * censSurv μ f s (Z ω)) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) ∂P = 0 := by
    rw [← lintegral_congr hR]
    exact e.symm.trans hL
  have hmeas : Measurable fun ω => ENNReal.ofReal (Real.exp (-(Real.exp (θ * Z ω)
      * cumLam Λ s)) * censSurv μ f s (Z ω)) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) :=
    (((((measurable_const.mul hZ).exp.mul measurable_const).neg.exp).mul
      ((measurable_censSurv hfm (μ := μ)).comp (measurable_const.prodMk hZ))).ennreal_ofReal).mul
      (hIm.comp hZ)
  filter_upwards [(lintegral_eq_zero_iff hmeas).mp hzero, hcond] with ω hω hpos
  by_contra hne
  have h1 : B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) = 1 :=
    Set.indicator_of_mem ((hmemB _).mpr hne) _
  have h2 : ENNReal.ofReal (Real.exp (-(Real.exp (θ * Z ω) * cumLam Λ s))
      * censSurv μ f s (Z ω)) * B.indicator (fun _ => (1 : ℝ≥0∞)) (Z ω) = 0 := hω
  rw [h1, mul_one, ENNReal.ofReal_eq_zero] at h2
  exact absurd h2 (not_le.mpr (mul_pos (Real.exp_pos _)
    (censSurv_pos_of_tail hf0 hfint hlint hs hpos)))

/-- **van der Vaart's Cox model under right censoring, with the CORRECTED end-time condition**:
the model as printed (`VdVPrinted`), with the printed end-time condition "`P(C ≥ τ) = P(C = τ) > 0`"
read CONDITIONALLY : `P(C ≥ τ | Z) = P(C = τ | Z) > 0` almost surely, together
with `Λ(τ) = ∫_{(−∞, τ]} λ > 0` (events can occur before `τ`; tacit in the reference, and
necessary: without it `Ĩ = 0`). All other fields, including the identifiability condition `ident`,
are those of `VdVPrinted`; the printed (marginal) reading is a consequence
(`VdVPrintedCond.toVdVPrinted`). -/
structure VdVPrintedCond (P : Measure Ω) (Y D Z : Ω → ℝ) (θ K τ : ℝ) (lam : ℝ → ℝ)
    (μC : Measure ℝ) (fC : ℝ → ℝ → ℝ) (ρ : Measure ℝ) (pZ : ℝ → ℝ) : Prop
    extends VdVPrintedCore P Y D Z θ K τ lam μC fC ρ pZ where
  /-- "a finite number `τ > 0`". -/
  τ_pos : 0 < τ
  /-- "the true conditional distribution of `T` given `Z` possesses a continuous Lebesgue
  density" (`e^{θz} λ e^{−e^{θz}Λ}`, i.e. `λ` continuous on `[0, τ]`). -/
  lam_cont : ContinuousOn lam (Set.Icc 0 τ)
  /-- `Z` has the density `p_Z` w.r.t. `ρ`. -/
  pZ_meas : Measurable pZ
  pZ_nonneg : ∀ z, 0 ≤ pZ z
  /-- "`P(C ≥ τ | Z) = P(C = τ | Z) > 0`", almost surely (the conditional reading). -/
  cens_tau_cond : ∀ᵐ ω ∂P, (∫⁻ v in Set.Ici τ, ENNReal.ofReal (fC v (Z ω)) ∂μC)
      = (∫⁻ v in {τ}, ENNReal.ofReal (fC v (Z ω)) ∂μC)
    ∧ 0 < ∫⁻ v in {τ}, ENNReal.ofReal (fC v (Z ω)) ∂μC
  /-- "`P(T > τ) > 0`". -/
  T_tau_pos : 0 < ∫⁻ z, ENNReal.ofReal (pZ z)
      * ENNReal.ofReal (Real.exp (-(Real.exp (θ * z) * printedCumHaz lam τ))) ∂ρ
  /-- "for any measurable function `h`, the probability that `Z ≠ h(Y)` is positive". -/
  ident : ∀ h : ℝ → ℝ, Measurable h → P {ω | Z ω ≠ h (Y ω)} ≠ 0
  /-- "events can occur before `τ`": `Λ(τ) = ∫_{(−∞, τ]} λ > 0` (tacit in the reference). -/
  cumHaz_tau_pos : 0 < printedCumHaz lam τ

/-- **The corrected model is a submodel of the printed one**: the conditional end-time condition
implies the printed (marginal) one, `P(C ≥ τ) = P(C = τ) > 0` (integrate over the law `p_Z · ρ` of
`Z`, `VdVPrintedCore.lintegral_comp_Z`). -/
theorem VdVPrintedCond.toVdVPrinted (h : VdVPrintedCond P Y D Z θ K τ lam μC fC ρ pZ) :
    VdVPrinted P Y D Z θ K τ lam μC fC ρ pZ := by
  haveI := h.μC_sigmaFinite
  have hfm' : Measurable fun q : ℝ × ℝ => ENNReal.ofReal (fC q.2 q.1) :=
    (h.fC_meas.comp measurable_swap).ennreal_ofReal
  have hA : Measurable fun z => ∫⁻ v in Set.Ici τ, ENNReal.ofReal (fC v z) ∂μC :=
    hfm'.lintegral_prod_right'
  have hB : Measurable fun z => ∫⁻ v in {τ}, ENNReal.ofReal (fC v z) ∂μC :=
    hfm'.lintegral_prod_right'
  refine
    { Y_meas := h.Y_meas
      D_meas := h.D_meas
      Z_meas := h.Z_meas
      D_bin := h.D_bin
      Z_bdd := h.Z_bdd
      lam_meas := h.lam_meas
      lam_nonneg := h.lam_nonneg
      τ_pos := h.τ_pos
      lam_supp := h.lam_supp
      lam_int := h.lam_int
      lam_cont := h.lam_cont
      μC_sigmaFinite := h.μC_sigmaFinite
      fC_meas := h.fC_meas
      fC_nonneg := h.fC_nonneg
      fC_int := h.fC_int
      fC_prob := h.fC_prob
      ρ_sigmaFinite := h.ρ_sigmaFinite
      pZ_meas := h.pZ_meas
      pZ_nonneg := h.pZ_nonneg
      density := h.density
      cens_tau := ?_
      cens_tau_pos := ?_
      T_tau_pos := h.T_tau_pos
      ident := h.ident }
  · rw [← h.toVdVPrintedCore.lintegral_comp_Z hA, ← h.toVdVPrintedCore.lintegral_comp_Z hB]
    exact lintegral_congr_ae (h.cens_tau_cond.mono fun ω hω => hω.1)
  · rw [← h.toVdVPrintedCore.lintegral_comp_Z hB]
    refine pos_iff_ne_zero.mpr fun h0 => ?_
    have hz := (lintegral_eq_zero_iff (hB.comp h.Z_meas)).mp h0
    have hF : ∀ᵐ ω ∂P, False := by
      filter_upwards [hz, h.cens_tau_cond] with ω h1 h2
      have h1' : (∫⁻ v in {τ}, ENNReal.ofReal (fC v (Z ω)) ∂μC) = 0 := h1
      exact h2.2.ne' h1'
    have hP0 : P Set.univ = 0 := by simpa using ae_iff.mp hF
    exact h.ident (fun _ => 0) measurable_const (measure_mono_null (Set.subset_univ _) hP0)

/-- **THE EFFICIENT INFORMATION IS POSITIVE, DERIVED** from van der Vaart's assumptions with the
corrected end-time condition (`VdVPrintedCond`), by his argument: `Ĩ > 0` for the baseline-hazard
measure `Λ = λ · Lebesgue`. Only constant `h` are used from the identifiability condition. -/
theorem VdVPrintedCond.effInfo_pos (h : VdVPrintedCond P Y D Z θ K τ lam μC fC ρ pZ)
    [IsProbabilityMeasure P] :
    0 < effInfo P (volume.withDensity fun s => ENNReal.ofReal (lam s)) θ Y Z := by
  obtain ⟨hΛfin, hΛ0, hcum, hlΛ⟩ := h.toVdVPrintedCore.baseline_props
  haveI := hΛfin
  obtain ⟨μ, f, hμfin, hfm, hf0, hfint, hfprob, hcens, hlint, -⟩ :=
    h.toVdVPrintedCore.exists_censoring
  haveI := hμfin
  have hdens := h.toVdVPrintedCore.density_of hΛ0 hcum hlΛ hfm hf0 hfint hfprob hcens hlint
  -- `P(C ≥ τ | Z) > 0` almost surely
  have hcond : ∀ᵐ ω ∂P, 0 < ∫⁻ v in Set.Ici τ, ENNReal.ofReal (fC v (Z ω)) ∂μC := by
    filter_upwards [h.cens_tau_cond] with ω hω
    rw [hω.1]
    exact hω.2
  refine effInfo_pos_of_riskSet (K := K) (τ := τ) h.Y_meas h.Z_meas h.Z_bdd ?_
    (fun s hs c hae => ae_eq_const_of_riskSet h.Z_meas hΛ0 hfm hf0 hfint hlint hdens hcond hs
      hae) ?_
  · -- `Λ((−∞, τ]) ≠ 0`, from `Λ(τ) > 0`
    intro hnull
    have h0 : cumLam (volume.withDensity fun s => ENNReal.ofReal (lam s)) τ = 0 := by
      unfold cumLam cum
      refine integral_eq_zero_of_ae ?_
      filter_upwards [measure_eq_zero_iff_ae_notMem.mp hnull] with t ht
      show atRisk t τ * 1 = 0
      rw [atRisk_of_lt (not_le.mp fun h' => ht (Set.mem_Iic.mpr h')), zero_mul]
    have hpos := h.cumHaz_tau_pos
    rw [← hcum τ, h0] at hpos
    exact lt_irrefl 0 hpos
  · -- identifiability, with constant `h`
    intro c hc
    exact h.ident (fun _ => c) measurable_const (ae_iff.mp hc)

/-- **THE BRIDGE WITHOUT `Ĩ ≠ 0`**: every law of van der Vaart's model with the corrected
end-time condition (`VdVPrintedCond`) satisfies `VdVModel` (almost-sure observation constraints),
for `Λ = λ · Lebesgue` and a finite dominating measure `μ` with a conditional censoring density
`f` describing the same censoring law. It is `VdVPrinted.toVdVModel` applied to
`VdVPrintedCond.toVdVPrinted`, with its input `Ĩ ≠ 0` supplied by `VdVPrintedCond.effInfo_pos`. -/
theorem VdVPrintedCond.toVdVModel (h : VdVPrintedCond P Y D Z θ K τ lam μC fC ρ pZ)
    [IsProbabilityMeasure P] :
    ∃ (μ : Measure ℝ) (f : ℝ → ℝ → ℝ),
      VdVModel P Y D Z θ K (volume.withDensity fun s => ENNReal.ofReal (lam s)) μ f ∧
        ∀ z, (μ.withDensity fun v => ENNReal.ofReal (f v z))
          = μC.withDensity fun v => ENNReal.ofReal (fC v z) :=
  h.toVdVPrinted.toVdVModel h.effInfo_pos.ne'

/-- **THE FULL STATEMENT FROM VAN DER VAART'S PRINTED MODEL (corrected end-time condition)**:
for every law of `VdVPrintedCond` there are a finite dominating measure `μ` and a conditional
censoring density `f` describing the printed censoring law such that the law satisfies
`VdVModel` for `Λ = λ · Lebesgue` (`VdVPrintedCond.toVdVModel`, with `Ĩ > 0` DERIVED), every
generator of the tangent set is the score of a QMD submodel, the closed tangent space is the
closed linear span of these scores, the θ-coordinate on it exists and is unique, and for it
`φ = Ĩ⁻¹ (ℓ̇ − B a*)` is the efficient influence function relative to the closed tangent space
(`VdVModel.cox_vdv_full`). -/
theorem VdVPrintedCond.cox_full (h : VdVPrintedCond P Y D Z θ K τ lam μC fC ρ pZ)
    [IsProbabilityMeasure P] :
    ∃ (μ : Measure ℝ) (f : ℝ → ℝ → ℝ)
      (hV : VdVModel P Y D Z θ K (volume.withDensity fun s => ENNReal.ofReal (lam s)) μ f),
      (∀ z, (μ.withDensity fun v => ENNReal.ofReal (f v z))
        = μC.withDensity fun v => ENNReal.ofReal (fC v z)) ∧
      (∀ x ∈ hV.qmdTangentSpec.carrier,
        IsQMDModelScore P Y D Z θ (volume.withDensity fun s => ENNReal.ofReal (lam s)) μ f x) ∧
      hV.closedTangent = TangentAbstract.tangentSpace hV.qmdTangentSpec ∧
      (∃! dψ : ↥hV.closedTangent →L[ℝ] ℝ,
        dψ ⟨hV.toCoxScoreLaw.thetaGen, hV.tangent_le_closedTangent
          (hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw)⟩ = 1 ∧
        ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
          dψ ⟨x, hV.tangent_le_closedTangent
            (hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx)⟩ = 0) ∧
      ∀ dψ : ↥hV.closedTangent →L[ℝ] ℝ,
        (dψ ⟨hV.toCoxScoreLaw.thetaGen, hV.tangent_le_closedTangent
          (hV.toCoxScoreLaw.thetaGen_mem_ref hV.toPW.toCensoringLaw)⟩ = 1 ∧
        ∀ x (hx : x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw),
          dψ ⟨x, hV.tangent_le_closedTangent
            (hV.toCoxScoreLaw.nuisGenRef_mem hV.toPW.toCensoringLaw hx)⟩ = 0) →
        Pathwise.IsEfficientInfluenceFunction P hV.closedTangent dψ
          hV.toCoxScoreLaw.eifC.toL2ZeroMean := by
  obtain ⟨μ, f, hV, hlaw⟩ := h.toVdVModel
  exact ⟨μ, f, hV, hlaw, hV.generator_isQMDModelScore, hV.closedTangent_eq_tangentSpace,
    hV.existsUnique_thetaCoord_closed, fun dψ hc => hV.cox_vdv_isEIF_closed dψ hc.1 hc.2⟩

end PrintedCond

end

end AutoEIF.CoxScoreOperator

/-! # Witness: a continuous-time Cox law with nontrivial censoring, and the audit mutations

`Ω = Bool × Bool × ℝ ∋ (z, d, y)`; `Z = 1{z}`, `Δ = 1{d}`, `Y = y`. `θ = log 2` (so
`e^{θZ} ∈ {1, 2}`), `Λ = ¼ · Lebesgue` on `[0, 1]` (absolutely continuous, no atoms). Given
`z` (probability ½ each), the observed law is

* events (`Δ = 1`) on `[0, 1)` with sub-density `f₁(z, y) = e^{θz} · ¼ · (1 − α_z y)`;
* censoring (`Δ = 0`) on `[0, 1)` with sub-density `f₀(z, y) = α_z − f₁(z, y) ≥ ¼`
  (genuine censoring before the end of follow-up);
* administrative censoring at `y = 1` (`= τ`) with mass `1 − α_z` (`P(C = τ) > 0`);

with `α_false = ½`, `α_true = ¾`, so `P(Y ≥ t | z) = 1 − α_z t` on `[0, 1]`: the crude hazard
of events is `f₁/(1 − α_z t) = e^{θz} · ¼ = e^{θz} dΛ/dt` -- proportional hazards, checked
below as the compensator identity for EVERY bounded measurable `k`. The two covariate groups
are censored at different rates, so the risk-set composition `a* = L₁/L₀` varies with time.

The last part shows that the witness IS a law of van der Vaart's model (`witness_vdv`: his density
with almost-sure observation constraints; `witness_vdvPW`: the pointwise-normalised form,
with the censoring law given by a density w.r.t. Lebesgue on `[0, 1)` plus the atom at `τ = 1`), so
the full-model headline with NO bounded-hazard hypothesis applies (`witness_vdv_isEIF`), its tangent
span is generated by the model's own submodel scores (`witness_tangent_connection`), and the
censoring scores are genuinely nonzero new directions (`witness_cens_score_ne_zero`,
`witness_cens_score_not_mem_tangent`).
-/

namespace AutoEIF.CoxScoreOperator

noncomputable section

namespace Witness

open scoped NNReal

/-- The sample space `ω = (z, d, y)`. -/
abbrev Om : Type := Bool × Bool × ℝ

def zv (z : Bool) : ℝ := cond z 1 0
def alpha (z : Bool) : ℝ := cond z (3 / 4) (1 / 2)
def ez (z : Bool) : ℝ := cond z 2 1
/-- Event sub-density. -/
def f1 (z : Bool) (y : ℝ) : ℝ := ez z * (1 / 4) * (1 - alpha z * y)
/-- Censoring sub-density before the end of follow-up. -/
def f0 (z : Bool) (y : ℝ) : ℝ := alpha z - f1 z y

def Zw (ω : Om) : ℝ := zv ω.1
def Dw (ω : Om) : ℝ := cond ω.2.1 1 0
def Yw (ω : Om) : ℝ := ω.2.2

def U01 : Measure ℝ := volume.restrict (Set.Ico (0 : ℝ) 1)
def evM (z : Bool) : Measure ℝ := U01.withDensity fun y => ENNReal.ofReal (f1 z y)
def ceM (z : Bool) : Measure ℝ :=
  U01.withDensity (fun y => ENNReal.ofReal (f0 z y))
    + Real.toNNReal (1 - alpha z) • Measure.dirac (1 : ℝ)
def armM (z : Bool) : Measure Om :=
  (2⁻¹ : ℝ≥0) • ((evM z).map (fun y => ((z, true, y) : Om))
    + (ceM z).map (fun y => ((z, false, y) : Om)))
/-- The witness law. -/
def Pw : Measure Om := armM false + armM true
def θw : ℝ := Real.log 2
/-- The baseline cumulative hazard measure, `¼ · Lebesgue` on `[0, 1]`. -/
def Λw : Measure ℝ := (4⁻¹ : ℝ≥0) • volume.restrict (Set.Icc (0 : ℝ) 1)

/-! ### Elementary facts -/

theorem exp_θw (z : Bool) : Real.exp (θw * zv z) = ez z := by
  cases z
  · simp [θw, zv, ez]
  · simp [θw, zv, ez, Real.exp_log]

theorem alpha_cases (z : Bool) : alpha z = 1 / 2 ∨ alpha z = 3 / 4 := by
  cases z
  · left; rfl
  · right; rfl

theorem alpha_le_one (z : Bool) : alpha z ≤ 1 := by
  rcases alpha_cases z with h | h <;> rw [h] <;> norm_num

theorem f1_nonneg (z : Bool) {y : ℝ} (_h0 : 0 ≤ y) (h1 : y ≤ 1) : 0 ≤ f1 z y := by
  cases z <;> simp only [f1, ez, alpha, cond_true, cond_false] <;> nlinarith

theorem f1_le (z : Bool) {y : ℝ} (h0 : 0 ≤ y) (_h1 : y ≤ 1) : f1 z y ≤ 1 := by
  cases z <;> simp only [f1, ez, alpha, cond_true, cond_false] <;> nlinarith

theorem f1_ge (z : Bool) {y : ℝ} (_h0 : 0 ≤ y) (h1 : y ≤ 1) : 1 / 8 ≤ f1 z y := by
  cases z <;> simp only [f1, ez, alpha, cond_true, cond_false] <;> nlinarith

theorem f0_ge (z : Bool) {y : ℝ} (h0 : 0 ≤ y) (_h1 : y ≤ 1) : 1 / 4 ≤ f0 z y := by
  cases z <;> simp only [f0, f1, ez, alpha, cond_true, cond_false] <;> nlinarith

theorem f0_le (z : Bool) {y : ℝ} (_h0 : 0 ≤ y) (h1 : y ≤ 1) : f0 z y ≤ 1 := by
  cases z <;> simp only [f0, f1, ez, alpha, cond_true, cond_false] <;> nlinarith

theorem measurable_f1 (z : Bool) : Measurable (f1 z) := by
  unfold f1; fun_prop

theorem measurable_f0 (z : Bool) : Measurable (f0 z) := by
  unfold f0 f1; fun_prop

instance : IsProbabilityMeasure U01 :=
  ⟨by simp [U01, Real.volume_Ico]⟩

theorem f1_integrable (z : Bool) : Integrable (f1 z) U01 :=
  Integrable.of_bound (measurable_f1 z).aestronglyMeasurable 1
    ((ae_restrict_mem measurableSet_Ico).mono fun y hy => by
      rw [Real.norm_eq_abs, abs_of_nonneg (f1_nonneg z hy.1 hy.2.le)]
      exact f1_le z hy.1 hy.2.le)

theorem f0_integrable (z : Bool) : Integrable (f0 z) U01 :=
  Integrable.of_bound (measurable_f0 z).aestronglyMeasurable 1
    ((ae_restrict_mem measurableSet_Ico).mono fun y hy => by
      rw [Real.norm_eq_abs, abs_of_nonneg ((by norm_num : (0:ℝ) ≤ 1 / 4).trans
        (f0_ge z hy.1 hy.2.le))]
      exact f0_le z hy.1 hy.2.le)

instance (z : Bool) : IsFiniteMeasure (evM z) :=
  isFiniteMeasure_withDensity_ofReal (f1_integrable z).hasFiniteIntegral

instance (z : Bool) : IsFiniteMeasure (ceM z) := by
  haveI := isFiniteMeasure_withDensity_ofReal (f0_integrable z).hasFiniteIntegral
  unfold ceM; infer_instance

instance (z : Bool) : IsFiniteMeasure (armM z) := by
  unfold armM; infer_instance

instance : IsFiniteMeasure Pw := by
  unfold Pw; infer_instance

/-! ### Integrating against the witness law -/

theorem integral_armM (z : Bool) (F : Om → ℝ) (hF : IsBM F) :
    ∫ ω, F ω ∂armM z = 2⁻¹ * (∫ y, f1 z y * F (z, true, y) ∂U01
      + ∫ y, f0 z y * F (z, false, y) ∂U01 + (1 - alpha z) * F (z, false, 1)) := by
  have hι1 : Measurable (fun y : ℝ => ((z, true, y) : Om)) :=
    measurable_const.prodMk (measurable_const.prodMk measurable_id)
  have hι0 : Measurable (fun y : ℝ => ((z, false, y) : Om)) :=
    measurable_const.prodMk (measurable_const.prodMk measurable_id)
  have hF0 : IsBM (fun y => F (z, false, y)) := hF.comp hι0
  have he : ∫ y, F (z, true, y) ∂evM z = ∫ y, f1 z y * F (z, true, y) ∂U01 := by
    unfold evM
    rw [integral_withDensity_eq_integral_toReal_smul (measurable_f1 z).ennreal_ofReal
      (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    refine integral_congr_ae ?_
    filter_upwards [ae_restrict_mem measurableSet_Ico] with y hy
    show (ENNReal.ofReal (f1 z y)).toReal • F (z, true, y) = f1 z y * F (z, true, y)
    rw [ENNReal.toReal_ofReal (f1_nonneg z hy.1 hy.2.le), smul_eq_mul]
  have hc : ∫ y, F (z, false, y) ∂ceM z
      = ∫ y, f0 z y * F (z, false, y) ∂U01 + (1 - alpha z) * F (z, false, 1) := by
    haveI := isFiniteMeasure_withDensity_ofReal (f0_integrable z).hasFiniteIntegral
    unfold ceM
    rw [integral_add_measure hF0.integrable hF0.integrable,
      integral_withDensity_eq_integral_toReal_smul (measurable_f0 z).ennreal_ofReal
        (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top),
      integral_smul_nnreal_measure, integral_dirac]
    congr 1
    · refine integral_congr_ae ?_
      filter_upwards [ae_restrict_mem measurableSet_Ico] with y hy
      show (ENNReal.ofReal (f0 z y)).toReal • F (z, false, y) = f0 z y * F (z, false, y)
      rw [ENNReal.toReal_ofReal ((by norm_num : (0:ℝ) ≤ 1 / 4).trans (f0_ge z hy.1 hy.2.le)),
        smul_eq_mul]
    · rw [NNReal.smul_def, smul_eq_mul, Real.coe_toNNReal _ (by linarith [alpha_le_one z])]
  unfold armM
  rw [integral_smul_nnreal_measure, integral_add_measure hF.integrable hF.integrable,
    integral_map hι1.aemeasurable hF.1.aestronglyMeasurable,
    integral_map hι0.aemeasurable hF.1.aestronglyMeasurable, he, hc, NNReal.smul_def,
    smul_eq_mul]
  push_cast
  ring

theorem integral_Pw (F : Om → ℝ) (hF : IsBM F) :
    ∫ ω, F ω ∂Pw = ∑ z : Bool, 2⁻¹ * (∫ y, f1 z y * F (z, true, y) ∂U01
      + ∫ y, f0 z y * F (z, false, y) ∂U01 + (1 - alpha z) * F (z, false, 1)) := by
  unfold Pw
  rw [integral_add_measure hF.integrable hF.integrable, integral_armM false F hF,
    integral_armM true F hF, Fintype.sum_bool]
  ring

theorem integral_U01_const (c : ℝ) : ∫ _y, c ∂U01 = c := by
  rw [integral_const, smul_eq_mul]
  simp [U01, Measure.real, Real.volume_Ico]

instance : IsProbabilityMeasure Pw := by
  constructor
  have hsum : ∀ z, ∫ y, f1 z y * 1 ∂U01 + ∫ y, f0 z y * 1 ∂U01 = alpha z := by
    intro z
    rw [← integral_add ((f1_integrable z).mul_const 1) ((f0_integrable z).mul_const 1)]
    have : (fun y => f1 z y * 1 + f0 z y * 1) = fun _ => alpha z := by
      funext y; unfold f0; ring
    rw [this, integral_U01_const]
  have h1 : ∫ _ω, (1 : ℝ) ∂Pw = 1 := by
    rw [integral_Pw (fun _ => 1) (IsBM.const 1)]
    simp only [Fintype.sum_bool]
    have ht := hsum true
    have hf := hsum false
    linear_combination (2⁻¹ : ℝ) * ht + (2⁻¹ : ℝ) * hf
  have h2 : (Pw Set.univ).toReal = 1 := by
    have := h1
    rw [integral_const, smul_eq_mul, mul_one] at this
    exact this
  rw [← ENNReal.ofReal_toReal (measure_ne_top Pw Set.univ), h2, ENNReal.ofReal_one]

instance : IsFiniteMeasure (volume.restrict (Set.Icc (0 : ℝ) 1)) :=
  isFiniteMeasure_restrict.mpr (by simp [Real.volume_Icc])

instance : IsFiniteMeasure Λw := by
  unfold Λw; infer_instance

theorem Λw_noAtoms (t : ℝ) : Λw {t} = 0 := by
  rw [Λw, Measure.smul_apply, Measure.restrict_apply (measurableSet_singleton t),
    measure_mono_null Set.inter_subset_left Real.volume_singleton, smul_zero]

theorem Λw_nonneg_support : Λw (Set.Iio 0) = 0 := by
  rw [Λw, Measure.smul_apply, Measure.restrict_apply measurableSet_Iio]
  have : Set.Iio (0 : ℝ) ∩ Set.Icc 0 1 = ∅ := by
    ext t; simp only [Set.mem_inter_iff, Set.mem_Iio, Set.mem_Icc, Set.mem_empty_iff_false,
      iff_false, not_and, not_le]
    intro h1 h2; linarith
  rw [this, measure_empty, smul_zero]

theorem cum_Λw (g : ℝ → ℝ) (y : ℝ) :
    cum Λw g y = 4⁻¹ * ∫ t in Set.Icc (0 : ℝ) 1, atRisk t y * g t := by
  unfold cum Λw
  rw [integral_smul_nnreal_measure, NNReal.smul_def, smul_eq_mul]
  push_cast
  ring

theorem measurable_cum_Λw {g : ℝ → ℝ} (hg : Measurable g) : Measurable (fun y => cum Λw g y) := by
  have hm : Measurable (Function.uncurry fun (y : ℝ) (s : ℝ) => atRisk s y * g s) :=
    (measurable_atRisk.comp (measurable_snd.prodMk measurable_fst)).mul (hg.comp measurable_snd)
  exact (hm.stronglyMeasurable.integral_prod_right (ν := Λw)).measurable

theorem isBM_cum_Λw {g : ℝ → ℝ} (hg : IsBM g) : IsBM (fun y => cum Λw g y) := by
  obtain ⟨hgm, C, hC⟩ := hg
  exact ⟨measurable_cum_Λw hgm, C * Λw.real Set.univ, fun y => abs_cum_le Λw hC y⟩

/-- `∫_{[0,1)} 1{t ≤ y} dy = 1 − t` for `t ∈ [0, 1]`. -/
theorem integral_atRisk_U01 {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    ∫ y, atRisk t y ∂U01 = 1 - t := by
  have e : (fun y => atRisk t y) = (Set.Ici t).indicator 1 := by
    funext y
    by_cases hty : t ≤ y
    · rw [atRisk_of_le hty, Set.indicator_of_mem (show y ∈ Set.Ici t from hty)]; rfl
    · rw [atRisk_of_lt (not_le.mp hty),
        Set.indicator_of_notMem (show y ∉ Set.Ici t from hty)]
  rw [e, integral_indicator_one measurableSet_Ici, U01,
    measureReal_restrict_apply measurableSet_Ici]
  have : Set.Ici t ∩ Set.Ico (0 : ℝ) 1 = Set.Ico t 1 := by
    ext y; simp only [Set.mem_inter_iff, Set.mem_Ici, Set.mem_Ico]
    constructor
    · rintro ⟨h1, -, h3⟩; exact ⟨h1, h3⟩
    · rintro ⟨h1, h3⟩; exact ⟨h1, ht.1.trans h1, h3⟩
  rw [this, Real.volume_real_Ico_of_le ht.2]

/-- Integrability on `[0, 1)` from a bound on `[0, 1]`. -/
theorem intU01 {F : ℝ → ℝ} (hF : Measurable F) (C : ℝ)
    (hC : ∀ y ∈ Set.Icc (0 : ℝ) 1, |F y| ≤ C) : Integrable F U01 :=
  Integrable.of_bound hF.aestronglyMeasurable C
    ((ae_restrict_mem measurableSet_Ico).mono fun y hy => by
      rw [Real.norm_eq_abs]; exact hC y ⟨hy.1, hy.2.le⟩)

/-- The one-dimensional identity behind the compensator: for bounded measurable `g`,
`α ∫_{[0,1)} (∫_{(−∞,y]} g dΛ) dy + (1 − α) ∫_{(−∞,1]} g dΛ = ∫_{[0,1)} ¼ (1 − α t) g(t) dt`. -/
theorem key_1d (g : ℝ → ℝ) (hg : IsBM g) (α : ℝ) :
    α * ∫ y, cum Λw g y ∂U01 + (1 - α) * cum Λw g 1
      = ∫ t, 4⁻¹ * (1 - α * t) * g t ∂U01 := by
  set w : ℝ → ℝ := fun t => ∫ y, atRisk t y ∂U01 with hw
  have hwm : Measurable w := by
    have hs : StronglyMeasurable (Function.uncurry fun (t : ℝ) (y : ℝ) => atRisk t y) :=
      measurable_atRisk.stronglyMeasurable
    exact (hs.integral_prod_right (ν := U01)).measurable
  have hwb : IsBM w :=
    ⟨hwm, 1, fun t => CoxScoreLawPW.abs_integral_le_of_abs_le fun y => abs_atRisk_le t y⟩
  have hA : ∫ y, cum Λw g y ∂U01 = 4⁻¹ * ∫ t in Set.Icc (0 : ℝ) 1, w t * g t := by
    simp only [cum_Λw]
    rw [integral_const_mul]
    congr 1
    have hint : Integrable (Function.uncurry fun (y : ℝ) (t : ℝ) => atRisk t y * g t)
        (U01.prod (volume.restrict (Set.Icc (0 : ℝ) 1))) :=
      ((isBM_atRisk measurable_snd measurable_fst).mul (hg.comp measurable_snd)).integrable
    rw [integral_integral_swap hint]
    refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
    show ∫ y, atRisk t y * g t ∂U01 = w t * g t
    rw [integral_mul_const]
  have hB : cum Λw g 1 = 4⁻¹ * ∫ t in Set.Icc (0 : ℝ) 1, g t := by
    rw [cum_Λw]
    congr 1
    refine setIntegral_congr_fun measurableSet_Icc (fun t ht => ?_)
    show atRisk t 1 * g t = g t
    rw [atRisk_of_le ht.2, one_mul]
  have hC : ∫ t, 4⁻¹ * (1 - α * t) * g t ∂U01
      = ∫ t in Set.Icc (0 : ℝ) 1, (α * (4⁻¹ * (w t * g t)) + (1 - α) * (4⁻¹ * g t)) := by
    rw [U01, ← integral_Icc_eq_integral_Ico]
    refine setIntegral_congr_fun measurableSet_Icc (fun t ht => ?_)
    show 4⁻¹ * (1 - α * t) * g t = α * (4⁻¹ * (w t * g t)) + (1 - α) * (4⁻¹ * g t)
    have hwt : w t = 1 - t := integral_atRisk_U01 ht
    rw [hwt]; ring
  rw [hC, integral_add (((hwb.mul hg).integrable.const_mul _).const_mul _)
    ((hg.integrable.const_mul _).const_mul _), integral_const_mul, integral_const_mul,
    integral_const_mul, integral_const_mul, hA, hB]

/-! ### The witness satisfies the hypotheses -/

theorem measurable_Zw : Measurable Zw := (measurable_of_countable zv).comp measurable_fst

theorem measurable_Dw : Measurable Dw :=
  (measurable_of_countable (fun b : Bool => cond b (1 : ℝ) 0)).comp
    (measurable_fst.comp measurable_snd)

theorem measurable_Yw : Measurable Yw := measurable_snd.comp measurable_snd

theorem abs_zv_le (z : Bool) : |zv z| ≤ 1 := by cases z <;> simp [zv]

theorem abs_Zw_le (ω : Om) : |Zw ω| ≤ 1 := abs_zv_le ω.1

theorem Dw_bin (ω : Om) : Dw ω = 0 ∨ Dw ω = 1 := by
  rcases ω with ⟨z, d, y⟩
  cases d
  · left; rfl
  · right; rfl

theorem abs_Dw_le (ω : Om) : |Dw ω| ≤ 1 := by
  rcases Dw_bin ω with e | e <;> rw [e] <;> norm_num

/-- **The compensator identity holds at the witness**, for every bounded measurable `k`. -/
theorem witness_compensator (k : ℝ → ℝ → ℝ) (hk : MartDir 1 k) :
    ∫ ω, Dw ω * k (Yw ω) (Zw ω) ∂Pw
      = ∫ ω, Real.exp (θw * Zw ω) * cum Λw (fun t => k t (Zw ω)) (Yw ω) ∂Pw := by
  have hk' := hk
  obtain ⟨hkm, C, hC⟩ := hk'
  have hL : IsBM (fun ω => Dw ω * k (Yw ω) (Zw ω)) :=
    IsBM.mul (⟨measurable_Dw, 1, abs_Dw_le⟩ : IsBM Dw)
      ⟨hkm.comp (measurable_Yw.prodMk measurable_Zw), C, fun ω => hC _ _ (abs_Zw_le ω)⟩
  have hE : IsBM (fun ω => Real.exp (θw * Zw ω)) :=
    ⟨(measurable_const.mul measurable_Zw).exp, Real.exp (|θw| * 1), fun ω => by
      rw [abs_of_pos (Real.exp_pos _)]; exact exp_le_of_abs_le θw (abs_Zw_le ω)⟩
  have hR : IsBM (fun ω => Real.exp (θw * Zw ω) * cum Λw (fun t => k t (Zw ω)) (Yw ω)) :=
    hE.mul ⟨(measurable_cum Λw hkm).comp (measurable_Yw.prodMk measurable_Zw),
      C * Λw.real Set.univ, fun ω => abs_cum_le Λw (fun t => hC t _ (abs_Zw_le ω)) _⟩
  rw [integral_Pw _ hL, integral_Pw _ hR]
  refine Finset.sum_congr rfl (fun z _ => ?_)
  have hg : IsBM (fun t => k t (zv z)) :=
    ⟨hkm.comp (measurable_id.prodMk measurable_const), C, fun t => hC t _ (abs_zv_le z)⟩
  have hcum := isBM_cum_Λw hg
  show 2⁻¹ * (∫ y, f1 z y * (cond true (1 : ℝ) 0 * k y (zv z)) ∂U01
      + ∫ y, f0 z y * (cond false (1 : ℝ) 0 * k y (zv z)) ∂U01
      + (1 - alpha z) * (cond false (1 : ℝ) 0 * k 1 (zv z)))
    = 2⁻¹ * (∫ y, f1 z y * (Real.exp (θw * zv z) * cum Λw (fun t => k t (zv z)) y) ∂U01
      + ∫ y, f0 z y * (Real.exp (θw * zv z) * cum Λw (fun t => k t (zv z)) y) ∂U01
      + (1 - alpha z) * (Real.exp (θw * zv z) * cum Λw (fun t => k t (zv z)) 1))
  simp only [cond_true, cond_false, one_mul, zero_mul, mul_zero, integral_zero, add_zero,
    exp_θw]
  congr 1
  obtain ⟨hcm, Cc, hCc⟩ := hcum
  have i1 : Integrable (fun y => f1 z y * (ez z * cum Λw (fun t => k t (zv z)) y)) U01 :=
    intU01 ((measurable_f1 z).mul (measurable_const.mul hcm)) (1 * (2 * Cc)) fun y hy => by
      rw [abs_mul, abs_mul]
      have hez : |ez z| ≤ 2 := by cases z <;> simp [ez]
      have hf : |f1 z y| ≤ 1 := by
        rw [abs_of_nonneg (f1_nonneg z hy.1 hy.2)]; exact f1_le z hy.1 hy.2
      have hc0 : 0 ≤ Cc := (abs_nonneg _).trans (hCc 0)
      exact mul_le_mul hf (mul_le_mul hez (hCc y) (abs_nonneg _) (by norm_num)) (by positivity)
        (by norm_num)
  have i0 : Integrable (fun y => f0 z y * (ez z * cum Λw (fun t => k t (zv z)) y)) U01 :=
    intU01 ((measurable_f0 z).mul (measurable_const.mul hcm)) (1 * (2 * Cc)) fun y hy => by
      rw [abs_mul, abs_mul]
      have hez : |ez z| ≤ 2 := by cases z <;> simp [ez]
      have hf : |f0 z y| ≤ 1 := by
        rw [abs_of_nonneg ((by norm_num : (0:ℝ) ≤ 1 / 4).trans (f0_ge z hy.1 hy.2))]
        exact f0_le z hy.1 hy.2
      have hc0 : 0 ≤ Cc := (abs_nonneg _).trans (hCc 0)
      exact mul_le_mul hf (mul_le_mul hez (hCc y) (abs_nonneg _) (by norm_num)) (by positivity)
        (by norm_num)
  rw [← integral_add i1 i0]
  have e1 : (fun y => f1 z y * (ez z * cum Λw (fun t => k t (zv z)) y)
      + f0 z y * (ez z * cum Λw (fun t => k t (zv z)) y))
      = fun y => (ez z * alpha z) * cum Λw (fun t => k t (zv z)) y := by
    funext y; unfold f0; ring
  rw [e1, integral_const_mul]
  have e3 : ∫ y, f1 z y * k y (zv z) ∂U01
      = ez z * ∫ t, 4⁻¹ * (1 - alpha z * t) * k t (zv z) ∂U01 := by
    rw [← integral_const_mul]
    congr 1; funext t; unfold f1; ring
  rw [e3, ← key_1d (fun t => k t (zv z)) hg (alpha z)]
  ring

/-- The risk-set moments of the witness on `[0, 1]`:
`L_k(t) = ½ Σ_z zᵏ e^{θz} (1 − α_z t)`. -/
theorem riskMom_w (k : ℕ) {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    riskMom Pw θw Yw Zw k t
      = 2⁻¹ * (zv true ^ k * ez true * (1 - alpha true * t)
          + zv false ^ k * ez false * (1 - alpha false * t)) := by
  have hF : IsBM (fun ω : Om => atRisk t (Yw ω) * Zw ω ^ k * Real.exp (θw * Zw ω)) :=
    ((isBM_atRisk measurable_const measurable_Yw).mul
      ⟨measurable_Zw.pow_const k, 1, fun ω => by
        rw [abs_pow]; exact pow_le_one₀ (abs_nonneg _) (abs_Zw_le ω)⟩).mul
      ⟨(measurable_const.mul measurable_Zw).exp, Real.exp (|θw| * 1), fun ω => by
        rw [abs_of_pos (Real.exp_pos _)]; exact exp_le_of_abs_le θw (abs_Zw_le ω)⟩
  unfold riskMom
  rw [integral_Pw _ hF, Fintype.sum_bool]
  have arm : ∀ z : Bool,
      ∫ y, f1 z y * (atRisk t y * zv z ^ k * Real.exp (θw * zv z)) ∂U01
        + ∫ y, f0 z y * (atRisk t y * zv z ^ k * Real.exp (θw * zv z)) ∂U01
        + (1 - alpha z) * (atRisk t 1 * zv z ^ k * Real.exp (θw * zv z))
      = zv z ^ k * ez z * (1 - alpha z * t) := by
    intro z
    rw [exp_θw, atRisk_of_le ht.2]
    have hat : IsBM (fun y => atRisk t y) := isBM_atRisk measurable_const measurable_id
    have hrest : ∀ y, |atRisk t y * zv z ^ k * ez z| ≤ 2 := by
      intro y
      rw [abs_mul, abs_mul, abs_pow]
      have b1 := abs_atRisk_le t y
      have b2 : |zv z| ^ k ≤ 1 := pow_le_one₀ (abs_nonneg _) (abs_zv_le z)
      have b3 : |ez z| ≤ 2 := by cases z <;> simp [ez]
      calc |atRisk t y| * |zv z| ^ k * |ez z| ≤ 1 * 1 * 2 := by gcongr
        _ = 2 := by norm_num
    have hrm : Measurable (fun y => atRisk t y * zv z ^ k * ez z) :=
      (hat.1.mul_const _).mul_const _
    have j1 : Integrable (fun y => f1 z y * (atRisk t y * zv z ^ k * ez z)) U01 :=
      intU01 ((measurable_f1 z).mul hrm) 2 fun y hy => by
        have a1 : |f1 z y| ≤ 1 := by
          rw [abs_of_nonneg (f1_nonneg z hy.1 hy.2)]; exact f1_le z hy.1 hy.2
        rw [abs_mul]
        calc |f1 z y| * |atRisk t y * zv z ^ k * ez z| ≤ 1 * 2 :=
              mul_le_mul a1 (hrest y) (abs_nonneg _) zero_le_one
          _ = 2 := by norm_num
    have j0 : Integrable (fun y => f0 z y * (atRisk t y * zv z ^ k * ez z)) U01 :=
      intU01 ((measurable_f0 z).mul hrm) 2 fun y hy => by
        have a1 : |f0 z y| ≤ 1 := by
          rw [abs_of_nonneg ((by norm_num : (0:ℝ) ≤ 1 / 4).trans (f0_ge z hy.1 hy.2))]
          exact f0_le z hy.1 hy.2
        rw [abs_mul]
        calc |f0 z y| * |atRisk t y * zv z ^ k * ez z| ≤ 1 * 2 :=
              mul_le_mul a1 (hrest y) (abs_nonneg _) zero_le_one
          _ = 2 := by norm_num
    rw [← integral_add j1 j0]
    have e : (fun y => f1 z y * (atRisk t y * zv z ^ k * ez z)
        + f0 z y * (atRisk t y * zv z ^ k * ez z))
        = fun y => (alpha z * (zv z ^ k * ez z)) * atRisk t y := by
      funext y; unfold f0; ring
    rw [e, integral_const_mul, integral_atRisk_U01 ht]
    ring
  have at1 := arm true
  have af := arm false
  simp only [Yw, Zw] at at1 af ⊢
  rw [at1, af]
  ring

theorem L0_w {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) 1) : riskMom Pw θw Yw Zw 0 t = 3 / 2 - t := by
  rw [riskMom_w 0 ht]; simp [zv, ez, alpha]; ring

theorem L1_w {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) 1) : riskMom Pw θw Yw Zw 1 t = 1 - 3 / 4 * t := by
  rw [riskMom_w 1 ht]; simp [zv, ez, alpha]

theorem L2_w {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) 1) : riskMom Pw θw Yw Zw 2 t = 1 - 3 / 4 * t := by
  rw [riskMom_w 2 ht]; simp [zv, ez, alpha]

/-- A property failing on all of `[0, 1]` does not hold `Λw`-a.e. -/
theorem not_ae_Λw {p : ℝ → Prop} (h : ∀ t ∈ Set.Icc (0 : ℝ) 1, ¬ p t) : ¬ ∀ᵐ t ∂Λw, p t := by
  intro hae
  rw [ae_iff] at hae
  have hsub : Set.Icc (0 : ℝ) 1 ⊆ {t | ¬ p t} := fun t ht => h t ht
  have h0 : Λw (Set.Icc (0 : ℝ) 1) = 0 := measure_mono_null hsub hae
  rw [Λw, Measure.smul_apply, Measure.restrict_apply measurableSet_Icc, Set.inter_self,
    Real.volume_Icc] at h0
  norm_num at h0

theorem setIntegral_Λw (f : ℝ → ℝ) : ∫ t, f t ∂Λw = 4⁻¹ * ∫ t in Set.Icc (0 : ℝ) 1, f t := by
  unfold Λw
  rw [integral_smul_nnreal_measure, NNReal.smul_def, smul_eq_mul]
  push_cast; ring

/-- `∫_{[0,1]} g ≥ c` from `g ≥ c` and continuity on `[0, 1]`. -/
theorem setIntegral_Icc_ge {g : ℝ → ℝ} (hg : ContinuousOn g (Set.Icc (0 : ℝ) 1)) {c : ℝ}
    (hc : ∀ t ∈ Set.Icc (0 : ℝ) 1, c ≤ g t) : c ≤ ∫ t in Set.Icc (0 : ℝ) 1, g t := by
  have h1 : ∫ _t in Set.Icc (0 : ℝ) 1, c = c := by
    rw [setIntegral_const, smul_eq_mul, Measure.real, Real.volume_Icc]; simp
  calc c = ∫ _t in Set.Icc (0 : ℝ) 1, c := h1.symm
    _ ≤ ∫ t in Set.Icc (0 : ℝ) 1, g t :=
        setIntegral_mono_on (integrableOn_const (by simp [Real.volume_Icc]))
          hg.integrableOn_Icc measurableSet_Icc hc

/-- **The efficient information of the witness is positive**: `Ĩ ≥ 1/96`. -/
theorem effInfo_w_pos : 0 < effInfo Pw Λw θw Yw Zw := by
  unfold effInfo
  rw [setIntegral_Λw]
  have hset : ∫ t in Set.Icc (0 : ℝ) 1,
      (riskMom Pw θw Yw Zw 0 t * riskMom Pw θw Yw Zw 2 t - riskMom Pw θw Yw Zw 1 t ^ 2)
        / riskMom Pw θw Yw Zw 0 t
      = ∫ t in Set.Icc (0 : ℝ) 1, (1 - 3 / 4 * t) * (1 / 2 - 1 / 4 * t) / (3 / 2 - t) := by
    refine setIntegral_congr_fun measurableSet_Icc (fun t ht => ?_)
    show (riskMom Pw θw Yw Zw 0 t * riskMom Pw θw Yw Zw 2 t - riskMom Pw θw Yw Zw 1 t ^ 2)
        / riskMom Pw θw Yw Zw 0 t = (1 - 3 / 4 * t) * (1 / 2 - 1 / 4 * t) / (3 / 2 - t)
    rw [L0_w ht, L1_w ht, L2_w ht]
    congr 1; ring
  rw [hset]
  have hcont : ContinuousOn (fun t : ℝ => (1 - 3 / 4 * t) * (1 / 2 - 1 / 4 * t) / (3 / 2 - t))
      (Set.Icc (0 : ℝ) 1) :=
    ContinuousOn.div (by fun_prop) (by fun_prop) (fun t ht => by linarith [ht.2])
  have hlow := setIntegral_Icc_ge hcont (c := 1 / 24) (fun t ht => by
    obtain ⟨h0, h1⟩ := ht
    rw [le_div_iff₀ (by linarith)]
    nlinarith)
  linarith

/-- **The witness law satisfies every hypothesis** (`K = 1`, `θ = log 2`). -/
theorem witness_law : CoxScoreLawPW Pw Yw Dw Zw θw 1 Λw where
  Y_meas := measurable_Yw
  D_meas := measurable_Dw
  Z_meas := measurable_Zw
  D_bin := Dw_bin
  Z_bdd := abs_Zw_le
  Λ_finite := inferInstance
  Λ_noAtoms := Λw_noAtoms
  compensator := witness_compensator
  info_ne := effInfo_w_pos.ne'

/-- **Non-vacuity**: the headline applies to the witness (a θ-coordinate exists and the
candidate is the EIF relative to it). -/
theorem witness_isEIF : ∃ dψ : ↥witness_law.tangent →L[ℝ] ℝ,
    Pathwise.IsEfficientInfluenceFunction Pw witness_law.tangent dψ
      witness_law.eifC.toL2ZeroMean := by
  obtain ⟨dψ, h1, h0⟩ := witness_law.exists_thetaCoord
  exact ⟨dψ, witness_law.cox_score_operator_isEIF dψ h1 h0⟩

/-! ### Non-degeneracy and audit mutations at the witness -/

/-- **Nontrivial risk sets**: the projection direction `a* = L₁/L₀` varies with time
(`a*(0) = 2/3`, `a*(1) = 1/2`): the covariate mix of the risk set changes. -/
theorem witness_aStar_varies : aStar Pw θw Yw Zw 0 = 2 / 3 ∧ aStar Pw θw Yw Zw 1 = 1 / 2 := by
  have h0 : (0 : ℝ) ∈ Set.Icc (0 : ℝ) 1 := ⟨le_rfl, by norm_num⟩
  have h1 : (1 : ℝ) ∈ Set.Icc (0 : ℝ) 1 := ⟨by norm_num, le_rfl⟩
  unfold aStar
  rw [L1_w h0, L0_w h0, L1_w h1, L0_w h1]
  constructor <;> norm_num

/-- **Nonzero nuisance projection**: `‖B a*‖² > 0` at the witness. -/
theorem witness_projection_pos :
    0 < ∫ ω, scoreOp Λw θw Yw Dw Zw (aStar Pw θw Yw Zw) ω
      * scoreOp Λw θw Yw Dw Zw (aStar Pw θw Yw Zw) ω ∂Pw := by
  rw [witness_law.projection_sq, setIntegral_Λw]
  have hset : ∫ t in Set.Icc (0 : ℝ) 1, aStar Pw θw Yw Zw t * riskMom Pw θw Yw Zw 1 t
      = ∫ t in Set.Icc (0 : ℝ) 1, (1 - 3 / 4 * t) * (1 - 3 / 4 * t) / (3 / 2 - t) := by
    refine setIntegral_congr_fun measurableSet_Icc (fun t ht => ?_)
    show aStar Pw θw Yw Zw t * riskMom Pw θw Yw Zw 1 t
      = (1 - 3 / 4 * t) * (1 - 3 / 4 * t) / (3 / 2 - t)
    unfold aStar
    rw [L1_w ht, L0_w ht]
    ring
  rw [hset]
  have hcont : ContinuousOn (fun t : ℝ => (1 - 3 / 4 * t) * (1 - 3 / 4 * t) / (3 / 2 - t))
      (Set.Icc (0 : ℝ) 1) :=
    ContinuousOn.div (by fun_prop) (by fun_prop) (fun t ht => by linarith [ht.2])
  have hlow := setIntegral_Icc_ge hcont (c := 1 / 24) (fun t ht => by
    obtain ⟨h0, h1⟩ := ht
    rw [le_div_iff₀ (by linarith)]
    nlinarith)
  linarith

/-- `L₁ ≠ 0` on a `Λ`-positive set at the witness. -/
theorem witness_L1_not_ae_zero : ¬ ∀ᵐ t ∂Λw, riskMom Pw θw Yw Zw 1 t = 0 :=
  not_ae_Λw fun t ht => by rw [L1_w ht]; linarith [ht.2]

/-- **Mutation: no projection** (the parametric score `ℓ̇` itself, as if `Λ` were known) is
NOT orthogonal to the nuisance scores. -/
theorem witness_no_projection_fails :
    ¬ ∀ b, TimeDir b → ∫ ω, (ellDot Λw θw Yw Dw Zw ω - scoreOp Λw θw Yw Dw Zw (fun _ => 0) ω)
        * scoreOp Λw θw Yw Dw Zw b ω ∂Pw = 0 := by
  rw [witness_law.orth_iff (IsBM.const 0)]
  intro hae
  apply witness_L1_not_ae_zero
  filter_upwards [hae] with t ht
  rw [← ht, mul_zero]

/-- **Mutation: sign flip** (`ℓ̇ + B a*`) is NOT orthogonal to the nuisance scores. -/
theorem witness_sign_flip_fails :
    ¬ ∀ b, TimeDir b → ∫ ω, (ellDot Λw θw Yw Dw Zw ω
        - scoreOp Λw θw Yw Dw Zw (fun t => -aStar Pw θw Yw Zw t) ω)
        * scoreOp Λw θw Yw Dw Zw b ω ∂Pw = 0 := by
  have hd : TimeDir (fun t => -aStar Pw θw Yw Zw t) :=
    (IsBM.const 0).sub witness_law.aStar_timeDir.isBM |> fun h => by
      obtain ⟨hm, C, hC⟩ := h
      exact ⟨by simpa using hm, C, fun t => by simpa using hC t⟩
  rw [witness_law.orth_iff hd]
  intro hae
  apply witness_L1_not_ae_zero
  filter_upwards [hae] with t ht
  have h2 := witness_law.L0_mul_aStar t
  have : riskMom Pw θw Yw Zw 0 t * -aStar Pw θw Yw Zw t = -riskMom Pw θw Yw Zw 1 t := by
    rw [mul_neg, h2]
  linarith

/-- **Mutation: wrong information operator** (`(B*B)⁻¹ a = a/L₂` instead of `a/L₀`, i.e.
direction `L₁/L₂`) is NOT orthogonal to the nuisance scores. -/
theorem witness_wrong_operator_fails :
    ¬ ∀ b, TimeDir b → ∫ ω, (ellDot Λw θw Yw Dw Zw ω - scoreOp Λw θw Yw Dw Zw
        (fun t => riskMom Pw θw Yw Zw 1 t / riskMom Pw θw Yw Zw 2 t) ω)
        * scoreOp Λw θw Yw Dw Zw b ω ∂Pw = 0 := by
  have hm : Measurable (fun t => riskMom Pw θw Yw Zw 1 t / riskMom Pw θw Yw Zw 2 t) :=
    (witness_law.measurable_riskMom 1).div (witness_law.measurable_riskMom 2)
  have hd : TimeDir (fun t => riskMom Pw θw Yw Zw 1 t / riskMom Pw θw Yw Zw 2 t) := by
    refine ⟨hm, 1, fun t => ?_⟩
    show |riskMom Pw θw Yw Zw 1 t / riskMom Pw θw Yw Zw 2 t| ≤ 1
    by_cases h2 : riskMom Pw θw Yw Zw 2 t = 0
    · rw [h2, div_zero, abs_zero]; norm_num
    · have hpos : 0 < riskMom Pw θw Yw Zw 2 t := lt_of_le_of_ne
        (CoxScoreLawPW.riskMom_two_nonneg t) (Ne.symm h2)
      rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos, one_mul]
      -- |L₁| ≤ L₂ here because Z ∈ {0,1}: Z = Z²
      have e : riskMom Pw θw Yw Zw 1 t = riskMom Pw θw Yw Zw 2 t := by
        unfold riskMom
        refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
        show atRisk t (Yw ω) * Zw ω ^ 1 * Real.exp (θw * Zw ω)
          = atRisk t (Yw ω) * Zw ω ^ 2 * Real.exp (θw * Zw ω)
        have : Zw ω ^ 1 = Zw ω ^ 2 := by
          unfold Zw zv; cases ω.1 <;> simp
        rw [this]
      rw [e, abs_of_pos hpos]
  rw [witness_law.orth_iff hd]
  have hfail : ∀ t ∈ Set.Icc (0 : ℝ) 1, ¬ (riskMom Pw θw Yw Zw 0 t
      * (riskMom Pw θw Yw Zw 1 t / riskMom Pw θw Yw Zw 2 t) = riskMom Pw θw Yw Zw 1 t) := by
    intro t ht
    rw [L0_w ht, L1_w ht, L2_w ht, div_self (by linarith [ht.2]), mul_one]
    intro h; linarith [ht.2]
  exact not_ae_Λw hfail

/-- **The "Δ-coefficient" adjoint rule of the Cox score-operator route is NOT the adjoint in
general**: for the
observation function `g(y, d, z) = d` the rule returns `L₀(t)`, but the actual adjoint
`B* g (0) = L₀(0) − E[e^{θZ} Δ] < L₀(0)`. (It IS the adjoint on martingale integrals:
`CoxScoreLawPW.adjoint_mart`.) -/
theorem witness_code_adjoint_rule_fails :
    adjointOp Pw θw Yw Dw Zw (fun _ d _ => d) 0 ≠ riskMom Pw θw Yw Zw 0 0 := by
  have hE : IsBM (fun ω => Real.exp (θw * Zw ω)) :=
    ⟨(measurable_const.mul measurable_Zw).exp, Real.exp (|θw| * 1), fun ω => by
      rw [abs_of_pos (Real.exp_pos _)]; exact exp_le_of_abs_le θw (abs_Zw_le ω)⟩
  have hA : IsBM (fun ω => atRisk 0 (Yw ω)) := isBM_atRisk measurable_const measurable_Yw
  have hD : IsBM Dw := ⟨measurable_Dw, 1, abs_Dw_le⟩
  have hev : 0 < ∫ ω, Real.exp (θw * Zw ω) * atRisk 0 (Yw ω) * Dw ω ∂Pw := by
    rw [integral_Pw _ ((hE.mul hA).mul hD), Fintype.sum_bool]
    simp only [Yw, Zw, Dw, cond_true, cond_false, mul_one, mul_zero, integral_zero, add_zero,
      exp_θw]
    have arm : ∀ z : Bool, 1 / 8 ≤ ∫ y, f1 z y * (ez z * atRisk 0 y) ∂U01 := by
      intro z
      have hez : 1 ≤ ez z := by cases z <;> simp [ez]
      calc (1 / 8 : ℝ) = ∫ _y, (1 / 8 : ℝ) ∂U01 := (integral_U01_const _).symm
        _ ≤ ∫ y, f1 z y * (ez z * atRisk 0 y) ∂U01 := by
          refine integral_mono_ae (integrable_const _)
            (intU01 ((measurable_f1 z).mul (measurable_const.mul
              (measurable_atRisk.comp (measurable_const.prodMk measurable_id)))) 2
              fun y hy => ?_) ?_
          · rw [abs_mul, abs_mul, abs_of_nonneg (f1_nonneg z hy.1 hy.2),
              abs_of_nonneg (atRisk_nonneg 0 y)]
            have h1 := f1_le z hy.1 hy.2
            have h2 := atRisk_le_one 0 y
            have h3 : |ez z| ≤ 2 := by cases z <;> simp [ez]
            calc f1 z y * (|ez z| * atRisk 0 y) ≤ 1 * (2 * 1) :=
                  mul_le_mul h1 (mul_le_mul h3 h2 (atRisk_nonneg 0 y) (by norm_num))
                    (mul_nonneg (abs_nonneg _) (atRisk_nonneg 0 y)) (by norm_num)
              _ = 2 := by norm_num
          · filter_upwards [ae_restrict_mem measurableSet_Ico] with y hy
            show (1 / 8 : ℝ) ≤ f1 z y * (ez z * atRisk 0 y)
            rw [atRisk_of_le hy.1, mul_one]
            have := f1_ge z hy.1 hy.2.le
            nlinarith
    have a1 := arm true
    have a0 := arm false
    nlinarith
  intro heq
  have hsplit : adjointOp Pw θw Yw Dw Zw (fun _ d _ => d) 0
      = riskMom Pw θw Yw Zw 0 0 - ∫ ω, Real.exp (θw * Zw ω) * atRisk 0 (Yw ω) * Dw ω ∂Pw := by
    unfold adjointOp riskMom
    rw [← integral_sub ((hA.mul (IsBM.const 1)).mul hE |> fun h => by
        simpa using h.integrable) ((hE.mul hA).mul hD).integrable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show Real.exp (θw * Zw ω) * atRisk 0 (Yw ω) * (1 - Dw ω)
      = atRisk 0 (Yw ω) * Zw ω ^ 0 * Real.exp (θw * Zw ω)
        - Real.exp (θw * Zw ω) * atRisk 0 (Yw ω) * Dw ω
    ring
  rw [hsplit] at heq
  linarith

/-! ### The censoring mechanism of the witness (for the full-model headline) -/

/-- Reference measure of the censoring hazard: Lebesgue on `[0, 1)` plus the atom at `τ = 1`. -/
def νw : Measure ℝ := U01 + Measure.dirac (1 : ℝ)

instance : IsFiniteMeasure νw := by
  unfold νw; infer_instance

/-- The crude censoring hazard: density `f₀(z, v)/(1 − α_z v)` on `[0, 1)`, hazard `1` at `τ = 1`. -/
def γw (v z : ℝ) : ℝ :=
  if v < 1 then
    (if 0 ≤ v then
      (if z = 1 then f0 true v / (1 - alpha true * v) else f0 false v / (1 - alpha false * v))
     else 0)
  else 1

theorem ratio_bound (b : Bool) {v : ℝ} (h0 : 0 ≤ v) (h1 : v < 1) :
    |f0 b v / (1 - alpha b * v)| ≤ 4 := by
  have hα : alpha b ≤ 3 / 4 := by cases b <;> norm_num [alpha]
  have hαn : 0 ≤ alpha b := by cases b <;> norm_num [alpha]
  have hden : 1 / 4 ≤ 1 - alpha b * v := by nlinarith
  have hf : |f0 b v| ≤ 1 := by
    rw [abs_of_nonneg ((by norm_num : (0:ℝ) ≤ 1 / 4).trans (f0_ge b h0 h1.le))]
    exact f0_le b h0 h1.le
  have hpos : 0 < 1 - alpha b * v := by linarith
  rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
  linarith

theorem γw_bound (v z : ℝ) : |γw v z| ≤ 4 := by
  unfold γw
  split_ifs with h1 h2 h3
  · exact ratio_bound true h2 h1
  · exact ratio_bound false h2 h1
  · norm_num
  · norm_num

theorem γw_meas : Measurable (Function.uncurry γw) := by
  have hr1 : Measurable fun p : ℝ × ℝ => f0 true p.1 / (1 - alpha true * p.1) :=
    ((measurable_f0 true).comp measurable_fst).div
      (measurable_const.sub (measurable_const.mul measurable_fst))
  have hr0 : Measurable fun p : ℝ × ℝ => f0 false p.1 / (1 - alpha false * p.1) :=
    ((measurable_f0 false).comp measurable_fst).div
      (measurable_const.sub (measurable_const.mul measurable_fst))
  show Measurable fun p : ℝ × ℝ => γw p.1 p.2
  unfold γw
  exact Measurable.ite (measurableSet_lt measurable_fst measurable_const)
    (Measurable.ite (measurableSet_le measurable_const measurable_fst)
      (Measurable.ite (measurableSet_eq_fun measurable_snd measurable_const) hr1 hr0)
      measurable_const) measurable_const

theorem cum_νw (g : ℝ → ℝ) (hg : IsBM g) (y : ℝ) :
    cum νw g y = ∫ v, atRisk v y * g v ∂U01 + atRisk 1 y * g 1 := by
  have hI : IsBM (fun v => atRisk v y * g v) := (isBM_atRisk measurable_id' measurable_const).mul hg
  unfold cum νw
  rw [integral_add_measure hI.integrable hI.integrable, integral_dirac]

theorem isBM_cum_νw {g : ℝ → ℝ} (hg : IsBM g) : IsBM (fun y => cum νw g y) := by
  obtain ⟨hgm, C, hC⟩ := hg
  have hm : Measurable (Function.uncurry fun (y : ℝ) (s : ℝ) => atRisk s y * g s) :=
    (measurable_atRisk.comp (measurable_snd.prodMk measurable_fst)).mul (hgm.comp measurable_snd)
  exact ⟨(hm.stronglyMeasurable.integral_prod_right (ν := νw)).measurable,
    C * νw.real Set.univ, fun y => abs_cum_le νw hC y⟩

/-- The one-dimensional identity behind the censoring compensator. -/
theorem key_1d_cens (g : ℝ → ℝ) (hg : IsBM g) (α : ℝ) :
    α * ∫ y, cum νw g y ∂U01 + (1 - α) * cum νw g 1
      = ∫ v, (1 - α * v) * g v ∂U01 + (1 - α) * g 1 := by
  obtain ⟨hgm, C, hC⟩ := hg
  have hg' : IsBM g := ⟨hgm, C, hC⟩
  have hA : ∫ y, cum νw g y ∂U01 = ∫ v, (1 - v) * g v ∂U01 := by
    have e : ∀ᵐ y ∂U01, cum νw g y = ∫ v, atRisk v y * g v ∂U01 := by
      filter_upwards [ae_restrict_mem measurableSet_Ico] with y hy
      rw [cum_νw g hg' y, atRisk_of_lt hy.2, zero_mul, add_zero]
    rw [integral_congr_ae e]
    have hint : Integrable (Function.uncurry fun (y : ℝ) (v : ℝ) => atRisk v y * g v)
        (U01.prod U01) :=
      ((isBM_atRisk measurable_snd measurable_fst).mul (hg'.comp measurable_snd)).integrable
    rw [integral_integral_swap hint]
    refine integral_congr_ae ?_
    filter_upwards [ae_restrict_mem measurableSet_Ico] with v hv
    show ∫ y, atRisk v y * g v ∂U01 = (1 - v) * g v
    rw [integral_mul_const, integral_atRisk_U01 ⟨hv.1, hv.2.le⟩]
  have hB : cum νw g 1 = ∫ v, g v ∂U01 + g 1 := by
    rw [cum_νw g hg' 1, atRisk_of_le le_rfl, one_mul]
    congr 1
    refine integral_congr_ae ?_
    filter_upwards [ae_restrict_mem measurableSet_Ico] with v hv
    show atRisk v 1 * g v = g v
    rw [atRisk_of_le hv.2.le, one_mul]
  have i1 : Integrable (fun v => (1 - v) * g v) U01 :=
    intU01 ((measurable_const.sub measurable_id).mul hgm) (1 * C) fun v hv => by
      rw [abs_mul]
      have h1 : |1 - v| ≤ 1 := by rw [abs_le]; constructor <;> linarith [hv.1, hv.2]
      exact mul_le_mul h1 (hC v) (abs_nonneg _) zero_le_one
  have i2 : Integrable g U01 := hg'.integrable
  have e3 : ∫ v, (1 - α * v) * g v ∂U01
      = α * ∫ v, (1 - v) * g v ∂U01 + (1 - α) * ∫ v, g v ∂U01 := by
    rw [← integral_const_mul, ← integral_const_mul,
      ← integral_add (i1.const_mul α) (i2.const_mul (1 - α))]
    congr 1; funext v; ring
  rw [hA, hB, e3]
  ring

/-- **The censoring compensator identity holds at the witness**, for every bounded measurable
`c`: the witness's crude censoring hazard is `γw dνw`. -/
theorem witness_censoring : CensoringHazard Pw Yw Dw Zw 1 νw γw where
  ν_finite := inferInstance
  γ_dir := ⟨γw_meas, 4, fun v z _ => γw_bound v z⟩
  compensatorC := fun c hc => by
    have hc' := hc
    obtain ⟨hcm, C, hCc⟩ := hc'
    have hcg : MartDir 1 (fun v z => c v z * γw v z) := hc.mul ⟨γw_meas, 4, fun v z _ => γw_bound v z⟩
    obtain ⟨hcgm, Ccg, hCcg⟩ := hcg
    have hL : IsBM (fun ω => (1 - Dw ω) * c (Yw ω) (Zw ω)) :=
      IsBM.mul ((IsBM.const 1).sub (⟨measurable_Dw, 1, abs_Dw_le⟩ : IsBM Dw))
        ⟨hcm.comp (measurable_Yw.prodMk measurable_Zw), C, fun ω => hCc _ _ (abs_Zw_le ω)⟩
    have hR : IsBM (fun ω => cum νw (fun v => c v (Zw ω) * γw v (Zw ω)) (Yw ω)) :=
      ⟨(measurable_cum νw hcgm).comp (measurable_Yw.prodMk measurable_Zw),
        Ccg * νw.real Set.univ, fun ω => abs_cum_le νw (fun v => hCcg v _ (abs_Zw_le ω)) _⟩
    rw [integral_Pw _ hL, integral_Pw _ hR]
    refine Finset.sum_congr rfl (fun z _ => ?_)
    have hg : IsBM (fun v => c v (zv z) * γw v (zv z)) :=
      ⟨hcgm.comp (measurable_id.prodMk measurable_const), Ccg, fun v => hCcg v _ (abs_zv_le z)⟩
    have hcum := isBM_cum_νw hg
    obtain ⟨hcumm, Cu, hCu⟩ := hcum
    show 2⁻¹ * (∫ y, f1 z y * ((1 - cond true (1 : ℝ) 0) * c y (zv z)) ∂U01
        + ∫ y, f0 z y * ((1 - cond false (1 : ℝ) 0) * c y (zv z)) ∂U01
        + (1 - alpha z) * ((1 - cond false (1 : ℝ) 0) * c 1 (zv z)))
      = 2⁻¹ * (∫ y, f1 z y * cum νw (fun v => c v (zv z) * γw v (zv z)) y ∂U01
        + ∫ y, f0 z y * cum νw (fun v => c v (zv z) * γw v (zv z)) y ∂U01
        + (1 - alpha z) * cum νw (fun v => c v (zv z) * γw v (zv z)) 1)
    simp only [cond_true, cond_false, sub_self, sub_zero, zero_mul, mul_zero, one_mul,
      integral_zero, zero_add]
    congr 1
    have i1 : Integrable (fun y => f1 z y * cum νw (fun v => c v (zv z) * γw v (zv z)) y) U01 :=
      intU01 ((measurable_f1 z).mul hcumm) (1 * Cu) fun y hy => by
        rw [abs_mul]
        have a1 : |f1 z y| ≤ 1 := by
          rw [abs_of_nonneg (f1_nonneg z hy.1 hy.2)]; exact f1_le z hy.1 hy.2
        exact mul_le_mul a1 (hCu y) (abs_nonneg _) zero_le_one
    have i0 : Integrable (fun y => f0 z y * cum νw (fun v => c v (zv z) * γw v (zv z)) y) U01 :=
      intU01 ((measurable_f0 z).mul hcumm) (1 * Cu) fun y hy => by
        rw [abs_mul]
        have a1 : |f0 z y| ≤ 1 := by
          rw [abs_of_nonneg ((by norm_num : (0:ℝ) ≤ 1 / 4).trans (f0_ge z hy.1 hy.2))]
          exact f0_le z hy.1 hy.2
        exact mul_le_mul a1 (hCu y) (abs_nonneg _) zero_le_one
    rw [← integral_add i1 i0]
    have e1 : (fun y => f1 z y * cum νw (fun v => c v (zv z) * γw v (zv z)) y
        + f0 z y * cum νw (fun v => c v (zv z) * γw v (zv z)) y)
        = fun y => alpha z * cum νw (fun v => c v (zv z) * γw v (zv z)) y := by
      funext y; unfold f0; ring
    rw [e1, integral_const_mul, key_1d_cens _ hg (alpha z)]
    have e2 : ∫ v, (1 - alpha z * v) * (c v (zv z) * γw v (zv z)) ∂U01
        = ∫ y, f0 z y * c y (zv z) ∂U01 := by
      refine integral_congr_ae ?_
      filter_upwards [ae_restrict_mem measurableSet_Ico] with v hv
      show (1 - alpha z * v) * (c v (zv z) * γw v (zv z)) = f0 z v * c v (zv z)
      have hα : alpha z ≤ 3 / 4 := by cases z <;> norm_num [alpha]
      have hαn : 0 ≤ alpha z := by cases z <;> norm_num [alpha]
      have hden : 1 - alpha z * v ≠ 0 := by nlinarith [hv.1, hv.2]
      have hγ : γw v (zv z) = f0 z v / (1 - alpha z * v) := by
        unfold γw
        rw [if_pos hv.2, if_pos hv.1]
        cases z
        · simp [zv]
        · simp [zv]
      rw [hγ]
      field_simp
    have e3 : γw 1 (zv z) = 1 := by unfold γw; simp
    rw [e2, e3]
    ring

/-- **Non-vacuity of the FULL-model headline** (θ, baseline hazard, covariate law and
censoring law all unknown): the witness satisfies both structures and the theorem applies. -/
theorem witness_full_isEIF : ∃ dψ : ↥(witness_law.tangentFull witness_censoring) →L[ℝ] ℝ,
    Pathwise.IsEfficientInfluenceFunction Pw (witness_law.tangentFull witness_censoring) dψ
      witness_law.eifC.toL2ZeroMean := by
  obtain ⟨dψ, h1, h0⟩ := witness_law.exists_thetaCoord_full witness_censoring
  exact ⟨dψ, witness_law.cox_full_isEIF witness_censoring dψ h1 h0⟩

/-! ### The witness IS a law of van der Vaart's model (full model, no bounded hazard needed)

`C` given `Z = z` has the density `f_{C|Z}(v | z) = e^{b_z v} f₀(z, v)` on `[0, 1)` and the atom
`(1 − α_z) e^{b_z}` at `τ = 1` (`b_z = e^{θz}/4`) w.r.t. `νw = Lebesgue|[0,1) + δ₁`; `T` given `Z`
has hazard `e^{θz}/4` on `[0, 1]` (`Λw`); `Pw` has van der Vaart's density (`witness_density`).
Hence `witness_vdv : VdVModel`, the full-model headline applies, and its tangent span is
generated by the model's own submodel scores; the censoring score `M^C_1` is a genuinely new,
NONZERO direction (`witness_cens_score_ne_zero`, `witness_cens_score_not_mem_tangent`). -/

/-- `b_z = e^{θz}/4`. -/
def bz (z : Bool) : ℝ := ez z / 4

/-- The censoring density of group `z` w.r.t. `νw`. -/
def fCb (z : Bool) (v : ℝ) : ℝ :=
  if v < 1 then (if 0 ≤ v then Real.exp (bz z * v) * f0 z v else 0)
  else if v = 1 then (1 - alpha z) * Real.exp (bz z) else 0

/-- `f_{C|Z}(v | z)` (the covariate takes the values `zv true = 1`, `zv false = 0`). -/
def fw (v z : ℝ) : ℝ := if z = 1 then fCb true v else fCb false v

theorem fw_zv (z : Bool) (v : ℝ) : fw v (zv z) = fCb z v := by
  cases z <;> simp [fw, zv]

theorem alpha_nonneg (z : Bool) : 0 ≤ alpha z := by cases z <;> norm_num [alpha]

theorem alpha_le (z : Bool) : alpha z ≤ 3 / 4 := by cases z <;> norm_num [alpha]

theorem bz_nonneg (z : Bool) : 0 ≤ bz z := by cases z <;> norm_num [bz, ez]

theorem bz_le (z : Bool) : bz z ≤ 1 := by cases z <;> norm_num [bz, ez]

theorem measurable_fCb (z : Bool) : Measurable (fCb z) := by
  unfold fCb
  refine Measurable.ite (measurableSet_lt measurable_id measurable_const)
    (Measurable.ite (measurableSet_le measurable_const measurable_id) ?_ measurable_const)
    (Measurable.ite (measurableSet_eq_fun measurable_id measurable_const) measurable_const
      measurable_const)
  unfold f0 f1; fun_prop

theorem fw_meas : Measurable (Function.uncurry fw) := by
  show Measurable fun p : ℝ × ℝ => if p.2 = 1 then fCb true p.1 else fCb false p.1
  exact Measurable.ite (measurableSet_eq_fun measurable_snd measurable_const)
    ((measurable_fCb true).comp measurable_fst) ((measurable_fCb false).comp measurable_fst)

theorem fCb_nonneg (z : Bool) (v : ℝ) : 0 ≤ fCb z v := by
  unfold fCb
  split_ifs with h1 h2 h3
  · exact mul_nonneg (Real.exp_pos _).le
      ((by norm_num : (0:ℝ) ≤ 1 / 4).trans (f0_ge z h2 h1.le))
  · exact le_rfl
  · exact mul_nonneg (by linarith [alpha_le_one z]) (Real.exp_pos _).le
  · exact le_rfl

theorem fw_nonneg (v z : ℝ) : 0 ≤ fw v z := by
  unfold fw; split_ifs <;> exact fCb_nonneg _ v

theorem fCb_le (z : Bool) (v : ℝ) : fCb z v ≤ Real.exp 1 := by
  have he : ∀ x : ℝ, x ≤ 1 → Real.exp x ≤ Real.exp 1 := fun x hx => Real.exp_le_exp.mpr hx
  unfold fCb
  split_ifs with h1 h2 h3
  · have hb : bz z * v ≤ 1 := by nlinarith [bz_nonneg z, bz_le z]
    calc Real.exp (bz z * v) * f0 z v ≤ Real.exp 1 * 1 :=
          mul_le_mul (he _ hb) (f0_le z h2 h1.le)
            ((by norm_num : (0:ℝ) ≤ 1 / 4).trans (f0_ge z h2 h1.le)) (Real.exp_pos _).le
      _ = Real.exp 1 := mul_one _
  · exact (Real.exp_pos 1).le
  · calc (1 - alpha z) * Real.exp (bz z) ≤ 1 * Real.exp 1 :=
          mul_le_mul (by linarith [alpha_nonneg z]) (he _ (bz_le z)) (Real.exp_pos _).le
            zero_le_one
      _ = Real.exp 1 := one_mul _
  · exact (Real.exp_pos 1).le

theorem isBM_fw (z : ℝ) : IsBM (fun v => fw v z) :=
  ⟨fw_meas.comp (measurable_id.prodMk measurable_const), Real.exp 1, fun v => by
    rw [abs_of_nonneg (fw_nonneg v z)]
    unfold fw; split_ifs <;> exact fCb_le _ v⟩

theorem fw_int (z : ℝ) : Integrable (fun v => fw v z) νw := (isBM_fw z).integrable

/-- The antiderivative `G(u) = −(1 − α u) e^{b u}` of `e^{b u} f₀(z, u)`. -/
theorem hasDerivAt_G (z : Bool) (u : ℝ) :
    HasDerivAt (fun u => -((1 - alpha z * u) * Real.exp (bz z * u)))
      (Real.exp (bz z * u) * f0 z u) u := by
  have h1 : HasDerivAt (fun u => 1 - alpha z * u) (-alpha z) u := by
    simpa using ((hasDerivAt_id' u).const_mul (alpha z)).const_sub 1
  have h2 : HasDerivAt (fun u => Real.exp (bz z * u)) (Real.exp (bz z * u) * bz z) u := by
    simpa using ((hasDerivAt_id' u).const_mul (bz z)).exp
  have h3 : HasDerivAt (fun u => -((1 - alpha z * u) * Real.exp (bz z * u)))
      (-(-alpha z * Real.exp (bz z * u) + (1 - alpha z * u) * (Real.exp (bz z * u) * bz z))) u :=
    (h1.mul h2).neg
  refine h3.congr_deriv ?_
  unfold f0 f1 bz
  ring

/-- `∫_{(y, 1]} e^{b u} f₀(z, u) du = (1 − α y) e^{b y} − (1 − α) e^{b}` (fundamental theorem). -/
theorem integral_tail_G (z : Bool) {y : ℝ} (hy1 : y ≤ 1) :
    ∫ u in Set.Ioc y 1, Real.exp (bz z * u) * f0 z u
      = (1 - alpha z * y) * Real.exp (bz z * y) - (1 - alpha z) * Real.exp (bz z) := by
  have hc : Continuous (fun u => Real.exp (bz z * u) * f0 z u) := by
    unfold f0 f1; fun_prop
  rw [← intervalIntegral.integral_of_le hy1,
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun u _ => hasDerivAt_G z u)
      (hc.intervalIntegrable _ _)]
  ring

/-- `∫_{[0,1)} 1{u > y} f_{C|Z}(u | z) du = ∫_{(y,1]} e^{b u} f₀(z, u) du` for `0 ≤ y`. -/
theorem integral_U01_tail (z : Bool) {y : ℝ} (hy0 : 0 ≤ y) :
    ∫ u, (1 - atRisk u y) * fw u (zv z) ∂U01
      = ∫ u in Set.Ioc y 1, Real.exp (bz z * u) * f0 z u := by
  rw [integral_Ioc_eq_integral_Ioo, ← integral_indicator measurableSet_Ioo, U01,
    ← integral_indicator measurableSet_Ico]
  congr 1
  funext u
  by_cases h1 : u ∈ Set.Ico (0 : ℝ) 1
  · rw [Set.indicator_of_mem h1]
    by_cases h2 : u ∈ Set.Ioo y 1
    · rw [Set.indicator_of_mem h2, atRisk_of_lt h2.1, fw_zv]
      simp [fCb, h1.2, h1.1]
    · rw [Set.indicator_of_notMem h2]
      have hu : u ≤ y := by
        by_contra hc; exact h2 ⟨lt_of_not_ge hc, h1.2⟩
      rw [atRisk_of_le hu]; ring
  · rw [Set.indicator_of_notMem h1]
    have h2 : u ∉ Set.Ioo y 1 := fun h2 => h1 ⟨hy0.trans h2.1.le, h2.2⟩
    rw [Set.indicator_of_notMem h2]

/-- `∫_{[0,1)} 1{u ≥ v} f_{C|Z}(u | z) du = ∫_{(v,1]} e^{b u} f₀(z, u) du` for `0 ≤ v`. -/
theorem integral_U01_surv (z : Bool) {v : ℝ} (hv0 : 0 ≤ v) :
    ∫ u, atRisk v u * fw u (zv z) ∂U01
      = ∫ u in Set.Ioc v 1, Real.exp (bz z * u) * f0 z u := by
  rw [integral_Ioc_eq_integral_Ioo, ← integral_Ico_eq_integral_Ioo,
    ← integral_indicator measurableSet_Ico, U01, ← integral_indicator measurableSet_Ico]
  congr 1
  funext u
  by_cases h1 : u ∈ Set.Ico (0 : ℝ) 1
  · rw [Set.indicator_of_mem h1]
    by_cases h2 : u ∈ Set.Ico v 1
    · rw [Set.indicator_of_mem h2, atRisk_of_le h2.1, fw_zv]
      simp [fCb, h1.2, h1.1]
    · rw [Set.indicator_of_notMem h2]
      have hu : u < v := by
        by_contra hc; exact h2 ⟨le_of_not_gt hc, h1.2⟩
      rw [atRisk_of_lt hu]; ring
  · rw [Set.indicator_of_notMem h1]
    have h2 : u ∉ Set.Ico v 1 := fun h2 => h1 ⟨hv0.trans h2.1, h2.2⟩
    rw [Set.indicator_of_notMem h2]

theorem integral_νw (F : ℝ → ℝ) (hF : IsBM F) : ∫ u, F u ∂νw = ∫ u, F u ∂U01 + F 1 := by
  unfold νw
  rw [integral_add_measure hF.integrable hF.integrable, integral_dirac]

/-- `1 − F_{C|Z}(y | z) = (1 − α_z y) e^{b_z y}` on `[0, 1)`. -/
theorem censTail_w (z : Bool) {y : ℝ} (hy0 : 0 ≤ y) (hy1 : y < 1) :
    censTail νw fw y (zv z) = (1 - alpha z * y) * Real.exp (bz z * y) := by
  have hb : IsBM (fun u => (1 - atRisk u y) * fw u (zv z)) :=
    ((IsBM.const 1).sub (isBM_atRisk measurable_id' measurable_const)).mul (isBM_fw _)
  rw [censTail, integral_νw _ hb, integral_U01_tail z hy0, integral_tail_G z hy1.le,
    atRisk_of_lt hy1, fw_zv]
  simp [fCb]

/-- `P(C ≥ v | z) = (1 − α_z v) e^{b_z v}` on `[0, 1)`. -/
theorem censSurv_w (z : Bool) {v : ℝ} (hv0 : 0 ≤ v) (hv1 : v < 1) :
    censSurv νw fw v (zv z) = (1 - alpha z * v) * Real.exp (bz z * v) := by
  have hb : IsBM (fun u => atRisk v u * fw u (zv z)) :=
    (isBM_atRisk measurable_const measurable_id').mul (isBM_fw _)
  rw [censSurv, integral_νw _ hb, integral_U01_surv z hv0, integral_tail_G z hv1.le,
    atRisk_of_le hv1.le, fw_zv]
  simp [fCb]

theorem censSurv_w_one (z : Bool) :
    censSurv νw fw 1 (zv z) = (1 - alpha z) * Real.exp (bz z) := by
  have hb : IsBM (fun u => atRisk 1 u * fw u (zv z)) :=
    (isBM_atRisk measurable_const measurable_id').mul (isBM_fw _)
  rw [censSurv, integral_νw _ hb, atRisk_of_le le_rfl, fw_zv]
  have e : ∫ u, atRisk 1 u * fw u (zv z) ∂U01 = 0 := by
    refine integral_eq_zero_of_ae ?_
    filter_upwards [ae_restrict_mem measurableSet_Ico] with u hu
    show atRisk 1 u * fw u (zv z) = 0
    rw [atRisk_of_lt hu.2, zero_mul]
  rw [e]
  simp [fCb]

/-- `f_{C|Z}(· | z)` is a probability density w.r.t. `νw`. -/
theorem fw_prob (z : ℝ) : ∫ v, fw v z ∂νw = 1 := by
  have key : ∀ b : Bool, ∫ v, fCb b v ∂νw = 1 := by
    intro b
    have hb : IsBM (fCb b) := by
      have := isBM_fw (zv b)
      exact ⟨measurable_fCb b, Real.exp 1, fun v => by
        rw [abs_of_nonneg (fCb_nonneg b v)]; exact fCb_le b v⟩
    rw [integral_νw _ hb]
    have e : ∫ u, fCb b u ∂U01 = ∫ u in Set.Ioc 0 1, Real.exp (bz b * u) * f0 b u := by
      rw [← integral_U01_surv b le_rfl]
      refine integral_congr_ae ?_
      filter_upwards [ae_restrict_mem measurableSet_Ico] with u hu
      show fCb b u = atRisk 0 u * fw u (zv b)
      rw [atRisk_of_le hu.1, one_mul, fw_zv]
    rw [e, integral_tail_G b zero_le_one]
    simp [fCb]
  unfold fw
  by_cases hz : z = 1
  · simp only [hz, if_true]; exact key true
  · simp only [hz, if_false]; exact key false

theorem integral_Icc_atRisk {y : ℝ} (hy : y ∈ Set.Icc (0 : ℝ) 1) :
    ∫ t in Set.Icc (0 : ℝ) 1, atRisk t y = y := by
  have e : (fun t => atRisk t y) = (Set.Iic y).indicator 1 := by
    funext t
    by_cases ht : t ≤ y
    · rw [atRisk_of_le ht, Set.indicator_of_mem (show t ∈ Set.Iic y from ht)]; rfl
    · rw [atRisk_of_lt (not_le.mp ht),
        Set.indicator_of_notMem (show t ∉ Set.Iic y from ht)]
  rw [e, integral_indicator_one measurableSet_Iic, measureReal_restrict_apply measurableSet_Iic]
  have : Set.Iic y ∩ Set.Icc (0 : ℝ) 1 = Set.Icc 0 y := by
    ext t; simp only [Set.mem_inter_iff, Set.mem_Iic, Set.mem_Icc]
    constructor
    · rintro ⟨h1, h2, -⟩; exact ⟨h2, h1⟩
    · rintro ⟨h1, h2⟩; exact ⟨h2, h1, h2.trans hy.2⟩
  rw [this, Real.volume_real_Icc_of_le hy.1]
  ring

theorem cumLam_Λw {y : ℝ} (hy : y ∈ Set.Icc (0 : ℝ) 1) : cumLam Λw y = y / 4 := by
  have h := cum_Λw (fun _ => (1 : ℝ)) y
  simp only [mul_one] at h
  rw [cumLam, h, integral_Icc_atRisk hy]
  ring

theorem exp_cancel (z : Bool) (y : ℝ) :
    Real.exp (-(ez z * (y / 4))) * Real.exp (bz z * y) = 1 := by
  rw [← Real.exp_add]; unfold bz; ring_nf; exact Real.exp_zero

/-- van der Vaart's density of the witness, event part (w.r.t. `Λw`), on `[0, 1)`. -/
theorem coxDens_w_one (z : Bool) {y : ℝ} (hy0 : 0 ≤ y) (hy1 : y < 1) :
    coxDens Λw νw θw fw y 1 (zv z) = ez z * (1 - alpha z * y) := by
  rw [coxDens_one_eq, exp_θw, cumLam_Λw ⟨hy0, hy1.le⟩, censTail_w z hy0 hy1]
  calc ez z * Real.exp (-(ez z * (y / 4))) * ((1 - alpha z * y) * Real.exp (bz z * y))
      = ez z * (1 - alpha z * y) * (Real.exp (-(ez z * (y / 4))) * Real.exp (bz z * y)) := by
        ring
    _ = ez z * (1 - alpha z * y) := by rw [exp_cancel, mul_one]

/-- ... censoring part (w.r.t. `νw`), on `[0, 1)`. -/
theorem coxDens_w_zero (z : Bool) {y : ℝ} (hy0 : 0 ≤ y) (hy1 : y < 1) :
    coxDens Λw νw θw fw y 0 (zv z) = f0 z y := by
  rw [coxDens_zero_eq, exp_θw, cumLam_Λw ⟨hy0, hy1.le⟩, fw_zv]
  simp only [fCb, if_pos hy1, if_pos hy0]
  rw [← mul_assoc, exp_cancel, one_mul]

/-- ... and the atom at `τ = 1`. -/
theorem coxDens_w_atom (z : Bool) : coxDens Λw νw θw fw 1 0 (zv z) = 1 - alpha z := by
  rw [coxDens_zero_eq, exp_θw, cumLam_Λw ⟨zero_le_one, le_rfl⟩, fw_zv]
  simp only [fCb, lt_irrefl, if_false, if_true]
  calc Real.exp (-(ez z * (1 / 4))) * ((1 - alpha z) * Real.exp (bz z))
      = (1 - alpha z) * (Real.exp (-(ez z * (1 / 4))) * Real.exp (bz z * 1)) := by
        rw [mul_one]; ring
    _ = 1 - alpha z := by rw [exp_cancel, mul_one]

theorem lintegral_armM (z : Bool) (F : Om → ℝ≥0∞) (hF : Measurable F) :
    ∫⁻ ω, F ω ∂armM z = 2⁻¹ * (∫⁻ y, ENNReal.ofReal (f1 z y) * F (z, true, y) ∂U01
      + (∫⁻ y, ENNReal.ofReal (f0 z y) * F (z, false, y) ∂U01
      + ENNReal.ofReal (1 - alpha z) * F (z, false, 1))) := by
  have hι1 : Measurable (fun y : ℝ => ((z, true, y) : Om)) :=
    measurable_const.prodMk (measurable_const.prodMk measurable_id)
  have hι0 : Measurable (fun y : ℝ => ((z, false, y) : Om)) :=
    measurable_const.prodMk (measurable_const.prodMk measurable_id)
  have hF1 : Measurable (fun y => F (z, true, y)) := hF.comp hι1
  have hF0 : Measurable (fun y => F (z, false, y)) := hF.comp hι0
  unfold armM evM ceM
  rw [lintegral_smul_measure, lintegral_add_measure, lintegral_map hF hι1, lintegral_map hF hι0,
    lintegral_withDensity_eq_lintegral_mul _ (measurable_f1 z).ennreal_ofReal hF1,
    lintegral_add_measure,
    lintegral_withDensity_eq_lintegral_mul _ (measurable_f0 z).ennreal_ofReal hF0,
    lintegral_smul_measure, lintegral_dirac, ENNReal.smul_def, ENNReal.smul_def, smul_eq_mul,
    smul_eq_mul, ENNReal.coe_inv_two]
  rfl

theorem lintegral_Pw (F : Om → ℝ≥0∞) (hF : Measurable F) :
    ∫⁻ ω, F ω ∂Pw = ∑ z : Bool, 2⁻¹ * (∫⁻ y, ENNReal.ofReal (f1 z y) * F (z, true, y) ∂U01
      + (∫⁻ y, ENNReal.ofReal (f0 z y) * F (z, false, y) ∂U01
      + ENNReal.ofReal (1 - alpha z) * F (z, false, 1))) := by
  unfold Pw
  rw [lintegral_add_measure, lintegral_armM false F hF, lintegral_armM true F hF,
    Fintype.sum_bool, add_comm]

theorem arm_mass (z : Bool) : ∫⁻ y, ENNReal.ofReal (f1 z y) ∂U01
    + (∫⁻ y, ENNReal.ofReal (f0 z y) ∂U01 + ENNReal.ofReal (1 - alpha z)) = 1 := by
  rw [← add_assoc, ← lintegral_add_left (measurable_f1 z).ennreal_ofReal]
  have e : ∀ᵐ y ∂U01, ENNReal.ofReal (f1 z y) + ENNReal.ofReal (f0 z y)
      = ENNReal.ofReal (alpha z) := by
    filter_upwards [ae_restrict_mem measurableSet_Ico] with y hy
    rw [← ENNReal.ofReal_add (f1_nonneg z hy.1 hy.2.le)
      ((by norm_num : (0:ℝ) ≤ 1 / 4).trans (f0_ge z hy.1 hy.2.le))]
    congr 1; unfold f0; ring
  rw [lintegral_congr_ae e, lintegral_const, measure_univ, mul_one,
    ← ENNReal.ofReal_add (alpha_nonneg z) (by linarith [alpha_le_one z])]
  simp

theorem lintegral_Λw (F : ℝ → ℝ≥0∞) :
    ∫⁻ y, F y ∂Λw = ENNReal.ofReal 4⁻¹ * ∫⁻ y in Set.Icc (0 : ℝ) 1, F y := by
  have h4 : ((4⁻¹ : ℝ≥0) : ℝ≥0∞) = ENNReal.ofReal 4⁻¹ := by
    rw [← ENNReal.ofReal_coe_nnreal]; congr 1
  unfold Λw
  rw [lintegral_smul_measure, ENNReal.smul_def, smul_eq_mul, h4]

theorem lintegral_νw (F : ℝ → ℝ≥0∞) : ∫⁻ y, F y ∂νw = ∫⁻ y, F y ∂U01 + F 1 := by
  unfold νw
  rw [lintegral_add_measure, lintegral_dirac]

/-- **The witness law has van der Vaart's density** (event part w.r.t. `Λw`, censoring part w.r.t.
`νw`, `Z` w.r.t. its own law). -/
theorem witness_density (g : ℝ → ℝ → ℝ → ℝ≥0∞)
    (hg : Measurable (fun p : ℝ × ℝ × ℝ => g p.1 p.2.1 p.2.2)) :
    ∫⁻ ω, g (Yw ω) (Dw ω) (Zw ω) ∂Pw
      = ∫⁻ ω, (∫⁻ y, ENNReal.ofReal (coxDens Λw νw θw fw y 1 (Zw ω)) * g y 1 (Zw ω) ∂Λw
          + ∫⁻ y, ENNReal.ofReal (coxDens Λw νw θw fw y 0 (Zw ω)) * g y 0 (Zw ω) ∂νw) ∂Pw := by
  set Φ : ℝ → ℝ≥0∞ := fun z =>
    ∫⁻ y, ENNReal.ofReal (coxDens Λw νw θw fw y 1 z) * g y 1 z ∂Λw
      + ∫⁻ y, ENNReal.ofReal (coxDens Λw νw θw fw y 0 z) * g y 0 z ∂νw with hΦ
  have hΦm : Measurable Φ := by
    have m1 : Measurable (Function.uncurry fun (z y : ℝ) =>
        ENNReal.ofReal (coxDens Λw νw θw fw y 1 z) * g y 1 z) :=
      (ENNReal.measurable_ofReal.comp ((measurable_coxDens_one Λw θw fw_meas (μ := νw)).comp
        (measurable_snd.prodMk measurable_fst))).mul
        (hg.comp (measurable_snd.prodMk (measurable_const.prodMk measurable_fst)))
    have m0 : Measurable (Function.uncurry fun (z y : ℝ) =>
        ENNReal.ofReal (coxDens Λw νw θw fw y 0 z) * g y 0 z) :=
      (ENNReal.measurable_ofReal.comp ((measurable_coxDens_zero Λw θw fw_meas (μ := νw)).comp
        (measurable_snd.prodMk measurable_fst))).mul
        (hg.comp (measurable_snd.prodMk (measurable_const.prodMk measurable_fst)))
    exact m1.lintegral_prod_right.add m0.lintegral_prod_right
  have hGm : Measurable (fun ω : Om => g (Yw ω) (Dw ω) (Zw ω)) :=
    hg.comp (measurable_Yw.prodMk (measurable_Dw.prodMk measurable_Zw))
  show ∫⁻ ω, g (Yw ω) (Dw ω) (Zw ω) ∂Pw = ∫⁻ ω, Φ (Zw ω) ∂Pw
  have hΦZ : Measurable (fun ω : Om => Φ (Zw ω)) := hΦm.comp measurable_Zw
  rw [lintegral_Pw _ hGm, lintegral_Pw _ hΦZ]
  refine Finset.sum_congr rfl fun z _ => ?_
  congr 1
  have hRHS : ∫⁻ y, ENNReal.ofReal (f1 z y) * Φ (Zw ((z, true, y) : Om)) ∂U01
      + (∫⁻ y, ENNReal.ofReal (f0 z y) * Φ (Zw ((z, false, y) : Om)) ∂U01
      + ENNReal.ofReal (1 - alpha z) * Φ (Zw ((z, false, 1) : Om))) = Φ (zv z) := by
    show ∫⁻ y, ENNReal.ofReal (f1 z y) * Φ (zv z) ∂U01
        + (∫⁻ y, ENNReal.ofReal (f0 z y) * Φ (zv z) ∂U01
        + ENNReal.ofReal (1 - alpha z) * Φ (zv z)) = Φ (zv z)
    rw [lintegral_mul_const _ (measurable_f1 z).ennreal_ofReal,
      lintegral_mul_const _ (measurable_f0 z).ennreal_ofReal, ← add_mul, ← add_mul, arm_mass,
      one_mul]
  rw [hRHS]
  -- the event part: `Λw = ¼ · Lebesgue|[0,1]`
  have hev : ∫⁻ y, ENNReal.ofReal (coxDens Λw νw θw fw y 1 (zv z)) * g y 1 (zv z) ∂Λw
      = ∫⁻ y, ENNReal.ofReal (f1 z y) * g y 1 (zv z) ∂U01 := by
    have hm : Measurable (fun y => ENNReal.ofReal (coxDens Λw νw θw fw y 1 (zv z))
        * g y 1 (zv z)) :=
      (ENNReal.measurable_ofReal.comp ((measurable_coxDens_one Λw θw fw_meas (μ := νw)).comp
        (measurable_id.prodMk measurable_const))).mul
        (hg.comp (measurable_id.prodMk (measurable_const.prodMk measurable_const)))
    rw [lintegral_Λw, setLIntegral_congr (Ico_ae_eq_Icc (μ := volume)).symm,
      ← lintegral_const_mul _ hm]
    show ∫⁻ y in Set.Ico (0 : ℝ) 1, ENNReal.ofReal 4⁻¹
        * (ENNReal.ofReal (coxDens Λw νw θw fw y 1 (zv z)) * g y 1 (zv z))
      = ∫⁻ y in Set.Ico (0 : ℝ) 1, ENNReal.ofReal (f1 z y) * g y 1 (zv z)
    refine setLIntegral_congr_fun measurableSet_Ico (fun y hy => ?_)
    show ENNReal.ofReal 4⁻¹ * (ENNReal.ofReal (coxDens Λw νw θw fw y 1 (zv z)) * g y 1 (zv z))
      = ENNReal.ofReal (f1 z y) * g y 1 (zv z)
    rw [← mul_assoc, ← ENNReal.ofReal_mul (by norm_num), coxDens_w_one z hy.1 hy.2]
    congr 2
    unfold f1; ring
  -- the censoring part: `νw = Lebesgue|[0,1) + δ₁`
  have hce : ∫⁻ y, ENNReal.ofReal (coxDens Λw νw θw fw y 0 (zv z)) * g y 0 (zv z) ∂νw
      = ∫⁻ y, ENNReal.ofReal (f0 z y) * g y 0 (zv z) ∂U01
        + ENNReal.ofReal (1 - alpha z) * g 1 0 (zv z) := by
    rw [lintegral_νw, coxDens_w_atom]
    congr 1
    refine lintegral_congr_ae ?_
    filter_upwards [ae_restrict_mem measurableSet_Ico] with y hy
    rw [coxDens_w_zero z hy.1 hy.2]
  show ∫⁻ y, ENNReal.ofReal (f1 z y) * g y 1 (zv z) ∂U01
      + (∫⁻ y, ENNReal.ofReal (f0 z y) * g y 0 (zv z) ∂U01
      + ENNReal.ofReal (1 - alpha z) * g 1 0 (zv z)) = Φ (zv z)
  simp only [hΦ]
  rw [hev, hce]

/-- **The witness is a law of van der Vaart's model**, in the pointwise-normalised form
(`VdVModelPW`: `Δ ∈ {0, 1}` and `|Z| ≤ 1` at every `ω`; no bounded censoring hazard is used). -/
theorem witness_vdvPW : VdVModelPW Pw Yw Dw Zw θw 1 Λw νw fw where
  Y_meas := measurable_Yw
  D_meas := measurable_Dw
  Z_meas := measurable_Zw
  D_bin := Dw_bin
  Z_bdd := abs_Zw_le
  Λ_finite := inferInstance
  Λ_noAtoms := Λw_noAtoms
  μ_finite := inferInstance
  f_meas := fw_meas
  f_nonneg := fw_nonneg
  f_int := fw_int
  f_prob := fw_prob
  density := witness_density
  info_ne := effInfo_w_pos.ne'

/-- **The witness is a law of van der Vaart's model** (`VdVModel`: almost-sure observation
constraints; no bounded censoring hazard is used). -/
theorem witness_vdv : VdVModel Pw Yw Dw Zw θw 1 Λw νw fw :=
  witness_vdvPW.toAS

/-- **Non-vacuity of the full-model headline in van der Vaart's model**. -/
theorem witness_vdv_isEIF : ∃ dψ : ↥witness_vdv.tangent →L[ℝ] ℝ,
    Pathwise.IsEfficientInfluenceFunction Pw witness_vdv.tangent dψ
      witness_vdv.toCoxScoreLaw.eifC.toL2ZeroMean := by
  obtain ⟨dψ, h1, h0⟩ := witness_vdv.exists_thetaCoord_vdv
  exact ⟨dψ, witness_vdv.cox_vdv_isEIF dψ h1 h0⟩

/-- **The witness satisfies the observed-data law** with its almost-sure observation constraints
(`CoxScoreLaw`): the observation-constraint fields instantiated directly. -/
theorem witness_obsLaw : CoxScoreLaw Pw Yw Dw Zw θw 1 Λw where
  Y_meas := measurable_Yw
  D_meas := measurable_Dw
  Z_meas := measurable_Zw
  D_bin := Filter.Eventually.of_forall Dw_bin
  Z_bdd := Filter.Eventually.of_forall abs_Zw_le
  Λ_finite := inferInstance
  Λ_noAtoms := Λw_noAtoms
  compensator := witness_compensator
  info_ne := effInfo_w_pos.ne'

/-- **Non-vacuity of the observed-data form** (`CoxScoreLaw.cox_full_isEIF_ref`, almost-sure
constraints, with the witness's censoring law): a θ-coordinate exists on the full span and the
candidate is the efficient influence function relative to it. -/
theorem witness_obs_isEIF :
    ∃ dψ : ↥(witness_obsLaw.tangentRef witness_vdv.toCensoringLaw) →L[ℝ] ℝ,
      Pathwise.IsEfficientInfluenceFunction Pw
        (witness_obsLaw.tangentRef witness_vdv.toCensoringLaw) dψ
        witness_obsLaw.eifC.toL2ZeroMean := by
  obtain ⟨dψ, h1, h0⟩ := witness_obsLaw.exists_thetaCoord_ref witness_vdv.toCensoringLaw
  exact ⟨dψ, witness_obsLaw.cox_full_isEIF_ref _ dψ h1 h0⟩

/-- The risk-set moments and the cumulative hazard of the witness, defined as `Registered`
requires. -/
def wL0 : ℝ → ℝ → ℝ := fun s θ => ∫ ω, atRisk s (Yw ω) * Real.exp (θ * Zw ω) ∂Pw
def wL1 : ℝ → ℝ → ℝ := fun s θ => ∫ ω, atRisk s (Yw ω) * Zw ω * Real.exp (θ * Zw ω) ∂Pw
def wL2 : ℝ → ℝ → ℝ := fun s θ => ∫ ω, atRisk s (Yw ω) * Zw ω ^ 2 * Real.exp (θ * Zw ω) ∂Pw
def wLam : ℝ → ℝ := fun y => Λw.real (Set.Icc 0 y)

/-- **The registered symbols are instantiable at the witness**, `origin` included (`Λw` lives on
`[0, 1]`). -/
theorem witness_registered : Registered Pw Yw Zw θw Λw wL0 wL1 wL2 wLam where
  L0_def := fun _ => rfl
  L1_def := fun _ => rfl
  L2_def := fun _ => rfl
  Lam_def := fun _ => rfl
  origin := Λw_nonneg_support

/-- **Every hypothesis of the model form holds at one law**: `VdVModel` and `Registered` (with
`origin`), and the θ-coordinate exists on the span of the generators. -/
theorem witness_model_form :
    VdVModel Pw Yw Dw Zw θw 1 Λw νw fw ∧ Registered Pw Yw Zw θw Λw wL0 wL1 wL2 wLam ∧
      ∃ dψ : ↥witness_vdv.tangent →L[ℝ] ℝ,
        dψ ⟨witness_vdv.toCoxScoreLaw.thetaGen,
          witness_vdv.toCoxScoreLaw.thetaGen_mem_ref witness_vdv.toPW.toCensoringLaw⟩ = 1 ∧
        ∀ x (hx : x ∈ witness_vdv.toCoxScoreLaw.nuisGenRef witness_vdv.toPW.toCensoringLaw),
          dψ ⟨x, witness_vdv.toCoxScoreLaw.nuisGenRef_mem witness_vdv.toPW.toCensoringLaw hx⟩ = 0 :=
  ⟨witness_vdv, witness_registered, witness_vdv.exists_thetaCoord_vdv⟩

/-- At the witness, every generator of the full tangent span is a score of a submodel of van der
Vaart's model through `Pw`. -/
theorem witness_tangent_connection :
    ∀ x ∈ insert witness_vdv.toCoxScoreLaw.thetaGen
      (witness_vdv.toCoxScoreLaw.nuisGenRef witness_vdv.toPW.toCensoringLaw),
      IsModelScore Pw Yw Dw Zw θw Λw νw fw x :=
  witness_vdv.tangent_connection

/-! ### The censoring scores are genuinely nonzero at the witness -/

theorem censHaz_w (z : Bool) {v : ℝ} (hv0 : 0 ≤ v) (hv1 : v < 1) :
    censHaz νw fw v (zv z) = f0 z v / (1 - alpha z * v) := by
  have hpos : 0 < 1 - alpha z * v := by nlinarith [alpha_le z, alpha_nonneg z]
  rw [censHaz, censSurv_w z hv0 hv1, fw_zv]
  simp only [fCb, if_pos hv1, if_pos hv0]
  rw [mul_comm (1 - alpha z * v), mul_div_mul_left _ _ (Real.exp_pos _).ne']

theorem censHaz_w_bound (z : Bool) (v : ℝ) : |censHaz νw fw v (zv z)| ≤ 4 := by
  rw [abs_of_nonneg (censHaz_nonneg fw_nonneg v _)]
  by_cases hv1 : v < 1
  · by_cases hv0 : 0 ≤ v
    · rw [censHaz_w z hv0 hv1]
      have hden : 1 / 4 ≤ 1 - alpha z * v := by nlinarith [alpha_le z, alpha_nonneg z]
      rw [div_le_iff₀ (by linarith)]
      nlinarith [f0_le z hv0 hv1.le]
    · rw [censHaz, fw_zv]
      simp [fCb, hv1, hv0]
  · by_cases hv : v = 1
    · subst hv
      rw [censHaz, censSurv_w_one, fw_zv]
      have hne : (1 - alpha z) * Real.exp (bz z) ≠ 0 :=
        mul_ne_zero (by linarith [alpha_le z]) (Real.exp_pos _).ne'
      simp only [fCb, lt_irrefl, if_false, if_true]
      rw [div_self hne]; norm_num
    · rw [censHaz, fw_zv]
      simp [fCb, hv1, hv]

/-- The censoring score `M^C_1` (direction `c ≡ 1`) of the witness. -/
def censScore1 : CandidateIF Pw :=
  witness_vdvPW.toCoxScoreLaw.censCRef witness_vdvPW.toCensoringLaw (fun _ _ => 1) (mart_one 1)

/-- The censoring cumulative hazard of the witness on `[0, 1)` is at most `4 y`. -/
theorem cum_censHaz_w_le (z : Bool) {y : ℝ} (hy0 : 0 ≤ y) (hy1 : y < 1) :
    cum νw (fun v => 1 * censHaz νw fw v (zv z)) y ≤ 4 * y := by
  have hγ : IsBM (fun v => 1 * censHaz νw fw v (zv z)) :=
    ⟨measurable_const.mul (measurable_censHaz_left fw_meas _), 4, fun v => by
      show |1 * censHaz νw fw v (zv z)| ≤ 4
      rw [one_mul]; exact censHaz_w_bound z v⟩
  rw [cum_νw _ hγ, atRisk_of_lt hy1, zero_mul, add_zero]
  calc ∫ v, atRisk v y * (1 * censHaz νw fw v (zv z)) ∂U01
      ≤ ∫ v, 4 * atRisk v y ∂U01 := by
        refine integral_mono ((isBM_atRisk measurable_id' measurable_const).mul hγ).integrable
          ((isBM_atRisk measurable_id' measurable_const).integrable.const_mul 4) fun v => ?_
        show atRisk v y * (1 * censHaz νw fw v (zv z)) ≤ 4 * atRisk v y
        have h1 : censHaz νw fw v (zv z) ≤ 4 := (le_abs_self _).trans (censHaz_w_bound z v)
        have h2 := atRisk_nonneg v y
        rw [one_mul]
        nlinarith
    _ = 4 * y := by
        rw [integral_const_mul]
        have e : ∫ v, atRisk v y ∂U01 = y := by
          rw [U01, ← integral_Icc_eq_integral_Ico]; exact integral_Icc_atRisk ⟨hy0, hy1.le⟩
        rw [e]

/-- On `{Δ = 0, 0 ≤ Y < 1/8}` the censoring score `M^C_1 = 1 − Γ_Z(Y)` is at least `1/2`. -/
theorem witness_cens_raw_pos {ω : Om} (hD : Dw ω = 0) (hy0 : 0 ≤ Yw ω) (hy8 : Yw ω < 1 / 8) :
    0 < censScore1.raw ω := by
  have hc := cum_censHaz_w_le ω.1 hy0 (by linarith)
  show 0 < (1 - Dw ω) * 1 - cum νw (fun v => 1 * censHaz νw fw v (zv ω.1)) (Yw ω)
  rw [hD]
  linarith

/-- `Pw{Δ = 0, 0 ≤ Y < 1/8} > 0`. -/
theorem witness_S_pos : 0 < Pw {ω : Om | Dw ω = 0 ∧ 0 ≤ Yw ω ∧ Yw ω < 1 / 8} := by
  set S : Set Om := {ω : Om | Dw ω = 0 ∧ 0 ≤ Yw ω ∧ Yw ω < 1 / 8} with hS
  have hSm : MeasurableSet S :=
    (measurableSet_eq_fun measurable_Dw measurable_const).inter
      ((measurableSet_le measurable_const measurable_Yw).inter
        (measurableSet_lt measurable_Yw measurable_const))
  have hIm : Measurable (S.indicator (1 : Om → ℝ≥0∞)) := measurable_const.indicator hSm
  rw [← lintegral_indicator_one hSm, lintegral_Pw _ hIm, Fintype.sum_bool]
  have hvol : ∫⁻ y, ENNReal.ofReal (1 / 4) * (Set.Ico (0 : ℝ) (1 / 8)).indicator 1 y ∂U01
      = ENNReal.ofReal (1 / 4) * ENNReal.ofReal (1 / 8) := by
    have hm : Measurable ((Set.Ico (0 : ℝ) (1 / 8)).indicator (1 : ℝ → ℝ≥0∞)) :=
      measurable_one.indicator measurableSet_Ico
    rw [lintegral_const_mul _ hm,
      lintegral_indicator_one measurableSet_Ico, U01, Measure.restrict_apply measurableSet_Ico,
      Set.inter_eq_left.mpr (Set.Ico_subset_Ico le_rfl (by norm_num)), Real.volume_Ico]
    norm_num
  have hB : ENNReal.ofReal (1 / 4) * ENNReal.ofReal (1 / 8)
      ≤ ∫⁻ y, ENNReal.ofReal (f0 false y) * S.indicator 1 ((false, false, y) : Om) ∂U01 := by
    rw [← hvol]
    refine lintegral_mono_ae ?_
    filter_upwards [ae_restrict_mem measurableSet_Ico] with y hy
    by_cases h8 : y < 1 / 8
    · rw [Set.indicator_of_mem (show y ∈ Set.Ico (0 : ℝ) (1 / 8) from ⟨hy.1, h8⟩),
        Set.indicator_of_mem (show ((false, false, y) : Om) ∈ S from ⟨rfl, hy.1, h8⟩)]
      exact mul_le_mul_left (ENNReal.ofReal_le_ofReal (f0_ge false hy.1 hy.2.le)) _
    · rw [Set.indicator_of_notMem (show y ∉ Set.Ico (0 : ℝ) (1 / 8) from fun h => h8 h.2),
        mul_zero]
      exact zero_le _
  have hpos : 0 < ENNReal.ofReal (1 / 4) * ENNReal.ofReal (1 / 8) :=
    ENNReal.mul_pos (by norm_num) (by norm_num)
  have hBpos := hpos.trans_le hB
  refine lt_of_lt_of_le ?_ le_add_self
  exact ENNReal.mul_pos (by norm_num) (lt_of_lt_of_le hBpos (le_trans le_self_add le_add_self)).ne'

/-- **The censoring score `M^C_1` is a NONZERO element of `L²₀(Pw)`.** -/
theorem witness_cens_score_ne_zero : censScore1.toL2ZeroMean ≠ 0 := by
  intro h0
  have h1 := censScore1.coeFn_toL2ZeroMean
  rw [h0] at h1
  have h2 : ((((0 : ↥(L2ZeroMean Pw)) : Lp ℝ 2 Pw)) : Om → ℝ) =ᵐ[Pw] 0 := by
    rw [ZeroMemClass.coe_zero]; exact Lp.coeFn_zero ℝ 2 Pw
  have hae : censScore1.raw =ᵐ[Pw] 0 := h1.symm.trans h2
  have hS : Pw {ω : Om | Dw ω = 0 ∧ 0 ≤ Yw ω ∧ Yw ω < 1 / 8} = 0 := by
    refine measure_mono_null (fun ω hω => ?_) (ae_iff.mp hae)
    show ¬ censScore1.raw ω = (0 : Om → ℝ) ω
    exact (witness_cens_raw_pos hω.1 hω.2.1 hω.2.2).ne'
  exact witness_S_pos.ne' hS

/-- **The censoring score is a genuinely new tangent direction**: `M^C_1 ∉ T` (the declared tangent
span of headline A), although it is a generator of the full tangent span. -/
theorem witness_cens_score_not_mem_tangent : censScore1.toL2ZeroMean ∉ witness_law.tangent :=
  witness_vdvPW.toCoxScoreLaw.censRef_not_mem_tangent witness_vdvPW.toCensoringLaw (mart_one 1)
    witness_cens_score_ne_zero

theorem witness_cens_score_mem_full :
    censScore1.toL2ZeroMean ∈ witness_vdvPW.tangent :=
  witness_vdvPW.toCoxScoreLaw.nuisGenRef_mem witness_vdvPW.toCensoringLaw
    (Or.inr ⟨fun _ _ => 1, mart_one 1, rfl⟩)

/-- At the witness the observation constraints hold at every `ω`, so the modification of
`(Δ, Z)` used by `VdVModel.toCoxScoreLaw` is the identity, and the censoring score `M^C_1` of the
almost-sure model is the witness's `censScore1`. -/
theorem witness_cens_score_eq_as :
    (witness_vdv.toCoxScoreLaw.censCRef witness_vdv.toPW.toCensoringLaw (fun _ _ => 1)
      (mart_one 1)).toL2ZeroMean = censScore1.toL2ZeroMean := by
  refine CandidateIF.toL2ZeroMean_eq_of_aeEq (Filter.Eventually.of_forall fun ω => ?_)
  have hok : (Dw ω = 0 ∨ Dw ω = 1) ∧ |Zw ω| ≤ 1 := ⟨Dw_bin ω, abs_Zw_le ω⟩
  change censFun νw (censHaz νw fw) (fun _ _ => 1) (Yw ω) (modD Dw Zw 1 ω) (modZ Dw Zw 1 ω)
    = censFun νw (censHaz νw fw) (fun _ _ => 1) (Yw ω) (Dw ω) (Zw ω)
  simp only [modD, modZ, if_pos hok]

/-- The censoring score `M^C_1` is a generator of the full tangent span of the almost-sure model
at the witness; with `witness_cens_score_ne_zero` and `witness_cens_score_not_mem_tangent`, the
full span of `VdVModel` is strictly larger than the declared span of headline A. -/
theorem witness_cens_score_mem_full_as :
    censScore1.toL2ZeroMean ∈ witness_vdv.tangent := by
  rw [← witness_cens_score_eq_as]
  exact witness_vdv.toCoxScoreLaw.nuisGenRef_mem witness_vdv.toPW.toCensoringLaw
    (Or.inr ⟨fun _ _ => 1, mart_one 1, rfl⟩)

/-- **The audit mutations are refuted** (the same witness facts, stated for the full model):
no projection, sign flip, and the multiplier `L₂` instead of `L₀` fail orthogonality to the
baseline-hazard scores, which are generators of the full span. -/
theorem witness_mutations_refuted :
    (¬ ∀ b, TimeDir b → ∫ ω, (ellDot Λw θw Yw Dw Zw ω - scoreOp Λw θw Yw Dw Zw (fun _ => 0) ω)
        * scoreOp Λw θw Yw Dw Zw b ω ∂Pw = 0) ∧
    (¬ ∀ b, TimeDir b → ∫ ω, (ellDot Λw θw Yw Dw Zw ω
        - scoreOp Λw θw Yw Dw Zw (fun t => -aStar Pw θw Yw Zw t) ω)
        * scoreOp Λw θw Yw Dw Zw b ω ∂Pw = 0) ∧
    (¬ ∀ b, TimeDir b → ∫ ω, (ellDot Λw θw Yw Dw Zw ω - scoreOp Λw θw Yw Dw Zw
        (fun t => riskMom Pw θw Yw Zw 1 t / riskMom Pw θw Yw Zw 2 t) ω)
        * scoreOp Λw θw Yw Dw Zw b ω ∂Pw = 0) :=
  ⟨witness_no_projection_fails, witness_sign_flip_fails, witness_wrong_operator_fails⟩

end Witness

#print axioms Witness.witness_compensator
#print axioms Witness.effInfo_w_pos
#print axioms Witness.witness_law
#print axioms Witness.witness_isEIF
#print axioms Witness.witness_aStar_varies
#print axioms Witness.witness_projection_pos
#print axioms Witness.witness_no_projection_fails
#print axioms Witness.witness_sign_flip_fails
#print axioms Witness.witness_wrong_operator_fails
#print axioms Witness.witness_code_adjoint_rule_fails
#print axioms Witness.witness_censoring
#print axioms Witness.witness_full_isEIF
#print axioms Witness.lintegral_Pw
#print axioms Witness.witness_density
#print axioms Witness.witness_vdvPW
#print axioms Witness.witness_vdv
#print axioms Witness.witness_vdv_isEIF
#print axioms Witness.witness_tangent_connection
#print axioms Witness.witness_cens_score_ne_zero
#print axioms Witness.witness_cens_score_not_mem_tangent
#print axioms Witness.witness_cens_score_mem_full
#print axioms Witness.witness_cens_score_eq_as
#print axioms Witness.witness_cens_score_mem_full_as
#print axioms Witness.witness_mutations_refuted
#print axioms Witness.witness_obsLaw
#print axioms Witness.witness_obs_isEIF
#print axioms Witness.witness_registered
#print axioms Witness.witness_model_form

end

end AutoEIF.CoxScoreOperator

/-! # Non-vacuity of the FULL statement at the witness -/

namespace AutoEIF.CoxScoreOperator

noncomputable section

namespace Witness

/-- **The full statement is non-vacuous**: at the witness (a law of van der Vaart's model,
`witness_vdv`), the θ-coordinate exists on the closed tangent space, every generator is the score
of a QMD submodel of the model, and the candidate is the efficient influence function relative
to the closed tangent space. -/
theorem witness_vdv_full : ∃ dψ : ↥witness_vdv.closedTangent →L[ℝ] ℝ,
    (∀ x ∈ witness_vdv.qmdTangentSpec.carrier, IsQMDModelScore Pw Yw Dw Zw θw Λw νw fw x) ∧
      witness_vdv.closedTangent = TangentAbstract.tangentSpace witness_vdv.qmdTangentSpec ∧
      Pathwise.IsEfficientInfluenceFunction Pw witness_vdv.closedTangent dψ
        witness_vdv.toCoxScoreLaw.eifC.toL2ZeroMean := by
  obtain ⟨dψ, ⟨h1, h0⟩, -⟩ := witness_vdv.existsUnique_thetaCoord_closed
  exact ⟨dψ, witness_vdv.cox_vdv_full dψ h1 h0⟩

/-- The nonzero censoring score `M^C_1` of the witness (`witness_cens_score_ne_zero`, not in the
span of headline A) is the score of a QMD submodel of van der Vaart's model. -/
theorem witness_cens_score_isQMD :
    IsQMDModelScore Pw Yw Dw Zw θw Λw νw fw censScore1.toL2ZeroMean := by
  rw [← witness_cens_score_eq_as]
  exact witness_vdv.censCRef_isQMDModelScore (mart_one 1)

/-- **Every hypothesis of the certificate's first conjunct holds at one law, with what it
states**: `Registered` (with `origin`) beside `VdVModel` (`witness_vdv`); the θ-coordinate exists
and is unique on the closed tangent space; the θ-generator is the QMD score of a submodel with
`θ_t = θ + t` and every nuisance generator of one with `θ_t = θ`. -/
theorem witness_model_form_full :
    Registered Pw Yw Zw θw Λw wL0 wL1 wL2 wLam ∧
      (∃! dψ : ↥witness_vdv.closedTangent →L[ℝ] ℝ,
        dψ ⟨witness_vdv.toCoxScoreLaw.thetaGen, witness_vdv.tangent_le_closedTangent
          (witness_vdv.toCoxScoreLaw.thetaGen_mem_ref witness_vdv.toPW.toCensoringLaw)⟩ = 1 ∧
        ∀ x (hx : x ∈ witness_vdv.toCoxScoreLaw.nuisGenRef witness_vdv.toPW.toCensoringLaw),
          dψ ⟨x, witness_vdv.tangent_le_closedTangent
            (witness_vdv.toCoxScoreLaw.nuisGenRef_mem witness_vdv.toPW.toCensoringLaw hx)⟩ = 0) ∧
      IsQMDModelScoreAlong Pw Yw Dw Zw θw Λw νw fw (fun t => θw + t)
        witness_vdv.toCoxScoreLaw.thetaGen ∧
      ∀ x ∈ witness_vdv.toCoxScoreLaw.nuisGenRef witness_vdv.toPW.toCensoringLaw,
        IsQMDModelScoreAlong Pw Yw Dw Zw θw Λw νw fw (fun _ => θw) x :=
  ⟨witness_registered, witness_vdv.existsUnique_thetaCoord_closed,
    witness_vdv.generator_isQMDAlong⟩

end Witness

end

end AutoEIF.CoxScoreOperator

#print axioms AutoEIF.CoxScoreOperator.Witness.witness_vdv_full
#print axioms AutoEIF.CoxScoreOperator.Witness.witness_cens_score_isQMD
#print axioms AutoEIF.CoxScoreOperator.Witness.witness_model_form_full
