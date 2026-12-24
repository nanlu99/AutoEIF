/-
# The analytic core, and the certificate, for the selected-maximum representer

The parameter is the value of the optimal treatment rule,

    Ψ(P) = E_P[ max{ μ₁(X), μ₀(X) } ]
    Ψ(P) = max{ E_P[Y | R=1], E_P[Y | R=0] }                    (X degenerate)

with `μ_r(x) = E_P[Y | R = r, X = x]` and `π_r(x) = P(R = r | X = x)`, and the
candidate AutoEIF emits is

    φ(o) = Σ_r 1{d*(x) = r} · 1{R = r}/π_r(x) · (y − μ_r(x))
           + max{μ₁(x), μ₀(x)} − Ψ(P),     d*(x) = 1{μ₁(x) > μ₀(x)}.

The route is `optimal_rule_value_strict` (`docs/formal-verification.md`). This file states
its hypotheses, proves that the branch convention is immaterial under the uniqueness
hypothesis, and proves the conditional theorem.

## What is proved here

* `max_eq_step` — the IR's `max`-free rendering `max a b = b + (a−b)·Step(a−b)`
  is an identity, tie included. Unconditional.
* `weight_abs_le` — the selected inverse-propensity weight is bounded by `1/ε`.
* `memLp2_mul_of_bounded`, `memLp_max` — square-integrability of the pieces.
* `resid_condExp_eq_zero`, `integral_mul_eq_zero_of_condExp_eq_zero`,
  `weighted_residual_memLp_and_mean_zero` — the centring of one arm's residual
  block, from the nuisance identity and the σ-measurability of the selector.
* `hRepr_memLp`, `hRepr_integral` — the compiled derivative's representer is in
  `L²(P)` and integrates to `Ψ(P)`, so subtracting `Ψ(P)` centres it: the
  centring and square-integrability argument for the representer.
* `selected_maximum_isEIF` — the headline, for the IR (`Step`) rendering.
* `selected_maximum_isEIF_strict_convention` — the headline for the engine's
  STRICT (`StrictStep`) rendering, which carries the uniqueness hypothesis
  `hUnique` explicitly.

## Scope — `docs/trust-model.md`

Lean verification **begins at the compiled derivative**. `hRepr` below is the
representer the symbolic layer compiled; `derivCLM` is the derivative
functional `s ↦ ⟪hRepr, s⟫` built from it. What the kernel checks is that the
candidate is a legitimate element of `L²₀(P)` and represents *that* functional
on the declared tangent space. Nothing here re-proves that `hRepr` is the
Gâteaux derivative of `Ψ`: the compiled derivative is the starting point.
So the conclusion is the EIF property *relative to the compiled derivative and
the tangent-space specification*, exactly as the trust model states.

## The tie, and why the uniqueness hypothesis is carried explicitly

`Step(a) = 1{a ≥ 0}` (`autoeif.ir.Step`) and `StrictStep(a) = 1{a > 0}`
(`autoeif.ir.StrictStep`) agree off `{a = 0}` and disagree on it. The two
selectors AutoEIF's engine emits are `StrictStep(μ₁−μ₀)` and
`StrictStep(μ₀−μ₁)`; they sum to `1{μ₁ ≠ μ₀}`, i.e. to ZERO at a tie
(`strictStep_pair_at_tie`). The naive `Step` pair sums to TWO at a tie
(`step_pair_at_tie`). Both facts are theorems below rather than remarks,
because they are what makes the hypothesis load-bearing.

`P(μ₁(X) = μ₀(X)) = 0` is therefore an explicit named hypothesis —
`hUnique : ∀ᵐ ω ∂P, mu1 ω ≠ mu0 ω` — of
`selected_maximum_isEIF_strict_convention`, and it is *not* hidden inside the
`SelectedMaximumLaw` bundle. It constrains where `P` sits and mentions no
candidate. It is SUFFICIENT and NOT NECESSARY: some laws with ties satisfy the
conclusion anyway, and nothing here claims a tie implies nonregularity.

## Scope

No hypothesis of any theorem below mentions an influence function, a candidate,
a tangent space, or efficiency. Centring, square-integrability, representation
and membership are CONCLUSIONS. The efficiency step is taken by StatLean's
`EIF.candidate_isEIF_of_full_tangent` from those conclusions.

Also absent: any claim about exceptional laws. Where `P(μ₁ = μ₀) > 0` this file
says nothing, and `step_pair_at_tie` / `strictStep_pair_at_tie` are precisely
the record that it cannot.

`weight_abs_le`, `memLp2_mul_of_bounded`, `resid_condExp_eq_zero`,
`integral_mul_eq_zero_of_condExp_eq_zero` and
`weighted_residual_memLp_and_mean_zero` are `AutoEIF.FixedReferenceMean`'s, with
the weight specialised to a selected inverse-propensity weight. They are
restated rather than imported because generated certificates *inline* their
prelude's text, so each prelude has to stand alone.

## A note on binder order

The section variables are declared `{m m₀ : MeasurableSpace Ω}`, in that order,
which is Mathlib's convention in its own conditional-expectation files and is
load-bearing here rather than cosmetic. Lean puts EVERY local of class type
into the instance set, so with `m` declared last, StatLean's
`CandidateIF P` / `L2ZeroMean P` would synthesize the SUB-σ-algebra for the
ambient one and fail to unify with `P`, with
"synthesized `m`, inferred `m₀`" errors. Every measure binder additionally
writes `Measure[m₀] Ω` rather than `Measure Ω`, so the ambient space is pinned
by the type and not by a search.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.SelectedMaximum

/-! ## §1 The two threshold conventions

`step` is `autoeif.ir.Step`, rendered by `formal.lean_codegen` as
`if (0 : ℝ) ≤ a then 1 else 0`; `strictStep` is `autoeif.ir.StrictStep`. -/

/-- The IR's `Step`: `1{a ≥ 0}`. -/
noncomputable def step (a : ℝ) : ℝ := if (0 : ℝ) ≤ a then 1 else 0

/-- The IR's `StrictStep`: `1{a > 0}`. The engine's branch indicator. -/
noncomputable def strictStep (a : ℝ) : ℝ := if (0 : ℝ) < a then 1 else 0

theorem step_of_nonneg {a : ℝ} (h : 0 ≤ a) : step a = 1 := if_pos h

theorem step_of_neg {a : ℝ} (h : a < 0) : step a = 0 := if_neg (not_le.mpr h)

theorem strictStep_of_pos {a : ℝ} (h : 0 < a) : strictStep a = 1 := if_pos h

theorem strictStep_of_nonpos {a : ℝ} (h : a ≤ 0) : strictStep a = 0 :=
  if_neg (not_lt.mpr h)

theorem step_nonneg (a : ℝ) : 0 ≤ step a := by
  rcases le_or_gt 0 a with h | h
  · rw [step_of_nonneg h]; norm_num
  · rw [step_of_neg h]

theorem step_le_one (a : ℝ) : step a ≤ 1 := by
  rcases le_or_gt 0 a with h | h
  · rw [step_of_nonneg h]
  · rw [step_of_neg h]; norm_num

theorem one_sub_step_nonneg (a : ℝ) : 0 ≤ 1 - step a := by
  have := step_le_one a; linarith

theorem one_sub_step_le_one (a : ℝ) : 1 - step a ≤ 1 := by
  have := step_nonneg a; linarith

/-- **The IR's `max`-free rendering is exact, tie included.**

`max{a,b} = b + (a−b)·Step(a−b)`. At `a = b` the right-hand side is `b`, not
`a + b`: this is the identity behind the statement that the
candidate IS expressible in the IR's constructor set. Unconditional — the
uniqueness hypothesis plays no part here. -/
theorem max_eq_step (a b : ℝ) : max a b = b + (a - b) * step (a - b) := by
  rcases le_or_gt b a with h | h
  · rw [step_of_nonneg (by linarith), max_eq_left h]; ring
  · rw [step_of_neg (by linarith), max_eq_right h.le]; ring

/-- Off the tie the two conventions coincide. -/
theorem step_eq_strictStep_of_ne {a : ℝ} (h : a ≠ 0) : step a = strictStep a := by
  rcases h.lt_or_gt with hlt | hgt
  · rw [step_of_neg hlt, strictStep_of_nonpos hlt.le]
  · rw [step_of_nonneg hgt.le, strictStep_of_pos hgt]

/-- Off the tie, the complement rendering of the second branch coincides with
the engine's second strict indicator. -/
theorem one_sub_step_eq_strictStep_neg {a : ℝ} (h : a ≠ 0) :
    1 - step a = strictStep (-a) := by
  rcases h.lt_or_gt with hlt | hgt
  · rw [step_of_neg hlt, strictStep_of_pos (by linarith)]; ring
  · rw [step_of_nonneg hgt.le, strictStep_of_nonpos (by linarith)]; ring

/-- **The trap, as a theorem.** At a tie the naive `Step` pair sums to `2`: both
arms are selected. -/
theorem step_pair_at_tie : step (0 : ℝ) + step (-(0 : ℝ)) = 2 := by
  rw [neg_zero, step_of_nonneg (le_refl (0 : ℝ))]; norm_num

/-- **The trap, other side.** At a tie the engine's strict pair sums to `0`:
neither arm is selected: the engine does not average at a tie, so the tie set
must be excluded by hypothesis. -/
theorem strictStep_pair_at_tie : strictStep (0 : ℝ) + strictStep (-(0 : ℝ)) = 0 := by
  rw [neg_zero, strictStep_of_nonpos (le_refl (0 : ℝ))]; norm_num

/-- Off the tie, both renderings partition: the pair sums to `1`. -/
theorem step_pair_off_tie {a : ℝ} (h : a ≠ 0) : step a + step (-a) = 1 := by
  rcases h.lt_or_gt with hlt | hgt
  · rw [step_of_neg hlt, step_of_nonneg (by linarith)]; ring
  · rw [step_of_nonneg hgt.le, step_of_neg (by linarith)]; ring

theorem strictStep_pair_off_tie {a : ℝ} (h : a ≠ 0) :
    strictStep a + strictStep (-a) = 1 := by
  rcases h.lt_or_gt with hlt | hgt
  · rw [strictStep_of_nonpos hlt.le, strictStep_of_pos (by linarith)]; ring
  · rw [strictStep_of_pos hgt, strictStep_of_nonpos (by linarith)]; ring

theorem measurable_step : Measurable step := by
  have hs : MeasurableSet {a : ℝ | (0 : ℝ) ≤ a} :=
    measurableSet_le measurable_const measurable_id
  exact Measurable.ite hs measurable_const measurable_const

theorem measurable_strictStep : Measurable strictStep := by
  have hs : MeasurableSet {a : ℝ | (0 : ℝ) < a} :=
    measurableSet_lt measurable_const measurable_id
  exact Measurable.ite hs measurable_const measurable_const

/-! ## §2 Generic analytic lemmas

Nothing in this section knows about the selected maximum. Every statement is
about a measure, a sub-σ-algebra and real-valued functions. -/

variable {Ω : Type*} {m m₀ : MeasurableSpace Ω}

/-- Real-valued reciprocals are measurable (`ℝ` is a `GroupWithZero` with
continuous inversion away from zero, so `MeasurableInv ℝ` is available). -/
theorem measurable_inv_real {f : Ω → ℝ} (hf : Measurable[m] f) :
    Measurable[m] (fun ω => (f ω)⁻¹) := hf.inv

/-- **Positivity ⟹ a bounded selected weight.**

`W = sel · π⁻¹` with `0 ≤ sel ≤ 1` and `π ≥ ε > 0` is between `0` and `1/ε`.
`sel` is an arbitrary function constrained to `[0,1]`; the bound is derived. -/
theorem weight_abs_le {P : Measure[m₀] Ω} {sel pi : Ω → ℝ} {ε : ℝ}
    (hsel : ∀ ω, 0 ≤ sel ω ∧ sel ω ≤ 1)
    (hε : 0 < ε) (hpos : ∀ᵐ ω ∂P, ε ≤ pi ω) :
    ∀ᵐ ω ∂P, |sel ω * (pi ω)⁻¹| ≤ ε⁻¹ := by
  filter_upwards [hpos] with ω hp
  obtain ⟨hs0, hs1⟩ := hsel ω
  have hpi : (0 : ℝ) < pi ω := lt_of_lt_of_le hε hp
  have hinvpos : (0 : ℝ) < (pi ω)⁻¹ := inv_pos.mpr hpi
  have hεinvpos : (0 : ℝ) < ε⁻¹ := inv_pos.mpr hε
  have hinv : (pi ω)⁻¹ ≤ ε⁻¹ := by
    have h1 : ε * (pi ω)⁻¹ ≤ pi ω * (pi ω)⁻¹ :=
      mul_le_mul_of_nonneg_right hp hinvpos.le
    rw [mul_inv_cancel₀ (ne_of_gt hpi)] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hεinvpos.le
    rw [← mul_assoc, inv_mul_cancel₀ (ne_of_gt hε), one_mul, mul_one] at h2
    exact h2
  have hnn : (0 : ℝ) ≤ sel ω * (pi ω)⁻¹ := mul_nonneg hs0 hinvpos.le
  rw [abs_of_nonneg hnn]
  calc sel ω * (pi ω)⁻¹ ≤ 1 * ε⁻¹ := mul_le_mul hs1 hinv hinvpos.le zero_le_one
    _ = ε⁻¹ := one_mul _

/-- A bounded factor times an `L²` factor is `L²`. No sign condition on `C`. -/
theorem memLp2_mul_of_bounded {P : Measure[m₀] Ω} {W U : Ω → ℝ} {C : ℝ}
    (hWm : AEStronglyMeasurable W P) (hb : ∀ᵐ ω ∂P, |W ω| ≤ C)
    (hU : MemLp U 2 P) : MemLp (fun ω => W ω * U ω) 2 P := by
  refine MemLp.mono (hU.const_mul C) (hWm.mul hU.aestronglyMeasurable) ?_
  filter_upwards [hb] with ω hω
  have h1 : ‖W ω * U ω‖ = |W ω| * |U ω| := by simp [Real.norm_eq_abs]
  have h2 : ‖C * U ω‖ = |C| * |U ω| := by simp [Real.norm_eq_abs]
  rw [h1, h2]
  exact mul_le_mul_of_nonneg_right (le_trans hω (le_abs_self C)) (abs_nonneg _)

/-- A pointwise maximum of two `L²` functions is `L²`: `|max a b| ≤ |a| + |b|`.

This is what makes `Ψ(P)` finite. -/
theorem memLp_max {P : Measure[m₀] Ω} {f g : Ω → ℝ}
    (hf : MemLp f 2 P) (hg : MemLp g 2 P) :
    MemLp (fun ω => max (f ω) (g ω)) 2 P := by
  -- `f ⊔ g` and `fun ω => max (f ω) (g ω)` are definitionally equal: on a
  -- `LinearOrder` the lattice `sup` IS `max`.
  have hmeas : AEStronglyMeasurable (fun ω => max (f ω) (g ω)) P :=
    hf.aestronglyMeasurable.sup hg.aestronglyMeasurable
  have hsum : MemLp (fun ω => ‖f ω‖ + ‖g ω‖) 2 P := hf.norm.add hg.norm
  refine MemLp.mono hsum hmeas ?_
  filter_upwards with ω
  simp only [Real.norm_eq_abs]
  rw [abs_of_nonneg (by positivity : (0 : ℝ) ≤ |f ω| + |g ω|)]
  rcases le_total (f ω) (g ω) with hle | hle
  · rw [max_eq_right hle]; linarith [abs_nonneg (f ω), le_abs_self (g ω)]
  · rw [max_eq_left hle]; linarith [abs_nonneg (g ω), le_abs_self (f ω)]

/-- **The nuisance identity ⟹ the arm residual is conditionally centred.**

`hnuis` says the registered nuisance is the true arm conditional mean: with
`RY = 1{R=r}·Y` and `Ry = 1{R=r}·μ_r(X)`, `E[RY | σ(X,R)] = Ry`. A statement
about the law and the nuisance symbol; it mentions no candidate. -/
theorem resid_condExp_eq_zero {P : Measure[m₀] Ω} [IsProbabilityMeasure P]
    (hm : m ≤ m₀) {RY Ry : Ω → ℝ}
    (hRYint : Integrable RY P) (hRyint : Integrable Ry P)
    (hRySM : StronglyMeasurable[m] Ry)
    (hnuis : P[RY | m] =ᵐ[P] Ry) :
    P[fun ω => RY ω - Ry ω | m] =ᵐ[P] 0 := by
  have hsub : P[fun ω => RY ω - Ry ω | m] =ᵐ[P] P[RY | m] - P[Ry | m] :=
    condExp_sub hRYint hRyint m
  have hself : P[Ry | m] = Ry := condExp_of_stronglyMeasurable hm hRySM hRyint
  filter_upwards [hsub, hnuis] with ω e1 e2
  rw [e1]
  simp only [Pi.sub_apply, hself, e2]
  simp

/-- A `m`-measurable factor times a conditionally centred factor integrates to
zero. This is where the selector's `σ(X)`-measurability does its work. -/
theorem integral_mul_eq_zero_of_condExp_eq_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] (hm : m ≤ m₀) {W U : Ω → ℝ}
    (hWm : StronglyMeasurable[m] W) (hU : Integrable U P)
    (hWU : Integrable (fun ω => W ω * U ω) P)
    (hUc : P[U | m] =ᵐ[P] 0) :
    ∫ ω, W ω * U ω ∂P = 0 := by
  have h1 : ∫ ω, (P[fun ω => W ω * U ω | m]) ω ∂P = ∫ ω, W ω * U ω ∂P :=
    integral_condExp hm
  have h2 : P[fun ω => W ω * U ω | m] =ᵐ[P] fun ω => W ω * (P[U | m]) ω :=
    condExp_mul_of_stronglyMeasurable_left hWm hWU hU
  rw [← h1, integral_congr_ae h2]
  have h3 : (fun ω => W ω * (P[U | m]) ω) =ᵐ[P] fun _ => (0 : ℝ) := by
    filter_upwards [hUc] with ω hω
    simp only [Pi.zero_apply] at hω
    simp [hω]
  rw [integral_congr_ae h3]
  simp

/-- **One arm's residual block: `L²` and mean zero, from premises about the law
alone.**

Note what is NOT assumed: `Ry ∈ L²` is DERIVED, from `MemLp.condExp`
(conditional Jensen) plus the nuisance identity. -/
theorem weighted_residual_memLp_and_mean_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] (hm : m ≤ m₀)
    {W RY Ry : Ω → ℝ} {C : ℝ}
    (hWm : StronglyMeasurable[m] W) (hb : ∀ᵐ ω ∂P, |W ω| ≤ C)
    (hRySM : StronglyMeasurable[m] Ry)
    (hRY2 : MemLp RY 2 P)
    (hnuis : P[RY | m] =ᵐ[P] Ry) :
    MemLp (fun ω => W ω * (RY ω - Ry ω)) 2 P
      ∧ ∫ ω, W ω * (RY ω - Ry ω) ∂P = 0 := by
  have hRy2 : MemLp Ry 2 P := MemLp.ae_eq hnuis (hRY2.condExp (m := m))
  have hU2 : MemLp (fun ω => RY ω - Ry ω) 2 P := hRY2.sub hRy2
  have hWU2 : MemLp (fun ω => W ω * (RY ω - Ry ω)) 2 P :=
    memLp2_mul_of_bounded ((hWm.mono hm).aestronglyMeasurable) hb hU2
  refine ⟨hWU2, ?_⟩
  have hUint : Integrable (fun ω => RY ω - Ry ω) P := hU2.integrable (by norm_num)
  have hWUint : Integrable (fun ω => W ω * (RY ω - Ry ω)) P :=
    hWU2.integrable (by norm_num)
  have hUc : P[fun ω => RY ω - Ry ω | m] =ᵐ[P] 0 :=
    resid_condExp_eq_zero hm (hRY2.integrable (by norm_num))
      (hRy2.integrable (by norm_num)) hRySM hnuis
  exact integral_mul_eq_zero_of_condExp_eq_zero hm hWm hUint hWUint hUc

/-! ## §3 The selected-maximum objects

`mu1 mu0` are the arm conditional means, `pi1 pi0` the arm propensities, `I1 I0`
the arm indicators `1{R = r}`, `Y` the outcome. All are functions of the
observation; the conditioning σ-algebra plays the role of `σ(X, R)` and the
nuisances are required to be measurable for it. -/

/-- The IR rendering of the arm-1 selector: `Step(μ₁ − μ₀) = 1{μ₁ ≥ μ₀}`. -/
noncomputable def sel₁ (mu1 mu0 : Ω → ℝ) : Ω → ℝ := fun ω => step (mu1 ω - mu0 ω)

/-- The IR rendering of the arm-0 selector, as the complement, so that the two
selectors partition the space EXACTLY (`Step(μ₀−μ₁)` would not: at a tie both
would be `1`, see `step_pair_at_tie`). -/
noncomputable def sel₀ (mu1 mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => 1 - step (mu1 ω - mu0 ω)

/-- The engine's arm-1 selector: `StrictStep(μ₁ − μ₀) = 1{μ₁ > μ₀}`. -/
noncomputable def selStrict₁ (mu1 mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => strictStep (mu1 ω - mu0 ω)

/-- The engine's arm-0 selector: `StrictStep(μ₀ − μ₁) = 1{μ₀ > μ₁}`. -/
noncomputable def selStrict₀ (mu1 mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => strictStep (mu0 ω - mu1 ω)

/-- One arm's weighted residual, `1{d* = r}·1{R = r}(Y − μ_r)/π_r`, written so
the weight `sel·π⁻¹` and the residual `1{R=r}Y − 1{R=r}μ_r` are the two factors
`weighted_residual_memLp_and_mean_zero` expects. -/
noncomputable def residualTerm (sel pi I mu Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => (sel ω * (pi ω)⁻¹) * (I ω * Y ω - I ω * mu ω)

/-- The plug-in block `max{μ₁, μ₀}`. -/
noncomputable def plugIn (mu1 mu0 : Ω → ℝ) : Ω → ℝ := fun ω => max (mu1 ω) (mu0 ω)

/-- The plug-in block in the IR's constructor set, by `max_eq_step`. -/
theorem plugIn_eq_ir (mu1 mu0 : Ω → ℝ) (ω : Ω) :
    plugIn mu1 mu0 ω = mu0 ω + (mu1 ω - mu0 ω) * step (mu1 ω - mu0 ω) :=
  max_eq_step _ _

/-- **The compiled derivative's representer**, in the IR (`Step`) rendering.

Built from the ESTIMAND's nuisances, never from a candidate: this is the object
Lean verification *starts* at, per `docs/trust-model.md`. -/
noncomputable def hRepr (mu1 mu0 pi1 pi0 I1 I0 Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => residualTerm (sel₁ mu1 mu0) pi1 I1 mu1 Y ω
         + residualTerm (sel₀ mu1 mu0) pi0 I0 mu0 Y ω
         + plugIn mu1 mu0 ω

/-- The same representer in the engine's STRICT rendering. -/
noncomputable def hReprStrict (mu1 mu0 pi1 pi0 I1 I0 Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => residualTerm (selStrict₁ mu1 mu0) pi1 I1 mu1 Y ω
         + residualTerm (selStrict₀ mu1 mu0) pi0 I0 mu0 Y ω
         + plugIn mu1 mu0 ω

/-- `Ψ(P) = E_P[max{μ₁, μ₀}]`. -/
noncomputable def psi (P : Measure[m₀] Ω) (mu1 mu0 : Ω → ℝ) : ℝ :=
  ∫ ω, plugIn mu1 mu0 ω ∂P

/-- The candidate: the representer centred by subtracting `Ψ(P)`. -/
noncomputable def candidateRaw (P : Measure[m₀] Ω)
    (mu1 mu0 pi1 pi0 I1 I0 Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => hRepr mu1 mu0 pi1 pi0 I1 I0 Y ω - psi P mu1 mu0

/-- The candidate in the engine's STRICT rendering. -/
noncomputable def candidateRawStrict (P : Measure[m₀] Ω)
    (mu1 mu0 pi1 pi0 I1 I0 Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => hReprStrict mu1 mu0 pi1 pi0 I1 I0 Y ω - psi P mu1 mu0

/-! ## §4 The hypotheses

Every field below constrains the law `P`, the σ-algebra `mSub`, or the
registered nuisance symbols. None mentions a candidate, an influence function, a
tangent space or efficiency. The bracketed names are the hypothesis keys of the
`optimal_rule_value_strict` route (`src/autoeif/formal/routes.py`).

The uniqueness hypothesis `P(μ₁ = μ₀) = 0` is NOT a field here: it
is needed only to pass between the `Step` and `StrictStep` renderings, and it
is carried into the formal statement rather than inherited silently. It therefore appears as a separate named binder on
`selected_maximum_isEIF_strict_convention`.

`mSub` is spelled differently from the section variable `m` on purpose: as an
explicit parameter it must not collide with the auto-included one, and keeping
it out of the section keeps `m₀` the last local `MeasurableSpace` in every
downstream context (see the binder-order note in the file header). -/
structure SelectedMaximumLaw (P : Measure[m₀] Ω) (mSub : MeasurableSpace Ω)
    (mu1 mu0 pi1 pi0 I1 I0 Y : Ω → ℝ) (ε : ℝ) : Prop where
  /-- `mSub` (the role of `σ(X, R)`) is a sub-σ-algebra of the ambient one. -/
  sigma_le : mSub ≤ m₀
  /-- `μ₁` is `mSub`-measurable: a function of the conditioning variables.
  [`dominated_conditional_means`] -/
  mu1_meas : StronglyMeasurable[mSub] mu1
  /-- `μ₀` is `mSub`-measurable. [`dominated_conditional_means`] -/
  mu0_meas : StronglyMeasurable[mSub] mu0
  /-- `π₁` is `mSub`-measurable. [`arm_positivity`, measurability part] -/
  pi1_meas : StronglyMeasurable[mSub] pi1
  /-- `π₀` is `mSub`-measurable. -/
  pi0_meas : StronglyMeasurable[mSub] pi0
  /-- `1{R=1}` is `mSub`-measurable: `mSub` sees the treatment. -/
  ind1_meas : StronglyMeasurable[mSub] I1
  /-- `1{R=0}` is `mSub`-measurable. -/
  ind0_meas : StronglyMeasurable[mSub] I0
  /-- `ε > 0`. [`arm_positivity`] -/
  eps_pos : 0 < ε
  /-- `π₁ ≥ ε` almost surely. [`arm_positivity`] -/
  pi1_lb : ∀ᵐ ω ∂P, ε ≤ pi1 ω
  /-- `π₀ ≥ ε` almost surely. [`arm_positivity`] -/
  pi0_lb : ∀ᵐ ω ∂P, ε ≤ pi0 ω
  /-- `1{R=1}` is an indicator. -/
  ind1_binary : ∀ ω, I1 ω = 0 ∨ I1 ω = 1
  /-- The two arm indicators are the two arms of ONE binary treatment. Used by
  `ind_partition`, so it is not decoration. -/
  ind_complement : ∀ ω, I0 ω = 1 - I1 ω
  /-- `1{R=1}·Y ∈ L²(P)`. [`square_integrable_outcome`] -/
  armY1_L2 : MemLp (fun ω => I1 ω * Y ω) 2 P
  /-- `1{R=0}·Y ∈ L²(P)`. [`square_integrable_outcome`] -/
  armY0_L2 : MemLp (fun ω => I0 ω * Y ω) 2 P
  /-- `E_P[μ₁(X)²] < ∞`. [`dominated_conditional_means`] -/
  mu1_L2 : MemLp mu1 2 P
  /-- `E_P[μ₀(X)²] < ∞`. [`dominated_conditional_means`] -/
  mu0_L2 : MemLp mu0 2 P
  /-- `E[1{R=1}Y | mSub] = 1{R=1}μ₁`: the registered nuisance IS the arm
  conditional mean. [`arm_conditional_mean_identity`] -/
  nuisance1 : P[fun ω => I1 ω * Y ω | mSub] =ᵐ[P] fun ω => I1 ω * mu1 ω
  /-- `E[1{R=0}Y | mSub] = 1{R=0}μ₀`. [`arm_conditional_mean_identity`] -/
  nuisance0 : P[fun ω => I0 ω * Y ω | mSub] =ᵐ[P] fun ω => I0 ω * mu0 ω

variable {P : Measure[m₀] Ω} {mu1 mu0 pi1 pi0 I1 I0 Y : Ω → ℝ} {ε : ℝ}

/-- The two arm indicators partition. -/
theorem ind_partition (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε)
    (ω : Ω) : I1 ω + I0 ω = 1 := by
  rw [h.ind_complement ω]; ring

/-! ## §5 The analytic core

The three measurability facts come first: they need no probability measure, so
they sit outside the `Core` section rather than silently carrying its
`IsProbabilityMeasure` instance. -/

/-- The arm-1 weight `Step(μ₁−μ₀)·π₁⁻¹` is `m`-measurable. -/
theorem weight₁_meas (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    StronglyMeasurable[m] (fun ω => sel₁ mu1 mu0 ω * (pi1 ω)⁻¹) := by
  have hstep : Measurable[m] (fun ω => step (mu1 ω - mu0 ω)) :=
    measurable_step.comp (h.mu1_meas.measurable.sub h.mu0_meas.measurable)
  exact (hstep.mul (measurable_inv_real h.pi1_meas.measurable)).stronglyMeasurable

/-- The arm-0 weight `(1 − Step(μ₁−μ₀))·π₀⁻¹` is `m`-measurable. -/
theorem weight₀_meas (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    StronglyMeasurable[m] (fun ω => sel₀ mu1 mu0 ω * (pi0 ω)⁻¹) := by
  have hstep : Measurable[m] (fun ω => (1 : ℝ) - step (mu1 ω - mu0 ω)) :=
    measurable_const.sub
      (measurable_step.comp (h.mu1_meas.measurable.sub h.mu0_meas.measurable))
  exact (hstep.mul (measurable_inv_real h.pi0_meas.measurable)).stronglyMeasurable

/-- The plug-in block is `L²`. -/
theorem plugIn_memLp (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    MemLp (plugIn mu1 mu0) 2 P :=
  memLp_max h.mu1_L2 h.mu0_L2

section Core

variable [IsProbabilityMeasure P]

/-- **Arm 1's block is `L²` and mean zero.** -/
theorem arm₁_memLp_and_mean_zero
    (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    MemLp (residualTerm (sel₁ mu1 mu0) pi1 I1 mu1 Y) 2 P
      ∧ ∫ ω, residualTerm (sel₁ mu1 mu0) pi1 I1 mu1 Y ω ∂P = 0 := by
  have hb : ∀ᵐ ω ∂P, |sel₁ mu1 mu0 ω * (pi1 ω)⁻¹| ≤ ε⁻¹ :=
    weight_abs_le (fun ω => ⟨step_nonneg _, step_le_one _⟩) h.eps_pos h.pi1_lb
  have hRySM : StronglyMeasurable[m] (fun ω => I1 ω * mu1 ω) :=
    h.ind1_meas.mul h.mu1_meas
  exact weighted_residual_memLp_and_mean_zero
    (W := fun ω => sel₁ mu1 mu0 ω * (pi1 ω)⁻¹)
    (RY := fun ω => I1 ω * Y ω) (Ry := fun ω => I1 ω * mu1 ω) (C := ε⁻¹)
    h.sigma_le (weight₁_meas h) hb hRySM h.armY1_L2 h.nuisance1

/-- **Arm 0's block is `L²` and mean zero.** -/
theorem arm₀_memLp_and_mean_zero
    (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    MemLp (residualTerm (sel₀ mu1 mu0) pi0 I0 mu0 Y) 2 P
      ∧ ∫ ω, residualTerm (sel₀ mu1 mu0) pi0 I0 mu0 Y ω ∂P = 0 := by
  have hb : ∀ᵐ ω ∂P, |sel₀ mu1 mu0 ω * (pi0 ω)⁻¹| ≤ ε⁻¹ :=
    weight_abs_le (fun ω => ⟨one_sub_step_nonneg _, one_sub_step_le_one _⟩)
      h.eps_pos h.pi0_lb
  have hRySM : StronglyMeasurable[m] (fun ω => I0 ω * mu0 ω) :=
    h.ind0_meas.mul h.mu0_meas
  exact weighted_residual_memLp_and_mean_zero
    (W := fun ω => sel₀ mu1 mu0 ω * (pi0 ω)⁻¹)
    (RY := fun ω => I0 ω * Y ω) (Ry := fun ω => I0 ω * mu0 ω) (C := ε⁻¹)
    h.sigma_le (weight₀_meas h) hb hRySM h.armY0_L2 h.nuisance0

/-- **The compiled representer is square integrable.** -/
theorem hRepr_memLp (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    MemLp (hRepr mu1 mu0 pi1 pi0 I1 I0 Y) 2 P :=
  ((arm₁_memLp_and_mean_zero h).1.add (arm₀_memLp_and_mean_zero h).1).add
    (plugIn_memLp h)

/-- **The representer integrates to `Ψ(P)`** (centring). Both residual blocks vanish; what is left is `E[max{μ₁,μ₀}]`. -/
theorem hRepr_integral (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    ∫ ω, hRepr mu1 mu0 pi1 pi0 I1 I0 Y ω ∂P = psi P mu1 mu0 := by
  have i1 : Integrable (residualTerm (sel₁ mu1 mu0) pi1 I1 mu1 Y) P :=
    (arm₁_memLp_and_mean_zero h).1.integrable (by norm_num)
  have i0 : Integrable (residualTerm (sel₀ mu1 mu0) pi0 I0 mu0 Y) P :=
    (arm₀_memLp_and_mean_zero h).1.integrable (by norm_num)
  have ipl : Integrable (plugIn mu1 mu0) P :=
    (plugIn_memLp h).integrable (by norm_num)
  have isum : Integrable (fun ω => residualTerm (sel₁ mu1 mu0) pi1 I1 mu1 Y ω
      + residualTerm (sel₀ mu1 mu0) pi0 I0 mu0 Y ω) P := i1.add i0
  simp only [hRepr]
  rw [integral_add isum ipl, integral_add i1 i0,
    (arm₁_memLp_and_mean_zero h).2, (arm₀_memLp_and_mean_zero h).2]
  simp [psi]

/-- **The candidate is in `L²(P)` and is centred.**

Both are CONCLUSIONS, from premises about the law alone. -/
theorem candidate_memLp_and_mean_zero
    (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    MemLp (candidateRaw P mu1 mu0 pi1 pi0 I1 I0 Y) 2 P
      ∧ ∫ ω, candidateRaw P mu1 mu0 pi1 pi0 I1 I0 Y ω ∂P = 0 := by
  have hh := hRepr_memLp h
  have hint : Integrable (hRepr mu1 mu0 pi1 pi0 I1 I0 Y) P :=
    hh.integrable (by norm_num)
  constructor
  · show MemLp (fun ω => hRepr mu1 mu0 pi1 pi0 I1 I0 Y ω - psi P mu1 mu0) 2 P
    exact hh.sub (memLp_const _)
  · show ∫ ω, (hRepr mu1 mu0 pi1 pi0 I1 I0 Y ω - psi P mu1 mu0) ∂P = 0
    rw [integral_sub hint (integrable_const _), hRepr_integral h]
    simp

end Core

/-! ## §6 The branch convention is immaterial — under the uniqueness hypothesis

The hypothesis is `hUnique`, and it is about where `P` sits: `P(μ₁(X) = μ₀(X)) = 0`.
It says nothing about any candidate. -/

/-- Under uniqueness, the IR selectors and the engine's strict selectors agree
almost surely. -/
theorem sel_ae_eq_strict (hUnique : ∀ᵐ ω ∂P, mu1 ω ≠ mu0 ω) :
    sel₁ mu1 mu0 =ᵐ[P] selStrict₁ mu1 mu0
      ∧ sel₀ mu1 mu0 =ᵐ[P] selStrict₀ mu1 mu0 := by
  constructor
  · filter_upwards [hUnique] with ω hω
    exact step_eq_strictStep_of_ne (sub_ne_zero.mpr hω)
  · filter_upwards [hUnique] with ω hω
    have hne : mu1 ω - mu0 ω ≠ 0 := sub_ne_zero.mpr hω
    have h := one_sub_step_eq_strictStep_neg hne
    simp only [sel₀, selStrict₀]
    rw [h, neg_sub]

/-- Under uniqueness, the two renderings of the representer agree a.e. -/
theorem hRepr_ae_eq_strict (hUnique : ∀ᵐ ω ∂P, mu1 ω ≠ mu0 ω) :
    hRepr mu1 mu0 pi1 pi0 I1 I0 Y =ᵐ[P] hReprStrict mu1 mu0 pi1 pi0 I1 I0 Y := by
  obtain ⟨h1, h0⟩ := sel_ae_eq_strict (P := P) hUnique
  filter_upwards [h1, h0] with ω e1 e0
  simp only [hRepr, hReprStrict, residualTerm, e1, e0]

/-- Under uniqueness, the two renderings of the candidate agree a.e. -/
theorem candidateRaw_ae_eq_strict (hUnique : ∀ᵐ ω ∂P, mu1 ω ≠ mu0 ω) :
    candidateRaw P mu1 mu0 pi1 pi0 I1 I0 Y
      =ᵐ[P] candidateRawStrict P mu1 mu0 pi1 pi0 I1 I0 Y := by
  filter_upwards [hRepr_ae_eq_strict (P := P) (pi1 := pi1) (pi0 := pi0)
    (I1 := I1) (I0 := I0) (Y := Y) hUnique] with ω e
  simp only [candidateRaw, candidateRawStrict, e]

/-! ## §7 The certificate

Everything below is downstream of the compiled derivative. -/

section Certificate

variable [IsProbabilityMeasure P]

/-- AutoEIF's candidate as a StatLean `CandidateIF`. The two obligations are
discharged by `candidate_memLp_and_mean_zero`, i.e. proved, not assumed. -/
noncomputable def candidate
    (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) : CandidateIF P where
  raw := candidateRaw P mu1 mu0 pi1 pi0 I1 I0 Y
  memLp2 := (candidate_memLp_and_mean_zero h).1
  mean_zero := (candidate_memLp_and_mean_zero h).2

/-- The candidate in the engine's STRICT rendering, with its obligations
TRANSPORTED along the almost-everywhere equality of §6 rather than re-assumed.
This is the declaration that consumes `hUnique`. -/
noncomputable def candidateStrict
    (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε)
    (hUnique : ∀ᵐ ω ∂P, mu1 ω ≠ mu0 ω) : CandidateIF P where
  raw := candidateRawStrict P mu1 mu0 pi1 pi0 I1 I0 Y
  memLp2 := MemLp.ae_eq (candidateRaw_ae_eq_strict hUnique)
    (candidate_memLp_and_mean_zero h).1
  mean_zero := by
    rw [← integral_congr_ae (candidateRaw_ae_eq_strict (P := P) (pi1 := pi1)
      (pi0 := pi0) (I1 := I1) (I0 := I0) (Y := Y) hUnique)]
    exact (candidate_memLp_and_mean_zero h).2

/-- **The pathwise derivative, as a continuous linear functional on the tangent
space**: `dψ(g) = ⟪hRepr, g⟫`. Built from the COMPILED representer, never from
the candidate — which is what keeps `dψ` from being defined in terms of the
object it is meant to certify. -/
noncomputable def derivCLM (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((hRepr_memLp h).toLp (hRepr mu1 mu0 pi1 pi0 I1 I0 Y))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- The candidate's `L²` class is `hRepr − (∫ hRepr)·1`. -/
theorem candidate_coe (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (hRepr_memLp h).toLp (hRepr mu1 mu0 pi1 pi0 I1 I0 Y)
        - (∫ ω, hRepr mu1 mu0 pi1 pi0 I1 I0 Y ω ∂P) • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := (hRepr_memLp h).coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub ((hRepr_memLp h).toLp (hRepr mu1 mu0 pi1 pi0 I1 I0 Y))
    ((∫ ω, hRepr mu1 mu0 pi1 pi0 I1 I0 Y ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, hRepr mu1 mu0 pi1 pi0 I1 I0 Y ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3]
  simp only [candidate, candidateRaw]
  rw [hRepr_integral h]
  ring

/-- **The influence-function clause.** The candidate represents `dψ` on the full
tangent space `T = L²₀(P)`.

Scope: `dψ` is the functional built from the COMPILED representer. This is the
representation statement of `docs/trust-model.md`, relative to that
representer. -/
theorem eif_clause (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hg : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
    have hmem := (g : ↥(L2ZeroMean P)).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hcoe := candidate_coe h
  show inner ℝ ((candidate h).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate h).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate h).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe, inner_sub_left, real_inner_smul_left]
  simp only [derivCLM, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  rw [show (inner ℝ (oneL2 P) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
        = integralL2 P (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hg]
  ring

/-- **Headline (IR rendering).** AutoEIF's selected-maximum candidate, rendered
with the IR's `Step`, is the efficient influence function of
`dψ = ⟪hRepr, ·⟫` on the full nonparametric tangent space.

SCOPE. The compiled derivative `hRepr` (the symbolic map `Ψ ↦ hRepr`,
`docs/trust-model.md`) is the starting point; what the kernel checks here is that the candidate lies in `L²₀(P)` and represents
that compiled derivative on the declared tangent space. -/
theorem selected_maximum_isEIF
    (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

/-- The two renderings are the same element of `L²₀(P)`. -/
theorem candidateStrict_toL2_eq
    (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε)
    (hUnique : ∀ᵐ ω ∂P, mu1 ω ≠ mu0 ω) :
    (candidateStrict h hUnique).toL2ZeroMean = (candidate h).toL2ZeroMean :=
  CandidateIF.toL2ZeroMean_eq_of_aeEq
    (candidateRaw_ae_eq_strict (P := P) (pi1 := pi1) (pi0 := pi0)
      (I1 := I1) (I0 := I0) (Y := Y) hUnique).symm

/-- **Headline (the engine's STRICT rendering), with the uniqueness hypothesis
carried explicitly.**

`hUnique : ∀ᵐ ω ∂P, mu1 ω ≠ mu0 ω` is `P(μ₁(X) = μ₀(X)) = 0`, hypothesis
`unique_argmax_almost_surely` of the route. It constrains where `P`
sits and mentions no candidate, no influence function and no efficiency.

It is NOT inherited silently: `step_pair_at_tie` and `strictStep_pair_at_tie`
above show the two renderings genuinely differ on the tie set (`2` against `0`),
so without it this theorem is false as stated for a law that ties with positive
probability. It is SUFFICIENT, not necessary: some laws with ties satisfy the
conclusion anyway. -/
theorem selected_maximum_isEIF_strict_convention
    (h : SelectedMaximumLaw P m mu1 mu0 pi1 pi0 I1 I0 Y ε)
    (hUnique : ∀ᵐ ω ∂P, mu1 ω ≠ mu0 ω) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidateStrict h hUnique).toL2ZeroMean := by
  rw [candidateStrict_toL2_eq h hUnique]
  exact eif_clause h

end Certificate

#print axioms max_eq_step
#print axioms step_pair_at_tie
#print axioms strictStep_pair_at_tie
#print axioms weight_abs_le
#print axioms memLp_max
#print axioms weighted_residual_memLp_and_mean_zero
#print axioms hRepr_memLp
#print axioms hRepr_integral
#print axioms candidate_memLp_and_mean_zero
#print axioms candidateRaw_ae_eq_strict
#print axioms candidate_coe
#print axioms eif_clause
#print axioms selected_maximum_isEIF
#print axioms candidateStrict_toL2_eq
#print axioms selected_maximum_isEIF_strict_convention

end AutoEIF.SelectedMaximum
