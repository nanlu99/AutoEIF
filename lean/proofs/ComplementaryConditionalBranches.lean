import AutoEIF.ConditionalWeightedSupport

/-!
# Delta-tilted selection mixtures, and complementary conditional branches

## What is proved, and under which hypothesis

The file contains ONE algebraic content, stated once as a general lemma and
then specialised twice. For a finite measure `Q`, a sub-sigma-algebra
`m ≤ m₀`, a selection `I`, an outcome `g` and a tilt `δ`, the general lemma
`selected_mixture_eq_weighted_condExp` rewrites the two-term mixture

  (Q[I*g|m]/Q[I|m]) * (δ*Q[I|m]/D) + (Q[(1-I)*g|m]/(1-Q[I|m])) * ((1-Q[I|m])/D)

with `D = δ*Q[I|m] + (1 - Q[I|m])`, as the single ratio

  Q[(δ*I + (1-I))*g | m] / Q[δ*I + (1-I) | m]

`Q`-almost everywhere. Its selection hypothesis is `0 ≤ I ≤ 1` almost
everywhere and NOTHING MORE. That hypothesis is exactly what the proof needs:
the cancellation step needs a nonnegative conditional weight for `I` and for
`1 - I`, and a `[0,1]`-valued selection is precisely the case where both are
nonnegative. The general lemma therefore carries NO branch reading, and its
name does not claim one. A `[0,1]`-valued selection is a generic mathematical
object, not a two-arm treatment indicator; a fractional selection satisfies
every hypothesis of the general lemma and is exercised by
`tests/test_joined_complementary_conditional_branches.py`.

`complementary_branch_eq_weighted_condExp` is the corollary under the strictly
stronger hypothesis `∀ᵐ x, I x = 0 ∨ I x = 1`. Only there do the two terms read
as the two complementary branches of one event, and only there is the tilted
weight two-valued (`branch_weight_two_point`), which is false for a strictly
fractional selection unless `δ = 1`. `event_branch_eq_weighted_condExp` goes
one step further and binds the selection to the indicator of an actual
measurable event, which is the literal complementary-branch situation.

Remark on what binarity adds: the weight bounds `min 1 δ ≤ w ≤ max 1 δ`
hold for EVERY `[0,1]`-valued selection, by convexity, since `w` is the convex
combination `δ*I + 1*(1-I)` of `δ` and `1`. They are therefore not evidence
that a binary hypothesis is in force anywhere. `weight_pos` records the only
part of that which this file needs and uses `0 < δ`.

## An implied premise of the two arm hypotheses

The two arm-integrability hypotheses are NOT independent of the outcome: since
`I*g + (1-I)*g = g` pointwise, assuming both forces `g` itself to be
integrable. `integrable_of_arms` states that implication so the premise is
explicit, and so that a reader cannot take the pair as a
weaker assumption than global integrability of the outcome. The individual arm
means `Q[I*g|m]/Q[I|m]` still need no separate integrability, and no overlap,
positive conditional weight or bounded outcome is assumed anywhere.

## Total division, and why the identity is not vacuous

Divisions use Lean's total real division (`a / 0 = 0`). The identity is not an
artefact of that convention: on the cell where the conditional selection mass
vanishes the first term must vanish, which requires the selected numerator to
vanish there too, and that is supplied by the imported support lemma
`ConditionalWeightedSupport.condExp_mul_eq_condExp_mul_div`. The same holds at
the opposite endpoint for the complement. The identity is thus informative at
both endpoints and is not a disguised overlap assumption.

## Scope

Every statement is about ONE argument measure `Q`. Nothing here is a
derivative, a path, a score, a representer, a common null set for a family of
laws, an influence function, a candidate certificate, an efficiency claim, or a
binding of any external specification. `integral_*` adds only the outer
aggregation of the same a.e. identity against the SAME measure; it is not a
pullback to a covariate marginal, and identifying the ratio-form arms with some
specification's conditional arm means for an arbitrary version of the
conditional expectation remains an unproved separate obligation. `0 < δ` is
carried to record the intended domain; the mixture algebra does not use it.
-/

open MeasureTheory

namespace AutoEIF.ComplementaryConditionalBranches

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-! ### A pure real-arithmetic primitive

The load-bearing algebra is isolated here, with no measure, conditional
expectation or selection in sight, so that it can be audited on its own. -/

/-- Pure real arithmetic. Given the two cancellation identities that the
support lemma supplies, a tilted mixture of two ratios collapses to one ratio.
Division is Lean's total division and no denominator is assumed nonzero: the
two hypotheses carry all the information that is needed, which is why the
degenerate cells are covered. -/
theorem mixture_eq_weighted_ratio (δ p n₁ n₀ u₁ u₀ : ℝ)
    (h₁ : n₁ = p * u₁) (h₀ : n₀ = (1 - p) * u₀) :
    u₁ * (δ * p / (δ * p + (1 - p))) +
        u₀ * ((1 - p) / (δ * p + (1 - p))) =
      (δ * n₁ + n₀) / (δ * p + (1 - p)) := by
  subst h₁
  subst h₀
  ring

/-! ### The hidden premise of the two arm hypotheses -/

/-- The two arm-integrability hypotheses together imply a globally integrable
outcome. This is the direction that actually holds; the converse does not, and
is not used. -/
theorem integrable_of_arms {Q : Measure[m₀] Ω} {I g : Ω → ℝ}
    (hIg : Integrable (fun x => I x * g x) Q)
    (hJg : Integrable (fun x => (1 - I x) * g x) Q) :
    Integrable g Q := by
  have hsum : Integrable (fun x => I x * g x + (1 - I x) * g x) Q :=
    hIg.add hJg
  have he : (fun x => I x * g x + (1 - I x) * g x) = g := by
    funext x
    ring
  rw [he] at hsum
  exact hsum

/-! ### The general identity, for a `[0,1]`-valued selection -/

/-- **General tilted-mixture identity. NOT a branch statement.** `I` is any
integrable selection with values in `[0,1]` almost everywhere; a fractional
selection is admissible and the conclusion still holds. See the file header for
why the name avoids the word branch. -/
theorem selected_mixture_eq_weighted_condExp
    {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g : Ω → ℝ) (δ : ℝ) (_hδ : 0 < δ)
    (hI : Integrable I Q)
    (hIbounds : ∀ᵐ x ∂Q, 0 ≤ I x ∧ I x ≤ 1)
    (hIg : Integrable (fun x => I x * g x) Q)
    (hJg : Integrable (fun x => (1 - I x) * g x) Q) :
    ∀ᵐ x ∂Q,
      ((Q[fun y => I y * g y | m]) x / (Q[I | m]) x) *
          (δ * (Q[I | m]) x / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) +
        ((Q[fun y => (1 - I y) * g y | m]) x / (1 - (Q[I | m]) x)) *
          ((1 - (Q[I | m]) x) / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) =
      (Q[fun y => (δ * I y + (1 - I y)) * g y | m]) x /
        (Q[fun y => δ * I y + (1 - I y) | m]) x := by
  have hInonneg : ∀ᵐ x ∂Q, 0 ≤ I x := by
    filter_upwards [hIbounds] with x hx
    exact hx.1
  have hJ : Integrable (fun x => 1 - I x) Q :=
    (integrable_const (1 : ℝ)).sub hI
  have hJnonneg : ∀ᵐ x ∂Q, 0 ≤ 1 - I x := by
    filter_upwards [hIbounds] with x hx
    exact sub_nonneg.mpr hx.2
  -- Complement rule, in the compiled `CondExpPath` shape: state each step with
  -- its expected type, then combine the already typed steps pointwise.
  have hsub : Q[fun x => 1 - I x | m] =ᵐ[Q]
      Q[fun _ => (1 : ℝ) | m] - Q[I | m] :=
    condExp_sub (integrable_const (1 : ℝ)) hI m
  have hconst : Q[fun _ => (1 : ℝ) | m] = fun _ => (1 : ℝ) :=
    condExp_const (μ := Q) hm 1
  have hcomp : ∀ᵐ x ∂Q,
      (Q[fun y => 1 - I y | m]) x = 1 - (Q[I | m]) x := by
    filter_upwards [hsub] with x hx
    rw [hx]
    simp [Pi.sub_apply, hconst]
  -- Linearity for the tilted weight.
  have hadd : Q[fun x => δ * I x + (1 - I x) | m] =ᵐ[Q]
      Q[fun x => δ * I x | m] + Q[fun x => 1 - I x | m] :=
    condExp_add (hI.const_mul δ) hJ m
  have hsmul : Q[fun x => δ * I x | m] =ᵐ[Q]
      fun x => δ * (Q[I | m]) x := by
    have h := condExp_smul (𝕜 := ℝ) (μ := Q) δ I m
    first
      | simpa [smul_eq_mul] using h
      | (change Q[fun x => δ * I x | m] =ᵐ[Q]
            (fun x => δ * (Q[I | m]) x) at h
         exact h)
  have hweight : ∀ᵐ x ∂Q,
      (Q[fun y => δ * I y + (1 - I y) | m]) x =
        δ * (Q[I | m]) x + (1 - (Q[I | m]) x) := by
    filter_upwards [hadd, hsmul, hcomp] with x h1 h2 h3
    first
      | rw [h1, Pi.add_apply, h2, h3]
      | (rw [h1]
         simp [Pi.add_apply, h2, h3])
  -- Linearity for the tilted outcome.
  have hsplit : (fun x => (δ * I x + (1 - I x)) * g x) =
      fun x => δ * (I x * g x) + (1 - I x) * g x := by
    funext x
    ring
  have haddg : Q[fun x => δ * (I x * g x) + (1 - I x) * g x | m] =ᵐ[Q]
      Q[fun x => δ * (I x * g x) | m] +
        Q[fun x => (1 - I x) * g x | m] :=
    condExp_add (hIg.const_mul δ) hJg m
  have hsmulg : Q[fun x => δ * (I x * g x) | m] =ᵐ[Q]
      fun x => δ * (Q[fun y => I y * g y | m]) x := by
    have h := condExp_smul (𝕜 := ℝ) (μ := Q) δ (fun y => I y * g y) m
    first
      | simpa [smul_eq_mul] using h
      | (change Q[fun x => δ * (I x * g x) | m] =ᵐ[Q]
            (fun x => δ * (Q[fun y => I y * g y | m]) x) at h
         exact h)
  have houtcome : ∀ᵐ x ∂Q,
      (Q[fun y => (δ * I y + (1 - I y)) * g y | m]) x =
        δ * (Q[fun y => I y * g y | m]) x +
          (Q[fun y => (1 - I y) * g y | m]) x := by
    rw [hsplit]
    filter_upwards [haddg, hsmulg] with x h1 h2
    first
      | rw [h1, Pi.add_apply, h2]
      | (rw [h1]
         simp [Pi.add_apply, h2])
  -- The two endpoint-safe cancellations, with their expected types written out
  -- rather than left to whatever the elaborator happens to reduce.
  have hcancel₁ : Q[fun y => I y * g y | m] =ᵐ[Q]
      fun x => (Q[I | m]) x *
        ((Q[fun y => I y * g y | m]) x / (Q[I | m]) x) :=
    ConditionalWeightedSupport.condExp_mul_eq_condExp_mul_div
      hm Q I g hI hInonneg hIg
  have hcancel₀ : Q[fun y => (1 - I y) * g y | m] =ᵐ[Q]
      fun x => (Q[fun y => 1 - I y | m]) x *
        ((Q[fun y => (1 - I y) * g y | m]) x /
          (Q[fun y => 1 - I y | m]) x) :=
    ConditionalWeightedSupport.condExp_mul_eq_condExp_mul_div
      hm Q (fun y => 1 - I y) g hJ hJnonneg hJg
  filter_upwards [hcomp, hweight, houtcome, hcancel₁, hcancel₀]
    with x hc hw hn h₁ h₀
  rw [hc] at h₀
  rw [hn, hw]
  exact mixture_eq_weighted_ratio δ ((Q[I | m]) x)
    ((Q[fun y => I y * g y | m]) x)
    ((Q[fun y => (1 - I y) * g y | m]) x)
    ((Q[fun y => I y * g y | m]) x / (Q[I | m]) x)
    ((Q[fun y => (1 - I y) * g y | m]) x / (1 - (Q[I | m]) x))
    h₁ h₀

/-! ### What an almost-sure binary selection adds -/

/-- An almost-surely binary selection satisfies the `[0,1]` hypothesis of the
general lemma. The converse fails, which is the whole point. -/
theorem bounds_of_binary {Q : Measure[m₀] Ω} {I : Ω → ℝ}
    (hIbinary : ∀ᵐ x ∂Q, I x = 0 ∨ I x = 1) :
    ∀ᵐ x ∂Q, 0 ≤ I x ∧ I x ≤ 1 := by
  filter_upwards [hIbinary] with x hx
  rcases hx with h | h
  · rw [h]
    norm_num
  · rw [h]
    norm_num

/-- The tilted weight is TWO-VALUED exactly because the selection is binary.
This is the machine-checkable content that a `[0,1]`-valued selection does not
have: for `I x = 1/2` and `δ ≠ 1` the weight is neither `δ` nor `1`. -/
theorem branch_weight_two_point {Q : Measure[m₀] Ω} {I : Ω → ℝ} (δ : ℝ)
    (hIbinary : ∀ᵐ x ∂Q, I x = 0 ∨ I x = 1) :
    ∀ᵐ x ∂Q, δ * I x + (1 - I x) = δ ∨ δ * I x + (1 - I x) = 1 := by
  filter_upwards [hIbinary] with x hx
  rcases hx with h | h
  · right
    rw [h]
    ring
  · left
    rw [h]
    ring

/-- Positivity of the tilted weight, from `0 < δ` and the `[0,1]` bounds alone.
No binary hypothesis and no overlap is used; this is the part of the contract's
weight bounds that this file needs. -/
theorem weight_pos {Q : Measure[m₀] Ω} {I : Ω → ℝ} {δ : ℝ} (hδ : 0 < δ)
    (hIbounds : ∀ᵐ x ∂Q, 0 ≤ I x ∧ I x ≤ 1) :
    ∀ᵐ x ∂Q, 0 < δ * I x + (1 - I x) := by
  filter_upwards [hIbounds] with x hx
  nlinarith [hx.1, hx.2, hδ, mul_nonneg hδ.le hx.1,
    mul_nonneg (sub_nonneg.mpr hx.2) hδ.le]

/-- The indicator of any set is binary. Used to bind the branch reading to an
actual event. -/
theorem indicator_binary (Q : Measure[m₀] Ω) (E : Set Ω) :
    ∀ᵐ x ∂Q, E.indicator (fun _ => (1 : ℝ)) x = 0 ∨
      E.indicator (fun _ => (1 : ℝ)) x = 1 := by
  refine Filter.Eventually.of_forall fun x => ?_
  by_cases hx : x ∈ E
  · right
    simp [Set.indicator_of_mem hx]
  · left
    simp [Set.indicator_of_notMem hx]

/-- **Complementary-branch identity under a binary selection.** Same conclusion as the general
lemma, under the strictly stronger almost-sure binary hypothesis. Only here do
the two terms read as the two complementary branches of one event. -/
theorem complementary_branch_eq_weighted_condExp
    {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hI : Integrable I Q)
    (hIbinary : ∀ᵐ x ∂Q, I x = 0 ∨ I x = 1)
    (hIg : Integrable (fun x => I x * g x) Q)
    (hJg : Integrable (fun x => (1 - I x) * g x) Q) :
    ∀ᵐ x ∂Q,
      ((Q[fun y => I y * g y | m]) x / (Q[I | m]) x) *
          (δ * (Q[I | m]) x / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) +
        ((Q[fun y => (1 - I y) * g y | m]) x / (1 - (Q[I | m]) x)) *
          ((1 - (Q[I | m]) x) / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) =
      (Q[fun y => (δ * I y + (1 - I y)) * g y | m]) x /
        (Q[fun y => δ * I y + (1 - I y) | m]) x :=
  selected_mixture_eq_weighted_condExp hm Q I g δ hδ hI
    (bounds_of_binary hIbinary) hIg hJg

/-- The branch reading bound to an actual measurable event: the selection IS
the indicator of `E`, so the two arms are `E` and its complement. Integrability
of the selection is then automatic under a finite measure. -/
theorem event_branch_eq_weighted_condExp
    {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (E : Set Ω) (hE : MeasurableSet[m₀] E)
    (I g : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hIE : I = E.indicator (fun _ => (1 : ℝ)))
    (hIg : Integrable (fun x => I x * g x) Q)
    (hJg : Integrable (fun x => (1 - I x) * g x) Q) :
    ∀ᵐ x ∂Q,
      ((Q[fun y => I y * g y | m]) x / (Q[I | m]) x) *
          (δ * (Q[I | m]) x / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) +
        ((Q[fun y => (1 - I y) * g y | m]) x / (1 - (Q[I | m]) x)) *
          ((1 - (Q[I | m]) x) / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) =
      (Q[fun y => (δ * I y + (1 - I y)) * g y | m]) x /
        (Q[fun y => δ * I y + (1 - I y) | m]) x := by
  refine complementary_branch_eq_weighted_condExp hm Q I g δ hδ ?_ ?_ hIg hJg
  · rw [hIE]
    exact (integrable_const (1 : ℝ)).indicator hE
  · rw [hIE]
    exact indicator_binary Q E

/-! ### The outer aggregation, under the same law

Only the outer integral of the SAME a.e. identity against the SAME measure.
This is not a covariate-marginal pullback and not a moving-law statement. -/

/-- Outer aggregation of the general identity. -/
theorem integral_selected_mixture_eq_integral_weighted_condExp
    {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hI : Integrable I Q)
    (hIbounds : ∀ᵐ x ∂Q, 0 ≤ I x ∧ I x ≤ 1)
    (hIg : Integrable (fun x => I x * g x) Q)
    (hJg : Integrable (fun x => (1 - I x) * g x) Q) :
    (∫ x, ((Q[fun y => I y * g y | m]) x / (Q[I | m]) x) *
            (δ * (Q[I | m]) x / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) +
          ((Q[fun y => (1 - I y) * g y | m]) x / (1 - (Q[I | m]) x)) *
            ((1 - (Q[I | m]) x) / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) ∂Q) =
      ∫ x, (Q[fun y => (δ * I y + (1 - I y)) * g y | m]) x /
        (Q[fun y => δ * I y + (1 - I y) | m]) x ∂Q :=
  integral_congr_ae
    (selected_mixture_eq_weighted_condExp hm Q I g δ hδ hI hIbounds hIg hJg)

/-- Outer aggregation of the binary-selection branch identity. -/
theorem integral_complementary_branch_eq_integral_weighted_condExp
    {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hI : Integrable I Q)
    (hIbinary : ∀ᵐ x ∂Q, I x = 0 ∨ I x = 1)
    (hIg : Integrable (fun x => I x * g x) Q)
    (hJg : Integrable (fun x => (1 - I x) * g x) Q) :
    (∫ x, ((Q[fun y => I y * g y | m]) x / (Q[I | m]) x) *
            (δ * (Q[I | m]) x / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) +
          ((Q[fun y => (1 - I y) * g y | m]) x / (1 - (Q[I | m]) x)) *
            ((1 - (Q[I | m]) x) / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) ∂Q) =
      ∫ x, (Q[fun y => (δ * I y + (1 - I y)) * g y | m]) x /
        (Q[fun y => δ * I y + (1 - I y) | m]) x ∂Q :=
  integral_congr_ae
    (complementary_branch_eq_weighted_condExp hm Q I g δ hδ hI hIbinary hIg hJg)

end AutoEIF.ComplementaryConditionalBranches
