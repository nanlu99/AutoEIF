import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.PiSystem
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Function.FactorsThrough
import Mathlib.MeasureTheory.Measure.Decomposition.RadonNikodym
import Mathlib.Probability.Kernel.Composition.MeasureComp
import Mathlib.Probability.Kernel.Composition.IntegralCompProd
import Mathlib.Probability.Kernel.Composition.Prod
import Mathlib.Probability.Kernel.WithDensity
import Mathlib.Probability.Kernel.MeasurableIntegral

/-!
# Kallus–Uehara (OR 2022) Theorem 3: the EIF of the normalised discounted policy value in `M_3`
and `M_{3,b}` from i.i.d. transitions (the discounted fixed-point route)

THE NON-VACUITY WITNESS of `DiscountedOPE.lean`: a finite law satisfying every field of
`DiscountedOPELaw`, on which the prepared wrong variants are not the EIF. Its library part is
`DiscountedOPE.lean`'s, repeated so the file compiles on its own, in the certificate language.

Source: N. Kallus and M. Uehara, *Efficiently breaking the curse of horizon in off-policy
evaluation with double reinforcement learning*, Operations Research 70(6), 2022
(arXiv:1909.05850v6): target and occupancy (p. 5), data (p. 5), nuisances `q, v, η, w` (p. 6),
Definition 3 (`M_3`, `M_{3,b}`, p. 16), Theorem 3 (p. 16) and its proof (pp. 53–57), Lemma 1
Eq. (11) (p. 32; the p. 23 display is a typo, see `Witness.p23_display_fails`).

## Hypotheses (`DiscountedOPELaw`): Kallus and Uehara's clauses + the overlap bounds (a)
`γ ∈ [0, 1)`; rewards in `[0, R_max]` a.s.; the known initial law `ν0` and the known evaluation
policy `π_e` as densities; the factorised law `p(s) π_b(a | s) p(r | s, a) p(s' | s, a)` with
`s' ⟂ r | (s, a)` (Definition 3 / p. 53), conditional laws with densities w.r.t. base measures,
the base measure of `s` absolutely continuous w.r.t. the law of `s`, positivity
`p(s) p(a | s) > 0`; overlap `w ≤ C_w` (as the measure inequality `p^{(∞)}_{π_e,γ} ≤ C_w p^{(0)}_{π_b}`)
and `η ≤ C_η` (as `pe ≤ C_η pb`). Nothing else: no regularity class is assumed on the reference
measures (s-finiteness of the action reference measure and of the data state law is DERIVED
from the law, `refA_sfinite`, `muS_sfinite`); `P` is a probability measure.
No field mentions an influence function, a candidate, efficiency or a tangent space.

## Derived, never assumed
`q` (Neumann series), the Bellman equation, uniqueness of the bounded fixed point,
`0 ≤ q, v ≤ R_max/(1 − γ)`; the occupancy `p^{(∞)}_{π_e,γ}` as a measure, a probability measure,
its flow equation, `≪` the data state law, `w ≤ C` a.e.; `d_e(s, a)/f_{SA}(s, a) = w(s) η(s, a)`;
`ρ = (1 − γ) E_{ν0}[v] = E[w η r]`, Kallus and Uehara's limit definition of `ρ`; Lemma 1's adjoint
identity; `E[r | s, a] = r̄`, `E[v(s') | s, a] = P v`, Definition 3's CI in conditional-expectation
form (`markov_clause`); `φ ∈ L²₀`; `φ_R ∈ T₄`, `φ_S ∈ T₃`; pairwise orthogonality of the blocks.

## Scope (docs/trust-model.md)
`hRepr` is the compiled derivative's representer, `(d_e/f_{SA})(s, a) · [r − r̄ + γ (v(s') − P v)]`;
`hRepr_ae_eq` proves it equals Theorem 3's printed `w(s) η(s, a)(r + γ v(s') − q(s, a))` a.s.
Nothing here re-proves the Gâteaux step.

## Files
`lean/proofs/DiscountedOPE.lean` (the library, the attainability of `T(M_3)` and `T(M_{3,b})`
by bounded tilts, and the headlines `f04_isEIF_qmd`, `f04_isEIF_M3b_qmd`);
`lean/proofs/DiscountedOPEWitness.lean` (the library and a finite law satisfying every field,
`φ ≠ 0`, the wrong variants `M1`, `M2`, `M3`, `M5`, `M6`, `M9` (each defined there) provably not
the EIF, the p. 23 display refuted).
-/

open MeasureTheory ProbabilityTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal NNReal InnerProductSpace

namespace AutoEIF.DiscountedOPE


/-! ## §M Inlined, verbatim: the conditional-expectation tools, the Markov clause and the block
submodules of the `AutoEIF.MarkovTangent` section of `lean/proofs/MDP2Value.lean` (§1–§3). -/

/-! ## §1 Conditional-expectation tools -/

section CondExpTools

-- Every sub-σ-algebra is declared BEFORE the ambient `m₀`, so `m₀` is the last local
-- `MeasurableSpace` and instance search never picks a sub-σ-algebra.
variable {Ω : Type*} {m G H V G₁ H₁ V₁ H₂ V₂ K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- The real indicator `1_s`. -/
noncomputable def ind (s : Set Ω) : Ω → ℝ := s.indicator fun _ => (1 : ℝ)

theorem ind_abs_le (s : Set Ω) (ω : Ω) : |ind s ω| ≤ 1 := by
  unfold ind
  by_cases h : ω ∈ s <;> simp [h]

theorem ind_sm {s : Set Ω} (hs : MeasurableSet[m] s) : StronglyMeasurable[m] (ind s) :=
  stronglyMeasurable_const.indicator hs

theorem ind_integrable [IsFiniteMeasure P] {s : Set Ω} (hs : MeasurableSet[m₀] s) :
    Integrable (ind s) P :=
  (integrable_const (1 : ℝ)).indicator hs

theorem ind_ae_bdd (s : Set Ω) : ∀ᵐ ω ∂P, |ind s ω| ≤ 1 :=
  Filter.Eventually.of_forall (ind_abs_le s)

theorem condExp_ind_abs_le (s : Set Ω) : ∀ᵐ ω ∂P, |(P[ind s | m]) ω| ≤ 1 := by
  have h := ae_bdd_condExp_of_ae_bdd (m := m) (μ := P) (R := (1 : ℝ≥0)) (f := ind s)
    (Filter.Eventually.of_forall fun ω => by simpa using ind_abs_le s ω)
  simpa using h

/-- A bounded factor times an `L²` factor is `L²`. -/
theorem memLp2_mul_of_bounded {W U : Ω → ℝ} {c : ℝ}
    (hWm : AEStronglyMeasurable W P) (hb : ∀ᵐ ω ∂P, |W ω| ≤ c)
    (hU : MemLp U 2 P) : MemLp (fun ω => W ω * U ω) 2 P := by
  refine MemLp.mono (hU.const_mul c) (hWm.mul hU.aestronglyMeasurable) ?_
  filter_upwards [hb] with ω hω
  have h1 : ‖W ω * U ω‖ = |W ω| * |U ω| := by simp [Real.norm_eq_abs]
  have h2 : ‖c * U ω‖ = |c| * |U ω| := by simp [Real.norm_eq_abs]
  rw [h1, h2]
  exact mul_le_mul_of_nonneg_right (le_trans hω (le_abs_self c)) (abs_nonneg _)

/-- A bounded measurable function is `L²` (on a finite measure space). -/
theorem memLp2_of_bounded [IsFiniteMeasure P] {W : Ω → ℝ} {c : ℝ}
    (hWm : AEStronglyMeasurable W P) (hb : ∀ᵐ ω ∂P, |W ω| ≤ c) : MemLp W 2 P :=
  MemLp.of_bound hWm c (hb.mono fun ω h => by rwa [Real.norm_eq_abs])

/-- **Conditioning inside an integral, `m`-measurable integrable factor.**
`∫ X·Y = ∫ X·E[Y | m]` for `X` `m`-measurable and integrable, `Y` bounded. -/
theorem integral_mul_condExp_right [IsFiniteMeasure P] (hm : m ≤ m₀)
    {X Y : Ω → ℝ} {c : ℝ} (hX : StronglyMeasurable[m] X) (hXi : Integrable X P)
    (hYm : AEStronglyMeasurable Y P) (hYb : ∀ᵐ ω ∂P, |Y ω| ≤ c) :
    ∫ ω, X ω * Y ω ∂P = ∫ ω, X ω * (P[Y | m]) ω ∂P := by
  have hYb' : ∀ᵐ ω ∂P, ‖Y ω‖ ≤ c := hYb.mono fun ω h => by rwa [Real.norm_eq_abs]
  have hYi : Integrable Y P := Integrable.of_bound hYm c hYb'
  have hXY : Integrable (X * Y) P := hXi.mul_bdd hYm hYb'
  have h1 : ∫ ω, (P[X * Y | m]) ω ∂P = ∫ ω, (X * Y) ω ∂P := integral_condExp hm
  have h2 : P[X * Y | m] =ᵐ[P] X * P[Y | m] :=
    condExp_mul_of_stronglyMeasurable_left hX hXY hYi
  calc ∫ ω, X ω * Y ω ∂P = ∫ ω, (X * Y) ω ∂P := rfl
    _ = ∫ ω, (P[X * Y | m]) ω ∂P := h1.symm
    _ = ∫ ω, (X * P[Y | m]) ω ∂P := integral_congr_ae h2
    _ = ∫ ω, X ω * (P[Y | m]) ω ∂P := rfl

/-- **Conditioning inside an integral, bounded `m`-measurable factor.**
`∫ Z·f = ∫ Z·E[f | m]` for `Z` `m`-measurable and bounded, `f` integrable. -/
theorem integral_bdd_mul_condExp [IsFiniteMeasure P] (hm : m ≤ m₀)
    {Z f : Ω → ℝ} {c : ℝ} (hZ : StronglyMeasurable[m] Z) (hZb : ∀ᵐ ω ∂P, |Z ω| ≤ c)
    (hf : Integrable f P) :
    ∫ ω, Z ω * f ω ∂P = ∫ ω, Z ω * (P[f | m]) ω ∂P := by
  have hZb' : ∀ᵐ ω ∂P, ‖Z ω‖ ≤ c := hZb.mono fun ω h => by rwa [Real.norm_eq_abs]
  have h1 : ∫ ω, (P[Z * f | m]) ω ∂P = ∫ ω, (Z * f) ω ∂P := integral_condExp hm
  have h2 : P[Z * f | m] =ᵐ[P] Z * P[f | m] :=
    condExp_stronglyMeasurable_mul_of_bound hm hZ hf c hZb'
  calc ∫ ω, Z ω * f ω ∂P = ∫ ω, (Z * f) ω ∂P := rfl
    _ = ∫ ω, (P[Z * f | m]) ω ∂P := h1.symm
    _ = ∫ ω, (Z * P[f | m]) ω ∂P := integral_congr_ae h2
    _ = ∫ ω, Z ω * (P[f | m]) ω ∂P := rfl

/-- **Orthogonality by conditioning.** If `X` is `m`-measurable and `Y` is centred given
`m`, then `∫ X·Y = 0` (both in `L²`). -/
theorem integral_mul_eq_zero_of_condExp [IsFiniteMeasure P] (hm : m ≤ m₀)
    {X Y : Ω → ℝ} (hX : StronglyMeasurable[m] X) (hX2 : MemLp X 2 P) (hY2 : MemLp Y 2 P)
    (hYc : P[Y | m] =ᵐ[P] 0) : ∫ ω, X ω * Y ω ∂P = 0 := by
  have hXY : Integrable (X * Y) P := hX2.integrable_mul hY2
  have hYi : Integrable Y P := hY2.integrable (by norm_num)
  have h1 : ∫ ω, (P[X * Y | m]) ω ∂P = ∫ ω, (X * Y) ω ∂P := integral_condExp hm
  have h2 : P[X * Y | m] =ᵐ[P] X * P[Y | m] :=
    condExp_mul_of_stronglyMeasurable_left hX hXY hYi
  have h3 : X * P[Y | m] =ᵐ[P] (0 : Ω → ℝ) := by
    filter_upwards [hYc] with ω hω
    simp [hω]
  calc ∫ ω, X ω * Y ω ∂P = ∫ ω, (X * Y) ω ∂P := rfl
    _ = ∫ ω, (P[X * Y | m]) ω ∂P := h1.symm
    _ = ∫ ω, (0 : Ω → ℝ) ω ∂P := integral_congr_ae (h2.trans h3)
    _ = 0 := by simp

/-- The same, with the factors in the other order. -/
theorem integral_mul_eq_zero_of_condExp' [IsFiniteMeasure P] (hm : m ≤ m₀)
    {X Y : Ω → ℝ} (hX : StronglyMeasurable[m] X) (hX2 : MemLp X 2 P) (hY2 : MemLp Y 2 P)
    (hYc : P[Y | m] =ᵐ[P] 0) : ∫ ω, Y ω * X ω ∂P = 0 := by
  have h := integral_mul_eq_zero_of_condExp hm hX hX2 hY2 hYc
  simpa [mul_comm] using h

theorem indicator_inter_eq (a b : Set Ω) (g : Ω → ℝ) :
    (a ∩ b).indicator g = fun x => ind a x * (ind b x * g x) := by
  funext x
  by_cases ha : x ∈ a <;> by_cases hb : x ∈ b <;> simp [ind, ha, hb]

theorem setIntegral_eq_integral_mul_ind {c : Set Ω} (hc : MeasurableSet[m₀] c) (g : Ω → ℝ) :
    ∫ x in c, g x ∂P = ∫ x, g x * ind c x ∂P := by
  rw [← integral_indicator hc]
  congr 1
  funext x
  by_cases h : x ∈ c <;> simp [ind, h]

end CondExpTools

/-! ## §2 The Markov clause and its consequences

`MarkovClause P G H V` is the conditional-expectation form of the statement "the conditional law
of the variable generating `V`, given the history `H`, equals its conditional law given the
present `G`": for every event `B` of the variable, `P(B | H) = P(B | G)` almost surely. This is
how JMLR p. 3 phrases each restriction of M2 (`P(s_t | H_{a_{t-1}}) = P(s_t | s_{t-1}, a_{t-1})`,
`P(r_t | H_{a_t}) = P(r_t | s_t, a_t)`, `π_t(a_t | H_{s_t}) = π_t(a_t | s_t)`). No
`StandardBorelSpace` is needed. -/

section Markov

variable {Ω : Type*} {m G H V G₁ H₁ V₁ H₂ V₂ K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- **The Markov clause** (conditional-expectation form of a conditional independence):
`P(B | H) = P(B | G)` a.s. for every event `B` of `V`. -/
def MarkovClause (P : Measure[m₀] Ω) (G H V : MeasurableSpace Ω) : Prop :=
  ∀ s, MeasurableSet[V] s → P[ind s | H] =ᵐ[P] P[ind s | G]

/-- A clause whose history is its present is trivially true. -/
theorem markovClause_of_eq (h : H = G) : MarkovClause P G H V := by
  intro s _
  subst h
  exact Filter.EventuallyEq.rfl

/-- **`ci_drop`: the present screens off the past (dual form).** Under the Markov clause, a
conditional expectation of a HISTORY-measurable integrable variable given (present, new
variable) drops the new variable: `E[f | G ⊔ V] = E[f | G]`.

Proof: the two sides have equal integrals over every rectangle `a ∩ b` (`a ∈ G`, `b ∈ V`) by
conditioning on `H` and on `G` and using the clause; rectangles form a π-system generating
`G ⊔ V`, and the set functions are countably additive. -/
theorem condExp_sup_eq_of_markov [IsProbabilityMeasure P]
    (hGH : G ≤ H) (hH : H ≤ m₀) (hV : V ≤ m₀) (hcl : MarkovClause P G H V)
    {f : Ω → ℝ} (hf : StronglyMeasurable[H] f) (hfi : Integrable f P) :
    P[f | G ⊔ V] =ᵐ[P] P[f | G] := by
  have hG : G ≤ m₀ := hGH.trans hH
  have hGV : G ⊔ V ≤ m₀ := sup_le hG hV
  have hgm : StronglyMeasurable[G ⊔ V] (P[f | G]) := stronglyMeasurable_condExp.mono le_sup_left
  refine (ae_eq_condExp_of_forall_setIntegral_eq hGV hfi
    (fun s _ _ => integrable_condExp.integrableOn) (fun s hs _ => ?_)
    hgm.aestronglyMeasurable).symm
  let S : Set (Set Ω) := {r | ∃ a b, MeasurableSet[G] a ∧ MeasurableSet[V] b ∧ r = a ∩ b}
  have hpi : IsPiSystem S := by
    rintro _ ⟨a1, b1, ha1, hb1, rfl⟩ _ ⟨a2, b2, ha2, hb2, rfl⟩ _
    exact ⟨a1 ∩ a2, b1 ∩ b2, ha1.inter ha2, hb1.inter hb2,
      Set.inter_inter_inter_comm a1 b1 a2 b2⟩
  have hgen : G ⊔ V = MeasurableSpace.generateFrom S := by
    apply le_antisymm
    · refine sup_le (fun a ha => ?_) (fun b hb => ?_)
      · exact MeasurableSpace.measurableSet_generateFrom
          ⟨a, Set.univ, ha, MeasurableSet.univ, (Set.inter_univ a).symm⟩
      · exact MeasurableSpace.measurableSet_generateFrom
          ⟨Set.univ, b, MeasurableSet.univ, hb, (Set.univ_inter b).symm⟩
    · refine MeasurableSpace.generateFrom_le ?_
      rintro _ ⟨a, b, ha, hb, rfl⟩
      exact MeasurableSet.inter ((le_sup_left : G ≤ G ⊔ V) a ha)
        ((le_sup_right : V ≤ G ⊔ V) b hb)
  revert hs
  suffices key : ∀ t, MeasurableSet[G ⊔ V] t → ∫ x in t, (P[f | G]) x ∂P = ∫ x in t, f x ∂P by
    intro hs; exact key s hs
  intro s hs
  induction s, hs using MeasurableSpace.induction_on_inter hgen hpi with
  | empty => simp
  | basic t ht =>
    have ht' : ∃ a b, MeasurableSet[G] a ∧ MeasurableSet[V] b ∧ t = a ∩ b := ht
    obtain ⟨a, b, ha, hb, rfl⟩ := ht'
    have haH : MeasurableSet[H] a := hGH a ha
    have ha0 : MeasurableSet[m₀] a := hG a ha
    have hb0 : MeasurableSet[m₀] b := hV b hb
    have hab : MeasurableSet[m₀] (a ∩ b) := ha0.inter hb0
    rw [← integral_indicator hab, ← integral_indicator hab, indicator_inter_eq,
      indicator_inter_eq]
    have hIaG : StronglyMeasurable[G] (ind a) := ind_sm ha
    have hIaH : StronglyMeasurable[H] (ind a) := ind_sm haH
    have hIb : AEStronglyMeasurable (ind b) P := (ind_sm hb0).aestronglyMeasurable
    have hIa_ae : AEStronglyMeasurable (ind a) P := (ind_sm ha0).aestronglyMeasurable
    have hIab' : ∀ᵐ ω ∂P, ‖ind a ω‖ ≤ 1 :=
      Filter.Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact ind_abs_le a ω
    have hcE : Integrable (P[f | G]) P := integrable_condExp
    have hcEsm : StronglyMeasurable[G] (P[f | G]) := stronglyMeasurable_condExp
    have hcb : StronglyMeasurable[G] (P[ind b | G]) := stronglyMeasurable_condExp
    have hZb : ∀ᵐ ω ∂P, |ind a ω * (P[ind b | G]) ω| ≤ 1 := by
      filter_upwards [condExp_ind_abs_le (m := G) (P := P) b] with ω hω
      rw [abs_mul]
      calc |ind a ω| * |(P[ind b | G]) ω| ≤ 1 * 1 :=
            mul_le_mul (ind_abs_le a ω) hω (abs_nonneg _) zero_le_one
        _ = 1 := one_mul 1
    have e1 : ∫ x, ind a x * (ind b x * f x) ∂P = ∫ x, (ind a x * f x) * ind b x ∂P := by
      congr 1; funext x; ring
    have e2 : ∫ x, (ind a x * f x) * ind b x ∂P
        = ∫ x, (ind a x * f x) * (P[ind b | H]) x ∂P :=
      integral_mul_condExp_right hH (hIaH.mul hf) (hfi.bdd_mul hIa_ae hIab') hIb (ind_ae_bdd b)
    have e3 : ∫ x, (ind a x * f x) * (P[ind b | H]) x ∂P
        = ∫ x, (ind a x * f x) * (P[ind b | G]) x ∂P := by
      apply integral_congr_ae
      filter_upwards [hcl b hb] with x hx
      rw [hx]
    have e4 : ∫ x, (ind a x * f x) * (P[ind b | G]) x ∂P
        = ∫ x, (ind a x * (P[ind b | G]) x) * f x ∂P := by
      congr 1; funext x; ring
    have e5 : ∫ x, (ind a x * (P[ind b | G]) x) * f x ∂P
        = ∫ x, (ind a x * (P[ind b | G]) x) * (P[f | G]) x ∂P :=
      integral_bdd_mul_condExp hG (hIaG.mul hcb) hZb hfi
    have e6 : ∫ x, (ind a x * (P[ind b | G]) x) * (P[f | G]) x ∂P
        = ∫ x, (ind a x * (P[f | G]) x) * (P[ind b | G]) x ∂P := by
      congr 1; funext x; ring
    have e7 : ∫ x, (ind a x * (P[f | G]) x) * ind b x ∂P
        = ∫ x, (ind a x * (P[f | G]) x) * (P[ind b | G]) x ∂P :=
      integral_mul_condExp_right hG (hIaG.mul hcEsm) (hcE.bdd_mul hIa_ae hIab') hIb
        (ind_ae_bdd b)
    have e8 : ∫ x, ind a x * (ind b x * (P[f | G]) x) ∂P
        = ∫ x, (ind a x * (P[f | G]) x) * ind b x ∂P := by
      congr 1; funext x; ring
    linarith [e1, e2, e3, e4, e5, e6, e7, e8]
  | compl t htm ih =>
    rw [setIntegral_compl (hGV t htm) integrable_condExp, setIntegral_compl (hGV t htm) hfi, ih,
      integral_condExp hG]
  | iUnion g hdisj hgm ih =>
    rw [integral_iUnion (fun i => hGV _ (hgm i)) hdisj integrable_condExp.integrableOn,
      integral_iUnion (fun i => hGV _ (hgm i)) hdisj hfi.integrableOn]
    exact tsum_congr ih

/-- **`ci_fwd`: a function of (present, new variable) has the same conditional expectation
given the history as given the present.** Under the Markov clause, for every integrable
`(G ⊔ V)`-measurable `u`: `E[u | H] = E[u | G]`. (The clause extended from indicators of `V`
to all integrable functions of `(G, V)`.) -/
theorem condExp_eq_of_markov [IsProbabilityMeasure P]
    (hGH : G ≤ H) (hH : H ≤ m₀) (hV : V ≤ m₀) (hcl : MarkovClause P G H V)
    {u : Ω → ℝ} (hu : StronglyMeasurable[G ⊔ V] u) (hui : Integrable u P) :
    P[u | H] =ᵐ[P] P[u | G] := by
  have hG : G ≤ m₀ := hGH.trans hH
  have hGV : G ⊔ V ≤ m₀ := sup_le hG hV
  have hgm : StronglyMeasurable[H] (P[u | G]) := stronglyMeasurable_condExp.mono hGH
  refine (ae_eq_condExp_of_forall_setIntegral_eq hH hui
    (fun s _ _ => integrable_condExp.integrableOn) (fun c hc _ => ?_)
    hgm.aestronglyMeasurable).symm
  have hc0 : MeasurableSet[m₀] c := hH c hc
  have hIc : StronglyMeasurable[H] (ind c) := ind_sm hc
  have hIci : Integrable (ind c) P := ind_integrable hc0
  have hIc_ae : AEStronglyMeasurable (ind c) P := (ind_sm hc0).aestronglyMeasurable
  have hA : P[ind c | G ⊔ V] =ᵐ[P] P[ind c | G] :=
    condExp_sup_eq_of_markov hGH hH hV hcl hIc hIci
  have l1 : ∫ x in c, (P[u | G]) x ∂P = ∫ x, (P[u | G]) x * ind c x ∂P :=
    setIntegral_eq_integral_mul_ind hc0 _
  have l2 : ∫ x in c, u x ∂P = ∫ x, u x * ind c x ∂P := setIntegral_eq_integral_mul_ind hc0 _
  have e1 : ∫ x, u x * ind c x ∂P = ∫ x, u x * (P[ind c | G ⊔ V]) x ∂P :=
    integral_mul_condExp_right hGV hu hui hIc_ae (ind_ae_bdd c)
  have e2 : ∫ x, u x * (P[ind c | G ⊔ V]) x ∂P = ∫ x, u x * (P[ind c | G]) x ∂P := by
    apply integral_congr_ae
    filter_upwards [hA] with x hx
    rw [hx]
  have e3 : ∫ x, (P[ind c | G]) x * u x ∂P = ∫ x, (P[ind c | G]) x * (P[u | G]) x ∂P :=
    integral_bdd_mul_condExp hG stronglyMeasurable_condExp (condExp_ind_abs_le c) hui
  have e4 : ∫ x, (P[u | G]) x * ind c x ∂P = ∫ x, (P[u | G]) x * (P[ind c | G]) x ∂P :=
    integral_mul_condExp_right hG stronglyMeasurable_condExp integrable_condExp hIc_ae
      (ind_ae_bdd c)
  have c1 : ∫ x, u x * (P[ind c | G]) x ∂P = ∫ x, (P[ind c | G]) x * u x ∂P := by
    congr 1; funext x; ring
  have c2 : ∫ x, (P[ind c | G]) x * (P[u | G]) x ∂P
      = ∫ x, (P[u | G]) x * (P[ind c | G]) x ∂P := by
    congr 1; funext x; ring
  rw [l1, l2]
  linarith [e1, e2, e3, e4, c1, c2]

/-- **Two consecutive clauses compose.** If the variable of `V₁` is Markov given `G₁` (history
`H₁`) and the variable of `V₂` is Markov given `G₁ ⊔ V₁` (history `H₂ ⊇ H₁ ⊔ V₁`), then every
integrable function of `(G₁, V₁, V₂)` has the same conditional expectation given `H₁` as given
`G₁`. (MDP: `π_t` Markov and `P(s_{t+1} | ·)` Markov give
`E[g(s_t, a_t, s_{t+1}) | H_{s_t}] = E[g | s_t]`.) -/
theorem condExp_eq_of_markov₂ [IsProbabilityMeasure P]
    (hGH₁ : G₁ ≤ H₁) (hH₁₂ : H₁ ⊔ V₁ ≤ H₂) (hH₂ : H₂ ≤ m₀) (hV₂ : V₂ ≤ m₀)
    (hcl₁ : MarkovClause P G₁ H₁ V₁) (hcl₂ : MarkovClause P (G₁ ⊔ V₁) H₂ V₂)
    {u : Ω → ℝ} (hu : StronglyMeasurable[G₁ ⊔ V₁ ⊔ V₂] u) (hui : Integrable u P) :
    P[u | H₁] =ᵐ[P] P[u | G₁] := by
  have hH₁ : H₁ ≤ H₂ := le_sup_left.trans hH₁₂
  have hV₁ : V₁ ≤ H₂ := le_sup_right.trans hH₁₂
  have hG₁₂ : G₁ ⊔ V₁ ≤ H₂ := sup_le (hGH₁.trans hH₁) hV₁
  have hH₁0 : H₁ ≤ m₀ := hH₁.trans hH₂
  have hV₁0 : V₁ ≤ m₀ := hV₁.trans hH₂
  have s1 : P[u | H₂] =ᵐ[P] P[u | G₁ ⊔ V₁] := condExp_eq_of_markov hG₁₂ hH₂ hV₂ hcl₂ hu hui
  have s2 : P[P[u | G₁ ⊔ V₁] | H₁] =ᵐ[P] P[P[u | G₁ ⊔ V₁] | G₁] :=
    condExp_eq_of_markov hGH₁ hH₁0 hV₁0 hcl₁ stronglyMeasurable_condExp integrable_condExp
  exact ((condExp_condExp_of_le hH₁ hH₂).symm.trans (condExp_congr_ae s1)).trans
    (s2.trans (condExp_condExp_of_le le_sup_left (hG₁₂.trans hH₂)))

end Markov

/-! ## §3 Blocks `B(v | pa) = {u(pa, v) : E[u | pa] = 0}` as submodules of `L²₀(P)` -/

section Blocks

variable {Ω : Type*} {m G H V G₁ H₁ V₁ H₂ V₂ K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- A raw representative of block `B(v | pa)`: `(pa, v)`-measurable, square integrable, and
centred given `pa`. Here `G = σ(pa)` and `V = σ(v)`. -/
structure IsBlk (P : Measure[m₀] Ω) (G V : MeasurableSpace Ω) (f : Ω → ℝ) : Prop where
  meas : StronglyMeasurable[G ⊔ V] f
  memLp : MemLp f 2 P
  centred : P[f | G] =ᵐ[P] 0

theorem IsBlk.integrable [IsFiniteMeasure P] {f : Ω → ℝ} (hb : IsBlk P G V f) :
    Integrable f P :=
  hb.memLp.integrable (by norm_num)

theorem IsBlk.integral_eq_zero [IsProbabilityMeasure P] {f : Ω → ℝ} (hG : G ≤ m₀)
    (hb : IsBlk P G V f) : ∫ ω, f ω ∂P = 0 := by
  rw [← integral_condExp (m := G) hG, integral_congr_ae hb.centred]
  simp

theorem IsBlk.add [IsFiniteMeasure P] {f g : Ω → ℝ} (hf : IsBlk P G V f) (hg : IsBlk P G V g) :
    IsBlk P G V (f + g) where
  meas := hf.meas.add hg.meas
  memLp := hf.memLp.add hg.memLp
  centred := by
    have h := condExp_add hf.integrable hg.integrable G
    filter_upwards [h, hf.centred, hg.centred] with ω h1 h2 h3
    rw [h1]
    simp [h2, h3]

theorem IsBlk.smul {f : Ω → ℝ} (c : ℝ) (hf : IsBlk P G V f) : IsBlk P G V (c • f) where
  meas := hf.meas.const_smul c
  memLp := hf.memLp.const_smul c
  centred := by
    filter_upwards [condExp_smul (μ := P) c f G, hf.centred] with ω h1 h2
    rw [h1]
    simp [h2]

theorem IsBlk.zero : IsBlk P G V (0 : Ω → ℝ) where
  meas := stronglyMeasurable_zero
  memLp := MemLp.zero
  centred := by rw [condExp_zero]

/-- A bounded `pa`-measurable weight times a block element stays in the block. -/
theorem IsBlk.mul_left [IsFiniteMeasure P] (hG : G ≤ m₀) {w ε : Ω → ℝ} {c : ℝ}
    (hb : IsBlk P G V ε) (hw : StronglyMeasurable[G] w) (hwb : ∀ᵐ ω ∂P, |w ω| ≤ c) :
    IsBlk P G V (fun ω => w ω * ε ω) where
  meas := by
    have h := (hw.mono (le_sup_left : G ≤ G ⊔ V)).mul hb.meas
    exact h
  memLp := memLp2_mul_of_bounded ((hw.mono hG).aestronglyMeasurable) hwb hb.memLp
  centred := by
    have h : P[w * ε | G] =ᵐ[P] w * P[ε | G] :=
      condExp_stronglyMeasurable_mul_of_bound hG hw hb.integrable c
        (hwb.mono fun ω h => by rwa [Real.norm_eq_abs])
    have h' : P[fun ω => w ω * ε ω | G] =ᵐ[P] w * P[ε | G] := h
    filter_upwards [h', hb.centred] with ω h1 h2
    rw [h1]
    simp [h2]

/-- A residual `Y − E[Y | pa]` of a square-integrable `(pa, v)`-measurable `Y` is in the
block. -/
theorem isBlk_sub_condExp [IsProbabilityMeasure P] (hG : G ≤ m₀) {Y q : Ω → ℝ}
    (hY : StronglyMeasurable[G ⊔ V] Y) (hY2 : MemLp Y 2 P) (hq : StronglyMeasurable[G] q)
    (hnuis : P[Y | G] =ᵐ[P] q) : IsBlk P G V (fun ω => Y ω - q ω) where
  meas := hY.sub (hq.mono le_sup_left)
  memLp := hY2.sub (MemLp.ae_eq hnuis (hY2.condExp (m := G)))
  centred := by
    have hq2 : MemLp q 2 P := MemLp.ae_eq hnuis (hY2.condExp (m := G))
    have hsub : P[fun ω => Y ω - q ω | G] =ᵐ[P] P[Y | G] - P[q | G] :=
      condExp_sub (hY2.integrable (by norm_num)) (hq2.integrable (by norm_num)) G
    have hself : P[q | G] = q := condExp_of_stronglyMeasurable hG hq (hq2.integrable (by norm_num))
    filter_upwards [hsub, hnuis] with ω e1 e2
    rw [e1]
    simp [hself, e2]

/-- **The block submodule** `B(v | pa) ⊆ L²₀(P)`, `G = σ(pa)`, `V = σ(v)`. -/
noncomputable def Blk (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (G V : MeasurableSpace Ω) :
    Submodule ℝ ↥(@L2ZeroMean Ω m₀ P _) where
  carrier := {x | ∃ f, IsBlk P G V f ∧ (((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] f)}
  add_mem' := by
    rintro x y ⟨f, hf, hxf⟩ ⟨g, hg, hyg⟩
    refine ⟨f + g, hf.add hg, ?_⟩
    have h := Lp.coeFn_add (x : Lp ℝ 2 P) (y : Lp ℝ 2 P)
    filter_upwards [h, hxf, hyg] with ω h1 h2 h3
    simp only [Submodule.coe_add, Pi.add_apply] at h1 ⊢
    rw [h1, h2, h3]
  zero_mem' := by
    refine ⟨0, IsBlk.zero, ?_⟩
    have h := Lp.coeFn_zero ℝ 2 P
    simpa using h
  smul_mem' := by
    rintro c x ⟨f, hf, hxf⟩
    refine ⟨c • f, hf.smul c, ?_⟩
    have h := Lp.coeFn_smul c (x : Lp ℝ 2 P)
    filter_upwards [h, hxf] with ω h1 h2
    simp only [Submodule.coe_smul] at h1 ⊢
    rw [h1]
    simp [h2]

/-- `f` represents an element of the submodule `K` of `L²₀(P)`. -/
def RepIn [IsProbabilityMeasure P] (K : Submodule ℝ ↥(L2ZeroMean P)) (f : Ω → ℝ) : Prop :=
  ∃ x ∈ K, ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] f

theorem RepIn.zero [IsProbabilityMeasure P] (K : Submodule ℝ ↥(L2ZeroMean P)) :
    RepIn K (0 : Ω → ℝ) :=
  ⟨0, K.zero_mem, by simpa using Lp.coeFn_zero ℝ 2 P⟩

theorem RepIn.add [IsProbabilityMeasure P] {K : Submodule ℝ ↥(L2ZeroMean P)} {f g : Ω → ℝ}
    (hf : RepIn K f) (hg : RepIn K g) : RepIn K (fun ω => f ω + g ω) := by
  obtain ⟨x, hx, hxf⟩ := hf
  obtain ⟨y, hy, hyg⟩ := hg
  refine ⟨x + y, K.add_mem hx hy, ?_⟩
  have h := Lp.coeFn_add (x : Lp ℝ 2 P) (y : Lp ℝ 2 P)
  filter_upwards [h, hxf, hyg] with ω h1 h2 h3
  simp only [Submodule.coe_add, Pi.add_apply] at h1 ⊢
  rw [h1, h2, h3]

theorem RepIn.congr [IsProbabilityMeasure P] {K : Submodule ℝ ↥(L2ZeroMean P)} {f g : Ω → ℝ}
    (hf : RepIn K f) (hfg : f =ᵐ[P] g) : RepIn K g := by
  obtain ⟨x, hx, hxf⟩ := hf
  exact ⟨x, hx, hxf.trans hfg⟩

theorem RepIn.mono [IsProbabilityMeasure P] {K L : Submodule ℝ ↥(L2ZeroMean P)} {f : Ω → ℝ}
    (hKL : K ≤ L) (hf : RepIn K f) : RepIn L f := by
  obtain ⟨x, hx, hxf⟩ := hf
  exact ⟨x, hKL hx, hxf⟩

theorem RepIn.sum [IsProbabilityMeasure P] {K : Submodule ℝ ↥(L2ZeroMean P)} {ι : Type*}
    (s : Finset ι) {f : ι → Ω → ℝ} (hf : ∀ i ∈ s, RepIn K (f i)) :
    RepIn K (fun ω => ∑ i ∈ s, f i ω) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using RepIn.zero K
  | insert a s has ih =>
    have h1 : RepIn K (f a) := hf a (Finset.mem_insert_self a s)
    have h2 : RepIn K (fun ω => ∑ i ∈ s, f i ω) :=
      ih fun i hi => hf i (Finset.mem_insert_of_mem hi)
    have h3 := h1.add h2
    refine h3.congr (Filter.Eventually.of_forall fun ω => ?_)
    simp [Finset.sum_insert has]

theorem IsBlk.repIn [IsProbabilityMeasure P] (hG : G ≤ m₀) {f : Ω → ℝ} (hb : IsBlk P G V f) :
    RepIn (Blk P G V) f :=
  ⟨(⟨f, hb.memLp, IsBlk.integral_eq_zero (P := P) hG hb⟩ : CandidateIF P).toL2ZeroMean,
    ⟨f, hb, CandidateIF.coeFn_toL2ZeroMean _⟩, CandidateIF.coeFn_toL2ZeroMean _⟩

/-- A candidate whose raw function represents an element of `K` IS that element. -/
theorem CandidateIF_mem_of_repIn [IsProbabilityMeasure P] {K : Submodule ℝ ↥(L2ZeroMean P)}
    (φ : CandidateIF P) (h : RepIn K φ.raw) : φ.toL2ZeroMean ∈ K := by
  obtain ⟨x, hx, hxf⟩ := h
  have hxe : φ.toL2ZeroMean = x := by
    apply Subtype.ext
    apply Lp.ext
    exact (CandidateIF.coeFn_toL2ZeroMean φ).trans hxf.symm
  rw [hxe]
  exact hx

/-- Inner product of two `L²₀` elements from raw representatives. -/
theorem inner_eq_integral_of_rep [IsProbabilityMeasure P] {x y : ↥(L2ZeroMean P)}
    {f g : Ω → ℝ} (hx : ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] f)
    (hy : ((y : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] g) :
    ⟪x, y⟫_ℝ = ∫ ω, f ω * g ω ∂P := by
  have hcast : ⟪x, y⟫_ℝ = ⟪(x : Lp ℝ 2 P), (y : Lp ℝ 2 P)⟫_ℝ := rfl
  rw [hcast, MeasureTheory.L2.inner_def]
  apply integral_congr_ae
  filter_upwards [hx, hy] with ω e1 e2
  have hcomm : ⟪((x : Lp ℝ 2 P) : Ω → ℝ) ω, ((y : Lp ℝ 2 P) : Ω → ℝ) ω⟫_ℝ
      = ((y : Lp ℝ 2 P) : Ω → ℝ) ω * ((x : Lp ℝ 2 P) : Ω → ℝ) ω := rfl
  rw [hcomm, e1, e2]
  ring

/-- Orthogonality to a block from orthogonality to its raw representatives. -/
theorem mem_orth_Blk [IsProbabilityMeasure P] {x : ↥(L2ZeroMean P)} {r : Ω → ℝ}
    (hx : ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] r)
    (h : ∀ g, IsBlk P G V g → ∫ ω, r ω * g ω ∂P = 0) : x ∈ (Blk P G V)ᗮ := by
  refine (Submodule.mem_orthogonal' _ x).2 ?_
  rintro y ⟨g, hg, hyg⟩
  exact (inner_eq_integral_of_rep hx hyg).trans (h g hg)

/-- Orthogonality is inherited by sups. -/
theorem mem_orth_sup [IsProbabilityMeasure P] {K L : Submodule ℝ ↥(L2ZeroMean P)}
    {x : ↥(L2ZeroMean P)} (hK : x ∈ Kᗮ) (hL : x ∈ Lᗮ) : x ∈ (K ⊔ L)ᗮ := by
  rw [← Submodule.inf_orthogonal]
  exact Submodule.mem_inf.2 ⟨hK, hL⟩

theorem mem_orth_iSup_range [IsProbabilityMeasure P] (n : ℕ)
    {K : ℕ → Submodule ℝ ↥(L2ZeroMean P)} {x : ↥(L2ZeroMean P)}
    (h : ∀ t ∈ Finset.range n, x ∈ (K t)ᗮ) : x ∈ (⨆ t ∈ Finset.range n, K t)ᗮ := by
  have hle : (⨆ t ∈ Finset.range n, K t) ≤ (Submodule.span ℝ {x})ᗮ := by
    refine iSup₂_le fun t ht => ?_
    intro u hu
    exact Submodule.mem_orthogonal_singleton_iff_inner_right.2
      ((Submodule.mem_orthogonal' (K t) x).1 (h t ht) u hu)
  exact (Submodule.mem_orthogonal' _ x).2 fun u hu =>
    Submodule.mem_orthogonal_singleton_iff_inner_right.1 (hle hu)

end Blocks


/-! ## §A Kernel iteration: the value fixed point and the discounted occupancy

Pure measure theory on a general measurable state space `σ` and action space `α`: a fixed
evaluation policy `πE : Kernel σ α`, a transition kernel `κS : Kernel (σ × α) σ`, an initial law
`ν0`. Nothing here mentions data, an influence function or a tangent space. -/

section Bounded

variable {β : Type*} [MeasurableSpace β]

theorem integrable_of_bdd {μ : Measure β} [IsFiniteMeasure μ] {f : β → ℝ} (hf : Measurable f)
    {M : ℝ} (hM : ∀ x, |f x| ≤ M) : Integrable f μ :=
  Integrable.of_bound hf.aestronglyMeasurable M
    (Filter.Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hM x)

theorem abs_integral_le_of_bdd {μ : Measure β} [IsProbabilityMeasure μ] {f : β → ℝ}
    (hf : Measurable f) {M : ℝ} (hM : ∀ x, |f x| ≤ M) : |∫ x, f x ∂μ| ≤ M := by
  have hfa : Measurable fun x => |f x| := continuous_abs.measurable.comp hf
  calc |∫ x, f x ∂μ| ≤ ∫ x, |f x| ∂μ := abs_integral_le_integral_abs
    _ ≤ ∫ _x, M ∂μ :=
        integral_mono (integrable_of_bdd hfa (M := M) (fun x => by rw [abs_abs]; exact hM x))
          (integrable_const M) hM
    _ = M := by simp

theorem integral_mem_of_bdd {μ : Measure β} [IsProbabilityMeasure μ] {f : β → ℝ}
    (hf : Measurable f) {a b : ℝ} (h : ∀ x, a ≤ f x ∧ f x ≤ b) :
    a ≤ ∫ x, f x ∂μ ∧ ∫ x, f x ∂μ ≤ b := by
  have hfi : Integrable f μ := integrable_of_bdd hf (M := |a| + |b|) (fun x => by
    rcases h x with ⟨h1, h2⟩
    rw [abs_le]; constructor
    · have := neg_abs_le a; have := abs_nonneg b; linarith
    · have := le_abs_self b; have := abs_nonneg a; linarith)
  constructor
  · calc a = ∫ _x, a ∂μ := by simp
      _ ≤ ∫ x, f x ∂μ := integral_mono (integrable_const a) hfi (fun x => (h x).1)
  · calc ∫ x, f x ∂μ ≤ ∫ _x, b ∂μ := integral_mono hfi (integrable_const b) (fun x => (h x).2)
      _ = b := by simp

end Bounded

section Geometric

theorem summable_geom_norm {γ M : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {a : ℕ → ℝ}
    (ha : ∀ n, |a n| ≤ M) : Summable fun n => ‖γ ^ n * a n‖ := by
  refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_)
    ((summable_geometric_of_lt_one hγ0 hγ1).mul_left M)
  rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (pow_nonneg hγ0 n), mul_comm]
  exact mul_le_mul_of_nonneg_right (ha n) (pow_nonneg hγ0 n)

theorem summable_geom_mul {γ M : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {a : ℕ → ℝ}
    (ha : ∀ n, |a n| ≤ M) : Summable fun n => γ ^ n * a n :=
  (summable_geom_norm hγ0 hγ1 ha).of_norm

theorem abs_tsum_geom_le {γ M : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {a : ℕ → ℝ}
    (ha : ∀ n, |a n| ≤ M) : |∑' n, γ ^ n * a n| ≤ M / (1 - γ) := by
  have hs := summable_geom_norm hγ0 hγ1 ha
  calc |∑' n, γ ^ n * a n| = ‖∑' n, γ ^ n * a n‖ := (Real.norm_eq_abs _).symm
    _ ≤ ∑' n, ‖γ ^ n * a n‖ := norm_tsum_le_tsum_norm hs
    _ ≤ ∑' n, M * γ ^ n := by
        refine Summable.tsum_le_tsum (fun n => ?_) hs
          ((summable_geometric_of_lt_one hγ0 hγ1).mul_left M)
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (pow_nonneg hγ0 n), mul_comm]
        exact mul_le_mul_of_nonneg_right (ha n) (pow_nonneg hγ0 n)
    _ = M / (1 - γ) := by rw [tsum_mul_left, tsum_geometric_of_lt_one hγ0 hγ1, div_eq_mul_inv]

theorem tsum_geom_mem {γ M : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {a : ℕ → ℝ}
    (ha : ∀ n, 0 ≤ a n ∧ a n ≤ M) :
    0 ≤ ∑' n, γ ^ n * a n ∧ ∑' n, γ ^ n * a n ≤ M / (1 - γ) := by
  have ha' : ∀ n, |a n| ≤ M := fun n => by rw [abs_of_nonneg (ha n).1]; exact (ha n).2
  refine ⟨tsum_nonneg fun n => mul_nonneg (pow_nonneg hγ0 n) (ha n).1, ?_⟩
  exact (le_abs_self _).trans (abs_tsum_geom_le hγ0 hγ1 ha')

theorem sum_geom_weights {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) :
    ∑' n : ℕ, (1 - γ) * γ ^ n = 1 := by
  rw [tsum_mul_left, tsum_geometric_of_lt_one hγ0 hγ1,
    mul_inv_cancel₀ (sub_ne_zero.2 (ne_of_gt hγ1))]

/-- The integral of a geometrically weighted series of uniformly bounded measurable functions is
the series of the integrals. -/
theorem integral_tsum_geom {β : Type*} [MeasurableSpace β] (μ : Measure β)
    [IsProbabilityMeasure μ] {γ M : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {f : ℕ → β → ℝ}
    (hfm : ∀ n, Measurable (f n)) (hfM : ∀ n x, |f n x| ≤ M) :
    ∫ x, ∑' n, γ ^ n * f n x ∂μ = ∑' n, γ ^ n * ∫ x, f n x ∂μ := by
  have hint : ∀ n, Integrable (fun x => γ ^ n * f n x) μ := fun n =>
    (integrable_of_bdd (hfm n) (hfM n)).const_mul _
  have hsum : Summable fun n => ∫ x, ‖γ ^ n * f n x‖ ∂μ := by
    refine Summable.of_nonneg_of_le (fun n => integral_nonneg fun x => norm_nonneg _)
      (fun n => ?_) ((summable_geometric_of_lt_one hγ0 hγ1).mul_left M)
    calc ∫ x, ‖γ ^ n * f n x‖ ∂μ ≤ ∫ _x, M * γ ^ n ∂μ := by
          refine integral_mono (hint n).norm (integrable_const _) (fun x => ?_)
          show ‖γ ^ n * f n x‖ ≤ M * γ ^ n
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (pow_nonneg hγ0 n), mul_comm]
          exact mul_le_mul_of_nonneg_right (hfM n x) (pow_nonneg hγ0 n)
      _ = M * γ ^ n := by simp
  have h := integral_tsum_of_summable_integral_norm hint hsum
  rw [← h]
  exact tsum_congr fun n => integral_const_mul _ _

end Geometric

section Kernels

variable {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]

/-- `(V f)(s) = ∫ f(s, a) π_e(da | s)`: averaging an action-value over the evaluation policy. -/
noncomputable def Vop (πE : Kernel σ α) (f : σ × α → ℝ) (s : σ) : ℝ := ∫ a, f (s, a) ∂(πE s)

/-- `(K f)(s, a) = ∫ (V f)(s') p(ds' | s, a)`: the state-action transition operator under `π_e`
(Kallus and Uehara's `P^{π_e}`). -/
noncomputable def Kop (πE : Kernel σ α) (κS : Kernel (σ × α) σ) (f : σ × α → ℝ)
    (x : σ × α) : ℝ :=
  ∫ s', Vop πE f s' ∂(κS x)

variable {πE : Kernel σ α} {κS : Kernel (σ × α) σ}

theorem Vop_meas [IsSFiniteKernel πE] {f : σ × α → ℝ} (hf : Measurable f) :
    Measurable (Vop πE f) :=
  (hf.stronglyMeasurable.integral_kernel_prod_right' (κ := πE)).measurable

theorem Kop_meas [IsSFiniteKernel πE] [IsSFiniteKernel κS] {f : σ × α → ℝ} (hf : Measurable f) :
    Measurable (Kop πE κS f) := by
  have h1 : Measurable fun p : (σ × α) × σ => Vop πE f p.2 := (Vop_meas hf).comp measurable_snd
  exact (h1.stronglyMeasurable.integral_kernel_prod_right' (κ := κS)).measurable

theorem Vop_abs_le [IsMarkovKernel πE] {f : σ × α → ℝ} (hf : Measurable f) {M : ℝ}
    (hM : ∀ x, |f x| ≤ M) (s : σ) : |Vop πE f s| ≤ M := by
  unfold Vop
  exact abs_integral_le_of_bdd (hf.comp measurable_prodMk_left) (fun a => hM (s, a))

theorem Kop_abs_le [IsMarkovKernel πE] [IsMarkovKernel κS] {f : σ × α → ℝ} (hf : Measurable f)
    {M : ℝ} (hM : ∀ x, |f x| ≤ M) (x : σ × α) : |Kop πE κS f x| ≤ M := by
  unfold Kop
  exact abs_integral_le_of_bdd (Vop_meas hf) (fun s => Vop_abs_le hf hM s)

theorem Vop_mem [IsMarkovKernel πE] {f : σ × α → ℝ} (hf : Measurable f) {a b : ℝ}
    (h : ∀ x, a ≤ f x ∧ f x ≤ b) (s : σ) : a ≤ Vop πE f s ∧ Vop πE f s ≤ b := by
  unfold Vop
  exact integral_mem_of_bdd (hf.comp measurable_prodMk_left) (fun a' => h (s, a'))

theorem Kop_mem [IsMarkovKernel πE] [IsMarkovKernel κS] {f : σ × α → ℝ} (hf : Measurable f)
    {a b : ℝ} (h : ∀ x, a ≤ f x ∧ f x ≤ b) (x : σ × α) :
    a ≤ Kop πE κS f x ∧ Kop πE κS f x ≤ b := by
  unfold Kop
  exact integral_mem_of_bdd (Vop_meas hf) (fun s => Vop_mem hf h s)

theorem Vop_sub [IsMarkovKernel πE] {f g : σ × α → ℝ} (hf : Measurable f) (hg : Measurable g)
    {M N : ℝ} (hM : ∀ x, |f x| ≤ M) (hN : ∀ x, |g x| ≤ N) (s : σ) :
    Vop πE (fun x => f x - g x) s = Vop πE f s - Vop πE g s := by
  unfold Vop
  exact integral_sub (integrable_of_bdd (hf.comp measurable_prodMk_left) (fun a => hM (s, a)))
    (integrable_of_bdd (hg.comp measurable_prodMk_left) (fun a => hN (s, a)))

theorem Kop_sub [IsMarkovKernel πE] [IsMarkovKernel κS] {f g : σ × α → ℝ} (hf : Measurable f)
    (hg : Measurable g) {M N : ℝ} (hM : ∀ x, |f x| ≤ M) (hN : ∀ x, |g x| ≤ N) (x : σ × α) :
    Kop πE κS (fun y => f y - g y) x = Kop πE κS f x - Kop πE κS g x := by
  unfold Kop
  simp_rw [Vop_sub hf hg hM hN]
  exact integral_sub (integrable_of_bdd (Vop_meas hf) (Vop_abs_le hf hM))
    (integrable_of_bdd (Vop_meas hg) (Vop_abs_le hg hN))

theorem iter_meas [IsSFiniteKernel πE] [IsSFiniteKernel κS] {f : σ × α → ℝ} (hf : Measurable f)
    (n : ℕ) : Measurable ((Kop πE κS)^[n] f) := by
  induction n with
  | zero => simpa using hf
  | succ n ih => rw [Function.iterate_succ_apply']; exact Kop_meas ih

theorem iter_abs_le [IsMarkovKernel πE] [IsMarkovKernel κS] {f : σ × α → ℝ} (hf : Measurable f)
    {M : ℝ} (hM : ∀ x, |f x| ≤ M) (n : ℕ) (x : σ × α) : |(Kop πE κS)^[n] f x| ≤ M := by
  induction n generalizing x with
  | zero => simpa using hM x
  | succ n ih => rw [Function.iterate_succ_apply']; exact Kop_abs_le (iter_meas hf n) ih x

theorem iter_mem [IsMarkovKernel πE] [IsMarkovKernel κS] {f : σ × α → ℝ} (hf : Measurable f)
    {a b : ℝ} (h : ∀ x, a ≤ f x ∧ f x ≤ b) (n : ℕ) (x : σ × α) :
    a ≤ (Kop πE κS)^[n] f x ∧ (Kop πE κS)^[n] f x ≤ b := by
  induction n generalizing x with
  | zero => simpa using h x
  | succ n ih => rw [Function.iterate_succ_apply']; exact Kop_mem (iter_meas hf n) ih x

/-! ### The value fixed point `q = r + γ P^{π_e} q` (Neumann series) -/

/-- The action-value function as the Neumann series `q = Σ_n γⁿ Kⁿ r` (Kallus and Uehara's
`q(s, a) = E_{π_e}[Σ_k γ^k r_k | s₀ = s, a₀ = a]`, written with the one-step mean reward `r`). -/
noncomputable def qfun (γ : ℝ) (πE : Kernel σ α) (κS : Kernel (σ × α) σ) (r : σ × α → ℝ)
    (x : σ × α) : ℝ :=
  ∑' n : ℕ, γ ^ n * (Kop πE κS)^[n] r x

/-- The state-value function `v(s) = ∫ q(s, a) π_e(da | s)`. -/
noncomputable def vfun (γ : ℝ) (πE : Kernel σ α) (κS : Kernel (σ × α) σ) (r : σ × α → ℝ)
    (s : σ) : ℝ :=
  Vop πE (qfun γ πE κS r) s

section ValueFixedPoint

variable [IsMarkovKernel πE] [IsMarkovKernel κS] {γ M : ℝ} {r : σ × α → ℝ}

theorem qfun_meas (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hr : Measurable r) (hM : ∀ x, |r x| ≤ M) :
    Measurable (qfun γ πE κS r) := by
  refine measurable_of_tendsto_metrizable
    (f := fun N x => ∑ n ∈ Finset.range N, γ ^ n * (Kop πE κS)^[n] r x) (fun N => ?_) ?_
  · exact Finset.measurable_sum _ fun n _ => (iter_meas hr n).const_mul _
  · rw [tendsto_pi_nhds]
    intro x
    exact (summable_geom_mul hγ0 hγ1 (fun n => iter_abs_le hr hM n x)).hasSum.tendsto_sum_nat

theorem qfun_abs_le (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hr : Measurable r) (hM : ∀ x, |r x| ≤ M)
    (x : σ × α) : |qfun γ πE κS r x| ≤ M / (1 - γ) :=
  abs_tsum_geom_le hγ0 hγ1 (fun n => iter_abs_le hr hM n x)

/-- **`0 ≤ q ≤ R_max/(1 − γ)`** for a mean reward in `[0, R_max]`. -/
theorem qfun_mem (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hr : Measurable r) (h : ∀ x, 0 ≤ r x ∧ r x ≤ M)
    (x : σ × α) : 0 ≤ qfun γ πE κS r x ∧ qfun γ πE κS r x ≤ M / (1 - γ) :=
  tsum_geom_mem hγ0 hγ1 (fun n => iter_mem hr h n x)

theorem vfun_meas (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hr : Measurable r) (hM : ∀ x, |r x| ≤ M) :
    Measurable (vfun γ πE κS r) :=
  Vop_meas (qfun_meas hγ0 hγ1 hr hM)

theorem vfun_abs_le (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hr : Measurable r) (hM : ∀ x, |r x| ≤ M)
    (s : σ) : |vfun γ πE κS r s| ≤ M / (1 - γ) :=
  Vop_abs_le (qfun_meas hγ0 hγ1 hr hM) (qfun_abs_le hγ0 hγ1 hr hM) s

/-- **`0 ≤ v ≤ R_max/(1 − γ)`**. -/
theorem vfun_mem (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hr : Measurable r) (h : ∀ x, 0 ≤ r x ∧ r x ≤ M)
    (s : σ) : 0 ≤ vfun γ πE κS r s ∧ vfun γ πE κS r s ≤ M / (1 - γ) := by
  have hM : ∀ x, |r x| ≤ M := fun x => by rw [abs_of_nonneg (h x).1]; exact (h x).2
  exact Vop_mem (qfun_meas hγ0 hγ1 hr hM) (qfun_mem hγ0 hγ1 hr h) s

theorem Vop_qfun (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hr : Measurable r) (hM : ∀ x, |r x| ≤ M)
    (s : σ) :
    Vop πE (qfun γ πE κS r) s = ∑' n, γ ^ n * Vop πE ((Kop πE κS)^[n] r) s := by
  show ∫ a, ∑' n, γ ^ n * (Kop πE κS)^[n] r (s, a) ∂(πE s)
    = ∑' n, γ ^ n * ∫ a, (Kop πE κS)^[n] r (s, a) ∂(πE s)
  exact integral_tsum_geom (πE s) hγ0 hγ1 (fun n => (iter_meas hr n).comp measurable_prodMk_left)
    (fun n a => iter_abs_le hr hM n (s, a))

theorem Kop_qfun (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hr : Measurable r) (hM : ∀ x, |r x| ≤ M)
    (x : σ × α) :
    Kop πE κS (qfun γ πE κS r) x = ∑' n, γ ^ n * (Kop πE κS)^[n + 1] r x := by
  have h1 : ∀ s', Vop πE (qfun γ πE κS r) s' = ∑' n, γ ^ n * Vop πE ((Kop πE κS)^[n] r) s' :=
    Vop_qfun hγ0 hγ1 hr hM
  show ∫ s', Vop πE (qfun γ πE κS r) s' ∂(κS x) = _
  simp_rw [h1]
  rw [integral_tsum_geom (κS x) hγ0 hγ1 (fun n => Vop_meas (iter_meas hr n))
    (fun n s' => Vop_abs_le (iter_meas hr n) (iter_abs_le hr hM n) s')]
  refine tsum_congr fun n => ?_
  rw [Function.iterate_succ_apply']
  rfl

/-- **The Bellman equation** `q = r + γ P^{π_e} q`, everywhere. -/
theorem qfun_bellman (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hr : Measurable r) (hM : ∀ x, |r x| ≤ M)
    (x : σ × α) : qfun γ πE κS r x = r x + γ * Kop πE κS (qfun γ πE κS r) x := by
  rw [Kop_qfun hγ0 hγ1 hr hM x]
  have hs := summable_geom_mul hγ0 hγ1 (fun n => iter_abs_le (πE := πE) (κS := κS) hr hM n x)
  have e1 : qfun γ πE κS r x = ∑' n, γ ^ n * (Kop πE κS)^[n] r x := rfl
  rw [e1, hs.tsum_eq_zero_add, ← tsum_mul_left]
  simp only [pow_zero, one_mul, Function.iterate_zero, id_eq]
  congr 1
  refine tsum_congr fun n => ?_
  rw [pow_succ]
  ring

/-- **Uniqueness of the bounded fixed point**: every bounded measurable solution of
`q' = r + γ P^{π_e} q'` is the Neumann series. -/
theorem qfun_unique (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hr : Measurable r) (hM : ∀ x, |r x| ≤ M)
    {q' : σ × α → ℝ} (hq'm : Measurable q') {B : ℝ} (hq'B : ∀ x, |q' x| ≤ B)
    (hq' : ∀ x, q' x = r x + γ * Kop πE κS q' x) : q' = qfun γ πE κS r := by
  set q := qfun γ πE κS r with hqdef
  have hqm : Measurable q := qfun_meas hγ0 hγ1 hr hM
  have hqB : ∀ x, |q x| ≤ M / (1 - γ) := qfun_abs_le hγ0 hγ1 hr hM
  set D := M / (1 - γ) + B with hD
  have hdm : Measurable fun x => q x - q' x := hqm.sub hq'm
  have hdD : ∀ x, |q x - q' x| ≤ D := fun x =>
    (abs_sub _ _).trans (add_le_add (hqB x) (hq'B x))
  have hrec : ∀ x, q x - q' x = γ * Kop πE κS (fun y => q y - q' y) x := by
    intro x
    have hb : q x = r x + γ * Kop πE κS q x := qfun_bellman hγ0 hγ1 hr hM x
    rw [Kop_sub hqm hq'm hqB hq'B x, hb, hq' x]
    ring
  have hbound : ∀ n : ℕ, ∀ x, |q x - q' x| ≤ γ ^ n * D := by
    intro n
    induction n with
    | zero => intro x; simpa using hdD x
    | succ n ih =>
      intro x
      rw [hrec x, abs_mul, abs_of_nonneg hγ0, pow_succ, mul_comm (γ ^ n) γ, mul_assoc]
      exact mul_le_mul_of_nonneg_left (Kop_abs_le hdm ih x) hγ0
  funext x
  have hlim : Filter.Tendsto (fun n : ℕ => γ ^ n * D) Filter.atTop (nhds 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hγ0 hγ1).mul_const D
  have h0 : |q x - q' x| ≤ 0 := ge_of_tendsto' hlim (fun n => hbound n x)
  have : q x - q' x = 0 := abs_nonpos_iff.1 h0
  linarith

end ValueFixedPoint

/-! ### The discounted occupancy -/

/-- `p^{(t)}_{π_e}`: the law of the state at time `t` under `π_e` from the initial law `ν0`
(`p^{(t+1)}(ds') = ∫ p(ds' | s, a) π_e(da | s) p^{(t)}(ds)`). -/
noncomputable def stateLaw (ν0 : Measure σ) (πE : Kernel σ α) (κS : Kernel (σ × α) σ) :
    ℕ → Measure σ
  | 0 => ν0
  | n + 1 => κS ∘ₘ (stateLaw ν0 πE κS n ⊗ₘ πE)

/-- The state-action law at time `t` under `π_e`. -/
noncomputable def saLaw (ν0 : Measure σ) (πE : Kernel σ α) (κS : Kernel (σ × α) σ) (n : ℕ) :
    Measure (σ × α) :=
  stateLaw ν0 πE κS n ⊗ₘ πE

/-- The weights `(1 − γ) γⁿ`. -/
noncomputable def occWt (γ : ℝ) (n : ℕ) : ℝ≥0∞ := ENNReal.ofReal ((1 - γ) * γ ^ n)

/-- **The normalised discounted state occupancy** `p^{(∞)}_{π_e,γ} = (1 − γ) Σ_t γ^t p^{(t)}_{π_e}`
(Kallus and Uehara's p. 5 definition, as a measure). -/
noncomputable def occState (γ : ℝ) (ν0 : Measure σ) (πE : Kernel σ α) (κS : Kernel (σ × α) σ) :
    Measure σ :=
  Measure.sum fun n => occWt γ n • stateLaw ν0 πE κS n

/-- The state-action occupancy `d_e(s, a) = p^{(∞)}_{π_e,γ}(s) π_e(a | s)`. -/
noncomputable def occSA (γ : ℝ) (ν0 : Measure σ) (πE : Kernel σ α) (κS : Kernel (σ × α) σ) :
    Measure (σ × α) :=
  occState γ ν0 πE κS ⊗ₘ πE

section Occupancy

variable {ν0 : Measure σ} [IsProbabilityMeasure ν0] [IsMarkovKernel πE] [IsMarkovKernel κS]
  {γ : ℝ}

theorem stateLaw_isProb : ∀ n, IsProbabilityMeasure (stateLaw ν0 πE κS n)
  | 0 => by
      show IsProbabilityMeasure ν0
      infer_instance
  | n + 1 => by
      haveI := stateLaw_isProb n
      show IsProbabilityMeasure (κS ∘ₘ (stateLaw ν0 πE κS n ⊗ₘ πE))
      infer_instance

theorem saLaw_isProb (n : ℕ) : IsProbabilityMeasure (saLaw ν0 πE κS n) := by
  haveI := stateLaw_isProb (ν0 := ν0) (πE := πE) (κS := κS) n
  unfold saLaw
  infer_instance

theorem tsum_occWt (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) : ∑' n, occWt γ n = 1 := by
  unfold occWt
  rw [← ENNReal.ofReal_tsum_of_nonneg (fun n => mul_nonneg (by linarith) (pow_nonneg hγ0 n))
    ((summable_geometric_of_lt_one hγ0 hγ1).mul_left _), sum_geom_weights hγ0 hγ1,
    ENNReal.ofReal_one]

/-- **The occupancy is a probability measure.** -/
theorem occState_isProb (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) :
    IsProbabilityMeasure (occState γ ν0 πE κS) := by
  constructor
  rw [occState, Measure.sum_apply _ MeasurableSet.univ]
  have h : ∀ n, (occWt γ n • stateLaw ν0 πE κS n) Set.univ = occWt γ n := by
    intro n
    haveI := stateLaw_isProb (ν0 := ν0) (πE := πE) (κS := κS) n
    rw [Measure.smul_apply, measure_univ, smul_eq_mul, mul_one]
  simp_rw [h]
  exact tsum_occWt hγ0 hγ1

theorem occSA_isProb (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) : IsProbabilityMeasure (occSA γ ν0 πE κS) := by
  haveI := occState_isProb (ν0 := ν0) (πE := πE) (κS := κS) hγ0 hγ1
  unfold occSA
  infer_instance

theorem occSA_eq_sum : occSA γ ν0 πE κS = Measure.sum fun n => occWt γ n • saLaw ν0 πE κS n := by
  haveI := fun n => stateLaw_isProb (ν0 := ν0) (πE := πE) (κS := κS) n
  rw [occSA, occState, Measure.compProd_sum_left]
  congr 1
  funext n
  rw [saLaw, Measure.compProd_smul_left]

/-- **The flow (fixed-point) equation of the occupancy**:
`d_e = (1 − γ) ν0 + γ ∫ p(· | s, a) d_e(ds, da)`. -/
theorem occState_flow (hγ0 : 0 ≤ γ) :
    occState γ ν0 πE κS
      = ENNReal.ofReal (1 - γ) • ν0 + ENNReal.ofReal γ • (κS ∘ₘ occSA γ ν0 πE κS) := by
  haveI := fun n => stateLaw_isProb (ν0 := ν0) (πE := πE) (κS := κS) n
  ext B hB
  rw [Measure.add_apply, Measure.smul_apply, Measure.smul_apply, smul_eq_mul, smul_eq_mul,
    Measure.bind_apply hB κS.measurable.aemeasurable, occSA_eq_sum, lintegral_sum_measure,
    occState, Measure.sum_apply _ hB]
  have hs : ∀ n, ∫⁻ x, κS x B ∂(occWt γ n • saLaw ν0 πE κS n)
      = occWt γ n * stateLaw ν0 πE κS (n + 1) B := by
    intro n
    rw [lintegral_smul_measure, smul_eq_mul]
    congr 1
    show _ = (κS ∘ₘ (stateLaw ν0 πE κS n ⊗ₘ πE)) B
    rw [Measure.bind_apply hB κS.measurable.aemeasurable]
    rfl
  simp_rw [hs, Measure.smul_apply, smul_eq_mul]
  rw [tsum_eq_zero_add' ENNReal.summable, ← ENNReal.tsum_mul_left]
  have h0 : occWt γ 0 = ENNReal.ofReal (1 - γ) := by simp [occWt]
  have hsucc : ∀ n, occWt γ (n + 1) = ENNReal.ofReal γ * occWt γ n := by
    intro n
    rw [occWt, occWt, ← ENNReal.ofReal_mul hγ0]
    congr 1
    ring
  rw [h0]
  congr 1
  refine tsum_congr fun n => ?_
  rw [hsucc n, mul_assoc]

theorem integral_occState (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {f : σ → ℝ} (hf : Measurable f) {M : ℝ}
    (hM : ∀ s, |f s| ≤ M) :
    ∫ s, f s ∂occState γ ν0 πE κS = ∑' n, (1 - γ) * γ ^ n * ∫ s, f s ∂stateLaw ν0 πE κS n := by
  haveI := occState_isProb (ν0 := ν0) (πE := πE) (κS := κS) hγ0 hγ1
  have hi : Integrable f (occState γ ν0 πE κS) := integrable_of_bdd hf hM
  rw [occState] at hi ⊢
  rw [integral_sum_measure hi]
  refine tsum_congr fun n => ?_
  rw [integral_smul_measure, occWt,
    ENNReal.toReal_ofReal (mul_nonneg (by linarith) (pow_nonneg hγ0 n)), smul_eq_mul]

theorem integral_occSA (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {f : σ × α → ℝ} (hf : Measurable f) {M : ℝ}
    (hM : ∀ x, |f x| ≤ M) :
    ∫ x, f x ∂occSA γ ν0 πE κS = ∑' n, (1 - γ) * γ ^ n * ∫ x, f x ∂saLaw ν0 πE κS n := by
  haveI := occSA_isProb (ν0 := ν0) (πE := πE) (κS := κS) hγ0 hγ1
  have hi : Integrable f (occSA γ ν0 πE κS) := integrable_of_bdd hf hM
  rw [occSA_eq_sum] at hi ⊢
  rw [integral_sum_measure hi]
  refine tsum_congr fun n => ?_
  rw [integral_smul_measure, occWt,
    ENNReal.toReal_ofReal (mul_nonneg (by linarith) (pow_nonneg hγ0 n)), smul_eq_mul]

/-- The normalised partial sums of `γ^t E_{p^{(t)}}[f]` converge to `E_{p^{(∞)}}[f]`. -/
theorem integral_occState_limit (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {f : σ → ℝ} (hf : Measurable f)
    {M : ℝ} (hM : ∀ s, |f s| ≤ M) :
    Filter.Tendsto (fun T : ℕ => (∑ t ∈ Finset.range (T + 1), γ ^ t)⁻¹
        * ∑ t ∈ Finset.range (T + 1), γ ^ t * ∫ s, f s ∂stateLaw ν0 πE κS t)
      Filter.atTop (nhds (∫ s, f s ∂occState γ ν0 πE κS)) := by
  set a : ℕ → ℝ := fun t => ∫ s, f s ∂stateLaw ν0 πE κS t with ha
  have hab : ∀ t, |a t| ≤ M := fun t => by
    haveI := stateLaw_isProb (ν0 := ν0) (πE := πE) (κS := κS) t
    exact abs_integral_le_of_bdd hf hM
  have hS : Filter.Tendsto (fun T : ℕ => ∑ t ∈ Finset.range (T + 1), γ ^ t * a t) Filter.atTop
      (nhds (∑' t, γ ^ t * a t)) :=
    (summable_geom_mul hγ0 hγ1 hab).hasSum.tendsto_sum_nat.comp (Filter.tendsto_add_atTop_nat 1)
  have hG : Filter.Tendsto (fun T : ℕ => ∑ t ∈ Finset.range (T + 1), γ ^ t) Filter.atTop
      (nhds (1 - γ)⁻¹) := by
    have := (summable_geometric_of_lt_one hγ0 hγ1).hasSum.tendsto_sum_nat.comp
      (Filter.tendsto_add_atTop_nat 1)
    rwa [tsum_geometric_of_lt_one hγ0 hγ1] at this
  have hne : (1 - γ)⁻¹ ≠ 0 := inv_ne_zero (sub_ne_zero.2 (ne_of_gt hγ1))
  have hGi := hG.inv₀ hne
  rw [inv_inv] at hGi
  have e : ∫ s, f s ∂occState γ ν0 πE κS = (1 - γ) * ∑' t, γ ^ t * a t := by
    rw [integral_occState hγ0 hγ1 hf hM, ← tsum_mul_left]
    refine tsum_congr fun n => ?_
    ring
  rw [e]
  exact hGi.mul hS

/-- **Kallus and Uehara's p. 5 definition of the occupancy**: for every measurable `B`,
`p^{(∞)}_{π_e,γ}(B) = lim_T (Σ_{t ≤ T} γ^t)⁻¹ Σ_{t ≤ T} γ^t p^{(t)}_{π_e}(B)`. -/
theorem occState_limit (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {B : Set σ} (hB : MeasurableSet B) :
    Filter.Tendsto (fun T : ℕ => (∑ t ∈ Finset.range (T + 1), γ ^ t)⁻¹
        * ∑ t ∈ Finset.range (T + 1), γ ^ t * (stateLaw ν0 πE κS t).real B)
      Filter.atTop (nhds ((occState γ ν0 πE κS).real B)) := by
  have h := integral_occState_limit (ν0 := ν0) (πE := πE) (κS := κS) hγ0 hγ1
    (f := B.indicator 1) (measurable_one.indicator hB) (M := 1)
    (fun s => by by_cases hs : s ∈ B <;> simp [hs])
  simp_rw [integral_indicator_one hB] at h
  exact h

end Occupancy

/-- Integral against a measure composed with a Markov kernel. -/
theorem integral_comp_kernel {β γ' : Type*} [MeasurableSpace β] [MeasurableSpace γ']
    (μ : Measure β) [IsFiniteMeasure μ] (κ : Kernel β γ') [IsMarkovKernel κ] {f : γ' → ℝ}
    (hf : Measurable f) {M : ℝ} (hM : ∀ y, |f y| ≤ M) :
    ∫ y, f y ∂(κ ∘ₘ μ) = ∫ x, ∫ y, f y ∂(κ x) ∂μ := by
  have hi : Integrable (fun p : β × γ' => f p.2) (μ ⊗ₘ κ) :=
    integrable_of_bdd (hf.comp measurable_snd) (fun p => hM p.2)
  rw [← Measure.snd_compProd μ κ, Measure.snd,
    integral_map measurable_snd.aemeasurable hf.aestronglyMeasurable,
    Measure.integral_compProd hi]

section Duality

variable {ν0 : Measure σ} [IsProbabilityMeasure ν0] [IsMarkovKernel πE] [IsMarkovKernel κS]
  {γ : ℝ}

/-- **One-step duality** `⟨μ_n, K f⟩ = ⟨μ_{n+1}, f⟩`. -/
theorem integral_Kop_saLaw {f : σ × α → ℝ} (hf : Measurable f) {M : ℝ} (hM : ∀ x, |f x| ≤ M)
    (n : ℕ) : ∫ x, Kop πE κS f x ∂saLaw ν0 πE κS n = ∫ x, f x ∂saLaw ν0 πE κS (n + 1) := by
  haveI := stateLaw_isProb (ν0 := ν0) (πE := πE) (κS := κS) n
  haveI := stateLaw_isProb (ν0 := ν0) (πE := πE) (κS := κS) (n + 1)
  haveI := saLaw_isProb (ν0 := ν0) (πE := πE) (κS := κS) n
  have hV : Measurable (Vop πE f) := Vop_meas hf
  have hVb : ∀ s, |Vop πE f s| ≤ M := Vop_abs_le hf hM
  calc ∫ x, Kop πE κS f x ∂saLaw ν0 πE κS n
      = ∫ x, ∫ s', Vop πE f s' ∂(κS x) ∂saLaw ν0 πE κS n := rfl
    _ = ∫ s', Vop πE f s' ∂(κS ∘ₘ saLaw ν0 πE κS n) :=
        (integral_comp_kernel (saLaw ν0 πE κS n) κS hV hVb).symm
    _ = ∫ s', Vop πE f s' ∂stateLaw ν0 πE κS (n + 1) := rfl
    _ = ∫ s', ∫ a, f (s', a) ∂(πE s') ∂stateLaw ν0 πE κS (n + 1) := rfl
    _ = ∫ x, f x ∂saLaw ν0 πE κS (n + 1) :=
        (Measure.integral_compProd (μ := stateLaw ν0 πE κS (n + 1)) (κ := πE)
          (integrable_of_bdd hf hM)).symm

/-- **Iterated duality** `⟨μ_n, Kᵏ f⟩ = ⟨μ_{n+k}, f⟩`. -/
theorem integral_iter_saLaw {f : σ × α → ℝ} (hf : Measurable f) {M : ℝ} (hM : ∀ x, |f x| ≤ M)
    (k : ℕ) : ∀ n, ∫ x, (Kop πE κS)^[k] f x ∂saLaw ν0 πE κS n
      = ∫ x, f x ∂saLaw ν0 πE κS (n + k) := by
  induction k with
  | zero => intro n; simp
  | succ k ih =>
    intro n
    rw [Function.iterate_succ_apply',
      integral_Kop_saLaw (iter_meas hf k) (iter_abs_le hf hM k) n, ih (n + 1),
      show n + 1 + k = n + (k + 1) by omega]

/-- **The normalised value** `ρ = (1 − γ) ∫ v dν0` (paper p. 5, with the initial law known). -/
noncomputable def rhoVal (γ : ℝ) (ν0 : Measure σ) (πE : Kernel σ α) (κS : Kernel (σ × α) σ)
    (r : σ × α → ℝ) : ℝ :=
  (1 - γ) * ∫ s, vfun γ πE κS r s ∂ν0

/-- `ρ = Σ_t (1 − γ) γ^t E_{μ_t}[r]`: the value as a discounted sum of expected rewards. -/
theorem rhoVal_eq_tsum (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {r : σ × α → ℝ} (hr : Measurable r) {M : ℝ}
    (hM : ∀ x, |r x| ≤ M) :
    rhoVal γ ν0 πE κS r = (1 - γ) * ∑' n, γ ^ n * ∫ x, r x ∂saLaw ν0 πE κS n := by
  haveI := saLaw_isProb (ν0 := ν0) (πE := πE) (κS := κS) 0
  have hq : Measurable (qfun γ πE κS r) := qfun_meas hγ0 hγ1 hr hM
  have hqb : ∀ x, |qfun γ πE κS r x| ≤ M / (1 - γ) := qfun_abs_le hγ0 hγ1 hr hM
  have h1 : ∫ s, vfun γ πE κS r s ∂ν0 = ∫ x, qfun γ πE κS r x ∂saLaw ν0 πE κS 0 :=
    (Measure.integral_compProd (μ := ν0) (κ := πE) (integrable_of_bdd hq hqb)).symm
  have h2 : ∫ x, qfun γ πE κS r x ∂saLaw ν0 πE κS 0
      = ∑' n, γ ^ n * ∫ x, r x ∂saLaw ν0 πE κS n := by
    show ∫ x, ∑' n, γ ^ n * (Kop πE κS)^[n] r x ∂saLaw ν0 πE κS 0 = _
    rw [integral_tsum_geom _ hγ0 hγ1 (fun n => iter_meas hr n) (fun n => iter_abs_le hr hM n)]
    refine tsum_congr fun n => ?_
    rw [integral_iter_saLaw hr hM n 0, zero_add]
  rw [rhoVal, h1, h2]

/-- **`ρ = ∫ r d d_e`**: the value is the mean reward under the normalised occupancy. -/
theorem rhoVal_eq_occ (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {r : σ × α → ℝ} (hr : Measurable r) {M : ℝ}
    (hM : ∀ x, |r x| ≤ M) : rhoVal γ ν0 πE κS r = ∫ x, r x ∂occSA γ ν0 πE κS := by
  rw [rhoVal_eq_tsum hγ0 hγ1 hr hM, integral_occSA hγ0 hγ1 hr hM, ← tsum_mul_left]
  refine tsum_congr fun n => ?_
  ring

/-- **Kallus and Uehara's limit definition** (p. 5): `ρ = lim_T (Σ_{t ≤ T} γ^t)⁻¹ Σ_{t ≤ T} γ^t E_{μ_t}[r]`. -/
theorem rhoVal_limit (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {r : σ × α → ℝ} (hr : Measurable r) {M : ℝ}
    (hM : ∀ x, |r x| ≤ M) :
    Filter.Tendsto (fun T : ℕ => (∑ t ∈ Finset.range (T + 1), γ ^ t)⁻¹
        * ∑ t ∈ Finset.range (T + 1), γ ^ t * ∫ x, r x ∂saLaw ν0 πE κS t)
      Filter.atTop (nhds (rhoVal γ ν0 πE κS r)) := by
  set a : ℕ → ℝ := fun t => ∫ x, r x ∂saLaw ν0 πE κS t with ha
  have hab : ∀ t, |a t| ≤ M := fun t => by
    haveI := saLaw_isProb (ν0 := ν0) (πE := πE) (κS := κS) t
    exact abs_integral_le_of_bdd hr hM
  have hS : Filter.Tendsto (fun T : ℕ => ∑ t ∈ Finset.range (T + 1), γ ^ t * a t) Filter.atTop
      (nhds (∑' t, γ ^ t * a t)) :=
    (summable_geom_mul hγ0 hγ1 hab).hasSum.tendsto_sum_nat.comp (Filter.tendsto_add_atTop_nat 1)
  have hG : Filter.Tendsto (fun T : ℕ => ∑ t ∈ Finset.range (T + 1), γ ^ t) Filter.atTop
      (nhds (1 - γ)⁻¹) := by
    have := (summable_geometric_of_lt_one hγ0 hγ1).hasSum.tendsto_sum_nat.comp
      (Filter.tendsto_add_atTop_nat 1)
    rwa [tsum_geometric_of_lt_one hγ0 hγ1] at this
  have hne : (1 - γ)⁻¹ ≠ 0 := inv_ne_zero (sub_ne_zero.2 (ne_of_gt hγ1))
  have hGi := hG.inv₀ hne
  rw [inv_inv] at hGi
  rw [rhoVal_eq_tsum hγ0 hγ1 hr hM]
  exact hGi.mul hS

/-- **The occupancy flow equation, integrated** against a bounded measurable `f`:
`∫ f d d_e = (1 − γ) ∫ f dν0 + γ ∫∫ f(s') p(ds' | s, a) d_e(ds, da)`. -/
theorem integral_occState_flow (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) {f : σ → ℝ} (hf : Measurable f)
    {M : ℝ} (hM : ∀ s, |f s| ≤ M) :
    ∫ s, f s ∂occState γ ν0 πE κS
      = (1 - γ) * ∫ s, f s ∂ν0 + γ * ∫ x, ∫ s', f s' ∂(κS x) ∂occSA γ ν0 πE κS := by
  haveI := occSA_isProb (ν0 := ν0) (πE := πE) (κS := κS) hγ0 hγ1
  have hi1 : Integrable f ν0 := integrable_of_bdd hf hM
  have hi2 : Integrable f (κS ∘ₘ occSA γ ν0 πE κS) := integrable_of_bdd hf hM
  rw [occState_flow hγ0,
    integral_add_measure (hi1.smul_measure ENNReal.ofReal_ne_top)
      (hi2.smul_measure ENNReal.ofReal_ne_top),
    integral_smul_measure, integral_smul_measure, ENNReal.toReal_ofReal (by linarith),
    ENNReal.toReal_ofReal hγ0, integral_comp_kernel _ κS hf hM, smul_eq_mul, smul_eq_mul]

end Duality

end Kernels

section InnerTool

variable {Ω : Type*} {K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- Inlined verbatim from §4 of the `AutoEIF.MarkovTangent` section of `lean/proofs/MDP2Value.lean`. -/
theorem inner_eq_zero_of_meas_centred [IsProbabilityMeasure P] (hK : K ≤ m₀)
    {x y : ↥(L2ZeroMean P)} {f g : Ω → ℝ}
    (hxf : ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] f) (hyg : ((y : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] g)
    (hf : StronglyMeasurable[K] f) (hf2 : MemLp f 2 P) (hg2 : MemLp g 2 P)
    (hgc : P[g | K] =ᵐ[P] 0) : ⟪x, y⟫_ℝ = 0 := by
  rw [inner_eq_integral_of_rep hxf hyg]
  exact integral_mul_eq_zero_of_condExp hK hf hf2 hg2 hgc

end InnerTool

/-! ## §C The model `M_3` (Kallus–Uehara 2022, Definition 3) -/

section Model

variable {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]

/-- The measure with real density `f` with respect to `ref`. -/
noncomputable def densM {β : Type*} [MeasurableSpace β] (ref : Measure β) (f : β → ℝ) :
    Measure β :=
  ref.withDensity fun x => ENNReal.ofReal (f x)

/-- The policy kernel whose conditional density with respect to `refA` is `p(s, ·)` (the zero
kernel when `refA` is not s-finite; under the model `refA` is s-finite, `refA_sfinite`). -/
noncomputable def polK (refA : Measure α) (p : σ → α → ℝ) : Kernel σ α :=
  @dite _ (SFinite refA) (Classical.dec _)
    (fun h => haveI := h; (Kernel.const σ refA).withDensity fun s a => ENNReal.ofReal (p s a))
    (fun _ => 0)

theorem polK_eq (refA : Measure α) [hA : SFinite refA] (p : σ → α → ℝ) :
    polK refA p = (Kernel.const σ refA).withDensity fun s a => ENNReal.ofReal (p s a) := by
  unfold polK
  rw [dif_pos hA]

/-- The mean reward `r̄(s, a) = E[r | s, a] = ∫ r p(dr | s, a)`. -/
noncomputable def rbar (κR : Kernel (σ × α) ℝ) (x : σ × α) : ℝ := ∫ y, y ∂(κR x)

/-- The mean reward clipped to `[0, R_max]` (a version of `r̄`, equal to it almost everywhere
under the model, `rclip_ae_eq`), used to build the everywhere-bounded value fixed point. -/
noncomputable def rclip (Rmax : ℝ) (κR : Kernel (σ × α) ℝ) (x : σ × α) : ℝ :=
  max 0 (min Rmax (rbar κR x))

/-- Clipping a reward to `[0, R_max]`. -/
noncomputable def clipR (Rmax y : ℝ) : ℝ := max 0 (min Rmax y)

theorem clipR_mem {Rmax : ℝ} (hR : 0 ≤ Rmax) (y : ℝ) : 0 ≤ clipR Rmax y ∧ clipR Rmax y ≤ Rmax :=
  ⟨le_max_left _ _, max_le hR (min_le_left _ _)⟩

theorem clipR_of_mem {Rmax y : ℝ} (h : 0 ≤ y ∧ y ≤ Rmax) : clipR Rmax y = y := by
  unfold clipR
  rw [min_eq_right h.2, max_eq_right h.1]

theorem clipR_meas (Rmax : ℝ) : Measurable (clipR Rmax) :=
  measurable_const.max (measurable_const.min measurable_id)

theorem rbar_meas (κR : Kernel (σ × α) ℝ) [IsSFiniteKernel κR] : Measurable (rbar κR) :=
  ((measurable_snd : Measurable fun p : (σ × α) × ℝ => p.2).stronglyMeasurable.integral_kernel_prod_right'
    (κ := κR)).measurable

theorem rclip_meas (Rmax : ℝ) (κR : Kernel (σ × α) ℝ) [IsSFiniteKernel κR] :
    Measurable (rclip Rmax κR) :=
  measurable_const.max (measurable_const.min (rbar_meas κR))

theorem rclip_mem {Rmax : ℝ} (hR : 0 ≤ Rmax) (κR : Kernel (σ × α) ℝ) (x : σ × α) :
    0 ≤ rclip Rmax κR x ∧ rclip Rmax κR x ≤ Rmax :=
  clipR_mem hR (rbar κR x)

theorem rclip_abs {Rmax : ℝ} (hR : 0 ≤ Rmax) (κR : Kernel (σ × α) ℝ) (x : σ × α) :
    |rclip Rmax κR x| ≤ Rmax := by
  rw [abs_of_nonneg (rclip_mem hR κR x).1]; exact (rclip_mem hR κR x).2

theorem densM_isProb {β : Type*} [MeasurableSpace β] {ref : Measure β} {f : β → ℝ}
    (hnn : ∀ x, 0 ≤ f x) (h1 : ∫ x, f x ∂ref = 1) : IsProbabilityMeasure (densM ref f) := by
  constructor
  rw [densM, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
  have hi : Integrable f ref := Integrable.of_integral_ne_zero (by rw [h1]; exact one_ne_zero)
  rw [← ofReal_integral_eq_lintegral_ofReal hi (Filter.Eventually.of_forall hnn), h1,
    ENNReal.ofReal_one]

instance polK_isSFinite (refA : Measure α) [SFinite refA] (p : σ → α → ℝ) :
    IsSFiniteKernel (polK refA p) := by
  rw [polK_eq]
  exact Kernel.IsSFiniteKernel.withDensity _ (fun _ _ => ENNReal.ofReal_ne_top)

theorem polK_meas {p : σ → α → ℝ} (hp : Measurable (Function.uncurry p)) :
    Measurable (Function.uncurry fun s a => ENNReal.ofReal (p s a)) :=
  ENNReal.measurable_ofReal.comp hp

theorem polK_apply {refA : Measure α} [SFinite refA] {p : σ → α → ℝ}
    (hp : Measurable (Function.uncurry p)) (s : σ) :
    polK refA p s = refA.withDensity fun a => ENNReal.ofReal (p s a) := by
  rw [polK_eq, Kernel.withDensity_apply _ (polK_meas hp), Kernel.const_apply]

theorem polK_isMarkov {refA : Measure α} [SFinite refA] {p : σ → α → ℝ}
    (hp : Measurable (Function.uncurry p)) (hnn : ∀ s a, 0 ≤ p s a)
    (h1 : ∀ s, ∫ a, p s a ∂refA = 1) : IsMarkovKernel (polK refA p) := by
  refine ⟨fun s => ?_⟩
  rw [polK_apply hp s]
  exact densM_isProb (ref := refA) (f := p s) (hnn s) (h1 s)

theorem polK_lintegral {refA : Measure α} [SFinite refA] {p : σ → α → ℝ}
    (hp : Measurable (Function.uncurry p)) (s : σ) {g : α → ℝ≥0∞} (hg : Measurable g) :
    ∫⁻ a, g a ∂(polK refA p s) = ∫⁻ a, ENNReal.ofReal (p s a) * g a ∂refA := by
  rw [polK_eq, Kernel.lintegral_withDensity _ (polK_meas hp) s hg, Kernel.const_apply]

end Model

/-- **The law hypotheses of Theorem 3** (Kallus and Uehara, *Efficiently breaking the curse of
horizon in off-policy evaluation with double reinforcement learning*, Operations Research 2022,
arXiv:1909.05850v6), each mapped to the source. The observation is one transition
`O = (S, A, R, S')`; `γ`, the evaluation policy `π_e` (density `pe`) and the initial law
`p^{(0)}_{π_e}` (density `ν0`) are KNOWN and fixed. `M_3` is the model of Definition 3:
`p(s) π_b(a | s) p(r | s, a) p(s' | s, a)` with `s' ⟂ r | (s, a)`.

The overlap fields are the overlap bounds (a): `w ≤ C_w` (OR 2022, Theorems 6 and 10), stated as
the measure inequality `p^{(∞)}_{π_e,γ} ≤ C_w · p^{(0)}_{π_b}` (no division, no density of the
occupancy assumed), and `η ≤ C_η` (JMLR 2020, Assumption 1), stated as `pe ≤ C_η · pb`.

No field mentions an influence function, a candidate, efficiency or a tangent space. -/
structure DiscountedOPELaw {Ω : Type*} {m₀ : MeasurableSpace Ω} (P : Measure[m₀] Ω)
    {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]
    (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) (S' : Ω → σ)
    (refS : Measure σ) (refA : Measure α) (refR : Measure ℝ)
    (γ Rmax : ℝ) (ν0 : σ → ℝ) (pe : σ → α → ℝ) (fS : σ → ℝ) (pb : σ → α → ℝ)
    (κR : Kernel (σ × α) ℝ) (κS : Kernel (σ × α) σ) : Prop where
  /-- p. 5: "a given discount factor γ ∈ [0, 1)". -/
  gamma_mem : 0 ≤ γ ∧ γ < 1
  /-- p. 4: "reward space R ⊂ [0, R_max]" (rewards in `[0, R_max]`, almost surely). -/
  reward_bdd : ∀ᵐ ω ∂P, 0 ≤ R ω ∧ R ω ≤ Rmax
  /-- p. 5: the known initial distribution `p^{(0)}_{π_e}`, a density w.r.t. `refS`. -/
  nu0_dens : Measurable ν0 ∧ (∀ s, 0 ≤ ν0 s) ∧ ∫ s, ν0 s ∂refS = 1
  /-- p. 5: the known evaluation policy `π_e(a | s)`, a conditional density w.r.t. `refA`. -/
  pe_dens : Measurable (Function.uncurry pe) ∧ ∀ s, (∀ a, 0 ≤ pe s a) ∧ ∫ a, pe s a ∂refA = 1
  /-- The observation `(s, a, r, s')` is a random variable. -/
  obs_meas : Measurable S ∧ Measurable A ∧ Measurable R ∧ Measurable S'
  /-- Def. 3: `s` has a density `fS` (`p^{(0)}_{π_b}`) w.r.t. its base measure `refS`. -/
  fS_meas : Measurable fS
  /-- Def. 3: `π_b(a | s)` is a conditional density w.r.t. `refA`. -/
  pb_dens : Measurable (Function.uncurry pb) ∧ ∀ s, ∫ a, pb s a ∂refA = 1
  /-- Def. 3 / p. 53: the law of `(s, a, r, s')` is `p(s) π_b(a | s) p(r | s, a) p(s' | s, a)`:
  given `(s, a)`, `r` and `s'` are independent ("the distribution of s′ is independent of r given
  s, a"), with conditional laws `κR`, `κS`. -/
  law : P.map (fun ω => ((S ω, A ω), (R ω, S' ω)))
    = (densM refS fS ⊗ₘ polK refA pb) ⊗ₘ (κR ×ₖ κS)
  /-- `p(r | s, a)` and `p(s' | s, a)` are conditional distributions. -/
  markov : IsMarkovKernel κR ∧ IsMarkovKernel κS
  /-- Def. 3: the conditional distribution of `r` has a density w.r.t. its base measure. -/
  kR_ac : ∀ x, κR x ≪ refR
  /-- Def. 3: the conditional distribution of `s'` has a density w.r.t. its base measure. -/
  kS_ac : ∀ x, κS x ≪ refS
  /-- Def. 3: "the base measure is absolutely continuous wrt the distribution of s". -/
  base_ac : refS ≪ densM refS fS
  /-- p. 53: `M_3 = {p(o) = p(s)p(a | s)p(r | s, a)p(s′ | s, a) : p(s)p(a | s) > 0}`. -/
  pos : (∀ s, 0 < fS s) ∧ ∀ s a, 0 < pb s a
  /-- the overlap bounds (a); OR 2022 Theorems 6 (6a) and 10: `w ≤ C_w`, written without division
  as `p^{(∞)}_{π_e,γ} ≤ C_w · p^{(0)}_{π_b}` (the occupancy is DEFINED from `γ, ν0, π_e, p(s'|s,a)`). -/
  w_bdd : ∃ Cw : ℝ,
    occState γ (densM refS ν0) (polK refA pe) κS ≤ ENNReal.ofReal Cw • densM refS fS
  /-- the overlap bounds (a); JMLR 2020 Assumption 1: `η = π_e/π_b ≤ C_η`, without division. -/
  eta_bdd : ∃ Cη : ℝ, ∀ s a, pe s a ≤ Cη * pb s a

/-! ## §D The objects of Theorem 3, all DEFINED from the law's primitives -/

section Objects

variable {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]

/-- `w(s) = p^{(∞)}_{π_e,γ}(s)/p^{(0)}_{π_b}(s)`: the Radon–Nikodym derivative of the normalised
discounted occupancy with respect to the data state law. -/
noncomputable def wfun (γ : ℝ) (refS : Measure σ) (refA : Measure α) (ν0 : σ → ℝ)
    (pe : σ → α → ℝ) (fS : σ → ℝ) (κS : Kernel (σ × α) σ) (s : σ) : ℝ :=
  ((occState γ (densM refS ν0) (polK refA pe) κS).rnDeriv (densM refS fS) s).toReal

/-- `η(s, a) = π_e(a | s)/π_b(a | s)`. -/
noncomputable def etaf (pe pb : σ → α → ℝ) (s : σ) (a : α) : ℝ := pe s a / pb s a

/-- `q`: the value fixed point under `π_e` with the (clipped) mean reward. -/
noncomputable def qF (γ : ℝ) (refA : Measure α) (pe : σ → α → ℝ)
    (κS : Kernel (σ × α) σ) (Rmax : ℝ) (κR : Kernel (σ × α) ℝ) : σ × α → ℝ :=
  qfun γ (polK refA pe) κS (rclip Rmax κR)

/-- `v(s) = E_{a ∼ π_e(s)}[q(s, a)]`. -/
noncomputable def vF (γ : ℝ) (refA : Measure α) (pe : σ → α → ℝ)
    (κS : Kernel (σ × α) σ) (Rmax : ℝ) (κR : Kernel (σ × α) ℝ) : σ → ℝ :=
  vfun γ (polK refA pe) κS (rclip Rmax κR)

/-- **The target** `ρ^{π_e} = (1 − γ) E_{p^{(0)}_{π_e}}[v(s₀)]` (p. 5; `rho_limit` proves it is the
paper's limit `lim_T c_T(γ) E[Σ_{t ≤ T} γ^t r_t]`). -/
noncomputable def rho (γ : ℝ) (refS : Measure σ) (refA : Measure α) (ν0 : σ → ℝ)
    (pe : σ → α → ℝ) (κS : Kernel (σ × α) σ) (Rmax : ℝ) (κR : Kernel (σ × α) ℝ) : ℝ :=
  rhoVal γ (densM refS ν0) (polK refA pe) κS (rclip Rmax κR)

theorem wfun_meas {γ : ℝ} {refS : Measure σ} {refA : Measure α} {ν0 : σ → ℝ}
    {pe : σ → α → ℝ} {fS : σ → ℝ} {κS : Kernel (σ × α) σ} :
    Measurable (wfun γ refS refA ν0 pe fS κS) :=
  (Measure.measurable_rnDeriv _ _).ennreal_toReal

theorem wfun_nonneg {γ : ℝ} {refS : Measure σ} {refA : Measure α} {ν0 : σ → ℝ}
    {pe : σ → α → ℝ} {fS : σ → ℝ} {κS : Kernel (σ × α) σ} (s : σ) :
    0 ≤ wfun γ refS refA ν0 pe fS κS s :=
  ENNReal.toReal_nonneg

end Objects

/-! ## §E Derived facts: everything the proof uses beyond the fields is DERIVED here -/

section SigmaAlgebras

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- `σ(X)`, the σ-algebra generated by a random variable. -/
@[reducible] def sigOf {β : Type*} [MeasurableSpace β] (X : Ω → β) : MeasurableSpace Ω :=
  MeasurableSpace.comap X inferInstance

theorem sigOf_le {β : Type*} [MeasurableSpace β] {X : Ω → β} (hX : Measurable X) :
    sigOf X ≤ m₀ :=
  hX.comap_le

theorem measurable_sigOf {β : Type*} [MeasurableSpace β] (X : Ω → β) :
    Measurable[sigOf X] X :=
  comap_measurable X

theorem sigOf_pair {β δ : Type*} [MeasurableSpace β] [MeasurableSpace δ] (X : Ω → β)
    (Y : Ω → δ) : sigOf (fun ω => (X ω, Y ω)) = sigOf X ⊔ sigOf Y :=
  MeasurableSpace.comap_prodMk X Y

theorem setIntegral_preimage {P : Measure[m₀] Ω} {β : Type*} [MeasurableSpace β] {X : Ω → β}
    (hX : Measurable X) (F : Ω → ℝ) {B : Set β} (hB : MeasurableSet B) :
    ∫ ω in X ⁻¹' B, F ω ∂P = ∫ ω, B.indicator 1 (X ω) * F ω ∂P := by
  rw [← integral_indicator (hX hB)]
  congr 1
  funext ω
  by_cases hω : X ω ∈ B
  · have hω' : ω ∈ X ⁻¹' B := hω
    simp [Set.indicator_of_mem hω', Set.indicator_of_mem hω]
  · have hω' : ω ∉ X ⁻¹' B := hω
    simp [hω, hω']

end SigmaAlgebras

theorem abs_indicator_one_mul_le {β : Type*} (B : Set β) (x : β) (c : ℝ) :
    |B.indicator 1 x * c| ≤ |c| := by
  by_cases hx : x ∈ B <;> simp [hx]

namespace DiscountedOPELaw

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {S' : Ω → σ}
  {refS : Measure σ} {refA : Measure α} {refR : Measure ℝ}
  {γ Rmax : ℝ} {ν0 : σ → ℝ} {pe : σ → α → ℝ} {fS : σ → ℝ} {pb : σ → α → ℝ}
  {κR : Kernel (σ × α) ℝ} {κS : Kernel (σ × α) σ}

section Basic


theorem hγ0 (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : 0 ≤ γ := h.gamma_mem.1
theorem hγ1 (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : γ < 1 := h.gamma_mem.2
theorem kR_markov (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsMarkovKernel κR := h.markov.1
theorem kS_markov (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsMarkovKernel κS := h.markov.2

theorem rclip_meas' (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : Measurable (rclip Rmax κR) := by
  haveI := h.kR_markov
  exact rclip_meas Rmax κR

theorem S_meas (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : Measurable S := h.obs_meas.1
theorem A_meas (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : Measurable A := h.obs_meas.2.1
theorem R_meas (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : Measurable R := h.obs_meas.2.2.1
theorem S'_meas (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : Measurable S' := h.obs_meas.2.2.2
theorem SA_meas (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : Measurable fun ω => (S ω, A ω) := h.S_meas.prodMk h.A_meas
theorem obs_meas' (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : Measurable fun ω => ((S ω, A ω), (R ω, S' ω)) :=
  h.SA_meas.prodMk (h.R_meas.prodMk h.S'_meas)

theorem nu0_isProb (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsProbabilityMeasure (densM refS ν0) :=
  densM_isProb h.nu0_dens.2.1 h.nu0_dens.2.2

/-- **Absolute continuity of the occupancy w.r.t. the data state law** (derived from `w ≤ C_w`). -/
theorem occ_ac (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : occState γ (densM refS ν0) (polK refA pe) κS ≪ densM refS fS := by
  obtain ⟨Cw, hCw⟩ := h.w_bdd
  refine Measure.AbsolutelyContinuous.mk fun B hB hB0 => ?_
  have h1 := (Measure.le_iff.1 hCw) B hB
  rw [Measure.smul_apply, hB0, smul_zero] at h1
  exact nonpos_iff_eq_zero.1 h1

theorem eta_meas (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : Measurable fun x : σ × α => etaf pe pb x.1 x.2 :=
  h.pe_dens.1.div h.pb_dens.1

/-- `0 ≤ η ≤ C` everywhere (derived from the positivity of `π_b` and `pe ≤ C_η pb`). -/
theorem eta_mem (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : ∃ C : ℝ, 0 ≤ C ∧ ∀ s a, 0 ≤ etaf pe pb s a ∧ etaf pe pb s a ≤ C := by
  obtain ⟨Cη, hCη⟩ := h.eta_bdd
  refine ⟨max Cη 0, le_max_right _ _, fun s a => ?_⟩
  have hpb := h.pos.2 s a
  have hpe := (h.pe_dens.2 s).1 a
  refine ⟨div_nonneg hpe hpb.le, ?_⟩
  rw [etaf, div_le_iff₀ hpb]
  exact (hCη s a).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hpb.le)

theorem W_meas (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : Measurable fun x : σ × α =>
    wfun γ refS refA ν0 pe fS κS x.1 * etaf pe pb x.1 x.2 :=
  (wfun_meas.comp measurable_fst).mul h.eta_meas

theorem W_nonneg (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (x : σ × α) : 0 ≤ wfun γ refS refA ν0 pe fS κS x.1 * etaf pe pb x.1 x.2 := by
  obtain ⟨Cη, _, hCη⟩ := h.eta_mem
  exact mul_nonneg (wfun_nonneg _) (hCη _ _).1

section Prob

variable [IsProbabilityMeasure P]

theorem Rmax_nonneg (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : 0 ≤ Rmax := by
  obtain ⟨ω, hω⟩ := h.reward_bdd.exists
  exact hω.1.trans hω.2

theorem L_isProb (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsProbabilityMeasure ((densM refS fS ⊗ₘ polK refA pb) ⊗ₘ (κR ×ₖ κS)) := by
  rw [← h.law]
  exact Measure.isProbabilityMeasure_map h.obs_meas'.aemeasurable

/-- The data state law is s-finite (derived from the law: otherwise the factorised law is `0`). -/
theorem muS_sfinite (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : SFinite (densM refS fS) := by
  by_contra hns
  have h0 : densM refS fS ⊗ₘ polK refA pb = 0 := Measure.compProd_of_not_sfinite _ _ hns
  have h1 := h.L_isProb.measure_univ
  rw [h0] at h1
  simp at h1

/-- The action reference measure is s-finite (derived from the law: otherwise the policy kernels
are `0` and the factorised law is `0`). -/
theorem refA_sfinite (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : SFinite refA := by
  by_contra hns
  have h0 : polK refA pb = 0 := by
    unfold polK
    rw [dif_neg hns]
  have h1 := h.L_isProb.measure_univ
  rw [h0] at h1
  simp at h1

theorem pe_markov (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsMarkovKernel (polK refA pe) := by
  haveI := h.refA_sfinite
  exact polK_isMarkov h.pe_dens.1 (fun s a => (h.pe_dens.2 s).1 a) (fun s => (h.pe_dens.2 s).2)

theorem pb_markov (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsMarkovKernel (polK refA pb) := by
  haveI := h.refA_sfinite
  exact polK_isMarkov h.pb_dens.1 (fun s a => (h.pos.2 s a).le) h.pb_dens.2

/-- **The occupancy `p^{(∞)}_{π_e,γ}` is a probability measure** (derived). -/
theorem occS_isProb (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsProbabilityMeasure (occState γ (densM refS ν0) (polK refA pe) κS) := by
  haveI := h.nu0_isProb; haveI := h.pe_markov; haveI := h.kS_markov
  exact occState_isProb h.hγ0 h.hγ1

theorem occSA_isProb' (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsProbabilityMeasure (occSA γ (densM refS ν0) (polK refA pe) κS) := by
  haveI := h.nu0_isProb; haveI := h.pe_markov; haveI := h.kS_markov
  exact occSA_isProb h.hγ0 h.hγ1

/-- **The occupancy's flow (fixed-point) equation** for the model's primitives (derived):
`p^{(∞)} = (1 − γ) ν0 + γ ∫ p(· | s, a) d_e(ds, da)`. -/
theorem occ_flow (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : occState γ (densM refS ν0) (polK refA pe) κS
    = ENNReal.ofReal (1 - γ) • densM refS ν0
      + ENNReal.ofReal γ • (κS ∘ₘ occSA γ (densM refS ν0) (polK refA pe) κS) := by
  haveI := h.nu0_isProb; haveI := h.pe_markov; haveI := h.kS_markov
  exact occState_flow h.hγ0

/-- `0 ≤ q ≤ R_max/(1 − γ)` everywhere (derived). -/
theorem qF_mem (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (hR : 0 ≤ Rmax) (x : σ × α) :
    0 ≤ qF γ refA pe κS Rmax κR x ∧ qF γ refA pe κS Rmax κR x ≤ Rmax / (1 - γ) := by
  haveI := h.pe_markov; haveI := h.kS_markov
  exact qfun_mem h.hγ0 h.hγ1 h.rclip_meas' (rclip_mem hR κR) x

/-- `0 ≤ v ≤ R_max/(1 − γ)` everywhere (derived). -/
theorem vF_mem (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (hR : 0 ≤ Rmax) (s : σ) :
    0 ≤ vF γ refA pe κS Rmax κR s ∧ vF γ refA pe κS Rmax κR s ≤ Rmax / (1 - γ) := by
  haveI := h.pe_markov; haveI := h.kS_markov
  exact vfun_mem h.hγ0 h.hγ1 h.rclip_meas' (rclip_mem hR κR) s

theorem qF_meas (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (hR : 0 ≤ Rmax) : Measurable (qF γ refA pe κS Rmax κR) := by
  haveI := h.pe_markov; haveI := h.kS_markov
  exact qfun_meas h.hγ0 h.hγ1 h.rclip_meas' (rclip_abs hR κR)

theorem vF_meas (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (hR : 0 ≤ Rmax) : Measurable (vF γ refA pe κS Rmax κR) := by
  haveI := h.pe_markov; haveI := h.kS_markov
  exact vfun_meas h.hγ0 h.hγ1 h.rclip_meas' (rclip_abs hR κR)

theorem vF_abs (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (hR : 0 ≤ Rmax) (s : σ) : |vF γ refA pe κS Rmax κR s| ≤ Rmax / (1 - γ) := by
  rw [abs_of_nonneg (h.vF_mem hR s).1]; exact (h.vF_mem hR s).2

theorem qF_abs (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (hR : 0 ≤ Rmax) (x : σ × α) : |qF γ refA pe κS Rmax κR x| ≤ Rmax / (1 - γ) := by
  rw [abs_of_nonneg (h.qF_mem hR x).1]; exact (h.qF_mem hR x).2

/-- **The Bellman equation `q = r̄ + γ P^{π_e} v`** (with the clipped mean reward; everywhere). -/
theorem qF_bellman (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (hR : 0 ≤ Rmax) (x : σ × α) :
    qF γ refA pe κS Rmax κR x
      = rclip Rmax κR x + γ * ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS x) := by
  haveI := h.pe_markov; haveI := h.kS_markov
  exact qfun_bellman h.hγ0 h.hγ1 h.rclip_meas' (rclip_abs hR κR) x

/-- **Uniqueness of the bounded fixed point** (derived). -/
theorem qF_unique (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (hR : 0 ≤ Rmax) {q' : σ × α → ℝ} (hq'm : Measurable q') {B : ℝ}
    (hq'B : ∀ x, |q' x| ≤ B)
    (hq' : ∀ x, q' x = rclip Rmax κR x + γ * Kop (polK refA pe) κS q' x) :
    q' = qF γ refA pe κS Rmax κR := by
  haveI := h.pe_markov; haveI := h.kS_markov
  exact qfun_unique h.hγ0 h.hγ1 h.rclip_meas' (rclip_abs hR κR) hq'm hq'B hq'

theorem muSA_isProb (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsProbabilityMeasure (densM refS fS ⊗ₘ polK refA pb) := by
  haveI := h.kR_markov; haveI := h.kS_markov; haveI := h.L_isProb
  constructor
  have h1 := measure_univ (μ := (densM refS fS ⊗ₘ polK refA pb) ⊗ₘ (κR ×ₖ κS))
  rwa [Measure.compProd_apply_univ] at h1

theorem muS_isProb (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsProbabilityMeasure (densM refS fS) := by
  haveI := h.pb_markov; haveI := h.muSA_isProb; haveI := h.muS_sfinite
  constructor
  have h1 := measure_univ (μ := densM refS fS ⊗ₘ polK refA pb)
  rwa [Measure.compProd_apply_univ] at h1

theorem map_SA (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : P.map (fun ω => (S ω, A ω)) = densM refS fS ⊗ₘ polK refA pb := by
  haveI := h.kR_markov; haveI := h.kS_markov
  have e : (fun ω => (S ω, A ω)) = Prod.fst ∘ (fun ω => ((S ω, A ω), (R ω, S' ω))) := rfl
  rw [e, ← Measure.map_map measurable_fst h.obs_meas', h.law]
  exact Measure.fst_compProd _ _

theorem map_S (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : P.map S = densM refS fS := by
  haveI := h.pb_markov; haveI := h.muS_isProb
  have e : S = Prod.fst ∘ (fun ω => (S ω, A ω)) := rfl
  rw [e, ← Measure.map_map measurable_fst h.SA_meas, h.map_SA]
  exact Measure.fst_compProd _ _

theorem ae_SA (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {p : σ × α → Prop} (hp : ∀ᵐ x ∂(densM refS fS ⊗ₘ polK refA pb), p x) :
    ∀ᵐ ω ∂P, p (S ω, A ω) :=
  ae_of_ae_map h.SA_meas.aemeasurable (by rw [h.map_SA]; exact hp)

theorem ae_S (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {p : σ → Prop} (hp : ∀ᵐ s ∂(densM refS fS), p s) : ∀ᵐ ω ∂P, p (S ω) :=
  ae_of_ae_map h.S_meas.aemeasurable (by rw [h.map_S]; exact hp)

/-- **The reward bound in kernel form** (derived from `R ∈ [0, R_max]` a.s. and the law). -/
theorem kR_support (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    ∀ᵐ x ∂(densM refS fS ⊗ₘ polK refA pb), ∀ᵐ y ∂(κR x), 0 ≤ y ∧ y ≤ Rmax := by
  haveI := h.kR_markov; haveI := h.kS_markov
  have hm : Measurable fun z : (σ × α) × (ℝ × σ) => z.2.1 := measurable_fst.comp measurable_snd
  have hmeas : MeasurableSet {z : (σ × α) × (ℝ × σ) | 0 ≤ z.2.1 ∧ z.2.1 ≤ Rmax} :=
    (measurableSet_le measurable_const hm).inter (measurableSet_le hm measurable_const)
  have h1 : ∀ᵐ z ∂(P.map fun ω => ((S ω, A ω), (R ω, S' ω))), 0 ≤ z.2.1 ∧ z.2.1 ≤ Rmax :=
    (ae_map_iff h.obs_meas'.aemeasurable hmeas).2 h.reward_bdd
  rw [h.law, Measure.ae_compProd_iff hmeas] at h1
  filter_upwards [h1] with x hx
  rw [Kernel.prod_apply] at hx
  have h2 := Measure.ae_ae_of_ae_prod hx
  filter_upwards [h2] with y hy
  obtain ⟨_, hh⟩ := hy.exists
  exact hh

/-- `0 ≤ r̄ ≤ R_max` almost everywhere (derived). -/
theorem rbar_mem (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    ∀ᵐ x ∂(densM refS fS ⊗ₘ polK refA pb), 0 ≤ rbar κR x ∧ rbar κR x ≤ Rmax := by
  haveI := h.kR_markov
  filter_upwards [h.kR_support] with x hx
  have hi : Integrable (fun y : ℝ => y) (κR x) :=
    Integrable.of_bound aestronglyMeasurable_id Rmax
      (hx.mono fun y hy => by rw [Real.norm_eq_abs, abs_of_nonneg hy.1]; exact hy.2)
  refine ⟨integral_nonneg_of_ae (hx.mono fun y hy => hy.1), ?_⟩
  calc rbar κR x = ∫ y, y ∂(κR x) := rfl
    _ ≤ ∫ _y, Rmax ∂(κR x) := integral_mono_ae hi (integrable_const _) (hx.mono fun y hy => hy.2)
    _ = Rmax := by simp

theorem rclip_ae_eq (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    ∀ᵐ x ∂(densM refS fS ⊗ₘ polK refA pb), rclip Rmax κR x = rbar κR x := by
  filter_upwards [h.rbar_mem] with x hx
  exact clipR_of_mem hx

/-- **The master identity**: the mean of a bounded measurable function of the observation,
computed through the factorised law (`s'` and `r` integrated separately given `(s, a)`). -/
theorem integral_obs (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {H : (σ × α) × (ℝ × σ) → ℝ} (hH : Measurable H) {M : ℝ}
    (hM : ∀ z, |H z| ≤ M) :
    ∫ ω, H ((S ω, A ω), (R ω, S' ω)) ∂P
      = ∫ x, ∫ y, ∫ s', H (x, (y, s')) ∂(κS x) ∂(κR x) ∂(densM refS fS ⊗ₘ polK refA pb) := by
  haveI := h.kR_markov; haveI := h.kS_markov; haveI := h.L_isProb; haveI := h.muSA_isProb
  rw [← integral_map h.obs_meas'.aemeasurable hH.aestronglyMeasurable, h.law,
    Measure.integral_compProd (integrable_of_bdd hH hM)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  have hi : Integrable (fun y : ℝ × σ => H (x, y)) ((κR x).prod (κS x)) :=
    integrable_of_bdd (hH.comp measurable_prodMk_left) (fun y => hM _)
  show ∫ y, H (x, y) ∂((κR ×ₖ κS) x) = ∫ y, ∫ s', H (x, (y, s')) ∂(κS x) ∂(κR x)
  rw [Kernel.prod_apply, integral_prod _ hi]

/-- Conditional expectations given `σ(S, A)` computed through the law. -/
theorem condExp_obs_SA (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {H : (σ × α) × (ℝ × σ) → ℝ} (hH : Measurable H) {M : ℝ}
    (hM : ∀ z, |H z| ≤ M) {g : σ × α → ℝ} (hg : Measurable g) {N : ℝ} (hN : ∀ x, |g x| ≤ N)
    (hHg : ∀ᵐ x ∂(densM refS fS ⊗ₘ polK refA pb),
      ∫ y, ∫ s', H (x, (y, s')) ∂(κS x) ∂(κR x) = g x) :
    P[fun ω => H ((S ω, A ω), (R ω, S' ω)) | sigOf (fun ω => (S ω, A ω))]
      =ᵐ[P] fun ω => g (S ω, A ω) := by
  haveI := h.kR_markov; haveI := h.kS_markov; haveI := h.muSA_isProb
  have hm : sigOf (fun ω => (S ω, A ω)) ≤ m₀ := sigOf_le h.SA_meas
  have hHi : Integrable (fun ω => H ((S ω, A ω), (R ω, S' ω))) P :=
    integrable_of_bdd (hH.comp h.obs_meas') (fun ω => hM _)
  have hgsm : StronglyMeasurable[sigOf (fun ω => (S ω, A ω))] (fun ω => g (S ω, A ω)) :=
    (hg.comp (measurable_sigOf _)).stronglyMeasurable
  have hgi : Integrable (fun ω => g (S ω, A ω)) P := integrable_of_bdd (hg.comp h.SA_meas) (fun ω => hN _)
  refine (ae_eq_condExp_of_forall_setIntegral_eq hm hHi (fun s _ _ => hgi.integrableOn)
    (fun s hs _ => ?_) hgsm.aestronglyMeasurable).symm
  obtain ⟨B, hB, rfl⟩ := MeasurableSpace.measurableSet_comap.1 hs
  rw [setIntegral_preimage h.SA_meas _ hB, setIntegral_preimage h.SA_meas _ hB]
  have hIm : Measurable fun z : (σ × α) × (ℝ × σ) => B.indicator (1 : σ × α → ℝ) z.1 :=
    (measurable_one.indicator hB).comp measurable_fst
  have e1 : ∫ ω, B.indicator 1 (S ω, A ω) * g (S ω, A ω) ∂P
      = ∫ x, ∫ y, ∫ s', B.indicator 1 x * g x ∂(κS x) ∂(κR x)
          ∂(densM refS fS ⊗ₘ polK refA pb) :=
    h.integral_obs (H := fun z => B.indicator 1 z.1 * g z.1) (hIm.mul (hg.comp measurable_fst))
      (M := N) (fun z => (abs_indicator_one_mul_le B z.1 (g z.1)).trans (hN z.1))
  have e2 : ∫ ω, B.indicator 1 (S ω, A ω) * H ((S ω, A ω), (R ω, S' ω)) ∂P
      = ∫ x, ∫ y, ∫ s', B.indicator 1 x * H (x, (y, s')) ∂(κS x) ∂(κR x)
          ∂(densM refS fS ⊗ₘ polK refA pb) :=
    h.integral_obs (H := fun z => B.indicator 1 z.1 * H z) (hIm.mul hH)
      (M := M) (fun z => (abs_indicator_one_mul_le B z.1 (H z)).trans (hM z))
  rw [e1, e2]
  refine integral_congr_ae ?_
  filter_upwards [hHg] with x hx
  have c1 : ∫ y, ∫ s', B.indicator 1 x * H (x, (y, s')) ∂(κS x) ∂(κR x)
      = B.indicator 1 x * ∫ y, ∫ s', H (x, (y, s')) ∂(κS x) ∂(κR x) := by
    rw [← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
    exact integral_const_mul _ _
  rw [c1, hx]
  simp

/-- Conditional expectations given `σ((S, A), R)` computed through the law. -/
theorem condExp_obs_SAR (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {H : (σ × α) × (ℝ × σ) → ℝ} (hH : Measurable H) {M : ℝ}
    (hM : ∀ z, |H z| ≤ M) {g : (σ × α) × ℝ → ℝ} (hg : Measurable g) {N : ℝ}
    (hN : ∀ z, |g z| ≤ N) (hHg : ∀ x y, ∫ s', H (x, (y, s')) ∂(κS x) = g (x, y)) :
    P[fun ω => H ((S ω, A ω), (R ω, S' ω)) | sigOf (fun ω => ((S ω, A ω), R ω))]
      =ᵐ[P] fun ω => g ((S ω, A ω), R ω) := by
  haveI := h.kR_markov; haveI := h.kS_markov; haveI := h.muSA_isProb
  have hX : Measurable fun ω => ((S ω, A ω), R ω) := h.SA_meas.prodMk h.R_meas
  have hm : sigOf (fun ω => ((S ω, A ω), R ω)) ≤ m₀ := sigOf_le hX
  have hHi : Integrable (fun ω => H ((S ω, A ω), (R ω, S' ω))) P :=
    integrable_of_bdd (hH.comp h.obs_meas') (fun ω => hM _)
  have hgsm : StronglyMeasurable[sigOf (fun ω => ((S ω, A ω), R ω))]
      (fun ω => g ((S ω, A ω), R ω)) :=
    (hg.comp (measurable_sigOf _)).stronglyMeasurable
  have hgi : Integrable (fun ω => g ((S ω, A ω), R ω)) P := integrable_of_bdd (hg.comp hX) (fun ω => hN _)
  refine (ae_eq_condExp_of_forall_setIntegral_eq hm hHi (fun s _ _ => hgi.integrableOn)
    (fun s hs _ => ?_) hgsm.aestronglyMeasurable).symm
  obtain ⟨D, hD, rfl⟩ := MeasurableSpace.measurableSet_comap.1 hs
  rw [setIntegral_preimage hX _ hD, setIntegral_preimage hX _ hD]
  have hp : Measurable fun z : (σ × α) × (ℝ × σ) => (z.1, z.2.1) :=
    measurable_fst.prodMk (measurable_fst.comp measurable_snd)
  have hIm : Measurable fun z : (σ × α) × (ℝ × σ) =>
      D.indicator (1 : (σ × α) × ℝ → ℝ) (z.1, z.2.1) :=
    (measurable_one.indicator hD).comp hp
  have e1 : ∫ ω, D.indicator 1 ((S ω, A ω), R ω) * g ((S ω, A ω), R ω) ∂P
      = ∫ x, ∫ y, ∫ s', D.indicator 1 (x, y) * g (x, y) ∂(κS x) ∂(κR x)
          ∂(densM refS fS ⊗ₘ polK refA pb) :=
    h.integral_obs (H := fun z => D.indicator 1 (z.1, z.2.1) * g (z.1, z.2.1))
      (hIm.mul (hg.comp hp)) (M := N)
      (fun z => (abs_indicator_one_mul_le D _ _).trans (hN _))
  have e2 : ∫ ω, D.indicator 1 ((S ω, A ω), R ω) * H ((S ω, A ω), (R ω, S' ω)) ∂P
      = ∫ x, ∫ y, ∫ s', D.indicator 1 (x, y) * H (x, (y, s')) ∂(κS x) ∂(κR x)
          ∂(densM refS fS ⊗ₘ polK refA pb) :=
    h.integral_obs (H := fun z => D.indicator 1 (z.1, z.2.1) * H z) (hIm.mul hH) (M := M)
      (fun z => (abs_indicator_one_mul_le D _ _).trans (hM z))
  rw [e1, e2]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
  show ∫ _s', D.indicator 1 (x, y) * g (x, y) ∂(κS x)
    = ∫ s', D.indicator 1 (x, y) * H (x, (y, s')) ∂(κS x)
  rw [integral_const_mul, integral_const_mul, hHg x y]
  simp

/-- **`E[R | s, a] = r̄(s, a)`** (derived from the law; the clipped version of `r̄`). -/
theorem condExp_R (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    P[R | sigOf (fun ω => (S ω, A ω))] =ᵐ[P] fun ω => rclip Rmax κR (S ω, A ω) := by
  haveI := h.kR_markov; haveI := h.kS_markov
  have hR := h.Rmax_nonneg
  have e : P[R | sigOf (fun ω => (S ω, A ω))]
      =ᵐ[P] P[fun ω => clipR Rmax (R ω) | sigOf (fun ω => (S ω, A ω))] :=
    condExp_congr_ae (h.reward_bdd.mono fun ω hω => (clipR_of_mem hω).symm)
  refine e.trans ?_
  have hc : ∀ y, |clipR Rmax y| ≤ Rmax := fun y => by
    rw [abs_of_nonneg (clipR_mem hR y).1]; exact (clipR_mem hR y).2
  refine h.condExp_obs_SA (H := fun z => clipR Rmax z.2.1)
    ((clipR_meas Rmax).comp (measurable_fst.comp measurable_snd)) (M := Rmax) (fun z => hc _)
    h.rclip_meas' (N := Rmax) (rclip_abs hR κR) ?_
  filter_upwards [h.kR_support, h.rclip_ae_eq] with x hx hx'
  show ∫ y, ∫ _s', clipR Rmax y ∂(κS x) ∂(κR x) = rclip Rmax κR x
  have hc1 : ∀ y, ∫ _s', clipR Rmax y ∂(κS x) = clipR Rmax y := fun y => by simp
  simp_rw [hc1]
  rw [hx']
  exact integral_congr_ae (hx.mono fun y hy => clipR_of_mem hy)

/-- **`E[v(S') | s, a] = (P^{π_e} q)(s, a)`** (derived from the law). -/
theorem condExp_vS' (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    P[fun ω => vF γ refA pe κS Rmax κR (S' ω) | sigOf (fun ω => (S ω, A ω))]
      =ᵐ[P] fun ω => ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS (S ω, A ω)) := by
  haveI := h.kR_markov; haveI := h.kS_markov
  have hR := h.Rmax_nonneg
  have hgm : Measurable fun x : σ × α => ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS x) :=
    (((h.vF_meas hR).comp measurable_snd).stronglyMeasurable.integral_kernel_prod_right'
      (κ := κS)).measurable
  refine h.condExp_obs_SA (H := fun z => vF γ refA pe κS Rmax κR z.2.2)
    ((h.vF_meas hR).comp (measurable_snd.comp measurable_snd)) (M := Rmax / (1 - γ))
    (fun z => h.vF_abs hR _) hgm (N := Rmax / (1 - γ))
    (fun x => abs_integral_le_of_bdd (h.vF_meas hR) (h.vF_abs hR)) ?_
  refine Filter.Eventually.of_forall fun x => ?_
  show ∫ _y, ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS x) ∂(κR x)
    = ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS x)
  simp

/-- **Definition 3's `s' ⟂ r | (s, a)`, in conditional-expectation form** (derived from the
factorised law): for every event `B` of `s'`, `P(B | s, a, r) = P(B | s, a)`. -/
theorem markov_clause (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    MarkovClause P (sigOf (fun ω => (S ω, A ω))) (sigOf (fun ω => (S ω, A ω)) ⊔ sigOf R)
      (sigOf S') := by
  haveI := h.kR_markov; haveI := h.kS_markov
  intro s hs
  obtain ⟨B, hB, rfl⟩ := MeasurableSpace.measurableSet_comap.1 hs
  have hind : ind (S' ⁻¹' B) = fun ω => B.indicator (1 : σ → ℝ) (S' ω) := by
    funext ω
    by_cases hω : S' ω ∈ B
    · have hω' : ω ∈ S' ⁻¹' B := hω
      simp [ind, Set.indicator_of_mem hω', Set.indicator_of_mem hω]
    · have hω' : ω ∉ S' ⁻¹' B := hω
      simp [ind, hω, hω']
  have hHm : Measurable fun z : (σ × α) × (ℝ × σ) => B.indicator (1 : σ → ℝ) z.2.2 :=
    (measurable_one.indicator hB).comp (measurable_snd.comp measurable_snd)
  have hHb : ∀ z : (σ × α) × (ℝ × σ), |B.indicator (1 : σ → ℝ) z.2.2| ≤ 1 := fun z => by
    by_cases hz : z.2.2 ∈ B <;> simp [hz]
  have hgm : Measurable fun x : σ × α => (κS x B).toReal := (κS.measurable_coe hB).ennreal_toReal
  have hgb : ∀ x : σ × α, |(κS x B).toReal| ≤ 1 := fun x => by
    rw [abs_of_nonneg ENNReal.toReal_nonneg]
    exact ENNReal.toReal_le_of_le_ofReal zero_le_one (prob_le_one.trans ENNReal.ofReal_one.ge)
  have hint : ∀ x : σ × α, ∫ s', B.indicator (1 : σ → ℝ) s' ∂(κS x) = (κS x B).toReal := by
    intro x
    rw [integral_indicator_one hB]
    rfl
  have hSAR : P[ind (S' ⁻¹' B) | sigOf (fun ω => (S ω, A ω)) ⊔ sigOf R]
      =ᵐ[P] fun ω => (κS (S ω, A ω) B).toReal := by
    rw [← sigOf_pair, hind]
    exact h.condExp_obs_SAR (H := fun z => B.indicator (1 : σ → ℝ) z.2.2) hHm (M := 1) hHb
      (g := fun z => (κS z.1 B).toReal) (hgm.comp measurable_fst) (N := 1) (fun z => hgb z.1)
      (fun x y => hint x)
  have hSA : P[ind (S' ⁻¹' B) | sigOf (fun ω => (S ω, A ω))]
      =ᵐ[P] fun ω => (κS (S ω, A ω) B).toReal := by
    rw [hind]
    refine h.condExp_obs_SA (H := fun z => B.indicator (1 : σ → ℝ) z.2.2) hHm (M := 1) hHb
      hgm (N := 1) hgb (Filter.Eventually.of_forall fun x => ?_)
    show ∫ _y, ∫ s', B.indicator (1 : σ → ℝ) s' ∂(κS x) ∂(κR x) = (κS x B).toReal
    rw [hint x]
    simp
  exact hSAR.trans hSA.symm

end Prob

end Basic

end DiscountedOPELaw

/-! ## §F The occupancy against the data: `w`, the Radon–Nikodym identity, `ρ = E[wηr]`,
Lemma 1's adjoint identity and Kallus and Uehara's limit definition of `ρ` -/

namespace DiscountedOPELaw

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {S' : Ω → σ}
  {refS : Measure σ} {refA : Measure α} {refR : Measure ℝ}
  {γ Rmax : ℝ} {ν0 : σ → ℝ} {pe : σ → α → ℝ} {fS : σ → ℝ} {pb : σ → α → ℝ}
  {κR : Kernel (σ × α) ℝ} {κS : Kernel (σ × α) σ}

section Occ

variable [IsProbabilityMeasure P]

/-- **`w ≤ C` almost everywhere** (derived from the measure inequality `w_bdd`). -/
theorem w_ae_bdd (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᵐ s ∂(densM refS fS), wfun γ refS refA ν0 pe fS κS s ≤ C := by
  obtain ⟨Cw, hCw⟩ := h.w_bdd
  haveI := h.muS_isProb; haveI := h.occS_isProb
  refine ⟨max Cw 0, le_max_right _ _, ?_⟩
  have hle : ∀ᵐ s ∂(densM refS fS),
      (occState γ (densM refS ν0) (polK refA pe) κS).rnDeriv (densM refS fS) s
        ≤ ENNReal.ofReal (max Cw 0) := by
    refine ae_le_of_forall_setLIntegral_le_of_sigmaFinite (Measure.measurable_rnDeriv _ _)
      (fun B hB _ => ?_)
    rw [Measure.setLIntegral_rnDeriv h.occ_ac, setLIntegral_const]
    calc occState γ (densM refS ν0) (polK refA pe) κS B
        ≤ (ENNReal.ofReal Cw • densM refS fS) B := (Measure.le_iff.1 hCw) B hB
      _ = ENNReal.ofReal Cw * densM refS fS B := by rw [Measure.smul_apply, smul_eq_mul]
      _ ≤ ENNReal.ofReal (max Cw 0) * densM refS fS B :=
          mul_le_mul_of_nonneg_right (ENNReal.ofReal_le_ofReal (le_max_left _ _)) (zero_le _)
  filter_upwards [hle] with s hs
  exact ENNReal.toReal_le_of_le_ofReal (le_max_right _ _) hs

/-- The weight `w(S) η(S, A)` is bounded almost surely. -/
theorem W_ae_bdd (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : ∃ C : ℝ, 0 ≤ C ∧ ∀ᵐ ω ∂P,
    |wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω)| ≤ C := by
  obtain ⟨Cw, hCw0, hCw⟩ := h.w_ae_bdd
  obtain ⟨Cη, hCη0, hCη⟩ := h.eta_mem
  refine ⟨Cw * Cη, mul_nonneg hCw0 hCη0, ?_⟩
  filter_upwards [h.ae_S hCw] with ω hω
  rw [abs_mul, abs_of_nonneg (wfun_nonneg _), abs_of_nonneg (hCη _ _).1]
  exact mul_le_mul hω (hCη _ _).2 (hCη _ _).1 hCw0

/-- **The state-action occupancy has density `w(s) η(s, a)` w.r.t. the data law of `(s, a)`**:
`d_e(s, a)/f_{SA}(s, a) = w(s) η(s, a)` (the "rewriting by definitions" step, proved). -/
theorem occSA_eq_withDensity (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    occSA γ (densM refS ν0) (polK refA pe) κS
      = (densM refS fS ⊗ₘ polK refA pb).withDensity
          (fun x => ENNReal.ofReal (wfun γ refS refA ν0 pe fS κS x.1 * etaf pe pb x.1 x.2)) := by
  haveI := h.muS_isProb; haveI := h.occS_isProb; haveI := h.pe_markov; haveI := h.pb_markov
  haveI := h.refA_sfinite
  have hac := h.occ_ac
  have hGm : Measurable fun x : σ × α =>
      ENNReal.ofReal (wfun γ refS refA ν0 pe fS κS x.1 * etaf pe pb x.1 x.2) :=
    ENNReal.measurable_ofReal.comp h.W_meas
  ext B hB
  rw [withDensity_apply _ hB, ← lintegral_indicator hB,
    Measure.lintegral_compProd (hGm.indicator hB), occSA, Measure.compProd_apply hB,
    ← lintegral_rnDeriv_mul hac
      (Kernel.measurable_kernel_prodMk_left (κ := polK refA pe) hB).aemeasurable]
  refine lintegral_congr_ae ?_
  filter_upwards [Measure.rnDeriv_lt_top (occState γ (densM refS ν0) (polK refA pe) κS)
    (densM refS fS)] with s hs
  have hsec : MeasurableSet (Prod.mk s ⁻¹' B) := measurable_prodMk_left hB
  have hpem : Measurable fun a => ENNReal.ofReal (pe s a) :=
    ENNReal.measurable_ofReal.comp (h.pe_dens.1.comp measurable_prodMk_left)
  rw [polK_lintegral h.pb_dens.1 s (g := fun a => B.indicator
      (fun x : σ × α => ENNReal.ofReal (wfun γ refS refA ν0 pe fS κS x.1 * etaf pe pb x.1 x.2))
      (s, a)) ((hGm.indicator hB).comp measurable_prodMk_left),
    polK_apply h.pe_dens.1 s, withDensity_apply _ hsec, ← lintegral_indicator hsec,
    ← lintegral_const_mul _ (f := (Prod.mk s ⁻¹' B).indicator fun a => ENNReal.ofReal (pe s a))
      (hpem.indicator hsec)]
  refine lintegral_congr fun a => ?_
  by_cases hsa : (s, a) ∈ B
  · have hsa' : a ∈ Prod.mk s ⁻¹' B := hsa
    rw [Set.indicator_of_mem hsa', Set.indicator_of_mem hsa]
    have hw0 : 0 ≤ wfun γ refS refA ν0 pe fS κS s := wfun_nonneg s
    have hpb : pb s a ≠ 0 := (h.pos.2 s a).ne'
    have hrn : (occState γ (densM refS ν0) (polK refA pe) κS).rnDeriv (densM refS fS) s
        = ENNReal.ofReal (wfun γ refS refA ν0 pe fS κS s) :=
      (ENNReal.ofReal_toReal hs.ne).symm
    rw [hrn, ← ENNReal.ofReal_mul hw0, ← ENNReal.ofReal_mul (h.pos.2 s a).le]
    congr 1
    show wfun γ refS refA ν0 pe fS κS s * pe s a
      = pb s a * (wfun γ refS refA ν0 pe fS κS s * (pe s a / pb s a))
    rw [show pb s a * (wfun γ refS refA ν0 pe fS κS s * (pe s a / pb s a))
        = wfun γ refS refA ν0 pe fS κS s * (pe s a / pb s a * pb s a) by ring,
      div_mul_cancel₀ _ hpb]
  · have hsa' : a ∉ Prod.mk s ⁻¹' B := hsa
    simp [hsa, hsa']

theorem occSA_ac (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    occSA γ (densM refS ν0) (polK refA pe) κS ≪ densM refS fS ⊗ₘ polK refA pb := by
  rw [h.occSA_eq_withDensity]
  exact withDensity_absolutelyContinuous _ _

/-- **`d_e(s, a)/f_{SA}(s, a) = w(s) η(s, a)`**, the Radon–Nikodym form. -/
theorem rnDeriv_occSA (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    (fun x => ((occSA γ (densM refS ν0) (polK refA pe) κS).rnDeriv
        (densM refS fS ⊗ₘ polK refA pb) x).toReal)
      =ᵐ[densM refS fS ⊗ₘ polK refA pb]
      fun x => wfun γ refS refA ν0 pe fS κS x.1 * etaf pe pb x.1 x.2 := by
  haveI := h.muSA_isProb
  have hGm : Measurable fun x : σ × α =>
      ENNReal.ofReal (wfun γ refS refA ν0 pe fS κS x.1 * etaf pe pb x.1 x.2) :=
    ENNReal.measurable_ofReal.comp h.W_meas
  have h1 := Measure.rnDeriv_withDensity (densM refS fS ⊗ₘ polK refA pb) hGm
  rw [← h.occSA_eq_withDensity] at h1
  filter_upwards [h1] with x hx
  rw [hx, ENNReal.toReal_ofReal (h.W_nonneg x)]

/-- **`E[w(S) η(S, A) g(S, A)] = ∫ g d d_e`** for bounded measurable `g`. -/
theorem integral_occSA_eq (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {g : σ × α → ℝ} (hg : Measurable g) :
    ∫ x, g x ∂occSA γ (densM refS ν0) (polK refA pe) κS
      = ∫ ω, wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω) * g (S ω, A ω) ∂P := by
  haveI := h.muSA_isProb; haveI := h.occSA_isProb'
  have e1 : ∫ ω, wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω) * g (S ω, A ω) ∂P
      = ∫ x, wfun γ refS refA ν0 pe fS κS x.1 * etaf pe pb x.1 x.2 * g x
          ∂(densM refS fS ⊗ₘ polK refA pb) := by
    rw [← integral_map h.SA_meas.aemeasurable (h.W_meas.mul hg).aestronglyMeasurable, h.map_SA]
  rw [e1, ← integral_rnDeriv_smul h.occSA_ac]
  refine integral_congr_ae ?_
  filter_upwards [h.rnDeriv_occSA] with x hx
  rw [smul_eq_mul, hx]

/-- **`ρ^{π_e} = E[w(s) η(s, a) r]`** (p. 16), derived. -/
theorem rho_eq_E (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    rho γ refS refA ν0 pe κS Rmax κR
      = ∫ ω, wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω) * R ω ∂P := by
  haveI := h.nu0_isProb; haveI := h.pe_markov; haveI := h.kS_markov
  have hR := h.Rmax_nonneg
  obtain ⟨C, _, hC⟩ := h.W_ae_bdd
  have hm : sigOf (fun ω => (S ω, A ω)) ≤ m₀ := sigOf_le h.SA_meas
  have hWsm : StronglyMeasurable[sigOf (fun ω => (S ω, A ω))]
      (fun ω => wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω)) :=
    (h.W_meas.comp (measurable_sigOf _)).stronglyMeasurable
  have hRi : Integrable R P :=
    Integrable.of_bound h.R_meas.aestronglyMeasurable Rmax
      (h.reward_bdd.mono fun ω hω => by rw [Real.norm_eq_abs, abs_of_nonneg hω.1]; exact hω.2)
  rw [rho, rhoVal_eq_occ h.hγ0 h.hγ1 h.rclip_meas' (rclip_abs hR κR),
    h.integral_occSA_eq h.rclip_meas',
    integral_bdd_mul_condExp hm hWsm hC hRi]
  refine integral_congr_ae ?_
  filter_upwards [h.condExp_R] with ω hω
  rw [hω]

/-- **Lemma 1, Eq. (11)** (with the evaluation initial law `ν0`; the p. 23 display is a typo):
`E[γ w(s)η(s,a) f(s') − w(s) f(s)] + (1 − γ) E_{p^{(0)}_{π_e}}[f(s)] = 0` for bounded measurable
`f`. Derived. -/
theorem adjoint (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {f : σ → ℝ} (hf : Measurable f) {M : ℝ} (hM : ∀ s, |f s| ≤ M) :
    γ * ∫ ω, wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω) * f (S' ω) ∂P
      - ∫ ω, wfun γ refS refA ν0 pe fS κS (S ω) * f (S ω) ∂P
      + (1 - γ) * ∫ s, f s ∂(densM refS ν0) = 0 := by
  haveI := h.nu0_isProb; haveI := h.pe_markov; haveI := h.kS_markov; haveI := h.kR_markov
  haveI := h.muS_isProb; haveI := h.occS_isProb
  obtain ⟨C, _, hC⟩ := h.W_ae_bdd
  have hm : sigOf (fun ω => (S ω, A ω)) ≤ m₀ := sigOf_le h.SA_meas
  have hWsm : StronglyMeasurable[sigOf (fun ω => (S ω, A ω))]
      (fun ω => wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω)) :=
    (h.W_meas.comp (measurable_sigOf _)).stronglyMeasurable
  have hKf : Measurable fun x : σ × α => ∫ s', f s' ∂(κS x) :=
    ((hf.comp measurable_snd).stronglyMeasurable.integral_kernel_prod_right' (κ := κS)).measurable
  have hKfb : ∀ x : σ × α, |∫ s', f s' ∂(κS x)| ≤ M := fun x => abs_integral_le_of_bdd hf hM
  have hce : P[fun ω => f (S' ω) | sigOf (fun ω => (S ω, A ω))]
      =ᵐ[P] fun ω => ∫ s', f s' ∂(κS (S ω, A ω)) := by
    refine h.condExp_obs_SA (H := fun z => f z.2.2) (hf.comp (measurable_snd.comp measurable_snd))
      (M := M) (fun z => hM _) hKf (N := M) hKfb (Filter.Eventually.of_forall fun x => ?_)
    show ∫ _y, ∫ s', f s' ∂(κS x) ∂(κR x) = ∫ s', f s' ∂(κS x)
    simp
  have hfi : Integrable (fun ω => f (S' ω)) P := integrable_of_bdd (hf.comp h.S'_meas) (fun ω => hM _)
  -- E[w η f(S')] = ∫ (∫ f dκS) d d_e
  have e1 : ∫ ω, wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω) * f (S' ω) ∂P
      = ∫ x, ∫ s', f s' ∂(κS x) ∂occSA γ (densM refS ν0) (polK refA pe) κS := by
    rw [integral_bdd_mul_condExp hm hWsm hC hfi, h.integral_occSA_eq hKf]
    refine integral_congr_ae ?_
    filter_upwards [hce] with ω hω
    rw [hω]
  -- E[w(S) f(S)] = ∫ f d p^{(∞)}
  have e2 : ∫ ω, wfun γ refS refA ν0 pe fS κS (S ω) * f (S ω) ∂P
      = ∫ s, f s ∂occState γ (densM refS ν0) (polK refA pe) κS := by
    have i1 : ∫ ω, wfun γ refS refA ν0 pe fS κS (S ω) * f (S ω) ∂P
        = ∫ s, wfun γ refS refA ν0 pe fS κS s * f s ∂(densM refS fS) := by
      rw [← integral_map h.S_meas.aemeasurable (wfun_meas.mul hf).aestronglyMeasurable,
        h.map_S]
    rw [i1, ← integral_rnDeriv_smul h.occ_ac]
    rfl
  have e3 := integral_occState_flow (ν0 := densM refS ν0) (πE := polK refA pe) (κS := κS)
    h.hγ0 h.hγ1 hf hM
  rw [e1, e2, e3]
  ring

theorem stateLaw_ac (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (n : ℕ) :
    stateLaw (densM refS ν0) (polK refA pe) κS n ≪ refS := by
  cases n with
  | zero => exact withDensity_absolutelyContinuous _ _
  | succ n =>
    refine Measure.AbsolutelyContinuous.mk fun B hB hB0 => ?_
    show (κS ∘ₘ (stateLaw (densM refS ν0) (polK refA pe) κS n ⊗ₘ polK refA pe)) B = 0
    rw [Measure.bind_apply hB κS.measurable.aemeasurable]
    have hz : ∀ x, κS x B = 0 := fun x => h.kS_ac x hB0
    simp [hz]

theorem saLaw_ac (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (n : ℕ) :
    saLaw (densM refS ν0) (polK refA pe) κS n ≪ densM refS fS ⊗ₘ polK refA pb := by
  haveI := h.muS_isProb; haveI := h.pb_markov; haveI := h.refA_sfinite
  refine Measure.AbsolutelyContinuous.compProd ((h.stateLaw_ac n).trans h.base_ac)
    (Filter.Eventually.of_forall fun s => ?_)
  rw [polK_apply h.pe_dens.1, polK_apply h.pb_dens.1]
  refine (withDensity_absolutelyContinuous _ _).trans
    (withDensity_absolutelyContinuous'
      (ENNReal.measurable_ofReal.comp (h.pb_dens.1.comp measurable_prodMk_left)).aemeasurable
      (Filter.Eventually.of_forall fun a => (ENNReal.ofReal_pos.2 (h.pos.2 s a)).ne'))

/-- **Kallus and Uehara's definition of the target** (p. 5): `ρ^{π_e} = lim_T c_T(γ) E[Σ_{t ≤ T} γ^t r_t]`,
with `E[r_t] = E_{p^{(t)}_{π_e}}[r̄(s_t, a_t)]` (the true mean reward `r̄`). Derived; uses Definition
3's density clauses (`kS_ac`, `base_ac`) to see that every `p^{(t)}_{π_e}` is dominated by the
data law, where `r̄` is pinned down. -/
theorem rho_limit (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    Filter.Tendsto (fun T : ℕ => (∑ t ∈ Finset.range (T + 1), γ ^ t)⁻¹
        * ∑ t ∈ Finset.range (T + 1),
            γ ^ t * ∫ x, rbar κR x ∂saLaw (densM refS ν0) (polK refA pe) κS t)
      Filter.atTop (nhds (rho γ refS refA ν0 pe κS Rmax κR)) := by
  haveI := h.nu0_isProb; haveI := h.pe_markov; haveI := h.kS_markov
  have hR := h.Rmax_nonneg
  have e : ∀ t, ∫ x, rbar κR x ∂saLaw (densM refS ν0) (polK refA pe) κS t
      = ∫ x, rclip Rmax κR x ∂saLaw (densM refS ν0) (polK refA pe) κS t := fun t =>
    integral_congr_ae ((show ∀ᵐ x ∂saLaw (densM refS ν0) (polK refA pe) κS t,
        rclip Rmax κR x = rbar κR x from (h.saLaw_ac t).ae_le h.rclip_ae_eq).mono
      fun x hx => hx.symm)
  simp_rw [e]
  exact rhoVal_limit h.hγ0 h.hγ1 h.rclip_meas' (rclip_abs hR κR)

/-- **The Bellman equation with the true mean reward**, along the data:
`q(S, A) = r̄(S, A) + γ E[v(S') | S, A]` almost surely. -/
theorem bellman_ae (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : ∀ᵐ ω ∂P, qF γ refA pe κS Rmax κR (S ω, A ω)
    = rbar κR (S ω, A ω) + γ * ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS (S ω, A ω)) := by
  have hR := h.Rmax_nonneg
  filter_upwards [h.ae_SA h.rclip_ae_eq] with ω hω
  rw [h.qF_bellman hR, hω]

end Occ

end DiscountedOPELaw

/-! ## §G Geometry: the tangent blocks of `M_3` and `M_{3,b}`, `φ ∈ T₃ ⊕ T₄`, and the EIF -/

section Tangent

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
  {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]

/-- `T₁ = {f(s) : E f = 0}` — the block of the factor `p(s)`. -/
noncomputable def T1 (S : Ω → σ) : Submodule ℝ ↥(L2ZeroMean P) := Blk P ⊥ (sigOf S)

/-- `T₂ = {f(s, a) : E[f | s] = 0}` — the block of the factor `π_b(a | s)`. -/
noncomputable def T2 (S : Ω → σ) (A : Ω → α) : Submodule ℝ ↥(L2ZeroMean P) :=
  Blk P (sigOf S) (sigOf A)

/-- `T₃ = {f(s, a, s') : E[f | s, a] = 0}` — the block of the factor `p(s' | s, a)`. -/
noncomputable def T3 (S : Ω → σ) (A : Ω → α) (S' : Ω → σ) : Submodule ℝ ↥(L2ZeroMean P) :=
  Blk P (sigOf fun ω => (S ω, A ω)) (sigOf S')

/-- `T₄ = {f(s, a, r) : E[f | s, a] = 0}` — the block of the factor `p(r | s, a)`. -/
noncomputable def T4 (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) : Submodule ℝ ↥(L2ZeroMean P) :=
  Blk P (sigOf fun ω => (S ω, A ω)) (sigOf R)

/-- **The tangent space of `M_3`**, `T₁ + T₂ + T₃ + T₄` (proof of Theorem 3, p. 53), generated
from the declared factorisation `p(s) π_b(a | s) p(r | s, a) p(s' | s, a)`; never user input. -/
noncomputable def tangentM3 (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) (S' : Ω → σ) :
    Submodule ℝ ↥(L2ZeroMean P) :=
  T1 P S ⊔ T2 P S A ⊔ T3 P S A S' ⊔ T4 P S A R

/-- **The tangent space of `M_{3,b}`** (`p^{(0)}_{π_b}` and `π_b` fixed): `T₃ + T₄`. -/
noncomputable def tangentM3b (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) (S' : Ω → σ) :
    Submodule ℝ ↥(L2ZeroMean P) :=
  T3 P S A S' ⊔ T4 P S A R

theorem tangentM3b_le (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) (S' : Ω → σ) :
    tangentM3b P S A R S' ≤ tangentM3 P S A R S' :=
  sup_le (le_sup_right.trans le_sup_left) le_sup_right

theorem sigS_le_SA (S : Ω → σ) (A : Ω → α) : sigOf S ≤ sigOf fun ω => (S ω, A ω) := by
  rw [sigOf_pair]; exact le_sup_left

theorem sigSA_eq (S : Ω → σ) (A : Ω → α) : sigOf S ⊔ sigOf A = sigOf fun ω => (S ω, A ω) :=
  (sigOf_pair S A).symm

/-- **Uniqueness of the EIF**: two efficient influence functions for the same derivative on the
same tangent space are equal. -/
theorem eif_unique {T : Submodule ℝ ↥(L2ZeroMean P)} {dψ : ↥T →L[ℝ] ℝ}
    {x y : ↥(L2ZeroMean P)} :
    Pathwise.IsEfficientInfluenceFunction P T dψ x →
      Pathwise.IsEfficientInfluenceFunction P T dψ y → x = y := by
  intro hx hy
  have hd : x - y ∈ T := T.sub_mem hx.2 hy.2
  have e1 : ⟪x, x - y⟫_ℝ = dψ ⟨x - y, hd⟩ := hx.1 ⟨x - y, hd⟩
  have e2 : ⟪y, x - y⟫_ℝ = dψ ⟨x - y, hd⟩ := hy.1 ⟨x - y, hd⟩
  have e3 : ⟪x - y, x - y⟫_ℝ = ⟪x, x - y⟫_ℝ - ⟪y, x - y⟫_ℝ := inner_sub_left x y (x - y)
  have h0 : ⟪x - y, x - y⟫_ℝ = 0 := by rw [e3, e1, e2, sub_self]
  exact sub_eq_zero.1 ((inner_self_eq_zero (𝕜 := ℝ)).1 h0)

end Tangent

section CandidateDefs

variable {Ω : Type*} {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]

/-- **Theorem 3's candidate, as printed**: `φ_eff = w(s) η(s, a) (r + γ v(s') − q(s, a))`. -/
noncomputable def phiRaw (γ : ℝ) (refS : Measure σ) (refA : Measure α)
    (ν0 : σ → ℝ) (pe : σ → α → ℝ) (fS : σ → ℝ) (pb : σ → α → ℝ) (κS : Kernel (σ × α) σ)
    (Rmax : ℝ) (κR : Kernel (σ × α) ℝ) (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) (S' : Ω → σ)
    (ω : Ω) : ℝ :=
  wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω)
    * (R ω + γ * vF γ refA pe κS Rmax κR (S' ω) - qF γ refA pe κS Rmax κR (S ω, A ω))

/-- **The compiled derivative's representer** in the form the Gâteaux/IFT/adjoint passes produce:
`(d_e(s, a)/f_{SA}(s, a)) · [r − r̄(s, a) + γ (v(s') − (P v)(s, a))]`, with the occupancy density
taken as the Radon–Nikodym derivative of `d_e` w.r.t. the data law of `(s, a)`. -/
noncomputable def hRepr (γ : ℝ) (refS : Measure σ) (refA : Measure α)
    (ν0 : σ → ℝ) (pe : σ → α → ℝ) (fS : σ → ℝ) (pb : σ → α → ℝ) (κS : Kernel (σ × α) σ)
    (Rmax : ℝ) (κR : Kernel (σ × α) ℝ) (S : Ω → σ) (A : Ω → α) (R : Ω → ℝ) (S' : Ω → σ)
    (ω : Ω) : ℝ :=
  ((occSA γ (densM refS ν0) (polK refA pe) κS).rnDeriv (densM refS fS ⊗ₘ polK refA pb)
      (S ω, A ω)).toReal
    * (R ω - rbar κR (S ω, A ω)
      + γ * (vF γ refA pe κS Rmax κR (S' ω)
        - ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS (S ω, A ω))))

end CandidateDefs

namespace DiscountedOPELaw

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {S' : Ω → σ}
  {refS : Measure σ} {refA : Measure α} {refR : Measure ℝ}
  {γ Rmax : ℝ} {ν0 : σ → ℝ} {pe : σ → α → ℝ} {fS : σ → ℝ} {pb : σ → α → ℝ}
  {κR : Kernel (σ × α) ℝ} {κS : Kernel (σ × α) σ}

section Geom

variable [IsProbabilityMeasure P]

theorem sigSA_le (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : sigOf (fun ω => (S ω, A ω)) ≤ m₀ := sigOf_le h.SA_meas

/-! ### Pairwise orthogonality of the blocks (the last one uses `s' ⟂ r | (s, a)`) -/

theorem orth_T1_T2 (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {x y : ↥(L2ZeroMean P)} (hx : x ∈ T1 P S) (hy : y ∈ T2 P S A) :
    ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred (sigOf_le h.S_meas) hxf hyg
    (hf.meas.mono (sup_le bot_le le_rfl)) hf.memLp hg.memLp hg.centred

theorem orth_T1_T3 (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {x y : ↥(L2ZeroMean P)} (hx : x ∈ T1 P S) (hy : y ∈ T3 P S A S') :
    ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred h.sigSA_le hxf hyg
    (hf.meas.mono (sup_le bot_le (sigS_le_SA S A))) hf.memLp hg.memLp hg.centred

theorem orth_T1_T4 (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {x y : ↥(L2ZeroMean P)} (hx : x ∈ T1 P S) (hy : y ∈ T4 P S A R) :
    ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred h.sigSA_le hxf hyg
    (hf.meas.mono (sup_le bot_le (sigS_le_SA S A))) hf.memLp hg.memLp hg.centred

theorem orth_T2_T3 (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {x y : ↥(L2ZeroMean P)} (hx : x ∈ T2 P S A) (hy : y ∈ T3 P S A S') :
    ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred h.sigSA_le hxf hyg
    (hf.meas.mono (sigSA_eq S A).le) hf.memLp hg.memLp hg.centred

theorem orth_T2_T4 (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {x y : ↥(L2ZeroMean P)} (hx : x ∈ T2 P S A) (hy : y ∈ T4 P S A R) :
    ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  exact inner_eq_zero_of_meas_centred h.sigSA_le hxf hyg
    (hf.meas.mono (sigSA_eq S A).le) hf.memLp hg.memLp hg.centred

/-- **`T₃ ⊥ T₄`**: this is where Definition 3's `s' ⟂ r | (s, a)` enters (through the derived
`markov_clause`). -/
theorem orth_T3_T4 (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) {x y : ↥(L2ZeroMean P)} (hx : x ∈ T3 P S A S') (hy : y ∈ T4 P S A R) :
    ⟪x, y⟫_ℝ = 0 := by
  obtain ⟨f, hf, hxf⟩ := hx
  obtain ⟨g, hg, hyg⟩ := hy
  have hGH : sigOf (fun ω => (S ω, A ω)) ≤ sigOf (fun ω => (S ω, A ω)) ⊔ sigOf R := le_sup_left
  have hH : sigOf (fun ω => (S ω, A ω)) ⊔ sigOf R ≤ m₀ := sup_le h.sigSA_le (sigOf_le h.R_meas)
  have hc : P[f | sigOf (fun ω => (S ω, A ω)) ⊔ sigOf R] =ᵐ[P] 0 :=
    (condExp_eq_of_markov hGH hH (sigOf_le h.S'_meas) h.markov_clause hf.meas
      hf.integrable).trans hf.centred
  rw [real_inner_comm]
  exact inner_eq_zero_of_meas_centred hH hyg hxf hg.meas hg.memLp hf.memLp hc

/-! ### The two pieces of `φ` and their blocks -/

/-- **`φ_R = w η (r − r̄) ∈ T₄`** (with the clipped version of `r̄`; see `phiR_mem_T4`). -/
theorem phiR_isBlk (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsBlk P (sigOf fun ω => (S ω, A ω)) (sigOf R)
    (fun ω => wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω)
      * (R ω - rclip Rmax κR (S ω, A ω))) := by
  obtain ⟨C, _, hC⟩ := h.W_ae_bdd
  have hG := h.sigSA_le
  have hRsm : StronglyMeasurable[sigOf (fun ω => (S ω, A ω)) ⊔ sigOf R] R :=
    ((measurable_sigOf R).mono
      (le_sup_right : sigOf R ≤ sigOf (fun ω => (S ω, A ω)) ⊔ sigOf R) le_rfl).stronglyMeasurable
  have hR2 : MemLp R 2 P :=
    MemLp.of_bound h.R_meas.aestronglyMeasurable Rmax
      (h.reward_bdd.mono fun ω hω => by rw [Real.norm_eq_abs, abs_of_nonneg hω.1]; exact hω.2)
  have hq : StronglyMeasurable[sigOf (fun ω => (S ω, A ω))]
      (fun ω => rclip Rmax κR (S ω, A ω)) :=
    (h.rclip_meas'.comp (measurable_sigOf fun ω => (S ω, A ω))).stronglyMeasurable
  have hb := isBlk_sub_condExp (V := sigOf R) hG hRsm hR2 hq h.condExp_R
  exact hb.mul_left hG
    (h.W_meas.comp (measurable_sigOf fun ω => (S ω, A ω))).stronglyMeasurable hC

/-- **`φ_S = γ w η (v(s') − P v) ∈ T₃`**. -/
theorem phiS_isBlk (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : IsBlk P (sigOf fun ω => (S ω, A ω)) (sigOf S')
    (fun ω => γ * (wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω))
      * (vF γ refA pe κS Rmax κR (S' ω)
        - ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS (S ω, A ω)))) := by
  obtain ⟨C, _, hC⟩ := h.W_ae_bdd
  haveI := h.kS_markov
  have hR := h.Rmax_nonneg
  have hG := h.sigSA_le
  have hYsm : StronglyMeasurable[sigOf (fun ω => (S ω, A ω)) ⊔ sigOf S']
      (fun ω => vF γ refA pe κS Rmax κR (S' ω)) :=
    (((h.vF_meas hR).comp (measurable_sigOf S')).mono
      (le_sup_right : sigOf S' ≤ sigOf (fun ω => (S ω, A ω)) ⊔ sigOf S') le_rfl).stronglyMeasurable
  have hY2 : MemLp (fun ω => vF γ refA pe κS Rmax κR (S' ω)) 2 P :=
    memLp2_of_bounded ((h.vF_meas hR).comp h.S'_meas).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => h.vF_abs hR _)
  have hgm : Measurable fun x : σ × α => ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS x) :=
    (((h.vF_meas hR).comp measurable_snd).stronglyMeasurable.integral_kernel_prod_right'
      (κ := κS)).measurable
  have hq : StronglyMeasurable[sigOf (fun ω => (S ω, A ω))]
      (fun ω => ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS (S ω, A ω))) :=
    (hgm.comp (measurable_sigOf fun ω => (S ω, A ω))).stronglyMeasurable
  have hb := isBlk_sub_condExp (V := sigOf S') hG hYsm hY2 hq h.condExp_vS'
  have hwb : ∀ᵐ ω ∂P,
      |γ * (wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω))| ≤ γ * C :=
    hC.mono fun ω hω => by
      rw [abs_mul, abs_of_nonneg h.hγ0]; exact mul_le_mul_of_nonneg_left hω h.hγ0
  exact hb.mul_left hG
    ((h.W_meas.comp (measurable_sigOf fun ω => (S ω, A ω))).const_mul γ).stronglyMeasurable hwb

/-- `φ = φ_R + φ_S` everywhere (the Bellman equation). -/
theorem phi_eq (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (ω : Ω) :
    phiRaw γ refS refA ν0 pe fS pb κS Rmax κR S A R S' ω
      = wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω)
          * (R ω - rclip Rmax κR (S ω, A ω))
        + γ * (wfun γ refS refA ν0 pe fS κS (S ω) * etaf pe pb (S ω) (A ω))
          * (vF γ refA pe κS Rmax κR (S' ω)
            - ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS (S ω, A ω))) := by
  have hR := h.Rmax_nonneg
  unfold phiRaw
  rw [h.qF_bellman hR]
  ring

/-- **`φ ∈ T₃ ⊕ T₄`** (= the tangent space of `M_{3,b}`, hence `⊆` that of `M_3`). -/
theorem phi_repIn (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : RepIn (tangentM3b P S A R S') (phiRaw γ refS refA ν0 pe fS pb κS Rmax κR S A R S') := by
  have h4 : RepIn (T4 P S A R) (fun ω => wfun γ refS refA ν0 pe fS κS (S ω)
      * etaf pe pb (S ω) (A ω) * (R ω - rclip Rmax κR (S ω, A ω))) :=
    h.phiR_isBlk.repIn h.sigSA_le
  have h3 : RepIn (T3 P S A S') (fun ω => γ * (wfun γ refS refA ν0 pe fS κS (S ω)
      * etaf pe pb (S ω) (A ω)) * (vF γ refA pe κS Rmax κR (S' ω)
        - ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS (S ω, A ω)))) :=
    h.phiS_isBlk.repIn h.sigSA_le
  have hsum := (h4.mono (le_sup_right : T4 P S A R ≤ tangentM3b P S A R S')).add
    (h3.mono (le_sup_left : T3 P S A S' ≤ tangentM3b P S A R S'))
  exact hsum.congr (Filter.Eventually.of_forall fun ω => (h.phi_eq ω).symm)

/-- `φ_R` with Kallus and Uehara's `r̄` (not the clipped version) is in `T₄`. -/
theorem phiR_mem_T4 (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : RepIn (T4 P S A R) (fun ω => wfun γ refS refA ν0 pe fS κS (S ω)
    * etaf pe pb (S ω) (A ω) * (R ω - rbar κR (S ω, A ω))) := by
  refine (h.phiR_isBlk.repIn h.sigSA_le).congr ?_
  filter_upwards [h.ae_SA h.rclip_ae_eq] with ω hω
  rw [hω]

/-- `φ_S` is in `T₃`. -/
theorem phiS_mem_T3 (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : RepIn (T3 P S A S') (fun ω => γ * (wfun γ refS refA ν0 pe fS κS (S ω)
    * etaf pe pb (S ω) (A ω)) * (vF γ refA pe κS Rmax κR (S' ω)
      - ∫ s', vF γ refA pe κS Rmax κR s' ∂(κS (S ω, A ω)))) :=
  h.phiS_isBlk.repIn h.sigSA_le

theorem phi_memLp (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : MemLp (phiRaw γ refS refA ν0 pe fS pb κS Rmax κR S A R S') 2 P := by
  have e : phiRaw γ refS refA ν0 pe fS pb κS Rmax κR S A R S' = fun ω => _ := funext h.phi_eq
  rw [e]
  exact h.phiR_isBlk.memLp.add h.phiS_isBlk.memLp

theorem phi_mean_zero (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : ∫ ω, phiRaw γ refS refA ν0 pe fS pb κS Rmax κR S A R S' ω ∂P = 0 := by
  have e : phiRaw γ refS refA ν0 pe fS pb κS Rmax κR S A R S' = fun ω => _ := funext h.phi_eq
  rw [e, integral_add h.phiR_isBlk.integrable h.phiS_isBlk.integrable,
    h.phiR_isBlk.integral_eq_zero h.sigSA_le, h.phiS_isBlk.integral_eq_zero h.sigSA_le, add_zero]

/-- **The compiled representer equals Theorem 3's printed function, almost surely.** -/
theorem hRepr_ae_eq (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : hRepr γ refS refA ν0 pe fS pb κS Rmax κR S A R S'
    =ᵐ[P] phiRaw γ refS refA ν0 pe fS pb κS Rmax κR S A R S' := by
  filter_upwards [h.ae_SA h.rnDeriv_occSA, h.ae_SA h.rclip_ae_eq] with ω h1 h2
  unfold hRepr
  rw [h1, ← h2, h.phi_eq ω]
  ring

theorem hRepr_memLp (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : MemLp (hRepr γ refS refA ν0 pe fS pb κS Rmax κR S A R S') 2 P :=
  MemLp.ae_eq h.hRepr_ae_eq.symm h.phi_memLp

/-- The candidate as a `CandidateIF` (L² and mean zero are derived, not assumed). -/
noncomputable def candidate (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) : CandidateIF P where
  raw := phiRaw γ refS refA ν0 pe fS pb κS Rmax κR S A R S'
  memLp2 := h.phi_memLp
  mean_zero := h.phi_mean_zero

/-- **The pathwise derivative** `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED representer. -/
noncomputable def derivCLM (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (h.hRepr_memLp.toLp (hRepr γ refS refA ν0 pe fS pb κS Rmax κR S A R S'))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem pathwise (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (T : Submodule ℝ ↥(L2ZeroMean P)) (g : ↥T) :
    ⟪h.candidate.toL2ZeroMean, (g : ↥(L2ZeroMean P))⟫_ℝ = h.derivCLM T g := by
  have hc : (h.candidate.toL2ZeroMean : Lp ℝ 2 P)
      = h.hRepr_memLp.toLp (hRepr γ refS refA ν0 pe fS pb κS Rmax κR S A R S') :=
    MemLp.toLp_congr h.phi_memLp h.hRepr_memLp h.hRepr_ae_eq.symm
  show inner ℝ ((h.candidate.toL2ZeroMean : Lp ℝ 2 P)) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) = _
  rw [hc]
  rfl

/-- **Theorem 3 for `M_{3,b}`**: `φ_eff = w(s) η(s, a)(r + γ v(s') − q(s, a))` is the efficient
influence function of the compiled derivative on `T₃ + T₄`. -/
theorem f04_isEIF_M3b (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    Pathwise.IsEfficientInfluenceFunction P (tangentM3b P S A R S')
      (h.derivCLM (tangentM3b P S A R S')) h.candidate.toL2ZeroMean :=
  EIF.candidate_isEIF_of_membership (fun g => h.pathwise _ g)
    (CandidateIF_mem_of_repIn _ h.phi_repIn)

/-- **Theorem 3 for `M_3`**: the same function is the EIF on `T₁ + T₂ + T₃ + T₄`. -/
theorem f04_isEIF (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    Pathwise.IsEfficientInfluenceFunction P (tangentM3 P S A R S')
      (h.derivCLM (tangentM3 P S A R S')) h.candidate.toL2ZeroMean :=
  EIF.candidate_isEIF_of_membership (fun g => h.pathwise _ g)
    (CandidateIF_mem_of_repIn _ (h.phi_repIn.mono (tangentM3b_le P S A R S')))

/-- Theorem 3 for `M_3`, on the closed tangent space `closure(T₁ + T₂ + T₃ + T₄)`. -/
theorem f04_isEIF_closure (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    Pathwise.IsEfficientInfluenceFunction P (tangentM3 P S A R S').topologicalClosure
      (h.derivCLM (tangentM3 P S A R S').topologicalClosure) h.candidate.toL2ZeroMean :=
  EIF.candidate_isEIF_of_membership (fun g => h.pathwise _ g)
    ((tangentM3 P S A R S').le_topologicalClosure
      (CandidateIF_mem_of_repIn _ (h.phi_repIn.mono (tangentM3b_le P S A R S'))))

/-- Theorem 3 for `M_{3,b}`, on the closed tangent space `closure(T₃ + T₄)`. -/
theorem f04_isEIF_M3b_closure (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) :
    Pathwise.IsEfficientInfluenceFunction P (tangentM3b P S A R S').topologicalClosure
      (h.derivCLM (tangentM3b P S A R S').topologicalClosure) h.candidate.toL2ZeroMean :=
  EIF.candidate_isEIF_of_membership (fun g => h.pathwise _ g)
    ((tangentM3b P S A R S').le_topologicalClosure (CandidateIF_mem_of_repIn _ h.phi_repIn))

/-- **Any `L²₀` function that is not almost surely equal to `φ` is not the EIF** (of the compiled
derivative on `T(M_3)`). -/
theorem not_isEIF_of_not_ae_eq (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (ψ : CandidateIF P)
    (hne : ¬ ψ.raw =ᵐ[P] phiRaw γ refS refA ν0 pe fS pb κS Rmax κR S A R S') :
    ¬ Pathwise.IsEfficientInfluenceFunction P (tangentM3 P S A R S')
      (h.derivCLM (tangentM3 P S A R S')) ψ.toL2ZeroMean := by
  intro hψ
  have he := eif_unique P hψ h.f04_isEIF
  apply hne
  have h1 := CandidateIF.coeFn_toL2ZeroMean ψ
  have h2 := CandidateIF.coeFn_toL2ZeroMean h.candidate
  rw [he] at h1
  exact h1.symm.trans h2

theorem not_isEIF_M3b_of_not_ae_eq (h : DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS) (ψ : CandidateIF P)
    (hne : ¬ ψ.raw =ᵐ[P] phiRaw γ refS refA ν0 pe fS pb κS Rmax κR S A R S') :
    ¬ Pathwise.IsEfficientInfluenceFunction P (tangentM3b P S A R S')
      (h.derivCLM (tangentM3b P S A R S')) ψ.toL2ZeroMean := by
  intro hψ
  have he := eif_unique P hψ h.f04_isEIF_M3b
  apply hne
  have h1 := CandidateIF.coeFn_toL2ZeroMean ψ
  have h2 := CandidateIF.coeFn_toL2ZeroMean h.candidate
  rw [he] at h1
  exact h1.symm.trans h2

end Geom

end DiscountedOPELaw

/-! ## §W Non-vacuity witness

Two states, two actions, rewards in `{0, 1}`, `γ = 1/2`, `R_max = 1`, all reference measures
counting measures (rewards: `δ₀ + δ₁`). Behaviour: `p(s) = 1/2`, `π_b(a | s) = 1/2`. Evaluation:
`π_e(true | s) = 3/4`, `ν0 = δ_true`. Transition `p(s' | s, a) = 1/2` (uniform). Rewards:
`r ∼ Bernoulli(1/2)` in state `true`, `r = 0` in state `false` (independent of `s'`).
Then `d_e = (3/4, 1/4)`, `w = (3/2, 1/2)`, `η(·, true) = 3/2`, `η(·, false) = 1/2`,
`v = (3/4, 1/4)`, `q(s, a) = v(s)`, `ρ = 3/8`; at the observation `((true, true), (1, true))`,
`φ = 45/32`. -/

namespace Witness

/-- `ν0 = δ_true`. -/
def nu0w : Bool → ℝ
  | true => 1
  | false => 0

/-- `π_e(a | s)`: `3/4` on `true`, `1/4` on `false`. -/
noncomputable def pew (_s : Bool) : Bool → ℝ
  | true => 3 / 4
  | false => 1 / 4

/-- `p^{(0)}_{π_b}(s) = 1/2`. -/
noncomputable def fSw (_s : Bool) : ℝ := 1 / 2

/-- `π_b(a | s) = 1/2`. -/
noncomputable def pbw (_s _a : Bool) : ℝ := 1 / 2

/-- The uniform law on `Bool` (also the next-state law). -/
noncomputable def xiw : Measure Bool := densM Measure.count fSw

/-- `p(s' | s, a) = 1/2`. -/
noncomputable def kSw : Kernel (Bool × Bool) Bool := Kernel.const _ xiw

/-- The reward law in state `b`. -/
noncomputable def rlaw : Bool → Measure ℝ
  | true => (2⁻¹ : ℝ≥0∞) • Measure.dirac 0 + (2⁻¹ : ℝ≥0∞) • Measure.dirac 1
  | false => Measure.dirac 0

/-- `p(r | s, a)`. -/
noncomputable def kRw : Kernel (Bool × Bool) ℝ := ⟨fun x => rlaw x.1, measurable_of_countable _⟩

/-- The reward base measure `δ₀ + δ₁`. -/
noncomputable def refRw : Measure ℝ := Measure.dirac 0 + Measure.dirac 1

/-- The observation space and law: `Ω = (S × A) × (R × S')`, `P` the factorised law. -/
abbrev Obs := (Bool × Bool) × (ℝ × Bool)

noncomputable def Pw : Measure Obs := (densM Measure.count fSw ⊗ₘ polK Measure.count pbw) ⊗ₘ (kRw ×ₖ kSw)

def Sw (ω : Obs) : Bool := ω.1.1
def Aw (ω : Obs) : Bool := ω.1.2
def Rw (ω : Obs) : ℝ := ω.2.1
def S'w (ω : Obs) : Bool := ω.2.2

theorem densM_count_singleton (f : Bool → ℝ) (s : Bool) :
    densM Measure.count f {s} = ENNReal.ofReal (f s) := by
  rw [densM, withDensity_apply _ (measurableSet_singleton s), lintegral_singleton,
    Measure.count_singleton, mul_one]

theorem integral_densM_count (f g : Bool → ℝ) (hf : ∀ s, 0 ≤ f s)
    [IsFiniteMeasure (densM Measure.count f)] :
    ∫ s, g s ∂(densM Measure.count f) = f true * g true + f false * g false := by
  rw [integral_fintype Integrable.of_finite, Fintype.sum_bool, Measure.real, Measure.real,
    densM_count_singleton, densM_count_singleton, ENNReal.toReal_ofReal (hf true),
    ENNReal.toReal_ofReal (hf false), smul_eq_mul, smul_eq_mul]

theorem fSw_int : ∫ s, fSw s ∂(Measure.count : Measure Bool) = 1 := by
  rw [integral_count, Fintype.sum_bool]; simp [fSw]; norm_num

instance xiw_prob : IsProbabilityMeasure xiw :=
  densM_isProb (fun _ => by simp [fSw]) fSw_int

instance kSw_markov : IsMarkovKernel kSw := by
  unfold kSw; infer_instance

instance kRw_markov : IsMarkovKernel kRw := by
  refine ⟨fun x => ⟨?_⟩⟩
  show rlaw x.1 Set.univ = 1
  cases x.1
  · simp [rlaw]
  · simp [rlaw, Measure.add_apply, ENNReal.inv_two_add_inv_two]

theorem pew_dens : Measurable (Function.uncurry pew) ∧ ∀ s, (∀ a, 0 ≤ pew s a) ∧ ∫ a, pew s a ∂(Measure.count : Measure Bool) = 1 := by
  refine ⟨measurable_of_countable _, fun s => ⟨fun a => ?_, ?_⟩⟩
  · cases a <;> norm_num [pew]
  · rw [integral_count, Fintype.sum_bool]; norm_num [pew]

theorem pbw_dens : Measurable (Function.uncurry pbw) ∧ ∀ s, ∫ a, pbw s a ∂(Measure.count : Measure Bool) = 1 := by
  refine ⟨measurable_of_countable _, fun s => ?_⟩
  rw [integral_count, Fintype.sum_bool]; norm_num [pbw]

theorem nu0w_dens : Measurable nu0w ∧ (∀ s, 0 ≤ nu0w s) ∧ ∫ s, nu0w s ∂(Measure.count : Measure Bool) = 1 := by
  refine ⟨measurable_of_countable _, fun s => ?_, ?_⟩
  · cases s <;> norm_num [nu0w]
  · rw [integral_count, Fintype.sum_bool]; norm_num [nu0w]

instance pew_markov : IsMarkovKernel (polK Measure.count pew) :=
  polK_isMarkov pew_dens.1 (fun s => (pew_dens.2 s).1) (fun s => (pew_dens.2 s).2)

instance pbw_markov : IsMarkovKernel (polK Measure.count pbw) :=
  polK_isMarkov pbw_dens.1 (fun s a => by norm_num [pbw]) pbw_dens.2

instance nu0w_prob : IsProbabilityMeasure (densM Measure.count nu0w) :=
  densM_isProb nu0w_dens.2.1 nu0w_dens.2.2

instance Pw_prob : IsProbabilityMeasure Pw := by
  haveI : IsProbabilityMeasure (densM Measure.count fSw) := xiw_prob
  unfold Pw; infer_instance

/-- The bind of the constant transition kernel. -/
theorem kSw_comp (μ : Measure (Bool × Bool)) [IsProbabilityMeasure μ] : kSw ∘ₘ μ = xiw := by
  show Measure.bind μ (fun _ => xiw) = xiw
  rw [Measure.bind_const, measure_univ, one_smul]

/-- `d_e = (3/4, 1/4)`. -/
noncomputable def occd : Bool → ℝ
  | true => 3 / 4
  | false => 1 / 4

/-- `w = d_e/p_S = (3/2, 1/2)`. -/
noncomputable def wstar : Bool → ℝ
  | true => 3 / 2
  | false => 1 / 2

theorem occ_w : occState (1 / 2) (densM Measure.count nu0w) (polK Measure.count pew) kSw
    = densM Measure.count occd := by
  haveI := occSA_isProb (ν0 := densM Measure.count nu0w) (πE := polK Measure.count pew)
    (κS := kSw) (γ := 1 / 2) (by norm_num) (by norm_num)
  rw [occState_flow (by norm_num), kSw_comp]
  refine Measure.ext_iff_singleton.2 fun s => ?_
  rw [Measure.add_apply, Measure.smul_apply, Measure.smul_apply, smul_eq_mul, smul_eq_mul, xiw,
    densM_count_singleton, densM_count_singleton, densM_count_singleton,
    ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by norm_num),
    ← ENNReal.ofReal_add (by cases s <;> norm_num [nu0w]) (by norm_num [fSw])]
  congr 1
  cases s <;> norm_num [nu0w, fSw, occd]

theorem occ_w_density :
    occState (1 / 2) (densM Measure.count nu0w) (polK Measure.count pew) kSw
      = xiw.withDensity fun s => ENNReal.ofReal (wstar s) := by
  rw [occ_w]
  refine Measure.ext_iff_singleton.2 fun s => ?_
  rw [densM_count_singleton, withDensity_apply _ (measurableSet_singleton s), lintegral_singleton,
    xiw, densM_count_singleton, ← ENNReal.ofReal_mul (by cases s <;> norm_num [wstar])]
  congr 1
  cases s <;> norm_num [occd, wstar, fSw]

theorem xiw_singleton_ne (s : Bool) : xiw {s} ≠ 0 := by
  rw [xiw, densM_count_singleton]; norm_num [fSw]

/-- An almost-everywhere identity holds at an atom. -/
theorem ae_eq_at_atom {β : Type*} [MeasurableSpace β] {μ : Measure β} {f g : β → ℝ≥0∞}
    (h : f =ᵐ[μ] g) {x : β} (hx : μ {x} ≠ 0) : f x = g x := by
  by_contra hne
  have h0 : μ {y | ¬ f y = g y} = 0 := ae_iff.1 h
  exact hx (measure_mono_null (fun y hy => by rw [Set.mem_singleton_iff.1 hy]; exact hne) h0)

/-- **`w = (3/2, 1/2)`**, pointwise. -/
theorem w_val (s : Bool) :
    wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw s = wstar s := by
  have h1 := Measure.rnDeriv_withDensity xiw
    (measurable_of_countable fun s => ENNReal.ofReal (wstar s))
  rw [← occ_w_density] at h1
  have h2 := ae_eq_at_atom h1 (xiw_singleton_ne s)
  unfold wfun
  rw [show densM Measure.count fSw = xiw from rfl, h2, ENNReal.toReal_ofReal]
  cases s <;> norm_num [wstar]

end Witness

namespace Witness

/-- **The witness satisfies every field of `DiscountedOPELaw` jointly.** -/
theorem witness_law : DiscountedOPELaw Pw Sw Aw Rw S'w Measure.count Measure.count refRw
    (1 / 2) 1 nu0w pew fSw pbw kRw kSw where
  gamma_mem := by norm_num
  reward_bdd := by
    have hm1 : Measurable fun ω : Obs => ω.2.1 := measurable_snd.fst
    have hmeas : MeasurableSet {ω : Obs | 0 ≤ ω.2.1 ∧ ω.2.1 ≤ 1} :=
      (measurableSet_le measurable_const hm1).inter (measurableSet_le hm1 measurable_const)
    refine Measure.ae_compProd_of_ae_ae hmeas (Filter.Eventually.of_forall fun x => ?_)
    rw [Kernel.prod_apply]
    have hm : MeasurableSet {r : ℝ | 0 ≤ r ∧ r ≤ 1} :=
      (measurableSet_le measurable_const measurable_id).inter
        (measurableSet_le measurable_id measurable_const)
    have hr : ∀ᵐ r ∂(kRw x), 0 ≤ r ∧ r ≤ 1 := by
      rcases x with ⟨s, a⟩
      show ∀ᵐ r ∂(rlaw s), 0 ≤ r ∧ r ≤ 1
      cases s
      · exact (ae_dirac_iff hm).2 (by norm_num)
      · rw [rlaw, ae_add_measure_iff]
        exact ⟨Measure.smul_absolutelyContinuous.ae_le ((ae_dirac_iff hm).2 (by norm_num)),
          Measure.smul_absolutelyContinuous.ae_le ((ae_dirac_iff hm).2 (by norm_num))⟩
    exact Measure.quasiMeasurePreserving_fst.ae hr
  nu0_dens := nu0w_dens
  pe_dens := pew_dens
  obs_meas := ⟨measurable_fst.fst, measurable_fst.snd, measurable_snd.fst, measurable_snd.snd⟩
  fS_meas := measurable_of_countable _
  pb_dens := pbw_dens
  law := by
    have e : (fun ω : Obs => ((Sw ω, Aw ω), (Rw ω, S'w ω))) = id := rfl
    rw [e, Measure.map_id]
    rfl
  markov := ⟨inferInstance, inferInstance⟩
  kR_ac := by
    rintro ⟨s, a⟩
    show rlaw s ≪ refRw
    refine Measure.AbsolutelyContinuous.mk fun B _ h0 => ?_
    rw [refRw, Measure.add_apply] at h0
    obtain ⟨h1, h2⟩ := add_eq_zero.1 h0
    cases s
    · exact h1
    · simp [rlaw, Measure.add_apply, h1, h2]
  kS_ac := fun _ => withDensity_absolutelyContinuous _ _
  base_ac := withDensity_absolutelyContinuous' (measurable_of_countable _).aemeasurable
    (Filter.Eventually.of_forall fun s => by norm_num [fSw])
  pos := ⟨fun s => by norm_num [fSw], fun s a => by norm_num [pbw]⟩
  w_bdd := ⟨2, by
    rw [occ_w]
    refine Measure.le_iff.2 fun B hB => ?_
    rw [Measure.smul_apply, smul_eq_mul, densM, densM, withDensity_apply _ hB,
      withDensity_apply _ hB, ← lintegral_const_mul _ (measurable_of_countable _)]
    refine setLIntegral_mono (measurable_of_countable _) fun s _ => ?_
    rw [← ENNReal.ofReal_mul (by norm_num)]
    exact ENNReal.ofReal_le_ofReal (by cases s <;> norm_num [occd, fSw])⟩
  eta_bdd := ⟨3 / 2, fun s a => by cases a <;> norm_num [pew, pbw]⟩

/-! ### The nuisances on the witness, computed -/

/-- `r̄(s, ·)`: `1/2` in state `true`, `0` in state `false`. -/
noncomputable def rstar : Bool → ℝ
  | true => 1 / 2
  | false => 0

/-- `v = (3/4, 1/4)`. -/
noncomputable def vstar : Bool → ℝ
  | true => 3 / 4
  | false => 1 / 4

/-- `q(s, a) = v(s)`. -/
noncomputable def qstar (x : Bool × Bool) : ℝ := vstar x.1

theorem rbar_val (x : Bool × Bool) : rbar kRw x = rstar x.1 := by
  rcases x with ⟨s, a⟩
  cases s
  · show ∫ y, y ∂(Measure.dirac (0 : ℝ)) = 0
    rw [integral_dirac]
  · show ∫ y, y ∂((2⁻¹ : ℝ≥0∞) • Measure.dirac (0 : ℝ) + (2⁻¹ : ℝ≥0∞) • Measure.dirac 1) = 1 / 2
    rw [integral_add_measure ((integrable_dirac (by simp)).smul_measure (by simp))
        ((integrable_dirac (by simp)).smul_measure (by simp)),
      integral_smul_measure, integral_smul_measure, integral_dirac, integral_dirac]
    simp

theorem rclip_val (x : Bool × Bool) : rclip 1 kRw x = rstar x.1 := by
  rw [rclip, rbar_val]
  rcases x with ⟨s, a⟩
  cases s <;> norm_num [rstar]

theorem Vop_qstar (s : Bool) : Vop (polK Measure.count pew) qstar s = vstar s := by
  show ∫ _a, vstar s ∂(polK Measure.count pew s) = vstar s
  rw [integral_const, Measure.real, measure_univ, ENNReal.toReal_one, one_smul]

theorem Kop_qstar (x : Bool × Bool) : Kop (polK Measure.count pew) kSw qstar x = 1 / 2 := by
  haveI : IsProbabilityMeasure (densM Measure.count fSw) := xiw_prob
  show ∫ s', Vop (polK Measure.count pew) qstar s' ∂xiw = 1 / 2
  simp_rw [Vop_qstar]
  rw [xiw, integral_densM_count fSw vstar (fun _ => by norm_num [fSw])]
  norm_num [fSw, vstar]

/-- **`q = (3/4, 3/4, 1/4, 1/4)`** (via uniqueness of the bounded fixed point). -/
theorem qF_val : qF (1 / 2) Measure.count pew kSw 1 kRw = qstar := by
  refine (witness_law.qF_unique (by norm_num) (measurable_of_countable _) (B := 1)
    (fun x => ?_) (fun x => ?_)).symm
  · rcases x with ⟨s, a⟩
    cases s <;> norm_num [qstar, vstar, abs_of_nonneg]
  · rw [rclip_val, Kop_qstar]
    rcases x with ⟨s, a⟩
    cases s <;> norm_num [qstar, vstar, rstar]

theorem vF_val (s : Bool) : vF (1 / 2) Measure.count pew kSw 1 kRw s = vstar s := by
  show Vop (polK Measure.count pew) (qF (1 / 2) Measure.count pew kSw 1 kRw) s = vstar s
  rw [qF_val, Vop_qstar]

theorem int_v_nu0 : ∫ s, vF (1 / 2) Measure.count pew kSw 1 kRw s ∂(densM Measure.count nu0w)
    = 3 / 4 := by
  simp_rw [vF_val]
  rw [integral_densM_count nu0w vstar nu0w_dens.2.1]
  norm_num [nu0w, vstar]

/-- **`ρ = 3/8`**. -/
theorem rho_val : rho (1 / 2) Measure.count Measure.count nu0w pew kSw 1 kRw = 3 / 8 := by
  show (1 - 1 / 2) * ∫ s, vF (1 / 2) Measure.count pew kSw 1 kRw s ∂(densM Measure.count nu0w)
    = 3 / 8
  rw [int_v_nu0]
  norm_num

/-- The occupancy started from the DATA state law `p^{(0)}_{π_b}` (the p. 23 typo) is `p_S`. -/
theorem occ_b0 : occState (1 / 2) (densM Measure.count fSw) (polK Measure.count pew) kSw = xiw := by
  haveI : IsProbabilityMeasure (densM Measure.count fSw) := xiw_prob
  haveI := occSA_isProb (ν0 := densM Measure.count fSw) (πE := polK Measure.count pew)
    (κS := kSw) (γ := 1 / 2) (by norm_num) (by norm_num)
  rw [occState_flow (by norm_num), kSw_comp]
  refine Measure.ext_iff_singleton.2 fun s => ?_
  rw [Measure.add_apply, Measure.smul_apply, Measure.smul_apply, smul_eq_mul, smul_eq_mul, xiw,
    densM_count_singleton, ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by norm_num),
    ← ENNReal.ofReal_add (by norm_num [fSw]) (by norm_num [fSw])]
  congr 1
  norm_num [fSw]

/-- The weight of variant M3 (occupancy started from `p^{(0)}_{π_b}`). -/
noncomputable def w3 (s : Bool) : ℝ :=
  ((occState (1 / 2) (densM Measure.count fSw) (polK Measure.count pew) kSw).rnDeriv
    (densM Measure.count fSw) s).toReal

theorem w3_val (s : Bool) : w3 s = 1 := by
  have h1 := Measure.rnDeriv_self xiw
  have h2 := ae_eq_at_atom h1 (xiw_singleton_ne s)
  unfold w3
  rw [occ_b0, show densM Measure.count fSw = xiw from rfl, h2]
  simp

theorem eta_val (s a : Bool) : etaf pew pbw s a = (match a with | true => 3 / 2 | false => 1 / 2) := by
  cases a <;> norm_num [etaf, pew, pbw]

/-! ### Theorem 3's function on the witness, and wrong variants of it -/

/-- `φ` on the witness. -/
noncomputable def phiW : Obs → ℝ :=
  phiRaw (1 / 2) Measure.count Measure.count nu0w pew fSw pbw kSw 1 kRw Sw Aw Rw S'w

/-- M1: the printed formula read literally (`r̄` in place of the observed `R`, `S0` integrated
over `ν0`). -/
noncomputable def M1 (ω : Obs) : ℝ :=
  wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw (Sw ω) * etaf pew pbw (Sw ω) (Aw ω)
    * (rbar kRw (Sw ω, Aw ω) + 1 / 2 * vF (1 / 2) Measure.count pew kSw 1 kRw (S'w ω)
      - qF (1 / 2) Measure.count pew kSw 1 kRw (Sw ω, Aw ω))
    + (1 - 1 / 2) * ∫ s, vF (1 / 2) Measure.count pew kSw 1 kRw s ∂(densM Measure.count nu0w)
    - rho (1 / 2) Measure.count Measure.count nu0w pew kSw 1 kRw

/-- M2: `γ v(s')` dropped. -/
noncomputable def M2 (ω : Obs) : ℝ :=
  wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw (Sw ω) * etaf pew pbw (Sw ω) (Aw ω)
    * (Rw ω - qF (1 / 2) Measure.count pew kSw 1 kRw (Sw ω, Aw ω))

/-- M3: occupancy started from `p^{(0)}_{π_b}` (the p. 23 typo). -/
noncomputable def M3 (ω : Obs) : ℝ :=
  w3 (Sw ω) * etaf pew pbw (Sw ω) (Aw ω)
    * (Rw ω + 1 / 2 * vF (1 / 2) Measure.count pew kSw 1 kRw (S'w ω)
      - qF (1 / 2) Measure.count pew kSw 1 kRw (Sw ω, Aw ω))

/-- M5: the one-stage form `η (r − q) + v(s) − ρ`. -/
noncomputable def M5 (ω : Obs) : ℝ :=
  etaf pew pbw (Sw ω) (Aw ω) * (Rw ω - qF (1 / 2) Measure.count pew kSw 1 kRw (Sw ω, Aw ω))
    + vF (1 / 2) Measure.count pew kSw 1 kRw (Sw ω)
    - rho (1 / 2) Measure.count Measure.count nu0w pew kSw 1 kRw

/-- M6: `w` evaluated at the next state. -/
noncomputable def M6 (ω : Obs) : ℝ :=
  wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw (S'w ω) * etaf pew pbw (Sw ω) (Aw ω)
    * (Rw ω + 1 / 2 * vF (1 / 2) Measure.count pew kSw 1 kRw (S'w ω)
      - qF (1 / 2) Measure.count pew kSw 1 kRw (Sw ω, Aw ω))

/-- M9: the inverted action ratio `w/η`. -/
noncomputable def M9 (ω : Obs) : ℝ :=
  wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw (Sw ω) / etaf pew pbw (Sw ω) (Aw ω)
    * (Rw ω + 1 / 2 * vF (1 / 2) Measure.count pew kSw 1 kRw (S'w ω)
      - qF (1 / 2) Measure.count pew kSw 1 kRw (Sw ω, Aw ω))

/-- The observation `((true, true), (1, true))`. -/
noncomputable def ω0 : Obs := ((true, true), (1, true))
/-- The observation `((true, true), (1, false))`. -/
noncomputable def ω1 : Obs := ((true, true), (1, false))

theorem atom_ne (b : Bool) : Pw {((true, true), ((1 : ℝ), b))} ≠ 0 := by
  have e : ({((true, true), ((1 : ℝ), b))} : Set Obs) = {(true, true)} ×ˢ ({(1 : ℝ)} ×ˢ {b}) := by
    rw [Set.singleton_prod_singleton, Set.singleton_prod_singleton]
  have e2 : ({(true, true)} : Set (Bool × Bool)) = {true} ×ˢ {true} := by
    rw [Set.singleton_prod_singleton]
  rw [e, Pw, Measure.compProd_apply_prod (measurableSet_singleton _)
      ((measurableSet_singleton _).prod (measurableSet_singleton _)), lintegral_singleton,
    Kernel.prod_apply_prod]
  refine mul_ne_zero (mul_ne_zero ?_ ?_) ?_
  · show rlaw true {(1 : ℝ)} ≠ 0
    simp [rlaw, Measure.add_apply]
  · show xiw {b} ≠ 0
    exact xiw_singleton_ne b
  · rw [e2, Measure.compProd_apply_prod (measurableSet_singleton _) (measurableSet_singleton _),
      lintegral_singleton, polK_apply pbw_dens.1, withDensity_apply _ (measurableSet_singleton _),
      lintegral_singleton, Measure.count_singleton, densM_count_singleton]
    norm_num [pbw, fSw]

theorem not_ae_eq_of_atom {f g : Obs → ℝ} {ω : Obs} (hω : Pw {ω} ≠ 0) (hne : f ω ≠ g ω) :
    ¬ f =ᵐ[Pw] g := by
  intro h
  exact hω (measure_mono_null (fun y hy => by rw [Set.mem_singleton_iff.1 hy]; exact hne)
    (ae_iff.1 h))

theorem phi_ω0 : phiW ω0 = 45 / 32 := by
  show wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw true * etaf pew pbw true true
    * ((1 : ℝ) + 1 / 2 * vF (1 / 2) Measure.count pew kSw 1 kRw true
      - qF (1 / 2) Measure.count pew kSw 1 kRw (true, true)) = 45 / 32
  rw [w_val, eta_val, vF_val, qF_val]
  norm_num [wstar, vstar, qstar]

theorem phi_ω1 : phiW ω1 = 27 / 32 := by
  show wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw true * etaf pew pbw true true
    * ((1 : ℝ) + 1 / 2 * vF (1 / 2) Measure.count pew kSw 1 kRw false
      - qF (1 / 2) Measure.count pew kSw 1 kRw (true, true)) = 27 / 32
  rw [w_val, eta_val, vF_val, qF_val]
  norm_num [wstar, vstar, qstar]

/-- **Non-vacuity: `φ ≠ 0`** on the witness. -/
theorem phi_ne_zero : ¬ phiW =ᵐ[Pw] 0 :=
  not_ae_eq_of_atom (ω := ω0) (atom_ne true) (by show phiW ω0 ≠ 0; rw [phi_ω0]; norm_num)

/-- `w` and `η` are non-constant on the witness. -/
theorem w_nonconst : wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw true
    ≠ wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw false := by
  rw [w_val, w_val]; norm_num [wstar]

theorem eta_nonconst : etaf pew pbw true true ≠ etaf pew pbw true false := by
  rw [eta_val, eta_val]; norm_num

theorem M1_ne : ¬ M1 =ᵐ[Pw] phiW := by
  refine not_ae_eq_of_atom (atom_ne true) (ω := ω0) ?_
  rw [phi_ω0]
  show wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw true * etaf pew pbw true true
    * (rbar kRw (true, true) + 1 / 2 * vF (1 / 2) Measure.count pew kSw 1 kRw true
      - qF (1 / 2) Measure.count pew kSw 1 kRw (true, true))
    + (1 - 1 / 2) * ∫ s, vF (1 / 2) Measure.count pew kSw 1 kRw s ∂(densM Measure.count nu0w)
    - rho (1 / 2) Measure.count Measure.count nu0w pew kSw 1 kRw ≠ 45 / 32
  rw [w_val, eta_val, rbar_val, vF_val, qF_val, int_v_nu0, rho_val]
  norm_num [wstar, vstar, qstar, rstar]

theorem M2_ne : ¬ M2 =ᵐ[Pw] phiW := by
  refine not_ae_eq_of_atom (atom_ne true) (ω := ω0) ?_
  rw [phi_ω0]
  show wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw true * etaf pew pbw true true
    * ((1 : ℝ) - qF (1 / 2) Measure.count pew kSw 1 kRw (true, true)) ≠ 45 / 32
  rw [w_val, eta_val, qF_val]
  norm_num [wstar, vstar, qstar]

theorem M3_ne : ¬ M3 =ᵐ[Pw] phiW := by
  refine not_ae_eq_of_atom (atom_ne true) (ω := ω0) ?_
  rw [phi_ω0]
  show w3 true * etaf pew pbw true true
    * ((1 : ℝ) + 1 / 2 * vF (1 / 2) Measure.count pew kSw 1 kRw true
      - qF (1 / 2) Measure.count pew kSw 1 kRw (true, true)) ≠ 45 / 32
  rw [w3_val, eta_val, vF_val, qF_val]
  norm_num [vstar, qstar]

theorem M5_ne : ¬ M5 =ᵐ[Pw] phiW := by
  refine not_ae_eq_of_atom (atom_ne true) (ω := ω0) ?_
  rw [phi_ω0]
  show etaf pew pbw true true * ((1 : ℝ) - qF (1 / 2) Measure.count pew kSw 1 kRw (true, true))
    + vF (1 / 2) Measure.count pew kSw 1 kRw true
    - rho (1 / 2) Measure.count Measure.count nu0w pew kSw 1 kRw ≠ 45 / 32
  rw [eta_val, qF_val, vF_val, rho_val]
  norm_num [vstar, qstar]

theorem M6_ne : ¬ M6 =ᵐ[Pw] phiW := by
  refine not_ae_eq_of_atom (atom_ne false) (ω := ω1) ?_
  rw [phi_ω1]
  show wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw false * etaf pew pbw true true
    * ((1 : ℝ) + 1 / 2 * vF (1 / 2) Measure.count pew kSw 1 kRw false
      - qF (1 / 2) Measure.count pew kSw 1 kRw (true, true)) ≠ 27 / 32
  rw [w_val, eta_val, vF_val, qF_val]
  norm_num [wstar, vstar, qstar]

theorem M9_ne : ¬ M9 =ᵐ[Pw] phiW := by
  refine not_ae_eq_of_atom (atom_ne true) (ω := ω0) ?_
  rw [phi_ω0]
  show wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw true / etaf pew pbw true true
    * ((1 : ℝ) + 1 / 2 * vF (1 / 2) Measure.count pew kSw 1 kRw true
      - qF (1 / 2) Measure.count pew kSw 1 kRw (true, true)) ≠ 45 / 32
  rw [w_val, eta_val, vF_val, qF_val]
  norm_num [wstar, vstar, qstar]

/-- **Theorem 3 holds non-vacuously on the witness** (every field satisfied). -/
theorem witness_isEIF :
    Pathwise.IsEfficientInfluenceFunction Pw (tangentM3 Pw Sw Aw Rw S'w)
      (witness_law.derivCLM (tangentM3 Pw Sw Aw Rw S'w)) witness_law.candidate.toL2ZeroMean :=
  witness_law.f04_isEIF

theorem witness_isEIF_M3b :
    Pathwise.IsEfficientInfluenceFunction Pw (tangentM3b Pw Sw Aw Rw S'w)
      (witness_law.derivCLM (tangentM3b Pw Sw Aw Rw S'w)) witness_law.candidate.toL2ZeroMean :=
  witness_law.f04_isEIF_M3b

/-- **No `L²₀` element whose representative is one of the wrong variants is the EIF** (on either
tangent space; variants that are not centred are not elements of `L²₀` at all). -/
theorem variants_not_isEIF (ψ : CandidateIF Pw)
    (hψ : ψ.raw = M1 ∨ ψ.raw = M2 ∨ ψ.raw = M3 ∨ ψ.raw = M5 ∨ ψ.raw = M6 ∨ ψ.raw = M9) :
    ¬ Pathwise.IsEfficientInfluenceFunction Pw (tangentM3 Pw Sw Aw Rw S'w)
        (witness_law.derivCLM (tangentM3 Pw Sw Aw Rw S'w)) ψ.toL2ZeroMean
      ∧ ¬ Pathwise.IsEfficientInfluenceFunction Pw (tangentM3b Pw Sw Aw Rw S'w)
        (witness_law.derivCLM (tangentM3b Pw Sw Aw Rw S'w)) ψ.toL2ZeroMean := by
  have hne : ¬ ψ.raw =ᵐ[Pw] phiW := by
    rcases hψ with h | h | h | h | h | h <;> rw [h]
    · exact M1_ne
    · exact M2_ne
    · exact M3_ne
    · exact M5_ne
    · exact M6_ne
    · exact M9_ne
  exact ⟨witness_law.not_isEIF_of_not_ae_eq ψ hne, witness_law.not_isEIF_M3b_of_not_ae_eq ψ hne⟩

/-- **The p. 23 display is a typo**: Lemma 1's identity with `p^{(0)}_{π_b}` in place of the
evaluation initial law `ν0` FAILS on the witness (for `f = 1_{true}`), while Eq. (11) holds. -/
theorem p23_display_fails :
    let f : Bool → ℝ := fun s => match s with | true => 1 | false => 0
    (1 / 2 : ℝ) * ∫ ω, wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw (Sw ω)
        * etaf pew pbw (Sw ω) (Aw ω) * f (S'w ω) ∂Pw
      - ∫ ω, wfun (1 / 2) Measure.count Measure.count nu0w pew fSw kSw (Sw ω) * f (Sw ω) ∂Pw
      + (1 - 1 / 2) * ∫ s, f s ∂(densM Measure.count fSw) ≠ 0 := by
  intro f
  have hf : Measurable f := measurable_of_countable _
  have hM : ∀ s, |f s| ≤ 1 := fun s => by cases s <;> norm_num [f]
  have h11 := witness_law.adjoint hf hM
  haveI : IsProbabilityMeasure (densM Measure.count fSw) := xiw_prob
  have e1 : ∫ s, f s ∂(densM Measure.count nu0w) = 1 := by
    rw [integral_densM_count nu0w f nu0w_dens.2.1]; norm_num [nu0w, f]
  have e2 : ∫ s, f s ∂(densM Measure.count fSw) = 1 / 2 := by
    rw [integral_densM_count fSw f (fun _ => by norm_num [fSw])]; norm_num [fSw, f]
  rw [e1] at h11
  rw [e2]
  intro h23
  linarith

end Witness

/-! ## Axiom audit -/

#print axioms qfun_bellman
#print axioms qfun_unique
#print axioms qfun_mem
#print axioms vfun_mem
#print axioms occState_isProb
#print axioms occState_flow
#print axioms integral_occState_flow
#print axioms occState_limit
#print axioms rhoVal_eq_tsum
#print axioms rhoVal_eq_occ
#print axioms rhoVal_limit
#print axioms DiscountedOPELaw.occS_isProb
#print axioms DiscountedOPELaw.occ_flow
#print axioms DiscountedOPELaw.occ_ac
#print axioms DiscountedOPELaw.eta_mem
#print axioms DiscountedOPELaw.qF_mem
#print axioms DiscountedOPELaw.vF_mem
#print axioms DiscountedOPELaw.qF_bellman
#print axioms DiscountedOPELaw.qF_unique
#print axioms DiscountedOPELaw.muS_sfinite
#print axioms DiscountedOPELaw.muS_isProb
#print axioms DiscountedOPELaw.kR_support
#print axioms DiscountedOPELaw.rbar_mem
#print axioms DiscountedOPELaw.integral_obs
#print axioms DiscountedOPELaw.condExp_R
#print axioms DiscountedOPELaw.condExp_vS'
#print axioms DiscountedOPELaw.markov_clause
#print axioms DiscountedOPELaw.w_ae_bdd
#print axioms DiscountedOPELaw.occSA_eq_withDensity
#print axioms DiscountedOPELaw.rnDeriv_occSA
#print axioms DiscountedOPELaw.integral_occSA_eq
#print axioms DiscountedOPELaw.rho_eq_E
#print axioms DiscountedOPELaw.adjoint
#print axioms DiscountedOPELaw.saLaw_ac
#print axioms DiscountedOPELaw.rho_limit
#print axioms DiscountedOPELaw.bellman_ae
#print axioms eif_unique
#print axioms DiscountedOPELaw.orth_T1_T2
#print axioms DiscountedOPELaw.orth_T1_T3
#print axioms DiscountedOPELaw.orth_T1_T4
#print axioms DiscountedOPELaw.orth_T2_T3
#print axioms DiscountedOPELaw.orth_T2_T4
#print axioms DiscountedOPELaw.orth_T3_T4
#print axioms DiscountedOPELaw.phiR_isBlk
#print axioms DiscountedOPELaw.phiS_isBlk
#print axioms DiscountedOPELaw.phiR_mem_T4
#print axioms DiscountedOPELaw.phiS_mem_T3
#print axioms DiscountedOPELaw.phi_repIn
#print axioms DiscountedOPELaw.phi_memLp
#print axioms DiscountedOPELaw.phi_mean_zero
#print axioms DiscountedOPELaw.hRepr_ae_eq
#print axioms DiscountedOPELaw.pathwise
#print axioms DiscountedOPELaw.f04_isEIF
#print axioms DiscountedOPELaw.f04_isEIF_M3b
#print axioms DiscountedOPELaw.f04_isEIF_closure
#print axioms DiscountedOPELaw.f04_isEIF_M3b_closure
#print axioms DiscountedOPELaw.not_isEIF_of_not_ae_eq
#print axioms DiscountedOPELaw.not_isEIF_M3b_of_not_ae_eq

#print axioms Witness.witness_law
#print axioms Witness.w_val
#print axioms Witness.qF_val
#print axioms Witness.rho_val
#print axioms Witness.phi_ne_zero
#print axioms Witness.M1_ne
#print axioms Witness.M2_ne
#print axioms Witness.M3_ne
#print axioms Witness.M5_ne
#print axioms Witness.M6_ne
#print axioms Witness.M9_ne
#print axioms Witness.witness_isEIF
#print axioms Witness.witness_isEIF_M3b
#print axioms Witness.variants_not_isEIF
#print axioms Witness.p23_display_fails


end AutoEIF.DiscountedOPE
