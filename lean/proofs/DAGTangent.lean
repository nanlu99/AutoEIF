/-
DAG (DECLARED CONDITIONAL-INDEPENDENCE) TANGENT BLOCKS: ORTHOGONALITY UNDER
DECLARED MARKOV CLAUSES AND THE BLOCKWISE PROJECTION.

This prelude fragment is assembled after Projection.lean and
FactorizedTangent.lean, with their imports hoisted, by the accompanying tests
and by the `dag_block_projection` route. It reuses those declarations rather
than duplicating their foundations.

SETTING. A factorisation p(v₀ … v_{n−1}) = ∏_j p(v_j | pa_j) in a topological
order. For a retained (free) factor j write
  * `G j = σ(pa_j)`               the parents (⊥ for a root),
  * `V j = σ(v_j)`                the factor's own variable,
  * `K j = σ(pa_j, v_j)`          what an element of block j reads,
  * `H j = σ(v₀ … v_{j−1})`       every coordinate before v_j.
Block j is `B_j = {u ∈ L²(P) : u is K j-measurable, E[u | G j] = 0}`.

THE DECLARED INDEPENDENCE IS A HYPOTHESIS, NEVER DERIVED. For each retained
block k, `MarkovClause P (G k) (H k) (V k)` says that for every event B of v_k,
P(B | v₀ … v_{k−1}) = P(B | pa_k) almost surely: the ordered local Markov
property v_k ⟂ (predecessors \ pa_k) | pa_k in conditional-expectation form.
For a chain factor (pa_k = all predecessors) the clause is trivially true
(`markovClause_of_eq`); for a strict-subset parent set it is exactly the
declared conditional independence, and every theorem below that needs it takes
it as an explicit hypothesis. Nothing here checks that a law satisfies it.

THE REDUCTION TO THE FULL-CHAIN MECHANISM, PROVED. Under the clause for block
k, every element u of B_k has E[u | H k] = E[u | G k] = 0
(`centred_history_of_markov`, from the π–λ argument `condExp_eq_of_markov`):
the DAG block B_k is a subset of the full-chain block of the topological
filtration. Every element of B_j with j < k is H k-measurable (K j ≤ H k). So
distinct retained blocks are orthogonal by conditioning on H k — the mechanism
of `FactorizedTangent.inner_eq_zero_of_condExp_eq_zero`
(`dag_blocks_orthogonal`). With orthogonality, the candidate
Σ_{j∈S} (E[h | K j] − E[h | G j]) lies in the span of the retained blocks
(`dagCandidate_mem_span`, no Markov clause needed) and satisfies the normal
equations against EVERY element of every retained block
(`dag_projection_normal_equations`), so it is the efficient influence function
relative to that span and the derivative ⟪h, ·⟫ (`dag_projection_isEIF`, via
`Projection.isEIF_of_normal_equations`). No telescoping is used, so the
derivative's representer needs only to be square-integrable.

THE MARKOV MACHINERY (§1–§2) IS LIFTED FROM MDP2Value.lean's
`AutoEIF.MarkovTangent` section (Kallus–Uehara M2), restated here under this
namespace so that a DAG certificate does not inline a decision-process model.
The original in MDP2Value.lean is kept; the two copies prove the same statements.

WHAT THIS FILE DOES NOT ESTABLISH.
  * SCORE ATTAINABILITY IS PARTLY OPEN. The span of the declared blocks is a
    geometric object. On a finite sample space every element of a declared
    block is the score of a QMD path inside the DAG model
    (`DAGScoreAttainability.declared_span_le_model_tangent`); that the closure
    of all the model's scores is this span is not proved, and nothing here
    proves either direction. A certificate built on this file is CONDITIONAL on
    the declared tangent geometry and on the declared independences.
  * The clauses are hypotheses. A law violating a declared independence makes
    the hypothesis false; the theorem is then silent about that law.
  * Parametric factor blocks (finite score spans) are not covered.
  * Nothing here proves the compiler's target derivative.
-/
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.PiSystem

open MeasureTheory
open scoped InnerProductSpace ENNReal NNReal

namespace AutoEIF.DAGTangent

open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AsymptoticStatistics.Core.Pathwise
open AutoEIF.FactorizedTangent (integral_eq_zero_of_condExp_eq_zero
  inner_eq_zero_of_condExp_eq_zero)
open AutoEIF.Projection (smulC smulC_toL2 addC addC_toL2 inner_candidate
  inner_eq_on_span isEIF_of_normal_equations)

/-! ## §1 Conditional-expectation tools (lifted from `AutoEIF.MarkovTangent`) -/

section CondExpTools

-- Every sub-σ-algebra is declared BEFORE the ambient `m₀`, so `m₀` is the last local
-- `MeasurableSpace` and instance search never picks a sub-σ-algebra.
variable {Ω : Type*} {m G H V K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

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

/-- `∫ X·Y = ∫ X·E[Y | m]` for `X` `m`-measurable and integrable, `Y` bounded. -/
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

/-- `∫ Z·f = ∫ Z·E[f | m]` for `Z` `m`-measurable and bounded, `f` integrable. -/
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

/-! ## §2 The Markov clause (lifted from `AutoEIF.MarkovTangent`) -/

section Markov

variable {Ω : Type*} {m G H V K m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- **The Markov clause**, the conditional-expectation form of a conditional
independence: `P(B | H) = P(B | G)` a.s. for every event `B` of `V`. With
`G = σ(pa)`, `H = σ(predecessors)`, `V = σ(v)` it is the declared
`v ⟂ (predecessors \ pa) | pa`. -/
def MarkovClause (P : Measure[m₀] Ω) (G H V : MeasurableSpace Ω) : Prop :=
  ∀ s, MeasurableSet[V] s → P[ind s | H] =ᵐ[P] P[ind s | G]

/-- A clause whose history is its present is trivially true (a chain factor). -/
theorem markovClause_of_eq (h : H = G) : MarkovClause P G H V := by
  intro s _
  subst h
  exact Filter.EventuallyEq.rfl

/-- **The present screens off the past (dual form).** Under the Markov clause, for
a HISTORY-measurable integrable `f`: `E[f | G ⊔ V] = E[f | G]`. π–λ over the
rectangles `a ∩ b` (`a ∈ G`, `b ∈ V`). -/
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

/-- **A function of (present, new variable) has the same conditional expectation given
the history as given the present.** Under the Markov clause, for every integrable
`(G ⊔ V)`-measurable `u`: `E[u | H] = E[u | G]`. -/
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

/-- **The DAG reduction.** Under the clause, an element of the DAG block
`B(v | pa)` — `K`-measurable with `K ≤ σ(pa) ⊔ σ(v)` and centred given `pa` — is
centred given the WHOLE history: it lies in the full-chain block of the
topological filtration. -/
theorem centred_history_of_markov [IsProbabilityMeasure P]
    (hGH : G ≤ H) (hH : H ≤ m₀) (hV : V ≤ m₀) (hKV : K ≤ G ⊔ V)
    (hcl : MarkovClause P G H V)
    {u : Ω → ℝ} (hu : StronglyMeasurable[K] u) (hui : Integrable u P)
    (hc : P[u | G] =ᵐ[P] 0) :
    P[u | H] =ᵐ[P] 0 :=
  (condExp_eq_of_markov hGH hH hV hcl (hu.mono hKV) hui).trans hc

end Markov

/-! ## §3 Sub-σ-algebras generated by coordinate tuples

Generated certificates spell `σ(pa)` as the comap of the coordinate tuple. These
two lemmas discharge the containments between such σ-algebras from an explicit
projection, so no containment is assumed. -/

section Comap

variable {Ω β γ : Type*}

/-- `σ(p ∘ g) ≤ σ(g)` for a measurable `p`: a sub-tuple generates less. -/
theorem comap_le_comap_of_comp [mβ : MeasurableSpace β] [mγ : MeasurableSpace γ]
    (f : Ω → β) (g : Ω → γ) (p : γ → β) (hp : Measurable p) (hfg : f = p ∘ g) :
    MeasurableSpace.comap f mβ ≤ MeasurableSpace.comap g mγ := by
  subst hfg
  rw [← MeasurableSpace.comap_comp]
  exact MeasurableSpace.comap_mono hp.comap_le

/-- `σ(f, g) ≤ σ(f) ⊔ σ(g)` (in fact equal). -/
theorem comap_pair_le_sup [mβ : MeasurableSpace β] [mγ : MeasurableSpace γ]
    (f : Ω → β) (g : Ω → γ) :
    MeasurableSpace.comap (fun ω => (f ω, g ω)) inferInstance ≤
      MeasurableSpace.comap f mβ ⊔ MeasurableSpace.comap g mγ := by
  show MeasurableSpace.comap (fun ω => (f ω, g ω))
      (mβ.comap Prod.fst ⊔ mγ.comap Prod.snd) ≤ _
  rw [MeasurableSpace.comap_sup, MeasurableSpace.comap_comp, MeasurableSpace.comap_comp]
  exact le_rfl

end Comap

/-! ## §4 DAG blocks, the blockwise candidate, and the projection theorem -/

section DAG

-- Single sub-σ-algebras are declared BEFORE the ambient `m₀` (the convention of §1–§2),
-- so instance search for `MeasurableSpace Ω` always finds `m₀`.
variable {Ω : Type*} {Gb Kb Gj Kj Gk Kk Hk Vk m₀ : MeasurableSpace Ω}
variable {P : Measure[m₀] Ω} [IsProbabilityMeasure P]

/-- A raw representative of the DAG block `B(v | pa)`: `K`-measurable
(`K = σ(pa, v)`), square integrable, and centred given `G = σ(pa)`. -/
structure MemDAGBlock {m₀ : MeasurableSpace Ω} (P : Measure[m₀] Ω) (G K : MeasurableSpace Ω)
    (u : Ω → ℝ) : Prop where
  meas : StronglyMeasurable[K] u
  sq : MemLp u 2 P
  centred : P[u | G] =ᵐ[P] 0

/-- All directions in every retained block, independently of any representer.
This is the declared DAG tangent geometry `T = span ⋃_{j∈S} B_j`. -/
def dagGenerators (G K : ℕ → MeasurableSpace Ω) (S : Finset ℕ) :
    Set ↥(L2ZeroMean P) :=
  {b | ∃ j ∈ S, ∃ c : CandidateIF P, MemDAGBlock P (G j) (K j) c.raw ∧ b = c.toL2ZeroMean}

/-- `E[f | K] − E[f | G]` is centred given `G` whenever `G ≤ K`. -/
theorem block_centred (hGK : Gb ≤ Kb) (hK : Kb ≤ m₀) (f : Ω → ℝ) :
    P[(P[f | Kb]) - (P[f | Gb]) | Gb] =ᵐ[P] 0 := by
  have h1 : P[(P[f | Kb]) - (P[f | Gb]) | Gb]
      =ᵐ[P] P[P[f | Kb] | Gb] - P[P[f | Gb] | Gb] :=
    condExp_sub integrable_condExp integrable_condExp _
  have h2 : P[P[f | Kb] | Gb] =ᵐ[P] P[f | Gb] := condExp_condExp_of_le hGK hK
  have h3 : P[P[f | Gb] | Gb] =ᵐ[P] P[f | Gb] := condExp_condExp_of_le le_rfl (hGK.trans hK)
  filter_upwards [h1, h2, h3] with ω e1 e2 e3
  rw [e1]
  simp [Pi.sub_apply, e2, e3]

/-- Each block summand really is an element of its block (no Markov clause). -/
theorem block_memDAGBlock (hGK : Gb ≤ Kb) (hK : Kb ≤ m₀)
    {f : Ω → ℝ} (hf : MemLp f 2 P) :
    MemDAGBlock P Gb Kb ((P[f | Kb]) - (P[f | Gb])) where
  meas := stronglyMeasurable_condExp.sub (stronglyMeasurable_condExp.mono hGK)
  sq := hf.condExp.sub hf.condExp
  centred := block_centred hGK hK f

/-- One block summand as a candidate. Its mean is zero because both conditional
expectations integrate to `∫ f`. -/
noncomputable def blockCandidate (G K : ℕ → MeasurableSpace Ω) (j : ℕ)
    (hG : G j ≤ m₀) (hK : K j ≤ m₀) {f : Ω → ℝ} (hf : MemLp f 2 P) : CandidateIF P where
  raw := (P[f | K j]) - (P[f | G j])
  memLp2 := hf.condExp.sub hf.condExp
  mean_zero := by
    have e : (∫ ω, ((P[f | K j]) - (P[f | G j])) ω ∂P)
        = (∫ ω, (P[f | K j]) ω ∂P) - ∫ ω, (P[f | G j]) ω ∂P :=
      integral_sub integrable_condExp integrable_condExp
    rw [e, integral_condExp hK, integral_condExp hG, sub_self]

/-- **The DAG candidate** `Σ_{j∈S} (E[f | K j] − E[f | G j])`, the closed form the
factorisation compiler emits (`project_symbolic.project_factorized`). -/
noncomputable def dagCandidate (G K : ℕ → MeasurableSpace Ω) (S : Finset ℕ)
    (hG : ∀ j ∈ S, G j ≤ m₀) (hK : ∀ j ∈ S, K j ≤ m₀)
    {f : Ω → ℝ} (hf : MemLp f 2 P) : CandidateIF P where
  raw := fun ω => ∑ j ∈ S, ((P[f | K j]) ω - (P[f | G j]) ω)
  memLp2 := memLp_finset_sum S (fun j _ => hf.condExp.sub hf.condExp)
  mean_zero := by
    have hi : ∀ j ∈ S, Integrable (fun ω => (P[f | K j]) ω - (P[f | G j]) ω) P :=
      fun j _ => integrable_condExp.sub integrable_condExp
    rw [integral_finset_sum S hi]
    refine Finset.sum_eq_zero (fun j hj => ?_)
    exact (blockCandidate (P := P) G K j (hG j hj) (hK j hj) hf).mean_zero

private theorem candidate_toL2_eq_of_ae {c d : CandidateIF P}
    (heq : c.raw =ᵐ[P] d.raw) : c.toL2ZeroMean = d.toL2ZeroMean := by
  apply Subtype.ext
  apply Lp.ext
  exact c.coeFn_toL2ZeroMean.trans (heq.trans d.coeFn_toL2ZeroMean.symm)

/-- Peeling one block off the candidate. -/
theorem dagCandidate_insert_toL2 (G K : ℕ → MeasurableSpace Ω) {a : ℕ} {T : Finset ℕ}
    (ha : a ∉ T) (hG : ∀ j ∈ insert a T, G j ≤ m₀) (hK : ∀ j ∈ insert a T, K j ≤ m₀)
    {f : Ω → ℝ} (hf : MemLp f 2 P) :
    (dagCandidate G K (insert a T) hG hK hf).toL2ZeroMean =
      (blockCandidate (P := P) G K a (hG a (Finset.mem_insert_self a T))
          (hK a (Finset.mem_insert_self a T)) hf).toL2ZeroMean +
        (dagCandidate G K T (fun j hj => hG j (Finset.mem_insert_of_mem hj))
          (fun j hj => hK j (Finset.mem_insert_of_mem hj)) hf).toL2ZeroMean := by
  rw [← addC_toL2]
  apply candidate_toL2_eq_of_ae
  exact Filter.Eventually.of_forall (fun ω => by
    simp only [dagCandidate, addC, blockCandidate, Finset.sum_insert ha, Pi.sub_apply])

/-- **Membership** is constructed from the retained blocks, not assumed, and needs
no Markov clause. -/
theorem dagCandidate_mem_span (G K : ℕ → MeasurableSpace Ω) (S : Finset ℕ)
    (hGK : ∀ j ∈ S, G j ≤ K j) (hG : ∀ j ∈ S, G j ≤ m₀) (hK : ∀ j ∈ S, K j ≤ m₀)
    {f : Ω → ℝ} (hf : MemLp f 2 P) :
    (dagCandidate G K S hG hK hf).toL2ZeroMean ∈
      Submodule.span ℝ (dagGenerators (P := P) G K S) := by
  classical
  suffices key : ∀ T : Finset ℕ, T ⊆ S → ∀ (hGT : ∀ j ∈ T, G j ≤ m₀)
      (hKT : ∀ j ∈ T, K j ≤ m₀),
      (dagCandidate G K T hGT hKT hf).toL2ZeroMean ∈
        Submodule.span ℝ (dagGenerators (P := P) G K S) from
    key S (Finset.Subset.refl S) hG hK
  intro T
  induction T using Finset.induction_on with
  | empty =>
      intro _ hGT hKT
      have hz : (((0 : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] 0 := by
        simpa using Lp.coeFn_zero ℝ 2 P
      have h0 : (dagCandidate G K ∅ hGT hKT hf).toL2ZeroMean = 0 := by
        apply Subtype.ext
        apply Lp.ext
        refine (CandidateIF.coeFn_toL2ZeroMean _).trans (Filter.EventuallyEq.trans ?_ hz.symm)
        exact Filter.Eventually.of_forall (fun ω => by simp [dagCandidate])
      rw [h0]
      exact Submodule.zero_mem _
  | @insert a T ha ih =>
      intro hTS hGT hKT
      have haS : a ∈ S := hTS (Finset.mem_insert_self a T)
      rw [dagCandidate_insert_toL2 G K ha hGT hKT hf]
      apply Submodule.add_mem
      · apply Submodule.subset_span
        exact ⟨a, haS, _, block_memDAGBlock (hGK a haS) (hK a haS) hf, rfl⟩
      · exact ih (fun j hj => hTS (Finset.mem_insert_of_mem hj)) _ _

/-- **Distinct retained DAG blocks are orthogonal under the declared clause of the
LATER block.** An element `w` of `B_k` is centred given the history `H k`
(`centred_history_of_markov`), and an element `u` of `B_j`, `j < k`, is
`H k`-measurable; conditioning the product on `H k` kills it. -/
theorem dag_blocks_orthogonal (hGH : Gk ≤ Hk) (hH : Hk ≤ m₀) (hV : Vk ≤ m₀) (hKV : Kk ≤ Gk ⊔ Vk)
    (hord : Kj ≤ Hk) (hcl : MarkovClause P Gk Hk Vk)
    {u w : Ω → ℝ} (hu : MemDAGBlock P Gj Kj u) (hw : MemDAGBlock P Gk Kk w) :
    ∫ ω, u ω * w ω ∂P = 0 := by
  have hwi : Integrable w P := hw.sq.integrable (by norm_num)
  have hcent : P[w | Hk] =ᵐ[P] 0 :=
    centred_history_of_markov hGH hH hV hKV hcl hw.meas hwi hw.centred
  exact inner_eq_zero_of_condExp_eq_zero hH (hu.meas.mono hord) hwi
    (MemLp.integrable_mul hu.sq hw.sq) hcent

/-- The diagonal term: against an element `w` of `B(v | pa)`, the block summand
`E[f | K] − E[f | G]` has the same inner product as `f` itself. No Markov clause. -/
theorem block_inner_eq (hGK : Gb ≤ Kb) (hK : Kb ≤ m₀)
    {f w : Ω → ℝ} (hf : MemLp f 2 P) (hw : MemDAGBlock P Gb Kb w) :
    ∫ ω, ((P[f | Kb]) ω - (P[f | Gb]) ω) * w ω ∂P = ∫ ω, f ω * w ω ∂P := by
  have hG : Gb ≤ m₀ := hGK.trans hK
  have hwi : Integrable w P := hw.sq.integrable (by norm_num)
  have hfi : Integrable f P := hf.integrable (by norm_num)
  have hwf : Integrable (w * f) P := MemLp.integrable_mul hw.sq hf
  -- `∫ E[f | K]·w = ∫ f·w`: pull the K-measurable `w` out of `E[w·f | K]`.
  have hpull : P[w * f | Kb] =ᵐ[P] w * P[f | Kb] :=
    condExp_mul_of_stronglyMeasurable_left hw.meas hwf hfi
  have e1 : ∫ ω, (P[f | Kb]) ω * w ω ∂P = ∫ ω, f ω * w ω ∂P := by
    calc ∫ ω, (P[f | Kb]) ω * w ω ∂P = ∫ ω, (w * P[f | Kb]) ω ∂P := by
          congr 1; funext ω; simp only [Pi.mul_apply]; ring
      _ = ∫ ω, (P[w * f | Kb]) ω ∂P := integral_congr_ae hpull.symm
      _ = ∫ ω, (w * f) ω ∂P := integral_condExp hK
      _ = ∫ ω, f ω * w ω ∂P := by congr 1; funext ω; simp only [Pi.mul_apply]; ring
  -- `∫ E[f | G]·w = 0`: `w` is centred given `G`.
  have e2 : ∫ ω, (P[f | Gb]) ω * w ω ∂P = 0 :=
    inner_eq_zero_of_condExp_eq_zero hG stronglyMeasurable_condExp hwi
      (MemLp.integrable_mul hf.condExp hw.sq) hw.centred
  have hi1 : Integrable (fun ω => (P[f | Kb]) ω * w ω) P :=
    MemLp.integrable_mul hf.condExp hw.sq
  have hi2 : Integrable (fun ω => (P[f | Gb]) ω * w ω) P :=
    MemLp.integrable_mul hf.condExp hw.sq
  calc ∫ ω, ((P[f | Kb]) ω - (P[f | Gb]) ω) * w ω ∂P
      = ∫ ω, ((P[f | Kb]) ω * w ω - (P[f | Gb]) ω * w ω) ∂P := by
        congr 1; funext ω; ring
    _ = (∫ ω, (P[f | Kb]) ω * w ω ∂P) - ∫ ω, (P[f | Gb]) ω * w ω ∂P :=
        integral_sub hi1 hi2
    _ = ∫ ω, f ω * w ω ∂P := by rw [e1, e2, sub_zero]

/-- The centred representer `h − E[h]` as a candidate. -/
noncomputable def centredCandidate {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P) : CandidateIF P where
  raw := fun ω => hRaw ω - ∫ ω', hRaw ω' ∂P
  memLp2 := hh.sub (memLp_const _)
  mean_zero := by
    rw [integral_sub (hh.integrable (by norm_num)) (integrable_const _), integral_const]
    simp

/-- **Normal equations against the WHOLE span of the retained DAG blocks**, under the
declared Markov clauses. -/
theorem dag_projection_normal_equations (G K H V : ℕ → MeasurableSpace Ω) (S : Finset ℕ)
    (hG : ∀ j ∈ S, G j ≤ m₀) (hK : ∀ j ∈ S, K j ≤ m₀)
    (hH : ∀ j ∈ S, H j ≤ m₀) (hV : ∀ j ∈ S, V j ≤ m₀)
    (hGK : ∀ j ∈ S, G j ≤ K j) (hGH : ∀ j ∈ S, G j ≤ H j)
    (hKV : ∀ j ∈ S, K j ≤ G j ⊔ V j)
    (hord : ∀ j ∈ S, ∀ k ∈ S, j < k → K j ≤ H k)
    (hcl : ∀ k ∈ S, MarkovClause P (G k) (H k) (V k))
    {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P) :
    ∀ s ∈ Submodule.span ℝ (dagGenerators (P := P) G K S),
      ⟪(dagCandidate G K S hG hK hh).toL2ZeroMean, s⟫_ℝ =
        ⟪(centredCandidate hh).toL2ZeroMean, s⟫_ℝ := by
  apply inner_eq_on_span
  rintro b ⟨k, hk, c, hc, rfl⟩
  rw [inner_candidate, inner_candidate]
  -- Each off-diagonal block is orthogonal to `c`.
  have hoff : ∀ j ∈ S, j ≠ k →
      ∫ ω, ((P[hRaw | K j]) ω - (P[hRaw | G j]) ω) * c.raw ω ∂P = 0 := by
    intro j hj hjk
    have hb : MemDAGBlock P (G j) (K j) ((P[hRaw | K j]) - (P[hRaw | G j])) :=
      block_memDAGBlock (hGK j hj) (hK j hj) hh
    rcases lt_or_gt_of_ne hjk with hlt | hgt
    · exact dag_blocks_orthogonal (hGH k hk) (hH k hk) (hV k hk) (hKV k hk)
        (hord j hj k hk hlt) (hcl k hk) hb hc
    · have hz := dag_blocks_orthogonal (hGH j hj) (hH j hj) (hV j hj) (hKV j hj)
        (hord k hk j hj hgt) (hcl j hj) hc hb
      calc ∫ ω, ((P[hRaw | K j]) ω - (P[hRaw | G j]) ω) * c.raw ω ∂P
          = ∫ ω, c.raw ω * ((P[hRaw | K j]) - (P[hRaw | G j])) ω ∂P := by
            congr 1; funext ω; simp only [Pi.sub_apply]; ring
        _ = 0 := hz
  have hint : ∀ j ∈ S,
      Integrable (fun ω => ((P[hRaw | K j]) ω - (P[hRaw | G j]) ω) * c.raw ω) P :=
    fun j _ => MemLp.integrable_mul (hh.condExp.sub hh.condExp) c.memLp2
  have hsplit : ∫ ω, (dagCandidate G K S hG hK hh).raw ω * c.raw ω ∂P
      = ∑ j ∈ S, ∫ ω, ((P[hRaw | K j]) ω - (P[hRaw | G j]) ω) * c.raw ω ∂P := by
    rw [← integral_finset_sum S hint]
    congr 1
    funext ω
    simp only [dagCandidate]
    rw [Finset.sum_mul]
  rw [hsplit, Finset.sum_eq_single k (fun j hj hjk => hoff j hj hjk)
    (fun hk' => False.elim (hk' hk)),
    block_inner_eq (hGK k hk) (hK k hk) hh hc]
  -- The centred representer: `∫ (h − E h)·c = ∫ h·c` because `c` is mean zero.
  have hci : Integrable c.raw P := c.memLp2.integrable (by norm_num)
  have hhc : Integrable (fun ω => hRaw ω * c.raw ω) P := MemLp.integrable_mul hh c.memLp2
  calc ∫ ω, hRaw ω * c.raw ω ∂P
      = (∫ ω, hRaw ω * c.raw ω ∂P) - (∫ ω', hRaw ω' ∂P) * ∫ ω, c.raw ω ∂P := by
        rw [c.mean_zero, mul_zero, sub_zero]
    _ = ∫ ω, (centredCandidate hh).raw ω * c.raw ω ∂P := by
        simp only [centredCandidate]
        rw [← integral_const_mul, ← integral_sub hhc (hci.const_mul _)]
        congr 1; funext ω; ring

/-- **The DAG projection certificate.** Under the declared Markov clauses, the
blockwise candidate is the efficient influence function relative to the declared
DAG span and the derivative represented by `h`. The derivative hypothesis binds the
independent representer `h`, never the returned candidate. -/
theorem dag_projection_isEIF (G K H V : ℕ → MeasurableSpace Ω) (S : Finset ℕ)
    (hG : ∀ j ∈ S, G j ≤ m₀) (hK : ∀ j ∈ S, K j ≤ m₀)
    (hH : ∀ j ∈ S, H j ≤ m₀) (hV : ∀ j ∈ S, V j ≤ m₀)
    (hGK : ∀ j ∈ S, G j ≤ K j) (hGH : ∀ j ∈ S, G j ≤ H j)
    (hKV : ∀ j ∈ S, K j ≤ G j ⊔ V j)
    (hord : ∀ j ∈ S, ∀ k ∈ S, j < k → K j ≤ H k)
    (hcl : ∀ k ∈ S, MarkovClause P (G k) (H k) (V k))
    {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P)
    (dψ : ↥(Submodule.span ℝ (dagGenerators (P := P) G K S)) →L[ℝ] ℝ)
    (hd : ∀ g : ↥(Submodule.span ℝ (dagGenerators (P := P) G K S)),
      dψ g = ⟪hh.toLp hRaw, ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ) :
    IsEfficientInfluenceFunction P (Submodule.span ℝ (dagGenerators (P := P) G K S)) dψ
      (dagCandidate G K S hG hK hh).toL2ZeroMean := by
  apply isEIF_of_normal_equations hh hd (hC := centredCandidate hh)
    (φ := dagCandidate G K S hG hK hh)
  · intro ω
    rfl
  · intro b hb
    exact dag_projection_normal_equations G K H V S hG hK hH hV hGK hGH hKV hord hcl hh
      b (Submodule.subset_span hb)
  · exact dagCandidate_mem_span G K S hGK hG hK hh

/-- The omitted part is orthogonal to the whole declared span. -/
theorem dag_projection_residual_orthogonal (G K H V : ℕ → MeasurableSpace Ω) (S : Finset ℕ)
    (hG : ∀ j ∈ S, G j ≤ m₀) (hK : ∀ j ∈ S, K j ≤ m₀)
    (hH : ∀ j ∈ S, H j ≤ m₀) (hV : ∀ j ∈ S, V j ≤ m₀)
    (hGK : ∀ j ∈ S, G j ≤ K j) (hGH : ∀ j ∈ S, G j ≤ H j)
    (hKV : ∀ j ∈ S, K j ≤ G j ⊔ V j)
    (hord : ∀ j ∈ S, ∀ k ∈ S, j < k → K j ≤ H k)
    (hcl : ∀ k ∈ S, MarkovClause P (G k) (H k) (V k))
    {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P) :
    ∀ s ∈ Submodule.span ℝ (dagGenerators (P := P) G K S),
      ⟪(centredCandidate hh).toL2ZeroMean - (dagCandidate G K S hG hK hh).toL2ZeroMean,
        s⟫_ℝ = 0 := by
  intro s hs
  have hsub :
      ⟪(centredCandidate hh).toL2ZeroMean - (dagCandidate G K S hG hK hh).toL2ZeroMean, s⟫_ℝ =
        ⟪(centredCandidate hh).toL2ZeroMean, s⟫_ℝ -
          ⟪(dagCandidate G K S hG hK hh).toL2ZeroMean, s⟫_ℝ :=
    inner_sub_left _ _ _
  rw [hsub,
    dag_projection_normal_equations G K H V S hG hK hH hV hGK hGH hKV hord hcl hh s hs,
    sub_self]

/-! ## §5 Non-vacuity

The hypotheses are satisfiable by every law of the DAG model, and the blocks are
inhabited: `block_memDAGBlock` builds an element of every block from an arbitrary
square-integrable `f`. A chain factor's clause is `markovClause_of_eq`. -/

#print axioms markovClause_of_eq
#print axioms condExp_sup_eq_of_markov
#print axioms condExp_eq_of_markov
#print axioms centred_history_of_markov
#print axioms comap_le_comap_of_comp
#print axioms comap_pair_le_sup
#print axioms block_memDAGBlock
#print axioms dagCandidate_mem_span
#print axioms dag_blocks_orthogonal
#print axioms block_inner_eq
#print axioms dag_projection_normal_equations
#print axioms dag_projection_isEIF
#print axioms dag_projection_residual_orthogonal

end DAG

end AutoEIF.DAGTangent
