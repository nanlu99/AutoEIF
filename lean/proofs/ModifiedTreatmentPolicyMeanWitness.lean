/-
# The prelude's hypotheses are satisfiable, and not degenerately

WHY THIS FILE EXISTS. A theorem whose hypotheses nothing satisfies compiles,
prints a clean axiom list, and says nothing (compare
`PsiDeriv.forall_t_pos_forces_zero`), and
`ModifiedTreatmentPolicyMean.lean` quantifies over an interacting premise set: a
discrete law with mass function `f_{A,L}`, strict cell positivity, a
sub-σ-algebra that sees `(A, L)`, an `L²` outcome, and a conditional-mean
identity pinning the regression symbol to the law. That those can all hold at
once is a claim, and this file is its proof.

It exhibits one law on twelve atoms and discharges every hypothesis at it, plus
three non-degeneracy facts that a merely-consistent witness would not have:

* the conditioning σ-algebra is STRICTLY between `⊥` and the full one, so the
  conditional expectation is a genuine average and not an identity —
  `mCell_strictly_intermediate`;
* the intervention density ratio is NOT constant: it is `0`, `1` and `2` at the
  three exposure levels — `ratioW_zero`, `ratioW_one`, `ratioW_two`. A witness
  with `r ≡ 1` would satisfy the hypotheses while making the weighting step
  vacuous, and the policy `d` would be invisible;
* the candidate is not the zero function — `candidate_ne_zero`.

WHAT IT DOES NOT DO. It certifies nothing about any candidate; there is no
`CandidateIF`, no tangent space and no `IsEfficientInfluenceFunction` here. It
says only that the premise set of `ModifiedTreatmentPolicyMean.lean` is
inhabited.

The `Cell × Bool` construction follows `FixedReferenceMeanWitness.lean`, and
`condExp_fst` is that file's proof adapted from a two-point first coordinate to
the six-point exposure/covariate cell. As there, the definitions of the core
file are RESTATED rather than imported: `lean/proofs/*.lean` are not built into
oleans and each file has to stand alone.

## The law

Twelve equiprobable atoms `((A, L), V)` with `A ∈ Fin 3`, `L ∈ Fin 2`,
`V ∈ Bool`. So `f_{A,L}(a,l) = 1/6` on every cell (cell positivity holds with
`ε = 1/6`), the outcome is `Y = A + sgn(V)`, and the true regression is
`m(a,l) = a`. The policy is `d = (0 ↦ 1, 1 ↦ 2, 2 ↦ 2)`, i.e. `min(a+1, 2)` —
`dPol_spec` proves that, so the map really is the capped `δ = 1` shift of
Díaz, Williams, Hoffman and Schenck (2023), Example 2, and not some other map.

The estimand is then `θ = E[m(d(A), L)] = (1 + 2 + 2)/3 = 5/3`
(`target_value`).
-/
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Fin

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.ModifiedTreatmentPolicyMeanWitness

/-! ## The law -/

/-- The `(exposure, covariate)` cell: six values. -/
abbrev Cell := Fin 3 × Fin 2

/-- Twelve atoms: a cell and an unobserved fair sign. -/
abbrev Atom := Cell × Bool

/-- The uniform law on the twelve atoms. -/
noncomputable def unif : Measure Atom := (12 : ℝ≥0∞)⁻¹ • Measure.count

instance : IsProbabilityMeasure unif := by
  constructor
  have h : Measure.count (Set.univ : Set Atom) = 12 := by
    rw [Measure.count_univ]
    simp
  rw [unif, Measure.smul_apply, smul_eq_mul, h]
  rw [ENNReal.inv_mul_cancel] <;> norm_num

theorem unif_real_singleton (x : Atom) : unif.real {x} = 1 / 12 := by
  rw [measureReal_def, unif, Measure.smul_apply, smul_eq_mul,
    Measure.count_singleton, mul_one]
  norm_num

theorem integrable_atom (f : Atom → ℝ) : Integrable f unif := Integrable.of_finite

/-! ## The observation -/

/-- `±1` from a Boolean coordinate. -/
noncomputable def sgn (b : Bool) : ℝ := if b then 1 else -1

/-- The exposure. -/
def Ac (ω : Atom) : Fin 3 := ω.1.1

/-- The covariate. -/
def Lc (ω : Atom) : Fin 2 := ω.1.2

/-- The outcome `Y = A + sgn(V)`: bounded, and NOT a function of `(A, L)`. -/
noncomputable def Yc (ω : Atom) : ℝ := (ω.1.1.val : ℝ) + sgn ω.2

/-- The joint mass of `(A, L)`: uniform on the six cells. -/
noncomputable def fALFun : Fin 3 → Fin 2 → ℝ := fun _ _ => 1 / 6

/-- The true regression `m(a,l) = E[Y | A = a, L = l] = a`. -/
noncomputable def mFun : Fin 3 → Fin 2 → ℝ := fun a _ => (a.val : ℝ)

/-- The modified treatment policy: the capped `δ = 1` shift. -/
def dPol : Fin 3 → Fin 3 := fun a => if a.val = 0 then 1 else 2

/-- **The policy really is `min(a+1, 2)`.** Stated because `Fin 3` addition
wraps — `2 + 1 = 0` there — so the capped shift cannot be written as `a + 1` and
has to be pinned against its intended meaning. -/
theorem dPol_spec : ∀ a : Fin 3, (dPol a).val = min (a.val + 1) 2 := by decide

@[simp] theorem dPol_zero : dPol 0 = 1 := by decide
@[simp] theorem dPol_one : dPol 1 = 2 := by decide
@[simp] theorem dPol_two : dPol 2 = 2 := by decide

/-! The three exposure levels are distinct. `norm_num` does not decide equality
of `Fin` literals on its own, so the facts the sums below need are named. -/

@[simp] theorem fin3_one_ne_zero : ¬((1 : Fin 3) = 0) := by decide
@[simp] theorem fin3_two_ne_zero : ¬((2 : Fin 3) = 0) := by decide
@[simp] theorem fin3_two_ne_one : ¬((2 : Fin 3) = 1) := by decide
@[simp] theorem fin3_one_ne_two : ¬((1 : Fin 3) = 2) := by decide

/-! ## The σ-algebras -/

/-- The ambient σ-algebra, NAMED. `(inferInstance : MeasurableSpace Atom)`
cannot be used inside the existential below: `mSub` is bound there, Lean puts
every local of class type into the instance set, and the search then returns
`mSub` — producing `mSub ≤ mSub`, which is trivially true and says nothing. -/
@[reducible] def mFull : MeasurableSpace Atom := inferInstance

/-- `σ(A, L)`. -/
@[reducible] def mCell : MeasurableSpace Atom :=
  MeasurableSpace.comap Prod.fst (inferInstance : MeasurableSpace Cell)

theorem mCell_le : mCell ≤ mFull := measurable_fst.comap_le

theorem measurable_fst_mCell : Measurable[mCell] (Prod.fst : Atom → Cell) :=
  measurable_iff_comap_le.mpr le_rfl

/-- **The conditioning σ-algebra is strictly intermediate.** It sees the
exposure and does not see the sign `V`, so conditioning on it is a genuine
average. -/
theorem mCell_strictly_intermediate :
    MeasurableSet[mCell] {ω : Atom | ω.1.1 = 0}
      ∧ ¬ MeasurableSet[mCell] {ω : Atom | ω.2 = true} := by
  constructor
  · exact ⟨{c : Cell | c.1 = 0}, MeasurableSet.of_discrete, by ext ⟨c, b⟩; simp⟩
  · rintro ⟨u, -, hu⟩
    have h1 : ((((0 : Fin 3), (0 : Fin 2)), true) : Atom) ∈ Prod.fst ⁻¹' u := by
      rw [hu]; simp
    have h2 : ((((0 : Fin 3), (0 : Fin 2)), false) : Atom) ∉ Prod.fst ⁻¹' u := by
      rw [hu]; simp
    exact h2 h1

/-- Conditioning on the cell averages over the sign. -/
theorem condExp_fst (g : Atom → ℝ) :
    unif[g | mCell] =ᵐ[unif] fun ω => (g (ω.1, true) + g (ω.1, false)) / 2 := by
  refine (ae_eq_condExp_of_forall_setIntegral_eq mCell_le (integrable_atom g)
    (fun s _ _ => (integrable_atom _).integrableOn)
    (fun s hs _ => ?_) ?_).symm
  · obtain ⟨u, -, rfl⟩ := hs
    rw [← integral_indicator (MeasurableSet.of_discrete),
      ← integral_indicator (MeasurableSet.of_discrete),
      integral_fintype (integrable_atom _),
      integral_fintype (integrable_atom _)]
    simp only [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun l _ => ?_
    by_cases hc : ((a, l) : Cell) ∈ u <;>
      simp [unif_real_singleton, Set.mem_preimage, hc]
    all_goals try ring
  · exact ((Measurable.of_discrete
      (f := fun c : Cell => (g (c, true) + g (c, false)) / 2)).comp
      measurable_fst_mCell).aestronglyMeasurable

/-! ## Each hypothesis, at this law -/

/-- Every function of `(A, L)` is measurable for the conditioning σ-algebra. -/
theorem h_meas (g : Fin 3 → Fin 2 → ℝ) :
    StronglyMeasurable[mCell] (fun ω : Atom => g (Ac ω) (Lc ω)) :=
  ((Measurable.of_discrete (f := fun c : Cell => g c.1 c.2)).comp
    measurable_fst_mCell).stronglyMeasurable

/-- **The discrete-law hypothesis.** The pushforward of `unif` under `(A, L)`
has mass function `fALFun`. -/
theorem h_law (g : Fin 3 → Fin 2 → ℝ) :
    ∫ ω, g (Ac ω) (Lc ω) ∂unif = ∑ a, ∑ l, g a l * fALFun a l := by
  rw [integral_fintype (integrable_atom _), Fintype.sum_prod_type]
  simp only [unif_real_singleton, smul_eq_mul, Fintype.sum_bool, Ac, Lc, fALFun]
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun l _ => ?_
  ring

/-- **Cell positivity**, with `ε = 1/6`. -/
theorem h_pos : ∀ a l, 0 < fALFun a l := by
  intro a l
  norm_num [fALFun]

theorem Yc_bounded : ∀ ω, ‖Yc ω‖ ≤ 3 := by
  rintro ⟨⟨a, l⟩, b⟩
  fin_cases a <;> cases b <;>
    norm_num [Yc, sgn, Real.norm_eq_abs]

/-- **The outcome is square integrable.** -/
theorem h_Y2 : MemLp Yc 2 unif :=
  MemLp.of_bound (Measurable.of_discrete.aestronglyMeasurable) 3
    (Filter.Eventually.of_forall Yc_bounded)

/-- **The conditional-mean identity.** `E[Y | σ(A,L)] = m(A, L)`.

This is the hypothesis a degenerate witness would satisfy for the wrong reason.
Here `σ(A,L)` is strictly intermediate (`mCell_strictly_intermediate`), so the
identity is a genuine averaging over `V` and not a restatement of
`Y = m(A, L)`. -/
theorem h_nuis : unif[Yc | mCell] =ᵐ[unif] fun ω => mFun (Ac ω) (Lc ω) := by
  refine (condExp_fst Yc).trans (Filter.Eventually.of_forall fun ω => ?_)
  show (Yc (ω.1, true) + Yc (ω.1, false)) / 2 = mFun (Ac ω) (Lc ω)
  have h1 : Yc (ω.1, true) = ((ω.1.1).val : ℝ) + 1 := by simp [Yc, sgn]
  have h2 : Yc (ω.1, false) = ((ω.1.1).val : ℝ) + (-1) := by simp [Yc, sgn]
  rw [h1, h2]
  simp only [mFun, Ac]
  ring

/-! ## Non-degeneracy of the intervention density ratio

`shiftedW` and `ratioW` are `ModifiedTreatmentPolicyMean.shiftedMass` and
`.ratio` at this law, restated. -/

noncomputable def shiftedW (a : Fin 3) (l : Fin 2) : ℝ :=
  ∑ s, if dPol s = a then fALFun s l else 0

noncomputable def ratioW (a : Fin 3) (l : Fin 2) : ℝ := shiftedW a l / fALFun a l

/-- `r(0, l) = 0`: the policy sends no mass to level `0`. -/
theorem ratioW_zero (l : Fin 2) : ratioW 0 l = 0 := by
  norm_num [ratioW, shiftedW, fALFun, Fin.sum_univ_three]

/-- `r(1, l) = 1`: level `1` receives exactly the mass of level `0`. -/
theorem ratioW_one (l : Fin 2) : ratioW 1 l = 1 := by
  norm_num [ratioW, shiftedW, fALFun, Fin.sum_univ_three]

/-- `r(2, l) = 2`: level `2` receives the mass of levels `1` and `2`. The ratio
is therefore NOT constant, which is what makes the weighting step non-vacuous. -/
theorem ratioW_two (l : Fin 2) : ratioW 2 l = 2 := by
  norm_num [ratioW, shiftedW, fALFun, Fin.sum_univ_three]

/-- **The estimand at this law.** `θ = E[m(d(A), L)] = (1 + 2 + 2)/3 = 5/3`. -/
theorem target_value : ∫ ω, mFun (dPol (Ac ω)) (Lc ω) ∂unif = 5 / 3 := by
  rw [h_law (fun a l => mFun (dPol a) l)]
  norm_num [Fin.sum_univ_three, Fin.sum_univ_two, mFun, fALFun]

/-- **The candidate is not the zero function.** At the atom `((2, 0), true)` —
exposure `2`, covariate `0`, sign `+1` — it is
`2·(3 − 2) + 2 − 5/3 = 7/3`. Without this the hypotheses could be satisfiable
only in cases where there is nothing to certify. -/
theorem candidate_ne_zero :
    ratioW (Ac (((2 : Fin 3), (0 : Fin 2)), true))
        (Lc (((2 : Fin 3), (0 : Fin 2)), true))
      * (Yc (((2 : Fin 3), (0 : Fin 2)), true)
          - mFun (Ac (((2 : Fin 3), (0 : Fin 2)), true))
              (Lc (((2 : Fin 3), (0 : Fin 2)), true)))
      + mFun (dPol (Ac (((2 : Fin 3), (0 : Fin 2)), true)))
          (Lc (((2 : Fin 3), (0 : Fin 2)), true))
      - (5 / 3 : ℝ) ≠ 0 := by
  have hA : Ac (((2 : Fin 3), (0 : Fin 2)), true) = 2 := rfl
  have hL : Lc (((2 : Fin 3), (0 : Fin 2)), true) = 0 := rfl
  have hY : Yc (((2 : Fin 3), (0 : Fin 2)), true) = 3 := by norm_num [Yc, sgn]
  rw [hA, hL, hY, ratioW_two, dPol_two]
  norm_num [mFun]

/-! ## The statement -/

/-- **The premise set of `ModifiedTreatmentPolicyMean.lean` is inhabited, and
not degenerately.**

The conjuncts are, in order, the hypotheses those theorems take — a
sub-σ-algebra below the ambient one; every function of `(A, L)` measurable for
it; the discrete law; cell positivity; an `L²` outcome; the conditional-mean
identity — followed by the three non-degeneracy facts. Nothing here mentions an
influence function. -/
theorem hypotheses_satisfiable :
    ∃ (mSub : MeasurableSpace Atom) (A : Atom → Fin 3) (L : Atom → Fin 2)
      (Y : Atom → ℝ) (d : Fin 3 → Fin 3) (fAL m : Fin 3 → Fin 2 → ℝ),
      mSub ≤ mFull
      ∧ (∀ g : Fin 3 → Fin 2 → ℝ,
          StronglyMeasurable[mSub] (fun ω => g (A ω) (L ω)))
      ∧ (∀ g : Fin 3 → Fin 2 → ℝ,
          ∫ ω, g (A ω) (L ω) ∂unif = ∑ a, ∑ l, g a l * fAL a l)
      ∧ (∀ a l, 0 < fAL a l)
      ∧ MemLp Y 2 unif
      ∧ unif[Y | mSub] =ᵐ[unif] (fun ω => m (A ω) (L ω))
      ∧ (MeasurableSet[mSub] {ω : Atom | ω.1.1 = 0}
          ∧ ¬ MeasurableSet[mSub] {ω : Atom | ω.2 = true})
      ∧ (∀ a : Fin 3, (d a).val = min (a.val + 1) 2)
      ∧ (∀ l : Fin 2,
          (∑ s, if d s = (0 : Fin 3) then fAL s l else 0) / fAL 0 l = 0
          ∧ (∑ s, if d s = (2 : Fin 3) then fAL s l else 0) / fAL 2 l = 2)
      ∧ ((∑ s, if d s = A (((2 : Fin 3), (0 : Fin 2)), true) then
              fAL s (L (((2 : Fin 3), (0 : Fin 2)), true)) else 0)
            / fAL (A (((2 : Fin 3), (0 : Fin 2)), true))
                (L (((2 : Fin 3), (0 : Fin 2)), true))
          * (Y (((2 : Fin 3), (0 : Fin 2)), true)
              - m (A (((2 : Fin 3), (0 : Fin 2)), true))
                  (L (((2 : Fin 3), (0 : Fin 2)), true)))
          + m (d (A (((2 : Fin 3), (0 : Fin 2)), true)))
              (L (((2 : Fin 3), (0 : Fin 2)), true))
          - (5 / 3 : ℝ)) ≠ 0 :=
  ⟨mCell, Ac, Lc, Yc, dPol, fALFun, mFun,
    mCell_le, h_meas, h_law, h_pos, h_Y2, h_nuis,
    mCell_strictly_intermediate, dPol_spec,
    fun l => ⟨ratioW_zero l, ratioW_two l⟩,
    candidate_ne_zero⟩

end AutoEIF.ModifiedTreatmentPolicyMeanWitness
