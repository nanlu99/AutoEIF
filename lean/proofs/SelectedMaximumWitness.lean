/-
# The selected-maximum hypotheses are satisfiable, and not degenerately

WHY THIS FILE EXISTS. A theorem whose hypotheses nothing satisfies compiles,
prints a clean axiom list, and says nothing (compare
`PsiDeriv.forall_t_pos_forces_zero`), and
`AutoEIF.SelectedMaximum.SelectedMaximumLaw` has eighteen interacting fields
(`π_r ≥ ε > 0`, `1{R=r}` binary and complementary, `E[1{R=r}Y | σ(X,R)] =
1{R=r}μ_r(X)`, `μ_r ∈ L²`) which the headline theorems then combine with a
NINETEENTH, separate hypothesis: `P(μ₁(X) = μ₀(X)) = 0`. That all nineteen can
hold at once is a claim, and this file is its proof.

It exhibits one law on eight atoms and discharges every hypothesis at it, plus
four non-degeneracy facts that a merely-consistent witness would not have:

* the conditioning σ-algebra is STRICTLY between `⊥` and the full one, so the
  conditional expectation is a genuine average and not an identity —
  `mXR_strictly_intermediate`;
* the OPTIMAL RULE IS NOT CONSTANT: it selects arm 1 at one covariate value and
  arm 0 at the other — `selector_not_constant`. A witness whose `μ₁` dominates
  everywhere would satisfy the hypotheses while making the `max` decorative;
* the uniqueness hypothesis holds with room to spare, `|μ₁ − μ₀| = 1`
  everywhere, rather than by the conditional law being degenerate —
  `unique_argmax`;
* the representer is not constant, so the centred candidate is not the zero
  function — `representer_not_constant`.

WHAT IT DOES NOT DO. It does not certify anything about any candidate; there is
no `CandidateIF`, no tangent space and no `IsEfficientInfluenceFunction` here.
It says only that the premise set is inhabited. A certificate over unsatisfiable
hypotheses would still be a true theorem and still be worthless; this is what
rules that reading out.

WHY THE HYPOTHESES ARE RESTATED RATHER THAN IMPORTED. `SelectedMaximum.lean` is
not built into an olean (certificates inline its text), so this file cannot
`import` it. The
conjuncts of `hypotheses_satisfiable` below are therefore written out, in order
and one for one, against the fields of
`AutoEIF.SelectedMaximum.SelectedMaximumLaw` — `sigma_le`, `mu1_meas`,
`mu0_meas`, `pi1_meas`, `pi0_meas`, `ind1_meas`, `ind0_meas`, `eps_pos`,
`pi1_lb`, `pi0_lb`, `ind1_binary`, `ind_complement`, `armY1_L2`, `armY0_L2`,
`mu1_L2`, `mu0_L2`, `nuisance1`, `nuisance0` — followed by the separate
`hUnique` and the four non-degeneracy facts. `step` and `hReprW` below are
`SelectedMaximum.step` and `SelectedMaximum.hRepr` written out for the same
reason. Lean does not check this correspondence; compare the two files.

The `Bool`-atom construction and `condExp_fst`'s proof are
`AutoEIF.FixedReferenceMeanWitness`'s, widened from four atoms `(X, V)` to eight
`((X, R), V)` because this parameter needs a covariate, a treatment AND a
coordinate the conditioning σ-algebra cannot see.
-/
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.SelectedMaximumWitness

/-! ## The law -/

/-- Eight atoms: `((X, R), V)`, each coordinate a fair bit. `V` is the
coordinate `σ(X, R)` does not see. -/
abbrev Atom := (Bool × Bool) × Bool

/-- The uniform law. -/
noncomputable def unif : Measure Atom := (8 : ℝ≥0∞)⁻¹ • Measure.count

instance : IsProbabilityMeasure unif := by
  constructor
  have h : Measure.count (Set.univ : Set Atom) = 8 := by
    rw [Measure.count_univ]
    simp
  rw [unif, Measure.smul_apply, smul_eq_mul, h]
  rw [ENNReal.inv_mul_cancel] <;> norm_num

theorem unif_real_singleton (x : Atom) : unif.real {x} = 1 / 8 := by
  rw [measureReal_def, unif, Measure.smul_apply, smul_eq_mul,
    Measure.count_singleton, mul_one]
  norm_num

theorem integrable_atom (f : Atom → ℝ) : Integrable f unif := Integrable.of_finite

/-! ## The σ-algebras -/

/-- The ambient σ-algebra, NAMED.

`(inferInstance : MeasurableSpace Atom)` cannot be used inside the existential
below: the sub-σ-algebra is bound there, Lean puts every local of class type
into the instance set, and the search then returns the bound one — producing
`m ≤ m`, which is trivially true and says nothing. -/
@[reducible] def mFull : MeasurableSpace Atom := inferInstance

/-- `σ(X, R)`. -/
@[reducible] def mXR : MeasurableSpace Atom :=
  MeasurableSpace.comap Prod.fst (inferInstance : MeasurableSpace (Bool × Bool))

theorem mXR_le : mXR ≤ mFull := measurable_fst.comap_le

theorem measurable_fst_mXR : Measurable[mXR] (Prod.fst : Atom → Bool × Bool) :=
  measurable_iff_comap_le.mpr le_rfl

/-- Any function of `(X, R)` alone is `σ(X, R)`-measurable. -/
theorem stronglyMeasurable_of_fst (f : Bool × Bool → ℝ) :
    StronglyMeasurable[mXR] (fun ω : Atom => f ω.1) :=
  ((Measurable.of_discrete (f := f)).comp measurable_fst_mXR).stronglyMeasurable

/-- **The conditioning σ-algebra is strictly intermediate.** -/
theorem mXR_strictly_intermediate :
    MeasurableSet[mXR] {ω : Atom | ω.1.1 = true}
      ∧ ¬ MeasurableSet[mXR] {ω : Atom | ω.2 = true} := by
  constructor
  · exact ⟨{p : Bool × Bool | p.1 = true}, MeasurableSet.of_discrete,
      by ext ⟨⟨a, b⟩, c⟩; simp⟩
  · rintro ⟨u, -, hu⟩
    have h1 : (((true, true), true) : Atom) ∈ Prod.fst ⁻¹' u := by rw [hu]; simp
    have h2 : (((true, true), false) : Atom) ∉ Prod.fst ⁻¹' u := by rw [hu]; simp
    exact h2 h1

/-- Conditioning on `(X, R)` averages over `V`.
(`FixedReferenceMeanWitness.condExp_fst`, widened.) -/
theorem condExp_fst (g : Atom → ℝ) :
    unif[g | mXR] =ᵐ[unif] fun ω => (g (ω.1, true) + g (ω.1, false)) / 2 := by
  refine (ae_eq_condExp_of_forall_setIntegral_eq mXR_le (integrable_atom g)
    (fun s _ _ => (integrable_atom _).integrableOn)
    (fun s hs _ => ?_) ?_).symm
  · obtain ⟨u, -, rfl⟩ := hs
    rw [← integral_indicator (MeasurableSet.of_discrete),
      ← integral_indicator (MeasurableSet.of_discrete),
      integral_fintype (integrable_atom _),
      integral_fintype (integrable_atom _)]
    by_cases h1 : ((true, true) : Bool × Bool) ∈ u <;>
    by_cases h2 : ((true, false) : Bool × Bool) ∈ u <;>
    by_cases h3 : ((false, true) : Bool × Bool) ∈ u <;>
    by_cases h4 : ((false, false) : Bool × Bool) ∈ u <;>
      simp [Fintype.sum_prod_type, unif_real_singleton,
        Set.mem_preimage, h1, h2, h3, h4] <;> ring
  · exact ((Measurable.of_discrete
      (f := fun a : Bool × Bool => (g (a, true) + g (a, false)) / 2)).comp
      measurable_fst_mXR).aestronglyMeasurable

/-! ## The model -/

/-- `±1` from a Boolean coordinate. -/
noncomputable def sgn (b : Bool) : ℝ := if b then 1 else -1

/-- The covariate `X ∈ {−1, +1}`. -/
noncomputable def Xc (ω : Atom) : ℝ := sgn ω.1.1

/-- The coordinate the conditioning σ-algebra does NOT see. -/
noncomputable def Vc (ω : Atom) : ℝ := sgn ω.2

/-- `1{R = 1}`. -/
noncomputable def I1c (ω : Atom) : ℝ := if ω.1.2 then 1 else 0

/-- `1{R = 0}`. -/
noncomputable def I0c (ω : Atom) : ℝ := 1 - I1c ω

/-- The outcome. On arm 1 it is `X + V`; on arm 0 it is `V`. Bounded, and NOT
`σ(X, R)`-measurable, so the nuisance identity is a genuine average. -/
noncomputable def Yc (ω : Atom) : ℝ := I1c ω * (Xc ω + Vc ω) + I0c ω * Vc ω

/-- `μ₁(x) = x`. -/
noncomputable def mu1c (ω : Atom) : ℝ := Xc ω

/-- `μ₀(x) = 0`. So the optimal arm is `1` at `x = +1` and `0` at `x = −1`. -/
noncomputable def mu0c : Atom → ℝ := fun _ => 0

/-- `π₁ = 1/2`. -/
noncomputable def pi1c : Atom → ℝ := fun _ => 1 / 2

/-- `π₀ = 1/2`. -/
noncomputable def pi0c : Atom → ℝ := fun _ => 1 / 2

/-! ## Each hypothesis, at this law -/

theorem h_mu1_meas : StronglyMeasurable[mXR] mu1c :=
  stronglyMeasurable_of_fst (fun p => sgn p.1)

theorem h_mu0_meas : StronglyMeasurable[mXR] mu0c := stronglyMeasurable_const

theorem h_pi1_meas : StronglyMeasurable[mXR] pi1c := stronglyMeasurable_const

theorem h_pi0_meas : StronglyMeasurable[mXR] pi0c := stronglyMeasurable_const

theorem h_ind1_meas : StronglyMeasurable[mXR] I1c :=
  stronglyMeasurable_of_fst (fun p => if p.2 then 1 else 0)

theorem h_ind0_meas : StronglyMeasurable[mXR] I0c :=
  stronglyMeasurable_of_fst (fun p => 1 - (if p.2 then 1 else 0))

theorem h_eps_pos : (0 : ℝ) < 1 / 2 := by norm_num

theorem h_pi1_lb : ∀ᵐ ω ∂unif, (1 : ℝ) / 2 ≤ pi1c ω := by
  filter_upwards with ω; norm_num [pi1c]

theorem h_pi0_lb : ∀ᵐ ω ∂unif, (1 : ℝ) / 2 ≤ pi0c ω := by
  filter_upwards with ω; norm_num [pi0c]

theorem h_ind1_binary : ∀ ω, I1c ω = 0 ∨ I1c ω = 1 := by
  rintro ⟨⟨a, b⟩, c⟩
  cases b
  · exact Or.inl (by norm_num [I1c])
  · exact Or.inr (by norm_num [I1c])

theorem h_ind_complement : ∀ ω, I0c ω = 1 - I1c ω := fun _ => rfl

theorem armY1_bounded : ∀ ω, ‖I1c ω * Yc ω‖ ≤ 2 := by
  rintro ⟨⟨a, b⟩, c⟩
  cases a <;> cases b <;> cases c <;> norm_num [I1c, I0c, Yc, Xc, Vc, sgn]

theorem armY0_bounded : ∀ ω, ‖I0c ω * Yc ω‖ ≤ 2 := by
  rintro ⟨⟨a, b⟩, c⟩
  cases a <;> cases b <;> cases c <;> norm_num [I1c, I0c, Yc, Xc, Vc, sgn]

theorem mu1_bounded : ∀ ω, ‖mu1c ω‖ ≤ 2 := by
  rintro ⟨⟨a, b⟩, c⟩
  cases a <;> norm_num [mu1c, Xc, sgn]

theorem h_armY1_L2 : MemLp (fun ω => I1c ω * Yc ω) 2 unif :=
  MemLp.of_bound (Measurable.of_discrete.aestronglyMeasurable) 2
    (Filter.Eventually.of_forall armY1_bounded)

theorem h_armY0_L2 : MemLp (fun ω => I0c ω * Yc ω) 2 unif :=
  MemLp.of_bound (Measurable.of_discrete.aestronglyMeasurable) 2
    (Filter.Eventually.of_forall armY0_bounded)

theorem h_mu1_L2 : MemLp mu1c 2 unif :=
  MemLp.of_bound (Measurable.of_discrete.aestronglyMeasurable) 2
    (Filter.Eventually.of_forall mu1_bounded)

theorem h_mu0_L2 : MemLp mu0c 2 unif := by
  have : mu0c = fun _ : Atom => (0 : ℝ) := rfl
  rw [this]
  exact memLp_const 0

/-- **The arm-1 nuisance identity.** `E[1{R=1}Y | σ(X,R)] = 1{R=1}μ₁(X)`.

Genuine averaging: `Y` depends on `V`, which `σ(X, R)` does not see
(`mXR_strictly_intermediate`), so this is not a restatement of
`Y = μ₁(X)` on the arm. -/
theorem h_nuisance1 :
    unif[fun ω => I1c ω * Yc ω | mXR] =ᵐ[unif] fun ω => I1c ω * mu1c ω := by
  refine (condExp_fst _).trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨⟨a, b⟩, c⟩ := ω
  cases a <;> cases b <;> norm_num [I1c, I0c, Yc, Xc, Vc, mu1c, sgn]

/-- **The arm-0 nuisance identity.** `E[1{R=0}Y | σ(X,R)] = 1{R=0}μ₀(X) = 0`. -/
theorem h_nuisance0 :
    unif[fun ω => I0c ω * Yc ω | mXR] =ᵐ[unif] fun ω => I0c ω * mu0c ω := by
  refine (condExp_fst _).trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨⟨a, b⟩, c⟩ := ω
  cases a <;> cases b <;> norm_num [I1c, I0c, Yc, Xc, Vc, mu0c, sgn]

/-! ## The uniqueness hypothesis, and the non-degeneracy facts -/

/-- **`P(μ₁(X) = μ₀(X)) = 0`**, and not narrowly: the gap is `±1` at every
atom, so the tie set is EMPTY rather than merely null. -/
theorem unique_argmax : ∀ᵐ ω ∂unif, mu1c ω ≠ mu0c ω := by
  filter_upwards with ω
  obtain ⟨⟨a, b⟩, c⟩ := ω
  cases a <;> norm_num [mu1c, mu0c, Xc, sgn]

/-- `AutoEIF.SelectedMaximum.step`, written out: `1{a ≥ 0}`. -/
noncomputable def step (a : ℝ) : ℝ := if (0 : ℝ) ≤ a then 1 else 0

/-- **The optimal rule is not constant.** It picks arm 1 at `x = +1` and arm 0
at `x = −1`. Without this the `max` would be decorative: a witness in which one
arm dominates everywhere satisfies every hypothesis and exercises nothing. -/
theorem selector_not_constant :
    step (mu1c ((true, true), true) - mu0c ((true, true), true)) = 1
      ∧ step (mu1c ((false, true), true) - mu0c ((false, true), true)) = 0 := by
  constructor <;> norm_num [step, mu1c, mu0c, Xc, sgn]

/-- `AutoEIF.SelectedMaximum.hRepr` at this law, written out. -/
noncomputable def hReprW (ω : Atom) : ℝ :=
  (step (mu1c ω - mu0c ω) * (pi1c ω)⁻¹) * (I1c ω * Yc ω - I1c ω * mu1c ω)
    + ((1 - step (mu1c ω - mu0c ω)) * (pi0c ω)⁻¹)
        * (I0c ω * Yc ω - I0c ω * mu0c ω)
    + max (mu1c ω) (mu0c ω)

/-- **The representer is not constant**, hence the candidate — which is the
representer minus the constant `Ψ(P)` — is not the zero function. -/
theorem representer_not_constant :
    hReprW ((true, true), true) ≠ hReprW ((true, false), true) := by
  norm_num [hReprW, step, mu1c, mu0c, pi1c, pi0c, I1c, I0c, Yc, Xc, Vc, sgn]

/-- **The selected residual block is not identically zero**, in the bound
variables of `hypotheses_satisfiable`: at `((X,R),V) = ((1,1),1)` the optimal
arm is selected, the subject is on it, and the residual is `Y − μ₁ = 1`. -/
theorem selected_residual_ne_zero :
    (step (mu1c ((true, true), true) - mu0c ((true, true), true))
        * (pi1c ((true, true), true))⁻¹)
      * (I1c ((true, true), true) * Yc ((true, true), true)
         - I1c ((true, true), true) * mu1c ((true, true), true)) ≠ 0 := by
  norm_num [step, mu1c, mu0c, pi1c, I1c, I0c, Yc, Xc, Vc, sgn]

/-! ## The statement -/

/-- **The premise set of the selected-maximum theorems is inhabited, and not
degenerately.**

The conjuncts are, in order and one for one, the fields of
`AutoEIF.SelectedMaximum.SelectedMaximumLaw`, followed by the separate
uniqueness hypothesis `hUnique` of
`selected_maximum_isEIF_strict_convention` and the four non-degeneracy facts.
Nothing here mentions an influence function. -/
theorem hypotheses_satisfiable :
    ∃ (mSub : MeasurableSpace Atom) (mu1 mu0 pi1 pi0 I1 I0 Y : Atom → ℝ) (ε : ℝ),
      mSub ≤ mFull
      ∧ StronglyMeasurable[mSub] mu1
      ∧ StronglyMeasurable[mSub] mu0
      ∧ StronglyMeasurable[mSub] pi1
      ∧ StronglyMeasurable[mSub] pi0
      ∧ StronglyMeasurable[mSub] I1
      ∧ StronglyMeasurable[mSub] I0
      ∧ 0 < ε
      ∧ (∀ᵐ ω ∂unif, ε ≤ pi1 ω)
      ∧ (∀ᵐ ω ∂unif, ε ≤ pi0 ω)
      ∧ (∀ ω, I1 ω = 0 ∨ I1 ω = 1)
      ∧ (∀ ω, I0 ω = 1 - I1 ω)
      ∧ MemLp (fun ω => I1 ω * Y ω) 2 unif
      ∧ MemLp (fun ω => I0 ω * Y ω) 2 unif
      ∧ MemLp mu1 2 unif
      ∧ MemLp mu0 2 unif
      ∧ unif[fun ω => I1 ω * Y ω | mSub] =ᵐ[unif] (fun ω => I1 ω * mu1 ω)
      ∧ unif[fun ω => I0 ω * Y ω | mSub] =ᵐ[unif] (fun ω => I0 ω * mu0 ω)
      ∧ (∀ᵐ ω ∂unif, mu1 ω ≠ mu0 ω)
      ∧ (MeasurableSet[mSub] {ω : Atom | ω.1.1 = true}
          ∧ ¬ MeasurableSet[mSub] {ω : Atom | ω.2 = true})
      ∧ (step (mu1 ((true, true), true) - mu0 ((true, true), true)) = 1
          ∧ step (mu1 ((false, true), true) - mu0 ((false, true), true)) = 0)
      ∧ (step (mu1 ((true, true), true) - mu0 ((true, true), true))
            * (pi1 ((true, true), true))⁻¹)
          * (I1 ((true, true), true) * Y ((true, true), true)
             - I1 ((true, true), true) * mu1 ((true, true), true)) ≠ 0 :=
  ⟨mXR, mu1c, mu0c, pi1c, pi0c, I1c, I0c, Yc, 1 / 2,
    mXR_le, h_mu1_meas, h_mu0_meas, h_pi1_meas, h_pi0_meas, h_ind1_meas,
    h_ind0_meas, h_eps_pos, h_pi1_lb, h_pi0_lb, h_ind1_binary, h_ind_complement,
    h_armY1_L2, h_armY0_L2, h_mu1_L2, h_mu0_L2, h_nuisance1, h_nuisance0,
    unique_argmax, mXR_strictly_intermediate, selector_not_constant,
    selected_residual_ne_zero⟩

#print axioms condExp_fst
#print axioms mXR_strictly_intermediate
#print axioms unique_argmax
#print axioms selector_not_constant
#print axioms representer_not_constant
#print axioms selected_residual_ne_zero
#print axioms hypotheses_satisfiable

end AutoEIF.SelectedMaximumWitness
