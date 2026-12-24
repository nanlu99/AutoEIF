
/-!
# Witness: the prelude's hypotheses are satisfiable, not degenerately, and the audit mutants fail

WHY THIS SECTION EXISTS. A theorem whose hypotheses nothing satisfies compiles cleanly
and says nothing. `MTP2Law` is an interacting premise set -- two nested conditioning
σ-algebras, bounded density ratios, positivity, the outcome regression and Theorem 1's
recursion -- and that they can hold at once, with the weights and regressions being
the TRUE objects of one law, is a claim. This section proves it for the very
`MTP2Law` that the headline `modified_treatment_policy_two_stage_isEIF` quantifies
over (the prelude above is embedded verbatim, not restated), and then shows that the
four audit mutants of `tests/test_modified_treatment_policy_longitudinal.py` (`_mutant`) fail at the
same law.

## The law (32 atoms)

An atom is `(L₁, A₁, L₂, A₂, V)` with `V` a fair outcome-noise sign:

* `L₁ ~ Bernoulli(1/2)`;
* `g₁(1 | l₁) = P(A₁ = 1 | L₁ = l₁) = 1/3 + l₁/3` (`1/3`, `2/3`);
* `P(L₂ = 1 | L₁, A₁) = 1/2 + (A₁ − L₁)/4` (the history is NOT independent);
* `g₂(1 | h₂) = P(A₂ = 1 | L₁, A₁, L₂) = 1/2` if `L₂ = 0`, `(1 + A₁)/3` if `L₂ = 1`;
* `Y = μ(L₁, A₁, L₂, A₂) + sgn V`, `μ(l₁, a₁, l₂, a₂) = a₂(1 + l₂) + 2l₁ − a₁ + l₁a₁l₂`,
  so `m₂(a, l₁, a₁, l₂) = μ(l₁, a₁, l₂, a)` (NOT symmetric in `l₁, a₁`).

The policy is the same table at both stages, `d(a, l) = l + (1 − l)a`. The law's
arguments are Boolean tables in the shape `autoeif.formal.mtp_longitudinal_codegen._pieces`
builds them (the codegen's exact text is not instantiated here): `r_t = g_tᵈ(A_t | H_t) · G(g_t, A_t)⁻¹` with
`g_tᵈ(A | h) = Σ_s 1{d(s, L) = A} G(g_t, s)` and `G(g, s) = s g + (1 − s)(1 − g)`;
`M₂ = m₂(A₂, L₁, A₁, L₂)`, `M₂ᵈ = m₂(d(A₂, L₂), L₁, A₁, L₂)`, `M₁ = m₁(A₁, L₁)`,
`M₁ᵈ = m₁(d(A₁, L₁), L₁)`, with `m₁(a, l₁) = E[m₂(d(A₂, L₂), H₂) | A₁ = a, L₁ = l₁]`
the table `5/4, 23/8, 5/8, 11/4` at `(a, l₁) = (0,0), (0,1), (1,0), (1,1)`. Then
`θ = E[M₁ᵈ] = 91/48`.

## What is proved

* `witness_law` -- every field of `MTP2Law` at the law, with `v₁ = σ(L₁, A₁)` and
  `v₂ = σ(L₁, A₁, L₂, A₂)`; the two nuisance identities are proved as conditional
  expectations, fibre by fibre;
* `g1_is_propensity`, `g2_is_propensity` -- the propensities in the weights are the
  TRUE ones (`E[A₁ | σ(L₁)] = g₁`, `E[A₂ | σ(H₂)] = g₂`);
* `witness_isEIF` -- the prelude's headline at the witness;
* `candidate_not_ae_zero` -- the candidate is not the zero function;
* non-degeneracy: `ratios_nontrivial` (both density ratios take two different values),
  `Y_not_history_measurable` (`Y` is not `σ(H₂, A₂)`-measurable), `policy_moves`
  (the policy changes the regression at both stages), `pW_pos` (every atom has mass);
* the audit mutants (`lost_stage1_block_fails`, `lost_stage2_block_fails`,
  `wrong_normaliser_fails`, `wrong_history_fails`): none represents the compiled
  derivative `⟪hRepr, ·⟫` on mean-zero `L²` scores.

WHAT IT DOES NOT DO. It proves no efficiency statement beyond applying the prelude's
headline at this law; it says that the premise set is inhabited, non-degenerately,
and that the audit is sharp at it.
-/

namespace AutoEIF.ModifiedTreatmentPolicyLongitudinalWitness

open MeasureTheory
open AutoEIF.ModifiedTreatmentPolicyLongitudinal
open AutoEIF.FiniteLawInfra
open scoped ENNReal

noncomputable section

/-! ## §W1 Atoms, coordinates and the law's tables -/

/-- An atom `(L₁, A₁, L₂, A₂, V)`; `V` is the outcome-noise sign. -/
abbrev ΩW := Bool × Bool × Bool × Bool × Bool

/-- A Boolean level as a real number. -/
def b2r (b : Bool) : ℝ := if b then 1 else 0

@[simp] theorem b2r_true : b2r true = 1 := rfl
@[simp] theorem b2r_false : b2r false = 0 := rfl

theorem b2r_binary (b : Bool) : b2r b = 0 ∨ b2r b = 1 := by
  cases b <;> simp

/-- `±1` from the noise coordinate. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

@[simp] theorem sgn_true : sgn true = 1 := rfl
@[simp] theorem sgn_false : sgn false = -1 := rfl

/-- The four coordinates, as real numbers. -/
def L1W (ω : ΩW) : ℝ := b2r ω.1
def A1W (ω : ΩW) : ℝ := b2r ω.2.1
def L2W (ω : ΩW) : ℝ := b2r ω.2.2.1
def A2W (ω : ΩW) : ℝ := b2r ω.2.2.2.1

/-- The policy table `d(a, l) = l + (1 − l) a`, as its multilinear interpolant
(`autoeif.policy_targets.table_polynomial`). -/
def dpol (a l : ℝ) : ℝ := l + (1 - l) * a

/-- `G(g, s) = s g + (1 − s)(1 − g)`: the pmf at a binary level `s` with `P(1) = g`. -/
def Gs (g s : ℝ) : ℝ := s * g + (1 - s) * (1 - g)

/-- The shifted pmf `gᵈ(A | h) = Σ_s 1{d(s, L) = A} G(g, s)`, as the codegen's `gd`. -/
def gd (g A L : ℝ) : ℝ :=
  (dpol 0 L * A + (1 - dpol 0 L) * (1 - A)) * Gs g 0
    + (dpol 1 L * A + (1 - dpol 1 L) * (1 - A)) * Gs g 1

/-- `g₁(1 | l₁) = P(A₁ = 1 | L₁ = l₁)`: `1/3` and `2/3`. -/
def g1R (l1 : ℝ) : ℝ := 1 / 3 + l1 / 3

/-- `P(L₂ = 1 | L₁ = l₁, A₁ = a₁) = 1/2 + (a₁ − l₁)/4`. -/
def pL2R (l1 a1 : ℝ) : ℝ := 1 / 2 + (a1 - l1) / 4

/-- `g₂(1 | l₁, a₁, l₂) = P(A₂ = 1 | H₂)`: `1/2` if `l₂ = 0`, `(1 + a₁)/3` if `l₂ = 1`. -/
def g2R (_l1 a1 l2 : ℝ) : ℝ := (1 - l2) * (1 / 2) + l2 * ((1 + a1) / 3)

/-- The outcome regression `m₂(a, l₁, a₁, l₂) = E[Y | A₂ = a, H₂ = (l₁, a₁, l₂)]`. -/
def m2R (a l1 a1 l2 : ℝ) : ℝ := a * (1 + l2) + 2 * l1 - a1 + l1 * a1 * l2

/-- Theorem 1's `m₁(a, l₁) = E[m₂(d(A₂, L₂), H₂) | A₁ = a, L₁ = l₁]`, as a table. -/
def m1R (a l1 : ℝ) : ℝ :=
  (1 - a) * (1 - l1) * (5 / 4) + (1 - a) * l1 * (23 / 8) + a * (1 - l1) * (5 / 8)
    + a * l1 * (11 / 4)

/-- The atom weights: `P(L₁) P(A₁ | L₁) P(L₂ | L₁, A₁) P(A₂ | H₂) P(V)`. -/
def pW (ω : ΩW) : ℝ :=
  (1 / 2) * Gs (g1R (L1W ω)) (A1W ω) * Gs (pL2R (L1W ω) (A1W ω)) (L2W ω)
    * Gs (g2R (L1W ω) (A1W ω) (L2W ω)) (A2W ω) * (1 / 2)

/-- Every atom has positive mass. -/
theorem pW_pos : ∀ ω, 0 < pW ω := by
  rintro ⟨l1, a1, l2, a2, v⟩
  cases l1 <;> cases a1 <;> cases l2 <;> cases a2 <;>
    norm_num [pW, Gs, g1R, pL2R, g2R, L1W, A1W, L2W, A2W]

theorem pW_nonneg : ∀ ω, 0 ≤ pW ω := fun ω => (pW_pos ω).le

theorem pW_sum : ∑ ω, pW ω = 1 := by
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  norm_num [pW, Gs, g1R, pL2R, g2R, L1W, A1W, L2W, A2W]

/-- The witness law. -/
abbrev PW : Measure ΩW := lawOf pW

instance PW_isProb : IsProbabilityMeasure PW := lawOf_isProbabilityMeasure pW_nonneg pW_sum

/-! ## §W2 The law's arguments, as the codegen builds them -/

def g1W (ω : ΩW) : ℝ := g1R (L1W ω)
def g2W (ω : ΩW) : ℝ := g2R (L1W ω) (A1W ω) (L2W ω)
/-- `r₁ = g₁ᵈ(A₁ | L₁) / g₁(A₁ | L₁)`. -/
def r1W (ω : ΩW) : ℝ := gd (g1W ω) (A1W ω) (L1W ω) * (Gs (g1W ω) (A1W ω))⁻¹
/-- `r₂ = g₂ᵈ(A₂ | H₂) / g₂(A₂ | H₂)`. -/
def r2W (ω : ΩW) : ℝ := gd (g2W ω) (A2W ω) (L2W ω) * (Gs (g2W ω) (A2W ω))⁻¹
/-- `Y = μ(L₁, A₁, L₂, A₂) + sgn V`. -/
def YW (ω : ΩW) : ℝ := m2R (A2W ω) (L1W ω) (A1W ω) (L2W ω) + sgn ω.2.2.2.2
def M2W (ω : ΩW) : ℝ := m2R (A2W ω) (L1W ω) (A1W ω) (L2W ω)
def M2dW (ω : ΩW) : ℝ := m2R (dpol (A2W ω) (L2W ω)) (L1W ω) (A1W ω) (L2W ω)
def M1W (ω : ΩW) : ℝ := m1R (A1W ω) (L1W ω)
def M1dW (ω : ΩW) : ℝ := m1R (dpol (A1W ω) (L1W ω)) (L1W ω)

/-! ## §W3 The σ-algebras -/

/-- The history `H₁ = L₁` with the treatment `A₁`. -/
def π1 (ω : ΩW) : Bool × Bool := (ω.1, ω.2.1)
/-- The history `H₂ = (L₁, A₁, L₂)` with the treatment `A₂`. -/
def π2 (ω : ΩW) : Bool × Bool × Bool × Bool := (ω.1, ω.2.1, ω.2.2.1, ω.2.2.2.1)
/-- `L₁` alone. -/
def πL1 (ω : ΩW) : Bool := ω.1
/-- `H₂ = (L₁, A₁, L₂)`. -/
def πH2 (ω : ΩW) : Bool × Bool × Bool := (ω.1, ω.2.1, ω.2.2.1)

/-- `v₁ = σ(H₁, A₁) = σ(L₁, A₁)`. -/
@[reducible] def v1W : MeasurableSpace ΩW :=
  MeasurableSpace.comap π1 (inferInstance : MeasurableSpace (Bool × Bool))
/-- `v₂ = σ(H₂, A₂) = σ(L₁, A₁, L₂, A₂)`. -/
@[reducible] def v2W : MeasurableSpace ΩW :=
  MeasurableSpace.comap π2 (inferInstance : MeasurableSpace (Bool × Bool × Bool × Bool))
/-- `σ(L₁)`. -/
@[reducible] def sL1W : MeasurableSpace ΩW :=
  MeasurableSpace.comap πL1 (inferInstance : MeasurableSpace Bool)
/-- `σ(H₂) = σ(L₁, A₁, L₂)`. -/
@[reducible] def sH2W : MeasurableSpace ΩW :=
  MeasurableSpace.comap πH2 (inferInstance : MeasurableSpace (Bool × Bool × Bool))

theorem v1W_le_v2W : v1W ≤ v2W :=
  (measurable_comap_of_factor π2 π1 (by
    rintro ⟨l1, a1, l2, a2, v⟩ ⟨l1', a1', l2', a2', v'⟩ h
    simp only [π2, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl, rfl, rfl⟩ := h
    rfl)).comap_le

theorem v2W_le : v2W ≤ (inferInstance : MeasurableSpace ΩW) := comap_le_of_discrete π2

/-- A function of `(L₁, A₁)` is `v₁`-strongly measurable. -/
theorem sm_v1 (f : ΩW → ℝ) (hf : ∀ l1 a1 l2 a2 v l2' a2' v',
    f (l1, a1, l2, a2, v) = f (l1, a1, l2', a2', v')) : StronglyMeasurable[v1W] f :=
  (measurable_comap_of_factor π1 f (by
    rintro ⟨l1, a1, l2, a2, v⟩ ⟨l1', a1', l2', a2', v'⟩ h
    simp only [π1, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact hf _ _ _ _ _ _ _ _)).stronglyMeasurable

/-- A function of `(L₁, A₁, L₂, A₂)` is `v₂`-strongly measurable. -/
theorem sm_v2 (f : ΩW → ℝ) (hf : ∀ l1 a1 l2 a2 v v',
    f (l1, a1, l2, a2, v) = f (l1, a1, l2, a2, v')) : StronglyMeasurable[v2W] f :=
  (measurable_comap_of_factor π2 f (by
    rintro ⟨l1, a1, l2, a2, v⟩ ⟨l1', a1', l2', a2', v'⟩ h
    simp only [π2, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl, rfl, rfl⟩ := h
    exact hf _ _ _ _ _ _)).stronglyMeasurable

/-- Every function on the finite sample space is bounded. -/
theorem bdd_of_fintype (f : ΩW → ℝ) : ∃ C, ∀ ω, |f ω| ≤ C :=
  ⟨∑ ω, |f ω|, fun ω =>
    Finset.single_le_sum (f := fun ω => |f ω|) (fun _ _ => abs_nonneg _) (Finset.mem_univ ω)⟩

/-! ## §W4 The conditional expectations, fibre by fibre -/

/-- `m₂` read on the cell `(l₁, a₁, l₂, a₂)`. -/
def Gm2 (l : Bool × Bool × Bool × Bool) : ℝ := m2R (b2r l.2.2.2) (b2r l.1) (b2r l.2.1) (b2r l.2.2.1)
/-- `m₁` read on the cell `(l₁, a₁)`. -/
def Gm1 (l : Bool × Bool) : ℝ := m1R (b2r l.2) (b2r l.1)

/-- On `σ(H₂, A₂)` a fibre is the two noise signs of one cell: the fibre condition
reduces to one equation per cell. -/
theorem fibre_v2 (F : ΩW → ℝ) (G : Bool × Bool × Bool × Bool → ℝ)
    (h : ∀ l1 a1 l2 a2 : Bool,
      pW (l1, a1, l2, a2, true) * (F (l1, a1, l2, a2, true) - G (l1, a1, l2, a2))
        + pW (l1, a1, l2, a2, false) * (F (l1, a1, l2, a2, false) - G (l1, a1, l2, a2))
        = 0)
    (l : Bool × Bool × Bool × Bool) :
    ∑ ω : ΩW, (if π2 ω = l then pW ω * (F ω - G l) else 0) = 0 := by
  obtain ⟨l1, a1, l2, a2⟩ := l
  rw [Finset.sum_eq_add (l1, a1, l2, a2, true) (l1, a1, l2, a2, false) (by simp)
    (fun c _ hc => ?_) (fun h' => absurd (Finset.mem_univ _) h')
    (fun h' => absurd (Finset.mem_univ _) h')]
  · simp only [π2, if_true]
    exact h l1 a1 l2 a2
  · obtain ⟨l1', a1', l2', a2', v⟩ := c
    rw [if_neg]
    intro he
    simp only [π2, Prod.mk.injEq] at he
    obtain ⟨rfl, rfl, rfl, rfl⟩ := he
    cases v
    · exact hc.2 rfl
    · exact hc.1 rfl

theorem fibre_m2 (l : Bool × Bool × Bool × Bool) :
    ∑ ω : ΩW, (if π2 ω = l then pW ω * (YW ω - Gm2 l) else 0) = 0 :=
  fibre_v2 YW Gm2 (fun l1 a1 l2 a2 => by
    have hp : pW (l1, a1, l2, a2, true) = pW (l1, a1, l2, a2, false) := rfl
    rw [hp]
    simp only [YW, Gm2, L1W, A1W, L2W, A2W, sgn_true, sgn_false]
    ring) l

theorem fibre_m1 (l : Bool × Bool) :
    ∑ ω : ΩW, (if π1 ω = l then pW ω * (M2dW ω - Gm1 l) else 0) = 0 := by
  obtain ⟨l1, a1⟩ := l
  cases l1 <;> cases a1 <;>
    simp [Fintype.sum_prod_type, π1, Gm1, pW, M2dW, Gs, g1R, pL2R, g2R, m2R, m1R, dpol, L1W,
      A1W, L2W, A2W] <;> norm_num

theorem fibre_g1 (l : Bool) :
    ∑ ω : ΩW, (if πL1 ω = l then pW ω * (A1W ω - g1R (b2r l)) else 0) = 0 := by
  cases l <;>
    simp [Fintype.sum_prod_type, πL1, pW, Gs, g1R, pL2R, g2R, L1W, A1W, L2W, A2W] <;> norm_num

theorem fibre_g2 (l : Bool × Bool × Bool) :
    ∑ ω : ΩW, (if πH2 ω = l then
      pW ω * (A2W ω - g2R (b2r l.1) (b2r l.2.1) (b2r l.2.2)) else 0) = 0 := by
  obtain ⟨l1, a1, l2⟩ := l
  cases l1 <;> cases a1 <;> cases l2 <;>
    simp [Fintype.sum_prod_type, πH2, pW, Gs, g1R, pL2R, g2R, L1W, A1W, L2W, A2W] <;> norm_num

/-- **The outcome regression** `E[Y | σ(H₂, A₂)] = m₂(A₂, H₂)`: the sign averages out. -/
theorem nuis_m2 : PW[YW | v2W] =ᵐ[PW] M2W :=
  (condExp_comap_of_fibre pW_nonneg π2 YW Gm2 fibre_m2).trans
    (Filter.Eventually.of_forall fun _ => rfl)

/-- **Theorem 1's recursion** `E[m₂(A₂ᵈ, H₂) | σ(H₁, A₁)] = m₁(A₁, L₁)`, a genuine
average over `(L₂, A₂, V)`. -/
theorem nuis_m1 : PW[M2dW | v1W] =ᵐ[PW] M1W :=
  (condExp_comap_of_fibre pW_nonneg π1 M2dW Gm1 fibre_m1).trans
    (Filter.Eventually.of_forall fun _ => rfl)

/-- The stage-one propensity in the weights is the TRUE one: `E[A₁ | σ(L₁)] = g₁`. -/
theorem g1_is_propensity : PW[A1W | sL1W] =ᵐ[PW] g1W :=
  (condExp_comap_of_fibre pW_nonneg πL1 A1W (fun l => g1R (b2r l)) fibre_g1).trans
    (Filter.Eventually.of_forall fun _ => rfl)

/-- The stage-two propensity in the weights is the TRUE one: `E[A₂ | σ(H₂)] = g₂`. -/
theorem g2_is_propensity : PW[A2W | sH2W] =ᵐ[PW] g2W :=
  (condExp_comap_of_fibre pW_nonneg πH2 A2W
    (fun l => g2R (b2r l.1) (b2r l.2.1) (b2r l.2.2)) fibre_g2).trans
    (Filter.Eventually.of_forall fun _ => rfl)

/-! ## §W5 Every field of `MTP2Law`, at the witness -/

/-- **The premise set of the prelude is inhabited.** Every field of `MTP2Law` holds at
the 32-atom law, with the law's arguments built as the codegen builds them. -/
theorem witness_law :
    MTP2Law PW v1W v2W L1W A1W L2W A2W g1W g2W r1W r2W YW M2W M2dW M1W M1dW where
  le1 := v1W_le_v2W
  le2 := v2W_le
  r1_meas := sm_v1 r1W (fun _ _ _ _ _ _ _ _ => rfl)
  r2_meas := sm_v2 r2W (fun _ _ _ _ _ _ => rfl)
  M1_meas := sm_v1 M1W (fun _ _ _ _ _ _ _ _ => rfl)
  M2_meas := sm_v2 M2W (fun _ _ _ _ _ _ => rfl)
  r1_bdd := bdd_of_fintype r1W
  r2_bdd := bdd_of_fintype r2W
  L1_binary := fun ω => b2r_binary _
  A1_binary := fun ω => b2r_binary _
  L2_binary := fun ω => b2r_binary _
  A2_binary := fun ω => b2r_binary _
  g1_pos := by
    rintro ⟨l1, a1, l2, a2, v⟩
    cases l1 <;> norm_num [g1W, g1R, L1W]
  g2_pos := by
    rintro ⟨l1, a1, l2, a2, v⟩
    cases a1 <;> cases l2 <;> norm_num [g2W, g2R, A1W, L2W]
  Y_L2 := MemLp.of_discrete
  M2d_L2 := MemLp.of_discrete
  M1d_L2 := MemLp.of_discrete
  nuisance_m2 := nuis_m2
  nuisance_m1 := nuis_m1

/-- **The headline at the witness**: the prelude's theorem applies to this law. -/
theorem witness_isEIF :
    Pathwise.IsEfficientInfluenceFunction PW (⊤ : Submodule ℝ ↥(L2ZeroMean PW))
      (derivCLM witness_law (⊤ : Submodule ℝ ↥(L2ZeroMean PW)))
      (candidate witness_law).toL2ZeroMean :=
  modified_treatment_policy_two_stage_isEIF witness_law

/-! ## §W6 Non-degeneracy -/

/-- `θ = E[m₁(A₁ᵈ, L₁)] = 91/48`. -/
theorem psiW_eq : psi PW M1dW = 91 / 48 := by
  show ∫ ω, M1dW ω ∂(lawOf pW) = 91 / 48
  rw [integral_lawOf pW_nonneg]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  norm_num [pW, M1dW, Gs, g1R, pL2R, g2R, m1R, dpol, L1W, A1W, L2W, A2W]

/-- **The candidate is not the zero function**: it is `−139/48` at the atom
`(L₁, A₁, L₂, A₂, V) = (0, 0, 0, 0, −)`, which has positive mass. -/
theorem candidate_not_ae_zero :
    ¬ (candidate witness_law).raw =ᵐ[PW] fun _ => (0 : ℝ) := by
  refine not_ae_zero_of_atom (false, false, false, false, false) (pW_pos _) ?_
  show candidateRaw PW r1W r2W YW M2W M2dW M1W M1dW (false, false, false, false, false) ≠ 0
  simp only [candidateRaw, hRepr, psiW_eq]
  norm_num [r1W, r2W, YW, M2W, M2dW, M1W, M1dW, g1W, g2W, gd, Gs, dpol, g1R, g2R, m2R, m1R,
    L1W, A1W, L2W, A2W]

/-- **Both density ratios are non-trivial**: `r₁` is `1` at `L₁ = 0` and `3/2` at
`L₁ = A₁ = 1`; `r₂` is `1` at `L₂ = 0` and `3` at `L₂ = A₂ = 1, A₁ = 0` (all atoms have
positive mass, `pW_pos`). -/
theorem ratios_nontrivial :
    r1W (false, false, false, false, false) = 1
      ∧ r1W (true, true, false, false, false) = 3 / 2
      ∧ r2W (false, false, false, false, false) = 1
      ∧ r2W (false, false, true, true, false) = 3 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    norm_num [r1W, r2W, g1W, g2W, gd, Gs, dpol, g1R, g2R, L1W, A1W, L2W, A2W]

/-- **The outcome is random inside every treatment cell**: `Y` is not
`σ(H₂, A₂)`-measurable (else it would equal its regression, but it is `m₂ ± 1`). -/
theorem Y_not_history_measurable : ¬ StronglyMeasurable[v2W] YW := by
  intro hY
  have h1 : PW[YW | v2W] = YW :=
    condExp_of_stronglyMeasurable v2W_le hY Integrable.of_finite
  have h2 := nuis_m2
  rw [h1] at h2
  have h3 := lawOf_ae_at (q := fun ω => YW ω = M2W ω) h2 (false, false, false, false, false)
    (pW_pos _)
  norm_num [YW, M2W] at h3

/-- **The policy moves someone at both stages**: `m₂(A₂ᵈ, H₂) ≠ m₂(A₂, H₂)` at
`L₂ = 1, A₂ = 0`, and `m₁(A₁ᵈ, L₁) ≠ m₁(A₁, L₁)` at `L₁ = 1, A₁ = 0`. -/
theorem policy_moves :
    M2dW (false, false, true, false, false) ≠ M2W (false, false, true, false, false)
      ∧ M1dW (true, false, false, false, false) ≠ M1W (true, false, false, false, false) := by
  constructor <;> norm_num [M2dW, M2W, M1dW, M1W, m2R, m1R, dpol, L1W, A1W, L2W, A2W]

/-! ## §M The audit mutants fail at the witness

`K = hRepr r₁ r₂ Y M₂ M₂ᵈ M₁ M₁ᵈ` is the compiled representer at the witness; each
mutant is `tests/test_modified_treatment_policy_longitudinal.py`'s `_mutant` with the centring `−θ`. A
mutant `φ` represents `⟪K, ·⟫` on mean-zero `L²` scores only if `K − φ` is a.s.
constant; each `K − φ` below takes two different values at two atoms. -/

/-- `θ` at the witness (the prelude's `psi`). -/
def θW : ℝ := psi PW M1dW

/-- The compiled representer at the witness. -/
def KW : ΩW → ℝ := hRepr r1W r2W YW M2W M2dW M1W M1dW

/-- Mutant **lost_stage1_block**: `r₁r₂(Y − M₂) + M₁ᵈ − θ`. -/
def lostStage1W (ω : ΩW) : ℝ := (r1W ω * r2W ω) * (YW ω - M2W ω) + M1dW ω - θW

/-- Mutant **lost_stage2_block**: `r₁(M₂ᵈ − M₁) + M₁ᵈ − θ`. -/
def lostStage2W (ω : ΩW) : ℝ := r1W ω * (M2dW ω - M1W ω) + M1dW ω - θW

/-- The **wrong normaliser** `g₁ᵈ(A₁ | L₁) / g₁(1 | L₁)`, whatever `A₁` was. -/
def r1WrongW (ω : ΩW) : ℝ := gd (g1W ω) (A1W ω) (L1W ω) * (g1W ω)⁻¹

/-- Mutant **wrong_normaliser**: the representer with `r₁` replaced by `r1WrongW`. -/
def wrongNormaliserW (ω : ΩW) : ℝ :=
  r1WrongW ω * (M2dW ω - M1W ω) + (r1WrongW ω * r2W ω) * (YW ω - M2W ω) + M1dW ω - θW

/-- `m₂` called with `A₁` and `L₁` swapped, at `A₂` ... -/
def M2swapW (ω : ΩW) : ℝ := m2R (A2W ω) (A1W ω) (L1W ω) (L2W ω)
/-- ... and at `A₂ᵈ`. -/
def M2dswapW (ω : ΩW) : ℝ := m2R (dpol (A2W ω) (L2W ω)) (A1W ω) (L1W ω) (L2W ω)

/-- Mutant **wrong_history**: the representer with `m₂`'s history arguments `L₁, A₁`
swapped in BOTH `M₂` and `M₂ᵈ`. -/
def wrongHistoryW (ω : ΩW) : ℝ :=
  r1W ω * (M2dswapW ω - M1W ω) + (r1W ω * r2W ω) * (YW ω - M2swapW ω) + M1dW ω - θW

/-- **lost_stage1_block fails**: `K − φ = r₁(M₂ᵈ − M₁) + θ` is `31/48` at
`(0,0,0,0,−)` and `79/48` at `(0,0,0,1,−)`. -/
theorem lost_stage1_block_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, lostStage1W ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false)
    (false, false, false, true, false) (pW_pos _) (pW_pos _) (by
      simp only [KW, hRepr, lostStage1W, θW, psiW_eq]
      norm_num [r1W, r2W, YW, M2W, M2dW, M1W, M1dW, g1W, g2W, gd, Gs, dpol, g1R, g2R, m2R,
        m1R, L1W, A1W, L2W, A2W])

/-- **lost_stage2_block fails**: `K − φ = r₁r₂(Y − M₂) + θ` is `43/48` at
`(0,0,0,0,−)` and `139/48` at `(0,0,0,0,+)`. -/
theorem lost_stage2_block_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, lostStage2W ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false)
    (false, false, false, false, true) (pW_pos _) (pW_pos _) (by
      simp only [KW, hRepr, lostStage2W, θW, psiW_eq]
      norm_num [r1W, r2W, YW, M2W, M2dW, M1W, M1dW, g1W, g2W, gd, Gs, dpol, g1R, g2R, m2R,
        m1R, L1W, A1W, L2W, A2W])

/-- **wrong_normaliser fails**: `K − φ = (r₁ − r₁')(M₂ᵈ − M₁ + r₂(Y − M₂))` is
`(1 − 2)(−5/4 − 1) + θ = 199/48` at `(0,0,0,0,−)` and `(1 − 2)(−5/4 + 1) + θ = 103/48`
at `(0,0,0,0,+)`. -/
theorem wrong_normaliser_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, wrongNormaliserW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false)
    (false, false, false, false, true) (pW_pos _) (pW_pos _) (by
      simp only [KW, hRepr, wrongNormaliserW, r1WrongW, θW, psiW_eq]
      norm_num [r1W, r2W, YW, M2W, M2dW, M1W, M1dW, g1W, g2W, gd, Gs, dpol, g1R, g2R, m2R,
        m1R, L1W, A1W, L2W, A2W])

/-- **wrong_history fails**: `K − φ` is `θ = 91/48` at `(0,0,0,0,−)` (where `L₁ = A₁`,
so the swap is invisible) and `θ − 3 = −53/48` at `(0,1,1,0,−)`. -/
theorem wrong_history_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, wrongHistoryW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false)
    (false, true, true, false, false) (pW_pos _) (pW_pos _) (by
      simp only [KW, hRepr, wrongHistoryW, M2swapW, M2dswapW, θW, psiW_eq]
      norm_num [r1W, r2W, YW, M2W, M2dW, M1W, M1dW, g1W, g2W, gd, Gs, dpol, g1R, g2R, m2R,
        m1R, L1W, A1W, L2W, A2W])

end

#print axioms pW_pos
#print axioms pW_sum
#print axioms nuis_m2
#print axioms nuis_m1
#print axioms g1_is_propensity
#print axioms g2_is_propensity
#print axioms witness_law
#print axioms witness_isEIF
#print axioms psiW_eq
#print axioms candidate_not_ae_zero
#print axioms ratios_nontrivial
#print axioms Y_not_history_measurable
#print axioms policy_moves
#print axioms lost_stage1_block_fails
#print axioms lost_stage2_block_fails
#print axioms wrong_normaliser_fails
#print axioms wrong_history_fails

end AutoEIF.ModifiedTreatmentPolicyLongitudinalWitness
