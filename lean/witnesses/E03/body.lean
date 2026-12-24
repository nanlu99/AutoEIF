namespace AutoEIF.StochasticMediationTiltWitness

open MeasureTheory
open AutoEIF.StochasticMediationTilt
open AutoEIF.FiniteLawInfra
open scoped ENNReal

noncomputable section

/-! ## §W1 Atoms, coordinates and the generating tables -/

/-- Atoms `(W, A, Z, V)`. -/
abbrev ΩE := Bool × Bool × Bool × Bool

/-- A Boolean coordinate as a real `0/1`. -/
def b2r (b : Bool) : ℝ := if b then 1 else 0

@[simp] theorem b2r_true : b2r true = 1 := rfl
@[simp] theorem b2r_false : b2r false = 0 := rfl

/-- `±1` from the noise bit. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

@[simp] theorem sgn_true : sgn true = 1 := rfl
@[simp] theorem sgn_false : sgn false = -1 := rfl

/-- The tilt `ε = exp δ = 2`. -/
def epsE : ℝ := 2

@[simp] theorem epsE_eq : epsE = 2 := rfl

/-- `g(1 | w) = P(A = 1 | W = w)`. -/
def gT (w : Bool) : ℝ := if w then 1 / 2 else 1 / 3

@[simp] theorem gT_true : gT true = 1 / 2 := rfl
@[simp] theorem gT_false : gT false = 1 / 3 := rfl

/-- `P(Z = 1 | A = a, W = w)`: the mediator mechanism moves with `(A, W)`. -/
def zT (a w : Bool) : ℝ := if w then (if a then 1 / 4 else 1 / 2) else (if a then 3 / 4 else 1 / 4)

@[simp] theorem zT_tt : zT true true = 1 / 4 := rfl
@[simp] theorem zT_ft : zT false true = 1 / 2 := rfl
@[simp] theorem zT_tf : zT true false = 3 / 4 := rfl
@[simp] theorem zT_ff : zT false false = 1 / 4 := rfl

/-- The cell probabilities `P(W = w, A = a, Z = z) = ½ · g(a | w) · P(z | a, w)`. -/
def cellT (w a z : Bool) : ℝ :=
  (1 / 2) * (if a then gT w else 1 - gT w) * (if z then zT a w else 1 - zT a w)

@[simp] theorem cellT_fff : cellT false false false = 1 / 4 := by norm_num [cellT]
@[simp] theorem cellT_fft : cellT false false true = 1 / 12 := by norm_num [cellT]
@[simp] theorem cellT_ftf : cellT false true false = 1 / 24 := by norm_num [cellT]
@[simp] theorem cellT_ftt : cellT false true true = 1 / 8 := by norm_num [cellT]
@[simp] theorem cellT_tff : cellT true false false = 1 / 8 := by norm_num [cellT]
@[simp] theorem cellT_tft : cellT true false true = 1 / 8 := by norm_num [cellT]
@[simp] theorem cellT_ttf : cellT true true false = 3 / 16 := by norm_num [cellT]
@[simp] theorem cellT_ttt : cellT true true true = 1 / 16 := by norm_num [cellT]

/-- The atom weights: the cell probability times the fair noise bit. -/
def pE (ω : ΩE) : ℝ := cellT ω.1 ω.2.1 ω.2.2.1 / 2

theorem pE_pos (ω : ΩE) : 0 < pE ω := by
  obtain ⟨w, a, z, v⟩ := ω
  cases w <;> cases a <;> cases z <;> norm_num [pE]

theorem pE_nonneg (ω : ΩE) : 0 ≤ pE ω := (pE_pos ω).le

theorem pE_sum : ∑ ω, pE ω = 1 := by
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, pE, cellT_fff, cellT_fft, cellT_ftf,
    cellT_ftt, cellT_tff, cellT_tft, cellT_ttf, cellT_ttt]
  norm_num

/-- The law of the witness. -/
abbrev PE : Measure ΩE := lawOf pE

instance PE_isProb : IsProbabilityMeasure PE := lawOf_isProbabilityMeasure pE_nonneg pE_sum

theorem integral_PE (f : ΩE → ℝ) : ∫ ω, f ω ∂PE = ∑ ω, pE ω * f ω := integral_lawOf pE_nonneg f

/-- `m(a, z, w) = a + 2z + w + az`: the outcome regression. -/
def muT (a z w : Bool) : ℝ := b2r a + 2 * b2r z + b2r w + b2r a * b2r z

/-- `e(1 | z, w) = P(A = 1 | Z = z, W = w)` (by Bayes; proved below). -/
def eT (z w : Bool) : ℝ := if z then (if w then 1 / 3 else 3 / 5) else (if w then 3 / 5 else 1 / 7)

@[simp] theorem eT_tt : eT true true = 1 / 3 := rfl
@[simp] theorem eT_tf : eT true false = 3 / 5 := rfl
@[simp] theorem eT_ft : eT false true = 3 / 5 := rfl
@[simp] theorem eT_ff : eT false false = 1 / 7 := rfl

/-- `φ(a, w) = E[m(a, Z, W) | W = w]` (proved below). -/
def phiT (a w : Bool) : ℝ := if a then (if w then 25 / 8 else 9 / 4) else (if w then 7 / 4 else 5 / 6)

@[simp] theorem phiT_tt : phiT true true = 25 / 8 := rfl
@[simp] theorem phiT_tf : phiT true false = 9 / 4 := rfl
@[simp] theorem phiT_ft : phiT false true = 7 / 4 := rfl
@[simp] theorem phiT_ff : phiT false false = 5 / 6 := rfl

/-! ## §W2 The objects, in the shape the certificate binds them -/

/-- `A`. -/
def AE (ω : ΩE) : ℝ := b2r ω.2.1
/-- `g(1 | W)`. -/
def gE (ω : ΩE) : ℝ := gT ω.1
/-- `e(1 | Z, W)`. -/
def eE (ω : ΩE) : ℝ := eT ω.2.2.1 ω.1
/-- The tilt's normaliser `ε g + 1 − g`. -/
def DE (ω : ΩE) : ℝ := epsE * gE ω + (1 - gE ω)
/-- `g_δ(1 | W)`. -/
def gd1E (ω : ΩE) : ℝ := epsE * gE ω * (DE ω)⁻¹
/-- `g_δ(0 | W)`. -/
def gd0E (ω : ΩE) : ℝ := (1 - gE ω) * (DE ω)⁻¹
/-- `g_δ(A | W)`. -/
def gdAE (ω : ΩE) : ℝ := AE ω * gd1E ω + (1 - AE ω) * gd0E ω
/-- `r_Y = g_δ(A | W)/e(A | Z, W)`. -/
def rYE (ω : ΩE) : ℝ := gdAE ω * (AE ω * eE ω + (1 - AE ω) * (1 - eE ω))⁻¹
/-- `r_A = g_δ(A | W)/g(A | W)`. -/
def rAE (ω : ΩE) : ℝ := gdAE ω * (AE ω * gE ω + (1 - AE ω) * (1 - gE ω))⁻¹
/-- `Y = m(A, Z, W) + sgn V`. -/
def YE (ω : ΩE) : ℝ := muT ω.2.1 ω.2.2.1 ω.1 + sgn ω.2.2.2
/-- `M = m(A, Z, W)`. -/
def ME (ω : ΩE) : ℝ := muT ω.2.1 ω.2.2.1 ω.1
/-- `Φ = φ(A, W)`. -/
def PhiE (ω : ΩE) : ℝ := phiT ω.2.1 ω.1
/-- `Φ̄ = Σ_a φ(a, W) g_δ(a | W)`. -/
def PhibE (ω : ΩE) : ℝ := phiT true ω.1 * gd1E ω + phiT false ω.1 * gd0E ω
/-- `M_ZW = Σ_a m(a, Z, W) g_δ(a | W)`. -/
def MZWE (ω : ΩE) : ℝ := muT true ω.2.2.1 ω.1 * gd1E ω + muT false ω.2.2.1 ω.1 * gd0E ω
/-- `φ(1, W)`. -/
def phi1E (ω : ΩE) : ℝ := phiT true ω.1
/-- `φ(0, W)`. -/
def phi0E (ω : ΩE) : ℝ := phiT false ω.1

/-! ## §W3 The σ-algebras -/

/-- `W`. -/
def πW (ω : ΩE) : Bool := ω.1
/-- `(W, A, Z)`. -/
def πWAZ (ω : ΩE) : Bool × Bool × Bool := (ω.1, ω.2.1, ω.2.2.1)
/-- `(W, Z)`. -/
def πWZ (ω : ΩE) : Bool × Bool := (ω.1, ω.2.2.1)

@[simp] theorem πW_mk (w a z v : Bool) : πW (w, a, z, v) = w := rfl
@[simp] theorem πWAZ_mk (w a z v : Bool) : πWAZ (w, a, z, v) = (w, a, z) := rfl
@[simp] theorem πWZ_mk (w a z v : Bool) : πWZ (w, a, z, v) = (w, z) := rfl

/-- `u0 = σ(W)`. -/
@[reducible] def u0E : MeasurableSpace ΩE := MeasurableSpace.comap πW inferInstance
/-- `u2 = σ(A, Z, W)`. -/
@[reducible] def u2E : MeasurableSpace ΩE := MeasurableSpace.comap πWAZ inferInstance

/-- The σ-algebras are genuinely intermediate: `σ(W)` does not see `A`, and
`σ(A, Z, W)` does not see the noise. -/
theorem sigma_strict :
    ¬ MeasurableSet[u0E] {ω : ΩE | ω.2.1 = true}
      ∧ ¬ MeasurableSet[u2E] {ω : ΩE | ω.2.2.2 = true} := by
  refine ⟨?_, ?_⟩
  · rintro ⟨B, -, hB⟩
    have h1 : ((false, true, false, false) : ΩE) ∈ πW ⁻¹' B := by rw [hB]; simp
    have h2 : ((false, false, false, false) : ΩE) ∉ πW ⁻¹' B := by rw [hB]; simp
    exact h2 (by simpa using h1)
  · rintro ⟨B, -, hB⟩
    have h1 : ((false, false, false, true) : ΩE) ∈ πWAZ ⁻¹' B := by rw [hB]; simp
    have h2 : ((false, false, false, false) : ΩE) ∉ πWAZ ⁻¹' B := by rw [hB]; simp
    exact h2 (by simpa using h1)

/-- A finite family is bounded. -/
theorem bdd_of_fintype (f : ΩE → ℝ) : ∃ C, ∀ ω, |f ω| ≤ C :=
  ⟨∑ ω, |f ω|, fun ω => Finset.single_le_sum (f := fun ω => |f ω|)
    (fun _ _ => abs_nonneg _) (Finset.mem_univ ω)⟩

theorem rYE_meas : StronglyMeasurable[u2E] rYE :=
  (measurable_comap_of_factor πWAZ rYE (by
    rintro ⟨w, a, z, v⟩ ⟨w', a', z', v'⟩ h
    simp only [πWAZ_mk, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl, rfl⟩ := h
    rfl)).stronglyMeasurable

theorem ME_meas : StronglyMeasurable[u2E] ME :=
  (measurable_comap_of_factor πWAZ ME (by
    rintro ⟨w, a, z, v⟩ ⟨w', a', z', v'⟩ h
    simp only [πWAZ_mk, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl, rfl⟩ := h
    rfl)).stronglyMeasurable

/-- A function of `W` alone is `σ(W)`-measurable. -/
theorem meas_u0_of_W (f : Bool → ℝ) : StronglyMeasurable[u0E] (fun ω : ΩE => f ω.1) :=
  (measurable_comap_of_factor πW (fun ω : ΩE => f ω.1) (by
    rintro ⟨w, a, z, v⟩ ⟨w', a', z', v'⟩ h
    simp only [πW_mk] at h
    subst h
    rfl)).stronglyMeasurable

theorem PhibE_meas : StronglyMeasurable[u0E] PhibE :=
  meas_u0_of_W (fun w => PhibE (w, false, false, false))

theorem gE_meas : StronglyMeasurable[u0E] gE := meas_u0_of_W gT

/-! ## §W4 The nuisances are the law's own (conditional expectations, fibre by fibre) -/

/-- **The regression** `E[Y | σ(A, Z, W)] = m(A, Z, W)`: the noise averages out. -/
theorem nuisance_m_W : PE[YE | u2E] =ᵐ[PE] ME := by
  refine (condExp_comap_of_fibre pE_nonneg πWAZ YE (fun l => ME (l.1, l.2.1, l.2.2, false))
    (fun l => ?_)).trans (Filter.Eventually.of_forall fun ω => ?_)
  · obtain ⟨w, a, z⟩ := l
    cases w <;> cases a <;> cases z <;>
      simp only [Fintype.sum_prod_type, Fintype.sum_bool, πWAZ_mk] <;>
      norm_num [pE, YE, ME, muT]
  · obtain ⟨w, a, z, v⟩ := ω
    rfl

/-- **The exposure mechanism** `E[A | σ(W)] = g(1 | W)`. -/
theorem g_is_propensity : PE[AE | u0E] =ᵐ[PE] gE := by
  refine (condExp_comap_of_fibre pE_nonneg πW AE gT (fun l => ?_)).trans
    (Filter.Eventually.of_forall fun ω => ?_)
  · cases l <;> simp only [Fintype.sum_prod_type, Fintype.sum_bool, πW_mk] <;>
      norm_num [pE, AE]
  · rfl

/-- **The propensity given the mediator** `E[A | σ(Z, W)] = e(1 | Z, W)`. -/
theorem e_is_propensity_given_ZW :
    PE[AE | MeasurableSpace.comap πWZ inferInstance] =ᵐ[PE] eE := by
  refine (condExp_comap_of_fibre pE_nonneg πWZ AE (fun l => eT l.2 l.1) (fun l => ?_)).trans
    (Filter.Eventually.of_forall fun ω => ?_)
  · obtain ⟨w, z⟩ := l
    cases w <;> cases z <;> simp only [Fintype.sum_prod_type, Fintype.sum_bool, πWZ_mk] <;>
      norm_num [pE, AE]
  · rfl

/-- **`φ(1, ·)`'s definition** `E[m(1, Z, W) | σ(W)] = φ(1, W)`. -/
theorem phi_def_one :
    PE[fun ω => muT true ω.2.2.1 ω.1 | u0E] =ᵐ[PE] fun ω => phiT true ω.1 := by
  refine (condExp_comap_of_fibre pE_nonneg πW _ (fun w => phiT true w) (fun l => ?_)).trans
    (Filter.Eventually.of_forall fun ω => ?_)
  · cases l <;> simp only [Fintype.sum_prod_type, Fintype.sum_bool, πW_mk] <;>
      norm_num [pE, muT]
  · rfl

/-- **`φ(0, ·)`'s definition** `E[m(0, Z, W) | σ(W)] = φ(0, W)`. -/
theorem phi_def_zero :
    PE[fun ω => muT false ω.2.2.1 ω.1 | u0E] =ᵐ[PE] fun ω => phiT false ω.1 := by
  refine (condExp_comap_of_fibre pE_nonneg πW _ (fun w => phiT false w) (fun l => ?_)).trans
    (Filter.Eventually.of_forall fun ω => ?_)
  · cases l <;> simp only [Fintype.sum_prod_type, Fintype.sum_bool, πW_mk] <;>
      norm_num [pE, muT]
  · rfl

/-- **The tilt average** `E[r_A Φ | σ(W)] = Φ̄`, at the witness. -/
theorem tilt_phi_W : PE[fun ω => rAE ω * PhiE ω | u0E] =ᵐ[PE] PhibE := by
  refine (condExp_comap_of_fibre pE_nonneg πW _ (fun w => PhibE (w, false, false, false))
    (fun l => ?_)).trans (Filter.Eventually.of_forall fun ω => ?_)
  · cases l <;> simp only [Fintype.sum_prod_type, Fintype.sum_bool, πW_mk] <;>
      norm_num [pE, rAE, gdAE, gd1E, gd0E, DE, AE, gE, PhiE, PhibE]
  · obtain ⟨w, a, z, v⟩ := ω
    rfl

/-- **The tilt's unit mass** `E[r_A | σ(W)] = 1`, at the witness. -/
theorem tilt_one_W : PE[rAE | u0E] =ᵐ[PE] fun _ => (1 : ℝ) := by
  refine (condExp_comap_of_fibre pE_nonneg πW rAE (fun _ => (1 : ℝ)) (fun l => ?_)).trans
    (Filter.Eventually.of_forall fun ω => ?_)
  · cases l <;> simp only [Fintype.sum_prod_type, Fintype.sum_bool, πW_mk] <;>
      norm_num [pE, rAE, gdAE, gd1E, gd0E, DE, AE, gE]
  · rfl

/-! ## §W5 Positivity, binarity, square-integrability -/

theorem AE_binary (ω : ΩE) : AE ω = 0 ∨ AE ω = 1 := by
  obtain ⟨w, a, z, v⟩ := ω
  cases a
  · exact Or.inl rfl
  · exact Or.inr rfl

theorem gE_pos (ω : ΩE) : 0 < gE ω ∧ gE ω < 1 := by
  obtain ⟨w, a, z, v⟩ := ω
  cases w <;> norm_num [gE]

theorem eE_pos (ω : ΩE) : 0 < eE ω ∧ eE ω < 1 := by
  obtain ⟨w, a, z, v⟩ := ω
  cases w <;> cases z <;> norm_num [eE]

/-- `θ = E[M_ZW] = 101/48`. -/
theorem theta_eq : psi PE MZWE = 101 / 48 := by
  rw [psi, integral_PE]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  norm_num [pE, MZWE, gd1E, gd0E, DE, gE, muT]

/-! ## §W6 Non-degeneracy -/

/-- The tilt weight is not trivial: `r_A` takes the values `3/2` and `3/4`. -/
theorem rA_nonconstant : rAE (false, true, false, false) = 3 / 2
    ∧ rAE (false, false, false, false) = 3 / 4 := by
  constructor <;> norm_num [rAE, gdAE, gd1E, gd0E, DE, AE, gE]

/-- The propensity given the mediator differs from the one given the covariate
(`marginal_for_conditional` is a real mutation): `e(1 | 0, 0) = 1/7 ≠ 1/3 = g(1 | 0)`. -/
theorem e_ne_g : eE (false, false, false, false) ≠ gE (false, false, false, false) := by
  norm_num [eE, gE]

/-- `φ(1, w) ≠ φ(0, w)` (`frozen_tilt` and `lemma_1_block` are real mutations). -/
theorem phi_moves : phiT true false ≠ phiT false false := by norm_num

/-- `Y` is not a function of `(A, Z, W)`: the regression is a genuine average. -/
theorem Y_noisy : YE (false, false, false, true) ≠ YE (false, false, false, false) := by
  norm_num [YE]

/-! ## §M The audit mutants fail at the witness -/

/-- `g_δ(b | w)`. -/
def gdT (b w : Bool) : ℝ :=
  (if b then epsE * gT w else 1 - gT w) * (epsE * gT w + (1 - gT w))⁻¹

/-- `g(b | w)`, the pmf at level `b`. -/
def gPmf (b w : Bool) : ℝ := if b then gT w else 1 - gT w

/-- `e(b | z, w)`, the pmf at level `b`. -/
def ePmf (b z w : Bool) : ℝ := if b then eT z w else 1 - eT z w

/-- One exposure cell of `E03_NAMED_REFERENCE` (`benchmarks/literature_eif/references/
E_modern.py`, `_e03_cell`), with the three switches the audit mutants flip: `eH`, the
propensity in the outcome block; `phiH`, the `φ` table; `tw`, whether the
treatment-law block carries the tilt weight `g_δ/g`. -/
def cellE (eH : Bool → Bool → Bool → ℝ) (phiH : Bool → Bool → ℝ) (tw : Bool) (b : Bool)
    (ω : ΩE) : ℝ :=
  gdT b ω.1 * (eH b ω.2.2.1 ω.1)⁻¹ * (YE ω - muT b ω.2.2.1 ω.1)
    + (if tw then gdT b ω.1 * (gPmf b ω.1)⁻¹ else 1)
      * (phiH b ω.1 - (phiH true ω.1 * gdT true ω.1 + phiH false ω.1 * gdT false ω.1))
    + (muT true ω.2.2.1 ω.1 * gdT true ω.1 + muT false ω.2.2.1 ω.1 * gdT false ω.1)

/-- `E03_NAMED_REFERENCE = A · cell(1) + (1 − A) · cell(0) − θ`, with the switches;
`swap` exchanges the observation's exposure arm (`A ↦ 1 − A`). -/
def refE (eH : Bool → Bool → Bool → ℝ) (phiH : Bool → Bool → ℝ) (tw swap : Bool)
    (ω : ΩE) : ℝ :=
  (if swap then 1 - AE ω else AE ω) * cellE eH phiH tw true ω
    + (1 - (if swap then 1 - AE ω else AE ω)) * cellE eH phiH tw false ω - psi PE MZWE

/-- The compiled derivative's representer at the witness. -/
def KE : ΩE → ℝ := hRepr rYE YE ME rAE PhiE PhibE MZWE

/-- **Positive control.** The named reference IS the prelude's candidate at the
witness, on every atom. -/
theorem namedRef_eq_candidate (ω : ΩE) :
    refE ePmf phiT true false ω = candidateRaw PE rYE YE ME rAE PhiE PhibE MZWE ω := by
  obtain ⟨w, a, z, v⟩ := ω
  simp only [refE, cellE, candidateRaw, theta_eq]
  cases w <;> cases a <;> cases z <;> cases v <;>
    norm_num [gdT, gPmf, ePmf, hRepr, rYE, rAE, gdAE, gd1E, gd0E, DE, AE, gE, eE, YE, ME,
      PhiE, PhibE, MZWE, muT]

/-- Mutant `arm_swap`: the exposure arms exchanged at the observation. -/
def armSwapE : ΩE → ℝ := refE ePmf phiT true true
/-- Mutant `marginal_for_conditional`: `e(a | z, w)` replaced by `g(a | w)`. -/
def marginalE : ΩE → ℝ := refE (fun b _ w => gPmf b w) phiT true false
/-- Mutant `frozen_tilt`: no treatment-law block (`φ ≡ 0`). -/
def frozenTiltE : ΩE → ℝ := refE ePmf (fun _ _ => 0) true false
/-- Mutant `lemma_1_block`: the treatment-law block without the tilt weight `g_δ/g`
(a fixed intervention's block). -/
def lemma1E : ΩE → ℝ := refE ePmf phiT false false

/-- `arm_swap` does not represent `⟪K, ·⟫` on mean-zero scores. -/
theorem arm_swap_fails :
    ¬ ∀ s : ΩE → ℝ, MemLp s 2 PE → ∫ ω, s ω ∂PE = 0 →
      ∫ ω, armSwapE ω * s ω ∂PE = ∫ ω, KE ω * s ω ∂PE :=
  mutant_fails_of_two_atoms (false, false, false, false) (false, false, false, true)
    (pE_pos _) (pE_pos _) (by
      simp only [armSwapE, refE, cellE, KE, theta_eq]
      norm_num [gdT, gPmf, ePmf, hRepr, rYE, rAE, gdAE, gd1E, gd0E, DE, AE, gE, eE, YE, ME,
        PhiE, PhibE, MZWE, muT])

/-- `marginal_for_conditional` does not represent `⟪K, ·⟫` on mean-zero scores. -/
theorem marginal_for_conditional_fails :
    ¬ ∀ s : ΩE → ℝ, MemLp s 2 PE → ∫ ω, s ω ∂PE = 0 →
      ∫ ω, marginalE ω * s ω ∂PE = ∫ ω, KE ω * s ω ∂PE :=
  mutant_fails_of_two_atoms (false, false, false, false) (false, false, false, true)
    (pE_pos _) (pE_pos _) (by
      simp only [marginalE, refE, cellE, KE, theta_eq]
      norm_num [gdT, gPmf, ePmf, hRepr, rYE, rAE, gdAE, gd1E, gd0E, DE, AE, gE, eE, YE, ME,
        PhiE, PhibE, MZWE, muT])

/-- `frozen_tilt` does not represent `⟪K, ·⟫` on mean-zero scores. -/
theorem frozen_tilt_fails :
    ¬ ∀ s : ΩE → ℝ, MemLp s 2 PE → ∫ ω, s ω ∂PE = 0 →
      ∫ ω, frozenTiltE ω * s ω ∂PE = ∫ ω, KE ω * s ω ∂PE :=
  mutant_fails_of_two_atoms (false, false, false, false) (false, true, false, false)
    (pE_pos _) (pE_pos _) (by
      simp only [frozenTiltE, refE, cellE, KE, theta_eq]
      norm_num [gdT, gPmf, ePmf, hRepr, rYE, rAE, gdAE, gd1E, gd0E, DE, AE, gE, eE, YE, ME,
        PhiE, PhibE, MZWE, muT])

/-- `lemma_1_block` does not represent `⟪K, ·⟫` on mean-zero scores. -/
theorem lemma_1_block_fails :
    ¬ ∀ s : ΩE → ℝ, MemLp s 2 PE → ∫ ω, s ω ∂PE = 0 →
      ∫ ω, lemma1E ω * s ω ∂PE = ∫ ω, KE ω * s ω ∂PE :=
  mutant_fails_of_two_atoms (false, false, false, false) (false, true, false, false)
    (pE_pos _) (pE_pos _) (by
      simp only [lemma1E, refE, cellE, KE, theta_eq]
      norm_num [gdT, gPmf, ePmf, hRepr, rYE, rAE, gdAE, gd1E, gd0E, DE, AE, gE, eE, YE, ME,
        PhiE, PhibE, MZWE, muT])

/-- The candidate is not zero: at the atom `(0, 0, 0, 0)` it is `−87/32`. -/
theorem candidate_at_atom :
    candidateRaw PE rYE YE ME rAE PhiE PhibE MZWE (false, false, false, false) = -87 / 32 := by
  simp only [candidateRaw, theta_eq]
  norm_num [hRepr, rYE, rAE, gdAE, gd1E, gd0E, DE, AE, gE, eE, YE, ME, PhiE, PhibE, MZWE, muT]

theorem candidate_not_ae_zero :
    ¬ candidateRaw PE rYE YE ME rAE PhiE PhibE MZWE =ᵐ[PE] fun _ => (0 : ℝ) :=
  not_ae_zero_of_atom (false, false, false, false) (pE_pos _)
    (by rw [candidate_at_atom]; norm_num)

/-! ## §N `nuisance_g` is where the propensity enters, and it is needed

In the certificate's own binding (`r_A`, `Φ̄` built from `g` by the tilt formulas),
take a WRONG propensity `g'(1 | w) = 1/2` (still in `(0, 1)`) and rebuild every
object that the certificate builds from `g` (`r_Y'`, `r_A'`, `Φ̄'`, `M_ZW'`). Every
field of `TiltLaw` that mentions a rebuilt object, other than `nuisance_g`, still
holds (`misspecified_other_fields`); the remaining fields do not mention them and
are those of `witness_law`. But `nuisance_g` fails (`misspecified_nuisance_g_fails`),
the tilt's unit mass fails (`E[r_A' | W = 0] = 8/9`, `misspecified_tilt_one_fails`),
the treatment-law block is not centred (`E[r_A'(Φ − Φ̄')] = −17/162`), and the
certificate's candidate built this way has mean `−17/162 ≠ 0`
(`misspecified_candidate_mean`). So `E[A | σ(W)] = g` cannot be dropped: it is what
the two derived tilt identities rest on. -/

/-- The misspecified propensity `g' ≡ 1/2`. -/
def gE' (_ω : ΩE) : ℝ := 1 / 2
def DE' (ω : ΩE) : ℝ := epsE * gE' ω + (1 - gE' ω)
def gd1E' (ω : ΩE) : ℝ := epsE * gE' ω * (DE' ω)⁻¹
def gd0E' (ω : ΩE) : ℝ := (1 - gE' ω) * (DE' ω)⁻¹
def gdAE' (ω : ΩE) : ℝ := AE ω * gd1E' ω + (1 - AE ω) * gd0E' ω
def rAE' (ω : ΩE) : ℝ := gdAE' ω * (AE ω * gE' ω + (1 - AE ω) * (1 - gE' ω))⁻¹
def PhibE' (ω : ΩE) : ℝ := phiT true ω.1 * gd1E' ω + phiT false ω.1 * gd0E' ω
def rYE' (ω : ΩE) : ℝ := gdAE' ω * (AE ω * eE ω + (1 - AE ω) * (1 - eE ω))⁻¹
def MZWE' (ω : ΩE) : ℝ := muT true ω.2.2.1 ω.1 * gd1E' ω + muT false ω.2.2.1 ω.1 * gd0E' ω

theorem misspecified_mass : PE[rAE' | u0E] =ᵐ[PE] fun ω => (if ω.1 then 1 else 8 / 9 : ℝ) := by
  refine (condExp_comap_of_fibre pE_nonneg πW rAE' (fun w => if w then 1 else 8 / 9)
    (fun l => ?_)).trans (Filter.Eventually.of_forall fun ω => ?_)
  · cases l <;> simp only [Fintype.sum_prod_type, Fintype.sum_bool, πW_mk] <;>
      norm_num [pE, rAE', gdAE', gd1E', gd0E', DE', AE, gE']
  · rfl

/-- With the wrong propensity, the unit-mass identity FAILS. -/
theorem misspecified_tilt_one_fails : ¬ PE[rAE' | u0E] =ᵐ[PE] fun _ => (1 : ℝ) := by
  intro h
  have h2 := misspecified_mass.symm.trans h
  have := lawOf_ae_at h2 (false, false, false, false) (pE_pos _)
  norm_num at this

/-- With the wrong propensity, the treatment-law block is NOT centred. -/
theorem misspecified_block_mean :
    ∫ ω, rAE' ω * (PhiE ω - PhibE' ω) ∂PE = -17 / 162 := by
  rw [integral_PE]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  norm_num [pE, rAE', gdAE', gd1E', gd0E', DE', AE, gE', PhiE, PhibE']

/-- Every field of `TiltLaw` that mentions a rebuilt object, other than
`nuisance_g`, still holds with the wrong propensity (`g_pos`, `g_meas`, `rY_meas`,
`rY_bdd`, `MZW_L2`, `rA_tilt`, `Phib_def`, in that order). -/
theorem misspecified_other_fields :
    (∀ ω, 0 < gE' ω ∧ gE' ω < 1) ∧ StronglyMeasurable[u0E] gE'
      ∧ StronglyMeasurable[u2E] rYE' ∧ (∃ C, ∀ ω, |rYE' ω| ≤ C) ∧ MemLp MZWE' 2 PE
      ∧ (∀ ω, rAE' ω * (epsE * gE' ω + (1 - gE' ω)) = epsE * AE ω + (1 - AE ω))
      ∧ (∀ ω, PhibE' ω * (epsE * gE' ω + (1 - gE' ω))
          = epsE * gE' ω * phi1E ω + (1 - gE' ω) * phi0E ω) :=
  ⟨fun _ => by norm_num [gE'], meas_u0_of_W (fun _ => 1 / 2),
    (measurable_comap_of_factor πWAZ rYE' (by
      rintro ⟨w, a, z, v⟩ ⟨w', a', z', v'⟩ h
      simp only [πWAZ_mk, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      rfl)).stronglyMeasurable,
    bdd_of_fintype _, MemLp.of_discrete,
    fun ω => by
      obtain ⟨w, a, z, v⟩ := ω
      cases w <;> cases a <;> norm_num [rAE', gdAE', gd1E', gd0E', DE', AE, gE'],
    fun ω => by
      obtain ⟨w, a, z, v⟩ := ω
      cases w <;> norm_num [PhibE', gd1E', gd0E', DE', gE', phi1E, phi0E]⟩

/-- With the wrong propensity, `nuisance_g` FAILS: the derived structure excludes
exactly the laws at which the tilt identities fail. -/
theorem misspecified_nuisance_g_fails : ¬ PE[AE | u0E] =ᵐ[PE] gE' := by
  intro h
  have h2 := g_is_propensity.symm.trans h
  have := lawOf_ae_at h2 (false, false, false, false) (pE_pos _)
  norm_num [gE, gE'] at this

/-- **The conclusion fails without `nuisance_g`**: the certificate's candidate built
from the wrong propensity has mean `−17/162`, not `0`. -/
theorem misspecified_candidate_mean :
    ∫ ω, candidateRaw PE rYE' YE ME rAE' PhiE PhibE' MZWE' ω ∂PE = -17 / 162 := by
  simp only [candidateRaw, hRepr, psi, integral_PE]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  norm_num [pE, rYE', rAE', gdAE', gd1E', gd0E', DE', AE, gE', eE, YE, ME, PhiE, PhibE',
    MZWE', muT]

#print axioms nuisance_m_W
#print axioms g_is_propensity
#print axioms e_is_propensity_given_ZW
#print axioms phi_def_one
#print axioms phi_def_zero
#print axioms tilt_phi_W
#print axioms tilt_one_W
#print axioms theta_eq
#print axioms sigma_strict
#print axioms rA_nonconstant
#print axioms e_ne_g
#print axioms phi_moves
#print axioms Y_noisy
#print axioms namedRef_eq_candidate
#print axioms arm_swap_fails
#print axioms marginal_for_conditional_fails
#print axioms frozen_tilt_fails
#print axioms lemma_1_block_fails
#print axioms candidate_not_ae_zero
#print axioms misspecified_tilt_one_fails
#print axioms misspecified_block_mean
#print axioms misspecified_other_fields
#print axioms misspecified_nuisance_g_fails
#print axioms misspecified_candidate_mean
