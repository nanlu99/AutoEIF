/-! ## §I Every field of `TiltLaw`, at the witness -/

/-- **The premise set of `stochastic_mediation_tilt_isEIF` is inhabited.** Every field
of `TiltLaw` holds at the sixteen-atom law, with the objects in the shape the certificate
binds them (its exact arguments: `Generated.generated_law_inhabited`): the propensity's binding `E[A | σ(W)] = g` (`g_is_propensity`), Lemma 2's
tilt `r_A (ε g + 1 − g) = ε^A`, `Φ = φ(A, W)` and
`Φ̄ (ε g + 1 − g) = ε g φ(1, W) + (1 − g) φ(0, W)`. -/
theorem witness_law :
    TiltLaw PE u0E u2E epsE AE gE eE rYE YE ME rAE PhiE PhibE MZWE phi1E phi0E where
  eps_pos := by norm_num
  le0 := comap_le_of_discrete πW
  le2 := comap_le_of_discrete πWAZ
  rY_meas := rYE_meas
  M_meas := ME_meas
  rY_bdd := bdd_of_fintype rYE
  A_binary := AE_binary
  g_pos := gE_pos
  e_pos := eE_pos
  Y_L2 := MemLp.of_discrete
  Phi_L2 := MemLp.of_discrete
  MZW_L2 := MemLp.of_discrete
  nuisance_m := nuisance_m_W
  nuisance_g := g_is_propensity
  g_meas := gE_meas
  rA_tilt := fun ω => by
    obtain ⟨w, a, z, v⟩ := ω
    cases w <;> cases a <;> norm_num [rAE, gdAE, gd1E, gd0E, DE, AE, gE]
  phi1_meas := meas_u0_of_W (phiT true)
  phi0_meas := meas_u0_of_W (phiT false)
  Phi_def := fun ω => by
    obtain ⟨w, a, z, v⟩ := ω
    cases a <;> simp [PhiE, AE, phi1E, phi0E]
  Phib_def := fun ω => by
    obtain ⟨w, a, z, v⟩ := ω
    cases w <;> norm_num [PhibE, gd1E, gd0E, DE, gE, phi1E, phi0E]

/-- **The headline, applied at the witness.** -/
theorem witness_isEIF :
    Pathwise.IsEfficientInfluenceFunction PE (⊤ : Submodule ℝ ↥(L2ZeroMean PE))
      (derivCLM witness_law (⊤ : Submodule ℝ ↥(L2ZeroMean PE)))
      (candidate witness_law).toL2ZeroMean :=
  stochastic_mediation_tilt_isEIF witness_law

/-- The certified candidate at the witness is not almost surely zero. -/
theorem witness_candidate_nonzero :
    ¬ (candidate witness_law).raw =ᵐ[PE] fun _ => (0 : ℝ) :=
  candidate_not_ae_zero

#print axioms witness_law
#print axioms witness_isEIF
#print axioms witness_candidate_nonzero
