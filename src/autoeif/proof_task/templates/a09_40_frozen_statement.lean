-- A generous elaboration budget for the prover's proof (default 200000).  It is
-- part of the frozen text because the prover may not write before the statement.
set_option maxHeartbeats 4000000 in
/-- **Target derivative (FROZEN STATEMENT; the proof is the prover's).**

Under exactly the hypotheses of the default certificate -- `F_P(q) = 1/3`
(`hroot`), `F_P` differentiable at `q` with slope `A` (`hA`), `A ≠ 0` (`hA0`):

1. `q` IS the target: `Ψ(P) = q`;
2. for every tangent vector `g` and every bounded, measurable, mean-zero
   representative `s` of it, the path `dP_t = (1 + t·s) dP` passes through `P`,
   is a probability measure dominated by `P` for `|t| < 1/cM`, and
   `t ↦ Ψ(P_t)` -- the generalized inverse of the PERTURBED law, not a selected
   root -- has derivative `dψ(g) = ⟪hRepr, g⟫ = −E_P[s·(1{Y ≤ q} − 1/3)]/A` at
   `t = 0` (two-sided). -/
theorem target_derivative (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) :
    psiFun P Y = q
    ∧ ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) (cM : ℝ) (hcMpos : 0 < cM)
      (hcbdd : ∀ ω, |s ω| ≤ cM) (hcmeas : Measurable s)
      (hcsint : Integrable s P) (hcszero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y)
        (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 := by
