
#print axioms target_derivative

/-- **AutoEIF joined certificate.**  Three clauses under the hypotheses of the
default certificate, and the last two are what make the first a statement about
the DECLARED estimand:

1. the candidate is the efficient influence function of `dψ = ⟪hRepr, ·⟫` on the
   full nonparametric tangent space (the default certificate, unchanged);
2. the parameter value `q` named by the hypotheses is `Ψ(P)`;
3. along every bounded affine path whose score `s` represents a tangent vector
   `g`, the derivative of Ψ -- defined in Lean from the specification, above --
   is exactly `dψ g`.

Assembled from `autoeif_certificate` and `target_derivative`; no proof content
of its own. -/
theorem joined_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean
    ∧ psiFun P Y = q
    ∧ ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) (cM : ℝ) (hcMpos : 0 < cM)
      (hcbdd : ∀ ω, |s ω| ≤ cM) (hcmeas : Measurable s)
      (hcsint : Integrable s P) (hcszero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y)
        (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 :=
  ⟨autoeif_certificate P Y q A hY hroot hA hA0 hh,
   target_derivative P Y q A hY hroot hA hA0 hh⟩

#print axioms joined_certificate
