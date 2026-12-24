/-! ## Statement:
Ψ(P) = E_P[Y | G = 1] − E_P[Y | G = 0],  nonparametric model, G ∈ {0,1}.

The target program is Ψ(P) = E_{Q1}[m] − E_{Q0}[m] with m(g) = E_P[Y | G = g].
Q1 and Q0 are the point masses at G = 1 and G = 0, so Ψ(P) = m(1) − m(0). -/

/-- Conditional mean `E_Q[Y | G = k]` for a discrete coordinate `G`, written as the explicit
ratio `∫ Y·1{G = k} dQ / Q(G = k)`. It is recomputed under whatever measure `Q` is supplied. -/
noncomputable def condMean01 {Ω : Type*} [MeasurableSpace Ω]
    (Q : Measure Ω) (Y G : Ω → ℝ) (k : ℝ) : ℝ :=
  (∫ ω, (if G ω = k then Y ω else 0) ∂Q) / Q.real {ω | G ω = k}

/-- **Ψ as a function of the measure `Q`.** Every nuisance (the two conditional means and the
two cell probabilities) is recomputed under `Q`. Nothing is frozen at `P`. -/
noncomputable def psiFun {Ω : Type*} [MeasurableSpace Ω]
    (Q : Measure Ω) (Y G : Ω → ℝ) : ℝ :=
  condMean01 Q Y G 1 - condMean01 Q Y G 0

/-- The system's candidate EIF, as a function of the evaluation point `ω` (with `Y ω = Y*`,
`G ω = G*`) and of `P`. It is the sympy expression verbatim:
`(Y* f0 δ(1,G*) − Y* f1 δ(0,G*) − f0 δ(1,G*) E[Y|G=1] + f1 δ(0,G*) E[Y|G=0]) / (f0 f1)`
with `f_k = P(G = k)`. Equivalently, `1{G*=1}(Y*−m1)/f1 − 1{G*=0}(Y*−m0)/f0`. -/
noncomputable def phiCand {Ω : Type*} [MeasurableSpace Ω]
    (P : Measure Ω) (Y G : Ω → ℝ) (ω : Ω) : ℝ :=
  (Y ω * P.real {ω' | G ω' = 0} * (if G ω = 1 then (1 : ℝ) else 0)
    - Y ω * P.real {ω' | G ω' = 1} * (if G ω = 0 then (1 : ℝ) else 0)
    - P.real {ω' | G ω' = 0} * (if G ω = 1 then (1 : ℝ) else 0) * condMean01 P Y G 1
    + P.real {ω' | G ω' = 1} * (if G ω = 0 then (1 : ℝ) else 0) * condMean01 P Y G 0)
  / (P.real {ω' | G ω' = 0} * P.real {ω' | G ω' = 1})

-- BEGIN PROVER LEMMAS
-- END PROVER LEMMAS

/-- **Candidate EIF statement.**

Hypotheses, all from the problem or genuinely needed regularity:
* `hY`, `hG` (measurability of the coordinates): needed so the events and integrals are defined.
* `hYL2` (`Y ∈ L²(P)`): regularity needed for `phi ∈ L²` and for `Y` to be integrable along paths.
* `hGbin` (G discrete, taking values 0 or 1): the problem's discreteness assumption.
* `hpos1`, `hpos2` (`0 < P(G=1) < 1`): the problem's positivity assumption.
* `s`, `cM` and the score hypotheses: `s` is a bounded measurable mean-zero score
  (`|s| ≤ cM`, `0 < cM`). Bounded scores are dense in the full tangent space L²₀(P) of the
  nonparametric model. The hypotheses are per-score, not quantified over `t`.

Conclusions: `phi ∈ L²(P)` and `E_P[phi] = 0`. For every such score, the path
`dP_t = (1 + t s) dP` passes through `P`, is a probability measure absolutely continuous w.r.t. `P`
for `|t| < 1/cM`, and `t ↦ Ψ(P_t)` (all nuisances recomputed under `P_t`) has derivative
`∫ phi · s dP` at `t = 0`. -/
theorem eif_certificate {Ω : Type*} [MeasurableSpace Ω]
    (P : Measure Ω) [IsProbabilityMeasure P]
    (Y G : Ω → ℝ) (hY : Measurable Y) (hG : Measurable G)
    (hYL2 : MemLp Y 2 P)
    (hGbin : ∀ ω, G ω = 0 ∨ G ω = 1)
    (hpos1 : 0 < P.real {ω | G ω = 1})
    (hpos2 : P.real {ω | G ω = 1} < 1) :
    MemLp (phiCand P Y G) 2 P
    ∧ ∫ ω, phiCand P Y G ω ∂P = 0
    ∧ ∀ (s : Ω → ℝ) (cM : ℝ) (hcMpos : 0 < cM)
        (hcbdd : ∀ ω, |s ω| ≤ cM) (hcmeas : Measurable s)
        (hcsint : Integrable s P) (hcszero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y G)
        (∫ ω, phiCand P Y G ω * s ω ∂P) 0 := by
  -- BEGIN PROOF
  sorry
  -- END PROOF
