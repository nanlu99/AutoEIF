
/-! # PART 3 — END-TO-END EXTENSION FOR THE KNOWN-PROPENSITY MODEL (FROZEN STATEMENTS)

Everything above this comment is ALREADY PROVED and inlined verbatim:

* PART 1 — the default AutoEIF certificate of the specification
  (route `retained_chain_projection_geometry`), theorem
  `AutoEIF.Generated.autoeif_certificate`. It says: the candidate `φ` is the efficient influence
  function of the functional `dψ = ⟪hRepr, ·⟫` relative to the DECLARED tangent space
  `tangent P c0 c1 c2` (the algebraic span of the retained filtration blocks).
* PART 2 — the bounded-affine-path prelude `AutoEIF.PsiDeriv` (`lean/proofs/PsiDeriv.lean`), as the
  code generator inlines it into the joined certificates.

Naming. The certificate names the observed coordinates in sorted order:

    c0 = A   (treatment),      c1 = X   (covariate),      c2 = Y   (outcome).

`filtration c0 c1 c2` is the chain `F 0 = ⊥ ⊆ F 1 = σ(X) ⊆ F 2 = σ(A, X) ⊆ F 3 = σ(A, X, Y)`;
block `j` consists of the `F (j+1)`-measurable functions centred given `F j`. The model keeps
block 0 (law of `X`) and block 2 (law of `Y` given `(X, A)`) and DROPS block 1 (law of `A` given
`X`, which is KNOWN): `retainedIndices = {0, 2}`.

What the default certificate does NOT say, and what this part states:

* (T-A)  along every path `dP_t = (1 + t·s) dP` whose score `s = u0 + u2` is a sum of bounded
  elements of the two retained blocks, `P_t` is a law OF THE MODEL (in particular the conditional
  law of `A` given `X` under `P_t` is still the known kernel `π₀`), and `t ↦ Ψ(P_t) = ∫ Y dP_t`
  has derivative `⟪hRepr, s⟫_{L²(P)}` at `t = 0`;
* (T-B1) every element of the declared tangent space is an `L²(P)`-limit of linear combinations
  of such scores;
* (T-B2) conversely the closed linear span of such scores is contained in the declared tangent
  space (i.e. the declared span is already closed).

These three statements are FROZEN below as closed propositions (`def … : Prop`). They are proved
(or not) in the prover region at the end of the file; the joined theorem is assembled from them
here, with no `sorry`, by `joined_of_frozen`. -/

universe u

open MeasureTheory ProbabilityTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped InnerProductSpace ENNReal

namespace AutoEIF.Generated

variable {Ω : Type*} [m₀ : MeasurableSpace Ω]

/-! ## The target, as a function of the measure -/

/-- **Ψ as a function of the measure**: `Ψ(Q) = E_Q[Y] = ∫ c2 dQ` (`c2 = Y`). Written from the
estimand of the specification (`mean` of `Y`), not from the candidate. -/
noncomputable def psiFun (Q : Measure Ω) (c0 c1 c2 : Ω → ℝ) : ℝ :=
  ∫ ω, (c2 ω) ∂Q

/-! ## The model -/

/-- **Membership of the known-propensity model.** `InModel π₀ c0 c1 c2 Q` says that the law `Q` of
the observation `(X, A, Y) = (c1, c0, c2)` belongs to the model

    { Q : Q a probability measure,  E_Q[Y²] < ∞,  the conditional law of A given X is π₀ }.

* `isProb` — `Q` is a probability measure;
* `sqIntegrable` — `E_Q[Y²] < ∞`;
* `knownFactor` — the joint law of `(X, A)` under `Q` is the composition of the law of `X` under
  `Q` with the FIXED Markov kernel `π₀ : Kernel ℝ ℝ` (`π₀ x` = the known law of `A` given `X = x`).
  For measurable `X, A` this is Mathlib's characterisation of "`π₀` is a regular conditional
  distribution of `A` given `X` under `Q`" (`ProbabilityTheory.condDistrib_ae_eq_of_measure_eq_compProd`,
  `ProbabilityTheory.compProd_map_condDistrib`).

The law of `X` and the conditional law of `Y` given `(X, A)` are not restricted. -/
structure InModel (π₀ : Kernel ℝ ℝ) (c0 c1 c2 : Ω → ℝ) (Q : Measure Ω) : Prop where
  isProb : IsProbabilityMeasure Q
  sqIntegrable : MemLp (fun ω => (c2 ω)) 2 Q
  knownFactor :
    Q.map (fun ω => ((c1 ω), (c0 ω))) = (Q.map (fun ω => (c1 ω))) ⊗ₘ π₀

/-! ## The path class -/

/-- **A bounded score of the model**, given by its two retained-block components:

* `u0` is an element of block 0: `σ(X)`-measurable, integrable, and `E_P[u0 | ⊥] = 0`, i.e.
  `u0 = a(X)` with `E_P[a(X)] = 0`;
* `u2` is an element of block 2: `σ(A, X, Y)`-measurable, integrable, and
  `E_P[u2 | σ(A, X)] = 0`, i.e. `u2 = b(X, A, Y)` with `E_P[b | X, A] = 0`;
* both are bounded EVERYWHERE by `M > 0`.

`MemBlock` and `filtration` are the certificate's own objects. The score of the pair is the function
`fun ω => u0 ω + u2 ω`, bounded by `2 * M`; the path is `AutoEIF.PsiDeriv.affinePath P (u0 + u2) t`,
i.e. `dP_t = (1 + t·(u0 + u2)) dP`, admissible for `|t| < 1 / (2 * M)`. -/
structure IsModelScore (P : Measure Ω) (c0 c1 c2 : Ω → ℝ) (u0 u2 : Ω → ℝ) (M : ℝ) : Prop where
  pos : 0 < M
  block0 : AutoEIF.FactorizedTangent.MemBlock P (filtration c0 c1 c2) 0 u0
  bound0 : ∀ ω, |u0 ω| ≤ M
  block2 : AutoEIF.FactorizedTangent.MemBlock P (filtration c0 c1 c2) 2 u2
  bound2 : ∀ ω, |u2 ω| ≤ M

/-- The set of `L²₀(P)` classes of the bounded scores of the model. -/
def boundedModelScores (P : Measure Ω) [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ) :
    Set ↥(L2ZeroMean P) :=
  {g | ∃ (u0 u2 : Ω → ℝ) (M : ℝ), IsModelScore P c0 c1 c2 u0 u2 M ∧
      ((((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] fun ω => u0 ω + u2 ω)}

/-- **The tangent space of the path class**: the closed linear span, in `L²₀(P)`, of the bounded
scores of the model. -/
noncomputable def pathTangent (P : Measure Ω) [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ) :
    Submodule ℝ ↥(L2ZeroMean P) :=
  (Submodule.span ℝ (boundedModelScores P c0 c1 c2)).topologicalClosure

/-! ## The three frozen statements -/

/-- **(T-A) FROZEN STATEMENT — the bounded affine paths stay in the model, and Ψ is differentiable
along them with derivative `⟪hRepr, s⟫`.**

For every law `P` of the model (`hP`), and every bounded score `(u0, u2)` with bound `M`, writing
`s = u0 + u2` and `P_t = affinePath P s t` (`dP_t = (1 + t s) dP`):

1. `P_0 = P`;
2. `0 < 1 / (2 M)`;
3. for every `t` with `|t| < 1 / (2 M)`: `P_t` IS IN THE MODEL — a probability measure, with
   `E_{P_t}[Y²] < ∞`, and with the SAME known conditional law `π₀` of `A` given `X` — and
   `P_t ≪ P`;
4. `t ↦ Ψ(P_t) = ∫ Y dP_t` has derivative `∫ hRepr · s dP = ⟪hRepr, s⟫_{L²(P)}` at `t = 0`, where
   `hRepr = Y − E_P[Y]` is the representer written into the default certificate.

The hypotheses `hh … htop` are exactly the hypotheses of the default certificate. -/
def TargetDerivativeAlongModelPaths_Statement : Prop :=
  ∀ {Ω : Type u} [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (c0 c1 c2 : Ω → ℝ)
    (hh : MemLp (hRepr P c0 c1 c2) 2 P) (hk0 : Integrable (fun ω => (c2 ω)) P)
    (hMeas : StronglyMeasurable (hRepr P c0 c1 c2))
    (hmono : Monotone (filtration c0 c1 c2))
    (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀)
    (htop : filtration c0 c1 c2 3 = m₀)
    (π₀ : Kernel ℝ ℝ) [IsMarkovKernel π₀]
    (hP : InModel π₀ c0 c1 c2 P)
    (u0 u2 : Ω → ℝ) (M : ℝ) (hs : IsModelScore P c0 c1 c2 u0 u2 M),
    AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) 0 = P ∧ 0 < 1 / (2 * M) ∧
    (∀ t : ℝ, |t| < 1 / (2 * M) →
      InModel π₀ c0 c1 c2 (AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t) ∧
      Measure.AbsolutelyContinuous
        (AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t) P) ∧
    HasDerivAt
      (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t) c0 c1 c2)
      (∫ ω, hRepr P c0 c1 c2 ω * (u0 ω + u2 ω) ∂P) 0

/-- **(T-B1) FROZEN STATEMENT — the bounded model scores are dense in the declared tangent
space.** Every element of the certificate's declared tangent space `tangent P c0 c1 c2` (the
algebraic span of ALL square-integrable elements of the retained blocks 0 and 2) lies in the
closed linear span of the bounded scores of the model. -/
def TangentLePathTangent_Statement : Prop :=
  ∀ {Ω : Type u} [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (c0 c1 c2 : Ω → ℝ)
    (hh : MemLp (hRepr P c0 c1 c2) 2 P) (hk0 : Integrable (fun ω => (c2 ω)) P)
    (hMeas : StronglyMeasurable (hRepr P c0 c1 c2))
    (hmono : Monotone (filtration c0 c1 c2))
    (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀)
    (htop : filtration c0 c1 c2 3 = m₀),
    tangent P c0 c1 c2 ≤ pathTangent P c0 c1 c2

/-- **(T-B2) FROZEN STATEMENT — the declared tangent space is closed.** The closed linear span of
the bounded scores of the model is contained in the certificate's declared tangent space
`tangent P c0 c1 c2`, which is an ALGEBRAIC span: this holds because the retained-block span is
already a closed subspace of `L²₀(P)`. -/
def PathTangentLeTangent_Statement : Prop :=
  ∀ {Ω : Type u} [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (c0 c1 c2 : Ω → ℝ)
    (hh : MemLp (hRepr P c0 c1 c2) 2 P) (hk0 : Integrable (fun ω => (c2 ω)) P)
    (hMeas : StronglyMeasurable (hRepr P c0 c1 c2))
    (hmono : Monotone (filtration c0 c1 c2))
    (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀)
    (htop : filtration c0 c1 c2 3 = m₀),
    pathTangent P c0 c1 c2 ≤ tangent P c0 c1 c2

/-! ## The joined statements -/

/-- **JOINED STATEMENT (needs T-A and T-B1).** For every law `P` of the known-propensity model:

(I)   the certificate's candidate `φ` is the EFFICIENT INFLUENCE FUNCTION of `dψ = ⟪hRepr, ·⟫`
      relative to `pathTangent P c0 c1 c2`, the closed linear span of the scores of the path class
      `𝒫 = { dP_t = (1 + t (u0 + u2)) dP : (u0, u2) a bounded score of the model }`:
      `⟪φ, g⟫ = dψ g` for every `g` in that space, and `φ` belongs to it;
(II)  that space is the closure of the certificate's declared tangent space;
(III) every path of `𝒫` passes through `P`, stays IN THE MODEL for `|t| < 1 / (2 M)` (probability
      measure, `E[Y²] < ∞`, conditional law of `A` given `X` equal to the known `π₀`), is
      dominated by `P`, and along it the ORIGINAL target `Ψ(Q) = ∫ Y dQ` has derivative `dψ g` at
      `t = 0`, for every `g` of the tangent space represented by the score `u0 + u2`;
(IV)  the same derivative equals `∫ φ · (u0 + u2) dP = ⟪φ, s⟫_{L²(P)}`: `φ` is a gradient of `Ψ`
      along every path of `𝒫`.

In words: **`φ = Y − μ(X, A) + m(X) − Ψ(P)` is the efficient influence function of
`Ψ(P) = E_P[Y]` relative to the class of bounded-score affine paths
`dP_t = (1 + t (a(X) + b(X, A, Y))) dP`, `E a = 0`, `E[b | X, A] = 0`, all of which are proved to
lie inside the known-propensity model.**

NOT established here: that EVERY bounded-score affine path inside the model has a score of this
form (the converse inclusion / maximality of the tangent set); differentiability along paths
other than bounded affine ones (no `PathwiseDifferentiableAt` over all QMD paths). -/
def Joined_Statement : Prop :=
  ∀ {Ω : Type u} [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (c0 c1 c2 : Ω → ℝ)
    (hh : MemLp (hRepr P c0 c1 c2) 2 P) (hk0 : Integrable (fun ω => (c2 ω)) P)
    (hMeas : StronglyMeasurable (hRepr P c0 c1 c2))
    (hmono : Monotone (filtration c0 c1 c2))
    (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀)
    (htop : filtration c0 c1 c2 3 = m₀)
    (π₀ : Kernel ℝ ℝ) [IsMarkovKernel π₀]
    (hP : InModel π₀ c0 c1 c2 P),
    Pathwise.IsEfficientInfluenceFunction P (pathTangent P c0 c1 c2)
      (deriv P c0 c1 c2 hh (pathTangent P c0 c1 c2))
      (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean
    ∧ (tangent P c0 c1 c2).topologicalClosure = pathTangent P c0 c1 c2
    ∧ (∀ (g : ↥(pathTangent P c0 c1 c2)) (u0 u2 : Ω → ℝ) (M : ℝ)
        (hs : IsModelScore P c0 c1 c2 u0 u2 M)
        (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] fun ω => u0 ω + u2 ω),
        AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) 0 = P ∧ 0 < 1 / (2 * M) ∧
        (∀ t : ℝ, |t| < 1 / (2 * M) →
          InModel π₀ c0 c1 c2 (AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t) ∧
          Measure.AbsolutelyContinuous
            (AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t) P) ∧
        HasDerivAt
          (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t) c0 c1 c2)
          (deriv P c0 c1 c2 hh (pathTangent P c0 c1 c2) g) 0)
    ∧ (∀ (u0 u2 : Ω → ℝ) (M : ℝ) (hs : IsModelScore P c0 c1 c2 u0 u2 M),
        (∃ g : ↥(pathTangent P c0 c1 c2),
          (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] fun ω => u0 ω + u2 ω) ∧
        HasDerivAt
          (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P (fun ω => u0 ω + u2 ω) t) c0 c1 c2)
          (∫ ω, (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).raw ω * (u0 ω + u2 ω) ∂P) 0)

/-- **STRICT TANGENT STATEMENT (needs T-B1 and T-B2).** The certificate's DECLARED tangent space
IS the tangent space of the path class: `tangent P c0 c1 c2 = pathTangent P c0 c1 c2`. With it, the
default certificate `autoeif_certificate` is itself, verbatim, an EIF statement relative to the
closed span of the scores of bounded affine paths inside the model. -/
def DeclaredTangentEqPathTangent_Statement : Prop :=
  ∀ {Ω : Type u} [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (c0 c1 c2 : Ω → ℝ)
    (hh : MemLp (hRepr P c0 c1 c2) 2 P) (hk0 : Integrable (fun ω => (c2 ω)) P)
    (hMeas : StronglyMeasurable (hRepr P c0 c1 c2))
    (hmono : Monotone (filtration c0 c1 c2))
    (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀)
    (htop : filtration c0 c1 c2 3 = m₀),
    tangent P c0 c1 c2 = pathTangent P c0 c1 c2

/-! ## System-side glue (proved here, no `sorry`): from the frozen statements to the joined one

Nothing in this section is the prover's job. It is frozen together with the statements. -/

/-- The four levels of the chain, unfolded. -/
theorem filtration_zero (c0 c1 c2 : Ω → ℝ) : filtration c0 c1 c2 0 = ⊥ := by
  simp [filtration]

theorem filtration_one (c0 c1 c2 : Ω → ℝ) :
    filtration c0 c1 c2 1 = MeasurableSpace.comap (fun ω => (c1 ω)) inferInstance := by
  simp [filtration]

theorem filtration_two (c0 c1 c2 : Ω → ℝ) :
    filtration c0 c1 c2 2
      = MeasurableSpace.comap (fun ω => ((c0 ω), (c1 ω))) inferInstance := by
  simp [filtration]

theorem filtration_three (c0 c1 c2 : Ω → ℝ) :
    filtration c0 c1 c2 3
      = MeasurableSpace.comap (fun ω => ((c0 ω), (c1 ω), (c2 ω))) inferInstance := by
  simp [filtration]

/-- A bounded block element, as a `CandidateIF`. -/
noncomputable def blockScoreCandidate (P : Measure Ω) [IsProbabilityMeasure P]
    {F : ℕ → MeasurableSpace Ω} (hle : ∀ j, F j ≤ m₀) {j : ℕ} {u : Ω → ℝ} {M : ℝ}
    (hu : AutoEIF.FactorizedTangent.MemBlock P F j u) (hb : ∀ ω, |u ω| ≤ M) :
    CandidateIF P where
  raw := u
  memLp2 := MemLp.of_bound hu.intg.aestronglyMeasurable M
    (Filter.Eventually.of_forall (fun ω => by rw [Real.norm_eq_abs]; exact hb ω))
  mean_zero :=
    AutoEIF.FactorizedTangent.integral_eq_zero_of_condExp_eq_zero (hle j) hu.centred

/-- The score `u0 + u2` of a bounded model score, as a `CandidateIF`. -/
noncomputable def scoreCandidate (P : Measure Ω) [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ)
    (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀) {u0 u2 : Ω → ℝ} {M : ℝ}
    (hs : IsModelScore P c0 c1 c2 u0 u2 M) : CandidateIF P :=
  AutoEIF.Projection.addC (blockScoreCandidate P hle hs.block0 hs.bound0)
    (blockScoreCandidate P hle hs.block2 hs.bound2)

theorem scoreCandidate_coe (P : Measure Ω) [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ)
    (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀) {u0 u2 : Ω → ℝ} {M : ℝ}
    (hs : IsModelScore P c0 c1 c2 u0 u2 M) :
    ((((scoreCandidate P c0 c1 c2 hle hs).toL2ZeroMean : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ)
      =ᵐ[P] fun ω => u0 ω + u2 ω :=
  (scoreCandidate P c0 c1 c2 hle hs).coeFn_toL2ZeroMean

theorem scoreCandidate_mem_boundedModelScores (P : Measure Ω) [IsProbabilityMeasure P]
    (c0 c1 c2 : Ω → ℝ) (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀) {u0 u2 : Ω → ℝ} {M : ℝ}
    (hs : IsModelScore P c0 c1 c2 u0 u2 M) :
    (scoreCandidate P c0 c1 c2 hle hs).toL2ZeroMean ∈ boundedModelScores P c0 c1 c2 :=
  ⟨u0, u2, M, hs, scoreCandidate_coe P c0 c1 c2 hle hs⟩

/-- Every bounded model score lies in the certificate's declared tangent space. -/
theorem boundedModelScores_subset_tangent (P : Measure Ω) [IsProbabilityMeasure P]
    (c0 c1 c2 : Ω → ℝ) (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀) :
    boundedModelScores P c0 c1 c2 ⊆ (tangent P c0 c1 c2 : Set ↥(L2ZeroMean P)) := by
  rintro g ⟨u0, u2, M, hs, hrep⟩
  have hg : g = (blockScoreCandidate P hle hs.block0 hs.bound0).toL2ZeroMean
      + (blockScoreCandidate P hle hs.block2 hs.bound2).toL2ZeroMean := by
    rw [← AutoEIF.Projection.addC_toL2]
    apply Subtype.ext
    apply Lp.ext
    exact hrep.trans (scoreCandidate_coe P c0 c1 c2 hle hs).symm
  show g ∈ tangent P c0 c1 c2
  rw [hg]
  unfold tangent
  refine Submodule.add_mem _ ?_ ?_
  · exact Submodule.subset_span
      ⟨0, by simp [retainedIndices], blockScoreCandidate P hle hs.block0 hs.bound0,
        hs.block0, rfl⟩
  · exact Submodule.subset_span
      ⟨2, by simp [retainedIndices], blockScoreCandidate P hle hs.block2 hs.bound2,
        hs.block2, rfl⟩

theorem span_boundedModelScores_le_tangent (P : Measure Ω) [IsProbabilityMeasure P]
    (c0 c1 c2 : Ω → ℝ) (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀) :
    Submodule.span ℝ (boundedModelScores P c0 c1 c2) ≤ tangent P c0 c1 c2 :=
  Submodule.span_le.2 (boundedModelScores_subset_tangent P c0 c1 c2 hle)

/-- `dψ g = ∫ hRepr · s dP` whenever `s` is a pointwise representative of `g`. -/
theorem deriv_apply_eq_integral (P : Measure Ω) [IsProbabilityMeasure P] (c0 c1 c2 : Ω → ℝ)
    (hh : MemLp (hRepr P c0 c1 c2) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) (g : ↥T)
    {s : Ω → ℝ} (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv P c0 c1 c2 hh T g = ∫ ω, hRepr P c0 c1 c2 ω * s ω ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral hh _ hrep

/-- Orthogonality passes to the closure (verbatim from `lean/proofs/MDP2Value.lean`,
`AutoEIF.MarkovTangent.mem_orth_closure`, already proved there). -/
theorem mem_orth_closure (P : Measure Ω) [IsProbabilityMeasure P]
    {K : Submodule ℝ ↥(L2ZeroMean P)} {x : ↥(L2ZeroMean P)} (hx : x ∈ Kᗮ) :
    x ∈ (K.topologicalClosure)ᗮ := by
  have hle : K ≤ (Submodule.span ℝ {x})ᗮ := fun u hu =>
    Submodule.mem_orthogonal_singleton_iff_inner_right.2 ((Submodule.mem_orthogonal' K x).1 hx u hu)
  have hcl : K.topologicalClosure ≤ (Submodule.span ℝ {x})ᗮ :=
    Submodule.topologicalClosure_minimal K hle (Submodule.isClosed_orthogonal _)
  exact (Submodule.mem_orthogonal' _ x).2 fun u hu =>
    Submodule.mem_orthogonal_singleton_iff_inner_right.1 (hcl hu)

/-- The default certificate, moved from the declared tangent space to the closed span of the
bounded model scores, given (T-B1) at this law. -/
theorem isEIF_pathTangent_of_tangent_le (P : Measure Ω) [IsProbabilityMeasure P]
    (c0 c1 c2 : Ω → ℝ)
    (hh : MemLp (hRepr P c0 c1 c2) 2 P) (hk0 : Integrable (fun ω => (c2 ω)) P)
    (hMeas : StronglyMeasurable (hRepr P c0 c1 c2))
    (hmono : Monotone (filtration c0 c1 c2))
    (hle : ∀ j, filtration c0 c1 c2 j ≤ m₀)
    (htop : filtration c0 c1 c2 3 = m₀)
    (hB1 : tangent P c0 c1 c2 ≤ pathTangent P c0 c1 c2) :
    Pathwise.IsEfficientInfluenceFunction P (pathTangent P c0 c1 c2)
      (deriv P c0 c1 c2 hh (pathTangent P c0 c1 c2))
      (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean := by
  have hcert :
      Pathwise.IsInfluenceFunction P (tangent P c0 c1 c2)
          (deriv P c0 c1 c2 hh (tangent P c0 c1 c2))
          (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean
        ∧ (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean
            ∈ tangent P c0 c1 c2 :=
    autoeif_certificate P c0 c1 c2 hh hk0 hMeas hmono hle htop
  obtain ⟨hIF, hmem⟩ := hcert
  have hIF' : ∀ g : ↥(tangent P c0 c1 c2),
      ⟪(candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean,
        (g : ↥(L2ZeroMean P))⟫_ℝ = deriv P c0 c1 c2 hh (tangent P c0 c1 c2) g := hIF
  have hres : (hCandidate P c0 c1 c2 hh hk0).toL2ZeroMean
      - (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean
        ∈ (tangent P c0 c1 c2)ᗮ := by
    rw [Submodule.mem_orthogonal']
    intro g hg
    have h1 := hIF' ⟨g, hg⟩
    rw [inner_sub_left]
    exact sub_eq_zero.2 h1.symm
  have hres' : (hCandidate P c0 c1 c2 hh hk0).toL2ZeroMean
      - (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean
        ∈ (pathTangent P c0 c1 c2)ᗮ := by
    unfold pathTangent
    exact mem_orth_closure P
      (Submodule.orthogonal_le (span_boundedModelScores_le_tangent P c0 c1 c2 hle) hres)
  have hRep : ∀ g : ↥(pathTangent P c0 c1 c2),
      ⟪(candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean,
        (g : ↥(L2ZeroMean P))⟫_ℝ = deriv P c0 c1 c2 hh (pathTangent P c0 c1 c2) g := by
    intro g
    have h0 := (Submodule.mem_orthogonal' _ _).1 hres' (g : ↥(L2ZeroMean P)) g.2
    rw [inner_sub_left] at h0
    exact (sub_eq_zero.1 h0).symm
  exact EIF.eif_of_representation_and_membership hRep (hB1 hmem)

/-- **The joined theorem, assembled from the default certificate and the frozen statements (T-A)
and (T-B1), with no further `sorry`.** -/
theorem joined_of_frozen
    (hTA : TargetDerivativeAlongModelPaths_Statement.{u})
    (hTB1 : TangentLePathTangent_Statement.{u}) : Joined_Statement.{u} := by
  unfold Joined_Statement
  intro Ω m₀ P instP c0 c1 c2 hh hk0 hMeas hmono hle htop π₀ instπ hP
  have hB1 : tangent P c0 c1 c2 ≤ pathTangent P c0 c1 c2 :=
    hTB1 P c0 c1 c2 hh hk0 hMeas hmono hle htop
  have hEIF := isEIF_pathTangent_of_tangent_le P c0 c1 c2 hh hk0 hMeas hmono hle htop hB1
  have hEIF' :
      Pathwise.IsInfluenceFunction P (pathTangent P c0 c1 c2)
          (deriv P c0 c1 c2 hh (pathTangent P c0 c1 c2))
          (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean
        ∧ (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean
            ∈ pathTangent P c0 c1 c2 := hEIF
  have hIF : ∀ g : ↥(pathTangent P c0 c1 c2),
      ⟪(candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean,
        (g : ↥(L2ZeroMean P))⟫_ℝ = deriv P c0 c1 c2 hh (pathTangent P c0 c1 c2) g := hEIF'.1
  refine ⟨hEIF, ?_, ?_, ?_⟩
  · apply le_antisymm
    · exact Submodule.topologicalClosure_minimal _ hB1
        (Submodule.isClosed_topologicalClosure _)
    · exact Submodule.topologicalClosure_mono
        (span_boundedModelScores_le_tangent P c0 c1 c2 hle)
  · intro g u0 u2 M hs hrep
    obtain ⟨h0, hpos, hpath, hderiv⟩ :=
      hTA P c0 c1 c2 hh hk0 hMeas hmono hle htop π₀ hP u0 u2 M hs
    refine ⟨h0, hpos, hpath, ?_⟩
    rw [deriv_apply_eq_integral P c0 c1 c2 hh (pathTangent P c0 c1 c2) g hrep]
    exact hderiv
  · intro u0 u2 M hs
    obtain ⟨_, _, _, hderiv⟩ :=
      hTA P c0 c1 c2 hh hk0 hMeas hmono hle htop π₀ hP u0 u2 M hs
    have hgT : (scoreCandidate P c0 c1 c2 hle hs).toL2ZeroMean ∈ pathTangent P c0 c1 c2 :=
      Submodule.le_topologicalClosure _
        (Submodule.subset_span (scoreCandidate_mem_boundedModelScores P c0 c1 c2 hle hs))
    refine ⟨⟨⟨(scoreCandidate P c0 c1 c2 hle hs).toL2ZeroMean, hgT⟩,
      scoreCandidate_coe P c0 c1 c2 hle hs⟩, ?_⟩
    have e1 : ⟪(candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).toL2ZeroMean,
          (scoreCandidate P c0 c1 c2 hle hs).toL2ZeroMean⟫_ℝ
        = ∫ ω, (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).raw ω * (u0 ω + u2 ω) ∂P :=
      AutoEIF.Projection.inner_candidate _ _
    have e2 := hIF ⟨(scoreCandidate P c0 c1 c2 hle hs).toL2ZeroMean, hgT⟩
    have e3 := deriv_apply_eq_integral P c0 c1 c2 hh (pathTangent P c0 c1 c2)
      ⟨(scoreCandidate P c0 c1 c2 hle hs).toL2ZeroMean, hgT⟩
      (scoreCandidate_coe P c0 c1 c2 hle hs)
    have hkey : ∫ ω, (candidate P c0 c1 c2 hh hk0 hMeas hmono hle htop).raw ω
          * (u0 ω + u2 ω) ∂P = ∫ ω, hRepr P c0 c1 c2 ω * (u0 ω + u2 ω) ∂P :=
      e1.symm.trans (e2.trans e3)
    rw [hkey]
    exact hderiv

/-- **The strict tangent identification, assembled from (T-B1) and (T-B2).** -/
theorem declaredTangent_eq_of_frozen
    (hTB1 : TangentLePathTangent_Statement.{u})
    (hTB2 : PathTangentLeTangent_Statement.{u}) :
    DeclaredTangentEqPathTangent_Statement.{u} := by
  unfold DeclaredTangentEqPathTangent_Statement
  intro Ω m₀ P instP c0 c1 c2 hh hk0 hMeas hmono hle htop
  exact le_antisymm (hTB1 P c0 c1 c2 hh hk0 hMeas hmono hle htop)
    (hTB2 P c0 c1 c2 hh hk0 hMeas hmono hle htop)

#print axioms joined_of_frozen
#print axioms declaredTangent_eq_of_frozen

end AutoEIF.Generated

/-! # PROVER REGION

RULES. Everything ABOVE the line `-- ===== BEGIN PROVER REGION …` and everything FROM the line
`-- ===== END PROVER REGION …` to the end of the file is FROZEN: it must be reproduced byte for
byte. Between the two lines you may write anything Lean accepts (auxiliary definitions and lemmas,
in any order), provided the region ends up defining the three theorems

    AutoEIF.LLM.target_derivative_along_model_paths
    AutoEIF.LLM.tangent_le_pathTangent
    AutoEIF.LLM.pathTangent_le_tangent

with EXACTLY the types shown in the stub (the frozen tail re-checks the types). All three must be
proved: a file that still contains `sorry` is not accepted. See PROVER_BRIEF.md. -/
-- ===== BEGIN PROVER REGION (frozen above this line; do not edit this line) =====
