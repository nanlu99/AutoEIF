# AutoEIF verification report

**Overall verdict: `FORMALLY_VERIFIED`**

> The generated certificate was accepted by the Lean kernel against StatLean; no `sorry`, no `sorryAx`. Kernel acceptance is not by itself a claim that the candidate is the EIF of the declared estimand, and — where the route bound no statement — not even a claim about *which* proposition was proved. What this certificate establishes is stated link by link under **Proof scope** below.

### Sampling and inference scope

Design: `NOT_DECLARED`; inference request: `NOT_REQUESTED`.
The verdict concerns the population target only; this report does not establish sampling-design validity, sequential efficiency or confidence intervals.

**What the certificate establishes:** AutoEIF symbolically compiled the functional derivative (a formal symbolic calculation, checked numerically). Lean/StatLean formally certified the emitted candidate as the efficient influence function relative to that compiled derivative and the tangent space the model declaration defines. In addition, Lean proved from the input target Ψ itself that the candidate φ is the efficient influence function of Ψ relative to the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), under the certificate's hypotheses (each is a hypothesis of the Lean theorem and is listed in words under Assumptions): the independently statement-bound headline ends in StatLean's NondominatedPathwiseDifferentiableAt on the bounded-score cone (van der Vaart 25.3, with the submodels of Example 25.16) and states that φ is the efficient influence function of that pathwise derivative. Not covered: other paths with the same score (e.g. exponential tilts), unbounded-score paths, general quadratic-mean-differentiable paths, and restricted models; nothing is claimed about an efficiency bound.

_See “Proof scope” below for the link-by-link breakdown, including what this certificate does not establish._

**Target-derivative proof (`--prove-target-derivative`, on by default in the CLI): obtained.** The headline theorem of this certificate proves in Lean, from the declared target Ψ itself, that φ is the efficient influence function of Ψ relative to the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), under the certificate's regularity hypotheses (listed in words under Assumptions and Proof scope). Scope: `functional_derivative_lean = PROVED_BOUNDED_SCORE_PATH_CLASS`, proof route `expression_target_derivative_full_tangent`. The claim is about that path class and no other (not other paths with the same score, not unbounded-score paths, not general QMD paths, not an efficiency bound); the proof scope (row `functional_derivative_lean`) states what it does not cover. `--require-end-to-end` accepts this scope for a nonparametric model.

## Input

- **Estimand**: Ψ(P) = E_Z[E_P[Y | X=1, Z]] − E_Z[E_P[Y | X=0, Z]]  (ATE)
- **Model**: nonparametric model on observation (Y, X, Z); T = L²₀(P) (full; locally nonparametric model)

### Assumptions

**Statistical assumption you are asserting** (`model`)

- Observations are i.i.d. draws from P.

**Identification assumption you are asserting (not checked)** (`identification`)

- No unmeasured confounding: Y(a) is independent of X given Z.
- Positivity: 0 < P(X = a | Z) for both a = 1 and a = 0.
- Consistency: the observed Y equals Y(X).
- Each selected leaf has explicit measurability, selected-outcome L1 integrability and a separate uniform conditional-overlap bound.

**Analytic side condition taken as a hypothesis** (`regularity`)

- The original scalar TargetProgram composes fixed-discrete-event selected means using constants, references, addition, subtraction and product only.
- Full nonparametric tangent and bounded measurable mean-zero affine probability paths only; no causal identification, no claim for an arbitrary fixed reference law, and no claim about every QMD path.

**Acknowledged but NOT checked** (`unverified`)

- The compiled derivative's L2 membership is a separate hypothesis. The compiled derivative and the candidate are each proved equal to the target's gradient almost everywhere.

### Dependency and measure contract

- **Varies with P**: True
- **Sources**: law:P
- **Contributing heads**: `f`→law
- **Unresolved obligations**: none recorded

## Identification adjudication (decided before any candidate)

- **Adjudication**: `REGULAR_CANDIDATE_PROCEEDS`; identification `ASSUMED_IN_PROSE`; search complete `False`
- no full-data model is declared: the target is derived as a functional of the observed-data law, and its identification with any other quantity rests on declarations that are not checked

### Open conditions (recorded, not discharged)

- [identification] identification assumed as declared in prose; not checked
- [nonzero_denominator] Integral(f(Y, 0, Z), (Y, -oo, oo)) != 0
- [nonzero_denominator] Integral(f(Y, 1, Z), (Y, -oo, oo)) != 0
- [nonzero_denominator] Integral(f(Y, 0, Z_star), (Y, -oo, oo)) != 0
- [nonzero_denominator] Integral(f(Y, 1, Z_star), (Y, -oo, oo)) != 0
- [positivity] pi0(Z_star) > 0
- [positivity] pi1(Z_star) > 0

## Derived candidate EIF

```
(Y_star*pi0(Z_star)*KroneckerDelta(1, X_star) - Y_star*pi1(Z_star)*KroneckerDelta(0, X_star) + psi_0*pi0(Z_star)*pi1(Z_star) - psi_1*pi0(Z_star)*pi1(Z_star) - m0(Z_star)*pi0(Z_star)*pi1(Z_star) + m0(Z_star)*pi1(Z_star)*KroneckerDelta(0, X_star) + m1(Z_star)*pi0(Z_star)*pi1(Z_star) - m1(Z_star)*pi0(Z_star)*KroneckerDelta(1, X_star))/(pi0(Z_star)*pi1(Z_star))
```

LaTeX:

```latex
\frac{Y_{star} \pi_{0}{\left(Z_{star} \right)} \delta_{1 X_{star}} - Y_{star} \pi_{1}{\left(Z_{star} \right)} \delta_{0 X_{star}} + \psi_{0} \pi_{0}{\left(Z_{star} \right)} \pi_{1}{\left(Z_{star} \right)} - \psi_{1} \pi_{0}{\left(Z_{star} \right)} \pi_{1}{\left(Z_{star} \right)} - m_{0}{\left(Z_{star} \right)} \pi_{0}{\left(Z_{star} \right)} \pi_{1}{\left(Z_{star} \right)} + m_{0}{\left(Z_{star} \right)} \pi_{1}{\left(Z_{star} \right)} \delta_{0 X_{star}} + m_{1}{\left(Z_{star} \right)} \pi_{0}{\left(Z_{star} \right)} \pi_{1}{\left(Z_{star} \right)} - m_{1}{\left(Z_{star} \right)} \pi_{0}{\left(Z_{star} \right)} \delta_{1 X_{star}}}{\pi_{0}{\left(Z_{star} \right)} \pi_{1}{\left(Z_{star} \right)}}
```

### Canonical representation and provenance

```
(* (+ (* (const -1/1) (indicator (obs X) 0/1) (nuisance pi1 (obs Z)) (obs Y)) (* (const -1/1) (indicator (obs X) 1/1) (nuisance m1 (obs Z)) (nuisance pi0 (obs Z))) (* (const -1/1) (nuisance m0 (obs Z)) (nuisance pi0 (obs Z)) (nuisance pi1 (obs Z))) (* (const -1/1) (nuisance pi0 (obs Z)) (nuisance pi1 (obs Z)) (param psi_1)) (* (indicator (obs X) 0/1) (nuisance m0 (obs Z)) (nuisance pi1 (obs Z))) (* (indicator (obs X) 1/1) (nuisance pi0 (obs Z)) (obs Y)) (* (nuisance m1 (obs Z)) (nuisance pi0 (obs Z)) (nuisance pi1 (obs Z))) (* (nuisance pi0 (obs Z)) (nuisance pi1 (obs Z)) (param psi_0))) (^ (nuisance pi0 (obs Z)) -1) (^ (nuisance pi1 (obs Z)) -1))
```

- **Candidate SHA-256**: `7b47344399f00a9e19bb654029f7ef26e50f851037df15f0899699fc5bcf8073`

The expression shown above, the one stress-tested numerically, and the one inside the Lean theorem are all rendered from this single canonical node in one run, and the hash names it.

**The hash is provenance; the binding is what ties the term.** The hash is emitted into the certificate as a comment, so Lean never reads it — on its own it says only that this file was emitted for this candidate. For this route the audit went further: outside the artifact, in an environment rebuilt from the pinned imports, it elaborated `(candidate …).raw = <the term shown above>` and proved it by `rfl`. A code-generation fault that emitted a different definition while keeping the comment would fail that elaboration.

**The derivative is bound too.** The same audit elaborated a second equation, outside the artifact and by `rfl`, pinning the derivative this theorem is stated relative to — so `deriv` is the one AutoEIF compiled and not merely whatever the certificate defines under that name. The report records it separately as `derivative_bound`, and the certification rule requires both: a candidate binding alone does not buy the words *relative to the compiled derivative*.

- **Structural candidate binding elaborated outside the artifact**: **YES**

## Compiled tangent structure

- **Tangent space**: T = L²₀(P) (full; locally nonparametric model)
- Is all of L²₀(P)?: yes
- Established: `TANGENT_STRUCTURAL`
- Lean entry point: `candidate_isEIF_of_full_tangent`
- Projection laws (idempotent, self-adjoint, mean-zero range, orthogonal blocks): `OK`
- Candidate membership φ ∈ T: `NOT_APPLICABLE`

_Restricting the model ENLARGES the set of influence functions and lowers the efficiency bound, so only the influence function lying inside T is the efficient one. These are exact computations on finitely supported laws, not proofs: they are evidence that the model compiler is correct, not a theorem about the model._

## Numerical verification 1 — discrete, exact (independent falsification attempt)

- **Status**: `PASS`
- Paths: point_mass, model_scores
- Laws: uniform, skewed, near-degenerate
- Step sizes: 1/1000, 1/2000, 1/4000, 1/8000
- Directions checked: 93
- Exact rational arithmetic: True
- max |E_P[phi]|: 0.000e+00
- max |dPsi/dt − phi|: 5.979e-03
- max relative error: 8.634e-05
- Finite-difference convergence: ok

_This layer can only refute, never prove. It is written against the typed spec and shares no code with the symbolic derivation._

## Numerical verification 2 — continuous, floating-point

- **Status**: `UNSUPPORTED`
- Reason: no continuous Ψ evaluator for estimand kind 'ate'; the continuous layer covers these estimand kinds: cdf, constant, covariance, estimating_equation, expected_conditional_variance, iterated_mean, mean, moment, polynomial_moment, ratio_of_means, variance

_On a model dominated by Lebesgue measure the point-mass path used above leaves the model, so this layer perturbs along model-valid density paths instead — `dP_t/dP = 1 + t·s` and `dP_t/dP = e^{t·s}/E[e^{t·s}]` — and tests the inner-product form `dΨ/dt|₀ = ∫ φ·s dP`. It is floating-point, so it reports diagnostics rather than exact zeros, and it refuses to say PASS when the quadrature itself cannot be shown to have converged._

## Formal verification (Lean / StatLean)

- **Status**: `VERIFIED`
- Proof route: `expression_target_derivative_full_tangent`
- Theorem: `AutoEIF.Generated.autoeif_certificate`
- StatLean revision recorded for this run: `0e16c01ad98bfc76110491598c334ce8aec273ee`
- Lean toolchain: `leanprover/lean4:v4.29.1` — the runner compares `lean --version` against this and refuses to certify on a mismatch
- Generated artifact: `out/lean/AutoEIFCertificate_7b47344399f0.lean`
- Certificate SHA-256: `348aa24c9b6357034c8477ce5150a127a6deb4a65cfac9fb75ee88c0ad658ece`
- Elaboration containment: **yes** (bwrap user-namespace sandbox (allow-listed read-only paths, single writable workdir, private /tmp, no network, private PID namespace))
- Headline theorem bound to a declared statement (re-elaborated OUTSIDE the artifact, in an environment rebuilt from the pinned imports; the artifact's own copy of the witness is `AutoEIF.Generated.autoeif_certificate_binds_declared_statement`): **yes**
- Declared statement: `∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X Y Z : Ω → ℝ)
    (hR_0 : Measurable X) (hZ_0 : Measurable Z)
    (hIg_0 : Integrable (fun ω => (if (X ω) = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) * Y ω) P)
    (ε_0 : ℝ) (hε_0 : 0 < ε_0) (hD_0 : ∀ᵐ ω ∂P, ε_0 ≤ (((P)[fun ω' => (if (X ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω))
    (hR_1 : Measurable X) (hZ_1 : Measurable Z)
    (hIg_1 : Integrable (fun ω => (if (X ω) = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) * Y ω) P)
    (ε_1 : ℝ) (hε_1 : 0 < ε_1) (hD_1 : ∀ᵐ ω ∂P, ε_1 ≤ (((P)[fun ω' => (if (X ω') = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω))
    (hh : MemLp (hRepr P X Y Z) 2 P),
  Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
    (deriv P X Y Z hR_0 hZ_0 hIg_0 ε_0 hε_0 hD_0 hR_1 hZ_1 hIg_1 ε_1 hε_1 hD_1 hh (⊤ : Submodule ℝ ↥(L2ZeroMean P))) (candidate P X Y Z hR_0 hZ_0 hIg_0 ε_0 hε_0 hD_0 hR_1 hZ_1 hIg_1 ε_1 hε_1 hD_1 hh).toL2ZeroMean ∧
  (∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
    (hmeas : Measurable s) (hintegrable : Integrable s P)
    (hzero : ∫ ω, s ω ∂P = 0),
    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
    (∀ t : ℝ, |t| < 1 / cM →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
    HasDerivAt (fun t => ((∫ ω, ((((AutoEIF.PsiDeriv.affinePath P s t)[fun ω' => ((if (X ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) * (Y ω')) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω) / (((AutoEIF.PsiDeriv.affinePath P s t)[fun ω' => (if (X ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω)) ∂(AutoEIF.PsiDeriv.affinePath P s t)) - (∫ ω, ((((AutoEIF.PsiDeriv.affinePath P s t)[fun ω' => ((if (X ω') = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) * (Y ω')) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω) / (((AutoEIF.PsiDeriv.affinePath P s t)[fun ω' => (if (X ω') = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω)) ∂(AutoEIF.PsiDeriv.affinePath P s t)))) (deriv P X Y Z hR_0 hZ_0 hIg_0 ε_0 hε_0 hD_0 hR_1 hZ_1 hIg_1 ε_1 hε_1 hD_1 hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0) ∧
  (Nonempty (AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q : Measure Ω => ((∫ ω, ((((Q)[fun ω' => ((if (X ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) * (Y ω')) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω) / (((Q)[fun ω' => (if (X ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω)) ∂(Q)) - (∫ ω, ((((Q)[fun ω' => ((if (X ω') = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) * (Y ω')) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω) / (((Q)[fun ω' => (if (X ω') = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω)) ∂(Q))))) ∧
    AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P) = ⊤ ∧
    ∀ (hpd : AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q : Measure Ω => ((∫ ω, ((((Q)[fun ω' => ((if (X ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) * (Y ω')) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω) / (((Q)[fun ω' => (if (X ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω)) ∂(Q)) - (∫ ω, ((((Q)[fun ω' => ((if (X ω') = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) * (Y ω')) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω) / (((Q)[fun ω' => (if (X ω') = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) | (MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))]) ω)) ∂(Q))))),
      Pathwise.IsEfficientInfluenceFunction P (AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))
        hpd.derivative (candidate P X Y Z hR_0 hZ_0 hIg_0 ε_0 hε_0 hD_0 hR_1 hZ_1 hIg_1 ε_1 hε_1 hD_1 hh).toL2ZeroMean ∧
      ∀ (v : ↥(AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))),
        hpd.derivative v = (deriv P X Y Z hR_0 hZ_0 hIg_0 ε_0 hε_0 hD_0 hR_1 hZ_1 hIg_1 ε_1 hε_1 hD_1 hh (⊤ : Submodule ℝ ↥(L2ZeroMean P))) ⟨(v : ↥(L2ZeroMean P)), Submodule.mem_top⟩)`
- Axioms the kernel attributes to `AutoEIF.Generated.autoeif_certificate`: `propext, Classical.choice, Quot.sound`
- Contains `sorryAx`: **no**
  - Scope of that collection: the kernel reports axioms for every declaration the module introduces and the allow-list is applied to all of them; every declaration is also replayed through `addDeclCore` with `doCheck := true`. The headline and the typed witness are the two whose reports are *required* — an audit missing either is a rejection — and a failure to compute an axiom set for any other declaration is an error and a non-zero exit, never a silent omission. The certificate's own `#print axioms` lines are held to the same allow-list, but they are the artifact's own output, usable only because a disagreement with the kernel on the headline is itself a rejection.

The Lean file is generated from the canonical candidate and can be re-checked independently with `lean` and a StatLean checkout at the revision recorded above.

What "recorded" means here, precisely. AutoEIF asks the compiler its version and refuses to certify when it disagrees with the toolchain above, so that line is a checked fact. The StatLean and Mathlib revisions are not: nothing in this run authenticates the `.olean` bytes on the search path. The auditor admits a certificate's imports by module-name prefix (`StatLean`, `Mathlib`, `Init`), which constrains *which modules* may be loaded, not *which bytes* answered to those names. Read the revisions as provenance — what this run was configured against — and not as a property this run authenticated about the library that was loaded. `verify_bundle.sh` (shipped in every bundle) narrows the gap on another machine: it compares a StatLean *source* checkout against the recorded revision when `AUTOEIF_STATLEAN_SRC` points at one, and prints that the revision was not audited when it does not. It does not compare the Mathlib revision at all.

## Proof scope — what this certificate does and does not establish

> AutoEIF symbolically compiled the functional derivative (a formal symbolic calculation, checked numerically). Lean/StatLean formally certified the emitted candidate as the efficient influence function relative to that compiled derivative and the tangent space the model declaration defines. In addition, Lean proved from the input target Ψ itself that the candidate φ is the efficient influence function of Ψ relative to the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), under the certificate's hypotheses (each is a hypothesis of the Lean theorem and is listed in words under Assumptions): the independently statement-bound headline ends in StatLean's NondominatedPathwiseDifferentiableAt on the bounded-score cone (van der Vaart 25.3, with the submodels of Example 25.16) and states that φ is the efficient influence function of that pathwise derivative. Not covered: other paths with the same score (e.g. exponential tilts), unbounded-score paths, general quadratic-mean-differentiable paths, and restricted models; nothing is claimed about an efficiency bound.

- **Proof-scope contract version**: `3`
- **Certified EIF relative to the compiled derivative**: **yes**
- **Lean evidence for Ψ → DΨ** (`functional_derivative_lean`; the target-derivative proof is requested by default in the CLI and not required for the verdict): `PROVED_BOUNDED_SCORE_PATH_CLASS`. A target-derivative certificate was obtained on this run.

| Dimension | State | What that means |
| --- | --- | --- |
| `symbolic_derivative` | `TRUSTED_COMPILER` | Ψ → DΨ is compiled by AutoEIF's symbolic layer by a formal calculation. This certificate starts from the compiled derivative and does not prove that step in Lean; the target-derivative certificate proves it where it is obtained (functional_derivative_lean row; docs/trust-model.md). It is checked by AutoEIF's regression and mutation test suites, the canonical IR, hash provenance, and the independent numerical check recorded on the next line. |
| `symbolic_derivative_numeric_check` | `PASS` | An independent falsifier — written against the typed spec, sharing no code with the derivation — failed to refute the compiled derivative or the candidate along model-valid paths. Evidence, never a proof. |
| `candidate_representation` | `PROVED` | Lean proved that the candidate represents the compiled derivative on T: DΨ_P(s) = ⟪φ,s⟫ for every s ∈ T. |
| `tangent_connection` | `STRUCTURAL` | T follows from the model declaration by a definitional argument — a locally nonparametric model HAS T = L²₀(P). The compiler concludes it; no theorem is needed and none is claimed. |
| `candidate_membership` | `PROVED` | Lean proved φ ∈ T — or, for a projection route, the theorem that characterises the projection onto T. |
| `axiom_audit` | `PASS` | Every audited declaration in the artifact depends only on propext, Classical.choice and Quot.sound. |
| `functional_derivative_lean` | `PROVED_BOUNDED_SCORE_PATH_CLASS` | TARGET-DERIVATIVE CERTIFICATE OBTAINED, RELATIVE TO THE BOUNDED-SCORE AFFINE PATHS. The externally checked headline binds the actual target Ψ, the compiled derivative and the candidate φ, and proves in Lean, from Ψ itself, that φ is the efficient influence function of Ψ relative to the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), under the certificate's hypotheses: Ψ is pathwise differentiable at P relative to that class (StatLean's NondominatedPathwiseDifferentiableAt on the bounded-score cone; van der Vaart 25.3 with the submodels of Example 25.16), and φ is the efficient influence function of that pathwise derivative. NOT covered: other paths with the same score (e.g. exponential tilts), unbounded-score paths, general quadratic-mean-differentiable paths (differentiability along all of them is false in general, e.g. for the mean of an unbounded outcome), and restricted models. Nothing is claimed about an efficiency bound. This is not PROVED_DECLARED_MODEL. |
| `lean_typechecked` | `True` | A typed witness ties the headline theorem to the statement the route declared. The one that counts is elaborated OUTSIDE the artifact: the audit replays every declaration through the kernel and then states `__autoeif_expected_check : <declared type> := @<thm>` in that replayed environment, so the file cannot supply its own verdict. The artifact carries a witness too, but it is generated by the same code as the theorem and is evidence of provenance, not of type. This row is what makes the Lean rows above claims about THIS candidate rather than about some proposition the file happens to contain. |

### Not proved by this certificate

- Tangent space: concluded from the model declaration (a locally nonparametric model has T = L²₀(P)); no Lean theorem connects T to the model.
- Ψ → DΨ is proved in Lean only relative to the bounded-score affine paths dP_t = (1 + t g) dP. Not proved: differentiability along other paths with the same score (e.g. exponential tilts), along unbounded-score or general quadratic-mean-differentiable paths, in restricted models, or along every path the declared model admits (that would be PROVED_DECLARED_MODEL); nothing is claimed about an efficiency bound.

_A gap in the FORMAL argument is not a gap in the numerical evidence: an item listed here may still be supported by the numerical layers above, which can refute but never prove. And a target-derivative certificate that was not obtained is not a gap in the core certificate — see `docs/trust-model.md`._

### Route notes

- The headline ends in StatLean's own vocabulary: the declared target is pathwise differentiable at P relative to the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), and the candidate is the efficient influence function of that pathwise derivative. Not covered: other paths with the same score, unbounded-score paths, general QMD paths, restricted models.
- Hypotheses of that theorem, stronger than plain positivity: for each selected arm, UNIFORM overlap E_P[1{arm} | Z] >= eps > 0 almost surely for some eps (not merely > 0); measurable indicator and conditioning coordinates; the selected outcome 1{arm}*Y is P-integrable; the retained derivative is in L2(P). The target is the observed-data functional; identification is not part of the theorem.
- The proof connects the declared target (a conditional mean of the selected arm) to the compiled derivative and the candidate shown in this report, each rendered separately, by L1 calculus for conditional ratios and an explicit L2-membership proof. Like every certificate, it is accepted only if its headline type, its four binding equations (target, derivative map, compiled derivative and candidate), its prelude references and its axiom audit check.
- The certificate's derivative (hRepr) is rendered directly from the derivative AutoEIF compiled; no symbolic comparison is involved (binding: LEAN_RENDERED). Side conditions: none.

_Notes are explanatory only. Nothing reads them to decide anything, so no wording here can upgrade a claim._

_The dimensions are independent and are not combined into a single score. Two of them are not links in the argument at all: `symbolic_derivative` states how DΨ was produced (Ψ → DΨ is compiled, not proved in the core certificate; `functional_derivative_lean` records an end-to-end proof where one was obtained — `docs/trust-model.md`), and `lean_typechecked` is the precondition for every Lean row, since without a kernel-checked typed witness the artifact merely compiled and nothing says which proposition it proved._

## Warnings

- continuous numerical verification not attempted: no continuous Ψ evaluator for estimand kind 'ate'; the continuous layer covers these estimand kinds: cdf, constant, covariance, estimating_equation, expected_conditional_variance, iterated_mean, mean, moment, polynomial_moment, ratio_of_means, variance

## Options with LLM assistance (off by default)

Nothing in this report used a language model, and none was contacted: the result above is the deterministic one. Each option below is opt-in, applies to this result, and is run by you with a provider file (`provider.json`; see `docs/llm-assistance.md`). A model never decides acceptance; Lean does. A `lean-assist` result is an LLM-assisted result: its statement is model-written and confirmed by you (with `--confirm-statement`) or, with `--yes`, by nobody.

1. **A shorter form of the candidate** (docs/llm-assistance.md, slot 4: Simplify): the result is certified; a model can propose a shorter equal form of the candidate.
   - Command: `autoeif derive-report --spec experiments/module_replacement/data/ref_specs/A12_ate.json --assist --assist-provider-config provider.json --simplify --out-dir out-simplify`
   - A model can: propose a shorter candidate for the same problem; it is another candidate, checked by every ordinary check and by Lean.
   - A model cannot: change this result, its certificate or its exit code: a shorter form is shown second, and only if Lean certifies it.
