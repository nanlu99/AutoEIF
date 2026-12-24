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

- **Estimand**: ρ(P) = E_P[R · pi_e(A0, S0) · f_S0(S0) / f_S0,A0(S0, A0)] = E_{π^e}[R], π^e = pi_e FIXED and known, the behaviour policy π^b(A0 | S0) = f_S0,A0/f_S0 a functional of P, the initial-state law part of P; S0 with lebesgue reference measure, A0 discrete  (one-stage policy value; Kallus & Uehara 2020, Theorem 3 at T = 0)
- **Model**: nonparametric model on observation (S0, A0, R); T = L²₀(P) (full; locally nonparametric model)

### Assumptions

**Enforced by the pipeline** (`structural`)

- P is a probability measure; the model is locally nonparametric, so T = L²₀(P).

**Identification assumption you are asserting (not checked)** (`identification`)

- Kallus and Uehara's Assumption 1 (sequential overlap): "The density ratios η_t, μ_t satisfy 0 ≤ η_t ≤ C, 0 ≤ μ_t ≤ C′ for all t = 0, . . . , T." At one stage μ_0 = η_0 = π^e(A0 | S0)/π^b(A0 | S0), so it is 0 ≤ η_0 ≤ C (in particular π^b > 0 wherever π^e > 0).

**Analytic side condition taken as a hypothesis** (`regularity`)

- Kallus and Uehara's Assumption 2 (JMLR p. 5): "The reward r_t satisfies 0 ≤ r_t ≤ R_max for all t = 0, . . . , T." Here 0 ≤ R ≤ R_max.
- The evaluation policy pi_e is fixed and known (JMLR p. 4: "a given (known) target evaluation policy"; it does not move with P); the initial-state law and the behaviour policy are unknown, part of P.
- The law hypotheses are the one-stage route's PolicyValueLaw, which is Kallus and Uehara's Assumption 1 (bounded density ratio) and Assumption 2 (bounded rewards).
- The SOURCE half additionally assumes what PolicyValueLaw does NOT give: that the law's history σ-algebras ARE the coordinate comaps (hSsig, hSAsig). PolicyValueLaw carries them abstractly and does not require it, so they are hypotheses of this certificate, stated in its type, and are not derived.
- The final clause is relative to the class of bounded-score affine paths dP_t = (1 + t g) dP (StatLean's selected-path differentiability on the bounded-score cone), not to every QMD path.

**Acknowledged but NOT checked** (`unverified`)

- The source derivative is proved on bounded measurable mean-zero affine tilts dP_t = (1 + t·s)dP for |t| < 1/cM, not on every QMD path.
- The source half further assumes the reference-measure domination and the non-vanishing of the after-action reference density, both explicit in the declared type. The σ-finiteness of the tilted pushforwards and the non-vanishing of the tilted coordinate density are NOT assumed: they are proved in the certificate for every bounded measurable mean-zero score.

### Dependency and measure contract

- **Varies with P**: True
- **Sources**: fixed:pi_e, law:P
- **Contributing heads**: `f`→law, `pi_e`→fixed
- **Density bindings**: 2 recorded
    - `f_S0`: the marginal density of S0 (continuous), the density f with A0 and R integrated out; it varies with P
    - `f_S0_A0`: the marginal density of (S0, A0) (continuous and discrete), the density f with R integrated out; it varies with P
- **Unresolved obligations**: none recorded

## Identification adjudication (decided before any candidate)

- **Adjudication**: `REGULAR_CANDIDATE_PROCEEDS`; identification `ASSUMED_IN_PROSE`; search complete `False`
- no full-data model is declared: the target is derived as a functional of the observed-data law, and its identification with any other quantity rests on declarations that are not checked

### Open conditions (recorded, not discharged)

- [identification] identification assumed as declared in prose; not checked
- [nonzero_denominator] Integral(f(S0, A0, Rprime), (Rprime, -oo, oo)) != 0
- [nonzero_denominator] Integral(f(S0_star, A0_star, Rprime), (Rprime, -oo, oo)) != 0
- [nonzero_denominator] Integral(f(S0_star, A0, Rprime), (Rprime, -oo, oo)) != 0
- [positivity] f_S0_A0(S0_star, A0_star) > 0
- [positivity] f_S0_A0(S0, A0) > 0
- [positivity] f_S0_A0(S0_star, A0) > 0

## Derived candidate EIF

```
(R_star*f_S0(S0_star)*pi_e(A0_star, S0_star) - Expectation(Expectation(R*pi_e(A0, S0)/f_S0_A0(S0, A0), S0)*f_S0(S0))*f_S0_A0(S0_star, A0_star) + f_S0(S0_star)*f_S0_A0(S0_star, A0_star)*Expectation(R*pi_e(A0, S0_star)/f_S0_A0(S0_star, A0), Eq(S0, S0_star)) - f_S0(S0_star)*pi_e(A0_star, S0_star)*Expectation(R, Eq(S0, S0_star), Eq(A0, A0_star)))/f_S0_A0(S0_star, A0_star)
```

LaTeX:

```latex
\frac{R_{star} f_{S0}{\left(S_{0 star} \right)} \pi_{e}{\left(A_{0 star},S_{0 star} \right)} - \mathbb{E}\!\left[\mathbb{E}\!\left[\frac{R \pi_{e}{\left(A_{0},S_{0} \right)}}{f_{S0 A0}{\left(S_{0},A_{0} \right)}} \;\middle|\; S_{0}\right] f_{S0}{\left(S_{0} \right)}\right] f_{S0 A0}{\left(S_{0 star},A_{0 star} \right)} + f_{S0}{\left(S_{0 star} \right)} f_{S0 A0}{\left(S_{0 star},A_{0 star} \right)} \mathbb{E}\!\left[\frac{R \pi_{e}{\left(A_{0},S_{0 star} \right)}}{f_{S0 A0}{\left(S_{0 star},A_{0} \right)}} \;\middle|\; S_{0} = S_{0 star}\right] - f_{S0}{\left(S_{0 star} \right)} \pi_{e}{\left(A_{0 star},S_{0 star} \right)} \mathbb{E}\!\left[R \;\middle|\; S_{0} = S_{0 star},\,A_{0} = A_{0 star}\right]}{f_{S0 A0}{\left(S_{0 star},A_{0 star} \right)}}
```

### Canonical representation and provenance

```
(* (+ (* (E (* (E| (S0) (* (^ (nuisance f_S0_A0 (obs S0) (obs A0)) -1) (nuisance pi_e (obs A0) (obs S0)) (obs R))) (density S0 (obs S0)))) (const -1/1) (nuisance f_S0_A0 (obs S0) (obs A0))) (* (E| (A0 S0) (obs R)) (const -1/1) (density S0 (obs S0)) (nuisance pi_e (obs A0) (obs S0))) (* (E| (S0) (* (^ (nuisance f_S0_A0 (obs S0) (obs A0)) -1) (nuisance pi_e (obs A0) (obs S0)) (obs R))) (density S0 (obs S0)) (nuisance f_S0_A0 (obs S0) (obs A0))) (* (density S0 (obs S0)) (nuisance pi_e (obs A0) (obs S0)) (obs R))) (^ (nuisance f_S0_A0 (obs S0) (obs A0)) -1))
```

- **Candidate SHA-256**: `1e8dbf089fb242262e324057ad12ddf5acabd31dd2814900b06fab732cc07f06`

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
- Laws: policy_law0, policy_law1, policy_law2, policy_law3
- Step sizes: exact: forward-mode dual numbers
- Directions checked: 2976
- Exact rational arithmetic: True
- max |E_P[phi]|: 0.000e+00
- max |dPsi/dt − phi|: 0.000e+00
- max relative error: 0.000e+00
- Finite-difference convergence: ok
- Warnings:
  - tested 48 (law, evaluation policy) pairs, exactly: laws ['policy_law0', 'policy_law1', 'policy_law2', 'policy_law3'] (strictly positive, 3 states × 3 actions × 3 rewards, seed 20261006); the stated family: stochastic_state_dependent, deterministic, state_independent, fixed_at_behaviour_policy, random0..random4 (seed 20261007) and near_boundary at ε ∈ ['1/10', '1/100', '0'] (weight 1 − ε where π^b is smallest); tested pairs ['policy_law0/stochastic_state_dependent', 'policy_law0/deterministic', 'policy_law0/state_independent', 'policy_law0/fixed_at_behaviour_policy', 'policy_law0/random0', 'policy_law0/random1', 'policy_law0/random2', 'policy_law0/random3', 'policy_law0/random4', 'policy_law0/near_boundary_eps_1/10', 'policy_law0/near_boundary_eps_1/100', 'policy_law0/near_boundary_eps_0', 'policy_law1/stochastic_state_dependent', 'policy_law1/deterministic', 'policy_law1/state_independent', 'policy_law1/fixed_at_behaviour_policy', 'policy_law1/random0', 'policy_law1/random1', 'policy_law1/random2', 'policy_law1/random3', 'policy_law1/random4', 'policy_law1/near_boundary_eps_1/10', 'policy_law1/near_boundary_eps_1/100', 'policy_law1/near_boundary_eps_0', 'policy_law2/stochastic_state_dependent', 'policy_law2/deterministic', 'policy_law2/state_independent', 'policy_law2/fixed_at_behaviour_policy', 'policy_law2/random0', 'policy_law2/random1', 'policy_law2/random2', 'policy_law2/random3', 'policy_law2/random4', 'policy_law2/near_boundary_eps_1/10', 'policy_law2/near_boundary_eps_1/100', 'policy_law2/near_boundary_eps_0', 'policy_law3/stochastic_state_dependent', 'policy_law3/deterministic', 'policy_law3/state_independent', 'policy_law3/fixed_at_behaviour_policy', 'policy_law3/random0', 'policy_law3/random1', 'policy_law3/random2', 'policy_law3/random3', 'policy_law3/random4', 'policy_law3/near_boundary_eps_1/10', 'policy_law3/near_boundary_eps_1/100', 'policy_law3/near_boundary_eps_0']; state reference measures ['counting', 'rescaled']
  - largest density ratio η_0 = π^e/π^b reached per policy: deterministic 41/6, fixed_at_behaviour_policy 1, near_boundary_eps_0 41/6, near_boundary_eps_1/10 123/20, near_boundary_eps_1/100 1353/200, random0 41/9, random1 6, random2 64/15, random3 4, random4 7/2, state_independent 16/5, stochastic_state_dependent 32/11

_This layer can only refute, never prove. It is written against the typed spec and shares no code with the symbolic derivation._

## Numerical verification 2 — continuous, floating-point

_not run_

## Formal verification (Lean / StatLean)

- **Status**: `VERIFIED`
- Proof route: `expression_target_derivative_full_tangent`
- Theorem: `AutoEIF.Generated.autoeif_source_certificate`
- StatLean revision recorded for this run: `0e16c01ad98bfc76110491598c334ce8aec273ee`
- Lean toolchain: `leanprover/lean4:v4.29.1` — the runner compares `lean --version` against this and refuses to certify on a mismatch
- Generated artifact: `out/lean/AutoEIFCertificate_1e8dbf089fb2.lean`
- Certificate SHA-256: `85ecd3c80d39f8eefcac9ba8e5ca5eba7bc371e9e03c7405c8738ad503781fa8`
- Elaboration containment: **yes** (bwrap user-namespace sandbox (allow-listed read-only paths, single writable workdir, private /tmp, no network, private PID namespace))
- Headline theorem bound to a declared statement (re-elaborated OUTSIDE the artifact, in an environment rebuilt from the pinned imports; the artifact's own copy of the witness is `AutoEIF.Generated.autoeif_source_certificate_binds_declared_statement`): **yes**
- Declared statement: `∀ {Ω : Type*} (sSA sS : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] {σ : Type*} [MeasurableSpace σ] (ν : Measure σ) {α : Type*} [MeasurableSpace α] (μA : Measure α) (obs_S0 : Ω → σ) (obs_A0 : Ω → α) (obs_R : Ω → ℝ) (fSA : σ → α → ℝ) (fS : σ → ℝ) (obs_pi_e : α → σ → ℝ) (q : σ → α → ℝ) (g : σ → ℝ)
    (h : AutoEIF.PolicyValue.PolicyValueLaw sSA sS P ν μA obs_S0 obs_A0 obs_R fSA fS obs_pi_e q g)
    (hS : Measurable[m₀] obs_S0)
    (hSA : Measurable[m₀] (fun w => (obs_S0 w, obs_A0 w)))
    [SigmaFinite ν] [SigmaFinite μA]
    [SigmaFinite (P.map obs_S0)] [SigmaFinite (P.trim (AutoEIF.CoordinateDensityBridge.comap_le hS))]
    [SigmaFinite (P.map (fun w => (obs_S0 w, obs_A0 w)))] [SigmaFinite (P.trim (AutoEIF.CoordinateDensityBridge.comap_le hSA))]
    (hSsig : sS = MeasurableSpace.comap obs_S0 inferInstance)
    (hSAsig : sSA = MeasurableSpace.comap (fun w => (obs_S0 w, obs_A0 w)) inferInstance)
    (Hsrc : Ω → ℝ) (hsrcEnv : Integrable Hsrc P)
    (hsrcBound : ∀ᵐ w ∂P,
      |obs_R w * AutoEIF.PolicyValue.weight obs_pi_e fS fSA obs_S0 obs_A0 w| ≤ Hsrc w)
    (hint : ∀ u, Integrable (fun b => fSA u b) μA)
    (hPrefB : P.map obs_S0 ≪ ν)
    (hPrefA : P.map (fun w => (obs_S0 w, obs_A0 w)) ≪ ν.prod μA)
    (hposA : ∀ᵐ w ∂P, AutoEIF.TrajectoryReferenceDensityBridge.referenceDensity (fun w => (obs_S0 w, obs_A0 w)) (ν.prod μA) P w ≠ 0),
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P obs_S0 obs_A0 obs_R fSA fS obs_pi_e q g (hRepr_memLp sSA sS P ν μA obs_S0 obs_A0 obs_R fSA fS obs_pi_e q g h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate sSA sS P ν μA obs_S0 obs_A0 obs_R fSA fS obs_pi_e q g h).toL2ZeroMean ∧
    (fun ω => ((((∫ ω', ((g (obs_S0 ω')) * (fS (obs_S0 ω'))) ∂P) * (-1 : ℝ) * (fSA (obs_S0 ω) (obs_A0 ω))) + ((q (obs_S0 ω) (obs_A0 ω)) * (-1 : ℝ) * (fS (obs_S0 ω)) * (obs_pi_e (obs_A0 ω) (obs_S0 ω))) + ((g (obs_S0 ω)) * (fS (obs_S0 ω)) * (fSA (obs_S0 ω) (obs_A0 ω))) + ((fS (obs_S0 ω)) * (obs_pi_e (obs_A0 ω) (obs_S0 ω)) * (obs_R ω))) * ((fSA (obs_S0 ω) (obs_A0 ω)))⁻¹))
      =ᵐ[P] AutoEIF.PolicyValue.candidateRaw obs_pi_e fS fSA q g obs_S0 obs_A0 obs_R (AutoEIF.PolicyValue.target P obs_pi_e fS fSA obs_S0 obs_A0 obs_R) ∧
    (∀ (gTan : ↑↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
      (hrep : (((gTan : ↑↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
      (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ w, |s w| ≤ cM)
      (hmeas : Measurable s) (hintegrable : Integrable s P)
      (hzero : ∫ w, s w ∂P = 0),
      AutoEIF.CondExpPath.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.CondExpPath.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.CondExpPath.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.CondExpPath.affinePath P s t) ν μA obs_S0 obs_A0 obs_R obs_pi_e)
        (deriv P obs_S0 obs_A0 obs_R fSA fS obs_pi_e q g (hRepr_memLp sSA sS P ν μA obs_S0 obs_A0 obs_R fSA fS obs_pi_e q g h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)) gTan) 0) ∧
    (Nonempty (AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q : Measure Ω => psiFun Q ν μA obs_S0 obs_A0 obs_R obs_pi_e)) ∧
    AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P) = ⊤ ∧
    ∀ (hpd : AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q : Measure Ω => psiFun Q ν μA obs_S0 obs_A0 obs_R obs_pi_e)),
      Pathwise.IsEfficientInfluenceFunction P (AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))
        hpd.derivative (candidate sSA sS P ν μA obs_S0 obs_A0 obs_R fSA fS obs_pi_e q g h).toL2ZeroMean ∧
      ∀ (v : ↥(AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))),
        hpd.derivative v = (deriv P obs_S0 obs_A0 obs_R fSA fS obs_pi_e q g (hRepr_memLp sSA sS P ν μA obs_S0 obs_A0 obs_R fSA fS obs_pi_e q g h) (⊤ : Submodule ℝ ↥(L2ZeroMean P))) ⟨(v : ↥(L2ZeroMean P)), Submodule.mem_top⟩)`
- Axioms the kernel attributes to `AutoEIF.Generated.autoeif_source_certificate`: `propext, Classical.choice, Quot.sound`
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

- The headline ends in StatLean's own vocabulary: the rendered source is pathwise differentiable at P relative to the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), and the candidate is the efficient influence function of that pathwise derivative. Not covered: other paths with the same score, unbounded-score paths, general QMD paths, restricted models.
- Hypotheses of that theorem: PolicyValueLaw, i.e. Kallus and Uehara's Assumption 1 (bounded density ratio) and Assumption 2 (bounded rewards); the history sigma-algebras are the coordinate comaps; the state and state-action laws are dominated by the reference measures; an integrable envelope for the weighted reward; a non-vanishing after-action reference density. No per-score premise remains: the sigma-finiteness of the tilted pushforwards and the positivity of the tilted coordinate density are proved for every bounded score.
- The EIF clause is the one-stage policy-value route's (policy_value_codegen.body), with the same candidate and compiled-derivative bindings.
- The SOURCE half: the rendered original source is proved equal to the library's one-stage source, and its derivative along the affine tilt is proved to be the pairing of the COMPILED representer with the score.
- The coordinate-comap equalities hSsig/hSAsig are assumptions, not conclusions. PolicyValueLaw's history σ-algebras are abstract and are not required to be comaps, which is why these appear in the type.
- Two stages are NOT covered: the differentiation theorem and the representer identity exist at horizon two, but the equivalence of the rendered two-stage source with the library's two-stage source is not proved.
- The certificate's derivative (hRepr) is rendered directly from the derivative AutoEIF compiled; no symbolic comparison is involved (binding: LEAN_RENDERED). Side conditions: none.

_Notes are explanatory only. Nothing reads them to decide anything, so no wording here can upgrade a claim._

_The dimensions are independent and are not combined into a single score. Two of them are not links in the argument at all: `symbolic_derivative` states how DΨ was produced (Ψ → DΨ is compiled, not proved in the core certificate; `functional_derivative_lean` records an end-to-end proof where one was obtained — `docs/trust-model.md`), and `lean_typechecked` is the precondition for every Lean row, since without a kernel-checked typed witness the artifact merely compiled and nothing says which proposition it proved._

## Options with LLM assistance (off by default)

Nothing in this report used a language model, and none was contacted: the result above is the deterministic one. Each option below is opt-in, applies to this result, and is run by you with a provider file (`provider.json`; see `docs/llm-assistance.md`). A model never decides acceptance; Lean does. A `lean-assist` result is an LLM-assisted result: its statement is model-written and confirmed by you (with `--confirm-statement`) or, with `--yes`, by nobody.

1. **A shorter form of the candidate** (docs/llm-assistance.md, slot 4: Simplify): the result is certified; a model can propose a shorter equal form of the candidate.
   - Command: `autoeif derive-report --spec experiments/module_replacement/data/ref_specs/F01_bandit_h1.json --assist --assist-provider-config provider.json --simplify --out-dir out-simplify`
   - A model can: propose a shorter candidate for the same problem; it is another candidate, checked by every ordinary check and by Lean.
   - A model cannot: change this result, its certificate or its exit code: a shorter form is shown second, and only if Lean certifies it.
