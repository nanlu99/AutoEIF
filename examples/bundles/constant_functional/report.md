# AutoEIF verification report

**Overall verdict: `FORMALLY_VERIFIED`**

> The generated certificate was accepted by the Lean kernel against StatLean; no `sorry`, no `sorryAx`. Kernel acceptance is not by itself a claim that the candidate is the EIF of the declared estimand, and — where the route bound no statement — not even a claim about *which* proposition was proved. What this certificate establishes is stated link by link under **Proof scope** below.

### Sampling and inference scope

Design: `NOT_DECLARED`; inference request: `NOT_REQUESTED`.
The verdict concerns the population target only; this report does not establish sampling-design validity, sequential efficiency or confidence intervals.

**What the certificate establishes:** AutoEIF symbolically compiled the functional derivative (a formal symbolic calculation, checked numerically). Lean/StatLean formally certified the emitted candidate as the efficient influence function relative to that compiled derivative and the tangent space the model declaration defines. In addition, Lean proved that the compiled derivative is the pathwise derivative of the declared Ψ along every path the declared model admits, so the chain from the input estimand is closed formally: Ψ → DΨ is proved in Lean on this run.

_See “Proof scope” below for the link-by-link breakdown, including what this certificate does not establish._

**Target-derivative proof (`--prove-target-derivative`, on by default in the CLI): not needed.** The default certificate already proves Ψ → DΨ in Lean along every path the declared model admits (`functional_derivative_lean = PROVED_DECLARED_MODEL`). The joined theorem itself was not produced (this route covers only estimands written as an expression program (estimand kind 'constant' is not one)).

## Input

- **Estimand**: Ψ(P) = E_P[1]  (constant functional)
- **Model**: nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)

### Assumptions

**Enforced by the pipeline** (`structural`)

- P is a probability measure on the observation space.
- The model is locally nonparametric: the tangent space is all of L²₀(P).

**Statistical assumption you are asserting** (`model`)

- Observations are i.i.d. draws from P.

### Dependency and measure contract

- **Varies with P**: True
- **Sources**: law:P
- **Contributing heads**: `f`→law
- **Unresolved obligations**: none recorded

## Identification adjudication (decided before any candidate)

- **Adjudication**: `REGULAR_CANDIDATE_PROCEEDS`; identification `OBSERVED_DATA_TARGET`; search complete `True`
- no full-data model is declared: the target is a functional of the observed-data law

### Open conditions (recorded, not discharged)

_No quotient denominator, positivity or identification condition was found in the target, the derivation or the checked candidate._

## Derived candidate EIF

```
0
```

LaTeX:

```latex
0
```

### Canonical representation and provenance

```
(const 0/1)
```

- **Candidate SHA-256**: `c763009b0d0f00ccade455261840f41d566b0cfd7b2a13f3b798ab984db054ff`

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
- Directions checked: 15
- Exact rational arithmetic: True
- max |E_P[phi]|: 0.000e+00
- max |dPsi/dt − phi|: 0.000e+00
- max relative error: 0.000e+00
- Finite-difference convergence: ok

_This layer can only refute, never prove. It is written against the typed spec and shares no code with the symbolic derivation._

## Numerical verification 2 — continuous, floating-point

- **Status**: `PASS`
- Paths: affine, exp_tilt
- Reference laws: uniform, smooth-unimodal, tilted
- Step sizes: 0.01, 0.005, 0.0025, 0.00125
- Score directions × paths checked: 24
- Quadrature: tensor Gauss–Legendre, 24 / 40 nodes per axis
- max |mass − 1|: 0.000e+00
- max Ψ drift between node counts: 0.000e+00
- max |E_P[phi]|: 0.000e+00
- max |dPsi/dt − ∫phi·s dP|: 0.000e+00
- max relative error: 0.000e+00
- Inadmissible (off-model) perturbations skipped: 0
- Exact arithmetic: False

_On a model dominated by Lebesgue measure the point-mass path used above leaves the model, so this layer perturbs along model-valid density paths instead — `dP_t/dP = 1 + t·s` and `dP_t/dP = e^{t·s}/E[e^{t·s}]` — and tests the inner-product form `dΨ/dt|₀ = ∫ φ·s dP`. It is floating-point, so it reports diagnostics rather than exact zeros, and it refuses to say PASS when the quadrature itself cannot be shown to have converged._

## Formal verification (Lean / StatLean)

- **Status**: `VERIFIED`
- Proof route: `constant_functional_full_tangent`
- Theorem: `AutoEIF.Generated.autoeif_certificate`
- StatLean revision recorded for this run: `0e16c01ad98bfc76110491598c334ce8aec273ee`
- Lean toolchain: `leanprover/lean4:v4.29.1` — the runner compares `lean --version` against this and refuses to certify on a mismatch
- Generated artifact: `examples/bundles/constant_functional/lean/AutoEIFCertificate_c763009b0d0f.lean`
- Certificate SHA-256: `2f0771decf0738ace878620ad6fa17c72d914d593ef2f499216681cf7a4e7a67`
- Elaboration containment: **yes** (bwrap user-namespace sandbox (allow-listed read-only paths, single writable workdir, private /tmp, no network, private PID namespace))
- Headline theorem bound to a declared statement (re-elaborated OUTSIDE the artifact, in an environment rebuilt from the pinned imports; the artifact's own copy of the witness is `AutoEIF.Generated.autoeif_certificate_binds_declared_statement`): **yes**
- Declared statement: `∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P],
  Pathwise.IsEfficientInfluenceFunction
    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
    (derivative_is_zero P (⊤ : Submodule ℝ ↥(L2ZeroMean P))).derivative
    (candidate P).toL2ZeroMean`
- Axioms the kernel attributes to `AutoEIF.Generated.autoeif_certificate`: `propext, Classical.choice, Quot.sound`
- Contains `sorryAx`: **no**
  - Scope of that collection: the kernel reports axioms for every declaration the module introduces and the allow-list is applied to all of them; every declaration is also replayed through `addDeclCore` with `doCheck := true`. The headline and the typed witness are the two whose reports are *required* — an audit missing either is a rejection — and a failure to compute an axiom set for any other declaration is an error and a non-zero exit, never a silent omission. The certificate's own `#print axioms` lines are held to the same allow-list, but they are the artifact's own output, usable only because a disagreement with the kernel on the headline is itself a rejection.

The Lean file is generated from the canonical candidate and can be re-checked independently with `lean` and a StatLean checkout at the revision recorded above.

What "recorded" means here, precisely. AutoEIF asks the compiler its version and refuses to certify when it disagrees with the toolchain above, so that line is a checked fact. The StatLean and Mathlib revisions are not: nothing in this run authenticates the `.olean` bytes on the search path. The auditor admits a certificate's imports by module-name prefix (`StatLean`, `Mathlib`, `Init`), which constrains *which modules* may be loaded, not *which bytes* answered to those names. Read the revisions as provenance — what this run was configured against — and not as a property this run authenticated about the library that was loaded. `verify_bundle.sh` (shipped in every bundle) narrows the gap on another machine: it compares a StatLean *source* checkout against the recorded revision when `AUTOEIF_STATLEAN_SRC` points at one, and prints that the revision was not audited when it does not. It does not compare the Mathlib revision at all.

## Proof scope — what this certificate does and does not establish

> AutoEIF symbolically compiled the functional derivative (a formal symbolic calculation, checked numerically). Lean/StatLean formally certified the emitted candidate as the efficient influence function relative to that compiled derivative and the tangent space the model declaration defines. In addition, Lean proved that the compiled derivative is the pathwise derivative of the declared Ψ along every path the declared model admits, so the chain from the input estimand is closed formally: Ψ → DΨ is proved in Lean on this run.

- **Proof-scope contract version**: `3`
- **Certified EIF relative to the compiled derivative**: **yes**
- **Lean evidence for Ψ → DΨ** (`functional_derivative_lean`; the target-derivative proof is requested by default in the CLI and not required for the verdict): `PROVED_DECLARED_MODEL`. A target-derivative certificate was obtained on this run.

| Dimension | State | What that means |
| --- | --- | --- |
| `symbolic_derivative` | `TRUSTED_COMPILER` | Ψ → DΨ is compiled by AutoEIF's symbolic layer by a formal calculation. This certificate starts from the compiled derivative and does not prove that step in Lean; the target-derivative certificate proves it where it is obtained (functional_derivative_lean row; docs/trust-model.md). It is checked by AutoEIF's regression and mutation test suites, the canonical IR, hash provenance, and the independent numerical check recorded on the next line. |
| `symbolic_derivative_numeric_check` | `PASS` | An independent falsifier — written against the typed spec, sharing no code with the derivation — failed to refute the compiled derivative or the candidate along model-valid paths. Evidence, never a proof. |
| `candidate_representation` | `PROVED` | Lean proved that the candidate represents the compiled derivative on T: DΨ_P(s) = ⟪φ,s⟫ for every s ∈ T. |
| `tangent_connection` | `STRUCTURAL` | T follows from the model declaration by a definitional argument — a locally nonparametric model HAS T = L²₀(P). The compiler concludes it; no theorem is needed and none is claimed. |
| `candidate_membership` | `PROVED` | Lean proved φ ∈ T — or, for a projection route, the theorem that characterises the projection onto T. |
| `axiom_audit` | `PASS` | Every audited declaration in the artifact depends only on propext, Classical.choice and Quot.sound. |
| `functional_derivative_lean` | `PROVED_DECLARED_MODEL` | TARGET-DERIVATIVE CERTIFICATE OBTAINED. Lean also proved that the compiled derivative is the pathwise derivative of the declared Ψ over every path the declared model admits. This is the only state in which 'Lean verified the derivation from the input estimand' is accurate. |
| `lean_typechecked` | `True` | A typed witness ties the headline theorem to the statement the route declared. The one that counts is elaborated OUTSIDE the artifact: the audit replays every declaration through the kernel and then states `__autoeif_expected_check : <declared type> := @<thm>` in that replayed environment, so the file cannot supply its own verdict. The artifact carries a witness too, but it is generated by the same code as the theorem and is evidence of provenance, not of type. This row is what makes the Lean rows above claims about THIS candidate rather than about some proposition the file happens to contain. |

### Not proved by this certificate

- Tangent space: concluded from the model declaration (a locally nonparametric model has T = L²₀(P)); no Lean theorem connects T to the model.

_A gap in the FORMAL argument is not a gap in the numerical evidence: an item listed here may still be supported by the numerical layers above, which can refute but never prove. And a target-derivative certificate that was not obtained is not a gap in the core certificate — see `docs/trust-model.md`._

### Route notes

- T = ⊤ because the model was DECLARED locally nonparametric; that is the model's definition, not a theorem derived from a structural factorisation.
- The certificate's derivative (hRepr) is the route's template; a SymPy comparison, not a Lean proof, shows it equal to the derivative AutoEIF compiled (binding: EQUAL). Side conditions: every tangent direction of the certificate is mean-zero (T is a submodule of L2_0(P)), so a P-constant difference does not change D_h(s) = <h, s>; SymPy cancellation assumes the denominators it cancels are nonzero; the route's positivity/overlap hypotheses state them.

_Notes are explanatory only. Nothing reads them to decide anything, so no wording here can upgrade a claim._

_The dimensions are independent and are not combined into a single score. Two of them are not links in the argument at all: `symbolic_derivative` states how DΨ was produced (Ψ → DΨ is compiled, not proved in the core certificate; `functional_derivative_lean` records an end-to-end proof where one was obtained — `docs/trust-model.md`), and `lean_typechecked` is the precondition for every Lean row, since without a kernel-checked typed witness the artifact merely compiled and nothing says which proposition it proved._

## Options with LLM assistance (off by default)

Nothing in this report used a language model, and none was contacted: the result above is the deterministic one. Each option below is opt-in, applies to this result, and is run by you with a provider file (`provider.json`; see `docs/llm-assistance.md`). A model never decides acceptance; Lean does. A `lean-assist` result is an LLM-assisted result: its statement is model-written and confirmed by you (with `--confirm-statement`) or, with `--yes`, by nobody.

1. **A shorter form of the candidate** (docs/llm-assistance.md, slot 4: Simplify): the result is certified; a model can propose a shorter equal form of the candidate.
   - Command: `autoeif derive-report --spec examples/specs/constant_functional.json --assist --assist-provider-config provider.json --simplify --out-dir out-simplify`
   - A model can: propose a shorter candidate for the same problem; it is another candidate, checked by every ordinary check and by Lean.
   - A model cannot: change this result, its certificate or its exit code: a shorter form is shown second, and only if Lean certifies it.
