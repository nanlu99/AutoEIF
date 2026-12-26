# The trust model

This is the canonical statement of what AutoEIF trusts, what it proves, and
where the line between them is. Other documents — `README.md`,
`docs/formal-verification.md` and `docs/security-and-trust.md` —
refer here rather than restating it.

## The decision

> **The core certificate does not re-prove in Lean that the
> computer-algebra-derived functional derivative DΨ is the derivative of the
> input functional Ψ. The end-to-end certificate does, for the cases listed
> below.**
>
> The step Ψ → DΨ (lowering, the point-mass Gâteaux derivative, Dirac sifting,
> refolding) is a **formal symbolic calculation** carried out by the compiler.
> Its result is checked, not assumed: by independent numerical falsification
> and by AutoEIF's regression and mutation test suites; the Lean representer /
> EIF certificate starts at the compiled derivative and does not check this
> step (a wrong derivative that φ matches would still yield a kernel-accepted
> certificate, which the numerical layers then refute). Where an end-to-end
> certificate is obtained, Lean also proves that the compiled derivative is
> the pathwise derivative of Ψ along the bounded affine score paths. Where it is requested and not obtained, the report says
> "requested, NOT obtained" with the reason.

Which cases get which kind of evidence for the derivative step (the
end-to-end certificate is **on by default** in the CLI;
`--no-prove-target-derivative` turns it off):

| class | cases | what the system outputs for Ψ → DΨ |
|---|---|---|
| 1 (15 basic cases) | mean, second and third moment, variance, covariance, ratio of means, CDF at a point, MAR mean (three specifications), potential-outcome mean, ATE, iterated mean, fixed-reference selected mean on a discrete covariate, one-stage policy value (A02–A08, A10–A13, B02, B03, B07, F01) | the system states **and proves** in Lean that `d/dt psiFun(P_t)\|₀ = ⟨h, g⟩` along bounded affine score paths `dP_t = (1 + t g) dP` |
| 2 (proof tasks) | single-time incremental propensity mean, single-time modified treatment policy mean, 1/3-quantile, mean under a factorized model with a known mechanism (D01, E01, A09, A16) | the system **states** the theorem; a user or an LLM supplies the proof (`autoeif proof-task`), which Lean checks |
| 3 | 15 further cases (`experiments/proof_end_to_end`) | LLM-written statements and proofs ship only as **experiment records**, not as system output; the system's own result for them is the core certificate |
| further `expression` programs | formulas built from moments by sums, products and ratios, such as difference in differences, the Wald ratio (LATE) and the regression slope `Cov(X,Y)/Var(X)` | the system states and proves the same kind of theorem as in class 1 for the programs its route takes, and the report of the run says whether it did; the way a formula is written can decide ([an example](getting-started.md#the-same-estimand-different-spellings)) |
| any other input | — | no end-to-end certificate is obtained: the step stays a formal symbolic calculation checked by numerical falsification, with the Lean representer / EIF certificate starting from the compiled derivative, and the report says "requested, NOT obtained" with the reason (for a verdict decided before any candidate exists, such as `NOT_IDENTIFIED`, only the JSON record says it; with `--no-formal` the default request does not apply, and an explicit `--prove-target-derivative` attempts no proof and leaves only the JSON record, `"attempted": false`) |

```text
input estimand Ψ
    ↓
symbolic / computer-algebra compiler (formal calculation, checked)   ← NOT proved in the core certificate
    ↓                                                                  (proved in Lean by the end-to-end
compiled derivative DΨ  (equivalently: the representer h with DΨ_P(s) = ⟪h, s⟫)   certificate, where obtained)
    ↓
Lean / StatLean formal verification of the core certificate starts here   ← VERIFIED
    ↓
candidate φ represents DΨ on the declared tangent space:  DΨ_P(s) = ⟪φ, s⟫  ∀ s ∈ T_P
    ↓
φ ∈ T_P   (or the projection / efficient-score theorem the route uses)
    ↓
EIF certificate, relative to DΨ and the tangent-space specification
```

**Not (for the core certificate alone):**

```text
Ψ  --Lean proves derivative-->  DΨ  --Lean proves efficiency-->  EIF
```

The end-to-end certificate is that chain, relative to one path class (the
bounded-score affine paths); see the `PROVED_BOUNDED_SCORE_PATH_CLASS` section
below.

### The guarantees in one place

* **What a positive result contains.** Every positive result ships with
  independently re-checkable evidence: numerical checks and, where a route
  applies, a Lean certificate checked by the Lean kernel. The symbolic step
  Ψ → DΨ (the point-mass Gâteaux calculation) is a formal calculation whose
  result is checked by numerical falsification and, where an end-to-end
  certificate is obtained, proved in Lean along the bounded affine score paths;
  the Lean representer / EIF certificate starts at the compiled derivative. An LLM-assisted result
  ([trust levels](#trust-levels-of-a-positive-result), level c) carries the same
  kind of re-checkable evidence, but its statement is model-written and
  confirmed through `--confirm-statement` or `--yes`.
* **What Lean proves.** Lean proves that φ has mean zero, lies in the tangent
  space T and represents the functional s ↦ E[h·s] produced by the
  differentiation step. That this functional is the pathwise derivative DΨ of
  the target is proved by the end-to-end certificate where it is obtained;
  otherwise it is the compiler's symbolic calculation with the checks listed
  under [the two layers](#the-two-layers). With the end-to-end certificate, φ
  is proved to be the efficient influence function of Ψ relative to the
  bounded-score affine paths. Without it, φ is proved to be the efficient
  influence function relative to the compiled derivative, and the compiled
  derivative is supported by numerical evidence.
  The certificate is relative to the declared tangent space T.
* **Numerical layer.** A numerical pass yields at most
  `NUMERICALLY_VERIFIED_ONLY`; the Lean certificate is the proof. No LLM is in the acceptance path: a proposal is
  kept only if Lean certifies the result.
* **Declared tangent spaces.** Where T is declared rather than derived
  (`tangent_connection = DECLARED`, as for `autoeif demo --example mar_mean_aipw`;
  the `ate_aipw` demo has `T=STRUCTURAL`, which follows from the model
  declaration), the claim is conditional on it, and such certificates do not
  establish efficiency over an unrestricted model.
* **The output gate is fail-closed.** A check that did not complete is never
  reported as a pass, and a withheld candidate is removed from every published
  artifact; see the invariants ("Invariants that must not regress") in
  [the architecture](architecture.md).

### Trust levels of a positive result

A positive result has one of three levels. They differ in who writes the Lean
statement, the candidate formula and the proof, never in who accepts it.

| Level | Lean statement | Candidate formula or Lean proof | Checked by | Reported as |
|---|---|---|---|---|
| (a) deterministic | generated by AutoEIF from your problem | generated by AutoEIF | the Lean kernel and the runner audit | `FORMALLY_VERIFIED` |
| (b) assisted candidate or proof | generated by AutoEIF | the candidate formula (slots 3-4) or the proof body (slots 5-6) written by a model | the Lean kernel and the same runner audit | `FORMALLY_VERIFIED` for the system's statement |
| (c) LLM-assisted statement and proof (`lean-assist`) | written by a model; confirmed by you | written by a model | the Lean kernel, the runner audit and the system's acceptance stage | an LLM-assisted result, never `FORMALLY_VERIFIED` |

No model decides acceptance in any level: the Lean kernel and the runner audit do; in level (c) the person confirms what is
being proved.

In level (b) the statement is the one AutoEIF generates for your problem: for a proposed candidate (Candidate, slot 3, or
Simplify, slot 4) it is the system's theorem about that candidate, for a proposed proof body (slots 5-6) the theorem is
fixed before the model writes anything. A simplified candidate is certified the same way as any other and is shown, second,
only if Lean certifies it. `report.json` records `assisted: true` and, in `provenance`, which item a model produced
(`candidate: "proposal:candidate"` or `proof_body: "proposal"`); a simplified candidate carries its own `assisted` and
`provenance` (`candidate: "proposal:simplify"`) in `simplified.shorter_form`, while the headline result and its `assisted`
are those of the run without `--simplify`. See [LLM assistance](llm-assistance.md).

In level (c) the statement is not the one AutoEIF's deterministic derivation produces, so the proof establishes the
statement you confirmed and how faithful that statement is rests on your confirmation. The system's own verdict for the
candidate is carried unchanged beside the LLM-assisted result ([lean-assist](lean-assist.md)).

## The two layers

### Symbolic layer: the step Ψ → DΨ

The SymPy passes in `src/autoeif/` (lowering, symbolic differentiation including
point-mass perturbations, Dirac
sifting, refolding, the identity loop) and the canonicalisation into
`autoeif.ir` compute the derivative. The core certificate starts at the compiled
derivative and does not prove this step. The target-derivative certificate is
requested by default in the CLI (`--no-prove-target-derivative` turns the request
off; in the Python API it is made with `prove_target_derivative=True`). Where it
is obtained, Lean proves the step along the bounded affine score paths
`dP_t = (1 + t g) dP`, and `functional_derivative_lean` records the path class
(see the `PROVED_BOUNDED_SCORE_PATH_CLASS` section below).
Where it is requested and not obtained, the report says "requested, NOT obtained" with the
reason, and the step is protected by:

* symbolic regression tests over the estimand corpus;
* property tests and **mutation tests** (a mutated derivation must be caught);
* **independent numerical pathwise checks** — `numeric.py` and
  `numeric_continuous.py` are written against the typed spec and share no code
  with the derivation passes; they attempt to *falsify* the compiled derivative
  and candidate along model-valid paths;
* **canonical-IR consistency** — one closed constructor set, one deterministic
  serialisation, so the displayed and stress-tested candidate are rendered from
  one node in one run. The renderings agree with each other because one
  generator produced them; this is a consistency property of the pipeline, not
  an independent check;
* **provenance** — the SHA-256 of the exact IR travels into the Lean artifact
  and the bundle manifest. It is a comment in the certificate; Lean never reads
  it, so it names the candidate rather than binding it. Its absence is
  conclusive, its presence is not;
* **structural binding, where a route supplies one** — the audit elaborates
  `(candidate …).raw = <the rendered IR term> := by intros; rfl` outside the
  artifact, in an environment rebuilt from the pinned imports. THIS is what ties
  the Lean definition to the displayed formula, and it is per-route: a run
  reports `candidate_bound`, and a run without it does not claim the
  candidate-specific rows at all.

None of these is a formal proof, and every report lists them.

#### Selected raw-counting normalization (symbolic, not Lean-proved)

When every coordinate of a selected-mean expression program is declared
discrete, the compiler retains its candidate and compiled derivative as *raw*
counting IR (`RawDensity`/`RawIntegral` over the joint pmf), because a compact
`Density` cannot carry the counting reference measure.
`autoeif.formal.selected_raw_normalization` rewrites both, deterministically, into
the selected conditional-moment IR (`E_P[1{X=a}|σ(Z)]`, `E_P[1{X=a}Y|σ(Z)]`,
literal `E_P[·]` centering integrals). The rewrite is driven only by
constructors, the joint-density binding (discrete modality and counting reference
measure on every coordinate), coordinate slots and the selected leaf levels. It
uses counting marginalization, the atom factorization `P(X=a,Z=z)=P(Z=z)·D_a(z)`
with `D_a = E_P[1{X=a}|σ(Z)]` read on the atom `Z=z`, and
`Σ_z P(Z=z)h(z)=E_P[h(Z)]`. It refuses Lebesgue or
bounded/finite domains, foreign coordinates, unknown levels and outer sums that
are not exactly linear in `P(Z=z)`. A purely atomic law is assumed by the declared
model; the support of a numerical fixture is not.

This equality is a symbolic step that Lean does not prove: a deterministic rewrite outside
Lean. It is never reported as Lean-proved. Its provenance (input and output IR hashes, rule set,
conditions) is recorded in `formal_normalization` and in a proof-scope note, and
its conditions are added to the assumptions. Lean still proves, about the
normalized terms, that the candidate and the retained derivative equal the
selected source gradient almost everywhere. It also proves every literal
centering integral equals its leaf value, centering by conditional-expectation
calculus, and EIF membership on the full tangent (route
`selected_composition_core`).

#### Derivative-binding comparison (`EQUAL` / `EQUAL_MOD_CONSTANT`; symbolic, not Lean-proved)

A route that does not render the certificate's `hRepr` from the retained compiled
derivative ties the two together by a SymPy comparison
(`autoeif.formal.retained_template_bridge.compare`): the retained derivative minus the
route's template (or, below, the submitted candidate) must expand to zero (`EQUAL`) or
to a constant (`EQUAL_MOD_CONSTANT`; a constant does not change the functional
`⟨h + c, s⟩ = ⟨h, s⟩` on `L²₀`). The comparison is bounded (`autoeif.bounded_symbolic`: a size gate and a 120 s wall-clock limit on a killable worker); past the bound the binding is `REFUSED` with `TEMPLATE_COMPARISON_TIMEOUT` / `TEMPLATE_COMPARISON_TOO_LARGE`, never a bound derivative. A bound derivative is recorded with
`trusted_symbolic_step: true` and `lean_proved: false`, and a proof-scope note says so.
This equality is a symbolic step that Lean does not prove, and it never
promotes a verdict by itself (the verdict still needs the kernel's VERIFIED clause on
the full tangent space and a bound candidate).

Where it applies:

* the template routes (`TEMPLATE_RENDERERS`), compared against a template rendered
  from the specification;
* **the quantile route** (`scalar_estimating_equation_threshold`): a
  *submitted* candidate that is not hash-identical to the compiled derivative is bound
  to it by this comparison. A hash-identical candidate is bound by
  `CERTIFIED_CANDIDATE_IDENTITY`, a syntactic check.

The second item **widens the trusted footprint**. The kind of trust
is the same as for the template routes, but one input of the comparison is a term of
untrusted origin (a user or a model) instead of a template built from the specification.
Lean still proves, about the submitted term, that it equals the route's `hRepr` and
represents the derivative on the full tangent space; an uncentred or otherwise wrong
candidate fails that Lean proof and is not certified, so a false comparison alone cannot
certify a wrong candidate. What a false `EQUAL_MOD_CONSTANT` could do is bind a correct
Lean-certified candidate to a wrong compiled derivative, which needs SymPy's `expand` /
`simplify` to err and the compiled derivative to be wrong at the same time.

### Formal verification layer — responsible for everything downstream of DΨ

Given the compiled derivative (the representer `hRepr` rendered from the IR)
and the declared model / tangent-space specification, Lean/StatLean certifies
the semiparametric claims the route needs.

**Routes without a CAS representer** (`Route.derivative_binding ==
"estimand_template"`; only `cox_score_operator`) bind the
derivative differently. The derivation composes declared operator equations and
compiles no representer; the derivative the headline is stated relative to is
the coordinate the route's template specifies on the model's generators (for
the Cox score-operator route: 1 on the θ-score, 0 on every nuisance score, whose existence and uniqueness
the headline states). What is pinned outside the artifact, by `rfl`, are the
generators that coordinate is keyed to -- the estimand's own declarations (its
score and score operator), rendered from the IR. Such a run is therefore **not**
certified relative to a compiled derivative: there is none. It is reported
under a separate, separately named interpretation,
`certified_eif_relative_to_estimand_template` (`certification_basis =
ESTIMAND_TEMPLATE`), and `retained_derivative_binding =
ESTIMAND_TEMPLATE_BY_DESIGN`. That status is granted only when (a) the route
class has a registered template contract
(`retained_template_bridge.TEMPLATE_DERIVATIVE_CONTRACTS`; a route merely
declaring `derivative_binding = "estimand_template"` is refused), (b) no
compiled derivative was retained (a template may not stand in for one), (c) the
artifact's candidate binding equals the template binding rebuilt from the spec
by the registered renderer (`template_contract_reason`; a mismatch downgrades
the binding to REFUSED), and (d) the kernel elaborated the candidate and
derivative bindings. Which routes may use this interpretation is fixed by the registered
template contracts (`TEMPLATE_DERIVATIVE_CONTRACTS`), not by a code path keyed
to a case ID. The exact statement depends on the route, but the core ones are:

```math
D\Psi_P(s) = \langle \phi, s \rangle \quad \forall\, s \in T_P
```

and, where the model is restricted,

```math
\phi \in T_P
```

or equivalently the required tangent projection / efficient-score
characterisation. StatLean's `IsEfficientInfluenceFunction` is the target
predicate. The kernel checks the proof; the runner checks that the headline
theorem has the declared type (a kernel-checked typed witness), that every
audited declaration rests only on `propext`, `Classical.choice`, `Quot.sound`,
and that the answer it reads comes from the kernel rather than from anything
the artifact printed.

Compiling a certificate executes it, and a tactic can perform IO --
`run_tac do IO.FS.writeFile …` is accepted by the source scan, which bounds
command heads, and measured on the pinned toolchain the write lands during
elaboration with `lean` exiting 0. That is why the compile, and the audit that
loads the resulting `.olean`, run inside an **OS boundary**
(`autoeif.formal.containment`): on Linux, bubblewrap over unprivileged user namespaces,
with a mount namespace containing only `/usr` and `/etc` (read-only), the Lean
toolchain and each `LEAN_PATH` entry (read-only), one writable host-backed
per-run directory, a private `/tmp`, no network and a private PID namespace.
The compile and the audit get *different* writable directories: the compile's
is certificate-controlled and could hold symlinks named for the files the
trusted process writes next, so the compiled module is copied (regular files
only, never following a link) into a directory created after the compile, and
the driver and expected-statement file are created there exclusively. Measured:
under the boundary the same certificate fails (`no such file or directory` --
the target's directory does not exist inside the namespace; `read-only file
system` where it is a bound path) and nothing appears on the host. The driver's bytes are hash-pinned and read before
the compile; the expected-statement file and the driver source do not exist
inside the namespace at all.

On macOS the boundary is a `sandbox-exec` profile, and the kernel refuses what
the profile does not list. Lean may read the system libraries, its toolchain and
the `LEAN_PATH` entries, and write in the per-run directory. A read or a write
anywhere else fails with `operation not permitted`, there is no network, and no
second program can start, which takes the place of the private PID namespace.

Where no boundary is available the runner **refuses to compile**; the operator
may set `AUTOEIF_ALLOW_UNCONTAINED=1`, and then `contained=False` travels into
the result, the report, the bundle manifest (`elaboration_contained`,
`containment_mechanism`) and the verifier's output. The bundle verifier boxes
its own compile the same way and refuses the same way. What the boundary does
NOT do: it does not make the kernel's answer trustworthy -- that is the audit's
job -- and it does not stop a certificate from lying to the audit from inside
the audit process, which is what the restricted language and the
out-of-artifact replay are for.

## What the core verdict therefore means

When a report says the candidate is **certified** by the core certificate, it
means exactly:

> AutoEIF symbolically compiled the functional derivative (a formal symbolic
> calculation, checked by independent numerical falsification). Lean/StatLean
> formally certified the emitted candidate as the efficient influence function
> *relative to that compiled derivative and the certified tangent-space
> specification*.

It does **not** mean Lean verified the derivation from the input estimand.
Unqualified wording of the form "Lean formally verifies the complete derivation
from Ψ" is accurate only for `functional_derivative_lean =
PROVED_DECLARED_MODEL`. Where the *end-to-end certificate* below was obtained
(the 15 basic cases, a further `expression` program, or a proof-task case whose proof Lean accepted), the
wording must name the path class: "relative to the bounded-score affine paths"
(and "inside the declared model" for `..._IN_MODEL`). Where it was not obtained,
the Ψ → DΨ step is the only part of the chain that is not proved in Lean, and
the report says "requested, NOT obtained" with the reason (not printed for a verdict
decided before any candidate exists, nor with `--no-formal`, where no proof is attempted and an explicit request leaves only the JSON record, `"attempted": false`). When the default certificate already records `functional_derivative_lean = PROVED_DECLARED_MODEL`, the paragraph says "not needed" instead.

## Proof-scope metadata

Every certificate carries a structured `ProofScope`
(`src/autoeif/formal/scope.py`, contract version 3). Its dimensions are
independent and are populated from evidence, never read back from a manifest:

| dimension | values | meaning |
|---|---|---|
| `symbolic_derivative` | `TRUSTED_COMPILER` | constant — it is the design |
| `symbolic_derivative_numeric_check` | `PASS` / `FAIL` / `UNSTABLE` / `UNSUPPORTED` | the independent falsifier's verdict on the compiled derivative and candidate |
| `candidate_representation` | `PROVED` / `ASSUMED` / `UNVERIFIED` | Lean proved `DΨ_P(s) = ⟪φ,s⟫` on T |
| `tangent_connection` | `PROVED` / `STRUCTURAL` / `DECLARED` / `NUMERICALLY_CHECKED` / `UNVERIFIED` | how the model was connected to T (see below) |
| `candidate_membership` | `PROVED` / `ASSUMED` / `UNVERIFIED` | Lean proved `φ ∈ T`, or the projection theorem |
| `lean_typechecked` | `true` / `false` | kernel accepted **and** the typed witness bound the headline to its declared statement |
| `axiom_audit` | `PASS` / `FAIL` | every audited declaration within the three standard axioms, **read from the kernel** (see below) |
| `functional_derivative_lean` | `NONE` / `PROVED_NAMED_PATH_CLASS` / `PROVED_BOUNDED_SCORE_PATH_CLASS` / `PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL` / `PROVED_DECLARED_MODEL` | not read by the core verdict: whether Lean *additionally* proved Ψ→DΨ, and relative to which paths. `PROVED_NAMED_PATH_CLASS` on a core certificate is informational and held to a weaker standard than the headline (on the joined route it is statement-bound); `PROVED_BOUNDED_SCORE_PATH_CLASS` and `..._IN_MODEL` are statement-bound (all below) |

`tangent_connection` values: `PROVED` — a kernel-checked theorem connects the
declared model to T. `STRUCTURAL` — the compiler concludes T by a definitional
argument from the declaration (a nonparametric model has T = L²₀(P)). A
STRUCTURAL scope may carry the refinement `tangent_derivation =
FACTORISATION_COMPILER` : T was derived by the
factorisation compiler from a declared chain with every factor free, at its
status `TANGENT_PROVED` (`FactorizedTangent.block_sum_eq_centred`); the
refinement changes only the reason the reports give, and the label stays
STRUCTURAL because that theorem is not part of the certificate.
`DECLARED` — the user supplied the tangent geometry (a score span); every claim
is *relative to it*, and the headline says so. `NUMERICALLY_CHECKED` /
`UNVERIFIED` never license the core verdict.

The **core decision** is `certified_eif_relative_to_compiled_derivative`, true
iff `lean_typechecked ∧ axiom_audit = PASS ∧ candidate_representation = PROVED
∧ candidate_membership = PROVED ∧ tangent_connection ∈ {PROVED, STRUCTURAL,
DECLARED} ∧ retained_derivative_binding = BOUND` (scope contract 3). The binding
term is strict: `NOT_RECORDED` and `REFUSED` never certify, and
`ESTIMAND_TEMPLATE_BY_DESIGN` certifies only the separately named
`certified_eif_relative_to_estimand_template` (same downstream conjuncts, binding
= template). `certification_basis` ∈ {`COMPILED_DERIVATIVE`,
`ESTIMAND_TEMPLATE`, `NONE`} names which, if either, holds; every consumer
(adjudication, CLI exit codes, reports, web UI, theorem PDF, bundle manifest
and `verify_bundle.sh`, benchmark harness) reads it rather than re-deriving a
weaker rule. A payload that records another contract version is refused by
`from_dict` and `verify_bundle.sh` rather than reinterpreted; a payload with no
recorded version is judged by the contract-3 rule in `from_dict`, and
`verify_bundle.sh` prints its values without interpreting them. `functional_derivative_lean`
plays no part in either decision.

`symbolic_derivative` is never `PROVED`, and a run without the Lean proof of
Ψ → DΨ is not reported as failed for that reason.

**`functional_derivative_lean` is route-reported, not statement-bound.** A
non-`NONE` value rests on a separate bridge declaration the route supplies
(`psiFun_derivative_is_hRepr_inner` on the functional block). That declaration
is kernel-replayed like every other declaration, and it normally has a printed
axiom line — but its expected type is **not** independently re-elaborated
outside the artifact the way the headline's is. `routes.STRONG_BRIDGE_HEADLINE`
is `False` by default, so the headline's own type does not quote the bridge and
deleting the whole block leaves a file that still compiles; that is the designed
boundary, since the core verdict is the representation statement. For
reporting, this dimension is what the *route says* it proved, not what is held
to the standard applied to the headline. The dimension is informational and the
core verdict does not read it.

That paragraph describes `PROVED_NAMED_PATH_CLASS` on a core certificate. The
target-derivative certificate below (requested by default in the CLI) is different: there the stronger statement IS the
headline, and it is bound like one.

### `PROVED_BOUNDED_SCORE_PATH_CLASS`: end to end relative to the bounded-score affine paths

Requested by `prove_target_derivative=True` (on by default in the CLI, off with
`--no-prove-target-derivative`; off by default in the Python API). A certificate
without it is the core certificate and is never called end-to-end. For the target kinds listed in
[formal-verification.md](formal-verification.md#end-to-end-relative-to-the-bounded-score-affine-paths-on-by-default),
the certificate's headline theorem has three clauses, and the report then says:

> φ is the efficient influence function of Ψ relative to the bounded-score
> affine paths `dP_t = (1 + t g) dP`, whose scores are dense in `L²₀(P)`, under
> the certificate's hypotheses.

1. φ is the efficient influence function of the compiled derivative `dψ` on
   `T = L²₀(P)` (the core claim).
2. For every measurable, bounded, mean-zero `g`, the path `dP_t = (1 + t g) dP`
   is a probability measure dominated by `P` for `|t| < 1/M`, and
   `t ↦ Ψ(P_t)` — Ψ written in Lean from the specification, every nuisance
   recomputed under `P_t` — has derivative `dψ(g)` at `0`.
3. In StatLean's own vocabulary: Ψ is pathwise differentiable at `P` relative to
   that class of submodels (`NondominatedPathwiseDifferentiableAt P
   (boundedScoreCone P) Ψ`), the closed span of the class's scores is all of
   `L²₀(P)` (`tangentSpace (boundedScoreCone P) = ⊤`), and φ is the efficient
   influence function of every — hence the — pathwise derivative of Ψ relative
   to that class, which is `dψ`.

Clause 3 is van der Vaart's definition (*Asymptotic Statistics*, §25.3), which
makes pathwise differentiability relative to a chosen set of submodels; the
bounded-score affine paths of the nonparametric model are as in his Example
25.16. It is
proved from clauses 1 and 2 by `lean/proofs/BoundedScorePath.lean`
(`isEIF_relative_to_boundedScorePaths`), which supplies the two steps an
affine-path derivative alone leaves open: the affine path is differentiable in
quadratic mean with score `g` (StatLean `boundedDensityPath`), and bounded
mean-zero functions are dense in `L²₀(P)` (StatLean `bounded_score_span_dense`).

What this value requires, each checked by the run and not by the route:

* the headline's declared type — all three clauses, with Ψ expanded from the
  specification — is elaborated outside the artifact and bound to the theorem,
  together with the candidate, derivative and source equations
  (`functional_derivative_statement_bound`); if that binding is missing the row
  is recorded as `PROVED_NAMED_PATH_CLASS`, and if the candidate or derivative
  equation is missing, as `NONE`;
* the declared type passes a mechanical shape check
  (`bounded_path_contract.bounded_path_statement_violation`): the affine-path
  derivative of clause 2 is a CONCLUSION of the theorem, the theorem's
  hypotheses mention no path and no derivative along one, and clause 3's only
  premises are score-free regularity conditions (integrability of a kernel,
  measurability of a coordinate, a non-zero source denominator). A headline
  that merely assumed the derivative could not earn the value;
* the value the artifact declares must equal the one the pipeline froze from the
  specification before generation (`source_scope.source_scope_contract`).

What it does **not** say:

* Not covered: other paths with the same score (an exponential tilt, say),
  paths with an unbounded score, general quadratic-mean-differentiable paths,
  and restricted models. Differentiability along *all* QMD paths is false in
  general — for the mean of an unbounded outcome, for instance — and is never
  claimed. `PROVED_DECLARED_MODEL` remains a different, stronger value.
* Nothing is claimed about an efficiency bound or about any estimator.
* It is relative to the certificate's hypotheses, which for some kinds are
  stronger than the textbook statement (uniform overlap, a bounded outcome,
  Kallus–Uehara's Assumptions 1–2); the report lists them under Assumptions and
  in the proof-scope notes, and the per-kind table is in
  [formal-verification.md](formal-verification.md#end-to-end-relative-to-the-bounded-score-affine-paths-on-by-default).
* The rendering of the specification into the Lean Ψ is done in Python; it is
  bound by an `rfl` equation and can be read in the certificate. Identification
  of a causal or full-data parameter is not part of the theorem.

`--require-end-to-end` accepts this value — besides `PROVED_DECLARED_MODEL` —
exactly when `ProofScope.end_to_end_relative_to_bounded_score_paths` holds: the
candidate is certified, the stronger statement is bound, and the tangent space
is the structural `L²₀(P)` of a nonparametric model. Every other
`FORMALLY_VERIFIED` result exits `23` (including a kernel-accepted artifact that
certifies nothing, which exits `12` without the flag), except
`PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL` together with
`--accept-in-model-path-class` (below). A result that is not `FORMALLY_VERIFIED`
keeps its own exit code; the numerical matrix route, which has no certificate,
exits `23` instead of `10` or `11`.

### Requesting the statement-bound version: `--prove-target-derivative`

One route does bind the Ψ → DΨ step into the headline:
`expression_target_derivative_full_tangent`. Its declared statement is a
conjunction, re-elaborated outside the artifact like every headline: φ is the
EIF of the compiled functional on T, **and** the declared target Ψ has that
functional as its derivative along every bounded-score affine path
`dP_t = (1 + t g) dP` (g bounded, measurable, `E_P[g] = 0`). The scope then
records `functional_derivative_lean = PROVED_BOUNDED_SCORE_PATH_CLASS` for the
kinds that carry the bounded-score bridge (above) and
`PROVED_NAMED_PATH_CLASS` for the others, together with
`functional_derivative_statement_bound = true`.

That route is not in the default route registry (`ALL_ROUTES`): it refuses
rather than falling back to another route. It is selected through the
target-derivative request (`autoeif derive-report|execute|execute-request`,
**on by default**, off with `--no-prove-target-derivative`;
`autoeif.target_derivative_request`):

* the joined route is tried first; if it delivers the theorem, that result is
  reported, and the report names the path class;
* otherwise the result reported is exactly the core certificate's (same
  verdict, same certificate, same exit code), with one line and one record
  field (`target_derivative_request`) saying the proof was requested and not
  obtained, and why.

The core decision does not read the request or its outcome. What it adds, when
obtained, is a statement about **one path class**. It is not a proof over every
path the declared model admits, it does not make `symbolic_derivative` anything
other than `TRUSTED_COMPILER`, and it does not satisfy `--require-end-to-end` by
being requested: that gate reads the scope of the reported result. With
`--no-prove-target-derivative` the output is the core certificate alone, with no
request record. In the Python API `pipeline.run` makes no request unless
`prove_target_derivative=True` is passed.

### A proof supplied by a user or an LLM: `PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL` and the proof task

For four typed kinds that `--prove-target-derivative` does not serve, the
system writes the missing theorem itself from a statement template and accepts
a PROOF of it from any source (`autoeif proof-task emit` / `check`;
`--target-derivative-proof`; [LLM assistance](llm-assistance.md#6-target-derivative-proof-exists-for-four-typed-kinds)).
What this moves in the trust picture, and what it does not:

* **The proof is untrusted; the Lean kernel is the gate.** The file is checked
  by the runner that checks every ordinary certificate: byte identity of
  everything outside the proof region (this fixes which theorem is proved), the
  restricted certificate language, the pinned preludes, one compile, a kernel
  replay of every declaration, the declared type of the joined theorem
  re-elaborated outside the file, the axiom allow-list, and both the candidate
  and the derivative binding. Acceptance rests on those, not on a text scan. The
  report labels it `proof_body: proposal`.
* **The task directory is not trusted either; the spec is.** `proof-task check
  --spec` (and `--target-derivative-proof`) regenerates the task from the user's
  spec and requires the directory to equal it; the statement, declared type,
  bindings, pins and scope used for the verdict are the regenerated ones. A
  directory alone gives only a dry lint (never ACCEPTED, no scope). A directory
  whose theorem is replaced by `True`, or that carries an added `False`
  hypothesis, is rejected (regression-tested).
* **The proof file executes code at check time.** Lean source can run meta code
  (`run_meta`, `run_tac`, `simproc`, `notation3`, ...). The text scan refuses the
  spellings it lists (runner: `sorry`, `axiom`, `elab`, `macro`, `syntax`,
  `notation`, `run_cmd`, `#eval`, other `set_option`, other attributes; proof
  region: `run_meta`, `run_elab`, `run_tac`, `by_elab`, `notation3`,
  `binder_predicate`, `simproc`, `local instance`, `export`) but it does not
  block `open ... in`, `universe`/`variable`, `alias`, `irreducible_def`,
  `unseal`, `native_decide`, a closed-and-reopened namespace or an unterminated
  comment, and it is not the defence. The defence is containment (bubblewrap on
  Linux, `sandbox-exec` on macOS: listed paths read-only, one writable directory,
  no network) and the fact that the
  verdict is taken from a kernel replay and axiom walk in an environment the
  file cannot reach. An uncontained run (`AUTOEIF_ALLOW_UNCONTAINED=1`, or no
  sandbox) is NEVER accepted by the proof task; the result records
  `contained` and the mechanism. Residual: the audit driver loads an olean
  written by a process that ran prover code; a malformed olean is a
  memory-safety question for the Lean loader, inside the sandbox.
* **The statement comes from a hand-written template per kind, not from a
  derivation.** The templates for the statements (Ψ as a functional of the
  measure and the theorems about it) are written by hand, one per covered kind
  (`src/autoeif/proof_task/statements.py` and
  `src/autoeif/proof_task/templates/`). The test suite pins the SHA-256 of the
  generated statement on one example specification per kind
  (`tests/fixtures/proof_task/statement_hashes.json`), and the generator refuses
  any instance its template does not cover, with the reason (for example a
  quantile level other than 1/3, or a factorisation other than
  `p(X) p(A | X) p(Y | X, A)`): no task, no scope. For the factorized kind the outside
  re-elaboration of the declared type names `Joined_Statement`, `InModel`,
  `pathTangent` (among others), and for the single-time modified treatment
  policy kind `psiReg`, `psiCellMass`, `psiCellMoment`, as opaque constants of
  the reference environment, so the flags `type_checked`,
  `candidate_bound`, `derivative_bound` say less there than for an ordinary
  certificate; what those names mean rests on byte identity of the frozen prefix
  (they are not bound by `rfl` equations). A reader of a result should read
  the emitted `Statement.lean`, which the report links to. Like the CAS step, the
  template is text read by a person and guarded by tests, not a Lean theorem.
* **The automated loop (`--target-derivative-proof-assist`) adds no trust.** It
  moves the proof from a person to a configured provider and nothing else: the
  system splices the model's region into the frozen file itself (so the model
  cannot touch the statement, the hypotheses, the definition of Ψ, the joined
  theorem or the declared type), runs the same `check_proof`, and accepts only on
  its ACCEPTED. No check of the model's output is added and none is relaxed: the
  echoed task id is a diagnostic, a markdown fence is not repaired. What the
  model sees is the prompt (`proof_task/prompt.py`): the emitted brief, the
  frozen text, signatures of the reusable lemmas and, after a failed round, a
  summary of the compiler's errors; it sees no accepted proof. The compiler
  output that goes back is produced by a sandboxed run of the model's own file,
  so it can contain anything that file made Lean print; it is quoted to the
  model only and never reaches a verdict. A model that fails leaves the default
  result untouched. Resume reads files the previous run wrote: a stored
  acceptance is never trusted, its `Proof.lean` goes through the check again.
* **The scope value.** On acceptance the scope records
  `functional_derivative_lean = PROVED_BOUNDED_SCORE_PATH_CLASS` for the three
  nonparametric kinds, with `functional_derivative_statement_bound = true`, and
  `PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL` for the factorized kind with a
  known mechanism: relative to the bounded-score AFFINE paths
  `dP_t = (1 + t g) dP` that are proved to stay inside the declared model,
  under the certificate's hypotheses. The tangent space of that route stays the
  DECLARED one (`tangent_connection = DECLARED`); the accepted proof is what shows it
  is the closure of the span of the scores of those paths (the two frozen theorems
  `tangent_le_pathTangent` and `pathTangent_le_tangent`).
  Maximality of that path class is not proved, so plain `--require-end-to-end` accepts
  only the first value (`ProofScope.end_to_end_relative_to_bounded_score_paths`) and
  exits `23` on `..._IN_MODEL`; the separate flag `--accept-in-model-path-class`
  (with `--require-end-to-end`) accepts exactly that statement
  (`..._in_model`: proved for the bounded-score affine paths inside the model and the
  declared tangent space being the closure of their scores; not proved: that these
  are all of them). As for `--prove-target-derivative`, the gate judges the scope of
  the result that is reported: a rejected proof leaves the core certificate and
  its exit code. `symbolic_derivative` stays `TRUSTED_COMPILER`.
* **Not covered:** all smooth or quadratic-mean-differentiable paths,
  unbounded-score paths, other paths with the same score, an efficiency bound,
  and every kind or parameter that no template covers (these are
  refused with a reason).

### Where `axiom_audit` gets its answer

Not from the certificate. `#print axioms` output is produced *by* the file under
examination, and a file that redefines the command prints whatever it likes —
measured, not hypothetical. Moving the command to a second file does not help
either: importing an artifact makes its elaborator extensions active while the
importing file is elaborated, so the redefinition would apply to the auditor.

`lean/audit/AuditDriver.lean` never imports the certificate. It loads the
compiled module with `importModules` at runtime and walks dependencies with
`Lean.collectAxioms`, so anything the certificate defines is inert data inside
an environment being inspected rather than active syntax in the file doing the
inspecting. The certificate is compiled **once**, and that exact `.olean` is
what the driver reads.

Two consequences:

* **An audit that could not be performed is not an audit that passed.** If the
  driver is missing, times out, or is interrupted, the result is unavailable or
  incomplete, never certified and never evidence that the candidate is false.
  An actual failed audit is distinguished from missing resources. The driver
  ships in the wheel *and* in every bundle — without it, nothing can be certified.
* **The same standard applies off this machine.** `scripts/verify_bundle.sh`
  runs the same driver against the bundle it is checking. It still parses the
  certificate's own transcript, but only so that the two accounts can be
  compared: a certificate whose printed audit disagrees with the kernel's fails
  on the disagreement. A bundle with no driver exits *cannot verify*, never
  *pass*, and there is no flag to proceed without it.

### The scope of the collection

Two different kernel checks run over the compiled module, and they have the
same coverage:

* **Replay.** `AuditDriver.replay` re-adds every declaration the module
  introduced with `addDeclCore … (doCheck := true)` into an environment built
  only from that module's imports. This is what establishes that the proof
  terms are well-typed.
* **Axiom collection.** The driver reports `collectAxioms` for every
  declaration the module introduces, and `runner` applies the standard-axiom
  allow-list to every line it gets back.

"Every declaration" means every declaration, and it fails closed in both
directions. The headline theorem and its typed witness are *required* to be
reported: an audit that comes back without them is `REJECTED`. For any other
declaration, a `collectAxioms` failure prints `ERROR` and exits non-zero rather
than being passed over, so a clean audit is distinguishable from an absent one.
The certificate's own `#print axioms` lines are parsed as well and held to the
same allow-list, but those are the artifact's own output — what makes them
usable is that a disagreement with the kernel on the headline is a rejection.

### What the lexical source scan is, and is not

`runner.restricted_language_violation` is a **lexical** pass over the generated
source. It refuses a deny-list of command heads — `elab`, `run_cmd`, any
`set_option`, bespoke `axiom`, `attribute`, … — and any `#print` other than
`#print axioms`, while regex refusals cover `open Lean` and `#eval`;
it checks every command token wherever it appears, with
comments and string literals removed first (both can hide one).

It is **defence in depth, not a security boundary.** It does not define a
complete Lean sublanguage and it does not bound what elaboration can do:
tactic-level metaprogramming and fully qualified API calls are not excluded
merely because the command-level spellings are.

It earns its place for three narrower reasons, all operational:

* it limits which extensions the expected-statement process will load;
* it reduces elaboration-time side effects;
* it keeps the certificate's printed transcript usable, which is what the
  transcript/kernel agreement check compares against.

The structural checks are the ones that carry weight: kernel replay establishes
that the proof terms are well-typed, re-elaborating the declared
statement *outside* the artifact establishes what the headline theorem says, and — on a route that supplies one — the structural candidate
binding establishes that the certificate's `candidate` is definitionally the
term rendered from the canonical IR. That last one is per route.
Whether a run's candidate binding holds is recorded as `candidate_bound` in
`report.json`.

### Inlined preludes: the reference environment is the trust anchor

Many routes make a certificate self-contained by pasting a hand-written Lean
file (`lean/proofs/*.lean`, the *prelude*) and modules of the StatLean
complement (`lean/statlean_ext`) into it. The typed witness pins the declared
statement's *text*; the definitions that text names, such as the structure
fields of a route's law, live in the pasted prelude, inside the artifact.

**The gap.** Adding `cheat : False`, `fubini_assumed` or `zz_vacuous : False`
to a pasted law would keep a vacuous headline `VERIFIED` and bound. A lexical
comparison of the pasted text with the repository file cannot close it, because
a lexer that is not Lean's cannot decide what a Lean file declares. Inputs that
defeat it:

* the unmodified block inside a block comment, with a modified copy after it;
* a quoted name `«MDP2DensityLaw»`, or a char literal `'"'`;
* a library name the statement uses, captured in the theorem's namespace;
* `open X in <command>`.

**The design: the decision is made in an independently elaborated reference
environment** (`autoeif.formal.prelude_pin`, `runner.build_reference`, the
driver's `loadReference`, `addGenerated`, `elabReference` and `refCheck`):

1. **The reference module.** From the route's pins, the runner rebuilds the
   pinned blocks from the *repository* files as they are. Each pin carries
   the path, the transform, the SHA-256 of the file and of the block, and the
   commands recorded before the block at generation. A file whose hash differs
   from its pin is refused as drift. A *generated helper* that a binding
   equation names (the discounted policy-value route's `occDens`) is pinned the same way, with the text the
   route's codegen emitted, recorded at generation. The runner compiles that
   source alone, never the certificate:
   * with `lean` and the pinned search path, never `lake`;
   * in the same containment as a certificate;
   * under the certificate's module name, so private and auxiliary names agree;
   * before the certificate is compiled.

   The reference is rebuilt FRESH on every contained run, into that run's private
   scratch directory, and there is no persistent cache: a cache keyed by content
   and checked against a hash stored beside it is a writable trust anchor, because
   whoever can write the olean can write its hash, so a planted vacuous-law
   olean with a matching hash would be accepted. The cost is one
   compile of the reference per run (30 to 100 s on the four prelude routes).
2. **The reference environment.** The audit driver builds it from three
   things only:
   * the pinned base libraries (Mathlib, StatLean, the pinned complement), with
     their extensions;
   * the reference module's declarations, read as module data
     (`readModuleData`), never imported from the certificate;
   * the route's generated names, as axioms carrying the certificate's types.
     These are the heads of the binding equations and the named generated
     lemmas (`hRepr_memLp`). The kernel refuses such an axiom unless its type is
     a statement over this environment, so a generated name cannot bring a
     certificate-only declaration in.

   Nothing else of the certificate is in it.
3. **The independent elaboration.** The declared statement and each binding
   equation are elaborated in the reference environment, with the same text,
   opens and namespace as in the certificate's replayed environment. Then:
   * the certificate's elaboration of each text must be the same term
     (`Expr.eqv`, universe parameters equal);
   * the headline theorem proves that statement term: the witness
     `theorem <check> : S := @<headline>` is elaborated in the certificate's
     replayed environment and accepted by the kernel.

   Whether the headline's *declared* type is also that term syntactically is
   recorded (`headline_type`), not required. On the Cox score-operator route the
   unmodified headline is only definitionally that term. Requiring syntactic equality would
   mean changing the certificates.
4. **The constant hashes.** Every constant the reference elaboration reaches,
   walked through types, definition bodies and inductive data, must be one of:
   * a pinned-library constant (in the base; the kernel refuses a certificate
     declaration of a library name, so both environments hold the same one);
   * a generated name, whose type is walked and whose value the binding
     equations pin by `rfl`;
   * a declaration that is *the same* in both environments: same kind,
     universe parameters, type, value and inductive data, compared as kernel
     terms. A theorem is compared by its statement; its proof is not walked.
     These are the prelude's declarations, and any auxiliary the elaborator
     made for the statement.

   Anything else is `REJECTED` with "prelude reference":
   * a prelude declaration that is not the repository's;
   * a shadowing alias;
   * a captured library name.

   A certificate theorem that the statement would reach through a captured
   name is refused too, since its statement is compared.
5. **Fail closed.** Without pins there is no reference module. A statement
   that names a prelude declaration then does not elaborate in the reference
   environment, and is refused. A prelude the generation recorder misses is the
   same case. That is why the recorder is kept only as a completeness aid: it is
   not part of soundness. It hooks `Route.__init_subclass__`; the pipeline
   records around the call as well; and the shared `inline_prelude` and
   `pinned_generated` record directly. A route that bypasses all three loses
   its certificate (a false rejection), never its check.
6. **The text checks are early rejections only.** `prelude_violation` compares
   each pin with the repository file and with the certificate's bytes before
   anything compiles. A stored certificate that has drifted is therefore
   refused cheaply. The pins detect drift. They do not detect forgery, and
   nothing relies on them for that. The driver's spec carries only bare
   `open [scoped] A B` lines. The runner builds the reference only when the
   route's own statement or bindings name a pinned block's namespace. That is a
   cost gate on trusted text, and a wrong "no" fails closed.

**What is recorded.** `LeanResult.prelude_reference` holds:

* the reference source and olean SHA-256 of this run's fresh build, and the
  compile time;
* the generated names allowed;
* `statements`: the kernel hash of each statement as the reference environment
  elaborated it;
* `headline_type`: `syntactic` or `definitional`, as above;
* `constants`: every non-library constant reached, as `generated`, `prelude`
  or `auxiliary`, with the kernel's hash of its type and value.

`LeanResult.prelude_pins` records the pins.

**What it does not do.**

* *Import-only routes.* They have no reference module. The check still runs,
  in an environment of the base and the generated names, so a certificate
  declaration the statement reaches is still refused (a captured library name included).
* *Proofs.* A theorem is a proof; only its statement matters.
* *Generated values.* A generated name's *value* is pinned by its binding
  equation, not by this check.
* *The opens.* The `open` lines used in both elaborations are read from the
  certificate's header region (the lines before its first command that is not an
  `import` or `open`, after lexing comments, strings and character literals the
  way Lean does), restricted to bare lines. They are ENTIRELY the certificate's
  choice: it can add or drop any of them, and the check does not pin them. Safety
  rests on a measured fact, not on a rule: the pinned libraries contain no
  type-compatible twin of a name the statements use, so no open namespace can
  redirect such a name to a different declaration of the same type .
  That measurement must be repeated on any library bump (StatLean, Mathlib or the
  complement). An extra open can still make a name ambiguous, which Lean reports
  as an error.
* *Import-only routes: the PsiDeriv bridge.* On a route with no
  reference module the `functional_derivative_lean` bridge is route-reported and
  is not bound to the declared statement, so a certificate whose bridge
  declarations are forged can still be VERIFIED, with the headline unchanged.
  The headline, the candidate binding and the derivative equations are checked;
  the bridge is not. This is recorded, not closed.
* *Base imports.* The base is built from the certificate's `import` lines, all
  under the pinned library prefixes. Which pinned modules are loaded is
  therefore the certificate's choice; their content is not.
* *Off this machine.* `scripts/verify_bundle.sh` re-checks the axioms with the
  same driver, but not the reference check. Use the runner (see
  `lean/README.md`) to re-check a stored certificate's preludes.

### Declared binary support is a stated hypothesis, not a trusted step

For a specification that declares two levels (`treatment_levels` / `indicator_levels`), the
core contrast certificate carries two hypotheses about the law, `hbin` (the treatment takes one
of its two declared levels, P-almost surely) and `hcompl` (the two registered propensities
sum to one, P-almost surely). They narrow the theorem (it holds for laws satisfying them,
which is what the declaration says) and they are listed in the certificate's assumptions and
in the report. They are neither checked by AutoEIF nor used by any trusted step: the rewrite
of a complement-form candidate to the canonical one is proved in Lean. For the MAR route the
binary support is a theorem (the indicator is `Bool`-valued). The end-to-end certificate has no
hypothesis about the support. A specification without the
declaration is unchanged, byte for byte.

## Core scope and the target-derivative certificate

**CORE SCOPE** — must hold for the ordinary formal verdict:

* the trust chain: typed witness re-elaborated outside the artifact, kernel
  replay of every declaration the module introduced, kernel axiom collection
  over every declaration with the headline and the witness additionally
  required to be present (see "The scope of the collection" above for the two
  qualifications that sentence carries), exact declaration matching,
  forged-output and `#eval` refusal, manifest evidence re-derived by the
  verifier, candidate-hash provenance plus the route-supplied structural
  candidate binding where a route has one, the declared statement elaborated
  independently in a reference environment of the pinned libraries and the
  repository preludes compiled separately, and every non-library constant it
  reaches the same declaration in the certificate (see "Inlined preludes: the
  reference environment is the trust anchor" above), route non-vacuity,
  adversarial tests paired
  with accepted controls;
* candidate representation on T, relative to the compiled derivative;
* candidate membership / projection, including refusal of singular Gram
  matrices rather than division by zero;
* **model → tangent-space connection** for every supported restricted model,
  stated at its true level (`PROVED` / `STRUCTURAL` / `DECLARED`);
* the conditional-expectation lemmas that *define* tangent structure —
  conditional-mean-zero subspaces, orthogonality by conditioning, block
  telescoping, known-factor exclusion — because those are semiparametric facts,
  not calculus;
* correct binding of coordinates, response events, nuisance meanings and arm
  levels in the Lean term, and correct composition of contrasts;
* reproducibility: the toolchain checked against `lean --version` before the
  compiler is used; the StatLean and Mathlib revisions **recorded** rather than
  authenticated (nothing verifies the `.olean` bytes on the search path — the
  import allow-list checks module-name prefixes, not provenance); commit-stamped
  shards, portable installation, bundles that re-check without the checkout.

**TARGET-DERIVATIVE CERTIFICATE** — requested by default in the CLI, not required for the
core verdict:

* Lean proofs that DΨ is the derivative of Ψ along a named path class
  (`PsiDeriv.lean`, `psiFun`, the bridge theorems); the product / sum / ratio
  derivative compositions; the tower-property derivative for iterated means;
  the conditional-expectation *derivative* rule. These populate
  `functional_derivative_lean`. (The MAR library adapter has no such proof: the
  transfer from StatLean's clipped functional is not formalised, so that route
  reports `NONE`; the MAR mean's end-to-end certificate comes from
  `expression_target_derivative_full_tangent`.) They also serve as
  regression checks on the CAS layer and as reusable StatLean results.
* The passage from those affine-path derivatives to StatLean's selected-path
  pathwise differentiability (`BoundedScorePath.lean`). With
  `prove_target_derivative=True` (the CLI default) this makes the certificate end
  to end **relative to the bounded-score affine paths** for the kinds it covers
  (`PROVED_BOUNDED_SCORE_PATH_CLASS`, above; the 15 basic cases and further `expression` programs). It is not
  required for the core verdict: the core decision does not read it, and a
  fallback keeps the core certificate and its exit code.
* the joined theorem requested by `--prove-target-derivative` (on by default in the CLI;
  above): the candidate's certification and the target's derivative along
  bounded-score affine paths in one statement-bound headline, with fallback to
  the core certificate where the joined route does not apply.

The test that separates the two: *is this lemma needed to verify the downstream
EIF / tangent / projection claim, or only to independently re-derive DΨ?* Only
the former is core.

## Out of scope of the core claim

Downstream estimator asymptotics — the CLT for the one-step / cross-fitted
estimator, nuisance-rate conditions, cross-fitting theory, variance consistency
— are **not** part of the core guarantee. The core claim is *verified EIF
construction and certification*, not *formally verified asymptotically
efficient estimator*. The generated estimator code is a convenience bound to the
certified candidate by hash; its statistical properties are not part of the claim.

## Why the core certificate starts at DΨ

The semiparametric step — that a candidate represents a derivative on a tangent
space and lies in it — is short to state, is what StatLean was built to check,
and is where a wrong answer is not visible to a numerical simulation. The
derivative step is calculus: it is exercised by every case in the corpus and
can be falsified numerically along model-valid paths. Re-deriving it inside the
proof assistant duplicates the computer algebra. For the cases that get an
end-to-end certificate, Lean also proves the derivative step, from the input
functional Ψ, relative to the bounded-score affine paths.
