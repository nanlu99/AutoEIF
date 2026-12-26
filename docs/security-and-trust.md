# Security and trust

This page states what AutoEIF establishes, what it does not, and which
components each claim depends on.

## The trusted boundary

```
AutoEIF's symbolic engine       PROPOSES a candidate
autoeif.numeric                 tries to REFUTE it, exactly, on discrete laws
autoeif.numeric_continuous      tries to REFUTE it, numerically, on continuous laws
the Lean kernel + StatLean          PROVES the formal claim
autoeif.report                  STATES which of those happened
```

**No LLM decides acceptance.** By default no model takes part: derivation,
numerical verification, Lean generation, kernel checking and reporting are all
deterministic programs. When assistance is turned on, a model may propose a
candidate, a proof body or (`lean-assist`) a statement; acceptance rests on the
Lean kernel and the runner audit, and you confirm a model-written statement (see
[trust levels](trust-model.md#trust-levels-of-a-positive-result)).

The symbolic derivative Ψ→DΨ is a formal calculation whose result is checked by
independent numerical falsification and by AutoEIF's regression and mutation
test suites; the Lean representer / EIF certificate starts from it and does not
check it. In the core certificate Lean certifies downstream of the compiled derivative; where the
end-to-end certificate is obtained (requested by default in the CLI; the 15 basic cases,
further `expression` programs, and the proof-task cases once a proof is accepted) Lean also proves the
derivative step along the bounded affine score paths. Where the end-to-end
certificate is requested and not obtained, the report says "requested, NOT obtained" with the
reason and the step is not proved in Lean — see [trust-model.md](trust-model.md),
the canonical statement.

For a `FORMALLY_VERIFIED` result, the result rests on:

1. the **Lean 4 kernel**. The toolchain pin is `leanprover/lean4:v4.29.1`, and
   this one *is* checked: `runner.toolchain_matches` asks `lean --version` and
   refuses to certify on a mismatch;
2. **Mathlib** and **StatLean** — the revisions are *recorded*, not
   authenticated. See "What `pinned` does and does not establish" below before
   relying on that line;
3. the **symbolic compiler** that produces DΨ from the declared Ψ — the
   Gâteaux engine, the sifter, the refolder and the identity passes — **unless
   an end-to-end certificate was obtained** for the run (the report's
   `functional_derivative_lean` row says so). Without it this step is a formal
   symbolic calculation that Lean does not prove: the core certificate starts at
   the compiled derivative, and the numerical sections of a report are the
   independent attempt to falsify it. With it, the step is proved relative to
   the bounded affine score paths and what remains is the statement of that
   theorem (point 5);
4. on the template routes, the SymPy comparison that binds the template
   representer to the compiled derivative ([trust model](trust-model.md),
   "Derivative-binding comparison"; see "Where the formal boundary
   actually falls" below);
5. the claim that the Lean *statement* says what you think it says.

In the core certificate Lean begins at the compiled derivative, so where no
end-to-end certificate is obtained an error upstream of it (SymPy, the Gâteaux
engine, the sifter, the refolder, the identity passes) is caught by the
numerical layers and the mutation tests, not by the kernel; where one is
obtained, the kernel also proves that step along the bounded affine score
paths.

Point 5 is why the report prints the full theorem statement and the PDF embeds
the entire generated proof: the kernel checks a proof of the stated
proposition, and whether that is the intended proposition is not something the
kernel checks.

### What `pinned` does and does not establish

The word "pinned" is used throughout this repository with the following
meaning:

| claim | established how |
|---|---|
| the Lean binary is the pinned version | **checked** — `lean --version` against `LEAN_TOOLCHAIN`, before compilation, refusing on mismatch |
| the StatLean requested revision | **recorded** — `config.STATLEAN_REV` is the requested pin recorded in the result and manifest fields. `LeanConfig.source_provenance()` / `describe()` separately measure a configured source checkout and distinguish clean matching, dirty, differing, and unmeasured states; source observations do not authenticate compiled libraries. |
| the Mathlib revision | **recorded**; checked once, by `scripts/setup_lean.sh` against StatLean's `lake-manifest.json` when it builds the environment, and by nothing at certification or re-check time, including `verify_bundle.sh` |
| the `.olean` bytes actually loaded | **not established.** Search paths are configured; normalizing their paths does not authenticate their contents. `AuditDriver.importAllowed` constrains module names, not which bytes answered to them. `LeanConfig.describe()` explicitly reports `compiled_dependencies_authenticated=False`. |
| the StatLean `Core/` sources match the pin | **measured once, by hand.** `lean/scripts/cmp_core.sh` diffs the source files of the prebuilt checkout (`AUTOEIF_LEAN_PREBUILT`) against a clean source checkout at the pinned revision (`AUTOEIF_STATLEAN_SRC`); the modules that matched are frozen into `config.VERIFIED_IDENTICAL_MODULES`. It is not re-run per certificate, it compares sources rather than the compiled oleans, and it covers twelve StatLean files (nine `Core` modules and three `Examples/MARMean` modules), of which the eight `Core` modules in that list matched — nothing from Mathlib |

Off-machine, `scripts/verify_bundle.sh` closes part of this: it compares
`lean --version` against the manifest's toolchain, and compares a StatLean
*source* checkout's `HEAD` against the recorded revision **when you point it at
one** with `AUTOEIF_STATLEAN_SRC`. Without that variable it prints, in those
words, that the revision was not audited, and continues. A configured source
must be a clean checkout root at the recorded revision. It never authenticates
Mathlib or the loaded `.olean` bytes. Supplied `LEAN_PATH` entries are resolved
to existing absolute directories before changing cwd, not authenticated.

So a sentence like "re-checked against the pinned StatLean" should be read as
"re-checked in a Lean environment this run was *configured* to be the pinned
one". That is provenance — it says what to reconstruct to reproduce the result —
and not an authentication of the dependency tree.

## What `FORMALLY_VERIFIED` means

It means: a Lean file, generated from the canonical IR of the candidate shown in
the report, was accepted by the Lean kernel, and the axioms its main theorem
rests on are only `propext`, `Classical.choice`, and `Quot.sound` — Lean's
standard axioms — with no `sorryAx`.

Those axioms are read **out of the compiled module** by `lean/audit/AuditDriver.lean`,
which loads it with `importModules` and walks `Lean.collectAxioms`. They are not
read from the certificate's own `#print axioms` output: a file that redefines
that command prints whatever it likes, and a second file that imports the
certificate inherits the redefinition. The certificate's printed audit is still
parsed, and a disagreement with the kernel is itself a failure. An audit that
cannot be performed — missing driver, timeout, error — is a rejection, never a
pass.

The kernel is asked for the axiom set of **every declaration the module
introduces**, and the allow-list is applied to all of them; every declaration is
separately kernel-*replayed* (`addDeclCore … (doCheck := true)`). It fails
closed both ways: the headline theorem and its typed witness are *required* to
be reported and their absence is a rejection, and a `collectAxioms` failure on
any other declaration is an `ERROR` and a non-zero exit rather than a silent
pass. The certificate's own `#print axioms` lines are held to the same
allow-list but are the artifact's own output, not evidence.

The theorem is StatLean's `Pathwise.IsEfficientInfluenceFunction P T dψ φ`,
whose content is the usual characterisation: `φ ∈ L²₀(P)`, `⟪φ, g⟫ = dψ(g)` for
every `g ∈ T`, and `φ ∈ T`.

Whether the EIF of your declared estimand was proved is recorded in the
certificate's proof scope, below.

### Where the formal boundary actually falls

**A kernel-accepted certificate is a proof about `dψ` and `T`, not by itself a
proof that the candidate is the EIF of the estimand you declared.** The theorem is about `dψ` and `T`;
whether those are the derivative and tangent space of *your* Ψ and *your* model
is a separate question, and routes answer different amounts of it. A theorem can
compile with a clean axiom list and still concern the wrong functional.

On several routes the generated theorem defines the derivative as `⟪h, ·⟫` and
proves that the candidate represents **that**. On the template routes `h` comes
from `representer_for` — ordinary Python, not verified. So the step *"`h` is the
Riesz representer of the declared estimand"* is **outside** the formal boundary.

Substituting the representer of a different functional still produces a
certificate the Lean kernel accepts. The run does not certify it: the
retained-derivative binding compares the template with the compiled derivative
and refuses a mismatch (`retained_derivative_binding = REFUSED`), and the
numerical layer, which computes `Ψ` directly from the spec and tests the von
Mises identity, rejects such a candidate as well; a Lean pass against a
numerical failure is escalated to `INCONSISTENT_VERIFICATION_RESULTS`.

That the compiled derivative itself is the derivative of the declared Ψ is
outside the core certificate: there the defence is **numerical, not formal**,
and the numerical sections of a report are part of the evidence for the result.

### The proof scope: which links actually hold

Every certificate carries a machine-readable **proof scope** (`src/autoeif/formal/scope.py`) recording, on
several independent dimensions, how much of the required chain

```
declared Ψ and model M
  → Lean definition of Ψ as a function of the measure
  → model-valid pathwise derivative dψ on the model's tangent space T
  → candidate represents dψ on T
  → candidate lies in T (and in L²₀(P))
  → candidate is the EIF
```

was actually established. The dimension names and their values are defined in
`scope.py` under a `SCOPE_CONTRACT_VERSION` and are deliberately not copied
into this page, so that it cannot go stale. They are not collapsed into a single score,
because collapsing them is precisely how a partial result turns into a total
claim. One derived decision is the single place the question "may we say the
declared estimand's EIF was proved?" is answered, and every interface calls it
instead of re-deriving the rule.

The measured per-route breakdown is published rather than written — the
[capability page](capability.md)'s table and scoped counts, regenerated by
`scripts/capability_table.py --write-docs`, and per case in
[example-outputs.md](example-outputs.md). [formal-verification.md](formal-verification.md#proof-routes)
lists the route inventory, and the code is the source of truth. The shape of the
gap is this: some routes define `dψ` from the declared Ψ inside Lean and others define
it from a Python-supplied representer, and `representer_full_tangent` reaches an
intermediate position for the kinds in `functional_codegen.COVERED_KINDS` (the
linear kinds, the moment polynomials, the two ratio kinds and `iterated_mean`),
where Ψ is defined in Lean from the specification and its derivative proved — but only
along **bounded affine paths**, not over every model-valid path.

Two further facts about the mechanism itself, since it is part of the trusted
reporting path:

* **The kernel overrides the route's claim.** A scope is what a route *intends*
  to prove. `pipeline.run` resolves it with
  `declared_scope.resolved(kernel_status=formal.status, ...)`; on anything but
  `VERIFIED` every link below the bare existence of a Lean definition
  collapses. A route cannot keep advertising a proof the kernel rejected.
* **The derived Boolean cannot be asserted from outside; the dimensions can.**
  `ProofScope.from_dict` ignores any
  `certified_eif_relative_to_compiled_derivative` in the payload and recomputes
  it, but it recomputes it *from the dimensions supplied*, so a hand-written
  payload that names the strongest value in every row still gets a certified
  Boolean back. A scope payload is reported metadata, not evidence: trust comes
  from resolving it in-process against a real run, or from re-deriving the
  evidence with `scripts/verify_bundle.sh`. A contract-version mismatch is
  refused rather than reinterpreted, and `scope.require` makes a missing or
  malformed scope a hard reporting failure, so a verdict is never printed
  without a statement of what it covers. Route defaults are the weakest values,
  so a dimension a route forgets to declare reads as its weakest value
  (`UNVERIFIED`, `FAIL`, `NONE` or `False`), never as proved.

### Scope of the statement

* **Declared estimand and model.** The statement is about the estimand and
  model you declared, not about your data.
* **Model-specific.** Certifying `Var(Y)` on a nonparametric model says nothing
  about `Var(Y)` on a restricted one. Restricting the tangent space enlarges the
  set of influence functions and shrinks the efficiency bound.
* **Regularity assumptions.** Square-integrability, kernel integrability, and
  positivity are *hypotheses* of the generated theorem. They are listed in every
  report under "Analytic side condition taken as a hypothesis". They constrain
  the model, never the candidate.
* **No estimator guarantee.** Consistency and asymptotic normality of a
  one-step or DML estimator need rates on the nuisance estimators and
  cross-fitting, none of which is verified here.

## What a numerical PASS means

That two independent falsification attempts failed. This is numerical evidence; the Lean certificate is the proof.

The verdict is `NUMERICALLY_VERIFIED_ONLY`, and the reporting layer never
renders it with the words "verified" or "proved" unqualified. A test asserts
that the numerical columns of the capability table never contain the string
`VERIFIED`.

## Anti-self-certification rules

Each rule prevents the system from certifying itself.

**1. A proof route's applicability is a property of the estimand family and the
model — never of the candidate.** A route does not check
`candidate == h − E[h]` in Python before generating a proof: that would make Python
the arbiter of candidate correctness and silently weaken the mutation tests, because
wrong candidates would be declined rather than *disproved*.

**2. The derivative is constructed from the estimand, never from the
candidate.** Defining `dψ := ⟪φ, ·⟫` would make the theorem vacuously true. The
representer route builds `dψ(g) = ∫ h·g dP` from the estimand's Riesz
representer and then *proves* the candidate equals `h − ∫h`.

**3. Generated proofs may not assume the conclusion.**
`autoeif.assumptions.check_not_circular` scans the assumption metadata, and
`autoeif.formal.runner` independently scans the generated Lean source for
`sorry`, `admit`, bespoke `axiom` declarations, and circular hypotheses. An
artifact containing any of them is `REJECTED`, not merely un-verified.

*Limit:* this check is syntactic. A regex cannot prove that an assumption
fails to entail the conclusion. The real protection is rule 1 and rule 2.

**4. Generated auxiliary lemmas may not mention the candidate.** The
integral-linearity lemmas (`autoeif.formal.integral_linearity`) are statements
about the representer only; a test asserts the string `candidate` never appears
in their generated Lean code.

**5. Disagreement is a fault.** If
Lean proves a candidate and a numerical layer refutes it, the verdict is
`INCONSISTENT_VERIFICATION_RESULTS`, not `FORMALLY_VERIFIED`. When the numerical
layer could not run at all, nothing contradicts the proof, but nothing
corroborates it either: an uncorroborated proof is not reported clean. It is
withheld as `REQUIRED_CHECKS_INCOMPLETE` (CLI exit 24), which is deliberately
distinct from the inconsistency verdict.

**6. A stale certificate is rejected.** `report_pdf.audit_certificate` raises
`CertificateMismatch` if the artifact is missing, its hash does not match what
was checked, the displayed proof differs from the compiled one, the axiom list
is absent, or `sorryAx` appears.

## Input safety

`autoeif.spec` never calls `eval`, `exec`, or `sympify` on user text. The parser
builds only whitelisted nodes from plain data. The `polynomial_moment` grammar
takes *structure* — coefficients and monomial exponents — never expression
strings; a test feeds it `"__import__('os').system"` as a coordinate name and
asserts it is refused as a malformed identifier.

Floats are refused in specs: certification uses exact rational arithmetic, and a
float coefficient would silently introduce rounding into the canonical IR and
its provenance hash.

**Closed binding of named functions in candidate proposals.** A proposed
candidate (`candidate_ir`, from a provider or a user) may use a named nuisance
such as `pi1(Z)` or a marginal density such as `f_Y(q)` only by *reference* to a
row of the task's `registered_functions` table (task schema
`autoeif_candidate_task_v2`, raw replay record version 3). AutoEIF builds
that table itself, from the retained derivative and its own registrations for
the problem (declared nuisances with their structural definition key, recorded
density bindings, declared fixed objects; the registration is re-derived and
must reproduce the baseline's dependency-contract hash). Each row carries the
SHA-256 of its displayed definition record (which includes the source-spec
hash) and the exact argument lists AutoEIF uses, and `task_sha256` covers
the table. That hash ties a row to its problem; it is not a semantic identity
of the function, and replay across tasks is stopped by the task hash check
(`TASK_SHA256_MISMATCH`). A reference decodes to the ordinary `Nuisance` /
`Density` IR node only if the name is registered, the quoted
`definition_sha256` equals the row's, and the arguments equal one of the row's
argument lists; otherwise the proposal is refused as `MODEL_BINDING_ERROR`
(`UNREGISTERED_NUISANCE`, `NUISANCE_DEFINITION_HASH_MISMATCH`,
`NUISANCE_ARGUMENTS_MISMATCH` and the `DENSITY` analogues). The record format has
no field that could define, redefine or re-type a function, and a task without
such nodes keeps the version-1 format and its exact bytes. Downstream checks
read the decoded node exactly as they read AutoEIF's own, so a proposal can
only reuse AutoEIF's functions at AutoEIF's own arguments
(`ir.FunctionRegistry`, `proposal_registry.kernel_function_registry`).

## External dependencies are read-only

StatLean, Mathlib, Lean toolchains, and prebuilt `.olean` trees are treated as
strictly read-only. AutoEIF compiles with `lean` plus an explicit `LEAN_PATH`
and **never** runs `lake` against a shared tree — `lake` treats
`.lake/packages` as disposable and will try to delete and re-clone Mathlib.
`scripts/bootstrap.sh` does not touch them either.

## Environment switches

The principal formal-environment switches are listed here. The containment
switches change what a run is allowed to do; the path settings do not upgrade
the assurance of a result. Maintainer setup scripts also accept
`AUTOEIF_PYTHON` (doctor interpreter, default: the repository's `.venv/bin/python` if present, else `python3` on PATH) and
`AUTOEIF_UV` (bootstrap uv executable).

| Variable | Default | Effect |
|---|---|---|
| `AUTOEIF_ALLOW_UNCONTAINED` | unset | **Operator opt-out.** Set to `1` to compile a certificate on a host that cannot provide a sandbox. The run proceeds, and every result records `contained=False` and every report says so. The flag can degrade a run; it can never make an uncontained run look contained. |
| `AUTOEIF_DISABLE_CONTAINMENT` | unset | **Security-relevant; maintainer and test use only.** Set to `1` to disable the boundary *even where it is available*, so a control can demonstrate that the same certificate escapes without it. It is read only through `containment.probe` and is recorded in the mechanism string, so a run made with it cannot pass as contained. Do not set it in ordinary use. |
| `AUTOEIF_LEAN_BIN` | discover `lean` on `PATH`, or unavailable | Directory containing `lean`, not the executable itself. An explicit missing directory does not fall back to another installation; the runner checks the discovered version. |
| `AUTOEIF_LEAN_PREBUILT` | unset; no personal-directory fallback | Existing StatLean checkout whose `.lake` tree contains compiled dependencies. It is read-only. |
| `AUTOEIF_LEAN_LOCAL_BUILD` | checkout-local `lean/build/lib` for the Python configuration | Existing local compiled-module directory, prepended before prebuilt dependencies rather than replacing them. Shell helpers use it when explicitly supplied. |
| `AUTOEIF_LEAN_TIMEOUT_SECONDS` | 900 | Wall-clock limit, in seconds, of one Lean compile and, separately, of one axiom audit, when the caller gives none. A run it stops is reported as not completed, never as a rejection. A value that is not a positive integer leaves the default in force. |
| `AUTOEIF_STATLEAN_SRC` | unset; source unmeasured | Source checkout root. Diagnostic source measurements and explicit source checks do not establish `.olean` provenance. |

Relative configured paths refer to the caller's working directory when the
Python configuration is created, or when a shell helper starts, before any
internal cwd change. No checkout is created or relocated by these settings.
The shell helpers and bundle verifier also accept `LEAN_PATH`; the Python
configuration constructs its search path from the `AUTOEIF_*` roots above.

The containment story itself is in
[`formal/containment.py`](../src/autoeif/formal/containment.py): where the host has
no boundary (`bwrap` with user namespaces on Linux, `sandbox-exec` on macOS) the runner **refuses to compile** unless the
operator opts out. A degraded run is allowed; a silently degraded run is not.

## Reproducing a verdict yourself

Do not take the report's word for it:

```bash
autoeif derive-report --spec <your-spec>.json --bundle --out-dir out/
cat out/REPRODUCE.md
```

The bundle contains the spec, the canonical IR, the candidate, the exact
`certificate.lean` that was checked, its axiom list, and the manifest of hashes.
`lean/README.md` documents how to re-check the certificate by hand with a
StatLean checkout at the recorded revision — which is the only check that does
not require trusting anything AutoEIF wrote in Python. It does require trusting
that the checkout and olean tree in front of you really are that revision;
supply `AUTOEIF_STATLEAN_SRC` so the verifier can at least compare the source
`HEAD` against the record.
