# Reproducing a formal result

This page is the contract for reproducing a verdict: the exact pinned
dependencies, the exact commands, and what each outcome licenses you to say.

Two things are reproducible here, and they are different:

| | What it re-establishes | Needs |
|---|---|---|
| **Re-check a certificate** | the Lean kernel still accepts *this* theorem about *this* candidate | the bundle, `lean`, a StatLean tree at the recorded revision |
| **Re-measure the evaluation** | the published counts are what the pipeline does on this tree | the repository and its Python environment |

Re-checking a certificate is the one that matters, because it needs nothing from
AutoEIF. Re-measuring tells you the documentation is current; it does not
independently confirm anything.

---

## 1. Pinned dependencies

Every generated certificate **records** exactly these, in the report and in each
bundle's `manifest.json`, and is compiled in an environment configured to supply
them. Recorded is distinct from authenticated: "The correspondence being
relied on, and where it stops", below, says which of these lines is checked
against the tree in front of you and which is not.

| Component | Pin |
|---|---|
| StatLean | `0e16c01ad98bfc76110491598c334ce8aec273ee` |
| Lean toolchain | `leanprover/lean4:v4.29.1` |
| mathlib | `5e932f97dd25` |

The remaining Lake dependencies (`batteries`, `aesop`, `Qq`, `proofwidgets`,
`importGraph`, `plausible`, `LeanSearchClient`, `Cli`) come from StatLean's
pinned `lake-manifest.json` at that revision.

To build exactly this environment into a directory you own:

```bash
bash scripts/setup_lean.sh "$HOME/autoeif-lean"   # verifies every pin above
source "$HOME/autoeif-lean/env.sh"                 # sets AUTOEIF_LEAN_BIN, _PREBUILT, _LOCAL_BUILD, AUTOEIF_STATLEAN_SRC
```

It writes `autoeif-lean-manifest.json` (toolchain, StatLean SHA, Mathlib and
package revisions, hash of the olean inventory) next to the build. Lake runs
only inside the tree it created.

**Never run `lake` against a shared or read-only dependency tree.** Lake treats
`.lake/packages` as project-managed and disposable; pointed at a checkout it does
not own it detects a manifest URL mismatch and attempts to delete and re-clone
mathlib. Compile with `lean` and an explicit `LEAN_PATH` — which is all
`verify_bundle.sh` ever does, and it is why that script will not disturb the
dependency tree.

That is not a containment claim by itself. The script does compile the
certificate, and elaborating a Lean file runs tactics that can perform IO. So
the script runs its compile and its audit inside a bubblewrap user-namespace
boundary -- only `/usr`, `/etc`, the toolchain, the `LEAN_PATH` entries and one
scratch directory exist inside, read-only except the scratch -- and it REFUSES
to run them unboxed unless you set `AUTOEIF_ALLOW_UNCONTAINED=1`. The boxed path
needs `bwrap` and unprivileged user namespaces on Linux; on macOS it is a
`sandbox-exec` profile with the same limits. The script prints which path it took.

### The correspondence being relied on, and where it stops

Recording a pin is weaker evidence than checking it, and most of the table above
is **recorded**. Be exact about which parts are not:

* **Checked, every run.** `runner.toolchain_matches` asks `lean --version`
  before the compiler is used and refuses to certify on a mismatch;
  `verify_bundle.sh` does the same against the manifest's toolchain. This one is
  a fact about the binary in front of you.
* **Checked, when you supply the tree.** `verify_bundle.sh` compares a StatLean
  *source* checkout's `HEAD` against the recorded revision when
  `AUTOEIF_STATLEAN_SRC` points at one. Without that variable it reports the
  revision as **not audited**, in those words, and continues.
* **Measured once, by hand, and frozen.** `lean/scripts/cmp_core.sh` diffs the
  StatLean `Core/` modules generated certificates import — `Hilbert`,
  `CandidateIF`, `Pathwise`, `EIF`, `QMDPath`, `MassMethod`, `TangentAbstract`,
  `LinearFunctional` — in the prebuilt checkout against a pinned source
  checkout. That measurement is what licenses compiling against *prebuilt*
  oleans, and its result is frozen into `config.VERIFIED_IDENTICAL_MODULES`. It
  is a shell script that reads the two trees from `AUTOEIF_STATLEAN_SRC` and
  `AUTOEIF_LEAN_PREBUILT` and requires the source checkout to be clean at the
  pinned StatLean revision: it is not re-run per certificate, it compares
  **sources rather than the compiled oleans**, and it covers twelve StatLean
  files (nine `Core` modules and three `Examples/MARMean` modules) and nothing
  from Mathlib. The eight modules above matched; `Examples/MARMean/*` and
  `Core/BoundedLinearFunctional.lean` did **not** match, and are built from the
  pinned source into a repository-local olean directory.
* **Not established at all.** The Mathlib revision is checked once, by
  `scripts/setup_lean.sh` against StatLean's `lake-manifest.json` when it builds
  the environment; nothing checks it at certification or re-check time. The `.olean` bytes actually loaded are not authenticated: `LEAN_PATH`
  is assembled from configured directories, or taken verbatim when you set it,
  and the auditor's import allow-list admits a module because its name begins
  with `StatLean`, `Mathlib` or `Init` — a constraint on which *modules* may be
  loaded, not on which *bytes* answered to those names.

Read "checked against the pinned StatLean" throughout this repository as
"checked in a Lean environment that was *configured* to be the pinned one, with
the compiler version verified". That is the provenance needed to
reconstruct the run; it is not an authentication of the dependency tree.

---

## 2. Re-check a bundle

A bundle carries the certificate, the hashes, the manifest, and the checking
script, and its recorded command runs from the bundle directory rather than from
a checkout. Generated certificates inline the `AutoEIF.PsiDeriv` prelude they
depend on, so every `import` line names a pinned StatLean or Mathlib module — a
property `tests/test_bundle.py::test_the_certificate_imports_nothing_from_the_checkout`
enforces on every generated certificate rather than leaving it to habit.

That is not the same as "every bundle re-checks anywhere". Some certificates
import StatLean modules whose *prebuilt* oleans are not audited against the pin,
and those need a pinned-source build the bundle does not ship. Which case you
have is recorded in the bundle and printed before anything is compiled — see
"Which bundles need `AUTOEIF_LEAN_LOCAL_BUILD`" below, with the measurement.

```bash
cd /path/to/bundle
bash verify_bundle.sh .
```

A real run, abridged, on a bundle written by
`autoeif derive-report --spec examples/specs/nonparametric_mean.json --bundle
--out-dir <dir>` to a directory outside the repository, against the pinned
toolchain and a prebuilt StatLean tree (`AUTOEIF_LEAN_BIN`,
`AUTOEIF_LEAN_PREBUILT`, `AUTOEIF_STATLEAN_SRC`, `AUTOEIF_LEAN_LOCAL_BUILD` set
as in the next block), under `bwrap`; it exited `0`:

```text
=== What this bundle REPORTS ==============================
  (everything in this block is read out of manifest.json and is not
   evidence; the checks below are what this script establishes itself)
  estimand : Ψ(P) = E_P[Y]
  model    : nonparametric model on observation (Y); T = L²₀(P) (full; …)
  verdict  : FORMALLY_VERIFIED
  theorem  : AutoEIF.Generated.autoeif_certificate
  route    : representer_full_tangent
  pins     : StatLean 0e16c01… / leanprover/lean4:v4.29.1 / mathlib 5e932f97dd25
  bindings : candidate_bound=true derivative_bound=true -- REPORTED by manifest.json; …
  scope    : contract 3 (REPORTED by manifest.json, not yet checked)
             …
  claims a certified EIF relative to the COMPILED derivative: true

=== 1. Bundle integrity ===================================
  OK  11 file(s) match SHA256SUMS
  OK  certificate.lean matches its recorded SHA-256
  OK  candidate hash appears in certificate.lean
=== 2. Source lint: the certificate grants itself nothing ==
  OK  no sorry, admit, bespoke axiom, native_decide, or #eval
=== 3. Pinned environment =================================
  OK  toolchain matches the pin (leanprover/lean4:v4.29.1)
  OK  StatLean source is clean at the pinned revision
      This source check does not authenticate any compiled .olean bytes.
  OK  every StatLean module imported is audited byte-identical to the
      pin, so the prebuilt oleans suffice
=== 4. Re-running the Lean kernel =========================
  containment for THIS re-check: bwrap
  OK  compiled in 74s with no errors
  headline : 'AutoEIF.Generated.autoeif_certificate' depends on axioms:
             [propext, Classical.choice, Quot.sound]
  OK  all 11 axiom record(s), wrapped lines reassembled, are within
      [propext, Classical.choice, Quot.sound] AS PRINTED BY THE CERTIFICATE
=== 4b. Re-reading the axioms FROM THE KERNEL ==============
  OK  AuditDriver.lean is the pinned auditor (sha256 matches)
  kernel   : Classical.choice propext Quot.sound
  OK  the certificate's printed audit AGREES with the kernel
=== 5. Which proposition was proved =======================
  OK  the typed witness autoeif_certificate_binds_declared_statement is
      declared in certificate.lean and the kernel audited it …
=== 6. Scope: reported, recomputed, and gated =============
  retained-derivative binding reported: BOUND
  recomputed (compiled derivative): true
  recomputed (estimand template, separate interpretation): false
=== RESULT ================================================
PASS: the Lean kernel re-accepted this certificate, from this bundle,
      against the pinned toolchain.

RE-DERIVED HERE: file hashes; compilation under the pinned toolchain; …
REPORTED, NOT VERIFIED HERE: the proof-scope dimensions in manifest.json, …

SCOPE: the reported scope meets the certification rule … WHAT THIS SCRIPT
       DOES NOT CHECK. It does not re-elaborate the two structural
       equations that tie those definitions to the candidate and
       representer AutoEIF displayed …
       Subject to those caveats, Lean certified the candidate as the
       efficient influence function RELATIVE TO the compiled derivative
       and the tangent-space specification. The core certificate starts
       at the compiled derivative: Psi -> DPsi is AutoEIF's symbolic
       calculation, proved in Lean only by the target-derivative
       certificate (requested by default in the CLI) where it was obtained,
       along the bounded affine score paths dP_t = (1 + t g) dP. …
```

The kernel accepted, and the script states what that establishes: the
certificate is relative to the *compiled* derivative, and the two structural
equations binding the certificate's definitions to the displayed candidate are
reported by the manifest, not re-derived by the script. Ψ → DΨ is a formal
symbolic calculation by the compiler. The target-derivative certificate, which
the CLI requests by default, proves it in Lean along bounded affine score paths
where it is obtained, and `functional_derivative_lean` records that. Where it is
requested and not obtained, the report says "requested, NOT obtained" with the reason, and the
step is checked by independent numerical falsification and by AutoEIF's regression and mutation
test suites; the Lean representer certificate starts at the compiled derivative. When the recorded scope
does not meet the certification rule, the `SCOPE:` paragraph says so instead. A
`PASS` is rendered as "this is the EIF of your estimand" only where the scope
says so.

Two lines in section 3 of that transcript deserve reading narrowly. `StatLean
source is clean at the pinned revision` appears only because
`AUTOEIF_STATLEAN_SRC` was set for this run, and compares a *source* checkout;
without the variable the line reads `the revision pin … was NOT audited`.
`every StatLean module imported is audited byte-identical to the pin` is printed
because `PINNED_BUILD_REQUIRED.txt` came out empty, and the bundle derived that
file from `config.VERIFIED_IDENTICAL_MODULES` — the frozen result of the
one-off `cmp_core.sh` *source* diff. Nothing is re-measured here, and neither
line says anything about the `.olean` bytes that were actually loaded, or about
Mathlib.

If the defaults do not match your machine:

```bash
AUTOEIF_LEAN_BIN=/path/to/lean4-v4.29.1/bin \
AUTOEIF_LEAN_PREBUILT=/path/to/Stat-Lean \
AUTOEIF_STATLEAN_SRC=/path/to/Stat-Lean \
AUTOEIF_LEAN_LOCAL_BUILD=/path/to/AutoEIF/lean/build/lib \
  bash verify_bundle.sh .
```

| Variable | Meaning |
|---|---|
| `LEAN_PATH` | used verbatim if already set; nothing is then guessed |
| `AUTOEIF_LEAN_BIN` | directory holding the pinned `lean` binary |
| `AUTOEIF_LEAN_PREBUILT` | StatLean checkout whose `.lake` tree holds built oleans |
| `AUTOEIF_LEAN_LOCAL_BUILD` | extra olean root, searched **first** |
| `AUTOEIF_STATLEAN_SRC` | StatLean *source*; when set, its `HEAD` is audited against the recorded revision. Unset, the revision goes unaudited and the script says so |

### Which bundles need `AUTOEIF_LEAN_LOCAL_BUILD`, and why

Not all bundles are equally portable, and the difference is recorded in the
bundle rather than left to be discovered. `PINNED_BUILD_REQUIRED.txt` lists the
StatLean modules a certificate imports whose **prebuilt** oleans are not audited
byte-identical to the pinned source. If it is empty, the bundle re-checks
against a built StatLean and nothing else. If it is not, those modules must be
compiled from StatLean at the pinned revision into a directory named by
`AUTOEIF_LEAN_LOCAL_BUILD`, which is searched first:

```bash
python lean/scripts/seed_prebuilt.py <module> > /tmp/need.txt
bash lean/scripts/build_pinned.sh $(tr '\n' ' ' < /tmp/need.txt)
# then point AUTOEIF_LEAN_LOCAL_BUILD at lean/build/lib
```

`verify_bundle.sh` prints this as a prerequisite *before* compiling, and repeats
it if the compile fails, because the symptom is otherwise an "unknown
identifier" error deep inside someone else's proof.

Two bundles, written outside the repository and re-checked there with `AUTOEIF_LEAN_LOCAL_BUILD` **unset**, so only a built
StatLean was visible:

| Bundle | Route | StatLean imports | `PINNED_BUILD_REQUIRED.txt` | Outcome |
|---|---|---|---|---|
| `mean` | `representer_full_tangent` | `…Core.EIF` | empty | **PASS**; every axiom line within `[propext, Classical.choice, Quot.sound]` |
| `mar_mean` | `mar_mean_library_adapter` | `…Examples.MARMean.EIF` | 1 module | **FAILED** — `marObservedTangent`, `marMeanBounded_pathwise`, `marObsMeasure` unknown; the prebuilt `MARMean` oleans predate the pin |

The `mar_mean` row is a portability failure, not a proof failure: the same
bundle passed when `AUTOEIF_LEAN_LOCAL_BUILD` pointed at a
pinned-source build of those modules. What is missing is the build, not the
theorem.

The `mean` bundle is the interesting one: it needs nothing from this repository,
and it carries the inlined `AutoEIF.PsiDeriv` prelude that the linear routes
depend on. This is the self-contained property.

The `mar_mean` bundle shows an open gap: a bundle whose certificate imports a non-audited StatLean module cannot be
re-checked without a pinned-source build that the bundle does not ship. Shipping
that subset would mean shipping **source plus a build step**, not oleans, which
are toolchain- and dependency-hash-specific and are weaker evidence than the
source they came from. The bundle states this up front.

### What the script does

1. reads the claim out of `manifest.json` and prints it, including whether the
   certificate closes the chain to the **declared** estimand;
2. `sha256sum -c SHA256SUMS` over every file in the bundle (macOS: `shasum -a 256 -c SHA256SUMS`);
3. re-hashes `certificate.lean` against the manifest, and greps for the
   candidate's SHA-256 inside the Lean source. Note what that second check is
   worth: the hash sits in a **comment**, so the kernel never reads it. Its
   absence is conclusive; its presence shows that this file was emitted for
   this candidate, not that the checked term renders it. What binds the term is
   the route-supplied structural `candidate_binding` re-elaborated by the
   driver, which is per route and not implied by the hash;
4. rejects `sorry`, `admit`, a bespoke `axiom`, or `native_decide` in the source;
5. checks the toolchain pin against `lean --version`, and the StatLean
   revision when a source tree is supplied — it never checks the Mathlib
   revision, and it never authenticates the oleans on `LEAN_PATH`;
6. compiles the certificate **as a module** and requires a clean build with no
   `sorryAx`, and no axiom beyond `propext`, `Classical.choice`, `Quot.sound` —
   on **every** `#print axioms` line, with the line for the theorem the manifest
   names present among them;
7. then asks the **kernel** the same question, by running `AuditDriver.lean`
   against the module it just built, and requires the two answers to agree. The
   driver replays every declaration the module introduced through the kernel,
   re-elaborates the declared statement outside the artifact, and reports
   `collectAxioms` for every declaration — the ones named on its command line
   (the headline theorem and, when the manifest records one, the typed witness)
   and then all the rest. Reports for the named ones are required, and a
   `collectAxioms` failure on any declaration is an `ERROR` and a non-zero
   exit — never a silent omission;
8. checks that the typed witness (`<theorem>_binds_declared_statement`) is
   declared in the certificate and was audited by the kernel, so the headline
   theorem provably has the type the route declared (whether that type is the
   right statement for `spec.json` is not re-derivable here);
9. recomputes the certification Booleans
   (`certified_eif_relative_to_compiled_derivative`, and the separately named
   `certified_eif_relative_to_estimand_template`) from the manifest's own scope
   dimensions and retained-derivative binding, and fails if the manifest or its
   nested scope claims more than its dimensions support. A bundle recorded under
   a scope contract other than the one the script understands (3) has its scope
   printed verbatim and not reinterpreted.

Step 7 is the one that makes step 6 worth anything. `#print axioms` output is
produced *by* the file being examined, so on its own it is a claim, not
evidence: a certificate that redefines the command prints whatever it likes, and
a second file that *imports* the certificate inherits the redefinition, because
importing an artifact makes its elaborator extensions active while the importing
file is elaborated. `AuditDriver.lean` never imports the certificate — it loads
the compiled module with `importModules` and walks `Lean.collectAxioms`.

Step 6 is kept alongside it so there is something to disagree with. A
certificate that misreports its own axioms then fails on the *mismatch*, which
names the problem precisely, rather than being quietly overruled. A bundle that
ships no `AuditDriver.lean` cannot be checked this way at all: the script exits
3 (cannot verify) rather than 1 (failed), and there is no option to continue
without it.

Step 6's plural matters too. A certificate carrying the inlined prelude prints
axioms several times, and the first line belongs to a prelude lemma rather than
to the headline theorem. An audit that reads whichever line comes first is
auditing the wrong statement, which is the same class of error as a theorem that
compiles while saying something else; the manifest records `theorem` so the
right line can be identified rather than guessed.

It never re-derives anything. Re-running AutoEIF would only establish that
AutoEIF agrees with itself.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | the kernel re-accepted the certificate |
| `1` | a check failed — hashes, compilation, axioms, or a forbidden token |
| `2` | usage error |
| `3` | **prerequisites missing** — no pinned `lean`, or no olean search path |
| `4` | the bundle ships no certificate; there is no formal claim to re-check |

`3` is a failure, deliberately, not a skip. A formal job that passes on a machine
with no Lean installed is worse than no formal job: it reports the absence of a
check as the success of one.

### What a `PASS` licenses you to say

What the bundle's recorded proof scope says. The script prints it either way:

* if the scope meets the certification rule
  (`certified_eif_relative_to_compiled_derivative` is `true` in the manifest, and
  the script's own recomputation from the scope dimensions agrees), the kernel
  accepted a proof that the candidate is the efficient influence function
  *relative to the compiled derivative* on the **declared** tangent
  specification — subject to the model, positivity and integrability assumptions
  listed in the report, which remain hypotheses. Ψ → DΨ is a formal symbolic
  calculation by the compiler; Lean proves it where `functional_derivative_lean`
  records an end-to-end proof (`PROVED_BOUNDED_SCORE_PATH_CLASS`,
  `PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL` or `PROVED_DECLARED_MODEL`), and
  otherwise it is checked by independent numerical falsification and by
  AutoEIF's regression and mutation test suites; the Lean representer
  certificate starts at the compiled derivative (see
  [trust-model.md](trust-model.md)). A route whose
  derivative is defined from the estimand template rather than compiled is
  reported separately as `certified_eif_relative_to_estimand_template`;
* otherwise the kernel accepted the theorem *the route stated*, which is weaker.
  `REPRODUCE.md` section 4 in the bundle lists which links of the chain
  (Ψ defined in Lean → its derivative proved → the candidate represents it → T
  connected to the model → the candidate lies in T) are still open.

A numerical pass is never part of this. It is recorded as
`NUMERICALLY_VERIFIED_ONLY` and must never be rendered as "verified" or
"proved". Neither a `PASS` here nor a `FORMALLY_VERIFIED` verdict says anything
about the downstream estimator's consistency, nuisance-rate conditions,
cross-fitting validity, or confidence-interval coverage.

---

## 3. Re-measure the evaluation

The published counts are measured, never maintained by hand.

```bash
# the capability table and its scoped counts (docs/capability.md), in one call
PYTHONPATH=src python scripts/capability_table.py --write-docs

# just the scoped counts, without touching docs/capability.md
PYTHONPATH=src python scripts/capability_table.py --counts

# the results snapshot (results/snapshot/results_snapshot.json): every case,
# every mutant, scoped counts included
PYTHONPATH=src python scripts/results_snapshot.py

# the coverage page (docs/coverage.md), derived from the snapshot and the recorded
# corpus runs; it runs no pipeline and no Lean
PYTHONPATH=src python scripts/coverage_table.py
```

Every row of the capability table and of the snapshot runs the real pipeline,
Lean included, at roughly 40 s per certificate. Both of those scripts shard:
`--only LABEL` measures one case into a shard file and `--merge` assembles them.
A partial merge is **refused** rather than published, because a silently missing
row is a claim about coverage.

### Counts are published scoped

`scripts/results_snapshot.py` defines the evaluation contract. Its rules:

* the two formal questions — *did the kernel accept the theorem the route
  stated* and *does that theorem establish the EIF of the declared estimand* —
  are separate membership lists at every level of the breakdown, and are never
  summed;
* every published integer is the length of a list of instance labels, so a count
  can be audited back to the instances that produced it;
* counts are broken down by input family, estimand kind, statistical model,
  tangent space, proof route, and proof-scope state. One instance is one declared
  estimand on one declared model — not an estimand family, and not a statement
  about every input the grammar accepts;
* `CHAIN_CLOSING_CAPABILITIES` and `CHAIN_CLOSING_ROUTES` pin which proof scopes
  and which routes may enter the stronger column. A measurement that puts
  anything else there makes the capability and snapshot scripts exit non-zero
  instead of writing.

That last rule is the lock against a count growing because a label changed.
Renaming a family, a case, or a route moves nothing, because bucket membership is
decided by the seven recorded proof-scope dimensions. Widening the decision itself
— for instance letting `proved_for_named_path_class` count as a proved
derivative — is caught by the capability pin rather than by the flag that was
just widened. `tests/test_capability_table.py` reproduces both attacks without a
Lean toolchain:

* `test_renaming_a_family_a_case_or_a_route_moves_no_instance`
* `test_widening_the_decision_rule_is_refused_by_the_capability_pin`
* `test_a_new_route_may_not_be_counted_before_it_is_pinned`
* `test_the_pinned_capabilities_are_exactly_the_chain_closing_scopes`
* `test_no_chain_closing_scope_is_declared_outside_the_routes_module`

The pins are meant to be friction. When a route legitimately starts or stops
closing the chain, those tests fail with the old and new sets printed side by
side, and the fix is to check the generated Lean, update the pin, and regenerate
the counts — in one change. A failing pin is the mechanism working, not a flake.

---

## 4. Continuous integration

GitHub's runners have no Lean toolchain and no StatLean oleans, so the
Lean-backed tests **skip** there. `pytest -q -ra` prints the reason for every
skip; the Python-only job therefore does not cover the formal checks.

A formal job must therefore run on a machine or container carrying the pins in
§1, with `AUTOEIF_LEAN_BIN` and `AUTOEIF_LEAN_PREBUILT` set against an
**isolated, owned** dependency tree — never a shared one; `scripts/setup_lean.sh`
builds one. On such a machine,
missing prerequisites are a failing requirement: `verify_bundle.sh` exits `3`,
and the Lean-gated tests must run rather than skip.

A Python-only CI badge does not cover the Lean checks. The two published
counts in [capability.md](capability.md) are the coverage statement.

---

## 5. Experiments and the system version

The experiments under `experiments/` that run the system are scored with the `src/` of this release. Three of them use a hooked copy of `src/`: `spec_validation`, `projection_ablation` and arm C2 of `module_replacement`. Each has a `hook.patch` and a `make_hooked_kernel.sh`; the script copies `src/` to a destination directory, applies the patch to the copy with `patch -p1` and stops if the patch does not apply. The repository is never modified, and each hook is inert unless the experiment switches it on (`spec_validation`: the `_M1_ABLATION` recorder is `None` in every normal run; `projection_ablation`: one early return in `_project_if_needed`, taken only with `AUTOEIF_M3_OFF=1`; `module_replacement` C2: a six-line hook in `pipeline.py` whose global is `None` by default). `tests/test_experiment_hook_patches.py` checks that the three patches apply to the shipped `src/`.

Model replies do not depend on the system, so a new system version needs a new scoring run, not new model calls. Two hosted-model facts are not recoverable from the release: the Codex client version of the gpt-6-luna replies of the module-replacement experiment (the `spec_validation` and `checker_comparison` runs record `codex-cli 0.166.0` in every reply file), and the exact hosted model snapshots (the vendors expose model ids, not snapshots).

## See also

* [`proof-bundles.md`](proof-bundles.md) — what a bundle contains and how the
  three hashes bind together
* [`formal-verification.md`](formal-verification.md) — the proof routes and what
  each one establishes
* [`security-and-trust.md`](security-and-trust.md) — the trust boundary
* [`../lean/README.md`](https://github.com/nanlu99/AutoEIF/blob/main/lean/README.md) — the pinned build, the prebuilt-olean
  audit, and how to build the pinned MARMean subset
* [`experiments/module_replacement/`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/module_replacement/README.md) — the module-replacement
  experiment: harness, frozen prompts, per-attempt data, raw replies of the open-weight models, result tables (seven models)
* [`experiments/spec_validation/`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/spec_validation/README.md), [`experiments/projection_ablation/`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/projection_ablation/README.md), [`experiments/checker_comparison/`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/checker_comparison/README.md) — an LLM in place of M1, what M3's projection contributes, system versus language-model judges
* [`experiments/proof_end_to_end/`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/proof_end_to_end/README.md) — LLM-written end-to-end statements and Lean-verified proofs
* Experiment tables from the shipped per-attempt data (no system run, no Lean, no network): [`experiments/spec_validation/rebuild_tables.py`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/spec_validation/rebuild_tables.py), [`experiments/projection_ablation/compare.py`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/projection_ablation/compare.py), [`experiments/checker_comparison/rebuild_tables.py`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/checker_comparison/rebuild_tables.py), [`experiments/module_replacement/analysis/regenerate_tables.py`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/module_replacement/analysis/regenerate_tables.py); definitions of "wrong delivered", "mismatch flag" and "certificate": [`experiments/module_replacement/README.md`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/module_replacement/README.md), section "Terms"
* [`experiments/module_replacement/c2/controls/`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/module_replacement/c2/controls/README.md) — archived derivative-replacement controls (two runs)
* [`experiments/module_replacement/c3/f04_replies/`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/module_replacement/c3/f04_replies/README.md) — the F04 replies of arm C3 and their classification
* [`examples/matrix_and_adaptive/`](https://github.com/nanlu99/AutoEIF/blob/main/examples/matrix_and_adaptive/README.md) — the two worked examples (matrix 301/6, adaptive 4/27)
* [`benchmarks/regression_suite/`](https://github.com/nanlu99/AutoEIF/blob/main/benchmarks/regression_suite/README.md) — matrix and sampling regression suite
* [`results/target_derivative_proofs/`](https://github.com/nanlu99/AutoEIF/blob/main/results/target_derivative_proofs/README.md) — per-case record and certificate index of the automatic target-derivative proofs
* [`experiments/proof_tasks/`](https://github.com/nanlu99/AutoEIF/blob/main/experiments/proof_tasks/README.md) — the four fixed target-derivative proof tasks (D01, E01, A09, A16)
