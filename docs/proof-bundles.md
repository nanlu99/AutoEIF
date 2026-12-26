# Proof bundles

```bash
autoeif derive-report --spec my_spec.json --out-dir out/ --bundle --pdf
```

A bundle is everything needed to re-check a verdict without rerunning AutoEIF —
and, more importantly, without trusting it.

## Contents

| file | what it is |
|---|---|
| `spec.json` | the exact input, as parsed |
| `canonical_ir.txt` | the candidate's canonical serialisation |
| `candidate.json` | the candidate expression, its LaTeX, and its SHA-256 |
| `certificate.lean` | the exact Lean source that was compiled |
| `axioms.txt` | the `#print axioms` output for the main theorem — what the certificate *said*; `AuditDriver.lean` is what checks it |
| `AuditDriver.lean` | the auditor: replays every declaration through the kernel and reads the axioms out of the compiled module, never from the certificate's own output (the in-process run also uses it to re-elaborate the declared statement outside the artifact; `verify_bundle.sh` does not) |
| `lean_output.txt` | Lean's diagnostics, paths removed, when the kernel rejected the certificate (`PROOF_FAILED`) |
| `estimator.py` | generated NumPy estimator bound to this candidate |
| `estimator_error.txt` | written instead of `estimator.py` when estimator generation failed |
| `report.md` / `report.json` | the full report, human- and machine-readable |
| `report.pdf` / `report.tex` | typeset certificate including the complete proof, and its LaTeX source (with `--pdf`) |
| `theorem.pdf` / `theorem.tex` | the result stated as a theorem, with its proof and an account of what the kernel did and did not check (with `--pdf`, when a LaTeX engine is available) |
| `report_pdf_error.txt` / `theorem_pdf_error.txt` | written instead of the PDF when typesetting failed, including when the engine could not print a character (no PDF that drops characters is kept) |
| `lean/AutoEIFCertificate_<hash>.lean` | the run's own copy of the certificate, byte-identical to `certificate.lean`; present when the run's Lean working directory is inside the bundle directory (as with `derive-report --out-dir`), and the path the report names as the generated artifact |
| `lean/AutoEIFCertificate_<hash>.lean.phases.json` | compile-phase timings of that run, present with the copy above; not covered by `SHA256SUMS` and not evidence |
| `manifest.json` | every file with its hash, plus versions and pins, including `autoeif_commit`, `bundle_layout_version` (the bundle layout, 1; a manifest without it is layout 1) and `scope_contract_version` |
| `REPRODUCE.md` | the commands to re-check it |
| `SHA256SUMS` | the files of the manifest's `files` table, in `sha256sum -c` format: every file in the bundle except `manifest.json`, `REPRODUCE.md` and `SHA256SUMS` itself (`REPRODUCE.md` names any other file found in the directory) |
| `verify_bundle.sh` | the re-checking script itself, so no AutoEIF checkout is needed |
| `PINNED_BUILD_REQUIRED.txt` | a commented header, then one line per StatLean module the certificate imports whose prebuilt `.olean` files are not in the set `lean/scripts/cmp_core.sh` showed byte-identical to the pinned source; those modules must be built from the pinned source first. No module line means the prebuilt files suffice |

`certificate.lean`, `axioms.txt`, `AuditDriver.lean` and
`PINNED_BUILD_REQUIRED.txt` are written only when a Lean certificate exists for
the run. A run where Lean did not run or produced no certificate (for example
`NUMERICALLY_VERIFIED_ONLY` on a host without Lean) ships a bundle without them,
and `verify_bundle.sh` reports `NO CERTIFICATE` and exits `4`.

`autoeif_commit` in `manifest.json` is the commit of the AutoEIF checkout that
wrote the bundle; it ends in `+dirty` when the generating code (`src/`, `lean/`,
`scripts/verify_bundle.sh`, `pyproject.toml`) had uncommitted changes, and it is
`unknown` for an installed package, which carries no git history.

### Withheld runs

When the output gate withholds the candidate (`candidate_withheld`; verdict
`REQUIRED_CHECKS_INCOMPLETE`, CLI exit 24, or a refutation withheld under its own
verdict; see [status-axes.md](status-axes.md)), the bundle is still written, as
a record of the attempt, but it publishes no answer-usable candidate:

* `canonical_ir.txt` holds a one-line placeholder instead of the canonical IR;
* `candidate.json` holds only the `candidate_withheld` record (status, the
  machine-readable `reason_codes`, and the candidate's SHA-256), with no
  expression, LaTeX or IR;
* there is no `certificate.lean` (the certificate defines the withheld
  candidate, so it is never shipped), and therefore no `axioms.txt`,
  `AuditDriver.lean` or `PINNED_BUILD_REQUIRED.txt`, and no `estimator.py`;
* `report.md`, `report.json` and the PDFs are rendered from a publication view
  with the formal artifact path replaced by `[withheld]` and no Lean process
  output; `REPRODUCE.md` states "No candidate is released" and lists the reason
  codes.

The manifest and `SHA256SUMS` still cover every file that was written, so such a
bundle is intact but has nothing for the kernel to re-check. It is not a
verdict about the candidate; an incomplete check is not a refutation. Re-run
from the original request after fixing the cause.

### Bundles of `lean-assist`

`autoeif lean-assist --bundle` writes a bundle in the same layout (`manifest.json` with `bundle_kind` `llm_lean_assist`, `SHA256SUMS`,
`REPRODUCE.md`, `AuditDriver.lean`, `verify_bundle.sh`) for the Lean statement and proof a language model wrote. It ships
`Statement.lean`, `Proof.lean` (when a proof was accepted), `Library.lean` (the frozen library block, with the shipped library
manifest), `verification.out`, `headline-type.txt`, the model's reading and review and the call records instead of `certificate.lean`. It is an LLM-assisted result of AutoEIF, not a deterministic certificate: `verify_bundle.sh` re-checks the hashes, that
`Proof.lean` equals `Statement.lean` outside the lemma block and the proof region, the compile, the axioms of the headline read from
the kernel and the headline's elaborated type, prints that the Lean kernel re-accepted the proof of a statement that a model wrote and
a person confirmed (and that it cannot judge the statement), and reports no proof scope. `manifest.json` has `result_kind`
`llm_assisted`, `statement_authorship` `language_model` and `statement_confirmed_by`. See [lean-assist](lean-assist.md).

## The binding

Three hashes have to agree, and the bundle makes that checkable:

1. **candidate SHA-256** — over the canonical IR. Quoted in the report, the
   JSON, the PDF, and the provenance block *inside* `certificate.lean`.
2. **certificate SHA-256** — over the bytes actually handed to `lean`. This is
   what lets a report prove that the proof it *displays* is the proof that was
   *checked*; regenerating a cosmetically different proof for display would
   change this hash and be caught.
3. **manifest hashes** — over every file in the bundle except `manifest.json`,
   `REPRODUCE.md` and `SHA256SUMS`.

**What hash 1 is worth, precisely.** It lives in `certificate.lean` as a
*comment*, and `verify_bundle.sh` checks it by grepping for that string. The
kernel never reads it. So its absence is conclusive — a certificate carrying no
provenance block is refused — while its presence shows only that this file was
emitted for this candidate. It is **not** a cryptographic binding of the checked
term: a code-generation fault that emitted a different definition while keeping
the comment would pass.

What binds the candidate structurally is a separate, per-route mechanism: where
a route supplies a `candidate_binding`, the externally elaborated statement also
checks `(candidate …).raw = <IR-rendered term> := rfl`. Where it does not, the
dimension is open — and the hash in the header does not tell you which case you
have. Whether a run's candidate was bound this way is recorded per run as
`candidate_bound` (and the derivative binding as `derivative_bound`) in
`report.json` and `manifest.json`.

Hashes 2 and 3 are different in kind: they are over bytes the checker actually
consumed, and they do what they say.

`report_pdf.audit_certificate` re-checks all of this at typeset time and raises
`CertificateMismatch` on a missing artifact, a stale hash, a candidate-hash
mismatch, a displayed proof differing from the compiled one, missing axioms, or
`sorryAx`. A stale certificate does not quietly typeset.

## Re-checking

```bash
cd <bundle> && bash verify_bundle.sh .
```

`verify_bundle.sh` ships inside the bundle and needs no AutoEIF checkout. Exit
`0` means the kernel re-accepted the certificate; exit `3` means a prerequisite is
missing (no pinned `lean` binary, no olean search path, no `AuditDriver.lean` in
the bundle, or no theorem named in the manifest), which is a **failure and not a
skip** — a re-check that could
not run must never read as a pass.

**Compiling the certificate executes it.** Lean elaboration can perform IO, so
the script runs its compile and its audit inside a bubblewrap user-namespace
boundary: only `/usr`, `/etc`, the toolchain and the `LEAN_PATH` entries exist
inside (read-only) plus one scratch directory, with no network and a private
PID namespace. On macOS a `sandbox-exec` profile gives the same limits. It prints
`containment for THIS re-check: bwrap` (or `sandbox-exec`) when it has
one. Where the host has neither it
**refuses** to compile (exit `1`, with the reason) unless you set
`AUTOEIF_ALLOW_UNCONTAINED=1` — and then the run is labelled uncontained. The
manifest's `elaboration_contained` / `containment_mechanism` fields say how the
run that *produced* the bundle was boxed; they are printed as REPORTED.

What the re-check establishes about the *environment* is narrower than "the
pinned one": it compares `lean --version` against the manifest's toolchain, and
compares a StatLean **source** checkout's `HEAD` against the recorded revision
only when you point it at one with `AUTOEIF_STATLEAN_SRC` — otherwise it prints
that the revision was not audited and continues. It does not check the Mathlib
revision, and it does not authenticate the `.olean` bytes on the search path.
See
[security-and-trust.md](security-and-trust.md#what-pinned-does-and-does-not-establish).

By hand, in two steps — and the second is the one that matters:

```bash
# 1. compile it AS A MODULE, so there is a compiled environment to inspect
cp certificate.lean AutoEIFCert.lean
LEAN_PATH=<pinned mathlib + statlean olean dirs>:. \
  lean -o AutoEIFCert.olean AutoEIFCert.lean

# 2. ask the KERNEL what that module's theorem rests on
LEAN_PATH=<same>:. lean --run AuditDriver.lean AutoEIFCert <theorem-from-manifest>
```

Step 2 must print nothing outside `propext`, `Classical.choice`, `Quot.sound`,
and in particular no `sorryAx`. It prints an `AXIOMS` line for each declaration
you *name* — the headline theorem, and the typed witness when the bundle records
one — and then for every other declaration the module introduces, so the whole
module is covered. It also re-checks every declaration through the kernel in the
same run; that is what the `REPLAY ok` line means. A `collectAxioms` failure on
any declaration prints `ERROR` and exits non-zero, so a missing axiom set is
visible rather than silently absent. The
`#print axioms` lines in the step-1 transcript are the certificate's own output,
held to the allow-list because a forged line cannot erase a genuine one printed
beside it — not because they are kernel evidence.

**Why not just read the `#print axioms` output from step 1?** Because the
certificate produces it. A file that redefines `#print axioms` prints whatever
it likes — and putting the command in a second file that *imports* the
certificate does not help either, since importing an artifact makes its
elaborator extensions active while the importing file is elaborated. The driver
never imports the certificate: it loads the compiled module with
`importModules` and walks `Lean.collectAxioms`, so anything the certificate
defined is inert data in an environment being inspected.

Read the transcript from step 1 anyway, and compare. If the two disagree, stop —
that disagreement is the finding. `verify_bundle.sh` automates exactly this and
treats a mismatch as a failure.

One more reason the transcript alone is not enough: a
certificate that inlines the `AutoEIF.PsiDeriv` prelude prints axioms for the
prelude's lemmas too, and **the first such line is not the headline theorem**.
Checking only the first yields a clean-looking audit of the wrong statement.
`manifest.json` records `theorem`, which names the declaration to ask about.

See [`lean/README.md`](https://github.com/nanlu99/AutoEIF/blob/main/lean/README.md) for the recorded revision and the
`LEAN_PATH` entries, and [`reproduction.md`](reproduction.md) for the measured
transcript and the one case that also needs a pinned-source build.

**Never run `lake` against a shared StatLean tree.** It treats
`.lake/packages` as disposable and will try to delete and re-clone Mathlib.
AutoEIF only ever invokes `lean` with an explicit `LEAN_PATH`, which cannot
mutate anything.

This is the only check that requires trusting nothing AutoEIF wrote in Python.

## The generated estimator

`estimator.py` emits a NumPy implementation of the *certified* candidate,
compiled from the same canonical IR, and it records the candidate hash. Like the
hash inside `certificate.lean`, that is provenance: it says which node the
estimator was generated from, and a mismatch is caught. The code generator
makes the emitted NumPy and the certified expression agree; no proof of that
agreement is shipped. `tests/test_estimator_binding.py` checks the
agreement pointwise against the canonical IR, and requires a deliberate
divergence to be detected.

One semantic difference is worth knowing: in the estimator `Expectation` is a
**sample mean**, while in the verifiers it is the expectation under `P`. The
binding test accounts for this by building an empirical sample whose support
points are replicated in proportion to their rational probabilities.

## Committed examples

`examples/bundles/` holds bundles and PDF certificates from real runs, committed
deliberately so they can be inspected on GitHub without installing anything.
