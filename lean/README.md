# AutoEIF ↔ StatLean formal bridge

Generated certificates checked against the
[StatLean](https://github.com/StatLean/Stat-Lean) formalization. A result's
proof scope states the claim actually established; the symbolic derivative is
compiled by the Python layer and, where the target-derivative certificate is
obtained, also proved in Lean. See the canonical
[trust model](../docs/trust-model.md).

**AutoEIF produces the candidate and the certificate text; the Lean kernel and
the runner's audit decide acceptance.** Numerical agreement remains
`NUMERICALLY_VERIFIED_ONLY`. Formal assurance requires kernel acceptance,
the trusted axiom audit, candidate binding, and the stated proof scope.

## Requested pins

| Component | Value |
| --- | --- |
| StatLean commit | `0e16c01ad98bfc76110491598c334ce8aec273ee` |
| Lean toolchain | `leanprover/lean4:v4.29.1` |
| mathlib rev | `5e932f97dd25` |

These identify the requested environment, not authenticated compiled
dependencies.

## Build setup

`scripts/setup_lean.sh` builds this environment into a directory you choose
(no sudo). It runs on Linux and macOS. Budget about 10 GB of disk (about 138,000 files) and up to an hour: measured 59 minutes on 8 cores under Linux, of which about 14 minutes were the Mathlib cache step below, and 3 minutes on a Mac (M4 Pro, 12 cores, macOS 27.2). It installs elan and the exact toolchain, clones
StatLean at the pinned commit, fetches Mathlib and the other Lake dependencies
at the revisions in StatLean's `lake-manifest.json`, downloads prebuilt Mathlib
oleans (`lake exe cache get`; where that prebuilt binary cannot run, e.g. RHEL 8 / glibc 2.28, the script runs the cache program in the Lean interpreter instead, which is slower but needs nothing from you; only if that fails does it build Mathlib from source, which takes much longer; the log line `mathlib cache: ok|ok-interpreted|failed` says which happened), and builds only
the modules AutoEIF imports, then compiles the StatLean complement `lean/statlean_ext` into the same
build root (those modules are not in the pinned StatLean, so proofs such as `DiscountedOPE.lean` import them from
there). Every pin is verified; rerunning is safe.

```bash
bash scripts/setup_lean.sh "$HOME/autoeif-lean"
source "$HOME/autoeif-lean/env.sh"   # sets the AUTOEIF_LEAN_* / AUTOEIF_STATLEAN_SRC variables
bash scripts/doctor.sh      # checks the python on your PATH (your active venv); set AUTOEIF_PYTHON=/path/to/python to check another
```

It records what it built in `autoeif-lean-manifest.json` (toolchain, StatLean
SHA, Mathlib and package revisions, a hash of the olean inventory
`oleans.sha256`). On a shared cluster, run it, the doctor, compilation and
verification inside a compute job, not on a login node.

`AUTOEIF_LEAN_BIN` is a directory containing `lean`; when unset, AutoEIF
searches `PATH`. `AUTOEIF_LEAN_LOCAL_BUILD` is the pin-built olean root,
searched first; `env.sh` points it at the StatLean oleans the script compiled
from the pinned source (default when unset: this checkout's `lean/build/lib`).

`doctor.sh` distinguishes the requested revision from the measured source
checkout. `lean/scripts/cmp_core.sh` compares selected adjacent **source
files**. Neither verifies that `.olean` bytes were produced from those sources;
compiled-library authentication remains an explicit limitation. See
[security and trust](../docs/security-and-trust.md).

Lake runs only inside the tree `setup_lean.sh` created. Never run `lake`
against a shared tree: it can delete and re-clone `.lake/packages`. AutoEIF
itself compiles with `lean` and an explicit `LEAN_PATH`.

## Checking a certificate

### Bounded-score path-class bridge (target-derivative certificates)

`proofs/BoundedScorePath.lean` turns the affine-path derivatives of
`proofs/PsiDeriv.lean` into StatLean's selected-path pathwise differentiability:
`boundedScoreCone P` (essentially bounded scores, each realised by StatLean's
`boundedDensityPath`, i.e. `dP_t = (1 + t g) dP` near zero), its tangent space
`⊤`, and `isEIF_relative_to_boundedScorePaths`. The route
`expression_target_derivative_full_tangent` (used by the target-derivative
request, on by default in `autoeif derive-report`) inlines it and ends its
headline in that conclusion. It is a statement relative to the bounded-score affine paths
only; see [formal verification](../docs/formal-verification.md). It imports
`StatLean.AsymptoticStatistics.Core.NondominatedPathwise` and
`Core.MassMethod`, which `scripts/setup_lean.sh` builds because this file
imports them. `witnesses/bounded_path/` holds the non-vacuity witnesses that
`tests/test_bounded_path_bridge.py` appends to the generated mean and ATE
certificates.

### Reusable conditional-path component

`proofs/CondExpIntegrablePath.lean` extends the bounded-outcome Bayes
component without modifying it: `condExp_affinePath_of_integrable` needs only
an integrable outcome and a measurable bounded score on the stated local
affine-path interval. It proves a conditional-expectation identity separately
for each fixed path parameter, not a common-null-set derivative or MAR EIF.
It is a library component; `tests/test_joined_condexp_integrable_path.py`
compiles it and lists its axioms. A certificate that uses it is checked by the
verifier below, which binds the source functional, derivative and candidate.

### Affine-path chain library

`proofs/AffinePathChain.lean` collects reusable lemmas about differentiating
functionals of integrals along the bounded affine score paths of the frozen
`AutoEIF.PsiDeriv` prelude, `affinePath P s t = P.withDensity (1 + t * s)`. The
file is the import header, the prelude text verbatim, and the library block between
the lines `BEGIN AFFINE PATH CHAIN LIBRARY` and `END AFFINE PATH CHAIN LIBRARY`.
The block is a self-contained unit: it uses only the imports and `open` lines of
the prelude, refers to the prelude by fully qualified names, declares no
`variable`, notation, attribute or `set_option`, and keeps everything in the
namespace `AffChain`. It can be pasted after the prelude, at top level or inside
any namespace (for example into the prover-lemma region of a `lean-assist` statement),
and compiles unchanged as the standalone file.

Hypotheses are those of the prelude: `hM : 0 < M`, `hb : ∀ ω, |s ω| ≤ M`,
`hs : Measurable s`, integrable integrands, `[IsFiniteMeasure P]` where a mass or
constant is involved. The derivative is taken at `t = 0` of the actual function of
`t`, and the integrability of `f * s` is derived.

| Layer | Content (names in `AffinePathChain.signatures.txt`) |
|---|---|
| L1 | `∫ f d(P_t) = ∫ f dP + t * ∫ f * s dP` for `\|t\| < 1 / M`: `integral_affinePath`, `setIntegral_affinePath`, `integral_ite_affinePath`, `measureReal_affinePath` |
| L2 | `HasDerivAt` at `0` of the integral, set integral, `if`-integral and mass along the path |
| L3 | chain rule `hasDerivAt_comp_integrals` for `g (fun i => ∫ f i d(P_t))` with `HasFDerivAt g g'` (any finite index type), partial-derivative and `DifferentiableAt` forms; sum, difference, product, quotient, square, power, difference of ratios, composition with a real function; cell mean, ratio of masses, mass times cell mean(s), finite sums over cells and over the fibres of a finite-valued covariate; `integral_eq_sum_fiber` |
| L4 | bounded weights (`∫ f * w d(P_t)`), bounded and `L²` integrands |
| L5 | `hasDerivAt_of_affine_root`, `continuousAt_root_of_antitone`; the expectile score with the derivative of its root along the path (`hasDerivAt_expectile_root_affinePath`, `hasDerivAt_expectile_sInf_affinePath`), root existence and uniqueness |
| L6 | `MemLp` / integrability helpers: bounded factor, finite-valued covariate factor, `if`-integrand, `L⁴ · L⁴ ⊆ L²`, centred cell integrand has mean zero |

Use for a ratio-of-integrals functional `Ψ(Q) = (∫ (if A = 1 then Y else 0) dQ) /
Q.real {A = 1}`:

```lean
have h := AffChain.hasDerivAt_cellMean_ite_affinePath (p := fun ω => A ω = 1)
  hM hb hs hS hY hπ
-- h : HasDerivAt (fun t => Ψ (affinePath P s t))
--       ((∫ (if A = 1 then (Y - m) * s else 0) dP) / P.real {A = 1}) 0
```

`proofs/AffinePathChainExamples.lean` (appended to the library text, no imports)
proves `HasDerivAt` with an explicit derivative for the square of a ratio of cell
integrals, a finite sum of ratios, a product of an integral and a ratio (also
through the chain rule) and a conditional-covariance functional with derivative
`∫ φ * s dP`. `tests/test_affine_path_chain.py` checks the structure without Lean
and, under `REQUIRE_LEAN=1`, compiles the standalone file (standard axioms for
every declaration, the signature list regenerated and compared), the examples, and
the block pasted inside a namespace after the prelude.

Scope: this is differentiability along the one bounded-score affine path class of
the prelude; it is not `PathwiseDifferentiableAt`. The library proves nothing about
a functional beyond its derivative at the base point.

For a generated bundle, use the trusted verifier on a machine with the pinned
Lean environment (`source <dir>/env.sh`):

```bash
bash scripts/verify_bundle.sh relative/path/to/proof-bundle
```

It checks hashes, compilation, the declared statement and scope, and the
trusted compiled-module axiom audit. A certificate's own `#print axioms`
output is not sufficient evidence. The accepted axiom set excludes `sorryAx`;
candidate binding, non-circular assumptions, and the report's proof scope must
also be respected. See [proof bundles](../docs/proof-bundles.md).

### Re-checking a stored certificate, including its inlined preludes

A run record's `formal.lean` entry holds what the runner needs:

* `expected_type`, and the bindings, which come from the route;
* `prelude_pins`, one per repository file the certificate inlines, each with:
  * `source`, the repository path (`generated` for a generated helper);
  * `transform` (`generated_helper` for a generated helper);
  * `file_sha256` and `block_sha256`;
  * `offset` and `length`, in bytes;
  * `context`, the commands before the block, with its `context_sha256`;
  * `text`, for a generated helper only: the declaration the codegen emitted;
* `prelude_reference`, what the reference check compared at the time:
  * the reference source and olean SHA-256;
  * `statements`, the hash of each statement as the reference environment
    elaborated it;
  * `constants`, every non-library constant reached, with its kernel hash.

Re-check through the runner, on a machine with the pinned Lean environment, so
that the whole audit runs: the reference build, the containment, the outside witness, the reference
check and the kernel audit.

```python
from autoeif.formal.runner import check_artifact
res = check_artifact(open(cert).read(), theorem, out_path,
                     expected_type=expected_type, candidate_binding=bindings,
                     prelude_pins=record["prelude_pins"])
```

**The trust anchor is the reference environment, not the pins.** From the pins
the runner rebuilds the pinned blocks from the repository files (a generated
helper from its recorded text). Each block follows the recorded `context`. The
runner compiles that file with `lean` and the pinned `LEAN_PATH`, never `lake`,
into the run's private scratch directory, fresh on every run (no persistent cache). The audit driver then builds an
environment from the pinned libraries, that module and the route's generated
names (as axioms with the certificate's types), and nothing else. It requires:

* the declared statement and the binding equations, elaborated there, to be
  the terms the certificate's environment elaborates;
* the headline theorem to prove that statement, through the kernel-checked
  typed witness (whether its declared type is the same term syntactically is
  recorded as `headline_type`);
* every non-library constant reached to be a generated name, or the same
  declaration in both environments, compared as kernel terms (a theorem by
  its statement).

A certificate that fails this check is `REJECTED` with "prelude reference". If
the repository file no longer has the pinned SHA-256, the result is `REJECTED`
with "prelude drift". Without pins there is no reference module, so a statement
that names a prelude declaration does not elaborate, and is refused.
`scripts/verify_bundle.sh` does not run the reference check; re-check through
the runner as above.

To see by hand that a pin still matches the repository and the certificate
(bash, from the checkout root):

```bash
sha256sum lean/proofs/TransportedMediation.lean      # == file_sha256
tail -c +$((offset + 1)) cert.lean | head -c "$length" | sha256sum   # == block_sha256
```

These two hashes detect **drift**: a changed repository file, or a changed
inlined copy at the pinned offset. They do **not** establish that the
certificate means what the repository prelude means. A modified copy can sit
next to an untouched, commented-out original, so only the reference check
establishes that.

To reproduce the reference source exactly, use
`autoeif.formal.prelude_pin.reference_source(pins)`. Its SHA-256 is
`prelude_reference.source_sha256`.

`bash lean/scripts/run_lean.sh certificate.lean` is a low-level diagnostic
compiler invocation, not an acceptance gate or an elaboration sandbox. Run
only trusted inputs through it; generated Lean can execute tactics with IO.

## Example bundles

The table summarizes the committed example bundles under `examples/bundles/`.

| Bundle | Estimand | Candidate | Route | `functional_derivative_lean` | Verdict |
|---|---|---|---|---|---|
| `constant_functional` | `Ψ(P) = E_P[c]` | `φ ≡ 0` | `constant_functional_full_tangent` | `PROVED_DECLARED_MODEL` | `FORMALLY_VERIFIED` |
| `nonparametric_mean` | `Ψ(P) = E_P[Y]` | `φ = Y − E_P[Y]` | `expression_target_derivative_full_tangent` | `PROVED_BOUNDED_SCORE_PATH_CLASS` | `FORMALLY_VERIFIED` |
| `mar_mean_aipw` | MAR / AIPW mean | `1{R=1}(Y−μ)/π + μ − ψ` | `expression_target_derivative_full_tangent` | `PROVED_BOUNDED_SCORE_PATH_CLASS` | `FORMALLY_VERIFIED` |
| `variance` | `Var_P(Y)` (nonlinear in P) | `(Y−E[Y])² − Var(Y)` | `expression_target_derivative_full_tangent` | `PROVED_BOUNDED_SCORE_PATH_CLASS` | `FORMALLY_VERIFIED` |
| `second_moment` | `Ψ(P) = E_P[Y²]` | `φ = Y² − E_P[Y²]` | `expression_target_derivative_full_tangent` | `PROVED_BOUNDED_SCORE_PATH_CLASS` | `FORMALLY_VERIFIED` |
| `covariance` | `Cov_P(Y, Z)` (nonlinear in P) | `(Y−E[Y])(Z−E[Z]) − Cov(Y, Z)` | `expression_target_derivative_full_tangent` | `PROVED_BOUNDED_SCORE_PATH_CLASS` | `FORMALLY_VERIFIED` |

The certificates were generated from canonical IR; each bundle records its
axiom list. `tests/test_verification_pipeline.py` and
`tests/test_verification_mar.py` re-check them. The records do not
authenticate the compiled dependencies.

### Building the pinned MARMean subset

Not needed with `scripts/setup_lean.sh`, which builds these modules from the
pinned source. For an existing prebuilt tree:

When the configured prebuilt tree lacks a source-corresponding MARMean
closure, the helpers can seed local modules and compile those still needed.
Review the chosen source and prebuilt trees first:

```bash
(
  set -euo pipefail
  mkdir -p .cache
  needed_modules="$(mktemp "$PWD/.cache/statlean-needed.XXXXXX")"
  uv run --no-sync python lean/scripts/seed_prebuilt.py \
    StatLean.AsymptoticStatistics.Examples.MARMean.EIF > "$needed_modules"
  mapfile -t modules < "$needed_modules"
  if [ "${#modules[@]}" -gt 0 ]; then
    bash lean/scripts/build_pinned.sh "${modules[@]}"
  fi
)
```

`seed_prebuilt.py` copies available oleans whose **adjacent source** matches
the requested source checkout; it does not authenticate those olean bytes.
`build_pinned.sh` compiles the reported remaining modules directly from that
checkout. The number of modules to build is computed by `seed_prebuilt.py`.
Outputs stay under this checkout's `lean/build/lib`, and the
fresh module-list file remains under `.cache`. External trees are read-only.
It does not authenticate the copied or compiled `.olean` files (see
[security and trust](../docs/security-and-trust.md)).

### Generated artifacts

Representative certificates and reports remain under `examples/bundles/<case>`
for inspection. For example, on a machine with the pinned Lean environment:

```bash
bash scripts/verify_bundle.sh examples/bundles/constant_functional
```

Each carries a provenance header with the estimand, model, proof route,
requested StatLean revision, canonical IR, and candidate SHA-256. The
bundles are written by `bash scripts/regenerate_bundles.sh` and each one
re-checks with its own `verify_bundle.sh`. A refusal names the check that
failed.

## StatLean entry points (recorded signatures)

```lean
theorem candidate_isEIF_of_full_tangent
    {T : Submodule ℝ ↥(L2ZeroMean P)} (hT : T = ⊤)
    {dψ : ↥T →L[ℝ] ℝ} {φ : CandidateIF P}
    (hPath : ∀ g : ↥T, ⟪φ.toL2ZeroMean, ↑g⟫_ℝ = dψ g) :
    IsEfficientInfluenceFunction P T dψ φ.toL2ZeroMean

theorem candidate_isEIF_of_membership
    {T : Submodule ℝ ↥(L2ZeroMean P)} {dψ : ↥T →L[ℝ] ℝ} {φ : CandidateIF P}
    (hPath : ∀ g : ↥T, ⟪φ.toL2ZeroMean, ↑g⟫_ℝ = dψ g)
    (hMem : φ.toL2ZeroMean ∈ T) :
    IsEfficientInfluenceFunction P T dψ φ.toL2ZeroMean
```

`CandidateIF P` is a structure bundling `raw : Ω → ℝ`, `memLp2 : MemLp raw 2 P`,
and `mean_zero : ∫ ω, raw ω ∂P = 0`. Note the namespace is
`AsymptoticStatistics.*`, **not** `StatLean.AsymptoticStatistics.*`, even though
the import path carries the `StatLean.` prefix.
