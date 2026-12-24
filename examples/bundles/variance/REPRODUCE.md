# Reproducing this certificate

This bundle is self-contained evidence. Nothing below trusts the process that
produced it: you re-run the Lean kernel yourself and compare hashes.

## What is claimed

- **Estimand:** Ψ(P) = Var_P(Y) = E_P[(Y − E_P[Y])²]
- **Model:** nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)
- **Verdict:** `FORMALLY_VERIFIED`
- **Proof route:** `expression_target_derivative_full_tangent`

AutoEIF symbolically compiled the functional derivative (a formal symbolic calculation, checked numerically). Lean/StatLean formally certified the emitted candidate as the efficient influence function relative to that compiled derivative and the tangent space the model declaration defines. In addition, Lean proved from the input target Ψ itself that the candidate φ is the efficient influence function of Ψ relative to the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), under the certificate's hypotheses (each is a hypothesis of the Lean theorem and is listed in words under Assumptions): the independently statement-bound headline ends in StatLean's NondominatedPathwiseDifferentiableAt on the bounded-score cone (van der Vaart 25.3, with the submodels of Example 25.16) and states that φ is the efficient influence function of that pathwise derivative. Not covered: other paths with the same score (e.g. exponential tilts), unbounded-score paths, general quadratic-mean-differentiable paths, and restricted models; nothing is claimed about an efficiency bound.

Section 4 below breaks that down link by link.

**Target-derivative proof (`--prove-target-derivative`, on by default in the CLI): obtained.** The headline theorem of this certificate proves in Lean, from the declared target Ψ itself, that φ is the efficient influence function of Ψ relative to the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), under the certificate's regularity hypotheses (listed in words under Assumptions and Proof scope). Scope: `functional_derivative_lean = PROVED_BOUNDED_SCORE_PATH_CLASS`, proof route `expression_target_derivative_full_tangent`. The claim is about that path class and no other (not other paths with the same score, not unbounded-score paths, not general QMD paths, not an efficiency bound); the proof scope (row `functional_derivative_lean`) states what it does not cover. `--require-end-to-end` accepts this scope for a nonparametric model.

## 1. Check the candidate is the one that was certified

`canonical_ir.txt` holds the canonical form of the derived EIF. Its SHA-256 is

```
baf18057666fa52225c108042fa8ce76787cd896d7161ee5d3730ee1deea03da
```

That same hash appears inside `certificate.lean`, as a COMMENT. It is
provenance: it says which canonical node this certificate was generated from,
and it is what the check below compares. It is not, on its own, a binding —
a comment cannot constrain a Lean definition.

What ties the Lean definition to that node is the audit elaborating
`(candidate …).raw = <the node's term> := rfl` outside the artifact. Not every
proof route supplies that equation. For this certificate the audit elaborated that equation (`candidate_bound: true` in `manifest.json`).

## 2. Check the certificate has not been altered

```bash
sha256sum -c SHA256SUMS      # every file listed in manifest.json
sha256sum certificate.lean
# expected: e89a2567ec07171cf3575950db0c5fa68c39c2a5873ecafe966a321b9253aef7
```

`SHA256SUMS` and the `files` table of `manifest.json` list the same files:
every file in this directory except `manifest.json`, `REPRODUCE.md`, `lean/AutoEIFCertificate_baf18057666f.lean.phases.json` and `SHA256SUMS` itself (that file is not part of the bundle's recorded evidence).

## 3. Re-run the proof

Everything needed is in this directory. `verify_bundle.sh` re-checks the bundle
from scratch — hashes, toolchain pin, compilation, axioms — and does **not**
re-derive the candidate, because re-running AutoEIF would only show that
AutoEIF agrees with itself. It needs no AutoEIF checkout: the certificate inlines the
`AutoEIF.PsiDeriv` prelude it depends on.

Requires Lean `leanprover/lean4:v4.29.1` and StatLean at `0e16c01ad98bfc76110491598c334ce8aec273ee` (read-only):

```bash
bash verify_bundle.sh .
```

Point it at your environment if the defaults do not match:

```bash
AUTOEIF_LEAN_BIN=/path/to/lean4-4.29.1/bin \
AUTOEIF_LEAN_PREBUILT=/path/to/Stat-Lean \
AUTOEIF_STATLEAN_SRC=/path/to/Stat-Lean \
  bash verify_bundle.sh .
```

It exits `0` only when the kernel re-accepted the certificate; `3` means a
prerequisite of the Lean re-check was missing (the pinned Lean,
`AuditDriver.lean`, or the headline theorem name in `manifest.json`), which is a
failure and not a skip. Use `lean` directly, as the script does; `lake build`
would try to fetch or rebuild StatLean's dependencies instead of using the
pinned build.

`PINNED_BUILD_REQUIRED.txt` lists the StatLean modules this certificate imports whose prebuilt `.olean` files are not known to be identical to the pinned source (`StatLean.AsymptoticStatistics.Core.NondominatedPathwise`). Build them from the pinned StatLean source into the directory named by `AUTOEIF_LEAN_LOCAL_BUILD` first; `verify_bundle.sh` prints the same list before it compiles.

A successful re-check prints the axiom list and no errors. It must read:

```
propext, Classical.choice, Quot.sound
```

Any occurrence of `sorryAx` would mean the theorem is **not** proved.

## 4. What this bundle does and does not establish

AutoEIF symbolically compiled the functional derivative (a formal symbolic calculation, checked numerically). Lean/StatLean formally certified the emitted candidate as the efficient influence function relative to that compiled derivative and the tangent space the model declaration defines. In addition, Lean proved from the input target Ψ itself that the candidate φ is the efficient influence function of Ψ relative to the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), under the certificate's hypotheses (each is a hypothesis of the Lean theorem and is listed in words under Assumptions): the independently statement-bound headline ends in StatLean's NondominatedPathwiseDifferentiableAt on the bounded-score cone (van der Vaart 25.3, with the submodels of Example 25.16) and states that φ is the efficient influence function of that pathwise derivative. Not covered: other paths with the same score (e.g. exponential tilts), unbounded-score paths, general quadratic-mean-differentiable paths, and restricted models; nothing is claimed about an efficiency bound.

Proof-scope contract version `3`. The links in the table below are independent and are not combined into a single score.

| Link in the chain | State | What that means |
|---|---|---|
| `symbolic_derivative` | `TRUSTED_COMPILER` | Ψ → DΨ is compiled by AutoEIF's symbolic layer by a formal calculation. This certificate starts from the compiled derivative and does not prove that step in Lean; the target-derivative certificate proves it where it is obtained (functional_derivative_lean row; docs/trust-model.md). It is checked by AutoEIF's regression and mutation test suites, the canonical IR, hash provenance, and the independent numerical check recorded on the next line. |
| `symbolic_derivative_numeric_check` | `PASS` | An independent falsifier — written against the typed spec, sharing no code with the derivation — failed to refute the compiled derivative or the candidate along model-valid paths. Evidence, never a proof. |
| `candidate_representation` | `PROVED` | Lean proved that the candidate represents the compiled derivative on T: DΨ_P(s) = ⟪φ,s⟫ for every s ∈ T. |
| `tangent_connection` | `STRUCTURAL` | T follows from the model declaration by a definitional argument — a locally nonparametric model HAS T = L²₀(P). The compiler concludes it; no theorem is needed and none is claimed. |
| `candidate_membership` | `PROVED` | Lean proved φ ∈ T — or, for a projection route, the theorem that characterises the projection onto T. |
| `axiom_audit` | `PASS` | Every audited declaration in the artifact depends only on propext, Classical.choice and Quot.sound. |
| `functional_derivative_lean` | `PROVED_BOUNDED_SCORE_PATH_CLASS` | TARGET-DERIVATIVE CERTIFICATE OBTAINED, RELATIVE TO THE BOUNDED-SCORE AFFINE PATHS. The externally checked headline binds the actual target Ψ, the compiled derivative and the candidate φ, and proves in Lean, from Ψ itself, that φ is the efficient influence function of Ψ relative to the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), under the certificate's hypotheses: Ψ is pathwise differentiable at P relative to that class (StatLean's NondominatedPathwiseDifferentiableAt on the bounded-score cone; van der Vaart 25.3 with the submodels of Example 25.16), and φ is the efficient influence function of that pathwise derivative. NOT covered: other paths with the same score (e.g. exponential tilts), unbounded-score paths, general quadratic-mean-differentiable paths (differentiability along all of them is false in general, e.g. for the mean of an unbounded outcome), and restricted models. Nothing is claimed about an efficiency bound. This is not PROVED_DECLARED_MODEL. |
| `lean_typechecked` | `True` | A typed witness ties the headline theorem to the statement the route declared. The one that counts is elaborated OUTSIDE the artifact: the audit replays every declaration through the kernel and then states `__autoeif_expected_check : <declared type> := @<thm>` in that replayed environment, so the file cannot supply its own verdict. The artifact carries a witness too, but it is generated by the same code as the theorem and is evidence of provenance, not of type. This row is what makes the Lean rows above claims about THIS candidate rather than about some proposition the file happens to contain. |

**Did Lean certify the candidate as the EIF relative to the COMPILED derivative and the tangent-space specification?** **yes** (`certified_eif_relative_to_compiled_derivative` in `manifest.json`). The Ψ → DΨ step is a formal symbolic calculation, checked by numerical falsification (where that ran); the Lean representer / EIF certificate starts from its result and does not check it. In addition, a target-derivative certificate was obtained: Lean proved the step, to the extent of `PROVED_BOUNDED_SCORE_PATH_CLASS` (the path class named in the table above) — see `docs/trust-model.md`. (`docs/` is in the AutoEIF repository, not in this bundle; nothing in this bundle needs it to re-check the certificate.)

### Reported here versus re-derived by the verifier

Everything in the table above is **reported by `manifest.json`**. A manifest is a text file: it can be edited, and supplying the strongest value for every dimension makes the Boolean above come out `true` with no proof behind it. Do not read the table as evidence.

`verify_bundle.sh` re-derives, from the artifact itself and from the kernel it runs in front of you: that the bundle's bytes match their recorded hashes; that `certificate.lean` compiles under the pinned toolchain; that every `#print axioms` record — wrapped lines reassembled — stays inside Lean's three standard axioms; that the headline theorem appears in that transcript exactly once; that the candidate hash is inside the Lean source; and whether the typed witness that binds the headline theorem to a declared statement is present and compiles. It recomputes the Boolean above from the reported dimensions and refuses the strong announcement when the manifest claims more than that evidence supports.

Two things it does NOT re-derive. It does not repeat the audit's out-of-artifact replay, so the witness is checked as part of this file rather than re-stated in an environment the file cannot reach. And it does not re-elaborate the two structural equations tying `candidate` and the derivative to the formulas the report displays — `candidate_bound` and `derivative_bound` in `manifest.json` are reported values there, not re-derived ones; the script prints them under *What this bundle REPORTS* and refuses a manifest that claims the certification with either one false.

Compiling a certificate EXECUTES it. This bundle records whether the run that produced it was contained (`elaboration_contained`, `containment_mechanism`), and `verify_bundle.sh` puts its own compile behind the same kind of boundary where the host provides `bwrap` with unprivileged user namespaces -- otherwise it refuses unless you set AUTOEIF_ALLOW_UNCONTAINED=1, and then says so.

What no local check can re-derive is whether the *declared statement* is the right statement for the estimand in `spec.json`. That is reported, and reading the Lean source is the only way to confirm it.

### Not proved by this certificate

- Tangent space: concluded from the model declaration (a locally nonparametric model has T = L²₀(P)); no Lean theorem connects T to the model.
- Ψ → DΨ is proved in Lean only relative to the bounded-score affine paths dP_t = (1 + t g) dP. Not proved: differentiability along other paths with the same score (e.g. exponential tilts), along unbounded-score or general quadratic-mean-differentiable paths, in restricted models, or along every path the declared model admits (that would be PROVED_DECLARED_MODEL); nothing is claimed about an efficiency bound.

### Route notes

- The externally bound headline ends in StatLean's own vocabulary: the input target is pathwise differentiable at P relative to the bounded-score affine paths dP_t = (1 + t g) dP (NondominatedPathwiseDifferentiableAt on the bounded-score cone; van der Vaart 25.3 with the submodels of Example 25.16), whose scores are dense in L2_0(P), and the candidate is the efficient influence function of that pathwise derivative. Not covered: other paths with the same score, unbounded-score paths, general QMD paths, restricted models; not PROVED_DECLARED_MODEL.
- Hypotheses of that theorem (none involves the score): the compiled representer is in L2(P); every moment integrand of the target and of its derivative is P-integrable; every denominator of the target is non-zero at P; for an iterated mean, the conditioning coordinate is measurable. The outcome need not be bounded.
- The externally bound headline additionally proves the input target's derivative along every bounded measurable mean-zero affine score path in the stated moment domain. Its radius 1/M is positive; at zero the path equals P and throughout that neighbourhood it is a probability measure dominated by P. This clause alone is one named path class, not all QMD paths or PROVED_DECLARED_MODEL.
- The candidate's L2 membership and centering are proved from the separately bound compiled representer's L2 regularity and the explicit moment-integrability hypotheses. No candidate-correctness hypothesis is assumed. The compiled derivative itself is AutoEIF's symbolic calculation (symbolic_derivative = TRUSTED_COMPILER); the headline proves Ψ → DΨ in Lean only for the stated path class.
- The certificate's derivative (hRepr) is rendered directly from the derivative AutoEIF compiled; no symbolic comparison is involved (binding: LEAN_RENDERED). Side conditions: none.

A kernel-accepted theorem does **not** mean the downstream estimator's asymptotic behaviour has been formally verified — that rests on the stated regularity conditions.

A numerical PASS is evidence, never proof, and never appears as `FORMALLY_VERIFIED` on its own.

## Versions

| Component | Value |
|---|---|
| AutoEIF commit | `5f6197415661e830df6e764c3219367f781a082a` |
| StatLean revision | `0e16c01ad98bfc76110491598c334ce8aec273ee` |
| Lean toolchain | `leanprover/lean4:v4.29.1` |
| mathlib revision | `5e932f97dd25` |
