"""The prover brief: what the task is, what may be edited, how to compile."""
from __future__ import annotations

from typing import Any, Dict


def render(meta: Dict[str, Any]) -> str:
    theorems = ", ".join(f"`{t}`" for t in meta["prover_theorems"])
    lemmas = "\n".join(f"* `lean/proofs/{x['file']}`: {x['what']}" for x in meta["reusable_lemmas"])
    hyps = "\n".join(f"* {h}" for h in meta["hypotheses"])
    caveats = "\n".join(f"* {c}" for c in meta["caveats"])
    axioms = ", ".join(f"`{a}`" for a in meta["allowed_axioms"])
    notes = ("\n\n**Note.** " + " ".join(meta["notes"])) if meta.get("notes") else ""
    bridge = ("""

## The bridge (frozen, outside the proof region)

Between the imports and the default certificate, and after the joined theorem, the file carries
blocks delimited by `-- ===== BEGIN BOUNDED-SCORE BRIDGE ... =====` / `-- ===== END BOUNDED-SCORE BRIDGE =====`:
the prelude `lean/proofs/BoundedScorePath.lean` and one theorem, `autoeif_certificate_bounded_score`, which
the system derives from the joined theorem by `AutoEIF.BoundedScorePath.isEIF_relative_to_boundedScorePaths`.
You do not write them and cannot change them. Once your proof is accepted this theorem says that the target is
pathwise differentiable relative to the bounded-score affine paths and that the candidate is the efficient
influence function of that derivative. It is what the acceptance check binds (the declared type is
re-elaborated outside the file)."""
              if meta.get("bridged") else "")
    return f"""# Prover brief: target-derivative proof task ({meta['kind']})

Task id `{meta['task_sha256'][:16]}`. Statement file `{meta['statement_file']}`, sha256 `{meta['statement_sha256']}`.{notes}

## Goal

Replace the proof region of `{meta['statement_file']}` by a Lean 4 proof of {theorems}. The statement
is written by the system and FROZEN; you write the proof only. A proof is accepted if and only if
everything outside the proof region is unchanged and the Lean kernel accepts the file under AutoEIF's
audit in a sandbox; nothing about who or what wrote it is inspected.

What the theorem says (the exact Lean statement is the file; this is in words):

{meta['statement_in_words']}

Hypotheses the theorem carries (the default certificate's own, plus, where listed, the model-membership
hypothesis of the template):

{hyps}

Caveats you should know before you start:

{caveats}

Scope if accepted: `functional_derivative_lean = {meta['scope']['functional_derivative_lean']}`, i.e. relative to
the {meta['scope']['path_class']}, under the certificate's hypotheses. Never "all smooth or QMD paths".{bridge}

## What you may edit

Exactly the proof region: the bytes of `{meta['statement_file']}` from byte {meta['region_start_byte']} to byte
{meta['region_end_byte']} (as emitted: the stub below). Everything before and after it must stay
byte-identical: the check compares them, so editing a definition, a hypothesis, the theorem statement,
the joined theorem or the axiom prints makes the file be rejected before Lean is run.

Current region:

```
{meta['region_stub'].rstrip()}
```

{meta['region_rule']}

## What is not allowed

No `sorry`, `admit`, `sorryAx`; no new `axiom`; no `set_option` other than
`set_option maxHeartbeats N in` / `set_option maxRecDepth N in` on a line of its own; no metaprogramming
(`elab`, `macro`, `syntax`, `notation`, `notation3`, `run_cmd`, `run_meta`, `run_tac`, `by_elab`, `simproc`, `#eval`,
`local instance`, `export`, ...; the list is a cheap early refusal, not the defence: the file is Lean source and is executed
at check time inside a sandbox, and acceptance rests on the kernel replay and the axiom and type audit); no import. Allowed axioms for every
declaration in the file: {axioms}.

## Reusable lemmas (already proved, in `lean/proofs` of the AutoEIF source, `autoeif/formal/lean_proofs` in an installed package; copy what you need into the region as a `have` or, where the region allows declarations, a helper lemma)

{lemmas}

## How to check a proof

Put the proof into a copy of `{meta['statement_file']}` named `Proof.lean`, or write only the region to a file and let
`autoeif proof-task splice --task <this directory> --region <region file> --out Proof.lean` assemble it. Then run the
acceptance check, which compiles the whole file with the pinned toolchain (Lean {meta['lean_toolchain']}, StatLean
{meta['statlean_rev'][:12]}) and runs the independent kernel audit:

```
autoeif proof-task check --spec <the spec JSON> --task <this directory> --proof Proof.lean
```

`<the spec JSON>` is the JSON specification the task was emitted from (the `--spec` given to `proof-task emit`); the
check regenerates the task from it. The result is `ACCEPTED` or `NOT ACCEPTED: <reason>`; on rejection the ordinary
result stands unchanged. A check takes several minutes and up to about 7 GB of memory, so it needs a machine with that
much free memory and the pinned Lean environment (the variables `AUTOEIF_LEAN_BIN` and `AUTOEIF_LEAN_PREBUILT` of your
installation). An accepted proof is used in a run with
`autoeif derive-report --spec <the spec JSON> --target-derivative-proof Proof.lean`, whose report then carries the scope
above. The command is `autoeif ...` (the console script); `python -m autoeif ...` is the same.

**Iterating on a proof.** To compile drafts yourself, work in a directory `dev/` and set up the Lean environment once
per shell (the paths come from your installation; the variables are the ones `proof-task check` reads):

```
mkdir -p dev && cp {meta['statement_file']} dev/Proof.lean    # then edit the proof region of dev/Proof.lean
export PATH=$AUTOEIF_LEAN_BIN:$PATH
LP=$AUTOEIF_LEAN_PREBUILT/.lake/build/lib/lean
for p in $AUTOEIF_LEAN_PREBUILT/.lake/packages/*; do LP=$LP:$p/.lake/build/lib/lean; done
export LEAN_PATH=$LP:$PWD/dev
lean -o dev/Proof.olean dev/Proof.lean        # a full compile of the file, 2-4 minutes
```

To cut the loop to under a minute, compile the frozen prefix once: copy the bytes of `{meta['statement_file']}` up to
(not including) the theorem to be proved (if the file has a `BEGIN PROVER REGION` line, up to that line) to
`dev/DevPrefix.lean`, run `lean -o dev/DevPrefix.olean dev/DevPrefix.lean` once, and let each draft start with
`import DevPrefix` followed by the same `open`/`namespace` lines and the theorem statement. This is for your
iterations only; the official check always compiles the complete `Proof.lean`, so make the last run of every draft one
on the full file.

`task.json` is the machine-readable form of this brief.
"""
