# C01_cox_beta_ift

Literature case `C01_cox_beta_ift` (spec `benchmarks/literature_eif/specs/C01_cox_beta_ift.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.haiku.lean` | Haiku-written proof of the frozen theorems, 4320 lines |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 3491 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `c8d863b4d18a5167aff74308cad64b68d3c798e0def48b22c925398fe0797d62`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
