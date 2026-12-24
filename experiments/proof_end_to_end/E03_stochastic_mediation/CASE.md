# E03_stochastic_mediation

Literature case `E03_stochastic_mediation` (spec `benchmarks/literature_eif/specs/E03_stochastic_mediation.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.haiku.lean` | Haiku-written proof of the frozen theorems, 5036 lines |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 3924 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `486c6b571598b2f3521d904c8787724fb37d82b14fed8a16cdba74423e9c55ae`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
