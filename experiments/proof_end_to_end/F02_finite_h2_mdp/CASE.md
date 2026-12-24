# F02_finite_h2_mdp

Literature case `F02_finite_h2_mdp` (spec `benchmarks/literature_eif/specs/F02_finite_h2_mdp.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 6301 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `7d385f805fe97d109c8f79b1900bf5b7153dd6bdb5b60fe57ee49ef7469c35f6`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
