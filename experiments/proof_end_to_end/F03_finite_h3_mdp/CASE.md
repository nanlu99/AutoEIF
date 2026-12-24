# F03_finite_h3_mdp

Literature case `F03_finite_h3_mdp` (spec `benchmarks/literature_eif/specs/F03_finite_h3_mdp.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 6663 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `cab40334e43b4cf146a61c5ed8726ad67f11ad610d38a9e4fbd0722886647dfd`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
