# C02_cox_beta_score_operator

Literature case `C02_cox_beta_score_operator` (spec `benchmarks/literature_eif/specs/C02_cox_beta_score_operator.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 13099 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `6e80933c9decf9e0322d3d99285141ce6088cc2f096f2eae7e59256b7fdbd46b`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
