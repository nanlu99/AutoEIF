# D03_ipsi_delta_one

Literature case `D03_ipsi_delta_one` (spec `benchmarks/literature_eif/specs/D03_ipsi_delta_one.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Opus: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.haiku.lean` | Haiku-written proof of the frozen theorems, 2869 lines |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 2786 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `166935101136ee601edd4b5364ad96a097b98bd609ccc88077e42125f33301e7`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
