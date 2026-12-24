# A15_score_span_mean

Literature case `A15_score_span_mean` (spec `benchmarks/literature_eif/specs/A15_score_span_mean.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.haiku.lean` | Haiku-written proof of the frozen theorems, 869 lines |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 830 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `864caa2fc00b90ddec7f39293149cd8e1cdeda8b7a122f54b29111f868c1ced8`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
