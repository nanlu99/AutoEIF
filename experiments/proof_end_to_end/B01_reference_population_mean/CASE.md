# B01_reference_population_mean

Literature case `B01_reference_population_mean` (spec `benchmarks/literature_eif/specs/B01_reference_population_mean.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.haiku.lean` | Haiku-written proof of the frozen theorems, 3647 lines |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 3442 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `9d56ccf1a307dc913558bc1d66573634d59cee74c60e46ce5a3c16379502ab68`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
