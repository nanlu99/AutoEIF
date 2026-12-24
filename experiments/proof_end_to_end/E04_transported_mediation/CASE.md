# E04_transported_mediation

Literature case `E04_transported_mediation` (spec `benchmarks/literature_eif/specs/E04_transported_mediation.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 4998 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `60392fed4fe4eaab6711976897f2847fa676f17798496166fbbff7850fb5da46`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
