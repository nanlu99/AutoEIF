# E02_lmtp_longitudinal

Literature case `E02_lmtp_longitudinal` (spec `benchmarks/literature_eif/specs/E02_lmtp_longitudinal.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.haiku.lean` | Haiku-written proof of the frozen theorems, 4529 lines |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 3790 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `8aa71417f876c30073f6a483d9997408693786cbce370a8cba5acd5b53b74694`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
