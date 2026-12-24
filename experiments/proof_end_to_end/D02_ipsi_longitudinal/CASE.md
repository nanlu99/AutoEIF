# D02_ipsi_longitudinal

Literature case `D02_ipsi_longitudinal` (spec `benchmarks/literature_eif/specs/D02_ipsi_longitudinal.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.haiku.lean` | Haiku-written proof of the frozen theorems, 4721 lines |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 4293 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `fc746e5b8742be43b42533bb7687a7e0f8ad22546fe1dd690530644d7266c78f`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
