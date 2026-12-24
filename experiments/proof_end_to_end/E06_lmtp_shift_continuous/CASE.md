# E06_lmtp_shift_continuous

Literature case `E06_lmtp_shift_continuous` (spec `benchmarks/literature_eif/specs/E06_lmtp_shift_continuous.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.haiku.lean` | Haiku-written proof of the frozen theorems, 2258 lines |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 2277 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `a7478c2335a05082ca6d6479fcddb0c5c0022fd23d9d8710267f62531eb161c8`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
