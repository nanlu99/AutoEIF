# E08_stochastic_dose_response

Literature case `E08_stochastic_dose_response` (spec `benchmarks/literature_eif/specs/E08_stochastic_dose_response.py`, manifest entry in `benchmarks/literature_eif/manifest.yaml`).

| File | Content |
|---|---|
| `Statement.lean` | the frozen end-to-end statement, written by Sonnet: the system's default certificate, then the added target theorems (each with proof `sorry`) and the joined theorem |
| `Proof.haiku.lean` | Haiku-written proof of the frozen theorems, 4735 lines |
| `Proof.sonnet.lean` | Sonnet-written proof of the frozen theorems, 4001 lines |
| `SHA256` | `sha256sum` manifest of every file in this directory |

Statement SHA-256: `8ecdeb57801cf2fb1c919094585b088ea2ef4e5235553ab21a62e539c599dd92`.

The statement is LLM-written; the proofs are LLM-written and checked by Lean (exit 0, no `sorry`, axioms only `propext`,
`Classical.choice`, `Quot.sound`). See [`../README.md`](../README.md) for what is and is not established, and for how to re-check.
