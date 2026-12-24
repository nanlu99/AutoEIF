# benchmarks/

Problem sets, reference answers, graders and the harnesses that score the system on them. None of
them calls a language model.

| Directory | What it is | Details |
|---|---|---|
| `literature_eif/` | The literature corpus: families A to F of estimands with published reference EIFs, the harness, the references, and the frozen baseline in `results/` | [README](literature_eif/README.md) |
| `llm_alone_lit40/` | The 40-case benchmark behind the experiments: English problem statements, case manifest, machine-checkable reference solutions and their audit tests | [README](llm_alone_lit40/README.md) |
| `generalisation/` | Development group of items H01 to H27 scored through the corpus harness | [README](generalisation/README.md) |
| `regression_suite/` | The 40-case matrix and sampling regression suite with its runner and recorded results | [README](regression_suite/README.md) |

Experiments built on these cases, the proof tasks among them, are in [`experiments/`](../experiments/README.md); the outputs that the
documentation cites are in [`results/`](../results/README.md).
