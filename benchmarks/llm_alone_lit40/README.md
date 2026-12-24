# llm-alone-lit40

The 40-case literature benchmark that the experiments of `experiments/` use as their case list (36 cases with a regular
efficient influence function, 4 with a genuine regularity obstruction), built from `benchmarks/literature_eif`. It holds the
English problem statements, the case manifest and the machine-checkable reference solutions.

## Contents

| path | what |
|---|---|
| `packets/v1/Q###.md` | the problem statements (opaque ids, answer-free), with `PACKET_HASHES.tsv` |
| `configs/system.v1.txt` | the system message used in every experiment |
| `cases.v1.yaml` | case manifest: literature source, model, reference statement, grading contract, wrong-answer controls, and `original_autoeif` (the literature_eif row's expected behaviour and whether this benchmark follows it) per case (maps the opaque `Q###` ids to case ids) |
| `grading/refs/<case>.py` | the reference solution of each case in a machine-checkable form (canonical atoms, exact and finite-law evaluation, controls) |
| `grading/` | `finite_law.py` and `oracle.py` (finite-law evaluation), `symbolic.py` (symbolic equality), `controls.py` (named wrong-answer controls) |
| `tests/` | audit tests of the references |

## Audit of the references

No model call is involved; the checks are local and deterministic.

```
cd benchmarks/llm_alone_lit40
python3 -m unittest discover -s tests -p 'test_grading_*.py'      # slow: run on a compute node
```

The tests check that all 40 references load (36 with an influence function, 4 obstructions), that every control named in
`cases.v1.yaml` exists, that every finite-law reference agrees with its independent numeric oracle, and that every in-model
control is numerically refuted. The references are part of this repository and independent of the `autoeif` package;
`experiments/module_replacement/b/` uses them to convert candidate formulas to the system's alphabet (bridges).
