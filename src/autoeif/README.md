# autoeif (package)

The AutoEIF package: spec parser, symbolic compiler and canonical IR (`ir.py`, `spec.py`, `lift.py`), tangent spaces
(`tangent/`), numerical falsification (`numeric*.py`), Lean routes and certificate handling (`formal/`), the output
gate and reports, and the command line (`cli.py`, entry point `autoeif`). `pipeline.py` is the public pipeline;
`_pipeline/` is its internal compiler. Language-model assistance (`assist_*.py`, `nl.py`, `runtime_providers.py`) is
optional and never determines acceptance; `lean_assist/` is the separate `lean-assist` command (a model writes a Lean
statement and proof; an LLM-assisted result, never `FORMALLY_VERIFIED`; see `docs/lean-assist.md`).

The layered model, the invariants and the public interfaces are in [ARCHITECTURE.md](../../ARCHITECTURE.md); the API
reference is in [`docs/api/`](../../docs/api/).
