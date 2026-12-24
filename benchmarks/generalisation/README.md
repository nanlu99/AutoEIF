# Generalisation benchmark

Items H01-H27 (H04 and H06 are not part of the group; H13 and H14 have `a` and `b`
variants), one module per item in `dev/`. The items are public: they may be read and
re-run at any time.

Each dev item is one module `dev/Hxx_<slug>.py` exposing `ITEM` (metadata,
expected label, `counted`) and `CASE` (the corpus `CaseDefinition`: how to ask
AutoEIF through a public surface, plus an AutoEIF-free numeric plan). The
reference EIF is a plain function on a finite law, written from the source paper's
printed formula, never from AutoEIF's derivation code. The corpus harness
(`benchmarks/literature_eif/harness`) scores them unchanged.

Run (no language model is called):

```
python scripts/run_generalisation_dev.py --list
python scripts/run_generalisation_dev.py --item H03 --out DIR   # one JSON row per item, 600 s budget per item
python scripts/run_generalisation_dev.py --out DIR              # all items
python scripts/run_generalisation_dev.py --summarise DIR        # aggregate DIR/rows/*.json into DIR/summary.json
```

`--item` may be repeated, `--budget` sets the per-item budget in seconds and
`--formal` also runs the Lean layer. See `dev/HOWTO_ADD_ITEM.md` for adding an item.

Items with a weak or unresolved transcription field carry `counted=False` and
a reason; they are run and reported but excluded from the group totals.
