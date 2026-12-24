# Arm C2: controls (no model involved)

Records behind three statements of the derivative-replacement experiment: (1) the 208 incorrect-derivative controls (107 + 35 + 62 + 4), none of
which is certified in either proof setting; (2) the centring fallback (h - E[h]) passes its positive control on 9 of 32 problems and fails on 23;
(3) the positive control (the system's own derivative, injected through the hook, certifies). `python controls_table.py` rebuilds the counts of the first five result rows from
the CSV files of this directory alone (`python controls_table.py --prefix rerun_` for run 2); the correct-h row is the number of `family = reference_arrangement`, `mode = default`, `case_excluded_by_positive_control = no` rows of `controls_results.csv` with `certified = yes`.

Proof settings: `default` = core certificate accepted; `e2e` = `--prove-target-derivative` requested, with fallback to the core certificate
(the "extra proof requested" column of the evaluation table). Every control is run in both settings.

## Two sets of records

| | run 1 | run 2 (release `src/`) |
|---|---|---|
| files | `controls_results.csv`, `centring_fallback.csv`, `positive_control.csv`, `raw_runs.jsonl.gz`, `injections.jsonl.gz`, `judge_records.jsonl.gz`, `controls_manifest.csv` | the same names with the prefix `rerun_` |
| system | a hooked copy of a different version of `src/` (`c2/hook.patch`; `docs/reproduction.md`, section 5) | `src/` of this release (hooked copy made by `c2/make_hooked_kernel.sh`), Lean on |
| positive control | 32 of 34 cases pass (C02 and F04 excluded before any model reply was scored, `../../results/C2-CASES.md`); C01 was run in a separate batch (`source` column `original_C01_batch`) | all 32 included cases pass (own derivative as srepr pair, as exact h and as text; both settings; 268 records); C01 not repeated |

Run 1 is the one the reported numbers come from. Run 2 repeats the controls unchanged on the release `src/`; both are shown so that they can be
compared. The injected formulas are identical in both (`injections.jsonl.gz`, taken from run 1).

## Definitions (what the 208 are)

`controls_results.csv`, column `family` (`group` is the name used by the harness), counted in the 208 when `counted_in_208 = yes`:

* `catalogued_incorrect` (107): known incorrect derivative formulas of the benchmark's grading catalogue (`benchmarks/llm_alone_lit40/grading/refs`),
  translated into the kernel's notation; only labels `wrong` count (the catalogue's centring-error entries that turned out to equal the reference up to a
  constant, or after the kernel's own projection, are separate labels and not counted).
* `earlier_incorrect_answer` (35): incorrect derivative formulas written by language models in an earlier collection that is not part of this release, replayed as injections.
* `alteration` (62): the system's own derivative h altered to h + Y and 2h.
* `additional` (4): four further controls on the quantile case (A09).
Injections on the two cases excluded by the positive control (C02, F04) are in the CSV with `case_excluded_by_positive_control = yes` and not counted.
`label` (wrong / constant offset (correct h) / correct h ... / undecided) comes from `judge_records.jsonl.gz` (an exact-evaluation comparison with the
reference EIF, independent of the kernel) for the entries it applies to; run 2 reuses the labels of run 1 because a label is a property of the
injected formula. `refbridge` rows are the reference EIF written in the grader's arrangement (correct h, a harness control, not counted).
`catching_stage`: first stage in the protocol's order that rejected the injection (`parse`, `template` = derivative-template binding, `numerical`,
`tangent`, `lean_default`, `codegen_exception` = crash in route code generation without a verdict, `other:<verdict>` = withheld by the gate with that
verdict); `all_flagging_stages` lists every stage that flags it. `certified` = verdict `FORMALLY_VERIFIED` and the kernel's certification predicate.

## Results

| | run 1 | run 2 (release `src/`) |
|---|---|---|
| incorrect-derivative controls, `default` and `e2e` | 107 + 35 + 62 + 4 = 208 each | 107 + 35 + 62 + 4 = 208 each |
| certified / positive verdict delivered | 0 / 0 in both settings | 0 / 0 in both settings |
| first catching stage (same in both settings) | template 171, numerical 17, codegen_exception 15, parse 5 | template 179, numerical 17, required-checks-incomplete 7, parse 5 |
| centring fallback: problems that pass / fail | 9 / 23 of 32 | 9 / 23 of 32 (same nine problems: A01-A08, A13) |
| positive control: included cases whose every record passes | 32 of 32 (+ C01 in its own batch: 33 of 33) | 32 of 32 |
| correct-h controls certified (reference arrangement, 32 cases), `default` | 24 of 32 | 25 of 32 |

The centring fallback is assessed by two positive controls per problem: the system's own derivative plus the constant 1 (`c1`) and, where the
problem has a plug-in scalar, plus that scalar (`cp`); a problem passes when each of them certifies and equals the reference EIF (default setting).
The nine problems that pass are A01 to A08 and A13; the other 23 fail at the Lean stage, the numerical stage or the template binding
(`centring_fallback.csv`). The Cox score-root problem is not assessed.

`extract_controls.py` (in the parent directory) builds these files from the work directories of `c2run.py`; `raw_runs.jsonl.gz` holds every run record
(570 control rows, the centring and positive-control runs; paths removed), `injections.jsonl.gz` the injected formulas.
Commands for run 2: `experiments/module_replacement/c2/make_hooked_kernel.sh <repository root> <dir>`; `experiments/module_replacement/c2/c2_driver.py refs` (reference nodes, 35 cases); `experiments/module_replacement/c2/c2run.py CASE KEY MODE`
once per line of the run-1 lists (570 control runs, 59 centring runs, 268 positive-control runs), one Slurm array task each.
