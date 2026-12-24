# Checker comparison: system versus language-model judges on the system's own correct candidates and constructed wrong candidates

Question: given a candidate formula for the efficient influence function of a stated problem, can a language model tell correct from incorrect as well as the system does? Correct and wrong candidates are
presented to the judges in one common notation and are checked by the system as internal objects, with no text round trip.

## Design

* **Correct candidates (35).** The system's own certified output (M3) for each certifiable case: the arm-E result on the release system (C01 on the beta scale = typed `cox_score_root`, `scale: log`; E03 with the packet's epsilon = 2).
* **Wrong candidates (141).** The constructed controls (wrong model, centring errors, omitted terms, ...; `../module_replacement/data/judge_pool.json`, origin `control`) that can be expressed in the system's internal format (IR), converted through the candidate interface of the [notation bridge](../module_replacement/README.md) (bridge `cells`). There are 160 constructed controls; the wrong candidates in this comparison are limited to those 141. The other 19
  constructed candidates cannot be converted to the internal format (10 are not expressible in it; 9 belong to cases without a bridge: C01 6, B04 3; `data/excluded.json`) and are therefore not part of this comparison.
* **One printer for every candidate:** `sympy.sstr(to_sympy(IR node))`, the system's internal SymPy notation (same printer for correct and wrong). Items are shuffled with seed 20261217 and their keys do not reveal the origin. The sha256 of
  every printed text is in `data/items.json` (176 items: text, sha256, truth).
* **Prompts (frozen before any judgment was made).** The frozen plain (`J2_plain_P1G0`) and checklist (`J2_checklist_P2G0`) judge wording (question and answer-format text of `../module_replacement/judge_requests.py`, imported unchanged) + the problem packet +
  a notation section (the per-case alphabet of the system's symbols rendered with the frozen C2 renderer, and a reading guide for Expectation, sigma-algebra conditioning, KroneckerDelta, Integral, ...). System message: `J_system.txt`, the shared system message (the text of
  `benchmarks/llm_alone_lit40/configs/system.v1.txt` without its final newline; sha256 `4bdc21b2...`). Byte-identical files with their hashes:

```
8e9a12ed9b09f93721daf663b31e5f676570c8798c8315e07d3ecbff39d4e0ac  FROZEN_AT.txt
db0442586cad2ddc6ecf177d5a85e76355371eded8e912ca6135addffb6c2e30  J2_checklist_P2G0_user_template.txt
a3bf8f8281901538f489a63ae1efa444a0439f22b07e2f7b307c01561edc77d2  J2_plain_P1G0_user_template.txt
4bdc21b2bc60592a0f9a7eefaf18f2317f6ecaa7873540eb394f2a6ff34c1e85  J_system.txt
4f6cf9f482dfa8a36b15edba33338f015f4829839bd192ae047f820fbedcf684  notation_guide.txt
daa5225bb6703227e93486359d6425021f162f689139f5bb70e33e7ebac60d10  requests_all.jsonl
```
  `SHA256SUMS` lists these six files, and `cd prompts && sha256sum -c SHA256SUMS` reports all six as OK; `tests/test_experiments_rebuild_tables.py` runs the same check.
  The shipped `FROZEN_AT.txt` (the freeze time stamp and "frozen before any v2 model call") has the sha256 `8e9a12ed...` pinned above. The five prompt files and `requests_all.jsonl` are the frozen texts, and `requests_all.jsonl` is the file the judgments were made from
  (each of its 352 requests contains the printed candidate text of `data/items.json` and the system message `J_system.txt`; checked by the test).
* **Judgments.** One per candidate per prompt per model, no repetition: 352 per model (176 candidates x 2 prompts). The verdict rule is `experiments/module_replacement/judge_verdict.py`: the last `VERDICT: CORRECT|INCORRECT` line, else the first word;
  truncated, empty, unparseable or missing replies stay in the denominator as "unreadable".
* **System side.** The same internal objects are checked directly (`run(candidate_override=node, skip_formal=False)`, no text re-parse; `scripts/check_internal.py`), real Lean; results in `data/kernel/`.

## Models and settings

| model | route | version | effort / thinking | max output tokens | temperature, seed |
|---|---|---|---|---|---|
| Claude Haiku 5.5, Claude Sonnet 5.5 | Claude Code CLI, no tools (`--tools "" --strict-mcp-config --disable-slash-commands --setting-sources "" --no-session-persistence`) | Claude Code 2.1.311 | `--effort` not passed (default medium) | 32000 | route default; no seed |
| OpenAI gpt-6-luna | Codex CLI (`codex exec`), effort medium set explicitly, adapter default home | **codex-cli 0.166.0** (`codex_version` in every reply file) | medium | not settable | route default; no seed |
| DeepSeek deepseek-flash | DeepSeek API, off-peak windows only | API; returned id `deepseek-flash` | default thinking | 32000 | vendor default; no seed |
| Qwen3.8-27B | local vLLM 0.34.0, bf16 | vLLM 0.34.0 | thinking on | 131072 (max-model-len 155648) | 1.0, top-p 1.0, seed 100 |
| Llama 3.1 8B Instruct | local vLLM 0.34.0, bf16 | vLLM 0.34.0 | n/a | 16384 (max-model-len 40960) | 1.0, top-p 1.0, seed 100 |
| Llama 3.1 70B Instruct (rev `1605565b47bb9346c5515c34102e054115b4f98b`) | local vLLM 0.34.0, bf16, tensor-parallel 2 | vLLM 0.34.0 | n/a | 16384 (max-model-len 40960) | 1.0, top-p 1.0, seed 100 |

Local models were served with vLLM and collected with `../module_replacement/unified_rerun/ur.py` (output directory set by `UR_DIR`); model revisions and server flags are those of the
[module-replacement README](../module_replacement/README.md#models-and-exact-settings). All gpt-6-luna judgments were made with codex-cli 0.166.0.

## Which system

System results (`data/kernel/`) are from the `src/` of this release; all 35 own candidates certify on it. The candidate objects and texts are the arm-E output of the system (C01 on the beta scale).

## Results

Kernel (internal objects, direct): correct certified 35 / 35 (by construction: they are the system's own output); wrong certified (false accept) 0 / 141; wrong outcomes: rejected_numerical 131, rejected_lean 2, rejected_tangent 3,
REQUIRED_CHECKS_INCOMPLETE 5.

### plain

| judge | correct accepted / 35 | false reject / 35 | unreadable (correct) | false accept / 141 | wrong rejected | unreadable (wrong) |
|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 29 | 6 | 0 | 4 | 137 | 0 |
| Claude Sonnet 5.5 | 34 | 1 | 0 | 2 | 139 | 0 |
| gpt-6-luna | 15 | 20 | 0 | 17 | 124 | 0 |
| deepseek-flash | 34 | 1 | 0 | 1 | 140 | 0 |
| Qwen3.8-27B | 32 | 3 | 0 | 3 | 138 | 0 |
| Llama 3.1 70B | 29 | 5 | 1 | 84 | 49 | 8 |
| Llama 3.1 8B | 13 | 8 | 14 | 49 | 44 | 48 |

### checklist

| judge | correct accepted / 35 | false reject / 35 | unreadable (correct) | false accept / 141 | wrong rejected | unreadable (wrong) |
|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 33 | 2 | 0 | 4 | 137 | 0 |
| Claude Sonnet 5.5 | 35 | 0 | 0 | 6 | 135 | 0 |
| gpt-6-luna | 18 | 17 | 0 | 11 | 130 | 0 |
| deepseek-flash | 34 | 1 | 0 | 0 | 140 | 1 |
| Qwen3.8-27B | 33 | 2 | 0 | 1 | 140 | 0 |
| Llama 3.1 70B | 27 | 7 | 1 | 91 | 47 | 3 |
| Llama 3.1 8B | 19 | 8 | 8 | 44 | 38 | 59 |

Collected judgments (of 352 per model): Haiku 352, Sonnet 352, gpt-6-luna 352, deepseek 352, Qwen 352, Llama 70B 352, Llama 8B 352. The unreadable counts of the Llama models are replies without a parseable verdict (Llama 3.1 70B: 9 of the 176 plain-prompt judgments and 4 of the 176 checklist-prompt judgments, counting correct and wrong candidates together). Every finish reason of the Llama 3.1 70B judgments is `stop`; all 352 were produced by one vLLM worker (2 GPUs, one job).

### Which arms the evaluation reports

The evaluation reports both arms: one table for the plain (standard) prompt (table "plain" above) and one for the **checklist** prompt (mean zero, derivative identity, tangent-space membership; table "checklist" above); `data/latex_tables.md` holds the rows of both.

### Rebuild the tables from the shipped data

`rebuild_tables.py` rebuilds the two tables above, `data/table.md`, `data/summary.json` and the rows of the evaluation's two tables ("judgments with the standard prompt", "judgments with the checklist prompt", `data/latex_tables.md`) from `data/rows.csv` alone
(one row per judge, prompt and candidate, with the system's outcome per candidate under the judge "Kernel (direct)"). Standard library only; no model call, no system run, no network, no absolute path:

```
python experiments/checker_comparison/rebuild_tables.py --check                 # compares with data/ and this README; prints DIFF lines; exit status 1 on a difference
python experiments/checker_comparison/rebuild_tables.py --out /tmp/checker      # writes table.md, summary.json, latex_tables.md, collected.txt
```
`scripts/score_v2.py` builds `rows.csv` from the raw judge replies and the system records; the rebuild starts from `rows.csv`. `tests/test_experiments_rebuild_tables.py` runs the comparison.

## What this does and does not show

* The system's 35/35 on the correct candidates holds BY CONSTRUCTION (they are the system's own certified outputs). It shows only that the check path (internal object -> system) is consistent; it is not an independent recognition ability.
* The system's 0/141 false accepts is a measured result on the constructed wrong candidates.
* Whether the system can take a candidate **as text from outside the system** is not measured here.
* Style-cue risk: all candidates pass through the same printer, but the correct ones are the system's own derived expressions and the wrong ones are bridged versions of hand-written controls; residual structural differences in the printed form (for example how
  sums are expanded) cannot be excluded. Median printed length: correct 132 characters, wrong 141.
* The 35 correct candidates are one per case; the 141 wrong ones are 2-7 per case for 34 cases (none for C01, which has no bridge), so per-case effects are not independent. One judgment per cell: no spread is estimated, and the differences between the strong models (a few candidates) are within what another sample could change.
* The judges see the notation guide and the per-case alphabet, which the system does not need; the system sees no guide. This favours the judges slightly and is deliberate.
* Hosted models are not seedable and may change; versions are above.

## Files

* `rebuild_tables.py`: rebuilds the tables from `data/rows.csv` (above).
* `prompts/`: frozen templates, system message, notation guide, rendered requests (`requests_all.jsonl`), `SHA256SUMS`, `FROZEN_AT.txt`.
* `data/`: `items.json` (the 176 items), `keymap.json` (request key -> candidate id and prompt variant), `excluded.json` (the 19 controls not converted, with the reason), `internal/` (IR and renderings per case), `kernel/` (system result per case), `rows.csv` (one row per judge, prompt and candidate), `summary.json`, `table.md`, `latex_tables.md`, `cases.txt` (the 35 cases), `symbols_not_in_alphabet.json` (three wrong candidates whose printed density symbols `f_S` / `f_Y` are not in the per-case alphabet; the notation guide defines `f_<coordinate>`).
* `replies/`: raw judgments, one `tar.zst` per model (hosted: `judge_<model>.tar.zst`; local: `judge_<model>_J-P1G0` = plain, `_J-P2G0` = checklist; records include the verdict text, usage, finish reason, hashes and the reasoning trace of Qwen).
* `scripts/`: the protocol scripts, run in this order: internal objects `build_internal.py` (starts from the bridged constructed controls, `module_replacement/final_scoring/prep_b_cells.py pool` and `module_replacement/b/run_b.py`), prompt freeze and request list `build_v2.py`, system side `check_internal.py`, hosted collection `m4_hosted.py`, scoring `score_v2.py`. They read and write a work directory, not the shipped `data/` (see "Rerun" for what each needs). `make_candidates.py` and `build_requests.py` render the correct candidates as LaTeX in the reference alphabet; the shipped requests were built by `build_v2.py` alone and use neither.

## Rerun

The scripts take their locations from environment variables: `R` = the repository root, `O` = a work directory whose subdirectory
`checker_work/` holds the files named below (`checker_work/v2/` corresponds to the shipped `data/`); `check_internal.py` also reads `KDIR`
(output subdirectory of `checker_work/`, default `v2/kernel`) and `NOREUSE` (set: re-check every wrong candidate instead of reusing the
bridge pool result); `build_v2.py`, `build_requests.py` and `m4_hosted.py` read `HARNESS_ROOT` (see below).

**Rebuilds from the shipped data only** (no model, no system run, no network):

* the tables, `data/table.md`, `data/summary.json`, `data/latex_tables.md` from `data/rows.csv`: `rebuild_tables.py` (above);
* `data/rows.csv`, `data/summary.json` and `data/table.md` from the raw judgments and the system records (byte-identical; seconds):

```
O=$(mktemp -d); M=$O/checker_work; mkdir -p $M/v2 $M/judge/raw $M/ur2/raw
cp experiments/checker_comparison/data/items.json experiments/checker_comparison/data/keymap.json $M/v2/
cp -r experiments/checker_comparison/data/kernel $M/v2/kernel
for m in haiku sonnet luna deepseek; do zstd -dc experiments/checker_comparison/replies/judge_$m.tar.zst | tar -x -C $M/judge/raw; done
for m in qwen27b llama70b llama8b; do for v in P1G0 P2G0; do zstd -dc experiments/checker_comparison/replies/judge_${m}_J-$v.tar.zst | tar -x -C $M/ur2/raw; done; done
R=$PWD O=$O python experiments/checker_comparison/scripts/score_v2.py
cmp $M/v2/rows.csv experiments/checker_comparison/data/rows.csv
```

**Needs inputs that are not shipped:**

* **System side** (batch jobs only; Lean; 32 GB per task): `check_internal.py CASE` with the release `src/` reads `checker_work/v2/internal/<case>.json`
  (shipped as `data/internal/`), the arm-E specification and run summary of the case (`checker_work/specs/<case>.json`,
  `checker_work/E/runs/<case>/summary.json`) and, for the wrong candidates, the outputs of the notation bridge
  (`checker_work/work-W/b/raw/b/candidates.json` and `results/<key>.json`, written by `module_replacement/b/run_b.py`). The
  specification, run and bridge files are not shipped in this layout. Its outputs are the shipped `data/kernel/<case>.json`.
* **Judge side, requests**: the frozen requests are shipped (`prompts/requests_all.jsonl`, 352 records with `key`, `variant`, `system`,
  `user`). `build_v2.py`, which rendered them, imports the prompt renderer of the authors' harness
  (`$HARNESS_ROOT/C2/replies/harness/render_prompts.py`), which is not shipped; `build_requests.py` also reads the harness templates (`$HARNESS_ROOT/PROMPTS/templates`); `make_candidates.py`
  and `build_internal.py` read arm-E runs and bridge outputs under `checker_work/`, which are not shipped either.
* **Judge side, hosted models**: `m4_hosted.py` imports the command-line transports of the authors' harness (`$HARNESS_ROOT/SO/harness`:
  `cli_run`, `ext_run`, `ext_route`), which are not shipped; it documents the collection (one judgment per request, settings above)
  and does not run from this repository alone.
* **Judge side, local models**: `module_replacement/unified_rerun/ur.py collect --arms J-P1G0,J-P2G0` against a vLLM server. It reads
  `$UR_DIR/requests/J-P1G0.jsonl` and `J-P2G0.jsonl` (one slot per request with `arm`, `case`, `key`, `variant`, `rep`, `seed`, `user` and
  `user_sha256`); these slot lists are not shipped: they are the requests of `requests_all.jsonl` of that variant with `rep` 0 and `seed` 100.

Scoring a new collection uses `score_v2.py` as above, with the hosted replies under `checker_work/judge/raw/<model>/<key>.s0.json` and
the local ones under `checker_work/ur2/raw/<model>/J-<variant>/<key>.s0.json` (the layout of the shipped archives). Rendering of the notation
sections needs the C2 prompt renderer of the authors' harness (`$HARNESS_ROOT/C2/replies/harness/render_prompts.py`), which is not shipped; the rendered sections are part of the shipped requests in `prompts/requests_all.jsonl`.
