#!/usr/bin/env bash
# One task of the regression-suite array (protocol M2-S2-FROZEN-01): executes exactly one registered case
# (task 0-19 = M2F01-M2F20, task 20-39 = S2F01-S2F20) against the checkout this
# script lives in, and writes the per-case journal, JUnit XML, log, exit code and source.txt (case,
# node, Slurm job, tree ids of src/ and runner/).
#
# Usage (sbatch from the repository root: sbatch spools the script, so the checkout is found from SLURM_SUBMIT_DIR; 40 tasks):
#   export PYTHON=/path/to/python          # an environment with the package deps
#   export FROZEN_OUTPUT_ROOT=/abs/dir     # must exist; per-task trees are created in it
#   sbatch --array=0-39 benchmarks/regression_suite/runner/run_frozen_array.sh
# Without Slurm: SLURM_ARRAY_TASK_ID=<0-39> bash .../run_frozen_array.sh
set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?task index 0-39 required}"
: "${PYTHON:?set PYTHON to the interpreter to use}"
: "${FROZEN_OUTPUT_ROOT:?set FROZEN_OUTPUT_ROOT to an existing absolute directory}"
[[ "$SLURM_ARRAY_TASK_ID" =~ ^([0-9]|[12][0-9]|3[0-9])$ ]] || { echo "bad task id" >&2; exit 2; }
case "$FROZEN_OUTPUT_ROOT" in /*) ;; *) echo "FROZEN_OUTPUT_ROOT must be absolute" >&2; exit 2;; esac
test -d "$FROZEN_OUTPUT_ROOT" && test ! -L "$FROZEN_OUTPUT_ROOT"

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/benchmarks/regression_suite/runner/run_frozen_array.sh" ]; then
    here="$SLURM_SUBMIT_DIR/benchmarks/regression_suite/runner"   # sbatch spools the script
fi
repo=$(cd -- "$here/../../.." && pwd -P)
[ -f "$repo/benchmarks/regression_suite/runner/test_registered_cases.py" ] || { echo "checkout not found: submit from the repository root" >&2; exit 2; }

if (( SLURM_ARRAY_TASK_ID < 20 )); then
    printf -v case_id 'M2F%02d' "$((SLURM_ARRAY_TASK_ID + 1))"
else
    printf -v case_id 'S2F%02d' "$((SLURM_ARRAY_TASK_ID - 19))"
fi
node="benchmarks/regression_suite/runner/test_registered_cases.py::test_frozen_variant[$case_id]"
back="$FROZEN_OUTPUT_ROOT/$case_id"
mkdir -- "$back"   # a case directory is never overwritten
mkdir -- "$back/journal"
# git tree ids of the working-tree src/ and runner/ (equal to `git rev-parse <commit>:src` of a commit of this tree)
src_tree=$("$PYTHON" -I "$here/tree_id.py" "$repo" src)
runner_tree=$("$PYTHON" -I "$here/tree_id.py" "$repo" benchmarks/regression_suite/runner)
{
    printf 'case_id=%s\nnode=%s\n' "$case_id" "$node"
    printf 'array_task_id=%s\nslurm_job_id=%s\n' "$SLURM_ARRAY_TASK_ID" "${SLURM_JOB_ID:-none}"
    printf 'src_tree=%s\nrunner_tree=%s\n' "$src_tree" "$runner_tree"
} > "$back/source.txt"

export AUTOEIF_REGRESSION_SUITE=1 AUTOEIF_REGRESSION_SUITE_OUTPUT="$back/journal"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo/src:$repo"
cd -- "$repo"
set +e
"$PYTHON" -m pytest -p no:cacheprovider -q "$node" --junitxml="$back/junit.xml" > "$back/pytest.log.txt" 2>&1
rc=$?
set -e
# the JUnit file names the execution host; the record keeps no machine name
[ -f "$back/junit.xml" ] && sed -i 's/ hostname="[^"]*"/ hostname="node"/' "$back/junit.xml"
printf '%s\n' "$rc" > "$back/exit.txt"
exit "$rc"
