#!/bin/bash
# Oracle acceptance test (real Lean).  Run:  sbatch --wait experiments/spec_validation/oracle.sbatch   (set REPO, HOOKED, ORACLE_DIR, see below)
# Order of work: truth (M1 on every input) -> perfect replies -> queue -> hooked-system array via nested sbatch --wait -> resolve -> check -> score.
#SBATCH -J m1llm-oracle
#SBATCH -p YOUR_PARTITION
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH -t 06:00:00
# Generic example: adapt partition, memory, time and the environment to your site (set up the Lean toolchain where marked).
# Variables: REPO (this repository), HOOKED (directory from make_hooked_kernel.sh), ORACLE_DIR (work directory),
#            PY (python with the dependencies), ARM_E_RUNS (arm-E reference runs, default: the data/ref_runs of the module-replacement experiment).
set -e
REPO=${REPO:-$PWD}; HOOKED=${HOOKED:?set HOOKED to the hooked system directory}; O=${ORACLE_DIR:?set ORACLE_DIR to a work directory}
PY=${PY:-python}
ARM_E_RUNS=${ARM_E_RUNS:-$REPO/experiments/module_replacement/data/ref_runs}
export M1LLM_INPUTS=${M1LLM_INPUTS:-$REPO/experiments/spec_validation/inputs} M1LLM_REPLIES=$O/replies M1LLM_RAW=$O/noraw M1LLM_WORK=$O/work
# set up the Lean toolchain for your site here (the system needs Lean for the formal step)
cd "$REPO"; mkdir -p "$O" "$M1LLM_WORK"
export PYTHONPATH=$REPO:$REPO/src
$PY -m experiments.spec_validation.truth $O/truth.json
$PY -m experiments.spec_validation.oracle $O/truth.json
$PY -m experiments.spec_validation.prepare oracle
N=$(wc -l < $M1LLM_WORK/queue.txt)
echo "system runs queued: $N"
if [ "$N" -gt 0 ]; then
  sbatch --wait --array=0-$((N-1)) -o $O/array-%A_%a.out --export=ALL,REPO=$REPO,HOOKED=$HOOKED,STEP=1,M1LLM_WORK=$M1LLM_WORK $REPO/experiments/spec_validation/run_array.sbatch
fi
PYTHONPATH=$REPO:$HOOKED/src $PY -m experiments.spec_validation.run_one --list $M1LLM_WORK/attempts.txt --no-kernel
$PY -m experiments.spec_validation.oracle_check $O/truth.json $ARM_E_RUNS | tee $O/oracle_check.txt
M1LLM_BASELINE=$O/baseline.json M1LLM_ARME=$ARM_E_RUNS $PY -m experiments.spec_validation.score $O/truth.json $O/score oracle | tee $O/score.txt
