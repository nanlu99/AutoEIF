#!/bin/bash
# Generic example: adapt partition, memory, time and environment to your site.
# One slice of the system queue per array task (real Lean).  Submit through sbatch only, never on a login node:
#   sbatch --wait --array=0-$(( (N+STEP-1)/STEP - 1 )) --export=ALL,REPO=<repo>,HOOKED=<dir from make_hooked_kernel.sh>,STEP=<attempts per task> \
#          experiments/spec_validation/run_array.sbatch            (N = lines in $M1LLM_WORK/queue.txt from prepare.py)
# Then resolve every attempt (cheap, no kernel):  python -m experiments.spec_validation.run_one --list $M1LLM_WORK/attempts.txt   (also via sbatch)
#SBATCH -J m1llm
#SBATCH -p YOUR_PARTITION
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
# set up the Lean toolchain for your site here
cd "$REPO"
PY=${PY:-python}
STEP=${STEP:-1}
WORKD=${M1LLM_WORK:?set M1LLM_WORK to the work directory}
sed -n "$(( SLURM_ARRAY_TASK_ID * STEP + 1 )),$(( SLURM_ARRAY_TASK_ID * STEP + STEP ))p" "$WORKD/queue.txt" > "$WORKD/slice.$SLURM_ARRAY_JOB_ID.$SLURM_ARRAY_TASK_ID.txt"
PYTHONPATH=$PWD:$HOOKED/src $PY -m experiments.spec_validation.run_one --list "$WORKD/slice.$SLURM_ARRAY_JOB_ID.$SLURM_ARRAY_TASK_ID.txt"
