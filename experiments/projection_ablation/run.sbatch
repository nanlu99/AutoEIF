#!/bin/bash
# Generic example only: adapt partition, memory, time and environment to your site.
# One job array task per reference specification: the unchanged kernel (with real Lean) on one of the 35 specifications with module M3 bypassed.
# Prepare first:  experiments/projection_ablation/make_hooked_kernel.sh $PWD HOOKED ;  ls experiments/module_replacement/data/ref_specs | grep -v __ | sed 's/\.json$//' > cases.txt
# Submit:  sbatch --export=ALL,REPO=$PWD,HOOKED=$PWD/HOOKED,OUT=$PWD/m3_off_runs,CASES=$PWD/cases.txt experiments/projection_ablation/run.sbatch
#SBATCH --job-name=m3-off
#SBATCH --partition=YOUR_PARTITION
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=1-35
set -euo pipefail
# set up the Lean toolchain for your site here (the kernel needs Lean for the formal step)
export PYTHONDONTWRITEBYTECODE=1
export AUTOEIF_M3_OFF=1                                   # the only difference to the normal kernel: M3 is bypassed
cd "${HOOKED:?set HOOKED to the hooked kernel directory}"
export PYTHONPATH="$HOOKED/src:$HOOKED"
CASE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${CASES:?set CASES to the case list}")
python -m experiments.module_replacement.d_kernel_run "${REPO:?set REPO}/experiments/module_replacement/data/ref_specs/$CASE.json" "${OUT:?set OUT}/$CASE"
