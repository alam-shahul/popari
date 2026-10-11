#!/usr/bin/env bash
#SBATCH --job-name=runtime-benchmark
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail

: "${METHOD:?Set METHOD to popari, nmf, stamp, or inspire.}"
: "${SLURM_ARRAY_TASK_ID:?Submit this script with one array task per generated dataset.}"
EXPERIMENT="${EXPERIMENT:-runtime_scaling}"
OVERWRITE="${OVERWRITE:-false}"

REPO=/work/magroup/shahula/spatiotemporal_transcriptomics_integration/Popari
cd "${REPO}"

uv run --extra benchmark --extra wandb python scripts/run_simulation_benchmark.py \
    experiment="${EXPERIMENT}" \
    method="${METHOD}" \
    task_index="${SLURM_ARRAY_TASK_ID}" \
    overwrite="${OVERWRITE}"
