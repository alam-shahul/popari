#!/usr/bin/env bash
#SBATCH --job-name=runtime-data
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail

: "${SLURM_ARRAY_TASK_ID:?Submit this script with one array task per experiment specification.}"
EXPERIMENT="${EXPERIMENT:-runtime_scaling}"
OVERWRITE="${OVERWRITE:-false}"

REPO=/work/magroup/shahula/spatiotemporal_transcriptomics_integration/Popari
cd "${REPO}"

uv run --extra benchmark python scripts/generate_runtime_benchmark.py \
    experiment="${EXPERIMENT}" \
    task_index="${SLURM_ARRAY_TASK_ID}" \
    overwrite="${OVERWRITE}"
