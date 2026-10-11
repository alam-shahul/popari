#!/usr/bin/env bash
#SBATCH --job-name=simulation-benchmark
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail

: "${EXPERIMENT:?Set EXPERIMENT to an experiment config such as hierarchical.}"
: "${METHOD:?Set METHOD to a method defined by the benchmark config.}"
: "${SLURM_ARRAY_TASK_ID:?Submit this script as a SLURM array.}"
OVERWRITE="${OVERWRITE:-false}"

REPO=/work/magroup/shahula/spatiotemporal_transcriptomics_integration/Popari
cd "${REPO}"

uv run --extra benchmark --extra wandb python scripts/run_simulation_benchmark.py \
    experiment="${EXPERIMENT}" \
    method="${METHOD}" \
    task_index="${SLURM_ARRAY_TASK_ID}" \
    overwrite="${OVERWRITE}"
