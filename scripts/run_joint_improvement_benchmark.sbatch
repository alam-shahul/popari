#!/usr/bin/env bash
#SBATCH --job-name=joint-k11
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail

: "${METHOD:?Set METHOD to popari, nmf, spicemix-j, spicemix-d, stamp, or inspire.}"
: "${SLURM_ARRAY_TASK_ID:?Submit this script as a SLURM array.}"

REPO=/work/magroup/shahula/spatiotemporal_transcriptomics_integration/Popari
cd "${REPO}"

uv run --extra benchmark --extra wandb python scripts/run_joint_improvement_benchmark.py \
    --method "${METHOD}" \
    --task-index "${SLURM_ARRAY_TASK_ID}"
