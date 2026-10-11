#!/usr/bin/env bash
#SBATCH --job-name=scmultisim-spatial-mixing
#SBATCH --output=slurm-scmultisim-spatial-mixing-%A_%a.out
#SBATCH --error=slurm-scmultisim-spatial-mixing-%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -euo pipefail

uv run --extra benchmark python scripts/generate_scmultisim_spatial_mixing.py \
  task_index="${SLURM_ARRAY_TASK_ID}"
