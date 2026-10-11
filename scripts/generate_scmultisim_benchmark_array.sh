#!/usr/bin/env bash
set -euo pipefail

BENCHMARK_ROOT="${BENCHMARK_ROOT:-/work/magroup/shahula/spatiotemporal_transcriptomics_integration/data/scmultisim_popari_stamp_benchmark}"

uv run --extra benchmark python scripts/generate_scmultisim_diffusion.py \
  task_index="${SLURM_ARRAY_TASK_ID}" \
  benchmark_root="${BENCHMARK_ROOT}" \
  overwrite=true
