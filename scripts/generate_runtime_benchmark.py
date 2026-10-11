"""Generate one scMultiSim runtime-scaling dataset."""

import math
import os
from pathlib import Path

import anndata as ad
import hydra
from omegaconf import DictConfig, OmegaConf

from popari.benchmark import prepare_scmultisim_case
from scripts.generate_scmultisim_diffusion import compose_diffusion_case
from scripts.scmultisim_benchmark import experiment_dir, generate_raw_scmultisim_outputs


def runtime_specs(config: DictConfig) -> list[dict]:
    """Return the ordered runtime-scaling dataset specifications."""

    generation = config.generation
    cohort = int(generation.cohort)
    specs = [
        {
            "axis": "cells_per_sample",
            "scale": int(num_cells),
            "num_cells": int(num_cells),
            "replicates_per_time": int(generation.fixed_replicates_per_time),
            "cohort": cohort,
        }
        for num_cells in generation.cells_per_sample_values
    ]
    specs.extend(
        {
            "axis": "num_samples",
            "scale": len(generation.diffusion_times) * int(replicates),
            "num_cells": int(generation.fixed_cells_per_sample),
            "replicates_per_time": int(replicates),
            "cohort": cohort,
        }
        for replicates in generation.replicates_per_time_values
    )
    for spec in specs:
        spec["dataset_id"] = f"{spec['axis']}_{spec['scale']}_cohort_{cohort}"
    return specs


def resolve_runtime_task(config: DictConfig, task_index: int) -> dict:
    """Resolve one generation task index."""

    specs = runtime_specs(config)
    if not 0 <= task_index < len(specs):
        raise ValueError(f"task index must be between 0 and {len(specs) - 1}; got {task_index}.")
    return specs[task_index]


def compose_runtime_case(config: DictConfig, spec: dict) -> DictConfig:
    """Compose one runtime case from the canonical diffusion generator."""

    generation = config.generation
    num_cells = int(spec["num_cells"])
    num_cell_types = int(generation.num_cell_types)
    if num_cells % num_cell_types:
        raise ValueError("Runtime num_cells must be divisible by num_cell_types.")
    reference_cells = int(generation.reference_cells_per_sample)
    reference_grid_size = int(generation.reference_grid_size)
    if reference_cells <= 0 or reference_grid_size <= 0:
        raise ValueError("Runtime reference cell count and grid size must be positive.")
    grid_size = math.ceil(reference_grid_size * math.sqrt(num_cells / reference_cells))
    data_root = Path(config.data_root).resolve()
    generation_config = OmegaConf.create(OmegaConf.to_container(generation, resolve=True))
    generation_config.benchmark_root = str(data_root.parent)
    generation_config.collection_name = data_root.name
    generation_config.overwrite = bool(config.overwrite)
    generation_config.cohorts = [int(spec["cohort"])]
    generation_config.num_cells = num_cells
    generation_config.replicates_per_time = int(spec["replicates_per_time"])
    generation_config.discrete_pop_size = [num_cells // num_cell_types] * num_cell_types
    simulation_config = compose_diffusion_case(generation_config, int(spec["cohort"]))
    simulation_config.experiment.options.cci["grid.size"] = grid_size
    simulation_config.benchmark_variant = str(spec["dataset_id"])
    return simulation_config


def generate_from_config(config: DictConfig) -> Path:
    """Generate and prepare one runtime-scaling dataset."""

    task_index = config.task_index
    if task_index is None:
        task_index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))
    spec = resolve_runtime_task(config, int(task_index))
    simulation_config = compose_runtime_case(config, spec)
    case_directory = experiment_dir(simulation_config)
    output_path = case_directory / "processed_dataset.h5ad"
    config_path = case_directory / "config.yaml"
    if output_path.is_file() and config_path.is_file() and not config.overwrite:
        print(f"using cached runtime dataset: {output_path}")
        return output_path

    raw_paths = generate_raw_scmultisim_outputs(simulation_config)
    prepare_scmultisim_case(raw_paths, output_path)
    dataset = ad.read_h5ad(output_path)
    dataset.uns["runtime_benchmark"] = dict(spec)
    temporary_path = output_path.with_suffix(".h5ad.tmp")
    dataset.write_h5ad(temporary_path)
    temporary_path.replace(output_path)

    resolved = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    resolved["runtime_benchmark"] = spec
    resolved["result_directory"] = str(case_directory)
    OmegaConf.save(resolved, config_path)
    print(f"saved runtime dataset: {output_path}")
    return output_path


@hydra.main(config_path="../configs", config_name="generate_runtime_benchmark", version_base="1.3")
def main(config: DictConfig) -> None:
    generate_from_config(config)


if __name__ == "__main__":
    main()
