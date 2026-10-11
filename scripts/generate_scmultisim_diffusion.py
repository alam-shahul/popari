"""Generate one balanced scMultiSim spatial-diffusion cohort."""

import os
from pathlib import Path

import hydra
import scmultisim
from omegaconf import DictConfig, OmegaConf

from popari.benchmark import prepare_scmultisim_case
from scripts.scmultisim_benchmark import experiment_dir, generate_raw_scmultisim_outputs


def resolve_diffusion_task(config: DictConfig, task_index: int) -> int:
    """Map one array index to a diffusion cohort."""

    cohorts = [int(value) for value in config.cohorts]
    if not 0 <= task_index < len(cohorts):
        raise ValueError(f"task index must be between 0 and {len(cohorts) - 1}; got {task_index}.")
    return cohorts[task_index]


def compose_diffusion_case(config: DictConfig, cohort: int) -> DictConfig:
    """Compose one balanced diffusion experiment from the packaged template."""

    config_root = Path(scmultisim.__file__).resolve().parent / "config"
    base = OmegaConf.load(config_root / "config.yaml")
    experiment = OmegaConf.load(
        config_root / "experiment" / "spatial_diffusion_no_cci_phyla5_multisample.yaml",
    )
    experiment.name = str(config.collection_name)

    population_sizes = [int(size) for size in config.discrete_pop_size]
    num_cells = int(config.num_cells)
    if sum(population_sizes) != num_cells:
        raise ValueError("discrete_pop_size must sum to num_cells.")

    experiment.options.num_genes = int(config.num_genes)
    experiment.options.num_cells = num_cells
    experiment.options.num_cifs = int(config.num_cifs)
    experiment.options.cif_sigma = float(config.cif_sigma)
    experiment.options.diff_cif_fraction = float(config.diff_cif_fraction)
    experiment.options.vary = str(config.vary)
    experiment.options.intrinsic_noise = float(config.intrinsic_noise)
    experiment.options.discrete_min_pop_size = int(config.discrete_min_pop_size)
    experiment.options.discrete_pop_size = population_sizes
    experiment.options.cci["start.layer"] = num_cells

    experiment.spatial_diffusion.times = [float(value) for value in config.diffusion_times]
    experiment.spatial_diffusion.replicates_per_time = int(config.replicates_per_time)
    experiment.spatial_diffusion.cohort = int(cohort)

    return OmegaConf.merge(
        base,
        {
            "experiment": experiment,
            "benchmark_root": str(config.benchmark_root),
            "overwrite": bool(config.overwrite),
        },
    )


def generate_from_config(config: DictConfig) -> Path:
    """Generate and canonicalize one configured diffusion cohort."""

    task_index = config.task_index
    if task_index is None:
        task_index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))
    cohort = resolve_diffusion_task(config, int(task_index))
    simulation_config = compose_diffusion_case(config, cohort)
    raw_paths = generate_raw_scmultisim_outputs(simulation_config)
    output_path = experiment_dir(simulation_config) / "processed_dataset.h5ad"
    prepare_scmultisim_case(raw_paths, output_path)
    print(
        f"saved spatial-diffusion cohort: {output_path} "
        f"(diff_cif_fraction={float(config.diff_cif_fraction):g}, cohort={cohort})",
    )
    return output_path


@hydra.main(config_path="../configs", config_name="generate_scmultisim_diffusion", version_base="1.3")
def main(config: DictConfig) -> None:
    """Hydra entry point."""

    generate_from_config(config)


if __name__ == "__main__":
    main()
