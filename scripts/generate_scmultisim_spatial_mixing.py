"""Generate one task from the replicated scMultiSim spatial-mixing grid."""

import os
from pathlib import Path

import hydra
import scmultisim
from omegaconf import DictConfig, OmegaConf

from popari.benchmark import prepare_scmultisim_case
from scripts.scmultisim_benchmark import (
    experiment_dir,
    generate_raw_scmultisim_outputs,
    scmultisim_diff_cif_experiment_name,
)


def _fraction_label(value: float) -> str:
    return f"{value:.1f}".replace(".", "_")


def resolve_spatial_mixing_task(config: DictConfig, task_index: int) -> tuple[float, int]:
    """Map one array index to a differential-CIF fraction and cohort."""

    fractions = [float(value) for value in config.diff_cif_fractions]
    cohorts = [int(value) for value in config.cohorts]
    num_tasks = len(fractions) * len(cohorts)
    if not 0 <= task_index < num_tasks:
        raise ValueError(f"task index must be between 0 and {num_tasks - 1}; got {task_index}.")
    fraction_index, cohort_index = divmod(task_index, len(cohorts))
    return fractions[fraction_index], cohorts[cohort_index]


def compose_spatial_mixing_case(config: DictConfig, fraction: float, cohort: int) -> DictConfig:
    """Compose one packaged scMultiSim experiment with paired cohort seeds."""

    config_root = Path(scmultisim.__file__).resolve().parent / "config"
    base = OmegaConf.load(config_root / "config.yaml")
    experiment_name = scmultisim_diff_cif_experiment_name(fraction)
    experiment = OmegaConf.load(config_root / "experiment" / f"{experiment_name}.yaml")
    experiment.name = str(config.collection_name)

    population_sizes = [int(size) for size in config.discrete_pop_size]
    num_cells = int(config.num_cells)
    if sum(population_sizes) != num_cells:
        raise ValueError("discrete_pop_size must sum to num_cells.")
    experiment.options.num_cells = num_cells
    experiment.options.num_cifs = int(config.num_cifs)
    experiment.options.diff_cif_fraction = fraction
    experiment.options.cif_sigma = float(config.cif_sigma)
    experiment.options.vary = str(config.vary)
    experiment.options.intrinsic_noise = float(config.intrinsic_noise)
    experiment.options.discrete_pop_size = population_sizes

    cohort_seed = cohort * 10_000 + 1
    experiment.options.rand_seed = cohort_seed
    experiment.replicates[0].options.rand_seed = cohort_seed
    experiment.replicates[1].options.rand_seed = cohort_seed + 1
    for replicate in experiment.replicates:
        replicate.options.cci["start.layer"] = num_cells

    return OmegaConf.merge(
        base,
        {
            "experiment": experiment,
            "benchmark_root": str(config.benchmark_root),
            "benchmark_variant": f"diff_cif_fraction_{_fraction_label(fraction)}_cohort_{cohort}",
            "benchmark_cohort": cohort,
            "overwrite": bool(config.overwrite),
        },
    )


def generate_from_config(config: DictConfig) -> Path:
    """Generate and canonicalize one configured spatial-mixing case."""

    task_index = config.task_index
    if task_index is None:
        task_index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))
    fraction, cohort = resolve_spatial_mixing_task(config, int(task_index))
    simulation_config = compose_spatial_mixing_case(config, fraction, cohort)
    raw_paths = generate_raw_scmultisim_outputs(simulation_config)
    output_path = experiment_dir(simulation_config) / "processed_dataset.h5ad"
    prepare_scmultisim_case(raw_paths, output_path)
    print(
        f"saved spatial-mixing cohort: {output_path} " f"(diff_cif_fraction={fraction:g}, cohort={cohort})",
    )
    return output_path


@hydra.main(config_path="../configs", config_name="generate_scmultisim_spatial_mixing", version_base="1.3")
def main(config: DictConfig) -> None:
    """Hydra entry point."""

    generate_from_config(config)


if __name__ == "__main__":
    main()
