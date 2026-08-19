"""Generate Popari simulation datasets from Hydra configurations."""

import hashlib
import uuid
from dataclasses import asdict
from pathlib import Path

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from popari.io import save_anndata
from popari.simulation.recipes import (
    SimulationConfig,
    SpatialDropoutConfig,
    alternating_replicates,
    default_differential_cortex_recipes,
    default_hierarchical_cortex_recipes,
    default_joint_improvement_recipes,
    named_replicates,
    paired_replicates,
)
from popari.simulation.synthetic import generate_simulation


def _resolve_preset(preset: str, num_replicates: int):
    if preset == "joint_improvement":
        recipes = default_joint_improvement_recipes()
        replicates = paired_replicates(("progenitor", "layer"), num_replicates)
    elif preset == "differential_cortex":
        recipes = default_differential_cortex_recipes()
        replicates = alternating_replicates(("progenitor", "layer"), num_replicates)
    elif preset == "hierarchical_cortex":
        recipes = default_hierarchical_cortex_recipes()
        replicates = named_replicates("layer", num_replicates)
    else:
        raise ValueError(f"Unknown simulation preset: {preset!r}.")
    return recipes, replicates


def _effective_config(config: DictConfig, simulation: SimulationConfig, replicates: dict, dropout):
    return OmegaConf.create(
        {
            "preset": config.preset,
            "simulation": asdict(simulation),
            "replicates": replicates,
            "dropout": asdict(dropout) if dropout is not None else None,
        },
    )


def hash_config(config: DictConfig) -> str:
    """Return a deterministic UUID for one effective simulation."""

    serialized = OmegaConf.to_yaml(config, resolve=True, sort_keys=True)
    digest = hashlib.md5(serialized.encode(), usedforsecurity=False).hexdigest()
    return str(uuid.UUID(digest))


def generate_from_config(config: DictConfig) -> Path:
    """Generate or reuse one simulation from a resolved Hydra job."""

    simulation_values = OmegaConf.to_container(config.simulation, resolve=True)
    simulation = SimulationConfig(**simulation_values)
    recipes, replicates = _resolve_preset(config.preset, config.num_replicates)

    dropout = None
    if config.dropout is not None:
        dropout = SpatialDropoutConfig(**OmegaConf.to_container(config.dropout, resolve=True))

    effective_config = _effective_config(config, simulation, replicates, dropout)
    config_uuid = hash_config(effective_config)
    result_directory = Path(config.output_dir).resolve() / config_uuid
    dataset_path = result_directory / "processed_dataset.h5ad"
    config_path = result_directory / "config.yaml"

    if result_directory.exists():
        if dataset_path.is_file() and config_path.is_file():
            logger.info("Using cached simulation at {}", result_directory)
            return result_directory
        raise FileExistsError(f"Incomplete simulation directory already exists: {result_directory}")

    result = generate_simulation(
        config=simulation,
        recipes=recipes,
        replicates=replicates,
        dropout=dropout,
        verbose=config.verbose,
    )

    result_directory.mkdir(parents=True)
    resolved_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    resolved_config["config_uuid"] = config_uuid
    resolved_config["result_directory"] = str(result_directory)
    OmegaConf.save(resolved_config, config_path)
    save_anndata(dataset_path, result.adata)
    logger.info("Saved simulation to {}", result_directory)
    return result_directory


@hydra.main(config_path="../configs", config_name="generate_simulations", version_base="1.3")
def main(config: DictConfig) -> None:
    """Hydra entry point for one simulation job."""

    generate_from_config(config)


if __name__ == "__main__":
    main()
