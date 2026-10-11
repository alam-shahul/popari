from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from scipy.sparse import issparse

from popari.io import load_anndata
from popari.simulation.recipes import SimulationConfig
from scripts import generate_simulations as generation_script

CONFIG_DIRECTORY = Path(__file__).parents[1] / "configs"


def compose_generation_config(*overrides, return_hydra_config=False):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIRECTORY)):
        return compose(
            config_name="generate_simulations",
            overrides=list(overrides),
            return_hydra_config=return_hydra_config,
        )


@pytest.mark.parametrize(
    ("preset", "expected_samples"),
    [
        (
            "joint_improvement",
            (
                "progenitor_0",
                "layer_0",
                "progenitor_1",
                "layer_1",
                "progenitor_2",
                "layer_2",
                "progenitor_3",
                "layer_3",
                "progenitor_4",
                "layer_4",
            ),
        ),
        ("differential_cortex", ("progenitor_0", "layer_1")),
        ("hierarchical_cortex", ("layer_0",)),
    ],
)
def test_simulation_presets_compose_with_expected_replicates(preset, expected_samples):
    config = compose_generation_config(f"simulation_preset={preset}")
    recipes, replicates = generation_script._resolve_preset(config.preset, config.num_replicates)

    assert tuple(replicates) == expected_samples
    assert set(replicates.values()) <= set(recipes)
    assert config.simulation.sig_y_scale == 1.0


def test_default_multirun_sweeps_twenty_noise_and_seed_combinations():
    config = compose_generation_config(return_hydra_config=True)

    assert config.hydra.sweeper.params["simulation.random_state"] == "range(0,5)"
    assert config.hydra.sweeper.params["simulation.sig_y_scale"] == "1.0,1.5,2.0,3.0"


def test_effective_config_hash_ignores_operational_values():
    first = compose_generation_config("output_root=first", "verbose=0")
    second = compose_generation_config("output_root=second", "verbose=2")
    first_simulation = SimulationConfig(**OmegaConf.to_container(first.simulation, resolve=True))
    second_simulation = SimulationConfig(**OmegaConf.to_container(second.simulation, resolve=True))
    _, first_replicates = generation_script._resolve_preset(first.preset, first.num_replicates)
    _, second_replicates = generation_script._resolve_preset(second.preset, second.num_replicates)

    first_effective = generation_script._effective_config(first, first_simulation, first_replicates, None)
    second_effective = generation_script._effective_config(second, second_simulation, second_replicates, None)

    assert generation_script.hash_config(first_effective) == generation_script.hash_config(second_effective)


def test_output_directory_is_partitioned_by_gaussian_noise():
    first = compose_generation_config("output_root=simulations", "simulation.sig_y_scale=1.0")
    second = compose_generation_config("output_root=simulations", "simulation.sig_y_scale=2.0")

    assert OmegaConf.to_container(first, resolve=True)["output_dir"] == "simulations/sig_y_scale_1.0"
    assert OmegaConf.to_container(second, resolve=True)["output_dir"] == "simulations/sig_y_scale_2.0"


def test_effective_config_hash_includes_gaussian_noise():
    first = compose_generation_config("simulation.sig_y_scale=1")
    second = compose_generation_config("simulation.sig_y_scale=2")
    first_simulation = SimulationConfig(**OmegaConf.to_container(first.simulation, resolve=True))
    second_simulation = SimulationConfig(**OmegaConf.to_container(second.simulation, resolve=True))
    _, replicates = generation_script._resolve_preset(first.preset, first.num_replicates)

    first_effective = generation_script._effective_config(first, first_simulation, replicates, None)
    second_effective = generation_script._effective_config(second, second_simulation, replicates, None)

    assert generation_script.hash_config(first_effective) != generation_script.hash_config(second_effective)


def test_effective_config_hash_changes_with_generation_parameters():
    first = compose_generation_config("simulation.random_state=0")
    second = compose_generation_config("simulation.random_state=1")
    first_simulation = SimulationConfig(**OmegaConf.to_container(first.simulation, resolve=True))
    second_simulation = SimulationConfig(**OmegaConf.to_container(second.simulation, resolve=True))
    _, first_replicates = generation_script._resolve_preset(first.preset, first.num_replicates)
    _, second_replicates = generation_script._resolve_preset(second.preset, second.num_replicates)

    first_effective = generation_script._effective_config(first, first_simulation, first_replicates, None)
    second_effective = generation_script._effective_config(second, second_simulation, second_replicates, None)

    assert generation_script.hash_config(first_effective) != generation_script.hash_config(second_effective)


def test_generate_from_config_saves_pseudocount_dataset_and_reuses_cache(tmp_path):
    config = compose_generation_config(
        "simulation_preset=hierarchical_cortex",
        f"output_root={tmp_path}",
        "simulation.num_genes=20",
        "simulation.grid_size=4",
        "simulation.calculate_neighbors=false",
        "dropout=null",
        "verbose=0",
    )

    result_directory = generation_script.generate_from_config(config)
    cached_directory = generation_script.generate_from_config(config)

    assert cached_directory == result_directory
    assert result_directory.parent == tmp_path / "sig_y_scale_1.0"
    assert (result_directory / "config.yaml").is_file()
    dataset = load_anndata(result_directory / "processed_dataset.h5ad")
    assert dataset.shape == (16, 20)
    assert issparse(dataset.X)
    assert np.issubdtype(dataset.layers["counts"].dtype, np.integer)
    saved_config = OmegaConf.load(result_directory / "config.yaml")
    assert saved_config.config_uuid == result_directory.name
    assert saved_config.result_directory == str(result_directory)


def test_generate_from_config_rejects_incomplete_cache(tmp_path):
    config = compose_generation_config(
        "simulation_preset=hierarchical_cortex",
        f"output_root={tmp_path}",
        "simulation.num_genes=20",
        "simulation.grid_size=4",
        "simulation.calculate_neighbors=false",
        "dropout=null",
    )
    simulation = SimulationConfig(**OmegaConf.to_container(config.simulation, resolve=True))
    _, replicates = generation_script._resolve_preset(config.preset, config.num_replicates)
    effective = generation_script._effective_config(config, simulation, replicates, None)
    incomplete_directory = tmp_path / "sig_y_scale_1.0" / generation_script.hash_config(effective)
    incomplete_directory.mkdir(parents=True)

    with pytest.raises(FileExistsError, match="Incomplete simulation directory"):
        generation_script.generate_from_config(config)
