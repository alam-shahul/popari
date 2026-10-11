from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import popari.benchmark as job_builder
from popari.benchmark import load_benchmark_config, validate_benchmark_config

REPO_ROOT = Path(__file__).parents[1]
HIERARCHICAL_CONFIG = load_benchmark_config(REPO_ROOT, "hierarchical")
SCMULTISIM_CONFIG = load_benchmark_config(REPO_ROOT, "scmultisim")
SCMULTISIM_N100_SINGLE_CONFIG = load_benchmark_config(REPO_ROOT, "scmultisim_diffusion_n100_single")
SCMULTISIM_MIXING_CONFIG = load_benchmark_config(REPO_ROOT, "scmultisim_spatial_mixing")
TOY_CONFIG = load_benchmark_config(REPO_ROOT, "toy")
RUNTIME_CONFIG = load_benchmark_config(REPO_ROOT, "runtime_scaling")


def test_toy_benchmark_config_defines_joint_regularization_sweep():
    validate_benchmark_config(TOY_CONFIG)

    assert list(TOY_CONFIG.model_random_states) == [0]
    assert list(TOY_CONFIG.methods) == [
        "lambda-1e-1",
        "lambda-1e-2",
        "lambda-1e-3",
        "lambda-1e-4",
    ]
    assert TOY_CONFIG.runtime.device == "cpu"
    assert TOY_CONFIG.runtime.dtype == "float64"
    assert TOY_CONFIG.popari_common.model.K == 3
    assert TOY_CONFIG.popari_common.model.initialization_method == "ground_truth"
    assert TOY_CONFIG.popari_common.model.groups == "disjoint"
    assert TOY_CONFIG.popari_common.model.regularization_groups is None
    assert TOY_CONFIG.popari_common.model.lambda_Sigma_bar == 0
    np.testing.assert_allclose(
        [method.model.lambda_Sigma_x_inv for method in TOY_CONFIG.methods.values()],
        [1e-1, 1e-2, 1e-3, 1e-4],
    )


def test_hierarchical_benchmark_config_defines_complete_method_grid():
    validate_benchmark_config(HIERARCHICAL_CONFIG)

    assert HIERARCHICAL_CONFIG.name == "hierarchical-cortex-k9-v1"
    assert list(HIERARCHICAL_CONFIG.model_random_states) == list(range(5))
    assert list(HIERARCHICAL_CONFIG.methods) == [
        "popari-h",
        "nmf-h",
        "nmf",
        "spicemix",
        "stamp",
        "nsf",
    ]


def test_scmultisim_benchmark_config_defines_complete_method_grid():
    validate_benchmark_config(SCMULTISIM_CONFIG)

    assert SCMULTISIM_CONFIG.name == "scmultisim-diffusion-k5-v1"
    assert list(SCMULTISIM_CONFIG.model_random_states) == list(range(5))
    assert list(SCMULTISIM_CONFIG.methods) == [
        "popari",
        "nmf",
        "spicemix-j",
        "spicemix-d",
        "stamp",
        "inspire",
    ]


def test_scmultisim_n100_single_inherits_methods_with_one_model_seed():
    validate_benchmark_config(SCMULTISIM_N100_SINGLE_CONFIG)

    assert SCMULTISIM_N100_SINGLE_CONFIG.name == "scmultisim-diffusion-n100-single-cif-sigma-0-5-n20-k5-v1"
    assert list(SCMULTISIM_N100_SINGLE_CONFIG.model_random_states) == [0]
    assert list(SCMULTISIM_N100_SINGLE_CONFIG.methods) == list(SCMULTISIM_CONFIG.methods)
    assert OmegaConf.to_container(SCMULTISIM_N100_SINGLE_CONFIG.methods.popari.model.groups) == {
        f"time_{index}": [f"diffusion_{index}_rep1"] for index in range(4)
    }


def test_scmultisim_popari_job_uses_time_specific_affinity_groups():
    job = job_builder.build_job(
        SCMULTISIM_CONFIG,
        "popari",
        Path("/data/cohort_0/processed_dataset.h5ad"),
        Path("/results"),
        REPO_ROOT,
        0,
    )

    assert "model.K=5" in job.command
    assert "model.spatial_affinity_parameterization=full" in job.command
    assert any(argument.startswith("model.groups={time_0:") for argument in job.command)
    assert "model.regularization_groups={trajectory:[time_0,time_1,time_2,time_3]}" in job.command


def test_scmultisim_task_grid_has_one_hundred_jobs_per_method():
    datasets = [Path(f"cohort_{index}") for index in range(20)]
    tasks = [
        job_builder.resolve_task(datasets, list(SCMULTISIM_CONFIG.model_random_states), index) for index in range(100)
    ]

    assert len(set(tasks)) == 100
    assert tasks[0] == (datasets[0], 0)
    assert tasks[-1] == (datasets[-1], 4)


def test_scmultisim_spatial_mixing_config_uses_two_regularized_affinities():
    validate_benchmark_config(SCMULTISIM_MIXING_CONFIG)
    assert list(SCMULTISIM_MIXING_CONFIG.methods) == [
        "popari",
        "nmf",
        "spicemix-j",
        "spicemix-d",
        "stamp",
        "inspire",
    ]
    job = job_builder.build_job(
        SCMULTISIM_MIXING_CONFIG,
        "popari",
        Path("/data/case/processed_dataset.h5ad"),
        Path("/results"),
        REPO_ROOT,
        0,
    )
    assert "model.groups={mix_45:[spatial_mix_45],mix_89:[spatial_mix_89]}" in job.command
    assert "model.regularization_groups={contrast:[mix_45,mix_89]}" in job.command


def test_scmultisim_spatial_mixing_grid_has_two_hundred_fifty_jobs_per_method():
    datasets = [Path(f"case-{index}") for index in range(50)]
    tasks = [
        job_builder.resolve_task(datasets, list(SCMULTISIM_MIXING_CONFIG.model_random_states), index)
        for index in range(250)
    ]
    assert len(set(tasks)) == 250
    assert tasks[0] == (datasets[0], 0)
    assert tasks[-1] == (datasets[-1], 4)


def test_hierarchical_methods_require_both_result_levels():
    for method in ("popari-h", "nmf-h"):
        assert list(HIERARCHICAL_CONFIG.methods[method].expected_results) == [
            "level_0.h5ad",
            "level_1.h5ad",
        ]
        assert HIERARCHICAL_CONFIG.methods[method].model.hierarchical_levels == 2


def test_hydra_entrypoint_composes_selected_experiment():
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        config = compose(
            config_name="run_simulation_benchmark",
            overrides=[
                "experiment=hierarchical",
                "method=popari-h",
                "task_index=0",
            ],
        )

    assert config.name == HIERARCHICAL_CONFIG.name
    assert config.method == "popari-h"
    assert config.task_index == 0
    assert config.data_root.endswith("/hierarchical_n20/sig_y_scale_2.0")
    assert config.result_root.endswith("/hierarchical_n20_results")


def test_scmultisim_diffusion_experiment_selects_benchmark_and_paths():
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        config = compose(
            config_name="run_simulation_benchmark",
            overrides=["experiment=scmultisim_diffusion", "method=popari"],
        )

    assert config.name == SCMULTISIM_CONFIG.name
    assert config.data_root.endswith("/replicated/cif_sigma_0_1")
    assert config.result_root.endswith("/spatial_diffusion_replicated_cif_sigma_0_1")


def test_scmultisim_n100_single_experiment_selects_one_seed_and_isolated_paths():
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        config = compose(
            config_name="run_simulation_benchmark",
            overrides=["experiment=scmultisim_diffusion_n100_single", "method=popari"],
        )

    assert config.name == SCMULTISIM_N100_SINGLE_CONFIG.name
    assert list(config.model_random_states) == [0]
    assert config.data_root.endswith(
        "/spatial_diffusion_no_cci_phyla5_multisample_n100_single_n20/pilot",
    )
    assert config.result_root.endswith("/spatial_diffusion_n100_single_cif_sigma_0_5_n20_results")


def test_hierarchical_task_grid_has_one_hundred_jobs_per_method():
    datasets = [Path(f"dataset-{index}") for index in range(20)]
    seeds = list(HIERARCHICAL_CONFIG.model_random_states)
    tasks = [job_builder.resolve_task(datasets, seeds, index) for index in range(100)]

    assert len(set(tasks)) == 100
    assert tasks[0] == (datasets[0], 0)
    assert tasks[-1] == (datasets[-1], 4)


def test_hierarchical_popari_job_contains_downsampling_configuration():
    job = job_builder.build_job(
        HIERARCHICAL_CONFIG,
        "popari-h",
        Path("/data/dataset-a/processed_dataset.h5ad"),
        Path("/results"),
        REPO_ROOT,
        0,
    )

    assert job.expected_results == (
        job.result_directory / "level_0.h5ad",
        job.result_directory / "level_1.h5ad",
    )
    assert "model.hierarchical_levels=2" in job.command
    assert "model.downsampling_method=grid" in job.command
    assert "model.binning_downsample_rate=0.2" in job.command


def test_hierarchical_nsf_job_uses_canonical_external_runner():
    nsf_repo = Path("/nsf")
    job = job_builder.build_job(
        HIERARCHICAL_CONFIG,
        "nsf",
        Path("/data/dataset-a/processed_dataset.h5ad"),
        Path("/results"),
        REPO_ROOT,
        2,
        nsf_repo=nsf_repo,
    )

    assert job.workdir == nsf_repo
    assert job.expected_results == (job.result_directory / "result.h5ad",)
    assert job.result_directory == Path("/results/nsf/dataset-a") / job.config_uuid
    assert "spatial_factorization.experiment" in job.command
    assert "data.counts_layer=counts" in job.command
    assert "model.n_factors=9" in job.command
    assert "model.likelihood=poi" in job.command
    assert "training.learning_rate=0.001" in job.command
    assert "training.max_epochs=5000" in job.command
    assert "runtime.device=cuda" in job.command
    assert "benchmark.name=hierarchical-cortex-k9-v1" in job.command
    assert "benchmark.method=NSF" in job.command
    assert "random_state=2" in job.command
    assert f"config_uuid={job.config_uuid}" in job.command


def test_hierarchical_nsf_seed_changes_identity():
    arguments = (
        HIERARCHICAL_CONFIG,
        "nsf",
        Path("/data/dataset-a/processed_dataset.h5ad"),
        Path("/results"),
        REPO_ROOT,
    )

    assert (
        job_builder.build_job(*arguments, 0, nsf_repo=Path("/nsf")).config_uuid
        != job_builder.build_job(
            *arguments,
            1,
            nsf_repo=Path("/nsf"),
        ).config_uuid
    )


def test_generic_slurm_wrapper_forwards_hydra_overrides():
    wrapper = (REPO_ROOT / "scripts" / "run_simulation_benchmark.sbatch").read_text()

    assert 'experiment="${EXPERIMENT}"' in wrapper
    assert 'method="${METHOD}"' in wrapper
    assert 'task_index="${SLURM_ARRAY_TASK_ID}"' in wrapper
    assert "DATA_ROOT" not in wrapper
    assert "RESULT_ROOT" not in wrapper


def test_runtime_popari_job_derives_four_profiled_affinity_groups(tmp_path):
    dataset_path = tmp_path / "cells_per_sample_250_cohort_0" / "processed_dataset.h5ad"
    dataset_path.parent.mkdir()
    samples = [f"diffusion_{time}_rep{replicate}" for time in range(4) for replicate in range(1, 4)]
    dataset = ad.AnnData(
        np.ones((len(samples), 2)),
        obs=pd.DataFrame(
            {
                "batch": samples,
                "diffusion_time": np.repeat([0.0, 1.0, 2.0, 4.0], 3),
            },
            index=[f"cell_{index}" for index in range(len(samples))],
        ),
    )
    dataset.write_h5ad(dataset_path)

    job = job_builder.build_job(
        RUNTIME_CONFIG,
        "popari",
        dataset_path,
        tmp_path / "results",
        REPO_ROOT,
        0,
    )

    assert job.profile_path == job.result_directory / "resource_metrics.json"
    assert not job.is_complete
    assert "profiling.enabled=true" in job.command
    assert any(argument.startswith("model.groups={time_0:") for argument in job.command)
    assert "model.regularization_groups={trajectory:[time_0,time_1,time_2,time_3]}" in job.command
