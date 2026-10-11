from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir

import popari.benchmark as job_builder
from popari.benchmark import load_benchmark_config, validate_benchmark_config

REPO_ROOT = Path(__file__).parents[1]
HIERARCHICAL_CONFIG = load_benchmark_config(REPO_ROOT, "hierarchical")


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
