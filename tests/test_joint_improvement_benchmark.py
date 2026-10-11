from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

import popari.benchmark as benchmark
import popari.benchmark.jobs as jobs
from popari.benchmark import load_benchmark_config, validate_benchmark_config

REPO_ROOT = Path(__file__).parents[1]
BENCHMARK_CONFIG = load_benchmark_config(REPO_ROOT, "joint_improvement")


def _build_job(method, random_state=0, *, overwrite=False):
    return benchmark.build_job(
        BENCHMARK_CONFIG,
        method,
        Path("/data/dataset-a/processed_dataset.h5ad"),
        Path("/results"),
        REPO_ROOT,
        random_state,
        inspire_repo=Path("/inspire"),
        overwrite=overwrite,
    )


def _write_dataset(root, dataset_id):
    directory = root / dataset_id
    directory.mkdir()
    dataset = directory / "processed_dataset.h5ad"
    dataset.touch()
    return dataset


def test_discover_datasets_returns_every_dataset_in_stable_order(tmp_path):
    expected = [_write_dataset(tmp_path, f"dataset-{index:02d}") for index in range(20)]

    assert benchmark.discover_datasets(tmp_path) == expected


def test_discover_datasets_requires_a_leaf_collection(tmp_path):
    (tmp_path / "sig_y_scale_1.0").mkdir()
    with pytest.raises(ValueError, match="Pass a leaf collection directory"):
        benchmark.discover_datasets(tmp_path)


def test_resolve_task_crosses_datasets_with_model_seeds():
    datasets = [Path(f"dataset-{index}") for index in range(20)]
    seeds = list(BENCHMARK_CONFIG.model_random_states)
    tasks = [benchmark.resolve_task(datasets, seeds, index) for index in range(100)]

    assert tasks[:5] == [(datasets[0], seed) for seed in range(5)]
    assert tasks[-1] == (datasets[-1], 4)
    assert len(set(tasks)) == 100
    with pytest.raises(ValueError, match="between 0 and 99"):
        benchmark.resolve_task(datasets, seeds, 100)


def test_joint_benchmark_config_defines_the_complete_method_grid():
    assert BENCHMARK_CONFIG.name == "joint-improvement-rounded-k11-v2"
    assert list(BENCHMARK_CONFIG.model_random_states) == list(range(5))
    assert list(BENCHMARK_CONFIG.methods) == [
        "popari",
        "nmf",
        "spicemix-j",
        "spicemix-d",
        "stamp",
        "inspire",
    ]


@pytest.mark.parametrize(
    "update, match",
    [
        ({"model_random_states": []}, "at least one model random state"),
        (
            {"methods": {"bad": {"label": "Bad", "backend": "unknown", "expected_results": ["x"]}}},
            "unsupported backend",
        ),
        ({"methods": {"bad": {"label": "Bad", "backend": "stamp", "expected_results": []}}}, "expected results"),
        (
            {
                "methods": {
                    "one": {
                        "label": "Same",
                        "backend": "popari",
                        "expected_results": ["one"],
                        "model": {},
                        "training": {},
                    },
                    "two": {
                        "label": "Same",
                        "backend": "popari",
                        "expected_results": ["two"],
                        "model": {},
                        "training": {},
                    },
                },
            },
            "labels must be unique",
        ),
    ],
)
def test_benchmark_config_validation_rejects_invalid_definitions(update, match):
    config = OmegaConf.merge(OmegaConf.create(OmegaConf.to_container(BENCHMARK_CONFIG)), update)
    with pytest.raises(ValueError, match=match):
        validate_benchmark_config(config)


@pytest.mark.parametrize(
    "method, expected",
    [
        (
            "popari",
            "model.regularization_groups={progenitor:[progenitor_0,progenitor_1,"
            "progenitor_2,progenitor_3,progenitor_4],layer:[layer_0,layer_1,layer_2,layer_3,layer_4]}",
        ),
        ("nmf", "training.nmf_iterations=500"),
        ("spicemix-j", "model.groups=null"),
        ("spicemix-d", "model.groups=disjoint"),
        ("stamp", "--n-topics"),
        ("inspire", "model.n_spatial_factors=11"),
    ],
)
def test_build_command_uses_matched_k11_design(method, expected):
    job = _build_job(method)
    command = job.command

    assert any(argument in {"11", "model.K=11", "model.n_spatial_factors=11"} for argument in command)
    assert any(expected in argument for argument in command)
    assert "tracking.group=joint-improvement-rounded-k11-v2" in command or "joint-improvement-rounded-k11-v2" in command
    assert len(job.config_uuid) == 36


@pytest.mark.parametrize(
    "method, expected",
    [
        ("popari", "overwrite=true"),
        ("nmf", "overwrite=true"),
        ("spicemix-j", "overwrite=true"),
        ("spicemix-d", "overwrite=true"),
        ("stamp", "--overwrite"),
    ],
)
def test_build_job_propagates_overwrite(method, expected):
    cached_job = _build_job(method)
    job = _build_job(method, overwrite=True)

    assert expected in job.command
    assert job.config_uuid == cached_job.config_uuid


def test_inspire_overwrite_preserves_canonical_identity():
    assert _build_job("inspire").config_uuid == _build_job("inspire", overwrite=True).config_uuid


@pytest.mark.parametrize("method", BENCHMARK_CONFIG.methods)
def test_model_seed_changes_job_identity_and_command(method):
    seed_zero = _build_job(method, 0)
    seed_one = _build_job(method, 1)

    assert seed_zero.config_uuid != seed_one.config_uuid
    assert any("random_state=1" in argument or argument == "1" for argument in seed_one.command)
    if BENCHMARK_CONFIG.methods[method].backend != "popari":
        assert seed_zero.result_directory != seed_one.result_directory


@pytest.mark.parametrize(
    "method, expected_uuid",
    [
        ("popari", "41f91439-e4a3-652a-a6df-bff1ecb10282"),
        ("nmf", "d4ccf77f-fdf1-3587-f051-eb3c568de5c6"),
        ("spicemix-j", "e035c42f-4757-56be-74eb-bd30adf9ccd2"),
        ("spicemix-d", "a7a1172e-29d9-e7d0-fcd3-b9fd850e08ed"),
        ("stamp", "b40d109b-b2cd-5ad2-611c-8e7994528ebb"),
        ("inspire", "dcfaab84-a62e-9533-5026-614f8c4b981e"),
    ],
)
def test_config_migration_preserves_canonical_job_identity(method, expected_uuid):
    job = _build_job(method)

    assert job.config_uuid == expected_uuid


def test_wandb_runs_queries_by_configuration_identity():
    api = Mock()
    api.runs.return_value = [Mock(id="execution")]

    job = jobs.BenchmarkJob(
        "popari",
        "dataset",
        "configuration",
        Path("/result"),
        (),
        [],
        Path("/repo"),
        "owner/project",
    )
    runs = jobs._wandb_runs(api, job)

    assert [run.id for run in runs] == ["execution"]
    api.runs.assert_called_once_with(
        "owner/project",
        filters={"config.config_uuid": "configuration"},
    )


def test_reconcile_job_uses_complete_local_cache_without_tracking(tmp_path):
    result = tmp_path / "result" / "level_0.h5ad"
    result.parent.mkdir()
    result.touch()
    job = benchmark.BenchmarkJob(
        "popari",
        "dataset",
        "uuid",
        result.parent,
        (result,),
        [],
        tmp_path,
        None,
    )

    assert not benchmark.reconcile_job(job, overwrite=False, api=None)


def test_reconcile_job_uses_complete_canonical_cache(tmp_path, monkeypatch):
    result = tmp_path / "result" / "level_0.h5ad"
    result.parent.mkdir()
    result.touch()
    job = benchmark.BenchmarkJob(
        "popari",
        "dataset",
        "uuid",
        result.parent,
        (result,),
        [],
        tmp_path,
        "owner/project",
    )
    run = Mock(state="finished")
    monkeypatch.setattr(jobs, "_wandb_runs", Mock(return_value=[run]))

    assert not benchmark.reconcile_job(job, overwrite=False, api=Mock())
    run.delete.assert_not_called()


def test_reconcile_job_repairs_remote_only_state(tmp_path, monkeypatch):
    result_directory = tmp_path / "result"
    result_directory.mkdir()
    (result_directory / "partial").touch()
    result = result_directory / "level_0.h5ad"
    job = benchmark.BenchmarkJob(
        "popari",
        "dataset",
        "uuid",
        result_directory,
        (result,),
        [],
        tmp_path,
        "owner/project",
    )
    run = Mock(state="finished")
    monkeypatch.setattr(jobs, "_wandb_runs", Mock(return_value=[run]))

    assert benchmark.reconcile_job(job, overwrite=False, api=Mock())
    assert not result_directory.exists()
    run.delete.assert_called_once_with(delete_artifacts=True)


def test_reconcile_job_registers_complete_local_only_state(tmp_path, monkeypatch):
    result = tmp_path / "result" / "level_0.h5ad"
    result.parent.mkdir()
    result.touch()
    job = benchmark.BenchmarkJob(
        "popari",
        "dataset",
        "uuid",
        result.parent,
        (result,),
        [],
        tmp_path,
        "owner/project",
    )
    monkeypatch.setattr(jobs, "_wandb_runs", Mock(return_value=[]))

    assert benchmark.reconcile_job(job, overwrite=False, api=Mock())
    assert result.exists()


def test_reconcile_job_repairs_failed_remote_for_complete_local_result(tmp_path, monkeypatch):
    result = tmp_path / "result" / "level_0.h5ad"
    result.parent.mkdir()
    result.touch()
    job = benchmark.BenchmarkJob(
        "popari",
        "dataset",
        "uuid",
        result.parent,
        (result,),
        [],
        tmp_path,
        "owner/project",
    )
    run = Mock(state="failed")
    monkeypatch.setattr(jobs, "_wandb_runs", Mock(return_value=[run]))

    assert benchmark.reconcile_job(job, overwrite=False, api=Mock())
    assert result.exists()
    run.delete.assert_called_once_with(delete_artifacts=True)


def test_reconcile_job_overwrites_local_and_remote_state(tmp_path, monkeypatch):
    result = tmp_path / "result" / "level_0.h5ad"
    result.parent.mkdir()
    result.touch()
    job = benchmark.BenchmarkJob(
        "popari",
        "dataset",
        "uuid",
        result.parent,
        (result,),
        [],
        tmp_path,
        "owner/project",
    )
    runs = [Mock(state="finished"), Mock(state="failed")]
    monkeypatch.setattr(jobs, "_wandb_runs", Mock(return_value=runs))

    assert benchmark.reconcile_job(job, overwrite=True, api=Mock())
    assert not result.parent.exists()
    for run in runs:
        run.delete.assert_called_once_with(delete_artifacts=True)


def test_reconcile_job_protects_active_run(tmp_path, monkeypatch):
    job = benchmark.BenchmarkJob(
        "popari",
        "dataset",
        "uuid",
        tmp_path / "result",
        (tmp_path / "result" / "level_0.h5ad",),
        [],
        tmp_path,
        "owner/project",
    )
    monkeypatch.setattr(
        jobs,
        "_wandb_runs",
        Mock(return_value=[Mock(id="active-run", state="running")]),
    )

    with pytest.raises(RuntimeError, match="is active: active-run \\(running\\)"):
        benchmark.reconcile_job(job, overwrite=True, api=Mock())
