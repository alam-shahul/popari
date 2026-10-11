"""Construct and reconcile reproducible simulation benchmark jobs."""

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, ListConfig, OmegaConf

from popari.config import POPARRI_RESULT_CONFIG_KEYS, hash_config, select_minimal_config

ACTIVE_WANDB_STATES = {"pending", "preempting", "running"}


@dataclass(frozen=True)
class BenchmarkJob:
    """One deterministic method/dataset benchmark job."""

    method: str
    dataset_id: str
    config_uuid: str
    result_directory: Path
    expected_results: tuple[Path, ...]
    command: list[str]
    workdir: Path
    tracking_project: str | None
    profile_path: Path | None = None

    @property
    def is_complete(self) -> bool:
        return all(path.is_file() for path in self.expected_results) and (
            self.profile_path is None or self.profile_path.is_file()
        )


def _profiling_enabled(config) -> bool:
    return bool(OmegaConf.select(config, "profiling.enabled", default=False))


def _derived_affinity_overrides(dataset_path: Path, method_config) -> list[str]:
    """Derive explicit affinity groups from one observation annotation."""

    grouping = method_config.get("affinity_grouping")
    if grouping is None:
        return []
    sample_key = str(grouping.get("sample_key", "batch"))
    obs_key = str(grouping.obs_key)
    dataset = ad.read_h5ad(dataset_path, backed="r")
    try:
        if sample_key not in dataset.obs or obs_key not in dataset.obs:
            raise KeyError(f"Affinity grouping requires obs[{sample_key!r}] and obs[{obs_key!r}].")
        assignments = dataset.obs[[sample_key, obs_key]].drop_duplicates()
    finally:
        dataset.file.close()
    counts = assignments.groupby(sample_key, observed=True)[obs_key].nunique()
    if not np.all(counts.to_numpy() == 1):
        raise ValueError(f"Each sample must have exactly one value in obs[{obs_key!r}].")
    values = sorted(assignments[obs_key].unique(), key=float)
    groups = {
        f"{grouping.group_prefix}{index}": assignments.loc[
            assignments[obs_key] == value,
            sample_key,
        ]
        .astype(str)
        .tolist()
        for index, value in enumerate(values)
    }
    regularization_groups = {str(grouping.regularization_group): list(groups)}
    return [
        f"model.groups={_hydra_value(groups)}",
        f"model.regularization_groups={_hydra_value(regularization_groups)}",
    ]


def _hydra_value(value) -> str:
    """Format a resolved config value as a Hydra override value."""

    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, DictConfig)):
        return "{" + ",".join(f"{key}:{_hydra_value(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (list, ListConfig)):
        return "[" + ",".join(_hydra_value(item) for item in value) + "]"
    return str(value)


def _config_overrides(prefix: str, values) -> list[str]:
    return [f"{prefix}.{key}={_hydra_value(value)}" for key, value in values.items()]


def _benchmark_overrides(config, method: str, dataset_id: str, random_state: int) -> list[str]:
    return [
        f"+benchmark.name={config.name}",
        f"+benchmark.method={config.methods[method].label}",
        f"+benchmark.dataset_id={dataset_id}",
        f"+benchmark.model_random_state={random_state}",
    ]


def _popari_command(
    config,
    method: str,
    dataset_path: Path,
    result_root: Path,
    repo_root: Path,
    random_state: int,
) -> list[str]:
    dataset_id = dataset_path.parent.name
    common = config.popari_common
    method_config = config.methods[method]
    tracking = config.tracking
    command = [
        sys.executable,
        str(repo_root / "scripts" / "train.py"),
        f"data.dataset_path={dataset_path}",
        *_config_overrides("model", common.model),
        f"model.random_state={random_state}",
        *_config_overrides("training", common.training),
        f"dtype={config.runtime.dtype}",
        f"initial_device={config.runtime.device}",
        f"torch_device={config.runtime.device}",
        f"output_dir={result_root / method / dataset_id}",
        f"tracking.enabled={_hydra_value(tracking.enabled)}",
        f"tracking.upload_results={_hydra_value(tracking.upload_results)}",
        f"tracking.entity={tracking.entity}",
        f"tracking.project={tracking.project}",
        f"tracking.group={config.name}",
        f"verbose={config.runtime.verbose}",
        f"profiling.enabled={_hydra_value(_profiling_enabled(config))}",
        *_benchmark_overrides(config, method, dataset_id, random_state),
        *_config_overrides("model", method_config.model),
        *_derived_affinity_overrides(dataset_path, method_config),
        *_config_overrides("training", method_config.training),
    ]
    return command


def _hash_mapping(config: dict) -> str:
    return hash_config(OmegaConf.create(config))


def _popari_identity(command: list[str], repo_root: Path) -> tuple[str, Path]:
    with initialize_config_dir(version_base="1.3", config_dir=str(repo_root / "configs")):
        config = compose(config_name="train", overrides=command[2:])
    result_config = select_minimal_config(config, POPARRI_RESULT_CONFIG_KEYS)
    config_uuid = hash_config(result_config)
    return config_uuid, Path(config.output_dir).resolve() / config_uuid


def build_job(
    config,
    method: str,
    dataset_path: Path,
    result_root: Path,
    repo_root: Path,
    random_state: int,
    *,
    inspire_repo: Path | None = None,
    nsf_repo: Path | None = None,
    overwrite: bool = False,
) -> BenchmarkJob:
    """Build one deterministic benchmark job."""

    if method not in config.methods:
        raise ValueError(f"method must be one of: {', '.join(config.methods)}.")
    dataset_path = dataset_path.resolve()
    result_root = result_root.resolve()
    dataset_id = dataset_path.parent.name
    method_config = config.methods[method]
    backend = method_config.backend
    tracking_project = f"{config.tracking.entity}/{config.tracking.project}" if config.tracking.enabled else None
    if backend == "popari":
        command = _popari_command(config, method, dataset_path, result_root, repo_root, random_state)
        if overwrite:
            command.append("overwrite=true")
        config_uuid, result_directory = _popari_identity(command, repo_root)
        expected_results = tuple(result_directory / path for path in method_config.expected_results)
        return BenchmarkJob(
            method,
            dataset_id,
            config_uuid,
            result_directory,
            expected_results,
            command,
            repo_root,
            tracking_project,
            result_directory / "resource_metrics.json" if _profiling_enabled(config) else None,
        )
    if backend == "stamp":
        model = method_config.model
        training = method_config.training
        result_directory = result_root / method / dataset_id / f"model_seed_{random_state}"
        expected_results = tuple(result_directory / path for path in method_config.expected_results)
        result_path = expected_results[0]
        config_uuid = _hash_mapping(
            {
                "method": method_config.label,
                "data": {"dataset_path": str(dataset_path)},
                "model": {
                    "K": model.K,
                    "counts_layer": model.counts_layer,
                    "batch_key": model.batch_key,
                    "gene_likelihood": model.gene_likelihood,
                },
                "training": {
                    "max_epochs": training.max_epochs,
                    "min_epochs": training.min_epochs,
                    "learning_rate": training.learning_rate,
                    "batch_size": training.batch_size,
                    "random_state": random_state,
                },
                "device": config.runtime.device,
            },
        )
        command = [
            sys.executable,
            str(repo_root / "scripts" / "run_stamp.py"),
            "--dataset-path",
            str(dataset_path),
            "--result-path",
            str(result_path),
            "--n-topics",
            str(model.K),
            "--device",
            str(config.runtime.device),
            "--max-epochs",
            str(training.max_epochs),
            "--min-epochs",
            str(training.min_epochs),
            "--learning-rate",
            str(training.learning_rate),
            "--batch-size",
            str(training.batch_size),
            "--random-state",
            str(random_state),
            "--use-wandb",
            "--wandb-entity",
            str(config.tracking.entity),
            "--wandb-project",
            str(config.tracking.project),
            "--wandb-group",
            str(config.name),
            "--benchmark-name",
            str(config.name),
            "--dataset-id",
            dataset_id,
            "--model-random-state",
            str(random_state),
            "--config-uuid",
            config_uuid,
        ]
        if overwrite:
            command.append("--overwrite")
        if _profiling_enabled(config):
            command.append("--profile")
        return BenchmarkJob(
            method,
            dataset_id,
            config_uuid,
            result_directory,
            expected_results,
            command,
            repo_root,
            tracking_project,
            result_directory / "resource_metrics.json" if _profiling_enabled(config) else None,
        )

    if backend == "inspire":
        if inspire_repo is None:
            raise ValueError("inspire_repo is required for the INSPIRE backend.")
        inspire_repo = inspire_repo.resolve()
        model = method_config.model
        result_directory = result_root / method / dataset_id / f"model_seed_{random_state}"
        config_uuid = _hash_mapping(
            {
                "method": method_config.label,
                "data": {"dataset_path": str(dataset_path)},
                "model": {
                    "n_spatial_factors": model.n_spatial_factors,
                    "n_training_steps": model.n_training_steps,
                },
                "random_state": random_state,
                "runtime": {"device": config.runtime.device},
            },
        )
        expected_results = tuple(result_directory / path for path in method_config.expected_results)
        command = [
            "uv",
            "run",
            "--project",
            str(inspire_repo),
            "python",
            "-m",
            "inspire.experiment",
            f"data.dataset_path={dataset_path}",
            f"model.n_spatial_factors={model.n_spatial_factors}",
            f"model.n_training_steps={model.n_training_steps}",
            f"random_state={random_state}",
            f"runtime.device={config.runtime.device}",
            f"runtime.output_dir={result_directory}",
            f"tracking.entity={config.tracking.entity}",
            f"tracking.project={config.tracking.project}",
            f"tracking.group={config.name}",
            f"tracking.upload_results={_hydra_value(config.tracking.upload_results)}",
            f"+benchmark.name={config.name}",
            f"+benchmark.method={method_config.label}",
            f"+benchmark.dataset_id={dataset_id}",
            f"+benchmark.model_random_state={random_state}",
            f"+config_uuid={config_uuid}",
            f"profiling.enabled={_hydra_value(_profiling_enabled(config))}",
        ]
        return BenchmarkJob(
            method,
            dataset_id,
            config_uuid,
            result_directory,
            expected_results,
            command,
            inspire_repo,
            tracking_project,
            result_directory / "resource_metrics.json" if _profiling_enabled(config) else None,
        )

    if backend == "nsf":
        if nsf_repo is None:
            raise ValueError("nsf_repo is required for the NSF backend.")
        nsf_repo = nsf_repo.resolve()
        model = method_config.model
        training = method_config.training
        identity = {
            "method": method_config.label,
            "data": {"dataset_path": str(dataset_path), "counts_layer": model.counts_layer},
            "model": {
                "n_factors": model.n_factors,
                "likelihood": model.likelihood,
                "initialization_shrinkage": model.initialization_shrinkage,
            },
            "training": OmegaConf.to_container(training, resolve=True),
            "random_state": random_state,
            "runtime": {"device": config.runtime.device},
        }
        config_uuid = _hash_mapping(identity)
        result_directory = result_root / method / dataset_id / config_uuid
        expected_results = tuple(result_directory / path for path in method_config.expected_results)
        command = [
            "uv",
            "run",
            "--project",
            str(nsf_repo),
            "--extra",
            "benchmark",
            "python",
            "-m",
            "spatial_factorization.experiment",
            f"data.dataset_path={dataset_path}",
            f"data.counts_layer={model.counts_layer}",
            f"model.n_factors={model.n_factors}",
            f"model.likelihood={model.likelihood}",
            f"model.initialization_shrinkage={model.initialization_shrinkage}",
            *_config_overrides("training", training),
            f"random_state={random_state}",
            f"runtime.device={config.runtime.device}",
            f"runtime.output_dir={result_directory}",
            f"tracking.enabled={_hydra_value(config.tracking.enabled)}",
            f"tracking.entity={config.tracking.entity}",
            f"tracking.project={config.tracking.project}",
            f"tracking.group={config.name}",
            f"tracking.upload_results={_hydra_value(config.tracking.upload_results)}",
            f"benchmark.name={config.name}",
            f"benchmark.method={method_config.label}",
            f"benchmark.dataset_id={dataset_id}",
            f"benchmark.model_random_state={random_state}",
            f"config_uuid={config_uuid}",
            f"overwrite={_hydra_value(overwrite)}",
        ]
        return BenchmarkJob(
            method,
            dataset_id,
            config_uuid,
            result_directory,
            expected_results,
            command,
            nsf_repo,
            tracking_project,
            result_directory / "resource_metrics.json" if _profiling_enabled(config) else None,
        )

    raise ValueError(f"Unsupported benchmark backend: {backend!r}.")


def _wandb_runs(api, job: BenchmarkJob):
    """Return every execution associated with one result configuration."""

    if job.tracking_project is None:
        return []
    return list(
        api.runs(
            job.tracking_project,
            filters={"config.config_uuid": job.config_uuid},
        ),
    )


def reconcile_job(job: BenchmarkJob, *, overwrite: bool, api) -> bool:
    """Reconcile local and W&B state; return whether to invoke the job."""

    runs = _wandb_runs(api, job)
    if job.tracking_project is None:
        if job.is_complete and not overwrite:
            return False
        if job.result_directory.exists():
            shutil.rmtree(job.result_directory)
        return True
    active_runs = [run for run in runs if run.state in ACTIVE_WANDB_STATES]
    if active_runs:
        states = ", ".join(f"{run.id} ({run.state})" for run in active_runs)
        raise RuntimeError(f"W&B execution for {job.config_uuid} is active: {states}.")

    if overwrite:
        if job.result_directory.exists():
            shutil.rmtree(job.result_directory)
        for run in runs:
            run.delete(delete_artifacts=True)
        return True

    if job.is_complete:
        if any(run.state == "finished" for run in runs):
            return False
        for run in runs:
            run.delete(delete_artifacts=True)
        return True

    if job.result_directory.exists():
        shutil.rmtree(job.result_directory)
    for run in runs:
        run.delete(delete_artifacts=True)
    return True


__all__ = [BenchmarkJob.__name__, build_job.__name__, reconcile_job.__name__]
