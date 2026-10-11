"""Run one configured method/dataset simulation benchmark job."""

import os
import shlex
import subprocess
from pathlib import Path

import hydra
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from popari.benchmark import build_job, discover_datasets, reconcile_job, resolve_task, validate_benchmark_config


def run_from_config(config: DictConfig) -> None:
    """Resolve and execute one benchmark task from a Hydra configuration."""

    validate_benchmark_config(config)
    if config.method not in config.methods:
        methods = ", ".join(config.methods)
        raise ValueError(f"method must be one of: {methods}.")

    task_index = config.task_index
    if task_index is None:
        task_index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))

    repo_root = Path(__file__).resolve().parents[1]
    data_root = Path(config.data_root).resolve()
    result_root = Path(config.result_root).resolve()
    datasets = discover_datasets(data_root)
    source_path, random_state = resolve_task(
        datasets,
        list(config.model_random_states),
        int(task_index),
    )

    # The existing job builder composes train.yaml in its own Hydra context.
    GlobalHydra.instance().clear()
    job = build_job(
        config,
        config.method,
        source_path,
        result_root,
        repo_root,
        random_state,
        inspire_repo=Path(config.inspire_repo).resolve(),
        nsf_repo=Path(config.nsf_repo).resolve(),
        overwrite=config.overwrite,
    )
    if config.dry_run:
        print(f"config_uuid={job.config_uuid}")
        print(shlex.join(job.command))
        return

    api = None
    if config.tracking.enabled:
        import wandb

        api = wandb.Api()
    if not reconcile_job(job, overwrite=config.overwrite, api=api):
        print(f"Using canonical cached result: {job.result_directory}")
        return
    environment = os.environ.copy()
    environment.pop("WANDB_RUN_ID", None)
    environment.pop("WANDB_RESUME", None)
    subprocess.run(job.command, cwd=job.workdir, env=environment, check=True)


@hydra.main(config_path="../configs", config_name="run_simulation_benchmark", version_base="1.3")
def main(config: DictConfig) -> None:
    """Hydra entry point for one simulation benchmark job."""

    run_from_config(config)


if __name__ == "__main__":
    main()
