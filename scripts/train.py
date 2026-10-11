import shutil
import sys
import uuid
from pathlib import Path

import hydra
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

from popari.benchmark import ResourceProfiler, save_resource_metrics
from popari.config import POPARRI_RESULT_CONFIG_KEYS, hash_config, select_minimal_config
from popari.io import save_anndata_hierarchy
from popari.model import Popari
from popari.schema import SCHEMA_VERSION
from popari.train import Trainer
from popari.wandb_util import log_popari_results

RESULT_CONFIG_KEYS = POPARRI_RESULT_CONFIG_KEYS


def configure_logging(verbose: int) -> None:
    """Configure canonical training logs without disrupting tqdm bars."""

    level = "WARNING" if verbose == 0 else "DEBUG" if verbose >= 3 else "INFO"
    logger.remove()
    logger.add(
        lambda message: tqdm.write(message, end="", file=sys.stderr),
        level=level,
        colorize=sys.stderr.isatty(),
    )


def _record_cache_hit(wandb_kwargs: dict, config_uuid: str, result_directory: Path) -> None:
    """Register a completed local result under its canonical W&B run."""

    import wandb

    run = wandb.init(**wandb_kwargs)
    run.summary["cache_hit"] = True
    run.summary["config_uuid"] = config_uuid
    run.summary["result_directory"] = str(result_directory)
    run.finish()


def train_from_config(config: DictConfig) -> Path:
    """Train Popari from a resolved Hydra configuration."""

    # Resolve model arguments.
    model_kwargs = OmegaConf.to_container(config.model, resolve=True)
    model_kwargs = {key: value for key, value in model_kwargs.items() if value is not None}
    dataset_path = Path(config.data.dataset_path)
    if not dataset_path.is_absolute():
        raise ValueError("data.dataset_path must be absolute.")
    model_kwargs["dataset_path"] = dataset_path

    dtype = getattr(torch, config.dtype, None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("dtype must name a floating-point PyTorch dtype.")

    model_kwargs["initial_context"] = {
        "device": config.initial_device,
        "dtype": dtype,
    }
    model_kwargs["torch_context"] = {
        "device": config.torch_device,
        "dtype": dtype,
    }
    model_kwargs["verbose"] = config.verbose

    # Derive and reserve the result directory from the effective configuration.
    result_config = select_minimal_config(config, RESULT_CONFIG_KEYS)
    config_uuid = hash_config(result_config)
    result_directory = Path(config.output_dir).resolve() / config_uuid
    resolved_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    resolved_config["config_uuid"] = config_uuid
    resolved_config["result_directory"] = str(result_directory)

    # Resolve W&B arguments.
    wandb_kwargs = None
    if config.tracking.enabled:
        wandb_kwargs = OmegaConf.to_container(config.tracking, resolve=True)
        wandb_kwargs.pop("enabled")
        wandb_kwargs.pop("upload_results")
        wandb_kwargs = {key: value for key, value in wandb_kwargs.items() if value is not None}
        wandb_kwargs["config"] = OmegaConf.to_container(resolved_config, resolve=True)
        wandb_kwargs["id"] = uuid.uuid4().hex

    profile_path = result_directory / "resource_metrics.json"
    expected_results = [result_directory / f"level_{level}.h5ad" for level in range(config.model.hierarchical_levels)]
    if config.profiling.enabled:
        expected_results.append(profile_path)
    if config.overwrite and result_directory.exists():
        logger.info("Removing cached Popari result at {}", result_directory)
        shutil.rmtree(result_directory)
    if result_directory.exists():
        if all(path.is_file() for path in expected_results):
            logger.info("Using cached Popari result at {}", result_directory)
            if wandb_kwargs is not None:
                _record_cache_hit(wandb_kwargs, config_uuid, result_directory)
            return result_directory
        raise FileExistsError(f"Incomplete result directory already exists: {result_directory}")

    result_directory.mkdir(parents=True)
    OmegaConf.save(resolved_config, result_directory / "config.yaml")

    profiler = ResourceProfiler(enabled=config.profiling.enabled, device=config.torch_device)
    profiler.start()
    model = None
    try:
        model = Popari(**model_kwargs)
        with Trainer(
            model,
            nmf_iterations=config.training.nmf_iterations,
            spatial_preiterations=config.training.spatial_preiterations,
            iterations=config.training.iterations,
            verbose=config.verbose,
            use_wandb=config.tracking.enabled,
            wandb_kwargs=wandb_kwargs,
        ) as trainer:
            trainer.train()
            hierarchy = model.materialize_results()
            save_anndata_hierarchy(result_directory, hierarchy)
            metrics = profiler.stop(success=True, workdir=Path(__file__).resolve().parents[1])
            if metrics is not None:
                profile = metrics.with_dataset(
                    num_observations=model.adata.n_obs,
                    num_samples=len(model.replicate_names),
                    num_genes=model.adata.n_vars,
                )
                profile.update(model.adata.uns.get("runtime_benchmark", {}))
                save_resource_metrics(profile_path, profile)
            if trainer.wandb_run is not None:
                trainer.wandb_run.summary["config_uuid"] = config_uuid
                trainer.wandb_run.summary["result_directory"] = str(result_directory)
                if metrics is not None:
                    trainer.wandb_run.summary.update(profile)
                if config.tracking.upload_results:
                    log_popari_results(
                        trainer.wandb_run,
                        result_directory,
                        metadata={
                            "schema_version": SCHEMA_VERSION,
                            "hierarchical_levels": len(hierarchy),
                            "config_uuid": config_uuid,
                        },
                    )
            return result_directory
    except Exception:
        metrics = profiler.stop(success=False, workdir=Path(__file__).resolve().parents[1])
        if metrics is not None:
            profile = metrics.to_dict()
            if model is not None:
                profile = metrics.with_dataset(
                    num_observations=model.adata.n_obs,
                    num_samples=len(model.replicate_names),
                    num_genes=model.adata.n_vars,
                )
                profile.update(model.adata.uns.get("runtime_benchmark", {}))
            save_resource_metrics(profile_path, profile)
        raise


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(config: DictConfig) -> None:
    """Hydra entry point for one Popari training run."""

    configure_logging(config.verbose)
    train_from_config(config)


if __name__ == "__main__":
    main()
