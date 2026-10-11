"""Train STAMP on one unified spatial-transcriptomics AnnData dataset."""

import argparse
import importlib
import uuid
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from scipy import sparse

from popari.benchmark import ResourceProfiler, save_resource_metrics
from popari.io import load_anndata, save_anndata


def _validate_counts(adata: ad.AnnData, layer: str) -> None:
    if layer not in adata.layers:
        raise KeyError(
            f"Missing raw counts in layers[{layer!r}]. Regenerate the preprocessed "
            "dataset with an integer count layer before training STAMP.",
        )
    counts = adata.layers[layer]
    values = counts.data if sparse.issparse(counts) else np.asarray(counts)
    if not np.isfinite(values).all():
        raise ValueError(f"layers[{layer!r}] contains non-finite values.")
    if np.any(values < 0):
        raise ValueError(f"layers[{layer!r}] contains negative values.")
    if not np.allclose(values, np.round(values)):
        raise ValueError(f"layers[{layer!r}] must contain integer counts.")


def train_stamp(
    dataset_path: Path,
    result_path: Path,
    *,
    n_topics: int = 20,
    device: str = "cuda:0",
    counts_layer: str = "counts",
    batch_key: str = "batch",
    max_epochs: int = 200,
    min_epochs: int = 50,
    learning_rate: float = 1e-2,
    batch_size: int = 256,
    random_state: int = 0,
    gene_likelihood: str = "nb",
    overwrite: bool = False,
) -> Path:
    """Train STAMP and save its topics in the canonical Popari AnnData
    schema."""

    dataset_path = Path(dataset_path)
    result_path = Path(result_path)
    if result_path.exists() and not overwrite:
        raise FileExistsError(f"STAMP result already exists: {result_path}")

    adata = load_anndata(dataset_path)
    fit_stamp(
        adata,
        n_topics=n_topics,
        device=device,
        counts_layer=counts_layer,
        batch_key=batch_key,
        max_epochs=max_epochs,
        min_epochs=min_epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        random_state=random_state,
        gene_likelihood=gene_likelihood,
    )

    result_path.parent.mkdir(parents=True, exist_ok=True)
    save_anndata(result_path, adata)
    return result_path


def run_tracked_stamp(
    dataset_path: Path,
    result_path: Path,
    *,
    use_wandb: bool = False,
    wandb_entity: str | None = None,
    wandb_project: str | None = None,
    wandb_group: str | None = None,
    benchmark_name: str | None = None,
    dataset_id: str | None = None,
    model_random_state: int | None = None,
    config_uuid: str | None = None,
    profile: bool = False,
    **training_kwargs,
) -> Path:
    """Train STAMP or reuse a local result while recording its location."""

    dataset_path = Path(dataset_path).resolve()
    result_path = Path(result_path).resolve()
    config = {
        "benchmark": {
            "name": benchmark_name,
            "method": "STAMP",
            "dataset_id": dataset_id,
            "model_random_state": model_random_state,
        },
        "config_uuid": config_uuid,
        "data": {"dataset_path": str(dataset_path)},
        "model": {"K": training_kwargs.get("n_topics", 20)},
        "training": training_kwargs,
        "result_directory": str(result_path.parent),
        "result_path": str(result_path),
        "profiling": {"enabled": profile},
    }
    run = None
    if use_wandb:
        wandb = importlib.import_module("wandb")
        wandb_kwargs = {
            "entity": wandb_entity,
            "project": wandb_project,
            "group": wandb_group,
            "config": config,
        }
        wandb_kwargs["id"] = uuid.uuid4().hex
        run = wandb.init(
            **wandb_kwargs,
        )

    overwrite = bool(training_kwargs.get("overwrite", False))
    profile_path = result_path.parent / "resource_metrics.json"
    cache_hit = result_path.exists() and (not profile or profile_path.exists()) and not overwrite
    profiler = ResourceProfiler(
        enabled=profile,
        device=str(training_kwargs.get("device", "cuda:0")),
    )
    try:
        if not cache_hit:
            profiler.start()
            train_stamp(dataset_path, result_path, **training_kwargs)
            metrics = profiler.stop(success=True, workdir=Path(__file__).resolve().parents[1])
            if metrics is not None:
                result = ad.read_h5ad(result_path, backed="r")
                profile_values = metrics.with_dataset(
                    num_observations=result.n_obs,
                    num_samples=result.obs[training_kwargs.get("batch_key", "batch")].nunique(),
                    num_genes=result.n_vars,
                )
                profile_values.update(result.uns.get("runtime_benchmark", {}))
                result.file.close()
                save_resource_metrics(profile_path, profile_values)
        if run is not None:
            summary = {
                "cache_hit": cache_hit,
                "config_uuid": config_uuid,
                "result_directory": str(result_path.parent),
                "result_path": str(result_path),
            }
            if not cache_hit and profile:
                summary.update(profile_values)
            run.summary.update(summary)
    except Exception:
        metrics = profiler.stop(success=False, workdir=Path(__file__).resolve().parents[1])
        if metrics is not None:
            save_resource_metrics(profile_path, metrics.to_dict())
            if run is not None:
                run.summary.update(metrics.to_dict())
        raise
    finally:
        if run is not None:
            run.finish()
    return result_path


def fit_stamp(
    adata: ad.AnnData,
    *,
    n_topics: int = 20,
    device: str = "cuda:0",
    counts_layer: str = "counts",
    batch_key: str = "batch",
    max_epochs: int = 200,
    min_epochs: int = 50,
    learning_rate: float = 1e-2,
    batch_size: int = 256,
    random_state: int = 0,
    gene_likelihood: str = "nb",
    topic_key: str = "X_stamp",
) -> ad.AnnData:
    """Fit STAMP to a prepared AnnData object and materialize its results."""

    if n_topics <= 0:
        raise ValueError("n_topics must be positive.")
    if min_epochs < 0 or max_epochs < min_epochs:
        raise ValueError("Epoch counts must satisfy 0 <= min_epochs <= max_epochs.")
    _validate_counts(adata, counts_layer)
    if batch_key not in adata.obs:
        raise KeyError(f"Missing batch annotation obs[{batch_key!r}].")
    if "spatial_connectivities" not in adata.obsp:
        adata.obsp["spatial_connectivities"] = adata.obsp["adjacency_matrix"].copy()

    import sctm

    sctm.seed.seed_everything(random_state)
    model = sctm.stamp.STAMP(
        adata,
        n_topics=n_topics,
        layer=counts_layer,
        gene_likelihood=gene_likelihood,
        categorical_covariate_keys=[batch_key],
    )
    model.train(
        max_epochs=max_epochs,
        min_epochs=min_epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        device=device,
    )

    topics = model.get_cell_by_topic(device=device).loc[adata.obs_names]
    metagenes = model.get_feature_by_topic(device=device).loc[adata.var_names]
    if topics.shape != (adata.n_obs, n_topics):
        raise ValueError(f"STAMP returned cell-topic values with shape {topics.shape}.")
    if metagenes.shape != (adata.n_vars, n_topics):
        raise ValueError(f"STAMP returned gene-topic values with shape {metagenes.shape}.")

    adata.obsm[topic_key] = topics.to_numpy()
    adata.obsm["X"] = topics.to_numpy(copy=True)
    adata.uns["M"] = metagenes.to_numpy()
    adata.uns["stamp"] = {
        "n_topics": n_topics,
        "counts_layer": counts_layer,
        "batch_key": batch_key,
        "max_epochs": max_epochs,
        "min_epochs": min_epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "random_state": random_state,
        "device": device,
        "gene_likelihood": gene_likelihood,
        "topic_key": topic_key,
    }
    return adata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--result-path", type=Path, required=True)
    parser.add_argument("--n-topics", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--counts-layer", default="counts")
    parser.add_argument("--batch-key", default="batch")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--gene-likelihood", default="nb")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-group")
    parser.add_argument("--benchmark-name")
    parser.add_argument("--dataset-id")
    parser.add_argument("--model-random-state", type=int)
    parser.add_argument("--config-uuid")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    output = run_tracked_stamp(**vars(args))
    print(f"Saved STAMP result: {output}")


if __name__ == "__main__":
    main()
