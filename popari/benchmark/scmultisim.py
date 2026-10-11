"""Canonical data preparation for scMultiSim benchmarks."""

from collections.abc import Iterable, Sequence
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

from popari.preprocessing import compute_spatial_neighbors
from popari.schema import DATASET_NAME_KEY, SAMPLE_KEY_KEY, SCHEMA_VERSION, SCHEMA_VERSION_KEY

SCMULTISIM_CELL_TYPES = ("4", "5", "7", "8", "9")


def _integer_counts(dataset: ad.AnnData):
    counts = dataset.X
    values = counts.data if sparse.issparse(counts) else np.asarray(counts)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("scMultiSim counts must be finite and nonnegative.")
    if not np.allclose(values, np.round(values)):
        raise ValueError("scMultiSim counts must be integer-valued.")
    if sparse.issparse(counts):
        return counts.astype(np.int64).tocsr()
    return np.asarray(np.round(counts), dtype=np.int64)


def _prepare_replicate(dataset: ad.AnnData, categories: Sequence[str]) -> ad.AnnData:
    dataset = dataset.copy()
    sample = str(dataset.uns["sample"]["name"])
    if "cell_type" not in dataset.obs:
        raise KeyError("Raw scMultiSim data must contain obs['cell_type'].")

    labels = dataset.obs["cell_type"].astype(str)
    unknown = sorted(set(labels).difference(categories))
    if unknown:
        raise ValueError(f"Unknown scMultiSim cell types in sample {sample!r}: {unknown}.")
    missing = sorted(set(categories).difference(labels))
    if missing:
        raise ValueError(f"Sample {sample!r} is missing scMultiSim cell types: {missing}.")

    dataset.popari.name = sample
    dataset.obs["batch"] = sample
    dataset.obs["sample"] = sample
    dataset.obs["cell_type"] = pd.Categorical(labels, categories=categories, ordered=True)
    dataset.obs["batch"] = dataset.obs["batch"].astype("category")
    dataset.obs["sample"] = dataset.obs["sample"].astype("category")
    diffusion = dataset.uns.get("cci", {}).get("spatial_diffusion")
    if diffusion is not None:
        dataset.obs["diffusion_time"] = float(diffusion["time"])

    dataset.layers["counts"] = _integer_counts(dataset)
    dataset.X = dataset.layers["counts"].copy()
    sc.pp.normalize_total(dataset, target_sum=1e4)
    sc.pp.log1p(dataset)
    if sparse.issparse(dataset.X):
        dataset.X = dataset.X.tocsr()
    compute_spatial_neighbors(dataset)
    return dataset


def prepare_scmultisim_datasets(
    raw_datasets: Iterable[ad.AnnData],
    *,
    categories: Sequence[str] = SCMULTISIM_CELL_TYPES,
) -> ad.AnnData:
    """Combine raw replicates into one canonical multisample dataset."""

    categories = tuple(map(str, categories))
    prepared = tuple(_prepare_replicate(dataset, categories) for dataset in raw_datasets)
    if not prepared:
        raise ValueError("At least one raw scMultiSim replicate is required.")

    samples = [dataset.popari.name for dataset in prepared]
    combined = ad.concat(prepared, index_unique="-", pairwise=True)
    combined.obs["batch"] = pd.Categorical(combined.obs["batch"].astype(str), categories=samples, ordered=True)
    combined.obs["sample"] = pd.Categorical(combined.obs["sample"].astype(str), categories=samples, ordered=True)
    combined.obs["cell_type"] = pd.Categorical(
        combined.obs["cell_type"].astype(str),
        categories=categories,
        ordered=True,
    )
    category_codes = combined.obs["cell_type"].cat.codes.to_numpy()
    combined.obsm["ground_truth_X"] = np.eye(len(categories), dtype=float)[category_codes]
    combined.uns[DATASET_NAME_KEY] = "scmultisim"
    combined.uns[SAMPLE_KEY_KEY] = "batch"
    combined.uns[SCHEMA_VERSION_KEY] = SCHEMA_VERSION
    combined.uns["scmultisim"] = {"cell_types": list(categories)}

    benchmark_metadata = [dataset.uns.get("benchmark", {}) for dataset in prepared]
    if benchmark_metadata and all(metadata == benchmark_metadata[0] for metadata in benchmark_metadata):
        combined.uns["benchmark"] = dict(benchmark_metadata[0])
    simulation_options = prepared[0].uns.get("options", {})
    combined.uns["simulation"] = {
        key: simulation_options[key] for key in ("cif_sigma", "diff_cif_fraction") if key in simulation_options
    }
    combined.popari.validate()
    return combined


def prepare_scmultisim_case(
    raw_paths: Iterable[str | Path],
    output_path: str | Path,
    *,
    categories: Sequence[str] = SCMULTISIM_CELL_TYPES,
) -> Path:
    """Prepare and save one generated scMultiSim cohort."""

    raw_paths = tuple(Path(path) for path in raw_paths)
    dataset = prepare_scmultisim_datasets(
        (ad.read_h5ad(path) for path in raw_paths),
        categories=categories,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.write_h5ad(output_path)
    return output_path


__all__ = [
    "SCMULTISIM_CELL_TYPES",
    prepare_scmultisim_case.__name__,
    prepare_scmultisim_datasets.__name__,
]
