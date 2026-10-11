"""Utilities for the scMultiSim Popari/STAMP reviewer benchmark."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from omegaconf import DictConfig
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array
from scipy.spatial.distance import cosine
from scipy.stats import pearsonr

from popari.analysis import (
    compute_category_edge_rates,
    compute_edge_interactions,
    compute_pair_edge_classification_scores,
    compute_posthoc_colocalization,
    frequency_weighted_interaction_matrix,
    match_categories_to_factors,
)
from popari.io import load_anndata, save_anndata
from popari.preprocessing import compute_spatial_neighbors
from popari.schema import DATASET_NAME_KEY, SAMPLE_KEY_KEY, SCHEMA_VERSION, SCHEMA_VERSION_KEY

REFERENCE_REPLICATE = "spatial_mix_45"
PERTURBED_REPLICATE = "spatial_mix_89"
CELL_TYPES = ("4", "5", "7", "8", "9")
DIFF_CIF_FRACTIONS = tuple(round(index / 10, 1) for index in range(1, 11))
ALPHA_MEANS = (0.02, 0.05, 0.1, 0.2, 0.5)
POSTHOC_COLOCALIZATION_KEYS = {
    "pearson": "pearson_correlation",
    "cosine": "cosine_similarity",
    "hotspot": "hotspot_local_correlation",
}
NEGATIVE_POSTHOC_COLOCALIZATION_KEYS = {
    method: f"negative_{key}" for method, key in POSTHOC_COLOCALIZATION_KEYS.items()
}


def factorize_posthoc_affinities(
    adata: ad.AnnData,
    affinity_key: str,
    rank: int,
    *,
    output_key: str,
    n_epochs: int = 2_000,
    learning_rate: float = 5e-2,
    random_state: int = 0,
) -> dict[str, object]:
    """Fit ``Sigma_t ~= A.T @ B_t @ A`` to sample-specific matrices.

    ``A`` is shared and row stochastic, while each ``B_t`` is symmetric. This
    provides a constrained posthoc decomposition for methods that only return
    embeddings. The factors are not uniquely identifiable from the effective
    matrices alone, so factor-level comparisons should be treated as
    diagnostics rather than independent estimands.

    """

    import torch

    samples = tuple(adata.popari.sample_names)
    affinities = adata.uns.get(affinity_key)
    if not isinstance(affinities, dict) or set(affinities) != set(samples):
        raise ValueError(f"`adata.uns[{affinity_key!r}]` must contain one matrix for every sample.")

    matrices = np.stack([np.asarray(affinities[sample], dtype=float) for sample in samples])
    if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError("Posthoc affinity matrices must be square and have the same shape.")
    if not 1 <= rank <= matrices.shape[1]:
        raise ValueError(f"rank must satisfy 1 <= rank <= {matrices.shape[1]}.")
    if not np.isfinite(matrices).all():
        raise ValueError("Posthoc affinity matrices must contain only finite values.")

    generator = torch.Generator(device="cpu").manual_seed(random_state)
    target = torch.as_tensor(matrices, dtype=torch.float64)
    transform_logits = torch.nn.Parameter(
        torch.randn(rank, matrices.shape[1], generator=generator, dtype=torch.float64),
    )
    interactions = torch.nn.Parameter(torch.randn(len(samples), rank, rank, generator=generator, dtype=torch.float64))
    optimizer = torch.optim.Adam((transform_logits, interactions), lr=learning_rate)
    target_scale = target.square().sum(dim=(1, 2)).clamp_min(torch.finfo(target.dtype).eps)

    for _ in range(n_epochs):
        optimizer.zero_grad(set_to_none=True)
        transform = transform_logits.softmax(dim=1)
        symmetric_interactions = (interactions + interactions.transpose(1, 2)) / 2
        reconstruction = transform.T.unsqueeze(0) @ symmetric_interactions @ transform.unsqueeze(0)
        loss = ((reconstruction - target).square().sum(dim=(1, 2)) / target_scale).mean()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        transform = transform_logits.softmax(dim=1)
        symmetric_interactions = (interactions + interactions.transpose(1, 2)) / 2
        reconstruction = transform.T.unsqueeze(0) @ symmetric_interactions @ transform.unsqueeze(0)
        relative_error = torch.sqrt(
            (reconstruction - target).square().sum(dim=(1, 2)) / target_scale,
        )

    factors = {
        "A": transform.numpy(),
        "B": {sample: symmetric_interactions[index].numpy() for index, sample in enumerate(samples)},
        "source_affinity_key": affinity_key,
        "relative_reconstruction_error": {sample: float(relative_error[index]) for index, sample in enumerate(samples)},
    }
    adata.uns[output_key] = factors
    return factors


def scmultisim_diff_cif_experiment_name(diff_cif_fraction: float) -> str:
    """Return the packaged scMultiSim experiment name for one sweep value."""

    fraction_label = f"{diff_cif_fraction:.1f}".replace(".", "_")
    return f"spatial_mixing_no_cci_phyla5_multisample_diff_cif_fraction_{fraction_label}"


def diff_cif_fraction_from_experiment(experiment_name: str) -> float:
    """Parse ``diff_cif_fraction`` from a packaged scMultiSim experiment
    name."""

    match = re.search(r"diff_cif_fraction_(\d+)_(\d+)$", experiment_name)
    if match is None:
        raise ValueError(f"Could not parse diff_cif_fraction from {experiment_name!r}.")
    return float(f"{match.group(1)}.{match.group(2)}")


def benchmark_root(cfg: DictConfig) -> Path:
    """Return the benchmark root path from Hydra config."""

    from hydra.utils import to_absolute_path

    root = cfg.get("benchmark_root", "../../data/scmultisim_popari_stamp_benchmark")
    return Path(to_absolute_path(str(root))).resolve()


def alpha_mean_variant(alpha_mean: float) -> str:
    """Return the benchmark directory label for one capture efficiency."""

    value = f"{float(alpha_mean):g}".replace(".", "_")
    return f"alpha_mean_{value}"


def benchmark_variant(cfg: DictConfig) -> str | None:
    """Resolve an explicit or observation-noise-derived benchmark variant."""

    if explicit_variant := cfg.get("benchmark_variant"):
        return str(explicit_variant)
    diffusion = cfg.experiment.get("spatial_diffusion")
    if diffusion is not None and bool(diffusion.get("enabled", False)):
        cohort = int(diffusion.get("cohort", 0))
        replicates_per_time = int(diffusion.get("replicates_per_time", 1))
        if replicates_per_time == 1:
            return f"pilot/cohort_{cohort}"
        cif_sigma = float(cfg.experiment.options.get("cif_sigma", 0.1))
        sigma_label = f"{cif_sigma:g}".replace(".", "_")
        return f"replicated/cif_sigma_{sigma_label}/cohort_{cohort}"
    noise_config = cfg.get("observation_noise")
    if noise_config is not None and bool(noise_config.get("enabled", False)):
        return alpha_mean_variant(float(noise_config.alpha_mean))
    return None


def experiment_dir(cfg: DictConfig) -> Path:
    """Return the output directory for the configured scMultiSim experiment."""

    path = benchmark_root(cfg) / str(cfg.experiment.name)
    variant = benchmark_variant(cfg)
    return path / variant if variant is not None else path


def benchmark_replicate_names(cfg: DictConfig) -> tuple[str, ...]:
    """Return ordered replicate names from the composed experiment."""

    diffusion = cfg.experiment.get("spatial_diffusion")
    if diffusion is None or not bool(diffusion.get("enabled", False)):
        return (REFERENCE_REPLICATE, PERTURBED_REPLICATE)

    from scmultisim.experiment import build_replicates

    _base_options, replicates = build_replicates(cfg)
    return tuple(str(replicate["name"]) for replicate in replicates)


def raw_replicate_paths(case_dir: Path, replicate_names=None) -> dict[str, Path]:
    """Return expected raw replicate H5AD paths for a benchmark case."""

    if replicate_names is None:
        replicate_names = (REFERENCE_REPLICATE, PERTURBED_REPLICATE)
    raw_dir = case_dir / "raw"
    return {replicate: raw_dir / f"{replicate}.h5ad" for replicate in replicate_names}


def generate_raw_scmultisim_outputs(cfg: DictConfig) -> tuple[Path, ...]:
    """Generate the configured raw scMultiSim replicate files."""

    from scmultisim.experiment import simulate_datasets_from_config

    case_dir = experiment_dir(cfg)
    replicate_names = benchmark_replicate_names(cfg)
    paths = raw_replicate_paths(case_dir, replicate_names)
    overwrite = bool(cfg.get("overwrite", False))
    if not overwrite and all(path.exists() for path in paths.values()):
        return tuple(paths[replicate] for replicate in replicate_names)

    datasets = simulate_datasets_from_config(cfg)
    datasets_by_name = {str(dataset.uns["sample"]["name"]): dataset for dataset in datasets}
    missing_replicates = set(paths).difference(datasets_by_name)
    if missing_replicates:
        missing = ", ".join(sorted(missing_replicates))
        raise ValueError(f"Simulation did not produce expected replicate(s): {missing}.")

    next(iter(paths.values())).parent.mkdir(parents=True, exist_ok=True)
    cohort = int(
        cfg.get(
            "benchmark_cohort",
            cfg.experiment.get("spatial_diffusion", {}).get("cohort", 0),
        ),
    )
    for replicate_name, path in paths.items():
        dataset = datasets_by_name[replicate_name]
        dataset.uns["benchmark"] = {"cohort": cohort}
        if "counts_obs" in dataset.layers:
            dataset.layers["true_counts"] = dataset.X.copy()
            dataset.X = dataset.layers["counts_obs"].copy()
            del dataset.layers["counts_obs"]
        dataset.write_h5ad(path)

    return tuple(paths[replicate] for replicate in replicate_names)


def load_raw_scmultisim_outputs(cfg: DictConfig) -> tuple[ad.AnnData, ...]:
    """Load raw benchmark replicates produced by the generation stage."""

    replicate_names = benchmark_replicate_names(cfg)
    paths = raw_replicate_paths(experiment_dir(cfg), replicate_names)
    missing = [path for path in paths.values() if not path.exists()]
    if missing:
        missing_paths = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Missing raw scMultiSim replicate(s): {missing_paths}. "
            "Run scripts/generate_scmultisim_benchmark.py for this experiment first.",
        )

    return tuple(ad.read_h5ad(paths[replicate]) for replicate in replicate_names)


def load_raw_scmultisim_case(case_dir: Path) -> tuple[ad.AnnData, ...]:
    """Load every generated replicate from an explicit benchmark case."""

    raw_paths = sorted((case_dir / "raw").glob("*.h5ad"))
    if not raw_paths:
        raise FileNotFoundError(f"No raw scMultiSim replicates found in {case_dir / 'raw'}.")
    return tuple(ad.read_h5ad(path) for path in raw_paths)


def _prepare_method_input(raw_datasets: tuple[ad.AnnData, ...], *, kind: str) -> ad.AnnData:
    """Prepare raw replicates as one canonical multisample AnnData."""

    if kind == "popari":
        prepared = tuple(prepare_popari_dataset(dataset) for dataset in raw_datasets)
    elif kind == "stamp":
        prepared = tuple(prepare_stamp_dataset(dataset) for dataset in raw_datasets)
    else:
        raise ValueError("kind must be either 'popari' or 'stamp'.")

    sample_names = [dataset.popari.name for dataset in prepared]
    noise_by_sample = {
        sample: dict(dataset.uns["observation_noise"])
        for sample, dataset in zip(sample_names, prepared, strict=True)
        if "observation_noise" in dataset.uns
    }
    diffusion_by_sample = {
        sample: dict(dataset.uns["cci"]["spatial_diffusion"])
        for sample, dataset in zip(sample_names, prepared, strict=True)
        if dataset.uns.get("cci", {}).get("spatial_diffusion") is not None
    }
    combined = ad.concat(prepared, index_unique="-", pairwise=True)
    combined.obs["batch"] = pd.Categorical(
        combined.obs["batch"].astype(str),
        categories=sample_names,
        ordered=True,
    )
    combined.uns[DATASET_NAME_KEY] = "multisample"
    combined.uns[SAMPLE_KEY_KEY] = "batch"
    combined.uns[SCHEMA_VERSION_KEY] = SCHEMA_VERSION
    if noise_by_sample:
        alpha_means = {float(metadata["alpha_mean"]) for metadata in noise_by_sample.values()}
        if len(alpha_means) != 1:
            raise ValueError("All benchmark samples must use the same alpha_mean.")
        combined.uns["observation_noise"] = {
            "alpha_mean": alpha_means.pop(),
            "samples": noise_by_sample,
        }
    if diffusion_by_sample:
        combined.uns["spatial_diffusion"] = diffusion_by_sample
    benchmark_metadata = [dataset.uns.get("benchmark", {}) for dataset in prepared]
    if benchmark_metadata and all(metadata == benchmark_metadata[0] for metadata in benchmark_metadata):
        combined.uns["benchmark"] = dict(benchmark_metadata[0])
    simulation_options = prepared[0].uns.get("options", {})
    combined.uns["simulation"] = {
        key: simulation_options[key] for key in ("cif_sigma", "diff_cif_fraction") if key in simulation_options
    }
    combined.popari.validate()
    return combined


def build_method_input(cfg: DictConfig, *, kind: str) -> ad.AnnData:
    """Build a method input from a composed simulation configuration."""

    return _prepare_method_input(load_raw_scmultisim_outputs(cfg), kind=kind)


def build_method_input_from_case(case_dir: Path, *, kind: str) -> ad.AnnData:
    """Build a method input directly from an existing benchmark case."""

    return _prepare_method_input(load_raw_scmultisim_case(case_dir), kind=kind)


def prepare_popari_dataset(dataset: ad.AnnData) -> ad.AnnData:
    """Prepare one raw scMultiSim replicate for Popari training."""

    dataset = dataset.copy()
    sample_name = str(dataset.uns["sample"]["name"])
    dataset.popari.name = sample_name
    dataset.obs["batch"] = sample_name
    _attach_diffusion_time(dataset)
    dataset.layers["counts"] = csr_array(dataset.X.copy())
    for key in ["cell_type", "sample", "condition", "batch"]:
        if key in dataset.obs:
            dataset.obs[key] = dataset.obs[key].astype("category")

    sc.pp.normalize_total(dataset, target_sum=1e4)
    sc.pp.log1p(dataset)
    dataset.X = csr_array(dataset.X)
    compute_spatial_neighbors(dataset)
    return dataset


def prepare_stamp_dataset(dataset: ad.AnnData) -> ad.AnnData:
    """Prepare one raw scMultiSim replicate for STAMP training."""

    dataset = dataset.copy()
    sample_name = str(dataset.uns["sample"]["name"])
    dataset.popari.name = sample_name
    dataset.obs["batch"] = sample_name
    dataset.obs["sample"] = sample_name
    _attach_diffusion_time(dataset)
    for key in ["cell_type", "sample", "condition", "batch"]:
        if key in dataset.obs:
            dataset.obs[key] = dataset.obs[key].astype("category")

    counts = dataset.X.toarray() if hasattr(dataset.X, "toarray") else np.asarray(dataset.X)
    if not np.allclose(counts, np.round(counts)):
        raise ValueError("STAMP requires integer count data.")
    dataset.layers["counts"] = csr_array(np.round(counts).astype(np.int64))
    compute_spatial_neighbors(dataset)
    dataset.obsp["spatial_connectivities"] = dataset.obsp["adjacency_matrix"]
    return dataset


def _attach_diffusion_time(dataset: ad.AnnData) -> None:
    diffusion = dataset.uns.get("cci", {}).get("spatial_diffusion")
    if diffusion is not None:
        dataset.obs["diffusion_time"] = float(diffusion["time"])


def method_specs(kind: str) -> list[tuple[str, str]]:
    """Return ``(method label, affinity key)`` pairs for a trained result
    kind."""

    if kind == "popari":
        return [
            ("Popari", "Sigma_x_inv"),
            ("Popari post-hoc empirical", "empirical_correlation"),
            ("Popari post-hoc PCC", "negative_pearson_correlation"),
            ("Popari post-hoc cosine", "negative_cosine_similarity"),
            ("Popari post-hoc Hotspot", "negative_hotspot_local_correlation"),
        ]
    if kind == "stamp":
        return [
            ("STAMP post-hoc empirical", "stamp_empirical_correlation"),
            ("STAMP post-hoc PCC", "negative_pearson_correlation"),
            ("STAMP post-hoc cosine", "negative_cosine_similarity"),
            ("STAMP post-hoc Hotspot", "negative_hotspot_local_correlation"),
        ]
    raise ValueError("kind must be either 'popari' or 'stamp'.")


def string_labeled_matrix(matrix, labels) -> pd.DataFrame:
    """Return a DataFrame with string cell-type labels."""

    labels = [str(label) for label in labels]
    return pd.DataFrame(matrix, index=labels, columns=labels)


def ground_truth_edge_rate_difference(adata: ad.AnnData, categories=CELL_TYPES) -> pd.DataFrame:
    """Compute the replicate difference in ground-truth cell-type edge rates."""

    edge_rates = {
        sample: compute_category_edge_rates(
            adata,
            categories=categories,
            sample=sample,
            category_key="cell_type",
            neighbor_key="adjacency_matrix",
        )
        for sample in adata.popari.sample_names
    }
    return edge_rates[PERTURBED_REPLICATE] - edge_rates[REFERENCE_REPLICATE]


def interaction_matrices_for_key(
    adata: ad.AnnData,
    affinity_key: str,
    categories=CELL_TYPES,
) -> dict[str, pd.DataFrame]:
    """Compute category interaction matrices for one affinity key."""

    interaction_matrices = {}
    for sample in adata.popari.sample_names:
        affinity = adata.uns[affinity_key][sample]
        interactions = compute_edge_interactions(
            adata,
            sample=sample,
            affinity=affinity,
            embedding_key="X",
            rescale=True,
        )
        interaction_matrix, _ = interactions.category_summary(
            adata.obs.iloc[adata.popari.sample_indices(sample)]["cell_type"],
            categories=list(categories),
        )
        interaction_matrices[sample] = interaction_matrix
    return interaction_matrices


def sample_edge_rate_matrices(adata: ad.AnnData, categories=CELL_TYPES) -> dict[str, pd.DataFrame]:
    """Return one ground-truth category edge-rate matrix per sample."""

    return {
        sample: compute_category_edge_rates(
            adata,
            categories=categories,
            sample=sample,
            category_key="cell_type",
            neighbor_key="adjacency_matrix",
        )
        for sample in adata.popari.sample_names
    }


def weighted_interaction_matrices(
    adata: ad.AnnData,
    affinity_key: str,
    categories=CELL_TYPES,
) -> dict[str, pd.DataFrame]:
    """Return one frequency-weighted interaction matrix per sample."""

    interactions = interaction_matrices_for_key(adata, affinity_key, categories=categories)
    edge_rates = sample_edge_rate_matrices(adata, categories=categories)
    return {
        sample: frequency_weighted_interaction_matrix(interactions[sample], edge_rates[sample])
        for sample in interactions
    }


def weighted_interaction_difference(
    adata: ad.AnnData,
    affinity_key: str,
    categories=CELL_TYPES,
) -> pd.DataFrame:
    """Compute a frequency-weighted method interaction difference matrix."""

    weighted = weighted_interaction_matrices(adata, affinity_key, categories=categories)
    return weighted[PERTURBED_REPLICATE] - weighted[REFERENCE_REPLICATE]


def diffusion_matrix_slope(
    adata: ad.AnnData,
    matrices: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Fit the group-mean matrix slope over diffusion time."""

    sample_times = {}
    for sample in adata.popari.sample_names:
        indices = adata.popari.sample_indices(sample)
        times = np.unique(adata.obs.iloc[indices]["diffusion_time"].astype(float))
        if len(times) != 1:
            raise ValueError(f"Sample {sample!r} must have exactly one diffusion time.")
        sample_times[sample] = float(times[0])

    unique_times = sorted(set(sample_times.values()))
    if len(unique_times) < 2:
        raise ValueError("At least two diffusion times are required to fit a slope.")
    group_means = []
    for diffusion_time in unique_times:
        samples = [sample for sample, value in sample_times.items() if value == diffusion_time]
        group_means.append(np.mean([matrices[sample].to_numpy() for sample in samples], axis=0))

    design = np.asarray(unique_times, dtype=float)
    centered = design - design.mean()
    slopes = np.tensordot(centered, np.stack(group_means), axes=(0, 0)) / np.square(centered).sum()
    template = next(iter(matrices.values()))
    return pd.DataFrame(slopes, index=template.index, columns=template.columns)


def ground_truth_category_accordance_matrices(
    adata: ad.AnnData,
    categories=CELL_TYPES,
) -> dict[str, pd.DataFrame]:
    """Return centered spatial correlations of ground-truth categories."""

    categories = [str(category) for category in categories]
    matrices = {}
    for sample in adata.popari.sample_names:
        indices = adata.popari.sample_indices(sample)
        labels = adata.obs.iloc[indices]["cell_type"].astype(str).to_numpy()
        indicators = np.column_stack([labels == category for category in categories]).astype(float)
        source, target = adata.obsp["adjacency_matrix"][indices][:, indices].nonzero()
        if len(source) == 0:
            correlation = np.zeros((len(categories), len(categories)))
        else:
            source_values = indicators[source]
            target_values = indicators[target]
            source_centered = source_values - source_values.mean(axis=0, keepdims=True)
            target_centered = target_values - target_values.mean(axis=0, keepdims=True)
            source_scaled = np.divide(
                source_centered,
                source_values.std(axis=0, keepdims=True),
                out=np.zeros_like(source_centered),
                where=source_values.std(axis=0, keepdims=True) != 0,
            )
            target_scaled = np.divide(
                target_centered,
                target_values.std(axis=0, keepdims=True),
                out=np.zeros_like(target_centered),
                where=target_values.std(axis=0, keepdims=True) != 0,
            )
            correlation = target_scaled.T @ source_scaled / len(source)
            correlation = (correlation + correlation.T) / 2
            correlation -= correlation.mean()
        matrices[sample] = pd.DataFrame(correlation, index=categories, columns=categories)
    return matrices


def projected_category_accordance_matrices(
    adata: ad.AnnData,
    affinity_key: str,
    categories=CELL_TYPES,
) -> dict[str, pd.DataFrame]:
    """Project latent affinities into a shared ground-truth category basis."""

    categories = [str(category) for category in categories]
    embeddings = np.asarray(adata.obsm["X"])
    norms = np.linalg.norm(embeddings, ord=1, axis=1, keepdims=True)
    normalized = np.divide(
        embeddings,
        norms,
        out=np.zeros_like(embeddings, dtype=float),
        where=norms != 0,
    )

    matrices = {}
    for sample in adata.popari.sample_names:
        indices = adata.popari.sample_indices(sample)
        labels = adata.obs.iloc[indices]["cell_type"].astype(str).to_numpy()
        sample_embeddings = normalized[indices]
        category_means = np.vstack(
            [
                (
                    sample_embeddings[labels == category].mean(axis=0)
                    if np.any(labels == category)
                    else np.zeros(sample_embeddings.shape[1])
                )
                for category in categories
            ],
        )
        affinity = np.asarray(adata.uns[affinity_key][sample])
        accordance = -category_means @ affinity @ category_means.T
        accordance = (accordance + accordance.T) / 2
        accordance -= accordance.mean()
        matrices[sample] = pd.DataFrame(accordance, index=categories, columns=categories)
    return matrices


def scale_aligned_nrmse(
    reference: pd.DataFrame,
    query: pd.DataFrame,
    *,
    off_diagonal: bool = False,
) -> float:
    """Return offset- and nonnegative-scale-aligned normalized RMSE."""

    reference_values = reference.to_numpy()
    query_values = query.loc[reference.index, reference.columns].to_numpy()
    if off_diagonal:
        mask = ~np.eye(reference.shape[0], dtype=bool)
        reference_values = reference_values[mask]
        query_values = query_values[mask]
    else:
        reference_values = reference_values.ravel()
        query_values = query_values.ravel()

    reference_values = reference_values - reference_values.mean()
    query_values = query_values - query_values.mean()
    reference_norm = np.linalg.norm(reference_values)
    if reference_norm == 0:
        return np.nan
    query_squared_norm = np.square(query_values).sum()
    scale = 0.0 if query_squared_norm == 0 else max(0.0, float(reference_values @ query_values / query_squared_norm))
    return float(np.linalg.norm(scale * query_values - reference_values) / reference_norm)


def _vector_cosine(reference: np.ndarray, query: np.ndarray) -> float:
    denominator = np.linalg.norm(reference) * np.linalg.norm(query)
    return np.nan if denominator == 0 else float(reference @ query / denominator)


def _vector_scale_aligned_nrmse(reference: np.ndarray, query: np.ndarray) -> float:
    reference = np.asarray(reference, dtype=float).ravel()
    query = np.asarray(query, dtype=float).ravel()
    reference_norm = np.linalg.norm(reference)
    if reference_norm == 0:
        return np.nan
    query_squared_norm = np.square(query).sum()
    scale = 0.0 if query_squared_norm == 0 else max(0.0, float(reference @ query / query_squared_norm))
    return float(np.linalg.norm(scale * query - reference) / reference_norm)


def evaluate_factorized_affinity_recovery(
    adata: ad.AnnData,
    true_transform: np.ndarray,
    true_interactions: dict[str, np.ndarray],
    sample_times: dict[str, float],
    *,
    categories=CELL_TYPES,
    category_key: str = "cell_type",
    factor_key: str = "spatial_affinity_factors",
    affinity_key: str = "Sigma_x_inv",
    center_effective_affinities: bool = False,
) -> dict:
    """Align and evaluate shared-A/differential-B spatial factors.

    Metagene columns are matched to categories once over the unified dataset.
    Spatial-factor rows are then matched from the shared transform, and the same
    row permutation is applied to every sample-specific interaction.

    """

    categories = [str(category) for category in categories]
    samples = tuple(adata.popari.sample_names)
    if set(samples) != set(true_interactions) or set(samples) != set(sample_times):
        raise ValueError("Ground-truth interactions and times must be provided for every sample exactly once.")

    factors = adata.uns.get(factor_key)
    if not isinstance(factors, dict) or "A" not in factors or not isinstance(factors.get("B"), dict):
        raise ValueError(f"`adata.uns[{factor_key!r}]` must contain shared A and sample-specific B matrices.")

    category_to_factor = match_categories_to_factors(
        adata,
        category_key,
        embedding_key="X",
        categories=categories,
        rescale=True,
    )
    metagene_order = np.asarray([int(category_to_factor.loc[category]) for category in categories])
    learned_transform = np.asarray(factors["A"], dtype=float)[:, metagene_order]
    true_transform = np.asarray(true_transform, dtype=float)
    if learned_transform.shape != true_transform.shape:
        raise ValueError(
            f"Learned and true A matrices must have the same shape; got {learned_transform.shape} and {true_transform.shape}.",
        )

    similarities = np.asarray(
        [[_vector_cosine(true_row, learned_row) for learned_row in learned_transform] for true_row in true_transform],
    )
    similarities = np.nan_to_num(similarities, nan=-1.0)
    true_rows, learned_rows = linear_sum_assignment(-similarities)
    row_order = learned_rows[np.argsort(true_rows)]
    aligned_transform = learned_transform[row_order]

    rank = true_transform.shape[0]
    aligned_interactions = {}
    for sample in samples:
        true_interaction = np.asarray(true_interactions[sample], dtype=float)
        learned_interaction = np.asarray(factors["B"][sample], dtype=float)
        if true_interaction.shape != (rank, rank) or learned_interaction.shape != (rank, rank):
            raise ValueError(f"All true and learned B matrices must have shape {(rank, rank)}.")
        if not np.allclose(true_interaction, true_interaction.T):
            raise ValueError(f"Ground-truth B for {sample!r} must be symmetric.")
        aligned_interactions[sample] = learned_interaction[np.ix_(row_order, row_order)]

    rows = []
    true_sigmas = {}
    learned_sigmas = {}
    off_diagonal = ~np.eye(len(categories), dtype=bool)
    for sample in samples:
        true_B = np.asarray(true_interactions[sample], dtype=float)
        learned_B = aligned_interactions[sample]
        true_sigma = true_transform.T @ true_B @ true_transform
        learned_sigma = np.asarray(adata.uns[affinity_key][sample], dtype=float)[metagene_order][:, metagene_order]
        if center_effective_affinities:
            true_sigma = true_sigma - true_sigma.mean()
            learned_sigma = learned_sigma - learned_sigma.mean()
        true_sigmas[sample] = true_sigma
        learned_sigmas[sample] = learned_sigma
        rows.append(
            {
                "sample": sample,
                "time": float(sample_times[sample]),
                "b_pearson": float(pearsonr(true_B.ravel(), learned_B.ravel()).statistic),
                "b_scale_aligned_nrmse": _vector_scale_aligned_nrmse(true_B, learned_B),
                "sigma_pearson": float(pearsonr(true_sigma.ravel(), learned_sigma.ravel()).statistic),
                "sigma_off_diagonal_pearson": float(
                    pearsonr(true_sigma[off_diagonal], learned_sigma[off_diagonal]).statistic,
                ),
                "sigma_scale_aligned_nrmse": _vector_scale_aligned_nrmse(true_sigma, learned_sigma),
            },
        )
    per_sample = pd.DataFrame(rows)

    unique_times = sorted(set(sample_times.values()))
    true_means = np.stack(
        [np.mean([true_interactions[s] for s in samples if sample_times[s] == time], axis=0) for time in unique_times],
    )
    learned_means = np.stack(
        [
            np.mean([aligned_interactions[s] for s in samples if sample_times[s] == time], axis=0)
            for time in unique_times
        ],
    )
    centered_times = np.asarray(unique_times) - np.mean(unique_times)
    denominator = np.square(centered_times).sum()
    true_slope = np.tensordot(centered_times, true_means, axes=(0, 0)) / denominator
    learned_slope = np.tensordot(centered_times, learned_means, axes=(0, 0)) / denominator
    true_sigma_means = np.stack(
        [np.mean([true_sigmas[s] for s in samples if sample_times[s] == time], axis=0) for time in unique_times],
    )
    learned_sigma_means = np.stack(
        [np.mean([learned_sigmas[s] for s in samples if sample_times[s] == time], axis=0) for time in unique_times],
    )
    true_sigma_slope = np.tensordot(centered_times, true_sigma_means, axes=(0, 0)) / denominator
    learned_sigma_slope = np.tensordot(centered_times, learned_sigma_means, axes=(0, 0)) / denominator

    summary = pd.Series(
        {
            "a_mean_row_cosine": float(
                np.mean(
                    [_vector_cosine(reference, query) for reference, query in zip(true_transform, aligned_transform)],
                ),
            ),
            "a_rmse": float(np.sqrt(np.mean(np.square(aligned_transform - true_transform)))),
            "b_pearson": per_sample["b_pearson"].mean(),
            "b_scale_aligned_nrmse": per_sample["b_scale_aligned_nrmse"].mean(),
            "b_slope_cosine": _vector_cosine(true_slope.ravel(), learned_slope.ravel()),
            "b_slope_scale_aligned_nrmse": _vector_scale_aligned_nrmse(true_slope, learned_slope),
            "sigma_pearson": per_sample["sigma_pearson"].mean(),
            "sigma_off_diagonal_pearson": per_sample["sigma_off_diagonal_pearson"].mean(),
            "sigma_scale_aligned_nrmse": per_sample["sigma_scale_aligned_nrmse"].mean(),
            "sigma_slope_cosine": _vector_cosine(true_sigma_slope.ravel(), learned_sigma_slope.ravel()),
            "sigma_slope_scale_aligned_nrmse": _vector_scale_aligned_nrmse(
                true_sigma_slope,
                learned_sigma_slope,
            ),
            "sigma_slope_off_diagonal_cosine": _vector_cosine(
                true_sigma_slope[off_diagonal],
                learned_sigma_slope[off_diagonal],
            ),
            "sigma_slope_off_diagonal_scale_aligned_nrmse": _vector_scale_aligned_nrmse(
                true_sigma_slope[off_diagonal],
                learned_sigma_slope[off_diagonal],
            ),
        },
        name="value",
    )
    return {
        "aligned_A": aligned_transform,
        "aligned_B": aligned_interactions,
        "category_to_factor": category_to_factor,
        "row_order": row_order,
        "per_sample": per_sample,
        "summary": summary,
        "true_time_means": dict(zip(unique_times, true_means, strict=True)),
        "learned_time_means": dict(zip(unique_times, learned_means, strict=True)),
        "true_sigma_time_means": dict(zip(unique_times, true_sigma_means, strict=True)),
        "learned_sigma_time_means": dict(zip(unique_times, learned_sigma_means, strict=True)),
        "true_sigma_slope": true_sigma_slope,
        "learned_sigma_slope": learned_sigma_slope,
    }


def projected_matrix_recovery_metrics(
    adata: ad.AnnData,
    affinity_key: str,
    categories=CELL_TYPES,
) -> dict[str, float]:
    """Summarize absolute and diffusion-slope recovery after category
    projection."""

    truth = ground_truth_category_accordance_matrices(adata, categories=categories)
    projected = projected_category_accordance_matrices(adata, affinity_key, categories=categories)
    sample_correlations = []
    sample_off_diagonal_correlations = []
    for sample in adata.popari.sample_names:
        correlation, _pvalue, _cosine = _matrix_similarity(truth[sample], projected[sample], off_diagonal=False)
        off_diagonal_correlation, _pvalue, _cosine = _matrix_similarity(
            truth[sample],
            projected[sample],
            off_diagonal=True,
        )
        sample_correlations.append(correlation)
        sample_off_diagonal_correlations.append(off_diagonal_correlation)

    truth_slope = diffusion_matrix_slope(adata, truth)
    projected_slope = diffusion_matrix_slope(adata, projected)
    slope_correlation, _pvalue, _cosine = _matrix_similarity(
        truth_slope,
        projected_slope,
        off_diagonal=False,
    )
    off_diagonal_slope_correlation, _pvalue, _cosine = _matrix_similarity(
        truth_slope,
        projected_slope,
        off_diagonal=True,
    )
    return {
        "projected_pearson_mean": float(np.nanmean(sample_correlations)),
        "projected_pearson_off_diagonal_mean": float(np.nanmean(sample_off_diagonal_correlations)),
        "projected_slope_pearson": slope_correlation,
        "projected_slope_pearson_off_diagonal": off_diagonal_slope_correlation,
        "projected_slope_nrmse": scale_aligned_nrmse(truth_slope, projected_slope),
        "projected_slope_nrmse_off_diagonal": scale_aligned_nrmse(
            truth_slope,
            projected_slope,
            off_diagonal=True,
        ),
    }


def _matrix_similarity(
    reference: pd.DataFrame,
    query: pd.DataFrame,
    *,
    off_diagonal: bool,
) -> tuple[float, float, float]:
    reference_values = reference.to_numpy()
    query_values = query.loc[reference.index, reference.columns].to_numpy()
    if off_diagonal:
        mask = ~np.eye(reference.shape[0], dtype=bool)
        reference_values = reference_values[mask]
        query_values = query_values[mask]
    else:
        reference_values = reference_values.ravel()
        query_values = query_values.ravel()
    correlation, pvalue = pearsonr(reference_values, query_values)
    cosine_similarity = 1 - cosine(reference_values, query_values)
    return float(correlation), float(pvalue), float(cosine_similarity)


def weighted_mean(values, weights) -> float:
    """Compute a finite weighted mean, returning NaN when undefined."""

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return np.nan
    return float(np.average(values[mask], weights=weights[mask]))


def evaluate_method_outputs(
    adata: ad.AnnData,
    *,
    kind: str,
    experiment_name: str,
    categories=CELL_TYPES,
) -> pd.DataFrame:
    """Compute reviewer benchmark metrics for one method family."""

    if "diffusion_time" in adata.obs:
        return evaluate_diffusion_outputs(
            adata,
            kind=kind,
            experiment_name=experiment_name,
            categories=categories,
        )

    diff_cif_fraction = diff_cif_fraction_from_experiment(experiment_name)
    observation_noise = adata.uns.get("observation_noise", {})
    alpha_mean = float(observation_noise.get("alpha_mean", np.nan))
    ground_truth = ground_truth_edge_rate_difference(adata, categories=categories)
    category_to_factor = match_categories_to_factors(
        adata,
        "cell_type",
        embedding_key="X",
        categories=categories,
        rescale=True,
    )

    rows = []
    for method_name, affinity_key in method_specs(kind):
        method_difference = weighted_interaction_difference(adata, affinity_key, categories=categories)
        correlation, pvalue = pearsonr(ground_truth.to_numpy().ravel(), method_difference.to_numpy().ravel())
        edge_tables = []
        for sample in adata.popari.sample_names:
            table = compute_pair_edge_classification_scores(
                adata,
                category_to_factor,
                sample=sample,
                category_key="cell_type",
                embedding_key="X",
                affinity_key=affinity_key,
                neighbor_key="adjacency_matrix",
                rescale=True,
            )
            table["dataset"] = sample
            edge_tables.append(table)
        edge_results = pd.concat(edge_tables, ignore_index=True)
        rows.append(
            {
                "experiment": experiment_name,
                "diff_cif_fraction": diff_cif_fraction,
                "alpha_mean": alpha_mean,
                "method": method_name,
                "affinity_key": affinity_key,
                "pearson_interaction": correlation,
                "pearson_interaction_pvalue": pvalue,
                "weighted_auroc": weighted_mean(edge_results["auroc"], edge_results["auroc_weight"]),
                "weighted_auprc": weighted_mean(edge_results["auprc"], edge_results["auprc_weight"]),
                "num_edges": int(edge_results["num_edges"].sum()),
                "num_positive_edges": int(edge_results["num_positive_edges"].sum()),
            },
        )
    return pd.DataFrame(rows)


def evaluate_diffusion_outputs(
    adata: ad.AnnData,
    *,
    kind: str,
    experiment_name: str,
    categories=CELL_TYPES,
) -> pd.DataFrame:
    """Evaluate recovery of the spatial diffusion dose-response slope."""

    ground_truth_slope = diffusion_matrix_slope(
        adata,
        sample_edge_rate_matrices(adata, categories=categories),
    )
    category_to_factor = match_categories_to_factors(
        adata,
        "cell_type",
        embedding_key="X",
        categories=categories,
        rescale=True,
    )
    simulation = adata.uns.get("simulation", {})
    cohort = int(adata.uns.get("benchmark", {}).get("cohort", 0))

    rows = []
    for method_name, affinity_key in method_specs(kind):
        method_slope = diffusion_matrix_slope(
            adata,
            weighted_interaction_matrices(adata, affinity_key, categories=categories),
        )
        pearson_all, pvalue_all, cosine_all = _matrix_similarity(
            ground_truth_slope,
            method_slope,
            off_diagonal=False,
        )
        pearson_off_diagonal, pvalue_off_diagonal, cosine_off_diagonal = _matrix_similarity(
            ground_truth_slope,
            method_slope,
            off_diagonal=True,
        )

        edge_tables = []
        for sample in adata.popari.sample_names:
            table = compute_pair_edge_classification_scores(
                adata,
                category_to_factor,
                sample=sample,
                category_key="cell_type",
                embedding_key="X",
                affinity_key=affinity_key,
                neighbor_key="adjacency_matrix",
                rescale=True,
            )
            table["dataset"] = sample
            edge_tables.append(table)
        edge_results = pd.concat(edge_tables, ignore_index=True)

        rows.append(
            {
                "experiment": experiment_name,
                "cohort": cohort,
                "cif_sigma": float(simulation.get("cif_sigma", np.nan)),
                "diff_cif_fraction": float(simulation.get("diff_cif_fraction", np.nan)),
                "method": method_name,
                "affinity_key": affinity_key,
                "pearson_slope": pearson_all,
                "pearson_slope_pvalue": pvalue_all,
                "cosine_slope": cosine_all,
                "pearson_slope_off_diagonal": pearson_off_diagonal,
                "pearson_slope_off_diagonal_pvalue": pvalue_off_diagonal,
                "cosine_slope_off_diagonal": cosine_off_diagonal,
                "weighted_auroc": weighted_mean(edge_results["auroc"], edge_results["auroc_weight"]),
                "weighted_auprc": weighted_mean(edge_results["auprc"], edge_results["auprc_weight"]),
                "num_edges": int(edge_results["num_edges"].sum()),
                "num_positive_edges": int(edge_results["num_positive_edges"].sum()),
                **projected_matrix_recovery_metrics(adata, affinity_key, categories=categories),
            },
        )
    return pd.DataFrame(rows)


def load_method_result(path: Path) -> ad.AnnData:
    """Load one unified method result."""

    return load_anndata(path)


def save_method_result(path: Path, adata: ad.AnnData) -> None:
    """Save one unified method result."""

    path.parent.mkdir(parents=True, exist_ok=True)
    save_anndata(path, adata, ignore_raw_data=False)


def add_posthoc_colocalizations(adata: ad.AnnData, *, kind: str) -> None:
    """Add ordinary co-localizations and their affinity-sign equivalents."""

    if kind == "popari":
        empirical_key = "empirical_correlation"
    elif kind == "stamp":
        empirical_key = "stamp_empirical_correlation"
    else:
        raise ValueError("kind must be either 'popari' or 'stamp'.")

    compute_posthoc_colocalization(
        adata,
        feature="X",
        outputs={"empirical": empirical_key, **POSTHOC_COLOCALIZATION_KEYS},
    )
    for method, source_key in POSTHOC_COLOCALIZATION_KEYS.items():
        target_key = NEGATIVE_POSTHOC_COLOCALIZATION_KEYS[method]
        adata.uns[target_key] = {sample: -np.asarray(matrix) for sample, matrix in adata.uns[source_key].items()}


def write_metrics(path: Path, metrics: pd.DataFrame) -> None:
    """Write method metrics to CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(path, index=False)


def benchmark_experiment_names() -> tuple[str, ...]:
    """Return all packaged benchmark experiment names in sweep order."""

    return tuple(scmultisim_diff_cif_experiment_name(fraction) for fraction in DIFF_CIF_FRACTIONS)


def load_benchmark_metrics(
    root: Path,
    experiment_names: Iterable[str] | None = None,
    variants: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load all available Popari/STAMP metrics CSVs for the benchmark."""

    if experiment_names is None:
        experiment_names = benchmark_experiment_names()
    tables = []
    for experiment_name in experiment_names:
        experiment_path = Path(root) / experiment_name
        case_paths = [experiment_path]
        if variants is not None:
            case_paths = [experiment_path / variant for variant in variants]
        for case_path in case_paths:
            for method_dir in ["popari", "stamp"]:
                path = case_path / method_dir / "metrics.csv"
                if path.exists():
                    tables.append(pd.read_csv(path))
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


def load_benchmark_datasets(
    root: Path,
    experiment_name: str,
    variant: str | None = None,
) -> dict[str, ad.AnnData]:
    """Load unified Popari and STAMP results for one benchmark experiment."""

    root = Path(root) / experiment_name
    if variant is not None:
        root /= variant
    return {
        "popari": load_method_result(root / "popari" / "result.h5ad"),
        "stamp": load_method_result(root / "stamp" / "result.h5ad"),
    }


__all__ = [
    "CELL_TYPES",
    "ALPHA_MEANS",
    "DIFF_CIF_FRACTIONS",
    "PERTURBED_REPLICATE",
    "NEGATIVE_POSTHOC_COLOCALIZATION_KEYS",
    "POSTHOC_COLOCALIZATION_KEYS",
    "REFERENCE_REPLICATE",
    benchmark_experiment_names.__name__,
    benchmark_replicate_names.__name__,
    benchmark_root.__name__,
    benchmark_variant.__name__,
    diff_cif_fraction_from_experiment.__name__,
    alpha_mean_variant.__name__,
    add_posthoc_colocalizations.__name__,
    build_method_input.__name__,
    build_method_input_from_case.__name__,
    evaluate_method_outputs.__name__,
    evaluate_diffusion_outputs.__name__,
    evaluate_factorized_affinity_recovery.__name__,
    factorize_posthoc_affinities.__name__,
    experiment_dir.__name__,
    ground_truth_edge_rate_difference.__name__,
    ground_truth_category_accordance_matrices.__name__,
    diffusion_matrix_slope.__name__,
    generate_raw_scmultisim_outputs.__name__,
    interaction_matrices_for_key.__name__,
    load_method_result.__name__,
    load_raw_scmultisim_case.__name__,
    load_raw_scmultisim_outputs.__name__,
    load_benchmark_datasets.__name__,
    load_benchmark_metrics.__name__,
    method_specs.__name__,
    prepare_popari_dataset.__name__,
    prepare_stamp_dataset.__name__,
    projected_category_accordance_matrices.__name__,
    projected_matrix_recovery_metrics.__name__,
    raw_replicate_paths.__name__,
    save_method_result.__name__,
    scmultisim_diff_cif_experiment_name.__name__,
    scale_aligned_nrmse.__name__,
    weighted_interaction_difference.__name__,
    write_metrics.__name__,
]
