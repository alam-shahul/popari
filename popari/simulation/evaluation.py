"""Reusable caching and result-alignment tools for simulation evaluations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, rankdata, spearmanr

from popari.analysis import (
    compute_category_edge_rates,
    compute_empirical_correlations,
    compute_posthoc_colocalization,
    compute_spatial_edge_energy_scores,
    match_categories_to_factors,
)
from popari.simulation.metrics import (
    _match_spatial_wasserstein,
    all_pairs_spatial_wasserstein,
    compute_affinity_correlation,
)

SIMULATION_SCORE_COLUMNS = [
    "method",
    "run_id",
    "result_id",
    "random_state",
    "metric",
    "estimator",
    "dataset_index",
    "dataset_name",
    "score",
]

RUN_SCORE_COLUMNS = [
    "method",
    "run_id",
    "result_id",
    "random_state",
    "metric",
    "estimator",
    "score",
]


class SimulationMetricCache:
    """Maintain an atomic long-form CSV cache of simulation metrics."""

    def __init__(self, path: str | Path, *, reset: bool = False):
        self.path = Path(path)
        if self.path.suffix != ".csv":
            raise ValueError("Simulation metric cache paths must end in '.csv'.")
        self.scores = self._empty_scores() if reset or not self.path.exists() else self._load()
        if reset and self.path.exists():
            self.save()

    @staticmethod
    def _empty_scores() -> pd.DataFrame:
        return pd.DataFrame(columns=SIMULATION_SCORE_COLUMNS)

    def _load(self) -> pd.DataFrame:
        scores = pd.read_csv(
            self.path,
            dtype={
                "method": str,
                "run_id": str,
                "result_id": str,
                "metric": str,
                "estimator": str,
                "dataset_name": str,
            },
            keep_default_na=False,
        )
        self._validate_columns(scores)
        scores["estimator"] = scores["estimator"].fillna("")
        scores["score"] = pd.to_numeric(scores["score"], errors="raise")
        return scores

    @staticmethod
    def _validate_columns(scores: pd.DataFrame) -> None:
        missing_columns = set(SIMULATION_SCORE_COLUMNS) - set(scores.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Simulation metric cache is missing required columns: {missing}.")

    def is_complete(
        self,
        method: str,
        run_id: str,
        requirements: Iterable[Mapping[str, object]],
    ) -> bool:
        """Return whether one execution contains every required score row."""

        run_scores = self.scores[(self.scores["method"] == method) & (self.scores["run_id"] == str(run_id))]
        if run_scores.empty:
            return False
        for requirement in requirements:
            unknown = set(requirement) - set(run_scores.columns)
            if unknown:
                names = ", ".join(sorted(unknown))
                raise ValueError(f"Score requirement refers to unknown columns: {names}.")
            matches = np.ones(len(run_scores), dtype=bool)
            for column, value in requirement.items():
                matches &= run_scores[column].to_numpy() == value
            if not matches.any() or not np.isfinite(run_scores.loc[matches, "score"]).all():
                return False
        return True

    def reconcile(self, expected_runs: Iterable[tuple[str, str]]) -> None:
        """Drop and persist executions absent from the current run manifest."""

        expected_runs = {(method, str(run_id)) for method, run_id in expected_runs}
        retained = [
            (method, str(run_id)) in expected_runs
            for method, run_id in self.scores[["method", "run_id"]].itertuples(index=False, name=None)
        ]
        if not all(retained):
            self.scores = self.scores.loc[retained].reset_index(drop=True)
            self.save()

    def store(self, scores: pd.DataFrame) -> None:
        """Replace complete executions with new score rows and save
        atomically."""

        if scores.empty:
            raise ValueError("Cannot cache an empty simulation score table.")
        scores = scores.copy()
        self._validate_columns(scores)
        scores["run_id"] = scores["run_id"].astype(str)
        scores["estimator"] = scores["estimator"].fillna("")
        scores["score"] = pd.to_numeric(scores["score"], errors="raise")
        execution_keys = set(scores[["method", "run_id"]].itertuples(index=False, name=None))
        retained = [
            (method, str(run_id)) not in execution_keys
            for method, run_id in self.scores[["method", "run_id"]].itertuples(index=False, name=None)
        ]
        existing = self.scores.loc[retained]
        all_columns = list(dict.fromkeys([*SIMULATION_SCORE_COLUMNS, *existing.columns, *scores.columns]))
        scores = scores.reindex(columns=all_columns)
        self.scores = (
            scores.reset_index(drop=True)
            if existing.empty
            else pd.concat([existing.reindex(columns=all_columns), scores], ignore_index=True)
        )
        self.save()

    def save(self) -> None:
        """Write the current score table atomically."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(".csv.tmp")
        self.scores.to_csv(temporary_path, index=False)
        temporary_path.replace(self.path)


def aggregate_simulation_scores(
    scores: pd.DataFrame,
    *,
    run_metadata: pd.DataFrame | None = None,
    metadata_columns: Iterable[str] = (),
) -> pd.DataFrame:
    """Average sample-level scores within each trained simulation run."""

    SimulationMetricCache._validate_columns(scores)
    scores = scores.copy()
    scores["score"] = pd.to_numeric(scores["score"], errors="raise")
    metadata_columns = tuple(metadata_columns)
    overlapping_columns = set(metadata_columns) & set(RUN_SCORE_COLUMNS)
    if overlapping_columns:
        names = ", ".join(sorted(overlapping_columns))
        raise ValueError(f"Metadata columns overlap score coordinates: {names}.")

    score_coordinates = [*SIMULATION_SCORE_COLUMNS[:-1]]
    if scores.duplicated(score_coordinates).any():
        raise ValueError("Simulation scores contain duplicate sample-level coordinates.")

    if run_metadata is not None:
        required_metadata = {"method", "run_id", *metadata_columns}
        missing_metadata = required_metadata - set(run_metadata.columns)
        if missing_metadata:
            names = ", ".join(sorted(missing_metadata))
            raise ValueError(f"Run metadata is missing required columns: {names}.")
        metadata = run_metadata.copy()
        metadata["run_id"] = metadata["run_id"].astype(str)
        if metadata.duplicated(["method", "run_id"]).any():
            raise ValueError("Run metadata must contain exactly one row per method and run ID.")

        identity_columns = [column for column in ("result_id", "random_state") if column in metadata.columns]
        metadata = metadata[["method", "run_id", *identity_columns, *metadata_columns]]
        scores["run_id"] = scores["run_id"].astype(str)
        scores = scores.merge(
            metadata,
            on=["method", "run_id"],
            how="left",
            validate="many_to_one",
            indicator=True,
            suffixes=("", "_metadata"),
        )
        if (scores["_merge"] != "both").any():
            raise ValueError("Run metadata does not cover every simulation score run.")
        scores = scores.drop(columns="_merge")
        for column in identity_columns:
            metadata_column = f"{column}_metadata"
            if not scores[column].equals(scores[metadata_column]):
                raise ValueError(f"Run metadata contains conflicting {column!r} values.")
            scores = scores.drop(columns=metadata_column)
    elif metadata_columns:
        raise ValueError("run_metadata is required when metadata_columns are requested.")

    group_columns = [*RUN_SCORE_COLUMNS[:-1], *metadata_columns]
    return scores.groupby(group_columns, dropna=False, as_index=False)["score"].mean().loc[:, [*group_columns, "score"]]


def select_best_simulation_runs(
    run_scores: pd.DataFrame,
    *,
    minimize_metrics: Iterable[str] = (),
) -> pd.DataFrame:
    """Select the best model seed for each simulation score coordinate."""

    missing_columns = set(RUN_SCORE_COLUMNS) - set(run_scores.columns)
    if missing_columns:
        names = ", ".join(sorted(missing_columns))
        raise ValueError(f"Aggregated simulation scores are missing required columns: {names}.")
    run_scores = run_scores.copy()
    metadata_columns = [column for column in run_scores if column not in RUN_SCORE_COLUMNS]
    selection_columns = ["method", "result_id", "metric", "estimator", *metadata_columns]
    seed_coordinates = [*selection_columns, "random_state"]
    if run_scores.duplicated(seed_coordinates).any():
        raise ValueError("Aggregated scores contain multiple runs for one model-seed coordinate.")

    minimize_metrics = set(minimize_metrics)
    selected = []
    for metric, metric_scores in run_scores.groupby("metric", sort=False):
        grouped = metric_scores.groupby(selection_columns, dropna=False)["score"]
        indices = grouped.idxmin() if metric in minimize_metrics else grouped.idxmax()
        selected.append(run_scores.loc[indices])
    if not selected:
        return run_scores.reset_index(drop=True)
    return pd.concat(selected, ignore_index=True)


def align_simulation_result(
    result: ad.AnnData,
    source: ad.AnnData,
    *,
    adjacency_key: str = "adjacency_matrix",
    spatial_key: str = "spatial",
) -> ad.AnnData:
    """Align a method result to its source and restore simulation
    annotations."""

    if set(result.var_names) != set(source.var_names):
        raise ValueError("Simulation result and source dataset contain different genes.")
    source_gene_positions = source.var_names.get_indexer(result.var_names)

    if spatial_key not in result.obsm or spatial_key not in source.obsm:
        raise KeyError(f"Simulation result and source must contain obsm[{spatial_key!r}].")

    source_positions = None
    if set(result.obs_names) == set(source.obs_names):
        name_positions = source.obs_names.get_indexer(result.obs_names)
        if np.allclose(result.obsm[spatial_key], np.asarray(source.obsm[spatial_key])[name_positions]):
            source_positions = name_positions

    if source_positions is None:
        sample_key = result.popari.sample_key
        if sample_key not in result.obs or sample_key not in source.obs:
            raise KeyError(f"Simulation result and source must contain obs[{sample_key!r}].")
        result_samples = result.obs[sample_key].astype(str).to_numpy()
        source_samples = source.obs[sample_key].astype(str).to_numpy()
        if set(result_samples) != set(source_samples):
            raise ValueError("Simulation result and source dataset contain different observations.")
        source_positions = np.empty(result.n_obs, dtype=int)
        for sample in dict.fromkeys(result_samples):
            result_indices = np.flatnonzero(result_samples == sample)
            source_indices = np.flatnonzero(source_samples == sample)
            if len(result_indices) != len(source_indices):
                raise ValueError("Simulation result and source dataset contain different observations.")
            distances, matches = cKDTree(np.asarray(source.obsm[spatial_key])[source_indices]).query(
                np.asarray(result.obsm[spatial_key])[result_indices],
            )
            if len(np.unique(matches)) != len(matches) or not np.allclose(distances, 0):
                raise ValueError("Simulation result and source spatial coordinates do not align.")
            source_positions[result_indices] = source_indices[matches]

    aligned_source = source[source_positions].copy()
    if not np.allclose(result.obsm[spatial_key], aligned_source.obsm[spatial_key]):
        raise ValueError("Simulation result and source spatial coordinates do not align.")

    if adjacency_key not in result.obsp:
        if adjacency_key not in aligned_source.obsp:
            raise KeyError(f"Source dataset is missing spatial graph obsp[{adjacency_key!r}].")
        result.obsp[adjacency_key] = aligned_source.obsp[adjacency_key].copy()
    if "ground_truth_X" not in result.obsm:
        result.obsm["ground_truth_X"] = np.asarray(aligned_source.obsm["ground_truth_X"]).copy()
    if "ground_truth_M" not in result.uns and "ground_truth_M" in source.uns:
        result.uns["ground_truth_M"] = np.asarray(source.uns["ground_truth_M"])[source_gene_positions].copy()
    if "scmultisim" not in result.uns and "scmultisim" in source.uns:
        result.uns["scmultisim"] = deepcopy(source.uns["scmultisim"])
    return result


LEARNED_AFFINITY_METHODS = frozenset({"Popari", "SpiceMix-J", "SpiceMix-D"})
POSTHOC_AFFINITY_METHODS = frozenset({"NMF", "STAMP", "INSPIRE", "NSF"})
POSTHOC_ASSOCIATION_KEYS = {
    "pearson": "pearson_correlation",
    "cosine": "cosine_similarity",
    "hotspot": "hotspot_local_correlation",
}


def _row_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Factor proportions must be finite and nonnegative.")
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Every factor-proportion row must have a positive sum.")
    return values / totals


def _column_pearson(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    correlations = np.empty((left.shape[1], right.shape[1]))
    for truth_index in range(left.shape[1]):
        for learned_index in range(right.shape[1]):
            truth = left[:, truth_index]
            learned = right[:, learned_index]
            if _is_near_constant(truth) or _is_near_constant(learned):
                correlations[truth_index, learned_index] = 0.0
            else:
                correlations[truth_index, learned_index] = pearsonr(truth, learned).statistic
    return correlations


def _is_near_constant(values: np.ndarray) -> bool:
    """Match SciPy's near-constant criterion before scoring recovery."""

    centered_norm = np.linalg.norm(values - values.mean())
    threshold = np.finfo(values.dtype).eps ** 0.75 * abs(values.mean())
    return centered_norm == 0 or centered_norm < threshold


def _metagene_matching(dataset: ad.AnnData) -> tuple[np.ndarray, np.ndarray]:
    correlations = _column_pearson(dataset.uns["ground_truth_M"], dataset.uns["M"])
    truth_indices, learned_indices = linear_sum_assignment(-np.nan_to_num(correlations, nan=-1.0))
    if not np.array_equal(truth_indices, np.arange(correlations.shape[0])):
        raise ValueError("Learned result does not provide one match for every ground-truth factor.")
    return learned_indices, correlations[truth_indices, learned_indices]


def simulation_affinity_estimators(method: str, dataset: ad.AnnData) -> dict[str, str]:
    """Prepare affinity matrices evaluated for one simulation method."""

    if method in LEARNED_AFFINITY_METHODS:
        return {"learned": "Sigma_x_inv"}
    if method not in POSTHOC_AFFINITY_METHODS:
        raise ValueError(f"Unknown simulation benchmark method: {method!r}.")

    compute_posthoc_colocalization(dataset)
    estimators = {"empirical": "empirical_correlation"}
    for estimator, association_key in POSTHOC_ASSOCIATION_KEYS.items():
        energy_key = f"{association_key}_energy"
        dataset.uns[energy_key] = {
            sample: -np.asarray(matrix) for sample, matrix in dataset.uns[association_key].items()
        }
        estimators[estimator] = energy_key
    return estimators


def required_simulation_scores(method: str) -> tuple[dict[str, object], ...]:
    """Return cache-completeness requirements for one method."""

    requirements = [
        {"metric": "factor_proportion_pearson_mean", "estimator": ""},
        {"metric": "embedding_spatial_wasserstein_mean_matched", "estimator": ""},
        {"metric": "embedding_spatial_wasserstein_worst_matched", "estimator": ""},
    ]
    if method in LEARNED_AFFINITY_METHODS:
        estimators = ("learned",)
    elif method in POSTHOC_AFFINITY_METHODS:
        estimators = ("empirical", *POSTHOC_ASSOCIATION_KEYS)
    else:
        raise ValueError(f"Unknown simulation benchmark method: {method!r}.")
    requirements.extend(
        {"metric": "affinity_correlation_swd_matched", "estimator": estimator} for estimator in estimators
    )
    return tuple(requirements)


def required_spatial_simulation_scores(method: str) -> tuple[dict[str, object], ...]:
    """Return cache requirements for simulations with spatial-field truth."""

    requirements = [
        {"metric": "embedding_spatial_wasserstein_mean_matched", "estimator": ""},
        {"metric": "embedding_spatial_wasserstein_worst_matched", "estimator": ""},
    ]
    if method in LEARNED_AFFINITY_METHODS:
        estimators = ("learned",)
    elif method in POSTHOC_AFFINITY_METHODS:
        estimators = ("empirical", *POSTHOC_ASSOCIATION_KEYS)
    else:
        raise ValueError(f"Unknown simulation benchmark method: {method!r}.")
    requirements.extend(
        {"metric": "affinity_correlation_swd_matched", "estimator": estimator} for estimator in estimators
    )
    return tuple(requirements)


def required_spatial_mixing_contrast_scores(method: str) -> tuple[dict[str, object], ...]:
    """Return cache requirements for the two-sample spatial-mixing contrast."""

    if method in LEARNED_AFFINITY_METHODS:
        estimators = ("learned",)
    elif method in POSTHOC_AFFINITY_METHODS:
        estimators = ("empirical", *POSTHOC_ASSOCIATION_KEYS)
    else:
        raise ValueError(f"Unknown simulation benchmark method: {method!r}.")
    return tuple(
        {"metric": metric, "estimator": estimator}
        for estimator in estimators
        for metric in (
            "spatial_mixing_contrast_spearman",
            "spatial_mixing_target_rank_margin",
            "spatial_mixing_target_sign_accuracy",
        )
    )


def required_edge_energy_scores(method: str) -> tuple[dict[str, object], ...]:
    """Return cache requirements for spatial edge-energy evaluation."""

    if method in LEARNED_AFFINITY_METHODS:
        estimators = ("learned",)
    elif method in POSTHOC_AFFINITY_METHODS:
        estimators = ("empirical", *POSTHOC_ASSOCIATION_KEYS)
    else:
        raise ValueError(f"Unknown simulation benchmark method: {method!r}.")
    requirements = [
        {"metric": metric, "estimator": ""}
        for metric in (
            "edge_embedding_similarity_auroc",
            "edge_distance_auroc",
            "edge_positive_distance_mean",
            "edge_negative_distance_mean",
            "edge_num_positive_pairs",
            "edge_num_negative_pairs",
        )
    ]
    requirements.extend(
        {"metric": metric, "estimator": estimator}
        for estimator in estimators
        for metric in ("edge_energy_auroc", "edge_energy_auprc")
    )
    return tuple(requirements)


def evaluate_edge_energy_result(
    dataset: ad.AnnData,
    *,
    method: str,
    run_id: str,
    result_id: str,
    random_state: int,
    affinity_estimators: Mapping[str, str] | None = None,
    negative_pool_multiplier: int = 5,
    edge_sampling_random_state: int = 0,
) -> pd.DataFrame:
    """Evaluate affinity energies on edges and nearest source-matched
    nonedges."""

    if affinity_estimators is None:
        affinity_estimators = simulation_affinity_estimators(method, dataset)

    records = []
    for dataset_index, sample in enumerate(dataset.popari.sample_names):
        affinities = {
            estimator: np.asarray(dataset.uns[affinity_key][sample])
            for estimator, affinity_key in affinity_estimators.items()
        }
        scores = compute_spatial_edge_energy_scores(
            dataset,
            affinities,
            sample=sample,
            negative_pool_multiplier=negative_pool_multiplier,
            random_state=edge_sampling_random_state,
        )
        metadata = {
            "method": method,
            "run_id": str(run_id),
            "result_id": str(result_id),
            "random_state": int(random_state),
            "dataset_index": dataset_index,
            "dataset_name": sample,
        }
        for row in scores.itertuples(index=False):
            records.extend(
                {
                    **metadata,
                    "metric": metric,
                    "estimator": row.estimator,
                    "score": float(score),
                }
                for metric, score in (
                    ("edge_energy_auroc", row.auroc),
                    ("edge_energy_auprc", row.auprc),
                )
            )

        diagnostic_row = scores.iloc[0]
        records.extend(
            {
                **metadata,
                "metric": metric,
                "estimator": "",
                "score": float(score),
            }
            for metric, score in (
                ("edge_embedding_similarity_auroc", diagnostic_row["embedding_similarity_auroc"]),
                ("edge_distance_auroc", diagnostic_row["distance_auroc"]),
                ("edge_positive_distance_mean", diagnostic_row["positive_distance_mean"]),
                ("edge_negative_distance_mean", diagnostic_row["negative_distance_mean"]),
                ("edge_num_positive_pairs", diagnostic_row["num_positive_edges"]),
                ("edge_num_negative_pairs", diagnostic_row["num_negative_edges"]),
            )
        )
    return pd.DataFrame.from_records(records)


def evaluate_spatial_simulation_result(
    dataset: ad.AnnData,
    *,
    method: str,
    run_id: str,
    result_id: str,
    random_state: int,
    affinity_estimators: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Evaluate spatial-field and affinity recovery without metagene truth."""

    if "ground_truth_X" not in dataset.obsm:
        raise KeyError("Spatial simulation result is missing obsm['ground_truth_X'].")
    if affinity_estimators is None:
        affinity_estimators = simulation_affinity_estimators(method, dataset)
    dataset.obsm["_ground_truth_proportions"] = _row_normalize(dataset.obsm["ground_truth_X"])
    compute_empirical_correlations(
        dataset,
        scaling=10,
        feature="_ground_truth_proportions",
        output="ground_truth_correlation",
    )

    records = []
    for dataset_index, sample in enumerate(dataset.popari.sample_names):
        sample_dataset = dataset[dataset.popari.sample_indices(sample)].copy()
        sample_dataset.popari.name = sample
        truth = np.asarray(sample_dataset.obsm["ground_truth_X"])
        if np.any(truth.sum(axis=0) == 0):
            raise ValueError(f"Sample {sample!r} does not contain every ground-truth spatial field.")
        spatial_wasserstein = all_pairs_spatial_wasserstein(sample_dataset)
        spatial_matched_indices, matched_spatial_wasserstein = _match_spatial_wasserstein(
            spatial_wasserstein,
        )
        metadata = {
            "method": method,
            "run_id": str(run_id),
            "result_id": str(result_id),
            "random_state": int(random_state),
            "dataset_index": dataset_index,
            "dataset_name": sample,
        }
        records.extend(
            {**metadata, "metric": metric, "estimator": "", "score": float(score)}
            for metric, score in (
                ("embedding_spatial_wasserstein_mean_matched", np.mean(matched_spatial_wasserstein)),
                ("embedding_spatial_wasserstein_worst_matched", np.max(matched_spatial_wasserstein)),
            )
        )
        for estimator, affinity_key in affinity_estimators.items():
            affinity = compute_affinity_correlation(
                sample_dataset,
                spatial_matched_indices,
                spatial_affinity_key=affinity_key,
            )
            records.append(
                {
                    **metadata,
                    "metric": "affinity_correlation_swd_matched",
                    "estimator": estimator,
                    "score": float(affinity["correlation"]),
                },
            )
    return pd.DataFrame.from_records(records)


def evaluate_spatial_mixing_contrast_result(
    dataset: ad.AnnData,
    *,
    method: str,
    run_id: str,
    result_id: str,
    random_state: int,
    affinity_estimators: Mapping[str, str] | None = None,
    reference_sample: str = "spatial_mix_45",
    perturbed_sample: str = "spatial_mix_89",
) -> pd.DataFrame:
    """Evaluate recovery of the realized 4-5 versus 8-9 mixing contrast."""

    categories = tuple(map(str, dataset.uns.get("scmultisim", {}).get("cell_types", ())))
    if not categories:
        raise KeyError("Spatial-mixing data must define uns['scmultisim']['cell_types'].")
    required_categories = {"4", "5", "8", "9"}
    if not required_categories.issubset(categories):
        missing = sorted(required_categories.difference(categories))
        raise ValueError(f"Spatial-mixing data are missing required cell types: {missing}.")
    samples = set(dataset.popari.sample_names)
    missing_samples = {reference_sample, perturbed_sample}.difference(samples)
    if missing_samples:
        raise ValueError(f"Spatial-mixing data are missing samples: {sorted(missing_samples)}.")
    if affinity_estimators is None:
        affinity_estimators = simulation_affinity_estimators(method, dataset)

    category_to_factor = match_categories_to_factors(
        dataset,
        "cell_type",
        categories=categories,
        rescale=True,
    )
    factor_indices = category_to_factor.loc[list(categories)].to_numpy(dtype=int)
    reference_rates = compute_category_edge_rates(
        dataset,
        categories=categories,
        sample=reference_sample,
    ).to_numpy()
    perturbed_rates = compute_category_edge_rates(
        dataset,
        categories=categories,
        sample=perturbed_sample,
    ).to_numpy()
    truth_contrast = reference_rates - perturbed_rates
    off_diagonal = ~np.eye(len(categories), dtype=bool)
    truth_values = truth_contrast[off_diagonal]
    category_index = {category: index for index, category in enumerate(categories)}
    positive_pairs = (("4", "5"), ("5", "4"))
    negative_pairs = (("8", "9"), ("9", "8"))

    metadata = {
        "method": method,
        "run_id": str(run_id),
        "result_id": str(result_id),
        "random_state": int(random_state),
        "dataset_index": -1,
        "dataset_name": f"{reference_sample}-{perturbed_sample}",
    }
    records = []
    for estimator, affinity_key in affinity_estimators.items():
        matrices = dataset.uns[affinity_key]
        reference_energy = np.asarray(matrices[reference_sample])[factor_indices][:, factor_indices]
        perturbed_energy = np.asarray(matrices[perturbed_sample])[factor_indices][:, factor_indices]
        predicted_contrast = -reference_energy + perturbed_energy
        predicted_values = predicted_contrast[off_diagonal]
        if _is_near_constant(truth_values) or _is_near_constant(predicted_values):
            contrast_spearman = 0.0
        else:
            contrast_spearman = float(spearmanr(truth_values, predicted_values).statistic)

        ranks = rankdata(predicted_values, method="average") / len(predicted_values)
        rank_matrix = np.full(predicted_contrast.shape, np.nan)
        rank_matrix[off_diagonal] = ranks
        positive_values = np.array(
            [predicted_contrast[category_index[left], category_index[right]] for left, right in positive_pairs],
        )
        negative_values = np.array(
            [predicted_contrast[category_index[left], category_index[right]] for left, right in negative_pairs],
        )
        positive_ranks = np.array(
            [rank_matrix[category_index[left], category_index[right]] for left, right in positive_pairs],
        )
        negative_ranks = np.array(
            [rank_matrix[category_index[left], category_index[right]] for left, right in negative_pairs],
        )
        scores = {
            "spatial_mixing_contrast_spearman": contrast_spearman,
            "spatial_mixing_target_rank_margin": float(positive_ranks.mean() - negative_ranks.mean()),
            "spatial_mixing_target_sign_accuracy": float(
                np.concatenate([positive_values > 0, negative_values < 0]).mean(),
            ),
        }
        records.extend(
            {**metadata, "metric": metric, "estimator": estimator, "score": score} for metric, score in scores.items()
        )
    return pd.DataFrame.from_records(records)


def evaluate_simulation_result(
    dataset: ad.AnnData,
    *,
    method: str,
    run_id: str,
    result_id: str,
    random_state: int,
    affinity_estimators: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Evaluate one trained simulation result and return long-form scalar
    scores."""

    if affinity_estimators is None:
        affinity_estimators = simulation_affinity_estimators(method, dataset)
    metagene_matched_indices, metagene_correlations = _metagene_matching(dataset)
    dataset.obsm["_ground_truth_proportions"] = _row_normalize(dataset.obsm["ground_truth_X"])
    compute_empirical_correlations(
        dataset,
        scaling=10,
        feature="_ground_truth_proportions",
        output="ground_truth_correlation",
    )

    records = []
    for dataset_index, sample in enumerate(dataset.popari.sample_names):
        sample_dataset = dataset[dataset.popari.sample_indices(sample)].copy()
        sample_dataset.popari.name = sample
        truth = _row_normalize(sample_dataset.obsm["ground_truth_X"])
        learned = _row_normalize(sample_dataset.obsm["X"])
        embedding_correlations = _column_pearson(truth, learned)
        matched_embedding_correlations = embedding_correlations[
            np.arange(len(metagene_matched_indices)),
            metagene_matched_indices,
        ]
        spatial_wasserstein = all_pairs_spatial_wasserstein(sample_dataset)
        spatial_matched_indices, matched_spatial_wasserstein = _match_spatial_wasserstein(
            spatial_wasserstein,
        )
        metrics = {
            "factor_proportion_pearson_mean": np.nanmean(matched_embedding_correlations),
            "factor_proportion_pearson_min": np.nanmin(matched_embedding_correlations),
            "factor_proportion_pearson_minmax": np.nanmin(np.nanmax(embedding_correlations, axis=1)),
            "metagene_pearson_mean": np.nanmean(metagene_correlations),
            "metagene_pearson_min": np.nanmin(metagene_correlations),
            "embedding_spatial_wasserstein_mean_matched": np.nanmean(matched_spatial_wasserstein),
            "embedding_spatial_wasserstein_worst_matched": np.nanmax(matched_spatial_wasserstein),
        }
        metadata = {
            "method": method,
            "run_id": str(run_id),
            "result_id": str(result_id),
            "random_state": int(random_state),
            "dataset_index": dataset_index,
            "dataset_name": sample,
        }
        records.extend(
            {**metadata, "metric": metric, "estimator": "", "score": float(score)} for metric, score in metrics.items()
        )
        for estimator, affinity_key in affinity_estimators.items():
            affinity = compute_affinity_correlation(
                sample_dataset,
                spatial_matched_indices,
                spatial_affinity_key=affinity_key,
            )
            records.append(
                {
                    **metadata,
                    "metric": "affinity_correlation_swd_matched",
                    "estimator": estimator,
                    "score": float(affinity["correlation"]),
                },
            )
    return pd.DataFrame.from_records(records)


__all__ = [
    SimulationMetricCache.__name__,
    aggregate_simulation_scores.__name__,
    align_simulation_result.__name__,
    evaluate_edge_energy_result.__name__,
    evaluate_spatial_mixing_contrast_result.__name__,
    evaluate_spatial_simulation_result.__name__,
    evaluate_simulation_result.__name__,
    required_edge_energy_scores.__name__,
    required_spatial_mixing_contrast_scores.__name__,
    required_spatial_simulation_scores.__name__,
    required_simulation_scores.__name__,
    select_best_simulation_runs.__name__,
    simulation_affinity_estimators.__name__,
]
