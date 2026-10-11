import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array, eye

import popari.simulation.evaluation as evaluation
from popari.schema import SAMPLE_KEY_KEY, SCHEMA_VERSION, SCHEMA_VERSION_KEY


def joint_dataset():
    obs = pd.DataFrame(
        {"batch": pd.Categorical(["a", "a", "b", "b"])},
        index=[f"cell-{index}" for index in range(4)],
    )
    dataset = ad.AnnData(np.ones((4, 2)), obs=obs)
    dataset.obsm["spatial"] = np.array([[0, 0], [1, 0], [0, 0], [1, 0]])
    dataset.obsm["ground_truth_X"] = np.array([[0.8, 0.2], [0.2, 0.8], [0.7, 0.3], [0.3, 0.7]])
    dataset.obsm["X"] = dataset.obsm["ground_truth_X"][:, ::-1]
    dataset.uns["ground_truth_M"] = np.array([[1.0, 0.0], [0.0, 1.0]])
    dataset.uns["M"] = dataset.uns["ground_truth_M"][:, ::-1]
    dataset.obsp["adjacency_matrix"] = csr_array(eye(4, format="csr"))
    dataset.uns["Sigma_x_inv"] = {sample: np.eye(2) for sample in ("a", "b")}
    dataset.uns[SAMPLE_KEY_KEY] = "batch"
    dataset.uns[SCHEMA_VERSION_KEY] = SCHEMA_VERSION
    return dataset


def test_required_simulation_scores_are_method_specific():
    popari_requirements = evaluation.required_simulation_scores("Popari")
    stamp_requirements = evaluation.required_simulation_scores("STAMP")
    nsf_requirements = evaluation.required_simulation_scores("NSF")

    assert {row["estimator"] for row in popari_requirements if row["estimator"]} == {"learned"}
    assert {row["estimator"] for row in stamp_requirements if row["estimator"]} == {
        "empirical",
        "pearson",
        "cosine",
        "hotspot",
    }
    assert nsf_requirements == stamp_requirements
    assert {row["metric"] for row in popari_requirements} >= {
        "factor_proportion_pearson_mean",
        "embedding_spatial_wasserstein_worst_matched",
    }


def test_required_spatial_simulation_scores_omit_expression_recovery():
    requirements = evaluation.required_spatial_simulation_scores("Popari")

    assert {row["metric"] for row in requirements} == {
        "embedding_spatial_wasserstein_mean_matched",
        "embedding_spatial_wasserstein_worst_matched",
        "affinity_correlation_swd_matched",
    }
    assert {row["estimator"] for row in requirements if row["estimator"]} == {"learned"}


def test_required_spatial_mixing_scores_include_every_posthoc_estimator():
    requirements = evaluation.required_spatial_mixing_contrast_scores("STAMP")

    assert {row["estimator"] for row in requirements} == {
        "empirical",
        "pearson",
        "cosine",
        "hotspot",
    }
    assert {row["metric"] for row in requirements} == {
        "spatial_mixing_contrast_spearman",
        "spatial_mixing_target_rank_margin",
        "spatial_mixing_target_sign_accuracy",
    }


def test_spatial_mixing_contrast_scores_exact_and_reversed_affinities(monkeypatch):
    categories = ("4", "5", "7", "8", "9")
    samples = ("spatial_mix_45", "spatial_mix_89")
    obs = pd.DataFrame(
        {
            "batch": pd.Categorical(np.repeat(samples, len(categories)), categories=samples),
            "cell_type": list(categories) * len(samples),
        },
        index=[f"cell-{index}" for index in range(10)],
    )
    dataset = ad.AnnData(np.ones((10, 2)), obs=obs)
    dataset.obsm["X"] = np.tile(np.eye(5), (2, 1))
    dataset.obsp["adjacency_matrix"] = csr_array(eye(10, format="csr"))
    dataset.uns[SAMPLE_KEY_KEY] = "batch"
    dataset.uns[SCHEMA_VERSION_KEY] = SCHEMA_VERSION
    dataset.uns["scmultisim"] = {"cell_types": list(categories)}

    truth = np.array(
        [
            [0, 8, 1, 2, 3],
            [8, 0, 4, 5, 6],
            [1, 4, 0, 7, -1],
            [2, 5, 7, 0, -8],
            [3, 6, -1, -8, 0],
        ],
        dtype=float,
    )
    dataset.uns["exact"] = {samples[0]: -truth, samples[1]: np.zeros_like(truth)}
    dataset.uns["reversed"] = {samples[0]: truth, samples[1]: np.zeros_like(truth)}
    monkeypatch.setattr(
        evaluation,
        "match_categories_to_factors",
        lambda *args, **kwargs: pd.Series(np.arange(5), index=categories),
    )
    monkeypatch.setattr(
        evaluation,
        "compute_category_edge_rates",
        lambda dataset, *, sample, **kwargs: pd.DataFrame(
            truth if sample == samples[0] else np.zeros_like(truth),
            index=categories,
            columns=categories,
        ),
    )

    scores = evaluation.evaluate_spatial_mixing_contrast_result(
        dataset,
        method="Popari",
        run_id="run-a",
        result_id="result-a",
        random_state=0,
        affinity_estimators={"exact": "exact", "reversed": "reversed"},
    )
    indexed = scores.set_index(["estimator", "metric"])["score"]
    assert indexed["exact", "spatial_mixing_contrast_spearman"] == pytest.approx(1)
    assert indexed["reversed", "spatial_mixing_contrast_spearman"] == pytest.approx(-1)
    assert indexed["exact", "spatial_mixing_target_sign_accuracy"] == 1
    assert indexed["reversed", "spatial_mixing_target_sign_accuracy"] == 0
    assert indexed["exact", "spatial_mixing_target_rank_margin"] > 0
    assert indexed["reversed", "spatial_mixing_target_rank_margin"] < 0


def test_column_pearson_penalizes_nearly_constant_factors():
    varying = np.array([[0.0], [1.0], [2.0]])
    nearly_constant = np.array([[1.0], [1.0], [1.0 + np.finfo(float).eps]])

    correlations = evaluation._column_pearson(varying, nearly_constant)

    assert correlations[0, 0] == 0.0


def test_required_edge_energy_scores_are_method_specific():
    popari_requirements = evaluation.required_edge_energy_scores("Popari")
    stamp_requirements = evaluation.required_edge_energy_scores("STAMP")

    assert {row["estimator"] for row in popari_requirements if row["estimator"]} == {"learned"}
    assert {row["estimator"] for row in stamp_requirements if row["estimator"]} == {
        "empirical",
        "pearson",
        "cosine",
        "hotspot",
    }
    assert {row["metric"] for row in popari_requirements} >= {
        "edge_energy_auroc",
        "edge_energy_auprc",
        "edge_embedding_similarity_auroc",
        "edge_distance_auroc",
        "edge_num_positive_pairs",
    }


def test_evaluate_simulation_result_records_samples_and_estimators(monkeypatch):
    dataset = joint_dataset()

    def fake_empirical(dataset, *, output, **kwargs):
        dataset.uns[output] = {sample: np.eye(2) for sample in dataset.popari.sample_names}

    monkeypatch.setattr(evaluation, "compute_empirical_correlations", fake_empirical)
    monkeypatch.setattr(
        evaluation,
        "all_pairs_spatial_wasserstein",
        lambda dataset: np.array([[0.1, 1.0], [0.2, 2.0]]),
    )
    matched_indices = []

    def fake_affinity(dataset, indices, spatial_affinity_key):
        matched_indices.append(indices)
        return {"correlation": 0.75}

    monkeypatch.setattr(evaluation, "compute_affinity_correlation", fake_affinity)
    scores = evaluation.evaluate_simulation_result(
        dataset,
        method="Popari",
        run_id="run-a",
        result_id="result-a",
        random_state=3,
        affinity_estimators={"learned": "Sigma_x_inv"},
    )

    assert set(scores["dataset_name"]) == {"a", "b"}
    assert set(scores["run_id"]) == {"run-a"}
    affinity_scores = scores[scores["metric"] == "affinity_correlation_swd_matched"]
    assert affinity_scores["estimator"].tolist() == ["learned", "learned"]
    assert affinity_scores["score"].tolist() == [0.75, 0.75]
    assert all(np.array_equal(indices, [1, 0]) for indices in matched_indices)
    assert scores.loc[
        scores["metric"] == "embedding_spatial_wasserstein_mean_matched",
        "score",
    ].tolist() == pytest.approx(
        [0.6, 0.6],
    )
    assert scores.loc[scores["metric"] == "factor_proportion_pearson_mean", "score"].tolist() == pytest.approx(
        [1.0, 1.0],
    )


def test_evaluate_edge_energy_result_records_estimators_and_diagnostics(monkeypatch):
    dataset = joint_dataset()
    calls = []

    def fake_edge_scores(dataset, affinities, *, sample, **kwargs):
        calls.append((sample, affinities, kwargs))
        return pd.DataFrame(
            {
                "estimator": ["learned"],
                "auroc": [0.8],
                "embedding_similarity_auroc": [0.65],
                "auprc": [0.7],
                "distance_auroc": [0.6],
                "positive_distance_mean": [1.0],
                "negative_distance_mean": [1.5],
                "num_positive_edges": [4],
                "num_negative_edges": [4],
            },
        )

    monkeypatch.setattr(evaluation, "compute_spatial_edge_energy_scores", fake_edge_scores)
    scores = evaluation.evaluate_edge_energy_result(
        dataset,
        method="Popari",
        run_id="run-a",
        result_id="result-a",
        random_state=3,
        affinity_estimators={"learned": "Sigma_x_inv"},
    )

    assert [call[0] for call in calls] == ["a", "b"]
    assert all(call[2]["random_state"] == 0 for call in calls)
    assert set(scores["dataset_name"]) == {"a", "b"}
    assert set(scores["run_id"]) == {"run-a"}
    assert scores.loc[scores["metric"] == "edge_energy_auroc", "score"].tolist() == [0.8, 0.8]
    assert scores.loc[scores["metric"] == "edge_energy_auprc", "estimator"].tolist() == [
        "learned",
        "learned",
    ]
    diagnostics = scores[scores["metric"] == "edge_distance_auroc"]
    assert diagnostics["estimator"].tolist() == ["", ""]
    assert diagnostics["score"].tolist() == [0.6, 0.6]
    similarity = scores[scores["metric"] == "edge_embedding_similarity_auroc"]
    assert similarity["estimator"].tolist() == ["", ""]
    assert similarity["score"].tolist() == [0.65, 0.65]


def test_evaluate_spatial_simulation_result_does_not_require_metagenes(monkeypatch):
    dataset = joint_dataset()
    del dataset.uns["ground_truth_M"]

    def fake_empirical(dataset, *, output, **kwargs):
        dataset.uns[output] = {sample: np.eye(2) for sample in dataset.popari.sample_names}

    monkeypatch.setattr(evaluation, "compute_empirical_correlations", fake_empirical)
    monkeypatch.setattr(
        evaluation,
        "all_pairs_spatial_wasserstein",
        lambda dataset: np.array([[2.0, 0.1], [0.2, 2.0]]),
    )
    monkeypatch.setattr(
        evaluation,
        "compute_affinity_correlation",
        lambda dataset, indices, spatial_affinity_key: {"correlation": 0.75},
    )

    scores = evaluation.evaluate_spatial_simulation_result(
        dataset,
        method="Popari",
        run_id="run-a",
        result_id="result-a",
        random_state=3,
        affinity_estimators={"learned": "Sigma_x_inv"},
    )

    assert set(scores["metric"]) == {
        "embedding_spatial_wasserstein_mean_matched",
        "embedding_spatial_wasserstein_worst_matched",
        "affinity_correlation_swd_matched",
    }
    assert scores.loc[scores["metric"] == "embedding_spatial_wasserstein_worst_matched", "score"].tolist() == [
        0.2,
        0.2,
    ]
    assert scores.loc[scores["metric"] == "affinity_correlation_swd_matched", "score"].tolist() == [
        0.75,
        0.75,
    ]
