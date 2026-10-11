import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array, eye

from popari.schema import SAMPLE_KEY_KEY, SCHEMA_VERSION, SCHEMA_VERSION_KEY
from popari.simulation import (
    SimulationMetricCache,
    aggregate_simulation_scores,
    align_simulation_result,
    select_best_simulation_runs,
)


def score_frame(run_id="run-a", method="Popari", estimator=""):
    return pd.DataFrame(
        [
            {
                "method": method,
                "run_id": run_id,
                "result_id": "result-a",
                "random_state": 0,
                "metric": "mswd",
                "estimator": estimator,
                "dataset_index": 0,
                "dataset_name": "sample-a",
                "score": 1.0,
                "level": 0,
            },
        ],
    )


def score_grid():
    frames = []
    for method in ("Popari", "STAMP"):
        for random_state, swd, correlation in ((0, 2.0, 0.8), (1, 1.0, 0.6)):
            run_id = f"{method}-{random_state}"
            for dataset_index, sample_offset in enumerate((0.0, 0.5)):
                for metric, score in (
                    ("swd", swd + sample_offset),
                    ("correlation", correlation - sample_offset / 10),
                ):
                    frame = score_frame(run_id=run_id, method=method)
                    frame["result_id"] = "simulation-a"
                    frame["random_state"] = random_state
                    frame["metric"] = metric
                    frame["dataset_index"] = dataset_index
                    frame["dataset_name"] = f"sample-{dataset_index}"
                    frame["score"] = score
                    frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def simulation_dataset(obs_names, var_names=("g0", "g1")):
    obs = pd.DataFrame(
        {"batch": pd.Categorical(["a", "a", "b", "b"])},
        index=obs_names,
    )
    dataset = ad.AnnData(np.zeros((4, 2)), obs=obs, var=pd.DataFrame(index=var_names))
    dataset.obsm["spatial"] = np.arange(8).reshape(4, 2)
    dataset.obsm["ground_truth_X"] = np.arange(8).reshape(4, 2)
    dataset.obsp["adjacency_matrix"] = csr_array(eye(4, format="csr"))
    dataset.uns["ground_truth_M"] = np.array([[1.0, 2.0], [3.0, 4.0]])
    dataset.uns[SAMPLE_KEY_KEY] = "batch"
    dataset.uns[SCHEMA_VERSION_KEY] = SCHEMA_VERSION
    return dataset


def test_metric_cache_tracks_requirements_and_optional_dimensions(tmp_path):
    cache = SimulationMetricCache(tmp_path / "metrics.csv")
    cache.store(score_frame())

    reloaded = SimulationMetricCache(tmp_path / "metrics.csv")
    assert reloaded.is_complete("Popari", "run-a", [{"metric": "mswd", "estimator": "", "level": 0}])
    assert not reloaded.is_complete("Popari", "run-a", [{"metric": "mswd", "level": 1}])
    assert reloaded.scores.loc[0, "estimator"] == ""


def test_metric_cache_loads_blank_scores_as_incomplete_numeric_values(tmp_path):
    path = tmp_path / "metrics.csv"
    scores = score_frame()
    scores["score"] = ""
    scores.to_csv(path, index=False)

    cache = SimulationMetricCache(path)

    assert cache.scores["score"].dtype.kind == "f"
    assert np.isnan(cache.scores.loc[0, "score"])
    assert not cache.is_complete("Popari", "run-a", [{"metric": "mswd", "estimator": ""}])


def test_metric_cache_replaces_execution_and_reconciles_stale_runs(tmp_path):
    cache = SimulationMetricCache(tmp_path / "metrics.csv")
    cache.store(score_frame(run_id="old"))
    replacement = score_frame(run_id="old")
    replacement["score"] = 2.0
    cache.store(replacement)
    cache.store(score_frame(run_id="current", method="STAMP", estimator="empirical"))

    assert len(cache.scores) == 2
    assert cache.scores.loc[cache.scores["run_id"] == "old", "score"].item() == 2.0
    cache.reconcile([("STAMP", "current")])
    cache.save()
    assert SimulationMetricCache(cache.path).scores["run_id"].tolist() == ["current"]


def test_metric_cache_reset_clears_existing_file(tmp_path):
    path = tmp_path / "metrics.csv"
    cache = SimulationMetricCache(path)
    cache.store(score_frame())

    reset_cache = SimulationMetricCache(path, reset=True)

    assert reset_cache.scores.empty
    assert SimulationMetricCache(path).scores.empty


def test_metric_cache_rejects_invalid_schema(tmp_path):
    path = tmp_path / "metrics.csv"
    pd.DataFrame({"run_id": ["run-a"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        SimulationMetricCache(path)


def test_aggregate_and_select_best_simulation_scores():
    scores = score_grid()
    metadata = pd.DataFrame(
        [
            {
                "method": method,
                "run_id": f"{method}-{random_state}",
                "result_id": "simulation-a",
                "random_state": random_state,
                "noise": 1.0,
            }
            for method in ("Popari", "STAMP")
            for random_state in (0, 1)
        ],
    )

    run_scores = aggregate_simulation_scores(
        scores,
        run_metadata=metadata,
        metadata_columns=("noise",),
    )
    summary = select_best_simulation_runs(run_scores, minimize_metrics={"swd"})

    assert len(run_scores) == 8
    assert set(summary["random_state"]) == {0, 1}
    assert set(summary.loc[summary["metric"] == "swd", "random_state"]) == {1}
    assert set(summary.loc[summary["metric"] == "correlation", "random_state"]) == {0}
    assert np.allclose(run_scores.loc[run_scores["metric"] == "swd", "score"], [2.25, 1.25] * 2)
    assert summary["noise"].eq(1.0).all()


def test_aggregate_simulation_scores_validates_run_metadata():
    scores = score_grid()
    duplicate_metadata = pd.DataFrame(
        {
            "method": ["Popari", "Popari"],
            "run_id": ["Popari-0", "Popari-0"],
            "noise": [1.0, 1.0],
        },
    )
    with pytest.raises(ValueError, match="exactly one row"):
        aggregate_simulation_scores(
            scores,
            run_metadata=duplicate_metadata,
            metadata_columns=("noise",),
        )

    conflicting_metadata = pd.DataFrame(
        [
            {
                "method": method,
                "run_id": f"{method}-{random_state}",
                "result_id": "wrong" if method == "Popari" and random_state == 0 else "simulation-a",
                "random_state": random_state,
            }
            for method in ("Popari", "STAMP")
            for random_state in (0, 1)
        ],
    )
    with pytest.raises(ValueError, match="conflicting 'result_id'"):
        aggregate_simulation_scores(scores, run_metadata=conflicting_metadata)


def test_select_best_simulation_runs_rejects_duplicate_seed_coordinates():
    run_scores = aggregate_simulation_scores(score_grid())
    duplicate = pd.concat([run_scores, run_scores.iloc[[0]].assign(run_id="duplicate")], ignore_index=True)
    with pytest.raises(ValueError, match="multiple runs"):
        select_best_simulation_runs(duplicate, minimize_metrics={"swd"})


def test_align_simulation_result_restores_source_fields_after_sample_relative_alignment():
    source = simulation_dataset(["source-0", "source-1", "source-2", "source-3"])
    source.uns["scmultisim"] = {"cell_types": np.array(["4", "5", "8", "9"])}
    result = simulation_dataset(["result-0", "result-1", "result-2", "result-3"])
    del result.obsm["ground_truth_X"]
    del result.obsp["adjacency_matrix"]
    del result.uns["ground_truth_M"]

    aligned = align_simulation_result(result, source)

    np.testing.assert_array_equal(aligned.obsm["ground_truth_X"], source.obsm["ground_truth_X"])
    np.testing.assert_array_equal(aligned.uns["ground_truth_M"], source.uns["ground_truth_M"])
    np.testing.assert_array_equal(aligned.uns["scmultisim"]["cell_types"], ["4", "5", "8", "9"])
    np.testing.assert_array_equal(aligned.obsp["adjacency_matrix"].toarray(), np.eye(4))


def test_align_simulation_result_matches_reordered_cells_by_sample_and_coordinates():
    source = simulation_dataset(["source-0", "source-1", "source-2", "source-3"])
    result = source[[1, 0, 3, 2]].copy()
    result.obs_names = ["result-0", "result-1", "result-2", "result-3"]
    del result.obsm["ground_truth_X"]

    aligned = align_simulation_result(result, source)

    np.testing.assert_array_equal(aligned.obsm["ground_truth_X"], source.obsm["ground_truth_X"][[1, 0, 3, 2]])


def test_align_simulation_result_recovers_when_names_are_attached_to_reordered_rows():
    source = simulation_dataset(["cell-0", "cell-1", "cell-2", "cell-3"])
    result = source[[1, 0, 3, 2]].copy()
    result.obs_names = source.obs_names.copy()
    del result.obsm["ground_truth_X"]

    aligned = align_simulation_result(result, source)

    np.testing.assert_array_equal(aligned.obsm["ground_truth_X"], source.obsm["ground_truth_X"][[1, 0, 3, 2]])


def test_align_simulation_result_rejects_changed_coordinates():
    source = simulation_dataset(["source-0", "source-1", "source-2", "source-3"])
    result = simulation_dataset(["result-0", "result-1", "result-2", "result-3"])
    result.obsm["spatial"] = result.obsm["spatial"].astype(float)
    result.obsm["spatial"][0] += 0.5

    with pytest.raises(ValueError, match="spatial coordinates do not align"):
        align_simulation_result(result, source)


def test_align_simulation_result_rejects_different_genes():
    source = simulation_dataset(["cell-0", "cell-1", "cell-2", "cell-3"])
    result = simulation_dataset(["cell-0", "cell-1", "cell-2", "cell-3"], var_names=("g0", "other"))
    with pytest.raises(ValueError, match="different genes"):
        align_simulation_result(result, source)
