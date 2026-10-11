import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array

from popari.io import load_anndata, save_anndata
from scripts import run_stamp


def stamp_dataset(tmp_path, counts=None):
    if counts is None:
        counts = np.array([[1, 0, 2], [0, 3, 1], [2, 1, 0], [1, 1, 1]])
    obs = pd.DataFrame(
        {"batch": pd.Categorical(["s1", "s1", "s2", "s2"])},
        index=[f"cell_{index}" for index in range(4)],
    )
    normalized_input = np.clip(np.asarray(counts, dtype=float), a_min=0, a_max=None)
    adata = ad.AnnData(csr_array(np.log1p(normalized_input)), obs=obs)
    adata.var_names = [f"gene_{index}" for index in range(3)]
    adata.layers["counts"] = csr_array(counts)
    adata.obsm["spatial"] = np.arange(8).reshape(4, 2)
    adata.obsp["adjacency_matrix"] = csr_array(
        np.array(
            [
                [0, 1, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
            ],
        ),
    )
    path = tmp_path / "input.h5ad"
    save_anndata(path, adata)
    return path


def fake_sctm(monkeypatch):
    instance = Mock()
    instance.get_cell_by_topic.return_value = pd.DataFrame(
        [[0.1, 0.9], [0.4, 0.6], [0.7, 0.3], [0.8, 0.2]],
        index=[f"cell_{index}" for index in reversed(range(4))],
        columns=["Topic1", "Topic2"],
    )
    instance.get_feature_by_topic.return_value = pd.DataFrame(
        [[-0.3, 0.8], [0.5, 0.2], [1.0, -1.0]],
        index=[f"gene_{index}" for index in reversed(range(3))],
        columns=["Topic1", "Topic2"],
    )
    constructor = Mock(return_value=instance)
    seed_everything = Mock()
    monkeypatch.setitem(
        sys.modules,
        "sctm",
        SimpleNamespace(
            stamp=SimpleNamespace(STAMP=constructor),
            seed=SimpleNamespace(seed_everything=seed_everything),
        ),
    )
    return constructor, instance, seed_everything


def test_train_stamp_saves_full_canonical_result(tmp_path, monkeypatch):
    constructor, model, seed_everything = fake_sctm(monkeypatch)
    input_path = stamp_dataset(tmp_path)
    result_path = tmp_path / "stamp" / "result.h5ad"

    output = run_stamp.train_stamp(
        input_path,
        result_path,
        n_topics=2,
        device="cpu",
        max_epochs=7,
        min_epochs=3,
        random_state=4,
    )

    result = load_anndata(output)
    input_adata = load_anndata(input_path)
    expected_topics = model.get_cell_by_topic.return_value.loc[result.obs_names]
    expected_metagenes = model.get_feature_by_topic.return_value.loc[result.var_names]
    np.testing.assert_allclose(result.obsm["X"], expected_topics)
    np.testing.assert_allclose(result.uns["M"], expected_metagenes)
    np.testing.assert_array_equal(
        result.layers["counts"].toarray(),
        input_adata.layers["counts"].toarray(),
    )
    np.testing.assert_allclose(result.X.toarray(), input_adata.X.toarray())
    assert "spatial_connectivities" in result.obsp
    assert result.uns["stamp"]["n_topics"] == 2
    seed_everything.assert_called_once_with(4)
    constructor.assert_called_once()
    model.train.assert_called_once_with(
        max_epochs=7,
        min_epochs=3,
        learning_rate=1e-2,
        batch_size=256,
        device="cpu",
    )


@pytest.mark.parametrize(
    "counts, message",
    [
        (np.array([[1, 0, 2], [0, -1, 1], [2, 1, 0], [1, 1, 1]]), "negative"),
        (np.array([[1, 0, 2], [0, 1.5, 1], [2, 1, 0], [1, 1, 1]]), "integer"),
    ],
)
def test_train_stamp_rejects_invalid_counts(tmp_path, counts, message):
    input_path = stamp_dataset(tmp_path, counts=counts)
    with pytest.raises(ValueError, match=message):
        run_stamp.train_stamp(input_path, tmp_path / "result.h5ad", n_topics=2)


def test_train_stamp_requires_count_layer(tmp_path):
    input_path = stamp_dataset(tmp_path)
    adata = load_anndata(input_path)
    del adata.layers["counts"]
    save_anndata(input_path, adata)
    with pytest.raises(KeyError, match="raw counts"):
        run_stamp.train_stamp(input_path, tmp_path / "result.h5ad", n_topics=2)


def test_train_stamp_does_not_overwrite_existing_result(tmp_path):
    input_path = stamp_dataset(tmp_path)
    result_path = tmp_path / "result.h5ad"
    result_path.touch()
    with pytest.raises(FileExistsError, match="already exists"):
        run_stamp.train_stamp(input_path, result_path, n_topics=2)


def test_tracked_stamp_reuses_local_result_and_records_path(tmp_path, monkeypatch):
    result_path = tmp_path / "stamp" / "result.h5ad"
    result_path.parent.mkdir()
    result_path.touch()
    run = Mock()
    run.summary = {}
    wandb = SimpleNamespace(init=Mock(return_value=run))
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    train_stamp = Mock()
    monkeypatch.setattr(run_stamp, "train_stamp", train_stamp)

    output = run_stamp.run_tracked_stamp(
        tmp_path / "input.h5ad",
        result_path,
        n_topics=11,
        use_wandb=True,
        wandb_entity="popari",
        wandb_project="revisions",
        wandb_group="joint-improvement-count-k11",
        benchmark_name="joint-improvement-count-k11",
        dataset_id="dataset-a",
    )

    assert output == result_path.resolve()
    train_stamp.assert_not_called()
    run.finish.assert_called_once_with()
    assert run.summary["cache_hit"] is True
    assert run.summary["result_path"] == str(result_path.resolve())
    config = wandb.init.call_args.kwargs["config"]
    assert config["benchmark"]["method"] == "STAMP"
    assert config["model"]["K"] == 11


def test_tracked_stamp_overwrites_existing_result(tmp_path, monkeypatch):
    result_path = tmp_path / "stamp" / "result.h5ad"
    result_path.parent.mkdir()
    result_path.touch()
    run = Mock()
    run.summary = {}
    wandb = SimpleNamespace(init=Mock(return_value=run))
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    train_stamp = Mock(return_value=result_path)
    monkeypatch.setattr(run_stamp, "train_stamp", train_stamp)

    run_stamp.run_tracked_stamp(
        tmp_path / "input.h5ad",
        result_path,
        n_topics=11,
        overwrite=True,
        use_wandb=True,
        wandb_entity="popari",
        wandb_project="revisions",
        config_uuid="canonical-id",
    )

    train_stamp.assert_called_once()
    assert train_stamp.call_args.kwargs["overwrite"] is True
    assert run.summary["cache_hit"] is False
    assert len(wandb.init.call_args.kwargs["id"]) == 32
    assert wandb.init.call_args.kwargs["id"] != "canonical-id"
    assert wandb.init.call_args.kwargs["config"]["config_uuid"] == "canonical-id"


def test_tracked_stamp_writes_resource_profile(tmp_path, monkeypatch):
    fake_sctm(monkeypatch)
    input_path = stamp_dataset(tmp_path)
    result_path = tmp_path / "stamp" / "result.h5ad"

    run_stamp.run_tracked_stamp(
        input_path,
        result_path,
        n_topics=2,
        device="cpu",
        max_epochs=2,
        min_epochs=1,
        profile=True,
    )

    profile = json.loads((result_path.parent / "resource_metrics.json").read_text())
    assert profile["success"] is True
    assert profile["num_observations"] == 4
    assert profile["num_samples"] == 2
    assert profile["num_genes"] == 3
