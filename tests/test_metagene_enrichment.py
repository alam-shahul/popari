"""Metagene means, within-sample null sampling, and trajectory plots."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from popari import pl, tl


@pytest.fixture
def enrichment_dataset():
    dataset = ad.AnnData(
        X=np.zeros((6, 1)),
        obs=pd.DataFrame(
            {
                "sample": pd.Categorical(["b", "a", "b", "a", "b", "a"], categories=["a", "b"]),
                "feature": [0, 1, 1, 0, 2, 0],
            },
            index=[f"cell_{index}" for index in range(6)],
        ),
    )
    dataset.uns["popari_sample_key"] = "sample"
    dataset.obsm["X"] = np.array([[100, 10000], [1, 1], [200, 40000], [2, 4], [400, 160000], [4, 16]])
    return dataset


def test_metagene_enrichment_permutation_preserves_within_sample_groups_and_seed(enrichment_dataset):
    original = enrichment_dataset.obsm["X"].copy()
    observed, null = tl.metagene_enrichment_permutation(enrichment_dataset, "feature", trials=30, seed=4)
    repeated_observed, repeated_null = tl.metagene_enrichment_permutation(
        enrichment_dataset,
        "feature",
        trials=30,
        seed=4,
    )

    assert list(observed) == list(null) == ["a", "b"]
    np.testing.assert_array_equal(observed["a"], [1, 1])
    np.testing.assert_array_equal(observed["b"], [300, 100000])
    allowed_means = {
        "a": {(1, 1), (2, 4), (4, 16)},
        "b": {(150, 25000), (250, 85000), (300, 100000)},
    }
    for sample in observed:
        assert null[sample].shape == (30, 2)
        assert set(map(tuple, null[sample])) <= allowed_means[sample]
        np.testing.assert_array_equal(observed[sample], repeated_observed[sample])
        np.testing.assert_array_equal(null[sample], repeated_null[sample])
    np.testing.assert_array_equal(enrichment_dataset.obsm["X"], original)


def test_metagene_enrichment_permutation_requires_positive_observations_in_each_sample(enrichment_dataset):
    enrichment_dataset.obs.loc[enrichment_dataset.obs["sample"] == "b", "feature"] = 0
    with pytest.raises(ValueError, match="b has no observations"):
        tl.metagene_enrichment_permutation(enrichment_dataset, "feature")


@pytest.mark.parametrize("trials", [0, -1])
def test_metagene_enrichment_permutation_requires_positive_trials(enrichment_dataset, trials):
    with pytest.raises(ValueError, match="trials must be positive"):
        tl.metagene_enrichment_permutation(enrichment_dataset, "feature", trials=trials)


def test_metagene_enrichment_trends_preserves_data_and_independent_scales():
    observed = {"older": np.array([5, 7, 11, 13, 17]), "younger": np.array([2, 3, 4, 5, 6])}
    older_null = np.array([0, 2, 4, 6])[:, None] + np.arange(5)
    null = {"younger": older_null + 10, "older": older_null}
    metagenes = [2, 0, 4, 1, 3]
    figure = pl.metagene_enrichment_trends(
        observed,
        null,
        [28, 3],
        metagene_indices=metagenes,
        xlabel="Age (days)",
        title="TRBV",
        figsize=(7, 5),
        dpi=80,
    )
    try:
        np.testing.assert_array_equal(figure.get_size_inches(), [7, 5])
        for metagene, axis in zip(metagenes, figure.axes):
            np.testing.assert_array_equal(axis.lines[0].get_xdata(), [28, 3])
            np.testing.assert_array_equal(
                axis.lines[0].get_ydata(),
                [observed["older"][metagene], observed["younger"][metagene]],
            )
            vertices = axis.collections[0].get_paths()[0].vertices
            for timepoint, offset in [(28, 0), (3, 10)]:
                values = vertices[vertices[:, 0] == timepoint, 1]
                np.testing.assert_allclose([values.min(), values.max()], np.array([0.3, 5.7]) + metagene + offset)
            assert axis.get_title() == f"m{metagene}"
            assert axis.get_ylim()[0] == 0
        visible_axes = figure.axes[: len(metagenes)]
        assert all(not visible_axes[0].get_shared_y_axes().joined(visible_axes[0], axis) for axis in visible_axes[1:])
        assert len({axis.get_ylim() for axis in visible_axes}) > 1
        assert not figure.axes[-1].get_visible()
        assert {text.get_text() for text in figure.texts} == {"Age (days)", "Mean embedding value", "TRBV"}
    finally:
        plt.close(figure)


def test_metagene_enrichment_trends_requires_one_timepoint_per_sample():
    with pytest.raises(ValueError, match="one value per observed sample"):
        pl.metagene_enrichment_trends({"sample": np.ones(1)}, {}, [], metagene_indices=[0])


def test_metagene_enrichment_trends_requires_metagenes():
    with pytest.raises(ValueError, match="num_axes must be positive"):
        pl.metagene_enrichment_trends({"sample": np.ones(1)}, {}, [3], metagene_indices=[])
