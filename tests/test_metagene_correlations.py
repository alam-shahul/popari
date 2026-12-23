"""Per-sample feature correlations and their publication plot."""

import io

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from scipy.stats import ConstantInputWarning

from popari import pl, tl


@pytest.fixture
def correlation_dataset():
    rng = np.random.default_rng(4)
    dataset = ad.AnnData(
        X=np.zeros((14, 1)),
        obs=pd.DataFrame(
            {
                "batch": pd.Categorical(["a"] * 5 + ["b"] * 7 + ["control"] * 2),
                "feature": np.r_[np.arange(5), np.arange(7) + 100, [np.nan, np.nan]],
            },
            index=[f"cell_{index}" for index in range(14)],
        ),
    )
    dataset.obsm["X"] = rng.normal(size=(14, 3))
    dataset.obsm["image_features"] = pd.DataFrame(
        {"mean": dataset.obs["feature"]},
        index=dataset.obs_names,
    )
    return dataset


@pytest.mark.parametrize(
    ("key", "column"),
    [("feature", None), ("image_features", "mean")],
)
def test_correlations_match_pearson_within_selected_samples(
    correlation_dataset,
    key,
    column,
):
    dataset = correlation_dataset
    original_obs = dataset.obs.copy(deep=True)
    original_embeddings = dataset.obsm["X"].copy()
    original_features = dataset.obsm["image_features"].copy(deep=True)
    results = tl.compute_metagene_feature_correlations(
        dataset,
        key,
        feature_column=column,
        samples=["b", "a"],
    )

    assert list(results.index) == ["b", "a"]
    assert results.index.name == "sample"
    assert list(results.columns) == ["m0", "m1", "m2"]
    for sample in results.index:
        positions = dataset.popari.sample_indices(sample)
        expected = np.corrcoef(
            dataset.obsm["X"][positions].T,
            dataset.obs["feature"].to_numpy()[positions],
        )[-1, :-1]
        np.testing.assert_allclose(results.loc[sample], expected, atol=1e-12)
    pd.testing.assert_frame_equal(dataset.obs, original_obs)
    pd.testing.assert_frame_equal(dataset.obsm["image_features"], original_features)
    np.testing.assert_array_equal(dataset.obsm["X"], original_embeddings)
    assert not dataset.uns


def test_correlations_accept_single_sample_and_default_to_all_samples(
    correlation_dataset,
):
    selected = tl.compute_metagene_feature_correlations(
        correlation_dataset,
        "feature",
        samples="a",
    )
    all_samples = tl.compute_metagene_feature_correlations(
        correlation_dataset,
        "feature",
    )
    assert list(all_samples.index) == ["a", "b", "control"]
    pd.testing.assert_series_equal(selected.loc["a"], all_samples.loc["a"])
    assert all_samples.loc["control"].isna().all()


@pytest.mark.parametrize(
    ("samples", "error", "message"),
    [
        ([], ValueError, "at least one"),
        (["a", "a"], ValueError, "duplicates"),
        (["missing"], KeyError, "Unknown sample"),
    ],
)
def test_correlations_validate_sample_selection(
    correlation_dataset,
    samples,
    error,
    message,
):
    with pytest.raises(error, match=message):
        tl.compute_metagene_feature_correlations(
            correlation_dataset,
            "feature",
            samples=samples,
        )


def test_correlations_require_two_observations_per_sample(correlation_dataset):
    dataset = correlation_dataset[:6].copy()
    with pytest.raises(ValueError, match="at least two observations"):
        tl.compute_metagene_feature_correlations(dataset, "feature", samples="b")


def test_correlations_keep_constant_features_undefined(correlation_dataset):
    dataset = correlation_dataset
    dataset.obs.loc[dataset.obs["batch"] == "a", "feature"] = 1.0
    with pytest.warns(ConstantInputWarning):
        results = tl.compute_metagene_feature_correlations(
            dataset,
            "feature",
            samples="a",
        )
    assert results.isna().all().all()


def test_correlations_require_named_obsm_columns(correlation_dataset):
    dataset = correlation_dataset
    dataset.obsm["array"] = np.zeros((dataset.n_obs, 1))
    with pytest.raises(TypeError, match="DataFrame"):
        tl.compute_metagene_feature_correlations(
            dataset,
            "array",
            feature_column="mean",
        )
    with pytest.raises(KeyError, match="missing"):
        tl.compute_metagene_feature_correlations(
            dataset,
            "image_features",
            feature_column="missing",
        )


@pytest.mark.parametrize("supplied_axis", [False, True])
@pytest.mark.parametrize(("sample_size", "mean_size"), [(12, 24), (36, 64)])
def test_correlation_plot_preserves_samples_means_and_column_order(
    supplied_axis,
    sample_size,
    mean_size,
):
    correlations = pd.DataFrame(
        [[0.1, -0.2], [0.5, 0.6]],
        index=["b", "a"],
        columns=["m7", "m2"],
    )
    original = correlations.copy(deep=True)
    if supplied_axis:
        figure, axes = plt.subplots(1, 2)
        ax = axes[1]
    else:
        figure, ax = None, None
    try:
        result = pl.metagene_correlations(
            correlations,
            ax=ax,
            title="Protein",
            ylim=(-1, 1),
            figsize=(5, 3),
            dpi=120,
            sample_size=sample_size,
            mean_size=mean_size,
        )
        if supplied_axis:
            assert result is figure
            assert not axes[0].collections
        else:
            figure = result
            ax = figure.axes[0]
            np.testing.assert_allclose(figure.get_size_inches(), (5, 3))
            assert figure.dpi == 120
        np.testing.assert_allclose(
            ax.collections[0].get_offsets(),
            [[0, 0.1], [1, -0.2], [0, 0.5], [1, 0.6]],
        )
        np.testing.assert_allclose(
            ax.collections[1].get_offsets(),
            [[0, 0.3], [1, 0.2]],
        )
        np.testing.assert_array_equal(ax.collections[0].get_sizes(), [sample_size])
        np.testing.assert_array_equal(ax.collections[1].get_sizes(), [mean_size])
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ["m7", "m2"]
        assert [text.get_text() for text in ax.get_legend().get_texts()] == [
            "Sample",
            "Mean",
        ]
        assert ax.get_ylim() == (-1, 1)
        assert ax.get_title() == "Protein"
        pd.testing.assert_frame_equal(correlations, original)
        output = io.BytesIO()
        figure.savefig(output, format="pdf", bbox_inches="tight")
        assert output.getvalue().startswith(b"%PDF-")
    finally:
        if figure is not None:
            plt.close(figure)


@pytest.mark.parametrize(
    ("values", "error"),
    [(np.ones((2, 2)), TypeError), (pd.DataFrame(), ValueError)],
)
def test_correlation_plot_rejects_invalid_input(values, error):
    figures = plt.get_fignums()
    with pytest.raises(error):
        pl.metagene_correlations(values)
    assert plt.get_fignums() == figures
