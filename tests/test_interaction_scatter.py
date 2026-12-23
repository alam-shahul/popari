"""Per-cell accordance plots must preserve scores and sample alignment."""

from dataclasses import replace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from scipy.sparse import block_diag, csr_matrix

from popari import pl, tl


@pytest.fixture
def scatter_inputs():
    samples = ("first", "second", "third")
    dataset = ad.AnnData(
        X=np.zeros((12, 1)),
        obs=pd.DataFrame(
            {
                "batch": pd.Categorical(np.repeat(samples, 4), categories=samples, ordered=True),
                "cell_type": ["A", "A", "B", "A"] * 3,
            },
            index=[f"{sample}_{index}" for sample in samples for index in range(4)],
        ),
    )
    dataset.obsm["X"] = np.tile([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 0.0]], (3, 1))
    graph = csr_matrix(([1.0] * 6, ([0, 0, 1, 1, 2, 3], [1, 2, 0, 2, 0, 0])), shape=(4, 4))
    dataset.obsp["adjacency_matrix"] = block_diag([graph] * 3, format="csr")
    # The plot must use the supplied interactions, including their affinity override.
    dataset.uns["Sigma_x_inv"] = {sample: np.eye(2) * 100 for sample in samples}
    affinity = np.array([[-2.0, -1.0], [-1.0, -4.0]])
    interactions = {
        sample: tl.compute_edge_interactions(dataset, sample=sample, affinity=scale * affinity, rescale=False)
        for scale, sample in enumerate(samples, start=1)
    }
    metadata = pd.DataFrame(
        {"age": ["old", "young", "young"], "condition": ["Control", "Control", "Disease"]},
        index=["third", "first", "second"],
    )
    return dataset, interactions, metadata


def _points(axis):
    offsets = [np.asarray(collection.get_offsets()) for collection in axis.collections if len(collection.get_offsets())]
    return np.concatenate(offsets)


def test_cell_category_interaction_scatter_preserves_scores_and_labels(scatter_inputs):
    dataset, interactions, metadata = scatter_inputs
    figure = pl.cell_category_interaction_scatter(
        dataset,
        interactions,
        category_key="cell_type",
        source_category="A",
        x="B",
        y="A",
        sample_metadata=metadata,
        hue="condition",
        samples=["first", "second"],
        title="young",
        hue_order=["Control", "Disease"],
        palette={"Control": "blue", "Disease": "red"},
        s=11,
    )
    try:
        # Cells *_3 have A neighbors but no B neighbors and must be omitted.
        np.testing.assert_allclose(_points(figure.axes[0]), [[1, 3], [5, 3], [2, 6], [10, 6]])
        axis = figure.axes[0]
        assert axis.get_xlabel() == "A-B spatial accordance"
        assert axis.get_ylabel() == "A-A spatial accordance"
        assert axis.get_title() == "young"
        assert [label.get_text() for label in axis.get_legend().get_texts()] == ["Control", "Disease"]
        assert not axis.get_legend().get_frame_on()
        assert axis.collections[0].get_rasterized()
        np.testing.assert_allclose(axis.collections[0].get_sizes(), [11])
    finally:
        plt.close(figure)


def test_cell_category_interaction_scatter_supports_one_sample_without_metadata(scatter_inputs):
    dataset, interactions, _ = scatter_inputs
    figure = pl.cell_category_interaction_scatter(
        dataset,
        interactions,
        category_key="cell_type",
        source_category="A",
        x="B",
        y="A",
        samples="second",
    )
    try:
        np.testing.assert_allclose(_points(figure.axes[0]), [[2, 6], [10, 6]])
        assert figure.axes[0].get_legend() is None
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    "problem",
    [
        "missing_interactions",
        "misaligned_interactions",
        "missing_metadata",
        "duplicate_metadata",
        "missing_column",
        "missing_value",
    ],
)
def test_cell_category_interaction_scatter_rejects_ambiguous_inputs(scatter_inputs, problem):
    dataset, interactions, metadata = scatter_inputs
    error = ValueError
    if problem == "missing_interactions":
        interactions.pop("second")
        error, message = KeyError, "Missing edge interactions"
    elif problem == "misaligned_interactions":
        interactions["first"] = replace(interactions["first"], obs_names=interactions["first"].obs_names[::-1])
        message = "not aligned"
    elif problem == "missing_metadata":
        metadata = metadata.drop(index="second")
        error, message = KeyError, "Missing sample metadata for samples"
    elif problem == "duplicate_metadata":
        metadata = pd.concat([metadata, metadata.loc[["first"]]])
        message = "unique sample names"
    elif problem == "missing_column":
        metadata = metadata.drop(columns="condition")
        error, message = KeyError, "Missing sample metadata column"
    else:
        metadata.loc["first", "condition"] = None
        message = "missing hue values"
    with pytest.raises(error, match=message):
        pl.cell_category_interaction_scatter(
            dataset,
            interactions,
            category_key="cell_type",
            source_category="A",
            x="B",
            y="A",
            sample_metadata=metadata,
            hue="condition",
        )


@pytest.mark.parametrize(("source", "target"), [("absent", "B"), ("A", "absent")])
def test_cell_category_interaction_scatter_rejects_empty_neighborhoods(scatter_inputs, source, target):
    dataset, interactions, _ = scatter_inputs
    with pytest.raises(ValueError, match="No source cells"):
        pl.cell_category_interaction_scatter(
            dataset,
            interactions,
            category_key="cell_type",
            source_category=source,
            x=target,
            y="A",
        )


def test_cell_category_interaction_scatter_omits_samples_without_complete_scores(scatter_inputs):
    dataset, interactions, metadata = scatter_inputs
    third = interactions["third"]
    keep = third.target != 2
    interactions["third"] = replace(
        third,
        source=third.source[keep],
        target=third.target[keep],
        edge_weights=third.edge_weights[keep],
    )
    figure = pl.cell_category_interaction_scatter(
        dataset,
        interactions,
        category_key="cell_type",
        source_category="A",
        x="B",
        y="A",
        sample_metadata=metadata,
        hue="condition",
    )
    try:
        np.testing.assert_allclose(_points(figure.axes[0]), [[1, 3], [5, 3], [2, 6], [10, 6]])
    finally:
        plt.close(figure)


def test_cell_category_interaction_scatter_accepts_existing_axes(scatter_inputs):
    dataset, interactions, _ = scatter_inputs
    figure, axes = plt.subplots(1, 2)
    try:
        result = pl.cell_category_interaction_scatter(
            dataset,
            interactions,
            category_key="cell_type",
            source_category="A",
            x="B",
            y="A",
            samples="first",
            ax=axes[1],
            title="Selected sample",
        )
        assert result is figure
        assert not axes[0].collections
        np.testing.assert_allclose(_points(axes[1]), [[1, 3], [5, 3]])
        assert axes[1].get_title() == "Selected sample"
    finally:
        plt.close(figure)
