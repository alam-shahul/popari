"""Rotated affinity plots must preserve values, labels, and subplot layout."""

import io
import xml.etree.ElementTree as ET

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.collections import QuadMesh

from popari import pl


def _meshes(figure, size):
    axes = list(figure.axes)
    for ax in axes:
        axes.extend(ax.child_axes)
        axes.extend(getattr(ax, "parasites", []))
    return [
        artist
        for ax in axes
        for artist in ax.collections
        if isinstance(artist, QuadMesh) and artist.get_array().shape == (size, size)
    ]


def _svg_labels(figure):
    output = io.StringIO()
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        figure.savefig(output, format="svg", bbox_inches="tight")
    root = ET.fromstring(output.getvalue())
    return [element.text for element in root.findall(".//{http://www.w3.org/2000/svg}text")]


def _affinity_dataset():
    dataset = ad.AnnData(
        X=np.zeros((2, 3)),
        obs=pd.DataFrame({"batch": pd.Categorical(["a", "b"])}, index=["a_0", "b_0"]),
    )
    dataset.uns["M"] = np.eye(3)
    dataset.uns["Sigma_x_inv"] = {
        "a": np.array([[1.0, 2.0, 3.0], [2.0, -4.0, 5.0], [3.0, 5.0, 6.0]]),
        "b": np.array([[2.0, -1.0, 4.0], [-1.0, 5.0, 7.0], [4.0, 7.0, 8.0]]),
    }
    return dataset


@pytest.mark.parametrize("render_mode", ["mesh", "image", "rectangles"])
@pytest.mark.parametrize("skew", [0, 15, 25])
def test_rotated_heatmap_preserves_masked_values_and_scale(render_mode, skew):
    data = np.array([[1.0, 90.0, 80.0], [-2.0, 3.0, 70.0], [4.0, -5.0, 6.0]])
    matrix = np.ma.array(data, mask=np.zeros((3, 3), dtype=bool))
    matrix.mask[1, 0] = True
    original = matrix.copy()
    mask = np.zeros((3, 3), dtype=bool)
    mask[2, 0] = True
    expected_mask = np.triu(np.ones((3, 3), dtype=bool), k=1) | matrix.mask | mask
    figure, artist = pl.matrix_heatmap(
        matrix,
        mode="rotated",
        skew=skew,
        render_mode=render_mode,
        mask=mask,
        center_zero=True,
        label_values=True,
        colorbar=False,
        return_image=True,
    )
    try:
        figure.canvas.draw()
        if render_mode == "rectangles":
            np.testing.assert_array_equal(artist.get_array(), data[~expected_mask])
            plot_ax = figure.axes[0].child_axes[0].parasites[0]
            assert len(plot_ax.patches) == (~expected_mask).sum()
        else:
            np.testing.assert_array_equal(artist.get_array().data, data)
            np.testing.assert_array_equal(np.ma.getmaskarray(artist.get_array()), expected_mask)
            plot_ax = artist.axes
        diagonal = plot_ax.transData.transform(np.column_stack([np.arange(3), np.arange(3)]))
        np.testing.assert_allclose(diagonal[:, 1], diagonal[0, 1])
        assert np.all(np.diff(diagonal[:, 0]) < 0)
        assert plot_ax.transData.transform([[0, 2]])[0, 1] < diagonal[0, 1]
        edge = np.diff(plot_ax.transData.transform([[0, 0], [0, 1]]), axis=0)[0]
        np.testing.assert_allclose(np.degrees(np.arctan2(abs(edge[1]), abs(edge[0]))), 45 - skew)
        assert len(plot_ax.texts) == (~expected_mask).sum()
        assert artist.get_clim() == (-90.0, 90.0)
        np.testing.assert_array_equal(matrix.data, original.data)
        np.testing.assert_array_equal(matrix.mask, original.mask)
        assert not np.any(np.diag(expected_mask))
        if render_mode == "mesh":
            output = io.BytesIO()
            figure.savefig(output, format="pdf", bbox_inches="tight")
            assert output.getvalue().startswith(b"%PDF-")
    finally:
        plt.close(figure)


@pytest.mark.parametrize("existing_axes", [False, True])
def test_rotated_panel_exports_labels_with_shared_colorbar(existing_axes):
    matrices = {
        name: pd.DataFrame(np.eye(3) * scale, index=["r0", "r1", "r2"], columns=["c0", "c1", "c2"])
        for name, scale in (("first", 2.0), ("second", 5.0))
    }
    if existing_axes:
        figure, axes = plt.subplots(1, 2, figsize=(8, 4), dpi=120)
        original_positions = [ax.get_position().bounds for ax in axes]
    else:
        figure, axes = None, None
    try:
        result = pl.matrix_heatmap_panel(
            matrices,
            mode="rotated",
            skew=25,
            axes=axes,
            center_zero=True,
            figsize=(8, 4),
            dpi=120,
        )
        if existing_axes:
            assert result is figure
            assert all(result.axes[index] is ax for index, ax in enumerate(axes))
            assert all(ax.get_position().width < position[2] for ax, position in zip(axes, original_positions))
        figure = result
        figure.canvas.draw()
        assert len(figure.axes) == 3
        np.testing.assert_allclose(figure.get_size_inches(), (8, 4))
        assert figure.dpi == 120
        assert [ax.get_title() for ax in figure.axes[:2]] == ["first", "second"]
        meshes = _meshes(figure, 3)
        assert len(meshes) == 2
        assert all(mesh.get_clim() == (-5.0, 5.0) for mesh in meshes)
        for mesh in meshes:
            edge = np.diff(mesh.axes.transData.transform([[0, 0], [0, 1]]), axis=0)[0]
            np.testing.assert_allclose(np.degrees(np.arctan2(abs(edge[1]), abs(edge[0]))), 20)
        labels = _svg_labels(figure)
        for label in ("r0", "r1", "r2", "c0", "c1", "c2"):
            assert labels.count(label) == 2
    finally:
        if figure is not None:
            plt.close(figure)


def test_spatial_affinity_heatmap_forwards_rotated_mode_and_metagene_order():
    dataset = _affinity_dataset()
    figure = pl.spatial_affinity_heatmap(
        dataset,
        samples=["b", "a"],
        metagene_order=[2, 0],
        mode="rotated",
        skew=25,
        figsize=(8, 3),
    )
    try:
        figure.canvas.draw()
        meshes = _meshes(figure, 2)
        assert len(meshes) == 2
        for sample, mesh in zip(("b", "a"), meshes):
            expected = dataset.uns["Sigma_x_inv"][sample][np.ix_([2, 0], [2, 0])]
            np.testing.assert_array_equal(mesh.get_array().data, expected)
            np.testing.assert_array_equal(np.ma.getmaskarray(mesh.get_array()), [[False, True], [False, False]])
            edge = np.diff(mesh.axes.transData.transform([[0, 0], [0, 1]]), axis=0)[0]
            np.testing.assert_allclose(np.degrees(np.arctan2(abs(edge[1]), abs(edge[0]))), 20)
        labels = _svg_labels(figure)
        assert "m0" in labels and "m2" in labels
        assert "m1" not in labels
        assert [ax.get_title() for ax in figure.axes[:2]] == ["b", "a"]
    finally:
        plt.close(figure)


def test_affinity_difference_rotation_preserves_contrast_and_supplied_axis():
    dataset = _affinity_dataset()
    original = {sample: matrix.copy() for sample, matrix in dataset.uns["Sigma_x_inv"].items()}
    dataset.uns["Sigma_x_inv"]["b"][0, 2] = 50.0
    original["b"][0, 2] = 50.0
    standard, standard_artist = pl.matrix_heatmap(
        original["b"] - original["a"],
        center_zero=True,
        cmap="bwr_r",
        return_image=True,
    )
    figure, axes = plt.subplots(1, 2)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    try:
        result = pl.affinity_difference(dataset, "b", "a", mode="rotated", skew=25, ax=axes[1])
        assert result is figure
        figure.canvas.draw()
        assert not axes[0].child_axes
        (mesh,) = _meshes(figure, 3)
        np.testing.assert_array_equal(mesh.get_array().data, original["b"] - original["a"])
        np.testing.assert_array_equal(np.ma.getmaskarray(mesh.get_array()), np.triu(np.ones((3, 3)), k=1))
        assert mesh.get_clim() == standard_artist.get_clim()
        assert mesh.cmap.name == standard_artist.cmap.name
        edge = np.diff(mesh.axes.transData.transform([[0, 0], [0, 1]]), axis=0)[0]
        np.testing.assert_allclose(np.degrees(np.arctan2(abs(edge[1]), abs(edge[0]))), 20)
        assert axes[1].get_title() == "b - a"
        for sample in original:
            np.testing.assert_array_equal(dataset.uns["Sigma_x_inv"][sample], original[sample])
    finally:
        plt.close(figure)
        plt.close(standard)


@pytest.mark.parametrize("nested_labels", [False, True])
def test_pretty_spatial_affinities_uses_current_mesh_renderer(nested_labels):
    dataset = _affinity_dataset()
    labels = {0: "program_a", 1: "program_b", 2: "program_c"}
    dataset.uns["metagene_labels"] = {sample: labels for sample in ("a", "b")} if nested_labels else labels
    figure = pl.pretty_spatial_affinities(dataset)
    try:
        assert figure.dpi == 1200
        figure.set_dpi(100)
        figure.canvas.draw()
        assert len(figure.axes) == 2  # No temporary or leftover colorbars.
        meshes = _meshes(figure, 3)
        assert len(meshes) == 2
        assert all(mesh.get_clim() == (-10.0, 10.0) for mesh in meshes)
        exported_labels = _svg_labels(figure)
        assert all(exported_labels.count(label) == 4 for label in labels.values())
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    ("matrix", "mode", "message"),
    [(np.eye(2), "unknown", "mode must be"), (np.zeros((2, 3)), "rotated", "square matrix")],
)
def test_rotated_heatmap_rejects_unsupported_inputs(matrix, mode, message):
    with pytest.raises(ValueError, match=message):
        pl.matrix_heatmap(matrix, mode=mode)


@pytest.mark.parametrize("skew", [-45, 45, 90, np.nan, np.inf])
def test_rotated_heatmap_rejects_degenerate_skew(skew):
    with pytest.raises(ValueError, match="skew must lie strictly between -45 and 45"):
        pl.matrix_heatmap(np.eye(2), mode="rotated", skew=skew)
