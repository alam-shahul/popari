import numpy as np
import pytest
from matplotlib import pyplot as plt

from popari import pl, tl


def test_negated_affinity_trends_preserve_colors_and_sizes_with_bwr():
    ages = np.arange(5)
    coefficients = np.array([[0.01, -0.02], [-0.02, 0.03]])
    noise = np.array([0, 0.005, -0.002, 0.008, -0.001])
    affinities = ages[:, None, None] * coefficients + noise[:, None, None]
    raw_trends = tl.matrix_trends(affinities, ages)
    negated_trends = tl.matrix_trends(-affinities, ages)
    np.testing.assert_allclose(negated_trends.correlations, -raw_trends.correlations)
    np.testing.assert_allclose(negated_trends.slopes, -raw_trends.slopes)
    raw_figure = pl.matrix_trend_dotplot(raw_trends, ["m0", "m1"], cmap="bwr_r", size_multiplier=4000)
    negated_figure = pl.matrix_trend_dotplot(negated_trends, ["m0", "m1"], cmap="bwr", size_multiplier=4000)
    try:
        raw_points = raw_figure.axes[0].collections[0]
        negated_points = negated_figure.axes[0].collections[0]
        np.testing.assert_allclose(raw_points.get_sizes(), negated_points.get_sizes())
        np.testing.assert_allclose(
            raw_points.cmap(raw_points.norm(raw_points.get_array())),
            negated_points.cmap(negated_points.norm(negated_points.get_array())),
            atol=1 / 255,
        )
    finally:
        plt.close(raw_figure)
        plt.close(negated_figure)


def test_matrix_trend_dotplot_labels_slopes_in_input_units():
    trends = tl.MatrixTrends(
        correlations=np.array([[-0.8, 0.5], [0.5, 0.9]]),
        slopes=np.array([[-0.001, 0.002], [0.002, 0.004]]),
    )
    figure = pl.matrix_trend_dotplot(
        trends,
        ["m0", "m1"],
        cmap="bwr_r",
        slope_label="Absolute slope (day⁻¹)",
    )
    try:
        axis = figure.axes[0]
        legend = axis.get_legend()
        assert legend.get_title().get_text() == "Absolute slope (day⁻¹)"
        reference_slopes = np.array([float(text.get_text()) for text in legend.get_texts()])
        assert np.all((reference_slopes >= 0.001) & (reference_slopes <= 0.004))
        points = axis.collections[0]
        assert points.get_array()[0] == pytest.approx(-0.8)
        assert points.get_array()[-1] == pytest.approx(0.9)
        negative_color = points.cmap(points.norm(-0.8))
        positive_color = points.cmap(points.norm(0.9))
        assert negative_color[0] > negative_color[2]
        assert positive_color[2] > positive_color[0]
        np.testing.assert_allclose(
            [handle.get_markersize() ** 2 for handle in legend.legend_handles],
            5 + 145 * reference_slopes / 0.004,
        )
        assert len(axis.collections) == 1
    finally:
        plt.close(figure)


def test_matrix_trend_dotplot_zero_slopes_have_one_reference():
    trends = tl.MatrixTrends(correlations=np.zeros((2, 2)), slopes=np.zeros((2, 2)))
    figure = pl.matrix_trend_dotplot(trends, ["A", "B"], slope_label="Absolute slope")
    try:
        axis = figure.axes[0]
        assert [text.get_text() for text in axis.get_legend().get_texts()] == ["0"]
        assert np.isfinite(axis.collections[0].get_sizes()).all()
        assert axis.get_legend().legend_handles[0].get_markersize() ** 2 == pytest.approx(
            axis.collections[0].get_sizes()[0],
        )
    finally:
        plt.close(figure)


def test_matrix_trend_dotplot_uses_round_reference_slopes():
    trends = tl.MatrixTrends(
        correlations=np.eye(2),
        slopes=np.array([[0.0148, 0.0295], [0.0295, 0.059037046761528676]]),
    )
    figure = pl.matrix_trend_dotplot(trends, ["m0", "m1"], slope_label="Absolute slope (day⁻¹)")
    try:
        axis = figure.axes[0]
        assert [text.get_text() for text in axis.get_legend().get_texts()] == ["0.02", "0.03", "0.04", "0.05"]
        assert axis.collections[0].get_sizes().max() == pytest.approx(150)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("size_multiplier", [1000, 8000])
def test_matrix_trend_dotplot_original_size_scale_is_shared_by_dots_and_automatic_key(size_multiplier):
    for largest_slope in [0.04, 0.059]:
        trends = tl.MatrixTrends(
            correlations=np.eye(2),
            slopes=np.array([[-0.005, 0.02], [0.02, largest_slope]]),
        )
        figure = pl.matrix_trend_dotplot(
            trends,
            ["m0", "m1"],
            slope_label="Absolute slope (day⁻¹)",
            size_multiplier=size_multiplier,
        )
        try:
            axis = figure.axes[0]
            np.testing.assert_allclose(
                axis.collections[0].get_sizes(),
                np.array([0.005, 0.02, largest_slope]) * size_multiplier,
            )
            legend = axis.get_legend()
            reference_slopes = np.array([float(text.get_text()) for text in legend.get_texts()])
            assert np.all((reference_slopes >= 0.005) & (reference_slopes <= largest_slope))
            np.testing.assert_allclose(
                [handle.get_markersize() ** 2 for handle in legend.legend_handles],
                reference_slopes * size_multiplier,
            )
        finally:
            plt.close(figure)


@pytest.mark.parametrize("size_multiplier", [-1, 0, np.nan])
def test_matrix_trend_dotplot_rejects_invalid_size_multiplier(size_multiplier):
    trends = tl.MatrixTrends(correlations=np.eye(2), slopes=np.eye(2))
    with pytest.raises(ValueError, match="size_multiplier"):
        pl.matrix_trend_dotplot(trends, ["m0", "m1"], size_multiplier=size_multiplier)


def test_matrix_trend_dotplot_retains_automatic_scientific_scale_in_legend():
    trends = tl.MatrixTrends(
        correlations=np.eye(2),
        slopes=np.array([[2e-8, 3e-8], [3e-8, 5.9e-8]]),
    )
    figure = pl.matrix_trend_dotplot(trends, ["m0", "m1"], slope_label="Absolute slope (day⁻¹)", size_multiplier=1000)
    try:
        legend = figure.axes[0].get_legend()
        assert legend.get_title().get_text() == "Absolute slope (day⁻¹)\n× 1e−8"
        reference_slopes = np.array([float(text.get_text()) for text in legend.get_texts()]) * 1e-8
        np.testing.assert_allclose(
            [handle.get_markersize() ** 2 for handle in legend.legend_handles],
            reference_slopes * 1000,
        )
    finally:
        plt.close(figure)


def test_matrix_trend_dotplot_omits_size_legend_by_default():
    trends = tl.MatrixTrends(correlations=np.eye(2), slopes=np.eye(2))
    figure = pl.matrix_trend_dotplot(trends, ["A", "B"])
    try:
        assert figure.axes[0].get_legend() is None
        assert len(figure.axes[0].collections) == 1
    finally:
        plt.close(figure)


def test_matrix_trend_dotplot_size_legend_clears_long_cell_type_labels():
    labels = ["APC", "Effector Lymphocytes", "Stroma", "Thymocytes", "cTEC", "mTEC"]
    trends = tl.MatrixTrends(correlations=np.eye(6), slopes=np.eye(6))
    with plt.rc_context({"font.size": 14}):
        figure = pl.matrix_trend_dotplot(trends, labels, slope_label="Absolute slope (day⁻¹)")
        try:
            figure.canvas.draw()
            axis = figure.axes[0]
            legend_bounds = axis.get_legend().get_window_extent()
            assert all(label.get_window_extent().y0 > legend_bounds.y1 for label in axis.get_xticklabels())
        finally:
            plt.close(figure)


def test_matrix_trend_dotplot_rotates_cells_and_labels_clockwise():
    trends = tl.MatrixTrends(
        correlations=np.array([[0.1, 0.9, 0.9], [0.2, 0.3, 0.9], [0.4, 0.5, 0.6]]),
        slopes=np.array([[0.001, 1, 1], [0.002, 0.003, 1], [0.004, 0.005, 0.006]]),
    )
    original = pl.matrix_trend_dotplot(trends, ["A", "B", "C"], size_multiplier=4000, slope_label="Slope")
    rotated = pl.matrix_trend_dotplot(
        trends,
        ["A", "B", "C"],
        size_multiplier=4000,
        slope_label="Slope",
        rotation=90,
    )
    try:
        axis = rotated.axes[0]
        original_points = original.axes[0].collections[0]
        points = axis.collections[0]
        expected_positions = np.array([[2, 0], [1, 0], [1, 1], [0, 0], [0, 1], [0, 2]])
        np.testing.assert_array_equal(points.get_offsets(), expected_positions)
        np.testing.assert_array_equal(points.get_array(), original_points.get_array())
        np.testing.assert_array_equal(points.get_sizes(), original_points.get_sizes())
        np.testing.assert_array_equal(
            points.cmap(points.norm(points.get_array())),
            original_points.cmap(original_points.norm(original_points.get_array())),
        )
        np.testing.assert_array_equal([cell.get_xy() for cell in axis.patches], expected_positions - 0.5)
        assert [tick.get_text() for tick in axis.get_xticklabels()] == ["C", "B", "A"]
        assert [tick.get_text() for tick in axis.get_yticklabels()] == ["A", "B", "C"]
        assert [text.get_text() for text in axis.get_legend().get_texts()] == [
            text.get_text() for text in original.axes[0].get_legend().get_texts()
        ]
    finally:
        plt.close(original)
        plt.close(rotated)


def test_matrix_trend_dotplot_rejects_unsupported_rotation():
    trends = tl.MatrixTrends(correlations=np.eye(2), slopes=np.eye(2))
    with pytest.raises(ValueError, match="rotation"):
        pl.matrix_trend_dotplot(trends, ["A", "B"], rotation=45)
