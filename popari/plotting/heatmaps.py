"""Heatmap plotting primitives for matrices and AnnData results."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Optional

import anndata as ad
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import cm, colormaps, patches
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.ticker import FixedLocator
from matplotlib.transforms import Affine2D
from mpl_toolkits.axisartist import floating_axes
from mpl_toolkits.axisartist.grid_finder import DictFormatter
from mpl_toolkits.axisartist.grid_finder import FixedLocator as AxisLocator
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist, squareform

from popari.plotting._samples import resolve_samples
from popari.plotting.utils import setup_squarish_axes
from popari.schema import SPATIAL_AFFINITY_FACTORS_KEY


def _matrix_data_and_labels(matrix, xticklabels=None, yticklabels=None):
    """Extract array values and axis labels from a matrix-like object."""

    if isinstance(matrix, pd.DataFrame):
        if xticklabels is None:
            xticklabels = matrix.columns
        if yticklabels is None:
            yticklabels = matrix.index
        matrix = matrix.to_numpy()

    return np.asanyarray(matrix), xticklabels, yticklabels


def _matrix_absmax(matrices):
    """Return a nonzero absolute maximum across a collection of matrices."""

    max_value = 0.0
    for matrix in matrices:
        values, _, _ = _matrix_data_and_labels(matrix)
        if np.ma.isMaskedArray(values):
            values = values.compressed()
        if values.size:
            max_value = max(max_value, float(np.nanmax(np.abs(values))))

    return max_value if max_value != 0 else 1.0


def _rotated_heatmap_axes(ax, size, xticklabels, yticklabels, skew):
    """Place the rotated coordinate system inside an existing subplot."""

    transform = Affine2D().skew_deg(skew, skew).rotate_deg(135)
    positions = np.arange(size)
    grid_helper = floating_axes.GridHelperCurveLinear(
        transform,
        extremes=(-0.5, size - 0.5, -0.5, size - 0.5),
        grid_locator1=AxisLocator(positions),
        tick_formatter1=DictFormatter(dict(zip(positions, map(str, xticklabels)))),
        grid_locator2=AxisLocator(positions),
        tick_formatter2=DictFormatter(dict(zip(positions, map(str, yticklabels)))),
    )
    rotated_ax = ax.inset_axes(
        [0, 0, 1, 1],
        axes_class=floating_axes.FloatingAxes,
        grid_helper=grid_helper,
    )
    for side in ("bottom", "right"):
        rotated_ax.axis[side].set_visible(False)
    for side in ("left", "top"):
        rotated_ax.axis[side].toggle(ticklabels=True, ticks=False)
        rotated_ax.axis[side].line.set_linewidth(0.5)
        rotated_ax.axis[side].major_ticklabels.invert_axis_direction()
    tick_size = ax.xaxis.get_tick_params().get("labelsize", plt.rcParams["xtick.labelsize"])
    rotated_ax.axis[:].major_ticklabels.set_fontsize(tick_size)

    # Keep the complete diagonal cells while cropping the unused half-diamond.
    corners = transform.transform([[-0.5, -0.5], [-0.5, size - 0.5], [size - 0.5, size - 0.5]])
    diagonal_corner = transform.transform([[0.5, -0.5]])[0]
    rotated_ax.set_xlim(corners[:, 0].min(), corners[:, 0].max())
    rotated_ax.set_ylim(
        min(diagonal_corner[1], corners[:, 1].min()),
        max(diagonal_corner[1], corners[:, 1].max()),
    )
    ax.set_axis_off()
    return rotated_ax.get_aux_axes(transform)


def matrix_heatmap(
    matrix,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    cmap: str = "bwr",
    center_zero: bool = False,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    label_values: bool = False,
    label_font_size: float | None = None,
    cell_grid: bool = True,
    cell_grid_color: str = "gray",
    cell_grid_width: float = 0.5,
    mask: np.ndarray | None = None,
    xticklabels=None,
    yticklabels=None,
    mode: str = "standard",
    skew: float = 15,
    render_mode: str = "mesh",
    return_image: bool = False,
    **imshow_kwargs,
):
    """Plot a standalone matrix-like object as a heatmap.

    ``render_mode="image"`` uses ``imshow``. ``render_mode="mesh"`` uses
    ``pcolormesh``, allowing cell borders and fills to share exact geometry.
    ``render_mode="rectangles"`` draws each matrix entry as a vector rectangle,
    which exports more reliably to PDF/Illustrator for small publication
    heatmaps. Set ``cell_grid=True`` to draw boundaries around matrix cells.
    ``mode="rotated"`` displays the lower triangle of a square matrix with
    its diagonal across the top; ``mode="standard"`` preserves the usual layout.
    Rotation also applies to heatmap panels and affinity plotting wrappers.
    In rotated mode, ``skew`` controls the symmetric shear in degrees (default
    15); larger values produce flatter triangles. It must lie strictly between
    -45 and 45. The parameter is ignored in standard mode.

    """

    values, xticklabels, yticklabels = _matrix_data_and_labels(matrix, xticklabels, yticklabels)
    if mode not in ("standard", "rotated"):
        raise ValueError("mode must be 'standard' or 'rotated'.")
    if mode == "rotated" and (values.ndim != 2 or values.shape[0] != values.shape[1]):
        raise ValueError("Rotated heatmaps require a square matrix.")
    if mode == "rotated" and not -45 < skew < 45:
        raise ValueError("skew must lie strictly between -45 and 45 degrees for rotated heatmaps.")

    # Layout and visibility do not change the color scale of the input matrix.
    if center_zero:
        max_value = _matrix_absmax([values])
        imshow_kwargs.setdefault("vmin", -max_value)
        imshow_kwargs.setdefault("vmax", max_value)

    if mode == "rotated":
        triangle_mask = np.triu(np.ones(values.shape, dtype=bool), k=1)
        mask = triangle_mask if mask is None else np.logical_or(mask, triangle_mask)
    if mask is not None:
        values = np.ma.masked_where(mask, values)

    num_rows, num_columns = values.shape
    if xticklabels is None:
        xticklabels = np.arange(num_columns)
    if yticklabels is None:
        yticklabels = np.arange(num_rows)

    dpi = imshow_kwargs.pop("dpi", 100)
    figsize = imshow_kwargs.pop("figsize", None)
    aspect = imshow_kwargs.pop("aspect", "equal")
    if ax is None:
        fig, ax = plt.subplots(dpi=dpi, figsize=figsize)
    else:
        fig = ax.get_figure()

    plot_ax = _rotated_heatmap_axes(ax, num_rows, xticklabels, yticklabels, skew) if mode == "rotated" else ax

    if render_mode == "image":
        image = plot_ax.imshow(values, cmap=cmap, interpolation="nearest", aspect=aspect, **imshow_kwargs)
    elif render_mode == "mesh":
        image = plot_ax.pcolormesh(
            np.arange(num_columns + 1) - 0.5,
            np.arange(num_rows + 1) - 0.5,
            values,
            cmap=cmap,
            shading="flat",
            edgecolors=cell_grid_color if cell_grid else "none",
            linewidth=cell_grid_width if cell_grid else 0,
            **imshow_kwargs,
        )
        if mode == "standard":
            ax.set_xlim(-0.5, num_columns - 0.5)
            ax.set_ylim(num_rows - 0.5, -0.5)
            ax.set_aspect(aspect)
    elif render_mode == "rectangles":
        norm = imshow_kwargs.pop("norm", None)
        vmin = imshow_kwargs.pop("vmin", None)
        vmax = imshow_kwargs.pop("vmax", None)
        alpha = imshow_kwargs.pop("alpha", None)
        if imshow_kwargs:
            unexpected = ", ".join(sorted(imshow_kwargs))
            raise TypeError(f"Unsupported rectangle heatmap arguments: {unexpected}")

        masked_values = np.ma.asarray(values)
        visible_values = masked_values.compressed()
        visible_values = visible_values[np.isfinite(visible_values)]
        if norm is None:
            if vmin is None:
                vmin = float(np.min(visible_values)) if visible_values.size else 0.0
            if vmax is None:
                vmax = float(np.max(visible_values)) if visible_values.size else 1.0
            norm = Normalize(vmin=vmin, vmax=vmax)

        cmap_object = colormaps[cmap] if isinstance(cmap, str) else cmap
        mask_array = np.ma.getmaskarray(masked_values)
        num_rows, num_columns = masked_values.shape
        for row in range(num_rows):
            for column in range(num_columns):
                value = masked_values[row, column]
                if mask_array[row, column] or not np.isfinite(value):
                    continue
                rectangle = patches.Rectangle(
                    (column - 0.5, row - 0.5),
                    1,
                    1,
                    facecolor=cmap_object(norm(float(value))),
                    edgecolor=cell_grid_color if cell_grid else "none",
                    linewidth=cell_grid_width if cell_grid else 0,
                    alpha=alpha,
                )
                plot_ax.add_patch(rectangle)

        if mode == "standard":
            ax.set_xlim(-0.5, num_columns - 0.5)
            ax.set_ylim(num_rows - 0.5, -0.5)
            ax.set_aspect(aspect)
        image = cm.ScalarMappable(norm=norm, cmap=cmap_object)
        image.set_array(visible_values)
    else:
        raise ValueError("render_mode must be 'image', 'mesh', or 'rectangles'.")
    if title is not None:
        ax.set_title(title)

    if mode == "standard":
        ax.set_xticks(np.arange(num_columns), xticklabels, rotation=45, ha="right")
        ax.set_yticks(np.arange(num_rows), yticklabels)
        ax.grid(False)
    if cell_grid and render_mode == "image" and mode == "standard":
        ax.set_xticks(np.arange(num_columns + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(num_rows + 1) - 0.5, minor=True)
        ax.grid(which="minor", color=cell_grid_color, linewidth=cell_grid_width)
        ax.tick_params(which="minor", bottom=False, left=False)

    if label_values:
        font_size = 8 if label_font_size is None else label_font_size
        value_mask = np.ma.getmaskarray(values)
        for (row, column), value in np.ndenumerate(np.asarray(values)):
            if not value_mask[row, column]:
                plot_ax.text(column, row, f"{value:.2g}", ha="center", va="center", fontsize=font_size)

    if colorbar:
        cbar = fig.colorbar(image, ax=ax, orientation="vertical", fraction=0.046, pad=0.04)
        if colorbar_label is not None:
            cbar.set_label(colorbar_label)

    if return_image:
        return fig, image
    return fig


def factor_matching_heatmap(
    first_embeddings,
    second_embeddings,
    *,
    first_labels=None,
    second_labels=None,
    ax: Axes | None = None,
    cmap: str = "viridis",
    colorbar: bool = True,
    **heatmap_kwargs,
):
    """Match and compare two sets of factors by observation correlation.

    Both inputs must have shape ``(num_factors, num_observations)`` and the
    same number of factors. The second factor set is reordered using a
    minimum-cost Hungarian assignment over correlation distance.

    Args:
        first_embeddings: First factor-by-observation matrix.
        second_embeddings: Second factor-by-observation matrix.
        first_labels: Labels for factors in the first matrix.
        second_labels: Labels for factors in the second matrix before matching.
        ax: Optional axis on which to draw the heatmap.
        cmap: Heatmap colormap.
        colorbar: Whether to draw a colorbar.
        **heatmap_kwargs: Additional arguments passed to :func:`matrix_heatmap`.

    Returns:
        The figure and the indices that reorder the second factor set.

    """

    first_embeddings = np.asarray(first_embeddings)
    second_embeddings = np.asarray(second_embeddings)
    if first_embeddings.ndim != 2 or second_embeddings.ndim != 2:
        raise ValueError("Factor embeddings must be two-dimensional matrices.")
    if first_embeddings.shape != second_embeddings.shape:
        raise ValueError("Factor embedding matrices must have the same shape.")

    correlation_distance = cdist(first_embeddings, second_embeddings, metric="correlation")
    if not np.isfinite(correlation_distance).all():
        raise ValueError("Factor correlations are undefined for constant or non-finite embeddings.")

    first_order, second_order = linear_sum_assignment(correlation_distance)
    expected_first_order = np.arange(first_embeddings.shape[0])
    if not np.array_equal(first_order, expected_first_order):
        raise RuntimeError("Hungarian assignment did not cover every factor in the first matrix.")

    if first_labels is None:
        first_labels = [f"factor_{index}" for index in expected_first_order]
    if second_labels is None:
        second_labels = [f"factor_{index}" for index in range(second_embeddings.shape[0])]
    if len(first_labels) != first_embeddings.shape[0] or len(second_labels) != second_embeddings.shape[0]:
        raise ValueError("Factor label counts must match the number of factors.")

    correlation = 1 - correlation_distance[:, second_order]
    figure = matrix_heatmap(
        correlation,
        ax=ax,
        cmap=cmap,
        colorbar=colorbar,
        colorbar_label="Pearson correlation",
        xticklabels=np.asarray(second_labels)[second_order],
        yticklabels=first_labels,
        **heatmap_kwargs,
    )
    plot_ax = figure.axes[0] if ax is None else ax
    plot_ax.set(xlabel="Matched second factor", ylabel="First factor")
    return figure, second_order


def sample_to_sample_matrix_distance_heatmap(
    matrices: Mapping[str, np.ndarray],
    *,
    metric: str | Callable = "correlation",
    linkage_method: str = "ward",
):
    """Cluster samples by distances between flattened matrices.

    The defaults preserve the original visualization, which uses Ward linkage
    over correlation distances as a heuristic clustering of sample-level
    matrix patterns. For non-Euclidean metrics, ``"average"`` or ``"complete"``
    linkage generally has a clearer mathematical interpretation than Ward
    linkage.

    Args:
        matrices: Mapping from sample names to equally shaped matrices.
        metric: Distance metric accepted by :func:`scipy.spatial.distance.pdist`,
            or a callable distance function.
        linkage_method: Linkage method accepted by
            :func:`scipy.cluster.hierarchy.linkage`.

    Returns:
        The figure and the dictionary returned by
        :func:`scipy.cluster.hierarchy.dendrogram`.

    """

    sample_names = tuple(matrices)
    num_samples = len(sample_names)
    features = [np.asarray(matrices[sample]).flatten() for sample in sample_names]
    distances = pdist(features, metric=metric)
    distance_matrix = squareform(distances)

    linkage_matrix = linkage(distances, method=linkage_method)
    sample_order = leaves_list(linkage_matrix)
    reordered_distance_matrix = distance_matrix[sample_order][:, sample_order]

    mask = np.zeros((num_samples, num_samples))
    mask[np.triu_indices(num_samples)] = 1.0
    mask[np.diag_indices(num_samples)] = 0
    reordered_distance_matrix = np.ma.masked_where(mask, reordered_distance_matrix)

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_axes([0.3, 0.16, 0.6, 0.6])
    dendrogram_ax = fig.add_axes([0.3, 0.1, 0.6, 0.05])
    colorbar_ax = fig.add_axes([0.95, 0.16, 0.01, 0.6])

    image = ax.imshow(reordered_distance_matrix, cmap="magma_r")
    dendrogram_result = dendrogram(
        linkage_matrix,
        orientation="bottom",
        labels=sample_names,
        ax=dendrogram_ax,
        color_threshold=0.65,
    )

    ordered_names = [sample_names[index] for index in sample_order]
    ax.set_yticks(np.arange(num_samples), ordered_names)
    ax.set_xticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    dendrogram_ax.axis("off")
    colorbar_ax.grid(False)
    fig.colorbar(image, cax=colorbar_ax)

    return fig, dendrogram_result


def category_marker_heatmap(
    scores: pd.DataFrame,
    *,
    ax: Axes | None = None,
    center_zero: bool = True,
    **heatmap_kwargs,
):
    """Plot a marker-by-category score matrix.

    Args:
        scores: Matrix returned by
            :func:`popari.tl.compute_category_marker_scores`.
        ax: Existing axis on which to draw.
        center_zero: Whether to use symmetric color limits around zero.
        **heatmap_kwargs: Additional arguments for
            :func:`matrix_heatmap`.

    Returns:
        Figure containing the heatmap.

    """

    expected_index_names = ["marker_category", "gene"]
    if not isinstance(scores.index, pd.MultiIndex) or list(scores.index.names) != expected_index_names:
        raise ValueError(f"scores must have index levels {expected_index_names}.")
    if scores.columns.nlevels not in (1, 2):
        raise ValueError("scores must have category columns or (category, dataset) columns.")

    heatmap_kwargs.setdefault("cmap", "bwr")
    heatmap_kwargs.setdefault("colorbar", True)
    heatmap_kwargs.setdefault("cell_grid", False)
    heatmap_kwargs.setdefault("aspect", scores.shape[1] / scores.shape[0])
    figure = matrix_heatmap(
        scores,
        ax=ax,
        center_zero=center_zero,
        xticklabels=[""] * scores.shape[1],
        yticklabels=[""] * scores.shape[0],
        **heatmap_kwargs,
    )
    ax = figure.axes[0] if ax is None else ax

    marker_categories = scores.index.get_level_values("marker_category")
    ordered_marker_categories = list(dict.fromkeys(marker_categories))
    marker_counts = np.array([(marker_categories == category).sum() for category in ordered_marker_categories])
    marker_bounds = np.insert(marker_counts, 0, 0).cumsum() - 0.5
    marker_centers = (marker_bounds[:-1] + marker_bounds[1:]) / 2
    marker_labels = [
        f"{category} - {', '.join(scores.loc[category].index.astype(str))}" for category in ordered_marker_categories
    ]
    ax.set_yticks(marker_centers, marker_labels)
    ax.yaxis.set_minor_locator(FixedLocator(marker_bounds))
    ax.tick_params(axis="y", which="major", length=0)
    ax.tick_params(axis="y", which="minor", length=15)

    categories = scores.columns.get_level_values(0)
    ordered_categories = list(dict.fromkeys(categories))
    category_widths = np.array([(categories == category).sum() for category in ordered_categories])
    category_bounds = np.insert(category_widths, 0, 0).cumsum() - 0.5
    ax.set_xticks([])
    ax.xaxis.set_minor_locator(FixedLocator(category_bounds))
    return figure


def matrix_heatmap_panel(
    matrices,
    *,
    axes: Sequence[Axes] | None = None,
    titles: Sequence[str] | None = None,
    shared_scale: bool = True,
    center_zero: bool = False,
    colorbar: str | bool = "shared",
    colorbar_label: str | None = None,
    figsize=None,
    dpi: int = 100,
    sharex: bool = True,
    sharey: bool = True,
    **heatmap_kwargs,
):
    """Plot a collection of matrix-like objects as a heatmap panel."""

    if isinstance(matrices, Mapping):
        titles = list(matrices) if titles is None else titles
        matrices = list(matrices.values())
    else:
        matrices = list(matrices)

    if axes is None:
        subplots_kwargs = {"dpi": dpi, "sharex": sharex, "sharey": sharey}
        if figsize is not None:
            subplots_kwargs["figsize"] = figsize
        fig, axes = setup_squarish_axes(len(matrices), **subplots_kwargs)
    else:
        axes = np.asarray(axes)
        fig = axes.flat[0].get_figure()

    if titles is None:
        titles = [None] * len(matrices)

    panel_kwargs = dict(heatmap_kwargs)
    if shared_scale:
        if center_zero:
            max_value = _matrix_absmax(matrices)
            panel_kwargs.setdefault("vmin", -max_value)
            panel_kwargs.setdefault("vmax", max_value)
        elif "vmin" not in panel_kwargs and "vmax" not in panel_kwargs:
            values = [_matrix_data_and_labels(matrix)[0] for matrix in matrices]
            panel_kwargs["vmin"] = min(float(np.nanmin(value)) for value in values if value.size)
            panel_kwargs["vmax"] = max(float(np.nanmax(value)) for value in values if value.size)

    images = []
    per_axis_colorbar = colorbar == "each" or colorbar is True
    for index, ax in enumerate(axes.flat):
        if index >= len(matrices):
            ax.set_visible(False)
            continue

        _, image = matrix_heatmap(
            matrices[index],
            ax=ax,
            title=titles[index],
            center_zero=center_zero and not shared_scale,
            colorbar=per_axis_colorbar,
            colorbar_label=colorbar_label,
            return_image=True,
            **panel_kwargs,
        )
        images.append(image)

    if colorbar == "shared" and images:
        cbar = fig.colorbar(images[-1], ax=axes.ravel().tolist(), orientation="vertical", shrink=0.8)
        if colorbar_label is not None:
            cbar.set_label(colorbar_label)

    return fig


def multireplicate_heatmap(
    adata: ad.AnnData,
    *,
    samples: str | Sequence[str] | None = None,
    title_font_size: int | None = None,
    axes: Sequence[Axes] | None = None,
    obsm: str | None = None,
    obsp: str | None = None,
    uns: str | None = None,
    label_values: bool = False,
    label_font_size: int = None,
    nested: bool | None = None,
    mask: np.ndarray | None = None,
    **heatmap_kwargs,
):
    r"""Plot sample-specific 2D heatmap data from a unified AnnData.

    Exactly one of ``obsm``, ``obsp``, or ``uns`` must be provided.

    Args:
        adata: Unified multisample AnnData object.
        samples: Sample names to plot. By default, plot every sample.
        axes: A predefined set of matplotlib axes to plot on.
        obsm: Key in ``obsm`` containing an observation-by-feature matrix.
        obsp: Key in ``obsp`` containing an observation-by-observation matrix.
        uns: Key in ``uns`` containing either a sample-keyed mapping or one matrix.
        nested: Whether ``uns`` contains a matrix for each sample. By default,
            infer this from whether the stored value is a mapping.
        **heatmap_kwargs: Arguments passed to :func:`matrix_heatmap_panel`.

    """

    provided_locations = [key is not None for key in (obsm, obsp, uns)]
    if sum(provided_locations) != 1:
        raise ValueError("Exactly one of obsm, obsp, or uns must be provided.")
    sample_axis, selected_samples = resolve_samples(
        adata,
        samples=samples,
    )
    cmap = heatmap_kwargs.pop("cmap", "hot")

    matrices = {}
    for sample in selected_samples:
        sample_indices = sample_axis.indices(sample)
        if obsm:
            image = np.asarray(adata.obsm[obsm])[sample_indices]
        elif obsp:
            image = adata.obsp[obsp][sample_indices][:, sample_indices]
            if hasattr(image, "toarray"):
                image = image.toarray()
        elif uns:
            image = adata.uns[uns]

        if uns and (isinstance(image, Mapping) if nested is None else nested):
            image = image[sample]
        if mask is not None:
            image = np.ma.masked_where(mask, image)

        matrices[sample] = image

    fig = matrix_heatmap_panel(
        matrices,
        axes=axes,
        cmap=cmap,
        shared_scale=False,
        colorbar="each",
        label_values=label_values,
        label_font_size=label_font_size,
        **heatmap_kwargs,
    )

    if title_font_size is not None:
        for ax in fig.axes:
            if ax.images:
                ax.title.set_fontsize(title_font_size)

    return fig


def spatial_affinity_heatmap(
    adata: ad.AnnData,
    *,
    samples: str | Sequence[str] | None = None,
    spatial_affinity_key: str | None = "Sigma_x_inv",
    axes: Sequence[Axes] | None = None,
    metagene_order: Sequence[int] | None = None,
    **heatmap_kwargs,
):
    r"""Plot sample-specific spatial-affinity matrices.

    Args:
        adata: Unified multisample AnnData containing spatial-affinity matrices.
        samples: Sample names to plot. By default, plot every sample.
        axes: A predefined set of matplotlib axes to plot on.
        metagene_order: Optional permutation or subset of metagene indices.
        **heatmap_kwargs: Arguments passed to :func:`matrix_heatmap_panel`.
            Use ``mode="rotated"`` for triangular matrices with horizontal diagonals.

    """

    _, selected_samples = resolve_samples(
        adata,
        samples=samples,
    )
    cmap = heatmap_kwargs.pop("cmap") if "cmap" in heatmap_kwargs else "bwr"
    spatial_affinities = np.asarray(
        [adata.uns[spatial_affinity_key][sample] for sample in selected_samples],
    )

    _, K, _ = spatial_affinities.shape

    if metagene_order is not None:
        metagene_order = np.asarray(metagene_order)
    else:
        metagene_order = np.arange(K)

    metagene_labels = [f"m{k}" for k in metagene_order]
    matrices = {}
    for sample in selected_samples:
        spatial_affinity = adata.uns[spatial_affinity_key][sample]
        matrices[sample] = pd.DataFrame(
            spatial_affinity[metagene_order][:, metagene_order],
            index=metagene_labels,
            columns=metagene_labels,
        )

    fig = matrix_heatmap_panel(
        matrices,
        axes=axes,
        cmap=cmap,
        center_zero=True,
        shared_scale=True,
        colorbar="shared",
        sharex=True,
        sharey=True,
        **heatmap_kwargs,
    )

    for ax in fig.axes:
        if ax.images:
            ax.set_xticklabels(metagene_labels, fontsize="x-small", rotation=90)
            ax.set_yticklabels(metagene_labels, fontsize="x-small")

    return fig


def spatial_affinity_factor_heatmap(
    adata: ad.AnnData,
    *,
    component: str = "A",
    samples: str | Sequence[str] | None = None,
    factor_key: str = SPATIAL_AFFINITY_FACTORS_KEY,
    axes: Axes | Sequence[Axes] | None = None,
    **heatmap_kwargs,
):
    """Plot the factors underlying factorized spatial affinities.

    ``component="A"`` plots the shared row-stochastic spatial factors over
    metagenes. ``component="B"`` plots sample-specific symmetric interactions
    between those factors.

    Args:
        adata: Unified multisample AnnData containing materialized factorized
            spatial affinities.
        component: Factor to plot, either ``"A"`` or ``"B"``.
        samples: Samples whose ``B`` matrices should be plotted. This is not
            applicable to shared ``A``.
        factor_key: Key in ``adata.uns`` containing the ``A`` and ``B`` factors.
        axes: One existing axis for shared ``A`` or sample-faceted axes for ``B``.
        **heatmap_kwargs: Arguments passed to the corresponding heatmap helper.

    """

    component = component.upper()
    if component not in {"A", "B"}:
        raise ValueError("component must be either 'A' or 'B'.")
    if factor_key not in adata.uns:
        raise KeyError(
            f"`adata.uns[{factor_key!r}]` is missing; materialize results from a factorized Popari model first.",
        )

    factors = adata.uns[factor_key]
    if component == "A":
        if samples is not None:
            raise ValueError("samples is only applicable when component='B'.")
        if axes is not None and not isinstance(axes, Axes):
            axes = np.asarray(axes).flat[0]
        transform = np.asarray(factors["A"])
        if transform.ndim != 2:
            raise ValueError("Shared A must be a two-dimensional matrix.")
        factor_labels = [f"s{index}" for index in range(transform.shape[0])]
        metagene_labels = [f"m{index}" for index in range(transform.shape[1])]
        heatmap_kwargs.setdefault("cmap", "Reds")
        heatmap_kwargs.setdefault("vmin", 0)
        heatmap_kwargs.setdefault("vmax", 1)
        heatmap_kwargs.setdefault("colorbar_label", "Weight")
        heatmap_kwargs.setdefault("title", "Shared spatial-factor composition A")
        return matrix_heatmap(
            pd.DataFrame(transform, index=factor_labels, columns=metagene_labels),
            ax=axes,
            **heatmap_kwargs,
        )

    _, selected_samples = resolve_samples(adata, samples=samples)
    interactions = factors["B"]
    matrices = {}
    for sample in selected_samples:
        if sample not in interactions:
            raise KeyError(f"`adata.uns[{factor_key!r}]['B']` has no matrix for sample {sample!r}.")
        interaction = np.asarray(interactions[sample])
        if interaction.ndim != 2 or interaction.shape[0] != interaction.shape[1]:
            raise ValueError(f"B for sample {sample!r} must be a square matrix.")
        labels = [f"s{index}" for index in range(len(interaction))]
        matrices[sample] = pd.DataFrame(interaction, index=labels, columns=labels)
    heatmap_kwargs.setdefault("cmap", "bwr")
    heatmap_kwargs.setdefault("center_zero", True)
    heatmap_kwargs.setdefault("shared_scale", True)
    heatmap_kwargs.setdefault("colorbar", "shared")
    heatmap_kwargs.setdefault("colorbar_label", "Interaction")
    return matrix_heatmap_panel(matrices, axes=axes, **heatmap_kwargs)


def multigroup_heatmap(
    adata: ad.AnnData,
    groups: dict,
    title_font_size: int | None = None,
    axes: Sequence[Axes] | None = None,
    key: str | None = None,
    label_values: bool = False,
    label_font_size: int = None,
    **heatmap_kwargs,
):
    r"""Plot one stored matrix for each differential group.

    Args:
        adata: Unified AnnData containing group-keyed matrices in ``uns[key]``.
        groups: Mapping from group names to their member samples.
        axes: A predefined set of matplotlib axes to plot on.
        key: Key in ``uns`` containing matrices keyed by group name.
        **heatmap_kwargs: Arguments passed to Matplotlib's image plot.

    """

    if key is None:
        raise ValueError("key must identify a group-keyed mapping in adata.uns.")
    sharex = True if "sharex" not in heatmap_kwargs else heatmap_kwargs.pop("sharex", True)
    sharey = True if "sharey" not in heatmap_kwargs else heatmap_kwargs.pop("sharey", True)

    fig = None
    if axes is None:
        fig, axes = setup_squarish_axes(len(groups), sharex=sharex, sharey=sharey)
    else:
        axes = np.asarray(axes, dtype=object)
        fig = axes.flat[0].get_figure()

    aspect = heatmap_kwargs.pop("aspect", 0.05)
    cmap = heatmap_kwargs.pop("cmap", "hot")

    for group_index, (ax, group_name) in enumerate(zip(axes.flat, groups)):
        if group_index > len(groups):
            ax.set_visible(False)
            continue

        image = adata.uns[key][group_name]

        im = ax.imshow(image, cmap=cmap, interpolation="nearest", aspect=aspect, **heatmap_kwargs)
        if title_font_size is not None:
            ax.set_title(group_name, fontsize=title_font_size)
        if label_values:
            truncated_image = image.astype(int)
            for (j, i), label in np.ndenumerate(truncated_image):
                ax.text(i, j, label, ha="center", va="center", fontsize=label_font_size)

        fig.colorbar(im, ax=ax, orientation="vertical")

    return fig


def confusion_matrix(
    dataset: ad.AnnData,
    labels: str,
    ax=None,
    confusion_matrix_key: str = "confusion_matrix",
):
    """Plot a confusion matrix stored on a unified AnnData object."""

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    ordered_labels = sorted(dataset.obs[labels].unique())
    sns.heatmap(
        dataset.uns[confusion_matrix_key],
        xticklabels=ordered_labels,
        yticklabels=ordered_labels,
        annot=True,
        ax=ax,
        fmt="3d",
    )
    return fig, ax
