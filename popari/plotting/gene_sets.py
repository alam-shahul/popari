"""Plots for gene-set analysis results."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from textwrap import fill
from typing import Literal, Optional

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from upsetplot import from_contents, plot

from popari.analysis.gene_sets import compute_gene_set_auroc, order_columns_by_best_row
from popari.plotting.heatmaps import matrix_heatmap


def enrichment_barplot(
    results: pd.DataFrame,
    *,
    column: str = "Adjusted P-value",
    group: str | None = "Gene_set",
    title: str = "",
    cutoff: float = 0.05,
    top_term: int = 10,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    cmap: str = "magma",
    norm: Normalize | None = None,
    orientation: Literal["horizontal", "vertical"] = "horizontal",
    line_length: int = 30,
) -> Figure:
    """Plot significant enrichment terms as faceted bars.

    Args:
        results: Result table returned by :func:`popari.tl.run_enrichr`.
        column: Adjusted p-value column used to rank terms.
        group: Optional result column used to create panels.
        title: Plot title.
        cutoff: Maximum value of ``column`` to display.
        top_term: Maximum number of terms to display per group.
        ax: Existing axes for an ungrouped or single-group plot.
        figsize: Figure size. By default, scale it to the number of panels.
        cmap: Colormap encoding the overlap ratio.
        norm: Matplotlib color normalization. ``Normalize()`` scales colors to
            the displayed values. By default, overlap ratios use a 0--1 scale.
        orientation: Bar direction. Vertical bars have rotated term labels.
        line_length: Maximum wrapped GO-term label width.

    Returns:
        Figure containing the enrichment bar plot.

    Raises:
        ValueError: If no terms pass ``cutoff``, required columns are absent,
            orientation is invalid, or one axes is supplied for multiple groups.

    """

    if orientation not in {"horizontal", "vertical"}:
        raise ValueError("orientation must be 'horizontal' or 'vertical'.")
    if results.empty:
        raise ValueError("results must contain at least one enrichment term.")
    required_columns = {"Term", column}
    if group is not None:
        required_columns.add(group)
    missing_columns = required_columns - set(results.columns)
    if missing_columns:
        raise ValueError(f"results is missing required columns: {sorted(missing_columns)}.")

    significant = results.loc[results[column] <= cutoff].copy()
    if significant.empty:
        raise ValueError(f"No enrichment terms pass the cutoff of {cutoff}.")

    significant["negative_log_pvalue"] = -np.log(significant[column].clip(lower=np.finfo(float).tiny))
    if "Overlap Ratio" in significant:
        color_values = pd.to_numeric(significant["Overlap Ratio"])
        colorbar_label = "Gene overlap ratio"
        normalization = Normalize(vmin=0, vmax=1)
    elif "Overlap" in significant:
        overlap = significant["Overlap"].str.split("/", expand=True).astype(float)
        color_values = overlap[0] / overlap[1]
        colorbar_label = "Gene overlap ratio"
        normalization = Normalize(vmin=0, vmax=1)
    elif "Odds Ratio" in significant:
        color_values = pd.to_numeric(significant["Odds Ratio"])
        colorbar_label = "Odds ratio"
        normalization = Normalize(vmin=color_values.min(), vmax=color_values.max())
    else:
        color_values = pd.Series(1.0, index=significant.index)
        colorbar_label = None
        normalization = Normalize(vmin=0, vmax=1)
    significant["_color_value"] = color_values

    grouped_results = (
        [("Enrichment", significant)] if group is None else list(significant.groupby(group, sort=False, observed=True))
    )
    grouped_results = [
        (name, group_results.nsmallest(top_term, column).iloc[::-1]) for name, group_results in grouped_results
    ]
    if ax is not None and len(grouped_results) != 1:
        raise ValueError("ax can only be supplied for an ungrouped or single-group plot.")

    if ax is None:
        if figsize is None:
            figsize = (4 * len(grouped_results), max(3, 0.45 * top_term + 1.5))
        figure, axes = plt.subplots(
            1,
            len(grouped_results),
            figsize=figsize,
            squeeze=False,
            layout="constrained",
        )
        axes = axes.ravel()
    else:
        figure = ax.figure
        axes = np.asarray([ax])

    if norm is not None:
        normalization = norm
        normalization.autoscale_None(
            np.concatenate([plotted["_color_value"].to_numpy() for _, plotted in grouped_results]),
        )
    mapper = ScalarMappable(norm=normalization, cmap=colormaps[cmap])
    significance_threshold = -np.log(cutoff)

    # Expand constant color limits before assigning the bar colors.
    if colorbar_label is not None:
        figure.colorbar(
            mapper,
            ax=axes.tolist(),
            label=colorbar_label,
            fraction=0.04,
            pad=0.04,
        )

    for axis, (group_name, plotted) in zip(axes, grouped_results):
        positions = np.arange(len(plotted))
        labels = [fill(term, line_length) for term in plotted["Term"]]
        colors = mapper.to_rgba(plotted["_color_value"])
        if orientation == "horizontal":
            axis.barh(positions, plotted["negative_log_pvalue"], color=colors)
            axis.axvline(significance_threshold, color="red", linestyle="--", linewidth=1)
            axis.set_yticks(positions, labels)
            axis.set_xlabel(r"$-\log(\mathrm{adjusted}\ p)$")
            axis.set_ylabel("")
            axis.yaxis.grid(False)
        else:
            axis.bar(positions, plotted["negative_log_pvalue"], color=colors)
            axis.axhline(significance_threshold, color="red", linestyle="--", linewidth=1)
            axis.set_xticks(positions, labels, rotation=90)
            axis.set_ylabel(r"$-\log(\mathrm{adjusted}\ p)$")
            axis.set_xlabel("")
            axis.xaxis.grid(False)
        axis.set_title(str(group_name))
    if title:
        figure.suptitle(title)
    return figure


def enrichment_dotplot(
    results: pd.DataFrame,
    *,
    column: str = "Adjusted P-value",
    x: str | None = "Gene_set",
    y: str = "Term",
    title: str = "",
    cutoff: float = 0.05,
    top_term: int = 5,
    size: float = 2,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (3, 5),
    cmap: str = "viridis_r",
    xticklabels_rot: float | None = 45,
    yticklabels_rot: float | None = None,
    marker: str = "o",
    show_ring: bool = True,
) -> Figure:
    """Plot an Enrichr result table as a dot plot.

    Args:
        results: Result table returned by :func:`popari.tl.run_enrichr`.
        column: Enrichment statistic used to rank and size terms.
        x: Result column displayed along the x-axis.
        y: Result column displayed along the y-axis.
        title: Plot title.
        cutoff: Maximum value of ``column`` to display.
        top_term: Maximum number of terms to display.
        size: Dot-size scaling factor.
        ax: Existing axes. By default, create new axes.
        figsize: Figure size used when creating axes.
        cmap: Dot colormap.
        xticklabels_rot: Rotation of x-axis labels.
        yticklabels_rot: Rotation of y-axis labels.
        marker: Dot marker.
        show_ring: Whether to draw rings around dots.

    Returns:
        Figure containing the enrichment dot plot.

    Raises:
        ValueError: If ``results`` is empty.

    """

    if results.empty:
        raise ValueError("results must contain at least one enrichment term.")

    from gseapy import dotplot

    ax = dotplot(
        results,
        column=column,
        x=x,
        y=y,
        title=title,
        cutoff=cutoff,
        top_term=top_term,
        size=size,
        ax=ax,
        figsize=figsize,
        cmap=cmap,
        xticklabels_rot=xticklabels_rot,
        yticklabels_rot=yticklabels_rot,
        marker=marker,
        show_ring=show_ring,
    )
    return ax.figure


def metagene_signature_heatmap(
    scores: pd.DataFrame,
    *,
    gene_sets: Mapping[str, Iterable[str]],
    palette: Mapping[str, str],
    overlap_color: str,
    ax: Axes | None = None,
    **heatmap_kwargs,
) -> Figure:
    """Plot signature expression with gene-set membership colors on row labels.

    Args:
        scores: Gene-by-category expression scores with gene names in the index.
        gene_sets: Mapping from display labels to gene iterables.
        palette: Label color for each named gene set.
        overlap_color: Color for genes belonging to more than one set.
        ax: Existing axes; creates a figure when omitted.
        **heatmap_kwargs: Styling options forwarded to :func:`matrix_heatmap`.
            Signature annotations use the standard heatmap layout.

    Returns:
        Figure containing the heatmap and a colored-text membership legend.
        Unmatched genes use the neutral color ``#231f20``. Observed overlap
        combinations are named in the legend, such as ``DAA + DAM``.

    Raises:
        TypeError: If scores is not a DataFrame with gene names in its index.
        ValueError: If scores is empty or a rotated layout is requested.
        KeyError: If a gene set has no palette entry.

    """

    if not isinstance(scores, pd.DataFrame):
        raise TypeError("scores must be a DataFrame with gene names in its index.")
    if scores.empty:
        raise ValueError("scores must contain at least one gene and category.")
    if heatmap_kwargs.get("mode", "standard") != "standard":
        raise ValueError("Metagene signature annotations require mode='standard'.")
    missing_colors = [name for name in gene_sets if name not in palette]
    if missing_colors:
        raise KeyError(f"Missing palette colors for gene sets: {missing_colors}.")
    contents = {name: set(genes) for name, genes in gene_sets.items()}
    legend_colors = {name: palette[name] for name in contents}

    figure = matrix_heatmap(scores, ax=ax, **heatmap_kwargs)
    ax = figure.axes[0] if ax is None else ax
    for gene, tick_label in zip(scores.index, ax.get_yticklabels()):
        memberships = [name for name, genes in contents.items() if gene in genes]
        if len(memberships) > 1:
            color = overlap_color
            legend_colors[" + ".join(memberships)] = color
        elif memberships:
            color = palette[memberships[0]]
        else:
            color = "#231f20"
        tick_label.set_color(color)

    if legend_colors:
        ax.legend(
            handles=[Line2D([], [], color=color, label=name) for name, color in legend_colors.items()],
            labelcolor="linecolor",
            handlelength=0,
            handletextpad=0,
            frameon=False,
            fontsize="small",
            loc="upper left",
            bbox_to_anchor=(0, -0.25),
        )
    return figure


def gene_set_upset(
    gene_sets: Mapping[str, Iterable[str]],
    *,
    background: Iterable[str] | None = None,
    fig: Figure | None = None,
    figsize=None,
    dpi: int = 100,
    **upset_kwargs,
) -> Figure:
    """Plot intersections among named gene sets.

    Args:
        gene_sets: Mapping from display labels to gene iterables.
        background: Optional measured-gene universe used to filter every set.
        fig: Existing figure on which to draw. By default, create a new figure.
        figsize: Size used when creating a figure.
        dpi: Resolution used when creating a figure.
        **upset_kwargs: Additional arguments forwarded to
            :func:`upsetplot.plot`.

    Returns:
        Figure containing the UpSet plot.

    Raises:
        ValueError: If fewer than two sets are provided or no genes remain
            after background filtering.

    """

    if len(gene_sets) < 2:
        raise ValueError("gene_sets must contain at least two named gene sets.")

    universe = None if background is None else set(background)
    contents = {name: set(genes) if universe is None else set(genes) & universe for name, genes in gene_sets.items()}
    if not set().union(*contents.values()):
        raise ValueError("gene_sets must contain at least one gene after background filtering.")

    if fig is None:
        fig = plt.figure(figsize=figsize, dpi=dpi)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=FutureWarning,
            module=r"upsetplot\..*",
        )
        plot(from_contents(contents), fig=fig, **upset_kwargs)
    return fig


def gene_set_auroc_heatmap(
    dataset,
    gene_sets,
    metagene_key: str = "M",
):
    """Plot metagene-by-gene-set AUROC scores."""

    num_gene_sets = len(gene_sets.columns)

    aurocs, _ = compute_gene_set_auroc(
        dataset,
        gene_sets,
        metagene_key=metagene_key,
    )
    num_metagenes = aurocs.shape[1]
    sorted_indices = order_columns_by_best_row(aurocs)
    aurocs = aurocs[:, sorted_indices]

    fig, (ax, cax) = plt.subplots(
        2,
        1,
        figsize=(num_metagenes * 0.3, num_gene_sets * 0.5),
        gridspec_kw={"height_ratios": [1, 0.05]},
    )
    _, image = matrix_heatmap(
        aurocs,
        ax=ax,
        vmin=1 - aurocs.max(),
        vmax=aurocs.max(),
        cmap="bwr",
        cell_grid_color="black",
        xticklabels=[f"m{k}" for k in sorted_indices],
        yticklabels=gene_sets.columns.values,
        colorbar=False,
        return_image=True,
    )

    for label in ax.get_yticklabels():
        label.set_verticalalignment("top")
    for label in ax.get_xticklabels():
        label.set(rotation=90, ha="left")

    fig.colorbar(image, cax=cax, orientation="horizontal")
    return fig
