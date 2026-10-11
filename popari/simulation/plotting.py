"""Plotting helpers for simulation evaluations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from popari.plotting import all_embeddings, multireplicate_heatmap, spatial_affinity_heatmap
from popari.plotting.utils import _highlight_cell

SIMULATION_METHOD_COLORS = {
    "Popari": "#0173B2",
    "Popari-H": "#0173B2",
    "NMF": "#DE8F05",
    "NMF-H": "#56B4E9",
    "SpiceMix": "#029E73",
    "SpiceMix-J": "#029E73",
    "SpiceMix-D": "#D55E00",
    "STAMP": "#CC78BC",
    "INSPIRE": "#CA9161",
    "NSF": "#949494",
}


def simulation_method_palette(methods: Sequence[str]) -> dict[str, str]:
    """Return stable benchmark colors for the requested simulation methods."""

    unknown_methods = set(methods) - SIMULATION_METHOD_COLORS.keys()
    if unknown_methods:
        names = ", ".join(sorted(unknown_methods))
        raise ValueError(f"No simulation color is configured for: {names}.")
    return {method: SIMULATION_METHOD_COLORS[method] for method in methods}


def _format_pairwise_ticks(axis):
    """Use matching two-decimal ticks for pairwise comparison coordinates."""

    lower, upper = axis.get_xlim()
    span = upper - lower
    tick_step = 0.05 if span <= 0.25 else 0.1 if span <= 0.5 else 0.2
    first_tick = np.ceil(lower / tick_step) * tick_step
    last_tick = np.floor(upper / tick_step) * tick_step
    ticks = np.arange(first_tick, last_tick + tick_step / 2, tick_step)
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def _select_estimators(
    scores: pd.DataFrame,
    estimator_by_method: Mapping[str, str] | None,
) -> pd.DataFrame:
    if estimator_by_method is None:
        return scores
    expected = scores["method"].map(estimator_by_method)
    return scores.loc[scores["estimator"].eq("") | expected.isna() | scores["estimator"].eq(expected)].copy()


def plot_simulation_metric_violins(
    scores: pd.DataFrame,
    metrics: Mapping[str, str],
    *,
    method_order: Sequence[str] | None = None,
    palette: Mapping[str, object] | None = None,
    estimator_by_method: Mapping[str, str] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Plot method-wise distributions from summarized simulation scores."""

    required_columns = {"method", "metric", "estimator", "score"}
    missing_columns = required_columns - set(scores.columns)
    if missing_columns:
        names = ", ".join(sorted(missing_columns))
        raise ValueError(f"Simulation scores are missing required columns: {names}.")
    if not metrics:
        raise ValueError("At least one simulation metric is required.")

    selected = _select_estimators(scores, estimator_by_method)
    if method_order is None:
        method_order = tuple(dict.fromkeys(selected["method"]))
    else:
        method_order = tuple(method_order)

    figure, axes = plt.subplots(
        1,
        len(metrics),
        figsize=figsize or (5.5 * len(metrics), 4),
        squeeze=False,
        constrained_layout=True,
    )
    legend_axis = axes.flat[-1]
    for axis, (metric, label) in zip(axes.flat, metrics.items(), strict=True):
        metric_scores = selected.loc[selected["metric"] == metric].copy()
        if metric_scores.empty:
            raise ValueError(f"No scores found for metric {metric!r}.")
        has_multiple_estimators = metric_scores["estimator"].ne("").any()
        if has_multiple_estimators and estimator_by_method is None:
            metric_scores["plot_method"] = np.where(
                metric_scores["estimator"].eq(""),
                metric_scores["method"],
                metric_scores["method"] + " / " + metric_scores["estimator"],
            )
            plot_order = [
                plot_method
                for method in method_order
                for plot_method in metric_scores.loc[
                    metric_scores["method"] == method,
                    "plot_method",
                ].drop_duplicates()
            ]
            plot_palette = None
            if palette is not None:
                plot_palette = {
                    plot_method: palette[method]
                    for method, plot_method in metric_scores[["method", "plot_method"]]
                    .drop_duplicates()
                    .itertuples(index=False, name=None)
                }
        else:
            metric_scores["plot_method"] = metric_scores["method"]
            available_methods = set(metric_scores["method"])
            plot_order = [method for method in method_order if method in available_methods]
            plot_palette = None if palette is None else {method: palette[method] for method in plot_order}
        sns.violinplot(
            data=metric_scores,
            x="plot_method",
            y="score",
            hue="plot_method",
            order=plot_order,
            hue_order=plot_order,
            palette=plot_palette,
            cut=0,
            inner="quart",
            legend=axis is legend_axis,
            ax=axis,
        )
        means = metric_scores.groupby("plot_method", observed=True)["score"].mean()
        axis.set_xticks(
            axis.get_xticks(),
            [f"\N{GREEK SMALL LETTER MU}={means[method]:.2f}" for method in plot_order],
        )
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        axis.tick_params(axis="x", rotation=0)
        axis.set(xlabel="", ylabel="", title=label)
        if axis is legend_axis:
            sns.move_legend(
                axis,
                "center left",
                bbox_to_anchor=(1.02, 0.5),
                title="Method",
                frameon=False,
            )
    if title is not None:
        figure.suptitle(title)
    return figure, axes


def plot_pairwise_method_comparison(
    scores: pd.DataFrame,
    metrics: Mapping[str, tuple[str, str]],
    *,
    primary_method: str,
    comparison_methods: Sequence[str] | None = None,
    estimator_by_method: Mapping[str, str] | None = None,
    pair_columns: Sequence[str] = ("result_id",),
    palette: Mapping[str, object] | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Compare one method with alternatives across paired simulations."""

    required_columns = {"method", "metric", "estimator", "score", *pair_columns}
    missing_columns = required_columns - set(scores.columns)
    if missing_columns:
        names = ", ".join(sorted(missing_columns))
        raise ValueError(f"Simulation scores are missing required columns: {names}.")
    if not metrics:
        raise ValueError("At least one simulation metric is required.")

    selected = _select_estimators(scores, estimator_by_method)
    if comparison_methods is None:
        comparison_methods = tuple(method for method in dict.fromkeys(selected["method"]) if method != primary_method)
    else:
        comparison_methods = tuple(comparison_methods)
    if not comparison_methods:
        raise ValueError("At least one comparison method is required.")

    figure, axes = plt.subplots(
        len(metrics),
        len(comparison_methods),
        figsize=figsize or (3 * len(comparison_methods), 3 * len(metrics)),
        squeeze=False,
        layout="compressed",
    )
    for row, (metric, (label, direction)) in enumerate(metrics.items()):
        if direction not in {"smaller", "larger"}:
            raise ValueError("Metric direction must be 'smaller' or 'larger'.")
        metric_scores = selected.loc[selected["metric"] == metric]
        duplicate_coordinates = [*pair_columns, "method"]
        if metric_scores.duplicated(duplicate_coordinates).any():
            raise ValueError(
                f"Metric {metric!r} has multiple scores per paired method coordinate; "
                "select one estimator per method.",
            )
        paired_scores = metric_scores.pivot(index=list(pair_columns), columns="method", values="score")

        for column, method in enumerate(comparison_methods):
            axis = axes[row, column]
            if primary_method not in paired_scores or method not in paired_scores:
                axis.set_axis_off()
                axis.set_title(f"{method} (no paired runs)")
                continue
            paired = paired_scores[[primary_method, method]].dropna()
            if paired.empty:
                axis.set_axis_off()
                axis.set_title(f"{method} (no paired runs)")
                continue

            values = paired.to_numpy().ravel()
            padding = max(np.ptp(values) * 0.05, 1e-9)
            lower, upper = values.min() - padding, values.max() + padding
            domain = np.linspace(lower, upper, 100)
            boundary = upper if direction == "smaller" else lower
            axis.fill_between(domain, domain, boundary, color="green", alpha=0.15, linewidth=0)
            axis.scatter(
                paired[primary_method],
                paired[method],
                color=None if palette is None else palette[method],
                s=24,
                edgecolors="none",
                alpha=0.85,
            )
            axis.plot(domain, domain, linestyle="--", color="black", linewidth=1)
            axis.set(xlim=(lower, upper), ylim=(lower, upper), aspect="equal")
            axis.set_title(method)
            axis.set_xlabel(primary_method)
            axis.set_ylabel(label if column == 0 else "")
            _format_pairwise_ticks(axis)
    return figure, axes


def _sample_result(adata, key: str, sample: str):
    """Return a sample-keyed simulation annotation."""

    value = adata.uns[key]
    if isinstance(value, dict):
        return value[sample]
    if len(adata.popari.sample_names) == 1:
        return value
    raise ValueError(f"`uns[{key!r}]` must be keyed by sample for multisample results.")


def plot_pairwise_comparison(
    primary_evaluation,
    other_evaluations,
    metrics,
):
    """Compare one evaluation against several alternatives for each metric.

    Each subplot compares the primary evaluation on the x-axis with one other
    evaluation on the y-axis. Every point represents one result ID after
    averaging across its datasets and selecting its best random-state score:
    the maximum when larger values are better and the minimum when smaller
    values are better. The diagonal denotes equal performance, and the green
    region denotes better performance by the primary evaluation.

    A subplot is omitted when the corresponding alternative evaluation does
    not contain that metric.

    Args:
        primary_evaluation: Evaluation displayed on the x-axis of every
            subplot.
        other_evaluations: Evaluations displayed in separate columns on the
            y-axis.
        metrics: Ordered mapping from metric names to ``"larger"`` or
            ``"smaller"``, indicating which direction represents better
            performance.

    Returns:
        A figure with one row per metric and one column per alternative
        evaluation.

    """

    overall_fig = plt.figure(constrained_layout=True, dpi=600)
    subfigs = np.atleast_1d(overall_fig.subfigures(nrows=len(metrics), ncols=1))

    for metric_index, (metric, direction) in enumerate(metrics.items()):
        ax_row = subfigs[metric_index].subplots(nrows=1, ncols=len(other_evaluations), squeeze=False)
        subfigs[metric_index].suptitle(f"{metric}")
        subfigs[metric_index].supxlabel(primary_evaluation.model_name)

        for other_evaluation, ax in zip(other_evaluations, ax_row.flat):
            if not other_evaluation.has_metric(metric):
                ax.set_axis_off()
                continue

            primary_scores = primary_evaluation.metric_scores(metric)
            other_scores = other_evaluation.metric_scores(metric)

            score_reduction = "max" if direction == "larger" else "min"
            primary_scores = getattr(primary_scores, score_reduction)(axis="columns")
            other_scores = getattr(other_scores, score_reduction)(axis="columns").reindex(primary_scores.index)
            if other_scores.isna().any():
                raise ValueError("Evaluations must contain the same result IDs.")

            all_scores = [*primary_scores, *other_scores]
            score_ptp = np.ptp(all_scores)
            max_score = np.max(all_scores) + 0.05 * score_ptp
            min_score = np.min(all_scores) - 0.05 * score_ptp

            domain = np.linspace(min_score, max_score, 50)
            boundary = np.full(len(domain), min_score) if direction == "larger" else np.full(len(domain), max_score)
            ax.fill_between(domain, domain, boundary, color="green", alpha=0.25, linewidth=0)

            ax.scatter(
                primary_scores.to_numpy(),
                other_scores.to_numpy(),
                edgecolors="none",
                alpha=0.75,
                s=10,
                c="black",
            )
            ax.set_ylabel(other_evaluation.model_name)
            ax.plot(domain, domain, linestyle="--", c="black", linewidth=1)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim([min_score, max_score])
            ax.set_ylim([min_score, max_score])
            _format_pairwise_ticks(ax)

    return overall_fig


def plot_best_in_situ_result(
    primary_evaluation,
    other_evaluations,
    results_by_model,
    metagene_indices,
    dataset_index: int = 0,
    size=None,
):
    """Plot in situ embeddings from preloaded single-level results."""

    overall_fig = plt.figure(constrained_layout=True, figsize=(14, 2 * (2 + len(other_evaluations))), dpi=600)
    subfigs = overall_fig.subfigures(nrows=len(other_evaluations) + 2, ncols=1)

    primary_dataset = results_by_model[primary_evaluation.model_name]
    primary_sample = primary_dataset.popari.sample_names[dataset_index]

    _, num_features = primary_dataset.obsm["truncated_ground_truth_X"].shape
    first_row = np.atleast_1d(subfigs[0].subplots(nrows=1, ncols=num_features, squeeze=True))
    all_embeddings(
        primary_dataset,
        samples=primary_sample,
        fig=subfigs[0],
        embedding_key="truncated_ground_truth_X",
        ax=first_row,
        colorbar=False,
        connectivity_key=None,
        edgecolors="none",
        cmap="Reds",
        size=size,
    )

    second_row = np.atleast_1d(subfigs[1].subplots(nrows=1, ncols=num_features, squeeze=True))
    all_embeddings(
        primary_dataset,
        samples=primary_sample,
        fig=subfigs[1],
        embedding_key="truncated_matched_X",
        ax=second_row,
        colorbar=False,
        connectivity_key=None,
        edgecolors="none",
        cmap="Reds",
        size=size,
    )

    for value, ax in zip(
        _sample_result(
            primary_dataset,
            "embedding_spatial_wasserstein",
            primary_sample,
        )[
            metagene_indices[dataset_index]
        ].min(axis=1),
        second_row,
    ):
        ax.set_title(f"{value:.2f}")

    for other_evaluation, subfig in zip(other_evaluations, subfigs[2:]):
        dataset = results_by_model[other_evaluation.model_name]
        sample = dataset.popari.sample_names[dataset_index]

        _, num_features = dataset.obsm["X"].shape
        row = np.atleast_1d(subfig.subplots(nrows=1, ncols=num_features, squeeze=True))
        all_embeddings(
            dataset,
            samples=sample,
            fig=subfig,
            embedding_key="truncated_matched_X",
            ax=row,
            colorbar=False,
            connectivity_key=None,
            edgecolors="none",
            cmap="Reds",
            size=size,
        )

        for value, ax in zip(
            _sample_result(
                dataset,
                "embedding_spatial_wasserstein",
                sample,
            )[
                metagene_indices[dataset_index]
            ].min(axis=1),
            row,
        ):
            ax.set_title(f"{value:.2f}")

    for subfig in subfigs:
        for ax in subfig.axes:
            ax.set_ylabel("")
            ax.set_xlabel("")

    for ax in first_row:
        ax.set_title("")

    subfigs[0].axes[0].set_ylabel("GT")
    subfigs[1].axes[0].set_ylabel(primary_evaluation.model_name)
    for other_evaluation, subfig in zip(other_evaluations, subfigs[2:]):
        subfig.axes[0].set_ylabel(other_evaluation.model_name)

    return overall_fig


def plot_best_affinity_correlation_result(
    primary_evaluation,
    other_evaluations,
    results_by_model,
    correlation_truth_key: str = "ground_truth_correlation",
    spatial_affinity_key: str = "permuted_Sigma_x_inv",
    use_residuals: bool = False,
):
    """Plot affinity matrices from preloaded single-level results."""

    from scipy.stats import rankdata

    overall_fig = plt.figure(constrained_layout=True, dpi=600)
    subfigs = np.atleast_1d(overall_fig.subfigures(nrows=len(other_evaluations) + 2, ncols=1))

    primary_dataset = results_by_model[primary_evaluation.model_name]
    primary_samples = primary_dataset.popari.sample_names

    def store_ranked_affinities(dataset, affinity_key: str, output_key: str):
        dataset.uns[output_key] = {}
        for sample in dataset.popari.sample_names:
            affinities = dataset.uns[affinity_key][sample]
            dataset.uns[output_key][sample] = rankdata(affinities).reshape(affinities.shape)

    first_affinity = primary_dataset.uns[spatial_affinity_key][primary_samples[0]]
    num_metagenes = first_affinity.shape[0]
    mask = np.ones((num_metagenes, num_metagenes), dtype=bool)
    mask[np.triu_indices_from(mask)] = 0

    first_row = np.atleast_1d(subfigs[0].subplots(nrows=1, ncols=len(primary_samples), squeeze=True))
    if use_residuals:
        truth_rank_key = f"{correlation_truth_key}_rank"
        store_ranked_affinities(primary_dataset, affinity_key=correlation_truth_key, output_key=truth_rank_key)
        multireplicate_heatmap(
            primary_dataset,
            uns=truth_rank_key,
            label_font_size=1.5,
            mask=mask,
            axes=first_row,
            cmap="ocean",
            vmin=0,
        )
    else:
        spatial_affinity_heatmap(
            primary_dataset,
            spatial_affinity_key=correlation_truth_key,
            label_values=False,
            label_font_size=1.5,
            mask=mask,
            axes=first_row,
        )

    second_row = np.atleast_1d(subfigs[1].subplots(nrows=1, ncols=len(primary_samples), squeeze=True))
    if use_residuals:
        affinity_rank_key = f"{spatial_affinity_key}_rank"
        store_ranked_affinities(
            primary_dataset,
            affinity_key=spatial_affinity_key,
            output_key=affinity_rank_key,
        )
        multireplicate_heatmap(
            primary_dataset,
            uns=affinity_rank_key,
            label_font_size=1.5,
            mask=mask,
            axes=second_row,
            cmap="ocean",
            vmin=0,
        )
    else:
        spatial_affinity_heatmap(
            primary_dataset,
            spatial_affinity_key=spatial_affinity_key,
            label_values=False,
            label_font_size=1.5,
            mask=mask,
            axes=second_row,
        )

    for sample, ax in zip(primary_samples, second_row):
        ax.set_title(f"{_sample_result(primary_dataset, 'affinity_correlation', sample):.2f}")

    for other_evaluation, subfig in zip(other_evaluations, subfigs[2:]):
        other_dataset = results_by_model[other_evaluation.model_name]
        other_samples = other_dataset.popari.sample_names

        row = np.atleast_1d(subfig.subplots(nrows=1, ncols=len(other_samples), squeeze=True))
        if use_residuals:
            affinity_rank_key = f"{spatial_affinity_key}_rank"
            store_ranked_affinities(
                other_dataset,
                affinity_key=spatial_affinity_key,
                output_key=affinity_rank_key,
            )
            multireplicate_heatmap(
                other_dataset,
                uns=affinity_rank_key,
                label_font_size=1.5,
                mask=mask,
                axes=row,
                cmap="ocean",
                vmin=0,
            )
        else:
            spatial_affinity_heatmap(
                other_dataset,
                spatial_affinity_key=spatial_affinity_key,
                label_values=False,
                label_font_size=1.5,
                mask=mask,
                axes=row,
            )

        for sample, ax in zip(other_samples, row):
            ax.set_title(f"{_sample_result(other_dataset, 'affinity_correlation', sample):.2f}")

    for subfig in subfigs:
        for ax in subfig.axes:
            for i in range(num_metagenes):
                for j in range(i, num_metagenes):
                    _highlight_cell(j, i, color="gray", ax=ax, linewidth=0.5)
            ax.axes.get_xaxis().set_visible(False)
            ax.axes.get_yaxis().set_visible(False)

    return overall_fig


__all__ = [
    simulation_method_palette.__name__,
    plot_pairwise_method_comparison.__name__,
    plot_pairwise_comparison.__name__,
    plot_simulation_metric_violins.__name__,
    plot_best_in_situ_result.__name__,
    plot_best_affinity_correlation_result.__name__,
]
