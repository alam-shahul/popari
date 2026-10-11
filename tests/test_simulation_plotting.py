import matplotlib.pyplot as plt
import pandas as pd
import pytest

from popari.simulation.plotting import (
    plot_pairwise_method_comparison,
    plot_simulation_metric_violins,
    simulation_method_palette,
)


def summarized_scores():
    records = []
    for result_index, result_id in enumerate(("simulation-a", "simulation-b")):
        for method, estimator, offset in (
            ("Popari", "learned", 0.0),
            ("STAMP", "empirical", 0.2),
            ("STAMP", "pearson", 0.3),
        ):
            if method == "Popari" or estimator == "empirical":
                records.append(
                    {
                        "method": method,
                        "run_id": f"{method}-{estimator}-{result_id}",
                        "result_id": result_id,
                        "random_state": 0,
                        "metric": "swd",
                        "estimator": "",
                        "score": 1.0 + result_index + offset,
                    },
                )
            records.append(
                {
                    "method": method,
                    "run_id": f"{method}-{estimator}-{result_id}",
                    "result_id": result_id,
                    "random_state": 0,
                    "metric": "affinity",
                    "estimator": estimator,
                    "score": 0.8 - offset - result_index / 10,
                },
            )
    return pd.DataFrame(records)


def test_simulation_method_palette_is_stable_across_subsets():
    hierarchical = simulation_method_palette(("Popari-H", "NMF", "STAMP"))
    joint = simulation_method_palette(("Popari", "NMF", "STAMP"))

    assert hierarchical["NMF"] == joint["NMF"]
    assert hierarchical["STAMP"] == joint["STAMP"]


def test_plot_simulation_metric_violins_filters_estimators():
    figure, axes = plot_simulation_metric_violins(
        summarized_scores(),
        {"affinity": "Affinity correlation"},
        method_order=("Popari", "STAMP"),
        estimator_by_method={"Popari": "learned", "STAMP": "empirical"},
    )
    try:
        assert axes.shape == (1, 1)
        assert [tick.get_text() for tick in axes[0, 0].get_xticklabels()] == [
            "\N{GREEK SMALL LETTER MU}=0.75",
            "\N{GREEK SMALL LETTER MU}=0.55",
        ]
        assert axes[0, 0].get_ylabel() == ""
        assert [text.get_text() for text in axes[0, 0].get_legend().get_texts()] == [
            "Popari",
            "STAMP",
        ]
        figure.canvas.draw()
        y_labels = [tick.get_text() for tick in axes[0, 0].get_yticklabels() if tick.get_text()]
        assert y_labels
        assert all(len(label.rsplit(".", maxsplit=1)[-1]) == 2 for label in y_labels)
    finally:
        plt.close(figure)


def test_plot_simulation_metric_violins_omits_methods_without_scores():
    figure, axes = plot_simulation_metric_violins(
        summarized_scores(),
        {"swd": "Spatial Wasserstein distance"},
        method_order=("Popari", "SpiceMix-D", "STAMP"),
        palette={"Popari": "red", "SpiceMix-D": "blue", "STAMP": "green"},
    )
    try:
        assert [tick.get_text() for tick in axes[0, 0].get_xticklabels()] == [
            "\N{GREEK SMALL LETTER MU}=1.50",
            "\N{GREEK SMALL LETTER MU}=1.70",
        ]
        assert [text.get_text() for text in axes[0, 0].get_legend().get_texts()] == [
            "Popari",
            "STAMP",
        ]
    finally:
        plt.close(figure)


def test_plot_simulation_metric_violins_preserves_estimator_categories():
    figure, axes = plot_simulation_metric_violins(
        summarized_scores(),
        {"affinity": "Affinity correlation"},
        method_order=("Popari", "STAMP"),
    )
    try:
        labels = [tick.get_text() for tick in axes[0, 0].get_xticklabels()]
        assert labels == [
            "\N{GREEK SMALL LETTER MU}=0.75",
            "\N{GREEK SMALL LETTER MU}=0.55",
            "\N{GREEK SMALL LETTER MU}=0.45",
        ]
    finally:
        plt.close(figure)


@pytest.mark.parametrize("direction", ["smaller", "larger"])
def test_plot_pairwise_method_comparison_pairs_results(direction):
    scores = summarized_scores()
    figure, axes = plot_pairwise_method_comparison(
        scores,
        {
            "swd": ("Spatial Wasserstein distance", "smaller"),
            "affinity": ("Affinity correlation", direction),
        },
        primary_method="Popari",
        comparison_methods=("STAMP",),
        estimator_by_method={"Popari": "learned", "STAMP": "empirical"},
    )
    try:
        assert axes.shape == (2, 1)
        assert axes[0, 0].get_title() == "STAMP"
        assert axes[0, 0].get_xlabel() == "Popari"
        assert axes[0, 0].get_ylabel() == "Spatial Wasserstein distance"
        assert axes[1, 0].get_ylabel() == "Affinity correlation"
        assert axes[0, 0].collections
        figure.canvas.draw()
        for axis in axes.flat:
            tick_labels = [
                tick.get_text() for tick in (*axis.get_xticklabels(), *axis.get_yticklabels()) if tick.get_text()
            ]
            assert tick_labels
            assert all(label.rsplit(".", maxsplit=1)[-1].isdigit() for label in tick_labels)
            assert all(len(label.rsplit(".", maxsplit=1)[-1]) == 2 for label in tick_labels)
            assert axis.get_xticks().tolist() == axis.get_yticks().tolist()
            if len(axis.get_xticks()) > 1:
                tick_steps = [
                    right - left for left, right in zip(axis.get_xticks()[:-1], axis.get_xticks()[1:], strict=True)
                ]
                assert all(step == pytest.approx(tick_steps[0]) for step in tick_steps)
                assert any(tick_steps[0] == pytest.approx(step) for step in (0.05, 0.1, 0.2))
    finally:
        plt.close(figure)


def test_plot_pairwise_method_comparison_labels_only_first_column():
    figure, axes = plot_pairwise_method_comparison(
        summarized_scores(),
        {"swd": ("Spatial Wasserstein distance", "smaller")},
        primary_method="Popari",
        comparison_methods=("STAMP", "STAMP"),
        estimator_by_method={"Popari": "learned", "STAMP": "empirical"},
    )
    try:
        assert axes[0, 0].get_ylabel() == "Spatial Wasserstein distance"
        assert axes[0, 1].get_ylabel() == ""
    finally:
        plt.close(figure)


def test_plot_pairwise_method_comparison_requires_one_estimator_per_method():
    with pytest.raises(ValueError, match="select one estimator"):
        plot_pairwise_method_comparison(
            summarized_scores(),
            {"affinity": ("Affinity correlation", "larger")},
            primary_method="Popari",
            comparison_methods=("STAMP",),
        )
