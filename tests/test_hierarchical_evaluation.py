import pytest

from popari.simulation.hierarchical import required_hierarchical_edge_energy_scores, required_hierarchical_scores


@pytest.mark.parametrize("method", ["STAMP", "INSPIRE", "NSF"])
def test_external_methods_require_posthoc_affinity_scores(method):
    requirements = required_hierarchical_scores(method)

    assert {row["estimator"] for row in requirements if row["estimator"]} == {
        "empirical",
        "pearson",
        "cosine",
        "hotspot",
    }


def test_hierarchical_edge_energy_requirements_map_method_families():
    learned = required_hierarchical_edge_energy_scores("Popari-H")
    posthoc = required_hierarchical_edge_energy_scores("NMF-H")

    assert {row["estimator"] for row in learned if row["estimator"]} == {"learned"}
    assert {row["estimator"] for row in posthoc if row["estimator"]} == {
        "empirical",
        "pearson",
        "cosine",
        "hotspot",
    }
