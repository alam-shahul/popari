"""Evaluation helpers for hierarchical simulation benchmarks."""

import anndata as ad

from popari.simulation.evaluation import (
    required_edge_energy_scores,
    required_simulation_scores,
    simulation_affinity_estimators,
)

_EVALUATION_METHOD = {
    "Popari-H": "Popari",
    "NMF-H": "NMF",
    "NMF": "NMF",
    "SpiceMix": "SpiceMix-J",
    "STAMP": "STAMP",
    "INSPIRE": "INSPIRE",
    "NSF": "NSF",
}


def hierarchical_affinity_estimators(method: str, dataset: ad.AnnData) -> dict[str, str]:
    """Prepare learned or post-hoc affinity matrices for one method."""

    try:
        evaluation_method = _EVALUATION_METHOD[method]
    except KeyError as error:
        raise ValueError(f"Unknown hierarchical benchmark method: {method!r}.") from error
    return simulation_affinity_estimators(evaluation_method, dataset)


def required_hierarchical_scores(method: str) -> tuple[dict[str, object], ...]:
    """Return cache-completeness requirements for one method."""

    try:
        evaluation_method = _EVALUATION_METHOD[method]
    except KeyError as error:
        raise ValueError(f"Unknown hierarchical benchmark method: {method!r}.") from error
    return required_simulation_scores(evaluation_method)


def required_hierarchical_edge_energy_scores(method: str) -> tuple[dict[str, object], ...]:
    """Return edge-energy cache requirements for one hierarchical method."""

    try:
        evaluation_method = _EVALUATION_METHOD[method]
    except KeyError as error:
        raise ValueError(f"Unknown hierarchical benchmark method: {method!r}.") from error
    return required_edge_energy_scores(evaluation_method)


__all__ = [
    hierarchical_affinity_estimators.__name__,
    required_hierarchical_edge_energy_scores.__name__,
    required_hierarchical_scores.__name__,
]
