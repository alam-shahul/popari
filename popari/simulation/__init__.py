"""Simulation schemas, generators, metrics, and plotting utilities."""

from popari.simulation.evaluation import (
    SimulationMetricCache,
    aggregate_simulation_scores,
    align_simulation_result,
    evaluate_edge_energy_result,
    evaluate_simulation_result,
    evaluate_spatial_mixing_contrast_result,
    evaluate_spatial_simulation_result,
    required_edge_energy_scores,
    required_simulation_scores,
    required_spatial_mixing_contrast_scores,
    required_spatial_simulation_scores,
    select_best_simulation_runs,
    simulation_affinity_estimators,
)
from popari.simulation.hierarchical import (
    hierarchical_affinity_estimators,
    required_hierarchical_edge_energy_scores,
    required_hierarchical_scores,
)
from popari.simulation.schema import MetageneSimulationNamespace

__all__ = [
    MetageneSimulationNamespace.__name__,
    SimulationMetricCache.__name__,
    aggregate_simulation_scores.__name__,
    align_simulation_result.__name__,
    evaluate_edge_energy_result.__name__,
    evaluate_spatial_mixing_contrast_result.__name__,
    evaluate_spatial_simulation_result.__name__,
    evaluate_simulation_result.__name__,
    hierarchical_affinity_estimators.__name__,
    required_hierarchical_edge_energy_scores.__name__,
    required_hierarchical_scores.__name__,
    required_edge_energy_scores.__name__,
    required_spatial_mixing_contrast_scores.__name__,
    required_spatial_simulation_scores.__name__,
    required_simulation_scores.__name__,
    select_best_simulation_runs.__name__,
    simulation_affinity_estimators.__name__,
]
