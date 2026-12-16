"""Fitness evaluation for Test Case Selection using exact Set Union bitmasks.

Follows Yoo & Harman (2012):
    Fitness(X) = w1 * (|Union_{x_i=1} U_i| / |U_total|)
               + w2 * (|Union_{x_i=1} F_i| / |F_total|)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

from src.data_loader import BenchmarkDataset


@dataclass(frozen=True)
class SolutionMetrics:
    """Detailed evaluation metrics for a binary test-case selection vector X."""

    fitness: float
    coverage_rate: float
    fault_rate: float
    covered_statements: int
    detected_faults: int
    selected_count: int
    total_cost: float
    cost_ratio: float
    is_feasible: bool


def evaluate_fitness_tuple(
    individual: Sequence[int],
    dataset: BenchmarkDataset,
    w_cov: float,
    w_fault: float,
) -> Tuple[float]:
    """Compute scalar DEAP fitness tuple (Fitness(X),) using exact Set Union."""
    u_mask = 0
    f_mask = 0
    cov_masks = dataset.cov_masks
    fault_masks = dataset.fault_masks

    for idx, gene in enumerate(individual):
        if gene:
            u_mask |= cov_masks[idx]
            f_mask |= fault_masks[idx]

    cov_rate = (
        u_mask.bit_count() / dataset.n_statements if dataset.n_statements > 0 else 0.0
    )
    fault_rate = (
        f_mask.bit_count() / dataset.n_faults if dataset.n_faults > 0 else 0.0
    )
    return (w_cov * cov_rate + w_fault * fault_rate,)


def evaluate_solution_metrics(
    individual: Sequence[int],
    dataset: BenchmarkDataset,
    t_max: float,
    w_cov: float,
    w_fault: float,
) -> SolutionMetrics:
    """Compute full quality and constraint metrics for a binary chromosome X."""
    u_mask = 0
    f_mask = 0
    total_cost = 0.0
    selected_count = 0

    cov_masks = dataset.cov_masks
    fault_masks = dataset.fault_masks
    costs = dataset.costs

    for idx, gene in enumerate(individual):
        if gene:
            u_mask |= cov_masks[idx]
            f_mask |= fault_masks[idx]
            total_cost += float(costs[idx])
            selected_count += 1

    covered_statements = u_mask.bit_count()
    detected_faults = f_mask.bit_count()

    cov_rate = (
        covered_statements / dataset.n_statements if dataset.n_statements > 0 else 0.0
    )
    fault_rate = detected_faults / dataset.n_faults if dataset.n_faults > 0 else 0.0
    fitness = w_cov * cov_rate + w_fault * fault_rate
    cost_ratio = total_cost / dataset.total_cost if dataset.total_cost > 0 else 0.0

    return SolutionMetrics(
        fitness=fitness,
        coverage_rate=cov_rate,
        fault_rate=fault_rate,
        covered_statements=covered_statements,
        detected_faults=detected_faults,
        selected_count=selected_count,
        total_cost=total_cost,
        cost_ratio=cost_ratio,
        is_feasible=total_cost <= t_max + 1e-9,
    )
