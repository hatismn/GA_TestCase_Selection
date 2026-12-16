"""Baseline algorithms for Test Case Selection comparison.

Implements the three reference baselines:
1. Full Test Suite: selects all N test cases (100% reference benchmark).
2. Standard Efficiency Greedy Heuristic: sorts test cases in descending order
   of efficiency-per-cost ratio r_i = e_i / c_i and greedily packs them within T_max.
3. Random Selection: shuffles test cases with a given seed and packs them within T_max.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import List

from src.data_loader import BenchmarkDataset
from src.fitness import SolutionMetrics, evaluate_solution_metrics


@dataclass
class BaselineResult:
    """Output of a single baseline execution."""

    algorithm: str
    selected_individual: List[int]
    metrics: SolutionMetrics
    runtime_sec: float
    t_max: float


def run_full_suite(
    dataset: BenchmarkDataset,
    w_cov: float = 0.7,
    w_fault: float = 0.3,
) -> BaselineResult:
    """Full Test Suite reference baseline (selects all N test cases)."""
    start = time.perf_counter()
    ind = [1] * dataset.n_tests
    metrics = evaluate_solution_metrics(
        ind, dataset, t_max=dataset.total_cost, w_cov=w_cov, w_fault=w_fault
    )
    elapsed = time.perf_counter() - start
    return BaselineResult(
        algorithm="Full Test Suite",
        selected_individual=ind,
        metrics=metrics,
        runtime_sec=elapsed,
        t_max=dataset.total_cost,
    )


def run_greedy(
    dataset: BenchmarkDataset,
    t_max: float,
    w_cov: float = 0.7,
    w_fault: float = 0.3,
) -> BaselineResult:
    """Standard Efficiency Greedy: pack tests by descending r_i = e_i / c_i."""
    start = time.perf_counter()
    ratios = dataset.efficiency_ratios(w_cov, w_fault)
    costs = dataset.costs.tolist()

    # Descending r_i; tie-break by smaller cost first so more tests fit
    order = sorted(
        range(dataset.n_tests),
        key=lambda i: (-float(ratios[i]), costs[i], i),
    )

    ind = [0] * dataset.n_tests
    used_cost = 0.0
    for idx in order:
        if used_cost + costs[idx] <= t_max + 1e-9:
            ind[idx] = 1
            used_cost += costs[idx]

    metrics = evaluate_solution_metrics(
        ind, dataset, t_max=t_max, w_cov=w_cov, w_fault=w_fault
    )
    elapsed = time.perf_counter() - start
    return BaselineResult(
        algorithm="Greedy Heuristic",
        selected_individual=ind,
        metrics=metrics,
        runtime_sec=elapsed,
        t_max=t_max,
    )


def run_random(
    dataset: BenchmarkDataset,
    t_max: float,
    w_cov: float = 0.7,
    w_fault: float = 0.3,
    seed: int = 0,
) -> BaselineResult:
    """Random Selection: shuffle test cases and greedily pack within T_max."""
    start = time.perf_counter()
    rng = random.Random(seed)
    costs = dataset.costs.tolist()

    order = list(range(dataset.n_tests))
    rng.shuffle(order)

    ind = [0] * dataset.n_tests
    used_cost = 0.0
    for idx in order:
        if used_cost + costs[idx] <= t_max + 1e-9:
            ind[idx] = 1
            used_cost += costs[idx]

    metrics = evaluate_solution_metrics(
        ind, dataset, t_max=t_max, w_cov=w_cov, w_fault=w_fault
    )
    elapsed = time.perf_counter() - start
    return BaselineResult(
        algorithm="Random Selection",
        selected_individual=ind,
        metrics=metrics,
        runtime_sec=elapsed,
        t_max=t_max,
    )
