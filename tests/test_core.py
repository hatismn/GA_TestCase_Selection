"""Unit tests for SIR data loading, Fitness function, Repair Operator, and DEAP GA."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import GAConfig, SIR_PROGRAMS
from src.data_loader import BenchmarkDataset, load_dataset
from src.fitness import evaluate_fitness_tuple, evaluate_solution_metrics
from src.ga_solver import run_ga
from src.repair import RepairOperator


def _make_toy_dataset() -> BenchmarkDataset:
    """Create a tiny deterministic dataset for exact mathematical verification."""
    # 3 tests, 4 statements, 2 faults
    # T0: cost=10, covers {0, 1}, detects {0}        -> e=0.7*(2/4)+0.3*(1/2)=0.50, r=0.050
    # T1: cost=20, covers {1, 2}, detects {0, 1}     -> e=0.7*(2/4)+0.3*(2/2)=0.65, r=0.0325
    # T2: cost=5,  covers {3},    detects {}         -> e=0.7*(1/4)+0.3*(0/2)=0.175, r=0.035
    return BenchmarkDataset(
        name="toy",
        test_ids=["T1", "T2", "T3"],
        costs=np.array([10.0, 20.0, 5.0], dtype=np.float64),
        total_cost=35.0,
        n_tests=3,
        n_statements=4,
        n_faults=2,
        cov_masks=[0b1100, 0b0110, 0b0001],
        fault_masks=[0b10, 0b11, 0b00],
        cov_counts=np.array([2.0, 2.0, 1.0]),
        fault_counts=np.array([1.0, 2.0, 0.0]),
        meta={},
    )


def test_fitness_set_union_and_bounds():
    ds = _make_toy_dataset()
    # Empty selection -> fitness = 0
    assert evaluate_fitness_tuple([0, 0, 0], ds, 0.7, 0.3)[0] == pytest.approx(0.0)
    # Full selection -> fitness = 1.0
    assert evaluate_fitness_tuple([1, 1, 1], ds, 0.7, 0.3)[0] == pytest.approx(1.0)
    # T0 + T1: union cov = {0,1,2} -> 3/4, union faults = {0,1} -> 2/2
    expected = 0.7 * (3 / 4) + 0.3 * (2 / 2)
    assert evaluate_fitness_tuple([1, 1, 0], ds, 0.7, 0.3)[0] == pytest.approx(expected)


def test_repair_operator_drops_lowest_efficiency_first():
    ds = _make_toy_dataset()
    repair = RepairOperator(ds, w_cov=0.7, w_fault=0.3)
    # Ratios: T1 (0.0325) < T2 (0.035) < T0 (0.050)
    # All selected cost = 35, budget = 16 -> should drop T1 (cost 20) first -> remaining cost = 15 <= 16
    ind = [1, 1, 1]
    changed = repair.repair_in_place(ind, t_max=16.0)
    assert changed is True
    assert ind == [1, 0, 1]


@pytest.mark.parametrize("program", SIR_PROGRAMS)
def test_sir_datasets_load_and_full_suite_is_100_percent(program):
    ds = load_dataset(program)
    assert ds.n_tests > 0
    assert ds.n_statements > 0
    assert ds.n_faults > 0
    assert np.all(ds.costs > 0)
    metrics = evaluate_solution_metrics([1] * ds.n_tests, ds, ds.total_cost, 0.7, 0.3)
    assert metrics.coverage_rate == pytest.approx(1.0)
    assert metrics.fault_rate == pytest.approx(1.0)
    assert metrics.fitness == pytest.approx(1.0)
    assert metrics.is_feasible is True


def test_ga_solver_feasibility_elitism_and_reproducibility():
    ds = load_dataset("sed")
    t_max = 0.20 * ds.total_cost
    cfg = GAConfig(pop_size=30, n_gen=20, elitism_size=2, seed=42)

    res1 = run_ga(ds, t_max=t_max, config=cfg)
    res2 = run_ga(ds, t_max=t_max, config=cfg)

    assert res1.metrics.is_feasible is True
    assert res1.metrics.total_cost <= t_max + 1e-9
    assert res1.best_individual == res2.best_individual
    assert res1.metrics.fitness == pytest.approx(res2.metrics.fitness)

    # Elitism via HallOfFame(2) guarantees non-decreasing best_fitness
    bests = res1.history["best_fitness"]
    assert all(bests[i] <= bests[i + 1] + 1e-12 for i in range(len(bests) - 1))
