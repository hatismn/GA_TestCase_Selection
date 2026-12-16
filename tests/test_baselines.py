"""Unit tests for baseline algorithms (Full Suite, Greedy, Random)."""

from __future__ import annotations

import pytest

from src.baselines import run_full_suite, run_greedy, run_random
from src.data_loader import load_dataset


def test_baselines_feasibility_and_reproducibility():
    ds = load_dataset("sed")
    t_max = 0.40 * ds.total_cost

    full_res = run_full_suite(ds, w_cov=0.7, w_fault=0.3)
    assert full_res.metrics.fitness == pytest.approx(1.0)
    assert full_res.metrics.selected_count == ds.n_tests

    greedy_res = run_greedy(ds, t_max=t_max, w_cov=0.7, w_fault=0.3)
    assert greedy_res.metrics.is_feasible is True
    assert greedy_res.metrics.total_cost <= t_max + 1e-9

    rand1 = run_random(ds, t_max=t_max, w_cov=0.7, w_fault=0.3, seed=7)
    rand2 = run_random(ds, t_max=t_max, w_cov=0.7, w_fault=0.3, seed=7)
    assert rand1.metrics.is_feasible is True
    assert rand1.selected_individual == rand2.selected_individual
    assert rand1.metrics.fitness == pytest.approx(rand2.metrics.fitness)
