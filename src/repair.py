"""Repair Operator for enforcing the time-budget constraint Sum(c_i * x_i) <= T_max.

Whenever a chromosome exceeds T_max, selected test cases are iteratively dropped
in ascending order of their individual efficiency-per-cost ratio r_i = e_i / c_i
(tie-breaking by dropping higher-cost test cases first) until feasibility holds.
"""

from __future__ import annotations

from typing import List, MutableSequence

from src.data_loader import BenchmarkDataset


class RepairOperator:
    """Fast pre-ranked Repair Operator for binary chromosomes."""

    def __init__(self, dataset: BenchmarkDataset, w_cov: float, w_fault: float) -> None:
        self.dataset = dataset
        self.costs = dataset.costs.tolist()
        ratios = dataset.efficiency_ratios(w_cov, w_fault)

        # Ascending order of r_i; on ties, drop higher cost c_i first (-cost)
        drop_order = sorted(
            range(dataset.n_tests),
            key=lambda i: (float(ratios[i]), -self.costs[i], i),
        )
        # Map test index -> drop priority rank (lower rank = dropped earlier)
        self.drop_rank: List[int] = [0] * dataset.n_tests
        for rank, idx in enumerate(drop_order):
            self.drop_rank[idx] = rank

    def repair_in_place(self, individual: MutableSequence[int], t_max: float) -> bool:
        """Repair `individual` in-place so Sum(c_i * x_i) <= t_max.

        Returns:
            True if at least one bit was flipped to 0, False if already feasible.
        """
        costs = self.costs
        total_cost = 0.0
        selected: List[int] = []
        for idx, gene in enumerate(individual):
            if gene:
                total_cost += costs[idx]
                selected.append(idx)

        if total_cost <= t_max:
            return False

        drop_rank = self.drop_rank
        selected.sort(key=lambda idx: drop_rank[idx])

        for idx in selected:
            individual[idx] = 0
            total_cost -= costs[idx]
            if total_cost <= t_max:
                break

        return True
