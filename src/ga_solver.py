"""Binary Genetic Algorithm for Test Case Selection using DEAP 1.4.3.

Design follows:
- A. P. Engelbrecht, Computational Intelligence: An Introduction (2nd ed.):
  Binary representation, Tournament selection (k=3), Uniform crossover (P_c=0.8),
  Bit-flip mutation (P_m=0.2, indpb=1/N), and Elitism via HallOfFame(2).
- S. Yoo & M. Harman (2012): Test Case Selection with Repair Operator after
  initialization, crossover, and mutation to strictly enforce Sum(c_i x_i) <= T_max.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from deap import base, creator, tools

from src.config import GAConfig
from src.data_loader import BenchmarkDataset
from src.fitness import SolutionMetrics, evaluate_fitness_tuple, evaluate_solution_metrics
from src.repair import RepairOperator

# Register DEAP creator classes once (guard against Streamlit / repeated imports)
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)


@dataclass
class GAResult:
    """Output of a single Genetic Algorithm run."""

    best_individual: List[int]
    metrics: SolutionMetrics
    runtime_sec: float
    history: Dict[str, List[float]]
    config: GAConfig
    t_max: float


def run_ga(
    dataset: BenchmarkDataset,
    t_max: float,
    config: GAConfig | None = None,
) -> GAResult:
    """Run the DEAP 1.4.3 Binary Genetic Algorithm with Repair Operator."""
    cfg = config or GAConfig()
    rng = random.Random(cfg.seed)
    start_time = time.perf_counter()

    n_tests = dataset.n_tests
    budget_ratio = t_max / dataset.total_cost if dataset.total_cost > 0 else 0.0
    p_init = min(0.5, max(0.05, budget_ratio))
    mut_indpb = 1.0 / n_tests if n_tests > 0 else 0.0

    repair_op = RepairOperator(dataset, cfg.w_cov, cfg.w_fault)

    toolbox = base.Toolbox()

    def _init_individual():
        ind = creator.Individual([1 if rng.random() < p_init else 0 for _ in range(n_tests)])
        repair_op.repair_in_place(ind, t_max)
        return ind

    toolbox.register("individual", _init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register(
        "evaluate",
        evaluate_fitness_tuple,
        dataset=dataset,
        w_cov=cfg.w_cov,
        w_fault=cfg.w_fault,
    )

    def _select_tournament(individuals, k):
        chosen = []
        for _ in range(k):
            aspirants = [rng.choice(individuals) for _ in range(cfg.tournament_size)]
            chosen.append(max(aspirants, key=lambda ind: ind.fitness))
        return chosen

    def _cx_uniform(ind1, ind2):
        for i in range(len(ind1)):
            if rng.random() < cfg.cx_indpb:
                ind1[i], ind2[i] = ind2[i], ind1[i]
        return ind1, ind2

    def _mut_flip_bit(ind):
        for i in range(len(ind)):
            if rng.random() < mut_indpb:
                ind[i] = 1 - ind[i]
        return (ind,)

    toolbox.register("select", _select_tournament)
    toolbox.register("mate", _cx_uniform)
    toolbox.register("mutate", _mut_flip_bit)

    # Initialize population & evaluate Generation 0
    pop = toolbox.population(n=cfg.pop_size)
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)

    hof = tools.HallOfFame(cfg.elitism_size)
    hof.update(pop)

    history: Dict[str, List[float]] = {
        "gen": [],
        "best_fitness": [],
        "avg_fitness": [],
        "min_fitness": [],
        "std_fitness": [],
    }

    def _record_stats(gen_idx: int, population) -> None:
        fits = np.array([ind.fitness.values[0] for ind in population], dtype=np.float64)
        history["gen"].append(float(gen_idx))
        history["best_fitness"].append(float(hof[0].fitness.values[0]))
        history["avg_fitness"].append(float(fits.mean()))
        history["min_fitness"].append(float(fits.min()))
        history["std_fitness"].append(float(fits.std()))

    _record_stats(0, pop)

    # Main evolutionary loop
    for gen in range(1, cfg.n_gen + 1):
        # Preserve top elites (HallOfFame(2))
        elites = [toolbox.clone(e) for e in hof]

        # Select parents for the non-elite slots
        n_offspring = cfg.pop_size - len(elites)
        offspring = [toolbox.clone(ind) for ind in toolbox.select(pop, n_offspring)]

        # Crossover + immediate Repair
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if rng.random() < cfg.cx_prob:
                toolbox.mate(child1, child2)
                repair_op.repair_in_place(child1, t_max)
                repair_op.repair_in_place(child2, t_max)
                del child1.fitness.values
                del child2.fitness.values

        # Mutation + immediate Repair
        for mutant in offspring:
            if rng.random() < cfg.mut_prob:
                toolbox.mutate(mutant)
                repair_op.repair_in_place(mutant, t_max)
                del mutant.fitness.values

        # Evaluate modified offspring
        for ind in offspring:
            if not ind.fitness.valid:
                ind.fitness.values = toolbox.evaluate(ind)

        # Combine elites and offspring to form next generation
        pop = elites + offspring
        hof.update(pop)
        _record_stats(gen, pop)

    elapsed = time.perf_counter() - start_time
    best_ind = list(hof[0])
    best_metrics = evaluate_solution_metrics(
        best_ind, dataset, t_max=t_max, w_cov=cfg.w_cov, w_fault=cfg.w_fault
    )

    return GAResult(
        best_individual=best_ind,
        metrics=best_metrics,
        runtime_sec=elapsed,
        history=history,
        config=cfg,
        t_max=t_max,
    )
