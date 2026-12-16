"""Experimental benchmark runner: 30 independent runs x 4 T_max budgets x 4 SIR programs."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from src.baselines import run_full_suite, run_greedy, run_random
from src.config import (
    GAConfig,
    NUM_INDEPENDENT_RUNS,
    SIR_PROGRAMS,
    TABLES_DIR,
    TIME_BUDGET_RATIOS,
)
from src.data_loader import BenchmarkDataset, load_dataset
from src.ga_solver import GAResult, run_ga


def _run_ga_worker(args: Tuple[BenchmarkDataset, float, GAConfig]) -> Tuple[int, GAResult]:
    """Top-level worker for parallelizing independent GA runs across CPU cores."""
    dataset, t_max, run_cfg = args
    return run_cfg.seed, run_ga(dataset, t_max=t_max, config=run_cfg)


def run_benchmark_suite(
    programs: Iterable[str] = SIR_PROGRAMS,
    budget_ratios: Iterable[float] = TIME_BUDGET_RATIOS,
    n_runs: int = NUM_INDEPENDENT_RUNS,
    base_config: GAConfig | None = None,
    output_tables_dir: Path = TABLES_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute full experimental matrix and export raw, summary, and convergence CSV/MD."""
    cfg_base = base_config or GAConfig()
    output_tables_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: List[Dict] = []
    conv_rows: List[Dict] = []

    for program in programs:
        dataset = load_dataset(program)
        print(
            f"\n=== Running SIR benchmark: {program} "
            f"(N={dataset.n_tests}, |U|={dataset.n_statements}, |F|={dataset.n_faults}) ==="
        )

        # 1. Full Test Suite reference (100%)
        full_res = run_full_suite(dataset, w_cov=cfg_base.w_cov, w_fault=cfg_base.w_fault)
        raw_rows.append(
            {
                "program": program,
                "budget_pct": 100,
                "algorithm": full_res.algorithm,
                "run": 0,
                "fitness": full_res.metrics.fitness,
                "coverage_pct": full_res.metrics.coverage_rate * 100.0,
                "fault_pct": full_res.metrics.fault_rate * 100.0,
                "cost_pct": full_res.metrics.cost_ratio * 100.0,
                "selected_count": full_res.metrics.selected_count,
                "runtime_sec": full_res.runtime_sec,
                "feasible": full_res.metrics.is_feasible,
            }
        )

        for ratio in budget_ratios:
            budget_pct = int(round(ratio * 100))
            t_max = ratio * dataset.total_cost

            # 2. Deterministic Standard Efficiency Greedy
            greedy_res = run_greedy(
                dataset, t_max=t_max, w_cov=cfg_base.w_cov, w_fault=cfg_base.w_fault
            )
            raw_rows.append(
                {
                    "program": program,
                    "budget_pct": budget_pct,
                    "algorithm": greedy_res.algorithm,
                    "run": 0,
                    "fitness": greedy_res.metrics.fitness,
                    "coverage_pct": greedy_res.metrics.coverage_rate * 100.0,
                    "fault_pct": greedy_res.metrics.fault_rate * 100.0,
                    "cost_pct": greedy_res.metrics.cost_ratio * 100.0,
                    "selected_count": greedy_res.metrics.selected_count,
                    "runtime_sec": greedy_res.runtime_sec,
                    "feasible": greedy_res.metrics.is_feasible,
                }
            )

            # 3. Random Selection (n_runs independent seeds)
            for seed in range(n_runs):
                rand_res = run_random(
                    dataset,
                    t_max=t_max,
                    w_cov=cfg_base.w_cov,
                    w_fault=cfg_base.w_fault,
                    seed=seed,
                )
                raw_rows.append(
                    {
                        "program": program,
                        "budget_pct": budget_pct,
                        "algorithm": rand_res.algorithm,
                        "run": seed,
                        "fitness": rand_res.metrics.fitness,
                        "coverage_pct": rand_res.metrics.coverage_rate * 100.0,
                        "fault_pct": rand_res.metrics.fault_rate * 100.0,
                        "cost_pct": rand_res.metrics.cost_ratio * 100.0,
                        "selected_count": rand_res.metrics.selected_count,
                        "runtime_sec": rand_res.runtime_sec,
                        "feasible": rand_res.metrics.is_feasible,
                    }
                )

            # 4. GA (DEAP 1.4.3) — n_runs independent seeds (parallelized across CPU cores)
            ga_best_histories = []
            ga_avg_histories = []
            worker_args = [
                (dataset, t_max, replace(cfg_base, seed=seed))
                for seed in range(n_runs)
            ]
            max_workers = max(1, min(os.cpu_count() or 1, n_runs))
            if max_workers > 1 and n_runs > 1:
                with ProcessPoolExecutor(max_workers=max_workers) as pool:
                    ga_outputs = list(pool.map(_run_ga_worker, worker_args))
            else:
                ga_outputs = [_run_ga_worker(a) for a in worker_args]

            for seed, ga_res in ga_outputs:
                assert ga_res.metrics.is_feasible, (
                    f"Infeasible GA solution on {program} @ {budget_pct}% (seed={seed})"
                )
                raw_rows.append(
                    {
                        "program": program,
                        "budget_pct": budget_pct,
                        "algorithm": "GA (DEAP 1.4.3)",
                        "run": seed,
                        "fitness": ga_res.metrics.fitness,
                        "coverage_pct": ga_res.metrics.coverage_rate * 100.0,
                        "fault_pct": ga_res.metrics.fault_rate * 100.0,
                        "cost_pct": ga_res.metrics.cost_ratio * 100.0,
                        "selected_count": ga_res.metrics.selected_count,
                        "runtime_sec": ga_res.runtime_sec,
                        "feasible": ga_res.metrics.is_feasible,
                    }
                )
                ga_best_histories.append(ga_res.history["best_fitness"])
                ga_avg_histories.append(ga_res.history["avg_fitness"])

            best_arr = np.array(ga_best_histories, dtype=np.float64)
            avg_arr = np.array(ga_avg_histories, dtype=np.float64)
            for gen_idx in range(best_arr.shape[1]):
                conv_rows.append(
                    {
                        "program": program,
                        "budget_pct": budget_pct,
                        "gen": gen_idx,
                        "best_mean": float(best_arr[:, gen_idx].mean()),
                        "best_std": float(best_arr[:, gen_idx].std(ddof=1) if n_runs > 1 else 0.0),
                        "avg_mean": float(avg_arr[:, gen_idx].mean()),
                        "avg_std": float(avg_arr[:, gen_idx].std(ddof=1) if n_runs > 1 else 0.0),
                    }
                )

            print(
                f"  [{program} @ {budget_pct}%] "
                f"GA Fitness={best_arr[:, -1].mean():.4f}±{best_arr[:, -1].std(ddof=1) if n_runs > 1 else 0.0:.4f} | "
                f"Greedy={greedy_res.metrics.fitness:.4f}"
            )

    raw_df = pd.DataFrame(raw_rows)
    conv_df = pd.DataFrame(conv_rows)

    # Aggregate Mean ± Std summary table
    summary_df = (
        raw_df.groupby(["program", "budget_pct", "algorithm"], sort=False)
        .agg(
            runs=("run", "count"),
            fitness_mean=("fitness", "mean"),
            fitness_std=("fitness", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
            coverage_mean=("coverage_pct", "mean"),
            coverage_std=("coverage_pct", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
            fault_mean=("fault_pct", "mean"),
            fault_std=("fault_pct", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
            cost_mean=("cost_pct", "mean"),
            selected_mean=("selected_count", "mean"),
            runtime_mean_sec=("runtime_sec", "mean"),
            runtime_std_sec=("runtime_sec", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
            all_feasible=("feasible", "all"),
        )
        .reset_index()
    )

    raw_df.to_csv(output_tables_dir / "raw_runs.csv", index=False)
    summary_df.to_csv(output_tables_dir / "summary_results.csv", index=False)
    conv_df.to_csv(output_tables_dir / "ga_convergence.csv", index=False)

    _export_markdown_summary(summary_df, output_tables_dir / "summary_results.md")
    return raw_df, summary_df, conv_df


def _export_markdown_summary(summary_df: pd.DataFrame, md_path: Path) -> None:
    """Export a slide-ready Markdown table of experimental results (Mean ± Std)."""
    lines: List[str] = [
        "# Bảng Tổng Hợp Kết Quả Thực Nghiệm (SIR Benchmark — 30 Lần Chạy Độc Lập)",
        "",
        "*(Tham số GA: N_pop=100, N_gen=100, P_c=0.8, P_m=0.2, Tournament k=3, Uniform CX, FlipBit, HallOfFame(2), w1=0.7, w2=0.3)*",
        "",
        "| Chương trình | T_max (%) | Thuật toán | Fitness (Mean ± Std) | Độ phủ (%) | Bắt lỗi (%) | Chi phí dùng (%) | Số test chọn | Thời gian chạy (s) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, row in summary_df.iterrows():
        lines.append(
            f"| `{row['program']}` | {int(row['budget_pct'])}% | {row['algorithm']} "
            f"| {row['fitness_mean']:.4f} ± {row['fitness_std']:.4f} "
            f"| {row['coverage_mean']:.2f} ± {row['coverage_std']:.2f} "
            f"| {row['fault_mean']:.2f} ± {row['fault_std']:.2f} "
            f"| {row['cost_mean']:.2f}% "
            f"| {row['selected_mean']:.1f} "
            f"| {row['runtime_mean_sec']:.4f} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
