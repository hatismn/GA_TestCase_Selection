"""CLI entry point to run full SIR experiments and export tables + figures to outputs/."""

from __future__ import annotations

import argparse

from src.config import (
    FIGURES_DIR,
    GAConfig,
    NUM_INDEPENDENT_RUNS,
    SIR_PROGRAMS,
    TABLES_DIR,
    TIME_BUDGET_RATIOS,
)
from src.experiments import run_benchmark_suite
from src.plotting import plot_all_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GA Test Case Selection benchmarks on SIR programs (30 independent runs)."
    )
    parser.add_argument(
        "--programs",
        nargs="+",
        default=list(SIR_PROGRAMS),
        choices=list(SIR_PROGRAMS),
        help="SIR programs to benchmark (default: flex sed grep gzip).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=NUM_INDEPENDENT_RUNS,
        help="Number of independent runs per (program, T_max) configuration (default: 30).",
    )
    parser.add_argument("--pop-size", type=int, default=100, help="GA population size.")
    parser.add_argument("--n-gen", type=int, default=100, help="GA generations.")
    parser.add_argument("--w-cov", type=float, default=0.7, help="Coverage weight w1.")
    parser.add_argument("--w-fault", type=float, default=0.3, help="Fault detection weight w2.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = GAConfig(
        pop_size=args.pop_size,
        n_gen=args.n_gen,
        w_cov=args.w_cov,
        w_fault=args.w_fault,
    )
    _, summary_df, conv_df = run_benchmark_suite(
        programs=args.programs,
        budget_ratios=TIME_BUDGET_RATIOS,
        n_runs=args.runs,
        base_config=cfg,
        output_tables_dir=TABLES_DIR,
    )
    saved_figs = plot_all_figures(
        summary_df, conv_df, figures_dir=FIGURES_DIR, programs=args.programs
    )
    print(f"\nExported tables to: {TABLES_DIR}")
    print(f"Exported {len(saved_figs)} high-res figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
