"""High-resolution (300 DPI) Matplotlib visualizations for slides and reports."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, SIR_PROGRAMS

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

ALGO_ORDER = ["GA (DEAP 1.4.3)", "Greedy Heuristic", "Random Selection"]
ALGO_COLORS = {
    "GA (DEAP 1.4.3)": "#1f77b4",
    "Greedy Heuristic": "#ff7f0e",
    "Random Selection": "#2ca02c",
}
BUDGET_COLORS = {
    20: "#d62728",
    40: "#ff7f0e",
    60: "#1f77b4",
    80: "#2ca02c",
}


def plot_all_figures(
    summary_df: pd.DataFrame,
    conv_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    programs: Iterable[str] = SIR_PROGRAMS,
) -> List[Path]:
    """Generate convergence and comparison plots (per program + 2x2 overview)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    prog_list = [p for p in programs if p in summary_df["program"].unique()]
    saved: List[Path] = []

    # 1. Per-program convergence plots
    for prog in prog_list:
        out_path = figures_dir / f"convergence_{prog}.png"
        _plot_convergence_single(conv_df[conv_df["program"] == prog], prog, out_path)
        saved.append(out_path)

    # 2. Combined 2x2 convergence overview
    if len(prog_list) > 1:
        out_path = figures_dir / "convergence_all_programs.png"
        _plot_convergence_grid(conv_df, prog_list, out_path)
        saved.append(out_path)

    # 3. Per-program Coverage & Fault comparison bar charts
    for prog in prog_list:
        sub = summary_df[summary_df["program"] == prog]
        cov_path = figures_dir / f"comparison_coverage_{prog}.png"
        _plot_metric_comparison_single(
            sub, prog, "coverage_mean", "coverage_std", "Độ phủ câu lệnh (%)", cov_path
        )
        saved.append(cov_path)

        fault_path = figures_dir / f"comparison_fault_{prog}.png"
        _plot_metric_comparison_single(
            sub, prog, "fault_mean", "fault_std", "Tỷ lệ phát hiện lỗi (%)", fault_path
        )
        saved.append(fault_path)

    # 4. Combined 2x2 comparison overviews (Coverage, Fault Detection, Fitness)
    if len(prog_list) > 1:
        for metric_col, std_col, ylabel, fname in [
            ("coverage_mean", "coverage_std", "Độ phủ câu lệnh (%)", "comparison_coverage_all.png"),
            ("fault_mean", "fault_std", "Tỷ lệ phát hiện lỗi (%)", "comparison_fault_all.png"),
            ("fitness_mean", "fitness_std", "Giá trị Fitness", "comparison_fitness_all.png"),
        ]:
            out_path = figures_dir / fname
            _plot_metric_comparison_grid(
                summary_df, prog_list, metric_col, std_col, ylabel, out_path
            )
            saved.append(out_path)

    return saved


def _plot_convergence_single(df: pd.DataFrame, program: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for budget_pct in sorted(df["budget_pct"].unique()):
        sub = df[df["budget_pct"] == budget_pct].sort_values("gen")
        color = BUDGET_COLORS.get(int(budget_pct), None)
        ax.plot(
            sub["gen"],
            sub["best_mean"],
            label=f"T_max = {int(budget_pct)}% (Best)",
            color=color,
            linewidth=2.0,
        )
        ax.fill_between(
            sub["gen"],
            sub["best_mean"] - sub["best_std"],
            np.minimum(1.0, sub["best_mean"] + sub["best_std"]),
            color=color,
            alpha=0.15,
        )

    ax.set_title(f"Đường hội tụ Fitness của GA (DEAP 1.4.3) — SIR `{program}`")
    ax.set_xlabel("Thế hệ (Generation)")
    ax.set_ylabel("Best Fitness (Mean ± 1 Std, 30 runs)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_convergence_grid(
    conv_df: pd.DataFrame, programs: List[str], out_path: Path
) -> None:
    nrows = int(np.ceil(len(programs) / 2))
    fig, axes = plt.subplots(nrows, 2, figsize=(12, 4.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, prog in zip(axes_flat, programs):
        df = conv_df[conv_df["program"] == prog]
        for budget_pct in sorted(df["budget_pct"].unique()):
            sub = df[df["budget_pct"] == budget_pct].sort_values("gen")
            color = BUDGET_COLORS.get(int(budget_pct), None)
            ax.plot(
                sub["gen"],
                sub["best_mean"],
                label=f"T_max = {int(budget_pct)}%",
                color=color,
                linewidth=1.8,
            )
            ax.fill_between(
                sub["gen"],
                sub["best_mean"] - sub["best_std"],
                np.minimum(1.0, sub["best_mean"] + sub["best_std"]),
                color=color,
                alpha=0.15,
            )
        ax.set_title(f"SIR `{prog}`")
        ax.set_xlabel("Thế hệ (Generation)")
        ax.set_ylabel("Best Fitness")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8)

    for ax in axes_flat[len(programs) :]:
        ax.axis("off")

    fig.suptitle(
        "Đường hội tụ Best Fitness của GA (DEAP 1.4.3) trên 4 bộ SIR (Mean ± Std, 30 runs)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _draw_grouped_bars(
    ax,
    sub_df: pd.DataFrame,
    metric_col: str,
    std_col: str,
    ylabel: str,
    title: str,
) -> None:
    budgets = sorted([int(b) for b in sub_df["budget_pct"].unique() if int(b) < 100])
    x = np.arange(len(budgets))
    width = 0.25

    for idx, algo in enumerate(ALGO_ORDER):
        means = []
        stds = []
        for b in budgets:
            row = sub_df[(sub_df["budget_pct"] == b) & (sub_df["algorithm"] == algo)]
            means.append(float(row[metric_col].iloc[0]) if not row.empty else 0.0)
            stds.append(float(row[std_col].iloc[0]) if not row.empty else 0.0)

        offset = (idx - 1) * width
        ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=algo,
            color=ALGO_COLORS[algo],
            alpha=0.9,
        )

    # Full Test Suite reference line (100% or 1.0)
    ref_val = 1.0 if metric_col == "fitness_mean" else 100.0
    ax.axhline(
        ref_val,
        color="#444444",
        linestyle="--",
        linewidth=1.3,
        label=f"Full Test Suite ({'1.00' if ref_val == 1.0 else '100%'})",
    )

    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}%" for b in budgets])
    ax.set_xlabel("Ngân sách thời gian T_max (% tổng thời gian gốc)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, ref_val * 1.12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)


def _plot_metric_comparison_single(
    sub_df: pd.DataFrame,
    program: str,
    metric_col: str,
    std_col: str,
    ylabel: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    _draw_grouped_bars(
        ax,
        sub_df,
        metric_col,
        std_col,
        ylabel,
        f"So sánh {ylabel} theo T_max — SIR `{program}`",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_metric_comparison_grid(
    summary_df: pd.DataFrame,
    programs: List[str],
    metric_col: str,
    std_col: str,
    ylabel: str,
    out_path: Path,
) -> None:
    nrows = int(np.ceil(len(programs) / 2))
    fig, axes = plt.subplots(nrows, 2, figsize=(12.5, 4.5 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, prog in zip(axes_flat, programs):
        _draw_grouped_bars(
            ax,
            summary_df[summary_df["program"] == prog],
            metric_col,
            std_col,
            ylabel,
            f"SIR `{prog}`",
        )

    for ax in axes_flat[len(programs) :]:
        ax.axis("off")

    fig.suptitle(
        f"So sánh {ylabel} giữa GA (DEAP 1.4.3), Greedy và Random trên 4 bộ SIR (30 runs)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
