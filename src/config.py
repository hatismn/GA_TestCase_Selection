"""Project configuration, default GA hyperparameters, and SIR dataset metadata."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

SIR_PROGRAMS = ("flex", "sed", "grep", "gzip")

SELECTQA_BASE_URL = (
    "https://raw.githubusercontent.com/AntonioTrovato/SelectQA/main"
)
SELECTQA_REPO_URL = "https://github.com/AntonioTrovato/SelectQA"

TIME_BUDGET_RATIOS = (0.20, 0.40, 0.60, 0.80)
NUM_INDEPENDENT_RUNS = 30
DEFAULT_SEEDS = tuple(range(NUM_INDEPENDENT_RUNS))


@dataclass(frozen=True)
class GAConfig:
    """Hyperparameters for the Binary Genetic Algorithm (Engelbrecht, 2nd ed.)."""

    pop_size: int = 100
    n_gen: int = 100
    cx_prob: float = 0.8
    mut_prob: float = 0.2
    cx_indpb: float = 0.5
    tournament_size: int = 3
    elitism_size: int = 2  # HallOfFame(2)
    w_cov: float = 0.7
    w_fault: float = 0.3
    seed: int = 0
