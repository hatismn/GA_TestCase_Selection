"""Download, clean, standardize, and load authentic SIR benchmark datasets.

Source:
    Software-artifact Infrastructure Repository (SIR) programs (`flex`, `sed`,
    `grep`, `gzip`) extracted from the peer-reviewed replication package
    AntonioTrovato/SelectQA (https://github.com/AntonioTrovato/SelectQA),
    following the benchmark setup of Yoo & Harman (2007, 2010, 2012).
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SELECTQA_BASE_URL,
    SELECTQA_REPO_URL,
    SIR_PROGRAMS,
)


@dataclass
class BenchmarkDataset:
    """In-memory representation of a preprocessed SIR test-case selection dataset."""

    name: str
    test_ids: List[str]
    costs: np.ndarray
    total_cost: float
    n_tests: int
    n_statements: int
    n_faults: int
    cov_masks: List[int]
    fault_masks: List[int]
    cov_counts: np.ndarray
    fault_counts: np.ndarray
    meta: Dict

    def efficiency_ratios(self, w_cov: float, w_fault: float) -> np.ndarray:
        """Compute individual efficiency-per-cost ratio r_i = e_i / c_i."""
        cov_contrib = (
            self.cov_counts / self.n_statements
            if self.n_statements > 0
            else np.zeros(self.n_tests, dtype=np.float64)
        )
        fault_contrib = (
            self.fault_counts / self.n_faults
            if self.n_faults > 0
            else np.zeros(self.n_tests, dtype=np.float64)
        )
        e_i = w_cov * cov_contrib + w_fault * fault_contrib
        return e_i / self.costs


def _raw_urls(program: str) -> Dict[str, str]:
    return {
        "costs.txt": f"{SELECTQA_BASE_URL}/MATLAB/{program}_costs.txt",
        "coverage.txt": f"{SELECTQA_BASE_URL}/MATLAB/{program}_coverage.txt",
        "fault-matrix.txt": f"{SELECTQA_BASE_URL}/SIR_Programs/{program}/fault-matrix.txt",
    }


def download_raw_sir_program(program: str, force: bool = False) -> Path:
    """Download raw SIR files for a single program into data/raw/<program>/."""
    if program not in SIR_PROGRAMS:
        raise ValueError(f"Unsupported SIR program: {program}. Expected one of {SIR_PROGRAMS}.")

    raw_dir = RAW_DATA_DIR / program
    raw_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in _raw_urls(program).items():
        dest = raw_dir / filename
        if dest.exists() and not force:
            continue
        with urllib.request.urlopen(url, timeout=60) as resp:
            content = resp.read()
        dest.write_bytes(content)

    return raw_dir


def preprocess_sir_program(program: str, force_download: bool = False) -> Dict:
    """Clean and convert raw SIR files into standardized processed matrices."""
    raw_dir = download_raw_sir_program(program, force=force_download)

    raw_costs_text = (raw_dir / "costs.txt").read_text(encoding="utf-8").strip()
    costs_all = [float(x) for x in raw_costs_text.split(",") if x.strip()]

    cov_lines_all = [
        line.strip()
        for line in (raw_dir / "coverage.txt").read_text(encoding="utf-8").splitlines()
    ]
    # Remove trailing completely blank lines only if they exceed costs count
    while cov_lines_all and cov_lines_all[-1] == "" and len(cov_lines_all) > len(costs_all):
        cov_lines_all.pop()

    fm_lines_all = [
        line.strip()
        for line in (raw_dir / "fault-matrix.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    n_aligned = min(len(costs_all), len(cov_lines_all), len(fm_lines_all))
    n_fault_cols_raw = len(fm_lines_all[0]) if fm_lines_all else 0

    dropped_zero_cost: List[int] = []
    valid_indices: List[int] = []
    parsed_cov_sets: List[List[str]] = []
    parsed_fault_rows: List[List[int]] = []
    valid_costs: List[float] = []

    for idx in range(n_aligned):
        cost_val = costs_all[idx]
        cov_tokens = [tok.strip() for tok in cov_lines_all[idx].split(",") if tok.strip()]
        fault_row = [1 if ch == "1" else 0 for ch in fm_lines_all[idx]]

        if cost_val <= 0:
            dropped_zero_cost.append(idx)
            continue

        valid_indices.append(idx)
        valid_costs.append(cost_val)
        parsed_cov_sets.append(cov_tokens)
        parsed_fault_rows.append(fault_row)

    # Build dense statement universe U_total
    unique_statements = sorted(
        {stmt for stmts in parsed_cov_sets for stmt in stmts},
        key=lambda s: (int(s) if s.isdigit() else 10**9, s),
    )
    stmt_to_col = {stmt: col for col, stmt in enumerate(unique_statements)}
    n_tests = len(valid_indices)
    n_statements = len(unique_statements)

    cov_matrix = np.zeros((n_tests, n_statements), dtype=np.uint8)
    for r, stmts in enumerate(parsed_cov_sets):
        for stmt in stmts:
            cov_matrix[r, stmt_to_col[stmt]] = 1

    # Keep only faults detectable by at least one valid test case (F_total)
    fault_matrix_raw = np.array(parsed_fault_rows, dtype=np.uint8)
    detectable_fault_cols = [
        col for col in range(n_fault_cols_raw) if int(fault_matrix_raw[:, col].sum()) > 0
    ]
    fault_matrix = fault_matrix_raw[:, detectable_fault_cols]
    n_faults = fault_matrix.shape[1]

    out_dir = PROCESSED_DATA_DIR / program
    out_dir.mkdir(parents=True, exist_ok=True)

    test_ids = [f"T{orig_idx + 1}" for orig_idx in valid_indices]
    costs_arr = np.array(valid_costs, dtype=np.float64)

    tests_df = pd.DataFrame(
        {
            "test_id": test_ids,
            "original_index": valid_indices,
            "cost": costs_arr,
            "num_statements": cov_matrix.sum(axis=1).astype(int),
            "num_faults": fault_matrix.sum(axis=1).astype(int),
        }
    )
    tests_df.to_csv(out_dir / "tests.csv", index=False)

    # Pack coverage matrix bits for compact storage & fast loading
    packed_cov = np.packbits(cov_matrix, axis=1)
    np.savez_compressed(
        out_dir / "coverage_matrix.npz",
        packed_bits=packed_cov,
        n_tests=np.int64(n_tests),
        n_statements=np.int64(n_statements),
    )

    np.save(out_dir / "fault_matrix.npy", fault_matrix)
    fault_df = pd.DataFrame(
        fault_matrix,
        columns=[f"F{col + 1}" for col in detectable_fault_cols],
    )
    fault_df.insert(0, "test_id", test_ids)
    fault_df.to_csv(out_dir / "fault_matrix.csv", index=False)

    meta = {
        "program": program,
        "benchmark_suite": "SIR (Software-artifact Infrastructure Repository)",
        "source_repository": SELECTQA_REPO_URL,
        "source_urls": _raw_urls(program),
        "raw_counts": {
            "costs": len(costs_all),
            "coverage": len(cov_lines_all),
            "fault_matrix": len(fm_lines_all),
            "aligned": n_aligned,
            "raw_fault_columns": n_fault_cols_raw,
        },
        "cleaning_log": {
            "dropped_zero_cost_indices": dropped_zero_cost,
            "dropped_zero_cost_count": len(dropped_zero_cost),
            "detectable_fault_columns_0based": detectable_fault_cols,
        },
        "n_tests": n_tests,
        "n_statements": n_statements,
        "n_faults": n_faults,
        "total_cost": float(costs_arr.sum()),
        "cost_unit": "gcov executed statement/block count (hardware-independent execution time proxy per Yoo & Harman)",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def prepare_all_datasets(force_download: bool = False) -> Dict[str, Dict]:
    """Download and preprocess all 4 SIR benchmark datasets."""
    summary: Dict[str, Dict] = {}
    for prog in SIR_PROGRAMS:
        summary[prog] = preprocess_sir_program(prog, force_download=force_download)
    return summary


def _rows_to_bitmasks(binary_matrix: np.ndarray) -> List[int]:
    """Convert each binary row into a Python arbitrary-precision integer bitmask."""
    masks: List[int] = []
    # Pack bits in big-endian byte order and convert directly via int.from_bytes
    packed = np.packbits(binary_matrix, axis=1)
    for row in packed:
        masks.append(int.from_bytes(row.tobytes(), byteorder="big"))
    return masks


def load_dataset(program: str) -> BenchmarkDataset:
    """Load a preprocessed SIR dataset from data/processed/<program>/."""
    if program not in SIR_PROGRAMS:
        raise ValueError(f"Unsupported SIR program: {program}. Expected one of {SIR_PROGRAMS}.")

    proc_dir = PROCESSED_DATA_DIR / program
    if not (proc_dir / "meta.json").exists():
        preprocess_sir_program(program)

    meta = json.loads((proc_dir / "meta.json").read_text(encoding="utf-8"))
    tests_df = pd.read_csv(proc_dir / "tests.csv")
    cov_npz = np.load(proc_dir / "coverage_matrix.npz")
    packed_cov = cov_npz["packed_bits"]
    n_statements = int(cov_npz["n_statements"])
    cov_matrix = np.unpackbits(packed_cov, axis=1)[:, :n_statements]
    fault_matrix = np.load(proc_dir / "fault_matrix.npy")

    cov_masks = _rows_to_bitmasks(cov_matrix)
    fault_masks = _rows_to_bitmasks(fault_matrix)

    costs = tests_df["cost"].to_numpy(dtype=np.float64)
    return BenchmarkDataset(
        name=program,
        test_ids=tests_df["test_id"].tolist(),
        costs=costs,
        total_cost=float(costs.sum()),
        n_tests=len(costs),
        n_statements=n_statements,
        n_faults=int(fault_matrix.shape[1]),
        cov_masks=cov_masks,
        fault_masks=fault_masks,
        cov_counts=tests_df["num_statements"].to_numpy(dtype=np.float64),
        fault_counts=tests_df["num_faults"].to_numpy(dtype=np.float64),
        meta=meta,
    )


if __name__ == "__main__":
    results = prepare_all_datasets()
    for name, info in results.items():
        print(
            f"[{name}] N={info['n_tests']}, |U_total|={info['n_statements']}, "
            f"|F_total|={info['n_faults']}, T_total={info['total_cost']:.0f}, "
            f"dropped_zero_cost={info['cleaning_log']['dropped_zero_cost_count']}"
        )
