"""Seed-dependent locations shared by every pipeline script.

One replicate = one thinning seed S. Everything a replicate produces lives in
a folder named after that seed:

    data/processed/seed<S>/      thinned data sets (Elliot .tsv + .csv)
    data/recbole/seed<S>/        the same data in RecBole atomic format
    data/reports/seed<S>/        sparsity summaries
    results/runs/seed<S>/        model outputs (elliot/, recbole/, ...)
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
RECBOLE_ROOT = PROJECT_ROOT / "data" / "recbole"
REPORTS_ROOT = PROJECT_ROOT / "data" / "reports"
RUNS_ROOT = PROJECT_ROOT / "results" / "runs"


def run_name(seed: int) -> str:
    return f"seed{seed}"


def processed_dir(seed: int) -> Path:
    return PROCESSED_ROOT / run_name(seed)


def recbole_dir(seed: int) -> Path:
    return RECBOLE_ROOT / run_name(seed)


def reports_dir(seed: int) -> Path:
    return REPORTS_ROOT / run_name(seed)


def results_dir(seed: int) -> Path:
    return RUNS_ROOT / run_name(seed)


def train_seed(seed: int) -> int:
    """Seed used for model training in the replicate with thinning seed `seed`."""
    return seed + 5


def discover_runs() -> list[int]:
    """Seeds that have results under results/runs/, ascending."""
    if not RUNS_ROOT.exists():
        return []
    return sorted(int(p.name[4:]) for p in RUNS_ROOT.iterdir()
                  if p.is_dir() and p.name.startswith("seed") and p.name[4:].isdigit())


# -- Seed propagation to subprocesses (Elliot, RecBole, ...) ------------------
SEED_ENV = "RECSYS_SEED"


def set_seed(seed: int) -> None:
    """Select the active replicate for this process and all child processes."""
    os.environ[SEED_ENV] = str(seed)


def active_seed() -> int:
    value = os.environ.get(SEED_ENV)
    if value is None:
        raise SystemExit("No replicate selected: pass --seed <S> (sets RECSYS_SEED).")
    return int(value)


def active_results_dir() -> Path:
    return results_dir(active_seed())
