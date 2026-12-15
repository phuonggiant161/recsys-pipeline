"""
Run RecBole experiments of one replicate via the run_recbole() API and save metrics to TSV.

Usage:
    python scripts/recbole_run.py --seed 2020 --all --model all --overwrite
    python scripts/recbole_run.py --seed 2020 --dataset hm_random_keep0.1 --model BPR --overwrite
    python scripts/recbole_run.py --seed 2020 --all --model ItemKNN --filter hm_random --overwrite
    python scripts/recbole_run.py --seed 2020 --all --model Random,Pop          # baselines only
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_RECBOLE_SRC  = _PROJECT_ROOT / "external" / "recbole"
_SCRIPTS_DIR  = Path(__file__).resolve().parent

# external/recbole must be first in sys.path to shadow any installed RecBole
if str(_RECBOLE_SRC) not in sys.path:
    sys.path.insert(0, str(_RECBOLE_SRC))
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

sys.path.insert(0, str(_PROJECT_ROOT))
from src.paths import recbole_dir, results_dir, set_seed, train_seed  # noqa: E402
from selected_artifact import write_artifact, print_artifact as _print_artifact  # noqa: E402

try:
    from recbole.quick_start import run_recbole
    import recbole as _recbole_pkg
    _RECBOLE_MODULE_PATH = Path(_recbole_pkg.__file__).parent
except ImportError as exc:
    raise SystemExit(
        f"ERROR: RecBole not importable ({exc}).\n"
        f"  Expected source at: {_RECBOLE_SRC}"
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MODEL_TO_YAML: dict[str, Path] = {
    "BPR":     _PROJECT_ROOT / "configs" / "recbole" / "bpr.yml",
    "ItemKNN": _PROJECT_ROOT / "configs" / "recbole" / "itemknn.yml",
    "NeuMF":   _PROJECT_ROOT / "configs" / "recbole" / "neumf.yml",
    "LightGCN": _PROJECT_ROOT / "configs" / "recbole" / "lightgcn.yml",
    "SASRec":  _PROJECT_ROOT / "configs" / "recbole" / "sasrec.yaml",
    # Non-personalised baselines (RecBole built-in Random / Pop = MostPop)
    "Random":  _PROJECT_ROOT / "configs" / "recbole" / "random.yml",
    "Pop":     _PROJECT_ROOT / "configs" / "recbole" / "pop.yml",
}
_ALL_MODELS = list(_MODEL_TO_YAML.keys())

# Set in main() once --seed is known.
_SEED: int
_DATA_ROOT: Path
_RESULTS_ROOT: Path
_CHECKPOINT_ROOT: Path

_BASE_METRICS = ["Precision", "Recall", "nDCG", "MAP", "MRR"]
_ALL_COLS     = ["model", "cutoff"] + _BASE_METRICS

_METRIC_MAP = {
    "precision": "Precision",
    "recall":    "Recall",
    "ndcg":      "nDCG",
    "map":       "MAP",
    "mrr":       "MRR",
}



# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def _discover_datasets(filter_str: str | None) -> list[str]:
    """Return sorted dataset names from data/recbole/seed<S>/."""
    datasets = []
    for d in sorted(_DATA_ROOT.iterdir()):
        if not d.is_dir() or (filter_str and filter_str not in d.name):
            continue
        if all((d / f"{d.name}.{s}.inter").exists() for s in ("train", "valid", "test")):
            datasets.append(d.name)
    return datasets


# ---------------------------------------------------------------------------
# Metric parsing
# ---------------------------------------------------------------------------

def _parse_test_result(test_result: dict, model_name: str) -> list[dict]:
    """Parse RecBole test_result into per-cutoff rows."""
    by_cutoff: dict[int, dict] = {}
    for key, val in test_result.items():
        if "@" not in key:
            continue
        metric_raw, cutoff_str = key.rsplit("@", 1)
        col = _METRIC_MAP.get(metric_raw.strip().lower())
        if col is None:
            continue
        cutoff = int(cutoff_str.strip())
        by_cutoff.setdefault(cutoff, {})[col] = float(val)

    rows = []
    for cutoff in sorted(by_cutoff):
        row: dict = {"model": model_name, "cutoff": cutoff}
        for col in _BASE_METRICS:
            row[col] = by_cutoff[cutoff][col]
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Single experiment
# ---------------------------------------------------------------------------

def _run_one(
    dataset: str,
    model_name: str,
    overwrite: bool,
    show_progress_bar: bool,
) -> str:
    out_dir  = _RESULTS_ROOT / dataset / "performance"
    out_file = out_dir / f"{model_name}_recbole.tsv"

    if out_file.exists() and not overwrite:
        print(f"  [SKIP] {out_file.relative_to(_PROJECT_ROOT)} (use --overwrite)")
        return "skip"

    config_path    = _MODEL_TO_YAML[model_name]
    checkpoint_dir = _CHECKPOINT_ROOT / dataset / model_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    data_path = str(_DATA_ROOT) + "/"

    print(f"  RecBole source : {_RECBOLE_MODULE_PATH}")
    print(f"  Config         : {config_path.relative_to(_PROJECT_ROOT)}")
    print(f"  data_path      : {data_path}")
    print(f"  checkpoint_dir : {checkpoint_dir.relative_to(_PROJECT_ROOT)}")
    print(f"  Output         : {out_file.relative_to(_PROJECT_ROOT)}")

    result = run_recbole(
        model=model_name,
        dataset=dataset,
        config_file_list=[str(config_path)],
        config_dict={
            "data_path":      data_path,
            "seed":           train_seed(_SEED),
            "checkpoint_dir": str(checkpoint_dir),
            "show_progress":  show_progress_bar,
        },
        saved=True,
    )

    # Write selected-artifact metadata immediately after training
    checkpoint_path = result.get("checkpoint_path")
    if checkpoint_path:
        _, meta = write_artifact(
            framework="recbole",
            dataset=dataset,
            model=model_name,
            selected_artifact=checkpoint_path,
            artifact_type="checkpoint",
        )
        _print_artifact(meta)

    test_result = result["test_result"]
    rows = _parse_test_result(test_result, model_name)

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=_ALL_COLS)
    df.to_csv(out_file, sep="\t", index=False)

    print(f"\n  Results -> {out_file.relative_to(_PROJECT_ROOT)}")
    print(df.to_string(index=False))
    return "ok"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    valid_names = " | ".join(_ALL_MODELS)
    p = argparse.ArgumentParser(
        description=f"Run RecBole experiments ({valid_names}) and save metrics TSV"
    )
    p.add_argument("--seed", type=int, required=True, help="Thinning seed of the replicate")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", help="Dataset name (must exist in data/recbole/seed<S>/)")
    group.add_argument("--all",     action="store_true",
                       help="Run on all datasets in data/recbole/seed<S>/")
    p.add_argument("--model",    required=True,
                   help=f"Model to run: {valid_names} | all")
    p.add_argument("--filter",   help="(with --all) only datasets whose name contains this substring")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing TSV output (checked per datasetxmodel)")
    p.add_argument(
        "--noprogressbar",
        action="store_true",
        help="Turn off progress bar"
    )
    args = p.parse_args()

    global _SEED, _DATA_ROOT, _RESULTS_ROOT, _CHECKPOINT_ROOT
    _SEED = args.seed
    set_seed(_SEED)
    _DATA_ROOT = recbole_dir(_SEED)
    _RESULTS_ROOT = results_dir(_SEED) / "recbole"
    _CHECKPOINT_ROOT = _RESULTS_ROOT / "_checkpoints"

    # Resolve model list - case-insensitive lookup; comma-separated list allowed
    # (e.g. --model Random,Pop)
    model_arg = args.model.strip().lower()
    _name_map = {k.lower(): k for k in _ALL_MODELS}
    if model_arg == "all":
        models = _ALL_MODELS
    else:
        requested = [m.strip() for m in model_arg.split(",") if m.strip()]
        unknown = [m for m in requested if m not in _name_map]
        if not requested or unknown:
            raise SystemExit(
                f"ERROR: --model must be one of: {valid_names}, all "
                f"(or a comma-separated list). Got: {args.model!r}"
            )
        models = list(dict.fromkeys(_name_map[m] for m in requested))

    # Resolve dataset list
    if args.dataset:
        datasets = [args.dataset]
    else:
        datasets = _discover_datasets(args.filter)

    success = skip = error = 0
    errors: list[tuple[str, str, str]] = []
    experiments = [(ds, m) for ds in datasets for m in models]

    for dataset, model_name in experiments:
        print(f"\n{'='*60}")
        print(f"dataset={dataset}  model={model_name}")
        print("="*60)
        try:
            status = _run_one(
                dataset,
                model_name,
                args.overwrite,
                show_progress_bar=not args.noprogressbar,
            )
            if status == "skip":
                skip += 1
            else:
                success += 1
        except Exception as e:
            msg = str(e)
            print(f"  [ERROR] {msg}")
            errors.append((dataset, model_name, msg))
            error += 1

    if len(experiments) > 1:
        print(f"\n{'='*60}")
        print(f"Summary: {success} success, {skip} skip, {error} error")
        if errors:
            for ds, m, msg in errors:
                print(f"  FAIL  dataset={ds}  model={m}  config={_MODEL_TO_YAML[m].name}")
                print(f"        {msg.splitlines()[0][:120]}")
        print("="*60)


if __name__ == "__main__":
    main()
