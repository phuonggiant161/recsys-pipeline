"""
Generate Elliot config files (.yml) for one replicate from data/processed/seed<S>/
into external/elliot/config_files/seed<S>/.

Path resolution in Elliot:
- train_path, valid_path, test_path, attribute_file are resolved from the config
  directory (config_files/seed<S>/), so they need a ../../../../ prefix to reach
  the project root.
- path_output_rec_result, path_output_rec_performance and path_log_folder are
  resolved from the CWD (external/elliot/), so they need a ../../ prefix.

Usage:
    python scripts/generate_elliot_configs.py --seed 2020 --model ItemKNN VSM
    python scripts/generate_elliot_configs.py --seed 2020 --model ItemKNN --filter hm_random --overwrite
"""
import argparse
import sys
from pathlib import Path
from typing import Callable, NamedTuple, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.paths import PROCESSED_ROOT, processed_dir, results_dir, run_name  # noqa: E402

CONFIG_ROOT = PROJECT_ROOT / "external" / "elliot" / "config_files"

# Set in main() once --seed is known.
PROCESSED_DIR: Path
CONFIG_OUT_DIR: Path
_DATA: str            # data path as seen from config_files/seed<S>/
_RECS_FROM_CWD: str   # results path as seen from external/elliot/

# Shared item attribute files (one per dataset, seed-independent).
_SHARED_ATTR: dict[str, str] = {
    "hm":     "../../../../data/processed/hm_item_attributes.tsv",
    "amazon": "../../../../data/processed/amazon_item_attributes.tsv",
}


def _attr_path_for(folder_name: str) -> str:
    """Return attribute_file path for a given experiment folder."""
    for prefix, path in _SHARED_ATTR.items():
        if folder_name == prefix or folder_name.startswith(prefix + "_"):
            return path
    return f"{_DATA}/{folder_name}/item_attributes.tsv"


def _attr_local_path_for(folder_name: str) -> Path:
    """Return the absolute Path of the attribute file for preflight checks."""
    for prefix in _SHARED_ATTR:
        if folder_name == prefix or folder_name.startswith(prefix + "_"):
            return PROCESSED_ROOT / f"{prefix}_item_attributes.tsv"
    return PROCESSED_DIR / folder_name / "item_attributes.tsv"


# -- Model definition ----------------------------------------------------------

class _Model(NamedTuple):
    suffix: str
    # Returns indented YAML block for under `models:` (4-space indent)
    models_yaml: Callable[[str], str]
    # Returns extra YAML to append inside data_config: after test_path ("" = nothing)
    data_config_extra: Callable[[str], str]
    # Returns None if folder is ready; error message string if not
    preflight: Callable[[str], Optional[str]]


# -- ItemKNN -------------------------------------------------------------------

def _itemknn_models_yaml(_: str) -> str:
    return """\
    ItemKNN:
      meta:
        save_recs: True
      neighbors: 40
      similarity: cosine"""


ITEMKNN = _Model(
    suffix="itemknn",
    models_yaml=_itemknn_models_yaml,
    data_config_extra=lambda _: "",
    preflight=lambda _: None,
)


# -- VSM -----------------------------------------------------------------------

def _vsm_models_yaml(_: str) -> str:
    return """\
    VSM:
      meta:
        save_recs: True
      similarity: cosine"""


def _vsm_data_config_extra(folder_name: str) -> str:
    return (
        "\n    side_information:\n"
        "    - dataloader: ItemAttributes\n"
        f"      attribute_file: {_attr_path_for(folder_name)}"
    )


def _vsm_preflight(folder_name: str) -> Optional[str]:
    attr_file = _attr_local_path_for(folder_name)
    if not attr_file.exists():
        # Build the hint based on whether this is a known shared-attr dataset
        for prefix in _SHARED_ATTR:
            if folder_name == prefix or folder_name.startswith(prefix + "_"):
                return (
                    f"Missing data/processed/{prefix}_item_attributes.tsv - run first:\n"
                    f"  python scripts/build_vsm_item_attributes.py "
                    f"--metadata-path data/raw/metadata_{prefix}.csv "
                    f"--global-output data/processed/{prefix}_item_attributes.tsv "
                    f"--dataset {prefix}"
                )
        return (
            f"Missing item_attributes.tsv for {folder_name} - run first:\n"
            f"  python scripts/build_vsm_item_attributes.py "
            f"--metadata-path <metadata.csv> --dataset-dir data/processed/{folder_name}"
        )
    return None


VSM = _Model(
    suffix="vsm",
    models_yaml=_vsm_models_yaml,
    data_config_extra=_vsm_data_config_extra,
    preflight=_vsm_preflight,
)


# -- Registry ------------------------------------------------------------------
# Keys are lowercase; --model flag is matched case-insensitively.

MODELS: dict[str, _Model] = {
    "itemknn": ITEMKNN,
    "vsm":     VSM,
}


# -- Config builder ------------------------------------------------------------

def _build_config(folder_name: str, model: _Model) -> str:
    data_extra = model.data_config_extra(folder_name)
    models_block = model.models_yaml(folder_name)
    return f"""\
experiment:
  dataset: {folder_name}

  data_config:
    strategy: fixed
    train_path: {_DATA}/{folder_name}/train.tsv
    validation_path: {_DATA}/{folder_name}/valid.tsv
    test_path: {_DATA}/{folder_name}/test.tsv{data_extra}

  top_k: 50

  evaluation:
    cutoffs: [10, 20, 50]
    simple_metrics:
      - Precision
      - Recall
      - nDCG
      - MAP
      - MRR
      - SEntropy
      - Gini
      - ItemCoverage
      - ARP
      - APLT
      - Recall_pop1
      - Recall_pop2_5
      - Recall_pop6_10
      - Recall_pop11_20
      - Recall_pop21_40
      - Recall_pop41plus
      - nDCG_pop1
      - nDCG_pop2_5
      - nDCG_pop6_10
      - nDCG_pop11_20
      - nDCG_pop21_40
      - nDCG_pop41plus
      - Recall_u1
      - Recall_u2_5
      - Recall_u6_10
      - Recall_u11_20
      - Recall_u21_40
      - Recall_u41plus
      - nDCG_u1
      - nDCG_u2_5
      - nDCG_u6_10
      - nDCG_u11_20
      - nDCG_u21_40
      - nDCG_u41plus
      - Recall_pop21plus
      - nDCG_pop21plus
      - Recall_u21plus
      - nDCG_u21plus

  path_output_rec_result: {_RECS_FROM_CWD}/{folder_name}/recs/
  path_output_rec_performance: {_RECS_FROM_CWD}/{folder_name}/performance/
  path_log_folder: {_RECS_FROM_CWD}/{folder_name}/logs/

  gpu: 0

  models:
{models_block}
"""


# -- Helpers -------------------------------------------------------------------

def ensure_results_dirs() -> None:
    (results_dir(SEED) / "elliot").mkdir(parents=True, exist_ok=True)


# -- Generator -----------------------------------------------------------------

def generate_train_configs(folders, models: list[_Model], overwrite: bool) -> None:
    CONFIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = skipped_existing = skipped_missing = skipped_preflight = 0

    for folder in folders:
        missing = [f for f in ("train.tsv", "valid.tsv", "test.tsv") if not (folder / f).exists()]
        if missing:
            print(f"[SKIP] {folder.name} - missing {', '.join(missing)}")
            skipped_missing += 1
            continue

        for model in models:
            out_path = CONFIG_OUT_DIR / f"{folder.name}_{model.suffix}.yml"

            if out_path.exists() and not overwrite:
                print(f"[SKIP] {out_path.name} - already exists (use --overwrite)")
                skipped_existing += 1
                continue

            err = model.preflight(folder.name)
            if err:
                print(f"[SKIP] {out_path.name} - {err}")
                skipped_preflight += 1
                continue

            out_path.write_text(_build_config(folder.name, model), encoding="utf-8")
            print(f"[GEN]  {out_path.name}")
            generated += 1

    print(
        f"\nDone: {generated} generated, {skipped_existing} skipped (existing), "
        f"{skipped_missing} skipped (missing tsv), {skipped_preflight} skipped (preflight)"
    )


# -- CLI -----------------------------------------------------------------------

def main() -> None:
    valid_names = ", ".join(MODELS)
    parser = argparse.ArgumentParser(description="Generate Elliot config files for one replicate.")
    parser.add_argument("--seed", type=int, required=True, help="Thinning seed of the replicate")
    parser.add_argument(
        "--model", nargs="+", metavar="NAME", default=["ItemKNN"],
        help=f"Model(s) to generate: {valid_names} (default: ItemKNN). Example: --model ItemKNN VSM",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing config files")
    parser.add_argument(
        "--filter", default="", metavar="TEXT",
        help="Only generate configs for folders whose name contains TEXT",
    )
    args = parser.parse_args()

    global SEED, PROCESSED_DIR, CONFIG_OUT_DIR, _DATA, _RECS_FROM_CWD
    SEED = args.seed
    PROCESSED_DIR = processed_dir(SEED)
    CONFIG_OUT_DIR = CONFIG_ROOT / run_name(SEED)
    _DATA = f"../../../../data/processed/{run_name(SEED)}"
    _RECS_FROM_CWD = f"../../results/runs/{run_name(SEED)}/elliot"

    ensure_results_dirs()

    if not PROCESSED_DIR.exists():
        print(f"[ERROR] Directory not found: {PROCESSED_DIR} (run scripts/preprocess.py --seed {SEED} first)")
        return

    folders = sorted(p for p in PROCESSED_DIR.iterdir() if p.is_dir())
    if args.filter:
        folders = [p for p in folders if args.filter in p.name]

    selected: list[_Model] = []
    for name in args.model:
        key = name.lower()
        if key not in MODELS:
            print(f"[ERROR] Unknown model '{name}'. Available: {valid_names}")
            return
        selected.append(MODELS[key])

    model_names = ", ".join(m.suffix.upper() for m in selected)
    print(f"Mode: train ({model_names}) -> {CONFIG_OUT_DIR.relative_to(PROJECT_ROOT)}")
    generate_train_configs(folders, models=selected, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
