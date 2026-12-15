"""
Convert the pipeline train/valid/test CSVs of one replicate to RecBole atomic files (.inter).

Each atomic file has exactly four columns:
    user_id:token  item_id:token  timestamp:float  item_id_list:token_seq

Source : data/processed/seed<S>/<dataset>/{train,valid,test}.csv
Output : data/recbole/seed<S>/<dataset>/<dataset>.{train,valid,test}.inter

Row count is preserved exactly: no dedup, no filter, no sort.

Usage:
    python scripts/recbole_prepare_data.py --seed 2020 --dataset hm_random_keep0.1 --overwrite
    python scripts/recbole_prepare_data.py --seed 2020 --all --overwrite
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
from src.paths import processed_dir, recbole_dir  # noqa: E402

RECBOLE_HEADER = (
    "user_id:token\titem_id:token\ttimestamp:float\titem_id_list:token_seq"
)

USER_ALIASES = ["user_id", "user", "uid", "userid", "customer_id"]
ITEM_ALIASES = ["item_id", "item", "iid", "itemid", "parent_asin", "article_id", "asin"]
TS_ALIASES   = ["timestamp", "time", "ts", "t_dat", "event_time"]


def _find_column(df: pd.DataFrame, aliases: list[str]) -> str:
    cols_lower = {c.lower(): c for c in df.columns}
    return next(cols_lower[a] for a in aliases if a in cols_lower)


def _scale_to_unix_seconds(raw: pd.Series) -> pd.Series:
    """Scale a numeric Series to Unix seconds based on its median magnitude."""
    median = float(raw.abs().median())
    if median < 1e11:        # already seconds
        return raw.astype(float)
    if median < 1e14:        # milliseconds
        return (raw / 1e3).astype(float)
    if median < 1e17:        # microseconds
        return (raw / 1e6).astype(float)
    return (raw / 1e9).astype(float)  # nanoseconds


def _to_float_timestamp(series: pd.Series) -> pd.Series:
    """Convert a numeric or datetime-string Series to float Unix seconds."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return _scale_to_unix_seconds(numeric)
    parsed = pd.to_datetime(series, utc=True, errors="coerce", format="mixed")
    return _scale_to_unix_seconds(parsed.astype("int64").astype(float))


def _load_split(path: Path) -> pd.DataFrame:
    """Load a split CSV as the four RecBole interaction fields."""
    df = pd.read_csv(path, dtype=str)
    return pd.DataFrame({
        "user_id":      df[_find_column(df, USER_ALIASES)].values,
        "item_id":      df[_find_column(df, ITEM_ALIASES)].values,
        "timestamp":    _to_float_timestamp(df[_find_column(df, TS_ALIASES)]).values,
        "item_id_list": df["item_id_list"].fillna("").values,
    })


def _write_inter(df: pd.DataFrame, out: Path) -> None:
    with open(out, "w", encoding="utf-8") as f:
        f.write(RECBOLE_HEADER + "\n")
        df.to_csv(f, sep="\t", index=False, header=False, lineterminator="\n")


def _convert_dataset(dataset: str, src_root: Path, out_root: Path, overwrite: bool) -> bool:
    src_dir = src_root / dataset
    out_dir = out_root / dataset
    splits = [(name, src_dir / f"{name}.csv", out_dir / f"{dataset}.{name}.inter")
              for name in ("train", "valid", "test")]

    if not all(src.exists() for _, src, _ in splits):
        print(f"  [SKIP] {dataset}: missing train/valid/test.csv")
        return False
    if all(dst.exists() for _, _, dst in splits) and not overwrite:
        print(f"  [SKIP] {dataset}: .inter files exist (use --overwrite)")
        return False

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, src, dst in splits:
        df = _load_split(src)
        _write_inter(df, dst)
        print(f"  [OK] {dataset} {name}: {len(df):,} rows -> {dst}")
    return True


def main():
    p = argparse.ArgumentParser(
        description="Convert pipeline CSVs to RecBole atomic files (with timestamp)"
    )
    p.add_argument("--seed", type=int, required=True, help="Thinning seed of the replicate")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", help="Dataset variant name")
    group.add_argument("--all", action="store_true", help="Convert every dataset of the replicate")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    src_root = processed_dir(args.seed)
    out_root = recbole_dir(args.seed)

    if args.dataset:
        datasets = [args.dataset]
    else:
        datasets = sorted(d.name for d in src_root.iterdir() if d.is_dir())

    converted = 0
    for dataset in datasets:
        print(f"\n[{dataset}]")
        converted += _convert_dataset(dataset, src_root, out_root, args.overwrite)
    print(f"\nConverted {converted}/{len(datasets)} dataset(s).")


if __name__ == "__main__":
    main()
