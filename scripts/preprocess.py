import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import PROCESSED_ROOT, REPORTS_ROOT  # noqa: E402
from src.config import get_dataset_config
from src.io_utils import load_dataframe
from src.kcore import make_k_core
from src.dedup import deduplicate_user_item
from src.splitting import (
    userwise_temporal_holdout_with_coverage,
    userwise_temporal_LOO_with_coverage,
)
from src.thinning import (
    generate_random_thinning_levels,
    generate_head_item_cut_levels,
    generate_tail_item_cut_levels
)
from src.metrics import build_reference_stats, compute_sparsity_metrics
from src.dataset_folder import (
    save_dataset_folder,
    save_train_valid_test_folder,
)
from src.sasrec_history import build_sasrec_histories, ROW_SEQ_COL

MAX_ITEM_LIST_LENGTH = 50

# -- Default constants (edit here, or override via CLI args) ------------------
DATASET_NAME    = "amazon"        # default when --dataset is omitted
TEST_SIZE       = 0.1             # train pool -> test
VALID_SIZE      = 0.1
DEFAULT_SEED    = 2020            # thinning seed used when --seed is omitted
DEDUP_USER_ITEM = True            # True -> keep the last interaction per user-item pair

# Per-dataset presets, selected by --dataset. Edit here.
PRESETS = {
    "amazon": {
        "k_user": 15, "k_item": 15,
        "keep_fracs":      [1, 0.65, 0.4, 0.2, 0.1],      # AIU ~ 24 / 15 / 8.9 / 4 / 1.8
        "head_keep_fracs": [0.2],                         # AIU ~ 4
        "tail_keep_fracs": [0.19],                        # AIU ~ 4
    },
    "hm": {
        "k_user": 35, "k_item": 35,
        "keep_fracs":      [0.52, 0.33, 0.2, 0.1, 0.05],  # AIU ~ 24 / 15 / 8.7 / 3.9 / 1.7
        "head_keep_fracs": [0.1],                         # AIU ~ 3.9
        "tail_keep_fracs": [0.1],                         # AIU ~ 4
    },
}

# Split strategy: False -> ratio-based holdout (TEST_SIZE/VALID_SIZE, existing
# behavior), True -> leave-one-out (at most 1 holdout interaction per user).
USE_LOO_SPLIT = True

# Dispatcher used by every train/valid/test split call below -- switching
# USE_LOO_SPLIT changes splitting behavior everywhere without touching each
# call site individually.
userwise_temporal_holdout = (
    userwise_temporal_LOO_with_coverage if USE_LOO_SPLIT
    else userwise_temporal_holdout_with_coverage
)




def _desired_holdout_sum(df: pd.DataFrame, user_col: str, holdout_size: float) -> int:
    """Sum of per-user desired holdout quotas: sum(min(ceil(n_u * size), n_u-1))."""
    sizes = df.groupby(user_col).size()
    desired = np.minimum(
        np.ceil(sizes * holdout_size).astype(int),
        (sizes - 1).clip(lower=0),
    )
    return int(desired.sum())


def parse_args():
    p = argparse.ArgumentParser(description="Run the recsys preprocessing pipeline.")
    p.add_argument("--dataset", default=None, choices=sorted(PRESETS),
                   help=f"Dataset name; selects its PRESETS entry (default: {DATASET_NAME})")
    p.add_argument("--k", type=int, default=None,
                   help="Shorthand for --k-user and --k-item set to the same value")
    p.add_argument("--k-user", type=int, default=None, dest="k_user",
                   help="Min interactions per user for k-core (default: from preset)")
    p.add_argument("--k-item", type=int, default=None, dest="k_item",
                   help="Min interactions per item for k-core (default: from preset)")
    p.add_argument("--seed", type=int, nargs="+", default=[DEFAULT_SEED],
                   help="Thinning seed(s). One replicate per seed is written to "
                        f"data/processed/seed<S>/ (default: {DEFAULT_SEED})")
    return p.parse_args()


def _format_sig_pct(x, sig=2):
    """Format a fraction (0-1) as a percentage string with `sig` significant figures.

    Examples (sig=2):
        0.0        -> "0"
        0.0000034  -> "0.00034"
        0.08075    -> "8.1"
        0.5        -> "50"
    """
    if pd.isna(x):
        return ""
    pct = x * 100
    if pct == 0:
        return "0"
    return "{:.{}g}".format(pct, sig)


def _log_df(label: str, df: pd.DataFrame, user_col: str, item_col: str) -> None:
    """Print n_interactions / n_users / n_items for a dataframe."""
    n_rows  = len(df)
    n_users = df[user_col].nunique() if n_rows > 0 else 0
    n_items = df[item_col].nunique() if n_rows > 0 else 0
    print(
        f"  {label}: interactions={n_rows:,}  users={n_users:,}  items={n_items:,}"
    )


def _format_report_df(rows) -> pd.DataFrame:
    """Format raw metric rows into the standardized summary DataFrame.

    Input rows contain raw metric values from compute_sparsity_metrics.
    Output has 9 columns with units/rounding applied:
        keep_frac, n_interactions_x1000, oss_pct, uss, iss,
        user_gini, item_gini, coldstart_user_pct, coldstart_item_pct
    """
    df = pd.DataFrame(rows)
    out = pd.DataFrame()
    out["keep_frac"]            = df["keep_frac"].round(2)
    out["n_interactions_x1000"] = (df["n_interactions"] / 1000).round(0).astype(int)
    out["oss_pct"]              = (df["oss"] * 100).round(3)
    out["uss"]                  = df["uss"].round(1)
    out["iss"]                  = df["iss"].round(1)
    out["user_gini"]            = df["user_gini"].round(2)
    out["item_gini"]            = df["item_gini"].round(2)
    out["coldstart_user_pct"]   = df["coldstart_user"].apply(_format_sig_pct)
    out["coldstart_item_pct"]   = df["coldstart_item"].apply(_format_sig_pct)
    return out


def _make_thinning_metadata(
    dataset_name, method, base_output, preprocessing_method,
    user_col, item_col, timestamp_col, k_user, k_item,
    keep_frac, reference_stats, train_metrics, test_base,
    desired_test_rows_sum, desired_valid_rows_sum, thin_train, thin_valid,
):
    return {
        "dataset_name": dataset_name,
        "method": method,
        "parent_dataset": str(base_output),
        "preprocessing_method": preprocessing_method,
        "user_col": user_col,
        "item_col": item_col,
        "timestamp_col": timestamp_col,
        "k_user": k_user,
        "k_item": k_item,
        "test_size": TEST_SIZE,
        "valid_size_from_train_pool": VALID_SIZE,
        "split_method": "userwise_temporal_holdout_with_coverage",
        "split_ratio_type": "per_user_ceil",
        "holdout_selection": "latest_temporal_suffix_per_user",
        "global_target_enforced": False,
        "shortfall_redistribution": False,
        "test_protection_policy": "recompute_protected_rows_before_test_split",
        "thinning_protection_policy": "protect_user_item_before_thinning",
        "valid_protection_policy": "recompute_protected_rows_before_valid_split",
        "protected_row_definition": "second_latest_interaction_per_user_plus_first_interaction_per_uncovered_item",
        "holdout_window": "contiguous_suffix_after_last_protected_interaction_per_user",
        "dedup_user_item": DEDUP_USER_ITEM,
        "dedup_keep": "last" if DEDUP_USER_ITEM else None,
        "keep_frac": keep_frac,
        "reference_stats": reference_stats,
        "train_metrics": train_metrics,
        "desired_test_rows_sum": int(desired_test_rows_sum),
        "actual_test_rows": int(len(test_base)),
        "test_shortfall": int(desired_test_rows_sum - len(test_base)),
        "desired_valid_rows_sum": int(desired_valid_rows_sum),
        "actual_valid_rows": int(len(thin_valid)),
        "valid_shortfall": int(desired_valid_rows_sum - len(thin_valid)),
        "train_users": int(thin_train[user_col].nunique()),
        "train_items": int(thin_train[item_col].nunique()),
        "valid_users": int(thin_valid[user_col].nunique()),
        "valid_items": int(thin_valid[item_col].nunique()),
        "test_users":  int(test_base[user_col].nunique()),
        "test_items":  int(test_base[item_col].nunique()),
        "test_rows":   int(len(test_base)),
    }


_STRATEGY_METHOD = {
    "random": "random_thinning_train_only",
    "head":   "head_item_cut_train_only",
    "tail":   "tail_item_cut_train_only",
}


def _run_thinning_strategy(
    strategy: str,
    generate_fn,
    keep_fracs: list[float],
    seed: int,
    output_root: Path,
    *,
    dataset_name, train_pool_base, test_base, base_output,
    preprocessing_method, user_col, item_col, timestamp_col, k_user, k_item,
    reference_stats, train_base_metrics, desired_test_rows_sum, extra_metadata,
) -> list[dict]:
    """Thin train_pool_base with one strategy, split train/valid, save each level.

    Returns the report rows (keep_frac + sparsity metrics) for this strategy.
    """
    pool_outputs = generate_fn(
        df=train_pool_base,
        keep_fracs=keep_fracs,
        user_col=user_col,
        item_col=item_col,
        timestamp_col=timestamp_col,
        seed=seed,
    )

    report_rows = [{"keep_frac": 1.0, **train_base_metrics}]

    for level_name, thin_train_pool in pool_outputs.items():
        _log_df(f"{strategy} {level_name} thin_train_pool", thin_train_pool, user_col, item_col)
        desired_valid_rows_sum = _desired_holdout_sum(thin_train_pool, user_col, VALID_SIZE)
        thin_train, thin_valid = userwise_temporal_holdout(
            df=thin_train_pool,
            user_col=user_col,
            item_col=item_col,
            timestamp_col=timestamp_col,
            holdout_size=VALID_SIZE,
            split_name=f"valid_{dataset_name}_{strategy}_{level_name}",
        )
        _log_df(f"{strategy} {level_name} train", thin_train, user_col, item_col)
        _log_df(f"{strategy} {level_name} valid", thin_valid, user_col, item_col)
        thin_metrics = compute_sparsity_metrics(
            thin_train, user_col=user_col, item_col=item_col, reference_stats=reference_stats
        )
        thin_output = output_root / f"{dataset_name}_{strategy}_{level_name}"
        keep_frac = len(thin_train_pool) / len(train_pool_base)
        thin_metadata = _make_thinning_metadata(
            dataset_name=dataset_name, method=_STRATEGY_METHOD[strategy],
            base_output=base_output, preprocessing_method=preprocessing_method,
            user_col=user_col, item_col=item_col, timestamp_col=timestamp_col,
            k_user=k_user, k_item=k_item, keep_frac=keep_frac,
            reference_stats=reference_stats, train_metrics=thin_metrics, test_base=test_base,
            desired_test_rows_sum=desired_test_rows_sum,
            desired_valid_rows_sum=desired_valid_rows_sum,
            thin_train=thin_train, thin_valid=thin_valid,
        )
        thin_metadata.update(extra_metadata)
        thin_train_hist, thin_valid_hist, test_hist = build_sasrec_histories(
            train_df=thin_train, valid_df=thin_valid, test_df=test_base,
            user_col=user_col, item_col=item_col, timestamp_col=timestamp_col,
            row_seq_col=ROW_SEQ_COL, max_item_list_length=MAX_ITEM_LIST_LENGTH,
        )
        save_train_valid_test_folder(
            train_df=thin_train_hist, valid_df=thin_valid_hist, test_df=test_hist,
            output_dir=thin_output, user_col=user_col, item_col=item_col,
            metadata=thin_metadata,
        )
        report_rows.append({"keep_frac": keep_frac, **thin_metrics})

    return report_rows


def main():
    args = parse_args()

    dataset_name = args.dataset or DATASET_NAME
    preset = PRESETS[dataset_name]

    # --k sets both; --k-user / --k-item override individually
    if args.k is not None:
        k_user = k_item = args.k
    else:
        k_user = args.k_user if args.k_user is not None else preset["k_user"]
        k_item = args.k_item if args.k_item is not None else preset["k_item"]

    processed_root = PROCESSED_ROOT
    reports_root   = REPORTS_ROOT

    print(f"Dataset={dataset_name} k_user={k_user} k_item={k_item} seeds={args.seed}")
    print(f"  keep_fracs={preset['keep_fracs']} head={preset['head_keep_fracs']} tail={preset['tail_keep_fracs']}")

    cfg = get_dataset_config(dataset_name)
    user_col      = cfg["user_col"]
    item_col      = cfg["item_col"]
    timestamp_col = cfg["timestamp_col"]

    print("Step 1: Load raw data")
    df = load_dataframe(cfg["input_path"])
    print(f"  Raw shape: {df.shape}")

    if DEDUP_USER_ITEM:
        print("Step 2: Deduplicate user-item pairs")
        processed_df = deduplicate_user_item(
            df=df, user_col=user_col, item_col=item_col,
            timestamp_col=timestamp_col, keep="last",
        )
        preprocessing_method = "dedup_user_item"
        version_name = "dedup"
    else:
        print("Step 2: Keep duplicate user-item interactions")
        processed_df = df.copy()
        preprocessing_method = "keep_duplicate_interactions"
        version_name = "transaction"
    print(f"  Shape after step 2: {processed_df.shape}")

    print(f"Step 3: Apply k-core (k_user={k_user}, k_item={k_item})")
    dense_df = make_k_core(
        df=processed_df, user_col=user_col, item_col=item_col,
        k_user=k_user, k_item=k_item, verbose=True,
    )
    _log_df("dense_df", dense_df, user_col, item_col)

    dense_reference_stats = build_reference_stats(dense_df, user_col=user_col, item_col=item_col)
    dense_metrics = compute_sparsity_metrics(
        dense_df, user_col=user_col, item_col=item_col, reference_stats=dense_reference_stats
    )
    dense_metadata = {
        "dataset_name": dataset_name,
        "method": f"{preprocessing_method}_kcore",
        "user_col": user_col,
        "item_col": item_col,
        "timestamp_col": timestamp_col,
        "k_user": k_user,
        "k_item": k_item,
        "dedup_user_item": DEDUP_USER_ITEM,
        "dedup_keep": "last" if DEDUP_USER_ITEM else None,
        "reference_stats": dense_reference_stats,
        "metrics": dense_metrics,
    }

    # Stable row identifier assigned once, before any split/thinning. It is carried
    # through every downstream frame and used only as a deterministic tie-break when
    # building SASRec histories (see src/sasrec_history.py).
    dense_df_saved = dense_df
    dense_df = dense_df.reset_index(drop=True)
    dense_df[ROW_SEQ_COL] = np.arange(len(dense_df), dtype=np.int64)

    # The k-core, split and base set do not depend on the seed: compute them once.
    desired_test_rows_sum = _desired_holdout_sum(dense_df, user_col, TEST_SIZE)
    print(f"Step 4: Per-user temporal holdout -> train_pool / test (test_size={TEST_SIZE})")
    train_pool_base, test_base = userwise_temporal_holdout(
        df=dense_df, user_col=user_col, item_col=item_col,
        timestamp_col=timestamp_col, holdout_size=TEST_SIZE, split_name="test",
    )
    _log_df("train_pool_base", train_pool_base, user_col, item_col)
    _log_df("test_base      ", test_base,       user_col, item_col)

    desired_valid_base_sum = _desired_holdout_sum(train_pool_base, user_col, VALID_SIZE)
    print(f"Step 5: Per-user temporal holdout -> train / valid (valid_size={VALID_SIZE})")
    train_base, valid_base = userwise_temporal_holdout(
        df=train_pool_base, user_col=user_col, item_col=item_col,
        timestamp_col=timestamp_col, holdout_size=VALID_SIZE, split_name="valid_base",
    )
    _log_df("train_base", train_base, user_col, item_col)
    _log_df("valid_base", valid_base, user_col, item_col)

    # Reference population for all summary reports = final base train set
    reference_stats = build_reference_stats(train_base, user_col=user_col, item_col=item_col)
    train_base_metrics = compute_sparsity_metrics(
        train_base, user_col=user_col, item_col=item_col, reference_stats=reference_stats
    )

    train_base_hist, valid_base_hist, test_base_hist = build_sasrec_histories(
        train_df=train_base, valid_df=valid_base, test_df=test_base,
        user_col=user_col, item_col=item_col, timestamp_col=timestamp_col,
        row_seq_col=ROW_SEQ_COL, max_item_list_length=MAX_ITEM_LIST_LENGTH,
    )

    # The k-core dataset is seed-independent: saved once, outside the seed folders.
    processed_root.mkdir(parents=True, exist_ok=True)
    dense_output = processed_root / f"{dataset_name}_{version_name}"
    save_dataset_folder(
        df=dense_df_saved, output_dir=dense_output,
        user_col=user_col, item_col=item_col, metadata=dense_metadata,
    )

    # -- One replicate per seed: base split copy + random / head / tail thinning --
    for seed in args.seed:
        output_root = processed_root / f"seed{seed}"
        report_dir  = reports_root / f"seed{seed}"
        extra_metadata = {"thinning_seed": seed}
        print(f"\n=== Seed {seed} -> {output_root} ===")

        base_output = output_root / f"{dataset_name}_{version_name}_base_split"
        base_metadata = {
            "dataset_name": dataset_name,
            "method": "userwise_temporal_holdout_with_coverage",
            "parent_dataset": str(dense_output),
            "preprocessing_method": preprocessing_method,
            "user_col": user_col,
            "item_col": item_col,
            "timestamp_col": timestamp_col,
            "k_user": k_user,
            "k_item": k_item,
            "test_size": TEST_SIZE,
            "valid_size_from_train_pool": VALID_SIZE,
            "split_method": "userwise_temporal_holdout_with_coverage",
            "split_ratio_type": "per_user_ceil",
            "holdout_selection": "latest_temporal_suffix_per_user",
            "global_target_enforced": False,
            "shortfall_redistribution": False,
            "test_protection_policy": "recompute_protected_rows_before_test_split",
            "thinning_protection_policy": "protect_user_item_before_thinning",
            "valid_protection_policy": "recompute_protected_rows_before_valid_split",
            "protected_row_definition": "second_latest_interaction_per_user_plus_first_interaction_per_uncovered_item",
            "holdout_window": "contiguous_suffix_after_last_protected_interaction_per_user",
            "dedup_user_item": DEDUP_USER_ITEM,
            "dedup_keep": "last" if DEDUP_USER_ITEM else None,
            "reference_stats": reference_stats,
            "train_metrics": train_base_metrics,
            "desired_test_rows_sum": int(desired_test_rows_sum),
            "actual_test_rows": int(len(test_base)),
            "test_shortfall": int(desired_test_rows_sum - len(test_base)),
            "desired_valid_rows_sum": int(desired_valid_base_sum),
            "actual_valid_rows": int(len(valid_base)),
            "valid_shortfall": int(desired_valid_base_sum - len(valid_base)),
            "train_users": int(train_base[user_col].nunique()),
            "train_items": int(train_base[item_col].nunique()),
            "valid_users": int(valid_base[user_col].nunique()),
            "valid_items": int(valid_base[item_col].nunique()),
            "test_users":  int(test_base[user_col].nunique()),
            "test_items":  int(test_base[item_col].nunique()),
            "test_rows":   int(len(test_base)),
            **extra_metadata,
        }
        save_train_valid_test_folder(
            train_df=train_base_hist, valid_df=valid_base_hist, test_df=test_base_hist,
            output_dir=base_output, user_col=user_col, item_col=item_col,
            metadata=base_metadata,
        )

        common = dict(
            dataset_name=dataset_name, train_pool_base=train_pool_base,
            test_base=test_base, base_output=base_output,
            preprocessing_method=preprocessing_method,
            user_col=user_col, item_col=item_col, timestamp_col=timestamp_col,
            k_user=k_user, k_item=k_item,
            reference_stats=reference_stats, train_base_metrics=train_base_metrics,
            desired_test_rows_sum=desired_test_rows_sum, extra_metadata=extra_metadata,
        )
        print("Random thinning")
        random_rows = _run_thinning_strategy(
            "random", generate_random_thinning_levels, preset["keep_fracs"], seed, output_root, **common)
        print("Head-item thinning")
        head_rows = _run_thinning_strategy(
            "head", generate_head_item_cut_levels, preset["head_keep_fracs"], seed, output_root, **common)
        print("Tail-item thinning")
        tail_rows = _run_thinning_strategy(
            "tail", generate_tail_item_cut_levels, preset["tail_keep_fracs"], seed, output_root, **common)

        report_dir.mkdir(parents=True, exist_ok=True)
        for strategy, rows in [("random", random_rows), ("head", head_rows), ("tail", tail_rows)]:
            _format_report_df(rows).to_csv(report_dir / f"{dataset_name}_{strategy}_summary.csv", index=False)

    print("Done.")


if __name__ == "__main__":
    main()
