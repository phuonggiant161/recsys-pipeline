"""
Build the performance summary workbook of one replicate from its evaluation files
(<results-root>/<experiment>/performance/<Model>_evaluation.tsv, written by
external/recbole/run_evaluation.py for every model).

Normally called by aggregate_runs.py:
    python scripts/analysis/build_performance_summary.py \
        --results-root results/runs/seed2020/recbole \
        --processed-root data/processed/seed2020 \
        --output results/_summary/runs/performance_summary_seed2020.xlsx
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

MAIN_METRICS = ["Precision", "Recall", "nDCG", "MAP", "MRR"]
BEYOND_ACCURACY_METRICS = ["ItemCoverage", "AveragePopularity", "Gini", "TailPercentage"]
POP_GROUP_SUFFIXES = ["pop1", "pop2_5", "pop6_10", "pop11_20", "pop21plus"]
USER_GROUP_SUFFIXES = ["u1", "u2_5", "u6_10", "u11_20", "u21plus"]
POP_METRICS = [f"{m}_{s}" for m in ("Recall", "nDCG") for s in POP_GROUP_SUFFIXES]
USER_METRICS = [f"{m}_{s}" for m in ("Recall", "nDCG") for s in USER_GROUP_SUFFIXES]
# Coarser popularity group derived from the fine groups. Valid because every test user has
# exactly one ground-truth item (leave-one-out), so the merged value is the user-weighted
# mean of its fine groups.
MERGED_POP_GROUPS = {"pop1_20": ["pop1", "pop2_5", "pop6_10", "pop11_20"]}
MERGED_POP_METRICS = [f"{m}_{s}" for s in MERGED_POP_GROUPS for m in ("Recall", "nDCG")]
RESULT_METRICS = (MAIN_METRICS + BEYOND_ACCURACY_METRICS + POP_METRICS + USER_METRICS
                  + MERGED_POP_METRICS)

# A group value is flagged (random thinning only) when its eligible test users are below
# this share of the level's test users. aggregate_runs.py re-derives the flags from the
# share averaged over the replicates.
GROUP_MIN_SHARE = 0.005

SPARSITY_COLS = ["n_interactions", "n_interactions_x1000", "MD", "AIU", "AII",
                 "user_gini", "item_gini", "coldstart_user_pct", "coldstart_item_pct"]

# raw metric name in *_evaluation.tsv (lowercase, without @cutoff) -> column name
EVAL_COLUMNS = {
    "precision": "Precision", "recall": "Recall", "ndcg": "nDCG", "map": "MAP", "mrr": "MRR",
    "itemcoverage": "ItemCoverage", "averagepopularity": "AveragePopularity",
    "giniindex": "Gini", "tailpercentage": "TailPercentage",
    **{f"{m.lower()}_{s}": f"{m}_{s}" for m in ("Recall", "nDCG")
       for s in POP_GROUP_SUFFIXES + USER_GROUP_SUFFIXES},
}

STRATEGY_ORDER = {"base": 0, "head": 1, "random": 2, "tail": 3}

# group suffix -> predicate on the group's training-interaction count
USER_BINS = {"u1": lambda c: c == 1, "u2_5": lambda c: 2 <= c <= 5, "u6_10": lambda c: 6 <= c <= 10,
             "u11_20": lambda c: 11 <= c <= 20, "u21plus": lambda c: c >= 21}
POP_BINS = {"pop1": lambda c: c == 1, "pop2_5": lambda c: 2 <= c <= 5, "pop6_10": lambda c: 6 <= c <= 10,
            "pop11_20": lambda c: 11 <= c <= 20, "pop21plus": lambda c: c >= 21}

EXPERIMENT_PATTERN = re.compile(
    r"^(?P<dataset>.+?)_(?P<strategy>random|head|tail)_keep(?P<keep_frac>\d+(?:\.\d+)?)$")


def parse_experiment_name(name: str) -> dict | None:
    m = EXPERIMENT_PATTERN.match(name)
    if m:
        return {"dataset": m["dataset"], "strategy": m["strategy"], "keep_frac": float(m["keep_frac"])}
    m = re.match(r"^(?P<dataset>.+?)_dedup_base_split$", name)
    return {"dataset": m["dataset"], "strategy": "base", "keep_frac": 1.0} if m else None


def load_metadata(experiment: str, processed_root: Path) -> dict:
    """k-core thresholds and training-set sparsity metrics from metadata.json."""
    data = json.loads((processed_root / experiment / "metadata.json").read_text(encoding="utf-8"))
    tm = data["train_metrics"]
    return {
        "k_user": data.get("k_user"), "k_item": data.get("k_item"),
        "n_interactions": tm["n_interactions"],
        "n_interactions_x1000": tm["n_interactions"] / 1000,
        "MD": tm["oss"] * 100, "AIU": tm["uss"], "AII": tm["iss"],
        "user_gini": tm["user_gini"], "item_gini": tm["item_gini"],
        "coldstart_user_pct": tm["coldstart_user"] * 100,
        "coldstart_item_pct": tm["coldstart_item"] * 100,
    }


# -- Group eligibility (a group without evaluable users has no metric value) ----------

_ELIGIBILITY_CACHE: dict[str, dict[str, int]] = {}


def group_eligibility(experiment: str, processed_root: Path) -> dict[str, int]:
    """Number of test users that can be evaluated per group, from train.tsv / test.tsv.

    "n_test_users": users with a test item.
    "user_<g>": test users whose training-interaction count falls in user group g.
    "pop_<g>": test users with at least one test item whose training popularity falls in group g.
    """
    if experiment in _ELIGIBILITY_CACHE:
        return _ELIGIBILITY_CACHE[experiment]
    folder = processed_root / experiment
    train = pd.read_csv(folder / "train.tsv", sep="\t", header=None, usecols=[0, 1])
    test = pd.read_csv(folder / "test.tsv", sep="\t", header=None, usecols=[0, 1])
    user_counts = train.groupby(0).size()
    item_counts = train.groupby(1).size()
    test_users = set(test[0])
    test_items = test.groupby(0)[1].agg(set)

    result = {"n_test_users": len(test_users)}
    for name, pred in USER_BINS.items():
        result[f"user_{name}"] = len({u for u, c in user_counts.items() if pred(c)} & test_users)
    for name, pred in POP_BINS.items():
        group_items = {i for i, c in item_counts.items() if pred(c)}
        result[f"pop_{name}"] = sum(1 for items in test_items if not group_items.isdisjoint(items))
    _ELIGIBILITY_CACHE[experiment] = result
    return result


def blank_empty_groups(record: dict, eligibility: dict[str, int]) -> None:
    """Set group metrics to NaN where the group has no evaluable user (not available, as
    opposed to a true 0.0 from a group that exists but had no hits)."""
    for kind, suffixes in (("user", USER_GROUP_SUFFIXES), ("pop", POP_GROUP_SUFFIXES)):
        for s in suffixes:
            if eligibility[f"{kind}_{s}"] == 0:
                record[f"Recall_{s}"] = record[f"nDCG_{s}"] = float("nan")


# -- Collect ---------------------------------------------------------------------------

def collect(results_root: Path, processed_root: Path) -> list[dict]:
    """One record per (experiment, model, cutoff) from <exp>/performance/*_evaluation.tsv."""
    rows = []
    for exp_dir in sorted(results_root.iterdir()):
        meta = parse_experiment_name(exp_dir.name)
        if not exp_dir.is_dir() or meta is None:
            continue
        metadata = load_metadata(exp_dir.name, processed_root)
        eligibility = group_eligibility(exp_dir.name, processed_root)
        for tsv in sorted((exp_dir / "performance").glob("*_evaluation.tsv")):
            df = pd.read_csv(tsv, sep="\t")
            # columns like "recall@20" -> {cutoff: {column name: raw column}}
            by_cutoff: dict[int, dict[str, str]] = {}
            for col in df.columns:
                m = re.match(r"^(.+)@(\d+)$", col)
                if m and m[1].lower() in EVAL_COLUMNS:
                    by_cutoff.setdefault(int(m[2]), {})[EVAL_COLUMNS[m[1].lower()]] = col
            for _, row in df.iterrows():
                for cutoff, columns in sorted(by_cutoff.items()):
                    record = {"experiment": exp_dir.name, **meta, "framework": "recbole",
                              "model": str(row["model"]), "cutoff": cutoff, **metadata}
                    for name, raw in columns.items():
                        record[name] = float(row[raw]) if pd.notna(row[raw]) else float("nan")
                    blank_empty_groups(record, eligibility)
                    rows.append(record)
    return rows


def build_long(rows: list[dict], processed_root: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in RESULT_METRICS:
        if col not in df.columns:
            df[col] = float("nan")
    df["series_label"] = df["model"]
    base = ["experiment", "dataset", "strategy", "keep_frac", "k_user", "k_item", "framework",
            "model", "series_label", "cutoff"]
    df = df[base + SPARSITY_COLS + RESULT_METRICS]
    df = (df.assign(_o=df["strategy"].map(STRATEGY_ORDER))
            .sort_values(["dataset", "_o", "keep_frac", "model", "cutoff"])
            .drop(columns="_o").reset_index(drop=True))

    # merged popularity groups: eligible-user-weighted mean of the fine groups
    for idx, row in df.iterrows():
        eligibility = group_eligibility(row["experiment"], processed_root)
        for merged, fine in MERGED_POP_GROUPS.items():
            weights = {g: eligibility[f"pop_{g}"] for g in fine}
            total = sum(weights.values())
            for metric in ("Recall", "nDCG"):
                values = {g: row[f"{metric}_{g}"] for g in fine if weights[g] > 0}
                if total and not any(pd.isna(v) for v in values.values()):
                    df.at[idx, f"{metric}_{merged}"] = sum(weights[g] * v for g, v in values.items()) / total

    # group support: eligible test users per group and low-support flags (random thinning only)
    eligibility = {e: group_eligibility(e, processed_root) for e in df["experiment"].unique()}
    for kind, suffixes in (("user", USER_GROUP_SUFFIXES), ("pop", POP_GROUP_SUFFIXES)):
        for s in suffixes:
            df[f"n_test_{s}"] = df["experiment"].map(lambda e: eligibility[e][f"{kind}_{s}"])
    df["n_test_users"] = df["experiment"].map(lambda e: eligibility[e]["n_test_users"])
    for s in USER_GROUP_SUFFIXES + POP_GROUP_SUFFIXES:
        df[f"low_support_{s}"] = (df["strategy"] == "random") & (df[f"n_test_{s}"] / df["n_test_users"] < GROUP_MIN_SHARE)
    return df


def main():
    p = argparse.ArgumentParser(description="Build the performance summary workbook of one replicate")
    p.add_argument("--results-root", required=True,
                   help="results/runs/seed<S>/recbole (evaluation files of all models)")
    p.add_argument("--processed-root", required=True, help="data/processed/seed<S>")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    processed_root = Path(args.processed_root)
    long_df = build_long(collect(Path(args.results_root), processed_root), processed_root)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        long_df.to_excel(writer, sheet_name="long_all_results", index=False)
        ws = writer.sheets["long_all_results"]
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value or "")) for c in col) + 2, 40)
        ws.freeze_panes = "A2"
    print(f"Written: {output} ({len(long_df)} rows)")


if __name__ == "__main__":
    main()
