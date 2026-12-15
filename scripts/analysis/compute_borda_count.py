"""
Borda Count rankings of the 9 models on the mean results.

Input:  results/_summary/performance_summary_mean.xlsx (sheet long_all_results, written by
        aggregate_runs.py)
Output: results/borda_count_mean/{overall,coldstart_user,longtail_item}/ (read by dev/export_borda_tables.py)

Three analyses over strategy == "random", nDCG@20. Each ballot ranks the 9 models; a model's
Borda score is 9 - average rank (ties share the average rank). Ballots with fewer than 9
ranked models (e.g. a group excluded for low support) are skipped.

  overall         -- ballot = dataset x AIU level
  coldstart_user  -- ballot = dataset x keep_frac x user group
  longtail_item   -- ballot = dataset x keep_frac x item popularity group

Each analysis writes 01_full_borda_count / 02_borda_by_dataset / 03_final_borda (.xlsx); the group
analyses also write the Cold/Non-cold and Long-tail/Head collapsed versions (04, 05 and a chart).
The final Borda score averages the Amazon and H&M scores and is empty if either is missing.

Only random thinning is used: head and tail share keep_frac values with random, so grouping by
(dataset, keep_frac) alone would mix three different experiments into one ballot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_XLSX = PROJECT_ROOT / "results" / "_summary" / "performance_summary_mean.xlsx"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "borda_count_mean"

N_ALGORITHMS = 9    # Random, Pop, ItemKNN, VSM, BPR, NeuMF, LightGCN, SASRec, TwoTower
CUTOFF = 20
METRIC_COL = "nDCG"

USER_GROUP_SRC_COL = {"U1": "nDCG_u1", "U2_5": "nDCG_u2_5", "U6_10": "nDCG_u6_10",
                      "U11_20": "nDCG_u11_20", "U21+": "nDCG_u21plus"}
ITEM_GROUP_SRC_COL = {"Pop1": "nDCG_pop1", "Pop2_5": "nDCG_pop2_5", "Pop6_10": "nDCG_pop6_10",
                      "Pop11_20": "nDCG_pop11_20", "Pop21+": "nDCG_pop21plus"}

# Collapsed groups: Cold = U1, U2_5 (<=5 interactions); LongTail = Pop1..Pop11_20 (<=20 interactions)
USER_COLLAPSE_MAP = {"U1": "Cold", "U2_5": "Cold", "U6_10": "NonCold", "U11_20": "NonCold", "U21+": "NonCold"}
ITEM_COLLAPSE_MAP = {"Pop1": "LongTail", "Pop2_5": "LongTail", "Pop6_10": "LongTail",
                     "Pop11_20": "LongTail", "Pop21+": "Head"}

# Rounded AIU of the five random-thinning levels (both datasets are tuned to the same milestones)
AIU_LEVEL_DISPLAY = {"AIU_L1": "2", "AIU_L2": "4", "AIU_L3": "9", "AIU_L4": "15", "AIU_L5": "24"}

SEGMENT_CONFIG = {
    "coldstart_user": {
        "group_col": "user_group", "segment_col": "user_segment",
        "collapse_map": USER_COLLAPSE_MAP, "segment_order": ["Cold", "NonCold"],
        "segment_display": {"Cold": "Cold-start (<=5)", "NonCold": "Non-cold-start (>5)"},
        "file04": "04_borda_by_dataset_cold_vs_uncold", "file05": "05_final_borda_cold_vs_uncold",
        "chart_name": "cold_vs_noncold_borda.png",
        "chart_title": "Algorithm Ranking for Cold-start vs Non-cold-start Users",
    },
    "longtail_item": {
        "group_col": "item_group", "segment_col": "item_segment",
        "collapse_map": ITEM_COLLAPSE_MAP, "segment_order": ["LongTail", "Head"],
        "segment_display": {"LongTail": "Long-tail (<=20)", "Head": "Head (>20)"},
        "file04": "04_borda_by_dataset_long_vs_unlong", "file05": "05_final_borda_long_vs_unlong",
        "chart_name": "longtail_vs_head_borda.png",
        "chart_title": "Algorithm Ranking for Long-tail vs Head Items",
    },
}

_CHART_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                 "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]


# -- Loading and ranking ---------------------------------------------------------------

def load_long_all_results(xlsx_path: Path) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, sheet_name="long_all_results", engine="openpyxl")
    df["cutoff"] = df["cutoff"].astype(int)
    df["keep_frac"] = df["keep_frac"].astype(float)
    # drop group values flagged as low support (too few test users in that group)
    for src_col in (*USER_GROUP_SRC_COL.values(), *ITEM_GROUP_SRC_COL.values()):
        df.loc[df["low_support_" + src_col.removeprefix("nDCG_")].astype(bool), src_col] = np.nan
    return df


def rank_ballot(ballot: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Rank the models of one ballot by score (descending); borda = N_ALGORITHMS - average rank."""
    ranked = ballot.dropna(subset=[score_col]).copy()
    ranked["rank"] = ranked[score_col].rank(method="average", ascending=False)
    ranked["borda_score"] = N_ALGORITHMS - ranked["rank"]
    return ranked


def assign_aiu_levels(random_cutoff: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, number the distinct (keep_frac, AIU) pairs by ascending AIU: AIU_L1 (sparsest) .. AIU_Ln."""
    pairs = (random_cutoff[["dataset", "keep_frac", "AIU"]].drop_duplicates()
             .sort_values(["dataset", "AIU"]).reset_index(drop=True))
    pairs["AIU_level"] = (pairs.groupby("dataset").cumcount() + 1).map(lambda i: f"AIU_L{i}")
    return pairs


def _level_number(level: str) -> int:
    return int(level.split("L")[1])


def _dataset_matrices(tidy: pd.DataFrame, column: str, value: str, order: list[str]) -> dict[str, pd.DataFrame]:
    """One model x column matrix of `value` per dataset."""
    matrices = {}
    for ds in sorted(tidy["dataset"].unique()):
        mat = tidy[tidy["dataset"] == ds].pivot_table(index="model", columns=column, values=value, aggfunc="first")
        matrices["HM_matrix" if ds == "hm" else "Amazon_matrix"] = mat.reindex(
            columns=[c for c in order if c in mat.columns]).reset_index()
    return matrices


def _combine_datasets(tidy: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    """Per (keys, model): average of the H&M and Amazon score (NaN if either is missing) and its rank."""
    pivot = tidy.pivot_table(index=keys + ["model"], columns="dataset", values=value, aggfunc="first").reset_index()
    pivot = pivot.rename(columns={"hm": "HM_borda", "amazon": "Amazon_borda"})
    for c in ("HM_borda", "Amazon_borda"):
        if c not in pivot.columns:
            pivot[c] = np.nan
    pivot["final_borda"] = pivot[["HM_borda", "Amazon_borda"]].mean(axis=1, skipna=False)
    pivot["final_rank"] = pivot.groupby(keys)["final_borda"].rank(method="average", ascending=False)
    return pivot


def _final_table(tidy: pd.DataFrame, group_col: str, value: str, order: list[str]) -> pd.DataFrame:
    final = _combine_datasets(tidy, [group_col], value)
    final["_o"] = final[group_col].map({g: i for i, g in enumerate(order)})
    final = final.sort_values(["_o", "final_rank"]).drop(columns="_o").reset_index(drop=True)
    return final[[group_col, "model", "HM_borda", "Amazon_borda", "final_borda", "final_rank"]]


def _by_dataset_tables(tidy: pd.DataFrame, group_col: str, value: str, order: list[str]) -> dict:
    final = _final_table(tidy, group_col, value, order)
    final_matrix = final.pivot_table(index="model", columns=group_col, values="final_borda", aggfunc="first")
    final_matrix = final_matrix.reindex(columns=[g for g in order if g in final_matrix.columns])
    return {
        "02_borda_by_dataset": {"tidy": tidy, **_dataset_matrices(tidy, group_col, value, order)},
        "03_final_borda": {"data": final, "matrix": final_matrix.reset_index()},
    }


# -- Analyses --------------------------------------------------------------------------

def run_overall(df: pd.DataFrame) -> dict:
    base = df[(df["strategy"] == "random") & (df["cutoff"] == CUTOFF)]
    if base.empty:
        return {}
    base = base.merge(assign_aiu_levels(base), on=["dataset", "keep_frac", "AIU"], how="left")

    rows = []
    for (ds, level), ballot in base.groupby(["dataset", "AIU_level"]):
        ranked = rank_ballot(ballot, METRIC_COL)
        if len(ranked) != N_ALGORITHMS:
            continue
        rows += [{"dataset": ds, "keep_frac": r["keep_frac"], "AIU": r["AIU"], "AIU_level": level,
                  "model": r["model"], "ndcg_20": r[METRIC_COL], "rank": r["rank"],
                  "borda_score": r["borda_score"]} for _, r in ranked.iterrows()]
    full = pd.DataFrame(rows)
    if full.empty:
        return {}
    full = full.sort_values(["dataset", "AIU_level", "rank", "model"],
                            key=lambda s: s.map(_level_number) if s.name == "AIU_level" else s).reset_index(drop=True)

    tidy = (full[["dataset", "AIU_level", "keep_frac", "AIU", "model", "borda_score", "rank"]]
            .sort_values(["dataset", "AIU_level", "rank"]).reset_index(drop=True))
    levels = sorted(tidy["AIU_level"].unique(), key=_level_number)
    return {"01_full_borda_count": {"data": full}, **_by_dataset_tables(tidy, "AIU_level", "borda_score", levels)}


def run_group_analysis(df: pd.DataFrame, group_src_col: dict[str, str], group_col: str) -> dict:
    """Ballot = dataset x keep_frac x group; the group's Borda scores are then averaged over keep_frac."""
    base = df[(df["strategy"] == "random") & (df["cutoff"] == CUTOFF)]
    if base.empty:
        return {}
    order = list(group_src_col)

    rows = []
    for label, src_col in group_src_col.items():
        for (ds, kf), ballot in base.groupby(["dataset", "keep_frac"]):
            ranked = rank_ballot(ballot, src_col)
            if len(ranked) != N_ALGORITHMS:
                continue
            rows += [{"dataset": ds, "keep_frac": kf, "AIU": r["AIU"], group_col: label, "model": r["model"],
                      "ndcg_20": r[src_col], "rank": r["rank"], "borda_score": r["borda_score"]}
                     for _, r in ranked.iterrows()]
    full = pd.DataFrame(rows)
    if full.empty:
        return {}
    group_order = {g: i for i, g in enumerate(order)}
    full = (full.assign(_o=full[group_col].map(group_order))
            .sort_values(["_o", "dataset", "keep_frac", "rank"]).drop(columns="_o").reset_index(drop=True))

    tidy = (full.groupby(["dataset", group_col, "model"])
            .agg(n_keep_frac=("keep_frac", "nunique"), avg_borda=("borda_score", "mean")).reset_index())
    tidy["dataset_rank"] = tidy.groupby(["dataset", group_col])["avg_borda"].rank(method="average", ascending=False)
    tidy = (tidy.assign(_o=tidy[group_col].map(group_order))
            .sort_values(["dataset", "_o", "dataset_rank"]).drop(columns="_o").reset_index(drop=True))
    tidy = tidy[["dataset", group_col, "model", "n_keep_frac", "avg_borda", "dataset_rank"]]
    return {"01_full_borda_count": {"data": full}, **_by_dataset_tables(tidy, group_col, "avg_borda", order)}


def collapse_and_aggregate(full: pd.DataFrame, cfg: dict, aiu_levels: pd.DataFrame) -> dict | None:
    """Collapse the detailed groups of 01_full_borda_count into two segments (Cold/NonCold or
    LongTail/Head), average their ballot-level Borda scores, and rank the models per segment."""
    if full is None or full.empty:
        return None
    group_col, seg, order = cfg["group_col"], cfg["segment_col"], cfg["segment_order"]
    seg_order = {s: i for i, s in enumerate(order)}
    work = full.assign(**{seg: full[group_col].map(cfg["collapse_map"])}).dropna(subset=[seg])

    # per keep_frac: average of the detailed groups of a segment at the same keep_frac
    by_keep_frac = (work.groupby(["dataset", "keep_frac", "AIU", seg, "model"])
                    .agg(n_detailed_groups=("borda_score", "size"), avg_borda=("borda_score", "mean"))
                    .reset_index()
                    .merge(aiu_levels[["dataset", "keep_frac", "AIU_level"]], on=["dataset", "keep_frac"], how="left"))
    by_keep_frac = (by_keep_frac.assign(_o=by_keep_frac[seg].map(seg_order))
                    .sort_values(["dataset", "_o", "keep_frac", "model"]).drop(columns="_o").reset_index(drop=True))
    by_keep_frac = by_keep_frac[["dataset", "keep_frac", "AIU", "AIU_level", seg, "model",
                                 "n_detailed_groups", "avg_borda"]]

    agg = (work.groupby(["dataset", seg, "model"])
           .agg(n_ballots=("borda_score", "size"), avg_borda=("borda_score", "mean")).reset_index())
    complete = [g.assign(dataset_rank=g["avg_borda"].rank(method="average", ascending=False))
                for _, g in agg.groupby(["dataset", seg]) if len(g) == N_ALGORITHMS]
    if not complete:
        return None
    tidy = pd.concat(complete, ignore_index=True)
    tidy = (tidy.assign(_o=tidy[seg].map(seg_order))
            .sort_values(["dataset", "_o", "dataset_rank"]).drop(columns="_o").reset_index(drop=True))
    tidy = tidy[["dataset", seg, "model", "n_ballots", "avg_borda", "dataset_rank"]]

    final = _final_table(tidy, seg, "avg_borda", order)
    final_matrix = final.pivot_table(index="model", columns=seg, values="final_borda", aggfunc="first")
    final_matrix = final_matrix.reindex(columns=[s for s in order if s in final_matrix.columns])

    # H&M and Amazon matched by ordinal AIU level (their keep_frac values differ)
    by_aiu = _combine_datasets(by_keep_frac, ["AIU_level", seg], "avg_borda")
    by_aiu["AIU_level_display"] = by_aiu["AIU_level"].map(AIU_LEVEL_DISPLAY).fillna(by_aiu["AIU_level"])
    by_aiu["_lo"] = by_aiu["AIU_level"].map(_level_number)
    by_aiu["_so"] = by_aiu[seg].map(seg_order)
    by_aiu = by_aiu.sort_values(["_so", "_lo", "final_rank"]).drop(columns=["_so", "_lo"]).reset_index(drop=True)
    by_aiu = by_aiu[["AIU_level", "AIU_level_display", seg, "model", "HM_borda", "Amazon_borda",
                     "final_borda", "final_rank"]]

    return {
        "file04": {"tidy": tidy, "by_keep_frac": by_keep_frac, **_dataset_matrices(tidy, seg, "avg_borda", order)},
        "file05": {"data": final, "matrix": final_matrix.reset_index(), "by_aiu_level": by_aiu},
    }


# -- Chart and Excel export ------------------------------------------------------------

def plot_segment_borda_chart(final: pd.DataFrame, cfg: dict, out_path: Path) -> None:
    """Grouped bars: x = model, one bar per segment, y = final Borda score."""
    seg = cfg["segment_col"]
    models = sorted(final["model"].unique())
    segments = [s for s in cfg["segment_order"] if s in final[seg].unique()]
    pivot = final.pivot_table(index="model", columns=seg, values="final_borda", aggfunc="first")
    pivot = pivot.reindex(index=models, columns=segments)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(models))
    bar_w = 0.8 / len(segments)
    for i, s in enumerate(segments):
        vals = pivot[s].to_numpy(dtype=float)
        bars = ax.bar(x + (i - (len(segments) - 1) / 2) * bar_w, np.nan_to_num(vals, nan=0.0), width=bar_w,
                      label=cfg["segment_display"].get(s, s), color=_CHART_COLORS[i % len(_CHART_COLORS)])
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Final Borda Score", fontsize=10)
    ax.set_ylim(0, 7)
    ax.set_title(cfg["chart_title"], fontsize=12)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_workbook(sheets: dict[str, pd.DataFrame], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value or "")) for c in col) + 2, 40)
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for i, col_name in enumerate(frame.columns, start=1):
                lname = str(col_name).lower()
                fmt = ("0.000000" if "ndcg" in lname else "0.000" if "borda" in lname
                       else "0.00" if lname in ("rank", "final_rank", "dataset_rank", "aiu") else None)
                if fmt:
                    for row in ws.iter_rows(min_row=2, min_col=i, max_col=i):
                        for cell in row:
                            cell.number_format = fmt
    print(f"  Written: {out_path}")


def main():
    p = argparse.ArgumentParser(description="Compute Borda Count rankings")
    p.add_argument("--input", default=str(INPUT_XLSX))
    p.add_argument("--output-root", default=str(OUTPUT_ROOT))
    args = p.parse_args()
    output_root = Path(args.output_root)

    print(f"Loading: {args.input}")
    df = load_long_all_results(Path(args.input))
    aiu_levels = assign_aiu_levels(df[(df["strategy"] == "random") & (df["cutoff"] == CUTOFF)])

    analyses = {
        "overall": lambda: run_overall(df),
        "coldstart_user": lambda: run_group_analysis(df, USER_GROUP_SRC_COL, "user_group"),
        "longtail_item": lambda: run_group_analysis(df, ITEM_GROUP_SRC_COL, "item_group"),
    }
    for name, run in analyses.items():
        print(f"\n=== {name} ===")
        out_dir = output_root / name
        results = run()
        for stem, sheets in results.items():
            write_workbook(sheets, out_dir / f"{stem}.xlsx")
        if name in SEGMENT_CONFIG:
            cfg = SEGMENT_CONFIG[name]
            seg = collapse_and_aggregate(results.get("01_full_borda_count", {}).get("data"), cfg, aiu_levels)
            if seg is None:
                print("  No segment output")
                continue
            write_workbook(seg["file04"], out_dir / f"{cfg['file04']}.xlsx")
            write_workbook(seg["file05"], out_dir / f"{cfg['file05']}.xlsx")
            plot_segment_borda_chart(seg["file05"]["data"], cfg, out_dir / "charts" / cfg["chart_name"])
    print("\nDone.")


if __name__ == "__main__":
    main()
