"""
Aggregate the replicates (one per thinning seed) for the Results chapter.

For every sparsity level (dataset x thinning variant) and every metric
  * overall nDCG@20                        -> Table 5.1
  * nDCG@20 per user group  U1 .. U21+      -> Table 5.2
  * nDCG@20 per item group  Pop1 .. Pop21+  -> Table 5.3
it computes the mean and sample standard deviation over the replicates per model,
marks the best model (highest mean), and runs a paired t-test (pairs = replicates)
for every model pair (9 models -> 36 tests per sparsity level and metric), with a
Holm correction over those 36 tests.  Models whose Holm-adjusted p-value
against the best model is >= 0.05 are marked as "not significantly different
from the best".

With a single replicate only the mean and the best model are produced; the
standard deviation and the significance tests are left empty (not available).
Before aggregating, every (sparsity level, model) must have a result in every
replicate; otherwise the run stops and lists what is missing.

Inputs (one folder per replicate seed S)
  results/runs/seed<S>/{elliot,recbole}/    evaluation outputs
  data/processed/seed<S>/                   per-replicate data (group sizes, AIU)

Outputs
  results/_summary/runs/performance_summary_seed<S>.xlsx   per-replicate summary
  results/_summary/performance_summary_mean.xlsx           mean over replicates, same schema
                                                           (input for plot_performance_charts.py
                                                           and compute_borda_count.py)
  results/_summary/group_support_mean.xlsx                 mean test users per user/pop group and
                                                           level; ignored (low-support) cells underlined
  results/performance/ttest_holm_pvalues.xlsx              every p-value (raw + Holm) and the
                                                           per-replicate values behind them
  results/performance/tables_5_1_to_5_3.xlsx / .docx       Tables 5.1-5.3 (mean +- std, best in bold,
                                                           marker for "not significantly different
                                                           from the best")

Usage
  python scripts/analysis/aggregate_runs.py                         # every seed found in results/runs/
  python scripts/analysis/aggregate_runs.py --seed 2020 2021 2022   # a subset
  python scripts/analysis/aggregate_runs.py --skip-summaries        # reuse existing per-replicate summaries
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.paths import discover_runs, processed_dir, results_dir, run_name  # noqa: E402

RUN_SUMMARY_DIR = PROJECT_ROOT / "results" / "_summary" / "runs"
MEAN_SUMMARY = PROJECT_ROOT / "results" / "_summary" / "performance_summary_mean.xlsx"
PERF_DIR = PROJECT_ROOT / "results" / "performance"

RUNS: list[str] = []   # replicate names ("seed<S>"), set in main()
CUTOFF = 20
ALPHA = 0.05
MARKER = "†"  # dagger: not significantly different from the best model
# A group at a sparsity level is ignored when its share of the level's test
# users, averaged over the replicates, is below this value (random levels only).
LOW_SUPPORT_MIN_SHARE = 0.005

MODEL_ORDER = ["Random", "Pop", "ItemKNN", "VSM", "BPR", "NeuMF", "LightGCN", "SASRec", "TwoTower"]
DATASET_ORDER = ["amazon", "hm"]
DATASET_DISPLAY = {"amazon": "Amazon", "hm": "H&M"}
STRATEGY_ORDER = {"random": 0, "head": 1, "tail": 2, "base": 3}

USER_GROUPS = [("U1", "nDCG_u1"), ("U2-5", "nDCG_u2_5"), ("U6-10", "nDCG_u6_10"),
               ("U11-20", "nDCG_u11_20"), ("U21+", "nDCG_u21plus")]
POP_GROUPS = [("Pop1", "nDCG_pop1"), ("Pop2-5", "nDCG_pop2_5"), ("Pop6-10", "nDCG_pop6_10"),
              ("Pop11-20", "nDCG_pop11_20"), ("Pop21+", "nDCG_pop21plus")]

KEY_COLS = ["framework", "experiment", "dataset", "strategy", "keep_frac", "model", "cutoff"]


# -- 1. per-run summaries ------------------------------------------------------

def build_run_summaries(seeds: list[int]) -> None:
    RUN_SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        r = run_name(seed)
        out = RUN_SUMMARY_DIR / f"performance_summary_{r}.xlsx"
        cmd = [
            sys.executable, str(Path(__file__).with_name("build_performance_summary.py")),
            "--results-root", str(results_dir(seed) / "recbole"),
            "--processed-root", str(processed_dir(seed)),
            "--output", str(out),
        ]
        print(f"[run {r}] building per-run summary ...", flush=True)
        res = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-3000:], res.stderr[-3000:])
            raise SystemExit(f"build_performance_summary.py failed for run {r}")


def load_runs(runs: list[str]) -> pd.DataFrame:
    frames = []
    for r in runs:
        df = pd.read_excel(RUN_SUMMARY_DIR / f"performance_summary_{r}.xlsx",
                           sheet_name="long_all_results", engine="openpyxl")
        df["run"] = r
        frames.append(df)
    long = pd.concat(frames, ignore_index=True)
    long["cutoff"] = long["cutoff"].astype(int)
    long["keep_frac"] = long["keep_frac"].astype(float)
    return long


def check_complete(raw: pd.DataFrame) -> None:
    """Stop if a (sparsity level, model) has no result in some replicate.

    A missing row, or a missing overall nDCG, means training or evaluation did not
    finish. A group metric that is empty because the group has no test users
    (n_test_<group> == 0) is a valid "not available" and is not reported."""
    d = raw[(raw["cutoff"] == CUTOFF) & raw["model"].isin(MODEL_ORDER)]
    ok = d[d["nDCG"].notna()]
    done = set(zip(ok["experiment"], ok["model"], ok["run"]))
    missing = [f"{e} / {m} / {r}: no overall nDCG@{CUTOFF}"
               for e, m, r in itertools.product(d["experiment"].unique(), d["model"].unique(), RUNS)
               if (e, m, r) not in done]
    for _, col in USER_GROUPS + POP_GROUPS:
        s = col.removeprefix("nDCG_")
        bad = d[(d[f"n_test_{s}"] > 0) & d[col].isna()]
        missing += [f"{e} / {m} / {r}: no {col}" for e, m, r in zip(bad["experiment"], bad["model"], bad["run"])]
    if missing:
        shown = "\n  ".join(missing[:30])
        raise SystemExit(f"Incomplete results ({len(missing)} missing); finish training/evaluation first:\n  {shown}"
                         + ("\n  ..." if len(missing) > 30 else ""))


def group_share_mean(long: pd.DataFrame) -> pd.DataFrame:
    """Per experiment: mean over runs of each group's test-user count and share
    (n_test_{group} / n_test_users), plus the low-support decision."""
    per_run = long.drop_duplicates(["experiment", "run"])
    rows = []
    for exp, g in per_run.groupby("experiment", sort=False):
        row = {"dataset": g["dataset"].iloc[0], "strategy": g["strategy"].iloc[0],
               "keep_frac": g["keep_frac"].iloc[0], "experiment": exp,
               "n_runs": len(g), "n_test_users": g["n_test_users"].mean(), "AIU": g["AIU"].mean()}
        for _, col in USER_GROUPS + POP_GROUPS:
            s = col.removeprefix("nDCG_")
            share = g[f"n_test_{s}"] / g["n_test_users"]
            row[f"n_{s}"] = g[f"n_test_{s}"].mean()
            row[f"share_{s}"] = share.mean()
            row[f"excluded_{s}"] = bool(g["strategy"].iloc[0] == "random"
                                        and share.mean() < LOW_SUPPORT_MIN_SHARE)
        rows.append(row)
    return pd.DataFrame(rows)


def exclude_low_support_conditions(long: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    """A group at a sparsity level (experiment) whose test-user share, averaged
    over the replicates, is below LOW_SUPPORT_MIN_SHARE is excluded in every run and
    for every model, even if single runs are above the threshold: the
    low_support_* flag is reset to that decision and the group metrics
    (Recall_/nDCG_{group}) are blanked, so no mean, std, t-test, chart point or
    Borda score is computed for it."""
    long = long.copy()
    excl = support.set_index("experiment")
    for _, col in USER_GROUPS + POP_GROUPS:
        s = col.removeprefix("nDCG_")
        flag = f"low_support_{s}"
        long[flag] = long["experiment"].map(excl[f"excluded_{s}"]).fillna(False).astype(bool)
        cols = [c for c in (f"Recall_{s}", f"nDCG_{s}") if c in long.columns]
        long.loc[long[flag], cols] = np.nan
    return long


def aiu_label(aiu: float) -> str:
    """Rounded AIU milestone used in the thesis: 2, 4, 9, 15, 24."""
    return f"{round(aiu):d}"


def write_group_support_table(support: pd.DataFrame, path: Path) -> None:
    """Mean number (and %) of test users per user group and popularity group,
    per sparsity level; excluded (low-support) cells are underlined."""
    from openpyxl.styles import Alignment, Font
    s = support.copy()
    s["_k"] = level_sort_key(s)
    s = s.sort_values("_k")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for sheet, groups in (("User groups", USER_GROUPS), ("Pop groups", POP_GROUPS)):
            out = pd.DataFrame({
                "Dataset": s["dataset"].map(DATASET_DISPLAY).fillna(s["dataset"]),
                "Thinning": s["strategy"].str.capitalize(),
                "AIU": s["AIU"].map(aiu_label),
                "Test users": s["n_test_users"].round(0).astype(int),
            })
            for label, col in groups:
                suf = col.removeprefix("nDCG_")
                out[label] = [f"{int(np.ceil(n)):,} ({100 * p:.1f}%)" for n, p in zip(s[f"n_{suf}"], s[f"share_{suf}"])]
            out.to_excel(xw, sheet_name=sheet, index=False)
            ws = xw.sheets[sheet]
            for j, (_, col) in enumerate(groups, start=5):
                suf = col.removeprefix("nDCG_")
                for i, ex in enumerate(s[f"excluded_{suf}"], start=2):
                    if ex:
                        ws.cell(row=i, column=j).font = Font(underline="single", color="C00000")
            for c in ws.columns:
                ws.column_dimensions[c[0].column_letter].width = max(len(str(x.value or "")) for x in c) + 2
                for x in c:
                    x.alignment = Alignment(horizontal="left" if x.column <= 3 else "right")
            ws.cell(row=len(out) + 3, column=1, value=(
                f"Mean over {len(RUNS)} replicates (rounded up): number of test users in the group "
                "(share of the level's test users). "
                f"Underlined (red): mean share < {100 * LOW_SUPPORT_MIN_SHARE:g}% -> group ignored at this level "
                "in all tables, t-tests, charts and Borda counts (random thinning levels only)."))
    print(f"[groups] {path.relative_to(PROJECT_ROOT)}")


# -- 2. mean workbook (same schema as performance_summary.xlsx) ----------------

def write_mean_summary(long: pd.DataFrame, n_runs: int, raw: pd.DataFrame) -> pd.DataFrame:
    flag_cols = [c for c in long.columns if c.startswith("low_support_")]
    num_cols = [c for c in long.select_dtypes(include="number").columns
                if c not in KEY_COLS and c not in flag_cols]
    other_cols = [c for c in long.columns
                  if c not in KEY_COLS + num_cols + flag_cols + ["run"]]

    g = long.groupby(KEY_COLS, sort=False, dropna=False)
    mean = g[num_cols].mean()
    flags = g[flag_cols].agg(lambda s: bool(s.astype(bool).any())) if flag_cols else None
    first = g[other_cols].first() if other_cols else None
    counts = g.size().rename("n_runs")
    parts = [mean, counts] + [p for p in (flags, first) if p is not None]
    out = pd.concat(parts, axis=1).reset_index()

    order = [c for c in long.columns if c in out.columns and c != "run"] + ["n_runs"]
    out = out[order]
    MEAN_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(MEAN_SUMMARY, engine="openpyxl") as xw:
        out.to_excel(xw, sheet_name="long_all_results", index=False)
        raw.to_excel(xw, sheet_name="long_all_runs", index=False)
    print(f"[mean] {MEAN_SUMMARY.relative_to(PROJECT_ROOT)}  ({len(out)} rows, mean of {n_runs} runs)")
    return out


# -- 3. statistics -------------------------------------------------------------

def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjustment; NaN entries are ignored and stay NaN."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    m = len(idx)
    if m == 0:
        return adj.tolist()
    order = idx[np.argsort(p[idx])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    """Paired t-test over runs present in both; returns (t, p, n_pairs).

    Zero-variance differences (e.g. deterministic models on identical data) are
    resolved explicitly: identical -> p = 1, constant non-zero shift -> p = 0.
    """
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    n = int(mask.sum())
    if n < 2:
        return float("nan"), float("nan"), n
    d = a - b
    if np.allclose(d.std(ddof=1), 0.0, atol=1e-15):
        if np.allclose(d.mean(), 0.0, atol=1e-15):
            return 0.0, 1.0, n
        return float(np.sign(d.mean()) * np.inf), 0.0, n
    t, p = stats.ttest_rel(a, b)
    return float(t), float(p), n


def analyse(long20: pd.DataFrame, metric_col: str, group_label: str, runs: list[str],
            masked: pd.Series | None) -> tuple[list[dict], list[dict]]:
    """Return (summary rows per model, p-value rows per pair) for one metric across all levels.

    Levels excluded for low support (see exclude_low_support_conditions) get
    summary rows with excluded=True and no statistics, and no p-value rows."""
    summary_rows, pval_rows = [], []
    for exp, sub in long20.groupby("experiment", sort=False):
        piv = sub.pivot_table(index="model", columns="run", values=metric_col, aggfunc="first")
        piv = piv.reindex(columns=runs)
        models = [m for m in MODEL_ORDER if m in piv.index]
        meta = sub.iloc[0]
        if masked is not None and bool(masked.loc[sub.index].any()):
            for m in [m for m in MODEL_ORDER if m in set(sub["model"])]:
                summary_rows.append({
                    "dataset": meta["dataset"], "strategy": meta["strategy"], "keep_frac": meta["keep_frac"],
                    "experiment": exp, "AIU": sub["AIU"].mean() if "AIU" in sub else np.nan,
                    "metric": group_label, "model": m, "excluded": True, "n_runs": 0,
                    "mean": np.nan, "std": np.nan, "is_best": False,
                    "p_holm_vs_best": np.nan, "not_sig_vs_best": False,
                    **{f"run_{r}": np.nan for r in runs},
                })
            continue
        means = piv.loc[models].mean(axis=1, skipna=True)
        stds = piv.loc[models].std(axis=1, ddof=1, skipna=True)
        valid = means.dropna()
        best = valid.idxmax() if not valid.empty else None

        pairs = list(itertools.combinations(models, 2)) if len(runs) > 1 else []
        tests = [paired_t(piv.loc[a].to_numpy(float), piv.loc[b].to_numpy(float)) for a, b in pairs]
        p_adj = holm([t[1] for t in tests])
        p_vs_best = {}
        for (a, b), (t, p, n), pa in zip(pairs, tests, p_adj):
            pval_rows.append({
                "dataset": meta["dataset"], "strategy": meta["strategy"], "keep_frac": meta["keep_frac"],
                "experiment": exp, "metric": group_label, "model_a": a, "model_b": b,
                "mean_a": means.get(a), "mean_b": means.get(b), "n_pairs": n,
                "t": t, "p_raw": p, "p_holm": pa,
                "significant": (pa < ALPHA) if not np.isnan(pa) else None,
            })
            if best in (a, b):
                p_vs_best[b if a == best else a] = pa
        for m in models:
            p = p_vs_best.get(m, np.nan)
            summary_rows.append({
                "dataset": meta["dataset"], "strategy": meta["strategy"], "keep_frac": meta["keep_frac"],
                "experiment": exp, "AIU": sub["AIU"].mean() if "AIU" in sub else np.nan,
                "metric": group_label, "model": m, "excluded": False,
                "n_runs": int(piv.loc[m].notna().sum()),
                "mean": means[m], "std": stds[m], "is_best": m == best,
                "p_holm_vs_best": p,
                "not_sig_vs_best": (m != best) and (not np.isnan(p)) and p >= ALPHA,
                **{f"run_{r}": piv.loc[m].get(r) for r in runs},
            })
    return summary_rows, pval_rows


def level_sort_key(df: pd.DataFrame) -> pd.Series:
    return (df["dataset"].map({d: i for i, d in enumerate(DATASET_ORDER)}).fillna(9) * 1000
            + df["strategy"].map(STRATEGY_ORDER).fillna(9) * 100
            + df["keep_frac"])


def level_label(row) -> str:
    strat = row["strategy"].capitalize()
    return f"{strat} {row['keep_frac']:g}"


# -- 4. tables -----------------------------------------------------------------

def fmt_cell(mean: float, std: float, marker: bool, excluded: bool = False) -> str:
    if excluded:
        return "N/A"
    if pd.isna(mean):
        return "-"
    s = f"{mean:.4f} ± {std:.4f}" if not pd.isna(std) else f"{mean:.4f}"
    return s + (f" {MARKER}" if marker else "")


def make_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Wide table: one row per (metric, dataset, level); one column per model."""
    s = summary.copy()
    s["_k"] = level_sort_key(s)
    s["Dataset"] = s["dataset"].map(DATASET_DISPLAY).fillna(s["dataset"])
    s["Level"] = s.apply(level_label, axis=1)
    s["cell"] = [fmt_cell(m, sd, ns, ex) for m, sd, ns, ex
                 in zip(s["mean"], s["std"], s["not_sig_vs_best"], s["excluded"])]
    idx = ["metric", "_k", "Dataset", "Level", "AIU"]
    wide = s.pivot_table(index=idx, columns="model", values="cell", aggfunc="first").reset_index()
    best = s[s["is_best"]].set_index(["metric", "_k"])["model"]
    wide["_best"] = [best.get((m, k)) for m, k in zip(wide["metric"], wide["_k"])]
    # second best = highest mean among the other models
    second = (s[~s["is_best"] & s["mean"].notna()].sort_values("mean", ascending=False)
              .drop_duplicates(["metric", "_k"]).set_index(["metric", "_k"])["model"])
    wide["_second"] = [second.get((m, k)) for m, k in zip(wide["metric"], wide["_k"])]
    metric_order = {m: i for i, m in enumerate(dict.fromkeys(summary["metric"]))}
    wide = wide.sort_values(["metric", "_k"], key=lambda c: c.map(metric_order) if c.name == "metric" else c)
    cols = ["metric", "Dataset", "Level", "AIU"] + [m for m in MODEL_ORDER if m in wide.columns] + ["_best", "_second"]
    wide = wide[cols].reset_index(drop=True)
    wide["AIU"] = wide["AIU"].round(2)
    return wide


def table_note() -> str:
    if len(RUNS) < 2:
        basis = "Single replicate: standard deviation and significance tests are not available."
    else:
        basis = (f"Mean ± std over {len(RUNS)} replicates. {MARKER}: not significantly different from the best "
                 f"model (paired t-test, Holm-corrected over all model pairs, p >= {ALPHA}).")
    return (f"nDCG@{CUTOFF}. {basis} Bold: best model per row. Underlined: second-best model. "
            f"N/A: group excluded at this level (mean share of test users < {100 * LOW_SUPPORT_MIN_SHARE:g}%).")


def write_tables_xlsx(tables: dict[str, pd.DataFrame], path: Path) -> None:
    from openpyxl.styles import Alignment, Font
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, wide in tables.items():
            show = wide.drop(columns=["_best", "_second"])
            if show["metric"].nunique() == 1:
                show = show.drop(columns="metric")
            show.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            header = [c.value for c in ws[1]]
            for r, (best, second) in enumerate(zip(wide["_best"], wide["_second"]), start=2):
                if best in header:
                    ws.cell(row=r, column=header.index(best) + 1).font = Font(bold=True)
                if second in header:
                    ws.cell(row=r, column=header.index(second) + 1).font = Font(underline="single")
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col) + 2
                ws.column_dimensions[col[0].column_letter].width = min(width, 24)
                for c in col:
                    c.alignment = Alignment(horizontal="center" if c.column > 2 else "left")
            ws.cell(row=len(wide) + 3, column=1, value=table_note())
    print(f"[tables] {path.relative_to(PROJECT_ROOT)}")


def write_tables_docx(tables: dict[str, pd.DataFrame], captions: dict[str, str], path: Path) -> None:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for name, wide in tables.items():
        doc.add_paragraph(captions[name]).runs[0].bold = True
        models = [m for m in MODEL_ORDER if m in wide.columns]
        multi = wide["metric"].nunique() > 1
        cols = (["Group"] if multi else []) + ["Dataset", "Level", "AIU"] + models
        t = doc.add_table(rows=1, cols=len(cols))
        t.style = "Table Grid"
        for j, c in enumerate(cols):
            t.rows[0].cells[j].text = c
            t.rows[0].cells[j].paragraphs[0].runs[0].bold = True
        for _, row in wide.iterrows():
            cells = t.add_row().cells
            vals = ([row["metric"]] if multi else []) + [row["Dataset"], row["Level"], f"{row['AIU']:.2f}"] \
                + [row[m] if isinstance(row[m], str) else "-" for m in models]
            for j, v in enumerate(vals):
                cells[j].text = str(v)
                run = cells[j].paragraphs[0].runs[0]
                run.font.size = Pt(7)
                if j >= len(cols) - len(models):
                    model = models[j - (len(cols) - len(models))]
                    if model == row["_best"]:
                        run.bold = True
                    elif model == row["_second"]:
                        run.underline = True
        doc.add_paragraph(table_note()).runs[0].italic = True
        doc.add_page_break()
    doc.save(path)
    print(f"[tables] {path.relative_to(PROJECT_ROOT)}")


# -- main ----------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, nargs="+", default=None,
                    help="Replicate seeds to aggregate (default: every results/runs/seed<S>/ found).")
    ap.add_argument("--skip-summaries", action="store_true",
                    help="Reuse results/_summary/runs/performance_summary_seed<S>.xlsx instead of rebuilding them.")
    args = ap.parse_args()

    seeds = list(dict.fromkeys(args.seed or discover_runs()))   # drop repeated seeds
    if not seeds:
        raise SystemExit("No replicates found under results/runs/; pass --seed.")
    global RUNS
    RUNS = [run_name(s) for s in seeds]
    print(f"Aggregating {len(RUNS)} replicates: {', '.join(RUNS)}")

    if not args.skip_summaries:
        build_run_summaries(seeds)
    raw = load_runs(RUNS)
    check_complete(raw)
    support = group_share_mean(raw)
    long = exclude_low_support_conditions(raw, support)
    write_mean_summary(long, len(RUNS), raw)
    write_group_support_table(support, MEAN_SUMMARY.parent / "group_support_mean.xlsx")

    long20 = long[long["cutoff"] == CUTOFF].copy()
    long20 = long20[long20["model"].isin(MODEL_ORDER)]

    specs = {"Table 5.1": [("nDCG@20", "nDCG", None)]}
    for key, groups in (("Table 5.2", USER_GROUPS), ("Table 5.3", POP_GROUPS)):
        specs[key] = []
        for label, col in groups:
            flag = "low_support_" + col.split("nDCG_", 1)[1]
            masked = long20[flag].fillna(False).astype(bool) if flag in long20 else None
            specs[key].append((label, col, masked))

    all_summary, all_p, tables = [], {}, {}
    for key, items in specs.items():
        rows_s, rows_p = [], []
        for label, col, masked in items:
            s, p = analyse(long20, col, label, RUNS, masked)
            rows_s += s
            rows_p += p
        summ = pd.DataFrame(rows_s)
        tables[key] = make_table(summ)
        all_summary.append(summ.assign(table=key))
        all_p[key] = pd.DataFrame(rows_p)

    PERF_DIR.mkdir(exist_ok=True)
    pv_path = PERF_DIR / "ttest_holm_pvalues.xlsx"
    readme = pd.DataFrame({"note": [
        f"Paired t-test (scipy.stats.ttest_rel) over the {len(RUNS)} replicates ({', '.join(RUNS)}), nDCG@{CUTOFF}. "
        "With fewer than 2 replicates the t-tests and standard deviations are not available (empty).",
        "One family per sparsity level (experiment) and metric: all model pairs (9 models -> 36 tests), "
        "Holm step-down correction within the family.",
        f"significant = p_holm < {ALPHA}.",
        "Zero-variance differences: identical values -> p = 1; constant non-zero shift -> p = 0.",
        f"A group at a sparsity level whose share of the level's test users, averaged over the "
        f"{len(RUNS)} replicates, is < {100 * LOW_SUPPORT_MIN_SHARE:g}% is excluded in all runs and for all models "
        "(even if single runs are above): no mean/std and no t-tests (excluded = True in 5.x_values, "
        "N/A in the tables). See results/_summary/group_support_mean.xlsx.",
        "Sheets 5.x_pvalues: every pair. Sheets 5.x_values: per-model mean/std, best model, per-run values.",
    ]})
    with pd.ExcelWriter(pv_path, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        for key, p in all_p.items():
            tag = key.split()[1]
            p.to_excel(xw, sheet_name=f"{tag}_pvalues", index=False)
        for summ in all_summary:
            tag = summ["table"].iloc[0].split()[1]
            summ.drop(columns="table").to_excel(xw, sheet_name=f"{tag}_values", index=False)
    print(f"[p-values] {pv_path.relative_to(PROJECT_ROOT)}  "
          + ", ".join(f"{k}: {len(v)} tests" for k, v in all_p.items()))

    captions = {
        "Table 5.1": f"Table 5.1. nDCG@{CUTOFF} per model and sparsity level",
        "Table 5.2": f"Table 5.2. nDCG@{CUTOFF} per user group",
        "Table 5.3": f"Table 5.3. nDCG@{CUTOFF} per item popularity group",
    }
    write_tables_xlsx(tables, PERF_DIR / "tables_5_1_to_5_3.xlsx")
    write_tables_docx(tables, captions, PERF_DIR / "tables_5_1_to_5_3.docx")


if __name__ == "__main__":
    main()
