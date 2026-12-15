"""
Build a unified performance summary Excel from the Elliot and RecBole result files of one replicate.

Usage (normally called by aggregate_runs.py):
    python scripts/build_performance_summary.py \
        --elliot-results-root results/runs/seed2020/elliot \
        --recbole-results-root results/runs/seed2020/recbole \
        --processed-root data/processed/seed2020 --reports-root data/reports/seed2020 \
        --output results/_summary/runs/performance_summary_seed2020.xlsx
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# -- Paths ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# -- Constants -----------------------------------------------------------------

MAIN_METRICS     = ["Precision", "Recall", "nDCG", "MAP", "MRR"]
COLD_U1_METRICS  = ["Recall_u1", "nDCG_u1"]
# Canonical beyond-accuracy column names used in long_df and summary sheets.
# Elliot native -> canonical:  ARP->AveragePopularity, APLT->TailPercentage (rename at collect time)
# RecBole source: *_evaluation.tsv written by external/recbole/run_evaluation.py (already canonical)
BEYOND_ACCURACY_METRICS = ["ItemCoverage", "AveragePopularity", "Gini", "TailPercentage"]
# The 21-40 and 41+ groups are replaced by a single 21+ group, read directly
# from the result files (RecBole ndcg_u21plus / ndcg_pop21plus, Elliot
# nDCG_u21plus / nDCG_pop21plus).
POP_GROUP_SUFFIXES  = ["pop1", "pop2_5", "pop6_10", "pop11_20", "pop21plus"]
USER_GROUP_SUFFIXES = ["u1", "u2_5", "u6_10", "u11_20", "u21plus"]
POP_METRICS  = [f"Recall_{s}" for s in POP_GROUP_SUFFIXES] + [f"nDCG_{s}" for s in POP_GROUP_SUFFIXES]
USER_METRICS = [f"Recall_{s}" for s in USER_GROUP_SUFFIXES] + [f"nDCG_{s}" for s in USER_GROUP_SUFFIXES]
# Coarser popularity groups derived from the fine groups above (not read from
# result files). Valid because the split is leave-one-out: each test user has
# exactly one GT item, so each user falls in exactly one fine group and the
# merged value is the user-count-weighted mean of its fine groups.
MERGED_POP_GROUPS: dict[str, list[str]] = {
    "pop1_20":   ["pop1", "pop2_5", "pop6_10", "pop11_20"],
}
MERGED_POP_METRICS = [f"{m}_{s}" for s in MERGED_POP_GROUPS for m in ("Recall", "nDCG")]

# Low-support rule for group metrics (random strategy only), identical for user
# and popularity groups: a variant's group value is flagged when the group's
# eligible test users are below this share of all test users of that variant.
# Flagged values stay in the workbook; charts and Borda drop them via low_support_*.
GROUP_MIN_SHARE = 0.005
# Full metric set carried through build_long / check_and_dedup / build_wide
RESULT_METRICS = MAIN_METRICS + BEYOND_ACCURACY_METRICS + POP_METRICS + USER_METRICS + MERGED_POP_METRICS

# Mapping: canonical name -> Elliot TSV column name (Elliot uses its own metric class names)
_ELLIOT_BEYOND_COL: dict[str, str] = {
    "ItemCoverage":      "ItemCoverage",  # same in both
    "AveragePopularity": "ARP",           # Elliot class ARP
    "Gini":              "Gini",          # same in both
    "TailPercentage":    "APLT",          # Elliot class APLT
}

# Mapping: RecBole evaluation.tsv raw metric name (lowercase, no @cutoff) -> canonical
# Used when parsing *_evaluation.tsv wide-format files
_RECBOLE_EVAL_COL: dict[str, str] = {
    "precision": "Precision", "recall": "Recall", "ndcg": "nDCG",
    "map": "MAP", "mrr": "MRR",
    "itemcoverage": "ItemCoverage", "averagepopularity": "AveragePopularity",
    "giniindex": "Gini", "tailpercentage": "TailPercentage",
    **{f"recall_{s}": f"Recall_{s}" for s in POP_GROUP_SUFFIXES},
    **{f"ndcg_{s}":   f"nDCG_{s}"   for s in POP_GROUP_SUFFIXES},
    **{f"recall_{s}": f"Recall_{s}" for s in USER_GROUP_SUFFIXES},
    **{f"ndcg_{s}":   f"nDCG_{s}"   for s in USER_GROUP_SUFFIXES},
}


_STRATEGY_ORDER  = {"base": 0, "head": 1, "random": 2, "tail": 3}

SPARSITY_OUT = [
    "n_interactions", "n_interactions_x1000",
    "oss_pct", "uss", "iss",
    "user_gini", "item_gini",
    "coldstart_user_pct", "coldstart_item_pct",
]

# Display-only rename applied at the Excel-writing boundary (write_excel()).
# Internal column names (oss_pct/uss/iss) are kept everywhere else so that
# the data/reports/*_summary.csv fallback (try_sparsity_from_reports, which
# matches against those CSVs' real column names) keeps working unchanged.
SPARSITY_DISPLAY_RENAME = {"oss_pct": "MD", "uss": "AIU", "iss": "AII"}

# Default expected framework(s) per model - used ONLY when the model is not
# detected in any framework from actual data AND no CLI override is given.

# Models trained by Elliot but evaluated by RecBole (external/recbole/run_evaluation.py
# on the validation-masked Top-K TSV written by scripts/run_elliot.py). Their
# Elliot-native *_cutoff_*.tsv rows are computed on the UNMASKED list, so they
# are dropped and only the RecBole *_evaluation.tsv rows are reported.
RECBOLE_EVALUATED_ELLIOT_MODELS = {"VSM"}

# Short canonical name lookup (prefix of full model string, lowercased)
_MODEL_NORM: dict[str, str] = {
    "funksvd":  "FunkSVD",
    "vsm":      "VSM",
    "itemknn":  "ItemKNN",
    "bpr":      "BPR",
    "neumf":    "NeuMF",
    "mostpop":  "MostPop",
    "fm":       "FM",
    "lightgcn": "LightGCN",
    "ngcf":     "NGCF",
}

# -- Experiment name patterns (Fix #7: support underscores/digits in dataset) --

_EXP_KEEP_PAT = re.compile(
    r"^(?P<dataset>.+?)_(?P<strategy>random|head|tail)_keep(?P<keep_frac>\d+(?:\.\d+)?)$"
)
_EXP_BASE_PAT = re.compile(r"^(?P<dataset>.+?)_dedup_base_split$")


# -- Helpers -------------------------------------------------------------------

def normalize_model(raw: str) -> str | None:
    """'FunkSVD_seed=42_...' -> 'FunkSVD'. Returns None if unrecognised."""
    prefix = str(raw).split("_")[0].lower()
    return _MODEL_NORM.get(prefix)


def parse_experiment_name(name: str) -> dict:
    """
    Parse experiment folder name into dataset / strategy / keep_frac.
    Supports dataset names with underscores, digits, hyphens.
    """
    m = _EXP_KEEP_PAT.match(name)
    if m:
        kf = float(m.group("keep_frac"))
        if not (0 < kf <= 1):
            raise ValueError(f"keep_frac={kf} not in (0,1] for experiment '{name}'")
        strat = m.group("strategy")
        return {"dataset": m.group("dataset"), "strategy": strat, "keep_frac": kf}

    m = _EXP_BASE_PAT.match(name)
    if m:
        return {"dataset": m.group("dataset"), "strategy": "base", "keep_frac": 1.0}

    raise ValueError(f"Cannot parse experiment name: '{name}'")


def load_metadata(exp_name: str, processed_root: Path) -> dict:
    """Load k_user, k_item and train_metrics from metadata.json."""
    mj = processed_root / exp_name / "metadata.json"
    if not mj.exists():
        return {}
    try:
        data = json.loads(mj.read_text(encoding="utf-8"))
        result = {
            "k_user": data.get("k_user"),
            "k_item": data.get("k_item"),
        }
        tm = data.get("train_metrics", {})
        if tm:
            ni = tm.get("n_interactions", float("nan"))
            result.update({
                "n_interactions":       ni,
                "n_interactions_x1000": ni / 1000,
                "oss_pct":              tm.get("oss", float("nan")) * 100,
                "uss":                  tm.get("uss", float("nan")),
                "iss":                  tm.get("iss", float("nan")),
                "user_gini":            tm.get("user_gini", float("nan")),
                "item_gini":            tm.get("item_gini", float("nan")),
                "coldstart_user_pct":   tm.get("coldstart_user", float("nan")) * 100,
                "coldstart_item_pct":   tm.get("coldstart_item", float("nan")) * 100,
            })
        return result
    except Exception as e:
        print(f"[WARN] metadata.json read error for {exp_name}: {e}")
        return {}


# -- Group eligibility (NaN vs valid-zero for grouped metrics) -----------------

# Predicates mirror those in user_group_metric.py and RecBole metrics.py.
# Defined locally so this script has no dependency on those modules.
_LOCAL_USER_BINS: list[tuple] = [
    ("u1",      lambda c: c == 1),
    ("u2_5",    lambda c: 2 <= c <= 5),
    ("u6_10",   lambda c: 6 <= c <= 10),
    ("u11_20",  lambda c: 11 <= c <= 20),
    ("u21plus", lambda c: c >= 21),
]
_LOCAL_POP_BINS: list[tuple] = [
    ("pop1",      lambda c: c == 1),
    ("pop2_5",    lambda c: 2 <= c <= 5),
    ("pop6_10",   lambda c: 6 <= c <= 10),
    ("pop11_20",  lambda c: 11 <= c <= 20),
    ("pop21plus", lambda c: c >= 21),
]

# Map canonical metric name -> eligibility-cache key used by compute_group_eligibility.
# User suffixes ("u1", "u2_5", ...) -> key "user_u1", "user_u2_5", ...
# Pop  suffixes ("pop1", ...)       -> key "pop_pop1", ...
_METRIC_GROUP_KEY: dict[str, str] = {
    **{f"Recall_{s}": f"user_{s}" for s in USER_GROUP_SUFFIXES},
    **{f"nDCG_{s}":   f"user_{s}" for s in USER_GROUP_SUFFIXES},
    **{f"Recall_{s}": f"pop_{s}"  for s in POP_GROUP_SUFFIXES},
    **{f"nDCG_{s}":   f"pop_{s}"  for s in POP_GROUP_SUFFIXES},
}

_GROUP_ELIGIBILITY_CACHE: dict[tuple, dict[str, int]] = {}


def compute_group_eligibility(exp_name: str, processed_root: Path) -> dict[str, int]:
    """Return per-group eligible-evaluation user counts from train/test TSV files.

    Keys:  "user_u1", "user_u2_5", ..., "pop_pop1", "pop_pop2_5", ...
    Value: number of users who have >=1 test GT entry in that group (0 -> not evaluable).

    For user groups  : users whose train-interaction count falls in the bin AND
                       who appear in test.tsv (have at least one GT item).
    For pop groups   : users who have >=1 test GT item whose train-interaction count
                       falls in the bin.

    Returns an empty dict when train.tsv / test.tsv are not found; callers treat
    this as "unknown" and leave metric values unchanged.
    Results are cached keyed by (exp_name, str(processed_root)).
    """
    cache_key = (exp_name, str(processed_root))
    if cache_key in _GROUP_ELIGIBILITY_CACHE:
        return _GROUP_ELIGIBILITY_CACHE[cache_key]

    train_path = processed_root / exp_name / "train.tsv"
    test_path  = processed_root / exp_name / "test.tsv"
    result: dict[str, int] = {}

    if not train_path.exists() or not test_path.exists():
        _GROUP_ELIGIBILITY_CACHE[cache_key] = result
        return result

    try:
        # col 0 = user, col 1 = item; works for 2- or 3-column files (no header)
        train_df = pd.read_csv(train_path, sep="\t", header=None, usecols=[0, 1])
        test_df  = pd.read_csv(test_path,  sep="\t", header=None, usecols=[0, 1])
    except Exception as e:
        print(f"[WARN] compute_group_eligibility({exp_name}): read error - {e}")
        _GROUP_ELIGIBILITY_CACHE[cache_key] = result
        return result

    u_col, i_col = train_df.columns[0], train_df.columns[1]
    tu_col, ti_col = test_df.columns[0], test_df.columns[1]

    user_train_counts = train_df.groupby(u_col).size()
    item_train_counts = train_df.groupby(i_col).size()

    test_users_set = set(test_df[tu_col].unique())
    result["n_test_users"] = len(test_users_set)
    # {user: set(test items)} - used for pop-group eligibility check
    test_items_by_user: dict = test_df.groupby(tu_col)[ti_col].agg(set).to_dict()

    # User activity groups: eligible = group members and users with any test GT
    for group_name, pred in _LOCAL_USER_BINS:
        group_users = frozenset(u for u, c in user_train_counts.items() if pred(c))
        result[f"user_{group_name}"] = len(group_users & test_users_set)

    # Item popularity groups: eligible = users with >=1 test GT item in the group
    for group_name, pred in _LOCAL_POP_BINS:
        group_items = frozenset(i for i, c in item_train_counts.items() if pred(c))
        result[f"pop_{group_name}"] = sum(
            1 for items in test_items_by_user.values()
            if not group_items.isdisjoint(items)
        )

    _GROUP_ELIGIBILITY_CACHE[cache_key] = result
    return result


def apply_group_eligibility(
    record: dict, exp_name: str, processed_root: Path
) -> dict:
    """Replace grouped-metric values with NaN when the group has no eligible cases.

    Semantics:
      eligible_count > 0, raw = 0.0  -> keep 0.0   (true zero: group exists, 0 hits)
      eligible_count = 0, raw = any  -> NaN         (group not evaluable)
      raw = NaN                       -> unchanged   (already absent)
      processed data unavailable      -> unchanged   (conservative)

    Modifies *record* in place and returns it.
    """
    eligibility = compute_group_eligibility(exp_name, processed_root)
    if not eligibility:
        return record  # processed data unavailable - leave as-is

    for metric, group_key in _METRIC_GROUP_KEY.items():
        raw = record.get(metric)
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            continue  # absent or already NaN - no action needed
        if eligibility.get(group_key, -1) == 0:
            record[metric] = float("nan")

    return record


# -- Collectors ----------------------------------------------------------------

def _perf_dir_of(exp_dir: Path) -> Path:
    """{exp}/performance/ when present, else {exp}/ itself."""
    perf_dir = exp_dir / "performance"
    return perf_dir if perf_dir.is_dir() else exp_dir


def collect_elliot(elliot_root: Path, processed_root: Path) -> list[dict]:
    """Collect rows from results/elliot/{exp}/performance/{Model}_cutoff_{N}.tsv."""
    if not elliot_root.exists():
        print(f"[WARN] Elliot results root not found: {elliot_root}")
        return []

    rows = []
    for exp_dir in sorted(elliot_root.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name.startswith("_"):
            continue
        perf_dir = _perf_dir_of(exp_dir)
        if not any(perf_dir.glob("*_cutoff_*.tsv")):
            continue

        try:
            exp_meta = parse_experiment_name(exp_dir.name)
        except ValueError:
            continue

        metadata = load_metadata(exp_dir.name, processed_root)

        for tsv in sorted(perf_dir.glob("*_cutoff_*.tsv")):
            m = re.match(r"^(.+)_cutoff_(\d+)\.tsv$", tsv.name)
            if not m:
                continue
            fname_model = m.group(1)
            cutoff = int(m.group(2))

            if cutoff <= 0:
                continue

            df = pd.read_csv(tsv, sep="\t")

            if df.empty or "model" not in df.columns:
                continue

            for _, row in df.iterrows():
                full_model = str(row.get("model", ""))
                content_model = normalize_model(full_model)
                normalize_model(fname_model)

                if content_model is None:
                    content_model = fname_model


                record = {
                    "framework":   "elliot",
                    "experiment":  exp_dir.name,
                    "source_file": str(tsv),
                    "model":       content_model,
                    "full_model":  full_model,
                    "cutoff":      cutoff,
                    **exp_meta,
                    **{k: metadata.get(k) for k in ["k_user", "k_item"]},
                    **{k: metadata.get(k, float("nan")) for k in SPARSITY_OUT if k not in ["k_user", "k_item"]},
                }
                for metric in MAIN_METRICS + POP_METRICS + USER_METRICS:
                    v = row.get(metric, float("nan"))
                    record[metric] = float(v) if pd.notna(v) else float("nan")
                for canonical, elliot_col in _ELLIOT_BEYOND_COL.items():
                    v = row.get(elliot_col, float("nan"))
                    record[canonical] = float(v) if pd.notna(v) else float("nan")
                apply_group_eligibility(record, exp_dir.name, processed_root)
                rows.append(record)

    return rows


def _safe_cutoff(raw_val, source: str) -> int | None:
    """
    Safely convert a cutoff cell to int. (Fix #8)
    Rejects NaN, non-integer floats (e.g. 20.5), and non-positive values.
    Returns None on failure (caller should skip the row).
    """
    numeric = pd.to_numeric(raw_val, errors="coerce")
    if pd.isna(numeric):
        return None
    if not float(numeric).is_integer():
        return None
    cutoff = int(numeric)
    if cutoff <= 0:
        return None
    return cutoff


def _load_beyond_index(perf_dir: Path) -> dict[tuple, dict]:
    """Load all *_beyond.tsv files in perf_dir; return {(model_norm, cutoff): {metric: value}}."""
    idx: dict[tuple, dict] = {}
    for bf in sorted(perf_dir.glob("*_beyond.tsv")):
        try:
            bdf = pd.read_csv(bf, sep="\t")
        except Exception:
            continue
        if bdf.empty or "model" not in bdf.columns or "cutoff" not in bdf.columns:
            continue
        for _, br in bdf.iterrows():
            mn  = normalize_model(str(br.get("model", ""))) or str(br.get("model", ""))
            cut = _safe_cutoff(br["cutoff"], str(bf), [])
            if cut is None:
                continue
            key = (mn, cut)
            idx[key] = {m: float(br[m]) for m in BEYOND_ACCURACY_METRICS if m in bdf.columns and pd.notna(br.get(m))}
    return idx


def _collect_recbole_from_evaluation(
    tsv: Path, exp_dir_name: str, exp_meta: dict, metadata: dict,
    processed_root: Path,
) -> list[dict]:
    """Parse *_evaluation.tsv (wide format, one row per model, cols like recall@20).
    Returns one record per (model, cutoff) with all canonical metrics."""
    df = pd.read_csv(tsv, sep="\t")
    if df.empty or "model" not in df.columns:
        return []

    # Discover {cutoff: {canonical_metric: raw_col}} from column names like "recall@20"
    cutoff_metric_map: dict[int, dict[str, str]] = {}
    for col in df.columns:
        m = re.match(r'^(.+)@(\d+)$', col)
        if not m:
            continue
        canonical = _RECBOLE_EVAL_COL.get(m.group(1).lower())
        if canonical is None:
            continue
        cutoff = int(m.group(2))
        cutoff_metric_map.setdefault(cutoff, {})[canonical] = col

    rows = []
    for _, row in df.iterrows():
        model_raw  = str(row.get("model", ""))
        model_norm = normalize_model(model_raw) or model_raw
        for cutoff, metric_col_map in sorted(cutoff_metric_map.items()):
            record = {
                "framework":   "recbole",
                "experiment":  exp_dir_name,
                "source_file": str(tsv),
                "model":       model_norm,
                "full_model":  model_raw,
                "cutoff":      cutoff,
                **exp_meta,
                **{k: metadata.get(k) for k in ["k_user", "k_item"]},
                **{k: metadata.get(k, float("nan")) for k in SPARSITY_OUT if k not in ["k_user", "k_item"]},
            }
            for canonical, raw_col in metric_col_map.items():
                v = row.get(raw_col, float("nan"))
                record[canonical] = float(v) if pd.notna(v) else float("nan")
            apply_group_eligibility(record, exp_dir_name, processed_root)
            rows.append(record)
    return rows


def collect_recbole(recbole_root: Path, processed_root: Path) -> list[dict]:
    """Collect rows from results/recbole/{exp}/performance/.
    Priority: *_evaluation.tsv (all metrics in one file).
    Fallback: *_recbole.tsv + *_beyond.tsv (legacy format)."""
    if not recbole_root.exists():
        print(f"[WARN] RecBole results root not found: {recbole_root}")
        return []

    rows = []
    for exp_dir in sorted(recbole_root.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name.startswith("_"):
            continue
        perf_dir = _perf_dir_of(exp_dir)
        if not any(perf_dir.glob("*_evaluation.tsv")) and not any(perf_dir.glob("*_recbole.tsv")):
            continue

        try:
            exp_meta = parse_experiment_name(exp_dir.name)
        except ValueError:
            continue

        metadata = load_metadata(exp_dir.name, processed_root)

        # Index files by model prefix
        eval_files = {
            m.group(1): f
            for f in sorted(perf_dir.glob("*_evaluation.tsv"))
            if (m := re.match(r"^(.+)_evaluation\.tsv$", f.name))
        }
        recbole_files = {
            m.group(1): f
            for f in sorted(perf_dir.glob("*_recbole.tsv"))
            if (m := re.match(r"^(.+)_recbole\.tsv$", f.name))
        }

        # Priority: use *_evaluation.tsv when available
        for fname_model, tsv in eval_files.items():
            rows.extend(_collect_recbole_from_evaluation(
                tsv, exp_dir.name, exp_meta, metadata, processed_root))

        # Fallback: models with only legacy *_recbole.tsv
        beyond_idx = _load_beyond_index(perf_dir) if recbole_files else {}
        for fname_model, tsv in recbole_files.items():
            if fname_model in eval_files:
                continue
            df = pd.read_csv(tsv, sep="\t")
            if df.empty or "model" not in df.columns or "cutoff" not in df.columns:
                continue
            for _, row in df.iterrows():
                cutoff = _safe_cutoff(row["cutoff"], str(tsv))
                if cutoff is None:
                    continue
                content_model = str(row.get("model", "")).strip()
                content_norm  = normalize_model(content_model) or content_model
                normalize_model(fname_model) or fname_model
                record = {
                    "framework":   "recbole",
                    "experiment":  exp_dir.name,
                    "source_file": str(tsv),
                    "model":       content_norm,
                    "full_model":  content_model,
                    "cutoff":      cutoff,
                    **exp_meta,
                    **{k: metadata.get(k) for k in ["k_user", "k_item"]},
                    **{k: metadata.get(k, float("nan")) for k in SPARSITY_OUT if k not in ["k_user", "k_item"]},
                }
                for metric in MAIN_METRICS:
                    v = row.get(metric, float("nan"))
                    record[metric] = float(v) if pd.notna(v) else float("nan")
                bdata = beyond_idx.get((content_norm, cutoff), {})
                for metric in BEYOND_ACCURACY_METRICS:
                    record[metric] = bdata.get(metric, float("nan"))
                apply_group_eligibility(record, exp_dir.name, processed_root)
                rows.append(record)

    return rows


# -- series_label --------------------------------------------------------------

def assign_series_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    series_label = model  if model appears in only one framework.
    series_label = '{model} [{Framework}]'  if model in multiple frameworks.
    """
    df = df.copy()
    multi = (
        df.groupby("model")["framework"]
        .nunique()
        .pipe(lambda s: set(s[s > 1].index))
    )
    df["series_label"] = df.apply(
        lambda r: f"{r['model']} [{r['framework'].title()}]"
        if r["model"] in multi
        else r["model"],
        axis=1,
    )
    return df


# -- Duplicate check -----------------------------------------------------------

DEDUP_KEY = ["framework", "experiment", "model", "cutoff"]

# -- Validation ----------------------------------------------------------------

# -- Metadata fallback from reports CSV ---------------------------------------

def try_sparsity_from_reports(df: pd.DataFrame, reports_root: Path) -> pd.DataFrame:
    """Fill missing sparsity cols from data/reports/*_summary.csv (fallback).
    Checks ALL sparsity columns for NaN, not just uss.
    """
    if not reports_root.exists():
        return df

    # Fix #2: check all sparsity columns, not just uss
    fallback_cols = [col for col in SPARSITY_OUT if col in df.columns]
    if not fallback_cols:
        return df
    needs_fallback = df[fallback_cols].isna().any(axis=1)
    if not needs_fallback.any():
        return df

    dfs_rep = []
    for csv_path in sorted(reports_root.glob("*_summary.csv")):
        m = re.match(r"^(\w+)_(random|head|tail|base)_summary\.csv$", csv_path.name)
        if not m:
            continue
        rep = pd.read_csv(csv_path)
        rep["dataset"]  = m.group(1)
        rep["strategy"] = m.group(2)
        rep["keep_frac"] = rep["keep_frac"].astype(float)
        dfs_rep.append(rep)

    if not dfs_rep:
        return df

    report_df = pd.concat(dfs_rep, ignore_index=True)

    # For base experiments: synthesize from keep_frac~1.0 (Fix #3: use isclose)
    base_rows = []
    for ds, grp in report_df.groupby("dataset"):
        mask_10 = np.isclose(grp["keep_frac"].astype(float), 1.0, rtol=0, atol=1e-9)
        r = grp[mask_10].head(1).copy()
        if not r.empty:
            r["strategy"] = "base"
            base_rows.append(r)
    if base_rows:
        report_df = pd.concat([report_df] + base_rows, ignore_index=True)

    sparsity_in_report = [c for c in SPARSITY_OUT if c in report_df.columns]
    if not sparsity_in_report:
        return df

    for col in sparsity_in_report:
        if col not in df.columns:
            df[col] = float("nan")

    # Fix #2+#3: create _kf BEFORE drop_duplicates, merge on rounded key
    rep_sub = report_df[["dataset", "strategy", "keep_frac"] + sparsity_in_report].copy()
    rep_sub["_kf"] = rep_sub["keep_frac"].round(8)
    rep_sub = rep_sub.drop_duplicates(subset=["dataset", "strategy", "_kf"])
    df["_kf"] = df["keep_frac"].round(8)

    df_merged = df.merge(
        rep_sub[["dataset", "strategy", "_kf"] + sparsity_in_report],
        on=["dataset", "strategy", "_kf"],
        how="left",
        suffixes=("", "_rep"),
    )
    df_merged.drop(columns=["_kf"], inplace=True)

    for col in sparsity_in_report:
        rep_col = col + "_rep"
        if rep_col in df_merged.columns:
            mask = df_merged[col].isna() & df_merged[rep_col].notna()
            if mask.any():
                df_merged.loc[mask, col] = df_merged.loc[mask, rep_col]
            df_merged.drop(columns=[rep_col], inplace=True)

    return df_merged


# -- Build DataFrames ----------------------------------------------------------

_BASE_COLS = [
    "experiment", "dataset", "strategy", "keep_frac",
    "k_user", "k_item", "framework", "model", "series_label", "full_model",
    "cutoff", "source_file",
]


def build_long(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in _BASE_COLS + SPARSITY_OUT + RESULT_METRICS:
        if col not in df.columns:
            df[col] = float("nan") if col in RESULT_METRICS + SPARSITY_OUT else None
    col_order = _BASE_COLS + [c for c in SPARSITY_OUT if c in df.columns] + RESULT_METRICS
    df = df[[c for c in col_order if c in df.columns]]
    df["_so"] = df["strategy"].map(_STRATEGY_ORDER).fillna(99)
    df = (
        df.sort_values(["dataset", "_so", "keep_frac", "framework", "model", "cutoff"])
          .drop(columns=["_so"])
          .reset_index(drop=True)
    )
    return df


def add_merged_pop_metrics(df: pd.DataFrame, processed_root: Path) -> pd.DataFrame:
    """Fill MERGED_POP_METRICS as the eligible-user-weighted mean of the fine pop groups.

    NaN when processed data is unavailable, when the merged group has no eligible
    users, or when any eligible fine group is missing its value."""
    df = df.copy()
    for idx, row in df.iterrows():
        eligibility = compute_group_eligibility(row["experiment"], processed_root)
        if not eligibility:
            continue
        for merged, fine_groups in MERGED_POP_GROUPS.items():
            weights = {g: eligibility.get(f"pop_{g}", 0) for g in fine_groups}
            total = sum(weights.values())
            for metric in ("Recall", "nDCG"):
                values = {g: row[f"{metric}_{g}"] for g in fine_groups if weights[g] > 0}
                if total == 0 or any(pd.isna(v) for v in values.values()):
                    continue
                df.at[idx, f"{metric}_{merged}"] = sum(weights[g] * v for g, v in values.items()) / total
    return df


def add_group_support(df: pd.DataFrame, processed_root: Path) -> pd.DataFrame:
    """Add n_test_{group} (eligible test users) and low_support_{group} flags.

    A random-strategy value is flagged when the group's eligible test users make
    up < GROUP_MIN_SHARE of all test users (n_test_users) of that variant.
    Other strategies are never flagged. aggregate_runs.py re-derives the flags
    from the share averaged over runs A-E."""
    df = df.copy()
    groups = ([(s, "user", GROUP_MIN_SHARE) for s in USER_GROUP_SUFFIXES]
              + [(s, "pop", GROUP_MIN_SHARE) for s in POP_GROUP_SUFFIXES])
    elig = {exp: compute_group_eligibility(exp, processed_root) for exp in df["experiment"].unique()}
    for suffix, kind, _ in groups:
        df[f"n_test_{suffix}"] = df["experiment"].map(
            lambda e: elig[e].get(f"{kind}_{suffix}", np.nan) if elig[e] else np.nan)

    df["n_test_users"] = df["experiment"].map(
        lambda e: elig[e].get("n_test_users", np.nan) if elig[e] else np.nan)
    for suffix, _, min_share in groups:
        share = df[f"n_test_{suffix}"] / df["n_test_users"]
        df[f"low_support_{suffix}"] = (df["strategy"] == "random") & (share < min_share)
    return df


def build_wide(long_df: pd.DataFrame, metric_cols: list[str], sheet_name: str) -> pd.DataFrame:
    """Pivot metric_cols over cutoff. Joins k_user/k_item/sparsity after pivot."""
    pivot_index    = ["experiment", "dataset", "strategy", "keep_frac",
                      "framework", "model", "series_label"]
    meta_join_cols = ["k_user", "k_item"] + [c for c in SPARSITY_OUT if c in long_df.columns]

    meta_per_exp = (
        long_df[["experiment"] + meta_join_cols]
        .drop_duplicates(subset=["experiment"])
        .set_index("experiment")
    )

    wide = long_df.pivot_table(
        index=pivot_index,
        columns="cutoff",
        values=metric_cols,
        aggfunc="first",
    )
    wide.columns = [f"{m}@{c}" for m, c in wide.columns]
    wide = wide.reset_index()
    wide = wide.join(meta_per_exp, on="experiment", how="left")

    cutoffs     = sorted(long_df["cutoff"].dropna().unique().astype(int))
    metric_flat = [f"{m}@{c}" for c in cutoffs for m in metric_cols]
    final_cols  = pivot_index + ["k_user", "k_item"] + \
                  [c for c in SPARSITY_OUT if c in wide.columns] + \
                  [c for c in metric_flat if c in wide.columns]
    wide = wide[[c for c in final_cols if c in wide.columns]]

    wide["_so"] = wide["strategy"].map(_STRATEGY_ORDER).fillna(99)
    wide = (
        wide.sort_values(["dataset", "_so", "keep_frac", "framework", "model"])
            .drop(columns=["_so"])
            .reset_index(drop=True)
    )
    return wide


# -- Excel writer --------------------------------------------------------------

def _autofit(ws, max_width=40):
    for col_cells in ws.columns:
        max_len = max(
            (len(str(c.value)) if c.value is not None else 0) for c in col_cells
        )
        ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 2, max_width)
    ws.freeze_panes = "A2"


def write_excel(sheets: dict[str, pd.DataFrame], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df = df.rename(columns=SPARSITY_DISPLAY_RENAME)
            df.to_excel(writer, sheet_name=name, index=False)
            _autofit(writer.sheets[name])
    print(f"\nWritten: {output_path}")
    for name, df in sheets.items():
        print(f"  {name:<28s}: {df.shape[0]:>5} rows x {df.shape[1]} cols")


# -- CLI -----------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Build unified performance summary Excel")
    p.add_argument("--elliot-results-root",  required=True)
    p.add_argument("--recbole-results-root", required=True)
    p.add_argument("--processed-root",       required=True)
    p.add_argument("--reports-root",         required=True)
    p.add_argument("--output",               required=True)
    return p.parse_args()


def main():
    args           = parse_args()
    processed_root = Path(args.processed_root)

    elliot_rows  = collect_elliot(Path(args.elliot_results_root), processed_root)
    recbole_rows = collect_recbole(Path(args.recbole_results_root), processed_root)

    # VSM etc.: use the RecBole evaluation only, never the Elliot-native rows.
    elliot_rows = [r for r in elliot_rows if r["model"] not in RECBOLE_EVALUATED_ELLIOT_MODELS]
    print(f"  {len(elliot_rows)} rows from Elliot, {len(recbole_rows)} rows from RecBole")

    long_df = build_long(elliot_rows + recbole_rows)
    long_df = add_merged_pop_metrics(long_df, processed_root)
    long_df = add_group_support(long_df, processed_root)
    long_df = assign_series_labels(long_df)
    long_df = try_sparsity_from_reports(long_df, Path(args.reports_root))

    sheets = {
        "long_all_results":       long_df,
        "overall_wide":           build_wide(long_df, MAIN_METRICS,            "overall_wide"),
        "cold_u1_wide":           build_wide(long_df, COLD_U1_METRICS,         "cold_u1_wide"),
        "beyond_accuracy_wide":   build_wide(long_df, BEYOND_ACCURACY_METRICS, "beyond_accuracy_wide"),
        "popularity_groups_wide": build_wide(long_df, POP_METRICS,             "popularity_groups_wide"),
        "user_groups_wide":       build_wide(long_df, USER_METRICS,            "user_groups_wide"),
    }
    write_excel(sheets, Path(args.output))


if __name__ == "__main__":
    main()
