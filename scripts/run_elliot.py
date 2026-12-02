"""
Run Elliot experiments from the repo root.

Usage:
    python scripts/run_elliot.py
    python scripts/run_elliot.py --filter hm_random_keep0.05
    python scripts/run_elliot.py --config hm_random_keep0.05_itemknn hm_random_keep0.05_vsm
    python scripts/run_elliot.py --filter hm_random_keep0.05 --dry-run

Validation-item masking (TRAIN mode, models in VALID_MASKED_MODELS, i.e. VSM):
    Elliot only masks TRAIN items when ranking, so a user's VALIDATION item can
    occupy a Top-K slot. For these models the run is done on a temporary copy
    of the YAML with top_k = K + 1 (K read from the original YAML, which is
    never modified). Afterwards the raw Top-(K+1) recommendation TSV is
    post-processed: only TEST users are kept, each user's validation item(s)
    are removed, and the first K items (score-descending) are written to
    <raw>_validmasked.tsv. The selected artifact is repointed to that file so
    external/recbole/run_evaluation.py evaluates it. The temp YAML is deleted
    after the run.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ELLIOT_DIR = PROJECT_ROOT / "external" / "elliot"
CONFIG_DIR = ELLIOT_DIR / "config_files"

# Models whose recommendations are re-generated as Top-(K+1), validation-masked
# back to Top-K, and evaluated by RecBole (not by Elliot's own evaluator).
VALID_MASKED_MODELS = {"VSM"}

# Temporary YAMLs are written next to the originals (so every relative path in
# them resolves identically) under this prefix, and skipped by collect_configs().
_TMP_PREFIX = "_tmp_"
_MASKED_SUFFIX = "_validmasked"


def get_python() -> str:
    """Use venv_elliot if it exists, otherwise fall back to current Python."""
    for candidate in [
        ELLIOT_DIR / "venv_elliot" / "Scripts" / "python.exe",  # Windows
        ELLIOT_DIR / "venv_elliot" / "bin" / "python",          # Linux/Mac
    ]:
        if candidate.exists():
            return str(candidate)
    return sys.executable


EVAL_CONFIG_DIR = CONFIG_DIR / "evaluation"


def collect_configs(filter_text: str, specific: list[str], eval_mode: bool = False) -> list[str]:
    """Return list of config stems to run, in sorted order."""
    if specific:
        return sorted(specific)

    search_dir = EVAL_CONFIG_DIR if eval_mode else CONFIG_DIR
    if not search_dir.exists():
        return []

    stems = sorted(p.stem for p in search_dir.glob("*.yml") if not p.stem.startswith(_TMP_PREFIX))
    if filter_text:
        stems = [s for s in stems if filter_text in s]
    return stems


# ── Performance file normalizer ───────────────────────────────────────────────

def _normalize_model_name(raw: str) -> str:
    """Extract short model name from Elliot's full model string.

    'ItemKNN_nn=40_sim=cosine_...' -> 'ItemKNN'
    'VSM_sim=cosine_up=tfidf_...' -> 'VSM'
    'MostPop'                      -> 'MostPop'
    """
    base = raw.split("_")[0] if "_" in raw else raw
    return re.sub(r"[^a-zA-Z0-9]", "", base)


def _get_perf_dir(stem: str) -> Path | None:
    """Extract performance directory for a config stem by reading its YAML."""
    config_path = CONFIG_DIR / f"{stem}.yml"
    if not config_path.exists():
        return None
    content = config_path.read_text(encoding="utf-8")
    m = re.search(r"path_output_rec_performance:\s*(.+)", content)
    if not m:
        return None
    # path is relative to ELLIOT_DIR (e.g. ../../results/elliot/{dataset}/performance/)
    return (ELLIOT_DIR / m.group(1).strip()).resolve()


def _normalize_performance_files(perf_dir: Path) -> None:
    """Rename Elliot timestamp-named TSV/JSON output to <Model>_cutoff_<N>.[tsv|json].

    rec_cutoff_10_relthreshold_0_2026_06_20_01_24_11.tsv
        -> ItemKNN_cutoff_10.tsv  (or VSM_cutoff_10.tsv, etc.)

    bestmodelparams_cutoff_10_relthreshold_0_2026_06_20.json
        -> bestmodelparams_ItemKNN_cutoff_10.json
    """
    if not perf_dir.exists():
        return

    try:
        import pandas as pd
    except ImportError:
        print("  [WARN] pandas not available — skipping performance rename")
        return

    renamed = 0

    # ── TSV files: rec_cutoff_<N>_relthreshold_... ────────────────────────────
    # Sort by mtime ascending so the newest file for each model-cutoff wins.
    tsv_files = sorted(
        perf_dir.glob("rec_cutoff_*.tsv"),
        key=lambda p: p.stat().st_mtime,
    )
    for tsv in tsv_files:
        m = re.search(r"rec_cutoff_(\d+)_", tsv.name)
        if not m:
            continue
        cutoff = m.group(1)

        try:
            df = pd.read_csv(tsv, sep="\t")
        except Exception as e:
            print(f"  [WARN] Could not read {tsv.name}: {e}")
            continue

        if "model" not in df.columns or df.empty:
            continue

        for _, row in df.iterrows():
            model_name = _normalize_model_name(str(row["model"]))
            out_path = perf_dir / f"{model_name}_cutoff_{cutoff}.tsv"
            pd.DataFrame([row]).to_csv(out_path, sep="\t", index=False)

        tsv.unlink()
        renamed += 1

    # ── JSON files: bestmodelparams_cutoff_<N>_relthreshold_... ──────────────
    json_files = sorted(
        perf_dir.glob("bestmodelparams_cutoff_*.json"),
        key=lambda p: p.stat().st_mtime,
    )
    for jf in json_files:
        m = re.search(r"cutoff_(\d+)_", jf.name)
        if not m:
            continue
        cutoff = m.group(1)

        try:
            with open(jf, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"  [WARN] Could not read {jf.name}: {e}")
            continue

        model_name = None
        for entry in data:
            if isinstance(entry, dict) and "recommender" in entry:
                model_name = _normalize_model_name(entry["recommender"])
                break

        if model_name is None:
            continue

        out_path = perf_dir / f"bestmodelparams_{model_name}_cutoff_{cutoff}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

        jf.unlink()
        renamed += 1

    if renamed:
        print(f"  [PERF] Normalized {renamed} performance file(s) in {perf_dir.parent.name}/performance/")


# ── Validation-item masking (Top-(K+1) → Top-K) ───────────────────────────────

def _load_yaml(path: Path) -> dict:
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _masked_models_in(cfg: dict) -> list[str]:
    """Models of this config that need validation masking (by models: key)."""
    models = ((cfg.get("experiment") or {}).get("models") or {})
    return [m for m in models if str(m) in VALID_MASKED_MODELS]


def _read_top_k(cfg: dict, config_path: Path) -> int:
    k = (cfg.get("experiment") or {}).get("top_k")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise RuntimeError(f"{config_path}: experiment.top_k must be a positive integer, got {k!r}")
    return k


def _write_temp_config(stem: str, cfg: dict, top_k: int) -> Path:
    """Write a copy of cfg with experiment.top_k=top_k next to the original YAML."""
    import copy
    import yaml
    tmp_cfg = copy.deepcopy(cfg)
    tmp_cfg["experiment"]["top_k"] = top_k
    tmp_path = CONFIG_DIR / f"{_TMP_PREFIX}{stem}_topk{top_k}.yml"
    with open(tmp_path, "w", encoding="utf-8") as f:
        yaml.dump(tmp_cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    return tmp_path


def _resolve_data_path(raw: str) -> Path:
    """data_config paths are resolved by Elliot relative to config_files/."""
    p = Path(raw)
    return p if p.is_absolute() else (CONFIG_DIR / p).resolve()


def _read_split(path: Path):
    """Elliot split TSV (no header: user, item, rating[, ...]) → DataFrame[user, item] as str."""
    import pandas as pd
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    df = pd.read_csv(path, sep="\t", header=None, dtype=str, usecols=[0, 1],
                     keep_default_na=False, na_values=[""])
    df.columns = ["user", "item"]
    if df.isna().any().any():
        raise RuntimeError(f"{path}: null user/item value(s) -- refusing to proceed.")
    return df


def _mask_validation_items(cfg: dict, model: str, top_k: int) -> None:
    """Post-process the raw Top-(K+1) Elliot recommendations of one model.

    Keeps TEST users only, removes each user's VALIDATION item(s), keeps the
    first top_k items in score-descending order, validates the result, writes
    <raw>_validmasked.tsv and repoints the selected artifact to it.
    """
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from selected_artifact import read_artifact, write_artifact, print_artifact

    exp = cfg["experiment"]
    dataset = exp.get("dataset")
    if not dataset:
        raise RuntimeError("experiment.dataset missing from config")
    dc = exp.get("data_config") or {}
    for key in ("train_path", "validation_path", "test_path"):
        if not dc.get(key):
            raise RuntimeError(f"data_config.{key} missing from config (needed for validation masking)")

    # Artifact just written by Elliot (external/elliot/elliot/run.py) -> raw Top-(K+1) TSV.
    meta = read_artifact(dataset, model)
    if meta.get("framework") != "elliot" or meta.get("artifact_type") != "recommendations":
        raise RuntimeError(f"Unexpected artifact for {dataset}/{model}: {meta}")
    if meta.get("valid_masked"):
        raise RuntimeError(
            f"Artifact for {dataset}/{model} already points to a masked file "
            f"({meta['selected_artifact']}) -- Elliot did not write a fresh raw "
            f"recommendation file in this run (save_recs disabled or run failed?)."
        )
    raw_path = Path(meta["_resolved_path"])

    train_df = _read_split(_resolve_data_path(dc["train_path"]))
    valid_df = _read_split(_resolve_data_path(dc["validation_path"]))
    test_df = _read_split(_resolve_data_path(dc["test_path"]))
    train_by_user = train_df.groupby("user")["item"].apply(set).to_dict()
    valid_by_user = valid_df.groupby("user")["item"].apply(set).to_dict()
    test_users = set(test_df["user"])
    catalog = set(train_df["item"])

    # Raw scores are kept as the original strings so the output is byte-identical per row.
    rec = pd.read_csv(raw_path, sep="\t", header=None, dtype=str, names=["user", "item", "score"],
                      keep_default_na=False, na_values=[""])
    if rec.isna().any().any():
        raise RuntimeError(f"{raw_path}: null value(s) in recommendation file.")
    rec["_score"] = pd.to_numeric(rec["score"], errors="coerce")
    if not np.isfinite(rec["_score"].to_numpy()).all():
        raise RuntimeError(f"{raw_path}: non-numeric or non-finite score(s).")

    expected_raw = top_k + 1
    raw_sizes = rec.groupby("user").size()
    too_long = raw_sizes[raw_sizes > expected_raw]
    if not too_long.empty:
        raise RuntimeError(
            f"{raw_path}: {len(too_long)} user(s) have more than top_k+1={expected_raw} rows "
            f"-- was Elliot run with the temporary top_k config? Sample: {too_long.head(5).to_dict()}"
        )
    missing_test = test_users - set(raw_sizes.index)
    if missing_test:
        raise RuntimeError(
            f"{raw_path}: {len(missing_test)} TEST user(s) missing from Elliot recommendations. "
            f"Sample: {sorted(missing_test)[:10]}"
        )

    rec = rec[rec["user"].isin(test_users)]
    out_rows: list[pd.DataFrame] = []
    short_users: list[tuple[str, int]] = []
    n_users_with_valid_hit = 0
    for u, g in rec.groupby("user", sort=True):
        # Elliot writes each user's list score-descending; a stable sort keeps its
        # tie order while guaranteeing descending scores.
        g = g.sort_values("_score", ascending=False, kind="stable")
        valid_set = valid_by_user.get(u, set())
        hit = g["item"].isin(valid_set)
        if hit.any():
            n_users_with_valid_hit += 1
        kept = g[~hit].head(top_k)
        if len(kept) < top_k:
            short_users.append((u, len(kept)))
        out_rows.append(kept)

    if short_users:
        raise RuntimeError(
            f"{len(short_users)} TEST user(s) have fewer than top_k={top_k} recommendations "
            f"after removing validation items from the Top-{expected_raw} list (more than one "
            f"validation item in the list, or a too-small candidate pool). "
            f"Sample (user, n_kept): {short_users[:10]}"
        )

    out = pd.concat(out_rows, ignore_index=True)

    # ── Validate output ───────────────────────────────────────────────────────
    if set(out["user"]) != test_users:
        raise RuntimeError("BUG: masked output user set differs from TEST user set.")
    if out.duplicated(["user", "item"]).any():
        raise RuntimeError("Masked output contains duplicate (user, item) rows.")
    bad_items = set(out["item"]) - catalog
    if bad_items:
        raise RuntimeError(
            f"{len(bad_items)} recommended item(s) outside the TRAIN item catalog "
            f"(ID format mismatch?). Sample: {sorted(bad_items)[:10]}"
        )
    for u, g in out.groupby("user"):
        items = set(g["item"])
        if len(g) != top_k:
            raise RuntimeError(f"BUG: user {u} has {len(g)} rows, expected {top_k}.")
        if items & train_by_user.get(u, set()):
            raise RuntimeError(f"TRAIN item(s) leaked for user {u}: {sorted(items & train_by_user[u])[:5]}")
        if items & valid_by_user.get(u, set()):
            raise RuntimeError(f"VALID item(s) leaked for user {u}: {sorted(items & valid_by_user[u])[:5]}")
        s = g["_score"].tolist()
        if s != sorted(s, reverse=True):
            raise RuntimeError(f"Scores for user {u} are not descending.")

    masked_path = raw_path.with_name(f"{raw_path.stem}{_MASKED_SUFFIX}{raw_path.suffix}")
    out[["user", "item", "score"]].to_csv(masked_path, sep="\t", index=False, header=False)
    print(
        f"  [MASK] {dataset}/{model}: {len(test_users):,} test users x top_k={top_k} "
        f"({len(out):,} rows); validation item removed from Top-{expected_raw} for "
        f"{n_users_with_valid_hit:,} user(s)\n"
        f"         raw    : {raw_path}\n"
        f"         masked : {masked_path}"
    )

    extra = {k: v for k, v in meta.items()
             if k not in {"framework", "dataset", "model", "selected_artifact", "artifact_type"}
             and not k.startswith("_")}
    extra.update({
        "valid_masked": True,
        "topk": top_k,
        "generated_topk": expected_raw,
        "source_artifact": str(raw_path),
    })
    _, new_meta = write_artifact(
        framework="elliot", dataset=dataset, model=model,
        selected_artifact=str(masked_path), artifact_type="recommendations", **extra,
    )
    print_artifact(new_meta)


# ── Experiment runner ─────────────────────────────────────────────────────────

def run_one(stem: str, dry_run: bool, eval_mode: bool = False) -> bool:
    """Run a single experiment. Returns True on success."""
    masked_models: list[str] = []
    top_k = None
    cfg = None
    run_stem = stem
    if eval_mode:
        config_path = EVAL_CONFIG_DIR / f"{stem}.yml"
        # run_eval.py handles selected_artifact resolution + output normalization
        cmd = [get_python(), str(PROJECT_ROOT / "external" / "elliot" / "run_eval.py"),
               "-c", str(config_path)]
        label = "EVAL"
        cwd = PROJECT_ROOT
    else:
        config_path = CONFIG_DIR / f"{stem}.yml"
        if config_path.exists():
            cfg = _load_yaml(config_path)
            masked_models = _masked_models_in(cfg)
        if masked_models:
            top_k = _read_top_k(cfg, config_path)
            run_stem = f"{_TMP_PREFIX}{stem}_topk{top_k + 1}"
        cmd = [get_python(), "start_experiments.py", "--config", run_stem, "--config-dir", "config_files"]
        label = "TRAIN"
        cwd = ELLIOT_DIR

    print(f"\n{'[DRY-RUN] ' if dry_run else ''}[{label}] {stem}")
    if masked_models:
        print(f"  mask   : {', '.join(masked_models)} -> run with top_k={top_k + 1} "
              f"(temp config), mask validation items, keep Top-{top_k} for test users")
    print(f"  cmd    : {' '.join(str(c) for c in cmd)}")
    print(f"  cwd    : {cwd}")

    if dry_run:
        return True

    tmp_path = _write_temp_config(stem, cfg, top_k + 1) if masked_models else None
    try:
        result = subprocess.run(cmd, cwd=cwd)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
    if result.returncode != 0:
        print(f"[FAILED] {stem} (exit code {result.returncode})")
        return False

    if not eval_mode:
        perf_dir = _get_perf_dir(stem)
        if perf_dir:
            _normalize_performance_files(perf_dir)

        for model in masked_models:
            try:
                _mask_validation_items(cfg, model, top_k)
            except Exception as e:
                print(f"  [ERROR] validation masking failed for {model}: {e}")
                print(f"[FAILED] {stem}")
                return False

    print(f"[OK]    {stem}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Elliot experiments from repo root")
    parser.add_argument(
        "--config", nargs="+", metavar="STEM", default=[],
        help="Config stem names to run (no .yml extension)",
    )
    parser.add_argument(
        "--filter", default="", metavar="TEXT",
        help="Run all configs whose name contains TEXT",
    )
    parser.add_argument(
        "--eval", action="store_true",
        help="Run post-hoc evaluation configs from config_files/evaluation/ (VSM/FunkSVD via ProxyRecommender)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without running",
    )
    args = parser.parse_args()

    stems = collect_configs(filter_text=args.filter, specific=args.config, eval_mode=args.eval)

    if not stems:
        print("No configs found.")
        if args.eval:
            print("Generate eval configs first: python scripts/generate_elliot_eval_configs.py")
        else:
            print("Generate configs first: python scripts/generate_elliot_configs.py --model ItemKNN")
        sys.exit(1)

    mode_label = "EVAL" if args.eval else "TRAIN"
    print(f"Mode: {mode_label} | Experiments to run ({len(stems)}):")
    for s in stems:
        print(f"  {s}")

    failed = []
    for stem in stems:
        ok = run_one(stem, dry_run=args.dry_run, eval_mode=args.eval)
        if not ok:
            failed.append(stem)

    print(f"\n{'=' * 60}")
    print(f"Total: {len(stems)} | OK: {len(stems) - len(failed)} | Failed: {len(failed)}")
    if failed:
        print("Failed experiments:")
        for s in failed:
            print(f"  {s}")
        sys.exit(1)


if __name__ == "__main__":
    main()
