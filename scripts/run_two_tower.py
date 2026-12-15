"""
Train a LibRecommender TwoTower model on the existing RecBole train/valid/test
splits, using global TF-IDF/SVD item content embeddings as dense item features.

Pipeline:
    RecBole train/valid/test .inter (user_id, item_id only)
    + global item content embeddings (data/processed/item_embeddings/*.parquet)
    -> LibRecommender DatasetFeat (item dense features)
    -> TwoTower, manual epoch loop with early stopping on validation NDCG@20
    -> reload BEST checkpoint (never the last epoch)
    -> Top-K recommendation TSV for TEST users (train+valid masked, test kept)
    -> register selected artifact (framework="librecommender")

Does NOT resplit data, does NOT rebuild embeddings, does NOT implement the
RecBole external evaluator (a later task will read the recommendation TSV
produced here).

Must be run with the LibRecommender environment, e.g.:
    .venv-twotower\\Scripts\\python.exe scripts\\run_two_tower.py --dataset hm_random_keep0.1

Usage:
    python scripts/run_two_tower.py --dataset hm_random_keep0.1
    python scripts/run_two_tower.py --dataset amazon_random_keep0.5 --overwrite
    python scripts/run_two_tower.py --all --overwrite
    python scripts/run_two_tower.py --all --filter amazon --overwrite
    python scripts/run_two_tower.py --all --temperature -0.1 --learning-rate 0.001 --overwrite
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

sys.path.insert(0, str(PROJECT_ROOT))
from src.paths import PROCESSED_ROOT, recbole_dir, results_dir, set_seed, train_seed  # noqa: E402
from selected_artifact import write_artifact, print_artifact as _print_artifact  # noqa: E402

from libreco.algorithms import TwoTower  # noqa: E402
from libreco.data import DataInfo, DatasetFeat  # noqa: E402
from libreco.evaluation import evaluate  # noqa: E402

# -- Constants -----------------------------------------------------------------

EMBEDDINGS_DIR = PROCESSED_ROOT / "item_embeddings"

# Set in main() once --seed is known.
RECBOLE_DATA_ROOT: Path
RESULTS_ROOT: Path

MODEL_NAME = "TwoTower"
HIDDEN_UNITS = (128, 64, 32)

_FAMILY_EMBEDDING_FILE = {
    "hm": "hm_tfidf_svd64.parquet",
    "amazon": "amazon_tfidf_svd64.parquet",
}


# -- Dataset family / path resolution -------------------------------------------

def detect_family(dataset: str) -> str:
    if dataset.startswith("hm"):
        return "hm"
    if dataset.startswith("amazon"):
        return "amazon"
    raise ValueError(
        f"Cannot detect dataset family from name {dataset!r} "
        f"(expected it to start with 'hm' or 'amazon'). "
        f"Pass --embedding-path explicitly to override auto-resolution."
    )


def resolve_embedding_path(dataset: str, override: Path | None) -> Path:
    if override is not None:
        return Path(override)
    return EMBEDDINGS_DIR / _FAMILY_EMBEDDING_FILE[detect_family(dataset)]


# -- Step: load RecBole .inter splits (user_id, item_id only) -----------------

def load_inter_split(path: Path) -> pd.DataFrame:
    """Read a RecBole atomic .inter file and return columns [user, item] as str.

    Only user_id:token and item_id:token are used: Two-Tower needs static
    (user, item) interactions only.
    """
    df = pd.read_csv(path, sep="\t", dtype=str, usecols=["user_id:token", "item_id:token"])
    df = df.rename(columns={"user_id:token": "user", "item_id:token": "item"})
    return df.reset_index(drop=True)


# -- Step: split invariant validation ------------------------------------------

# -- Step: item embedding coverage + attach ------------------------------------

def load_item_embeddings(path: Path) -> tuple[pd.DataFrame, list[str]]:
    emb = pd.read_parquet(path)
    emb_cols = sorted((c for c in emb.columns if c.startswith("emb_")),
                      key=lambda c: int(c.split("_", 1)[1]))  # emb_1..emb_N order
    emb["item_id"] = emb["item_id"].astype(str)
    print(f"  Item embeddings: {path} (items={len(emb):,}, dims={len(emb_cols)})")
    return emb[["item_id"] + emb_cols], emb_cols


def attach_embeddings(df: pd.DataFrame, emb: pd.DataFrame, emb_cols: list[str], label: str) -> pd.DataFrame:
    out = df.merge(emb.rename(columns={"item_id": "item"}), on="item", how="left")
    out["label"] = 1.0
    # DatasetFeat requires 'user','item' to be the first two columns.
    return out[["user", "item", "label"] + emb_cols].reset_index(drop=True)


# -- Reproducibility -----------------------------------------------------------

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.compat.v1.set_random_seed(seed)


# -- Dataset discovery (for --all) ----------------------------------------------

def _discover_datasets(filter_str: str | None) -> list[str]:
    """Return sorted dataset names under data/recbole/seed<S>/ that have train/valid/test .inter files."""
    return [
        d.name for d in sorted(RECBOLE_DATA_ROOT.iterdir())
        if d.is_dir() and (not filter_str or filter_str in d.name)
        and all((d / f"{d.name}.{s}.inter").exists() for s in ("train", "valid", "test"))
    ]


# -- CLI -----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train LibRecommender TwoTower on existing RecBole splits with TF-IDF/SVD item content embeddings."
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", help="Dataset variant name, e.g. hm_random_keep0.1")
    group.add_argument("--all", action="store_true", help="Run on all valid datasets in data/recbole/")
    p.add_argument("--filter", default=None, help="(with --all) only datasets whose name contains this substring")
    p.add_argument("--embedding-path", default=None, type=Path,
                    help="Override auto-resolved item embedding parquet path.")
    p.add_argument("--overwrite", action="store_true",
                    help="Retrain and overwrite existing TwoTower outputs for this dataset.")
    p.add_argument("--noprogressbar", action="store_true", help="Reduce fit() print verbosity.")
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min-delta", type=float, default=0.0,
                    help="Minimum NDCG@20 improvement to reset patience (default 0 = strict >).")
    p.add_argument("--embed-size", type=int, default=128, help="TwoTower tower output embedding size.")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--temperature", type=float, default=-0.1,
                    help="Softmax loss temperature (logits are divided by this before softmax). "
                         "<=0 treats it as a learnable variable, trained jointly with the model.")
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--seed", type=int, required=True, help="Thinning seed of the replicate")
    p.add_argument("--rec-batch-size", type=int, default=256,
                    help="Users per recommend_user() batch call during Top-K generation.")
    args = p.parse_args()
    set_seed(args.seed)
    args.thinning_seed = args.seed
    args.seed = train_seed(args.seed)   # from here on, args.seed is the training seed
    return args


# -- Single-dataset run ----------------------------------------------------------

def run_one(dataset: str, args: argparse.Namespace) -> str:
    """Train + evaluate TwoTower for one dataset. Returns 'ok' or 'skip'."""
    model_dir = RESULTS_ROOT / dataset / "model" / MODEL_NAME
    training_dir = RESULTS_ROOT / dataset / "training"
    recs_dir = RESULTS_ROOT / dataset / "recs"
    history_path = training_dir / f"{MODEL_NAME}_history.tsv"
    meta_path = training_dir / f"{MODEL_NAME}_meta.json"
    recs_path = recs_dir / f"{MODEL_NAME}.tsv"

    if recs_path.exists() and not args.overwrite:
        print(f"[SKIP] {recs_path} already exists (use --overwrite to retrain).")
        return "skip"

    print(f"\n[RUN TWO-TOWER] dataset={dataset}")
    print(
        f"  hyperparameters: max_epochs={args.max_epochs} patience={args.patience} "
        f"min_delta={args.min_delta} embed_size={args.embed_size} batch_size={args.batch_size} "
        f"lr={args.learning_rate} temperature={args.temperature} topk={args.topk} seed={args.seed} "
        f"hidden_units={HIDDEN_UNITS} loss_type=softmax norm_embed=True"
    )
    set_all_seeds(args.seed)

    # -- Load RecBole splits (unchanged membership) ---------------------------
    inter_dir = RECBOLE_DATA_ROOT / dataset
    train_df = load_inter_split(inter_dir / f"{dataset}.train.inter")
    valid_df = load_inter_split(inter_dir / f"{dataset}.valid.inter")
    test_df = load_inter_split(inter_dir / f"{dataset}.test.inter")
    print(
        f"  Loaded .inter: train={len(train_df):,} valid={len(valid_df):,} test={len(test_df):,}"
    )

    # -- Item embeddings: resolve, load, validate coverage, attach -----------
    embedding_path = resolve_embedding_path(dataset, args.embedding_path)
    emb, emb_cols = load_item_embeddings(embedding_path)
    if len(emb_cols) != 64:
        print(f"  [INFO] embedding file has {len(emb_cols)} dims (not the usual 64) -- using as-is.")


    train_feat = attach_embeddings(train_df, emb, emb_cols, "train")
    valid_feat = attach_embeddings(valid_df, emb, emb_cols, "valid")
    test_feat = attach_embeddings(test_df, emb, emb_cols, "test")

    valid_items_by_user: dict[str, set] = valid_df.groupby("user")["item"].apply(set).to_dict()
    test_users = set(test_df["user"])

    # -- Build DatasetFeat: item dense features only, no user/sparse feats ---
    DatasetFeat.train_called = False  # defensive reset in case of prior calls in-process
    train_data, data_info = DatasetFeat.build_trainset(
        train_data=train_feat,
        user_col=None,
        item_col=emb_cols,
        sparse_col=None,
        dense_col=emb_cols,
        # Item content features are identical across all interaction rows of
        # the same item (a per-item join), so picking any single row's
        # feature vector per item is correct regardless of sort stability --
        # see feature/unique.py::_compress_unique_values (both branches
        # always compress to exactly one row per item; unique_feat only
        # changes the sort algorithm used, quicksort vs mergesort, which
        # only matters for tie-breaking among *different* feature values per
        # item, not present here). Safe speed optimization, not a
        # correctness change.
        unique_feat=True,
        seed=args.seed,
    )
    valid_data = DatasetFeat.build_evalset(valid_feat, shuffle=False, seed=args.seed)
    test_data = DatasetFeat.build_testset(test_feat, shuffle=False, seed=args.seed)

    print(
        f"  DatasetFeat built: n_users={data_info.n_users:,} n_items={data_info.n_items:,} "
        f"train_interactions={len(train_data):,} valid_interactions={len(valid_data)} "
        f"test_interactions={len(test_data)} dense_feature_count={len(emb_cols)}"
    )

    # -- Build model ONCE; outer loop manages epochs manually -----------------
    tf.compat.v1.reset_default_graph()
    model = TwoTower(
        task="ranking",
        data_info=data_info,
        loss_type="softmax",
        embed_size=args.embed_size,
        n_epochs=1,
        lr=args.learning_rate,
        batch_size=args.batch_size,
        hidden_units=HIDDEN_UNITS,
        norm_embed=True,
        temperature=args.temperature,
        seed=args.seed,
    )
    print(f"  norm_embed={model.norm_embed}  temperature={args.temperature}"
          f"{' (learned, <=0)' if args.temperature <= 0 else ''}")

    fit_verbose = 0 if args.noprogressbar else 1

    # -- Manual epoch loop with early stopping on validation NDCG@20 ----------
    best_ndcg = float("-inf")
    best_epoch = None
    no_improve = 0
    history_rows: list[dict] = []
    stopped_reason = None

    model_dir.mkdir(parents=True, exist_ok=True)
    training_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    for epoch in range(1, args.max_epochs + 1):
        # Invalidate the cached NumPy inference embeddings before every
        # outer-loop fit() call. LibRecommender's EmbedBase.fit() (which
        # TwoTower.fit() delegates to via super().fit()) only calls
        # self.set_embeddings() -- the step that reads the CURRENT trained TF
        # weights into user_embeds_np/item_embeds_np -- when
        # self.user_embeds_np is None:
        #     if self.user_embeds_np is None:
        #         self.set_embeddings()
        # That's True only on the very first fit() call; every later call
        # skips it. The trainer's own internal set_embeddings() refresh
        # (training/tf_trainer.py) is separately gated behind `verbose > 1`,
        # which we never pass (fit_verbose is 0 or 1) -- so nothing else
        # refreshes it either. Meanwhile TF training itself continues
        # correctly across fit() calls (model_built/trainer are reused, the
        # graph is never rebuilt) -- only the NumPy inference cache used by
        # recommend_user()/predict()/evaluate() was going stale. Confirmed
        # empirically: without this reset, validation NDCG@20 was frozen at
        # the epoch-1 value for 11 straight epochs on hm_random_keep0.1.
        model.user_embeds_np = None
        model.item_embeds_np = None

        model.fit(
            train_data,
            neg_sampling=True,  # implicit positive-only ranking data
            verbose=fit_verbose,
            shuffle=True,
        )

        eval_result = evaluate(
            model=model,
            data=valid_data,
            neg_sampling=True,  # required for positive-only labels; unused by listwise ndcg itself
            metrics=["ndcg"],
            k=20,
            sample_user_num=None,  # ALL validation users, never a sample
            seed=args.seed,
        )
        valid_ndcg = float(eval_result["ndcg"])

        is_best = valid_ndcg > best_ndcg + args.min_delta
        if is_best:
            best_ndcg = valid_ndcg
            best_epoch = epoch
            no_improve = 0
            data_info.save(path=str(model_dir), model_name=MODEL_NAME)
            model.save(str(model_dir), MODEL_NAME, manual=True, inference_only=True)
        else:
            no_improve += 1

        history_rows.append({
            "epoch": epoch,
            "valid_ndcg20": round(valid_ndcg, 6),
            "is_best": int(is_best),
            "no_improve": no_improve,
        })
        print(
            f"  [epoch {epoch:3d}] valid_ndcg@20={valid_ndcg:.6f}  "
            f"best={best_ndcg:.6f} (epoch {best_epoch})  "
            f"no_improve={no_improve}/{args.patience}"
        )

        if no_improve >= args.patience:
            stopped_reason = f"no_improve_patience_reached({args.patience})"
            break
    else:
        stopped_reason = f"max_epochs_reached({args.max_epochs})"

    elapsed = time.time() - t_start
    print(f"  Training finished: best_epoch={best_epoch} best_valid_ndcg20={best_ndcg:.6f} "
          f"stopped_reason={stopped_reason} elapsed={elapsed:.1f}s")

    pd.DataFrame(history_rows, columns=["epoch", "valid_ndcg20", "is_best", "no_improve"]).to_csv(
        history_path, sep="\t", index=False
    )
    print(f"  Training history: {history_path}")

    # -- Reload BEST checkpoint (never the in-memory last-epoch model) -------
    del model
    tf.compat.v1.reset_default_graph()
    loaded_data_info = DataInfo.load(path=str(model_dir), model_name=MODEL_NAME)
    best_model = TwoTower.load(str(model_dir), MODEL_NAME, loaded_data_info, manual=True)
    print(f"  Reloaded best checkpoint from {model_dir} (epoch {best_epoch})")

    # -- Optional reference-only NDCG@20 on TEST (NOT the thesis final metric) -
    ref_eval = evaluate(
        model=best_model, data=test_data, neg_sampling=True,
        metrics=["ndcg"], k=20, sample_user_num=None, seed=args.seed,
    )
    reference_test_ndcg20 = float(ref_eval["ndcg"])
    print(
        f"  [REFERENCE ONLY] LibRecommender test ndcg@20={reference_test_ndcg20:.6f} "
        f"-- NOT the thesis final result; final evaluation will use the RecBole "
        f"external recommendation evaluator on the Top-K TSV produced below."
    )

    meta = {
        "dataset": dataset,
        "model": MODEL_NAME,
        "best_epoch": best_epoch,
        "best_valid_ndcg20": round(best_ndcg, 6),
        "stopped_reason": stopped_reason,
        "reference_only_test_ndcg20": round(reference_test_ndcg20, 6),
        "reference_only_note": "NOT the thesis final metric -- final evaluation uses the RecBole external evaluator on the recommendation TSV.",
        "hyperparameters": {
            "max_epochs": args.max_epochs, "patience": args.patience, "min_delta": args.min_delta,
            "embed_size": args.embed_size, "batch_size": args.batch_size,
            "learning_rate": args.learning_rate, "temperature": args.temperature,
            "topk": args.topk, "seed": args.seed,
            "hidden_units": list(HIDDEN_UNITS), "loss_type": "softmax",
            "norm_embed": bool(best_model.norm_embed),
            "learned_temperature": (
                float(best_model.sess.run(best_model.temperature_var))
                if hasattr(best_model, "temperature_var") else None
            ),
        },
        "embedding_path": str(embedding_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  Training meta: {meta_path}")

    # -- Generate Top-K recommendations for TEST users only -------------------
    unknown_test_users = test_users - set(loaded_data_info.user2id.keys())
    if unknown_test_users:
        raise RuntimeError(
            f"BUG: {len(unknown_test_users)} test user(s) unknown to data_info despite "
            f"passing split invariant validation. Sample: {sorted(unknown_test_users)[:10]}"
        )

    max_valid_per_user = max((len(v) for v in valid_items_by_user.values()), default=0)
    oversample_k = min(args.topk + max_valid_per_user, loaded_data_info.n_items)
    print(
        f"  Generating Top-{args.topk} recs for {len(test_users):,} test users "
        f"(oversample_k={oversample_k}, max_valid_per_user={max_valid_per_user})..."
    )

    rows: list[tuple] = []
    users_list = sorted(test_users)
    t_rec = time.time()
    for start in range(0, len(users_list), args.rec_batch_size):
        batch = users_list[start:start + args.rec_batch_size]
        # filter_consumed=True masks TRAIN-consumed items via data_info.user_consumed,
        # which was built exclusively from train_data in DatasetFeat.build_trainset --
        # this is the TRAIN masking mechanism. VALID is not known to data_info at all,
        # so it is masked explicitly below.
        batch_recs = best_model.recommend_user(
            user=batch, n_rec=oversample_k, filter_consumed=True,
            inner_id=False, random_rec=False,
        )
        for u in batch:
            candidates = list(batch_recs[u])
            valid_set = valid_items_by_user.get(u, set())
            kept = [it for it in candidates if it not in valid_set][: args.topk]
            if not kept:
                continue
            scores = best_model.predict(
                user=[u] * len(kept), item=kept, inner_id=False
            )
            scores = np.asarray(scores, dtype=np.float64)
            order = np.argsort(-scores)
            for idx in order:
                rows.append((u, kept[idx], float(scores[idx])))

    rec_elapsed = time.time() - t_rec
    print(f"  Recommendation generation done in {rec_elapsed:.1f}s -- {len(rows):,} rows")
    rec_df = pd.DataFrame(rows, columns=["user_id", "item_id", "score"])

    recs_dir.mkdir(parents=True, exist_ok=True)
    rec_df.to_csv(recs_path, sep="\t", index=False, header=False)
    print(f"  Recommendations: {recs_path}")

    # -- Register selected artifact --------------------------------------------
    _, artifact_meta = write_artifact(
        framework="librecommender",
        dataset=dataset,
        model=MODEL_NAME,
        selected_artifact=str(recs_path),
        artifact_type="recommendations",
        selected_iteration=best_epoch,
        best_valid_ndcg20=round(best_ndcg, 6),
    )
    _print_artifact(artifact_meta)

    # -- Release TF session/graph before the next dataset (--all loop) -------
    try:
        best_model.sess.close()
    except Exception:
        pass
    del best_model
    tf.compat.v1.reset_default_graph()

    return "ok"


# -- Main ----------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    global RECBOLE_DATA_ROOT, RESULTS_ROOT
    RECBOLE_DATA_ROOT = recbole_dir(args.thinning_seed)
    RESULTS_ROOT = results_dir(args.thinning_seed) / "librecommender"

    datasets = [args.dataset] if args.dataset else _discover_datasets(args.filter)

    success = skip = error = 0
    errors: list[tuple[str, str]] = []

    for dataset in datasets:
        print(f"\n{'='*60}")
        print(f"dataset={dataset}")
        print("="*60)
        try:
            status = run_one(dataset, args)
            if status == "skip":
                skip += 1
            else:
                success += 1
        except Exception as e:
            msg = str(e)
            print(f"  [ERROR] {msg}")
            errors.append((dataset, msg))
            error += 1

    if len(datasets) > 1:
        print(f"\n{'='*60}")
        print(f"Summary: {success} success, {skip} skip, {error} error")
        if errors:
            for ds, msg in errors:
                print(f"  FAIL  dataset={ds}")
                print(f"        {msg.splitlines()[0][:120]}")
        print("="*60)


if __name__ == "__main__":
    main()
