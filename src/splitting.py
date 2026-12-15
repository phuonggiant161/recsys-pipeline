import math
import numpy as np
import pandas as pd

from src.thinning import build_protected_row_ids


def userwise_temporal_holdout_with_coverage(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    timestamp_col: str,
    holdout_size: float,
    split_name: str = "holdout",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Per-user temporal suffix split with protected user+item coverage.

    For each user u with n_u interactions:
        desired_u  = min(ceil(n_u * holdout_size), n_u - 1)
        window_u   = contiguous suffix after user u's last protected interaction
        actual_u   = min(desired_u, len(window_u))
        holdout_u  = latest actual_u rows of window_u

    No global row target, no heap, no cross-user timestamp comparison.
    Shortfall (desired_u > actual_u) is valid when protected rows block the
    suffix - it is not an error condition.

    Guarantees
    ----------
    * remainder contains every user and every item from df.
    * holdout users and items are subsets of remainder users and items.
    * holdout is a temporal suffix for every user represented in holdout.
    * len(remainder) + len(holdout) == len(df).
    * No user has zero interactions in remainder.
    * Each user's holdout count <= desired_u.
    """
    if not 0 < holdout_size < 1:
        raise ValueError("holdout_size must be between 0 and 1.")

    work = df.reset_index(drop=True).copy()
    work["__row_id"] = np.arange(len(work), dtype=np.int64)

    # Fail-fast: unparseable timestamps would silently shrink the dataset.
    parsed_ts = pd.to_datetime(work[timestamp_col], errors="coerce")
    n_bad = int(parsed_ts.isna().sum())
    if n_bad > 0:
        raise ValueError(
            f"[{split_name}] {n_bad:,} row(s) have unparseable timestamps in "
            f"column '{timestamp_col}'. Fix the data before splitting."
        )
    work[timestamp_col] = parsed_ts

    protected_ids = build_protected_row_ids(work, user_col, item_col, timestamp_col)
    cols_out = df.columns.tolist()

    holdout_ids: list[int] = []
    n_users_with_holdout = 0
    n_users_single_interaction = 0
    n_users_limited_by_protected = 0
    desired_list: list[int] = []
    actual_list: list[int] = []

    for _, user_df in work.groupby(user_col, sort=False):
        user_sorted = user_df.sort_values(
            [timestamp_col, "__row_id"], kind="stable"
        )
        row_ids = user_sorted["__row_id"].tolist()
        n_u = len(row_ids)

        if n_u == 1:
            # Single-interaction users: desired = min(ceil(1*size), 0) = 0
            n_users_single_interaction += 1
            desired_list.append(0)
            actual_list.append(0)
            continue

        desired = min(math.ceil(n_u * holdout_size), n_u - 1)
        desired_list.append(desired)

        # Find last protected interaction in sorted order (scan from end)
        last_protected_pos = -1
        for i in range(n_u - 1, -1, -1):
            if row_ids[i] in protected_ids:
                last_protected_pos = i
                break

        # window = contiguous suffix after the last protected row
        window = row_ids[last_protected_pos + 1:]
        actual = min(desired, len(window))
        actual_list.append(actual)

        if actual < desired:
            # Protected suffix blocked some or all of the quota - valid outcome
            n_users_limited_by_protected += 1

        if actual > 0:
            holdout_ids.extend(window[-actual:])
            n_users_with_holdout += 1

    total_desired = sum(desired_list)
    total_actual  = sum(actual_list)
    shortfall     = total_desired - total_actual
    n_users_total = len(desired_list)
    n_users_without_holdout = n_users_total - n_users_with_holdout

    holdout_id_set = set(holdout_ids)
    holdout_mask   = work["__row_id"].isin(holdout_id_set)
    remainder_df   = work.loc[~holdout_mask, cols_out].reset_index(drop=True)
    holdout_df     = work.loc[holdout_mask,  cols_out].reset_index(drop=True)

    actual_overall_ratio = len(holdout_df) / len(df) if len(df) > 0 else 0.0

    # -- Diagnostics -----------------------------------------------------------
    desired_arr = np.array(desired_list)
    actual_arr  = np.array(actual_list)
    nonzero_desired = desired_arr[desired_arr > 0]
    nonzero_actual  = actual_arr[actual_arr > 0]

    print(
        f"  [{split_name}] "
        f"users={n_users_total:,} | "
        f"users_with_holdout={n_users_with_holdout:,} | "
        f"users_without_holdout={n_users_without_holdout:,} | "
        f"users_single_interaction={n_users_single_interaction:,} | "
        f"users_limited_by_protected={n_users_limited_by_protected:,}"
    )
    print(
        f"  [{split_name}] "
        f"desired_sum={total_desired:,} | "
        f"actual_sum={total_actual:,} | "
        f"shortfall={shortfall:,} | "
        f"actual_overall_ratio={actual_overall_ratio:.4f}"
    )
    if len(nonzero_desired) > 0:
        print(
            f"  [{split_name}] desired per user (nonzero): "
            f"min={int(nonzero_desired.min())} "
            f"median={int(np.median(nonzero_desired))} "
            f"max={int(nonzero_desired.max())}"
        )
    if len(nonzero_actual) > 0:
        print(
            f"  [{split_name}] actual  per user (nonzero): "
            f"min={int(nonzero_actual.min())} "
            f"median={int(np.median(nonzero_actual))} "
            f"max={int(nonzero_actual.max())}"
        )


    return remainder_df, holdout_df


def userwise_temporal_LOO_with_coverage(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    timestamp_col: str,
    holdout_size: float | None = None,
    split_name: str = "holdout",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Per-user temporal leave-one-out split with protected user+item coverage.

    For each user u:
        last_u = u's single most recent interaction (by timestamp, __row_id tie-break)
        holdout_u = [last_u]  if last_u is NOT a protected row
                    []        otherwise (no fallback to an earlier interaction)

    `holdout_size` is accepted for signature parity with
    userwise_temporal_holdout_with_coverage() and is ignored -- LOO always
    takes at most 1 interaction per user, never a ratio.

    This is the desired=1 special case of userwise_temporal_holdout_with_coverage()'s
    "suffix after the last protected interaction" rule: since a user's most
    recent interaction is the only candidate ever considered, protected rows
    that are NOT the most recent interaction have no effect (train simply
    keeps everything except the single holdout row); a protected row that IS
    the most recent interaction blocks holdout entirely for that user (no
    interaction is placed into holdout) rather than falling back to an
    earlier, unprotected interaction.

    Guarantees
    ----------
    * remainder contains every user and every item from df.
    * holdout users and items are subsets of remainder users and items.
    * holdout has at most 1 row per user.
    * len(remainder) + len(holdout) == len(df).
    * No user has zero interactions in remainder.
    * For every user with a holdout row, it is chronologically after every
      remainder row for that user (including the last protected interaction).
    """
    work = df.reset_index(drop=True).copy()
    work["__row_id"] = np.arange(len(work), dtype=np.int64)

    # Fail-fast: unparseable timestamps would silently shrink the dataset.
    parsed_ts = pd.to_datetime(work[timestamp_col], errors="coerce")
    n_bad = int(parsed_ts.isna().sum())
    if n_bad > 0:
        raise ValueError(
            f"[{split_name}] {n_bad:,} row(s) have unparseable timestamps in "
            f"column '{timestamp_col}'. Fix the data before splitting."
        )
    work[timestamp_col] = parsed_ts

    protected_ids = build_protected_row_ids(work, user_col, item_col, timestamp_col)
    cols_out = df.columns.tolist()

    holdout_ids: list[int] = []
    n_users_with_holdout = 0
    n_users_single_interaction = 0
    n_users_blocked_by_protected = 0

    for _, user_df in work.groupby(user_col, sort=False):
        user_sorted = user_df.sort_values(
            [timestamp_col, "__row_id"], kind="stable"
        )
        row_ids = user_sorted["__row_id"].tolist()
        n_u = len(row_ids)

        if n_u == 1:
            # Single-interaction users: that one row is always the
            # user-coverage protected row, so it can never be held out.
            n_users_single_interaction += 1
            continue

        most_recent = row_ids[-1]
        if most_recent in protected_ids:
            # Most recent interaction must stay in train -- no fallback to
            # an earlier, unprotected interaction.
            n_users_blocked_by_protected += 1
            continue

        holdout_ids.append(most_recent)
        n_users_with_holdout += 1

    n_users_total = work[user_col].nunique()
    n_users_without_holdout = n_users_total - n_users_with_holdout

    holdout_id_set = set(holdout_ids)
    holdout_mask   = work["__row_id"].isin(holdout_id_set)
    remainder_df   = work.loc[~holdout_mask, cols_out].reset_index(drop=True)
    holdout_df     = work.loc[holdout_mask,  cols_out].reset_index(drop=True)

    actual_overall_ratio = len(holdout_df) / len(df) if len(df) > 0 else 0.0

    # -- Diagnostics -----------------------------------------------------------
    print(
        f"  [{split_name}] (LOO) "
        f"users={n_users_total:,} | "
        f"users_with_holdout={n_users_with_holdout:,} | "
        f"users_without_holdout={n_users_without_holdout:,} | "
        f"users_single_interaction={n_users_single_interaction:,} | "
        f"users_blocked_by_protected={n_users_blocked_by_protected:,}"
    )
    print(
        f"  [{split_name}] (LOO) "
        f"holdout_rows={len(holdout_df):,} | "
        f"actual_overall_ratio={actual_overall_ratio:.4f}"
    )


    return remainder_df, holdout_df
