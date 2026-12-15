import pandas as pd


def deduplicate_user_item(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    timestamp_col: str,
    keep: str = "last",
) -> pd.DataFrame:
    """
    - drop duplicate user-item pairs, keeping a single record per pair.
    - keep the latest record (keep="last") by timestamp.

    """

    required_cols = [user_col, item_col, timestamp_col]

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in dataframe: {missing_cols}")

    dedup_df = (
        df.dropna(subset=[user_col, item_col, timestamp_col])
          .copy()
    )

    dedup_df[timestamp_col] = pd.to_datetime(
        dedup_df[timestamp_col],
        errors="coerce"
    )
    # drop invalid timestamps, sort by user and timestamp, keep the latest record of each user-item pair
    dedup_df = (
        dedup_df.dropna(subset=[timestamp_col])
                .sort_values(
                    by=[user_col, timestamp_col],
                    ascending=[True, True],
                    kind="mergesort"
                )
                .drop_duplicates(
                    subset=[user_col, item_col],
                    keep=keep  # keep="last" keeps the latest record
                )
                .reset_index(drop=True)
    )

    return dedup_df