"""
Build the published workbook with the significance tests behind Tables 5.1-5.3.

Reads the two p-value workbooks written by aggregate_runs.py and export_table_5_1.py
(results/ is not tracked by git) and writes one file, one sheet per thesis table:
  docs/paired_ttest_results.xlsx

Usage (after export_table_5_1.py):
  python dev/export_significance_tests.py
"""
from pathlib import Path

import pandas as pd
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
PERF = ROOT / "results" / "performance"
OUT = ROOT / "docs" / "paired_ttest_results.xlsx"

COLS = ["dataset", "AIU", "metric", "model_a", "model_b", "mean_a", "mean_b", "n_pairs", "t",
        "p_raw", "p_holm", "significant"]
ORDER = ["nDCG@20", "Recall@20", "nDCG@50", "Recall@50",
         "U1", "U2-5", "U6-10", "U11-20", "U21+", "Pop1", "Pop2-5", "Pop6-10", "Pop11-20", "Pop21+"]
README = [
    "Paired t-test over the replicates (one per thinning seed) for all 36 pairs of the 9 models.",
    "Sheet 'Table 5.1 Overall': nDCG and Recall over all users, Amazon and H&M.",
    "Sheet 'Table 5.2 Amazon groups': nDCG@20 per user group and item popularity group, Amazon.",
    "Sheet 'Table 5.3 H&M groups': nDCG@20 per user group and item popularity group, H&M.",
    "In the two group sheets, the metric column holds the group name (U1 ... U21+, Pop1 ... Pop21+).",
    "p_holm: p-value after Holm correction over the 36 pairs of the same dataset, AIU level and metric.",
    "significant: TRUE if p_holm < 0.05.",
    "Groups shown as N/A in Tables 5.2 and 5.3 (< 0.5% of test users) are not tested.",
    "t = inf or -inf: the difference between the two models is identical in all replicates, so p = 0.",
]


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(AIU=df.AIU.astype(int), significant=df.significant.astype(bool), _o=df.metric.map(ORDER.index))
    return df.sort_values(["dataset", "AIU", "_o"], kind="stable")[COLS]


def main() -> None:
    overall = pd.read_excel(PERF / "ttest_holm_pvalues_table_5_1.xlsx")
    if overall.empty:
        raise SystemExit("No t-test results: run export_table_5_1.py on at least 2 replicates first.")
    src = pd.read_excel(PERF / "ttest_holm_pvalues.xlsx", sheet_name=None)
    # In the source workbook "5.2" = user groups and "5.3" = item groups; the thesis splits by dataset.
    groups = pd.concat([src["5.2_pvalues"], src["5.3_pvalues"]])
    groups = groups[groups.strategy == "random"]
    aiu = src["5.1_values"].groupby("experiment").AIU.mean().round()
    groups = groups.assign(AIU=groups.experiment.map(aiu))

    sheets = {
        "Table 5.1 Overall": tidy(overall),
        "Table 5.2 Amazon groups": tidy(groups[groups.dataset == "amazon"]),
        "Table 5.3 H&M groups": tidy(groups[groups.dataset == "hm"]),
    }
    OUT.parent.mkdir(exist_ok=True)
    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        pd.DataFrame({"note": README}).to_excel(xw, sheet_name="README", index=False)
        xw.sheets["README"].column_dimensions["A"].width = 105
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for j in range(1, len(COLS) + 1):
                ws.column_dimensions[get_column_letter(j)].width = 13
            print(f"{name}: {len(df)} tests")
    print(f"written: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
