"""
Export the Borda-count tables (computed from the mean nDCG@20 over the replicates)
for the thesis: the two per-dataset tables (Amazon, H&M) that go before
Table 5.4, the combined table (Table 5.4), and the per-group tables
(user groups, item popularity groups) per dataset and combined.
Values are rounded to 1 decimal; bold = best, underlined = second best per column.

Input : results/borda_count_mean/overall/{02_borda_by_dataset,03_final_borda}.xlsx
        results/borda_count_mean/{coldstart_user,longtail_item}/{02_borda_by_dataset,03_final_borda}.xlsx
        (python scripts/analysis/compute_borda_count.py -- default input/output root)
Output: results/performance/borda_tables.xlsx and results/performance/borda_tables.docx
"""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BORDA = PROJECT_ROOT / "results" / "borda_count_mean"
SRC = BORDA / "overall"
OUT = PROJECT_ROOT / "results" / "performance"
MODEL_ORDER = ["Random", "Pop", "ItemKNN", "VSM", "BPR", "NeuMF", "LightGCN", "SASRec", "TwoTower"]
AIU_DISPLAY = {"AIU_L1": "AIU 2", "AIU_L2": "AIU 4", "AIU_L3": "AIU 9", "AIU_L4": "AIU 15", "AIU_L5": "AIU 24"}


def top_two(col: pd.Series) -> tuple[float, float]:
    """Highest and second-highest distinct value of a column (NaN if absent)."""
    vals = sorted(col.dropna().unique(), reverse=True)
    return (vals[0] if vals else float("nan"), vals[1] if len(vals) > 1 else float("nan"))


def prep(df: pd.DataFrame, value_name: str | None) -> pd.DataFrame:
    df = df.set_index("model").reindex([m for m in MODEL_ORDER if m in set(df["model"])])
    df = df.rename(columns=AIU_DISPLAY)
    df.columns = [str(c).replace("_", "-") for c in df.columns]  # U2_5 -> U2-5
    if value_name:
        df[value_name] = df.mean(axis=1)
    return df.reset_index()


def main() -> None:
    def mat(analysis: str, file: str, sheet: str, mean_col: str | None) -> pd.DataFrame:
        return prep(pd.read_excel(BORDA / analysis / file, sheet), mean_col).round(1)

    group_note = ("averaged over the AIU levels of the dataset; groups ignored for low support "
                  "(mean share of test users < 0.5%) at a level do not contribute a ballot there")
    tables = {
        "AIU - Amazon": (mat("overall", "02_borda_by_dataset.xlsx", "Amazon_matrix", "Mean"),
                         "Borda count per sparsity level (AIU) - Amazon"),
        "AIU - H&M": (mat("overall", "02_borda_by_dataset.xlsx", "HM_matrix", "Mean"),
                      "Borda count per sparsity level (AIU) - H&M"),
        "AIU - combined": (mat("overall", "03_final_borda.xlsx", "matrix", "Mean"),
                           "Borda count per sparsity level (AIU) - Amazon and H&M combined "
                           "(average of the two datasets)"),
        "User groups - Amazon": (mat("coldstart_user", "02_borda_by_dataset.xlsx", "Amazon_matrix", None),
                                 f"Borda count per user group - Amazon ({group_note})"),
        "User groups - H&M": (mat("coldstart_user", "02_borda_by_dataset.xlsx", "HM_matrix", None),
                              f"Borda count per user group - H&M ({group_note})"),
        "User groups - combined": (mat("coldstart_user", "03_final_borda.xlsx", "matrix", None),
                                   "Borda count per user group - Amazon and H&M combined "
                                   "(average of the two per-dataset values)"),
        "Pop groups - Amazon": (mat("longtail_item", "02_borda_by_dataset.xlsx", "Amazon_matrix", None),
                                f"Borda count per item popularity group - Amazon ({group_note})"),
        "Pop groups - H&M": (mat("longtail_item", "02_borda_by_dataset.xlsx", "HM_matrix", None),
                             f"Borda count per item popularity group - H&M ({group_note})"),
        "Pop groups - combined": (mat("longtail_item", "03_final_borda.xlsx", "matrix", None),
                                  "Borda count per item popularity group - Amazon and H&M combined "
                                  "(average of the two per-dataset values)"),
    }
    OUT.mkdir(exist_ok=True)

    from openpyxl.styles import Font
    with pd.ExcelWriter(OUT / "borda_tables.xlsx", engine="openpyxl") as xw:
        for name, (df, caption) in tables.items():
            df.to_excel(xw, sheet_name=name, index=False, startrow=1)
            ws = xw.sheets[name]
            ws.cell(row=1, column=1, value=caption).font = Font(bold=True)
            for j, col in enumerate(df.columns[1:], start=2):
                top, second = top_two(df[col])
                for i, v in enumerate(df[col], start=3):
                    if v == top:
                        ws.cell(row=i, column=j).font = Font(bold=True)
                    elif v == second:
                        ws.cell(row=i, column=j).font = Font(underline="single")
            ws.column_dimensions["A"].width = 12
            for row in ws.iter_rows(min_row=3, min_col=2):
                for c in row:
                    c.number_format = "0.0"

    from docx import Document
    from docx.shared import Pt
    doc = Document()
    for name, (df, caption) in tables.items():
        doc.add_paragraph(caption).runs[0].bold = True
        t = doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Table Grid"
        for j, c in enumerate(df.columns):
            t.rows[0].cells[j].text = "Model" if c == "model" else str(c)
            t.rows[0].cells[j].paragraphs[0].runs[0].bold = True
        tops = {c: top_two(df[c]) for c in df.columns[1:]}
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for j, c in enumerate(df.columns):
                v = row[c]
                cells[j].text = v if c == "model" else f"{v:.1f}"
                run = cells[j].paragraphs[0].runs[0]
                run.font.size = Pt(9)
                if c != "model" and v == tops[c][0]:
                    run.bold = True
                elif c != "model" and v == tops[c][1]:
                    run.underline = True
        doc.add_paragraph("Bold: highest Borda count in the column. Underlined: second highest. "
                          "9 algorithms per ballot (scores 8 ... 0); values rounded to 1 decimal."
                          ).runs[0].italic = True
    doc.save(OUT / "borda_tables.docx")
    print("written: results/performance/borda_tables.xlsx, results/performance/borda_tables.docx")


if __name__ == "__main__":
    main()
