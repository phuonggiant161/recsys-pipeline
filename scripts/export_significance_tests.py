"""
Build the published workbook with the significance tests behind Tables 5.1-5.3.

Reads the two p-value workbooks written by aggregate_runs.py and export_table_5_1.py
(results/ is not tracked by git) and writes one readable file, one sheet per thesis table:
  docs/kiem_dinh_t_test_36_cap_mo_hinh.xlsx

Usage (after export_table_5_1.py):
  python scripts/export_significance_tests.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
PERF = ROOT / "results" / "performance"
OUT = ROOT / "docs" / "kiem_dinh_t_test_36_cap_mo_hinh.xlsx"

DATASETS = {"amazon": "Amazon", "hm": "H&M"}
METRICS = ["nDCG@20", "Recall@20", "nDCG@50", "Recall@50"]
GROUPS = ["U1", "U2-5", "U6-10", "U11-20", "U21+", "Pop1", "Pop2-5", "Pop6-10", "Pop11-20", "Pop21+"]
GUIDE = [
    ("Nội dung", "Kết quả kiểm định t ghép cặp (paired t-test) giữa 9 mô hình gợi ý, tức 36 cặp mô hình."),
    ("", ""),
    ("Sheet", "Nội dung của từng sheet"),
    ("Bảng 5.1 - Toàn bộ", "Kiểm định cho Bảng 5.1: nDCG và Recall trên toàn bộ người dùng, cả Amazon và H&M."),
    ("Bảng 5.2 - Amazon theo nhóm", "Kiểm định cho Bảng 5.2: nDCG@20 theo nhóm người dùng và nhóm sản phẩm, Amazon."),
    ("Bảng 5.3 - H&M theo nhóm", "Kiểm định cho Bảng 5.3: nDCG@20 theo nhóm người dùng và nhóm sản phẩm, H&M."),
    ("", ""),
    ("Cột", "Ý nghĩa của từng cột"),
    ("AIU", "Số tương tác trung bình trên mỗi người dùng của tập huấn luyện (mức độ thưa)."),
    ("Mô hình A, Mô hình B", "Hai mô hình được so sánh."),
    ("Trung bình A, Trung bình B", "Giá trị trung bình của chỉ số qua 5 lần chạy."),
    ("t", "Thống kê t; dương nghĩa là A cao hơn B."),
    ("p gốc", "p-value trước khi hiệu chỉnh."),
    ("p sau Holm", "p-value sau hiệu chỉnh Holm trên 36 cặp của cùng bộ dữ liệu, mức AIU và chỉ số (hoặc nhóm)."),
    ("Kết luận", "Mô hình cao hơn nếu p sau Holm < 0.05; ngược lại là không khác biệt đáng kể."),
    ("", ""),
    ("Ghi chú", "Các nhóm ghi N/A trong Bảng 5.2 và 5.3 (dưới 0.5% người dùng kiểm thử) không được kiểm định."),
    ("", "t = inf hoặc -inf: mức chênh lệch giữa hai mô hình giống hệt nhau ở cả 5 lần chạy, nên p = 0."),
]


def tidy(df: pd.DataFrame, what: str, order: list[str], keep_dataset: bool) -> pd.DataFrame:
    """Sort rows and give the columns readable names."""
    df = df.assign(AIU=df.AIU.astype(int), _o=df.metric.map(order.index))
    df = df.sort_values(["dataset", "AIU", "_o"], kind="stable")
    names = df[["model_a", "model_b"]].replace({"TwoTower": "Two-Tower"})
    winner = np.where(df.mean_a > df.mean_b, names.model_a, names.model_b)
    out = pd.DataFrame({
        "Bộ dữ liệu": df.dataset.map(DATASETS), "AIU": df.AIU, what: df.metric,
        "Mô hình A": names.model_a, "Mô hình B": names.model_b,
        "Trung bình A": df.mean_a, "Trung bình B": df.mean_b,
        "t": df.t, "p gốc": df.p_raw, "p sau Holm": df.p_holm,
        "Kết luận": np.where(df.significant, winner + " cao hơn", "Không khác biệt đáng kể"),
    })
    return out if keep_dataset else out.drop(columns="Bộ dữ liệu")


def main() -> None:
    overall = pd.read_excel(PERF / "ttest_holm_pvalues_table_5_1.xlsx")
    src = pd.read_excel(PERF / "ttest_holm_pvalues.xlsx", sheet_name=None)
    # In the source workbook "5.2" = user groups and "5.3" = item groups; the thesis splits by dataset.
    groups = pd.concat([src["5.2_pvalues"], src["5.3_pvalues"]])
    groups = groups[groups.strategy == "random"]
    aiu = src["5.1_values"].groupby("experiment").AIU.mean().round()
    groups = groups.assign(AIU=groups.experiment.map(aiu))

    sheets = {
        "Bảng 5.1 - Toàn bộ": tidy(overall, "Chỉ số", METRICS, True),
        "Bảng 5.2 - Amazon theo nhóm": tidy(groups[groups.dataset == "amazon"], "Nhóm", GROUPS, False),
        "Bảng 5.3 - H&M theo nhóm": tidy(groups[groups.dataset == "hm"], "Nhóm", GROUPS, False),
    }
    OUT.parent.mkdir(exist_ok=True)
    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        pd.DataFrame(GUIDE).to_excel(xw, sheet_name="Hướng dẫn", index=False, header=False)
        ws = xw.sheets["Hướng dẫn"]
        ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 32, 105
        for row in ws.iter_rows():
            row[0].font = Font(bold=True)
            if row[0].value in ("Sheet", "Cột"):
                row[1].font = Font(bold=True)
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for j, col in enumerate(df.columns, 1):
                head = ws.cell(1, j)
                head.font, head.alignment = Font(bold=True), Alignment(horizontal="center")
                head.fill = PatternFill("solid", fgColor="D9E2F3")
                ws.column_dimensions[get_column_letter(j)].width = 26 if col == "Kết luận" else 14
                fmt = {"Trung bình A": "0.0000", "Trung bình B": "0.0000", "t": "0.00",
                       "p gốc": "0.0000", "p sau Holm": "0.0000"}.get(col)
                if fmt:
                    for i in range(2, ws.max_row + 1):
                        ws.cell(i, j).number_format = fmt
            print(f"{name}: {len(df)} tests")
    print(f"written: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
