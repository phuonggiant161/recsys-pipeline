import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "_summary"
rows = []
sys.path.insert(0, str(ROOT))
from src.paths import processed_dir
# replicates behind the aggregated results
runs = pd.read_excel(OUT / "performance_summary_mean.xlsx", "long_all_runs", usecols=["run"]).run.unique()
for run in runs:
    proc = processed_dir(int(run.removeprefix("seed")))
    for d in sorted(p for p in proc.iterdir() if p.is_dir() and p.name != "item_embeddings"):
        m = json.loads((d / "metadata.json").read_text())
        tm = m["train_metrics"]
        ds, strat, kf = d.name.split("_")
        rows.append({"dataset": ds, "thinning": strat.capitalize(), "keep_frac": float(kf[4:]), "run": run,
                     "n_train": tm["n_interactions"], "n_valid": m["actual_valid_rows"],
                     "n_total": tm["n_interactions"] + m["actual_valid_rows"],
                     "MD": tm["oss"] * 100, "AIU": tm["uss"], "AII": tm["iss"], "item_gini": tm["item_gini"]})
df = pd.DataFrame(rows)
g = df.groupby(["dataset", "thinning", "keep_frac"])
cols = ["n_total", "n_train", "n_valid", "MD", "AIU", "AII", "item_gini"]
mean, std = g[cols].mean(), g[cols].std(ddof=1)
order = {"Random": 0, "Head": 1, "Tail": 2}
fmt = {"n_total": "{:,.0f}", "n_train": "{:,.0f}", "n_valid": "{:,.0f}", "MD": "{:.4f}",
       "AIU": "{:.2f}", "AII": "{:.2f}", "item_gini": "{:.3f}"}
sfmt = {"n_total": "{:,.0f}", "n_train": "{:,.0f}", "n_valid": "{:,.0f}", "MD": "{:.6f}",
        "AIU": "{:.4f}", "AII": "{:.4f}", "item_gini": "{:.4f}"}
head = {"n_total": "n interactions (train+valid)", "n_train": "n train", "n_valid": "n validation",
        "MD": "MD (%)", "AIU": "AIU", "AII": "AII", "item_gini": "Item Gini"}
tables = {}
for ds, name in (("amazon", "Amazon"), ("hm", "H&M")):
    idx = sorted([i for i in mean.index if i[0] == ds], key=lambda i: (order[i[1]], -i[2]))
    t = pd.DataFrame({"thinning": [i[1] for i in idx], "keep_frac": [f"{i[2]:g}" for i in idx]})
    for c in cols:
        t[head[c]] = [fmt[c].format(mean.loc[i, c]) + ("" if pd.isna(std.loc[i, c]) else f" ± {sfmt[c].format(std.loc[i, c])}") for i in idx]
    tables[name] = t
    cv = t[["thinning", "keep_frac"]].copy()
    mo = t[["thinning", "keep_frac"]].copy()
    for c in cols:
        cv[head[c]] = [fmt[c].format(mean.loc[i, c]) + ("" if pd.isna(std.loc[i, c]) else f" (± {100 * std.loc[i, c] / mean.loc[i, c]:.3f}%)") for i in idx]
        mo[head[c]] = [fmt[c].format(mean.loc[i, c]) for i in idx]
    tables[f"{name} (std %)"] = cv
    tables[f"{name} (mean)"] = mo

notes = {"": "Mean ± std", " (std %)": "Mean (± std as % of the mean)", " (mean)": "Mean"}
note = ("Mean ± std over the thinned data sets of all replicates (one per thinning seed). keep_frac is the nominal "
        "fraction of the train+valid pool kept. MD, AIU, AII and Item Gini are computed on the training set "
        "(denominators: all users/items of the base data set).")
with pd.ExcelWriter(OUT / "thinning_stats_mean.xlsx", engine="openpyxl") as xw:
    for name, t in tables.items():
        t.to_excel(xw, sheet_name=name, index=False)
        ws = xw.sheets[name]
        kind = next(k for k in (" (std %)", " (mean)", "") if name.endswith(k))
        ws.cell(row=len(t) + 3, column=1, value=note.replace("Mean ± std", notes[kind], 1))
        for c in ws.columns:
            ws.column_dimensions[c[0].column_letter].width = max(len(str(x.value or "")) for x in c[:len(t) + 1]) + 2
    df.to_excel(xw, sheet_name="per_run", index=False)

from docx import Document
from docx.shared import Pt
doc = Document()
for name, t in tables.items():
    kind = next(k for k in (" (std %)", " (mean)", "") if name.endswith(k))
    doc.add_paragraph(f"Thinning statistics of the training data - {name.removesuffix(kind)} "
                      f"({notes[kind].lower()} over the replicates)").runs[0].bold = True
    tb = doc.add_table(rows=1, cols=len(t.columns)); tb.style = "Table Grid"
    for j, c in enumerate(t.columns):
        tb.rows[0].cells[j].text = c; tb.rows[0].cells[j].paragraphs[0].runs[0].bold = True
    for _, r in t.iterrows():
        cells = tb.add_row().cells
        for j, v in enumerate(r):
            cells[j].text = str(v); cells[j].paragraphs[0].runs[0].font.size = Pt(8)
    doc.add_paragraph(note.replace("Mean ± std", notes[kind], 1)).runs[0].italic = True
doc.save(OUT / "thinning_stats_mean.docx")
print("\nwritten: results/_summary/thinning_stats_mean.xlsx / .docx")
