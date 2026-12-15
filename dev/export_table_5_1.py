import sys
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "performance"
MODELS = ["Random", "Pop", "ItemKNN", "VSM", "BPR", "NeuMF", "LightGCN", "SASRec", "TwoTower"]
r = pd.read_excel(ROOT / "results/_summary/performance_summary_mean.xlsx", "long_all_runs")
r = r[(r.strategy == "random") & r.cutoff.isin([20, 50]) & r.model.isin(MODELS)]
def lab(a): return f"{round(a)}"
aiu = r.groupby(["dataset", "keep_frac"]).AIU.mean().map(lab)
r["AIU_l"] = [aiu[(d, k)] for d, k in zip(r.dataset, r.keep_frac)]
g = r.groupby(["dataset", "AIU_l", "model", "cutoff"])[["nDCG", "Recall"]]
mean, std = g.mean(), g.std(ddof=1)
LV = ["2", "4", "9", "15", "24"]
COLS = [(ds, k, m) for ds in ("amazon", "hm") for k in (20, 50) for m in ("nDCG", "Recall")]
rows = []
for mdl in MODELS:
    for lv in LV:
        row = {"Algorithm": mdl, "AIU": lv}
        for ds, k, m in COLS:
            row[(ds, k, m)] = (mean.loc[(ds, lv, mdl, k), m], std.loc[(ds, lv, mdl, k), m])
        rows.append(row)
# paired t-test + Holm (same procedure as aggregate_runs.py, nDCG@20 there)
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))   # for aggregate_runs
import itertools, aggregate_runs as ar
RUNS = sorted(r.run.unique())
notsig, prow = {}, []
for (ds, lv, k), sub in r.groupby(["dataset", "AIU_l", "cutoff"]):
    for m in ("nDCG", "Recall"):
        piv = sub.pivot_table(index="model", columns="run", values=m, aggfunc="first").reindex(index=MODELS, columns=RUNS)
        means = piv.mean(axis=1); best = means.idxmax()
        pairs = list(itertools.combinations(MODELS, 2)) if len(RUNS) > 1 else []
        tests = [ar.paired_t(piv.loc[a].to_numpy(float), piv.loc[b].to_numpy(float)) for a, b in pairs]
        padj = ar.holm([t[1] for t in tests])
        for (a, b), (t, pr, n), pa in zip(pairs, tests, padj):
            prow.append({"dataset": ds, "AIU": lv, "metric": f"{m}@{k}", "model_a": a, "model_b": b,
                         "mean_a": means[a], "mean_b": means[b], "n_pairs": n, "t": t, "p_raw": pr, "p_holm": pa,
                         "significant": pa < ar.ALPHA})
            if best in (a, b):
                other = b if a == best else a
                notsig[(ds, lv, k, m, other)] = pa >= ar.ALPHA
# best / second best per AIU level and column
rank = {}
for lv in LV:
    for c in COLS:
        vals = sorted({rw[c][0] for rw in rows if rw["AIU"] == lv}, reverse=True)
        rank[(lv, c)] = (vals[0], vals[1])
def style(rw, c):
    b, s = rank[(rw["AIU"], c)]
    return "bold" if rw[c][0] == b else "underline" if rw[c][0] == s else ""
txt = lambda v: f"{v[0]:.4f}" if pd.isna(v[1]) else f"{v[0]:.4f} ± {v[1]:.4f}"
def cell_txt(rw, c):
    ds, k, m = c
    return txt(rw[c]) + (" †" if notsig.get((ds, rw["AIU"], k, m, rw["Algorithm"]), False) else "")
DS = {"amazon": "Amazon", "hm": "H&M"}
note = (f"Mean ± std over {len(RUNS)} replicate(s), one per thinning seed (random thinning; std and tests need at least 2). Bold: best algorithm at that AIU level "
        "(per column); underlined: second best. †: not significantly different from the best algorithm "
        "(paired t-test over the replicates, Holm correction over the 36 algorithm pairs, p >= 0.05). "
        "Full p-values: results/performance/ttest_holm_pvalues_table_5_1.xlsx.")
# xlsx
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment
wb = Workbook(); ws = wb.active; ws.title = "Table 5.1"
hdr = [["Algorithm", "AIU"] + [DS[d] for d, k, m in COLS],
       ["", ""] + [f"Top-{k}" for d, k, m in COLS],
       ["", ""] + [m for d, k, m in COLS]]
for i, h in enumerate(hdr, 1):
    for j, v in enumerate(h, 1):
        ws.cell(i, j, v).font = Font(bold=True); ws.cell(i, j).alignment = Alignment(horizontal="center")
for j0, span in ((3, 4), (7, 4)):
    ws.merge_cells(start_row=1, start_column=j0, end_row=1, end_column=j0 + span - 1)
for j0 in (3, 5, 7, 9):
    ws.merge_cells(start_row=2, start_column=j0, end_row=2, end_column=j0 + 1)
for i, rw in enumerate(rows, 4):
    ws.cell(i, 1, rw["Algorithm"] if rw["AIU"] == "2" else ""); ws.cell(i, 2, rw["AIU"])
    for j, c in enumerate(COLS, 3):
        cell = ws.cell(i, j, cell_txt(rw, c)); st = style(rw, c)
        cell.font = Font(bold=st == "bold", underline="single" if st == "underline" else None)
        cell.alignment = Alignment(horizontal="center")
ws.cell(len(rows) + 5, 1, note)
ws.column_dimensions["A"].width = 11
for j in range(3, 11): ws.column_dimensions[ws.cell(3, j).column_letter].width = 17
wb.save(OUT / "table_5_1_ndcg_recall.xlsx")
# docx
from docx import Document
from docx.shared import Pt
from docx.enum.section import WD_ORIENT
doc = Document(); sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE; sec.page_width, sec.page_height = sec.page_height, sec.page_width
doc.add_paragraph(f"Table 5.1. nDCG and Recall at different AIU sparsity levels (mean ± std over {len(RUNS)} replicate(s))").runs[0].bold = True
t = doc.add_table(rows=3, cols=10); t.style = "Table Grid"
for i, h in enumerate(hdr):
    for j, v in enumerate(h):
        t.cell(i, j).text = v
t.cell(0, 2).merge(t.cell(0, 5)).text = "Amazon"; t.cell(0, 6).merge(t.cell(0, 9)).text = "H&M"
for j0, k in ((2, 20), (4, 50), (6, 20), (8, 50)):
    t.cell(1, j0).merge(t.cell(1, j0 + 1)).text = f"Top-{k}"
t.cell(0, 0).merge(t.cell(2, 0)).text = "Algorithm"; t.cell(0, 1).merge(t.cell(2, 1)).text = "AIU"
for row in t.rows:
    for c in row.cells:
        for p in c.paragraphs:
            for run in p.runs: run.bold = True; run.font.size = Pt(8)
for rw in rows:
    cells = t.add_row().cells
    cells[0].text = rw["Algorithm"] if rw["AIU"] == "2" else ""; cells[1].text = rw["AIU"]
    for j, c in enumerate(COLS, 2):
        cells[j].text = cell_txt(rw, c); run = cells[j].paragraphs[0].runs[0]; st = style(rw, c)
        run.bold = st == "bold"; run.underline = st == "underline"
    for c in cells:
        for run in c.paragraphs[0].runs: run.font.size = Pt(7.5)
doc.add_paragraph(note).runs[0].italic = True
doc.save(OUT / "table_5_1_ndcg_recall.docx")
pd.DataFrame(prow).to_excel(OUT / "ttest_holm_pvalues_table_5_1.xlsx", index=False)
print("written: results/performance/table_5_1_ndcg_recall.xlsx / .docx, ttest_holm_pvalues_table_5_1.xlsx")
for rw in rows[:5] + rows[35:40]:
    print(rw["Algorithm"], rw["AIU"], " | ".join(cell_txt(rw, c) + ("*" if style(rw, c) == "bold" else "_" if style(rw, c) else "") for c in COLS).replace("±", "+-"))
