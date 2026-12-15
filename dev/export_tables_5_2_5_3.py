import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "performance"
SRC = ROOT / "results/_summary/performance_summary_mean.xlsx"
MODELS = ["Random", "Pop", "ItemKNN", "VSM", "BPR", "NeuMF", "LightGCN", "SASRec", "TwoTower"]
GROUPS = [("U1", "u1"), ("U2-5", "u2_5"), ("U6-10", "u6_10"), ("U11-20", "u11_20"), ("U21+", "u21plus"),
          ("Pop1", "pop1"), ("Pop2-5", "pop2_5"), ("Pop6-10", "pop6_10"), ("Pop11-20", "pop11_20"), ("Pop21+", "pop21plus")]
LV = ["2", "4", "9", "15", "24"]
runs = pd.read_excel(SRC, "long_all_runs")
meanf = pd.read_excel(SRC, "long_all_results")
sel = lambda d: d[(d.strategy == "random") & (d.cutoff == 20) & d.model.isin(MODELS)]
runs, meanf = sel(runs), sel(meanf)
# excluded (low-support, mean-share rule) per experiment x group, from the mean workbook
excl = meanf.drop_duplicates("experiment").set_index("experiment")
aiu = runs.groupby("experiment").AIU.mean().map(lambda a: f"{round(a)}")
runs = runs.assign(AIU_l=runs.experiment.map(aiu))
cols = [f"nDCG_{s}" for _, s in GROUPS]
g = runs.groupby(["dataset", "AIU_l", "model"])
mean, std = g[cols].mean(), g[cols].std(ddof=1)
exp_of = runs.drop_duplicates(["dataset", "AIU_l"]).set_index(["dataset", "AIU_l"]).experiment

# not significantly different from the best (paired t-test, Holm) -- from aggregate_runs.py
PV = ROOT / "results/performance/ttest_holm_pvalues.xlsx"
nsv = pd.concat([pd.read_excel(PV, "5.2_values"), pd.read_excel(PV, "5.3_values")])
NOTSIG = {(e, m, mdl): bool(v) for e, m, mdl, v in zip(nsv.experiment, nsv.metric, nsv.model, nsv.not_sig_vs_best)}

def build(ds):
    rows = []
    for mdl in MODELS:
        for lv in LV:
            row = {"Algorithm": mdl, "AIU": lv}
            e = exp_of[(ds, lv)]
            for label, s in GROUPS:
                ex = bool(excl.loc[e, f"low_support_{s}"])
                m, sd = mean.loc[(ds, lv, mdl), f"nDCG_{s}"], std.loc[(ds, lv, mdl), f"nDCG_{s}"]
                row[label] = None if ex or pd.isna(m) else (m, sd, NOTSIG.get((e, label, mdl), False))
            rows.append(row)
    rank = {}
    for lv in LV:
        for label, _ in GROUPS:
            vals = sorted({r[label][0] for r in rows if r["AIU"] == lv and r[label]}, reverse=True)
            rank[(lv, label)] = (vals[0] if vals else None, vals[1] if len(vals) > 1 else None)
    return rows, rank

def style(rank, r, label):
    if r[label] is None: return ""
    b, s = rank[(r["AIU"], label)]
    return "bold" if r[label][0] == b else "underline" if r[label][0] == s else ""
txt = lambda v: "N/A" if v is None else (f"{v[0]:.4f}" if pd.isna(v[1]) else f"{v[0]:.4f} ± {v[1]:.4f}") + (" †" if v[2] else "")
CAP = {"amazon": "Table 5.2. nDCG@20 per user group (U1 ... U21+) and item popularity group (Pop1 ... Pop21+), Amazon",
       "hm": "Table 5.3. nDCG@20 per user group (U1 ... U21+) and item popularity group (Pop1 ... Pop21+), H&M"}
NOTE = (f"Mean ± std over {runs.run.nunique()} replicate(s), one per thinning seed (random thinning; std and tests need at least 2). Bold: best algorithm at that AIU level (per column); "
        "underlined: second best. †: not significantly different from the best algorithm (paired t-test over "
        "the replicates, Holm correction over the 36 algorithm pairs, p >= 0.05). "
        "N/A: group ignored at this level (mean share of test users < 0.5%).")

from openpyxl import Workbook
from openpyxl.styles import Font, Alignment
from docx import Document
from docx.shared import Pt
from docx.enum.section import WD_ORIENT
wb = Workbook(); wb.remove(wb.active)
doc = Document(); sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE; sec.page_width, sec.page_height = sec.page_height, sec.page_width
for k, (ds, sheet) in enumerate((("amazon", "Table 5.2 Amazon"), ("hm", "Table 5.3 H&M"))):
    rows, rank = build(ds)
    # xlsx
    ws = wb.create_sheet(sheet)
    ws.cell(1, 1, CAP[ds]).font = Font(bold=True)
    h1 = ["Algorithm", "AIU", "User groups", "", "", "", "", "Item popularity groups", "", "", "", ""]
    h2 = ["", ""] + [l for l, _ in GROUPS]
    for j, v in enumerate(h1, 1): ws.cell(2, j, v).font = Font(bold=True)
    for j, v in enumerate(h2, 1): ws.cell(3, j, v).font = Font(bold=True)
    ws.merge_cells("C2:G2"); ws.merge_cells("H2:L2")
    for row in ws.iter_rows(min_row=2, max_row=3):
        for c in row: c.alignment = Alignment(horizontal="center")
    for i, r in enumerate(rows, 4):
        ws.cell(i, 1, r["Algorithm"] if r["AIU"] == "2" else ""); ws.cell(i, 2, r["AIU"])
        for j, (label, _) in enumerate(GROUPS, 3):
            c = ws.cell(i, j, txt(r[label])); st = style(rank, r, label)
            c.font = Font(bold=st == "bold", underline="single" if st == "underline" else None)
            c.alignment = Alignment(horizontal="center")
    ws.cell(len(rows) + 5, 1, NOTE)
    ws.column_dimensions["A"].width = 11
    for j in range(3, 13): ws.column_dimensions[ws.cell(3, j).column_letter].width = 17
    # docx
    if k: doc.add_page_break()
    doc.add_paragraph(CAP[ds]).runs[0].bold = True
    t = doc.add_table(rows=2, cols=12); t.style = "Table Grid"
    t.cell(0, 0).merge(t.cell(1, 0)).text = "Algorithm"; t.cell(0, 1).merge(t.cell(1, 1)).text = "AIU"
    t.cell(0, 2).merge(t.cell(0, 6)).text = "User groups"; t.cell(0, 7).merge(t.cell(0, 11)).text = "Item popularity groups"
    for j, (l, _) in enumerate(GROUPS, 2): t.cell(1, j).text = l
    for row in t.rows:
        for c in row.cells:
            for run in c.paragraphs[0].runs: run.bold = True; run.font.size = Pt(7)
    for r in rows:
        cells = t.add_row().cells
        cells[0].text = r["Algorithm"] if r["AIU"] == "2" else ""; cells[1].text = r["AIU"]
        for j, (label, _) in enumerate(GROUPS, 2):
            cells[j].text = txt(r[label]); st = style(rank, r, label)
            run = cells[j].paragraphs[0].runs[0]; run.bold = st == "bold"; run.underline = st == "underline"
        for c in cells:
            for run in c.paragraphs[0].runs: run.font.size = Pt(6.5)
    doc.add_paragraph(NOTE).runs[0].italic = True
    print(f"\n### {sheet}")
    for r in rows:
        if r["Algorithm"] in ("SASRec",):
            print(r["AIU"], " | ".join(txt(r[l]) + {"bold": "*", "underline": "_", "": ""}[style(rank, r, l)] for l, _ in GROUPS).replace("±", "+-").replace("†", "+"))
wb.save(OUT / "table_5_2_5_3_groups.xlsx"); doc.save(OUT / "table_5_2_5_3_groups.docx")
print("\nwritten: results/performance/table_5_2_5_3_groups.xlsx / .docx")
