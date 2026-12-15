# recsys-pipeline

Pipeline for studying how **data sparsity** affects the quality of recommender systems.

Each experiment is run on N independent *replicates*. A replicate is one thinned copy of the data
set, identified by its thinning seed `S`. Results are reported as the **mean over replicates**,
with paired t-tests (Holm-corrected) between models.

```
raw data -> dedup -> k-core -> temporal train/valid/test split -> thinning (seed S)
         -> train + evaluate 9 models                      (evaluation, once per seed)
         -> mean over replicates, t-tests, Borda, charts   (result analysis, over all seeds)
```

Models: Random, Pop, ItemKNN, VSM, BPR, NeuMF, LightGCN, SASRec, TwoTower
(trained with RecBole, Elliot and LibRecommender; all evaluated by the same RecBole evaluation code).

---

## Repository layout

```
src/                                preprocessing library (k-core, split, thinning, metrics, paths)
scripts/                            data preparation and training
  preprocess.py                       dedup -> k-core -> split -> thinning, one output folder per seed
  build_vsm_item_attributes.py        item features for VSM (once per data set)
  build_two_tower_item_embeddings.py  item content embeddings for TwoTower (once per data set)
  recbole_prepare_data.py             processed CSVs -> RecBole atomic files
  recbole_run.py                      train RecBole models (Random, Pop, ItemKNN, BPR, NeuMF, LightGCN, SASRec)
  generate_elliot_configs.py          Elliot configs (VSM)
  run_elliot.py                       train Elliot models
  run_two_tower.py                    train TwoTower (LibRecommender)
  analysis/                         result analysis, over the replicates
    aggregate_runs.py                 mean, std, paired t-tests, Tables 5.1-5.3
    build_performance_summary.py      per-replicate summary (called by aggregate_runs.py)
    compute_borda_count.py            Borda count on the mean results
    plot_performance_charts.py        charts
configs/recbole/                    RecBole model configs
dev/                                optional scripts that format thesis tables (xlsx / docx)
external/                           Elliot, RecBole and LibRecommender sources
                                    (external/recbole/run_evaluation.py is the unified evaluation)
docs/                               result tables (mean over 5 replicates, thinning seeds 2020-2024)
data/raw/                           raw data (not committed)
```

Everything a replicate produces lives in a folder named after its seed:

```
data/processed/seed<S>/        thinned data sets (train/valid/test .csv and .tsv)
data/recbole/seed<S>/          the same data in RecBole format
data/reports/seed<S>/          sparsity summaries
results/runs/seed<S>/          model outputs and evaluation files
```

---

## Setup

```bash
pip install -r requirements.txt
pip install -e external/elliot/ --no-deps
```

Raw data is not committed because of its size. Download it from
https://drive.google.com/drive/folders/15D99fn2hSeKwfRGJWadF9hDNB4DaRqrb and place:

```
data/raw/hm.csv            data/raw/metadata_hm.csv
data/raw/amazon.parquet    data/raw/metadata_amazon.csv
```

On Windows, allow script execution once:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

## 1. Generate the replicates

`--seed` takes one or more thinning seeds. One replicate is written per seed; the k-core and the
split do not depend on the seed and are computed once.

```bash
python scripts/preprocess.py --dataset hm     --seed 2020 2021 2022 2023 2024
python scripts/preprocess.py --dataset amazon --seed 2020 2021 2022 2023 2024
```

Use any number of seeds, from one to as many as you like. To add a replicate later, run the same
command with the new seed. Optional: `--k <n>` or `--k-user <n> --k-item <n>` override the k-core
thresholds of the data set preset (edit the presets at the top of `scripts/preprocess.py`).

Content features, once per data set (independent of the seed):

```bash
python scripts/build_vsm_item_attributes.py --metadata-path data/raw/metadata_hm.csv \
    --global-output data/processed/hm_item_attributes.tsv --dataset hm
python scripts/build_vsm_item_attributes.py --metadata-path data/raw/metadata_amazon.csv \
    --global-output data/processed/amazon_item_attributes.tsv --dataset amazon

python scripts/build_two_tower_item_embeddings.py --dataset hm
python scripts/build_two_tower_item_embeddings.py --dataset amazon
```

## 2. Train and evaluate the models, for each seed `S`

This is the *evaluation* stage: it turns one replicate into per-model metric files under
`results/runs/seed<S>/`. The training seed is derived from `S` automatically, so the replicates are
independent in both the data and the model initialisation.

Run the commands from the repository root with `PYTHONPATH` set to the repository root
(`export PYTHONPATH=.`, PowerShell: `$env:PYTHONPATH="."`). TwoTower also needs the bundled
LibRecommender on the path: `export PYTHONPATH=.:external/librecommender`. If TensorFlow >= 2.16
complains about Keras, set `TF_USE_LEGACY_KERAS=1` (and `pip install tf-keras`) for the Elliot VSM and
TwoTower steps.

```bash
S=2020

# RecBole models: Random, Pop, ItemKNN, BPR, NeuMF, LightGCN, SASRec
python scripts/recbole_prepare_data.py --seed $S --all --overwrite
python scripts/recbole_run.py --seed $S --all --model all --overwrite
python external/recbole/run_evaluation.py --seed $S --all --overwrite

# VSM (Elliot)
python scripts/generate_elliot_configs.py --seed $S --model VSM
python scripts/run_elliot.py --seed $S --filter _vsm
python external/recbole/run_evaluation.py --seed $S --all --model VSM --overwrite

# TwoTower (LibRecommender)
python scripts/run_two_tower.py --seed $S --all --overwrite --noprogressbar
python external/recbole/run_evaluation.py --seed $S --all --model TwoTower --overwrite
```

Useful flags: `--filter <text>` (only data sets whose name contains the text), `--dataset <name>`
(a single data set), `--dry-run` (`run_elliot.py`).

## 3. Result analysis

Everything below reads the evaluation files of the replicates and lives in `scripts/analysis/`.

### Aggregate

```bash
python scripts/analysis/aggregate_runs.py                        # every seed found in results/runs/
python scripts/analysis/aggregate_runs.py --seed 2020 2021 2022  # or a chosen subset
```

| replicates | what you get |
|---|---|
| N = 1 | mean (= the single result), best model per level, Borda count, charts. Standard deviation and significance are **not available** and left empty. |
| N >= 2 | additionally the sample standard deviation, the paired t-tests with Holm correction and the "not significantly different from the best" marks. |

Before aggregating, the script stops and lists what is missing if any (sparsity level, model) has no
overall nDCG@20 in some replicate, so means are never taken over different sets of seeds. A group
metric that is empty because the group has no test users is a valid "not available" and is not an
error. A seed given twice is counted once.

Outputs: `results/_summary/performance_summary_mean.xlsx` (input of Borda and charts),
`results/performance/ttest_holm_pvalues.xlsx` and Tables 5.1-5.3
(`results/performance/tables_5_1_to_5_3.xlsx` / `.docx`).

### Borda count, charts, tables

```bash
python scripts/analysis/compute_borda_count.py
python scripts/analysis/plot_performance_charts.py
```

Charts are written to `results/figures/performance_charts_mean/`. The performance charts use the mean
results; the group-distribution charts (items per popularity group, users per activity group of the
training data) are averaged over the same replicates, which are recorded in
`chart_generation_log.txt`.

The pipeline does not need anything in `dev/`. Those scripts only reformat the results into the
thesis table layout (xlsx / docx in `results/performance/`): `export_table_5_1.py`,
`export_tables_5_2_5_3.py`, `export_borda_tables.py`, `export_thinning_stats.py`; and
`export_significance_tests.py` (after `export_table_5_1.py`, at least two replicates) writes
`docs/paired_ttest_results.xlsx`. Run them from the repository root, e.g. `python dev/export_borda_tables.py`.

---

## Statistics

For every sparsity level and metric (overall nDCG@20, nDCG@20 per user group, nDCG@20 per item
popularity group) the replicates give a **mean** and a sample **standard deviation** per model. All 36
model pairs are compared with a **paired t-test** (pairs = replicates, matched by seed) and the
p-values are **Holm-corrected** within each sparsity level and metric. A model is marked with a dagger
when it is not significantly different from the best model (p >= 0.05). Groups with fewer than 0.5%
of the test users at a level (averaged over the replicates, random thinning only) are excluded.

**Borda count** ranks the 9 models in every ballot (dataset x sparsity level, or dataset x level x
group) by the mean nDCG@20; a model's score is 9 minus its average rank, so ties share the average
rank. The final score averages the two data sets (and, for the group analyses, the sparsity levels).
It is computed on the mean results, not per replicate.
