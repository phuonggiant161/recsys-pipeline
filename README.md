# recsys-pipeline

Pipeline for studying how **data sparsity** affects the quality of recommender systems.

Each experiment is run on N independent *replicates*. A replicate is one thinned copy of the data
set, identified by its thinning seed `S`. Results are reported as the **mean over replicates**,
with paired t-tests (Holm-corrected) between models.

```
raw data -> dedup -> k-core -> temporal train/valid/test split -> thinning (seed S)
         -> train + evaluate 9 models -> mean over replicates + paired t-tests -> tables, charts, Borda count
```

Models: Random, Pop, ItemKNN, VSM, BPR, NeuMF, LightGCN, SASRec, TwoTower
(trained with RecBole, Elliot and LibRecommender; all evaluated by the same RecBole evaluation code).

---

## Repository layout

```
preprocess.py                  dedup -> k-core -> split -> thinning, one output folder per seed
src/                           preprocessing library (k-core, split, thinning, metrics, paths)
scripts/
  build_vsm_item_attributes.py      item features for VSM (once per data set)
  build_two_tower_item_embeddings.py item content embeddings for TwoTower (once per data set)
  recbole_prepare_data.py           processed CSVs -> RecBole atomic files
  recbole_run.py                    train RecBole models (Random, Pop, ItemKNN, BPR, NeuMF, LightGCN, SASRec)
  generate_elliot_configs.py        Elliot configs (VSM)
  run_elliot.py                     train Elliot models
  run_two_tower.py                  train TwoTower (LibRecommender)
  aggregate_runs.py                 mean over replicates, paired t-tests, Tables 5.1-5.3
  compute_borda_count.py            Borda count on the mean results
  plot_performance_charts.py        charts
  export_*.py                       thesis-style tables (xlsx / docx)
configs/recbole/               RecBole model configs
external/                      Elliot, RecBole and LibRecommender sources
docs/                          result tables (mean over 5 replicates, thinning seeds 2020-2024)
data/raw/                      raw data (not committed)
```

Everything a replicate produces lives in a folder named after its seed:

```
data/processed/seed<S>/        thinned data sets (train/valid/test .csv and .tsv)
data/recbole/seed<S>/          the same data in RecBole format
data/reports/seed<S>/          sparsity summaries
results/runs/seed<S>/          model outputs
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

## Running the pipeline

### 1. Generate the replicates

`--seed` takes one or more thinning seeds. One replicate is written per seed; the k-core and the
split do not depend on the seed and are computed once.

```bash
python preprocess.py --dataset hm     --seed 2020 2021 2022 2023 2024
python preprocess.py --dataset amazon --seed 2020 2021 2022 2023 2024
```

Optional: `--k <n>` or `--k-user <n> --k-item <n>` override the k-core thresholds of the data set preset
(edit the presets at the top of `preprocess.py`).

Use any number of seeds: one replicate or ten. At least two are needed for the mean/t-test step.

### 2. Content features (once per data set, independent of the seed)

```bash
python scripts/build_vsm_item_attributes.py --metadata-path data/raw/metadata_hm.csv \
    --global-output data/processed/hm_item_attributes.tsv --dataset hm
python scripts/build_vsm_item_attributes.py --metadata-path data/raw/metadata_amazon.csv \
    --global-output data/processed/amazon_item_attributes.tsv --dataset amazon

python scripts/build_two_tower_item_embeddings.py --dataset hm
python scripts/build_two_tower_item_embeddings.py --dataset amazon
```

### 3. Train and evaluate the models, for each seed `S`

The training seed is derived from `S` automatically (the replicates are independent in both the data
and the model initialisation).

Run the commands from the repository root with `PYTHONPATH` set to the repository root
(`export PYTHONPATH=.`, PowerShell: `$env:PYTHONPATH="."`). TwoTower also needs the bundled LibRecommender
on the path: `export PYTHONPATH=.:external/librecommender`. If TensorFlow >= 2.16 complains about Keras,
set `TF_USE_LEGACY_KERAS=1` (and `pip install tf-keras`) for the Elliot VSM and TwoTower steps.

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

### 4. Aggregate over the replicates

```bash
python scripts/aggregate_runs.py                        # every seed found in results/runs/
python scripts/aggregate_runs.py --seed 2020 2021 2022  # or a chosen subset
```

Writes the mean summary (`results/_summary/performance_summary_mean.xlsx`), the paired t-test
p-values (`results/performance/ttest_holm_pvalues.xlsx`) and Tables 5.1-5.3
(`results/performance/tables_5_1_to_5_3.xlsx` / `.docx`).

### 5. Borda count and charts

```bash
python scripts/compute_borda_count.py
python scripts/plot_performance_charts.py
python scripts/export_borda_tables.py
```

Charts are written to `results/figures/performance_charts_mean/`.

---

## Statistics

For every sparsity level and metric (overall nDCG@20, nDCG@20 per user group, nDCG@20 per item
popularity group) the replicates give a mean and a standard deviation per model. All 36 model pairs
are compared with a paired t-test (pairs = replicates) and the p-values are Holm-corrected within each
sparsity level. A model is marked with a dagger when it is not significantly different from the best
model (p >= 0.05). Groups with fewer than 0.5% of the test users at a level are excluded.
