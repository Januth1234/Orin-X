# Orin X – Trilingual corpus pipeline

Build unified Sinhala / Tamil / English corpora for fine-tuning (e.g. Phi-4 14B). Pipeline: **extract MADLAD → normalize → merge & deduplicate**. No scrapers run in this workflow (run those locally if needed).

## Push to GitHub

- Repo is ready to push. Large data and outputs are ignored via `.gitignore` (`corpora/`, `output/`, `*.parquet`, scraper caches).
- Only code and small config are committed; datasets live in Kaggle Datasets or local disk.

## Run on Kaggle (without filling storage)

1. **New Notebook** on Kaggle.
2. **Add datasets** (e.g. [MADLAD_CulturaX_cleaned](https://www.kaggle.com/datasets) or your copy; optional: add a dataset with `raw/sinhala_3M.txt`, `raw/tamil_3M.txt`).
3. **Clone this repo** or upload the `dataset_pipeline` folder and set the repo as the working directory.
4. **Set env** (in the notebook or “Settings” → “Environment”):
   - `DATA_DIR=/kaggle/input/<your-madlad-dataset>/` (or where parquet + optional `raw/` live)
   - `OUTPUT_DIR=/kaggle/working`
   - `CLEANUP_WORK=1` to delete intermediate `work/` after merge (saves disk)
   - Optional: `SKIP_MADLAD=1` if you only have raw `.txt` and no parquet.
   - Optional: `LIMIT_SI=500000`, `LIMIT_TA=500000`, `LIMIT_EN=500000` to cap lines per language (saves disk).
5. **Install** (one cell):  
   `!pip install -r dataset_pipeline/requirements.txt`
6. **Run pipeline** (one cell):  
   `!python dataset_pipeline/run_pipeline.py`  
   Outputs: `unified_si.txt`, `unified_ta.txt`, `unified_en.txt` under `OUTPUT_DIR`.

Do **not** run the NIE or Sri Lanka scrapers on Kaggle; run them locally and, if needed, add their outputs to `DATA_DIR/raw/` or your Kaggle dataset.

## Pipeline steps (what runs)

| Step | Script | Purpose |
|------|--------|--------|
| 1 | `extract_madlad_to_txt.py` | Stream MADLAD parquet → per-language `.txt` (si/ta/en) |
| 2 | `normalize_txt.py` | NFC + whitespace norm, min/max length |
| 3 | `merge_dedup.py` | Merge per-language files, dedupe by line hash → `unified_<lang>.txt` |

Single entry point: **`dataset_pipeline/run_pipeline.py`** (uses `DATA_DIR`, `OUTPUT_DIR`, `WORK_DIR`).

## Layout (minimal for Kaggle)

```
dataset_pipeline/
  run_pipeline.py      # entry point
  extract_madlad_to_txt.py
  normalize_txt.py
  merge_dedup.py
nie_scraper/           # run locally only
sri_lanka_scraper/     # run locally only
```

Data stays out of the repo (`.gitignore`). On Kaggle, point `DATA_DIR` to input datasets and `OUTPUT_DIR` to `/kaggle/working`.

### Max storage savings on Kaggle

- **`CLEANUP_WORK=1`** – deletes `work/` (extracted + normalized) after merge; keeps only `unified_*.txt`.
- **Attach datasets** – use “Add data” so MADLAD and raw `.txt` live in `/kaggle/input/` (read-only); no copy to working disk.
- **`LIMIT_SI` / `LIMIT_TA` / `LIMIT_EN`** – cap unique lines per language (e.g. `500000`) to shrink output.
- **`SKIP_MADLAD=1`** – if you only have raw `.txt` in your dataset, skip MADLAD extraction entirely.
