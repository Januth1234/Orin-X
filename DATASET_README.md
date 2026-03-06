### Orin X Unified Corpus & SFT Dataset

This README documents how the Sinhala / Tamil / English corpora and instruction-tuning data are built for fine-tuning (e.g. Phi‑4 14B) while staying within disk limits and keeping the pipeline Kaggle‑friendly.

#### Sources

- **Synthetic Sinhala / Tamil**
  - `raw/sinhala_sentences.txt`, `raw/tamil_sentences.txt` (or `synthetic_sinhala_1M.txt`, `synthetic_tamil.txt`).
- **3M corpora you provided**
  - `raw/sinhala_3M.txt`, `raw/tamil_3M.txt`.
- **UD Sinhala Treebank**
  - `UD_Sinhala-STB-master/UD_Sinhala-STB-master/si_stb-ud-test.conllu` → `ud_sinhala_sentences.txt` (sentences only).
- **MADLAD_CulturaX_cleaned (CulturaX / MADLAD)**
  - Parquet files under `MADLAD_CulturaX_cleaned/data` with columns: `text`, `lang`, `src`.
- **NIE scraper (optional, run locally)**
  - `nie_scraper/output/nie_dataset.jsonl` – education Q/A in si/ta/en.
- **Sri Lanka multi-source scraper (optional, run locally)**
  - `sri_lanka_scraper/output/sri_lanka_dataset.jsonl` – news / gov / wiki Q/A in si/ta/en.

> Note: Scrapers are **not** run inside the Kaggle workflow. Run them locally and package their JSONL outputs into a Kaggle Dataset if you want them included.

#### Processing steps (code under `dataset_pipeline/`)

1. **MADLAD extract → text**
   - `extract_madlad_to_txt.py`
   - Reads all Parquet shards from `DATA_DIR/MADLAD_CulturaX_cleaned/data`.
   - Filters by `lang` (`si`, `ta`, `en`) and writes:
     - `work/extracted/madlad_si.txt`
     - `work/extracted/madlad_ta.txt`
     - `work/extracted/madlad_en.txt`

2. **Normalization (Unicode + whitespace, length filters)**
   - `normalize_txt.py`
   - Called from `run_pipeline.py` for:
     - `raw/sinhala_3M.txt` → `work/normalized/sinhala_3M.norm.txt`
     - `raw/tamil_3M.txt` → `work/normalized/tamil_3M.norm.txt`
     - `raw/sinhala_sentences.txt` or `raw/synthetic_sinhala_1M.txt` → `synthetic_sinhala_1M.norm.txt`
     - `raw/tamil_sentences.txt` or `raw/synthetic_tamil.txt` → `synthetic_tamil.norm.txt`
     - `raw/ud_sinhala_sentences.txt` (or UD folder) → `ud_sinhala.norm.txt`
     - `work/extracted/madlad_*.txt` → `madlad_*.norm.txt` (if MADLAD is enabled).

3. **Merge & deduplicate per language**
   - `merge_dedup.py`
   - Used by `run_pipeline.py` to build:
     - `OUTPUT_DIR/unified_si.txt` from:
       - `synthetic_sinhala_1M.norm.txt`, `ud_sinhala.norm.txt`, `sinhala_3M.norm.txt`, `madlad_si.norm.txt` (if present).
     - `OUTPUT_DIR/unified_ta.txt` from:
       - `synthetic_tamil.norm.txt`, `tamil_3M.norm.txt`, `madlad_ta.norm.txt` (if present).
     - `OUTPUT_DIR/unified_en.txt` from:
       - `madlad_en.norm.txt` (if present).
   - Deduplication is by SHA‑256 hash of each normalized line.

4. **JSONL → plain text (for NIE / Sri Lanka)**
   - `jsonl_to_text.py`
   - Given `nie_dataset.jsonl` or `sri_lanka_dataset.jsonl`, writes per‑language `.txt` based on the `output` field:
     - e.g. `corpora/jsonl_text/nie_dataset_si.txt`, `nie_dataset_ta.txt`, `sri_lanka_dataset_en.txt`, etc.
   - These can optionally be folded into `unified_*.txt` via `merge_dedup.py` if you include them in `DATA_DIR`.

5. **Train / val / test splits**
   - `make_splits.py`
   - Streaming, no need to load everything into RAM.
   - Example:
     - `python dataset_pipeline/make_splits.py --in corpora/out/unified_si.txt --train 0.98 --val 0.01 --test 0.01`
     - Produces `unified_si_train.txt`, `unified_si_val.txt`, `unified_si_test.txt` alongside the original file.
   - Works the same for JSONL (`sft_multilingual.jsonl`) if you create it.

#### Running on Kaggle (summary)

- Mount your Kaggle Dataset(s) such that:
  - `DATA_DIR` (env) points to the root containing:
    - `MADLAD_CulturaX_cleaned/data/*.parquet` (optional if `SKIP_MADLAD=1`).
    - `raw/sinhala_3M.txt`, `raw/tamil_3M.txt`, and any other `.txt` sources you want.
- Set env:
  - `DATA_DIR=/kaggle/input/<your-dataset-root>`
  - `OUTPUT_DIR=/kaggle/working`
  - `CLEANUP_WORK=1` (to delete intermediates under `OUTPUT_DIR/work` after merge)
  - Optionally `SKIP_MADLAD=1` to skip parquet extraction.
- Install and run:
  - `!pip install -r dataset_pipeline/requirements.txt`
  - `!python dataset_pipeline/run_pipeline.py`

#### Licensing notes (high level)

- **UD Sinhala STB** – CC BY‑SA 4.0 (share‑alike; attribution required).
- **MADLAD_CulturaX_cleaned** – follows CulturaX / MADLAD licensing; check Hugging Face card for details and commercial terms.
- **Synthetic corpora / 3M corpora / scraper outputs** – your own or third‑party content; you are responsible for ensuring you have the right to use and redistribute them for training.

Before releasing any derived models or datasets, verify each upstream dataset’s license (and website terms of service for scraped content) for commercial use and sharing requirements.

