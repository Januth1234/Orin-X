# Kaggle notebook – complete run

**Before you start:** In the notebook, go to **Add data** and attach **your dataset** (the one that has your text data).  
**Settings:** **Accelerator** → **GPU T4 x2**. For the **full pipeline with scrapers**, turn **Internet** **On**.

---

## Full pipeline: Scrape + your data + merge + fine-tune

Runs **NIE scraper** + **Sri Lanka scraper**, merges with **your data** and optional MADLAD, then fine-tunes Phi-4.

**Your dataset** must contain a **`raw/`** folder. Put your text files there using these names (pipeline expects them):

| Put your file as | Language |
|------------------|----------|
| `raw/sinhala_3M.txt` | Sinhala (or any Sinhala corpus) |
| `raw/tamil_3M.txt` | Tamil (or any Tamil corpus) |
| `raw/sinhala_sentences.txt` | Sinhala (synthetic / extra) |
| `raw/tamil_sentences.txt` | Tamil (synthetic / extra) |
| `raw/ud_sinhala_sentences.txt` | UD Sinhala (optional) |

Optional: **MADLAD** – add parquet files at the dataset root or under `data/*.parquet` or `MADLAD_CulturaX_cleaned/data/*.parquet`.

Scrapers will create `raw/nie_si.txt`, `raw/nie_ta.txt`, `raw/sri_lanka_si.txt`, etc. Everything is merged into `unified_si.txt`, `unified_ta.txt`, `unified_en.txt`.

---

### Cell 1 – Clone repo and run full pipeline (scrapers + your data → unified_*.txt)

```python
!git clone https://github.com/Januth1234/Orin-X.git
%cd Orin-X

import os
# Run scrapers (NIE + Sri Lanka) and merge with your data
os.environ["SKIP_SCRAPERS"] = "0"   # 0 = run scrapers (needs Internet; ~1–3 hours)
os.environ["SKIP_PIPELINE"] = "0"   # 0 = run merge/dedup
os.environ["CLEANUP_WORK"] = "1"    # free disk after merge

!python kaggle_run_all.py
```

**Note:** Scrapers need **Internet** enabled and take about 1–3 hours. Your dataset is copied from `/kaggle/input/...` to `/kaggle/working/data/` first; then scrapers add their output to `raw/`; then the pipeline merges all into `unified_*.txt`.

---

### Cell 2 – Fine-tune Phi-4 on the merged corpus

```python
DATA_PATH = "/kaggle/working/data"
OUTPUT_DIR = "/kaggle/working/phi4-vision-qlora"

!python run_finetune.py --data-path "$DATA_PATH" --output-dir "$OUTPUT_DIR" --max-samples 250000 --epochs 1
```

Done. Adapter and tokenizer are in **Output** → `phi4-vision-qlora/`.

---

### Optional: All in one cell (full pipeline + fine-tune)

Run scrapers, merge, and fine-tune in a single cell (same as above, back-to-back):

```python
!git clone https://github.com/Januth1234/Orin-X.git
%cd Orin-X

import os
os.environ["SKIP_SCRAPERS"] = "0"
os.environ["SKIP_PIPELINE"] = "0"
os.environ["CLEANUP_WORK"] = "1"
!python kaggle_run_all.py

DATA_PATH = "/kaggle/working/data"
OUTPUT_DIR = "/kaggle/working/phi4-vision-qlora"
!python run_finetune.py --data-path "$DATA_PATH" --output-dir "$OUTPUT_DIR" --max-samples 250000 --epochs 1
```

---

## Option A: Fine-tune only (you already have `unified_*.txt` in a dataset)

Use this when your Kaggle dataset already contains `unified_si.txt` and/or `unified_ta.txt`.

---

### Cell 1 – Clone repo and go to project

```python
!git clone https://github.com/Januth1234/Orin-X.git
%cd Orin-X
```

---

### Cell 2 – Run fine-tuning (one command)

**Edit `DATA_PATH`** to match your dataset path. In Kaggle, open your dataset’s page and copy the path shown (e.g. `/kaggle/input/datasets/januthnimnal/sinhala-and-tamil-random-sentences-for-data-train`).

```python
# Your dataset path (where unified_si.txt / unified_ta.txt live)
DATA_PATH = "/kaggle/input/datasets/januthnimnal/sinhala-and-tamil-random-sentences-for-data-train"
OUTPUT_DIR = "/kaggle/working/phi4-vision-qlora"

!python run_finetune.py --data-path "$DATA_PATH" --output-dir "$OUTPUT_DIR" --max-samples 250000 --epochs 1
```

When it finishes, the adapter and tokenizer are in **Output** → `phi4-vision-qlora/`. Download or add as a new dataset.

---

## Option B: Build unified from your data only (no scrapers), then fine-tune

Use this when your dataset already has `raw/` (and optionally MADLAD) and you **do not** want to run NIE or Sri Lanka scrapers. Pipeline merges your raw + MADLAD only.

---

### Cell 1 – Clone and run pipeline (no scrapers; merge your data → unified_*.txt)

```python
!git clone https://github.com/Januth1234/Orin-X.git
%cd Orin-X

import os
os.environ["SKIP_SCRAPERS"] = "1"   # Skip NIE + Sri Lanka scrapers
os.environ["SKIP_PIPELINE"] = "0"   # Run merge/dedup

!python kaggle_run_all.py
```

---

### Cell 2 – Fine-tune on the built corpus

```python
# Data is now under /kaggle/working/data/
DATA_PATH = "/kaggle/working/data"
OUTPUT_DIR = "/kaggle/working/phi4-vision-qlora"

!python run_finetune.py --data-path "$DATA_PATH" --output-dir "$OUTPUT_DIR" --max-samples 250000 --epochs 1
```

---

## All-in-one: fine-tune only (no clone; repo added as dataset)

If you added **Orin-X** as a Kaggle dataset and your **text dataset** is also attached:

---

### Cell 1 – Set paths and run

```python
import os
# Path to THIS repo (check "Add data" → your Orin-X dataset name; often /kaggle/input/orin-x or similar)
REPO = "/kaggle/input/orin-x"   # <-- change if your dataset name differs
# Path to folder that has unified_si.txt, unified_ta.txt
DATA_PATH = "/kaggle/input/datasets/januthnimnal/sinhala-and-tamil-random-sentences-for-data-train"
OUTPUT_DIR = "/kaggle/working/phi4-vision-qlora"

os.chdir(REPO)
!python run_finetune.py --data-path "$DATA_PATH" --output-dir "$OUTPUT_DIR" --max-samples 250000 --epochs 1
```

---

## Option C: Fine-tune on TPU (Google Cloud TPU VM)

If you have a **TPU VM** (e.g. v5e-8) with `unified_*.txt` available (e.g. copied from Kaggle or built elsewhere):

```bash
git clone https://github.com/Januth1234/Orin-X.git
cd Orin-X
export PJRT_DEVICE=TPU
python run_finetune_tpu.py --data-path /path/to/unified_txt --output-dir /path/out --max-samples 500000 --epochs 1
```

Uses **FSDP + bf16 + LoRA** (no 4-bit on TPU). See `run_finetune_tpu.py` and README.

---

## Quick reference – paths

| What | Typical path |
|------|-------------------------------|
| Your dataset (unified_*.txt) | `/kaggle/input/datasets/<your-username>/<dataset-name>/` |
| Repo (if added as data) | `/kaggle/input/<dataset-name>/` (e.g. `/kaggle/input/orin-x`) |
| Pipeline output (unified_*.txt) | `/kaggle/working/data/` |
| Saved adapter + tokenizer | `/kaggle/working/phi4-vision-qlora/` |

After the run, use **Save Version** → **Save & Run All (Commit)** so outputs are saved; then download from the **Output** tab or add as a new dataset.
