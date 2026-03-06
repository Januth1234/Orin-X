# Data folder

All datasets and pipeline outputs live here.

## Structure (created by pipeline)

```
data/
  raw/                    # Input text files (sinhala_3M.txt, tamil_3M.txt, nie_si.txt, etc.)
  MADLAD_CulturaX_cleaned/data/   # MADLAD parquet (optional)
  UD_Sinhala-STB-master/  # UD Sinhala treebank (optional)
  work/                   # Intermediates (extracted, normalized) – deleted if CLEANUP_WORK=1
  unified_si.txt          # Final Sinhala corpus
  unified_ta.txt          # Final Tamil corpus
  unified_en.txt          # Final English corpus
```

## Usage

- Put your raw files in `data/raw/` (e.g. `sinhala_3M.txt`, `tamil_3M.txt`).
- Run `python dataset_pipeline/run_pipeline.py` – it uses `data/` by default.
- Outputs: `unified_si.txt`, `unified_ta.txt`, `unified_en.txt` in `data/`.
