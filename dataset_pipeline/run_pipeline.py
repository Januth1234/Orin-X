"""
Single entry point for corpus pipeline: extract MADLAD -> normalize -> merge & dedup.
Uses env vars so it works locally and on Kaggle without filling disk.

Env (optional):
  DATA_DIR   - root for inputs (MADLAD parquet, raw/*.txt). Default: data
  OUTPUT_DIR - final unified .txt and splits. Default: data
  WORK_DIR   - intermediates (extracted, normalized). Default: OUTPUT_DIR/work
  SKIP_MADLAD - set to 1 to skip MADLAD extraction
  CLEANUP_WORK - set to 1 to delete WORK_DIR after merge (saves Kaggle disk)
  LIMIT_SI, LIMIT_TA, LIMIT_EN - if set, cap unique lines per language (e.g. 500000)

Scrapers are not run; run those locally and add outputs to DATA_DIR if needed.
"""

import os
import sys
from pathlib import Path

# Run from repo root so dataset_pipeline is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset_pipeline.extract_madlad_to_txt import extract as madlad_extract
from dataset_pipeline.normalize_txt import normalize_file
from dataset_pipeline.merge_dedup import merge_dedup


def _dir(key: str, default: str) -> Path:
    return Path(os.environ.get(key, default)).resolve()


def _find_madlad_data(data_dir: Path) -> Path | None:
    for sub in ("MADLAD_CulturaX_cleaned/data", "madlad/data", "data"):
        p = data_dir / sub
        if p.exists() and any(p.glob("*.parquet")):
            return p
    return None


def main() -> None:
    data_dir = _dir("DATA_DIR", "data")
    output_dir = _dir("OUTPUT_DIR", "data")
    work_dir = _dir("WORK_DIR", str(output_dir / "work"))
    skip_madlad = os.environ.get("SKIP_MADLAD", "").strip() == "1"
    cleanup = os.environ.get("CLEANUP_WORK", "").strip() == "1"

    work_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = work_dir / "extracted"
    normalized_dir = work_dir / "normalized"
    normalized_dir.mkdir(parents=True, exist_ok=True)

    # 1) Extract MADLAD to work/extracted (if present)
    madlad_data = _find_madlad_data(data_dir)
    if madlad_data and not skip_madlad:
        print("Extracting MADLAD...")
        madlad_extract(
            data_dir=madlad_data,
            out_dir=extracted_dir,
            langs=["si", "ta", "en"],
            min_chars=40,
            max_chars=0,
            limit=None,
        )
    else:
        extracted_dir.mkdir(parents=True, exist_ok=True)

    # 2) Normalize: raw/*.txt and work/extracted/*.txt -> work/normalized
    raw_dir = data_dir / "raw"
    ud_dir = data_dir / "UD_Sinhala-STB-master" / "UD_Sinhala-STB-master"

    norm_specs: list[tuple[str, list[Path], int]] = [
        # Large 3M corpora (you provided)
        ("sinhala_3M.norm.txt", [raw_dir / "sinhala_3M.txt"], 2),
        ("tamil_3M.norm.txt", [raw_dir / "tamil_3M.txt"], 2),
        # Synthetic and UD Sinhala/Tamil (if you include them under DATA_DIR/raw or keep UD structure)
        (
            "synthetic_sinhala_1M.norm.txt",
            [raw_dir / "sinhala_sentences.txt", raw_dir / "synthetic_sinhala_1M.txt"],
            2,
        ),
        (
            "synthetic_tamil.norm.txt",
            [raw_dir / "tamil_sentences.txt", raw_dir / "synthetic_tamil.txt"],
            2,
        ),
        (
            "ud_sinhala.norm.txt",
            [raw_dir / "ud_sinhala_sentences.txt", ud_dir / "ud_sinhala_sentences.txt"],
            2,
        ),
        # MADLAD extracts (if present)
        ("madlad_si.norm.txt", [extracted_dir / "madlad_si.txt"], 40),
        ("madlad_ta.norm.txt", [extracted_dir / "madlad_ta.txt"], 40),
        ("madlad_en.norm.txt", [extracted_dir / "madlad_en.txt"], 40),
        # Scraper outputs (NIE, Sri Lanka) - from jsonl_to_text
        ("nie_si.norm.txt", [raw_dir / "nie_si.txt"], 2),
        ("nie_ta.norm.txt", [raw_dir / "nie_ta.txt"], 2),
        ("nie_en.norm.txt", [raw_dir / "nie_en.txt"], 2),
        ("sri_lanka_si.norm.txt", [raw_dir / "sri_lanka_si.txt"], 2),
        ("sri_lanka_ta.norm.txt", [raw_dir / "sri_lanka_ta.txt"], 2),
        ("sri_lanka_en.norm.txt", [raw_dir / "sri_lanka_en.txt"], 2),
    ]

    for name, candidates, min_ch in norm_specs:
        src = next((p for p in candidates if p.exists()), None)
        if not src:
            continue
        dst = normalized_dir / name
        print(f"Normalize {src} -> {dst}")
        normalize_file(src, dst, min_chars=min_ch, max_chars=0, limit=0)

    # 3) Merge & dedup per language -> OUTPUT_DIR/unified_<lang>.txt
    output_dir.mkdir(parents=True, exist_ok=True)
    lang_sources = {
        "si": [
            normalized_dir / "synthetic_sinhala_1M.norm.txt",
            normalized_dir / "ud_sinhala.norm.txt",
            normalized_dir / "sinhala_3M.norm.txt",
            normalized_dir / "madlad_si.norm.txt",
            normalized_dir / "nie_si.norm.txt",
            normalized_dir / "sri_lanka_si.norm.txt",
        ],
        "ta": [
            normalized_dir / "synthetic_tamil.norm.txt",
            normalized_dir / "tamil_3M.norm.txt",
            normalized_dir / "madlad_ta.norm.txt",
            normalized_dir / "nie_ta.norm.txt",
            normalized_dir / "sri_lanka_ta.norm.txt",
        ],
        "en": [
            normalized_dir / "madlad_en.norm.txt",
            normalized_dir / "nie_en.norm.txt",
            normalized_dir / "sri_lanka_en.norm.txt",
        ],
    }
    limit_env = os.environ.get
    for lang, paths in lang_sources.items():
        existing = [p for p in paths if p.exists()]
        if not existing:
            continue
        out_file = output_dir / f"unified_{lang}.txt"
        cap = int(limit_env(f"LIMIT_{lang.upper()}", "0") or "0")
        print(f"Merge & dedup {lang} -> {out_file}" + (f" (limit={cap})" if cap else ""))
        total, unique = merge_dedup(existing, out_file, min_chars=2, limit=cap)
        print(f"  {lang}: total={total} unique={unique}")

    if cleanup and work_dir.exists():
        import shutil
        shutil.rmtree(work_dir)
        print("Cleaned up work dir.")

    print("Done. Outputs in", output_dir)


if __name__ == "__main__":
    main()
