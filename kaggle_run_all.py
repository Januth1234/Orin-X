"""
Full Kaggle pipeline: run ALL scrapers + corpus pipeline.
Target model: Phi-4 14B (Microsoft).

Run this in a Kaggle Notebook. First clone the repo, then run this script.
Add datasets (optional): MADLAD, or your dataset with raw/sinhala_3M.txt, etc.

Output: data/unified_si.txt, unified_ta.txt, unified_en.txt (under /kaggle/working/data on Kaggle)
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

# Paths: repo root (after git clone Orin-X)
REPO = Path(__file__).resolve().parent
if not (REPO / "dataset_pipeline" / "run_pipeline.py").exists():
    REPO = Path("/kaggle/working/Orin-X")
WORK = Path(os.environ.get("OUTPUT_DIR", "/kaggle/working"))
DATA_DIR = WORK / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW = DATA_DIR / "raw"
RAW.mkdir(parents=True, exist_ok=True)
DATA_INPUT = Path("/kaggle/input")


def run(cmd: list[str], cwd: Path | None = None) -> int:
    return subprocess.run(cmd, cwd=cwd or REPO).returncode


def _find_dataset_roots() -> list[Path]:
    """Find dataset folders under /kaggle/input (handles nested paths like datasets/januthnimnal/...)."""
    roots = []
    for p in DATA_INPUT.rglob("*.parquet"):
        parent = p.parent
        if parent not in roots:
            roots.append(parent)
    # If no parquet, use top-level input dirs
    if not roots:
        for d in DATA_INPUT.iterdir():
            if d.is_dir():
                roots.append(d)
    return roots


def main():
    print("=== Orin X – Full pipeline for Phi-4 14B ===\n")

    # 1) Copy input data to working (Kaggle input is read-only)
    # Handles nested paths like /kaggle/input/datasets/januthnimnal/sinhala-and-tamil-.../
    found_roots = _find_dataset_roots()
    if not found_roots:
        for d in DATA_INPUT.iterdir():
            if d.is_dir():
                found_roots.append(d)
                break

    for d in found_roots:
        # raw/ folder
        src_raw = d / "raw"
        if src_raw.exists():
            for f in src_raw.glob("*"):
                if f.is_file():
                    shutil.copy2(f, RAW / f.name)
                    print(f"Copied {f.name} -> raw/")
        # Parquet at root (e.g. sinhala-and-tamil-.../train-*.parquet)
        parquets = list(d.glob("*.parquet"))
        if parquets:
            dst_data = DATA_DIR / "MADLAD_CulturaX_cleaned" / "data"
            dst_data.mkdir(parents=True, exist_ok=True)
            for f in parquets:
                shutil.copy2(f, dst_data / f.name)
            print(f"Copied {len(parquets)} parquet files -> MADLAD_CulturaX_cleaned/data/")
        # unified_*.txt at root (pre-built outputs - copy to data/)
        for name in ("unified_si.txt", "unified_ta.txt", "unified_en.txt"):
            src = d / name
            if src.exists():
                shutil.copy2(src, DATA_DIR / name)
                print(f"Copied {name} -> data/")
        # MADLAD in subdir
        for sub in ("MADLAD_CulturaX_cleaned", "madlad"):
            src_mad = d / sub
            if src_mad.exists():
                dst_mad = DATA_DIR / sub
                if dst_mad.exists():
                    shutil.rmtree(dst_mad)
                shutil.copytree(src_mad, dst_mad)
                print(f"Copied {sub}/ -> data/")
                break
        # data/ subdir with parquet
        src_data = d / "data"
        if src_data.exists() and any(src_data.glob("*.parquet")):
            dst_data = DATA_DIR / "MADLAD_CulturaX_cleaned" / "data"
            dst_data.mkdir(parents=True, exist_ok=True)
            for f in src_data.glob("*.parquet"):
                shutil.copy2(f, dst_data / f.name)
            print(f"Copied parquet from data/ -> MADLAD_CulturaX_cleaned/data/")

    # If SKIP_PIPELINE=1 and we have pre-built unified_*.txt, we're done
    skip_pipeline = os.environ.get("SKIP_PIPELINE", "").strip() == "1"
    skip_scrapers = os.environ.get("SKIP_SCRAPERS", "").strip() == "1"
    has_unified = (DATA_DIR / "unified_si.txt").exists() or (DATA_DIR / "unified_ta.txt").exists()
    if skip_pipeline and has_unified:
        print("\n=== Using pre-built unified_*.txt from dataset (SKIP_PIPELINE=1) ===")
        print("Outputs in data/: unified_si.txt, unified_ta.txt, unified_en.txt")
        return

    # 2) Install deps
    print("\n--- Installing dependencies ---")
    run([sys.executable, "-m", "pip", "install", "-q", "pyarrow", "requests", "beautifulsoup4", "PyMuPDF"])
    run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "dataset_pipeline" / "requirements.txt")])
    run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "nie_scraper" / "requirements.txt")])
    run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "sri_lanka_scraper" / "requirements.txt")])

    # 3) Run NIE scraper
    print("\n--- NIE scraper (nie.lk PDFs) ---")
    rc = run([sys.executable, "nie_edu_scraper.py", "--fetch"], cwd=REPO / "nie_scraper")
    if rc != 0:
        print("NIE scraper had errors (check PyMuPDF). Continuing...")
    nie_jsonl = REPO / "nie_scraper" / "output" / "nie_dataset.jsonl"
    if nie_jsonl.exists():
        run([
            sys.executable, "jsonl_to_text.py",
            "--in", str(nie_jsonl),
            "--out-dir", str(RAW),
            "--out-prefix", "nie",
        ], cwd=REPO / "dataset_pipeline")
        print("Extracted NIE text -> raw/nie_si.txt, nie_ta.txt, nie_en.txt")

    # 4) Run Sri Lanka multi-source scraper
    print("\n--- Sri Lanka scraper (100+ sources) ---")
    rc = run([sys.executable, "scraper.py", "--fetch"], cwd=REPO / "sri_lanka_scraper")
    if rc != 0:
        print("Sri Lanka scraper had errors. Continuing...")
    sl_jsonl = REPO / "sri_lanka_scraper" / "output" / "sri_lanka_dataset.jsonl"
    if sl_jsonl.exists():
        run([
            sys.executable, "jsonl_to_text.py",
            "--in", str(sl_jsonl),
            "--out-dir", str(RAW),
            "--out-prefix", "sri_lanka",
        ], cwd=REPO / "dataset_pipeline")
        print("Extracted Sri Lanka text -> raw/sri_lanka_si.txt, ...")

    # 5) Run corpus pipeline (skip if SKIP_PIPELINE=1, e.g. when using pre-built unified_*.txt)
    if os.environ.get("SKIP_PIPELINE", "").strip() == "1":
        print("\n--- Skipping pipeline (SKIP_PIPELINE=1). Using pre-built unified_*.txt from dataset. ---")
    else:
        print("\n--- Corpus pipeline (extract MADLAD, normalize, merge, dedup) ---")
        env = os.environ.copy()
        env["DATA_DIR"] = str(DATA_DIR)
        env["OUTPUT_DIR"] = str(DATA_DIR)
        env["CLEANUP_WORK"] = "1"
        subprocess.run(
            [sys.executable, "run_pipeline.py"],
            cwd=REPO / "dataset_pipeline",
            env=env,
        )

    print("\n=== Done. Outputs in data/: unified_si.txt, unified_ta.txt, unified_en.txt ===")
    print("Next: fine-tune Phi-4 14B on these corpora.")


if __name__ == "__main__":
    main()
