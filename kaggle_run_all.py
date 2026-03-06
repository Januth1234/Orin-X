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


def main():
    print("=== Orin X – Full pipeline for Phi-4 14B ===\n")

    # 1) Copy input data to working (Kaggle input is read-only)
    for d in DATA_INPUT.iterdir():
        if d.is_dir():
            src_raw = d / "raw"
            if src_raw.exists():
                for f in src_raw.glob("*"):
                    if f.is_file():
                        dst = RAW / f.name
                        shutil.copy2(f, dst)
                        print(f"Copied {f.name} -> {RAW}")
            # MADLAD: copy parquet if present
            for sub in ("MADLAD_CulturaX_cleaned", "madlad"):
                src_mad = d / sub
                if src_mad.exists():
                    dst_mad = DATA_DIR / sub
                    if dst_mad.exists():
                        shutil.rmtree(dst_mad)
                    shutil.copytree(src_mad, dst_mad)
                    print(f"Copied {sub} -> {DATA_DIR}")
                    break
            # Also check data/ at root
            src_data = d / "data"
            if src_data.exists() and any(src_data.glob("*.parquet")):
                dst_data = DATA_DIR / "MADLAD_CulturaX_cleaned" / "data"
                dst_data.mkdir(parents=True, exist_ok=True)
                for f in src_data.glob("*.parquet"):
                    shutil.copy2(f, dst_data / f.name)
                print(f"Copied parquet from data/ -> {dst_data}")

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

    # 5) Run corpus pipeline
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
