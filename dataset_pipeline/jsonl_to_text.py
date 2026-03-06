"""
Utility: flatten JSONL instruction datasets (e.g. NIE / Sri Lanka scrapers)
into per-language plain-text files, one line per `output`.

This does NOT run any scrapers; it just reads existing JSONL.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def jsonl_to_text(
    src: Path,
    out_dir: Path,
    text_field: str = "output",
    lang_field: str = "lang",
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    writers: dict[str, any] = {}
    counts: dict[str, int] = defaultdict(int)

    try:
        with src.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                text = obj.get(text_field) or ""
                lang = str(obj.get(lang_field) or "").strip()
                if not text or not lang:
                    continue
                if lang not in writers:
                    out_path = out_dir / f"{src.stem}_{lang}.txt"
                    writers[lang] = out_path.open("w", encoding="utf-8", newline="\n")
                writers[lang].write(text.replace("\r\n", "\n").replace("\r", "\n").strip() + "\n")
                counts[lang] += 1
    finally:
        for w in writers.values():
            w.close()
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Flatten JSONL into per-language text files.")
    ap.add_argument("--in", dest="inp", required=True, help="Input JSONL path")
    ap.add_argument(
        "--out-dir",
        default="corpora/jsonl_text",
        help="Output directory for per-language .txt files",
    )
    ap.add_argument("--text-field", default="output")
    ap.add_argument("--lang-field", default="lang")
    args = ap.parse_args()

    src = Path(args.inp)
    out_dir = Path(args.out_dir)
    if not src.exists():
        raise SystemExit(f"Input JSONL not found: {src}")
    counts = jsonl_to_text(src, out_dir, text_field=args.text_field, lang_field=args.lang_field)
    for lang, n in sorted(counts.items()):
        print(lang, n)


if __name__ == "__main__":
    main()

