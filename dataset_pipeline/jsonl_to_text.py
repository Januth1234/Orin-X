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
    lang_map: dict[str, str] | None = None,
    out_prefix: str | None = None,
) -> dict[str, int]:
    """Flatten JSONL to per-language .txt. lang_map e.g. {"sinhala":"si","tamil":"ta","english":"en"}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    writers: dict[str, any] = {}
    counts: dict[str, int] = defaultdict(int)
    lang_map = lang_map or {}
    prefix = out_prefix or src.stem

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
                raw_lang = str(obj.get(lang_field) or "").strip().lower()
                lang = lang_map.get(raw_lang, raw_lang) if lang_map else raw_lang
                if not text or not lang:
                    continue
                if lang not in writers:
                    out_path = out_dir / f"{prefix}_{lang}.txt"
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
    ap.add_argument("--lang-map", default="sinhala=si,tamil=ta,english=en", help="Map scraper lang to si/ta/en")
    ap.add_argument("--out-prefix", default=None, help="Output file prefix (default: input stem)")
    args = ap.parse_args()

    lang_map = {}
    if args.lang_map:
        for pair in args.lang_map.split(","):
            if "=" in pair:
                k, v = pair.strip().split("=", 1)
                lang_map[k.strip().lower()] = v.strip()

    src = Path(args.inp)
    out_dir = Path(args.out_dir)
    if not src.exists():
        raise SystemExit(f"Input JSONL not found: {src}")
    counts = jsonl_to_text(
        src, out_dir,
        text_field=args.text_field,
        lang_field=args.lang_field,
        lang_map=lang_map or None,
        out_prefix=args.out_prefix,
    )
    for lang, n in sorted(counts.items()):
        print(lang, n)


if __name__ == "__main__":
    main()

