import argparse
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.compute as pc


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _open_text_writer(path: Path):
    _ensure_parent(path)
    return path.open("w", encoding="utf-8", newline="\n")


def _clean_text(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = "\n".join(line.strip() for line in s.split("\n") if line.strip())
    return s.strip()


def extract(
    data_dir: Path,
    out_dir: Path,
    langs: list[str],
    min_chars: int,
    max_chars: int,
    limit: int | None,
) -> dict[str, int]:
    dataset = ds.dataset(str(data_dir), format="parquet", partitioning="hive")
    # Columns: text, lang, src
    counts = {lang: 0 for lang in langs}

    writers = {lang: _open_text_writer(out_dir / f"madlad_{lang}.txt") for lang in langs}
    try:
        for lang in langs:
            filt = pc.equal(ds.field("lang"), pa.scalar(lang))
            scanner = dataset.scanner(columns=["text"], filter=filt, batch_size=1024)
            for batch in scanner.to_batches():
                arr = batch.column(0)
                for v in arr.to_pylist():
                    if limit is not None and counts[lang] >= limit:
                        break
                    t = _clean_text(v)
                    if len(t) < min_chars:
                        continue
                    if max_chars > 0 and len(t) > max_chars:
                        t = t[:max_chars].rsplit(" ", 1)[0].strip() or t[:max_chars]
                    writers[lang].write(t + "\n")
                    counts[lang] += 1
                if limit is not None and counts[lang] >= limit:
                    break
    finally:
        for w in writers.values():
            w.close()

    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract MADLAD text to per-language .txt")
    ap.add_argument(
        "--data-dir",
        default="corpora/MADLAD_CulturaX_cleaned/data",
        help="Directory containing MADLAD parquet shards (relative or absolute)",
    )
    ap.add_argument(
        "--out-dir",
        default="corpora/extracted",
        help="Output directory for extracted text (relative or absolute)",
    )
    ap.add_argument("--langs", default="si,ta,en", help="Comma-separated languages to extract")
    ap.add_argument("--min-chars", type=int, default=40, help="Drop samples shorter than this")
    ap.add_argument(
        "--max-chars",
        type=int,
        default=0,
        help="If >0, truncate samples longer than this many chars",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="If >0, limit number of lines per language",
    )
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    limit = None if args.limit <= 0 else args.limit

    if not data_dir.exists():
        raise SystemExit(f"Data directory not found: {data_dir}")

    counts = extract(
        data_dir=data_dir,
        out_dir=out_dir,
        langs=langs,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        limit=limit,
    )

    for lang, n in counts.items():
        print(f"{lang}\t{n}\t{out_dir / f'madlad_{lang}.txt'}")


if __name__ == "__main__":
    main()

