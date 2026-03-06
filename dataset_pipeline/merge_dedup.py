"""
Merge multiple per-language .txt files into one file per language, deduplicating
by line hash. Streams to keep memory low (hash set only).
"""

import argparse
import hashlib
from pathlib import Path


def merge_dedup(
    input_paths: list[Path],
    out_path: Path,
    min_chars: int = 1,
    seen: set[str] | None = None,
    limit: int = 0,
) -> tuple[int, int]:
    seen = seen or set()
    total = 0
    unique = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as w:
        for inp in input_paths:
            if limit and unique >= limit:
                break
            if not inp.exists():
                continue
            with inp.open("r", encoding="utf-8", errors="replace") as r:
                for line in r:
                    if limit and unique >= limit:
                        break
                    total += 1
                    t = line.strip()
                    if len(t) < min_chars:
                        continue
                    h = hashlib.sha256(t.encode("utf-8")).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    w.write(t + "\n")
                    unique += 1
    return total, unique


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge and deduplicate .txt corpus files per language")
    ap.add_argument("--inputs", required=True, help="Comma-separated paths to .txt files (same language)")
    ap.add_argument("--out", required=True, help="Output .txt path")
    ap.add_argument("--min-chars", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="If >0, cap unique lines written (saves disk)")
    args = ap.parse_args()

    inputs = [Path(p.strip()) for p in args.inputs.split(",") if p.strip()]
    out = Path(args.out)
    total, unique = merge_dedup(inputs, out, min_chars=args.min_chars, limit=args.limit or 0)
    print(f"total_lines={total} unique_lines={unique} -> {out}")


if __name__ == "__main__":
    main()
