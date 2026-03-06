import argparse
import re
import unicodedata
from pathlib import Path


_WS_RE = re.compile(r"[ \t\u00A0\u2000-\u200B\u202F\u205F\u3000]+")


def clean_line(s: str) -> str:
    if not s:
        return ""
    s = s.strip()
    if not s:
        return ""
    s = unicodedata.normalize("NFC", s)
    s = _WS_RE.sub(" ", s)
    s = s.strip()
    return s


def normalize_file(
    inp: Path,
    out: Path,
    min_chars: int = 1,
    max_chars: int = 0,
    limit: int = 0,
) -> dict[str, int]:
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    dropped_blank = 0
    dropped_short = 0
    dropped_long = 0

    with inp.open("r", encoding="utf-8", errors="replace") as r, out.open(
        "w", encoding="utf-8", newline="\n"
    ) as w:
        for line in r:
            if limit and kept >= limit:
                break
            t = clean_line(line)
            if not t:
                dropped_blank += 1
                continue
            if len(t) < min_chars:
                dropped_short += 1
                continue
            if max_chars > 0 and len(t) > max_chars:
                dropped_long += 1
                t = t[:max_chars].rsplit(" ", 1)[0].strip() or t[:max_chars]
            w.write(t + "\n")
            kept += 1

    return {
        "kept": kept,
        "dropped_blank": dropped_blank,
        "dropped_short": dropped_short,
        "dropped_long": dropped_long,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Normalize a UTF-8 .txt corpus file line-by-line")
    ap.add_argument("--in", dest="inp", required=True, help="Input .txt path")
    ap.add_argument("--out", dest="out", required=True, help="Output .txt path")
    ap.add_argument("--min-chars", type=int, default=1)
    ap.add_argument("--max-chars", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="If >0, stop after this many kept lines")
    args = ap.parse_args()

    inp = Path(args.inp)
    out = Path(args.out)
    if not inp.exists():
        raise SystemExit(f"Input not found: {inp}")

    stats = normalize_file(
        inp=inp,
        out=out,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        limit=args.limit,
    )
    print(stats)


if __name__ == "__main__":
    main()

