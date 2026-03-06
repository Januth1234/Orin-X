"""
Streaming train/val/test splits for large .txt or .jsonl files.

For each line, assigns it to train / val / test based on random draws
with fixed seed (approximate ratios, no need to keep everything in RAM).
"""

import argparse
import random
from pathlib import Path


def _open_three(base: Path, suffix: str):
    parent = base.parent
    stem = base.stem
    train = parent / f"{stem}_train{suffix}"
    val = parent / f"{stem}_val{suffix}"
    test = parent / f"{stem}_test{suffix}"
    parent.mkdir(parents=True, exist_ok=True)
    return (
        train.open("w", encoding="utf-8", newline="\n"),
        val.open("w", encoding="utf-8", newline="\n"),
        test.open("w", encoding="utf-8", newline="\n"),
    )


def split_file(path: Path, train: float, val: float, test: float, seed: int = 42) -> None:
    total = train + val + test
    train /= total
    val /= total
    # test implied

    rnd = random.Random(seed)
    suffix = path.suffix
    w_train, w_val, w_test = _open_three(path, suffix)
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                r = rnd.random()
                if r < train:
                    w = w_train
                elif r < train + val:
                    w = w_val
                else:
                    w = w_test
                w.write(line)
    finally:
        w_train.close()
        w_val.close()
        w_test.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Create train/val/test splits for a large text or JSONL file")
    ap.add_argument("--in", dest="inp", required=True, help="Input .txt or .jsonl")
    ap.add_argument("--train", type=float, default=0.9)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--test", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    path = Path(args.inp)
    if not path.exists():
        raise SystemExit(f"Input not found: {path}")

    split_file(path, train=args.train, val=args.val, test=args.test, seed=args.seed)


if __name__ == "__main__":
    main()

