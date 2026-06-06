"""
Generate UNFAIR-ToS dataset in LibMultiLabel format with zero-label samples DROPPED.

Per project decision: drop samples with no labels (~5% of train) to align with
standard multi-label classification setup. This is a minor deviation from
Lin et al. who handle them as null vectors via --zero flag.

Source: HuggingFace `coastalcph/lex_glue` config `unfair_tos`
Output:
  data_linear/unfair_tos/train.txt + test.txt
  data_nn/unfair_tos/train.txt + valid.txt + test.txt

Format: tab-separated `label_string\ttext`
  - For multi-label, label_string is space-separated label IDs (e.g. "0 3 5")
  - Empty label_string lines are FILTERED OUT before writing.

Usage:
    python scripts/generate_unfair_tos_drop.py --working-dir <local_workspace>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def clean_text(t: str) -> str:
    """Strip newlines/tabs (main.py rejects them)."""
    return " ".join(t.split())


def write_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for label_str, text in rows:
            f.write(f"{label_str}\t{text}\n")


def labels_to_str(labels):
    """Convert list of label IDs to space-separated string. Empty list -> ''."""
    return " ".join(str(l) for l in labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--working-dir",
        type=Path,
        required=True,
        help="Local workspace dir, e.g. C:\\Users\\Fikri\\KS-Local",
    )
    args = parser.parse_args()

    from datasets import load_dataset  # type: ignore

    print(f"Loading UNFAIR-ToS from HuggingFace lex_glue/unfair_tos ...")
    ds = load_dataset("coastalcph/lex_glue", "unfair_tos")

    counts = {split: len(ds[split]) for split in ds.keys()}
    print(f"Original counts: {counts}")

    def collect(split):
        kept, dropped = [], 0
        for row in ds[split]:
            labels = row["labels"]
            if not labels:
                dropped += 1
                continue
            kept.append((labels_to_str(labels), clean_text(row["text"])))
        return kept, dropped

    train, drop_train = collect("train")
    val, drop_val = collect("validation")
    test, drop_test = collect("test")

    print("\nAfter dropping zero-label samples:")
    print(f"  train: {len(train)} kept, {drop_train} dropped "
          f"({drop_train/(len(train)+drop_train)*100:.1f}%)")
    print(f"  valid: {len(val)} kept, {drop_val} dropped "
          f"({drop_val/(len(val)+drop_val)*100:.1f}%)")
    print(f"  test : {len(test)} kept, {drop_test} dropped "
          f"({drop_test/(len(test)+drop_test)*100:.1f}%)")

    wd: Path = args.working_dir.expanduser().resolve()
    print(f"\nWriting to working dir: {wd}")

    # Linear format: train+val merged into one file (mirrors paper repo behavior)
    linear_dir = wd / "data_linear" / "unfair_tos"
    write_tsv(linear_dir / "train.txt", train + val)
    write_tsv(linear_dir / "test.txt", test)

    # NN format: explicit train/valid/test
    nn_dir = wd / "data_nn" / "unfair_tos"
    write_tsv(nn_dir / "train.txt", train)
    write_tsv(nn_dir / "valid.txt", val)
    write_tsv(nn_dir / "test.txt", test)

    print("\nFile sizes:")
    for d in (linear_dir, nn_dir):
        for f in sorted(d.glob("*.txt")):
            n = sum(1 for _ in f.open(encoding="utf-8"))
            print(f"  {f.relative_to(wd)}: {n} lines")

    # Quick stats
    print("\nLabel distribution (train, kept only):")
    from collections import Counter

    label_counter = Counter()
    for label_str, _ in train:
        for l in label_str.split():
            label_counter[l] += 1
    for label, count in sorted(label_counter.items(), key=lambda x: int(x[0])):
        print(f"  label {label}: {count}")

    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main() or 0)
