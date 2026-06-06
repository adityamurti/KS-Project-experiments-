"""
Generate AG News dataset in LibMultiLabel format.

Source: HuggingFace `fancyzhx/ag_news`
- Train 120,000 samples (4 classes balanced)
- Test 7,600 samples
- Avg ~40 words per article

Output:
  data_linear/ag_news/train.txt + test.txt          (linear: train+val merged)
  data_nn/ag_news/train.txt + valid.txt + test.txt  (nn: 90/10 stratified split)

Format: tab-separated `label\ttext`. Multi-class: label is single integer 0-3.

Usage:
    python scripts/generate_ag_news_data.py --working-dir <local_workspace>
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path


def clean_text(t: str) -> str:
    return " ".join(t.split())


def write_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for label, text in rows:
            f.write(f"{label}\t{text}\n")


def stratified_indices(labels, val_size, seed):
    """Stratified train/val split by label, deterministic via seed."""
    from collections import defaultdict

    rng = random.Random(seed)
    by_label = defaultdict(list)
    for i, l in enumerate(labels):
        by_label[l].append(i)

    val_idx, train_idx = [], []
    n_total = len(labels)
    val_frac = val_size / n_total
    for label, indices in by_label.items():
        rng.shuffle(indices)
        n_val = int(round(len(indices) * val_frac))
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])

    rng.shuffle(val_idx)
    rng.shuffle(train_idx)
    return train_idx, val_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--working-dir", type=Path, required=True)
    parser.add_argument("--val-size", type=int, default=12000,
                        help="Validation set size (default 12000 = 10% of 120K)")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    from datasets import load_dataset  # type: ignore

    print("Loading AG News from HuggingFace fancyzhx/ag_news ...")
    ds = load_dataset("fancyzhx/ag_news")
    train, test = ds["train"], ds["test"]
    print(f"  train={len(train)}, test={len(test)}")

    train_labels = train["label"]
    tr_idx, val_idx = stratified_indices(train_labels, args.val_size, args.seed)
    print(f"  Stratified split: train={len(tr_idx)}, val={len(val_idx)}")

    wd: Path = args.working_dir.expanduser().resolve()
    print(f"\nWriting to working dir: {wd}")

    # Linear: full train + test (merge train+val like generate_data.py does)
    linear_dir = wd / "data_linear" / "ag_news"
    write_tsv(
        linear_dir / "train.txt",
        [(train[i]["label"], clean_text(train[i]["text"])) for i in range(len(train))],
    )
    write_tsv(
        linear_dir / "test.txt",
        [(test[i]["label"], clean_text(test[i]["text"])) for i in range(len(test))],
    )

    # NN: explicit train/valid/test
    nn_dir = wd / "data_nn" / "ag_news"
    write_tsv(
        nn_dir / "train.txt",
        [(train[i]["label"], clean_text(train[i]["text"])) for i in tr_idx],
    )
    write_tsv(
        nn_dir / "valid.txt",
        [(train[i]["label"], clean_text(train[i]["text"])) for i in val_idx],
    )
    write_tsv(
        nn_dir / "test.txt",
        [(test[i]["label"], clean_text(test[i]["text"])) for i in range(len(test))],
    )

    print("\nFile sizes:")
    for d in (linear_dir, nn_dir):
        for f in sorted(d.glob("*.txt")):
            n = sum(1 for _ in f.open(encoding="utf-8"))
            print(f"  {f.relative_to(wd)}: {n} lines")

    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main() or 0)
