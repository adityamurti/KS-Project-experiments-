"""
Generate DBpedia subset (100K stratified) in LibMultiLabel format.

Source: HuggingFace `fancyzhx/dbpedia_14`
Original: 14 classes balanced (40K/class), train 560K, test 70K.

Per project decision: subset to 100K train (stratified, ~7,143/class) for parity
with AG News scale and feasibility on hardware-constrained members. Test set
kept full (70K).

Output:
  data_linear/dbpedia/train.txt + test.txt          (linear: 100K train + 70K test)
  data_nn/dbpedia/train.txt + valid.txt + test.txt  (nn: 90/10 stratified from 100K)

Format: tab-separated `label\ttext`. Multi-class: single integer 0-13.

The DBpedia HF dataset has columns: label (int), title (str), content (str).
We concatenate title + content for input text (standard practice).

Usage:
    python scripts/generate_dbpedia_data.py --working-dir <local_workspace>
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path


def clean_text(t: str) -> str:
    return " ".join(t.split())


def write_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for label, text in rows:
            f.write(f"{label}\t{text}\n")


def stratified_subset(labels, n_per_class, seed):
    """Pick n_per_class indices per label, deterministic."""
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for i, l in enumerate(labels):
        by_label[l].append(i)
    chosen = []
    for label, indices in by_label.items():
        rng.shuffle(indices)
        chosen.extend(indices[:n_per_class])
    rng.shuffle(chosen)
    return chosen


def stratified_split(indices, labels, val_frac, seed):
    rng = random.Random(seed + 1)
    by_label = defaultdict(list)
    for i in indices:
        by_label[labels[i]].append(i)
    train_idx, val_idx = [], []
    for label, idxs in by_label.items():
        rng.shuffle(idxs)
        n_val = int(round(len(idxs) * val_frac))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--working-dir", type=Path, required=True)
    parser.add_argument("--total-train", type=int, default=100_000,
                        help="Total subset size for linear train (default 100K)")
    parser.add_argument("--val-frac", type=float, default=0.1,
                        help="Validation fraction within subset (default 0.1)")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    from datasets import load_dataset  # type: ignore

    print("Loading DBpedia from HuggingFace fancyzhx/dbpedia_14 ...")
    print("  (first run downloads ~600MB, subsequent runs cached)")
    ds = load_dataset("fancyzhx/dbpedia_14")
    train_full = ds["train"]
    test_full = ds["test"]
    print(f"  train={len(train_full)}, test={len(test_full)}")

    n_classes = 14
    n_per_class = args.total_train // n_classes
    print(f"  Subset: {n_per_class} per class x {n_classes} = "
          f"{n_per_class * n_classes} total")

    train_labels = train_full["label"]
    subset_idx = stratified_subset(train_labels, n_per_class, args.seed)
    print(f"  Selected {len(subset_idx)} train indices.")

    tr_idx, val_idx = stratified_split(
        subset_idx, train_labels, args.val_frac, args.seed
    )
    print(f"  Stratified split within subset: train={len(tr_idx)}, val={len(val_idx)}")

    def text_of(row):
        # DBpedia rows have 'title' + 'content'. Concatenate.
        return clean_text(f"{row['title']} {row['content']}")

    wd: Path = args.working_dir.expanduser().resolve()
    print(f"\nWriting to working dir: {wd}")

    # Linear: full subset (train+val merged) + full test
    linear_dir = wd / "data_linear" / "dbpedia"
    linear_train = [(train_full[i]["label"], text_of(train_full[i])) for i in subset_idx]
    linear_test = [(test_full[i]["label"], text_of(test_full[i])) for i in range(len(test_full))]
    write_tsv(linear_dir / "train.txt", linear_train)
    write_tsv(linear_dir / "test.txt", linear_test)

    # NN: explicit train/valid/test
    nn_dir = wd / "data_nn" / "dbpedia"
    write_tsv(nn_dir / "train.txt",
              [(train_full[i]["label"], text_of(train_full[i])) for i in tr_idx])
    write_tsv(nn_dir / "valid.txt",
              [(train_full[i]["label"], text_of(train_full[i])) for i in val_idx])
    write_tsv(nn_dir / "test.txt", linear_test)

    print("\nFile sizes:")
    for d in (linear_dir, nn_dir):
        for f in sorted(d.glob("*.txt")):
            n = sum(1 for _ in f.open(encoding="utf-8"))
            print(f"  {f.relative_to(wd)}: {n} lines")

    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main() or 0)
