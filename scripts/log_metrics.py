"""
Capture training metrics from a completed run directory and append to CSV.

Reads the runs/<run_name>/logs.json produced by main.py and extracts:
  - micro_f1, macro_f1                       (test split)
  - micro_precision, macro_precision         (test split)
  - micro_recall, macro_recall               (test split)
  - accuracy                                  (= micro_f1; see note in extract_metrics)
  - train_time_sec       (parsed from logs)
  - params_total_m       (from model checkpoint metadata)

Output row appended to: shared_results/<member>_metrics.csv

Usage:
    python scripts/log_metrics.py \
        --run-dir <runs/run_name> \
        --member fikri \
        --dataset unfair_tos \
        --method bert_base \
        --hardware rtx3070ti \
        --csv-path shared_results/fikri_metrics.csv

Designed to be called from each member's notebook after every training run.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

CSV_COLUMNS = [
    "dataset",
    "method",
    "seed",
    "hardware",
    "member",
    "micro_f1",
    "macro_f1",
    "micro_precision",
    "macro_precision",
    "micro_recall",
    "macro_recall",
    "accuracy",  # = micro_f1 for multi-class datasets; subset/exact-match for multi-label
    "train_time_sec",
    "params_total_m",
    "params_trainable_m",
    "run_name",
    "timestamp",
]


def time_str_to_sec(s):
    """Parse '1h 23m 45s' / '5m 12s' / '47s' / '47.3' to float seconds."""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip()
    total = 0.0
    matched = False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", s):
        total += float(num) * {"h": 3600, "m": 60, "s": 1}[unit]
        matched = True
    if matched:
        return total
    try:
        return float(s.rstrip("s"))
    except ValueError:
        return None


def extract_metrics(logs):
    """Pull all supported metrics from logs.json (test split).

    Returns dict with keys: micro_f1, macro_f1, micro_precision, macro_precision,
    micro_recall, macro_recall, accuracy. Values in 0..100 scale (percent).

    Note on accuracy: libmultilabel does not emit a direct "Accuracy" metric.
    For multi-class datasets, Micro-F1 == accuracy mathematically; we set
    accuracy = micro_f1. For multi-label datasets, "accuracy" is ambiguous
    (subset/exact-match vs. hamming); we leave it as micro_f1 too as a proxy
    and caller should interpret carefully.
    """
    test = logs.get("test")
    if isinstance(test, list) and test:
        m = test[0]
    elif isinstance(test, dict):
        m = test
    elif "Micro-F1" in logs:
        m = logs
    else:
        return {k: None for k in (
            "micro_f1", "macro_f1", "micro_precision", "macro_precision",
            "micro_recall", "macro_recall", "accuracy")}

    def _pct(v):
        if isinstance(v, (int, float)) and v <= 1.0:
            return v * 100
        return v

    out = {
        "micro_f1":        _pct(m.get("Micro-F1")),
        "macro_f1":        _pct(m.get("Macro-F1")),
        "micro_precision": _pct(m.get("Micro-Precision")),
        "macro_precision": _pct(m.get("Macro-Precision")),
        "micro_recall":    _pct(m.get("Micro-Recall")),
        "macro_recall":    _pct(m.get("Macro-Recall")),
    }
    # accuracy proxy: micro_f1
    out["accuracy"] = out["micro_f1"]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Path to runs/<name> directory")
    parser.add_argument("--member", required=True,
                        choices=["fikri", "aditya", "ardea"])
    parser.add_argument("--dataset", required=True,
                        choices=["unfair_tos", "ag_news", "dbpedia"])
    parser.add_argument("--method", required=True,
                        choices=["thresholding", "bert_base", "bert_small",
                                 "distilbert"])
    parser.add_argument("--hardware", required=True,
                        choices=["rtx3070ti", "rtx3050laptop", "colab_t4",
                                 "gtx1650maxq", "cpu_only"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--csv-path", type=Path, required=True)
    parser.add_argument("--params-total-m", type=float, default=None)
    parser.add_argument("--params-trainable-m", type=float, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    log_file = run_dir / "logs.json"
    if not log_file.exists():
        print(f"ERROR: logs.json not found in {run_dir}")
        sys.exit(1)

    try:
        logs = json.loads(log_file.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"ERROR parsing {log_file}: {e}")
        sys.exit(1)

    metrics = extract_metrics(logs)
    train_time = time_str_to_sec(logs.get("time"))

    def _r(v, ndigits=2):
        return round(v, ndigits) if v is not None else None

    row = {
        "dataset": args.dataset,
        "method": args.method,
        "seed": args.seed,
        "hardware": args.hardware,
        "member": args.member,
        "micro_f1":        _r(metrics["micro_f1"]),
        "macro_f1":        _r(metrics["macro_f1"]),
        "micro_precision": _r(metrics["micro_precision"]),
        "macro_precision": _r(metrics["macro_precision"]),
        "micro_recall":    _r(metrics["micro_recall"]),
        "macro_recall":    _r(metrics["macro_recall"]),
        "accuracy":        _r(metrics["accuracy"]),
        "train_time_sec": round(train_time, 1) if train_time is not None else None,
        "params_total_m": (round(args.params_total_m, 2)
                           if args.params_total_m is not None else None),
        "params_trainable_m": (round(args.params_trainable_m, 2)
                               if args.params_trainable_m is not None else None),
        "run_name": run_dir.name,
        "timestamp": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
    }

    csv_path = args.csv_path.resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)

    print(f"Logged: {row['dataset']:<11} | {row['method']:<13} | "
          f"F1(micro/macro)={row['micro_f1']}/{row['macro_f1']} "
          f"P(micro/macro)={row['micro_precision']}/{row['macro_precision']} "
          f"R(micro/macro)={row['micro_recall']}/{row['macro_recall']} "
          f"acc={row['accuracy']} "
          f"train={row['train_time_sec']}s -> {csv_path}")


if __name__ == "__main__":
    main()
