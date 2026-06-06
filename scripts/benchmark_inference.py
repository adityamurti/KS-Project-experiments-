"""
Inference latency benchmark for trained BERT-family models.

Loads a checkpoint produced by main.py and measures forward-pass latency
on the test set. Used to fill the inference_latency_ms column in metrics CSV.

Protocol:
  - Batch size 1 (single-sample inference, realistic for production)
  - Warm up: 10 forward passes (discard timings)
  - Measure: 100 forward passes, average ms/sample
  - GPU sync via torch.cuda.synchronize() before/after each measurement

For Linear SVM, latency comes from a separate path (TF-IDF transform + dot product).
This script is BERT-family only; linear thresholding latency is captured in the
notebook directly.

Usage:
    python scripts/benchmark_inference.py \
        --checkpoint runs/<name>/best_model.ckpt \
        --tokenizer-name bert-base-uncased \
        --test-file data_nn/unfair_tos/test.txt \
        --max-seq-length 128 \
        --device cuda
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path


def load_test_texts(path, n_samples=100):
    texts = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                texts.append(parts[1])
            if len(texts) >= n_samples:
                break
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=False, default=None,
                        help="Path to PyTorch Lightning .ckpt or HF directory. "
                             "If omitted, benchmark uses the pretrained backbone "
                             "(useful for fast comparison without trained head)")
    parser.add_argument("--tokenizer-name", required=True,
                        help="HF model name to load tokenizer + backbone "
                             "(e.g. bert-base-uncased, distilbert-base-uncased)")
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--n-warmup", type=int, default=10)
    parser.add_argument("--n-measure", type=int, default=100)
    parser.add_argument("--device", default="cuda",
                        choices=["cuda", "cpu"])
    args = parser.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    print(f"Device: {device}")
    print(f"Loading tokenizer + model: {args.tokenizer_name}")

    tok = AutoTokenizer.from_pretrained(args.tokenizer_name)
    model = AutoModel.from_pretrained(args.tokenizer_name)

    if args.checkpoint and args.checkpoint.exists():
        print(f"Loading checkpoint: {args.checkpoint}")
        try:
            state = torch.load(args.checkpoint, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                # Lightning checkpoint -- strip the 'network.lm.' prefix etc.
                sd = {k.replace("network.lm.", ""): v
                      for k, v in state["state_dict"].items()
                      if k.startswith("network.lm.")}
                if sd:
                    model.load_state_dict(sd, strict=False)
            else:
                model.load_state_dict(state, strict=False)
        except Exception as e:
            print(f"  WARN: checkpoint load failed: {e}")
            print("  Falling back to pretrained backbone (no fine-tuned weights).")

    model.to(device)
    model.eval()

    texts = load_test_texts(args.test_file, n_samples=args.n_warmup + args.n_measure)
    if len(texts) < args.n_warmup + args.n_measure:
        print(f"WARN: only {len(texts)} samples in test file; capping measure.")
        n_measure = max(0, len(texts) - args.n_warmup)
    else:
        n_measure = args.n_measure
    print(f"Test samples loaded: {len(texts)}")

    # Pre-tokenize all to remove tokenization variance
    encs = [
        tok(t, return_tensors="pt", padding="max_length", truncation=True,
            max_length=args.max_seq_length).to(device)
        for t in texts[: args.n_warmup + n_measure]
    ]

    # Warm up
    print(f"Warming up ({args.n_warmup} passes)...")
    with torch.no_grad():
        for i in range(args.n_warmup):
            _ = model(**encs[i])
            if device == "cuda":
                torch.cuda.synchronize()

    # Measure
    print(f"Measuring ({n_measure} passes)...")
    timings_ms = []
    with torch.no_grad():
        for i in range(args.n_warmup, args.n_warmup + n_measure):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(**encs[i])
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            timings_ms.append((t1 - t0) * 1000)

    if not timings_ms:
        print("ERROR: no measurements collected.")
        return 1

    mean_ms = statistics.mean(timings_ms)
    median_ms = statistics.median(timings_ms)
    p95_ms = sorted(timings_ms)[int(len(timings_ms) * 0.95) - 1]
    stdev_ms = statistics.stdev(timings_ms) if len(timings_ms) > 1 else 0.0

    print("\n=== Results ===")
    print(f"  Samples measured : {len(timings_ms)}")
    print(f"  Mean latency     : {mean_ms:.3f} ms/sample")
    print(f"  Median latency   : {median_ms:.3f} ms/sample")
    print(f"  P95 latency      : {p95_ms:.3f} ms/sample")
    print(f"  Stdev            : {stdev_ms:.3f} ms")
    print(f"  Throughput       : {1000/mean_ms:.1f} samples/sec")

    # Print machine-readable summary on last line for notebook capture
    print(f"\nMETRIC mean_latency_ms={mean_ms:.4f}")


if __name__ == "__main__":
    sys.exit(main() or 0)
