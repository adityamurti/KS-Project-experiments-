"""
Compatibility check script.

Run by Fikri (3070 Ti) on Day 1 BEFORE Aditya & Ardea start training.

Verifies that the 3 BERT variants we plan to use load correctly with the
pinned dependency stack:
  - bert-base-uncased        (Fikri)
  - prajjwal1/bert-small     (Ardea, Colab)
  - distilbert-base-uncased  (Aditya, 3050 Laptop)

Also verifies CUDA availability and GPU info.

Output: shared_results/compat_check_result.txt

If any model fails to load via the AutoModel route, this script prints the
exact error so we can patch libmultilabel/nn/networks/bert.py to use
AutoModel.from_pretrained instead of BertModel.from_pretrained.

Usage:
    python scripts/compat_check.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
import traceback
from pathlib import Path

RESULT_PATH = Path(__file__).resolve().parent.parent / "shared_results" / "compat_check_result.txt"
RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

MODELS_TO_CHECK = [
    ("bert-base-uncased", "Fikri (3070 Ti)"),
    ("prajjwal1/bert-small", "Ardea (Colab T4)"),
    ("distilbert-base-uncased", "Aditya (3050 Laptop)"),
]


def line(msg: str = "", also_print: bool = True):
    if also_print:
        print(msg)
    with RESULT_PATH.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def section(title: str):
    bar = "=" * 70
    line("")
    line(bar)
    line(title)
    line(bar)


def main() -> int:
    # Reset output file
    RESULT_PATH.write_text("", encoding="utf-8")

    section("KS-Proyek Compatibility Check")
    line(f"Timestamp : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    line(f"Python    : {sys.version.split()[0]}")
    line(f"Platform  : {platform.platform()}")
    line(f"Result log: {RESULT_PATH}")

    # ---------------- Library versions ----------------
    section("1. Library Versions")
    deps = [
        "torch",
        "transformers",
        "pytorch_lightning",
        "datasets",
        "sklearn",
        "scipy",
        "yaml",
        "numpy",
        "pandas",
    ]
    for mod in deps:
        try:
            m = __import__(mod)
            line(f"  {mod:<22} {getattr(m, '__version__', '(no __version__)')}")
        except Exception as e:
            line(f"  {mod:<22} FAILED: {e}")

    # ---------------- CUDA ----------------
    section("2. CUDA / GPU")
    try:
        import torch  # noqa: WPS433

        line(f"  CUDA available    : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            line(f"  GPU count         : {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                line(
                    f"  GPU[{i}]            : {p.name} | "
                    f"VRAM {p.total_memory/1e9:.2f} GB | "
                    f"CC {p.major}.{p.minor}"
                )
            line(f"  CUDA version      : {torch.version.cuda}")
            line(f"  cuDNN version     : {torch.backends.cudnn.version()}")
        else:
            line("  WARNING: No CUDA device. Training BERT on CPU is NOT viable.")
    except Exception as e:
        line(f"  torch import failed: {e}")
        return 1

    # ---------------- Liblinear ----------------
    section("3. Liblinear (for Linear SVM)")
    try:
        from liblinear.liblinearutil import train as _train  # noqa: F401

        line("  liblinear         : OK (liblinear-official)")
    except Exception as e:
        line(f"  liblinear         : FAILED: {e}")

    # ---------------- Model loading ----------------
    section("4. Model Loading via AutoModel + AutoTokenizer")
    results = {}
    try:
        from transformers import AutoModel, AutoTokenizer
    except Exception as e:
        line(f"  transformers import failed: {e}")
        return 1

    for model_name, owner in MODELS_TO_CHECK:
        line("")
        line(f"  -> {model_name}  ({owner})")
        entry = {"name": model_name, "owner": owner, "ok": False}
        t0 = time.perf_counter()
        try:
            tok = AutoTokenizer.from_pretrained(model_name)
            mdl = AutoModel.from_pretrained(model_name)
            mdl.eval()
            # Smoke test forward pass
            ids = tok("the agreement is unfair to consumers", return_tensors="pt")
            import torch as _t

            with _t.no_grad():
                out = mdl(**ids)
            n_params = sum(p.numel() for p in mdl.parameters())
            elapsed = time.perf_counter() - t0
            line(
                f"     OK   | params={n_params/1e6:.1f}M | "
                f"hidden={out.last_hidden_state.shape[-1]} | "
                f"load_time={elapsed:.1f}s"
            )
            entry.update(
                ok=True,
                params_m=round(n_params / 1e6, 2),
                hidden=int(out.last_hidden_state.shape[-1]),
                load_time_s=round(elapsed, 1),
                model_class=type(mdl).__name__,
            )
        except Exception as e:
            line(f"     FAIL | {type(e).__name__}: {e}")
            line("     Traceback:")
            for tline in traceback.format_exc().splitlines():
                line(f"       {tline}")
            entry.update(ok=False, error=f"{type(e).__name__}: {e}")
        results[model_name] = entry

    # ---------------- Repo fitness ----------------
    section("5. Repo Compatibility Notes")
    line(
        "  libmultilabel/nn/networks/bert.py uses BertModel.from_pretrained by default."
    )
    line(
        "  If DistilBERT or BertSmall load fine via AutoModel above but FAIL when"
    )
    line(
        "  used via the repo's BERT class, we need to patch bert.py to use AutoModel."
    )
    line(
        "  This patch is applied automatically by Stage 1c in each member's notebook."
    )

    # ---------------- Summary ----------------
    section("6. Summary")
    all_ok = all(r["ok"] for r in results.values())
    for name, r in results.items():
        status = "PASS" if r["ok"] else "FAIL"
        line(f"  [{status}] {name}")
    line("")
    if all_ok:
        line("  ALL MODELS LOAD OK. Aditya & Ardea may begin notebook setup.")
    else:
        line("  SOME MODELS FAILED. See full log above before others start.")

    # Also save machine-readable result
    json_path = RESULT_PATH.with_suffix(".json")
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    line(f"\n  JSON result: {json_path}")

    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
