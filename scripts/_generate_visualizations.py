"""
Generate shared_results/visualizations.ipynb — 6 chart compiler.

This notebook is run by Fikri at Day 5 after all 3 members commit their
metrics CSVs. It:
  1. Merges fikri_metrics.csv + aditya_metrics.csv + ardea_metrics.csv into all_metrics.csv
  2. Generates 4 charts:
     1. Performance grouped bar (Micro-F1 + Macro-F1, by dataset and method)
     2. Training time log scale (by method, color by dataset)
     3. Model size in M params
     4. Efficiency frontier (3 subplots, one per dataset)

Output PNGs go to shared_results/visualizations/.

Run once at project setup:
    python scripts/_generate_visualizations.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(source):
    return {"cell_type": "markdown", "metadata": {},
            "source": source if isinstance(source, list) else [source]}


def code(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source if isinstance(source, list) else [source]}


def build_notebook(cells, kernel="python3"):
    return {"cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": kernel},
                "language_info": {"name": "python", "version": "3.10"},
            },
            "nbformat": 4, "nbformat_minor": 5}


CELLS = [
    md(["# Visualization Notebook — KS-Proyek\n",
        "\n",
        "**Owner:** Fikri (compile + generate, Day 5)\n",
        "\n",
        "Reads `<member>_metrics.csv` (3 files), merges to `all_metrics.csv`, generates 6 PNG charts to `visualizations/`.\n",
        "\n",
        "Run this AFTER all 3 members have written their CSVs to `shared_results/`.\n"]),

    md(["---\n", "## Stage 0 - Setup & Load\n"]),
    code(["# Chart skipped: inference_latency_ms column was removed from CSV schema.\n", "print(\"Chart for inference_latency_ms disabled - column dropped from schema.\")\n"]),

    md(["---\n", "## Final - Cross-domain summary table\n",
        "\n",
        "Compact table for proposal/report:\n"]),
    code(['''summary = all_df.pivot_table(
    index="dataset",
    columns="method",
    values="micro_f1",
    observed=True,
).reindex(index=DATASET_ORDER, columns=METHOD_ORDER)

print("=== Micro-F1 cross-domain summary ===")
print(summary.to_string())

# Linear vs BERT base gap (positive = Linear wins)
if "thresholding" in summary.columns and "bert_base" in summary.columns:
    summary["gap_linear_vs_bert_base"] = (
        summary["thresholding"] - summary["bert_base"]
    )
    print("\\n=== Gap: Linear thresh - BERT base ===")
    print(summary[["thresholding", "bert_base", "gap_linear_vs_bert_base"]])

summary.to_csv(SHARED / "cross_domain_summary.csv")
print(f"\\nSaved: {SHARED / 'cross_domain_summary.csv'}")'''
    ]),
]


def main():
    nb = build_notebook(CELLS)
    out = ROOT / "shared_results" / "visualizations.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out}  ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
