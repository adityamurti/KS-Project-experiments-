"""
Generate all 12 config YAML files for the project.

Layout:
  experiments/fikri_3070ti/config/<ds>/thresholding.yml   (3 files)
  experiments/fikri_3070ti/config/<ds>/bert_base.yml      (3 files)
  experiments/aditya_3050laptop/config/<ds>/distilbert.yml (3 files)
  experiments/ardea_colab/config/<ds>/bert_small.yml      (3 files)

Datasets: unfair_tos (multi-label), ag_news (multi-class), dbpedia (multi-class)

Hyperparameter recipe (per Lin et al. 2023 Table 8/9, applied uniformly):
  - lr: 2e-5, weight_decay: 0, dropout: 0.1
  - epochs: 15, patience: 5, max_seq_length: 128
  - optimizer: adamw

Hardware-specific batch_size:
  - Fikri 3070 Ti 8GB:    bs=16, eval_bs=64
  - Aditya 3050 Lap 4GB:  bs=8,  eval_bs=32, grad_accum=2 (effective bs=16)
  - Ardea Colab T4 16GB:  bs=32, eval_bs=128

Multi-label vs multi-class behavior:
  - unfair_tos: multi_class=false, val_metric=Macro-F1, no CE loss
  - ag_news, dbpedia: multi_class=true, val_metric=Micro-F1, enable_ce_loss=true

Run once at project setup:
    python scripts/_generate_configs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml  # PyYAML

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "unfair_tos": {
        "multilabel": True,
        "val_metric": "Macro-F1",
        "max_seq_length": 128,
    },
    "ag_news": {
        "multilabel": False,
        "val_metric": "Micro-F1",
        "max_seq_length": 128,
    },
    "dbpedia": {
        "multilabel": False,
        "val_metric": "Micro-F1",
        "max_seq_length": 128,
    },
}

MEMBERS = {
    "fikri_3070ti": {
        "methods": ["thresholding", "bert_base"],
        "lm_weight": "bert-base-uncased",
        "batch_size": 16,
        "eval_batch_size": 64,
        "accumulate_grad_batches": 1,
        "fp16": False,
        "hardware_label": "rtx3070ti",
    },
    "aditya_3050laptop": {
        "methods": ["distilbert"],
        "lm_weight": "distilbert-base-uncased",
        "batch_size": 8,
        "eval_batch_size": 32,
        "accumulate_grad_batches": 2,
        "fp16": True,
        "hardware_label": "rtx3050laptop",
    },
    "ardea_colab": {
        "methods": ["bert_small"],
        "lm_weight": "prajjwal1/bert-small",
        "batch_size": 32,
        "eval_batch_size": 128,
        "accumulate_grad_batches": 1,
        "fp16": False,
        "hardware_label": "colab_t4",
    },
}


def thresholding_config(ds: str, ds_meta: dict) -> dict:
    """Linear SVM thresholding config (single template, only data_name varies)."""
    return {
        "data_dir": f"data_linear/{ds}",
        "data_name": ds,
        "seed": 1337,
        "linear": True,
        "liblinear_options": "-s 2 -B 1 -e 0.0001 -q",
        "linear_technique": "thresholding",
        "eval_batch_size": 256,
        "monitor_metrics": ["Micro-F1", "Macro-F1"],
        "metric_threshold": 0,
        "data_format": "txt",
        "save_k_predictions": 1,
    }


def bert_family_config(ds: str, ds_meta: dict, member_meta: dict) -> dict:
    """Shared template for BERT base / BERT small / DistilBERT."""
    cfg = {
        "data_dir": f"data_nn/{ds}",
        "data_name": ds,
        "seed": 1,
        "silent": False,
        "epochs": 15,
        "batch_size": member_meta["batch_size"],
        "eval_batch_size": member_meta["eval_batch_size"],
        "optimizer": "adamw",
        "learning_rate": 2.0e-5,
        "weight_decay": 0,
        "patience": 5,
        "max_seq_length": ds_meta["max_seq_length"],
        "monitor_metrics": ["Micro-F1", "Macro-F1"],
        "val_metric": ds_meta["val_metric"],
        "model_name": "BERT",
        "network_config": {
            "lm_weight": member_meta["lm_weight"],
            "dropout": 0.1,
        },
        "merge_train_val": False,
        "save_k_predictions": 1,
        "add_special_tokens": True,
        "data_format": "txt",
        "min_vocab_freq": 1,
        "include_test_labels": True,
    }
    if member_meta["accumulate_grad_batches"] > 1:
        cfg["accumulate_grad_batches"] = member_meta["accumulate_grad_batches"]
    if member_meta["fp16"]:
        cfg["precision"] = 16
    if not ds_meta["multilabel"]:
        cfg["enable_ce_loss"] = True
        cfg["multi_class"] = True
    else:
        cfg["multi_class"] = False
    return cfg


def write_yaml(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)
    print(f"  wrote {path.relative_to(ROOT)}")


def main():
    print(f"Project root: {ROOT}\n")
    n_written = 0
    for member_dir, member_meta in MEMBERS.items():
        member_path = ROOT / "experiments" / member_dir
        print(f"=== {member_dir} ===")
        for ds, ds_meta in DATASETS.items():
            for method in member_meta["methods"]:
                target = member_path / "config" / ds / f"{method}.yml"
                if method == "thresholding":
                    cfg = thresholding_config(ds, ds_meta)
                elif method in ("bert_base", "bert_small", "distilbert"):
                    cfg = bert_family_config(ds, ds_meta, member_meta)
                else:
                    raise ValueError(f"Unknown method: {method}")
                write_yaml(target, cfg)
                n_written += 1
        print()

    print(f"Generated {n_written} config files.")
    if n_written != 12:
        print(f"WARNING: expected 12 files, got {n_written}")
        sys.exit(1)


if __name__ == "__main__":
    main()
