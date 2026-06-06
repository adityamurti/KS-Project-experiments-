"""
Generate 3 member notebooks from a shared template.

Each notebook is structured the same way:
  Stage 0: Environment + checkpoint helpers (per-member WORKING_DIR)
  Stage 1: Clone repo + install deps + patch source files
  Stage 2: Generate data (UNFAIR-ToS drop, AG News, DBpedia 100K)
  Stage 3: Method-specific training (varies per member)
  Stage 4: Capture metrics, run inference latency, write CSV
  Stage 5: Final checkpoint summary

Member matrix:
  Fikri  (3070 Ti):    Linear thresholding + BERT base   [LOCAL VSCode]
  Aditya (3050 Laptop): DistilBERT                       [LOCAL VSCode]
  Ardea  (Colab T4):   BERT small                        [COLAB]

Run once at project setup:
    python scripts/_generate_notebooks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------- Notebook helpers ----------------

def md(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source if isinstance(source, list) else [source],
    }


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source if isinstance(source, list) else [source],
    }


def build_notebook(cells, kernel="python3"):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": kernel,
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ---------------- Member configurations ----------------

MEMBERS = {
    "fikri_3070ti": {
        "display_name": "Fikri (3070 Ti, 8GB VRAM)",
        "default_working_dir": r"C:\\Users\\Fikri\\KS-Local",
        "is_colab": False,
        "hardware_label": "rtx3070ti",
        "methods": [
            ("thresholding", "Linear SVM thresholding (CPU)"),
            ("bert_base", "BERT base tuned (GPU)"),
        ],
        "lm_weight": "bert-base-uncased",
        "skip_install_torch": True,  # Local user already has torch
    },
    "aditya_3050laptop": {
        "display_name": "Aditya (3050 Laptop, 4GB VRAM)",
        "default_working_dir": r"C:\\Users\\Aditya\\KS-Local",
        "is_colab": False,
        "hardware_label": "rtx3050laptop",
        "methods": [
            ("distilbert", "DistilBERT tuned (GPU, FP16, grad_accum=2)"),
        ],
        "lm_weight": "distilbert-base-uncased",
        "skip_install_torch": True,
    },
    "ardea_colab": {
        "display_name": "Ardea (Colab T4, 16GB VRAM)",
        "default_working_dir": "/content/drive/MyDrive/KS-Proyek/experiments/ardea_colab/local_workspace",
        "is_colab": True,
        "hardware_label": "colab_t4",
        "methods": [
            ("bert_small", "BERT small tuned (GPU)"),
        ],
        "lm_weight": "prajjwal1/bert-small",
        "skip_install_torch": False,  # Colab will install torch
    },
}

DATASETS = ["unfair_tos", "ag_news", "dbpedia"]
MULTILABEL = {"unfair_tos"}


# ---------------- Stage cell builders ----------------

def stage0_cells(member_key, member):
    name = member["display_name"]
    wd = member["default_working_dir"]
    is_colab = member["is_colab"]

    intro = f"""# KS-Proyek: {name}

**Replication of Lin et al. (ACL 2023)** "Linear Classifier: An Often-Forgotten Baseline for Text Classification" with domain-transfer extension.

- Paper: https://aclanthology.org/2023.acl-short.160/
- Code base: https://github.com/JamesLYC88/text_classification_baseline_code

## Scope for this notebook

| Datasets | Methods | Hardware |
|---|---|---|
| UNFAIR-ToS (multi-label, drop unlabeled) + AG News (multi-class) + DBpedia 100K (multi-class) | {', '.join(m for m, _ in member['methods'])} | {name.split('(')[1].rstrip(')')} |

**Hyperparameter recipe (paper Table 8/9, applied uniformly):**
- lr=2e-5, weight_decay=0, dropout=0.1
- epochs=15, patience=5, optimizer=adamw, max_seq_length=128
- 1 seed (seed=1), no HP search

**Storage convention:**
- This notebook lives in Google Drive (`KS-Proyek/experiments/{member_key}/`)
- Heavy artifacts (clone, data, runs) live in `WORKING_DIR` below
- Results CSV written to `KS-Proyek/shared_results/{member_key.split('_')[0]}_metrics.csv`
"""

    setup = f'''# ============================================================
# STAGE 0: Environment, paths, checkpoint helpers
# ============================================================
# {name}

import json, os, subprocess, sys, time
from pathlib import Path

# -------- Detect Colab vs Local --------
try:
    from google.colab import drive  # noqa: F401
    IS_COLAB = True
except Exception:
    IS_COLAB = False

print(f"Environment: {{'Colab' if IS_COLAB else 'Local'}}")
'''

    if is_colab:
        setup += '''
# Mount Drive (idempotent)
if IS_COLAB:
    from google.colab import drive as _drive
    _drive.mount("/content/drive", force_remount=False)
'''

    setup += f'''
# WORKING_DIR is where heavy artifacts go (clone, data, runs).
# For Local members: a path on local SSD (NOT inside Drive sync folder).
# For Colab member: a path inside Drive (Colab has no persistent local SSD).
WORKING_DIR = Path(r"{wd}")
WORKING_DIR.mkdir(parents=True, exist_ok=True)

# PROJECT_ROOT is where this notebook + config + shared_results live.
# Auto-detect: assume this notebook lives at
#   <PROJECT_ROOT>/experiments/<member>/notebook.ipynb
NOTEBOOK_DIR = Path.cwd()
PROJECT_ROOT = NOTEBOOK_DIR.parent.parent

# Paths
CODE_DIR    = WORKING_DIR / "text_classification_baseline_code"
CKPT_DIR    = NOTEBOOK_DIR / "checkpoints"
LOG_DIR     = WORKING_DIR / "logs"
SHARED_DIR  = PROJECT_ROOT / "shared_results"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
CONFIG_DIR  = NOTEBOOK_DIR / "config"

for d in (CKPT_DIR, LOG_DIR, SHARED_DIR):
    d.mkdir(parents=True, exist_ok=True)

print(f"NOTEBOOK_DIR : {{NOTEBOOK_DIR}}")
print(f"PROJECT_ROOT : {{PROJECT_ROOT}}")
print(f"WORKING_DIR  : {{WORKING_DIR}}")
print(f"CODE_DIR     : {{CODE_DIR}}")
print(f"SHARED_DIR   : {{SHARED_DIR}}")

MEMBER_KEY      = "{member_key}"
MEMBER_NAME     = MEMBER_KEY.split("_")[0]
HARDWARE_LABEL  = "{member['hardware_label']}"
LM_WEIGHT       = "{member['lm_weight']}"
METRICS_CSV     = SHARED_DIR / f"{{MEMBER_NAME}}_metrics.csv"

# -------- Checkpoint helpers --------
def is_done(name):
    return (CKPT_DIR / f"{{name}}.done").exists()

def mark_done(name, meta=None):
    payload = {{"name": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "meta": meta or {{}} }}
    (CKPT_DIR / f"{{name}}.done").write_text(json.dumps(payload, indent=2),
                                              encoding="utf-8")

def run_cmd(name, cmd, cwd=None, force=False, timeout_sec=None, env_extra=None):
    """Run a shell command, stream to log file. Returns True on success."""
    if is_done(name) and not force:
        print(f"[SKIP] {{name}} already done")
        return True
    log_file = LOG_DIR / f"{{name}}.log"
    print(f"[RUN ] {{name}}")
    print(f"  CMD: {{cmd}}")
    print(f"  LOG: {{log_file}}")
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    try:
        with log_file.open("w", encoding="utf-8") as f:
            proc = subprocess.run(
                cmd, shell=True,
                cwd=str(cwd) if cwd else None,
                stdout=f, stderr=subprocess.STDOUT,
                text=True, timeout=timeout_sec, env=env,
            )
    except subprocess.TimeoutExpired:
        print(f"[FAIL] {{name}}: TIMEOUT after {{timeout_sec}}s")
        return False
    except Exception as e:
        print(f"[FAIL] {{name}}: {{e}}")
        return False
    if proc.returncode != 0:
        print(f"[FAIL] {{name}}: exit {{proc.returncode}}")
        try:
            tail = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            print("--- last 25 log lines ---")
            for line in tail:
                print(f"  {{line}}")
        except Exception:
            pass
        return False
    mark_done(name, {{"cmd": cmd}})
    print(f"[DONE] {{name}}")
    return True

# Ensure config/scripts visible
print(f"\\nCONFIG_DIR  : {{CONFIG_DIR}}")
print(f"  exists?    : {{CONFIG_DIR.exists()}}")
print(f"SCRIPTS_DIR : {{SCRIPTS_DIR}}")
print(f"  exists?    : {{SCRIPTS_DIR.exists()}}")

# -------- Checkpoint status overview --------
print("\\n=== Checkpoint status ===")
done_files = sorted(CKPT_DIR.glob("*.done"))
if done_files:
    for c in done_files:
        print(f"  [x] {{c.stem}}")
else:
    print("  (no checkpoints yet -- fresh run)")
'''

    return [md([intro]), md(["---\n", "## Stage 0 - Environment, paths, checkpoint helpers"]), code([setup])]


def stage1_cells(member):
    is_colab = member["is_colab"]

    md1 = md([
        "---\n",
        "## Stage 1 - Clone repo, install deps, patch source\n",
        "\n",
        "**Stage 1a:** Clone the original Lin et al. repo into `WORKING_DIR/text_classification_baseline_code/`.\n",
        "\n",
        "**Stage 1b:** Install pinned-compromise dependencies. The repo's original pins (`torch 1.12 + pl 1.6.5 + transformers 4.23 + liblinear-multicore 2.45`) no longer install cleanly. We use:\n",
        "- `pytorch-lightning==1.9.5` (keeps `gpus=` Trainer API)\n",
        "- `transformers==4.35.0`\n",
        "- `liblinear-official==2.47`\n",
        "- `datasets>=2.18`, `numpy<2.1`, `scikit-learn>=1.1`\n",
        "\n",
        "**Stage 1c:** Patch `linear.py` (numpy 2 + drop `-m` flag), `nn_utils.py` (Lightning seed import + deterministic='warn'), `data_utils.py` (lazy torchtext import). All patches are idempotent.\n",
    ])

    clone = '''# ============================================================
# STAGE 1a: Clone repository
# ============================================================
REPO_URL = "https://github.com/JamesLYC88/text_classification_baseline_code.git"

if not (CODE_DIR / "main.py").exists():
    CODE_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning {REPO_URL} -> {CODE_DIR}")
    import shutil
    if CODE_DIR.exists():
        shutil.rmtree(CODE_DIR)
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(CODE_DIR)],
                   check=True)
else:
    print(f"Repo already present at {CODE_DIR}")

print("\\nContents:")
for p in sorted(CODE_DIR.iterdir())[:15]:
    print(f"  {p.name}")
'''

    install_extra = ""
    if is_colab:
        install_extra = "    !pip install -q torch==2.1.0 torchvision torchaudio\n"

    install = f'''# ============================================================
# STAGE 1b: Install pinned-compromise dependencies
# ============================================================
# IMPORTANT: this notebook assumes a working Python 3.10 env with torch
# already available (Colab pre-installs torch; local users should have a
# conda/venv env with torch+CUDA matching their GPU).

import importlib

PKGS = [
    "pytorch-lightning==1.9.5",
    "transformers==4.35.0",
    "liblinear-official==2.47",
    "datasets>=2.18.0",
    "scikit-learn>=1.1",
    "scipy>=1.9",
    "PyYAML>=6.0",
    "tqdm>=4.64",
    "nltk>=3.7",
    "pandas>=1.5",
    "numpy<2.1",
    "matplotlib>=3.5",
    "seaborn>=0.12",
    "psutil>=5.9",
]

if not is_done("01b_install"):
{install_extra}    cmd = f"{{sys.executable}} -m pip install -q " + " ".join(f'"{{p}}"' for p in PKGS)
    print(f"Running: {{cmd}}\\n")
    rc = os.system(cmd)
    print(f"\\nExit: {{rc}}")
    if rc == 0:
        mark_done("01b_install")

print("\\n=== Verification ===")
for mod in ["torch", "transformers", "pytorch_lightning", "datasets",
            "sklearn", "scipy", "yaml", "nltk", "psutil"]:
    try:
        m = importlib.import_module(mod)
        print(f"  {{mod:<22}} {{getattr(m, '__version__', '(no __version__)')}}")
    except Exception as e:
        print(f"  {{mod:<22}} FAILED: {{e}}")

import torch as _torch
print(f"\\n  CUDA available: {{_torch.cuda.is_available()}}")
if _torch.cuda.is_available():
    print(f"  GPU           : {{_torch.cuda.get_device_name(0)}}")
    print(f"  VRAM          : {{_torch.cuda.get_device_properties(0).total_memory/1e9:.2f}} GB")

try:
    from liblinear.liblinearutil import train as _ll_train  # noqa: F401
    print("  liblinear     : OK")
except Exception as e:
    print(f"  liblinear     : FAILED: {{e}}")
'''

    patch = '''# ============================================================
# STAGE 1c: Patch repo source for modern dependency stack
# ============================================================
# Idempotent patches written behind a marker comment.

import re as _re

PATCH_MARKER = "# PATCHED_FOR_MODERN_STACK"

def _patch_file(path, transforms, marker_comment=None):
    if not path.exists():
        print(f"  [skip] {path.name} (not found)")
        return
    src = path.read_text(encoding="utf-8")
    if marker_comment and marker_comment in src:
        print(f"  [skip] {path.name} (already patched)")
        return
    new = src
    applied = []
    for name, fn in transforms:
        cand = fn(new)
        if cand != new:
            applied.append(name)
            new = cand
    if new != src:
        if marker_comment:
            new = marker_comment + "\\n" + new
        path.write_text(new, encoding="utf-8")
        print(f"  [ok  ] {path.name}: {', '.join(applied)}")
    else:
        print(f"  [skip] {path.name} (no change needed)")

def _patch_linear(src):
    src = src.replace("np.Inf", "np.inf")
    src = _re.sub(
        r"    if not '-m' in options:\\s*\\n\\s*options \\+= f' -m \\{int\\(os\\.cpu_count\\(\\) / 2\\)\\}'\\s*\\n",
        "    # -m flag removed (liblinear-official does not support multicore)\\n",
        src,
    )
    return src

def _patch_nn_utils(src):
    src = src.replace(
        "from pytorch_lightning.utilities.seed import seed_everything",
        "try:\\n"
        "    from pytorch_lightning.utilities.seed import seed_everything\\n"
        "except ImportError:  # PL >= 2.0\\n"
        "    from pytorch_lightning import seed_everything",
    )
    src = src.replace("deterministic=True", "deterministic='warn'")
    return src

def _patch_data_utils(src):
    old = "from torchtext.vocab import build_vocab_from_iterator, pretrained_aliases"
    new = (
        "try:\\n"
        "    from torchtext.vocab import build_vocab_from_iterator, pretrained_aliases\\n"
        "except ImportError:\\n"
        "    build_vocab_from_iterator = None\\n"
        "    pretrained_aliases = None"
    )
    return src.replace(old, new)

def _patch_bert_to_automodel(src):
    """Switch BertModel.from_pretrained -> AutoModel.from_pretrained.

    Required for DistilBERT / BertSmall to load through the same code path."""
    if "AutoModel" in src and "from_pretrained" in src:
        # Heuristic: replace the explicit BertModel call with AutoModel.
        src = src.replace(
            "from transformers import BertModel",
            "from transformers import AutoModel  # patched: was BertModel",
        )
        src = src.replace("BertModel.from_pretrained", "AutoModel.from_pretrained")
    return src

patches = [
    (CODE_DIR / "libmultilabel/linear/linear.py",
     [("np.Inf->np.inf + remove -m", _patch_linear)],
     PATCH_MARKER + " linear.py"),
    (CODE_DIR / "libmultilabel/nn/nn_utils.py",
     [("seed import + deterministic=warn", _patch_nn_utils)],
     PATCH_MARKER + " nn_utils.py"),
    (CODE_DIR / "libmultilabel/nn/data_utils.py",
     [("torchtext optional", _patch_data_utils)],
     PATCH_MARKER + " data_utils.py"),
    (CODE_DIR / "libmultilabel/nn/networks/bert.py",
     [("BertModel -> AutoModel", _patch_bert_to_automodel)],
     PATCH_MARKER + " bert.py"),
]

print("Applying repo patches:")
for path, transforms, marker in patches:
    _patch_file(path, transforms, marker)

mark_done("01c_patch")
'''

    return [
        md1,
        code([clone]),
        code([install]),
        code([patch]),
    ]


def stage2_cells(member):
    """Stage 2: copy data-gen scripts and run them with WORKING_DIR."""
    md2 = md([
        "---\n",
        "## Stage 2 - Generate data (UNFAIR-ToS, AG News, DBpedia 100K)\n",
        "\n",
        "Each generator writes `data_linear/` and `data_nn/` into `WORKING_DIR/<dataset>/`.\n",
        "\n",
        "- **UNFAIR-ToS:** drop ~5% zero-label samples (project decision; minor deviation from Lin et al.)\n",
        "- **AG News:** full 120K train + 7.6K test, 90/10 stratified split for nn format\n",
        "- **DBpedia:** stratified subset 100K train (7,143/class), full 70K test\n",
    ])

    cell = '''# ============================================================
# STAGE 2: Generate data via shared scripts
# ============================================================

scripts = [
    ("02a_unfair_tos", SCRIPTS_DIR / "generate_unfair_tos_drop.py"),
    ("02b_ag_news",    SCRIPTS_DIR / "generate_ag_news_data.py"),
    ("02c_dbpedia",    SCRIPTS_DIR / "generate_dbpedia_data.py"),
]

for stage, script in scripts:
    if not script.exists():
        print(f"[FAIL] {stage}: script not found at {script}")
        continue
    cmd = f'"{sys.executable}" "{script}" --working-dir "{WORKING_DIR}"'
    run_cmd(stage, cmd, timeout_sec=3600)

# Verify
print("\\n=== Data verification ===")
for ds in ["unfair_tos", "ag_news", "dbpedia"]:
    for fmt in ("data_linear", "data_nn"):
        d = WORKING_DIR / fmt / ds
        if d.exists():
            counts = {f.name: sum(1 for _ in f.open(encoding="utf-8"))
                      for f in sorted(d.glob("*.txt"))}
            print(f"  {fmt}/{ds:<11}: {counts}")
        else:
            print(f"  {fmt}/{ds:<11}: MISSING")

mark_done("02_data")
'''

    return [md2, code([cell])]


def stage3_cells(member, member_key):
    """Stage 3: training cells per method."""
    cells = [md([
        "---\n",
        "## Stage 3 - Training\n",
        "\n",
        "Method-specific training. Each (dataset, method) tuple is one stage with its own checkpoint.\n",
    ])]

    for method, label in member["methods"]:
        is_linear = method == "thresholding"
        cells.append(md([f"### Stage 3 - {label}\n"]))

        if is_linear:
            train_cell = '''# ============================================================
# STAGE 3 (linear): Linear SVM thresholding
# ============================================================

MULTILABEL = {"unfair_tos"}
DATASETS = ["unfair_tos", "ag_news", "dbpedia"]

import time, json

# main.py expects to be run from CODE_DIR; configs reference data_dir relative to CODE_DIR
# We symlink (or copy) data_linear/data_nn from WORKING_DIR -> CODE_DIR each session.
import os, shutil
for fmt in ("data_linear", "data_nn"):
    src = WORKING_DIR / fmt
    dst = CODE_DIR / fmt
    if dst.exists() and dst.is_symlink():
        continue
    if dst.exists():
        # Remove pre-existing dir from earlier runs
        shutil.rmtree(dst)
    try:
        os.symlink(src, dst, target_is_directory=True)
        print(f"  symlinked {dst} -> {src}")
    except (OSError, NotImplementedError):
        # Windows non-admin: fall back to copy (slow but works)
        shutil.copytree(src, dst)
        print(f"  copied    {src} -> {dst}")

for ds in DATASETS:
    stage = f"03_thresholding_{ds}"
    cfg_src = CONFIG_DIR / ds / "thresholding.yml"
    cfg_dst = CODE_DIR / "config" / ds / "thresholding.yml"
    cfg_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_src, cfg_dst)

    flag_extra = ""
    if ds not in MULTILABEL:
        flag_extra = "--multi_class"

    cmd = (f'"{sys.executable}" main.py '
           f'--config config/{ds}/thresholding.yml '
           f'--linear_technique thresholding '
           f'--seed 1 {flag_extra}')

    t0 = time.perf_counter()
    ok = run_cmd(stage, cmd, cwd=CODE_DIR, timeout_sec=7200)
    elapsed = time.perf_counter() - t0
    print(f"  ELAPSED: {elapsed:.1f}s")

    if ok:
        # Capture metrics via shared script
        # Find the most recent run for this dataset+method
        runs = CODE_DIR / "runs"
        candidates = sorted(
            (r for r in runs.iterdir()
             if r.is_dir() and ds in r.name and "thresholding" in r.name),
            key=lambda p: p.stat().st_mtime, reverse=True
        )
        if candidates:
            log_cmd = (f'"{sys.executable}" "{SCRIPTS_DIR / "log_metrics.py"}" '
                       f'--run-dir "{candidates[0]}" '
                       f'--member {MEMBER_NAME} '
                       f'--dataset {ds} '
                       f'--method thresholding '
                       f'--hardware cpu_only '
                       f'--seed 1 '
                       f'--csv-path "{METRICS_CSV}"')
            os.system(log_cmd)
'''
            cells.append(code([train_cell]))
        else:
            # BERT family training cell
            method_label = method
            multi_class_flag = "--multi_class --enable_ce_loss"

            train_cell = f'''# ============================================================
# STAGE 3 ({method}): {label}
# ============================================================
# Captures peak VRAM via torch.cuda.max_memory_allocated() snapshot.

MULTILABEL = {{"unfair_tos"}}
DATASETS = ["unfair_tos", "ag_news", "dbpedia"]
HARDWARE_LABEL = "{member['hardware_label']}"

import time, json, os, shutil
import torch

# Symlink/copy data into CODE_DIR (idempotent)
for fmt in ("data_linear", "data_nn"):
    src = WORKING_DIR / fmt
    dst = CODE_DIR / fmt
    if dst.exists() and dst.is_symlink():
        continue
    if dst.exists():
        shutil.rmtree(dst)
    try:
        os.symlink(src, dst, target_is_directory=True)
        print(f"  symlinked {{dst}} -> {{src}}")
    except (OSError, NotImplementedError):
        shutil.copytree(src, dst)
        print(f"  copied    {{src}} -> {{dst}}")

for ds in DATASETS:
    stage = f"03_{method}_{{ds}}"
    cfg_src = CONFIG_DIR / ds / "{method}.yml"
    cfg_dst = CODE_DIR / "config" / ds / "{method}.yml"
    cfg_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_src, cfg_dst)

    flag_extra = ""
    if ds not in MULTILABEL:
        flag_extra = "{multi_class_flag}"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    cmd = (f'"{{sys.executable}}" main.py '
           f'--config config/{{ds}}/{method}.yml '
           f'--seed 1 {{flag_extra}}')

    t0 = time.perf_counter()
    ok = run_cmd(stage, cmd, cwd=CODE_DIR, timeout_sec=28800)
    elapsed = time.perf_counter() - t0
    print(f"  ELAPSED: {{elapsed:.1f}}s")

    peak_vram_mb = None
    if torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"  PEAK VRAM (in-process): {{peak_vram_mb:.1f}} MB")
        # NOTE: subprocess training does not share CUDA stats with us.
        # Real peak captured by main.py's logger if it logs torch.cuda.max_memory.
        # Fallback: parse from log file or accept None.

    if ok:
        runs = CODE_DIR / "runs"
        candidates = sorted(
            (r for r in runs.iterdir()
             if r.is_dir() and ds in r.name and "{method}" in r.name),
            key=lambda p: p.stat().st_mtime, reverse=True
        )
        if candidates:
            run_dir = candidates[0]
            # Compute model params (load model class to count)
            params_total_m = None
            try:
                from transformers import AutoModel
                tmp = AutoModel.from_pretrained(LM_WEIGHT)
                params_total_m = sum(p.numel() for p in tmp.parameters()) / 1e6
                del tmp
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"  WARN: params count failed: {{e}}")

            extra = []
            if params_total_m is not None:
                extra.append(f'--params-total-m {{params_total_m:.4f}}')
                extra.append(f'--params-trainable-m {{params_total_m:.4f}}')

            log_cmd = (f'"{{sys.executable}}" "{{SCRIPTS_DIR / "log_metrics.py"}}" '
                       f'--run-dir "{{run_dir}}" '
                       f'--member {{MEMBER_NAME}} '
                       f'--dataset {{ds}} '
                       f'--method {method} '
                       f'--hardware {{HARDWARE_LABEL}} '
                       f'--seed 1 '
                       f'--csv-path "{{METRICS_CSV}}" '
                       + " ".join(extra))
            os.system(log_cmd)
'''
            cells.append(code([train_cell]))

    return cells


def stage4_cells(member):
    md4 = md([
        "---\n",
        "## Stage 4 - Inference latency benchmark\n",
        "\n",
        "Runs `scripts/benchmark_inference.py` for each trained BERT-family model. Linear SVM latency is captured separately at the end.\n",
    ])

    cell = f'''# ============================================================
# STAGE 4: Inference latency benchmark (BERT-family only)
# ============================================================

import time

DATASETS = ["unfair_tos", "ag_news", "dbpedia"]
BERT_METHODS = [m for m, _ in {member['methods']!r} if m != "thresholding"]
LINEAR_INCLUDED = "thresholding" in [m for m, _ in {member['methods']!r}]

for method in BERT_METHODS:
    for ds in DATASETS:
        stage = f"04_latency_{{method}}_{{ds}}"
        if is_done(stage):
            print(f"[SKIP] {{stage}}")
            continue
        runs = CODE_DIR / "runs"
        candidates = sorted(
            (r for r in runs.iterdir()
             if r.is_dir() and ds in r.name and method in r.name),
            key=lambda p: p.stat().st_mtime, reverse=True
        )
        if not candidates:
            print(f"[SKIP] {{stage}}: no run directory found")
            continue
        run_dir = candidates[0]
        ckpts = list(run_dir.glob("**/*.ckpt"))
        ckpt = ckpts[0] if ckpts else None
        ckpt_arg = f'--checkpoint "{{ckpt}}"' if ckpt else ""

        test_file = WORKING_DIR / "data_nn" / ds / "test.txt"
        cmd = (f'"{{sys.executable}}" "{{SCRIPTS_DIR / "benchmark_inference.py"}}" '
               f'{{ckpt_arg}} '
               f'--tokenizer-name "{{LM_WEIGHT}}" '
               f'--test-file "{{test_file}}" '
               f'--max-seq-length 128 '
               f'--n-warmup 10 --n-measure 100 '
               f'--device cuda')
        # Stream output and parse last line for METRIC mean_latency_ms=...
        log_file = LOG_DIR / f"{{stage}}.log"
        rc = os.system(f'{{cmd}} > "{{log_file}}" 2>&1')
        if rc != 0:
            print(f"[FAIL] {{stage}} (exit {{rc}})")
            continue
        try:
            text = log_file.read_text(encoding="utf-8")
            for ln in text.splitlines():
                if ln.startswith("METRIC mean_latency_ms="):
                    val = float(ln.split("=")[1])
                    print(f"  {{ds}} / {{method}}: {{val:.3f}} ms/sample")
                    break
        except Exception as e:
            print(f"  WARN: parse failed: {{e}}")
        mark_done(stage)
'''

    return [md4, code([cell])]


def stage5_cells(member):
    md5 = md([
        "---\n",
        "## Stage 5 - Final summary & sync to shared_results\n",
        "\n",
        "Print metrics CSV head and mark notebook complete. The CSV at `shared_results/<member>_metrics.csv` is auto-synced via Drive Desktop (Local) or already in Drive (Colab).\n",
    ])

    cell = '''# ============================================================
# STAGE 5: Final summary
# ============================================================

import pandas as pd

if METRICS_CSV.exists():
    df = pd.read_csv(METRICS_CSV)
    print(f"=== {METRICS_CSV} ===")
    print(df.to_string(index=False))
else:
    print(f"WARNING: {METRICS_CSV} not found.")

# Final checkpoint overview
print("\\n=== Checkpoint status (final) ===")
done = sorted(p.stem for p in CKPT_DIR.glob("*.done"))
for s in done:
    print(f"  [x] {s}")
print(f"\\nTotal: {len(done)} stages done.")
print(f"\\nResults sync to: {METRICS_CSV}")
print("\\nDone. Notify other members in group chat that your CSV is up.")
'''

    return [md5, code([cell])]


# ---------------- Build & write notebooks ----------------

def main():
    print(f"Project root: {ROOT}\n")
    for member_key, member in MEMBERS.items():
        cells = []
        cells += stage0_cells(member_key, member)
        cells += stage1_cells(member)
        cells += stage2_cells(member)
        cells += stage3_cells(member, member_key)
        cells += stage4_cells(member)
        cells += stage5_cells(member)

        nb = build_notebook(cells)
        out = ROOT / "experiments" / member_key / "notebook.ipynb"
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        print(f"  wrote {out.relative_to(ROOT)}  ({len(cells)} cells)")

    print("\nDone.")


if __name__ == "__main__":
    main()
