"""
autorun_ardea.py - Unattended training harness for Ardea (BERT-small, GTX 1650).

WHAT THIS DOES
--------------
Runs the REMAINING pipeline (training -> latency -> metrics) for the Ardea
member unattended, so you can leave the laptop running overnight. It reuses the
SAME checkpoints/*.done files as notebook.ipynb, so the two are interchangeable.

It assumes Phase 0 setup (clone + dependency check + source patch + Lightning 2.x
hook patch + absolute-path configs) is ALREADY DONE on disk. It will NEVER re-run
those patch stages, because Stage 1c re-downloads clean source and would undo the
Lightning hook patch. Instead it runs a strict PRE-FLIGHT GUARD and refuses to
start if the repo is not in a trained-ready state.

SAFETY / REPRODUCIBILITY
------------------------
This is graded paper-replication work (seed=1, fixed hyperparameters). Therefore:
  * Canonical configs in experiments/ardea_colab/config/ are GUARDED (sha256+seed).
  * seed / learning_rate / epochs / weight_decay are NEVER changed.
  * The ONLY adaptive change is OOM backoff, applied to a per-run COPY inside the
    cloned repo (not the canonical config): batch_size //= 2 and
    accumulate_grad_batches *= 2 so the EFFECTIVE batch size stays constant (8).
    Capped at 2 steps and fully logged.

FAILURE HANDLING
----------------
  * transient (network / sync / transient CUDA)  -> retry with backoff
  * CUDA out-of-memory                           -> OOM backoff (<=2 steps) then retry
  * timeout                                      -> log + stop that dataset
  * hard code/error                              -> optional guarded agent fix (--agent-fix)
                                                    else stop + log

OUTPUT
------
  * shared_results/autorun_STATUS.md   <- live human-readable status (read this!)
  * local_workspace/logs/*.log         <- per-stage training/latency logs
  * shared_results/agent_fixes/*.diff  <- any AI fix diffs (for your review)
  * shared_results/ardea_metrics.csv   <- final metrics (hardware=gtx1650)

USAGE
-----
    python scripts/autorun_ardea.py              # full overnight run
    python scripts/autorun_ardea.py --smoke      # fast end-to-end self-test (1 epoch, tiny data)
    python scripts/autorun_ardea.py --no-agent-fix
    python scripts/autorun_ardea.py --preflight-only
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (this file lives in <PROJECT_ROOT>/scripts/)
# --------------------------------------------------------------------------
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MEMBER_DIR   = PROJECT_ROOT / "experiments" / "ardea_colab"
WORKING_DIR  = MEMBER_DIR / "local_workspace"
CODE_DIR     = WORKING_DIR / "text_classification_baseline_code"
CKPT_DIR     = MEMBER_DIR / "checkpoints"
CONFIG_DIR   = MEMBER_DIR / "config"
LOG_DIR      = WORKING_DIR / "logs"
SHARED_DIR   = PROJECT_ROOT / "shared_results"
SCRIPTS_DIR  = PROJECT_ROOT / "scripts"

STATUS_FILE  = SHARED_DIR / "autorun_STATUS.md"
METRICS_CSV  = SHARED_DIR / "ardea_metrics.csv"
FIX_DIR      = SHARED_DIR / "agent_fixes"
GUARD_DIR    = CKPT_DIR / "_guard"

PYTHON = sys.executable

# --------------------------------------------------------------------------
# Experiment definition (mirrors notebook Stage 3 / 4)
# --------------------------------------------------------------------------
DATASETS    = ["unfair_tos", "ag_news", "dbpedia"]
MULTILABEL  = {"unfair_tos"}
METHOD      = "bert_small"
LM_WEIGHT   = "prajjwal1/bert-small"
SEED        = 1
LOG_HARDWARE = "rtx3050laptop"   # closest valid value accepted by log_metrics.py
HARDWARE_LABEL = "gtx1650"        # what we actually want in the CSV

# Retry / timeout policy
MAX_TRANSIENT_RETRIES = 4
TRANSIENT_BACKOFF_SEC = [30, 60, 120, 300]
MAX_OOM_STEPS         = 2
MAX_AGENT_ATTEMPTS    = 2
TRAIN_TIMEOUT_SEC     = 12 * 60 * 60   # generous for overnight on a 4GB GPU
LATENCY_TIMEOUT_SEC   = 30 * 60
AGENT_TIMEOUT_SEC     = 20 * 60
# Model used ONLY by the guarded auto-fix layer (opencode run). Scoped here so it
# never affects interactive chat sessions. opus-4.8 lives under the genfity provider,
# whose config model-keys already embed a "genfity/" prefix -> hence the double prefix
# (verified working via `opencode run --model ...` probe).
AGENT_FIX_MODEL       = "genfity/genfity/claude-opus-4.8-thinking"

# Runtime state for status reporting
STATE = {
    "started": None,
    "mode": "full",
    "agent_fix": True,
    "stages": {},     # stage_name -> dict(status, note, retries, oom_steps, started, ended)
    "overall": "init",
}


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str):
    print(f"[{now()}] {msg}", flush=True)


def is_done(name: str) -> bool:
    return (CKPT_DIR / f"{name}.done").exists()


def mark_done(name: str, meta=None):
    payload = {"name": name, "time": now(), "meta": meta or {}}
    (CKPT_DIR / f"{name}.done").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def set_stage(name, **kw):
    s = STATE["stages"].setdefault(
        name, {"status": "pending", "note": "", "retries": 0, "oom_steps": 0,
               "started": None, "ended": None}
    )
    s.update(kw)
    write_status()


def write_status():
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# Autorun Status — Ardea (BERT-small, GTX 1650)")
    lines.append("")
    lines.append(f"- Updated: **{now()}**")
    lines.append(f"- Started: {STATE['started']}")
    lines.append(f"- Mode: `{STATE['mode']}`  |  Agent-fix: `{STATE['agent_fix']}`")
    lines.append(f"- Overall: **{STATE['overall'].upper()}**")
    lines.append("")
    lines.append("| Stage | Status | Retries | OOM steps | Note |")
    lines.append("|---|---|---|---|---|")
    for name, s in STATE["stages"].items():
        note = (s["note"] or "").replace("|", "/").replace("\n", " ")
        if len(note) > 80:
            note = note[:77] + "..."
        lines.append(f"| {name} | {s['status']} | {s['retries']} | {s['oom_steps']} | {note} |")
    lines.append("")
    # Footer guidance
    failed = [n for n, s in STATE["stages"].items() if s["status"] == "failed"]
    if STATE["overall"] == "done":
        lines.append("All stages complete. Check `ardea_metrics.csv`.")
    elif failed:
        lines.append(f"**Needs attention:** {', '.join(failed)}. "
                     "See the matching `local_workspace/logs/<stage>.log`.")
    else:
        lines.append("Running. Safe to re-run this script after a crash — "
                     "finished stages are skipped via `.done` checkpoints.")
    STATUS_FILE.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------
# Failure classification
# --------------------------------------------------------------------------
OOM_PATTERNS = [
    "cuda out of memory", "out of memory", "outofmemoryerror",
    "cublas_status_alloc_failed", "can't allocate memory",
]
TRANSIENT_PATTERNS = [
    "connectionerror", "connection reset", "read timed out", "max retries exceeded",
    "temporary failure in name resolution", "httpsconnectionpool", "connection aborted",
    "remote end closed", "cuda error: unknown error", "name or service not known",
    "503 server error", "502 server error", "timed out", "ssl",
]


def classify_failure(log_text: str) -> str:
    t = log_text.lower()
    if any(p in t for p in OOM_PATTERNS):
        return "oom"
    if any(p in t for p in TRANSIENT_PATTERNS):
        return "transient"
    return "hard"


def tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except Exception:
        return ""


# --------------------------------------------------------------------------
# Subprocess runner
# --------------------------------------------------------------------------
def run_subprocess(cmd, cwd: Path, log_path: Path, timeout: int):
    """Run a command as an ARGUMENT LIST (shell=False) and stream to a log file.

    Using an arg list avoids Windows cmd.exe mangling on paths with spaces (which
    otherwise produces a spurious rc=1 "system cannot find the path specified"
    even when the program actually succeeds).

    Return (returncode_or_None, classification). None rc => timeout.
    """
    env = os.environ.copy()
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONWARNINGS"] = "ignore"
    shown = subprocess.list2cmdline(cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        f.write(f"# CMD: {shown}\n# CWD: {cwd}\n# START: {now()}\n\n")
        f.flush()
        try:
            proc = subprocess.run(
                cmd, shell=False, cwd=str(cwd),
                stdout=f, stderr=subprocess.STDOUT, text=True,
                timeout=timeout, env=env,
            )
        except subprocess.TimeoutExpired:
            f.write(f"\n# TIMEOUT after {timeout}s\n")
            return None, "timeout"
    if proc.returncode == 0:
        return 0, "ok"
    return proc.returncode, classify_failure(tail(log_path, 80))


# --------------------------------------------------------------------------
# Pre-flight guard: refuse to start unless repo is trained-ready
# --------------------------------------------------------------------------
def preflight() -> list:
    errors = []

    if not CODE_DIR.exists():
        errors.append(f"Repo not cloned: {CODE_DIR}. Run notebook Stage 1a first.")
        return errors

    model_py = CODE_DIR / "libmultilabel" / "nn" / "model.py"
    if not model_py.exists():
        errors.append(f"Missing {model_py}. Re-run notebook Stage 1c.")
    else:
        txt = model_py.read_text(encoding="utf-8", errors="replace")
        if "on_validation_epoch_end" not in txt:
            errors.append("model.py missing on_validation_epoch_end "
                          "(Lightning 2.x patch). Re-run notebook Cell 19. "
                          "DO NOT let this script re-patch.")
        if re.search(r"^    def validation_epoch_end\(", txt, flags=re.MULTILINE):
            errors.append("model.py still has Lightning 1.x validation_epoch_end. "
                          "Re-run notebook Cell 19.")

    # bert.py must use an Auto* loader (works for prajjwal1/bert-small), NOT the
    # bare BertModel.from_pretrained. Upstream may already use
    # AutoModelForSequenceClassification, so accept any "AutoModel" variant.
    bert_py = CODE_DIR / "libmultilabel" / "nn" / "networks" / "bert.py"
    if bert_py.exists():
        bert_txt = bert_py.read_text(encoding="utf-8", errors="replace")
        if "AutoModel" not in bert_txt and "BertModel.from_pretrained" in bert_txt:
            errors.append("bert.py still uses bare BertModel.from_pretrained "
                          "(not Auto*). Re-run notebook Stage 1c.")

    # Configs present with absolute, existing data paths
    try:
        import yaml
    except Exception:
        errors.append("PyYAML not importable in this interpreter.")
        return errors

    for ds in DATASETS:
        cfg = CONFIG_DIR / ds / f"{METHOD}.yml"
        if not cfg.exists():
            errors.append(f"Config missing: {cfg}. Re-run notebook Cell 15.")
            continue
        obj = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        if obj.get("seed") != SEED:
            errors.append(f"{ds}: seed != {SEED} (got {obj.get('seed')}).")
        for key in ("train_path", "val_path", "test_path"):
            val = obj.get(key)
            if not val:
                errors.append(f"{ds}: config missing {key}. Re-run notebook Cell 15.")
                continue
            p = Path(val)
            if not p.is_absolute() or not p.exists():
                errors.append(f"{ds}: {key} not an existing absolute path: {val}")

    # CUDA available
    try:
        import torch
        if not torch.cuda.is_available():
            errors.append("CUDA not available in this interpreter. "
                          "Activate .venv-ardea before running.")
    except Exception as e:
        errors.append(f"torch import failed: {e}")

    return errors


# --------------------------------------------------------------------------
# OOM backoff on the per-run COPY (never the canonical config)
# --------------------------------------------------------------------------
def apply_oom_backoff(copy_cfg: Path, step: int) -> str:
    import yaml
    obj = yaml.safe_load(copy_cfg.read_text(encoding="utf-8"))
    old_bs = int(obj.get("batch_size", 8))
    old_acc = int(obj.get("accumulate_grad_batches", 1))
    new_bs = max(1, old_bs // 2)
    new_acc = old_acc * 2
    obj["batch_size"] = new_bs
    obj["accumulate_grad_batches"] = new_acc
    if "eval_batch_size" in obj:
        obj["eval_batch_size"] = max(1, int(obj["eval_batch_size"]) // 2)
    copy_cfg.write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True),
                        encoding="utf-8")
    msg = (f"OOM backoff step {step}: batch_size {old_bs}->{new_bs}, "
           f"accumulate_grad_batches {old_acc}->{new_acc} "
           f"(effective batch kept = {new_bs * new_acc})")
    log("  " + msg)
    return msg


def build_train_cmd(ds: str, copy_rel: str, smoke: bool) -> list:
    cmd = [PYTHON, "main.py", "--config", copy_rel, "--seed", str(SEED)]
    if ds not in MULTILABEL:
        cmd += ["--multi_class", "--enable_ce_loss"]
    if smoke:
        cmd += ["--epochs", "1", "--limit_train_batches", "0.02",
                "--limit_val_batches", "0.05", "--limit_test_batches", "0.05"]
    return cmd


# --------------------------------------------------------------------------
# Guarded agent fix (Phase 2)
# --------------------------------------------------------------------------
def try_agent_fix(ds: str, stage: str, log_path: Path, attempt: int) -> bool:
    """Invoke opencode headless to fix a hard error, guarding configs/seed.
    Returns True if a fix was applied cleanly (caller should retry training)."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    from agent_fix_guard import Guard

    if shutil.which("opencode") is None:
        log("  agent-fix: 'opencode' not on PATH; skipping.")
        return False

    FIX_DIR.mkdir(parents=True, exist_ok=True)
    guard = Guard(CONFIG_DIR, GUARD_DIR, expected_seed=SEED)
    guard.snapshot()

    err = tail(log_path, 60)
    prompt = (
        "You are fixing a Python training pipeline that FAILED. This is a graded "
        "academic paper replication, so you MUST obey these hard rules:\n"
        "1. DO NOT change any YAML config files anywhere.\n"
        "2. DO NOT change the random seed, learning rate, epochs, or batch size.\n"
        "3. Only fix genuine code/import/compatibility bugs in the Python source "
        "under libmultilabel/ or main.py in THIS directory.\n"
        "4. Make the smallest change that fixes the error. Do not refactor.\n\n"
        f"The failing command was training dataset '{ds}'. Here is the error tail:\n\n"
        f"{err}\n\n"
        "Diagnose and fix only the code defect. If the error is an out-of-memory or "
        "network problem, make NO changes (those are handled elsewhere)."
    )

    # capture git baseline (CODE_DIR is a clone)
    def git(args):
        try:
            return subprocess.run(["git"] + args, cwd=str(CODE_DIR),
                                  capture_output=True, text=True, timeout=60).stdout
        except Exception:
            return ""

    log(f"  agent-fix attempt {attempt}: invoking opencode "
        f"(model={AGENT_FIX_MODEL}, timeout {AGENT_TIMEOUT_SEC}s)...")
    agent_log = LOG_DIR / f"{stage}_agentfix{attempt}.log"
    rc, _ = run_subprocess(["opencode", "run", "--model", AGENT_FIX_MODEL, prompt],
                           cwd=CODE_DIR,
                           log_path=agent_log, timeout=AGENT_TIMEOUT_SEC)

    violations = guard.verify()
    if violations:
        log("  agent-fix VIOLATED config/seed guard -> restoring and rejecting fix:")
        for rel, reason in violations:
            log(f"    ! {rel}: {reason}")
        guard.restore()
        return False

    # Record the diff for human review
    diff = git(["diff"])
    diff_path = FIX_DIR / f"{stage}_attempt{attempt}.diff"
    diff_path.write_text(diff or "(no textual diff captured)\n", encoding="utf-8")

    if not diff.strip():
        log("  agent-fix made no source changes; not retrying on that basis.")
        return False

    log(f"  agent-fix applied changes (saved diff -> {diff_path}). Will retry.")
    return True


# --------------------------------------------------------------------------
# Stage 3: train one dataset (retry + OOM backoff + optional agent fix)
# --------------------------------------------------------------------------
def train_one(ds: str, smoke: bool) -> bool:
    suffix = "smoke" if smoke else "gpu"
    stage = f"03_bert_small_{suffix}_{ds}"
    if is_done(stage) and not smoke:
        set_stage(stage, status="done", note="already done (skipped)")
        log(f"[SKIP] {stage}")
        return True

    set_stage(stage, status="running", started=now(), note="preparing config copy")

    # Fresh per-run copy from canonical config (canonical stays guarded/untouched)
    cfg_src = CONFIG_DIR / ds / f"{METHOD}.yml"
    cfg_dst = CODE_DIR / "config" / ds / f"{METHOD}.yml"
    cfg_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_src, cfg_dst)
    copy_rel = f"config/{ds}/{METHOD}.yml"

    transient_retry = 0
    oom_step = 0
    agent_attempt = 0

    while True:
        log_path = LOG_DIR / f"{stage}.log"
        cmd = build_train_cmd(ds, copy_rel, smoke)
        log(f"[RUN ] {stage}: {subprocess.list2cmdline(cmd)}")
        t0 = time.perf_counter()
        rc, cls = run_subprocess(cmd, cwd=CODE_DIR, log_path=log_path,
                                 timeout=TRAIN_TIMEOUT_SEC)
        elapsed = time.perf_counter() - t0

        if rc == 0:
            note = f"trained OK in {elapsed/60:.1f} min"
            if oom_step:
                note += f"; OOM backoff x{oom_step}"
            set_stage(stage, status="done", ended=now(), note=note)
            if not smoke:
                mark_done(stage, {"cmd": cmd, "oom_steps": oom_step,
                                  "elapsed_sec": round(elapsed, 1)})
            log(f"[DONE] {stage}: {note}")
            return True

        # Failure path
        log(f"[FAIL] {stage}: rc={rc} class={cls}")
        log("  --- log tail ---\n" + tail(log_path, 15))

        if cls == "oom":
            if oom_step >= MAX_OOM_STEPS:
                set_stage(stage, status="failed", ended=now(),
                          note=f"OOM persists after {oom_step} backoff steps")
                log(f"[STOP] {stage}: OOM not resolved after {MAX_OOM_STEPS} steps")
                return False
            oom_step += 1
            note = apply_oom_backoff(cfg_dst, oom_step)
            set_stage(stage, status="running", oom_steps=oom_step, note=note)
            continue

        if cls == "transient":
            if transient_retry >= MAX_TRANSIENT_RETRIES:
                set_stage(stage, status="failed", ended=now(),
                          note=f"transient failure persisted ({transient_retry} retries)")
                return False
            wait = TRANSIENT_BACKOFF_SEC[min(transient_retry, len(TRANSIENT_BACKOFF_SEC) - 1)]
            transient_retry += 1
            set_stage(stage, status="running", retries=transient_retry,
                      note=f"transient; backoff {wait}s then retry")
            log(f"  transient -> sleeping {wait}s before retry {transient_retry}")
            time.sleep(wait)
            continue

        if cls == "timeout":
            set_stage(stage, status="failed", ended=now(),
                      note=f"timeout after {TRAIN_TIMEOUT_SEC/3600:.0f}h")
            return False

        # hard error
        if STATE["agent_fix"] and agent_attempt < MAX_AGENT_ATTEMPTS:
            agent_attempt += 1
            set_stage(stage, status="running",
                      note=f"hard error; agent-fix attempt {agent_attempt}")
            fixed = try_agent_fix(ds, stage, log_path, agent_attempt)
            if fixed:
                # re-copy config in case agent (wrongly) touched the repo copy;
                # canonical is guarded so this restores intended config.
                shutil.copy2(cfg_src, cfg_dst)
                continue
            # agent could not help -> fall through to stop
        set_stage(stage, status="failed", ended=now(),
                  note="hard error; agent-fix unavailable/ineffective")
        log(f"[STOP] {stage}: hard error not auto-fixable; left for manual review")
        return False


# --------------------------------------------------------------------------
# Metrics logging + latency (best-effort, mirrors notebook)
# --------------------------------------------------------------------------
def latest_run_dir(ds: str):
    runs = CODE_DIR / "runs"
    if not runs.exists():
        return None
    cands = sorted((r for r in runs.iterdir()
                    if r.is_dir() and ds in r.name and METHOD in r.name),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0] if cands else None


def count_params_m():
    try:
        from transformers import AutoModel
        import torch
        m = AutoModel.from_pretrained(LM_WEIGHT)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return n
    except Exception as e:
        log(f"  WARN: param count failed: {e}")
        return None


def log_metrics_one(ds: str, smoke: bool = False):
    stage = f"03log_{METHOD}_{ds}"
    if is_done(stage) and not smoke:
        return
    run_dir = latest_run_dir(ds)
    if not run_dir:
        log(f"  WARN: no run dir for {ds}; cannot log metrics")
        return
    params = count_params_m()
    # In smoke mode, write to a throwaway CSV so we never pollute the real one.
    csv_target = (SHARED_DIR / "_smoke_metrics.csv") if smoke else METRICS_CSV
    cmd = [PYTHON, str(SCRIPTS_DIR / "log_metrics.py"),
           "--run-dir", str(run_dir), "--member", "ardea", "--dataset", ds,
           "--method", METHOD, "--hardware", LOG_HARDWARE, "--seed", str(SEED),
           "--csv-path", str(csv_target)]
    if params is not None:
        cmd += ["--params-total-m", f"{params:.4f}",
                "--params-trainable-m", f"{params:.4f}"]
    rc, _ = run_subprocess(cmd, cwd=SCRIPTS_DIR,
                           log_path=LOG_DIR / f"{stage}.log", timeout=600)
    if rc == 0:
        if not smoke:
            mark_done(stage, {"run_dir": run_dir.name})
        log(f"  metrics logged for {ds}" + (" (smoke csv)" if smoke else ""))
    else:
        log(f"  WARN: log_metrics failed for {ds} (rc={rc})")


def latency_one(ds: str, smoke: bool = False):
    stage = f"04_latency_gpu_{METHOD}_{ds}"
    if is_done(stage) and not smoke:
        set_stage(stage, status="done", note="already done (skipped)")
        return
    set_stage(stage, status="running", started=now())
    run_dir = latest_run_dir(ds)
    if not run_dir:
        set_stage(stage, status="failed", note="no run dir")
        return
    ckpts = list(run_dir.glob("**/*.ckpt"))
    test_file = WORKING_DIR / "data_nn" / ds / "test.txt"
    cmd = [PYTHON, str(SCRIPTS_DIR / "benchmark_inference.py")]
    if ckpts:
        cmd += ["--checkpoint", str(ckpts[0])]
    cmd += ["--tokenizer-name", LM_WEIGHT, "--test-file", str(test_file),
            "--max-seq-length", "128", "--n-warmup", "10", "--n-measure", "100",
            "--device", "cuda"]
    rc, cls = run_subprocess(cmd, cwd=CODE_DIR,
                             log_path=LOG_DIR / f"{stage}.log", timeout=LATENCY_TIMEOUT_SEC)
    if rc == 0:
        if not smoke:
            mark_done(stage)
        set_stage(stage, status="done", ended=now(),
                  note="latency benchmarked" + (" (smoke)" if smoke else ""))
    else:
        set_stage(stage, status="failed", ended=now(), note=f"rc={rc} class={cls}")


def patch_hardware_label():
    try:
        import pandas as pd
        if METRICS_CSV.exists():
            df = pd.read_csv(METRICS_CSV)
            if "hardware" in df.columns:
                df.loc[df["hardware"] == LOG_HARDWARE, "hardware"] = HARDWARE_LABEL
                # de-dup: keep last row per experiment key
                keys = [c for c in ["dataset", "method", "seed", "member"] if c in df.columns]
                if keys:
                    df = df.drop_duplicates(subset=keys, keep="last")
                df.to_csv(METRICS_CSV, index=False)
                log(f"  CSV hardware label set to '{HARDWARE_LABEL}', de-duplicated")
    except Exception as e:
        log(f"  WARN: hardware label patch failed: {e}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Unattended training harness for Ardea")
    ap.add_argument("--smoke", action="store_true",
                    help="Fast end-to-end self-test (1 epoch, tiny data, no .done writes)")
    ap.add_argument("--no-agent-fix", action="store_true",
                    help="Disable the guarded AI fix layer (deterministic only)")
    ap.add_argument("--preflight-only", action="store_true",
                    help="Run the pre-flight guard and exit")
    args = ap.parse_args()

    for d in (LOG_DIR, SHARED_DIR, FIX_DIR):
        d.mkdir(parents=True, exist_ok=True)

    STATE["started"] = now()
    STATE["mode"] = "smoke" if args.smoke else "full"
    STATE["agent_fix"] = not args.no_agent_fix
    STATE["overall"] = "preflight"
    write_status()

    log("=== Pre-flight guard ===")
    errors = preflight()
    if errors:
        STATE["overall"] = "blocked"
        for e in errors:
            log(f"  ! {e}")
        STATE["stages"]["preflight"] = {
            "status": "failed", "note": "; ".join(errors)[:200],
            "retries": 0, "oom_steps": 0, "started": None, "ended": now()}
        write_status()
        log("BLOCKED: fix the above (re-run notebook setup) before unattended run.")
        return 2
    STATE["stages"]["preflight"] = {"status": "done", "note": "repo trained-ready",
                                    "retries": 0, "oom_steps": 0,
                                    "started": None, "ended": now()}
    log("Pre-flight OK: repo is patched and trained-ready.")
    if args.preflight_only:
        STATE["overall"] = "preflight-ok"
        write_status()
        return 0

    STATE["overall"] = "running"
    write_status()

    all_ok = True
    for ds in DATASETS:
        ok = train_one(ds, smoke=args.smoke)
        if ok and not args.smoke:
            log_metrics_one(ds)
            latency_one(ds)
        elif ok and args.smoke:
            # In smoke mode validate metrics+latency path on the first dataset only
            log_metrics_one(ds, smoke=True)
            latency_one(ds, smoke=True)
            log("[smoke] validated train->metrics->latency on first dataset; stopping.")
            break
        else:
            all_ok = False
            log(f"Stopping further work after failure on {ds}.")
            break

    if not args.smoke:
        patch_hardware_label()

    STATE["overall"] = "done" if all_ok else "stopped"
    write_status()
    log(f"=== Finished: overall={STATE['overall']} ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
