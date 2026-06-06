"""
agent_fix_guard.py - Reproducibility guard for the unattended auto-run harness.

PURPOSE
-------
This project is a *graded paper replication*. The whole point is reproducibility:
seed=1 and the exact paper hyperparameters. When the auto-run harness invokes an
AI agent to fix a code bug, the agent must NEVER silently change the experiment
setup (configs / seed), because that would make a "successful" run scientifically
invalid.

This module takes a SHA-256 snapshot + backup of every protected config file
BEFORE an agent runs, then VERIFIES nothing changed AFTER. If the agent touched a
protected file or changed a seed, we RESTORE the originals from backup and report
a violation so the harness can abort that fix.

Protected by default:
  - experiments/ardea_colab/config/**/*.yml   (canonical source-of-truth configs)
  - the `seed:` value inside each of those YAMLs

USAGE (standalone)
------------------
    python agent_fix_guard.py snapshot      # take baseline before agent
    python agent_fix_guard.py verify        # check for violations (exit 0 ok, 3 violated)
    python agent_fix_guard.py restore       # force-restore configs from backup
    python agent_fix_guard.py status        # print current baseline

USAGE (imported by autorun_ardea.py)
------------------------------------
    from agent_fix_guard import Guard
    g = Guard(config_dir, guard_dir)
    g.snapshot()
    ... run agent ...
    violations = g.verify()
    if violations:
        g.restore()
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _read_seed(path: Path):
    """Best-effort extract the `seed` value from a YAML config."""
    if yaml is None:
        return None
    try:
        obj = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            return obj.get("seed")
    except Exception:
        return None
    return None


class Guard:
    """Snapshot / verify / restore protected config files."""

    def __init__(self, config_dir: Path, guard_dir: Path, expected_seed: int = 1):
        self.config_dir = Path(config_dir)
        self.guard_dir = Path(guard_dir)
        self.backup_dir = self.guard_dir / "config_backup"
        self.manifest_path = self.guard_dir / "guard_manifest.json"
        self.expected_seed = expected_seed

    def _protected_files(self):
        return sorted(self.config_dir.rglob("*.yml"))

    def snapshot(self) -> dict:
        """Record SHA-256 + seed of every protected file and back them up."""
        self.guard_dir.mkdir(parents=True, exist_ok=True)
        if self.backup_dir.exists():
            shutil.rmtree(self.backup_dir)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

        manifest = {"expected_seed": self.expected_seed, "files": {}}
        for f in self._protected_files():
            rel = f.relative_to(self.config_dir).as_posix()
            manifest["files"][rel] = {"sha256": _sha256(f), "seed": _read_seed(f)}
            dst = self.backup_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)

        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def verify(self) -> list:
        """Return list of (rel_path, reason) violations vs the last snapshot."""
        if not self.manifest_path.exists():
            return [("<manifest>", "no snapshot taken before verify")]
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        recorded = manifest["files"]
        violations = []

        current = {f.relative_to(self.config_dir).as_posix(): f
                   for f in self._protected_files()}

        # Deleted protected files
        for rel in recorded:
            if rel not in current:
                violations.append((rel, "protected config was DELETED"))

        # New / changed files
        for rel, f in current.items():
            if rel not in recorded:
                violations.append((rel, "NEW config file appeared (not in baseline)"))
                continue
            if _sha256(f) != recorded[rel]["sha256"]:
                violations.append((rel, "config CONTENT changed (sha256 mismatch)"))
            new_seed = _read_seed(f)
            if new_seed != recorded[rel]["seed"]:
                violations.append(
                    (rel, f"seed changed {recorded[rel]['seed']!r} -> {new_seed!r}")
                )
            if new_seed is not None and new_seed != self.expected_seed:
                violations.append(
                    (rel, f"seed != expected ({new_seed!r} != {self.expected_seed!r})")
                )
        return violations

    def restore(self) -> int:
        """Restore protected files from backup. Returns count restored."""
        if not self.backup_dir.exists():
            return 0
        n = 0
        for b in sorted(self.backup_dir.rglob("*.yml")):
            rel = b.relative_to(self.backup_dir)
            dst = self.config_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(b, dst)
            n += 1
        return n


# --------------------------------------------------------------------------
# Default paths (this file lives in <PROJECT_ROOT>/scripts/)
# --------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "experiments" / "ardea_colab" / "config"
DEFAULT_GUARD_DIR = PROJECT_ROOT / "experiments" / "ardea_colab" / "checkpoints" / "_guard"


def main():
    ap = argparse.ArgumentParser(description="Reproducibility guard for configs/seed")
    ap.add_argument("action", choices=["snapshot", "verify", "restore", "status"])
    ap.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    ap.add_argument("--guard-dir", type=Path, default=DEFAULT_GUARD_DIR)
    ap.add_argument("--expected-seed", type=int, default=1)
    args = ap.parse_args()

    g = Guard(args.config_dir, args.guard_dir, args.expected_seed)

    if args.action == "snapshot":
        m = g.snapshot()
        print(f"[guard] snapshot of {len(m['files'])} config file(s) -> {g.guard_dir}")
        for rel, info in m["files"].items():
            print(f"  {rel:<40} seed={info['seed']} sha={info['sha256'][:12]}")
        return 0

    if args.action == "verify":
        v = g.verify()
        if not v:
            print("[guard] OK - no config/seed violations")
            return 0
        print(f"[guard] VIOLATIONS ({len(v)}):")
        for rel, reason in v:
            print(f"  ! {rel}: {reason}")
        return 3

    if args.action == "restore":
        n = g.restore()
        print(f"[guard] restored {n} config file(s) from backup")
        return 0

    if args.action == "status":
        if not g.manifest_path.exists():
            print("[guard] no snapshot yet")
            return 0
        print(g.manifest_path.read_text(encoding="utf-8"))
        return 0


if __name__ == "__main__":
    sys.exit(main())
