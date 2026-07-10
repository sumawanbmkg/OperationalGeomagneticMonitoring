#!/usr/bin/env python
"""Pilot rollback — restore previous kernel version."""
import sys, shutil, json
from pathlib import Path

BACKUP_DIR = Path("pilot/rollback")
ROOT = Path(".")
BACKUP_DIR.mkdir(exist_ok=True)

def backup():
    """Save current state for rollback."""
    import datetime
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / ts
    backup_path.mkdir(parents=True)
    for src in [Path("magbind/core"), Path("pilot/healthcheck.py"),
                Path("pilot/continuous_runner.py"), Path("pilot/run_once.py")]:
        if src.exists():
            dst = backup_path / src.name
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
    manifest = {"timestamp": ts, "backup_path": str(backup_path)}
    (backup_path / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Backup saved: {backup_path}")
    return backup_path

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "backup":
        backup()
    else:
        print("Usage: python rollback.py backup")
