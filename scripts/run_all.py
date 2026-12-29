"""Orchestrator: runs Theorems 1-5 deterministically and writes sorted-key JSON outputs to data/."""
import json
import os
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: python3 -O / -OO is refused (assertions must remain active).\n")
    sys.exit(2)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
DATA_DIR = REPO_DIR / "data"
sys.path.insert(0, str(SCRIPT_DIR))

import prove_t1
import prove_t2
import prove_t3
import prove_t4
import prove_t5_audit


def write_json(path: Path, obj: dict):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    modules = [
        ("results_t1.json", prove_t1),
        ("results_t2.json", prove_t2),
        ("results_t3.json", prove_t3),
        ("results_t4.json", prove_t4),
        ("audit_report.json", prove_t5_audit),
    ]
    for fname, mod in modules:
        res = mod.run()
        assert res["status"] == "PASS", fname
        write_json(DATA_DIR / fname, res)
        print(f"WROTE data/{fname} ({res['status']})")
    # Check zero pyc files created under repo
    pyc_count = sum(1 for _ in REPO_DIR.rglob("*.pyc"))
    assert pyc_count == 0, f"Found {pyc_count} .pyc files"
    print(f"RUN_ALL_OK PYC_COUNT={pyc_count}")


if __name__ == "__main__":
    main()
