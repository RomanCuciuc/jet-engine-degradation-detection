"""Repeat all six frozen configurations in the named model bundle."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

repro = Path(__file__).resolve().parent
root = repro.parent
source = root.parents[1]
plan = json.loads((root / "selection_plan.json").read_text(encoding="utf-8"))
for name, digest in plan["code_sha256"].items():
    assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
for name, digest in plan["reproduction_code_sha256"].items():
    assert hashlib.sha256((repro / name).read_bytes()).hexdigest() == digest
for i, command in enumerate(plan["commands"], 1):
    h = command[command.index("--horizons") + 1]
    kind = "xgboost" if "xgboost" in command[2] else "lstm"
    print(f"Starting {i}/6: {kind} H={h}", flush=True)
    with (repro / f"{kind}-h{h}.log").open("x", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, *command[1:]], cwd=source,
                                stdout=log, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        print((repro / f"{kind}-h{h}.log").read_text(encoding="utf-8"), flush=True)
        raise SystemExit(result.returncode)
    print(f"Completed {i}/6: {kind} H={h}", flush=True)
