"""Execute the preregistered paired LSTM seed experiment sequentially."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
source = root.parents[2]
plan = json.loads((root / "experiment_plan.json").read_text(encoding="utf-8"))
for name, digest in plan["code_sha256"].items():
    assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
for name, digest in plan["experiment_code_sha256"].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
for i, command in enumerate(plan["commands"], 1):
    run = command[command.index("--run-name") + 1]
    h = command[command.index("--horizons") + 1]
    print(f"Starting {i}/18: {run} H={h}", flush=True)
    with (root / f"{run}-h{h}.log").open("x", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, *command[1:]], cwd=source,
                                stdout=log, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        print((root / f"{run}-h{h}.log").read_text(encoding="utf-8"), flush=True)
        raise SystemExit(result.returncode)
    print(f"Completed {i}/18: {run} H={h}", flush=True)
