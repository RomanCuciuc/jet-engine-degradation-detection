#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if command -v python3.14 >/dev/null 2>&1; then
    python3.14 setup_project.py
elif command -v python3 >/dev/null 2>&1; then
    python3 setup_project.py
else
    echo "Python 3.14 64-bit is required." >&2
    exit 1
fi
