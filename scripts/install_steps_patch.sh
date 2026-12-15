#!/usr/bin/env bash
# Apply idempotent ingest/publish changes to steps.py (run from repo root in Terminal).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cp "${root}/scripts/steps.py.patched" "${root}/steps.py"
python3 -m py_compile "${root}/steps.py" "${root}/pipeline_manifest.py" "${root}/mlx_steps.py"
echo "OK: steps.py updated and py_compile passed"