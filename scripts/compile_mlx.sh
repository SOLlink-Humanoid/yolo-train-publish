#!/usr/bin/env bash
# Compile MLX pipeline YAML locally (uses local/config.yaml; no secrets in the YAML).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
venv="${VENV:-.venv}"
if [[ ! -x "$venv/bin/python" ]]; then
  python3 -m venv "$venv"
fi
"$venv/bin/pip" install "kfp==2.7.0" "kfp-kubernetes==1.2.0" "PyYAML>=6.0" "huggingface_hub>=0.26.0,<1"
"$venv/bin/python" compile_mlx.py