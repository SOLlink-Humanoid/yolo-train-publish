#!/usr/bin/env python3
"""Rename package ylp/ -> yolo_pipeline/ (no obscure abbreviations). Run from repo root."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OLD, NEW = "ylp", "yolo_pipeline"


def main() -> None:
    src = REPO / OLD
    dst = REPO / NEW
    if not src.is_dir():
        raise SystemExit(f"missing {src}")
    if dst.exists():
        raise SystemExit(f"already exists: {dst}")
    subprocess.check_call(["git", "mv", OLD, NEW], cwd=REPO)

    for path in REPO.rglob("*"):
        if not path.is_file():
            continue
        if ".git" in path.parts or "venv" in path.parts or ".venv" in path.parts or "build" in path.parts:
            continue
        if path.suffix not in {".py", ".sh", ".md", ".yaml", ".yml"} and path.name not in {"compile_mlx.py", "cli_mlx.py", "cli.py"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if OLD not in text and f"{OLD}/" not in text:
            continue
        text = text.replace(f"from {OLD}.", f"from {NEW}.")
        text = text.replace(f"import {OLD}.", f"import {NEW}.")
        text = text.replace(f'"{OLD}/', f'"{NEW}/')
        text = text.replace(f"('{OLD}/", f"('{NEW}/")
        text = text.replace(f"from {OLD} import", f"from {NEW} import")
        text = text.replace(f" sys.path / '{OLD}'", f" sys.path / '{NEW}'")
        text = text.replace(f"under {OLD}/", f"under {NEW}/")
        text = text.replace(f"under {OLD} ", f"under {NEW} ")
        text = text.replace("ylp/ —", f"{NEW}/ —")
        path.write_text(text, encoding="utf-8")

    subprocess.check_call(["git", "add", "-A"], cwd=REPO)
    print(f"OK: renamed {OLD}/ -> {NEW}/ — review git diff then commit")


if __name__ == "__main__":
    main()