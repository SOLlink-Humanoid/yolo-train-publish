"""Repository layout (all paths relative to repo root)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = Path(__file__).resolve().parent
LOCAL_DIR = REPO_ROOT / "local"
BUILD_DIR = REPO_ROOT / "build"
REMOTE_DIR = REPO_ROOT / "remote"
STEPS_PY = PKG_ROOT / "steps.py"