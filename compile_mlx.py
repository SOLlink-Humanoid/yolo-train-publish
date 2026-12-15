#!/usr/bin/env python3
"""Compile MLX pipeline: python compile_mlx.py  (reads local/config.yaml)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cli import LOCAL_DIR, load_yaml, strip_unsupported_platform_fields  # noqa: E402
from pipeline_mlx import compile_pipeline  # noqa: E402

PACKAGE = ROOT / "build" / "yolo-label-train-publish-mlx.yaml"


def load_config_mlx(path: Path) -> dict:
    cfg = load_yaml(path)
    for key in ("pipeline", "label_source", "hf_dataset", "hf_model", "mlxp", "training", "kubeflow"):
        if key not in cfg:
            sys.exit(f"error: {path.name}: missing section {key}")
    return cfg


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=LOCAL_DIR / "config.yaml",
        help="pipeline settings (default: local/config.yaml)",
    )
    args = p.parse_args()
    cfg = load_config_mlx(args.config)
    if "mlxp" not in cfg:
        sys.exit("error: local/config.yaml needs an mlxp: section")
    compile_pipeline(cfg, PACKAGE)
    strip_unsupported_platform_fields(PACKAGE)
    print(f"compiled: {PACKAGE}")


if __name__ == "__main__":
    main()