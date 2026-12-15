"""Compile MLX pipeline YAML."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from yolo_pipeline.cli import LOCAL_DIR, load_yaml, strip_unsupported_platform_fields
from yolo_pipeline.mlx.pipeline_mlx import compile_pipeline
from yolo_pipeline.paths import BUILD_DIR

PACKAGE = BUILD_DIR / "yolo-label-train-publish-mlx.yaml"


def load_config_mlx(path: Path) -> dict:
    cfg = load_yaml(path)
    for key in ("pipeline", "label_source", "hf_dataset", "hf_model", "mlxp", "training", "kubeflow"):
        if key not in cfg:
            sys.exit(f"error: {path.name}: missing section {key}")
    return cfg


def main() -> None:
    p = argparse.ArgumentParser(description="Compile MLX pipeline (reads local/config.yaml by default).")
    p.add_argument("--config", type=Path, default=LOCAL_DIR / "config.yaml")
    args = p.parse_args()
    cfg = load_config_mlx(args.config)
    if "mlxp" not in cfg:
        sys.exit("error: local/config.yaml needs an mlxp: section")
    compile_pipeline(cfg, PACKAGE)
    strip_unsupported_platform_fields(PACKAGE)
    print(f"compiled: {PACKAGE}")


if __name__ == "__main__":
    main()
