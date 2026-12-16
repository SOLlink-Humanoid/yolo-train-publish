"""Compile the MLX pipeline YAML and store the step code in the Kubeflow Pipelines cluster."""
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
    p = argparse.ArgumentParser(
        description="Compile the MLX pipeline (reads local/config.yaml by default). The YAML holds the settings; "
        "the step code goes into the Kubeflow Pipelines cluster as a ConfigMap, so that cluster must be running."
    )
    p.add_argument("--config", type=Path, default=LOCAL_DIR / "config.yaml")
    p.add_argument("--credentials", type=Path, default=LOCAL_DIR / "credentials.yaml",
                   help="only read when kubeflow.kube_context is empty (Kubeflow Pipelines on MLXP)")
    args = p.parse_args()
    cfg = load_config_mlx(args.config)
    name, bundle = compile_pipeline(cfg, PACKAGE)
    strip_unsupported_platform_fields(PACKAGE)
    # Imported here because secrets.py imports this module.
    from yolo_pipeline.mlx.secrets import store_code_bundle

    store_code_bundle(cfg, args.credentials, name, bundle)
    print(f"compiled: {PACKAGE}")


if __name__ == "__main__":
    main()
