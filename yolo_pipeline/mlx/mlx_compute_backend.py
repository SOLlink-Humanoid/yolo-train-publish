"""Bundled MLXP compute adapter (reference + production)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yolo_pipeline.compute_adapter import ComputeBackend


class MlxpComputeBackend(ComputeBackend):
    def backend_id(self) -> str:
        return "mlxp"

    def preflight_compute(self, args: Any) -> None:
        from yolo_pipeline.mlx.mlx_steps import mlx_preflight_compute

        mlx_preflight_compute(args)

    def sync_dataset(self, args: Any) -> None:
        from yolo_pipeline.mlx.mlx_steps import mlx_sync_dataset

        mlx_sync_dataset(args)

    def run_training(self, args: Any) -> None:
        from yolo_pipeline.mlx.mlx_steps import mlx_run_training

        mlx_run_training(args)

    def collect_publish_artifacts(
        self,
        args: Any,
        *,
        manifest: dict,
        revision: str,
        version: int,
        weights_path: Path,
        training_dir: Path,
    ) -> dict[str, Any]:
        from yolo_pipeline.mlx.mlx_steps import mlx_collect_publish_artifacts

        return mlx_collect_publish_artifacts(
            args,
            manifest=manifest,
            revision=revision,
            version=version,
            weights_path=weights_path,
            training_dir=training_dir,
        )


def build_mlxp_compute_backend() -> ComputeBackend:
    return MlxpComputeBackend()