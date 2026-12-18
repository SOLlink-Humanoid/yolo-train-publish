"""GPU / training-environment adapters (dataset staging, train, artifact pickup).

Hugging Face dataset ingest and model publish stay in the Kubeflow steps. A compute adapter
covers everything between an HF dataset revision and weights ready for HF model upload.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class ComputeError(Exception):
    """Remote training environment misconfiguration or failure."""


class ComputeBackend(ABC):
    @abstractmethod
    def backend_id(self) -> str:
        """Short id for logs and manifests (e.g. ``mlxp``)."""

    @abstractmethod
    def preflight_compute(self, args: Any) -> None:
        """Check the training environment (writable work dir, tools, GPU visibility)."""

    @abstractmethod
    def sync_dataset(self, args: Any) -> None:
        """Stage ``args.dataset_revision`` of the HF dataset on the compute side."""

    @abstractmethod
    def run_training(self, args: Any) -> None:
        """Train on the staged dataset; write outputs the publish step can collect."""

    @abstractmethod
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
        """Copy trained weights (and optional sidecars) into *weights_path* / *training_dir*.

        Returns training summary fields for ``training/run.json`` (metrics, base_model, …).
        """