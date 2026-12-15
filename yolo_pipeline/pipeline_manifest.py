"""Canonical run manifest + fingerprint for idempotent pipeline steps."""

from __future__ import annotations

import hashlib
import json
from typing import Any

MANIFEST_SCHEMA = 1


def canonical_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def manifest_digest(manifest: dict[str, Any]) -> str:
    payload = {k: v for k, v in manifest.items() if k != "digest"}
    return hashlib.sha256(canonical_dumps(payload).encode()).hexdigest()


def build_run_manifest(
    *,
    pipeline_name: str,
    project: str,
    version: int,
    label_source_url: str,
    label_source_auth: str,
    hf_dataset_repo: str,
    hf_model_repo: str,
    hf_model_path_in_repo: str,
    hf_model_private: bool,
    mlxp: dict[str, Any] | None,
    training: dict[str, Any],
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "pipeline": pipeline_name,
        "project": project,
        "version": int(version),
        "label_source": {"url": label_source_url.strip(), "auth": (label_source_auth or "").strip()},
        "hf_dataset": {"repo": hf_dataset_repo.strip()},
        "hf_model": {
            "repo": hf_model_repo.strip(),
            "path_in_repo": hf_model_path_in_repo.strip().strip("/") or "best.pt",
            "private": bool(hf_model_private),
        },
        "training": training,
    }
    if mlxp:
        manifest["mlxp"] = {
            "namespace": str(mlxp.get("namespace", "")).strip(),
            "notebook": str(mlxp.get("notebook", "")).strip(),
            "work_dir": str(mlxp.get("work_dir", "")).rstrip("/"),
            "container": str(mlxp.get("container", "")).strip(),
            "python_bin": str(mlxp.get("python_bin", "python3")).strip() or "python3",
            "ultralytics_version": str(mlxp.get("ultralytics_version", "")).strip(),
        }
    manifest["digest"] = manifest_digest(manifest)
    return manifest


def manifests_match(stored: dict[str, Any] | None, current: dict[str, Any]) -> bool:
    if not stored:
        return False
    if int(stored.get("schema", 0)) != MANIFEST_SCHEMA:
        return False
    return stored.get("digest") == current.get("digest")