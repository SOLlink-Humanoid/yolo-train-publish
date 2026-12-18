"""Canonical run manifest + fingerprint for idempotent pipeline steps."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
from typing import Any

MANIFEST_SCHEMA = 1


def canonical_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def manifest_digest(manifest: dict[str, Any]) -> str:
    payload = {k: v for k, v in manifest.items() if k != "digest"}
    return hashlib.sha256(canonical_dumps(payload).encode()).hexdigest()


def public_url(url: str) -> str:
    """http(s) URL without query string, fragment or userinfo; other schemes are returned as is.

    The manifest is uploaded to the dataset repo, so nothing that can carry a token may go in.
    """
    raw = (url or "").strip()
    parts = urllib.parse.urlsplit(raw)
    if parts.scheme.lower() not in ("http", "https"):
        return raw
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))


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
    compute: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "pipeline": pipeline_name,
        "project": project,
        "version": int(version),
        "label_source": {"url": public_url(label_source_url), "auth": (label_source_auth or "").strip()},
        "hf_dataset": {"repo": hf_dataset_repo.strip()},
        "hf_model": {
            "repo": hf_model_repo.strip(),
            "path_in_repo": hf_model_path_in_repo.strip().strip("/") or "best.pt",
            "private": bool(hf_model_private),
        },
        "training": training,
    }
    if compute:
        manifest["compute"] = {"backend": str(compute.get("backend", "")).strip() or "mlxp"}
    if mlxp:
        manifest["mlxp"] = {
            "namespace": str(mlxp.get("namespace", "")).strip(),
            "notebook": str(mlxp.get("notebook", "")).strip(),
            "work_dir": str(mlxp.get("work_dir", "")).rstrip("/"),
            "container": str(mlxp.get("container", "")).strip(),
            "python_bin": str(mlxp.get("python_bin", "python3")).strip() or "python3",
            "ultralytics_version": str(mlxp.get("ultralytics_version", "")).strip(),
        }
        worker = mlxp.get("worker")
        if worker:
            # Where and with what environment the training runs; pod sizes do not change the result.
            manifest["mlxp"]["worker"] = {
                "image": str(worker.get("image", "")).strip(),
                "volume_claim": str(worker.get("volume_claim", "")).strip(),
                "mount_path": str(worker.get("mount_path", "")).rstrip("/"),
            }
    manifest["digest"] = manifest_digest(manifest)
    return manifest


def manifests_match(stored: dict[str, Any] | None, current: dict[str, Any]) -> bool:
    if not stored:
        return False
    if int(stored.get("schema", 0)) != MANIFEST_SCHEMA:
        return False
    return stored.get("digest") == current.get("digest")