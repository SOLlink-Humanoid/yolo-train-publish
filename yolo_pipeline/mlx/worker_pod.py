"""Worker pods on MLXP: created by a pipeline step, used with kubectl exec/cp, deleted afterwards.

A worker pod mounts the data volume (mlxp.worker.volume_claim) and waits; the step runs its
commands in it. Role "train" requests the GPUs; role "data" is a small CPU-only pod for reading
and writing the volume.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path
from typing import Callable

from yolo_pipeline.mlx import mlx_notebook
from yolo_pipeline.mlx.mlx_notebook import MlxNotebookError

CONTAINER = "main"
MANAGED_BY = "yolo-label-train-publish"
POLL_SECONDS = 5
DATA_RESOURCES = {"cpu": "2", "memory": "4Gi"}
DATA_DEADLINE_SECONDS = 6 * 3600

# Files inside a train pod (not on the volume).
HEARTBEAT_FILE = "/tmp/yolo-pipeline-heartbeat"  # the step writes the time here while it follows the training
ACTIVE_FILE = "/tmp/yolo-pipeline-training-active"  # exists while the training process runs
IDLE_SECONDS = 15 * 60

WAIT_COMMAND = "trap 'exit 0' TERM INT; while :; do sleep 3600 & wait $!; done"
# A train pod gives its GPUs back by itself when the step that owns it is gone: it ends once no
# training is running and nothing has been heard from the step for IDLE_SECONDS.
TRAIN_WAIT_COMMAND = f"""trap 'exit 0' TERM INT
date +%s > {HEARTBEAT_FILE}
while :; do
  sleep 30 & wait $!
  [ -e {ACTIVE_FILE} ] && continue
  last=$(cat {HEARTBEAT_FILE} 2>/dev/null)
  [ -n "$last" ] || continue
  [ $(( $(date +%s) - last )) -gt {IDLE_SECONDS} ] && exit 0
done"""


def normalize(worker: dict, work_dir: str) -> dict:
    """Validate mlxp.worker from config.yaml and fill in the defaults."""
    if not isinstance(worker, dict):
        raise MlxNotebookError("mlxp.worker must be a mapping")
    settings = {
        "image": str(worker.get("image") or "").strip(),
        "volume_claim": str(worker.get("volume_claim") or "").strip(),
        "mount_path": str(worker.get("mount_path") or "").strip().rstrip("/"),
        "gpu": int(worker.get("gpu", 1)),
        "cpu": str(worker.get("cpu") or "8"),
        "memory": str(worker.get("memory") or "32Gi"),
        "labels": worker.get("labels") or {},
        "annotations": worker.get("annotations") or {},
        "node_selector": worker.get("node_selector") or {},
        "tolerations": worker.get("tolerations") or [],
        "start_timeout_minutes": float(worker.get("start_timeout_minutes") or 15),
    }
    for key in ("image", "volume_claim", "mount_path"):
        if not settings[key]:
            raise MlxNotebookError(f"mlxp.worker.{key} is required")
    if not settings["mount_path"].startswith("/"):
        raise MlxNotebookError("mlxp.worker.mount_path must be an absolute path")
    if settings["gpu"] < 0:
        raise MlxNotebookError("mlxp.worker.gpu must be 0 or more")
    for key in ("labels", "annotations", "node_selector"):
        if not isinstance(settings[key], dict):
            raise MlxNotebookError(f"mlxp.worker.{key} must be a mapping")
        settings[key] = {str(k): str(v) for k, v in settings[key].items()}
    if not isinstance(settings["tolerations"], list):
        raise MlxNotebookError("mlxp.worker.tolerations must be a list")
    # Anything outside the volume disappears with the pod.
    if not (work_dir.rstrip("/") + "/").startswith(settings["mount_path"] + "/"):
        raise MlxNotebookError(
            f"mlxp.work_dir ({work_dir}) must be inside mlxp.worker.mount_path ({settings['mount_path']})"
        )
    return settings


def pod_name(project: str, suffix: str) -> str:
    """A valid pod name such as yolo-pipeline-<project>-v3-train."""
    slug = re.sub(r"[^a-z0-9]+", "-", project.lower()).strip("-")[:30].strip("-") or "project"
    return f"yolo-pipeline-{slug}-{suffix}"


def manifest(name: str, settings: dict, role: str, deadline_seconds: int) -> dict:
    train = role == "train"
    limits = {"cpu": settings["cpu"], "memory": settings["memory"]} if train else dict(DATA_RESOURCES)
    if train and settings["gpu"]:
        limits["nvidia.com/gpu"] = str(settings["gpu"])
    mounts = [{"name": "data", "mountPath": settings["mount_path"]}]
    volumes = [{"name": "data", "persistentVolumeClaim": {"claimName": settings["volume_claim"]}}]
    if train:
        # Data loader workers exchange batches through shared memory; the default 64MB is too small.
        mounts.append({"name": "dshm", "mountPath": "/dev/shm"})
        volumes.append({"name": "dshm", "emptyDir": {"medium": "Memory"}})
    spec = {
        "restartPolicy": "Never",
        # Safety net: the pod (and its GPUs) is released even if nothing ever deletes it.
        "activeDeadlineSeconds": int(deadline_seconds),
        "terminationGracePeriodSeconds": 10,
        "containers": [
            {
                "name": CONTAINER,
                "image": settings["image"],
                "command": ["sh", "-c", TRAIN_WAIT_COMMAND if train else WAIT_COMMAND],
                "resources": {"limits": limits},
                "volumeMounts": mounts,
            }
        ],
        "volumes": volumes,
    }
    if settings["node_selector"]:
        spec["nodeSelector"] = settings["node_selector"]
    if settings["tolerations"]:
        spec["tolerations"] = settings["tolerations"]
    metadata = {
        "name": name,
        "labels": {**settings["labels"], "app.kubernetes.io/managed-by": MANAGED_BY, "yolo-pipeline/role": role},
    }
    if settings["annotations"]:
        metadata["annotations"] = settings["annotations"]
    return {"apiVersion": "v1", "kind": "Pod", "metadata": metadata, "spec": spec}


def get(kubeconfig: Path, namespace: str, name: str) -> dict | None:
    r = mlx_notebook._kubectl(
        kubeconfig, namespace, "get", "pod", name, "--ignore-not-found", "-o", "json", timeout=120
    )
    return json.loads(r.stdout) if r.stdout.strip() else None


def create(kubeconfig: Path, namespace: str, pod: dict) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(pod, tf)
        path = Path(tf.name)
    try:
        mlx_notebook._kubectl(kubeconfig, namespace, "create", "-f", str(path), timeout=120)
    finally:
        path.unlink(missing_ok=True)


def delete(kubeconfig: Path, namespace: str, name: str) -> bool:
    """Ask for the pod to be deleted without waiting for it. Never raises (it is used while
    cleaning up); returns False if the request did not get through."""
    try:
        r = mlx_notebook._kubectl(
            kubeconfig, namespace, "delete", "pod", name, "--ignore-not-found", "--wait=false",
            check=False, timeout=120,
        )
        return r.returncode == 0
    except Exception:  # noqa: BLE001 - cleanup must not hide the real error
        return False


def ready(pod: dict) -> bool:
    status = pod.get("status") or {}
    containers = status.get("containerStatuses") or []
    return status.get("phase") == "Running" and bool(containers) and all(c.get("ready") for c in containers)


def problem(pod: dict | None) -> str:
    """Why the pod is not running yet, in the scheduler's / kubelet's own words."""
    status = (pod or {}).get("status") or {}
    parts = []
    for cond in status.get("conditions") or []:
        if cond.get("type") == "PodScheduled" and cond.get("status") != "True":
            parts.append(str(cond.get("message") or cond.get("reason") or "not scheduled"))
    for cs in (status.get("initContainerStatuses") or []) + (status.get("containerStatuses") or []):
        waiting = (cs.get("state") or {}).get("waiting") or {}
        if waiting.get("reason") and waiting["reason"] not in ("ContainerCreating", "PodInitializing"):
            parts.append(f"{cs.get('name')}: {waiting['reason']} {waiting.get('message') or ''}".strip())
    if status.get("reason") or status.get("message"):
        parts.append(f"{status.get('reason') or ''} {status.get('message') or ''}".strip())
    return "; ".join(parts)[:600] or f"phase {status.get('phase') or 'unknown'}"


def ensure(
    kubeconfig: Path,
    namespace: str,
    pod: dict,
    start_timeout_seconds: float,
    log: Callable[[str], None] = print,
) -> tuple[str, bool]:
    """Wait until the pod is ready, creating it unless one with this name is already running.

    Returns (pod name, True if this call created it).
    """
    name = pod["metadata"]["name"]
    deadline = time.time() + start_timeout_seconds
    created = False
    try:
        while True:
            current = get(kubeconfig, namespace, name)
            if current is None:
                if created:
                    created = False
                    raise MlxNotebookError(f"pod {name} disappeared while it was starting")
                create(kubeconfig, namespace, pod)
                log(f"  created pod {name}")
                created = True
                continue
            phase = (current.get("status") or {}).get("phase")
            if (current.get("metadata") or {}).get("deletionTimestamp"):
                created = False  # an earlier pod with this name is still going away
            elif phase in ("Succeeded", "Failed"):
                if created:
                    raise MlxNotebookError(f"pod {name} ended right after it started ({problem(current)})")
                delete(kubeconfig, namespace, name)  # left over from an earlier run
            elif ready(current):
                return name, created
            if time.time() > deadline:
                raise MlxNotebookError(
                    f"pod {name} was not ready after {int(start_timeout_seconds)}s: {problem(current)}"
                )
            time.sleep(POLL_SECONDS)
    except BaseException:
        # Also when the step is stopped while waiting: a pod this call created must not be left behind.
        if created:
            delete(kubeconfig, namespace, name)
        raise
