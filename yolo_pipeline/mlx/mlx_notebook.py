"""MLXP Kubeflow notebook: kubeconfig + kubectl cp/exec."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Callable

from kubernetes import client, config

KUBECONFIG_PATH = Path("/tmp/yolo-pipeline-kubeconfig.yaml")


class MlxNotebookError(Exception):
    pass


def write_kubeconfig(yaml_text: str) -> Path:
    """Write the kubeconfig (it holds a token) readable by the current user only."""
    path = KUBECONFIG_PATH
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(yaml_text)
    return path


def kubectl_bin() -> str:
    which = subprocess.run(["sh", "-c", "command -v kubectl"], capture_output=True, text=True)
    if which.returncode == 0 and which.stdout.strip():
        return which.stdout.strip()
    bundled = Path("/tmp/kubectl")
    if bundled.is_file():
        return str(bundled)
    raise MlxNotebookError("kubectl not found (install in step bootstrap or PATH)")


def core_api(kubeconfig: Path) -> client.CoreV1Api:
    config.load_kube_config(config_file=str(kubeconfig))
    return client.CoreV1Api()


def resolve_pod_name(api: client.CoreV1Api, namespace: str, notebook: str) -> str:
    nb = notebook.strip()
    candidates: list[client.V1Pod] = []
    for selector in (f"app={nb}", f"notebook-name={nb}"):
        candidates.extend(api.list_namespaced_pod(namespace=namespace, label_selector=selector).items)
    if not candidates:
        pat = re.compile(rf"^{re.escape(nb)}(-[0-9]+)?$")
        candidates = [
            p for p in api.list_namespaced_pod(namespace=namespace).items if pat.match(p.metadata.name or "")
        ]
    running = [p for p in candidates if p.status.phase == "Running"]
    pick = (running or candidates)[-1] if (running or candidates) else None
    if not pick or not pick.metadata.name:
        raise MlxNotebookError(f"no running pod for notebook {nb!r} in {namespace}")
    return pick.metadata.name


def _kubectl(
    kubeconfig: Path,
    namespace: str,
    *args: str,
    check: bool = True,
    timeout: int | None = None,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess:
    cmd = [kubectl_bin(), "--kubeconfig", str(kubeconfig), "-n", namespace, *args]
    # Without input kubectl must not read the step's own stdin.
    stdin = {"input": stdin_text} if stdin_text is not None else {"stdin": subprocess.DEVNULL}
    return subprocess.run(cmd, check=check, capture_output=True, text=True, timeout=timeout, **stdin)


def exec_cmd(
    kubeconfig: Path,
    namespace: str,
    pod: str,
    container: str,
    command: str,
    timeout_sec: int = 7200,
    check: bool = True,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess:
    """Run a shell command in the pod. stdin_text is sent on stdin (for values that must not
    appear in the command line, such as tokens)."""
    args = ["exec"]
    if stdin_text is not None:
        args.append("-i")
    args.append(pod)
    if container:
        args.extend(["-c", container])
    args.extend(["--", "sh", "-c", command])
    return _kubectl(kubeconfig, namespace, *args, timeout=timeout_sec, check=check, stdin_text=stdin_text)


def cp_to_pod(
    kubeconfig: Path,
    namespace: str,
    pod: str,
    container: str,
    local_path: Path,
    remote_path: str,
) -> None:
    src = str(local_path)
    dst = f"{namespace}/{pod}:{remote_path}"
    if container:
        _kubectl(kubeconfig, namespace, "cp", "-c", container, src, dst, timeout=3600)
    else:
        _kubectl(kubeconfig, namespace, "cp", src, dst, timeout=3600)


def cp_from_pod(
    kubeconfig: Path,
    namespace: str,
    pod: str,
    container: str,
    remote_path: str,
    local_path: Path,
) -> None:
    src = f"{namespace}/{pod}:{remote_path}"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if container:
        _kubectl(kubeconfig, namespace, "cp", "-c", container, src, str(local_path), timeout=3600)
    else:
        _kubectl(kubeconfig, namespace, "cp", src, str(local_path), timeout=3600)


def wait_for_file(
    kubeconfig: Path,
    namespace: str,
    pod: str,
    container: str,
    remote_path: str,
    poll_seconds: int,
    timeout_hours: float,
    on_tick: Callable[[], None] | None = None,
) -> None:
    deadline = time.time() + timeout_hours * 3600
    quoted = remote_path.replace("'", "'\"'\"'")
    while time.time() < deadline:
        r = exec_cmd(
            kubeconfig,
            namespace,
            pod,
            container,
            f"test -s '{quoted}'",
            timeout_sec=120,
            check=False,
        )
        if r.returncode == 0:
            return
        if on_tick:
            on_tick()
        time.sleep(poll_seconds)
    raise MlxNotebookError(f"timed out waiting for {remote_path}")


def check_kube_access(kubeconfig_yaml: str, namespace: str, notebook: str) -> str:
    cfg = write_kubeconfig(kubeconfig_yaml)
    api = core_api(cfg)
    pod = resolve_pod_name(api, namespace, notebook)
    r = exec_cmd(cfg, namespace, pod, "", "echo ok", timeout_sec=60)
    if r.returncode != 0:
        raise MlxNotebookError((r.stderr or r.stdout or "exec failed").strip())
    return pod