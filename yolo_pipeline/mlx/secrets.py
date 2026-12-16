#!/usr/bin/env python3
"""Secret helper for MLX pipeline (kubeconfig + HF tokens, no SSH).

    python cli_mlx.py check     run the pipeline's preflight step on this machine (nothing is uploaded)
    python cli_mlx.py secret    local/credentials.yaml -> Kubernetes Secret
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from yolo_pipeline.mlx.pipeline_mlx import ALL_SECRET_KEYS, CODE_BUNDLE_KEY, static_flags  # noqa: E402
from yolo_pipeline.cli import LOCAL_DIR, credential, load_yaml, read_key_file  # noqa: E402
from yolo_pipeline.mlx.compile import load_config_mlx  # noqa: E402
from yolo_pipeline.paths import REPO_ROOT  # noqa: E402


def fail(msg: str) -> None:
    sys.exit(f"error: {msg}")


def kubeconfig_file_path(path_ref: str) -> Path:
    """mlxp.kubeconfig_file as a path; a relative one is looked up from the repository root."""
    p = Path(path_ref).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def read_kubeconfig(creds: dict) -> str:
    inline = (creds.get("mlxp") or {}).get("kubeconfig", "").strip()
    path_ref = (creds.get("mlxp") or {}).get("kubeconfig_file", "").strip()
    if inline and path_ref:
        fail("set only one of mlxp.kubeconfig_file and mlxp.kubeconfig")
    if path_ref:
        return read_key_file(str(kubeconfig_file_path(path_ref)), "mlxp.kubeconfig_file")
    if inline:
        return inline
    fail("mlxp.kubeconfig_file or mlxp.kubeconfig is required")


def kubectl_kubeconfig_path(creds: dict) -> Path:
    """Path to a kubeconfig file for local kubectl (same cluster auth as MLX_KUBECONFIG)."""
    path_ref = (creds.get("mlxp") or {}).get("kubeconfig_file", "").strip()
    inline = (creds.get("mlxp") or {}).get("kubeconfig", "").strip()
    if path_ref:
        p = kubeconfig_file_path(path_ref)
        text = read_key_file(str(p), "mlxp.kubeconfig_file")
        if text.lstrip().startswith("apiVersion:"):
            return p
        tmp = LOCAL_DIR / ".mlx-kubectl.kubeconfig.yaml"
        tmp.write_text(text, encoding="utf-8")
        return tmp
    if inline:
        tmp = LOCAL_DIR / ".mlx-kubectl.kubeconfig.yaml"
        tmp.write_text(inline, encoding="utf-8")
        return tmp
    fail("mlxp.kubeconfig_file or mlxp.kubeconfig is required for kubectl")


def kubeflow_kubectl(cfg: dict, load_credentials) -> tuple[list[str], str]:
    """kubectl prefix (and a description of it) for the cluster and namespace that run Kubeflow Pipelines.

    kubeflow.kube_context names that cluster in this machine's own kubeconfig (e.g.
    kind-yolo-pipeline); without it the cluster is MLXP, reached with the kubeconfig from the
    credentials, which are only loaded in that case.
    """
    ns = cfg["kubeflow"]["namespace"]
    context = str(cfg["kubeflow"].get("kube_context") or "").strip()
    if context:
        return ["kubectl", "--context", context, "--namespace", ns], f"context          {context}"
    kc = kubectl_kubeconfig_path(load_credentials())
    return ["kubectl", f"--kubeconfig={kc}", "--namespace", ns], f"kubeconfig       {kc}"


def store_code_bundle(cfg: dict, credentials_path: Path, name: str, bundle: bytes) -> None:
    """Put the step code into the Kubeflow Pipelines namespace as ConfigMap <name> (see pipeline_mlx.CODE_FILES).

    The name contains the hash of the bundle, so an existing ConfigMap already has this content.
    """
    kubectl, where = kubeflow_kubectl(cfg, lambda: load_yaml(credentials_path))
    ns = cfg["kubeflow"]["namespace"]
    found = subprocess.run(kubectl + ["get", "configmap", name], capture_output=True, text=True)
    if found.returncode == 0:
        print(f"code: configmap {ns}/{name} is already in the cluster")
        return
    if "NotFound" not in (found.stderr or ""):
        fail(
            f"cannot reach the cluster that runs Kubeflow Pipelines (kubectl {' '.join(where.split())}): "
            f"{(found.stderr or '').strip()[-300:]}\nStart it first (this PC: scripts/local_kubeflow.sh up); "
            "the pipeline's code is stored there when compiling."
        )
    manifest = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": name, "namespace": ns, "labels": {"app.kubernetes.io/managed-by": "yolo-label-train-publish"}},
        "binaryData": {CODE_BUNDLE_KEY: base64.b64encode(bundle).decode("ascii")},
    }
    proc = subprocess.run(kubectl + ["create", "-f", "-"], input=json.dumps(manifest), text=True, capture_output=True)
    if proc.returncode != 0:
        fail(f"could not create configmap {ns}/{name}: {(proc.stderr or proc.stdout or '').strip()[-300:]}")
    print(f"code: configmap {ns}/{name} created")


def collect(cfg: dict, creds: dict) -> dict:
    data = {
        "LABEL_SOURCE_TOKEN": credential(creds, "label_source", "token"),
        "LABEL_SOURCE_USERNAME": credential(creds, "label_source", "username"),
        "HF_DATASET_TOKEN": credential(creds, "hf_dataset", "token"),
        "HF_MODEL_TOKEN": credential(creds, "hf_model", "token"),
        "MLX_KUBECONFIG": read_kubeconfig(creds),
    }
    if not data["HF_DATASET_TOKEN"]:
        fail("hf_dataset.token is required")
    if not data["HF_MODEL_TOKEN"]:
        data["HF_MODEL_TOKEN"] = data["HF_DATASET_TOKEN"]
    assert sorted(data) == sorted(ALL_SECRET_KEYS)
    return data


def run_preflight_locally(cfg: dict, data: dict) -> None:
    """Run the pipeline's preflight step here with the same code and credentials the pod will use.

    It checks MLXP (with mlxp.worker: starts a small CPU pod with the volume and deletes it again;
    with mlxp.notebook: kubectl exec into the notebook), both Hugging Face tokens, the label source
    and the version this run would get. Nothing is uploaded; on MLXP it only makes sure
    mlxp.work_dir exists.
    """
    from yolo_pipeline.mlx import mlx_notebook, mlx_steps

    os.environ.update(data)
    with tempfile.TemporaryDirectory() as tmp:
        # Keep the temporary kubeconfig copy private to this run (removed with the folder).
        mlx_notebook.KUBECONFIG_PATH = Path(tmp) / "kubeconfig.yaml"
        mlx_steps.main(
            [
                "preflight",
                *static_flags(cfg),
                "--label-source", str(cfg["label_source"]["url"]),
                "--label-source-auth", str(cfg["label_source"]["auth"]),
                "--hf-dataset-repo", str(cfg["hf_dataset"]["url"]),
                "--hf-model-repo", str(cfg["hf_model"]["url"]),
                "--hf-model-private", str(bool(cfg["hf_model"]["private"])).lower(),
                "--path-in-repo", str(cfg["hf_model"]["path_in_repo"]),
                "--project", str(cfg["pipeline"]["project"]),
                "--version", str(cfg["pipeline"]["version"]),
                "--version-out-path", str(Path(tmp) / "version"),
                "--label-source-out-path", str(Path(tmp) / "label_source"),
            ]
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=LOCAL_DIR / "config.yaml")
    p.add_argument("--credentials", type=Path, default=LOCAL_DIR / "credentials.yaml")
    p.add_argument("--dry-run", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("secret")
    sub.add_parser("check")
    args = p.parse_args()
    cfg = load_config_mlx(args.config)
    if "mlxp" not in cfg:
        fail("config needs mlxp section")
    creds = load_yaml(args.credentials)
    data = collect(cfg, creds)
    if args.cmd == "check":
        run_preflight_locally(cfg, data)
        return
    ns, name = cfg["kubeflow"]["namespace"], cfg["kubeflow"]["credentials_secret"]
    for k, v in data.items():
        print(f"  {k:<22} {'set' if v else 'empty'}")
    kubectl, where = kubeflow_kubectl(cfg, lambda: creds)
    print(f"  kubectl {where}")
    print(f"  secret namespace         {ns}")
    if args.dry_run:
        return
    manifest = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": name, "namespace": ns},
        "type": "Opaque",
        "stringData": data,
    }
    exists = subprocess.run(kubectl + ["get", "secret", name], capture_output=True).returncode == 0
    proc = subprocess.run(
        kubectl + ["replace" if exists else "create", "-f", "-"],
        input=json.dumps(manifest),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        print(err, file=sys.stderr)
        if "Forbidden" in err and "secrets" in err:
            fail(
                f"cannot create Secret in namespace {ns!r}. "
                f"Set kubeflow.namespace in local/config.yaml to the namespace where "
                f"Kubeflow Pipelines runs (your cluster may use p-omni, not kubeflow). "
                f"Check: kubectl --kubeconfig=... auth can-i create secrets -n <ns>"
            )
        fail(f"kubectl failed ({proc.returncode})")
    print(f"secret {ns}/{name} {'updated' if exists else 'created'}")


if __name__ == "__main__":
    main()
