#!/usr/bin/env python3
"""Secret helper for MLX pipeline (kubeconfig + HF tokens, no SSH)."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"

from pipeline_mlx import ALL_SECRET_KEYS, SECRET_GROUPS  # noqa: E402
from cli import LOCAL_DIR, credential, load_yaml, read_key_file  # noqa: E402
from compile_mlx import load_config_mlx  # noqa: E402


def fail(msg: str) -> None:
    sys.exit(f"error: {msg}")


def read_kubeconfig(creds: dict) -> str:
    inline = (creds.get("mlxp") or {}).get("kubeconfig", "").strip()
    path_ref = (creds.get("mlxp") or {}).get("kubeconfig_file", "").strip()
    if inline and path_ref:
        fail("set only one of mlxp.kubeconfig_file and mlxp.kubeconfig")
    if path_ref:
        return read_key_file(path_ref, "mlxp.kubeconfig_file")
    if inline:
        return inline
    fail("mlxp.kubeconfig_file or mlxp.kubeconfig is required")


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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=LOCAL_DIR / "config.yaml")
    p.add_argument("--credentials", type=Path, default=LOCAL_DIR / "credentials.yaml")
    p.add_argument("--dry-run", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("secret")
    args = p.parse_args()
    if args.cmd != "secret":
        return
    cfg = load_config_mlx(args.config)
    if "mlxp" not in cfg:
        fail("config needs mlxp section")
    data = collect(cfg, load_yaml(args.credentials))
    ns, name = cfg["kubeflow"]["namespace"], cfg["kubeflow"]["credentials_secret"]
    for k, v in data.items():
        print(f"  {k:<22} {'set' if v else 'empty'}")
    if args.dry_run:
        return
    manifest = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": name, "namespace": ns},
        "type": "Opaque",
        "stringData": data,
    }
    kubectl = ["kubectl", "--namespace", ns]
    exists = subprocess.run(kubectl + ["get", "secret", name], capture_output=True).returncode == 0
    subprocess.run(
        kubectl + ["replace" if exists else "create", "-f", "-"],
        input=json.dumps(manifest),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()