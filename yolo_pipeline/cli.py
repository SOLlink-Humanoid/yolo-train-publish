#!/usr/bin/env python3
"""Command line for the yolo-label-train-publish Kubeflow pipeline.

    python cli.py secret     local/credentials.yaml -> Kubernetes Secret (asks for missing required values)
    python cli.py compile    local/config.yaml -> build/yolo-label-train-publish.yaml (upload this in the Kubeflow UI)
    python cli.py submit     compile and start a run through the Kubeflow Pipelines API
"""

import argparse
import getpass
import json
import subprocess
import sys
from pathlib import Path

import yaml

from yolo_pipeline.paths import BUILD_DIR, LOCAL_DIR, REPO_ROOT

ROOT = REPO_ROOT
# LOCAL_DIR from yolo_pipeline.paths
DEFAULT_CONFIG = LOCAL_DIR / "config.yaml"
DEFAULT_CREDENTIALS = LOCAL_DIR / "credentials.yaml"
PACKAGE_PATH = BUILD_DIR / "yolo-label-train-publish.yaml"

# config.yaml keys that every run needs; they may be left empty here and filled in the Kubeflow UI instead.
RUN_PARAMETERS = [
    ("label_source", "url"),
    ("hf_dataset", "url"),
    ("gpu_server", "url"),
    ("hf_model", "url"),
    ("pipeline", "project"),
]
REQUIRED_SETTINGS = [
    ("label_source", "auth"),
    ("hf_dataset", "private"),
    ("gpu_server", "jump_url"),
    ("gpu_server", "python_bin"),
    ("gpu_server", "ultralytics_version"),
    ("gpu_server", "timeout_hours"),
    ("gpu_server", "poll_seconds"),
    ("training", "base_model"),
    ("training", "train"),
    ("training", "augment"),
    ("hf_model", "private"),
    ("hf_model", "path_in_repo"),
    ("pipeline", "version"),
    ("kubeflow", "namespace"),
    ("kubeflow", "credentials_secret"),
    ("kubeflow", "base_image"),
    ("kubeflow", "pip_packages"),
    ("kubeflow", "cpu"),
    ("kubeflow", "memory"),
]


def fail(message: str) -> None:
    sys.exit(f"error: {message}")


def load_yaml(path: Path) -> dict:
    if not path.is_file():
        if path.name == "credentials.yaml":
            hint = f"  (cp {LOCAL_DIR / 'credentials.example.yaml'} {path})"
        elif path.name == "config.yaml":
            hint = f"  (cp {LOCAL_DIR / 'config.example.yaml'} {path})"
        else:
            hint = ""
        fail(f"{path} not found{hint}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        fail(f"{path.name} must be a YAML mapping")
    return data


def load_config(path: Path) -> dict:
    cfg = load_yaml(path)
    for section, key in RUN_PARAMETERS + REQUIRED_SETTINGS:
        if not isinstance(cfg.get(section), dict) or key not in cfg[section] or cfg[section][key] is None:
            fail(f"{path.name}: {section}.{key} is missing")
    for section, key in RUN_PARAMETERS:
        cfg[section][key] = str(cfg[section][key]).strip()
    for key in ("train", "augment"):
        if not isinstance(cfg["training"][key], dict):
            fail(f"{path.name}: training.{key} must be a mapping of ultralytics train() arguments")
    if not isinstance(cfg["pipeline"]["version"], int) or cfg["pipeline"]["version"] < 0:
        fail(f"{path.name}: pipeline.version must be 0 (auto) or a positive integer")
    return cfg


def empty_run_parameters(cfg: dict) -> list:
    return [f"{section}.{key}" for section, key in RUN_PARAMETERS if not cfg[section][key]]


# --------------------------------------------------------------------------- #
# compile
# --------------------------------------------------------------------------- #


def strip_unsupported_platform_fields(package_path: Path) -> None:
    """Drop fields newer kfp-kubernetes releases emit that the 2.2.0 backend does not know."""
    documents = list(yaml.safe_load_all(package_path.read_text(encoding="utf-8")))
    changed = False

    def walk(node):
        nonlocal changed
        if isinstance(node, dict):
            if "secretName" in node and "secretNameParameter" in node:
                del node["secretNameParameter"]
                changed = True
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for document in documents:
        if isinstance(document, dict) and "platforms" in document:
            walk(document)
    if changed:
        package_path.write_text(yaml.safe_dump_all(documents, sort_keys=True, allow_unicode=True), encoding="utf-8")


def do_compile(cfg: dict) -> Path:
    from pipeline import compile_pipeline

    compile_pipeline(cfg, PACKAGE_PATH)
    strip_unsupported_platform_fields(PACKAGE_PATH)
    return PACKAGE_PATH


def cmd_compile(args) -> None:
    cfg = load_config(args.config)
    package = do_compile(cfg)
    print(f"compiled: {package}")
    missing = empty_run_parameters(cfg)
    if missing:
        print("empty in local/config.yaml (must be typed in the Kubeflow UI for every run): " + ", ".join(missing))
    print(f"credentials secret expected in the cluster: {cfg['kubeflow']['namespace']}/{cfg['kubeflow']['credentials_secret']}")


# --------------------------------------------------------------------------- #
# secret
# --------------------------------------------------------------------------- #


def credential(creds: dict, section: str, key: str) -> str:
    value = (creds.get(section) or {}).get(key)
    return "" if value is None else str(value).strip()


def read_key_file(path_text: str, what: str) -> str:
    path = Path(path_text).expanduser()
    if not path.is_file():
        fail(f"local/credentials.yaml: {what} points to {path}, which does not exist")
    return path.read_text(encoding="utf-8").strip()


def ask(prompt: str) -> str:
    if not sys.stdin.isatty():
        return ""
    return getpass.getpass(f"{prompt}: ").strip()


def collect_secret(cfg: dict, creds: dict) -> dict:
    """Build the Secret data (all keys always present; unused ones are empty strings)."""

    def ssh_key(prefix: str) -> str:
        inline = credential(creds, "gpu_server", f"{prefix}private_key")
        file_ref = credential(creds, "gpu_server", f"{prefix}private_key_file")
        if inline and file_ref:
            fail(
                f"local/credentials.yaml: set only one of gpu_server.{prefix}private_key "
                f"and gpu_server.{prefix}private_key_file"
            )
        return read_key_file(file_ref, f"gpu_server.{prefix}private_key_file") if file_ref else inline

    data = {
        "LABEL_SOURCE_TOKEN": credential(creds, "label_source", "token"),
        "LABEL_SOURCE_USERNAME": credential(creds, "label_source", "username"),
        "HF_DATASET_TOKEN": credential(creds, "hf_dataset", "token"),
        "HF_MODEL_TOKEN": credential(creds, "hf_model", "token"),
        "GPU_SSH_PRIVATE_KEY": ssh_key(""),
        "GPU_SSH_KEY_PASSPHRASE": credential(creds, "gpu_server", "key_passphrase"),
        "GPU_SSH_PASSWORD": credential(creds, "gpu_server", "password"),
        "GPU_SSH_KNOWN_HOSTS": credential(creds, "gpu_server", "known_hosts"),
        "GPU_JUMP_PRIVATE_KEY": ssh_key("jump_"),
        "GPU_JUMP_KEY_PASSPHRASE": credential(creds, "gpu_server", "jump_key_passphrase"),
        "GPU_JUMP_PASSWORD": credential(creds, "gpu_server", "jump_password"),
    }

    if not data["HF_DATASET_TOKEN"]:
        data["HF_DATASET_TOKEN"] = ask("Hugging Face 데이터셋 저장소 토큰 (write 권한)")
    if not data["HF_DATASET_TOKEN"]:
        fail("hf_dataset.token is required")
    if not data["HF_MODEL_TOKEN"]:
        data["HF_MODEL_TOKEN"] = data["HF_DATASET_TOKEN"]
    if not data["GPU_SSH_PRIVATE_KEY"] and not data["GPU_SSH_PASSWORD"]:
        key_path = ask("GPU 서버 SSH 개인키 파일 경로 (비밀번호로 접속하려면 그냥 Enter)")
        if key_path:
            data["GPU_SSH_PRIVATE_KEY"] = read_key_file(key_path, "the SSH key path")
        else:
            data["GPU_SSH_PASSWORD"] = ask("GPU 서버 SSH 비밀번호")
    if not data["GPU_SSH_PRIVATE_KEY"] and not data["GPU_SSH_PASSWORD"]:
        fail("gpu_server needs private_key_file, private_key or password")
    if cfg["label_source"]["auth"].strip().lower() != "none" and not data["LABEL_SOURCE_TOKEN"]:
        data["LABEL_SOURCE_TOKEN"] = ask(f"라벨링 데이터 저장소 토큰 (auth: {cfg['label_source']['auth']}, 필요 없으면 Enter)")

    from pipeline import ALL_SECRET_KEYS

    assert sorted(data) == sorted(ALL_SECRET_KEYS), "secret keys out of sync with pipeline.py"
    return data


def cmd_secret(args) -> None:
    cfg = load_config(args.config)
    data = collect_secret(cfg, load_yaml(args.credentials))
    namespace, name = cfg["kubeflow"]["namespace"], cfg["kubeflow"]["credentials_secret"]
    print(f"secret {namespace}/{name}:")
    for key, value in data.items():
        print(f"  {key:<24} {'set (' + str(len(value)) + ' chars)' if value else '(empty)'}")
    if not data["GPU_SSH_KNOWN_HOSTS"]:
        print("note: gpu_server.known_hosts is empty, so the pipeline will not verify the GPU server's host key")
    if args.dry_run:
        print("dry run: nothing was sent to the cluster")
        return

    manifest = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": name, "namespace": namespace, "labels": {"app.kubernetes.io/part-of": "yolo-label-train-publish"}},
        "type": "Opaque",
        "stringData": data,
    }
    kubectl = ["kubectl", "--namespace", namespace]
    exists = subprocess.run(kubectl + ["get", "secret", name], capture_output=True).returncode == 0
    result = subprocess.run(kubectl + ["replace" if exists else "create", "-f", "-"], input=json.dumps(manifest), text=True)
    if result.returncode != 0:
        fail("kubectl could not write the secret (see the message above)")


# --------------------------------------------------------------------------- #
# submit
# --------------------------------------------------------------------------- #


def cmd_submit(args) -> None:
    import kfp

    cfg = load_config(args.config)
    missing = empty_run_parameters(cfg)
    if missing:
        fail("fill these in local/config.yaml before submitting: " + ", ".join(missing))
    kf = cfg["kubeflow"]
    host = str(kf.get("host") or "").strip()
    if not host:
        fail("kubeflow.host is empty in local/config.yaml (or upload the compiled YAML in the Kubeflow UI instead)")
    creds = load_yaml(args.credentials)
    package = do_compile(cfg)
    client = kfp.Client(
        host=host,
        namespace=kf["namespace"],
        existing_token=credential(creds, "kubeflow", "token") or None,
        cookies=credential(creds, "kubeflow", "cookies") or None,
    )
    run = client.create_run_from_pipeline_package(
        str(package),
        arguments={},
        run_name=args.run_name,
        experiment_name=str(kf.get("experiment") or "yolo-label-train-publish"),
        namespace=kf["namespace"],
        enable_caching=False,
    )
    print(f"run started: {run.run_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--credentials", type=Path, default=DEFAULT_CREDENTIALS)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("compile", help="write build/yolo-label-train-publish.yaml").set_defaults(func=cmd_compile)

    p = sub.add_parser("secret", help="create/update the Kubernetes Secret from local/credentials.yaml")
    p.add_argument("--dry-run", action="store_true", help="show which keys would be set, without touching the cluster")
    p.set_defaults(func=cmd_secret)

    p = sub.add_parser("submit", help="compile and start a run via the Kubeflow Pipelines API")
    p.add_argument("--run-name", default=None)
    p.set_defaults(func=cmd_submit)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
