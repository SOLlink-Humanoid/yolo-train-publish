"""KFP v2 pipeline: Roboflow→HF → MLXP (kubeconfig; worker pod or notebook) → HF model."""

import gzip
import hashlib
import io
import json
import shlex
import sys
import tarfile
from pathlib import Path

from kfp import dsl
from kfp.kubernetes import use_config_map_as_volume, use_secret_as_env

from yolo_pipeline.mlx import worker_pod
from yolo_pipeline.mlx.mlx_notebook import MlxNotebookError
from yolo_pipeline.paths import REPO_ROOT

# The step code. It is not put into the pipeline YAML: Kubeflow copies each step's command into
# the run's workflow object several times, and with the code inside, that object grows past the
# 1MB Kubernetes allows after a few steps. Instead the code is stored once as a ConfigMap next
# to the credentials Secret (compile does this) and mounted into every step.
# It is unpacked with the same layout in the step pod, so `yolo_pipeline.*` imports work there too.
CODE_FILES: tuple[str, ...] = (
    "yolo_pipeline/__init__.py",
    "yolo_pipeline/paths.py",
    "yolo_pipeline/steps.py",
    "yolo_pipeline/pipeline_manifest.py",
    "yolo_pipeline/label_source_adapter.py",
    "yolo_pipeline/label_source_factory.py",
    "yolo_pipeline/roboflow_source.py",
    "yolo_pipeline/roboflow_label_adapter.py",
    "yolo_pipeline/compute_adapter.py",
    "yolo_pipeline/compute_factory.py",
    "yolo_pipeline/mlx/__init__.py",
    "yolo_pipeline/mlx/mlx_steps.py",
    "yolo_pipeline/mlx/mlx_compute_backend.py",
    "yolo_pipeline/mlx/mlx_notebook.py",
    "yolo_pipeline/mlx/worker_pod.py",
    "yolo_pipeline/mlx/fetch_dataset.py",
    "remote/train.py",
    "remote/setup_env.sh",
)
CODE_MOUNT_PATH = "/pipeline-code"
CODE_BUNDLE_KEY = "bundle.tar.gz"
MAX_CODE_BUNDLE_BYTES = 700_000  # a ConfigMap holds at most 1MB, and the bundle is stored base64-encoded

SECRET_GROUPS = {
    "label": ("LABEL_SOURCE_TOKEN", "LABEL_SOURCE_USERNAME"),
    "hf_dataset": ("HF_DATASET_TOKEN",),
    "hf_model": ("HF_MODEL_TOKEN",),
    "mlx": ("MLX_KUBECONFIG",),
}
ALL_SECRET_KEYS = tuple(k for keys in SECRET_GROUPS.values() for k in keys)

# The step pod may be amd64 (a cloud cluster) or arm64 (a cluster on an Apple Silicon Mac).
KUBECTL_INSTALL = r"""
if ! command -v kubectl >/dev/null 2>&1; then
  case "$(uname -m)" in aarch64|arm64) arch=arm64 ;; *) arch=amd64 ;; esac
  python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
    "https://dl.k8s.io/release/v1.33.4/bin/linux/${arch}/kubectl" /tmp/kubectl
  chmod +x /tmp/kubectl
  export PATH="/tmp:${PATH}"
fi
"""


def code_bundle() -> bytes:
    """tar.gz of CODE_FILES; the same sources always give the same bytes."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for relpath in CODE_FILES:
            data = (REPO_ROOT / relpath).read_bytes()
            info = tarfile.TarInfo(relpath)
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    bundle = gzip.compress(raw.getvalue(), mtime=0)
    if len(bundle) > MAX_CODE_BUNDLE_BYTES:
        raise RuntimeError(f"code bundle too large for a ConfigMap ({len(bundle)} bytes)")
    return bundle


def code_config_map_name(bundle: bytes) -> str:
    """Named after the content: a compiled pipeline always runs exactly the code it was compiled with."""
    return f"yolo-pipeline-code-{hashlib.sha256(bundle).hexdigest()[:12]}"


def mlxp_target_flags(mlx: dict) -> list[str]:
    """Where the MLXP side runs: mlxp.worker (a pod per run) wins over mlxp.notebook."""
    worker = mlx.get("worker") or None
    notebook = str(mlx.get("notebook") or "").strip()
    if worker:
        try:
            worker_pod.normalize(worker, str(mlx["work_dir"]))
        except MlxNotebookError as exc:
            sys.exit(f"error: config: {exc}")
        return ["--mlxp-worker", json.dumps(worker, sort_keys=True)]
    if notebook:
        return ["--mlxp-notebook", notebook]
    sys.exit("error: config: set mlxp.worker (a pod per run) or mlxp.notebook (a notebook that is already running)")


def static_flags(cfg: dict) -> list[str]:
    """Flags fixed at compile time (config.yaml). Every step gets all of them, so each step
    computes the same run manifest."""
    mlx = cfg["mlxp"]
    training = cfg["training"]
    train_json = json.dumps(
        {"model": training["base_model"], "train": {**training["train"], **training["augment"]}},
        sort_keys=True,
    )
    compute_backend = str((cfg.get("compute") or {}).get("backend") or "mlxp").strip() or "mlxp"
    flags = [
        "--compute-backend", compute_backend,
        "--mlxp-namespace", str(mlx["namespace"]),
        *mlxp_target_flags(mlx),
        "--mlxp-work-dir", str(mlx["work_dir"]),
        "--mlxp-python-bin", str(mlx.get("python_bin") or "python3"),
        "--mlxp-ultralytics-version", str(mlx["ultralytics_version"]),
        "--mlxp-timeout-hours", str(mlx["timeout_hours"]),
        "--mlxp-poll-seconds", str(mlx["poll_seconds"]),
        "--hf-dataset-private", str(bool(cfg["hf_dataset"].get("private", True))).lower(),
        "--train-params", train_json,
    ]
    container = str(mlx.get("container") or "").strip()
    if container:
        flags += ["--mlxp-container", container]
    return flags


def step_shell(packages: list[str], step: str, flags: str) -> str:
    """Shell script for one step: unpack the mounted code bundle, install the packages, run the step."""
    pkgs = " ".join(shlex.quote(p) for p in packages)
    # Packages go into a folder of their own, so the step works whatever user the image runs as.
    script = f"""set -e
d=/tmp/yolo-train-publish
mkdir -p "$d"
python3 -c 'import sys, tarfile; tarfile.open(sys.argv[1], mode="r:gz").extractall(sys.argv[2])' "${{YOLO_PIPELINE_CODE:-{CODE_MOUNT_PATH}/{CODE_BUNDLE_KEY}}}" "$d"
[ -w "${{HOME:-/}}" ] || export HOME=/tmp
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
python3 -m pip install --quiet --target "$d/site-packages" {pkgs}
{KUBECTL_INSTALL}
cd "$d"
export PYTHONPATH="$d:$d/site-packages${{PYTHONPATH:+:$PYTHONPATH}}" HF_HOME="${{HF_HOME:-/tmp/huggingface}}"
exec python3 -u -m yolo_pipeline.mlx.mlx_steps {step} {flags}
"""
    return script


def configure(task, cfg: dict, secret_groups: tuple[str, ...], code_config_map: str) -> None:
    kf = cfg["kubeflow"]
    task.set_cpu_limit(kf["cpu"])
    task.set_memory_limit(kf["memory"])
    task.set_caching_options(False)
    use_config_map_as_volume(task, config_map_name=code_config_map, mount_path=CODE_MOUNT_PATH)
    secret_name = kf["credentials_secret"]
    for group in secret_groups:
        keys = SECRET_GROUPS[group]
        use_secret_as_env(
            task,
            secret_name=secret_name,
            secret_key_to_env={k: k for k in keys},
        )


def build_pipeline(cfg: dict, code_config_map: str) -> dsl.pipeline:
    pkgs = list(dict.fromkeys([*cfg["kubeflow"]["pip_packages"], "kubernetes"]))
    base = cfg["kubeflow"]["base_image"]
    static = shlex.join(static_flags(cfg))

    def spec(step: str, run_flags: str, step_flags: str) -> dsl.ContainerSpec:
        return dsl.ContainerSpec(image=base, command=["sh", "-c", step_shell(pkgs, step, f"{static} {run_flags} {step_flags}")])

    def run_flags(
        label_source, label_source_auth, hf_dataset_repo_url, hf_model_repo_url, hf_model_private, path_in_repo, project, version
    ) -> str:
        """Run parameters as flags. The values are Kubeflow placeholders, replaced before the shell runs."""
        return (
            f"--label-source '{label_source}' --label-source-auth '{label_source_auth}' "
            f"--hf-dataset-repo '{hf_dataset_repo_url}' --hf-model-repo '{hf_model_repo_url}' "
            f"--hf-model-private '{hf_model_private}' --path-in-repo '{path_in_repo}' "
            f"--project '{project}' --version '{version}'"
        )

    @dsl.container_component
    def preflight(
        label_source: str,
        label_source_auth: str,
        hf_dataset_repo_url: str,
        hf_model_repo_url: str,
        hf_model_private: bool,
        path_in_repo: str,
        project: str,
        version: int,
        resolved_version: dsl.OutputPath(str),
        resolved_label_source: dsl.OutputPath(str),
    ):
        return spec(
            "preflight",
            run_flags(
                label_source, label_source_auth, hf_dataset_repo_url, hf_model_repo_url, hf_model_private, path_in_repo, project, version
            ),
            f"--version-out-path '{resolved_version}' --label-source-out-path '{resolved_label_source}'",
        )

    @dsl.container_component
    def ingest(
        label_source: str,
        label_source_auth: str,
        hf_dataset_repo_url: str,
        hf_model_repo_url: str,
        hf_model_private: bool,
        path_in_repo: str,
        project: str,
        version: str,
        dataset_revision: dsl.OutputPath(str),
        dataset_summary: dsl.OutputPath(str),
    ):
        return spec(
            "ingest",
            run_flags(
                label_source, label_source_auth, hf_dataset_repo_url, hf_model_repo_url, hf_model_private, path_in_repo, project, version
            ),
            f"--dataset-revision-out '{dataset_revision}' --dataset-summary-out '{dataset_summary}'",
        )

    @dsl.container_component
    def mlx_sync(
        label_source: str,
        label_source_auth: str,
        hf_dataset_repo_url: str,
        hf_model_repo_url: str,
        hf_model_private: bool,
        path_in_repo: str,
        project: str,
        version: str,
        dataset_revision: str,
        remote_dataset_dir: dsl.OutputPath(str),
    ):
        return spec(
            "mlx_sync",
            run_flags(
                label_source, label_source_auth, hf_dataset_repo_url, hf_model_repo_url, hf_model_private, path_in_repo, project, version
            ),
            f"--dataset-revision '{dataset_revision}' --remote-dataset-dir-path '{remote_dataset_dir}'",
        )

    @dsl.container_component
    def mlx_train(
        label_source: str,
        label_source_auth: str,
        hf_dataset_repo_url: str,
        hf_model_repo_url: str,
        hf_model_private: bool,
        path_in_repo: str,
        project: str,
        version: str,
        dataset_revision: str,
        metrics: dsl.OutputPath(str),
        remote_run_dir: dsl.OutputPath(str),
    ):
        return spec(
            "mlx_train",
            run_flags(
                label_source, label_source_auth, hf_dataset_repo_url, hf_model_repo_url, hf_model_private, path_in_repo, project, version
            ),
            f"--dataset-revision '{dataset_revision}' --metrics-path '{metrics}' --remote-run-dir-path '{remote_run_dir}'",
        )

    @dsl.container_component
    def publish(
        label_source: str,
        label_source_auth: str,
        hf_dataset_repo_url: str,
        hf_model_repo_url: str,
        hf_model_private: bool,
        path_in_repo: str,
        project: str,
        version: str,
        dataset_revision: str,
        model_revision: dsl.OutputPath(str),
        model_url: dsl.OutputPath(str),
    ):
        return spec(
            "publish",
            run_flags(
                label_source, label_source_auth, hf_dataset_repo_url, hf_model_repo_url, hf_model_private, path_in_repo, project, version
            ),
            f"--dataset-revision '{dataset_revision}' --model-revision-path '{model_revision}' --model-url-path '{model_url}'",
        )

    @dsl.pipeline(name="yolo-train-publish-mlx")
    def yolo_label_train_publish_mlx(
        label_source_url: str = cfg["label_source"]["url"],
        label_source_auth: str = cfg["label_source"]["auth"],
        hf_dataset_repo_url: str = cfg["hf_dataset"]["url"],
        hf_model_repo_url: str = cfg["hf_model"]["url"],
        hf_model_private: bool = cfg["hf_model"]["private"],
        path_in_repo: str = cfg["hf_model"]["path_in_repo"],
        project: str = cfg["pipeline"]["project"],
        version: int = cfg["pipeline"]["version"],
    ):
        shared = dict(
            label_source_auth=label_source_auth,
            hf_dataset_repo_url=hf_dataset_repo_url,
            hf_model_repo_url=hf_model_repo_url,
            hf_model_private=hf_model_private,
            path_in_repo=path_in_repo,
            project=project,
        )
        pf = preflight(label_source=label_source_url, version=version, **shared)
        configure(pf, cfg, ("label", "hf_dataset", "hf_model", "mlx"), code_config_map)

        # Later steps use the version and the label source exactly as preflight resolved them.
        pinned = dict(
            label_source=pf.outputs["resolved_label_source"],
            version=pf.outputs["resolved_version"],
            **shared,
        )
        ing = ingest(**pinned)
        configure(ing, cfg, ("label", "hf_dataset"), code_config_map)

        syn = mlx_sync(dataset_revision=ing.outputs["dataset_revision"], **pinned)
        configure(syn, cfg, ("hf_dataset", "mlx"), code_config_map)

        trn = mlx_train(dataset_revision=ing.outputs["dataset_revision"], **pinned)
        configure(trn, cfg, ("mlx",), code_config_map)
        trn.after(syn)

        pub = publish(dataset_revision=ing.outputs["dataset_revision"], **pinned)
        configure(pub, cfg, ("hf_model", "mlx"), code_config_map)
        pub.after(trn)

    return yolo_label_train_publish_mlx


def compile_pipeline(cfg: dict, package_path: Path) -> tuple[str, bytes]:
    """Write the pipeline YAML. Returns (ConfigMap name, code bundle): the YAML only runs on a
    cluster where that ConfigMap exists in the Kubeflow Pipelines namespace."""
    from kfp.compiler import Compiler

    bundle = code_bundle()
    name = code_config_map_name(bundle)
    package_path.parent.mkdir(parents=True, exist_ok=True)
    Compiler().compile(build_pipeline(cfg, name), str(package_path))
    return name, bundle
