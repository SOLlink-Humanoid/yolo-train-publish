"""KFP v2 pipeline: Roboflow→HF → MLXP notebook (kubeconfig) → HF model."""

import base64
import io
import json
import shlex
import tarfile
from pathlib import Path

from kfp import dsl
from kfp.kubernetes import use_secret_as_env

from yolo_pipeline.paths import REPO_ROOT

# Unpacked with the same layout in the step pod, so `yolo_pipeline.*` imports work there too.
EMBEDDED_FILES: tuple[str, ...] = (
    "yolo_pipeline/__init__.py",
    "yolo_pipeline/paths.py",
    "yolo_pipeline/steps.py",
    "yolo_pipeline/pipeline_manifest.py",
    "yolo_pipeline/roboflow_source.py",
    "yolo_pipeline/mlx/__init__.py",
    "yolo_pipeline/mlx/mlx_steps.py",
    "yolo_pipeline/mlx/mlx_notebook.py",
    "remote/train.py",
    "remote/setup_env.sh",
)
MAX_EMBEDDED_BYTES_PER_STEP = 55_000

SECRET_GROUPS = {
    "label": ("LABEL_SOURCE_TOKEN", "LABEL_SOURCE_USERNAME"),
    "hf_dataset": ("HF_DATASET_TOKEN",),
    "hf_model": ("HF_MODEL_TOKEN",),
    "mlx": ("MLX_KUBECONFIG",),
}
ALL_SECRET_KEYS = tuple(k for keys in SECRET_GROUPS.values() for k in keys)

KUBECTL_INSTALL = r"""
if ! command -v kubectl >/dev/null 2>&1; then
  python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
    "https://dl.k8s.io/release/v1.29.9/bin/linux/amd64/kubectl" /tmp/kubectl
  chmod +x /tmp/kubectl
  export PATH="/tmp:${PATH}"
fi
"""


def embedded_code() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for relpath in EMBEDDED_FILES:
            tar.add(REPO_ROOT / relpath, arcname=relpath)
    raw = buf.getvalue()
    if len(raw) > MAX_EMBEDDED_BYTES_PER_STEP:
        raise RuntimeError(f"embedded bundle too large ({len(raw)} bytes)")
    return base64.b64encode(raw).decode("ascii")


def static_flags(cfg: dict) -> list[str]:
    """Flags fixed at compile time (config.yaml). Every step gets all of them, so each step
    computes the same run manifest."""
    mlx = cfg["mlxp"]
    training = cfg["training"]
    train_json = json.dumps(
        {"model": training["base_model"], "train": {**training["train"], **training["augment"]}},
        sort_keys=True,
    )
    flags = [
        "--mlxp-namespace", str(mlx["namespace"]),
        "--mlxp-notebook", str(mlx["notebook"]),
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


def step_shell(packages: list[str], step: str, flags: str) -> tuple[str, str]:
    """Shell script for one step and the code bundle it unpacks (passed as "$1")."""
    pkgs = " ".join(shlex.quote(p) for p in packages)
    script = f"""set -e
d=/tmp/yolo-label-train-publish
mkdir -p "$d"
python3 -c 'import base64, io, sys, tarfile; tarfile.open(fileobj=io.BytesIO(base64.b64decode(sys.argv[1])), mode="r:gz").extractall(sys.argv[2])' "$1" "$d"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
python3 -m pip install --quiet --no-warn-script-location {pkgs} || python3 -m pip install --quiet --no-warn-script-location --user {pkgs}
{KUBECTL_INSTALL}
cd "$d"
export PYTHONPATH="$d${{PYTHONPATH:+:$PYTHONPATH}}" HF_HOME="${{HF_HOME:-/tmp/huggingface}}"
exec python3 -u -m yolo_pipeline.mlx.mlx_steps {step} {flags}
"""
    return script, embedded_code()


def configure(task, cfg: dict, secret_groups: tuple[str, ...]) -> None:
    kf = cfg["kubeflow"]
    task.set_cpu_limit(kf["cpu"])
    task.set_memory_limit(kf["memory"])
    task.set_caching_options(False)
    secret_name = kf["credentials_secret"]
    for group in secret_groups:
        keys = SECRET_GROUPS[group]
        use_secret_as_env(
            task,
            secret_name=secret_name,
            secret_key_to_env={k: k for k in keys},
        )


def build_pipeline(cfg: dict) -> dsl.pipeline:
    pkgs = list(dict.fromkeys([*cfg["kubeflow"]["pip_packages"], "kubernetes"]))
    base = cfg["kubeflow"]["base_image"]
    static = shlex.join(static_flags(cfg))

    def spec(step: str, run_flags: str, step_flags: str) -> dsl.ContainerSpec:
        script, blob = step_shell(pkgs, step, f"{static} {run_flags} {step_flags}")
        # sh -c <script> <$0> <$1>: the bundle must be the second word after the script.
        return dsl.ContainerSpec(image=base, command=["sh", "-c", script, "step", blob])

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

    @dsl.pipeline(name="yolo-label-train-publish-mlx")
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
        configure(pf, cfg, ("label", "hf_dataset", "hf_model", "mlx"))

        # Later steps use the version and the label source exactly as preflight resolved them.
        pinned = dict(
            label_source=pf.outputs["resolved_label_source"],
            version=pf.outputs["resolved_version"],
            **shared,
        )
        ing = ingest(**pinned)
        configure(ing, cfg, ("label", "hf_dataset"))

        syn = mlx_sync(dataset_revision=ing.outputs["dataset_revision"], **pinned)
        configure(syn, cfg, ("hf_dataset", "mlx"))

        trn = mlx_train(dataset_revision=ing.outputs["dataset_revision"], **pinned)
        configure(trn, cfg, ("mlx",))
        trn.after(syn)

        pub = publish(dataset_revision=ing.outputs["dataset_revision"], **pinned)
        configure(pub, cfg, ("hf_model", "mlx"))
        pub.after(trn)

    return yolo_label_train_publish_mlx


def compile_pipeline(cfg: dict, package_path: Path) -> None:
    from kfp.compiler import Compiler

    package_path.parent.mkdir(parents=True, exist_ok=True)
    Compiler().compile(build_pipeline(cfg), str(package_path))
