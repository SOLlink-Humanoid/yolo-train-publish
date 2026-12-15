"""KFP v2 pipeline: Roboflow→HF → MLXP notebook (kubeconfig) → HF model."""

import base64
import gzip
import io
import tarfile
from pathlib import Path

from kfp import dsl
from kfp.kubernetes import use_secret_as_env

from yolo_pipeline.paths import REPO_ROOT

EMBEDDED_FILES: tuple[tuple[str, str], ...] = (
    ("yolo_pipeline/steps.py", "steps.py"),
    ("yolo_pipeline/mlx/mlx_steps.py", "mlx_steps.py"),
    ("yolo_pipeline/mlx/mlx_notebook.py", "mlx_notebook.py"),
    ("yolo_pipeline/roboflow_source.py", "roboflow_source.py"),
    ("yolo_pipeline/pipeline_manifest.py", "pipeline_manifest.py"),
    ("remote/train.py", "remote/train.py"),
    ("remote/setup_env.sh", "remote/setup_env.sh"),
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
  curl -fsSL -o /tmp/kubectl "https://dl.k8s.io/release/v1.29.9/bin/linux/amd64/kubectl"
  chmod +x /tmp/kubectl
  export PATH="/tmp:${PATH}"
fi
"""


def embedded_code() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for relpath, arcname in EMBEDDED_FILES:
            tar.add(REPO_ROOT / relpath, arcname=arcname)
    raw = buf.getvalue()
    if len(raw) > MAX_EMBEDDED_BYTES_PER_STEP:
        raise RuntimeError(f"embedded bundle too large ({len(raw)} bytes)")
    return base64.b64encode(raw).decode("ascii")


def step_shell(packages: list[str], mlx_subcommand: str) -> tuple[str, str]:
    pkgs = " ".join(packages)
    code = embedded_code()
    script = f"""set -e
d=/tmp/yolo-label-train-publish
mkdir -p "$d"
python3 -c 'import base64, io, sys, tarfile; tarfile.open(fileobj=io.BytesIO(base64.b64decode(sys.argv[1])), mode="r:gz").extractall(sys.argv[2])' "$1" "$d"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
python3 -m pip install --quiet --no-warn-script-location {pkgs} || python3 -m pip install --quiet --no-warn-script-location --user {pkgs}
{KUBECTL_INSTALL}
exec python3 -u "$d/mlx_steps.py" {mlx_subcommand}
"""
    return script, code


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
    pkgs = list(cfg["kubeflow"]["pip_packages"]) + ["kubernetes"]
    base = cfg["kubeflow"]["base_image"]
    mlx = cfg["mlxp"]
    train_j = cfg["training"]
    train_payload = {
        "model": train_j["base_model"],
        "train": {**train_j["train"], **train_j["augment"]},
    }
    import json

    train_json = json.dumps(train_payload)
    ls = cfg["label_source"]
    hf_m = cfg["hf_model"]
    manifest_flags = (
        f"--label-source {ls['url']} --label-source-auth {ls['auth']} "
        f"--hf-dataset-repo {cfg['hf_dataset']['url']} --hf-model-repo {hf_m['url']} "
        f"--hf-model-private {str(hf_m['private']).lower()} --path-in-repo {hf_m['path_in_repo']} "
        f"--train-params '{train_json}'"
    )

    @dsl.container_component
    def preflight(
        label_source_url: str,
        label_source_auth: str,
        hf_dataset_repo_url: str,
        hf_model_repo_url: str,
        project: str,
        version: int,
        resolved_version: dsl.OutputPath(str),
    ):
        script, blob = step_shell(
            pkgs,
            "preflight "
            f"--mlxp-namespace {mlx['namespace']} --mlxp-notebook {mlx['notebook']} "
            f"--mlxp-work-dir {mlx['work_dir']} --mlxp-container {mlx.get('container', '')} "
            f"--mlxp-python-bin {mlx['python_bin']} "
            f"--label-source {label_source_url} --label-source-auth {label_source_auth} "
            f"--hf-dataset-repo {hf_dataset_repo_url} --hf-model-repo {hf_model_repo_url} "
            f"--project {project} --version {version} --version-out-path {resolved_version}",
        )
        return dsl.ContainerSpec(image=base, command=["sh", "-c", script, blob])

    @dsl.container_component
    def ingest(
        label_source_url: str,
        label_source_auth: str,
        hf_dataset_repo_url: str,
        project: str,
        version: str,
        dataset_revision: dsl.OutputPath(str),
        dataset_summary: dsl.OutputPath(str),
    ):
        script, blob = step_shell(
            pkgs,
            "ingest "
            f"--mlxp-namespace {mlx['namespace']} --mlxp-notebook {mlx['notebook']} "
            f"--mlxp-work-dir {mlx['work_dir']} "
            f"{manifest_flags} --project {project} --version {version} "
            f"--dataset-revision-out {dataset_revision} --dataset-summary-out {dataset_summary}",
        )
        return dsl.ContainerSpec(image=base, command=["sh", "-c", script, blob])

    @dsl.container_component
    def mlx_sync(
        hf_dataset_repo_url: str,
        project: str,
        version: str,
        dataset_revision: str,
        remote_dataset_dir: dsl.OutputPath(str),
    ):
        script, blob = step_shell(
            pkgs,
            "mlx_sync "
            f"--mlxp-namespace {mlx['namespace']} --mlxp-notebook {mlx['notebook']} "
            f"--mlxp-work-dir {mlx['work_dir']} --mlxp-container {mlx.get('container', '')} "
            f"{manifest_flags} --project {project} --version {version} "
            f"--dataset-revision {dataset_revision} --remote-dataset-dir-path {remote_dataset_dir}",
        )
        return dsl.ContainerSpec(image=base, command=["sh", "-c", script, blob])

    @dsl.container_component
    def mlx_train(
        project: str,
        version: str,
        dataset_revision: str,
        metrics: dsl.OutputPath(str),
        remote_run_dir: dsl.OutputPath(str),
    ):
        script, blob = step_shell(
            pkgs,
            "mlx_train "
            f"--mlxp-namespace {mlx['namespace']} --mlxp-notebook {mlx['notebook']} "
            f"--mlxp-work-dir {mlx['work_dir']} --mlxp-container {mlx.get('container', '')} "
            f"--mlxp-python-bin {mlx['python_bin']} --mlxp-ultralytics-version {mlx['ultralytics_version']} "
            f"--mlxp-timeout-hours {mlx['timeout_hours']} --mlxp-poll-seconds {mlx['poll_seconds']} "
            f"{manifest_flags} --project {project} --version {version} "
            f"--dataset-revision {dataset_revision} "
            f"--metrics-path {metrics} --remote-run-dir-path {remote_run_dir}",
        )
        return dsl.ContainerSpec(image=base, command=["sh", "-c", script, blob])

    @dsl.container_component
    def publish(
        project: str,
        version: str,
        hf_model_repo_url: str,
        hf_model_private: bool,
        path_in_repo: str,
        dataset_revision: str,
        metrics: str,
        model_revision: dsl.OutputPath(str),
        model_url: dsl.OutputPath(str),
    ):
        script, blob = step_shell(
            pkgs,
            "publish "
            f"--mlxp-namespace {mlx['namespace']} --mlxp-notebook {mlx['notebook']} "
            f"--mlxp-work-dir {mlx['work_dir']} --mlxp-container {mlx.get('container', '')} "
            f"{manifest_flags} --project {project} --version {version} "
            f"--dataset-revision {dataset_revision} "
            f"--metrics-path {metrics} --model-revision-path {model_revision} --model-url-path {model_url}",
        )
        return dsl.ContainerSpec(image=base, command=["sh", "-c", script, blob])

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
        pf = preflight(
            label_source_url=label_source_url,
            label_source_auth=label_source_auth,
            hf_dataset_repo_url=hf_dataset_repo_url,
            hf_model_repo_url=hf_model_repo_url,
            project=project,
            version=version,
        )
        configure(pf, cfg, ("label", "hf_dataset", "hf_model", "mlx"))

        ing = ingest(
            label_source_url=label_source_url,
            label_source_auth=label_source_auth,
            hf_dataset_repo_url=hf_dataset_repo_url,
            project=project,
            version=pf.outputs["resolved_version"],
        )
        configure(ing, cfg, ("label", "hf_dataset"))
        ing.after(pf)

        syn = mlx_sync(
            hf_dataset_repo_url=hf_dataset_repo_url,
            project=project,
            version=pf.outputs["resolved_version"],
            dataset_revision=ing.outputs["dataset_revision"],
        )
        configure(syn, cfg, ("hf_dataset", "mlx"))
        syn.after(ing)

        trn = mlx_train(
            project=project,
            version=pf.outputs["resolved_version"],
            dataset_revision=ing.outputs["dataset_revision"],
        )
        configure(trn, cfg, ("mlx",))
        trn.after(syn)

        pub = publish(
            project=project,
            version=pf.outputs["resolved_version"],
            hf_model_repo_url=hf_model_repo_url,
            hf_model_private=hf_model_private,
            path_in_repo=path_in_repo,
            dataset_revision=ing.outputs["dataset_revision"],
            metrics=trn.outputs["metrics"],
        )
        configure(pub, cfg, ("hf_model", "mlx"))
        pub.after(trn)

    return yolo_label_train_publish_mlx


def compile_pipeline(cfg: dict, package_path: Path) -> None:
    from kfp.compiler import Compiler

    package_path.parent.mkdir(parents=True, exist_ok=True)
    Compiler().compile(build_pipeline(cfg), str(package_path))