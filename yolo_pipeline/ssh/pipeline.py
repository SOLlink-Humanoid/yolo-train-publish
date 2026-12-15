"""Kubeflow Pipelines (KFP v2) definition of yolo-label-train-publish.

    preflight -> ingest -> sync -> train -> publish

    preflight  check tokens / SSH access, pick the version number (v<N>)
    ingest     label URL -> validate -> Hugging Face dataset repo (commit + tag v<N>)
    sync       Hugging Face dataset @ that commit -> GPU server
    train      run remote/train.py on the GPU server, stream its log
    publish    best.pt from the GPU server -> Hugging Face model repo (commit + tag v<N>)

Every step runs steps.py, which is embedded (compressed) into the compiled YAML together
with remote/train.py and remote/setup_env.sh, so no custom container image is needed.
Steps exchange only small strings (version, dataset commit, remote paths); the
data itself travels through Hugging Face and the GPU server.
"""

import base64
import gzip
import io
import tarfile
from pathlib import Path

from kfp import compiler, dsl, kubernetes

from yolo_pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
PIPELINE_NAME = "yolo-label-train-publish"
EMBEDDED_FILES = ("yolo_pipeline/steps.py", "remote/train.py", "remote/setup_env.sh")
# The Kubeflow Pipelines 2.2.0 backend keeps every step's command in the Argo Workflow's
# annotations, and Kubernetes caps all annotations of an object at 256 KiB in total.
# The code is therefore embedded as one base64 tar.gz per step, and the size is checked.
MAX_EMBEDDED_BYTES_PER_STEP = 40_000

# $0 is the base64 tar.gz of EMBEDDED_FILES; the remaining arguments belong to steps.py.
BOOTSTRAP = """\
set -e
d=/tmp/yolo-label-train-publish
mkdir -p "$d"
python3 -c 'import base64, io, sys, tarfile; tarfile.open(fileobj=io.BytesIO(base64.b64decode(sys.argv[1])), mode="r:gz").extractall(sys.argv[2])' "$0" "$d"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
python3 -m pip install --quiet --no-warn-script-location PACKAGES || python3 -m pip install --quiet --no-warn-script-location --user PACKAGES
exec python3 -u "$d/steps.py" "$@"
"""

SECRET_KEYS = {
    "label": ["LABEL_SOURCE_TOKEN", "LABEL_SOURCE_USERNAME"],
    "hf_dataset": ["HF_DATASET_TOKEN"],
    "hf_model": ["HF_MODEL_TOKEN"],
    "ssh": [
        "GPU_SSH_PRIVATE_KEY",
        "GPU_SSH_KEY_PASSPHRASE",
        "GPU_SSH_PASSWORD",
        "GPU_SSH_KNOWN_HOSTS",
        "GPU_JUMP_PRIVATE_KEY",
        "GPU_JUMP_KEY_PASSPHRASE",
        "GPU_JUMP_PASSWORD",
    ],
}
ALL_SECRET_KEYS = [key for keys in SECRET_KEYS.values() for key in keys]


def embedded_code() -> str:
    """base64 tar.gz of EMBEDDED_FILES, byte-for-byte reproducible for unchanged sources."""
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name in EMBEDDED_FILES:
                data = (ROOT / name).read_bytes()
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(data), 0o644
                tar.addfile(info, io.BytesIO(data))
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    if len(encoded) > MAX_EMBEDDED_BYTES_PER_STEP:
        raise ValueError(
            f"embedded step code is {len(encoded)} bytes (limit {MAX_EMBEDDED_BYTES_PER_STEP}); "
            "see the note on MAX_EMBEDDED_BYTES_PER_STEP"
        )
    return encoded


def step_command(pip_packages: list) -> list:
    packages = " ".join(f"'{p}'" for p in pip_packages)
    return ["sh", "-ec", BOOTSTRAP.replace("PACKAGES", packages), embedded_code()]


def build_pipeline(cfg: dict):
    """Build the pipeline function; values from config.yaml become the default run parameters."""
    kf = cfg["kubeflow"]
    gpu = cfg["gpu_server"]
    image = kf["base_image"]
    command = step_command(kf["pip_packages"])
    python_bin = str(gpu["python_bin"])
    ultralytics_version = str(gpu["ultralytics_version"])
    timeout_hours = str(gpu["timeout_hours"])
    poll_seconds = str(gpu["poll_seconds"])
    dataset_private = str(bool(cfg["hf_dataset"]["private"])).lower()
    model_private = str(bool(cfg["hf_model"]["private"])).lower()
    path_in_repo = str(cfg["hf_model"]["path_in_repo"])

    @dsl.container_component
    def preflight(
        label_source_url: str,
        hf_dataset_repo_url: str,
        hf_model_repo_url: str,
        gpu_server_url: str,
        gpu_jump_url: str,
        project: str,
        version: int,
        train_params: dict,
        augment_params: dict,
        resolved_version: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=command,
            args=[
                "preflight",
                "--label-source", label_source_url,
                "--hf-dataset-repo", hf_dataset_repo_url,
                "--hf-model-repo", hf_model_repo_url,
                "--gpu-server", gpu_server_url,
                "--gpu-jump", gpu_jump_url,
                "--project", project,
                "--version", version,
                "--train-params", train_params,
                "--augment-params", augment_params,
                "--python-bin", python_bin,
                "--out-version", resolved_version,
            ],
        )

    @dsl.container_component
    def ingest(
        label_source_url: str,
        label_source_auth: str,
        hf_dataset_repo_url: str,
        version: str,
        dataset_revision: dsl.OutputPath(str),
        dataset_summary: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=command,
            args=[
                "ingest",
                "--source-url", label_source_url,
                "--auth", label_source_auth,
                "--hf-dataset-repo", hf_dataset_repo_url,
                "--private", dataset_private,
                "--version", version,
                "--out-revision", dataset_revision,
                "--out-summary", dataset_summary,
            ],
        )

    @dsl.container_component
    def sync(
        hf_dataset_repo_url: str,
        dataset_revision: str,
        gpu_server_url: str,
        gpu_jump_url: str,
        project: str,
        version: str,
        remote_dataset_dir: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=command,
            args=[
                "sync",
                "--hf-dataset-repo", hf_dataset_repo_url,
                "--revision", dataset_revision,
                "--gpu-server", gpu_server_url,
                "--gpu-jump", gpu_jump_url,
                "--project", project,
                "--version", version,
                "--out-dataset-dir", remote_dataset_dir,
            ],
        )

    @dsl.container_component
    def train(
        gpu_server_url: str,
        gpu_jump_url: str,
        project: str,
        version: str,
        run_id: str,
        base_model: str,
        train_params: dict,
        augment_params: dict,
        metrics: dsl.OutputPath(str),
        remote_run_dir: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=command,
            args=[
                "train",
                "--gpu-server", gpu_server_url,
                "--gpu-jump", gpu_jump_url,
                "--project", project,
                "--version", version,
                "--run-id", run_id,
                "--base-model", base_model,
                "--train-params", train_params,
                "--augment-params", augment_params,
                "--python-bin", python_bin,
                "--ultralytics-version", ultralytics_version,
                "--timeout-hours", timeout_hours,
                "--poll-seconds", poll_seconds,
                "--out-metrics", metrics,
                "--out-run-dir", remote_run_dir,
            ],
        )

    @dsl.container_component
    def publish(
        gpu_server_url: str,
        gpu_jump_url: str,
        project: str,
        version: str,
        run_id: str,
        hf_model_repo_url: str,
        hf_dataset_repo_url: str,
        dataset_revision: str,
        model_revision: dsl.OutputPath(str),
        model_url: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=command,
            args=[
                "publish",
                "--gpu-server", gpu_server_url,
                "--gpu-jump", gpu_jump_url,
                "--project", project,
                "--version", version,
                "--run-id", run_id,
                "--hf-model-repo", hf_model_repo_url,
                "--private", model_private,
                "--path-in-repo", path_in_repo,
                "--hf-dataset-repo", hf_dataset_repo_url,
                "--dataset-revision", dataset_revision,
                "--out-revision", model_revision,
                "--out-url", model_url,
            ],
        )

    def configure(task, display_name: str, secret_groups: list):
        task.set_display_name(display_name)
        # Every step has side effects (uploads, remote training): never reuse a cached result.
        task.set_caching_options(False)
        task.set_cpu_request(str(kf["cpu"])).set_cpu_limit(str(kf["cpu"]))
        task.set_memory_request(str(kf["memory"])).set_memory_limit(str(kf["memory"]))
        keys = [key for group in secret_groups for key in SECRET_KEYS[group]]
        kubernetes.use_secret_as_env(
            task,
            secret_name=kf["credentials_secret"],
            secret_key_to_env={key: key for key in keys},
        )
        return task

    @dsl.pipeline(
        name=PIPELINE_NAME,
        description="Label URL -> Hugging Face dataset -> train YOLO on a GPU server -> Hugging Face model (new version)",
    )
    def yolo_label_train_publish(
        label_source_url: str = cfg["label_source"]["url"],
        label_source_auth: str = cfg["label_source"]["auth"],
        hf_dataset_repo_url: str = cfg["hf_dataset"]["url"],
        gpu_server_url: str = gpu["url"],
        gpu_jump_url: str = gpu["jump_url"],
        base_model: str = cfg["training"]["base_model"],
        train_params: dict = cfg["training"]["train"],
        augment_params: dict = cfg["training"]["augment"],
        hf_model_repo_url: str = cfg["hf_model"]["url"],
        project: str = cfg["pipeline"]["project"],
        version: int = cfg["pipeline"]["version"],
    ):
        run_id = dsl.PIPELINE_JOB_ID_PLACEHOLDER

        pre = configure(
            preflight(
                label_source_url=label_source_url,
                hf_dataset_repo_url=hf_dataset_repo_url,
                hf_model_repo_url=hf_model_repo_url,
                gpu_server_url=gpu_server_url,
                gpu_jump_url=gpu_jump_url,
                project=project,
                version=version,
                train_params=train_params,
                augment_params=augment_params,
            ),
            "0. preflight: check access, pick version",
            ["hf_dataset", "hf_model", "ssh"],
        )
        resolved_version = pre.outputs["resolved_version"]

        ing = configure(
            ingest(
                label_source_url=label_source_url,
                label_source_auth=label_source_auth,
                hf_dataset_repo_url=hf_dataset_repo_url,
                version=resolved_version,
            ),
            "1. ingest: label URL -> HF dataset",
            ["label", "hf_dataset"],
        )
        dataset_revision = ing.outputs["dataset_revision"]

        syn = configure(
            sync(
                hf_dataset_repo_url=hf_dataset_repo_url,
                dataset_revision=dataset_revision,
                gpu_server_url=gpu_server_url,
                gpu_jump_url=gpu_jump_url,
                project=project,
                version=resolved_version,
            ),
            "2. sync: HF dataset -> GPU server",
            ["hf_dataset", "ssh"],
        )

        trn = configure(
            train(
                gpu_server_url=gpu_server_url,
                gpu_jump_url=gpu_jump_url,
                project=project,
                version=resolved_version,
                run_id=run_id,
                base_model=base_model,
                train_params=train_params,
                augment_params=augment_params,
            ),
            "3. train: on the GPU server",
            ["ssh"],
        ).after(syn)

        pub = configure(
            publish(
                gpu_server_url=gpu_server_url,
                gpu_jump_url=gpu_jump_url,
                project=project,
                version=resolved_version,
                run_id=run_id,
                hf_model_repo_url=hf_model_repo_url,
                hf_dataset_repo_url=hf_dataset_repo_url,
                dataset_revision=dataset_revision,
            ),
            "4. publish: best.pt -> HF model (new version)",
            ["hf_model", "ssh"],
        )
        pub.after(trn)

    return yolo_label_train_publish


def compile_pipeline(cfg: dict, package_path: Path) -> None:
    package_path.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(build_pipeline(cfg), str(package_path))
