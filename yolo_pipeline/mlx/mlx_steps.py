#!/usr/bin/env python3
"""MLXP steps: label source -> HF dataset, sync/train on MLXP over kubeconfig, HF model publish.

Run as a module from the repository root (or from the unpacked step bundle in a pipeline pod):

    python -m yolo_pipeline.mlx.mlx_steps <step> ...

Every step receives the same run flags, so the run manifest (and its digest) is identical in all
of them. ingest delegates the dataset work to steps.py.

The MLXP side is either a notebook that is already running (mlxp.notebook) or a pod that the step
creates for itself and deletes afterwards (mlxp.worker); see class Remote.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from huggingface_hub import HfApi

from yolo_pipeline.compute_adapter import ComputeError
from yolo_pipeline.compute_factory import get_compute_backend
from yolo_pipeline.label_source_adapter import LabelSourceError
from yolo_pipeline.label_source_factory import (
    get_label_adapter,
    pin_label_source,
    resolve_label_ingest,
    assert_label_pinned_for_manifest,
    supported_label_schemes,
)
from yolo_pipeline.mlx import mlx_notebook, worker_pod
from yolo_pipeline.paths import REMOTE_DIR, REPO_ROOT, STEPS_PY
from yolo_pipeline.pipeline_manifest import build_run_manifest, manifests_match, public_url

PIPELINE_NAME = "yolo-train-publish-mlx"
RUN_STATE_NAME = "run_state.json"
TRAINING_INPUTS_NAME = "training_inputs.json"
RUN_MANIFEST_PATH = "ylp/run_manifest.json"  # inside the HF dataset repo, written by steps.py ingest
MAX_OUTAGE_SECONDS = 30 * 60
FETCH_DATASET_PY = Path(__file__).with_name("fetch_dataset.py")
HF_HUB_REQUIREMENT = "huggingface_hub>=0.26.0,<1"

q = shlex.quote


def log(msg: str = "") -> None:
    print(msg, flush=True)


def fail(msg: str) -> None:
    sys.exit(f"error: {msg}")


def env(name: str, required: bool = True) -> str:
    v = os.environ.get(name, "").strip()
    if required and not v:
        fail(f"missing env {name}")
    return v


def write_output(path: str, value: str) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value, encoding="utf-8")


def as_bool(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def int_arg(text: str) -> int:
    return int(float(text))


def compute_backend_id(args) -> str:
    return ((getattr(args, "compute_backend", None) or "mlxp").strip().lower() or "mlxp")


def worker_settings(args) -> dict | None:
    """mlxp.worker (validated), or None when the pipeline uses a running notebook."""
    raw = (args.mlxp_worker or "").strip()
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        fail(f"invalid mlxp-worker JSON: {exc}")
    return worker_pod.normalize(value, args.mlxp_work_dir)


def mlx_cfg(args) -> tuple[str, str, str, str, str]:
    ns = (args.mlxp_namespace or "").strip()
    nb = (args.mlxp_notebook or "").strip()
    work = (args.mlxp_work_dir or "").rstrip("/")
    container = (args.mlxp_container or "").strip()
    py = (args.mlxp_python_bin or "").strip() or "python3"
    if not ns or not work:
        fail("mlxp_namespace and mlxp_work_dir are required")
    if not nb and not (args.mlxp_worker or "").strip():
        fail("set mlxp.worker (a pod per run) or mlxp.notebook (a notebook that is already running)")
    return ns, nb, work, container, py


def layout(work: str, project: str, version: int) -> dict[str, str]:
    base = f"{work}/{project}"
    run = f"{base}/runs/v{version}"
    return {
        "base": base,
        "datasets": f"{base}/datasets",
        "dataset": f"{base}/datasets/v{version}",
        "run": run,
        "state": f"{run}/pipeline",
    }


class Remote:
    """The MLXP pod that sees the training volume, reached with kubectl exec/cp and the kubeconfig
    from the Secret.

    With mlxp.worker the pod is created here and deleted when the step is done: role "data" is a
    small CPU pod, role "train" the GPU pod of this version. Without it, the pod of the running
    notebook mlxp.notebook is used and left alone.
    """

    def __init__(self, args, role: str = "data") -> None:
        self.kubeconfig = mlx_notebook.write_kubeconfig(env("MLX_KUBECONFIG"))
        self.namespace, notebook, self.work, container, self.python = mlx_cfg(args)
        self.worker = worker_settings(args)
        self.created = False  # True when this step started the pod, so nothing can be running in it yet
        self.keep = False  # True leaves a worker pod (and the training in it) running after the step
        self.heartbeat = ""
        if self.worker is None:
            self.container = container
            self.pod = mlx_notebook.resolve_pod_name(mlx_notebook.core_api(self.kubeconfig), self.namespace, notebook)
            self.where = f"notebook pod {self.pod}"
            return
        self.container = worker_pod.CONTAINER
        if role == "train":
            name = worker_pod.pod_name(args.project, f"v{int(args.version)}-train")
            deadline = int(args.mlxp_timeout_hours * 3600) + 1800
            self.heartbeat = f"date +%s > {worker_pod.HEARTBEAT_FILE} 2>/dev/null; "
            log(f"[mlxp] {role} pod {name}: {self.worker['gpu']} GPU, volume {self.worker['volume_claim']}")
        else:
            name = worker_pod.pod_name(args.project, f"data-{os.urandom(3).hex()}")
            deadline = worker_pod.DATA_DEADLINE_SECONDS
            log(f"[mlxp] {role} pod {name}: volume {self.worker['volume_claim']}")
        spec = worker_pod.manifest(name, self.worker, role, deadline)
        self.pod, self.created = worker_pod.ensure(
            self.kubeconfig, self.namespace, spec, self.worker["start_timeout_minutes"] * 60, log
        )
        self.where = f"worker pod {self.pod}"

    def __enter__(self) -> "Remote":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        if self.worker is None or self.keep:
            return
        if worker_pod.delete(self.kubeconfig, self.namespace, self.pod):
            log(f"[mlxp] deleted pod {self.pod}")
        else:
            log(f"[mlxp] WARNING: could not delete pod {self.pod}; MLXP ends it at its deadline at the latest")

    def run(
        self, command: str, check: bool = True, timeout_sec: int = 7200, stdin_text: str | None = None
    ) -> subprocess.CompletedProcess:
        return mlx_notebook.exec_cmd(
            self.kubeconfig, self.namespace, self.pod, self.container, command,
            timeout_sec=timeout_sec, check=check, stdin_text=stdin_text,
        )

    def exists(self, path: str, non_empty: bool = False) -> bool:
        flag = "-s" if non_empty else "-e"
        return self.run(f"test {flag} {q(path)}", check=False, timeout_sec=120).returncode == 0

    def read_text(self, path: str) -> str | None:
        r = self.run(f"test -f {q(path)} && cat {q(path)}", check=False, timeout_sec=300)
        return r.stdout if r.returncode == 0 else None

    def read_json(self, path: str) -> dict | None:
        try:
            data = json.loads(self.read_text(path) or "")
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    def put(self, local: Path, remote: str) -> None:
        mlx_notebook.cp_to_pod(self.kubeconfig, self.namespace, self.pod, self.container, local, remote)

    def get(self, remote: str, local: Path) -> None:
        mlx_notebook.cp_from_pod(self.kubeconfig, self.namespace, self.pod, self.container, remote, local)

    def write_json(self, path: str, payload: dict) -> None:
        self.run(f"mkdir -p {q(str(Path(path).parent))}")
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(payload, tf, ensure_ascii=False, indent=2)
            tmp = Path(tf.name)
        try:
            self.put(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Run manifest
# --------------------------------------------------------------------------- #


def training_payload(train_params_json: str) -> dict:
    try:
        value = json.loads(train_params_json or "{}")
    except json.JSONDecodeError as exc:
        fail(f"invalid train-params JSON: {exc}")
    if not isinstance(value, dict):
        fail("train-params must be a JSON object")
    return value


def make_manifest(args, version: int | None = None) -> dict:
    label_source = (args.label_source or "").strip()
    try:
        assert_label_pinned_for_manifest(label_source)
    except LabelSourceError as exc:
        fail(str(exc))
    backend = compute_backend_id(args)
    mlxp_payload = None
    if backend == "mlxp":
        mlxp_payload = {
            "namespace": args.mlxp_namespace,
            "notebook": args.mlxp_notebook,
            "work_dir": args.mlxp_work_dir,
            "container": args.mlxp_container,
            "python_bin": args.mlxp_python_bin,
            "ultralytics_version": args.mlxp_ultralytics_version,
            "worker": worker_settings(args),
        }
    return build_run_manifest(
        pipeline_name=PIPELINE_NAME,
        project=args.project,
        version=int(args.version if version is None else version),
        label_source_url=label_source,
        label_source_auth=args.label_source_auth,
        hf_dataset_repo=args.hf_dataset_repo,
        hf_model_repo=args.hf_model_repo,
        hf_model_path_in_repo=args.path_in_repo,
        hf_model_private=bool(args.hf_model_private),
        mlxp=mlxp_payload,
        training=training_payload(args.train_params),
        compute={"backend": backend},
    )


def run_state_matches(stored: dict | None, manifest: dict, dataset_revision: str) -> bool:
    if not stored or not isinstance(stored.get("manifest"), dict):
        return False
    return manifests_match(stored["manifest"], manifest) and stored.get("dataset_revision") == dataset_revision


def dataset_revision_of(args) -> str:
    revision = (args.dataset_revision or "").strip()
    if not revision:
        fail("dataset_revision is required")
    return revision


# --------------------------------------------------------------------------- #
# Hugging Face helpers
# --------------------------------------------------------------------------- #


def parse_hf_repo(url: str) -> str:
    """'<owner>/<name>' from a Hugging Face URL (model or dataset) or from a bare repo id."""
    raw = (url or "").strip().rstrip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/", "hf://"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    parts = [p for p in raw.split("/") if p]
    if parts and parts[0] in ("datasets", "models"):
        parts = parts[1:]
    if len(parts) < 2:
        fail(f"expected a Hugging Face repo '<owner>/<name>', got {url!r}")
    return f"{parts[0]}/{parts[1]}"


def hf_version_tags(api: HfApi, repo_id: str, repo_type: str) -> dict[int, str]:
    """Map version number -> commit sha for every tag named v<N>. Empty if the repo does not exist."""
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        refs = api.list_repo_refs(repo_id, repo_type=repo_type)
    except RepositoryNotFoundError:
        return {}
    tags: dict[int, str] = {}
    for tag in refs.tags or []:
        m = re.fullmatch(r"v(\d+)", tag.name)
        if m:
            tags[int(m.group(1))] = tag.target_commit
    return tags


def hf_tag_commit(api: HfApi, repo_id: str, repo_type: str, version: int) -> str:
    """Commit sha that the tag v<N> points at.

    For a tag created with a message, hf_version_tags holds the id of the tag object, which is
    not the commit the files were uploaded as. Resolving the tag by name always gives the commit.
    """
    return api.repo_info(repo_id, repo_type=repo_type, revision=f"v{version}").sha


def hf_read_json(repo_id: str, repo_type: str, revision: str, filename: str, token: str) -> dict | None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        path = hf_hub_download(
            repo_id=repo_id, repo_type=repo_type, revision=revision, filename=filename, token=token
        )
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (EntryNotFoundError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def check_hf_token(section: str, token: str, repo_id: str, repo_type: str) -> HfApi:
    api = HfApi(token=token)
    try:
        who = api.whoami()
    except Exception as exc:
        reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:200]
        fail(
            f"{section}.token was rejected by Hugging Face ({reason}). "
            "Fix local/credentials.yaml and re-run `python cli_mlx.py secret`."
        )
    role = ((who.get("auth") or {}).get("accessToken") or {}).get("role")
    log(f"  {section}: token of '{who.get('name')}' (role: {role or 'unknown'})")
    if role == "read":
        fail(f"{section}.token is read-only; a Hugging Face token with write access is required")
    state = "exists" if api.repo_exists(repo_id, repo_type=repo_type) else "does not exist yet (it will be created)"
    log(f"  {section}: {repo_type} repo {repo_id} {state}")
    return api


def resolve_version(args, dataset_api: HfApi, model_api: HfApi, dataset_repo: str, model_repo: str) -> int:
    """pipeline.version > 0 is used as is. 0 means: reuse the existing version whose inputs are
    identical to this run (so finished steps are skipped), otherwise take the next free number."""
    dataset_tags = hf_version_tags(dataset_api, dataset_repo, "dataset")
    model_tags = hf_version_tags(model_api, model_repo, "model")
    log(f"  dataset versions: {', '.join(f'v{n}' for n in sorted(dataset_tags)) or '(none)'}")
    log(f"  model versions:   {', '.join(f'v{n}' for n in sorted(model_tags)) or '(none)'}")
    wanted = int(args.version or 0)
    if wanted > 0:
        log(f"  this run: v{wanted} (pipeline.version)")
        return wanted
    latest = max([*dataset_tags, *model_tags], default=0)
    for number in sorted(dataset_tags, reverse=True):
        stored = hf_read_json(dataset_repo, "dataset", f"v{number}", RUN_MANIFEST_PATH, env("HF_DATASET_TOKEN"))
        if manifests_match(stored, make_manifest(args, version=number)):
            log(f"  this run: v{number} (same inputs as the existing v{number}; finished steps are skipped)")
            return number
    if latest:
        log(f"  this run: v{latest + 1} (no existing version has the same inputs)")
    else:
        log("  this run: v1 (first version)")
    return latest + 1


# --------------------------------------------------------------------------- #
# Step: preflight
# --------------------------------------------------------------------------- #


def mlx_preflight_compute(args) -> None:
    with Remote(args) as remote:
        r = remote.run(
            f"mkdir -p {q(remote.work)} && test -w {q(remote.work)} && command -v {q(remote.python)} "
            f"&& {q(remote.python)} -m pip --version && command -v bash && command -v tar",
            check=False,
            timeout_sec=120,
        )
        if r.returncode != 0:
            detail = (r.stderr or r.stdout or "").strip()[-300:]
            fail(f"{remote.where}: {remote.work} is not writable, or {remote.python}/pip/bash/tar is missing ({detail})")
        log(f"  {remote.where} in {remote.namespace}, work dir {remote.work}")
        if remote.worker is not None:
            log(f"  {remote.worker['gpu']} GPU(s) are requested only while the training step runs")
        else:
            gpu = remote.run(
                "nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader",
                check=False,
                timeout_sec=120,
            )
            if gpu.returncode == 0:
                for line in gpu.stdout.strip().splitlines():
                    log(f"  gpu: {line.strip()}")
            else:
                log("  WARNING: nvidia-smi failed on the notebook; training needs a GPU unless device is cpu")


def cmd_preflight(args) -> None:
    backend = get_compute_backend(compute_backend_id(args))
    log(f"[1/4] Compute ({backend.backend_id()})")
    try:
        backend.preflight_compute(args)
    except ComputeError as exc:
        fail(str(exc))

    log("[2/4] Hugging Face tokens")
    dataset_repo, model_repo = parse_hf_repo(args.hf_dataset_repo), parse_hf_repo(args.hf_model_repo)
    dataset_api = check_hf_token("hf_dataset", env("HF_DATASET_TOKEN"), dataset_repo, "dataset")
    model_api = check_hf_token("hf_model", env("HF_MODEL_TOKEN"), model_repo, "model")

    log("[3/4] Label source")
    if not (args.label_source or "").strip():
        fail("label_source.url is empty")
    try:
        args.label_source = pin_label_source(
            args.label_source.strip(),
            lambda: env("LABEL_SOURCE_TOKEN", required=False),
        )
    except LabelSourceError as exc:
        fail(str(exc))
    ls = args.label_source.strip()
    scheme = urlsplit(ls).scheme.lower()
    if scheme in supported_label_schemes():
        log(f"  {public_url(ls)} ({get_label_adapter(ls).backend_id()})")
    else:
        log(f"  {public_url(ls)}")

    log("[4/4] Version")
    version = resolve_version(args, dataset_api, model_api, dataset_repo, model_repo)
    write_output(args.version_out_path, str(version))
    write_output(args.label_source_out_path, args.label_source)
    log(f"preflight OK -> v{version}")


# --------------------------------------------------------------------------- #
# Step: ingest (label source -> Hugging Face dataset repo), delegated to steps.py
# --------------------------------------------------------------------------- #


def delegate_steps(step: str, argv: list[str]) -> None:
    if not STEPS_PY.is_file():
        fail(f"{STEPS_PY} not found")
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT), child_env.get("PYTHONPATH", "")) if p)
    rc = subprocess.run([sys.executable, "-u", str(STEPS_PY), step, *argv], env=child_env).returncode
    if rc != 0:
        # steps.py already printed the reason. The argv may hold a signed download link, so it is not echoed.
        sys.exit(rc)


def cmd_ingest(args) -> None:
    version = int(args.version)
    manifest = make_manifest(args)
    label_source = args.label_source.strip()
    dataset_repo = parse_hf_repo(args.hf_dataset_repo)
    tags = hf_version_tags(HfApi(token=env("HF_DATASET_TOKEN")), dataset_repo, "dataset")
    try:
        scheme = urlsplit(label_source).scheme.lower()
        if version not in tags and scheme in supported_label_schemes():
            log(f"[ingest] requesting export from {get_label_adapter(label_source).backend_id()} for {public_url(label_source)}")
        source_url, source_auth = resolve_label_ingest(
            label_source,
            args.label_source_auth or "none",
            lambda: env("LABEL_SOURCE_TOKEN", required=False),
            skip_download=version in tags,
        )
    except LabelSourceError as exc:
        fail(str(exc))

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(manifest, tf, ensure_ascii=False, indent=2)
        manifest_path = Path(tf.name)
    try:
        delegate_steps(
            "ingest",
            [
                "--source-url", source_url,
                "--auth", source_auth,
                "--hf-dataset-repo", args.hf_dataset_repo,
                "--private", "true" if args.hf_dataset_private else "false",
                "--version", str(version),
                "--out-revision", args.dataset_revision_out,
                "--out-summary", args.dataset_summary_out,
                "--run-manifest-json", str(manifest_path),
                "--run-manifest-digest", manifest["digest"],
            ],
        )
    finally:
        manifest_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Step: mlx_sync (Hugging Face dataset repo @ revision -> MLXP volume)
# --------------------------------------------------------------------------- #


def fetch_dataset(remote: Remote, args, paths: dict, revision: str) -> None:
    """Have MLXP download the dataset revision from Hugging Face itself and swap it into place."""
    repo = parse_hf_repo(args.hf_dataset_repo)
    tools = f"{remote.work}/.pipeline-tools"
    site = f"{tools}/site"
    dataset = paths["dataset"]
    # Named after the revision: an interrupted download of the same revision is continued,
    # leftovers of any other revision are removed.
    incoming = f"{dataset}.incoming-{revision[:12]}"
    py = q(remote.python)
    remote.run(f"mkdir -p {q(tools)} {q(paths['datasets'])}")
    remote.put(FETCH_DATASET_PY, f"{tools}/fetch_dataset.py")
    log(f"[mlx_sync] {remote.where} downloads {repo} @ {revision[:8]} from Hugging Face (large datasets take a while)")
    r = remote.run(
        f"export PYTHONPATH={q(site)} HF_HOME=/tmp/huggingface HF_HUB_DISABLE_PROGRESS_BARS=1; "
        f"{py} -c 'import huggingface_hub' 2>/dev/null || {py} -m pip install --quiet "
        f"--disable-pip-version-check --target {q(site)} {q(HF_HUB_REQUIREMENT)} < /dev/null || exit 90; "
        f'for old in {q(dataset)}.incoming*; do [ "$old" = {q(incoming)} ] || rm -rf "$old"; done; '
        f"{py} -u {q(tools + '/fetch_dataset.py')} --repo {q(repo)} --revision {q(revision)} --dest {q(incoming)} || exit 91; "
        f"rm -rf {q(incoming)}/.cache {q(dataset)} && mv {q(incoming)} {q(dataset)} && test -f {q(dataset)}/data.yaml",
        check=False,
        timeout_sec=6 * 3600,
        # The token goes over stdin: it must not show up in the pod's process list or in logs.
        stdin_text=env("HF_DATASET_TOKEN") + "\n",
    )
    if r.returncode != 0:
        reason = {90: "could not install huggingface_hub on MLXP", 91: "download from Hugging Face failed"}.get(
            r.returncode, "could not store the dataset"
        )
        fail(f"{reason} ({remote.where}): {(r.stderr or r.stdout or '').strip()[-600:]}")
    log(f"[mlx_sync] {(r.stdout.strip().splitlines() or ['done'])[-1]}")


def mlx_sync_dataset(args) -> None:
    revision = dataset_revision_of(args)
    manifest = make_manifest(args)
    with Remote(args) as remote:
        paths = layout(remote.work, args.project, args.version)
        dataset, state = paths["dataset"], paths["state"]
        stored = remote.read_json(f"{state}/{RUN_STATE_NAME}")
        if run_state_matches(stored, manifest, revision) and remote.exists(f"{dataset}/data.yaml"):
            remote.run(f"rm -rf {q(dataset)}.incoming*", check=False)  # an abandoned download, if any
            log(f"[mlx_sync] skip: {dataset} already holds revision {revision[:8]} for the same inputs")
        else:
            fetch_dataset(remote, args, paths, revision)
            remote.write_json(
                f"{state}/{RUN_STATE_NAME}",
                {"manifest": manifest, "dataset_revision": revision, "train_completed": False},
            )
            log(f"mlx_sync OK -> {dataset}")
    write_output(args.remote_dataset_dir_path, dataset)


# --------------------------------------------------------------------------- #
# Step: mlx_train (run training on MLXP and follow it until it ends)
# --------------------------------------------------------------------------- #


def probe_training(remote: Remote, state: str) -> tuple[str, str]:
    """Return (status, last console line). status: none | running | dead | 'done <exit code>' | unreachable."""
    command = (
        f"{remote.heartbeat}cd {q(state)} 2>/dev/null || {{ echo none; exit 0; }}; "
        'if [ -s exit_code ]; then echo "done $(cat exit_code)"; '
        # The pid must still be run.sh: after a pod restart the number can belong to something else.
        'elif [ -f pid ] && p=$(cat pid) && kill -0 "$p" 2>/dev/null '
        '&& { [ ! -r "/proc/$p/cmdline" ] || grep -q run.sh "/proc/$p/cmdline"; }; then echo running; '
        "elif [ -f pid ]; then echo dead; else echo none; fi; "
        "tail -c 400 console.log 2>/dev/null | tr '\\r' '\\n' | tail -n 1"
    )
    try:
        r = remote.run(command, check=False, timeout_sec=120)
    except subprocess.TimeoutExpired:
        return "unreachable", "kubectl exec timed out"
    if r.returncode != 0:
        return "unreachable", (r.stderr or "").strip()[-200:]
    lines = r.stdout.splitlines()
    return (lines[0].strip() if lines else "none"), (lines[1].strip() if len(lines) > 1 else "")


def find_best(remote: Remote, paths: dict) -> str | None:
    """Path of best.pt on MLXP: the one train.py reported, else the usual ultralytics places."""
    summary = remote.read_json(f"{paths['state']}/metrics.json") or {}
    for candidate in (summary.get("best"), f"{paths['run']}/weights/best.pt", f"{paths['run']}/train/weights/best.pt"):
        if candidate and remote.exists(str(candidate), non_empty=True):
            return str(candidate)
    return None


def training_finished(remote: Remote, paths: dict, inputs: dict) -> bool:
    """True if the run folder holds a successful training of exactly these inputs."""
    state = paths["state"]
    if remote.read_json(f"{state}/{TRAINING_INPUTS_NAME}") != inputs:
        return False
    if (remote.read_text(f"{state}/exit_code") or "").strip() != "0":
        return False
    return find_best(remote, paths) is not None


def start_training(remote: Remote, args, paths: dict, inputs: dict) -> None:
    state, work = paths["state"], remote.work
    remote.run(
        f"mkdir -p {q(state)} && cd {q(state)} && "
        f"rm -f exit_code exit_code.tmp pid console.log metrics.json {TRAINING_INPUTS_NAME}"
    )
    for name in ("train.py", "setup_env.sh"):
        remote.put(REMOTE_DIR / name, f"{state}/{name}")
    # A worker pod stays up while this file exists (see worker_pod.TRAIN_WAIT_COMMAND).
    active = worker_pod.ACTIVE_FILE if remote.worker is not None else ""
    run_sh = "\n".join(
        [
            "#!/usr/bin/env bash",
            f"# generated by {PIPELINE_NAME} for {args.project}/v{args.version}",
            "set -uo pipefail",
            f"STATE={q(state)}",
            'cd "$STATE" || exit 92',
            'echo "$$" > "$STATE/pid"',
            f"touch {q(active)}" if active else ":",
            # Absolute paths: the working directory changes before training starts.
            'finish() { echo "$1" > "$STATE/exit_code.tmp" && mv "$STATE/exit_code.tmp" "$STATE/exit_code"; '
            + (f"rm -f {q(active)}; " if active else "")
            + 'exit "$1"; }',
            "trap 'finish 143' TERM INT",
            f"export PYTHON_BIN={q(remote.python)} ULTRALYTICS_VERSION={q(args.mlxp_ultralytics_version)} "
            f"VENV_DIR={q(work + '/.venv')}",
            "source ./setup_env.sh || finish 90",
            f"mkdir -p {q(work + '/weights')} && cd {q(work + '/weights')} || finish 91",
            # setup_env.sh exports YLP_PYTHON (the interpreter of the training venv).
            f'"${{YLP_PYTHON:-{remote.python}}}" -u "$STATE/train.py" --project {q(args.project)} '
            f'--version {int(args.version)} --base_dir {q(work)} --params "$STATE/params.json" --log_path "$STATE"',
            'finish "$?"',
            "",
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        params_file, script_file = Path(tmp) / "params.json", Path(tmp) / "run.sh"
        params_file.write_text(json.dumps(training_payload(args.train_params), ensure_ascii=False, indent=2), encoding="utf-8")
        script_file.write_text(run_sh, encoding="utf-8")
        remote.put(params_file, f"{state}/params.json")
        remote.put(script_file, f"{state}/run.sh")
    remote.write_json(f"{state}/{TRAINING_INPUTS_NAME}", inputs)
    remote.run(
        f"cd {q(state)} && if command -v setsid >/dev/null 2>&1; then "
        "setsid nohup bash run.sh > console.log 2>&1 < /dev/null & else "
        "nohup bash run.sh > console.log 2>&1 < /dev/null & fi; "
        "for i in 1 2 3 4 5 6 7 8 9 10; do [ -f pid ] && exit 0; sleep 1; done; "
        "echo 'run.sh did not start' >&2; exit 1",
        timeout_sec=120,
    )


def stop_training(remote: Remote, state: str) -> None:
    remote.run(
        f'pid=$(cat {q(state)}/pid 2>/dev/null) && {{ kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null; }}',
        check=False,
        timeout_sec=120,
    )


def follow_training(remote: Remote, state: str, timeout_hours: float, poll_seconds: float) -> int:
    """Wait until the training on MLXP ends; returns its exit code."""
    deadline = time.time() + timeout_hours * 3600
    # Counted in failed checks, not in clock time: the machine running this step may have slept.
    max_failed_checks = max(3, int(MAX_OUTAGE_SECONDS / max(poll_seconds, 1)))
    gone_seen = failed_checks = 0
    while True:
        status, last_line = probe_training(remote, state)
        if status.startswith("done"):
            try:
                return int(status.split()[1])
            except (IndexError, ValueError):
                fail(f"unreadable {state}/exit_code ({status!r})")
        if status == "unreachable":
            failed_checks += 1
            if failed_checks > max_failed_checks:
                remote.keep = True  # leave the training alone; the next run picks it up
                fail(
                    f"lost {remote.where} for {failed_checks} checks in a row ({last_line}); the training may "
                    "still be running there, and running the pipeline again continues from it"
                )
            log(f"[mlx_train] cannot reach {remote.where} ({last_line}); retrying")
        else:
            failed_checks = 0
            gone_seen = gone_seen + 1 if status in ("dead", "none") else 0
            if gone_seen >= 2:
                fail(
                    "the training process on MLXP disappeared without an exit code "
                    f"(killed, out of memory or pod restart?); log: {state}/console.log"
                )
            log(f"[mlx_train] {status}: {last_line}")
        if time.time() > deadline:
            stop_training(remote, state)
            fail("training exceeded mlxp.timeout_hours and was stopped")
        time.sleep(poll_seconds)


def report_training(remote: Remote, args, paths: dict) -> None:
    summary = remote.read_json(f"{paths['state']}/metrics.json") or {}
    write_output(args.metrics_path, json.dumps(summary.get("metrics", {}), ensure_ascii=False))
    write_output(args.remote_run_dir_path, paths["run"])
    log(f"mlx_train OK -> {find_best(remote, paths)} metrics={summary.get('metrics', {})}")


def mlx_run_training(args) -> None:
    revision = dataset_revision_of(args)
    manifest = make_manifest(args)
    inputs = {"manifest_digest": manifest["digest"], "dataset_revision": revision}
    finished_state = {"manifest": manifest, "dataset_revision": revision, "train_completed": True}

    # First look at the volume without asking for a GPU: a finished version needs none.
    with Remote(args) as remote:
        paths = layout(remote.work, args.project, args.version)
        state = paths["state"]
        stored = remote.read_json(f"{state}/{RUN_STATE_NAME}")
        if not run_state_matches(stored, manifest, revision):
            fail(f"{state}/{RUN_STATE_NAME} does not belong to this run; the mlx_sync step must finish first")
        if not remote.exists(f"{paths['dataset']}/data.yaml"):
            fail(f"{paths['dataset']}/data.yaml is missing on MLXP; the mlx_sync step must finish first")
        if training_finished(remote, paths, inputs):
            if not stored.get("train_completed"):
                # The training ended while no step was watching it (the earlier run was interrupted).
                remote.write_json(f"{state}/{RUN_STATE_NAME}", finished_state)
            log(f"[mlx_train] skip: v{args.version} was already trained with the same data and parameters")
            report_training(remote, args, paths)
            return

    with Remote(args, role="train") as remote:
        status = "none" if remote.created else probe_training(remote, state)[0]
        if status == "running" and remote.read_json(f"{state}/{TRAINING_INPUTS_NAME}") == inputs:
            log(f"[mlx_train] re-attaching to the training already running in {state}")
        else:
            if status == "running":
                stop_training(remote, state)
            log(f"[mlx_train] starting training on {remote.where}: {paths['run']}")
            start_training(remote, args, paths, inputs)
        exit_code = follow_training(remote, state, args.mlxp_timeout_hours, args.mlxp_poll_seconds)
        if exit_code != 0:
            tail = remote.run(f"tail -n 40 {q(state)}/console.log", check=False, timeout_sec=120)
            log((tail.stdout or "").replace("\r", "\n"))
            reason = {90: "environment setup failed", 143: "training was stopped"}.get(exit_code, "training failed")
            fail(f"{reason} (exit code {exit_code}); full log on MLXP: {state}/console.log")
        if not find_best(remote, paths):
            fail(f"training ended without a best.pt under {paths['run']}")
        remote.write_json(f"{state}/{RUN_STATE_NAME}", finished_state)
        report_training(remote, args, paths)


def cmd_mlx_sync(args) -> None:
    try:
        get_compute_backend(compute_backend_id(args)).sync_dataset(args)
    except ComputeError as exc:
        fail(str(exc))


def cmd_mlx_train(args) -> None:
    try:
        get_compute_backend(compute_backend_id(args)).run_training(args)
    except ComputeError as exc:
        fail(str(exc))


# --------------------------------------------------------------------------- #
# Step: publish (compute best.pt -> Hugging Face model repo, tagged v<N>)
# --------------------------------------------------------------------------- #


def mlx_collect_publish_artifacts(
    args,
    *,
    manifest: dict,
    revision: str,
    version: int,
    weights_path: Path,
    training_dir: Path,
) -> dict:
    with Remote(args) as remote:
        paths = layout(remote.work, args.project, version)
        stored = remote.read_json(f"{paths['state']}/{RUN_STATE_NAME}")
        if not (run_state_matches(stored, manifest, revision) and stored.get("train_completed")):
            fail(f"{paths['run']} holds no finished training for these inputs")
        best = find_best(remote, paths)
        if not best:
            fail(f"no best.pt under {paths['run']}")
        summary = remote.read_json(f"{paths['state']}/metrics.json") or {}
        remote.get(best, weights_path)
        if not weights_path.is_file() or weights_path.stat().st_size == 0:
            fail(f"could not copy trained weights from compute environment")
        log(f"[publish] {weights_path.name}: {weights_path.stat().st_size / 1e6:.1f} MB from {best}")
        run_dir = str(Path(best).parent.parent)
        for name in ("args.yaml", "results.csv"):
            if remote.exists(f"{run_dir}/{name}"):
                remote.get(f"{run_dir}/{name}", training_dir / name)
    return summary


def cmd_publish(args) -> None:
    version = int(args.version)
    revision = dataset_revision_of(args)
    manifest = make_manifest(args)
    digest = manifest["digest"]
    path_in_repo = (args.path_in_repo or "best.pt").strip().strip("/")
    if not path_in_repo or ".." in Path(path_in_repo).parts:
        fail(f"hf_model.path_in_repo must be a relative path inside the repo, got {args.path_in_repo!r}")

    token = env("HF_MODEL_TOKEN")
    hf = HfApi(token=token)
    repo_id = parse_hf_repo(args.hf_model_repo)
    dataset_repo = parse_hf_repo(args.hf_dataset_repo)
    tag = f"v{version}"
    url = f"https://huggingface.co/{repo_id}/tree/{tag}"
    model_tags = hf_version_tags(hf, repo_id, "model")
    if version in model_tags:
        record = hf_read_json(repo_id, "model", tag, "training/run.json", token)
        if record and record.get("manifest_digest") == digest:
            published = hf_tag_commit(hf, repo_id, "model", version)
            log(f"[publish] skip: model {tag} is already published with identical inputs ({published[:8]})")
            write_output(args.model_revision_path, published)
            write_output(args.model_url_path, url)
            return
        fail(
            f"{repo_id} already has {tag} from different inputs; published versions are never overwritten "
            "(set pipeline.version to 0 or to a new number)"
        )

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "publish"
        weights = out / path_in_repo
        weights.parent.mkdir(parents=True, exist_ok=True)
        training_dir = out / "training"
        training_dir.mkdir(exist_ok=True)

        try:
            summary = get_compute_backend(compute_backend_id(args)).collect_publish_artifacts(
                args,
                manifest=manifest,
                revision=revision,
                version=version,
                weights_path=weights,
                training_dir=training_dir,
            )
        except ComputeError as exc:
            fail(str(exc))

        record = {
            "pipeline": PIPELINE_NAME,
            "manifest_digest": digest,
            "version": tag,
            "project": args.project,
            "weights": path_in_repo,
            "base_model": summary.get("base_model"),
            "train_params": summary.get("train_params"),
            "metrics": summary.get("metrics", {}),
            "dataset": {
                "repo": dataset_repo,
                "revision": revision,
                "url": f"https://huggingface.co/datasets/{dataset_repo}/tree/{revision}",
            },
        }
        (training_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        log(f"[publish] uploading to Hugging Face model repo {repo_id} as {tag}")
        hf.create_repo(repo_id, repo_type="model", exist_ok=True, private=bool(args.hf_model_private))
        message = f"{tag}: trained on {dataset_repo}@{revision[:8]}"
        commit = hf.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(out), commit_message=message)
        commit_id = getattr(commit, "oid", None) or hf.repo_info(repo_id, repo_type="model").sha
        hf.create_tag(repo_id, tag=tag, repo_type="model", revision=commit_id, tag_message=message)

    write_output(args.model_revision_path, commit_id)
    write_output(args.model_url_path, url)
    log(f"publish OK -> {url} (commit {commit_id[:8]})")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlx_steps", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def step(name: str, func, *extra: str) -> None:
        sp = sub.add_parser(name)
        sp.add_argument("--compute-backend", default="mlxp")
        sp.add_argument("--mlxp-namespace", required=True)
        sp.add_argument("--mlxp-notebook", default="")
        sp.add_argument("--mlxp-worker", default="", help="mlxp.worker as JSON; empty = use --mlxp-notebook")
        sp.add_argument("--mlxp-work-dir", required=True)
        sp.add_argument("--mlxp-container", default="")
        sp.add_argument("--mlxp-python-bin", default="python3")
        sp.add_argument("--mlxp-ultralytics-version", default="8.4.33")
        sp.add_argument("--mlxp-timeout-hours", type=float, default=48.0)
        sp.add_argument("--mlxp-poll-seconds", type=float, default=30.0)
        sp.add_argument("--label-source", required=True)
        sp.add_argument("--label-source-auth", default="none")
        sp.add_argument("--hf-dataset-repo", required=True)
        sp.add_argument("--hf-dataset-private", type=as_bool, default=True)
        sp.add_argument("--hf-model-repo", required=True)
        sp.add_argument("--hf-model-private", type=as_bool, default=True)
        sp.add_argument("--path-in-repo", default="best.pt")
        sp.add_argument("--train-params", default="{}")
        sp.add_argument("--project", required=True)
        sp.add_argument("--version", type=int_arg, required=True)
        for flag in extra:
            sp.add_argument(flag, default="")
        sp.set_defaults(func=func)

    step("preflight", cmd_preflight, "--version-out-path", "--label-source-out-path")
    step("ingest", cmd_ingest, "--dataset-revision-out", "--dataset-summary-out")
    step("mlx_sync", cmd_mlx_sync, "--dataset-revision", "--remote-dataset-dir-path")
    step("mlx_train", cmd_mlx_train, "--dataset-revision", "--metrics-path", "--remote-run-dir-path")
    step("publish", cmd_publish, "--dataset-revision", "--model-revision-path", "--model-url-path")
    return parser


def stop_on_sigterm(signum, frame) -> None:
    # Raised as SystemExit so that open Remote sessions delete their worker pods on the way out.
    sys.exit(128 + signum)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    signal.signal(signal.SIGTERM, stop_on_sigterm)
    log(f"=== {PIPELINE_NAME}: {args.cmd} ===")
    try:
        args.func(args)
    except subprocess.CalledProcessError as exc:
        # kubectl against MLXP; its arguments are paths and shell snippets, never credentials.
        shown = shlex.join(str(part) for part in exc.cmd[5:])[:300]
        detail = (exc.stderr or exc.stdout or "").strip()[-600:]
        fail(f"kubectl {shown} failed with exit code {exc.returncode}: {detail}")
    except subprocess.TimeoutExpired as exc:
        fail(f"kubectl timed out after {exc.timeout}s")
    except (mlx_notebook.MlxNotebookError, LabelSourceError, ComputeError) as exc:
        fail(str(exc))


if __name__ == "__main__":
    main()
