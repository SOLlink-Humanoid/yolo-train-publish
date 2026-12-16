#!/usr/bin/env python3
"""MLXP steps: label source -> HF dataset, notebook sync/train over kubeconfig, HF model publish.

Run as a module from the repository root (or from the unpacked step bundle in a pipeline pod):

    python -m yolo_pipeline.mlx.mlx_steps <step> ...

Every step receives the same run flags, so the run manifest (and its digest) is identical in all
of them. ingest delegates the dataset work to steps.py.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi

from yolo_pipeline import roboflow_source
from yolo_pipeline.mlx import mlx_notebook
from yolo_pipeline.paths import REMOTE_DIR, REPO_ROOT, STEPS_PY
from yolo_pipeline.pipeline_manifest import build_run_manifest, manifests_match, public_url

PIPELINE_NAME = "yolo-label-train-publish-mlx"
RUN_STATE_NAME = "run_state.json"
RUN_MANIFEST_PATH = "ylp/run_manifest.json"  # inside the HF dataset repo, written by steps.py ingest
MAX_NOTEBOOK_OUTAGE_SECONDS = 30 * 60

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


def mlx_cfg(args) -> tuple[str, str, str, str, str]:
    ns = (args.mlxp_namespace or "").strip()
    nb = (args.mlxp_notebook or "").strip()
    work = (args.mlxp_work_dir or "").rstrip("/")
    container = (args.mlxp_container or "").strip()
    py = (args.mlxp_python_bin or "").strip() or "python3"
    if not ns or not nb or not work:
        fail("mlxp_namespace, mlxp_notebook, mlxp_work_dir are required")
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


class Notebook:
    """The MLXP notebook pod, reached with kubectl exec/cp and the kubeconfig from the Secret."""

    def __init__(self, args) -> None:
        self.kubeconfig = mlx_notebook.write_kubeconfig(env("MLX_KUBECONFIG"))
        self.namespace, name, self.work, self.container, self.python = mlx_cfg(args)
        self.pod = mlx_notebook.resolve_pod_name(mlx_notebook.core_api(self.kubeconfig), self.namespace, name)

    def run(self, command: str, check: bool = True, timeout_sec: int = 7200) -> subprocess.CompletedProcess:
        return mlx_notebook.exec_cmd(
            self.kubeconfig, self.namespace, self.pod, self.container, command, timeout_sec=timeout_sec, check=check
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
    parsed = roboflow_source.parse(label_source)
    if parsed and not parsed[2].isdigit():
        fail("label source is not pinned to a version number (the preflight step resolves roboflow://.../latest)")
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
        mlxp={
            "namespace": args.mlxp_namespace,
            "notebook": args.mlxp_notebook,
            "work_dir": args.mlxp_work_dir,
            "container": args.mlxp_container,
            "python_bin": args.mlxp_python_bin,
            "ultralytics_version": args.mlxp_ultralytics_version,
        },
        training=training_payload(args.train_params),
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
        stored = hf_read_json(
            dataset_repo, "dataset", dataset_tags[number], RUN_MANIFEST_PATH, env("HF_DATASET_TOKEN")
        )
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


def cmd_preflight(args) -> None:
    log("[1/4] MLXP notebook")
    nb = Notebook(args)
    r = nb.run(
        f"mkdir -p {q(nb.work)} && test -w {q(nb.work)} && command -v {q(nb.python)} "
        "&& command -v bash && command -v tar",
        check=False,
        timeout_sec=120,
    )
    if r.returncode != 0:
        detail = (r.stderr or r.stdout or "").strip()[-300:]
        fail(f"notebook pod {nb.pod}: {nb.work} is not writable, or {nb.python}/bash/tar is missing ({detail})")
    log(f"  pod {nb.pod} in {nb.namespace}, work dir {nb.work}")
    gpu = nb.run(
        "nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader",
        check=False,
        timeout_sec=120,
    )
    if gpu.returncode == 0:
        for line in gpu.stdout.strip().splitlines():
            log(f"  gpu: {line.strip()}")
    else:
        log("  WARNING: nvidia-smi failed on the notebook; training needs a GPU unless device is cpu")

    log("[2/4] Hugging Face tokens")
    dataset_repo, model_repo = parse_hf_repo(args.hf_dataset_repo), parse_hf_repo(args.hf_model_repo)
    dataset_api = check_hf_token("hf_dataset", env("HF_DATASET_TOKEN"), dataset_repo, "dataset")
    model_api = check_hf_token("hf_model", env("HF_MODEL_TOKEN"), model_repo, "model")

    log("[3/4] Label source")
    if not (args.label_source or "").strip():
        fail("label_source.url is empty")
    args.label_source = roboflow_source.pin_version(args.label_source, env("LABEL_SOURCE_TOKEN", required=False))
    log(f"  {public_url(args.label_source)}")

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
    if version in tags:
        # Nothing is downloaded: steps.py compares the stored manifest and skips (same) or fails (different).
        source_url, source_auth = public_url(label_source), "none"
    elif roboflow_source.is_roboflow(label_source):
        log(f"[ingest] requesting the Roboflow export of {label_source}")
        source_url, source_auth = roboflow_source.export_link(label_source, env("LABEL_SOURCE_TOKEN")), "none"
    else:
        source_url, source_auth = label_source, (args.label_source_auth or "none")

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
# Step: mlx_sync (Hugging Face dataset repo @ revision -> notebook)
# --------------------------------------------------------------------------- #


def cmd_mlx_sync(args) -> None:
    from huggingface_hub import snapshot_download

    nb = Notebook(args)
    paths = layout(nb.work, args.project, args.version)
    revision = dataset_revision_of(args)
    manifest = make_manifest(args)
    dataset, state = paths["dataset"], paths["state"]

    stored = nb.read_json(f"{state}/{RUN_STATE_NAME}")
    if run_state_matches(stored, manifest, revision) and nb.exists(f"{dataset}/data.yaml"):
        log(f"[mlx_sync] skip: {dataset} already holds revision {revision[:8]} for the same inputs")
        write_output(args.remote_dataset_dir_path, dataset)
        return

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        log(f"[mlx_sync] downloading {parse_hf_repo(args.hf_dataset_repo)} @ {revision[:8]}")
        snapshot_download(
            repo_id=parse_hf_repo(args.hf_dataset_repo),
            repo_type="dataset",
            revision=revision,
            local_dir=str(root / "ds"),
            token=env("HF_DATASET_TOKEN"),
        )
        shutil.rmtree(root / "ds" / ".cache", ignore_errors=True)
        bundle = root / "bundle.tar.gz"
        with tarfile.open(bundle, "w:gz") as tar:
            tar.add(root / "ds", arcname=".")
        log(f"[mlx_sync] copying {bundle.stat().st_size / 1e6:.1f} MB to {nb.pod}:{dataset}")
        remote_tar = f"{dataset}.upload.tar.gz"
        incoming = f"{dataset}.incoming"
        nb.run(f"mkdir -p {q(paths['datasets'])}")
        nb.put(bundle, remote_tar)
        nb.run(
            f"rm -rf {q(incoming)} && mkdir -p {q(incoming)} && "
            f"tar -xzf {q(remote_tar)} -C {q(incoming)} && rm -f {q(remote_tar)} && "
            f"rm -rf {q(dataset)} && mv {q(incoming)} {q(dataset)} && test -f {q(dataset)}/data.yaml",
            timeout_sec=3600,
        )

    nb.write_json(
        f"{state}/{RUN_STATE_NAME}",
        {"manifest": manifest, "dataset_revision": revision, "train_completed": False},
    )
    write_output(args.remote_dataset_dir_path, dataset)
    log(f"mlx_sync OK -> {dataset}")


# --------------------------------------------------------------------------- #
# Step: mlx_train (run training on the notebook and follow it until it ends)
# --------------------------------------------------------------------------- #


def probe_training(nb: Notebook, state: str) -> tuple[str, str]:
    """Return (status, last console line). status: none | running | dead | 'done <exit code>' | unreachable."""
    command = (
        f"cd {q(state)} 2>/dev/null || {{ echo none; exit 0; }}; "
        'if [ -s exit_code ]; then echo "done $(cat exit_code)"; '
        'elif [ -f pid ] && kill -0 "$(cat pid)" 2>/dev/null; then echo running; '
        "elif [ -f pid ]; then echo dead; else echo none; fi; "
        "tail -c 400 console.log 2>/dev/null | tr '\\r' '\\n' | tail -n 1"
    )
    try:
        r = nb.run(command, check=False, timeout_sec=120)
    except subprocess.TimeoutExpired:
        return "unreachable", "kubectl exec timed out"
    if r.returncode != 0:
        return "unreachable", (r.stderr or "").strip()[-200:]
    lines = r.stdout.splitlines()
    return (lines[0].strip() if lines else "none"), (lines[1].strip() if len(lines) > 1 else "")


def find_best(nb: Notebook, paths: dict) -> str | None:
    """Path of best.pt on the notebook: the one train.py reported, else the usual ultralytics places."""
    summary = nb.read_json(f"{paths['state']}/metrics.json") or {}
    for candidate in (summary.get("best"), f"{paths['run']}/weights/best.pt", f"{paths['run']}/train/weights/best.pt"):
        if candidate and nb.exists(str(candidate), non_empty=True):
            return str(candidate)
    return None


def start_training(nb: Notebook, args, paths: dict) -> None:
    state, work = paths["state"], nb.work
    nb.run(f"mkdir -p {q(state)} && cd {q(state)} && rm -f exit_code exit_code.tmp pid console.log metrics.json")
    for name in ("train.py", "setup_env.sh"):
        nb.put(REMOTE_DIR / name, f"{state}/{name}")
    run_sh = "\n".join(
        [
            "#!/usr/bin/env bash",
            f"# generated by {PIPELINE_NAME} for {args.project}/v{args.version}",
            "set -uo pipefail",
            f"STATE={q(state)}",
            'cd "$STATE" || exit 92',
            'echo "$$" > "$STATE/pid"',
            # Absolute paths: the working directory changes before training starts.
            'finish() { echo "$1" > "$STATE/exit_code.tmp" && mv "$STATE/exit_code.tmp" "$STATE/exit_code"; exit "$1"; }',
            "trap 'finish 143' TERM INT",
            f"export PYTHON_BIN={q(nb.python)} ULTRALYTICS_VERSION={q(args.mlxp_ultralytics_version)} "
            f"VENV_DIR={q(work + '/.venv')}",
            "source ./setup_env.sh || finish 90",
            f"mkdir -p {q(work + '/weights')} && cd {q(work + '/weights')} || finish 91",
            # setup_env.sh exports YLP_PYTHON (the interpreter of the training venv).
            f'"${{YLP_PYTHON:-{nb.python}}}" -u "$STATE/train.py" --project {q(args.project)} '
            f'--version {int(args.version)} --base_dir {q(work)} --params "$STATE/params.json" --log_path "$STATE"',
            'finish "$?"',
            "",
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        params_file, script_file = Path(tmp) / "params.json", Path(tmp) / "run.sh"
        params_file.write_text(json.dumps(training_payload(args.train_params), ensure_ascii=False, indent=2), encoding="utf-8")
        script_file.write_text(run_sh, encoding="utf-8")
        nb.put(params_file, f"{state}/params.json")
        nb.put(script_file, f"{state}/run.sh")
    nb.run(
        f"cd {q(state)} && if command -v setsid >/dev/null 2>&1; then "
        "setsid nohup bash run.sh > console.log 2>&1 < /dev/null & else "
        "nohup bash run.sh > console.log 2>&1 < /dev/null & fi; "
        "for i in 1 2 3 4 5 6 7 8 9 10; do [ -f pid ] && exit 0; sleep 1; done; "
        "echo 'run.sh did not start' >&2; exit 1",
        timeout_sec=120,
    )


def stop_training(nb: Notebook, state: str) -> None:
    nb.run(
        f'pid=$(cat {q(state)}/pid 2>/dev/null) && {{ kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null; }}',
        check=False,
        timeout_sec=120,
    )


def follow_training(nb: Notebook, state: str, timeout_hours: float, poll_seconds: float) -> int:
    """Wait until the training on the notebook ends; returns its exit code."""
    deadline = time.time() + timeout_hours * 3600
    gone_seen, last_ok = 0, time.time()
    while True:
        status, last_line = probe_training(nb, state)
        if status.startswith("done"):
            try:
                return int(status.split()[1])
            except (IndexError, ValueError):
                fail(f"unreadable {state}/exit_code ({status!r})")
        if status == "unreachable":
            outage = time.time() - last_ok
            if outage > MAX_NOTEBOOK_OUTAGE_SECONDS:
                fail(f"lost the notebook for {int(outage)}s ({last_line}); the training may still be running there")
            log(f"[mlx_train] cannot reach the notebook ({last_line}); retrying")
        else:
            last_ok = time.time()
            gone_seen = gone_seen + 1 if status in ("dead", "none") else 0
            if gone_seen >= 2:
                fail(
                    "the training process on the notebook disappeared without an exit code "
                    f"(killed, out of memory or pod restart?); log: {state}/console.log"
                )
            log(f"[mlx_train] {status}: {last_line}")
        if time.time() > deadline:
            stop_training(nb, state)
            fail("training exceeded mlxp.timeout_hours and was stopped")
        time.sleep(poll_seconds)


def cmd_mlx_train(args) -> None:
    nb = Notebook(args)
    paths = layout(nb.work, args.project, args.version)
    state = paths["state"]
    revision = dataset_revision_of(args)
    manifest = make_manifest(args)

    stored = nb.read_json(f"{state}/{RUN_STATE_NAME}")
    if not run_state_matches(stored, manifest, revision):
        fail(f"{state}/{RUN_STATE_NAME} does not belong to this run; the mlx_sync step must finish first")
    if not nb.exists(f"{paths['dataset']}/data.yaml"):
        fail(f"{paths['dataset']}/data.yaml is missing on the notebook; the mlx_sync step must finish first")

    status, _ = probe_training(nb, state)
    if stored.get("train_completed") and status == "done 0" and find_best(nb, paths):
        log(f"[mlx_train] skip: v{args.version} was already trained with the same data and parameters")
    else:
        if status == "running":
            log(f"[mlx_train] re-attaching to the training already running in {state}")
        else:
            log(f"[mlx_train] starting training on {nb.pod}: {paths['run']}")
            start_training(nb, args, paths)
        exit_code = follow_training(nb, state, args.mlxp_timeout_hours, args.mlxp_poll_seconds)
        if exit_code != 0:
            tail = nb.run(f"tail -n 40 {q(state)}/console.log", check=False, timeout_sec=120)
            log((tail.stdout or "").replace("\r", "\n"))
            reason = {90: "environment setup failed", 143: "training was stopped"}.get(exit_code, "training failed")
            fail(f"{reason} (exit code {exit_code}); full log on the notebook: {state}/console.log")
        if not find_best(nb, paths):
            fail(f"training ended without a best.pt under {paths['run']}")
        nb.write_json(
            f"{state}/{RUN_STATE_NAME}",
            {"manifest": manifest, "dataset_revision": revision, "train_completed": True},
        )

    summary = nb.read_json(f"{state}/metrics.json") or {}
    write_output(args.metrics_path, json.dumps(summary.get("metrics", {}), ensure_ascii=False))
    write_output(args.remote_run_dir_path, paths["run"])
    log(f"mlx_train OK -> {find_best(nb, paths)} metrics={summary.get('metrics', {})}")


# --------------------------------------------------------------------------- #
# Step: publish (notebook best.pt -> Hugging Face model repo, tagged v<N>)
# --------------------------------------------------------------------------- #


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
        record = hf_read_json(repo_id, "model", model_tags[version], "training/run.json", token)
        if record and record.get("manifest_digest") == digest:
            log(f"[publish] skip: model {tag} is already published with identical inputs ({model_tags[version][:8]})")
            write_output(args.model_revision_path, model_tags[version])
            write_output(args.model_url_path, url)
            return
        fail(
            f"{repo_id} already has {tag} from different inputs; published versions are never overwritten "
            "(set pipeline.version to 0 or to a new number)"
        )

    nb = Notebook(args)
    paths = layout(nb.work, args.project, version)
    stored = nb.read_json(f"{paths['state']}/{RUN_STATE_NAME}")
    if not (run_state_matches(stored, manifest, revision) and stored.get("train_completed")):
        fail(f"{paths['run']} on the notebook holds no finished training for these inputs")
    best = find_best(nb, paths)
    if not best:
        fail(f"no best.pt under {paths['run']} on the notebook")
    summary = nb.read_json(f"{paths['state']}/metrics.json") or {}

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "publish"
        weights = out / path_in_repo
        weights.parent.mkdir(parents=True, exist_ok=True)
        nb.get(best, weights)
        if not weights.is_file() or weights.stat().st_size == 0:
            fail(f"could not copy {best} from the notebook")
        log(f"[publish] {path_in_repo}: {weights.stat().st_size / 1e6:.1f} MB from {best}")
        training_dir = out / "training"
        training_dir.mkdir(exist_ok=True)
        run_dir = str(Path(best).parent.parent)
        for name in ("args.yaml", "results.csv"):
            if nb.exists(f"{run_dir}/{name}"):
                nb.get(f"{run_dir}/{name}", training_dir / name)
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
        sp.add_argument("--mlxp-namespace", required=True)
        sp.add_argument("--mlxp-notebook", required=True)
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


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    log(f"=== {PIPELINE_NAME}: {args.cmd} ===")
    try:
        args.func(args)
    except subprocess.CalledProcessError as exc:
        # kubectl exec/cp against the notebook; its arguments are paths and shell snippets, never credentials.
        shown = shlex.join(str(part) for part in exc.cmd[5:])[:300]
        detail = (exc.stderr or exc.stdout or "").strip()[-600:]
        fail(f"kubectl {shown} failed with exit code {exc.returncode}: {detail}")
    except subprocess.TimeoutExpired as exc:
        fail(f"kubectl timed out after {exc.timeout}s")
    except (mlx_notebook.MlxNotebookError, roboflow_source.RoboflowSourceError) as exc:
        fail(str(exc))


if __name__ == "__main__":
    main()
