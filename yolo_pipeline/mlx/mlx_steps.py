#!/usr/bin/env python3
"""MLXP-focused steps: Roboflow→HF, kubeconfig notebook sync/train, HF model publish.

Delegates ingest to steps.py. Replaces SSH sync/train/publish.
"""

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
from pathlib import Path

from huggingface_hub import HfApi

from yolo_pipeline.mlx import mlx_notebook
from yolo_pipeline.pipeline_manifest import build_run_manifest, manifests_match
from yolo_pipeline.roboflow_source import RoboflowSourceError, expand_roboflow_url

from yolo_pipeline.paths import REPO_ROOT, REMOTE_DIR, STEPS_PY

PIPELINE_NAME = "yolo-label-train-publish-mlx"
RUN_STATE_NAME = "run_state.json"


def fail(msg: str) -> None:
    sys.exit(f"error: {msg}")


def env(name: str, required: bool = True) -> str:
    v = os.environ.get(name, "").strip()
    if required and not v:
        fail(f"missing env {name}")
    return v


def kubeconfig() -> str:
    return env("MLX_KUBECONFIG")


def mlx_cfg(args) -> tuple[str, str, str, str, str]:
    ns = args.mlxp_namespace.strip()
    nb = args.mlxp_notebook.strip()
    work = args.mlxp_work_dir.rstrip("/")
    container = (args.mlxp_container or "").strip()
    py = args.mlxp_python_bin.strip() or "python3"
    if not ns or not nb or not work:
        fail("mlxp_namespace, mlxp_notebook, mlxp_work_dir are required")
    return ns, nb, work, container, py


def layout(work: str, project: str, version: int) -> dict[str, str]:
    base = f"{work}/{project}"
    v = f"v{version}"
    run = f"{base}/runs/{v}"
    state = f"{run}/pipeline"
    return {
        "base": base,
        "dataset": f"{base}/datasets/{v}",
        "run": run,
        "state": state,
        "best": f"{run}/train/weights/best.pt",
    }


def delegate_steps(step: str, argv: list[str]) -> None:
    steps = STEPS_PY
    if not steps.is_file():
        fail(f"{steps} not found")
    subprocess.check_call([sys.executable, "-u", str(steps), step, *argv])


def parse_hf_repo(url: str, repo_type: str) -> str:
    url = url.strip().rstrip("/")
    if url.startswith("https://huggingface.co/"):
        rest = url[len("https://huggingface.co/") :]
        if rest.startswith("datasets/"):
            rest = rest[len("datasets/") :]
        return rest
    return url


def training_payload(train_params_json: str) -> dict:
    try:
        return json.loads(train_params_json or "{}")
    except json.JSONDecodeError as exc:
        fail(f"invalid train-params JSON: {exc}")


def make_manifest(args, label_url: str, label_auth: str) -> dict:
    return build_run_manifest(
        pipeline_name=PIPELINE_NAME,
        project=args.project,
        version=int(args.version),
        label_source_url=label_url,
        label_source_auth=label_auth,
        hf_dataset_repo=args.hf_dataset_repo,
        hf_model_repo=getattr(args, "hf_model_repo", "") or "",
        hf_model_path_in_repo=getattr(args, "path_in_repo", "best.pt") or "best.pt",
        hf_model_private=bool(getattr(args, "hf_model_private", False)),
        mlxp={
            "namespace": args.mlxp_namespace,
            "notebook": args.mlxp_notebook,
            "work_dir": args.mlxp_work_dir,
            "container": getattr(args, "mlxp_container", ""),
            "python_bin": getattr(args, "mlxp_python_bin", "python3"),
            "ultralytics_version": getattr(args, "mlxp_ultralytics_version", ""),
        },
        training=training_payload(getattr(args, "train_params", "{}")),
    )


def resolve_label_source(url: str, auth: str) -> tuple[str, str]:
    expanded, forced_auth = expand_roboflow_url(url, os.environ.get("LABEL_SOURCE_TOKEN", ""))
    if forced_auth:
        return expanded, forced_auth
    return url.strip(), auth


def hf_version_tags(api: HfApi, repo_id: str, repo_type: str) -> dict[int, str]:
    from huggingface_hub.errors import RepositoryNotFoundError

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
    from huggingface_hub.errors import EntryNotFoundError

    try:
        path = hf_hub_download(
            repo_id=repo_id, repo_type=repo_type, revision=revision, filename=filename, token=token
        )
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (EntryNotFoundError, FileNotFoundError, json.JSONDecodeError):
        return None


def remote_cat(kf: Path, ns: str, pod: str, container: str, path: str) -> str | None:
    q = shlex.quote
    r = mlx_notebook.exec_cmd(
        kf, ns, pod, container, f"test -f {q(path)} && cat {q(path)}", check=False
    )
    if r.returncode != 0:
        return None
    return r.stdout


def remote_test(kf: Path, ns: str, pod: str, container: str, path: str) -> bool:
    q = shlex.quote
    r = mlx_notebook.exec_cmd(kf, ns, pod, container, f"test -e {q(path)}", check=False)
    return r.returncode == 0


def write_remote_json(kf: Path, ns: str, pod: str, container: str, path: str, payload: dict) -> None:
    mlx_notebook.exec_cmd(kf, ns, pod, container, f"mkdir -p {shlex.quote(str(Path(path).parent))}")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(payload, tf, ensure_ascii=False, indent=2)
        tmp = Path(tf.name)
    try:
        mlx_notebook.cp_to_pod(kf, ns, pod, container, tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_run_state(kf, ns, pod, container, state_dir: str) -> dict | None:
    raw = remote_cat(kf, ns, pod, container, f"{state_dir}/{RUN_STATE_NAME}")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def run_state_matches(stored: dict | None, manifest: dict, dataset_revision: str | None = None) -> bool:
    if not stored:
        return False
    sm = stored.get("manifest") if isinstance(stored.get("manifest"), dict) else stored
    if not manifests_match(sm, manifest):
        return False
    if dataset_revision is not None and stored.get("dataset_revision") != dataset_revision:
        return False
    return True


def resolve_version(model_repo: str, wanted: int) -> int:
    if wanted and wanted > 0:
        return wanted
    api = HfApi(token=env("HF_MODEL_TOKEN"))
    repo = parse_hf_repo(model_repo, "model")
    tags = hf_version_tags(api, repo, "model")
    nums = list(tags.keys())
    return (max(nums) + 1) if nums else 1


def cmd_preflight(args) -> None:
    write_kubeconfig_file()
    ns, nb, _, _, _ = mlx_cfg(args)
    pod = mlx_notebook.check_kube_access(kubeconfig(), ns, nb)
    print(f"mlxp notebook pod: {pod}")
    HfApi(token=env("HF_DATASET_TOKEN")).whoami()
    version = resolve_version(args.hf_model_repo, args.version)
    Path(args.version_out_path).write_text(str(version), encoding="utf-8")
    print(f"version v{version}")


def write_kubeconfig_file() -> Path:
    return mlx_notebook.write_kubeconfig(kubeconfig())


def cmd_ingest(args) -> None:
    version = int(args.version)
    try:
        label_url, label_auth = resolve_label_source(args.label_source, args.label_source_auth)
    except RoboflowSourceError as exc:
        fail(str(exc))

    manifest = make_manifest(args, label_url, label_auth)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(manifest, tf, ensure_ascii=False, indent=2)
        manifest_path = Path(tf.name)

    try:
        delegate_steps(
            "ingest",
            [
                "--label-source",
                label_url,
                "--label-source-auth",
                label_auth,
                "--hf-dataset-repo",
                args.hf_dataset_repo,
                "--project",
                args.project,
                "--version",
                str(version),
                "--dataset-revision-out",
                args.dataset_revision_path,
                "--dataset-summary-out",
                args.dataset_summary_path,
                "--run-manifest-json",
                str(manifest_path),
                "--run-manifest-digest",
                manifest["digest"],
            ],
        )
    finally:
        manifest_path.unlink(missing_ok=True)


def cmd_mlx_sync(args) -> None:
    from huggingface_hub import snapshot_download

    kf = write_kubeconfig_file()
    ns, nb, work, container, _ = mlx_cfg(args)
    api = mlx_notebook.core_api(kf)
    pod = mlx_notebook.resolve_pod_name(api, ns, nb)
    paths = layout(work, args.project, args.version)
    revision = args.dataset_revision.strip()
    if not revision:
        fail("dataset_revision is required")

    label_url, label_auth = resolve_label_source(args.label_source, args.label_source_auth)
    manifest = make_manifest(args, label_url, label_auth)
    state_dir = paths["state"]
    stored = read_run_state(kf, ns, pod, container, state_dir)
    if (
        run_state_matches(stored, manifest, dataset_revision=revision)
        and remote_test(kf, ns, pod, container, f"{paths['dataset']}/data.yaml")
    ):
        print(f"[mlx_sync] skip: dataset already at {paths['dataset']} for revision {revision[:8]}")
        Path(args.remote_dataset_dir_path).write_text(paths["dataset"], encoding="utf-8")
        return

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        snapshot_download(
            repo_id=parse_hf_repo(args.hf_dataset_repo, "dataset"),
            repo_type="dataset",
            revision=revision,
            local_dir=root / "ds",
            token=env("HF_DATASET_TOKEN"),
        )
        bundle = root / "bundle.tar.gz"
        with tarfile.open(bundle, "w:gz") as tar:
            tar.add(root / "ds", arcname=".")
        remote_tar = f"{paths['dataset']}.upload.tar.gz"
        mlx_notebook.exec_cmd(kf, ns, pod, container, f"mkdir -p {shlex.quote(paths['dataset'])}")
        mlx_notebook.cp_to_pod(kf, ns, pod, container, bundle, remote_tar)
        q = shlex.quote
        mlx_notebook.exec_cmd(
            kf,
            ns,
            pod,
            container,
            f"rm -rf {q(paths['dataset'])}.incoming && mkdir -p {q(paths['dataset'])}.incoming && "
            f"tar -xzf {q(remote_tar)} -C {q(paths['dataset'])}.incoming && "
            f"rm -f {q(remote_tar)} && rm -rf {q(paths['dataset'])} && "
            f"mv {q(paths['dataset'])}.incoming {q(paths['dataset'])}",
            timeout_sec=3600,
        )

    mlx_notebook.exec_cmd(kf, ns, pod, container, f"mkdir -p {shlex.quote(state_dir)}")
    write_remote_json(
        kf,
        ns,
        pod,
        container,
        f"{state_dir}/{RUN_STATE_NAME}",
        {"manifest": manifest, "dataset_revision": revision, "train_completed": False},
    )
    Path(args.remote_dataset_dir_path).write_text(paths["dataset"], encoding="utf-8")
    print(paths["dataset"])


def training_already_done(kf, ns, pod, container, paths: dict) -> bool:
    state = paths["state"]
    exit_raw = remote_cat(kf, ns, pod, container, f"{state}/exit_code")
    if exit_raw is None:
        return False
    try:
        if int(exit_raw.strip()) != 0:
            return False
    except ValueError:
        return False
    return remote_test(kf, ns, pod, container, paths["best"])


def cmd_mlx_train(args) -> None:
    kf = write_kubeconfig_file()
    ns, nb, work, container, py = mlx_cfg(args)
    api = mlx_notebook.core_api(kf)
    pod = mlx_notebook.resolve_pod_name(api, ns, nb)
    paths = layout(work, args.project, args.version)
    state = paths["state"]
    revision = (args.dataset_revision or "").strip()
    if not revision:
        fail("dataset_revision is required")

    label_url, label_auth = resolve_label_source(args.label_source, args.label_source_auth)
    manifest = make_manifest(args, label_url, label_auth)
    stored = read_run_state(kf, ns, pod, container, state)
    if (
        run_state_matches(stored, manifest, dataset_revision=revision)
        and stored
        and stored.get("train_completed")
        and training_already_done(kf, ns, pod, container, paths)
    ):
        print(f"[mlx_train] skip: same inputs and successful training for v{args.version}")
        q = shlex.quote
        r2 = mlx_notebook.exec_cmd(kf, ns, pod, container, f"cat {q(state)}/metrics.json", check=False)
        Path(args.metrics_path).write_text(r2.stdout or "{}", encoding="utf-8")
        Path(args.remote_run_dir_path).write_text(paths["run"], encoding="utf-8")
        return

    params = training_payload(args.train_params)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(params, tf)
        params_path = Path(tf.name)

    for name in ("train.py", "setup_env.sh"):
        src = REMOTE_DIR / name
        mlx_notebook.exec_cmd(kf, ns, pod, container, f"mkdir -p {shlex.quote(state)}")
        mlx_notebook.cp_to_pod(kf, ns, pod, container, src, f"{state}/{name}")
    mlx_notebook.cp_to_pod(kf, ns, pod, container, params_path, f"{state}/params.json")
    params_path.unlink(missing_ok=True)

    q = shlex.quote
    venv = f"{work}/.venv"
    uver = args.mlxp_ultralytics_version
    run_sh = f"""set -uo pipefail
STATE={q(state)}
cd "$STATE" || exit 92
echo $$ > "$STATE/pid"
rm -f "$STATE/exit_code"
finish() {{ echo "$1" > "$STATE/exit_code.tmp" && mv "$STATE/exit_code.tmp" "$STATE/exit_code"; exit "$1"; }}
trap 'finish 143' TERM INT
export PYTHON_BIN={q(py)} ULTRALYTICS_VERSION={q(uver)} VENV_DIR={q(venv)}
source ./setup_env.sh || finish 90
mkdir -p {q(work)}/weights && cd {q(work)}/weights || finish 91
{q(py)} -u "$STATE/train.py" --project {q(args.project)} --version {args.version} --base_dir {q(work)} --params "$STATE/params.json" --log_path "$STATE"
finish "$?"
"""
    fd, script_name = tempfile.mkstemp(suffix=".sh")
    os.close(fd)
    script = Path(script_name)
    script.write_text(run_sh, encoding="utf-8")
    mlx_notebook.cp_to_pod(kf, ns, pod, container, script, f"{state}/run.sh")
    script.unlink(missing_ok=True)
    mlx_notebook.exec_cmd(
        kf,
        ns,
        pod,
        container,
        f"chmod +x {q(state)}/run.sh && setsid nohup bash {q(state)}/run.sh > {q(state)}/console.log 2>&1 < /dev/null &",
    )

    def tick():
        print("training…", flush=True)

    mlx_notebook.wait_for_file(
        kf,
        ns,
        pod,
        container,
        f"{state}/exit_code",
        args.mlxp_poll_seconds,
        args.mlxp_timeout_hours,
        on_tick=tick,
    )
    r = mlx_notebook.exec_cmd(kf, ns, pod, container, f"cat {q(state)}/exit_code")
    rc = int((r.stdout or "1").strip())
    if rc != 0:
        fail(f"training exit code {rc}")
    metrics_path = Path(args.metrics_path)
    r2 = mlx_notebook.exec_cmd(kf, ns, pod, container, f"cat {q(state)}/metrics.json")
    metrics_path.write_text(r2.stdout or "{}", encoding="utf-8")
    write_remote_json(
        kf,
        ns,
        pod,
        container,
        f"{state}/{RUN_STATE_NAME}",
        {"manifest": manifest, "dataset_revision": revision, "train_completed": True},
    )
    Path(args.remote_run_dir_path).write_text(paths["run"], encoding="utf-8")


def cmd_publish(args) -> None:
    kf = write_kubeconfig_file()
    ns, nb, work, container, _ = mlx_cfg(args)
    api = mlx_notebook.core_api(kf)
    pod = mlx_notebook.resolve_pod_name(api, ns, nb)
    paths = layout(work, args.project, args.version)
    best_remote = paths["best"]

    label_url, label_auth = resolve_label_source(args.label_source, args.label_source_auth)
    manifest = make_manifest(args, label_url, label_auth)
    digest = manifest["digest"]

    hf = HfApi(token=env("HF_MODEL_TOKEN"))
    repo_id = parse_hf_repo(args.hf_model_repo, "model")
    tag = f"v{args.version}"
    model_tags = hf_version_tags(hf, repo_id, "model")
    if args.version in model_tags:
        run_record = hf_read_json(repo_id, "model", tag, "training/run.json", env("HF_MODEL_TOKEN"))
        if run_record and run_record.get("manifest_digest") == digest:
            revision = model_tags[args.version]
            print(f"[publish] skip: model {tag} already published with identical inputs ({revision[:8]})")
            Path(args.model_revision_path).write_text(revision, encoding="utf-8")
            Path(args.model_url_path).write_text(f"https://huggingface.co/{repo_id}/tree/{tag}", encoding="utf-8")
            return
        fail(f"model tag {tag} already exists with different inputs; bump version")

    with tempfile.TemporaryDirectory() as tmp:
        local_best = Path(tmp) / "best.pt"
        mlx_notebook.cp_from_pod(kf, ns, pod, container, best_remote, local_best)
        if not local_best.is_file() or local_best.stat().st_size == 0:
            fail(f"missing {best_remote}")

        out = Path(tmp) / "publish"
        out.mkdir()
        shutil.copy(local_best, out / args.path_in_repo)
        metrics = json.loads(Path(args.metrics_path).read_text(encoding="utf-8"))
        (out / "training").mkdir(exist_ok=True)
        dataset_repo = parse_hf_repo(args.hf_dataset_repo, "dataset")
        revision_ds = (args.dataset_revision or "").strip()
        (out / "training" / "run.json").write_text(
            json.dumps(
                {
                    "pipeline": PIPELINE_NAME,
                    "manifest_digest": digest,
                    "version": args.version,
                    "project": args.project,
                    "weights": args.path_in_repo,
                    "metrics": metrics.get("metrics"),
                    "dataset": {
                        "repo": dataset_repo,
                        "revision": revision_ds,
                        "url": f"https://huggingface.co/datasets/{dataset_repo}/tree/{revision_ds}"
                        if revision_ds
                        else None,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        hf.create_repo(repo_id, repo_type="model", exist_ok=True, private=args.hf_model_private)
        info = hf.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(out))
        hf.create_tag(repo_id, tag=tag, repo_type="model")
        commit_id = getattr(info, "oid", None) or info.commit_id or ""
        Path(args.model_revision_path).write_text(commit_id, encoding="utf-8")
        Path(args.model_url_path).write_text(f"https://huggingface.co/{repo_id}/tree/{tag}", encoding="utf-8")


def manifest_cli(sp) -> None:
    sp.add_argument("--label-source", default="")
    sp.add_argument("--label-source-auth", default="")
    sp.add_argument("--hf-dataset-repo", default="")
    sp.add_argument("--hf-model-repo", default="")
    sp.add_argument("--hf-model-private", type=lambda x: str(x).lower() in ("1", "true", "yes"), default=False)
    sp.add_argument("--path-in-repo", default="best.pt")
    sp.add_argument("--train-params", default="{}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def mlx_args(sp):
        sp.add_argument("--mlxp-namespace")
        sp.add_argument("--mlxp-notebook")
        sp.add_argument("--mlxp-work-dir")
        sp.add_argument("--mlxp-container", default="")
        sp.add_argument("--mlxp-python-bin", default="python3")
        sp.add_argument("--mlxp-ultralytics-version", default="8.4.33")
        sp.add_argument("--mlxp-timeout-hours", type=float, default=48.0)
        sp.add_argument("--mlxp-poll-seconds", type=int, default=30)
        sp.add_argument("--project")
        sp.add_argument("--version", type=int)

    sp = sub.add_parser("preflight")
    mlx_args(sp)
    sp.add_argument("--label-source", default="")
    sp.add_argument("--label-source-auth", default="")
    sp.add_argument("--hf-dataset-repo")
    sp.add_argument("--hf-model-repo")
    sp.add_argument("--version-out-path")
    sp.set_defaults(func=cmd_preflight)

    sp = sub.add_parser("ingest")
    mlx_args(sp)
    manifest_cli(sp)
    sp.add_argument("--dataset-revision-out")
    sp.add_argument("--dataset-summary-out")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("mlx_sync")
    mlx_args(sp)
    manifest_cli(sp)
    sp.add_argument("--dataset-revision")
    sp.add_argument("--remote-dataset-dir-path")
    sp.set_defaults(func=cmd_mlx_sync)

    sp = sub.add_parser("mlx_train")
    mlx_args(sp)
    manifest_cli(sp)
    sp.add_argument("--dataset-revision", default="")
    sp.add_argument("--metrics-path")
    sp.add_argument("--remote-run-dir-path")
    sp.set_defaults(func=cmd_mlx_train)

    sp = sub.add_parser("publish")
    mlx_args(sp)
    manifest_cli(sp)
    sp.add_argument("--dataset-revision", default="")
    sp.add_argument("--metrics-path")
    sp.add_argument("--model-revision-path")
    sp.add_argument("--model-url-path")
    sp.set_defaults(func=cmd_publish)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()