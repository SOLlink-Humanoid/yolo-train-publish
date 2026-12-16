#!/usr/bin/env python3
"""In-pod step runner for the yolo-label-train-publish Kubeflow pipeline.

pipeline.py embeds this single file (plus remote/train.py and remote/setup_env.sh)
into the compiled pipeline YAML; every pipeline step runs one sub-command of it.
It has no dependency on the rest of this folder, so it can also be run by hand:

    python steps.py <step> --help

Steps (in pipeline order)
    preflight   check tokens / SSH access, resolve the version number
    ingest      label URL -> validate YOLO dataset -> Hugging Face dataset repo
    sync        Hugging Face dataset repo @ revision -> GPU server
    train       run training on the GPU server and follow it until it ends
    publish     GPU server best.pt -> Hugging Face model repo as a new version

Credentials are read from environment variables (a Kubernetes Secret in the
cluster), never from command-line arguments.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shlex
import shutil
import signal
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    from yolo_pipeline.pipeline_manifest import manifest_digest, manifests_match
except ImportError:
    from yolo_pipeline.pipeline_manifest import manifest_digest, manifests_match

PIPELINE_NAME = "yolo-label-train-publish"
from yolo_pipeline.paths import REMOTE_DIR as RESOURCE_DIR
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DATA_YAML_NAMES = ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml")
JUNK_FILES = {".DS_Store", "Thumbs.db"}
JUNK_DIRS = {"__MACOSX"}
SPLIT_FALLBACKS = {
    "train": ("train/images", "images/train"),
    "val": ("valid/images", "val/images", "images/valid", "images/val"),
    "test": ("test/images", "images/test"),
}
# Arguments the pipeline sets itself; user-supplied values would break the folder layout.
RESERVED_TRAIN_KEYS = {"data", "project", "name", "exist_ok", "model", "resume"}
HF_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")  # progress-bar cursor codes in the training log
MAX_SSH_OUTAGE_SECONDS = 30 * 60


class StepError(Exception):
    """A failure with a message meant for the person reading the step log."""


def log(message: str = "") -> None:
    print(message, flush=True)


def q(value) -> str:
    return shlex.quote(str(value))


def env(name: str) -> str:
    return os.environ.get(name, "").strip()


def need_env(name: str, what: str) -> str:
    value = env(name)
    if not value:
        raise StepError(f"{what} is missing (secret key {name} is empty). Fill credentials.yaml and re-run `cli.py secret`.")
    return value


def write_output(path: str | None, value: str) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value, encoding="utf-8")


def as_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def parse_json_object(text: str, what: str) -> dict:
    text = (text or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StepError(f"{what} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise StepError(f"{what} must be a JSON object")
    # Kubeflow stores every number of a dict parameter as a double, so epochs: 100 can
    # arrive as 100.0; ultralytics needs the integers back.
    return {k: int(v) if isinstance(v, float) and v.is_integer() else v for k, v in value.items()}


def int_arg(text: str) -> int:
    return int(float(text))


def clean_project(project: str) -> str:
    project = (project or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", project):
        raise StepError(f"project must be a simple folder name (letters, digits, . _ -), got {project!r}")
    return project


def clean_run_id(run_id: str) -> str:
    """Return the pipeline run id, or '' when the backend did not resolve the placeholder."""
    run_id = (run_id or "").strip()
    if not run_id or "$" in run_id or "{" in run_id:
        return ""
    return run_id


def strip_url_secrets(url: str) -> str:
    """URL without query string / userinfo, safe to print and to store in metadata."""
    u = urllib.parse.urlsplit(url)
    host = u.hostname or ""
    if u.port:
        host = f"{host}:{u.port}"
    return urllib.parse.urlunsplit((u.scheme, host, u.path, "", ""))


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


# --------------------------------------------------------------------------- #
# Hugging Face helpers
# --------------------------------------------------------------------------- #


def parse_hf_repo(url: str, repo_type: str, what: str) -> tuple[str, str | None]:
    """Return (repo_id, revision) from a Hugging Face URL or a bare 'owner/name'."""
    raw = (url or "").strip()
    if not raw:
        raise StepError(f"{what} is empty")
    revision = None
    explicit_type = None
    if raw.startswith("hf://"):
        path = raw[len("hf://"):]
    elif "://" in raw:
        u = urllib.parse.urlsplit(raw)
        if (u.hostname or "").lower() not in HF_HOSTS:
            raise StepError(f"{what}: expected a huggingface.co URL, got {strip_url_secrets(raw)}")
        path = u.path
        explicit_type = "model"
    else:
        path = raw
    parts = [p for p in path.split("/") if p]
    if parts and parts[0] in ("datasets", "spaces", "models"):
        explicit_type = {"datasets": "dataset", "spaces": "space", "models": "model"}[parts[0]]
        parts = parts[1:]
    if explicit_type and explicit_type != repo_type:
        raise StepError(
            f"{what}: this looks like a Hugging Face {explicit_type} URL but a {repo_type} repository is required "
            f"({'https://huggingface.co/datasets/<owner>/<name>' if repo_type == 'dataset' else 'https://huggingface.co/<owner>/<name>'})"
        )
    if len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
        revision = urllib.parse.unquote(parts[3])
    if len(parts) < 2:
        raise StepError(f"{what}: expected <owner>/<name>, got {raw!r}")
    return f"{parts[0]}/{parts[1]}", revision


def hf_api(token: str):
    from huggingface_hub import HfApi

    return HfApi(token=token or None)




def hf_read_json_file(api, repo_id: str, repo_type: str, path_in_repo: str, revision: str, token: str) -> dict | None:
    """Download a small JSON file from a Hugging Face repo revision."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        local = hf_hub_download(
            repo_id=repo_id,
            repo_type=repo_type,
            filename=path_in_repo,
            revision=revision,
            token=token or None,
        )
    except EntryNotFoundError:
        return None
    except Exception as exc:
        log(f"  could not read {path_in_repo} @ {revision[:8]}: {exc}")
        return None
    try:
        return json.loads(Path(local).read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def current_run_manifest_from_args(args) -> tuple[dict | None, str | None]:
    path = (getattr(args, "run_manifest_json", None) or "").strip()
    digest = (getattr(args, "run_manifest_digest", None) or "").strip()
    if path:
        manifest = parse_json_object(Path(path).read_text(encoding="utf-8"), "run_manifest_json")
        return manifest, str(manifest.get("digest") or manifest_digest(manifest))
    if digest:
        return None, digest
    return None, None

def hf_version_tags(api, repo_id: str, repo_type: str) -> dict[int, str]:
    """Map version number -> commit sha for every tag named v<N>. Empty if the repo does not exist."""
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        refs = api.list_repo_refs(repo_id, repo_type=repo_type)
    except RepositoryNotFoundError:
        return {}
    tags = {}
    for tag in refs.tags:
        m = re.fullmatch(r"v(\d+)", tag.name)
        if m:
            tags[int(m.group(1))] = tag.target_commit
    return tags


def hf_tag_commit(api, repo_id: str, repo_type: str, version: int) -> str:
    """Commit sha that the tag v<N> points at.

    For a tag created with a message, hf_version_tags holds the id of the tag object, which is
    not the commit the files were uploaded as. Resolving the tag by name always gives the commit,
    so this is what gets passed on and compared between runs.
    """
    return api.repo_info(repo_id, repo_type=repo_type, revision=f"v{version}").sha


def hf_check_token(label: str, token: str, repo_id: str, repo_type: str) -> None:
    api = hf_api(token)
    try:
        who = api.whoami()
    except Exception as exc:
        raise StepError(f"{label}: Hugging Face token was rejected ({exc})") from exc
    role = ((who.get("auth") or {}).get("accessToken") or {}).get("role")
    log(f"  {label}: token belongs to '{who.get('name')}' (role: {role or 'unknown'})")
    if role == "read":
        raise StepError(f"{label}: the Hugging Face token is read-only; a token with write access is required")
    if api.repo_exists(repo_id, repo_type=repo_type):
        log(f"  {label}: {repo_type} repo {repo_id} exists")
    else:
        log(f"  {label}: {repo_type} repo {repo_id} does not exist yet (or is not visible to this token); it will be created")


# --------------------------------------------------------------------------- #
# SSH helpers (GPU server)
# --------------------------------------------------------------------------- #


class SshTarget:
    def __init__(self, user: str, host: str, port: int, path: str):
        self.user, self.host, self.port, self.path = user, host, port, path

    def __str__(self) -> str:
        return f"{self.user}@{self.host}:{self.port}"


def parse_ssh_url(url: str, what: str) -> SshTarget:
    raw = (url or "").strip()
    if not raw:
        raise StepError(f"{what} is empty")
    if "://" not in raw:
        raw = "ssh://" + raw
    try:
        u = urllib.parse.urlsplit(raw)
        port = u.port or 22
    except ValueError as exc:
        raise StepError(f"{what}: cannot parse URL ({exc}); expected ssh://user@host[:port]/path") from exc
    if u.scheme != "ssh":
        raise StepError(f"{what}: only ssh:// URLs are supported, got {u.scheme}://")
    if u.password:
        raise StepError(f"{what}: do not put the password in the URL; use gpu_server.password in credentials.yaml")
    if not u.hostname or not u.username:
        raise StepError(f"{what}: expected ssh://user@host[:port]/path")
    return SshTarget(u.username, u.hostname, port, urllib.parse.unquote(u.path))


def load_private_key(text: str, passphrase: str, what: str):
    import paramiko

    if "\\n" in text and "\n" not in text:  # key pasted on one line with literal \n
        text = text.replace("\\n", "\n")
    text = text.strip() + "\n"
    errors = []
    for name in ("Ed25519Key", "ECDSAKey", "RSAKey"):
        cls = getattr(paramiko, name, None)
        if cls is None:
            continue
        try:
            return cls.from_private_key(io.StringIO(text), password=passphrase or None)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    raise StepError(f"{what}: could not load the SSH private key ({'; '.join(errors)})")


class Remote:
    """SSH/SFTP session to the GPU server, optionally through a jump (bastion) host."""

    _warned_unverified = False

    def __init__(self, url: str, jump_url: str = ""):
        self.target = parse_ssh_url(url, "gpu_server.url")
        self.jump = parse_ssh_url(jump_url, "gpu_server.jump_url") if (jump_url or "").strip() else None
        self._client = None
        self._jump_client = None
        self._sftp = None
        self._base_dir = None

    def __enter__(self) -> "Remote":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @staticmethod
    def connection_errors() -> tuple:
        import paramiko

        return (paramiko.SSHException, OSError, EOFError)

    def _open(self, target: SshTarget, prefix: str, what: str, sock=None):
        import paramiko

        key_text = env(f"{prefix}_PRIVATE_KEY")
        password = env(f"{prefix}_PASSWORD")
        passphrase = env(f"{prefix}_KEY_PASSPHRASE")
        if prefix == "GPU_JUMP" and not key_text and not password:
            # The jump host commonly shares the GPU server's key.
            key_text, passphrase = env("GPU_SSH_PRIVATE_KEY"), env("GPU_SSH_KEY_PASSPHRASE")
        if not key_text and not password:
            raise StepError(f"{what}: no SSH private key or password in the credentials secret ({prefix}_PRIVATE_KEY / {prefix}_PASSWORD)")
        pkey = load_private_key(key_text, passphrase, what) if key_text else None

        client = paramiko.SSHClient()
        known_hosts = env("GPU_SSH_KNOWN_HOSTS")
        if known_hosts:
            with tempfile.NamedTemporaryFile("w", suffix=".known_hosts", delete=False) as f:
                f.write(known_hosts.strip() + "\n")
            try:
                client.load_host_keys(f.name)
            finally:
                os.unlink(f.name)
            client.set_missing_host_key_policy(paramiko.RejectPolicy())
        else:
            if not Remote._warned_unverified:
                Remote._warned_unverified = True
                log("  WARNING: gpu_server.known_hosts is empty, so SSH host keys are not verified")
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                hostname=target.host,
                port=target.port,
                username=target.user,
                pkey=pkey,
                password=password or None,
                sock=sock,
                timeout=20,
                banner_timeout=30,
                auth_timeout=30,
                allow_agent=False,
                look_for_keys=False,
            )
        except paramiko.AuthenticationException as exc:
            raise StepError(f"{what}: SSH authentication failed for {target} ({exc})") from exc
        except paramiko.BadHostKeyException as exc:
            raise StepError(f"{what}: host key of {target.host} does not match gpu_server.known_hosts ({exc})") from exc
        except paramiko.SSHException as exc:
            if "not found in known_hosts" in str(exc):
                raise StepError(f"{what}: {target.host} is not listed in gpu_server.known_hosts") from exc
            raise
        client.get_transport().set_keepalive(30)
        return client

    def connect(self) -> None:
        self.close()
        sock = None
        if self.jump:
            self._jump_client = self._open(self.jump, "GPU_JUMP", "jump host")
            sock = self._jump_client.get_transport().open_channel(
                "direct-tcpip", (self.target.host, self.target.port), ("127.0.0.1", 0), timeout=20
            )
        self._client = self._open(self.target, "GPU_SSH", "GPU server", sock=sock)

    def connect_with_retry(self, attempts: int = 4) -> None:
        for attempt in range(1, attempts + 1):
            try:
                self.connect()
                return
            except StepError:
                raise
            except self.connection_errors() as exc:
                if attempt == attempts:
                    via = f" via {self.jump}" if self.jump else ""
                    raise StepError(f"cannot connect to GPU server {self.target}{via}: {exc}") from exc
                log(f"  SSH connect attempt {attempt} failed ({exc}); retrying")
                time.sleep(5 * attempt)

    def ensure_connected(self) -> None:
        transport = self._client.get_transport() if self._client is not None else None
        if transport is None or not transport.is_active():
            self.connect()
            log("\n[pipeline] SSH connection was lost; reconnected")

    def close(self) -> None:
        for obj in (self._sftp, self._client, self._jump_client):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self._sftp = self._client = self._jump_client = None

    def run(self, command: str, check: bool = True, timeout: float | None = 300) -> tuple[int, str, str]:
        _, stdout, stderr = self._client.exec_command("bash -c " + q(command), timeout=timeout)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        rc = stdout.channel.recv_exit_status()
        if check and rc != 0:
            raise StepError(f"remote command failed (exit {rc}): {command}\n{(err or out).strip()}")
        return rc, out, err

    @property
    def sftp(self):
        if self._sftp is None:
            self._sftp = self._client.open_sftp()
        return self._sftp

    @property
    def base_dir(self) -> str:
        """Working folder on the GPU server, taken from the path of the ssh:// URL."""
        if self._base_dir is None:
            home = self.run('printf %s "$HOME"')[1].strip()
            path = self.target.path
            if path in ("", "/"):
                base = f"{home}/{PIPELINE_NAME}"
            elif path == "/~" or path.startswith("/~/"):
                base = home + path[2:]
            else:
                base = path
            self._base_dir = base.rstrip("/") or "/"
        return self._base_dir

    def read_text(self, path: str) -> str | None:
        try:
            with self.sftp.open(path, "rb") as f:
                return f.read().decode("utf-8", "replace")
        except FileNotFoundError:
            return None

    def write_text(self, path: str, text: str) -> None:
        with self.sftp.open(path, "wb") as f:
            f.write(text.encode("utf-8"))


def open_remote(url: str, jump_url: str) -> Remote:
    remote = Remote(url, jump_url)
    remote.connect_with_retry()
    return remote


def remote_layout(remote: Remote, project: str, version: int) -> dict[str, str]:
    base = remote.base_dir
    run_dir = f"{base}/{project}/runs/v{version}"
    return {
        "base": base,
        "datasets": f"{base}/{project}/datasets",
        "dataset": f"{base}/{project}/datasets/v{version}",
        "run": run_dir,
        "state": f"{run_dir}/pipeline",
    }


# --------------------------------------------------------------------------- #
# Step: preflight
# --------------------------------------------------------------------------- #


def cmd_preflight(a) -> None:
    project = clean_project(a.project)
    train_params = parse_json_object(a.train_params, "train_params")
    parse_json_object(a.augment_params, "augment_params")
    dataset_repo, _ = parse_hf_repo(a.hf_dataset_repo, "dataset", "hf_dataset.url")
    model_repo, _ = parse_hf_repo(a.hf_model_repo, "model", "hf_model.url")
    if not (a.label_source or "").strip():
        raise StepError("label_source.url is empty")

    log("[1/3] Hugging Face")
    hf_check_token("dataset", need_env("HF_DATASET_TOKEN", "Hugging Face dataset token"), dataset_repo, "dataset")
    model_token = need_env("HF_MODEL_TOKEN", "Hugging Face model token")
    hf_check_token("model", model_token, model_repo, "model")

    log("[2/3] Version")
    tags = hf_version_tags(hf_api(model_token), model_repo, "model")
    if a.version > 0:
        version = a.version
        if version in tags:
            log(f"  WARNING: model repo {model_repo} already has v{version}; publish will skip or fail if inputs differ")
    else:
        version = max(tags, default=0) + 1
    log(f"  existing model versions: {', '.join(f'v{n}' for n in sorted(tags)) or '(none)'}")
    log(f"  this run: v{version}")

    log("[3/3] GPU server")
    with open_remote(a.gpu_server, a.gpu_jump) as remote:
        base = remote.base_dir
        log(f"  connected: {remote.target}" + (f" via {remote.jump}" if remote.jump else ""))
        log(f"  host: {remote.run('hostname; uname -sm')[1].strip().replace(chr(10), ' / ')}")
        remote.run(f"mkdir -p {q(base)} && touch {q(base)}/.ylp-write-test && rm -f {q(base)}/.ylp-write-test")
        log(f"  work dir: {base}")
        log(f"  disk: {remote.run(f'df -h {q(base)} | tail -1')[1].strip()}")
        rc, out, _ = remote.run(f"command -v {q(a.python_bin)} && {q(a.python_bin)} --version 2>&1", check=False)
        if rc != 0:
            raise StepError(f"{a.python_bin} was not found on the GPU server; set gpu_server.python_bin")
        log(f"  python: {out.strip().replace(chr(10), ' / ')}")
        rc, out, _ = remote.run(
            "nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader", check=False
        )
        if rc == 0:
            for line in out.strip().splitlines():
                log(f"  gpu: {line.strip()}")
        elif str(train_params.get("device", "")).strip().lower() == "cpu":
            log("  gpu: nvidia-smi not available (device=cpu, continuing)")
        else:
            raise StepError("nvidia-smi failed on the GPU server; no usable NVIDIA GPU (set device: cpu to train without one)")
        state, other = probe_training(remote, remote_layout(remote, project, version)["state"])
        if state == "running":
            raise StepError(f"a training for {project}/v{version} is already running on the GPU server (pipeline run {other or 'unknown'})")

    write_output(a.out_version, str(version))
    log(f"preflight OK -> version v{version}")


# --------------------------------------------------------------------------- #
# Step: ingest (label URL -> validated YOLO dataset -> Hugging Face dataset repo)
# --------------------------------------------------------------------------- #


class _AuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Keep the auth header on same-origin redirects only (never leak it to another host)."""

    def __init__(self, origin: tuple[str, str], auth_header):
        self.origin, self.auth_header = origin, auth_header

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        target = urllib.parse.urlsplit(newurl)
        if new is not None and self.auth_header and (target.scheme, target.hostname) == self.origin:
            new.add_unredirected_header(*self.auth_header)
        return new


def http_download(url: str, auth: str, token: str, username: str, dest: Path) -> None:
    scheme = (auth or "none").strip()
    kind = scheme.lower()
    auth_header = None
    if kind not in ("none", "bearer", "basic") and not kind.startswith(("header:", "query:")):
        raise StepError(f"label_source.auth: unknown scheme {scheme!r} (use none, bearer, basic, header:<Name>, query:<param>)")
    if token and kind == "bearer":
        auth_header = ("Authorization", f"Bearer {token}")
    elif token and kind == "basic":
        auth_header = ("Authorization", "Basic " + base64.b64encode(f"{username}:{token}".encode()).decode())
    elif token and kind.startswith("header:"):
        auth_header = (scheme.split(":", 1)[1].strip(), token)
    elif token and kind.startswith("query:"):
        u = urllib.parse.urlsplit(url)
        query = urllib.parse.parse_qsl(u.query, keep_blank_values=True) + [(scheme.split(":", 1)[1].strip(), token)]
        url = urllib.parse.urlunsplit(u._replace(query=urllib.parse.urlencode(query)))
    elif kind != "none" and not token:
        log("  no label source token in the credentials secret; downloading without authentication")

    u = urllib.parse.urlsplit(url)
    request = urllib.request.Request(url, headers={"User-Agent": f"{PIPELINE_NAME}/1.0"})
    if auth_header:
        request.add_unredirected_header(*auth_header)
    opener = urllib.request.build_opener(_AuthRedirectHandler((u.scheme, u.hostname), auth_header))
    try:
        with opener.open(request, timeout=120) as response, dest.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done, last = 0, time.time()
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if time.time() - last > 10:
                    last = time.time()
                    log(f"  downloaded {human_size(done)}" + (f" / {human_size(total)}" if total else ""))
            log(f"  downloaded {human_size(done)} ({response.headers.get('Content-Type', 'unknown type')})")
    except urllib.error.HTTPError as exc:
        hint = " - check label_source token / auth scheme" if exc.code in (401, 403) else ""
        raise StepError(f"label source returned HTTP {exc.code} {exc.reason}{hint}") from exc
    except urllib.error.URLError as exc:
        raise StepError(f"cannot reach label source {strip_url_secrets(url)}: {exc.reason}") from exc


def extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with archive.open("rb") as f:
        head = f.read(8)
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if not (root / member).resolve().is_relative_to(root):
                    raise StepError(f"archive contains an unsafe path: {member}")
            zf.extractall(root)
        return
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r:*") as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(root, filter="data")
            else:
                for member in tf.getmembers():
                    if member.islnk() or member.issym() or not (root / member.name).resolve().is_relative_to(root):
                        raise StepError(f"archive contains an unsafe entry: {member.name}")
                tf.extractall(root)
        return
    preview = head.decode("latin-1").strip()
    raise StepError(
        "the label source did not return a zip/tar archive "
        f"(starts with {preview!r}). If it is a web page, the URL or token is probably wrong."
    )


def fetch_label_source(url: str, auth: str, work: Path) -> Path:
    """Download the labelled data into a folder and return that folder."""
    token, username = env("LABEL_SOURCE_TOKEN"), env("LABEL_SOURCE_USERNAME")
    target = work / "source"
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if url.startswith("hf://") or host in HF_HOSTS:
        from huggingface_hub import snapshot_download

        repo_id, revision = parse_hf_repo(url, "dataset", "label_source.url")
        log(f"  Hugging Face dataset {repo_id}" + (f" @ {revision}" if revision else ""))
        snapshot_download(repo_id, repo_type="dataset", revision=revision, local_dir=str(target), token=token or None)
        shutil.rmtree(target / ".cache", ignore_errors=True)
        return target
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise StepError("label_source.url must be an http(s) archive URL or a Hugging Face dataset URL")
    archive = work / "source.archive"
    log(f"  GET {strip_url_secrets(url)}")
    http_download(url, auth, token, username, archive)
    extract_archive(archive, target)
    archive.unlink()
    return target


def find_dataset_root(folder: Path) -> tuple[Path, Path]:
    """Locate the shallowest data.yaml; returns (dataset root, data.yaml path)."""
    found = [p for name in DATA_YAML_NAMES for p in folder.rglob(name) if not (set(p.parts) & JUNK_DIRS)]
    if not found:
        top = sorted(p.name for p in folder.iterdir())[:20]
        raise StepError(f"no data.yaml found in the label source (top-level entries: {top})")
    found.sort(key=lambda p: (len(p.relative_to(folder).parts), DATA_YAML_NAMES.index(p.name), str(p)))
    return found[0].parent, found[0]


def remove_junk(root: Path) -> None:
    for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and path.name in JUNK_DIRS:
            shutil.rmtree(path)
        elif path.is_file() and (path.name in JUNK_FILES or path.suffix == ".cache"):
            path.unlink()


def resolve_split_dir(root: Path, bases: list[Path], key: str, value) -> Path | None:
    """Find the image folder a data.yaml split entry points to, tolerating Roboflow-style '../train/images'."""
    candidates: list[Path] = []
    if isinstance(value, str) and value.strip():
        text = value.strip().replace("\\", "/")
        if text.lower().endswith(".txt"):
            raise StepError(f"data.yaml '{key}: {value}' is an image list file; only image folders are supported")
        stripped = text
        while stripped.startswith(("../", "./")):
            stripped = stripped.split("/", 1)[1]
        parts = [p for p in stripped.split("/") if p]
        for base in bases:
            if not text.startswith("/"):
                candidates.append(base / text)
            candidates.append(base / stripped.lstrip("/"))
            for n in (2, 1):  # absolute path from the labelling machine: keep only its tail
                if len(parts) >= n:
                    candidates.append(base.joinpath(*parts[-n:]))
    elif value is not None and not isinstance(value, str):
        raise StepError(f"data.yaml '{key}' must be a single folder path, got {value!r}")
    candidates += [root / rel for rel in SPLIT_FALLBACKS[key]]
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_dir() and resolved != root and resolved.is_relative_to(root):
            return resolved
    return None


def label_path_for(image: Path) -> Path:
    """Same rule as ultralytics: swap the last /images/ for /labels/ and use a .txt suffix."""
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    return Path(sb.join(str(image).rsplit(sa, 1))).with_suffix(".txt")


def audit_split(root: Path, image_dir: Path, class_count: int, class_counts: Counter, issues: list[str]) -> dict:
    images = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    labeled = background = 0
    for image in images:
        label = label_path_for(image)
        rel = label.relative_to(root) if label.is_relative_to(root) else label
        lines = []
        if label.is_file():
            lines = [ln for ln in label.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        if not lines:
            background += 1
            continue
        labeled += 1
        for number, line in enumerate(lines, 1):
            parts = line.split()
            try:
                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                issues.append(f"{rel}:{number}: not numeric")
                continue
            if len(coords) < 4:
                issues.append(f"{rel}:{number}: expected 'class x y w h', got {len(parts)} values")
            elif not 0 <= class_id < class_count:
                issues.append(f"{rel}:{number}: class id {class_id} is outside 0..{class_count - 1}")
            elif any(c < 0 or c > 1 for c in coords):
                issues.append(f"{rel}:{number}: coordinates are not normalized to 0..1")
            else:
                class_counts[class_id] += 1
    return {
        "path": image_dir.relative_to(root).as_posix(),
        "images": len(images),
        "labeled_images": labeled,
        "background_images": background,
    }


def prepare_dataset(source: Path, version: int, source_url: str) -> tuple[Path, dict]:
    """Validate a YOLO dataset folder, normalize data.yaml and write manifest.json. Returns (root, manifest)."""
    import yaml

    root, yaml_path = find_dataset_root(source)
    root = root.resolve()
    remove_junk(root)
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise StepError(f"{yaml_path.name} is not a YAML mapping")

    names = data.get("names")
    if isinstance(names, dict):
        try:
            names = [names[k] for k in sorted(names, key=int)] if sorted(int(k) for k in names) == list(range(len(names))) else None
        except (TypeError, ValueError):
            names = None
    if not isinstance(names, list) or not names:
        raise StepError("data.yaml must define 'names' as a list (or a 0..N-1 mapping) of class names")
    names = [str(n) for n in names]
    if data.get("nc") not in (None, len(names)):
        raise StepError(f"data.yaml nc={data.get('nc')} does not match the {len(names)} class names")

    bases = [root]
    if isinstance(data.get("path"), str) and (root / data["path"]).resolve().is_dir():
        bases.insert(0, (root / data["path"]).resolve())
    splits, class_counts, issues = {}, Counter(), []
    for key in ("train", "val", "test"):
        split_dir = resolve_split_dir(root, bases, key, data.get(key))
        if split_dir is not None:
            splits[key] = audit_split(root, split_dir, len(names), class_counts, issues)
    for key in ("train", "val"):
        if splits.get(key, {}).get("images", 0) == 0:
            raise StepError(f"the dataset has no '{key}' images (data.yaml {key}: {data.get(key)!r}); train and val splits are required")
    if splits.get("test", {}).get("images") == 0:
        del splits["test"]
    if issues:
        shown = "\n".join(f"  {line}" for line in issues[:20])
        more = f"\n  ... and {len(issues) - 20} more" if len(issues) > 20 else ""
        raise StepError(f"{len(issues)} invalid label line(s) found; fix the labels and re-run:\n{shown}{more}")

    normalized = {k: v for k, v in data.items() if k not in ("path", "train", "val", "test", "nc", "names")}
    normalized.update({key: info["path"] for key, info in splits.items()})
    normalized.update({"nc": len(names), "names": names})
    if yaml_path.name != "data.yaml":
        yaml_path.unlink()
    (root / "data.yaml").write_text(yaml.safe_dump(normalized, sort_keys=False, allow_unicode=True), encoding="utf-8")

    manifest = {
        "pipeline": PIPELINE_NAME,
        "version": f"v{version}",
        "format": "yolo_ultralytics",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": strip_url_secrets(source_url),
        "image_count": sum(s["images"] for s in splits.values()),
        "label_instance_count": sum(class_counts.values()),
        "splits": splits,
        "nc": len(names),
        "names": names,
        "class_counts": {names[i]: class_counts.get(i, 0) for i in range(len(names))},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return root, manifest


def dataset_card(repo_id: str, manifest: dict) -> str:
    split_rows = "\n".join(f"| {k} | {v['images']} |" for k, v in manifest["splits"].items())
    class_rows = "\n".join(
        f"| `{i}` | `{name}` | {manifest['class_counts'][name]} |" for i, name in enumerate(manifest["names"])
    )
    return f"""---
task_categories:
  - object-detection
tags:
  - object-detection
  - yolo
  - ultralytics
---

# {repo_id.split('/')[-1]}

YOLO-format object detection dataset, published by the `{PIPELINE_NAME}` pipeline.
Every pipeline run is tagged (`v1`, `v2`, ...); `manifest.json` holds the statistics of the current revision.

## Layout

`data.yaml` lists the split folders (relative to the dataset root). Labels are YOLO normalized
(`class x_center y_center width height`) and sit next to the images (`.../images/` -> `.../labels/`).

## Summary

| Split | Images |
|-------|--------|
{split_rows}
| **total** | **{manifest['image_count']}** |

| ID | Class | Instances |
|----|-------|-----------|
{class_rows}

## Train with Ultralytics

```bash
yolo detect train data=data.yaml model=yolo11n.pt
```
"""


def cmd_ingest(a) -> None:
    version = int(a.version)
    repo_id, _ = parse_hf_repo(a.hf_dataset_repo, "dataset", "hf_dataset.url")
    token = need_env("HF_DATASET_TOKEN", "Hugging Face dataset token")
    api = hf_api(token)
    current_manifest, current_digest = current_run_manifest_from_args(a)
    tags = hf_version_tags(api, repo_id, "dataset")
    if version in tags:
        revision = hf_tag_commit(api, repo_id, "dataset", version)
        stored = hf_read_json_file(api, repo_id, "dataset", "ylp/run_manifest.json", revision, token)
        if stored and current_digest:
            current_compare = current_manifest or {"digest": current_digest, "schema": stored.get("schema", 1)}
            if not manifests_match(stored, current_compare):
                raise StepError(
                    f"dataset v{version} exists in {repo_id} with different inputs "
                    f"(stored {stored.get('digest', '?')[:12]}… vs current {current_digest[:12]}…)"
                )
            log(f"[ingest] skip ingest: dataset v{version} already published with matching manifest")
            summary = hf_read_json_file(api, repo_id, "dataset", "ylp/dataset_summary.json", revision, token)
            if not summary:
                summary = {
                    "image_count": stored.get("training", {}).get("image_count"),
                    "skipped": True,
                    "version": version,
                }
            out_rev = getattr(a, "out_revision", None) or getattr(a, "dataset_revision_out", None)
            out_sum = getattr(a, "out_summary", None) or getattr(a, "dataset_summary_out", None)
            write_output(out_rev, revision)
            write_output(out_sum, json.dumps(summary))
            log(f"ingest OK (skipped) -> https://huggingface.co/datasets/{repo_id}/tree/{revision}")
            return
        if stored and not current_digest:
            raise StepError(
                f"dataset v{version} already exists in {repo_id}; pass --run-manifest-json or --run-manifest-digest to compare"
            )
        if not stored:
            log(
                f"WARNING: dataset v{version} exists without ylp/run_manifest.json; "
                "skipping ingest (cannot verify label/training inputs match)"
            )
            out_rev = getattr(a, "out_revision", None) or getattr(a, "dataset_revision_out", None)
            out_sum = getattr(a, "out_summary", None) or getattr(a, "dataset_summary_out", None)
            write_output(out_rev, revision)
            write_output(out_sum, json.dumps({"skipped": True, "version": version}))
            log(f"ingest OK (skipped) -> https://huggingface.co/datasets/{repo_id}/tree/{revision}")
            return

    work = Path(tempfile.mkdtemp(prefix="ylp-ingest-"))
    try:
        log("[1/3] Download labelled data")
        source_url = (getattr(a, "source_url", None) or getattr(a, "label_source", "") or "").strip()
        source_auth = getattr(a, "auth", None) or getattr(a, "label_source_auth", "bearer")
        source = fetch_label_source(source_url, source_auth, work)

        log("[2/3] Validate YOLO dataset")
        root, manifest = prepare_dataset(source, version, (getattr(a, 'source_url', None) or getattr(a, 'label_source', '') or '').strip())
        for key, info in manifest["splits"].items():
            log(f"  {key}: {info['images']} images ({info['labeled_images']} labelled, {info['background_images']} background) in {info['path']}/")
        log(f"  classes ({manifest['nc']}): {manifest['class_counts']}")

        log(f"[3/3] Upload to Hugging Face dataset repo {repo_id}")
        api.create_repo(repo_id, repo_type="dataset", private=as_bool(a.private), exist_ok=True)
        manifest_path = (getattr(a, "run_manifest_json", None) or "").strip()
        if manifest_path:
            ylp = root / "ylp"
            ylp.mkdir(exist_ok=True)
            manifest_obj = parse_json_object(Path(manifest_path).read_text(encoding="utf-8"), "run_manifest_json")
            (ylp / "run_manifest.json").write_text(json.dumps(manifest_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            summary_obj = {k: manifest[k] for k in ("image_count", "label_instance_count", "splits", "class_counts") if k in manifest}
            (ylp / "dataset_summary.json").write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        if not (root / "README.md").is_file() and not api.file_exists(repo_id, "README.md", repo_type="dataset"):
            (root / "README.md").write_text(dataset_card(repo_id, manifest), encoding="utf-8")
            log("  no dataset card yet: generated README.md")
        # Mirror the data folders: files that left the labelled set are removed from the repo as well.
        data_dirs = set()
        for info in manifest["splits"].values():
            image_dir = root / info["path"]
            for folder in (image_dir, label_path_for(image_dir / "x").parent):
                data_dirs.add(folder.relative_to(root).parts[0])
        data_dirs = sorted(data_dirs)
        commit = api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(root),
            commit_message=f"v{version}: {manifest['image_count']} images from {PIPELINE_NAME}",
            delete_patterns=[f"{d}/*" for d in data_dirs],
        )
        revision = getattr(commit, "oid", None) or api.repo_info(repo_id, repo_type="dataset").sha
        tag = f"v{version}"
        if version not in hf_version_tags(api, repo_id, "dataset"):
            api.create_tag(repo_id, repo_type="dataset", tag=tag, revision=revision, tag_message=f"{PIPELINE_NAME} {tag}")
            log(f"  tagged {tag}")
        else:
            existing = hf_tag_commit(api, repo_id, "dataset", version)
            if existing != revision:
                log(f"  WARNING: dataset tag {tag} already exists at {existing[:8]} and was left untouched; this run uses commit {revision[:8]}")
        log(f"  dataset revision: {revision}")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    write_output(a.out_revision, revision)
    write_output(a.out_summary, json.dumps({k: manifest[k] for k in ("image_count", "label_instance_count", "splits", "class_counts")}))
    log(f"ingest OK -> https://huggingface.co/datasets/{repo_id}/tree/{revision}")


# --------------------------------------------------------------------------- #
# Step: sync (Hugging Face dataset repo @ revision -> GPU server)
# --------------------------------------------------------------------------- #


def cmd_sync(a) -> None:
    from huggingface_hub import snapshot_download

    project, version = clean_project(a.project), int(a.version)
    repo_id, _ = parse_hf_repo(a.hf_dataset_repo, "dataset", "hf_dataset.url")
    token = need_env("HF_DATASET_TOKEN", "Hugging Face dataset token")
    work = Path(tempfile.mkdtemp(prefix="ylp-sync-"))
    try:
        log(f"[1/2] Download {repo_id} @ {a.revision[:8]} from Hugging Face")
        local = work / "dataset"
        snapshot_download(repo_id, repo_type="dataset", revision=a.revision, local_dir=str(local), token=token)
        shutil.rmtree(local / ".cache", ignore_errors=True)
        if not (local / "data.yaml").is_file():
            raise StepError(f"{repo_id}@{a.revision[:8]} has no data.yaml")
        files = [p for p in local.rglob("*") if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        log(f"  {len(files)} files, {human_size(total)}")

        with open_remote(a.gpu_server, a.gpu_jump) as remote:
            layout = remote_layout(remote, project, version)
            dest, incoming = layout["dataset"], f"{layout['dataset']}.incoming"
            archive = f"{layout['datasets']}/.v{version}.tar"
            log(f"[2/2] Upload to GPU server {remote.target}:{dest}")
            remote.run(f"mkdir -p {q(layout['datasets'])} && rm -rf {q(incoming)} {q(archive)}")
            sent, last = 0, time.time()
            with remote.sftp.open(archive, "wb") as handle:
                handle.set_pipelined(True)
                with tarfile.open(fileobj=handle, mode="w|") as tar:
                    for path in sorted(files):
                        tar.add(str(path), arcname=path.relative_to(local).as_posix())
                        sent += path.stat().st_size
                        if time.time() - last > 10:
                            last = time.time()
                            log(f"  sent {human_size(sent)} / {human_size(total)}")
            remote.run(
                f"set -e; mkdir -p {q(incoming)}; tar -xf {q(archive)} -C {q(incoming)}; rm -f {q(archive)}; "
                f"rm -rf {q(dest)}; mv {q(incoming)} {q(dest)}; test -f {q(dest)}/data.yaml",
                timeout=3600,
            )
            count = int(remote.run(f"find {q(dest)} -type f | wc -l")[1].strip())
            if count != len(files):
                raise StepError(f"GPU server has {count} files after upload but {len(files)} were sent")
            log(f"  {count} files in place")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    write_output(a.out_dataset_dir, dest)
    log(f"sync OK -> {dest}")


# --------------------------------------------------------------------------- #
# Step: train (run on the GPU server, follow until it ends)
# --------------------------------------------------------------------------- #

_TERMINATED = False


def _on_terminate(signum, frame) -> None:
    global _TERMINATED
    _TERMINATED = True


def probe_training(remote: Remote, state_dir: str) -> tuple[str, str]:
    """Return (state, run_id): state is 'none', 'running', 'dead' or 'done <exit code>'."""
    out = remote.run(
        "if ! cd " + q(state_dir) + " 2>/dev/null; then echo none; exit 0; fi; "
        'if [ -f exit_code ]; then echo "done $(cat exit_code)"; '
        'elif [ -f pid ] && kill -0 "$(cat pid)" 2>/dev/null; then echo running; '
        "elif [ -f pid ]; then echo dead; else echo none; fi; "
        "cat run_id 2>/dev/null || true"
    )[1].splitlines()
    return (out[0].strip() if out else "none"), (out[1].strip() if len(out) > 1 else "")


def stop_training(remote: Remote, state_dir: str) -> None:
    remote.run(f'pid=$(cat {q(state_dir)}/pid 2>/dev/null) && kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null', check=False)


def start_training(remote: Remote, a, layout: dict, project: str, version: int, params: dict, run_id: str) -> None:
    state, base = layout["state"], layout["base"]
    remote.run(f"mkdir -p {q(state)} && cd {q(state)} && rm -f exit_code pid console.log metrics.json train.log")
    for name in ("train.py", "setup_env.sh"):
        remote.sftp.put(str(RESOURCE_DIR / name), f"{state}/{name}")
    remote.write_text(f"{state}/params.json", json.dumps(params, ensure_ascii=False, indent=2))
    remote.write_text(f"{state}/run_id", run_id + "\n")
    run_sh = "\n".join(
        [
            "#!/usr/bin/env bash",
            f"# generated by {PIPELINE_NAME} for {project}/v{version}",
            "set -uo pipefail",
            f"STATE={q(state)}",
            'cd "$STATE" || exit 92',
            'echo "$$" > "$STATE/pid"',
            # Absolute paths: the working directory changes before training starts.
            'finish() { echo "$1" > "$STATE/exit_code.tmp" && mv "$STATE/exit_code.tmp" "$STATE/exit_code"; exit "$1"; }',
            "trap 'finish 143' TERM INT",
            f"export PYTHON_BIN={q(a.python_bin)} ULTRALYTICS_VERSION={q(a.ultralytics_version)} VENV_DIR={q(base + '/.venv')}",
            "source ./setup_env.sh || finish 90",
            f"mkdir -p {q(base + '/weights')} && cd {q(base + '/weights')} || finish 91",
            f'"$YLP_PYTHON" -u {q(state + "/train.py")} --project {q(project)} --version {version} '
            f"--base_dir {q(base)} --params {q(state + '/params.json')} --log_path {q(state)}",
            'finish "$?"',
            "",
        ]
    )
    remote.write_text(f"{state}/run.sh", run_sh)
    remote.run(
        f"cd {q(state)} && if command -v setsid >/dev/null 2>&1; then "
        "setsid nohup bash run.sh > console.log 2>&1 < /dev/null & else "
        "nohup bash run.sh > console.log 2>&1 < /dev/null & fi; "
        "for i in 1 2 3 4 5 6 7 8 9 10; do [ -f pid ] && exit 0; sleep 1; done; echo 'run.sh did not start' >&2; exit 1"
    )


def stream_log(remote: Remote, path: str, offset: int) -> int:
    try:
        with remote.sftp.open(path, "rb") as f:
            f.seek(offset)
            while True:
                chunk = f.read(1 << 18)
                if not chunk:
                    return offset
                offset += len(chunk)
                text = chunk.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
                sys.stdout.write(ANSI_ESCAPE.sub("", text))
                sys.stdout.flush()
    except FileNotFoundError:
        return offset


def follow_training(remote: Remote, state_dir: str, deadline: float, poll: float) -> int:
    """Stream console.log until the remote training ends; returns its exit code."""
    console = f"{state_dir}/console.log"
    offset, dead_seen, last_ok = 0, 0, time.time()
    while True:
        try:
            remote.ensure_connected()
            offset = stream_log(remote, console, offset)
            state, _ = probe_training(remote, state_dir)
            if state.startswith("done"):
                stream_log(remote, console, offset)
                return int(state.split()[1])
            last_ok = time.time()
        except StepError:
            raise
        except remote.connection_errors() as exc:
            outage = time.time() - last_ok
            if outage > MAX_SSH_OUTAGE_SECONDS:
                raise StepError(f"lost the SSH connection to the GPU server for {int(outage)}s ({exc}); the training may still be running there") from exc
            log(f"\n[pipeline] SSH connection problem ({exc}); will reconnect")
            remote.close()
            time.sleep(min(poll, 15))
            continue
        dead_seen = dead_seen + 1 if state in ("dead", "none") else 0
        if dead_seen >= 2:
            raise StepError("the training process on the GPU server disappeared without an exit code (killed, out of memory or reboot?)")
        if time.time() > deadline:
            stop_training(remote, state_dir)
            raise StepError("training exceeded gpu_server.timeout_hours and was stopped")
        wake = time.time() + poll
        while time.time() < wake and not _TERMINATED:
            time.sleep(min(1.0, poll))
        if _TERMINATED:
            stop_training(remote, state_dir)
            raise StepError("this step was terminated; the training on the GPU server was stopped")


def cmd_train(a) -> None:
    project, version = clean_project(a.project), int(a.version)
    run_id = clean_run_id(a.run_id)
    train_kwargs = {**parse_json_object(a.train_params, "train_params"), **parse_json_object(a.augment_params, "augment_params")}
    for key in sorted(RESERVED_TRAIN_KEYS & set(train_kwargs)):
        log(f"  ignoring '{key}' in training parameters (set by the pipeline)")
        del train_kwargs[key]
    params = {"model": a.base_model.strip() or "yolo11n.pt", "train": train_kwargs}
    deadline = time.time() + float(a.timeout_hours) * 3600
    signal.signal(signal.SIGTERM, _on_terminate)

    with open_remote(a.gpu_server, a.gpu_jump) as remote:
        layout = remote_layout(remote, project, version)
        state_dir = layout["state"]
        remote.run(f"test -f {q(layout['dataset'])}/data.yaml")
        state, previous = probe_training(remote, state_dir)
        same_run = bool(run_id) and previous == run_id
        if state == "running" and same_run:
            log(f"[pipeline] re-attaching to the training already started by this run on {remote.target}")
        elif state == "running":
            raise StepError(f"another training for {project}/v{version} is running on the GPU server (pipeline run {previous or 'unknown'})")
        elif state == "done 0" and same_run:
            log("[pipeline] this run already finished training; reusing its result")
        else:
            log(f"[pipeline] starting training on {remote.target}: {layout['run']}")
            log(f"[pipeline] model={params['model']} params={json.dumps(train_kwargs, ensure_ascii=False)}")
            start_training(remote, a, layout, project, version, params, run_id)
        exit_code = follow_training(remote, state_dir, deadline, float(a.poll_seconds))
        if exit_code != 0:
            reason = {90: "environment setup failed", 143: "training was stopped"}.get(exit_code, "training failed")
            raise StepError(f"{reason} (exit code {exit_code}); full log on the GPU server: {state_dir}/console.log")
        summary_text = remote.read_text(f"{state_dir}/metrics.json")
        if summary_text is None:
            raise StepError(f"training ended without {state_dir}/metrics.json")
        summary = json.loads(summary_text)

    write_output(a.out_metrics, json.dumps(summary.get("metrics", {})))
    write_output(a.out_run_dir, layout["run"])
    log(f"train OK -> {summary['best']} ({human_size(summary['best_size_bytes'])}) metrics={summary.get('metrics', {})}")


# --------------------------------------------------------------------------- #
# Step: publish (GPU server best.pt -> Hugging Face model repo, new version)
# --------------------------------------------------------------------------- #


def cmd_publish(a) -> None:
    project, version = clean_project(a.project), int(a.version)
    run_id = clean_run_id(a.run_id)
    repo_id, _ = parse_hf_repo(a.hf_model_repo, "model", "hf_model.url")
    dataset_repo, _ = parse_hf_repo(a.hf_dataset_repo, "dataset", "hf_dataset.url")
    token = need_env("HF_MODEL_TOKEN", "Hugging Face model token")
    path_in_repo = (a.path_in_repo or "best.pt").strip().strip("/")
    tag = f"v{version}"
    api = hf_api(token)
    model_tags = hf_version_tags(api, repo_id, "model")
    expected_digest = (getattr(a, "run_manifest_digest", None) or "").strip() or None
    if version in model_tags:
        rev = hf_tag_commit(api, repo_id, "model", version)
        existing = hf_read_json_file(api, repo_id, "model", "training/run.json", rev, token)
        if existing and expected_digest and existing.get("manifest_digest") == expected_digest:
            log(f"[publish] skip publish: model {tag} already exists with matching manifest_digest")
            url = f"https://huggingface.co/{repo_id}/tree/{tag}"
            write_output(a.out_revision, rev)
            write_output(a.out_url, url)
            log(f"publish OK (skipped) -> {url}")
            return
        raise StepError(f"{repo_id} already has a {tag} tag; published versions are never overwritten")

    stage = Path(tempfile.mkdtemp(prefix="ylp-publish-"))
    try:
        log("[1/2] Fetch training result from the GPU server")
        with open_remote(a.gpu_server, a.gpu_jump) as remote:
            layout = remote_layout(remote, project, version)
            state, previous = probe_training(remote, layout["state"])
            if state != "done 0":
                raise StepError(f"{layout['run']} does not hold a successfully finished training (state: {state})")
            if run_id and previous and previous != run_id:
                raise StepError(f"{layout['run']} was produced by another pipeline run ({previous})")
            summary = json.loads(remote.read_text(f"{layout['state']}/metrics.json") or "{}")
            weights = stage / path_in_repo
            weights.parent.mkdir(parents=True, exist_ok=True)
            (stage / "training").mkdir(exist_ok=True)
            wanted = [("weights/best.pt", weights), ("args.yaml", stage / "training" / "args.yaml"), ("results.csv", stage / "training" / "results.csv")]
            for name, local in wanted:
                try:
                    remote.sftp.stat(f"{layout['run']}/{name}")
                except FileNotFoundError:
                    if local == weights:
                        raise StepError(f"{layout['run']}/{name} does not exist on the GPU server") from None
                    log(f"  {name} not found on the GPU server (skipped)")
                    continue
                remote.sftp.get(f"{layout['run']}/{name}", str(local))
        size = weights.stat().st_size
        if size == 0:
            raise StepError("best.pt downloaded from the GPU server is empty")
        log(f"  {path_in_repo}: {human_size(size)}")

        metrics = summary.get("metrics", {})
        record = {
            "pipeline": PIPELINE_NAME,
            "pipeline_run_id": run_id or None,
            "version": tag,
            "project": project,
            "published_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "weights": path_in_repo,
            "base_model": summary.get("base_model"),
            "train_params": summary.get("train_params"),
            "dataset": {"repo": dataset_repo, "revision": a.dataset_revision, "url": f"https://huggingface.co/datasets/{dataset_repo}/tree/{a.dataset_revision}"},
            "metrics": metrics,
            "manifest_digest": expected_digest,
        }
        (stage / "training" / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        log(f"[2/2] Upload to Hugging Face model repo {repo_id} as {tag}")
        api.create_repo(repo_id, repo_type="model", private=as_bool(a.private), exist_ok=True)
        score = metrics.get("mAP50-95")
        message = f"{tag}: trained on {dataset_repo}@{a.dataset_revision[:8]}" + (f" (mAP50-95 {score:.4f})" if isinstance(score, float) else "")
        commit = api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(stage), commit_message=message)
        revision = getattr(commit, "oid", None) or api.repo_info(repo_id, repo_type="model").sha
        api.create_tag(repo_id, repo_type="model", tag=tag, revision=revision, tag_message=message)
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    url = f"https://huggingface.co/{repo_id}/tree/{tag}"
    write_output(a.out_revision, revision)
    write_output(a.out_url, url)
    log(f"publish OK -> {url} (commit {revision[:8]})")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)

    def gpu_args(p):
        p.add_argument("--gpu-server", required=True, help="ssh://user@host[:port]/work/dir")
        p.add_argument("--gpu-jump", default="", help="optional bastion: ssh://user@host[:port]")
        p.add_argument("--project", required=True)

    p = sub.add_parser("preflight", help="check credentials and resolve the version")
    gpu_args(p)
    p.add_argument("--label-source", required=True)
    p.add_argument("--hf-dataset-repo", required=True)
    p.add_argument("--hf-model-repo", required=True)
    p.add_argument("--version", type=int_arg, default=0, help="0 = next free v<N> tag of the model repo")
    p.add_argument("--train-params", default="{}")
    p.add_argument("--augment-params", default="{}")
    p.add_argument("--python-bin", default="python3")
    p.add_argument("--out-version")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("ingest", help="label URL -> Hugging Face dataset repo")
    p.add_argument("--source-url")
    p.add_argument("--auth", default="bearer")
    p.add_argument("--hf-dataset-repo", required=True)
    p.add_argument("--private", default="true")
    p.add_argument("--version", type=int_arg, required=True)
    p.add_argument("--out-revision")
    p.add_argument("--out-summary")
    p.add_argument("--dataset-revision-out", dest="dataset_revision_out")
    p.add_argument("--dataset-summary-out", dest="dataset_summary_out")
    p.add_argument("--label-source")
    p.add_argument("--label-source-auth", default="bearer")
    p.add_argument("--project")
    p.add_argument("--run-manifest-json", default="", help="path to run manifest JSON file")
    p.add_argument("--run-manifest-digest", default="", help="expected manifest digest string")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("sync", help="Hugging Face dataset repo -> GPU server")
    gpu_args(p)
    p.add_argument("--hf-dataset-repo", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--version", type=int_arg, required=True)
    p.add_argument("--out-dataset-dir")
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("train", help="train on the GPU server")
    gpu_args(p)
    p.add_argument("--version", type=int_arg, required=True)
    p.add_argument("--run-id", default="")
    p.add_argument("--base-model", default="yolo11n.pt")
    p.add_argument("--train-params", default="{}")
    p.add_argument("--augment-params", default="{}")
    p.add_argument("--python-bin", default="python3")
    p.add_argument("--ultralytics-version", default="8.4.33")
    p.add_argument("--timeout-hours", default="48")
    p.add_argument("--poll-seconds", default="30")
    p.add_argument("--out-metrics")
    p.add_argument("--out-run-dir")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("publish", help="GPU server best.pt -> Hugging Face model repo")
    gpu_args(p)
    p.add_argument("--version", type=int_arg, required=True)
    p.add_argument("--run-id", default="")
    p.add_argument("--hf-model-repo", required=True)
    p.add_argument("--private", default="true")
    p.add_argument("--path-in-repo", default="best.pt")
    p.add_argument("--hf-dataset-repo", required=True)
    p.add_argument("--dataset-revision", required=True)
    p.add_argument("--out-revision")
    p.add_argument("--out-url")
    p.add_argument("--run-manifest-digest", default="", help="expected manifest digest for skip/idempotency")
    p.set_defaults(func=cmd_publish)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log(f"=== {PIPELINE_NAME}: {args.step} ===")
    try:
        args.func(args)
    except StepError as exc:
        log(f"\nERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
