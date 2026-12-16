"""Roboflow label source: roboflow://<workspace>/<project>/<version|latest>.

The API key is sent in the Authorization header (falling back to a query parameter only on the
wire), and no function here returns or logs a URL that contains it. That keeps the key out of
command lines, step logs and the metadata the pipeline stores next to the dataset.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

API_URL = "https://api.roboflow.com"
EXPORT_FORMAT = "yolov8"
ROBOFLOW_SCHEME = re.compile(
    r"^roboflow://(?P<workspace>[^/?#]+)/(?P<project>[^/?#]+)(?:/(?P<version>[^/?#]+))?/?$",
    re.IGNORECASE,
)


class RoboflowSourceError(Exception):
    pass


def parse(url: str) -> tuple[str, str, str] | None:
    """Return (workspace, project, version) for a roboflow:// URL, else None. version may be 'latest'."""
    m = ROBOFLOW_SCHEME.match((url or "").strip())
    if not m:
        return None
    return m.group("workspace"), m.group("project"), (m.group("version") or "latest").strip().lower()


def is_roboflow(url: str) -> bool:
    return parse(url) is not None


def _request(method: str, url: str, headers: dict) -> tuple[int, dict]:
    request = urllib.request.Request(url, method=method, headers=headers, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(request, timeout=60) as resp:
            status, body = resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        status, body = exc.code, exc.read()
    except urllib.error.URLError as exc:
        raise RoboflowSourceError(f"cannot reach the Roboflow API: {exc.reason}") from None
    try:
        data = json.loads(body or b"{}")
    except ValueError:
        data = {}
    return status, data if isinstance(data, dict) else {}


def _call(method: str, path: str, api_key: str) -> tuple[int, dict]:
    """Call the Roboflow REST API. Never raises with, returns or prints the API key."""
    headers = {"User-Agent": "yolo-label-train-publish/1.0"}
    status, data = _request(method, f"{API_URL}/{path}", {**headers, "Authorization": f"Bearer {api_key}"})
    if status == 401:
        # Older endpoints only read the key from the query string.
        query = urllib.parse.urlencode({"api_key": api_key})
        status, data = _request(method, f"{API_URL}/{path}?{query}", headers)
    return status, data


def _error_text(data: dict) -> str:
    err = data.get("error")
    if isinstance(err, dict):
        err = err.get("message")
    return f": {str(err)[:200]}" if err else ""


def _raise_for_status(status: int, data: dict, what: str) -> None:
    if status in (401, 403):
        raise RoboflowSourceError(
            f"Roboflow rejected the API key for {what} (HTTP {status}); check label_source.token"
        )
    if status == 404:
        raise RoboflowSourceError(f"{what} was not found on Roboflow (HTTP 404); check workspace/project/version")
    if status >= 400:
        raise RoboflowSourceError(f"Roboflow API error for {what}: HTTP {status}{_error_text(data)}")


def latest_version(workspace: str, project: str, api_key: str) -> str:
    what = f"roboflow://{workspace}/{project}"
    status, data = _call("GET", f"{workspace}/{project}", api_key)
    _raise_for_status(status, data, what)
    versions = data.get("versions")
    numbers: list[int] = []
    for item in versions if isinstance(versions, list) else []:
        # Version ids look like "<workspace>/<project>/<number>".
        raw = (item.get("id") or item.get("version")) if isinstance(item, dict) else item
        tail = str(raw).rstrip("/").rsplit("/", 1)[-1]
        if tail.isdigit():
            numbers.append(int(tail))
    if not numbers:
        raise RoboflowSourceError(f"{what} has no generated dataset version; generate one in Roboflow first")
    return str(max(numbers))


def pin_version(url: str, api_key: str) -> str:
    """roboflow://ws/project[/latest] -> roboflow://ws/project/<N>. Any other URL is returned unchanged."""
    parsed = parse(url)
    if not parsed:
        return (url or "").strip()
    workspace, project, version = parsed
    if version == "latest":
        if not api_key:
            raise RoboflowSourceError("label_source.token (Roboflow API key) is required for roboflow:// URLs")
        version = latest_version(workspace, project, api_key)
    elif not version.isdigit():
        raise RoboflowSourceError(f"roboflow:// version must be a number or 'latest', got {version!r}")
    return f"roboflow://{workspace}/{project}/{version}"


def export_link(url: str, api_key: str, timeout_seconds: float = 900, poll_seconds: float = 10) -> str:
    """Return a short-lived download link (zip, YOLO format) for a pinned roboflow:// URL."""
    parsed = parse(url)
    if not parsed or not parsed[2].isdigit():
        raise RoboflowSourceError(f"expected roboflow://<workspace>/<project>/<number>, got {url!r}")
    if not api_key:
        raise RoboflowSourceError("label_source.token (Roboflow API key) is required for roboflow:// URLs")
    workspace, project, version = parsed
    what = f"roboflow://{workspace}/{project}/{version}"
    path = f"{workspace}/{project}/{version}/{EXPORT_FORMAT}"

    def link_of(status: int, data: dict) -> str | None:
        export = data.get("export")
        return export.get("link") if status == 200 and isinstance(export, dict) else None

    status, data = _call("GET", path, api_key)
    if link_of(status, data):
        return link_of(status, data)
    if status in (401, 403):
        _raise_for_status(status, data, what)

    # Not exported in this format yet: ask Roboflow to generate it and wait.
    deadline = time.time() + timeout_seconds
    while True:
        for method in ("POST", "GET"):
            status, data = _call(method, path, api_key)
            if link_of(status, data):
                return link_of(status, data)
            if status in (401, 403):
                _raise_for_status(status, data, what)
        if time.time() >= deadline:
            raise RoboflowSourceError(
                f"Roboflow did not provide a {EXPORT_FORMAT} export for {what} (last HTTP {status}{_error_text(data)})"
            )
        time.sleep(poll_seconds)
