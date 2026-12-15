"""Resolve label_source.url when it uses the roboflow:// scheme."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request

ROBOFLOW_SCHEME = re.compile(
    r"^roboflow://(?P<workspace>[^/]+)/(?P<project>[^/]+)(?:/(?P<version>[^/]+))?$",
    re.IGNORECASE,
)


class RoboflowSourceError(Exception):
    pass


def _latest_version(workspace: str, project: str, api_key: str) -> str:
    q = urllib.parse.urlencode({"api_key": api_key})
    url = f"https://api.roboflow.com/{workspace}/{project}?{q}"
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as exc:
        raise RoboflowSourceError(f"roboflow API {workspace}/{project}: HTTP {exc.code}") from exc
    versions = (data.get("project") or {}).get("versions") or data.get("versions") or []
    nums: list[int] = []
    for v in versions:
        if isinstance(v, dict):
            n = v.get("version") or v.get("id")
        else:
            n = v
        try:
            nums.append(int(n))
        except (TypeError, ValueError):
            continue
    if not nums:
        raise RoboflowSourceError(f"no versions found for roboflow://{workspace}/{project}")
    return str(max(nums))


def expand_roboflow_url(url: str, api_key: str) -> tuple[str, str]:
    """If url is roboflow://..., return (https download url, auth none). Else unchanged."""
    raw = url.strip()
    m = ROBOFLOW_SCHEME.match(raw)
    if not m:
        return raw, ""
    if not api_key:
        raise RoboflowSourceError("LABEL_SOURCE_TOKEN is required for roboflow:// URLs")
    workspace = m.group("workspace")
    project = m.group("project")
    version = (m.group("version") or "latest").strip()
    if version.lower() == "latest":
        version = _latest_version(workspace, project, api_key)
    q = urllib.parse.urlencode({"api_key": api_key})
    download = f"https://api.roboflow.com/{workspace}/{project}/{version}/download/yolov8?{q}"
    return download, "none"