#!/usr/bin/env python3
"""MLX kubeconfig sanity check (does not print tokens)."""

from __future__ import annotations

import base64
import json
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def load_kubeconfig(path: Path) -> dict:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.strip().startswith("#")]
    import yaml

    return yaml.safe_load("\n".join(lines))


def jwt_times(token: str) -> tuple[int | None, int | None]:
    parts = token.strip().split(".")
    if len(parts) != 3:
        return None, None
    payload = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(payload))
    except (json.JSONDecodeError, ValueError):
        return None, None
    return data.get("nbf"), data.get("exp")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "local" / "omni_kubeconfig.yaml"
    if not path.is_file():
        sys.exit(f"error: not found: {path}")

    cfg = load_kubeconfig(path)
    ctx_name = cfg.get("current-context", "")
    contexts = {c["name"]: c["context"] for c in cfg.get("contexts") or []}
    clusters = {c["name"]: c["cluster"] for c in cfg.get("clusters") or []}
    users = {u["name"]: u["user"] for u in cfg.get("users") or []}
    ctx = contexts.get(ctx_name)
    if not ctx:
        sys.exit(f"error: current-context {ctx_name!r} not found")
    cluster = clusters.get(ctx["cluster"], {})
    user = users.get(ctx["user"], {})
    server = cluster.get("server", "")
    token = (user.get("token") or "").strip()
    print(f"file: {path}")
    print(f"context: {ctx_name}")
    print(f"namespace (default): {ctx.get('namespace')}")
    print(f"server: {server}")
    print(f"token present: {bool(token)}  length: {len(token)}")

    nbf, exp = jwt_times(token) if token else (None, None)
    now = int(datetime.now(timezone.utc).timestamp())

    def fmt(ts: int | None) -> str:
        if ts is None:
            return "?"
        return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")

    if exp is not None:
        print(f"token nbf: {fmt(nbf)}")
        print(f"token exp: {fmt(exp)}")
        if now < (nbf or 0):
            print("status: token not yet valid (nbf)")
        elif now >= exp:
            print("status: token EXPIRED — MLXP에서 kubeconfig 다시 받으세요")
        else:
            print("status: token time window looks OK (still Unauthorized면 VPN/재발급/토큰 손상 확인)")
    else:
        print("status: could not parse token as JWT")

    if not server:
        sys.exit(0)
    url = server.rstrip("/") + "/version"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    ca_pem = cluster.get("certificate-authority-data")
    ctx = None
    if ca_pem:
        pem = base64.b64decode(ca_pem)
        with tempfile.NamedTemporaryFile("wb", suffix=".crt", delete=False) as tf:
            tf.write(pem)
            ca_path = tf.name
        ctx = ssl.create_default_context(cafile=ca_path)
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
            print(f"api GET /version: HTTP {resp.status} (kubeconfig CA 사용)")
            print("hint: API·토큰 정상 → kubectl 도 동일해야 함. 여전히 Unauthorized면 context/재발급 확인")
    except urllib.error.HTTPError as e:
        print(f"api GET /version: HTTP {e.code} ({e.reason}) (kubeconfig CA 사용)")
        if e.code == 401:
            print("hint: 토큰 거부 → MLXP에서 kubeconfig 재다운로드 (만료 주석과 JWT 불일치 가능)")
    except urllib.error.URLError as e:
        print(f"api GET /version: network error ({e.reason})")
        print("hint: VPN/사내망 또는 방화벽. 사무실/VPN에서 다시 시도")


if __name__ == "__main__":
    main()