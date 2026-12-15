#!/usr/bin/env python3
"""One-time layout: move pipeline code under ylp/. Run from repo root: python3 scripts/reorganize_to_ylp_package.py"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sh(*args: str) -> None:
    subprocess.check_call(args, cwd=REPO)


def mv(src: str, dest: str) -> None:
    s, d = REPO / src, REPO / dest
    if not s.is_file():
        if d.is_file():
            return
        sys.exit(f"missing {src}")
    d.parent.mkdir(parents=True, exist_ok=True)
    if d.exists():
        return
    sh("git", "mv", src, dest)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    sh("git", "add", str(path.relative_to(REPO)))


def patch(path: Path, pairs: list[tuple[str, str]]) -> None:
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in text:
            continue
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    sh("git", "add", str(path.relative_to(REPO)))


def main() -> None:
    mv("steps.py", "ylp/steps.py")
    mv("pipeline_manifest.py", "ylp/pipeline_manifest.py")
    mv("roboflow_source.py", "ylp/roboflow_source.py")
    mv("mlx_notebook.py", "ylp/mlx/mlx_notebook.py")
    mv("mlx_steps.py", "ylp/mlx/mlx_steps.py")
    mv("pipeline_mlx.py", "ylp/mlx/pipeline_mlx.py")
    mv("pipeline.py", "ylp/ssh/pipeline.py")
    mv("cli.py", "ylp/cli.py")

    # --- pipeline_mlx embed paths ---
    patch(
        REPO / "ylp/mlx/pipeline_mlx.py",
        [
            ("ROOT = Path(__file__).resolve().parent\n", ""),
            (
                "EMBEDDED_FILES = (\n"
                '    "steps.py",\n'
                '    "mlx_steps.py",\n'
                '    "mlx_notebook.py",\n'
                '    "roboflow_source.py",\n'
                '    "pipeline_manifest.py",\n'
                '    "remote/train.py",\n'
                '    "remote/setup_env.sh",\n'
                ")",
                "from ylp.paths import REPO_ROOT\n\n"
                "EMBEDDED_FILES: tuple[tuple[str, str], ...] = (\n"
                '    ("ylp/steps.py", "steps.py"),\n'
                '    ("ylp/mlx/mlx_steps.py", "mlx_steps.py"),\n'
                '    ("ylp/mlx/mlx_notebook.py", "mlx_notebook.py"),\n'
                '    ("ylp/roboflow_source.py", "roboflow_source.py"),\n'
                '    ("ylp/pipeline_manifest.py", "pipeline_manifest.py"),\n'
                '    ("remote/train.py", "remote/train.py"),\n'
                '    ("remote/setup_env.sh", "remote/setup_env.sh"),\n'
                ")",
            ),
            (
                "        for name in EMBEDDED_FILES:\n"
                "            tar.add(ROOT / name, arcname=name)",
                "        for relpath, arcname in EMBEDDED_FILES:\n"
                "            tar.add(REPO_ROOT / relpath, arcname=arcname)",
            ),
        ],
    )

    patch(
        REPO / "ylp/mlx/mlx_steps.py",
        [
            ("from __future__ import annotations\n\n", ""),
            ("import mlx_notebook\n", "from ylp.mlx import mlx_notebook\n"),
            ("from pipeline_manifest import", "from ylp.pipeline_manifest import"),
            ("from roboflow_source import", "from ylp.roboflow_source import"),
            (
                "ROOT = Path(__file__).resolve().parent\n",
                "from ylp.paths import REPO_ROOT, REMOTE_DIR, STEPS_PY\n\n",
            ),
            ("    steps = ROOT / \"steps.py\"\n", "    steps = STEPS_PY\n"),
            ("        src = ROOT / \"remote\" / name\n", "        src = REMOTE_DIR / name\n"),
        ],
    )

    steps = REPO / "ylp/steps.py"
    if steps.is_file():
        t = steps.read_text(encoding="utf-8")
        t = t.replace("from pipeline_manifest import", "from ylp.pipeline_manifest import")
        t = t.replace("from .pipeline_manifest import", "from ylp.pipeline_manifest import")
        t = re.sub(
            r"RESOURCE_DIR = Path\(__file__\)\.resolve\(\)\.parent / \"remote\"",
            "from ylp.paths import REMOTE_DIR as RESOURCE_DIR",
            t,
            count=1,
        )
        if "from ylp.paths import REMOTE_DIR" not in t and "RESOURCE_DIR = " in t:
            t = "from ylp.paths import REMOTE_DIR\n\n" + t.replace(
                'RESOURCE_DIR = Path(__file__).resolve().parent / "remote"',
                "RESOURCE_DIR = REMOTE_DIR",
            )
        steps.write_text(t, encoding="utf-8")
        sh("git", "add", "ylp/steps.py")

    # mlx compile module
    compile_py = REPO / "ylp/mlx/compile.py"
    if not compile_py.is_file():
        write(
            compile_py,
            '''"""Compile MLX pipeline YAML."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ylp.cli import LOCAL_DIR, load_yaml, strip_unsupported_platform_fields
from ylp.mlx.pipeline_mlx import compile_pipeline
from ylp.paths import BUILD_DIR

PACKAGE = BUILD_DIR / "yolo-label-train-publish-mlx.yaml"


def load_config_mlx(path: Path) -> dict:
    cfg = load_yaml(path)
    for key in ("pipeline", "label_source", "hf_dataset", "hf_model", "mlxp", "training", "kubeflow"):
        if key not in cfg:
            sys.exit(f"error: {path.name}: missing section {key}")
    return cfg


def main() -> None:
    p = argparse.ArgumentParser(description="Compile MLX pipeline (reads local/config.yaml by default).")
    p.add_argument("--config", type=Path, default=LOCAL_DIR / "config.yaml")
    args = p.parse_args()
    cfg = load_config_mlx(args.config)
    if "mlxp" not in cfg:
        sys.exit("error: local/config.yaml needs an mlxp: section")
    compile_pipeline(cfg, PACKAGE)
    strip_unsupported_platform_fields(PACKAGE)
    print(f"compiled: {PACKAGE}")


if __name__ == "__main__":
    main()
''',
        )

    secrets_py = REPO / "ylp/mlx/secrets.py"
    if not secrets_py.is_file() and (REPO / "cli_mlx.py").is_file():
        text = (REPO / "cli_mlx.py").read_text(encoding="utf-8")
        text = text.replace("ROOT = Path(__file__).resolve().parent\nLOCAL = ROOT / \"local\"\n\n", "")
        text = text.replace("from pipeline_mlx import", "from ylp.mlx.pipeline_mlx import")
        text = text.replace("from cli import", "from ylp.cli import")
        text = text.replace("from compile_mlx import load_config_mlx", "from ylp.mlx.compile import load_config_mlx")
        text = text.replace("p = (ROOT / p).resolve()", "p = (REPO_ROOT / p).resolve()")
        text = text.replace("tmp = LOCAL /", "tmp = LOCAL_DIR /")
        if "REPO_ROOT" not in text:
            text = text.replace(
                "import yaml\n\n",
                "import yaml\n\nfrom ylp.paths import LOCAL_DIR, REPO_ROOT\n\n",
            )
        write(secrets_py, text)

    write(
        REPO / "compile_mlx.py",
        '''#!/usr/bin/env python3
"""Entry point: python compile_mlx.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ylp.mlx.compile import main

if __name__ == "__main__":
    main()
''',
    )

    write(
        REPO / "cli_mlx.py",
        '''#!/usr/bin/env python3
"""Entry point: python cli_mlx.py secret"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ylp.mlx.secrets import main

if __name__ == "__main__":
    main()
''',
    )

    cli_path = REPO / "ylp/cli.py"
    if cli_path.is_file():
        t = cli_path.read_text(encoding="utf-8")
        if "from ylp.paths import" not in t:
            t = t.replace(
                "ROOT = Path(__file__).resolve().parent",
                "from ylp.paths import BUILD_DIR, LOCAL_DIR, REPO_ROOT\n\nROOT = REPO_ROOT",
            )
            t = t.replace("LOCAL_DIR = ROOT / \"local\"", "# LOCAL_DIR from ylp.paths")
            t = t.replace("ROOT / \"build\"", "BUILD_DIR")
        cli_path.write_text(t, encoding="utf-8")
        sh("git", "add", "ylp/cli.py")

    ssh_pipeline = REPO / "ylp/ssh/pipeline.py"
    if ssh_pipeline.is_file():
        t = ssh_pipeline.read_text(encoding="utf-8")
        t = t.replace('ROOT = Path(__file__).resolve().parent', "from ylp.paths import REPO_ROOT\n\nROOT = REPO_ROOT")
        t = t.replace('"steps.py"', '"ylp/steps.py"')
        ssh_pipeline.write_text(t, encoding="utf-8")
        sh("git", "add", "ylp/ssh/pipeline.py")

    if (REPO / "compile.py").is_file():
        write(
            REPO / "compile.py",
            '''#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# SSH pipeline compile: extend when needed
raise SystemExit("use compile_mlx.py for the MLXP pipeline")
''',
        )

    patch(
        REPO / "scripts/check_mlx_kubeconfig.py",
        [("parents[1]", "parents[2]")],
    )

    print("OK: reorganized under ylp/ — run: .venv/bin/python compile_mlx.py")


if __name__ == "__main__":
    main()