#!/usr/bin/env python3
"""Apply run-manifest idempotency edits to steps.py (idempotent)."""

from __future__ import annotations

import json
import py_compile
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = ROOT / "steps.py"
TRANSCRIPT = Path(
    "/Users/mypark/.cursor/projects/Users-mypark-Desktop-VLA/agent-transcripts/"
    "33ce2d6a-12f4-4f91-bfed-0fa64d7e90cb/33ce2d6a-12f4-4f91-bfed-0fa64d7e90cb.jsonl"
)


def reconstruct_steps_from_transcript() -> str | None:
    if not TRANSCRIPT.is_file():
        return None
    text: str | None = None
    for line in TRANSCRIPT.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        content = (row.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            inp = block.get("input")
            name = block.get("name")
            if name not in ("Write", "StrReplace") or not isinstance(inp, dict):
                continue
            path = inp.get("path", "")
            if not path.endswith("yolo-label-train-publish/steps.py"):
                continue
            if name == "Write":
                text = inp.get("contents")
            elif text is not None and inp.get("old_string") is not None:
                old, new = inp["old_string"], inp["new_string"]
                if inp.get("replace_all"):
                    text = text.replace(old, new)
                elif old in text:
                    text = text.replace(old, new, 1)
                else:
                    print(f"warning: StrReplace miss: {old[:50]!r}...", file=sys.stderr)
    return text


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if old in text:
        return text.replace(old, new, 1)
    raise SystemExit(f"patch failed ({label}): anchor not found")


def apply_patches(text: str) -> str:
    if "from pipeline_manifest import" not in text:
        text = replace_once(
            text,
            "from pathlib import Path\n\n",
            "from pathlib import Path\n\n"
            "try:\n"
            "    from pipeline_manifest import manifest_digest, manifests_match\n"
            "except ImportError:\n"
            "    from .pipeline_manifest import manifest_digest, manifests_match\n\n",
            "import pipeline_manifest",
        )

    if "def hf_read_json_file" not in text:
        anchor = "def hf_version_tags(api, repo_id: str, repo_type: str) -> dict[int, str]:"
        helper = '''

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

'''
        text = replace_once(text, anchor, helper + anchor, "hf helpers")

    old_pf = (
        "        if version in tags:\n"
        '            raise StepError(f"version v{version} already exists in {model_repo}; pick another version or use 0 for auto")'
    )
    new_pf = (
        "        if version in tags:\n"
        '            log(f"  WARNING: model repo {model_repo} already has v{version}; publish will skip or fail if inputs differ")'
    )
    if old_pf in text:
        text = text.replace(old_pf, new_pf)

    if "skip ingest: dataset v" not in text:
        skip_block = """    repo_id, _ = parse_hf_repo(a.hf_dataset_repo, "dataset", "hf_dataset.url")
    token = need_env("HF_DATASET_TOKEN", "Hugging Face dataset token")
    api = hf_api(token)
    current_manifest, current_digest = current_run_manifest_from_args(a)
    tags = hf_version_tags(api, repo_id, "dataset")
    if version in tags:
        revision = tags[version]
        stored = hf_read_json_file(api, repo_id, "dataset", "ylp/run_manifest.json", revision, token)
        if stored and current_digest:
            if stored.get("digest") != current_digest:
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
            raise StepError(f"dataset v{version} already exists in {repo_id} but has no ylp/run_manifest.json to verify")

    work = Path(tempfile.mkdtemp(prefix="ylp-ingest-"))
"""
        pat = re.compile(
            r"def cmd_ingest\(a\) -> None:\n    version = int\(a\.version\)\n"
            r"    repo_id, _ = parse_hf_repo\([^\n]+\n"
            r"    token = [^\n]+\n"
            r"    work = Path\(tempfile\.mkdtemp\(prefix=\"ylp-ingest-\"\)\)\n"
        )
        if not pat.search(text):
            raise SystemExit("cmd_ingest layout not recognized")
        text = pat.sub("def cmd_ingest(a) -> None:\n    version = int(a.version)\n" + skip_block, text, count=1)

        text = text.replace(
            "a.source_url.strip()",
            "(getattr(a, 'source_url', None) or getattr(a, 'label_source', '') or '').strip()",
        )
        text = text.replace("fetch_label_source(a.source_url.strip(), a.auth,", "fetch_label_source(source_url, source_auth,")
        if "source_url =" not in text.split("def cmd_ingest")[1][:800]:
            text = text.replace(
                '        log("[1/3] Download labelled data")\n        source = fetch_label_source(source_url, source_auth, work)',
                '        log("[1/3] Download labelled data")\n'
                "        source_url = (getattr(a, 'source_url', None) or getattr(a, 'label_source', '') or '').strip()\n"
                "        source_auth = getattr(a, 'auth', None) or getattr(a, 'label_source_auth', 'bearer')\n"
                "        source = fetch_label_source(source_url, source_auth, work)",
            )

        upload_ins = """        manifest_path = (getattr(a, "run_manifest_json", None) or "").strip()
        if manifest_path:
            ylp = root / "ylp"
            ylp.mkdir(exist_ok=True)
            manifest_obj = parse_json_object(Path(manifest_path).read_text(encoding="utf-8"), "run_manifest_json")
            (ylp / "run_manifest.json").write_text(json.dumps(manifest_obj, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
            summary_obj = {k: manifest[k] for k in ("image_count", "label_instance_count", "splits", "class_counts") if k in manifest}
            (ylp / "dataset_summary.json").write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")

"""
        text = replace_once(
            text,
            "        log(f\"[3/3] Upload to Hugging Face dataset repo {repo_id}\")\n        api = hf_api(token)\n",
            "        log(f\"[3/3] Upload to Hugging Face dataset repo {repo_id}\")\n",
            "ingest upload marker",
        )
        if "ylp / \"run_manifest.json\"" not in text:
            text = replace_once(
                text,
                "        api.create_repo(repo_id, repo_type=\"dataset\", private=as_bool(a.private), exist_ok=True)\n",
                "        api.create_repo(repo_id, repo_type=\"dataset\", private=as_bool(a.private), exist_ok=True)\n" + upload_ins,
                "ingest ylp files",
            )

    if "skip publish: model" not in text:
        old_pub = (
            "    if version in hf_version_tags(api, repo_id, \"model\"):\n"
            '        raise StepError(f"{repo_id} already has a {tag} tag; published versions are never overwritten")\n'
        )
        new_pub = (
            "    model_tags = hf_version_tags(api, repo_id, \"model\")\n"
            "    expected_digest = (getattr(a, \"run_manifest_digest\", None) or \"\").strip() or None\n"
            "    if version in model_tags:\n"
            "        rev = model_tags[version]\n"
            "        existing = hf_read_json_file(api, repo_id, \"model\", \"training/run.json\", rev, token)\n"
            "        if existing and expected_digest and existing.get(\"manifest_digest\") == expected_digest:\n"
            '            log(f"[publish] skip publish: model {tag} already exists with matching manifest_digest")\n'
            "            url = f\"https://huggingface.co/{repo_id}/tree/{tag}\"\n"
            "            write_output(a.out_revision, rev)\n"
            "            write_output(a.out_url, url)\n"
            '            log(f"publish OK (skipped) -> {url}")\n'
            "            return\n"
            '        raise StepError(f"{repo_id} already has a {tag} tag; published versions are never overwritten")\n'
        )
        if old_pub in text:
            text = text.replace(old_pub, new_pub)
        else:
            raise SystemExit("cmd_publish tag guard not found")

        if '"manifest_digest": expected_digest' not in text:
            text = replace_once(
                text,
                "            \"metrics\": metrics,\n        }\n",
                "            \"metrics\": metrics,\n"
                "            \"manifest_digest\": expected_digest,\n        }\n",
                "publish manifest_digest field",
            )

    if "--run-manifest-json" not in text:
        text = text.replace(
            '    p.add_argument("--source-url", required=True)\n',
            '    p.add_argument("--source-url")\n',
            1,
        )
        text = replace_once(
            text,
            '    p.add_argument("--out-summary")\n    p.set_defaults(func=cmd_ingest)\n',
            '    p.add_argument("--out-summary")\n'
            '    p.add_argument("--dataset-revision-out", dest="dataset_revision_out")\n'
            '    p.add_argument("--dataset-summary-out", dest="dataset_summary_out")\n'
            '    p.add_argument("--label-source")\n'
            '    p.add_argument("--label-source-auth", default="bearer")\n'
            '    p.add_argument("--project")\n'
            '    p.add_argument("--run-manifest-json", default="", help="path to run manifest JSON file")\n'
            '    p.add_argument("--run-manifest-digest", default="", help="expected manifest digest string")\n'
            "    p.set_defaults(func=cmd_ingest)\n",
            "ingest argparse",
        )
        text = replace_once(
            text,
            '    p.add_argument("--out-url")\n    p.set_defaults(func=cmd_publish)\n',
            '    p.add_argument("--out-url")\n'
            '    p.add_argument("--run-manifest-digest", default="", help="expected manifest digest for skip/idempotency")\n'
            "    p.set_defaults(func=cmd_publish)\n",
            "publish argparse",
        )

    return text


def main() -> int:
    try:
        text = STEPS.read_text(encoding="utf-8")
    except OSError:
        rebuilt = reconstruct_steps_from_transcript()
        if not rebuilt:
            print(f"cannot read {STEPS}", file=sys.stderr)
            return 1
        text = rebuilt
        print("reconstructed steps.py from transcript", file=sys.stderr)

    text = apply_patches(text)
    try:
        STEPS.write_text(text, encoding="utf-8")
    except OSError as exc:
        out = ROOT / "scripts" / "steps.py.patched"
        out.write_text(text, encoding="utf-8")
        print(f"cannot write {STEPS} ({exc}); wrote {out}", file=sys.stderr)
        return 1

    py_compile.compile(str(STEPS), doraise=True)
    py_compile.compile(str(ROOT / "pipeline_manifest.py"), doraise=True)
    print(f"patched and compiled: {STEPS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())