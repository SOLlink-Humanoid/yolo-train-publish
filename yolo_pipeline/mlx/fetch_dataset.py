"""Download one revision of a Hugging Face dataset repo into a folder.

The mlx_sync step copies this file to MLXP and runs it there, so the data goes from Hugging Face
straight to the training volume. The access token is read from stdin (one line); it is never
part of the command line. Needs only huggingface_hub.

Hugging Face limits the number of requests per five minutes, and a dataset of a few thousand
images needs more than that. When the limit is hit, this waits for the next window and goes on;
files that are already there are not requested again. Running it again on the same folder
continues an interrupted download.
"""

import argparse
import os
import re
import sys
import threading
import time

# One plain download request per file instead of an extra token request for each of them.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download  # noqa: E402
from huggingface_hub.utils import HfHubHTTPError  # noqa: E402

MAX_WAITS = 60

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--repo", required=True, help="<owner>/<name>")
parser.add_argument("--revision", required=True, help="full commit sha")
parser.add_argument("--dest", required=True, help="folder to fill (kept between attempts)")
args = parser.parse_args()

token = sys.stdin.readline().strip() or None


def downloaded() -> tuple[int, int]:
    """(number of files, bytes) in the destination, without the download bookkeeping folder."""
    count = size = 0
    for folder, subfolders, names in os.walk(args.dest):
        if ".cache" in subfolders:
            subfolders.remove(".cache")
        for name in names:
            try:
                size += os.path.getsize(os.path.join(folder, name))
                count += 1
            except OSError:
                pass  # a file that is being moved into place
    return count, size


def seconds_until_reset(error: HfHubHTTPError) -> int:
    """How long the Hub asks us to wait (RateLimit: "...";r=0;t=<seconds>), else one minute."""
    headers = getattr(error.response, "headers", None) or {}
    match = re.search(r"\bt=(\d+)", headers.get("RateLimit") or "")
    seconds = int(match.group(1)) if match else int(headers.get("Retry-After") or 60)
    return min(max(seconds + 5, 15), 600)


def report_progress() -> None:
    # Also keeps the connection of the step that runs this from going idle.
    while True:
        time.sleep(30)
        count, size = downloaded()
        print(f"  {count} files, {size / 1e6:.1f} MB so far", flush=True)


threading.Thread(target=report_progress, daemon=True).start()

waits = 0
while True:
    try:
        snapshot_download(
            repo_id=args.repo, repo_type="dataset", revision=args.revision, local_dir=args.dest, token=token
        )
        break
    except HfHubHTTPError as error:
        status = getattr(error.response, "status_code", None)
        if status != 429 or waits >= MAX_WAITS:
            raise
        waits += 1
        pause = seconds_until_reset(error)
        print(f"  Hugging Face request limit reached; continuing in {pause}s (wait {waits})", flush=True)
        time.sleep(pause)

if not os.path.isfile(os.path.join(args.dest, "data.yaml")):
    sys.exit(f"{args.repo}@{args.revision[:8]} has no data.yaml")

count, size = downloaded()
print(f"{count} files, {size / 1e6:.1f} MB" + (f" (waited {waits}x for the Hugging Face request limit)" if waits else ""))
