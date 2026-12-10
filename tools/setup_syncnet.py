"""Download SyncNet (the usual lip-sync evaluation model, LSE-C / LSE-D): pinned source into
third_party/syncnet_python, weights into models/syncnet/.

Run once:  python tools/setup_syncnet.py

Only bench/lipsync_quality.py uses it, to score lip sync. It is an evaluation tool, not part of the
broadcast pipeline. sidecar/syncnet.py rebuilds the network and the scoring from this source, so the
sidecar does not import the repo (its face detector S3FD and scenedetect are not needed: the bench
uses YuNet, as the rest of the sidecar does).

Licence: see NIGHT_REPORT.md, "Licences".

The weights file has no version tag upstream, so its SHA-256 is checked after the download; a changed
file stops the script instead of being used. Safe to run again: anything already present is skipped.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidecar import syncnet  # noqa: E402
from tools.setup_cosyvoice import fetch_source  # noqa: E402

SOURCE = ("joonson/syncnet_python", "907c0b579c2e2d83f0eae1b2ac9e720cde4e5623", syncnet.CODE_DIR)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    fetch_source(*SOURCE)
    target = syncnet.WEIGHTS
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        with urllib.request.urlopen(syncnet.WEIGHTS_URL) as response, open(partial, "wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        partial.replace(target)
    digest = sha256(target)
    if syncnet.WEIGHTS_SHA256 and digest != syncnet.WEIGHTS_SHA256:
        print(f"{target}: SHA-256 {digest}, expected {syncnet.WEIGHTS_SHA256}")
        return 1
    print(f"{syncnet.WEIGHTS_URL} -> {target} (sha256 {digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
