"""Download MuseTalk 1.5: pinned source into third_party/, pinned weights into models/.

Run once:  python tools/setup_musetalk.py

The sidecar does not import MuseTalk's package: its preprocessing needs the
mmpose/mmcv stack for face landmarks, and sidecar/face_track.py does that job.
sidecar/lipsync.py runs the weights with diffusers and transformers. The source is
kept for reference, for its licence files, and so a test can compare the two.

Safe to run again: anything already present is skipped.
"""

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidecar import lipsync  # noqa: E402
from tools.setup_cosyvoice import fetch_source  # noqa: E402

SOURCE = ("TMElyralab/MuseTalk", "c7513c27150a86d8c11222a5058940269fd06196", lipsync.CODE_DIR)


def main() -> int:
    fetch_source(*SOURCE)
    for repo, revision, target, files in lipsync.WEIGHTS:
        snapshot_download(repo, revision=revision, allow_patterns=files, local_dir=target)
        print(f"{repo} @ {revision[:8]} -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
