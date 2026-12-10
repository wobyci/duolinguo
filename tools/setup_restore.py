"""Download the Real-ESRGAN compact weights (realesr-general-x4v3, release v0.2.5.0) into models/realesrgan/.

Run once:  python tools/setup_restore.py

Used by sidecar/restore.py (MouthSR, a T30 mouth-restoration candidate). The network is rebuilt in
sidecar/restore.py, so no Real-ESRGAN package is installed. The release file has a fixed tag, and its
SHA-256 is checked after the download; a changed file stops the script instead of being used. Safe to run
again: a file already present is only checked.

Licence: see NIGHT_REPORT.md, "Licences" (BSD-3-Clause).
"""

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidecar import restore  # noqa: E402


def main() -> int:
    target = restore.WEIGHTS
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        with urllib.request.urlopen(restore.WEIGHTS_URL) as response, open(partial, "wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        partial.replace(target)
    digest = restore.sha256(target)
    if restore.WEIGHTS_SHA256 and digest != restore.WEIGHTS_SHA256:
        print(f"{target}: SHA-256 {digest}, expected {restore.WEIGHTS_SHA256}")
        return 1
    print(f"{restore.WEIGHTS_URL} -> {target} (sha256 {digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
