"""Download CosyVoice 2: pinned source into third_party/, pinned weights into models/.

Run once:  python tools/setup_cosyvoice.py

Source is fetched as GitHub archives of fixed commits (no git submodules needed).
Safe to run again: anything already present is skipped.
"""

import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sidecar import tts  # noqa: E402

SOURCES = [
    ("FunAudioLLM/CosyVoice", "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc", tts.CODE_DIR),
    ("shivammehta25/Matcha-TTS", "dd9105b34bf2be2230f4aa1e4769fb586a3c824e",
     tts.CODE_DIR / "third_party" / "Matcha-TTS"),
]

# Only what PyTorch inference loads (no fp32 flow ONNX, no batch tokenizer).
WEIGHTS = [
    "cosyvoice2.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx",
    "speech_tokenizer_v2.onnx", "CosyVoice-BlankEN/*", "README.md",
]


def fetch_source(repo: str, commit: str, target: Path) -> None:
    marker = target / ".commit"
    if marker.exists() and marker.read_text() == commit:
        print(f"{repo} @ {commit[:8]} already in {target}")
        return
    url = f"https://github.com/{repo}/archive/{commit}.zip"
    with urllib.request.urlopen(url) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    prefix = archive.namelist()[0]  # "<name>-<commit>/"
    for info in archive.infolist():
        relative = info.filename[len(prefix):]
        if not relative or info.is_dir():
            continue
        path = (target / relative).resolve()
        if not path.is_relative_to(target.resolve()):
            raise RuntimeError(f"archive entry escapes target: {info.filename}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as source, open(path, "wb") as out:
            shutil.copyfileobj(source, out)
    marker.write_text(commit)
    print(f"{repo} @ {commit[:8]} -> {target}")


def main() -> int:
    for repo, commit, target in SOURCES:
        fetch_source(repo, commit, target)
    snapshot_download(tts.MODEL_REPO, revision=tts.MODEL_REVISION,
                      allow_patterns=WEIGHTS, local_dir=tts.MODEL_DIR)
    print(f"{tts.MODEL_REPO} @ {tts.MODEL_REVISION[:8]} -> {tts.MODEL_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
