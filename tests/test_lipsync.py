"""sidecar/lipsync.py against MuseTalk's own code, and its CUDA graphs against plain calls.

Needs the weights (python tools/setup_musetalk.py), out/tts_ko/ and the sample clip.
"""

import importlib.util

import cv2
import numpy as np
import pytest
import torch

from sidecar import face_track, lipsync

LINE = lipsync.ROOT / "out" / "tts_ko" / "1.wav"
VIDEO = lipsync.ROOT / "samples" / "host_10min.mp4"

pytestmark = pytest.mark.skipif(
    not (lipsync.MUSETALK_DIR / "musetalkV15" / "unet.pth").exists()
    or not lipsync.CODE_DIR.exists() or not LINE.exists() or not VIDEO.exists(),
    reason="needs MuseTalk weights and source, out/tts_ko and the sample clip")


def upstream(relative: str):
    """Load one file of MuseTalk's source without importing its package."""
    path = lipsync.CODE_DIR / relative
    spec = importlib.util.spec_from_file_location("upstream_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def model():
    model = lipsync.MuseTalk()
    yield model
    del model
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def samples():
    import librosa

    return librosa.load(LINE, sr=lipsync.SAMPLE_RATE)[0]


@pytest.fixture(scope="module")
def crops():
    capture = cv2.VideoCapture(str(VIDEO))
    tracker = face_track.FaceTracker()
    result = []
    for index in range(75):
        ok, frame = capture.read()
        assert ok
        box = tracker.update(frame, index / 25).box
        if index >= 71:
            result.append(face_track.crop_face(frame, box))
    capture.release()
    return np.stack(result)


def test_positional_encoding_matches_upstream():
    theirs = upstream("musetalk/models/unet.py").PositionalEncoding(d_model=384)
    ours = lipsync.positional_encoding(50, 384)
    assert torch.allclose(theirs.pe[0, :50], ours)


def test_audio_features_match_upstream(model, samples):
    processor = upstream("musetalk/utils/audio_processor.py").AudioProcessor(
        feature_extractor_path=str(lipsync.WHISPER_DIR))
    features, length = processor.get_audio_feature(str(LINE))
    whisper = type("Whisper", (), {"encoder": model.whisper})()
    with torch.no_grad():
        theirs = processor.get_whisper_chunk(features, model.device, model.dtype, whisper, length, fps=25)
    ours = model.audio_features(samples, fps=25)
    assert ours.shape == theirs.shape == (len(samples) * 25 // 16000, 50, 384)
    assert torch.allclose(ours, theirs)


def test_vae_round_trip_keeps_the_crop(model, crops):
    images = torch.from_numpy(crops).to(model.device)
    with torch.no_grad():
        latents = model._encode(images)
        back = model._decode(latents[:, 4:]).cpu().numpy()
    # A wrong channel order or value range would give a far larger error.
    assert np.abs(back.astype(float) - crops).mean() < 8


def test_generation_follows_the_audio_below_the_nose(model, samples, crops):
    audio = model.audio_features(samples, fps=25)
    same = np.repeat(crops[:1], 4, axis=0)
    speech = audio[30:34]
    out = model.generate(same, speech).cpu().numpy().astype(float)
    silent = model.generate(same, torch.zeros_like(speech)).cpu().numpy().astype(float)
    assert np.abs(out[:, :96] - same[:, :96]).mean() < 8             # eyes are kept
    changed = np.abs(out - silent)
    assert changed[:, 128:, 64:192].mean() > 2 * changed[:, :96].mean()  # the mouth area reacts


def test_graphs_match_plain_calls(model, samples, crops):
    audio = model.audio_features(samples, fps=25)[30:34]
    model.release()
    plain = model.generate(crops, audio).cpu().numpy().astype(float)
    model.optimise(4)
    try:
        graphed = model.generate(crops, audio).cpu().numpy().astype(float)
        short = model.generate(crops[:3], audio[:3]).cpu().numpy().astype(float)  # padded
    finally:
        model.release()
    assert np.abs(graphed - plain).mean() < 0.5
    assert short.shape == (3, 256, 256, 3)
    assert np.abs(short - plain[:3]).mean() < 0.5
