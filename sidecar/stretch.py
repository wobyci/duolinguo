"""Time-stretch speech to a target duration without changing its pitch.

Run:  python -m sidecar.stretch in.wav out.wav --seconds 3.2

A phase vocoder on librosa's STFT, with identity phase locking (Laroche and
Dolson, 1999): the bins around each spectral peak keep their phase relative to
the peak. librosa's own `time_stretch` advances every bin separately, which
makes speech sound phasy. The ratio (output duration / input duration) is
clamped to 0.80-1.25: a target outside that range gives the nearest allowed
duration and `clamped=True`, and the caller decides what to do about the gap or
overlap. Runs on the CPU: a script line is only a few seconds of audio.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile

MIN_RATIO = 0.80
MAX_RATIO = 1.25
# Analysis window, 85 ms at the TTS rate of 24 kHz. The hop is a quarter of it.
N_FFT = 2048


@dataclass
class Stretched:
    samples: np.ndarray  # mono float32
    sample_rate: int
    ratio: float  # applied: output duration / input duration
    clamped: bool  # True if the target was out of range and was not reached

    @property
    def seconds(self) -> float:
        return len(self.samples) / self.sample_rate


def _phase_vocoder(samples: np.ndarray, ratio: float) -> np.ndarray:
    """Make `samples` `ratio` times as long, keeping every frequency where it is."""
    hop = N_FFT // 4
    # Two spare frames so the last step has a frame on each side.
    spectrum = np.pad(librosa.stft(samples, n_fft=N_FFT, hop_length=hop), ((0, 0), (0, 2)))
    magnitude, angle = np.abs(spectrum), np.angle(spectrum)
    steps = np.arange(0, spectrum.shape[1] - 2, 1.0 / ratio)  # input frame per output frame
    bins = np.arange(spectrum.shape[0])
    advance = 2 * np.pi * hop * bins / N_FFT  # phase gained per hop at each bin centre

    out = np.zeros((len(bins), len(steps)), dtype=np.complex64)
    phase = angle[:, 0].astype(np.float64)
    for n, step in enumerate(steps):
        i, fraction = int(step), step % 1.0
        mag = (1 - fraction) * magnitude[:, i] + fraction * magnitude[:, i + 1]
        peaks = np.flatnonzero((mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:])) + 1
        if len(peaks):
            # Each bin follows its nearest peak.
            owner = peaks[np.searchsorted((peaks[1:] + peaks[:-1]) / 2, bins)]
            phase = phase[owner] + angle[:, i] - angle[owner, i]
        out[:, n] = mag * np.exp(1j * phase)
        deviation = angle[:, i + 1] - angle[:, i] - advance
        deviation -= 2 * np.pi * np.round(deviation / (2 * np.pi))
        phase = phase + advance + deviation
    return librosa.istft(out, n_fft=N_FFT, hop_length=hop, length=round(len(samples) * ratio))


def stretch(samples: np.ndarray, sample_rate: int, target_s: float) -> Stretched:
    """Stretch mono `samples` towards `target_s` seconds."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or not len(samples):
        raise ValueError(f"expected non-empty mono audio, got shape {samples.shape}")
    if not (np.isfinite(target_s) and target_s > 0):
        raise ValueError(f"target duration must be a positive number, got {target_s}")

    wanted = target_s * sample_rate / len(samples)
    ratio = float(np.clip(wanted, MIN_RATIO, MAX_RATIO))
    # A target exactly on a limit must not be flagged because of float rounding.
    clamped = abs(wanted - ratio) > 1e-6

    if round(len(samples) * ratio) == len(samples):
        out = samples.copy()  # the vocoder would only add artefacts
    else:
        out = _phase_vocoder(samples, ratio)
        # Resynthesis can overshoot full scale, which would clip when saved.
        peak = float(np.abs(out).max())
        if peak > 1.0:
            out = out / peak
    return Stretched(out.astype(np.float32), sample_rate, ratio, clamped)


def stretch_file(source: Path | str, destination: Path | str, target_s: float) -> Stretched:
    """Stretch the mono wav `source` towards `target_s` seconds and save it."""
    samples, sample_rate = soundfile.read(source, dtype="float32")
    result = stretch(samples, sample_rate, target_s)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(destination, result.samples, sample_rate, subtype="PCM_16")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--seconds", type=float, required=True, help="target duration")
    args = parser.parse_args()

    result = stretch_file(args.source, args.destination, args.seconds)
    print(f"seconds={result.seconds:.3f} ratio={result.ratio:.3f} clamped={result.clamped}")


if __name__ == "__main__":
    main()
