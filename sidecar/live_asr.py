"""Live ASR for the script follower: audio in 0.5 s chunks, words out as soon as they are final.

Each pass runs faster-whisper on a rolling window that ends at the newest chunk. A word becomes final
once two passes in a row agree on it (local agreement: the longest common prefix of the two newest
hypotheses after the words already final, compared without case or punctuation). Final words go
straight into ScriptFollower in live mode, one at a time.

Silero VAD scores every chunk as it arrives (CPU, about 3 ms per chunk). It decides:
  - when a pass can be skipped: no word is waiting for agreement and no speech came in;
  - where the window is cut: in a pause, so that a word that is not final keeps its start;
  - when the follower hears of a pause: the time since the last final word and the last speech.

The window restarts KEEP_S before the newest chunk once every word heard is final and nothing has been
said since. In continuous speech it grows to MAX_WINDOW_S and is then cut in the last pause before the
words that are not final. Final words still inside the window are heard again and dropped from the new
hypothesis by their times. The final words before the window are Whisper's prompt.

Decoding is greedy at temperature 0 only. faster-whisper's default re-decodes a window it is unsure of
at five higher temperatures, five samples each: on streaming windows that took 2 s per pass on average
(9 s at worst, laptop-5090) and produced noise ("hmmmmmmm") that the next pass never agreed with.
Here the next pass is the fallback.

    asr = LiveASR(model)
    for chunk in chunks:            # float32 mono 16 kHz, 0.5 s each
        asr.add_audio(chunk)
        results = asr.step()        # follower results settled by this step
    results = asr.flush()           # end of speech

step() measures its own compute time (asr.last_compute_s) so a caller can place its results on a real
or simulated clock. Nothing here needs the whole recording: a pass sees only the audio received so far.

Run:  python bench/live_asr.py
"""

from __future__ import annotations

import time

import numpy as np
import torch

from sidecar.audio import SAMPLE_RATE, load_vad_model
from sidecar.script_follower import LONG_PAUSE_S, SHORT_PAUSE_S, ScriptFollower, normalize

CHUNK_S = 0.5
# Longest window before it is cut. The encoder costs the same for any window (it pads to 30 s);
# the decoder reads every word in the window again.
MAX_WINDOW_S = 12.0
# Audio kept before the newest chunk when the window restarts after a pause.
KEEP_S = 1.0
# Silero VAD: 512 samples (32 ms) per frame. A frame is speech from VAD_SPEECH up and quiet below
# VAD_QUIET (Silero's own hysteresis). The window is cut only in a quiet stretch of MIN_GAP_S or more.
VAD_FRAME = 512
VAD_SPEECH = 0.5
VAD_QUIET = 0.35
MIN_GAP_S = 0.15
# Whisper invents words in noise ("Thanks for watching!" while the grinder runs) and squeezes them into
# a few ms. A word with no speech frame under it that is shorter than this is dropped. A longer word
# with no speech under it is kept: that is usually a real word Whisper placed in the pause next to it.
MIN_WORD_S = 0.1
# Whisper leaves out a word cut by the end of the window until it hears all of it, so a pass also runs
# when speech ended this close to the end of the previous pass's window.
EDGE_S = 0.3
# A word of a new hypothesis that starts this much before the end of the final words is still new.
OVERLAP_S = 0.1
# Whisper often stops after the final words at the start of a window and leaves the rest out. When
# speech the VAD heard after the final words began this long ago and no pass has any word of it, the
# window is cut in the pause before that speech.
UNHEARD_S = 1.0
# Whisper may hear the last final words again with later times. Up to REPEAT_WORDS words at the start of
# a hypothesis that repeat the end of the final words, starting within REPEAT_S of it, are dropped.
REPEAT_WORDS = 5
REPEAT_S = 1.0
# Final words given to Whisper as its prompt (0: none). A prompt lets one misheard phrase repeat itself:
# with 30 words, "I've got a grander." became final once and was then heard 25 times in a row over
# 36 s of real speech (laptop-5090, medium).
PROMPT_WORDS = 0
# Cap on the tokens of one decode, against runaway repetition (speech is about 4 tokens per second).
TOKENS_PER_S = 10


class StreamingVAD:
    """Silero VAD over the audio in arrival order: one speech probability per 32 ms frame."""

    def __init__(self, model=None):
        self.model = model if model is not None else load_vad_model("cpu")
        self.model.reset_states()
        self.probs: list[float] = []    # frame i is clip time [i, i + 1) * VAD_FRAME / SAMPLE_RATE
        self.speech_end = 0.0           # end of the last speech frame
        self._rest = np.zeros(0, dtype=np.float32)

    def add(self, samples: np.ndarray) -> None:
        data = np.concatenate([self._rest, np.asarray(samples, dtype=np.float32).reshape(-1)])
        count = len(data) // VAD_FRAME
        with torch.no_grad():
            for i in range(count):
                prob = float(self.model(torch.from_numpy(data[i * VAD_FRAME:(i + 1) * VAD_FRAME]), SAMPLE_RATE))
                self.probs.append(prob)
                if prob >= VAD_SPEECH:
                    self.speech_end = len(self.probs) * VAD_FRAME / SAMPLE_RATE
        self._rest = data[count * VAD_FRAME:]

    def speech_onset(self, start: float, end: float) -> float | None:
        """Start of the first speech frame between clip times start and end (start if it is inside one).

        None if the frames there are scored and none is speech; start if none of them is scored yet.
        """
        frame_s = VAD_FRAME / SAMPLE_RATE
        first = int(start / frame_s)
        last = max(first + 1, int(np.ceil(end / frame_s)))
        if first >= len(self.probs):
            return start
        for i in range(first, min(last, len(self.probs))):
            if self.probs[i] >= VAD_SPEECH:
                return max(start, i * frame_s)
        return start if last > len(self.probs) else None

    def last_pause(self, start: float, end: float) -> float | None:
        """Middle of the last quiet stretch of MIN_GAP_S or more between clip times start and end."""
        frame_s = VAD_FRAME / SAMPLE_RATE
        first = max(0, int(np.ceil(start / frame_s)))
        last = min(len(self.probs), int(end / frame_s))
        need = max(1, round(MIN_GAP_S / frame_s))
        run = 0
        for i in range(last - 1, first - 2, -1):
            if i >= first and self.probs[i] < VAD_QUIET:
                run += 1
                continue
            if run >= need:  # quiet frames i + 1 .. i + run
                return (i + 1 + run / 2) * frame_s
            run = 0
        return None


class LiveASR:
    def __init__(self, model, follower: ScriptFollower | None = None, *, vad: StreamingVAD | None = None,
                 beam_size: int = 1, max_window_s: float = MAX_WINDOW_S, prompt_words: int = PROMPT_WORDS):
        self.model = model
        self.follower = follower if follower is not None else ScriptFollower()
        self.vad = vad if vad is not None else StreamingVAD()
        self.beam_size = beam_size
        self.max_window_s = max_window_s
        self.prompt_words = prompt_words
        self._audio = np.zeros(0, dtype=np.float32)  # the window: clip time self._start to self.now
        self._unscored: list[np.ndarray] = []         # chunks the VAD has not scored yet
        self._start = 0.0
        self.now = 0.0              # clip time of the end of the audio received
        self._seen = 0.0            # self.now at the previous step
        self.final: list[dict] = []     # every final word, in order
        self._pending: list[dict] = []  # the previous pass's words after the final ones
        self.passes = 0
        self.skipped = 0
        self.forced = 0             # words made final unagreed because the window had to be cut
        self.dropped = 0            # hypothesis words dropped as heard in noise (MIN_WORD_S)
        self.restarts = 0           # windows cut because Whisper left speech out (UNHEARD_S)
        self.window_s = 0.0         # summed window length over the passes
        self.compute_s = 0.0
        self.last_compute_s = 0.0

    @property
    def final_end(self) -> float:
        return self.final[-1]["end"] if self.final else 0.0

    def add_audio(self, samples: np.ndarray) -> None:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        self._audio = np.concatenate([self._audio, samples])
        self._unscored.append(samples)
        self.now += len(samples) / SAMPLE_RATE

    def step(self) -> list[dict]:
        """Score the new audio, run a pass if it can change anything. Returns the follower results."""
        began = time.perf_counter()
        results: list[dict] = []
        self._score()
        if self._pending or self.vad.speech_end > self._seen - EDGE_S:
            self.passes += 1
            self.window_s += self.now - self._start
            hypothesis = self._transcribe()
            agreed = self._agree(self._pending, hypothesis)
            self._pending = hypothesis[agreed:]
            self._finalize(hypothesis[:agreed], results)
        else:
            self.skipped += 1
        self._seen = self.now
        if not self._pending:
            self._signal_pause(results)
        self._trim(results)
        self._clock(began)
        return results

    def flush(self) -> list[dict]:
        """The audio has ended: what is pending becomes final, then the follower reports everything."""
        began = time.perf_counter()
        results: list[dict] = []
        self._finalize(self._pending, results)
        self._pending = []
        results += self.follower.flush()
        self._clock(began)
        return results

    # ---- internals -------------------------------------------------------------------------------

    def _clock(self, began: float) -> None:
        self.last_compute_s = time.perf_counter() - began
        self.compute_s += self.last_compute_s

    def _score(self) -> None:
        if self._unscored:
            self.vad.add(np.concatenate(self._unscored))
            self._unscored = []

    def _finalize(self, words: list[dict], results: list[dict]) -> None:
        for word in words:
            word["final_at"] = round(self.now, 3)  # audio received when it became final
            self.final.append(word)
            results += self.follower.feed([word])

    def _transcribe(self) -> list[dict]:
        prompt = []
        for word in reversed(self.final if self.prompt_words else []):  # the final words before the window
            if word["end"] <= self._start + OVERLAP_S:
                prompt.append(word["word"])
                if len(prompt) == self.prompt_words:
                    break
        window_s = len(self._audio) / SAMPLE_RATE
        pieces, _ = self.model.transcribe(
            self._audio, language="en", beam_size=self.beam_size, temperature=0.0,
            word_timestamps=True, condition_on_previous_text=False, vad_filter=False,
            initial_prompt=" ".join(reversed(prompt)) or None,
            max_new_tokens=int(TOKENS_PER_S * window_s) + 16)
        words = []
        for piece in pieces:  # lazy generator: decoding happens here
            for word in piece.words or []:
                text = word.word.strip()
                if not normalize(text):
                    continue
                start = min(self._start + word.start, self.now)
                end = min(self._start + word.end, self.now)
                # Whisper often stretches the first word of a window back over the quiet before it:
                # the word starts where the VAD first hears speech inside it.
                onset = self.vad.speech_onset(start, end)
                if onset is None and end - start < MIN_WORD_S:
                    self.dropped += 1
                    continue
                words.append({"word": text, "start": round(onset if onset is not None else start, 3),
                              "end": round(end, 3), "probability": round(float(word.probability), 3)})
        return self._new_words(words)

    def _new_words(self, words: list[dict]) -> list[dict]:
        """Drop the words of a hypothesis that are final words heard again."""
        if not self.final:
            return words
        end = self.final_end
        words = [w for w in words if w["start"] >= end - OVERLAP_S]
        if words and words[0]["start"] < end + REPEAT_S:
            tail = [normalize(w["word"]) for w in self.final[-REPEAT_WORDS:]]
            head = [normalize(w["word"]) for w in words[:REPEAT_WORDS]]
            for size in range(min(len(tail), len(head)), 0, -1):
                if head[:size] == tail[-size:]:
                    return words[size:]
        return words

    @staticmethod
    def _agree(previous: list[dict], current: list[dict]) -> int:
        """Length of the common prefix of two hypotheses (compared normalised)."""
        count = 0
        for a, b in zip(previous, current):
            if normalize(a["word"]) != normalize(b["word"]):
                break
            count += 1
        return count

    def _signal_pause(self, results: list[dict]) -> None:
        if self.final:
            silence = self.now - max(self.final_end, self.vad.speech_end)
            if silence >= SHORT_PAUSE_S:
                results += self.follower.pause(min(silence, LONG_PAUSE_S))

    def _trim(self, results: list[dict]) -> None:
        unheard = None if self._pending else self.vad.speech_onset(self.final_end + EDGE_S, self.now)
        if not self._pending and self.vad.speech_end <= self.final_end + EDGE_S:
            # Every word heard is final and nothing has been said since: restart the window.
            cut = max(self.final_end, self.vad.speech_end, self.now - KEEP_S)
        elif unheard is not None and unheard < self.now - UNHEARD_S and unheard > self._start:
            # Speech after the final words that no pass heard: start the window just before it.
            pause = self.vad.last_pause(max(self._start, self.final_end - OVERLAP_S), unheard)
            cut = pause if pause is not None else max(self.final_end, self._start)
            self.restarts += 1
        elif self.now - self._start > self.max_window_s:
            limit = self._pending[0]["start"] - OVERLAP_S if self._pending else self.now
            pause = self.vad.last_pause(self._start, limit)
            cut = pause if pause is not None else self.final_end
            cut = max(cut, self.now - self.max_window_s)
        else:
            return
        cut = min(cut, self.now)
        if cut <= self._start:
            return
        # A word that is not final and starts before the cut would lose its start: make it final now.
        forced = 0
        while forced < len(self._pending) and self._pending[forced]["start"] < cut:
            forced += 1
        if forced:
            self.forced += forced
            self._finalize(self._pending[:forced], results)
            self._pending = self._pending[forced:]
        drop = round((cut - self._start) * SAMPLE_RATE)
        self._audio = self._audio[drop:]
        self._start += drop / SAMPLE_RATE
