"""Find which script line is being spoken, from rolling ASR text.

ASR segments do not line up with script lines, so the follower works on a stream of
words. It splits the words not yet reported into script lines and unmatched (ad-lib)
words. Skipped and repeated lines need no special handling: every line is a candidate
at every position. A weak match counts only if the line is next in script order.

Two ways to use it:
  live      ScriptFollower().feed(words) and .pause(seconds). A line is reported as
            soon as it sounds finished, or after a few more words, or after a pause.
  offline   follow(words). Waits for more words before deciding, which places line
            boundaries better.

Results are {"line_id", "confidence", "start", "end", "text"}. line_id is the line
number in the script file, or None for speech that matches no line.

Run:  python -m sidecar.script_follower   (out/transcript.json -> out/follower_real.json)
"""

import json
import re
from pathlib import Path

from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "samples" / "script_en.txt"
OUT_DIR = ROOT / "out"

# Similarity (0..1) a stretch of speech needs to count as a script line.
THRESHOLD = 0.60
# Below this, it counts only if the line is one of the next NEXT_LINES in the script.
STRONG = 0.65
NEXT_LINES = 2
# Used to choose between ways of splitting the words: a line match is worth
# (similarity - BASELINE) * (characters heard + characters in the line).
BASELINE = 0.50
# Words that must follow a matched line before it is reported.
LIVE_LOOKAHEAD = 4
OFFLINE_LOOKAHEAD = 8
# Live only: report a line at once when it is this similar, about as long as the
# script line, and ends on the line's last word.
FINISHED_CONFIDENCE = 0.80
FINISHED_LENGTH = 0.85
FINISHED_LAST_WORD = 0.70
# Live only: after a short pause, report a line that is about as long as the script
# line. After a long pause, report it whatever its length.
SHORT_PAUSE_S = 0.5
LONG_PAUSE_S = 1.5
PAUSE_LENGTH = 0.80


def normalize(text: str) -> str:
    """Lower case, without punctuation. Hyphens split words ("2-year" -> "2 year")."""
    text = text.lower().replace("'", "").replace("’", "")
    return " ".join(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text))


def load_script(path: Path | str = SCRIPT_PATH) -> dict[int, str]:
    """Return {line number: text} for every non-blank line of the script."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return {number: line.strip() for number, line in enumerate(lines, 1) if line.strip()}


class ScriptFollower:
    def __init__(self, script: dict[int, str] | None = None, threshold: float = THRESHOLD,
                 lookahead: int = LIVE_LOOKAHEAD, live: bool = True):
        script = load_script() if script is None else script
        self.line_ids = list(script)
        self.lines = [normalize(script[i]) for i in self.line_ids]
        self.threshold = threshold
        self.lookahead = lookahead
        self.live = live
        # Longest stretch of words tried against one line (ASR may split or add words).
        self.max_span = int(max(len(line.split()) for line in self.lines) * 1.4) + 1
        self._words: list[dict] = []    # heard, not yet reported
        self._unmatched: list[dict] = []  # ad-lib words waiting to be reported together
        self._offset = 0                # position of _words[0] in the whole stream
        self._last = -1                 # script position of the last line reported
        self._cache: dict[tuple[int, int], tuple] = {}

    def match(self, text: str, start: float = 0.0, end: float = 0.0) -> dict:
        """Match one piece of text, taken as a whole, against the script."""
        line_id, confidence = self._best_line(normalize(text))
        if not self._accepts(line_id, confidence):
            line_id = None
        return {"line_id": line_id, "confidence": round(confidence, 3), "start": start, "end": end, "text": text}

    def feed(self, words: list[dict]) -> list[dict]:
        """Add ASR words ({"word", "start", "end"}) and return the results now settled."""
        results = []
        for word in words:
            self._words.append(word)
            self._settle(results)
        return results

    def pause(self, seconds: float) -> list[dict]:
        """Nothing has been said for `seconds` since the last word. Live use only."""
        results = []
        if self.live:
            self._settle(results, silence=seconds)
        return results

    def flush(self) -> list[dict]:
        """The speech has ended: report everything still held back."""
        results = []
        self._settle(results, final=True)
        self._report_unmatched(results)
        return results

    def _best_line(self, text: str) -> tuple[int | None, float]:
        if not text:
            return None, 0.0
        _, score, index = process.extractOne(text, self.lines, scorer=fuzz.ratio)
        return self.line_ids[index], score / 100

    def _accepts(self, line_id: int | None, confidence: float) -> bool:
        if line_id is None or confidence < self.threshold:
            return False
        if confidence >= STRONG:
            return True
        return 0 < self.line_ids.index(line_id) - self._last <= NEXT_LINES

    def _span(self, first: int, last: int) -> tuple:
        """(text, line_id, confidence) of reading words[first:last] as one line."""
        key = (self._offset + first, self._offset + last)
        if key not in self._cache:
            text = normalize(" ".join(w["word"] for w in self._words[first:last]))
            self._cache[key] = (text, *self._best_line(text))
        return self._cache[key]

    def _split(self) -> list[tuple]:
        """Best split of the held words, as pieces (word count, line_id, confidence)."""
        count = len(self._words)
        total = [0.0] * (count + 1)  # best value of words[i:]
        piece = [None] * count
        for i in range(count - 1, -1, -1):
            total[i], piece[i] = total[i + 1], (1, None, 0.0)  # words[i] matches nothing
            for j in range(i + 1, min(count, i + self.max_span) + 1):
                text, line_id, confidence = self._span(i, j)
                if not self._accepts(line_id, confidence):
                    continue
                length = len(text) + len(self.lines[self.line_ids.index(line_id)])
                value = (confidence - BASELINE) * length + total[j]
                if value > total[i]:
                    total[i], piece[i] = value, (j - i, line_id, confidence)
        pieces, i = [], 0
        while i < count:
            pieces.append(piece[i])
            i += piece[i][0]
        return pieces

    def _ready(self, skip: int, size: int, line_id: int, confidence: float, silence: float) -> bool:
        """May the line at words[skip:skip + size] be reported now?"""
        rest = len(self._words) - skip - size
        if rest >= self.lookahead:
            return True
        if not self.live:
            return False
        if silence >= LONG_PAUSE_S:
            return True
        if rest:
            return False
        text = self._span(skip, skip + size)[0]
        line = self.lines[self.line_ids.index(line_id)]
        length = len(text) / len(line)
        if silence >= SHORT_PAUSE_S and length >= PAUSE_LENGTH:
            return True
        return (confidence >= FINISHED_CONFIDENCE and length >= FINISHED_LENGTH
                and fuzz.ratio(text.split()[-1], line.split()[-1]) / 100 >= FINISHED_LAST_WORD)

    def _settle(self, results: list[dict], final: bool = False, silence: float = 0.0) -> None:
        while self._words:
            pieces = self._split()
            skip = 0  # unmatched words in front of the first line
            for size, line_id, confidence in pieces:
                if line_id is not None:
                    break
                skip += size
            else:
                size, line_id, confidence = 0, None, 0.0

            if line_id is not None and (final or self._ready(skip, size, line_id, confidence, silence)):
                self._unmatched += self._take(skip)
                self._report_unmatched(results)
                results.append(self._result(line_id, confidence, self._take(size)))
                self._last = self.line_ids.index(line_id)
            elif pieces[0][1] is None and (final or len(self._words) >= self.max_span):
                # No line can start at words[0] any more.
                self._unmatched += self._take(1)
            else:
                return

    def _take(self, count: int) -> list[dict]:
        words, self._words = self._words[:count], self._words[count:]
        self._offset += count
        self._cache = {key: value for key, value in self._cache.items() if key[0] >= self._offset}
        return words

    def _report_unmatched(self, results: list[dict]) -> None:
        if self._unmatched:
            text = normalize(" ".join(w["word"] for w in self._unmatched))
            results.append(self._result(None, self._best_line(text)[1], self._unmatched))
            self._unmatched = []

    @staticmethod
    def _result(line_id: int | None, confidence: float, words: list[dict]) -> dict:
        return {
            "line_id": line_id,
            "confidence": round(confidence, 3),
            "start": words[0]["start"],
            "end": words[-1]["end"],
            "text": " ".join(w["word"] for w in words),
        }


def follow(words: list[dict], script: dict[int, str] | None = None) -> list[dict]:
    """Run the follower offline over a whole word stream."""
    follower = ScriptFollower(script, lookahead=OFFLINE_LOOKAHEAD, live=False)
    return follower.feed(words) + follower.flush()


def stream(words: list[dict], script: dict[int, str] | None = None,
           arrivals: list[float] | None = None) -> list[tuple[float, dict]]:
    """Replay a recorded word stream through the live follower: [(decision time, result)].

    A word arrives when it ends, or at arrivals[i] if given. A pause is signalled only
    once that much time has passed with no new word being spoken, which a live voice
    activity detector would know; no later word is used.
    """
    follower = ScriptFollower(script)
    arrivals = [word["end"] for word in words] if arrivals is None else arrivals
    decisions, now = [], 0.0
    for i, word in enumerate(words):
        now = arrivals[i]
        decisions += [(now, result) for result in follower.feed([word])]
        following = words[i + 1] if i + 1 < len(words) else None
        for seconds in (SHORT_PAUSE_S, LONG_PAUSE_S):
            at = word["end"] + seconds
            if following is None or following["start"] > at:
                decisions += [(max(at, now), result) for result in follower.pause(seconds)]
    last = max(now, words[-1]["end"] + LONG_PAUSE_S) if words else 0.0
    return decisions + [(last, result) for result in follower.flush()]


def main() -> None:
    transcript = json.loads((OUT_DIR / "transcript.json").read_text(encoding="utf-8"))
    words = [word for segment in transcript["segments"] for word in segment["words"]]
    script = load_script()
    results = follow(words, script)
    for result in results:
        result["script"] = script.get(result["line_id"])

    path = OUT_DIR / "follower_real.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    matched = [r for r in results if r["line_id"] is not None]
    print(f"wrote {path}")
    print(f"matched={len(matched)} unmatched={len(results) - len(matched)} "
          f"distinct_lines={len({r['line_id'] for r in matched})}/{len(script)}")


if __name__ == "__main__":
    main()
