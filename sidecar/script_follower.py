"""Find which script line is being spoken, from rolling ASR text.

ASR segments do not line up with script lines, so the follower works on a stream of
words. It splits the words not yet reported into script lines and unmatched (ad-lib)
words, and reports a line once a few more words have arrived after it. Skipped and
repeated lines need no special handling: every line is a candidate at every position.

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
# Used to choose between ways of splitting the words: a line match is worth
# (similarity - BASELINE) * (characters heard + characters in the line).
BASELINE = 0.50
# Words that must follow a matched line before it is reported.
LOOKAHEAD = 8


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
                 lookahead: int = LOOKAHEAD):
        script = load_script() if script is None else script
        self.line_ids = list(script)
        self.lines = [normalize(script[i]) for i in self.line_ids]
        self.threshold = threshold
        self.lookahead = lookahead
        # Longest stretch of words tried against one line (ASR may split or add words).
        self.max_span = int(max(len(line.split()) for line in self.lines) * 1.4) + 1
        self._words: list[dict] = []    # heard, not yet reported
        self._unmatched: list[dict] = []  # ad-lib words waiting to be reported together
        self._offset = 0                # position of _words[0] in the whole stream
        self._cache: dict[tuple[int, int], tuple] = {}

    def match(self, text: str, start: float = 0.0, end: float = 0.0) -> dict:
        """Match one piece of text, taken as a whole, against the script."""
        line_id, confidence = self._best_line(normalize(text))
        if confidence < self.threshold:
            line_id = None
        return {"line_id": line_id, "confidence": round(confidence, 3), "start": start, "end": end, "text": text}

    def feed(self, words: list[dict]) -> list[dict]:
        """Add ASR words ({"word", "start", "end"}) and return the results now settled."""
        results = []
        for word in words:
            self._words.append(word)
            self._settle(results, final=False)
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

    def _span(self, first: int, last: int) -> tuple:
        """(value, line_id, confidence) of reading words[first:last] as one line."""
        key = (self._offset + first, self._offset + last)
        if key not in self._cache:
            text = normalize(" ".join(w["word"] for w in self._words[first:last]))
            line_id, confidence = self._best_line(text)
            value = None
            if confidence >= self.threshold:
                length = len(text) + len(self.lines[self.line_ids.index(line_id)])
                value = (confidence - BASELINE) * length
            self._cache[key] = (value, line_id, confidence)
        return self._cache[key]

    def _first_piece(self) -> tuple:
        """Best split of the held words; return its first piece as (word count, line_id, confidence)."""
        count = len(self._words)
        total = [0.0] * (count + 1)  # best value of words[i:]
        piece = [None] * count
        for i in range(count - 1, -1, -1):
            total[i], piece[i] = total[i + 1], (1, None, 0.0)  # words[i] matches nothing
            for j in range(i + 1, min(count, i + self.max_span) + 1):
                value, line_id, confidence = self._span(i, j)
                if value is not None and value + total[j] > total[i]:
                    total[i], piece[i] = value + total[j], (j - i, line_id, confidence)
        return piece[0]

    def _settle(self, results: list[dict], final: bool) -> None:
        while self._words:
            size, line_id, confidence = self._first_piece()
            if not final:
                if line_id is None:
                    # A line starting here may not have been heard in full yet.
                    if len(self._words) < self.max_span:
                        return
                elif len(self._words) - size < self.lookahead:
                    return
            words, self._words = self._words[:size], self._words[size:]
            self._offset += size
            self._cache = {key: value for key, value in self._cache.items() if key[0] >= self._offset}
            if line_id is None:
                self._unmatched += words
            else:
                self._report_unmatched(results)
                results.append(self._result(line_id, confidence, words))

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
    """Run the follower over a whole word stream."""
    follower = ScriptFollower(script)
    return follower.feed(words) + follower.flush()


def main() -> None:
    transcript = json.loads((OUT_DIR / "transcript.json").read_text(encoding="utf-8"))
    words = [word for segment in transcript["segments"] for word in segment["words"]]
    script = load_script()
    follower = ScriptFollower(script)

    results, delays = [], []
    for word in words:  # one word at a time, to measure how late each line is reported
        for result in follower.feed([word]):
            results.append(result)
            if result["line_id"] is not None:
                delays.append(word["end"] - result["end"])
    results += follower.flush()
    for result in results:
        result["script"] = script.get(result["line_id"])

    path = OUT_DIR / "follower_real.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    matched = [r for r in results if r["line_id"] is not None]
    delays.sort()
    print(f"wrote {path}")
    print(f"matched={len(matched)} unmatched={len(results) - len(matched)} "
          f"distinct_lines={len({r['line_id'] for r in matched})}/{len(script)}")
    if delays:
        print(f"report delay after line end (s): median={delays[len(delays) // 2]:.1f} "
              f"p90={delays[int(len(delays) * 0.9)]:.1f} max={delays[-1]:.1f}")


if __name__ == "__main__":
    main()
