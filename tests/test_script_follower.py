"""Script follower on synthetic transcripts made from the real script.

The follower gets only a word stream: no line or segment boundaries.
"""

import random

import pytest

from sidecar.script_follower import ScriptFollower, follow, load_script

SEEDS = range(10)
DROP_RATE = 0.10
SUBSTITUTE_RATE = 0.10
ADLIBS = [
    "Oh look, my cat just jumped up onto the table again.",
    "Sorry, someone is ringing the doorbell, give me a moment.",
    "Wow, the weather outside has been absolutely terrible all week.",
    "Did anybody else watch the football match yesterday evening?",
    "Hang on, my phone is buzzing, I think that's my mum.",
    "I skipped lunch today so I'm honestly starving right now.",
    "Can you all hear me okay, or is the microphone playing up?",
    "My neighbour is drilling something, apologies for the noise.",
    "Shout out to Sarah who is watching from Manchester!",
    "Let me just adjust this lamp because it's shining in my eyes.",
]


@pytest.fixture(scope="module")
def script():
    return load_script()


def timed(sentences):
    """[(label, [word, ...])] -> (word stream, [(label, start, end)])."""
    words, spans, clock = [], [], 0.0
    for label, tokens in sentences:
        start = clock
        for token in tokens:
            words.append({"word": token, "start": round(clock, 2), "end": round(clock + 0.3, 2)})
            clock += 0.35
        spans.append((label, start, clock))
        clock += 0.6
    return words, spans


def corrupt(text, vocabulary, rng):
    tokens = text.split()
    noisy = []
    for token in tokens:
        roll = rng.random()
        if roll < DROP_RATE:
            continue
        noisy.append(rng.choice(vocabulary) if roll < DROP_RATE + SUBSTITUTE_RATE else token)
    return noisy or tokens[:1]


def synthetic(script, seed):
    """Whole script with word errors, 2 skipped lines and 2 ad-libs."""
    rng = random.Random(seed)
    vocabulary = sorted({token for line in script.values() for token in line.split()})
    skipped = set(rng.sample(list(script), 2))
    sentences = [(i, corrupt(text, vocabulary, rng)) for i, text in script.items() if i not in skipped]
    for adlib in rng.sample(ADLIBS, 2):
        sentences.insert(rng.randrange(len(sentences) + 1), (None, corrupt(adlib, vocabulary, rng)))
    return timed(sentences)


def label_of(results, start, end):
    """The line_id reported for most of the time between start and end."""
    overlap = {}
    for result in results:
        shared = min(end, result["end"]) - max(start, result["start"])
        if shared > 0:
            overlap[result["line_id"]] = overlap.get(result["line_id"], 0.0) + shared
    return max(overlap, key=overlap.get) if overlap else None


@pytest.fixture(scope="module")
def runs(script):
    outcomes = []
    for seed in SEEDS:
        words, spans = synthetic(script, seed)
        outcomes.append((spans, follow(words, script)))
    return outcomes


def test_line_accuracy(runs):
    hits = [label_of(results, start, end) == label
            for spans, results in runs for label, start, end in spans if label is not None]
    accuracy = sum(hits) / len(hits)
    print(f"line accuracy {accuracy:.4f} ({sum(hits)}/{len(hits)})")
    assert accuracy >= 0.95


def test_adlibs_return_null(runs):
    hits = [label_of(results, start, end) is None
            for spans, results in runs for label, start, end in spans if label is None]
    assert len(hits) == 2 * len(SEEDS)
    rate = sum(hits) / len(hits)
    print(f"ad-lib null rate {rate:.4f} ({sum(hits)}/{len(hits)})")
    assert rate >= 0.90


def test_lines_are_not_reported_twice(runs):
    """A line reported twice would play its Korean audio twice."""
    for spans, results in runs:
        spoken = sum(label is not None for label, _, _ in spans)
        reported = sum(result["line_id"] is not None for result in results)
        assert reported <= spoken * 1.02


def test_repeated_and_backward_lines(script):
    order = [14, 15, 15, 16, 4, 5, 49, 50, 49]
    words, _ = timed([(i, script[i].split()) for i in order])
    assert [r["line_id"] for r in follow(words, script)] == order


def test_result_shape_and_streaming(script):
    follower = ScriptFollower(script)
    words, spans = timed([(i, script[i].split()) for i in (4, 5, 6)])
    early = follower.feed(words)
    assert early and early[0]["line_id"] == 4  # reported before the speech ends
    assert {"line_id", "confidence", "start", "end"} <= early[0].keys()
    assert early[0]["start"] == spans[0][1]
    assert 0.0 <= early[0]["confidence"] <= 1.0
    assert [r["line_id"] for r in early + follower.flush()] == [4, 5, 6]


def test_match_single_window(script):
    follower = ScriptFollower(script)
    assert follower.match("cleaning is super easy")["line_id"] == 26
    assert follower.match(ADLIBS[0])["line_id"] is None
    assert follower.match("")["line_id"] is None
