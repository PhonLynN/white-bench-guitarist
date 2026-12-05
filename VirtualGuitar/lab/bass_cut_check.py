"""Verify bass-string coverage and make dry range and damping comparisons."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from dead_strum_check import PATTERN, rms, write
from funk_check import RATE, clip, group, rows


MID = "01-mid-wide"
BASS = "02-bass-wide"
SOFT = "03-bass-yielding"
FULL = "04-full-yielding"
RHYTHM = "05-bass-rhythm"
CASES = (
    (MID, (4, 3, 2), "xx"),
    (BASS, (6, 5, 4), "xx"),
    (SOFT, (6, 5, 4), "xx"),
    (FULL, (6, 5, 4, 3, 2, 1), "xx"),
    (RHYTHM, (6, 5, 4), PATTERN),
)


def timed_stroke(folder, take, stroke):
    hits = group(rows(folder, take), stroke)
    return float(hits[0]["hit_s"]), float(hits[-1]["hit_s"])


def amplitude_ratio(rate, signal, first, last):
    head = signal[round(first*rate):round((last+.007)*rate)]
    tail = signal[round((last+.020)*rate):round((last+.075)*rate)]
    return 20 * np.log10(rms(tail) / rms(head))


def verify(folder):
    print(folder.name)
    for take, sequence, pattern in CASES:
        contacts = rows(folder, take)
        for stroke, action in enumerate(pattern, 1):
            hits = group(contacts, stroke)
            expected = () if action == "-" else (sequence if stroke % 2 else sequence[::-1])
            if tuple(int(hit["string"]) for hit in hits) != expected:
                raise ValueError(f"Unexpected string coverage in {take}, stroke {stroke}")
            for hit in hits:
                loads = (float(hit[finger]) for finger in ("index_N", "middle_N", "ring_N"))
                if int(hit["fret_at_hit"]) >= 0 or min(loads) <= 0:
                    raise ValueError(f"Expected three fingers on unstopped strings in {take}, stroke {stroke}")
        rate, audio = wavfile.read(folder / f"{take}.wav")
        tail = [amplitude_ratio(rate, audio, *timed_stroke(folder, take, stroke)) for stroke in (1, 2)]
        print(f"  {take}: strings {sequence}, down/up tail versus attack: {tail[0]:+.1f}, {tail[1]:+.1f} dB")


def matched_strokes(folder, first, second, output):
    intervals = []
    gap = np.zeros(round(.150 * RATE))
    for stroke in (1, 2):
        for take in (first, second):
            onset, last = timed_stroke(folder, take, stroke)
            audio = clip(folder / f"{take}.wav", onset-.005, .127)
            head = audio[round(.005*RATE):round((last-onset+.012)*RATE)]
            intervals.extend((audio / rms(head), gap))
        intervals.append(gap)
    write(output, np.concatenate(intervals))


def whole(folder, take, output):
    rate, audio = wavfile.read(folder / f"{take}.wav")
    write(output, clip(folder / f"{take}.wav", .08, len(audio)/rate-.08))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("finer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.reference)
    verify(args.finer)
    args.output.mkdir(parents=True, exist_ok=True)
    matched_strokes(args.reference, MID, BASS, args.output / "01-mid-vs-bass.wav")
    matched_strokes(args.reference, BASS, SOFT, args.output / "02-bass-pad-ab.wav")
    whole(args.reference, RHYTHM, args.output / "03-bass-only-rhythm.wav")
    whole(args.reference, FULL, args.output / "04-six-string-cut.wav")
