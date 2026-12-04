"""Check the mechanics of the funk fixture and export dry listening examples."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


RATE = 48000
THREE_FINGERS = "03-fast-three-fingers"
PHRASE = "04-funk-phrase"
PATTERN = "axx-a-xax-xa-xxa"


def clip(path, start, duration):
    rate, waveform = wavfile.read(path)
    if waveform.ndim != 1 or not np.isfinite(waveform).all():
        raise ValueError(f"Invalid audio in {path}")
    first = round(rate * start)
    end = first + round(rate * duration)
    segment = resample_poly(waveform[first:end], 1, rate // RATE)
    segment[-144:] *= np.linspace(1., 0., 144)
    return segment


def rows(folder, name):
    with (folder / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def group(rows, stroke):
    return sorted((row for row in rows if int(row["stroke"]) == stroke),
                  key=lambda row: float(row["hit_s"]))


def check(folder):
    isolated = rows(folder, THREE_FINGERS)
    phrase = rows(folder, PHRASE)
    spans = []
    for stroke, action in enumerate(PATTERN, 1):
        hits = group(phrase, stroke)
        if action == "-":
            if hits:
                raise ValueError(f"Air stroke {stroke} contacted a string in {folder}")
            continue
        expected = [4, 3, 2] if stroke % 2 else [2, 3, 4]
        if [int(row["string"]) for row in hits] != expected:
            raise ValueError(f"Wrong contact order in stroke {stroke} of {folder}")
        if action == "a":
            if any(int(row["fret_at_hit"]) != 7 for row in hits):
                raise ValueError(f"The chord was not seated during stroke {stroke} in {folder}")
        else:
            for hit in hits:
                if int(hit["fret_at_hit"]) >= 0 or min(
                    float(hit[part]) for part in ("index_N", "middle_N", "ring_N")
                ) <= 0:
                    raise ValueError(f"Stroke {stroke} did not use three fingers over unstopped strings")
        spans.append(1000 * (float(hits[-1]["hit_s"]) - float(hits[0]["hit_s"])))
    print(f"{folder.name}: {len(spans)} sounded strokes, 4 air strokes")
    print(f"  First-to-last string contact: {min(spans):.1f}–{max(spans):.1f} ms")
    return float(group(isolated, 1)[0]["hit_s"])


def listening(args):
    onset = check(args.reference)
    check(args.finer)
    args.output.mkdir(parents=True, exist_ok=True)
    new = clip(args.reference / f"{THREE_FINGERS}.wav", onset - .006, .126)
    old = clip(args.baseline / "10-shared-pick-muted.wav", .050, .126)
    old_level = np.linalg.norm(old[:round(.082 * RATE)])
    new_level = np.linalg.norm(new[:round(.082 * RATE)])
    gap = np.zeros(round(.17 * RATE))
    comparison = np.concatenate((old * (new_level / old_level), gap, new, gap,
                                 old * (new_level / old_level), gap, new))
    wavfile.write(args.output / "01-old-new.wav", RATE,
                  (comparison * (.90 / np.max(np.abs(comparison)))).astype(np.float32))

    open_onset = float(group(rows(args.reference, "01-fast-open"), 1)[0]["hit_s"])
    single_onset = float(group(rows(args.reference, "02-fast-one-finger"), 1)[0]["hit_s"])
    open_clip = clip(args.reference / "01-fast-open.wav", open_onset - .007, .281)
    single = clip(args.reference / "02-fast-one-finger.wav", single_onset - .007, .281)
    multiple = clip(args.reference / f"{THREE_FINGERS}.wav", onset - .007, .281)
    comparison = np.concatenate((open_clip, gap, single, gap, multiple))
    wavfile.write(args.output / "02-open-one-three.wav", RATE,
                  (comparison * (.90 / np.max(np.abs(comparison)))).astype(np.float32))

    rate, dry = wavfile.read(args.reference / f"{PHRASE}.wav")
    phrase = clip(args.reference / f"{PHRASE}.wav", 0, len(dry) / rate)
    wavfile.write(args.output / "03-funk-phrase.wav", RATE,
                  (phrase * (.90 / np.max(np.abs(phrase)))).astype(np.float32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("finer", type=Path)
    parser.add_argument("output", type=Path)
    listening(parser.parse_args())
