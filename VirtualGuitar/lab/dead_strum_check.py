"""Verify the cut-strum contacts and make a dry A/B and a muted-only phrase."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from funk_check import RATE, clip, group, rows


POINT = "01-point-contact"
PAD = "02-wide-pad-contact"
PHRASE = "03-dead-strum-only"
PATTERN = "xxxx-x-xxx-xx-xx"


def rms(signal):
    return float(np.sqrt(np.mean(signal * signal)))


def verify(folder):
    traces = rows(folder, PHRASE)
    for stroke, action in enumerate(PATTERN, 1):
        hits = group(traces, stroke)
        expected = [] if action == "-" else ([4, 3, 2] if stroke % 2 else [2, 3, 4])
        if [int(hit["string"]) for hit in hits] != expected:
            raise ValueError(f"Unexpected pick contacts on stroke {stroke} in {folder}")
        for hit in hits:
            if int(hit["fret_at_hit"]) >= 0 or min(
                float(hit[finger]) for finger in ("index_N", "middle_N", "ring_N")
            ) <= 0:
                raise ValueError(f"Invalid fretting or damping contact on stroke {stroke} in {folder}")
    print(f"{folder.name}: {PATTERN.count('x')} muted strokes and {PATTERN.count('-')} air strokes")
    for take in (POINT, PAD):
        contacts = rows(folder, take)
        rate, audio = wavfile.read(folder / f"{take}.wav")
        for stroke in (1, 2):
            onset = float(group(contacts, stroke)[0]["hit_s"])
            head = audio[round(onset * rate):round((onset + .016) * rate)]
            tail = audio[round((onset + .04) * rate):round((onset + .07) * rate)]
            level = 20 * np.log10(rms(tail) / rms(head))
            print(f"  {take} {'down' if stroke == 1 else 'up'} tail/head = {level:+.1f} dB")


def write(path, waveform):
    if not np.isfinite(waveform).all() or np.max(np.abs(waveform)) <= 0:
        raise ValueError(f"Invalid output for {path}")
    wavfile.write(path, RATE, (waveform * (.85 / np.max(np.abs(waveform)))).astype(np.float32))


def listening(reference, output):
    output.mkdir(parents=True, exist_ok=True)
    comparison = []
    gap = np.zeros(round(.125 * RATE))
    for stroke in (1, 2):
        for take in (POINT, PAD):
            onset = float(group(rows(reference, take), stroke)[0]["hit_s"])
            audio = clip(reference / f"{take}.wav", onset - .005, .125)
            head = audio[round(.005*RATE):round(.021*RATE)]
            comparison.extend((audio / rms(head), gap))
        comparison.append(gap)
    write(output / "01-point-vs-pad.wav", np.concatenate(comparison))

    rate, phrase = wavfile.read(reference / f"{PHRASE}.wav")
    write(output / "02-chik-only.wav", clip(reference / f"{PHRASE}.wav", 0, len(phrase) / rate))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("finer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.reference)
    verify(args.finer)
    listening(args.reference, args.output)
