"""Verify that landing time and the holding load can be controlled independently."""

import argparse
from pathlib import Path

import numpy as np
import soundfile
from scipy.io import wavfile

from technique_check import listening_clips, peak, pitch, window


CASES = (
    ("01-fast-light", 3.2, 5),
    ("02-soft-light", 3.2, 5),
    ("03-soft-firm", 5.4, 5),
    ("04-soft-too-light", .4, -1),
)


def validate(folder):
    print(folder.name)
    takes = {}
    press_peaks = []
    for name, goal, fret in CASES:
        trace = np.genfromtxt(folder / f"{name}.csv", delimiter=",", names=True)
        rate, signal = wavfile.read(folder / f"{name}.wav")
        if not np.isfinite(signal).all() or not np.all(trace["converged"]):
            raise ValueError(f"Unresolved contact in {name}")
        resting = window(trace, .60, .70)
        # Below fret support the string is more compliant and settles more slowly.
        settled = window(trace, 1.35, 1.47) if fret < 0 else resting
        force = np.mean(settled["finger_N"])
        if not np.all(trace["goal_N"] == goal) or abs(force - goal) > .08:
            raise ValueError(f"Held force is {force:.3f} N, expected {goal} N")
        if np.mean(resting["fret"] == fret) < .99 or np.mean(window(trace, .84, 1.25)["fret"] == fret) < .98:
            raise ValueError(f"Wrong supporting fret in {name}")
        if np.max(window(trace, 0, .70)["pick_N"]) != 0 or np.max(trace["pick_N"]) < .05:
            raise ValueError(f"The pick must only contact the string after the press in {name}")
        press_peaks.append(peak(signal, rate, .10, .69))
        note = f"fret {fret}, {pitch(signal, rate, .84, 1.25, fret):.1f} Hz" if fret >= 0 else "no fret support"
        print(f"  {name}: {force:.2f} N, {note}")
        takes[name] = (rate, signal)
    reduction = 20 * np.log10(press_peaks[1] / press_peaks[0])
    if reduction > -8 or abs(20 * np.log10(press_peaks[2] / press_peaks[1])) > 1:
        raise ValueError("Landing sound does not respond independently of target force")
    print(f"  Softer landing at the same target force: {reduction:+.1f} dB before picking")
    return takes


def export(takes, output):
    output.mkdir(parents=True, exist_ok=True)
    clips = listening_clips(takes)
    gain = .89 / max(float(np.max(np.abs(clip))) for clip in clips.values())
    gap = np.zeros(round(.42 * 44100))
    parts = []
    for name, clip in clips.items():
        soundfile.write(output / f"{name}.wav", gain * clip, 44100, subtype="PCM_24")
        parts.extend((clip, gap))
    soundfile.write(output / "00-fret-press.wav", gain * np.concatenate(parts[:-1]), 44100, subtype="PCM_24")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("finer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = validate(args.reference)
    validate(args.finer)
    export(reference, args.output)
