"""Verify the shared performance and export Player Telecaster DI comparisons."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from instrument_check import RATE, load, rms, sweeps


SETTINGS = (
    "01-bridge", "02-parallel", "03-neck", "04-bridge-tone-2", "05-bridge-volume-5",
    "06-bridge-higher-cable-capacitance",
)


def listen(source, reference, output):
    trim = .056
    contacts = sweeps(source / "telecaster-contacts.csv")
    base = sweeps(reference / "six-string-new-instrument.csv")
    if contacts != base:
        raise ValueError("The Telecaster readout changed the mechanical performance")
    first_open = min(float(row["hit_s"]) for row in contacts if row["stroke"] == "3") - trim
    last_open = max(float(row["hit_s"]) for row in contacts if row["stroke"] == "3") - trim
    audio = {key: load(source / f"{key}.wav", trim) for key in SETTINGS}
    length = len(audio[SETTINGS[0]])
    if len({len(signal) for signal in audio.values()}) != 1:
        raise ValueError("Selector/controls renders are not aligned")
    peak = max(float(np.max(np.abs(signal))) for signal in audio.values())
    if peak <= 0 or not np.isfinite(peak):
        raise ValueError("Invalid pickup output")
    gain = .88 / peak
    for a, b in zip(SETTINGS, SETTINGS[1:]):
        if np.array_equal(audio[a], audio[b]):
            raise ValueError(f"Controls produced the same audio: {a}, {b}")
    output.mkdir(parents=True, exist_ok=True)
    start = round((last_open+.045)*RATE)
    end = round((last_open+.30)*RATE)
    standard = rms(audio[SETTINGS[0]][start:end])
    for key, signal in audio.items():
        relative = 20*np.log10(rms(signal[start:end])/standard)
        tail = 20*np.log10(np.max(np.abs(signal[-RATE:]))*gain)
        print(f"{key}: open-body RMS {relative:+.1f} dB relative to bridge; last second {tail:.1f} dBFS")
        if tail > -90:
            raise ValueError(f"Tail exceeds the verification floor in {key}")
        if key in SETTINGS[:3]:
            sf.write(output / f"{key}-full-44100.wav", gain*signal, RATE, subtype="PCM_24")

    def montage(keys, audible_from, duration, file):
        clips = []
        gap = np.zeros(round(.35*RATE))
        start = round(audible_from*RATE)
        for key in keys:
            piece = audio[key][start:start+round(duration*RATE)].copy()
            piece[-441:] *= np.linspace(1, 0, 441)
            clips.extend((piece, gap))
        sf.write(output / file, gain*np.concatenate(clips[:-1]), RATE, subtype="PCM_24")

    montage(SETTINGS[:3], 0, 2.15, "00-three-switch-positions-44100.wav")
    montage((SETTINGS[0], *SETTINGS[3:]), first_open-.015, 1.4, "07-controls-abcd-44100.wav")
    print(f"Same three six-string gestures, {length/RATE:.2f} s each,"
          f" {length/RATE-first_open:.2f} s of open-string decay, 44,100 Hz / 24-bit PCM.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    listen(args.source, args.reference, args.output)
