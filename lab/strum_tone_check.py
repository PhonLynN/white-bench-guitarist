"""Compare the pickups on an identical F-major downstroke."""

import argparse
from pathlib import Path

import numpy as np
import soundfile
from scipy.io import wavfile
from scipy.signal import periodogram, resample_poly


POSITIONS = ("01-bridge", "02-parallel", "03-neck")


def power(rate, signal):
    ring = signal[round(.35 * rate):round(.96 * rate)]
    return periodogram(ring, rate, window="hann", scaling="spectrum")


def band(spectrum, first, last):
    frequency, magnitude = spectrum
    return np.sum(magnitude[(frequency >= first) & (frequency < last)])


def decibels(ratio):
    return 10 * np.log10(ratio)


def check(folder, original):
    trace_name = "03-f-major-barre.csv"
    if (folder / trace_name).read_bytes() != (original / trace_name).read_bytes():
        raise ValueError("The string/fret/pick trace changed from the approved downstroke")
    old_rate, old_bridge = wavfile.read(original / "03-f-major-barre.wav")
    takes = {}
    print(folder.name)
    for name in POSITIONS:
        rate, signal = wavfile.read(folder / f"{name}.wav")
        if rate != old_rate or not np.isfinite(signal).all():
            raise ValueError(f"Invalid playback for {name}")
        takes[name] = (rate, signal)
    if not np.allclose(takes[POSITIONS[0]][1], old_bridge, rtol=1.e-6, atol=1.e-8):
        raise ValueError("The bridge output changed under the same settings")

    spectra = [power(rate, signal) for rate, signal in takes.values()]
    low = [band(spectrum, 75, 200) for spectrum in spectra]
    middle = [band(spectrum, 350, 2200) for spectrum in spectra]
    if not low[0] < low[1] < low[2]:
        raise ValueError("The parallel and neck takes should both recover bass on this chord")
    for label, bass_power, mid_power in zip(POSITIONS, low, middle):
        print(f"  {label}: bass output {decibels(bass_power / low[0]):+.1f} dB vs bridge,"
              f" bass/mid {decibels(bass_power / mid_power):+.1f} dB")

    stem_pickups = []
    for label in ("bridge", "neck"):
        stems = [wavfile.read(folder / f"{label}-emf-{string}.wav")[1] for string in range(6, 0, -1)]
        stem_pickups.append(stems)
    bridge_emf = power(old_rate, np.sum(stem_pickups[0], axis=0, dtype=np.float64))
    for (first, last) in ((75, 200), (350, 2200)):
        circuit_gain = decibels(band(spectra[0], first, last) / band(bridge_emf, first, last))
        print(f"  Bridge output vs its induced voltage, {first}-{last} Hz: {circuit_gain:+.1f} dB")
    for index, note in enumerate((87.31, 130.81, 174.61)):
        bridge = band(power(old_rate, stem_pickups[0][index]), note - 5, note + 5)
        neck = band(power(old_rate, stem_pickups[1][index]), note - 5, note + 5)
        print(f"  String {6 - index}, {note:.1f} Hz: neck vs bridge before the circuit {decibels(neck / bridge):+.1f} dB")
    return takes


def export(takes, folder):
    folder.mkdir(parents=True, exist_ok=True)
    clips = []
    for rate, signal in takes.values():
        clip = resample_poly(signal[round(.26 * rate):], 147, rate // 300, window=("kaiser", 8.6))
        clip[-220:] *= np.linspace(1, 0, 220)
        clips.append(clip)
    gain = .89 / max(np.max(np.abs(clip)) for clip in clips)
    gap = np.zeros(round(.55 * 44100))
    parts = []
    for name, clip in zip(POSITIONS, clips):
        soundfile.write(folder / f"{name}.wav", gain * clip, 44100, subtype="PCM_24")
        parts.extend((clip, gap))
    soundfile.write(folder / "00-same-strum-three-pickups.wav", gain * np.concatenate(parts[:-1]),
                    44100, subtype="PCM_24")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(check(args.folder, args.original), args.output)
