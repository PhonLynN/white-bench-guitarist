"""Audit the reference renders and make a common-gain listening file."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


NAMES = (
    "01-miss",
    "02-graze",
    "03-open",
    "04-fret-5",
    "05-muted-pluck",
    "06-low-action",
    "07-left-hand-press",
    "08-shared-pick-full",
    "09-shared-pick-partial",
    "10-shared-pick-muted",
)


def read(folder, name):
    rate, audio = wavfile.read(folder / f"{name}.wav")
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio in {folder / name}")
    return rate, audio.astype(np.float64)


def fundamental(rate, audio, reference):
    segment = audio[round(.31 * rate):round(.70 * rate)]
    size = 1 << (len(segment) * 8 - 1).bit_length()
    bin_width = rate / size
    spectrum = np.abs(np.fft.rfft((segment - segment.mean()) * np.hanning(len(segment)), size))
    low = round(reference * .90 / bin_width)
    high = round(reference * 1.10 / bin_width)
    index = low + np.argmax(spectrum[low:high + 1])
    if index == low or index == high or spectrum[index] < 1.e-9:
        return None
    left, middle, right = np.log(spectrum[index - 1:index + 2])
    shift = .5 * (left - right) / (left - 2 * middle + right)
    return bin_width * (index + shift)


def db_ratio(value, reference):
    return 20 * np.log10(value / reference)


def tail_rms(rate, audio):
    return np.sqrt(np.mean(audio[round(.35*rate):round(.65*rate)]**2))


def audit(folder):
    renders = {name: read(folder, name) for name in NAMES}
    rate, open_note = renders["03-open"]
    if np.any(renders["01-miss"][1]):
        raise ValueError("A missed string produced audio")
    expected = (("03-open", 82.406889), ("04-fret-5", 110.0))
    print(f"{rate} Hz")
    for name, target in expected:
        hz = fundamental(*renders[name], target)
        if hz is None:
            print(f"  {name} pitch: no peak near target")
        else:
            error = 1200 * np.log2(hz / target)
            print(f"  {name} pitch: {hz:.2f} Hz, {error:+.1f} cents")
    muted_tail = db_ratio(tail_rms(*renders["05-muted-pluck"]), tail_rms(rate, open_note))
    print(f"  Muted versus open tail: {muted_tail:+.1f} dB")
    for name in ("06-low-action", "07-left-hand-press"):
        data = np.genfromtxt(folder / f"{name}.csv", names=True, delimiter=",")
        times = data["time_s"][data["loaded_frets"] > 0]
        if len(times):
            print(f"  {name} first fret reaction: {times[0]*1000:.2f} ms")
        else:
            print(f"  {name} did not load a fret")
    expected_hits = (
        ("08-shared-pick-full", [6, 5, 4, 3, 2, 1]),
        ("09-shared-pick-partial", [6, 5, 4, 3]),
        ("10-shared-pick-muted", [6, 5, 4, 3, 2, 1]),
    )
    for name, expected in expected_hits:
        data = np.genfromtxt(folder / f"{name}.csv", names=True, delimiter=",")
        hits = [int(row["string"]) for row in data if row["first_contact_s"] >= 0]
        hits_text = ", ".join(map(str, hits))
        print(f"  {name} contacted strings {hits_text}")
        if hits != expected:
            raise ValueError(f"Unexpected set of strings contacted in {name}")
    full = renders["08-shared-pick-full"][1][round(.21*rate):round(.42*rate)]
    damped = renders["10-shared-pick-muted"][1][round(.21*rate):round(.42*rate)]
    print(f"  Muted versus open strum tail: {db_ratio(np.linalg.norm(damped), np.linalg.norm(full)):+.1f} dB")
    return renders


def listening_file(renders, output):
    clips = []
    for name in NAMES:
        rate, audio = renders[name]
        clip = resample_poly(audio, 1, rate // 48000)
        clip[-480:] *= np.linspace(1., 0., 480)
        clips.extend((clip, np.zeros(14400)))
    combined = np.concatenate(clips)
    gain = .82 / np.max(np.abs(combined))
    wavfile.write(output, 48000, (gain * combined).astype(np.float32))
    print(f"Listening file uses a single gain ({20 * np.log10(gain):+.1f} dB) for every render.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("finer", type=Path)
    parser.add_argument("listening", type=Path)
    args = parser.parse_args()
    renders = audit(args.reference)
    audit(args.finer)
    listening_file(renders, args.listening)
