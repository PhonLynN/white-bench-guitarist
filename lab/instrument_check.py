"""Check isolated instrument changes and export 44.1 kHz listening examples."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import soundfile


RATE = 44100
LEGACY = "six-string-higher-downstroke"


def read_trace(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sweeps(path):
    rows = read_trace(path)
    if len(rows) != 18:
        raise ValueError(f"Unexpected contact count in {path}")
    for stroke, action, direction in ((1,"x","down"), (2,"x","up"), (3,"o","down")):
        group = sorted((row for row in rows if int(row["stroke"]) == stroke),
                       key=lambda row: float(row["hit_s"]))
        expected = list(range(6, 0, -1)) if direction == "down" else list(range(1, 7))
        if [int(row["string"]) for row in group] != expected:
            raise ValueError(f"Missing or out-of-order string contact in {path}, stroke {stroke}")
        for row in group:
            pressure = [float(row[key]) for key in ("index_N", "middle_N", "ring_N")]
            correct_touch = min(pressure) > 0 if action == "x" else max(pressure) == 0
            if row["action"] != action or row["direction"] != direction or not correct_touch:
                raise ValueError(f"Unexpected left- or right-hand state in {path}, stroke {stroke}")
    return rows


def load(path, trim=0):
    rate, signal = wavfile.read(path)
    if rate != 96000 or signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError(f"Unexpected recording format in {path}")
    signal = resample_poly(signal[round(rate*trim):], 147, 320, window=("kaiser", 8.6))
    return signal.astype(np.float64)


def save(path, signal):
    peak = np.max(np.abs(signal))
    if peak <= 0 or not np.isfinite(peak):
        raise ValueError(f"Invalid audio in {path}")
    soundfile.write(path, signal * (.88 / peak), RATE, subtype="PCM_24")
    return .88 / peak


def rms(signal):
    return np.sqrt(np.mean(signal ** 2))


def compare(path, a, b, match=None):
    if match:
        first, last = (round(t * RATE) for t in match)
        ratio = rms(a[first:last]) / rms(b[first:last])
        print(f"{path.stem}: raw change in matching window {20*np.log10(1/ratio):+.1f} dB")
        b = b * ratio
    a = a.copy()
    b = b.copy()
    for take in (a, b):
        take[-220:] *= np.linspace(1, 0, 220)
    save(path, np.concatenate((a, np.zeros(round(.35*RATE)), b)))


def export(reference, study, full, output):
    output.mkdir(parents=True, exist_ok=True)
    previous = sweeps(reference / f"{LEGACY}.csv")
    for name in ("01-pickup-only", "02-wire-only", "03-combined"):
        contacts = sweeps(study / f"{name}.csv")
        if name == "01-pickup-only" and any(row.items() - current.items()
                                         for row, current in zip(previous, contacts)):
            raise ValueError("A readout-only change touched the mechanical state")
    new_contacts = sweeps(full / "six-string-new-instrument.csv")
    first_open = min(float(row["hit_s"]) for row in new_contacts if row["stroke"] == "3")
    print("Trace: six strings each time, and the pickup-only run kept the same mechanical state.")

    old = load(reference / f"{LEGACY}.wav", .056)
    pickup = load(study / "01-pickup-only.wav", .056)
    wire = load(study / "02-wire-only.wav", .056)
    compare(output / "01-pickup-ab-44100.wav", old, pickup, (1.0, 1.28))
    compare(output / "02-wire-ab-44100.wav", old, wire, (1.0, 1.28))
    point_name = "06-point-fret-buzz"
    crown_name = "07-crowned-fret-buzz"
    compare(output / "03-fret-crown-ab-44100.wav", load(study / f"{point_name}.wav", .17),
            load(study / f"{crown_name}.wav", .17))
    point_hits = sum(int(row["loaded_frets"]) > 0 for row in read_trace(study / f"{point_name}.csv"))
    crown_hits = sum(int(row["loaded_frets"]) > 0 for row in read_trace(study / f"{crown_name}.csv"))
    print(f"Low-action trace frames in fret contact: {point_hits} (point), {crown_hits} (crown).")

    final = load(full / "six-string-new-instrument.wav", .056)
    path = output / "04-new-instrument-full-tail-44100.wav"
    gain = save(path, final)
    last_db = 20 * np.log10(np.max(np.abs(final[-RATE:])) * gain)
    info = soundfile.info(path)
    print(f"Combined take: {info.samplerate} Hz, {info.subtype}, {info.duration:.2f}s,"
          f" open tail {info.duration - first_open + .056:.2f}s, last second {last_db:.1f} dBFS.")
    if last_db > -90:
        raise ValueError("The tail needs a longer render")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("full", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.reference, args.study, args.full, args.output)
