
"""Compare generated plucks with isolated guitar recordings. Requires NumPy and SoundFile."""
import argparse
from pathlib import Path
import numpy as np
import soundfile as sf

NOTES = (40, 45, 50, 55, 59, 64)
ELECTRIC = ("E2_s1", "A2_s2", "D3_s3", "G3_s4", "B3_s5", "E4_s6")


def rms(audio):
    return max(1e-8, np.sqrt(np.mean(audio * audio)))


def decibels(amplitude_ratio):
    return 20 * np.log10(max(1e-8, amplitude_ratio))


def analyse(path):
    audio, rate = sf.read(path, always_2d=True)
    audio = audio.mean(axis=1)
    audio -= np.mean(audio)
    onset = np.flatnonzero(np.abs(audio) > np.max(np.abs(audio)) * 0.028)[0]
    audio = audio[onset:]

    def section(start, end):
        return audio[round(start * rate):round(end * rate)]

    rise = np.flatnonzero(np.abs(audio[:round(.10 * rate)]) > .7 * np.max(np.abs(audio[:round(.10 * rate)])))[0]
    attack = section(0.015, 0.075)
    power = np.abs(np.fft.rfft(attack * np.hanning(attack.size))) ** 2
    hz = np.fft.rfftfreq(attack.size, 1 / rate)
    norm = sum(power[(hz >= 65) & (hz < 8500)])
    upper = sum(power[(hz >= 1200) & (hz < 8500)])
    lower = sum(power[(hz >= 65) & (hz < 380)])
    start = section(0.075, 0.225)
    late = section(0.85, 1.05)
    return np.array([rise / rate * 1000, decibels(np.sqrt(upper / norm)),
                     decibels(np.sqrt(lower / norm)), decibels(rms(late) / rms(start))])


def measurements(samples, prefix):
    if prefix == "steel":
        return [[file for kind in ("MV", "HV") for file in samples.rglob(f"{kind}_{note}.wav")]
                for note in NOTES]
    return [[file for file in samples.rglob(f"{key}_*.flac")] for key in ELECTRIC]


def compare(reference, stage, kind):
    values = np.array([analyse(stage / f"{kind}-{note}.wav") for note in NOTES])
    return values, np.median(np.abs(reference - values), axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path, nargs="?")
    args = parser.parse_args()
    print("Each row: rise ms | energy above 1.2 kHz dB | energy below 380 Hz dB | decay at 0.95 s dB")
    for kind in ("steel", "di"):
        files = measurements(args.reference, kind)
        if any(not group for group in files):
            print(f"{kind}: missing reference files for some notes")
            continue
        reference = np.array([np.median([analyse(f) for f in group], axis=0) for group in files])
        before, error = compare(reference, args.before, kind)
        print(f"{kind}: {sum(len(group) for group in files)} recorded notes, median across repeated takes")
        print("note | ref | before" + (" | after" if args.after else ""))
        after = compare(reference, args.after, kind) if args.after else None
        for i, note in enumerate(NOTES):
            lines = [reference[i], before[i]]
            if after:
                lines.append(after[0][i])
            print(f"{note} | " + " | ".join(", ".join(f"{metric:.1f}" for metric in line) for line in lines))
        print(f"Median absolute error before: {error.round(2)}")
        if after:
            print(f"Median absolute error after:  {after[1].round(2)}")


if __name__ == "__main__":
    main()

