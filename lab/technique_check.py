"""Verify contact, pitch and independent excitation of the technique takes."""

import argparse
from pathlib import Path

import numpy as np
import soundfile
from scipy.io import wavfile
from scipy.signal import periodogram, resample_poly


CASES = (
    ("01-hammer-on", 5, 7),
    ("02-pull-off", 7, 5),
    ("03-f-major-barre", None, None),
    ("04-slide-up", 5, 9),
    ("08-slide-down", 9, 5),
    ("05-finger-pluck", -1, -1),
    ("06-left-hand-tap", 7, 7),
    ("07-right-hand-tap", 12, 12),
)
LEGATO = ("01-hammer-on", "02-pull-off")
TAPS = ("06-left-hand-tap", "07-right-hand-tap")
CHORD = "03-f-major-barre"
REVISED_ACTIONS = (*LEGATO, CHORD, *TAPS)


def window(trace, first, last):
    return trace[(trace["time_s"] >= first) & (trace["time_s"] < last)]


def pitch(signal, rate, start, end, fret):
    expected = 195.997718 * 2 ** (max(fret, 0) / 12)
    section = signal[round(start * rate):round(end * rate)]
    frequencies, power = periodogram(section, rate, window="hann", nfft=2**17)
    within = (frequencies > expected * .96) & (frequencies < expected * 1.04)
    actual = frequencies[within][np.argmax(power[within])]
    error = abs(1200 * np.log2(actual / expected))
    if error > 36 or np.max(power[within]) < 1.e-10:
        raise ValueError(f"No stable pitch near {expected:.1f} Hz")
    return actual


def peak(signal, rate, start, end):
    return float(np.max(np.abs(signal[round(start * rate):round(end * rate)])))


def validate(folder):
    print(folder.name)
    takes = {}
    pick_peaks = []
    for name, initial, final in CASES:
        trace = np.genfromtxt(folder / f"{name}.csv", delimiter=",", names=True)
        rate, signal = wavfile.read(folder / f"{name}.wav")
        if not np.isfinite(signal).all() or not np.all(trace["converged"]):
            raise ValueError(f"Unresolved contact in {name}")
        if name == CHORD:
            strikes = []
            for string, fret in zip(range(6, 0, -1), (1, 3, 3, 2, 1, 1)):
                channel = trace[trace["string"] == string]
                contact = channel["time_s"][channel["pick_N"] > .015]
                if np.mean(window(channel, .390, .8)["fret"] == fret) < .99 or not len(contact):
                    raise ValueError(f"F major string {string} did not sound at fret {fret}")
                if np.any(np.diff(contact) > .001):
                    raise ValueError(f"Repeated pick contact on string {string} in the sweep")
                strikes.append(contact[0])
            span = strikes[-1] - strikes[0]
            if not np.all(np.diff(strikes) > 0) or not .012 < span < .030:
                raise ValueError("The pick did not make a single compact downstroke")
            chord_peak = peak(signal, rate, strikes[0], strikes[-1] + .065)
            if peak(signal, rate, 0, strikes[0] - .001) > .04 * chord_peak:
                raise ValueError("Chord preparation rings audibly before the downstroke")
            print(f"  F major: 1-3-3-2-1-1, single {1000 * span:.1f} ms sweep")
        else:
            early = (.204, .268) if name in LEGATO else (.24, .35)
            if np.mean(window(trace, *early)["fret"] == initial) < .98:
                raise ValueError(f"Wrong starting fret in {name}")
            if np.mean(window(trace, .70, .98)["fret"] == final) < .98:
                raise ValueError(f"Wrong final fret in {name}")
            after = pitch(signal, rate, .69, .99, final)
            before = pitch(signal, rate, *early, initial)
            print(f"  {name}: {before:.1f} → {after:.1f} Hz")
            if name in LEGATO or "slide" in name:
                if np.max(window(trace, .14, .22)["pick_N"]) < .01 or np.max(
                    window(trace, .23, 1.1)["pick_N"]
                ) > 0:
                    raise ValueError(f"The pick must strike the first note only in {name}")
                pick_peaks.append(peak(signal, rate, .17, .235))
                if name in LEGATO:
                    ratio = peak(signal, rate, .280, .35) / pick_peaks[-1]
                    if not .15 < ratio < .95:
                        raise ValueError(f"Left-hand attack magnitude out of range in {name}: {ratio:.2f}")
                    print(f"    second attack relative to first: {ratio:.2f}")
            if name == "01-hammer-on" and np.max(window(trace, .277, .32)["middle_N"]) < .1:
                raise ValueError("The hammer does not touch the string")
            if name == "02-pull-off" and np.max(np.abs(window(trace, .278, .32)["middle_side_N"])) < .03:
                raise ValueError("The pulling finger did not generate a lateral force")
            if "slide" in name:
                order = range(5, 10) if initial < final else range(9, 4, -1)
                moving = window(trace, .398, .70)
                entries = [moving["time_s"][moving["fret"] == fret] for fret in order]
                if any(len(interval) == 0 for interval in entries) or any(
                    lower[0] >= higher[0] for lower, higher in zip(entries, entries[1:])
                ):
                    raise ValueError(f"Missing frets or wrong order while sliding in {name}")
            if name in TAPS or name == "05-finger-pluck":
                tool = "middle_N" if name == "06-left-hand-tap" else "right_finger_N"
                if np.max(trace["pick_N"]) != 0 or np.max(trace[tool]) < .1:
                    raise ValueError(f"Required finger did not directly excite the string in {name}")
                if np.max(np.abs(signal[:round(.15 * rate)])) > 1.e-8:
                    raise ValueError(f"The string must start at rest in {name}")
        takes[name] = (rate, signal)
    if chord_peak <= max(pick_peaks):
        raise ValueError("The F major downstroke is weaker than the single picked notes")
    print(f"  F major peak over the strongest single pick: {20 * np.log10(chord_peak / max(pick_peaks)):+.1f} dB")
    return takes


def listening_clips(takes):
    clips = {}
    for name, (rate, signal) in takes.items():
        divisor = rate // 300
        clip = resample_poly(signal[round(.033 * rate):], 147, divisor, window=("kaiser", 8.6))
        clip[-220:] *= np.linspace(1, 0, 220)
        clips[name] = clip
    return clips


def export(takes, output, baseline):
    output.mkdir(parents=True, exist_ok=True)
    clips = listening_clips(takes)
    old = listening_clips(baseline)
    gain = .89 / max(float(np.max(np.abs(clip))) for clip in (*clips.values(), *old.values()))
    for name, clip in clips.items():
        soundfile.write(output / f"{name}.wav", gain * clip, 44100, subtype="PCM_24")
    gap = np.zeros(round(.35 * 44100))
    montage = [part for clip in clips.values() for part in (clip, gap)]
    soundfile.write(output / "00-all-techniques.wav", gain * np.concatenate(montage[:-1]), 44100, subtype="PCM_24")
    if old:
        pair_gap = np.zeros(round(.6 * 44100))
        comparison = [part for name in REVISED_ACTIONS for part in (old[name], gap, clips[name], pair_gap)]
        soundfile.write(output / "00-before-after.wav", gain * np.concatenate(comparison[:-1]), 44100, subtype="PCM_24")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("finer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    takes = validate(args.reference)
    validate(args.finer)
    baseline = {} if args.baseline is None else {
        name: wavfile.read(args.baseline / f"{name}.wav") for name in REVISED_ACTIONS
    }
    for name in TAPS:
        if baseline:
            old_rate, old_signal = baseline[name]
            new_rate, new_signal = takes[name]
            change = peak(new_signal, new_rate, .177, .24) / peak(old_signal, old_rate, .177, .24)
            print(f"{name} attack peak change: {20 * np.log10(change):+.1f} dB")
    export(takes, args.output, baseline)
