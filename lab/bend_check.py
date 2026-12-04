"""Check pitch changes from the contact-driven bend and export the DI takes."""

import argparse
from pathlib import Path

import numpy as np
import soundfile
from scipy.io import wavfile

from technique_check import listening_clips, pitch, window


CASES = (("01-half-step", 1), ("02-whole-step", 2))
BEFORE = (.210, .287)
TOP = (.585, .795)
RETURNED = (1.165, 1.45)


def validate(folder):
    takes = {}
    print(folder.name)
    for name, semitones in CASES:
        trace = np.genfromtxt(folder / f"{name}.csv", delimiter=",", names=True)
        rate, signal = wavfile.read(folder / f"{name}.wav")
        played_file = folder / f"{name}-g-string.wav"
        pitch_signal = wavfile.read(played_file)[1] if played_file.exists() else signal
        if not np.isfinite(signal).all() or not np.all(trace["converged"]):
            raise ValueError(f"Unresolved contact in {name}")
        if not np.all(window(trace, .2, 1.5)["fret"] == 12):
            raise ValueError(f"String lost support at fret 12 in {name}")
        if np.max(window(trace, .14, .22)["pick_N"]) < .05 or np.any(window(trace, .23, 1.65)["pick_N"] > 0):
            raise ValueError(f"There must be exactly one picking gesture in {name}")

        initial = pitch(pitch_signal, rate, *BEFORE, 12)
        bent = pitch(pitch_signal, rate, *TOP, 12 + semitones)
        returned = pitch(pitch_signal, rate, *RETURNED, 12)
        interval = 1200 * np.log2(bent / initial)
        return_error = 1200 * np.log2(returned / initial)
        if abs(interval - semitones * 100) > 12 or abs(return_error) > 8:
            raise ValueError(f"Wrong bend or release pitch in {name}: {interval:.1f}, {return_error:.1f} cents")

        base_tension = np.mean(window(trace, *BEFORE)["tension_N"])
        peak_tension = np.mean(window(trace, *TOP)["tension_N"])
        inferred_interval = 600 * np.log2(peak_tension / base_tension)
        if abs(inferred_interval - interval) > 9:
            raise ValueError(f"Pitch change does not follow string tension in {name}")
        stroke = window(trace, .31, .51)
        release = window(trace, .85, 1.045)
        if np.corrcoef(stroke["time_s"], stroke["tension_N"])[0, 1] < .93 or np.corrcoef(
            release["time_s"], release["tension_N"]
        )[0, 1] > -.93:
            raise ValueError(f"Tension did not rise and fall continuously in {name}")
        travel = -1000 * np.mean(window(trace, *TOP)["string_across_m"])
        print(f"  {name}: {initial:.1f} → {bent:.1f} → {returned:.1f} Hz, +{interval:.1f} cents,"
              f" travel {travel:.2f} mm, tension {base_tension:.1f} → {peak_tension:.1f} N")
        takes[name] = (rate, signal)
    return takes


def rms(rate, signal, start, end):
    section = signal[round(start * rate):round(end * rate)]
    return float(np.std(section))


def diagnose(folder):
    def read(name):
        return wavfile.read(folder / f"{name}.wav")

    flat = read("03-no-bend-g-string")
    bent = read("02-whole-step-g-string")
    paired = read("02-whole-step-paired-g")
    bridge = read("02-whole-step-bridge")
    bridge_flat = read("03-no-bend-bridge")
    other = read("02-whole-step-other-strings")
    trace = np.genfromtxt(folder / "02-whole-step.csv", delimiter=",", names=True)
    flat_trace = np.genfromtxt(folder / "03-no-bend.csv", delimiter=",", names=True)
    if np.max(flat_trace["d_energy_J"]) != 0 or np.max(trace["d_energy_J"]) < 1.e-6:
        raise ValueError("The unused D string did not respond selectively to the bend")
    if not np.any(trace["d_finger_N"] > .02) and not np.any(trace["g_d_contact_N"] > .02):
        raise ValueError("The responding D string did not receive any direct contact force")
    if rms(*other, *TOP) <= 1.e-6:
        raise ValueError("The physical response of the other strings did not reach the output")
    if abs(rms(*flat, *BEFORE) - rms(*bent, *BEFORE)) > 1.e-6:
        raise ValueError("The reference and bend did not have the same initial excitation")
    for label, ratio in (
        ("Natural decay before the plateau", rms(*flat, *TOP) / rms(*flat, *BEFORE)),
        ("Extra reduction at the plateau, parallel", rms(*bent, *TOP) / rms(*flat, *TOP)),
        ("Extra reduction at the plateau, bridge", rms(*bridge, *TOP) / rms(*bridge_flat, *TOP)),
        ("Finite pole faces and neighbors vs original pickup at the plateau", rms(*bent, *TOP) / rms(*paired, *TOP)),
    ):
        print(f"  {label}: {20 * np.log10(ratio):+.1f} dB")
    neck_travel = 1000 * np.mean(window(trace, *TOP)["g_neck_across_m"])
    print(f"  G travel over the neck pickup: {neck_travel:.2f} mm;"
          f" peak D finger contact {np.max(trace['d_finger_N']):.2f} N;"
          f" peak G/D wire contact {np.max(trace['g_d_contact_N']):.2f} N")
    return bridge, other


def export(takes, folder, comparison):
    folder.mkdir(parents=True, exist_ok=True)
    clips = listening_clips(takes)
    comparison_clips = listening_clips(comparison)
    gain = .89 / max(float(np.max(np.abs(clip))) for clip in (*clips.values(), *comparison_clips.values()))
    gap = np.zeros(round(.42 * 44100))
    parts = []
    for name, clip in clips.items():
        soundfile.write(folder / f"{name}.wav", gain * clip, 44100, subtype="PCM_24")
        parts.extend((clip, gap))
    soundfile.write(folder / "00-bend-and-release.wav", gain * np.concatenate(parts[:-1]),
                    44100, subtype="PCM_24")
    if comparison:
        comparison_clips["six-string-parallel"] = clips["02-whole-step"]
        for name, clip in comparison_clips.items():
            soundfile.write(folder / f"{name}.wav", gain * clip, 44100, subtype="PCM_24")
        names = ("old-whole-step", "six-string-parallel", "six-string-bridge")
        parts = [part for name in names for part in (comparison_clips[name], gap)]
        soundfile.write(folder / "00-whole-step-compare.wav", gain * np.concatenate(parts[:-1]), 44100,
                        subtype="PCM_24")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("finer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--legacy", type=Path)
    args = parser.parse_args()
    takes = validate(args.reference)
    validate(args.finer)
    comparison = {}
    if args.legacy is not None:
        bridge, other = diagnose(args.reference)
        diagnose(args.finer)
        comparison = {"old-whole-step": wavfile.read(args.legacy / "02-whole-step.wav"),
                      "six-string-bridge": bridge, "other-strings": other}
    export(takes, args.output, comparison)
