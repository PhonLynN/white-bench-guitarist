"""Measure effective string decay in Fender DI takes and String Bench renders.

Requires numpy, scipy and soundfile. The reference directory is the bridge
sample directory of FreePats FSBS Electric Guitar Direct (2022-09-11).
"""

import argparse
from pathlib import Path

import numpy as np
from scipy import optimize, signal, stats
import soundfile as sf


OPEN_STRINGS = ("E2_s1", "A2_s2", "D3_s3", "G3_s4", "B3_s5", "E4_s6")
NOTES = (40, 45, 50, 55, 59, 64)
BANDS = ((80, 600), (600, 1600), (1600, 3500), (3500, 5500),
         (5500, 8500), (8500, 12500), (12500, 17500))


def read_note(path, preroll=0., onset_search=.12):
    data, rate = sf.read(path, frames=48000, always_2d=True)
    data = data.mean(axis=1)
    width = round(rate * .001)
    rms = np.sqrt(np.convolve(data * data, np.ones(width) / width, mode="same"))
    onset = np.flatnonzero(rms > .20 * rms[:round(onset_search * rate)].max())
    if len(onset)==0:
        raise ValueError(f"No note onset in {path}")
    pre = round(preroll*rate)
    return np.pad(data,(pre,0))[onset[0]:], rate


def measure_attack(path, onset_search=.12):
    preroll = .016
    note, rate = read_note(path,preroll,onset_search)

    def section(samples, start, end):
        return samples[round((preroll+start)*rate):round((preroll+end)*rate)]

    sustain = np.mean(section(note,.04,.12)**2)
    lo,hi = BANDS[-1]
    upper_band = signal.sosfilt(signal.butter(4,(lo,hi),fs=rate,btype="bandpass",output="sos"),note)
    return [10*np.log10(max(1e-16,np.mean(section(upper_band,start,end)**2)/sustain))
            for start,end in ((0.,.005),(.005,.015),(.04,.12))]


def measure_partials(path, midi_note, end=.22):
    samples, rate = read_note(path)
    size = round(.040 * rate)
    hop = round(.010 * rate)
    freqs, times, spectra = signal.stft(
        samples, rate, nperseg=size, noverlap=size-hop, nfft=8*size,
        boundary=None, padded=False,
    )
    power = abs(spectra) ** 2
    early = (times >= .04) & (times <= .12)
    if not early.any():
        raise ValueError(f"{path} is too short after onset")
    running_spectrum = np.median(power[:, early], axis=1)
    f0 = 440 * 2 ** ((midi_note-69)/12)
    peaks, _ = signal.find_peaks(running_spectrum, distance=.65*f0/(freqs[1]-freqs[0]))
    partials = []
    for peak in peaks:
        frequency = freqs[peak]
        if not .90*f0 <= frequency <= BANDS[-1][1]:
            continue
        # Compare a narrow harmonic band with nearby off-harmonic energy.
        tone = abs(freqs-frequency) < .18*f0
        adjacent = (abs(freqs-frequency) > .27*f0) & (abs(freqs-frequency) < .43*f0)
        harmonic = power[tone].mean(axis=0)
        background = power[adjacent].mean(axis=0)
        reliable = (harmonic > background*10**1.2) & (harmonic > running_spectrum.max()*1e-8)
        region = (times >= .04) & (times <= end)
        valid = reliable & region
        # Sustained high-frequency noise floors and short isolated clicks are
        # not useful estimates of a modal decay rate.
        if valid.sum() < max(2,.75*region.sum()) or np.ptp(times[valid]) < min(.12,.70*(end-.04)):
            continue
        levels = 10*np.log10(harmonic[valid])
        slope = stats.theilslopes(levels, times[valid]).slope
        if slope > 0:
            continue
        partials.append((frequency, -slope))
    return np.asarray(partials).reshape((-1, 2))


def summarize(measurements):
    data = np.concatenate(measurements)
    return [
        (len(values), np.median(values) if len(values) else np.nan)
        for lo, hi in BANDS
        for values in [data[(data[:, 0] >= lo) & (data[:, 0] < hi), 1]]
    ]


def takes(directory, stem):
    return sorted(directory.glob(stem+"_[0-9]*.flac")) + sorted(directory.glob(stem+"_soft_*.flac"))


def fit_loss(measurements):
    data = np.concatenate(measurements)
    frequency, decay = [], []
    # Each populated octave region gets equal weight. Otherwise the high
    # number of overtones on the bass strings dominates the fitted loss.
    for lo, hi in BANDS:
        band = data[(data[:, 0] >= lo) & (data[:, 0] < hi)]
        if len(band) < 8:
            continue
        center, rate = np.median(band, axis=0)
        frequency.append(center / 1000)
        decay.append(rate)
    frequency = np.asarray(frequency)

    def residual(parameters):
        floor, span, corner = parameters
        prediction = floor+span*frequency**2/(frequency**2+corner**2)
        return np.log(prediction)-np.log(decay)

    # The largest corner considered is the last observed frequency; beyond
    # that region there is no measurement of the turnover.
    last_frequency = max(frequency)
    fit = optimize.least_squares(
        residual, [min(decay), max(decay)-min(decay), np.median(frequency)],
        bounds=([np.finfo(float).eps,0,np.finfo(float).eps],[np.inf,np.inf,last_frequency]),
    )
    floor, span, corner = fit.x
    return floor,span,corner*1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bridge_samples", type=Path)
    parser.add_argument("--renders", type=Path, nargs="*")
    parser.add_argument("--plot", type=Path, help="Save a comparison of holdout and rendered decay rates")
    parser.add_argument("--attack", action="store_true", help="Report upper-band level at the onset")
    parser.add_argument("--paper-e2", nargs=2, type=Path, metavar=("RECORDING","RENDER"),
                        help="Compare the Aalto bridge E2 example with a 100 mm pluck render")
    args = parser.parse_args()
    train, holdout = [], []
    for stem,note in zip(OPEN_STRINGS,NOTES):
        files = takes(args.bridge_samples,stem)
        if len(files) != 8:
            parser.error(f"Expected four ordinary and four soft takes for {stem}, found {len(files)}")
        train.append([measure_partials(p,note) for p in files if not p.stem.endswith(("_03","_04"))])
        holdout.append([measure_partials(p,note,.17) for p in files if p.stem.endswith(("_03","_04"))])
    print("Partials retained / median decay in dB/s, bridge DI")
    print("Fit: 40–220 ms. Holdout and all renders: 40–170 ms.")
    print("Band / Hz       ", " ".join(f"{lo:5}-{hi:<5}" for lo,hi in BANDS))
    report = {}
    for group, strings in (("wound",range(3)),("plain",range(3,6))):
        def row(label, data):
            values = summarize(data)
            cells = [f"{n:3}/{v:6.1f}" if n else "     —    " for n,v in values]
            print(f"{label:17}", "  ".join(cells))
            report[group][label] = [v if n>=4 else np.nan for n,v in values]
        report[group] = {}
        training = [p for string in strings for p in train[string]]
        print(group.capitalize())
        row("Fit recordings", training)
        row("Held-out DI", [p for string in strings for p in holdout[string]])
        fit = fit_loss(training)
        print(f"{group:17} floor {fit[0]:.4f} dB/s, span {fit[1]:.4f} dB/s, corner {fit[2]:.1f} Hz")
        for root in args.renders or []:
            row(root.name,[measure_partials(root/f"full-48000-{s}-0.wav",NOTES[s],.17) for s in strings])
    if args.plot:
        plot_report(report,args.plot)
    if args.attack:
        print("\n12.5–17.5 kHz levels, dB relative to each note's broadband RMS at 40–120 ms.")
        print("Three windows: 0–5 ms, 5–15 ms, 40–120 ms, aligned by the same RMS onset detector.")
        for string,stem in enumerate(OPEN_STRINGS):
            files = [p for p in takes(args.bridge_samples,stem) if p.stem.endswith(("_03","_04"))]
            values = [("Held-out DI",np.median([measure_attack(p) for p in files],axis=0))]
            for root in args.renders or []:
                values.append((root.name,measure_attack(root/f"full-48000-{string}-0.wav")))
            for label,levels in values:
                print(f"{stem:6}  {label:25} "+" ".join(f"{x:6.1f}" for x in levels))
    if args.paper_e2:
        recorded, rendered = args.paper_e2
        print("\nAalto paper example · open E2, bridge pickup, 100 mm from bridge.")
        print("Same 12.5–17.5 kHz band and time windows as the attack table.")
        for label, levels in (("Aalto recording",measure_attack(recorded,.5)),
                              ("String Bench render",measure_attack(rendered))):
            print(f"{label:25} "+" ".join(f"{x:6.1f}" for x in levels))
        print("The recording's last window is near its pre-note noise floor.")


def plot_report(report, destination):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1,2,figsize=(12,4.3),sharey=True,layout="constrained")
    bands = [f"{lo/1000:g}–{hi/1000:g}" for lo,hi in BANDS]
    for axis, (group, traces) in zip(axes,report.items()):
        for label, values in traces.items():
            if label=="Fit recordings":
                continue
            axis.plot(bands,values,"o-",label=label)
        axis.set_title(group.capitalize()+" strings")
        axis.set_xlabel("Frequency band (kHz)")
        axis.tick_params(axis="x",labelrotation=26)
        axis.grid(alpha=.23,axis="y")
    axes[0].set_ylabel("Median partial decay (dB/s)")
    axes[1].legend()
    figure.suptitle("Bridge DI decay · 40–170 ms after onset")
    figure.savefig(destination,dpi=160)


if __name__ == "__main__":
    main()
