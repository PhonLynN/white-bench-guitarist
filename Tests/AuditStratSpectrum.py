"""Compare harmonic shape and isolate String Bench stages using bridge DI.

Requires numpy, scipy, soundfile and matplotlib. Render the model cases with
StringBenchProbe --strat-spectrum-audit and the Aalto case with
StringBenchProbe --strat-probes <folder> 100.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from MeasureStratDecay import NOTES, OPEN_STRINGS, read_note, takes


WINDOWS = ((.005,.045),(.045,.115))
STAGES = ("ideal","contact","tension","full","pickup-closer","pick-closer","both-closer")
BANDS = ((80,500),(500,1500),(1500,4000))


def spectrum(samples, rate, start, end):
    window = samples[round(start*rate):round(end*rate)]
    size = 1 << int(np.ceil(np.log2(len(window)*8)))
    return np.fft.rfftfreq(size,1/rate), abs(np.fft.rfft(window*np.hanning(len(window)),size))


def profile(path, note, search=.12):
    samples, rate = read_note(path,onset_search=search)
    nominal = 440*2**((note-69)/12)
    freq, magnitude = spectrum(samples,rate,.04,.24)

    def peak(frequency, radius):
        selection = abs(freq-frequency)<radius
        return freq[selection][np.argmax(magnitude[selection])]

    fund = peak(nominal,.06*nominal)
    # Estimate the small stiff-string stretch from the low/medium harmonics.
    # Limit the search to a fraction of one mode spacing in each window.
    orders = np.arange(4,min(20,int(3500/fund))+1)
    observed = np.array([peak(n*fund,.28*fund) for n in orders])
    bend = max(0.,np.median(((observed/(orders*fund))**2-1)/(orders**2-1)))
    orders = np.arange(1,int(4200/nominal)+1)
    centers = orders*fund*np.sqrt((1+bend*orders**2)/(1+bend))
    levels = []
    for start,end in WINDOWS:
        freq, magnitude = spectrum(samples,rate,start,end)
        peaks = np.array([magnitude[abs(freq-center)<.28*fund].max() for center in centers])
        peaks /= np.linalg.norm(peaks[:8])
        levels.append(20*np.log10(np.maximum(peaks,1e-6)))
    return np.array(levels)


def errors(measured, reference, strings=range(6)):
    comparisons = []
    for low,high in BANDS:
        residuals = []
        for string in strings:
            expected = reference[string]
            hz = 440*2**((NOTES[string]-69)/12)*np.arange(1,expected.shape[1]+1)
            for window in range(len(WINDOWS)):
                # Ignore reference components more than 35 dB below the
                # strongest partial in this window and below the noise budget.
                keep = (hz>=low) & (hz<high) & (expected[window]>expected[window].max()-35)
                residuals.extend(abs(measured[string][window,keep]-expected[window,keep]))
        comparisons.append(f"{np.median(residuals):5.1f}" if residuals else "    —")
    return " / ".join(comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bridge_samples",type=Path)
    parser.add_argument("renders",type=Path)
    parser.add_argument("--aalto",nargs=2,type=Path,metavar=("RECORDING","RENDER"))
    parser.add_argument("--plot",type=Path)
    args=parser.parse_args()
    references, recorded = [], []
    for stem,note in zip(OPEN_STRINGS,NOTES):
        paths = takes(args.bridge_samples,stem)
        if len(paths)!=8:
            parser.error(f"Expected 8 open-string recordings for {stem}")
        profiles = np.array([profile(path,note) for path in paths])
        recorded.append(profiles)
        references.append(np.median(profiles,axis=0))
    renders = {stage:[profile(args.renders/f"{stage}-{s}.wav",note)
                      for s,note in enumerate(NOTES)] for stage in STAGES}

    print("Bridge DI harmonic shape relative to the energy in the first eight partials.")
    print("Combined median absolute partial error in dB for 5–45 and 45–115 ms.")
    print("Frequency groups   80–500 / 500–1500 / 1500–4000 Hz")
    for stage, measured in renders.items():
        print(f"{stage:16} {errors(measured,references)}")
    print("\nControlled changes in the model versus a full-model pluck.")
    for stage in ("ideal","contact","tension","pickup-closer","pick-closer","both-closer"):
        print(f"{stage:16} {errors(renders[stage],renders['full'])}")

    impulse, rate = sf.read(args.renders/"circuit.wav")
    response = abs(np.fft.rfft(impulse))
    freqs = np.fft.rfftfreq(len(impulse),1/rate)
    response /= np.interp(100,freqs,response)
    test_hz = [200,500,1000,1500,2000,3000,4000,6000,10000]
    print("\nOutput from the bridge coil circuit alone, relative to 100 Hz.")
    print("Hz       "+" ".join(f"{f:6}" for f in test_hz))
    print("dB       "+" ".join(f"{20*np.log10(m):6.1f}" for m in np.interp(test_hz,freqs,response)))
    print((args.renders/"contact-grid.txt").read_text().strip())

    if args.aalto:
        real = profile(args.aalto[0],NOTES[0],.5)
        model = profile(args.aalto[1],NOTES[0])
        print("\nAalto: open low E, bridge DI, plucked 100 mm from the bridge.")
        print("Harmonics      "+"".join(f"{i:6}" for i in range(1,17)))
        for name,item in (("Recorded",real),("Model",model),("Pickup -10 mm",renders["both-closer"][0])):
            print(f"{name:15}"+"".join(f"{x:6.1f}" for x in item[1,:16]))
    if args.plot:
        figure, axes=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True,layout="constrained")
        for string, axis in enumerate(axes.flat):
            count = min(18,references[string].shape[1])
            harmonics = np.arange(1,count+1)
            p10,p90 = np.percentile(recorded[string][:,1,:count],[10,90],axis=0)
            axis.fill_between(harmonics,p10,p90,alpha=.16,label="Real takes · 10–90%")
            axis.plot(harmonics,references[string][1,:count],"o-",label="Real median")
            axis.plot(harmonics,renders["full"][string][1,:count],"o-",label="String Bench")
            axis.set_title(OPEN_STRINGS[string].split("_")[0])
            axis.set_xticks([1,4,8,12,16])
            axis.grid(alpha=.24,axis="y")
        axes[0,0].legend(fontsize=8,loc="lower left")
        figure.supxlabel("Harmonic number")
        figure.supylabel("Relative partial level (dB)")
        figure.suptitle("Bridge DI harmonic shape · 45–115 ms after onset")
        figure.savefig(args.plot,dpi=150)


if __name__=="__main__":
    main()
