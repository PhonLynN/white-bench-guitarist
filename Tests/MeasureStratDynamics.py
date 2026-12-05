"""Measure Strat DI over the complete note, including its release."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from MeasureStratDecay import NOTES


# ISO 226:2023 Table B.1, 60-phon contour. Use it as a relative spectral
# weighting for the DI, not as an estimate of absolute listening SPL.
FREQUENCIES = np.array([20,25,31.5,40,50,63,80,100,125,160,200,250,315,400,500,
                        630,800,1000,1250,1600,2000,2500,3150,4000,5000,6300,8000,10000,12500])
SPL = np.array([109.4,104.2,99.1,94.2,89.9,85.8,81.9,78.5,75.4,72.4,69.7,67.4,
                65.4,63.5,62.1,60.8,59.8,60.0,62.1,63.2,60.0,57.4,56.4,57.7,61.0,
                66.4,71.5,73.2,68.6])


def levels(path):
    note,rate=sf.read(path)
    freq=np.fft.rfftfreq(len(note),1/rate)
    contour=np.interp(np.log(np.maximum(freq,20)),np.log(FREQUENCIES),SPL)
    spectrum=abs(np.fft.rfft(note))**2
    weighted=10*np.log10(2*np.sum(spectrum*10**((60-contour)/10))/len(note)**2)
    rms=10*np.log10(np.mean(note*note))
    head=note[:round(.015*rate)]
    body=note[round(.04*rate):round(.12*rate)]
    transient=10*np.log10(np.mean(head*head)/np.mean(body*body))
    high=signal.sosfilt(signal.butter(4,(2500,9500),fs=rate,btype="bandpass",output="sos"),note)
    texture=10*np.log10(np.mean(high[:len(head)]**2)/np.mean(body*body))
    return np.array([weighted,rms,transient,texture])


def load(folder):
    result=defaultdict(dict)
    for path in sorted(folder.glob("*.wav")):
        setting,string,fret=path.stem.rsplit("-",2)
        result[setting][int(string),int(fret)]=levels(path)
    if not result["base"]:
        raise ValueError(f"No dynamics renders in {folder}")
    return result


def fit_register(data):
    # Fit a shared, smooth pitch trend. Median-center each pickup setting
    # separately so its overall output level is preserved.
    pitch, level = [], []
    for setting in ("base","neck","mixed"):
        entries=data[setting]
        center=np.median([row[0] for row in entries.values()])
        for (string,fret),row in entries.items():
            pitch.append(NOTES[string]+fret)
            level.append(row[0]-center)
    low,high=min(pitch),max(pitch)
    coordinates=np.asarray(pitch)
    trend=np.polyfit((coordinates-low)/(high-low),level,2)
    center=np.median(np.polyval(trend,(coordinates-low)/(high-low)))
    return low,high,np.array([0.,0.,center])-trend


def compare(folder):
    data=load(folder)
    print(folder.name)
    print("Levels: whole-note weighted dB, whole-note RMS dBFS, attack/body dB, attack texture/body dB.")
    for preset in ("base","neck","mixed"):
        for low,high in ((40,55),(56,71),(72,88)):
            subset=[v for (s,f),v in data[preset].items() if low<=NOTES[s]+f<=high]
            print(f"{preset:5} {low:2}–{high:2}  {np.median(subset,axis=0).round(2)}")
    for preset in ("base","soft","hard"):
        print(f"{preset} open string attack texture", [round(data[preset][s,0][3],1) for s in range(6)])
    for a,b in (("hard","soft"),("strong","light")):
        delta=np.array([data[a][p]-data[b][p] for p in data[a]])
        print(f"{a} minus {b}: median {np.median(delta,axis=0).round(2)}; "
              f"weighted range {delta[:,0].min():.2f} to {delta[:,0].max():.2f} dB")
    low,high,fit=fit_register(data)
    print(f"Compensation polynomial in dB (MIDI {low}–{high}, normalized to 0–1): {fit}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="+")
    for folder in parser.parse_args().folders:
        compare(folder)
