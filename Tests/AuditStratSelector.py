"""Measure selector levels and reconstruct both mixed positions from coil signals."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import next_fast_len, rfft, irfft

from MeasureStratDynamics import load


def report(folder, mixed, first, second, positions, slots, frets):
    notes = load(folder)
    cases = []
    for key, value in notes[mixed].items():
        if key[1]>frets:
            continue
        levels = np.array([value[0]-notes[route][key][0] for route in (first,second)])
        cases.append((max(levels),key,levels))
    cases.sort(key=lambda row: row[0])
    against_both,key,levels=cases[0]
    count=sum(row[0]<0 for row in cases)
    print(f"{mixed}: below both singles in {count}/{len(cases)} tests.")
    print(f"  Worst relative to the quieter single: {against_both:+.2f} dB, "
          f"string {6-key[0]}, fret {key[1]}. Relative to each: {levels.round(2)} dB.")

    def note(setting):
        return sf.read(folder/f"{setting}-{key[0]}-{key[1]}.wav")[0]

    actual=note(mixed)
    size=next_fast_len(2*len(actual))

    def transfer(position,slot):
        impulse=sf.read(folder/"circuit"/f"{position}-{slot}.wav")[0]
        return rfft(impulse,size)

    output=[]
    for route,position,slot in zip((first,second),positions[:2],slots):
        single=transfer(position,slot)
        loaded=transfer(positions[2],slot)
        window=np.abs(single)>1.e-7
        ratio=np.divide(loaded,single,out=np.zeros_like(single),where=window)
        output.append(irfft(rfft(note(route),size)*ratio,size)[:len(actual)])
    reconstructed=output[0]+output[1]
    residual=np.linalg.norm(reconstructed-actual)/np.linalg.norm(actual)
    reference=sum(np.mean(component**2) for component in output)
    phase_db=10*np.log10(np.mean(reconstructed**2)/reference)
    print(f"  Mixed output vs. reconstruction relative RMS residual: {20*np.log10(residual):.1f} dB.")
    print(f"  Phase interaction vs. incoherent energy of the loaded branches: {phase_db:+.2f} dB.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renders",type=Path)
    parser.add_argument("--frets",type=int,default=21)
    args=parser.parse_args()
    report(args.renders,"mixed","base","middle",(1,3,2),(0,1),args.frets)
    report(args.renders,"neck-mixed","middle","neck",(3,5,4),(1,2),args.frets)
