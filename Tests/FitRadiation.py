
"""Estimate eight radiating modes from the Mores bridge-impact archive (48 kHz)."""
import argparse
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("measurements", help="qualified_selected_impulses.mat from Zenodo record 4604577")
parser.add_argument("--instrument", type=int, default=21, help="1-based archive position")
args = parser.parse_args()
data = loadmat(args.measurements)["qualified_selected_impulses"][args.instrument - 1, :24000]
force = np.fft.rfft(data[:, 0], 48000)
mics = np.fft.rfft(data[:, 3:6], 48000, axis=0)
pressure_per_force = mics * np.conj(force[:, None]) / (
    np.abs(force[:, None]) ** 2 + np.max(np.abs(force)) ** 2 * 1e-5
)
amplitude = gaussian_filter1d(np.sqrt(np.mean(np.abs(pressure_per_force) ** 2, axis=1)), 1.9)
lo, hi = 78, 1450
peak = np.max(amplitude[lo:hi])
indices, _ = find_peaks(amplitude, distance=24, prominence=peak * 0.035)
indices = [i for i in indices if lo <= i < hi]
strongest = sorted(sorted(indices, key=lambda i: amplitude[i], reverse=True)[:8])
widths = peak_widths(amplitude, strongest, rel_height=0.5)[0]
for i, width in zip(strongest, widths):
    print(f"{i} Hz, {amplitude[i] / peak:.3f} relative magnitude, {width:.1f} Hz width")

