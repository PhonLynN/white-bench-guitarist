"""Measure the S / QT exports and reproduce two transient experiments in LTspice."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math
import subprocess

import numpy as np
import soundfile as sf


NOTE = 155.56349  # Eb3, the isolated first note.
ATTACKS = (.162, .586, 1.010, 1.578, 1.860, 2.145, 2.426, 2.850, 3.274,
           3.842, 4.123, 4.407, 4.691, 5.115, 5.539, 6.106, 6.389, 6.672,
           6.956, 7.238, 7.520, 7.804, 8.089, 8.370, 8.651, 8.936)
FIRST_WINDOWS = {'head': (.000, .012), 'hold': (.040, .120), 'tail': (.240, .350)}
BANDS = {'low': 1600, 'high': 5000}


def db(amplitude):
    return float(20 * np.log10(np.maximum(1e-12, amplitude)))


def rms(samples):
    return float(np.sqrt(np.mean(samples ** 2)))


def cut(samples, rate, start, end):
    return samples[round(start * rate):round(end * rate)]


def first_onset(samples, rate, guess):
    # A short energy envelope with a 20% threshold ignores the low-level MP3 lead-in.
    width = round(.002 * rate)
    smooth = np.sqrt(np.convolve(samples ** 2, np.ones(width) / width, mode='same'))
    peak = np.max(cut(smooth, rate, guess, guess + .080))
    start = max(0, round((guess - .016) * rate))
    hit = np.flatnonzero(smooth[start:round((guess + .015) * rate)] > .20 * peak)
    if not hit.size:
        raise ValueError('First onset outside the measurement window')
    return (start + hit[0]) / rate


def harmonic_amplitudes(samples, rate, count=10):
    size = max(32768, len(samples) * 2)
    win = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * win, n=size)) * 2 / np.sum(win)
    freq = np.fft.rfftfreq(size, 1 / rate)
    return np.array([np.max(spectrum[abs(freq - NOTE * i) < 5.0 + .8 * i])
                     for i in range(1, count + 1)])


def first_metrics(audio, rate, onset):
    measured = {key: rms(cut(audio, rate, onset + start, onset + end))
                for key, (start, end) in FIRST_WINDOWS.items()}
    harmonic = harmonic_amplitudes(cut(audio, rate, onset + .040, onset + .150), rate)
    times = np.arange(.090, .361, .024)
    tracks = np.array([harmonic_amplitudes(cut(audio, rate, onset + t - .028, onset + t + .028), rate)
                       for t in times])
    slopes = np.polyfit(times, 20 * np.log10(tracks.clip(1e-12)), 1)[0]
    return {
        'head_over_hold_db': db(measured['head'] / measured['hold']),
        'tail_over_hold_db': db(measured['tail'] / measured['hold']),
        'harmonics_db_rel_h1': [db(x / harmonic[0]) for x in harmonic],
        'harmonic_slopes_db_per_s': slopes.tolist(),
        'track_time': times.tolist(),
        'tracks_db_rel_early_h1': (20 * np.log10(tracks.clip(1e-12) / tracks[0, 0])).tolist(),
    }


def band_stats(samples, rate, slots):
    results = []
    for when in slots:
        def energy(start, end):
            clip = cut(samples, rate, when + start, when + end)
            power = np.abs(np.fft.rfft(clip * np.hanning(len(clip)), n=4096)) ** 2
            hz = np.fft.rfftfreq(4096, 1 / rate)
            return float(np.sum(power[(hz >= 1600) & (hz < 5000)]) /
                         np.sum(power[(hz >= 100) & (hz < 8000)]))
        results.append([10 * math.log10(energy(.000, .018)), 10 * math.log10(energy(.045, .125))])
    return np.array(results)


def replay_netlist(onsets):
    lines = ['Audio replay, fixed measurement filters']
    for name, t in onsets.items():
        lines.append(f'V{name} {name} 0 wavefile={name}_mono.wav chan=0')
        # Buffered first-order high and low passes, identical for each input.
        for tag, frequency in BANDS.items():
            if tag == 'low':
                lines += [f'C{name}hp {name} {name}hp {1/(2*math.pi*1000*frequency):.12g}',
                          f'R{name}hp {name}hp 0 1k']
            else:
                lines += [f'R{name}lp {name}hpb {name}band 1k',
                          f'C{name}lp {name}band 0 {1/(2*math.pi*1000*frequency):.12g}']
        lines.append(f'E{name}buffer {name}hpb 0 {name}hp 0 1')
        for window, (start, end) in FIRST_WINDOWS.items():
            for suffix in ('', 'band'):
                lines.append(f'.meas tran {name}_{window}{suffix} RMS V({name}{suffix}) '
                             f'FROM={t+start:.9f} TO={t+end:.9f}')
    outputs = ' '.join(f'V({name}{suffix})' for name in onsets for suffix in ('', 'band'))
    lines += [f'.save {outputs}', '.tran 0 0.55 0 10u',
              '.options plotwinsize=0 numdgt=7', '.end']
    return '\n'.join(lines) + '\n'


def modal_netlist(slope_s, slope_qt):
    # Mobility analogy: branch voltage is velocity, source current is projected force.
    # One parallel RLC branch per harmonic; one voltage sum per pickup observation point.
    mass = .002
    count = 32
    lines = ['Preloaded Eb3 modal string, controlled changes one variable at a time',
             'Vslow slow 0 PWL(0 0.12 0.030 0.12 0.03220 0)',
             'Vfast fast 0 PWL(0 0.12 0.030 0.12 0.03015 0)']
    configurations = {'slow': ('slow', slope_s, .21), 'fast': ('fast', slope_s, .21),
                      'node': ('fast', slope_s, .49), 'loss': ('fast', slope_qt, .21)}
    for name, (drive, fundamental_slope, pluck_position) in configurations.items():
        for i in range(1, count+1):
            node = f'{name}_{i}'
            hz = NOTE*i
            decay = -fundamental_slope*math.log(10)/20 if i == 1 else 3.6 + .14*i + .021*i*i
            decay = max(.1, decay)
            strength = math.sin(math.pi*i*pluck_position)
            lines += [f'G{node} 0 {node} {drive} 0 {strength:.12g}',
                      f'C{node} {node} 0 {mass}',
                      f'R{node} {node} 0 {1/(2*mass*decay):.12g}',
                      f'L{node} {node} 0 {1/(mass*(2*math.pi*hz)**2):.12g} Rser=0']
    observations = {'slow_release': ('slow', .18), 'fast_release': ('fast', .18),
                    'pickup_moved': ('fast', .095), 'pluck_near_midpoint': ('node', .18),
                    'lower_loss': ('loss', .18)}
    for name, (bank, pos) in observations.items():
        terms = [f'({math.sin(math.pi*i*pos):.10g})*V({bank}_{i})' for i in range(1, count+1)]
        lines.append(f'B{name} {name} 0 V=' + terms[0])
        lines.extend('+ +' + term for term in terms[1:])
    outputs = ' '.join(f'V({name})' for name in observations)
    lines += [f'.save {outputs}', f'.wave modal_output.wav 24 44100 {outputs}',
              '.options plotwinsize=0 numdgt=7', '.tran 0 0.43 0 8u', '.end']
    return '\n'.join(lines) + '\n', list(observations)


def run_ltspice(executable, folder, stem, data):
    circuit = folder / f'{stem}.cir'
    raw = circuit.with_suffix('.raw')
    log = circuit.with_suffix('.log')
    for generated in (raw, log):
        generated.unlink(missing_ok=True)
    circuit.write_text(data, encoding='ascii')
    start = subprocess.STARTUPINFO()
    start.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    start.wShowWindow = subprocess.SW_HIDE
    subprocess.run([str(executable), '-b', circuit.name], cwd=folder, timeout=90, check=True, startupinfo=start)
    content = log.read_bytes()
    rendered = content.decode('utf-16' if content.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8', errors='replace')
    if not raw.is_file() or raw.stat().st_size < 1000 or 'Total elapsed time' not in rendered:
        raise RuntimeError(f'{stem} did not complete a transient simulation: {rendered}')
    return rendered


def log_measurements(log, names):
    import re
    values = {}
    for name in names:
        for window in FIRST_WINDOWS:
            for suffix in ('', 'band'):
                key = f'{name}_{window}{suffix}'
                match = re.search(rf'^{key}\s*:\s*.*?=\s*([-+\d.eE]+)', log, re.MULTILINE | re.IGNORECASE)
                if not match:
                    raise RuntimeError(f'Missing LTspice measurement {key}')
                values[key] = float(match[1])
    return values


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('s', type=Path)
    parser.add_argument('qt', type=Path)
    parser.add_argument('--ltspice', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results, onsets = {}, {}
    for name in ('s', 'qt'):
        audio, rate = sf.read(getattr(args, name), always_2d=True)
        mono = audio.mean(axis=1)
        sf.write(output / f'{name}_mono.wav', mono[:round(.575*rate)], rate, subtype='PCM_24')
        onset = first_onset(mono, rate, ATTACKS[0])
        onsets[name] = onset
        bands = band_stats(mono, rate, [when + onset - ATTACKS[0] for when in ATTACKS])
        results[name] = {'rate': rate, 'duration': len(audio) / rate, 'onset': onset,
                         'peak_dbfs': db(np.max(abs(mono))), 'rms_dbfs': db(rms(mono)),
                         'band_median_db': np.median(bands, axis=0).tolist(),
                         'band_by_attack_db': bands.tolist(), **first_metrics(mono, rate, onset)}
    replay = run_ltspice(args.ltspice, output, 'recordings', replay_netlist(onsets))
    v = log_measurements(replay, onsets)
    for name in onsets:
        results[name]['spice'] = {f'{window}_band_over_direct_db': db(v[f'{name}_{window}band']/v[f'{name}_{window}'])
                                  for window in FIRST_WINDOWS}
        results[name]['spice']['tail_over_hold_db'] = db(v[f'{name}_tail']/v[f'{name}_hold'])
    circuit, names = modal_netlist(*(results[name]['harmonic_slopes_db_per_s'][0] for name in onsets))
    run_ltspice(args.ltspice, output, 'modal_trials', circuit)
    simulation, rate = sf.read(output / 'modal_output.wav', always_2d=True)
    if simulation.shape[1] != len(names):
        raise RuntimeError('Incomplete simulated WAV')
    results['spice_model'] = {name: first_metrics(simulation[:, i], rate, .030) for i, name in enumerate(names)}
    (output / 'measurements.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    for name in onsets:
        row = results[name]
        print(name, 'onset', round(row['onset'], 6), 'RMS dBFS', round(row['rms_dbfs'], 2),
              'head/hold dB', round(row['head_over_hold_db'], 2), 'tail/hold dB', round(row['tail_over_hold_db'], 2),
              '\n harmonics', np.round(row['harmonics_db_rel_h1'], 1),
              '\n slopes dB/s', np.round(row['harmonic_slopes_db_per_s'], 1),
              '\n band median dB', np.round(row['band_median_db'], 1), '\n LTspice', row['spice'])
    for name, row in results['spice_model'].items():
        print(name, 'head/hold', round(row['head_over_hold_db'], 2),
              'tail/hold', round(row['tail_over_hold_db'], 2),
              'H2/H1', round(row['harmonics_db_rel_h1'][1], 2),
              'H1 slope', round(row['harmonic_slopes_db_per_s'][0], 2))


if __name__ == '__main__':
    main()
