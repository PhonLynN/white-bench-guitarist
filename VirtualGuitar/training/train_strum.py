"""Fit a local strum timing model from the Guitar-TECHS chord MIDI annotations."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import mido
import numpy as np

DATASET = "https://doi.org/10.5281/zenodo.14963133"
OPEN_PITCH = {"E": 40, "A": 45, "D": 50, "G": 55, "B": 59, "e": 64}
MIN_FOR_FIT = 24


@dataclass(frozen=True)
class Strum:
    player: str
    take: str
    onsets: tuple
    direction: str
    span: int
    duration: float
    quarters: tuple

    def features(self):
        span = self.span - 3
        up = float(self.direction == "up")
        return (1., span, up, span * up)

    def targets(self):
        intervals = np.diff((0., *self.quarters, 1.))
        return np.log(intervals[:3] / intervals[3])


def midi_onsets(file):
    midi = mido.MidiFile(file)
    if midi.type == 2:
        raise ValueError(f"Expected a synchronous MIDI file: {file}")
    tracks = [(i, track.name) for i, track in enumerate(midi.tracks) if track.name in OPEN_PITCH
              and any(msg.type == "note_on" and msg.velocity > 0 for msg in track)]
    if len(tracks) < 3 or len({name for _, name in tracks}) != len(tracks):
        return [], 0

    # Some files use different MIDI channels for the same string. The
    # named tracks are the string labels, with one global tempo map.
    string_tracks = dict(tracks)
    order = list(OPEN_PITCH)
    events = []
    for i, track in enumerate(midi.tracks):
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                events.append((tick, 0, i, msg.tempo))
            elif i in string_tracks and msg.type == "note_on" and msg.velocity > 0:
                events.append((tick, 1, i, msg.note))

    last_tick = 0
    seconds = 0.
    tempo = 500000
    onsets = []
    for tick, kind, track, value in sorted(events):
        seconds += mido.tick2second(tick - last_tick, midi.ticks_per_beat, tempo)
        last_tick = tick
        if kind == 0:
            tempo = value
        else:
            name = string_tracks[track]
            onsets.append((seconds, order.index(name), value - OPEN_PITCH[name]))
    return onsets, len(tracks)


def grouped(onsets, gap=.31):
    if not onsets:
        return
    start = 0
    for pos in range(1, len(onsets)):
        if onsets[pos][0] - onsets[pos - 1][0] >= gap:
            yield onsets[start:pos]
            start = pos
    yield onsets[start:]


def strum_from_group(group, take, player, expected, counts):
    times, strings, frets = np.asarray(group).T
    if len(group) != expected or len(set(strings)) != expected:
        counts["incomplete_or_repeat"] += 1
        return None
    if np.any((frets < 0) | (frets > 22)):
        counts["out_of_range"] += 1
        return None
    deltas = np.diff(strings)
    if not (np.all(deltas > 0) or np.all(deltas < 0)):
        counts["inconsistent_string_order"] += 1
        return None
    if np.min(np.diff(times)) < .0015:
        counts["simultaneous_or_near_tie"] += 1
        return None
    duration = float(times[-1] - times[0])
    if not .012 <= duration <= .32:
        counts["outside_initial_duration_range"] += 1
        return None
    phase = np.abs(strings - strings[0]) / abs(strings[-1] - strings[0])
    quarters = tuple(np.interp((.25, .50, .75), phase, (times - times[0]) / duration))
    if np.min(np.diff((0., *quarters, 1.))) < .027:
        counts["extreme_quarter_interval"] += 1
        return None
    counts["retained"] += 1
    return Strum(player, take, tuple(group), "down" if deltas[0] > 0 else "up",
                 int(abs(strings[-1] - strings[0])), duration, quarters)


def load_strums(root):
    rows = []
    counts = {}
    for file in sorted(root.rglob("*.mid")):
        player = file.relative_to(root).parts[0].split("_")[0]
        player_counts = counts.setdefault(player, Counter())
        onsets, expected = midi_onsets(file)
        player_counts["midi_files"] += 1
        for group in grouped(onsets):
            example = strum_from_group(group, file.name, player, expected, player_counts)
            if example:
                rows.append(example)
    return rows, counts


def fit(rows):
    inputs = np.asarray([s.features() for s in rows])
    outputs = np.asarray([s.targets() for s in rows])
    players = Counter(s.player for s in rows)
    importance = np.asarray([len(rows) / (len(players) * players[s.player]) for s in rows])
    weighted = inputs * importance[:, None]
    ridge = np.diag([18., 24., 24., 36.])
    coefficients = np.linalg.solve(weighted.T @ inputs + ridge, weighted.T @ outputs)
    residuals = outputs - inputs @ coefficients
    factor = []
    for normal in (np.array([s.direction == "down" for s in rows]), np.array([s.direction == "up" for s in rows])):
        # Regularize the covariance so sparse directions stay usable.
        covariance = np.cov(residuals[normal].T, aweights=importance[normal])
        regularized = .95 * covariance + .05 * np.diag(np.diag(covariance)) + np.eye(3) * 1e-6
        factor.append(np.linalg.cholesky(regularized))
    return coefficients, np.asarray(factor)


def quarter_times(log_ratios):
    intervals = np.exp(np.clip(log_ratios, -3., 3.))
    return np.cumsum(intervals, axis=-1) / (1. + np.sum(intervals, axis=-1, keepdims=True))


def validate(rows):
    result = {}
    for player in sorted({s.player for s in rows}):
        training = [s for s in rows if s.player != player]
        held_out = [s for s in rows if s.player == player]
        if any(sum(s.direction == direction for s in training) < MIN_FOR_FIT for direction in ("down", "up")):
            raise ValueError("Each training fold needs both directions")
        weights, covariance = fit(training)
        prediction = np.asarray([s.features() for s in held_out]) @ weights
        actual = np.asarray([s.quarters for s in held_out])
        rng = np.random.default_rng(2703)
        sampled = []
        independent = []
        for s in held_out:
            factor = covariance[int(s.direction == "up")]
            z = rng.standard_normal((128, 3))
            sampled.append(z @ factor.T)
            independent.append(z * np.sqrt(np.sum(factor * factor, axis=1)))
        predicted = quarter_times(prediction[:, None, :] + sampled)
        independent = quarter_times(prediction[:, None, :] + independent)

        def energy_score(samples):
            # Multivariate proper scoring rule. It rewards calibrated joint
            # distributions rather than matching a single random draw.
            distance = np.linalg.norm(samples - actual[:, None, :], axis=2).mean()
            pair_distance = np.linalg.norm(samples[:, :64] - samples[:, 64:], axis=2).mean()
            return float(distance - .5 * pair_distance)

        middle = np.asarray([.25, .50, .75])
        low, high = np.quantile(predicted, [.05, .95], axis=1)
        coverage = np.logical_and(actual >= low, actual <= high).mean(axis=0)
        result[player] = {
            "training_rows": len(training),
            "held_out_rows": len(held_out),
            "median_quarter_time_error": float(np.median(abs(quarter_times(prediction) - actual))),
            "uniform_quarter_time_error": float(np.median(abs(middle - actual))),
            "energy_score_correlated": energy_score(predicted),
            "energy_score_independent": energy_score(independent),
            "energy_score_uniform": energy_score(np.broadcast_to(middle, predicted.shape)),
            "central_90_percent_coverage": coverage.tolist(),
        }
    return result


def write_header(path, weights, covariance, size):
    def row(v):
        return "{" + ", ".join(f"{x:.9g}" for x in v) + "}"
    lines = [
        "// Generated by training/train_strum.py from Guitar-TECHS chord MIDI annotations.",
        "// Pedroza, Abreu, Corey and Roman, Guitar-TECHS (ICASSP 2025), CC BY 4.0.",
        f"// {DATASET} | {size} filtered strums.",
        "constexpr double timingWeights[4][3]{",
        *(f"    {row(v)}," for v in weights),
        "};",
        "constexpr double timingNoise[2][6]{",
        *(f"    {row(c[np.tril_indices(3)])}," for c in covariance),
        "};",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi_root", type=Path, help="Extracted Guitar-TECHS P1/P2 chord MIDI folders")
    parser.add_argument("output", type=Path, help="Destination for the audit JSON, examples CSV and model weights")
    args = parser.parse_args()
    rows, counts = load_strums(args.midi_root)
    if len({s.player for s in rows}) < 2:
        raise ValueError("At least two independent players are needed for a held-out audit")

    metrics = validate(rows)
    weights, noise = fit(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_header(args.output / "StrumTimingModel.inc", weights, noise, len(rows))
    with (args.output / "examples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("player", "take", "direction", "string_span", "duration_seconds",
                         "quarter_times", "string_fret_time"))
        for s in rows:
            writer.writerow((s.player, s.take, s.direction, s.span, s.duration, json.dumps(s.quarters), json.dumps(s.onsets)))
    report = {
        "source": DATASET,
        "source_license": "CC BY 4.0",
        "filter_counts": counts,
        "directions": Counter(s.direction for s in rows),
        "spans": Counter(s.span for s in rows),
        "leave_one_player_out": metrics,
        "duration_quantiles_ms": (np.percentile([s.duration for s in rows], [5, 25, 50, 75, 95]) * 1000).tolist(),
        "scope": "Normalized within-stroke timing; absolute sweep duration is supplied by the caller.",
    }
    result = json.dumps(report, indent=2)
    (args.output / "training-audit.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
