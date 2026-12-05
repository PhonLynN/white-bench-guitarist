"""Learn a right-wrist movement cue from paired strums and inertial recordings."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch import nn

from train_performance import WIDTH, batches, phrase
from train_sweep_performance import SweepPerformanceModel, grouped_batch, pools


FPS = 50
ROOTS = {name: pitch for pitch, names in enumerate(
    ("C", "C# Db", "D", "D# Eb", "E", "F", "F# Gb", "G", "G# Ab", "A", "A# Bb", "B"))
         for name in names.split()}


def best_lag(impulse, motion, begin, end, offsets):
    anchor = impulse[begin:end] - impulse[begin:end].mean()
    size = np.linalg.norm(anchor)
    best = (-1., 0)
    for lag in offsets:
        first, last = begin + lag, end + lag
        if first < 0 or last > len(motion):
            continue
        response = motion[first:last] - motion[first:last].mean()
        denominator = size * np.linalg.norm(response)
        if denominator > 1.e-9:
            best = max(best, (float(anchor @ response / denominator), lag))
    return best


def read_recording(path):
    rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines() if line]
    time = np.array([float(r[0]) for r in rows])
    direction = np.array([1. if r[1] == "D" else -1. for r in rows], dtype=np.float32)
    raw = np.loadtxt(path.with_suffix(".csv"), delimiter=",")[1:]
    if len(raw) < 100 or not np.all(np.isfinite(raw)) or not np.all(np.diff(raw[:, 3]) == 20):
        raise ValueError(f"Unexpected sensor clock in {path.name}")
    # The published sensor synchronization aligns signed Y jerk with
    # acoustic attacks. Confirm its lag independently in four time windows.
    jerk = gaussian_filter1d(raw[:, :3], .8, order=1, axis=0) * FPS
    radius = np.linalg.norm(jerk, axis=1)
    event_indices = np.round(time * FPS).astype(int)
    start = max(0, int(time[0] * FPS) - 6)
    stop = min(len(jerk), int(time[-1] * FPS) + 6)
    impulse = np.zeros(stop)
    np.add.at(impulse, event_indices[event_indices < stop], direction[event_indices < stop])
    impulse = gaussian_filter1d(impulse, .9)
    cor, lag = best_lag(impulse, jerk[:, 1], start, stop, range(-start, min(600, len(jerk) - stop + 1)))
    edges = np.linspace(start, stop, 5).astype(int)
    local = [best_lag(impulse, jerk[:, 1], a, b, range(lag - 9, lag + 10))
             for a, b in zip(edges[:-1], edges[1:])]
    if cor < .20 or any(c < .15 or abs(offset - lag) > 4 for c, offset in local):
        return None
    aligned = event_indices + lag
    if aligned.min() < 2 or aligned.max() + 2 >= len(radius):
        return None
    # A short RMS window gives a directly observed cue in log(g/s).
    # It measures wrist motion, with no conversion to pick contact force.
    amplitude = np.sqrt(np.mean(radius[aligned[:, None] + np.arange(-2, 3)] ** 2, axis=1))
    root = np.array([ROOTS[r[2].split("-", 1)[0]] for r in rows])
    third = np.array([3 if r[2].split("-", 1)[1] == "minor" else 4 for r in rows])
    chords = np.column_stack((48 + root, 48 + root + third, 55 + root))
    return time, direction, np.log1p(amplitude), chords, cor, lag


@dataclass
class WristTarget:
    direction: np.ndarray
    motion: np.ndarray


class WristPerformanceModel(SweepPerformanceModel):
    def __init__(self):
        super().__init__()
        self.wrist = nn.Sequential(nn.Linear(WIDTH + 5, 24), nn.GELU(), nn.Linear(24, 1))

    def wrist_intensity(self, pitch, features, valid, groups):
        hidden = self.encode(pitch, features, valid)
        context = pools(hidden, groups, valid)
        direction = features[..., -1:] * valid[..., None]
        first = valid.clone()
        first[:, 1:] &= groups[:, 1:] != groups[:, :-1]
        event_direction = torch.zeros_like(direction).scatter_add(
            1, groups[..., None], direction * first[..., None])
        previous_index = (groups - 1).clamp_min(0)[..., None]
        next_index = (groups + 1).clamp_max(groups.shape[1] - 1)[..., None]
        previous = event_direction.gather(1, previous_index) * (groups > 0)[..., None]
        following = event_direction.gather(1, next_index) * (groups < groups.shape[1] - 1)[..., None]
        condition = torch.cat((context, features[..., 5:7], direction, previous, following), dim=-1)
        return self.wrist(condition).squeeze(-1)


def inputs(takes, targets):
    pitch, features, _, _, valid, groups = grouped_batch(takes, {t.name: targets[t.name].direction for t in takes})
    strength = torch.zeros_like(pitch, dtype=torch.float32)
    anchor = valid.clone()
    anchor[:, 1:] &= groups[:, 1:] != groups[:, :-1]
    for index, take in enumerate(takes):
        n = len(take.pitch)
        strength[index, :n] = torch.from_numpy(targets[take.name].motion)
    return pitch, features, valid, groups, strength, anchor


@torch.inference_mode()
def metrics(model, takes, targets, baseline):
    z, y, direction = [], [], []
    for group in batches(takes, 16):
        pitch, features, valid, groups, truth, anchor = inputs(group, targets)
        z.extend(model.wrist_intensity(pitch, features, valid, groups)[anchor].numpy())
        y.extend(truth[anchor].numpy())
        direction.extend(features[..., -1][anchor].numpy())
    z, y, d = map(np.asarray, (z, y, direction))
    independent = np.where(d > 0., baseline[1], baseline[-1])
    return {"strokes": len(y), "mae_log_wrist_jerk": float(np.abs(z - y).mean()),
            "global_baseline_mae": float(np.abs(y - baseline[0]).mean()),
            "direction_baseline_mae": float(np.abs(y - independent).mean()),
            "correlation": float(np.corrcoef(z, y)[0, 1]),
            "observed_down_minus_up": float(y[d > 0].mean() - y[d < 0].mean()),
            "predicted_down_minus_up": float(z[d > 0].mean() - z[d < 0].mean())}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--recordings", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--relative-intensity", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(642)
    rng = np.random.default_rng(642)
    captures, targets, aligned, rejected = {}, {}, {}, []
    for path in sorted(args.recordings.glob("*.strums")):
        capture = read_recording(path)
        if capture is None:
            rejected.append(path.stem)
            continue
        t, d, y, chords, corr, lag = capture
        if args.relative_intensity:
            # Remove player and sensor gain differences from supervision.
            # No recording measurement is needed to predict this relative cue.
            y = y - np.median(y)
        aligned[path.stem] = {"correlation": corr, "lag_seconds": lag / FPS, "strokes": len(t)}
        takes = []
        for start in range(0, len(t), 24):
            part = slice(start, start + 24)
            nominal = t[part] - t[start]
            pitch = chords[part].ravel()
            onset = np.repeat(nominal, 3)
            name = f"{path.stem}/{start}"
            take = phrase(name, pitch, onset, np.full(len(pitch), .175), onset * 2,
                          2., onset, np.zeros(len(pitch), dtype=int))
            takes.append(take)
            targets[name] = WristTarget(np.repeat(d[part], 3), np.repeat(y[part], 3).astype(np.float32))
        captures[path.stem] = takes

    recording_train = sorted(key for key in captures if key.split("_")[1][0] in ("1", "2"))
    val_files = set(recording_train[::6])
    test_files = sorted(key for key in captures if key.split("_")[1].startswith("4"))
    training = [take for key in recording_train if key not in val_files for take in captures[key]]
    validation = [take for key in val_files for take in captures[key]]
    test = [take for key in test_files for take in captures[key]]
    d = np.concatenate([targets[t.name].direction[::3] for t in training])
    y = np.concatenate([targets[t.name].motion[::3] for t in training])
    baseline = {0: float(y.mean()), 1: float(y[d > 0].mean()), -1: float(y[d < 0].mean())}
    model = WristPerformanceModel()
    missing, extra = model.load_state_dict(torch.load(args.checkpoint, weights_only=True), strict=False)
    assert not extra and all(name.startswith("wrist.") for name in missing)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("wrist."))
    model.eval()  # Keep existing phrase and sweep predictions stable.
    optimizer = torch.optim.AdamW(model.wrist.parameters(), lr=.002, weight_decay=.02)
    groups = batches(training, 16)
    history = []
    best = float("inf")
    args.output.mkdir(parents=True, exist_ok=True)
    print("aligned recordings", len(captures), "training strokes", len(y), flush=True)
    for epoch in range(20):
        for i in rng.permutation(len(groups)):
            pitch, features, valid, group, label, anchor = inputs(groups[i], targets)
            prediction = model.wrist_intensity(pitch, features, valid, group)
            loss = nn.functional.l1_loss(prediction[anchor], label[anchor])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        result = metrics(model, validation, targets, baseline)
        history.append({"epoch": epoch + 1, **result})
        if result["mae_log_wrist_jerk"] < best:
            best = result["mae_log_wrist_jerk"]
            torch.save(model.state_dict(), args.output / "performance.pt")
    model.load_state_dict(torch.load(args.output / "performance.pt", weights_only=True))
    report = {"training_recordings": len(recording_train) - len(val_files),
              "validation_recordings": len(val_files), "heldout_player_recordings": len(test_files),
              "aligned": aligned, "rejected_alignment": rejected, "validation": history,
              "heldout_player": metrics(model, test, targets, baseline),
              "target": ("Within-recording relative log wrist jerk"
                         if args.relative_intensity else "Log of one plus wrist jerk RMS in g/s"),
              "input_timing": "Annotated actual stroke times and direction; chord categories encoded as pitch triads"}
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["heldout_player"], indent=2), flush=True)


if __name__ == "__main__":
    main()
