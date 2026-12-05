"""Continue phrase-model training with jointly learned within-sweep trajectories."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_performance import (
    MODES, TIMING_UNIT, TUNING, WIDTH, PerformanceModel, acoustic_phrases,
    batch, batches, electric_phrases, phrase,
)


def observed_directions(take):
    """Derive directions only where the source records a resolved string sequence."""
    directions = take.features[:, -1].copy()
    groups = np.unique(take.onset, return_inverse=True)[1]
    for i in np.unique(groups):
        indexes = np.flatnonzero(groups == i)
        if len(indexes) < 3 or directions[indexes[0]]:
            continue
        order = indexes[np.argsort(take.measured[indexes])]
        times = take.measured[order]
        if np.min(np.diff(times)) < .0013 or not .008 <= np.ptp(times) <= .085:
            continue
        delta = np.diff(take.strings[order])
        if np.all(delta > 0):
            directions[indexes] = 1.
        elif np.all(delta < 0):
            directions[indexes] = -1.
    return directions


def grouped_batch(takes, directions):
    inputs = batch(takes)
    features, valid = inputs[1], inputs[-1]
    groups = torch.zeros_like(inputs[0])
    for i, take in enumerate(takes):
        count = len(take.pitch)
        groups[i, :count] = torch.from_numpy(np.unique(take.onset, return_inverse=True)[1])
        features[i, :count, -1] = torch.from_numpy(directions[take.name])
    return (*inputs, groups)


def pools(values, groups, valid):
    indexes = groups[..., None].expand_as(values)
    total = torch.zeros_like(values).scatter_add(1, indexes, values * valid[..., None])
    size = torch.zeros_like(valid, dtype=values.dtype).scatter_add(1, groups, valid.to(values.dtype))
    return (total / size.clamp_min(1.)[..., None]).gather(1, indexes)


class SweepPerformanceModel(PerformanceModel):
    def __init__(self):
        super().__init__()
        self.sweep = nn.Sequential(nn.Linear(WIDTH + 2, 32), nn.GELU(), nn.Linear(32, MODES * 2))

    def forward(self, pitch, features, valid, groups):
        hidden = self.encode(pitch, features, valid)
        modes, strings, mean, scale = self.decode(hidden, pitch, valid)
        context = pools(hidden, groups, valid)
        direction = features[..., -1:]
        register_span = features[..., 8:9] + features[..., 9:10]
        coefficients = self.sweep(torch.cat((context, direction, register_span), dim=-1))
        slope, curvature = coefficients.reshape(*pitch.shape, 2, MODES).unbind(-2)
        # All notes in an explicitly directed sweep share a timing curve.
        # Its slope and curvature have no sign constraints and are learned.
        relative_pitch = (features[..., 8:9] - features[..., 9:10]) / (
            2. * register_span.clamp_min(.042))
        curve = relative_pitch * slope + relative_pitch.square() * curvature
        group_mean = pools(mean, groups, valid)
        directed_mean = group_mean + curve - pools(curve, groups, valid)
        return modes, strings, torch.where(direction != 0, directed_mean, mean), scale


def objective(model, pitch, features, target_strings, target_time, valid, groups):
    modes, strings, means, scale = model(pitch, features, valid, groups)
    labels = target_strings[..., None, None].expand(*target_strings.shape, MODES, 1)
    assignment = -strings.log_softmax(-1).gather(-1, labels).squeeze(-1)
    timing = .5 * ((target_time[..., None] - means) / scale).square() + scale.log()
    evidence = -((assignment + timing) * valid[..., None]).sum(1)
    joint = (-torch.logsumexp(modes.log_softmax(-1) + evidence, dim=1) / valid.sum(1)).mean()

    # Pairwise supervision uses actual timestamps, including their direction
    # changes. Each mode is trained to respect the same observed ordering.
    score = torch.zeros((), dtype=means.dtype, device=means.device)
    pairs = torch.zeros((), dtype=means.dtype, device=means.device)
    for step in range(1, min(6, means.shape[1])):
        actual = target_time[:, step:] - target_time[:, :-step]
        usable = ((groups[:, step:] == groups[:, :-step]) & valid[:, step:]
                  & (features[:, step:, -1] != 0.) & (actual.abs() > .001 / TIMING_UNIT))
        predicted = means[:, step:] - means[:, :-step]
        error = F.softplus(-predicted * actual.sign()[..., None] / .16).mean(-1)
        score = score + (error * usable).sum()
        pairs = pairs + usable.sum()
    return joint + .82 * score / pairs.clamp_min(1.)


@torch.inference_mode()
def infer(model, takes, directions):
    inputs = grouped_batch(takes, directions)
    pitch, features, _, _, valid, groups = inputs
    if isinstance(model, SweepPerformanceModel):
        modes, strings, timing, _ = model(pitch, features, valid, groups)
    else:
        modes, strings, timing, _ = model(pitch, features, valid)
    weights = modes.softmax(-1)
    expected = (weights[:, None] * timing).sum(-1)
    positions = (weights[:, None, :, None] * strings.softmax(-1)).sum(-2).argmax(-1)
    return timing.numpy(), expected.numpy(), weights.numpy(), positions.numpy()


def assess_order(times, physical_strings, direction):
    if not direction:
        return 0, 0, 0
    ordered = np.argsort(physical_strings)[::1 if direction > 0 else -1]
    order_times = times[ordered]
    a, b = np.triu_indices(len(ordered), 1)
    right = order_times[b] > order_times[a]
    return int(right.sum()), len(right), int(right.all())


@torch.inference_mode()
def audit(model, takes, directions, count):
    model.eval()
    notes = hits = scored = ordered = pair_hits = pair_count = 0
    timing_error = grid_error = 0.
    for chunk in batches(takes, count):
        _, mean, _, string = infer(model, chunk, directions)
        for i, take in enumerate(chunk):
            k = len(take.pitch)
            estimate = mean[i, :k] * TIMING_UNIT
            truth = take.measured - take.onset
            notes += k
            hits += int(np.sum(string[i, :k] == take.strings))
            timing_error += np.abs(estimate - truth).sum()
            grid_error += np.abs(truth).sum()
            ends = np.r_[0, np.flatnonzero(np.diff(take.onset)) + 1, k]
            for lo, hi in zip(ends[:-1], ends[1:]):
                direction = directions[take.name][lo]
                if hi - lo < 2 or not direction:
                    continue
                matches, total, applies = assess_order(estimate[lo:hi], take.strings[lo:hi], direction)
                pair_hits += matches
                pair_count += total
                ordered += applies
                scored += 1
    return {"recordings_or_isolated_sweeps": len(takes), "notes": notes,
            "string_accuracy": hits / notes, "attack_mae_ms": 1000 * timing_error / notes,
            "no_adjustment_mae_ms": 1000 * grid_error / notes,
            "ordered_sweeps": ordered, "directed_sweeps": scored,
            "ordered_pairs": pair_hits, "directed_pairs": pair_count}


def plover_score(path):
    # Read the existing verification transcription. It stays outside training.
    source = path.read_text(encoding="utf-8")
    marks = {name: tuple(map(int, shape.split(","))) for name, shape in re.findall(
        r"\b(\w+)\{(-?\d+(?:, ?-?\d+){5})\}", source)}

    def array(name):
        return [value.strip() for value in re.search(r"\b" + name + r"\{([^}]*)\}", source)[1].split(",")]

    notes, muted = [], 0
    for bar, shapes, times, direction in re.findall(
            r"\bbar\((\d), (\w+), (\w+), (\w+), (?:true|false)\);", source):
        ticks = list(map(int, array(times)))
        lengths = np.diff(ticks + [96])
        for shape, tick, down, length in zip(array(shapes), ticks, array(direction), lengths, strict=True):
            mark = marks[shape]
            muted += not any(fret > 0 for fret in mark)
            notes.extend((96 * int(bar) + tick, int(TUNING[s] + f), s, 1. if down == "true" else -1., length)
                         for s, f in enumerate(mark) if f > 0)
    tick, pitch, string, direction, length = map(np.asarray, zip(*sorted(notes)))
    nominal = tick / 48.
    take = phrase("plover_heldout", pitch, nominal, length / 48., tick / 24., 2.,
                  nominal, string.astype(int), True)
    assert np.array_equal(take.pitch, pitch) and len(notes) == 80 and muted == 38
    return take, direction.astype(np.float32), muted


def score_audit(model, take, direction):
    sample, mean, weights, strings = infer(model, [take], {take.name: direction})
    flipped, _, _, _ = infer(model, [take], {take.name: -direction})
    selected = int(np.random.default_rng(642).choice(MODES, p=weights[0].astype(float) / weights[0].sum(dtype=float)))
    groups = [np.flatnonzero(take.onset == t) for t in np.unique(take.onset)]

    def counts(prediction, requested):
        successes = Counter()
        attempts = Counter()
        for group in groups:
            down = requested[group[0]]
            _, _, correct = assess_order(prediction[group], take.strings[group], down)
            key = "down" if down > 0 else "up"
            attempts[key] += 1
            successes[key] += correct
        return {key: {"correct": successes[key], "total": attempts[key]} for key in ("down", "up")}

    return {"sampled_mode_seed_642": selected,
            "sampled": counts(sample[0, :, selected], direction),
            "mean": counts(mean[0], direction),
            "flipped_for_same_score": counts(flipped[0, :, selected], -direction),
            "all_modes": [counts(sample[0, :, i], direction) for i in range(MODES)],
            "note_string_matches": int((strings[0] == take.strings).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guitarset", type=Path, required=True)
    parser.add_argument("--electric-chords", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(642)
    rng = np.random.default_rng(642)
    acoustic = list(acoustic_phrases(args.guitarset))
    electric = list(electric_phrases(args.electric_chords))
    unseen = lambda take: take.name.split("-")[0].endswith("3")
    training = [t for t in acoustic if t.name[:2] in {"00", "01", "02", "03"} and not unseen(t)]
    validation = [t for t in acoustic if t.name.startswith("04_") and not unseen(t)]
    acoustic_test = [t for t in acoustic if t.name.startswith("05_") and unseen(t)]
    electric_train = [t for t in electric if t.name.startswith("P1/")]
    files = sorted({t.name.rsplit("/", 1)[0] for t in electric_train})
    electric_val_files = set(files[::5])
    training += [t for t in electric_train if t.name.rsplit("/", 1)[0] not in electric_val_files]
    validation += [t for t in electric_train if t.name.rsplit("/", 1)[0] in electric_val_files]
    electric_test = [t for t in electric if t.name.startswith("P2/")]
    labelled = {t.name: observed_directions(t) for t in acoustic + electric}
    automatic = {t.name: np.zeros(len(t.pitch), dtype=np.float32) for t in acoustic_test}
    old = PerformanceModel().eval()
    old.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    model = SweepPerformanceModel()
    missing, extra = model.load_state_dict(old.state_dict(), strict=False)
    assert not extra and all(k.startswith("sweep.") for k in missing)
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not n.startswith("sweep.")], "lr": .00035},
        {"params": model.sweep.parameters(), "lr": .003},
    ], weight_decay=.015)
    args.output.mkdir(parents=True, exist_ok=True)
    score, score_direction, muted = plover_score(args.score)
    groups = batches(training, 8)
    history = []
    best = None
    print("training", len(training), "directed groups",
          sum(int(np.count_nonzero(np.diff(np.r_[t.onset[0] - 1, t.onset]) > 0))
              for t in training if t.electric), "labelled note instances",
          sum(np.count_nonzero(labelled[t.name]) for t in training), flush=True)
    for epoch in range(args.epochs):
        model.train()
        for i in rng.permutation(len(groups)):
            group = groups[i]
            inputs = grouped_batch(group, labelled)
            hide = torch.rand(len(group)) < .24
            inputs[1][hide, :, -1] = 0.
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, *inputs)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        outcome = audit(model, validation, labelled, 8)
        key = (outcome["ordered_sweeps"], -outcome["attack_mae_ms"])
        history.append({"epoch": epoch + 1, **outcome})
        print(json.dumps(history[-1]), flush=True)
        if best is None or key > best:
            best = key
            chosen = epoch + 1
            torch.save(model.state_dict(), args.output / "performance.pt")
    model.load_state_dict(torch.load(args.output / "performance.pt", weights_only=True))
    report = {"chosen_epoch": chosen, "training_phrases": len(training),
              "directed_training_notes": int(sum(np.count_nonzero(labelled[t.name]) for t in training)),
              "validation": history, "plover_untrained_muted_strokes": int(muted)}
    for name, candidate in (("previous", old), ("continued", model)):
        candidate.eval()
        report[name] = {
            "plover": score_audit(candidate, score, score_direction),
            "electric_other_player": audit(candidate, electric_test, labelled, 8),
            "acoustic_other_player_and_patterns": audit(candidate, acoustic_test, automatic, 8),
        }
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "validation"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
