"""Train one phrase model for string choice and expressive attack timing."""

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import json
import math
from pathlib import Path

import mido
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_fingering import TUNING, FRET_COUNT, read_takes
from train_strum import load_strums


TIMING_UNIT = .040
MODES = 3
WIDTH = 48
FEATURES = 14
DIRECTION = {"auto": 0., "down": 1., "up": -1.}


@dataclass
class Phrase:
    name: str
    pitch: np.ndarray
    features: np.ndarray
    onset: np.ndarray
    measured: np.ndarray
    strings: np.ndarray
    electric: bool = False


def phrase(name, pitch, onset, length, beat, beats_per_second, measured, strings, electric=False,
           direction="auto"):
    # The sequence order is based only on the score input. In a chord, sorting
    # by observed onset would expose the real sweep direction to the model.
    order = np.lexsort((pitch, onset))
    pitch, onset, length, beat = [np.asarray(x)[order] for x in (pitch, onset, length, beat)]
    rate = np.broadcast_to(beats_per_second, order.shape)[order]
    measured, strings = np.asarray(measured)[order], np.asarray(strings)[order]
    slots, groups, sizes = np.unique(onset, return_inverse=True, return_counts=True)
    lower = np.full(len(slots), 128)
    upper = np.zeros(len(slots))
    np.minimum.at(lower, groups, pitch)
    np.maximum.at(upper, groups, pitch)
    phase = beat * np.pi / 2
    features = np.column_stack((
        np.sin(phase), np.cos(phase), np.sin(4 * phase), np.cos(4 * phase),
        np.log1p(4 * length * rate),
        np.minimum(np.diff(slots, prepend=slots[0]), 1.)[groups],
        np.minimum(np.diff(slots, append=slots[-1]), 1.)[groups],
        (sizes[groups] - 1) / 5., (pitch - lower[groups]) / 24.,
        (upper[groups] - pitch) / 24., np.broadcast_to(electric, pitch.shape),
        (beat - beat[0]) / max(1., beat[-1] - beat[0]), np.log1p((beat - beat[0]) / 4.),
        np.full(len(pitch), DIRECTION[direction]),
    )).astype(np.float32)
    return Phrase(name, pitch, features, onset, measured, strings, electric)


def acoustic_phrases(archive):
    # GuitarSet contains a click tempo and performance transcriptions. Recover
    # a grid proxy for the score input, then use the recorded timing as targets.
    grid = np.array([0., .25, 1 / 3, .5, 2 / 3, .75, 1.])
    for name, notes in read_takes(archive):
        if len(notes) < 2:
            continue
        tempo = int(name.split("-")[1]) / 60
        start, length = notes[:, 0], notes[:, 1] - notes[:, 0]
        beat = start * tempo
        whole = np.floor(beat)
        nominal = whole + grid[np.abs((beat - whole)[:, None] - grid).argmin(axis=1)]
        nominal = np.round(nominal, 8)
        score_length = np.maximum(1, np.round(length * tempo * 4)) / (tempo * 4)
        yield phrase(name, notes[:, 2].astype(int), nominal / tempo, score_length,
                     nominal, tempo, start, notes[:, 3].astype(int))


def electric_phrases(root):
    strokes, _ = load_strums(root)
    for index, stroke in enumerate(strokes):
        starts, strings, frets = np.asarray(stroke.onsets).T
        strings = strings.astype(int)
        pitch = TUNING[strings] + frets.astype(int)
        count = len(pitch)
        # A chord symbol supplies a common onset. Only relative times are
        # observed in these isolated chord recordings.
        yield phrase(f"{stroke.player}/{stroke.take}/{index}", pitch, np.zeros(count),
                     np.zeros(count), np.zeros(count), 1., starts - starts.mean(), strings, True, stroke.direction)


def batch(phrases):
    size = (len(phrases), max(len(t.pitch) for t in phrases))
    pitch = torch.zeros(size, dtype=torch.long)
    features = torch.zeros(*size, FEATURES)
    strings = torch.zeros(size, dtype=torch.long)
    timing = torch.zeros(size)
    valid = torch.zeros(size, dtype=torch.bool)
    for index, take in enumerate(phrases):
        n = len(take.pitch)
        pitch[index, :n] = torch.as_tensor(take.pitch)
        features[index, :n] = torch.as_tensor(take.features)
        strings[index, :n] = torch.as_tensor(take.strings)
        timing[index, :n] = torch.as_tensor((take.measured - take.onset) / TIMING_UNIT)
        valid[index, :n] = True
    return pitch, features, strings, timing, valid


class PerformanceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.pitch = nn.Embedding(128, WIDTH)
        self.numeric = nn.Linear(FEATURES, WIDTH)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            WIDTH, 4, 96, dropout=.08, batch_first=True, norm_first=True), 2,
            norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)
        self.mode = nn.Linear(WIDTH, MODES)
        self.parameters_by_mode = nn.Linear(WIDTH, MODES * (len(TUNING) + 2))
        self.register_buffer("tuning", torch.tensor(TUNING))

    def encode(self, pitch, features, valid):
        return self.encoder(self.pitch(pitch) + self.numeric(features), src_key_padding_mask=~valid)

    def decode(self, hidden, pitch, valid):
        pooled = (hidden * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        modes = self.mode(pooled)
        values = self.parameters_by_mode(hidden).reshape(*pitch.shape, MODES, len(TUNING) + 2)
        frets = pitch.unsqueeze(-1) - self.tuning
        available = ((frets >= 0) & (frets <= FRET_COUNT)) | ~valid.unsqueeze(-1)
        strings = values[..., 2:].masked_fill(~available.unsqueeze(-2), -1.e4)
        mean = values[..., 0]
        scale = .07 + F.softplus(values[..., 1])
        return modes, strings, mean, scale

    def forward(self, pitch, features, valid):
        return self.decode(self.encode(pitch, features, valid), pitch, valid)


def loss(model, pitch, features, target_strings, target_time, valid):
    modes, strings, mean, scale = model(pitch, features, valid)
    choices = target_strings[..., None, None].expand(*target_strings.shape, MODES, 1)
    string_nll = -strings.log_softmax(-1).gather(-1, choices).squeeze(-1)
    timing_nll = .5 * ((target_time.unsqueeze(-1) - mean) / scale).square() + scale.log()
    # One latent choice for the whole phrase, shared by timing and string
    # prediction. Scaling per phrase balances isolated chords and long takes.
    evidence = -((string_nll + timing_nll) * valid.unsqueeze(-1)).sum(1)
    objective = -torch.logsumexp(modes.log_softmax(-1) + evidence, dim=1) / valid.sum(1)
    # Train the mode heads early even if one component wins by chance at
    # initialization. The joint likelihood still determines specialization.
    auxiliary = ((string_nll + timing_nll).mean(-1) * valid).sum(1) / valid.sum(1)
    return (objective + .12 * auxiliary).mean()


def batches(takes, count):
    # Bucket by length to reduce attention on padding, then shuffle batches.
    ordered = sorted(takes, key=lambda take: len(take.pitch))
    return [ordered[i:i + count] for i in range(0, len(ordered), count)]


@torch.inference_mode()
def evaluate(model, takes, count, automatic=False):
    model.eval()
    errors, baseline, hits, spreads, modes_used = [], [], [], [], []
    log_loss = []
    ordered_pairs = correct_pairs = 0
    for group in batches(takes, count):
        pitch, features, strings, timing, valid = batch(group)
        if automatic:
            features[..., -1] = 0
        mode_logits, choice, mean, scale = model(pitch, features, valid)
        weights = mode_logits.softmax(-1)[:, None, :]
        expected = (weights * mean).sum(-1)
        top = (weights.unsqueeze(-1) * choice.softmax(-1)).sum(-2).argmax(-1)
        var = (weights * (mean - expected.unsqueeze(-1)).square()).sum(-1)
        errors.extend((expected - timing).abs()[valid].tolist())
        baseline.extend(timing.abs()[valid].tolist())
        hits.extend((top == strings)[valid].tolist())
        spreads.extend(var.sqrt()[valid].tolist())
        modes_used.extend(mode_logits.argmax(-1).tolist())
        predicted = expected.numpy()
        for i, take in enumerate(group):
            boundaries = np.r_[0, np.flatnonzero(np.diff(take.onset)) + 1, len(take.onset)]
            for a, b in zip(boundaries[:-1], boundaries[1:]):
                if b - a > 1:
                    earlier, later = np.triu_indices(b - a, 1)
                    actual = np.sign(take.measured[a + later] - take.measured[a + earlier])
                    proposed = np.sign(predicted[i, a + later] - predicted[i, a + earlier])
                    ordered_pairs += int(np.count_nonzero(actual))
                    correct_pairs += int(np.count_nonzero((actual != 0) & (actual == proposed)))
        log_loss.append(float(loss(model, pitch, features, strings, timing, valid)))
    return {
        "phrases": len(takes), "notes": len(errors),
        "joint_loss": float(np.mean(log_loss)),
        "onset_mae_ms": float(1000 * TIMING_UNIT * np.mean(errors)),
        "score_grid_mae_ms": float(1000 * TIMING_UNIT * np.mean(baseline)),
        "string_accuracy": float(np.mean(hits)),
        "mode_mean_spread_ms": float(1000 * TIMING_UNIT * np.mean(spreads)),
        "most_likely_mode_counts": np.bincount(modes_used, minlength=MODES).tolist(),
        "within_score_onset_pairs": ordered_pairs,
        "within_score_onset_order_accuracy": correct_pairs / ordered_pairs if ordered_pairs else None,
    }


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    acoustic = list(acoustic_phrases(args.guitarset))
    electric = list(electric_phrases(args.electric_chords))
    unseen = lambda name: name.split("-")[0].endswith("3")
    training = [t for t in acoustic if t.name[:2] in {"00", "01", "02", "03"} and not unseen(t.name)]
    training += [t for t in electric if t.name.startswith("P1/")]
    validation = [t for t in acoustic if t.name.startswith("04_") and not unseen(t.name)]
    test = [t for t in acoustic if t.name.startswith("05_")]
    electric_test = [t for t in electric if t.name.startswith("P2/")]
    if not all((training, validation, test, electric_test)):
        raise ValueError("Missing an expected recording split")
    model = PerformanceModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    args.output.mkdir(parents=True, exist_ok=True)
    steps = batches(training, args.batch_size)
    print(f"training phrases={len(training)} batches={len(steps)}", flush=True)
    best = math.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for index in rng.permutation(len(steps)):
            optimizer.zero_grad(set_to_none=True)
            inputs = batch(steps[index])
            # Learn both workflows with shared weights and identical recording
            # targets. A missing direction is a valid input during inference.
            hide_direction = torch.rand(len(steps[index])) < .30
            inputs[1][hide_direction, :, -1] = 0
            objective = loss(model, *inputs)
            if not torch.isfinite(objective):
                raise ValueError("Non-finite training objective")
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        result = evaluate(model, validation, args.batch_size)
        history.append({"epoch": epoch, **result})
        print(json.dumps(history[-1]), flush=True)
        if result["joint_loss"] < best:
            best = result["joint_loss"]
            chosen = epoch
            torch.save(model.state_dict(), args.output / "performance.pt")
    model.load_state_dict(torch.load(args.output / "performance.pt", weights_only=True))
    report = {
        "parameters": sum(p.numel() for p in model.parameters()), "seed": args.seed,
        "training": {"acoustic_phrases": sum(not t.electric for t in training),
                     "electric_sweeps": sum(t.electric for t in training),
                     "notes": sum(len(t.pitch) for t in training)},
        "chosen_epoch": chosen, "validation": history,
        "unseen_guitarset_player": evaluate(model, test, args.batch_size),
        "unseen_guitarset_player_and_patterns": evaluate(
            model, [t for t in test if unseen(t.name)], args.batch_size),
        "unseen_electric_player_sweeps_automatic": evaluate(model, electric_test, args.batch_size, automatic=True),
        "unseen_electric_player_sweeps_direction_supplied": evaluate(model, electric_test, args.batch_size),
        "timing_targets": {"GuitarSet": "Observed attack relative to reconstructed score grid",
                           "Guitar-TECHS": "Observed attack relative to recorded chord centre"},
        "supervised_outputs": ["string_choice", "relative_attack_time"],
        "direction_condition": "Observed monotone string order as a proxy for the requested direction",
    }
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "validation"}, indent=2), flush=True)


def midi_score(path):
    file = mido.MidiFile(path)
    pending = defaultdict(deque)
    notes, controls, outside = [], [], []
    ticks, time, tempo = 0, 0., 500000
    for msg in file.merged_track:
        ticks += msg.time
        time += mido.tick2second(msg.time, file.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type in ("control_change", "pitchwheel"):
            controls.append({"seconds": time, **{k: v for k, v in msg.dict().items() if k != "time"}})
        elif msg.type == "note_on" and msg.velocity:
            note = dict(channel=msg.channel, pitch=msg.note, velocity=msg.velocity,
                        onset=time, beat=ticks / file.ticks_per_beat, tempo=1.e6 / tempo)
            pending[msg.channel, msg.note].append(note)
        elif msg.type in ("note_off", "note_on") and pending[msg.channel, msg.note]:
            note = pending[msg.channel, msg.note].popleft()
            note["release"] = time
            target = notes if np.any((note["pitch"] >= TUNING) & (note["pitch"] <= TUNING + FRET_COUNT)) else outside
            target.append(note)
    if any(pending.values()):
        raise ValueError("MIDI contains unterminated notes")
    if not notes:
        raise ValueError("MIDI has no notes within the reference guitar's range")
    return sorted(notes, key=lambda n: (n["onset"], n["pitch"])), controls, outside


@torch.inference_mode()
def plan(args):
    notes, controls, outside = midi_score(args.midi)
    get = lambda key: np.asarray([n[key] for n in notes])
    pitch, onset = get("pitch"), get("onset")
    take = phrase(args.midi.stem, pitch, onset, get("release") - onset, get("beat"),
                  get("tempo"), onset, np.zeros(len(notes), dtype=int), args.electric, args.sweep)
    x, features, _, _, valid = batch([take])
    model = PerformanceModel().eval()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    modes, strings, means, _ = model(x, features, valid)
    probabilities = modes[0].softmax(-1).numpy().astype(float)
    probabilities /= probabilities.sum()
    mode = int(np.random.default_rng(args.seed).choice(MODES, p=probabilities))
    center = means[0].numpy() @ probabilities
    proposed = center + args.variation * (means[0, :, mode].numpy() - center)
    bound = args.max_shift_ms / 1000.
    shifts = np.clip(proposed * TIMING_UNIT * args.timing_amount, -bound, bound)
    by_mode = strings[0].softmax(-1).numpy()
    expected = np.einsum("nms,m->ns", by_mode, probabilities)
    candidates = expected + args.variation * (by_mode[:, mode] - expected)
    for index, note in enumerate(notes):
        note["proposed_attack_seconds"] = max(0., min(note["release"], note["onset"] + float(shifts[index])))
        note["string_candidates"] = [
            {"string": 6 - int(s), "fret": note["pitch"] - int(TUNING[s]), "probability": float(candidates[index, s])}
            for s in np.argsort(-candidates[index]) if 0 <= note["pitch"] - TUNING[s] <= FRET_COUNT]
    report = {"seed": args.seed, "sweep_intent": args.sweep, "mode": mode,
              "mode_probabilities": probabilities.tolist(),
              "notes": notes, "unmodeled_controls": controls, "out_of_instrument_range": outside}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def unit_interval(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("Expected a value from 0 to 1")
    return number


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--threads", type=int, default=4)
    commands = cli.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--guitarset", type=Path, required=True)
    fit.add_argument("--electric-chords", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=10)
    fit.add_argument("--batch-size", type=int, default=8)
    fit.add_argument("--seed", type=int, default=642)
    preview = commands.add_parser("plan")
    preview.add_argument("checkpoint", type=Path)
    preview.add_argument("midi", type=Path)
    preview.add_argument("output", type=Path)
    preview.add_argument("--seed", type=int, default=642)
    preview.add_argument("--variation", type=unit_interval, default=1.)
    preview.add_argument("--timing-amount", type=unit_interval, default=1.)
    preview.add_argument("--max-shift-ms", type=abs_float, default=30.)
    preview.add_argument("--electric", action="store_true")
    preview.add_argument("--sweep", default="auto", choices=DIRECTION)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "train":
        train(args)
    else:
        plan(args)


def abs_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Expected a finite, nonnegative value")
    return number


if __name__ == "__main__":
    main()
