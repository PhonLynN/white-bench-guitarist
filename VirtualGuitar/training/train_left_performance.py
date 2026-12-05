"""Extend the phrase model with chord-wide left-hand contact assignments."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from train_performance import FRET_COUNT, TUNING, WIDTH, batch, phrase
from train_fingering import fret_x
from train_sweep_performance import SweepPerformanceModel, plover_score


DIGIT_OPTIONS = np.stack(np.indices((4,) * 6), axis=-1).reshape(-1, 6)
PAIR_LEFT, PAIR_RIGHT = np.triu_indices(6, k=1)
SHARED_DIGIT = DIGIT_OPTIONS[:, PAIR_LEFT] == DIGIT_OPTIONS[:, PAIR_RIGHT]
MAXIMUM_FRET_SPAN = .115  # metres, matching the C++ score planner's default limit


@dataclass
class Voicing:
    frets: tuple
    digits: set


def chord_labels(path):
    archive = json.loads(path.read_text(encoding="utf-8"))
    voicings = {}
    rejected = Counter()
    for key in archive["chords"].values():
        for chord in key:
            for diagram in chord["positions"]:
                base = diagram.get("baseFret", 1) - 1
                frets = tuple(f + base if f > 0 else f for f in diagram["frets"])
                digits = tuple(d if f > 0 else 0 for d, f in zip(diagram["fingers"], frets))
                midi = [int(open_pitch + f) for open_pitch, f in zip(TUNING, frets) if f >= 0]
                if midi != diagram["midi"] or max(frets) > FRET_COUNT:
                    rejected["pitch_or_fret_mismatch"] += 1
                elif any(not 1 <= d <= 4 for d, f in zip(digits, frets) if f > 0):
                    rejected["missing_digit"] += 1
                elif invalid_assignment(frets, digits):
                    rejected["inconsistent_contact_assignment"] += 1
                elif max(frets) > 0:
                    voicings.setdefault(frets, set()).add(digits)
    return [Voicing(f, d) for f, d in sorted(voicings.items())], dict(rejected)


def invalid_assignment(frets, digits):
    return any(len({f for f, d in zip(frets, digits) if f > 0 and d == finger}) > 1
               for finger in range(1, 5))


def shape(frets):
    anchor = min(f for f in frets if f > 0)
    return tuple(f - anchor + 1 if f > 0 else f for f in frets)


def equivalent_overlap(candidate, reference):
    # Reject transpositions even if the database also lists a version
    # with an extra bass or treble string.
    shared = [(a, b) for a, b in zip(candidate, reference) if a > 0 and b > 0]
    return len(shared) >= 4 and len({a - b for a, b in shared}) == 1


def score_shapes(take, direction):
    chords = []
    for onset in np.unique(take.onset):
        frets = [-1] * 6
        chosen = np.flatnonzero(take.onset == onset)
        for i in chosen:
            string = take.strings[i]
            frets[string] = int(take.pitch[i] - TUNING[string])
        chords.append((onset, tuple(frets), float(direction[chosen[0]])))
    return chords


def held_split(voicings, score_frets):
    score_keys = {shape(f) for f in score_frets}
    reserved = {shape(item.frets) for item in voicings
                if any(equivalent_overlap(item.frets, reference) for reference in score_frets)}
    reserved |= score_keys
    keys = sorted({shape(item.frets) for item in voicings} - reserved)
    rng = np.random.default_rng(642)
    rng.shuffle(keys)
    n = max(1, len(keys) // 7)
    validation, test = set(keys[:n]), set(keys[n:2*n])
    fit = [item for item in voicings if shape(item.frets) not in reserved | validation | test]
    val = [item for item in voicings if shape(item.frets) in validation]
    check = [item for item in voicings if shape(item.frets) in test]
    return fit, val, check, reserved


class LeftPerformanceModel(SweepPerformanceModel):
    def __init__(self):
        super().__init__()
        self.left = nn.Sequential(nn.Linear(WIDTH + 24, 96), nn.GELU(), nn.Dropout(.08),
                                  nn.Linear(96, 96), nn.GELU(), nn.Dropout(.08), nn.Linear(96, 24))

    def pose_logits(self, context, frets):
        nonopen = frets > 0
        first = frets.masked_fill(~nonopen, FRET_COUNT + 1).amin(1, keepdim=True)
        distance = (frets - first).clamp(0, 12) / 8.
        shape_features = torch.stack((frets < 0, frets == 0, nonopen, distance * nonopen), dim=-1)
        state = torch.cat((context, shape_features.flatten(1)), dim=-1)
        return self.left(state).reshape(len(frets), 6, 4)


@torch.inference_mode()
def chord_context(model, voicings):
    frets = torch.tensor(voicings, dtype=torch.long)
    takes = []
    for i, row in enumerate(voicings):
        wire = np.flatnonzero(np.asarray(row) >= 0)
        midi = TUNING[wire] + np.asarray(row)[wire]
        z = np.zeros_like(midi, dtype=float)
        takes.append(phrase(str(i), midi, z, np.full(len(midi), .5), z, 2., z, wire))
    pitch, features, _, _, valid = batch(takes)
    hidden = model.encode(pitch, features, valid)
    context = (hidden * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
    return context.clone(), frets


def supervised(model, items):
    with torch.no_grad():
        context, frets = chord_context(model, [v.frets for v in items])
    count = max(len(v.digits) for v in items)
    labels = torch.zeros((len(items), count, 6), dtype=torch.long)
    available = torch.zeros((len(items), count), dtype=torch.bool)
    for i, row in enumerate(items):
        alternatives = sorted(row.digits)
        labels[i, :len(alternatives)] = torch.as_tensor(alternatives)
        available[i, :len(alternatives)] = True
    return context.clone(), frets, labels, available


def pose_loss(logits, frets, labels, variants):
    active = frets > 0
    probabilities = logits.log_softmax(-1)
    label_index = (labels - 1).clamp_min(0)[..., None]
    by_digit = probabilities[:, None].expand(-1, labels.shape[1], -1, -1)
    chosen = by_digit.gather(-1, label_index).squeeze(-1)
    joint = (chosen * active[:, None]).sum(-1).masked_fill(~variants, -1.e4)
    probability = probabilities.exp()
    incompatible = active[:, PAIR_LEFT] & active[:, PAIR_RIGHT] & (
        frets[:, PAIR_LEFT] != frets[:, PAIR_RIGHT])
    same = (probability[:, PAIR_LEFT] * probability[:, PAIR_RIGHT]).sum(-1)
    conflict = (same * incompatible).sum(1) / incompatible.sum(1).clamp_min(1)
    return ((-torch.logsumexp(joint, dim=1) / active.sum(1)) + 1.8 * conflict).mean()


def best_pose(logits, frets):
    results = []
    for scores, shape in zip(logits.numpy(), frets.numpy()):
        active = shape > 0
        incompatible = active[PAIR_LEFT] & active[PAIR_RIGHT] & (shape[PAIR_LEFT] != shape[PAIR_RIGHT])
        possible = ~SHARED_DIGIT[:, incompatible].any(-1)
        pose_scores = np.sum(scores[np.arange(6), DIGIT_OPTIONS] * active, axis=1)
        results.append(DIGIT_OPTIONS[np.where(possible, pose_scores, -np.inf).argmax()] + 1)
    return np.stack(results)


def target_barres(frets, digits):
    pairs = Counter((d, f) for d, f in zip(digits, frets) if f > 0)
    return {(d, f): tuple(s for s, (p, q) in enumerate(zip(digits, frets)) if p == d and q == f)
            for (d, f), n in pairs.items() if n > 1}


def metrics(rows, predicted):
    exact = digit_hits = digit_total = barre_hits = barre_total = invalid = 0
    for row, guess in zip(rows, predicted):
        masked = tuple(d if f > 0 else 0 for d, f in zip(guess, row.frets))
        exact += masked in row.digits
        invalid += invalid_assignment(row.frets, masked)
        count = sum(f > 0 for f in row.frets)
        digit_total += count
        digit_hits += max(sum(a == b and f > 0 for a, b, f in zip(masked, ref, row.frets)) for ref in row.digits)
        alternatives = [target_barres(row.frets, digits) for digits in row.digits]
        if all(alternatives):
            barre_total += 1
            barre_hits += target_barres(row.frets, masked) in alternatives
    return {"voicings": len(rows), "complete_fingering_correct": exact,
            "pressed_string_digit_accuracy": digit_hits / digit_total, "barre_voicings": barre_total,
            "correct_barre_assignments": barre_hits, "same_digit_different_frets": invalid}


def offset_baseline(training, test):
    by_offset = defaultdict(Counter)
    for row in training:
        position = shape(row.frets)
        for labels in row.digits:
            for offset, label in zip(position, labels):
                if offset > 0:
                    by_offset[offset][label] += 1
    return [tuple(by_offset[f].most_common(1)[0][0] if by_offset[f] else 1
                  for f in shape(row.frets)) for row in test]


@torch.inference_mode()
def midi_voicing(model, voicings):
    # Where MIDI supplies only pitch, choose a legal string assignment from
    # the existing learned probabilities. One live note fits per string.
    report = []
    for row in voicings:
        pitches = np.sort(TUNING[np.asarray(row) >= 0] + np.asarray(row)[np.asarray(row) >= 0])
        z = np.zeros(len(pitches))
        take = phrase("from_midi", pitches, z, z + .5, z, 2., z, z.astype(int))
        p, feat, _, _, valid = batch([take])
        group = torch.zeros_like(p)
        modes, string, _, _ = model(p, feat, valid, group)
        probability = (modes.softmax(-1)[:, None, :, None] * string.softmax(-1)).sum(dim=-2)[0].numpy()
        candidate_frets = pitches[:, None] - TUNING[None, :]
        available = (candidate_frets >= 0) & (candidate_frets <= FRET_COUNT)
        costs = -np.log(probability.clip(1.e-20))
        best = None
        for anchor in np.unique(candidate_frets[available]):
            if anchor == 0:
                eligible = available & (candidate_frets == 0)
            else:
                eligible = available & ((candidate_frets == 0) | (
                    (candidate_frets >= anchor) & (fret_x(candidate_frets) - fret_x(anchor) <= MAXIMUM_FRET_SPAN)))
            note, wires = linear_sum_assignment(np.where(eligible, costs, 1.e6))
            if np.all(eligible[note, wires]):
                cost = float(costs[note, wires].sum())
                if best is None or cost < best[0]:
                    best = cost, note, wires
        if best is None:
            report.append(None)
            continue
        _, note, wires = best
        predicted = np.full(6, -1)
        predicted[wires] = candidate_frets[note, wires]
        report.append(tuple(int(f) for f in predicted))
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chords", required=True, type=Path)
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument("--plover-score", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    torch.manual_seed(642)
    torch.set_num_threads(4)
    rng = np.random.default_rng(642)
    voicings, rejected = chord_labels(args.chords)
    score, direction, muted = plover_score(args.plover_score)
    strokes = score_shapes(score, direction)
    requested = list(dict.fromkeys(f for _, f, _ in strokes))
    training, validation, test, excluded = held_split(voicings, requested)
    assert not {shape(t.frets) for t in training} & ({shape(t.frets) for t in test} | excluded)
    model = LeftPerformanceModel().eval()
    previous = torch.load(args.checkpoint, weights_only=True)
    missing, unexpected = model.load_state_dict(previous, strict=False)
    assert not unexpected and all(name.startswith("left.") for name in missing)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("left."))

    def precompute(items):
        sections = [supervised(model, items[i:i + 96]) for i in range(0, len(items), 96)]
        width = max(p[2].shape[1] for p in sections)
        return (torch.cat([p[0] for p in sections]), torch.cat([p[1] for p in sections]),
                torch.cat([F.pad(p[2], (0, 0, 0, width - p[2].shape[1])) for p in sections]),
                torch.cat([F.pad(p[3], (0, width - p[3].shape[1])) for p in sections]))

    tr = precompute(training)
    va = precompute(validation)
    te = precompute(test)
    optimizer = torch.optim.AdamW(model.left.parameters(), lr=.002, weight_decay=.023)
    args.output.mkdir(parents=True, exist_ok=True)
    best = None
    history = []
    print("train", len(training), "validation", len(validation), "test", len(test),
          "held-out Plover shapes", len(requested), flush=True)
    for epoch in range(1, 81):
        model.left.train()
        for selected in np.array_split(rng.permutation(len(training)), max(1, len(training) // 64)):
            batch = [x[selected] for x in tr]
            loss = pose_loss(model.pose_logits(*batch[:2]), *batch[1:])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.left.eval()
        with torch.inference_mode():
            logits = model.pose_logits(*va[:2])
            result = metrics(validation, best_pose(logits, va[1]))
            validation_loss = float(pose_loss(logits, *va[1:]))
        history.append({"epoch": epoch, **result, "validation_loss": validation_loss})
        key = (result["complete_fingering_correct"], -validation_loss)
        if best is None or key > best:
            best = key
            best_epoch = epoch
            torch.save(model.state_dict(), args.output / "performance.pt")

    state = torch.load(args.output / "performance.pt", weights_only=True)
    assert all(torch.equal(v, state[k]) for k, v in previous.items())
    model.load_state_dict(state)
    indexed = {v.frets: v for v in voicings}
    midi_only = midi_voicing(model, requested)
    with torch.inference_mode():
        context, frets = chord_context(model, requested)
        predicted = best_pose(model.pose_logits(context, frets), frets)
        midi_candidates = [f for f in midi_only if f is not None]
        if midi_candidates:
            midi_context, midi_frets = chord_context(model, midi_candidates)
            midi_digits = iter(best_pose(model.pose_logits(midi_context, midi_frets), midi_frets))
        score_report = []
        for fret, guess, midi_fret in zip(requested, predicted, midi_only):
            chosen = [int(n) if f > 0 else 0 for n, f in zip(guess, fret)]
            midi_guess = [int(n) if f > 0 else 0 for n, f in zip(next(midi_digits), midi_fret)] if midi_fret else None
            score_report.append({"tab_frets_low_to_high": fret, "digits_given_tab_frets": chosen,
                                 "source_digit_alternatives": sorted(indexed[fret].digits) if fret in indexed else [],
                                 "midi_only_frets": midi_fret,
                                 "midi_only_digits": midi_guess,
                                 "matches_tab_voicing_from_pitch_only": fret == midi_fret})
        logits = model.pose_logits(*te[:2])
        heldout = metrics(test, best_pose(logits, te[1]))
        raw = metrics(test, logits.argmax(-1).numpy() + 1)
    summary = {"chosen_epoch": best_epoch, "source": "https://github.com/tombatossals/chords-db",
               "source_pin": "df06fa7b425cf5fd29485ff6591236b3557e3fac",
               "target": "Finger identity for sounding fretted strings in discrete chord diagrams",
               "training_voicings": len(training), "training_shape_families": len({shape(t.frets) for t in training}),
               "heldout_shape_families": len({shape(t.frets) for t in test}),
               "rejected_labels": rejected, "heldout": heldout, "heldout_raw_model": raw,
               "physical_constraints": {"one_fret_per_digit_in_static_pose": True,
                                        "maximum_fret_span_metres": MAXIMUM_FRET_SPAN},
               "offset_baseline": metrics(test, offset_baseline(training, test)),
               "plover_unlabeled_muted_strokes": muted, "plover_pitch_strokes": len(strokes),
               "plover": score_report}
    (args.output / "audit.json").write_text(json.dumps({**summary, "validation": history}, indent=2) + "\n",
                                           encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
