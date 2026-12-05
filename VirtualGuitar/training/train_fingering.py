"""Fit a compact conditional fretboard ranker from GuitarSet's string annotations."""

import argparse
from collections import Counter
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


TUNING = np.array([40, 45, 50, 55, 59, 64])
FEATURES = 23
CHORD_WINDOW = .018
FRET_COUNT = 22


def read_takes(archive):
    with zipfile.ZipFile(archive) as source:
        for path in sorted(source.namelist()):
            if not path.endswith(".jams"):
                continue
            tracks = [a["data"] for a in json.loads(source.read(path))["annotations"]
                      if a["namespace"] == "note_midi"]
            if len(tracks) != len(TUNING):
                raise ValueError(f"Expected six annotation tracks in {path}")
            notes = []
            for s, track in enumerate(tracks):
                values = []
                for note in track:
                    start = float(note["time"])
                    end = start + float(note["duration"])
                    pitch = round(note["value"])
                    if 0 <= pitch - TUNING[s] <= FRET_COUNT and end > start:
                        values.append((start, end, pitch, s))
                values.sort()
                for i, (start, end, pitch, string) in enumerate(values):
                    # Successive annotations on one wire sometimes share a decay tail.
                    # Repair that annotation ambiguity only in this corpus copy.
                    if i + 1 < len(values):
                        end = min(end, values[i + 1][0])
                    if end > start:
                        notes.append((start, end, pitch, string))
            yield Path(path).stem, np.array(sorted(notes, key=lambda row: (row[0], row[2], row[3])))


def contexts(notes):
    groups = []
    idx = 0
    while idx < len(notes):
        stop = int(np.searchsorted(notes[:, 0], notes[idx, 0] + CHORD_WINDOW, side="right"))
        groups.append((idx, stop))
        idx = stop
    for g, (start, stop) in enumerate(groups):
        pitches = notes[start:stop, 2]
        lo, hi = pitches.min(), pitches.max()
        prev = groups[g-1] if g else None
        following = groups[g+1] if g+1 < len(groups) else None
        before = (np.mean(notes[slice(*prev), 2])
                  if prev and notes[start, 0] - notes[prev[0], 0] <= .75 else None)
        after = (np.mean(notes[slice(*following), 2])
                 if following and notes[following[0], 0] - notes[start, 0] <= .75 else None)
        for i in range(start, stop):
            pitch = notes[i, 2]
            yield (stop - start - 1) / 5., (pitch - lo) / max(1., hi - lo), before, after


def fret_x(fret):
    return .648 * (1. - np.exp2(-fret / 12.))


def candidates(notes):
    f = notes[:, 2, None] - TUNING
    legal = (f >= 0) & (f <= FRET_COUNT)
    fret = np.maximum(f, 0.)
    x = fret / 12.
    position = np.arange(len(TUNING)) / (len(TUNING) - 1)
    open_wire = (f == 0).astype(float)
    context = np.array(list(contexts(notes)), dtype=float)
    chord, rank, prev, nxt = context.T
    prev = np.where(np.isfinite(prev), prev - notes[:, 2], 0.)
    nxt = np.where(np.isfinite(nxt), nxt - notes[:, 2], 0.)
    elapsed = np.r_[1., np.diff(notes[:, 0])]
    faster = np.clip((.26 - elapsed) / .25, 0., 1.)
    carry = elapsed <= .75
    earlier = notes[np.maximum(np.arange(len(notes)) - 1, 0)]
    earlier_wire = earlier[:, 3].astype(int)
    earlier_fret = earlier[:, 2] - TUNING[earlier_wire]
    wire_delta = np.abs(position - position[earlier_wire, None])
    travel = np.abs(fret_x(fret) - fret_x(earlier_fret[:, None])) / .08
    travel *= (earlier_fret[:, None] > 0) & (fret > 0)
    session = notes[:, 1] - notes[:, 0]
    features = np.empty((*f.shape, FEATURES))
    for i, v in enumerate((
        x, x*x, open_wire, (fret <= 4),
        position, position*position, position * ((notes[:, 2, None] - 60) / 12.),
        position * np.clip(prev[:, None] / 12., -2., 2.),
        position * np.clip(nxt[:, None] / 12., -2., 2.),
        chord[:,None] * position, chord[:,None] * abs(position-rank[:,None]),
        chord[:,None] * x, chord[:,None] * open_wire,
        open_wire * np.minimum(session[:, None] / .40, 2.),
        position * np.minimum(session[:, None] / .40, 2.),
        carry[:,None] * (wire_delta == 0),
        carry[:,None] * wire_delta,
        carry[:,None] * travel,
        carry[:,None] * travel * faster[:,None],
        carry[:,None] * wire_delta * faster[:,None],
        carry[:,None] * (wire_delta == 0) * (earlier[:, 2, None] == notes[:, 2, None]),
        carry[:,None] * (fret == earlier_fret[:,None]) * (fret > 0),
        carry[:,None] * open_wire * (earlier_fret[:, None] == 0),
    )):
        features[:, :, i] = v
    active_until = np.full(len(TUNING), -np.inf)
    for i, (start, end, _, string) in enumerate(notes):
        legal[i] &= active_until <= start
        active_until[int(string)] = end
    return features, legal, notes[:, 3].astype(int)


def fit(features, valid, labels):
    rows = np.arange(len(labels))
    fixed = features.reshape(-1, FEATURES)
    targets = features[rows, labels]
    assert np.all(valid[rows, labels])
    def loss(weights):
        logits = (fixed @ weights).reshape(valid.shape)
        logits[~valid] = -np.inf
        log_normalizer = logsumexp(logits, axis=1)
        probabilities = np.exp(logits - log_normalizer[:, None])
        penalty = .002
        residual = (log_normalizer - logits[rows, labels]).mean()
        gradient = (fixed.T @ probabilities.ravel()) / len(rows) - targets.mean(axis=0)
        return residual + penalty * np.dot(weights, weights) / 2, gradient + penalty * weights
    result = minimize(loss, np.zeros(FEATURES), method="L-BFGS-B", jac=True,
                      options={"maxiter": 95, "gtol": 1.e-6})
    if not np.all(np.isfinite(result.x)):
        raise ValueError("Training produced non-finite parameters")
    return result.x


def save_fold(path, weights, takes):
    with path.open("w", encoding="ascii") as stream:
        stream.write(" ".join(format(w, ".17g") for w in weights) + "\n")
        for name, notes in takes:
            stream.write(f"{name} {len(notes)}\n")
            for onset, end, pitch, string in notes:
                stream.write(f"{onset:.17g} {end:.17g} {int(pitch)} {int(string)}\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    takes=list(read_takes(args.archive))
    blocks=[candidates(rows) for _,rows in takes]
    counts=Counter(name.split("_")[0] for name,_ in takes)
    report={"takes": len(takes), "notes": sum(len(n) for _,n in takes), "players": counts}
    for player in (*sorted(counts), None):
        selected=[i for i,(name,_) in enumerate(takes) if name.split("_")[0]!=player]
        feat, valid, labels=(np.concatenate([blocks[i][k] for i in selected]) for k in range(3))
        ambiguous=valid.sum(axis=1)>1
        weights=fit(feat[ambiguous],valid[ambiguous],labels[ambiguous])
        if player is not None:
            save_fold(args.output/f"player-{player}.txt",weights,[(name,n) for name,n in takes
                                                                 if name.split("_")[0]==player])
            print(f"Held out player {player}: {int(ambiguous.sum())} ambiguous training decisions",flush=True)
        else:
            body=", ".join(format(w, ".12g") for w in weights)
            header=("// Generated by training/train_fingering.py.\n"
                    "// GuitarSet, Xi et al., CC BY 4.0. https://doi.org/10.5281/zenodo.3371780\n"
                    f"constexpr FingeringWeights trainedFingeringWeights{{{body}}};\n")
            (args.output/"FingeringModel.inc").write_text(header,encoding="ascii")
            save_fold(args.output/"all.txt",weights,[])
            report["ambiguous_training_notes"]=int(ambiguous.sum())
            print(json.dumps(report,indent=2))
    (args.output/"corpus.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
