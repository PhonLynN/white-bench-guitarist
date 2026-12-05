"""Audit static finger predictions on annotated frames from real players."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from train_left_performance import LeftPerformanceModel, Voicing, best_pose, chord_context, metrics


def read_labels(root):
    by_video = defaultdict(list)
    with (root / "timestamps.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            video, frame = Path(row["frame"]).stem.split("_")
            by_video[video].append((float(row["timestamp"]), int(frame)))
    intervals, labels, changes, retained = [], {}, 0, 0
    frames = barre_frames = unmatched = multiple_digits_on_wire = 0
    for video, timestamps in sorted(by_video.items()):
        track = np.load(root / f"{video}.npy", allow_pickle=False)
        recent = None
        prior_time = None
        for time, index in sorted(timestamps):
            if not 0 <= index < len(track):
                unmatched += 1
                recent = prior_time = None
                continue
            state = track[index]
            if recent is not None:
                intervals.append(time - prior_time)
                if not np.array_equal(state, recent):
                    changes += 1
                    retained += int(np.any((state[:, 0] > 0) & np.all(state == recent, axis=1)))
            recent, prior_time = state, time
            frames += 1
            if any(state[:, 0] == 2):
                # The source marks a barre with string number zero. Contact
                # span cannot be read from that label alone.
                barre_frames += 1
                continue
            frets, digits = [-1] * 6, [0] * 6
            overlapping = False
            for finger, (use, fret, wire) in enumerate(state, 1):
                if use != 1 or not 1 <= fret <= 22 or not 1 <= wire <= 6:
                    continue
                if frets[6 - wire] > 0:
                    overlapping = True
                frets[6 - wire] = int(fret)
                digits[6 - wire] = finger
            if overlapping:
                multiple_digits_on_wire += 1
            elif max(frets) > 0:
                labels.setdefault(tuple(frets), set()).add(tuple(digits))
    return [Voicing(frets, digits) for frets, digits in sorted(labels.items())], {
        "videos": len(by_video), "frames": frames, "barre_flagged_frames": barre_frames,
        "timestamps_without_frame_labels": unmatched,
        "frames_with_multiple_digits_on_one_string": multiple_digits_on_wire,
        "median_frame_interval_ms": 1000 * float(np.median(intervals)),
        "observed_state_changes": changes, "changes_with_an_unchanged_contact": retained,
    }


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--labels", required=True, type=Path)
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(4)
    rows, source = read_labels(args.labels)
    model = LeftPerformanceModel().eval()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    predictions = []
    for start in range(0, len(rows), 96):
        context, frets = chord_context(model, [row.frets for row in rows[start:start + 96]])
        predictions.extend(best_pose(model.pose_logits(context, frets), frets))
    report = {"source": "https://www.kaggle.com/datasets/jacksonlightfoot/guitar-transcription-dataset",
              "source_license": "CC BY-NC-SA 4.0, research evaluation only", "annotation_coverage": source,
              "independent_static_test": metrics(rows, predictions),
              "input": "Observed pressed strings and frets. Unobserved open strings are omitted."}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
