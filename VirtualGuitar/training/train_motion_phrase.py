"""Train and audit a research MIDI-to-finger-motion model on whole recorded takes."""

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import json
from pathlib import Path

import mido
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


FPS = 60
JOINTS = tuple(f"{hand}Finger{finger}{joint}"
               for hand in ("Left", "Right") for finger in range(2, 6)
               for joint in ("Proximal", "Medial", "Distal"))
PAST = (-36, -28, -20, -12, -7, -4, -2, -1, 0)
CONTEXT = (-18, -10, -5, -2, 0, 2, 5, 10, 18)
REGULARIZATION = (20., 200., 2000., 12000., 50000.)
POSE = slice(0, 72)
ACTIVITY = slice(72, None)
HANDS = ("left", "right")
FINGERS = ("index", "middle", "ring", "little")


@dataclass
class Take:
    name: str
    frames: np.ndarray
    speed: np.ndarray
    midi: np.ndarray
    timing: np.ndarray
    alignment: dict


def read_midi(path):
    events = []
    seconds = 0.
    for message in mido.MidiFile(path):
        seconds += message.time
        if message.type in ("note_on", "note_off"):
            velocity = message.velocity / 127. if message.type == "note_on" else 0.
            events.append((round(seconds * FPS), message.channel, message.note, velocity))
    if not events or not any(e[3] > 0 for e in events):
        raise ValueError(f"No MIDI notes in {path}")
    return events


def midi_lanes(events):
    lanes = np.zeros((events[-1][0] + 1, 3, 128), dtype=np.float32)
    active = np.zeros((16, 128), dtype=np.float32)
    voices = defaultdict(deque)
    index = 0
    for frame in range(len(lanes)):
        while index < len(events) and events[index][0] == frame:
            _, channel, pitch, velocity = events[index]
            key = channel, pitch
            if velocity:
                lanes[frame, 1, pitch] = max(velocity, lanes[frame, 1, pitch])
                voices[key].append(velocity)
            elif voices[key]:
                lanes[frame, 2, pitch] = max(voices[key].popleft(), lanes[frame, 2, pitch])
            active[channel, pitch] = max(voices[key], default=0.)
            index += 1
        lanes[frame, 0] = active.max(axis=0)
    return lanes


def angular_speed(frames):
    inner = np.abs(np.sum(frames[1:] * frames[:-1], axis=-1))
    delta = np.rad2deg(2. * np.arccos(np.clip(inner, 0., 1.)))
    # Three joints per finger. Smoothing limits sensitivity to capture jitter.
    per_finger = np.pad(delta.reshape(-1, 8, 3).mean(axis=2), ((1, 0), (0, 0)), mode="edge")
    return gaussian_filter1d(per_finger, 1.25, axis=0)


def best_lag(onsets, movement, start, stop, candidates):
    x = onsets[start:stop].astype(float)
    x -= x.mean()
    nx = np.linalg.norm(x)
    best = (-np.inf, 0)
    for lag in candidates:
        first, last = start + lag, stop + lag
        if first < 0 or last > len(movement) or nx <= 1.e-12:
            continue
        y = movement[first:last]
        y = y - y.mean()
        denom = nx * np.linalg.norm(y)
        if denom > 1.e-12:
            best = max(best, (float(np.dot(x, y) / denom), lag))
    return best


def align(notes, speed):
    onsets = gaussian_filter1d(notes[:, 1].sum(axis=1), 1.3)
    motion = speed[:, 4:].mean(axis=1)
    # Annotation time zero can differ from the animation's pre-roll.
    lower, upper = -4 * FPS, 8 * FPS
    stop = min(len(notes) - 5 * FPS, len(speed) - upper)
    start = 5 * FPS
    if stop - start < 15 * FPS:
        raise ValueError("The take is too short for independent alignment windows")
    corr, lag = best_lag(onsets, motion, start, stop, range(lower, upper + 1))
    edges = np.linspace(start, stop, 5).astype(int)
    local = [best_lag(onsets, motion, a, b, range(lag - 9, lag + 10))
             for a, b in zip(edges[:-1], edges[1:])]
    if corr < .15 or any(c < .08 or abs(p - lag) > 6 for c, p in local):
        raise ValueError(f"Inconsistent motion/MIDI alignment (correlation {corr:.3f}, windows {local})")
    report = {"offset_s": lag / FPS, "correlation": corr,
              "window_offsets_s": [p / FPS for _, p in local],
              "window_correlations": [c for c, _ in local]}
    return lag, report


def note_features(lanes):
    pitches = np.arange(128)
    anchors = np.arange(36, 96, 5)
    register = np.exp(-.5 * ((pitches[:, None] - anchors) / 3.2) ** 2)
    chroma = np.eye(12)[pitches % 12]
    basis = np.concatenate((register, chroma, np.ones((128, 1))), axis=1).astype(np.float32)
    # Pitch content, register and velocity in the sounding, onset and release lanes.
    base = (lanes @ basis).reshape(len(lanes), -1)
    counts = np.count_nonzero(lanes, axis=2)
    timing = np.log1p(np.concatenate((lanes.sum(axis=2), counts), axis=1)).astype(np.float32)
    return np.concatenate((np.log1p(base), timing), axis=1), timing


def load_take(name, midi, poses):
    rig = json.loads(Path(poses).read_text(encoding="utf-8"))
    if (rig["fps"] != FPS or len(rig["names"]) != len(JOINTS)
            or not all(label.startswith(prefix) and label.endswith(".quaternion")
                       for label, prefix in zip(rig["names"], JOINTS))):
        raise ValueError(f"Unexpected frame rate or joint set in {poses}")
    frames = np.asarray(rig["frames"], dtype=float).reshape(-1, 24, 4)
    if not np.all(np.isfinite(frames)) or np.max(np.abs(np.linalg.norm(frames, axis=-1) - 1)) > .01:
        raise ValueError(f"Invalid joint rotations in {poses}")
    motion = angular_speed(frames)
    lanes = midi_lanes(read_midi(midi))
    lag, alignment = align(lanes, motion)
    first = max(0, -lag)
    last = min(len(lanes), len(frames) - lag)
    aligned = slice(first + lag, last + lag)
    features, timing = note_features(lanes[first:last])
    return Take(name, frames[aligned], motion[aligned], features, timing, alignment)


def window(features, offsets):
    frame = np.arange(len(features))
    return np.concatenate([features[np.clip(frame + offset, 0, len(frame) - 1)]
                           for offset in offsets], axis=1)


def reference_pose(takes):
    all_frames = np.concatenate([t.frames[::2] for t in takes])
    return Rotation.from_quat(np.stack([Rotation.from_quat(q).mean().as_quat()
                                        for q in all_frames.transpose(1, 0, 2)]))


def target(take, reference):
    joints = np.stack([(reference[k].inv() * Rotation.from_quat(take.frames[:, k])).as_rotvec()
                       for k in range(24)], axis=1)
    return np.concatenate((joints.reshape(-1, 72), np.log1p(take.speed)), axis=1)


def make_ridge(x, y):
    center = x.mean(axis=0)
    deviation = np.maximum(x.std(axis=0), .04)
    z = (x - center) / deviation
    mean = y.mean(axis=0)
    # Cache eigendecomposition for the inner validation sweep over regularization.
    eigen, vectors = np.linalg.eigh((z.T @ z).astype(float))
    rhs = vectors.T @ (z.T @ (y - mean))

    def predict(data, strength):
        weights = vectors @ (rhs / (np.maximum(eigen, 0.) + strength)[:, None])
        return mean + ((data - center) / deviation) @ weights

    return predict


def split_activity(log_speed):
    by_hand = log_speed.reshape(-1, 2, 4)
    common = by_hand.mean(axis=2, keepdims=True)
    return common, by_hand - common


def validation_strength(takes, cached, mode):
    scores = np.zeros((len(REGULARIZATION), 3, 2))
    for held in takes:
        training = [t for t in takes if t is not held]
        ref = reference_pose(training)
        x = np.concatenate([cached[t.name, mode][::2] for t in training])
        y = np.concatenate([target(t, ref)[::2] for t in training])
        validate = target(held, ref)[::2]
        common, relative = split_activity(y[:, ACTIVITY])
        normalizer = np.maximum(y[:, POSE].std(axis=0), .04).reshape(2, -1)
        common_scale = np.maximum(common.std(axis=0), .04)
        relative_scale = np.maximum(relative.std(axis=0), .04)
        candidate_predictor = make_ridge(x, y)
        for index, strength in enumerate(REGULARIZATION):
            candidate = candidate_predictor(cached[held.name, mode][::2], strength)
            residual = candidate - validate
            pose_error = residual[:, POSE].reshape(-1, 2, 36) / normalizer
            common_error, relative_error = split_activity(residual[:, ACTIVITY])
            scores[index, 0] += np.square(pose_error).mean(axis=(0, 2))
            scores[index, 1] += np.square(common_error / common_scale).mean(axis=(0, 2))
            scores[index, 2] += np.square(relative_error / relative_scale).mean(axis=(0, 2))
    return np.asarray(REGULARIZATION)[scores.argmin(axis=0)]


def correlation(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm > 1.e-10 else 0.


def finger_metrics(prediction, take, training_speed):
    predicted = prediction[:, ACTIVITY]
    observed = np.log1p(take.speed)
    _, true_relative = split_activity(observed)
    _, predicted_relative = split_activity(predicted)
    _, training_relative = split_activity(np.log1p(training_speed))
    finger_baseline = training_relative.mean(axis=0)
    threshold = np.quantile(training_speed.reshape(-1, 2, 4).mean(axis=2), .75, axis=0)
    active = take.speed.reshape(-1, 2, 4).mean(axis=2) > threshold
    result = []
    for i in range(2):
        chosen = active[:, i]
        actual = true_relative[chosen, i]
        estimated = predicted_relative[chosen, i]
        if not len(actual):
            result.append({"active_frames": 0})
            continue
        true_finger = actual.argmax(axis=1)
        predicted_finger = estimated.argmax(axis=1)
        counts = np.bincount(true_finger, minlength=len(FINGERS))
        matches = np.bincount(true_finger[true_finger == predicted_finger], minlength=len(FINGERS))
        relative_corr = {
            name: correlation(estimated[:, j], actual[:, j]) for j, name in enumerate(FINGERS)
        }
        result.append({
            "active_frames": int(chosen.sum()),
            "relative_log_motion_mae": float(np.abs(estimated - actual).mean()),
            "relative_log_motion_correlation": correlation(estimated - finger_baseline[i],
                                                          actual - finger_baseline[i]),
            "relative_log_motion_correlation_per_finger": relative_corr,
            "fastest_finger_balanced_accuracy": float(np.mean(matches[counts > 0] / counts[counts > 0])),
            "fastest_finger_observed": dict(zip(FINGERS, counts.tolist())),
            "activity_threshold_deg_per_frame": float(threshold[i]),
        })
    return result


def evaluate(prediction, take, ref, training_speed):
    points = prediction[:, :72].reshape(-1, 24, 3)
    angular = []
    for j in range(24):
        predicted = ref[j] * Rotation.from_rotvec(points[:, j])
        actual = Rotation.from_quat(take.frames[:, j])
        angular.append(np.rad2deg((predicted.inv() * actual).magnitude()))
    angular = np.stack(angular, axis=1)
    speed = np.maximum(0., np.expm1(prediction[:, 72:]))
    result = {}
    detail = finger_metrics(prediction, take, training_speed)
    for i, side in enumerate(HANDS):
        joint_slice = slice(12 * i, 12 * (i + 1))
        finger_slice = slice(4 * i, 4 * (i + 1))
        pred_speed = speed[:, finger_slice].mean(axis=1)
        true_speed = take.speed[:, finger_slice].mean(axis=1)
        result[side] = {
            "rotation_mae_deg": float(angular[:, joint_slice].mean()),
            "motion_mae_deg_per_frame": float(np.mean(np.abs(pred_speed - true_speed))),
            "motion_correlation": correlation(pred_speed, true_speed),
            **detail[i],
        }
    return result


def cross_validate(takes):
    windows = {"past": ("midi", PAST), "bidirectional": ("midi", CONTEXT),
               "timing_only": ("timing", CONTEXT)}
    cached = {(t.name, key): window(getattr(t, features), offsets) for t in takes
              for key, (features, offsets) in windows.items()}
    result = {}
    for held in takes:
        fit = [t for t in takes if t is not held]
        ref = reference_pose(fit)
        y = np.concatenate([target(t, ref)[::2] for t in fit])
        training_speed = np.concatenate([t.speed[::2] for t in fit])
        mean = np.broadcast_to(y.mean(axis=0), (len(held.frames), y.shape[1]))
        run = {"static": evaluate(mean, held, ref, training_speed)}
        for mode in windows:
            strengths = validation_strength(fit, cached, mode)
            x = np.concatenate([cached[t.name, mode][::2] for t in fit])
            predictor = make_ridge(x, y)
            inputs = cached[held.name, mode]
            predictions = {strength: predictor(inputs, strength) for strength in np.unique(strengths)}
            pred = mean.copy()
            for hand, (pose_strength, common_strength, relative_strength) in enumerate(strengths.T):
                joints = slice(36 * hand, 36 * (hand + 1))
                fingers = slice(72 + 4 * hand, 72 + 4 * (hand + 1))
                pred[:, joints] = predictions[pose_strength][:, joints]
                common = predictions[common_strength][:, fingers].mean(axis=1, keepdims=True)
                relative = predictions[relative_strength][:, fingers]
                pred[:, fingers] = common + relative - relative.mean(axis=1, keepdims=True)
            run[mode] = {"regularization": dict(zip(("pose", "common_activity", "relative_activity"),
                                                    strengths.tolist())),
                         **evaluate(pred, held, ref, training_speed)}
            if mode == "timing_only":
                common, _ = split_activity(pred[:, ACTIVITY])
                _, relative = split_activity(mean[:, ACTIVITY])
                shared = np.concatenate((pred[:, POSE], (common + relative).reshape(-1, 8)), axis=1)
                run["shared_motion"] = evaluate(shared, held, ref, training_speed)
        result[held.name] = run
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--take", action="append", nargs=3, required=True, metavar=("NAME", "MIDI", "JOINTS"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if len(args.take) < 3 or len({name for name, _, _ in args.take}) != len(args.take):
        cli.error("Supply at least three independently named recordings")
    takes = [load_take(*entry) for entry in args.take]
    report = {"fps": FPS, "takes": {t.name: {"frames": len(t.frames), **t.alignment} for t in takes},
              "held_out_recordings": cross_validate(takes)}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
