"""Sample continuous hand controls and measure their effects on the physical guitar."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

import numpy as np


PARAMETERS = ("pads", "pick_depth_m", "sweep_s", "pick_angle_rad", "pad_down_m", "pad_offset_m",
              "pad_spacing_m", "release_lead_s", "release_s")
LOWER = np.array([0, -.00023, .021, -.48, -.00256, -.012, .012, .013, .014])
UPPER = np.array([4, .00018, .070, .48, -.00198, .017, .030, .057, .044])
RATE = 24000
MODES = 28


def actions(rng, count):
    draws = rng.random((count, len(PARAMETERS)))
    physical = LOWER + draws * (UPPER - LOWER)
    physical[:, 0] = np.minimum(4, (draws[:, 0] * 5).astype(int))
    return physical


def observe(executable, context, controls, workers, rate=RATE, modes=MODES):
    rows = np.column_stack((context, controls))

    def run(chunk):
        data = "".join(" ".join(f"{value:.10g}" for value in row) + "\n" for row in chunk)
        response = subprocess.run([str(executable.resolve()), str(rate), str(modes)], input=data, text=True,
                                  capture_output=True, check=True)
        values = np.array([np.fromstring(row, sep=",") for row in response.stdout.splitlines()])
        if values.shape != (len(chunk), 37) or not np.isfinite(values).all():
            raise ValueError(f"Invalid sweep simulator output: {values.shape}")
        return values

    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = np.concatenate(list(pool.map(run, np.array_split(rows, min(workers, len(rows))))))
    return result[:, 0].astype(int), result[:, 1:].reshape(-1, 6, 6)


def summarize(context, failures, wires):
    _, first, last, direction = context.T
    mask = (np.arange(6) >= first[:, None]) & (np.arange(6) <= last[:, None])
    at, _, pads, early, late, fret = wires.transpose(2, 0, 1)
    hit = at >= 0
    ordered = np.all(~(mask[:, 1:] & mask[:, :-1]) | (np.diff(at) * direction[:, None] > 0), axis=1)
    coverage = (hit == mask).all(1) & ordered & (failures == 0)
    pad_count = np.where(mask, pads, 4).min(1)
    early = np.where(mask, early, 0).sum(1)
    late = np.where(mask, late, 0).sum(1)
    # Relative to the initial picked energy, not a proxy for signal gain.
    decay_db = 10 * np.log10((late + 1e-12) / (early + 1e-12))
    fret_fraction = np.where(mask, fret, 0).max(1)
    return coverage, pad_count, 10 * np.log10(early + 1e-12), decay_db, fret_fraction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-shape", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=642)
    parser.add_argument("--rate", type=int, default=RATE)
    parser.add_argument("--modes", type=int, default=MODES)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    # Positions 6 to 10 and score phrases stay out of training. Each string
    # span appears in both directions and at multiple neck positions.
    shapes = [(anchor, first, first + width - 1, direction)
              for anchor in (3, 4, 5, 11, 13, 15)
              for width in (3, 4, 5, 6) for first in range(7 - width) for direction in (-1, 1)]
    context = np.repeat(np.asarray(shapes), args.per_shape, axis=0)
    context = context[rng.permutation(len(context))]
    controls = actions(rng, len(context))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Write checkpoints so a completed batch stays usable when sampling is interrupted.
    progress = args.output.with_suffix(".partial.npz")
    batches = [[], []]
    for lo in range(0, len(context), args.workers * 12):
        hi = min(lo + args.workers * 12, len(context))
        observed = observe(args.simulator, context[lo:hi], controls[lo:hi], args.workers, args.rate, args.modes)
        for batch, values in zip(batches, observed):
            batch.append(values)
        np.savez_compressed(progress, context=context[:hi], controls=controls[:hi],
                            failures=np.concatenate(batches[0]), wires=np.concatenate(batches[1]),
                            rate=args.rate, modes=args.modes, seed=args.seed)
        print(f"{hi}/{len(context)} observations", flush=True)
    progress.replace(args.output)


if __name__ == "__main__":
    main()
