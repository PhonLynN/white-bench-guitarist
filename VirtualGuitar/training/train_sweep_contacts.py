"""Continue the shared performance model with physically supervised sweep actions."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sweep_observations import PARAMETERS, LOWER, UPPER, actions, observe, summarize
from train_left_performance import LeftPerformanceModel
from train_performance import FEATURES, WIDTH


class ContactPerformanceModel(LeftPerformanceModel):
    def __init__(self):
        super().__init__()
        self.cut_token = nn.Parameter(torch.empty(WIDTH))
        nn.init.normal_(self.cut_token, std=.12)
        self.cut_context = nn.Linear(9, WIDTH, bias=False)
        self.contact_model = nn.Sequential(
            nn.Linear(WIDTH + 9 + len(PARAMETERS), 80), nn.SiLU(),
            nn.Linear(80, 80), nn.SiLU(), nn.Linear(80, 5),
        )
        self.register_buffer("action_low", torch.tensor(LOWER, dtype=torch.float32))
        self.register_buffer("action_span", torch.tensor(UPPER - LOWER, dtype=torch.float32))

    def cut_state(self, context):
        anchor, first, last, direction = context.unbind(1)
        wire = torch.arange(6, device=context.device)
        strings = (wire >= first[:, None]) & (wire <= last[:, None])
        score = torch.cat((anchor[:, None] / 15., direction[:, None],
                           (last - first)[:, None] / 5., strings), dim=1)
        features = torch.zeros((len(context), FEATURES), device=context.device)
        features[:, 7] = (last - first) / 5.
        features[:, 10] = 1.
        features[:, -1] = direction
        token = self.cut_token + self.cut_context(score) + self.numeric(features)
        hidden = self.encoder(token[:, None])[:, 0]
        return torch.cat((hidden, score), dim=1)

    def contact_outcome(self, state, controls):
        normalized = (controls - self.action_low) / self.action_span
        state = state.unsqueeze(1).expand(-1, controls.shape[1], -1)
        return self.contact_model(torch.cat((state, normalized), dim=-1))


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float32)


def targets(coverage, pads, early, decay, fret):
    return np.column_stack((coverage, pads / 4., (early + 50.) / 20.,
                            np.clip(-decay, 0, 25) / 15., fret))


def objective(output, expected):
    coverage = F.binary_cross_entropy_with_logits(output[:, 0], expected[:, 0])
    hit = expected[:, 0].bool()
    # Measurements of pads and decay are meaningful only for a complete sweep.
    squared = F.smooth_l1_loss(output[:, 1:], expected[:, 1:], reduction="none")
    errors = (squared * hit[:, None]).sum(0) / hit.sum().clamp_min(1)
    return coverage + torch.dot(errors, output.new_tensor([4., 2., 6., 2.]))


def fit(model, datasets, epochs, rng, held_anchors):
    data = {key: np.concatenate([part[key] for part in datasets])
            for key in ("context", "controls", "failures", "wires")}
    fidelity = np.concatenate([np.full(len(part["context"]), int(part["rate"])) for part in datasets])
    retained = ~np.isin(data["context"][:, 0], held_anchors)
    context = data["context"][retained]
    controls = data["controls"][retained]
    fidelity = fidelity[retained]
    labels = targets(*summarize(context, data["failures"][retained], data["wires"][retained]))
    # Keep complete combinations of neck position, string span and direction out of fitting.
    shapes, groups = np.unique(context, return_inverse=True, axis=0)
    validation = np.isin(groups, rng.permutation(len(shapes))[:len(shapes) // 6])
    (training,) = np.where(~validation)
    high_fidelity = fidelity == fidelity.max()
    if not high_fidelity.all():
        training = np.concatenate((training, training[high_fidelity[training]]))
    validation = validation & high_fidelity
    if not len(training) or not validation.any():
        raise ValueError("Training and held-out validation require observations at distinct score contexts")
    chunks = (tensor(context), tensor(controls), tensor(labels))
    trainable = [model.cut_token, *model.cut_context.parameters(), *model.contact_model.parameters()]
    optimizer = torch.optim.AdamW(trainable, lr=.0025, weight_decay=.005)
    model.eval()  # Keep the earlier shared encoder stable, with dropout disabled.
    initial = best = float("inf")
    state = None
    val_ctx, val_actions, val_labels = (part[validation] for part in chunks)
    for epoch in range(epochs + 1):
        if epoch:
            for indexes in np.array_split(rng.permutation(training), max(1, len(training) // 48)):
                ctx, x, y = (part[indexes] for part in chunks)
                output = model.contact_outcome(model.cut_state(ctx), x[:, None])[:, 0]
                optimizer.zero_grad(set_to_none=True)
                objective(output, y).backward()
                optimizer.step()
        with torch.no_grad():
            prediction = model.contact_outcome(model.cut_state(val_ctx), val_actions[:, None])[:, 0]
            error = float(objective(prediction, val_labels))
        if epoch == 0:
            initial = error
        if error < best:
            best, best_epoch = error, epoch
            state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(state)
    return {"fit_observations": len(np.unique(training)), "validation_observations": int(validation.sum()),
            "validation_sample_rate": int(fidelity.max()),
            "best_epoch": best_epoch, "initial_loss": initial, "validation_loss": best,
            "complete_simulated_sweeps": int(labels[:, 0].sum()),
            "omitted_held_anchor_observations": int((~retained).sum())}


def read_score(path):
    source = path.read_text(encoding="utf-8")
    marks = {name: tuple(map(int, shape.split(","))) for name, shape in re.findall(
        r"\b(\w+)\{(-?\d+(?:, ?-?\d+){5})\}", source)}

    def array(name):
        return [value.strip() for value in re.search(r"\b" + name + r"\{([^}]*)\}", source)[1].split(",")]

    events = []
    anchor = None
    for bar, shapes, times, directions in re.findall(
            r"\bbar\((\d), (\w+), (\w+), (\w+), (?:true|false)\);", source):
        for name, tick, down in zip(array(shapes), array(times), array(directions), strict=True):
            mark = marks[name]
            sounded = [fret for fret in mark if fret > 0]
            if sounded:
                anchor = min(sounded)
            cut = [s for s, fret in enumerate(mark) if fret == 0]
            if cut and (not anchor or cut != list(range(cut[0], cut[-1] + 1)) or sounded):
                raise ValueError("The training probe requires contiguous X sweeps after a fretted shape")
            events.append({"tick": 96 * int(bar) + int(tick), "mark": mark,
                           "cut": (anchor, cut[0], cut[-1], 1 if down == "true" else -1) if cut else None})
    if not events:
        raise ValueError(f"No score events in {path}")
    return events


@torch.inference_mode()
def predict(model, context, rng, velocity=None, draws=1024):
    candidates = actions(rng, len(context) * draws).reshape(len(context), draws, -1)
    output = model.contact_outcome(model.cut_state(tensor(context)), tensor(candidates)).numpy()
    coverage = 1 / (1 + np.exp(-output[..., 0]))
    pads, early, decay, fret = np.moveaxis(output[..., 1:], -1, 0)
    # These are measurable outcomes in the physics simulations. The learned
    # response selects the left and right controls together from the proposals.
    # Once the least-covered wire is damped by multiple pads, additional
    # fingers contribute progressively less. Decay still comes from simulation.
    contact_value = -np.expm1(-8 * np.clip(pads, 0, 1))
    merit = 4 * np.log(np.maximum(coverage, .0001)) + 2.8 * contact_value + 3.0 * decay - 3.0 * fret
    if velocity is not None:
        quantile = np.clip(np.broadcast_to(velocity, (len(context),)) / 127., 0, 1)
        available = np.argsort(merit, axis=1)[:, -max(4, draws // 12):]
        expected = np.array([np.quantile(early[i, ix], q) for i, (ix, q) in enumerate(zip(available, quantile))])
        merit -= 3 * np.abs(early - expected[:, None])
    best = merit.argsort(axis=1)[:, -max(1, draws // 64):]
    # Draw correlated controls by selecting a complete action rather than jittering each component.
    selected = best[np.arange(len(context)), rng.integers(best.shape[1], size=len(context))]
    return candidates[np.arange(len(context)), selected]


def audit(context, controls, simulator, workers, rate, modes):
    failures, wires = observe(simulator, context, controls, workers, rate, modes)
    coverage, pads, early, decay, fret = summarize(context, failures, wires)
    muted = coverage & (fret == 0) & (decay <= -6)
    down = context[:, -1] > 0

    def attack(direction):
        measured = early[coverage & direction]
        return float(np.median(measured)) if len(measured) else None

    return {"complete_and_ordered": int(coverage.sum()), "count": len(context),
            "two_loaded_pads_on_all_target_wires": int(np.sum(coverage & (pads >= 2))),
            "no_fret_support_in_attack": int(np.sum(coverage & (fret == 0))),
            "median_attack_energy_db_down": attack(down),
            "median_attack_energy_db_up": attack(~down),
            "median_energy_decay_db_when_complete": float(np.median(decay[coverage])) if coverage.any() else None,
            "median_quietest_wire_attack_db_when_complete": float(np.median([
                10 * np.log10(row[row[:, 0] >= 0, 3].min() + 1e-12) for row in wires[coverage]
            ])) if coverage.any() else None,
            "decays_at_least_6_db_with_no_fret": int(muted.sum()),
            "down_decays_at_least_6_db_with_no_fret": int(np.sum(muted & down)),
            "up_decays_at_least_6_db_with_no_fret": int(np.sum(muted & ~down)),
            "convergence_failures": int(np.count_nonzero(failures)),
            "simulator_rate": rate, "simulator_modes": modes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observations", "checkpoint", "score", "simulator", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--extra-observations", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=72)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(643)
    rng = np.random.default_rng(643)
    model = ContactPerformanceModel()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    base = checkpoint.get("model", checkpoint)
    missing, unexpected = model.load_state_dict(base, strict=False)
    if unexpected or any(not key.startswith(("cut_", "contact_model.", "action_")) for key in missing):
        raise ValueError(f"Checkpoint is incompatible: {missing}, {unexpected}")
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(("cut_", "contact_model.")))
    args.output.mkdir(parents=True, exist_ok=True)
    events = read_score(args.score)
    cuts = [event for event in events if event["cut"] is not None]
    context = np.asarray([event["cut"] for event in cuts])
    if not len(context):
        raise ValueError("No X sweeps in the validation score")
    with ExitStack() as stack:
        datasets = [stack.enter_context(np.load(path)) for path in [args.observations, *args.extra_observations]]
        stats = fit(model, datasets, args.epochs, rng, np.unique(context[:, 0]))
    if not all(torch.equal(model.state_dict()[name], value) for name, value in base.items()):
        raise RuntimeError("Earlier performance weights changed during contact training")
    torch.save({"model": model.state_dict(), "base": args.checkpoint.name,
                "parameters": PARAMETERS, "supervision": "simulated"}, args.output / "performance.pt")
    print(json.dumps(stats), flush=True)
    controls = predict(model, context, rng)
    for event, action in zip(cuts, controls):
        event["inferred_controls"] = dict(zip(PARAMETERS, action.tolist()))
    (args.output / "score-actions.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
    stats["score"] = {"events": len(events), "cuts": len(cuts),
                      "down": int(np.sum(context[:, -1] > 0)), "up": int(np.sum(context[:, -1] < 0))}
    pads, counts = np.unique(controls[:, 0].astype(int), return_counts=True)
    stats["score"]["inferred_pad_count_histogram"] = dict(zip(pads.tolist(), counts.tolist()))
    without_pads = controls.copy()
    without_pads[:, 0] = 0
    for label, proposed in (("untrained_proposals", actions(rng, len(context))),
                            ("learned_actions", controls), ("same_pick_actions_without_left_pads", without_pads)):
        print(f"Auditing {label}", flush=True)
        stats[label] = audit(context, proposed, args.simulator, args.workers, 48000, 48)
    print(json.dumps(stats, indent=2), flush=True)
    (args.output / "training-audit.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
