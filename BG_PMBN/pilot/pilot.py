"""Run the frozen BRRI-to-RiceLeafBD pilot with separate fit and score inputs."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import time
import traceback

import numpy as np
import torch
from torch import nn

from curate import (
    CHECKPOINT_SHA, CLASSES, SIZE, composite_views, load_rgb, payload_sha256, read_csv, sha256,
    write_json,
)


BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
BACKGROUND = ("white", "field")
PRIOR_LEVELS = ("matched", "shifted")
CELL_METHODS = ("ema_all", "ema_first", "pooled", "oracle")


def pooled_moments(first, second, labels=None, prior=None):
    if first.ndim != 2 or first.shape != second.shape or first.shape[0] == 0:
        raise ValueError("Expected nonempty per-image channel moments")
    first = first.to(torch.float64)
    second = second.to(torch.float64)
    if prior is None:
        mean, square = first.mean(0), second.mean(0)
    else:
        weights = torch.as_tensor(prior, dtype=torch.float64, device=first.device)
        targets = torch.as_tensor(labels, device=first.device)
        if (targets.shape != (first.shape[0],) or weights.ndim != 1
                or weights.numel() != len(CLASSES) or not torch.isfinite(weights).all()
                or (weights <= 0).any() or not torch.isclose(weights.sum(), weights.new_tensor(1.0))
                or not torch.isin(targets, torch.arange(len(CLASSES), device=first.device)).all()):
            raise ValueError("Labels and reference prior must describe the same registered classes")
        class_means, class_squares = [], []
        for index in range(len(CLASSES)):
            keep = targets == index
            if not keep.any():
                raise ValueError(f"Cannot estimate moments for empty class {index}")
            class_means.append(first[keep].mean(0))
            class_squares.append(second[keep].mean(0))
        mean = weights @ torch.stack(class_means)
        square = weights @ torch.stack(class_squares)
    var = (square - mean.square()).clamp_min(1e-8)
    if not torch.isfinite(mean).all() or not torch.isfinite(var).all():
        raise ValueError("Nonfinite recalibration moments")
    return mean, var


@torch.no_grad()
def forward_ema(model, batches, names, forward=None):
    bn = dict(model.named_modules())
    layers = [bn[name] for name in names]
    if not layers or any(not isinstance(layer, BN_TYPES) for layer in layers):
        raise ValueError("Expected registered BN layers")
    model.eval()
    try:
        for layer in layers:
            layer.reset_running_stats()
            layer.train()
        count = 0
        for x in batches:
            (forward or model)(x)
            count += x.shape[0]
        if count == 0:
            raise ValueError("EMA requires adaptation inputs")
    finally:
        model.eval()


def load_model(checkpoint, device):
    import timm

    if sha256(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("Expected pinned Week 12 source checkpoint")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected = ("resnet50", ["brri_rice_disease_pest"], list(CLASSES), 42, 42, "default")
    observed = tuple(state[k] for k in ("model_name", "train_datasets", "classes",
                                        "train_seed", "split_seed", "augmentation"))
    if observed != expected or state["class_to_index"] != dict(zip(CLASSES, range(2))):
        raise ValueError(f"Unexpected checkpoint metadata: {observed}")
    model = timm.create_model("resnet50", pretrained=False, num_classes=2)
    model.load_state_dict(state["model_state_dict"], strict=True)
    if not isinstance(model.conv1, nn.Conv2d) or not isinstance(model.bn1, BN_TYPES):
        raise ValueError("The pilot requires ResNet50's conv1 → bn1 computation")
    return model.to(device).requires_grad_(False).eval()


def bn_state(model):
    state = {}
    for name, layer in model.named_modules():
        if isinstance(layer, BN_TYPES):
            for key in ("running_mean", "running_var", "num_batches_tracked"):
                state[f"{name}.{key}"] = getattr(layer, key).detach().cpu().clone()
    return state


def validate_patch(patch, reference, method):
    if method == "ema_all":
        expected = set(reference)
    elif method == "ema_first":
        expected = {name for name in reference if name.startswith("bn1.")}
    else:
        expected = {"bn1.running_mean", "bn1.running_var"}
    if not isinstance(patch, dict) or set(patch) != expected:
        raise ValueError(f"Invalid BN buffer keys for method {method}")
    for name, tensor in patch.items():
        original = reference[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != original.shape
                or tensor.dtype != original.dtype or not torch.isfinite(tensor).all()):
            raise ValueError(f"Invalid {method} tensor for {name}")
        if (name.endswith("running_var") or name.endswith("num_batches_tracked")) and (tensor < 0).any():
            raise ValueError(f"Negative {method} buffer {name}")


@torch.no_grad()
def restore(model, patch):
    buffers = dict(model.named_buffers())
    for name, tensor in patch.items():
        current = buffers[name]
        if current.shape != tensor.shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid BN buffer {name}")
        if name.endswith("running_var") and (tensor < 0).any():
            raise ValueError(f"Invalid variance in {name}")
        current.copy_(tensor)


def model_digest(model, exclude=()):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name not in exclude:
            digest.update(name.encode())
            digest.update(value.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def image_tensor(images, device):
    if any(image.shape != (SIZE, SIZE, 3) for image in images):
        raise ValueError("Expected locked 224 × 224 RGB images")
    pixels = torch.as_tensor(np.stack(images), device=device).permute(0, 3, 1, 2).float()
    mean = pixels.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = pixels.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (pixels / 255 - mean) / std


def batches(images, size, device):
    for index in range(0, len(images), size):
        yield image_tensor(images[index:index + size], device)


@torch.inference_mode()
def first_input_moments(model, images, size, device):
    result = []
    for x in batches(images, size, device):
        z = model.conv1(x).flatten(2)
        result.append((z.mean(2, dtype=torch.float64).cpu(),
                       z.square().mean(2, dtype=torch.float64).cpu()))
    return tuple(torch.cat(parts) for parts in zip(*result))


@torch.inference_mode()
def logits(model, images, batch_size, device):
    values = torch.cat([model(x).cpu() for x in batches(images, batch_size, device)]).numpy()
    if values.shape != (len(images), len(CLASSES)) or not np.isfinite(values).all():
        raise ValueError("Unexpected scoring outputs")
    return values


def priors(healthy):
    return [healthy, 1 - healthy]


def fit_inputs(dataset):
    if (dataset / "score.csv").exists():
        raise ValueError("Mount only the fit data in the fitting job")
    config = json.loads((dataset / "protocol.json").read_text())
    if config["checkpoint_sha256"] != CHECKPOINT_SHA:
        raise ValueError("Fit configuration checkpoint identity mismatch")
    if payload_sha256(dataset, "fit") != config["fit_payload_sha256"]:
        raise ValueError("Fit data, masks, labels, or code differ from the locked payload")
    adaptation = read_csv(dataset / "adapt.csv")
    development = read_csv(dataset / "development.csv")
    donors = read_csv(dataset / "donors.csv")
    roles = [("adapt", adaptation), ("development", development), ("donors", donors)]
    for role, rows in roles:
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids) or not ids:
            raise ValueError(f"Empty or duplicate IDs in {role}")
        if any(not row["id"].isalnum() or row["role"] != role for row in rows):
            raise ValueError(f"Malformed fit role {role}")
    if sum(len(rows) for _, rows in roles) != len({r["group"] for _, rows in roles for r in rows}):
        raise ValueError("Fit roles share a candidate group")
    if (sha256(dataset / "panels.json") != config["panels_sha256"]
            or sha256(dataset / "adapt.csv") != config["adapt_sha256"]):
        raise ValueError("Adaptation panel or manifest identity mismatch")
    panels = json.loads((dataset / "panels.json").read_text())
    held_labels = {row["id"]: int(row["label"]) for row in read_csv(dataset / "oracle_labels.csv")}
    adapt_ids = {row["id"] for row in adaptation}
    if adapt_ids != set(held_labels) or set(panels) != set(map(str, config["draw_seeds"])):
        raise ValueError("Adaptation IDs or seeded panels differ from the lock")
    for panel in panels.values():
        if set(panel) != set(PRIOR_LEVELS):
            raise ValueError("Unexpected registered prior levels")
        for level, ids in panel.items():
            size = config["groups_per_panel"]
            if len(ids) != size or len(set(ids)) != size or not set(ids) <= adapt_ids:
                raise ValueError("Unexpected IDs within a registered panel")
            observed = sum(held_labels[i] == 0 for i in ids)
            if observed != round(size * config["prior_healthy"][level]):
                raise ValueError("Panel labels do not match the registered prior")
    return config, adaptation, development, donors, panels, held_labels


def assign_donors(panel, donors, seed):
    matched, shifted = (set(panel[level]) for level in PRIOR_LEVELS)
    if len(matched) != len(shifted) or not donors or len(set(donors)) != len(donors):
        raise ValueError("Equal-size panels and distinct donors are required")
    rng = random.Random(seed)
    left, right = sorted(matched - shifted), sorted(shifted - matched)
    rng.shuffle(left)
    rng.shuffle(right)
    units = [(image,) for image in sorted(matched & shifted)] + list(zip(left, right))
    rng.shuffle(units)
    bank = sorted(donors)
    rng.shuffle(bank)
    return {image: bank[i % len(bank)] for i, unit in enumerate(units) for image in unit}


def fit_views(dataset, panel, donors, seed):
    bank = {row["id"]: load_rgb(dataset / "donors" / f"{row['id']}.png") for row in donors}
    assignment = assign_donors(panel, list(bank), seed)
    result = {kind: {} for kind in ("raw", "white", "field")}
    for image in sorted(assignment):
        raw = load_rgb(dataset / "raw" / f"{image}.png")
        mask = load_rgb(dataset / "masks" / f"{image}.png")[:, :, 0] != 0
        views = composite_views(raw, mask, bank[assignment[image]])
        for kind in result:
            result[kind][image] = views[kind]
    return result, assignment


def environment(device):
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "timm": importlib.metadata.version("timm"), "numpy": np.__version__,
            "torchvision": importlib.metadata.version("torchvision"),
            "device": str(device), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "",
            "precision": "FP32 forward, FP64 moment reductions",
            "accelerator_count": torch.cuda.device_count()}


def develop(model, dataset, rows, donors, batch_size, device, output, smoke):
    fit_donors = [row for row in donors if row["bank"] == "development"]
    picked = [row for row in rows if row["mask_ok"] == "1"]
    if smoke:
        picked = [next(row for row in picked if int(row["label"]) == c) for c in range(2)]
    if not picked or not fit_donors:
        raise ValueError("Development background controls need masks and development donors")
    order = list(range(len(picked)))
    random.Random(44).shuffle(order)
    assigned = {image: fit_donors[rank % len(fit_donors)]["id"] for rank, image in enumerate(order)}
    views = {}
    for index, row in enumerate(picked):
        image = row["id"]
        raw = load_rgb(dataset / "raw" / f"{image}.png")
        mask = load_rgb(dataset / "masks" / f"{image}.png")[:, :, 0] != 0
        field = load_rgb(dataset / "donors" / f"{assigned[index]}.png")
        for kind, value in composite_views(raw, mask, field).items():
            views.setdefault(kind, []).append(value)
    ys = np.array([int(row["label"]) for row in picked])
    values = {kind: logits(model, images, batch_size, device) for kind, images in views.items()}
    np.testing.assert_allclose(values["raw"], values["sham"], rtol=0, atol=1e-6)
    base = values["raw"].argmax(1)
    metrics = {}
    for kind, prediction in values.items():
        cls = prediction.argmax(1)
        margins = prediction[np.arange(len(ys)), ys] - prediction[np.arange(len(ys)), 1 - ys]
        metrics[kind] = {"n": len(cls), "accuracy": float((cls == ys).mean()),
                         "flip_rate_vs_raw": float((cls != base).mean()),
                         "macro_f1": float(macro_f1s(confusion(ys, cls))),
                         "mean_true_class_margin": float(margins.mean())}
    report = {"role": "development", "smoke": smoke, "views": metrics}
    write_json(output / "development.json", report)
    with (output / "development_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "group", "label", "donor", "view", "logit_healthy", "logit_tungro"])
        for kind, prediction in values.items():
            for index, row in enumerate(picked):
                writer.writerow([row["id"], row["group"], row["label"], assigned[index],
                                 kind, *prediction[index].tolist()])


def fit(dataset, checkpoint, output, device, smoke=False):
    config, base_adapt, development, donors, panels, labels = fit_inputs(dataset)
    output.mkdir(parents=True, exist_ok=False)
    model = load_model(checkpoint, device)
    original = bn_state(model)
    immutable_sha = model_digest(model, exclude=original)
    runtime = environment(device)
    write_json(output / "environment.json", runtime)
    batch_size = config["batch_size"]
    develop(model, dataset, development, donors, batch_size, device, output, smoke)
    if smoke:
        # Limit the real-model smoke to two development-excluded adaptation images.
        ids = [next(r["id"] for r in base_adapt if labels[r["id"]] == c) for c in range(2)]
        panels = {"101": {level: ids for level in PRIOR_LEVELS}}
    bank = [row for row in donors if row["bank"] == "adapt"]
    if not bank:
        raise ValueError("No adaptation donor bank")
    all_bn = [name for name, layer in model.named_modules() if isinstance(layer, BN_TYPES)]
    arm_records = []
    patches = {}
    assignments = {}
    registered = config["prior_healthy"]
    partial = output / "partial"
    partial.mkdir()

    def record(seed, background, level, method, ids, estimate):
        run_id = f"{seed}_{background}_{level}_{method}"
        restore(model, original)
        begin = time.perf_counter()
        error = ""
        try:
            patch, moment_drift = estimate()
            validate_patch(patch, original, method)
            torch.save(patch, partial / f"{run_id}.pt")
            patches[run_id] = patch
        except Exception as exc:
            moment_drift = None
            error = f"{type(exc).__name__}: {exc}"
            (output / f"{run_id}.error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        arm_records.append({"id": run_id, "seed": int(seed), "background": background,
                            "prior": level, "method": method, "actual_n": len(ids),
                            "healthy_in_pool": sum(labels[i] == 0 for i in ids),
                            "moment_drift": moment_drift, "seconds": time.perf_counter() - begin,
                            "status": "failed" if error else "completed", "error": error})
        with (output / "fit_attempts.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(arm_records[-1]) + "\n")
        print(arm_records[-1], flush=True)

    for seed, panel in panels.items():
        support = sorted(set().union(*panel.values()))
        views, assignments[seed] = fit_views(dataset, panel, bank, int(seed))
        positions = {image: i for i, image in enumerate(support)}
        for background in ("raw", *BACKGROUND):
            first, second = first_input_moments(model, [views[background][i] for i in support],
                                                batch_size, device)

            def pooled(ids, prior=None):
                offsets = [positions[i] for i in ids]
                # The marginal estimator receives images and their moments only.
                assigned = None if prior is None else [labels[i] for i in ids]
                mean, var = pooled_moments(first[offsets], second[offsets], assigned, prior)
                drift = ((mean - original["bn1.running_mean"])
                         / original["bn1.running_var"].clamp_min(1e-8).sqrt()).abs().mean()
                return {"bn1.running_mean": mean.float(), "bn1.running_var": var.float()}, float(drift)

            def ema(ids, names):
                fn = None if len(names) > 1 else lambda x: model.bn1(model.conv1(x))
                forward_ema(model, batches([views[background][i] for i in ids], batch_size, device),
                            names, forward=fn)
                state = bn_state(model)
                keys = (f"{name}.{key}" for name in names
                        for key in ("running_mean", "running_var", "num_batches_tracked"))
                return {key: state[key] for key in keys}, None

            for level, subset in panel.items():
                record(seed, background, level, "weighted_same_support", support,
                       lambda: pooled(support, priors(registered[level])))
                if background == "raw":
                    continue
                record(seed, background, level, "pooled", subset, lambda: pooled(subset))
                record(seed, background, level, "oracle", subset,
                       lambda: pooled(subset, priors(registered["matched"])))
                record(seed, background, level, "ema_first", subset, lambda: ema(subset, ["bn1"]))
                if not smoke:
                    record(seed, background, level, "ema_all", subset, lambda: ema(subset, all_bn))

    restore(model, original)
    if model_digest(model, exclude=original) != immutable_sha:
        raise AssertionError("Trainable parameters or non-BN buffers changed")
    runtime["fixed_parameter_digest"] = immutable_sha
    write_json(output / "environment.json", runtime)
    receipt = {"mode": "cpu_smoke" if smoke else "pilot_fit", "arms": arm_records,
               "protocol_sha256": sha256(dataset / "protocol.json"),
               "score_manifest_sha256": config["score_manifest_sha256"],
               "checkpoint_sha256": CHECKPOINT_SHA, "assignments": assignments,
               "eligible_adaptation_groups": sorted(row["group"] for row in base_adapt),
               "development_groups": sorted(row["group"] for row in development),
               "all_donor_groups": sorted(row["group"] for row in donors)}
    buffer_file = output / "bn_buffers.pt"
    torch.save(patches, buffer_file)
    receipt["bn_buffers_sha256"] = sha256(buffer_file)
    write_json(output / "receipt.json", receipt)
    if any(row["status"] != "completed" for row in arm_records):
        raise RuntimeError("A registered arm failed. See receipt.json and the error logs.")
    print("Frozen-weight fit completed", len(patches), "registered arms", flush=True)


def confusion(labels, predictions):
    return np.bincount(2 * labels + predictions, minlength=4).reshape(2, 2)


def macro_f1s(matrices):
    tp = np.diagonal(matrices, axis1=-2, axis2=-1)
    denom = matrices.sum(-1) + matrices.sum(-2)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0).mean(-1)


def group_draws(rows, repeats, seed):
    generator = np.random.default_rng(seed)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["group"], []).append(i)
    sampled = np.zeros((repeats, len(rows)), dtype=np.int16)
    for label in range(2):
        strata = [ids for ids in groups.values() if int(rows[ids[0]]["label"]) == label]
        if not strata or any(int(rows[i]["label"]) != label for ids in strata for i in ids):
            raise ValueError("Score bootstrap needs support from both adjudicated class groups")
        counts = generator.multinomial(len(strata), np.ones(len(strata)) / len(strata), size=repeats)
        for i, ids in enumerate(strata):
            sampled[:, ids] = counts[:, i, None]
    return sampled


def interval(point, samples):
    return {"estimate": float(point), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}


def score(dataset, checkpoint, fit_dir, output, device):
    if (dataset / "adapt.csv").exists() or (dataset / "oracle_labels.csv").exists():
        raise ValueError("Mount only the sealed test cohort in the scoring job")
    receipt = json.loads((fit_dir / "receipt.json").read_text())
    config_lock = dataset / "protocol.json"
    if (receipt["mode"] != "pilot_fit" or receipt["protocol_sha256"] != sha256(config_lock)
            or receipt["score_manifest_sha256"] != sha256(dataset / "score.csv")):
        raise ValueError("Locked cohort and completed fit receipt do not match")
    rows = read_csv(dataset / "score.csv")
    groups = {r["group"] for r in rows}
    forbidden = set(receipt["eligible_adaptation_groups"]) | set(receipt["development_groups"])
    forbidden |= set(receipt["all_donor_groups"])
    if groups & forbidden or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Sealed evaluation overlaps a fit/development/donor role")
    if any(row["role"] != "test" or not row["id"].isalnum() for row in rows):
        raise ValueError("Score manifest is not a sealed test role")
    config = json.loads(config_lock.read_text())
    if payload_sha256(dataset, "score") != config["score_payload_sha256"]:
        raise ValueError("Score images or labels differ from the locked payload")
    buffer_file = fit_dir / "bn_buffers.pt"
    if sha256(buffer_file) != receipt["bn_buffers_sha256"]:
        raise ValueError("BN buffers differ from the completed fit receipt")
    patches = torch.load(buffer_file, map_location="cpu", weights_only=True)
    status = {arm["id"]: arm["status"] for arm in receipt["arms"]}
    seeds = config["draw_seeds"]
    expected = {f"{seed}_{b}_{p}_{m}" for seed in seeds for b in BACKGROUND for p in PRIOR_LEVELS
                for m in CELL_METHODS}
    expected.update(f"{seed}_{b}_{p}_weighted_same_support" for seed in seeds
                    for b in ("raw", *BACKGROUND) for p in PRIOR_LEVELS)
    if set(patches) != expected or status != {arm: "completed" for arm in expected}:
        raise ValueError("The fit output is missing a registered condition")
    output.mkdir(parents=True, exist_ok=False)
    model = load_model(checkpoint, device)
    anchor = bn_state(model)
    for arm in receipt["arms"]:
        validate_patch(patches[arm["id"]], anchor, arm["method"])
    unchanged = model_digest(model, exclude=anchor)
    x = [load_rgb(dataset / "raw" / f"{row['id']}.png") for row in rows]
    y = np.array([int(row["label"]) for row in rows], dtype=int)
    draws = group_draws(rows, config["bootstrap_draws"], config["bootstrap_seed"])
    measured = {}
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "id", "group", "label", "prediction", "logit_healthy", "logit_tungro"])
        for name, patch in {"source_only": {}, **patches}.items():
            restore(model, anchor)
            if not set(patch) <= set(anchor):
                raise ValueError(f"Non-BN state in {name}")
            restore(model, patch)
            locked = model_digest(model)
            values = logits(model, x, config["batch_size"], device)
            if model_digest(model) != locked:
                raise AssertionError(f"Scoring changed model state in {name}")
            predictions = values.argmax(1)
            matrix = confusion(y, predictions)
            evidence = np.eye(4, dtype=np.int16)[2 * y + predictions]
            sampled = (draws @ evidence).reshape(-1, 2, 2)
            measured[name] = (matrix, float(macro_f1s(matrix)), macro_f1s(sampled))
            for row, pred, logit in zip(rows, predictions, values):
                writer.writerow([name, row["id"], row["group"], row["label"], int(pred), *logit.tolist()])
            handle.flush()
    if model_digest(model, exclude=anchor) != unchanged:
        raise AssertionError("Model parameters or non-BN buffers changed during scoring")

    scores = {}
    for name, (matrix, point, sampled) in measured.items():
        per_class = np.diag(matrix) / matrix.sum(1)
        scores[name] = {"macro_f1": interval(point, sampled), "confusion": matrix.tolist(),
                        "balanced_accuracy": float(per_class.mean()), "recall": per_class.tolist()}
    contrasts = {}
    for method in (*CELL_METHODS, "weighted_same_support"):
        for seed in seeds:
            ids = [f"{seed}_{b}_{p}_{method}" for b in ("field", "white") for p in ("shifted", "matched")]
            cells = [measured[name] for name in ids]
            contrasts[f"{method}:{seed}"] = (cells[0][1] - cells[1][1] - cells[2][1] + cells[3][1],
                                            cells[0][2] - cells[1][2] - cells[2][2] + cells[3][2])
        entries = [contrasts[f"{method}:{seed}"] for seed in seeds]
        contrasts[method] = (np.mean([point for point, _ in entries]),
                             np.mean([sample for _, sample in entries], axis=0))
    p, q = contrasts["pooled"], contrasts["oracle"]
    contrasts["oracle_minus_pooled_interaction"] = (q[0] - p[0], q[1] - p[1])
    for seed in seeds:
        for b in BACKGROUND:
            for level in PRIOR_LEVELS:
                o = measured[f"{seed}_{b}_{level}_oracle"]
                a = measured[f"{seed}_{b}_{level}_pooled"]
                contrasts[f"oracle_gain:{seed}:{b}:{level}"] = (o[1] - a[1], o[2] - a[2])
        o = measured[f"{seed}_raw_shifted_weighted_same_support"]
        a = measured[f"{seed}_raw_matched_weighted_same_support"]
        contrasts[f"raw_prior_only:{seed}"] = (o[1] - a[1], o[2] - a[2])
    summary = {"role": "locked_historical_test_subset", "n_images": len(rows),
               "n_groups": len(groups), "score_manifest_sha256": sha256(dataset / "score.csv"),
               "fit_receipt_sha256": sha256(fit_dir / "receipt.json"), "environment": environment(device),
               "scores": scores, "paired_intervals": {k: interval(*v) for k, v in contrasts.items()}}
    write_json(output / "score_summary.json", summary)
    print("Scored", len(rows), "locked target images with", len(scores), "frozen states", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("fit", "score"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.operation != "fit":
        parser.error("--smoke applies only to development fit checks")
    device = torch.device("cpu" if args.smoke else "cuda")
    torch.manual_seed(42)
    if args.smoke:
        torch.set_num_threads(4)
    elif not torch.cuda.is_available():
        parser.error("Set the Kaggle accelerator to GPU for the full pilot")
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.operation == "fit":
        fit(args.data, args.checkpoint, args.output, device, args.smoke)
    else:
        if args.fit_output is None:
            parser.error("--fit-output is required to score")
        score(args.data, args.checkpoint, args.fit_output, args.output, device)


if __name__ == "__main__":
    main()
