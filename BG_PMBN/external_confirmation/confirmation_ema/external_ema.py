"""Fit and score the locked external rice EMA experiment in separate jobs."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

import cv2
import numpy as np
import torch

import pilot
from dev_blend import file_digest, logged_attempt
from dev_ema import calibrate, verify_initialization_pair


PROTOCOL_SHA256 = "ea8de62cb126e183a1f90ed1c31f7d654fe620be684e3fee8cc7e1d5ceae7e25"
RECEIPT = "external_ema_fit_receipt.json"
INITIALIZATIONS = ("reset", "retain")


def arm_name(seed, initialization, budget):
    return f"{seed}_{initialization}_{budget}"


def guard_role(root, role):
    if role not in ("calibration", "score"):
        raise ValueError(f"Unknown data role {role}")
    opposite = "score" if role == "calibration" else "calibration"
    forbidden = (f"{opposite}.csv", f"external_{opposite}_bundle.json")
    if any((root / name).exists() for name in forbidden):
        raise ValueError(f"Unexpected {opposite} input in the {role} job")
    if not (root / f"external_{role}_bundle.json").is_file():
        raise ValueError(f"Missing {role} bundle marker")


def read_rows(root, role):
    guard_role(root, role)
    protocol_path = root / "protocol.json"
    if file_digest(protocol_path) != PROTOCOL_SHA256:
        raise ValueError("Study protocol differs from the frozen qualification")
    config = json.loads(protocol_path.read_text(encoding="utf-8"))
    path = root / f"{role}.csv"
    if file_digest(path) != config[f"{role}_manifest_sha256"]:
        raise ValueError(f"Unexpected {role} manifest")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = ["id", "group", "date", "raw_sha256"]
        if role == "score":
            fields.append("label")
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected columns in {role} manifest")
        rows = list(reader)
    expected_count = config["groups_by_role"]["calibration_used" if role == "calibration" else role]
    if len(rows) != expected_count or any(len({row[key] for row in rows}) != len(rows) for key in ("id", "group", "raw_sha256")):
        raise ValueError(f"Unexpected {role} group or image counts")
    boundary = config["calibration_date_boundary"]
    for row in rows:
        if not re.fullmatch(r"[0-9a-f]{20}", row["id"]) or (row["date"] <= boundary) != (role == "calibration"):
            raise ValueError(f"Unexpected image identity or date in {role}")
    expected_names = {f"{row['id']}.jpg" for row in rows}
    if {item.name for item in (root / "images").iterdir()} != expected_names:
        raise ValueError(f"Unexpected photo membership in {role} archive")
    return config, rows


def load_images(root, rows):
    images = {}
    for row in rows:
        path = root / "images" / f"{row['id']}.jpg"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["raw_sha256"]:
            raise ValueError(f"Unexpected photograph bytes for {row['id']}")
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unreadable photograph {row['id']}")
        images[row["id"]] = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (pilot.SIZE, pilot.SIZE))
    return images


def nested_states(model, anchor, batches, names, initialization, budgets, batch_size):
    pilot.restore(model, anchor)
    snapshots = {}
    first = 0
    for budget in budgets:
        mode = initialization if first == 0 else "retain"
        seen, images = calibrate(model, batches[first:budget], names, mode)
        if (seen, images) != (budget - first, (budget - first) * batch_size):
            raise ValueError("Incomplete nested calibration prefix")
        snapshots[budget] = pilot.bn_state(model)
        pilot.validate_patch(snapshots[budget], anchor, "ema_all")
        first = budget
    return snapshots


def contrasts_for(vectors, seeds, budgets):
    differences = {}
    for budget in budgets:
        for initialization in INITIALIZATIONS:
            differences[f"{initialization}_{budget}_vs_source"] = np.stack([
                vectors[arm_name(seed, initialization, budget)] - vectors["source_only"] for seed in seeds
            ])
        differences[f"retain_minus_reset_{budget}"] = np.stack([
            vectors[arm_name(seed, "retain", budget)] - vectors[arm_name(seed, "reset", budget)] for seed in seeds
        ])
    short, long = budgets
    differences["short_minus_long_initialization"] = differences[f"retain_minus_reset_{short}"] - differences[f"retain_minus_reset_{long}"]
    return differences


def fit(data, output, device):
    config, rows = read_rows(data, "calibration")
    seeds, budgets, batch_size = config["draw_seeds"], config["calibration_budget_batches"], config["batch_size"]
    draw_file = data / "calibration_draws.json"
    if file_digest(draw_file) != config["calibration_draws_sha256"]:
        raise ValueError("Calibration draw order differs from the frozen protocol")
    draws = json.loads(draw_file.read_text(encoding="utf-8"))
    if list(map(int, draws)) != seeds:
        raise ValueError("Incorrect calibration draw seeds")
    seen = set()
    for draw in draws.values():
        flat = [image for batch in draw for image in batch]
        if len(draw) != budgets[-1] or any(len(batch) != batch_size for batch in draw) or len(set(flat)) != len(flat):
            raise ValueError("Incorrect draw membership or batch size")
        seen.update(flat)
    if seen != {row["id"] for row in rows}:
        raise ValueError("Draws differ from the label-redacted calibration manifest")

    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    log = output / "attempts.jsonl"
    runtime = Path(__file__).parent
    checkpoint = runtime / "checkpoint.pth"
    with logged_attempt(log, "checkpoint", "source"):
        model = pilot.load_model(checkpoint, device)
        anchor = pilot.bn_state(model)
        fixed = pilot.model_digest(model, exclude=anchor)
        full = pilot.model_digest(model)
        bn = {name: module for name, module in model.named_modules() if isinstance(module, pilot.BN_TYPES)}
        if len(bn) != 53 or any(layer.momentum != config["momentum"] or not layer.track_running_stats for layer in bn.values()):
            raise ValueError("Checkpoint runtime differs from the registered EMA model")
    with logged_attempt(log, "cohort", "calibration"):
        images = load_images(data, rows)
    states, recurrence = {}, {}
    for seed in seeds:
        with logged_attempt(log, "ordered_batches", str(seed)):
            batches = [pilot.image_tensor([images[image] for image in batch], device) for batch in draws[str(seed)]]
        for initialization in INITIALIZATIONS:
            with logged_attempt(log, "fit", f"{seed}_{initialization}"):
                snapshots = nested_states(model, anchor, batches, tuple(bn), initialization, budgets, batch_size)
                states.update({arm_name(seed, initialization, budget): patch for budget, patch in snapshots.items()})
        for budget in budgets:
            key = f"{seed}_{budget}"
            with logged_attempt(log, "paired_recurrence", key):
                recurrence[key] = verify_initialization_pair(anchor, states[arm_name(seed, "reset", budget)],
                                                              states[arm_name(seed, "retain", budget)], tuple(bn),
                                                              budget, config["momentum"])
        print(f"External calibration draw {seed} fitted at both budgets", flush=True)
    pilot.restore(model, anchor)
    if pilot.model_digest(model) != full:
        raise AssertionError("Calibration changed the frozen source weights or non-BN state")
    buffer_path = output / "bn_buffers.pt"
    torch.save(states, buffer_path)
    shutil.copytree(runtime, output / "runtime", ignore=shutil.ignore_patterns("__pycache__"))
    receipt = {"protocol_sha256": PROTOCOL_SHA256, "checkpoint_sha256": file_digest(checkpoint),
               "fit_manifest_sha256": config["calibration_manifest_sha256"],
               "score_manifest_sha256": config["score_manifest_sha256"],
               "buffer_sha256": file_digest(buffer_path), "calibration_draws_sha256": config["calibration_draws_sha256"],
               "fixed_parameter_digest": fixed, "fitted_arms": sorted(states), "calibration_ids": sorted(seen),
               "calibration_groups": sorted(row["group"] for row in rows),
               "calibration_dates": sorted({row["date"] for row in rows}),
               "calibration_raw_sha256": sorted(row["raw_sha256"] for row in rows),
               "recurrence": recurrence, "environment": pilot.environment(device), "seconds": time.perf_counter() - start}
    pilot.write_json(output / RECEIPT, receipt)
    print(f"Completed {len(states)} frozen external EMA states without access to the held-out cohort.", flush=True)


def metrics(matrix):
    recall = [float(matrix[i, i] / count) if count else None for i, count in enumerate(matrix.sum(1))]
    return {"macro_f1": float(pilot.macro_f1s(matrix)), "recall": recall, "confusion": matrix.tolist()}


def condition_means(scores, seeds, budgets):
    means = {"source_only": scores["source_only"]}
    for initialization in INITIALIZATIONS:
        for budget in budgets:
            selected = [scores[arm_name(seed, initialization, budget)] for seed in seeds]
            recall = np.asarray([entry["recall"] for entry in selected], dtype=float)
            means[f"{initialization}_{budget}"] = {
                "macro_f1": float(np.mean([entry["macro_f1"] for entry in selected])),
                "recall": [float(recall[:, label].mean()) if np.isfinite(recall[:, label]).all() else None for label in range(2)],
            }
    return means


def score(data, fit_output, output, device):
    config, rows = read_rows(data, "score")
    seeds, budgets, batch_size = config["draw_seeds"], config["calibration_budget_batches"], config["batch_size"]
    fit_file = fit_output / RECEIPT
    receipt = json.loads(fit_file.read_text(encoding="utf-8"))
    for key, digest in (("protocol_sha256", PROTOCOL_SHA256), ("checkpoint_sha256", config["source_checkpoint_sha256"]),
                        ("fit_manifest_sha256", config["calibration_manifest_sha256"]), ("score_manifest_sha256", config["score_manifest_sha256"]),
                        ("calibration_draws_sha256", config["calibration_draws_sha256"])):
        if receipt[key] != digest:
            raise ValueError(f"Fit and score lock differ for {key}")
    for score_key, fit_key in (("id", "calibration_ids"), ("group", "calibration_groups"), ("date", "calibration_dates"),
                               ("raw_sha256", "calibration_raw_sha256")):
        if set(receipt[fit_key]).intersection(row[score_key] for row in rows):
            raise ValueError(f"Calibration and score intersect by {score_key}")
    buffer_path = fit_output / "bn_buffers.pt"
    if file_digest(buffer_path) != receipt["buffer_sha256"]:
        raise ValueError("Saved fitted buffers differ from the fit receipt")
    expected = {arm_name(seed, mode, budget) for seed in seeds for mode in INITIALIZATIONS for budget in budgets}
    patches = torch.load(buffer_path, map_location="cpu", weights_only=True)
    if set(patches) != expected or set(receipt["fitted_arms"]) != expected:
        raise ValueError("Missing or unexpected fitted conditions")
    class_indices = {label: i for i, label in enumerate(config["classes"])}
    y = np.asarray([class_indices[row["label"]] for row in rows], dtype=int)
    if Counter(y.tolist()) != {0: 644, 1: 827}:
        raise ValueError("External score class support differs from the locked release")

    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    log = output / "attempts.jsonl"
    with logged_attempt(log, "checkpoint", "source"):
        model = pilot.load_model(Path(__file__).with_name("checkpoint.pth"), device)
        anchor = pilot.bn_state(model)
        original = pilot.model_digest(model)
        if pilot.model_digest(model, exclude=anchor) != receipt["fixed_parameter_digest"]:
            raise ValueError("Fit and score used different frozen model parameters")
        for patch in patches.values():
            pilot.validate_patch(patch, anchor, "ema_all")
    with logged_attempt(log, "cohort", "score"):
        images = list(load_images(data, rows).values())
        boot = pilot.group_draws([dict(row, label=int(label)) for row, label in zip(rows, y)], 10000, 8142).astype(np.float32)
    all_predictions, vectors, scores, intervals = {}, {}, {}, {}
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "id", "group", "date", "label", "prediction", "logit_healthy", "logit_tungro"])
        for arm, patch in {"source_only": {}, **patches}.items():
            with logged_attempt(log, "score", arm):
                pilot.restore(model, anchor)
                pilot.restore(model, patch)
                frozen = pilot.model_digest(model)
                values = pilot.logits(model, images, batch_size, device)
                if pilot.model_digest(model) != frozen:
                    raise AssertionError(f"Scoring updated frozen state for {arm}")
                pred = values.argmax(1)
                all_predictions[arm] = pred
                scores[arm] = metrics(pilot.confusion(y, pred))
                evidence = np.eye(4, dtype=np.float32)[2 * y + pred]
                sims = pilot.macro_f1s((boot @ evidence).reshape(-1, 2, 2))
                vectors[arm] = np.r_[scores[arm]["macro_f1"], sims]
                intervals[arm] = pilot.interval(vectors[arm][0], sims)
                writer.writerows([arm, row["id"], row["group"], row["date"], int(label), int(prediction), *logits.tolist()]
                                 for row, label, prediction, logits in zip(rows, y, pred, values))
                handle.flush()
            print(f"Scored {arm} on {len(rows)} external groups", flush=True)
    pilot.restore(model, anchor)
    if pilot.model_digest(model) != original:
        raise AssertionError("Frozen source state changed during score")

    contrasts = {}
    for label, effects in contrasts_for(vectors, seeds, budgets).items():
        average = effects.mean(0)
        contrasts[label] = {**pilot.interval(average[0], average[1:]),
                            "draws": {str(seed): pilot.interval(row[0], row[1:]) for seed, row in zip(seeds, effects)}}

    def evaluate_subset(mask):
        by_arm = {arm: metrics(pilot.confusion(y[mask], pred[mask])) for arm, pred in all_predictions.items()}
        f1 = {name: row["macro_f1"] for name, row in by_arm.items()}
        return {"class_support": dict(Counter(config["classes"][label] for label in y[mask])),
                "condition_means": condition_means(by_arm, seeds, budgets), "arm_scores": by_arm,
                "contrasts": {name: float(values.mean()) for name, values in contrasts_for(f1, seeds, budgets).items()}}

    dates = np.asarray([row["date"] for row in rows])
    per_date = {day: evaluate_subset(dates == day) for day in sorted(set(dates))}
    leave_one_out = {day: evaluate_subset(dates != day) for day in per_date}
    report = {"role": "external_score", "protocol_sha256": PROTOCOL_SHA256, "fit_receipt_sha256": file_digest(fit_file),
              "score_manifest_sha256": config["score_manifest_sha256"], "n_groups": len(rows), "n_states": len(scores),
              "classes": config["classes"], "checkpoint_sha256": config["source_checkpoint_sha256"],
              "scores": {arm: {**entry, "macro_f1_ci95": intervals[arm]["ci95"]} for arm, entry in scores.items()},
              "condition_means": condition_means(scores, seeds, budgets), "paired_contrasts": contrasts,
              "primary_contrast": f"retain_minus_reset_{budgets[0]}", "per_date": per_date, "leave_one_date_out": leave_one_out,
              "environment": {**pilot.environment(device), "fixed_parameter_digest": receipt["fixed_parameter_digest"]},
              "seconds": time.perf_counter() - start}
    pilot.write_json(output / "summary.json", report)
    print(f"Verified external score output for {len(rows)} groups × {len(scores)} frozen states.", flush=True)
    print(json.dumps({"condition_means": report["condition_means"], "primary": contrasts[report["primary_contrast"]]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("fit", "score"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fit-output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Use a Kaggle GPU accelerator for the registered run")
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    if args.operation == "fit":
        fit(args.data, args.output, device)
    else:
        if args.fit_output is None:
            parser.error("Score requires the committed Fit output")
        score(args.data, args.fit_output, args.output, device)
