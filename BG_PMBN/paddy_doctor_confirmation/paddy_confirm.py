"""Fit and score the locked Paddy Doctor contrast in separate jobs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import shutil
import time

import cv2
import numpy as np
import torch

from deep_bn import blend_layer, input_moments
from dev_blend import file_digest, logged_attempt
from dev_ema import calibrate
import pilot


RECEIPT = "paddy_fit_receipt.json"
IDENTITY_FIELDS = ("id", "group", "cultivar", "raw_sha256", "pixel_sha256")


def read_bundle(data, role, expected_digest):
    other = "score" if role == "calibration" else "calibration"
    if any((data / name).exists() for name in (f"{other}.csv", f"paddy_{other}_bundle.json")):
        raise ValueError(f"Found {other} inputs in the {role} bundle")
    if not (data / f"paddy_{role}_bundle.json").is_file():
        raise ValueError(f"Missing {role} marker")
    locked = data / "protocol.json"
    if file_digest(locked) != expected_digest:
        raise ValueError("Wrong registered experiment protocol")
    protocol = json.loads(locked.read_bytes())
    manifest = data / f"{role}.csv"
    if file_digest(manifest) != protocol[f"{role}_manifest_sha256"]:
        raise ValueError(f"Unexpected {role} manifest")
    fields = [*IDENTITY_FIELDS] + (["label"] if role == "score" else [])
    with manifest.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected {role} manifest columns")
        rows = list(reader)
    if len(rows) != protocol[f"{role}_groups"] or not all(re.fullmatch("[0-9a-f]{20}", row["id"]) for row in rows):
        raise ValueError(f"Inconsistent {role} image count or identity")
    for key in ("id", "group", "raw_sha256", "pixel_sha256"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"Repeated {key} in the {role} cohort")
    if {path.name for path in (data / "images").iterdir()} != {f"{row['id']}.jpg" for row in rows}:
        raise ValueError(f"Unexpected {role} archive image membership")
    if role == "score" and Counter(row["label"] for row in rows) != protocol["score_support"]:
        raise ValueError("Unexpected held-out class support")
    return protocol, rows


def load_images(data, rows):
    images = {}
    for row in rows:
        path = data / "images" / f"{row['id']}.jpg"
        if file_digest(path) != row["raw_sha256"]:
            raise ValueError(f"Input bytes changed at {row['id']}")
        images[row["id"]] = cv2.resize(pilot.load_rgb(path), (pilot.SIZE, pilot.SIZE))
    return images


def identity_sets(rows):
    return {key: sorted({row[key] for row in rows}) for key in IDENTITY_FIELDS}


def load_model(runtime, protocol, device):
    model = pilot.load_model(runtime / "checkpoint.pth", device)
    anchor = pilot.bn_state(model)
    fixed = pilot.model_digest(model, exclude=anchor)
    if fixed != protocol["fixed_parameter_digest"]:
        raise ValueError("Frozen model digest differs from development")
    return model, anchor


def fit(data, runtime, output, expected, device):
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    attempts = output / "attempts.jsonl"
    with logged_attempt(attempts, "inputs", "calibration"):
        protocol, rows = read_bundle(data, "calibration", expected)
        plan_path = data / "draws.json"
        if file_digest(plan_path) != protocol["draws_sha256"]:
            raise ValueError("Calibration draw identity changed")
        plan = json.loads(plan_path.read_bytes())
        groups = {row["id"] for row in rows}
        used = set()
        for seed in protocol["calibration_seeds"]:
            blocks = plan[str(seed)]
            flat = sum(blocks, [])
            if [len(batch) for batch in blocks] != [protocol["batch_size"]] * 3 or len(set(flat)) != len(flat):
                raise ValueError("Duplicate or incomplete calibration draw")
            if protocol["disjoint_draws"] and used.intersection(flat):
                raise ValueError("Registered disjoint draws were mixed")
            used.update(flat)
        if set(plan) != set(map(str, protocol["calibration_seeds"])) or used != groups:
            raise ValueError("Unexpected calibration plan membership")
        images = load_images(data, rows)
    with logged_attempt(attempts, "checkpoint", "source"):
        model, anchor = load_model(runtime, protocol, device)
        original = pilot.model_digest(model)
        bn = {name: layer for name, layer in model.named_modules() if isinstance(layer, pilot.BN_TYPES)}
        if len(bn) != 53 or any(layer.momentum != protocol["ema_momentum"] for layer in bn.values()):
            raise ValueError("Unexpected source model BatchNorm configuration")
    states, probes = {}, {}
    layer = protocol["deeper_layer"]
    for seed in protocol["calibration_seeds"]:
        batches = [pilot.image_tensor([images[key] for key in ids], device) for ids in plan[str(seed)]]
        with logged_attempt(attempts, "fit", f"{seed}_deep_pooled"):
            moments = input_moments(model, layer, batches)
            probes[str(seed)] = moments
            states[f"{seed}_deep_pooled"] = blend_layer(anchor, layer, pilot.pooled_moments(*moments), protocol["target_blend"])
            if pilot.model_digest(model) != original:
                raise RuntimeError("Pooled fitting changed the source model")
        with logged_attempt(attempts, "fit", f"{seed}_ema_retain"):
            if calibrate(model, batches, tuple(bn), "retain") != (3, 96):
                raise ValueError("Incomplete EMA calibration")
            patch = pilot.bn_state(model)
            pilot.validate_patch(patch, anchor, "ema_all")
            states[f"{seed}_ema_retain"] = patch
            pilot.restore(model, anchor)
            if pilot.model_digest(model) != original:
                raise RuntimeError("EMA fitting changed non-BN state")
        print(f"Fitted both methods on draw {seed} with 96 calibration images.", flush=True)
    with logged_attempt(attempts, "freeze", "fit_receipt"):
        buffers = output / "bn_buffers.pt"
        torch.save({"anchor": anchor, "states": states, "input_moments": probes}, buffers)
        shutil.copytree(runtime, output / "runtime", ignore=shutil.ignore_patterns("__pycache__"))
        info = {"protocol_sha256": expected, "fit_manifest_sha256": protocol["calibration_manifest_sha256"],
                "score_manifest_sha256": protocol["score_manifest_sha256"], "buffer_sha256": file_digest(buffers),
                "checkpoint_sha256": protocol["checkpoint_sha256"], "fit_identities": identity_sets(rows),
                "fitted_states": sorted(states), "seconds": time.perf_counter() - started,
                "environment": {**pilot.environment(device), "fixed_parameter_digest": protocol["fixed_parameter_digest"]}}
        pilot.write_json(output / RECEIPT, info)


def describe_scores(y, predictions):
    result = {}
    for arm, pred in predictions.items():
        matrix = pilot.confusion(y, pred)
        result[arm] = {"macro_f1": float(pilot.macro_f1s(matrix)),
                       "recall": (np.diag(matrix) / matrix.sum(1)).tolist(), "confusion": matrix.tolist()}
    return result


def contrasts(vectors, seeds):
    pooled = np.stack([vectors[f"{seed}_deep_pooled"] for seed in seeds])
    ema = np.stack([vectors[f"{seed}_ema_retain"] for seed in seeds])
    source = vectors["source_only"]
    return {"deep_pooled_vs_source": pooled - source,
            "deep_pooled_vs_ema": pooled - ema, "ema_vs_source": ema - source}


def score(data, fit_output, output, expected, device):
    begin = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    attempts = output / "attempts.jsonl"
    with logged_attempt(attempts, "inputs", "score"):
        protocol, rows = read_bundle(data, "score", expected)
        receipt = json.loads((fit_output / RECEIPT).read_bytes())
        if (receipt["protocol_sha256"] != expected or receipt["score_manifest_sha256"] != protocol["score_manifest_sha256"]
                or receipt["fit_manifest_sha256"] != protocol["calibration_manifest_sha256"]
                or receipt["checkpoint_sha256"] != protocol["checkpoint_sha256"]):
            raise ValueError("The committed fit output does not match the score protocol")
        for key, values in identity_sets(rows).items():
            if set(values).intersection(receipt["fit_identities"][key]):
                raise ValueError(f"Fit and score share {key} values")
        images_by_id = load_images(data, rows)
        images = [images_by_id[row["id"]] for row in rows]
        y = np.array([protocol["classes"].index(row["label"]) for row in rows], dtype=int)
        metadata = [dict(row, label=label) for row, label in zip(rows, y)]
        resamples = pilot.group_draws(metadata, protocol["bootstrap_draws"], protocol["bootstrap_seed"]).astype(np.float32)
    with logged_attempt(attempts, "checkpoint", "source"):
        model, anchor = load_model(fit_output / "runtime", protocol, device)
        buffer_file = fit_output / "bn_buffers.pt"
        if file_digest(buffer_file) != receipt["buffer_sha256"]:
            raise ValueError("Frozen fitted buffer digest differs")
        saved = torch.load(buffer_file, map_location="cpu", weights_only=True)
        if saved["anchor"].keys() != anchor.keys() or any(not torch.equal(saved["anchor"][k], anchor[k]) for k in anchor):
            raise ValueError("The source BatchNorm buffers differ")
        fitted = {f"{seed}_{method}" for seed in protocol["calibration_seeds"] for method in ("deep_pooled", "ema_retain")}
        if fitted != set(saved["states"]) or fitted != set(receipt["fitted_states"]):
            raise ValueError("Incomplete frozen method grid")
    states = {"source_only": {}, **saved["states"]}
    predictions = {}
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "id", "group", "cultivar", "label", "prediction", "logit_healthy", "logit_tungro"])
        for arm, patch in states.items():
            with logged_attempt(attempts, "score", arm):
                pilot.restore(model, anchor)
                pilot.restore(model, patch)
                locked = pilot.model_digest(model)
                values = pilot.logits(model, images, protocol["batch_size"], device)
                if pilot.model_digest(model) != locked:
                    raise RuntimeError("Evaluation updated model state")
                pred = values.argmax(1)
                predictions[arm] = pred
                writer.writerows([arm, row["id"], row["group"], row["cultivar"], int(label), int(guess), *value.tolist()]
                                 for row, label, guess, value in zip(rows, y, pred, values))
                stream.flush()
            print(f"Scored {arm} on {len(rows)} held-out groups.", flush=True)
    with logged_attempt(attempts, "analysis", "paired_bootstrap"):
        metrics = describe_scores(y, predictions)
        vectors = {}
        for arm, pred in predictions.items():
            evidence = np.eye(4, dtype=np.float32)[2 * y + pred]
            sampled = (resamples @ evidence).astype(np.int64).reshape(-1, 2, 2)
            vectors[arm] = np.r_[metrics[arm]["macro_f1"], pilot.macro_f1s(sampled)]
            metrics[arm]["macro_f1_ci95"] = pilot.interval(vectors[arm][0], vectors[arm][1:])["ci95"]
        seeds = protocol["calibration_seeds"]
        intervals = {}
        for key, effects in contrasts(vectors, seeds).items():
            mean = effects.mean(0)
            intervals[key] = {**pilot.interval(mean[0], mean[1:]),
                              "draws": {str(seed): pilot.interval(row[0], row[1:])
                                        for seed, row in zip(seeds, effects)}}
        conditions = {"source_only": metrics["source_only"]}
        for method in ("deep_pooled", "ema_retain"):
            selected = [metrics[f"{seed}_{method}"] for seed in seeds]
            conditions[method] = {"macro_f1": float(np.mean([r["macro_f1"] for r in selected])),
                                  "recall": np.mean([r["recall"] for r in selected], axis=0).tolist()}
        cultivar = np.array([row["cultivar"] for row in rows])
        panels = {}
        for name in sorted(set(cultivar)):
            mask = cultivar == name
            support = np.bincount(y[mask], minlength=2).tolist()
            panels[name] = {"class_support": support}
            if min(support):
                subset = describe_scores(y[mask], {arm: values[mask] for arm, values in predictions.items()})
                results = contrasts({arm: item["macro_f1"] for arm, item in subset.items()}, seeds)
                panels[name].update(scores=subset, contrasts={key: float(x.mean()) for key, x in results.items()})
        report = {"protocol_sha256": expected, "checkpoint_sha256": protocol["checkpoint_sha256"],
                  "fit_receipt_sha256": file_digest(fit_output / RECEIPT), "score_manifest_sha256": protocol["score_manifest_sha256"],
                  "groups": len(rows), "states": len(states), "support": protocol["score_support"], "scores": metrics,
                  "condition_means": conditions, "paired_contrasts": intervals, "per_cultivar": panels,
                  "primary_contrast": protocol["primary_contrast"], "seconds": time.perf_counter() - begin,
                  "environment": {**pilot.environment(device), "fixed_parameter_digest": protocol["fixed_parameter_digest"]}}
        pilot.write_json(output / "summary.json", report)
    print("Verified complete score grid.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("fit", "score"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fit-output", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Set Kaggle accelerator to GPU")
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    if args.operation == "fit":
        fit(args.data, Path(__file__).resolve().parent, args.output, args.protocol_sha256, device)
    else:
        if args.fit_output is None:
            parser.error("--fit-output is required for scoring")
        score(args.data, args.fit_output, args.output, args.protocol_sha256, device)
