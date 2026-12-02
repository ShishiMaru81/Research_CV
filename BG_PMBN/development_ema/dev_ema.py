"""Development-only paired comparison of AdaBN buffer initialization and scope."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from dev_blend import file_digest, find_fit_bundle, logged_attempt


@torch.no_grad()
def calibrate(model, batches, names, initialization):
    if initialization not in ("reset", "retain") or not names:
        raise ValueError("Provide a registered initialization and at least one BatchNorm layer")
    modules = dict(model.named_modules())
    layers = [modules[name] for name in names]
    model.eval()
    n_batches, n_images = 0, 0
    try:
        for layer in layers:
            if initialization == "reset":
                layer.reset_running_stats()
            layer.train()
        for batch in batches:
            model(batch)
            n_batches += 1
            n_images += len(batch)
        if not n_images:
            raise ValueError("The calibration draw is empty")
    finally:
        model.eval()
    return n_batches, n_images


def verify_initialization_pair(anchor, reset, retain, names, n_batches, momentum, tolerance=1e-5):
    initial_fraction = (1 - momentum) ** n_batches
    residuals = {field: {"max_abs": 0.0, "max_scaled": 0.0} for field in ("running_mean", "running_var")}
    for name in names:
        count_key = f"{name}.num_batches_tracked"
        if reset[count_key].item() != n_batches or retain[count_key].item() != anchor[count_key].item() + n_batches:
            raise AssertionError(f"Unexpected update count in {name}")
        for field, default in (("running_mean", 0.0), ("running_var", 1.0)):
            key = f"{name}.{field}"
            source, a, b = (state[key].double() for state in (anchor, reset, retain))
            expected = initial_fraction * (source - default)
            error = (b - a - expected).abs()
            scale = torch.stack((source.abs(), a.abs(), b.abs())).amax(0).clamp_min(1.0)
            residuals[field]["max_abs"] = max(residuals[field]["max_abs"], float(error.max()))
            residuals[field]["max_scaled"] = max(residuals[field]["max_scaled"], float((error / scale).max()))
    if any(entry["max_scaled"] > tolerance for entry in residuals.values()):
        raise AssertionError(f"EMA recurrence differs beyond the FP32 tolerance: {residuals}")
    return {"initial_fraction": initial_fraction, "target_fraction": 1 - initial_fraction,
            "residuals": residuals}


def run(input_root, protocol_path, output, device):
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    data = find_fit_bundle(input_root)
    index_path = data / "pilot_fit_bundle.json"
    for path, expected in ((index_path, protocol["fit_index_sha256"]),
                           (data / "protocol.json", protocol["pilot_protocol_sha256"]),
                           (data / "development.csv", protocol["development_sha256"]),
                           (Path(__file__).with_name("dev_blend.py"), protocol["development_helper_sha256"])):
        if file_digest(path) != expected:
            raise ValueError(f"Unexpected release revision for {path.name}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for name in ("pilot.py", "curate.py"):
        if file_digest(data / name) != index["files"][name]:
            raise ValueError(f"Unexpected runtime revision for {name}")
    sys.path.insert(0, str(data))
    import pilot

    config, adaptation, development, _, panels, labels = pilot.fit_inputs(data)
    seeds, batch_size, momentum = protocol["draw_seeds"], protocol["batch_size"], protocol["momentum"]
    supports = Counter(int(row["label"]) for row in development)
    if (seeds != config["draw_seeds"] or batch_size != config["batch_size"] or
            [supports[label] for label in range(2)] != protocol["development_counts"] or
            config["checkpoint_sha256"] != protocol["checkpoint_sha256"]):
        raise ValueError("The checkpoint, draws, or development data differ from the EMA protocol")

    output.mkdir(parents=True, exist_ok=False)
    attempts = output / "attempts.jsonl"
    (output / "protocol.json").write_bytes(protocol_path.read_bytes())
    (output / "dev_ema.py").write_bytes(Path(__file__).read_bytes())
    started = time.perf_counter()
    with logged_attempt(attempts, "checkpoint", "source"):
        model = pilot.load_model(data / "checkpoint.pth", device)
        anchor = pilot.bn_state(model)
        fixed = pilot.model_digest(model, exclude=anchor)
        original = pilot.model_digest(model)
        bn = {name: layer for name, layer in model.named_modules() if isinstance(layer, pilot.BN_TYPES)}
        if any(layer.momentum != momentum or not layer.track_running_stats for layer in bn.values()):
            raise ValueError("The checkpoint runtime differs from the registered BatchNorm update rule")
    scopes = {"first": ("bn1",), "all": tuple(bn)}
    initializations = protocol["initializations"]
    if list(scopes) != protocol["scopes"] or initializations != ["reset", "retain"]:
        raise ValueError("The fitted grid differs from the registered scopes and initializations")
    states = {"source_only": {}}
    calibration, recurrence = {}, {}
    group_by_id = {row["id"]: row["group"] for row in adaptation}
    for seed in seeds:
        with logged_attempt(attempts, "calibration_inputs", str(seed)):
            ids = panels[str(seed)]["shifted"]
            counts = Counter(labels[image] for image in ids)
            if [counts[0], counts[1]] != protocol["calibration_counts"]:
                raise ValueError(f"Unexpected adaptation class support in draw {seed}")
            inputs = [pilot.load_rgb(data / "raw" / f"{image}.png") for image in ids]
            batches = list(pilot.batches(inputs, batch_size, device))
            if [len(batch) for batch in batches] != [batch_size] * protocol["batches_per_draw"]:
                raise ValueError(f"Unexpected batch sizes in draw {seed}")
            calibration[str(seed)] = {"batch_ids": [ids[i:i + batch_size] for i in range(0, len(ids), batch_size)],
                                      "groups": [group_by_id[image] for image in ids],
                                      "counts": [counts[0], counts[1]]}
        for scope, names in scopes.items():
            keys = [f"{name}.{field}" for name in names for field in
                    ("running_mean", "running_var", "num_batches_tracked")]
            for initialization in initializations:
                arm = f"{seed}_{scope}_{initialization}"
                with logged_attempt(attempts, "calibration", arm):
                    pilot.restore(model, anchor)
                    n_batches, n_images = calibrate(model, batches, names, initialization)
                    if n_images != len(ids) or n_batches != protocol["batches_per_draw"]:
                        raise AssertionError(f"Incomplete calibration for {arm}")
                    fitted = pilot.bn_state(model)
                    for key in fitted.keys() - set(keys):
                        if not torch.equal(fitted[key], anchor[key]):
                            raise AssertionError(f"Unexpected update outside {scope} scope in {key}")
                    patch = {key: fitted[key] for key in keys}
                    pilot.validate_patch(patch, anchor, f"ema_{scope}")
                    states[arm] = patch
            pair = f"{seed}_{scope}"
            with logged_attempt(attempts, "paired_recurrence", pair):
                recurrence[pair] = verify_initialization_pair(anchor, states[f"{pair}_reset"],
                                                               states[f"{pair}_retain"], names, len(batches), momentum,
                                                               protocol["scaled_recurrence_tolerance"])
        print(f"Completed reset and source-initialized calibration in draw {seed}", flush=True)
    pilot.restore(model, anchor)
    if pilot.model_digest(model) != original:
        raise AssertionError("Calibration changed the frozen checkpoint outside its selected buffers")
    buffer_path = output / "bn_buffers.pt"
    torch.save({"anchor": anchor, "states": states}, buffer_path)

    with logged_attempt(attempts, "cohort", "development"):
        images = [pilot.load_rgb(data / "raw" / f"{row['id']}.png") for row in development]
        y = np.asarray([int(row["label"]) for row in development], dtype=int)
        draws = pilot.group_draws(development, config["bootstrap_draws"], config["bootstrap_seed"])
    scores, vectors = {}, {}
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "id", "group", "label", "prediction", "logit_healthy", "logit_tungro"])
        for arm, patch in states.items():
            with logged_attempt(attempts, "score", arm):
                pilot.restore(model, anchor)
                pilot.restore(model, patch)
                locked = pilot.model_digest(model)
                values = pilot.logits(model, images, batch_size, device)
                if pilot.model_digest(model) != locked:
                    raise AssertionError(f"Frozen inference changed model state in {arm}")
                preds = values.argmax(1)
                confusion = pilot.confusion(y, preds)
                evidence = np.eye(4, dtype=np.int16)[2 * y + preds]
                point = float(pilot.macro_f1s(confusion))
                samples = pilot.macro_f1s((draws @ evidence).reshape(-1, 2, 2))
                vectors[arm] = np.r_[point, samples]
                scores[arm] = {"macro_f1": pilot.interval(point, samples), "confusion": confusion.tolist(),
                               "recall": (np.diag(confusion) / confusion.sum(1)).tolist()}
                for row, label, pred, logits in zip(development, y, preds, values):
                    writer.writerow([arm, row["id"], row["group"], label, pred, *logits.tolist()])
                handle.flush()
    pilot.restore(model, anchor)
    if pilot.model_digest(model) != original:
        raise AssertionError("Scoring changed the frozen checkpoint")

    means, per_draw = {}, {}
    for scope in scopes:
        for initialization in initializations:
            label = f"{scope}_{initialization}"
            arms = [f"{seed}_{label}" for seed in seeds]
            means[label] = {"macro_f1": float(np.mean([vectors[arm][0] for arm in arms])),
                            "recall": np.mean([scores[arm]["recall"] for arm in arms], axis=0).tolist()}
            per_draw[f"{label}_vs_source"] = np.stack([vectors[arm] - vectors["source_only"] for arm in arms])
        per_draw[f"{scope}_retain_vs_reset"] = per_draw[f"{scope}_retain_vs_source"] - per_draw[f"{scope}_reset_vs_source"]
    per_draw["scope_interaction"] = per_draw["all_retain_vs_reset"] - per_draw["first_retain_vs_reset"]
    contrasts = {}
    for name, differences in per_draw.items():
        average = differences.mean(0)
        contrasts[name] = {**pilot.interval(average[0], average[1:]),
                           "draws": {str(seed): pilot.interval(values[0], values[1:])
                                     for seed, values in zip(seeds, differences)}}
    summary = {"role": "development", "classes": list(pilot.CLASSES), "n_images": len(y),
               "n_groups": len({row["group"] for row in development}), "n_states": len(states),
               "layer_counts": {key: len(layers) for key, layers in scopes.items()},
               "calibration": calibration, "recurrence": recurrence, "scores": scores,
               "mean_scores": means, "paired_contrasts": contrasts, "primary_contrast": protocol["primary_contrast"],
               "environment": {**pilot.environment(device), "fixed_parameter_digest": fixed},
               "fit_index_sha256": file_digest(index_path), "development_sha256": file_digest(data / "development.csv"),
               "checkpoint_sha256": config["checkpoint_sha256"], "protocol_sha256": file_digest(protocol_path),
               "runner_sha256": file_digest(Path(__file__)), "buffers_sha256": file_digest(buffer_path),
               "seconds": time.perf_counter() - started}
    pilot.write_json(output / "summary.json", summary)
    print(f"Development EMA diagnostic scored {summary['n_images']} images with {len(states)} frozen states.", flush=True)
    print(json.dumps({"source_only": scores["source_only"], "mean_scores": means,
                      "contrasts": {k: v["estimate"] for k, v in contrasts.items()}}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Set the Kaggle accelerator to GPU for the registered run")
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.input, args.protocol, args.output, torch.device("cuda:0"))


if __name__ == "__main__":
    main()
