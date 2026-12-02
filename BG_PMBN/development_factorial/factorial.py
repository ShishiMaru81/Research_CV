"""Run the locked initialization diagnostic on the pilot development cohort."""

import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


BACKGROUNDS = ("white", "field")
PRIORS = ("matched", "shifted")
METHODS = ("ema_all_reset", "ema_all_retain", "ema_first_reset", "ema_first_retain",
           "pooled", "oracle", "weighted_same_support")
CELLS = tuple(product(BACKGROUNDS, PRIORS))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locate_development_input(input_root):
    blocked = {"score.csv", "pilot_score_bundle.json", "rice_bn_pilot_score.zip",
               "external_score.zip", "external_ema_fit_receipt.json"}
    files = [path for path in input_root.rglob("*") if path.is_file()]
    if any(file.name in blocked for file in files):
        raise ValueError("Remove held-out inputs from the development notebook")
    indices = [path for path in files if path.name == "pilot_fit_bundle.json"]
    if len(indices) != 1:
        raise ValueError("Attach the single extracted Rice BN Pilot Fit Inputs dataset")
    data = indices[0].parent
    if any(not path.is_relative_to(data) for path in files):
        raise ValueError("Mount only the locked pilot Fit dataset")
    return data


def arm_name(seed, background, prior, method):
    return f"{seed}_{background}_{prior}_{method}"


def contrast_vectors(vectors, seeds):
    by_draw = []
    for seed in seeds:
        cells = {(background, prior, method): vectors[arm_name(seed, background, prior, method)]
                 for (background, prior), method in product(CELLS, METHODS)}
        interactions = {
            method: (cells["field", "shifted", method] - cells["field", "matched", method]
                     - (cells["white", "shifted", method] - cells["white", "matched", method]))
            for method in METHODS
        }
        result = {f"interaction:{method}": value for method, value in interactions.items()}
        for scope in ("all", "first"):
            result[f"initialization_change_{scope}"] = (interactions[f"ema_{scope}_retain"]
                                                        - interactions[f"ema_{scope}_reset"])
        result["oracle_interaction_change"] = interactions["oracle"] - interactions["pooled"]
        for background, prior in CELLS:
            suffix = f"{background}:{prior}"
            for scope in ("all", "first"):
                result[f"initialization_gain_{scope}:{suffix}"] = (cells[background, prior, f"ema_{scope}_retain"]
                                                                   - cells[background, prior, f"ema_{scope}_reset"])
            result[f"oracle_gain:{suffix}"] = cells[background, prior, "oracle"] - cells[background, prior, "pooled"]
            for method in METHODS:
                result[f"{method}_vs_source:{suffix}"] = cells[background, prior, method] - vectors["source_only"]
        by_draw.append(result)
    return {name: np.stack([draw[name] for draw in by_draw]) for name in by_draw[0]}


def load_development_inputs(input_root, protocol):
    import dev_blend
    import dev_ema

    data = locate_development_input(input_root)
    for path, key in ((data / "pilot_fit_bundle.json", "fit_index_sha256"),
                      (data / "protocol.json", "pilot_protocol_sha256"),
                      (data / "development.csv", "development_sha256"),
                      (Path(dev_blend.__file__), "dev_blend_sha256"),
                      (Path(dev_ema.__file__), "dev_ema_sha256")):
        if digest(path) != protocol[key]:
            raise ValueError(f"Unexpected frozen input digest for {path.name}")
    index = json.loads((data / "pilot_fit_bundle.json").read_text(encoding="utf-8"))
    if index["role"] != "fit":
        raise ValueError("Expected the fit role")
    for name in ("pilot.py", "curate.py"):
        if digest(data / name) != index["files"][name]:
            raise ValueError(f"Unexpected pilot module digest for {name}")
    sys.path.insert(0, str(data))
    import pilot

    if Path(pilot.__file__).resolve().parent != data.resolve():
        raise ValueError("The loaded pilot module is outside the locked fit dataset")
    config, adaptation, development, donors, panels, labels = pilot.fit_inputs(data)
    for key in ("classes", "draw_seeds", "batch_size", "bootstrap_seed", "bootstrap_draws",
                "prior_healthy", "checkpoint_sha256"):
        if config[key] != protocol[key]:
            raise ValueError(f"Pilot and new protocol disagree on {key}")
    supports = Counter(int(row["label"]) for row in development)
    if [supports[0], supports[1]] != protocol["development_counts"]:
        raise ValueError("Development class support differs from the lock")
    adapt_donors = [row for row in donors if row["bank"] == "adapt"]
    return data, config, adaptation, development, adapt_donors, panels, labels


def fit_grid(model, data, anchor, panels, labels, donors, protocol, attempts, device):
    import pilot
    from dev_blend import logged_attempt
    from dev_ema import calibrate, verify_initialization_pair

    bn_layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, pilot.BN_TYPES)}
    if len(bn_layers) != protocol["all_bn_layers"] or any(
            layer.momentum != protocol["momentum"] or not layer.track_running_stats for layer in bn_layers.values()):
        raise ValueError("The runtime BatchNorm layers differ from the locked scope or EMA rule")
    scopes = {"all": tuple(bn_layers), "first": ("bn1",)}
    priors = {level: pilot.priors(protocol["prior_healthy"][level]) for level in PRIORS}
    probes, pairs, calibration = {}, {}, {}
    states = {"source_only": {}}
    size = protocol["batch_size"]
    for seed in protocol["draw_seeds"]:
        with logged_attempt(attempts, "calibration_inputs", str(seed)):
            panel = panels[str(seed)]
            support = sorted(set(panel["matched"]) | set(panel["shifted"]))
            support_labels = [labels[image] for image in support]
            support_counts = [support_labels.count(label) for label in range(2)]
            overlap = len(set(panel["matched"]) & set(panel["shifted"]))
            if support_counts != protocol["calibration_union_counts"] or overlap != protocol["calibration_prior_overlap"]:
                raise ValueError(f"The foreground overlap differs from the lock for draw {seed}")
            views, assignments = pilot.fit_views(data, panel, donors, seed)
            if set(assignments) != set(support) or any(set(views[view]) != set(support) for view in BACKGROUNDS):
                raise ValueError(f"Foreground or donor coverage differs across backgrounds for draw {seed}")
            positions = {image: ix for ix, image in enumerate(support)}
            calibration[str(seed)] = {"panels": panel, "support": support, "donor_assignments": assignments,
                                      "counts": {}, "batch_counts": {}, "overlap": overlap}
            for level, ids in panel.items():
                y = [labels[image] for image in ids]
                counts = [y.count(label) for label in range(2)]
                if counts != protocol["calibration_counts"][level]:
                    raise ValueError(f"Wrong calibration class support for {seed} {level}")
                calibration[str(seed)]["counts"][level] = counts
                calibration[str(seed)]["batch_counts"][level] = [
                    [y[start:start + size].count(label) for label in range(2)] for start in range(0, len(y), size)
                ]
        for background in BACKGROUNDS:
            images = views[background]
            with logged_attempt(attempts, "first_bn_inputs", f"{seed}_{background}"):
                first, second = pilot.first_input_moments(model, [images[image] for image in support], size, device)
                probes[f"{seed}_{background}"] = {"first": first, "second": second}
            for level in PRIORS:
                ids = panel[level]
                with logged_attempt(attempts, "prepare_batches", f"{seed}_{background}_{level}"):
                    batches = list(pilot.batches([images[image] for image in ids], size, device))
                    if [len(batch) for batch in batches] != [size] * protocol["batches_per_draw"]:
                        raise AssertionError(f"Unexpected batch partition in {seed} {background} {level}")
                for scope, names in scopes.items():
                    keys = {f"{name}.{field}" for name in names for field in
                            ("running_mean", "running_var", "num_batches_tracked")}
                    for initialization in ("reset", "retain"):
                        arm = arm_name(seed, background, level, f"ema_{scope}_{initialization}")
                        with logged_attempt(attempts, "fit", arm):
                            pilot.restore(model, anchor)
                            if calibrate(model, batches, names, initialization) != (len(batches), len(ids)):
                                raise AssertionError(f"Incomplete EMA fit for {arm}")
                            fitted = pilot.bn_state(model)
                            if any(not torch.equal(fitted[key], anchor[key]) for key in fitted.keys() - keys):
                                raise AssertionError(f"An unregistered buffer changed for {arm}")
                            patch = {key: fitted[key] for key in anchor if key in keys}
                            pilot.validate_patch(patch, anchor, f"ema_{scope}")
                            states[arm] = patch
                    pair = arm_name(seed, background, level, f"ema_{scope}")
                    with logged_attempt(attempts, "paired_recurrence", pair):
                        pairs[pair] = verify_initialization_pair(anchor, states[f"{pair}_reset"],
                                                                 states[f"{pair}_retain"], names, len(batches),
                                                                 protocol["momentum"], protocol["scaled_recurrence_tolerance"])
                offsets = [positions[image] for image in ids]
                subset_labels = [labels[image] for image in ids]
                moment_inputs = {
                    "pooled": (first[offsets], second[offsets], None, None),
                    "oracle": (first[offsets], second[offsets], subset_labels, priors["matched"]),
                    "weighted_same_support": (first, second, support_labels, priors[level]),
                }
                for method, inputs in moment_inputs.items():
                    arm = arm_name(seed, background, level, method)
                    with logged_attempt(attempts, "fit", arm):
                        mean, var = pilot.pooled_moments(*inputs)
                        patch = {"bn1.running_mean": mean.float(), "bn1.running_var": var.float()}
                        pilot.validate_patch(patch, anchor, method)
                        states[arm] = patch
            print(f"Fitted {seed} {background}: two priors and seven normalization methods.", flush=True)
    return states, probes, pairs, calibration


def score_grid(model, data, development, anchor, states, protocol, output, attempts, device):
    import pilot
    from dev_blend import logged_attempt

    with logged_attempt(attempts, "cohort", "development"):
        images = [pilot.load_rgb(data / "raw" / f"{row['id']}.png") for row in development]
        y = np.asarray([int(row["label"]) for row in development], dtype=int)
        boot = pilot.group_draws(development, protocol["bootstrap_draws"], protocol["bootstrap_seed"])
    scores, vectors = {}, {}
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "id", "group", "label", "prediction", "logit_healthy", "logit_tungro"])
        for arm, patch in states.items():
            with logged_attempt(attempts, "score", arm):
                pilot.restore(model, anchor)
                pilot.restore(model, patch)
                before = pilot.model_digest(model)
                logits = pilot.logits(model, images, protocol["batch_size"], device)
                if pilot.model_digest(model) != before:
                    raise AssertionError(f"Scoring changed the frozen state for {arm}")
                pred = logits.argmax(1)
                matrix = pilot.confusion(y, pred)
                indicators = np.eye(4, dtype=np.int16)[2 * y + pred]
                samples = pilot.macro_f1s((boot @ indicators).reshape(-1, 2, 2))
                point = float(pilot.macro_f1s(matrix))
                vectors[arm] = np.r_[point, samples]
                scores[arm] = {"macro_f1": pilot.interval(point, samples), "confusion": matrix.tolist(),
                               "recall": (np.diag(matrix) / matrix.sum(1)).tolist()}
                writer.writerows([arm, row["id"], row["group"], int(label), int(prediction), *values.tolist()]
                                 for row, label, prediction, values in zip(development, y, pred, logits))
                stream.flush()
    return scores, vectors


def run(input_root, protocol_path, output, device):
    from dev_blend import logged_attempt

    start = time.perf_counter()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    attempts = output / "attempts.jsonl"
    (output / "protocol.json").write_bytes(protocol_path.read_bytes())
    for source in (Path(__file__), Path(sys.modules["dev_blend"].__file__)):
        (output / source.name).write_bytes(source.read_bytes())
    with logged_attempt(attempts, "inputs", "locked_fit_bundle"):
        if (tuple(protocol["methods"]) != METHODS or tuple(protocol["backgrounds"]) != BACKGROUNDS
                or tuple(protocol["prior_levels"]) != PRIORS):
            raise ValueError("The runner does not match the locked design")
        data, config, adaptation, development, donors, panels, labels = load_development_inputs(input_root, protocol)
        import pilot
    with logged_attempt(attempts, "checkpoint", "source"):
        model = pilot.load_model(data / "checkpoint.pth", device)
        anchor = pilot.bn_state(model)
        frozen_digest = pilot.model_digest(model, exclude=anchor)
        if frozen_digest != protocol["fixed_parameter_digest"]:
            raise ValueError("The frozen model parameter digest differs from the lock")
        original = pilot.model_digest(model)
    states, probes, recurrence, calibration = fit_grid(model, data, anchor, panels, labels, donors,
                                                       protocol, attempts, device)
    with logged_attempt(attempts, "freeze", "fitted_grid"):
        pilot.restore(model, anchor)
        expected = {arm_name(seed, background, level, method)
                    for seed, (background, level), method in product(protocol["draw_seeds"], CELLS, METHODS)}
        if set(states) != expected | {"source_only"} or len(expected) != protocol["expected_fitted_states"]:
            raise ValueError("Missing or unexpected fitted states")
        if pilot.model_digest(model) != original:
            raise AssertionError("Calibration modified the checkpoint outside its fitted BN buffers")
        buffer_file = output / "bn_buffers.pt"
        torch.save({"anchor": anchor, "states": states, "first_input_moments": probes}, buffer_file)
    scores, vectors = score_grid(model, data, development, anchor, states, protocol, output, attempts, device)
    with logged_attempt(attempts, "analysis", "factorial"):
        pilot.restore(model, anchor)
        if pilot.model_digest(model) != original:
            raise AssertionError("The frozen checkpoint changed during evaluation")
        seeds = protocol["draw_seeds"]
        contrasts = {}
        for label, outcomes in contrast_vectors(vectors, seeds).items():
            center = outcomes.mean(0)
            contrasts[label] = {**pilot.interval(center[0], center[1:]),
                                "draws": {str(seed): pilot.interval(draw[0], draw[1:])
                                          for seed, draw in zip(seeds, outcomes)}}
        cells = {}
        for (background, prior), method in product(CELLS, METHODS):
            selected = [scores[arm_name(seed, background, prior, method)] for seed in seeds]
            cells[f"{background}:{prior}:{method}"] = {
                "macro_f1": float(np.mean([entry["macro_f1"]["estimate"] for entry in selected])),
                "recall": np.mean([entry["recall"] for entry in selected], axis=0).tolist(),
            }
        summary = {
            "role": "development", "classes": protocol["classes"], "n_groups": len(development),
            "n_states": len(scores), "method_cell_means": cells, "scores": scores, "contrasts": contrasts,
            "primary_contrast": protocol["primary_contrast"], "calibration": calibration, "recurrence": recurrence,
            "group_ids": {"adapt": [row["group"] for row in adaptation],
                          "development": [row["group"] for row in development],
                          "adapt_donors": [row["group"] for row in donors]},
            "environment": {**pilot.environment(device), "fixed_parameter_digest": frozen_digest},
            "fit_mount": data.relative_to(input_root).as_posix(), "fit_index_sha256": protocol["fit_index_sha256"],
            "protocol_sha256": digest(protocol_path), "pilot_protocol_sha256": protocol["pilot_protocol_sha256"],
            "checkpoint_sha256": config["checkpoint_sha256"], "development_sha256": protocol["development_sha256"],
            "runner_sha256": digest(Path(__file__)), "buffer_sha256": digest(buffer_file),
            "seconds": time.perf_counter() - start,
        }
        pilot.write_json(output / "summary.json", summary)
    print(f"Scored {len(development)} development groups with {len(scores)} frozen states.", flush=True)
    print("Primary initialization effect on interaction:", contrasts[protocol["primary_contrast"]], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Use a Kaggle GPU accelerator for the registered run")
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.input, args.protocol, args.output, torch.device("cuda:0"))


if __name__ == "__main__":
    main()
