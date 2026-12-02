"""Evaluate a fixed weight, development-only BatchNorm comparison."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


def blend_first_bn(source, target, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("The target blend must be between zero and one")
    mean_name, var_name = "bn1.running_mean", "bn1.running_var"
    source_mean, source_var = source[mean_name], source[var_name]
    if alpha == 0:
        return {mean_name: source_mean.clone(), var_name: source_var.clone()}
    target_mean, target_var = target
    if alpha == 1:
        return {mean_name: target_mean.to(source_mean.dtype), var_name: target_var.to(source_var.dtype)}
    displacement = target_mean - source_mean.double()
    mean = source_mean.double() + alpha * displacement
    # The mixture variance includes both within-domain and between-domain variation.
    variance = ((1 - alpha) * source_var.double() + alpha * target_var
                + alpha * (1 - alpha) * displacement.square()).clamp_min(1e-8)
    return {mean_name: mean.to(source_mean.dtype), var_name: variance.to(source_var.dtype)}


def find_fit_bundle(input_root):
    score_names = ("pilot_score_bundle.json", "rice_bn_pilot_score.zip", "score.csv")
    if any(next(input_root.rglob(name), None) is not None for name in score_names):
        raise ValueError("Remove the held-out Score input from the development notebook")
    indices = list(input_root.rglob("pilot_fit_bundle.json"))
    if len(indices) != 1:
        raise ValueError("Attach exactly one extracted Rice BN Pilot Fit Inputs dataset")
    return indices[0].parent


def passes_oracle_screen(oracle, pooled, source, minimum_gain):
    gains = np.asarray(oracle) - np.asarray(pooled)
    return bool(np.all(gains > 0) and gains.mean() >= minimum_gain and np.mean(oracle) > source)


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def logged_attempt(path, stage, arm):
    start = time.perf_counter()
    record = {"stage": stage, "id": arm, "status": "completed"}
    try:
        yield
    except Exception as error:
        record.update(status="failed", error=repr(error))
        raise
    finally:
        record["seconds"] = time.perf_counter() - start
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")


def run(input_root, protocol_path, output, device):
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    data = find_fit_bundle(input_root)
    index_path = data / "pilot_fit_bundle.json"
    for path, expected in ((index_path, protocol["fit_index_sha256"]),
                           (data / "protocol.json", protocol["pilot_protocol_sha256"]),
                           (data / "development.csv", protocol["development_sha256"])):
        if file_digest(path) != expected:
            raise ValueError(f"Unexpected release revision for {path.name}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for name in ("pilot.py", "curate.py"):
        if file_digest(data / name) != index["files"][name]:
            raise ValueError(f"Unexpected runtime revision for {name}")
    sys.path.insert(0, str(data))
    import pilot

    config, adaptation, development, _, panels, labels = pilot.fit_inputs(data)
    seeds = protocol["draw_seeds"]
    alphas = [alpha for alpha in protocol["target_blends"] if alpha > 0]
    dev_counts = Counter(int(row["label"]) for row in development)
    if (seeds != config["draw_seeds"] or
            [dev_counts[index] for index in range(2)] != protocol["development_counts"]):
        raise ValueError("Development data or draws differ from the protocol")
    if config["checkpoint_sha256"] != protocol["checkpoint_sha256"]:
        raise ValueError("The source checkpoint differs from the blend protocol")

    output.mkdir(parents=True, exist_ok=False)
    attempts = output / "attempts.jsonl"
    (output / "protocol.json").write_bytes(protocol_path.read_bytes())
    (output / "dev_blend.py").write_bytes(Path(__file__).read_bytes())
    started = time.perf_counter()
    with logged_attempt(attempts, "checkpoint", "source"):
        model = pilot.load_model(data / "checkpoint.pth", device)
        anchor = pilot.bn_state(model)
        fixed = pilot.model_digest(model, exclude=anchor)
        original = pilot.model_digest(model)
    batch_size = config["batch_size"]
    prior = pilot.priors(config["prior_healthy"]["matched"])
    states = {"source_only": {}}
    calibration = {}
    adapt_groups = {row["id"]: row["group"] for row in adaptation}
    for seed in seeds:
        with logged_attempt(attempts, "calibration", str(seed)):
            ids = panels[str(seed)]["shifted"]
            y = [labels[image] for image in ids]
            counts = [y.count(0), y.count(1)]
            if counts != protocol["calibration_counts"]:
                raise ValueError(f"Unexpected class support for draw {seed}")
            images = [pilot.load_rgb(data / "raw" / f"{image}.png") for image in ids]
            first, second = pilot.first_input_moments(model, images, batch_size, device)
            moments = {"pooled": pilot.pooled_moments(first, second),
                       "oracle": pilot.pooled_moments(first, second, y, prior)}
            calibration[str(seed)] = {"ids": ids, "groups": [adapt_groups[image] for image in ids],
                                      "counts": counts}
            for method, target in moments.items():
                for alpha in alphas:
                    patch = blend_first_bn(anchor, target, alpha)
                    pilot.validate_patch(patch, anchor, method)
                    states[f"{seed}_{method}_{alpha:g}"] = patch
        print(f"Fitted both estimators on draw {seed} with {len(ids)} raw images", flush=True)
    if pilot.model_digest(model) != original:
        raise AssertionError("Moment estimation changed the source model")

    with logged_attempt(attempts, "cohort", "development"):
        images = [pilot.load_rgb(data / "raw" / f"{row['id']}.png") for row in development]
        y = np.asarray([int(row["label"]) for row in development], dtype=int)
        draws = pilot.group_draws(development, config["bootstrap_draws"], config["bootstrap_seed"])
    scores, sampled = {}, {}
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["arm", "id", "group", "label", "prediction", "logit_healthy", "logit_tungro"])
        for arm, patch in states.items():
            with logged_attempt(attempts, "score", arm):
                pilot.restore(model, anchor)
                pilot.restore(model, patch)
                locked = pilot.model_digest(model)
                logits = pilot.logits(model, images, batch_size, device)
                if pilot.model_digest(model) != locked:
                    raise AssertionError(f"Model state changed while scoring {arm}")
                pred = logits.argmax(1)
                confusion = pilot.confusion(y, pred)
                evidence = np.eye(4, dtype=np.int16)[2 * y + pred]
                sampled[arm] = pilot.macro_f1s((draws @ evidence).reshape(-1, 2, 2))
                score = float(pilot.macro_f1s(confusion))
                scores[arm] = {"macro_f1": pilot.interval(score, sampled[arm]),
                               "confusion": confusion.tolist(),
                               "recall": (np.diag(confusion) / confusion.sum(1)).tolist()}
                for row, label, prediction, values in zip(development, y, pred, logits):
                    writer.writerow([arm, row["id"], row["group"], label, prediction, *values.tolist()])
                csv_file.flush()

    pilot.restore(model, anchor)
    if pilot.model_digest(model) != original:
        raise AssertionError("Scoring changed the source model outside the registered BN state")
    comparisons = {}
    baseline = scores["source_only"]["macro_f1"]["estimate"]
    for alpha in alphas:
        arms = {method: [f"{seed}_{method}_{alpha:g}" for seed in seeds] for method in ("pooled", "oracle")}
        points = {method: [scores[arm]["macro_f1"]["estimate"] for arm in names]
                  for method, names in arms.items()}
        means = {method: float(np.mean(values)) for method, values in points.items()}
        bootstraps = {method: np.mean([sampled[arm] for arm in names], axis=0) for method, names in arms.items()}
        recalls = {method: np.mean([scores[arm]["recall"] for arm in names], axis=0).tolist()
                   for method, names in arms.items()}
        gains = np.asarray(points["oracle"]) - points["pooled"]
        combined = {method: pilot.interval(means[method] - baseline, bootstraps[method] - sampled["source_only"])
                    for method in arms}
        nonzero_recall = all(min(scores[arm]["recall"]) > 0 for arm in arms["oracle"])
        comparisons[f"{alpha:g}"] = {"mean_macro_f1": means, "mean_recall": recalls,
                                       "vs_source": combined,
                                       "oracle_minus_pooled": pilot.interval(gains.mean(), bootstraps["oracle"] - bootstraps["pooled"]),
                                       "per_draw_oracle_minus_pooled": dict(zip(map(str, seeds), gains.tolist())),
                                       "passes_oracle_screen": nonzero_recall and passes_oracle_screen(
                                           points["oracle"], points["pooled"], baseline, protocol["minimum_oracle_gain"])}
    report = {"role": "development", "classes": list(pilot.CLASSES), "n_images": len(y),
              "n_groups": len({row["group"] for row in development}), "n_states": len(states),
              "development_sha256": file_digest(data / "development.csv"),
              "protocol_sha256": file_digest(protocol_path), "fit_index_sha256": file_digest(index_path),
              "runner_sha256": file_digest(Path(__file__)), "checkpoint_sha256": config["checkpoint_sha256"],
              "calibration": calibration, "reference_prior": prior, "scores": scores, "comparisons": comparisons,
              "environment": {**pilot.environment(device), "fixed_parameter_digest": fixed},
              "seconds": time.perf_counter() - started}
    pilot.write_json(output / "summary.json", report)
    print(f"Development-only comparison scored {report['n_images']} images with {report['n_states']} frozen states.", flush=True)
    print(json.dumps(comparisons, indent=2), flush=True)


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
