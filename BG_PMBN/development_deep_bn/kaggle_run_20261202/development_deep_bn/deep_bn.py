"""Compare pooled and oracle moments at two single BatchNorm layers."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from dev_blend import blend_first_bn, file_digest, logged_attempt, passes_oracle_screen


@torch.inference_mode()
def input_moments(model, layer_name, batches):
    layer = model.get_submodule(layer_name)
    if not isinstance(layer, nn.BatchNorm2d) or any(module.training for module in model.modules()):
        raise ValueError("Use a BatchNorm2d in the frozen evaluation model")
    chunks = []

    def capture(_layer, inputs):
        z = inputs[0].flatten(2)
        chunks.append((z.mean(2, dtype=torch.float64).cpu(),
                       z.square().mean(2, dtype=torch.float64).cpu()))

    handle = layer.register_forward_pre_hook(capture)
    try:
        for index, batch in enumerate(batches, start=1):
            model(batch)
            if len(chunks) != index or chunks[-1][0].shape[0] != len(batch):
                raise ValueError("Expected one activation per image at the selected layer")
    finally:
        handle.remove()
    if not chunks:
        raise ValueError("The calibration draw is empty")
    return tuple(torch.cat(parts) for parts in zip(*chunks))


def blend_layer(anchor, name, target, alpha):
    keys = {f"bn1.{field}": f"{name}.{field}" for field in ("running_mean", "running_var")}
    source = {alias: anchor[key] for alias, key in keys.items()}
    blend = blend_first_bn(source, target, alpha)
    return {keys[alias]: value for alias, value in blend.items()}


def fit_grid(model, data, panels, labels, protocol, attempts, device):
    import pilot
    from dev_ema import calibrate

    source = pilot.bn_state(model)
    frozen = pilot.model_digest(model)
    names = tuple(name for name, layer in model.named_modules() if isinstance(layer, pilot.BN_TYPES))
    if len(names) != protocol["all_bn_layers"] or any(
            model.get_submodule(name).momentum != protocol["momentum"] for name in names):
        raise ValueError("The runtime EMA layers disagree with the protocol")
    states, probes, calibration = {"source_only": {}}, {}, {}
    reference = pilot.priors(protocol["prior_healthy"]["matched"])
    batch_size = protocol["batch_size"]
    for seed in protocol["draw_seeds"]:
        with logged_attempt(attempts, "calibration", str(seed)):
            ids = panels[str(seed)][protocol["calibration_prior"]]
            y = [labels[image] for image in ids]
            counts = [y.count(label) for label in range(2)]
            if counts != protocol["calibration_counts"]:
                raise ValueError(f"Wrong calibration support for draw {seed}")
            images = [pilot.load_rgb(data / "raw" / f"{image}.png") for image in ids]
            batches = list(pilot.batches(images, batch_size, device))
            if [len(batch) for batch in batches] != [batch_size] * protocol["batches_per_draw"]:
                raise ValueError(f"Wrong batch partition in draw {seed}")
            calibration[str(seed)] = {"ids": ids, "counts": counts}
        for scope, layer in protocol["layers"].items():
            with logged_attempt(attempts, "moments", f"{seed}_{scope}"):
                if scope == "first":
                    first, second = pilot.first_input_moments(model, images, batch_size, device)
                else:
                    first, second = input_moments(model, layer, batches)
                if pilot.model_digest(model) != frozen:
                    raise AssertionError("Collecting frozen activations changed model state")
                probes[f"{seed}_{scope}"] = {"mean": first, "second": second}
                targets = {"pooled": pilot.pooled_moments(first, second),
                           "oracle": pilot.pooled_moments(first, second, y, reference)}
            for method, alpha in product(targets, protocol["target_blends"]):
                arm = f"{seed}_{scope}_{method}_{alpha:g}"
                with logged_attempt(attempts, "fit", arm):
                    states[arm] = blend_layer(source, layer, targets[method], alpha)
        arm = f"{seed}_ema_retain"
        with logged_attempt(attempts, "fit", arm):
            if calibrate(model, batches, names, "retain") != (len(batches), len(ids)):
                raise AssertionError(f"Incomplete source-initialized EMA at {seed}")
            patch = pilot.bn_state(model)
            pilot.validate_patch(patch, source, "ema_all")
            states[arm] = patch
            pilot.restore(model, source)
            if pilot.model_digest(model) != frozen:
                raise AssertionError("EMA changed the source outside BatchNorm running buffers")
        print(f"Fitted both layers and the EMA reference for draw {seed}.", flush=True)
    return source, states, probes, calibration


def comparisons(scores, vectors, protocol):
    from pilot import interval

    def summarize(values):
        center = values.mean(0)
        return {**interval(center[0], center[1:]),
                "draws": {str(seed): interval(row[0], row[1:])
                          for seed, row in zip(seeds, values)}}

    seeds, alphas = protocol["draw_seeds"], protocol["target_blends"]
    base = vectors["source_only"]
    ema = np.stack([vectors[f"{seed}_ema_retain"] for seed in seeds])
    contrasts = {"ema_retain_vs_source": summarize(ema - base)}
    means = {"ema_retain": {"macro_f1": float(ema[:, 0].mean()),
                           "recall": np.mean([scores[f"{seed}_ema_retain"]["recall"] for seed in seeds], axis=0).tolist()}}
    gaps = {}
    screen = {}
    for scope, alpha in product(protocol["layers"], alphas):
        arms = {method: [f"{seed}_{scope}_{method}_{alpha:g}" for seed in seeds] for method in ("pooled", "oracle")}
        values = {method: np.stack([vectors[arm] for arm in names]) for method, names in arms.items()}
        for method, vector in values.items():
            key = f"{scope}_{alpha:g}_{method}"
            means[key] = {"macro_f1": float(vector[:, 0].mean()),
                          "recall": np.mean([scores[arm]["recall"] for arm in arms[method]], axis=0).tolist()}
            contrasts[f"{key}_vs_source"] = summarize(vector - base)
            contrasts[f"{key}_vs_ema_retain"] = summarize(vector - ema)
        gaps[scope, alpha] = values["oracle"] - values["pooled"]
        key = f"{scope}_{alpha:g}_oracle_minus_pooled"
        contrasts[key] = summarize(gaps[scope, alpha])
        screen[f"{scope}_{alpha:g}"] = all(min(scores[arm]["recall"]) > 0 for arm in arms["oracle"]) and (
            passes_oracle_screen(values["oracle"][:, 0], values["pooled"][:, 0], base[0],
                                 protocol["minimum_oracle_gain"]))
    for alpha in alphas:
        contrasts[f"{alpha:g}_deep_minus_first_oracle_gain"] = summarize(gaps["deep", alpha] - gaps["first", alpha])
    return means, contrasts, screen


def run(input_root, protocol_path, output, device):
    import factorial

    started = time.perf_counter()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    attempts = output / "attempts.jsonl"
    (output / "protocol.json").write_bytes(protocol_path.read_bytes())
    (output / "deep_bn.py").write_bytes(Path(__file__).read_bytes())
    with logged_attempt(attempts, "inputs", "locked_fit_bundle"):
        if file_digest(Path(factorial.__file__)) != protocol["factorial_helper_sha256"]:
            raise ValueError("Unexpected release of the input and scoring helper")
        data, config, adapt, development, donors, panels, labels = factorial.load_development_inputs(input_root, protocol)
        import pilot
    with logged_attempt(attempts, "checkpoint", "source"):
        model = pilot.load_model(data / "checkpoint.pth", device)
        fixed = pilot.model_digest(model, exclude=pilot.bn_state(model))
        if fixed != protocol["fixed_parameter_digest"]:
            raise ValueError("Unexpected frozen parameter digest")
        original = pilot.model_digest(model)
    anchor, states, probes, calibration = fit_grid(model, data, panels, labels, protocol, attempts, device)
    with logged_attempt(attempts, "freeze", "fitted_grid"):
        if len(states) != protocol["expected_scored_states"] or pilot.model_digest(model) != original:
            raise ValueError("Incomplete grid or modified source checkpoint")
        buffer_file = output / "bn_buffers.pt"
        torch.save({"anchor": anchor, "states": states, "input_moments": probes}, buffer_file)
    scores, vectors = factorial.score_grid(model, data, development, anchor, states, protocol, output, attempts, device)
    with logged_attempt(attempts, "analysis", "deeper_layer"):
        pilot.restore(model, anchor)
        if pilot.model_digest(model) != original:
            raise AssertionError("Evaluation changed the source checkpoint")
        means, contrasts, screen = comparisons(scores, vectors, protocol)
        report = {
            "role": "development", "classes": protocol["classes"], "layers": protocol["layers"],
            "n_groups": len(development), "n_states": len(states), "scores": scores, "condition_means": means,
            "paired_contrasts": contrasts, "oracle_screen": screen, "primary_contrast": protocol["primary_contrast"],
            "calibration": calibration, "environment": {**pilot.environment(device), "fixed_parameter_digest": fixed},
            "fit_mount": data.relative_to(input_root).as_posix(), "fit_index_sha256": protocol["fit_index_sha256"],
            "development_sha256": protocol["development_sha256"], "checkpoint_sha256": config["checkpoint_sha256"],
            "protocol_sha256": file_digest(protocol_path), "runner_sha256": file_digest(Path(__file__)),
            "buffers_sha256": file_digest(buffer_file), "seconds": time.perf_counter() - started,
        }
        pilot.write_json(output / "summary.json", report)
    print(f"Scored {report['n_groups']} development groups with {len(states)} frozen states.", flush=True)
    print("Primary deeper-layer oracle contrast:", contrasts[protocol["primary_contrast"]], flush=True)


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
