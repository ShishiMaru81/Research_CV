"""Reconstruct the development results from the Kaggle output."""

import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "pilot"
FIT = PILOT / "release_20261130" / "fit"
CELLS = [("white", "matched"), ("white", "shifted"), ("field", "matched"), ("field", "shifted")]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unpack(source, destination):
    destination.mkdir(parents=True, exist_ok=False)
    archive = destination / "kaggle_factorial_v1.zip"
    shutil.copyfile(source, archive)
    folder = "development_factorial/"
    expected = {folder + name for name in ("attempts.jsonl", "bn_buffers.pt", "dev_blend.py",
                                          "factorial.py", "predictions.csv", "protocol.json", "summary.json")}
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        assert len(names) == len(set(names)) and set(names) - {folder} == expected, names
        bundle.extractall(destination)
    return destination / folder


def f1(matrix):
    hh, ht, th, tt = matrix.T
    return hh / (2 * hh + ht + th) + tt / (2 * tt + ht + th)


def verify_interval(reported, values):
    np.testing.assert_allclose([reported["estimate"], *reported["ci95"]],
                               [values[0], *np.quantile(values[1:], [.025, .975])], atol=1e-13, rtol=0)


def reconstruct_contrast_grid(cell_vectors, methods, source):
    weights = np.asarray([1, -1, -1, 1])
    result = {f"interaction:{method}": cell_vectors[method] @ weights for method in methods}
    for scope in ("all", "first"):
        stem = f"ema_{scope}"
        result[f"initialization_change_{scope}"] = result[f"interaction:{stem}_retain"] - result[f"interaction:{stem}_reset"]
    result["oracle_interaction_change"] = result["interaction:oracle"] - result["interaction:pooled"]
    for col, (background, level) in enumerate(CELLS):
        suffix = f"{background}:{level}"
        for scope in ("all", "first"):
            stem = f"ema_{scope}"
            result[f"initialization_gain_{scope}:{suffix}"] = cell_vectors[f"{stem}_retain"][..., col] - cell_vectors[f"{stem}_reset"][..., col]
        result[f"oracle_gain:{suffix}"] = cell_vectors["oracle"][..., col] - cell_vectors["pooled"][..., col]
        for method in methods:
            result[f"{method}_vs_source:{suffix}"] = cell_vectors[method][..., col] - source
    return result


def check_grid_scores(folder, summary, protocol, development):
    seeds, methods = protocol["draw_seeds"], protocol["methods"]
    expected = {f"{seed}_{background}_{prior}_{method}"
                for seed, (background, prior), method in product(seeds, CELLS, methods)} | {"source_only"}
    assert len(expected) == summary["n_states"] == protocol["expected_scored_states"]
    assert set(summary["scores"]) == expected
    by_id = {row["id"]: (row["group"], int(row["label"])) for row in development}
    assert len({group for group, _ in by_id.values()}) == len(by_id) == summary["n_groups"] == 85
    y = np.array([label for _, label in by_id.values()], dtype=int)
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    resamples = np.zeros((protocol["bootstrap_draws"], len(y)), dtype=np.int64)
    for label in range(2):
        indices = np.flatnonzero(y == label)
        resamples[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=len(resamples))

    outputs = {arm: {} for arm in expected}
    rows = read_csv(folder / "predictions.csv")
    assert len(rows) == len(by_id) * len(expected)
    for row in rows:
        arm, image = row["arm"], row["id"]
        logits = np.array([float(row["logit_healthy"]), float(row["logit_tungro"])])
        assert image not in outputs[arm] and np.isfinite(logits).all()
        assert by_id[image] == (row["group"], int(row["label"]))
        assert logits.argmax() == int(row["prediction"])
        outputs[arm][image] = logits
    points, recalls = {}, {}
    for arm, predictions in outputs.items():
        assert predictions.keys() == by_id.keys()
        pred = np.array([predictions[image].argmax() for image in by_id])
        indicators = np.eye(4, dtype=np.int64)[2 * y + pred]
        total = indicators.sum(0)
        matrix = total.reshape(2, 2)
        recalls[arm] = np.diag(matrix) / matrix.sum(1)
        assert summary["scores"][arm]["confusion"] == matrix.tolist()
        np.testing.assert_allclose(summary["scores"][arm]["recall"], recalls[arm], rtol=0, atol=1e-13)
        points[arm] = np.r_[f1(total), f1(resamples @ indicators)]
        verify_interval(summary["scores"][arm]["macro_f1"], points[arm])

    matrices = {}
    for method in methods:
        names = [[f"{seed}_{background}_{prior}_{method}" for background, prior in CELLS] for seed in seeds]
        matrices[method] = np.stack([np.column_stack([points[arm] for arm in draw]) for draw in names])
        for (background, level), arms in zip(CELLS, zip(*names)):
            cell = summary["method_cell_means"][f"{background}:{level}:{method}"]
            np.testing.assert_allclose(cell["macro_f1"], np.mean([points[arm][0] for arm in arms]), atol=1e-13, rtol=0)
            np.testing.assert_allclose(cell["recall"], np.mean([recalls[arm] for arm in arms], axis=0), atol=1e-13, rtol=0)
    contrasts = reconstruct_contrast_grid(matrices, methods, points["source_only"])
    assert set(contrasts) == set(summary["contrasts"]) and len(contrasts) == 50
    for key, values in contrasts.items():
        reported = summary["contrasts"][key]
        verify_interval(reported, values.mean(0))
        for seed, vector in zip(seeds, values):
            verify_interval(reported["draws"][str(seed)], vector)

    previous = HERE.parent / "development_ema/kaggle_run_20261130/development_ema/predictions.csv"
    old = {row["id"]: np.array([float(row["logit_healthy"]), float(row["logit_tungro"])])
           for row in read_csv(previous) if row["arm"] == "source_only"}
    new = outputs["source_only"]
    assert new.keys() == old.keys()
    assert all(new[image].argmax() == old[image].argmax() for image in old)
    return len(rows), len(contrasts) * (len(seeds) + 1), max(np.abs(new[image] - old[image]).max() for image in old)


def check_grid_buffers(folder, summary, protocol):
    reference = PILOT / "kaggle_run_20261130" / "pilot_fit"
    previous = read_json(reference / "receipt.json")
    assert previous["checkpoint_sha256"] == protocol["checkpoint_sha256"]
    assert previous["protocol_sha256"] == protocol["pilot_protocol_sha256"]
    assert digest(reference / "bn_buffers.pt") == previous["bn_buffers_sha256"]
    old = torch.load(reference / "bn_buffers.pt", map_location="cpu", weights_only=True)
    saved = torch.load(folder / "bn_buffers.pt", map_location="cpu", weights_only=True)
    checkpoint = torch.load(FIT / "checkpoint.pth", map_location="cpu", weights_only=True)["model_state_dict"]
    source, states = saved["anchor"], saved["states"]
    assert set(states) == set(summary["scores"]) and states["source_only"] == {} and len(source) == 159
    assert all(torch.equal(t, checkpoint[k]) for k, t in source.items())
    panels = read_json(FIT / "panels.json")
    labels = {row["id"]: int(row["label"]) for row in read_csv(FIT / "oracle_labels.csv")}
    for seed, record in summary["calibration"].items():
        assert record["panels"] == panels[seed] and record["donor_assignments"] == previous["assignments"][seed]
        assert record["support"] == sorted(set(panels[seed]["matched"]) | set(panels[seed]["shifted"]))
        for level in ("matched", "shifted"):
            y = [labels[image] for image in panels[seed][level]]
            assert record["counts"][level] == [y.count(0), y.count(1)] == protocol["calibration_counts"][level]
            assert record["batch_counts"][level] == [[y[start:start + 32].count(label) for label in range(2)]
                                                    for start in range(0, len(y), 32)]
    legacy = {"ema_all_reset": "ema_all", "ema_first_reset": "ema_first",
              "pooled": "pooled", "oracle": "oracle", "weighted_same_support": "weighted_same_support"}
    n_exact, n_legacy, legacy_residual, recurrence_residual = 0, 0, 0.0, 0.0
    first_keys = {key for key in source if key.startswith("bn1.")}
    for seed, (background, prior) in product(protocol["draw_seeds"], CELLS):
        prefix = f"{seed}_{background}_{prior}"
        for method, old_method in legacy.items():
            now, then = states[f"{prefix}_{method}"], old[f"{prefix}_{old_method}"]
            assert now.keys() == then.keys()
            same = all(torch.equal(now[k], then[k]) for k in now)
            n_exact += same
            n_legacy += 1
            for key in now:
                a, b = now[key].double(), then[key].double()
                scale = torch.maximum(a.abs(), b.abs()).clamp_min(1)
                legacy_residual = max(legacy_residual, float(((a - b).abs() / scale).max()))
        for scope, expected in (("all", set(source)), ("first", first_keys)):
            a, b = (states[f"{prefix}_ema_{scope}_{mode}"] for mode in ("reset", "retain"))
            assert a.keys() == b.keys() == expected
            fraction = (1 - protocol["momentum"]) ** protocol["batches_per_draw"]
            assert summary["recurrence"][f"{prefix}_ema_{scope}"]["initial_fraction"] == fraction
            for key in a:
                if key.endswith("num_batches_tracked"):
                    assert a[key].item() == 3 and b[key].item() == source[key].item() + 3
                else:
                    x, y, z = a[key].double(), b[key].double(), source[key].double()
                    reference_difference = fraction * (z - int(key.endswith("running_var")))
                    scale = torch.stack([x.abs(), y.abs(), z.abs()]).amax(0).clamp_min(1)
                    residual = float(((y - x - reference_difference).abs() / scale).max())
                    recurrence_residual = max(recurrence_residual, residual)
    assert n_legacy == 60 and len(summary["recurrence"]) == 24
    assert legacy_residual < 1e-5 and recurrence_residual < protocol["scaled_recurrence_tolerance"]
    return n_exact, n_legacy, legacy_residual, recurrence_residual


def verify(destination, folder):
    protocol = read_json(HERE / "protocol.json")
    summary = read_json(folder / "summary.json")
    for k in ("checkpoint_sha256", "development_sha256", "pilot_protocol_sha256", "fit_index_sha256", "primary_contrast"):
        assert summary[k] == protocol[k]
    assert summary["role"] == "development" and summary["classes"] == protocol["classes"]
    assert digest(folder / "protocol.json") == digest(HERE / "protocol.json") == summary["protocol_sha256"]
    assert digest(folder / "factorial.py") == digest(HERE / "factorial.py") == summary["runner_sha256"]
    assert digest(folder / "dev_blend.py") == protocol["dev_blend_sha256"]
    assert digest(folder / "bn_buffers.pt") == summary["buffer_sha256"]
    assert summary["environment"]["fixed_parameter_digest"] == protocol["fixed_parameter_digest"]
    development = read_csv(FIT / "development.csv")
    assert digest(FIT / "development.csv") == summary["development_sha256"]
    assert {r["group"] for r in development} == set(summary["group_ids"]["development"])
    assert {r["group"] for r in read_csv(FIT / "adapt.csv")} == set(summary["group_ids"]["adapt"])
    assert {r["group"] for r in read_csv(FIT / "donors.csv") if r["bank"] == "adapt"} == set(summary["group_ids"]["adapt_donors"])
    historical = {r["group"] for r in read_csv(FIT.parent / "score" / "score.csv")}
    roles = [set(ids) for ids in summary["group_ids"].values()] + [historical]
    assert sum(map(len, roles)) == len(set().union(*roles))
    n_predictions, n_intervals, source_logit_difference = check_grid_scores(folder, summary, protocol, development)
    exact, legacy, legacy_residual, recurrence_residual = check_grid_buffers(folder, summary, protocol)
    attempts = [json.loads(line) for line in (folder / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    stages = Counter(attempt["stage"] for attempt in attempts)
    assert stages == {"inputs": 1, "checkpoint": 1, "calibration_inputs": 3, "first_bn_inputs": 6,
                      "prepare_batches": 12, "fit": 84, "paired_recurrence": 24, "freeze": 1,
                      "cohort": 1, "score": 85, "analysis": 1}
    assert len({(a["stage"], a["id"]) for a in attempts}) == len(attempts)
    assert all(attempt["status"] == "completed" for attempt in attempts)
    result = {"status": "verified", "groups": len(development), "predictions": n_predictions,
              "arm_intervals": summary["n_states"], "contrast_intervals": n_intervals,
              "attempts": len(attempts), "legacy_buffers_exact": exact, "legacy_buffers_checked": legacy,
              "legacy_buffer_max_scaled_difference": legacy_residual, "max_ema_recurrence_residual": recurrence_residual,
              "source_logit_max_abs_difference": float(source_logit_difference),
              "summary_sha256": digest(folder / "summary.json"), "predictions_sha256": digest(folder / "predictions.csv"),
              "archive_sha256": digest(destination / "kaggle_factorial_v1.zip")}
    (destination / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    verify(args.destination, unpack(args.archive, args.destination))
