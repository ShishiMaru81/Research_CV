"""Check the deeper BatchNorm experiment against the saved logits and moments."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "development_factorial"))
from verify_factorial import FIT, digest, f1, read_csv, read_json, verify_interval


def unpack(archive, directory):
    directory.mkdir(parents=True, exist_ok=False)
    copy = directory / "kaggle_deep_bn_v1.zip"
    shutil.copyfile(archive, copy)
    prefix = "development_deep_bn/"
    expected = {prefix + name for name in ("attempts.jsonl", "bn_buffers.pt", "deep_bn.py",
                                           "predictions.csv", "protocol.json", "summary.json")}
    with zipfile.ZipFile(copy) as bundle:
        names = bundle.namelist()
        assert len(names) == len(set(names)) and set(names) - {prefix} == expected
        bundle.extractall(directory)
    return directory / prefix


def verify_buffers(folder, report, protocol, adaptation):
    saved = torch.load(folder / "bn_buffers.pt", map_location="cpu", weights_only=True)
    anchor, states, moments = (saved[key] for key in ("anchor", "states", "input_moments"))
    weights = torch.load(FIT / "checkpoint.pth", map_location="cpu", weights_only=True)["model_state_dict"]
    assert set(states) == set(report["scores"]) and states["source_only"] == {} and len(anchor) == 159
    assert all(torch.equal(tensor, weights[key]) for key, tensor in anchor.items())
    panels = read_json(FIT / "panels.json")
    p = protocol["prior_healthy"]["matched"]
    maximum_error = 0.0
    for seed in protocol["draw_seeds"]:
        record = report["calibration"][str(seed)]
        ids = record["ids"]
        labels = np.array([adaptation[image]["label"] for image in ids], dtype=int)
        assert ids == panels[str(seed)]["shifted"] and len(set(ids)) == len(ids) == 96
        assert np.bincount(labels).tolist() == record["counts"] == protocol["calibration_counts"]
        for scope, layer in protocol["layers"].items():
            probe = moments[f"{seed}_{scope}"]
            mean, ms = (probe[key].numpy() for key in ("mean", "second"))
            mu_key, var_key = (f"{layer}.running_{component}" for component in ("mean", "var"))
            source_mu, source_var = (anchor[key].numpy().astype(np.float64) for key in (mu_key, var_key))
            assert mean.shape == ms.shape == (96, len(source_mu))
            assert np.isfinite(mean).all() and np.isfinite(ms).all()
            for method in ("pooled", "oracle"):
                w = np.full(96, 1 / 96) if method == "pooled" else np.array([p / 37, (1 - p) / 59])[labels]
                mu = w @ mean
                moment = w @ ms
                target_variance = (moment - mu**2).clip(min=1e-8)
                for alpha in protocol["target_blends"]:
                    patch = states[f"{seed}_{scope}_{method}_{alpha:g}"]
                    assert set(patch) == {mu_key, var_key}
                    mixed_mu = (1 - alpha) * source_mu + alpha * mu
                    mixed_ms = (1 - alpha) * (source_var + source_mu**2) + alpha * (target_variance + mu**2)
                    mixed_var = (mixed_ms - mixed_mu**2).clip(min=1e-8)
                    for key, predicted in ((mu_key, mixed_mu), (var_key, mixed_var)):
                        actual = patch[key].numpy()
                        assert patch[key].dtype == anchor[key].dtype
                        expected = predicted.astype(actual.dtype)
                        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-8)
                        maximum_error = max(maximum_error, float(np.max(np.abs(actual - expected))))
        ema = states[f"{seed}_ema_retain"]
        assert ema.keys() == anchor.keys()
        assert all(ema[key].item() - anchor[key].item() == 3 for key in anchor if key.endswith("num_batches_tracked"))
    return maximum_error


def verify_scores(folder, report, protocol, development):
    methods = ("pooled", "oracle")
    scopes, alphas, seeds = protocol["layers"], protocol["target_blends"], protocol["draw_seeds"]
    expected = {"source_only", *(f"{seed}_ema_retain" for seed in seeds),
                *(f"{seed}_{scope}_{method}_{alpha:g}" for seed, scope, method, alpha in product(seeds, scopes, methods, alphas))}
    assert expected == set(report["scores"]) and len(expected) == report["n_states"] == 40
    by_id = {row["id"]: (row["group"], int(row["label"])) for row in development}
    assert len(by_id) == len({group for group, _ in by_id.values()}) == 85 == report["n_groups"]
    y = np.array([value[1] for value in by_id.values()])
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    bootstrap = np.zeros((protocol["bootstrap_draws"], len(y)), dtype=np.int64)
    for label in range(2):
        indices = np.flatnonzero(y == label)
        bootstrap[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=len(bootstrap))
    logits = {arm: {} for arm in expected}
    rows = read_csv(folder / "predictions.csv")
    assert len(rows) == 3400
    for row in rows:
        arm, image = row["arm"], row["id"]
        values = np.array([float(row["logit_healthy"]), float(row["logit_tungro"])])
        assert image not in logits[arm] and np.isfinite(values).all()
        assert by_id[image] == (row["group"], int(row["label"])) and int(row["prediction"]) == values.argmax()
        logits[arm][image] = values
    points, recalls = {}, {}
    for arm, predictions in logits.items():
        assert predictions.keys() == by_id.keys()
        indicators = np.eye(4, dtype=np.int64)[2 * y + np.array([predictions[key].argmax() for key in by_id])]
        counts = indicators.sum(0)
        matrix = counts.reshape(2, 2)
        assert report["scores"][arm]["confusion"] == matrix.tolist()
        recalls[arm] = np.diag(matrix) / matrix.sum(1)
        np.testing.assert_allclose(report["scores"][arm]["recall"], recalls[arm])
        points[arm] = np.r_[f1(counts), f1(bootstrap @ indicators)]
        verify_interval(report["scores"][arm]["macro_f1"], points[arm])

    arms = {"ema_retain": [f"{seed}_ema_retain" for seed in seeds]}
    arms.update({f"{scope}_{alpha:g}_{method}": [f"{seed}_{scope}_{method}_{alpha:g}" for seed in seeds]
                 for scope, alpha, method in product(scopes, alphas, methods)})
    means = {key: np.stack([points[arm] for arm in names]) for key, names in arms.items()}
    base, ema = points["source_only"], means["ema_retain"]
    contrasts = {"ema_retain_vs_source": ema - base}
    for key, values in means.items():
        np.testing.assert_allclose(report["condition_means"][key]["macro_f1"], values[:, 0].mean())
        np.testing.assert_allclose(report["condition_means"][key]["recall"], np.mean([recalls[arm] for arm in arms[key]], axis=0))
        if key != "ema_retain":
            contrasts[f"{key}_vs_source"] = values - base
            contrasts[f"{key}_vs_ema_retain"] = values - ema
    for alpha in alphas:
        for scope in scopes:
            key = f"{scope}_{alpha:g}"
            matched, weighted = means[f"{key}_pooled"], means[f"{key}_oracle"]
            gain = weighted - matched
            contrasts[f"{key}_oracle_minus_pooled"] = gain
            eligible = (float(gain[:, 0].mean()) >= protocol["minimum_oracle_gain"] and np.all(gain[:, 0] > 0)
                        and weighted[:, 0].mean() > base[0] and all(np.all(recalls[k] > 0) for k in arms[f"{key}_oracle"]))
            assert report["oracle_screen"][key] == bool(eligible)
        contrasts[f"{alpha:g}_deep_minus_first_oracle_gain"] = (
            contrasts[f"deep_{alpha:g}_oracle_minus_pooled"] - contrasts[f"first_{alpha:g}_oracle_minus_pooled"])
    assert set(contrasts) == set(report["paired_contrasts"]) and len(contrasts) == 34
    for label, rows in contrasts.items():
        expected_interval = report["paired_contrasts"][label]
        verify_interval(expected_interval, rows.mean(0))
        for seed, row in zip(seeds, rows):
            verify_interval(expected_interval["draws"][str(seed)], row)
    return logits


def verify_replay(logits):
    sources = {
        HERE.parent / "development_blend/kaggle_run_20261130/development_blend/predictions.csv":
            {arm: arm.replace("_first_", "_") for arm in logits if "_first_" in arm} | {"source_only": "source_only"},
        HERE.parent / "development_ema/kaggle_run_20261130/development_ema/predictions.csv":
            {arm: arm.replace("_ema_retain", "_all_retain") for arm in logits if arm.endswith("_ema_retain")},
    }
    max_difference = 0.0
    for path, mapping in sources.items():
        old = {(row["arm"], row["id"]): np.array([float(row["logit_healthy"]), float(row["logit_tungro"])])
               for row in read_csv(path)}
        for arm, old_arm in mapping.items():
            for image, values in logits[arm].items():
                previous = old[old_arm, image]
                assert previous.argmax() == values.argmax()
                max_difference = max(max_difference, float(np.max(np.abs(previous - values))))
    return sum(map(len, sources.values())), max_difference


def verify(folder):
    protocol = read_json(HERE / "protocol.json")
    report = read_json(folder / "summary.json")
    assert report["role"] == "development" and report["layers"] == protocol["layers"]
    for key in ("classes", "primary_contrast", "fit_index_sha256", "development_sha256", "checkpoint_sha256"):
        assert report[key] == protocol[key]
    assert report["environment"]["fixed_parameter_digest"] == protocol["fixed_parameter_digest"]
    assert digest(folder / "protocol.json") == digest(HERE / "protocol.json") == report["protocol_sha256"]
    assert digest(folder / "deep_bn.py") == digest(HERE / "deep_bn.py") == report["runner_sha256"]
    assert digest(folder / "bn_buffers.pt") == report["buffers_sha256"]
    assert digest(FIT / "checkpoint.pth") == protocol["checkpoint_sha256"]
    assert digest(FIT / "development.csv") == protocol["development_sha256"]
    development = read_csv(FIT / "development.csv")
    groups = [{row["group"] for row in read_csv(path)} for path in
              (FIT / "adapt.csv", FIT / "development.csv", FIT.parent / "score/score.csv")]
    assert sum(map(len, groups)) == len(set().union(*groups))
    labels = {row["id"]: row for row in read_csv(FIT / "oracle_labels.csv")}
    assert set(labels) == {row["id"] for row in read_csv(FIT / "adapt.csv")}
    logits = verify_scores(folder, report, protocol, development)
    n_replayed, difference = verify_replay(logits)
    assert n_replayed == 22 and difference <= 1e-5
    moment_error = verify_buffers(folder, report, protocol, labels)
    attempts = [json.loads(line) for line in (folder / "attempts.jsonl").read_text().splitlines()]
    assert len({(row["stage"], row["id"]) for row in attempts}) == len(attempts)
    assert all(row["status"] == "completed" for row in attempts)
    assert Counter(row["stage"] for row in attempts) == {"inputs": 1, "checkpoint": 1, "calibration": 3,
        "moments": 6, "fit": 39, "freeze": 1, "cohort": 1, "score": 40, "analysis": 1}
    result = {"status": "verified", "groups": 85, "states": 40, "predictions": 3400,
              "arm_intervals": 40, "contrast_intervals": 136, "attempts": len(attempts),
              "replayed_states": n_replayed, "replay_max_abs_logit_difference": difference,
              "mixture_max_abs_buffer_difference": moment_error, "summary_sha256": digest(folder / "summary.json"),
              "archive_sha256": digest(folder.parent / "kaggle_deep_bn_v1.zip")}
    (folder.parent / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    verify(unpack(args.archive, args.destination))
