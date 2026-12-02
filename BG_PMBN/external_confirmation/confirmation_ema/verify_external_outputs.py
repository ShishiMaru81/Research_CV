"""Independently reconstruct the external metrics from the saved predictions."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import shutil
import zipfile

import numpy as np
import torch


LOCK = Path(__file__).resolve().parent.parent / "locked_v3_20261130"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def unpack(source, destination, role):
    target = destination / f"external_ema_{role}"
    if target.exists():
        raise FileExistsError(target)
    saved = destination / f"external_ema_{role}_v1.zip"
    with saved.open("xb") as stream, source.open("rb") as incoming:
        shutil.copyfileobj(incoming, stream)
    with zipfile.ZipFile(saved) as container:
        names = container.namelist()
        if len(set(names)) != len(names) or any(not name.startswith(f"external_ema_{role}/") or
                                               ".." in Path(name).parts or "\\" in name for name in names):
            raise ValueError(f"Unexpected {role} output archive member")
        container.extractall(destination)
    return target


def f1(matrix):
    a, b, c, d = np.asarray(matrix).T
    # Match the saved bootstrap's FP32 divisions followed by an FP64 average.
    # Point counts are integers, so their divisions already use FP64.
    healthy = 2 * a / (2 * a + b + c)
    tungro = 2 * d / (2 * d + b + c)
    return (healthy.astype(np.float64) + tungro.astype(np.float64)) / 2


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-13)


def check_interval(report, values):
    close(report["estimate"], values[0])
    close(report["ci95"], np.quantile(values[1:], [0.025, 0.975]))


def check_conditions(reported, matrices, seeds, budgets):
    expected = {"source_only", *(f"{mode}_{budget}" for mode in ("reset", "retain") for budget in budgets)}
    assert set(reported) == expected
    for condition in expected:
        names = [condition] if condition == "source_only" else [f"{seed}_{condition}" for seed in seeds]
        selected = [matrices[name].reshape(2, 2) for name in names]
        close(reported[condition]["macro_f1"], np.mean([f1(matrix.ravel()) for matrix in selected]))
        close(reported[condition]["recall"], np.mean([np.diag(matrix) / matrix.sum(1) for matrix in selected], axis=0))
    assert reported["source_only"]["confusion"] == matrices["source_only"].reshape(2, 2).tolist()


def paired(vectors, seeds, budgets):
    components = {}
    for n in budgets:
        reset = np.stack([vectors[f"{s}_reset_{n}"] for s in seeds])
        retain = np.stack([vectors[f"{s}_retain_{n}"] for s in seeds])
        components[f"retain_minus_reset_{n}"] = retain - reset
        components[f"reset_{n}_vs_source"] = reset - vectors["source_only"]
        components[f"retain_{n}_vs_source"] = retain - vectors["source_only"]
    components["short_minus_long_initialization"] = (components[f"retain_minus_reset_{budgets[0]}"] -
                                                       components[f"retain_minus_reset_{budgets[1]}"])
    return components


def check_results(destination, fit_folder, score_folder):
    protocol = json.loads((LOCK / "protocol.json").read_text(encoding="utf-8"))
    release = json.loads((LOCK / "verification.json").read_text(encoding="utf-8"))
    receipt_file = fit_folder / "external_ema_fit_receipt.json"
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    summary = json.loads((score_folder / "summary.json").read_text(encoding="utf-8"))
    assert receipt["protocol_sha256"] == summary["protocol_sha256"] == release["protocol_sha256"] == digest(LOCK / "protocol.json")
    assert receipt["fit_manifest_sha256"] == protocol["calibration_manifest_sha256"] == digest(LOCK / "calibration.csv")
    assert receipt["calibration_draws_sha256"] == protocol["calibration_draws_sha256"] == digest(LOCK / "calibration_draws.json")
    assert receipt["score_manifest_sha256"] == summary["score_manifest_sha256"] == digest(LOCK / "score.csv")
    assert summary["fit_receipt_sha256"] == digest(receipt_file)
    assert summary["environment"]["fixed_parameter_digest"] == receipt["fixed_parameter_digest"]
    assert digest(fit_folder / "runtime" / "checkpoint.pth") == summary["checkpoint_sha256"] == receipt["checkpoint_sha256"] == protocol["source_checkpoint_sha256"]
    assert summary["classes"] == protocol["classes"] and summary["primary_contrast"] == "retain_minus_reset_3"
    expected_runtime = json.loads((Path(__file__).parent / "kaggle_20261202" / "build_receipt.json").read_text())
    for name, expected in expected_runtime["runtime_files"].items():
        assert digest(fit_folder / "runtime" / name) == expected
    assert digest(fit_folder / "runtime" / "external_runtime_index.json") == expected_runtime["runtime_index_sha256"]
    seeds, budgets = protocol["draw_seeds"], protocol["calibration_budget_batches"]
    expected = {f"{seed}_{mode}_{budget}" for seed in seeds for mode in ("reset", "retain") for budget in budgets}
    assert len(expected) == 12 and set(receipt["fitted_arms"]) == expected
    manifest = read_csv(LOCK / "score.csv")
    fitted_rows = read_csv(LOCK / "calibration.csv")
    for column, key in (("id", "calibration_ids"), ("group", "calibration_groups"),
                        ("date", "calibration_dates"), ("raw_sha256", "calibration_raw_sha256")):
        values = {row[column] for row in fitted_rows}
        assert values == set(receipt[key])
        assert values.isdisjoint(row[column] for row in manifest)
    assert len(manifest) == summary["n_groups"] == 1471
    assert len({row["group"] for row in manifest}) == len(manifest)
    assert Counter(row["label"] for row in manifest) == {"healthy": 644, "tungro": 827}
    labels = {name: index for index, name in enumerate(protocol["classes"])}
    by_id = {row["id"]: (row["group"], row["date"], labels[row["label"]]) for row in manifest}
    y = np.array([record[2] for record in by_id.values()], dtype=int)
    dates = np.array([record[1] for record in by_id.values()])
    expected.add("source_only")
    assert set(summary["scores"]) == expected and summary["n_states"] == 13
    predicted = {name: {} for name in expected}
    prediction_file = score_folder / "predictions.csv"
    records = read_csv(prediction_file)
    assert len(records) == len(expected) * len(manifest) == 19123
    for row in records:
        arm, image = row["arm"], row["id"]
        logits = np.array([float(row["logit_healthy"]), float(row["logit_tungro"])])
        assert np.isfinite(logits).all()
        pred = int(row["prediction"])
        assert pred == logits.argmax() and by_id[image] == (row["group"], row["date"], int(row["label"]))
        assert image not in predicted[arm]
        predicted[arm][image] = pred

    rng = np.random.default_rng(8142)
    samples = np.zeros((10000, len(y)), dtype=np.float32)
    for label in range(2):
        indices = np.flatnonzero(y == label)
        samples[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=len(samples))
    vectors, indicators, matrices = {}, {}, {}
    for arm, choices in predicted.items():
        assert choices.keys() == by_id.keys()
        pred = np.asarray([choices[idx] for idx in by_id], dtype=int)
        indicators[arm] = np.column_stack([(y == actual) & (pred == guess) for actual in range(2) for guess in range(2)])
        values = matrices[arm] = indicators[arm].sum(axis=0)
        expected_matrix = values.reshape(2, 2)
        assert summary["scores"][arm]["confusion"] == expected_matrix.tolist()
        close(summary["scores"][arm]["recall"], np.diag(expected_matrix) / expected_matrix.sum(1))
        vectors[arm] = np.r_[f1(values), f1(samples @ indicators[arm].astype(np.float32))]
        check_interval({"estimate": summary["scores"][arm]["macro_f1"], "ci95": summary["scores"][arm]["macro_f1_ci95"]}, vectors[arm])
    check_conditions(summary["condition_means"], matrices, seeds, budgets)
    contrasts = paired(vectors, seeds, budgets)
    assert set(contrasts) == set(summary["paired_contrasts"])
    for label, effects in contrasts.items():
        check_interval(summary["paired_contrasts"][label], effects.mean(axis=0))
        for draw, vector in zip(seeds, effects):
            check_interval(summary["paired_contrasts"][label]["draws"][str(draw)], vector)
    for name, include in (("per_date", True), ("leave_one_date_out", False)):
        assert set(summary[name]) == set(dates.tolist())
        for day in set(dates.tolist()):
            mask = (dates == day) if include else (dates != day)
            panel = summary[name][day]
            assert panel["class_support"] == {label: int((y[mask] == index).sum()) for label, index in labels.items()}
            matrices = {arm: indicator[mask].sum(axis=0) for arm, indicator in indicators.items()}
            values = {arm: f1(matrix) for arm, matrix in matrices.items()}
            assert set(panel["arm_scores"]) == expected
            for arm, values_f1 in values.items():
                matrix = matrices[arm].reshape(2, 2)
                assert panel["arm_scores"][arm]["confusion"] == matrix.tolist()
                close(panel["arm_scores"][arm]["recall"], np.diag(matrix) / matrix.sum(1))
                close(panel["arm_scores"][arm]["macro_f1"], values_f1)
            check_conditions(panel["condition_means"], matrices, seeds, budgets)
            for label, effect in paired(values, seeds, budgets).items():
                close(panel["contrasts"][label], effect.mean())

    assert digest(fit_folder / "bn_buffers.pt") == receipt["buffer_sha256"]
    # Verify the initial-state term from the preserved raw calibration buffers.
    fitted = torch.load(fit_folder / "bn_buffers.pt", map_location="cpu", weights_only=True)
    state = torch.load(fit_folder / "runtime" / "checkpoint.pth", map_location="cpu", weights_only=True)["model_state_dict"]
    for seed in seeds:
        for n in budgets:
            a, b = (fitted[f"{seed}_{mode}_{n}"] for mode in ("reset", "retain"))
            assert a.keys() == b.keys() and len(a) == 159
            fraction = (1 - protocol["momentum"]) ** n
            for key, first in a.items():
                if key.endswith("num_batches_tracked"):
                    assert first.item() == n and b[key].item() == state[key].item() + n
                else:
                    initial, reset, retain = [tensor.numpy().astype(np.float64) for tensor in (state[key], first, b[key])]
                    expected_difference = fraction * (initial - int(key.endswith("running_var")))
                    scale = np.maximum.reduce([np.ones_like(initial), abs(initial), abs(reset), abs(retain)])
                    assert np.max(abs(retain - reset - expected_difference) / scale) <= 1e-5
    for folder, expected_size in ((fit_folder, 17), (score_folder, 15)):
        attempts = [json.loads(line) for line in (folder / "attempts.jsonl").read_text().splitlines()]
        assert len(attempts) == expected_size and all(entry["status"] == "completed" for entry in attempts)
    result = {"status": "verified", "scored_groups": len(manifest), "states": len(expected),
              "predictions": len(records), "arm_intervals_checked": len(expected), "contrast_intervals_checked": 28,
              "date_sensitivity_panels_checked": 8,
              "score_summary_sha256": digest(score_folder / "summary.json"), "predictions_sha256": digest(prediction_file),
              "fit_output_archive_sha256": digest(destination / "external_ema_fit_v1.zip"),
              "score_output_archive_sha256": digest(destination / "external_ema_score_v1.zip")}
    (destination / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**result, "condition_means": summary["condition_means"], "paired_contrasts": summary["paired_contrasts"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-download", type=Path, required=True)
    parser.add_argument("--score-download", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fit_folder = unpack(args.fit_download, args.output, "fit")
    score_folder = unpack(args.score_download, args.output, "score")
    check_results(args.output, fit_folder, score_folder)
