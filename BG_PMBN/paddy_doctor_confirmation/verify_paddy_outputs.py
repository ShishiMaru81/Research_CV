"""Read back frozen Paddy Doctor outputs and recompute all paired metrics."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
RELEASE = HERE / "kaggle_20261202"
sys.path.insert(0, str(HERE.parent / "development_factorial"))
from verify_factorial import digest, f1, read_csv, read_json, verify_interval


def unpack(source, destination, role, build):
    folder = f"paddy_{role}/"
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / ("paddy_fit_v1.zip" if role == "fit" else "paddy_score_output.zip")
    with archive.open("xb") as saved, source.open("rb") as original:
        shutil.copyfileobj(original, saved)
    names = ["attempts.jsonl", "bn_buffers.pt", "paddy_fit_receipt.json"] if role == "fit" else [
        "attempts.jsonl", "predictions.csv", "summary.json"]
    if role == "fit":
        names += [f"runtime/{name}" for name in build["runtime"]]
    with zipfile.ZipFile(archive) as container:
        members = container.namelist()
        dirs = {folder, folder + "runtime/"}
        assert len(set(members)) == len(members) and set(members) - dirs == {folder + name for name in names}
        container.extractall(destination)
    return destination / folder


def attempts(folder, counts):
    logs = [json.loads(line) for line in (folder / "attempts.jsonl").read_text().splitlines()]
    assert len({(row["stage"], row["id"]) for row in logs}) == len(logs)
    assert Counter(row["stage"] for row in logs) == counts
    assert all(row["status"] == "completed" for row in logs)
    return len(logs)


def verify_fit(folder, protocol, build):
    receipt = read_json(folder / "paddy_fit_receipt.json")
    assert receipt["protocol_sha256"] == build["protocol_sha256"] == digest(RELEASE / "protocol.json")
    assert receipt["checkpoint_sha256"] == protocol["checkpoint_sha256"]
    assert receipt["environment"]["fixed_parameter_digest"] == protocol["fixed_parameter_digest"]
    assert receipt["fit_manifest_sha256"] == digest(RELEASE / "calibration.csv") == protocol["calibration_manifest_sha256"]
    assert receipt["score_manifest_sha256"] == digest(RELEASE / "score.csv") == protocol["score_manifest_sha256"]
    assert receipt["buffer_sha256"] == digest(folder / "bn_buffers.pt")
    for name, expected in build["runtime"].items():
        assert digest(folder / "runtime" / name) == expected
    fit, score = (read_csv(RELEASE / f"{role}.csv") for role in ("calibration", "score"))
    assert len(fit) == protocol["calibration_groups"] and len(score) == protocol["score_groups"]
    fields = {"id", "group", "cultivar", "raw_sha256", "pixel_sha256"}
    assert set(receipt["fit_identities"]) == fields
    for field in fields:
        identity = {row[field] for row in fit}
        assert identity == set(receipt["fit_identities"][field])
        assert identity.isdisjoint(row[field] for row in score)
    reg = read_json(HERE / "cohort_20261202/draws.json")
    labels = {row["id"]: row["label"] for row in read_csv(HERE / "cohort_20261202/group_ledger.csv")}
    assert digest(HERE / "cohort_20261202/draws.json") == protocol["draws_sha256"]
    for blocks in reg.values():
        assert [sum(labels[image] == "healthy" for image in batch) for batch in blocks] == protocol["healthy_per_batch"]
    saved = torch.load(folder / "bn_buffers.pt", map_location="cpu", weights_only=True)
    anchor, states, moments = [saved[k] for k in ("anchor", "states", "input_moments")]
    source = torch.load(folder / "runtime/checkpoint.pth", map_location="cpu", weights_only=True)["model_state_dict"]
    assert len(anchor) == 159 and all(torch.equal(value, source[key]) for key, value in anchor.items())
    assert set(states) == set(receipt["fitted_states"]) == {
        f"{seed}_{m}" for seed in protocol["calibration_seeds"] for m in ("deep_pooled", "ema_retain")}
    layer = protocol["deeper_layer"]
    key_mean, key_var = f"{layer}.running_mean", f"{layer}.running_var"
    alpha = protocol["target_blend"]
    source_mu, source_var = [anchor[k].numpy().astype(np.float64) for k in (key_mean, key_var)]
    for seed in protocol["calibration_seeds"]:
        mean, second = (array.numpy() for array in moments[str(seed)])
        assert mean.shape == second.shape == (96, len(source_mu))
        mu = mean.mean(0)
        variance = (second.mean(0) - mu**2).clip(min=1e-8)
        blended_mean = (1 - alpha) * source_mu + alpha * mu
        blended_second = (1 - alpha) * (source_var + source_mu**2) + alpha * (variance + mu**2)
        expected_var = (blended_second - blended_mean**2).clip(min=1e-8)
        pooled = states[f"{seed}_deep_pooled"]
        assert set(pooled) == {key_mean, key_var}
        np.testing.assert_allclose(pooled[key_mean].numpy(), blended_mean.astype(np.float32), rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(pooled[key_var].numpy(), expected_var.astype(np.float32), rtol=1e-7, atol=1e-8)
        ema = states[f"{seed}_ema_retain"]
        assert ema.keys() == anchor.keys()
        assert all(ema[k].item() - anchor[k].item() == 3 for k in anchor if k.endswith("num_batches_tracked"))
    n = attempts(folder, {"inputs": 1, "checkpoint": 1, "fit": 6, "freeze": 1})
    result = {"status": "verified", "calibration_groups": len(fit), "fitted_states": len(states),
              "fit_stages": n, "fit_receipt_sha256": digest(folder / "paddy_fit_receipt.json"),
              "fit_archive_sha256": digest(folder.parent / "paddy_fit_v1.zip")}
    (folder.parent / "fit_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def check_contrasts(values, seeds):
    pooled, ema = (np.stack([values[f"{seed}_{m}"] for seed in seeds]) for m in ("deep_pooled", "ema_retain"))
    base = values["source_only"]
    return {"deep_pooled_vs_source": pooled - base, "deep_pooled_vs_ema": pooled - ema, "ema_vs_source": ema - base}


def verify_score(folder, protocol, build, fit_output=None):
    fit_verification = verify_fit(fit_output or folder.parent / "paddy_fit", protocol, build)
    s = read_json(folder / "summary.json")
    assert s["protocol_sha256"] == build["protocol_sha256"]
    assert s["fit_receipt_sha256"] == fit_verification["fit_receipt_sha256"]
    assert s["score_manifest_sha256"] == protocol["score_manifest_sha256"]
    assert s["checkpoint_sha256"] == protocol["checkpoint_sha256"]
    assert s["environment"]["fixed_parameter_digest"] == protocol["fixed_parameter_digest"]
    assert s["primary_contrast"] == protocol["primary_contrast"]
    locked = read_csv(RELEASE / "score.csv")
    lookup = {row["id"]: (row["group"], row["cultivar"], protocol["classes"].index(row["label"])) for row in locked}
    assert len(lookup) == len({v[0] for v in lookup.values()}) == protocol["score_groups"] == s["groups"]
    y = np.array([record[2] for record in lookup.values()])
    cultivar = np.array([record[1] for record in lookup.values()])
    assert Counter(row["label"] for row in locked) == protocol["score_support"] == s["support"]
    seeds = protocol["calibration_seeds"]
    arms = {"source_only", *(f"{seed}_{m}" for seed in seeds for m in ("deep_pooled", "ema_retain"))}
    assert set(s["scores"]) == arms and s["states"] == len(arms) == 7
    predictions = {key: {} for key in arms}
    rows = read_csv(folder / "predictions.csv")
    assert len(rows) == len(lookup) * len(arms)
    for row in rows:
        arm, image = row["arm"], row["id"]
        logits = np.array([float(row["logit_healthy"]), float(row["logit_tungro"])])
        assert image not in predictions[arm] and np.isfinite(logits).all()
        assert lookup[image] == (row["group"], row["cultivar"], int(row["label"]))
        assert logits.argmax() == int(row["prediction"])
        predictions[arm][image] = logits.argmax()
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    draws = np.zeros((protocol["bootstrap_draws"], len(y)), dtype=np.float32)
    for label in range(2):
        ids = np.flatnonzero(y == label)
        draws[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=len(draws))
    vectors, recall, evidence = {}, {}, {}
    for arm, choices in predictions.items():
        assert choices.keys() == lookup.keys()
        indicator = np.eye(4, dtype=np.float32)[2 * y + np.array([choices[image] for image in lookup])]
        evidence[arm] = indicator
        totals = indicator.sum(0).astype(int)
        matrix = totals.reshape(2, 2)
        recall[arm] = np.diag(matrix) / matrix.sum(1)
        assert matrix.tolist() == s["scores"][arm]["confusion"]
        np.testing.assert_allclose(recall[arm], s["scores"][arm]["recall"])
        value = np.r_[f1(totals), f1((draws @ indicator).astype(np.int64))]
        vectors[arm] = value
        verify_interval({"estimate": s["scores"][arm]["macro_f1"], "ci95": s["scores"][arm]["macro_f1_ci95"]}, value)
    for method in ("deep_pooled", "ema_retain"):
        keys = [f"{seed}_{method}" for seed in seeds]
        np.testing.assert_allclose(s["condition_means"][method]["macro_f1"], np.mean([vectors[k][0] for k in keys]))
        np.testing.assert_allclose(s["condition_means"][method]["recall"], np.mean([recall[k] for k in keys], axis=0))
    calculated = check_contrasts(vectors, seeds)
    assert calculated.keys() == s["paired_contrasts"].keys()
    for key, values in calculated.items():
        verify_interval(s["paired_contrasts"][key], values.mean(0))
        for seed, value in zip(seeds, values):
            verify_interval(s["paired_contrasts"][key]["draws"][str(seed)], value)
    assert set(s["per_cultivar"]) == set(cultivar)
    for name, report in s["per_cultivar"].items():
        mask = cultivar == name
        support = np.bincount(y[mask], minlength=2).tolist()
        assert report["class_support"] == support
        if not min(support):
            assert set(report) == {"class_support"}
            continue
        values = {arm: f1(arr[mask].sum(0).astype(int)) for arm, arr in evidence.items()}
        for key, effect in check_contrasts(values, seeds).items():
            np.testing.assert_allclose(report["contrasts"][key], effect.mean(), rtol=0, atol=1e-13)
    n = attempts(folder, {"inputs": 1, "checkpoint": 1, "score": 7, "analysis": 1})
    result = {"status": "verified", "scored_groups": len(locked), "scored_states": len(arms),
              "predictions": len(rows), "paired_intervals": 12, "score_stages": n,
              "summary_sha256": digest(folder / "summary.json"), "predictions_sha256": digest(folder / "predictions.csv"),
              "score_archive_sha256": digest(folder.parent / "paddy_score_output.zip"), **fit_verification}
    (folder.parent / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("fit", "score"))
    cli.add_argument("archive", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--fit-output", type=Path, help="Directory containing the committed Fit output for Score verification")
    args = cli.parse_args()
    protocol = read_json(RELEASE / "protocol.json")
    build = read_json(RELEASE / "build_receipt.json")
    folder = unpack(args.archive, args.destination, args.role, build)
    if args.role == "fit":
        verify_fit(folder, protocol, build)
    else:
        verify_score(folder, protocol, build, args.fit_output)
