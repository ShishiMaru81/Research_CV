"""Repeat the locked primary deeper-layer oracle contrast on a fresh raw seed."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import timm
import torch


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCE = BASE / "paddy_doctor_confirmation/raw_seed7_20261203"
OUTPUT = HERE / "raw_seed7_oracle"
PILOT = BASE / "pilot/release_20261130"
for subdirectory in ("development_factorial", "development_ema", "development_blend"):
    sys.path.insert(0, str(BASE / subdirectory))

from deep_bn import fit_grid
from dev_blend import file_digest, passes_oracle_screen
from factorial import load_development_inputs, score_grid
from verify_factorial import f1, verify_interval


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    torch.set_num_threads(6)
    device = torch.device("cpu")
    protocol = read_json(HERE / "protocol.json")
    data, _, _, development, _, panels, labels = load_development_inputs(PILOT / "fit", protocol)
    import pilot

    source = read_json(SOURCE / "source_spec.json")
    checkpoint = SOURCE / "trained/source_training/seed7/checkpoint.pth"
    receipt = read_json(SOURCE / "trained/training_verification.json")["7"]
    assert file_digest(checkpoint) == receipt["checkpoint_sha256"]
    assert file_digest(SOURCE / "source_spec.json") == receipt["source_spec_sha256"]
    with zipfile.ZipFile(SOURCE / "brri_raw_source_training.zip") as bundle:
        import hashlib
        manifest = bundle.read("results/manifest.csv")
        assert hashlib.sha256(manifest).hexdigest() == source["files"]["results/manifest.csv"]
    source_rows = list(csv.DictReader(manifest.decode("utf-8").splitlines()))
    chosen = {row["id"] for row in development}
    chosen.update(image for seed in protocol["draw_seeds"] for image in panels[str(seed)]["shifted"])
    pilot_rows = [row for row in read_csv(PILOT / "pilot_manifest.csv") if row["id"] in chosen]
    assert len(pilot_rows) == len(chosen)
    for left, right in (("raw_sha256", "byte_sha"), ("pixel_sha256", "pixel_sha")):
        assert {row[left] for row in source_rows}.isdisjoint(row[right] for row in pilot_rows)
    support = source["support"]
    healthy_fraction = support["train/healthy"] / (support["train/healthy"] + support["train/tungro"])
    protocol.update(experiment="raw_seed7_development_oracle", checkpoint_sha256=receipt["checkpoint_sha256"],
                    fixed_parameter_digest=receipt["fixed_parameter_digest"], layers={"deep": "layer3.0.bn1"},
                    target_blends=[0.25], expected_scored_states=10,
                    prior_healthy={**protocol["prior_healthy"], "matched": healthy_fraction},
                    source_training_spec_sha256=receipt["source_spec_sha256"], role="development")
    OUTPUT.mkdir()
    pilot.write_json(OUTPUT / "protocol.json", protocol)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["train_seed"] == 7 and state["class_to_index"] == {"healthy": 0, "tungro": 1}
    model = timm.create_model("resnet50", pretrained=False, num_classes=2)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.requires_grad_(False).eval()
    assert pilot.model_digest(model, exclude=pilot.bn_state(model)) == protocol["fixed_parameter_digest"]
    original = pilot.model_digest(model)
    attempts = OUTPUT / "attempts.jsonl"
    anchor, states, moments, draws = fit_grid(model, data, panels, labels, protocol, attempts, device)
    assert len(states) == 10 and pilot.model_digest(model) == original
    torch.save({"anchor": anchor, "states": states, "input_moments": moments}, OUTPUT / "bn_buffers.pt")
    scores, vectors = score_grid(model, data, development, anchor, states, protocol, OUTPUT, attempts, device)
    reference = vectors["source_only"]
    seed_scores = {method: np.stack([vectors[f"{seed}_deep_{method}_0.25"] for seed in protocol["draw_seeds"]])
                   for method in ("oracle", "pooled")}
    gaps = seed_scores["oracle"] - seed_scores["pooled"]
    avg = gaps.mean(0)
    result = {"primary": pilot.interval(avg[0], avg[1:]), "draws": draws, "scores": scores,
              "per_draw_gap": gaps[:, 0].tolist(), "source_macro_f1": float(reference[0]),
              "oracle_mean": float(seed_scores["oracle"][:, 0].mean()),
              "pooled_mean": float(seed_scores["pooled"][:, 0].mean()),
              "advance": passes_oracle_screen(seed_scores["oracle"][:, 0], seed_scores["pooled"][:, 0], reference[0], 0.02)
              and all(min(scores[f"{seed}_deep_oracle_0.25"]["recall"]) > 0 for seed in protocol["draw_seeds"])}
    y = np.array([int(row["label"]) for row in development])
    boot = pilot.group_draws(development, 10000, 8142)
    predictions = defaultdict(dict)
    for row in read_csv(OUTPUT / "predictions.csv"):
        assert row["id"] not in predictions[row["arm"]]
        prediction = int(row["prediction"])
        values = [float(row["logit_healthy"]), float(row["logit_tungro"])]
        assert np.isfinite(values).all() and prediction == np.argmax(values)
        predictions[row["arm"]][row["id"]] = prediction
    assert set(predictions) == states.keys()
    verified = {}
    for arm, values in predictions.items():
        assert values.keys() == {row["id"] for row in development}
        hits = np.eye(4, dtype=np.int16)[2 * y + [values[row["id"]] for row in development]]
        verified[arm] = np.r_[f1(hits.sum(0)), f1(boot @ hits)]
        verify_interval(scores[arm]["macro_f1"], verified[arm])
    recomputed = np.mean([verified[f"{s}_deep_oracle_0.25"] - verified[f"{s}_deep_pooled_0.25"]
                          for s in protocol["draw_seeds"]], axis=0)
    verify_interval(result["primary"], recomputed)
    pilot.restore(model, anchor)
    assert pilot.model_digest(model) == original
    result["verified_predictions"] = sum(map(len, predictions.values()))
    result["predictions_sha256"] = file_digest(OUTPUT / "predictions.csv")
    result["buffers_sha256"] = file_digest(OUTPUT / "bn_buffers.pt")
    pilot.write_json(OUTPUT / "summary.json", result)
    print(json.dumps({key: result[key] for key in ("primary", "per_draw_gap", "advance", "verified_predictions")}))


if __name__ == "__main__":
    main()
