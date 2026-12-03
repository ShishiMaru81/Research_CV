"""Verify Kaggle checkpoints and evaluate both seeds with the locked Paddy Doctor runner."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import timm
import torch


HERE = Path(__file__).resolve().parent
TRAINED = HERE / "trained"
ADAPTATION = HERE / "adaptation"
SEEDS = (7, 42)
TAG = "paddy-raw-source-replication"
sys.path.insert(0, str(HERE.parent / "replication_20261203"))
import run_replication as locked


verify = locked.verify
digest = verify.digest
write_json = locked.write_json


def verify_training(folder, seed, source):
    receipt = verify.read_json(folder / "receipt.json")
    log = verify.read_json(folder / "history.json")
    checkpoint = folder / "checkpoint.pth"
    if ((receipt["status"], receipt["seed"], receipt["split_seed"], receipt["mode"]) != ("completed", seed, 42, "raw")
            or receipt["source_spec_sha256"] != digest(HERE / "source_spec.json")
            or receipt["support"] != source["support"] or receipt["checkpoint_sha256"] != digest(checkpoint)
            or receipt["history_sha256"] != digest(folder / "history.json") or not receipt["environment"]["cuda"]):
        raise ValueError(f"Invalid Kaggle training receipt for seed {seed}")
    rows = log["history"]
    values = [row["val_macro_f1"] for row in rows]
    if (not 1 <= len(rows) <= 30 or [r["epoch"] for r in rows] != list(range(1, len(rows) + 1))
            or not all(math.isfinite(value) and 0 <= value <= 1 for value in values)
            or log["best_val_macro_f1"] != max(values) or receipt["best_epoch"] != values.index(max(values)) + 1):
        raise ValueError(f"Invalid training history for seed {seed}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected = {"train_seed": seed, "seed": seed, "split_seed": 42, "model_name": "resnet50",
                "train_datasets": ["brri_rice_disease_pest"], "eval_dataset": "brri_rice_disease_pest",
                "class_to_index": {"healthy": 0, "tungro": 1}, "classes": ["healthy", "tungro"],
                "augmentation": "default", "run_tag": TAG, "best_val_macro_f1": max(values)}
    if any(state.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Mismatched source checkpoint metadata for seed {seed}")
    return receipt, log, checkpoint, state["model_state_dict"]


def import_output(path):
    expected = {f"source_training/seed{seed}/{name}" for seed in SEEDS
                for name in ("checkpoint.pth", "history.json", "receipt.json")}
    with zipfile.ZipFile(path) as bundle:
        names = [entry.filename for entry in bundle.infolist() if not entry.is_dir()]
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError("Unexpected committed Kaggle output membership")
        TRAINED.mkdir()
        with (TRAINED / "kaggle_training_output.zip").open("xb") as stream, path.open("rb") as original:
            shutil.copyfileobj(original, stream)
        bundle.extractall(TRAINED, names)
    prepare()


def prepare():
    parent = locked.ORIGINAL
    original = parent / "protocol.json"
    if digest(original) != locked.PARENT_PROTOCOL_SHA:
        raise ValueError("Original Paddy Doctor protocol changed")
    protocol = verify.read_json(original)
    build = verify.read_json(parent / "build_receipt.json")
    source = verify.read_json(HERE / "source_spec.json")
    if source["protocol_sha256"] != digest(HERE / "PROTOCOL.md"):
        raise ValueError("Training protocol changed")
    original_runtime = HERE.parent / "results_20261202/paddy_fit/runtime"
    sys.path.insert(0, str(original_runtime))
    import pilot

    torch.set_num_threads(2)
    observed = {}
    for seed in SEEDS:
        receipt, history, checkpoint, tensors = verify_training(TRAINED / f"source_training/seed{seed}", seed, source)
        model = timm.create_model("resnet50", pretrained=False, num_classes=2)
        model.load_state_dict(tensors, strict=True)
        if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError(f"Non-finite checkpoint tensor for seed {seed}")
        fixed = pilot.model_digest(model, exclude=pilot.bn_state(model))
        if fixed in {protocol["fixed_parameter_digest"], *(r["fixed_parameter_digest"] for r in observed.values())}:
            raise ValueError("The replication checkpoints must have distinct learned parameters")
        release = ADAPTATION / f"seed{seed}/locked"
        runtime = release / "runtime"
        runtime.mkdir(parents=True)
        shutil.copyfile(checkpoint, runtime / "checkpoint.pth")
        for name, identity in build["runtime"].items():
            if name == "checkpoint.pth":
                continue
            path = original_runtime / name
            if digest(path) != identity:
                raise ValueError(f"Original adaptation module changed: {name}")
            if name != "pilot.py":
                shutil.copyfile(path, runtime / name)
                continue
            code = path.read_text(encoding="utf-8")
            for before, after in [
                ("if sha256(checkpoint) != CHECKPOINT_SHA:", f"if sha256(checkpoint) != {receipt['checkpoint_sha256']!r}:"),
                ("pinned Week 12 source checkpoint", f"pinned raw training seed-{seed} checkpoint"),
                ("list(CLASSES), 42, 42, \"default\"", f'list(CLASSES), {seed}, 42, "default"'),
            ]:
                if code.count(before) != 1:
                    raise ValueError("Cannot isolate checkpoint loading guard")
                code = code.replace(before, after)
            (runtime / name).write_text(code, encoding="utf-8", newline="\n")
        for role in ("calibration", "score"):
            manifest = parent / f"{role}.csv"
            if digest(manifest) != protocol[f"{role}_manifest_sha256"]:
                raise ValueError("Original cohort changed")
            shutil.copyfile(manifest, release / manifest.name)
        write_json(release / "protocol.json", {
            **protocol, "experiment": f"paddy_raw_seed{seed}_controlled_replication",
            "fixed_parameter_digest": fixed, "checkpoint_sha256": receipt["checkpoint_sha256"],
            "source_train_seed": seed, "source_training_variant": "raw",
            "training_source_spec_sha256": receipt["source_spec_sha256"],
            "parent_protocol_sha256": locked.PARENT_PROTOCOL_SHA,
        })
        write_json(release / "build_receipt.json", {
            **build, "protocol_sha256": digest(release / "protocol.json"),
            "runtime": {file.name: digest(file) for file in sorted(runtime.iterdir())},
        })
        observed[str(seed)] = {**receipt, "fixed_parameter_digest": fixed,
                               "best_val_macro_f1": history["best_val_macro_f1"], "epochs": len(history["history"])}
    write_json(TRAINED / "training_verification.json", observed)
    print(json.dumps(observed, indent=2), flush=True)


def evaluate(seed, role):
    if not (TRAINED / "training_verification.json").is_file():
        raise ValueError("Verify both source checkpoints before adapting")
    seed_dir = ADAPTATION / f"seed{seed}"
    if role == "score" and any(not (ADAPTATION / f"seed{other}/results/fit_verification.json").is_file()
                               for other in SEEDS):
        raise ValueError("Freeze both sets of calibration states before scoring")
    locked.RELEASE = seed_dir / "locked"
    locked.RUN = seed_dir / "results"
    locked.run(role)


def compare():
    release = ADAPTATION / "seed7/locked"
    protocol = verify.read_json(release / "protocol.json")
    rows = verify.read_csv(release / "score.csv")
    y = np.array([protocol["classes"].index(row["label"]) for row in rows])
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    draws = np.zeros((protocol["bootstrap_draws"], len(rows)), dtype=np.float32)
    for label in range(2):
        indices = np.flatnonzero(y == label)
        probabilities = np.full(len(indices), 1 / len(indices))
        draws[:, indices] = rng.multinomial(len(indices), probabilities, size=len(draws))
    effects = {}
    results = {}
    for seed in SEEDS:
        folder = ADAPTATION / f"seed{seed}/results"
        receipt = verify.read_json(folder / "verification.json")
        score = folder / "paddy_score"
        predictions, summary = score / "predictions.csv", score / "summary.json"
        if digest(predictions) != receipt["predictions_sha256"] or digest(summary) != receipt["summary_sha256"]:
            raise ValueError("Scoring outputs changed after verification")
        predictions_by_arm = defaultdict(dict)
        with predictions.open(encoding="utf-8", newline="") as stream:
            for line in csv.DictReader(stream):
                predictions_by_arm[line["arm"]][line["id"]] = int(line["prediction"])
        result = verify.read_json(summary)
        arm_scores = {}
        for arm in ["source_only", *(f"{n}_deep_pooled" for n in protocol["calibration_seeds"])]:
            guesses = np.array([predictions_by_arm[arm][row["id"]] for row in rows])
            indicators = np.eye(4, dtype=np.float32)[2 * y + guesses]
            arm_scores[arm] = np.r_[verify.f1(indicators.sum(0).astype(np.int64)),
                                    verify.f1((draws @ indicators).astype(np.int64))]
        adapted = np.stack([arm_scores[f"{n}_deep_pooled"] for n in protocol["calibration_seeds"]])
        effects[seed] = adapted.mean(0) - arm_scores["source_only"]
        verify.verify_interval(result["paired_contrasts"]["deep_pooled_vs_source"], effects[seed])
        results[str(seed)] = {"condition_means": result["condition_means"], "paired_contrasts": result["paired_contrasts"],
                              "summary_sha256": receipt["summary_sha256"]}
    diff = effects[7] - effects[42]
    write_json(ADAPTATION / "comparison.json", {
        "results": results, "seed7_minus_seed42_pooled_effect": {"estimate": float(diff[0]),
                                                                "ci95": np.quantile(diff[1:], [0.025, 0.975]).tolist()},
        "bootstrap_draws": len(draws), "score_groups": len(y),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    ingest = actions.add_parser("import")
    ingest.add_argument("archive", type=Path)
    actions.add_parser("prepare")
    for stage in ("fit", "score"):
        stage_parser = actions.add_parser(stage)
        stage_parser.add_argument("seed", type=int, choices=SEEDS)
    actions.add_parser("compare")
    args = parser.parse_args()
    if args.command == "import":
        import_output(args.archive)
    elif args.command == "prepare":
        prepare()
    elif args.command == "compare":
        compare()
    else:
        evaluate(args.seed, args.command)
