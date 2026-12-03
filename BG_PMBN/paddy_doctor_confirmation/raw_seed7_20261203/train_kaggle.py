"""Run the two source-only training seeds with an offline ImageNet initialization."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time

import timm
import torch

from src import train as historical
from src import data_loader
from src.utils import load_config, set_seed


DATASET = "brri_rice_disease_pest"
CLASSES = ["healthy", "tungro"]
SEEDS = (7, 42)
TAG = "paddy-raw-source-replication"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def verify_inputs(root):
    specification = json.loads((root / "source_spec.json").read_text(encoding="utf-8"))
    for name, expected in specification["files"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Changed source input {name}")
    manifest = root / "results/manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {row["dataset"] for row in rows} != {DATASET} or {row["split"] for row in rows} != {"train", "val"}:
        raise ValueError("The source bundle must contain BRRI train and validation only")
    supports = Counter(f'{row["split"]}/{row["mapped_class"]}' for row in rows)
    if supports != specification["support"] or len(rows) != len({row["group"] for row in rows}):
        raise ValueError("The training support or image-group membership changed")
    images = {row["image_path"] for row in rows}
    files = {path.relative_to(root).as_posix() for path in (root / "source_images").iterdir()}
    if images != files or len(images) != len(rows):
        raise ValueError("Unexpected source image inputs")
    for row in rows:
        if digest(root / row["image_path"]) != row["raw_sha256"]:
            raise ValueError("Unexpected source image digest")
    return specification


def build_model(model_name, num_classes, pretrained=True):
    overlay = {"file": str(Path("imagenet_resnet50_a1.safetensors").resolve())}
    return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes,
                             pretrained_cfg_overlay=overlay if pretrained else None)


def configure_seed(seed):
    def seeded_transform(image_size, augmentation):
        transform = data_loader.build_train_transform(image_size, augmentation)
        transform.set_random_seed(seed)
        return transform

    historical.build_train_transform = seeded_transform
    historical.build_model = build_model


def smoke():
    set_seed(SEEDS[0])
    configure_seed(SEEDS[0])
    model = build_model("resnet50", len(CLASSES))
    if model.fc.out_features != 2 or model.bn1.num_batches_tracked.item() != 375525:
        raise RuntimeError("Wrong ImageNet initialization or classifier head")
    loaders = historical.make_loaders(
        [DATASET], DATASET, CLASSES, manifest_path="results/manifest.csv",
        aug_pipeline=historical.build_train_transform(224, "default"), train_seed=SEEDS[0],
    )
    images, labels, _ = next(iter(loaders[0]))
    if labels.unique().numel() != len(CLASSES) or images.shape != (32, 3, 224, 224) or loaders[2] is not None:
        raise RuntimeError("The source loader smoke check failed")
    print("Verified offline model initialization and the source-only loader", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    args = cli.parse_args()
    root = args.source.resolve()
    os.chdir(root)
    specification = verify_inputs(root)
    if args.smoke:
        smoke()
        return
    if args.output is None or not torch.cuda.is_available():
        cli.error("Set a Kaggle GPU accelerator and provide an output directory")
    output = args.output.resolve()
    output.mkdir(parents=True)
    config = load_config()
    config["results_root"] = str(root / "results")
    environment = {name: version(name) for name in
                   ("torch", "torchvision", "timm", "albumentations", "numpy", "pandas", "safetensors", "scikit-learn")}
    environment.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), python=os.sys.version.split()[0])
    for seed in SEEDS:
        attempt = output / f"seed{seed}"
        attempt.mkdir()
        start = time.perf_counter()
        configure_seed(seed)
        try:
            checkpoint, report = historical.train(
                "resnet50", [DATASET], CLASSES, config, eval_dataset=DATASET, run_tag=TAG,
                augmentation="default", train_seed=seed, split_seed=42,
            )
            scores = [r["val_macro_f1"] for r in report["history"]]
            if not scores or not all(math.isfinite(value) for value in scores):
                raise ValueError("Invalid validation history")
            saved = attempt / "checkpoint.pth"
            checkpoint.replace(saved)
            report["checkpoint_path"] = saved.name
            write_json(attempt / "history.json", report)
            write_json(attempt / "receipt.json", {
                "status": "completed", "seed": seed, "split_seed": 42, "mode": "raw",
                "checkpoint_sha256": digest(saved), "history_sha256": digest(attempt / "history.json"),
                "best_epoch": scores.index(max(scores)) + 1, "source_spec_sha256": digest(root / "source_spec.json"),
                "support": specification["support"], "environment": environment,
                "seconds": time.perf_counter() - start,
            })
        except Exception as error:
            write_json(attempt / "receipt.json", {"status": "failed", "seed": seed, "error": repr(error),
                                                "seconds": time.perf_counter() - start})
            raise
        print(f"Archived raw source checkpoint seed {seed}.", flush=True)


if __name__ == "__main__":
    main()
