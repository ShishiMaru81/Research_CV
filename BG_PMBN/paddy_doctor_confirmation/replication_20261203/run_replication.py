"""Repeat the registered Paddy Doctor comparison with the SAM seed-1337 checkpoint."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
from tempfile import TemporaryDirectory
import zipfile

import cv2
import torch


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "kaggle_20261202"
RELEASE = HERE / "locked"
RUN = HERE / "results"
MODEL_ARCHIVE = HERE.parents[2] / "Research_CV" / "sam_leaf_seed1337_checkpoints (1).zip"
MODEL_MEMBER = ("checkpoints/resnet50__train-brri_rice_disease_pest__run-to-riceleafbd"
                "__classes-healthy+tungro__mask-sam_leaf__seed1337.pth")
MODEL_SHA = "19eb7b990ba1929149b59f8f92a0859e84a8b12a2830bb53e5c0846c9c9ba1c1"
MODEL_ARCHIVE_SHA = "d84f7bebb9e7ba41285dad4d8143fdf63df9c4bc296a53f6bae4311950997d51"
PARENT_PROTOCOL_SHA = "737ffdcf63f75fa72b466b0d129dbaca9473458e7af43d5130ed75bd46f35637"
sys.path.insert(0, str(HERE.parent))
import verify_paddy_outputs as verify


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def lock():
    original_protocol = ORIGINAL / "protocol.json"
    if verify.digest(original_protocol) != PARENT_PROTOCOL_SHA or verify.digest(MODEL_ARCHIVE) != MODEL_ARCHIVE_SHA:
        raise ValueError("Unexpected original protocol or source checkpoint archive")
    protocol = verify.read_json(original_protocol)
    parent = verify.read_json(ORIGINAL / "build_receipt.json")
    runtime = RELEASE / "runtime"
    runtime.mkdir(parents=True)
    with zipfile.ZipFile(MODEL_ARCHIVE) as archive:
        if archive.namelist().count(MODEL_MEMBER) != 1:
            raise ValueError("Missing or repeated registered checkpoint member")
        checkpoint = runtime / "checkpoint.pth"
        with archive.open(MODEL_MEMBER) as source, checkpoint.open("xb") as dest:
            shutil.copyfileobj(source, dest)
    if verify.digest(checkpoint) != MODEL_SHA:
        raise ValueError("Unexpected seed-1337 checkpoint digest")
    metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected_tag = "to-riceleafbd__classes-healthy+tungro__mask-sam_leaf"
    if metadata["seed"] != 1337 or metadata["run_tag"] != expected_tag:
        raise ValueError("Unexpected SAM source training lineage")
    original_runtime = HERE.parent / "results_20261202" / "paddy_fit" / "runtime"
    for name, sha in parent["runtime"].items():
        if name == "checkpoint.pth":
            continue
        source = original_runtime / name
        if verify.digest(source) != sha:
            raise ValueError(f"Unexpected original runtime file {name}")
        if name != "pilot.py":
            shutil.copyfile(source, runtime / name)
            continue
        code = source.read_text(encoding="utf-8")
        for old, new in [
            ("if sha256(checkpoint) != CHECKPOINT_SHA:", f"if sha256(checkpoint) != {MODEL_SHA!r}:"),
            ("pinned Week 12 source checkpoint", "pinned SAM seed-1337 source checkpoint"),
            ("list(CLASSES), 42, 42, \"default\"", "list(CLASSES), 1337, 42, \"default\""),
        ]:
            if code.count(old) != 1:
                raise ValueError("Cannot isolate the original checkpoint validation")
            code = code.replace(old, new)
        (runtime / name).write_text(code, encoding="utf-8", newline="\n")
    sys.path.insert(0, str(runtime))
    import pilot

    model = pilot.load_model(checkpoint, torch.device("cpu"))
    fixed = pilot.model_digest(model, exclude=pilot.bn_state(model))
    if fixed == protocol["fixed_parameter_digest"]:
        raise ValueError("Replication checkpoint must have different learned parameters")
    protocol.update(experiment="paddy_doctor_deep_pooled_replication_sam1337_v1",
                    checkpoint_sha256=MODEL_SHA, fixed_parameter_digest=fixed,
                    source_train_seed=1337, source_training_variant="SAM-masked",
                    parent_protocol_sha256=PARENT_PROTOCOL_SHA, source_archive_sha256=MODEL_ARCHIVE_SHA,
                    source_checkpoint_member=MODEL_MEMBER, frozen_design_sha256=verify.digest(HERE / "PROTOCOL.md"))
    for role in ("calibration", "score"):
        manifest = ORIGINAL / f"{role}.csv"
        if verify.digest(manifest) != protocol[f"{role}_manifest_sha256"]:
            raise ValueError(f"Original {role} manifest changed")
        shutil.copyfile(manifest, RELEASE / manifest.name)
    write_json(RELEASE / "protocol.json", protocol)
    write_json(RELEASE / "build_receipt.json", {
        "protocol_sha256": verify.digest(RELEASE / "protocol.json"),
        "bundles": parent["bundles"],
        "runtime": {file.name: verify.digest(file) for file in sorted(runtime.iterdir())},
    })
    print(f"Locked protocol {verify.digest(RELEASE / 'protocol.json')}", flush=True)


def extract_input(role, temp, protocol_path, build):
    archive_path = ORIGINAL / f"paddy_{role}.zip"
    if verify.digest(archive_path) != build["bundles"][role]:
        raise ValueError(f"Unexpected original {role} archive")
    with zipfile.ZipFile(archive_path) as archive:
        names = [name for name in archive.namelist() if not name.startswith("runtime/")]
        if len(names) != len(set(names)) or any(PurePosixPath(name).is_absolute()
                or ".." in PurePosixPath(name).parts for name in names):
            raise ValueError("Unexpected archive member")
        archive.extractall(temp, names)
    shutil.copyfile(protocol_path, temp / "protocol.json")


def pack(output, destination, prefix):
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in sorted(output.rglob("*")):
            if item.is_file():
                archive.write(item, f"{prefix}/{item.relative_to(output).as_posix()}")


def run(role):
    protocol_path = RELEASE / "protocol.json"
    protocol = verify.read_json(protocol_path)
    build = verify.read_json(RELEASE / "build_receipt.json")
    if verify.digest(protocol_path) != build["protocol_sha256"]:
        raise ValueError("Unexpected replication protocol")
    verify.RELEASE = RELEASE
    runtime = RELEASE / "runtime"
    for name, sha in build["runtime"].items():
        if verify.digest(runtime / name) != sha:
            raise ValueError(f"Unexpected replication runtime file {name}")
    sys.path.insert(0, str(runtime))
    import paddy_confirm

    device = torch.device("cpu")
    fit_dir = RUN / "paddy_fit"
    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    torch.manual_seed(42)
    RUN.mkdir(exist_ok=True)
    if role == "score":
        verify.verify_fit(fit_dir, protocol, build)
    with TemporaryDirectory(dir=RUN, prefix=f"{role}_input_") as temp:
        data = Path(temp)
        input_role = "calibration" if role == "fit" else "score"
        extract_input(input_role, data, protocol_path, build)
        if role == "fit":
            paddy_confirm.fit(data, runtime, fit_dir, build["protocol_sha256"], device)
            pack(fit_dir, RUN / "paddy_fit_v1.zip", "paddy_fit")
        else:
            output = RUN / "paddy_score"
            paddy_confirm.score(data, fit_dir, output, build["protocol_sha256"], device)
            pack(output, RUN / "paddy_score_output.zip", "paddy_score")
    if role == "fit":
        verify.verify_fit(fit_dir, protocol, build)
    else:
        verify.verify_score(output, protocol, build)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "fit", "score"))
    args = parser.parse_args()
    if args.stage == "lock":
        lock()
    else:
        run(args.stage)
