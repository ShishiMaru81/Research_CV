"""Project the archived BRRI split and build the private Kaggle training input."""

from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import zipfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] / "Research_CV"
STUDY = HERE.parents[1]
DATASET = "brri_rice_disease_pest"
CLASSES = {"healthy", "tungro"}
WEIGHTS = HERE / "imagenet_resnet50_a1.safetensors"
PRETRAINED_SHA = "773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb"
SOURCE_FINGERPRINT_SHA = "7c8e4ef4912e60f03458b448be25ef1f69d4b305525142b1f65e6408a1923842"
PADDY_MANIFEST_SHA = "d96d792cd28de52329ba954fdaa26d3c72dfef98c1cbec6692fb5e4750d1fc67"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def exact_groups(rows):
    parents = {row["id"]: row["id"] for row in rows}

    def root(key):
        while key != parents[key]:
            key = parents[key]
        return key

    for field in ("byte_sha", "pixel_sha"):
        first = {}
        for row in rows:
            key = row["id"]
            group = row[field]
            if group not in first:
                first[group] = key
            parents[root(key)] = root(first[group])
    return {key: root(key) for key in parents}


def project():
    archived = REPO / "artifacts/manifest.csv"
    fingerprints = STUDY / "external_confirmation/audit_v3/domestic_fingerprints.json"
    paddy = HERE.parent / "kaggle_20261202/score.csv"
    if digest(fingerprints) != SOURCE_FINGERPRINT_SHA or digest(paddy) != PADDY_MANIFEST_SHA:
        raise ValueError("An archived dataset identity changed")
    source = [row for row in json.loads(fingerprints.read_text(encoding="utf-8"))
              if row["dataset"] == DATASET]
    groups = exact_groups(source)
    members = defaultdict(list)
    for row in source:
        members[groups[row["id"]]].append(row)
    by_path = {row["path"]: row for row in source}
    eligible = [row for row in read_csv(archived) if row["dataset"] == DATASET and
                row["mapped_class"] in CLASSES and row["split"] in {"train", "val"}]
    if len(eligible) != 715:
        raise ValueError("Unexpected historical BRRI support")
    prior = read_csv(paddy)
    for key, other in (("byte_sha", "raw_sha256"), ("pixel_sha", "pixel_sha256")):
        if not {row[key] for row in source}.isdisjoint(row[other] for row in prior):
            raise ValueError(f"Source and Paddy Doctor share {key}")
    ledger, kept, used, file_map = [], {}, set(), {}
    for row in sorted(eligible, key=lambda row: row["split"] != "train"):
        raw = row["image_path"].replace("\\", "/")
        fp = by_path[raw]
        group = groups[fp["id"]]
        cohort = members[group]
        file = REPO / raw
        if fp["label"] != row["mapped_class"] or fp["split"] != row["split"] or digest(file) != fp["byte_sha"]:
            raise ValueError(f"Source manifest mismatch for {raw}")
        if len({member["label"] for member in cohort}) != 1:
            reason = "conflicting_labels"
        elif any(member["split"] == "test" for member in cohort):
            reason = "archived_test_overlap"
        elif group in used:
            reason = "other_group_member"
        else:
            reason = "keep"
            used.add(group)
            path = f"source_images/{fp['id']}{file.suffix.lower()}"
            kept[raw] = {**row, "image_path": path, "group": group,
                         "raw_sha256": fp["byte_sha"], "pixel_sha256": fp["pixel_sha"]}
            file_map[path] = file
        ledger.append({"path": raw, "group": group, "split": row["split"], "label": row["mapped_class"],
                       "disposition": reason})
    manifest = [kept[key] for row in eligible if (key := row["image_path"].replace("\\", "/")) in kept]
    support = Counter(f'{row["split"]}/{row["mapped_class"]}' for row in manifest)
    if len(support) != 4 or len(file_map) != len(manifest):
        raise ValueError("Degenerate closed-set source split")
    return archived, manifest, support, ledger, file_map


def adapt_loader(path):
    old = (REPO / "src/data_loader.py").read_text(encoding="utf-8")
    replacements = {
        "if train_rows.empty or val_rows.empty or eval_rows.empty:": "if train_rows.empty or val_rows.empty or not eval_rows.empty:",
        "One or more loaders have no rows after filtering.": "Expected nonempty source train/val and zero test rows.",
        "_assert_no_leakage(train_rows, eval_rows)": "_assert_no_leakage(train_rows, val_rows)",
        'sorted(eval_rows["mapped_class"].unique().tolist())': 'sorted(val_rows["mapped_class"].unique().tolist())',
        "return train_loader, val_loader, eval_loader, meta.__dict__": "return train_loader, val_loader, None, meta.__dict__",
    }
    for before, after in replacements.items():
        if old.count(before) != 1:
            raise ValueError("Archived data loader changed")
        old = old.replace(before, after)
    path.write_text(old, encoding="utf-8", newline="\n")


def notebook(sha, path=None):
    path = path or HERE / "BRRI_Raw_Seed_Training.ipynb"
    spec_sha = digest(HERE / "source_spec.json")
    code = f"""from pathlib import Path, PurePosixPath
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

base = Path('/kaggle/input')
files = [file for file in base.rglob('*') if file.is_file()]
archives = [file for file in files if file.name == 'brri_raw_source_training.zip']
indexes = [file for file in files if file.name == 'source_spec.json']
destination = Path('/kaggle/temp/rice_raw_source')

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

if len(archives) == 1 and files == archives:
    if digest(archives[0]) != {sha!r}:
        raise ValueError('Unexpected source archive version')
    destination.mkdir(parents=True)
    with zipfile.ZipFile(archives[0]) as bundle:
        names = bundle.namelist()
        if len(set(names)) != len(names) or any(PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts for name in names):
            raise ValueError('Unexpected archive member')
        bundle.extractall(destination)
elif len(indexes) == 1 and not archives:
    index = indexes[0]
    if digest(index) != {spec_sha!r}:
        raise ValueError('Unexpected source specification')
    mount = index.parent
    spec = json.loads(index.read_text())
    manifest = mount / 'results/manifest.csv'
    if digest(manifest) != spec['files']['results/manifest.csv']:
        raise ValueError('Unexpected source manifest')
    with manifest.open(encoding='utf-8', newline='') as stream:
        images = {{row['image_path'] for row in csv.DictReader(stream)}}
    expected = set(spec['files']) | images | {{index.name}}
    if set(files) != {{mount / name for name in expected}}:
        raise ValueError('Unexpected additional files in the source mount')
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(mount, destination)
else:
    raise ValueError('Attach the single source-only BRRI bundle')
print('Mounted the locked source-only BRRI dataset', flush=True)
environment = {{**os.environ, 'HF_HUB_OFFLINE': '1', 'ALBUMENTATIONS_DISABLE_VERSION_CHECK': '1'}}
subprocess.run([sys.executable, '-B', '-u', str(destination / 'train_kaggle.py'), '--output', '/kaggle/working/source_training'],
               env=environment, check=True)
"""
    compile(code, "BRRI_Raw_Seed_Training.ipynb", "exec")
    nb = {"cells": [
        {"cell_type": "markdown", "id": "purpose", "metadata": {},
         "source": ["# BRRI raw-image seed replication\n", "\n",
                    "Attach the private source training archive and select a Kaggle GPU.\n"]},
        {"cell_type": "code", "id": "train", "execution_count": None, "metadata": {},
         "outputs": [], "source": code.splitlines(keepends=True)},
    ], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    write_json(path, nb)


def main():
    if digest(WEIGHTS) != PRETRAINED_SHA:
        raise ValueError("Unexpected ImageNet checkpoint version")
    archived, manifest, support, ledger, file_map = project()
    write_csv(HERE / "source_curation.csv", ledger)
    dispositions = Counter(row["disposition"] for row in ledger)
    with TemporaryDirectory(dir=HERE, prefix="brri_stage_") as temp:
        stage = Path(temp)
        for directory in ("src", "results"):
            (stage / directory).mkdir()
        adapt_loader(stage / "src/data_loader.py")
        training_files = {"src/train.py": REPO / "src/train.py", "src/utils.py": REPO / "src/utils.py",
                          "config.yaml": REPO / "config.yaml", "train_kaggle.py": HERE / "train_kaggle.py",
                          WEIGHTS.name: WEIGHTS, "src/data_loader.py": stage / "src/data_loader.py",
                          "results/manifest.csv": stage / "results/manifest.csv"}
        write_csv(stage / "results/manifest.csv", manifest)
        spec = {
            "archived_source_manifest_sha256": digest(archived), "domestic_fingerprints_sha256": SOURCE_FINGERPRINT_SHA,
            "paddy_score_manifest_sha256": PADDY_MANIFEST_SHA, "support": support, "source_curation": dispositions,
            "training_seeds": [7, 42], "split_seed": 42, "protocol_sha256": digest(HERE / "PROTOCOL.md"),
            "files": {name: digest(file) for name, file in training_files.items()},
        }
        write_json(HERE / "source_spec.json", spec)
        archive = HERE / "brri_raw_source_training.zip"
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as bundle:
            for name, path in {**training_files, **file_map, "source_spec.json": HERE / "source_spec.json"}.items():
                bundle.write(path, name)
    notebook(digest(archive))
    print(json.dumps({"support": support, "dispositions": dispositions, "archive_sha256": digest(archive)}, indent=2))


if __name__ == "__main__":
    main()
