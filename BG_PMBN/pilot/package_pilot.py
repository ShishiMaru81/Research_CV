"""Freeze the reviewed pilot into separate Kaggle fit and score inputs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import cv2

from curate import (
    CHECKPOINT, CHECKPOINT_SHA, CLASSES, MANIFEST_SHA, SIZE, SOURCE, TARGET, check_roles,
    load_rgb, make_panels, payload_sha256, read_csv, save_png, sha256, write_csv, write_json,
)
from fresh_masks import MOBILE_SAM_REVISION, MOBILE_SAM_SHA


SEEDS = [101, 202, 303]
ROOT = Path(__file__).resolve().parent
ROLE_FIELDS = ("id", "group", "role")
ATTRIBUTION = """\
Pilot images derive from the frozen Research_CV manifest. Check dataset releases for terms.
RiceLeafBD (Rimi et al.) https://data.mendeley.com/datasets/kx9rx8p2mz/1
RiceLeafBD paper https://arxiv.org/abs/2501.08912
Dhan-Shomadhan (Hossain et al.) https://data.mendeley.com/datasets/znsxdctwtt/1
BRRI (source weights) https://data.mendeley.com/datasets/vwv3nry3wr/1
Original benchmark and weights by Anindya Paul https://zenodo.org/records/21787018
Archive cutout provenance https://github.com/ChaoningZhang/MobileSAM
All image copies are intended for the private research pilot.
"""


def bundle_index(folder, kind):
    files = {item.relative_to(folder).as_posix(): sha256(item)
             for item in sorted(folder.rglob("*")) if item.is_file()}
    write_json(folder / f"pilot_{kind}_bundle.json", {"role": kind, "files": files})


def zip_tree(folder, archive):
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=2) as zip_file:
        for item in sorted(folder.rglob("*")):
            if item.is_file():
                zip_file.write(item, item.relative_to(folder).as_posix())
    with ZipFile(archive) as zip_file:
        if zip_file.testzip() is not None:
            raise ValueError(f"Corrupted output {archive}")


def export(repo, screen, review, donor_review, decisions, output):
    rows = json.loads((screen / "screen.json").read_text())
    by_id = {row["id"]: row for row in rows}
    decision = json.loads(decisions.read_text())
    mask_candidates = read_csv(review / "mask_candidates.csv")
    mask_reject = set(decision["mask_reject_ids"])
    if not mask_reject <= {row["id"] for row in mask_candidates}:
        raise ValueError("Review refers to an unknown mask ID")
    checked_masks = set(decision["visually_reviewed_mask_ids"])
    automated_pass = {row["id"] for row in mask_candidates if not row["mask_rejection"]}
    if not checked_masks <= automated_pass or not mask_reject <= checked_masks:
        raise ValueError("Invalid scope for the visual mask review")
    mask_ok = checked_masks - mask_reject
    mask_run = json.loads((review / "mask_run.json").read_text())
    if mask_run["revision"] != MOBILE_SAM_REVISION or mask_run["weight_sha256"] != MOBILE_SAM_SHA:
        raise ValueError("The pilot requires the verified fresh MobileSAM mask run")
    expected_mask_ids = {row["id"] for row in rows if row["role"] in {"adapt", "development"}}
    if {row["id"] for row in mask_candidates} != expected_mask_ids:
        raise ValueError("The prepared masks do not cover the planned fit and development roles")
    gate_path = screen / "capture_guard_edges.csv"
    capture_edges = read_csv(gate_path)
    captures = {row[k] for row in capture_edges for k in ("id_a", "id_b")}
    if not captures or not captures <= by_id.keys():
        raise ValueError("Missing pre-score evidence for the supplemental capture screen")
    mask_ok -= captures
    donor_index = read_csv(donor_review / "donor_candidates.csv")
    verified_donors = []
    for role, numbers in decision["donor_candidate_numbers"].items():
        if role not in {"adapt", "development"} or len(numbers) < 8:
            raise ValueError("The pilot needs at least eight reviewed donors in each bank")
        for number in numbers:
            if not 1 <= number <= len(donor_index):
                raise ValueError("Unknown reviewed donor number")
            item = donor_index[number - 1]
            verified_donors.append({**by_id[item["id"]], **item, "bank": role, "role": "donors"})
    check_roles(verified_donors)
    if set(decision["donor_candidate_numbers"]) != {"adapt", "development"}:
        raise ValueError("Both background donor banks are required")

    source = [row for row in rows if row["dataset"] == SOURCE and row["split"] == "train"
              and row["label"] in CLASSES]
    target = [row for row in rows if row["role"] == "adapt" and row["id"] not in captures]
    measured_priors = {"matched": sum(r["label"] == CLASSES[0] for r in source) / len(source),
                       "shifted": sum(r["label"] == CLASSES[0] for r in target) / len(target)}
    accepted = {r["id"]: CLASSES.index(r["label"]) for r in target if r["id"] in mask_ok}
    try:
        size = 96
        panels = make_panels(accepted, SEEDS, size, measured_priors)
    except ValueError:
        size = 64
        panels = make_panels(accepted, SEEDS, size, measured_priors)

    selected = set().union(*(ids for panel in panels.values() for ids in panel.values()))
    adapt = sorted((row for row in target if row["id"] in selected), key=lambda r: r["id"])
    dev = sorted((row for row in rows if row["role"] == "development" and row["id"] not in captures),
                 key=lambda r: r["id"])
    test = sorted((row for row in rows if row["role"] == "test" and row["id"] not in captures),
                  key=lambda r: r["id"])
    local_roles = adapt + dev + test + verified_donors
    check_roles(local_roles)
    for row in local_roles:
        if sha256(repo / by_id[row["id"]]["path"]) != by_id[row["id"]]["byte_sha"]:
            raise ValueError(f"An original image changed after screening: {row['id']}")
    for role, subset in (("adapt", adapt), ("development", dev), ("test", test)):
        if {r["label"] for r in subset} != set(CLASSES) or len(subset) < 10:
            raise ValueError(f"Insufficient class support in {role}")

    output.mkdir(parents=True, exist_ok=False)
    fit_dir = output / "fit"
    fit_dir.mkdir()
    score_dir = output / "score"
    score_dir.mkdir()
    write_csv(fit_dir / "adapt.csv", adapt, ROLE_FIELDS)
    write_csv(fit_dir / "oracle_labels.csv", [{"id": r["id"], "label": accepted[r["id"]]}
                                              for r in adapt], ("id", "label"))
    write_csv(fit_dir / "development.csv",
              [{**r, "label": CLASSES.index(r["label"]), "mask_ok": int(r["id"] in mask_ok)}
               for r in dev], ROLE_FIELDS + ("label", "mask_ok"))
    write_csv(fit_dir / "donors.csv", verified_donors, ROLE_FIELDS + ("bank",))
    write_json(fit_dir / "panels.json", panels)
    write_csv(score_dir / "score.csv", [{**r, "label": CLASSES.index(r["label"])} for r in test],
              ROLE_FIELDS + ("label",))

    for subdir in ("raw", "masks", "donors"):
        (fit_dir / subdir).mkdir()
    for row in adapt + dev:
        name = f"{row['id']}.png"
        shutil.copyfile(review / "raw" / name, fit_dir / "raw" / name)
        if row["id"] in mask_ok:
            shutil.copyfile(review / "masks" / name, fit_dir / "masks" / name)
    for row in verified_donors:
        name = f"{row['id']}.png"
        shutil.copyfile(donor_review / "donors" / name, fit_dir / "donors" / name)
    for row in test:
        raw = load_rgb(repo / row["path"])
        save_png(score_dir / "raw" / f"{row['id']}.png", cv2.resize(raw, (SIZE, SIZE)))
    if sha256(repo / CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError("Week 12 checkpoint changed since the audit")
    shutil.copyfile(repo / CHECKPOINT, fit_dir / "checkpoint.pth")
    for name in ("pilot.py", "curate.py"):
        shutil.copyfile(ROOT / name, fit_dir / name)

    config = {"schema": 1, "task": f"{SOURCE}__to__{TARGET}", "seed": 42, "classes": list(CLASSES),
              "checkpoint_sha256": CHECKPOINT_SHA, "legacy_manifest_sha256": MANIFEST_SHA,
              "group_manifest_sha256": sha256(screen / "group_manifest.csv"),
              "capture_guard_sha256": sha256(gate_path),
              "review_decisions_sha256": sha256(decisions),
              "prior_healthy": measured_priors, "groups_per_panel": size, "draw_seeds": SEEDS,
              "batch_size": 32, "bootstrap_draws": 10000, "bootstrap_seed": 8142,
              "mask_origin": "Fresh MobileSAM binary masks on orientation-corrected 224-pixel images",
              "segmentation_revision": MOBILE_SAM_REVISION,
              "segmentation_weight_sha256": MOBILE_SAM_SHA,
              "mask_run_sha256": sha256(review / "mask_run.json"),
              "fit_payload_sha256": payload_sha256(fit_dir, "fit"),
              "score_payload_sha256": payload_sha256(score_dir, "score"),
              "adapt_sha256": sha256(fit_dir / "adapt.csv"),
              "panels_sha256": sha256(fit_dir / "panels.json"),
              "score_manifest_sha256": sha256(score_dir / "score.csv")}
    for kind, directory in (("fit", fit_dir), ("score", score_dir)):
        write_json(directory / "protocol.json", config)
        (directory / "ATTRIBUTION.txt").write_text(ATTRIBUTION, encoding="utf-8")
        bundle_index(directory, kind)
        zip_tree(directory, output / f"rice_bn_pilot_{kind}.zip")

    manifest_fields = ("id", "group", "role", "bank", "dataset", "split", "label", "path",
                       "byte_sha", "pixel_sha", "x", "y", "side")
    write_csv(output / "pilot_manifest.csv", local_roles, manifest_fields)
    shutil.copyfile(gate_path, output / "capture_guard_edges.csv")
    write_csv(output / "capture_exclusions.csv", [by_id[i] for i in sorted(captures)],
              manifest_fields)
    write_csv(output / "mask_exclusions.csv",
              [{**r, "mask_rejection": (r["mask_rejection"] or
                                       ("capture_guard" if r["id"] in captures else "") or
                                       ("visual_review" if r["id"] in mask_reject else "outside_review_pool"))}
               for r in mask_candidates if r["id"] not in mask_ok],
              ("id", "role", "label", "path", "mask_fraction", "mask_rejection"))
    summary = {"release": output.name, "candidate_screen": screen.name,
               "counts": dict(Counter(f"{r['role']}:{r['label']}" for r in local_roles)),
               "accepted_adaptation_masks": dict(Counter(accepted.values())),
               "development_mask_count": sum(row["id"] in mask_ok for row in dev),
               "supplemental_capture_exclusions": len(captures),
               "donors": dict(Counter(d["bank"] for d in verified_donors)),
               "source_train_prior_includes_checkpoint_exposures": True,
               "fit_bundle_sha256": sha256(output / "rice_bn_pilot_fit.zip"),
               "score_bundle_sha256": sha256(output / "rice_bn_pilot_score.zip"),
               "protocol": config}
    write_json(output / "release_summary.json", summary)
    print(json.dumps(summary, indent=2))


NOTEBOOK_SETUP = """\
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile


INPUT = Path('/kaggle/input')
TEMP = Path('/kaggle/temp')
WORKING = Path('/kaggle/working')


def sha256(file):
    with file.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def open_bundle(role):
    marker = f'pilot_{role}_bundle.json'
    walked = list(INPUT.rglob(marker))
    if len(walked) == 1:
        root = walked[0].parent
    else:
        archives = list(INPUT.rglob(f'rice_bn_pilot_{role}.zip'))
        if len(walked) or len(archives) != 1:
            raise RuntimeError(f'Attach exactly one private {role} input dataset.')
        root = TEMP / f'rice_bn_{role}'
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archives[0]) as archive:
            names = [Path(member.filename) for member in archive.infolist()]
            if any(name.is_absolute() or '..' in name.parts for name in names):
                raise ValueError('Unsafe archive path')
            archive.extractall(root)
    other = 'score' if role == 'fit' else 'fit'
    if list(INPUT.rglob(f'pilot_{other}_bundle.json')) or list(INPUT.rglob(f'rice_bn_pilot_{other}.zip')):
        raise RuntimeError(f'Remove the {other} data mount from this notebook.')
    index = json.loads((root / marker).read_text())
    if index['role'] != role:
        raise ValueError('Role index does not match this notebook.')
    for name, digest in index['files'].items():
        file = root / name
        if not file.is_file() or sha256(file) != digest:
            raise ValueError(f'Bundle digest failed for {name}')
    print('Verified mounted', role, 'bundle:', len(index['files']), 'files')
    return root
"""

FIT_CELL = """\
data = open_bundle('fit')
output = WORKING / 'pilot_fit'
subprocess.run([sys.executable, '-B', str(data / 'pilot.py'), 'fit',
                '--data', str(data), '--checkpoint', str(data / 'checkpoint.pth'),
                '--output', str(output)], check=True)
runtime = output / 'scoring_runtime'
runtime.mkdir()
for name in ('pilot.py', 'curate.py', 'checkpoint.pth'):
    shutil.copyfile(data / name, runtime / name)
print('Save this notebook version. Attach its output to the separate Score notebook.')
"""

SCORE_CELL = """\
data = open_bundle('score')
receipts = [p for p in INPUT.rglob('receipt.json')
            if (p.parent / 'scoring_runtime' / 'checkpoint.pth').is_file()]
if len(receipts) != 1:
    raise RuntimeError('Attach the output from the successful Fit notebook version.')
fit_output = receipts[0].parent
runtime = fit_output / 'scoring_runtime'
subprocess.run([sys.executable, '-B', str(runtime / 'pilot.py'), 'score',
                '--data', str(data), '--checkpoint', str(runtime / 'checkpoint.pth'),
                '--fit-output', str(fit_output), '--output', str(WORKING / 'pilot_score')],
               check=True)
print((WORKING / 'pilot_score' / 'score_summary.json').read_text()[:1200])
"""


def make_notebooks(output):
    for name, intro, code in (
        ("Fit", "Attach the private fit input only. Set a GPU accelerator. This job never receives "
                "the sealed RiceLeafBD test images. It fits BN buffers and evaluates background controls "
                "on development only.", FIT_CELL),
        ("Score", "Attach the private score input and the successful Fit notebook output. Set a GPU "
                  "accelerator. This job reads the sealed score cohort and uses only frozen predictions "
                  "for paired group-bootstrap analysis.", SCORE_CELL),
    ):
        cells = [{"cell_type": "markdown", "id": "intro", "metadata": {},
                  "source": [f"# Rice BN pilot · {name}\n", "\n", intro]}]
        for cell_id, source in (("inputs", NOTEBOOK_SETUP), ("run", code)):
            cells.append({"cell_type": "code", "id": cell_id, "metadata": {},
                          "execution_count": None, "outputs": [], "source": source.splitlines(True)})
        notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                    "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
                    "nbformat": 4, "nbformat_minor": 5}
        write_json(output / f"Rice_BN_Pilot_{name}.ipynb", notebook)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("screen", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("donor_review", type=Path)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.repository, args.screen, args.review, args.donor_review, args.decisions, args.output)
    make_notebooks(args.output)


if __name__ == "__main__":
    main()
