"""Screen the pinned Paddy Doctor subset and lock whole-cultivar roles."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import random
import struct
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as parquet


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "external_confirmation"))
from audit_cohort import check_geometry, compare, crop_signatures
from curate import contact_sheet, perceptual_hash, read_csv, sha256, write_csv, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def extract(source, output, policy):
    metadata = read_json(source / "shards.json")
    if len(metadata) != 2:
        raise ValueError("Expected two pinned release shards")
    output.mkdir(parents=True, exist_ok=False)
    photos = output / "images"
    photos.mkdir()
    seen = set()
    selected = []
    count = 0
    for shard in metadata:
        path = source / Path(shard["path"]).name
        if sha256(path) != shard["lfs"]["oid"]:
            raise ValueError("The local parquet bytes differ from the pinned release")
        table = parquet.ParquetFile(path)
        features = json.loads(table.schema_arrow.metadata[b"huggingface"])["info"]["features"]
        label_names = features["label"]["names"]
        cultivars = features["variety"]["names"]
        count += table.metadata.num_rows
        for batch in table.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                label = policy["label_map"].get(label_names[row["label"]])
                if label is None:
                    continue
                name, data = row["image"]["path"], row["image"]["bytes"]
                if not data or not name or name != Path(name).name or name in seen:
                    raise ValueError("Invalid or repeated release image identity")
                seen.add(name)
                key = hashlib.sha256(f"{policy['revision']}/{name}".encode()).hexdigest()[:20]
                image_path = photos / f"{key}.jpg"
                image_path.write_bytes(data)
                selected.append({"id": key, "path": f"images/{image_path.name}", "release_file": name,
                                 "label": label, "cultivar": cultivars[row["variety"]], "age": row["age"],
                                 "byte_sha": hashlib.sha256(data).hexdigest()})
    if count != policy["expected_release_images"] or Counter(r["label"] for r in selected) != policy["expected_binary_images"]:
        raise ValueError("The selected class counts differ from the declared release")
    write_json(output / "image_index.json", sorted(selected, key=lambda row: row["id"]))
    print(f"Verified and extracted {len(selected)} pinned binary images from {count} records.", flush=True)


def fingerprint(root, row):
    raw = (root / row["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["byte_sha"]:
        raise ValueError(f"Image changed during extraction: {row['id']}")
    with Image.open(BytesIO(raw)) as source:
        if source.format != "JPEG" or set(source.size) != {480, 640}:
            raise ValueError(f"Unexpected image format or size for {row['id']}")
        exif = source.getexif()
        reported = exif.get(36867) or exif.get_ifd(34665).get(36867)
        time = ""
        if reported:
            try:
                time = datetime.strptime(str(reported), "%Y:%m:%d %H:%M:%S").isoformat()
            except ValueError:
                pass
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        pixels = hashlib.sha256(struct.pack(">II", *rgb.size) + rgb.tobytes()).hexdigest()
        gray = rgb.convert("L")
    thumb = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS))
    variants = [thumb, np.fliplr(thumb), *(np.rot90(thumb, k) for k in (1, 2, 3))]
    return {**row, "time": time, "day": time[:10], "pixel_sha": pixels,
            "hashes": [perceptual_hash(variant) for variant in variants], "crops": crop_signatures(gray)}


def qualify_groups(rows, pairs):
    parent = {r["id"]: r["id"] for r in rows}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    flags = set()
    for pair in pairs:
        if pair["verdict"] == "screened_no_geometry":
            continue
        left, right = pair["id_a"], pair["id_b"]
        if pair["external_to_domestic"]:
            flags.add(left)
        else:
            a, b = sorted((root(left), root(right)))
            parent[b] = a
    groups = defaultdict(list)
    for row in rows:
        groups[root(row["id"])].append(row)
    representatives, ledger = [], []
    for key, members in sorted(groups.items()):
        reasons = []
        if any(row["id"] in flags for row in members):
            reasons.append("prior_collection_candidate")
        if len({row["label"] for row in members}) > 1:
            reasons.append("conflicting_labels")
        if len({row["cultivar"] for row in members}) > 1:
            reasons.append("conflicting_cultivars")
        for row in members:
            disposition = "|".join(reasons) if reasons else "eligible" if row["id"] == key else "other_group_member"
            entry = {k: row[k] for k in ("id", "path", "release_file", "label", "cultivar", "age", "byte_sha", "pixel_sha")}
            entry.update(group=key, size=len(members), decision=disposition)
            ledger.append(entry)
            if disposition == "eligible":
                representatives.append(entry)
    return ledger, representatives


def choose_partition(rows, policy):
    cultivars = sorted({row["cultivar"] for row in rows})
    labels = policy["classes"]
    sizes = Counter((row["cultivar"], row["label"]) for row in rows)
    total = Counter(row["label"] for row in rows)
    n_healthy = sum(policy["healthy_per_batch"])
    n_tungro = len(policy["healthy_per_batch"]) * policy["batch_size"] - n_healthy
    for draws in (len(policy["calibration_seeds"]), 1):
        feasible = []
        for size in range(1, len(cultivars) - policy["score_minimum_cultivars"] + 1):
            for fit in combinations(cultivars, size):
                support = [sum(sizes[cultivar, label] for cultivar in fit) for label in labels]
                remaining = [total[label] - n for label, n in zip(labels, support)]
                if support[0] >= draws * n_healthy and support[1] >= draws * n_tungro and (
                        min(remaining) >= policy["score_minimum_per_class"]):
                    feasible.append((-sum(remaining), -min(remaining), fit))
        if feasible:
            chosen = set(min(feasible)[2])
            return ([row for row in rows if row["cultivar"] in chosen],
                    [row for row in rows if row["cultivar"] not in chosen], draws > 1)
    raise ValueError("No cultivar-disjoint split supports the locked minimum calibration and scoring counts")


def make_draws(fit, policy, disjoint):
    used, result = set(), {}
    for seed in policy["calibration_seeds"]:
        rng = random.Random(seed)
        ranking = {label: sorted(r["id"] for r in fit if r["label"] == label and r["id"] not in used)
                   for label in policy["classes"]}
        for ids in ranking.values():
            rng.shuffle(ids)
        offsets = Counter()
        batches = []
        for healthy in policy["healthy_per_batch"]:
            batch = []
            for label, count in zip(policy["classes"], (healthy, policy["batch_size"] - healthy)):
                start = offsets[label]
                chosen = ranking[label]
                values = chosen[start:start + count]
                if len(values) != count:
                    raise ValueError("Incomplete locked draw")
                batch.extend(values)
                offsets[label] += count
            rng.shuffle(batch)
            batches.append(batch)
        result[str(seed)] = batches
        if disjoint:
            used.update(image for batch in batches for image in batch)
    return result


def curate(extracted, out, policy):
    out.mkdir(parents=True, exist_ok=False)
    sources = BASE / "external_confirmation"
    original = BASE.parent / "Research_CV"
    inventory = (
        (sources / "audit_v3/domestic_fingerprints.json", original, "domestic_fingerprints_sha256", 5419),
        (sources / "audit_v3/external_fingerprints.json", sources / "primary_v3", "external_v3_fingerprints_sha256", 3819),
    )
    references = []
    for file, folder, key, count in inventory:
        if sha256(file) != policy[key]:
            raise ValueError("Prior collection fingerprint receipt changed")
        stored = read_json(file)
        if len(stored) != count:
            raise ValueError("Incomplete prior collection fingerprint inventory")
        references.extend({**row, "path": str((folder / row["path"]).resolve())} for row in stored)
    cv2.setNumThreads(2)
    with ThreadPoolExecutor(max_workers=6) as workers:
        rows = list(workers.map(lambda row: fingerprint(extracted, row), read_json(extracted / "image_index.json")))
    write_json(out / "fingerprints.json", rows)
    print(f"Fingerprinted {len(rows)} images and loaded {len(references)} prior fingerprints.", flush=True)
    candidates = compare(rows, references)
    print(f"Screening {len(candidates)} candidate pairs for exact or geometric overlap.", flush=True)
    pairs = check_geometry(rows, references, candidates, extracted, original)
    write_csv(out / "pair_screen.csv", pairs, ("id_a", "id_b", "external_to_domestic", "rules", "verdict",
              *sorted({key for row in pairs for key in row} - {"id_a", "id_b", "external_to_domestic", "rules", "verdict"})))
    ledger, eligible = qualify_groups(rows, pairs)
    fit, score, disjoint = choose_partition(eligible, policy)
    plan = make_draws(fit, policy, disjoint)
    selected = {image for batches in plan.values() for batch in batches for image in batch}
    role = {row["id"]: "unused_calibration" for row in fit} | {row["id"]: "score" for row in score}
    role.update(dict.fromkeys(selected, "calibration"))
    for row in ledger:
        row["role"] = role.get(row["id"], "excluded")
    write_csv(out / "group_ledger.csv", ledger, ledger[0].keys())
    write_json(out / "draws.json", plan)
    summaries = {part: {cultivar: dict(Counter(row["label"] for row in pool if row["cultivar"] == cultivar))
                        for cultivar in sorted({row["cultivar"] for row in pool})}
                 for part, pool in (("calibration_pool", fit), ("score", score))}
    samples = []
    for label in policy["classes"]:
        group = [row for row in score if row["label"] == label]
        for index in range(12):
            row = group[index * len(group) // 12]
            with Image.open(extracted / row["path"]) as source:
                samples.append((f"{label} {row['cultivar']}", ImageOps.exif_transpose(source).convert("RGB")))
    contact_sheet(out / "score_view_audit.png", samples, columns=6)
    audit = {"raw_support": dict(Counter(row["label"] for row in rows)),
             "prior_reference_count": len(references), "exif_timestamps": sum(bool(row["time"]) for row in rows),
             "candidate_pairs": len(pairs),
             "cross_collection_verdicts": dict(Counter(row["verdict"] for row in pairs if row["external_to_domestic"])),
             "disposition": dict(Counter(row["decision"] for row in ledger)), "group_counts_by_cultivar": summaries,
             "disjoint_calibration_draws": disjoint, "calibration_groups_used": len(selected),
             "score_groups": len(score), "score_support": dict(Counter(row["label"] for row in score)),
             "ledger_sha256": sha256(out / "group_ledger.csv"), "draws_sha256": sha256(out / "draws.json")}
    write_json(out / "audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("extract", "curate"))
    cli.add_argument("--raw", type=Path, default=HERE / "downloads")
    cli.add_argument("--extracted", type=Path, default=HERE / "extracted")
    cli.add_argument("--output", type=Path, default=HERE / "cohort_20261202")
    args = cli.parse_args()
    policy = read_json(HERE / "policy.json")
    if args.stage == "extract":
        extract(args.raw, args.extracted, policy)
    else:
        curate(args.extracted, args.output, policy)
