"""Prepare the BRRI-to-RiceLeafBD pilot without editing the legacy checkout."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import struct

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


SOURCE = "brri_rice_disease_pest"
TARGET = "riceleafbd"
DONORS = "dhan_shomadhan"
CLASSES = ("healthy", "tungro")
SIZE = 224
MANIFEST_SHA = "3a1a981ae73cded5b7dc46f6a3e479594c6d7a71af78e6779f3b3339a8c81466"
CHECKPOINT_SHA = "d1277ac856628dc7f55ee509b192eb87fe4734def61b37734c33afed8b0606c1"
CHECKPOINT = (
    "week12_baselines_and_adabn/checkpoints/"
    "resnet50__train-brri_rice_disease_pest__run-to-riceleafbd__classes-healthy+tungro__seed42.pth"
)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def payload_sha256(root, role):
    ignored = {"protocol.json", "ATTRIBUTION.txt", f"pilot_{role}_bundle.json"}
    digest = hashlib.sha256()
    files = [p for p in root.rglob("*") if p.is_file() and
             p.relative_to(root).as_posix() not in ignored and "__pycache__" not in p.parts]
    for file in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        digest.update(f"{file.relative_to(root).as_posix()}\t{sha256(file)}\n".encode())
    return digest.hexdigest()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def perceptual_hash(image):
    coefficients = cv2.dct(np.ascontiguousarray(image, dtype=np.float32))[:8, :8]
    bits = np.packbits((coefficients > np.median(coefficients)).ravel())
    return int.from_bytes(bits.tobytes(), "big")


def capture_hint(dataset, path):
    stem = re.sub(r"(?:\s*\(\d+\))+$", "", path.stem.casefold())
    timestamp = re.search(r"(?:img)?(20\d{6})_?(\d{6})(?:_\d+)?$", stem)
    if timestamp:
        return f"{dataset}:filename-second:{timestamp.group(1)}{timestamp.group(2)}"
    return f"{dataset}:filename:{stem}" if len(stem) >= 12 else ""


def fingerprint(repo, row):
    relative = row["image_path"].replace("\\", "/")
    parts = Path(relative).parts
    if parts[:2] != ("data", "raw") or ".." in parts:
        raise ValueError(f"Unexpected source path {relative}")
    path = repo / relative
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        pixels = hashlib.sha256(struct.pack(">II", *rgb.size) + rgb.tobytes()).hexdigest()
        gray = np.asarray(rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
    variants = [gray, np.fliplr(gray), np.rot90(gray), np.rot90(gray, 2), np.rot90(gray, 3)]
    return {
        "id": hashlib.sha256(relative.encode()).hexdigest()[:20],
        "path": relative,
        "dataset": row["dataset"],
        "split": row["split"],
        "label": row["mapped_class"],
        "original_label": row["original_class"],
        "background": row["background"],
        "byte_sha": sha256(path),
        "pixel_sha": pixels,
        "hashes": [perceptual_hash(image) for image in variants],
        "capture": capture_hint(row["dataset"], path),
    }


def mark_groups(rows):
    parents = {row["id"]: row["id"] for row in rows}
    if len(parents) != len(rows):
        raise ValueError("Duplicate record ID")
    edges = []

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def add_edge(a, b, rule, distance=""):
        first, second = sorted((root(a["id"]), root(b["id"])))
        parents[second] = first
        edges.append({"id_a": a["id"], "id_b": b["id"], "rule": rule, "distance": distance})

    for key in ("byte_sha", "pixel_sha", "capture"):
        previous = {}
        for row in rows:
            value = row[key]
            if value and value in previous:
                add_edge(previous[value], row, key)
            if value:
                previous[value] = row

    for index, a in enumerate(rows):
        signature = a["hashes"][0]
        for b in rows[index + 1:]:
            if a["pixel_sha"] == b["pixel_sha"]:
                continue
            distance = (signature ^ b["hashes"][0]).bit_count()
            if distance <= 4:
                add_edge(a, b, "phash", distance)
                continue
            # The original image is also compared against mirrored and rotated candidates.
            distances = [(signature ^ value).bit_count() for value in b["hashes"][1:]]
            distances.extend((b["hashes"][0] ^ value).bit_count() for value in a["hashes"][1:])
            if distances and min(distances) <= 2:
                add_edge(a, b, "transformed_phash", min(distances))

    members = defaultdict(list)
    for row in rows:
        members[root(row["id"])].append(row)
    for key, group in members.items():
        conflict = len({row["label"] for row in group}) > 1
        for row in group:
            row.update(group=key, quarantine=len(group) > 1, conflict=conflict)
    return edges


def pilot_role(row):
    if row["quarantine"]:
        return ""
    if row["dataset"] == TARGET and row["label"] in CLASSES:
        return {"train": "adapt", "val": "development", "test": "test"}[row["split"]]
    if row["dataset"] == SOURCE and row["label"] in CLASSES and row["split"] in {"train", "val"}:
        return f"source_{row['split']}"
    if row["dataset"] == DONORS and row.get("background") == "field" and row["split"] == "train":
        return "donor_candidate"
    return ""


def check_roles(rows):
    by_group = defaultdict(set)
    ids = set()
    for row in rows:
        if row["id"] in ids:
            raise ValueError(f"Duplicate exported ID {row['id']}")
        ids.add(row["id"])
        by_group[row["group"]].add(row["role"])
    clashes = sorted(group for group, roles in by_group.items() if len(roles) > 1)
    if clashes:
        raise ValueError(f"Group overlap across pilot roles: {clashes[:5]}")


def make_panels(labels, seeds, size, priors):
    panels = {}
    for seed in seeds:
        rng = random.Random(seed)
        ranked = [sorted(image for image, label in labels.items() if label == c) for c in range(2)]
        for ids in ranked:
            rng.shuffle(ids)
        draws = {}
        for level, prior in priors.items():
            healthy = round(size * prior)
            if min(healthy, size - healthy) == 0:
                raise ValueError(f"Quota requires both classes in {level}")
            if len(ranked[0]) < healthy or len(ranked[1]) < size - healthy:
                raise ValueError(f"Infeasible {size}-image panel for {level}")
            picked = ranked[0][:healthy] + ranked[1][:size - healthy]
            # A shared keyed ranking fixes batch order for both backgrounds of a prior.
            draws[level] = sorted(picked, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).digest())
        panels[str(seed)] = draws
    return panels


def load_rgb(path, oriented=True):
    flag = cv2.IMREAD_COLOR if oriented else cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    data = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flag)
    if data is None:
        raise ValueError(f"Unable to decode {path}")
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def matching_orient(derived, original):
    operations = {
        2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }
    with Image.open(original) as source, Image.open(derived) as masked:
        if source.size != masked.size:
            raise ValueError("Archived cutout resolution differs from the original")
        orientation = operations.get(source.getexif().get(274))
        return np.asarray(masked.transpose(orientation).convert("RGB") if orientation
                          else masked.convert("RGB"))


def composite_views(rgb, mask, field):
    if rgb.shape != field.shape or mask.shape != rgb.shape[:2] or mask.dtype != np.bool_:
        raise ValueError("Expected aligned RGB foreground, boolean mask, and field donor")
    white = np.full_like(rgb, 245)
    neutral = np.full_like(rgb, 128)
    # Only the outside edge band can blend. All protected foreground pixels remain exact.
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.clip(1 - distance / 2.1, 0, 1)[..., None]
    views = {"raw": rgb}
    for name, background in (("sham", rgb), ("white", white), ("field", field),
                             ("leaf_only", neutral)):
        mixed = np.rint(alpha * rgb + (1 - alpha) * background).astype(np.uint8)
        views[name] = np.where(mask[..., None], rgb, mixed)
    views["background_only"] = field
    return views


def find_donor(rgb, cutout):
    shape = (SIZE, SIZE)
    caution = cv2.resize(cutout, shape).max(axis=2) > 16
    caution = cv2.dilate(caution.astype(np.uint8), np.ones((17, 17), dtype=np.uint8))
    height, width = rgb.shape[:2]
    for fraction in (0.45, 0.38, 0.30):
        side = int(min(height, width) * fraction)
        for y in np.linspace(0, height - side, 5).astype(int):
            for x in np.linspace(0, width - side, 5).astype(int):
                y0, y1 = int(y / height * SIZE), int(np.ceil((y + side) / height * SIZE))
                x0, x1 = int(x / width * SIZE), int(np.ceil((x + side) / width * SIZE))
                if caution[y0:y1, x0:x1].any():
                    continue
                crop = cv2.resize(rgb[y:y + side, x:x + side], shape)
                if 6 <= cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).std() <= 65:
                    return crop, (int(x), int(y), side)
    return None


def save_png(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


def contact_sheet(path, entries, columns=5, tile=(208, 154)):
    if not entries:
        raise ValueError("No images are available for the review sheet")
    width, height = tile
    sheet = Image.new("RGB", (columns * width, ((len(entries) + columns - 1) // columns) * height),
                      "white")
    d = ImageDraw.Draw(sheet)
    for index, (label, image) in enumerate(entries):
        x, y = (index % columns) * width, (index // columns) * height
        image = Image.fromarray(image) if isinstance(image, np.ndarray) else image.copy()
        image.thumbnail((width - 4, height - 21))
        sheet.paste(image, (x + (width - image.width) // 2, y))
        d.text((x + 3, y + height - 19), label, fill="black")
    sheet.save(path)


def scan(repo, output):
    manifest = repo / "frozen_results_v2/manifest.csv"
    if sha256(manifest) != MANIFEST_SHA or sha256(repo / CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError("Frozen manifest or Week 12 checkpoint SHA-256 mismatch")
    inputs = read_csv(manifest)
    if len(inputs) != 5419 or any(row["is_duplicate"].lower() != "false" for row in inputs):
        raise ValueError("Pilot expects the audited 5,419-row manifest")
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(lambda row: fingerprint(repo, row), inputs))
    print("Fingerprinted", len(rows), "original records", flush=True)
    edges = mark_groups(rows)
    for row in rows:
        row["role"] = pilot_role(row)
    check_roles([row for row in rows if row["role"]])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "screen.json", rows)
    fields = ("id", "dataset", "split", "label", "original_label", "background", "path",
              "byte_sha", "pixel_sha", "capture", "group", "quarantine", "conflict", "role")
    write_csv(output / "group_manifest.csv", rows, fields)
    write_csv(output / "excluded_groups.csv", [row for row in rows if row["quarantine"]], fields)
    write_csv(output / "duplicate_edges.csv", edges, ("id_a", "id_b", "rule", "distance"))
    by_role = Counter(f"{row['role']}:{row['label']}" for row in rows if row["role"])
    summary = {"input_images": len(rows), "quarantined_rows": sum(r["quarantine"] for r in rows),
               "quarantined_groups": len({r["group"] for r in rows if r["quarantine"]}),
               "conflict_groups": len({r["group"] for r in rows if r["conflict"]}),
               "by_role": dict(by_role), "edges": dict(Counter(e["rule"] for e in edges))}
    write_json(output / "screen_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def build_donor_review(repo, screen, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = json.loads((screen / "screen.json").read_text(encoding="utf-8"))
    cv2.setNumThreads(1)
    candidates = sorted((row for row in rows if row["role"] == "donor_candidate"),
                        key=lambda row: row["id"])
    donors = []
    for row in candidates:
        original = repo / row["path"]
        raw = load_rgb(original)
        cutout_path = repo / "data" / "masked" / "hsv_leaf" / Path(*Path(row["path"]).parts[2:])
        if sha256(cutout_path) == row["byte_sha"]:
            raise ValueError(f"Donor caution mask is an original-image copy: {row['id']}")
        cutout = matching_orient(cutout_path, original)
        result = find_donor(raw, cutout)
        if result is None:
            continue
        crop, (x, y, side) = result
        save_png(output / "donors" / f"{row['id']}.png", crop)
        donors.append({**row, "x": x, "y": y, "side": side})
        if len(donors) == 40:
            break
    write_csv(output / "donor_candidates.csv", donors, ("id", "group", "label", "path", "x", "y", "side"))
    contact_sheet(output / "donor_review.png",
                  [(f"{i+1:02d} {row['id'][:8]}", load_rgb(output / "donors" / f"{row['id']}.png"))
                   for i, row in enumerate(donors)], columns=7, tile=(145, 128))
    print("Donor candidates", len(donors), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    scan_args = sub.add_parser("scan")
    scan_args.add_argument("repo", type=Path)
    scan_args.add_argument("output", type=Path)
    review_args = sub.add_parser("donors")
    review_args.add_argument("repo", type=Path)
    review_args.add_argument("screen", type=Path)
    review_args.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.operation == "scan":
        scan(args.repo, args.output)
    else:
        build_donor_review(args.repo, args.screen, args.output)


if __name__ == "__main__":
    main()
