"""Match the release metadata and screen external images against the frozen image inventory."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import struct
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "pilot"))
from capture_guard import geometric_match
from curate import contact_sheet, perceptual_hash, read_csv, sha256, write_csv, write_json


DATASET = "mendeley_86s4jzj2m4_v3"
SOURCE = Path(__file__).resolve().parents[2]
DOMESTIC_SCREEN = PROJECT / "pilot" / "review_20261130" / "screen.json"
DOMESTIC_SHA256 = "8bfba640cd32685622419e4eca13ddfa66b381375c68d02d2adfdb3c8b97b2aa"
CLASS_NAMES = ("healthy", "tungro")
TUNGRO_ANNOTATION_ID = "3"


def filename_time(value):
    stem = Path(value).stem
    if re.fullmatch(r"\d{13}", stem):
        # Millisecond-numbered file names include export sequences. Keep a date hint only.
        local = datetime.fromtimestamp(int(stem) / 1000, timezone(timedelta(hours=6)))
        return local.date().isoformat(), "", "epoch_name_day_hint"
    match = re.search(r"(?<!\d)(202\d[01]\d[0-3]\d)[_ -]?([0-2]\d[0-5]\d[0-5]\d)(?:\d{3})?(?!\d)", stem)
    if match:
        try:
            when = datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S")
            return when.date().isoformat(), when.isoformat(), "filename_second"
        except ValueError:
            pass
    return "", "", "unparsed"


def crop_signatures(gray):
    image = gray.copy()
    image.thumbnail((384, 384), Image.Resampling.LANCZOS)
    w, h = image.size
    signatures = []
    for scale in (0.75, 0.85, 0.92):
        cw, ch = max(1, round(w * scale)), max(1, round(h * scale))
        points = [(0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch), ((w - cw) // 2, (h - ch) // 2)]
        for x, y in points:
            thumbnail = image.crop((x, y, x + cw, y + ch)).resize((32, 32), Image.Resampling.LANCZOS)
            signatures.append(perceptual_hash(np.asarray(thumbnail)))
    return signatures


def annotation_issue(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    boxes = 0
    for line in lines:
        if not line.strip():
            continue
        tokens = line.split()
        if len(tokens) != 5 or tokens[0] != TUNGRO_ANNOTATION_ID:
            return "annotation_class_or_format", boxes
        try:
            coords = [float(token) for token in tokens[1:]]
        except ValueError:
            return "annotation_class_or_format", boxes
        if not all(np.isfinite(x) and 0 <= x <= 1 for x in coords) or min(coords[2:]) <= 0:
            return "annotation_coordinates", boxes
        boxes += 1
    return ("" if boxes else "empty_tungro_annotation"), boxes


def read_external(metadata, released):
    lookup = {(row["label"], row["release_filename"].casefold()): row for row in read_csv(metadata)}
    extracted = read_csv(released / "extracted_members.csv")
    annotation = {Path(row["path"]).stem.casefold(): row for row in extracted if row["kind"] == "annotation"}
    raw = [row for row in extracted if row["kind"] == "image"]
    if len(lookup) != len(raw) or len(raw) != 3819 or len(annotation) != 2244:
        raise ValueError("Metadata, image, and annotation memberships differ from the release")

    def describe(row):
        relative = row["path"]
        path = released / relative
        meta = lookup[(row["label"], path.name.casefold())]
        digest = sha256(path)
        if digest != row["sha256"]:
            raise ValueError(f"Image bytes changed after extraction: {relative}")
        issue, boxes = "", 0
        if row["label"] == "tungro":
            label_file = annotation.get(path.stem.casefold())
            if label_file is None:
                issue = "missing_tungro_annotation"
            else:
                local = released / label_file["path"]
                if sha256(local) != label_file["sha256"]:
                    raise ValueError(f"Annotation bytes changed after extraction: {local.name}")
                issue, boxes = annotation_issue(local)
        day, when, time_source = filename_time(meta["original_filename"])
        with Image.open(path) as source:
            exif = source.getexif()
            exif_when = str(exif.get(36867, "") or exif.get_ifd(34665).get(36867, ""))
            rgb = ImageOps.exif_transpose(source).convert("RGB")
            pixels = hashlib.sha256(struct.pack(">II", *rgb.size) + rgb.tobytes()).hexdigest()
            gray = rgb.convert("L")
        thumb = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS))
        variants = [thumb, np.fliplr(thumb), *(np.rot90(thumb, k) for k in (1, 2, 3))]
        return {"id": hashlib.sha256(f"10.17632/86s4jzj2m4.3/{relative}".encode()).hexdigest()[:20],
                "dataset": DATASET, "path": relative, "label": row["label"], "byte_sha": digest,
                "pixel_sha": pixels, "hashes": [perceptual_hash(x) for x in variants], "crops": crop_signatures(gray),
                "original_filename": meta["original_filename"], "day": day, "time": when, "time_source": time_source,
                "exif_time": exif_when, "annotation_issue": issue, "annotation_boxes": boxes,
                "width": rgb.width, "height": rgb.height}

    with ThreadPoolExecutor(max_workers=6) as workers:
        return list(workers.map(describe, raw))


def read_domestic(repo):
    if sha256(DOMESTIC_SCREEN) != DOMESTIC_SHA256:
        raise ValueError("The domestic fingerprint inventory differs from the frozen pilot screen")
    rows = json.loads(DOMESTIC_SCREEN.read_text(encoding="utf-8"))

    def describe(row):
        path = repo / row["path"]
        if sha256(path) != row["byte_sha"]:
            raise ValueError(f"Domestic file changed since curation: {row['path']}")
        with Image.open(path) as source:
            gray = ImageOps.exif_transpose(source).convert("L")
        return {**row, "crops": crop_signatures(gray)}

    with ThreadPoolExecutor(max_workers=6) as workers:
        return list(workers.map(describe, rows))


def compare(external, domestic):
    rows = external + domestic
    all_hashes = np.asarray([row["hashes"] for row in rows], dtype=np.uint64)
    crops = np.asarray([row["crops"] for row in rows], dtype=np.uint64)
    exact = defaultdict(list)
    candidates = defaultdict(set)
    for key in ("byte_sha", "pixel_sha"):
        exact.clear()
        for j, row in enumerate(rows):
            exact[row[key]].append(j)
        for indices in exact.values():
            if len(indices) > 1 and indices[0] < len(external):
                for i, j in combinations(indices, 2):
                    if i < len(external):
                        candidates[(i, j)].add(key)

    timed = defaultdict(list)
    for i, row in enumerate(external):
        if row["time"]:
            moment = datetime.fromisoformat(row["time"])
            timed[row["day"]].append((moment, i))
    for stream in timed.values():
        stream.sort()
        for position, (start, i) in enumerate(stream):
            for stop, j in stream[position + 1:]:
                if (stop - start).total_seconds() > 8:
                    break
                candidates[tuple(sorted((i, j)))].add("near_capture_time")

    for i in range(len(external)):
        unique = all_hashes[i + 1:]
        full = np.bitwise_count(unique[:, 0] ^ all_hashes[i, 0]) <= 4
        posed = (np.bitwise_count(unique[:, 1:] ^ all_hashes[i, 0]).min(axis=1) <= 2)
        posed |= (np.bitwise_count(unique[:, :1] ^ all_hashes[i, 1:]).min(axis=1) <= 2)
        crop = np.bitwise_count(crops[i + 1:] ^ all_hashes[i, 0]).min(axis=1) <= 4
        crop |= np.bitwise_count(unique[:, :1] ^ crops[i]).min(axis=1) <= 4
        for target, rule in ((full, "phash"), (posed, "transformed_phash"), (crop, "crop_phash")):
            for j in (np.flatnonzero(target) + i + 1).tolist():
                candidates[(i, j)].add(rule)
    return candidates


def check_geometry(external, domestic, candidates, released, repo):
    rows = external + domestic
    sift = cv2.SIFT_create(nfeatures=1000)
    match = cv2.BFMatcher(cv2.NORM_L2)
    @lru_cache(maxsize=900)
    def describe(i):
        root = released if i < len(external) else repo
        with Image.open(root / rows[i]["path"]) as source:
            gray = ImageOps.exif_transpose(source).convert("L")
            gray.thumbnail((600, 600), Image.Resampling.LANCZOS)
            pix = np.ascontiguousarray(gray)
        points, features = sift.detectAndCompute(pix, None)
        return pix.shape, pix, points, features

    matches = []
    for index, ((i, j), raw_rules) in enumerate(sorted(candidates.items()), start=1):
        exact = bool(raw_rules & {"byte_sha", "pixel_sha"})
        overlap = j >= len(external)
        result = None if exact else geometric_match(describe(i), describe(j), match)
        if not exact and result is None:
            # Keep the pilot's conservative whole-image near-duplicate threshold in the group ledger.
            reason = "near_duplicate_candidate" if raw_rules & {"phash", "transformed_phash"} else "screened_no_geometry"
        else:
            reason = "exact" if exact else "aligned_geometry"
        matches.append({"id_a": rows[i]["id"], "id_b": rows[j]["id"], "external_to_domestic": overlap,
                        "rules": "|".join(sorted(raw_rules)), "verdict": reason, **(result or {})})
        if index % 1000 == 0:
            print(f"Reviewed {index}/{len(candidates)} candidate pairs", flush=True)
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=SOURCE)
    parser.add_argument("--released", type=Path, default=Path("primary_v3"))
    parser.add_argument("--metadata", type=Path, default=Path("downloads/metadata_binary_verified.csv"))
    parser.add_argument("--output", type=Path, default=Path("audit_v3"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(5041)
    args.output.mkdir(parents=True, exist_ok=True)
    domestic_path = args.output / "domestic_fingerprints.json"
    external_path = args.output / "external_fingerprints.json"
    matches_path = args.output / "pair_screen.csv"
    if domestic_path.exists():
        domestic = json.loads(domestic_path.read_text(encoding="utf-8"))
    else:
        domestic = read_domestic(args.repo)
        write_json(domestic_path, domestic)
    print("Domestic hashes checked:", len(domestic), flush=True)
    if external_path.exists():
        external = json.loads(external_path.read_text(encoding="utf-8"))
    else:
        external = read_external(args.metadata, args.released)
        write_json(external_path, external)
    print("External images:", Counter(row["label"] for row in external), flush=True)
    print("Capture and annotation evidence:", Counter((bool(row["exif_time"]), row["time_source"], row["annotation_issue"])
                                                       for row in external), flush=True)
    candidates = compare(external, domestic)
    print("Candidate pairs:", len(candidates), Counter(rule for rules in candidates.values() for rule in rules), flush=True)
    matches = check_geometry(external, domestic, candidates, args.released, args.repo)
    fields = ("id_a", "id_b", "external_to_domestic", "rules", "verdict", "inliers", "min_hull_fraction",
              "warped_support", "aligned_gray_correlation")
    write_csv(matches_path, matches, fields)
    print("Pair evidence:", Counter((row["external_to_domestic"], row["verdict"]) for row in matches), flush=True)


if __name__ == "__main__":
    main()
