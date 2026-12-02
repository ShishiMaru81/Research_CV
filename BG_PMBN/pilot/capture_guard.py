"""Screen the proposed test cohort for nearby and cropped captures before locking it."""

import argparse
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from curate import CLASSES, SOURCE, TARGET, load_rgb, perceptual_hash, write_csv


def cropped_hashes(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("L")
    w, h = image.size
    for fraction in (0.75, 0.85, 0.92):
        cw, ch = round(w * fraction), round(h * fraction)
        corners = [(0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch)]
        for x, y in [((w - cw) // 2, (h - ch) // 2), *corners]:
            crop = image.crop((x, y, x + cw, y + ch)).resize((32, 32), Image.Resampling.LANCZOS)
            yield perceptual_hash(np.asarray(crop))


def candidate_pairs(repo, rows):
    timed = []
    for row in rows:
        if row["dataset"] == TARGET and row["role"] in {"adapt", "development", "test"} \
                and ":filename-second:" in row["capture"]:
            when = datetime.strptime(row["capture"].rsplit(":", 1)[1], "%Y%m%d%H%M%S")
            timed.append((row, when))
    candidates = {}
    for (a, ta), (b, tb) in combinations(timed, 2):
        seconds = abs((ta - tb).total_seconds())
        if seconds <= 10:
            if b["role"] == "test" and a["role"] != "test":
                a, b = b, a
            candidates[(a["id"], b["id"])] = ("capture_time", seconds)

    protected = [r for r in rows if r["role"] in {"adapt", "development", "test", "donor_candidate"}
                 or (r["dataset"] == SOURCE and r["split"] in {"train", "val"} and r["label"] in CLASSES)]
    for test in (r for r in rows if r["role"] == "test"):
        variants = list(cropped_hashes(repo / test["path"]))
        for row in protected:
            if row["group"] == test["group"]:
                continue
            distance = min((signature ^ row["hashes"][0]).bit_count() for signature in variants)
            if distance <= 4:
                candidates.setdefault((test["id"], row["id"]), ("crop_phash", distance))
    return candidates


def geometric_match(a, b, match):
    shape_a, image_a, kp_a, desc_a = a
    shape_b, image_b, kp_b, desc_b = b
    if desc_a is None or desc_b is None or len(desc_b) < 2:
        return None
    matches = [m for m, n in match.knnMatch(desc_a, desc_b, k=2) if m.distance < 0.75 * n.distance]
    if len(matches) < 40:
        return None
    points_a = np.float32([kp_a[m.queryIdx].pt for m in matches])
    points_b = np.float32([kp_b[m.trainIdx].pt for m in matches])
    matrix, inliers = cv2.findHomography(points_a, points_b, cv2.RANSAC, 3.0)
    if matrix is None or inliers is None:
        return None
    keep = inliers.ravel() == 1
    n = int(keep.sum())
    if n < 40:
        return None
    hull = min(cv2.contourArea(cv2.convexHull(points_a[keep])) / np.prod(shape_a),
               cv2.contourArea(cv2.convexHull(points_b[keep])) / np.prod(shape_b))
    if hull < 0.25:
        return None
    size = (shape_b[1], shape_b[0])
    warped = cv2.warpPerspective(image_a, matrix, size)
    valid = cv2.warpPerspective(np.ones(shape_a, dtype=np.uint8), matrix, size) == 1
    valid[:2] = valid[-2:] = valid[:, :2] = valid[:, -2:] = False
    fraction = float(valid.mean())
    if fraction < 0.55:
        return None
    similarity = float(np.corrcoef(warped[valid], image_b[valid])[0, 1])
    if not np.isfinite(similarity) or similarity < 0.40:
        return None
    return {"inliers": n, "min_hull_fraction": hull, "warped_support": fraction,
            "aligned_gray_correlation": similarity}


def guard(repo, folder):
    rows = json.loads((folder / "screen.json").read_text())
    by_id = {row["id"]: row for row in rows}
    candidates = candidate_pairs(repo, rows)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(5041)
    sift = cv2.SIFT_create(nfeatures=1000)
    match = cv2.BFMatcher(cv2.NORM_L2)
    features = {}

    def describe(key):
        if key not in features:
            image = cv2.cvtColor(load_rgb(repo / by_id[key]["path"]), cv2.COLOR_RGB2GRAY)
            h, w = image.shape
            scale = 600 / max(h, w)
            image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            points, descriptors = sift.detectAndCompute(image, None)
            features[key] = image.shape, image, points, descriptors
        return features[key]

    retained = []
    for (a, b), (rule, value) in candidates.items():
        result = geometric_match(describe(a), describe(b), match)
        if result is not None:
            retained.append({"id_a": a, "id_b": b, "reason": rule, "candidate_value": value,
                             **result})
    fields = ("id_a", "id_b", "reason", "candidate_value", "inliers", "min_hull_fraction",
              "warped_support", "aligned_gray_correlation")
    write_csv(folder / "capture_guard_edges.csv", retained, fields)
    groups = {row[k] for row in retained for k in ("id_a", "id_b")}
    print("Supplemental geometric screen:", len(candidates), "candidate comparisons,",
          len(retained), "edges,", len(groups), "images excluded")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("screen", type=Path)
    options = parser.parse_args()
    guard(options.repo, options.screen)
