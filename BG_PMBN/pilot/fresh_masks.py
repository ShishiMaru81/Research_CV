"""Generate binary foreground masks with pinned MobileSAM inference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch

from curate import CLASSES, SIZE, contact_sheet, load_rgb, save_png, sha256, write_csv, write_json


MOBILE_SAM_SHA = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
MOBILE_SAM_REVISION = "a509aac54fdd7af59f843135f2f7cee307283c88"


def load_predictor(assets, device):
    weight = assets / "weights" / "mobile_sam.pt"
    if sha256(weight) != MOBILE_SAM_SHA:
        raise ValueError("Unexpected MobileSAM weights")
    sys.path.insert(0, str(assets))
    from mobile_sam import SamPredictor, sam_model_registry

    model = sam_model_registry["vit_t"]()
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    return SamPredictor(model.to(device).requires_grad_(False).eval())


def screen_mask(mask, point):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n < 2 or not mask[point[1], point[0]]:
        return None
    index = int(labels[point[1], point[0]])
    component = (labels == index).astype(np.uint8)
    if stats[index, cv2.CC_STAT_AREA] / mask.sum() < 0.78:
        return None
    area = component.mean()
    if not 0.03 <= area <= 0.78:
        return None
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    short, long = sorted(rect[1])
    if long < 1.60 * max(1, short):
        return None
    cv2.drawContours(component, contours, -1, 1, thickness=cv2.FILLED)
    return component != 0


@torch.inference_mode()
def segment(predictor, raw):
    predictor.set_image(raw)
    positive = (0.5, 0.5)
    negative = [(0.04, 0.04), (0.96, 0.04), (0.04, 0.96), (0.96, 0.96)]
    for x, y in (positive, (0.50, 0.40), (0.50, 0.60), (0.40, 0.50), (0.60, 0.50)):
        points = np.asarray([(rx * SIZE, ry * SIZE) for rx, ry in [(x, y), *negative]],
                            dtype=np.float32)
        masks, scores, _ = predictor.predict(point_coords=points,
                                             point_labels=np.array([1, 0, 0, 0, 0]),
                                             multimask_output=True)
        for i in np.argsort(scores)[::-1]:
            component = screen_mask(masks[i], tuple(points[0].astype(int)))
            if component is not None:
                return component, float(scores[i]), f"{x}/{y}"
    return np.zeros(raw.shape[:2], dtype=bool), 0.0, ""


def review_sheets(output, records):
    for role in ("adapt", "development"):
        group = [row for row in records if row["role"] == role and not row["mask_rejection"]]
        entries = []
        for label in CLASSES:
            order = sorted((row for row in group if row["label"] == label),
                           key=lambda r: r["mask_fraction"])
            for index in np.linspace(0, len(order) - 1, min(16, len(order)), dtype=int):
                row = order[index]
                name = f"{row['id']}.png"
                raw = load_rgb(output / "raw" / name)
                mask = load_rgb(output / "masks" / name)[:, :, 0] > 0
                cut = np.where(mask[..., None], raw, np.full_like(raw, 180))
                entries.append((f"{row['id'][:8]} {label[:3]} {row['mask_fraction']:.2f}",
                                np.concatenate([raw, cut], axis=1)))
        for start in range(0, len(entries), 16):
            contact_sheet(output / f"review_{role}_{start//16+1}.png", entries[start:start+16],
                          columns=4, tile=(260, 144))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("screen", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--limit-per-class", type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model = load_predictor(args.assets, torch.device(args.device))
    args.output.mkdir(parents=True, exist_ok=False)
    rows = json.loads((args.screen / "screen.json").read_text())
    selected = []
    for role in ("adapt", "development"):
        for label in CLASSES:
            candidates = [r for r in rows if r["role"] == role and r["label"] == label]
            random.Random(812).shuffle(candidates)
            selected.extend(candidates[:args.limit_per_class])
    started = time.perf_counter()
    result = []
    for i, row in enumerate(selected):
        before = time.perf_counter()
        image = args.repo / row["path"]
        if sha256(image) != row["byte_sha"]:
            raise ValueError(f"Raw image changed after screening: {row['id']}")
        raw = cv2.resize(load_rgb(image), (SIZE, SIZE))
        mask, score, prompt = segment(model, raw)
        name = f"{row['id']}.png"
        save_png(args.output / "raw" / name, raw)
        save_png(args.output / "masks" / name, (mask * 255).astype(np.uint8))
        result.append({**row, "mask_fraction": float(mask.mean()), "sam_score": score,
                       "prompt": prompt, "mask_rejection": "" if prompt else "no_supported_leaf_mask"})
        if i < 8 or (i + 1) % 25 == 0:
            print(i + 1, "/", len(selected), row["id"][:8], row["role"], row["label"],
                  round(time.perf_counter() - before, 2), result[-1]["mask_rejection"], flush=True)

    write_csv(args.output / "mask_candidates.csv", result, ("id", "role", "label", "path",
              "mask_fraction", "mask_rejection", "sam_score", "prompt"))
    totals = Counter(f"{r['role']}:{r['label']}:{r['mask_rejection'] or 'accepted'}" for r in result)
    write_json(args.output / "mask_run.json", {"counts": dict(totals), "device": args.device,
              "torch": str(torch.__version__), "revision": MOBILE_SAM_REVISION,
              "weight_sha256": MOBILE_SAM_SHA, "seconds": time.perf_counter() - started})
    review_sheets(args.output, result)
    print("Mask eligibility", totals, flush=True)


if __name__ == "__main__":
    main()
