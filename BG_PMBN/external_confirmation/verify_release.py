"""Recompute the frozen cohort bounds, archive identities, and isolation checks."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

from audit_cohort import read_csv, sha256, write_json


def verify(root, audit):
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    release = json.loads((root / "release_summary.json").read_text(encoding="utf-8"))
    assert release["protocol_sha256"] == sha256(root / "protocol.json")
    assert protocol["score_manifest_sha256"] == sha256(root / "score.csv")
    assert protocol["calibration_manifest_sha256"] == sha256(root / "calibration.csv")
    assert protocol["calibration_draws_sha256"] == sha256(root / "calibration_draws.json")
    assert protocol["group_ledger_sha256"] == sha256(audit / "group_ledger.csv")
    curator = {row["id"]: row for row in read_csv(root / "curator_split.csv")}
    roles = {role: read_csv(root / f"{role}.csv") for role in ("calibration", "score")}
    held = {row["id"] for row in roles["score"]}
    fit = {row["id"] for row in roles["calibration"]}
    assert not held & fit
    for key in ("group", "date", "raw_sha256"):
        left, right = ({row[key] for row in records} for records in roles.values())
        assert left.isdisjoint(right), key
    for role, rows in roles.items():
        assert len({row["group"] for row in rows}) == len(rows)
        assert all(curator[row["id"]]["role"] == role for row in rows)
    domestic = json.loads((audit / "domestic_fingerprints.json").read_text(encoding="utf-8"))
    for field, external_key in (("byte_sha", "raw_sha256"), ("pixel_sha", "pixel_sha256")):
        assert {row[field] for row in domestic}.isdisjoint(curator[i][external_key] for i in held | fit)
    rejected = {row["id_a"] for row in read_csv(audit / "pair_screen.csv")
                if row["external_to_domestic"] == "True" and row["verdict"] != "screened_no_geometry"}
    assert rejected.isdisjoint(held | fit)

    draws = json.loads((root / "calibration_draws.json").read_text(encoding="utf-8"))
    assert list(map(int, draws)) == protocol["draw_seeds"]
    assert {image for sessions in draws.values() for batch in sessions for image in batch} == fit
    short, long = protocol["calibration_budget_batches"]
    per_batch = protocol["batch_size"]
    short_support, long_support = [], []
    for batches in draws.values():
        assert len(batches) == long and all(len(batch) == per_batch for batch in batches)
        ordered = [image for batch in batches for image in batch]
        assert len(set(ordered)) == len(ordered)
        for i, batch in enumerate(batches):
            healthy = protocol["healthy_per_batch_cycle"][i % 3]
            assert Counter(curator[image]["label"] for image in batch) == {"healthy": healthy, "tungro": per_batch - healthy}
        short_support.append(dict(Counter(curator[image]["label"] for image in ordered[:short * per_batch])))
        long_support.append(dict(Counter(curator[image]["label"] for image in ordered)))
    assert "label" not in roles["calibration"][0] and "label" in roles["score"][0]

    for role, rows in roles.items():
        path = root / f"external_{role}.zip"
        assert sha256(path) == release["bundle_sha256"][role]
        expected = {f"external_{role}_bundle.json", f"{role}.csv", "protocol.json", "ATTRIBUTION.txt"}
        if role == "calibration":
            expected.add("calibration_draws.json")
        members = {f"images/{row['id']}.jpg": row["raw_sha256"] for row in rows}
        with zipfile.ZipFile(path) as archive:
            assert len(archive.infolist()) == len(expected) + len(members)
            assert set(archive.namelist()) == expected | set(members)
            for name in expected - {f"external_{role}_bundle.json"}:
                assert archive.read(name) == (root / name).read_bytes()
            for name, digest in members.items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == digest, name

    result = {"status": "verified", "domestic_images_screened": len(domestic),
              "eligible_archive_image_counts": {name: len(rows) for name, rows in roles.items()},
              "calibration_draw_short_support": short_support, "calibration_draw_long_support": long_support,
              "score_label_support": dict(Counter(row["label"] for row in roles["score"])),
              "calibration_dates": sorted({row["date"] for row in roles["calibration"]}),
              "score_dates": sorted({row["date"] for row in roles["score"]}),
              "protocol_sha256": release["protocol_sha256"], "archive_sha256": release["bundle_sha256"]}
    write_json(root / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path("locked_v3_20261130"))
    parser.add_argument("--audit", type=Path, default=Path("audit_v3"))
    args = parser.parse_args()
    verify(args.release, args.audit)
