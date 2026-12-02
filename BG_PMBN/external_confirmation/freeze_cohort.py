"""Materialize the audited external group split and isolated input archives."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import zipfile

from PIL import Image, ImageOps

from audit_cohort import CLASS_NAMES, SOURCE, contact_sheet, read_csv, sha256, write_csv, write_json


METHOD = "Across-date chronological split based on the original filenames in the repository's metadata workbook."


def identity_groups(rows, pairs):
    roots = {row["id"]: row["id"] for row in rows}
    flags = defaultdict(set)

    def root(key):
        while roots[key] != key:
            roots[key] = roots[roots[key]]
            key = roots[key]
        return key

    for pair in pairs:
        verdict = pair["verdict"]
        if verdict == "screened_no_geometry":
            continue
        a, b = pair["id_a"], pair["id_b"]
        if pair["external_to_domestic"] == "True":
            flags[a].add("domestic_" + verdict)
        else:
            first, second = sorted((root(a), root(b)))
            roots[second] = first
    groups = defaultdict(list)
    for row in rows:
        groups[root(row["id"])].append(row)
    decisions, representatives = [], []
    for group, members in sorted(groups.items()):
        evidence = set().union(*(flags[row["id"]] for row in members))
        dates = {row["day"] for row in members}
        labels = {row["label"] for row in members}
        if len(labels) > 1:
            evidence.add("conflicting_folder_labels")
        if len(dates - {""}) > 1:
            evidence.add("across_date_identity_group")
        if any(row["time_source"] != "filename_second" for row in members):
            evidence.add("unresolved_capture_date")
        evidence.update(row["annotation_issue"] for row in members if row["annotation_issue"])
        representative = "" if evidence else min(row["id"] for row in members)
        for row in members:
            approved = row["id"] == representative
            decision = {"id": row["id"], "group": group, "label": row["label"], "date": row["day"],
                        "path": row["path"], "original_filename": row["original_filename"],
                        "raw_sha256": row["byte_sha"], "pixel_sha256": row["pixel_sha"],
                        "annotation_boxes": row["annotation_boxes"], "size": f"{row['width']}x{row['height']}",
                        "representative": approved, "group_size": len(members),
                        "decision": "eligible" if approved else "|".join(sorted(evidence)) or "other_group_member"}
            decisions.append(decision)
            if approved:
                representatives.append(decision)
    return decisions, representatives


def choose_partition(eligible, policy):
    dates = sorted({row["date"] for row in eligible})
    for long_batches in policy["long_budget_candidates_in_order"]:
        required_healthy = sum(policy["healthy_per_batch_cycle"]) * long_batches // 3
        required_tungro = long_batches * policy["batch_size"] - required_healthy
        for boundary in dates[:-1]:
            fit = [row for row in eligible if row["date"] <= boundary]
            score = [row for row in eligible if row["date"] > boundary]
            early, late = (Counter(row["label"] for row in records) for records in (fit, score))
            if (early["healthy"] >= required_healthy and early["tungro"] >= required_tungro
                    and min(late[label] for label in CLASS_NAMES) >= policy["score_minimum_per_class"]
                    and len({row["date"] for row in score}) >= policy["score_date_minimum"]):
                return fit, score, boundary, long_batches
    raise ValueError("The screened groups cannot support the planned temporal split and calibration budgets")


def calibration_draws(pool, long_batches, policy):
    result = {}
    for seed in policy["draw_seeds"]:
        rng = random.Random(seed)
        rankings = {label: sorted(row["id"] for row in pool if row["label"] == label) for label in CLASS_NAMES}
        for records in rankings.values():
            rng.shuffle(records)
        starts = Counter()
        batches = []
        for index in range(long_batches):
            cycle = policy["healthy_per_batch_cycle"]
            healthy = cycle[index % len(cycle)]
            quotas = {"healthy": healthy, "tungro": policy["batch_size"] - healthy}
            batch = []
            for label, num in quotas.items():
                first = starts[label]
                selected = rankings[label][first:first + num]
                if len(selected) != num:
                    raise ValueError(f"Too few eligible {label} images in draw {seed}")
                batch.extend(selected)
                starts[label] += num
            rng.shuffle(batch)
            batches.append(batch)
        result[str(seed)] = batches
    return result


def summarize(records):
    counts = Counter((row["date"], row["label"]) for row in records)
    return {date: {label: counts[date, label] for label in CLASS_NAMES} for date in sorted({d for d, _ in counts})}


def review_tile(path, label):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((206, 154), Image.Resampling.LANCZOS)
    return label, image


def evidence(audit, released):
    rows = json.loads((audit / "external_fingerprints.json").read_text(encoding="utf-8"))
    pairs = read_csv(audit / "pair_screen.csv")
    decisions, approved = identity_groups(rows, pairs)
    write_csv(audit / "group_ledger.csv", decisions, decisions[0].keys())
    print("Disposition:", Counter((row["label"], row["decision"]) for row in decisions), flush=True)
    print("Approved by date:", summarize(approved), flush=True)
    shortlist = []
    for label in CLASS_NAMES:
        on_label = [row for row in approved if row["label"] == label]
        # Select from across the capture dates across the range of eligible identities.
        ordered = sorted(on_label, key=lambda row: (row["date"], row["id"]))
        for i in range(min(20, len(ordered))):
            row = ordered[i * len(ordered) // min(20, len(ordered))]
            shortlist.append(review_tile(released / row["path"], f"{row['label']} {row['date']} {row['id'][:6]}"))
    if shortlist:
        contact_sheet(audit / "eligible_image_review.png", shortlist, columns=5, tile=(210, 175))
    flagged = [row for row in pairs if row["external_to_domestic"] == "True" and row["verdict"] != "screened_no_geometry"]
    domestic = {row["id"]: row for row in json.loads((audit / "domestic_fingerprints.json").read_text(encoding="utf-8"))}
    external = {row["id"]: row for row in rows}
    for start in range(0, min(48, len(flagged)), 12):
        examples = []
        for row in flagged[start:start+12]:
            a, b = external[row["id_a"]], domestic[row["id_b"]]
            examples.extend([review_tile(released / a["path"], f"external {a['id'][:8]} {a['label']}"),
                             review_tile(SOURCE / b["path"], f"legacy {b['id'][:8]} {b['label']}")])
        contact_sheet(audit / f"cross_gallery_{start // 12 + 1}.png", examples, columns=4, tile=(210, 175))
    print("Cross-dataset groups quarantined from", len(flagged), "flagged pairs", flush=True)
    return decisions, approved


def archive_bundle(path, role, rows, released, payloads):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(f"external_{role}_bundle.json", json.dumps({"role": role, "schema": 1}) + "\n")
        for name, payload in payloads.items():
            archive.write(payload, arcname=name)
        for row in rows:
            source = released / row["path"]
            if sha256(source) != row["raw_sha256"]:
                raise ValueError(f"Audited image bytes changed after review: {row['id']}")
            archive.write(source, arcname=f"images/{row['id']}.jpg")


def freeze(audit, released, out, policy_path):
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    decisions = read_csv(audit / "group_ledger.csv")
    approved = [row for row in decisions if row["decision"] == "eligible"]
    pool, score, boundary, long_batches = choose_partition(approved, policy)
    draws = calibration_draws(pool, long_batches, policy)
    used = {image for sessions in draws.values() for batch in sessions for image in batch}
    calibration = [row for row in pool if row["id"] in used]
    left, right = ({row["group"] for row in records} for records in (pool, score))
    if left & right or {row["date"] for row in pool} & {row["date"] for row in score}:
        raise AssertionError("A group or filename date straddles the external split")
    if len(left) != len(pool) or len(right) != len(score) or len(calibration) != len(used):
        raise AssertionError("The cohort has duplicate groups or a draw selected an unsupported image")
    out.mkdir(parents=True, exist_ok=False)
    keep = ("id", "group", "date", "raw_sha256")
    write_csv(out / "calibration.csv", calibration, keep)
    write_csv(out / "score.csv", score, (*keep, "label"))
    write_json(out / "calibration_draws.json", draws)
    split = [dict(row, role="calibration" if row["id"] in used else "unused_calibration_pool",
                  included=row["id"] in used) for row in pool]
    split.extend(dict(row, role="score", included=True) for row in score)
    write_csv(out / "curator_split.csv", split, split[0].keys())
    protocol = {**policy, "batchnorm_layer_scope": "all", "source_weights": "frozen",
                "calibration_budget_batches": [policy["batches_short"], long_batches],
                "calibration_date_boundary": boundary, "groups_by_role": {"calibration_pool": len(pool),
                                                                         "calibration_used": len(calibration), "score": len(score)},
                "group_ledger_sha256": sha256(audit / "group_ledger.csv"),
                "split_policy_sha256": sha256(policy_path), "score_manifest_sha256": sha256(out / "score.csv"),
                "calibration_manifest_sha256": sha256(out / "calibration.csv"),
                "calibration_draws_sha256": sha256(out / "calibration_draws.json")}
    write_json(out / "protocol.json", protocol)
    notice = out / "ATTRIBUTION.txt"
    notice.write_text("RiceLeafDiseaseBD v3, Munna et al. (2026). Mendeley Data, DOI 10.17632/86s4jzj2m4.3.\n"
                      "Source: https://data.mendeley.com/datasets/86s4jzj2m4/3\n"
                      "License: Creative Commons Attribution 4.0 International (https://creativecommons.org/licenses/by/4.0/).\n"
                      "The images retain their released bytes. This cohort selects and renames a subset for research.\n",
                      encoding="utf-8")
    shared = {"protocol.json": out / "protocol.json", "ATTRIBUTION.txt": notice}
    archive_bundle(out / "external_calibration.zip", "calibration", calibration, released,
                   {**shared, "calibration.csv": out / "calibration.csv",
                    "calibration_draws.json": out / "calibration_draws.json"})
    archive_bundle(out / "external_score.zip", "score", score, released, {**shared, "score.csv": out / "score.csv"})
    summary = {"design": METHOD, "release_doi": policy["release_doi"], "boundary": boundary,
               "budgets_batches": protocol["calibration_budget_batches"], "calibration_pool": summarize(pool),
               "calibration_exported": summarize(calibration), "score": summarize(score),
               "n_groups": protocol["groups_by_role"], "protocol_sha256": sha256(out / "protocol.json"),
               "bundle_sha256": {role: sha256(out / f"external_{role}.zip") for role in ("calibration", "score")}}
    write_json(out / "release_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("review", "freeze"))
    parser.add_argument("--audit", type=Path, default=Path("audit_v3"))
    parser.add_argument("--released", type=Path, default=Path("primary_v3"))
    parser.add_argument("--output", type=Path, default=Path("locked_v3_20261130"))
    parser.add_argument("--policy", type=Path, default=Path("split_policy.json"))
    args = parser.parse_args()
    if args.operation == "review":
        evidence(args.audit, args.released)
    else:
        freeze(args.audit, args.released, args.output, args.policy)
