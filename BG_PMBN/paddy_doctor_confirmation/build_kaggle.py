"""Package the cultivar-disjoint inputs and portable Kaggle notebooks."""

import hashlib
import json
from pathlib import Path
import zipfile

from curate_paddy import BASE, HERE, read_json, read_csv, sha256, write_csv, write_json


FIELDS = ("id", "group", "cultivar", "raw_sha256", "pixel_sha256")


def notebook(role, protocol_digest, archive_digest, runtime_hashes, path):
    is_fit = role == "calibration"
    operation = "fit" if is_fit else "score"
    source = f"""from pathlib import Path, PurePosixPath
import hashlib
import json
import subprocess
import sys
import zipfile

INPUT = Path('/kaggle/input')
ROLE = {role!r}
OTHER = 'score' if ROLE == 'calibration' else 'calibration'
INDEX = f'paddy_{{ROLE}}_bundle.json'
ARCHIVE = f'paddy_{{ROLE}}.zip'
FILES = [p for p in INPUT.rglob('*') if p.is_file()]
blocked = {{f'paddy_{{OTHER}}_bundle.json', f'paddy_{{OTHER}}.zip', f'{{OTHER}}.csv'}}
if any(p.name in blocked for p in FILES):
    raise ValueError('Wrong input role mounted')

def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

marks = [p for p in FILES if p.name == INDEX]
archives = [p for p in FILES if p.name == ARCHIVE]
receipts = [p for p in FILES if p.name == 'paddy_fit_receipt.json']
if len(receipts) != {0 if is_fit else 1}:
    raise ValueError('Wrong number of committed fit inputs')
fit_output = None if not receipts else receipts[0].parent
fit_mount = None if fit_output is None else fit_output.parent
if fit_output is not None and (fit_output.name != 'paddy_fit' or fit_mount.name != 'paddy-doctor-deep-bn-fit'):
    raise ValueError('Unexpected Fit notebook output path')

def check_mount(extras):
    artifacts = []
    for path in extras:
        if fit_output is not None and path.is_relative_to(fit_output):
            continue
        if (fit_mount is not None and path.parent == fit_mount and path.name.startswith('__')
                and path.suffix in {{'.html', '.ipynb', '.json', '.log', '.py'}}):
            artifacts.append(path.name)
            continue
        raise ValueError(f'Unexpected mounted input: {{path.relative_to(INPUT)}}')
    if artifacts:
        print('Kaggle notebook metadata beside frozen Fit output:', sorted(artifacts), flush=True)

if len(marks) == 1 and not archives:
    data = marks[0].parent
    check_mount(p for p in FILES if not p.is_relative_to(data))
elif len(archives) == 1 and not marks:
    archive = archives[0]
    check_mount(p for p in FILES if p != archive)
    if digest(archive) != {archive_digest!r}:
        raise ValueError('Wrong version of the input zip')
    data = Path('/kaggle/temp') / f'paddy_{{ROLE}}'
    data.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as bundle:
        if any(PurePosixPath(entry).is_absolute() or '..' in PurePosixPath(entry).parts for entry in bundle.namelist()):
            raise ValueError('Unsafe archive member')
        bundle.extractall(data)
else:
    raise ValueError('Attach exactly one locked study bundle for this role')

runtime = (data if fit_output is None else fit_output) / 'runtime'
expected = {runtime_hashes!r}
for name, identity in expected.items():
    if digest(runtime / name) != identity:
        raise ValueError(f'Wrong runtime file: {{name}}')
args = [sys.executable, '-B', '-u', str(runtime / 'paddy_confirm.py'), {operation!r},
        '--data', str(data), '--output', '/kaggle/working/paddy_{operation}',
        '--protocol-sha256', {protocol_digest!r}]
if fit_output is not None:
    args.extend(['--fit-output', str(fit_output)])
subprocess.run(args, check=True)
"""
    description = ("Use the private Paddy Doctor Deep BN Fit Inputs dataset alone."
                   if is_fit else "Use the private Paddy Doctor Deep BN Score Inputs dataset and the successful Fit notebook output.")
    cells = [
        {"cell_type": "markdown", "id": "overview", "metadata": {},
         "source": [f"# Paddy Doctor Deep BN {operation.title()}\n", "\n", description + "\n"]},
        {"cell_type": "code", "id": "locked-run", "metadata": {}, "execution_count": None, "outputs": [],
         "source": source.splitlines(keepends=True)},
    ]
    compile(source, str(path), "exec")
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8", newline="\n")


def role_rows(ledger, role):
    records = [row for row in ledger if row["role"] == role]
    return sorted([dict({key: row[key] for key in ("id", "group", "cultivar")}, raw_sha256=row["byte_sha"],
                        pixel_sha256=row["pixel_sha"], **({"label": row["label"]} if role == "score" else {}))
                   for row in records], key=lambda row: row["id"])


def build():
    policy = read_json(HERE / "policy.json")
    curated = HERE / "cohort_20261202"
    audit = read_json(curated / "audit.json")
    ledger_file = curated / "group_ledger.csv"
    if sha256(ledger_file) != audit["ledger_sha256"] or sha256(curated / "draws.json") != audit["draws_sha256"]:
        raise ValueError("The curation release changed")
    ledger = read_csv(ledger_file)
    roles = {role: role_rows(ledger, role) for role in ("calibration", "score")}
    for key in FIELDS:
        if {row[key] for row in roles["calibration"]}.intersection(row[key] for row in roles["score"]):
            raise ValueError(f"Roles share {key} values")
    if (len(roles["calibration"]), len(roles["score"])) != (audit["calibration_groups_used"], audit["score_groups"]):
        raise ValueError("Unexpected bundle role counts")
    release = HERE / "kaggle_20261202"
    release.mkdir(exist_ok=False)
    for role, rows in roles.items():
        write_csv(release / f"{role}.csv", rows, (*FIELDS, "label") if role == "score" else FIELDS)
    protocol_path = release / "protocol.json"
    protocol = {**policy, "policy_sha256": sha256(HERE / "policy.json"), "audit_sha256": sha256(curated / "audit.json"),
                "ledger_sha256": audit["ledger_sha256"], "draws_sha256": audit["draws_sha256"],
                "disjoint_draws": audit["disjoint_calibration_draws"], "score_support": audit["score_support"]}
    for role, rows in roles.items():
        protocol[f"{role}_groups"] = len(rows)
        protocol[f"{role}_manifest_sha256"] = sha256(release / f"{role}.csv")
    write_json(protocol_path, protocol)
    protocol_sha = sha256(protocol_path)
    pilot = BASE / "pilot/release_20261130/fit"
    runtime = {p.name: p for p in (
        pilot / "pilot.py", pilot / "curate.py", pilot / "checkpoint.pth",
        BASE / "development_blend/dev_blend.py", BASE / "development_ema/dev_ema.py",
        BASE / "development_deep_bn/deep_bn.py", HERE / "paddy_confirm.py",
    )}
    runtime_hashes = {name: sha256(path) for name, path in runtime.items()}
    index = read_json(pilot / "pilot_fit_bundle.json")["files"]
    for key in ("pilot.py", "curate.py", "checkpoint.pth"):
        if runtime_hashes[key] != index[key]:
            raise ValueError("Unexpected pilot runner or checkpoint")
    if runtime_hashes["checkpoint.pth"] != policy["checkpoint_sha256"]:
        raise ValueError("Unexpected source checkpoint")
    manifest = {row["id"]: row["path"] for row in ledger}
    zip_hashes = {}
    for role, rows in roles.items():
        path = release / f"paddy_{role}.zip"
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as bundle:
            bundle.writestr(f"paddy_{role}_bundle.json", json.dumps({"role": role, "schema": 1}) + "\n")
            bundle.write(protocol_path, "protocol.json")
            bundle.write(release / f"{role}.csv", f"{role}.csv")
            if role == "calibration":
                bundle.write(curated / "draws.json", "draws.json")
                for name, file in runtime.items():
                    bundle.write(file, f"runtime/{name}")
            for row in rows:
                file = HERE / "extracted" / manifest[row["id"]]
                if sha256(file) != row["raw_sha256"]:
                    raise ValueError(f"Source photograph changed for {row['id']}")
                bundle.write(file, f"images/{row['id']}.jpg")
        zip_hashes[role] = sha256(path)
        notebook(role, protocol_sha, zip_hashes[role], runtime_hashes,
                 release / ("Paddy_Doctor_Deep_BN_Fit.ipynb" if role == "calibration" else "Paddy_Doctor_Deep_BN_Score.ipynb"))
        print(path.name, len(rows), path.stat().st_size, zip_hashes[role], flush=True)
    write_json(release / "build_receipt.json", {"protocol_sha256": protocol_sha, "bundles": zip_hashes, "runtime": runtime_hashes})


if __name__ == "__main__":
    build()
