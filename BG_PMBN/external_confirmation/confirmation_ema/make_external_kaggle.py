"""Build private Kaggle inputs and notebook entry points for external confirmation."""

import hashlib
import json
from pathlib import Path
import shutil
import zipfile


HERE = Path(__file__).resolve().parent
LOCK = HERE.parent / "locked_v3_20261130"
BG = HERE.parents[1]
OUT = HERE / "kaggle_20261202"
FIT_ZIP = "rice_external_calibration_with_checkpoint.zip"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


SETUP = '''\
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import zipfile

INPUT = Path('/kaggle/input')
TEMP = Path('/kaggle/temp')
WORKING = Path('/kaggle/working')

def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def locate_bundle(role, filename, forbidden):
    for name in forbidden:
        if next(INPUT.rglob(name), None) is not None:
            raise ValueError(f'Unexpected input for {role}: {name}')
    marker = f'external_{role}_bundle.json'
    extracted = list(INPUT.rglob(marker))
    archives = list(INPUT.rglob(filename)) if not extracted else []
    if len(extracted) == 1:
        root = extracted[0].parent
    elif not extracted and len(archives) == 1:
        root = TEMP / f'external_{role}'
        root.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(archives[0]) as reader:
            for name in reader.namelist():
                if Path(name).is_absolute() or '..' in Path(name).parts or chr(92) in name:
                    raise ValueError('Unsafe archive path')
            reader.extractall(root)
    else:
        raise ValueError(f'Attach exactly one external {role} dataset')
    if json.loads((root / marker).read_text())['role'] != role:
        raise ValueError('Wrong bundle marker')
    return root

def verify_runtime(root, expected_index):
    index = root / 'external_runtime_index.json'
    if digest(index) != expected_index:
        raise ValueError('Unexpected pinned runtime index')
    for name, expected in json.loads(index.read_text()).items():
        if digest(root / name) != expected:
            raise ValueError(f'Unexpected runtime payload for {name}')
'''


def notebook(path, intro, run):
    cells = [{"cell_type": "markdown", "source": intro.splitlines(True), "metadata": {}, "id": "intro"}]
    for name, body in (("setup", SETUP), ("run", run)):
        compile(body, name, "exec")
        cells.append({"cell_type": "code", "source": body.splitlines(True), "metadata": {}, "id": name,
                      "execution_count": None, "outputs": []})
    data = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def build():
    verified = json.loads((LOCK / "verification.json").read_text(encoding="utf-8"))
    protocol = json.loads((LOCK / "protocol.json").read_text(encoding="utf-8"))
    if digest(LOCK / "protocol.json") != verified["protocol_sha256"]:
        raise ValueError("The locked study protocol has changed")
    for role in ("calibration", "score"):
        if digest(LOCK / f"external_{role}.zip") != verified["archive_sha256"][role]:
            raise ValueError(f"The {role} archive differs from the verified release")
    pilot = BG / "pilot" / "release_20261130" / "fit"
    runtime = {name: pilot / name for name in ("checkpoint.pth", "pilot.py", "curate.py")}
    runtime.update({"external_ema.py": HERE / "external_ema.py", "dev_ema.py": BG / "development_ema" / "dev_ema.py",
                    "dev_blend.py": BG / "development_blend" / "dev_blend.py"})
    index = {name: digest(path) for name, path in runtime.items()}
    if index["checkpoint.pth"] != protocol["source_checkpoint_sha256"]:
        raise ValueError("The BRRI source model differs from the lock")
    index_data = (json.dumps(index, sort_keys=True, indent=2) + "\n").encode()
    index_sha = hashlib.sha256(index_data).hexdigest()
    OUT.mkdir(exist_ok=False)
    bundle = OUT / FIT_ZIP
    with zipfile.ZipFile(LOCK / "external_calibration.zip") as source, zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_STORED) as target:
        for entry in source.infolist():
            with source.open(entry) as reader, target.open(entry, "w") as writer:
                shutil.copyfileobj(reader, writer)
        for name, file in runtime.items():
            target.write(file, f"runtime/{name}")
        target.writestr("runtime/external_runtime_index.json", index_data)
    with zipfile.ZipFile(bundle) as archive:
        if any("score.csv" in name or "external_score_bundle" in name for name in archive.namelist()):
            raise ValueError("Calibration archive contains a held-out cohort artifact")
    notebook(OUT / "Rice_External_EMA_Fit.ipynb",
             "# Rice external EMA fit\n\nAttach only **Rice External EMA Fit Inputs** and select GPU. Save & Run All. The job uses the frozen BRRI checkpoint with 602 label-redacted calibration photographs and writes 12 paired EMA states.\n",
             f'''\
data = locate_bundle('calibration', '{FIT_ZIP}',
                     ('external_score_bundle.json', 'external_score.zip', 'score.csv'))
runtime = data / 'runtime'
verify_runtime(runtime, '{index_sha}')
subprocess.run([sys.executable, '-B', str(runtime / 'external_ema.py'), 'fit',
                '--data', str(data), '--output', str(WORKING / 'external_ema_fit')], check=True)
''')
    notebook(OUT / "Rice_External_EMA_Score.ipynb",
             "# Rice external EMA score\n\nAttach **Rice External EMA Score Inputs** and the successful **Rice External EMA Fit** notebook output. Select GPU and Save & Run All. The job scores the 1,471 held-out groups using the frozen source checkpoint and saved EMA buffers.\n",
             f'''\
data = locate_bundle('score', 'external_score.zip',
                     ('external_calibration_bundle.json', '{FIT_ZIP}', 'calibration.csv'))
receipts = list(INPUT.rglob('external_ema_fit_receipt.json'))
if len(receipts) != 1:
    raise ValueError('Attach the single committed external Fit output')
fit = receipts[0].parent
runtime = fit / 'runtime'
verify_runtime(runtime, '{index_sha}')
subprocess.run([sys.executable, '-B', str(runtime / 'external_ema.py'), 'score',
                '--data', str(data), '--fit-output', str(fit), '--output', str(WORKING / 'external_ema_score')], check=True)
''')
    output = {"protocol_sha256": verified["protocol_sha256"], "fit_zip_sha256": digest(bundle),
              "score_zip_sha256": verified["archive_sha256"]["score"], "runtime_index_sha256": index_sha,
              "runtime_files": index}
    (OUT / "build_receipt.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    build()
