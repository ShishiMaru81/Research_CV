"""Run the locked Score function on CPU from the verified Kaggle Fit output."""

import json
from pathlib import Path, PurePosixPath
import sys
from tempfile import TemporaryDirectory
import zipfile

import cv2
import torch

from verify_paddy_outputs import HERE, RELEASE, digest, verify_fit


def main():
    remote = HERE / "results_20261202"
    output = HERE / "results_cpu_fallback_20261202"
    output.mkdir()
    fit = remote / "paddy_fit"
    build = json.loads((RELEASE / "build_receipt.json").read_text())
    protocol = json.loads((RELEASE / "protocol.json").read_text())
    verify_fit(fit, protocol, build)
    runtime = fit / "runtime"
    sys.path.insert(0, str(runtime))
    from paddy_confirm import score

    archive = RELEASE / "paddy_score.zip"
    if digest(archive) != "ef701c3f6a127bb190f9df53fda253d4b396c0553c4659827d0470bb35db64f3":
        raise ValueError("Wrong locked Score archive")
    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    torch.manual_seed(42)
    print("Starting CPU inference with the verified Kaggle Fit states.", flush=True)
    with TemporaryDirectory(dir=output, prefix="score_input_") as tmp, zipfile.ZipFile(archive) as bundle:
        if any(PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts for name in bundle.namelist()):
            raise ValueError("Unsafe Score archive member")
        bundle.extractall(tmp)
        score(Path(tmp), fit, output / "paddy_score", build["protocol_sha256"], torch.device("cpu"))

    with zipfile.ZipFile(output / "paddy_score_cpu_raw.zip", "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted((output / "paddy_score").iterdir()):
            bundle.write(path, path.relative_to(output).as_posix())


if __name__ == "__main__":
    main()
