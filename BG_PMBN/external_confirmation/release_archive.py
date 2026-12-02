"""Read the pinned Mendeley ZIP from its directory, footer and downloaded ranges."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile


ARCHIVE_URL = ("https://data.mendeley.com/public-files/datasets/86s4jzj2m4/"
               "files/bdd5d753-3c16-4491-bc4a-5d003ec9e386/file_downloaded")
ARCHIVE_SIZE = 5632829086
DIRECTORY_OFFSET = 5628799741
DIRECTORY_SIZE = 4029247
TAIL_SIZE = 65536
CLASSES = {"Healthy": "healthy", "Rice Tungro": "tungro"}
ROOT = "RiceLeafDiseaseBD"
MAX_RANGE = 96 * 1024 * 1024


class ArchiveRanges:
    def __init__(self, segments):
        self.segments = [(start, start + path.stat().st_size, path) for start, path in sorted(segments)]
        self.position = 0

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = (0, self.position, ARCHIVE_SIZE)[whence] + offset
        if self.position < 0:
            raise OSError("Invalid archive offset")
        return self.position

    def read(self, size=-1):
        end = ARCHIVE_SIZE if size < 0 else min(self.position + size, ARCHIVE_SIZE)
        if end <= self.position:
            return b""
        chunks = []
        while self.position < end:
            for first, last, path in self.segments:
                if first <= self.position < last:
                    limit = min(end, last)
                    with path.open("rb") as stream:
                        stream.seek(self.position - first)
                        chunks.append(stream.read(limit - self.position))
                    self.position = limit
                    break
            else:
                raise OSError(f"Missing bytes at archive offset {self.position}")
        return b"".join(chunks)


def selected_member(name):
    parts = PurePosixPath(name).parts
    if (len(parts) == 4 and parts[:2] == (ROOT, "Original images")
            and parts[2] in CLASSES and parts[3].lower().endswith(".jpg")):
        return "image", CLASSES[parts[2]]
    if (len(parts) == 5 and parts[:2] == (ROOT, "Annotated images ( visual with labels)")
            and parts[2] == "Rice Tungro" and parts[3] == "labels" and parts[4].lower().endswith(".txt")):
        return "annotation", "tungro"
    return None


def plan(downloads):
    directory = downloads / "v3_zip_directory.bin"
    footer = downloads / "v3_zip_tail.bin"
    if directory.stat().st_size != DIRECTORY_SIZE or footer.stat().st_size != TAIL_SIZE:
        raise ValueError("Incorrect archive index sizes")
    with zipfile.ZipFile(ArchiveRanges([(DIRECTORY_OFFSET, directory), (ARCHIVE_SIZE - TAIL_SIZE, footer)])) as archive:
        entries = sorted(archive.infolist(), key=lambda item: item.header_offset)
    records, ranges = [], []
    for index, item in enumerate(entries):
        role = selected_member(item.filename)
        if role is None:
            continue
        stop = entries[index + 1].header_offset if index + 1 < len(entries) else DIRECTORY_OFFSET
        start = item.header_offset
        if ranges and ranges[-1][1] == start and stop - ranges[-1][0] <= MAX_RANGE:
            ranges[-1][1] = stop
        else:
            ranges.append([start, stop])
        records.append(dict(member=item.filename, kind=role[0], label=role[1], start=start,
                            compressed=item.compress_size, size=item.file_size, crc32=f"{item.CRC:08x}"))
    observed = Counter((row["kind"], row["label"]) for row in records)
    if len(entries) != 26182 or observed != {("image", "healthy"):1575, ("image", "tungro"):2244,
                                                           ("annotation", "tungro"):2244}:
        raise ValueError(f"Unexpected archive membership: {len(entries)}, {observed}")
    with (downloads / "member_index.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    plan_rows = [{"start": start, "stop": stop, "file": f"range_{index:02d}.bin"}
                 for index, (start, stop) in enumerate(ranges, start=1)]
    (downloads / "ranges.json").write_text(json.dumps(plan_rows, indent=2) + "\n", encoding="utf-8")
    print(len(plan_rows), "HTTP ranges for", len(records), "members totaling",
          sum(row["stop"] - row["start"] for row in plan_rows), "bytes")
    print(observed)


def extract(downloads, output):
    segments = [(DIRECTORY_OFFSET, downloads / "v3_zip_directory.bin"),
                (ARCHIVE_SIZE - TAIL_SIZE, downloads / "v3_zip_tail.bin")]
    for request in json.loads((downloads / "ranges.json").read_text(encoding="utf-8")):
        path = downloads / request["file"]
        if path.stat().st_size != request["stop"] - request["start"]:
            raise ValueError(f"Incorrect range length for {path.name}")
        segments.append((request["start"], path))
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with zipfile.ZipFile(ArchiveRanges(segments)) as archive:
        for item in archive.infolist():
            role = selected_member(item.filename)
            if role is None:
                continue
            kind, label = role
            leaf = PurePosixPath(item.filename).name
            if PurePosixPath(leaf).name != leaf or any(char in leaf for char in ("\\", ":")):
                raise ValueError(f"Unsafe member name: {leaf}")
            relative = (Path("data/raw/mendeley_86s4jzj2m4_v3") if kind == "image" else Path("annotations")) / label / leaf
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = archive.read(item)
            with path.open("xb") as stream:
                stream.write(payload)
            rows.append({"member": item.filename, "path": relative.as_posix(), "kind": kind, "label": label,
                         "sha256": hashlib.sha256(payload).hexdigest(), "crc32": f"{item.CRC:08x}"})
    with (output / "extracted_members.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Verified and extracted", Counter((r["kind"], r["label"]) for r in rows))


def fetch(downloads):
    ranges = json.loads((downloads / "ranges.json").read_text(encoding="utf-8"))

    def download(request):
        first, last = request["start"], request["stop"] - 1
        path = downloads / request["file"]
        pending = path.with_suffix(".partial")
        completed = subprocess.run(
            ["curl.exe", "--proto", "=https", "--location", "--fail", "--silent", "--show-error",
             "--retry", "2", "--connect-timeout", "15", "--max-time", "240", "--range", f"{first}-{last}",
             "--max-filesize", str(last - first + 1), "--write-out", "%{http_code}\t%header{content-range}",
             "--output", str(pending), ARCHIVE_URL], capture_output=True, text=True, check=True,
        )
        if completed.stdout.strip() != f"206\tbytes {first}-{last}/{ARCHIVE_SIZE}" or pending.stat().st_size != last - first + 1:
            raise ValueError(f"Unexpected HTTP range for {path.name}: {completed.stdout!r}")
        if path.exists():
            raise FileExistsError(path)
        pending.rename(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        print(path.name, path.stat().st_size, "bytes verified", flush=True)
        return {**request, "sha256": digest}

    with ThreadPoolExecutor(max_workers=4) as workers:
        verified = list(workers.map(download, ranges))
    (downloads / "range_receipt.json").write_text(json.dumps(verified, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("plan", "fetch", "extract"))
    parser.add_argument("--downloads", type=Path, default=Path("downloads"))
    parser.add_argument("--output", type=Path, default=Path("primary_v3"))
    options = parser.parse_args()
    if options.operation == "plan":
        plan(options.downloads)
    elif options.operation == "fetch":
        fetch(options.downloads)
    else:
        extract(options.downloads, options.output)
