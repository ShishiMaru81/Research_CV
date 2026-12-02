"""Export the two authoritative image classes from the versioned metadata workbook."""

from collections import Counter
import argparse
import csv
from pathlib import Path

from openpyxl import load_workbook


def export(workbook, output):
    mapping = {"Healthy": "healthy", "Rice Tungro": "tungro"}
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        rows = iter(book["Image_Metadata"].values)
        columns = next(rows)
        if columns[:3] != ("Class", "Original_Filename", "New_Filename"):
            raise ValueError("Unexpected workbook layout")
        matched = [(mapping[row[0]], row[1], row[2]) for row in rows if row and row[0] in mapping]
    finally:
        book.close()
    if Counter(row[0] for row in matched) != {"healthy": 1575, "tungro": 2244}:
        raise ValueError("The workbook does not match the archive's two declared classes")
    if len({(label, current.casefold()) for label, _, current in matched}) != len(matched):
        raise ValueError("Nonunique release image name within a class")
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("label", "original_filename", "release_filename"))
        writer.writerows(matched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.workbook, args.output)
