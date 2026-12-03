"""Build a machine-readable ledger of manuscript-v2 quantitative claims.

Every value is derived at runtime from CSV files under ``frozen_results_v2``.
The script refuses inputs outside that directory and never reads the v1 freeze.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
V2 = (ROOT / "frozen_results_v2").resolve()
OUTPUT = ROOT / "paper" / "manuscript_v2_source_ledger.csv"


def load_csv(name: str) -> pd.DataFrame:
    path = (V2 / name).resolve()
    if V2 not in path.parents:
        raise ValueError(f"Input escapes frozen_results_v2: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Required frozen v2 CSV missing: {path}")
    return pd.read_csv(path)


def digest(name: str) -> str:
    path = V2 / name
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add(
    rows: list[dict[str, object]],
    claim: str,
    source: str,
    columns: str,
    value: object,
    operation: str,
) -> None:
    rows.append(
        {
            "claim": claim,
            "source_csv": f"frozen_results_v2/{source}",
            "source_columns": columns,
            "operation": operation,
            "value": value,
            "source_sha256": digest(source),
        }
    )


def main() -> None:
    manifest = load_csv("manifest.csv")
    indataset = load_csv("indataset_results.csv")
    cross = load_csv("crossdataset_matrix.csv")
    gaps = load_csv("generalization_gap.csv")
    transfer = load_csv("transfer_all_seeds.csv")
    transfer_cells = load_csv("transfer_cell_mean_std.csv")
    stats = load_csv("stats_tests.csv")
    sam42 = load_csv("crossdataset_matrix_masked_sam_leaf.csv")
    sam24 = load_csv("crossdataset_matrix_masked_sam_leaf_seed2024.csv")
    hsv = load_csv("crossdataset_matrix_masked_hsv_leaf.csv")
    masked_summary = load_csv("masked_summary_sam_leaf.csv")
    dino_in = load_csv("dinov2_indataset.csv")
    dino_cross = load_csv("dinov2_crossdataset.csv")
    adabn = load_csv("adabn_results.csv")
    gradcam = load_csv("gradcam_records.csv")
    gradcam_summary = load_csv("gradcam_negative_summary.csv")
    lodo = load_csv("lodo_all_seeds.csv")

    rows: list[dict[str, object]] = []
    add(rows, "corpus_images", "manifest.csv", "image_path", len(manifest), "row_count")
    add(
        rows,
        "dataset_counts",
        "manifest.csv",
        "dataset",
        json.dumps(manifest["dataset"].value_counts().sort_index().to_dict()),
        "value_counts",
    )
    add(
        rows,
        "split_counts",
        "manifest.csv",
        "split",
        json.dumps(manifest["split"].value_counts().sort_index().to_dict()),
        "value_counts",
    )
    add(
        rows,
        "indataset_mean_macro_f1",
        "indataset_results.csv",
        "macro_f1",
        indataset["macro_f1"].mean(),
        "mean",
    )
    add(
        rows,
        "baseline_cross_mean_macro_f1",
        "crossdataset_matrix.csv",
        "macro_f1",
        cross["macro_f1"].mean(),
        "mean",
    )
    add(
        rows,
        "baseline_mean_generalization_gap",
        "generalization_gap.csv",
        "generalization_gap",
        gaps["generalization_gap"].mean(),
        "mean",
    )

    default = transfer[transfer["augmentation"] == "default"]
    strong = transfer[transfer["augmentation"] == "strong"]
    add(
        rows,
        "multiseed_default_mean_cross_macro_f1",
        "transfer_all_seeds.csv",
        "augmentation,cross_macro_f1",
        default["cross_macro_f1"].mean(),
        "filter default; mean",
    )
    add(
        rows,
        "multiseed_strong_mean_cross_macro_f1",
        "transfer_all_seeds.csv",
        "augmentation,cross_macro_f1",
        strong["cross_macro_f1"].mean(),
        "filter strong; mean",
    )
    for condition in ("default", "strong"):
        selected_cells = transfer_cells[
            transfer_cells["augmentation"] == condition
        ]
        add(
            rows,
            f"{condition}_mean_of_cell_mean_cross_macro_f1",
            "transfer_cell_mean_std.csv",
            "augmentation,cross_mean",
            selected_cells["cross_mean"].mean(),
            f"filter {condition}; mean across transfer cells",
        )
    aug_test = stats[
        stats["claim"] == "augmentation_gt_baseline_mean_over_seeds_18_cells"
    ]
    if len(aug_test) != 1:
        raise ValueError("Expected one cell-mean augmentation test in stats_tests.csv")
    for column in ("n", "n_positive", "mean_delta", "statistic", "pvalue"):
        add(
            rows,
            f"augmentation_cell_mean_{column}",
            "stats_tests.csv",
            f"claim,{column}",
            aug_test.iloc[0][column],
            "select augmentation cell-mean claim",
        )

    for label, source, frame in (
        ("sam_seed42", "crossdataset_matrix_masked_sam_leaf.csv", sam42),
        (
            "sam_seed2024",
            "crossdataset_matrix_masked_sam_leaf_seed2024.csv",
            sam24,
        ),
        ("hsv_seed42", "crossdataset_matrix_masked_hsv_leaf.csv", hsv),
    ):
        add(
            rows,
            f"{label}_mean_macro_f1",
            source,
            "macro_f1",
            frame["macro_f1"].mean(),
            "mean",
        )
    for column in masked_summary.columns:
        add(
            rows,
            f"sam_two_seed_{column}",
            "masked_summary_sam_leaf.csv",
            column,
            masked_summary.iloc[0][column],
            "single frozen summary row",
        )

    add(
        rows,
        "dinov2_indataset_mean_macro_f1",
        "dinov2_indataset.csv",
        "macro_f1",
        dino_in["macro_f1"].mean(),
        "mean",
    )
    add(
        rows,
        "dinov2_cross_mean_macro_f1",
        "dinov2_crossdataset.csv",
        "macro_f1",
        dino_cross["macro_f1"].mean(),
        "mean",
    )
    add(
        rows,
        "adabn_mean_delta_macro_f1",
        "adabn_results.csv",
        "delta_macro_f1",
        adabn["delta_macro_f1"].mean(),
        "mean",
    )
    add(
        rows,
        "adabn_positive_cells",
        "adabn_results.csv",
        "delta_macro_f1",
        int((adabn["delta_macro_f1"] > 0).sum()),
        "count > 0",
    )
    add(
        rows,
        "gradcam_sample_count",
        "gradcam_records.csv",
        "image_path",
        len(gradcam),
        "row_count",
    )
    for metric in ("mannwhitney_u_statistic", "mannwhitney_p_value"):
        selected = gradcam_summary[gradcam_summary["metric"] == metric]
        if len(selected) != 1:
            raise ValueError(f"Expected one Grad-CAM summary row for {metric}")
        add(
            rows,
            f"gradcam_{metric}",
            "gradcam_negative_summary.csv",
            "metric,value",
            selected.iloc[0]["value"],
            f"select metric={metric}",
        )
    add(
        rows,
        "lodo_mean_macro_f1",
        "lodo_all_seeds.csv",
        "macro_f1",
        lodo["macro_f1"].mean(),
        "mean",
    )

    ledger = pd.DataFrame(rows)
    numeric = pd.to_numeric(ledger["value"], errors="coerce")
    if np.isinf(numeric.dropna().to_numpy()).any():
        raise ValueError("Ledger contains infinite numeric values")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(OUTPUT, index=False)
    print(f"Shape: {ledger.shape}")
    print(ledger.head())
    print(ledger.describe(include="all"))
    print(f"File written: {OUTPUT}")


if __name__ == "__main__":
    main()
