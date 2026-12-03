"""Build manuscript-v2 figures and tables from the frozen quantitative results.

This is intentionally the only artifact-generation entry point for paper v2.
It never searches for alternate data: every quantitative input is a named CSV
under ``frozen_results_v2`` and is validated before any output is written.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SEED = 20240909
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
FROZEN = (ROOT / "frozen_results_v2").resolve()
FIGURES = ROOT / "paper" / "figures_v2"
TABLES = ROOT / "paper" / "tables_v2"

DATASETS = ["riceleafbd", "dhan_shomadhan", "brri_rice_disease_pest"]
MODELS = ["mobilenetv2_100", "efficientnet_b0", "resnet50"]
DATASET_LABELS = {
    "riceleafbd": "RiceLeafBD",
    "dhan_shomadhan": "Dhan-Shomadhan",
    "brri_rice_disease_pest": "BRRI",
}
MODEL_LABELS = {
    "mobilenetv2_100": "MobileNetV2",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet50": "ResNet50",
    "dinov2": "DINOv2",
}
CONDITION_LABELS = {
    "raw_seed42": "Raw (seed 42)",
    "sam_seed42": "SAM (seed 42)",
    "sam_seed2024": "SAM (seed 2024)",
    "hsv_seed42": "HSV (seed 42)",
}

SCHEMAS: dict[str, tuple[set[str], int]] = {
    "indataset_results.csv": (
        {"model", "dataset", "seed", "accuracy", "macro_f1", "n_samples"},
        9,
    ),
    "crossdataset_matrix.csv": (
        {
            "train_dataset",
            "test_dataset",
            "model",
            "seed",
            "accuracy",
            "macro_f1",
            "n_samples",
        },
        18,
    ),
    "generalization_gap.csv": (
        {
            "train_dataset",
            "test_dataset",
            "model",
            "seed",
            "in_dataset_macro_f1",
            "cross_macro_f1",
            "generalization_gap",
        },
        18,
    ),
    "mitigation_pairwise_aug.csv": (
        {
            "train_dataset",
            "test_dataset",
            "model",
            "seed",
            "baseline_cross_macro_f1",
            "aug_cross_macro_f1",
            "cross_f1_improvement",
            "gap_reduction",
        },
        18,
    ),
    "crossdataset_matrix_masked_sam_leaf.csv": (
        {
            "train_dataset",
            "test_dataset",
            "model",
            "seed",
            "condition",
            "macro_f1",
            "n_samples",
        },
        18,
    ),
    "crossdataset_matrix_masked_sam_leaf_seed2024.csv": (
        {
            "train_dataset",
            "test_dataset",
            "model",
            "seed",
            "condition",
            "macro_f1",
            "n_samples",
        },
        18,
    ),
    "crossdataset_matrix_masked_hsv_leaf.csv": (
        {
            "train_dataset",
            "test_dataset",
            "model",
            "seed",
            "condition",
            "macro_f1",
            "n_samples",
        },
        18,
    ),
    "masked_summary_sam_leaf.csv": (
        {
            "condition",
            "n_seeds",
            "n_pairs",
            "mean_cross_macro_f1",
            "std_cross_macro_f1",
            "mean_paired_delta",
        },
        1,
    ),
    "dinov2_indataset.csv": (
        {"model", "dataset", "seed", "accuracy", "macro_f1", "n_samples"},
        9,
    ),
    "dinov2_crossdataset.csv": (
        {
            "model",
            "train_dataset",
            "test_dataset",
            "seed",
            "accuracy",
            "macro_f1",
            "n_samples",
        },
        18,
    ),
    "adabn_results.csv": (
        {
            "train_dataset",
            "test_dataset",
            "model",
            "seed",
            "baseline_macro_f1",
            "adabn_macro_f1",
            "delta_macro_f1",
        },
        18,
    ),
    "adabn_labelshift.csv": (
        {
            "train_dataset",
            "test_dataset",
            "model",
            "seed",
            "delta_macro_f1",
            "tv_distance",
            "kl_sym",
        },
        18,
    ),
    "gradcam_negative_summary.csv": ({"metric", "value"}, 19),
    "gradcam_records.csv": (
        {
            "true_label",
            "pred_label",
            "correct",
            "border_attention_fraction",
            "border_attention_enrichment",
            "model_name",
        },
        12,
    ),
    "lodo_all_seeds.csv": (
        {"held_out_dataset", "model", "seed", "macro_f1", "n_samples"},
        27,
    ),
}

INPUTS: dict[str, Path] = {}
OUTPUTS: list[Path] = []


def _source_path(name: str) -> Path:
    """Resolve a requested input and reject path traversal/symlink escape."""
    requested = FROZEN / name
    resolved = requested.resolve(strict=True)
    if not resolved.is_relative_to(FROZEN):
        raise ValueError(f"Input resolves outside frozen_results_v2: {requested}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Required input is not a file: {requested}")
    return resolved


def load(name: str) -> pd.DataFrame:
    if name not in SCHEMAS:
        raise KeyError(f"Unregistered input requested: {name}")
    try:
        path = _source_path(name)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing required frozen input: frozen_results_v2/{name}"
        ) from exc
    frame = pd.read_csv(path)
    required, expected_rows = SCHEMAS[name]
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    if len(frame) != expected_rows:
        raise ValueError(
            f"{name}: expected {expected_rows} rows, observed {len(frame)}"
        )
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError(f"{name}: required fields contain missing values")
    for metric in ("accuracy", "macro_f1", "cross_macro_f1", "in_dataset_macro_f1"):
        if metric in frame and not frame[metric].between(0, 1).all():
            raise ValueError(f"{name}: {metric} must lie in [0, 1]")
    if "n_samples" in frame and not (frame["n_samples"] > 0).all():
        raise ValueError(f"{name}: n_samples must be positive")
    INPUTS[name] = path
    return frame


def assert_unique(frame: pd.DataFrame, columns: Sequence[str], source: str) -> None:
    duplicated = frame.duplicated(list(columns), keep=False)
    if duplicated.any():
        raise ValueError(
            f"{source}: duplicate keys for {list(columns)}:\n"
            f"{frame.loc[duplicated, list(columns)].to_string(index=False)}"
        )


def pair_label(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["train_dataset"].map(DATASET_LABELS)
        + r" $\rightarrow$ "
        + frame["test_dataset"].map(DATASET_LABELS)
    )


def label_common(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in ("dataset", "train_dataset", "test_dataset", "held_out_dataset"):
        if column in out:
            out[column] = out[column].map(DATASET_LABELS)
            if out[column].isna().any():
                raise ValueError(f"Unknown dataset label in {column}")
    if "model" in out:
        out["model"] = out["model"].map(MODEL_LABELS)
        if out["model"].isna().any():
            raise ValueError("Unknown model label")
    return out


def _escape_latex(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def write_table(
    stem: str, frame: pd.DataFrame, caption: str, sources: Iterable[str]
) -> None:
    source_list = list(sources)
    output = frame.copy()
    output["source"] = "; ".join(f"frozen_results_v2/{name}" for name in source_list)
    csv_path = TABLES / f"{stem}.csv"
    tex_path = TABLES / f"{stem}.tex"
    output.to_csv(csv_path, index=False, float_format="%.6f", lineterminator="\n")

    formatted = output.drop(columns="source").copy()
    for column in formatted.select_dtypes(include=[np.number]).columns:
        formatted[column] = formatted[column].map(
            lambda value: f"{value:.3f}" if pd.notna(value) else ""
        )
    columns = list(formatted.columns)
    alignment = "l" + "r" * (len(columns) - 1)
    rows = [
        " & ".join(_escape_latex(value) for value in row) + r" \\"
        for row in formatted.itertuples(index=False, name=None)
    ]
    source_tex = ", ".join(
        rf"\texttt{{frozen\_results\_v2/{name.replace('_', r'\_')}}}"
        for name in source_list
    )
    tex = "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{caption} Source: {source_tex}.}}",
            rf"\label{{tab:{stem.removeprefix('table_')}}}",
            rf"\begin{{tabular}}{{{alignment}}}",
            r"\toprule",
            " & ".join(_escape_latex(column) for column in columns) + r" \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    tex_path.write_text(tex, encoding="utf-8", newline="\n")
    OUTPUTS.extend([csv_path, tex_path])


def figure_note(fig: plt.Figure, sources: Iterable[str]) -> None:
    source_text = "Source: " + ", ".join(
        f"frozen_results_v2/{name}" for name in sources
    )
    fig.text(0.01, 0.005, source_text, ha="left", va="bottom", fontsize=7, color="0.35")


def save_figure(
    stem: str,
    fig: plt.Figure,
    sources: Iterable[str],
    *,
    layout_top: float = 1.0,
) -> None:
    source_list = list(sources)
    figure_note(fig, source_list)
    fig.tight_layout(rect=(0, 0.035, 1, layout_top))
    description = "Quantitative source: " + ", ".join(
        f"frozen_results_v2/{name}" for name in source_list
    )
    png_path = FIGURES / f"{stem}.png"
    pdf_path = FIGURES / f"{stem}.pdf"
    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Title": stem, "Description": description, "Software": "matplotlib"},
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
        metadata={
            "Title": stem,
            "Subject": description,
            "Creator": "make_manuscript_v2_artifacts.py",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)
    OUTPUTS.extend([png_path, pdf_path])


def configure_plotting() -> None:
    sns.set_theme(context="paper", style="whitegrid", palette="colorblind")
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def build_baseline(cross: pd.DataFrame, gap: pd.DataFrame) -> None:
    keys = ["train_dataset", "test_dataset", "model", "seed"]
    assert_unique(cross, keys, "crossdataset_matrix.csv")
    assert_unique(gap, keys, "generalization_gap.csv")
    merged = cross.merge(
        gap[
            keys
            + [
                "in_dataset_macro_f1",
                "cross_macro_f1",
                "generalization_gap",
            ]
        ],
        on=keys,
        validate="one_to_one",
        suffixes=("_matrix", "_gap"),
    )
    if not np.allclose(merged["macro_f1"], merged["cross_macro_f1"]):
        raise ValueError("Baseline cross macro-F1 disagrees with generalization-gap input")
    table = label_common(
        merged[
            keys
            + [
                "n_samples",
                "in_dataset_macro_f1",
                "cross_macro_f1",
                "generalization_gap",
            ]
        ]
    ).sort_values(["train_dataset", "test_dataset", "model"])
    write_table(
        "table_transfer_baseline_gap",
        table,
        "Baseline directed cross-dataset transfer and generalization gaps.",
        ["crossdataset_matrix.csv", "generalization_gap.csv"],
    )

    heat = cross.copy()
    heat["pair"] = pair_label(heat)
    heat["model"] = heat["model"].map(MODEL_LABELS)
    matrix = heat.pivot(index="model", columns="pair", values="macro_f1").reindex(
        index=[MODEL_LABELS[m] for m in MODELS]
    )
    fig, ax = plt.subplots(figsize=(10.2, 3.2))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"label": "Cross-domain macro-F1"},
        ax=ax,
    )
    ax.set_title("Baseline cross-dataset transfer by model and directed pair")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=35)
    save_figure(
        "fig01_cross_transfer_heatmap",
        fig,
        ["crossdataset_matrix.csv"],
    )


def build_augmentation(pairwise: pd.DataFrame) -> None:
    keys = ["train_dataset", "test_dataset", "model", "seed"]
    assert_unique(pairwise, keys, "mitigation_pairwise_aug.csv")
    detail = label_common(
        pairwise[
            keys
            + [
                "baseline_cross_macro_f1",
                "aug_cross_macro_f1",
                "cross_f1_improvement",
                "gap_reduction",
            ]
        ]
    ).sort_values(["train_dataset", "test_dataset", "model"])
    write_table(
        "table_augmentation_pairwise",
        detail,
        "Seed-42 strong-augmentation paired comparison for each transfer cell.",
        ["mitigation_pairwise_aug.csv"],
    )

    summary = (
        pairwise.groupby("model", sort=False)
        .agg(
            n_cells=("cross_f1_improvement", "size"),
            baseline_mean=("baseline_cross_macro_f1", "mean"),
            augmented_mean=("aug_cross_macro_f1", "mean"),
            delta_mean=("cross_f1_improvement", "mean"),
            delta_std=("cross_f1_improvement", "std"),
            n_positive=("cross_f1_improvement", lambda x: int((x > 0).sum())),
            gap_reduction_mean=("gap_reduction", "mean"),
        )
        .reset_index()
    )
    overall = pd.DataFrame(
        [
            {
                "model": "all_models",
                "n_cells": len(pairwise),
                "baseline_mean": pairwise["baseline_cross_macro_f1"].mean(),
                "augmented_mean": pairwise["aug_cross_macro_f1"].mean(),
                "delta_mean": pairwise["cross_f1_improvement"].mean(),
                "delta_std": pairwise["cross_f1_improvement"].std(),
                "n_positive": int((pairwise["cross_f1_improvement"] > 0).sum()),
                "gap_reduction_mean": pairwise["gap_reduction"].mean(),
            }
        ]
    )
    summary["model"] = summary["model"].map(MODEL_LABELS)
    overall["model"] = "All CNNs"
    write_table(
        "table_augmentation_summary",
        pd.concat([summary, overall], ignore_index=True),
        "Seed-42 aggregate strong-augmentation effects across transfer cells.",
        ["mitigation_pairwise_aug.csv"],
    )

    plot = pairwise.copy()
    plot["pair"] = pair_label(plot)
    plot["model"] = plot["model"].map(MODEL_LABELS)
    fig, ax = plt.subplots(figsize=(10.4, 4.1))
    sns.barplot(
        data=plot,
        x="pair",
        y="cross_f1_improvement",
        hue="model",
        hue_order=[MODEL_LABELS[m] for m in MODELS],
        errorbar=None,
        ax=ax,
    )
    ax.axhline(0, color="0.2", linewidth=0.9)
    ax.set_title("Seed-42 strong-augmentation change in cross-domain macro-F1")
    ax.set_xlabel("")
    ax.set_ylabel(r"$\Delta$ macro-F1 (strong augmentation − baseline)")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="Model", ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    save_figure(
        "fig02_augmentation_delta",
        fig,
        ["mitigation_pairwise_aug.csv"],
    )


def build_masking(
    raw: pd.DataFrame,
    sam42: pd.DataFrame,
    sam2024: pd.DataFrame,
    hsv42: pd.DataFrame,
    pooled: pd.DataFrame,
) -> None:
    keys = ["train_dataset", "test_dataset", "model"]
    for name, frame in [
        ("crossdataset_matrix.csv", raw),
        ("crossdataset_matrix_masked_sam_leaf.csv", sam42),
        ("crossdataset_matrix_masked_sam_leaf_seed2024.csv", sam2024),
        ("crossdataset_matrix_masked_hsv_leaf.csv", hsv42),
    ]:
        assert_unique(frame, keys, name)
    parts = []
    for condition, frame in [
        ("raw_seed42", raw),
        ("sam_seed42", sam42),
        ("sam_seed2024", sam2024),
        ("hsv_seed42", hsv42),
    ]:
        part = frame[keys + ["macro_f1"]].copy()
        part["condition"] = condition
        parts.append(part)
    combined = pd.concat(parts, ignore_index=True)
    if len(combined) != 72:
        raise ValueError(f"Masking comparison expected 72 cells, observed {len(combined)}")

    summary = (
        combined.groupby(["condition", "model"], sort=False)
        .agg(
            n_cells=("macro_f1", "size"),
            mean_cross_macro_f1=("macro_f1", "mean"),
            std_cross_macro_f1=("macro_f1", "std"),
        )
        .reset_index()
    )
    summary["condition"] = summary["condition"].map(CONDITION_LABELS)
    summary["model"] = summary["model"].map(MODEL_LABELS)
    pooled_row = pooled.iloc[0]
    pooled_table = pd.DataFrame(
        [
            {
                "condition": "SAM pooled (seeds 42 and 2024)",
                "model": "All CNNs",
                "n_cells": int(pooled_row["n_pairs"]),
                "mean_cross_macro_f1": pooled_row["mean_cross_macro_f1"],
                "std_cross_macro_f1": pooled_row["std_cross_macro_f1"],
                "mean_paired_delta": pooled_row["mean_paired_delta"],
            }
        ]
    )
    summary["mean_paired_delta"] = np.nan
    write_table(
        "table_masking_summary",
        pd.concat([summary, pooled_table], ignore_index=True),
        "Masking comparison; the final row is the explicitly pooled SAM summary.",
        [
            "crossdataset_matrix.csv",
            "crossdataset_matrix_masked_sam_leaf.csv",
            "crossdataset_matrix_masked_sam_leaf_seed2024.csv",
            "crossdataset_matrix_masked_hsv_leaf.csv",
            "masked_summary_sam_leaf.csv",
        ],
    )

    combined["pair"] = pair_label(combined)
    combined["model"] = combined["model"].map(MODEL_LABELS)
    combined["condition"] = combined["condition"].map(CONDITION_LABELS)
    pairs = list(dict.fromkeys(combined["pair"]))
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.3), sharey=True)
    for ax, pair in zip(axes.flat, pairs, strict=True):
        subset = combined[combined["pair"] == pair]
        sns.barplot(
            data=subset,
            x="model",
            y="macro_f1",
            hue="condition",
            hue_order=list(CONDITION_LABELS.values()),
            errorbar=None,
            ax=ax,
        )
        ax.set_title(pair)
        ax.set_xlabel("")
        ax.set_ylabel("Cross-domain macro-F1")
        ax.tick_params(axis="x", rotation=20)
        if ax is not axes.flat[0]:
            ax.get_legend().remove()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[0].get_legend().remove()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=False,
    )
    fig.suptitle(
        "Raw and masked-input transfer (SAM pooled summary: "
        f"{pooled_row['mean_cross_macro_f1']:.3f} mean macro-F1, "
        f"n={int(pooled_row['n_pairs'])} cells)",
        y=0.995,
        fontsize=11,
    )
    save_figure(
        "fig03_masking_comparison",
        fig,
        [
            "crossdataset_matrix.csv",
            "crossdataset_matrix_masked_sam_leaf.csv",
            "crossdataset_matrix_masked_sam_leaf_seed2024.csv",
            "crossdataset_matrix_masked_hsv_leaf.csv",
            "masked_summary_sam_leaf.csv",
        ],
        layout_top=0.88,
    )


def build_dinov2(
    dino_in: pd.DataFrame, dino_cross: pd.DataFrame, cnn_cross: pd.DataFrame
) -> None:
    assert_unique(dino_in, ["model", "dataset", "seed"], "dinov2_indataset.csv")
    assert_unique(
        dino_cross,
        ["model", "train_dataset", "test_dataset", "seed"],
        "dinov2_crossdataset.csv",
    )
    in_table = (
        dino_in.groupby(["model", "dataset"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            n_samples=("n_samples", "first"),
        )
    )
    cross_table = (
        dino_cross.groupby(["model", "train_dataset", "test_dataset"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            n_samples=("n_samples", "first"),
        )
    )
    write_table(
        "table_dinov2_indataset",
        label_common(in_table),
        "DINOv2 linear-probe in-dataset performance across seeds.",
        ["dinov2_indataset.csv"],
    )
    write_table(
        "table_dinov2_crossdataset",
        label_common(cross_table),
        "DINOv2 linear-probe directed cross-dataset performance across seeds.",
        ["dinov2_crossdataset.csv"],
    )

    cnn = cnn_cross[["train_dataset", "test_dataset", "model", "macro_f1"]].copy()
    dino = (
        dino_cross.groupby(["train_dataset", "test_dataset", "model"], as_index=False)[
            "macro_f1"
        ]
        .mean()
    )
    comparison = pd.concat([cnn, dino], ignore_index=True)
    comparison["pair"] = pair_label(comparison)
    comparison["model"] = comparison["model"].map(MODEL_LABELS)
    fig, ax = plt.subplots(figsize=(10.4, 4.2))
    sns.barplot(
        data=comparison,
        x="pair",
        y="macro_f1",
        hue="model",
        hue_order=[MODEL_LABELS[m] for m in MODELS] + ["DINOv2"],
        errorbar=None,
        ax=ax,
    )
    ax.set_ylim(0, 1)
    ax.set_title("DINOv2 linear probe versus CNN baselines in cross-dataset transfer")
    ax.set_xlabel("")
    ax.set_ylabel("Cross-domain macro-F1")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="Model", ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    save_figure(
        "fig04_dinov2_comparison",
        fig,
        ["dinov2_crossdataset.csv", "crossdataset_matrix.csv"],
    )


def build_adabn(adabn: pd.DataFrame, shift: pd.DataFrame) -> None:
    keys = ["train_dataset", "test_dataset", "model", "seed"]
    assert_unique(adabn, keys, "adabn_results.csv")
    assert_unique(shift, keys, "adabn_labelshift.csv")
    checked = adabn[keys + ["delta_macro_f1"]].merge(
        shift[keys + ["delta_macro_f1"]],
        on=keys,
        validate="one_to_one",
        suffixes=("_results", "_shift"),
    )
    if not np.allclose(
        checked["delta_macro_f1_results"], checked["delta_macro_f1_shift"]
    ):
        raise ValueError("AdaBN deltas disagree between frozen inputs")
    by_model = (
        adabn.groupby("model", sort=False)
        .agg(
            n_cells=("delta_macro_f1", "size"),
            baseline_macro_f1_mean=("baseline_macro_f1", "mean"),
            adabn_macro_f1_mean=("adabn_macro_f1", "mean"),
            delta_macro_f1_mean=("delta_macro_f1", "mean"),
            delta_macro_f1_std=("delta_macro_f1", "std"),
            n_positive=("delta_macro_f1", lambda x: int((x > 0).sum())),
        )
        .reset_index()
    )
    write_table(
        "table_adabn_by_model",
        label_common(by_model),
        "AdaBN performance aggregated by CNN backbone.",
        ["adabn_results.csv"],
    )
    shift_table = label_common(
        shift[
            keys + ["delta_macro_f1", "tv_distance", "kl_sym", "chi2", "bn_layers"]
        ]
    ).sort_values(["train_dataset", "test_dataset", "model"])
    write_table(
        "table_adabn_labelshift",
        shift_table,
        "AdaBN change and source-target label-shift distances by transfer cell.",
        ["adabn_labelshift.csv"],
    )

    plot = shift.copy()
    plot["model"] = plot["model"].map(MODEL_LABELS)
    plot["pair"] = pair_label(plot)
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    sns.scatterplot(
        data=plot,
        x="tv_distance",
        y="delta_macro_f1",
        hue="model",
        style="model",
        s=70,
        ax=ax,
    )
    ax.axhline(0, color="0.2", linewidth=0.9)
    ax.set_title("AdaBN change versus source-target label shift")
    ax.set_xlabel("Label-shift total-variation distance")
    ax.set_ylabel(r"AdaBN $\Delta$ macro-F1")
    ax.legend(title="Model")
    save_figure(
        "fig05_adabn_labelshift",
        fig,
        ["adabn_labelshift.csv"],
    )


def build_gradcam(summary: pd.DataFrame, records: pd.DataFrame) -> None:
    assert_unique(summary, ["metric"], "gradcam_negative_summary.csv")
    summary_table = summary.copy()
    write_table(
        "table_gradcam_summary",
        summary_table,
        "Grad-CAM border-attention enrichment negative-result summary.",
        ["gradcam_negative_summary.csv"],
    )
    plot = records.copy()
    plot["prediction"] = np.where(plot["correct"], "Correct", "Incorrect")
    fig, ax = plt.subplots(figsize=(5.6, 4.5))
    sns.boxplot(
        data=plot,
        x="prediction",
        y="border_attention_enrichment",
        order=["Correct", "Incorrect"],
        width=0.5,
        color="0.85",
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=plot,
        x="prediction",
        y="border_attention_enrichment",
        order=["Correct", "Incorrect"],
        hue="true_label",
        jitter=0.12,
        size=6,
        ax=ax,
    )
    ax.axhline(1, color="0.2", linestyle="--", linewidth=1, label="Neutral enrichment")
    ax.set_title("Grad-CAM border enrichment by prediction correctness")
    ax.set_xlabel("")
    ax.set_ylabel("Border attention enrichment")
    ax.legend(title="True label", loc="best")
    save_figure(
        "fig06_gradcam_negative",
        fig,
        ["gradcam_records.csv", "gradcam_negative_summary.csv"],
    )


def build_indataset(indataset: pd.DataFrame) -> None:
    assert_unique(indataset, ["model", "dataset", "seed"], "indataset_results.csv")
    table = label_common(
        indataset[["dataset", "model", "seed", "accuracy", "macro_f1", "n_samples"]]
    ).sort_values(["dataset", "model"])
    write_table(
        "table_indataset",
        table,
        "In-dataset CNN test performance.",
        ["indataset_results.csv"],
    )


def build_lodo(lodo: pd.DataFrame) -> None:
    assert_unique(
        lodo, ["held_out_dataset", "model", "seed"], "lodo_all_seeds.csv"
    )
    table = (
        lodo.groupby(["held_out_dataset", "model"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            n_samples=("n_samples", "first"),
        )
    )
    if not table["n_seeds"].eq(3).all():
        raise ValueError("LODO table requires exactly three seeds per dataset/model cell")
    write_table(
        "table_lodo_multiseed",
        label_common(table).sort_values(["held_out_dataset", "model"]),
        "Leave-one-dataset-out macro-F1 across three seeds.",
        ["lodo_all_seeds.csv"],
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest() -> Path:
    manifest_path = FIGURES / "manifest_v2.json"
    manifest = {
        "generator": "scripts/make_manuscript_v2_artifacts.py",
        "seed": SEED,
        "quantitative_input_policy": "frozen_results_v2/*.csv only",
        "inputs": [
            {
                "source_path": path.relative_to(ROOT).as_posix(),
                "sha256": sha256(path),
            }
            for _, path in sorted(INPUTS.items())
        ],
        "outputs": [
            {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": sha256(path),
            }
            for path in sorted(OUTPUTS, key=lambda item: item.as_posix())
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest_path


def main() -> None:
    if not FROZEN.is_dir():
        raise FileNotFoundError(f"Missing frozen input directory: {FROZEN}")
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    configure_plotting()

    indataset = load("indataset_results.csv")
    cross = load("crossdataset_matrix.csv")
    gap = load("generalization_gap.csv")
    augmentation = load("mitigation_pairwise_aug.csv")
    sam42 = load("crossdataset_matrix_masked_sam_leaf.csv")
    sam2024 = load("crossdataset_matrix_masked_sam_leaf_seed2024.csv")
    hsv42 = load("crossdataset_matrix_masked_hsv_leaf.csv")
    masked_pooled = load("masked_summary_sam_leaf.csv")
    dino_in = load("dinov2_indataset.csv")
    dino_cross = load("dinov2_crossdataset.csv")
    adabn = load("adabn_results.csv")
    shift = load("adabn_labelshift.csv")
    gradcam_summary = load("gradcam_negative_summary.csv")
    gradcam_records = load("gradcam_records.csv")
    lodo = load("lodo_all_seeds.csv")

    build_indataset(indataset)
    build_baseline(cross, gap)
    build_augmentation(augmentation)
    build_masking(cross, sam42, sam2024, hsv42, masked_pooled)
    build_dinov2(dino_in, dino_cross, cross)
    build_adabn(adabn, shift)
    build_gradcam(gradcam_summary, gradcam_records)
    build_lodo(lodo)
    manifest_path = write_manifest()

    print(f"Validated {len(INPUTS)} frozen CSV inputs.")
    print(f"Wrote {len(OUTPUTS)} artifact files.")
    for path in sorted(OUTPUTS, key=lambda item: item.as_posix()):
        print(path.relative_to(ROOT).as_posix())
    print(manifest_path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
