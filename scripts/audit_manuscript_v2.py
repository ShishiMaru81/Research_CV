"""Audit manuscript_v2 structure, v2-only sourcing, and generated artifacts.

The audit recomputes headline values from frozen_results_v2 CSVs. It never
reads frozen_results/ and fails loudly when a required source or artifact is
missing.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
V2 = (ROOT / "frozen_results_v2").resolve()
MANUSCRIPT = ROOT / "paper" / "manuscript_v2.md"
FIGURES = ROOT / "paper" / "figures_v2"
TABLES = ROOT / "paper" / "tables_v2"
LEDGER = ROOT / "paper" / "manuscript_v2_source_ledger.csv"

REQUIRED_SECTIONS = [
    "Abstract",
    "Introduction",
    "Related Work",
    "Data & Methods",
    "Results",
    "Discussion",
    "Limitations",
    "Conclusion",
    "References",
    "Appendices",
]
REQUIRED_FIGURES = [
    "fig01_cross_transfer_heatmap.png",
    "fig02_augmentation_delta.png",
    "fig03_masking_comparison.png",
    "fig04_dinov2_comparison.png",
    "fig05_adabn_labelshift.png",
    "fig06_gradcam_negative.png",
]


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")


def load_v2(name: str) -> pd.DataFrame:
    path = (V2 / name).resolve()
    if V2 not in path.parents:
        raise ValueError(f"Source escapes frozen_results_v2: {path}")
    require_file(path)
    return pd.read_csv(path)


def words(text: str) -> int:
    visible = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    visible = re.sub(r"https?://\S+", "", visible)
    return len(re.findall(r"\b[\w][\w'’-]*\b", visible))


def major_sections(text: str) -> list[tuple[str, str]]:
    matches = list(
        re.finditer(
            r"(?m)^##\s+(?:(?:\d+)\.\s+)?"
            r"(Abstract|Introduction|Related Work|Data\s*(?:&|and)\s*Methods|"
            r"Results|Discussion|Limitations|Conclusion|References|Appendices)"
            r"\s*$",
            text,
            flags=re.IGNORECASE,
        )
    )
    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections.append((match.group(1), text[start:stop]))
    return sections


def check_section_audits(text: str) -> list[str]:
    checks: list[str] = []
    mismatches: list[str] = []
    sections = major_sections(text)
    if len(sections) < len(REQUIRED_SECTIONS):
        raise AssertionError(
            f"Expected {len(REQUIRED_SECTIONS)} major sections, found {len(sections)}"
        )
    for title, body in sections:
        audit = re.search(
            r"<!--\s*SECTION AUDIT:\s*words=(\d+);\s*"
            r"unsourced quantitative claims=([^>]+?)\s*-->",
            body,
            flags=re.IGNORECASE,
        )
        if audit is None:
            raise AssertionError(f"Missing SECTION AUDIT comment for {title}")
        recorded = int(audit.group(1))
        body_without_audit = body[: audit.start()] + body[audit.end() :]
        if title.lower() == "abstract":
            body_without_audit = re.sub(
                r"(?mi)^\*Keywords:\*.*$", "", body_without_audit
            )
        actual = words(body_without_audit)
        if recorded != actual:
            mismatches.append(
                f"{title}: recorded={recorded}, actual={actual}"
            )
        if audit.group(2).strip().lower() != "none":
            raise AssertionError(
                f"{title} reports unsourced quantitative claims: {audit.group(2)}"
            )
        checks.append(f"{title}: {actual} words, no unsourced quantitative claims")
    if mismatches:
        raise AssertionError(
            "Section word count mismatches: " + "; ".join(mismatches)
        )
    return checks


def check_headline_values(text: str) -> list[str]:
    """Require key claims to equal runtime values at manuscript precision."""

    transfer = load_v2("transfer_cell_mean_std.csv")
    stats = load_v2("stats_tests.csv")
    masked = load_v2("masked_summary_sam_leaf.csv")
    adabn = load_v2("adabn_results.csv")
    gradcam = load_v2("gradcam_negative_summary.csv")

    default_mean = transfer.loc[
        transfer["augmentation"] == "default", "cross_mean"
    ].mean()
    strong_mean = transfer.loc[
        transfer["augmentation"] == "strong", "cross_mean"
    ].mean()
    aug = stats[
        stats["claim"] == "augmentation_gt_baseline_mean_over_seeds_18_cells"
    ]
    if len(aug) != 1:
        raise AssertionError("Missing unique augmentation cell-mean test")
    aug_p = float(aug.iloc[0]["pvalue"])
    masked_p = float(masked.iloc[0]["wilcoxon_p"])
    adabn_delta = adabn["delta_macro_f1"].mean()
    gradcam_p_row = gradcam[gradcam["metric"] == "mannwhitney_p_value"]
    if len(gradcam_p_row) != 1:
        raise AssertionError("Missing unique Grad-CAM p-value")
    gradcam_p = float(gradcam_p_row.iloc[0]["value"])

    expected_tokens = {
        "default multi-seed mean": f"{default_mean:.3f}",
        "strong multi-seed mean": f"{strong_mean:.3f}",
        "augmentation p-value": f"{aug_p:.4f}",
        "SAM pooled p-value": f"{masked_p:.4f}",
        "AdaBN mean delta": f"{adabn_delta:+.3f}",
        "Grad-CAM p-value": f"{gradcam_p:.3f}",
    }
    missing = {
        label: token for label, token in expected_tokens.items() if token not in text
    }
    if missing:
        raise AssertionError(f"Runtime headline values absent from manuscript: {missing}")
    return [f"{label}: {token}" for label, token in expected_tokens.items()]


def check_results_source_blocks(text: str) -> list[str]:
    match = re.search(
        r"(?ms)^##\s+5\.\s+Results\s*$(.*?)(?=^##\s+6\.\s+Discussion\s*$)",
        text,
    )
    if match is None:
        raise AssertionError("Could not isolate Results section")
    blocks = list(
        re.finditer(
            r"(?ms)^###\s+(5\.\d+)\s+(.+?)\s*$(.*?)(?=^###\s+5\.\d+|\Z)",
            match.group(1),
        )
    )
    if not blocks:
        raise AssertionError("No Results subsections found")
    checks: list[str] = []
    for block in blocks:
        number, title, body = block.groups()
        if re.search(r"\d", body) and "Quantitative source" not in body:
            raise AssertionError(
                f"Results subsection {number} {title} has numbers but no source block"
            )
        cited = re.findall(r"frozen_results_v2/([A-Za-z0-9_.-]+\.csv)", body)
        if not cited:
            raise AssertionError(
                f"Results subsection {number} {title} cites no frozen v2 CSV"
            )
        for name in cited:
            require_file(V2 / name)
        checks.append(f"{number} {title}: {len(set(cited))} frozen CSV source(s)")
    return checks


def check_artifact_manifest() -> int:
    path = FIGURES / "manifest_v2.json"
    require_file(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("quantitative_input_policy") != "frozen_results_v2/*.csv only":
        raise AssertionError("Artifact manifest does not enforce the v2-only policy")
    entries = [*manifest.get("inputs", []), *manifest.get("outputs", [])]
    if not entries:
        raise AssertionError("Artifact manifest contains no hashed files")
    for entry in entries:
        relative = entry.get("source_path", entry.get("path"))
        expected = entry.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise AssertionError(f"Malformed artifact manifest entry: {entry}")
        file_path = (ROOT / relative).resolve()
        require_file(file_path)
        observed = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if observed != expected:
            raise AssertionError(
                f"Artifact manifest hash mismatch: {relative}: "
                f"expected={expected}, observed={observed}"
            )
        if "source_path" in entry and V2 not in file_path.parents:
            raise AssertionError(f"Quantitative input is outside v2 freeze: {relative}")
    return len(entries)


def main() -> None:
    for path in (MANUSCRIPT, LEDGER):
        require_file(path)
    text = MANUSCRIPT.read_text(encoding="utf-8")

    if re.search(r"frozen_results/(?!v2/)", text):
        raise AssertionError("manuscript_v2 references forbidden frozen_results/ v1")

    for section in REQUIRED_SECTIONS:
        if not re.search(re.escape(section), text, flags=re.IGNORECASE):
            raise AssertionError(f"Required section missing: {section}")

    total_words = words(text)
    if not 8000 <= total_words <= 10000:
        raise AssertionError(
            f"Manuscript word count must be 8000–10000; got {total_words}"
        )

    abstract_match = re.search(
        r"(?ms)^##\s+(?:(?:1)\.\s+)?Abstract\s*$"
        r"(.*?)(?=^##\s+(?:(?:2)\.\s+)?Introduction\s*$)",
        text,
        flags=re.IGNORECASE,
    )
    if abstract_match is None:
        raise AssertionError("Could not isolate Abstract section")
    abstract_body = re.sub(
        r"(?mi)^\*Keywords:\*.*$", "", abstract_match.group(1)
    )
    abstract_words = words(abstract_body)
    if not 150 <= abstract_words <= 200:
        raise AssertionError(
            f"Abstract word count must be 150–200; got {abstract_words}"
        )

    figure_checks: list[str] = []
    for name in REQUIRED_FIGURES:
        path = FIGURES / name
        require_file(path)
        if f"figures_v2/{name}" not in text:
            raise AssertionError(f"Generated figure not cited in manuscript: {name}")
        figure_checks.append(name)

    if not TABLES.is_dir():
        raise FileNotFoundError(f"Required tables directory missing: {TABLES}")
    table_files = sorted(TABLES.glob("*.csv"))
    if not table_files:
        raise FileNotFoundError(f"No generated v2 CSV tables under: {TABLES}")

    v2_citations = set(
        re.findall(r"frozen_results_v2/([A-Za-z0-9_.-]+\.csv)", text)
    )
    missing_citations = [name for name in v2_citations if not (V2 / name).is_file()]
    if missing_citations:
        raise FileNotFoundError(
            f"Manuscript cites missing v2 CSVs: {sorted(missing_citations)}"
        )

    section_checks = check_section_audits(text)
    headline_checks = check_headline_values(text)
    results_source_checks = check_results_source_blocks(text)
    manifest_hashes = check_artifact_manifest()

    print(f"Manuscript: {MANUSCRIPT}")
    print(f"Total words: {total_words}")
    print(f"Abstract words: {abstract_words}")
    print(f"Major section audits: {len(section_checks)}")
    for check in section_checks:
        print(f"  PASS {check}")
    print(f"Figures cited and present: {len(figure_checks)}")
    print(f"Generated CSV tables: {len(table_files)}")
    print(f"Unique frozen v2 CSV citations: {len(v2_citations)}")
    for check in results_source_checks:
        print(f"  PASS {check}")
    print(f"Artifact manifest hashes verified: {manifest_hashes}")
    for check in headline_checks:
        print(f"  PASS {check}")
    print("FINAL: manuscript_v2 audit PASS")


if __name__ == "__main__":
    main()
