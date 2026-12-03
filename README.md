# Research CV: Cross-Dataset Generalization of Bangladeshi Rice Leaf Disease Models

## Project Goal
This repository studies how well rice leaf disease classifiers trained on one Bangladeshi dataset generalize to other Bangladeshi datasets.

The original study is available as a [Zenodo preprint](https://doi.org/10.5281/zenodo.21787018).

## Follow-up study on BatchNorm adaptation

The follow-up investigates how image backgrounds, calibration class proportions, and BatchNorm initialization affect cross-dataset transfer. It reuses a frozen BRRI ResNet50 checkpoint for healthy versus tungro classification and separates calibration from evaluation. [Research extension](BG_PMBN/README.md)

| Experiment | Verified finding |
|---|---|
| [External RiceLeafDiseaseBD v3 evaluation](BG_PMBN/external_confirmation/confirmation_ema/EXTERNAL_EMA_RESULTS.md) | On 1,471 held-out groups, three source-initialized updates reached 0.7533 macro-F1, compared with 0.7075 for source-only and 0.3045 after reset. The paired gain over source-only was +0.0459 (95% CI +0.0237 to +0.0686). Both 12-batch conditions scored below source-only. |
| [Development background × prior factorial](BG_PMBN/development_factorial/FACTORIAL_RESULTS.md) | On 85 development groups, keeping source statistics changed the all-layer interaction from −0.0908 to +0.1191 macro-F1. The paired change was +0.2099 (95% CI +0.1091 to +0.3127). |
| [First-layer oracle and shrinkage](BG_PMBN/development_blend/DEVELOPMENT_RESULTS.md) | True-label prior matching outscored pooled moments at each of the three nonzero blend weights. All tested oracle blends scored below source-only on the development cohort. |
| [Deeper-layer oracle](BG_PMBN/FOLLOWUP_MANUSCRIPT.md#results) | At the prespecified 25% blend, oracle weighting and pooled moments made identical predictions across all draws for both tested checkpoints. |
| [Paddy Doctor replication](BG_PMBN/paddy_doctor_confirmation/raw_seed7_20261203/KAGGLE_RUN.md) | The 25% pooled blend improved macro-F1 over source-only by +0.1233 and +0.0995 across two matched raw-image training seeds. Both comparisons with all-layer EMA had paired intervals spanning zero. |

The follow-up concerns healthy-versus-tungro classification with ResNet50. The oracle comparison missed the predefined advancement threshold for the proposed BG-PMBN method. [Follow-up manuscript](BG_PMBN/FOLLOWUP_MANUSCRIPT.md) · [Amended benchmark manuscript](paper/manuscript_v2.md)

The extension includes the [research audit](BG_PMBN/RESEARCH_AUDIT.md), [roadmap](BG_PMBN/RESEARCH_ROADMAP.md), [experiment plan](BG_PMBN/EXPERIMENT_PLAN.md), [novelty analysis](BG_PMBN/NOVELTY_ANALYSIS.md), and [experiment tracker](BG_PMBN/EXPERIMENT_TRACKER.csv).

## Contribution Framing
This is an application-plus-insight contribution with three first-class layers:
1. Benchmark: cross-dataset transfer matrix and generalization gap.
2. Diagnosis: Grad-CAM attention and background-confound analysis.
3. Mitigation: strong augmentation and leave-one-dataset-out training.

## Workflow
- Week 1: Setup, framing, and data inventory.
- Week 2: Harmonization (manifest, deduplication, and data loader).
- Week 3: Training and evaluation pipeline.
- Week 4: In-dataset baselines.
- Week 5: Cross-dataset transfer matrix.
- Week 6: Diagnosis (Grad-CAM + background confound).
- Weeks 7-8: Mitigation and result freeze.
- Week 9: Paper writing and figure generation.
- Week 10: Preprint and submission.

## Running Steps (high level)
1. Build manifest: `python -m src.build_manifest`
2. Deduplicate: `python -m src.dedup`
3. Train (Kaggle GPU): `python -m src.train --model mobilenetv2_100 --train_datasets riceleafbd --seed 42`
4. Evaluate: `python -m src.eval --checkpoint <path.pth> --eval_dataset riceleafbd`
5. In-dataset baselines (Week 4): `python -m run_indataset`
6. Cross-dataset transfer (Week 5): `python -m run_crossdataset`
7. Diagnosis (Week 6): `python -m run_diagnosis`
8. Mitigation (Week 7): `python -m run_crossdataset --augmentation strong`, `python -m run_lodo`, then `python -m run_mitigation`
9. Freeze results (Week 8): `python -m freeze_results`
10. Generate paper artifacts: `python -m make_figures`
11. Paper draft (Week 9): `paper/manuscript.md`

## Week 8 result freeze

The tracked publication inputs live under `frozen_results/`; the gitignored
`results/` directory remains a runtime workspace.

```bash
python -m freeze_results
python -m make_figures
```

The freeze command validates experiment coverage, unique keys, sample counts,
gap arithmetic, archived manifests, metrics JSON files, and Week 7 derived
tables. It writes `frozen_results/freeze_manifest.json` and
`frozen_results/audit_report.md`.

The figure command reads only frozen inputs and writes deterministic figures to
`paper/figures/` and matching CSV/LaTeX tables to `paper/tables/`.

## Week 9 paper draft

Full manuscript: [`paper/manuscript.md`](paper/manuscript.md).  
**Claude / LLM writing brief (all facts in one file):** [`paper/claude_paper_brief.md`](paper/claude_paper_brief.md).  
Plan/retro: `notes/week9_plan.md`, `notes/week9_retro.md`.

Week 10 is venue formatting, citations, preprint, and submission.

## Kaggle
- Week 3: `notebooks/kaggle_week3.md`
- Week 4: `notebooks/kaggle_week4.md`
- Week 5: `notebooks/kaggle_week5.md`
- Week 6: `notebooks/kaggle_week6.md`
- Week 7: `notebooks/kaggle_week7.md`
Frozen manifest is tracked at `artifacts/manifest.csv` (prepare with `python -m src.prepare_kaggle_manifest` on Kaggle).

## Notes
- Keep only original images (exclude pre-augmented copies).
- De-duplicate across datasets before evaluation.
- Freeze test splits after harmonization.
