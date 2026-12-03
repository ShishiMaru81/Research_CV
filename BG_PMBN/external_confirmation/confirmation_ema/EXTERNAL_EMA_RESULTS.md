# External confirmation of BatchNorm initialization

2 December 2026

Keeping the source BatchNorm statistics before three calibration batches improved held-out macro-F1 from **0.3045 to 0.7533** relative to resetting them. The paired gain was **+0.4488** (95% CI +0.4270 to +0.4701). Source-only scored **0.7075**, so the gain over the unadapted model was **+0.0459** (95% CI +0.0237 to +0.0686). All three reset runs at this budget predicted every score image as healthy.

## Locked design

The experiment reused the Week 12 seed-42 BRRI ResNet50 checkpoint for healthy versus tungro. All learned parameters were frozen. The two initializations used the same batches within each calibration draw and updated running statistics in all 53 BatchNorm layers with momentum 0.1. Reset started from zero mean and unit variance. Source-initialized EMA started from the saved source means and variances. Each of the three locked draws (101, 202, 303) used 96 images at three batches and continued the same sequence to 384 at 12 batches. Curation used calibration labels to hold class proportions fixed at 37 healthy and 59 tungro per 96 images. [Locked protocol](../locked_v3_20261130/protocol.json) · [External cohort audit](../EXTERNAL_COHORT.md) · [RiceLeafDiseaseBD v3 release](https://data.mendeley.com/datasets/86s4jzj2m4/3).

The private Fit job used a label-redacted input with 602 unique calibration images across the three draws. The separate Score job used the committed Fit output and 1,471 held-out image groups, with one photograph per screened group (644 healthy, 827 tungro). Its only checkpoint and fitted buffers came from the Fit output. The roles had zero overlaps in opaque IDs, screened groups, original image hashes and filename-derived dates. The protocol, checkpoint, manifests and fitted buffers matched their recorded hashes. Fit took 156.3 s and Score took 253.6 s on Kaggle, each using one Tesla T4. [Fit v1 output](https://www.kaggle.com/code/happychamp/rice-external-ema-fit/output?scriptVersionId=376983657) · [Score v1 output](https://www.kaggle.com/code/happychamp/rice-external-ema-score/output?scriptVersionId=376984616).

## Held-out performance

The adapted rows average the three fixed draws on the same 1,471 images. Scores are on the 0–1 scale.

| Condition | Macro-F1 | Healthy recall | Tungro recall |
|---|---:|---:|---:|
| Source-only | 0.7075 | 0.8727 | 0.5804 |
| Reset, 3 batches | 0.3045 | 1.0000 | 0.0000 |
| Source-initialized, 3 batches | 0.7533 | 0.7324 | 0.7755 |
| Reset, 12 batches | 0.4604 | 0.4860 | 0.4434 |
| Source-initialized, 12 batches | 0.6278 | 0.5963 | 0.6606 |

| Paired macro-F1 contrast | Estimate | 95% CI |
|---|---:|---:|
| Source-initialized minus reset, 3 batches (primary) | +0.4488 | +0.4270 to +0.4701 |
| Source-initialized minus reset, 12 batches | +0.1674 | +0.1354 to +0.1996 |
| Three-batch initialization effect minus 12-batch effect | +0.2814 | +0.2486 to +0.3142 |
| Reset, 3 batches minus source-only | −0.4030 | −0.4249 to −0.3802 |
| Source-initialized, 3 batches minus source-only | +0.0459 | +0.0237 to +0.0686 |
| Reset, 12 batches minus source-only | −0.2471 | −0.2786 to −0.2156 |
| Source-initialized, 12 batches minus source-only | −0.0796 | −0.1063 to −0.0524 |

Intervals use 10,000 paired class-stratified group bootstrap resamples (seed 8142) and condition on the checkpoint, score dates and three calibration draws. Every draw favored source initialization at both budgets. At three batches it recovered tungro recall relative to source-only while reducing healthy recall by 14.0 percentage points. At 12 batches, both initializations scored below source-only. [All arm-level scores and draw-level intervals](results_20261202/external_ema_score/summary.json) · Saved logits and predictions (local research archive).

## Capture date sensitivity

| Filename date | Healthy | Tungro | 3-batch initialization effect | 3-batch source-initialized minus source-only |
|---|---:|---:|---:|---:|
| 2025-04-29 | 361 | 180 | +0.3489 | +0.0453 |
| 2025-04-30 | 120 | 210 | +0.4678 | +0.1116 |
| 2025-05-02 | 3 | 123 | +0.3861 | +0.2057 |
| 2025-05-03 | 160 | 314 | +0.4743 | −0.0905 |

Each leave-one-date-out analysis favored source initialization at three batches versus reset (+0.4117 to +0.4684) and versus source-only (+0.0210 to +0.1107). The May 3 result shows that the pooled improvement over source-only varies by date. May 2 has only three healthy groups. Dates come from filenames, and plant and plot identities were unavailable. The bootstrap measures uncertainty under resampling of screened image groups within this cohort. One checkpoint, two labels and one external collection bound the scope.

## Interpretation and next experiment

After $k$ updates, the starting buffers contribute $0.9^k$ of their value to the EMA. The contribution is 72.9% at three batches and 28.2% at 12. The saved buffer differences matched the predicted recurrence across all layers and draws (largest scaled residual $3.46 \times 10^{-7}$). This confirms that initialization can materially change short-run AdaBN behavior on unseen data in this task. The three-batch initialization effect also had the same direction in the earlier domestic development experiment (+0.2791 macro-F1 versus reset). [Domestic development results](../../development_ema/EMA_RESULTS.md).

The external experiment used natural backgrounds and held the calibration class proportions fixed. The background-by-prior interaction and the effectiveness of BG-PMBN remain open research questions. The next experiment should cross background and calibration prior on development with both EMA initializations and an exact pooled, true-label prior-matched control. Keep the score cohort, batch size and foreground support matched within each appropriate contrast. Test whether the earlier interaction persists when initialization is controlled, and reserve a fresh evaluation cohort for any method chosen from that experiment. [Existing factorial pilot](../../pilot/PILOT_RESULTS.md) · [Experiment plan](../../EXPERIMENT_PLAN.md).

## Reproducibility

The local verifier checked 19,123 saved predictions, 13 arm intervals, 28 paired contrast intervals and eight date sensitivity panels. The separate CPU preflight and three tests checked preprocessing, nested EMA snapshots, fit/score role separation and contrast direction. Two committed Kaggle runs completed, with 17 recorded fit stages and 15 score stages. The original v1/v2 frozen result files passed all 43 recorded hash checks. [Verification receipt](results_20261202/verification.json) · [Output verifier](verify_external_outputs.py) · Fit receipt (local research archive) · [Fit attempt log](results_20261202/external_ema_fit/attempts.jsonl) · [Score attempt log](results_20261202/external_ema_score/attempts.jsonl) · [Experiment tracker](../../EXPERIMENT_TRACKER.csv).
