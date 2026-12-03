# Paddy Doctor replication with the SAM-trained checkpoint

3 December 2026

The 25% deeper-layer pooled blend reached **0.6403 macro-F1** versus **0.6394** for source-only on the SAM-trained seed-1337 checkpoint. The primary gain was **+0.0010** (paired 95% CI **−0.0099 to +0.0117**), compared with **+0.1141** on the original raw-image seed-42 checkpoint. The blend exceeded all-layer EMA on both checkpoints.

## Held-out results

| Method | Macro-F1 | Healthy recall | Tungro recall |
|---|---:|---:|---:|
| Source-only | 0.6394 | 97.78% | 31.78% |
| 25% pooled blend | 0.6403 | 97.86% | 31.86% |
| All-layer source-initialized EMA | 0.5702 | 98.02% | 21.96% |

The adapted rows average draws 101, 202 and 303. The pooled blend changed 56, 56 and 57 predicted classes relative to source-only across those draws. Its macro-F1 effect was small in each draw. All-layer EMA reduced tungro recall by 9.82 percentage points compared with source-only.

| Paired contrast | Macro-F1 difference | 95% CI |
|---|---:|---:|
| Pooled minus source-only (primary) | +0.0010 | −0.0099 to +0.0117 |
| Pooled minus EMA | +0.0701 | +0.0524 to +0.0885 |
| EMA minus source-only | −0.0691 | −0.0879 to −0.0505 |

The source-only score was higher for the SAM-trained checkpoint than for the original raw-image model. On the same cohort, EMA changed from **+0.0798** over source-only with the raw-trained checkpoint to **−0.0691** with the SAM-trained checkpoint. The practical gain from adapting depends on the source checkpoint in this comparison. Both the training seed and training preprocessing differed, so their individual contributions remain unresolved. The ADT45-only pooled effect was +0.0010. The pooled effect was zero on the 11 Onthanel groups. RR and Surya each contained a single class. [Original metrics](../results_cpu_verified_20261202/paddy_score/summary.json) · [Replication metrics and draw-level intervals](results/paddy_score/summary.json).

## Checkpoint and cohort

The replication uses an archived ResNet50 trained on SAM-masked BRRI images with training seed 1337 and split seed 42. Its class order is healthy, then tungro. Strict loading verified the model architecture. Of 320 named tensors, every tensor except the 53 BatchNorm counters differed from the original raw-image Week 12 checkpoint. The local raw alternative from Week 5 also used seed 42. The retained outputs in the historical Kaggle notebook did not supply a raw seed-7 or seed-2024 checkpoint. These conditions motivated the use of the SAM-trained checkpoint before any replication scores were available. [Checkpoint provenance](checkpoint_provenance.json) · [Original evaluation](../PADDY_DOCTOR_RESULTS.md) · [Historical Kaggle notebook](https://www.kaggle.com/code/happychamp/notebookf7ceaa5cb0).

This test uses the same 2,077 score groups, of which 1,262 are healthy and 815 are tungro. ADT45 supplies 2,046 groups. The calibration and score cultivars remain disjoint. All three draws reuse the original ordered calibration images and contain 37 healthy and 59 tungro images each. Both models were evaluated on the same raw field photographs. The adaptation compares source-only, a 25% pooled blend at `layer3.0.bn1`, and all-layer source-initialized EMA using three updates at momentum 0.1. Both calibration and scoring ran on CPU with frozen learned parameters. [Frozen protocol](PROTOCOL.md) · [Locked configuration](locked/protocol.json).

This tests robustness to a change of source checkpoint and training preprocessing. The shared Paddy Doctor cohort does not provide an independent estimate across targets. A raw-image checkpoint trained with a different seed is needed to isolate seed sensitivity. The protocol does not test background-guided pseudo-labeling or whether class-prior matching improves the blend.

## Execution

The first preparation attempt stopped at a guard in the launcher that assembles the checkpoint loader. The corrected loader checks the seed-1337 checkpoint hash and training metadata. Fit ran in 28.0 s and verified six buffer states, nine completed stages, and disjoint calibration and score membership before Score decoded any score images. Scoring and analysis took 733.3 s. Independent readback verified **14,539 predictions**, **12 paired intervals** and all ten Score stages. All 43 historical frozen file digests and the original Paddy Doctor summary digest matched. [First preparation attempt](lock_attempt_1_failure.json) · [Fit verification](results/fit_verification.json) · Predictions (local research archive) · [Score verification](results/verification.json) · [Runner](run_replication.py) · [Experiment tracker](../../EXPERIMENT_TRACKER.csv).
