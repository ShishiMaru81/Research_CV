# Deeper BatchNorm prior-matching results

2 December 2026

At the prespecified 25% target blend in `layer3.0.bn1`, pooled and oracle-weighted moments both scored **0.6540 macro-F1**. Their predicted classes matched on all 85 development groups in each of the three draws. The oracle changed the logits, and the paired macro-F1 effect was **0.0000** on every resample. The primary arm fell short of the prespecified oracle advancement screen. [Locked protocol](PROTOCOL.md) · [Kaggle v1 output](https://www.kaggle.com/code/happychamp/rice-bn-development-deep-oracle/output?scriptVersionId=377245078).

## Study design

Each draw used the same 96 raw calibration images from the locked shifted-prior panel (37 healthy, 59 tungro). The oracle weighted class moments to the source reference prior of 71.6469% healthy. Pooled and oracle arms used identical foregrounds, pre-BN activations from the frozen source checkpoint and the same blend formula. Each arm replaced the mean and variance in one layer. The checkpoint was the Week 12 seed-42 BRRI ResNet50.

The Kaggle job mounted only the pilot Fit input. All arms scored the same 85 natural RiceLeafBD development groups (33 healthy, 52 tungro). The historical pilot test and the external evaluation cohort stayed separate. Source-only macro-F1 was **0.6145** (95% CI 0.5143 to 0.7044). The three-batch, all-layer source-initialized EMA reference averaged **0.5587**.

## Pooled and oracle comparisons

Adapted scores and recalls are means over draws 101, 202 and 303. The paired percentile intervals use 10,000 class-stratified group resamples. They condition on the checkpoint, the development cohort and the fixed calibration draws. Secondary intervals are descriptive.

| Layer | Target weight | Pooled F1 | Oracle F1 | Paired oracle gain (95% CI) | Pooled recall H/T | Oracle recall H/T |
|---|---:|---:|---:|---:|---:|---:|
| First | 25% | 0.4017 | 0.4303 | +0.0286 (0.0000 to +0.0688) | 97.0% / 12.8% | 97.0% / 16.0% |
| First | 50% | 0.3543 | 0.3958 | +0.0416 (−0.0115 to +0.1016) | 100% / 7.1% | 97.0% / 12.2% |
| First | 100% | 0.3324 | 0.4133 | +0.0809 (+0.0228 to +0.1479) | 99.0% / 5.1% | 97.0% / 14.1% |
| Deeper | 25% | 0.6540 | 0.6540 | 0.0000 (0.0000 to 0.0000) | 100% / 44.2% | 100% / 44.2% |
| Deeper | 50% | 0.6669 | 0.6795 | +0.0127 (0.0000 to +0.0407) | 100% / 46.2% | 100% / 48.1% |
| Deeper | 100% | 0.5778 | 0.6145 | +0.0367 (−0.0001 to +0.0832) | 100% / 33.3% | 100% / 38.5% |

The source-only healthy and tungro recalls were 100% and 38.5%. The EMA reference recalls were 100% and 30.8%. At the primary 25% setting, the deeper-layer result was +0.0395 over source-only (95% CI −0.0269 to +0.1064). The deeper-minus-first difference in oracle gain at this weight was −0.0286 (95% CI −0.0688 to 0.0000). [All per-arm scores and contrasts](kaggle_run_20261202/development_deep_bn/summary_public.json) · Saved prediction rows (local research archive).

The 50% deeper-layer oracle had the highest development point estimate. Its gain over pooled was below the +0.02 advancement threshold, and its gain over source-only was +0.0650 with a paired interval of −0.0258 to +0.1578. Full replacement at the deeper layer tied the source-only point estimate in the oracle arm. All six cells failed the recorded advancement screen.

## Interpretation and follow-up

The selected deeper layer tolerated target-statistic blending better than the first layer on this development cohort. The primary result shows that the improved point estimate is attainable with pooled moments alone. The evidence is limited to two individual layers, one frozen checkpoint, one development cohort and natural calibration images. A fresh-cohort comparison of the prespecified 25% pooled deeper-layer condition, source-only and source-initialized EMA would test whether the pooled gain transfers.

## Verification

Kaggle version 1 completed in 137.1 s using one Tesla T4. Local checks reproduced all 3,400 predictions, all 40 arm intervals and all 136 aggregate and per-draw contrast intervals. The first-layer grid, source-only and EMA references matched all 22 archived states' logits exactly. Independently recomputed mixture buffers matched the saved states exactly. All 93 attempt stages completed, and the original 43 v1/v2 frozen-file hashes matched. [Notebook](Rice_BN_Development_Deep_Oracle.ipynb) · [Verification](kaggle_run_20261202/verification.json) · [Attempt log](kaggle_run_20261202/development_deep_bn/attempts.jsonl) · [Tracker](../EXPERIMENT_TRACKER.csv).
