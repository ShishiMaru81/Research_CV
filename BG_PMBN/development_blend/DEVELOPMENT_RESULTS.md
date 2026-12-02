# Development-only BatchNorm blending

The committed Kaggle run completed in 127.2 seconds on 30 November 2026. It used one Tesla T4 from a T4×2 allocation and the pinned Week 12 seed-42 BRRI ResNet50 checkpoint. The notebook mounted the private Fit dataset. It evaluated 85 RiceLeafBD development groups, comprising 33 healthy and 52 tungro images. The 86-image historical Score bundle was absent from the run. [Kaggle version 1 output](https://www.kaggle.com/code/happychamp/rice-bn-development-blend/output?scriptVersionId=376020038).

## Matched comparisons

For each of the three existing shifted-prior draws, both estimators used the same 96 raw adaptation images with 37 healthy and 59 tungro leaves. Pooled moments used the empirical calibration mixture. Oracle moments used true adaptation labels and a source reference prior of 71.65% healthy. Both estimators blended the first BatchNorm layer's mean and variance with the source buffers using the variance of the mixture. The source checkpoint supplied the zero-blend reference. [Locked protocol](protocol.json).

| Target weight | Pooled macro-F1 | Oracle macro-F1 | Oracle gain and paired 95% interval | Pooled tungro recall | Oracle tungro recall |
|---:|---:|---:|---:|---:|---:|
| 0% (source only) | 0.6145 | 0.6145 | Shared reference | 38.5% | 38.5% |
| 25% | 0.4017 | 0.4303 | +0.0286 (0.0000 to 0.0688) | 12.8% | 16.0% |
| 50% | 0.3543 | 0.3958 | +0.0416 (−0.0115 to 0.1016) | 7.1% | 12.2% |
| 100% | 0.3324 | 0.4133 | +0.0809 (0.0228 to 0.1479) | 5.1% | 14.1% |

Adapted values are means across the three fixed calibration draws. The intervals use the same 10,000 class-stratified group bootstrap resamples for both methods and are conditional on the checkpoint, cohort and calibration draws. The full result includes per-draw confusion matrices, both class recalls and all paired comparisons against source-only. [Run summary](kaggle_run_20261130/development_blend/summary_public.json).

## Decision

The oracle improved macro-F1 relative to the identically blended pooled estimator at every weight in every draw. Full replacement produced the largest mean gain, +0.0809 macro-F1. The source-only model correctly identified 20 of 52 tungro images and all 33 healthy images. At the highest-scoring oracle weight of 25%, mean tungro recall was 16.0% and mean healthy recall was 97.0%. Its paired macro-F1 difference versus source-only was −0.1842 (95% interval −0.2997 to −0.0716).

Every adapted arm scored below source-only, and all three weights failed the locked screen for advancing to pseudo-labeling. The experiment supports a contribution from class mixture to the loss incurred by first-layer normalization on this development cohort. Restoration of source-only performance with this adaptation family remains unsupported. The comparison isolates class weighting under raw-image calibration on one checkpoint and one development cohort.

Keep source-only as the reference and prioritize a development-only diagnostic of the original EMA failure. Compare reset-to-default and source-initialized EMA under the same raw batches, first with a fixed layer scope and then with a first-layer versus all-layer comparison. If a conservative configuration recovers tungro recall and improves macro-F1, lock it for a fresh group-disjoint evaluation before trying pseudo-labels.

## Verification

All 19 states completed. I matched the downloaded protocol, runner, checkpoint and cohort hashes to the prepared inputs and verified that the frozen parameter digest matched the preceding pilot. I recomputed all 19 score summaries and nine paired contrasts from 1,615 saved logits and predictions. The attempt log covers checkpoint loading, all three calibration draws, development cohort preparation and every scored state. Seven blend-specific tests and the ten existing pilot tests passed. All 43 files listed in the original freeze manifests matched their recorded hashes. [Attempt log](kaggle_run_20261130/development_blend/attempts.jsonl) · [Notebook](Rice_BN_Development_Blend.ipynb) · [Experiment tracker](../EXPERIMENT_TRACKER.csv).
