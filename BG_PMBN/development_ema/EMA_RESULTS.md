# Development diagnostic of AdaBN initialization

Kaggle completed the committed run in 88.4 seconds on 30 November 2026. The frozen Week 12 BRRI ResNet50 scored 85 RiceLeafBD development images in 85 screened groups. The notebook mounted the private fit dataset, and the 86-image Score bundle stayed separate. The source-only predictions matched the preceding development run on every image. [Kaggle version 1](https://www.kaggle.com/code/happychamp/rice-bn-ema-initialization/output?scriptVersionId=376028709).

## Matched comparison

Each condition used the same three locked adaptation draws and identical order within each draw. A draw contained 96 raw images, with 37 healthy and 59 tungro leaves, in three batches of 32. The two initializations were PyTorch's reset defaults of mean zero and variance one, and the checkpoint's stored source buffers. Momentum was 0.1 for each of the 53 BatchNorm layers. The first-layer and all-layer conditions changed only the selected running buffers. [Locked protocol](protocol.json).

Source-only macro-F1 was **0.6145** (95% CI 0.5143 to 0.7044), with 38.5% tungro recall (20/52). The following results are averages over the three calibration draws. All four adapted conditions had 100% healthy recall on these development images.

| BatchNorm scope | Reset macro-F1 | Source-initialized macro-F1 | Initialization gain and paired 95% CI | Reset tungro recall | Source-initialized tungro recall |
|---|---:|---:|---:|---:|---:|
| First layer | 0.3009 | 0.4333 | +0.1324 (0.0566 to 0.2192) | 1.9% | 15.4% |
| All 53 layers | 0.2797 | 0.5587 | +0.2791 (0.1817 to 0.3698) | 0.0% | 30.8% |

Retaining the source buffers improved the all-layer score in each draw, with gains of +0.2792, +0.2646 and +0.2934. The gain exceeded the first-layer gain by +0.1467 macro-F1 (95% CI 0.0261 to 0.2635). The all-layer source-initialized condition averaged −0.0558 macro-F1 versus source-only (95% CI −0.1700 to +0.0566). The intervals use 10,000 paired class-stratified group resamples and are conditional on the checkpoint and the three locked calibration draws. [All scores and contrasts](kaggle_run_20261130/development_ema/summary_public.json).

## Mechanism

At momentum 0.1, three EMA updates leave $0.9^3=0.729$ of the starting mean and variance and assign the remaining 27.1% to the observed target batches. The saved buffer differences between the two initializations agreed with this recurrence at every selected layer and across all six scope-by-draw pairs. The largest scaled residual was $2.11\times10^{-7}$. In the reset condition, the start of the EMA is the default zero mean and unit variance. All 52 tungro leaves were predicted healthy after resetting all layers, across every calibration draw. Keeping the source buffers recovered an average of 16 of those 52 tungro leaves.

This establishes a short-calibration initialization effect under the fixed raw-image comparison. The effects of larger adaptation budgets and other target collections remain to be measured. Source-only had the highest point estimate in all three draws. For confirmation, preregister the all-layer reset and source-initialized conditions alongside source-only on a fresh group-disjoint target collection, with matched calibration budgets in both arms.

## Verification

The CPU preflight reproduced the previous all-layer reset exactly on a four-image sample. The GPU archive preserved 36 completed stage records, 13 score states, 1,105 predictions and the fitted buffers. Local checks recomputed all score summaries and 28 paired contrast estimates and intervals. They also verified the baseline predictions, matched input groups, frozen parameter digest and buffer recurrence. All 43 files listed by the original freeze manifests matched their recorded hashes. [Fit and score attempt log](kaggle_run_20261130/development_ema/attempts.jsonl) · [Notebook](Rice_BN_EMA_Initialization.ipynb) · [Experiment tracker](../EXPERIMENT_TRACKER.csv).
