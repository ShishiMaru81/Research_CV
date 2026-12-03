# BatchNorm initialization changes the background-by-prior interaction

2 December 2026

Keeping the source BatchNorm buffers reversed the sign of the all-layer EMA background-by-prior interaction on the RiceLeafBD development cohort. The interaction was **−0.0908** macro-F1 with reset buffers and **+0.1191** with source initialization. The primary paired difference was **+0.2099** (95% CI +0.1091 to +0.3127). The difference was positive in all three calibration draws (+0.3689, +0.2143 and +0.0464). [Locked protocol](PROTOCOL.md) · [Kaggle v1 output](https://www.kaggle.com/code/happychamp/rice-bn-development-initialization-factorial/output?scriptVersionId=376992881).

## Design and data access

The experiment used the frozen Week 12 seed-42 BRRI ResNet50 checkpoint for healthy versus tungro. All 85 scored images were unedited RiceLeafBD development images from distinct screened groups (33 healthy, 52 tungro). The private Kaggle notebook mounted only the pilot Fit dataset, which contains the adaptation and development roles. The earlier 86-image pilot test and the RiceLeafDiseaseBD v3 external score cohort were absent. The batch panels, donors, masks and adaptation weights came from the frozen pilot. [Earlier pilot](../pilot/PILOT_RESULTS.md) · [Fit input on Kaggle](https://www.kaggle.com/datasets/happychamp/rice-bn-pilot-fit-inputs).

Within each draw and prior, the white and field views used the same ordered 96 foregrounds. The matched panels used 69 healthy and 27 tungro leaves. The shifted panels used 37 healthy and 59 tungro. The priors shared 64 leaves within a draw. Both EMA initializations used the same three batches of 32 at momentum 0.1. The first-layer pooled and oracle estimates used identical images within each cell. The oracle used true adaptation labels to weight class-conditional moments by the source reference prior. The same-support sensitivity reweighted the same union of 128 foregrounds at both priors within each background.

## Factorial scores

The source-only macro-F1 was **0.6145** (95% CI 0.5143 to 0.7044), with healthy recall of 100% and tungro recall of 38.5%. Each adapted cell below averages the three fixed calibration draws. The interaction is the shifted-minus-matched change under field backgrounds minus that change under white backgrounds.

| Normalization | White matched | White shifted | Field matched | Field shifted | Interaction | Paired 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| All-layer EMA, reset | 0.3634 | 0.4542 | 0.2797 | 0.2797 | −0.0908 | −0.1549 to −0.0250 |
| All-layer EMA, source-initialized | 0.6088 | 0.4722 | 0.6453 | 0.6278 | +0.1191 | +0.0384 to +0.2029 |
| First-layer EMA, reset | 0.2797 | 0.2938 | 0.2797 | 0.2797 | −0.0142 | −0.0412 to 0.0000 |
| First-layer EMA, source-initialized | 0.4390 | 0.4216 | 0.4158 | 0.4159 | +0.0176 | −0.0356 to +0.0761 |
| First-layer pooled | 0.3147 | 0.2797 | 0.3146 | 0.3009 | +0.0213 | −0.0447 to +0.0876 |
| First-layer source-prior oracle | 0.3078 | 0.3009 | 0.3146 | 0.2987 | −0.0090 | −0.0567 to +0.0240 |
| First-layer weighted, same support | 0.3078 | 0.2797 | 0.2989 | 0.3009 | +0.0301 | −0.0071 to +0.0815 |

| Interaction contrast | Macro-F1 | Paired 95% CI |
|---|---:|---:|
| Source initialization minus reset, all layers (primary) | +0.2099 | +0.1091 to +0.3127 |
| Source initialization minus reset, first layer | +0.0317 | −0.0260 to +0.0969 |
| Oracle minus pooled, first layer | −0.0303 | −0.0823 to +0.0071 |

Intervals use 10,000 paired class-stratified group bootstrap resamples with seed 8142, conditional on this checkpoint, development cohort and three calibration draws. Secondary intervals are descriptive and unadjusted. The saved summary includes every cell's class recalls, every draw, all 85 confusion matrices and all 50 paired comparisons. [Full results](kaggle_run_20261202/development_factorial/summary_public.json) · Predictions (local research archive).

## Interpretation

Both field-calibrated all-layer reset conditions predicted every development image as healthy. Shifting the prior increased the white-calibrated reset score by 0.0908 and left those collapsed field predictions identical. With source initialization, field-calibrated runs recovered 42.9% and 40.4% mean tungro recall under the matched and shifted priors. The shifted prior reduced score by 0.0174 in field cells and 0.1366 in white cells. The stronger drop under white produced the positive interaction.

| All-layer source-initialized EMA versus source-only | Macro-F1 change | Paired 95% CI |
|---|---:|---:|
| White matched | −0.0057 | −0.1021 to +0.0893 |
| White shifted | −0.1423 | −0.2392 to −0.0497 |
| Field matched | +0.0307 | −0.0633 to +0.1276 |
| Field shifted | +0.0133 | −0.0905 to +0.1172 |

Oracle gains over pooled moments were −0.0069 for white matched, +0.0213 for white shifted, 0.0000 for field matched and −0.0022 for field shifted. All four oracle cells remained below the source-only macro-F1. The same-support first-layer interval included zero. These estimates leave the effect of class weighting with fixed foreground support uncertain under this first-layer protocol.

The finding supports EMA initialization as a material factor in the measured interaction. It is bounded to this checkpoint, the locked batch order, three updates, reviewed synthetic backgrounds and 85 development groups. The background × prior interaction has yet to be evaluated with this crossed initialization design on a fresh cohort. A useful next diagnostic is to compare matched pooled and oracle class weighting on identical foregrounds at a prespecified deeper layer scope with the same source shrinkage. Keep source-only and source-initialized EMA as reference conditions.

## Reproducibility

Kaggle version 1 completed in 157.2 s using one Tesla T4. Local checks reconstructed 7,225 predictions, 85 arm intervals and 200 aggregate and draw-level contrast intervals. All 60 shared legacy buffer states matched the earlier pilot exactly. The source-only logits matched the preceding development run exactly. The paired mean and variance differences followed the expected three-batch EMA recurrence in all 24 pairs (largest scaled residual 2.18 × 10⁻⁷). All 219 stage records completed, and all 43 archived v1/v2 frozen-file hashes matched. [Notebook](Rice_BN_Development_Factorial.ipynb) · [Verification](kaggle_run_20261202/verification.json) · [Attempts](kaggle_run_20261202/development_factorial/attempts.jsonl) · [Experiment tracker](../EXPERIMENT_TRACKER.csv).
