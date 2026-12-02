# Frozen-weight BatchNorm pilot results

Both private Kaggle jobs completed on 30 November 2026. Fit took 85.4 s and Score took 117.8 s on a T4×2 allocation with one device used for inference. The experiment reused the Week 12 seed-42 BRRI ResNet50 checkpoint for healthy versus tungro. The jobs updated BatchNorm buffers during fitting and kept model weights fixed. [Fit v1 output](https://www.kaggle.com/code/happychamp/rice-bn-pilot-fit/output?scriptVersionId=376012755) · [Score v1 output](https://www.kaggle.com/code/happychamp/rice-bn-pilot-score/output?scriptVersionId=376013461).

## Held-out RiceLeafBD results

The score cohort contained 86 natural images in 86 screened groups, with 32 healthy and 54 tungro. Source-only macro-F1 was **0.5423** (95% CI 0.4525 to 0.6355), with healthy recall of 100% (32/32) and tungro recall of 29.6% (16/54). The rows below average macro-F1 across three fixed calibration draws. Each draw used 96 images per quota-sampled cell, with healthy/tungro counts of 69/27 for the source-matched prior and 37/59 for the shifted prior. A weighted control held the leaf support identical when varying prior weights.

| Adaptation | White, matched | White, shifted | Field, matched | Field, shifted | Interaction | Paired 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Pooled first BN, primary | 0.2712 | 0.2712 | 0.2917 | 0.2712 | −0.0205 | −0.0597 to 0.0000 |
| Oracle first BN | 0.2712 | 0.2712 | 0.2917 | 0.2827 | −0.0090 | −0.0248 to 0.0000 |
| EMA, first BN | 0.2712 | 0.2712 | 0.2712 | 0.2712 | 0.0000 | 0.0000 to 0.0000 |
| EMA, all BN layers | 0.3487 | 0.4708 | 0.2712 | 0.2712 | −0.1221 | −0.1798 to −0.0649 |
| Weighted first BN, same leaf support | 0.2712 | 0.2712 | 0.2895 | 0.2712 | −0.0183 | −0.0597 to 0.0063 |

The interaction is the shifted-minus-matched change under field backgrounds minus the corresponding change under white backgrounds. Intervals use 10,000 paired class-stratified group bootstrap resamples, conditional on this checkpoint and the three calibration draws. An interval can have zero width when the predictions coincide across conditions on every scored image. The full output includes the three draw-level estimates, all 67 confusion matrices and all 36 paired contrasts. [Score summary](kaggle_run_20261130/pilot_score/score_summary.json).

- **Primary contrast.** Pooled first-layer updates predicted every score image as healthy in nine of 12 cells. Each field-matched draw correctly identified one tungro image. The interval for the interaction reached zero. The same-support weighted interaction was similar and its interval crossed zero.
- **All-layer EMA.** The field arms predicted every image as healthy under both priors. The average improvement after shifting the prior in the white condition produced the negative interaction. The three interaction estimates were −0.2494, −0.1230 and +0.0061. EMA reset running buffers and used three batches of 32, so this comparison also reflects short-run EMA dynamics and layer depth. One of the 66 fitted states exceeded the source-only point estimate, the white-shifted all-layer EMA state in draw 101 (0.6522). That state remains part of the full grid.
- **Oracle check.** Matching the source prior with true adaptation labels improved the pooled interaction by +0.0115 macro-F1 (95% CI −0.0063 to +0.0398). The best oracle point estimate was 0.2917. Each raw prior-only draw scored lower under shifted weights than under source-matched weights, with differences of −0.0268, −0.0184 and −0.0097. All three paired intervals crossed zero.

## Paired development views

The source checkpoint scored the same 28 mask-approved development images in every view (20 healthy and eight tungro). The raw and sham logits matched exactly. These synthetic edits measure sensitivity on the selected images. [Development summary](kaggle_run_20261130/pilot_fit/development.json).

| View | Predictions changed versus raw | Macro-F1 |
|---|---:|---:|
| Raw | 0/28 | 0.6348 |
| Sham | 0/28 | 0.6348 |
| White | 7/28 | 0.9578 |
| Field | 3/28 | 0.6040 |
| Leaf only | 1/28 | 0.5366 |
| Background only | 8/28 | 0.4286 |

## Provenance and checks

- The curation pass scanned 5,419 legacy images and conservatively quarantined 828 rows in 268 candidate groups using content hashes, capture hints and perceptual similarity. A supplemental time and crop screen excluded 98 more IDs across the fit, development and score roles, including 17 score candidates. The final fit inputs used 165 unique adaptation leaves and 85 development leaves. Adaptation and development used separate banks of eight and ten reviewed background donors.  · [Release counts and digests](release_20261130/release_summary.json).
- The initial attempt to recover masks from the two local SAM-named image trees failed. Each tree matched all 5,419 original files byte for byte. Fresh MobileSAM masks supplied the pilot compositing inputs. The actual inputs to the historical Kaggle SAM runs require independent provenance checks. [Archived-image comparison](review_20261130/sam_asset_fingerprint_comparison.json) · [Fresh mask run](fresh_masks_20261130/mask_run.json).
- The GPU fit notebook mounted the fit bundle only. Score mounted the sealed cohort and the committed Fit output. Local verification matched the downloaded receipt, checkpoint and archive hashes to the locked inputs, checked that scoring groups were disjoint from all fit roles, and recomputed 67 score summaries and 36 paired contrasts from 5,762 predictions. All 66 fit attempts completed. All 43 files listed by the original v1 and v2 freeze manifests matched their archived hashes. [Fit receipt](kaggle_run_20261130/pilot_fit/receipt_public.json) · [Attempt log](kaggle_run_20261130/pilot_fit/fit_attempts.jsonl) · [Experiment tracker](../EXPERIMENT_TRACKER.csv).

## Next experiment

Run a development-only shrinkage comparison on raw adaptation images. Use the same adaptation support and first-BN scope for source-only, pooled target moments and oracle prior-matched target moments. Compare the registered blend weights of 0, 0.25, 0.5 and 1.0. Track tungro recall, paired macro-F1 and class margins. If blending restores recall, compare the oracle blend against the identically blended pooled baseline before testing pseudo-label agreement. Reserve a fresh group-disjoint cohort for confirmation.

This pilot covers one checkpoint and a curated subset of a historically evaluated target dataset. Synthetic donor and mask selection, limited capture metadata, and three calibration draws limit its generality. The alternate EMA batch orders, synthetic score-view sensitivity and independent external replication remain pending. The results support diagnosing normalization-induced class collapse under these conditions. Evidence for a practical BG-PMBN gain remains pending.
