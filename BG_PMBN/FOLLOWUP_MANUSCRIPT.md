# When BatchNorm recalibration helps cross-dataset rice disease classification

## Abstract

Recomputing BatchNorm statistics on a target domain can improve or degrade classification, even when network weights are fixed. We tested how calibration backgrounds, class proportions, and BatchNorm initialization affected healthy-versus-tungro transfer from BRRI. In a paired RiceLeafBD development factorial, retaining source statistics changed the background-by-prior interaction from −0.0908 to +0.1191 macro-F1. On RiceLeafDiseaseBD v3, three source-initialized updates improved macro-F1 by +0.0459 over source-only, while both 12-batch variants scored below source-only. On Paddy Doctor, a 25% deeper-layer pooled blend improved macro-F1 by +0.1233 and +0.0995 across two matched raw-image training seeds. Its differences from all-layer source-initialized EMA were small and uncertain. True-label source-prior matching produced the same macro-F1 as pooled moments at the prespecified deeper-layer setting on two checkpoints. These findings identify normalization initialization and calibration budget as important controls and bound the observed benefit of prior matching.

## Methods

We used BRRI-trained ResNet50 checkpoints, a shared binary label map, and fixed calibration and evaluation assignments. In the development factorial, white and field backgrounds used the same ordered foregrounds within each class-mixture condition. We compared reset and source-initialized EMA with three 32-image batches and momentum 0.1. The primary interaction was the shifted-minus-matched difference under field backgrounds minus the same difference under white backgrounds. The matched and shifted panels overlapped in 64 foregrounds, and a same-support reweighting control examined sensitivity to foreground selection. [Factorial protocol and results](development_factorial/FACTORIAL_RESULTS.md)

The deeper-layer method replaced the running mean and variance at `layer3.0.bn1` using 25% target weight and a mixture of source and target second moments. The pooled estimator weighted images equally. The oracle used the true calibration labels and the source training class proportions. For the new seed-7 check we reused the 85 unedited RiceLeafBD development groups and three fixed 96-image shifted-prior calibration draws. The raw source model used a cleaned BRRI split with 415 healthy and 166 tungro training images. The oracle's reference proportion was 415/581 healthy. Evaluation compared source-only, pooled, oracle, and all-layer source-initialized EMA. We used 10,000 paired class-stratified group bootstrap resamples. The advancement rule required mean oracle improvement of at least +0.02 macro-F1 over pooled, improvement in every draw, mean performance above source-only, and nonzero recall for both classes in every oracle draw. [Original deeper-layer protocol](development_deep_bn/PROTOCOL.md) · [Seed-7 protocol](development_deep_bn/raw_seed7_oracle/protocol.json)

External calibration and scoring were separate. RiceLeafDiseaseBD v3 was screened against the previous collections and split using filename-derived dates. Paddy Doctor used cultivar-disjoint calibration and scoring after image-group screening. For the matched raw-image replication, seeds 7 and 42 used identical curated BRRI training and validation inputs, initialization, and training configuration. Target score images remained outside source training and calibration. [RiceLeafDiseaseBD v3 evaluation](external_confirmation/confirmation_ema/EXTERNAL_EMA_RESULTS.md) · [Paddy Doctor replication](paddy_doctor_confirmation/raw_seed7_20261203/KAGGLE_RUN.md)

## Results

| Comparison | Macro-F1 difference | Paired 95% CI |
|---|---:|---:|
| Change in development background-by-prior interaction with source initialization | +0.2099 | +0.1091 to +0.3127 |
| Three-batch source-initialized EMA versus source-only on RiceLeafDiseaseBD v3 | +0.0459 | +0.0237 to +0.0686 |
| 25% pooled blend versus source-only on Paddy Doctor, raw seed 7 | +0.1233 | +0.1030 to +0.1440 |
| 25% pooled blend versus source-only on Paddy Doctor, raw seed 42 | +0.0995 | +0.0797 to +0.1204 |
| 25% pooled blend versus EMA on Paddy Doctor, raw seed 7 | −0.0049 | −0.0298 to +0.0206 |
| 25% pooled blend versus EMA on Paddy Doctor, raw seed 42 | −0.0022 | −0.0267 to +0.0231 |
| 25% pooled blend versus source-only on Paddy Doctor, SAM-trained seed 1337 | +0.0010 | −0.0099 to +0.0117 |
| Deep oracle versus pooled on development, original raw seed 42 | 0.0000 | 0.0000 to 0.0000 |
| Deep oracle versus pooled on development, new raw seed 7 | 0.0000 | 0.0000 to 0.0000 |

The new oracle and pooled arms both reached 0.7167 macro-F1 in every draw, with 100% healthy recall and 53.8% tungro recall. Source-only scored 0.6540 macro-F1. The zero-width interval describes the observed paired resamples of this cohort. The oracle advancement criterion failed because the oracle gain was zero in all three draws. The first-layer and larger-blend findings remain in the earlier development report. [New oracle outputs](development_deep_bn/raw_seed7_oracle/summary_public.json) · [Earlier oracle grid](development_deep_bn/DEEP_BN_RESULTS.md) · [SAM-trained replication](paddy_doctor_confirmation/replication_20261203/REPLICATION_RESULTS.md)

## Interpretation and limitations

The paired interventions show that initialization and calibration budget can change the direction of the AdaBN effect. The pooled blend improved both raw-image models over source-only on Paddy Doctor. EMA achieved similar gains and both methods traded some healthy recall for better tungro recall. The near-zero improvement on the SAM-trained checkpoint shows a different outcome under a different source recipe and initialization. The raw-seed comparison holds source preprocessing fixed, while the SAM comparison changes training seed and preprocessing together.

The evaluation covers a binary ResNet50 task. ADT45 accounts for 98.5% of the Paddy Doctor score cohort. The image and cultivar controls reduce overlap risk without establishing plant or plot independence. The bootstrap intervals condition on the observed groups and calibration draws. The failed oracle screen in both checkpoints leaves benefits from label weighting and background-guided pseudo-labeling unestablished under the tested settings. The full method and its broader comparator grid remain conditional on evidence that motivates advancement.

## Reproducibility

The release ledger records hashes for analysis inputs, frozen scores, predictions, buffers, and experiment logs. The experiment tracker retains the attempted runs and the advancement decision. The historical archive audit documents the remaining missing outputs. [Freeze manifest](followup_freeze_manifest.json) · [Experiment tracker](EXPERIMENT_TRACKER.csv) · [Historical archive audit](HISTORICAL_ARCHIVE_RECOVERY.md)
