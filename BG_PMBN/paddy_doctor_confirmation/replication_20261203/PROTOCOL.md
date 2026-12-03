# Paddy Doctor checkpoint replication

3 December 2026

Test whether the registered 25% pooled blend improves a second BRRI ResNet50 checkpoint on the unchanged Paddy Doctor cohort. The first available checkpoint with an explicitly different training seed is the archived SAM-masked seed-1337 model. Its source training preprocessing differs from the raw Week 12 seed-42 run. Interpret the comparison as robustness across two distinct checkpoints and training protocols. A raw-image replication that isolates training seed requires a compatible checkpoint from the Week 11 archive or a separate Kaggle training run. The local Week 5 candidate also uses seed 42. [Original evaluation](../PADDY_DOCTOR_RESULTS.md) · [Historical notebook](https://www.kaggle.com/code/happychamp/notebookf7ceaa5cb0).

## Frozen design

- Reuse the original separate cultivar-disjoint archives, calibration manifests and three label-redacted draws of 96 images. Score exactly the same 2,077 groups. Continue scoring raw field images with the same orientation, resize and normalization.
- Register the seed-1337 checkpoint by archive and member digest. Verify its BRRI-only source, ordered healthy and tungro classes, training and split seeds, and SAM-masked run tag. No Paddy Doctor images enter source training. The prior curation screened this cohort against the original domestic photos.
- Compare frozen source-only, the 25% pooled moment blend in `layer3.0.bn1`, and all-layer source-initialized EMA with three batches and momentum 0.1. Keep all learned parameters fixed. Verify and freeze six calibrated states before decoding the score archive. The 25% blend, layers, batches, draws and endpoints are inherited from the earlier protocol.
- Primary endpoint is pooled minus source-only macro-F1. Secondary comparisons are pooled minus EMA and EMA minus source-only. Report both class recalls, all three draws, and within-cultivar estimates for cultivars with both classes. Use the same 10,000 class-stratified paired group bootstrap resamples as the previous run. Intervals condition on the selected cohort, calibration draws and checkpoint. A positive primary estimate with a lower interval bound above zero is evidence of a gain for this checkpoint. The same evaluation cohort is reused across checkpoints.

Use CPU for both forward-only Fit and Score and record the hardware difference from the original Kaggle Fit. The second checkpoint has its own adaptation buffers, release receipt and output directory. Do not change the original result files.
