# Raw-image two-seed replication on Paddy Doctor

3 December 2026

The SAM-trained seed-1337 replication changed training seed and source preprocessing together. Fit fresh seed-7 and seed-42 BRRI ResNet50 checkpoints with the same raw-image training recipe and the same cleaned source split. Compare their fixed-parameter adaptation effects on the already locked Paddy Doctor cohort. Keep the original Week 12 checkpoint as a historical reference. [SAM replication](../replication_20261203/REPLICATION_RESULTS.md).

## Source training on Kaggle

- Use the archived BRRI training and validation assignments for healthy and tungro. Use the original image bytes. Group images by exact encoded bytes and exact EXIF-oriented decoded pixels. Quarantine groups with contradictory labels or any archived source-test member. Keep one representative per remaining group, preferring the original training member where a group crosses train and validation. Preserve the archived split of every retained row. These controls address exact image identity. Plant identity and non-exact overlaps remain uncertain.
- Give Kaggle only the curated BRRI training and validation images, training code and a local copy of the pinned ResNet50 A1 ImageNet weights. Whole-cohort source training and validation both use the same manifest across seeds. Paddy Doctor and the archived source test remain outside the Kaggle input.
- Keep the repository defaults for resize, horizontal flip, weighted cross-entropy, Adam, three head-only epochs, up to 30 epochs, early stopping and mixed precision. Set both the training and Albumentations seeds explicitly. Select the earliest checkpoint at the best archived-rule source validation macro-F1. Archive the exact inputs, hashes, package versions, epoch logs and resulting weights. [Pinned ImageNet weights](https://huggingface.co/timm/resnet50.a1_in1k/blob/93271f4677dbf7b4d7f7e7d9d7811bd66c327e56/model.safetensors).

## Frozen adaptation

- After both checkpoint identities are fixed, fit the exact earlier adaptation conditions on the same label-redacted Paddy Doctor calibration archive. Keep fitted states separate by seed. Use unchanged source-only, 25% pooled moments at `layer3.0.bn1`, and three-step all-layer source-initialized EMA with momentum 0.1. Keep all network parameters fixed during adaptation.
- Score each method on the same 2,077 previously locked score groups, with the three original calibration draws. Report seed-specific pooled-minus-source-only macro-F1 and paired 95% intervals, both secondary contrasts and both recalls. Use the original 10,000 class-stratified paired bootstrap resamples. Also report the difference between the two seed-specific primary effects using paired resamples of the same groups. This measures sensitivity between two seeds on one cohort. It does not estimate population variance over training seeds.
- Export all attempted seeds and outcomes. Report both effects even when one reverses direction. Keep the original benchmark files and prior Paddy Doctor runs intact.
