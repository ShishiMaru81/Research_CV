# Raw-image BRRI training and replication

3 December 2026

## Held-out results

The 25% deeper-layer pooled blend improved macro-F1 by **+0.1233** for seed 7 and **+0.0995** for seed 42 on the same 2,077 Paddy Doctor score groups. All-layer source-initialized EMA also improved both checkpoints. The paired pooled-versus-EMA intervals span zero for each seed.

| Training seed | Method | Macro-F1 | Healthy recall | Tungro recall |
|---:|---|---:|---:|---:|
| 7 | Source-only | 0.4240 | 99.45% | 4.54% |
| 7 | 25% pooled blend | 0.5473 | 96.62% | 19.80% |
| 7 | All-layer EMA | 0.5521 | 95.75% | 20.94% |
| 42 | Source-only | 0.4718 | 97.15% | 10.43% |
| 42 | 25% pooled blend | 0.5713 | 88.99% | 28.06% |
| 42 | All-layer EMA | 0.5735 | 88.48% | 28.75% |

| Paired contrast | Seed 7 difference (95% CI) | Seed 42 difference (95% CI) |
|---|---:|---:|
| Pooled minus source-only | +0.1233 (+0.1030 to +0.1440) | +0.0995 (+0.0797 to +0.1204) |
| Pooled minus EMA | −0.0049 (−0.0298 to +0.0206) | −0.0022 (−0.0267 to +0.0231) |
| EMA minus source-only | +0.1282 (+0.1055 to +0.1502) | +0.1017 (+0.0769 to +0.1266) |

The difference in pooled gains between seeds 7 and 42 was **+0.0238** (paired 95% CI **−0.0026 to +0.0494**). The comparison uses the same 10,000 class-stratified group resamples for both seeds. Adapted estimates are averages over three fixed calibration draws. The intervals condition on those draws, the two trained checkpoints and the shared score cohort. [Paired comparison](adaptation/comparison.json) · [Seed 7 full results](adaptation/seed7/results/paddy_score/summary.json) · [Seed 42 full results](adaptation/seed42/results/paddy_score/summary.json).

Both methods recovered more tungro cases while reducing healthy recall on both raw-trained models. ADT45 accounts for 98.5% of score groups. On ADT45 alone, the pooled gain over source-only was +0.1226 for seed 7 and +0.1005 for seed 42. The other cultivar with both classes contributed only 11 groups. The result replicates the gain over source-only on the two newly trained raw-image checkpoints and leaves a benefit over all-layer EMA unresolved. The earlier SAM-trained checkpoint still supplies a contrasting near-zero pooled gain over its own source model. Background guidance and class-prior matching remain separate hypotheses. [Earlier SAM-trained replication](../replication_20261203/REPLICATION_RESULTS.md).

## Source data and Kaggle training

The fixed source bundle contains **581 BRRI training images** and **124 validation images** from the archived split. Exact byte and oriented-pixel grouping excluded ten rows. Three carry conflicting labels, two overlap the archived source test, and five are redundant group members. All 705 retained groups are unique across train and validation. The independent Paddy Doctor score cohort remains fixed at 2,077 groups. [Protocol](PROTOCOL.md) · [Source specification](source_spec.json) · Curation ledger (local research archive).

The private Kaggle dataset contains the source bundle and pinned ImageNet initialization. Version 1 was cancelled with zero training runtime when Kaggle expanded the ZIP and exposed its members as separate files. Version 2 verifies the path form, input membership and digests before training. Local checks verified the source loader, checkpoint initialization, both Kaggle mount forms and rejection of extra files. [Private input](https://www.kaggle.com/datasets/happychamp/brri-raw-seed-replication-inputs) · [Attempt log](kaggle_attempts.json) · [Corrected notebook](BRRI_Raw_Seed_Training_v2.ipynb).

The committed Version 2 was cancelled with zero training runtime after the interactive notebook obtained a Tesla T4. The interactive session ran the same checked notebook. Scratch space was placed on the same filesystem as Kaggle output so the trainer could move the finished checkpoints. Both training runs used PyTorch 2.11.0 with CUDA 13.0, timm 1.0.30 and Albumentations 2.0.8. [Committed version](https://www.kaggle.com/code/happychamp/brri-raw-seed-replication?scriptVersionId=377494118) · [Interactive notebook](https://www.kaggle.com/code/happychamp/brri-raw-seed-replication/edit) · [Interactive launch record](interactive_training.json).

| Training seed | Epochs run | Selected epoch | Source validation macro-F1 | Training time |
|---|---:|---:|---:|---:|
| 7 | 16 | 9 | 0.9321 | 241.4 s |
| 42 | 12 | 5 | 0.9422 | 173.4 s |

Local readback of the downloaded archive checked both checkpoint hashes, raw training metadata, source data support, histories and maximum validation scores. Both checkpoints have distinct learned parameters and match the same source specification. [Training verification](trained/training_verification.json) · [Seed 7 history](trained/source_training/seed7/history.json) · [Seed 42 history](trained/source_training/seed42/history.json) · [Evaluation runner](evaluate_raw_seeds.py).

Both training runs used the original `src/train.py` and `src/utils.py` from repository commit `aa4a51c4d025a227f6255bb3300d185cd036c98b`. The study wrapper supplied the pinned offline initialization and an explicit Albumentations seed. The isolated loader required train and validation rows and rejected any test rows. The newly trained seed-42 model shares the recipe and cleaned source data with seed 7. The original Week 12 checkpoint provides a historical reference.

## Verification

The Fit runs froze 12 adapted states before Score opened the held-out images. Scoring used CPU inference with unchanged weights. Readback verified **29,078 predictions**, **24 within-seed paired intervals** and the additional between-seed paired interval. The original Paddy Doctor runs and all 43 frozen benchmark files matched their recorded hashes. [Seed 7 verification](adaptation/seed7/results/verification.json) · [Seed 42 verification](adaptation/seed42/results/verification.json) · [Experiment tracker](../../EXPERIMENT_TRACKER.csv).
