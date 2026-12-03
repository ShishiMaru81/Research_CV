# Paddy Doctor external BatchNorm evaluation

2 December 2026

The 25% pooled blend improved held-out macro-F1 from **0.4621 to 0.5762** over source-only. The paired gain was **+0.1141** (95% CI **+0.0931 to +0.1354**). The pooled blend also exceeded all-layer source-initialized EMA by **+0.0343** (95% CI **+0.0100 to +0.0593**). The scoring run used CPU inference with adaptation states computed on Kaggle. [Verified metrics](results_cpu_verified_20261202/paddy_score/summary.json).

## Results

| Method | Macro-F1 | Healthy recall | Tungro recall |
|---|---:|---:|---:|
| Frozen source-only | 0.4621 | 99.13% | 8.59% |
| 25% deeper-layer pooled blend | **0.5762** | 91.31% | **27.16%** |
| All-layer source-initialized EMA | 0.5419 | 92.50% | 21.51% |

Adapted scores and recalls are means over the three fixed draws. Source-only macro-F1 had a 95% CI of 0.4444 to 0.4802. The pooled arm gained 18.57 percentage points of tungro recall and lost 7.82 points of healthy recall relative to source-only. Its macro-F1 ranged from 0.5754 to 0.5771 across the three draws.

| Paired contrast | Macro-F1 difference | 95% CI |
|---|---:|---:|
| Deeper pooled minus source-only (primary) | +0.1141 | +0.0931 to +0.1354 |
| Deeper pooled minus EMA | +0.0343 | +0.0100 to +0.0593 |
| EMA minus source-only | +0.0798 | +0.0554 to +0.1037 |

For ADT45 alone, the pooled gain was +0.1153 over source-only and +0.0348 over EMA. Onthanel had 11 groups and the pooled arm scored 0.0322 below source-only, tying EMA. RR and Surya each had only one class, so the prespecified two-class contrast applies only to ADT45 and Onthanel.

The external result supports transfer of the pooled blend for one frozen checkpoint and a cohort dominated by ADT45. Tungro recall remained limited at 27.2%. The comparison evaluates pooled statistics and EMA under natural field imagery and a fixed calibration mixture. It leaves the independent contribution of background guidance and class-prior matching unresolved.

## Cohort

Paddy Doctor provides a separate field collection from Tamil Nadu, India. The pinned public subset contains 10,407 labeled photos. This evaluation uses the 1,764 normal photos, mapped to healthy, and the 1,088 tungro photos. Screening against 9,238 prior domestic and RiceLeafDiseaseBD references found zero candidate matches at the registered thresholds. Within Paddy Doctor, the screen flagged 678 pairs. Grouping retained 2,365 representatives, excluded 484 other group members and quarantined three photos with conflicting labels. [Dataset authors](https://paddydoc.github.io/dataset/) · [Pinned release](https://huggingface.co/datasets/anthony2261/paddy-disease-classification/tree/774edfc6bf92e9ca0ad29aeb5c1eccf4e9968182) · Curation audit (local research archive).

Calibration used AtchayaPonni, Ponni and Zonal. The pool contained 226 healthy and 62 tungro groups. The prespecified fallback allowed overlap across three fixed calibration draws because the pool could supply only one complete draw with disjoint groups. Each draw had 37 healthy and 59 tungro images across three batches of 32. The draws used 151 distinct groups in total.

| Held-out cultivar | Healthy | Tungro |
|---|---:|---:|
| ADT45 | 1,237 | 809 |
| Onthanel | 8 | 3 |
| RR | 17 | 0 |
| Surya | 0 | 3 |
| **Total** | **1,262** | **815** |

ADT45 accounts for 98.5% of held-out groups. The result primarily describes transfer to ADT45. The split separates cultivars and screened image groups. Plant, plot and capture-session identities were unavailable.

## Frozen comparison

The Week 12 seed-42 BRRI ResNet50 supplied all seven states. The three arms were source-only, pooled moments with 25% target weight in `layer3.0.bn1`, and three-batch all-layer source-initialized EMA at momentum 0.1. The adaptation arms received identical calibration batches. The pooled method computed per-image pre-BatchNorm means and second moments under the frozen source checkpoint and changed only one layer's running mean and variance. Learned weights and affine coefficients were fixed across all arms. [Protocol](PROTOCOL.md) · [Locked configuration](kaggle_20261202/protocol.json) · [Development results](../development_deep_bn/DEEP_BN_RESULTS.md).

The Fit job received only label-free calibration images, the protocol and the frozen checkpoint. The separate Score job received the held-out archive and the committed Fit output. The locked primary comparison was pooled minus source-only macro-F1. The 95% intervals use 10,000 paired class-stratified resamples of held-out groups. They condition on this checkpoint, the selected cultivars and the three fixed calibration draws. Secondary comparisons are descriptive.

## Execution and verification

Kaggle Fit v1 ran in 66.2 s on a Tesla T4. Local verification checked all six adapted states, the saved pooled moments, nine attempt stages and disjoint calibration and score identities. Score v1 stopped after 19.3 s at the wrapper's mounted-file check before inference. The v2 wrapper recognizes reserved notebook metadata alongside the Fit output and reports unexpected paths. Score v2 was still queued at the final Kaggle check. [Fit v1](https://www.kaggle.com/code/happychamp/paddy-doctor-deep-bn-fit/output?scriptVersionId=377257721) · [Fit verification](results_20261202/fit_verification.json) · [Score v1 failure](results_20261202/score_version_1_failure.json) · [Score v2](https://www.kaggle.com/code/happychamp/paddy-doctor-deep-bn-score?scriptVersionId=377279192).

The CPU fallback invoked the original Score function on the same hashed Score archive and verified Fit output. Inference and analysis took 854.7 s under PyTorch 2.6.0 CPU. Readback checked 14,539 predictions, all seven arm scores and all 12 aggregate and per-draw paired intervals. All ten Score stages completed. All 43 original frozen result files matched their recorded hashes. [CPU runner](score_cpu_fallback.py) · Predictions (local research archive) · [Attempt log](results_cpu_verified_20261202/paddy_score/attempts.jsonl) · [Verification](results_cpu_verified_20261202/verification.json) · [Experiment tracker](../EXPERIMENT_TRACKER.csv).
