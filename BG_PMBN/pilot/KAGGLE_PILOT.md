# Rice BatchNorm pilot

The locked Fit and Score jobs completed on 30 November 2026. The [results report](PILOT_RESULTS.md) links both committed runs and their verified local outputs.

The pilot uses the Week 12 seed-42 ResNet50 for BRRI → RiceLeafBD, with healthy and tungro as the two registered classes. This is a forward-pass experiment. The code keeps the CNN parameters frozen and stores changes to BatchNorm running buffers.

## Run the two Kaggle notebooks

| Notebook | Attached inputs | Outputs |
|---|---|---|
| [Rice BN Pilot Fit](https://www.kaggle.com/code/happychamp/rice-bn-pilot-fit/edit) | Private fit bundle. It contains the checkpoint, reviewed adaptation views, development cohort and the oracle adaptation sidecar. | Development background-control predictions, per-arm log, frozen BN buffers, fit receipt and scoring runtime. |
| [Rice BN Pilot Score](https://www.kaggle.com/code/happychamp/rice-bn-pilot-score/edit) | Private score bundle and the output of the successful Fit version. | Fixed-cohort predictions for every arm, macro-F1, per-class recall, confusion matrices, paired interaction estimates and group-bootstrap intervals. |

Use T4×2 with one model device. The two notebooks check bundle hashes before running. Use **Save Version → Save & Run All** in Fit, then attach that successful version's Notebook Output in Score. Score refuses a CPU smoke receipt or an incomplete or mismatched fit. A fresh notebook version isolates retries and preserves the attempt record. Use these dedicated inputs on this study so the Fit job has no mount containing the sealed score cohort.

Local copies can be imported from the release directory if a Kaggle draft needs to be recreated. The private fit and score ZIPs can be uploaded as separate Kaggle datasets. [Kaggle dataset uploads](https://www.kaggle.com/docs/datasets).

## Study interpretation

The source training prior describes the population actually associated with the archived checkpoint. The shifted prior comes from the duplicate-screened target training pool before mask selection. The three fixed draws reuse the leaf IDs across the two backgrounds within each prior. A secondary weighted design holds leaf support identical when changing the prior. Model parameters and the natural target scoring IDs are fixed throughout.

The primary contrast tests the field-versus-white difference in the effect of shifting calibration prevalence for the pooled first-BN estimator. The oracle uses true adaptation labels to mix class-conditional first-BN moments at the source prior. Source-only and the legacy EMA estimator are references. The first-layer EMA comparison holds layer scope constant, and the full-network EMA is reported separately. Bootstrap draws are paired on fixed scoring groups and conditional on the registered calibration draws.

Mask selection uses fresh MobileSAM foregrounds with interior preservation and a small exterior blending band. White views use an RGB 245 background. Field views reuse visually screened Dhan-Shomadhan background crops through a fixed random assignment. The experiment tests these interventions on one checkpoint and one historically scored collection. Same-field or same-plant correlation without capture metadata may remain. External validation and a larger checkpoint grid are separate study stages.

## Evidence and recreation

- The curation ledger has raw and decoded-image identities, quarantine decisions and dataset provenance. Rows linked by filename capture hints, perceptual candidates or exact content were conservatively excluded from the pilot. Conflicting labels were quarantined without relabeling the source.
- Mask inference used the official MobileSAM release at commit a509aac54fdd7af59f843135f2f7cee307283c88. It generated lossless binary masks on the 224-pixel orientation-corrected images used by the classifier. The exit records hold the model hash, acceptance counts and runtime. [MobileSAM source](https://github.com/ChaoningZhang/MobileSAM/tree/a509aac54fdd7af59f843135f2f7cee307283c88).
- The initial attempt to recover masks from the locally named SAM cutouts failed. Across the legacy manifest, all 5,419 files in both inspected SAM directories match the unmodified originals byte for byte. This identifies a local artifact-provenance gap and leaves the historical Kaggle SAM runs to be checked against their actual inputs. [SHA-256 comparison](review_20261130/sam_asset_fingerprint_comparison.json).
- The [pilot source](pilot.py) uses the same OpenCV resize and ImageNet normalization as the archived CNN evaluation path. The [test suite](test_pilot.py) exercises identity grouping, cross-role rejection, fixed quotas, compositing, variance, empty classes and BN update scope.
