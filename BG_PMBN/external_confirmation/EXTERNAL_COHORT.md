# External cohort qualification

RiceLeafDiseaseBD version 3 is qualified and frozen for the **healthy versus tungro external classification study**. The release documents smartphone collection in Gazipur, Bangladesh, during the 2025 growing season and carries a CC BY 4.0 licence. The qualification preserved the released photograph bytes and verified the legacy benchmark hashes. The external EMA comparison used this locked cohort. [Score results](confirmation_ema/EXTERNAL_EMA_RESULTS.md). [Mendeley Data release](https://data.mendeley.com/datasets/86s4jzj2m4/3) · [Version and file hashes](release_record.json).

## Release and label checks

- The original-image directories and metadata workbook matched 1,575 healthy and 2,244 tungro photographs, all 1,024 × 1,024. Each extracted member passed its archive CRC check. The selective download covered the two original-image folders and the matching annotations. A review of 40 eligible photographs confirmed unmarked field images in the sample.
- The README assigns tungro detection ID 4. All 2,244 archived tungro annotation files use ID 3, with 3,156 boxes. Verification across all five disease folders found that the ZIP uses blast 0, brown spot 1, leaf smut 2, tungro 3 and sheath blight 4. The original folder and workbook labels supply the classification classes. Healthy files have matching folder and workbook labels. The initial attempt using the documented detection IDs is recorded as failed.  · [Initial attempt](audit_v3/annotation_readme_gate.json).
- The workbook contains the original and released filenames and image dimensions. Camera-style original filenames supplied dates for 3,811 images. Eight epoch-only names supplied insufficient capture evidence and were quarantined. The released files lacked capture-time EXIF, and the workbook supplied no verified plant or plot IDs. The chronology refers to filename-derived dates. Disease labels follow the publisher's expert visual annotations.

## Duplicate and group checks

I verified the stored byte identities of all 5,419 domestic benchmark images, then compared the external photographs against them using exact byte and decoded-pixel hashes, perceptual hashes of original and transformed views, and cropped-image signatures. The screen returned zero cross-collection candidates at the recorded thresholds. The reported acquisition provenance and these checks support treating the release as a separate target collection.

Within the external collection, perceptual and nearby filename-time candidates received geometric checks. Of 15,215 candidate pairs, one was exact and 5,970 passed the geometric rule. The grouping collapsed 1,527 additional members into retained representatives. Four groups spanning different class labels contained 47 photographs and were quarantined. The eight unresolved-date photographs were also excluded. This left **2,237 eligible image groups**. Unknown acquisition links can remain where the metadata and image comparisons lack coverage.

## Locked split and calibration budgets

The earliest date boundary supporting the longer calibration budget was 26 April 2025. The earlier groups supplied the calibration pool. The score cohort uses the four later filename dates of 29 April, 30 April, 2 May and 3 May. The pools have disjoint identity groups, dates and image digests. Each group contributes a single image to evaluation.

| Cohort | Healthy | Tungro | Total groups |
|---|---:|---:|---:|
| Eligible calibration pool | 477 | 289 | 766 |
| Images exported across three calibration draws | 315 | 287 | 602 |
| Held-out score cohort | 644 | 827 | 1,471 |

The three fixed draws use nested budgets of **3 and 12 batches of 32**. The short prefix contains 37 healthy and 59 tungro images per draw. The full draw contains 148 healthy and 236 tungro images. The longer budget keeps the same class mixture and extends each short sequence. The calibration archive contains opaque photo IDs and fixed batch order. The separate score archive contains the evaluation labels. [Locked protocol](locked_v3_20261130/protocol.json) · [Independent package checks](locked_v3_20261130/verification.json).

The protocol holds the Week 12 seed-42 BRRI ResNet50 checkpoint fixed and compares source-only, all-layer reset EMA and all-layer source-initialized EMA under the same calibration batches. The primary comparison is the paired macro-F1 difference between the EMA variants at three batches. The longer budget measures how the effect changes as EMA assigns more weight to later observations. Report both class recalls and per-date sensitivity, given the four evaluation dates and uneven class support across days.
