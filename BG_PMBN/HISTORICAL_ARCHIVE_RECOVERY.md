# Historical Week 11 artifact recovery

3 December 2026

The private Kaggle partial-results dataset, version 1, was downloaded and archived locally. It contains 24 files, including the split manifest, registry, three multi-seed result tables, and 19 prediction CSVs. All 24 payloads match the existing local Week 11 ZIP by relative path and byte content. The downloaded strong-augmentation table contains five seed-2024 rows already represented in the historical results. [Kaggle partial export](https://www.kaggle.com/datasets/happychamp/partial-result-reviced-version) · [Local recovery receipt](historical_recovery/recovery_receipt.json)

The Kaggle work library also exposed a results dataset containing a manifest, a registry dataset containing the run registry, and the original notebook's retained outputs. The earlier notebook version that includes the Week 11 workflow failed, and its accessible output panel exposed earlier Week 3 and Week 4 ZIPs. The exact missing seed-2024 cells are listed in the recovery receipt. [Results dataset](https://www.kaggle.com/datasets/happychamp/result) · [Registry dataset](https://www.kaggle.com/datasets/happychamp/registry) · [Historical notebook](https://www.kaggle.com/code/happychamp/notebookf7ceaa5cb0/output?scriptVersionId=337346439)

The original seed-7 and seed-2024 raw weight exports and 12 seed-2024 strong-augmentation rows remain unrecovered. Registry status records historical completion. The underlying checkpoint or prediction export is needed to verify each missing result. The new seed-7 and seed-42 training artifacts belong to the separate replication and retain their own lineage. [Original audit](RESEARCH_AUDIT.md) · [New raw-seed training record](paddy_doctor_confirmation/raw_seed7_20261203/KAGGLE_RUN.md)
