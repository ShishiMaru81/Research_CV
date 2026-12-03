# Background, class priors and BatchNorm initialization

This follow-up studies healthy-versus-tungro transfer with frozen BRRI ResNet50 checkpoints. It includes matched raw-image training seeds and a SAM-trained checkpoint. [Benchmark overview](../README.md) · [Follow-up manuscript](FOLLOWUP_MANUSCRIPT.md)

## Study records

- Dataset harmonization, duplicate groups, checkpoint provenance, legacy reproducibility and AdaBN data access. [Research audit](RESEARCH_AUDIT.md)
- Proposed experiments, controls and statistical comparisons. [Roadmap](RESEARCH_ROADMAP.md) · [Experiment plan](EXPERIMENT_PLAN.md)
- Prior work and evidence needed for a BG-PMBN claim. [Novelty analysis](NOVELTY_ANALYSIS.md)
- Historical evidence, planned studies, completed runs, contrasts and failed attempts. [Experiment tracker](EXPERIMENT_TRACKER.csv)

## Completed experiments

| Study | Report and reproduction inputs |
|---|---|
| Controlled backgrounds, priors and oracle moments | [Pilot results](pilot/PILOT_RESULTS.md) · [Pilot Kaggle guide](pilot/KAGGLE_PILOT.md) · [Fit notebook](pilot/release_20261130/Rice_BN_Pilot_Fit.ipynb) · [Score notebook](pilot/release_20261130/Rice_BN_Pilot_Score.ipynb) |
| Pooled and oracle first-layer shrinkage | [Development results](development_blend/DEVELOPMENT_RESULTS.md) · [Notebook](development_blend/Rice_BN_Development_Blend.ipynb) |
| Reset and source-initialized EMA on development | [Initialization results](development_ema/EMA_RESULTS.md) · [Notebook](development_ema/Rice_BN_EMA_Initialization.ipynb) |
| External EMA confirmation | [Cohort audit](external_confirmation/EXTERNAL_COHORT.md) · [External results](external_confirmation/confirmation_ema/EXTERNAL_EMA_RESULTS.md) · [Fit notebook](external_confirmation/confirmation_ema/kaggle_20261202/Rice_External_EMA_Fit.ipynb) · [Score notebook](external_confirmation/confirmation_ema/kaggle_20261202/Rice_External_EMA_Score.ipynb) |
| Background × prior × initialization on development | [Factorial protocol](development_factorial/PROTOCOL.md) · [Results](development_factorial/FACTORIAL_RESULTS.md) · [Notebook](development_factorial/Rice_BN_Development_Factorial.ipynb) |
| Deeper-layer prior weighting and second-checkpoint oracle | [Deeper-layer report](development_deep_bn/DEEP_BN_RESULTS.md) · [Seed-7 oracle metrics](development_deep_bn/raw_seed7_oracle/summary_public.json) |
| Paddy Doctor external evaluation and checkpoint replication | [Initial results](paddy_doctor_confirmation/PADDY_DOCTOR_RESULTS.md) · [SAM-trained checkpoint](paddy_doctor_confirmation/replication_20261203/REPLICATION_RESULTS.md) · [Matched raw-image seeds](paddy_doctor_confirmation/raw_seed7_20261203/KAGGLE_RUN.md) |
| Results freeze and historical recovery | [Working-archive hash manifest](followup_freeze_manifest.json) · [Archive recovery audit](HISTORICAL_ARCHIVE_RECOVERY.md) |

## Running the checks

The extension uses the repository's Python dependencies. The following CPU checks use synthetic inputs and exercise moments, split guards, compositing, EMA snapshots and contrast definitions. Run them from the repository root. [Dependencies](../requirements.txt)

~~~bash
python -B -m unittest discover -s BG_PMBN/pilot
python -B -m unittest discover -s BG_PMBN/development_blend
python -B -m unittest discover -s BG_PMBN/development_ema
python -B -m unittest discover -s BG_PMBN/development_factorial
python -B -m unittest discover -s BG_PMBN/external_confirmation/confirmation_ema
~~~

The registered inference experiments ran on Kaggle using one Tesla T4. Import a notebook and attach the exact inputs identified in its protocol. The three development notebooks use the pilot Fit input. The pilot and external confirmation use separate Fit and Score jobs. Attach the committed Fit output to Score along with the sealed score bundle, and keep that score bundle out of Fit.

The GitHub release includes code, notebooks, locked configurations, aggregate results and verification receipts. Full reproduction requires the matching research inputs and checkpoints. The private archives hold image-level artifacts and cohort membership fields omitted from the public JSON copies. The working-archive manifest and tracker describe the original evidence paths and byte identities. [Public release checksums](public_release_checksums.json)

The cohort audit and locked protocol document class harmonization, capture-date boundaries and grouping for the independent external collection. [RiceLeafDiseaseBD v3](https://data.mendeley.com/datasets/86s4jzj2m4/3) · [Cohort audit](external_confirmation/EXTERNAL_COHORT.md) · [Locked protocol](external_confirmation/locked_v3_20261130/protocol.json)
