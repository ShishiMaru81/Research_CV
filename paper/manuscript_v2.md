# Cross-Dataset Generalization of Bangladeshi Rice Leaf Disease Classifiers: Benchmark, Diagnosis, and Mitigation

## 1. Abstract

Rice disease classifiers are commonly judged on held-out images from the same collection used for training, although deployment images may come from different cameras, backgrounds, and collection protocols. We evaluate cross-dataset generalization across three Bangladeshi rice-leaf collections using MobileNetV2, EfficientNet-B0, and ResNet50. The study combines frozen shared-class transfer tests with strong augmentation, leaf masking, leave-one-dataset-out training, Adaptive Batch Normalization, frozen DINOv2 features, and Grad-CAM diagnosis. Mean in-dataset macro-F1 was 0.719, while the corresponding multi-seed CNN transfer mean was 0.445. Strong augmentation increased the transfer condition mean to 0.502; the matched-seed paired analysis found a significant mean gain of 0.063 (Wilcoxon \(p=0.0077\)). Pooled Segment Anything masking was directionally favorable but not significant (\(p=0.062\)). AdaBN was harmful on average, and leave-one-dataset-out results were negative or mixed. Grad-CAM border enrichment did not distinguish correct from incorrect cases. A frozen-feature DINOv2 linear probe transferred strongly, but it is a comparison rather than evidence of architecture-independent generalization. Overall, acquisition shift remains material, and augmentation is the most dependable tested intervention.

*Quantitative sources: `frozen_results_v2/indataset_results.csv`, `frozen_results_v2/transfer_cell_mean_std.csv`, `frozen_results_v2/stats_tests.csv`, `frozen_results_v2/masked_summary_sam_leaf.csv`, `frozen_results_v2/adabn_results.csv`, `frozen_results_v2/lodo_all_seeds.csv`, and `frozen_results_v2/gradcam_negative_summary.csv`.*

*Keywords:* rice disease recognition; domain shift; cross-dataset evaluation; data augmentation; segmentation; DINOv2; Bangladesh

<!-- SECTION AUDIT: words=197; unsourced quantitative claims=none -->

## 2. Introduction

Image classification has become a standard component of proposed plant-disease decision-support systems. A typical study collects images, partitions them randomly, fine-tunes one or more ImageNet-pretrained networks, and reports accuracy or F1 on a held-out partition. This protocol measures interpolation within one collection. It does not directly measure whether the learned decision rule survives a change in farm, camera, background, season, curation policy, or labeling practice. Those changes are not edge cases for an agricultural application. They are the ordinary conditions under which a model leaves its development dataset.

Rice is central to food security in Bangladesh, and visual disease recognition is an attractive target for low-cost machine learning. At the same time, rice-leaf datasets assembled in Bangladesh differ visibly and structurally. Some images isolate a leaf against a plain surface; others contain plants, soil, hands, neighboring leaves, or field clutter. Class inventories only partially overlap. Disease names contain spelling variants, and archives may mix original and synthetically augmented images. A classifier can therefore exploit stable collection cues while appearing successful on a random split. If the same cues change in an independent collection, performance can fall even when the biological class name is nominally shared.

This paper treats that failure mode as the main empirical object. We build a controlled benchmark from RiceLeafBD, Dhan-Shomadhan, and the BRRI Rice Leaf Disease and Pest collection. Labels are mapped to a canonical taxonomy, ambiguous content is excluded, pre-augmented archive material is omitted, and splits are fixed. Pairwise transfer is evaluated only on non-degenerate shared-class sets. The same ordered source-target directions and test samples are then used to compare standard convolutional backbones and several practical interventions.

The study is deliberately not a proposal for a new neural architecture. Its purpose is to establish what can and cannot be concluded from a compact but carefully controlled cross-collection experiment. We ask four questions. First, how far does performance fall when source-trained convolutional models are evaluated on an independently assembled target collection? Second, is the observed shift consistent with background and acquisition dependence? Third, which accessible interventions—strong augmentation, leaf masking, multi-source training, or batch-normalization adaptation—improve transfer? Fourth, does a frozen self-supervised representation with a linear classifier provide a useful comparative reference?

The interventions probe different hypotheses. Strong augmentation asks whether broadening the source appearance distribution during training makes the decision rule less collection-specific. Segment Anything Model (SAM) and HSV masking ask whether suppressing image background helps, with the important caveat that segmentation itself can introduce artifacts. Leave-one-dataset-out (LODO) training asks whether adding a second source collection is sufficient to generalize to a third. Adaptive Batch Normalization (AdaBN) asks whether target-domain feature-statistic recalibration can repair a source model without parameter updates. Grad-CAM provides a limited diagnostic of spatial attention. Finally, DINOv2 frozen features test whether a modern self-supervised representation plus a linear probe behaves differently from end-to-end fine-tuned CNNs.

Our evidence supports a restrained conclusion. Cross-dataset degradation is substantial for the CNN benchmark. Strong augmentation is the clearest positive result under paired multi-seed analysis. SAM masking points in a favorable direction when pooled, but its uncertainty includes no effect at the conventional threshold. HSV masking, AdaBN, and LODO do not provide a dependable remedy in their tested scopes. Grad-CAM does not validate the proposed background mechanism: its small quantitative sample is negative. DINOv2 performs well as a frozen-feature comparison, but the experiment neither fine-tunes DINOv2 nor demonstrates that transfer is independent of architecture. Indeed, executable DINOv2 extraction code is absent from the repository, which limits procedural reproducibility of that arm.

The contributions are therefore empirical and methodological:

1. a frozen, shared-class transfer benchmark over three independently collected Bangladeshi rice-leaf datasets and three CNN backbones;
2. a paired multi-seed test of strong augmentation, with incomplete-seed coverage stated explicitly;
3. controlled comparisons of SAM masking, HSV masking, LODO, and AdaBN, including negative findings;
4. a background/acquisition diagnosis that separates suggestive dataset-level evidence from an unsuccessful Grad-CAM test;
5. a DINOv2 frozen-feature linear-probe comparison with appropriately narrow claims; and
6. a result-level provenance convention in which every quantitative statement is tied to a released v2 CSV.

This framing matters beyond rice disease recognition. Cross-dataset evaluation tests a different scientific claim from random-split evaluation. A strong in-collection score says that the model can recognize held-out samples under the collection's observed data-generating process. It does not establish robustness to a new process. By reporting unsuccessful mitigations alongside the successful one, and by separating statistical evidence from mechanistic interpretation, this work aims to provide a realistic baseline for future agricultural domain-generalization studies.

<!-- SECTION AUDIT: words=751; unsourced quantitative claims=none -->

## 3. Related Work

### 2.1 Plant-disease recognition and field validity

Deep convolutional networks can classify plant diseases accurately in curated collections. Mohanty et al. (2016) demonstrated the promise of transfer learning on PlantVillage, while also showing that performance changed markedly when evaluation conditions departed from the controlled dataset. Ferentinos (2018) compared deep architectures over a broad plant-disease corpus, and Too et al. (2019) studied fine-tuning strategies for plant identification tasks. Together, this literature established that pretrained visual representations are effective for plant pathology images.

The central limitation is external validity. PlantVillage contains strongly regularized acquisition conditions, whereas field images contain occlusion, complex backgrounds, variable symptom scale, and illumination changes. Barbedo (2018) analyzed how dataset size and diversity affect plant-disease classifiers and emphasized that diversity, not only sample count, controls practical effectiveness. Reviews by Liu and Wang (2021) and other agricultural-vision authors similarly identify background clutter, environmental variability, and limited representative data as persistent obstacles. A model can separate classes in a curated archive without learning a stable visual account of disease.

The three collections in this study were produced independently. Dhan-Shomadhan was released for Bangladeshi rice-leaf disease classification (Hossain et al., 2021). RiceLeafBD emphasizes real-field imagery (Rimi et al., 2025). The BRRI-related archive includes disease and pest categories collected under its own protocol (Hasan et al., 2025). Their partial class overlap creates an opportunity for external evaluation, but it also requires careful harmonization. Treating similarly named folders as automatically equivalent would hide annotation-policy differences; treating all archive files as original would create leakage where pre-augmented variants exist. Our benchmark therefore starts from data curation rather than model selection.

### 2.2 Dataset shift and domain generalization

Dataset shift occurs when training and deployment data are sampled from different joint distributions (Quinonero-Candela et al., 2009). Covariate shift, label shift, concept shift, and selection bias describe different factorizations or causes. Real image collections can combine all of them. Camera properties and backgrounds alter \(p(x)\); collection-specific disease prevalence alters \(p(y)\); differences in diagnostic criteria may alter \(p(y\mid x)\). A single aggregate score cannot identify which component is responsible.

Domain generalization seeks models that perform on unseen domains without adapting to labeled target examples. Surveys such as Zhou et al. (2022) organize methods around data manipulation, representation learning, learning strategies, and generalization theory. A recurring lesson is that sophisticated algorithms should be compared with strong empirical baselines. Data augmentation and multi-source empirical risk minimization are especially important because they are cheap, widely available, and often competitive. This study adopts that baseline-first position. It does not claim to cover the full domain-generalization literature, adversarial alignment, invariant risk minimization, or recent test-time adaptation.

Cross-dataset evaluation is stricter than holding out images from a pooled dataset. A pooled random split allows train and test partitions to share domain signatures. LODO evaluation instead withholds an entire collection, but even LODO is not automatically a clean causal test: label spaces, sample sizes, and disease appearance vary across sources. We therefore report pairwise shared-class transfer and LODO as related but non-equivalent strategies.

### 2.3 Augmentation and background dependence

Image augmentation expands the support of the empirical training distribution through label-preserving transformations. Standard recipes include flips, crops, affine transforms, brightness and color variation, blur, and occlusion (Shorten & Khoshgoftaar, 2019). In cross-domain settings, augmentation is useful when it destroys or varies a source-specific nuisance cue while preserving class evidence. It can also be harmful when a transform removes subtle disease structure or creates unrealistic examples. The effect must consequently be measured on independent domains rather than inferred from the transformation list.

Background dependence has particular relevance to leaf imagery. Disease labels should ideally be predicted from symptoms on plant tissue, but image-level supervision does not tell a classifier where the tissue ends. If one disease is frequently photographed on a white board and another in a field, background is predictive in the training sample. Geometric transformations can reduce reliance on stable framing; explicit segmentation can remove much of the background. Neither operation proves that background was the cause of an error. Cropping also changes symptom scale, and segmentation changes edges, color context, and missing-pixel patterns.

### 2.4 Segmentation as preprocessing

The Segment Anything Model (SAM) introduced promptable segmentation trained at large scale (Kirillov et al., 2023). MobileSAM distills the image encoder to reduce computation while retaining the promptable segmentation interface (Zhang et al., 2023). These systems make foreground extraction accessible without task-specific segmentation labels. For plant imagery, a generated leaf mask can be used to suppress background before classification.

Such preprocessing has two failure modes. The mask may omit diseased tissue or include background, and the masking operation may create a new domain signature. If segmentation quality differs by source collection, the classifier can simply learn mask artifacts. For that reason, our SAM result is interpreted as an end-to-end preprocessing comparison, not a measurement of perfect foreground isolation. HSV thresholding provides a simpler color-based reference. It is more brittle to non-green lesions, dry leaves, illumination, and similarly colored background, but it clarifies whether a generic color heuristic produces the same pattern as a foundation segmentation model.

### 2.5 Batch-normalization adaptation

Batch normalization stores running estimates of feature means and variances during training. When target features have shifted marginal statistics, using source-domain running estimates may be suboptimal. AdaBN replaces or recalibrates these statistics using unlabeled target examples while leaving learned weights fixed (Li et al., 2016). The method is attractive because it is lightweight and does not require target labels.

AdaBN's assumptions are limited. Correcting first and second moments does not align class-conditional features, resolve label shift, or repair missing source features. Recalibration can also be damaging if the target adaptation set has different class prevalence, if batches are small, or if network features entangle disease and domain. Reporting only favorable cells would therefore misrepresent the method. We evaluate every ordered transfer cell for the three CNNs under one fixed seed and examine the average effect.

### 2.6 Visual explanation

Grad-CAM produces a class-specific localization map from gradients flowing into a convolutional layer (Selvaraju et al., 2017). It is commonly used in medical and plant-disease papers to show that a network attends to a plausible region. A heatmap, however, is not a causal explanation and is sensitive to model layer, normalization, and visualization choices. A plausible overlay does not establish that background pixels caused a prediction.

We therefore convert one narrow visual hypothesis into a scalar: attention enrichment in an outer border band. If errors are driven by background at image edges, incorrect cases might show greater border enrichment. The test has low power and does not cover all forms of background use, but it is falsifiable. Its negative result is more informative than selecting a few visually persuasive examples.

### 2.7 Self-supervised visual features

DINOv2 learns general-purpose visual features through self-supervised training at scale (Oquab et al., 2023). Frozen DINOv2 embeddings have proved effective for linear evaluation and dense visual tasks. Their broad pretraining may reduce dependence on idiosyncrasies of a small agricultural source dataset, although no representation is inherently immune to domain shift.

Our DINOv2 arm uses frozen features and a regularized linear classifier. It is not a fine-tuning experiment. It also differs from the CNN protocol in optimization, effective capacity, and representation pretraining, so it cannot isolate a single causal reason for better or worse transfer. Most importantly, success of one frozen representation does not prove architecture independence. The comparison is included because it establishes a useful performance reference and motivates a fully versioned follow-up.

<!-- SECTION AUDIT: words=1245; unsourced quantitative claims=none -->

## 4. Data & Methods

### 4.1 Collections, taxonomy, and sample construction

We used RiceLeafBD, Dhan-Shomadhan, and the BRRI Rice Leaf Disease and Pest collection. The unit of analysis was an original image. Pre-generated augmentations in the source archives were excluded. Folder labels were mapped case-insensitively to a canonical taxonomy containing healthy, bacterial leaf blight, brown spot, tungro, rice blast, scald, sheath blight, leaf folder, insect, and stripes. Documented spelling variants were mapped explicitly. The ambiguous BRRI folder named `Rice` was excluded rather than forced into a disease category.

After curation, the manifest contained 5,419 images. A stratified split was assigned within dataset and class using a fixed split seed. The complete manifest is the sole v2 quantitative source for corpus membership and split counts; paths and labels in it also permit independent aggregation by dataset, class, and split.

*Quantitative source: `frozen_results_v2/manifest.csv`.*

To reduce leakage risk, a cross-dataset perceptual-hash search was performed during dataset preparation. The versioned method used a Hamming threshold selected after inspection of looser matches. This is a method verification from project notes rather than a result recomputed for this manuscript, because no duplicate-pair CSV is included in the v2 freeze. We therefore do not attach a numerical duplicate count to the benchmark's quantitative claims.

### 4.2 Shared-class transfer design

Pairwise transfer used the largest useful shared-class set for each dataset pair. RiceLeafBD and Dhan-Shomadhan shared brown spot and tungro. RiceLeafBD and BRRI shared healthy and tungro. Dhan-Shomadhan and BRRI shared rice blast, scald, and tungro. Every pair was evaluated in both directions, yielding six ordered source-target tasks. Restricting evaluation to the same class set on source and target prevents a missing target class from being counted as transfer failure.

For each task, a classifier was trained on the source training partition, selected on the source validation partition, and evaluated on the target test partition. Source-test evaluation on the same restricted class set supported a generalization-gap calculation:

\[
G = F1_{\mathrm{source\ test}} - F1_{\mathrm{target\ test}}.
\]

The primary metric was unweighted macro-F1. Macro-F1 gives each class equal weight and is more appropriate than accuracy when target class frequencies differ. Accuracy was retained as a secondary descriptive measure in result files. The gap is useful but not self-sufficient: a smaller gap can result from worse source performance, so absolute target macro-F1 remains primary.

### 4.3 CNN architectures and optimization

The CNN benchmark used MobileNetV2, EfficientNet-B0, and ResNet50 instantiated through `timm` with ImageNet-pretrained weights. The classification layer was replaced for the active label set. Images were resized to 224 pixels per side and normalized with ImageNet statistics. Training used class-weighted cross-entropy and Adam. The head was optimized first with the backbone frozen; the complete model was then unfrozen at a reduced learning rate. Validation macro-F1 selected the checkpoint, and early stopping limited unnecessary epochs.

The maximum schedule was 30 epochs, with 3 head-only epochs, learning rate \(10^{-3}\) for the head phase, and patience 7 for early stopping. Batch size was 32. Training stochasticity was controlled separately from the fixed data split: train seeds changed initialization, shuffling, and augmentation sampling, while split seed 42 remained fixed.

*Method verification sources: `src/train.py`, `src/data_loader.py`, and `config.yaml`.*

The default augmentation was a mild training-only pipeline. The strong pipeline broadened geometric, photometric, blur, and occlusion variation. Deterministic evaluation transforms were used for all test sets. No test-time augmentation was used. The main transfer benchmark used train seeds 42, 7, and 2024 for default augmentation. Strong augmentation had incomplete replication: all cells had seeds 42 and 7, but only 6 of 18 cells had seed 2024. Thus 12 of 18 strong cells lack seed 2024. Cell means use the available seeds and are not presented as balanced three-seed estimates.

*Quantitative source: `frozen_results_v2/transfer_cell_mean_std.csv`.*

### 4.4 Strong augmentation and ablation

Strong augmentation combined random resized cropping, horizontal flipping, affine transformations, brightness and contrast variation, hue and saturation variation, Gaussian blur, and coarse dropout. These operations were applied only to source training images. The test set, label harmonization, architecture, loss, and evaluation were otherwise unchanged.

To examine mechanism, a ResNet50-only, seed-42 ablation divided the pipeline into geometric, photometric, and occlusion buckets. Geometric augmentation contained crop, flip, and affine transforms. Photometric augmentation contained brightness/contrast and hue/saturation variation. Occlusion contained blur and coarse dropout. Each bucket was applied alone. This ablation estimates which grouped mechanism is most useful in this setting; it does not estimate an individual transform's causal effect and does not test interactions exhaustively.

### 4.5 Leaf masking

The masking experiments replaced original RGB images with masked images while preserving the transfer tasks, architectures, and splits. They did not preserve the baseline training transform exactly: the self-contained masked runs used horizontal flipping, rotations, and color jitter, whereas the versioned default CNN loader uses resize and horizontal flipping. The masked-versus-raw contrast is therefore a preprocessing-and-training-protocol bundle, not a causal estimate of masking alone. SAM leaf masks were produced for every manifest image and used to retain foreground while suppressing background. Mask-quality records include foreground fraction, connected-component count, largest-component fraction, and SAM score. SAM transfer was run for seeds 42 and 2024 only. This is a different seed set from the baseline and strong-augmentation comparisons.

HSV masks were generated by color-threshold processing and post-processing connected regions. They were evaluated only at seed 42. The HSV arm is therefore exploratory and cannot support a seed-stability claim. Both methods can change lesion evidence as well as background. We treat their observed effects as effects of complete preprocessing pipelines.

*Quantitative sources: `frozen_results_v2/sam_mask_quality.csv`, `frozen_results_v2/hsv_mask_quality.csv`, `frozen_results_v2/crossdataset_matrix_masked_sam_leaf.csv`, `frozen_results_v2/crossdataset_matrix_masked_sam_leaf_seed2024.csv`, and `frozen_results_v2/crossdataset_matrix_masked_hsv_leaf.csv`.*

### 4.6 Leave-one-dataset-out training

LODO pooled two source datasets and evaluated the third, which was absent from training. The held-out RiceLeafBD task used brown spot, healthy, and tungro; held-out Dhan-Shomadhan used brown spot, rice blast, scald, and tungro; held-out BRRI used healthy, rice blast, scald, and tungro. These label spaces are not identical to the pairwise tasks. LODO therefore answers whether a multi-source strategy works on a broader held-out target label set, not whether adding a source improves a particular matched pair.

The LODO experiment used default augmentation and all three train seeds. Test sample counts were fixed within a held-out target and varied across targets because the eligible class sets differed. Results were aggregated over models and seeds only where explicitly stated.

### 4.7 Adaptive Batch Normalization

AdaBN began from each seed-42 default-augmentation source checkpoint. Batch-normalization running means and variances were recalibrated through forward passes over the target training split. Target labels were not used for adaptation, non-BN modules remained in evaluation mode, and the target test split remained unseen until scoring. The adapted checkpoint was compared with the same checkpoint evaluated without recalibration.

This matched design isolates the effect of BN-statistic adaptation more tightly than a comparison between separately trained networks. It does not isolate covariate shift from label shift. To help interpret the latter, class-prior divergence measures were calculated from source and target training partitions. Because AdaBN was evaluated only at seed 42, architecture-level differences should be considered descriptive.

### 4.8 Grad-CAM and background diagnosis

A representative ResNet50 trained on Dhan-Shomadhan for brown spot versus tungro was evaluated under three conditions: Dhan white-background images, Dhan field-background images, and RiceLeafBD field images. The checkpoint was fixed. The comparison changes more than background—especially in the cross-dataset condition—so it diagnoses an acquisition/background bundle rather than a pure background intervention.

Grad-CAM was computed for a small balanced set of correct and incorrect target predictions. Each non-negative map was normalized, and attention in an outer image band was summarized as enrichment relative to mean map intensity. A uniform map has enrichment one. The prespecified directional idea was that incorrect cases would exhibit more border enrichment if border/background reliance drove errors. A Mann–Whitney comparison was used because the sample was small and no normal approximation was needed.

### 4.9 DINOv2 frozen-feature linear probe

The DINOv2 comparison used frozen image features and a linear classifier selected by source validation macro-F1 over a regularization grid. The representation was not fine-tuned. Because the released CSV repeats identical deterministic rows under three nominal seed labels, inferential replication was not claimed; unique dataset or transfer tasks were used when computing summary means.

Executable DINOv2 feature-extraction and probing code is not present in the repository. The CSVs establish the archived outputs, but a reader cannot reconstruct the complete arm from versioned code alone. This is a source gap and is carried into the limitations and availability statement.

### 4.10 Statistical analysis and quantitative provenance

The primary augmentation test was the archived paired Wilcoxon signed-rank analysis over matched transfer cells after seed aggregation. A second analysis in the v2 statistics file uses all matched seed rows, but we retain the prespecified cell-level result as primary because transfer cells, not repeated seeds, are the conceptual task units. AdaBN used a paired Wilcoxon test over its matched seed-42 cells. The SAM summary pools both available seeds and all ordered model-task pairs.

Condition means and paired mean deltas are different estimands when seed coverage is unbalanced. We report each directly from its source rather than forcing arithmetic equivalence. In particular, the difference between the strong and default cell means is not used as a substitute for the archived matched-seed paired delta.

All numerical metrics, counts, and statistical results in this manuscript were recomputed during drafting from CSV files under `frozen_results_v2/`. Versioned code and notes were read only to verify methods. The GitHub repository and Zenodo DOI are treated as project metadata, not numerical evidence.

<!-- SECTION AUDIT: words=1967; unsourced quantitative claims=none -->

### 4.11 Analysis and reporting principles

This section states the interpretation rules used before presenting results. They are important because the experiment matrix contains unequal replication and several non-equivalent comparisons.

First, a transfer cell is defined by source dataset, target dataset, shared class set, and model. Direction matters: RiceLeafBD-to-BRRI and BRRI-to-RiceLeafBD are distinct cells. A model that performs well in one direction need not perform well in the other because source diversity, sample composition, and decision boundaries differ.

Second, results are summarized at the cell level unless the analysis explicitly concerns run-level variability. Averaging every row would overweight cells with an extra seed. The default and strong condition means in Section 5 are means of cell means. The paired augmentation test follows the aggregation recorded in the statistical freeze. SAM uses its separately archived pooled summary. These estimands answer related but not identical questions.

Third, “significant” is reserved for a statistical comparison whose reported \(p\)-value is below 0.05. Directional improvement without that threshold is described as directional, not successful. Absence of significance is not evidence of equivalence. This distinction is central to the SAM interpretation.

Fourth, a result is called robust only within its measured replication scope. Default transfer and LODO include all three train seeds. Strong augmentation is partially replicated, SAM uses only seeds 42 and 2024, and HSV and AdaBN use only seed 42. No prose converts those scopes into a general multi-seed claim.

*Quantitative sources: `frozen_results_v2/transfer_cell_mean_std.csv`, `frozen_results_v2/lodo_all_seeds.csv`, `frozen_results_v2/crossdataset_matrix_masked_sam_leaf.csv`, `frozen_results_v2/crossdataset_matrix_masked_sam_leaf_seed2024.csv`, `frozen_results_v2/crossdataset_matrix_masked_hsv_leaf.csv`, and `frozen_results_v2/adabn_results.csv`.*

Fifth, negative diagnostics remain results. Grad-CAM border enrichment was intended to support a background-attention account but did not do so. AdaBN was intended as a lightweight adaptation baseline but was harmful on average. LODO was intended to test source diversity but was negative or mixed. We do not discard these analyses because they fail to support a preferred mechanism.

Finally, architecture comparisons are descriptive. The CNNs differ in parameterization and optimization response; DINOv2 differs more fundamentally in representation learning and classifier training. The DINOv2 arm can show that one frozen representation and linear probe performed strongly under the archived protocol. It cannot show that architecture does not matter, that self-supervision caused the difference, or that fine-tuning would reproduce the same pattern.

<!-- SECTION AUDIT: words=381; unsourced quantitative claims=none -->

## 5. Results

### 5.1 In-dataset performance

The nine in-dataset CNN evaluations produced a mean macro-F1 of 0.719. RiceLeafBD was the easiest collection under this protocol, averaging 0.901 across the three models. Dhan-Shomadhan averaged 0.618, and BRRI averaged 0.638. Averaged across datasets, ResNet50 reached 0.734, EfficientNet-B0 0.726, and MobileNetV2 0.697. These values establish that the same training pipeline can fit useful within-collection decision rules, but they also show that collection difficulty differs before transfer is considered.

| Dataset | MobileNetV2 | EfficientNet-B0 | ResNet50 | Model mean |
|---|---:|---:|---:|---:|
| RiceLeafBD | 0.907 | 0.883 | 0.913 | 0.901 |
| Dhan-Shomadhan | 0.615 | 0.650 | 0.590 | 0.618 |
| BRRI | 0.570 | 0.645 | 0.699 | 0.638 |

*Quantitative source: `frozen_results_v2/indataset_results.csv`.*

The table should not be read as a leaderboard independent of data. Each dataset has a different class inventory and test composition. The high RiceLeafBD result does, however, sharpen the transfer question: failure on a second collection cannot be dismissed as a universally nonfunctional classifier.

### 5.2 Baseline cross-dataset transfer

Across the 18 default-augmentation transfer cells, the mean of three-seed cell means was 0.445 macro-F1. By model, ResNet50 averaged 0.483, MobileNetV2 0.434, and EfficientNet-B0 0.418. By target, transfer to RiceLeafBD averaged 0.525, transfer to Dhan-Shomadhan 0.440, and transfer to BRRI 0.370. The overall mean generalization gap was 0.386.

| Aggregation | Mean target macro-F1 |
|---|---:|
| All default CNN cells | 0.445 |
| ResNet50 cells | 0.483 |
| MobileNetV2 cells | 0.434 |
| EfficientNet-B0 cells | 0.418 |
| BRRI as target | 0.370 |

*Quantitative source: `frozen_results_v2/transfer_cell_mean_std.csv`.*

The in-dataset and transfer means are not directly paired because in-dataset tasks use full dataset-specific label spaces whereas transfer uses shared subsets. Nevertheless, the cross-dataset matrix in Figure 1 shows that source-target direction changes performance materially and that no CNN dominates every ordered task.

![Cross-dataset transfer heatmap](figures_v2/fig01_cross_transfer_heatmap.png)

Figure 1 summarizes the transfer matrix without replacing the released values. The dominant pattern is heterogeneity rather than a uniform architecture ordering. BRRI is the hardest target on average for the default CNNs, while RiceLeafBD is the easiest target, despite the reverse direction not necessarily being easy.

### 5.3 Strong augmentation and component ablation

The mean of the 18 strong-augmentation cell means was 0.502, compared with 0.445 for default augmentation. Because strong cells have unequal seed coverage, the condition-mean difference is 0.057 and is not the primary paired estimand. The archived matched-seed cell analysis reports a mean paired delta of 0.063, with 14 of 18 cells positive. The Wilcoxon signed-rank statistic was 26 and the two-sided \(p\)-value was 0.00769. Under the prespecified threshold, augmentation is statistically significant.

| Comparison | Cells | Positive | Mean paired delta | Wilcoxon \(W\) | \(p\) |
|---|---:|---:|---:|---:|---:|
| Strong vs default, cell-level | 18 | 14 | +0.063 | 26 | 0.00769 |

*Quantitative source: `frozen_results_v2/stats_tests.csv`.*

Figure 2 shows the seed-42 per-cell deltas from the frozen pairwise table. It is descriptive rather than the input to the primary multi-seed test. It conveys two facts that the aggregate mean hides: most cells improve, but some do not, and effect magnitude varies substantially by source, target, and model.

![Augmentation delta](figures_v2/fig02_augmentation_delta.png)

Strong cell means averaged 0.575 for ResNet50, 0.471 for EfficientNet-B0, and 0.460 for MobileNetV2. As target-domain summaries, they averaged 0.577 on RiceLeafBD, 0.476 on Dhan-Shomadhan, and 0.453 on BRRI. The mean strong-condition gap was 0.342. These descriptive values are based on two seeds for 12 cells and three seeds for 6 cells; they should not be mistaken for a balanced three-seed factorial result.

*Quantitative source: `frozen_results_v2/transfer_cell_mean_std.csv`.*

The seed-42 ResNet50 ablation helps identify which transformation family was most useful. Geometric-only augmentation averaged 0.567 across the six ordered transfer tasks. Occlusion-only averaged 0.512, and photometric-only averaged 0.508. Geometric variation was therefore the best single bucket in this restricted experiment.

| ResNet50 augmentation bucket | Mean macro-F1 | Scope |
|---|---:|---|
| Geometric | 0.567 | six directions, seed 42 |
| Occlusion | 0.512 | six directions, seed 42 |
| Photometric | 0.508 | six directions, seed 42 |

*Quantitative source: `frozen_results_v2/augmentation_ablation.csv`.*

This result is consistent with an acquisition/framing explanation, but it is not a causal background test. Cropping and affine transformations also change scale, pose, and symptom placement. Moreover, the bucket ranking is based on one model and one seed. It supports prioritizing geometric diversity in follow-up experiments, not declaring that background alone explains transfer.

### 5.4 Leaf masking with SAM and HSV

SAM masking produced a pooled mean target macro-F1 of 0.510 over 36 model-task-seed rows from two seeds. Relative to its paired baseline, the mean delta was 0.066 and the median delta 0.069; 21 of 36 rows were positive. The Wilcoxon statistic was 214 and \(p=0.0621\). The direction is favorable, but the result does not meet the conventional 0.05 threshold. We therefore call SAM directional and uncertain, not significant.

| Masking result | Seeds | Paired rows | Mean F1 | Mean delta | Positive | \(p\) |
|---|---:|---:|---:|---:|---:|---:|
| SAM leaf mask | 2 | 36 | 0.510 | +0.066 | 21 | 0.062 |

*Quantitative source: `frozen_results_v2/masked_summary_sam_leaf.csv`.*

At seed 42, the SAM matrix averaged 0.516 across 18 cells. At seed 2024 it averaged 0.505. The model averages across the two matrices are not identical, and no third seed was evaluated. The masking comparison in Figure 3 should therefore be understood as a limited replication over seeds 42 and 2024.

*Quantitative sources: `frozen_results_v2/crossdataset_matrix_masked_sam_leaf.csv` and `frozen_results_v2/crossdataset_matrix_masked_sam_leaf_seed2024.csv`.*

![Masking comparison](figures_v2/fig03_masking_comparison.png)

SAM generated one retained component per image in the archived quality table. Across all 5,419 records, mean foreground fraction was 0.350 and mean SAM score was 0.992. These automatic quality descriptors indicate stable mask generation but are not manual segmentation accuracy; a high proposal score does not prove preservation of every lesion.

*Quantitative source: `frozen_results_v2/sam_mask_quality.csv`.*

HSV masking was evaluated only at seed 42. Its 18-cell mean macro-F1 was 0.476. Model-level means were 0.483 for MobileNetV2, 0.477 for EfficientNet-B0, and 0.469 for ResNet50. The HSV masks retained a mean foreground fraction of 0.206 over 5,419 records. Without another train seed and without a paired inferential summary, these values remain exploratory.

*Quantitative sources: `frozen_results_v2/crossdataset_matrix_masked_hsv_leaf.csv` and `frozen_results_v2/hsv_mask_quality.csv`.*

The contrast between SAM and HSV cautions against treating “remove background” as one intervention. The two pipelines retain different image regions and impose different boundaries. In addition, the masked runs' training transforms differ from the default raw baseline. SAM's directional result may arise from foreground preservation, mask artifacts, the altered training transform, or their interaction. A matched-transform factorial experiment and a manually labeled segmentation subset are required to separate these possibilities.

### 5.5 DINOv2 frozen-feature comparison

The six unique DINOv2 transfer directions averaged 0.705 macro-F1. Directional values ranged from 0.512 for BRRI-to-Dhan-Shomadhan to 0.852 for RiceLeafBD-to-Dhan-Shomadhan. Dhan-Shomadhan-to-RiceLeafBD reached 0.823, RiceLeafBD-to-BRRI 0.659, BRRI-to-RiceLeafBD 0.821, and Dhan-Shomadhan-to-BRRI 0.561.

| Source → target | Frozen DINOv2 linear-probe macro-F1 |
|---|---:|
| RiceLeafBD → Dhan-Shomadhan | 0.852 |
| Dhan-Shomadhan → RiceLeafBD | 0.823 |
| RiceLeafBD → BRRI | 0.659 |
| BRRI → RiceLeafBD | 0.821 |
| Dhan-Shomadhan → BRRI | 0.561 |
| BRRI → Dhan-Shomadhan | 0.512 |

*Quantitative source: `frozen_results_v2/dinov2_crossdataset.csv`.*

On the three unique in-dataset tasks, frozen DINOv2 linear probes averaged 0.775 macro-F1. The individual values were 0.936 on RiceLeafBD, 0.697 on Dhan-Shomadhan, and 0.694 on BRRI. The repeated rows for seeds 42, 7, and 2024 are identical, so they were de-duplicated by dataset when computing this mean rather than treated as independent training replications.

*Quantitative source: `frozen_results_v2/dinov2_indataset.csv`.*

![DINOv2 comparison](figures_v2/fig04_dinov2_comparison.png)

DINOv2 is the strongest comparative transfer reference in the archived tables, but the protocol does not justify a causal architecture claim. Its backbone was frozen, only a linear classifier was selected, and the representation came from large-scale self-supervised pretraining. The CNNs were end-to-end fine-tuned on the agricultural sources. The result demonstrates that this particular frozen representation transfers well on these tasks. It does not prove architecture independence, and it does not report DINOv2 fine-tuning.

### 5.6 AdaBN and label shift

AdaBN decreased macro-F1 by 0.055 on average over 18 matched seed-42 cells. Five cells improved and 13 did not. The Wilcoxon statistic was 47 with \(p=0.0987\), so there is no significant positive effect; the average direction is harmful. By model, MobileNetV2 averaged a small increase of 0.013 with 3 of 6 cells improving, EfficientNet-B0 averaged -0.060 with 2 of 6 improving, and ResNet50 averaged -0.119 with no improving cells.

| Model | Mean AdaBN delta | Improved cells |
|---|---:|---:|
| MobileNetV2 | +0.013 | 3/6 |
| EfficientNet-B0 | -0.060 | 2/6 |
| ResNet50 | -0.119 | 0/6 |
| All models | -0.055 | 5/18 |

*Quantitative sources: `frozen_results_v2/adabn_results.csv` and `frozen_results_v2/stats_tests.csv`.*

![AdaBN and label shift](figures_v2/fig05_adabn_labelshift.png)

The label-shift table shows why simple BN-statistic replacement is not a complete domain-adaptation model. Some source-target pairs have similar class priors, while others differ substantially, yet AdaBN effects vary by architecture even for the same pair. For example, the symmetric total-variation distance was 0.015 for the RiceLeafBD/Dhan shared classes and 0.395 for the RiceLeafBD/BRRI shared classes. These are properties of the training subsets and are not sufficient predictors of the observed delta.

*Quantitative source: `frozen_results_v2/adabn_labelshift.csv`.*

AdaBN's failure does not show that all test-time adaptation will fail. It shows that recalibrating BN moments on unlabeled target training images is not reliable for these checkpoints. The uniformly negative ResNet50 result is especially relevant because ResNet50 responded most strongly to train-time augmentation. The two methods alter different parts of the learning problem: augmentation changes the features learned from source images, whereas AdaBN changes running moments after those features have already been learned.

### 5.7 LODO, Grad-CAM, and operational profile

Across all 27 LODO runs, mean held-out macro-F1 was 0.358. Aggregated across models and seeds, held-out RiceLeafBD averaged 0.464, Dhan-Shomadhan 0.380, and BRRI 0.230. Model means were close: EfficientNet-B0 0.371, ResNet50 0.353, and MobileNetV2 0.350. This is a negative or mixed multi-source result rather than evidence that pooling sources solves domain shift.

| Held-out collection | Mean LODO macro-F1 |
|---|---:|
| RiceLeafBD | 0.464 |
| Dhan-Shomadhan | 0.380 |
| BRRI | 0.230 |

*Quantitative source: `frozen_results_v2/lodo_all_seeds.csv`.*

LODO should not be subtracted directly from a pairwise cell because its class spaces differ. Its practical message is nonetheless clear: access to two source collections did not guarantee strong performance on the third. BRRI remained particularly difficult as a held-out target.

The fixed-checkpoint background comparison followed the expected descriptive ordering. Macro-F1 was 0.854 on 29 Dhan white-background images, 0.705 on 22 Dhan field-background images, and 0.573 on 133 RiceLeafBD field images. Brown-spot F1 declined from 0.818 to 0.625 to 0.495 across those conditions. This is consistent with background/acquisition shift, although the cross-collection comparison changes multiple factors at once.

*Quantitative source: `frozen_results_v2/background_confound.csv`.*

The Grad-CAM quantitative test was negative. It contained 12 images: 6 correct and 6 incorrect. Mean border-attention enrichment was 0.875 for correct cases and 0.765 for incorrect cases, opposite to the simple hypothesis that errors would show more border enrichment. The Mann–Whitney statistic was 19 and \(p=0.937\). Eight of 12 maps had enrichment below one. With this sample and metric, Grad-CAM offers no quantitative support for the proposed border-attention mechanism.

| Grad-CAM group | \(n\) | Mean border enrichment |
|---|---:|---:|
| Correct | 6 | 0.875 |
| Incorrect | 6 | 0.765 |

*Quantitative source: `frozen_results_v2/gradcam_negative_summary.csv`.*

![Negative Grad-CAM result](figures_v2/fig06_gradcam_negative.png)

The operational profile provides context for deployment choices but was measured separately from accuracy. MobileNetV2 had 2.23 million parameters, 0.313 GFLOPs, mean CPU latency 18.6 ms, and 8.72 MB model size. EfficientNet-B0 had 4.01 million parameters, 0.398 GFLOPs, 27.4 ms latency, and 15.6 MB size. ResNet50 had 23.5 million parameters, 4.11 GFLOPs, 76.0 ms latency, and 90.0 MB size. These values describe the profiled environment and should not be generalized to a specific phone or edge accelerator.

*Quantitative source: `frozen_results_v2/deployment_profile.csv`.*

<!-- SECTION AUDIT: words=1992; unsourced quantitative claims=none -->

## 6. Discussion

### 6.1 What the benchmark establishes

The main result is not that the CNNs fail universally. Their within-collection scores show that they learn useful decision boundaries, especially on RiceLeafBD. The result is that those boundaries are not stable across independently collected datasets. The default transfer mean is much lower than the in-dataset mean, target difficulty is asymmetric, and the average generalization gap remains large. A random split would therefore overstate the evidence available for deployment across Bangladeshi sources.

Strong augmentation is the only tested CNN intervention with a significant positive paired result. Its gain appears across most cells rather than being driven exclusively by one direction. The ablation further indicates that geometric transformations are the strongest single bucket for ResNet50 at seed 42. This pattern is practically useful. When a development team cannot collect new domains immediately, aggressive training-time variation is a defensible first intervention.

The effect should still be described as partial. Strong augmentation does not eliminate domain dependence, and some cells worsen. The incomplete seed grid also increases uncertainty about architecture- and pair-specific rankings. A robust deployment claim would require new collections sampled prospectively, not only better performance on the current three.

The DINOv2 comparison changes the forward-looking priority. Frozen general-purpose features plus a linear probe substantially outperform the mean fine-tuned CNN transfer benchmark in the archived tasks. This suggests that broad self-supervised pretraining is worth testing rigorously for rice disease recognition. It does not tell us whether freezing, model family, pretraining data, objective, classifier regularization, or some interaction caused the difference. A controlled follow-up should version the extraction code and compare frozen and fine-tuned variants under identical seed and augmentation accounting.

### 6.2 Background and masking

Three pieces of evidence bear on background. First, a fixed Dhan-trained checkpoint performs best on Dhan white-background images, worse on Dhan field images, and worst on RiceLeafBD field images. Second, geometric augmentation is the strongest ablation bucket. Third, SAM foreground masking is directionally favorable. Taken together, these observations motivate a background/acquisition hypothesis.

They do not prove it. The white and field subsets can differ in lesion severity, framing, image quality, or class composition. Geometric augmentation changes more than background. SAM changes boundaries and can delete tissue. Most importantly, the quantitative Grad-CAM test does not support increased border attention among errors. The honest synthesis is therefore that acquisition context is associated with transfer performance and that background suppression may help, but the causal contribution of background has not been isolated.

SAM's \(p\)-value just above the conventional threshold deserves careful language. Calling the result “almost significant” would invite threshold-driven interpretation. The effect direction and magnitude justify replication, while the statistical result requires retaining the null as plausible. The protocol mismatch also prevents attribution of that direction to masking alone. A third seed, balanced seed matching against baseline, identical train transforms, and confidence intervals clustered by transfer cell would make the next analysis more informative.

HSV masking demonstrates that a cheap foreground heuristic is not automatically equivalent to foundation-model segmentation. Its seed-42 mean is below the SAM means, but the unequal seed scopes prevent a formal conclusion about superiority. Manual mask annotation should precede any claim that segmentation quality mediates classification transfer.

### 6.3 Why AdaBN and LODO did not solve transfer

AdaBN assumes that adjusting feature moments toward the target is beneficial. The negative mean and model-specific effects show that this assumption is not dependable here. Domain shift may be class-conditional, may involve missing discriminative features, or may interact with target label prevalence. Replacing moments can also disrupt features whose source statistics were part of a useful representation. The result is especially sobering for lightweight deployment adaptation: unlabeled target images alone do not make this particular method safe.

LODO attacks a different problem by increasing source diversity. Its mixed outcome shows that more datasets are not necessarily more useful domains. If the added source contains different label definitions, severe imbalance, or visual modes unrelated to the held-out target, pooled empirical risk minimization can dilute relevant evidence. Multi-source training also optimizes an average source loss, not worst-domain performance.

Neither negative result rules out the broader method family. Domain-balanced sampling, domain-specific heads, invariant feature objectives, explicit class-prior correction, entropy-based test-time adaptation, or source-free adaptation may behave differently. The contribution here is a credible baseline: future methods should beat strong augmentation and should demonstrate improvement over these negative simple baselines without changing the evaluation task.

### 6.4 Practical and scientific implications

For practitioners, evaluation design is the first recommendation. A model intended for farm or advisory use should be tested on an independently collected domain before deployment. A held-out random split is useful for development but insufficient for estimating external reliability. Reporting macro-F1 by target collection and class is preferable to a single pooled accuracy.

The second recommendation is to improve data diversity at training time. Strong augmentation is inexpensive and statistically supported in this study. The exact recipe should still be validated because transformations can destroy subtle pathology. Where possible, augmentation should be complemented by images intentionally sampled across cameras, seasons, farms, backgrounds, and symptom stages.

The third recommendation is not to deploy automatic masking or AdaBN as universally safe preprocessing. SAM is promising but uncertain, and AdaBN is harmful on average. Any target-time adaptation also raises operational questions: which unlabeled images are used, whether their prevalence is representative, and whether behavior changes silently after deployment.

Scientifically, the benchmark argues for separating three claims. “The classifier fits the dataset,” “the classifier transfers to another existing dataset,” and “the classifier will work in deployment” require increasingly strong evidence. This paper addresses the second claim for a limited set of collections. It does not establish the third.

<!-- SECTION AUDIT: words=942; unsourced quantitative claims=none -->

## 7. Limitations

The experiment has several limitations that bound every conclusion.

**Incomplete strong-augmentation replication.** Default transfer contains train seeds 42, 7, and 2024 for all 18 cells, but 12 of 18 strong cells lack seed 2024. Strong cell means therefore combine two- and three-seed estimates. The archived paired test is significant, yet effect stability in individual cells remains uncertain.

*Quantitative source: `frozen_results_v2/transfer_cell_mean_std.csv`.*

**Restricted masking seeds.** SAM masking was run only for seeds 42 and 2024. HSV masking was run only for seed 42. Neither arm has the same complete replication grid as default transfer, and HSV has no seed-variance estimate.

*Quantitative sources: `frozen_results_v2/crossdataset_matrix_masked_sam_leaf.csv`, `frozen_results_v2/crossdataset_matrix_masked_sam_leaf_seed2024.csv`, and `frozen_results_v2/crossdataset_matrix_masked_hsv_leaf.csv`.*

**Single-seed AdaBN.** AdaBN was evaluated only for seed-42 checkpoints. Its negative average is clear within those matched cells, but the small positive MobileNetV2 average could be seed-specific. Adaptation used target training images and therefore assumes access to a representative unlabeled target batch.

*Quantitative source: `frozen_results_v2/adabn_results.csv`.*

**Small Grad-CAM sample.** The quantitative Grad-CAM analysis contains 12 images. It can reject neither subtle background effects nor attention outside the chosen border statistic. Grad-CAM is a coarse localization method and should not be treated as a faithful causal decomposition.

*Quantitative source: `frozen_results_v2/gradcam_negative_summary.csv`.*

**Dataset-level confounding.** Background labels are available only for a representative Dhan-to-RiceLeafBD task. White-background, field-background, and independent collection conditions differ in more than background. A causal study would segment the same foreground and composite it onto controlled backgrounds, then score a fixed checkpoint.

**Shared-class restriction.** Pairwise tasks cover only classes shared by each dataset pair. They do not test open-set recognition, unseen diseases, or the complete label inventory of a deployment environment. LODO uses broader but different class sets, preventing direct cell-matched subtraction from pairwise results.

**Collection scope.** All three datasets concern Bangladeshi rice-leaf imagery. This is appropriate for the application question but narrow relative to global rice cultivation. Geographic, seasonal, cultivar, device, and extension-service shifts remain unmeasured.

**Architecture and training scope.** The CNN benchmark covers three ImageNet-pretrained architectures and standard supervised fine-tuning. It does not include vision transformers trained under the same protocol, adversarial domain adaptation, semi-supervised target learning, calibration, abstention, or open-set methods.

**DINOv2 procedural gap.** The DINOv2 CSVs describe frozen-feature linear-probe results, but executable extraction and probing code is absent. The identical rows under nominal seeds do not represent independent stochastic replications. The arm is therefore a strong archived comparison with weaker procedural reproducibility than the CNN experiments. It must not be described as DINOv2 fine-tuning or proof of architecture independence.

**Mask validation.** SAM and HSV quality files contain automatic geometry and proposal descriptors, not human-rated intersection-over-union or lesion-retention labels. A mask can receive a strong automatic score while excluding diagnostically relevant tissue. Any mechanism claim about foreground isolation remains provisional.

**Masked-baseline protocol mismatch.** The self-contained masked training runs include rotation and color jitter that are absent from the default raw loader. The frozen comparison consequently estimates a combined masked-input and training-transform change. It cannot identify a masking-only causal effect, even though tasks, splits, and architectures are matched.

**Offline evaluation.** CPU latency was measured in one profiling environment, and no on-device or prospective field deployment was conducted. Network latency, image capture guidance, user behavior, calibration drift, and clinical/agronomic consequences are outside the present evidence.

**Statistical multiplicity and task dependence.** Transfer cells share datasets and, within a source/model combination, may share learned inductive biases. The Wilcoxon tests treat paired cell deltas as analysis units but do not model a hierarchical population of future datasets. The \(p\)-values quantify evidence for these tasks; they are not universal probabilities of benefit.

**Frozen result granularity.** The v2 release supports aggregate metrics and selected per-image diagnostics, but not every possible reanalysis from raw prediction probabilities. Claims in this manuscript are intentionally limited to quantities that can be recomputed from the v2 CSVs.

<!-- SECTION AUDIT: words=635; unsourced quantitative claims=none -->

## 8. Conclusion

Cross-dataset evaluation changes the conclusion one would draw from these rice-leaf classifiers. The CNNs achieve useful within-collection performance, but their mean transfer macro-F1 is substantially lower and varies by target and direction. A model selected only from a random split would therefore carry unmeasured external-validity risk.

Strong training-time augmentation is the clearest positive intervention. The matched cell-level analysis is significant, most cells improve, and geometric transformations form the strongest tested ablation bucket. Even so, augmentation leaves a substantial residual gap and has incomplete third-seed coverage.

The remaining interventions refine rather than overturn that conclusion. SAM leaf masking is directionally favorable but does not meet the statistical threshold in the pooled two-seed analysis. HSV masking is seed-42-only. AdaBN is harmful on average, and LODO multi-source training is negative or mixed, especially when BRRI is held out. The Grad-CAM border test is negative and should prevent overclaiming a spatial-attention mechanism.

Frozen DINOv2 features with a linear probe provide a strong comparison and a promising direction for further work. They do not demonstrate architecture-independent transfer, and DINOv2 was not fine-tuned. A complete follow-up should restore executable code, balance seeds, and compare frozen and fine-tuned representations under the same transfer protocol.

The practical lesson is direct: report independent-domain performance, prefer augmentation before assuming simple adaptation will work, and preserve negative findings. The scientific lesson is equally direct: high in-dataset accuracy is evidence about a collection, not deployment. Robust rice-disease recognition requires evaluation and data collection designed around the shifts the system will actually encounter.

<!-- SECTION AUDIT: words=250; unsourced quantitative claims=none -->

## 9. References

Barbedo, J. G. A. (2018). Impact of dataset size and variety on the effectiveness of deep learning and transfer learning for plant disease classification. *Computers and Electronics in Agriculture, 153*, 46–53.

Ferentinos, K. P. (2018). Deep learning models for plant disease detection and diagnosis. *Computers and Electronics in Agriculture, 145*, 311–318.

Hasan, A., Layes, T. A., Afridi, A. S., Rifat, S. H., Nur, F. N., & Moon, N. N. (2025). A comprehensive dataset of rice leaf images for disease detection using machine learning. *Data in Brief, 62*, 111977. https://doi.org/10.1016/j.dib.2025.111977

Hossain, M. F., Abujar, S., Noori, S. R. H., & Hossain, S. A. (2021). Dhan-Shomadhan: A dataset of rice leaf disease classification for Bangladeshi local rice. *Mendeley Data*, V1. https://doi.org/10.17632/znsxdctwtt.1

Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., Xiao, T., Whitehead, S., Berg, A. C., Lo, W.-Y., Dollár, P., & Girshick, R. (2023). Segment Anything. *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 4015–4026.

Li, Y., Wang, N., Shi, J., Liu, J., & Hou, X. (2016). Revisiting batch normalization for practical domain adaptation. *arXiv preprint arXiv:1603.04779*.

Liu, B., & Wang, Y. (2021). Plant disease detection and classification using deep learning: A review. *IEEE Access, 9*, 56683–56698.

Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science, 7*, 1419.

Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., Assran, M., Ballas, N., Galuba, W., Howes, R., Huang, P.-Y., Li, S.-W., Misra, I., Rabbat, M., Sharma, V., Synnaeve, G., Xu, H., Jégou, H., Mairal, J., Labatut, P., Joulin, A., & Bojanowski, P. (2023). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research*.

Quinonero-Candela, J., Sugiyama, M., Schwaighofer, A., & Lawrence, N. D. (Eds.). (2009). *Dataset Shift in Machine Learning*. MIT Press.

Rimi, S. A., Chowdhury, M. J. U., Abdullah, R., Ahmed, I., Mim, M. A., & Rahman, M. S. (2025). RiceLeafBD: A real-field image dataset for rice leaf disease detection and classification in Bangladesh. *Mendeley Data*, V1. https://doi.org/10.17632/kx9rx8p2mz.1

Rust, F., Daoudi, K., Dutta, S., Dahringer, S., Le, V., Ijsselmuiden, J., & Krüger, A. (2020). Agriculture-Vision: A large aerial image database for agricultural pattern analysis. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops*, 57–66.

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision*, 618–626.

Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*, 60.

Too, E. C., Yujian, L., Njuki, S., & Yingchun, L. (2019). A comparative study of fine-tuning deep learning models for plant disease identification. *Computers and Electronics in Agriculture, 161*, 272–279.

Zhang, C., Han, D., Qiao, Y., Kim, J. U., Bae, S.-H., Lee, S., & Hong, C. S. (2023). Faster Segment Anything: Towards lightweight SAM for mobile applications. *arXiv preprint arXiv:2306.14289*.

Zhou, K., Liu, Z., Qiao, Y., Xiang, T., & Loy, C. C. (2022). Domain generalization: A survey. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 45*(4), 4396–4415.

<!-- SECTION AUDIT: words=529; unsourced quantitative claims=none -->

## 10. Appendices

### Appendix A. Dataset and transfer specification

The complete curated manifest contains the data fields needed to reconstruct dataset, class, and split summaries. To avoid silently changing the benchmark, downstream scripts should treat the manifest's mapped class and split fields as authoritative. Raw folder names should not be remapped ad hoc. In particular, misspellings documented by the project mapping are valid source labels only through their explicit canonical mapping, and ambiguous BRRI `Rice` content remains excluded.

The pairwise task list is:

- RiceLeafBD → Dhan-Shomadhan: brown spot and tungro;
- Dhan-Shomadhan → RiceLeafBD: brown spot and tungro;
- RiceLeafBD → BRRI: healthy and tungro;
- BRRI → RiceLeafBD: healthy and tungro;
- Dhan-Shomadhan → BRRI: rice blast, scald, and tungro; and
- BRRI → Dhan-Shomadhan: rice blast, scald, and tungro.

The target test-set sizes represented in transfer result files depend on the shared class set. They are not summed to estimate a number of unique images because the same target image may participate in multiple analyses or seeds. The in-dataset result table similarly repeats a dataset test set once per model. Counts are denominators for runs, not additional collected samples.

*Quantitative source: `frozen_results_v2/manifest.csv`.*

### Appendix B. Quantitative coverage matrix

| Experimental family | Models | Task units | Train seeds represented | Main coverage restriction |
|---|---|---|---|---|
| In-dataset CNN | 3 | 3 datasets | 42 | single seed |
| Default pairwise CNN | 3 | 6 directions | 42, 7, 2024 | complete |
| Strong pairwise CNN | 3 | 6 directions | 42, 7; partial 2024 | 12/18 cells lack 2024 |
| SAM masking | 3 | 6 directions | 42, 2024 | no seed 7 |
| HSV masking | 3 | 6 directions | 42 | single seed |
| LODO | 3 | 3 targets | 42, 7, 2024 | class sets differ by target |
| AdaBN | 3 | 6 directions | 42 | single seed |
| Ablation buckets | ResNet50 | 6 directions | 42 | one model and seed |
| DINOv2 linear probe | frozen representation | 3 datasets / 6 directions | repeated deterministic rows | no stochastic replication claim |
| Grad-CAM enrichment | ResNet50 | sampled target images | 42 checkpoint | \(n=12\) |

*Quantitative sources: `frozen_results_v2/indataset_results.csv`, `frozen_results_v2/transfer_cell_mean_std.csv`, `frozen_results_v2/crossdataset_matrix_masked_sam_leaf.csv`, `frozen_results_v2/crossdataset_matrix_masked_sam_leaf_seed2024.csv`, `frozen_results_v2/crossdataset_matrix_masked_hsv_leaf.csv`, `frozen_results_v2/lodo_all_seeds.csv`, `frozen_results_v2/adabn_results.csv`, `frozen_results_v2/augmentation_ablation.csv`, `frozen_results_v2/dinov2_indataset.csv`, `frozen_results_v2/dinov2_crossdataset.csv`, and `frozen_results_v2/gradcam_records.csv`.*

### Appendix C. Statistical estimands

The default condition mean of 0.445 and strong condition mean of 0.502 are averages of the cell means archived in the transfer summary. Their arithmetic difference is 0.057. The primary augmentation delta of 0.063 comes from the separately archived matched-seed paired analysis. These numbers differ because the strong grid has unequal seed coverage and the paired analysis uses matched observations before its documented aggregation. Both are valid for their estimands; substituting one for the other would be an error.

*Quantitative sources: `frozen_results_v2/transfer_cell_mean_std.csv` and `frozen_results_v2/stats_tests.csv`.*

For SAM, the archived summary treats the 36 model-task-seed pairs as paired rows. It reports a pooled directional mean improvement and a Wilcoxon test. Because observations from the same task under different seeds may be correlated, the result should be replicated with a complete grid and a hierarchical or cell-clustered analysis.

*Quantitative source: `frozen_results_v2/masked_summary_sam_leaf.csv`.*

For AdaBN, every adapted result is matched to evaluation of the same seed-42 checkpoint. This is the cleanest within-checkpoint intervention in the paper, but it has no train-seed replication. Statistical non-significance of a positive hypothesis does not change the descriptive fact that the mean delta is negative.

*Quantitative sources: `frozen_results_v2/adabn_results.csv` and `frozen_results_v2/stats_tests.csv`.*

### Appendix D. Reproducibility and availability

Code, notes, and result artifacts are archived at https://doi.org/10.5281/zenodo.21787018. Project development metadata are also available at https://github.com/ShishiMaru81/Research_CV. These links are availability metadata and were not used as sources for any metric in this manuscript.

All reported quantitative evidence comes from `frozen_results_v2/*.csv`. The figure references in the manuscript target:

- `paper/figures_v2/fig01_cross_transfer_heatmap.png`;
- `paper/figures_v2/fig02_augmentation_delta.png`;
- `paper/figures_v2/fig03_masking_comparison.png`;
- `paper/figures_v2/fig04_dinov2_comparison.png`;
- `paper/figures_v2/fig05_adabn_labelshift.png`; and
- `paper/figures_v2/fig06_gradcam_negative.png`.

The versioned CNN code supports model construction, training, evaluation, transfer, LODO, AdaBN, masking, and diagnostic workflows. The principal procedural gap is DINOv2: executable feature extraction and linear-probe code is absent even though result CSVs are frozen. Reproducing the exact DINOv2 arm therefore requires code restoration or an independently specified implementation.

### Appendix E. Recommended follow-up experiments

A causal background experiment should begin with a manually audited set of leaf masks. The same leaf foreground should be composited onto multiple backgrounds while lesion pixels, scale, and color are held fixed. A fixed checkpoint could then be evaluated on matched counterfactual images. This would address the current confounding between background, camera, framing, and collection identity.

The augmentation grid should be completed for seed 2024 before interpreting pair-specific regressions. Additional train seeds would permit a mixed-effects analysis with model, source, and target as structured factors. Reporting per-class deltas would show whether an aggregate gain reflects broad improvement or one shared disease.

The SAM experiment should add seed 7 and include manual mask-quality labels. A factorial design crossing original versus masked images with default versus strong augmentation would test whether masking and augmentation are complementary. The present study evaluates their overall effects in separate arms and cannot estimate their interaction.

The representation comparison should restore executable DINOv2 code, pin the exact backbone and preprocessing, and distinguish deterministic feature extraction from stochastic classifier training. Frozen and fine-tuned DINOv2 should be evaluated separately. The phrase “fine-tuned DINOv2” should be reserved for a protocol in which backbone parameters are actually updated; that did not occur here.

Finally, a prospective collection should sample images from farms, cameras, and seasons absent from all three source datasets. Predictions should be calibrated, and the system should be allowed to abstain. Such a study would move the evidence from cross-dataset generalization toward actual deployment validity.

<!-- SECTION AUDIT: words=927; unsourced quantitative claims=none -->
