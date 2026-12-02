# Experiment plan

## Questions and primary comparisons

- **H1 · Background sensitivity.** Compare the frozen checkpoint's change in class decision, true-class logit margin and macro-F1 across views of the same leaf. Use a sham composite to estimate editing artifacts.
- **H2 · AdaBN interaction.** Test whether the adaptation class prior affects AdaBN differently under white versus field backgrounds. Hold the scoring population fixed. Compare legacy exponential-moving-average AdaBN with exact pooled target moments.
- **H3 · Mechanism.** With identical adaptation images and moment estimators, compare target marginal moments with adaptation-label class-conditional moments mixed at the source prior. Test whether this oracle recovers performance under prior mismatch and measure minority-class recall.
- **H4 · Practical method.** On unseen natural images, compare BG-PMBN with the strongest fixed-parameter baseline selected on development, and with confidence-only prior-matched moments at matched pseudo-label coverage. These comparisons test the combined method and the value of background-consistency screening.

Let $F(m,b,p)$ be macro-F1 on the fixed score cohort after fitting method $m$ under adaptation background $b$ and prior $p$. Report each cell and the difference in differences

$$
I_m =
[F(m,\mathrm{field},\mathrm{shifted}) - F(m,\mathrm{field},\mathrm{matched})]
-[F(m,\mathrm{white},\mathrm{shifted}) - F(m,\mathrm{white},\mathrm{matched})].
$$

Use $I_{\mathrm{pooled\ AdaBN}}$ as the mechanistic interaction and $I_{\mathrm{oracle}}-I_{\mathrm{pooled\ AdaBN}}$ as the oracle interaction contrast. Report the oracle-minus-marginal effect in all four cells. A movement toward zero with an oracle gain under shift supports the proposed mechanism in the edited-image experiment. The sign and magnitude are empirical.

## E00 · Data and checkpoint lineage

1. Freeze a derived manifest with immutable image IDs, raw and decoded SHA-256, capture/plant/group IDs where available, duplicate reason, raw and adjudicated labels, domain, background tag, split role, release version and license. Cluster across all three collections and later against external data. Review pHash and embedding candidates blind to model outputs. Quarantine conflicting or ambiguous groups when label review cannot resolve them. Check exact copies, crops, mirrors, recompressions and capture bursts. Report counts by class and group.
2. Build grouped source-train/source-validation/source-test, target-adaptation/target-development/target-test and background-donor partitions. Keep duplicate/acquisition components intact. Reserve donor crops or images before composing. Set a minimum group count per class, verify group and image-hash disjointness across roles and collections, and record split assignments and manifest SHA-256. Retain the legacy manifest for historical replay.
3. Trace exposure to the original source training and checkpoint-selection images for every reused checkpoint. Exclude exposed groups from the new scoring pools, including cross-collection matches. Quarantine groups shared with adaptation or development. Use undocumented weights for pipeline smoke tests. If no viable confirmatory split is possible with recoverable weights, train a separately versioned source checkpoint on Kaggle after the curation and budget decision. That would be benchmark preparation. BG-PMBN itself uses fixed model parameters.
4. Have a curator produce an opaque-ID, label-redacted adaptation package, a separate oracle-label sidecar and a separately mounted scorer package. Strip class names from fit paths and IDs. Oracle quotas and a shared-class eligible pool can use labels at curation time as declared design inputs. Give all practical methods the same closed-set adaptation pool for a task. Permit source-validation labels for methods that require source calibration summaries.

## E01 · Kaggle preflight

Run CPU smoke checks on synthetic tensors, then make a small forward-only Kaggle run on development inputs. Verify unchanged parameters and non-BN buffers, finite variances, zero-blend source equivalence, analytic mixture moments, invariance to batch order/partition for the pooled estimator within precision, and fallback on absent classes. Assert no score IDs or paths are available during fit. Verify class-map, image/foreground/donor identity, checkpoint SHA and declared group counts before expensive batches.

Record code version, configuration SHA, exact environment, accelerator, precision, manifests, checkpoint identity, layer scope, sample supports, order, batch size and every random seed. Lock the legacy EMA comparator's order and final-batch handling within matched comparisons. Reset every arm to the same source checkpoint.

## E02 · Background manipulation

- Store lossless binary masks aligned to EXIF-oriented originals. Reuse MobileSAM for initial masks. Compare HSV or independent human masks and review lesion retention, including near leaf margins. Audit each disease class, domain and foreground-area stratum blind to model outputs. Freeze quality rules and log rejected masks, reasons and coverage by class/domain. The historical zeroed JPEGs can help locate candidates.
- Create raw, sham (same background reconstructed through the compositor), white and field views from each accepted leaf. Draw field patches and white backgrounds from a versioned donor bank screened for lesions, foreground foliage and identifying text. Randomize donor assignment independent of class and balance reuse within each block. Use separate, group-disjoint donor pools for development, calibration and paired evaluation. Preserve foreground placement and pixel values within the protected interior. Keep edge treatment, geometry, encoding and resizing identical across edited views.
- Store foreground, mask and donor IDs for every composite, with one group ID covering the original and all its variants. Test foreground and lesion preservation before scoring. Include neutral-background/leaf-only and background-only controls. Compare raw with sham, report paired prediction flips and logit changes, and record mask failures. A material sham effect or contradictory results across mask sources weakens the background interpretation.

## E03–E04 · Controlled priors and oracle AdaBN

Use seed-42 ResNet50 from the Week 12 BRRI → RiceLeafBD checkpoint family for the pilot. Screen healthy and tungro groups before calculating class quotas. Archived healthy train prevalence is 0.716 at source and 0.322 at target. Use source-matched and target-like proportions recomputed from the eligible training populations. Start at 96 unique adaptation leaf groups per cell and three fixed sampling/donor seeds (101, 202, 303). Use 64 in every cell if the predeclared 96-group design is infeasible. If support is still inadequate, log the design as infeasible. These are planning defaults.

| Adaptation class prior | White | Field |
|---|---|---|
| Source-matched | Matched-prior group draw | Same matched-prior group draw |
| Shifted | Shifted-prior group draw | Same shifted-prior group draw |

Hold adaptation size and donor assignment policy fixed. Share foreground IDs across the two backgrounds within each prior row. Use common seeded per-class rankings across prior levels and sample leaf groups without replacement. For the prior-only control, hold the identical **raw** leaf support and vary class weights in the pooled estimator. Repeat the weighted comparison within both background levels on the same leaf support in all four cells to assess sensitivity to which foregrounds the quota sampler selected. Add uniform and reversed or stronger skew when all classes have support. Record realized class counts, priors, rejection rates and group IDs for every draw.

For a secondary background-shortcut probe, use a fixed balanced healthy/tungro leaf cohort and hold the overall white/field mixture fixed. Change which label is more associated with field backgrounds, for example 80% field for healthy and 20% for tungro, then reverse those assignments. This probes changing class–background association separately from changing the marginal class prior.

Score source-only, legacy EMA AdaBN, exact pooled marginal AdaBN and oracle source-prior matched pooled moments. Keep the legacy all-BN replay as an archival reference. For an estimator comparison, also run an EMA update restricted to the first BN layer so it shares the primary pooled moment scope. Use identical IDs, layer scope and forward mode for the pooled marginal and oracle arms. The oracle uses true adaptation labels only to estimate conditional moments. Fit arms first on development and lock them before scoring. Use the natural target cohort for the main endpoint and score paired background views as a prespecified sensitivity endpoint.

Measure first-BN class-conditional feature means and second moments across the four conditions and normalize drift relative to the source buffers. Record early-layer drift as a secondary diagnostic. Compare legacy EMA across fixed alternative batch orders on development to quantify sensitivity to the estimator. Interpret the interaction as an effect of the specified synthetic edits and prior assignments. Evaluate transfer to unedited images independently.

## E05–E06 · Background-guided prior-matched BatchNorm

### Pseudo-label assessment

Run a single frozen source checkpoint in eval mode on the raw image and two accepted background views. Average their posteriors to form a soft pseudo-label. Accept a sample if the top class agrees on all views, the averaged posterior for that class is at least 0.80 and the largest Jensen–Shannon divergence between any view and the averaged posterior is at most 0.05 nats. Tune these proposed defaults on source validation with synthetic backgrounds if needed and lock them before target scoring.

Compare with raw confidence-only on the same mask-eligible pool at matched predicted-class coverage, random selection at matched coverage, and consistency across ordinary non-background views. On a reserved labeled development audit subset measure accepted per-class precision, recall, coverage, pseudo-label confusion and class balance. Keep these labels outside the unlabeled fitting job. Stable predictions can be wrong. Record selection bias by class, lesion size, domain and foreground area.

### Moment estimator

For the input $z_i$ to a registered BN layer, compute the per-image, per-channel spatial mean $u_i=\operatorname{mean}_{h,w}z_i$ and second raw moment $q_i=\operatorname{mean}_{h,w}z_i^2$. Use the **raw** adaptation image for moment extraction and the edited views for pseudo-label assessment. Let $a_{ic}=r_i\hat p_i(c)$ where $r_i$ indicates acceptance and $\hat p_i$ is the soft pseudo-label. In oracle controls use the one-hot true adaptation label.

$$
\mu_c=\frac{\sum_i a_{ic}u_i}{\sum_i a_{ic}},\quad
Q_c=\frac{\sum_i a_{ic}q_i}{\sum_i a_{ic}},\quad
\mu_*=\sum_c\pi_{\mathrm{ref},c}\mu_c,\quad
Q_*=\sum_c\pi_{\mathrm{ref},c}Q_c .
$$

Use the checkpoint's empirical source training input prior as $\pi_{\mathrm{ref}}$. Document the source sample stream. Class-weighted loss changes the decision rule while BN sees the sampled inputs. Use uniform and adaptation marginal priors in named controls. Variance $v_*=Q_*-\mu_*^2$ includes dispersion between class means.

Use conservative mixing with stored source buffers $(\mu_s,v_s)$, target weight $\alpha=0.25$ initially, and a variance floor:

$$
\mu_\alpha=(1-\alpha)\mu_s+\alpha\mu_*,\qquad
v_\alpha=\max\{\epsilon,\ (1-\alpha)(v_s+\mu_s^2)+\alpha Q_*-\mu_\alpha^2\}.
$$

Accumulate in high precision and preserve source tensors exactly at zero blend. Calculate per-class effective group counts $(\sum_g a_{gc})^2/\sum_g a_{gc}^2$ with group weights formed by summing image weights within each group. Require at least 10 effective groups and at least 10 accepted argmax groups per reference class as the starting gate. Revert to source buffers and record the fallback when class support or moment validity fails. Evaluate $\alpha\in\{0,0.25,0.5,1\}$ on development and lock one for confirmation.

Start at the first BN layer, where upstream computations are identical across estimators. Compare an early-stage scope, all layers collected in source eval mode, and a staged pass that re-estimates downstream inputs after upstream buffers are frozen. A one-pass collection under source buffers is an approximation for downstream activations of the adapted model. Predeclare the stage budget and report cost. Keep convolution, classifier, BN affine parameters and all other trainable tensors fixed.

## E06–E08 · Comparators and ablations

| Arm | Fit inputs and interpretation |
|---|---|
| Frozen source-only | Same checkpoint and score set. Provides a reference and negative-transfer counts. |
| Legacy EMA and exact pooled marginal AdaBN | Same unlabeled adaptation images. Measures the effect of exponential batch updates versus pooled target moments. |
| Source–target shrinkage | Same pooled marginal moments, layers and blend as the BG-PMBN comparison. Tests shrinkage without prior matching. [Schneider et al.](https://proceedings.neurips.cc/paper/2020/hash/85690f81aadc1749175c187784afc9ee-Abstract.html), [TTN](https://arxiv.org/abs/2302.05155) |
| Class-balanced BN | Use ordinary confidence pseudo-labels and uniform moment mixing. This fixed-parameter control takes inspiration from the balanced-normalization component of TRIBE. The published TRIBE also performs trained adaptation. [TRIBE](https://arxiv.org/html/2309.14949v2) |
| Prior correction of logits | Fit BBSE or calibrated MLLS on unlabeled adaptation predictions and source-validation summaries. Adjust posteriors with the fitted target-to-source prior ratio. Record source calibration, confusion-matrix conditioning, estimated priors and failures under class-conditional shift. [BBSE](https://proceedings.mlr.press/v80/lipton18a.html), [MLLS](https://papers.neurips.cc/paper_files/paper/2020/hash/219e052492f4008818b8adb6366c7ed6-Abstract.html) |
| BG-PMBN and component controls | Compare prior matching alone, consistency alone, confidence-only prior matching, hard versus soft labels, uniform versus source prior, blend removed, and the label-informed oracle. Match data, layers and calibration passes when isolating a component. |
| Further established comparators | Test channel-selective BN if the required source summaries are available. TENT may be run as an optional parameter-updating comparator on target adaptation only. Document deviations from their published online protocols and qualify comparisons when access or compute differ. [Channel-selective normalization](https://proceedings.mlr.press/v274/vianna25a.html), [TENT](https://openreview.net/pdf?id=uXl3bZLkr3c) |

If compute permits, test TTLSA in the controlled setup where nuisance-group labels are available for source fitting and calibration. Give it the same target adaptation budget. Report when the additional source nuisance-label supervision is available. [TTLSA](https://proceedings.neurips.cc/paper_files/paper/2023/hash/4b0c1645f3d6a1730931e65ecbf91ac3-Abstract-Conference.html).

Record forwards per original including views, segmentation overhead, optimizer steps where applicable, runtime, peak memory, eligible and accepted counts, fallbacks and checkpoint lineage. Compare all methods on identical score IDs.

## E07 and E10 · Scoring, statistics and reporting

1. Freeze the candidate method and contrast definitions on development. Score natural target test in a separate Kaggle notebook with locked snapshots and score data. The fit job cannot read score files. Assert that BN buffers and parameters stay fixed throughout scoring. Save logits or probabilities, labels, group IDs, predicted class, condition and run hashes per image.
2. Report fixed-class macro-F1 as primary. Also report balanced accuracy, per-class precision/recall/F1, worst-class recall, confusion, accuracy, NLL or Brier score, source-retention loss and negative-transfer counts. Hold scoring prevalence and IDs fixed in class-prior experiments. A planned balanced-score sensitivity uses its own fixed cohort. Macro-F1 remains sensitive to prevalence through precision.
3. Use paired group-bootstrap effect intervals with 10,000 resamples and identical group draws across methods and factorial cells. Use class-stratified group draws where adjudicated group labels permit. Resample by duplicate/acquisition group, not by view, seed-row or reused model-direction cell. For an internal pooled summary resample within target domain and apply the draws to all arms sharing its images. Treat donor blocks and calibration draws as repeated interventions and report variation across them and training seeds. With few datasets, interpret inference as conditional on the sampled collections.
4. Register the mechanistic and practical contrast families and two-sided 95% intervals. If using formal tests, use paired group-level randomization where justified by the design and Holm correction within each declared family. Use 0.02 macro-F1 as the proposed smallest practically relevant gain, with rationale and final selection locked before scoring. Use development estimates of group support, paired discordance and variation across draws to plan confirmation precision. The pilot sample count is a feasibility budget. Show all contrasts, negative effects, failures, exclusions and inconclusive intervals.
5. Budget for six directions and three architectures before making broad claims. Aim for three recoverable source training seeds (42, 7, 2024) and independent calibration/donor seeds. Fix any smaller complete grid in advance and report absent cells. Keep checkpoint families traceable and evaluate comparators within the same family.

## E09 · Independent external evaluation

Primary candidate is **RiceLeafDiseaseBD v3** (DOI 10.17632/86s4jzj2m4.3), a separate smartphone release with healthy, blast, brown spot, leaf smut, tungro and sheath blight. Begin with healthy/tungro and brown spot/tungro to match available binary checkpoints. The scald-containing ternary head needs a compatible collection. Confirm folder labels against the annotation protocol and define a blinded rule for ambiguous or multiple diagnoses. Group all crops of an image and all images from a known capture unit. [External v3 release](https://data.mendeley.com/datasets/86s4jzj2m4/3).

Before admission, verify license, file version, original image provenance, capture geography and dates. Check exact and reviewed near duplicates against every internal source, calibration, development, test and donor group. Use site/time-disjoint partitions when metadata supports them. If independence or class support cannot be established, log the failure and use a preregistered compatible fallback. The field collection with DOI 10.17632/sjkptpgv79.1 is a candidate for healthy/tungro subject to the same checks. Treat narrow brown spot as a distinct label. [Alternative release](https://data.mendeley.com/datasets/sjkptpgv79/1).

Reserve an external score cohort and a group-disjoint unlabeled calibration cohort before model access. Lock thresholds, layer scope and checkpoint selection on domestic development. On the same external score IDs compare source-only, standard adaptations on external calibration, and BG-PMBN with that calibration. Also score the domestic adapted checkpoint zero-shot on the same IDs to distinguish portability from external calibration. Log class supports, group counts, failures, negative transfers and paired intervals. One admitted collection supports a bounded external replication claim.
