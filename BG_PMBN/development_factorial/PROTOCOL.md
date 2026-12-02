# Development BatchNorm factorial protocol

Frozen on 2 December 2026 before execution of the new development grid. This extends the earlier background × calibration-prior pilot with a crossed EMA initialization factor. The units, model and fitting inputs come from the existing pilot release. [Previous factorial](../pilot/PILOT_RESULTS.md) · [External initialization result](../external_confirmation/confirmation_ema/EXTERNAL_EMA_RESULTS.md) · [Machine-readable lock](protocol.json).

## Design

Use the pinned Week 12 BRRI seed-42 ResNet50 healthy/tungro checkpoint. Use all three sealed adaptation draws (101, 202, 303), their archived order, the adaptation donor bank, reviewed masks and the existing compositor. Each draw supplies four cells from white or field backgrounds and source-matched or shifted calibration proportions. Matched cells use 69 healthy and 27 tungro leaves. Shifted cells use 37 healthy and 59 tungro. Within each prior and draw, both backgrounds use the same ordered 96 foreground IDs. Within a draw, the two priors share 64 foregrounds and their union has 128. Fit both panel compositions at three batches of 32.

Compare reset and source-initialized EMA at momentum 0.1, separately at the first layer and all 53 layers. Reuse the same images and batch order across the two initializations. Reset starts at zero mean and unit variance. Source initialization starts at the checkpoint's saved statistics. The pooled and oracle controls replace first-layer moments. The oracle reweights true adaptation-label class-conditional moments to the archived source reference prior of 71.6469% healthy using the same panel as its pooled counterpart. The weighted sensitivity uses the identical 128-leaf union for both priors within each background and changes only the class weights used to pool the moments.

Mount only the archived pilot Fit input on Kaggle. Score the source-only checkpoint and all 84 registered fitted states on the same 85 natural development images (33 healthy, 52 tungro), with one photograph per screened group. Use the development labels for scoring. Calibration uses the preselected adaptation panels and the oracle sidecar for label-aware controls. Original fit and score locks, pilot test, external score and published artifacts stay outside this experiment.

## Endpoints

For each method compute the shifted-minus-matched macro-F1 change under field backgrounds minus the same change under white backgrounds. Average these effects across the three draws. The primary contrast subtracts the all-layer reset interaction from the all-layer source-initialized interaction. A change in the interaction under the two initializations indicates sensitivity to the estimator's starting state under this design.

Report interactions for all seven method variants. Secondary contrasts include the first-layer initialization change, oracle interaction minus pooled interaction, the initialization and oracle effects within each cell, and each adapted cell versus source-only. Report per-class recall and per-draw results. Use 10,000 paired class-stratified group bootstrap draws with seed 8142. Intervals condition on this one development cohort and the three fixed calibration draws. Treat secondary intervals as descriptive and unadjusted.

## Execution and readback

- Check the input index, checkpoint, adaptation/development membership and distinct roles. Use exact package hashes for the code and protocol in the notebook.
- Exercise the contrast signs and held-out input guard on CPU. Check real-model foreground and donor reuse and verify the paired EMA recurrence.
- Save every fitted patch before development inference. Verify that only the registered BN buffers change and all scoring states are frozen. Preserve predictions, buffers, one attempt log and the complete analysis.
- Reconstruct confusion matrices, macro-F1, per-class recall and the paired intervals from the saved logits. Compare shared legacy fits against the earlier pilot buffers and source-only predictions against the earlier development run. Append the run and comparisons to the experiment tracker.
