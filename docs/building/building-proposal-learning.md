# Building proposal learning

The Massachusetts nine-scene suite is development evaluation only. Do not
fit a threshold or correction model on it. The existing 14%, 40%, and 46%
Oracle Recall@75 reports are immutable; the new score reports actual
whole-object output alongside the candidate oracle.

1. Capture real model proposals on the frozen independent expanded dataset
   (training and validation only). Run each expert in its existing compatible
   GPU environment. The capture is resumable and contains no reference masks.
2. Train with complete individual targets, stratified real hard negatives,
   a proposal-conditioned residual mask and direct IoU75 classification.
   Choose the score threshold on the independent validation regions.
3. Capture the evaluation experts using the same checkpoint, source revision,
   implementation, grid and scales in a **new** workspace. Existing historical
   receipts remain available but are not interchangeable with new captures.
4. Run the frozen nine-scene score with --proposal-checkpoint. The report
   includes old_selected, all_experts_evidence (uncalibrated comparator),
   learned_raw and learned_experts, and the additive learned oracle.
   Only expert families with matching training captures enter learned selection.

This is an experimental research path. It does not modify the deployed
inference pipeline, claim roof/ground correspondence, or promote a checkpoint.
No external model weights, data or extra runtime installations are required
for the already working SAM3, HiSup and PolyWorld experiments.
