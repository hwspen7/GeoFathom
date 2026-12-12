# DINOv3 building learning

The original HOT ONNX graph is an inference teacher, not a recoverable PyTorch checkpoint. This path trains a new DINOv3 ViT-S/16 feature-pyramid decoder from an operator-provided, licensed local Hugging Face `config.json` and `model.safetensors` (facebook/dinov3-vits16-pretrain-lvd1689m). It makes no implicit downloads and never loads arbitrary pickle. Install the optional `building-dino` dependencies; CUDA PyTorch is separate from ONNX Runtime. A random tiny CI fixture only tests software contracts, not pretrained accuracy.

Expand the original dataset using `tooling/building_extraction/prepare_building_study.py --train-per-city 36 --train-patches-per-scene 8 --evaluation-per-city 12 --preserve-evaluation OLD/dataset.json --output NEW`. Counts depend on the publisher's patch availability; validation/test byte identities must match. Training requires at least 100 chips from two or more cities and at least 12 independent source groups per city. This is still a limited domain-adaptation corpus; no claim of pretraining disjointness.

Run `python tooling/building_extraction/building_dino_train.py --dataset NEW/dataset.json --backbone LOCAL_BACKBONE --output NEW_RUN --device cuda --mode decoder --precision bf16 --teachers hotosm-dinov3s-buildings-fp32 whu-unetplusplus-efficientnet-b4`. Decoder mode freezes the encoder; lora mode adapts attention projections with a low-rank update and trains the pyramid. Compare both with independently named run directories. CPU teacher inference is the default to limit GPU contention; use --teacher-device cuda only on a separately validated host. Student AMP is BF16, losses/parameters and exported graph are FP32. The CUDA allocator cap excludes ORT and other processes. Every teacher cache uses training rows only; no validation teacher targets, no test optimizer or selection. Validation uses deterministic native crops and supervised multi-head loss. Training sampling is source-group balanced and bounded by within-group hardness, and favors shared-wall crops for half of random draws. No geometric resize or invented CRS.

Outputs contain a hashed ONNX graph, safetensors checkpoint, configuration and training report. LoRA merge and PyTorch/ONNX head parity must pass before publication. Installation under a fresh ID is optional; no existing model is overwritten. The new artifact is usable in the existing inference pipeline, not yet exposed as a resumable managed training job. The report is validation-loss evidence only: compare full-chip Pixel/Object/Boundary metrics against existing models, and independently verify CUDA numerical execution before considering promotion. Test rows are opened for integrity checks but not used in fitting or selection. Keep the independent test locked until the final candidate is frozen.

For a second-stage LoRA run, use the same dataset, backbone and tile size, and add `--mode lora --warm-start DECODER_RUN` with a fresh output directory. The preceding artifact's hashes, supervised split provenance and successful ONNX parity are verified before loading. The dense decoder uses explicit deterministic 2x bilinear arithmetic instead of CUDA interpolate backward. This does not guarantee identical numerical values across hardware/library versions.

## Full-chip comparison after training

Install each trained artifact under a unique model ID. Run `python tooling/building_extraction/building_learning_study.py --dataset NEW/dataset.json --baseline hotosm-dinov3s-buildings-fp32 whu-unetplusplus-efficientnet-b4 --candidates TRAINED_DECODER TRAINED_LORA --output NEW_SELECTION --device cuda` from the previously qualified inference environment. The earlier flip/50:50/.35/adaptive/6 baseline is fixed; the grid compares each new model alone or with WHU, and uses pixel and object75 noninferiority constraints plus balanced F1. It binds all model identities, code, data, device and the paired policy. A baseline win preserves the test split. If a new model wins, explicitly pass `--selection NEW_SELECTION/selection.json` with a new output to compare only the frozen candidate and baseline on test. No automatic promotion; independently run real GPU acceptance on new weights first.


## Review-first adaptation experiment

Start with the local inventory, without downloads, neural inference or
training:

```powershell
python tooling/building_extraction/building_adaptation.py inventory
```

This lists existing frozen manifests, source-group support and local ViT-S/16
backbone candidates. The inventory is metadata only. Choose a dataset with
at least 100 train chips, at least 12 source groups per training region, and
at least two training regions. Do not repurpose Urban48 validation/test or
change original split assignments to satisfy these counts. If the previous
PolyTopoBench study is insufficient, expand training chips using the pinned
preparation script above with `--preserve-evaluation`; pretraining overlap
is not established. Open Cities candidates require independent source-date
and completeness review; their conservative city groups cannot be counted
as multiple independent acquisitions.

```powershell
python tooling/building_extraction/building_adaptation.py audit --dataset DATASET --output data/adaptation-review
```

Review the numbered original RGB/reference overlay images and the blank
review fields. No scene is automatically approved. Report includes native
observation, complete building sizes and enclosed courtyards. Pixel-only
imagery retains its pixel-coordinate contract and nominal source GSD; it
cannot establish absolute geographic accuracy. If labels are rejected,
prepare a separately frozen reviewed corpus rather than editing source bytes.
The training plan requires actual courtyard examples in both development
splits, fully observed chips, verified review and the original trainer's
minimum support.

```powershell
python tooling/building_extraction/building_adaptation.py plan --dataset DATASET --backbone LOCAL_BACKBONE --review data/adaptation-review/review.json --audit data/adaptation-review/audit.json --output data/adaptation-plan.json
python tooling/building_extraction/building_adaptation.py train --plan data/adaptation-plan.json --output data/adaptation-runs --stage decoder --authorized
python tooling/building_extraction/building_adaptation.py train --plan data/adaptation-plan.json --output data/adaptation-runs --stage lora --authorized
```

Run plan and train in the DINO environment. The frozen plan binds data,
review, audit, backbone hashes, code and training options. Default: 256px
crops, BF16, 12 GiB PyTorch allocator cap, 12 epochs per stage, topology
weight .1. Decoder and LoRA are separate authorized stages; LoRA requires
an improved decoder validation loss. Complete matching runs are reused;
interrupted individual epochs are not resumable. Training does not install
or promote models automatically. The existing full-chip validation and
independent holdout procedures remain required; neither a loss improvement
nor a synthetic test proves real-world accuracy.


## Experimental robust supervision (unreviewed labels)

The original strict reviewed route remains available. For an explicitly
unqualified development experiment, bind the existing data audit and
the matching reference triage report:

```powershell
python tooling/building_extraction/building_adaptation.py plan --dataset data/building-training-expanded/dataset.json --backbone data/backbones/dinov3-vits16 --audit data/building-adaptation-review/audit.json --triage data/building-reference-triage.json --allow-unreviewed --output data/building-robust-plan.json
python tooling/building_extraction/building_adaptation.py train --plan data/building-robust-plan.json --output data/building-robust-runs --stage decoder --authorized
```

Triage is NOT a label-correctness classifier. All samples remain unreviewed.
Train-only flags set fixed weights (.85 unflagged, .75 weak/sparse evidence,
.65 shift sensitivity, .35 visual follow-up), and 0/1/2/3-pixel ignore bands
respectively. No inferred displacement, relabeling, source edits, or
automatic exclusion of entire scenes is applied. Ambiguous bands have
zero dense-head gradient; flagged scenes do not contribute to topology
supervision. These bands are conservative approximations, not exact masks
of erroneous buildings. Clean topology supervision uses complete instance
holes on the native grid and excludes crop-opened holes. Mixed BCE and
generalized CE, masked Dice/distance/consistency, local tolerant boundary
matching, persistent rare-instance mining, and confidence/agreement-gated
EMA consistency are opt-in under the robust policy. The EMA teacher sees
the same augmented image; it does not create labels for unknown pixels.

Validation continues with the original unweighted supervised loss, including
the same topology weight; test data is not used for fitting/selection.
This does not establish that the validation references are correct. Final
promotion still requires independently verified data and held-region metrics.

Re-run exactly the same train command after an interruption. The latest
two completed epoch checkpoints contain student/EMA weights, optimizer,
scheduler, best weights, history, mining scores, and NumPy/Torch random
states. The checkpoint identity binds the plan, source weights, data,
options, policy, warm start, Torch version and device. Loading uses
`weights_only=True` plus sealed byte digests. Checkpoints are written to
fresh directories before old epochs are removed. Mid-epoch work is repeated
and temporary training caches are rebuilt; completed epochs are retained.
Do not run two writers against the same output directory. Rebuilding
target caches is much cheaper than rerunning completed epochs, and no
external model inference is required for this route.

After the Decoder validation loss improves, run the same command with
`--stage lora`; the verified Decoder artifact is the warm start. The
installed inference models and existing Urban48 caches remain untouched.
No automatic installation or promotion.
