# Visual native building discovery

The earlier handcrafted quality selector improved Chicago F1 but lost high-IoU
recall and regressed on Massachusetts. This experiment does not alter the
previous selectors, model checkpoints, expert capture code, or historical
reports.

The shared **original pretrained DINOv3** grid is cached by source hash,
exact ROI, encoder identity and feature implementation. It is not the
failed native-instance checkpoint. Two independent lightweight trainable
heads consume this grid:

- A native-resolution RGB pyramid supervised on independent ground-truth
  instances: foreground, one connected interior seed, shared/exterior
  boundaries and relative interior distance. Tiny complete objects receive
  dedicated seed supervision. The watershed has no learned offset vectors.
- A mask-conditioned RGB crop network and inside/outside pooled pretrained
  context. An ordinal four-bin IoU target and within-reference ranking
  supervise candidate quality on the original native pixel grid. There is
  no hand-set expert reliability or geometric proposal expansion.

Default pilot: 48 geographically balanced training chips, 2 aligned native
crops and at most 96 cached proposals per chip, one epoch. It requires local
CUDA and the original pretrained DINO weights, not new model downloads or
expert recapture. The shared visual token cache survives failed pilots.
An actual accuracy improvement is not assumed. The bounded pilot may be too
small to learn a useful head; do not start a full sweep without examining
the report.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/Building-Visual.ps1
```

The prior SAM3 and trained network counts must reproduce on Chicago. A
predeclared policy is accepted only if it exceeds the strongest prior
F1@75, does not reduce F1@50, and preserves recall@75 relative to that
comparator. Independent discovery is separately evaluated, including its
incremental candidate oracle. Protected additions cannot replace an
incumbent instance. If no policy passes, the script writes the validation
report and stops before Massachusetts. Optional -DiagnoseFrozen measures
the independent discovery on Massachusetts without accepting a failed policy.
The previously evaluated Massachusetts ROIs remain development evidence,
not a fresh independent test. All outputs remain unqualified and unpromoted.

No complete roof/ground correction is inferred from single imagery. Actual
new geographic training data, verified labels and an untouched test set are
still necessary for independent qualification.

Admission also requires a positive incremental native IoU@75 candidate oracle for any independent-discovery or protected-addition policy. Reports include explicitly pixel-unit size strata and actual domain coverage. Appearance augmentation does not alter reference geometry. Frozen pretrained feature cache identity is isolated from unrelated downstream head edits.
