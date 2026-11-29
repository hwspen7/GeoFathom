# Native-instance development path

The previous four-model ROI experiment had only 7/50 reference instances
reachable at IoU 0.75, irrespective of additional heuristic proposals.
This is a separate, deliberately unqualified research path, not a replacement
of the existing three-head deployed ONNX contract.

The DINO feature pyramid exposes its full-resolution decoder features without
changing the legacy forward contract. A new seven-channel identity branch
learns centers, native-pixel offsets, courtyard background, discrete corner
turns and two directional affinities. Independent instance labels provide the
supervision. Crop-opened objects are excluded from center/offset supervision.
The initial decoder uses center votes, connected identity fragments and hole
evidence. Affinity/corner predictions are auxiliary and are not yet used for
graph-cut or continuous vector fitting. Native candidates can be passed to
the existing candidate-pool oracle through native_candidates; the existing
four-model CLI is not automatically changed.

Run from the DINO environment, using the expanded region-disjoint training
dataset and the licensed local ViT-S/16 weights:

```powershell
python scripts/building_native_experiment.py audit --dataset data/building-training-expanded/dataset.json --output data/native-instance-audit-v1
python scripts/building_native_experiment.py train --dataset data/building-training-expanded/dataset.json --backbone data/backbones/dinov3-vits16 --output data/native-instance-run-v1 --device cuda --authorized
python scripts/building_native_experiment.py validate --dataset data/building-training-expanded/dataset.json --backbone data/backbones/dinov3-vits16 --checkpoint data/native-instance-run-v1 --output data/native-instance-validation-v1 --device cuda --authorized
```

The experiment rejects silently missing CUDA, grid mismatch, invalid RGB and
insufficient independent training groups. It selects by full-chip complete
Object F1@75 on validation rather than dense loss alone. It saves merged
safetensors in a new directory. No held-out test is evaluated, no model is
installed or promoted, no old inference cache is modified. CUDA hardware
profiling, exact external-model cache/coordinate auditing, human reference
review, ONNX parity, calibrated four-model fusion, continuous vector
reconstruction and independent held-region acceptance are still required.
Synthetic tests exercise target generation, gradients and touching-instance
separation; they cannot establish pretrained performance.
