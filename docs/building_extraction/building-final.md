# Final building extraction configuration

Stop experimental training. Keep the existing pretrained Pix2Poly,
SAMPolyBuild and UniBuild models and the historical vector consensus recipe
(SAMPolyBuild primary, Pix2Poly secondary, UniBuild support, agreement 0.5,
support 0.5). The final local AOI entrypoint writes this output at its root
and a separate conservative corroboration result. It does not change the
existing Fast/Precision/Research UI or promote an experimental model.

```powershell
powershell -ExecutionPolicy Bypass -File tooling/building_extraction/Building-Final.ps1 -Source "path/to/rgb.tif" -Work "data/building-final-work" -Output "data/building-final-result" -Authorized
```

The source must be an actual georeferenced uint8 RGB GeoTIFF. Use a separate
work directory per source. Completed legacy AOI predictions and SAM3 tile
receipts are reused if their identities match. Existing weights, training
caches and historical reports are untouched. No training or download occurs.
The legacy SAMPolyBuild path retains its 128-window limit.

Optional: add `-SAM3 -LearnedRaw` with a fresh output directory. This runs the
existing pinned SAM3 runtime with three native-scale views if the verified
cache is missing, and reuses the exact trained proposal checkpoint. The
specialist is limited to 1,048,576 source pixels. It exports independent
SAM3 and SAM3-only Learned Raw predictions, plus disjoint semantically
supported additions in separate directories. The default consensus does
not change. The trained quality head is used on raw geometry only, not
learned boundary modifications. No arbitrary AOI is claimed to be an
independent evaluation split. No four-model accuracy improvement is claimed.

Historical validation metrics are not an accuracy guarantee for new imagery,
and the AOI mosaic uses the established local inference path rather than
reproducing the historical chip experiment byte for byte. A local end-to-end
inference smoke test is still needed before release; no new precision campaign
is required. Failed experimental branches are archived.
