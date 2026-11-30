# Focused native instance quality experiment

The earlier frozen development report showed that unrestricted fusion lost
accuracy. This route does not run the old expensive cascade or overwrite
any cache or trained checkpoint.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/Building-Selection.ps1
```

It reads only completed SAM3/HiSup/PolyWorld capture receipts and the previous
frozen report. The default 96 training chips are drawn round-robin across
regions and acquisition groups. This is a bounded CPU quality-head fit, not
new GPU expert inference or neural-network training. Native feature cache is
resumable by passing the same -Destination. Only the training split is used
for fitting; Chicago selects one policy from a predeclared small grid and
Massachusetts evaluates that exact policy unchanged. Both are development
data, not independent test qualification. Neither a failed nor successful
candidate is automatically promoted.

Candidate generation uses only stable same-family multiview median masks,
with one bounded alternative per local identity. Quality features explicitly
distinguish view consistency, cross-family overlap, native mask geometry and
image contrast. Minor overlap recovery protects incumbent instances, preserves
topology and trims at most 3% from a newly admitted candidate. Compare raw
and median candidate oracles separately; never treat an oracle as achieved
accuracy.

The new quality model is limited to its exact three source families. Legacy
Pix2Poly/SAMPolyBuild/UniBuild masks remain in the original candidate-ceiling
comparison but do not receive out-of-domain trained quality scores.

`-UseNative` additionally measures the prior DINO checkpoint on its already
cached native fields. `-CaptureNative` explicitly permits missing native fields
to be inferred only on the nine frozen scenes, not the training dataset.
The DINO candidates are separately evaluated and their incremental oracle
measured; they are not blindly merged into final selection. Missing raw
legacy candidates and unavailable weights remain actual upstream limits.


The validation report also includes a label-assisted feasible diagnostic
using the existing candidate pool. This is offline analysis only and shows
one actually packable high-IoU solution; it is not the relaxed oracle upper
bound or a prediction from the trained selector. The previous diagnostic
SAM3 counts must reproduce exactly. Strict and minor-overlap policies reuse
one conflict optimization per threshold.
