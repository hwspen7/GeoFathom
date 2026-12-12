# Scientific atlas execution performance

Supplemental atlas export supports bounded spawn-based CPU parallelism, a
transactional verified local SQLite figure cache, and per-figure checkpoint
recovery. A single parent owns publication writes and evidence manifests.
The worker count is capped by logical CPU count and available host memory
using a conservative 2 GiB admission estimate per worker (not a hard OS
memory limit). At most one image pair per worker is in flight. Existing
source archives are fully verified on every invocation.

```powershell
python -m tooling.research_atlas_export --input build/study/research.zip --output build/study-atlas --profile all --unique-recipes --max-output-gib 8 --workers 4 --cache-dir build/atlas-cache
```

Resume with the identical command plus `--resume`. A sibling
`study-atlas.checkpoint` directory stores atomic receipt journals. The
source archive digest, actual source code, dependency versions, font,
renderer profile, export selection and numerical backend must match.
The output budget and admitted worker count can change. Completed pairs
are hash-checked and reused. Missing or corrupt checkpoint evidence is
reported rather than trusted. A fresh export to a different directory
may reuse the same cache if scientific and renderer identities match.
The cache budget caps logical stored payload, not SQLite WAL overhead.
No existing source imagery is deleted.

CPU remains the default numerical backend. An explicit
`--numeric-backend cuda --workers 1` request enables FP64 CUDA reductions
for the 24 directional spatial semivariance recipes. Other figure
calculations and Matplotlib PNG/SVG drawing remain CPU-based. No CUDA
request silently falls back. Real hardware parity and speed must be
measured; GPU acceleration is not claimed for all recipes. GPU runtime
availability depends on the local Numba/CUDA installation.

Full geographic studies accept `--atlas-workers`, `--atlas-cache-dir`,
and `--atlas-numeric-backend`. Resume operates on the standalone
supplemental exporter, not the upstream scientific acquisition or
professional-map generator. Reports distinguish cache hits, resumed
figures, actual rendering attempts and selected worker count.


An exclusive OS file lease rejects concurrent writers to the same output.
Resume may increase but cannot reduce the recorded byte budget. Corrupt
completed receipts fail closed; incomplete pairs without a receipt are
replayed. Unknown output files prevent manifest finalization. Prefetched
work beyond a budget stop is reported separately from accepted figures.
Run the actual-device qualification with:

```powershell
python -m tooling.qualify_atlas_cuda --side 1024 --repeats 3 --output build/atlas-cuda-qualification.json
```

This reports FP64 numerical parity, cold and warm timings including host
transfers, and measured speedup (which can be less than one). It fails
if CUDA is absent or simulated. The CPU backend is still the recommended
default until the target GPU workload is measured.


For measured end-to-end CPU performance on an actual archive, run:

```powershell
python -m tooling.benchmark_atlas_export --input build/study/research.zip --output build/atlas-performance --workers 4
```

It performs serial, parallel, persistent cache and resume runs on a
bounded selection of actual supporting scientific results. All receipts
must match and every output checksum is verified. Cache and resume must
submit zero completed recipes again. Wall time includes source archive
validation and publication writes. No acceleration factor is assumed.
