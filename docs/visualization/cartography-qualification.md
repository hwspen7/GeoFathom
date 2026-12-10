# Cartography qualification

Use the maintained entry point rather than inline audit scripts:

```powershell
python -m scripts.qualify_cartography --input build/study/research.zip --output build/cartography-qualification --native-library build/native/Release/geofathom_native.dll --workers 8 --cache-dir build/atlas-cache
```

The output directory must be new. The qualification records registry
membership, exact renderer coverage, verified geographic publication and
real-tool coverage as separate results. To make complete real-tool
coverage mandatory, add `--require-full-real-coverage`. Incomplete
real-tool coverage is not a complete scientific qualification.

Existing collections can be audited without rendering:

```powershell
python -m scripts.qualify_real_tool_coverage --input build/study/research.zip --output build/real-tool-coverage.json --audit-only
```

The audit validates the archive and matches historical PASS attempt
identities to verified completed sections. Added tools remain unexecuted;
missing evidence is reported rather than promoted. Archive evidence
does not establish current-build execution or independent field accuracy.

The CPU cartography gate exercises both reference and native CPU paths.
Physical CUDA tests remain in tests/visualization/test_atlas_cuda_hardware.py and
tests/visualization/test_figure_native.py; use scripts.qualify_atlas_cuda with
`--backend cpp-cuda` for actual native GPU qualification.
