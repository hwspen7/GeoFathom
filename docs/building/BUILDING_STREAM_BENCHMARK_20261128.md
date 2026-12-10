# Columbus NAIP streaming benchmark — 2026-11-28

Operator-reported local results; not independently executed by CI. Source:
USDA NAIP item oh_m_4008364_se_17_060_20250623, acquired 2025-06-23,
0.6 m native pixels, EPSG:26917. Four nested crops, no resampling, 100%
valid pixels. GPU reported by operator: RTX 4070 Ti Super. Runtime versions
and system-wide peak memory were not included in the supplied receipts.
Code revision used for the acceptance series: 3e2d974 (operator workflow).
No independent building labels supplied; this is an engineering benchmark.

| Mode | Pixels | Tiles | Seconds | Pixels/s (inference stage) | Allocated MiB | Reserved MiB | Global IDs | Vector seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Precision | 1024² | 36 | 63.125 | 16706.1 | 277.39 | 314 | 34 | 0.312 |
| Precision | 2048² | 144 | 229.016 | 18458.0 | 277.39 | 314 | 272 | 1.734 |
| Precision | 4096² | 625 | 1046.422 | 16274.0 | 277.39 | 314 | 2885 | 15.453 |
| Precision | 8192² | 2401 | 3991.188 | 17091.7 | 277.39 | 314 | 12522 | 64.734 |
| Fast | 8192² | 441 | 23.640 | 2844439.6 | 680 | 752 | — | — |
| Fast repeat | 8192² | 441 | 23.671 | 2840586.8 | 680 | 752 | — | — |

Fast 8192² repeat: matching source, checkpoint, mask and probability SHA-256.
Precision 1024² repeat (61.563 s): matching source, checkpoint, instance
raster, mask, native JSON, geographic GeoJSON and CSV SHA-256.
Reproducibility is scoped to these sizes and local environment.

Precision 8192² ad hoc audit: 12522 IDs and 6312958 foreground pixels;
zero missing IDs, invalid geometries, mask/support mismatches, CSV
mismatches, or overlapping pairs exceeding 1e-6 m². Maximum native overlap
1.73226e-8 m², projected geographic overlap 2.55823e-8 m², round-trip
Hausdorff distance 3.17752e-9 m. The new versioned audit adds source validity
and vector property checks; rerun it locally before claiming those gates.
Receipt SHA-256: 671f6b0d7547337c58a03da13be5dfbcbc80acfc4033eac38a82cee15d9d6e4f.
Fast receipt: 81de20266a1f693a800e03313eeec3f2c1489e0cb0f83db6b40880221c071519.

No absolute detection, seam reconstruction or survey accuracy claim.
UniBuild upstream code license was not declared at the pinned revision;
permission must be established separately before redistribution or use.
