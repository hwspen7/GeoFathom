# Scientific qualification policy

Project-authored interfaces, source comments, documentation, labels, logs and descriptive fixture metadata must use English. The tracked-text CJK audit is `python -m tooling.audit_english`. The raw input of a public catalog or a user is external evidence; do not translate coordinates or mutate immutable raw acquisition receipts. Display English names or omit names without a supported English label.

Sentinel-2 automatic discovery examines bounded monthly windows over the entire requested year. Collection 1 is preferred. Legacy calibration conflicts are rejected, not guessed from the observed valid fraction. Per-band QA diagnostics distinguish missing samples from out-of-range values and report raw extrema and the approved calibration. The 85 percent common AOI support gate remains unchanged. Catalog capacity defaults to 2048 files and 128 GiB, configurable via GEOFATHOM_IMAGERY_MAX_FILES and GEOFATHOM_IMAGERY_MAX_GIB. Exact acquisition receipt and byte identity are required for cache reuse; no existing assets are deleted.

The supplemental atlas reports unique missing kinds, duplicate spatial products and unsupported evidence separately. A renderer success does not imply complete geographic coverage. Real input modalities remain mandatory for full qualification. See https://github.com/Element84/earth-search/issues/71 for reported legacy calibration metadata inconsistencies.


The geographic study runner accepts an optional reviewed protocol JSON with schema
`geofathom-real-input-protocols-1` and a list of runs. Each run contains
`label` (starting with `external-`), English `title`, `context` (registered
asset IDs and explicit domain configuration), and approved `steps` (including
dependencies). The area and resource budgets are fixed by the geographic study.
An explicit `--project-id` can supply existing project-scoped reference and
network layers. This does not create or approve unknown data. The normal
scientific verification and publication path remains mandatory. Use
`--require-full-atlas --atlas all` for a strict unique geographic recipe gate.
External inputs must be authentic for real-world qualification.

Constant verified fields now render a single observed class instead of
inventing quantiles or skipping an otherwise valid map.
