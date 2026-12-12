# Research Agent

The existing Assistant remains available. Research Agent is an operator-only,
project-scoped scientific workflow, not a free-form shell or a source of invented
measurements. The workspace panel appears in Assistant; open it after choosing
a project and a polygon AOI. Enter the configured model administration token,
choose approved rasters, confirm units and band semantics, and choose the
configured language model or an explicit offline preset. Inspect the proposed
DAG and frozen input manifest before approving execution.

## Core contracts

| Capability | Implementation |
|---|---|
| Semantic understanding | Structured JSON from the existing local or OpenAI-compatible provider; one bounded schema repair before approval, no silent fallback for invalid model plans. Explicit presets are not represented as LLM reasoning. |
| Tool registry | Registered strict tool parameter schemas; no arbitrary paths, commands, geometry invented by a model, or unregistered tools. |
| Planning | Typed bounded DAG, dependency/type validation, duplicate/cycle rejection, operator approval bound to plan, question, AOI and source identities. |
| Execution | Persistent run and step states in SQLite; idempotent child identities, transactional submission guard and expiring orchestrator lease; two ready child jobs per run, existing GIS resource slots and subprocess isolation for raster work. |
| Routing | Operator-approved installed ONNX models, task/band compatibility, explicit single/ensemble or conservative automatic choice under the chosen memory budget. Routing is not an accuracy ranking. |
| Spatial reasoning | Exact AOI measurement, spatial selection and topology; candidate union area and density; metric buffered DEM slope per footprint; full-image spectral/temporal support clearly distinguished from AOI. |
| Verification | Input/source/model byte hashes, software identity, output hashes, finite metrics and scientific consistency checks, ensemble disagreement and entropy, optional one-to-one IoU against an explicitly designated reference layer. |
| Reporting | Verified evidence-linked JSON/Markdown reports, CSV metrics and checksum, per-step metrics and limitations, map preview of candidate geometries and existing building output artifacts. |

## API

All routes require the operator authorization used for model administration.
Prefix: /projects/{project_id}/research.

- GET /tools — discover registered tools and parameter schemas.
- POST /plan — question, context, optional model_id or preset. Returns the proposed
  plan, resolved context, SHA-256 and planner metadata. No analysis jobs submitted.
- POST /runs — question, original context, plan, plan_sha256. Re-freezes inputs;
  changed inputs or plan are rejected. Returns a ready run.
- GET /runs and GET /runs/{id} — persisted state.
- POST /runs/{id}/advance — reconcile child jobs, submit eligible work and
  propagate dependency failures. The browser drives this operation with bounded
  polling; external clients may do so too. Calls are safe to repeat or overlap.
- POST /runs/{id}/cancel — record cancellation and cancel current children.
  An already-running child may need further advance calls to acknowledge it.
- POST /runs/{id}/retry — explicitly retry only failed/blocked nodes, at most
  three attempts per node; successful checkpoints are retained.
- GET /runs/{id}/report — revalidate output hashes before returning evidence.
  Partial or failed runs are clearly labelled incomplete. Download report JSON
  through the browser and existing GIS job artifact endpoints; optional format=markdown or format=csv exports verified metrics.

Runs explicitly approved with autonomous=true are advanced by the service scheduler, including after browser disconnect; manually approved runs retain explicit advance semantics. Reopen a previous run to monitor its persisted state. This design does not consume a GIS worker waiting on other workers.
A crash between queue submission and run checkpoint is reconciled by the stable
child identity on the next advance. Existing jobs' retention policy applies;
missing or altered evidence causes report verification to fail, not silently
reconstruct from estimates.

## Scientific qualification

Model predictions are candidates, not surveyed building footprints. Auto routing
uses approved preference order and compatibility/resource heuristics, not held-out
accuracy. Full-image spectral statistics require explicit confirmation and do not
claim AOI-only support. DEM slopes require confirmed meter heights and valid
projected coordinates. Raster footprints can provide only approximate coverage
indications; NoData and acquisition metadata remain important. Building terrain
rings may overlap; the reported mean is across valid candidate zones, not an
area-weighted urban slope. Reference evaluation requires an operator-designated
reference and rejects truncated predictions or reference pages; operator
assertions and model confidence do not establish independently certified accuracy.

Research is non-destructive: the agent does not edit/delete features, install
models, train new models, change server configuration or download remote imagery
on a model's instruction. It does not automatically send actual AOI coordinates,
raster/model IDs, imagery bytes or credentials to an external language model.
The user-entered question is sent to the selected provider and may itself
contain sensitive information.

## Acceptance

python -m pytest -q tests/research/test_research_agent.py

The dedicated scientific workflow installs ONNX and runs real numerical
fixtures (model ensemble, DEM, spectral change, reference matching), adversarial
schema and approval tests, project isolation, concurrent advance, cancellation,
input drift, retry, report tamper detection and a real browser workflow.
The full Checks workflow also runs on the Agent development branch.
These tests are engineering verification with numerical fixtures, not a
held-out real-world building accuracy certification.

## Remaining boundaries

This release does not yet register every existing LiDAR, hydrology, network,
geostatistics or remote catalog tool. Conditional research branches use approved, verified upstream metrics. Fully open-ended LLM replanning, benchmark-calibrated model selection, LLM interpretive prose, and standalone publication-grade PDF reports are not yet implemented.
Existing specialized engines can be integrated through the typed registry
without relaxing the approval and evidence contracts.

## Second-stage research architecture

The typed plan supports up to 24 nodes with metric-gated branches. A false gate produces a recorded `not_applicable` status, not a failed or hidden test. The scheduler advances explicitly autonomous runs independently of clients; queue leases and deterministic child IDs preserve concurrency safety. New tools: terrain method sensitivity, native-cell Moran I permutation inference, pre-noded network topology, and building variant sensitivity. The desktop panel separates Plan / Sources / History from Overview / Evidence / Export in the fixed right dock.

## Evidence-grounded AI review and follow-up

The Research Agent Evidence tab supports an explicit AI review. Only step labels, tool names, statuses, verified numeric metrics and accuracy qualification are sent with the user's review question. The model returns metric references and research questions; the server resolves numeric facts and source hashes and rejects invented metrics. A proposed follow-up creates a new approval-bound run with the parent report SHA-256. It does not implicitly reuse old jobs or assume identical input sources. The prior report is revalidated on approval. The planner exposes missing input requirements and permits one bounded repair for invalid schema or unavailable capabilities.

### Live planner benchmark

Run from the repository root against a running backend using an explicitly authorized real project and a JSON ResearchContext fixture containing the approved AOI, rasters, model IDs and vector layer IDs. Set the operator token in the environment. Example:

```text
python -m tooling.research_ai_benchmark --project PROJECT_UUID --context research-context.json --model-id MODEL_ID --output build/research-ai-benchmark.json
```

The 25 English-language and adversarial cases check tool selection, required DAG edges, exact conditional thresholds, explicit ensemble selection and refusal of impossible tasks. Missing fixture inputs and provider failures count as failures, not successful abstentions. This sends planning requests only; no jobs are approved or executed. CI tests the scoring oracle using controlled cases. A genuine online/local LLM benchmark result requires a configured provider and approved data; it is not inferred from fixture tests.

## Preregistered decisions and controlled model selection

Plans optionally declare up to six hypotheses, each with up to six registered metric criteria. Criteria are sealed before execution, revalidated from completed job output at report time, and produce satisfied / not_satisfied / inconclusive. No criterion is interpreted as proof or causal inference. The vector review preset declares a bounded topology quality criterion. Model comparisons can select an approved model by zero-based index and compare two to four unconditional distinct extraction variants against the same reference layer and IoU threshold, requiring full AOI imagery footprint coverage. Minimum precision, recall and F1 and tie tolerance are fixed before execution. A missing metric or unequal reference count makes selection inconclusive; eligible candidates are ranked by measured reference F1, with ties retained. Selection is local to the designated reference and AOI, not held-out generalization, and never installs or promotes a model. Decisions are visible before approval and in right-dock results, report JSON, Markdown and evidence bundles.

## Paired reference decision protocol (Phase 4)

New model comparisons preregister sample minimums (default 30 reference objects and 10 predictions), native valid image fraction (default 99%), confidence level (90/95/99%) and ranking score (point F1 or harmonic lower Wilson score). The sample thresholds are safeguards, not a power analysis. The controlled two-object numerical fixture explicitly uses two-object minimums. Reference comparison now retains geometry-bound object digests, areas and per-object matched IoU. Extraction hashes the actual native valid-cell mask in fixed windows, independent of model tiling. Candidate routes must use the same source bands; comparison requires identical reference cohorts, source hashes, valid support hashes and thresholds. Missing or inconsistent evidence, inadequate support or sample counts returns inconclusive. Recall is reported for reference footprint area strata below 100, 100–500 and at least 500 square meters. Exact paired recall tests use discordant matched reference objects; Holm adjustment covers the pairwise family. Wilson intervals and exact tests assume independent objects, which spatial dependence can violate. The harmonic lower Wilson score is a conservative descriptive ranking heuristic, **not** a joint F1 confidence interval. These comparisons do not establish out-of-region generalization or a causal finding, and never automatically install or promote models. The report and right-side results expose these limitations and uncertainty, while the approved plan shows all thresholds. Historical reports without the paired protocol retain legacy decision serialization.

## Phase 5: bounded adaptive calibration

The optional `optimization` policy declares two to twelve distinct extraction/reference-validation pairs, a trial budget, improvement threshold and patience, target F1/precision/recall, optional small-building recall target, and all paired-reference protocol constraints. The `building_optimization` preset offers six single-model threshold/area variants with a four-trial budget; the LLM can propose other compatible routes inside the same typed schema. The entire candidate pool and policy are sealed at approval. The service selects one pair at a time from verified metrics, reserving the pair transactionally before submitting the deterministic job IDs. After the baseline, it prioritizes lower thresholds or smaller area filters for recall shortfall, stricter settings for precision shortfall, or alternative routes/parameters for balanced shortfall. These are heuristic search priorities, not causal diagnoses. The loop stops on target attainment, trial budget exhaustion, plateau, insufficient or incompatible evidence, failed trial or cancellation. Unneeded steps are explicitly not applicable, not silently executed. The trial budget is at most two jobs per reserved pair, with no campaign retry; existing per-job pixel and memory constraints remain in force. The same calibration cohort is reused, so results are not an independent accuracy estimate; no automatic model promotion. The front end exposes candidate pairs and sealed limits before approval and round-level metrics, diagnosis and stop reason in the right Results dock. JSON, Markdown and bundles include the adaptive decision, evidence and trace. This is bounded building calibration, not open-ended autonomous LLM replanning for every GIS tool or a GPU-time optimizer.

### Objective-aware convergence and resource accounting

The optimizer compares the largest unsatisfied target deficit, then the sum of deficits, then the approved quality score. This allows small-building recall improvements to count even when global F1 does not change. Patience resets only on the specified meaningful gain in this ordered objective. Reports retain the full objective history and Pareto non-dominated observed candidates (precision, recall, F1, optional small-reference recall, and model-pass cost). An optional sealed `max_model_passes` budget counts one per single-model candidate and two per resolved ensemble. Admission uses the actual frozen route, not a guessed runtime. Without an explicit limit it defaults to twice the trial budget. No candidate may be reserved if it exceeds the remaining budget. This is an auditable workload proxy, not a GPU-time or memory profiler; terminal child timestamps provide separately qualified queue-to-terminal latency. The frontend and exports distinguish these metrics. No inference is made about out-of-region generalization, and the candidate set remains finite and approved.

### Locked geographic holdout

After a completed calibration with a verified incumbent, choose Prepare geographic holdout in Results. Select a disjoint AOI, separate image bytes and reference layer, with complete valid polygons wholly inside the new AOI. Attest that these data were not used for training or calibration. The server derives exactly one extraction/validation pair from the incumbent and preserves the ordered approved model identities, software identity, memory budget, IoU threshold and preregistered targets. The parent report hash and new input manifest are bound to approval. An atomic claim allows one approved holdout run per calibration parent, including a cancelled or failed run; there is no retry or automatic tuning/promotion. Results show targets met/not met/inconclusive, actual metrics, size-stratum recall and descriptive changes from calibration. This checks geographical separation and local data identity, but cannot prove independence from external model training, unrecorded experiments or wider spatial dependence. A software upgrade requires recalibration with the new version before creating this holdout. The numeric ONNX fixture deliberately misses a holdout small building and must report the resulting degradation.

### Append-only dynamic DAG revisions

A completed or failed non-holdout run can be extended by the selected language model using Dynamic DAG revision in Results. The operator explicitly selects allowed new tools and authorizes up to six new jobs and a model-pass budget (zero by default). The model proposes a typed patch referencing existing evidence, reusable completed node IDs and new nodes. The server expands dependency closure, rejects cycles, unknown/duplicate computation identities, unapproved tools and changed data, validates actual job payloads and output hashes, and seals the entire revision. Preview requires separate approval; the explicit Authorize and execute one revision action allows immediate execution within the submitted envelope. A new run reuses the same job IDs and verified results without rerunning completed checkpoints. One child per parent is enforced atomically, with at most three revision generations and 12 additional jobs/model passes across a revision lineage. Original scientific criteria and decisions remain in the immutable parent report; revisions are exploratory, not retroactive proof of original target attainment. Holdout cannot be a revision parent. The model does not receive geometry, file IDs or raw error logs, although the original user question is included. Revalidation guards execution and reports, and lineage retry is disabled. This is a one-generation, operator-triggered dynamic DAG extension with optional preauthorization, not an unsupervised infinite model loop or a mutation of an active DAG.


## Natural and cross-domain research (expanded agent)

Advanced methods use approved native projected grids and exact band order.
Choose **Ordered physical bands** for complex SAR (master real, master imaginary,
slave real, slave imaginary), hyperspectral reflectance (explicit increasing nm),
GLS fusion (estimate A, estimate B, SD A, SD B), kriging (finite target mask,
sparse observations), spatial error models (response, predictors), or distributed
runoff (rainfall mm, curve number). Missing or misaligned support fails closed.

The closed-domain diffusive-wave method is a conservative screening approximation,
not full shallow-water momentum equations or calibrated event inundation.
The refinement target is a numerical sensitivity gate, not an accuracy claim.
LAS/LAZ streaming accepts up to 128 MiB and 10 million points subject to occupied
tile, halo-work and disk limits; smaller ICP and covariance methods remain
bounded to 100,000 points. Install the lidar extra.

Scientific raster previews aggregate all finite native cells into at most
32 × 32 blocks. They retain coordinates and count support, not a substitute
for full-resolution output. Evidence is rechecked before visualization.

## Live and independent acceptance

Use tooling/research_automation/research_ai_benchmark.py for planner-only intent tests and
tooling/research_automation/research_revision_benchmark.py for preview-only revision validation.
The additional tooling/research_automation/research_live_acceptance.py executes a strictly
preregistered manifest against a running backend and the configured real
provider. Use a dedicated project, approved actual region assets and
externally established numeric reference tolerances. It fails on missing
fixtures, source mismatch, unapproved tools or parameters, provider errors,
incomplete runs, changed reports and failed bounds; it never silently
substitutes a preset. The manifest declares name, project_id, question,
context, cohort, reference_source, source_sha256 (role -> SHA-256), and
expected_steps (ordered tool, complete normalized params, dependency indices
and metrics as inclusive [minimum,maximum] bounds). Negative cases may
declare expect_abstention instead of positive expectations. Distinct cohorts
must not share source hashes. Real reference independence remains externally
attested, not automatically proven by byte inequality.

Run from the repo root (configured live service required):

    python -m tooling.research_live_acceptance --manifest data/real-acceptance.json --output data/real-acceptance-results.json --execute-approved-manifest

The harness does not fabricate real datasets, credentials, reference values
or pass results. Synthetic fixture CI is separate from real-region qualification.


## Integrated scientific question workflow

The Natural landscape and vegetation diagnostic preset illustrates the intended
product: a complete question-oriented workflow, not isolated tool invocation.
It measures the AOI, checks terrain-method sensitivity, computes drainage
and routing-method sensitivity, evaluates NDVI and then tests elevation and
log contributing area against a spatially held-out baseline. Two preregistered
decisions require positive out-of-fold predictive skill; failure is a legitimate
scientific finding, not a software error. The preset is explicit, not evidence
of live LLM reasoning. It tests within-scene associations, not long-term
vegetation degradation or causal effects. Those require approved time series,
independent regions and an appropriate causal study design.


## Guided GIS Copilot

The recommendation endpoint /copilot/intent uses the configured provider to
select one of 16 explicit, scoped workflows, request clarification, or abstain.
Selection is based on the question, not which data happen to be present.
The deterministic readiness stage checks missing approved roles, selected
assets, AOI compatibility and band metadata; it does not launch jobs.
The operator must select the recommendation, create a fresh sealed proposal
and approve execution. Advanced free-form planning remains available.
A recommendation is not measured intent accuracy; live held-out intent tests
are required before reporting accuracy. No fallback to an unrelated task.


Completed runs now have a deterministic /runs/{id}/assessment endpoint and
overview panel. Each finding rechecks its actual job receipt, result hash,
metrics and limitations. Findings distinguish descriptive quantities,
numerical sensitivity, predictive baseline comparisons and reference
comparisons. Failed or skipped steps remain unresolved; a successful
execution is never displayed as independently validated accuracy.


## Adaptive analysis and common-support comparison

Guided readiness provides geometry- and resource-derived candidate parameters
for drainage, spatial validation and uncertainty ensembles. Candidates are
not optimized using observed test scores. A user must explicitly select an
option and approve the newly sealed plan. Channel cells are converted to
physical contributing area. Spatial blocks preserve the approved buffer;
the rectangular-window feasibility check does not certify actual masked
support. DEM error magnitude requires an independently justified assumption.

For terrain-optical workflow comparisons, complete derivative stencils
define a common support for every candidate. The assessment checks input
hashes, support identity, validation design, fold counts and baseline losses
before comparing predictors. A descriptive preference requires strictly
smaller loss than every alternative and the baseline in every held-out
fold. Ties, unstable folds, no gain and incomparable support produce
explicit non-selection. This is not independent model validation or
statistical significance. Use geographically separate observations before
deployment or generalization. No autonomous new execution is authorized.

## Production qualification

Approval requests may carry a UUID request_id. Replaying the exact normalized
request in the same project returns the original run, including terminal
state, even if sources have subsequently changed. Conflicting reuse fails.
The browser retains the UUID while retrying the same proposal. Successful
checkpoints are verified before retry and before dependent work starts.

The scientific CI now preserves Python and browser JUnit output and produces
research-product-qualification.json. Required named cases cover the natural
science domains, building regression, guided intent contracts, fault recovery,
and evidence delivery. Missing or skipped required cases and any failed case
fail the gate. Observed case durations are reported separately from scientific
quality; they do not claim interactive latency or target GPU performance.
The live intent benchmark and independent real-region manifest remain separate
release qualifications and must be run with actual model credentials and
reference data. No simulated provider score is a live accuracy measurement.


## Release candidate: local operator gate

Hosted scientific acceptance, building extraction and Checks must pass on the
same clean commit. Older revision results are not acceptable. The release
package workflow includes the LiDAR extra.

With interactive API/Web servers stopped, run Windows host acceptance using
the same commit and Python environment that will serve the candidate:

    python tooling/compute_validation/host_acceptance.py --soak-seconds 300 --require-coverage-targets

Preserve the resulting build/host-acceptance/<run>/ directory. Start a dedicated
local service, configure a real language model and the operator token, and
create an empty intent-test project. Supply separately approved real-region
projects and a reference manifest. The separately authored English-only
intent set uses the schema of tooling/research_automation/copilot_intent_cases.json (language en):
at least 100 recommendation, 50 unsupported, and 50 clarification cases,
at least three cases for each of the 16 tasks, and no duplicated bundled
questions. The bundled 66 reference cases are also English-only.
Keep evaluation cases separate from development prompts. No language
other than English is required for qualification.

The gate checks same-commit CI and host evidence, executes the live benchmarks,
verifies executable source and package identity, and measures at least 100
installed ONNX-model CUDA inferences on the declared RTX 4070 Ti SUPER.
At least three externally attested geographic cohorts and all six natural
science domain groups must be represented. These are operator-selected
qualification thresholds, not measured accuracy. Different source hashes
alone cannot prove statistical or geographic independence.

PowerShell (replace placeholders with approved local values):

    python -m tooling.copilot_rc --host-report "build/host-acceptance/<run>" --intent-cases "data/rc-intent.json" --manifest "data/rc-regions.json" --project-id "<empty-intent-project-uuid>" --model-id "<configured-llm-id>" --onnx-model "<installed-onnx-model-id>" --output "build/copilot-rc/rc-1" --execute-approved-benchmarks

Use an authenticated GitHub CLI (gh) and set GEOFATHOM_MODEL_ADMIN_TOKEN
through the normal local environment. Do not write credentials into
manifests or reports. Keep output in an ignored directory (build/ or data/);
it must not exist before the run. A nonzero exit means the gate failed or
is incomplete. The runner does not merge, publish, invent reference data
or substitute a mocked model. GPU throughput uses synthetic input with
installed weights; it is performance evidence, not model accuracy.
Passing this finite protocol is not universal scientific certification.


## Bounded public data discovery (metadata qualification)

An authenticated operator can POST to
`/projects/{project_id}/research/data/discover` with a WGS84 bbox
(west, south, east, north), collection, start_date and end_date
(YYYY-MM-DD, UTC), optionally min_bbox_overlap (default 0.95),
max_cloud_percent (default 20) and limit (default 12). The request is
bounded to 3 degrees per dimension, 366 days and 12 scenes. Only the
existing fixed Earth Search endpoint is queried. Invalid requests fail
before network I/O; provider errors return 502, never an invented scene.

The result contains candidates ranked by bounding-box overlap, optical
cloud metadata, acquisition day and ID; rejected entries carry explicit
reason codes. SAR does not use the optical cloud gate. All duplicate
identities are rejected. Missing or invalid optical cloud metadata is
not interpreted as clear imagery. The output is explicitly metadata-only:
it cannot approve an asset, alter a research context, start a job, or
establish physical band roles, native resolution, licensing, valid pixels,
true footprint coverage or scientific accuracy. No URL from the caller
or catalog is dereferenced for asset acquisition. This is a bounded
first-page preview, not exhaustive search or automatic downloading.
The existing source-approval and native-grid preflight remain mandatory.

The endpoint is available to API clients; guided UI, automatic role-based
discovery and asset acquisition are not yet integrated. Dedicated unit
and API contract cases are required by scientific acceptance CI.


## Explicit horizontal raster harmonization

Sources includes an explicit raster alignment operation, backed by
POST `/projects/{project_id}/research/data/align`. Select a local
single-band source and a projected metric template, approve both
SHA-256 input hashes, categorical/continuous semantics, nearest or
strict bilinear sampling and a minimum valid-template fraction.
Both files are snapshotted and checked against their approved hashes.
The target projection is subject to the existing ground-distance scale gate.
The operation produces a new catalog GeoTIFF and a receipt, never a
research run or an automatic replacement of existing source selections.

The implementation transforms target pixel centers into source CRS.
Categorical codes use nearest only; bilinear requires every
positive-weight source neighbor to be valid. No interpolation across
NoData holes is allowed. Source units, declared vertical references
and acquisition tags are retained, not converted or independently
verified. The target raster contributes its grid only, not its values
or valid mask. Both inputs are bounded to 1,000,000 cells and 64 MiB,
north-up affine self-contained GeoTIFFs; scaled source bands, complex
values and compound CRS are rejected. Output validity is measured
over the complete template, not the selected study AOI. No
anti-aliasing or area-conservative aggregation is implemented, and
upsampling does not increase native information content. Multiband
reflectance/QA stacks, vertical datum conversion, and remote scene
acquisition remain separate work. Scientific grid/pixel validation
and explicit plan approval are still required after alignment.

The product qualification gate requires real raster numerical fixtures,
API authorization and hash-drift contracts and a browser workflow.
These tests establish controlled numerical/software behavior, not
field accuracy or live cross-region qualification.


## Data-independent scientific design preview

Advanced planning offers **Design scientific workflow**, distinct from
the existing executable-plan proposal. POST `/projects/{project_id}/research/design`
accepts a question, ResearchContext and selected language model. The
provider receives the question, registered tool and parameter schemas,
and declared tool input contracts, not asset IDs, geometry or present
input availability. The response must be a typed Design: designed,
clarification or unsupported. One bounded schema repair is permitted.
An unsupported or ambiguous request does not create any plan or job.

For a designed response, the server computes per-step missing or
declared inputs from registered tool contracts, parameter-specific
optical band roles and model counts. It reports incompatible shared
raster configuration modes and the specific optical-after/label
conflict, as well as deterministic dependency waves. Optical public
catalog hints are metadata suggestions, not acquired assets; GRD
metadata is not suitable evidence for complex SAR coherence.

Configure the required inputs and use **Recheck and prepare this design**
to call POST `/projects/{project_id}/research/design/assess` with the
same normalized Plan, question, current context and prepare=true.
This does not call a provider, and retains the graph and criteria.
Only when capability checks, input freezing and native-grid preflight
succeed does it return a normal sealed proposal; the existing
approval endpoint still revalidates source identity and requires
separate operator approval. The design hash identifies the draft and
declared context only; it is not an execution seal. No candidate
is launched by preview or preparation. Dependency waves describe
graph precedence, not a guaranteed parallel execution schedule.
The preview does not establish semantic correctness of a model-selected
design, field accuracy or exhaustive physical role compatibility.
Automatic downloading and autonomous iterative experiment design
remain separate work. CI requires fixture-based design contract tests;
live provider generalization requires independent evaluation.


## Controlled one-factor scientific experiments

Advanced scientific design now offers four fixed, versioned-by-source
controlled protocols via POST `/projects/{project_id}/research/experiments/prepare`:
routing (D8, D-infinity, MFD; fill conditioning, MFD exponent 1.1),
connectivity (4/8; patch count), vegetation_threshold (NDVI 0.2/0.3/0.4;
selected fraction), and spatial_neighborhood (rook/queen global Moran,
99 permutations and seed 42; observed statistic). The first arm is a
reference, not a preferred method. The provider is not called. The exact
normalized graph is checked before preparation. The existing data-independent
design assessment and sealed approval lifecycle apply; no job starts before
approval. Changing an input requires reassessment.

The terminal assessment recognizes only exact protocol graphs, revalidates
the actual completed jobs, recomputes expected payloads from frozen context,
and checks the approved run and plan receipt identities. Every arm must
have matching source bytes, valid-cell support digest, valid count and
cell area, and finite bounded metrics. Missing or failed arms, mismatches,
and violated patch-count or NDVI-threshold monotonicity yield an inconclusive
comparison without a partial ranking. A valid result supplies raw arm
metrics and signed differences from the declared reference. The existing
verified assessment endpoint and Results panel expose the comparison.
Historical report serialization is unchanged.

These are controlled descriptive sensitivity protocols, not independent
accuracy, hypothesis significance, causal claims, model promotion or
arbitrary autonomous experiment synthesis. General-purpose factorial designs,
independent geographic replication, uncertainty estimation for these
comparisons and adaptive experimental campaigns remain separate work.
Scientific CI requires adversarial protocol tests and each of the four
real GeoTIFF workflow cases, plus the controlled landscape browser workflow.


## Full factorial scientific experiments

POST `/projects/{project_id}/research/experiments/factorial/prepare`
and the Advanced Plan panel prepare three fixed full 2x2 designs:
runoff_factorial (50/100 mm rainfall by CN 60/80), routing_factorial
(D8/MFD by none/fill conditioning), savi_factorial (soil L 0.25/0.75
by selection threshold 0.2/0.4). Every design has exactly four independent
arms. max_jobs must be an integer in [4,24]; unused allowance does not
authorize more jobs. Preparation is read-only with respect to execution,
and missing inputs can be supplied using the existing design assessment.
The normalized four-arm graph is sealed through the usual approval process.

The terminal assessment reuses actual job verification, checks expected
payload and run/plan receipts, and compares source SHA-256, native support
digest, valid pixel count and cell area. All four arms must pass; no
partial contrast is reported. Bounds and monotonicity of runoff versus
rainfall/CN and SAVI selection versus threshold are checked. Main effects
are the average high-minus-low conditional differences; the interaction
is the unscaled difference of differences y11-y10-y01+y00. The two
conditional effects for each factor are retained, with the original
verified arm values and hashes. These are descriptive contrasts, not
ANOVA, replicated estimates, causal effects, or independent accuracy.
The Results view presents contrasts and a conservative recommendation
for additional levels or independent replication, not autonomous
execution. General multi-factor search and adaptive campaign orchestration
remain separate work.

Scientific release acceptance requires the factorial protocol tests,
three separately named actual GeoTIFF integration cases, and the runoff
browser approval/assessment workflow.


## Bounded adaptive scientific campaign

For the runoff and SAVI factorial protocols, a completed root can be
reviewed using GET `/projects/{project_id}/research/runs/{run_id}/campaign`.
No LLM is called. The axis with the largest absolute endpoint conditional
effect is selected (ties use declared factor order), then two midpoint
arms are proposed, with the other factor held at its original two levels.
The midpoint residual compares the observed value to the average of the
two endpoint values. Both residuals must be at most the fixed protocol
tolerance (1 mm runoff depth or 0.01 SAVI selected fraction) to stop after
six jobs. Otherwise four quarter-point arms are proposed. After ten jobs,
the campaign stops, reporting whether all four local midpoint residuals
meet tolerance or the budget is exhausted. No global convergence,
calibration, uncertainty or accuracy claim follows. The unused allowance
is not permission for arbitrary work.

Every completed arm is checked using the original DAG checkpoint receipt,
payload and output identity. All observations must share source bytes,
native support, count and cell area; physical bounds and applicable
monotonicity are enforced. Failed, invalid or incompatible arms prevent
further refinement. The exact normalized graph and historical checkpoints
are verified; retried arms are excluded. Each proposed round uses the
existing revision seal, single-child transaction, frozen data checks and
native preflight. POST `/runs/{run_id}/campaign/approve` (under the same
project research prefix) takes only the proposed plan SHA-256; the
decision is recomputed before creating the durable autonomous child.
The root and previous rounds remain immutable. Each round needs explicit
approval; there is no unattended campaign loop. This budget counts ten
distinct planned jobs, excluding infrastructure-level worker recovery.
Existing children block duplicate extensions.

The Results panel exposes the next exact parameters, residuals, stopping
reason and budget. Scientific CI requires adversarial decision tests,
real DEM round execution with checkpoint reuse and duplicate approval
rejection, and the extended factorial browser workflow. The tolerances
are fixed exploratory settings, not independently calibrated accuracy
standards. Additional families, independent replication, uncertainty
quantification and general adaptive search remain future capabilities.


## Native optical stack (no spectral resampling)

The Sources panel also offers strict native band assembly through POST
`/projects/{project_id}/research/data/optical-stack`. Bind two to seven
distinct reflectance roles plus a separate raw QA band, with approved
source SHA-256 identities, an operator-declared acquisition day, and
explicit calibration and same-acquisition attestations. Unlike flexible
target-grid assembly, this operation rejects differing spectral grids.
It applies source scale/offset and excludes out-of-range reflectance,
NoData and QA-invalid pixels. QA must use the same projected metric CRS
and a same-resolution or integer-nested coarser grid, with full target
coverage; raw QA codes are preserved. The supported QA schemes match
the optical engine's binary, Sentinel SCL and Landsat clear policies.

Every output reflectance band has identical common clear support, while
retaining the original native spectral pixel locations. Up to 250,000
target cells, 64 MiB per source file, 256 MiB total snapshot bytes, and
one concurrent stack operation are permitted. The new managed GeoTIFF
and receipt record source hashes, calibration, band roles, QA ratio,
operator-declared acquisition day and valid fraction. The output is not
automatically selected or scientifically approved. The operator must
confirm the returned optical band mapping for a subsequent plan. The
acquisition date and physical semantics are declarations, not external
scene verification. A coarser QA grid does not provide finer cloud
information. CI requires actual GeoTIFF fixtures, exhaustive QA scheme
parity against the optical engine, and a downstream NDVI workflow.

Release qualification additionally checks the full collected cardinality
of required parameterized protocol suites. Missing cases, duplicate case
names, or any failed/skipped required case block acceptance; merely
passing one representative parameterization is insufficient.


## Approved public acquisition and multiresolution optical assembly

The Sources panel now exposes a Sentinel-2 L2A public scene discovery,
asset resolve and explicit raw-download workflow. It calls the existing
bounded discovery page, then resolves the selected item/role through the
fixed Earth Search v1 catalog. Only the exact registered HTTPS Sentinel
COG origins, item paths and physical band filenames are accepted. The
manifest SHA-256 binds the selection and declared catalog calibration.
Download re-resolves that manifest, rejects redirects, encoded/partial
responses and files over 256 MiB, verifies GeoTIFF structure and expected
native resolution, records the downloaded bytes' SHA-256, and publishes a
managed raw asset. It does not assign reflectance or research approval.
Only v1 sentinel-2-l2a legacy COG asset paths are currently supported;
JP2-only records, Collection 1's separate bucket, beta v2, DEM, SAR and
LiDAR sources are not supported by this acquisition endpoint.

POST `/data/assemble` (under the project research prefix) accepts an
explicit projected template, WGS84 bounding envelope, 2–7 optical roles,
one binary or Sentinel SCL QA source, immutable source digests, one
declared acquisition day, per-band metadata or explicit calibration, and
minimum common valid coverage. Known downloaded bands must match their
catalog role, item and UTC acquisition day; when complete catalog
calibration exists, it must agree with the selected calibration.
Operator attestation is required for locally supplied data. The original
native optical stack path remains unchanged for same-grid, integer-nested
QA use cases. This new path uses explicit nearest target-center sampling
across grids and CRS, bounded native windows, and common support across
all selected reflectance bands and QA. It emits identity-scaled physical
reflectance bands, an independent binary common mask, source/output hashes,
band calibration and resolution, common mask digest, and an unapproved
optical-config suggestion. The projected target envelope is not an exact
AOI polygon clip. The one-million-cell target limit, four-million-cell
source-window limit and 1 GiB snapshot cap are explicit.

The catalog metadata may be incomplete or incorrect; a successful transfer
or consistent metadata is not independently validated calibration. No
native resolution is added, no anti-aliasing, subpixel co-registration,
cloud-free guarantee, independent accuracy or time-series fusion is
established. A separate research approval and native preflight are needed.
Unit tests use actual GeoTIFF fixtures and simulated HTTP transport;
the API integration case carries the downloaded bytes through assembly
and real NDVI evaluation. A live public-source smoke test and independently
validated scenes remain required for production qualification.

## Temporal cube and trusted multi-source acquisition

The Sources panel now includes metric target creation, trusted Copernicus DSM,
Sentinel-1 RTC and USGS COPC acquisition, classified LiDAR surface gridding and
managed `fusion_cube` jobs. See [FUSION_ENGINE.md](../remote_sensing/FUSION_ENGINE.md) for exact
physical semantics, resource budgets, live acquisition receipts and the
independent-region validation command. This builds on the existing optical
acquisition, harmonization and remote sensing science modules.

## Illustrated scientific research export

The language-model planner can request six registered figure kinds via the
optional `figures` list. Each request names a compatible unconditional
scientific source step; the list is bound by the ordinary approval seal.
Terrain morphology records bounded native elevation/slope grids and directional
sector counts; terrain multiscale contributes verified common-support metrics.
The export uses completed, hash-checked job evidence, not generated values.
The existing ZIP export includes illustrated report.md, PNG and SVG figures,
figure receipts, JSON, CSV, evidence and a file SHA-256 manifest. The standalone
Markdown endpoint retains the metrics-only view; use the ZIP for portable images.
Incomplete runs remain unillustrated and are not successful figure acceptance.
The first registry covers six terrain figures only; other domains can extend
the typed registry and evidence contracts. The report structure is deterministic,
not a claim of independent scientific accuracy or unconstrained LLM interpretation.
The integration test executes native DEM algorithms and an actual export; its
structured provider fixture is not live LLM qualification.

Live illustrated export qualification (running local API, operator token, real provider and public USGS data access required):

```powershell
python -m tooling.illustrated_research_acceptance --model-id local-saluki --output build/illustrated-live-acceptance --execute
```

The command creates a new project, requires all five scientific tool types and all six figure kinds, executes only the bounded approved plan, and checks the exported Markdown links, both image formats, data support and manifest hashes. Use a fresh output directory per attempt. Failures are not counted as acceptance.

### Cross-domain figure registry and full research export

Each Research Agent tool has a typed figure contract, with additional maps,
distributions, matrix plots, comparisons and validation charts where evidence
supplies the necessary inputs. A comprehensive plan sets `figure_policy:
all_steps`; explicit figure kinds remain supported. The policy is approved
with the plan. Not-applicable branches are recorded without fabricated plots.
A completed run with missing or inconsistent figure evidence fails export.
LiDAR histograms use all recorded finite points; point maps use a labelled
bounded row-order sample. Raster preview maps are block means, not
full-resolution raster products. Registry coverage does not imply every
possible scientific figure or standalone workbench operation is exposed.

### Persistent publications

For an approved illustrated plan, finishing the scientific DAG automatically
builds and persists a project-scoped immutable ZIP publication. Science and
publication readiness are separate; a rendering failure does not become a
successful publication. The scheduler recovers completed runs missing their
publication. The authenticated publication endpoint reports readiness; the
exports panel displays actual generated PNGs. Markdown download returns the
illustrated source, with relative image paths resolved in the ZIP. All cached
bytes are checked against the report and archive hashes before delivery.

### Independent scientific requirement coverage

Language-model planning and data-independent design independently decompose the original question before drafting a DAG. The resulting typed requirements include distinct tool variants, exact explicitly requested parameters, tool dependencies, conditional gates, prohibitions and figure requirements. The compiler is checked deterministically against that frozen contract. A single bounded repair can correct a schema, capability or coverage error; unresolved coverage rejects the proposal without creating jobs. The contract is included in the approved plan and its hash. The proposal panel exposes the requirements for operator review. API clients can supply an authoritative `requirements` object instead of model extraction. Fixed presets retain their existing workflow. The semantic extractor can still misunderstand natural language; a coverage receipt is not a proof of unrestricted scientific intent correctness. Explicit contracts provide a deterministic acceptance oracle. No source data, geometry or credentials are sent to the extraction call.
