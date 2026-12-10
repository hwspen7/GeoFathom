# Scientific research standard

The normative model instruction is [research_skill.md](../../intelligence/prompts/research_skill.md).
The authoritative executable parameter definitions are the registered Pydantic
models in research_plan.py. Do not maintain a hand-written duplicate schema.

## Contract generation and integration

Run `python -m intelligence.research_protocol --output build/research-protocol.json`.
The manifest contains version, skill, tool/figure registry, seven JSON Schema
documents and a canonical SHA-256. The operator-only project research
`GET /protocol` endpoint exports the same manifest. Plan/design/revision
prompts receive the generated tool-discriminated schema; requirement extraction
receives its generated partial-parameter schema, field names and canonical string
enums. Every stage
receives the versioned skill. Pydantic, dependency/coverage, source identity
and approval validation are mandatory, including when a model does not
support provider-native schema-constrained generation.

## Scientific release gates

1. Input contract: source bytes, spatial support, units, CRS, vertical datum,
   timestamps, physical calibration, QA and resolution verified as applicable.
2. Requirement contract: exact variants, parameters, dependencies and requested
   registered figures; missing prerequisites disclosed.
3. Plan contract: typed registered tools, bounded acyclic graph, no unsupported
   or unauthorized operations, immutable approval seal.
4. Execution contract: verified receipts, input/output identities, applicable
   numerical invariants, explicit uncertainty and no fabricated observations.
5. Publication contract: all applicable registered figures, PNG/SVG checksums,
   complete report, source-bound maps/plots and explicit omissions.
6. Independent qualification: regression tests, known-case replay, then a new
   frozen blind cohort with independent reference metrics and visual review.

No step may claim a later gate has passed before its evidence exists.
Registry coverage is not a claim that every possible research method or
figure is implemented. Provider-native constrained decoding, external
metadata trust automation and independent scientific accuracy are separate
qualification items.


## Provider-native structured output

Local Ollama scientific requests send a registry-derived JSON Schema through
the native `format` field. The grammar projection uses disjoint tool-specific
`anyOf` branches in place of conditional parameter schemas. The server still
validates the complete original typed contract. Compatible cloud providers
retain their existing transport behavior and are not assumed to support this
grammar projection.

Local Ollama research defaults to the model's advertised context length from
`/api/show`. The general output setting defaults to `max`. Either setting can be
overridden with `GEOFATHOM_RESEARCH_OLLAMA_CONTEXT` or
`GEOFATHOM_RESEARCH_OLLAMA_OUTPUT`. Use `max` for the respective default or
a positive token count. Set a numeric context if the model does not publish
its context length. Use `ollama ps` during inference to check the loaded
context and hardware allocation.

For `/research/plan`, requirement extraction has a five-minute deadline.
Plan generation and any repair share ten minutes. An Ollama call can generate
up to 4096 tokens during extraction or 16384 during compilation; a lower
configured output limit takes precedence. These stage limits also apply when
the general output setting is `max`. A length stop ends the proposal, while
an empty or malformed reply can be retried within the same stage deadline. Provider failures and invalid final responses do not
authorize execution. Logs record safe finish metadata, not raw model text.


### Local inference control

Default context allocation is `auto`: at most 16384 tokens for requirement
extraction and 32768 for plan generation, bounded by model metadata.
An explicit numeric context or `max` remains available for operators.
`GEOFATHOM_RESEARCH_OLLAMA_THINK=auto` selects false or low from advertised
thinking controls or older capabilities/architecture metadata. Custom models
may explicitly select false, low, medium, high, true or default. The override
must be supported by the actual model/template. Requirement streaming stops
reasoning-only output above 4096 characters, without accepting a partial
contract. Model-specific behavior must be verified on the live service.
