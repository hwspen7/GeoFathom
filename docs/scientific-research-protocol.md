# Scientific research standard

The normative model instruction is [research_skill.md](../intelligence/research_skill.md).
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
