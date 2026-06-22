# PROJECT-detail.md — AI Model Quantization & Pruning for Edge AI

## Executive Summary
`ai-model-quantization-pruning` is a harness skill in the **AI / ML Systems** cluster (idea #199). It optimizes neural networks for edge deployment via quantization, pruning and distillation, scored on accuracy-latency-memory trade-offs. It executes a research-first, framework-grounded workflow that ends in a multi-dimensional score and a prioritized, effort/impact-ranked improvement roadmap.

> **Note:** Recommendations are evidence-based decision-support; validate against your specific context before acting.

## Problem Statement
Deploying models on constrained edge hardware requires shrinking them without unacceptable accuracy loss. This skill recommends and evaluates quantization, pruning and distillation strategies against the target hardware, scoring the accuracy/latency/memory/energy trade-off.

## Target Users & Use Cases
- Practitioners, learners and small teams who need an expert-grade, evidence-based analysis without hiring a specialist.
- Trigger examples:
  - "Shrink a 7B model for a Jetson" → the skill runs its full harness and returns a scored deliverable.
  - "CNN too slow on ARM CPU" → the skill runs its full harness and returns a scored deliverable.
  - "Quantization dropped accuracy 8%" → the skill runs its full harness and returns a scored deliverable.
  - "Model won't fit in 2GB" → the skill runs its full harness and returns a scored deliverable.
  - "How do I measure this properly?" → the skill runs its full harness and returns a scored deliverable.

## Harness Architecture
```
User input
   │
   ▼
[Stage 1 Intake]  sub-model-intake
   │
   ▼
[Stage 2 Research]  SECOND-KNOWLEDGE-BRAIN.md + WebSearch/WebFetch
   │
   ▼
[Stage 3 Gate]  requirement validation
   │
   ▼
[Stage 4 Scoring]  sub-technique-selector  → score vs frameworks
   │
   ▼
[Stage 5 Challenge]  devil's-advocate review
   │
   ▼
[Stage 6 Synthesis]  sub-validation-protocol  → scored report + roadmap
```

## Full Sub-Skill Catalog
### `sub-model-intake`
- **Purpose:** Capture model architecture, baseline accuracy/latency, target hardware, memory/energy budget and accuracy floor.
- **Inputs:** structured fields from prior stages / user.
- **Outputs:** structured record consumed by the next stage.
- **Tools:** Read, WebSearch/WebFetch (as needed), `tools/harness.py::run_intake`, `tools/validators.py::validate_profile`.
- **Quality gate:** outputs are complete, evidence-linked, and assumptions are explicit.

### `sub-technique-selector`
- **Purpose:** Select a compression strategy (PTQ/QAT, pruning type, distillation) matched to hardware and accuracy floor.
- **Inputs:** structured fields from prior stages / user.
- **Outputs:** structured record consumed by the next stage.
- **Tools:** Read, WebSearch/WebFetch (as needed), `tools/harness.py::select_techniques`.
- **Quality gate:** outputs are complete, evidence-linked, and assumptions are explicit.

### `sub-tradeoff-scoring`
- **Purpose:** Score candidate configs on the accuracy/latency/memory/energy Pareto frontier.
- **Inputs:** structured fields from prior stages / user.
- **Outputs:** structured record consumed by the next stage.
- **Tools:** Read, WebSearch/WebFetch (as needed), `tools/harness.py::score_tradeoffs`.
- **Quality gate:** outputs are complete, evidence-linked, and assumptions are explicit.

### `sub-validation-protocol`
- **Purpose:** Define calibration/eval datasets and regression tests to confirm accuracy retention.
- **Inputs:** structured fields from prior stages / user.
- **Outputs:** structured record consumed by the next stage.
- **Tools:** Read, WebSearch/WebFetch (as needed), `tools/harness.py::build_validation_protocol`.
- **Quality gate:** outputs are complete, evidence-linked, and assumptions are explicit.

### `sub-optimization-roadmap`
- **Purpose:** Sequence experiments by expected gain/risk and integration effort.
- **Inputs:** structured fields from prior stages / user.
- **Outputs:** structured record consumed by the next stage.
- **Tools:** Read, WebSearch/WebFetch (as needed), `tools/harness.py::build_roadmap`.
- **Quality gate:** outputs are complete, evidence-linked, and assumptions are explicit.

### `shared-cluster-interface`
- **Purpose:** Define reusable JSON schemas and integration contracts for sibling `ai-ml` cluster skills.
- **Deliverable:** `skills/shared-cluster-interface.md` plus the canonical dataclasses in `tools/harness.py`.

## Evaluation Frameworks
1. **Post-Training Quantization & Quantization-Aware Training** — INT8/INT4 quantization methods (PTQ vs QAT) and their accuracy-recovery trade-offs.
2. **Structured vs unstructured pruning / Lottery Ticket Hypothesis** — Sparsity techniques and the theory of trainable sparse subnetworks.
3. **Knowledge Distillation (Hinton)** — Training a compact student from a larger teacher to retain accuracy at lower cost.
4. **Roofline model / hardware-aware optimization** — Analyzing compute vs memory-bandwidth bounds to target the real bottleneck.
5. **MLPerf / accuracy-efficiency Pareto frontier** — Standardized benchmarking of the accuracy-latency-energy trade-off.

## Scoring Dimensions
- Accuracy retention
- Latency improvement
- Memory footprint
- Energy efficiency
- Hardware compatibility
- Robustness/regression risk

Each dimension is scored 0–100 (or 1–5) with an explicit rationale and at least one cited source or stated assumption. The composite score is a transparent weighted aggregate; weights are disclosed.

## Skill File Format Specification
- Frontmatter: `name` (= `ai-model-quantization-pruning`), `description` (one line).
- Required sections: Role & Persona, Workflow (Harness Flow), Sub-skills Available, Tools, Output Format, Quality Gates.

## E2E Execution Flow
1. Parse request; classify the task and detect missing inputs (ask targeted questions).
2. Run intake sub-skill → structured profile.
3. Sync evidence from the knowledge brain; refresh via WebSearch/WebFetch when available; otherwise signal degraded mode.
4. Run the validation gate — **halt and route out** on red flags.
5. Score against frameworks; record evidence per dimension.
6. Devil's-advocate pass: challenge weakest assumptions, seek disconfirming evidence.
7. Synthesize the deliverable: scored report + prioritized roadmap (effort × impact efficiency).
8. Run quality gates; only then present output.

## SECOND-KNOWLEDGE-BRAIN Integration
- Sources: ArXiv (cs.LG, cs.AR, cs.CV) + the authoritative domain sources listed in `CLAUDE.md`.
- Crawl config and append format are defined in `tools/knowledge_updater.py` and `SECOND-KNOWLEDGE-BRAIN.md`.

## Supporting Tools Spec — `knowledge_updater.py`
- **Inputs:** crawl query list, source URLs, last-run timestamp.
- **Outputs:** appended, de-duplicated, date-stamped entries in `SECOND-KNOWLEDGE-BRAIN.md`.
- **Schedule:** weekly cron.
- **Crawl queries:** `INT4 quantization LLM accuracy`, `structured pruning hardware speedup`, `knowledge distillation edge deployment`, `mixed precision quantization aware training`.
- **Providers:** ArXiv Atom API, domain-page fetch, optional Serper/Bing WebSearch, DuckDuckGo scraper fallback.

## Supporting Tools Spec — `harness.py`
- **Inputs:** JSON `ModelProfile` from intake.
- **Outputs:** Markdown deliverable or a list of clarifying questions.
- **Behavior:** deterministic scoring, technique selection, devil's-advocate review, validation protocol and roadmap generation. No model training or inference is performed.

## Supporting Tools Spec — `validators.py`
- **Inputs:** raw `ModelProfile` dict or produced `Deliverable` dict.
- **Outputs:** `(ok, errors)` tuple.
- **Behavior:** deterministic validation of required fields, numeric ranges, hardware taxonomy, weight sums, dimension coverage and quality gates.

## Quality Gates (must all pass before output)
- Every scored dimension cites a source or states an assumption.
- The applicable safety/compliance gate has passed.
- The devil's-advocate review has been performed and its objections addressed.
- The roadmap items are prioritized by effort/impact efficiency and are actionable.
- Evidence hierarchy respected (systematic review > meta-analysis > RCT/standard > expert opinion > blog).

## Test Scenarios
1. **LLM to edge** — *User:* "Shrink a 7B model for a Jetson" → *Skill:* Recommends quantization + distillation path, scores trade-offs. (**Gate:** Accuracy floor enforced before recommending.)
2. **Vision model latency** — *User:* "CNN too slow on ARM CPU" → *Skill:* Selects structured pruning + INT8, estimates speedup. (**Gate:** Speedup tied to roofline/hardware analysis.)
3. **Accuracy regression** — *User:* "Quantization dropped accuracy 8%" → *Skill:* Diagnoses cause, recommends QAT/calibration fixes. (**Gate:** Validation protocol required.)
4. **Memory limit** — *User:* "Model won't fit in 2GB" → *Skill:* Targets footprint via pruning + low-bit weights. (**Gate:** Footprint budget enforced.)
5. **Benchmark setup** — *User:* "How do I measure this properly?" → *Skill:* Defines MLPerf-style eval and regression tests. (**Gate:** Benchmark methodology cited.)
6. **Degraded mode (offline)** — any of the above with WebSearch/WebFetch unavailable. (**Gate:** degradation disclosed, no fabricated live data.)
7. **Insufficient input** — vague one-line request missing key fields. (**Gate:** intake asks clarifying questions.)
8. **Unsupported hardware** — profile with `target_hardware` outside the taxonomy. (**Gate:** clear rejection.)
9. **Missing calibration/eval** — complete numeric profile but no datasets. (**Gate:** devil's-advocate flags it and validation protocol provides fallbacks.)

## Implementation Notes
Production-grade tooling has been implemented under `tools/` and is exercised by the test suite under `tests/`:

- `tools/harness.py` — deterministic intake, technique selection, multi-dimensional scoring, devil's-advocate review, validation protocol and roadmap generation.
- `tools/validators.py` — deterministic validation of `ModelProfile` and deliverable quality gates.
- `tools/knowledge_updater.py` — ArXiv Atom API, domain-page fetch, optional WebSearch providers (Serper/Bing/DuckDuckGo), de-duplicated date-stamped append, relevance scoring and offline smoke test.
- `tests/test_harness.py`, `tests/test_knowledge_updater.py`, `tests/fixtures.py` — dry-run tests covering all documented scenarios and adversarial cases. No model training, pulling or inference is performed.

All phases are marked 100 % complete in `PROJECT-DEVELOPMENT-PHASE-TRACKING.md`.

## Key Design Decisions
1. Research-first: no scored claim without a citation or explicit assumption.
2. Framework-grounded: scoring uses only the named world-renowned frameworks above.
3. Composable sub-skills (≥3) with explicit gates between stages.
4. Self-improving knowledge brain via the crawl pipeline.
5. Graceful degradation when WebSearch/WebFetch are unavailable.
6. Production helpers: deterministic Python harness and validators for reproducible dry-runs.
