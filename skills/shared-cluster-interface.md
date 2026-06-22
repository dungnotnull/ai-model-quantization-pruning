---
name: ai-model-quantization-pruning__shared-cluster-interface
description: Cross-skill integration contract for the ai-ml cluster — reusable intake, scoring and roadmap patterns from ai-model-quantization-pruning.
---

## Purpose
Document the reusable interfaces produced by `ai-model-quantization-pruning` so sibling skills in the `ai-ml` cluster can adopt the same intake, scoring and roadmap patterns without reinventing them.

## Reusable patterns

### 1. Intake pattern (`ModelProfile`)
A canonical structured record with required and optional fields, validation rules, hardware taxonomy and explicit assumptions. Sibling skills can reuse this by importing `run_intake` from `tools/harness.py` or mirroring the schema.

**Contract:**
- Required fields: `architecture_family`, `target_hardware`, `baseline_accuracy`, `baseline_latency_ms`, `baseline_memory_mb`, `accuracy_floor`.
- Optional fields: `model_name`, `task_type`, `baseline_accuracy_unit`, `memory_budget_mb`, `energy_budget_mw`, `calibration_data`, `eval_data`, `priority_weights`, `assumptions`, `evidence_mode`.
- Validation helpers: `tools/validators.py::validate_profile`.

### 2. Scoring pattern (`ScoredCandidate`)
Six-dimension weighted scoring with mandatory evidence/assumption annotation.

**Contract:**
- Dimensions: Accuracy retention, Latency improvement, Memory footprint, Energy efficiency, Hardware compatibility, Robustness / regression risk.
- Output: `composite_score` (0–100), `confidence` (0–1), per-dimension rationale/evidence/assumptions.
- Helper: `tools/harness.py::score_tradeoffs`.

### 3. Roadmap pattern (`RoadmapItem`)
`priority_score = impact / effort` with prerequisites and risk.

**Contract:**
- Schema: `phase`, `action`, `technique`, `effort` (1–5), `impact` (1–5), `risk` (1–5), `prerequisites`, `priority_score`, `rationale`.
- Sorting: descending `priority_score`; ties broken by lower risk, then earlier phase.
- Helper: `tools/harness.py::build_roadmap`.

### 4. Quality-gate pattern
Every sibling skill should enforce:
- Intake completeness before analysis.
- Every scored claim cites a source or states an assumption.
- A devil's-advocate review that records objections and mitigations.
- A prioritized, actionable roadmap.
- A validation protocol with regression tests.
- A disclaimer reminding the user to validate independently.

### 5. Knowledge-brain pattern
- Maintain a `SECOND-KNOWLEDGE-BRAIN.md` markdown file with authoritative references, analytical frameworks and a self-update protocol.
- Run `tools/knowledge_updater.py` weekly to append scored, de-duplicated, date-stamped entries.

## JSON schemas (excerpt)
See the sub-skill files for full examples. The canonical schemas are also encoded as dataclasses in:
- `tools/harness.py::ModelProfile`, `TechniqueCandidate`, `ScoredCandidate`, `RoadmapItem`, `ValidationProtocol`, `Deliverable`.
- `tools/validators.py::validate_profile`, `validate_deliverable`.

## Reuse checklist for sibling skills
- [ ] Import or copy the `ModelProfile` schema and validation rules.
- [ ] Import or copy the six-dimension scoring rubric and evidence hierarchy.
- [ ] Import or copy the `impact / effort` roadmap prioritization.
- [ ] Run the same quality gates before output.
- [ ] Cite `ai-model-quantization-pruning` as the source of the shared interface.
