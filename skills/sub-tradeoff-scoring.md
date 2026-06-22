---
name: ai-model-quantization-pruning__sub-tradeoff-scoring
description: Sub-skill of ai-model-quantization-pruning — score candidate configs on the accuracy/latency/memory/energy Pareto frontier.
---

## Purpose
Turn candidate compression strategies into a comparable, multi-dimensional scorecard that surfaces the accuracy/latency/memory/energy trade-off and the confidence in each estimate.

## Inputs
- List of `TechniqueCandidate` records from `sub-technique-selector`.
- `ModelProfile` for weights, hardware and budgets.

## Scoring dimensions
Each dimension is scored 0–100 and weighted according to `priority_weights` (default below):

| Dimension | Default weight | Score formula | Source of estimate |
|-----------|----------------|---------------|--------------------|
| Accuracy retention | 0.30 | `min(100, expected_retention × 100)` | Technique library / literature |
| Latency improvement | 0.20 | `min(100, expected_latency_reduction × 100)` | Roofline-aware runtime model |
| Memory footprint | 0.20 | `min(100, expected_memory_reduction × 100)` | Parameter/activation storage model |
| Energy efficiency | 0.15 | `min(100, expected_energy_reduction × 100)` | Correlated compute/memory traffic |
| Hardware compatibility | 0.10 | 95 if all `requires` supported; otherwise up to 70 minus 20 per unsupported feature | `HARDWARE_TAXONOMY` |
| Robustness / regression risk | 0.05 | `100 − risk × 100` | Evidence tier + assumption count |

Default weights sum to 1.0. Users may override them, but the six keys must remain and the sum must still be 1.0.

## Composite score
```
composite = Σ (dimension_score × dimension_weight)
```
Round to two decimals. Rank candidates by `(composite, confidence)` descending.

## Confidence calculation
```
confidence = max(0.25, min(0.99, tier_confidence − 0.05 × assumption_count − 0.05 × addressed_objection_count))
```

Evidence-tier base confidence:
- systematic review: 0.95
- meta-analysis: 0.93
- peer-reviewed experiment: 0.88
- industry benchmark: 0.85
- framework documentation: 0.80
- expert opinion: 0.65
- assumption: 0.50

## Evidence hierarchy
Rank evidence quality from strongest to weakest:
1. Systematic review / meta-analysis
2. Peer-reviewed experiment
3. Industry benchmark (e.g. MLPerf)
4. Framework documentation (e.g. TensorRT, CMSIS-NN)
5. Expert opinion
6. Explicit assumption

If only weak evidence is available, flag it in the devil's-advocate review.

## Outputs
```json
{
  "candidate_id": "int4_distillation",
  "dimension_scores": {
    "Accuracy retention": { "score": 91.2, "weight": 0.30, "rationale": "...", "evidence": "...", "assumptions": [...] },
    "Latency improvement": { "score": 80.0, "weight": 0.20, ... },
    "Memory footprint": { "score": 90.0, "weight": 0.20, ... },
    "Energy efficiency": { "score": 67.0, "weight": 0.15, ... },
    "Hardware compatibility": { "score": 95.0, "weight": 0.10, ... },
    "Robustness / regression risk": { "score": 65.0, "weight": 0.05, ... }
  },
  "composite_score": 84.2,
  "confidence": 0.83,
  "addressed_objections": ["OBJ: ... -> MITIGATION: ..."]
}
```

## Quality Gate
- [ ] Every dimension score has either a citation in `evidence` or an explicit list of `assumptions`.
- [ ] Weights sum to 1.0 and cover all six dimensions.
- [ ] Confidence is calculated from evidence tier and assumption count.
- [ ] Top candidate is challenged in the devil's-advocate step before synthesis.
