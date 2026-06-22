---
name: ai-model-quantization-pruning__sub-technique-selector
description: Sub-skill of ai-model-quantization-pruning — select a compression strategy (PTQ/QAT, pruning type, distillation) matched to hardware and accuracy floor.
---

## Purpose
Generate a shortlist of evidence-backed compression strategies (single techniques and well-known combinations) that fit the model architecture, target hardware, memory budget and accuracy floor.

## Inputs
- `ModelProfile` produced by `sub-model-intake`.
- `SECOND-KNOWLEDGE-BRAIN.md` entries for trend-sensitive technique comparisons.

## Technique library (reference values)
| ID | Label | Requires | Expected retention | Latency Δ | Memory Δ | Energy Δ | Effort | Evidence tier |
|----|-------|----------|-------------------|-----------|----------|----------|--------|---------------|
| `int8_ptq` | Post-Training Quantization INT8 | `int8` | 0.98 | -35 % | -50 % | -30 % | 1 | framework docs |
| `int8_qat` | Quantization-Aware Training INT8 | `int8` | 0.995 | -35 % | -50 % | -30 % | 3 | peer-reviewed |
| `int4_gptq` | INT4 PTQ (GPTQ/AWQ style) | `int4` | 0.94 | -50 % | -75 % | -40 % | 2 | peer-reviewed |
| `structured_pruning` | Structured channel/filter pruning ~50 % | none (dense-friendly) | 0.96 | -40 % | -50 % | -30 % | 3 | peer-reviewed |
| `unstructured_pruning` | Unstructured magnitude pruning ~80 % | `sparse` | 0.93 | -10 %* | -80 % | -10 %* | 2 | peer-reviewed |
| `distillation` | Knowledge distillation to smaller student | none | 0.97 | -60 % | -60 % | -45 % | 4 | peer-reviewed |

*Unstructured speedup/energy gains require sparse kernels; without them, only memory storage shrinks.

## Architecture-to-technique mapping
| Architecture family | Primary candidates | Secondary candidates | Typical combinations |
|---------------------|--------------------|----------------------|----------------------|
| `transformer` | `int4_gptq`, `int8_ptq`, `distillation` | `int8_qat` | `int4_distillation`, `int8_distillation` |
| `cnn` | `int8_ptq`, `structured_pruning` | `int8_qat`, `distillation` | `int8_ptq_structured`, `int8_qat_structured` |
| `rnn` | `int8_ptq`, `structured_pruning` | `distillation` | `int8_ptq_structured` |
| `unknown` | `int8_ptq` | `int8_qat`, `structured_pruning` | — |

## Procedure
1. Load the technique library from `TECHNIQUE_LIBRARY` in `tools/harness.py`.
2. Generate single-technique candidates for the architecture family.
3. Add family-specific combinations (e.g. `int4_distillation` for transformers).
4. Compute combined expected deltas with bounded compound formulas:
   - `retention_combined = ∏ retention_i`
   - `latency_reduction_combined = 1 − ∏(1 − latency_reduction_i)`
   - `memory_reduction_combined = 1 − ∏(1 − memory_reduction_i)`
   - `energy_reduction_combined = 1 − ∏(1 − energy_reduction_i)`
   - `risk_combined = max(risk_i)`
   - `effort_combined = max(effort_i) + n − 1`
5. **Filter by hard constraints:**
   - Drop any candidate whose expected retention is below `accuracy_floor × 0.95`.
   - Drop any candidate whose projected memory (`baseline_memory × (1 − memory_reduction)`) exceeds `memory_budget × 1.05`.
6. If filtering leaves zero candidates, fall back to the most conservative option (`int8_ptq`) and flag the conflict in findings.

## Outputs
A ranked list of `TechniqueCandidate` records:
```json
[
  {
    "candidate_id": "int4_distillation",
    "label": "INT4 Post-Training Quantization (GPTQ / AWQ style) + Knowledge Distillation to smaller student",
    "techniques": ["int4_gptq", "distillation"],
    "requires": ["int4"],
    "expected_accuracy_retention": 0.912,
    "expected_latency_improvement": 0.80,
    "expected_memory_reduction": 0.90,
    "expected_energy_reduction": 0.67,
    "robustness_risk": 0.35,
    "effort": 5,
    "evidence": "Frantar et al. 2022 GPTQ; Lin et al. 2023 AWQ; Hinton, Vinyals & Dean 2015",
    "evidence_tier": "peer_reviewed_experiment"
  }
]
```

## Quality Gate
- [ ] At least one candidate survives the accuracy-floor filter.
- [ ] Every candidate's `requires` set is checked against `HARDWARE_TAXONOMY`.
- [ ] Evidence source and tier are recorded for every candidate.
- [ ] A fallback path exists when no candidate satisfies all constraints.
