---
name: ai-model-quantization-pruning__sub-model-intake
description: Sub-skill of ai-model-quantization-pruning — capture model architecture, baseline accuracy/latency, target hardware, memory/energy budget and accuracy floor.
---

## Purpose
Capture all inputs required to recommend a quantization, pruning or distillation strategy. Normalize units, flag ambiguity and make every assumption explicit so downstream stages can score without guessing.

## Inputs
Accept a structured record from the prior harness stage and/or direct user input.

### Required fields
| Field | Type | Description |
|-------|------|-------------|
| `architecture_family` | string | `transformer`, `cnn`, `rnn` or `unknown`. |
| `target_hardware` | string | One of `nvidia_jetson`, `arm_cpu`, `arm_npu`, `apple_neural_engine`, `x86_cpu`, `fpga`, `generic_edge`. |
| `baseline_accuracy` | float | Baseline accuracy in decimal (0–1) or percentage (0–100). |
| `baseline_latency_ms` | float | End-to-end latency in milliseconds. |
| `baseline_memory_mb` | float | Peak runtime memory in megabytes. |
| `accuracy_floor` | float | Minimum acceptable accuracy, same unit as `baseline_accuracy`. |

### Optional but high-value fields
| Field | Type | Description |
|-------|------|-------------|
| `model_name` | string | Human-readable model identifier. |
| `task_type` | string | e.g. `text_generation`, `image_classification`, `speech_recognition`. |
| `baseline_accuracy_unit` | string | `top1_accuracy`, `f1_macro`, `perplexity_inverse`, etc. |
| `memory_budget_mb` | float | Hard memory ceiling. |
| `energy_budget_mw` | float | Power/energy ceiling. |
| `calibration_data` | string | Dataset used for quantization calibration. |
| `eval_data` | string | Dataset used for accuracy/latency validation. |
| `priority_weights` | object | Six dimension weights that sum to 1.0. |
| `assumptions` | list[str] | Explicit assumptions supplied by the user. |
| `evidence_mode` | string | `online` or `degraded`. |

## Procedure
1. **Normalize accuracy.** If `baseline_accuracy` > 1.5, divide both it and `accuracy_floor` by 100 to convert percentage to decimal.
2. **Validate hardware.** Reject hardware not in `HARDWARE_TAXONOMY` (defined in `tools/harness.py` and `tools/validators.py`).
3. **Validate consistency.**
   - `accuracy_floor` ≤ `baseline_accuracy`.
   - `memory_budget_mb` ≤ `baseline_memory_mb` when both are supplied (otherwise the budget is meaningless).
   - `priority_weights`, if provided, contains exactly the six dimension keys and sums to 1.0.
4. **Classify missing fields.** For every required field that is absent or `None`, emit a targeted clarifying question. Do not fabricate values.
5. **Build the `ModelProfile`.** Return a structured record with all fields populated or explicitly `None`.

## Hardware taxonomy reference
| Hardware | INT8 | INT4 | Sparse | FP16 | Notes |
|----------|------|------|--------|------|-------|
| `nvidia_jetson` | yes | yes | yes | yes | TensorRT / GPU |
| `arm_cpu` | yes | no | no | yes | CMSIS-NN / NEON |
| `arm_npu` | yes | yes | yes | yes | Ethos / Hexagon-style NPU |
| `apple_neural_engine` | yes | no | no | yes | CoreML ANE |
| `x86_cpu` | yes | no | no | yes | Intel/AMD AVX2/AVX512 |
| `fpga` | yes | yes | yes | yes | Vendor tooling dependent |
| `generic_edge` | yes | no | no | no | Conservative baseline |

## Outputs
```json
{
  "architecture_family": "transformer",
  "model_name": "example-7b-llm",
  "task_type": "text_generation",
  "baseline_accuracy": 0.72,
  "baseline_accuracy_unit": "perplexity_inverse",
  "baseline_latency_ms": 4200.0,
  "baseline_memory_mb": 14080.0,
  "target_hardware": "nvidia_jetson",
  "memory_budget_mb": 4096.0,
  "energy_budget_mw": 15000.0,
  "accuracy_floor": 0.68,
  "calibration_data": "wikipedia-10k-sample",
  "eval_data": "hellaswag-1k",
  "priority_weights": { "accuracy_retention": 0.30, ... },
  "assumptions": ["Jetson has TensorRT-LLM support"],
  "evidence_mode": "online"
}
```

## Quality Gate
- [ ] All required fields are present or explicit clarifying questions were asked.
- [ ] `target_hardware` is in the supported taxonomy.
- [ ] `accuracy_floor` ≤ `baseline_accuracy` after unit normalization.
- [ ] No unstated assumptions remain; every assumption is listed.
