---
name: ai-model-quantization-pruning__sub-validation-protocol
description: Sub-skill of ai-model-quantization-pruning — define calibration/eval datasets and regression tests to confirm accuracy retention.
---

## Purpose
Define a reproducible, MLPerf-style validation plan for the selected compression strategy. The protocol confirms that the recommended optimization actually meets the accuracy, latency, memory and robustness targets on the target hardware.

## Inputs
- Selected `TechniqueCandidate` from `sub-tradeoff-scoring`.
- `ModelProfile` for calibration/eval dataset names and acceptance thresholds.

## Dataset requirements
- **Calibration dataset** — representative of the production input distribution; required for any quantization step. If missing, fall back to: "Representative subset of training/validation data (required for quantization)."
- **Evaluation dataset** — held-out, production-matching distribution. If missing, fall back to: "Hold-out test set that matches production distribution."
- Both datasets must be versioned or hashed for reproducibility.

## Core regression tests (always included)
1. Baseline measurement (fp32/baseline) on `eval_data` with 3 seeds or runs.
2. Compressed-model measurement on the same `eval_data` with identical warmup and batch size.
3. Per-layer numerical sanity checks (weight/activation ranges).
4. End-to-end latency distribution (p50, p95, p99) and peak memory via profiler.
5. Accuracy regression test vs baseline; fail if delta exceeds the configured threshold.
6. Adversarial / out-of-distribution smoke test on a small held-out shard.

## Technique-specific additions
| Selected technique | Additional test |
|--------------------|-----------------|
| `int8` / `int4` quantization | Calibration-set sensitivity sweep (128, 512, 1024 samples). |
| Any pruning | Sparsity pattern verification and kernel speedup micro-benchmark. |
| Distillation | Student-teacher agreement and final-student-only eval. |

## Acceptance thresholds
```json
{
  "accuracy_floor": 0.68,
  "memory_budget_mb": 4096.0,
  "latency_budget_ms": null,
  "accuracy_regression_max": 0.01
}
```
- `accuracy_floor` is the minimum acceptable metric.
- `memory_budget_mb` is the hard memory ceiling.
- `latency_budget_ms` is optional; set only when a concrete latency target exists.
- `accuracy_regression_max` is the maximum allowed absolute drop vs baseline (decimal).

## Reproducibility checklist
1. Pin framework, runtime and driver versions.
2. Record random seeds, batch size, input shape and warmup iterations.
3. Log hardware power profile if energy is a success metric.
4. Archive model artifacts, calibration data hash and evaluation script.

## Outputs
```json
{
  "calibration_dataset": "wikipedia-10k-sample",
  "eval_dataset": "hellaswag-1k",
  "regression_tests": [...],
  "acceptance_thresholds": { "accuracy_floor": 0.68, ... },
  "reproducibility_steps": [...]
}
```

## Quality Gate
- [ ] Regression tests cover baseline, compressed, latency distribution, memory peak and accuracy regression.
- [ ] Calibration and evaluation datasets are named.
- [ ] Acceptance thresholds are explicit and tied to the profile.
- [ ] Reproducibility steps are documented.
