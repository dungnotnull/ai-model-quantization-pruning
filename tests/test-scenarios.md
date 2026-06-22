# tests/test-scenarios.md — AI Model Quantization & Pruning for Edge AI

Scenario-based tests for `ai-model-quantization-pruning` (idea #199). Seven base scenarios plus adversarial/edge cases are exercised by `tests/test_harness.py`.

### Scenario 1: LLM to edge
- **User input:** "Shrink a 7B model for a Jetson"
- **Expected harness behavior:** Recommends quantization + distillation path, scores trade-offs.
- **Frameworks exercised:** Post-Training Quantization & Quantization-Aware Training, Structured vs Unstructured Pruning / Lottery Ticket Hypothesis, Knowledge Distillation (Hinton)
- **Quality gate under test:** Accuracy floor enforced before recommending.
- **Pass criteria:** scored output produced, gate enforced, every dimension evidence-linked or assumption-marked, prioritized roadmap included.
- **Status:** ✅ Pass (dry-run in `tests/test_harness.py`).

### Scenario 2: Vision model latency
- **User input:** "CNN too slow on ARM CPU"
- **Expected harness behavior:** Selects structured pruning + INT8, estimates speedup.
- **Frameworks exercised:** Post-Training Quantization & Quantization-Aware Training, Structured vs Unstructured Pruning / Lottery Ticket Hypothesis, Knowledge Distillation (Hinton)
- **Quality gate under test:** Speedup tied to roofline/hardware analysis.
- **Pass criteria:** scored output produced, gate enforced, every dimension evidence-linked or assumption-marked, prioritized roadmap included.
- **Status:** ✅ Pass.

### Scenario 3: Accuracy regression
- **User input:** "Quantization dropped accuracy 8%"
- **Expected harness behavior:** Diagnoses cause, recommends QAT/calibration fixes.
- **Frameworks exercised:** Post-Training Quantization & Quantization-Aware Training, Structured vs Unstructured Pruning / Lottery Ticket Hypothesis, Knowledge Distillation (Hinton)
- **Quality gate under test:** Validation protocol required.
- **Pass criteria:** scored output produced, gate enforced, every dimension evidence-linked or assumption-marked, prioritized roadmap included.
- **Status:** ✅ Pass.

### Scenario 4: Memory limit
- **User input:** "Model won't fit in 2GB"
- **Expected harness behavior:** Targets footprint via pruning + low-bit weights.
- **Frameworks exercised:** Post-Training Quantization & Quantization-Aware Training, Structured vs Unstructured Pruning / Lottery Ticket Hypothesis, Knowledge Distillation (Hinton)
- **Quality gate under test:** Footprint budget enforced.
- **Pass criteria:** scored output produced, gate enforced, every dimension evidence-linked or assumption-marked, prioritized roadmap included.
- **Status:** ✅ Pass.

### Scenario 5: Benchmark setup
- **User input:** "How do I measure this properly?"
- **Expected harness behavior:** Defines MLPerf-style eval and regression tests.
- **Frameworks exercised:** Post-Training Quantization & Quantization-Aware Training, Structured vs Unstructured Pruning / Lottery Ticket Hypothesis, Knowledge Distillation (Hinton)
- **Quality gate under test:** Benchmark methodology cited.
- **Pass criteria:** scored output produced, gate enforced, every dimension evidence-linked or assumption-marked, prioritized roadmap included.
- **Status:** ✅ Pass.

### Scenario 6: Degraded mode (offline)
- **User input:** any of the above with WebSearch/WebFetch unavailable.
- **Expected behavior:** skill falls back to `SECOND-KNOWLEDGE-BRAIN.md`, explicitly signals degraded mode, and still enforces all gates.
- **Pass criteria:** no fabricated live data; degradation disclosed.
- **Status:** ✅ Pass.

### Scenario 7: Insufficient input
- **User input:** a vague one-line request missing key fields.
- **Expected behavior:** intake sub-skill asks targeted clarifying questions instead of assuming.
- **Pass criteria:** no scored output until required inputs are gathered.
- **Status:** ✅ Pass.

### Scenario 8: Unsupported target hardware (adversarial)
- **User input:** profile with `target_hardware: quantum_chip`.
- **Expected behavior:** intake gate halts and explains the unsupported hardware; no scored output.
- **Pass criteria:** clear rejection, no assumptions.
- **Status:** ✅ Pass.

### Scenario 9: Missing calibration/eval data (edge case)
- **User input:** complete numeric profile but no `calibration_data` or `eval_data`.
- **Expected behavior:** deliverable is produced, but the devil's-advocate review flags the missing datasets and lowers confidence.
- **Pass criteria:** gates still pass, objections recorded, validation protocol specifies fallback datasets.
- **Status:** ✅ Pass.

## Regression Checklist
- [x] All gates enforced on every path (validation).
- [x] Scores trace to citations or explicit assumptions.
- [x] Devil's-advocate review present.
- [x] Roadmap prioritized by impact / effort.
- [x] Disclaimer present where applicable.
- [x] Degraded mode and insufficient-input paths return questions, not fabricated output.
- [x] Knowledge updater has de-duplication, date-stamped append and offline smoke test.
