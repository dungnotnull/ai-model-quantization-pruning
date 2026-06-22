# CLAUDE.md — AI Model Quantization & Pruning for Edge AI

**Skill name:** `ai-model-quantization-pruning`
**Source idea:** #199 (ideas.md)
**Cluster:** AI / ML Systems (`ai-ml`)
**Tagline:** Optimizes neural networks for edge deployment via quantization, pruning and distillation, scored on accuracy-latency-memory trade-offs.
**Current phase:** Phase 5 — Integration & Cross-Skill Wiring (100 % complete)

## Problem This Skill Solves
Deploying models on constrained edge hardware requires shrinking them without unacceptable accuracy loss. This skill recommends and evaluates quantization, pruning and distillation strategies against the target hardware, scoring the accuracy/latency/memory/energy trade-off.

## Harness Flow Summary
1. **Intake** → `sub-model-intake` gathers structured inputs.
2. **Research / evidence sync** → consult `SECOND-KNOWLEDGE-BRAIN.md`; refresh via WebSearch/WebFetch when available.
3. **Gate** → requirement validation runs before analysis.
4. **Analysis / scoring** → `sub-technique-selector` scores against the named frameworks.
5. **Challenge** → devil's-advocate review stress-tests assumptions and evidence.
6. **Synthesize** → `sub-validation-protocol` produces the scored deliverable + prioritized roadmap.

**Quality gate:** the devil's-advocate review MUST pass before output; every scored claim must trace to a cited source or stated assumption.

## Sub-skills
- `skills/sub-model-intake.md` — Capture model architecture, baseline accuracy/latency, target hardware, memory/energy budget and accuracy floor.
- `skills/sub-technique-selector.md` — Select a compression strategy (PTQ/QAT, pruning type, distillation) matched to hardware and accuracy floor.
- `skills/sub-tradeoff-scoring.md` — Score candidate configs on the accuracy/latency/memory/energy Pareto frontier.
- `skills/sub-validation-protocol.md` — Define calibration/eval datasets and regression tests to confirm accuracy retention.
- `skills/sub-optimization-roadmap.md` — Sequence experiments by expected gain/risk and integration effort.
- `skills/shared-cluster-interface.md` — Reusable intake/scoring/roadmap contracts for the `ai-ml` cluster.

## Evaluation Frameworks (world-renowned, citable)
- **Post-Training Quantization & Quantization-Aware Training** — INT8/INT4 quantization methods (PTQ vs QAT) and their accuracy-recovery trade-offs.
- **Structured vs unstructured pruning / Lottery Ticket Hypothesis** — Sparsity techniques and the theory of trainable sparse subnetworks.
- **Knowledge Distillation (Hinton)** — Training a compact student from a larger teacher to retain accuracy at lower cost.
- **Roofline model / hardware-aware optimization** — Analyzing compute vs memory-bandwidth bounds to target the real bottleneck.
- **MLPerf / accuracy-efficiency Pareto frontier** — Standardized benchmarking of the accuracy-latency-energy trade-off.

## Tools Required
- `WebSearch`, `WebFetch` — live evidence and trend updates (graceful degradation to the knowledge brain when unavailable).
- `Read`, `Write` — load the knowledge brain; emit the deliverable.
- `Bash` — run `tools/knowledge_updater.py` (ArXiv + domain + WebSearch pipeline).
- `tools/harness.py` — deterministic scoring/orchestration helper.
- `tools/validators.py` — deterministic validation of intake and deliverable gates.

## Knowledge Sources
- **ArXiv / academic categories:** cs.LG, cs.AR, cs.CV
- [arXiv cs.LG (efficient ML)](https://arxiv.org/list/cs.LG/recent) — Latest quantization/pruning research.
- [MLSys proceedings](https://mlsys.org/) — Systems-for-ML research.
- [NVIDIA TensorRT / developer docs](https://developer.nvidia.com/tensorrt) — Edge-inference optimization guidance.
- [ARM ML developer resources](https://www.arm.com/developer) — NPU/edge-hardware constraints.
- [MLPerf benchmarks](https://mlcommons.org/) — Standardized efficiency benchmarks.

## Supporting Tools
- `tools/knowledge_updater.py` — ArXiv + WebSearch + domain-source pipeline that grows `SECOND-KNOWLEDGE-BRAIN.md` (recommended weekly cron). Supports `--dry-run` and `--offline` smoke tests.
- `tools/harness.py` — end-to-end harness runner for deterministic dry-run scoring and roadmap generation.

## Active Development Tasks
All active tasks are complete. The project is ready for production dry-run and weekly knowledge-brain updates.
- [x] Scaffold all required deliverables
- [x] Define frameworks, sub-skills and scoring dimensions
- [x] Author knowledge brain v1 and crawl pipeline
- [x] Expand knowledge brain via authoritative seed references
- [x] Add adversarial/edge-case test scenarios beyond the initial 5

## Related Root Docs
- `PROJECT-detail.md` — full technical spec
- `PROJECT-DEVELOPMENT-PHASE-TRACKING.md` — phase roadmap
- `SECOND-KNOWLEDGE-BRAIN.md` — living domain knowledge base
