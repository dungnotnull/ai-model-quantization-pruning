# 🤖⚡ AI Model Quantization & Pruning for Edge AI

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/tests-20%2F20%20passing-brightgreen.svg" alt="Tests">
  <img src="https://img.shields.io/badge/status-production--ready-success.svg" alt="Status">
  <img src="https://img.shields.io/badge/idea-%23199-blueviolet.svg" alt="Idea #199">
  <img src="https://img.shields.io/badge/cluster-AI%2FML%20Systems-orange.svg" alt="AI/ML Systems">
</p>

<p align="center">
  <b>Research-first, evidence-based decision support for shrinking neural networks without unacceptable accuracy loss.</b>
</p>

<p align="center">
  <i>Quantization · Pruning · Distillation · Roofline-aware scoring · MLPerf-style validation</i>
</p>

---

## 🎯 What is this?

This is a **production-grade harness skill** for the **AI / ML Systems** cluster. It recommends and evaluates compression strategies—quantization, pruning, and knowledge distillation—for edge deployment, scoring each candidate on a transparent accuracy/latency/memory/energy/robustness trade-off.

> **Decision-support, not a silver bullet.** Every recommendation must be validated against your own model, data, hardware, and safety/compliance requirements before acting.

The project is intentionally **model-free**: it does not pull, train, or run neural networks. Instead, it provides deterministic scoring, validation protocols, and prioritized roadmaps that an engineer can execute in their own training/inference environment.

---

## ✨ Highlights

- **Research-first workflow** — every scored claim traces to a named paper, framework, or explicit assumption.
- **6-dimension scoring** — accuracy, latency, memory, energy, hardware compatibility, robustness.
- **Devil's-advocate review** — built-in challenge pass that lowers confidence and records mitigations.
- **Hardware-aware** — taxonomy for Jetson, ARM CPU/NPU, Apple Neural Engine, x86, FPGA, and generic edge.
- **Self-improving knowledge brain** — weekly crawler for ArXiv + authoritative domain sources.
- **Deterministic dry-run tooling** — `harness.py` and `validators.py` with full unit-test coverage.
- **Cross-skill interfaces** — reusable intake/scoring/roadmap contracts for the `ai-ml` cluster.

---

## 🏗️ Architecture

```
User request
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  1. Intake        →  sub-model-intake  →  ModelProfile            │
│  2. Evidence      →  SECOND-KNOWLEDGE-BRAIN.md + WebSearch       │
│  3. Gate          →  requirement validation (halt on red flags)   │
│  4. Scoring       →  sub-technique-selector                       │
│                   →  sub-tradeoff-scoring                         │
│  5. Challenge     →  devil's-advocate review                       │
│  6. Synthesis     →  sub-validation-protocol                     │
│                   →  sub-optimization-roadmap                    │
│  7. Output        →  scored report + prioritized roadmap        │
└─────────────────────────────────────────────────────────────────┘
```

### Evaluation Frameworks

| Framework | Why it matters | Representative source |
|-----------|----------------|----------------------|
| **Post-Training Quantization (PTQ) & Quantization-Aware Training (QAT)** | INT8/INT4 accuracy-recovery trade-offs | Jacob et al. CVPR 2018; Nagel et al. ICLR 2019 |
| **Structured vs Unstructured Pruning / Lottery Ticket Hypothesis** | Sparsity and trainable sparse subnetworks | Han et al. NeurIPS 2015; Frankle & Carbin ICLR 2018 |
| **Knowledge Distillation** | Compact student from larger teacher | Hinton, Vinyals & Dean 2015 |
| **Roofline Model** | Compute vs memory-bandwidth bottleneck analysis | Williams et al. CACM 2009 |
| **MLPerf / Pareto Frontier** | Standardized accuracy-latency-energy benchmarking | MLCommons |

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/dungnotnull/ai-model-quantization-pruning.git
cd ai-model-quantization-pruning
pip install -r requirements.txt
```

Optional: install with `pyproject.toml`:

```bash
pip install -e .
```

### 2. Run a dry-run scenario

Create a JSON intake, e.g. `request.json`:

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
  "eval_data": "hellaswag-1k"
}
```

Run the harness:

```bash
python tools/harness.py -i request.json -o deliverable.md --mode online
```

You will get a full Markdown report:
- Summary with composite score and confidence
- Per-dimension scores with evidence and assumptions
- Ranked candidate list
- Prioritized roadmap (impact / effort)
- Validation protocol and reproducibility checklist

### 3. Validate the quality gates

```bash
python -m unittest discover tests -v
```

Expected output: **20 tests OK**.

### 4. Update the knowledge brain (weekly cron)

```bash
# Dry run (no writes)
python tools/knowledge_updater.py --dry-run --verbose

# Real update
python tools/knowledge_updater.py --verbose

# Offline smoke test
python tools/knowledge_updater.py --offline
```

---

## 📁 Project Structure

```
ai-model-quantization-pruning/
├── CLAUDE.md                              # Skill overview and metadata
├── PROJECT-detail.md                      # Full technical specification
├── PROJECT-DEVELOPMENT-PHASE-TRACKING.md  # Phase tracker (all phases ✅)
├── SECOND-KNOWLEDGE-BRAIN.md              # Living domain knowledge base
├── README.md                              # This file
├── requirements.txt                       # Runtime dependencies
├── pyproject.toml                         # Package metadata
│
├── skills/
│   ├── main.md                            # Master harness
│   ├── sub-model-intake.md                # Input schema and validation
│   ├── sub-technique-selector.md          # Compression strategy selection
│   ├── sub-tradeoff-scoring.md            # Multi-dimensional scoring
│   ├── sub-validation-protocol.md         # Regression tests and thresholds
│   ├── sub-optimization-roadmap.md        # Prioritized action roadmap
│   └── shared-cluster-interface.md        # Reusable ai-ml cluster contracts
│
├── tools/
│   ├── harness.py                         # Deterministic scoring engine
│   ├── validators.py                      # Gate validation utilities
│   └── knowledge_updater.py               # Weekly knowledge-brain crawler
│
└── tests/
    ├── fixtures.py                        # 9 scenario input profiles
    ├── test_harness.py                    # 14 dry-run harness tests
    ├── test_knowledge_updater.py          # 6 knowledge updater unit tests
    └── test-scenarios.md                  # Human-readable scenario catalog
```

---

## 🧪 Test Scenarios

| # | Scenario | Gate under test | Status |
|---|----------|-----------------|--------|
| 1 | Shrink a 7B LLM for Jetson | Accuracy floor enforced | ✅ |
| 2 | CNN too slow on ARM CPU | Roofline/hardware analysis | ✅ |
| 3 | Quantization dropped accuracy 8% | Validation protocol required | ✅ |
| 4 | Model won't fit in 2GB | Footprint budget enforced | ✅ |
| 5 | How do I measure this properly? | MLPerf methodology cited | ✅ |
| 6 | Degraded/offline mode | No fabricated live data | ✅ |
| 7 | Insufficient input | Clarifying questions, no assumptions | ✅ |
| 8 | Unsupported hardware (adversarial) | Clear rejection | ✅ |
| 9 | Missing calibration/eval data | Objections recorded, fallback protocol | ✅ |

All scenarios pass their gates in the dry-run test suite. No real model execution is performed.

---

## 🛡️ Quality Gates

Every deliverable must pass these gates before output:

- [x] Intake complete or clarifying questions asked.
- [x] Inputs validated against baseline, budget, and hardware taxonomy.
- [x] Every dimension cites a source or states an assumption.
- [x] Evidence hierarchy respected.
- [x] Devil's-advocate review performed and objections addressed.
- [x] Roadmap prioritized by `impact / effort` with prerequisites.
- [x] Validation protocol defines regression tests and acceptance thresholds.
- [x] Disclaimer present.

If any gate fails, the harness halts and reports the failure instead of fabricating output.

---

## 🧠 Knowledge Brain Pipeline

The knowledge brain stays current via `tools/knowledge_updater.py`:

1. **ArXiv** — Atom API queries for `cs.LG`, `cs.AR`, `cs.CV`.
2. **Domain sources** — TensorRT, ARM, MLCommons, MLSys.
3. **WebSearch** — Serper, Bing, or DuckDuckGo fallback (no key required).
4. **Parse** — title, authors, date, URL, abstract.
5. **Score** — keyword relevance + recency.
6. **Append** — scored, de-duplicated, date-stamped entries to `SECOND-KNOWLEDGE-BRAIN.md`.

Use `--dry-run` to preview, `--offline` to smoke-test without network.

---

## 🔧 Configuration

### Hardware taxonomy

Supported targets and feature flags:

| Hardware | INT8 | INT4 | Sparse | FP16 | Notes |
|----------|------|------|--------|------|-------|
| `nvidia_jetson` | ✅ | ✅ | ✅ | ✅ | TensorRT / GPU |
| `arm_cpu` | ✅ | ❌ | ❌ | ✅ | CMSIS-NN / NEON |
| `arm_npu` | ✅ | ✅ | ✅ | ✅ | Ethos / Hexagon-style NPU |
| `apple_neural_engine` | ✅ | ❌ | ❌ | ✅ | CoreML ANE |
| `x86_cpu` | ✅ | ❌ | ❌ | ✅ | Intel/AMD AVX2/AVX512 |
| `fpga` | ✅ | ✅ | ✅ | ✅ | Vendor tooling dependent |
| `generic_edge` | ✅ | ❌ | ❌ | ❌ | Conservative baseline |

### Priority weights

Default scoring weights (overrideable, must sum to 1.0):

| Dimension | Weight |
|-----------|--------|
| Accuracy retention | 0.30 |
| Latency improvement | 0.20 |
| Memory footprint | 0.20 |
| Energy efficiency | 0.15 |
| Hardware compatibility | 0.10 |
| Robustness / regression risk | 0.05 |

---

## 🤝 Cross-Skill Reuse

Sibling skills in the `ai-ml` cluster can reuse:

- **Intake pattern** — `ModelProfile` schema and `validate_profile`.
- **Scoring pattern** — 6-dimension weighted scoring with evidence/assumptions.
- **Roadmap pattern** — `impact / effort` prioritization with prerequisites.
- **Quality-gate pattern** — gate checklist and devil's-advocate review.
- **Knowledge-brain pattern** — markdown brain + weekly crawler.

See `skills/shared-cluster-interface.md` for JSON schemas and contracts.

---

## 📜 License

This project is released under the **MIT License** — see `LICENSE` if included, otherwise consider it permissively open for research and production use.

---

## 🙏 Citation

If you use this skill or its scoring framework in research, please cite the foundational works it builds upon:

- Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018.
- Nagel et al., *Data-Free Quantization Through Weight Equalization and Bias Correction*, ICLR 2019.
- Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, 2022.
- Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*, MLSys 2023.
- Han et al., *Learning both Weights and Connections for Efficient Neural Networks*, NeurIPS 2015.
- Frankle & Carbin, *The Lottery Ticket Hypothesis*, ICLR 2018.
- Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network*, 2015.
- Williams et al., *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM 2009.
- MLCommons, *MLPerf Inference Benchmark*.

---

<p align="center">
  Built for the AI / ML Systems cluster · Idea #199 · Ready for production dry-run and open-source release.
</p>
