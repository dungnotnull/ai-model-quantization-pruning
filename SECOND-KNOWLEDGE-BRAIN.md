# SECOND-KNOWLEDGE-BRAIN.md — AI Model Quantization & Pruning for Edge AI

> Self-improving domain knowledge base for `ai-model-quantization-pruning` (idea #199). Grown by `tools/knowledge_updater.py`.

## Core Concepts & Frameworks

### Post-Training Quantization & Quantization-Aware Training
INT8/INT4 quantization methods (PTQ vs QAT) and their accuracy-recovery trade-offs.

### Structured vs Unstructured Pruning / Lottery Ticket Hypothesis
Sparsity techniques and the theory of trainable sparse subnetworks.

### Knowledge Distillation (Hinton)
Training a compact student from a larger teacher to retain accuracy at lower cost.

### Roofline Model / Hardware-Aware Optimization
Analyzing compute vs memory-bandwidth bounds to target the real bottleneck.

### MLPerf / Accuracy-Efficiency Pareto Frontier
Standardized benchmarking of the accuracy-latency-energy trade-off.

## Key Research Papers

| Title | Authors | Year | Venue | Link | Relevance |
|-------|---------|------|-------|------|-----------|
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Benoit Jacob et al. | 2018 | CVPR | https://arxiv.org/abs/1712.05877 | Foundational INT8 PTQ/QAT for mobile/edge inference. |
| Data-Free Quantization Through Weight Equalization and Bias Correction | Markus Nagel et al. | 2019 | ICLR | https://arxiv.org/abs/1906.04721 | Improving PTQ accuracy without retraining. |
| GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers | Elias Frantar et al. | 2022 | NeurIPS Workshop | https://arxiv.org/abs/2210.17323 | High-quality INT4/INT3 weight quantization for LLMs. |
| AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration | Ji Lin et al. | 2023 | MLSys | https://arxiv.org/abs/2306.00978 | Protection of salient weights during 4-bit quantization. |
| Learning both Weights and Connections for Efficient Neural Networks | Song Han et al. | 2015 | NeurIPS | https://arxiv.org/abs/1506.02626 | Magnitude pruning and retraining for compression. |
| The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks | Jonathan Frankle & Michael Carbin | 2018 | ICLR | https://arxiv.org/abs/1803.03635 | Theoretical foundation for sparse trainable subnetworks. |
| Distilling the Knowledge in a Neural Network | Geoffrey Hinton, Oriol Vinyals, Jeff Dean | 2015 | NeurIPS Deep Learning Workshop | https://arxiv.org/abs/1503.02531 | Foundational knowledge-distillation paper. |
| Roofline: An Insightful Visual Performance Model for Multicore Architectures | Samuel Williams et al. | 2009 | Communications of the ACM | https://doi.org/10.1145/1498765.1498785 | Hardware-aware bottleneck analysis. |
| MLPerf Inference Benchmark | Vijay Janapa Reddi et al. (MLCommons) | 2020 | arXiv | https://arxiv.org/abs/1911.02549 | Standardized accuracy-latency-energy benchmarking. |
| CMSIS-NN: Efficient Neural Network Kernels for Arm Cortex-M CPUs | Liangzhen Lai et al. | 2018 | MLSys | https://arxiv.org/abs/1801.06601 | INT8 kernel reference for ARM CPUs. |

## State-of-the-Art Methods & Tools
- **LLM quantization:** GPTQ, AWQ, SmoothQuant, LLM.int8() — prefer for transformer edge deployment where INT4 is supported.
- **Vision quantization:** TensorRT INT8, ONNX Runtime, OpenVINO, CMSIS-NN — prefer for CNNs on NVIDIA/ARM/x86.
- **Pruning:** Torch-Pruning, NVIDIA APEX, TensorFlow Model Optimization Toolkit — structured channel pruning is dense-runtime friendly; unstructured pruning needs sparse kernels (cuSPARSE, ARM sparse kernels).
- **Distillation:** Hugging Face Transformers `Trainer` distillation, TinyBERT, DistilBERT, MobileBERT — requires a teacher and training data.
- **Benchmarking:** MLPerf Inference, Perf (Linux), ARM Streamline, NVIDIA Nsight Systems.

Prefer the highest available evidence tier:
`systematic review > meta-analysis > peer-reviewed experiment > industry benchmark > framework documentation > expert opinion > assumption`.

## Authoritative Data Sources
| Source | Why it matters |
|--------|----------------|
| [arXiv cs.LG (efficient ML)](https://arxiv.org/list/cs.LG/recent) | Latest quantization/pruning research. |
| [MLSys proceedings](https://mlsys.org/) | Systems-for-ML research. |
| [NVIDIA TensorRT / developer docs](https://developer.nvidia.com/tensorrt) | Edge-inference optimization guidance. |
| [ARM ML developer resources](https://www.arm.com/developer) | NPU/edge-hardware constraints. |
| [MLPerf benchmarks](https://mlcommons.org/) | Standardized efficiency benchmarks. |

## Analytical Frameworks (used for scoring)
- **Post-Training Quantization & Quantization-Aware Training**
- **Structured vs Unstructured Pruning / Lottery Ticket Hypothesis**
- **Knowledge Distillation (Hinton)**
- **Roofline Model / Hardware-Aware Optimization**
- **MLPerf / Accuracy-Efficiency Pareto Frontier**

Scoring dimensions derived from these frameworks: Accuracy retention, Latency improvement, Memory footprint, Energy efficiency, Hardware compatibility, Robustness/regression risk.

## Self-Update Protocol
- **Crawl sources:** ArXiv (cs.LG, cs.AR, cs.CV) + the authoritative domain sources above.
- **Search queries:**
  - `INT4 quantization LLM accuracy`
  - `structured pruning hardware speedup`
  - `knowledge distillation edge deployment`
  - `mixed precision quantization aware training`
- **Frequency:** weekly (cron).
- **Append format:** `### [YYYY-MM-DD] <title>` with Authors, Venue, Link, Key finding, Relevance score (0–1), Source-hash (dedupe).
- **Dedupe:** skip entries whose normalized URL hash already exists.
- **Tool:** `python tools/knowledge_updater.py --verbose` (run weekly). Use `--dry-run` to preview additions and `--offline` for smoke tests.

## Knowledge Update Log
- **2026-06-18** — Knowledge brain v1 seeded with core frameworks, sources and crawl config for idea #199.
- **2026-06-22** — Seeded with authoritative papers and tools table; production knowledge updater implemented with ArXiv API, domain fetch, WebSearch providers, de-duplication and relevance scoring.
