#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
harness.py — production-grade decision-support harness for ai-model-quantization-pruning.

This module does NOT train, pull, or run neural networks. It encodes the
research-first workflow described in the skill: intake, evidence-aware technique
selection, multi-dimensional scoring, devil's-advocate review, validation
protocol design, and roadmap generation. It is intended to be invoked by the
skill's main stage and by the dry-run test suite.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants and reference tables
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS: Dict[str, float] = {
    "accuracy_retention": 0.30,
    "latency_improvement": 0.20,
    "memory_footprint": 0.20,
    "energy_efficiency": 0.15,
    "hardware_compatibility": 0.10,
    "robustness_risk": 0.05,
}

EVIDENCE_HIERARCHY = [
    "systematic_review",
    "meta_analysis",
    "peer_reviewed_experiment",
    "industry_benchmark",
    "framework_documentation",
    "expert_opinion",
    "assumption",
]

HARDWARE_TAXONOMY: Dict[str, Dict[str, Any]] = {
    "nvidia_jetson": {"int8": True, "int4": True, "sparse": True, "fp16": True, "notes": "TensorRT/GPU"},
    "arm_cpu": {"int8": True, "int4": False, "sparse": False, "fp16": True, "notes": "CMSIS-NN / NEON"},
    "arm_npu": {"int8": True, "int4": True, "sparse": True, "fp16": True, "notes": "Ethos/hexagon-style NPU"},
    "apple_neural_engine": {"int8": True, "int4": False, "sparse": False, "fp16": True, "notes": "CoreML ANE"},
    "x86_cpu": {"int8": True, "int4": False, "sparse": False, "fp16": True, "notes": "Intel/AMD AVX2/AVX512"},
    "fpga": {"int8": True, "int4": True, "sparse": True, "fp16": True, "notes": "Vendor tooling dependent"},
    "generic_edge": {"int8": True, "int4": False, "sparse": False, "fp16": False, "notes": "Conservative baseline"},
}

ARCHITECTURE_FAMILIES = {
    "transformer": {"primary": ["int4_gptq", "int8_ptq", "distillation"], "secondary": ["int8_qat"]},
    "cnn": {"primary": ["int8_ptq", "structured_pruning"], "secondary": ["int8_qat", "distillation"]},
    "rnn": {"primary": ["int8_ptq", "structured_pruning"], "secondary": ["distillation"]},
    "unknown": {"primary": ["int8_ptq"], "secondary": ["int8_qat", "structured_pruning"]},
}

EVIDENCE_TIER_CONFIDENCE = {
    "systematic_review": 0.95,
    "meta_analysis": 0.93,
    "peer_reviewed_experiment": 0.88,
    "industry_benchmark": 0.85,
    "framework_documentation": 0.80,
    "expert_opinion": 0.65,
    "assumption": 0.50,
}

TECHNIQUE_LIBRARY: Dict[str, Dict[str, Any]] = {
    "int8_ptq": {
        "label": "Post-Training Quantization INT8",
        "requires": {"int8"},
        "accuracy_retention": 0.98,
        "latency_improvement": 0.35,
        "memory_reduction": 0.50,
        "energy_reduction": 0.30,
        "robustness_risk": 0.15,
        "effort": 1,
        "evidence": "Jacob et al. 2018 CVPR; TensorRT/ONNX Runtime INT8 kernels",
        "evidence_tier": "framework_documentation",
    },
    "int8_qat": {
        "label": "Quantization-Aware Training INT8",
        "requires": {"int8"},
        "accuracy_retention": 0.995,
        "latency_improvement": 0.35,
        "memory_reduction": 0.50,
        "energy_reduction": 0.30,
        "robustness_risk": 0.25,
        "effort": 3,
        "evidence": "Nagel et al. 2019 Data-Free Quantization; PyTorch QAT",
        "evidence_tier": "peer_reviewed_experiment",
    },
    "int4_gptq": {
        "label": "INT4 Post-Training Quantization (GPTQ / AWQ style)",
        "requires": {"int4"},
        "accuracy_retention": 0.94,
        "latency_improvement": 0.50,
        "memory_reduction": 0.75,
        "energy_reduction": 0.40,
        "robustness_risk": 0.35,
        "effort": 2,
        "evidence": "Frantar et al. 2022 GPTQ; Lin et al. 2023 AWQ",
        "evidence_tier": "peer_reviewed_experiment",
    },
    "structured_pruning": {
        "label": "Structured (channel/filter) Pruning ~50 %",
        "requires": set(),
        "accuracy_retention": 0.96,
        "latency_improvement": 0.40,
        "memory_reduction": 0.50,
        "energy_reduction": 0.30,
        "robustness_risk": 0.30,
        "effort": 3,
        "evidence": "Han et al. 2015; Lottery Ticket Hypothesis (Frankle & Carbin 2018)",
        "evidence_tier": "peer_reviewed_experiment",
    },
    "unstructured_pruning": {
        "label": "Unstructured Magnitude Pruning ~80 %",
        "requires": {"sparse"},
        "accuracy_retention": 0.93,
        "latency_improvement": 0.10,
        "memory_reduction": 0.80,
        "energy_reduction": 0.10,
        "robustness_risk": 0.50,
        "effort": 2,
        "evidence": "Han et al. 2015; sparse inference only with sparse kernels",
        "evidence_tier": "peer_reviewed_experiment",
    },
    "distillation": {
        "label": "Knowledge Distillation to smaller student",
        "requires": set(),
        "accuracy_retention": 0.97,
        "latency_improvement": 0.60,
        "memory_reduction": 0.60,
        "energy_reduction": 0.45,
        "robustness_risk": 0.35,
        "effort": 4,
        "evidence": "Hinton, Vinyals & Dean 2015; Born-again networks",
        "evidence_tier": "peer_reviewed_experiment",
    },
}

TECHNIQUE_COMBINATIONS: Dict[str, List[str]] = {
    "int8_ptq_structured": ["int8_ptq", "structured_pruning"],
    "int8_qat_structured": ["int8_qat", "structured_pruning"],
    "int4_distillation": ["int4_gptq", "distillation"],
    "int8_distillation": ["int8_ptq", "distillation"],
}

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ModelProfile:
    """Structured intake record."""
    architecture_family: str  # transformer, cnn, rnn, unknown
    model_name: Optional[str] = None
    task_type: Optional[str] = None
    baseline_accuracy: Optional[float] = None  # 0-1 or 0-100 depending on metric
    baseline_accuracy_unit: str = "accuracy"
    baseline_latency_ms: Optional[float] = None
    baseline_memory_mb: Optional[float] = None
    target_hardware: str = "generic_edge"
    memory_budget_mb: Optional[float] = None
    energy_budget_mw: Optional[float] = None
    accuracy_floor: Optional[float] = None  # minimum acceptable metric; same unit as baseline
    priority_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    calibration_data: Optional[str] = None
    eval_data: Optional[str] = None
    assumptions: List[str] = field(default_factory=list)
    evidence_mode: str = "online"  # "online" or "degraded"

    def completeness_score(self) -> float:
        required = [
            self.architecture_family,
            self.target_hardware,
            self.baseline_accuracy,
            self.baseline_latency_ms,
            self.baseline_memory_mb,
            self.accuracy_floor,
        ]
        return sum(1.0 for r in required if r is not None) / len(required)


@dataclass
class TechniqueCandidate:
    candidate_id: str
    label: str
    techniques: List[str]
    requires: set
    expected_accuracy_retention: float  # 0-1
    expected_latency_improvement: float  # 0-1 reduction in latency
    expected_memory_reduction: float  # 0-1 reduction in footprint
    expected_energy_reduction: float  # 0-1 reduction in energy
    robustness_risk: float  # 0-1
    effort: int  # 1-5
    evidence: str
    evidence_tier: str
    assumptions: List[str] = field(default_factory=list)


@dataclass
class DimensionScore:
    name: str
    score: float  # 0-100
    weight: float
    rationale: str
    evidence: str
    assumptions: List[str]


@dataclass
class ScoredCandidate:
    candidate: TechniqueCandidate
    dimension_scores: Dict[str, DimensionScore]
    composite_score: float
    confidence: float
    addressed_objections: List[str]


@dataclass
class RoadmapItem:
    phase: int
    action: str
    technique: str
    effort: int  # 1-5
    impact: int  # 1-5
    risk: int  # 1-5
    prerequisites: List[str]
    priority_score: float
    rationale: str


@dataclass
class ValidationProtocol:
    calibration_dataset: str
    eval_dataset: str
    regression_tests: List[str]
    acceptance_thresholds: Dict[str, Any]
    reproducibility_steps: List[str]


@dataclass
class Deliverable:
    summary: str
    confidence: float
    mode: str
    profile: Dict[str, Any]
    dimension_scores: Dict[str, Any]
    candidates: List[Dict[str, Any]]
    findings: List[str]
    roadmap: List[Dict[str, Any]]
    validation_protocol: Dict[str, Any]
    sources: List[str]
    assumptions: List[str]
    disclaimer: str


class GateError(Exception):
    """Raised when a quality gate fails."""

# ---------------------------------------------------------------------------
# Intake helpers
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = [
    "architecture_family",
    "target_hardware",
    "baseline_accuracy",
    "baseline_latency_ms",
    "baseline_memory_mb",
    "accuracy_floor",
]

OPTIONAL_BUT_HIGH_VALUE_FIELDS = [
    "baseline_accuracy_unit",
    "model_name",
    "task_type",
    "memory_budget_mb",
    "energy_budget_mw",
    "calibration_data",
    "eval_data",
]


def run_intake(raw: Dict[str, Any]) -> Tuple[ModelProfile, List[str]]:
    """Normalize raw user input into a ModelProfile and a list of clarifying questions."""
    questions: List[str] = []
    missing = [f for f in REQUIRED_FIELDS if f not in raw or raw[f] is None]

    if missing:
        field_prompts = {
            "architecture_family": "What is the model architecture family (transformer, cnn, rnn, other)?",
            "target_hardware": "What is the target edge hardware (nvidia_jetson, arm_cpu, arm_npu, apple_neural_engine, x86_cpu, fpga, generic_edge)?",
            "baseline_accuracy": "What is the current baseline accuracy (as a decimal or percentage with unit)?",
            "baseline_latency_ms": "What is the current end-to-end latency in milliseconds?",
            "baseline_memory_mb": "What is the current peak memory footprint in MB?",
            "accuracy_floor": "What is the minimum acceptable accuracy floor (same unit as baseline accuracy)?",
        }
        questions = [field_prompts.get(f, f"Please provide {f}") for f in missing]

    profile = ModelProfile(
        architecture_family=raw.get("architecture_family", "unknown"),
        model_name=raw.get("model_name"),
        task_type=raw.get("task_type"),
        baseline_accuracy=float(raw["baseline_accuracy"]) if raw.get("baseline_accuracy") is not None else None,
        baseline_accuracy_unit=raw.get("baseline_accuracy_unit", "accuracy"),
        baseline_latency_ms=float(raw["baseline_latency_ms"]) if raw.get("baseline_latency_ms") is not None else None,
        baseline_memory_mb=float(raw["baseline_memory_mb"]) if raw.get("baseline_memory_mb") is not None else None,
        target_hardware=raw.get("target_hardware", "generic_edge"),
        memory_budget_mb=float(raw["memory_budget_mb"]) if raw.get("memory_budget_mb") is not None else None,
        energy_budget_mw=float(raw["energy_budget_mw"]) if raw.get("energy_budget_mw") is not None else None,
        accuracy_floor=float(raw["accuracy_floor"]) if raw.get("accuracy_floor") is not None else None,
        priority_weights={**DEFAULT_WEIGHTS, **(raw.get("priority_weights") or {})},
        calibration_data=raw.get("calibration_data"),
        eval_data=raw.get("eval_data"),
        assumptions=list(raw.get("assumptions", [])),
        evidence_mode=raw.get("evidence_mode", "online"),
    )

    # Normalize accuracy to decimal if needed
    if profile.baseline_accuracy is not None and profile.baseline_accuracy > 1.5:
        profile.baseline_accuracy = profile.baseline_accuracy / 100.0
    if profile.accuracy_floor is not None and profile.accuracy_floor > 1.5:
        profile.accuracy_floor = profile.accuracy_floor / 100.0

    # Validate hardware
    if profile.target_hardware not in HARDWARE_TAXONOMY:
        questions.append(
            f"Target hardware '{profile.target_hardware}' is not in the supported taxonomy. "
            "Use one of: " + ", ".join(HARDWARE_TAXONOMY.keys())
        )

    return profile, questions

# ---------------------------------------------------------------------------
# Technique selection
# ---------------------------------------------------------------------------

def _aggregate_combination(tech_ids: List[str]) -> Dict[str, Any]:
    specs = [TECHNIQUE_LIBRARY[t] for t in tech_ids]
    requires = set().union(*(s["requires"] for s in specs))
    # Multiplicative retention; bounded compound latency/memory/energy
    retention = math.prod(s["accuracy_retention"] for s in specs)
    latency = 1.0 - math.prod(1.0 - s["latency_improvement"] for s in specs)
    memory = 1.0 - math.prod(1.0 - s["memory_reduction"] for s in specs)
    energy = 1.0 - math.prod(1.0 - s["energy_reduction"] for s in specs)
    risk = max(s["robustness_risk"] for s in specs)
    effort = max(s["effort"] for s in specs) + len(tech_ids) - 1
    evidence = "; ".join(s["evidence"] for s in specs)
    # Combined tier is the weakest (lowest confidence) among sources
    tier = min((s["evidence_tier"] for s in specs), key=lambda t: EVIDENCE_TIER_CONFIDENCE[t])
    label = " + ".join(s["label"] for s in specs)
    return {
        "requires": requires,
        "accuracy_retention": retention,
        "latency_improvement": latency,
        "memory_reduction": memory,
        "energy_reduction": energy,
        "robustness_risk": risk,
        "effort": effort,
        "evidence": evidence,
        "evidence_tier": tier,
        "label": label,
    }


def select_techniques(profile: ModelProfile) -> List[TechniqueCandidate]:
    """Generate candidate compression strategies matched to the profile."""
    family = profile.architecture_family if profile.architecture_family in ARCHITECTURE_FAMILIES else "unknown"
    primary = ARCHITECTURE_FAMILIES[family]["primary"]
    secondary = ARCHITECTURE_FAMILIES[family]["secondary"]

    candidates: List[TechniqueCandidate] = []
    seen_ids = set()

    def add(tech_ids: Sequence[str], cid: str):
        if cid in seen_ids:
            return
        seen_ids.add(cid)
        agg = _aggregate_combination(list(tech_ids))
        candidates.append(
            TechniqueCandidate(
                candidate_id=cid,
                label=agg["label"],
                techniques=list(tech_ids),
                requires=agg["requires"],
                expected_accuracy_retention=agg["accuracy_retention"],
                expected_latency_improvement=agg["latency_improvement"],
                expected_memory_reduction=agg["memory_reduction"],
                expected_energy_reduction=agg["energy_reduction"],
                robustness_risk=agg["robustness_risk"],
                effort=agg["effort"],
                evidence=agg["evidence"],
                evidence_tier=agg["evidence_tier"],
            )
        )

    for t in primary + secondary:
        add([t], t)

    if family == "transformer":
        add(TECHNIQUE_COMBINATIONS["int4_distillation"], "int4_distillation")
        add(TECHNIQUE_COMBINATIONS["int8_distillation"], "int8_distillation")
    elif family == "cnn":
        add(TECHNIQUE_COMBINATIONS["int8_ptq_structured"], "int8_ptq_structured")
        add(TECHNIQUE_COMBINATIONS["int8_qat_structured"], "int8_qat_structured")

    # Enforce accuracy floor: drop candidates that cannot plausibly retain it
    if profile.accuracy_floor is not None:
        candidates = [
            c for c in candidates
            if c.expected_accuracy_retention >= profile.accuracy_floor * 0.95
        ]

    # Memory-budget guard: rough estimate of expected footprint
    if profile.baseline_memory_mb and profile.memory_budget_mb:
        candidates = [
            c for c in candidates
            if profile.baseline_memory_mb * (1.0 - c.expected_memory_reduction) <= profile.memory_budget_mb * 1.05
        ]

    # If nothing survived, keep at least conservative PTQ to avoid empty set
    if not candidates:
        add(["int8_ptq"], "int8_ptq")

    return candidates

# ---------------------------------------------------------------------------
# Scoring engine
# ---------------------------------------------------------------------------

def _hardware_compat_score(candidate: TechniqueCandidate, profile: ModelProfile) -> Tuple[float, List[str]]:
    hw = HARDWARE_TAXONOMY.get(profile.target_hardware, HARDWARE_TAXONOMY["generic_edge"])
    unsupported = []
    for req in candidate.requires:
        if not hw.get(req):
            unsupported.append(req)
    if unsupported:
        score = max(10.0, 70.0 - 20.0 * len(unsupported))
        return score, [f"Hardware '{profile.target_hardware}' lacks declared support for: {', '.join(unsupported)}"]
    return 95.0, []


def _compute_confidence(tier: str, assumptions: List[str]) -> float:
    base = EVIDENCE_TIER_CONFIDENCE.get(tier, 0.60)
    penalty = 0.05 * len(assumptions)
    return max(0.25, min(0.99, base - penalty))


def score_tradeoffs(profile: ModelProfile, candidates: List[TechniqueCandidate]) -> List[ScoredCandidate]:
    """Score every candidate across the six dimensions and return a ranked list."""
    scored: List[ScoredCandidate] = []
    for cand in candidates:
        assumptions = list(cand.assumptions)
        hw_score, hw_assumptions = _hardware_compat_score(cand, profile)
        assumptions.extend(hw_assumptions)

        ds: Dict[str, DimensionScore] = {}
        ds["accuracy_retention"] = DimensionScore(
            name="Accuracy retention",
            score=min(100.0, cand.expected_accuracy_retention * 100.0),
            weight=profile.priority_weights["accuracy_retention"],
            rationale=(
                f"Expected retention {cand.expected_accuracy_retention:.1%} vs floor "
                f"{profile.accuracy_floor:.1%}." if profile.accuracy_floor else
                f"Expected retention {cand.expected_accuracy_retention:.1%}."
            ),
            evidence=cand.evidence,
            assumptions=["Assumes representative calibration/eval sets."] + assumptions,
        )
        ds["latency_improvement"] = DimensionScore(
            name="Latency improvement",
            score=min(100.0, cand.expected_latency_improvement * 100.0),
            weight=profile.priority_weights["latency_improvement"],
            rationale=f"Expected latency reduction {cand.expected_latency_improvement:.1%}.",
            evidence=cand.evidence,
            assumptions=["Assumes optimized runtime and kernel support on target hardware."],
        )
        ds["memory_footprint"] = DimensionScore(
            name="Memory footprint",
            score=min(100.0, cand.expected_memory_reduction * 100.0),
            weight=profile.priority_weights["memory_footprint"],
            rationale=f"Expected memory reduction {cand.expected_memory_reduction:.1%}.",
            evidence=cand.evidence,
            assumptions=["Assumes weight/activation storage dominates footprint."],
        )
        ds["energy_efficiency"] = DimensionScore(
            name="Energy efficiency",
            score=min(100.0, cand.expected_energy_reduction * 100.0),
            weight=profile.priority_weights["energy_efficiency"],
            rationale=f"Expected energy reduction {cand.expected_energy_reduction:.1%}.",
            evidence=cand.evidence,
            assumptions=["Assumes energy correlates with compute and memory traffic."],
        )
        ds["hardware_compatibility"] = DimensionScore(
            name="Hardware compatibility",
            score=hw_score,
            weight=profile.priority_weights["hardware_compatibility"],
            rationale="Derived from HARDWARE_TAXONOMY support matrix.",
            evidence="HARDWARE_TAXONOMY in tools/harness.py; TensorRT / CMSIS-NN / CoreML docs.",
            assumptions=hw_assumptions,
        )
        ds["robustness_risk"] = DimensionScore(
            name="Robustness / regression risk",
            score=max(0.0, 100.0 - cand.robustness_risk * 100.0),
            weight=profile.priority_weights["robustness_risk"],
            rationale=f"Risk estimate {cand.robustness_risk:.0%}; robustness score = 100 - risk.",
            evidence=cand.evidence,
            assumptions=["Assumes thorough regression testing is performed."],
        )

        composite = sum(s.score * s.weight for s in ds.values())
        confidence = _compute_confidence(cand.evidence_tier, assumptions)

        scored.append(
            ScoredCandidate(
                candidate=cand,
                dimension_scores=ds,
                composite_score=round(composite, 2),
                confidence=round(confidence, 2),
                addressed_objections=[],
            )
        )

    return sorted(scored, key=lambda s: (s.composite_score, s.confidence), reverse=True)

# ---------------------------------------------------------------------------
# Devil's advocate
# ---------------------------------------------------------------------------

def devils_advocate(scored: List[ScoredCandidate], profile: ModelProfile) -> List[ScoredCandidate]:
    """Challenge each candidate and adjust confidence; record addressed objections."""
    for s in scored:
        objections: List[str] = []
        c = s.candidate
        if profile.accuracy_floor and c.expected_accuracy_retention < profile.accuracy_floor:
            objections.append(
                "Expected accuracy retention is below the stated floor; candidate should be rejected unless floor is relaxed."
            )
        if any(req not in HARDWARE_TAXONOMY.get(profile.target_hardware, {}) or
               not HARDWARE_TAXONOMY.get(profile.target_hardware, {}).get(req) for req in c.requires):
            objections.append(
                "Candidate relies on hardware features not confirmed for the target; latency/memory gains may not materialize."
            )
        if not profile.calibration_data:
            objections.append(
                "No calibration dataset specified; quantization accuracy could degrade on out-of-distribution inputs."
            )
        if not profile.eval_data:
            objections.append(
                "No eval dataset specified; latency and accuracy claims cannot be validated."
            )
        if s.confidence < 0.70:
            objections.append(
                "Confidence is below 0.70 because evidence tier is weak or assumptions are numerous."
            )
        if "unstructured" in c.techniques:
            objections.append(
                "Unstructured sparsity rarely yields wall-clock speedup without sparse kernels; verify target runtime."
            )
        if "distillation" in c.techniques:
            objections.append(
                "Distillation requires a teacher, student architecture choice, and training data; effort is often underestimated."
            )

        if not objections:
            objections.append(
                "No red-flag objections; however, all expected gains remain assumptions until measured on target hardware."
            )

        s.addressed_objections = [
            f"OBJ: {obj} -> MITIGATION: flag in validation protocol and reduce confidence if unverified."
            for obj in objections
        ]
        s.confidence = round(max(0.25, s.confidence - 0.05 * max(0, len(objections) - 1)), 2)

    return scored


# ---------------------------------------------------------------------------
# Validation protocol builder
# ---------------------------------------------------------------------------

def build_validation_protocol(profile: ModelProfile, selected: TechniqueCandidate) -> ValidationProtocol:
    """Define a reproducible validation plan for the selected candidate."""
    calibration = profile.calibration_data or "Representative subset of training/validation data (required for quantization)."
    eval_dataset = profile.eval_data or "Hold-out test set that matches production distribution."

    thresholds: Dict[str, Any] = {
        "accuracy_floor": profile.accuracy_floor,
        "memory_budget_mb": profile.memory_budget_mb,
        "latency_budget_ms": None,
        "accuracy_regression_max": 0.01,  # 1 pp if decimal
    }

    tests = [
        "Baseline measurement (fp32/baseline) on eval_dataset with 3 seeds or runs.",
        "Compressed-model measurement on same eval_dataset with identical warmup and batch size.",
        "Per-layer numerical sanity checks (weight/activation ranges).",
        "End-to-end latency distribution (p50, p95, p99) and peak memory via profiler.",
        "Accuracy regression test vs baseline; fail if delta exceeds configured threshold.",
        "Adversarial / out-of-distribution smoke test on a small held-out shard.",
    ]

    if "int4" in selected.label.lower() or "int8" in selected.label.lower():
        tests.append("Calibration set sensitivity sweep (128, 512, 1024 samples).")
    if "pruning" in selected.label.lower():
        tests.append("Sparsity pattern verification and kernel speedup micro-benchmark.")
    if "distillation" in selected.label.lower():
        tests.append("Student-teacher agreement and final-student-only eval.")

    reproducibility = [
        "Pin framework, runtime, and driver versions.",
        "Record random seeds, batch size, input shape, and warmup iterations.",
        "Log hardware power profile if energy is a success metric.",
        "Archive model artifacts, calibration data hash, and evaluation script.",
    ]

    return ValidationProtocol(
        calibration_dataset=calibration,
        eval_dataset=eval_dataset,
        regression_tests=tests,
        acceptance_thresholds=thresholds,
        reproducibility_steps=reproducibility,
    )

# ---------------------------------------------------------------------------
# Roadmap builder
# ---------------------------------------------------------------------------

def build_roadmap(selected: TechniqueCandidate, scored: ScoredCandidate) -> List[RoadmapItem]:
    """Build a ranked list of actions. Priority = impact / effort (impact-per-unit-effort)."""
    items: List[RoadmapItem] = []

    items.append(RoadmapItem(
        phase=0,
        action="Lock intake, gather calibration/eval datasets, and confirm hardware capabilities.",
        technique="intake",
        effort=1,
        impact=5,
        risk=1,
        prerequisites=["Completed model profile"],
        priority_score=5.0 / 1.0,
        rationale="Garbage-in-garbage-out guard; cheap and high leverage.",
    ))

    if "int8_ptq" in selected.techniques:
        items.append(RoadmapItem(
            phase=1,
            action="Apply INT8 post-training quantization and measure baseline delta.",
            technique="int8_ptq",
            effort=selected.effort,
            impact=4,
            risk=2,
            prerequisites=["Calibration dataset"],
            priority_score=4.0 / max(1, selected.effort),
            rationale="Low-risk, often 2x footprint reduction; gate on accuracy regression.",
        ))

    if "structured_pruning" in selected.techniques:
        items.append(RoadmapItem(
            phase=2,
            action="Run structured channel/filter pruning to target hardware-friendly sparsity.",
            technique="structured_pruning",
            effort=3,
            impact=4,
            risk=3,
            prerequisites=["INT8 baseline or fp32 checkpoint", "Eval dataset"],
            priority_score=4.0 / 3.0,
            rationale="Speedup depends on dense kernel handling; validate on device.",
        ))

    if "int4_gptq" in selected.techniques:
        items.append(RoadmapItem(
            phase=2,
            action="Apply INT4 weight-only quantization (GPTQ/AWQ) and verify perplexity/accuracy.",
            technique="int4_gptq",
            effort=2,
            impact=5,
            risk=3,
            prerequisites=["Calibration dataset", "INT8 baseline"],
            priority_score=5.0 / 2.0,
            rationale="Highest footprint reduction for transformers; sensitive to calibration quality.",
        ))

    if "int8_qat" in selected.techniques:
        items.append(RoadmapItem(
            phase=2,
            action="Retrain with quantization-aware training if PTQ fails accuracy floor.",
            technique="int8_qat",
            effort=4,
            impact=5,
            risk=2,
            prerequisites=["Training pipeline", "Labeled dataset", "PTQ baseline"],
            priority_score=5.0 / 4.0,
            rationale="Best accuracy recovery but requires training budget.",
        ))

    if "distillation" in selected.techniques:
        items.append(RoadmapItem(
            phase=3,
            action="Distill a smaller student architecture from the teacher.",
            technique="distillation",
            effort=5,
            impact=5,
            risk=4,
            prerequisites=["Teacher checkpoint", "Student architecture", "Unlabeled/labeled data"],
            priority_score=5.0 / 5.0,
            rationale="Largest latency gains but longest integration cycle.",
        ))

    items.append(RoadmapItem(
        phase=4,
        action="Run full validation protocol, fix regressions, and archive reproducibility bundle.",
        technique="validation",
        effort=2,
        impact=5,
        risk=1,
        prerequisites=["Compressed artifact", "Eval dataset", "Target hardware"],
        priority_score=5.0 / 2.0,
        rationale="Gate before production; cheap relative to risk avoided.",
    ))

    items.sort(key=lambda i: (-i.priority_score, i.risk, i.phase))
    return items

# ---------------------------------------------------------------------------
# Quality gates
# ---------------------------------------------------------------------------

def run_quality_gate(
    profile: ModelProfile,
    scored: List[ScoredCandidate],
    roadmap: List[RoadmapItem],
    protocol: ValidationProtocol,
    disclaimer: str,
) -> None:
    """Raise GateError if any mandatory gate is not satisfied."""
    failures: List[str] = []

    if profile.completeness_score() < 1.0:
        failures.append("Intake is incomplete; missing required fields must be requested, not assumed.")

    if not scored:
        failures.append("No scored candidates were produced.")
    else:
        top = scored[0]
        for name, ds in top.dimension_scores.items():
            if not ds.evidence and not ds.assumptions:
                failures.append(f"Dimension '{name}' lacks both evidence and assumptions.")
            if ds.assumptions and not all(a.lower().startswith("assumes") or "assumption" in a.lower() for a in ds.assumptions):
                failures.append(f"Dimension '{name}' has assumptions that are not explicitly marked.")

        if not top.addressed_objections:
            failures.append("Devil's-advocate review was not performed for the top candidate.")

    if not roadmap:
        failures.append("Roadmap is empty.")
    else:
        scores = [i.priority_score for i in roadmap]
        if scores != sorted(scores, reverse=True):
            failures.append("Roadmap is not prioritized by impact-per-effort (priority_score).")
        if not all(i.prerequisites for i in roadmap):
            failures.append("Every roadmap item must list prerequisites.")

    if not protocol.regression_tests:
        failures.append("Validation protocol must define regression tests.")

    if not disclaimer or "validate" not in disclaimer.lower():
        failures.append("Disclaimer must remind the user to validate recommendations in their own context.")

    if failures:
        raise GateError("Quality gate failed:\n" + "\n".join(f"- {f}" for f in failures))


# ---------------------------------------------------------------------------
# Synthesis and report
# ---------------------------------------------------------------------------

def synthesize_deliverable(
    profile: ModelProfile,
    scored: List[ScoredCandidate],
) -> Deliverable:
    """Generate the final scored report."""
    if not scored:
        raise GateError("No candidates available for synthesis.")

    top = scored[0]
    protocol = build_validation_protocol(profile, top.candidate)
    roadmap = build_roadmap(top.candidate, top)

    disclaimer = (
        "Recommendations are evidence-based decision support, not guaranteed outcomes. "
        "Validate every compression choice against your own model, data, hardware, and safety/compliance requirements before acting."
    )

    run_quality_gate(profile, scored, roadmap, protocol, disclaimer)

    findings: List[str] = []
    findings.append(
        f"Top candidate '{top.candidate.label}' scores {top.composite_score:.1f}/100 "
        f"with confidence {top.confidence:.2f}."
    )
    if profile.accuracy_floor:
        if top.candidate.expected_accuracy_retention >= profile.accuracy_floor:
            findings.append("Accuracy floor is satisfied by the top candidate.")
        else:
            findings.append("WARNING: top candidate does not meet the accuracy floor; consider relaxing constraints or using QAT/distillation.")
    if profile.memory_budget_mb and profile.baseline_memory_mb:
        projected = profile.baseline_memory_mb * (1.0 - top.candidate.expected_memory_reduction)
        findings.append(f"Projected memory {projected:.1f} MB vs budget {profile.memory_budget_mb:.1f} MB.")

    for obj in top.addressed_objections[:3]:
        findings.append(f"Devil's-advocate flag: {obj}")

    findings.append(
        "Evaluation follows MLPerf-style methodology: warm-up, repeated runs, "
        "p50/p95/p99 latency, peak memory profiling, and accuracy regression checks."
    )

    sources = sorted({c.candidate.evidence for c in scored})

    assumptions = []
    for c in scored[:3]:
        for ds in c.dimension_scores.values():
            assumptions.extend(ds.assumptions)
    assumptions = sorted(set(assumptions))

    dimension_scores_out = {
        ds.name: {
            "score": ds.score,
            "weight": ds.weight,
            "rationale": ds.rationale,
            "evidence": ds.evidence,
            "assumptions": ds.assumptions,
        }
        for name, ds in top.dimension_scores.items()
    }

    candidates_out = [
        {
            "rank": i + 1,
            "id": c.candidate.candidate_id,
            "label": c.candidate.label,
            "composite_score": c.composite_score,
            "confidence": c.confidence,
            "expected_accuracy_retention": c.candidate.expected_accuracy_retention,
            "expected_latency_improvement": c.candidate.expected_latency_improvement,
            "expected_memory_reduction": c.candidate.expected_memory_reduction,
            "expected_energy_reduction": c.candidate.expected_energy_reduction,
        }
        for i, c in enumerate(scored)
    ]

    return Deliverable(
        summary=(
            f"{top.candidate.label} is the highest-ranked compression strategy for "
            f"{profile.architecture_family} on {profile.target_hardware} "
            f"(composite {top.composite_score:.1f}, confidence {top.confidence:.2f})."
        ),
        confidence=top.confidence,
        mode=profile.evidence_mode,
        profile={k: v for k, v in asdict(profile).items() if v is not None},
        dimension_scores=dimension_scores_out,
        candidates=candidates_out,
        findings=findings,
        roadmap=[asdict(r) for r in roadmap],
        validation_protocol=asdict(protocol),
        sources=sources,
        assumptions=assumptions,
        disclaimer=disclaimer,
    )


def run_harness(raw_input: Dict[str, Any]) -> Tuple[ModelProfile, Optional[Deliverable], List[str]]:
    """End-to-end harness. Returns (profile, deliverable_or_None, clarifying_questions)."""
    profile, questions = run_intake(raw_input)
    if questions:
        return profile, None, questions

    if profile.target_hardware not in HARDWARE_TAXONOMY:
        return profile, None, [f"Unsupported target_hardware '{profile.target_hardware}'."]

    candidates = select_techniques(profile)
    scored = score_tradeoffs(profile, candidates)
    scored = devils_advocate(scored, profile)
    deliverable = synthesize_deliverable(profile, scored)
    return profile, deliverable, []

# ---------------------------------------------------------------------------
# Markdown report formatter (for human-readable deliverables)
# ---------------------------------------------------------------------------

def format_markdown(deliverable: Deliverable) -> str:
    lines: List[str] = [
        "# AI Model Quantization & Pruning Recommendation",
        "",
        f"**Mode:** {deliverable.mode}",
        f"**Confidence:** {deliverable.confidence:.2f}",
        "",
        "## Summary",
        deliverable.summary,
        "",
        "## Dimension Scores (top candidate)",
        "| Dimension | Score | Weight | Rationale | Evidence | Assumptions |",
        "|-----------|-------|--------|-----------|----------|-------------|",
    ]
    for name, ds in deliverable.dimension_scores.items():
        lines.append(
            f"| {name} | {ds['score']:.1f} | {ds['weight']:.2f} | {ds['rationale']} | {ds['evidence']} | {', '.join(ds['assumptions'])} |"
        )
    lines.append("")
    lines.append("## Candidate Ranking")
    lines.append("| Rank | Candidate | Composite | Confidence | Acc. Retention | Latency | Memory | Energy |")
    lines.append("|------|-----------|-----------|------------|----------------|---------|--------|--------|")
    for c in deliverable.candidates[:5]:
        lines.append(
            f"| {c['rank']} | {c['label']} | {c['composite_score']:.1f} | {c['confidence']:.2f} | "
            f"{c['expected_accuracy_retention']:.1%} | {c['expected_latency_improvement']:.1%} | "
            f"{c['expected_memory_reduction']:.1%} | {c['expected_energy_reduction']:.1%} |"
        )
    lines.append("")
    lines.append("## Key Findings")
    for f in deliverable.findings:
        lines.append(f"- {f}")
    lines.append("")
    lines.append("## Prioritized Roadmap")
    lines.append("| Phase | Action | Effort | Impact | Risk | Priority (impact/effort) | Prerequisites |")
    lines.append("|-------|--------|--------|--------|------|--------------------------|---------------|")
    for r in deliverable.roadmap:
        lines.append(
            f"| {r['phase']} | {r['action']} | {r['effort']} | {r['impact']} | {r['risk']} | {r['priority_score']:.2f} | {', '.join(r['prerequisites'])} |"
        )
    lines.append("")
    lines.append("## Validation Protocol")
    proto = deliverable.validation_protocol
    lines.append(f"- **Calibration dataset:** {proto['calibration_dataset']}")
    lines.append(f"- **Evaluation dataset:** {proto['eval_dataset']}")
    lines.append("- **Regression tests:**")
    for t in proto['regression_tests']:
        lines.append(f"  - {t}")
    lines.append("- **Reproducibility steps:**")
    for s in proto['reproducibility_steps']:
        lines.append(f"  - {s}")
    lines.append("")
    lines.append("## Sources")
    for s in deliverable.sources:
        lines.append(f"- {s}")
    lines.append("")
    lines.append("## Assumptions")
    for a in deliverable.assumptions:
        lines.append(f"- {a}")
    lines.append("")
    lines.append(f"## Disclaimer\n{deliverable.disclaimer}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ai-model-quantization-pruning harness runner")
    parser.add_argument("--input", "-i", required=True, help="JSON file with model profile / user request")
    parser.add_argument("--output", "-o", default="deliverable.md", help="Output markdown file")
    parser.add_argument("--mode", choices=["online", "degraded"], default="online", help="Evidence mode")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    with open(args.input, "r", encoding="utf-8-sig") as f:
        raw = json.load(f)
    raw["evidence_mode"] = args.mode

    profile, deliverable, questions = run_harness(raw)
    if questions:
        out = {
            "status": "clarification_needed",
            "questions": questions,
            "profile": {k: v for k, v in asdict(profile).items() if v is not None},
        }
        Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
        logger.info("Clarifying questions written to %s", args.output)
        return 2

    md = format_markdown(deliverable)
    Path(args.output).write_text(md, encoding="utf-8")
    logger.info("Deliverable written to %s", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
