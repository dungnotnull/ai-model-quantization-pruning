#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validators.py — reusable validation utilities for the ai-model-quantization-pruning harness.

This module performs deterministic checks on intake records and deliverables.
It contains no model training or inference code.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

HARDWARE_TAXONOMY = {
    "nvidia_jetson",
    "arm_cpu",
    "arm_npu",
    "apple_neural_engine",
    "x86_cpu",
    "fpga",
    "generic_edge",
}

ARCHITECTURE_FAMILIES = {"transformer", "cnn", "rnn", "unknown"}

REQUIRED_FIELDS = [
    "architecture_family",
    "target_hardware",
    "baseline_accuracy",
    "baseline_latency_ms",
    "baseline_memory_mb",
    "accuracy_floor",
]


def validate_profile(raw: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate a raw intake record. Returns (ok, error_messages)."""
    errors: List[str] = []

    for field in REQUIRED_FIELDS:
        if field not in raw or raw[field] is None:
            errors.append(f"Missing required field: {field}")

    if raw.get("architecture_family") not in ARCHITECTURE_FAMILIES:
        errors.append(
            f"architecture_family must be one of {sorted(ARCHITECTURE_FAMILIES)}"
        )

    if raw.get("target_hardware") not in HARDWARE_TAXONOMY:
        errors.append(
            f"target_hardware must be one of {sorted(HARDWARE_TAXONOMY)}"
        )

    numeric_fields = [
        "baseline_accuracy",
        "baseline_latency_ms",
        "baseline_memory_mb",
        "accuracy_floor",
        "memory_budget_mb",
        "energy_budget_mw",
    ]
    for field in numeric_fields:
        if field in raw and raw[field] is not None:
            try:
                value = float(raw[field])
            except (TypeError, ValueError):
                errors.append(f"{field} must be numeric")
                continue
            if value < 0:
                errors.append(f"{field} must be non-negative")

    if "baseline_accuracy" in raw and "accuracy_floor" in raw:
        try:
            baseline = float(raw["baseline_accuracy"])
            floor = float(raw["accuracy_floor"])
            # Normalize percentage-style values
            if baseline > 1.5:
                baseline /= 100.0
            if floor > 1.5:
                floor /= 100.0
            if floor > baseline:
                errors.append("accuracy_floor cannot exceed baseline_accuracy")
        except (TypeError, ValueError):
            pass

    weights = raw.get("priority_weights") or {}
    expected = {
        "accuracy_retention",
        "latency_improvement",
        "memory_footprint",
        "energy_efficiency",
        "hardware_compatibility",
        "robustness_risk",
    }
    if weights:
        if set(weights.keys()) != expected:
            errors.append(f"priority_weights keys must exactly match {sorted(expected)}")
        if not (0.99 <= sum(weights.values()) <= 1.01):
            errors.append("priority_weights must sum to 1.0")

    return len(errors) == 0, errors


def validate_deliverable(deliverable: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate a produced deliverable against the quality gates."""
    errors: List[str] = []

    if not deliverable.get("summary"):
        errors.append("Deliverable is missing summary.")

    dimension_scores = deliverable.get("dimension_scores") or {}
    expected_dimensions = {
        "Accuracy retention",
        "Latency improvement",
        "Memory footprint",
        "Energy efficiency",
        "Hardware compatibility",
        "Robustness / regression risk",
    }
    missing_dims = expected_dimensions - set(dimension_scores.keys())
    if missing_dims:
        errors.append(f"Missing dimension scores: {sorted(missing_dims)}")

    for name, ds in dimension_scores.items():
        if not ds.get("evidence") and not ds.get("assumptions"):
            errors.append(f"Dimension '{name}' lacks evidence and assumptions.")
        if ds.get("score") is None:
            errors.append(f"Dimension '{name}' has no score.")

    candidates = deliverable.get("candidates") or []
    if not candidates:
        errors.append("No candidates in deliverable.")

    roadmap = deliverable.get("roadmap") or []
    if not roadmap:
        errors.append("Roadmap is empty.")
    else:
        scores = [r.get("priority_score") for r in roadmap]
        if scores != sorted(scores, reverse=True):
            errors.append("Roadmap is not sorted by descending priority_score.")

    protocol = deliverable.get("validation_protocol") or {}
    if not protocol.get("regression_tests"):
        errors.append("Validation protocol has no regression tests.")

    disclaimer = deliverable.get("disclaimer", "")
    if "validate" not in disclaimer.lower():
        errors.append("Disclaimer must remind the user to validate recommendations.")

    return len(errors) == 0, errors
