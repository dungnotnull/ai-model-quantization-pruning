#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Example request fixtures for dry-running the ai-model-quantization-pruning harness.

These are NOT real model profiles; they are realistic synthetic inputs used by
the test suite to exercise every gate, scoring dimension, and degraded-mode path.
"""

LLM_JETSON = {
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
    "assumptions": ["Jetson has TensorRT-LLM support"],
}

VISION_ARM_CPU = {
    "architecture_family": "cnn",
    "model_name": "example-resnet50-vision",
    "task_type": "image_classification",
    "baseline_accuracy": 0.76,
    "baseline_accuracy_unit": "top1_accuracy",
    "baseline_latency_ms": 145.0,
    "baseline_memory_mb": 95.0,
    "target_hardware": "arm_cpu",
    "memory_budget_mb": 64.0,
    "accuracy_floor": 0.72,
    "calibration_data": "imagenet-cal-256",
    "eval_data": "imagenet-val-5k",
}

ACCURACY_REGRESSION = {
    "architecture_family": "cnn",
    "model_name": "example-classifier",
    "task_type": "image_classification",
    "baseline_accuracy": 0.80,
    "baseline_accuracy_unit": "top1_accuracy",
    "baseline_latency_ms": 80.0,
    "baseline_memory_mb": 120.0,
    "target_hardware": "arm_cpu",
    "accuracy_floor": 0.78,
    "calibration_data": "custom-cal-set-v1",
    "eval_data": "production-test-set",
    "assumptions": ["8% accuracy drop was measured on eval_data"],
}

MEMORY_LIMIT = {
    "architecture_family": "transformer",
    "model_name": "example-1b-transformer",
    "task_type": "text_classification",
    "baseline_accuracy": 0.91,
    "baseline_accuracy_unit": "f1_macro",
    "baseline_latency_ms": 600.0,
    "baseline_memory_mb": 4200.0,
    "target_hardware": "arm_npu",
    "memory_budget_mb": 2048.0,
    "accuracy_floor": 0.87,
    "calibration_data": "sst2-train-1k",
    "eval_data": "sst2-test",
}

BENCHMARK_SETUP = {
    "architecture_family": "cnn",
    "model_name": "example-benchmark-cnn",
    "task_type": "image_classification",
    "baseline_accuracy": 0.70,
    "baseline_accuracy_unit": "top1_accuracy",
    "baseline_latency_ms": 200.0,
    "baseline_memory_mb": 150.0,
    "target_hardware": "x86_cpu",
    "accuracy_floor": 0.68,
    "calibration_data": "mlperf-cal-set",
    "eval_data": "mlperf-validation-set",
}

INSUFFICIENT_INPUT = {
    "architecture_family": "transformer",
    "target_hardware": "nvidia_jetson",
}

UNSUPPORTED_HARDWARE = {
    "architecture_family": "transformer",
    "model_name": "example-7b-llm",
    "baseline_accuracy": 0.72,
    "baseline_latency_ms": 4200.0,
    "baseline_memory_mb": 14080.0,
    "target_hardware": "quantum_chip",
    "accuracy_floor": 0.68,
}
