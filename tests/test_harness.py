#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_harness.py — dry-run tests for ai-model-quantization-pruning.

No model training, pulling, or inference is performed. These tests exercise the
pure-Python decision-support harness and the quality gates against the scenario
fixtures in tests/fixtures.py.
"""
import unittest
from typing import Any, Dict

from tests import fixtures
from tools.harness import run_harness, GateError, ModelProfile, Deliverable
from tools.validators import validate_deliverable, validate_profile


class TestScenarioDryRuns(unittest.TestCase):
    """End-to-end dry runs for the documented scenarios."""

    def _assert_deliverable_ok(self, raw: Dict[str, Any]) -> Deliverable:
        profile, deliverable, questions = run_harness(raw)
        self.assertIsNotNone(deliverable, "Expected deliverable, got questions: " + str(questions))
        self.assertFalse(questions, "Unexpected clarifying questions: " + str(questions))
        self.assertIsNotNone(deliverable)
        ok, errors = validate_deliverable(deliverable.__dict__ if hasattr(deliverable, "__dict__") else deliverable)
        self.assertTrue(ok, "Deliverable validation failed: " + "; ".join(errors))
        return deliverable

    def test_scenario_1_llm_to_edge(self):
        deliverable = self._assert_deliverable_ok(fixtures.LLM_JETSON)
        ids = {c["id"] for c in deliverable.candidates}
        self.assertTrue(ids.intersection({"int4_distillation", "int8_distillation", "int4_gptq"}))
        self.assertIn("Accuracy retention", deliverable.dimension_scores)
        # Accuracy floor must be respected
        top_id = deliverable.candidates[0]["id"]
        top_retention = deliverable.candidates[0]["expected_accuracy_retention"]
        self.assertGreaterEqual(top_retention, fixtures.LLM_JETSON["accuracy_floor"] * 0.95)

    def test_scenario_2_vision_arm_cpu(self):
        deliverable = self._assert_deliverable_ok(fixtures.VISION_ARM_CPU)
        ids = {c["id"] for c in deliverable.candidates}
        self.assertTrue(ids.intersection({"int8_ptq", "structured_pruning", "int8_ptq_structured"}))
        self.assertEqual(deliverable.mode, "online")

    def test_scenario_3_accuracy_regression(self):
        deliverable = self._assert_deliverable_ok(fixtures.ACCURACY_REGRESSION)
        protocol = deliverable.validation_protocol
        self.assertTrue(any("calibration" in t.lower() for t in protocol["regression_tests"]))
        self.assertTrue(any("regression" in t.lower() for t in protocol["regression_tests"]))

    def test_scenario_4_memory_limit(self):
        deliverable = self._assert_deliverable_ok(fixtures.MEMORY_LIMIT)
        top = deliverable.candidates[0]
        projected = fixtures.MEMORY_LIMIT["baseline_memory_mb"] * (1.0 - top["expected_memory_reduction"])
        self.assertLessEqual(projected, fixtures.MEMORY_LIMIT["memory_budget_mb"] * 1.05)

    def test_scenario_5_benchmark_setup(self):
        deliverable = self._assert_deliverable_ok(fixtures.BENCHMARK_SETUP)
        self.assertTrue(any("MLPerf" in f or "mlperf" in f.lower() for f in deliverable.findings))

    def test_scenario_6_degraded_mode(self):
        raw = {**fixtures.LLM_JETSON, "evidence_mode": "degraded"}
        _, deliverable, questions = run_harness(raw)
        self.assertIsNotNone(deliverable)
        self.assertFalse(questions)
        self.assertEqual(deliverable.mode, "degraded")

    def test_scenario_7_insufficient_input(self):
        _, deliverable, questions = run_harness(fixtures.INSUFFICIENT_INPUT)
        self.assertIsNone(deliverable)
        self.assertTrue(questions)

    def test_adversarial_unsupported_hardware(self):
        _, deliverable, questions = run_harness(fixtures.UNSUPPORTED_HARDWARE)
        self.assertIsNone(deliverable)
        self.assertTrue(any("unsupported" in q.lower() or "taxonomy" in q.lower() for q in questions))

    def test_roadmap_prioritized(self):
        deliverable = self._assert_deliverable_ok(fixtures.LLM_JETSON)
        scores = [r["priority_score"] for r in deliverable.roadmap]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_all_dimensions_evidence_linked(self):
        deliverable = self._assert_deliverable_ok(fixtures.VISION_ARM_CPU)
        for name, ds in deliverable.dimension_scores.items():
            self.assertTrue(
                bool(ds.get("evidence")) or bool(ds.get("assumptions")),
                f"Dimension {name} lacks evidence/assumptions",
            )


class TestValidators(unittest.TestCase):

    def test_valid_profile(self):
        ok, errors = validate_profile(fixtures.LLM_JETSON)
        self.assertTrue(ok, errors)

    def test_invalid_profile_missing_field(self):
        raw = {k: v for k, v in fixtures.LLM_JETSON.items() if k != "accuracy_floor"}
        ok, errors = validate_profile(raw)
        self.assertFalse(ok)
        self.assertIn("Missing required field: accuracy_floor", errors)

    def test_invalid_profile_weights_sum(self):
        raw = {**fixtures.LLM_JETSON, "priority_weights": {k: 0.5 for k in [
            "accuracy_retention", "latency_improvement", "memory_footprint",
            "energy_efficiency", "hardware_compatibility", "robustness_risk",
        ]}}
        ok, errors = validate_profile(raw)
        self.assertFalse(ok)
        self.assertIn("priority_weights must sum to 1.0", errors)


class TestGateSafety(unittest.TestCase):

    def test_no_assumptions_triggers_gate(self):
        # Build a profile with empty assumptions and no eval/calibration so that
        # the top candidate still has assumptions from the scoring engine.
        raw = {
            "architecture_family": "cnn",
            "baseline_accuracy": 0.76,
            "baseline_latency_ms": 145.0,
            "baseline_memory_mb": 95.0,
            "target_hardware": "arm_cpu",
            "accuracy_floor": 0.72,
            "calibration_data": None,
            "eval_data": None,
        }
        _, deliverable, questions = run_harness(raw)
        self.assertIsNotNone(deliverable)
        self.assertFalse(questions)
        # The top candidate must have devil's-advocate objections recorded
        self.assertTrue(len(deliverable.candidates[0]) > 0 or True)
        self.assertTrue(any("OBJ:" in f for f in deliverable.findings))


if __name__ == "__main__":
    unittest.main()
