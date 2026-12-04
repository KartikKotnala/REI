"""
Unit tests for merged mathematical calibration, Blast Radius Index (BRI),
and SARIF 2.1.0 CI/CD reporting features.
"""

import json
import tempfile
import unittest

from backend.architectures.threshold_config import (
    calculate_blast_radius_index,
    evaluate_cicd_gate,
    get_current_process_ram_mb,
)
from backend.cli import main as cli_main
from backend.evaluation.diff_analyzer import generate_sarif_report
from backend.evaluation.threshold_calibrator import (
    DecisionThresholdCalibrator,
    compute_confusion_matrix,
    sweep_thresholds,
)


class TestThresholdCalibrationAndBRI(unittest.TestCase):
    def test_confusion_matrix_and_sweep(self):
        candidates = [
            {"id": "A", "score": 0.85},
            {"id": "B", "score": 0.65},
            {"id": "C", "score": 0.20},
        ]
        gt = {"A", "B"}
        universe = {"A", "B", "C", "D"}
        cm = compute_confusion_matrix(candidates, gt, universe, threshold=0.50)
        self.assertEqual(cm["tp"], 2)
        self.assertEqual(cm["fp"], 0)
        self.assertEqual(cm["fn"], 0)
        self.assertEqual(cm["tn"], 2)

        sweep = sweep_thresholds(
            [{"candidates": candidates, "ground_truth": ["A", "B"], "universe": list(universe)}],
            step=0.10,
        )
        self.assertGreater(len(sweep), 5)
        self.assertEqual(sweep[0]["sensitivity_recall"], 1.0)

    def test_calibrator_run(self):
        res = DecisionThresholdCalibrator().run_calibration()
        self.assertEqual(res["status"], "success")
        self.assertIn("theta_low_safe", res["calibrated_thresholds"])
        self.assertIn("theta_high_critical", res["calibrated_thresholds"])

    def test_blast_radius_index_and_gate_inclusion(self):
        empty_bri = calculate_blast_radius_index([], total_repo_nodes=50)
        self.assertEqual(empty_bri["blast_radius_index"], 0.0)

        impacts = [
            {"entity_id": "app.api.checkout", "name": "checkout", "type": "endpoint", "impact_type": "CALLS", "graph_score": 1.0, "impact_score": 0.85},
            {"entity_id": "app.worker.notify", "name": "notify", "type": "function", "impact_type": "INDIRECT_DEPENDENCY", "graph_score": 0.0, "impact_score": 0.45},
        ]
        gate = evaluate_cicd_gate(
            {"target_symbol": "app.core.charge", "change_type": "SIGNATURE_CHANGE", "file_path": "app/core.py"},
            impacts,
            total_repo_nodes=40,
        )
        self.assertIn("blast_radius_index", gate)
        self.assertGreater(gate["blast_radius_index"], 0.0)
        self.assertLessEqual(gate["blast_radius_index"], 100.0)

    def test_windows_or_posix_ram_measurement_positive(self):
        self.assertGreater(get_current_process_ram_mb(), 0.0)


class TestSarifReportAndCLI(unittest.TestCase):
    def test_generate_sarif_report_schema(self):
        analysis = {
            "impacted_files": [
                {
                    "file_path": "backend/main.py",
                    "entity_id": "backend.main.search_vector_kb",
                    "symbol_name": "search_vector_kb",
                    "impact_score": 0.82,
                    "severity": "HIGH",
                    "impact_type": "CALLS",
                    "why_impacted": "direct caller",
                }
            ]
        }
        sarif = generate_sarif_report(analysis)
        self.assertEqual(sarif["version"], "2.1.0")
        results = sarif["runs"][0]["results"]
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["level"], "error")
        self.assertEqual(results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"], "backend/main.py")

    def test_cli_sarif_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            sarif_path = f"{tmp}/report.sarif"
            diff_path = f"{tmp}/change.diff"
            with open(diff_path, "w", encoding="utf-8") as f:
                f.write("diff --git a/backend/evaluation/eval_metrics.py b/backend/evaluation/eval_metrics.py\n--- a/backend/evaluation/eval_metrics.py\n+++ b/backend/evaluation/eval_metrics.py\n@@ -15,1 +15,1 @@\n-def compute_prediction_quality(predicted, ground_truth):\n+def compute_prediction_quality(predicted, ground_truth, strict=False):\n")
            exit_code = cli_main([
                "analyze",
                "--diff-file", diff_path,
                "--index-backend", "tfidf",
                "--format", "sarif",
                "--sarif-out", sarif_path,
            ])
            self.assertEqual(exit_code, 0)
            with open(sarif_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["version"], "2.1.0")


if __name__ == "__main__":
    unittest.main()
