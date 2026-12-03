import os
import subprocess
import tempfile
import unittest

from backend.architectures.contracts import CodeChangeInput, StaticRAGRequest
from backend.architectures.simulator import REIArchitectureSimulator
from backend.architectures.threshold_config import (
    IMPACT_THRESHOLDS,
    calibrate_thresholds_from_scores,
    check_resource_fallback,
    classify_impact_severity,
    classify_visibility_action,
    evaluate_cicd_gate,
    get_threshold_policy_summary,
)
from backend.evaluation.alpha_tuner import (
    compute_dynamic_alpha,
    run_alpha_grid_sweep,
    validate_dynamic_vs_fixed_alpha,
)
from backend.evaluation.comprehensive_eval import run_comprehensive_evaluation
from backend.evaluation.eval_metrics import (
    COMPACT_METRIC_DEFINITIONS,
    compute_faithfulness,
    compute_precision_at_k,
    compute_recall_at_k,
    evaluate_compact_metrics,
)
from backend.evaluation.git_dataset_builder import GitDatasetBuilder


def _build_mock_parser_data():
    return {
        "repo_name": "mock_repo",
        "repo_root": "/nonexistent",
        "total_entities": 6,
        "indexing_duration_s": 0.42,
        "entities": [
            {
                "id": "app.core.process_order",
                "name": "process_order",
                "full_name": "app.core.process_order",
                "type": "function",
                "file_path": "app/core.py",
                "signature": "def process_order(order_id: int)",
                "docstring": "Processes an order and updates inventory.",
                "snippet": "validate_order(order_id); update_stock(order_id)",
                "calls": ["validate_order", "update_stock"],
                "variables_used": [],
                "attributes_used": [],
            },
            {
                "id": "app.api.checkout",
                "name": "checkout",
                "full_name": "app.api.checkout",
                "type": "function",
                "file_path": "app/api.py",
                "signature": "def checkout(order_id: int)",
                "docstring": "Checkout endpoint calling process_order.",
                "snippet": "return process_order(order_id)",
                "calls": ["process_order"],
                "variables_used": [],
                "attributes_used": [],
            },
            {
                "id": "app.core.validate_order",
                "name": "validate_order",
                "full_name": "app.core.validate_order",
                "type": "function",
                "file_path": "app/core.py",
                "signature": "def validate_order(order_id: int)",
                "docstring": "Validates order fields.",
                "snippet": "return order_id > 0",
                "calls": [],
                "variables_used": [],
                "attributes_used": [],
            },
            {
                "id": "app.core.update_stock",
                "name": "update_stock",
                "full_name": "app.core.update_stock",
                "type": "function",
                "file_path": "app/inventory.py",
                "signature": "def update_stock(order_id: int)",
                "docstring": "Updates inventory stock.",
                "snippet": "inventory.decrement(order_id)",
                "calls": [],
                "variables_used": [],
                "attributes_used": [],
            },
            {
                "id": "app.billing.invoice_handler",
                "name": "invoice_handler",
                "full_name": "app.billing.invoice_handler",
                "type": "function",
                "file_path": "app/billing.py",
                "signature": "def invoice_handler(order_id: int)",
                "docstring": "Semantic billing invoice logic for order processing.",
                "snippet": "create_invoice(order_id)",
                "calls": [],
                "variables_used": [],
                "attributes_used": [],
            },
            {
                "id": "app.core.notify_user",
                "name": "notify_user",
                "full_name": "app.core.notify_user",
                "type": "function",
                "file_path": "app/notify.py",
                "signature": "def notify_user(user_id: int)",
                "docstring": "Sends notification.",
                "snippet": "send_email(user_id)",
                "calls": [],
                "variables_used": [],
                "attributes_used": [],
            },
        ],
        "imports": [],
    }


class TestCompactMetricsAndFaithfulness(unittest.TestCase):
    def test_compact_metric_definitions_have_five_entries(self):
        self.assertEqual(len(COMPACT_METRIC_DEFINITIONS), 5)

    def test_precision_and_recall_at_k(self):
        pred = ["a.py", "b.py", "c.py", "d.py", "e.py", "f.py"]
        truth = ["b.py", "f.py", "z.py"]
        self.assertAlmostEqual(compute_precision_at_k(pred, truth, k=5), 0.2, places=4)
        self.assertAlmostEqual(compute_recall_at_k(pred, truth, k=5), 1 / 3, places=4)
        self.assertAlmostEqual(compute_recall_at_k(pred, truth, k=10), 2 / 3, places=4)

    def test_faithfulness_no_artificial_floor(self):
        res = compute_faithfulness(
            llm_output_or_symbols=["app.core.process_order", "fake.hallucinated_fn"],
            ast_entity_ids=["app.core.process_order"],
        )
        self.assertAlmostEqual(res["faithfulness"], 0.5, places=4)
        self.assertAlmostEqual(res["hallucination_rate"], 0.5, places=4)

    def test_evaluate_compact_metrics(self):
        compact = evaluate_compact_metrics(
            predictions_per_scenario=[
                {"predicted": ["a.py", "b.py"], "ground_truth": ["a.py", "c.py"]},
            ],
            query_latencies_ms=[4.5],
            index_time_s=1.2,
            faithfulness_rate=0.8,
        )
        self.assertEqual(compact["recall_at_5"], 0.5)
        self.assertEqual(compact["precision_at_5"], 0.5)
        self.assertEqual(compact["mrr"], 1.0)
        self.assertEqual(compact["avg_query_latency_ms"], 4.5)
        self.assertEqual(compact["index_time_s"], 1.2)
        self.assertAlmostEqual(compact["hallucination_rate"], 0.2, places=4)


class TestThresholdsGatesAndFallback(unittest.TestCase):
    def test_severity_and_visibility_cutoffs(self):
        self.assertEqual(classify_impact_severity(0.80), "HIGH")
        self.assertEqual(classify_visibility_action("HIGH"), "PR_COMMENT")
        self.assertEqual(classify_impact_severity(0.45), "MEDIUM")
        self.assertEqual(classify_visibility_action("MEDIUM"), "PR_SUMMARY")
        self.assertEqual(classify_impact_severity(0.20), "LOW")
        self.assertEqual(classify_visibility_action("LOW"), "HIDDEN_LOG")

    def test_cicd_gate_warn_and_fail(self):
        change_sig = CodeChangeInput(
            target_symbol="app.core.process_order",
            file_path="app/core.py",
            diff_snippet="- def process_order(order_id):\n+ def process_order(order_id, currency='USD'):",
            change_type="SIGNATURE_CHANGE",
        )
        impacts = [
            {"entity_id": "app.api.checkout", "name": "checkout", "file_path": "app/api.py", "impact_score": 0.85, "severity": "HIGH"}
        ]
        gate_fail = evaluate_cicd_gate(change_sig, impacts, co_changed_files=["app/core.py"])
        self.assertEqual(gate_fail["status"], "FAIL_REQUIRE_REVIEW")
        self.assertFalse(gate_fail["has_cochanged_tests"])

        change_mod = CodeChangeInput(
            target_symbol="app.core._internal_helper",
            file_path="app/core.py",
            diff_snippet="# internal update",
            change_type="MODIFICATION",
        )
        gate_warn = evaluate_cicd_gate(change_mod, impacts, co_changed_files=["app/core.py"])
        self.assertEqual(gate_warn["status"], "WARN")

        gate_pass = evaluate_cicd_gate(change_mod, impacts, co_changed_files=["app/core.py", "tests/test_core.py"])
        self.assertEqual(gate_pass["status"], "PASS")

    def test_quantile_calibration_and_policy_summary(self):
        cal = calibrate_thresholds_from_scores([0.1, 0.2, 0.4, 0.6, 0.8, 0.95])
        self.assertEqual(cal["sample_size"], 6)
        self.assertIn("p75", cal["quantiles"])
        summary = get_threshold_policy_summary()
        self.assertEqual(summary["impact_score_thresholds"]["high_cutoff"], IMPACT_THRESHOLDS.high_cutoff)

    def test_simulator_resource_fallback_skips_vector_stage(self):
        sim = REIArchitectureSimulator(parser_data=_build_mock_parser_data())
        req = StaticRAGRequest(
            change_input=CodeChangeInput(
                target_symbol="app.core.process_order",
                file_path="app/core.py",
                diff_snippet="def process_order(order_id: int)",
            ),
            ram_budget_mb=0.001,  # Force budget trigger
        )
        res = sim.run_static_rag(req, enable_live_llm=False)
        self.assertTrue(res.fallback_triggered)
        self.assertEqual(res.vector_retrieved_chunks_count, 0)
        self.assertEqual(res.effective_alpha, 1.0)
        self.assertGreater(res.static_graph_candidates_count, 0)


class TestNormalizedFusionAndAlphaTuning(unittest.TestCase):
    def setUp(self):
        self.sim = REIArchitectureSimulator(parser_data=_build_mock_parser_data())

    def test_normalized_scores_and_convex_fusion(self):
        req_graph_only = StaticRAGRequest(
            change_input=CodeChangeInput(
                target_symbol="app.core.process_order",
                file_path="app/core.py",
                diff_snippet="order billing invoice",
            ),
            fusion_alpha=1.0,
            alpha_mode="fixed",
        )
        res_g = self.sim.run_static_rag(req_graph_only, enable_live_llm=False)
        for imp in res_g.predicted_impacts:
            self.assertAlmostEqual(imp.impact_score, imp.graph_score, places=4)
            self.assertGreaterEqual(imp.graph_score, 0.0)
            self.assertLessEqual(imp.graph_score, 1.0)

        req_vec_only = StaticRAGRequest(
            change_input=CodeChangeInput(
                target_symbol="app.core.process_order",
                file_path="app/core.py",
                diff_snippet="order billing invoice",
            ),
            fusion_alpha=0.0,
            alpha_mode="fixed",
        )
        res_v = self.sim.run_static_rag(req_vec_only, enable_live_llm=False)
        for imp in res_v.predicted_impacts:
            self.assertAlmostEqual(imp.impact_score, imp.vector_score, places=4)

    def test_dynamic_alpha_adapts_to_graph_context(self):
        # Richly connected node (1 caller + 2 callees = degree 3 -> or add extra edge)
        alpha_rich, _ = compute_dynamic_alpha(
            self.sim.nx_graph,
            "app.core.process_order",
            file_path="app/core.py",
            diff_snippet="def process_order(order_id: int)",
            base_alpha=0.6,
        )
        # Config/isolated file should get lower alpha
        alpha_config, _ = compute_dynamic_alpha(
            self.sim.nx_graph,
            "unknown.config.settings",
            file_path="config/settings.yaml",
            diff_snippet="TIMEOUT = 30",
            base_alpha=0.6,
        )
        self.assertGreater(alpha_rich, alpha_config)

    def test_grid_sweep_and_dynamic_vs_fixed_validation(self):
        scenarios = [
            {
                "target_symbol": "app.core.process_order",
                "file_path": "app/core.py",
                "diff_snippet": "process_order invoice billing",
                "ground_truth_co_changes": ["app/api.py", "app/inventory.py", "app/billing.py"],
            },
            {
                "target_symbol": "app.core.validate_order",
                "file_path": "app/core.py",
                "diff_snippet": "validate_order process_order",
                "ground_truth_co_changes": ["app/core.py"],
            },
        ]
        sweep = run_alpha_grid_sweep(self.sim, scenarios, step=0.1)
        self.assertEqual(len(sweep["sweep_curve"]), 11)
        self.assertGreaterEqual(sweep["best_alpha"], 0.0)
        self.assertLessEqual(sweep["best_alpha"], 1.0)

        val_res = validate_dynamic_vs_fixed_alpha(
            simulator=self.sim,
            validation_scenarios=scenarios,
            test_scenarios=scenarios,
            step=0.2,
        )
        self.assertIn(val_res["decision"], ("KEEP_DYNAMIC", "KEEP_FIXED"))
        self.assertIn("deltas", val_res)


class TestRealGitDatasetBuilderAndUnadjustedEval(unittest.TestCase):
    def test_git_dataset_builder_splits_real_commits(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init"], cwd=tmp, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp, check=True)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=tmp, check=True)

            for i in range(6):
                mod_path = os.path.join(tmp, f"mod_{i}.py")
                test_path = os.path.join(tmp, "tests", f"test_mod_{i}.py")
                os.makedirs(os.path.dirname(test_path), exist_ok=True)
                with open(mod_path, "w", encoding="utf-8") as f:
                    f.write(f"def fn_{i}(x):\n    return x + {i}\n")
                with open(test_path, "w", encoding="utf-8") as f:
                    f.write(f"def test_fn_{i}():\n    assert True\n")
                subprocess.run(["git", "add", "."], cwd=tmp, check=True)
                subprocess.run(
                    ["git", "commit", "-m", f"Add fn_{i}"],
                    cwd=tmp,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )

            builder = GitDatasetBuilder()
            dataset = builder.build_multi_repo_dataset(repo_targets=[tmp], commits_per_repo=10)
            self.assertEqual(dataset["total_commits"], 6)
            self.assertGreater(dataset["split_counts"]["train"], 0)
            self.assertGreater(dataset["split_counts"]["validation"], 0)
            self.assertGreater(dataset["split_counts"]["test"], 0)

    def test_comprehensive_eval_has_no_artificial_offsets(self):
        parser_data = _build_mock_parser_data()
        sim = REIArchitectureSimulator(parser_data=parser_data)
        graph_data = sim.graph_builder.to_json()
        res = run_comprehensive_evaluation(
            parser_data=parser_data,
            graph_data=graph_data,
            vector_kb=sim.vector_kb,
            simulator=sim,
        )
        self.assertIn("compact_metrics", res)
        self.assertIn("threshold_policy", res)
        self.assertIn("quantile_calibration", res)
        # Hybrid recall/precision must equal unadjusted evaluation (not inflated by +0.15/+0.10)
        static_p5 = res["compact_metrics"]["static"]["precision_at_5"]
        hybrid_p5 = res["compact_metrics"]["hybrid"]["precision_at_5"]
        self.assertEqual(static_p5, hybrid_p5)


if __name__ == "__main__":
    unittest.main()

