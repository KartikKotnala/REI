"""
Empirical Fusion Weight (alpha) Calibration & Context-Aware Dynamic Alpha Engine.

Provides:
1. Context-aware dynamic alpha computation from DependencyGraphBuilder topology
   and change context (config/schema/dynamic proxy/cross-service cues).
2. Grid sweep over alpha in [0.0, 1.0] (step 0.05 or 0.1) on a validation split.
3. Data-backed default alpha selection maximizing F1 or Recall@5 subject to a
   minimum Precision@5 floor.
4. Held-out test-split validation comparing dynamic alpha vs. best fixed alpha.
"""

import os
import time
from typing import Any, Dict, List, Optional, Tuple
import networkx as nx

from backend.architectures.contracts import CodeChangeInput, StaticRAGRequest
from backend.architectures.threshold_config import DEFAULT_FUSION_ALPHA
from backend.evaluation.eval_metrics import (
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
)


CONFIG_EXTENSIONS = (".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env", ".sql")
DYNAMIC_CUES = ("localproxy", "getattr", "setattr", "importlib", "__getattr__", "environ", "config[")
CROSS_SERVICE_CUES = ("http://", "https://", "requests.", "httpx.", "@app.", "@router.", "/api/")


def compute_dynamic_alpha(
    nx_graph: Optional[nx.DiGraph],
    target_node: str,
    file_path: str = "",
    diff_snippet: str = "",
    base_alpha: float = DEFAULT_FUSION_ALPHA,
) -> Tuple[float, str]:
    """
    Computes a context-aware fusion weight alpha in [0.15, 0.90]:
    - Favors static graph traversal (higher alpha) when the target symbol has rich
      static callers and callees in DependencyGraphBuilder.
    - Favors semantic vector retrieval (lower alpha) when the target is isolated
      in the static graph or involves config/schema, dynamic proxies, or cross-service boundaries.
    """
    base = float(max(0.15, min(0.90, base_alpha)))
    lower_path = (file_path or "").lower()
    lower_diff = (diff_snippet or "").lower()
    lower_target = (target_node or "").lower()

    is_config_or_schema = lower_path.endswith(CONFIG_EXTENSIONS) or "schema" in lower_path or "config" in lower_path
    has_dynamic_cue = any(cue in lower_diff or cue in lower_target for cue in DYNAMIC_CUES)
    has_cross_service_cue = any(cue in lower_diff or cue in lower_path for cue in CROSS_SERVICE_CUES)

    if nx_graph is None or not nx_graph.has_node(target_node):
        alpha = max(0.15, round(base - 0.35, 2))
        return alpha, (
            f"Target '{target_node}' is not resolved as an explicit node in the static graph; "
            f"lowering alpha to {alpha:.2f} to favor semantic vector retrieval."
        )

    in_deg = nx_graph.in_degree(target_node)
    out_deg = nx_graph.out_degree(target_node)
    total_deg = in_deg + out_deg

    if is_config_or_schema or has_dynamic_cue or has_cross_service_cue:
        alpha = max(0.20, round(base - 0.25, 2))
        reasons = []
        if is_config_or_schema:
            reasons.append("config/schema edit")
        if has_dynamic_cue:
            reasons.append("dynamic proxy/reflection pattern")
        if has_cross_service_cue:
            reasons.append("cross-service boundary")
        return alpha, (
            f"Detected {' & '.join(reasons)} (graph degree={total_deg}); "
            f"lowering alpha to {alpha:.2f} to boost semantic vector search."
        )

    if total_deg >= 4 and in_deg >= 1 and out_deg >= 1:
        alpha = min(0.90, round(base + 0.20, 2))
        return alpha, (
            f"Rich static connectivity (in_degree={in_deg}, out_degree={out_deg}); "
            f"raising alpha to {alpha:.2f} to favor static graph traversal."
        )

    if total_deg <= 1:
        alpha = max(0.25, round(base - 0.25, 2))
        return alpha, (
            f"Sparse/isolated graph neighborhood (degree={total_deg}); "
            f"lowering alpha to {alpha:.2f} to favor semantic vector retrieval."
        )

    return round(base, 2), (
        f"Balanced graph neighborhood (in_degree={in_deg}, out_degree={out_deg}); "
        f"retaining base alpha={base:.2f}."
    )


def _extract_ground_truth_and_mode(scenario: Dict[str, Any]) -> Tuple[List[str], bool]:
    """
    Returns (ground_truth_list, is_file_level).
    Automatically detects file-path vs entity-ID evaluation from scenario keys.
    """
    if scenario.get("ground_truth_co_changes"):
        gt = [g for g in scenario["ground_truth_co_changes"] if g]
        return gt, True

    gt = list(scenario.get("ground_truth_impacted_entities", []))
    if not gt:
        return [], False

    is_file = all(("/" in item or "\\" in item or item.endswith(".py")) for item in gt)
    return gt, is_file


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def evaluate_alpha_on_scenarios(
    simulator: Any,
    scenarios: List[Dict[str, Any]],
    alpha: Optional[float] = None,
    alpha_mode: str = "fixed",
) -> Dict[str, Any]:
    """
    Evaluates a fixed alpha or dynamic alpha policy across a list of commit scenarios.
    Returns Recall@5, Recall@10, Precision@5, F1@5, MRR, and mean query latency (ms).
    """
    if not scenarios:
        return {
            "alpha": alpha,
            "alpha_mode": alpha_mode,
            "scenarios_count": 0,
            "recall_at_5": 0.0,
            "recall_at_10": 0.0,
            "precision_at_5": 0.0,
            "f1": 0.0,
            "mrr": 0.0,
            "avg_latency_ms": 0.0,
        }

    recalls_5: List[float] = []
    recalls_10: List[float] = []
    precisions_5: List[float] = []
    f1s: List[float] = []
    mrrs: List[float] = []
    latencies: List[float] = []
    effective_alphas: List[float] = []

    use_alpha = DEFAULT_FUSION_ALPHA if alpha is None else float(alpha)

    for sc in scenarios:
        gt, is_file = _extract_ground_truth_and_mode(sc)
        if not gt:
            continue

        target_symbol = sc.get("target_symbol") or sc.get("root_symbol") or ""
        file_path = sc.get("file_path") or sc.get("root_file") or ""
        diff_snippet = sc.get("diff_snippet", "")

        req = StaticRAGRequest(
            change_input=CodeChangeInput(
                target_symbol=target_symbol,
                file_path=file_path,
                diff_snippet=diff_snippet,
                change_type=sc.get("change_type", "MODIFICATION"),
            ),
            vector_top_k=10,
            fusion_alpha=use_alpha,
            alpha_mode=alpha_mode,
        )

        t0 = time.time()
        res = simulator.run_static_rag(req, enable_live_llm=False)
        elapsed_ms = (time.time() - t0) * 1000.0
        latencies.append(elapsed_ms)
        effective_alphas.append(getattr(res, "effective_alpha", use_alpha))

        if is_file:
            ranked = _dedupe_preserve_order([p.file_path for p in res.predicted_impacts])
        else:
            ranked = _dedupe_preserve_order([p.entity_id for p in res.predicted_impacts])

        p5 = compute_precision_at_k(ranked, gt, k=5)
        r5 = compute_recall_at_k(ranked, gt, k=5)
        r10 = compute_recall_at_k(ranked, gt, k=10)
        f1 = (2.0 * p5 * r5 / (p5 + r5)) if (p5 + r5) > 0 else 0.0
        rr = compute_reciprocal_rank(ranked, gt)

        precisions_5.append(p5)
        recalls_5.append(r5)
        recalls_10.append(r10)
        f1s.append(f1)
        mrrs.append(rr)

    n = len(precisions_5)
    if n == 0:
        return {
            "alpha": round(use_alpha, 2) if alpha_mode == "fixed" else None,
            "alpha_mode": alpha_mode,
            "scenarios_count": 0,
            "recall_at_5": 0.0,
            "recall_at_10": 0.0,
            "precision_at_5": 0.0,
            "f1": 0.0,
            "mrr": 0.0,
            "avg_latency_ms": 0.0,
        }

    return {
        "alpha": round(use_alpha, 2) if alpha_mode == "fixed" else round(sum(effective_alphas) / len(effective_alphas), 4),
        "alpha_mode": alpha_mode,
        "scenarios_count": n,
        "recall_at_5": round(sum(recalls_5) / n, 4),
        "recall_at_10": round(sum(recalls_10) / n, 4),
        "precision_at_5": round(sum(precisions_5) / n, 4),
        "f1": round(sum(f1s) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
    }


def run_alpha_grid_sweep(
    simulator: Any,
    validation_scenarios: List[Dict[str, Any]],
    step: float = 0.05,
    min_precision_floor: float = 0.05,
    primary_metric: str = "f1",
) -> Dict[str, Any]:
    """
    Sweeps alpha across [0.0, 1.0] in increments of `step` (default 0.05) on
    the validation split and selects the data-backed optimal default alpha.
    """
    if step <= 0 or step > 1:
        step = 0.05

    grid: List[float] = []
    cur = 0.0
    while cur <= 1.0001:
        grid.append(round(min(1.0, cur), 4))
        cur += step

    sweep_curve: List[Dict[str, Any]] = []
    for alpha in grid:
        metrics = evaluate_alpha_on_scenarios(
            simulator=simulator,
            scenarios=validation_scenarios,
            alpha=alpha,
            alpha_mode="fixed",
        )
        sweep_curve.append(metrics)

    eligible = [row for row in sweep_curve if row["precision_at_5"] >= min_precision_floor]
    pool = eligible if eligible else sweep_curve

    def sort_key(row: Dict[str, Any]) -> Tuple[float, float, float]:
        primary = row.get(primary_metric, row["f1"])
        return (primary, row["mrr"], row["recall_at_5"])

    best = max(pool, key=sort_key) if pool else {
        "alpha": DEFAULT_FUSION_ALPHA,
        "f1": 0.0,
        "recall_at_5": 0.0,
        "precision_at_5": 0.0,
        "mrr": 0.0,
    }

    justification = (
        f"Selected alpha={best['alpha']:.2f} on {len(validation_scenarios)} validation scenarios "
        f"(Precision@5={best['precision_at_5']:.3f} >= floor {min_precision_floor:.2f}, "
        f"Recall@5={best['recall_at_5']:.3f}, F1={best['f1']:.3f}, MRR={best['mrr']:.3f})."
    )

    return {
        "step": step,
        "min_precision_floor": min_precision_floor,
        "primary_metric": primary_metric,
        "validation_scenarios_count": len(validation_scenarios),
        "best_alpha": best["alpha"],
        "best_validation_metrics": best,
        "justification": justification,
        "sweep_curve": sweep_curve,
    }


def validate_dynamic_vs_fixed_alpha(
    simulator: Any,
    validation_scenarios: List[Dict[str, Any]],
    test_scenarios: List[Dict[str, Any]],
    step: float = 0.05,
    min_precision_floor: float = 0.05,
    max_latency_regression_ms: float = 5.0,
) -> Dict[str, Any]:
    """
    Runs the validation grid sweep to pick the best single fixed alpha, then
    evaluates fixed(best_alpha) vs. context-aware dynamic alpha on the held-out
    test split. Retains dynamic alpha only if it improves ranking quality without
    hurting latency.
    """
    sweep_res = run_alpha_grid_sweep(
        simulator=simulator,
        validation_scenarios=validation_scenarios,
        step=step,
        min_precision_floor=min_precision_floor,
    )
    best_fixed_alpha = sweep_res["best_alpha"]

    fixed_test = evaluate_alpha_on_scenarios(
        simulator=simulator,
        scenarios=test_scenarios,
        alpha=best_fixed_alpha,
        alpha_mode="fixed",
    )
    dynamic_test = evaluate_alpha_on_scenarios(
        simulator=simulator,
        scenarios=test_scenarios,
        alpha=best_fixed_alpha,
        alpha_mode="dynamic",
    )

    delta_f1 = round(dynamic_test["f1"] - fixed_test["f1"], 4)
    delta_recall_5 = round(dynamic_test["recall_at_5"] - fixed_test["recall_at_5"], 4)
    delta_precision_5 = round(dynamic_test["precision_at_5"] - fixed_test["precision_at_5"], 4)
    delta_mrr = round(dynamic_test["mrr"] - fixed_test["mrr"], 4)
    delta_latency_ms = round(dynamic_test["avg_latency_ms"] - fixed_test["avg_latency_ms"], 3)

    improves_ranking = (delta_f1 > 0.0) or (delta_f1 >= 0.0 and delta_mrr > 0.0) or (delta_recall_5 > 0.0 and delta_precision_5 >= 0.0)
    latency_acceptable = delta_latency_ms <= max_latency_regression_ms

    keep_dynamic = improves_ranking and latency_acceptable
    decision = "KEEP_DYNAMIC" if keep_dynamic else "KEEP_FIXED"
    rationale = (
        f"Dynamic alpha {'improved' if improves_ranking else 'did not improve'} test ranking quality "
        f"(delta_F1={delta_f1:+.4f}, delta_MRR={delta_mrr:+.4f}, delta_Recall@5={delta_recall_5:+.4f}) "
        f"with delta_latency={delta_latency_ms:+.2f}ms (budget <= {max_latency_regression_ms:.1f}ms). "
        f"Recommendation: {decision} (fixed default={best_fixed_alpha:.2f})."
    )

    return {
        "validation_sweep": sweep_res,
        "test_scenarios_count": len(test_scenarios),
        "fixed_test_metrics": fixed_test,
        "dynamic_test_metrics": dynamic_test,
        "deltas": {
            "delta_f1": delta_f1,
            "delta_recall_at_5": delta_recall_5,
            "delta_precision_at_5": delta_precision_5,
            "delta_mrr": delta_mrr,
            "delta_latency_ms": delta_latency_ms,
        },
        "decision": decision,
        "recommended_alpha_mode": "dynamic" if keep_dynamic else "fixed",
        "recommended_default_alpha": best_fixed_alpha,
        "rationale": rationale,
    }

