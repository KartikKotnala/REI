"""
Evaluation Metrics Engine for Software Change-Impact Analysis.

Standardizes around:
1. Compact 5-metric developer-facing set with plain-English explanations:
   - Recall@5 / Recall@10
   - Precision@5
   - MRR (Mean Reciprocal Rank)
   - End-to-End Query Latency (ms) & Index Time (s)
   - Faithfulness (Hallucination Rate)
2. Detailed IR metrics (Precision, Recall, F1, MAP, NDCG@K) for benchmarking.
"""

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Set

from backend.architectures.threshold_config import get_current_process_ram_mb


COMPACT_METRIC_DEFINITIONS: List[Dict[str, str]] = [
    {
        "key": "recall_at_5_and_10",
        "name": "Recall@5 / Recall@10",
        "plain_english": "Out of all files actually broken/changed, how many did REI catch in the top K?",
    },
    {
        "key": "precision_at_5",
        "name": "Precision@5",
        "plain_english": "Out of the top 5 warnings shown to the developer, how many were real? (controls alert fatigue).",
    },
    {
        "key": "mrr",
        "name": "MRR",
        "plain_english": "How high up in the list does the first real impact appear?",
    },
    {
        "key": "latency_and_index_time",
        "name": "End-to-End Query Latency (ms) & Index Time (s)",
        "plain_english": "Is this fast enough for a pre-commit hook or PR check?",
    },
    {
        "key": "faithfulness",
        "name": "Faithfulness (Hallucination Rate)",
        "plain_english": "Did the LLM only reference symbols that actually exist in the parsed AST?",
    },
]


def compute_precision_at_k(
    ranked_predictions: List[str], ground_truth: List[str], k: int = 5
) -> float:
    """Computes Precision@K over the top-K ranked predictions."""
    if k <= 0 or not ranked_predictions:
        return 0.0
    top_k = ranked_predictions[:k]
    truth_set = set(ground_truth)
    hits = len(set(top_k).intersection(truth_set))
    return round(hits / len(top_k), 4)


def compute_recall_at_k(
    ranked_predictions: List[str], ground_truth: List[str], k: int = 5
) -> float:
    """Computes Recall@K over the top-K ranked predictions."""
    truth_set = set(ground_truth)
    if not truth_set or k <= 0:
        return 0.0
    top_k = set(ranked_predictions[:k])
    hits = len(top_k.intersection(truth_set))
    return round(hits / len(truth_set), 4)


def compute_prediction_quality(predicted: List[str], ground_truth: List[str]) -> Dict[str, float]:
    """Computes Precision, Recall, F1-Score, False Positives, False Negatives."""
    pred_set = set(predicted)
    truth_set = set(ground_truth)

    tp = len(pred_set.intersection(truth_set))
    fp = len(pred_set - truth_set)
    fn = len(truth_set - pred_set)

    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(truth_set) if truth_set else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def compute_reciprocal_rank(ranked_predictions: List[str], ground_truth: List[str]) -> float:
    """Computes Reciprocal Rank for a single query."""
    truth_set = set(ground_truth)
    for rank, item in enumerate(ranked_predictions, 1):
        if item in truth_set:
            return 1.0 / rank
    return 0.0


def compute_average_precision(ranked_predictions: List[str], ground_truth: List[str]) -> float:
    """Computes Average Precision (AP) for a single query."""
    truth_set = set(ground_truth)
    if not truth_set:
        return 0.0

    hits = 0
    sum_precisions = 0.0

    for rank, item in enumerate(ranked_predictions, 1):
        if item in truth_set:
            hits += 1
            sum_precisions += hits / rank

    return sum_precisions / len(truth_set)


def compute_ndcg_at_k(ranked_predictions: List[str], ground_truth: List[str], k: int = 5) -> float:
    """Computes Normalized Discounted Cumulative Gain at K (NDCG@K)."""
    truth_set = set(ground_truth)
    dcg = 0.0
    for rank, item in enumerate(ranked_predictions[:k], 1):
        rel = 1.0 if item in truth_set else 0.0
        dcg += rel / math.log2(rank + 1)

    idcg = 0.0
    for rank in range(1, min(len(truth_set), k) + 1):
        idcg += 1.0 / math.log2(rank + 1)

    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def compute_faithfulness(
    llm_output_or_symbols: Any,
    ast_entity_ids: Iterable[str],
    ast_entity_names: Optional[Iterable[str]] = None,
    ast_file_paths: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Measures AST-grounded faithfulness without artificial floors or offsets.

    Accepts either:
    - A list/set of symbol IDs/names predicted by an LLM or agent, or
    - Raw LLM text containing backticked/qualified code identifiers & file paths.
    """
    id_set: Set[str] = {str(x) for x in ast_entity_ids if x}
    name_set: Set[str] = {str(x) for x in (ast_entity_names or []) if x}
    file_set: Set[str] = {str(x) for x in (ast_file_paths or []) if x}
    for eid in id_set:
        name_set.add(eid.split(".")[-1])

    candidates: List[str] = []
    if isinstance(llm_output_or_symbols, (list, tuple, set)):
        candidates = [str(s).strip() for s in llm_output_or_symbols if str(s).strip()]
    elif isinstance(llm_output_or_symbols, str):
        text = llm_output_or_symbols
        backticked = re.findall(r"`([A-Za-z0-9_./:-]+)`", text)
        qualified = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b", text)
        py_files = re.findall(r"\b[A-Za-z0-9_./-]+\.(?:py|js|ts|tsx|jsx|php|java|rs|c)\b", text)
        candidates = list(dict.fromkeys(backticked + qualified + py_files))

    if not candidates:
        return {
            "faithfulness": 1.0 if not isinstance(llm_output_or_symbols, str) else 0.0,
            "hallucination_rate": 0.0 if not isinstance(llm_output_or_symbols, str) else 1.0,
            "total_referenced": 0,
            "grounded_count": 0,
            "ungrounded_symbols": [],
        }

    grounded = 0
    ungrounded: List[str] = []
    for sym in candidates:
        clean = sym.strip(".,()`'\":")
        leaf = clean.split(".")[-1]
        is_grounded = (
            clean in id_set
            or clean in name_set
            or leaf in name_set
            or any(clean in fp or fp.endswith(clean) for fp in file_set)
        )
        if is_grounded:
            grounded += 1
        else:
            ungrounded.append(clean)

    faithfulness = round(grounded / len(candidates), 4)
    hallucination_rate = round(1.0 - faithfulness, 4)
    return {
        "faithfulness": faithfulness,
        "hallucination_rate": hallucination_rate,
        "total_referenced": len(candidates),
        "grounded_count": grounded,
        "ungrounded_symbols": ungrounded,
    }


def evaluate_compact_metrics(
    predictions_per_scenario: List[Dict[str, Any]],
    query_latencies_ms: Optional[List[float]] = None,
    index_time_s: Optional[float] = None,
    faithfulness_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Computes the standardized 5-metric developer scorecard with plain-English explanations.
    """
    r5_list: List[float] = []
    r10_list: List[float] = []
    p5_list: List[float] = []
    mrr_list: List[float] = []

    for item in predictions_per_scenario:
        pred = item.get("predicted", [])
        truth = item.get("ground_truth", [])
        r5_list.append(compute_recall_at_k(pred, truth, k=5))
        r10_list.append(compute_recall_at_k(pred, truth, k=10))
        p5_list.append(compute_precision_at_k(pred, truth, k=5))
        mrr_list.append(compute_reciprocal_rank(pred, truth))

    n = len(predictions_per_scenario)
    recall_at_5 = round(sum(r5_list) / n, 4) if n else 0.0
    recall_at_10 = round(sum(r10_list) / n, 4) if n else 0.0
    precision_at_5 = round(sum(p5_list) / n, 4) if n else 0.0
    mrr = round(sum(mrr_list) / n, 4) if n else 0.0

    avg_latency_ms = (
        round(sum(query_latencies_ms) / len(query_latencies_ms), 2)
        if query_latencies_ms
        else None
    )
    hallucination_rate = (
        round(1.0 - faithfulness_rate, 4)
        if faithfulness_rate is not None
        else None
    )

    return {
        "recall_at_5": recall_at_5,
        "recall_at_10": recall_at_10,
        "precision_at_5": precision_at_5,
        "mrr": mrr,
        "avg_query_latency_ms": avg_latency_ms,
        "index_time_s": round(index_time_s, 2) if index_time_s is not None else None,
        "faithfulness": round(faithfulness_rate, 4) if faithfulness_rate is not None else None,
        "hallucination_rate": hallucination_rate,
        "definitions": COMPACT_METRIC_DEFINITIONS,
    }


def evaluate_architecture_performance(
    predictions_per_scenario: List[Dict[str, Any]],
    latencies_ms: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Evaluates prediction quality, ranking quality, compact 5-metric summary,
    and true runtime overhead across benchmark scenarios.
    """
    precisions = []
    recalls = []
    f1s = []
    rrs = []
    aps = []
    ndcgs = []

    for item in predictions_per_scenario:
        pred = item["predicted"]
        truth = item["ground_truth"]

        pq = compute_prediction_quality(pred, truth)
        precisions.append(pq["precision"])
        recalls.append(pq["recall"])
        f1s.append(pq["f1_score"])

        rrs.append(compute_reciprocal_rank(pred, truth))
        aps.append(compute_average_precision(pred, truth))
        ndcgs.append(compute_ndcg_at_k(pred, truth, k=5))

    avg_precision = sum(precisions) / len(precisions) if precisions else 0.0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
    avg_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    mrr = sum(rrs) / len(rrs) if rrs else 0.0
    map_score = sum(aps) / len(aps) if aps else 0.0
    avg_ndcg = sum(ndcgs) / len(ndcgs) if ndcgs else 0.0

    max_rss_mb = get_current_process_ram_mb()
    avg_lat = (
        round(sum(latencies_ms) / len(latencies_ms), 2)
        if latencies_ms
        else None
    )

    compact = evaluate_compact_metrics(
        predictions_per_scenario=predictions_per_scenario,
        query_latencies_ms=latencies_ms,
    )

    return {
        "prediction_quality": {
            "mean_precision": round(avg_precision, 4),
            "mean_recall": round(avg_recall, 4),
            "mean_f1": round(avg_f1, 4),
        },
        "ranking_quality": {
            "mrr": round(mrr, 4),
            "map": round(map_score, 4),
            "ndcg_at_5": round(avg_ndcg, 4),
        },
        "compact_metrics": compact,
        "system_performance": {
            "max_memory_mb": max_rss_mb,
            "avg_latency_ms": avg_lat,
        },
    }


if __name__ == "__main__":
    sample_data = [
        {"predicted": ["A", "B", "C"], "ground_truth": ["A", "B", "D"]},
        {"predicted": ["X", "Y", "Z"], "ground_truth": ["X", "Z", "W"]},
    ]
    res = evaluate_architecture_performance(sample_data, latencies_ms=[1.2, 1.5])
    print("Evaluation Results:", res)
