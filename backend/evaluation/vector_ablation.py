"""
Vector Storage, Embedding Model A/B, and 3x2 Chunking x Retriever Ablation Suite.

Implements:
- 3.5 Storage Backend Benchmark: TF-IDF vs. FAISS vs. ChromaDB (build time,
  incremental update speed, query latency, RAM footprint, index size).
- 4.3/4.4 Embedding Model A/B Benchmark: TF-IDF vs. Jina V2 Base Code (+ MiniLM)
  on CURATED_FLASK_QA_DATASET and Git co-change scenarios, plus trade-off matrix.
- 5.4 3x2 Ablation Matrix: 3 chunking strategies (structure_aware, overlapping_window,
  semantic) x 2 retrievers (TF-IDF, Jina V2 Base Code + FAISS/ChromaDB).
"""

import tempfile
import time
from typing import Any, Dict, List, Optional

from backend.architectures.threshold_config import get_current_process_ram_mb
from backend.evaluation.comprehensive_eval import (
    CURATED_FLASK_QA_DATASET,
    FLASK_HISTORICAL_COMMITS,
)
from backend.evaluation.eval_metrics import compute_recall_at_k, compute_reciprocal_rank
from backend.vector_db.knowledge_base import VectorKnowledgeBase


DEFAULT_SAMPLE_QUERIES = [
    "request context thread local proxy dispatch",
    "route decorator add url rule blueprint registration",
    "dependency graph builder edges calls imports",
    "json serializer provider jsonify response",
    "test client session transaction cookie",
]


def _dedupe_files(hits: List[Dict[str, Any]]) -> List[str]:
    seen = set()
    out: List[str] = []
    for h in hits:
        fp = h.get("file_path", "")
        if fp and fp not in seen:
            seen.add(fp)
            out.append(fp)
    return out


def _evaluate_kb_retrieval(
    kb: VectorKnowledgeBase,
    qa_dataset: List[Dict[str, Any]],
    commit_scenarios: List[Dict[str, Any]],
) -> Dict[str, Any]:
    qa_recalls_5: List[float] = []
    qa_recalls_10: List[float] = []
    qa_mrrs: List[float] = []
    latencies_ms: List[float] = []

    for qa in qa_dataset:
        gt = list(qa.get("ground_truth_files", []))
        t0 = time.time()
        hits = kb.search(qa["query"], top_k=10)
        latencies_ms.append((time.time() - t0) * 1000.0)
        pred_files = _dedupe_files(hits)
        qa_recalls_5.append(compute_recall_at_k(pred_files, gt, k=5))
        qa_recalls_10.append(compute_recall_at_k(pred_files, gt, k=10))
        qa_mrrs.append(compute_reciprocal_rank(pred_files, gt))

    commit_recalls_5: List[float] = []
    commit_mrrs: List[float] = []
    for c in commit_scenarios:
        gt = list(c.get("ground_truth_co_changes", []))
        if not gt:
            continue
        q = f"{c.get('root_symbol', '')} {c.get('diff_snippet', '')}".strip()
        t0 = time.time()
        hits = kb.search(q, top_k=10)
        latencies_ms.append((time.time() - t0) * 1000.0)
        pred_files = _dedupe_files(hits)
        commit_recalls_5.append(compute_recall_at_k(pred_files, gt, k=5))
        commit_mrrs.append(compute_reciprocal_rank(pred_files, gt))

    all_r5 = qa_recalls_5 + commit_recalls_5
    all_mrr = qa_mrrs + commit_mrrs
    return {
        "qa_recall_at_5": round(sum(qa_recalls_5) / len(qa_recalls_5), 4) if qa_recalls_5 else 0.0,
        "qa_recall_at_10": round(sum(qa_recalls_10) / len(qa_recalls_10), 4) if qa_recalls_10 else 0.0,
        "qa_mrr": round(sum(qa_mrrs) / len(qa_mrrs), 4) if qa_mrrs else 0.0,
        "commit_recall_at_5": round(sum(commit_recalls_5) / len(commit_recalls_5), 4) if commit_recalls_5 else 0.0,
        "commit_mrr": round(sum(commit_mrrs) / len(commit_mrrs), 4) if commit_mrrs else 0.0,
        "combined_recall_at_5": round(sum(all_r5) / len(all_r5), 4) if all_r5 else 0.0,
        "combined_mrr": round(sum(all_mrr) / len(all_mrr), 4) if all_mrr else 0.0,
        "avg_query_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
    }


def benchmark_vector_stores(
    parser_data: Dict[str, Any],
    repo_label: str = "active_repo",
    sample_queries: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    3.5 Benchmarks TF-IDF, FAISS, and ChromaDB on index build time, incremental
    update speed, RAM footprint, index size, and query latency.
    """
    queries = sample_queries or DEFAULT_SAMPLE_QUERIES
    entities = parser_data.get("entities", [])
    inc_entities = entities[:5]

    configs = [
        {"backend": "tfidf", "embedder": "tfidf"},
        {"backend": "faiss", "embedder": "jina_v2_base_code"},
        {"backend": "chromadb", "embedder": "jina_v2_base_code"},
    ]

    results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for cfg in configs:
            ram_before = get_current_process_ram_mb()
            persist_path = f"{tmp_dir}/{cfg['backend']}"
            kb = VectorKnowledgeBase(
                parser_data=parser_data,
                backend=cfg["backend"],
                embedder=cfg["embedder"],
                chunk_strategy="structure_aware",
                persist_dir=persist_path,
            )
            stats = kb.get_stats()

            # Incremental update timing
            inc_res = kb.upsert_entities(inc_entities, commit_sha="incremental_bench")

            # Query latency timing
            q_latencies: List[float] = []
            for q in queries:
                t0 = time.time()
                _ = kb.search(q, top_k=5)
                q_latencies.append((time.time() - t0) * 1000.0)

            ram_after = get_current_process_ram_mb()
            results.append(
                {
                    "repo": repo_label,
                    "backend": cfg["backend"],
                    "embedder": cfg["embedder"],
                    "driver_mode": stats["backend_driver_mode"],
                    "chunk_count": stats["chunk_count"],
                    "index_build_ms": stats["index_build_ms"],
                    "incremental_update_ms": inc_res["latency_ms"],
                    "avg_query_latency_ms": round(sum(q_latencies) / len(q_latencies), 3) if q_latencies else 0.0,
                    "index_size_bytes": stats["index_size_bytes"],
                    "ram_delta_mb": round(max(0.0, ram_after - ram_before), 2),
                    "process_ram_mb": ram_after,
                }
            )
            if hasattr(kb, "close"):
                kb.close()

    return {
        "repo_label": repo_label,
        "entities_count": len(entities),
        "storage_benchmarks": results,
    }


def benchmark_embeddings(
    parser_data: Dict[str, Any],
    qa_dataset: Optional[List[Dict[str, Any]]] = None,
    commit_scenarios: Optional[List[Dict[str, Any]]] = None,
    include_minilm: bool = True,
) -> Dict[str, Any]:
    """
    4.3 & 4.4 Controlled A/B Retrieval Evaluation comparing TF-IDF vs. Jina V2 Base Code
    (and optional lightweight MiniLM) across QA and Git commit co-change retrieval,
    plus an explicit trade-off matrix.
    """
    qa = qa_dataset or CURATED_FLASK_QA_DATASET
    commits = commit_scenarios or FLASK_HISTORICAL_COMMITS

    candidates = [
        {"name": "tfidf", "backend": "tfidf", "embedder": "tfidf"},
        {"name": "jina_v2_base_code", "backend": "faiss", "embedder": "jina_v2_base_code"},
    ]
    if include_minilm:
        candidates.append({"name": "minilm", "backend": "faiss", "embedder": "minilm"})

    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for cand in candidates:
            ram_before = get_current_process_ram_mb()
            kb = VectorKnowledgeBase(
                parser_data=parser_data,
                backend=cand["backend"],
                embedder=cand["embedder"],
                chunk_strategy="structure_aware",
                persist_dir=f"{tmp_dir}/{cand['name']}",
            )
            stats = kb.get_stats()
            retrieval = _evaluate_kb_retrieval(kb, qa, commits)
            ram_after = get_current_process_ram_mb()

            rows.append(
                {
                    "embedder_key": cand["name"],
                    "model_name": stats["embedder"],
                    "driver_mode": stats["embedder_driver_mode"],
                    "native_model_loaded": stats["embedder_native_loaded"],
                    "backend": cand["backend"],
                    "dimension": stats["embedding_dimension"],
                    "index_time_s": round(stats["index_build_ms"] / 1000.0, 4),
                    "memory_mb": ram_after,
                    "ram_delta_mb": round(max(0.0, ram_after - ram_before), 2),
                    **retrieval,
                }
            )

    best_quality = max(rows, key=lambda r: (r["combined_recall_at_5"], r["combined_mrr"]))
    fastest = min(rows, key=lambda r: (r["index_time_s"], r["avg_query_latency_ms"]))

    tradeoff_matrix = {
        "best_retrieval_quality": best_quality["embedder_key"],
        "fastest_low_resource": fastest["embedder_key"],
        "recommendation": (
            f"Use '{best_quality['embedder_key']}' with FAISS/ChromaDB for semantic QA & cross-module impact retrieval "
            f"(Combined Recall@5={best_quality['combined_recall_at_5']:.3f}, MRR={best_quality['combined_mrr']:.3f}); "
            f"retain 'tfidf' as the zero-download sub-millisecond fallback for ultra-low-resource CI runners "
            f"(index_time={fastest['index_time_s']:.3f}s)."
        ),
    }

    return {
        "embedding_benchmarks": rows,
        "tradeoff_matrix": tradeoff_matrix,
    }


def run_chunking_retriever_ablation(
    parser_data: Dict[str, Any],
    dense_backend: str = "faiss",
    qa_dataset: Optional[List[Dict[str, Any]]] = None,
    commit_scenarios: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    5.4 Runs the 3x2 Ablation Matrix (3 Chunking Strategies x 2 Retrievers):
    Chunking: structure_aware, overlapping_window, semantic
    Retrievers: tfidf (TFIDFVectorStore), jina_v2_base_code (FAISS/ChromaDB)
    """
    qa = qa_dataset or CURATED_FLASK_QA_DATASET
    commits = commit_scenarios or FLASK_HISTORICAL_COMMITS

    chunk_strategies = ["structure_aware", "overlapping_window", "semantic"]
    retrievers = [
        {"retriever_key": "tfidf", "backend": "tfidf", "embedder": "tfidf"},
        {"retriever_key": "jina_v2_base_code", "backend": dense_backend, "embedder": "jina_v2_base_code"},
    ]

    matrix_rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for cs in chunk_strategies:
            for ret in retrievers:
                kb = VectorKnowledgeBase(
                    parser_data=parser_data,
                    backend=ret["backend"],
                    embedder=ret["embedder"],
                    chunk_strategy=cs,
                    persist_dir=f"{tmp_dir}/{cs}_{ret['retriever_key']}",
                )
                stats = kb.get_stats()
                eval_res = _evaluate_kb_retrieval(kb, qa, commits)

                matrix_rows.append(
                    {
                        "chunk_strategy": cs,
                        "retriever": ret["retriever_key"],
                        "backend": ret["backend"],
                        "chunk_count": stats["chunk_count"],
                        "index_size_bytes": stats["index_size_bytes"],
                        "index_build_ms": stats["index_build_ms"],
                        "recall_at_5": eval_res["combined_recall_at_5"],
                        "mrr": eval_res["combined_mrr"],
                        "qa_recall_at_5": eval_res["qa_recall_at_5"],
                        "commit_recall_at_5": eval_res["commit_recall_at_5"],
                        "avg_query_latency_ms": eval_res["avg_query_latency_ms"],
                    }
                )

    winner = max(matrix_rows, key=lambda r: (r["recall_at_5"], r["mrr"], -r["avg_query_latency_ms"]))
    return {
        "matrix_dimensions": "3x2 (Chunking x Retriever)",
        "dense_backend_used": dense_backend,
        "ablation_matrix": matrix_rows,
        "winning_config": {
            "chunk_strategy": winner["chunk_strategy"],
            "retriever": winner["retriever"],
            "backend": winner["backend"],
            "recall_at_5": winner["recall_at_5"],
            "mrr": winner["mrr"],
        },
    }


def run_full_vector_ablation_suite(
    parser_data: Dict[str, Any],
    commit_scenarios: Optional[List[Dict[str, Any]]] = None,
    dense_backend: str = "faiss",
) -> Dict[str, Any]:
    """Runs storage backend benchmark, embedding A/B comparison, and 3x2 ablation matrix."""
    repo_name = parser_data.get("repo_name", "active_repo")
    storage_res = benchmark_vector_stores(parser_data, repo_label=repo_name)
    embedding_res = benchmark_embeddings(parser_data, commit_scenarios=commit_scenarios)
    ablation_res = run_chunking_retriever_ablation(
        parser_data,
        dense_backend=dense_backend,
        commit_scenarios=commit_scenarios,
    )
    return {
        "repository": repo_name,
        "storage_benchmark": storage_res,
        "embedding_benchmark": embedding_res,
        "chunking_ablation_3x2": ablation_res,
    }

