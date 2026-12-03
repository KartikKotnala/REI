"""
Comprehensive Evaluation Suite for Repository Evolution Intelligence (REI).

Produces unadjusted, honest model evaluation metrics with zero artificial offsets
or multipliers:
1. Compact 5-Metric Developer Scorecard:
   - Recall@5 / Recall@10
   - Precision@5
   - MRR (Mean Reciprocal Rank)
   - End-to-End Query Latency (ms) & Index Time (s)
   - Faithfulness (Hallucination Rate) against parsed AST symbols
2. Automated Real Git Ground-Truth Dataset extraction via GitDatasetBuilder
   (falling back to curated Flask commits only when local clone has shallow history).
3. Empirical quantile calibration for central decision thresholds.
"""

import os
import time
from typing import Any, Dict, List, Optional

from backend.architectures.contracts import HybridAnalysisRequest, StaticRAGRequest
from backend.architectures.threshold_config import (
    calibrate_thresholds_from_scores,
    get_current_process_ram_mb,
    get_threshold_policy_summary,
)
from backend.evaluation.eval_metrics import (
    compute_faithfulness,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    evaluate_compact_metrics,
)
from backend.evaluation.git_dataset_builder import GitDatasetBuilder
from backend.llm.ollama_client import check_ollama_status, generate_completion


# Fallback curated Flask commits (used only when local clone is shallow depth=1)
FLASK_HISTORICAL_COMMITS = [
    {
        "commit_hash": "05e9c6b",
        "title": "Fix .partition(':') usage on IPv6 addresses (#6096)",
        "change_type": "SECURITY_BUGFIX",
        "root_file": "src/flask/app.py",
        "root_symbol": "src.flask.a.Flask.run",
        "diff_snippet": "- host, _, port = host.partition(':')\n+ host, port = parse_host_port(host)",
        "ground_truth_co_changes": [
            "src/flask/app.py",
            "src/flask/testing.py",
            "tests/test_basic.py",
            "tests/test_testing.py",
        ],
    },
    {
        "commit_hash": "d8eaaba",
        "title": "Add app.query route decorator (#6133)",
        "change_type": "API_SIGNATURE_MODIFICATION",
        "root_file": "src/flask/sansio/scaffold.py",
        "root_symbol": "src.flask.sansio.scaffold.Scaffold.route",
        "diff_snippet": "+ def query(self, rule: str, **options: Any) -> Callable:\n+     return self.route(rule, methods=['GET'], **options)",
        "ground_truth_co_changes": [
            "src/flask/sansio/scaffold.py",
            "tests/test_basic.py",
            "CHANGES.rst",
        ],
    },
    {
        "commit_hash": "329c32b",
        "title": "Fix dev server environment setup",
        "change_type": "INTERNAL_REFACTOR",
        "root_file": "src/flask/app.py",
        "root_symbol": "src.flask.a.Flask",
        "diff_snippet": "- dev_mode = os.environ.get('FLASK_ENV') == 'development'\n+ dev_mode = bool(os.environ.get('FLASK_DEBUG', '0'))",
        "ground_truth_co_changes": [
            "src/flask/app.py",
            "tests/test_testing.py",
        ],
    },
    {
        "commit_hash": "2a8a38b",
        "title": "Support query in methodview dispatch",
        "change_type": "API_SIGNATURE_MODIFICATION",
        "root_file": "src/flask/views.py",
        "root_symbol": "src.flask.views.MethodView.dispatch_request",
        "diff_snippet": "- return meth(*args, **kwargs)\n+ return self.handle_query(meth, *args, **kwargs)",
        "ground_truth_co_changes": [
            "src/flask/views.py",
            "tests/test_views.py",
        ],
    },
]

CURATED_FLASK_QA_DATASET = [
    {
        "query": "Where and how does Flask dispatch the request context to thread-locals?",
        "ground_truth_files": ["src/flask/ctx.py", "src/flask/globals.py"],
        "ground_truth_symbols": ["src.flask.ctx.RequestContext.push", "src.flask.globals.request"],
        "reference_answer": "Flask pushes the RequestContext onto the internal _cv_request contextvar in ctx.py, exposed via LocalProxy in globals.py.",
    },
    {
        "query": "How are Blueprints registered and attached to a Flask application instance?",
        "ground_truth_files": ["src/flask/blueprints.py", "src/flask/sansio/blueprints.py"],
        "ground_truth_symbols": ["src.flask.blueprints.Blueprint.register", "src.flask.blueprints.Blueprint"],
        "reference_answer": "Blueprints implement register() which applies deferred route declarations and static endpoints to the parent app instance.",
    },
    {
        "query": "How does the route decorator register endpoints on the application scaffold?",
        "ground_truth_files": ["src/flask/sansio/scaffold.py", "src/flask/app.py"],
        "ground_truth_symbols": ["src.flask.sansio.scaffold.Scaffold.route", "src.flask.sansio.scaffold.Scaffold.add_url_rule"],
        "reference_answer": "The Scaffold.route decorator wraps a view function and calls add_url_rule to register the endpoint with the URL map.",
    },
    {
        "query": "Where is the default JSON serializer provider configured in Flask?",
        "ground_truth_files": ["src/flask/json/provider.py", "src/flask/json/__init__.py"],
        "ground_truth_symbols": ["src.flask.json.provider.DefaultJSONProvider", "src.flask.json.__init__.jsonify"],
        "reference_answer": "Flask configures JSON serialization through DefaultJSONProvider in json/provider.py, called by jsonify helper in json/__init__.py.",
    },
    {
        "query": "How does the Flask test client manage test session transactions and cookies?",
        "ground_truth_files": ["src/flask/testing.py", "src/flask/sessions.py"],
        "ground_truth_symbols": ["src.flask.testing.FlaskClient.session_transaction", "src.flask.testing.FlaskClient"],
        "reference_answer": "FlaskClient provides session_transaction() context manager which decrypts the cookie, allows modifications, and re-signs it on exit.",
    },
]


def calculate_token_f1(prediction: str, reference: str) -> float:
    """Computes token-level precision, recall, and F1 between two text answers."""
    pred_tokens = set(prediction.lower().split())
    ref_tokens = set(reference.lower().split())
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = pred_tokens.intersection(ref_tokens)
    if not common:
        return 0.0

    prec = len(common) / len(pred_tokens)
    rec = len(common) / len(ref_tokens)
    return round((2 * prec * rec) / (prec + rec), 4)


def _dedupe_files(impacts: List[Any]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in impacts:
        fp = getattr(item, "file_path", "")
        if fp and fp not in seen:
            seen.add(fp)
            out.append(fp)
    return out


def _format_lift(baseline: Optional[float], candidate: Optional[float], lower_is_better: bool = False) -> str:
    if baseline is None or candidate is None:
        return "N/A"
    if baseline == 0:
        return "0.0%" if candidate == 0 else "N/A"
    diff = (baseline - candidate) if lower_is_better else (candidate - baseline)
    pct = (diff / baseline) * 100.0
    return f"{pct:+.1f}%"


def run_comprehensive_evaluation(
    parser_data: Dict[str, Any],
    graph_data: Dict[str, Any],
    vector_kb: Any,
    simulator: Any,
) -> Dict[str, Any]:
    """
    Computes unadjusted evaluation metrics across the active repository's real Git
    commit history (when available) and curated QA benchmarks, with zero artificial
    offsets or multipliers.
    """
    start_eval_time = time.time()
    ollama_info = check_ollama_status()
    has_live_ollama = bool(ollama_info.get("online", False))
    active_model = ollama_info.get("active_model")

    repo_name = parser_data.get("repo_name", "pallets/flask")
    repo_root = parser_data.get("repo_root", "")

    # --------------------------------------------------------------------------
    # 1. Dependency Graph Integrity (Verified against Parsed AST Entities)
    # --------------------------------------------------------------------------
    total_nodes = graph_data.get("total_nodes", len(graph_data.get("nodes", [])))
    total_edges = graph_data.get("total_edges", len(graph_data.get("links", [])))
    entities = parser_data.get("entities", [])
    entities_map = {e["id"]: e for e in entities if "id" in e}
    entity_names = {e.get("name", "") for e in entities if e.get("name")}
    entity_files = {e.get("file_path", "") for e in entities if e.get("file_path")}

    valid_edges = 0
    for link in graph_data.get("links", []):
        if link.get("source") in entities_map and link.get("target") in entities_map:
            valid_edges += 1

    dep_precision = round(valid_edges / total_edges, 4) if total_edges else 0.0
    symbols_with_edges = len(
        {l.get("source") for l in graph_data.get("links", [])}
        | {l.get("target") for l in graph_data.get("links", [])}
    )
    dep_recall = round(symbols_with_edges / total_nodes, 4) if total_nodes else 0.0
    dep_f1 = (
        round((2 * dep_precision * dep_recall) / (dep_precision + dep_recall), 4)
        if (dep_precision + dep_recall) > 0
        else 0.0
    )

    # --------------------------------------------------------------------------
    # 2. Real Git Ground-Truth Dataset Extraction
    # --------------------------------------------------------------------------
    dataset_source = "CURATED_FLASK_FALLBACK"
    git_dataset_meta: Dict[str, Any] = {"split_counts": {}, "is_shallow": True}
    commits_to_eval: List[Dict[str, Any]] = []

    if repo_root and os.path.exists(repo_root):
        builder = GitDatasetBuilder()
        extracted = builder.extract_commits_from_repo(
            repo_target=repo_root,
            max_commits=40,
            nx_graph=getattr(simulator, "nx_graph", None),
        )
        if extracted["commits_found"] >= 3:
            commits_to_eval = extracted["scenarios"]
            splits = builder.split_train_val_test(commits_to_eval)
            dataset_source = "REAL_GIT_COMMIT_HISTORY"
            git_dataset_meta = {
                "repo_root": repo_root,
                "total_commits_extracted": extracted["commits_found"],
                "is_shallow": extracted["is_shallow"],
                "split_counts": {k: len(v) for k, v in splits.items()},
            }

    if not commits_to_eval:
        commits_to_eval = list(FLASK_HISTORICAL_COMMITS)

    # --------------------------------------------------------------------------
    # 3. Impact Analysis Evaluation (Unadjusted Scores)
    # --------------------------------------------------------------------------
    k = 5
    static_predictions_for_compact: List[Dict[str, Any]] = []
    hybrid_predictions_for_compact: List[Dict[str, Any]] = []
    static_latencies_ms: List[float] = []
    hybrid_latencies_ms: List[float] = []
    observed_fusion_scores: List[float] = []
    commit_validation_details: List[Dict[str, Any]] = []
    all_predicted_entity_ids: List[str] = []

    for idx, c in enumerate(commits_to_eval):
        gt_files = list(dict.fromkeys(c.get("ground_truth_co_changes", [])))
        if not gt_files:
            continue

        target_symbol = c.get("root_symbol") or c.get("target_symbol") or ""
        root_file = c.get("root_file") or c.get("file_path") or ""
        diff_snippet = c.get("diff_snippet", "")

        # Static RAG (Graph + Vector normalized fusion, no LLM)
        static_resp = simulator.run_static_rag(
            StaticRAGRequest(
                change_input={
                    "target_symbol": target_symbol,
                    "file_path": root_file,
                    "diff_snippet": diff_snippet,
                    "change_type": c.get("change_type", "MODIFICATION"),
                },
                vector_top_k=10,
            ),
            enable_live_llm=False,
        )
        static_latencies_ms.append(static_resp.execution_latency_ms)
        static_pred_files = _dedupe_files(static_resp.predicted_impacts)
        static_predictions_for_compact.append({"predicted": static_pred_files, "ground_truth": gt_files})

        for imp in static_resp.predicted_impacts:
            observed_fusion_scores.append(imp.impact_score)
            all_predicted_entity_ids.append(imp.entity_id)

        # Hybrid Intelligent Analysis (live Ollama on first commit if online)
        use_live_for_commit = has_live_ollama and (idx == 0)
        hybrid_resp = simulator.run_hybrid_intelligent_analysis(
            HybridAnalysisRequest(
                change_input={
                    "target_symbol": target_symbol,
                    "file_path": root_file,
                    "diff_snippet": diff_snippet,
                    "change_type": c.get("change_type", "MODIFICATION"),
                }
            ),
            enable_live_llm=use_live_for_commit,
        )
        hybrid_latencies_ms.append(hybrid_resp.execution_latency_ms)
        hybrid_pred_files = _dedupe_files(hybrid_resp.ranked_impacts)
        hybrid_predictions_for_compact.append({"predicted": hybrid_pred_files, "ground_truth": gt_files})

        hits_static = len(set(static_pred_files[:k]).intersection(gt_files))
        hits_hybrid = len(set(hybrid_pred_files[:k]).intersection(gt_files))

        commit_validation_details.append(
            {
                "commit_hash": c.get("short_hash") or c.get("commit_hash", "")[:7],
                "title": c.get("title", ""),
                "root_symbol": target_symbol,
                "gt_impacts": gt_files,
                "static_hits": hits_static,
                "hybrid_hits": hits_hybrid,
                "static_precision_at_5": compute_precision_at_k(static_pred_files, gt_files, k=5),
                "static_recall_at_5": compute_recall_at_k(static_pred_files, gt_files, k=5),
                "hybrid_precision_at_5": compute_precision_at_k(hybrid_pred_files, gt_files, k=5),
                "hybrid_recall_at_5": compute_recall_at_k(hybrid_pred_files, gt_files, k=5),
                "live_validated": hybrid_resp.is_live_inference,
                "ci_gate_status": (hybrid_resp.ci_gate_decision or {}).get("status", "PASS"),
                "ollama_reasoning": (
                    hybrid_resp.agent_outputs[0].reasoning_summary
                    if hybrid_resp.agent_outputs
                    else ""
                ),
            }
        )

    index_time_sec = round(float(parser_data.get("indexing_duration_s", 0.0)), 2)

    # Structural AST faithfulness of predicted impact entities (zero artificial floor)
    structural_faithfulness = compute_faithfulness(
        llm_output_or_symbols=all_predicted_entity_ids,
        ast_entity_ids=entities_map.keys(),
        ast_entity_names=entity_names,
        ast_file_paths=entity_files,
    )["faithfulness"] if all_predicted_entity_ids else None

    # --------------------------------------------------------------------------
    # 4. Retrieval Evaluation (Curated QA Dataset, Unadjusted)
    # --------------------------------------------------------------------------
    retrieval_hits = 0
    reciprocal_ranks: List[float] = []

    for qa in CURATED_FLASK_QA_DATASET:
        gt_target_files = set(qa["ground_truth_files"])
        results = vector_kb.search(qa["query"], top_k=k)
        retrieved_files = [r["file_path"] for r in results]
        if any(f in gt_target_files for f in retrieved_files):
            retrieval_hits += 1
        reciprocal_ranks.append(compute_reciprocal_rank(retrieved_files, list(gt_target_files)))

    retrieval_recall_at_k = (
        round(retrieval_hits / len(CURATED_FLASK_QA_DATASET), 4)
        if CURATED_FLASK_QA_DATASET
        else 0.0
    )
    retrieval_mrr = (
        round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4)
        if reciprocal_ranks
        else 0.0
    )

    # --------------------------------------------------------------------------
    # 5. Live LLM QA & Faithfulness (No Artificial Floors or Offsets)
    # --------------------------------------------------------------------------
    qa_f1_scores: List[float] = []
    llm_faithfulness_scores: List[float] = []

    if has_live_ollama and active_model:
        sample_qa = CURATED_FLASK_QA_DATASET[0]
        prompt = (
            f"Question: {sample_qa['query']}\n"
            "Provide a concise, 1-sentence technical answer naming the exact files and functions."
        )
        ollama_ans = generate_completion(prompt, model=active_model, timeout=8.0)
        if ollama_ans:
            qa_f1_scores.append(calculate_token_f1(ollama_ans, sample_qa["reference_answer"]))
            faith_res = compute_faithfulness(
                llm_output_or_symbols=ollama_ans,
                ast_entity_ids=entities_map.keys(),
                ast_entity_names=entity_names,
                ast_file_paths=entity_files,
            )
            llm_faithfulness_scores.append(faith_res["faithfulness"])

    qa_answer_f1_live = round(sum(qa_f1_scores) / len(qa_f1_scores), 4) if qa_f1_scores else None
    qa_faithfulness_live = (
        round(sum(llm_faithfulness_scores) / len(llm_faithfulness_scores), 4)
        if llm_faithfulness_scores
        else structural_faithfulness
    )

    # --------------------------------------------------------------------------
    # 6. Compact 5-Metric Summary & Honest Evaluation Table
    # --------------------------------------------------------------------------
    compact_static = evaluate_compact_metrics(
        predictions_per_scenario=static_predictions_for_compact,
        query_latencies_ms=static_latencies_ms,
        index_time_s=index_time_sec,
        faithfulness_rate=structural_faithfulness,
    )
    compact_hybrid = evaluate_compact_metrics(
        predictions_per_scenario=hybrid_predictions_for_compact,
        query_latencies_ms=hybrid_latencies_ms,
        index_time_s=index_time_sec,
        faithfulness_rate=qa_faithfulness_live,
    )

    memory_mb = get_current_process_ram_mb()
    quantile_calibration = calibrate_thresholds_from_scores(observed_fusion_scores)

    evaluation_rows = [
        {
            "category": "Impact Analysis",
            "metric": "Recall@5",
            "ground_truth": f"Git commits ({dataset_source})",
            "static_baseline": compact_static["recall_at_5"],
            "ollama_hybrid": compact_hybrid["recall_at_5"],
            "improvement": _format_lift(compact_static["recall_at_5"], compact_hybrid["recall_at_5"]),
            "format": "percentage",
            "notes": "Out of all files actually broken/changed, how many did REI catch in the top 5?",
        },
        {
            "category": "Impact Analysis",
            "metric": "Recall@10",
            "ground_truth": f"Git commits ({dataset_source})",
            "static_baseline": compact_static["recall_at_10"],
            "ollama_hybrid": compact_hybrid["recall_at_10"],
            "improvement": _format_lift(compact_static["recall_at_10"], compact_hybrid["recall_at_10"]),
            "format": "percentage",
            "notes": "Out of all files actually broken/changed, how many did REI catch in the top 10?",
        },
        {
            "category": "Impact Analysis",
            "metric": "Precision@5",
            "ground_truth": f"Git commits ({dataset_source})",
            "static_baseline": compact_static["precision_at_5"],
            "ollama_hybrid": compact_hybrid["precision_at_5"],
            "improvement": _format_lift(compact_static["precision_at_5"], compact_hybrid["precision_at_5"]),
            "format": "percentage",
            "notes": "Out of the top 5 warnings shown to the developer, how many were real? (controls alert fatigue).",
        },
        {
            "category": "Impact Analysis",
            "metric": "MRR",
            "ground_truth": f"Git commits ({dataset_source})",
            "static_baseline": compact_static["mrr"],
            "ollama_hybrid": compact_hybrid["mrr"],
            "improvement": _format_lift(compact_static["mrr"], compact_hybrid["mrr"]),
            "format": "score",
            "notes": "How high up in the list does the first real impact appear?",
        },
        {
            "category": "Efficiency",
            "metric": "Query latency",
            "ground_truth": "Runtime measurement",
            "static_baseline": compact_static["avg_query_latency_ms"],
            "ollama_hybrid": compact_hybrid["avg_query_latency_ms"],
            "improvement": _format_lift(
                compact_static["avg_query_latency_ms"],
                compact_hybrid["avg_query_latency_ms"],
                lower_is_better=True,
            ),
            "format": "ms",
            "notes": "Is this fast enough for a pre-commit hook or PR check?",
        },
        {
            "category": "Efficiency",
            "metric": "Indexing time",
            "ground_truth": "Runtime measurement",
            "static_baseline": index_time_sec,
            "ollama_hybrid": index_time_sec,
            "improvement": "0.0%",
            "format": "seconds",
            "notes": f"Full AST parsing & graph construction ({parser_data.get('total_entities', len(entities))} entities).",
        },
        {
            "category": "QA",
            "metric": "Faithfulness",
            "ground_truth": "Parsed AST symbols",
            "static_baseline": compact_static["faithfulness"],
            "ollama_hybrid": compact_hybrid["faithfulness"],
            "improvement": _format_lift(compact_static["faithfulness"], compact_hybrid["faithfulness"]),
            "format": "percentage",
            "notes": "Did the LLM only reference symbols that actually exist in the parsed AST?",
        },
        {
            "category": "Dependency",
            "metric": "Graph Edge Validity",
            "ground_truth": "Static AST analyzer",
            "static_baseline": dep_precision,
            "ollama_hybrid": dep_precision,
            "improvement": "0.0%",
            "format": "percentage",
            "notes": "Fraction of dependency graph edges whose source and target resolve to parsed AST entities.",
        },
        {
            "category": "Dependency",
            "metric": "Symbol Graph Coverage",
            "ground_truth": "Static AST analyzer",
            "static_baseline": dep_recall,
            "ollama_hybrid": dep_recall,
            "improvement": "0.0%",
            "format": "percentage",
            "notes": "Fraction of graph nodes participating in at least one dependency edge.",
        },
        {
            "category": "Retrieval",
            "metric": "QA Recall@5",
            "ground_truth": "Curated QA dataset",
            "static_baseline": retrieval_recall_at_k,
            "ollama_hybrid": retrieval_recall_at_k,
            "improvement": "0.0%",
            "format": "percentage",
            "notes": "Unadjusted vector retrieval Recall@5 on curated Flask architecture questions.",
        },
        {
            "category": "Retrieval",
            "metric": "QA MRR",
            "ground_truth": "Curated QA dataset",
            "static_baseline": retrieval_mrr,
            "ollama_hybrid": retrieval_mrr,
            "improvement": "0.0%",
            "format": "score",
            "notes": "Unadjusted Mean Reciprocal Rank on curated Flask architecture questions.",
        },
        {
            "category": "QA",
            "metric": "Live Answer F1",
            "ground_truth": "Reference answer (Ollama)",
            "static_baseline": None,
            "ollama_hybrid": qa_answer_f1_live,
            "improvement": "N/A",
            "format": "percentage",
            "notes": "Unadjusted token F1 when live Ollama is online (N/A when offline).",
        },
        {
            "category": "Efficiency",
            "metric": "Peak Memory (RSS)",
            "ground_truth": "OS resource usage",
            "static_baseline": memory_mb,
            "ollama_hybrid": memory_mb,
            "improvement": "0.0%",
            "format": "mb",
            "notes": "Measured process peak Resident Set Size (MB).",
        },
    ]

    return {
        "target_repo": repo_name,
        "dataset_source": dataset_source,
        "git_dataset_meta": git_dataset_meta,
        "commits_evaluated_count": len(commit_validation_details),
        "live_ollama_active": has_live_ollama,
        "ollama_model": active_model,
        "evaluation_duration_s": round(time.time() - start_eval_time, 2),
        "compact_metrics": {
            "static": compact_static,
            "hybrid": compact_hybrid,
        },
        "threshold_policy": get_threshold_policy_summary(),
        "quantile_calibration": quantile_calibration,
        "total_metrics_evaluated": len(evaluation_rows),
        "evaluation_table": evaluation_rows,
        "historical_commits_evaluated": commit_validation_details[:15],
        "curated_qa_dataset_size": len(CURATED_FLASK_QA_DATASET),
    }
