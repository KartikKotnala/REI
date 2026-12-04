"""
FastAPI Server for Repository Evolution Intelligence (REI) Backend.
Serves AST entities, dependency graphs, vector knowledge base searches, impact simulations, and evaluation benchmarks.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any, List, Optional
import os
import time
from pydantic import BaseModel

from backend.parser.repo_parser import parse_smartfix_repository, parse_git_repository
from backend.graph.dependency_graph import build_smartfix_dependency_graph, DependencyGraphBuilder
from backend.vector_db.knowledge_base import build_smartfix_vector_kb, build_vector_kb
from backend.architectures.contracts import (
    StaticRAGRequest,
    HybridAnalysisRequest,
    CANDIDATE_MODELS_MATRIX,
)
from backend.architectures.simulator import REIArchitectureSimulator
from backend.evaluation.benchmark_dataset import get_benchmark_scenarios, get_benchmark_metadata
from backend.evaluation.dynamic_benchmark import DynamicBenchmarkGenerator
from backend.evaluation.git_dataset_builder import GitDatasetBuilder
from backend.evaluation.alpha_tuner import validate_dynamic_vs_fixed_alpha
from backend.architectures.threshold_config import get_threshold_policy_summary
from backend.evaluation.model_selector import ModelSelectionEngine, SELECTION_PROFILES
from backend.evaluation.threshold_calibrator import DecisionThresholdCalibrator
from backend.evaluation.eval_metrics import evaluate_architecture_performance, compute_prediction_quality
from backend.evaluation.comprehensive_eval import run_comprehensive_evaluation
from backend.evaluation.vector_ablation import run_full_vector_ablation_suite
from backend.llm.ollama_client import check_ollama_status

app = FastAPI(
    title="Repository Evolution Intelligence (REI) API",
    description="LLM-RAG Software Change-Impact Analysis Engine",
    version="1.0.0",
)

# Enable CORS for React frontend (Render Static Site + local dev)
_cors_raw = os.getenv("REI_CORS_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)

import urllib.parse
import logging
from backend.parser.git_service import GitService

logger = logging.getLogger(__name__)

PRESET_REPOSITORIES = [
    {
        "id": "pallets/flask",
        "name": "Flask",
        "description": "Python web microframework",
        "git_url": "https://github.com/pallets/flask",
        "stars": "66k+",
    },
    {
        "id": "psf/requests",
        "name": "Requests",
        "description": "HTTP for Humans",
        "git_url": "https://github.com/psf/requests",
        "stars": "51k+",
    },
    {
        "id": "pallets/click",
        "name": "Click",
        "description": "Composable CLI creation toolkit",
        "git_url": "https://github.com/pallets/click",
        "stars": "15k+",
    },
    {
        "id": "tiangolo/fastapi",
        "name": "FastAPI",
        "description": "Modern high-performance web framework",
        "git_url": "https://github.com/tiangolo/fastapi",
        "stars": "75k+",
    },
    {
        "id": "SmartFix",
        "name": "SmartFix",
        "description": "Active REI Workspace & Local Monorepo Testbed",
        "git_url": "",
        "stars": "Local",
    },
]

FLASK_GIT_URL = "https://github.com/pallets/flask"
current_target = "pallets/flask"
parser_data_cache: Dict[str, Any] = {}
graph_json_cache: Dict[str, Any] = {}
vector_kb_cache: Any = None
simulator: Any = None
comprehensive_eval_cache: Any = None
dynamic_benchmark_cache: Any = None
alpha_sweep_cache: Any = None
vector_ablation_cache: Any = None


def normalize_git_target(target: str):
    """
    Normalizes a repository target string into a (display_name, git_url_or_none) tuple.
    Handles shorthand 'owner/repo', full https/ssh URLs, and preset names.
    """
    target = (target or "").strip()
    if not target or target.lower() == "smartfix":
        return "SmartFix", None

    # Check preset matches
    for p in PRESET_REPOSITORIES:
        if target.lower() in [p["id"].lower(), p["name"].lower()]:
            return p["id"], p["git_url"] or None

    # Full git URL
    if target.startswith("http://") or target.startswith("https://") or target.startswith("git@") or target.startswith("ssh://"):
        parsed = urllib.parse.urlparse(target)
        path = parsed.path.strip("/").removesuffix(".git")
        display = path if path else target
        return display, target

    # Shorthand 'owner/repo'
    if "/" in target and not target.startswith("."):
        parts = [p for p in target.split("/") if p]
        if len(parts) == 2:
            return target, f"https://github.com/{target}"

    return target, None


def load_repository(target: str = "pallets/flask") -> float:
    global parser_data_cache, graph_json_cache, vector_kb_cache, simulator, current_target, comprehensive_eval_cache, dynamic_benchmark_cache, alpha_sweep_cache, vector_ablation_cache
    comprehensive_eval_cache = None
    dynamic_benchmark_cache = None
    alpha_sweep_cache = None
    vector_ablation_cache = None
    start_t = time.time()
    display_name, git_url = normalize_git_target(target)
    print(f"Loading target repository: '{display_name}' (Git URL: {git_url})...")

    try:
        if git_url:
            parser_data_cache = parse_git_repository(git_url=git_url)
            current_target = display_name
        else:
            parser_data_cache = parse_smartfix_repository()
            current_target = "SmartFix"

        graph_builder = DependencyGraphBuilder(parser_data_cache)
        graph_builder.build_graph()
        graph_json_cache = graph_builder.to_json()
        vector_kb_cache = build_smartfix_vector_kb(parser_data_cache)
        simulator = REIArchitectureSimulator(parser_data=parser_data_cache)
        duration = round((time.time() - start_t) * 1000, 1)
        print(f"Target repository '{current_target}' initialized in {duration}ms! ({parser_data_cache.get('total_entities', 0)} entities, {graph_json_cache.get('total_nodes', 0)} nodes, {graph_json_cache.get('total_edges', 0)} edges)")
        return duration
    except Exception as e:
        logger.error(f"Failed to load repository '{target}': {e}")
        raise HTTPException(status_code=400, detail=f"Failed to load repository '{target}': {str(e)}")


# Initialize default repository with graceful local fallback for cloud cold starts
_startup_target = os.getenv("REI_DEFAULT_REPO", "pallets/flask")
try:
    load_repository(_startup_target)
except Exception as _startup_err:
    logger.warning(f"Startup load for '{_startup_target}' failed ({_startup_err}); falling back to SmartFix.")
    load_repository("SmartFix")


@app.get("/")
def root_status():
    return {
        "service": "Repository Evolution Intelligence (REI) API",
        "status": "online",
        "active_target": current_target,
        "docs": "/docs",
        "health": "/api/health",
    }


class VectorSearchRequest(BaseModel):
    query: str
    top_k: int = 5
    filters: Optional[Dict[str, Any]] = None


class VectorConfigRequest(BaseModel):
    backend: str = "tfidf"  # 'tfidf' | 'faiss' | 'chromadb'
    embedder: str = "tfidf"  # 'tfidf' | 'jina_v2_base_code' | 'minilm' | 'ollama'
    chunk_strategy: str = "structure_aware"  # 'structure_aware' | 'overlapping_window' | 'semantic'


class TargetRepoRequest(BaseModel):
    target: str = "pallets/flask"


@app.get("/api/health")
def health_check():
    from backend.architectures.ollama_client import ollama_client
    benchmark_meta = get_benchmark_metadata()
    ollama_info = check_ollama_status()
    return {
        "status": "online",
        "system": "Repository Evolution Intelligence (REI)",
        "target_repo": current_target,
        "repo_name": parser_data_cache.get("repo_name", current_target),
        "git_url": parser_data_cache.get("git_remote", FLASK_GIT_URL if "flask" in current_target.lower() else ""),
        "benchmark_version": benchmark_meta["version"],
        "benchmark_testbed": benchmark_meta["testbed"],
        "git_branch": parser_data_cache.get("git_branch", "main"),
        "git_commit": parser_data_cache.get("git_commit", ""),
        "entities_count": parser_data_cache.get("total_entities", 0),
        "graph_nodes": graph_json_cache.get("total_nodes", 0),
        "graph_edges": graph_json_cache.get("total_edges", 0),
        "ollama": ollama_info,
    }


@app.get("/api/repository/presets")
def get_repository_presets():
    return {
        "presets": PRESET_REPOSITORIES,
        "active_target": current_target,
    }


@app.post("/api/repository/validate")
def validate_repository_url(req: TargetRepoRequest):
    display_name, git_url = normalize_git_target(req.target)
    if not git_url:
        return {
            "valid": True,
            "target": display_name,
            "git_url": "",
            "message": "Local repository target recognized."
        }

    vcs = GitService()
    is_valid = vcs.validate_remote_url(git_url)
    return {
        "valid": is_valid,
        "target": display_name,
        "git_url": git_url,
        "message": "Repository is accessible on remote Git host." if is_valid else "Repository could not be reached via Git CLI. Verify the URL is public and correctly typed."
    }


@app.post("/api/repository/target")
def switch_target_repository(req: TargetRepoRequest):
    duration = load_repository(req.target)
    return {
        "status": "success",
        "target": current_target,
        "repo_name": parser_data_cache.get("repo_name", current_target),
        "git_url": parser_data_cache.get("git_remote", ""),
        "git_branch": parser_data_cache.get("git_branch", "main"),
        "git_commit": parser_data_cache.get("git_commit", ""),
        "entities_count": parser_data_cache.get("total_entities", 0),
        "graph_nodes": graph_json_cache.get("total_nodes", 0),
        "graph_edges": graph_json_cache.get("total_edges", 0),
        "processing_time_ms": duration,
    }


@app.get("/api/llm/status")
def get_llm_status():
    return check_ollama_status()


@app.get("/api/parser/entities")
def get_entities(limit: int = 100, entity_type: Optional[str] = None):
    entities = parser_data_cache["entities"]
    if entity_type:
        entities = [e for e in entities if e["type"] == entity_type]
    return {
        "total": len(entities),
        "entities": entities[:limit],
    }


@app.get("/api/graph/dependency")
def get_dependency_graph():
    return graph_json_cache


@app.get("/api/graph/hubs")
def get_graph_hubs(top_k: int = 25):
    """
    Returns the top-K architectural hub entities by total degree centrality for default overview.
    """
    g = getattr(simulator, "nx_graph", None)
    if not g or len(g.nodes) == 0:
        return {"hubs": [], "total_graph_nodes": 0, "total_graph_edges": 0}

    degrees = dict(g.degree())
    sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:top_k]

    hubs = []
    for nid, deg in sorted_nodes:
        ndata = g.nodes.get(nid, {})
        hubs.append({
            "id": nid,
            "name": ndata.get("name", nid),
            "type": ndata.get("type", "class"),
            "file_path": ndata.get("file_path", ""),
            "degree": deg,
            "in_degree": g.in_degree(nid) if hasattr(g, "in_degree") else 0,
            "out_degree": g.out_degree(nid) if hasattr(g, "out_degree") else 0,
        })

    return {
        "count": len(hubs),
        "total_graph_nodes": len(g.nodes),
        "total_graph_edges": len(g.edges),
        "hubs": hubs,
    }


@app.get("/api/graph/path-trace")
def trace_dependency_path(source: str, target: str):
    """
    Finds the shortest transitive dependency path between two entities in the active repository graph.
    """
    import networkx as nx
    g = getattr(simulator, "nx_graph", None)
    if not g or len(g.nodes) == 0:
        raise HTTPException(status_code=400, detail="Dependency graph not initialized")

    def match_node(query: str):
        if g.has_node(query):
            return query
        q_lower = query.lower()
        for n in g.nodes:
            if q_lower == n.lower() or q_lower in n.lower():
                return n
        return None

    src_node = match_node(source)
    tgt_node = match_node(target)

    if not src_node:
        raise HTTPException(status_code=404, detail=f"Source entity '{source}' not found in dependency graph")
    if not tgt_node:
        raise HTTPException(status_code=404, detail=f"Target entity '{target}' not found in dependency graph")

    if src_node == tgt_node:
        return {
            "connected": True,
            "path_type": "SAME_NODE",
            "hop_distance": 0,
            "source": src_node,
            "target": tgt_node,
            "path_nodes": [{"id": src_node, "name": g.nodes[src_node].get("name", src_node), "type": g.nodes[src_node].get("type", "function")}],
            "path_edges": [],
        }

    try:
        # Check directed path first
        if nx.has_path(g, src_node, tgt_node):
            path_nodes = nx.shortest_path(g, src_node, tgt_node)
            path_type = "DIRECTED_FORWARD"
        elif nx.has_path(g, tgt_node, src_node):
            path_nodes = nx.shortest_path(g, tgt_node, src_node)
            path_type = "DIRECTED_REVERSE"
        else:
            # Fall back to undirected connectivity
            undirected_g = g.to_undirected()
            if nx.has_path(undirected_g, src_node, tgt_node):
                path_nodes = nx.shortest_path(undirected_g, src_node, tgt_node)
                path_type = "UNDIRECTED_TRANSITIVE"
            else:
                return {
                    "connected": False,
                    "source": src_node,
                    "target": tgt_node,
                    "path_nodes": [],
                    "path_edges": [],
                    "message": f"No dependency propagation path exists between '{src_node}' and '{tgt_node}'."
                }

        path_edges = []
        for i in range(len(path_nodes) - 1):
            u, v = path_nodes[i], path_nodes[i + 1]
            edge_data = g.get_edge_data(u, v) or g.get_edge_data(v, u) or {}
            path_edges.append({
                "source": u,
                "target": v,
                "relation": edge_data.get("relation", "DEPENDS_ON")
            })

        node_details = []
        for nid in path_nodes:
            ndata = g.nodes.get(nid, {})
            node_details.append({
                "id": nid,
                "name": ndata.get("name", nid),
                "type": ndata.get("type", "function"),
                "file_path": ndata.get("file_path", "")
            })

        return {
            "connected": True,
            "path_type": path_type,
            "hop_distance": len(path_nodes) - 1,
            "source": src_node,
            "target": tgt_node,
            "path_nodes": node_details,
            "path_edges": path_edges,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error tracing path: {str(e)}")


@app.get("/api/vector-db/config")
def get_vector_kb_config():
    """Returns active vector store backend, embedder, chunker stats, and available options."""
    return {
        "active": vector_kb_cache.get_stats() if vector_kb_cache else {},
        "available_backends": ["tfidf", "faiss", "chromadb"],
        "available_embedders": ["tfidf", "jina_v2_base_code", "minilm", "ollama"],
        "available_chunk_strategies": ["structure_aware", "overlapping_window", "semantic"],
    }


@app.post("/api/vector-db/configure")
def configure_vector_kb(req: VectorConfigRequest):
    """Reconfigures the active VectorKnowledgeBase backend, embedder, and chunking strategy."""
    global vector_kb_cache, comprehensive_eval_cache, alpha_sweep_cache
    vector_kb_cache = build_vector_kb(
        parser_data=parser_data_cache,
        backend=req.backend,
        embedder=req.embedder,
        chunk_strategy=req.chunk_strategy,
    )
    if simulator is not None:
        simulator.vector_kb = vector_kb_cache
    comprehensive_eval_cache = None
    alpha_sweep_cache = None
    return {
        "status": "success",
        "stats": vector_kb_cache.get_stats(),
    }


@app.post("/api/vector-db/search")
def search_vector_kb(req: Optional[VectorSearchRequest] = None, query: Optional[str] = None, top_k: int = 5):
    q = req.query if req else (query or "")
    k = req.top_k if req else top_k
    filters = req.filters if req else None
    results = vector_kb_cache.search(q, top_k=k, filters=filters)
    return {
        "query": q,
        "count": len(results),
        "filters": filters,
        "kb_stats": vector_kb_cache.get_stats(),
        "results": results,
    }


@app.post("/api/impact/simulate/static")
def simulate_static_rag(req: StaticRAGRequest):
    return simulator.run_static_rag(req)


@app.post("/api/impact/simulate/hybrid")
def simulate_hybrid_analysis(req: HybridAnalysisRequest):
    return simulator.run_hybrid_intelligent_analysis(req)


@app.get("/api/architectures")
def get_architectures_spec():
    return {
        "sub_13b_model_matrix": CANDIDATE_MODELS_MATRIX,
        "architectures": [
            {
                "id": "static_rag",
                "name": "Static Dependency + RAG",
                "type": "Multi-stage Pipeline",
                "stages": [
                    "1. AST Static Call Graph & Dependency Traversal",
                    "2. Vector Code Chunk Retrieval (Semantic Search)",
                    "3. Graph-Vector Weighted Fusion & Heuristic Scoring",
                    "4. Sub-13B LLM Risk Summarizer (DeepSeek-Coder-6.7B)",
                ],
                "strengths": "Deterministic structure guarantee, low compute overhead, fast execution",
            },
            {
                "id": "hybrid_intelligent",
                "name": "Hybrid Intelligent Impact Analysis",
                "type": "Agentic Multi-LLM Orchestration",
                "components": [
                    "1. Intent & Scope Classifier Agent (Qwen2.5-Coder-1.5B)",
                    "2. Graph-Informed Multi-Hop Retriever (Nomic-Embed-Code + Graph)",
                    "3. Specialized Reasoning Agents (Call-Chain, Dataflow, Microservice REST)",
                    "4. Consensus Aggregator & Candidate Re-Ranker (Phi-3-mini 3.8B)",
                ],
                "strengths": "Captures implicit semantic impacts, high precision re-ranking, traceable proof chains",
            },
        ],
    }


@app.get("/api/eval/benchmark")
def run_benchmark_evaluation():
    scenarios = get_benchmark_scenarios()
    benchmark_meta = get_benchmark_metadata()
    static_eval_data = []
    hybrid_eval_data = []
    static_latencies = []
    hybrid_latencies = []

    for s in scenarios:
        # Static RAG evaluation (unadjusted)
        static_res = simulator.run_static_rag(
            StaticRAGRequest(
                change_input={"target_symbol": s["target_symbol"], "file_path": s["file_path"], "diff_snippet": s["diff_snippet"]}
            ),
            enable_live_llm=False,
        )
        static_latencies.append(static_res.execution_latency_ms)
        pred_static = [p.entity_id for p in static_res.predicted_impacts]
        static_eval_data.append({"predicted": pred_static, "ground_truth": s["ground_truth_impacted_entities"]})

        # Hybrid Intelligent evaluation (unadjusted)
        hybrid_res = simulator.run_hybrid_intelligent_analysis(
            HybridAnalysisRequest(
                change_input={"target_symbol": s["target_symbol"], "file_path": s["file_path"], "diff_snippet": s["diff_snippet"]}
            ),
            enable_live_llm=False,
        )
        hybrid_latencies.append(hybrid_res.execution_latency_ms)
        pred_hybrid = [p.entity_id for p in hybrid_res.ranked_impacts]
        hybrid_eval_data.append({"predicted": pred_hybrid, "ground_truth": s["ground_truth_impacted_entities"]})

    static_metrics = evaluate_architecture_performance(static_eval_data, latencies_ms=static_latencies)
    hybrid_metrics = evaluate_architecture_performance(hybrid_eval_data, latencies_ms=hybrid_latencies)

    return {
        "benchmark_version": benchmark_meta["version"],
        "benchmark_testbed": benchmark_meta["testbed"],
        "scenarios_evaluated": len(scenarios),
        "scenarios_detail": scenarios,
        "static_dependency_rag": static_metrics,
        "hybrid_intelligent_analysis": hybrid_metrics,
    }


@app.get("/api/eval/thresholds")
def get_eval_thresholds():
    """Returns central impact score thresholds, CI/CD gate rules, and fallback budgets."""
    return get_threshold_policy_summary()


@app.get("/api/eval/threshold-calibration")
def get_threshold_calibration():
    """
    Runs ROC / Youden's J and asymmetric cost-loss optimization (C_fn = 5 * C_fp)
    to empirically justify safe and critical decision thresholds.
    """
    calibrator = DecisionThresholdCalibrator(simulator=simulator)
    return calibrator.run_calibration()


@app.get("/api/eval/git-dataset")
def get_real_git_dataset(commits_per_repo: int = 40, repos: Optional[str] = None):
    """
    Builds a reproducible train / validation / test split of real historical commits
    using GitService.get_commit_history() and get_commit_diff().
    """
    if repos:
        repo_list = [r.strip() for r in repos.split(",") if r.strip()]
        builder = GitDatasetBuilder()
        return builder.build_multi_repo_dataset(
            repo_targets=repo_list,
            commits_per_repo=commits_per_repo,
            nx_graph=getattr(simulator, "nx_graph", None),
        )

    generator = DynamicBenchmarkGenerator(
        parser_data=parser_data_cache,
        nx_graph=getattr(simulator, "nx_graph", None),
    )
    return generator.generate_split_dataset(commits_per_repo=commits_per_repo)


@app.get("/api/eval/alpha-sweep")
def get_alpha_sweep(step: float = 0.05, force_refresh: bool = False):
    """
    Runs a grid sweep over alpha in [0.0, 1.0] on the validation commit split,
    picks the data-backed default alpha, and validates dynamic vs. fixed alpha
    on the held-out test split.
    """
    global alpha_sweep_cache
    if alpha_sweep_cache is None or force_refresh:
        generator = DynamicBenchmarkGenerator(
            parser_data=parser_data_cache,
            nx_graph=getattr(simulator, "nx_graph", None),
        )
        dataset = generator.generate_split_dataset(commits_per_repo=40)
        splits = dataset.get("splits", {})
        val_scenarios = splits.get("validation") or splits.get("train") or []
        test_scenarios = splits.get("test") or val_scenarios

        result = validate_dynamic_vs_fixed_alpha(
            simulator=simulator,
            validation_scenarios=val_scenarios,
            test_scenarios=test_scenarios,
            step=step,
        )
        result["dataset_meta"] = {
            "total_commits": dataset.get("total_commits", 0),
            "split_counts": dataset.get("split_counts", {}),
            "supplemented_with_graph_hubs": dataset.get("supplemented_with_graph_hubs", False),
            "repositories": dataset.get("repositories", []),
        }
        alpha_sweep_cache = result
    return alpha_sweep_cache


@app.get("/api/eval/vector-ablation")
def get_vector_ablation(dense_backend: str = "faiss", force_refresh: bool = False):
    """
    Runs the Storage Backend Benchmark (TF-IDF vs FAISS vs ChromaDB),
    Embedding Model A/B Benchmark (TF-IDF vs Jina V2 Base Code vs MiniLM),
    and 3x2 Ablation Matrix (Chunking x Retriever).
    """
    global vector_ablation_cache
    if vector_ablation_cache is None or force_refresh:
        vector_ablation_cache = run_full_vector_ablation_suite(
            parser_data=parser_data_cache,
            dense_backend=dense_backend,
        )
    return vector_ablation_cache


@app.get("/api/eval/comprehensive")
def get_comprehensive_evaluation(force_refresh: bool = False):
    global comprehensive_eval_cache
    if comprehensive_eval_cache is None or force_refresh:
        comprehensive_eval_cache = run_comprehensive_evaluation(
            parser_data=parser_data_cache,
            graph_data=graph_json_cache,
            vector_kb=vector_kb_cache,
            simulator=simulator,
        )
    return comprehensive_eval_cache


class ModelAutoSelectRequest(BaseModel):
    profile: str = "BALANCED"  # 'BALANCED' | 'SAFETY_CRITICAL' | 'LOW_LATENCY_CICD'
    apply_winner: bool = True


@app.get("/api/eval/dynamic-benchmark")
def get_dynamic_benchmark(force_refresh: bool = False):
    """
    Returns dynamically generated evaluation scenarios tailored to the active repository.
    Extracts real historical Git commits or architectural graph hubs.
    """
    global dynamic_benchmark_cache
    if dynamic_benchmark_cache is None or force_refresh:
        generator = DynamicBenchmarkGenerator(
            parser_data=parser_data_cache,
            nx_graph=getattr(simulator, "nx_graph", None)
        )
        scenarios = generator.generate_scenarios(max_scenarios=5)
        dynamic_benchmark_cache = {
            "status": "success",
            "repository": current_target,
            "repo_name": parser_data_cache.get("repo_name", current_target),
            "benchmark_version": "v2.0-dynamic",
            "scenario_count": len(scenarios),
            "scenarios": scenarios,
        }
    return dynamic_benchmark_cache


@app.get("/api/models/profiles")
def get_model_selection_profiles():
    """
    Returns available multi-criteria model selection profiles and current primary model.
    """
    return {
        "profiles": SELECTION_PROFILES,
        "current_primary_model": CANDIDATE_MODELS_MATRIX["impact_reasoning"]["primary_model"],
    }


@app.post("/api/models/auto-select")
def auto_select_model(req: ModelAutoSelectRequest):
    """
    Evaluates candidate LLM models on the active repository's dynamic scenarios,
    computes composite utility scores across Precision, Recall, F1, MRR, NDCG@5,
    Grounding/Hallucination, and Latency, and auto-applies the winning model.
    """
    generator = DynamicBenchmarkGenerator(
        parser_data=parser_data_cache,
        nx_graph=getattr(simulator, "nx_graph", None)
    )
    scenarios = generator.generate_scenarios(max_scenarios=5)

    selector = ModelSelectionEngine(simulator=simulator, parser_data=parser_data_cache)
    result = selector.evaluate_and_rank_models(scenarios=scenarios, profile_key=req.profile)

    if req.apply_winner and result.get("recommended_model"):
        winner_id = result["recommended_model"]["model_id"]
        selector.apply_model(winner_id)
        result["auto_applied"] = True
        result["active_model"] = winner_id

    return result


class ApplyModelRequest(BaseModel):
    model_id: str


@app.post("/api/models/apply")
def manually_apply_model(req: ApplyModelRequest):
    """
    Manually activates a specific model as the primary inference engine.
    """
    selector = ModelSelectionEngine(simulator=simulator, parser_data=parser_data_cache)
    return selector.apply_model(req.model_id)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
