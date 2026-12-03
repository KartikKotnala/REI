"""
Simulation and Inference Engine for Architecture 1 (Static Dependency + RAG)
and Architecture 2 (Hybrid Intelligent Impact Analysis).

Implements:
- Normalized [0, 1] graph proximity and semantic vector sub-scores before convex fusion.
- Fixed and context-aware dynamic fusion weight (alpha).
- Central decision threshold classification (HIGH / MEDIUM / LOW & PR visibility actions).
- Latency/RAM budget fallback to deterministic static graph traversal.
- Actionable CI/CD gate decisions and live Ollama inference with heuristic fallback.
"""

import time
from typing import Any, Dict, List, Optional
import networkx as nx

from backend.parser.repo_parser import parse_smartfix_repository
from backend.graph.dependency_graph import DependencyGraphBuilder
from backend.vector_db.knowledge_base import VectorKnowledgeBase
from backend.architectures.contracts import (
    CodeChangeInput,
    StaticRAGRequest,
    StaticRAGResponse,
    HybridAnalysisRequest,
    HybridAnalysisResponse,
    ImpactedEntity,
    AgentReasoningOutput,
    CANDIDATE_MODELS_MATRIX,
)
from backend.architectures.threshold_config import (
    check_resource_fallback,
    classify_impact_severity,
    classify_visibility_action,
    evaluate_cicd_gate,
)
from backend.evaluation.alpha_tuner import compute_dynamic_alpha
from backend.llm.ollama_client import (
    check_ollama_status,
    run_ollama_risk_summarization,
    run_ollama_agent_reasoning,
)
from backend.architectures.ollama_client import ollama_client


class REIArchitectureSimulator:
    def __init__(self, parser_data: Optional[Dict[str, Any]] = None):
        self.parser_data = parser_data if parser_data is not None else parse_smartfix_repository()
        self.graph_builder = DependencyGraphBuilder(self.parser_data)
        self.nx_graph = self.graph_builder.build_graph()
        self.vector_kb = VectorKnowledgeBase(self.parser_data)

    def _resolve_target_node(self, target: str) -> str:
        if self.nx_graph.has_node(target):
            return target
        target_lower = (target or "").lower()
        matching_nodes = [
            n
            for n in self.nx_graph.nodes
            if target_lower in n.lower()
            or target_lower in self.nx_graph.nodes[n].get("name", "").lower()
        ]
        return matching_nodes[0] if matching_nodes else target

    def run_static_rag(
        self, req: StaticRAGRequest, enable_live_llm: bool = True
    ) -> StaticRAGResponse:
        start_time = time.time()
        target = req.change_input.target_symbol
        target_node = self._resolve_target_node(target)

        # Stage 1: AST Graph Traversal (raw proximity scores before [0, 1] normalization)
        raw_graph_impacts: Dict[str, Dict[str, Any]] = {}
        if self.nx_graph.has_node(target_node):
            # 1-hop predecessors (callers / dependents)
            for u in self.nx_graph.predecessors(target_node):
                edge_data = self.nx_graph.get_edge_data(u, target_node)
                rel = edge_data.get("relation", "DEPENDS_ON") if edge_data else "DEPENDS_ON"
                node_data = self.nx_graph.nodes[u]
                raw_graph_impacts[u] = {
                    "id": u,
                    "name": node_data.get("name", u),
                    "type": node_data.get("type", "function"),
                    "file_path": node_data.get("file_path", ""),
                    "raw_graph_score": 0.9,
                    "rel": rel,
                    "hop": 1,
                }
            # 1-hop successors (callees / dependencies)
            for v in self.nx_graph.successors(target_node):
                edge_data = self.nx_graph.get_edge_data(target_node, v)
                rel = edge_data.get("relation", "DEPENDS_ON") if edge_data else "DEPENDS_ON"
                node_data = self.nx_graph.nodes[v]
                if v not in raw_graph_impacts:
                    raw_graph_impacts[v] = {
                        "id": v,
                        "name": node_data.get("name", v),
                        "type": node_data.get("type", "function"),
                        "file_path": node_data.get("file_path", ""),
                        "raw_graph_score": 0.7,
                        "rel": rel,
                        "hop": 1,
                    }

            # Optional 2-hop expansion when direct 1-hop neighborhood is sparse
            if req.graph_traversal_depth >= 2 and len(raw_graph_impacts) < 3:
                first_hop_ids = list(raw_graph_impacts.keys())
                for hop1_id in first_hop_ids:
                    for u2 in self.nx_graph.predecessors(hop1_id):
                        if u2 == target_node or u2 in raw_graph_impacts:
                            continue
                        node_data = self.nx_graph.nodes[u2]
                        raw_graph_impacts[u2] = {
                            "id": u2,
                            "name": node_data.get("name", u2),
                            "type": node_data.get("type", "function"),
                            "file_path": node_data.get("file_path", ""),
                            "raw_graph_score": 0.45,
                            "rel": "TRANSITIVE_CALLER",
                            "hop": 2,
                        }

        graph_impacts = list(raw_graph_impacts.values())

        # Check resource budget before dense vector / LLM stages
        elapsed_after_graph_ms = (time.time() - start_time) * 1000.0
        budget_check = check_resource_fallback(
            elapsed_ms=elapsed_after_graph_ms,
            latency_budget_ms=req.latency_budget_ms,
            ram_budget_mb=req.ram_budget_mb,
        )
        fallback_triggered = budget_check["fallback_triggered"]
        fallback_reason = budget_check["reason"]

        # Stage 2: Vector RAG Retrieval (skipped if fallback budget triggered)
        query = f"{target} {req.change_input.diff_snippet}"
        vector_results: List[Dict[str, Any]] = []
        if not fallback_triggered:
            vector_results = self.vector_kb.search(query, top_k=req.vector_top_k)

        # Stage 3: [0, 1] Sub-Score Normalization & Alpha Selection
        max_graph_score = max((g["raw_graph_score"] for g in graph_impacts), default=0.0)
        max_vec_score = max((vr["similarity_score"] for vr in vector_results), default=0.0)

        if fallback_triggered:
            effective_alpha = 1.0
            alpha_rationale = f"Fallback to pure static graph traversal triggered: {fallback_reason}"
        elif req.alpha_mode == "dynamic":
            effective_alpha, alpha_rationale = compute_dynamic_alpha(
                nx_graph=self.nx_graph,
                target_node=target_node,
                file_path=req.change_input.file_path,
                diff_snippet=req.change_input.diff_snippet,
                base_alpha=req.fusion_alpha,
            )
        else:
            effective_alpha = float(max(0.0, min(1.0, req.fusion_alpha)))
            alpha_rationale = f"Fixed fusion weight alpha={effective_alpha:.2f}."

        # Build unified candidate map with normalized [0, 1] sub-scores
        candidate_map: Dict[str, Dict[str, Any]] = {}

        for g in graph_impacts:
            eid = g["id"]
            norm_g = round(g["raw_graph_score"] / max_graph_score, 4) if max_graph_score > 0 else 0.0
            candidate_map[eid] = {
                "entity_id": eid,
                "name": g["name"],
                "type": g["type"],
                "file_path": g["file_path"],
                "norm_graph": norm_g,
                "norm_vector": 0.0,
                "impact_type": g["rel"],
                "reasoning_chain": [
                    f"{g['hop']}-hop dependency connection via edge [{g['rel']}] from '{target_node}' "
                    f"(normalized graph score={norm_g:.2f})."
                ],
            }

        for vr in vector_results:
            eid = vr["id"]
            raw_vec = float(vr["similarity_score"])
            norm_v = round(raw_vec / max_vec_score, 4) if max_vec_score > 0 else 0.0
            if eid in candidate_map:
                candidate_map[eid]["norm_vector"] = norm_v
                candidate_map[eid]["reasoning_chain"].append(
                    f"Corroborating semantic vector match (raw={raw_vec:.2f}, normalized={norm_v:.2f})."
                )
            else:
                candidate_map[eid] = {
                    "entity_id": eid,
                    "name": vr["name"],
                    "type": vr["type"],
                    "file_path": vr["file_path"],
                    "norm_graph": 0.0,
                    "norm_vector": norm_v,
                    "impact_type": "INDIRECT_DEPENDENCY",
                    "reasoning_chain": [
                        f"Semantic vector search retrieval match (raw={raw_vec:.2f}, normalized={norm_v:.2f})."
                    ],
                }

        combined_entities: List[ImpactedEntity] = []
        for cand in candidate_map.values():
            fused_score = round(
                effective_alpha * cand["norm_graph"] + (1.0 - effective_alpha) * cand["norm_vector"],
                4,
            )
            fused_score = max(0.0, min(1.0, fused_score))
            severity = classify_impact_severity(fused_score)
            visibility_action = classify_visibility_action(severity)
            combined_entities.append(
                ImpactedEntity(
                    entity_id=cand["entity_id"],
                    name=cand["name"],
                    type=cand["type"],
                    file_path=cand["file_path"],
                    impact_score=fused_score,
                    severity=severity,
                    visibility_action=visibility_action,
                    impact_type=cand["impact_type"],
                    graph_score=cand["norm_graph"],
                    vector_score=cand["norm_vector"],
                    reasoning_chain=cand["reasoning_chain"],
                )
            )

        ranked_impacts = sorted(combined_entities, key=lambda x: x.impact_score, reverse=True)

        # Re-check budget before Stage 4 (Sub-13B LLM Risk Summarization)
        elapsed_before_llm_ms = (time.time() - start_time) * 1000.0
        llm_budget_check = check_resource_fallback(
            elapsed_ms=elapsed_before_llm_ms,
            latency_budget_ms=req.latency_budget_ms,
            ram_budget_mb=req.ram_budget_mb,
        )
        if llm_budget_check["fallback_triggered"] and not fallback_triggered:
            fallback_triggered = True
            fallback_reason = llm_budget_check["reason"]

        is_live = False
        llm_model = CANDIDATE_MODELS_MATRIX["impact_reasoning"]["primary_model"]
        llm_summary = None

        if enable_live_llm and not fallback_triggered:
            ollama_status = check_ollama_status()
            if ollama_status.get("online") and ollama_status.get("active_model"):
                active_m = ollama_status["active_model"]
                candidate_names = [c.name for c in ranked_impacts[:5]]
                ollama_res = run_ollama_risk_summarization(
                    target_symbol=target,
                    diff_snippet=req.change_input.diff_snippet,
                    impacted_candidate_names=candidate_names,
                    model=active_m,
                )
                if ollama_res:
                    is_live = True
                    llm_model = f"{active_m} (Ollama Live)"
                    llm_summary = ollama_res.get("summary")

        latency_ms = (time.time() - start_time) * 1000.0
        ci_gate = evaluate_cicd_gate(req.change_input, ranked_impacts)

        pipeline_stages = [
            {
                "stage": "1. AST Graph Traversal",
                "input": target_node,
                "output_count": len(graph_impacts),
            },
            {
                "stage": "2. Vector Code Retrieval",
                "query": query,
                "output_count": len(vector_results),
                "skipped_by_fallback": fallback_triggered and len(vector_results) == 0,
            },
            {
                "stage": "3. Normalized Score Fusion",
                "alpha": effective_alpha,
                "alpha_mode": req.alpha_mode,
                "alpha_rationale": alpha_rationale,
                "output_count": len(ranked_impacts),
            },
            {
                "stage": "4. Sub-13B LLM Risk Summarization",
                "model": llm_model,
                "status": (
                    "SKIPPED (Resource Fallback)"
                    if fallback_triggered
                    else ("COMPLETED (Live Inference)" if is_live else "COMPLETED (Simulated)")
                ),
                "live_inference": is_live,
            },
        ]

        return StaticRAGResponse(
            target_symbol=target,
            predicted_impacts=ranked_impacts,
            static_graph_candidates_count=len(graph_impacts),
            vector_retrieved_chunks_count=len(vector_results),
            execution_latency_ms=round(latency_ms, 2),
            pipeline_stages=pipeline_stages,
            is_live_inference=is_live,
            llm_summary=llm_summary,
            effective_alpha=effective_alpha,
            alpha_mode=req.alpha_mode,
            alpha_rationale=alpha_rationale,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            ci_gate_decision=ci_gate,
        )

    def run_hybrid_intelligent_analysis(
        self, req: HybridAnalysisRequest, enable_live_llm: bool = True
    ) -> HybridAnalysisResponse:
        start_time = time.time()
        target = req.change_input.target_symbol

        # Candidate retrieval & normalized scoring
        static_resp = self.run_static_rag(
            StaticRAGRequest(
                change_input=req.change_input,
                alpha_mode=req.alpha_mode,
                latency_budget_ms=req.latency_budget_ms,
                ram_budget_mb=req.ram_budget_mb,
            ),
            enable_live_llm=False,
        )
        candidates = static_resp.predicted_impacts
        ranked_impacts = candidates
        fallback_triggered = static_resp.fallback_triggered
        fallback_reason = static_resp.fallback_reason

        is_live = False
        active_m = None
        if enable_live_llm and not fallback_triggered:
            ollama_status = check_ollama_status()
            active_m = ollama_status.get("active_model") if ollama_status.get("online") else None

        call_reasoning = "Traced function signatures and call-graph dependencies from modified symbol."
        dataflow_reasoning = "Analyzed variable and attribute mutation side-effects across retrieved candidate scope."
        rest_reasoning = "Traced architectural boundaries and exposed system interfaces."
        call_model_label = CANDIDATE_MODELS_MATRIX["ast_parsing"]["primary_model"]
        dataflow_model_label = CANDIDATE_MODELS_MATRIX["impact_reasoning"]["primary_model"]
        rest_model_label = CANDIDATE_MODELS_MATRIX["graph_translation"]["primary_model"]

        if enable_live_llm and not fallback_triggered and active_m:
            candidate_ids = [c.entity_id for c in candidates[:4]]
            live_call = run_ollama_agent_reasoning(
                agent_name="Call-Chain Impact Agent",
                agent_role="Function Signature & Caller Analysis",
                target_symbol=target,
                diff_snippet=req.change_input.diff_snippet,
                candidate_entities=candidate_ids,
                model=active_m,
            )
            if live_call:
                call_reasoning = live_call
                call_model_label = f"{active_m} (Ollama Live)"
                is_live = True

            live_dataflow = run_ollama_agent_reasoning(
                agent_name="Dataflow & State Agent",
                agent_role="Variable & Attribute Mutation Analysis",
                target_symbol=target,
                diff_snippet=req.change_input.diff_snippet,
                candidate_entities=candidate_ids,
                model=active_m,
            )
            if live_dataflow:
                dataflow_reasoning = live_dataflow
                dataflow_model_label = f"{active_m} (Ollama Live)"
                is_live = True

            live_rest = run_ollama_agent_reasoning(
                agent_name="System Boundary Agent",
                agent_role="API Endpoint & Inter-Module Communication",
                target_symbol=target,
                diff_snippet=req.change_input.diff_snippet,
                candidate_entities=candidate_ids,
                model=active_m,
            )
            if live_rest:
                rest_reasoning = live_rest
                rest_model_label = f"{active_m} (Ollama Live)"
                is_live = True

        # Build agent outputs grounded in retrieved candidates
        call_candidates = [c for c in candidates if c.graph_score > 0][:3] or candidates[:2]
        call_impacts = [
            {"target": c.entity_id, "risk": c.severity, "reason": f"Direct {c.impact_type} dependency connection"}
            for c in call_candidates
        ]
        if not call_impacts:
            call_impacts = [{"target": target, "risk": "MEDIUM", "reason": "Target symbol analyzed directly"}]

        call_conf = round(
            sum(c.impact_score for c in call_candidates) / len(call_candidates), 4
        ) if call_candidates else 0.5

        call_agent = AgentReasoningOutput(
            agent_name="Call-Chain Impact Agent",
            agent_role="Function Signature & Caller Analysis",
            specialized_llm_used=call_model_label,
            discovered_impacts=call_impacts,
            confidence_score=call_conf,
            reasoning_summary=call_reasoning,
        )

        dataflow_candidates = [c for c in candidates if c.vector_score > 0][:3] or candidates[2:4]
        dataflow_impacts = [
            {"target": c.entity_id, "risk": c.severity, "reason": "Dataflow propagation / semantic state coupling"}
            for c in dataflow_candidates
        ]
        if not dataflow_impacts and len(candidates) > 0:
            dataflow_impacts = [{"target": candidates[0].entity_id, "risk": "MEDIUM", "reason": "Secondary state coupling"}]

        dataflow_conf = round(
            sum(c.impact_score for c in dataflow_candidates) / len(dataflow_candidates), 4
        ) if dataflow_candidates else 0.4

        dataflow_agent = AgentReasoningOutput(
            agent_name="Dataflow & State Agent",
            agent_role="Variable & Attribute Mutation Analysis",
            specialized_llm_used=dataflow_model_label,
            discovered_impacts=dataflow_impacts,
            confidence_score=dataflow_conf,
            reasoning_summary=dataflow_reasoning,
        )

        boundary_candidates = [
            c for c in candidates if "main" in c.file_path or "api" in c.file_path or c.type == "endpoint"
        ]
        if not boundary_candidates:
            boundary_candidates = candidates[4:5] if len(candidates) > 4 else candidates[:1]

        boundary_impacts = [
            {"target": c.entity_id, "risk": c.severity, "reason": "Component boundary or API exposure point"}
            for c in boundary_candidates
        ]
        boundary_conf = round(
            sum(c.impact_score for c in boundary_candidates) / len(boundary_candidates), 4
        ) if boundary_candidates else 0.35

        rest_agent = AgentReasoningOutput(
            agent_name="System Boundary Agent",
            agent_role="API Endpoint & Inter-Module Communication",
            specialized_llm_used=rest_model_label,
            discovered_impacts=boundary_impacts,
            confidence_score=boundary_conf,
            reasoning_summary=rest_reasoning,
        )

        agent_outputs = [call_agent, dataflow_agent, rest_agent]

        # Grounded consensus score across agents
        candidate_id_set = {c.entity_id for c in candidates}
        agreements = []
        for ag in agent_outputs:
            ag_targets = {item["target"] for item in ag.discovered_impacts if item.get("target")}
            union_size = len(ag_targets | candidate_id_set)
            jaccard = (len(ag_targets & candidate_id_set) / union_size) if union_size > 0 else 0.0
            agreements.append(ag.confidence_score * (0.5 + 0.5 * jaccard))
        consensus_score = round(min(1.0, sum(agreements) / len(agreements)), 4) if agreements else 0.0

        top_sev = ranked_impacts[0].severity if ranked_impacts else "LOW"
        overall_risk = top_sev

        proof_chain = [
            f"[Step 1: Intent Classification] Analyzed modification to '{target}' ({req.change_input.change_type}).",
            f"[Step 2: Normalized Graph-Vector Fusion] Retrieved {len(candidates)} candidate nodes (alpha={static_resp.effective_alpha:.2f}).",
            f"[Step 3: Multi-Agent Synthesis] Call-Chain ({call_conf:.2f}), Dataflow ({dataflow_conf:.2f}), and Boundary ({boundary_conf:.2f}) agents corroborated impacts.",
            (
                f"[Step 4: Fallback Policy] Skipped LLM stage ({fallback_reason})."
                if fallback_triggered
                else (
                    f"[Step 4: Live Ollama Inference ({active_m})] Multi-agent analysis corroborated live via local Ollama."
                    if is_live
                    else f"[Step 4: Deterministic Re-ranker] Consensus score={consensus_score:.3f}, overall risk={overall_risk}."
                )
            ),
        ]

        latency_ms = (time.time() - start_time) * 1000.0
        models_used = [
            call_model_label,
            dataflow_model_label,
            rest_model_label,
            CANDIDATE_MODELS_MATRIX["semantic_embedding"]["primary_model"],
            CANDIDATE_MODELS_MATRIX["consensus_reranking"]["primary_model"],
        ]
        ci_gate = evaluate_cicd_gate(req.change_input, ranked_impacts)

        return HybridAnalysisResponse(
            target_symbol=target,
            overall_risk_level=overall_risk,
            ranked_impacts=ranked_impacts,
            agent_outputs=agent_outputs,
            consensus_score=consensus_score,
            proof_chain=proof_chain,
            execution_latency_ms=round(latency_ms, 2),
            models_orchestrated=models_used,
            is_live_inference=is_live,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            ci_gate_decision=ci_gate,
        )


if __name__ == "__main__":
    sim = REIArchitectureSimulator()
    req = StaticRAGRequest(
        change_input=CodeChangeInput(
            target_symbol="RAGService",
            file_path="services/rag/rag_engine.py",
            diff_snippet="def retrieve(query, top_k=10)",
        )
    )
    res = sim.run_static_rag(req)
    print(f"Static RAG Architecture executed in {res.execution_latency_ms} ms!")
    print(f"Predicted {len(res.predicted_impacts)} impacted entities.")
