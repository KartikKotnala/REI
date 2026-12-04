"""
Headless Git Diff Analyzer & CI/CD Impact Report Generator.

Inspects git diffs between base and head refs, maps changed hunks to parsed
AST/Tree-sitter symbols, executes incremental graph-vector impact analysis,
selects prioritized test subsets, and formats Markdown PR summaries & JSON gates.
"""

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import networkx as nx

from backend.architectures.contracts import CodeChangeInput, StaticRAGRequest
from backend.architectures.simulator import REIArchitectureSimulator
from backend.architectures.threshold_config import (
    classify_impact_severity,
    classify_visibility_action,
    evaluate_cicd_gate,
)
from backend.graph.dependency_graph import DependencyGraphBuilder
from backend.parser.git_service import GitService
from backend.parser.incremental_indexer import IncrementalIndexManager


def is_test_file_path(file_path: str) -> bool:
    norm = (file_path or "").replace("\\", "/").lower()
    base = os.path.basename(norm)
    return (
        norm.startswith("tests/")
        or norm.startswith("test/")
        or "/tests/" in f"/{norm}"
        or base.startswith("test_")
        or base.endswith("_test.py")
        or ".test." in base
        or ".spec." in base
    )


def parse_unified_diff_hunks(diff_text: str) -> List[Dict[str, Any]]:
    """
    Parses a unified git diff into per-hunk dictionaries containing
    file_path, start_line, end_line, header, and diff_snippet.
    """
    hunks: List[Dict[str, Any]] = []
    current_file: Optional[str] = None
    current_hunk: Optional[Dict[str, Any]] = None

    for line in (diff_text or "").splitlines():
        if line.startswith("diff --git "):
            if current_hunk is not None:
                hunks.append(current_hunk)
                current_hunk = None
            m = re.match(r"diff --git a/(.+?) b/(.+)", line)
            current_file = m.group(2).strip() if m else None
            continue

        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            continue
        if line.startswith("+++ /dev/null"):
            current_file = None
            continue

        if line.startswith("@@") and current_file:
            if current_hunk is not None:
                hunks.append(current_hunk)
            m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@(.*)", line)
            start_line = int(m.group(1)) if m else 1
            line_count = int(m.group(2)) if (m and m.group(2) is not None) else 1
            end_line = max(start_line, start_line + max(0, line_count - 1))
            header_ctx = m.group(3).strip() if m else ""
            current_hunk = {
                "file_path": current_file,
                "start_line": start_line,
                "end_line": end_line,
                "header": header_ctx,
                "lines": [line],
            }
            continue

        if current_hunk is not None and (
            line.startswith("+") or line.startswith("-") or line.startswith(" ")
        ):
            if len(current_hunk["lines"]) < 25:
                current_hunk["lines"].append(line)

    if current_hunk is not None:
        hunks.append(current_hunk)

    for h in hunks:
        h["diff_snippet"] = "\n".join(h.pop("lines", []))
    return hunks


def map_hunks_to_symbols(
    hunks: List[Dict[str, Any]],
    entities: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Maps each diff hunk (file_path, start_line..end_line) to the innermost
    overlapping AST/Tree-sitter symbol, falling back to module/file symbol.
    """
    type_priority = {
        "endpoint": 0,
        "function": 1,
        "method": 1,
        "class": 2,
        "variable": 3,
        "attribute": 3,
        "module": 4,
    }
    by_file: Dict[str, List[Dict[str, Any]]] = {}
    for ent in entities:
        fp = ent.get("file_path", "")
        if fp:
            by_file.setdefault(fp, []).append(ent)

    mapped_changes: List[Dict[str, Any]] = []
    seen_targets = set()

    for h in hunks:
        fp = h["file_path"]
        s_line = h["start_line"]
        e_line = h["end_line"]
        file_ents = by_file.get(fp, [])

        overlapping: List[Tuple[int, int, Dict[str, Any]]] = []
        for ent in file_ents:
            es = int(ent.get("start_line") or 0)
            ee = int(ent.get("end_line") or 0)
            if es and ee and not (ee < s_line or es > e_line):
                span = max(1, ee - es)
                prio = type_priority.get(ent.get("type", "function"), 5)
                overlapping.append((prio, span, ent))

        if overlapping:
            overlapping.sort(key=lambda item: (item[0], item[1]))
            chosen = overlapping[0][2]
        else:
            # Try header context symbol name match
            header = h.get("header", "")
            chosen = None
            for ent in file_ents:
                if ent.get("name") and ent["name"] in header:
                    chosen = ent
                    break
            if chosen is None and file_ents:
                chosen = sorted(
                    file_ents,
                    key=lambda e: type_priority.get(e.get("type", "module"), 5),
                )[0]

        if chosen is not None:
            target_symbol = chosen["id"]
            symbol_name = chosen.get("name", target_symbol)
            symbol_type = chosen.get("type", "function")
        else:
            stem = os.path.splitext(fp)[0].replace("/", ".").replace("\\", ".")
            target_symbol = stem
            symbol_name = os.path.basename(fp)
            symbol_type = "module"

        diff_snip = h.get("diff_snippet", "")
        if re.search(r"^-\s*(?:async\s+)?def\s+", diff_snip, re.MULTILINE):
            change_type = (
                "SIGNATURE_CHANGE"
                if re.search(r"^\+\s*(?:async\s+)?def\s+", diff_snip, re.MULTILINE)
                else "DELETION"
            )
        else:
            change_type = "MODIFICATION"

        dedupe_key = (target_symbol, fp)
        if dedupe_key in seen_targets:
            continue
        seen_targets.add(dedupe_key)

        mapped_changes.append(
            {
                "target_symbol": target_symbol,
                "symbol_name": symbol_name,
                "symbol_type": symbol_type,
                "file_path": fp,
                "start_line": s_line,
                "end_line": e_line,
                "change_type": change_type,
                "diff_snippet": diff_snip,
            }
        )

    return mapped_changes


def select_recommended_tests(
    ranked_impacts: List[Dict[str, Any]],
    changed_files: List[str],
    all_tracked_files: List[str],
    nx_graph: Optional[nx.DiGraph],
    max_tests: int = 10,
) -> List[Dict[str, Any]]:
    """
    Produces a prioritized list of impacted test files (tests/test_*.py, etc.)
    from ranked impact candidates, graph callers/importers, and module naming.
    """
    candidates: Dict[str, Dict[str, Any]] = {}
    all_test_files = [f for f in all_tracked_files if is_test_file_path(f)]

    def _add(tf: str, score: float, reason: str) -> None:
        if not tf or not is_test_file_path(tf):
            return
        if tf not in candidates or score > candidates[tf]["priority_score"]:
            candidates[tf] = {
                "test_file": tf,
                "priority_score": round(float(score), 4),
                "reason": reason,
            }

    # 1. Direct test files among ranked impacts
    for imp in ranked_impacts:
        fp = imp.get("file_path", "")
        if is_test_file_path(fp):
            _add(
                fp,
                float(imp.get("impact_score", 0.5)) + 0.25,
                f"Direct impact match ({imp.get('why_impacted', 'impact candidate')})",
            )

    # 2. Test files connected in the dependency graph to impacted entities
    impacted_ids = {imp.get("entity_id", "") for imp in ranked_impacts if imp.get("entity_id")}
    impacted_files = {imp.get("file_path", "") for imp in ranked_impacts if imp.get("file_path")} | set(changed_files)
    if nx_graph is not None:
        for node_id, ndata in nx_graph.nodes(data=True):
            nfile = ndata.get("file_path", "")
            if not is_test_file_path(nfile):
                continue
            for succ in nx_graph.successors(node_id):
                sfile = nx_graph.nodes[succ].get("file_path", "")
                if succ in impacted_ids or sfile in impacted_files:
                    _add(
                        nfile,
                        0.72,
                        f"Graph edge from test '{ndata.get('name', node_id)}' to impacted '{succ}'",
                    )

    # 3. Naming convention matches (e.g. app.py -> test_app.py)
    for fp in impacted_files:
        if is_test_file_path(fp):
            continue
        stem = Path(fp).stem
        if not stem or stem == "__init__":
            continue
        for tf in all_test_files:
            tbase = Path(tf).stem
            if stem in tbase:
                _add(tf, 0.55, f"Module naming match for '{fp}'")

    ordered = sorted(candidates.values(), key=lambda x: x["priority_score"], reverse=True)
    return ordered[:max_tests]


def evaluate_exit_code(
    fail_on: str,
    gate_decision: Dict[str, Any],
    impacted_files: List[Dict[str, Any]],
    confidence_threshold: float = 0.70,
) -> int:
    """Determines CI exit code (0 = pass, 1 = policy failure)."""
    mode = (fail_on or "none").strip().lower()
    if mode == "none":
        return 0
    gate_status = gate_decision.get("status", "PASS")
    if mode == "api-break":
        return 1 if gate_status == "FAIL_REQUIRE_REVIEW" else 0
    if mode == "warn":
        return 1 if gate_status in ("WARN", "FAIL_REQUIRE_REVIEW") else 0
    if mode == "high":
        has_high = any(item.get("severity") == "HIGH" for item in impacted_files)
        return 1 if (has_high or gate_status == "FAIL_REQUIRE_REVIEW") else 0
    if mode == "confidence":
        exceeds = any(float(item.get("impact_score", 0.0)) >= confidence_threshold for item in impacted_files)
        return 1 if exceeds else 0
    return 0


def format_markdown_report(analysis: Dict[str, Any]) -> str:
    """Formats a developer-friendly Markdown PR impact summary."""
    gate = analysis.get("gate_decision", {})
    gate_status = gate.get("status", "PASS")
    idx_stats = analysis.get("incremental_index_stats", {})
    impacts = analysis.get("impacted_files", [])
    rec_tests = analysis.get("recommended_tests", [])
    changed_syms = analysis.get("changed_symbols", [])

    lines: List[str] = [
        "## REI Change-Impact Analysis Report",
        "",
        f"- **Refs**: `{analysis.get('base_ref', '')}` → `{analysis.get('head_ref', '')}`",
        f"- **CI/CD Gate**: `{gate_status}` | **Blast Radius Index (BRI)**: `{gate.get('blast_radius_index', 0.0)}/100`",
        f"- **Index Mode**: `{idx_stats.get('mode', 'FULL_INDEX')}` "
        f"(re-indexed `{idx_stats.get('files_reindexed', 0)}` file(s) in `{idx_stats.get('reindex_time_ms', 0)} ms`)",
        f"- **Changed Symbols Mapped**: `{len(changed_syms)}` | **Analysis Latency**: `{analysis.get('execution_time_ms', 0)} ms`",
        "",
    ]

    reasons = gate.get("reasons", [])
    if gate_status in ("WARN", "FAIL_REQUIRE_REVIEW") and reasons:
        lines.append(f"> **Gate Notice ({gate_status})**: {' '.join(reasons)}")
        lines.append("")

    if impacts:
        lines.extend(
            [
                "### Impacted Components",
                "",
                "| File | Top Symbol | Risk | Score | Why Impacted | Action |",
                "|---|---|---|---:|---|---|",
            ]
        )
        for item in impacts[:15]:
            lines.append(
                f"| `{item['file_path']}` | `{item['symbol_name']}` | **{item['severity']}** | "
                f"{item['impact_score']:.3f} | {item['why_impacted']} | `{item['visibility_action']}` |"
            )
        lines.append("")
    else:
        lines.append("_No downstream impacted components exceeded retrieval thresholds._\n")

    if rec_tests:
        lines.append("### Recommended Tests to Run First")
        lines.append("")
        test_paths = [t["test_file"] for t in rec_tests]
        lines.append("```bash")
        lines.append(f"pytest {' '.join(test_paths)}")
        lines.append("```")
        lines.append("")
        for t in rec_tests:
            lines.append(f"- `{t['test_file']}` (score `{t['priority_score']:.2f}`): {t['reason']}")
        lines.append("")

    return "\n".join(lines)


def generate_sarif_report(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generates an OASIS SARIF 2.1.0 report from analyze_git_diff() output
    for native GitHub Code Scanning / Security tab integration.
    """
    impacts = analysis.get("impacted_files", [])
    results: List[Dict[str, Any]] = []

    for imp in impacts:
        sev = str(imp.get("severity", "LOW")).upper()
        level = "error" if sev == "HIGH" else "warning" if sev == "MEDIUM" else "note"
        rule_id = f"REI-{imp.get('impact_type', 'IMPACT')}"
        results.append({
            "ruleId": rule_id,
            "level": level,
            "message": {
                "text": (
                    f"Impacted symbol '{imp.get('symbol_name') or imp.get('entity_id')}' "
                    f"(score={float(imp.get('impact_score', 0.0)):.3f}, severity={sev}): "
                    f"{imp.get('why_impacted', 'Detected dependency impact')}"
                )
            },
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {
                            "uri": (imp.get("file_path") or "unknown.py").replace("\\", "/")
                        }
                    }
                }
            ],
        })

    return {
        "$schema": "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Repository Evolution Intelligence (REI)",
                        "version": "1.0.0",
                        "rules": [
                            {"id": "REI-CALLS", "shortDescription": {"text": "Direct Call-Graph Impact"}},
                            {"id": "REI-INDIRECT_DEPENDENCY", "shortDescription": {"text": "Semantic Vector Similarity Impact"}},
                        ],
                    }
                },
                "results": results,
            }
        ],
    }


def analyze_git_diff(
    repo_root: Optional[str] = None,
    base_ref: str = "origin/main",
    head_ref: str = "HEAD",
    diff_text_override: Optional[str] = None,
    cache_dir: str = ".rei_cache",
    backend: str = "faiss",
    embedder: str = "tfidf",
    chunk_strategy: str = "structure_aware",
    alpha_mode: str = "dynamic",
    fail_on: str = "none",
    confidence_threshold: float = 0.70,
    live_llm: bool = False,
) -> Dict[str, Any]:
    """
    Runs headless diff-to-AST mapping, incremental indexing, impact simulation,
    CI/CD gate evaluation, and prioritized test selection.
    """
    t0 = time.time()
    git = GitService()
    resolved_root = git.resolve_repository(repo_root)

    # 1. Obtain diff between base_ref and head_ref
    if diff_text_override is not None:
        diff_text = diff_text_override
        changed_files = sorted(
            {
                h["file_path"]
                for h in parse_unified_diff_hunks(diff_text)
                if h.get("file_path")
            }
        )
    else:
        diff_text = ""
        changed_files = []
        # Try base..head, falling back to HEAD~1..HEAD if base ref is absent
        candidate_ranges = [f"{base_ref}..{head_ref}", f"{base_ref}...{head_ref}", f"{head_ref}~1..{head_ref}"]
        for rng in candidate_ranges:
            try:
                res = subprocess.run(
                    ["git", "-C", resolved_root, "diff", "--unified=3", "--no-color", rng],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True,
                )
                diff_text = res.stdout
                names_res = subprocess.run(
                    ["git", "-C", resolved_root, "diff", "--name-only", rng],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True,
                )
                changed_files = [ln.strip() for ln in names_res.stdout.splitlines() if ln.strip()]
                break
            except Exception:
                continue

        if not diff_text and not changed_files:
            # Final fallback: inspect head_ref single commit via GitService
            try:
                head_sha = git._run_git(["git", "-C", resolved_root, "rev-parse", head_ref])
                diff_text = git.get_commit_diff(resolved_root, head_sha, context_lines=3)
                changed_files = sorted(
                    {h["file_path"] for h in parse_unified_diff_hunks(diff_text) if h.get("file_path")}
                )
            except Exception:
                pass

    # 2. Incremental AST + Vector Indexing
    indexer = IncrementalIndexManager(cache_dir=cache_dir, git_service=git)
    parser_data, vector_kb, idx_stats = indexer.build_or_update(
        repo_root=resolved_root,
        head_ref=head_ref,
        backend=backend,
        embedder=embedder,
        chunk_strategy=chunk_strategy,
    )

    # 3. Map diff hunks to AST/Tree-sitter symbols
    hunks = parse_unified_diff_hunks(diff_text)
    changed_symbols = map_hunks_to_symbols(hunks, parser_data.get("entities", []))

    # 4. Initialize simulator reusing cached parser_data & incremental vector_kb
    sim = REIArchitectureSimulator.__new__(REIArchitectureSimulator)
    sim.parser_data = parser_data
    sim.graph_builder = DependencyGraphBuilder(parser_data)
    sim.nx_graph = sim.graph_builder.build_graph()
    sim.vector_kb = vector_kb

    # 5. Run impact analysis across each mapped changed symbol
    aggregated_by_file: Dict[str, Dict[str, Any]] = {}
    all_raw_impacts: List[Any] = []
    change_inputs: List[CodeChangeInput] = []

    for ch in changed_symbols:
        ci = CodeChangeInput(
            target_symbol=ch["target_symbol"],
            file_path=ch["file_path"],
            diff_snippet=ch["diff_snippet"],
            change_type=ch["change_type"],
        )
        change_inputs.append(ci)
        res = sim.run_static_rag(
            StaticRAGRequest(change_input=ci, alpha_mode=alpha_mode),
            enable_live_llm=live_llm,
        )
        for imp in res.predicted_impacts:
            all_raw_impacts.append(imp)
            fp = imp.file_path or imp.entity_id
            if imp.graph_score > 0 and imp.vector_score > 0:
                why = f"call/dependency edge [{imp.impact_type}] + semantic similarity ({imp.vector_score:.2f})"
            elif imp.graph_score > 0:
                why = f"call/dependency edge [{imp.impact_type}] (graph={imp.graph_score:.2f})"
            else:
                why = f"semantic similarity (vector={imp.vector_score:.2f})"

            existing = aggregated_by_file.get(fp)
            if existing is None or imp.impact_score > existing["impact_score"]:
                aggregated_by_file[fp] = {
                    "file_path": fp,
                    "entity_id": imp.entity_id,
                    "symbol_name": imp.name,
                    "impact_score": imp.impact_score,
                    "severity": imp.severity,
                    "visibility_action": imp.visibility_action,
                    "graph_score": imp.graph_score,
                    "vector_score": imp.vector_score,
                    "impact_type": imp.impact_type,
                    "why_impacted": why,
                }

    impacted_files = sorted(
        aggregated_by_file.values(), key=lambda x: x["impact_score"], reverse=True
    )

    # 6. Evaluate CI/CD Gate across all changed files & predicted impacts
    primary_change = (
        change_inputs[0]
        if change_inputs
        else CodeChangeInput(
            target_symbol=changed_files[0] if changed_files else "HEAD",
            file_path=changed_files[0] if changed_files else "",
            diff_snippet=diff_text[:500],
        )
    )
    # Escalate primary change_type if any mapped symbol is SIGNATURE_CHANGE / DELETION
    if any(c.change_type in ("SIGNATURE_CHANGE", "DELETION") for c in change_inputs):
        sig_change = next(c for c in change_inputs if c.change_type in ("SIGNATURE_CHANGE", "DELETION"))
        primary_change = sig_change

    gate_decision = evaluate_cicd_gate(
        change_input=primary_change,
        predicted_impacts=all_raw_impacts,
        co_changed_files=changed_files,
        total_repo_nodes=len(sim.nx_graph.nodes) if sim.nx_graph else 100,
    )

    # 7. Prioritized Test Selection
    recommended_tests = select_recommended_tests(
        ranked_impacts=impacted_files,
        changed_files=changed_files,
        all_tracked_files=parser_data.get("files", []),
        nx_graph=sim.nx_graph,
    )

    exit_code = evaluate_exit_code(
        fail_on=fail_on,
        gate_decision=gate_decision,
        impacted_files=impacted_files,
        confidence_threshold=confidence_threshold,
    )

    total_ms = round((time.time() - t0) * 1000.0, 2)
    return {
        "repository": parser_data.get("repo_name", os.path.basename(resolved_root)),
        "repo_root": resolved_root,
        "base_ref": base_ref,
        "head_ref": head_ref,
        "changed_files": changed_files,
        "changed_symbols": changed_symbols,
        "impacted_files": impacted_files,
        "recommended_tests": recommended_tests,
        "recommended_test_files": [t["test_file"] for t in recommended_tests],
        "gate_decision": gate_decision,
        "incremental_index_stats": idx_stats,
        "execution_time_ms": total_ms,
        "exit_code": exit_code,
    }

