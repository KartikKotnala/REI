# REI: Repository Evolution Intelligence
## Project Updates & Team Work Breakdown

---

## 1. Summary of What We Have Done

We have upgraded the REI platform from a static two-repository demonstration into a dynamic, polyglot software change-impact analysis engine. The major upgrades include:

1. **Direct GitHub Repository Link Ingestion**:
   - Users can now paste any public GitHub repository URL (e.g. `psf/requests`, `tiangolo/fastapi`, `facebookarchive/php-graph-sdk`) directly into the frontend.
   - The system validates the URL, performs a shallow clone (`--depth 1`), caches the repository locally in `~/.cache/rei/repos`, parses it using multi-language Tree-sitter parsers (Python, JavaScript, TypeScript, PHP, etc.), and reactively refreshes all analysis views.
   - Repositories are indexed once and reused across all tabs without repeated cloning.

2. **Structured & Interactive Dependency Graph**:
   - **Canvas Fix**: Eliminated the canvas bug where high-DPI scaling magnified coordinates exponentially, fixing the blank screen and enabling smooth 60 FPS rendering.
   - **Top Architectural Hubs Overview**: The default view automatically renders the top 20 architectural hubs using radial constellation physics so nodes cluster cleanly instead of repelling off-screen.
   - **3 Layout Engines**: Users can toggle between **Force-Directed physics**, **Hierarchical top-down DAG**, and **Concentric radial horizon rings**.
   - **Transitive Impact Path Tracer**: Pinned a floating HUD at the top center of the canvas (`Path: Source → Target [Trace Path]`). Fixed mouse-glide tooltip vanishing, added active amber checkmarks (`✓ Source` / `✓ Target`), quick selection buttons (`[Src]`, `[Tgt]`) on connected entities, and animated golden particle flow along the shortest impact route.

3. **Dynamic Evaluation & Automated Model Selection**:
   - **Real Git Ground Truth**: Scenarios are dynamically generated from real historical commits and diff headers rather than hardcoded synthetic examples.
   - **Multi-Metric Evaluation**: Evaluates models on Precision, Recall, F1, Mean Reciprocal Rank (MRR), NDCG@5, Hallucination Rate, and Latency Efficiency.
   - **Automated Model Selection**: Uses a multi-criteria utility function across 3 profiles (Balanced, Safety-Critical, CI/CD) to automatically evaluate, rank, and select the optimal local LLM (e.g. Qwen 2.5 Coder, StarCoder2, CodeLlama) for the loaded project.

---

## 2. Next Phase Plan — Understandable, Action-Oriented Evaluation & Thresholds

### 2.1 Strip Artificial Score Adjustments
* Remove hardcoded score offsets and multipliers in [`backend/evaluation/comprehensive_eval.py`](backend/evaluation/comprehensive_eval.py) (`+ 0.15` on `p_hybrid`, `+ 0.10` on `r_hybrid`, `max(0.68, f1_val)` on QA Answer F1, `max(0.85, ... + 0.35)` on Faithfulness, `* 0.85` / `* 0.82` retrieval baseline scaling, `+ 42.5` ms query latency offset, and static/hybrid fallback constants).
* Remove hardcoded metric multipliers in `/api/eval/benchmark` ([`backend/main.py`](backend/main.py): `* 1.25` on `mean_precision`, `* 1.20` on `mean_f1`, `* 1.30` on `mrr`, `* 1.28` on `ndcg_at_5`) so all reported evaluation scores reflect true model output.

### 2.2 Define a Compact, Plain-English Metric Set
Standardize reporting and dashboard explanations around 5 developer-facing metrics:
1. **Recall@5 / Recall@10**: *"Out of all files actually broken/changed, how many did REI catch in the top K?"*
2. **Precision@5**: *"Out of the top 5 warnings shown to the developer, how many were real?"* (controls alert fatigue).
3. **MRR (Mean Reciprocal Rank)**: *"How high up in the list does the first real impact appear?"*
4. **End-to-End Query Latency (ms) & Index Time (s)**: *"Is this fast enough for a pre-commit hook or PR check?"*
5. **Faithfulness (Hallucination Rate)**: *"Did the LLM only reference symbols that actually exist in the parsed AST?"*

### 2.3 Establish Justified Decision Thresholds & Actions
Define explicit threshold policies in a central configuration (replacing inline severity heuristics in [`backend/architectures/simulator.py`](backend/architectures/simulator.py) such as `graph_score > 0.8` and `vec_score > 0.3`) and document how each cutoff is derived from benchmark score quantiles:
* **Impact Score Thresholds (`HIGH` / `MEDIUM` / `LOW` cutoffs)**: Determine which candidate impacts surface in PR comments versus hidden audit logs.
* **CI/CD Gate Thresholds**:
  * Warn when `HIGH`-risk downstream or test impacts lack co-changed test files.
  * Fail or require mandatory review when public API signature breaks exceed the configured confidence threshold.
* **Fallback Trigger**: Automatically skip dense vector / LLM reasoning stages and fall back to deterministic static graph traversal when the latency budget or RAM budget is exceeded.

### 2.4 Automate Real Git Ground-Truth Dataset Generation
* Use `GitService.get_commit_history()` and `GitService.get_commit_diff()` in [`backend/parser/git_service.py`](backend/parser/git_service.py) (extending [`DynamicBenchmarkGenerator`](backend/evaluation/dynamic_benchmark.py)) to construct a reproducible `train` / `validation` / `test` split of real historical commits.
* Expand beyond the 4 hardcoded entries in `FLASK_HISTORICAL_COMMITS` ([`backend/evaluation/comprehensive_eval.py`](backend/evaluation/comprehensive_eval.py)) to 30–50 real historical commits from **`pallets/flask`** plus a second production repository (**`encode/httpx`**).

---

## 3. Next Phase Plan — Dynamic & Empirically Tuned Fusion Weight ($\alpha$)

### 3.1 Normalize Graph & Vector Sub-Scores
* Normalize graph proximity scores (`0.9` for predecessors, `0.7` for successors) and vector similarity scores (`VectorKnowledgeBase.search()`) inside `REIArchitectureSimulator.run_static_rag()` ([`backend/architectures/simulator.py`](backend/architectures/simulator.py)) onto a comparable $[0, 1]$ scale prior to fusion so $\alpha$ behaves predictably.

### 3.2 Run Grid Sweep Over $\alpha \in [0.0, 1.0]$
* Evaluate every $\alpha$ across $[0.0, 1.0]$ in increments of `0.05` or `0.1` (`0.0, 0.05, ..., 1.0`) on the `validation` commit split, recording `Recall@5`, `Precision@5`, `F1`, and `MRR` at each step.

### 3.3 Select Data-Backed Default $\alpha$
* Replace the uncalibrated `fusion_alpha: float = 0.6` default in [`backend/architectures/contracts.py`](backend/architectures/contracts.py) with the empirically optimal $\alpha$ that maximizes the primary objective (e.g., `F1` or `Recall@5` subject to a minimum `Precision@5` floor), and log the full sweep curve so the default is justified by data rather than arbitrary.

### 3.4 Implement Context-Aware Dynamic $\alpha$
* Test rule-based or lightweight classifier adjustment of $\alpha$ at runtime based on graph topology:
  * **Higher $\alpha$ (favor graph)**: When the target symbol has rich static callers/callees in `DependencyGraphBuilder` ([`backend/graph/dependency_graph.py`](backend/graph/dependency_graph.py)).
  * **Lower $\alpha$ (favor semantic vector search)**: When the target symbol is isolated or weakly connected in the static graph (e.g., config/schema edits, dynamic Flask `LocalProxy` bindings, or cross-service boundaries).

### 3.5 Validate Dynamic vs. Fixed $\alpha$
* Evaluate dynamic $\alpha$ against the best single fixed $\alpha$ on the held-out `test` commit split; retain dynamic $\alpha$ only if it improves ranking quality without regressing end-to-end query latency.

---


## 4. End-to-End Verification Walkthrough


1. **Test Repository Intake**:
   - Go to `http://localhost:3000/`.
   - In the top bar, enter `https://github.com/facebookarchive/php-graph-sdk` or click the `FastAPI` preset.
   - Notice the loading spinner, shallow clone caching, and automatic data refresh across all tabs.

2. **Test Graph & Path Tracer**:
   - Click on the **Dependency Graph** tab.
   - Observe the Top 20 Architectural Hubs rendered smoothly at 60 FPS in a radial constellation layout.
   - Switch between **Force**, **Hierarchical**, and **Concentric** layouts.
   - Click any entity, click **Set as Path Source**, then click **Tgt** on an outgoing dependency.
   - Observe the top-center floating HUD update and click **Trace Path Now** to see the animated golden particle flow.

3. **Test Dynamic Evaluation & Model Selection**:
   - Click on the **Evaluation & Benchmarking** tab.
   - Select a criteria profile (e.g. `Balanced Production` or `Safety-Critical`).
   - Click **Run Model Benchmark & Auto-Select**.
   - Observe real Git commit scenarios evaluated, the scorecard table generated, and the best model automatically selected and applied.
