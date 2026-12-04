"""
Central Decision Thresholds, CI/CD Gate Policies, and Resource Fallback Configuration.

Documents benchmark-quantile justifications for every cutoff so that impact severity,
PR comment visibility, CI/CD gate enforcement, and latency/RAM fallback behavior
are transparent, auditable, and configurable from one place.
"""

from dataclasses import dataclass, asdict
import os
import sys
from typing import Any, Dict, List, Optional

try:
    import resource
except ImportError:
    resource = None


# Default fusion weight (alpha): updated empirically via alpha_tuner sweep
DEFAULT_FUSION_ALPHA: float = 0.60


@dataclass(frozen=True)
class ImpactScoreThresholds:
    """
    Normalized [0, 1] fused impact score cutoffs derived from benchmark quantiles.

    Quantile rationale (over normalized convex fusion scores S_fusion in [0, 1]):
    - high_cutoff (0.65, ~p75 upper quartile): Reached when a candidate has both strong
      static dependency proximity (e.g., direct caller at 1.0 * alpha) and corroborating
      semantic similarity, or top-ranked direct caller at alpha >= 0.65. Surfaces in PR comments.
    - medium_cutoff (0.35, ~p40 lower-middle quantile): Reached by direct callees or strong
      semantic vector matches without direct AST edges. Included in collapsible PR summaries.
    - Scores < 0.35 (< p40): Low-confidence background matches logged only to hidden audit
      logs to prevent developer alert fatigue.
    """

    high_cutoff: float = 0.65
    medium_cutoff: float = 0.35
    low_cutoff: float = 0.0
    quantile_rationale: Dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.quantile_rationale is None:
            object.__setattr__(
                self,
                "quantile_rationale",
                {
                    "HIGH (>= 0.65)": "Upper quartile (~p75) of normalized fusion scores; surfaces directly in PR comments.",
                    "MEDIUM (0.35 - 0.65)": "Middle band (p40-p75); included in PR summary advisories.",
                    "LOW (< 0.35)": "Lower band (< p40); recorded in hidden audit logs to avoid alert fatigue.",
                },
            )


@dataclass(frozen=True)
class CICDGateConfig:
    """
    Policy thresholds governing automated CI/CD PR checks and pre-commit hooks.

    - public_api_break_confidence_threshold (0.70): Requires mandatory reviewer sign-off
      (FAIL_REQUIRE_REVIEW) when a public API signature change or deletion produces
      downstream impacts at >= 0.70 confidence.
    - warn_on_untested_high_risk (True): Emits a CI WARN when HIGH-risk impacts are
      detected without any co-changed test files in the commit/PR diff.
    """

    public_api_break_confidence_threshold: float = 0.70
    warn_on_untested_high_risk: bool = True
    require_review_on_public_api_break: bool = True


@dataclass(frozen=True)
class FallbackBudgetConfig:
    """
    Runtime resource budgets triggering deterministic static-graph-only fallback.

    - max_latency_budget_ms (500.0 ms): Keeps pre-commit and synchronous PR checks sub-second.
    - max_ram_budget_mb (1024.0 MB): Guards CI runners against embedding/LLM memory spikes.
    """

    max_latency_budget_ms: float = 500.0
    max_ram_budget_mb: float = 1024.0


IMPACT_THRESHOLDS = ImpactScoreThresholds()
CICD_GATE_CONFIG = CICDGateConfig()
FALLBACK_BUDGET_CONFIG = FallbackBudgetConfig()


def get_current_process_ram_mb() -> float:
    """Returns current process peak/working-set RSS memory in megabytes (OS-aware)."""
    if resource is not None:
        try:
            usage = resource.getrusage(resource.RUSAGE_SELF)
            # macOS reports ru_maxrss in bytes; Linux reports in kilobytes
            if sys.platform == "darwin":
                return round(usage.ru_maxrss / (1024.0 * 1024.0), 2)
            return round(usage.ru_maxrss / 1024.0, 2)
        except Exception:
            pass

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    return 0.0


def classify_impact_severity(
    score: float,
    thresholds: ImpactScoreThresholds = IMPACT_THRESHOLDS,
) -> str:
    """Maps a normalized [0, 1] impact score to HIGH / MEDIUM / LOW severity."""
    if score >= thresholds.high_cutoff:
        return "HIGH"
    if score >= thresholds.medium_cutoff:
        return "MEDIUM"
    return "LOW"


def classify_visibility_action(severity: str) -> str:
    """Maps impact severity to developer-facing notification visibility."""
    if severity == "HIGH":
        return "PR_COMMENT"
    if severity == "MEDIUM":
        return "PR_SUMMARY"
    return "HIDDEN_LOG"


def check_resource_fallback(
    elapsed_ms: float,
    current_ram_mb: Optional[float] = None,
    latency_budget_ms: Optional[float] = None,
    ram_budget_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Determines whether dense vector or LLM stages must be skipped in favor of
    deterministic static graph traversal due to latency or RAM budget overrun.
    """
    lat_budget = (
        latency_budget_ms
        if latency_budget_ms is not None
        else FALLBACK_BUDGET_CONFIG.max_latency_budget_ms
    )
    ram_budget = (
        ram_budget_mb
        if ram_budget_mb is not None
        else FALLBACK_BUDGET_CONFIG.max_ram_budget_mb
    )
    ram_mb = current_ram_mb if current_ram_mb is not None else get_current_process_ram_mb()

    reasons: List[str] = []
    if lat_budget > 0 and elapsed_ms > lat_budget:
        reasons.append(f"elapsed_ms ({elapsed_ms:.1f}ms) exceeded latency budget ({lat_budget:.1f}ms)")
    if ram_budget > 0 and ram_mb > ram_budget:
        reasons.append(f"process_ram_mb ({ram_mb:.1f}MB) exceeded RAM budget ({ram_budget:.1f}MB)")

    return {
        "fallback_triggered": len(reasons) > 0,
        "reason": "; ".join(reasons) if reasons else None,
        "elapsed_ms": round(elapsed_ms, 2),
        "ram_mb": round(ram_mb, 2),
        "latency_budget_ms": lat_budget,
        "ram_budget_mb": ram_budget,
    }


def _is_test_file(file_path: str) -> bool:
    norm = (file_path or "").replace("\\", "/").lower()
    base = os.path.basename(norm)
    return (
        "/tests/" in f"/{norm}"
        or norm.startswith("tests/")
        or norm.startswith("test/")
        or base.startswith("test_")
        or base.endswith("_test.py")
        or ".test." in base
        or ".spec." in base
    )


def _is_public_symbol(symbol_name: str) -> bool:
    leaf = (symbol_name or "").split(".")[-1]
    return bool(leaf) and not leaf.startswith("_")


def calculate_blast_radius_index(
    predicted_impacts: List[Any],
    total_repo_nodes: int = 100,
) -> Dict[str, Any]:
    """
    Computes Blast Radius Index (BRI in [0, 100]) quantifying systemic ripple spread
    across direct callers, transitive dependencies, and exposed endpoints.
    """
    if not predicted_impacts:
        return {
            "blast_radius_index": 0.0,
            "direct_count": 0,
            "transitive_count": 0,
            "affected_endpoints": [],
        }

    total_nodes = max(1, total_repo_nodes)
    direct_count = 0
    transitive_count = 0
    affected_endpoints: List[str] = []

    for imp in predicted_impacts:
        if isinstance(imp, dict):
            eid = imp.get("entity_id", "")
            etype = str(imp.get("type", "")).lower()
            itype = str(imp.get("impact_type", "")).upper()
            g_score = float(imp.get("graph_score", 0.0))
        else:
            eid = getattr(imp, "entity_id", "")
            etype = str(getattr(imp, "type", "")).lower()
            itype = str(getattr(imp, "impact_type", "")).upper()
            g_score = float(getattr(imp, "graph_score", 0.0))

        if g_score > 0 or any(k in itype for k in ("CALLS", "DEFINES", "DIRECT", "IMPORTS")):
            direct_count += 1
        else:
            transitive_count += 1

        if etype in ("endpoint", "route", "http_calls") or "route" in eid.lower():
            affected_endpoints.append(eid)

    direct_ratio = min(1.0, direct_count / max(1.0, total_nodes * 0.10))
    trans_ratio = min(1.0, transitive_count / max(1.0, total_nodes * 0.25))
    api_ratio = min(1.0, len(affected_endpoints) / 3.0)

    bri = 100.0 * (0.45 * direct_ratio + 0.35 * trans_ratio + 0.20 * api_ratio)
    return {
        "blast_radius_index": round(min(100.0, max(0.0, bri)), 1),
        "direct_count": direct_count,
        "transitive_count": transitive_count,
        "affected_endpoints": affected_endpoints,
    }


def evaluate_cicd_gate(
    change_input: Any,
    predicted_impacts: List[Any],
    co_changed_files: Optional[List[str]] = None,
    gate_config: CICDGateConfig = CICD_GATE_CONFIG,
    total_repo_nodes: int = 100,
) -> Dict[str, Any]:
    """
    Evaluates actionable CI/CD gate status (PASS / WARN / FAIL_REQUIRE_REVIEW)
    from predicted impacts, change metadata, and co-changed test files.
    """
    if isinstance(change_input, dict):
        target_symbol = change_input.get("target_symbol", "")
        change_type = change_input.get("change_type", "MODIFICATION")
        diff_snippet = change_input.get("diff_snippet", "")
        source_file = change_input.get("file_path", "")
    else:
        target_symbol = getattr(change_input, "target_symbol", "")
        change_type = getattr(change_input, "change_type", "MODIFICATION")
        diff_snippet = getattr(change_input, "diff_snippet", "")
        source_file = getattr(change_input, "file_path", "")

    changed_files = list(co_changed_files or [])
    if source_file and source_file not in changed_files:
        changed_files.append(source_file)

    has_cochanged_tests = any(_is_test_file(f) for f in changed_files)

    high_risk_impacts: List[Dict[str, Any]] = []
    public_api_breaks: List[Dict[str, Any]] = []

    is_signature_or_deletion = change_type in {
        "SIGNATURE_CHANGE",
        "API_SIGNATURE_MODIFICATION",
        "DELETION",
    } or ("def " in diff_snippet and "-" in diff_snippet and "+" in diff_snippet)

    for imp in predicted_impacts:
        if isinstance(imp, dict):
            eid = imp.get("entity_id", "")
            name = imp.get("name", eid)
            fpath = imp.get("file_path", "")
            score = float(imp.get("impact_score", 0.0))
            sev = imp.get("severity", classify_impact_severity(score))
        else:
            eid = getattr(imp, "entity_id", "")
            name = getattr(imp, "name", eid)
            fpath = getattr(imp, "file_path", "")
            score = float(getattr(imp, "impact_score", 0.0))
            sev = getattr(imp, "severity", classify_impact_severity(score))

        if sev == "HIGH":
            high_risk_impacts.append({"entity_id": eid, "file_path": fpath, "score": score})

        if (
            is_signature_or_deletion
            and _is_public_symbol(target_symbol)
            and _is_public_symbol(name)
            and score >= gate_config.public_api_break_confidence_threshold
        ):
            public_api_breaks.append({"entity_id": eid, "file_path": fpath, "score": score})

    reasons: List[str] = []
    status = "PASS"

    if (
        gate_config.require_review_on_public_api_break
        and len(public_api_breaks) > 0
    ):
        status = "FAIL_REQUIRE_REVIEW"
        reasons.append(
            f"Public API signature change on '{target_symbol}' impacts {len(public_api_breaks)} public symbol(s) "
            f"above confidence threshold ({gate_config.public_api_break_confidence_threshold:.2f})."
        )

    if (
        gate_config.warn_on_untested_high_risk
        and len(high_risk_impacts) > 0
        and not has_cochanged_tests
    ):
        if status == "PASS":
            status = "WARN"
        reasons.append(
            f"{len(high_risk_impacts)} HIGH-risk downstream/test impact(s) detected with no co-changed test files."
        )

    if not reasons:
        reasons.append("No blocking public API breaks or untested HIGH-risk impacts detected.")

    bri_metrics = calculate_blast_radius_index(predicted_impacts, total_repo_nodes=total_repo_nodes)

    return {
        "status": status,
        "reasons": reasons,
        "has_cochanged_tests": has_cochanged_tests,
        "high_risk_count": len(high_risk_impacts),
        "public_api_break_count": len(public_api_breaks),
        "blast_radius_index": bri_metrics["blast_radius_index"],
        "direct_dependencies_count": bri_metrics["direct_count"],
        "transitive_dependencies_count": bri_metrics["transitive_count"],
        "affected_endpoints": bri_metrics["affected_endpoints"],
        "high_risk_impacts": high_risk_impacts[:5],
        "public_api_breaks": public_api_breaks[:5],
        "thresholds": {
            "public_api_break_confidence_threshold": gate_config.public_api_break_confidence_threshold,
            "high_impact_cutoff": IMPACT_THRESHOLDS.high_cutoff,
            "medium_impact_cutoff": IMPACT_THRESHOLDS.medium_cutoff,
        },
    }


def calibrate_thresholds_from_scores(scores: List[float]) -> Dict[str, Any]:
    """
    Computes empirical quantiles (p40, p50, p75, p90) from observed normalized
    impact scores to justify or recalibrate LOW/MEDIUM/HIGH decision cutoffs.
    """
    clean = sorted(float(s) for s in scores if s is not None)
    if not clean:
        return {
            "sample_size": 0,
            "quantiles": {},
            "recommended_medium_cutoff": IMPACT_THRESHOLDS.medium_cutoff,
            "recommended_high_cutoff": IMPACT_THRESHOLDS.high_cutoff,
        }

    def pct(p: float) -> float:
        idx = (len(clean) - 1) * p
        lo = int(idx)
        hi = min(lo + 1, len(clean) - 1)
        frac = idx - lo
        return round(clean[lo] * (1.0 - frac) + clean[hi] * frac, 4)

    p40 = pct(0.40)
    p50 = pct(0.50)
    p75 = pct(0.75)
    p90 = pct(0.90)

    return {
        "sample_size": len(clean),
        "quantiles": {"p40": p40, "p50": p50, "p75": p75, "p90": p90},
        "recommended_medium_cutoff": p40,
        "recommended_high_cutoff": max(p75, p40 + 0.05) if p75 > 0 else IMPACT_THRESHOLDS.high_cutoff,
    }


def get_threshold_policy_summary() -> Dict[str, Any]:
    """Returns serializable documentation of all central threshold policies."""
    return {
        "default_fusion_alpha": DEFAULT_FUSION_ALPHA,
        "impact_score_thresholds": asdict(IMPACT_THRESHOLDS),
        "visibility_mapping": {
            "HIGH": "PR_COMMENT (surfaced inline on pull request)",
            "MEDIUM": "PR_SUMMARY (included in collapsible PR impact summary)",
            "LOW": "HIDDEN_LOG (recorded only in internal audit log to avoid alert fatigue)",
        },
        "cicd_gate_policy": asdict(CICD_GATE_CONFIG),
        "fallback_budget_policy": asdict(FALLBACK_BUDGET_CONFIG),
    }

