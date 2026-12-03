"""
Automated Real Git Ground-Truth Dataset Generator.

Uses GitService.get_commit_history() and GitService.get_commit_diff() to build
reproducible train / validation / test splits of real historical commits across
one or more repositories (e.g., pallets/flask and encode/httpx), replacing
hardcoded 4-commit toy benchmarks.
"""

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import networkx as nx

from backend.parser.git_service import GitService

logger = logging.getLogger(__name__)

CODE_EXTENSIONS = (".py", ".js", ".ts", ".tsx", ".jsx", ".php", ".java", ".rs", ".c", ".h")
DEFAULT_DATASET_REPOS = ["pallets/flask", "encode/httpx"]


def classify_commit_change_type(title: str, diff_text: str) -> str:
    """Classifies a commit diff into an actionable change category."""
    lower_title = (title or "").lower()
    if any(k in lower_title for k in ("fix", "bug", "security", "cve", "vuln", "crash")):
        return "SECURITY_BUGFIX" if "security" in lower_title or "cve" in lower_title else "BUGFIX"
    if re.search(r"^[+-]\s*(?:async\s+)?def\s+", diff_text, re.MULTILINE):
        return "API_SIGNATURE_MODIFICATION"
    if any(k in lower_title for k in ("refactor", "clean", "simplify", "typing")):
        return "INTERNAL_REFACTOR"
    return "MODIFICATION"


def extract_symbol_from_diff(diff_text: str, file_path: str) -> Optional[str]:
    """Extracts the primary modified function or class name from a unified diff."""
    hunk_match = re.search(
        r"@@[^@]*@@\s*(?:async\s+)?(?:def|class|function)\s+([a-zA-Z_][a-zA-Z0-9_]*)",
        diff_text,
    )
    if hunk_match:
        return hunk_match.group(1)

    line_match = re.search(
        r"^[+-]\s*(?:async\s+)?(?:def|class|function)\s+([a-zA-Z_][a-zA-Z0-9_]*)",
        diff_text,
        re.MULTILINE,
    )
    if line_match:
        return line_match.group(1)

    stem = Path(file_path).stem
    if stem and stem != "__init__":
        return stem
    return None


def _is_code_file(path: str) -> bool:
    return (path or "").lower().endswith(CODE_EXTENSIONS)


def _is_test_file(path: str) -> bool:
    norm = (path or "").replace("\\", "/").lower()
    base = os.path.basename(norm)
    return (
        norm.startswith("tests/")
        or norm.startswith("test/")
        or "/tests/" in f"/{norm}"
        or base.startswith("test_")
        or base.endswith("_test.py")
    )


class GitDatasetBuilder:
    """
    Builds reproducible train/validation/test ground-truth datasets from real
    historical Git commits via GitService.
    """

    def __init__(self, git_service: Optional[GitService] = None):
        self.git = git_service or GitService()

    def _resolve_repo_root(self, repo_target: str) -> Optional[str]:
        if not repo_target:
            return None
        if os.path.exists(repo_target):
            return self.git.resolve_repository(repo_target)

        url = repo_target
        if "/" in repo_target and not repo_target.startswith(("http://", "https://", "git@", "ssh://")):
            url = f"https://github.com/{repo_target}"
        try:
            return self.git.resolve_repository(url)
        except Exception as e:
            logger.warning(f"Could not resolve repository '{repo_target}': {e}")
            return None

    def extract_commits_from_repo(
        self,
        repo_target: str,
        max_commits: int = 40,
        nx_graph: Optional[nx.DiGraph] = None,
        require_multi_file: bool = False,
    ) -> Dict[str, Any]:
        """
        Extracts real historical commit scenarios from a repository using
        GitService.get_commit_history() and GitService.get_commit_diff().
        """
        repo_root = self._resolve_repo_root(repo_target)
        if not repo_root or not os.path.exists(repo_root):
            return {
                "repo_target": repo_target,
                "repo_root": None,
                "commits_found": 0,
                "scenarios": [],
                "is_shallow": True,
            }

        # Fetch deeper log window so filtering non-code/merge commits still yields max_commits
        raw_commits = self.git.get_commit_history(repo_root, max_count=max(max_commits * 3, 120))
        is_shallow = len(raw_commits) <= 1

        scenarios: List[Dict[str, Any]] = []
        for commit in raw_commits:
            if len(scenarios) >= max_commits:
                break

            changed_files = [f for f in commit.get("files_changed", []) if f]
            code_files = [f for f in changed_files if _is_code_file(f)]
            non_test_code = [f for f in code_files if not _is_test_file(f)]

            if not non_test_code:
                continue
            if require_multi_file and len(changed_files) < 2:
                continue

            root_file = non_test_code[0]
            diff_text = self.git.get_commit_diff(repo_root, commit["hash"], context_lines=2)
            if not diff_text or not diff_text.strip():
                continue

            symbol_name = extract_symbol_from_diff(diff_text, root_file)
            if not symbol_name:
                continue

            # Resolve graph node if graph is provided
            matched_node = None
            if nx_graph is not None and len(nx_graph.nodes) > 0:
                for nid in nx_graph.nodes:
                    if symbol_name.lower() in nid.lower() and (
                        root_file in nid or os.path.basename(root_file) in nid
                    ):
                        matched_node = nid
                        break
                if not matched_node:
                    for nid in nx_graph.nodes:
                        if symbol_name.lower() in nid.lower():
                            matched_node = nid
                            break

            mod_prefix = os.path.splitext(root_file)[0].replace("/", ".").replace("\\", ".")
            target_symbol = matched_node or f"{mod_prefix}.{symbol_name}"

            # Ground truth co-changes exclude trivial metadata if multi-file; always keep code/test files
            co_changes = [f for f in changed_files if _is_code_file(f) or _is_test_file(f)]
            if not co_changes:
                co_changes = changed_files

            diff_lines = [
                ln for ln in diff_text.splitlines()
                if (ln.startswith("+") or ln.startswith("-"))
                and not ln.startswith("+++")
                and not ln.startswith("---")
            ][:8]
            diff_snippet = "\n".join(diff_lines) if diff_lines else f"+ def {symbol_name}(*args, **kwargs): pass"

            change_type = classify_commit_change_type(commit.get("message", ""), diff_text)

            scenarios.append(
                {
                    "scenario_id": f"GIT_{commit.get('short_hash', commit['hash'][:7])}",
                    "repo_target": repo_target,
                    "source": "REAL_GIT_COMMIT",
                    "commit_hash": commit["hash"],
                    "short_hash": commit.get("short_hash", commit["hash"][:7]),
                    "commit_date": commit.get("date", ""),
                    "title": commit.get("message", f"Change to {symbol_name}"),
                    "change_type": change_type,
                    "root_file": root_file,
                    "file_path": root_file,
                    "root_symbol": target_symbol,
                    "target_symbol": target_symbol,
                    "diff_snippet": diff_snippet,
                    "ground_truth_co_changes": co_changes,
                    "ground_truth_impacted_entities": co_changes,
                    "ground_truth_count": len(co_changes),
                }
            )

        return {
            "repo_target": repo_target,
            "repo_root": repo_root,
            "raw_commits_inspected": len(raw_commits),
            "commits_found": len(scenarios),
            "is_shallow": is_shallow,
            "scenarios": scenarios,
        }

    def split_train_val_test(
        self,
        scenarios: List[Dict[str, Any]],
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Creates a reproducible chronological split (oldest -> train, middle -> validation,
        newest -> test) so future commits never leak into training or tuning splits.
        """
        if not scenarios:
            return {"train": [], "validation": [], "test": []}

        # git log returns newest first -> reverse to chronological (oldest -> newest)
        ordered = sorted(
            scenarios,
            key=lambda s: (s.get("commit_date", ""), s.get("commit_hash", "")),
        )
        n = len(ordered)
        if n == 1:
            return {"train": ordered, "validation": ordered, "test": ordered}
        if n == 2:
            return {"train": ordered[:1], "validation": ordered[:1], "test": ordered[1:]}

        train_end = max(1, int(round(n * train_ratio)))
        val_end = max(train_end + 1, int(round(n * (train_ratio + val_ratio))))
        if val_end >= n:
            val_end = n - 1
            if train_end >= val_end:
                train_end = max(1, val_end - 1)

        return {
            "train": ordered[:train_end],
            "validation": ordered[train_end:val_end],
            "test": ordered[val_end:],
        }

    def build_multi_repo_dataset(
        self,
        repo_targets: Optional[List[str]] = None,
        commits_per_repo: int = 40,
        nx_graph: Optional[nx.DiGraph] = None,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> Dict[str, Any]:
        """
        Builds a combined, reproducible train/validation/test ground-truth dataset
        across multiple repositories (default: pallets/flask + encode/httpx).
        """
        targets = repo_targets or list(DEFAULT_DATASET_REPOS)
        all_scenarios: List[Dict[str, Any]] = []
        repo_summaries: List[Dict[str, Any]] = []

        for target in targets:
            res = self.extract_commits_from_repo(
                repo_target=target,
                max_commits=commits_per_repo,
                nx_graph=nx_graph,
            )
            all_scenarios.extend(res["scenarios"])
            repo_summaries.append(
                {
                    "repo_target": target,
                    "repo_root": res["repo_root"],
                    "commits_extracted": res["commits_found"],
                    "is_shallow": res["is_shallow"],
                }
            )

        splits = self.split_train_val_test(
            all_scenarios,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )

        return {
            "dataset_version": "v2.1-git-splits",
            "repositories": repo_summaries,
            "total_commits": len(all_scenarios),
            "split_counts": {k: len(v) for k, v in splits.items()},
            "splits": splits,
        }

