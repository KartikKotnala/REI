"""
Headless CLI Entrypoint for Repository Evolution Intelligence (REI).

Usage:
    python -m backend.cli analyze --base origin/main --head HEAD
    python -m backend.cli analyze --base HEAD~1 --head HEAD --format json --fail-on high
    python -m backend.cli analyze --base origin/main --head HEAD --tests-only
"""

import argparse
import json
import sys
from typing import List, Optional

from backend.evaluation.diff_analyzer import (
    analyze_git_diff,
    format_markdown_report,
    generate_sarif_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.cli",
        description="REI Headless Change-Impact Analyzer & CI/CD Gate",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser(
        "analyze",
        help="Inspect git diff, map hunks to AST symbols, and run impact analysis.",
    )
    analyze.add_argument("--repo", default=None, help="Path to local Git repository (default: active repo).")
    analyze.add_argument("--base", default="origin/main", help="Base git ref (default: origin/main).")
    analyze.add_argument("--head", default="HEAD", help="Head git ref (default: HEAD).")
    analyze.add_argument("--diff-file", default=None, help="Optional unified diff file instead of git diff.")
    analyze.add_argument("--cache-dir", default=".rei_cache", help="Incremental index cache directory.")
    analyze.add_argument(
        "--index-backend",
        default="faiss",
        choices=["tfidf", "faiss", "chromadb"],
        help="Vector store backend (default: faiss).",
    )
    analyze.add_argument(
        "--embedder",
        default="tfidf",
        choices=["tfidf", "jina_v2_base_code", "minilm", "ollama"],
        help="Embedding provider (default: tfidf for fast deterministic CI).",
    )
    analyze.add_argument(
        "--chunk-strategy",
        default="structure_aware",
        choices=["structure_aware", "overlapping_window", "semantic"],
        help="Code chunking strategy (default: structure_aware).",
    )
    analyze.add_argument(
        "--alpha-mode",
        default="dynamic",
        choices=["dynamic", "fixed"],
        help="Graph-vector fusion mode (default: dynamic).",
    )
    analyze.add_argument(
        "--format",
        default="markdown",
        choices=["markdown", "json", "tests", "sarif"],
        help="Primary stdout format (default: markdown).",
    )
    analyze.add_argument("--markdown-out", default=None, help="Optional file path to write Markdown report.")
    analyze.add_argument("--json-out", default=None, help="Optional file path to write JSON report.")
    analyze.add_argument("--sarif-out", default=None, help="Optional file path to write SARIF 2.1.0 report.")
    analyze.add_argument(
        "--tests-only",
        action="store_true",
        help="Print prioritized impacted test files only (space-separated) for pytest.",
    )
    analyze.add_argument(
        "--fail-on",
        default="none",
        choices=["none", "warn", "high", "api-break", "confidence"],
        help="CI exit-code failure policy (default: none).",
    )
    analyze.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.70,
        help="Confidence threshold used when --fail-on confidence is active (default: 0.70).",
    )
    analyze.add_argument(
        "--live-llm",
        action="store_true",
        help="Enable optional local Ollama summarization (disabled by default for deterministic CPU CI).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command != "analyze":
        parser.print_help()
        return 2

    diff_override = None
    if args.diff_file:
        with open(args.diff_file, "r", encoding="utf-8") as f:
            diff_override = f.read()

    analysis = analyze_git_diff(
        repo_root=args.repo,
        base_ref=args.base,
        head_ref=args.head,
        diff_text_override=diff_override,
        cache_dir=args.cache_dir,
        backend=args.index_backend,
        embedder=args.embedder,
        chunk_strategy=args.chunk_strategy,
        alpha_mode=args.alpha_mode,
        fail_on=args.fail_on,
        confidence_threshold=args.confidence_threshold,
        live_llm=args.live_llm,
    )

    markdown_text = format_markdown_report(analysis)

    if args.markdown_out:
        with open(args.markdown_out, "w", encoding="utf-8") as f:
            f.write(markdown_text)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(analysis, f, indent=2)

    sarif_report = None
    if args.sarif_out or args.format == "sarif":
        sarif_report = generate_sarif_report(analysis)
    if args.sarif_out and sarif_report is not None:
        with open(args.sarif_out, "w", encoding="utf-8") as f:
            json.dump(sarif_report, f, indent=2)

    if args.tests_only or args.format == "tests":
        print(" ".join(analysis.get("recommended_test_files", [])))
    elif args.format == "json":
        print(json.dumps(analysis, indent=2))
    elif args.format == "sarif":
        print(json.dumps(sarif_report, indent=2))
    else:
        print(markdown_text)

    return int(analysis.get("exit_code", 0))


if __name__ == "__main__":
    sys.exit(main())

