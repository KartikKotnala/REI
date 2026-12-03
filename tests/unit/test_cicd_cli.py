import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout

from backend.cli import main as cli_main
from backend.evaluation.diff_analyzer import (
    analyze_git_diff,
    format_markdown_report,
    map_hunks_to_symbols,
    parse_unified_diff_hunks,
)
from backend.parser.incremental_indexer import IncrementalIndexManager


def _git(cwd: str, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _create_sample_git_repo(root: str) -> None:
    _git(root, "init")
    _git(root, "config", "user.email", "ci@example.com")
    _git(root, "config", "user.name", "CI Bot")

    os.makedirs(os.path.join(root, "src"), exist_ok=True)
    os.makedirs(os.path.join(root, "tests"), exist_ok=True)

    with open(os.path.join(root, "src", "service.py"), "w", encoding="utf-8") as f:
        f.write(
            "def process_payment(amount: float) -> bool:\n"
            "    return amount > 0\n"
        )
    with open(os.path.join(root, "src", "caller.py"), "w", encoding="utf-8") as f:
        f.write(
            "from src.service import process_payment\n\n"
            "def checkout_cart(total: float) -> bool:\n"
            "    return process_payment(total)\n"
        )
    with open(os.path.join(root, "src", "unrelated.py"), "w", encoding="utf-8") as f:
        f.write(
            "def format_banner(title: str) -> str:\n"
            "    return title.upper()\n"
        )
    with open(os.path.join(root, "tests", "test_service.py"), "w", encoding="utf-8") as f:
        f.write(
            "from src.service import process_payment\n\n"
            "def test_process_payment():\n"
            "    assert process_payment(10.0)\n"
        )

    _git(root, "add", ".")
    _git(root, "commit", "-m", "Initial service implementation")


class TestDiffParsingAndMapping(unittest.TestCase):
    def test_parse_hunks_and_map_to_ast_symbols(self):
        diff = (
            "diff --git a/src/service.py b/src/service.py\n"
            "--- a/src/service.py\n"
            "+++ b/src/service.py\n"
            "@@ -1,2 +1,2 @@\n"
            "-def process_payment(amount: float) -> bool:\n"
            "+def process_payment(amount: float, currency: str) -> bool:\n"
            "     return amount > 0\n"
        )
        hunks = parse_unified_diff_hunks(diff)
        self.assertEqual(len(hunks), 1)
        self.assertEqual(hunks[0]["file_path"], "src/service.py")
        self.assertEqual(hunks[0]["start_line"], 1)

        entities = [
            {
                "id": "src.service",
                "name": "src/service.py",
                "type": "module",
                "file_path": "src/service.py",
                "start_line": 1,
                "end_line": 5,
            },
            {
                "id": "src.service.process_payment",
                "name": "process_payment",
                "type": "function",
                "file_path": "src/service.py",
                "start_line": 1,
                "end_line": 2,
            },
        ]
        mapped = map_hunks_to_symbols(hunks, entities)
        self.assertEqual(len(mapped), 1)
        self.assertEqual(mapped[0]["target_symbol"], "src.service.process_payment")
        self.assertEqual(mapped[0]["change_type"], "SIGNATURE_CHANGE")


class TestIncrementalIndexAndCLI(unittest.TestCase):
    def test_incremental_reindexing_and_cli_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = os.path.join(tmp, "repo")
            cache_dir = os.path.join(tmp, "rei_cache")
            os.makedirs(repo_dir, exist_ok=True)
            _create_sample_git_repo(repo_dir)

            # 1. Full index build
            indexer = IncrementalIndexManager(cache_dir=cache_dir)
            _, _, stats1 = indexer.build_or_update(
                repo_root=repo_dir, head_ref="HEAD", backend="faiss", embedder="tfidf"
            )
            self.assertEqual(stats1["mode"], "FULL_INDEX")
            self.assertEqual(stats1["files_reindexed"], 4)

            # 2. Cache hit when commit unchanged
            _, _, stats2 = indexer.build_or_update(
                repo_root=repo_dir, head_ref="HEAD", backend="faiss", embedder="tfidf"
            )
            self.assertEqual(stats2["mode"], "CACHE_HIT")
            self.assertEqual(stats2["files_reindexed"], 0)

            # 3. Modify only src/service.py in a new commit
            with open(os.path.join(repo_dir, "src", "service.py"), "w", encoding="utf-8") as f:
                f.write(
                    "def process_payment(amount: float, currency: str) -> bool:\n"
                    "    return amount > 0 and bool(currency)\n"
                )
            _git(repo_dir, "add", "src/service.py")
            _git(repo_dir, "commit", "-m", "Require currency parameter on process_payment")

            # 4. Run headless analysis via CLI (should incrementally reindex 1 file)
            md_out = os.path.join(tmp, "report.md")
            json_out = os.path.join(tmp, "report.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                exit_code = cli_main(
                    [
                        "analyze",
                        "--repo",
                        repo_dir,
                        "--base",
                        "HEAD~1",
                        "--head",
                        "HEAD",
                        "--cache-dir",
                        cache_dir,
                        "--index-backend",
                        "faiss",
                        "--format",
                        "json",
                        "--markdown-out",
                        md_out,
                        "--json-out",
                        json_out,
                        "--fail-on",
                        "api-break",
                    ]
                )

            # Public API signature change on process_payment should trigger FAIL_REQUIRE_REVIEW (exit 1)
            self.assertEqual(exit_code, 1)
            report = json.loads(buf.getvalue())
            self.assertEqual(report["incremental_index_stats"]["mode"], "INCREMENTAL_UPDATE")
            self.assertEqual(report["incremental_index_stats"]["files_reindexed"], 1)
            self.assertEqual(report["gate_decision"]["status"], "FAIL_REQUIRE_REVIEW")

            # Verify impacted caller and prioritized test selection
            impacted_paths = [item["file_path"] for item in report["impacted_files"]]
            self.assertIn("src/caller.py", impacted_paths)
            self.assertIn("tests/test_service.py", report["recommended_test_files"])

            # Verify Markdown report contents
            with open(md_out, "r", encoding="utf-8") as f:
                md_content = f.read()
            self.assertIn("REI Change-Impact Analysis Report", md_content)
            self.assertIn("src/caller.py", md_content)
            self.assertIn("pytest tests/test_service.py", md_content)

            # Verify --tests-only mode + --fail-on none returns exit code 0
            tests_buf = io.StringIO()
            with redirect_stdout(tests_buf):
                tests_exit = cli_main(
                    [
                        "analyze",
                        "--repo",
                        repo_dir,
                        "--base",
                        "HEAD~1",
                        "--head",
                        "HEAD",
                        "--cache-dir",
                        cache_dir,
                        "--tests-only",
                        "--fail-on",
                        "none",
                    ]
                )
            self.assertEqual(tests_exit, 0)
            self.assertIn("tests/test_service.py", tests_buf.getvalue())


if __name__ == "__main__":
    unittest.main()

