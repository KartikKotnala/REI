"""
Incremental Repository Indexing Manager for CI/CD and Headless Analysis.

Avoids re-parsing and re-embedding the entire repository on every commit:
- Persists parsed AST/Tree-sitter entities, imports, and vector index under a cache directory.
- On subsequent runs, queries `git diff --name-status <last_sha> <head_sha>` to identify
  only added, modified, renamed, or deleted files.
- Deletes stale chunks/entities for modified/deleted files, re-extracts entities only for
  changed files, and incrementally upserts them into the VectorKnowledgeBase.
"""

import ast
import hashlib
import json
import logging
import os
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple, Type

from backend.parser.ast_extractor import ASTEntityExtractor, EntityExtractor
from backend.parser.git_service import GitService
from backend.parser.repo_orchestrator import RepositoryOrchestrator
from backend.vector_db.knowledge_base import VectorKnowledgeBase

logger = logging.getLogger(__name__)

TARGET_EXTENSIONS: Tuple[str, ...] = (
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".java",
    ".c",
    ".h",
    ".rs",
    ".php",
)


def _default_extractor_cls() -> Type[EntityExtractor]:
    try:
        from backend.parser.tree_sitter_extractor import (
            TreeSitterExtractor,
            TreeSitterLanguageManager,
        )

        if TreeSitterLanguageManager.is_available():
            return TreeSitterExtractor
    except Exception:
        pass
    return ASTEntityExtractor


class IncrementalIndexManager:
    """
    Manages persistent incremental AST + VectorKnowledgeBase caches keyed by
    repository path and last indexed commit SHA.
    """

    def __init__(
        self,
        cache_dir: str = ".rei_cache",
        git_service: Optional[GitService] = None,
        extractor_cls: Optional[Type[EntityExtractor]] = None,
    ):
        self.base_cache_dir = cache_dir
        self.git = git_service or GitService()
        self.extractor_cls = extractor_cls or _default_extractor_cls()

    def _repo_cache_dir(self, repo_root: str) -> str:
        repo_hash = hashlib.sha1(os.path.abspath(repo_root).encode("utf-8")).hexdigest()[:12]
        return os.path.join(self.base_cache_dir, repo_hash)

    def _resolve_commit_sha(self, repo_root: str, ref: str = "HEAD") -> str:
        try:
            return self.git._run_git(["git", "-C", repo_root, "rev-parse", ref])
        except Exception:
            return ""

    def _diff_name_status(
        self, repo_root: str, old_sha: str, new_sha: str
    ) -> Optional[List[Tuple[str, str, Optional[str]]]]:
        """
        Returns list of (status, path, old_path_if_renamed) between old_sha and new_sha,
        or None if git diff fails (e.g., shallow history).
        """
        try:
            res = subprocess.run(
                ["git", "-C", repo_root, "diff", "--name-status", old_sha, new_sha],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            changes: List[Tuple[str, str, Optional[str]]] = []
            for line in res.stdout.splitlines():
                parts = line.strip().split("\t")
                if not parts or not parts[0]:
                    continue
                status = parts[0]
                if status.startswith("R") and len(parts) >= 3:
                    changes.append(("R", parts[2], parts[1]))
                elif len(parts) >= 2:
                    changes.append((status[0], parts[1], None))
            return changes
        except Exception:
            return None

    def _extract_single_file(
        self, repo_root: str, rel_path: str, ref: Optional[str] = None
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        full_path = os.path.join(repo_root, rel_path)
        content = self.git.get_file_content(repo_root, rel_path, ref=ref)
        if not content:
            return [], []

        entities: List[Dict[str, Any]] = []
        imports: List[Dict[str, Any]] = []
        try:
            extractor = self.extractor_cls(full_path, rel_path, content)
            extracted = extractor.extract()

            docstring = ""
            try:
                tree = ast.parse(content, filename=rel_path)
                docstring = ast.get_docstring(tree) or ""
            except Exception:
                pass

            mod_entity = {
                "id": extractor.module_name,
                "name": rel_path,
                "type": "module",
                "file_path": rel_path,
                "full_name": extractor.module_name,
                "docstring": docstring,
                "start_line": 1,
                "end_line": len(content.splitlines()),
                "snippet": content[:300] + "..." if len(content) > 300 else content,
                "signature": f"module {rel_path}",
            }
            entities.append(mod_entity)
            entities.extend(extracted)

            for imp in extractor.imports:
                imp_copy = dict(imp)
                imp_copy["source_file"] = rel_path
                imports.append(imp_copy)
        except Exception as e:
            logger.warning(f"Incremental extraction error in {rel_path}: {e}")

        return entities, imports

    def build_or_update(
        self,
        repo_root: str,
        head_ref: str = "HEAD",
        backend: str = "faiss",
        embedder: str = "tfidf",
        chunk_strategy: str = "structure_aware",
    ) -> Tuple[Dict[str, Any], VectorKnowledgeBase, Dict[str, Any]]:
        """
        Loads cached index and performs incremental AST + Vector updates for files
        changed since `last_commit_sha`, or executes a full index on cache miss.
        """
        t0 = time.time()
        abs_root = self.git.resolve_repository(repo_root)
        head_sha = self._resolve_commit_sha(abs_root, head_ref)
        repo_cache = self._repo_cache_dir(abs_root)
        state_path = os.path.join(repo_cache, "index_state.json")
        vec_dir = os.path.join(repo_cache, "vector_store")

        prior_state: Optional[Dict[str, Any]] = None
        if os.path.exists(state_path):
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    prior_state = json.load(f)
            except Exception:
                prior_state = None

        config_matches = (
            prior_state is not None
            and prior_state.get("backend") == backend
            and prior_state.get("embedder") == embedder
            and prior_state.get("chunk_strategy") == chunk_strategy
            and bool(prior_state.get("last_commit_sha"))
            and bool(head_sha)
        )

        # Case 1: Exact commit cache hit
        if config_matches and prior_state["last_commit_sha"] == head_sha:
            parser_data = prior_state["parser_data"]
            kb = self._load_cached_kb(parser_data, vec_dir, backend, embedder, chunk_strategy)
            if kb is not None:
                return (
                    parser_data,
                    kb,
                    {
                        "mode": "CACHE_HIT",
                        "last_commit_sha": head_sha,
                        "current_commit_sha": head_sha,
                        "files_reindexed": 0,
                        "files_deleted": 0,
                        "reindex_time_ms": round((time.time() - t0) * 1000.0, 2),
                    },
                )

        # Case 2: Incremental update from last_commit_sha -> head_sha
        if config_matches and prior_state is not None:
            old_sha = prior_state["last_commit_sha"]
            diff_entries = self._diff_name_status(abs_root, old_sha, head_sha)
            if diff_entries is not None:
                kb = self._load_cached_kb(
                    prior_state["parser_data"], vec_dir, backend, embedder, chunk_strategy
                )
                if kb is not None:
                    removed_files = set()
                    reextract_files: List[str] = []
                    for status, fpath, old_path in diff_entries:
                        if old_path:
                            removed_files.add(old_path)
                        if status == "D":
                            removed_files.add(fpath)
                        else:
                            removed_files.add(fpath)
                            if fpath.endswith(TARGET_EXTENSIONS):
                                reextract_files.append(fpath)

                    # Prune stale entities, imports, and vector chunks
                    old_parser = prior_state["parser_data"]
                    kept_entities = [
                        e for e in old_parser.get("entities", [])
                        if e.get("file_path") not in removed_files
                    ]
                    kept_imports = [
                        imp for imp in old_parser.get("imports", [])
                        if imp.get("source_file") not in removed_files
                    ]

                    stale_chunk_ids = [
                        c.get("chunk_id", c.get("id", ""))
                        for c in kb.chunks
                        if c.get("file_path") in removed_files
                    ]
                    if stale_chunk_ids:
                        kb.delete_chunks(stale_chunk_ids)
                        kb.chunks = [
                            c for c in kb.chunks
                            if c.get("chunk_id", c.get("id", "")) not in set(stale_chunk_ids)
                        ]

                    new_entities: List[Dict[str, Any]] = []
                    new_imports: List[Dict[str, Any]] = []
                    for fp in reextract_files:
                        ents, imps = self._extract_single_file(abs_root, fp, ref=head_ref)
                        new_entities.extend(ents)
                        new_imports.extend(imps)

                    if new_entities:
                        kb.upsert_entities(new_entities, commit_sha=head_sha)
                        # Keep kb.chunks synchronized with vector store chunks
                        sub_chunks = kb.chunker.chunk(
                            {"entities": new_entities, "repo_root": abs_root, "git_commit": head_sha},
                            commit_sha=head_sha,
                        )
                        existing_cids = {c.get("chunk_id"): i for i, c in enumerate(kb.chunks)}
                        for sc in sub_chunks:
                            cid = sc.get("chunk_id")
                            if cid in existing_cids:
                                kb.chunks[existing_cids[cid]] = sc
                            else:
                                kb.chunks.append(sc)

                    all_entities = kept_entities + new_entities
                    all_imports = kept_imports + new_imports
                    tracked = self.git.get_tracked_files(abs_root, ref=head_ref)
                    target_files = [f for f in tracked if f.endswith(TARGET_EXTENSIONS)]

                    updated_parser = dict(old_parser)
                    updated_parser.update(
                        {
                            "git_commit": head_sha,
                            "files": tracked,
                            "total_files": len(tracked),
                            "python_files": target_files,
                            "entities": all_entities,
                            "imports": all_imports,
                            "total_entities": len(all_entities),
                        }
                    )

                    self._save_state(
                        repo_cache,
                        vec_dir,
                        kb,
                        updated_parser,
                        head_sha,
                        backend,
                        embedder,
                        chunk_strategy,
                    )

                    return (
                        updated_parser,
                        kb,
                        {
                            "mode": "INCREMENTAL_UPDATE",
                            "last_commit_sha": old_sha,
                            "current_commit_sha": head_sha,
                            "files_reindexed": len(reextract_files),
                            "files_deleted": len([s for s, _, _ in diff_entries if s == "D"]),
                            "entities_reextracted": len(new_entities),
                            "stale_chunks_removed": len(stale_chunk_ids),
                            "reindex_time_ms": round((time.time() - t0) * 1000.0, 2),
                        },
                    )

        # Case 3: Full Index Build (cache miss or config changed)
        orchestrator = RepositoryOrchestrator(
            vcs_provider=self.git,
            extractor_cls=self.extractor_cls,
        )
        parser_data = orchestrator.parse(abs_root, ref=head_ref)
        # Drop large file_map before persisting JSON state
        compact_parser = dict(parser_data)
        compact_parser.pop("file_map", None)

        os.makedirs(vec_dir, exist_ok=True)
        kb = VectorKnowledgeBase(
            parser_data=compact_parser,
            backend=backend,
            embedder=embedder,
            chunk_strategy=chunk_strategy,
            persist_dir=vec_dir,
            commit_sha=head_sha,
        )
        self._save_state(
            repo_cache,
            vec_dir,
            kb,
            compact_parser,
            head_sha,
            backend,
            embedder,
            chunk_strategy,
        )

        return (
            compact_parser,
            kb,
            {
                "mode": "FULL_INDEX",
                "last_commit_sha": None,
                "current_commit_sha": head_sha,
                "files_reindexed": len(compact_parser.get("python_files", [])),
                "files_deleted": 0,
                "entities_reextracted": len(compact_parser.get("entities", [])),
                "reindex_time_ms": round((time.time() - t0) * 1000.0, 2),
            },
        )

    def _load_cached_kb(
        self,
        parser_data: Dict[str, Any],
        vec_dir: str,
        backend: str,
        embedder: str,
        chunk_strategy: str,
    ) -> Optional[VectorKnowledgeBase]:
        """Rehydrates VectorKnowledgeBase from persisted VectorStore without full re-embedding."""
        from backend.vector_db.chunkers import create_chunker
        from backend.vector_db.embedders import create_embedder
        from backend.vector_db.stores import create_vector_store

        store = create_vector_store(backend_name=backend, persist_dir=vec_dir)
        if backend != "chromadb":
            if not store.load(vec_dir):
                return None
        elif store.count() == 0 and len(parser_data.get("entities", [])) > 0:
            return None

        emb_pkl = os.path.join(os.path.dirname(vec_dir), "tfidf_embedder.pkl")
        if embedder == "tfidf" and backend != "tfidf" and os.path.exists(emb_pkl):
            try:
                import pickle

                with open(emb_pkl, "rb") as f:
                    emb = pickle.load(f)
            except Exception:
                emb = create_embedder(embedder)
                docs = [
                    c.get("text", "")
                    for c in create_chunker(chunk_strategy).chunk(parser_data)
                ]
                emb.fit(docs)
        else:
            emb = create_embedder(embedder)
            if embedder == "tfidf" and backend != "tfidf":
                docs = [
                    c.get("text", "")
                    for c in create_chunker(chunk_strategy).chunk(parser_data)
                ]
                emb.fit(docs)

        kb = VectorKnowledgeBase.__new__(VectorKnowledgeBase)
        kb.parser_data = parser_data
        kb.backend_name = backend
        kb.embedder_name = embedder
        kb.chunk_strategy_name = chunk_strategy
        kb.entities = [
            e
            for e in parser_data.get("entities", [])
            if e.get("type") in ["function", "class", "variable", "attribute", "endpoint", "module"]
        ]
        kb.embedding_provider = emb
        kb.chunker = create_chunker(chunk_strategy)
        kb.vector_store = store
        kb.chunks = kb.chunker.chunk(parser_data, commit_sha=parser_data.get("git_commit", ""))
        kb.documents = [c.get("text", "") for c in kb.chunks]
        kb.index_build_ms = 0.0
        return kb

    def _save_state(
        self,
        repo_cache: str,
        vec_dir: str,
        kb: VectorKnowledgeBase,
        parser_data: Dict[str, Any],
        head_sha: str,
        backend: str,
        embedder: str,
        chunk_strategy: str,
    ) -> None:
        os.makedirs(repo_cache, exist_ok=True)
        kb.vector_store.persist(vec_dir)
        if kb.embedder_name == "tfidf" and kb.backend_name != "tfidf":
            import pickle

            with open(os.path.join(repo_cache, "tfidf_embedder.pkl"), "wb") as f:
                pickle.dump(kb.embedding_provider, f)
        state_path = os.path.join(repo_cache, "index_state.json")
        payload = {
            "last_commit_sha": head_sha,
            "backend": backend,
            "embedder": embedder,
            "chunk_strategy": chunk_strategy,
            "parser_data": parser_data,
        }
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
