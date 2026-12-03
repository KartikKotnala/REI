"""
Three Code Chunking Strategies (No Absolute Winner Assumed):

1. StructureAwareChunker ("structure_aware"):
   Chunks strictly along AST/Tree-sitter boundaries enriched with parent context
   (file path + parent class + signature + docstring + body).
2. OverlappingWindowChunker ("overlapping_window"):
   Splits source files into overlapping token windows (default 256 tokens, ~18% overlap)
   so module-level glue code, decorators, and comments outside functions are retained.
3. SemanticChunker ("semantic"):
   Groups adjacent logical code blocks by embedding similarity breakpoints so tightly
   coupled helper blocks stay together while unrelated logic splits cleanly.
"""

from abc import ABC, abstractmethod
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.vector_db.interfaces import EmbeddingProvider


CODE_FILE_EXTENSIONS = (".py", ".js", ".ts", ".tsx", ".jsx", ".php", ".java", ".rs", ".c", ".h")


def _read_source_files_from_parser(parser_data: Dict[str, Any]) -> Dict[str, str]:
    """
    Loads source file text from parser_data['repo_root'] when available on disk,
    or reconstructs per-file source text from parsed AST entities for synthetic/mock inputs.
    """
    repo_root = parser_data.get("repo_root", "")
    entities = parser_data.get("entities", [])
    file_paths = sorted({e.get("file_path", "") for e in entities if e.get("file_path")})

    file_contents: Dict[str, str] = {}
    if repo_root and os.path.isdir(repo_root):
        for fp in file_paths:
            if not fp.lower().endswith(CODE_FILE_EXTENSIONS):
                continue
            full = os.path.join(repo_root, fp)
            if os.path.isfile(full):
                try:
                    with open(full, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    if content.strip():
                        file_contents[fp] = content
                except OSError:
                    pass

    # Fallback reconstruction for synthetic/in-memory parser_data
    for fp in file_paths:
        if fp in file_contents:
            continue
        file_entities = [e for e in entities if e.get("file_path") == fp]
        parts: List[str] = []
        for ent in file_entities:
            sig = ent.get("signature", "")
            doc = ent.get("docstring", "")
            snip = ent.get("snippet", "")
            block = "\n".join(p for p in (sig, doc, snip) if p)
            if block:
                parts.append(block)
        if parts:
            file_contents[fp] = "\n\n".join(parts)

    return file_contents


class ChunkingStrategy(ABC):
    """Abstract interface for code chunking strategies."""

    strategy_name: str = "abstract"

    @abstractmethod
    def chunk(self, parser_data: Dict[str, Any], commit_sha: Optional[str] = None) -> List[Dict[str, Any]]:
        pass


class StructureAwareChunker(ChunkingStrategy):
    """
    Strategy 1: Structure-Aware Chunking.
    Chunks strictly along AST/Tree-sitter boundaries enriched with parent context
    (file path, parent class, entity type, and signature).
    """

    def __init__(self, include_types: Optional[List[str]] = None):
        self.strategy_name = "structure_aware"
        self.include_types = set(
            include_types or ["function", "class", "variable", "attribute", "endpoint", "module"]
        )

    def chunk(self, parser_data: Dict[str, Any], commit_sha: Optional[str] = None) -> List[Dict[str, Any]]:
        entities = parser_data.get("entities", [])
        chunks: List[Dict[str, Any]] = []
        sha = commit_sha or parser_data.get("git_commit", "")

        for ent in entities:
            etype = ent.get("type", "function")
            if etype not in self.include_types:
                continue

            eid = ent.get("id", "")
            name = ent.get("name", eid)
            file_path = ent.get("file_path", "")
            parent_class = ent.get("parent_class", "")
            signature = ent.get("signature", "")
            docstring = ent.get("docstring", "")
            snippet = ent.get("snippet", "")

            context_header = f"File: {file_path}"
            if parent_class:
                context_header += f" | Class: {parent_class}"
            context_header += f" | {etype}: {name}"
            if signature:
                context_header += f" | {signature}"

            text = "\n".join(part for part in (context_header, docstring, snippet) if part)
            chunks.append(
                {
                    "chunk_id": f"struct::{eid}",
                    "id": eid,
                    "name": name,
                    "type": etype,
                    "file_path": file_path,
                    "parent_class": parent_class,
                    "signature": signature,
                    "snippet": snippet or text[:200],
                    "commit_sha": sha,
                    "chunk_strategy": self.strategy_name,
                    "text": text,
                }
            )
        return chunks


class OverlappingWindowChunker(ChunkingStrategy):
    """
    Strategy 2: Overlapping Fixed-Window Chunking.
    Splits source files into fixed token windows (default 256 tokens with 18% overlap)
    so module-level glue code, decorators, and comments outside functions are captured.
    """

    def __init__(self, window_tokens: int = 256, overlap_ratio: float = 0.18):
        self.strategy_name = "overlapping_window"
        self.window_tokens = max(32, int(window_tokens))
        self.overlap_ratio = max(0.0, min(0.5, float(overlap_ratio)))

    def chunk(self, parser_data: Dict[str, Any], commit_sha: Optional[str] = None) -> List[Dict[str, Any]]:
        file_contents = _read_source_files_from_parser(parser_data)
        entities = parser_data.get("entities", [])
        sha = commit_sha or parser_data.get("git_commit", "")

        entities_by_file: Dict[str, List[Dict[str, Any]]] = {}
        for ent in entities:
            fp = ent.get("file_path", "")
            if fp:
                entities_by_file.setdefault(fp, []).append(ent)

        stride = max(16, int(round(self.window_tokens * (1.0 - self.overlap_ratio))))
        chunks: List[Dict[str, Any]] = []

        for fp, content in file_contents.items():
            lines = content.splitlines()
            # Build (token, line_no) pairs to retain accurate line ranges
            token_lines: List[Tuple[str, int]] = []
            for line_no, line in enumerate(lines, 1):
                line_toks = line.split()
                if not line_toks:
                    continue
                for tok in line_toks:
                    token_lines.append((tok, line_no))

            if not token_lines:
                continue

            file_ents = entities_by_file.get(fp, [])
            win_idx = 0
            pos = 0
            while pos < len(token_lines):
                window = token_lines[pos : pos + self.window_tokens]
                start_line = window[0][1]
                end_line = window[-1][1]
                body = "\n".join(lines[start_line - 1 : end_line])

                # Associate with overlapping AST entity if one exists in line range
                matched_ent = None
                for ent in file_ents:
                    es = ent.get("start_line", 0) or 0
                    ee = ent.get("end_line", 0) or 0
                    if es and ee and not (ee < start_line or es > end_line):
                        matched_ent = ent
                        break

                ent_id = (
                    matched_ent["id"]
                    if matched_ent
                    else f"{fp}::window_{win_idx}"
                )
                ent_name = (
                    matched_ent["name"]
                    if matched_ent
                    else f"{os.path.basename(fp)}#L{start_line}-{end_line}"
                )
                ent_type = matched_ent.get("type", "window_chunk") if matched_ent else "window_chunk"
                header = f"File: {fp} | Lines: {start_line}-{end_line} | {ent_name}"
                text = f"{header}\n{body}"

                chunks.append(
                    {
                        "chunk_id": f"win::{fp}::{win_idx}",
                        "id": ent_id,
                        "name": ent_name,
                        "type": ent_type,
                        "file_path": fp,
                        "start_line": start_line,
                        "end_line": end_line,
                        "signature": matched_ent.get("signature", "") if matched_ent else "",
                        "snippet": body[:200],
                        "commit_sha": sha,
                        "chunk_strategy": self.strategy_name,
                        "text": text,
                    }
                )
                if pos + self.window_tokens >= len(token_lines):
                    break
                pos += stride
                win_idx += 1

        return chunks


class SemanticChunker(ChunkingStrategy):
    """
    Strategy 3: Semantic Chunking.
    Splits source files into logical code blocks and groups adjacent blocks
    using embedding similarity breakpoints so tightly coupled logic stays together
    while unrelated sections split cleanly.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.18,
        max_chunk_tokens: int = 384,
        embedder: Optional[EmbeddingProvider] = None,
    ):
        self.strategy_name = "semantic"
        self.similarity_threshold = similarity_threshold
        self.max_chunk_tokens = max_chunk_tokens
        self.embedder = embedder

    def _split_logical_blocks(self, content: str) -> List[str]:
        """Splits source text on blank-line or top-level definition boundaries."""
        raw_blocks = re.split(r"\n\s*\n", content.strip())
        blocks: List[str] = []
        for blk in raw_blocks:
            stripped = blk.strip()
            if not stripped:
                continue
            # Further split huge blocks at def/class lines
            if len(stripped.split()) > self.max_chunk_tokens:
                sub = re.split(r"(?=^(?:async\s+)?(?:def|class)\s+)", stripped, flags=re.MULTILINE)
                for s in sub:
                    if s.strip():
                        blocks.append(s.strip())
            else:
                blocks.append(stripped)
        return blocks

    def _adjacent_similarities(self, blocks: List[str]) -> List[float]:
        if len(blocks) <= 1:
            return []
        if self.embedder is not None:
            try:
                self.embedder.fit(blocks)
                vecs = self.embedder.embed_documents(blocks)
                return [float(np.dot(vecs[i], vecs[i + 1])) for i in range(len(blocks) - 1)]
            except Exception:
                pass
        try:
            vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
            mat = vec.fit_transform(blocks)
            sims: List[float] = []
            for i in range(len(blocks) - 1):
                s = float(cosine_similarity(mat[i], mat[i + 1])[0, 0])
                sims.append(s)
            return sims
        except Exception:
            return [0.0] * (len(blocks) - 1)

    def chunk(self, parser_data: Dict[str, Any], commit_sha: Optional[str] = None) -> List[Dict[str, Any]]:
        file_contents = _read_source_files_from_parser(parser_data)
        entities = parser_data.get("entities", [])
        sha = commit_sha or parser_data.get("git_commit", "")

        entities_by_file: Dict[str, List[Dict[str, Any]]] = {}
        for ent in entities:
            fp = ent.get("file_path", "")
            if fp:
                entities_by_file.setdefault(fp, []).append(ent)

        chunks: List[Dict[str, Any]] = []
        for fp, content in file_contents.items():
            blocks = self._split_logical_blocks(content)
            if not blocks:
                continue

            adj_sims = self._adjacent_similarities(blocks)
            groups: List[List[str]] = [[blocks[0]]]
            cur_tokens = len(blocks[0].split())

            for idx in range(1, len(blocks)):
                blk = blocks[idx]
                blk_tokens = len(blk.split())
                sim = adj_sims[idx - 1]
                # Merge if semantically cohesive and within max token budget
                if sim >= self.similarity_threshold and (cur_tokens + blk_tokens) <= self.max_chunk_tokens:
                    groups[-1].append(blk)
                    cur_tokens += blk_tokens
                else:
                    groups.append([blk])
                    cur_tokens = blk_tokens

            file_ents = entities_by_file.get(fp, [])
            for g_idx, grp in enumerate(groups):
                body = "\n\n".join(grp)
                # Match entity whose name appears in the semantic group
                matched_ent = None
                for ent in file_ents:
                    ename = ent.get("name", "")
                    if ename and ename in body:
                        matched_ent = ent
                        break

                ent_id = matched_ent["id"] if matched_ent else f"{fp}::semantic_{g_idx}"
                ent_name = matched_ent["name"] if matched_ent else f"{os.path.basename(fp)}#sem_{g_idx}"
                ent_type = matched_ent.get("type", "semantic_chunk") if matched_ent else "semantic_chunk"
                text = f"File: {fp} | SemanticBlock: {g_idx} | {ent_name}\n{body}"

                chunks.append(
                    {
                        "chunk_id": f"sem::{fp}::{g_idx}",
                        "id": ent_id,
                        "name": ent_name,
                        "type": ent_type,
                        "file_path": fp,
                        "signature": matched_ent.get("signature", "") if matched_ent else "",
                        "snippet": body[:200],
                        "commit_sha": sha,
                        "chunk_strategy": self.strategy_name,
                        "text": text,
                    }
                )

        return chunks


def create_chunker(strategy_name: str = "structure_aware", **kwargs: Any) -> ChunkingStrategy:
    """Factory creating a ChunkingStrategy ('structure_aware', 'overlapping_window', 'semantic')."""
    key = (strategy_name or "structure_aware").strip().lower()
    if key in ("structure_aware", "ast", "structure"):
        return StructureAwareChunker(**kwargs)
    if key in ("overlapping_window", "fixed_window", "window"):
        return OverlappingWindowChunker(**kwargs)
    if key in ("semantic", "semantic_breakpoint"):
        return SemanticChunker(**kwargs)
    raise ValueError(f"Unknown chunking strategy: '{strategy_name}'")

